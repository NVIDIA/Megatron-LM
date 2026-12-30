# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Env-var-gated NVFP4 fake-QAT weight quantization backed by cuDNN Frontend CuTe DSL ops.

Mirrors the env-var-gated ``TEGroupedLinear._get_weight_tensors`` fake-QAT pattern
(``OPEN_TRAINING_INT4_FAKE_QAT_FLAG``, https://github.com/NVIDIA/Megatron-LM/pull/5108) for
W4A16 fake QAT / RL recipes (https://humansand.ai/blog/faster-than-light-nvfp4-decode),
delegating fused register-resident 1x16 NVFP4 QDQ execution to ``cudnn.ops.nvfp4_qdq_forward`` and
``cudnn.ops.nvfp4_qdq_grouped_forward`` (``nvidia-cudnn-frontend>=1.35.0``,
https://github.com/NVIDIA/cudnn-frontend/pull/3313).
"""

from __future__ import annotations

import contextvars
import importlib
import os
import weakref
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any

import torch

from megatron.core.model_parallel_config import ModelParallelConfig

NVFP4_FAKE_QAT_FLAG = "OPEN_TRAINING_NVFP4_FAKE_QAT_FLAG"
_INT4_FAKE_QAT_FLAG = "OPEN_TRAINING_INT4_FAKE_QAT_FLAG"

_INLINE_BATCH_MAX = 8
_QDQ_SINGLE_OP_NAME = "nvfp4_qdq_forward"
_QDQ_GROUPED_OP_NAME = "nvfp4_qdq_grouped_forward"


class NVFP4QDQErrorMode(IntEnum):
    """Four Over Six candidate error metric."""

    MAE = 0
    MSE = 1


@dataclass(frozen=True)
class NVFP4QDQConfig:
    """Numerical configuration for fused NVFP4 weight fake QAT.

    ``error_use_fast_math`` retains Transformer Engine's public knob name; per
    https://github.com/NVIDIA/TransformerEngine/pull/2972 and
    https://github.com/NVIDIA/TransformerEngine/pull/3068, it selects
    FP16-rounded candidate-error evaluation for Four Over Six.
    """

    use_4over6: bool = False
    e4m3_max: int = 448
    error_mode: NVFP4QDQErrorMode = NVFP4QDQErrorMode.MAE
    error_use_fast_math: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.use_4over6, bool):
            raise TypeError(f"use_4over6 must be a bool, got {type(self.use_4over6).__name__}.")
        if isinstance(self.e4m3_max, bool) or not isinstance(self.e4m3_max, int):
            raise TypeError(
                f"NVFP4 E4M3 max must be an int (256 or 448), got {type(self.e4m3_max).__name__}."
            )
        if self.e4m3_max not in (256, 448):
            raise ValueError(f"NVFP4 E4M3 max must be 256 or 448, got {self.e4m3_max!r}.")
        if not isinstance(self.error_mode, NVFP4QDQErrorMode):
            raise TypeError(
                f"error_mode must be an NVFP4QDQErrorMode, got {type(self.error_mode).__name__}."
            )
        if not isinstance(self.error_use_fast_math, bool):
            raise TypeError(
                "error_use_fast_math must be a bool, got "
                f"{type(self.error_use_fast_math).__name__}."
            )
        if not self.use_4over6 and self.e4m3_max != 448:
            raise ValueError("E4M3 max 256 is only supported when use_4over6=True.")
        if not self.use_4over6 and self.error_use_fast_math:
            raise ValueError("error_use_fast_math=True is only supported when use_4over6=True.")

    def to_cudnn_kwargs(self) -> dict[str, Any]:
        """Convert this config into keyword arguments for ``cudnn.ops.nvfp4_qdq_*``."""
        return {
            "use_4over6": self.use_4over6,
            "e4m3_max": self.e4m3_max,
            "error_mode": self.error_mode.name,
            "error_use_fast_math": self.error_use_fast_math,
        }


def _env_flag(name: str, default: str = "0") -> bool:
    value = os.getenv(name, default).strip()
    if value == "1":
        return True
    if value in ("0", ""):
        return False
    raise ValueError(f"{name} must be 0 or 1, got {value!r}.")


def _env_applies_to_weights(name: str, default: str) -> bool:
    value = os.getenv(name, default).strip().lower()
    if value not in ("none", "weights", "activations", "all"):
        raise ValueError(
            f"{name} must be one of none, weights, activations, or all; got {value!r}."
        )
    return value in ("weights", "all")


def current_nvfp4_qdq_config() -> NVFP4QDQConfig:
    """Resolve the weight QDQ recipe from Transformer Engine environment variables."""
    if _env_flag("NVTE_USE_FAST_MATH"):
        raise ValueError(
            "Fused NVFP4 fake QAT requires NVTE_USE_FAST_MATH=0; ordinary quant fast math "
            "is outside its bit-exact numerical contract."
        )

    use_4over6 = _env_applies_to_weights("NVTE_NVFP4_4OVER6", "none")
    use_e4m3_256 = _env_applies_to_weights("NVTE_NVFP4_4OVER6_E4M3_USE_256", "all")
    error_mode_name = os.getenv("NVTE_NVFP4_4OVER6_ERR_MODE", "MAE").strip().upper()
    try:
        error_mode = NVFP4QDQErrorMode[error_mode_name]
    except KeyError as exc:
        raise ValueError(
            f"NVTE_NVFP4_4OVER6_ERR_MODE must be MAE or MSE, got {error_mode_name!r}."
        ) from exc

    error_use_fast_math = _env_flag("NVTE_NVFP4_4OVER6_ERR_USE_FAST_MATH")
    return NVFP4QDQConfig(
        use_4over6=use_4over6,
        e4m3_max=256 if use_4over6 and use_e4m3_256 else 448,
        error_mode=error_mode,
        error_use_fast_math=(use_4over6 and error_use_fast_math),
    )


def _resolve_cudnn_nvfp4_qdq_ops() -> tuple[Callable[..., Any], Callable[..., Any]]:
    """Lazily resolve ``cudnn.ops.nvfp4_qdq_forward`` and ``nvfp4_qdq_grouped_forward``."""
    try:
        cudnn_ops = importlib.import_module("cudnn.ops")
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            f"{NVFP4_FAKE_QAT_FLAG}=1 requires nvidia-cudnn-frontend>=1.35.0 with "
            f"cudnn.ops.{_QDQ_SINGLE_OP_NAME} and cudnn.ops.{_QDQ_GROUPED_OP_NAME} "
            "(https://github.com/NVIDIA/cudnn-frontend/pull/3313), but importing cudnn.ops failed."
        ) from exc

    try:
        single_op = cudnn_ops.nvfp4_qdq_forward
        grouped_op = cudnn_ops.nvfp4_qdq_grouped_forward
    except AttributeError as exc:
        raise RuntimeError(
            f"{NVFP4_FAKE_QAT_FLAG}=1 requires cudnn.ops.{_QDQ_SINGLE_OP_NAME} and "
            f"cudnn.ops.{_QDQ_GROUPED_OP_NAME} (nvidia-cudnn-frontend>=1.35.0, "
            "https://github.com/NVIDIA/cudnn-frontend/pull/3313); upgrade "
            "nvidia-cudnn-frontend."
        ) from exc
    return single_op, grouped_op


def _compute_amaxes_torch(xs: Sequence[torch.Tensor]) -> list[torch.Tensor]:
    """Compute TE-compatible per-tensor FP32 amaxes for cache-miss population."""
    if not xs:
        return []
    for x in xs:
        if x.numel() == 0:
            raise ValueError("Cannot compute NVFP4 amax for an empty tensor.")
    if len(xs) == 1:
        return [torch.linalg.vector_norm(xs[0].detach(), ord=float("inf"), dtype=torch.float32)]
    first = xs[0]
    if first.is_cuda and all(
        x.is_cuda and x.device == first.device and x.dtype == first.dtype for x in xs[1:]
    ):
        return list(
            torch._foreach_norm([x.detach() for x in xs], ord=float("inf"), dtype=torch.float32)
        )
    return [torch.linalg.vector_norm(x.detach(), ord=float("inf"), dtype=torch.float32) for x in xs]


class _FakeNvfp4QuantizationSTE(torch.autograd.Function):
    """Straight-through estimator around ``cudnn.ops.nvfp4_qdq_forward``."""

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        amax: torch.Tensor | None,
        config: NVFP4QDQConfig,
        single_op: Callable[..., Any],
    ) -> torch.Tensor:
        """Apply fused NVFP4 QDQ in the STE forward pass."""
        del ctx
        return single_op(x.detach(), amax, **config.to_cudnn_kwargs())["out"]

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[torch.Tensor, None, None, None]:
        """Propagate gradients through fake quantization unchanged."""
        del ctx
        return grad_output, None, None, None


class _FakeNvfp4QuantizationGroupedSTE(torch.autograd.Function):
    """Single identity-STE autograd node around ``cudnn.ops.nvfp4_qdq_grouped_forward``."""

    @staticmethod
    def forward(
        ctx: Any,
        amaxes: Sequence[torch.Tensor] | None,
        ptr_table: torch.Tensor | None,
        config: NVFP4QDQConfig,
        grouped_op: Callable[..., Any],
        all_require_grad: bool,
        *weights: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        """Apply batched fused NVFP4 QDQ in one autograd node."""
        outputs = grouped_op(
            tuple(w.detach() for w in weights),
            amaxes,
            ptr_table=ptr_table,
            **config.to_cudnn_kwargs(),
        )["outputs"]
        if not all_require_grad:
            non_diff = tuple(
                out
                for weight, out in zip(weights, outputs, strict=True)
                if not weight.requires_grad
            )
            if non_diff:
                ctx.mark_non_differentiable(*non_diff)
        return outputs

    @staticmethod
    def backward(ctx: Any, *grad_outputs: torch.Tensor | None) -> tuple[Any, ...]:
        """Propagate all expert weight gradients through fake quantization unchanged."""
        del ctx
        return (None, None, None, None, None, *grad_outputs)


def _attach_main_grads(
    xs: Sequence[torch.Tensor], outputs: list[torch.Tensor]
) -> list[torch.Tensor]:
    for x, output in zip(xs, outputs, strict=True):
        if hasattr(x, "main_grad"):
            output.main_grad = x.main_grad
    return outputs


def fake_nvfp4_quantization_ste(
    x: torch.Tensor, config: NVFP4QDQConfig | None = None, amax: torch.Tensor | None = None
) -> torch.Tensor:
    """Apply fused NVFP4 QDQ in forward and a straight-through gradient in backward."""
    if config is None:
        config = current_nvfp4_qdq_config()
    single_op, _ = _resolve_cudnn_nvfp4_qdq_ops()
    if torch.is_grad_enabled() and x.requires_grad:
        x_out = _FakeNvfp4QuantizationSTE.apply(x, amax, config, single_op)
    else:
        x_out = single_op(x.detach(), amax, **config.to_cudnn_kwargs())["out"]
    if hasattr(x, "main_grad"):
        x_out.main_grad = x.main_grad
    return x_out


def fake_nvfp4_quantization_ste_list(
    xs: Sequence[torch.Tensor],
    config: NVFP4QDQConfig | None = None,
    amaxes: Sequence[torch.Tensor] | None = None,
    ptr_table: torch.Tensor | None = None,
) -> list[torch.Tensor]:
    """Apply batched fused NVFP4 QDQ with a single STE autograd node over a weight list."""
    if not xs:
        return []
    if config is None:
        config = current_nvfp4_qdq_config()
    if len(xs) == 1 and ptr_table is None:
        amax_0 = None if amaxes is None else amaxes[0]
        return [fake_nvfp4_quantization_ste(xs[0], config, amax=amax_0)]

    _, grouped_op = _resolve_cudnn_nvfp4_qdq_ops()
    if torch.is_grad_enabled():
        any_grad = False
        all_grad = True
        for x in xs:
            if x.requires_grad:
                any_grad = True
            else:
                all_grad = False
        if any_grad:
            outputs = list(
                _FakeNvfp4QuantizationGroupedSTE.apply(
                    amaxes, ptr_table, config, grouped_op, all_grad, *xs
                )
            )
            return _attach_main_grads(xs, outputs)

    outputs = list(
        grouped_op(
            tuple(x.detach() for x in xs), amaxes, ptr_table=ptr_table, **config.to_cudnn_kwargs()
        )["outputs"]
    )
    return _attach_main_grads(xs, outputs)


@dataclass(slots=True)
class _CachedAmaxEntry:
    weight_ref: weakref.ReferenceType[torch.Tensor]
    data_ptr: int
    shape: tuple[int, ...]
    dtype: torch.dtype
    device: torch.device
    version: int
    amax: torch.Tensor


@dataclass(slots=True)
class _CachedGroupBinding:
    checks: tuple[tuple[weakref.ReferenceType[torch.Tensor], int, int], ...]
    shape: torch.Size
    dtype: torch.dtype
    device: torch.device
    amaxes: tuple[torch.Tensor, ...]
    ptr_table: torch.Tensor | None = None


@dataclass(slots=True)
class _AmaxCacheState:
    enabled: bool | None = None
    config: NVFP4QDQConfig | None = None
    entries: dict[int, _CachedAmaxEntry] = field(default_factory=dict)
    groups: dict[tuple[int, ...], _CachedGroupBinding] = field(default_factory=dict)


_AMAX_CACHE_VAR: contextvars.ContextVar[_AmaxCacheState | None] = contextvars.ContextVar(
    "megatron_nvfp4_fake_qat_amax_cache", default=None
)


def _group_matches(weight_tensors: Sequence[torch.Tensor], cached: _CachedGroupBinding) -> bool:
    shape = cached.shape
    dtype = cached.dtype
    device = cached.device
    for weight, (ref, ptr, version) in zip(weight_tensors, cached.checks, strict=True):
        cached_weight = ref()
        if (
            cached_weight is None
            or cached_weight is not weight
            or weight.is_inference()
            or weight._version != version
            or weight.data_ptr() != ptr
            or weight.shape != shape
            or weight.dtype is not dtype
            or weight.device != device
            or not weight.is_contiguous()
        ):
            return False
    return True


def _is_homogeneous_cuda_group(weight_tensors: Sequence[torch.Tensor]) -> bool:
    first = weight_tensors[0]
    if not first.is_cuda or not first.is_contiguous():
        return False
    first_shape = first.shape
    first_dtype = first.dtype
    first_device = first.device
    return all(
        w.is_cuda
        and w.is_contiguous()
        and w.shape == first_shape
        and w.dtype is first_dtype
        and w.device == first_device
        for w in weight_tensors[1:]
    )


@contextmanager
def nvfp4_fake_qat_amax_cache() -> Iterator[None]:
    """Reuse per-expert FP32 weight amaxes and pointer tables across immutable-weight forwards.

    Weights do not change across microbatches or activation-recomputation forwards inside a single
    forward-only or forward-backward pass. Caching each expert weight's scalar FP32 ``amax`` and
    (for homogeneous groups with ``E > 8``) its caller-owned ``int64`` device ``ptr_table`` avoids
    re-reading weights to recompute amaxes and collapses steady-state ``E > 8`` grouped launches to
    one single cuDNN Frontend kernel launch with zero H2D copies.

    Entries hold only weak references to weight tensors and verify
    ``(identity, data_ptr, shape, dtype, device, _version)`` on every lookup so in-place mutations
    or address reuse always invalidate safely. All entries are cleared unconditionally on exit.
    Nested invocations share the enclosing cache.
    """
    if _AMAX_CACHE_VAR.get() is not None:
        yield
        return

    state = _AmaxCacheState()
    token = _AMAX_CACHE_VAR.set(state)
    try:
        yield
    finally:
        state.entries.clear()
        state.groups.clear()
        _AMAX_CACHE_VAR.reset(token)


def _validate_nvfp4_fake_qat_support(
    config: ModelParallelConfig, delay_wgrad_compute: bool, weight_tensors: list[torch.Tensor]
) -> None:
    """Reject NVFP4 fake-QAT paths that replace TE weights with unsafe STE tensors."""
    if os.getenv(_INT4_FAKE_QAT_FLAG, "0") == "1":
        raise RuntimeError(
            f"{NVFP4_FAKE_QAT_FLAG}=1 cannot be combined with {_INT4_FAKE_QAT_FLAG}=1; "
            "enable at most one fake-QAT weight quantization mode."
        )
    if config.gradient_accumulation_fusion:
        raise RuntimeError(
            f"{NVFP4_FAKE_QAT_FLAG}=1 is not supported with "
            "gradient_accumulation_fusion because TE fused wgrad accumulation mutates "
            "Python attributes on the original weight tensors."
        )
    if delay_wgrad_compute:
        raise RuntimeError(
            f"{NVFP4_FAKE_QAT_FLAG}=1 is not supported with delayed wgrad compute because "
            "the delayed TE path mutates Python attributes on the original weight tensors."
        )
    if any(
        hasattr(weight, "__fsdp_param__") or hasattr(weight, "get_main_grad")
        for weight in weight_tensors
    ):
        raise RuntimeError(
            f"{NVFP4_FAKE_QAT_FLAG}=1 is not supported with Megatron FSDP because "
            "FSDP patches weight tensors with main-gradient attributes and methods."
        )


def maybe_fake_quantize_nvfp4_weight_tensors(
    config: ModelParallelConfig, delay_wgrad_compute: bool, weight_tensors: list[torch.Tensor]
) -> list[torch.Tensor]:
    """Optionally apply env-var-gated fused NVFP4 fake QAT to TE grouped-linear weight tensors."""
    state = _AMAX_CACHE_VAR.get()
    if state is not None and state.enabled is not None:
        if not state.enabled:
            return weight_tensors
    else:
        enabled = os.getenv(NVFP4_FAKE_QAT_FLAG, "0") == "1"
        if state is not None:
            state.enabled = enabled
        if not enabled:
            return weight_tensors

    _validate_nvfp4_fake_qat_support(config, delay_wgrad_compute, weight_tensors)
    if not weight_tensors:
        return weight_tensors

    qdq_config = (
        state.config
        if (state is not None and state.config is not None)
        else current_nvfp4_qdq_config()
    )
    if state is not None and state.config is None:
        state.config = qdq_config

    if state is None:
        return fake_nvfp4_quantization_ste_list(weight_tensors, qdq_config)

    num_weights = len(weight_tensors)
    group_key: tuple[int, ...] | None = None
    if num_weights >= 2:
        group_key = tuple(map(id, weight_tensors))
        cached_group = state.groups.get(group_key)
        if cached_group is not None:
            if _group_matches(weight_tensors, cached_group):
                if (
                    num_weights > _INLINE_BATCH_MAX
                    and cached_group.ptr_table is None
                    and not torch.cuda.is_current_stream_capturing()
                ):
                    ptrs = [w.data_ptr() for w in weight_tensors] + [
                        a.data_ptr() for a in cached_group.amaxes
                    ]
                    cached_group.ptr_table = torch.tensor(
                        ptrs, dtype=torch.int64, device=cached_group.device
                    )
                return fake_nvfp4_quantization_ste_list(
                    weight_tensors,
                    qdq_config,
                    amaxes=cached_group.amaxes,
                    ptr_table=cached_group.ptr_table,
                )
            state.groups.pop(group_key, None)

    amaxes: list[torch.Tensor | None] = [None] * num_weights
    resolved_entries: list[_CachedAmaxEntry | None] = [None] * num_weights
    missing_indices: list[int] = []
    missing_weights: list[torch.Tensor] = []
    entries = state.entries
    all_cacheable = True
    for idx, weight in enumerate(weight_tensors):
        if weight.is_inference():
            all_cacheable = False
            missing_indices.append(idx)
            missing_weights.append(weight)
            continue
        entry = entries.get(id(weight))
        entry_weight = None if entry is None else entry.weight_ref()
        if (
            entry is not None
            and entry_weight is not None
            and entry_weight is weight
            and entry.data_ptr == weight.data_ptr()
            and entry.shape == tuple(weight.shape)
            and entry.dtype is weight.dtype
            and entry.device == weight.device
            and entry.version == weight._version
        ):
            amaxes[idx] = entry.amax
            resolved_entries[idx] = entry
        else:
            missing_indices.append(idx)
            missing_weights.append(weight)

    if missing_weights:
        computed = _compute_amaxes_torch(missing_weights)
        for idx, weight, amax in zip(missing_indices, missing_weights, computed, strict=True):
            amaxes[idx] = amax
            if not weight.is_inference():
                entry = _CachedAmaxEntry(
                    weight_ref=weakref.ref(weight),
                    data_ptr=weight.data_ptr(),
                    shape=tuple(weight.shape),
                    dtype=weight.dtype,
                    device=weight.device,
                    version=weight._version,
                    amax=amax,
                )
                entries[id(weight)] = entry
                resolved_entries[idx] = entry

    resolved_amaxes = tuple(amax for amax in amaxes if amax is not None)
    if (
        all_cacheable
        and group_key is not None
        and _is_homogeneous_cuda_group(weight_tensors)
        and len(resolved_amaxes) == num_weights
    ):
        checks = tuple(
            (entry.weight_ref, entry.data_ptr, entry.version)
            for entry in resolved_entries
            if entry is not None
        )
        state.groups[group_key] = _CachedGroupBinding(
            checks=checks,
            shape=weight_tensors[0].shape,
            dtype=weight_tensors[0].dtype,
            device=weight_tensors[0].device,
            amaxes=resolved_amaxes,
        )

    return fake_nvfp4_quantization_ste_list(weight_tensors, qdq_config, amaxes=resolved_amaxes)


__all__ = [
    "NVFP4_FAKE_QAT_FLAG",
    "NVFP4QDQConfig",
    "NVFP4QDQErrorMode",
    "current_nvfp4_qdq_config",
    "fake_nvfp4_quantization_ste",
    "fake_nvfp4_quantization_ste_list",
    "maybe_fake_quantize_nvfp4_weight_tensors",
    "nvfp4_fake_qat_amax_cache",
]
