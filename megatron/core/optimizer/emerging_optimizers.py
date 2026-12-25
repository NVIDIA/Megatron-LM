# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Emerging optimizer registry.

To add a new emerging optimizer:
  1. Define its optimizer class (or import it).
  2. Write its ``_<name>_init_state_fn`` and ``_<name>_config_to_kwargs``.
  3. Add an ``EmergingOptimizerEntry`` to ``_EMERGING_OPTIMIZERS`` at the bottom.
"""

import inspect
import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Literal, Optional, get_args

import torch
from torch.optim.optimizer import ParamsT

from megatron.core.process_groups_config import ProcessGroupCollection, resolve_gtp_remat_group
from megatron.core.utils import (
    get_emerging_optimizers_version,
    get_pg_rank,
    get_pg_size,
    is_emerging_optimizers_min_version,
    log_single_rank,
)

from ..transformer.qkv_layout import QKVLayout
from .optimizer_config import (
    OptimizerConfig,
    ParamKey,
    ParamPredicate,
    muon_effective_dense_mode,
    muon_effective_expert_tp_mode,
)

from torch.distributed.tensor import DTensor

from megatron.core.distributed.fsdp.src.megatron_fsdp.uneven_dtensor import (
    gather_uneven_dtensor_to_full_tensor,
    update_uneven_dtensor_chunk_metadata,
)

try:
    from emerging_optimizers import registry, utils
    from emerging_optimizers.orthogonalized_optimizers import (
        AdaptiveMuon,
        OrthogonalizedOptimizer,
        get_muon_scale_factor,
    )
    from emerging_optimizers.orthogonalized_optimizers.muon import Muon
    from emerging_optimizers.orthogonalized_optimizers.muon_utils import NSCoeffT, newton_schulz_tp

    # It is necessary to import optimizers for the registry to work.
    # isort: split
    from emerging_optimizers.legacy_soap import SOAP  # pylint: disable=unused-import
    from emerging_optimizers.scalar_optimizers import Lion  # pylint: disable=unused-import

    from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental.muon import FsdpMuon

    HAVE_EMERGING_OPTIMIZERS = True
except ImportError:
    HAVE_EMERGING_OPTIMIZERS = False
    OrthogonalizedOptimizer = object
    AdaptiveMuon = object


logger = logging.getLogger(__name__)

# newton_schulz_tp() gained the use_syrk kwarg in emerging_optimizers 0.4.0. Earlier releases
# expose use_syrk on the non-TP newton_schulz() only, so 0.3.x still rejects it here. Spelled
# ".dev0" so pre-release builds of that line are accepted too, matching how the TE minimums
# elsewhere in the tree are written.
_SYRK_MIN_EO_VERSION = "0.4.0.dev0"
# newton_schulz() accepts a batched (3-D) input from this release on (PR #170); 0.2.0 fails
# inside torch.addmm ("mat1 must be a matrix") on the first step.
_BATCHED_NS_MIN_EO_VERSION = "0.3.0"
# newton_schulz() dispatches 3-D inputs to the batched SYRK step (batched_tsyrk_ex, PR #276)
# from this release on; older releases raise TypeError on a 3-D input with use_syrk.
_BATCHED_SYRK_MIN_EO_VERSION = "0.5.0a0"


def get_supported_coefficient_types() -> tuple[str, ...]:
    """Return the coefficient types supported by the installed emerging_optimizers.

    Reads the members of the ``NSCoeffT`` Literal type so that new types
    added upstream are automatically available without code changes here.
    """
    assert (
        HAVE_EMERGING_OPTIMIZERS
    ), "emerging_optimizers >= 0.2 is required for NSCoeffT. Please install or upgrade it."
    return get_args(NSCoeffT)


def validate_coefficient_type(coefficient_type: str) -> None:
    """Raise ``ValueError`` if *coefficient_type* is not supported."""
    supported = get_supported_coefficient_types()
    if coefficient_type not in supported:
        raise ValueError(
            f"Unsupported muon coefficient type '{coefficient_type}'. "
            f"Supported types: {supported}"
        )


# ===========================================================================
# Registry dataclass and public API
# ===========================================================================


def _eopt_init_state_fn(opt, config=None):
    """Initialize emerging optimizer state for torch_dist checkpoint format."""
    for group in opt.param_groups:
        # Checkpoint init needs state for all parameters, including those without grads yet.
        opt._init_group(group, skip_non_grad_params=False)


def _default_param_overrides_factory() -> Dict[ParamKey, Dict[str, Any]]:
    """Default param overrides: route non-linear/embedding params to Adam."""
    return {
        ParamKey(
            predicate=ParamPredicate(name="nonlinear_or_embedding", fn=_is_nonlinear_or_embedding)
        ): {'optimizer': 'adam'}
    }


@dataclass
class EmergingOptimizerEntry:
    """Everything needed to create and configure an emerging optimizer.

    Attributes:
        optimizer_cls: The torch optimizer class (default when config_to_cls is None).
        init_state_fn: Lazily initialises optimizer state (needed for checkpoint formats).
        config_to_kwargs: ``(config, model_chunks, pg_collection) -> dict`` of constructor kwargs.
        config_to_cls: Optional ``(config) -> type`` callable. When provided, overrides
            ``optimizer_cls`` so the instantiated class can vary based on config (e.g.
            selecting ``LayerShardedMuon`` when ``muon_tp_mode == 'layer_sharded'``).
        default_param_overrides: Per-parameter config overrides applied automatically
            (e.g. route non-linear params to Adam).
    """

    optimizer_cls: type
    init_state_fn: Callable = _eopt_init_state_fn
    config_to_kwargs: Callable | None = None
    config_to_cls: Callable | None = None
    default_param_overrides: Dict[ParamKey, Dict[str, Any]] = field(
        default_factory=_default_param_overrides_factory
    )


def _create_emerging_optimizer(
    config, param_groups, eopt_name, model_chunks, pg_collection, *, is_expert_bucket: bool = False
):
    """Instantiate an emerging optimizer and return it with its init_state_fn.

    ``is_expert_bucket`` marks the expert bucket of a hybrid dense/expert Muon configuration (see
    ``_get_megatron_emerging_optimizer``). Only the ``muon`` entry produces such buckets, and
    its builders take the flag so the bucket gets the class, mode and process-group axes of
    the expert weight family. Every other bucket goes through the entry's registered
    builders unchanged.
    """
    entry = _EMERGING_OPTIMIZERS[eopt_name]
    if is_expert_bucket and eopt_name == 'muon':
        eopt_kwargs = _muon_registry_config_to_kwargs(
            config, model_chunks, pg_collection, is_expert_bucket=True
        )
        optimizer_cls = _muon_config_to_cls(config, is_expert_bucket=True)
    else:
        if entry.config_to_kwargs is not None:
            eopt_kwargs = entry.config_to_kwargs(config, model_chunks, pg_collection)
        else:
            eopt_kwargs = _default_adam_based_eopt_config_to_kwargs(
                eopt_name, config, model_chunks, pg_collection
            )
        optimizer_cls = (
            entry.config_to_cls(config) if entry.config_to_cls is not None else entry.optimizer_cls
        )
    optimizer = optimizer_cls(param_groups, **eopt_kwargs)
    return optimizer, entry.init_state_fn


def _create_fsdp_emerging_optimizer(
    config: OptimizerConfig, param_groups: list[dict[str, Any]]
) -> torch.optim.Optimizer:
    """Build FsdpMuon."""
    kwargs = _kwargs_from_config(Muon, "muon", config)
    kwargs["weight_decay_method"] = "decoupled" if config.decoupled_weight_decay else "l2"
    return FsdpMuon(param_groups, **kwargs)


# ===========================================================================
# Shared helpers
# ===========================================================================


def _is_nonlinear_or_embedding(param):
    """True for parameters that should NOT use the emerging optimizer."""
    return getattr(param, 'is_embedding_or_output_parameter', False) or len(param.shape) != 2


def _is_muon_excluded(param):
    """True for parameters that should use the scalar optimizer instead of Muon."""
    return not getattr(param, 'use_muon', True) or _is_nonlinear_or_embedding(param)


def _get_qkv_split_shapes(model_cfg, split_qkv_per_head: bool = False) -> list[int]:
    """Split shapes of one fused QKV group of ``model_cfg``: per projection or per head."""
    layout = QKVLayout.from_transformer_config(model_cfg)
    if split_qkv_per_head:
        return list(layout.per_head_split_shapes)
    return list(layout.projection_split_shapes)


# ===========================================================================
# Registry – populated below only when emerging_optimizers is installed.
# ===========================================================================

_EMERGING_OPTIMIZERS: Dict[str, EmergingOptimizerEntry] = {}


# ===========================================================================
# Muon
# ===========================================================================


# tp_mode="auto" selects tp_mode per weight (Dense/GTP weights only)
_AUTO_TP_MODES = ("duplicated", "distributed")


@dataclass(frozen=True)
class HardwareProfile:
    """HW spec for different GPU. Use for cost model when selecting TP mode.
    Bandwidths are UNIDIRECTIONAL."""

    bf16_peak_tflops: float  # dense, fp32_matmul_prec = "medium" for now
    bw_intra_gbps: float  # collectives staying inside one NVLink domain
    bw_inter_gbps: float  # collectives crossing domains, over the fabric


_PROFILES = {
    # Keys are matched as a substring of the reported device name ("NVIDIA GB200").
    # Both bandwidths are PER GPU. Only run on GB200 & GB300 for now.
    # TODO: May need to add other HW Spec
    "GB200": HardwareProfile(bf16_peak_tflops=2500.0, bw_intra_gbps=900.0, bw_inter_gbps=100.0),
    "GB300": HardwareProfile(bf16_peak_tflops=2500.0, bw_intra_gbps=900.0, bw_inter_gbps=100.0),
}


def _hardware_profile() -> Optional[HardwareProfile]:
    """Profile for the local GPU, or None when the hardware is not in the registry."""
    try:
        name = torch.cuda.get_device_properties(0).name
    except Exception:  # noqa: BLE001 - no CUDA device: fall back, do not fail
        return None
    return next((prof for key, prof in _PROFILES.items() if key in name), None)


def _select_tp_mode(
    m: int,
    n: int,
    group_size: int,
    steps: int,
    use_syrk: bool,
    elem_size: int,
    communication_crosses_domain: bool,
    profile: Optional[HardwareProfile] = None,
    candidates: tuple[str, ...] = _AUTO_TP_MODES,
) -> str:
    """Cost model for per weight tp_mode selection. Mirrors the op sequence in
    scaled_orthogonalize_fn_with_gtp_remat -- keep in sync.
    """
    min_dim, max_dim = min(m, n), max(m, n)
    m_partitioned = (
        m // group_size
    )  # dist orthogonalizes the [n, m/group_size] shard; transpose is forced
    gram = 1 if use_syrk else 2  # SYRK halves the two gram ops
    # Per NS step: gram X@X.T + gram A@A + GEMM B@X.
    flops = {
        "duplicated": steps
        * (gram * (min_dim * min_dim * max_dim + min_dim**3) + 2 * min_dim * min_dim * max_dim),
        "distributed": steps * (gram * (n * n * m_partitioned + n**3) + 2 * n * n * m_partitioned),
    }
    if profile is None:
        return "duplicated" if communication_crosses_domain else min(candidates, key=flops.get)

    ring_fraction = (
        group_size - 1
    ) / group_size  # ring: each rank moves (group_size-1)/group_size of the buffer
    num_bytes = {
        "duplicated": m * n * elem_size * ring_fraction,  # one all-gather
        "distributed": steps * 2 * n * n * elem_size * ring_fraction,  # gram all-reduce per step
    }
    bw = (profile.bw_inter_gbps if communication_crosses_domain else profile.bw_intra_gbps) * 1e9
    peak = profile.bf16_peak_tflops * 1e12
    cost = {mode: flops[mode] / peak + num_bytes[mode] / bw for mode in candidates}
    return min(candidates, key=cost.get)


class TensorParallelMuon(OrthogonalizedOptimizer):
    """Tensor Parallel Muon optimizer."""

    def __init__(
        self,
        params: ParamsT,
        lr: float = 3e-4,
        momentum: float = 0.95,
        nesterov: bool = True,
        weight_decay: float = 0.01,
        use_decoupled_weight_decay: bool = True,
        split_qkv: bool = False,
        is_qkv_fn: Callable[[torch.Tensor], bool] | None = None,
        qkv_split_shapes: list[int] | None = None,
        fp32_matmul_prec: str = "medium",
        coefficient_type: str = "quintic",
        num_ns_steps: int = 5,
        scale_mode: str = "spectral",
        extra_scale_factor: float = 1.0,
        pg_collection: Optional[ProcessGroupCollection] = None,
        tp_mode: Literal["blockwise", "duplicated", "distributed", "auto"] = "duplicated",
        use_syrk: bool = False,
        split_qkv_per_head: bool = False,
    ) -> None:
        if split_qkv_per_head and not split_qkv:
            raise ValueError("split_qkv_per_head requires split_qkv=True")
        if num_ns_steps < 1:
            raise ValueError(f"num_ns_steps must be at least 1, got {num_ns_steps}")
        if use_syrk and not is_emerging_optimizers_min_version(_SYRK_MIN_EO_VERSION):
            raise ValueError(
                f"use_syrk requires emerging_optimizers >= {_SYRK_MIN_EO_VERSION}, but "
                f"{get_emerging_optimizers_version()} is installed. Upgrade "
                "emerging_optimizers or drop --muon-use-syrk."
            )

        def scaled_orthogonalize_fn(
            grad: torch.Tensor,
            tp_group: torch.distributed.ProcessGroup,
            partition_dim: int | None = None,
            tp_mode_this_group: str = tp_mode,
            scale_shape: tuple[int, int] | None = None,
        ) -> torch.Tensor:
            log_single_rank(
                logger,
                logging.DEBUG,
                f'Orthogonalizing grad with {num_ns_steps} steps, '
                f'{coefficient_type} coefficient, '
                f'{scale_mode} scale mode, extra_scale_factor={extra_scale_factor}',
            )
            if scale_shape is None:
                size = [grad.size(-2), grad.size(-1)]
                if partition_dim is not None:
                    size[partition_dim] *= get_pg_size(tp_group)
            else:
                # This overrides only the final Muon scalar; NS still uses grad's physical
                # shape and partition metadata for its collectives.
                size = scale_shape
            # Only forward the kwarg when enabled; older emerging_optimizers do not
            # accept it at all, and __init__ has already rejected use_syrk on those.
            ns_kwargs = {"use_syrk": True} if use_syrk else {}
            orth_grad = newton_schulz_tp(
                grad,
                steps=num_ns_steps,
                coefficient_type=coefficient_type,
                tp_group=tp_group,
                partition_dim=partition_dim,
                tp_mode="duplicated" if tp_mode_this_group == "blockwise" else tp_mode_this_group,
                **ns_kwargs,
            )
            scale_factor = get_muon_scale_factor(size[0], size[1], mode=scale_mode)
            return orth_grad * scale_factor * extra_scale_factor

        self.pg_collection = pg_collection
        self.tp_mode = tp_mode
        self.split_qkv = split_qkv
        self.split_qkv_per_head = split_qkv_per_head
        self.is_qkv_fn = is_qkv_fn
        self.qkv_split_shapes = qkv_split_shapes
        # For the tp_mode="auto" cost model (_resolve_tp_mode / _select_tp_mode).
        self.num_ns_steps = num_ns_steps
        self.use_syrk = use_syrk
        self.elem_size = 2 if fp32_matmul_prec == "medium" else 4  # bf16 vs tf32/fp32
        self._tp_mode_cache: Dict[tuple, str] = {}
        self._hw_profile = _hardware_profile() if tp_mode == "auto" else None
        self._warned_qkv_split_disabled = False

        weight_decay_method = "decoupled" if use_decoupled_weight_decay else "l2"
        # Use explicit class call instead of super() so that subclasses with
        # multiple inheritance (e.g. TensorParallelAdaptiveMuon) don't route
        # through an intermediate class that doesn't accept scaled_orthogonalize_fn.
        OrthogonalizedOptimizer.__init__(
            self,
            params,
            lr,
            momentum,
            nesterov=nesterov,
            weight_decay=weight_decay,
            weight_decay_method=weight_decay_method,
            fp32_matmul_prec=fp32_matmul_prec,
            scaled_orthogonalize_fn=scaled_orthogonalize_fn,
        )

    @staticmethod
    def _all_gather_tensor(t, group, dim):
        """All-gather equal-size shards of ``t`` over ``group`` and concat along ``dim``."""
        shards = [torch.empty_like(t) for _ in range(get_pg_size(group))]
        torch.distributed.all_gather(shards, t.contiguous(), group)
        return torch.cat(shards, dim=dim)

    @staticmethod
    def _strip_pad(t, pad_length):
        """Drop the trailing ``pad_length`` rows of dim 0 (no-op if ``pad_length == 0``)."""
        return t[:-pad_length] if pad_length else t

    @staticmethod
    def _restore_pad(t, pad_length):
        """Re-append ``pad_length`` zero rows to dim 0 (no-op if ``pad_length == 0``)."""
        return torch.nn.functional.pad(t, (0, 0, 0, pad_length)) if pad_length else t

    def _resolve_tp_mode(self, m: int, n: int, group_size: int) -> str:
        """Cached per-shape mode for tp_mode="auto", dense (GTP) weights only.

        communication_crosses_domain=False always: this is only called for dense weights
        (see scaled_orthogonalize_fn_with_gtp_remat), and GTP stays inside one NVLink domain.
        """
        key = (m, n, group_size)
        if key not in self._tp_mode_cache:
            self._tp_mode_cache[key] = _select_tp_mode(
                m,
                n,
                group_size,
                self.num_ns_steps,
                self.use_syrk,
                self.elem_size,
                communication_crosses_domain=False,
                profile=self._hw_profile,
            )
            log_single_rank(
                logger,
                logging.INFO,
                f"muon tp_mode=auto (dense): ({m}, {n}) group_size={group_size} -> "
                f"{self._tp_mode_cache[key]}",
            )
        return self._tp_mode_cache[key]

    def scaled_orthogonalize_fn_with_gtp_remat(
        self, p, grad, tp_group, partition_dim, qkv_split_shapes=None
    ):
        """Orthogonalize a (possibly GTP-sharded) momentum, then reshard.

        When GTP is inactive this is a plain passthrough to ``scaled_orthogonalize_fn``.
        Otherwise, ``mode`` (``self.tp_mode``, or resolved per-weight when
        ``self.tp_mode == "auto"``) controls how GTP sharding is handled:

        - **blockwise**: orthogonalize the local GTP shard independently, no collective.
        - **duplicated**: all-gather over GTP, run whole-matrix NS (TP-aware), reshard.
        - **distributed**: distribute NS over GTP via small-Gram all-reduce. When both
          GTP and TP are active, NS is distributed over the larger group to minimize
          redundant compute; the smaller group is all-gathered beforehand.

        GTP_remat may pad dim 0 for alignment (see gtp_remat_shard_dim0). blockwise and
        duplicated strip the padding before calling scaled_orthogonalize_fn and restore it
        after, since every rank holds a uniform, fully-reconstructed tensor by then.
        distributed keeps the padding needed by its collective, but applies Muon's scale
        factor using the unpadded logical matrix shape.

        ``qkv_split_shapes`` (when set) runs Newton-Schulz on q, k and v separately. The
        split needs the whole matrix, so under GTP it is available on the duplicated path
        only -- blockwise and distributed fall back to whole-matrix NS and warn once.
        """
        if qkv_split_shapes is not None and not qkv_split_shapes:
            raise ValueError(
                "qkv_split_shapes must be None (no split) or non-empty; got an empty sequence"
            )

        # TODO: Clean up code that determines if parameter is a MoE layer and which TP group to use
        is_expert = getattr(p, 'expert_tp', False)
        gtp_remat_group = (
            resolve_gtp_remat_group(self.pg_collection, is_expert) if self.pg_collection else None
        )

        # Parameters with is_gtp_weight_remat=False are not sharded along the
        # GTP process group, and do not require all-gathering prior to
        # orthogonalization.
        gtp_active = (
            gtp_remat_group is not None
            and get_pg_size(gtp_remat_group) > 1
            and getattr(p, 'is_gtp_weight_remat', False)
        )
        gtp_remat_size = get_pg_size(gtp_remat_group) if gtp_active else 1

        mode = self.tp_mode
        if mode == "auto":
            if qkv_split_shapes is not None:
                # Only duplicated can honor a split; the cost model below doesn't know
                # that, so pin it here instead of letting the shape decide.
                mode = "duplicated"
            else:
                # Scoped to dense (GTP) weights for now; expert weights keep today's default.
                mode = (
                    self._resolve_tp_mode(p.shape[0] * gtp_remat_size, p.shape[1], gtp_remat_size)
                    if gtp_active and not is_expert
                    else "duplicated"
                )

        def scaled_orthogonalize_fn_with_qkv_split(grad):
            """Orthogonalize `grad`, splitting [q|k|v] first when `qkv_split_shapes` is not None.

            `grad` is always GTP-unsharded -- GTP is inactive, or the caller has already
            gathered. A GTP row shard would cut q/k/v mid-boundary.
            """
            if qkv_split_shapes is None:
                return self.scaled_orthogonalize_fn(
                    grad, tp_group, partition_dim, tp_mode_this_group=mode
                )
            qkv_rows = sum(qkv_split_shapes)
            if grad.size(0) % qkv_rows != 0:
                raise RuntimeError(
                    f"Muon QKV split shape mismatch: grad_shape={tuple(grad.shape)}, "
                    f"split_shapes={qkv_split_shapes}"
                )
            num_query_groups = grad.size(0) // qkv_rows
            cols = grad.size(-1)
            qkv_grads = torch.split(
                grad.view(num_query_groups, qkv_rows, cols), qkv_split_shapes, dim=1
            )
            qkv_grads = [
                self.scaled_orthogonalize_fn(
                    g.reshape(-1, cols), tp_group, partition_dim, tp_mode_this_group=mode
                ).view(num_query_groups, -1, cols)
                for g in qkv_grads
            ]
            return torch.cat(qkv_grads, dim=1).view(grad.shape)

        if not gtp_active:
            return scaled_orthogonalize_fn_with_qkv_split(grad)

        gtp_rank = get_pg_rank(gtp_remat_group)
        pad_length = getattr(p, 'pad_length', 0)

        if qkv_split_shapes is not None and mode != "duplicated":
            # Fall back, not raise: these configs ran before the qkv fix, so an abort
            # here would break live jobs.
            if not self._warned_qkv_split_disabled:
                self._warned_qkv_split_disabled = True
                debug_name = getattr(p, '_debug_name', '')
                log_single_rank(
                    logger,
                    logging.WARNING,
                    f"Muon: split-QKV is disabled for GTP-sharded qkv weights under "
                    f"tp_mode='{mode}'"
                    + (f" (auto-resolved from '{self.tp_mode}')" if self.tp_mode == "auto" else "")
                    + (f", first seen on {debug_name}" if debug_name else "")
                    + "; blockwise/distributed keep the rows sharded, so the q/k/v "
                    "boundaries are not available on any rank. These weights get "
                    "whole-matrix Newton-Schulz, which is NOT the update rule the same "
                    "model gets at TP1. Pass --muon-tp-mode duplicated for a "
                    "layout-invariant qkv update, or --muon-no-split-qkv to make the "
                    "whole-matrix rule explicit at every layout.",
                )
            qkv_split_shapes = None

        if mode == "blockwise":
            # Local block NS on this rank's GTP row-shard (shape [M/gtp_remat_size, K]):
            # partition_dim=None makes scaled_orthogonalize_fn run a plain Newton-Schulz on
            # the shard with no GTP/TP collective. pad_length can exceed one shard's row
            # count, so only the overlap between this rank's shard and the trailing padded
            # rows of the full tensor is this rank's own padding.
            shard_size = grad.size(0)
            ranks_from_end = gtp_remat_size - 1 - gtp_rank
            local_pad_length = min(shard_size, max(0, pad_length - ranks_from_end * shard_size))
            if local_pad_length == shard_size:
                # Entirely padding: grad is exact zero, and NS(0) = 0.
                return torch.zeros_like(grad)
            result = self.scaled_orthogonalize_fn(
                self._strip_pad(grad, local_pad_length), tp_group, None, tp_mode_this_group=mode
            )
            return self._restore_pad(result, local_pad_length)

        if mode == "duplicated":
            # All-gather over GTP (dim 0), strip/restore padding exactly (every rank now
            # holds the same padded tensor), orthogonalize the whole matrix
            # (scaled_orthogonalize_fn handles any TP sharding per tp_mode), reshard dim 0.
            gathered_grad = self._all_gather_tensor(grad, gtp_remat_group, 0)
            result = scaled_orthogonalize_fn_with_qkv_split(
                self._strip_pad(gathered_grad, pad_length)
            )
            result = self._restore_pad(result, pad_length)
            reshard_size = result.size(0) // gtp_remat_size
            return result[gtp_rank * reshard_size : (gtp_rank + 1) * reshard_size].contiguous()

        # distributed: NS via the small-Gram all-reduce (no redundant full-matrix NS).
        # QKV splitting has already fallen back to this unsplit fused layout above, so
        # pad_length describes grad's full dim-0 layout here. Keep the physical rows for
        # the collective, but exclude them from Muon's shape-based scale.
        scale_shape = None
        if pad_length:
            if grad.shape != p.shape:
                raise RuntimeError(
                    "Distributed GTP Muon padding requires the momentum and parameter "
                    f"layouts to match, got grad={tuple(grad.shape)} and p={tuple(p.shape)}"
                )
            size = [grad.size(-2) * gtp_remat_size - pad_length, grad.size(-1)]
            if partition_dim is not None:
                size[partition_dim] *= get_pg_size(tp_group)
            scale_shape = (size[0], size[1])

        # A momentum with both TP and GTP as sharding axes takes two communication steps: an
        # all-gather that eliminates one axis, then the Gram all-reduce that distributes NS over
        # the other. With GTP as the only sharding axis, the Gram all-reduce is the only
        # communication needed. partition_dim is what says whether TP is a sharding axis here,
        # the same signal scaled_orthogonalize_fn and newton_schulz_tp key off.
        needs_two_step_communication = (
            partition_dim is not None and tp_group is not None and get_pg_size(tp_group) > 1
        )

        if not needs_two_step_communication:
            # GTP is the only sharding axis: distribute NS over it on the local dim-0 row shard.
            return self.scaled_orthogonalize_fn(
                grad,
                gtp_remat_group,
                partition_dim=0,
                tp_mode_this_group=mode,
                scale_shape=scale_shape,
            )

        # GTP + TP: distributed NS can only operate over one (group, dim) at a
        # time. Distribute over the larger group so that the NS GEMMs are sharded
        # across more ranks (less redundant compute), and all-gather the smaller
        # group to eliminate its sharding beforehand.
        tp_size = get_pg_size(tp_group)
        if gtp_remat_size >= tp_size:
            smaller_group, smaller_dim = tp_group, partition_dim
            larger_group, larger_dim = gtp_remat_group, 0
        else:
            smaller_group, smaller_dim = gtp_remat_group, 0
            larger_group, larger_dim = tp_group, partition_dim

        gathered_grad = self._all_gather_tensor(grad, smaller_group, smaller_dim)
        orthogonalized_grad = self.scaled_orthogonalize_fn(
            gathered_grad,
            larger_group,
            larger_dim,
            tp_mode_this_group=mode,
            scale_shape=scale_shape,
        )
        shard_size = orthogonalized_grad.size(smaller_dim) // get_pg_size(smaller_group)
        reshard_rank = get_pg_rank(smaller_group)
        return orthogonalized_grad.narrow(
            smaller_dim, reshard_rank * shard_size, shard_size
        ).contiguous()

    def _orthogonalize_qkv_per_head(self, p, grad, head_split_shapes):
        """Orthogonalize every head of a split QKV weight on its own.

        ``head_split_shapes`` partitions one group (a query group, or an MLA head) of the
        TP-local rows. TP shards hold complete groups, so heads never cross a TP boundary;
        GTP_remat shards may, so every rank of a GTP_remat-sharded weight gathers the TP-local
        rows first, whichever heads its own shard happens to cut. Heads of equal width are
        orthogonalized in one batched Newton-Schulz when the installed emerging-optimizers
        supports it. The result does not depend on TP, GTP or ``tp_mode``.
        """
        is_expert = getattr(p, 'expert_tp', False)
        gtp_remat_group = (
            resolve_gtp_remat_group(self.pg_collection, is_expert) if self.pg_collection else None
        )
        gtp_active = (
            gtp_remat_group is not None
            and get_pg_size(gtp_remat_group) > 1
            and getattr(p, 'is_gtp_weight_remat', False)
        )
        pad_length = getattr(p, 'pad_length', 0) if gtp_active else 0
        rows = grad
        if gtp_active:
            rows = self._strip_pad(self._all_gather_tensor(grad, gtp_remat_group, 0), pad_length)

        group_rows = sum(head_split_shapes)
        if rows.size(0) % group_rows != 0:
            raise RuntimeError(
                f"Muon per-head QKV split shape mismatch: rows={rows.size(0)}, "
                f"head_split_shapes={head_split_shapes}"
            )
        num_groups = rows.size(0) // group_rows
        cols = rows.size(-1)
        heads = torch.split(rows.view(num_groups, group_rows, cols), head_split_shapes, dim=1)
        batched = is_emerging_optimizers_min_version(_BATCHED_NS_MIN_EO_VERSION) and (
            not self.use_syrk or is_emerging_optimizers_min_version(_BATCHED_SYRK_MIN_EO_VERSION)
        )

        def orthogonalize_heads(stacked):
            # stacked: [num_heads, head_rows, cols]; plain NS on whole local heads.
            if batched:
                return self.scaled_orthogonalize_fn(stacked, None, None, "duplicated")
            return torch.stack(
                [self.scaled_orthogonalize_fn(h, None, None, "duplicated") for h in stacked]
            )

        orthogonalized = [None] * len(heads)
        for width in dict.fromkeys(head_split_shapes):
            indices = [i for i, w in enumerate(head_split_shapes) if w == width]
            stacked = torch.stack([heads[i] for i in indices], dim=1).reshape(-1, width, cols)
            result = orthogonalize_heads(stacked).view(num_groups, len(indices), width, cols)
            for j, i in enumerate(indices):
                orthogonalized[i] = result[:, j]
        rows = torch.cat(orthogonalized, dim=1).view(-1, cols)

        if gtp_active:
            rows = self._restore_pad(rows, pad_length)
            shard_rows = rows.size(0) // get_pg_size(gtp_remat_group)
            gtp_rank = get_pg_rank(gtp_remat_group)
            rows = rows[gtp_rank * shard_rows : (gtp_rank + 1) * shard_rows]
        return rows.contiguous()

    def orthogonalize(self, p: torch.Tensor, grad: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        """Orthogonalize the momentum.

        Args:
            p: The parameter tensor. It is necessary to pass param tensor in addition to
                momentum because a lot of information is only available in the param tensor,
                attributes for example.
            grad: The momentum tensor.

        Returns:
            The orthogonalized gradient tensor.
        """
        # TODO(deyuf): switch to group
        if self.pg_collection:
            tp_group = (
                self.pg_collection.expt_tp
                if getattr(p, 'expert_tp', False)
                else self.pg_collection.tp
            )
        else:
            tp_group = None
        partition_dim = None if self.tp_mode == "blockwise" else getattr(p, "partition_dim", None)
        if partition_dim == -1:
            partition_dim = None

        # Look up the shapes only. `grad` is still this rank's row shard here, so the
        # split has to wait until the callee has gathered the whole matrix.
        qkv_split_shapes = None
        if self.split_qkv and self.is_qkv_fn(p):  # type: ignore[misc]
            qkv_split_shapes = getattr(p, "qkv_split_shapes", None)
            if qkv_split_shapes is None:
                qkv_split_shapes = self.qkv_split_shapes
            if not qkv_split_shapes:
                raise RuntimeError("Muon QKV split requested but qkv_split_shapes is not set")
            if self.split_qkv_per_head:
                return self._orthogonalize_qkv_per_head(p, grad, qkv_split_shapes)
        grad = self.scaled_orthogonalize_fn_with_gtp_remat(
            p, grad, tp_group, partition_dim, qkv_split_shapes=qkv_split_shapes
        )
        return grad


class FSDPTensorParallelMuon(TensorParallelMuon):
    """TensorParallelMuon for Megatron-FSDP ZeRO-1/2/3.

    M-FSDP shards parameters unevenly across DP ranks; params split at rank
    boundaries must be gathered before Newton-Schulz orthogonalization. Fully
    local params are orthogonalized without any collective.
    """

    # Optimizer-step convention: `@torch.no_grad()` disables autograd around the
    # in-place param updates; `type: ignore[misc]` suppresses mypy's spurious
    # complaint about decorating a non-None-returning function with no_grad.
    @torch.no_grad()  # type: ignore[misc]
    def step(self, closure: Callable | None = None) -> float | None:
        """Muon step for Megatron-FSDP ZeRO-1/2/3.

        Separates collective (AG) and local (NS) work into three phases so that
        no rank is blocked waiting on another rank computing NS to reach AG:
          1. Compute momentum updates locally for all params.
          2. All-gather boundary params — all collectives, no NS interleaved.
          3. Newton-Schulz + weight update locally for all params.
        """
        loss = None if closure is None else closure()

        if not torch.distributed.is_initialized() or torch.distributed.get_world_size() == 1:
            for group in self.param_groups:
                self._init_group(group, skip_non_grad_params=False)
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    self._local_muon_update(p, p.grad, group)
            return loss

        # (param, pre_ns_grad, is_gathered, lr, group_kwargs)
        all_updates: list = []

        # Phase 1: Compute momentum updates (fully local).
        for group in self.param_groups:
            self._init_group(group, skip_non_grad_params=False)
            gather_param_indices = self._get_boundary_gather_param_indices(group)
            lr = group["lr"]
            group_kwargs = {k: v for k, v in group.items() if k != "params"}

            for param_idx, p in enumerate(group["params"]):
                p_local = p.to_local()
                needs_gather = param_idx in gather_param_indices
                if p_local.numel() == 0 and not needs_gather:
                    continue

                state = self.state[p]
                mom_local = state["momentum_buffer"].to_local()

                grad = p.grad
                local_grad = grad.to_local() if grad is not None else torch.zeros_like(mom_local)

                self._apply_weight_decay_inplace(p_local, local_grad, lr, group["weight_decay"])
                mom_local.lerp_(local_grad, 1 - group["momentum"])
                if self.nesterov:
                    pre_ns_grad = local_grad.lerp(mom_local, group["momentum"])
                else:
                    pre_ns_grad = mom_local

                all_updates.append((p, pre_ns_grad, needs_gather, lr, group_kwargs))

        # Phase 2: AG all boundary params — all collectives here, no NS interleaved.
        for i, (p, pre_ns_grad, needs_gather, lr, group_kwargs) in enumerate(all_updates):
            if not needs_gather:
                continue
            pre_ns_grad_dtensor = self._dtensor_from_local_like(p, pre_ns_grad.contiguous())
            full_pre_ns_grad = gather_uneven_dtensor_to_full_tensor(pre_ns_grad_dtensor).to_local()
            all_updates[i] = (p, full_pre_ns_grad, True, lr, group_kwargs)

        # Phase 3: NS orthogonalization and weight update (fully local).
        with utils.fp32_matmul_precision(self.fp32_matmul_prec):
            for p, pre_ns_grad, is_gathered, lr, group_kwargs in all_updates:
                p_local = p.to_local()
                if is_gathered:
                    orth_update = super(FSDPTensorParallelMuon, self).orthogonalize(
                        p, pre_ns_grad, **group_kwargs
                    )
                    sharded_update = self._reshard_full_update_like(p, orth_update)
                    self.pre_weight_update_fn_inplace(p, sharded_update)
                    p.add_(sharded_update, alpha=-lr)
                    self.post_weight_update_fn_inplace(p)
                else:
                    orth_update = (
                        super(FSDPTensorParallelMuon, self)
                        .orthogonalize(p, pre_ns_grad, **group_kwargs)
                        .to(dtype=p_local.dtype)
                    )
                    self.pre_weight_update_fn_inplace(p_local, orth_update)
                    p_local.add_(orth_update, alpha=-lr)
                    self.post_weight_update_fn_inplace(p_local)

        return loss

    def _needs_boundary_gather(self, dtensor: DTensor) -> bool:
        local_tensor = dtensor.to_local()
        return local_tensor.numel() > 0 and tuple(dtensor.shape) != tuple(local_tensor.shape)

    def _get_boundary_gather_param_indices(self, group: Dict[str, Any]) -> set[int]:
        """Return globally-agreed parameter indices that need a boundary all-gather."""
        params = group["params"]
        local_boundary_indices = [
            idx for idx, param in enumerate(params) if self._needs_boundary_gather(param)
        ]

        if not torch.distributed.is_initialized() or torch.distributed.get_world_size() == 1:
            return set(local_boundary_indices)

        world_size = torch.distributed.get_world_size()
        gathered_indices: list[list[int] | None] = [None] * world_size
        torch.distributed.all_gather_object(gathered_indices, local_boundary_indices)
        return {
            idx
            for rank_indices in gathered_indices
            if rank_indices is not None
            for idx in rank_indices
        }

    def _copy_dtensor_chunk_metadata(self, dst: DTensor, src: DTensor) -> None:
        if hasattr(src._local_tensor, "__create_chunk_list__"):
            dst._local_tensor.__create_chunk_list__ = src._local_tensor.__create_chunk_list__
        if hasattr(src._local_tensor, "__create_write_items__"):
            dst._local_tensor.__create_write_items__ = src._local_tensor.__create_write_items__

    def _dtensor_from_local_like(self, value: DTensor, local_tensor: torch.Tensor) -> DTensor:
        dtensor = DTensor.from_local(
            local_tensor=local_tensor,
            device_mesh=value.device_mesh,
            placements=value.placements,
            shape=value.shape,
            stride=value.stride(),
        )
        self._copy_dtensor_chunk_metadata(dtensor, value)
        return dtensor

    def _reshard_full_update_like(self, value: DTensor, full_update: torch.Tensor) -> DTensor:
        if not hasattr(value._local_tensor, "__create_chunk_list__"):
            update_uneven_dtensor_chunk_metadata(value)
        value_metadata = value._local_tensor.__create_chunk_list__()[0]
        slices = tuple(
            slice(offset, offset + size)
            for offset, size in zip(value_metadata.offsets, value_metadata.sizes)
        )
        local_update = full_update[slices].contiguous().to(dtype=value.to_local().dtype)
        return self._dtensor_from_local_like(value, local_update)

    def _local_muon_update(
        self, p: torch.Tensor, grad: torch.Tensor, group: dict[str, Any]
    ) -> None:
        """Local (non-DP) Muon update – identical to OrthogonalizedOptimizer.step body."""
        state = self.state[p]
        self._apply_weight_decay_inplace(p, grad, group["lr"], group["weight_decay"])
        state["momentum_buffer"].lerp_(grad, 1 - group["momentum"])
        if self.nesterov:
            grad = grad.lerp(state["momentum_buffer"], group["momentum"])
        else:
            grad = state["momentum_buffer"]
        with utils.fp32_matmul_precision(self.fp32_matmul_prec):
            group_kwargs = {k: v for k, v in group.items() if k != "params"}
            orth_grad = self.orthogonalize(p, grad, **group_kwargs)
        self.pre_weight_update_fn_inplace(p, orth_grad)
        p.add_(orth_grad, alpha=-group["lr"])
        self.post_weight_update_fn_inplace(p)


class TensorParallelAdaptiveMuon(TensorParallelMuon, AdaptiveMuon):
    """Tensor Parallel Adaptive Muon optimizer.

    This class extends Muon by adding AdamW-style or NorMuon-style second moment
    accumulation after orthogonalization. This idea was first explored in D.E. Carlson,
    E. Collins, Ya-Ping Hsieh, L. Carin, and V. Cevher. *Preconditioned spectral
    descent for deep learning.* In Advances in neural information processing systems 28 (2015).
    The step() method is overridden to include second moment normalization logic.

    Args:
        params: Iterable of parameters to optimize or dicts defining parameter groups.
        lr: Learning rate.
        momentum: The exponential decay rate for momentum.
        nesterov: Whether to use Nesterov momentum.
        weight_decay: Weight decay coefficient.
        use_decoupled_weight_decay: Whether to use decoupled weight decay.
        split_qkv: Whether to split QKV weights for orthogonalization.
        is_qkv_fn: Function to determine if a tensor is a QKV weight.
        qkv_split_shapes: Shapes for splitting QKV weights.
        fp32_matmul_prec: Precision for FP32 matrix multiplication.
        coefficient_type: The type of coefficient set to use for the Newton-Schulz iteration.
        num_ns_steps: The number of iteration steps to use in the Newton-Schulz iteration.
        scale_mode: The type of scale factor to use for the update.
        extra_scale_factor: The additional scale factor to use for the update.
        pg_collection: Process group collection for distributed training.
        tp_mode: Tensor parallel mode ("blockwise", "duplicated", "distributed", or "auto").
        use_syrk: Whether to use the Triton SYRK kernel for the Gram matrix in
            Newton-Schulz. Requires emerging_optimizers >= 0.4.0.
        moment2_method: Method for second moment accumulation ("adamuon" or "normuon").
        beta2: The exponential decay rate for second moment.
        eps: Small constant for numerical stability.
    """

    def __init__(
        self,
        params: ParamsT,
        lr: float = 3e-4,
        momentum: float = 0.95,
        nesterov: bool = True,
        weight_decay: float = 0.01,
        use_decoupled_weight_decay: bool = True,
        split_qkv: bool = False,
        is_qkv_fn: Callable[[torch.Tensor], bool] | None = None,
        qkv_split_shapes: list[int] | None = None,
        fp32_matmul_prec: str = "medium",
        coefficient_type: str = "quintic",
        num_ns_steps: int = 5,
        scale_mode: str = "spectral",
        extra_scale_factor: float = 1.0,
        pg_collection: Optional[ProcessGroupCollection] = None,
        tp_mode: Literal["blockwise", "duplicated", "distributed", "auto"] = "duplicated",
        use_syrk: bool = False,
        split_qkv_per_head: bool = False,
        moment2_method: Literal["adamuon", "normuon"] = "adamuon",
        beta2: float = 0.95,
        eps: float = 1e-8,
    ) -> None:
        TensorParallelMuon.__init__(
            self,
            params,
            lr=lr,
            momentum=momentum,
            nesterov=nesterov,
            weight_decay=weight_decay,
            use_decoupled_weight_decay=use_decoupled_weight_decay,
            split_qkv=split_qkv,
            is_qkv_fn=is_qkv_fn,
            qkv_split_shapes=qkv_split_shapes,
            fp32_matmul_prec=fp32_matmul_prec,
            coefficient_type=coefficient_type,
            num_ns_steps=num_ns_steps,
            scale_mode=scale_mode,
            extra_scale_factor=extra_scale_factor,
            pg_collection=pg_collection,
            tp_mode=tp_mode,
            use_syrk=use_syrk,
            split_qkv_per_head=split_qkv_per_head,
        )
        self.scale_mode = scale_mode
        self.extra_scale_factor = extra_scale_factor
        self.moment2_method = moment2_method

        for group in self.param_groups:
            group.setdefault("beta2", beta2)
            group.setdefault("eps", eps)

    @torch.no_grad()  # type: ignore[misc]
    def step(self, closure: Optional[Callable] = None) -> Optional[float]:
        """Step function"""
        return AdaptiveMuon.step(self, closure)


def _kwargs_from_config(optimizer_cls: type, prefix: str, config) -> Dict[str, Any]:
    """Match ``optimizer_cls.__init__`` parameters to config attributes.

    For each init parameter, looks for ``{prefix}_{name}`` on *config* first,
    then falls back to ``{name}`` (unprefixed).  ``self`` and ``params`` are
    always skipped.
    """
    skip_params = {"self", "params"}
    sig = inspect.signature(optimizer_cls.__init__)
    kwargs: Dict[str, Any] = {}
    for name in sig.parameters:
        if name in skip_params:
            continue
        prefixed = f"{prefix}_{name}"
        if hasattr(config, prefixed):
            kwargs[name] = getattr(config, prefixed)
        elif hasattr(config, name):
            kwargs[name] = getattr(config, name)
    return kwargs


def _muon_bucket_tp_mode(config, is_expert_bucket: bool) -> str:
    """NS mode of one Muon bucket: ``muon_tp_mode`` for the dense bucket, the effective expert
    mode (:func:`muon_effective_expert_tp_mode`) for the expert bucket.

    The bucket flag is the single input every ``muon`` builder keys on, so class, kwargs and
    process-group axes cannot disagree.
    """
    if is_expert_bucket:
        return muon_effective_expert_tp_mode(config)
    return muon_effective_dense_mode(config)


def _muon_config_to_cls(config, is_expert_bucket: bool = False) -> type:
    """The ``muon`` registry entry's class.

    ``LayerShardedMuon`` when the bucket's mode is ``'layer_sharded'`` (a registry-level class
    selector, not a TensorParallelMuon runtime mode), ``TensorParallelMuon`` otherwise. The
    registry calls this without ``is_expert_bucket``, which is the dense bucket and thus the
    non-hybrid behavior; the expert bucket of a hybrid configuration passes
    ``is_expert_bucket=True``.
    """
    if _muon_bucket_tp_mode(config, is_expert_bucket) == 'layer_sharded':
        from megatron.core.optimizer.layer_sharded_muon import LayerShardedMuon

        return LayerShardedMuon
    return TensorParallelMuon


def _muon_config_to_kwargs(config, model_chunks, pg_collection) -> Dict[str, Any]:
    """Convert OptimizerConfig to TensorParallelMuon constructor kwargs.

    Shared by ``adaptive_muon`` (which layers its own kwargs on top), so it never
    dispatches on ``muon_tp_mode='layer_sharded'``; that lives in
    :func:`_muon_registry_config_to_kwargs`.
    """
    kwargs = _kwargs_from_config(TensorParallelMuon, "muon", config)
    kwargs["is_qkv_fn"] = lambda p: getattr(p, "is_qkv", False)
    kwargs["qkv_split_shapes"] = _get_qkv_split_shapes(
        model_chunks[0].config, split_qkv_per_head=kwargs.get("split_qkv_per_head", False)
    )
    kwargs["pg_collection"] = pg_collection
    return kwargs


def _muon_registry_config_to_kwargs(
    config, model_chunks, pg_collection, *, is_expert_bucket: bool = False
) -> dict[str, Any]:
    """``config_to_kwargs`` for the ``muon`` registry entry.

    TensorParallelMuon kwargs, plus LayerShardedMuon's own when
    :func:`_muon_config_to_cls` selects it (the same helper the entry's
    ``config_to_cls`` uses, so class and kwargs cannot disagree).

    ``is_expert_bucket`` selects the expert bucket of a hybrid dense/expert configuration
    (:func:`_create_emerging_optimizer`): its mode is the effective expert mode and its
    LayerShardedMuon defaults to the expert (expt_gtp_remat, expt_tp) axes. The registry
    itself calls this with the default, i.e. for the dense bucket.
    """
    kwargs = _muon_config_to_kwargs(config, model_chunks, pg_collection)
    cls = _muon_config_to_cls(config, is_expert_bucket)
    if cls is TensorParallelMuon:
        if is_expert_bucket:
            # The reflective builder read config.muon_tp_mode; the expert bucket runs its own.
            kwargs["tp_mode"] = _muon_bucket_tp_mode(config, is_expert_bucket)
        return kwargs
    kwargs.update(_kwargs_from_config(cls, "muon", config))
    # Layer sharding routes whole matrices to NS homes and implements no QKV split. An expert
    # bucket owns no QKV: the per-head flag belongs to the dense bucket and is dropped here.
    if kwargs.pop("split_qkv_per_head", False) and not is_expert_bucket:
        raise ValueError("muon_tp_mode='layer_sharded' does not implement per-head split-QKV.")
    # 'layer_sharded' selected the class; it is not a TensorParallelMuon mode, so the
    # delegated (empty-homes fallback) path runs the bitwise reference mode instead.
    kwargs["tp_mode"] = "duplicated"
    # No config attr for these: the axes come from the collection. An expert bucket defaults
    # to the expert axes; per-group NS-home wiring (_wire_layer_sharding_ns_homes) assigns
    # domains group by group regardless, this keeps the fallback consistent.
    if is_expert_bucket:
        kwargs["gtp_remat_group"] = getattr(pg_collection, "expt_gtp_remat", None)
        kwargs["tp_group"] = getattr(pg_collection, "expt_tp", None)
        # Expert weights own no QKV, so there is nothing to split; but muon_split_qkv is one
        # global flag that the dense bucket may keep on, and LayerShardedMuon's constructor
        # rejects split_qkv=True. Pass False so the expert bucket is not refused for it.
        kwargs["split_qkv"] = False
    else:
        kwargs["gtp_remat_group"] = getattr(pg_collection, "gtp_remat", None)
        kwargs["tp_group"] = getattr(pg_collection, "tp", None)
    return kwargs


def _adaptive_muon_config_to_kwargs(config, model_chunks, pg_collection) -> Dict[str, Any]:
    """Convert OptimizerConfig to TensorParallelAdaptiveMuon constructor kwargs."""
    kwargs = _muon_config_to_kwargs(config, model_chunks, pg_collection)
    kwargs.update(_kwargs_from_config(TensorParallelAdaptiveMuon, "adaptive_muon", config))
    return kwargs


def _default_adam_based_eopt_config_to_kwargs(
    eopt_name, config, model_chunks, pg_collection
) -> Dict[str, Any]:
    """Convert OptimizerConfig to default emerging optimizer constructor kwargs."""
    optimizer_cls = registry.get_optimizer_cls(eopt_name)
    kwargs = _kwargs_from_config(optimizer_cls, eopt_name, config)
    sig = inspect.signature(optimizer_cls.__init__)
    if "betas" in sig.parameters:
        kwargs["betas"] = (config.adam_beta1, config.adam_beta2)
    return kwargs


# -----------------------------------------------------------------------
# Register emerging optimizers
# -----------------------------------------------------------------------
_EMERGING_OPTIMIZERS.update(
    {
        'muon': EmergingOptimizerEntry(
            optimizer_cls=TensorParallelMuon,
            init_state_fn=_eopt_init_state_fn,
            config_to_kwargs=_muon_registry_config_to_kwargs,
            config_to_cls=_muon_config_to_cls,
            default_param_overrides={
                ParamKey(predicate=ParamPredicate(name="muon_excluded", fn=_is_muon_excluded)): {
                    'optimizer': 'adam'
                }
            },
        ),
        "adaptive_muon": EmergingOptimizerEntry(
            optimizer_cls=TensorParallelAdaptiveMuon,
            init_state_fn=_eopt_init_state_fn,
            config_to_kwargs=_adaptive_muon_config_to_kwargs,
            default_param_overrides={
                ParamKey(predicate=ParamPredicate(name="muon_excluded", fn=_is_muon_excluded)): {
                    'optimizer': 'adam'
                }
            },
        ),
    }
)

# Register soap with default config
# TODO(skyw): register all emerging optimizers.
if HAVE_EMERGING_OPTIMIZERS:
    for eopt_name in registry.get_optimizer_name_list():
        if eopt_name in _EMERGING_OPTIMIZERS:
            # skip already registered local versions, e.g. TensorParallel versions.
            continue
        _EMERGING_OPTIMIZERS[eopt_name] = EmergingOptimizerEntry(
            optimizer_cls=registry.get_optimizer_cls(eopt_name)
        )
