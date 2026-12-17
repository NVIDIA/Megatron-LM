# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Emerging optimizer registry.

To add a new emerging optimizer:
  1. Define its optimizer class (or import it).
  2. Write its ``_<name>_init_state_fn`` and ``_<name>_config_to_kwargs``.
  3. Add an ``EmergingOptimizerEntry`` to ``_EMERGING_OPTIMIZERS`` at the bottom.
"""

import inspect
import logging
import math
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

from . import muon_clip_fold, muon_fused, muon_step_order, muon_syrk_configs, sinkhorn_fused
from .optimizer_config import ParamKey, ParamPredicate

logger = logging.getLogger(__name__)

try:
    from emerging_optimizers import registry
    from emerging_optimizers.orthogonalized_optimizers import (
        AdaptiveMuon,
        OrthogonalizedOptimizer,
        get_muon_scale_factor,
    )
    from emerging_optimizers.orthogonalized_optimizers.muon_utils import NSCoeffT, newton_schulz_tp

    # It is necessary to import optimizers for the registry to work.
    from emerging_optimizers.scalar_optimizers import Lion  # pylint: disable=unused-import

    HAVE_EMERGING_OPTIMIZERS = True
except ImportError:
    HAVE_EMERGING_OPTIMIZERS = False
    OrthogonalizedOptimizer = object
    AdaptiveMuon = object
    Lion = None

_NoOpWeightUpdateHook = None
if HAVE_EMERGING_OPTIMIZERS:
    try:
        from emerging_optimizers.weight_update_hooks import (
            NoOpWeightUpdateHook as _NoOpWeightUpdateHook,
        )
    except ImportError:  # Releases without weight-update hooks run none.
        pass

SOAP = None
if HAVE_EMERGING_OPTIMIZERS:
    # SOAP moved in 0.5. Keep support for the pinned 0.3 release, and do not
    # disable Muon or Lion when this optional optimizer cannot be imported.
    try:
        try:
            from emerging_optimizers.legacy_soap import SOAP as SOAP
        except ModuleNotFoundError as exc:
            if exc.name != "emerging_optimizers.legacy_soap":
                raise
            from emerging_optimizers.soap import SOAP as SOAP
    except ImportError as exc:
        logger.warning("SOAP is unavailable in emerging_optimizers: %s", exc)

# newton_schulz_tp() gained the use_syrk kwarg in emerging_optimizers 0.4.0. Earlier releases
# expose use_syrk on the non-TP newton_schulz() only, so 0.3.x still rejects it here. Spelled
# ".dev0" so pre-release builds of that line are accepted too, matching how the TE minimums
# elsewhere in the tree are written.
_SYRK_MIN_EO_VERSION = "0.4.0.dev0"
# newton_schulz() accepts batched (3-D) input from this release onward.
_BATCHED_NS_MIN_EO_VERSION = "0.3.0"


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


def _create_emerging_optimizer(config, param_groups, eopt_name, model_chunks, pg_collection):
    """Instantiate an emerging optimizer and return it with its init_state_fn."""
    entry = _EMERGING_OPTIMIZERS[eopt_name]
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


# ===========================================================================
# Shared helpers
# ===========================================================================


def _is_nonlinear_or_embedding(param):
    """True for parameters that should NOT use the emerging optimizer."""
    return getattr(param, 'is_embedding_or_output_parameter', False) or len(param.shape) != 2


def _is_muon_excluded(param):
    """True for parameters excluded from Muon's orthogonalization."""
    return not getattr(param, 'use_muon', True) or _is_nonlinear_or_embedding(param)


def _muon_param_overrides_factory():
    """Keep whole-matrix Sinkhorn updates separate from the scalar fallback."""
    return {
        ParamKey(
            predicate=ParamPredicate(
                name="muon_scalar",
                fn=lambda p: _is_muon_excluded(p) and not getattr(p, 'use_sinkhorn', False),
            )
        ): {'optimizer': 'adam'},
        ParamKey(attr='use_sinkhorn'): {'optimizer': 'sinkhorn', 'wd_mult': 0.0},
    }


def _get_qkv_split_shapes(
    model_cfg, split_qkv_per_head: bool = False
) -> tuple[list[int], list[int]]:
    """Compute optimizer-facing and full logical QKV split shapes.

    Args:
        model_cfg: Transformer config or an owning attention layer's ``QKVLayout`` metadata.
        split_qkv_per_head: Select physical Q, gate (if present), K, and V heads for standard
            QKV, or each content/positional component of every MLA attention head. When false,
            select the projection components that Muon aggregates across all groups.

    Returns:
        ``(split_shapes, logical_split_shapes)``. ``split_shapes`` preserves the optimizer-facing
        representation: one group's widths in projection mode, or the full head/component
        sequence in per-head mode. ``logical_split_shapes`` always contains the selected
        boundaries across the entire logical weight before sharding and padding.
    """
    # Keep attention imports out of optimizer module initialization: optimizer is itself imported
    # while megatron.core is being initialized, whereas this helper runs after model construction.
    from megatron.core.transformer.attention import QKVLayout

    layout = (
        model_cfg
        if isinstance(model_cfg, QKVLayout)
        else QKVLayout.from_transformer_config(model_cfg)
    )
    if split_qkv_per_head:
        split_shapes = list(layout.per_head_split_shapes) * layout.num_groups
        return split_shapes, list(split_shapes)
    split_shapes = list(layout.projection_split_shapes)
    return split_shapes, split_shapes * layout.num_groups


def _qkv_split_groups_are_complete(
    split_shapes: list[int], local_start: int, local_rows: int
) -> bool:
    """Return whether a local row range contains only complete fused QKV groups."""
    split_width = sum(split_shapes)
    if split_width <= 0:
        raise ValueError(f"Muon QKV split shapes must sum to a positive size: {split_shapes}")
    return local_start % split_width == 0 and local_rows % split_width == 0


# ===========================================================================
# Registry – populated below only when emerging_optimizers is installed.
# ===========================================================================

_EMERGING_OPTIMIZERS: Dict[str, EmergingOptimizerEntry] = {}


# ===========================================================================
# Sinkhorn-balanced embedding/output updates (DeepSeek-V4.1 Algorithm 1)
# ===========================================================================


def _inherited(obj, name: str, owner: type) -> bool:
    """Whether ``obj.<name>`` is ``owner``'s method, not overridden by a subclass or instance."""
    return getattr(getattr(obj, name, None), "__func__", None) is getattr(owner, name, None)


class Sinkhorn(OrthogonalizedOptimizer):
    """EMA/Nesterov SGD with EO's row/column balancing and no weight decay.

    Matrices may be complete or carry explicit ``row_shard_*`` metadata. Row-sharded
    matrices use global masking/column statistics without gathering matrix contents.
    LayerWiseDistributedOptimizer assigns each local matrix to one replica owner;
    ordinary DistributedOptimizer's flattened shards cannot be balanced independently.
    TP/GTP-sharded embeddings are not supported yet.
    """

    def __init__(
        self,
        params: ParamsT,
        lr: float = 0.02,
        momentum: float = 0.95,
        eps: float = 1e-20,
        num_normalization_steps: int = 11,
        zero_row_threshold: float = 1e-3,
        extra_scale_factor: float = 0.18,
        pg_collection: Optional[ProcessGroupCollection] = None,
    ):
        # Feature detection is intentional: early 0.5.0a0 builds lack this function.
        # A missing optional Sinkhorn implementation must not disable Muon or Lion.
        try:
            from emerging_optimizers.orthogonalized_optimizers.sinkhorn_utils import (
                sinkhorn_balance,
            )
        except ImportError as exc:
            raise ImportError(
                "Sinkhorn updates require emerging-optimizers with sinkhorn_balance; "
                "update Emerging-Optimizers to a version providing sinkhorn_utils."
            ) from exc

        if pg_collection is not None and get_pg_size(pg_collection.tp) != 1:
            raise ValueError("Sinkhorn updates currently require tensor parallel size 1")
        super().__init__(
            params,
            lr=lr,
            momentum=momentum,
            weight_decay=0.0,
            nesterov=True,
            weight_decay_method='decoupled',
            fp32_matmul_prec='highest',
            scaled_orthogonalize_fn=sinkhorn_balance,
            eps=eps,
            num_normalization_steps=num_normalization_steps,
            zero_row_threshold=zero_row_threshold,
            extra_scale_factor=extra_scale_factor,
        )
        for group in self.param_groups:
            if not 0 <= group['momentum'] < 1:
                raise ValueError('sinkhorn_momentum must be in [0, 1)')
            if not math.isfinite(group['eps']) or group['eps'] <= 0:
                raise ValueError('sinkhorn_eps must be finite and positive')
            steps = group['num_normalization_steps']
            if not isinstance(steps, int) or steps <= 0 or steps % 2 != 1:
                raise ValueError('sinkhorn_num_normalization_steps must be a positive odd integer')
            threshold = group['zero_row_threshold']
            if not math.isfinite(threshold) or threshold < 0:
                raise ValueError('sinkhorn_zero_row_threshold must be finite and nonnegative')
            scale = group['extra_scale_factor']
            if not math.isfinite(scale) or scale <= 0:
                raise ValueError('sinkhorn_extra_scale_factor must be finite and positive')
            if group['weight_decay'] != 0:
                raise ValueError('Sinkhorn updates require zero weight decay')
            for param in group['params']:
                if getattr(param, 'is_gtp_weight_remat', False):
                    raise ValueError('Sinkhorn does not support GTP-sharded weights')
                row_group = getattr(param, 'row_shard_group', None)
                if get_pg_size(row_group) > 1:
                    self._validate_row_partition(param, row_group)
                elif (
                    param.ndim != 2
                    or param.numel() == 0
                    or getattr(param, 'row_shard_local_rows', param.shape[0]) < param.shape[1]
                ):
                    raise ValueError('Sinkhorn requires nonempty 2D weights with rows >= columns')
                param.use_sinkhorn = True

    @staticmethod
    def _validate_row_partition(param, row_group):
        """Check exact, possibly uneven row coverage before owners start collective updates."""
        local = (
            getattr(param, 'row_shard_global_rows', None),
            getattr(param, 'row_shard_start', None),
            tuple(param.shape),
            getattr(param, 'row_shard_local_rows', param.shape[0] if param.ndim else 0),
        )
        shards = [None] * get_pg_size(row_group)
        torch.distributed.all_gather_object(shards, local, group=row_group)
        global_rows = shards[0][0]
        columns = shards[0][2][-1] if len(shards[0][2]) == 2 else 0
        if (
            not isinstance(global_rows, int)
            or columns <= 0
            or global_rows < columns
            or any(
                rows != global_rows
                or not isinstance(start, int)
                or len(shape) != 2
                or shape[1] != columns
                or not isinstance(local_rows, int)
                or not 0 <= local_rows <= shape[0]
                for rows, start, shape, local_rows in shards
            )
        ):
            raise ValueError('Sinkhorn row shards require matching tall logical matrix metadata')
        cursor = 0
        for _, start, _, local_rows in sorted(shards, key=lambda shard: (shard[1], shard[3])):
            if start != cursor:
                raise ValueError('Sinkhorn row shards must cover the logical matrix exactly once')
            cursor += local_rows
        if cursor != global_rows:
            raise ValueError('Sinkhorn row shards must cover the logical matrix exactly once')

    @torch.no_grad()
    def step(self, closure=None):
        """Participate with zero gradients when another row shard has an active update.

        EO skips parameters with grad=None. A shard with no local lookups must still
        contribute its momentum and column statistics, while a globally unused matrix
        should keep the usual no-update semantics.
        """
        if closure is not None:
            raise ValueError('closure is not supported')
        missing_grads = []
        try:
            for group in self.param_groups:
                for param in group['params']:
                    row_group = getattr(param, 'row_shard_group', None)
                    if get_pg_size(row_group) > 1:
                        active = torch.tensor(
                            param.grad is not None, dtype=torch.int32, device=param.device
                        )
                        torch.distributed.all_reduce(
                            active, op=torch.distributed.ReduceOp.MAX, group=row_group
                        )
                        if active.item() and param.grad is None:
                            missing_grads.append(param)
                            param.grad = torch.zeros_like(param)
            if not (sinkhorn_fused.SINKHORN_FUSED and sinkhorn_fused.HAVE_TRITON):
                return super().step()
            return self._step_with_fused_updates()
        finally:
            for param in missing_grads:
                param.grad = None

    def _step_with_fused_updates(self):
        """EO's step loop with the eligible matrices updated by ``sinkhorn_fused``.

        ``MCORE_SINKHORN_FUSED=1``: parameters keep their order, and every other one runs EO's
        own step on a one-parameter view of its group, so the collectives of both kinds of
        update line up across a row-shard group whatever each rank selects.
        """
        for group in self.param_groups:
            self._init_group(group)
            for param in group["params"]:
                if param.grad is None:
                    continue
                if self._fused_update_supported(param, group):
                    self._fused_update(param, group)
                    continue
                param_groups = self.param_groups
                self.param_groups = [{**group, "params": [param]}]
                try:
                    super().step()
                finally:
                    self.param_groups = param_groups
        return None

    def _fused_update_supported(self, param, group) -> bool:
        """Whether the fused kernels compute exactly EO's step body for this parameter.

        EO's body adds weight decay, a pre-update function and a weight-update hook around
        ``orthogonalize``; the fused path needs all three to be no-ops, Nesterov momentum,
        this class's ``orthogonalize`` and plain-number settings. A whole matrix also needs
        what ``sinkhorn_balance`` validates (otherwise the reference raises).
        """
        hook = getattr(self, "_weight_update_hook", None)
        if (
            param.ndim != 2
            or not self.nesterov
            or group["weight_decay"] != 0
            or not (hook is None or type(hook) is _NoOpWeightUpdateHook)
            or not _inherited(self, "_apply_weight_decay_inplace", OrthogonalizedOptimizer)
            or not _inherited(self, "pre_weight_update_fn_inplace", OrthogonalizedOptimizer)
            or not _inherited(self, "post_weight_update_fn_inplace", OrthogonalizedOptimizer)
            or not _inherited(self, "orthogonalize", Sinkhorn)
        ):
            return False
        names = ("lr", "momentum", "eps", "zero_row_threshold", "extra_scale_factor")
        steps = group["num_normalization_steps"]
        if type(steps) is not int or any(type(group[name]) not in (int, float) for name in names):
            return False
        rows, columns = param.shape
        whole_matrix = get_pg_size(getattr(param, "row_shard_group", None)) <= 1 and (
            getattr(param, "row_shard_local_rows", rows) == rows
        )
        if whole_matrix:
            from emerging_optimizers.orthogonalized_optimizers.sinkhorn_utils import (
                sinkhorn_balance,
            )

            eps, threshold = group["eps"], group["zero_row_threshold"]
            if not (
                self.scaled_orthogonalize_fn is sinkhorn_balance
                and rows >= columns > 0
                and steps >= 1
                and steps % 2 == 1
                and math.isfinite(eps)
                and eps > 0
                and math.isfinite(threshold)
                and threshold >= 0
            ):
                return False
        return sinkhorn_fused.fused_step_supported(
            param, param.grad, self.state[param].get("momentum_buffer")
        )

    def _fused_update(self, param, group) -> None:
        """EO's step body for one matrix, fused (see ``sinkhorn_fused``)."""
        row_group = getattr(param, "row_shard_group", None)
        distributed = get_pg_size(row_group) > 1
        local_rows = getattr(param, "row_shard_local_rows", param.shape[0])
        sinkhorn_fused.fused_sinkhorn_step(
            param,
            param.grad,
            self.state[param]["momentum_buffer"],
            lr=group["lr"],
            momentum=group["momentum"],
            eps=group["eps"],
            num_normalization_steps=group["num_normalization_steps"],
            zero_row_threshold=group["zero_row_threshold"],
            extra_scale_factor=group["extra_scale_factor"],
            local_rows=local_rows,
            mean_rows=param.row_shard_global_rows if distributed else local_rows,
            row_group=row_group if distributed else None,
        )

    def orthogonalize(self, p: torch.Tensor, grad: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        """Balance the Nesterov update to unit row RMS, then apply the paper's gamma."""
        row_group = getattr(p, 'row_shard_group', None)
        local_rows = getattr(p, 'row_shard_local_rows', grad.shape[0])
        distributed = get_pg_size(row_group) > 1
        if distributed or local_rows != grad.shape[0]:
            eps = kwargs['eps']
            update = grad[:local_rows].to(dtype=torch.float32, copy=True)
            row_norms = torch.linalg.vector_norm(update, dim=1, keepdim=True)
            row_norm_sum = row_norms.sum()
            if distributed:
                torch.distributed.all_reduce(row_norm_sum, group=row_group)
            mean_row_norm = row_norm_sum / (p.row_shard_global_rows if distributed else local_rows)
            update.masked_fill_(row_norms <= kwargs['zero_row_threshold'] * mean_row_norm, 0)
            update.div_(row_norms.add_(eps))
            for _ in range((kwargs['num_normalization_steps'] - 1) // 2):
                column_norms = update.square().sum(dim=0, keepdim=True)
                if distributed:
                    torch.distributed.all_reduce(column_norms, group=row_group)
                update.div_(column_norms.sqrt_().add_(eps))
                row_norms = torch.linalg.vector_norm(update, dim=1, keepdim=True)
                update.div_(row_norms.add_(eps))
            result = torch.zeros_like(grad)
            result[:local_rows] = (
                update.mul_(math.sqrt(grad.shape[1]))
                .to(grad.dtype)
                .mul_(kwargs['extra_scale_factor'])
            )
            return result
        return self.scaled_orthogonalize_fn(
            grad,
            eps=kwargs['eps'],
            num_normalization_steps=kwargs['num_normalization_steps'],
            zero_row_threshold=kwargs['zero_row_threshold'],
        ).mul_(kwargs['extra_scale_factor'])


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
        split_qkv_per_head: bool = False,
        is_qkv_fn: Callable[[torch.Tensor], bool] | None = None,
        qkv_split_shapes: list[int] | None = None,
        fp32_matmul_prec: str = "medium",
        coefficient_type: str = "quintic",
        num_ns_steps: int = 5,
        scale_mode: str = "spectral",
        extra_scale_factor: float = 1.0,
        pg_collection: ProcessGroupCollection | None = None,
        tp_mode: Literal["blockwise", "duplicated", "distributed", "auto"] = "duplicated",
        use_syrk: bool = False,
    ) -> None:
        if num_ns_steps < 1:
            raise ValueError(f"num_ns_steps must be at least 1, got {num_ns_steps}")
        if use_syrk and not is_emerging_optimizers_min_version(_SYRK_MIN_EO_VERSION):
            raise ValueError(
                f"use_syrk requires emerging_optimizers >= {_SYRK_MIN_EO_VERSION}, but "
                f"{get_emerging_optimizers_version()} is installed. Upgrade "
                "emerging_optimizers or drop --muon-use-syrk."
            )
        if use_syrk:
            # MCORE_MUON_SYRK_FIXED_CONFIGS: tabled SYRK configurations instead of the autotune.
            muon_syrk_configs.maybe_install()
        if split_qkv_per_head and not split_qkv:
            raise ValueError("split_qkv_per_head requires split_qkv=True")
        if scale_mode == "rms":
            if not math.isfinite(extra_scale_factor) or extra_scale_factor <= 0:
                raise ValueError("Muon RMS scaling requires a finite positive extra_scale_factor")
            if any(
                get_pg_size(getattr(pg_collection, name, None)) > 1
                for name in ("tp", "expt_tp", "gtp_remat", "expt_gtp_remat")
            ):
                raise ValueError("Muon RMS scaling currently requires TP=1 and no GTP sharding")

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
            if scale_mode == "rms" and (
                get_pg_size(tp_group) > 1 or tuple(size) != tuple(grad.shape[-2:])
            ):
                raise ValueError("Muon RMS scaling requires a complete, unpadded update matrix")
            # Only forward the kwarg when enabled; older emerging_optimizers do not
            # accept it at all, and __init__ has already rejected use_syrk on those.
            # MCORE_MUON_SYRK_BY_SHAPE keeps the unsharded inputs listed for the GPU on cuBLAS.
            syrk_here = use_syrk and (
                (partition_dim is not None and get_pg_size(tp_group) > 1)
                or muon_syrk_configs.use_syrk_for(grad)
            )
            ns_kwargs = {"use_syrk": True} if syrk_here else {}
            orth_grad = newton_schulz_tp(
                grad,
                steps=num_ns_steps,
                coefficient_type=coefficient_type,
                tp_group=tp_group,
                partition_dim=partition_dim,
                tp_mode="duplicated" if tp_mode_this_group == "blockwise" else tp_mode_this_group,
                **ns_kwargs,
            )
            if scale_mode == "rms":
                # NS returns FP32. Normalize each matrix (each head for batched NS)
                # independently. Rescale first to avoid squaring tiny nonzero updates
                # into zero; all-zero matrices stay zero without a device-host sync.
                maximum = orth_grad.abs().amax(dim=(-2, -1), keepdim=True)
                normalized = orth_grad / maximum.masked_fill(maximum == 0, 1)
                rms = normalized.square().mean(dim=(-2, -1), keepdim=True).sqrt()
                return normalized / rms.masked_fill(rms == 0, 1) * extra_scale_factor
            scale_factor = get_muon_scale_factor(size[0], size[1], mode=scale_mode)
            return orth_grad * scale_factor * extra_scale_factor

        # What MCORE_MUON_FUSED_ELEMENTWISE reproduces (see step); a replaced function has none.
        scaled_orthogonalize_fn.muon_fused_settings = {
            "scale_mode": scale_mode,
            "extra_scale_factor": extra_scale_factor,
            "num_ns_steps": num_ns_steps,
            "coefficient_type": coefficient_type,
            "use_syrk": use_syrk,
        }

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
        self._warned_distributed_qkv_fallback = False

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

    def _get_gtp_remat_group(self, p):
        """Return the GTP-remat process group for a parameter, if configured."""
        is_expert = getattr(p, 'expert_tp', False)
        return resolve_gtp_remat_group(self.pg_collection, is_expert)

    def _warn_distributed_qkv_fallback(self, p):
        """Warn once when a QKV layout cannot use distributed Newton-Schulz."""
        if self.tp_mode != "distributed" or self._warned_distributed_qkv_fallback:
            return
        debug_name = getattr(p, '_debug_name', '')
        log_single_rank(
            logger,
            logging.WARNING,
            "muon_tp_mode='distributed' is not supported for per-head, GTP-rematerialized, "
            "or fragmented QKV splitting"
            + (f", first seen on {debug_name}" if debug_name else "")
            + "; falling back to non-TP Newton-Schulz. Pass --muon-tp-mode duplicated "
            "to make that execution mode explicit.",
        )
        self._warned_distributed_qkv_fallback = True

    def _gather_qkv_grad(self, p, grad, tp_group, expected_rows, gather_gtp=True):
        """Reconstruct a fused QKV gradient and record how to restore its local shard."""
        gathered_grad = grad
        gtp_slice = None
        gtp_remat_group = self._get_gtp_remat_group(p)
        gtp_pad_length = int(getattr(p, "qkv_gtp_pad_length", 0))
        if gtp_pad_length < 0:
            raise RuntimeError(f"Muon QKV GTP padding must be non-negative: {gtp_pad_length}")
        if (
            gather_gtp
            and gtp_remat_group is not None
            and get_pg_size(gtp_remat_group) > 1
            and getattr(p, 'is_gtp_weight_remat', False)
        ):
            gtp_size = get_pg_size(gtp_remat_group)
            gtp_rank = get_pg_rank(gtp_remat_group)
            gtp_local_rows = gathered_grad.shape[0]
            shards = [torch.empty_like(gathered_grad) for _ in range(gtp_size)]
            torch.distributed.all_gather(shards, gathered_grad, gtp_remat_group)
            gathered_grad = torch.cat(shards, dim=0)
            if gtp_pad_length >= gathered_grad.shape[0]:
                raise RuntimeError(
                    "Invalid Muon QKV GTP padding after gathering: "
                    f"pad_length={gtp_pad_length}, gathered_rows={gathered_grad.shape[0]}"
                )
            if gtp_pad_length > 0:
                gathered_grad = gathered_grad[:-gtp_pad_length]
            gtp_slice = (gtp_rank, gtp_local_rows, gtp_pad_length)
        elif gtp_pad_length > 0:
            raise RuntimeError(
                "Muon QKV has GTP padding but its GTP-remat shards were not gathered"
            )

        tp_slice = None
        if gathered_grad.shape[0] != expected_rows:
            partition_dim = getattr(p, "partition_dim", None)
            if partition_dim != 0 or tp_group is None:
                raise RuntimeError(
                    f"Muon QKV split shape mismatch: grad_shape={tuple(gathered_grad.shape)}, "
                    f"expected_rows={expected_rows}, partition_dim={partition_dim}"
                )
            tp_size = get_pg_size(tp_group)
            if gathered_grad.shape[0] * tp_size != expected_rows:
                raise RuntimeError(
                    "Muon QKV split cannot reconstruct the global tensor: "
                    f"local_grad_shape={tuple(gathered_grad.shape)}, tp_size={tp_size}, "
                    f"expected_rows={expected_rows}"
                )
            tp_rank = get_pg_rank(tp_group)
            tp_local_rows = gathered_grad.shape[0]
            shards = [torch.empty_like(gathered_grad) for _ in range(tp_size)]
            torch.distributed.all_gather(shards, gathered_grad, tp_group)
            gathered_grad = torch.cat(shards, dim=0)
            tp_slice = (tp_rank, tp_local_rows)

        if gathered_grad.shape[0] != expected_rows:
            raise RuntimeError(
                "Muon QKV split shape mismatch after gathering: "
                f"grad_shape={tuple(gathered_grad.shape)}, expected_rows={expected_rows}"
            )
        return gathered_grad, tp_slice, gtp_slice

    @staticmethod
    def _restore_local_qkv_grad(gathered_grad, tp_slice, gtp_slice):
        """Restore the TP and GTP-remat shards recorded by ``_gather_qkv_grad``."""
        if tp_slice is not None:
            tp_rank, tp_local_rows = tp_slice
            gathered_grad = gathered_grad[tp_rank * tp_local_rows : (tp_rank + 1) * tp_local_rows]
        if gtp_slice is not None:
            gtp_rank, gtp_local_rows, gtp_pad_length = gtp_slice
            if gtp_pad_length > 0:
                gathered_grad = torch.nn.functional.pad(gathered_grad, (0, 0, 0, gtp_pad_length))
            gathered_grad = gathered_grad[
                gtp_rank * gtp_local_rows : (gtp_rank + 1) * gtp_local_rows
            ]
        return gathered_grad.contiguous()

    def _orthogonalize_split_qkv(self, grad, split_shapes, orthogonalize_fn):
        """Split and reconstruct Megatron's interleaved fused QKV update."""
        if grad.ndim != 2:
            raise RuntimeError(f"Muon QKV gradient must be 2D, got {grad.ndim}D")
        if not split_shapes or any(size <= 0 for size in split_shapes):
            raise RuntimeError(f"Muon QKV split shapes must be positive: {split_shapes}")
        split_width = sum(split_shapes)
        if self.split_qkv_per_head:
            if grad.shape[0] != split_width:
                raise RuntimeError(
                    f"Muon per-head QKV split shape mismatch: grad_shape={tuple(grad.shape)}, "
                    f"split_shapes={split_shapes}"
                )
            if len(set(split_shapes)) == 1:
                # A 3D input selects Emerging-Optimizers' batched Newton-Schulz path.
                if not is_emerging_optimizers_min_version(_BATCHED_NS_MIN_EO_VERSION):
                    raise ValueError(
                        "Muon batched per-head Newton-Schulz requires emerging-optimizers >= "
                        f"{_BATCHED_NS_MIN_EO_VERSION}, but "
                        f"{get_emerging_optimizers_version()} is installed. Upgrade "
                        "emerging-optimizers or disable --muon-split-qkv-per-head."
                    )
                head_rows = split_shapes[0]
                return orthogonalize_fn(grad.view(len(split_shapes), head_rows, -1)).view_as(grad)
            return torch.cat(
                [orthogonalize_fn(head) for head in torch.split(grad, split_shapes, dim=0)], dim=0
            )

        if grad.shape[0] % split_width != 0:
            raise RuntimeError(
                f"Muon QKV split shape mismatch: grad_shape={tuple(grad.shape)}, "
                f"split_shapes={split_shapes}"
            )
        num_query_groups = grad.shape[0] // split_width
        grouped_grad = grad.view(num_query_groups, split_width, -1)
        projection_grads = torch.split(grouped_grad, split_shapes, dim=1)
        projection_grads = [
            projection.reshape(-1, grad.shape[-1]) for projection in projection_grads
        ]
        projection_grads = [
            orthogonalize_fn(projection).view(num_query_groups, -1, grad.shape[-1])
            for projection in projection_grads
        ]
        return torch.cat(projection_grads, dim=1).view_as(grad)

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

    def scaled_orthogonalize_fn_with_gtp_remat(self, p, grad, tp_group, partition_dim):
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
        """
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
            # Scoped to dense (GTP) weights for now; expert weights keep today's default.
            mode = (
                self._resolve_tp_mode(p.shape[0] * gtp_remat_size, p.shape[1], gtp_remat_size)
                if gtp_active and not is_expert
                else "duplicated"
            )

        if not gtp_active:
            return self.scaled_orthogonalize_fn(
                grad, tp_group, partition_dim, tp_mode_this_group=mode
            )

        gtp_rank = get_pg_rank(gtp_remat_group)
        pad_length = getattr(p, 'pad_length', 0)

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
            result = self.scaled_orthogonalize_fn(
                self._strip_pad(gathered_grad, pad_length),
                tp_group,
                partition_dim,
                tp_mode_this_group=mode,
            )
            result = self._restore_pad(result, pad_length)
            reshard_size = result.size(0) // gtp_remat_size
            return result[gtp_rank * reshard_size : (gtp_rank + 1) * reshard_size].contiguous()

        # distributed: NS via the small-Gram all-reduce (no redundant full-matrix NS).
        # Keep physical padding rows for the collective, but exclude them from Muon's
        # shape-based scale.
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

    def _orthogonalize_qkv_per_head(self, p, grad, tp_group):
        """Orthogonalize every Q, gate, K, and V head independently.

        Reconstruct GTP-remat and TP dimension 0 before splitting whenever rows are
        sharded, so heads crossing rank boundaries remain complete and every rank makes
        the same collective-participation decision.
        """
        self._warn_distributed_qkv_fallback(p)
        qkv_split_shapes = getattr(p, "qkv_split_shapes_global", None)
        if qkv_split_shapes is None:
            # Direct callers may still provide rank-local parameter splits alongside
            # global constructor splits. Sharding is group-wide; a local row count
            # must never decide whether an individual rank joins reconstruction.
            gtp_group = self._get_gtp_remat_group(p)
            rows_are_sharded = (
                getattr(p, "partition_dim", None) == 0
                and tp_group is not None
                and get_pg_size(tp_group) > 1
            ) or (
                getattr(p, "is_gtp_weight_remat", False)
                and gtp_group is not None
                and get_pg_size(gtp_group) > 1
            )
            if not rows_are_sharded:
                qkv_split_shapes = getattr(p, "qkv_split_shapes", None)
        if qkv_split_shapes is None:
            qkv_split_shapes = self.qkv_split_shapes
        if qkv_split_shapes is None:
            raise RuntimeError("Muon per-head QKV split requested but qkv_split_shapes is not set")
        if not qkv_split_shapes or any(size <= 0 for size in qkv_split_shapes):
            raise RuntimeError(
                f"Muon per-head QKV split shapes must be positive: {qkv_split_shapes}"
            )

        expected_rows = sum(qkv_split_shapes)
        gathered_grad, tp_slice, gtp_slice = self._gather_qkv_grad(p, grad, tp_group, expected_rows)

        gathered_grad = self._orthogonalize_split_qkv(
            gathered_grad,
            qkv_split_shapes,
            lambda head_grad: self.scaled_orthogonalize_fn(
                head_grad, tp_group=None, partition_dim=None, tp_mode_this_group="duplicated"
            ),
        )

        return self._restore_local_qkv_grad(gathered_grad, tp_slice, gtp_slice)

    def _orthogonalize_global_qkv(self, p, grad, tp_group, split_shapes):
        """Orthogonalize projections after reconstructing their global QKV layout."""
        self._warn_distributed_qkv_fallback(p)
        global_split_shapes = getattr(p, "qkv_split_shapes_global", None)
        if global_split_shapes is None:
            raise RuntimeError("Muon global QKV split requires global split shapes")
        expected_rows = sum(global_split_shapes)
        if expected_rows % sum(split_shapes) != 0:
            raise RuntimeError(
                f"Muon global QKV layout does not contain complete query groups: "
                f"global_split_shapes={global_split_shapes}, split_shapes={split_shapes}"
            )

        gathered_grad, tp_slice, gtp_slice = self._gather_qkv_grad(p, grad, tp_group, expected_rows)
        gathered_grad = self._orthogonalize_split_qkv(
            gathered_grad,
            split_shapes,
            lambda projection_grad: self.scaled_orthogonalize_fn(
                projection_grad, tp_group=None, partition_dim=None, tp_mode_this_group="duplicated"
            ),
        )
        return self._restore_local_qkv_grad(gathered_grad, tp_slice, gtp_slice)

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
            if self.split_qkv_per_head:
                return self._orthogonalize_qkv_per_head(p, grad, tp_group)

            qkv_split_shapes = getattr(p, "qkv_split_shapes", None)
            if qkv_split_shapes is None:
                qkv_split_shapes = self.qkv_split_shapes
            if not qkv_split_shapes:
                raise RuntimeError("Muon QKV split requested but qkv_split_shapes is not set")
            if (
                getattr(p, 'is_gtp_weight_remat', False)
                or getattr(p, "qkv_split_groups_are_complete", None) is False
                or int(getattr(p, "qkv_gtp_pad_length", 0)) > 0
            ):
                return self._orthogonalize_global_qkv(p, grad, tp_group, qkv_split_shapes)
            log_single_rank(
                logger,
                logging.DEBUG,
                f'qkv split grad shape {grad.shape}, split shapes {qkv_split_shapes}',
            )
            grad = self._orthogonalize_split_qkv(
                grad,
                qkv_split_shapes,
                lambda projection_grad: self.scaled_orthogonalize_fn_with_gtp_remat(
                    p, projection_grad, tp_group, partition_dim
                ),
            )
        else:
            grad = self.scaled_orthogonalize_fn_with_gtp_remat(p, grad, tp_group, partition_dim)
        return grad

    @torch.no_grad()
    def step(self, closure: Optional[Callable] = None) -> Optional[float]:
        """Emerging-Optimizers' step, or with ``MCORE_MUON_FUSED_ELEMENTWISE=1`` the same step
        with the elementwise work of eligible matrices fused (see ``muon_fused``)."""
        if not (muon_fused.MUON_FUSED_ELEMENTWISE and muon_fused.HAVE_TRITON):
            muon_clip_fold.clip_all_pending(self)  # A clip folded before the switch went off.
            return super().step(closure)
        if closure is not None:
            raise ValueError("closure is not supported")
        return self._step_with_fused_elementwise()

    def _step_with_fused_elementwise(self):
        """EO's step loop with the eligible matrices updated by ``muon_fused``.

        Parameters keep their order (``MCORE_MUON_STEP_REORDER``: GPU-heavy and host-heavy
        matrices interleaved by estimated GPU time, at TP 1 without GTP; see ``muon_step_order``),
        and every other one runs EO's own step on a one-parameter view of its group, so the
        collectives of the reference path (TP and GTP gathers) line up across ranks whatever each
        rank selects. A gradient whose clip was folded into this step (``MCORE_MUON_CLIP_FOLD``)
        is multiplied in the momentum pass, or by TE's clip kernel right before EO's step.
        """
        for group, param in muon_step_order.step_order(self):
            if param.grad is None:
                continue
            plan = self._fused_elementwise_plan(param, group)
            if plan is not None:
                self._fused_elementwise_update(param, group, *plan)
                continue
            muon_clip_fold.clip_before_reference_step(self, param)
            param_groups = self.param_groups
            self.param_groups = [{**group, "params": [param]}]
            try:
                super().step()
            finally:
                self.param_groups = param_groups
        muon_clip_fold.drop_pending(self)
        return None

    def _fused_elementwise_plan(self, param, group):
        """``(shape, decay_alpha)`` if the fused kernels compute exactly EO's step for ``param``.

        ``shape`` is the view of the Nesterov matrix that the reference orthogonalizes (the
        parameter's shape, or [heads, head rows, columns] for a per-head QKV split) and
        ``decay_alpha`` the alpha of the weight decay ``p.add_(p, alpha)`` (None without).
        None when anything differs from the case the kernels reproduce: RMS scaling of this
        class's ``scaled_orthogonalize_fn``; no-op update hooks and functions; plain-number
        settings; an unsharded matrix (TP size 1, no GTP) whose ``orthogonalize`` reaches one
        unsharded Newton-Schulz call; FP32 contiguous CUDA tensors.
        """
        hook = getattr(self, "_weight_update_hook", None)
        if (
            not self._fused_elementwise_optimizer_ok()
            or not (
                hook is None
                or (_NoOpWeightUpdateHook is not None and type(hook) is _NoOpWeightUpdateHook)
            )
            or any(type(group[name]) not in (int, float) for name in ("lr", "momentum"))
            or type(group["weight_decay"]) not in (int, float)
            or not muon_fused.tensors_supported(
                param, param.grad, self.state[param].get("momentum_buffer")
            )
        ):
            return None

        lr, weight_decay = group["lr"], group["weight_decay"]
        decay_alpha = None
        if weight_decay != 0.0:
            method = getattr(self, "weight_decay_method", "l2")
            if method == "decoupled":
                decay_alpha = -weight_decay * lr
            elif method == "independent":
                decay_alpha = -weight_decay
            elif method == "palm":
                decay_alpha = -(weight_decay * lr * lr)
            else:  # "l2" changes the gradient before the momentum update.
                return None

        if self.pg_collection:
            tp_group = (
                self.pg_collection.expt_tp
                if getattr(param, 'expert_tp', False)
                else self.pg_collection.tp
            )
        else:
            tp_group = None
        if get_pg_size(tp_group) != 1:
            return None
        gtp_group = self._get_gtp_remat_group(param) if self.pg_collection else None
        if getattr(param, 'is_gtp_weight_remat', False) and get_pg_size(gtp_group) > 1:
            return None

        if self.split_qkv and self.is_qkv_fn(param):  # type: ignore[misc]
            shape = self._fused_qkv_head_shape(param)
        else:
            partition_dim = (
                None if self.tp_mode == "blockwise" else getattr(param, "partition_dim", None)
            )
            if partition_dim == -1:
                partition_dim = None
            # newton_schulz_tp validates the mode against partition_dim before its
            # unsharded fallback; leave invalid combinations to the reference to raise.
            ns_mode = "duplicated" if self.tp_mode in ("blockwise", "auto") else self.tp_mode
            if partition_dim is not None and (
                ns_mode not in ("duplicated", "distributed")
                or (ns_mode == "distributed" and partition_dim not in (0, 1))
            ):
                return None
            shape = tuple(param.shape)
        if shape is None:
            return None
        return shape, decay_alpha

    def _fused_elementwise_optimizer_ok(self) -> bool:
        """The optimizer-level conditions of the fused path (checked once per optimizer): RMS
        scaling by this class's ``scaled_orthogonalize_fn``, a Newton-Schulz configuration that
        ``muon_fused`` reproduces, and no overridden update or orthogonalization method."""
        cached = self.__dict__.get("_muon_fused_optimizer_ok")
        if cached is not None:
            return cached
        settings = getattr(self.scaled_orthogonalize_fn, "muon_fused_settings", None)
        ok = (
            settings is not None
            and settings["scale_mode"] == "rms"
            and muon_fused.newton_schulz_supported(
                settings["coefficient_type"], settings["num_ns_steps"], settings["use_syrk"]
            )
            and all(
                _inherited(self, name, OrthogonalizedOptimizer)
                for name in (
                    "_apply_weight_decay_inplace",
                    "pre_weight_update_fn_inplace",
                    "post_weight_update_fn_inplace",
                )
            )
            and all(
                getattr(type(self), name, None) is getattr(TensorParallelMuon, name, None)
                and name not in vars(self)
                for name in (
                    "orthogonalize",
                    "scaled_orthogonalize_fn_with_gtp_remat",
                    "_orthogonalize_qkv_per_head",
                    "_gather_qkv_grad",
                    "_orthogonalize_split_qkv",
                    "_restore_local_qkv_grad",
                )
            )
        )
        self.__dict__["_muon_fused_optimizer_ok"] = ok
        return ok

    def _fused_qkv_head_shape(self, param):
        """[heads, head rows, columns] of an unsharded per-head QKV split, as
        ``_orthogonalize_qkv_per_head`` and ``_orthogonalize_split_qkv`` reshape it; None for
        projection splits, uneven heads, padding and the layouts the reference rejects."""
        if not self.split_qkv_per_head or param.dim() != 2:
            return None
        split_shapes = getattr(param, "qkv_split_shapes_global", None)
        if split_shapes is None:
            # Rows are not sharded here (TP size 1, no GTP), so the rank-local split applies.
            split_shapes = getattr(param, "qkv_split_shapes", None)
        if split_shapes is None:
            split_shapes = self.qkv_split_shapes
        if (
            not split_shapes
            or any(type(size) is not int or size <= 0 for size in split_shapes)
            or len(set(split_shapes)) != 1
            or sum(split_shapes) != param.shape[0]
            or int(getattr(param, "qkv_gtp_pad_length", 0)) != 0
            or not is_emerging_optimizers_min_version(_BATCHED_NS_MIN_EO_VERSION)
        ):
            return None
        heads, head_rows, cols = len(split_shapes), split_shapes[0], param.shape[1]
        # The reference views the transposed per-head result back as the parameter, which
        # fails for more than one head.
        if heads > 1 and head_rows > cols:
            return None
        return heads, head_rows, cols

    def _fused_elementwise_update(self, param, group, shape, decay_alpha) -> None:
        """EO's step body for one matrix with Muon's RMS scaling, fused (see ``muon_fused``)."""
        from emerging_optimizers.utils import fp32_matmul_precision

        settings = self.scaled_orthogonalize_fn.muon_fused_settings
        if self.split_qkv and self.is_qkv_fn(param):  # type: ignore[misc]
            self._warn_distributed_qkv_fallback(param)
        nesterov_grad = muon_fused.momentum_update(
            param.grad,
            self.state[param]["momentum_buffer"],
            group["momentum"],
            self.nesterov,
            grad_scale=muon_clip_fold.take(self, param),
        )
        with fp32_matmul_precision(self.fp32_matmul_prec):
            muon_fused.newton_schulz_rms_update(
                param,
                nesterov_grad.view(shape),
                lr=group["lr"],
                decay_alpha=decay_alpha,
                num_ns_steps=settings["num_ns_steps"],
                coefficient_type=settings["coefficient_type"],
                use_syrk=settings["use_syrk"],
                scale=settings["extra_scale_factor"],
            )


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
        split_qkv_per_head: Whether to orthogonalize individual Q, gate, K, and V heads.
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
        split_qkv_per_head: bool = False,
        is_qkv_fn: Callable[[torch.Tensor], bool] | None = None,
        qkv_split_shapes: list[int] | None = None,
        fp32_matmul_prec: str = "medium",
        coefficient_type: str = "quintic",
        num_ns_steps: int = 5,
        scale_mode: str = "spectral",
        extra_scale_factor: float = 1.0,
        pg_collection: ProcessGroupCollection | None = None,
        tp_mode: Literal["blockwise", "duplicated", "distributed", "auto"] = "duplicated",
        use_syrk: bool = False,
        moment2_method: Literal["adamuon", "normuon"] = "adamuon",
        beta2: float = 0.95,
        eps: float = 1e-8,
    ) -> None:
        if scale_mode == "rms":
            raise ValueError("Muon RMS scaling is not supported by AdaptiveMuon")
        TensorParallelMuon.__init__(
            self,
            params,
            lr=lr,
            momentum=momentum,
            nesterov=nesterov,
            weight_decay=weight_decay,
            use_decoupled_weight_decay=use_decoupled_weight_decay,
            split_qkv=split_qkv,
            split_qkv_per_head=split_qkv_per_head,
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


def _muon_config_to_cls(config) -> type:
    """The ``muon`` registry entry's class.

    ``LayerShardedMuon`` when ``muon_tp_mode == 'layer_sharded'`` (a registry-level class
    selector, not a TensorParallelMuon runtime mode), ``TensorParallelMuon`` otherwise.
    """
    if getattr(config, 'muon_tp_mode', 'duplicated') == 'layer_sharded':
        from megatron.core.optimizer.layer_sharded_muon import LayerShardedMuon

        return LayerShardedMuon
    return TensorParallelMuon


def _muon_config_to_kwargs(config, model_chunks, pg_collection) -> dict[str, Any]:
    """Convert OptimizerConfig to TensorParallelMuon constructor kwargs.

    Shared by ``adaptive_muon`` (which layers its own kwargs on top), so it never
    dispatches on ``muon_tp_mode='layer_sharded'``; that lives in
    :func:`_muon_registry_config_to_kwargs`.
    """
    kwargs = _kwargs_from_config(TensorParallelMuon, "muon", config)
    kwargs["is_qkv_fn"] = lambda p: getattr(p, "is_qkv", False)
    kwargs["qkv_split_shapes"], _ = _get_qkv_split_shapes(
        model_chunks[0].config, split_qkv_per_head=kwargs.get("split_qkv_per_head", False)
    )
    kwargs["pg_collection"] = pg_collection
    return kwargs


def _muon_registry_config_to_kwargs(config, model_chunks, pg_collection) -> Dict[str, Any]:
    """``config_to_kwargs`` for the ``muon`` registry entry.

    TensorParallelMuon kwargs, plus LayerShardedMuon's own when
    :func:`_muon_config_to_cls` selects it (the same helper the entry's
    ``config_to_cls`` uses, so class and kwargs cannot disagree).
    """
    kwargs = _muon_config_to_kwargs(config, model_chunks, pg_collection)
    cls = _muon_config_to_cls(config)
    if cls is TensorParallelMuon:
        return kwargs
    # LayerShardedMuon: its own muon-prefixed kwargs (ns_batch_size, concurrent_groups, ...).
    kwargs.update(_kwargs_from_config(cls, "muon", config))
    # 'layer_sharded' selected the class; it is not a TensorParallelMuon mode, so the
    # delegated (empty-homes fallback) path runs the bitwise reference mode instead.
    kwargs["tp_mode"] = "duplicated"
    # No config attr for these: the (gtp_remat, tp) axes come from the collection.
    kwargs["gtp_remat_group"] = getattr(pg_collection, "gtp_remat", None)
    kwargs["tp_group"] = getattr(pg_collection, "tp", None)
    return kwargs


def _adaptive_muon_config_to_kwargs(config, model_chunks, pg_collection) -> Dict[str, Any]:
    """Convert OptimizerConfig to TensorParallelAdaptiveMuon constructor kwargs."""
    kwargs = _muon_config_to_kwargs(config, model_chunks, pg_collection)
    kwargs.update(_kwargs_from_config(TensorParallelAdaptiveMuon, "adaptive_muon", config))
    return kwargs


def _sinkhorn_config_to_kwargs(config, model_chunks, pg_collection) -> Dict[str, Any]:
    """Use Sinkhorn-specific defaults independently of Muon's update settings."""
    kwargs = _kwargs_from_config(Sinkhorn, 'sinkhorn', config)
    kwargs['pg_collection'] = pg_collection
    return kwargs


def _default_adam_based_eopt_config_to_kwargs(
    eopt_name, config, model_chunks, pg_collection
) -> Dict[str, Any]:
    """Convert OptimizerConfig to default emerging optimizer constructor kwargs."""
    optimizer_cls = registry.get_optimizer_cls(eopt_name)
    kwargs = _kwargs_from_config(optimizer_cls, eopt_name, config)
    if "betas" in inspect.signature(optimizer_cls.__init__).parameters:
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
            default_param_overrides=_muon_param_overrides_factory(),
        ),
        "adaptive_muon": EmergingOptimizerEntry(
            optimizer_cls=TensorParallelAdaptiveMuon,
            init_state_fn=_eopt_init_state_fn,
            config_to_kwargs=_adaptive_muon_config_to_kwargs,
            default_param_overrides=_muon_param_overrides_factory(),
        ),
        'sinkhorn': EmergingOptimizerEntry(
            optimizer_cls=Sinkhorn,
            config_to_kwargs=_sinkhorn_config_to_kwargs,
            default_param_overrides={},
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
