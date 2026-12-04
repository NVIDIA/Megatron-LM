# Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.

"""Dataclasses for organizing model parallelism and gradient communication process groups."""

import os
import threading
import warnings
from dataclasses import dataclass, field, fields
from functools import partial
from typing import Any, ContextManager, Dict, List, Optional, Sequence, Set, Tuple, Union

import torch

from megatron.core import parallel_state

# The fallbacks first warn in Megatron Core 0.21, so the N+2 policy in
# docs/api-backwards-compatibility-check.md removes them in 0.23. These are the defaults; a
# fallback that starts to warn in a later release passes its own versions to
# warn_global_process_group_fallback, global_process_group_fallback or resolve_process_groups.
_FALLBACK_DEPRECATED_IN = "0.21"
_FALLBACK_REMOVED_IN = "0.23"

# The fallback is reached through subclass constructors, build_module, nn.Module calls and
# autograd functions, so no fixed stacklevel finds the caller. Skipping Megatron Core and torch
# frames attributes the warning to the first frame outside them, i.e. the code that omitted the
# argument.
_FALLBACK_WARNING_SKIP_PREFIXES = (
    os.path.dirname(__file__) + os.sep,
    os.path.dirname(torch.__file__) + os.sep,
)

# Fallbacks that have already warned in this process: (owner, argument) for a fallback to the
# global grid, (owner, argument, "uninitialized") for one that found the grid uninitialized, and
# (owner, "grad_stats_parallel_group", "world") for an optimizer that reduces over WORLD.
_warned_global_process_group_fallbacks: Set[Tuple[str, ...]] = set()

# Fallbacks whose warning this thread is showing, in its "keys" attribute.
_fallback_warnings_in_progress = threading.local()

# ProcessGroupCollection.use_mpu_process_groups() builds a collection from the deprecated
# parallel_state accessors, and is deprecated with them for callers outside Megatron Core.
_USE_MPU_PROCESS_GROUPS_DEPRECATION = (
    "megatron.core.process_groups_config.ProcessGroupCollection.use_mpu_process_groups() is "
    f"deprecated since Megatron Core {parallel_state._ACCESSOR_DEPRECATED_IN} and will be "
    f"removed in {parallel_state._ACCESSOR_REMOVED_IN}. Replace it with the "
    "ProcessGroupCollection that the code which needs the groups receives from its caller, or "
    "with megatron.core.parallel_state.get_registered_process_groups() for the groups that "
    "initialize_model_parallel() or register_process_groups() registered for this run."
)


class ProcessGroupFallbackWarning(FutureWarning):
    """A Megatron Core component fell back to the global process groups in ``parallel_state``.

    It is a ``FutureWarning``, so filters and tests that match ``FutureWarning`` also match it.
    To turn every fallback into an error, for example in CI, call
    ``enable_strict_process_group_fallbacks()`` (training: ``--strict-process-group-fallbacks``),
    or run pytest with
    ``-W error::megatron.core.process_groups_config.ProcessGroupFallbackWarning``. The same option
    passed to ``python`` itself, or set in ``PYTHONWARNINGS``, has no effect: Python resolves it
    before site-packages, and so torch, can be imported, and ignores it with a note on stderr.
    """


def warn_process_group_deprecation(message: str) -> None:
    """Emit a ``FutureWarning`` about a deprecated process-group usage, attributed to the caller.

    Skips Megatron Core and torch frames, so the warning points at the first frame outside them,
    i.e. the code that has to change, however deep the call chain through ``build_module``,
    ``nn.Module`` and autograd frames is. It is not deduplicated here: Python's warning filters
    already show it once per location. Use ``warn_global_process_group_fallback`` for a
    once-per-owner warning.

    The warning is a ``FutureWarning`` because Python hides ``DeprecationWarning`` unless it is
    attributed to ``__main__``, and the callers to reach are libraries and training scripts built
    on Megatron Core.

    Args:
        message: Text of the warning.
    """
    warnings.warn(message, FutureWarning, skip_file_prefixes=_FALLBACK_WARNING_SKIP_PREFIXES)


def warn_global_process_group_fallback(
    owner: str,
    argument: str = "pg_collection",
    *,
    deprecated_in: str = _FALLBACK_DEPRECATED_IN,
    removed_in: str = _FALLBACK_REMOVED_IN,
) -> None:
    """Warn, once per ``owner`` and ``argument``, that a missing argument uses the global grid.

    Callers that omit ``argument`` keep the previous behavior during the deprecation period: the
    caller resolves the groups from ``megatron.core.parallel_state``. That global grid belongs to
    a single model, so the fallback is deprecated and ``argument`` becomes required once the
    fallback is removed (see the N+2 policy in docs/api-backwards-compatibility-check.md and
    docs/developer/parallel-state-deprecation.md).

    The warning is a ``ProcessGroupFallbackWarning``, which is a ``FutureWarning`` because Python
    hides ``DeprecationWarning`` unless it is attributed to ``__main__``, and the callers to reach
    are libraries and training scripts built on Megatron Core.

    Each (``owner``, ``argument``) pair warns once per process, so a caller that omits two
    arguments of one owner hears about both. A warning that a filter turns into an error is not
    recorded, so under an ``error`` filter every fallback raises.

    A fallback outside Megatron Core that then reads the deprecated ``parallel_state`` accessors
    warns with ``global_process_group_fallback`` instead, which keeps those reads from emitting
    a ``ParallelStateDeprecationWarning`` as well.

    Args:
        owner: Name of the class or function whose caller omitted ``argument``.
        argument: Name of the omitted process-group argument.
        deprecated_in: Megatron Core release in which this fallback started to warn.
        removed_in: Megatron Core release that removes this fallback. Under the N+2 policy, a
            fallback that starts to warn after 0.21 passes both versions.
    """
    _warn_fallback_once(
        (owner, argument),
        f"{owner} was called without `{argument}` and falls back to the global process groups "
        "in megatron.core.parallel_state.",
        deprecated_in=deprecated_in,
        removed_in=removed_in,
    )


def global_process_group_fallback(
    owner: str,
    argument: str = "pg_collection",
    *,
    deprecated_in: str = _FALLBACK_DEPRECATED_IN,
    removed_in: str = _FALLBACK_REMOVED_IN,
) -> ContextManager[None]:
    """Warn that a missing argument uses the global grid, and return a block that reads it.

    For a compatibility fallback outside Megatron Core that reads the ``parallel_state``
    accessors for a caller that omitted ``argument``::

        with global_process_group_fallback("my_function", "tp_group"):
            tp_group = parallel_state.get_tensor_model_parallel_group()

    It emits the ``ProcessGroupFallbackWarning`` of ``warn_global_process_group_fallback``. That
    warning reports the fallback, so the deprecated ``parallel_state`` functions called in the
    returned block do not also emit a ``ParallelStateDeprecationWarning`` for each call. The
    fallbacks in Megatron Core need no block: its calls of those functions do not warn.

    Keep the block to the reads of the fallback: a deprecated function that anything else in
    the block calls, at any depth, does not warn either. Under strict mode
    (``enable_strict_process_group_fallbacks``) the warning raises before the block reads the
    grid.

    Args:
        owner: Name of the class or function whose caller omitted ``argument``.
        argument: Name of the omitted process-group argument.
        deprecated_in: Megatron Core release in which this fallback started to warn.
        removed_in: Megatron Core release that removes this fallback.

    Returns:
        A context manager whose block reads the grid without accessor warnings.
    """
    warn_global_process_group_fallback(
        owner, argument, deprecated_in=deprecated_in, removed_in=removed_in
    )
    return parallel_state._deprecated_calls_in_warned_fallback()


def _warn_fallback_once(
    key: Tuple[str, ...], fallback: str, *, deprecated_in: str, removed_in: str
) -> None:
    """Emit a ``ProcessGroupFallbackWarning`` that describes ``fallback``, once per ``key``.

    A warning that a filter turns into an error is not recorded, so under an ``error`` filter
    every fallback raises. A warning hook that reaches the same fallback while its warning is
    shown, in the same thread, does not warn again, so it does not recurse.
    """
    if key in _warned_global_process_group_fallbacks:
        return
    in_progress = vars(_fallback_warnings_in_progress).setdefault("keys", set())
    if key in in_progress:
        return
    in_progress.add(key)
    try:
        warnings.warn(
            f"{fallback} This fallback is deprecated since Megatron Core {deprecated_in} and will "
            f"be removed in {removed_in}; pass the owning model's process groups explicitly.",
            ProcessGroupFallbackWarning,
            skip_file_prefixes=_FALLBACK_WARNING_SKIP_PREFIXES,
        )
    finally:
        in_progress.discard(key)
    _warned_global_process_group_fallbacks.add(key)


def enable_strict_process_group_fallbacks() -> None:
    """Make every global process-group fallback in this process raise instead of warn.

    This installs ``warnings.filterwarnings("error", category=ProcessGroupFallbackWarning)``
    at the front of the filter list, ahead of every filter installed before it, such as the
    ignore filters of ``megatron.rank_log_setup.suppress_duplicate_logs_off_rank0``. Each rank
    that reaches a fallback then raises ``ProcessGroupFallbackWarning``; other warnings are not
    affected. It also forgets which fallbacks already warned in this process, so those raise
    too the next time they are reached.

    Training calls this for ``--strict-process-group-fallbacks``. Other frameworks call it after
    their own warning setup: a filter installed later that also matches this class, for example
    ``warnings.simplefilter("ignore")``, takes precedence again. A ``warnings.catch_warnings()``
    block restores the previous filters on exit, which scopes strict mode to the block.

    Unit tests opt in through pytest, which accepts a dotted class path:
    ``pytest -W error::megatron.core.process_groups_config.ProcessGroupFallbackWarning`` for a
    run, or the same value in the ``filterwarnings`` ini option or marker. ``python -W`` and
    ``PYTHONWARNINGS`` cannot name this class (see ``ProcessGroupFallbackWarning``). A fallback
    that warned in an earlier test of the same process, for example under ``pytest.warns``,
    stays silent under those filters; a test that must catch it calls this function inside
    ``warnings.catch_warnings()``.
    """
    warnings.filterwarnings("error", category=ProcessGroupFallbackWarning)
    _warned_global_process_group_fallbacks.clear()


class ProcessGroupHelperMeta(type):
    """Metaclass to protect virtual_pipeline_model_parallel_size from direct assignment."""

    def __setattr__(cls, name, value):
        if name == 'virtual_pipeline_model_parallel_size':
            raise AttributeError(
                f"Cannot set '{name}' directly. Use set_virtual_pipeline_model_parallel_size() "
                f"method instead."
            )
        super().__setattr__(name, value)


@dataclass
class ProcessGroupCollection:
    """Unified process group collection for transformer model parallelism, gradient communication,
     and finalization.

    Fields use init=False and must be set after instance creation.

    Args:
        # Model Parallelism Groups
        tp: Tensor parallel process group
        pp: Pipeline parallel process group
        mp: Model parallel group (tensor + pipeline)
        embd: Embedding process group
        pos_embd: Position embedding process group
        cp: Context parallel process group
        dynamic_cp: Runtime CP groups keyed by CP size; the full DPxCP domain and
            the singleton CP-off group are included when initialized
        dynamic_tp_cp: TP x runtime-CP groups keyed by CP size (not TP x CP size)
        tp_cp: Tensor and context parallel group
        hcp: Hierarchical context parallel groups
        ep: Expert model parallel group
        expt_tp: Expert tensor parallel group
        tp_ep: Tensor and expert parallel group
        tp_ep_pp: Tensor, expert, and pipeline parallel group
        tp_ep_pp_with_egtp_remat: tp_ep_pp merged across EGTP peers (dense ``mp`` analog);
            identical to ``tp_ep_pp`` when EGTP_remat_size=1

        # Data Parallelism Groups
        dp: Data parallel process group
        dp_gtp_remat: Independent sequences, excluding all context partitions
        dp_cp: Copies of the same dense weight shard, excluding its GTP group
        dp_cp_gtp_remat: Full data-distribution group, dp_cp x gtp_remat;
            identical to dp_cp when GTP_remat_size=1
        expt_dp: Expert data parallel group
        expt_dp_gtp_remat: Full expert data-distribution group, expt_dp x egtp_remat;
            identical to expt_dp when EGTP_remat_size=1
        intra_dp_cp: Intra partial data parallel group
        intra_expt_dp: Intra partial expert data parallel group
        inter_dist_opt: Inter distributed optimizer instance group
        inter_expt_dist_opt: Inter distributed optimizer instance group for expert parameters;
            same as inter_dist_opt unless the expert instance count differs

    Example:
        # Create instance and set needed process groups
        pgs = ProcessGroupCollection()
        pgs.tp = tp_group
        pgs.pp = pp_group
        pgs.dp = dp_group

        # Pass to model components
        model = TransformerModel(..., pg_collection=pgs)
        ddp_model = DistributedDataParallel(..., pg_collection=pgs)
        finalize_model_grads(..., pg_collection=pgs)
    """

    # Model Parallelism Process Groups
    # _TENSOR_MODEL_PARALLEL_GROUP
    tp: torch.distributed.ProcessGroup = field(init=False)

    # _PIPELINE_MODEL_PARALLEL_GROUP
    pp: torch.distributed.ProcessGroup = field(init=False)

    # _MODEL_PARALLEL_GROUP
    mp: torch.distributed.ProcessGroup = field(init=False)

    # _EMBEDDING_GROUP
    embd: torch.distributed.ProcessGroup = field(init=False)

    # _POSITION_EMBEDDING_GROUP
    pos_embd: torch.distributed.ProcessGroup = field(init=False)

    # _CONTEXT_PARALLEL_GROUP
    cp: torch.distributed.ProcessGroup = field(init=False)

    # Runtime groups are selected per microbatch without changing the static CP group.
    dynamic_cp: Dict[int, torch.distributed.ProcessGroup] = field(init=False)

    # The map key is the CP size; each group's size is TP size times that key.
    dynamic_tp_cp: Dict[int, torch.distributed.ProcessGroup] = field(init=False)

    # _TENSOR_AND_CONTEXT_PARALLEL_GROUP
    tp_cp: torch.distributed.ProcessGroup = field(init=False)

    # _HIERARCHICAL_CONTEXT_PARALLEL_GROUPS
    hcp: List[torch.distributed.ProcessGroup] = field(init=False)

    # Expert Parallelism Process Groups
    # _EXPERT_MODEL_PARALLEL_GROUP
    ep: torch.distributed.ProcessGroup = field(init=False)

    # _EXPERT_TENSOR_PARALLEL_GROUP
    expt_tp: torch.distributed.ProcessGroup = field(init=False)

    # _EXPERT_TENSOR_AND_MODEL_PARALLEL_GROUP
    tp_ep: torch.distributed.ProcessGroup = field(init=False)

    # _EXPERT_TENSOR_MODEL_PIPELINE_PARALLEL_GROUP
    tp_ep_pp: torch.distributed.ProcessGroup = field(init=False)

    # _EXPERT_TENSOR_MODEL_PIPELINE_PARALLEL_GROUP_WITH_EGTP — expert "model parallel" group
    # merged across EGTP peers (analog of dense ``mp`` under GTP). Identical to ``tp_ep_pp``
    # when EGTP_remat_size=1.
    tp_ep_pp_with_egtp_remat: torch.distributed.ProcessGroup = field(init=False)

    # _TENSOR_AND_DATA_PARALLEL_GROUP_WITH_CP (spans gtp_remat, like dp)
    tp_dp_cp: torch.distributed.ProcessGroup = field(init=False)

    # Data Parallelism Process Groups
    # _DATA_PARALLEL_GROUP
    dp: torch.distributed.ProcessGroup = field(init=False)

    # _DATA_PARALLEL_GROUP_WITH_GTP_REMAT: independent sample owners. When sequences
    # are partitioned within GTP_remat groups, only the remaining GTP_remat batch
    # shards x DP distribute samples; all context partitions are excluded.
    # Dataloaders shard samples and index their per-rank state by this group.
    dp_gtp_remat: torch.distributed.ProcessGroup = field(init=False)

    # _DATA_PARALLEL_GROUP_WITH_CP: dense weight replicas. When sequences are
    # partitioned within GTP_remat groups, this includes only the CP extent
    # outside the weight-sharding group.
    dp_cp: torch.distributed.ProcessGroup = field(init=False)

    # _DATA_PARALLEL_GROUP_WITH_CP_WITH_GTP_REMAT — the full data-distribution group, DP x CP x
    # gtp_remat. Used where data is split/aggregated across every rank that holds a distinct
    # micro-batch (batch split, num_microbatches, loss/metric reductions, non-gtp param broadcast).
    # Identical to ``dp_cp`` when gtp_remat_size=1.
    dp_cp_gtp_remat: torch.distributed.ProcessGroup = field(init=False)

    # Separate dp_cp communicator for param all-gather (AG/RS overlap)
    dp_cp_ag: torch.distributed.ProcessGroup = field(init=False)

    # _GTP_WEIGHT_REMAT_GROUP
    gtp_remat: torch.distributed.ProcessGroup = field(init=False)

    # _EXPERT_GTP_WEIGHT_REMAT_GROUP
    expt_gtp_remat: torch.distributed.ProcessGroup = field(init=False)

    # MoE layers need expt_dp group for sharded state dict
    # we need this workaround until distributed checkpoint is refactored
    # to have sharded_state_dict can take the PG and pass it down
    # TODO (Hepteract): remove this once distributed checkpoint is refactored
    # _EXPERT_DATA_PARALLEL_GROUP
    expt_dp: torch.distributed.ProcessGroup = field(init=False)

    # _EXPERT_DATA_PARALLEL_GROUP_WITH_EGTP — full expert data-distribution group, expt_dp x
    # egtp_remat. Used for non-egtp expert param broadcast / sharded state dict over the full
    # axis. Identical to ``expt_dp`` when egtp_remat_size=1.
    expt_dp_gtp_remat: torch.distributed.ProcessGroup = field(init=False)

    # _EXPERT_DATA_PARALLEL_GROUP_AG
    expt_dp_ag: torch.distributed.ProcessGroup = field(init=False)

    # _INTRA_PARTIAL_DATA_PARALLEL_GROUP_WITH_CP
    intra_dp_cp: torch.distributed.ProcessGroup = field(init=False)

    # _INTRA_EXPERT_DATA_PARALLEL_GROUP
    intra_expt_dp: torch.distributed.ProcessGroup = field(init=False)

    # Gloo mirrors of the two groups the distributed optimizer shards over (dp_cp and expt_dp,
    # or intra_dp_cp and intra_expt_dp with more than one distributed optimizer instance), used
    # for checkpoint I/O. Each must hold the same ranks, in the same order, as the group it
    # mirrors. May be None when the job was built without Gloo groups (including GTP remat jobs).
    # _INTRA_PARTIAL_DATA_PARALLEL_GROUP_WITH_CP_GLOO
    intra_dp_cp_gloo: Optional[torch.distributed.ProcessGroup] = field(init=False)

    # _INTRA_PARTIAL_EXPERT_DATA_PARALLEL_GROUP_GLOO
    intra_expt_dp_gloo: Optional[torch.distributed.ProcessGroup] = field(init=False)

    # _INTER_PARTIAL_DATA_PARALLEL_GROUP_WITH_CP
    inter_dist_opt: torch.distributed.ProcessGroup = field(init=False)

    # _INTER_PARTIAL_EXPERT_DATA_PARALLEL_GROUP
    inter_expt_dist_opt: torch.distributed.ProcessGroup = field(init=False)

    # _INTRA_DISTRIBUTED_OPTIMIZER_INSTANCE_GROUP
    intra_dist_opt: torch.distributed.ProcessGroup = field(init=False)

    def __init__(self, **kwargs):
        for key in kwargs:
            if key in [field.name for field in fields(self)]:
                setattr(self, key, kwargs[key])
            else:
                raise ValueError(f"Unknown attribute: {key}")

    def __getattr__(self, name: str):
        # Return None for any declared field that was not set during partial construction
        # (e.g. when use_mpu_process_groups is called with a subset of required_pgs).
        if name in {f.name for f in fields(self.__class__)}:
            return None
        raise AttributeError(f"'ProcessGroupCollection' object has no attribute '{name}'")

    def __repr__(self):
        """Return a concise representation showing which process groups exist and their sizes."""
        active_pgs = []
        for field_info in fields(self):
            if field_info.name not in vars(self):
                continue
            pg = getattr(self, field_info.name)
            if pg is None:
                continue
            elif isinstance(pg, list):
                sizes = [g.size() for g in pg]
                active_pgs.append(f"{field_info.name}({sizes})")
            elif isinstance(pg, dict):
                if pg:
                    sizes = {key: group.size() for key, group in sorted(pg.items())}
                    active_pgs.append(f"{field_info.name}({sizes})")
            else:
                active_pgs.append(f"{field_info.name}({pg.size()})")
        return (
            f"ProcessGroupCollection({', '.join(active_pgs)})"
            if active_pgs
            else "ProcessGroupCollection(empty)"
        )

    def __deepcopy__(self, memo):
        """Preserve runtime process-group handles when copying owning configuration objects."""
        memo[id(self)] = self
        return self

    @classmethod
    @parallel_state._deprecated_outside_megatron_core(_USE_MPU_PROCESS_GROUPS_DEPRECATION)
    def use_mpu_process_groups(cls, required_pgs: Optional[List[str]] = None):
        """Build a collection from the global process groups in ``parallel_state``.

        .. warning::
            **This is a backward-compatibility shim, not a migration target.** It reads the
            single global parallel grid from :mod:`megatron.core.parallel_state`, so it carries
            the same global dependency as calling ``parallel_state.get_*_group()`` directly.
            It does not construct or select an independent model's parallel grid.

            New model components should accept a ``ProcessGroupCollection`` from their caller.
            Keep this shim at bootstrap boundaries. A fallback for existing callers uses
            ``resolve_process_groups()`` in Megatron Core, or a
            ``global_process_group_fallback()`` block outside it. See
            ``docs/developer/parallel-state-deprecation.md``.

        These are the groups registered with parallel_state.register_process_groups(), which
        initialize_model_parallel() calls. Each call returns a new collection; dp_cp_ag and
        expt_dp_ag are None.

        Deprecated since Megatron Core 0.21 and removed in 0.23: called from outside Megatron
        Core, it emits a ``ParallelStateDeprecationWarning`` once per call site, except in the
        block of ``global_process_group_fallback()``. Pass the model's collection to the code
        that needs it instead, or read the registered one with
        ``parallel_state.get_registered_process_groups()``, which returns that collection
        itself rather than a new one; set fields on a ``copy.copy()`` of it.

        Args:
            required_pgs (List[str], optional): List of process group names to initialize.
                If None, pull all default process groups. Each string should correspond to
                one of the dataclass process group attributes.
        """
        # Get all available process groups
        all_pgs = {field.name for field in fields(cls)}

        # If no specific process groups requested, use all
        if required_pgs is None:
            required_pgs = list(all_pgs)

        # Validate requested process groups
        invalid_pgs = [pg for pg in required_pgs if pg not in all_pgs]
        if invalid_pgs:
            raise ValueError(f"Invalid process groups requested: {invalid_pgs}")

        # Mapping of attribute names to their initialization functions
        pg_to_func = {
            'tp': partial(parallel_state.get_tensor_model_parallel_group, check_initialized=False),
            'pp': partial(
                parallel_state.get_pipeline_model_parallel_group, check_initialized=False
            ),
            'mp': partial(parallel_state.get_model_parallel_group, check_initialized=False),
            'cp': partial(parallel_state.get_context_parallel_group, check_initialized=False),
            'dynamic_cp': parallel_state.get_dynamic_data_context_parallel_group_map,
            'dynamic_tp_cp': parallel_state.get_dynamic_tensor_data_context_parallel_group_map,
            'tp_cp': partial(
                parallel_state.get_tensor_and_context_parallel_group, check_initialized=False
            ),
            'hcp': partial(
                parallel_state.get_hierarchical_context_parallel_groups, check_initialized=False
            ),
            'ep': partial(parallel_state.get_expert_model_parallel_group, check_initialized=False),
            'expt_tp': partial(
                parallel_state.get_expert_tensor_parallel_group, check_initialized=False
            ),
            'tp_ep': partial(
                parallel_state.get_expert_tensor_and_model_parallel_group, check_initialized=False
            ),
            'tp_ep_pp': partial(
                parallel_state.get_expert_tensor_model_pipeline_parallel_group,
                check_initialized=False,
            ),
            'tp_ep_pp_with_egtp_remat': partial(
                parallel_state.get_expert_tensor_model_pipeline_parallel_group,
                check_initialized=False,
                with_egtp_remat=True,
            ),
            'embd': partial(parallel_state.get_embedding_group, check_initialized=False),
            'pos_embd': partial(
                parallel_state.get_position_embedding_group, check_initialized=False
            ),
            'dp': partial(parallel_state.get_data_parallel_group, with_gtp_remat=False),
            'dp_gtp_remat': partial(parallel_state.get_data_parallel_group, with_gtp_remat=True),
            'dp_cp': partial(
                parallel_state.get_data_parallel_group,
                with_context_parallel=True,
                with_gtp_remat=False,
            ),
            'dp_cp_gtp_remat': partial(
                parallel_state.get_data_parallel_group, with_context_parallel=True
            ),
            'dp_cp_ag': lambda: None,
            'intra_dp_cp': partial(
                parallel_state.get_data_parallel_group,
                with_context_parallel=True,
                with_gtp_remat=False,
                partial_data_parallel=True,
            ),
            'intra_expt_dp': partial(
                parallel_state.get_expert_data_parallel_group,
                check_initialized=False,
                with_gtp_remat=False,
                partial_expert_data_parallel=True,
            ),
            'intra_dp_cp_gloo': partial(
                parallel_state.get_data_parallel_group_gloo,
                with_context_parallel=True,
                partial_data_parallel=True,
                check_initialized=False,
            ),
            'intra_expt_dp_gloo': partial(
                parallel_state.get_expert_data_parallel_group_gloo,
                partial_expert_data_parallel=True,
                check_initialized=False,
            ),
            'inter_dist_opt': partial(
                parallel_state.get_inter_distributed_optimizer_instance_group,
                check_initialized=False,
            ),
            'inter_expt_dist_opt': partial(
                parallel_state.get_inter_distributed_optimizer_instance_group,
                check_initialized=False,
                expert=True,
            ),
            'intra_dist_opt': partial(
                parallel_state.get_intra_distributed_optimizer_instance_group,
                check_initialized=False,
            ),
            # TODO (Hepteract): remove this once distributed checkpoint is refactored
            'expt_dp': partial(
                parallel_state.get_expert_data_parallel_group,
                check_initialized=False,
                with_gtp_remat=False,
            ),
            'expt_dp_gtp_remat': partial(
                parallel_state.get_expert_data_parallel_group, check_initialized=False
            ),
            'expt_dp_ag': lambda: None,
            'tp_dp_cp': partial(
                parallel_state.get_tensor_and_data_parallel_group,
                check_initialized=False,
                with_context_parallel=True,
            ),
            'gtp_remat': partial(
                parallel_state.get_gtp_weight_remat_group, check_initialized=False
            ),
            'expt_gtp_remat': partial(
                parallel_state.get_expert_gtp_weight_remat_group, check_initialized=False
            ),
        }

        assert all(
            pg in pg_to_func for pg in required_pgs
        ), f"Initialization function for process group not defined for all \
        ProcessGroupCollection fields"

        # Build initialization dict by calling appropriate parallel_state get_foo_group
        init_dict = {pg: pg_to_func[pg]() for pg in required_pgs}

        return cls(**init_dict)

    @staticmethod
    def is_gtp_remat_active(process_group_dict: Dict) -> bool:
        """True iff GTP_remat or EGTP_remat is active (a weight-shard group spans >1 rank).

        Reads 'gtp_remat_group'/'expt_gtp_remat_group' from setup_process_groups_for_*
        builders; a None group means that axis is unused.
        """
        gtp_remat = process_group_dict.get('gtp_remat_group')
        expt_gtp_remat = process_group_dict.get('expt_gtp_remat_group')
        return (gtp_remat is not None and gtp_remat.size() > 1) or (
            expt_gtp_remat is not None and expt_gtp_remat.size() > 1
        )

    @staticmethod
    def setup_process_groups_for_optimizer(
        pg_collection: Optional['ProcessGroupCollection'],
        model_chunks: List,
        use_gloo_process_groups: bool = True,
    ):
        """
        Helper method to set up process groups for optimizer and DDP with proper validation
        and fallbacks.

        Args:
            pg_collection: Optional process group collection. If None, uses parallel_state groups;
                that fallback is deprecated and emits a ``ProcessGroupFallbackWarning``.
            model_chunks: List of model chunks to extract configuration from.
            use_gloo_process_groups: Whether to set up gloo process groups. With a
                pg_collection, they come from its intra_dp_cp_gloo and intra_expt_dp_gloo fields.
                A missing intra_dp_cp_gloo, or a supplied Gloo group whose ranks differ from the
                group it mirrors, raises ValueError. intra_expt_dp_gloo may be absent, in which
                case intra_expt_dp_group_gloo is None; get_megatron_optimizer requires it only
                when the model has expert parameters.

        Returns:
            Dictionary containing all required process groups:
                - dp_group: Data parallel group
                - dp_cp_group: Data parallel with context parallel group
                - intra_dp_cp_group: Intra data parallel with context parallel group
                - expt_dp_group: Expert data parallel group
                - intra_expt_dp_group: Intra expert data parallel group
                - mp_group: Model parallel group
                - expt_tp_pp_group: Expert tensor-model-pipeline parallel group
                - inter_dist_opt_group: Inter distributed optimizer group (may be None)
                - intra_dist_opt_group: Intra distributed optimizer group (may be None)
                - intra_dp_cp_group_gloo: Gloo version of intra_dp_cp_group (may be None)
                - intra_expt_dp_group_gloo: Gloo version of intra_expt_dp_group (may be None)
        """
        from megatron.core import parallel_state
        from megatron.core.utils import get_model_config

        if pg_collection is None:
            warn_global_process_group_fallback(
                "ProcessGroupCollection.setup_process_groups_for_optimizer",
                deprecated_in="0.21",
                removed_in="0.23",
            )
            # Use parallel_state groups
            dp_group = parallel_state.get_data_parallel_group(
                with_context_parallel=False, with_gtp_remat=False, partial_data_parallel=False
            )
            dp_cp_group = parallel_state.get_data_parallel_group(
                with_context_parallel=True, with_gtp_remat=False, partial_data_parallel=False
            )
            intra_dp_cp_group = parallel_state.get_data_parallel_group(
                with_context_parallel=True, with_gtp_remat=False, partial_data_parallel=True
            )
            expt_dp_group = parallel_state.get_expert_data_parallel_group(with_gtp_remat=False)
            intra_expt_dp_group = parallel_state.get_expert_data_parallel_group(
                with_gtp_remat=False, partial_expert_data_parallel=True
            )
            gtp_remat_group = parallel_state.get_gtp_weight_remat_group(check_initialized=False)
            expt_gtp_remat_group = parallel_state.get_expert_gtp_weight_remat_group(
                check_initialized=False
            )
            intra_dist_opt_group = parallel_state.get_intra_distributed_optimizer_instance_group()

            # Gloo is not built under GTP_remat (the GTP_remat optimizer uses DCP); fetching the
            # absent group would assert, so gate on gtp_active and leave the Gloo groups None.
            gtp_active = (gtp_remat_group is not None and gtp_remat_group.size() > 1) or (
                expt_gtp_remat_group is not None and expt_gtp_remat_group.size() > 1
            )
            if use_gloo_process_groups and not gtp_active:
                intra_dp_cp_group_gloo = parallel_state.get_data_parallel_group_gloo(
                    with_context_parallel=True, partial_data_parallel=True
                )
                intra_expt_dp_group_gloo = parallel_state.get_expert_data_parallel_group_gloo(
                    partial_expert_data_parallel=True
                )
            else:
                intra_dp_cp_group_gloo = None
                intra_expt_dp_group_gloo = None

            # Model communication groups
            mp_group = parallel_state.get_model_parallel_group()
            expt_tp_pp_group = parallel_state.get_expert_tensor_model_pipeline_parallel_group()
            expt_tp_pp_with_egtp_remat_group = (
                parallel_state.get_expert_tensor_model_pipeline_parallel_group(with_egtp_remat=True)
            )

            # Inter distributed optimizer group
            if hasattr(model_chunks[0], 'ddp_config'):
                ddp_config = model_chunks[0].ddp_config
                if ddp_config.num_distributed_optimizer_instances > 1:
                    inter_dist_opt_group = (
                        parallel_state.get_inter_distributed_optimizer_instance_group()
                    )
                else:
                    inter_dist_opt_group = None
            else:
                inter_dist_opt_group = None

        else:
            # Use provided process group collection with validation and fallbacks
            pg_set = vars(pg_collection)

            # 1. dp group - this is always required
            if 'dp' not in pg_set:
                raise ValueError("dp process group is required but not provided in pg_collection")
            dp_group = pg_collection.dp

            # 2. dp_cp group: fallback logic based on context_parallel_size
            if 'dp_cp' in pg_set:
                dp_cp_group = pg_collection.dp_cp
            else:
                model_config = get_model_config(model_chunks[0])
                cp_size = getattr(model_config, 'context_parallel_size', 1)
                if cp_size == 1:
                    # If no context parallelism, dp_cp is same as dp
                    dp_cp_group = dp_group
                else:
                    raise ValueError(
                        "dp_cp process group is required when context_parallel_size > 1 "
                        "but not provided in pg_collection"
                    )

            # 3. Handle expert data parallel group
            if 'expt_dp' not in pg_set:
                raise ValueError(
                    "expt_dp process group is required but not provided in pg_collection. "
                    "Please explicitly set it to None if you don't need it."
                )
            expt_dp_group = pg_collection.expt_dp

            # 4. Handle intra_dp_cp, intra_expt_dp, and inter_dist_opt based on optimizer instances
            if hasattr(model_chunks[0], 'ddp_config'):
                ddp_config = model_chunks[0].ddp_config
                if ddp_config.num_distributed_optimizer_instances == 1:
                    # With a single optimizer instance:
                    # - intra_dp_cp is same as dp_cp
                    # - intra_expt_dp is same as expt_dp, unless experts have more instances
                    #   (MFSDP v2), so prefer the collection's
                    # - inter_dist_opt is not needed (set to None)
                    intra_dp_cp_group = dp_cp_group
                    intra_expt_dp_group = pg_set.get('intra_expt_dp') or expt_dp_group
                    inter_dist_opt_group = None
                else:
                    # With multiple optimizer instances, both groups must be provided
                    if not (
                        'intra_dp_cp' in pg_set
                        and 'intra_expt_dp' in pg_set
                        and 'inter_dist_opt' in pg_set
                        and 'intra_dist_opt' in pg_set
                    ):
                        raise ValueError(
                            "intra_dp_cp, intra_expt_dp, inter_dist_opt, and intra_dist_opt "
                            "process groups are required when using multiple optimizer "
                            "instances (>1) but not provided in pg_collection"
                        )
                    intra_dp_cp_group = pg_collection.intra_dp_cp
                    intra_expt_dp_group = pg_collection.intra_expt_dp
                    inter_dist_opt_group = pg_collection.inter_dist_opt

                if ddp_config.use_distributed_optimizer:
                    if 'intra_dist_opt' not in pg_set:
                        raise ValueError(
                            "intra_dist_opt process group is required but not provided in "
                            "pg_collection. Set it to the ranks of one distributed-optimizer "
                            "instance, over which the gradient statistics are reduced. None "
                            "reduces them over the default (WORLD) group, which is deprecated."
                        )
                    intra_dist_opt_group = pg_collection.intra_dist_opt
                else:
                    # Megatron-FSDP leaves ddp_config.use_distributed_optimizer False but still
                    # reduces gradient statistics over this group when OptimizerConfig enables
                    # the distributed optimizer, so pass it through like the parallel_state path.
                    intra_dist_opt_group = pg_set.get('intra_dist_opt')
            else:
                # No ddp_config available - use simple fallback
                intra_dp_cp_group = dp_cp_group
                intra_expt_dp_group = expt_dp_group
                inter_dist_opt_group = None
                intra_dist_opt_group = pg_set.get('intra_dist_opt')

            # 5. Model communication groups
            if 'mp' not in pg_set:
                raise ValueError(
                    "mp process group is required but not provided in pg_collection. "
                    "Please explicitly set it to None if you don't need it."
                )
            mp_group = pg_collection.mp

            # Expert tensor-model-pipeline group for MoE
            if 'tp_ep_pp' not in pg_set:
                raise ValueError(
                    "tp_ep_pp process group is required but not provided in pg_collection. "
                    "Please explicitly set it to None if you don't need it."
                )
            expt_tp_pp_group = pg_collection.tp_ep_pp

            # EGTP-MERGED variant of tp_ep_pp: includes the egtp axis, so each EGTP peer gets a
            # distinct rank — used for the distopt ShardedObject keys. Falls back to tp_ep_pp
            # when not provided.
            if 'tp_ep_pp_with_egtp_remat' in pg_set:
                expt_tp_pp_with_egtp_remat_group = pg_collection.tp_ep_pp_with_egtp_remat
            else:
                expt_tp_pp_with_egtp_remat_group = expt_tp_pp_group

            # GTP weight-shard groups, used to detect whether GTP is on. A collection that does
            # not set one, or sets it to None, has that axis off.
            gtp_remat_group = pg_set.get('gtp_remat')
            expt_gtp_remat_group = pg_set.get('expt_gtp_remat')

            # Gloo groups come from the collection. GTP_remat jobs build no Gloo groups (their
            # optimizer uses DCP), so only those may enable Gloo without supplying the groups.
            gtp_active = (gtp_remat_group is not None and gtp_remat_group.size() > 1) or (
                expt_gtp_remat_group is not None and expt_gtp_remat_group.size() > 1
            )
            if use_gloo_process_groups and not gtp_active:
                intra_dp_cp_group_gloo = _get_gloo_mirror_group(
                    pg_set,
                    'intra_dp_cp_gloo',
                    intra_dp_cp_group,
                    "the data-parallel group (dp_cp, or intra_dp_cp with more than one "
                    "distributed optimizer instance)",
                )
                # Only expert parameters use the expert Gloo group, and whether the model has
                # any is not known here, so a missing group is left for the caller to reject
                # when it builds an expert optimizer. A supplied group must still mirror.
                if intra_expt_dp_group is None or pg_set.get('intra_expt_dp_gloo') is None:
                    intra_expt_dp_group_gloo = None
                else:
                    intra_expt_dp_group_gloo = _get_gloo_mirror_group(
                        pg_set,
                        'intra_expt_dp_gloo',
                        intra_expt_dp_group,
                        "the expert data-parallel group (expt_dp, or intra_expt_dp with more "
                        "than one distributed optimizer instance)",
                    )
            else:
                intra_dp_cp_group_gloo = None
                intra_expt_dp_group_gloo = None

        return {
            'dp_group': dp_group,
            'dp_cp_group': dp_cp_group,
            'intra_dp_cp_group': intra_dp_cp_group,
            'expt_dp_group': expt_dp_group,
            'intra_expt_dp_group': intra_expt_dp_group,
            'gtp_remat_group': gtp_remat_group,
            'expt_gtp_remat_group': expt_gtp_remat_group,
            'mp_group': mp_group,
            'expt_tp_pp_group': expt_tp_pp_group,
            'expt_tp_pp_with_egtp_remat_group': expt_tp_pp_with_egtp_remat_group,
            'inter_dist_opt_group': inter_dist_opt_group,
            'intra_dist_opt_group': intra_dist_opt_group,
            'intra_dp_cp_group_gloo': intra_dp_cp_group_gloo,
            'intra_expt_dp_group_gloo': intra_expt_dp_group_gloo,
        }

    @staticmethod
    def setup_process_groups_for_ddp(
        pg_collection: Optional['ProcessGroupCollection'], config, ddp_config
    ):
        """
        Helper method to set up process groups for DDP with proper validation and fallbacks.

        Args:
            pg_collection: Optional process group collection. If None, uses parallel_state groups;
                that fallback is deprecated and emits a ``ProcessGroupFallbackWarning``.
            config: Model config to extract context_parallel_size from.
            ddp_config: DDP config to extract num_distributed_optimizer_instances from.

        Returns:
            Dictionary containing all required process groups for DDP.
        """
        import logging

        import torch

        from megatron.core import parallel_state
        from megatron.core.utils import log_single_rank

        logger = logging.getLogger(__name__)

        if pg_collection is None:
            warn_global_process_group_fallback(
                "DistributedDataParallel", deprecated_in="0.21", removed_in="0.23"
            )
            # Use parallel_state groups
            return {
                'dp_group': parallel_state.get_data_parallel_group(
                    with_context_parallel=False, with_gtp_remat=False, partial_data_parallel=False
                ),
                'dp_cp_group': parallel_state.get_data_parallel_group(
                    with_context_parallel=True, with_gtp_remat=False, partial_data_parallel=False
                ),
                'intra_dp_cp_group': parallel_state.get_data_parallel_group(
                    with_context_parallel=True, with_gtp_remat=False, partial_data_parallel=True
                ),
                'expt_dp_group': parallel_state.get_expert_data_parallel_group(
                    with_gtp_remat=False
                ),
                'intra_expt_dp_group': parallel_state.get_expert_data_parallel_group(
                    with_gtp_remat=False, partial_expert_data_parallel=True
                ),
                'tp_group': parallel_state.get_tensor_model_parallel_group(),
                'gtp_remat_group': parallel_state.get_gtp_weight_remat_group(
                    check_initialized=False
                ),
                'pp_group': parallel_state.get_pipeline_model_parallel_group(),
                'ep_group': parallel_state.get_expert_model_parallel_group(),
                'expt_gtp_remat_group': parallel_state.get_expert_gtp_weight_remat_group(
                    check_initialized=False
                ),
                'inter_dist_opt_group': (
                    parallel_state.get_inter_distributed_optimizer_instance_group()
                    if ddp_config.num_distributed_optimizer_instances > 1
                    else None
                ),
                'intra_dist_opt_group': (
                    parallel_state.get_intra_distributed_optimizer_instance_group()
                    if ddp_config.use_distributed_optimizer
                    else None
                ),
            }
        else:
            # Use provided process group collection with validation and fallbacks
            result = {}
            pg_set = vars(pg_collection)

            # 1. dp group - this is always required
            if 'dp' not in pg_set:
                raise ValueError("dp process group is required but not provided in pg_collection")
            result['dp_group'] = pg_collection.dp

            # 2. dp_cp group: fallback logic based on context_parallel_size
            if 'dp_cp' in pg_set:
                result['dp_cp_group'] = pg_collection.dp_cp
            else:
                cp_size = getattr(config, 'context_parallel_size', 1)
                if cp_size == 1:
                    # If no context parallelism, dp_cp is same as dp
                    result['dp_cp_group'] = result['dp_group']
                else:
                    raise ValueError(
                        "dp_cp process group is required when context_parallel_size > 1 "
                        "but not provided in pg_collection"
                    )

            # 3. Handle expert data parallel group (DDP-specific: create if unset or None)
            if pg_set.get('expt_dp') is not None:
                result['expt_dp_group'] = pg_collection.expt_dp
            else:
                # Without an expert data-parallel group, that axis runs at size 1. Creating
                # groups is collective, so every rank creates the same single-rank groups in the
                # same order and keeps the one that holds it.
                log_single_rank(
                    logger,
                    logging.WARNING,
                    "No expert data parallel group provided in pg_collection, "
                    "creating a new one with just the current rank",
                )
                result['expt_dp_group'], _ = torch.distributed.new_subgroups_by_enumeration(
                    [[rank] for rank in range(torch.distributed.get_world_size())]
                )

            # 4. Handle intra groups based on optimizer instances
            if ddp_config.num_distributed_optimizer_instances == 1:
                result['intra_dp_cp_group'] = result['dp_cp_group']
                result['intra_expt_dp_group'] = result['expt_dp_group']
                result['inter_dist_opt_group'] = None
            else:
                # With multiple optimizer instances, groups must be provided
                if not (
                    'intra_dp_cp' in pg_set
                    and 'intra_expt_dp' in pg_set
                    and 'inter_dist_opt' in pg_set
                ):
                    raise ValueError(
                        "intra_dp_cp, intra_expt_dp, and inter_dist_opt "
                        "process groups are required when using multiple optimizer "
                        "instances (>1) but not provided in pg_collection"
                    )
                result['intra_dp_cp_group'] = pg_collection.intra_dp_cp
                result['intra_expt_dp_group'] = pg_collection.intra_expt_dp
                result['inter_dist_opt_group'] = pg_collection.inter_dist_opt

            # 5. Model parallel groups (DDP-specific: tp, pp, ep instead of mp, expt_tp_pp)
            if not all(['tp' in pg_set, 'pp' in pg_set, 'ep' in pg_set]):
                raise ValueError(
                    "tp, pp and ep process groups are required but not provided in pg_collection"
                )
            result['tp_group'] = pg_collection.tp
            result['pp_group'] = pg_collection.pp
            result['ep_group'] = pg_collection.ep

            # GTP weight-shard groups, used to detect whether GTP is on. A collection that does
            # not set one, or sets it to None, has that axis off.
            result['gtp_remat_group'] = pg_set.get('gtp_remat')
            result['expt_gtp_remat_group'] = pg_set.get('expt_gtp_remat')

            return result


def _get_gloo_mirror_group(
    pg_set: Dict,
    gloo_group_name: str,
    group: torch.distributed.ProcessGroup,
    group_description: str,
) -> torch.distributed.ProcessGroup:
    """Return the collection's Gloo group ``gloo_group_name`` after checking it mirrors ``group``.

    The distributed optimizer shards its state over ``group`` and gathers that state over the
    Gloo group for checkpoint I/O, so both must hold the same ranks in the same order.
    """
    # torch resolves a None group to WORLD, which would let a WORLD Gloo group "mirror" a
    # sharding group that was never supplied.
    if group is None:
        raise ValueError(
            f"use_gloo_process_groups=True requires {group_description}, which the distributed "
            f"optimizer shards over and pg_collection.{gloo_group_name} mirrors, but it is None."
        )
    gloo_group = pg_set.get(gloo_group_name)
    if gloo_group is None:
        raise ValueError(
            f"use_gloo_process_groups=True requires pg_collection.{gloo_group_name}. Build the "
            "job with Gloo process groups or pass use_gloo_process_groups=False."
        )
    gloo_group_ranks = torch.distributed.get_process_group_ranks(gloo_group)
    group_ranks = torch.distributed.get_process_group_ranks(group)
    if gloo_group_ranks != group_ranks:
        raise ValueError(
            f"pg_collection.{gloo_group_name} has ranks {gloo_group_ranks}, but "
            f"{group_description}, which the distributed optimizer shards over, has ranks "
            f"{group_ranks}. The Gloo group must hold the same ranks in the same order."
        )
    return gloo_group


def resolve_gtp_remat_group(
    pg_collection: Optional[Union["ProcessGroupCollection", "MultiModuleProcessGroupCollection"]],
    is_expert: bool,
    *,
    owner: Optional[str] = "resolve_gtp_remat_group",
) -> Optional[torch.distributed.ProcessGroup]:
    """Resolve the gtp_remat / expt_gtp_remat group for a weight-owning module.

    Prefers the group carried by ``pg_collection``; falls back to the MPU globals when the
    caller passed no collection, or one predating the gtp_remat fields. The fallback keeps
    pre-pg_collection callers working — a collection that does carry the field is always
    honored, including when it holds a custom (non-MPU) group.

    The fallback is deprecated. When the caller names an ``owner``, the fallback warns before it
    reads the grid, once per owner and argument like every other
    ``warn_global_process_group_fallback`` call. Under an ``error`` filter on
    ``ProcessGroupFallbackWarning`` the warning raises before the read and is not recorded, so
    later fallbacks raise as well. An owner and argument that already warned in this process
    before the filter was installed do not warn again, so their fallback still reads the grid
    without raising. The fallback also warns when GTP is off or the grid is not initialized,
    since the group then comes from the grid as well. With ``owner=None`` it reads the grid
    without warning (see ``owner`` below). Every caller treats a missing or single-rank group as
    GTP off, which is what an absent field will mean once the fallback is removed. A collection
    that sets the field, to None when the axis is off, never reaches the fallback.

    A ``MultiModuleProcessGroupCollection`` is unwrapped to the language model's collection
    first: only the per-module collections carry the GTP axes, so the wrapper would
    otherwise miss the ``vars()`` check below and fall through to MPU globals that a MIMO
    run never creates.

    Args:
        pg_collection: Collection supplied by the caller, or None.
        is_expert: Select the expert axis (``expt_gtp_remat``) instead of the dense one.
        owner: Name of the class or function the fallback warning names. None only for a
            caller whose own fallback has already emitted a ``ProcessGroupFallbackWarning``
            before this call, which covers this read; the fallback then reads the grid without
            warning again.
    """
    attr = 'expt_gtp_remat' if is_expert else 'gtp_remat'
    if isinstance(pg_collection, MultiModuleProcessGroupCollection):
        # Ranks outside the language module (a MIMO vision encoder) own no GTP axis, and
        # get_language_model_collection() raises for them, so answer None directly.
        if pg_collection.language_model_module_name is None:
            return None
        pg_collection = pg_collection.get_language_model_collection()
    # `vars()`, not hasattr: __getattr__ makes hasattr always True, so the fallback below
    # would be unreachable.
    if pg_collection is not None and attr in vars(pg_collection):
        return getattr(pg_collection, attr)
    if owner is not None:
        # Warn before reading the grid, so that an error filter raises without reading it.
        warn_global_process_group_fallback(
            owner,
            "pg_collection" if pg_collection is None else f"pg_collection.{attr}",
            deprecated_in="0.21",
            removed_in="0.23",
        )
    mpu_pgs = ProcessGroupCollection.use_mpu_process_groups(
        required_pgs=['gtp_remat', 'expt_gtp_remat']
    )
    return getattr(mpu_pgs, attr)


def amax_reduction_group(
    pg_collection: ProcessGroupCollection, tp_only_amax_red: bool
) -> Optional[torch.distributed.ProcessGroup]:
    """Return the FP8/FP4 amax reduction group from a model's process-group collection.

    This is the collection counterpart of
    ``parallel_state.get_amax_reduction_group(with_context_parallel=True, ...)``: amaxes are
    reduced over ``tp_cp`` (TP x CP) when ``tp_only_amax_red`` is set, and over ``tp_dp_cp``
    (TP x DP x CP, which also spans the gtp_remat axis like the data-parallel group) otherwise.

    Args:
        pg_collection: Process groups of the model that owns the quantized modules.
        tp_only_amax_red: Reduce amaxes only across the tensor- and context-parallel ranks.

    Returns:
        The group to pass to Transformer Engine as the amax reduction group. None if the
        selected group is not set or is None and ``torch.distributed`` is not initialized: a
        single process has no ranks to reduce over, as in offline model construction.

    Raises:
        ValueError: If ``torch.distributed`` is initialized and the selected group is not set
            in ``pg_collection`` or is None.
    """
    group = pg_collection.tp_cp if tp_only_amax_red else pg_collection.tp_dp_cp
    if group is None:
        if not torch.distributed.is_initialized():
            # No process group exists, so Transformer Engine reduces over nothing.
            return None
        field_name = "tp_cp" if tp_only_amax_red else "tp_dp_cp"
        raise ValueError(
            f"FP8/FP4 amax reduction with tp_only_amax_red={tp_only_amax_red} needs "
            f"pg_collection.{field_name}, but it is not set or is None."
        )
    return group


@dataclass
class MultiModuleProcessGroupCollection:
    """Process group collection for multi-module pipelines.

    Used when a rank participates in multiple modules (e.g., colocated encoder + LLM).
    The language_model_module_name identifies which module is the language model (used for
    CP size extraction, loss computation, and other LLM-specific operations).

    Attributes:
        module_pgs: Dict mapping module names to ProcessGroupCollection objects
        language_model_module_name: Key identifying the language model module
            (None if no LLM on this rank)

    Example:
        # Colocated rank with encoder and LLM
        pg_collection = MultiModuleProcessGroupCollection(
            module_pgs={"encoder": encoder_pg, "llm": llm_pg},
            language_model_module_name="llm"
        )

        # Rank with dual encoders (no LLM)
        pg_collection = MultiModuleProcessGroupCollection(
            module_pgs={"encoder_1": encoder_1_pg, "encoder_2": encoder_2_pg},
            language_model_module_name=None
        )

        # Single module (can also use ProcessGroupCollection directly)
        pg_collection = MultiModuleProcessGroupCollection(
            module_pgs={"llm": llm_pg},
            language_model_module_name="llm"
        )

        # Usage
        cp_size = pg_collection.get_language_model_cp_size()
        encoder_pg = pg_collection["encoder_1"]  # Dict-like access
        has_llm = pg_collection.has_language_model()
    """

    module_pgs: Dict[str, ProcessGroupCollection]
    language_model_module_name: Optional[str] = None

    def __post_init__(self):
        if not self.module_pgs:
            raise ValueError("module_pgs dict cannot be empty")
        if self.language_model_module_name is not None:
            if self.language_model_module_name not in self.module_pgs:
                raise ValueError(
                    f"language_model_module_name '{self.language_model_module_name}' not found in "
                    f"module_pgs keys: {list(self.module_pgs.keys())}"
                )

    def get_language_model_collection(self) -> ProcessGroupCollection:
        """Get the language model's process group collection.

        Returns:
            ProcessGroupCollection for the language model.

        Raises:
            ValueError: If no language model is specified for this collection.
        """
        if self.language_model_module_name is None:
            raise ValueError("No language model specified for this collection")
        return self.module_pgs[self.language_model_module_name]

    def get_language_model_cp_size(self) -> int:
        """Get context parallel size for the language model.

        Returns:
            Context parallel size for the language model.

        Raises:
            ValueError: If no language model is specified for this collection.
        """
        return self.get_language_model_collection().cp.size()

    def has_language_model(self) -> bool:
        """Check if this rank has a language model.

        Returns:
            True if this rank has a language model, False otherwise.
        """
        return self.language_model_module_name is not None

    def get_module_collection(self, module_name: str) -> ProcessGroupCollection:
        """Get process group collection for a specific module.

        Args:
            module_name: Name of the module.

        Returns:
            ProcessGroupCollection for the specified module.

        Raises:
            ValueError: If module_name is not found in collections.
        """
        if module_name not in self.module_pgs:
            raise ValueError(
                f"Module '{module_name}' not found in collections. "
                f"Available: {list(self.module_pgs.keys())}"
            )
        return self.module_pgs[module_name]

    def __len__(self):
        """Return the number of modules in this wrapper."""
        return len(self.module_pgs)

    def __getitem__(self, module_name: str):
        """Get process group collection for a module using dict-like access."""
        return self.module_pgs[module_name]

    def __iter__(self):
        """Iterate over all process group collections."""
        return iter(self.module_pgs.values())

    def keys(self):
        """Return module names."""
        return self.module_pgs.keys()

    def values(self):
        """Return process group collections."""
        return self.module_pgs.values()

    def items(self):
        """Return (module_name, collection) pairs."""
        return self.module_pgs.items()

    def __repr__(self):
        """Return a concise representation showing modules and their language model status."""
        modules_str = ', '.join(self.module_pgs.keys())
        lm_str = (
            f", language_model_module_name='{self.language_model_module_name}'"
            if self.language_model_module_name
            else ""
        )
        return f"MultiModuleProcessGroupCollection(modules=[{modules_str}]{lm_str})"


def require_process_groups(
    pg_collection: ProcessGroupCollection, names: Sequence[str], *, owner: str
) -> Tuple[Any, ...]:
    """Return the fields ``names`` of ``pg_collection`` in order, or raise if any is absent.

    A field is present once the caller assigns it, including an explicit ``None``, which means
    that the axis is off or that this rank is not a member of the group (for example ``embd`` on
    a middle pipeline stage, or ``gtp_remat`` without GTP). A field that was never assigned also
    reads as ``None`` through ``ProcessGroupCollection.__getattr__``, so a component cannot tell
    it apart from an axis that is off; this function treats it as a caller error instead.

    Args:
        pg_collection: The collection the caller passed.
        names: Fields that ``owner`` and the modules it builds read.
        owner: Name of the class or function, used in error messages.

    Returns:
        The groups, one per name and in the order of ``names``.

    Raises:
        ValueError: ``pg_collection`` is None, a field is absent, or a field holds
            ``torch.distributed.GroupMember.NON_GROUP_MEMBER``.
        TypeError: ``pg_collection`` is a ``MultiModuleProcessGroupCollection``. Its modules
            have different groups, so the caller selects the module's collection. Also when
            ``names`` is a single string rather than a sequence of names.
    """
    _reject_name_string(names, owner)
    if pg_collection is None:
        raise ValueError(f"{owner} requires a ProcessGroupCollection, got None.")
    if isinstance(pg_collection, MultiModuleProcessGroupCollection):
        raise TypeError(
            f"{owner} requires the ProcessGroupCollection of one module, got a "
            f"MultiModuleProcessGroupCollection with modules {list(pg_collection.keys())}. "
            "Pass the collection of the module that owns these groups, for example "
            "pg_collection.get_language_model_collection()."
        )
    groups = vars(pg_collection)
    missing = [name for name in names if name not in groups]
    if missing:
        raise ValueError(
            f"{owner} requires pg_collection to set {', '.join(missing)}. Set a field to None "
            "only when its axis is off or this rank is not a member of the group."
        )
    non_members = [
        name for name in names if groups[name] is torch.distributed.GroupMember.NON_GROUP_MEMBER
    ]
    if non_members:
        raise ValueError(
            f"{owner}: pg_collection sets {', '.join(non_members)} to NON_GROUP_MEMBER, which is "
            "not a usable group. Use None on ranks that are not members of the group."
        )
    return tuple(groups[name] for name in names)


def _reject_name_string(names: Sequence[str], owner: str) -> None:
    """Raise if ``names`` is one string, which is a sequence of its characters."""
    if isinstance(names, str):
        raise TypeError(
            f"{owner}: pass the process-group field names as a sequence, for example "
            f"({names!r},), not the string {names!r}."
        )


def resolve_process_groups(
    pg_collection: Optional[ProcessGroupCollection],
    *,
    owner: str,
    required: Sequence[str],
    argument: str = "pg_collection",
    deprecated_in: str = _FALLBACK_DEPRECATED_IN,
    removed_in: str = _FALLBACK_REMOVED_IN,
) -> ProcessGroupCollection:
    """Return the caller's collection, or warn and fall back to the global process groups.

    This is the compatibility fallback for a component whose callers may still omit its process
    groups. When ``pg_collection`` is None, it emits a ``ProcessGroupFallbackWarning`` (see
    ``warn_global_process_group_fallback``) and builds a collection with only the ``required``
    fields from ``megatron.core.parallel_state``. In both cases ``require_process_groups`` then
    checks that every field in ``required`` is set.

    If ``parallel_state`` is not initialized, the collection holds what its accessors return
    without a grid: None for most groups, which ``torch.distributed`` treats as the default
    (WORLD) group. The warning then names those groups. It is recorded apart from the warning for
    an initialized grid, so a process that reaches both hears about both. An accessor that needs
    an initialized grid, such as the one for ``dp``, raises instead. On an initialized grid the
    warning comes before any group is read, so strict mode
    (``enable_strict_process_group_fallbacks``) raises without reading the grid.

    ``tools/check_process_group_usage.py`` counts each call in ``megatron/core`` as a guarded
    read of the global grid.

    Args:
        pg_collection: The caller's collection, or None to fall back to the global groups.
        owner: Name of the class or function, used in the warning and in error messages.
        required: Fields that ``owner`` and the modules it builds read.
        argument: Name of the argument the caller omitted.
        deprecated_in: Megatron Core release in which this fallback started to warn.
        removed_in: Megatron Core release that removes this fallback.

    Returns:
        ``pg_collection`` itself, or the collection built from the global groups.

    Raises:
        ValueError: A field in ``required`` is absent (see ``require_process_groups``).
        AssertionError: ``pg_collection`` is None, ``parallel_state`` is not initialized, and
            the accessor of a field in ``required`` needs an initialized grid, such as the one
            for ``dp``.
    """
    _reject_name_string(required, owner)
    if pg_collection is None:
        grid_initialized = parallel_state.model_parallel_is_initialized()
        if grid_initialized:
            # Warn before reading any group, so that strict mode raises without reading the grid.
            warn_global_process_group_fallback(
                owner, argument, deprecated_in=deprecated_in, removed_in=removed_in
            )
        pg_collection = ProcessGroupCollection.use_mpu_process_groups(required_pgs=list(required))
        if not grid_initialized:
            # Without a grid the accessors return None for most groups; the warning names them.
            _warn_fallback_to_uninitialized_grid(
                pg_collection, owner, argument, deprecated_in=deprecated_in, removed_in=removed_in
            )
    require_process_groups(pg_collection, required, owner=owner)
    return pg_collection


def _warn_fallback_to_uninitialized_grid(
    pg_collection: ProcessGroupCollection,
    owner: str,
    argument: str,
    *,
    deprecated_in: str,
    removed_in: str,
) -> None:
    """Warn that ``owner`` fell back to an uninitialized grid, naming the groups that are None.

    ``pg_collection`` is the collection built from that grid. A None GTP weight-remat group
    means that the axis is off, not the WORLD group, so the warning leaves those groups out.
    """
    none_groups = [
        name
        for name, group in vars(pg_collection).items()
        if group is None and name not in ("gtp_remat", "expt_gtp_remat")
    ]
    if not none_groups:
        warn_global_process_group_fallback(
            owner, argument, deprecated_in=deprecated_in, removed_in=removed_in
        )
        return
    _warn_fallback_once(
        (owner, argument, "uninitialized"),
        f"{owner} was called without `{argument}` and falls back to the global process groups "
        "in megatron.core.parallel_state, which is not initialized, so the "
        f"{', '.join(none_groups)} groups it returns are None. torch.distributed treats a None "
        "group as the default (WORLD) group, which spans every rank.",
        deprecated_in=deprecated_in,
        removed_in=removed_in,
    )
