# Copyright (c) 2022, NVIDIA CORPORATION. All rights reserved.

"""Model and data parallel groups.

.. warning::
    **The accessors of this module are deprecated.** It holds the process groups for a single,
    global parallel grid. Megatron-Core is migrating to explicit process-group passing via
    :class:`~megatron.core.process_groups_config.ProcessGroupCollection`.

    The group / rank / world-size accessors here read that global grid. A model using an
    independent grid, such as an encoder with different parallelism from its language model,
    can receive a group or rank from the wrong grid, or fail if the globals are uninitialized.
    Passing the owning model's groups explicitly avoids that dependency.

    What this means for a change you are writing:

    * **New features in Megatron Core must use explicit process groups.** Accept a
      ``ProcessGroupCollection`` or an explicit ``torch.distributed.ProcessGroup`` and pass it
      through.
    * **Bug fixes may leave existing calls alone.** Changing the process-group plumbing belongs
      in its own change, not bundled into a fix.
    * ``ProcessGroupCollection.use_mpu_process_groups()`` is **not** a migration target. It is a
      backward-compatibility shim that reads this same global state, so swapping a direct
      accessor for it preserves the global dependency. Bootstrap code may still use it during
      the transition. A compatibility fallback uses ``resolve_process_groups()`` in Megatron
      Core, or a ``global_process_group_fallback()`` block outside it.

    Bootstrap, teardown and the registry are not deprecated: ``initialize_model_parallel``,
    ``build_process_group_collection``, ``destroy_model_parallel``, ``is_initialized``,
    ``model_parallel_is_initialized``, ``register_process_groups`` and
    ``get_registered_process_groups``.

    See ``docs/developer/parallel-state-deprecation.md``.
"""

import contextlib
import contextvars
import enum
import functools
import logging
import os
import sys
import threading
import warnings
from dataclasses import dataclass
from datetime import timedelta
from typing import TYPE_CHECKING, Callable, Dict, List, Optional, Sequence, Set, Tuple, Union

import numpy as np
import torch

from megatron.core.inference.symmetric_memory import SymmetricMemoryManager

from .tensor_parallel.gtp_parallel_layout import GTPParallelLayout
from .utils import destroy_global_memory_buffer as _destroy_global_memory_buffer
from .utils import get_global_memory_buffer as _get_global_memory_buffer
from .utils import is_torch_min_version

if TYPE_CHECKING:
    from .process_groups_config import MultiModuleProcessGroupCollection, ProcessGroupCollection

logger = logging.getLogger(__name__)

try:
    import einops

    HAVE_EINOPS = True
except ImportError:
    HAVE_EINOPS = False

# The accessors of the global grid, its rank and size overrides, the virtual-pipeline state and
# the memory-buffer aliases are deprecated in Megatron Core 0.21 and removed two releases later,
# under the N+2 policy in docs/api-backwards-compatibility-check.md. Bootstrap, teardown and the
# registry are not deprecated: initialize_model_parallel, destroy_model_parallel, is_initialized,
# model_parallel_is_initialized, register_process_groups, get_registered_process_groups and
# build_process_group_collection.
_ACCESSOR_DEPRECATED_IN = "0.21"
_ACCESSOR_REMOVED_IN = "0.23"

# Calls from Megatron Core itself do not warn: its compatibility fallbacks emit a
# ProcessGroupFallbackWarning for the caller that omitted its process groups instead.
# tools/check_process_group_usage.py ratchets its calls of every deprecated function, so a new
# one fails the check.
_megatron_core_dir = os.path.dirname(__file__) + os.sep

# Call sites that have warned in this process, as (accessor, file name, line number).
_warned_accessor_call_sites: Set[Tuple[str, str, int]] = set()

# Call sites whose warning this thread is showing, in its "call_sites" attribute.
_accessor_warnings_in_progress = threading.local()

# True in the block that megatron.core.process_groups_config.global_process_group_fallback()
# returns: its ProcessGroupFallbackWarning reports the accessor calls in the block.
_in_warned_fallback: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "megatron_core_parallel_state_in_warned_fallback", default=False
)


class ParallelStateDeprecationWarning(FutureWarning):
    """A deprecated function of the global grid was called from outside Megatron Core.

    The accessors of the global parallel grid (process groups, ranks, sizes and pipeline-stage
    predicates), the overrides of its ranks and sizes, the virtual-pipeline rank and size, the
    aliases of the global memory buffer, and ``ProcessGroupCollection.use_mpu_process_groups()``,
    which builds a collection from the accessors, are deprecated since Megatron Core 0.21 and are
    removed in 0.23. The global grid belongs to a single model; code that needs process groups
    takes them from the ``ProcessGroupCollection`` its caller passes. Each warning names the
    replacement of the function it is about.

    Each call site warns once per process. Calls from Megatron Core itself do not warn, nor do
    calls in the block that ``megatron.core.process_groups_config.global_process_group_fallback()``
    returns, whose ``ProcessGroupFallbackWarning`` already reports the fallback they belong to.
    Calls that ``torch.compile`` traces do not warn either, so they do not break the graph.

    It is a ``FutureWarning``, which Python shows by default, but not a
    ``ProcessGroupFallbackWarning``: ``enable_strict_process_group_fallbacks()`` does not turn it
    into an error. Tests that use the global grid on purpose filter it with
    ``ignore::megatron.core.parallel_state.ParallelStateDeprecationWarning``.
    """


def _deprecated_accessor(replacement: str) -> Callable[[Callable], Callable]:
    """Make a parallel_state function emit a ParallelStateDeprecationWarning once per call site.

    Args:
        replacement: What callers use instead, quoted in the warning. ``pg_collection`` in it
            stands for the ProcessGroupCollection of the model that owns the operation.
    """

    def decorate(function: Callable) -> Callable:
        message = (
            f"megatron.core.parallel_state.{function.__name__}() is deprecated since Megatron "
            f"Core {_ACCESSOR_DEPRECATED_IN} and will be removed in {_ACCESSOR_REMOVED_IN}. "
            f"Replace it with {replacement}."
        )
        if "pg_collection" in replacement:
            message += (
                " Here pg_collection is the ProcessGroupCollection of the model that owns the "
                "operation, which the code that needs the groups receives from its caller."
            )
        return _deprecated_outside_megatron_core(message)(function)

    return decorate


def _deprecated_outside_megatron_core(message: str) -> Callable[[Callable], Callable]:
    """Make a function emit ``message`` as a ParallelStateDeprecationWarning once per call site.

    Calls from Megatron Core, calls in the block of global_process_group_fallback() and calls
    that torch.compile traces do not warn. _deprecated_accessor builds the message of each
    parallel_state function; ProcessGroupCollection.use_mpu_process_groups() passes its own.

    Args:
        message: The warning, which names the function, the releases that deprecate and remove
            it, and its replacement.
    """

    def decorate(function: Callable) -> Callable:
        @functools.wraps(function)
        def deprecated_function(*args, **kwargs):
            # Dynamo cannot trace the ContextVar or the frame lookup below, so a compiled region
            # calls the function itself and traces it as it did before the deprecation.
            if torch.compiler.is_compiling():
                return function(*args, **kwargs)
            if not _in_warned_fallback.get():
                _warn_deprecated_call(function.__name__, message, sys._getframe(1))
            return function(*args, **kwargs)

        return deprecated_function

    return decorate


def _warn_deprecated_call(name: str, message: str, caller) -> None:
    """Emit ``message`` for a call of ``name`` from the frame ``caller``, once per call site."""
    filename = caller.f_code.co_filename
    if filename.startswith(_megatron_core_dir):
        return
    call_site = (name, filename, caller.f_lineno)
    if call_site in _warned_accessor_call_sites:
        return
    # A warning hook that calls the function from this site again, in this thread, returns here
    # instead of recursing. A call from another thread meanwhile still warns.
    in_progress = vars(_accessor_warnings_in_progress).setdefault("call_sites", set())
    if call_site in in_progress:
        return
    in_progress.add(call_site)
    try:
        # Level 3 is the caller of the deprecated function: above this helper and the wrapper.
        warnings.warn(message, ParallelStateDeprecationWarning, stacklevel=3)
    finally:
        in_progress.discard(call_site)
    # Recorded once warnings.warn() returns, whether a filter showed the warning or ignored it. A
    # warning that a filter turns into an error leaves no record, so it raises at every call, in
    # every thread.
    _warned_accessor_call_sites.add(call_site)


@contextlib.contextmanager
def _deprecated_calls_in_warned_fallback():
    """Call the deprecated functions in this block without a ParallelStateDeprecationWarning.

    megatron.core.process_groups_config.global_process_group_fallback() returns this block after
    it emits the ProcessGroupFallbackWarning that reports the fallback.
    """
    token = _in_warned_fallback.set(True)
    try:
        yield
    finally:
        _in_warned_fallback.reset(token)


# Intra-layer model parallel group that the current rank belongs to.
_TENSOR_MODEL_PARALLEL_GROUP = None
# Generalized tensor parallelism group that the current rank belongs to.
_GTP_WEIGHT_REMAT_GROUP = None
_GTP_WEIGHT_REMAT_GLOBAL_RANKS = None
# All dense replica rank lists, also used to construct a separate optimizer AG communicator.
_WEIGHT_REPLICA_RANK_SETS = None
# Inter-layer model parallel group that the current rank belongs to.
_PIPELINE_MODEL_PARALLEL_GROUP = None
# Model parallel group (both intra- and pipeline) that the current rank belongs to.
_MODEL_PARALLEL_GROUP = None
# Model parallel group (both intra-, pipeline, and expert) that the current rank belongs to.
# Embedding group.
_EMBEDDING_GROUP = None
# Position embedding group.
_POSITION_EMBEDDING_GROUP = None
# Data parallel group that the current rank belongs to.
_DATA_PARALLEL_GROUP = None
_DATA_PARALLEL_GROUP_GLOO = None
# tensor model parallel group and data parallel group combined
# used for fp8 and moe training
_TENSOR_AND_DATA_PARALLEL_GROUP = None

### Expert-related parallel states
# Naming convention:
# _EXPERT prefix in group name means it's used for expert layer in MoE models.
# _EXPERT_MODEL denotes expert parallelism which splits number of experts across the group.
# _EXPERT_TENSOR denotes tensor parallelism of expert which splits tensor across the group.
# _EXPERT_DATA denotes data parallelism of expert which replicates weight across the group.

# Expert generalized tensor parallelism group that current rank belongs to.
_EXPERT_GTP_WEIGHT_REMAT_GROUP = None
_EXPERT_GTP_WEIGHT_REMAT_GLOBAL_RANKS = None
# Expert model parallel group that current rank belongs to.
_EXPERT_MODEL_PARALLEL_GROUP = None
# Expert tensor parallel group that current rank belongs to.
_EXPERT_TENSOR_PARALLEL_GROUP = None
# Expert tensor and model combined parallel group
_EXPERT_TENSOR_AND_MODEL_PARALLEL_GROUP = None
# Expert tensor, model, pipeline combined parallel group
_EXPERT_TENSOR_MODEL_PIPELINE_PARALLEL_GROUP = None
# Same as above, but additionally merged across EGTP peers (analog of dense _MODEL_PARALLEL_GROUP
# under GTP_remat). Identical to the above when EGTP_remat_size=1.
_EXPERT_TENSOR_MODEL_PIPELINE_PARALLEL_GROUP_WITH_EGTP = None
# Expert data parallel group
_EXPERT_DATA_PARALLEL_GROUP = None
_EXPERT_DATA_PARALLEL_GROUP_GLOO = None
_INTRA_PARTIAL_EXPERT_DATA_PARALLEL_GROUP = None
_INTRA_PARTIAL_EXPERT_DATA_PARALLEL_GROUP_GLOO = None
_INTER_PARTIAL_EXPERT_DATA_PARALLEL_GROUP = None
# Full expert data-parallel groups: span the egtp_remat axis, for data distribution.
_EXPERT_DATA_PARALLEL_GROUP_WITH_GTP_REMAT = None
_INTRA_PARTIAL_EXPERT_DATA_PARALLEL_GROUP_WITH_GTP_REMAT = None
# Parallel state values changed on the fly
_MPU_EXPERT_MODEL_PARALLEL_WORLD_SIZE = None
_MPU_EXPERT_MODEL_PARALLEL_RANK = None
_MPU_EXPERT_TENSOR_PARALLEL_WORLD_SIZE = None
_MPU_EXPERT_TENSOR_PARALLEL_RANK = None
### End of expert related parallel states

_VIRTUAL_PIPELINE_MODEL_PARALLEL_RANK = None
_VIRTUAL_PIPELINE_MODEL_PARALLEL_WORLD_SIZE = None

# These values enable us to change the mpu sizes on the fly.
_MPU_TENSOR_MODEL_PARALLEL_WORLD_SIZE = None
_MPU_PIPELINE_MODEL_PARALLEL_WORLD_SIZE = None
_MPU_DATA_PARALLEL_WORLD_SIZE = None
_MPU_DATA_PARALLEL_RANK = None
_MPU_TENSOR_MODEL_PARALLEL_RANK = None
_MPU_PIPELINE_MODEL_PARALLEL_RANK = None

# A list of ranks that have a copy of the embedding.
_EMBEDDING_GLOBAL_RANKS = None

# A list of ranks that have a copy of the position embedding.
_POSITION_EMBEDDING_GLOBAL_RANKS = None

# A list of global ranks for each pipeline group to ease calculation of the source
# rank when broadcasting from the first or last pipeline stage.
_PIPELINE_GLOBAL_RANKS = None

# A list of global ranks for each data parallel group to ease calculation of the source
# rank when broadcasting weights from src to all other data parallel ranks
_DATA_PARALLEL_GLOBAL_RANKS = None

# A list of global ranks for each tensor model parallel group to ease calculation of
# the first local rank in the tensor model parallel group
_TENSOR_MODEL_PARALLEL_GLOBAL_RANKS = None

# A list of global ranks for each expert model parallel group to ease calculation of
# the first local rank in the expert model parallel group
_EXPERT_MODEL_PARALLEL_RANKS = None

# A list of global ranks for each model parallel group to ease calculation of
# the first local rank in the model parallel group
_MODEL_PARALLEL_GLOBAL_RANKS = None

# Context parallel group that the current rank belongs to
_CONTEXT_PARALLEL_GROUP = None
# A list of global ranks for each context parallel group to ease calculation of the
# destination rank when exchanging KV/dKV between context parallel_ranks
_CONTEXT_PARALLEL_GLOBAL_RANKS = None
# Hierarchical context parallel groups
_HIERARCHICAL_CONTEXT_PARALLEL_GROUPS = None
# Dynamic context parallel groups, indexed by the runtime CP group size.
_DYNAMIC_DP_CP_GROUPS = {}
# Cartesian TP x dynamic-DP-CP groups used for sequence-parallel CP layout conversion.
_DYNAMIC_TENSOR_DATA_CONTEXT_PARALLEL_GROUPS = {}

# Full data-parallel groups: span every distinct-data rank
# (size = replicate_DP x gtp_remat). Used for data distribution (batch split, num-microbatches,
# gradient scaling) and reductions covering all distinct-data ranks.
_DATA_PARALLEL_GROUP_WITH_GTP_REMAT = None
_DATA_PARALLEL_GROUP_WITH_CP_WITH_GTP_REMAT = None
_INTRA_PARTIAL_DATA_PARALLEL_GROUP_WITH_CP_WITH_GTP_REMAT = None

# Data parallel group information with context parallel combined.
_DATA_PARALLEL_GROUP_WITH_CP = None
_DATA_PARALLEL_GROUP_WITH_CP_GLOO = None
_DATA_PARALLEL_GLOBAL_RANKS_WITH_CP = None

# Partial Data parallel group information with context parallel combined.
_INTRA_PARTIAL_DATA_PARALLEL_GROUP_WITH_CP = None
_INTRA_PARTIAL_DATA_PARALLEL_GROUP_WITH_CP_GLOO = None
# Aliases _INTER_PARTIAL_EXPERT_DATA_PARALLEL_GROUP when the instance counts match.
_INTER_PARTIAL_DATA_PARALLEL_GROUP_WITH_CP = None

# combined parallel group of TP and CP
_TENSOR_AND_CONTEXT_PARALLEL_GROUP = None

# combined parallel group of TP, DP, and CP used for fp8 (spans gtp_remat, like dp)
_TENSOR_AND_DATA_PARALLEL_GROUP_WITH_CP = None

# Paralel group of all GPUs in a distributed optimizer instance
_INTRA_DISTRIBUTED_OPTIMIZER_INSTANCE_GROUP = None


# The ProcessGroupCollection passed to register_process_groups(). The group and rank-list
# variables above hold its groups, and the accessors of this module return them.
_REGISTERED_PROCESS_GROUPS = None


# Member groups recorded by create_group, in creation order, for timeout updates
# and teardown. The first entry, None, represents the default process group.
_global_process_group_list = None


class TeardownStage(enum.IntEnum):
    """Stages of destroy_model_parallel(), in execution order."""

    VALIDATE = 0
    """Raise if teardown must not start. Runs before anything is released."""

    RELEASE_COMMUNICATION = 1
    """Release contexts and buffers that use model-parallel communicators."""

    RELEASE_CUDA_GRAPHS = 2
    """Release captured CUDA graphs, which keep the communicators they captured alive."""

    RESET_STATE = 3
    """Reset library state that refers to the ending lifetime's process groups."""


# Teardown callbacks by stage. See register_model_parallel_teardown().
_MODEL_PARALLEL_TEARDOWN_CALLBACKS = {stage: [] for stage in TeardownStage}


def register_model_parallel_teardown(stage: TeardownStage, callback: Callable[[], None]) -> None:
    """Run ``callback`` at ``stage`` of every destroy_model_parallel() call.

    Modules that cache resources bound to model-parallel process groups register a
    callback when they are imported, so this module does not depend on them. Callbacks
    run whether or not their resource exists, so they must be cheap and idempotent.
    Within a stage, callbacks run in reverse registration order: a module registers
    after the modules it imports, so it releases its resources before theirs.
    Registering the same callback again has no effect.
    """
    callbacks = _MODEL_PARALLEL_TEARDOWN_CALLBACKS[stage]
    if callback not in callbacks:
        callbacks.append(callback)


def get_nccl_options(pg_name, nccl_comm_cfgs):
    """Set the NCCL process group options.

    Args:
        pg_name (str): process group name
        nccl_comm_cfgs (dict): nccl communicator configurations
    When an option (e.g., max_ctas) is not found in the config, use the NCCL default setting.
    """
    if pg_name in nccl_comm_cfgs:
        # When fields in nccl_options.config are not specified, NCCL applies default settings.
        # The default values for Hopper GPUs are as follows:
        # cga_cluster_size = 4, max_ctas = 32, min_ctas = 1
        # Default values may differ between GPU generations and NCCL versions.
        nccl_options = torch.distributed.ProcessGroupNCCL.Options(
            is_high_priority_stream=nccl_comm_cfgs[pg_name].get("is_high_priority_stream", False)
        )
        if "cga_cluster_size" in nccl_comm_cfgs[pg_name]:
            nccl_options.config.cga_cluster_size = nccl_comm_cfgs[pg_name]["cga_cluster_size"]
        if "max_ctas" in nccl_comm_cfgs[pg_name]:
            nccl_options.config.max_ctas = nccl_comm_cfgs[pg_name]["max_ctas"]
        if "min_ctas" in nccl_comm_cfgs[pg_name]:
            nccl_options.config.min_ctas = nccl_comm_cfgs[pg_name]["min_ctas"]
        if "net_name" in nccl_comm_cfgs[pg_name]:
            nccl_options.config.net_name = nccl_comm_cfgs[pg_name]["net_name"]
            # verify net_name value
            if nccl_options.config.net_name.lower() not in ["ib", "socket"]:
                raise RuntimeError(
                    f"net_name ({nccl_options.config.net_name}) is not supported."
                    f"Accepted values: 'IB' or 'socket'."
                )
        return nccl_options
    else:
        return None


def update_pg_timeout(
    timeout: timedelta,
    pg: Optional[torch._C._distributed_c10d.ProcessGroup] = None,
    pg_collection: Optional[
        Union["ProcessGroupCollection", "MultiModuleProcessGroupCollection"]
    ] = None,
):
    """Update the timeout for all process groups or a specific process group.
       Synchronize the process groups before updating the timeout.

    With create_group() and destroy_model_parallel(), this function manages the lifetime of the
    process groups that this module creates. It reads no parallel grid and is not deprecated.

    Args:
        timeout(datetime.timedelta): The timeout to set for the process group(s)
        pg(Optional[torch._C._distributed_c10d.ProcessGroup], default=None):
            The process group to update the timeout for.
            If None, all process groups are updated: the default process group and every group
            created with create_group(), which include the groups that
            initialize_model_parallel() and build_process_group_collection() build.
        pg_collection (ProcessGroupCollection or MultiModuleProcessGroupCollection, optional):
            When pg is None, the groups of this collection are updated as well, including those
            that were not created with create_group(), such as the groups of a grid that a
            framework built itself. Each group is updated once.
    """
    if hasattr(torch.distributed.distributed_c10d, "_set_pg_timeout"):
        torch.distributed.barrier(pg)
        torch.cuda.synchronize()
        try:
            if pg is None:
                global _global_process_group_list
                # None stands for the default process group, which create_group() records first;
                # a run whose groups a framework built may not have called create_group() at all.
                created_groups = _global_process_group_list or [None]
                for group in created_groups:
                    torch.distributed.distributed_c10d._set_pg_timeout(timeout, group)
                for group in _other_process_groups(pg_collection, created_groups):
                    torch.distributed.distributed_c10d._set_pg_timeout(timeout, group)
            else:
                torch.distributed.distributed_c10d._set_pg_timeout(timeout, pg)
        except Exception as e:
            logger.error(f"Error updating pg timeout: {e}")
            logger.error(f"Process group: {pg}")
            logger.error(f"Timeout: {timeout}")
            logger.error(f"Global process group list: {_global_process_group_list}")
            raise e


def _other_process_groups(pg_collection, known_groups):
    """Return each process group of pg_collection that is not in known_groups, once.

    The groups are the collection's fields, the groups of its list and dictionary fields, and,
    for a MultiModuleProcessGroupCollection, those of each module's collection.
    """
    # Imported here because process_groups_config imports this module.
    from megatron.core.process_groups_config import MultiModuleProcessGroupCollection

    if pg_collection is None:
        return []
    if isinstance(pg_collection, MultiModuleProcessGroupCollection):
        collections = list(pg_collection.values())
    else:
        collections = [pg_collection]
    seen = {id(group) for group in known_groups}
    groups = []
    for collection in collections:
        for value in vars(collection).values():
            if isinstance(value, dict):
                members = list(value.values())
            elif isinstance(value, list):
                members = value
            else:
                members = [value]
            for group in members:
                if isinstance(group, torch.distributed.ProcessGroup) and id(group) not in seen:
                    seen.add(id(group))
                    groups.append(group)
    return groups


def create_group(
    ranks=None,
    timeout=None,
    backend=None,
    pg_options=None,
    use_local_synchronization=False,
    group_desc=None,
):
    """Create a process group and record it for update_pg_timeout() and destroy_model_parallel().

    Every group that this module builds is created with this function, which passes its
    arguments to torch.distributed.new_group(). With update_pg_timeout() and
    destroy_model_parallel(), it manages the lifetime of the process groups that this module
    creates. It reads no parallel grid and is not deprecated.
    """
    kwargs = {
        "ranks": ranks,
        "timeout": timeout,
        "backend": backend,
        "pg_options": pg_options,
        "use_local_synchronization": use_local_synchronization,
        "group_desc": group_desc,
    }
    if not is_torch_min_version("2.4.0"):
        kwargs.pop("group_desc")
        if timeout is None:
            # Old version (e.g. v2.1.2) sets default_pg_timeout as default value to timeout
            # in function signature, then check tiemout value type.
            # New version sets None as default value to timeout in function signature. If value
            # is None, torch will give value according to the backend, then check type.
            # So need to unset timeout here if caller doesn't set value. Otherwise there is
            # type error.
            kwargs.pop("timeout")
    group = torch.distributed.new_group(**kwargs)
    global _global_process_group_list
    if _global_process_group_list is None:
        # None stands for the default process group
        _global_process_group_list = [None]
    if group is not None and group != torch.distributed.GroupMember.NON_GROUP_MEMBER:
        _global_process_group_list.append(group)
    return group


def generate_masked_orthogonal_rank_groups(
    world_size: int, parallel_size: List[int], mask: List[bool]
) -> List[List[int]]:
    r"""Generate orthogonal parallel groups based on the parallel size and mask.

    Arguments:
        world_size (int): world size

        parallel_size (List[int]):
            The parallel size of each orthogonal parallel type. For example, if
            tensor_parallel_size = 2, pipeline_model_parallel_group = 3, data_parallel_size = 4,
            and the parallel mapping order is tp-pp-dp, then the parallel_size = [2, 3, 4].

        mask (List[bool]):
            The mask controls which parallel methods the generated groups represent. If mask[i] is
            True, it means the generated group contains the i-th parallelism method. For example,
            if parallel_size = [tp_size, pp_size, dp_size], and mask = [True, False , True], then
            the generated group is the `tp-dp` group, if the mask = [False, True, False], then the
            generated group is the `pp` group.

    Algorithm:
        For orthogonal parallelism, such as tp/dp/pp/cp, the global_rank and
        local_rank satisfy the following equation:
            global_rank = tp_rank + dp_rank * tp_size + pp_rank * tp_size * dp_size (1)
                tp_rank \in [0, tp_size)
                dp_rank \in [0, dp_size)
                pp_rank \in [0, pp_size)

        If we want to get the `dp_group` (tp_size * pp_size groups of dp_size ranks each.
        For example,  if the gpu size is 8 and order is 'tp-pp-dp', size is '2-2-2', and the
        dp_group here is [[0, 4], [1, 5], [2, 6], [3, 7]].)
        The tp_rank and pp_rank will be combined to form the `dp_group_index`.
            dp_group_index = tp_rank + pp_rank * tp_size (2)

        So, Given that tp_rank and pp_rank satisfy equation (2), and dp_rank in
        range(0, dp_size), the ranks in dp_group[dp_group_index] satisfies the
        equation (1).

        This function solve this math problem.

    For example, if the parallel_size = [tp_size, dp_size, pp_size] = [2, 3, 4],
    and the mask = [False, True, False]. Then,
        dp_group_index(0) = tp_rank(0) + pp_rank(0) * 2
        dp_group_index(1) = tp_rank(1) + pp_rank(0) * 2
        ...
        dp_group_index(7) = tp_rank(1) + pp_rank(3) * 2

        dp_group[0] = 0 + range(0, 3) * 2 + 0 = [0, 2, 4]
        dp_group[1] = 1 + range(0, 3) * 2 + 0 = [1, 3, 5]
        ...
        dp_group[7] = 1 + range(0, 3) * 2 + 3 * 2 * 3 = [19, 21, 23]
    """

    def prefix_product(a: List[int], init=1) -> List[int]:
        r = [init]
        for v in a:
            init = init * v
            r.append(init)
        return r

    def inner_product(a: List[int], b: List[int]) -> int:
        return sum([x * y for x, y in zip(a, b)])

    def decompose(index, shape, stride=None):
        """
        This function solve the math problem below:
            There is an equation:
                index = sum(idx[i] * stride[i])
            And given the value of index, stride.
            Return the idx.
        This function will be used to get the pp/dp/pp_rank
        from group_index and rank_in_group.
        """
        if stride is None:
            stride = prefix_product(shape)
        idx = [(index // d) % s for s, d in zip(shape, stride)]
        # stride is a prefix_product result. And the value of stride[-1]
        # is not used.
        assert (
            sum([x * y for x, y in zip(idx, stride[:-1])]) == index
        ), "idx {} with shape {} mismatch the return idx {}".format(index, shape, idx)
        return idx

    masked_shape = [s for s, m in zip(parallel_size, mask) if m]
    unmasked_shape = [s for s, m in zip(parallel_size, mask) if not m]

    global_stride = prefix_product(parallel_size)
    masked_stride = [d for d, m in zip(global_stride, mask) if m]
    unmasked_stride = [d for d, m in zip(global_stride, mask) if not m]

    group_size = prefix_product(masked_shape)[-1]
    num_of_group = world_size // group_size

    ranks = []
    for group_index in range(num_of_group):
        # get indices from unmaksed for group_index.
        decomposed_group_idx = decompose(group_index, unmasked_shape)
        rank = []
        for rank_in_group in range(group_size):
            # get indices from masked for rank_in_group.
            decomposed_rank_idx = decompose(rank_in_group, masked_shape)
            rank.append(
                inner_product(decomposed_rank_idx, masked_stride)
                + inner_product(decomposed_group_idx, unmasked_stride)
            )
        ranks.append(rank)
    return ranks


def create_hierarchical_groups(
    rank,
    ranks,
    hierarchical_group_sizes,
    create_gloo_process_groups=False,
    pg_options=None,
    timeout=None,
    group_desc=None,
):
    """Create hierarchical groups for a set of ranks.
    Taking a group size of 16 as example, so we have a total of 16 GPUs denoted by g0 ... g15.
    If the hierarchical group sizes are [2,2,4], we use 2 GPUs in the first and second level
    of sub-groups, and 4 GPUs in the last level of sub groups. The present function will
    create 8 level-1 sub-groups, 8 level-2 sub-groups and 4 level-3 sub-groups as:
        8 level-1 sub-groups:
            [g0, g1], [g2, g3], [g4, g5], [g6, g7], [g8, g9], [g10, g11], [g12, g13], [g14, g15]
        8 level-2 sub-groups:
            [g0, g2], [g1, g3], [g4, g6], [g5, g7], [g8, g10], [g9, g11], [g12, g14], [g13, g15]
        4 level-3 sub-groups:
            [g0, g4, g8, g12], [g1, g5, g9, g13], [g2, g6, g10, g14], [g3, g7, g11, g15]
    """

    if not HAVE_EINOPS:
        raise ImportError("einops is not installed. Please install it with `pip install einops`.")

    hierarchical_groups = []
    hierarchical_groups_gloo = []
    if not isinstance(pg_options, list):
        pg_options = [pg_options] * len(hierarchical_group_sizes)
    for level in range(len(hierarchical_group_sizes)):
        rearranged_ranks = einops.rearrange(
            np.array(ranks),
            "(l s u) -> (l u) s",
            u=int(np.prod(hierarchical_group_sizes[:level])),
            s=hierarchical_group_sizes[level],
            l=int(np.prod(hierarchical_group_sizes[level + 1 :])),
        ).tolist()
        for sub_ranks in rearranged_ranks:
            sub_group = create_group(
                sub_ranks,
                timeout=timeout,
                pg_options=pg_options[level],
                group_desc=f"HIERARCHICAL_{group_desc}_L{level}",
            )
            if create_gloo_process_groups:
                sub_group_gloo = create_group(
                    sub_ranks,
                    timeout=timeout,
                    backend="gloo",
                    pg_options=pg_options[level],
                    group_desc=f"HIERARCHICAL_{group_desc}_GLOO_L{level}",
                )
            else:
                sub_group_gloo = None
            if rank in sub_ranks:
                hierarchical_groups.append(sub_group)
                hierarchical_groups_gloo.append(sub_group_gloo)
    assert rank not in ranks or len(hierarchical_groups) == len(hierarchical_group_sizes)
    assert rank not in ranks or len(hierarchical_groups_gloo) == len(hierarchical_group_sizes)
    return hierarchical_groups, hierarchical_groups_gloo


def get_valid_dynamic_context_parallel_group_sizes(total_size: int) -> List[int]:
    """Compatibility alias for the pure dynamic-CP topology helper."""
    # Import lazily because context_parallel's layouts depend on tensor_parallel,
    # which imports parallel_state during its own initialization.
    from megatron.core.context_parallel.groups import (
        get_valid_dynamic_context_parallel_group_sizes as get_group_sizes,
    )

    return get_group_sizes(total_size)


def create_dynamic_dp_cp_groups(
    rank: int,
    ranks: Sequence[int],
    pg_options: object,
    min_cp_size: int = 1,
    timeout: Optional[timedelta] = None,
) -> Dict[int, torch.distributed.ProcessGroup]:
    """
    Creates groups required for dynamic DPxCP.
    Creates a new group for every power of 2 from min_cp_size up to the full
    DPxCP group. The full group reuses the existing DPxCP communicator.
    Returns a dictionary indexed by group size.
    """
    dynamic_dp_cp_groups = {}
    valid_group_sizes = get_valid_dynamic_context_parallel_group_sizes(len(ranks))
    if min_cp_size not in valid_group_sizes:
        raise ValueError(
            f"min_dynamic_context_parallel_size={min_cp_size} is not a valid group size "
            f"for DPxCP size {len(ranks)}; expected one of {valid_group_sizes}"
        )
    group_sizes = [
        group_size for group_size in valid_group_sizes if min_cp_size <= group_size < len(ranks)
    ]
    for group_size in group_sizes:
        for i in range(0, len(ranks), group_size):
            group = create_group(
                ranks[i : i + group_size],
                timeout=timeout,
                pg_options=pg_options,
                group_desc=f"DYNAMIC_DP_CP_GROUP_{group_size}",
            )
            if rank in ranks[i : i + group_size]:
                assert (
                    group_size not in dynamic_dp_cp_groups
                ), f"Rank {rank} appears in multiple Dynamic DP CP groups of size {group_size}"
                dynamic_dp_cp_groups[group_size] = group
    return dynamic_dp_cp_groups


class RankGenerator(object):
    """A class for generating rank groups for different modes of parallelism."""

    def __init__(
        self,
        tp: int,
        ep: int,
        dp: int,
        pp: int,
        cp: int,
        order: str,
        rank_offset: int = 0,
        gtp_remat: int = 1,
    ) -> None:
        assert ep == 1 or cp == 1, "Both EP and CP > 1 are not allowed in one rank generator. \
            CP is only included in default RankGenerator, and EP only in expert RankGenerator."

        self.tp = tp
        self.ep = ep
        self.dp = dp
        self.pp = pp
        self.cp = cp
        self.gtp_remat = gtp_remat
        self.rank_offset = rank_offset
        self.world_size = tp * dp * pp * cp * ep * gtp_remat

        self.name_to_size = {
            "tp": self.tp,
            "pp": self.pp,
            "dp": self.dp,
            "ep": self.ep,
            "cp": self.cp,
            "gtp_remat": self.gtp_remat,
        }
        self.order = order
        order = order.lower()

        for name in self.name_to_size.keys():
            if name not in order and self.name_to_size[name] != 1:
                raise RuntimeError(
                    f"The size of ({name}) is ({self.name_to_size[name]}), but you haven't"
                    f"specified the order ({self.order})."
                )
            elif name not in order:
                order = order + "-" + name

        self.order = order
        self.ordered_size = []

        for token in order.split("-"):
            self.ordered_size.append(self.name_to_size[token])

    def get_mask(self, order: str, token: str):
        """Create a mask for the specified tokens based on the given order.

        Args:
            order (str): The order of parallelism types (e.g., 'tp-dp-pp').
            token (str): The specific parallelism types to include in the mask,
                         separated by hyphens (e.g., 'tp-dp').
        """
        ordered_token = order.split("-")
        token_list = token.split("-")
        mask = [False] * len(ordered_token)
        for t in token_list:
            mask[ordered_token.index(t)] = True
        return mask

    def get_ranks(self, token):
        """Get rank group by input token.

        Args:
            token (str):
                Specify the ranks type that want to get. If we want
                to obtain multiple parallel types, we can use a hyphen
                '-' to separate them. For example, if we want to obtain
                the TP_DP group, the token should be 'tp-dp'.
        """
        mask = self.get_mask(self.order, token)
        ranks = generate_masked_orthogonal_rank_groups(self.world_size, self.ordered_size, mask)
        if self.rank_offset > 0:
            for rank_group in ranks:
                for i in range(len(rank_group)):
                    rank_group[i] += self.rank_offset
        return ranks

    def get_gtp_ranks(self, gtp_remat_size: int):
        """Get the GTP weight-sharding groups (singletons when ``gtp_remat_size == 1``)."""
        assert (
            self.gtp_remat == gtp_remat_size
        ), f"gtp_remat axis size ({self.gtp_remat}) != requested gtp_remat_size ({gtp_remat_size})"
        return self.get_ranks('gtp_remat')


def default_embedding_ranks(pp_ranks):
    """Return the default ranks that constitute the stages on which the word embeddings live.
    For most models, these are the first and last pipeline stages."""
    if len(pp_ranks) == 1:
        return [pp_ranks[0]]
    else:
        return [pp_ranks[0], pp_ranks[-1]]


def default_position_embedding_ranks(pp_ranks):
    """Return the default ranks that constitute the stages on which the position embeddings live.
    For most models, this is only the first pipeline stage."""
    return [pp_ranks[0]]


def overwrite_nccl_comm_cfgs(nccl_comm_cfgs, pg_name, key_value_pair):
    """Overwrite the nccl_comm_cfgs for the given pg_name with the given key_value_pair."""
    if pg_name not in nccl_comm_cfgs:
        nccl_comm_cfgs[pg_name] = {}
    nccl_comm_cfgs[pg_name][key_value_pair[0]] = key_value_pair[1]


def _inject_gtp_remat_axis(order_str: str, after: str = "cp") -> str:
    """Inject the 'gtp_remat' axis into a RankGenerator order string for NCCL locality.

    Position controls locality (leftmost token = smallest stride = most adjacent ranks):
      - dense/decoder: inject after 'cp' -> 'tp-cp-gtp_remat-ep-dp-pp' (CP kept more local than
        GTP_remat).
      - expert: inject after 'ep' -> 'tp-cp-ep-gtp_remat-dp-pp' so EP keeps more-local placement
        than EGTP (the MoE EP all-to-all is the heavier expert-side collective).
    When gtp_remat/egtp_remat size is 1 the injected axis is a no-op (singleton groups).
    """
    toks = order_str.split("-")
    if "gtp_remat" in toks:
        return order_str
    anchor = after if after in toks else "tp"
    pos = (toks.index(anchor) + 1) if anchor in toks else 0
    toks.insert(pos, "gtp_remat")
    return "-".join(toks)


def _load_nccl_comm_cfgs(
    nccl_communicator_config_path: Optional[str], high_priority_stream_groups: Optional[List[str]]
) -> dict:
    """Load the NCCL communicator configurations and mark the high priority stream groups."""
    nccl_comm_cfgs = {}
    if nccl_communicator_config_path is not None:
        try:
            import yaml
        except ImportError:
            raise RuntimeError(
                "Cannot import `yaml`. Setting custom nccl communicator configs "
                "requires the yaml package."
            )

        with open(nccl_communicator_config_path, "r") as stream:
            nccl_comm_cfgs = yaml.safe_load(stream)

    # Set is_high_priority_stream flag to the nccl_comm_cfgs if it is in high_priority_stream_groups
    high_priority_stream_groups = high_priority_stream_groups or []
    for pg_name in high_priority_stream_groups:
        overwrite_nccl_comm_cfgs(nccl_comm_cfgs, pg_name, ("is_high_priority_stream", True))
    return nccl_comm_cfgs


@dataclass
class StandardGridExtras:
    """Groups and global rank lists of the standard grid that ProcessGroupCollection has no field
    for. build_process_group_collection() returns them next to the collection, and the
    parallel_state accessors return them after register_process_groups(), which
    initialize_model_parallel() calls.

    A group or rank list is None when this rank is not a member, or when the configuration does
    not build it.
    """

    # Tensor x GTP_remat x data parallel group: the FP8 amax reduction group without CP.
    tp_dp: Optional[torch.distributed.ProcessGroup]
    # Partial data x context parallel group spanning GTP_remat (intra_dp_cp when GTP_remat is 1).
    intra_dp_cp_gtp_remat: Optional[torch.distributed.ProcessGroup]
    # Partial expert data parallel group spanning EGTP_remat (intra_expt_dp when EGTP_remat is 1).
    intra_expt_dp_gtp_remat: Optional[torch.distributed.ProcessGroup]
    # Gloo groups with the ranks of dp, dp_cp, intra_dp_cp, expt_dp and intra_expt_dp. The
    # intra ones are also collection fields, and register_process_groups() takes the collection's.
    dp_gloo: Optional[torch.distributed.ProcessGroup]
    dp_cp_gloo: Optional[torch.distributed.ProcessGroup]
    intra_dp_cp_gloo: Optional[torch.distributed.ProcessGroup]
    expt_dp_gloo: Optional[torch.distributed.ProcessGroup]
    intra_expt_dp_gloo: Optional[torch.distributed.ProcessGroup]
    # Global ranks of every dense weight-replica (dp_cp) group of the grid, on every rank.
    weight_replica_rank_sets: Optional[List[List[int]]]
    # Global ranks of this rank's groups, in the order they were passed to create_group().
    tp_global_ranks: Optional[List[int]]
    pp_global_ranks: Optional[List[int]]
    mp_global_ranks: Optional[List[int]]
    dp_global_ranks: Optional[List[int]]
    dp_cp_global_ranks: Optional[List[int]]
    cp_global_ranks: Optional[List[int]]
    embd_global_ranks: Optional[List[int]]
    pos_embd_global_ranks: Optional[List[int]]
    ep_global_ranks: Optional[List[int]]
    gtp_remat_global_ranks: Optional[List[int]]
    expt_gtp_remat_global_ranks: Optional[List[int]]


def _grid_extras_from_collection(pg_collection: "ProcessGroupCollection") -> StandardGridExtras:
    """The StandardGridExtras that follow from the groups of a collection alone.

    The global rank lists are the ranks of the collection's groups. The partial data parallel
    groups that span GTP_remat are the collection's partial data parallel groups when the
    GTP_remat axis is off or has size 1, and None otherwise. The intra partial Gloo groups are
    the collection's. The tensor x data parallel group, the other Gloo groups and the
    weight-replica rank lists of the other ranks are None: a collection has no field for them.
    """

    def global_ranks(group):
        return None if group is None else torch.distributed.get_process_group_ranks(group)

    def spans_ranks(group):
        return group is not None and group.size() > 1

    return StandardGridExtras(
        tp_dp=None,
        intra_dp_cp_gtp_remat=(
            None if spans_ranks(pg_collection.gtp_remat) else pg_collection.intra_dp_cp
        ),
        intra_expt_dp_gtp_remat=(
            None if spans_ranks(pg_collection.expt_gtp_remat) else pg_collection.intra_expt_dp
        ),
        dp_gloo=None,
        dp_cp_gloo=None,
        intra_dp_cp_gloo=pg_collection.intra_dp_cp_gloo,
        expt_dp_gloo=None,
        intra_expt_dp_gloo=pg_collection.intra_expt_dp_gloo,
        weight_replica_rank_sets=None,
        tp_global_ranks=global_ranks(pg_collection.tp),
        pp_global_ranks=global_ranks(pg_collection.pp),
        mp_global_ranks=global_ranks(pg_collection.mp),
        dp_global_ranks=global_ranks(pg_collection.dp),
        dp_cp_global_ranks=global_ranks(pg_collection.dp_cp),
        cp_global_ranks=global_ranks(pg_collection.cp),
        embd_global_ranks=global_ranks(pg_collection.embd),
        pos_embd_global_ranks=global_ranks(pg_collection.pos_embd),
        ep_global_ranks=global_ranks(pg_collection.ep),
        gtp_remat_global_ranks=global_ranks(pg_collection.gtp_remat),
        expt_gtp_remat_global_ranks=global_ranks(pg_collection.expt_gtp_remat),
    )


def _assert_process_groups_not_initialized() -> None:
    """Raise if process groups are registered that destroy_model_parallel() has not cleared."""
    for group, description in (
        (_DATA_PARALLEL_GROUP, "data parallel group"),
        (_GTP_WEIGHT_REMAT_GROUP, "generalized tensor parallel group"),
        (_CONTEXT_PARALLEL_GROUP, "context parallel group"),
        (_MODEL_PARALLEL_GROUP, "model parallel group"),
        (_TENSOR_MODEL_PARALLEL_GROUP, "tensor model parallel group"),
        (_PIPELINE_MODEL_PARALLEL_GROUP, "pipeline model parallel group"),
        (_EMBEDDING_GROUP, "embedding group"),
        (_POSITION_EMBEDDING_GROUP, "position embedding group"),
        (_TENSOR_AND_DATA_PARALLEL_GROUP, "Tensor + data parallel group"),
        (_TENSOR_AND_CONTEXT_PARALLEL_GROUP, "Tensor + context parallel group"),
        (_EXPERT_GTP_WEIGHT_REMAT_GROUP, "Expert generalized tensor parallel group"),
        (_EXPERT_MODEL_PARALLEL_GROUP, "Expert parallel group"),
        (_EXPERT_TENSOR_PARALLEL_GROUP, "Expert tensor model parallel group"),
        (_EXPERT_TENSOR_AND_MODEL_PARALLEL_GROUP, "Expert tensor + model parallel group"),
        (
            _EXPERT_TENSOR_MODEL_PIPELINE_PARALLEL_GROUP,
            "The expert_tensor_model_pipeline parallel group",
        ),
        (_EXPERT_DATA_PARALLEL_GROUP, "Expert data group"),
        (_EXPERT_DATA_PARALLEL_GROUP_GLOO, "Expert data group-gloo"),
        (_INTRA_PARTIAL_EXPERT_DATA_PARALLEL_GROUP, "Intra partial expert data group"),
        (_INTRA_PARTIAL_EXPERT_DATA_PARALLEL_GROUP_GLOO, "Intra partial expert data group-gloo"),
        (_INTER_PARTIAL_EXPERT_DATA_PARALLEL_GROUP, "Inter partial expert data group"),
        (_INTRA_DISTRIBUTED_OPTIMIZER_INSTANCE_GROUP, "Intra distributed optimizer instance group"),
    ):
        if group is not None:
            raise RuntimeError(
                f"{description} is already initialized. Call destroy_model_parallel() first."
            )


def register_process_groups(
    pg_collection: "ProcessGroupCollection", *, extras: Optional[StandardGridExtras] = None
) -> None:
    """Register the process groups that the parallel_state accessors return.

    initialize_model_parallel() registers the groups it builds with this function. A framework
    that builds its own grid, for example with HyperCommGrid, registers its collection here so
    that code which still reads parallel_state, including
    ProcessGroupCollection.use_mpu_process_groups(), uses that grid. destroy_model_parallel()
    clears the registration; until then get_registered_process_groups() returns pg_collection.

    The groups are registered when this function is called: setting a field of pg_collection
    afterwards does not change what the accessors return. A field that is None or not set
    registers no group, and the accessor of that group then reports it as not initialized.
    dp_cp_ag and expt_dp_ag have no accessor.

    Args:
        pg_collection: The process groups of this rank.
        extras: The groups and global rank lists of the grid that the collection has no field
            for, as build_process_group_collection() returns them. When omitted, they are
            derived from the collection's groups: the global rank lists are the ranks of its
            groups, and the groups that a collection cannot describe, such as the dp, dp_cp and
            expt_dp Gloo groups and the tensor x data parallel group, are not registered. The
            intra partial Gloo groups are collection fields, so they come from pg_collection
            either way.

    Raises:
        TypeError: pg_collection is not a ProcessGroupCollection, or extras is not a
            StandardGridExtras.
        RuntimeError: Process groups are already registered. Call destroy_model_parallel()
            first.
    """
    # Imported here because process_groups_config imports this module.
    from megatron.core.process_groups_config import ProcessGroupCollection

    global _TENSOR_MODEL_PARALLEL_GROUP, _PIPELINE_MODEL_PARALLEL_GROUP, _MODEL_PARALLEL_GROUP
    global _EMBEDDING_GROUP, _POSITION_EMBEDDING_GROUP
    global _CONTEXT_PARALLEL_GROUP, _TENSOR_AND_CONTEXT_PARALLEL_GROUP
    global _HIERARCHICAL_CONTEXT_PARALLEL_GROUPS
    global _EXPERT_MODEL_PARALLEL_GROUP, _EXPERT_TENSOR_PARALLEL_GROUP
    global _EXPERT_TENSOR_AND_MODEL_PARALLEL_GROUP, _EXPERT_TENSOR_MODEL_PIPELINE_PARALLEL_GROUP
    global _EXPERT_TENSOR_MODEL_PIPELINE_PARALLEL_GROUP_WITH_EGTP
    global _TENSOR_AND_DATA_PARALLEL_GROUP, _TENSOR_AND_DATA_PARALLEL_GROUP_WITH_CP
    global _DATA_PARALLEL_GROUP, _DATA_PARALLEL_GROUP_WITH_GTP_REMAT
    global _DATA_PARALLEL_GROUP_WITH_CP, _DATA_PARALLEL_GROUP_WITH_CP_WITH_GTP_REMAT
    global _INTRA_PARTIAL_DATA_PARALLEL_GROUP_WITH_CP
    global _INTRA_PARTIAL_DATA_PARALLEL_GROUP_WITH_CP_WITH_GTP_REMAT
    global _GTP_WEIGHT_REMAT_GROUP, _EXPERT_GTP_WEIGHT_REMAT_GROUP
    global _EXPERT_DATA_PARALLEL_GROUP, _EXPERT_DATA_PARALLEL_GROUP_WITH_GTP_REMAT
    global _INTRA_PARTIAL_EXPERT_DATA_PARALLEL_GROUP
    global _INTRA_PARTIAL_EXPERT_DATA_PARALLEL_GROUP_WITH_GTP_REMAT
    global _INTER_PARTIAL_EXPERT_DATA_PARALLEL_GROUP, _INTRA_DISTRIBUTED_OPTIMIZER_INSTANCE_GROUP
    global _INTER_PARTIAL_DATA_PARALLEL_GROUP_WITH_CP
    global _DATA_PARALLEL_GROUP_GLOO, _DATA_PARALLEL_GROUP_WITH_CP_GLOO
    global _INTRA_PARTIAL_DATA_PARALLEL_GROUP_WITH_CP_GLOO
    global _EXPERT_DATA_PARALLEL_GROUP_GLOO, _INTRA_PARTIAL_EXPERT_DATA_PARALLEL_GROUP_GLOO
    global _TENSOR_MODEL_PARALLEL_GLOBAL_RANKS, _PIPELINE_GLOBAL_RANKS, _MODEL_PARALLEL_GLOBAL_RANKS
    global _DATA_PARALLEL_GLOBAL_RANKS, _DATA_PARALLEL_GLOBAL_RANKS_WITH_CP
    global _CONTEXT_PARALLEL_GLOBAL_RANKS, _EMBEDDING_GLOBAL_RANKS, _POSITION_EMBEDDING_GLOBAL_RANKS
    global _EXPERT_MODEL_PARALLEL_RANKS
    global _GTP_WEIGHT_REMAT_GLOBAL_RANKS, _EXPERT_GTP_WEIGHT_REMAT_GLOBAL_RANKS
    global _WEIGHT_REPLICA_RANK_SETS
    global _REGISTERED_PROCESS_GROUPS

    if not isinstance(pg_collection, ProcessGroupCollection):
        raise TypeError(
            f"pg_collection must be a ProcessGroupCollection, got {type(pg_collection).__name__}"
        )
    if extras is not None and not isinstance(extras, StandardGridExtras):
        raise TypeError(f"extras must be a StandardGridExtras, got {type(extras).__name__}")

    _assert_process_groups_not_initialized()
    if _REGISTERED_PROCESS_GROUPS is not None:
        raise RuntimeError(
            "Process groups are already registered. Call destroy_model_parallel() first."
        )

    if extras is None:
        extras = _grid_extras_from_collection(pg_collection)

    _TENSOR_MODEL_PARALLEL_GROUP = pg_collection.tp
    _PIPELINE_MODEL_PARALLEL_GROUP = pg_collection.pp
    _MODEL_PARALLEL_GROUP = pg_collection.mp
    _EMBEDDING_GROUP = pg_collection.embd
    _POSITION_EMBEDDING_GROUP = pg_collection.pos_embd
    _CONTEXT_PARALLEL_GROUP = pg_collection.cp
    _TENSOR_AND_CONTEXT_PARALLEL_GROUP = pg_collection.tp_cp
    _HIERARCHICAL_CONTEXT_PARALLEL_GROUPS = pg_collection.hcp
    _EXPERT_MODEL_PARALLEL_GROUP = pg_collection.ep
    _EXPERT_TENSOR_PARALLEL_GROUP = pg_collection.expt_tp
    _EXPERT_TENSOR_AND_MODEL_PARALLEL_GROUP = pg_collection.tp_ep
    _EXPERT_TENSOR_MODEL_PIPELINE_PARALLEL_GROUP = pg_collection.tp_ep_pp
    _EXPERT_TENSOR_MODEL_PIPELINE_PARALLEL_GROUP_WITH_EGTP = pg_collection.tp_ep_pp_with_egtp_remat
    _TENSOR_AND_DATA_PARALLEL_GROUP = extras.tp_dp
    _TENSOR_AND_DATA_PARALLEL_GROUP_WITH_CP = pg_collection.tp_dp_cp
    _DATA_PARALLEL_GROUP = pg_collection.dp
    _DATA_PARALLEL_GROUP_WITH_GTP_REMAT = pg_collection.dp_gtp_remat
    _DATA_PARALLEL_GROUP_WITH_CP = pg_collection.dp_cp
    _DATA_PARALLEL_GROUP_WITH_CP_WITH_GTP_REMAT = pg_collection.dp_cp_gtp_remat
    _INTRA_PARTIAL_DATA_PARALLEL_GROUP_WITH_CP = pg_collection.intra_dp_cp
    _INTRA_PARTIAL_DATA_PARALLEL_GROUP_WITH_CP_WITH_GTP_REMAT = extras.intra_dp_cp_gtp_remat
    if pg_collection.dynamic_cp is not None:
        _DYNAMIC_DP_CP_GROUPS.update(pg_collection.dynamic_cp)
    # With TP1 the TP x runtime-CP accessors return the runtime CP groups, so this map only
    # holds the groups built for TP > 1.
    if (
        pg_collection.tp is not None
        and pg_collection.tp.size() > 1
        and pg_collection.dynamic_tp_cp is not None
    ):
        _DYNAMIC_TENSOR_DATA_CONTEXT_PARALLEL_GROUPS.update(pg_collection.dynamic_tp_cp)
    _GTP_WEIGHT_REMAT_GROUP = pg_collection.gtp_remat
    _EXPERT_GTP_WEIGHT_REMAT_GROUP = pg_collection.expt_gtp_remat
    _EXPERT_DATA_PARALLEL_GROUP = pg_collection.expt_dp
    _EXPERT_DATA_PARALLEL_GROUP_WITH_GTP_REMAT = pg_collection.expt_dp_gtp_remat
    _INTRA_PARTIAL_EXPERT_DATA_PARALLEL_GROUP = pg_collection.intra_expt_dp
    _INTRA_PARTIAL_EXPERT_DATA_PARALLEL_GROUP_WITH_GTP_REMAT = extras.intra_expt_dp_gtp_remat
    _INTER_PARTIAL_EXPERT_DATA_PARALLEL_GROUP = pg_collection.inter_expt_dist_opt
    _INTER_PARTIAL_DATA_PARALLEL_GROUP_WITH_CP = pg_collection.inter_dist_opt
    _INTRA_DISTRIBUTED_OPTIMIZER_INSTANCE_GROUP = pg_collection.intra_dist_opt

    _DATA_PARALLEL_GROUP_GLOO = extras.dp_gloo
    _DATA_PARALLEL_GROUP_WITH_CP_GLOO = extras.dp_cp_gloo
    _INTRA_PARTIAL_DATA_PARALLEL_GROUP_WITH_CP_GLOO = pg_collection.intra_dp_cp_gloo
    _EXPERT_DATA_PARALLEL_GROUP_GLOO = extras.expt_dp_gloo
    _INTRA_PARTIAL_EXPERT_DATA_PARALLEL_GROUP_GLOO = pg_collection.intra_expt_dp_gloo

    _TENSOR_MODEL_PARALLEL_GLOBAL_RANKS = extras.tp_global_ranks
    _PIPELINE_GLOBAL_RANKS = extras.pp_global_ranks
    _MODEL_PARALLEL_GLOBAL_RANKS = extras.mp_global_ranks
    _DATA_PARALLEL_GLOBAL_RANKS = extras.dp_global_ranks
    _DATA_PARALLEL_GLOBAL_RANKS_WITH_CP = extras.dp_cp_global_ranks
    _CONTEXT_PARALLEL_GLOBAL_RANKS = extras.cp_global_ranks
    _EMBEDDING_GLOBAL_RANKS = extras.embd_global_ranks
    _POSITION_EMBEDDING_GLOBAL_RANKS = extras.pos_embd_global_ranks
    _EXPERT_MODEL_PARALLEL_RANKS = extras.ep_global_ranks
    _GTP_WEIGHT_REMAT_GLOBAL_RANKS = extras.gtp_remat_global_ranks
    _EXPERT_GTP_WEIGHT_REMAT_GLOBAL_RANKS = extras.expt_gtp_remat_global_ranks
    _WEIGHT_REPLICA_RANK_SETS = extras.weight_replica_rank_sets

    _REGISTERED_PROCESS_GROUPS = pg_collection


def get_registered_process_groups() -> Optional["ProcessGroupCollection"]:
    """Return the collection passed to register_process_groups(), or None if there is none.

    initialize_model_parallel() registers the collection it returns. destroy_model_parallel()
    clears the registration.
    """
    return _REGISTERED_PROCESS_GROUPS


# pylint: disable=C0301
def build_process_group_collection(
    *,
    tensor_model_parallel_size: int = 1,
    pipeline_model_parallel_size: int = 1,
    pipeline_model_parallel_comm_backend: Optional[str] = None,
    use_sharp: bool = False,
    context_parallel_size: int = 1,
    hierarchical_context_parallel_sizes: Optional[List[int]] = None,
    expert_model_parallel_size: int = 1,
    gtp_remat_size: int = 1,
    expert_gtp_remat_size: int = 1,
    num_distributed_optimizer_instances: int = 1,
    expert_tensor_parallel_size: Optional[int] = None,
    nccl_communicator_config_path: Optional[str] = None,
    distributed_timeout_minutes: int = 30,
    order: str = "tp-cp-ep-dp-pp",
    get_embedding_ranks: Optional[Callable[[List[int], Optional[int]], List[int]]] = None,
    get_position_embedding_ranks: Optional[Callable[[List[int], Optional[int]], List[int]]] = None,
    create_gloo_process_groups: bool = True,
    high_priority_stream_groups: Optional[List[str]] = None,
    sharp_enabled_group: Optional[str] = None,
    rank_offset: int = 0,
    local_world_size: Optional[int] = None,
    dynamic_context_parallel: bool = False,
    min_dynamic_context_parallel_size: int = 1,
    gtp_remat_num_sequence_shards: int = 1,
    expert_num_distributed_optimizer_instances: Optional[int] = None,
) -> Tuple["ProcessGroupCollection", StandardGridExtras]:
    """Create the model and data parallel groups without registering them in parallel_state.

    initialize_model_parallel() calls this function and registers the result. Group creation is
    collective: every rank of the default process group calls this function with the same
    arguments, including ranks outside the [rank_offset, rank_offset + local_world_size) window,
    which belong to none of the groups. With use_sharp on the dp group, or with
    dynamic_context_parallel, this function runs a barrier on the data x context parallel group
    of each rank, so every rank must then be inside the window.

    Besides creating the groups, this function clears the calling thread's DTensor sharding
    cache and sets the NCCL_COLLNET_ENABLE, UCC and UCX environment variables that use_sharp and
    the "ucc" pipeline backend need. It records the groups in the list of created groups that
    update_pg_timeout() updates and destroy_model_parallel() destroys, so the next
    destroy_model_parallel() also destroys the groups of a collection that is not registered.

    Args:
        tensor_model_parallel_size (int, default = 1):
            The number of GPUs to split individual tensors across.

        pipeline_model_parallel_size (int, default = 1):
            The number of tensor parallel GPU groups to split the
            Transformer layers across. For example, if
            tensor_model_parallel_size is 4 and
            pipeline_model_parallel_size is 2, the model will be split
            into 2 groups of 4 GPUs.

        pipeline_model_parallel_comm_backend (str, optional):
            The backend to use for pipeline parallel communication.
            If None, the default backend will be used.

        use_sharp (bool, default = False):
            Set the use of SHARP for the collective communications of
            data-parallel process groups. When `True`, run barrier
            within each data-parallel process group, which specifies
            the SHARP application target groups.

        context_parallel_size (int, default = 1):
            Runtime context-parallel group size, excluding TP/SP. When sequence sharding
            within GTP_remat is enabled, this includes those additional sequence partitions:
            runtime_CP = configured_CP * gtp_remat_num_sequence_shards.
            Python callers must supply runtime_CP.

            The number of tensor parallel GPU groups to split the
            network input sequence length across. Compute of attention
            module requires tokens of full sequence length, so GPUs
            in a context parallel group need to communicate with each
            other to exchange information of other sequence chunks.
            Each GPU and its counterparts in other tensor parallel
            groups compose a context parallel group.

            For example, assume we have 8 GPUs, if tensor model parallel
            size is 4 and context parallel size is 2, the network input
            will be split into two sequence chunks, which are processed
            by 2 different groups of 4 GPUs. One chunk is processed by
            GPU0-3, the other chunk is processed by GPU4-7. Four groups
            are build to do context parallel communications: [GPU0, GPU4],
            [GPU1, GPU5], [GPU2, GPU6], and [GPU3, GPU7].

            Context parallelism partitions sequence length, so it has no
            impact on weights, which means weights are duplicated among
            GPUs in a context parallel group. Hence, weight gradients
            all-reduce is required in backward. For simplicity, we piggyback
            GPUs of context parallelism on data parallel group for
            weight gradient all-reduce.

        dynamic_context_parallel (bool, default = False):
            Create the runtime DPxCP subgroup family used by dynamic context
            parallelism.

        min_dynamic_context_parallel_size (int, default = 1):
            Smallest runtime CP group to create. It must be one of the valid
            subgroup sizes for the DPxCP domain.

        expert_model_parallel_size (int, default = 1):
            The number of Mixture of Experts parallel GPUs in each expert
            parallel group.

        gtp_remat_size (int, default = 1):
            Generalized tensor parallelism with weight rematerialization (GTP).
            Shards model weights along ``out_features`` across this many ranks;
            each weight is rematerialized independently (per-weight, not per-
            layer) via async all-gather on every forward AND backward pass. A
            first-class orthogonal axis (world_size = TP*CP*GTP*DP). Maps to the
            dataclass field ``ModelParallelConfig.gtp_weight_remat_size``.
            NOTE: "remat" here is NOT activation recomputation/checkpointing.

        gtp_remat_num_sequence_shards (int, default = 1):
            Sequence-shard count within GTP_remat, excluding TP/SP. Must divide gtp_remat_size
            and context_parallel_size, which is the total runtime CP group size.

        expert_gtp_remat_size (int, default = 1):
            Expert-side counterpart of ``gtp_remat_size`` — shards routed-expert
            weights along ``out_features`` and rematerializes per-weight on
            every forward AND backward pass. A first-class orthogonal axis on the
            expert grid. Independent from ``gtp_remat_size``. Maps to
            ``ModelParallelConfig.expert_gtp_weight_remat_size``.

        num_distributed_optimizer_instances (int, default = 1):
            The number of distributed optimizer replicas across the data-
            parallel domain.

        expert_tensor_parallel_size (int, default = tp_size):
            The number of GPUs to split individual tensors of expert.

        nccl_communicator_config_path (str, default = None):
            Path to the yaml file of NCCL communicator configurations.
            `min_ctas`, `max_ctas`, and `cga_cluster_size` can be set
            for each communicator.

        distributed_timeout_minutes (int, default = 30): Timeout, in
            minutes,for operations executed against distributed
            process groups. See PyTorch documentation at
            https://pytorch.org/docs/stable/distributed.html for
            caveats.

        order (str, default=tp-dp-pp):
            The rank initialization order of parallelism. Now we support
            tp-dp-pp and tp-pp-dp orders.

        get_embedding_ranks (Callable[[List[int], Optional[int]], List[int]], optional, default=None):
            A function that takes in a list of ranks for a pipeline group and returns
            those ranks that should have embeddings.

        get_position_embedding_ranks (Callable[[List[int], Optional[int]], List[int]], optional, default=None):
            A function that takes in a list of ranks for a pipeline group, and returns
            those ranks that should have position embeddings.

        create_gloo_process_groups (bool, default = True):
            Create Gloo process groups if set to True. If set to False, Gloo process groups are
            not created and calls to get Gloo process groups will result in assertion errors.

        high_priority_stream_groups (List[str], default = None):
            Specify which communicator groups should use high priority streams during creation.
            Assigning high priority to communication streams ensures that communication kernels
            are scheduled with higher priority, minimizing the exposed communication when it is
            overlapped with other computation kernels.
            Example: initialize_parallel_groups(..., high_priority_stream_groups=['dp_cp','ep_dp'])

        sharp_enabled_group (str, default = None):
            Specify which communicator group should use SHARP communication.
            This option is only valid when use_sharp is True.
            By default (None), it is enabled from dp group.
            Available options (choose one): [dp, dp_replica]

        expert_num_distributed_optimizer_instances (int, default = None):
            Same as ``num_distributed_optimizer_instances``, for the expert data-parallel
            domain. Defaults to ``num_distributed_optimizer_instances``.

    Returns:
        A ``(pg_collection, extras)`` pair. ``pg_collection`` sets every ProcessGroupCollection
        field; a field is None when this rank is not a member of the group or the configuration
        does not build it (for example ``inter_dist_opt`` with one distributed optimizer
        instance, or ``hcp`` without hierarchical context parallelism). ``dynamic_cp`` and
        ``dynamic_tp_cp`` are empty without dynamic context parallelism. ``dp_cp_ag`` and
        ``expt_dp_ag`` are None: create_all_gather_groups() builds those groups. ``extras``
        holds the groups and rank lists that the collection has no field for.

    Let's say we have a total of 16 GPUs denoted by g0 ... g15 and we
    use 2 GPUs to parallelize the model tensor, and 4 GPUs to parallelize
    the model pipeline. The present function will
    create 8 tensor model-parallel groups, 4 pipeline model-parallel groups
    and 8 data-parallel groups as:
        8 data_parallel groups:
            [g0, g2], [g1, g3], [g4, g6], [g5, g7], [g8, g10], [g9, g11], [g12, g14], [g13, g15]
        8 tensor model-parallel groups:
            [g0, g1], [g2, g3], [g4, g5], [g6, g7], [g8, g9], [g10, g11], [g12, g13], [g14, g15]
        4 pipeline model-parallel groups:
            [g0, g4, g8, g12], [g1, g5, g9, g13], [g2, g6, g10, g14], [g3, g7, g11, g15]
    Note that for efficiency, the caller should make sure adjacent ranks
    are on the same DGX box. For example if we are using 2 DGX-1 boxes
    with a total of 16 GPUs, rank 0 to 7 belong to the first box and
    ranks 8 to 15 belong to the second box.
    """
    if expert_num_distributed_optimizer_instances is None:
        expert_num_distributed_optimizer_instances = num_distributed_optimizer_instances

    # NCCL restricts IB SHARP usage to a single communicator group—the first one created
    # with NCCL_COLLNET_ENABLE=1. After this group is created, NCCL_COLLNET_ENABLE must be
    # set to 0 for subsequent groups.
    if "NCCL_COLLNET_ENABLE" in os.environ:
        del os.environ["NCCL_COLLNET_ENABLE"]

    if use_sharp:
        if sharp_enabled_group is None:
            # By default, SHARP is enabled from dp group.
            sharp_enabled_group = "dp"
        else:
            # Currently, only dp and dp_replica groups are supported for SHARP.
            assert sharp_enabled_group in ["dp", "dp_replica"], "Invalid sharp_enabled_group"
            if sharp_enabled_group == "dp_replica":
                assert (
                    expert_num_distributed_optimizer_instances > 1
                ), "dp_replica group requires expert_num_distributed_optimizer_instances > 1"
    else:
        assert (
            sharp_enabled_group is None
        ), "sharp_enabled_group is only valid when use_sharp is True"

    if get_embedding_ranks is None:
        get_embedding_ranks = default_embedding_ranks

    if get_position_embedding_ranks is None:
        get_position_embedding_ranks = default_position_embedding_ranks

    # Finalization may run on a different thread during in-process restart. DTensor
    # caches are thread-local, so invalidate them on the model's thread as well.
    _clear_dtensor_sharding_cache()

    # Get world size and rank. Ensure some consistencies.
    assert torch.distributed.is_initialized()
    world_size: int = (
        local_world_size if local_world_size is not None else torch.distributed.get_world_size()
    )

    # GTP_remat requires a single distributed-optimizer instance: partial-distopt sharding of the
    # data domain would need gtp_remat-aware sizing. Assert early so all group builds below can
    # assume one instance when GTP_remat/EGTP is active.
    assert not (
        (gtp_remat_size > 1 or expert_gtp_remat_size > 1)
        and max(num_distributed_optimizer_instances, expert_num_distributed_optimizer_instances) > 1
    ), "GTP_remat with num_distributed_optimizer_instances > 1 is not yet supported."

    # Resolve weight placement separately from token ownership. Only bootstrap sees
    # the shared CP/GTP factors; downstream consumers receive concrete groups.
    layout = None
    if gtp_remat_num_sequence_shards != 1:
        if context_parallel_size % gtp_remat_num_sequence_shards:
            raise ValueError(
                f"Runtime context_parallel_size ({context_parallel_size}) must be divisible by "
                f"gtp_remat_num_sequence_shards ({gtp_remat_num_sequence_shards})"
            )
        layout = GTPParallelLayout(
            world_size,
            tensor_model_parallel_size,
            pipeline_model_parallel_size,
            context_parallel_size // gtp_remat_num_sequence_shards,
            gtp_remat_size,
            num_sequence_shards=gtp_remat_num_sequence_shards,
            rank_offset=rank_offset,
        )

    model_size = (
        tensor_model_parallel_size
        * pipeline_model_parallel_size
        * context_parallel_size
        * gtp_remat_size
    )
    if layout is not None:
        model_size = layout.minimum_world_size

    if world_size % model_size != 0:
        raise RuntimeError(f"world_size ({world_size}) is not divisible by {model_size}")

    data_parallel_size: int = world_size // model_size

    rank = torch.distributed.get_rank()

    nccl_comm_cfgs = _load_nccl_comm_cfgs(
        nccl_communicator_config_path, high_priority_stream_groups
    )

    decoder_order = _inject_gtp_remat_axis(order, after="cp")

    if layout is not None:
        token_rank_generator = layout.data
        weight_rank_generator = layout.weights
    else:
        token_rank_generator = RankGenerator(
            tp=tensor_model_parallel_size,
            ep=1,
            dp=data_parallel_size,
            pp=pipeline_model_parallel_size,
            cp=context_parallel_size,
            order=decoder_order,
            rank_offset=rank_offset,
            gtp_remat=gtp_remat_size,
        )
        weight_rank_generator = token_rank_generator
    weight_replica_rank_sets = (
        layout.weights.get_ranks("dp")
        if layout is not None
        else token_rank_generator.get_ranks("dp-cp")
    )

    # Build expert rank generator
    if expert_tensor_parallel_size is None:
        expert_tensor_parallel_size = tensor_model_parallel_size
    # EGTP is a world-size factor for the expert grid too (mirrors gtp_remat on the dense grid).
    expert_tensor_model_pipeline_parallel_size = (
        expert_tensor_parallel_size
        * expert_model_parallel_size
        * pipeline_model_parallel_size
        * expert_gtp_remat_size
    )
    expert_data_parallel_size = world_size // expert_tensor_model_pipeline_parallel_size
    if world_size % expert_tensor_model_pipeline_parallel_size != 0:
        raise RuntimeError(
            f"world_size ({world_size}) is not divisible by expert_tensor_model_pipeline_parallel size ({expert_tensor_model_pipeline_parallel_size})"
        )

    expert_order = _inject_gtp_remat_axis(order, after="ep")
    expert_decoder_rank_generator = RankGenerator(
        tp=expert_tensor_parallel_size,
        ep=expert_model_parallel_size,
        dp=expert_data_parallel_size,
        pp=pipeline_model_parallel_size,
        cp=1,
        order=expert_order,
        rank_offset=rank_offset,
        gtp_remat=expert_gtp_remat_size,
    )

    assert (
        order.endswith("pp")
        or pipeline_model_parallel_size == 1
        or expert_data_parallel_size == data_parallel_size
    ), "When not using pp-last rank ordering, the data parallel size of the attention and moe layers must be the same"

    assert token_rank_generator.get_ranks("pp") == expert_decoder_rank_generator.get_ranks("pp"), (
        "Pipeline parallel groups must match for dense and expert layers, "
        f"but got {token_rank_generator.get_ranks('pp')} "
        f"and {expert_decoder_rank_generator.get_ranks('pp')}"
    )

    timeout = timedelta(minutes=distributed_timeout_minutes)

    # Build the data-parallel groups.
    dp = None
    dp_gloo = None
    dp_global_ranks = None
    dp_cp = None
    dp_cp_gloo = None
    dp_cp_global_ranks = None
    intra_dp_cp = None
    intra_dp_cp_gloo = None

    num_weight_replicas = len(weight_replica_rank_sets[0])
    assert (
        num_weight_replicas % num_distributed_optimizer_instances == 0
    ), "Data parallel size should be divisible by partial DistOpt shard factor"
    intra_partial_data_parallel_size = num_weight_replicas // num_distributed_optimizer_instances

    # Build the actual weight-shard group, independently of the token layout.
    gtp_remat = None
    gtp_remat_global_ranks = None
    for gtp_ranks in weight_rank_generator.get_ranks("gtp_remat"):
        group = create_group(
            gtp_ranks,
            timeout=timeout,
            pg_options=get_nccl_options("gtp_remat", nccl_comm_cfgs),
            group_desc="GTP_WEIGHT_REMAT_GROUP",
        )
        if rank in gtp_ranks:
            gtp_remat = group
            gtp_remat_global_ranks = gtp_ranks

    # Disable Gloo under GTP_remat (out of scope; the GTP_remat optimizer uses DCP).
    if gtp_remat_size > 1:
        create_gloo_process_groups = False

    # Set NCCL_COLLNET_ENABLE to 1 to enable SHARP for the dp group.
    if sharp_enabled_group == "dp":
        os.environ["NCCL_COLLNET_ENABLE"] = "1"

    # In case of using SHARP, the dp-cp group requires to use NCCL COLLNET feature.
    # Due to the hardware limitation, only the initially created communication group
    # is eligible for using the NCCL COLLNET feature.
    # Therefore, dp-cp group, which potentially requires SHARP-enablement,
    # need to be created before all the other groups
    for ranks_with_cp in weight_replica_rank_sets:
        group_with_cp = create_group(
            ranks_with_cp,
            timeout=timeout,
            pg_options=get_nccl_options("dp_cp", nccl_comm_cfgs),
            group_desc="DATA_PARALLEL_GROUP_WITH_CP",
        )
        if create_gloo_process_groups:
            group_with_cp_gloo = create_group(
                ranks_with_cp,
                timeout=timeout,
                backend="gloo",
                group_desc="DATA_PARALLEL_GROUP_WITH_CP_GLOO",
            )
        else:
            group_with_cp_gloo = None
        if rank in ranks_with_cp:
            dp_cp = group_with_cp
            dp_cp_gloo = group_with_cp_gloo
            dp_cp_global_ranks = ranks_with_cp

        if num_distributed_optimizer_instances > 1:
            # Create groups for intra-partial DP domain
            for i in range(num_distributed_optimizer_instances):
                intra_partial_dp_ranks_with_cp = ranks_with_cp[
                    (i * intra_partial_data_parallel_size) : (
                        (i + 1) * intra_partial_data_parallel_size
                    )
                ]
                intra_partial_dp_group_with_cp = create_group(
                    intra_partial_dp_ranks_with_cp,
                    timeout=timeout,
                    pg_options=get_nccl_options("intra_dp_cp", nccl_comm_cfgs),
                    group_desc="INTRA_PARTIAL_DATA_PARALLEL_GROUP_WITH_CP",
                )
                if create_gloo_process_groups:
                    intra_partial_dp_group_with_cp_gloo = create_group(
                        intra_partial_dp_ranks_with_cp,
                        timeout=timeout,
                        backend="gloo",
                        group_desc="INTRA_PARTIAL_DATA_PARALLEL_GROUP_WITH_CP_GLOO",
                    )
                else:
                    intra_partial_dp_group_with_cp_gloo = None
                if rank in intra_partial_dp_ranks_with_cp:
                    intra_dp_cp = intra_partial_dp_group_with_cp
                    intra_dp_cp_gloo = intra_partial_dp_group_with_cp_gloo
        else:
            intra_dp_cp = dp_cp
            intra_dp_cp_gloo = dp_cp_gloo

    # Apply SHARP to the dp group.
    if sharp_enabled_group == "dp":
        if rank == 0:
            logger.info(
                "The number of process groups to use SHARP with depends on the type "
                "of the network switch. Nvidia QM1 switch supports SAHRP up to 8 "
                "process groups and QM2 supports up to 256 process groups. We apply "
                "SHARP to the communications of the data-parallel domain. If the "
                "number of data-parallel process groups is larger than the max "
                "process groups that the network switch supports, the communication "
                "will fall back to non-SHARP operators. To enable SHARP, "
                "`#SBATCH_NETWORK=sharp` should be set in the sbatch script."
            )
        # PyTorch is performing lazy initialization of the communicator group.
        # Therefore, we need to perform a nccl call to ensure that the communicator group is created.
        assert dp_cp is not None, "data parallel group with CP is not initialized"
        torch.distributed.barrier(group=dp_cp, device_ids=[torch.cuda.current_device()])
        torch.cuda.synchronize()
        # Set `NCCL_COLLNET_ENABLE=0` to restrict SHARP application to the dp group.
        if "NCCL_COLLNET_ENABLE" in os.environ:
            del os.environ["NCCL_COLLNET_ENABLE"]

    dynamic_dp_cp = {}
    dynamic_tp_dp_cp = {}
    if dynamic_context_parallel:
        dp_cp_rank_groups = token_rank_generator.get_ranks("dp-cp")
        for ranks_with_cp in dp_cp_rank_groups:
            dynamic_dp_cp.update(
                create_dynamic_dp_cp_groups(
                    rank,
                    ranks_with_cp,
                    get_nccl_options("dp_cp", nccl_comm_cfgs),
                    min_cp_size=min_dynamic_context_parallel_size,
                    timeout=timeout,
                )
            )

        # Include the full domain in the snapshot even when min_cp_size selects
        # only this group. The communicator already exists; no new group is needed.
        dynamic_dp_cp[data_parallel_size * context_parallel_size] = dp_cp

        # A layout conversion after TP sequence scattering must communicate
        # over the Cartesian product of TP and the runtime DPxCP subgroup.
        # Build those products from matching DPxCP lanes while keeping the
        # GTP-remat and PP coordinates fixed.
        if tensor_model_parallel_size > 1:
            valid_group_sizes = get_valid_dynamic_context_parallel_group_sizes(
                data_parallel_size * context_parallel_size
            )
            for tp_dp_cp_ranks in token_rank_generator.get_ranks('tp-dp-cp'):
                parent_ranks = set(tp_dp_cp_ranks)
                dp_cp_lanes = [
                    lane for lane in dp_cp_rank_groups if set(lane).issubset(parent_ranks)
                ]
                assert len(dp_cp_lanes) == tensor_model_parallel_size
                for group_size in valid_group_sizes:
                    if group_size < min_dynamic_context_parallel_size:
                        continue
                    for start in range(0, len(dp_cp_lanes[0]), group_size):
                        subgroup_ranks = [
                            lane[dp_cp_index]
                            for dp_cp_index in range(start, start + group_size)
                            for lane in dp_cp_lanes
                        ]
                        group = create_group(
                            subgroup_ranks,
                            timeout=timeout,
                            pg_options=get_nccl_options("tp_cp", nccl_comm_cfgs),
                            group_desc=f"DYNAMIC_TENSOR_DATA_CONTEXT_GROUP_{group_size}",
                        )
                        if rank in subgroup_ranks:
                            assert group_size not in dynamic_tp_dp_cp
                            dynamic_tp_dp_cp[group_size] = group

        # NCCL initializes communicators lazily. Touch every local runtime
        # group, including the singleton CP-off group, in a deterministic order.
        data_parallel_size_with_cp = data_parallel_size * context_parallel_size
        valid_group_sizes = get_valid_dynamic_context_parallel_group_sizes(
            data_parallel_size_with_cp
        )
        if min_dynamic_context_parallel_size not in valid_group_sizes:
            raise ValueError(
                "min_dynamic_context_parallel_size="
                f"{min_dynamic_context_parallel_size} is not a valid group size for "
                f"DPxCP size {data_parallel_size_with_cp}; expected one of {valid_group_sizes}"
            )
        for group_size in valid_group_sizes:
            if group_size < min_dynamic_context_parallel_size:
                continue
            assert dp_cp is not None, "data parallel group with CP is not initialized"
            group = dp_cp if dp_cp.size() == group_size else dynamic_dp_cp[group_size]
            torch.distributed.barrier(group=group, device_ids=[torch.cuda.current_device()])
            torch.cuda.synchronize()
            if tensor_model_parallel_size > 1:
                # Also touch the TP x runtime-CP group of this size built above.
                tp_cp_group = dynamic_tp_dp_cp[group_size]
                torch.distributed.barrier(
                    group=tp_cp_group, device_ids=[torch.cuda.current_device()]
                )
                torch.cuda.synchronize()

    for ranks in token_rank_generator.get_ranks("dp"):
        group = create_group(
            ranks,
            timeout=timeout,
            pg_options=get_nccl_options("dp", nccl_comm_cfgs),
            group_desc="DATA_PARALLEL_GROUP",
        )
        if create_gloo_process_groups:
            group_gloo = create_group(
                ranks, timeout=timeout, backend="gloo", group_desc="DATA_PARALLEL_GROUP_GLOO"
            )
        else:
            group_gloo = None
        if rank in ranks:
            dp = group
            dp_gloo = group_gloo
            dp_global_ranks = ranks

    # Full data-distribution groups: span gtp_remat explicitly
    # ('gtp_remat-dp' / 'gtp_remat-dp-cp'). Used only for batch split, num-microbatches, gradient
    # scaling, and reductions covering every distinct-data rank. No Gloo (data distribution uses
    # ranks/sizes only). When GTP_remat is inactive they alias the default groups built above.
    dp_gtp_remat = None
    dp_cp_gtp_remat = None
    intra_dp_cp_gtp_remat = None
    if gtp_remat_size > 1:
        # Every rank iterates all groups so each create_group collective is entered by all ranks.
        for dp_ranks in token_rank_generator.get_ranks("gtp_remat-dp"):
            group = create_group(
                dp_ranks,
                timeout=timeout,
                pg_options=get_nccl_options("gtp_remat_dp", nccl_comm_cfgs),
                group_desc="DATA_PARALLEL_GROUP_WITH_GTP_REMAT",
            )
            if rank in dp_ranks:
                dp_gtp_remat = group

        for dp_cp_ranks in token_rank_generator.get_ranks("gtp_remat-dp-cp"):
            group = create_group(
                dp_cp_ranks,
                timeout=timeout,
                pg_options=get_nccl_options("gtp_remat_dp_cp", nccl_comm_cfgs),
                group_desc="DATA_PARALLEL_GROUP_WITH_CP_WITH_GTP_REMAT",
            )
            if rank in dp_cp_ranks:
                dp_cp_gtp_remat = group

        # GTP_remat requires a single distributed-optimizer instance (asserted above), so the
        # per-instance partial full group is just the full group.
        intra_dp_cp_gtp_remat = dp_cp_gtp_remat
    else:
        # GTP_remat inactive: the full data-distribution groups coincide with the defaults.
        dp_gtp_remat = dp
        dp_cp_gtp_remat = dp_cp
        intra_dp_cp_gtp_remat = intra_dp_cp

    # Build the context-parallel groups.
    cp = None
    cp_global_ranks = None
    hcp = None
    for ranks in token_rank_generator.get_ranks("cp"):
        group = create_group(
            ranks,
            timeout=timeout,
            pg_options=get_nccl_options("cp", nccl_comm_cfgs),
            group_desc="CONTEXT_PARALLEL_GROUP",
        )
        if rank in ranks:
            cp = group
            cp_global_ranks = ranks
        if hierarchical_context_parallel_sizes:
            assert np.prod(hierarchical_context_parallel_sizes) == context_parallel_size
            hierarchical_groups, _ = create_hierarchical_groups(
                rank,
                ranks,
                hierarchical_context_parallel_sizes,
                create_gloo_process_groups=False,
                pg_options=get_nccl_options("hcp", nccl_comm_cfgs),
                timeout=timeout,
                group_desc="CONTEXT_PARALLEL_GROUP",
            )
            if rank in ranks:
                hcp = hierarchical_groups

    # Model-parallel groups (TP × GTP_remat × PP). gtp_remat is a RankGenerator axis, so the
    # 'tp-gtp_remat-pp' token spans it directly; with gtp_remat=1 it reduces to plain tp-pp groups.
    mp = None
    mp_global_ranks = None
    for ranks in weight_rank_generator.get_ranks("tp-gtp_remat-pp"):
        group = create_group(
            ranks,
            timeout=timeout,
            pg_options=get_nccl_options("mp", nccl_comm_cfgs),
            group_desc="MODEL_PARALLEL_GROUP",
        )
        if rank in ranks:
            mp = group
            mp_global_ranks = ranks

    # Build the tensor model-parallel groups.
    tp = None
    tp_global_ranks = None
    for ranks in token_rank_generator.get_ranks("tp"):
        group = create_group(
            ranks,
            timeout=timeout,
            pg_options=get_nccl_options("tp", nccl_comm_cfgs),
            group_desc="TENSOR_MODEL_PARALLEL_GROUP",
        )
        if rank in ranks:
            tp = group
            tp_global_ranks = ranks

    # Build the pipeline model-parallel groups and embedding groups
    # (first and last rank in each pipeline model-parallel group).
    pp = None
    pp_global_ranks = None
    embd = None
    embd_global_ranks = None
    pos_embd = None
    pos_embd_global_ranks = None
    if pipeline_model_parallel_comm_backend == "ucc":
        # The UCC backend provides two key benefits:
        # 1) Achieves better bandwidth utilization than NCCL when using InfiniBand links.
        # 2) Does not use GPU SM resources (Zero-SM), mitigating performance interference
        #    with overlapping compute kernels.

        # The UCC backend is recommended in the following cases:
        # 1) When the exposed pipeline-parallel (PP) communications are significant.
        #    - E.g., Pipeline parallelism with very less gradient accumulation steps.
        #    - It may provide better performance due to improved bandwidth utilization.
        # 2) When the critical-path pipeline stage has substantial PP-communication overlap.
        #    - E.g., Uneven pipeline parallelism.
        #    - It may provide better performance due to zero SM resource usage.
        if "CUDA_DEVICE_MAX_CONNECTIONS" in os.environ:
            # UCC backend requires CUDA_DEVICE_MAX_CONNECTIONS variable to be larger than 1,
            # to gurantee the overlapped UCC communications. If this environment variable is set to 1,
            # all the UCC communication will be serialized.
            assert (
                os.environ["CUDA_DEVICE_MAX_CONNECTIONS"] != "1"
            ), "UCC-backend requires CUDA_DEVICE_MAX_CONNECTIONS > 1"

        # Setting up required environment variables for ucc backend
        #
        # "TORCH_UCC_BLOCKING_WAIT=none" allows non-blocking waits of the communiction handle
        # "UCC_EC_CUDA_STREAM_TASK_MODE" controls how CUDA execution engines (EC)
        # schedule tasks on CUDA streams.
        # "UCX_TLS" controls transport layer selection
        # "NSYS_UCP_COMM_PARAMS=1" enables capturing ucx tracing in nsys profiling
        # "UCX_RNDV_THRESH" controls threshold threshold for switching between
        # eager and rendezvous (RNDV) communication protocols.
        # "UCX_NET_DEVICES" select which network interfaces UCX should use.
        # "UCC_CL_BASIC_TLS" controls which Transport Layers are used by
        # the Basic Collective libraray

        os.environ["TORCH_UCC_BLOCKING_WAIT"] = (
            os.environ["TORCH_UCC_BLOCKING_WAIT"]
            if "TORCH_UCC_BLOCKING_WAIT" in os.environ
            else "none"
        )
        os.environ["UCC_EC_CUDA_STREAM_TASK_MODE"] = (
            os.environ["UCC_EC_CUDA_STREAM_TASK_MODE"]
            if "UCC_EC_CUDA_STREAM_TASK_MODE" in os.environ
            else "driver"
        )
        os.environ["UCX_TLS"] = (
            os.environ["UCX_TLS"] if "UCX_TLS" in os.environ else "ib,cuda_copy"
        )  # cuda_ipc (i.e., NVLink-enablement) will be later supported
        os.environ["NSYS_UCP_COMM_PARAMS"] = "1"
        os.environ["UCX_RNDV_THRESH"] = "0"
        os.environ["UCX_NET_DEVICES"] = "all"
        os.environ["UCC_CL_BASIC_TLS"] = "^sharp,nccl"

    for ranks in token_rank_generator.get_ranks("pp"):
        group = create_group(
            ranks,
            timeout=timeout,
            backend=pipeline_model_parallel_comm_backend,
            pg_options=(
                None
                if pipeline_model_parallel_comm_backend == "ucc"
                else get_nccl_options("pp", nccl_comm_cfgs)
            ),
            group_desc="PIPELINE_MODEL_PARALLEL_GROUP",
        )
        assert (
            pipeline_model_parallel_comm_backend == None
            or pipeline_model_parallel_comm_backend == "nccl"
            or pipeline_model_parallel_comm_backend == "ucc"
        ), f'"{pipeline_model_parallel_comm_backend}" backend for PP communication is currently not supported'

        if rank in ranks:
            if pp is None:
                pp = group
                pp_global_ranks = ranks
            elif isinstance(pp_global_ranks[0], list):
                pp.append(group)
                pp_global_ranks.append(ranks)
            else:
                pp = [pp, group]
                pp_global_ranks = [pp_global_ranks, ranks]

        embedding_ranks = get_embedding_ranks(ranks)
        group = create_group(
            embedding_ranks,
            timeout=timeout,
            pg_options=get_nccl_options("embd", nccl_comm_cfgs),
            group_desc="EMBEDDING_GROUP",
        )
        if rank in embedding_ranks:
            embd = group
            embd_global_ranks = embedding_ranks

        position_embedding_ranks = get_position_embedding_ranks(ranks)
        group = create_group(
            position_embedding_ranks,
            timeout=timeout,
            pg_options=get_nccl_options("pos_embd", nccl_comm_cfgs),
            group_desc="POSITION_EMBEDDING_GROUP",
        )
        if rank in position_embedding_ranks:
            pos_embd = group
            pos_embd_global_ranks = position_embedding_ranks

    # Build the tensor + data parallel groups.
    tp_dp = None
    tp_dp_cp = None
    # Spans gtp_remat (like dp): gtp_remat peers are distinct-data ranks, so this group serves both
    # FP8 amax reduction and the MoE router's expert-bias / load-balancing token reduction. The
    # gtp_remat axis is a no-op when its size is 1.
    for ranks in token_rank_generator.get_ranks("tp-gtp_remat-dp-cp"):
        group = create_group(
            ranks,
            timeout=timeout,
            pg_options=get_nccl_options("tp_dp_cp", nccl_comm_cfgs),
            group_desc="TENSOR_AND_DATA_PARALLEL_GROUP_WITH_CP",
        )
        if rank in ranks:
            tp_dp_cp = group
    for ranks in token_rank_generator.get_ranks("tp-gtp_remat-dp"):
        group = create_group(
            ranks,
            timeout=timeout,
            pg_options=get_nccl_options("tp_dp", nccl_comm_cfgs),
            group_desc="TENSOR_AND_DATA_PARALLEL_GROUP",
        )
        if rank in ranks:
            tp_dp = group

    tp_cp = None
    for ranks in token_rank_generator.get_ranks("tp-cp"):
        group = create_group(
            ranks,
            timeout=timeout,
            pg_options=get_nccl_options("tp_cp", nccl_comm_cfgs),
            group_desc="TENSOR_AND_CONTEXT_PARALLEL_GROUP",
        )
        if rank in ranks:
            tp_cp = group

    ### Expert-related parallel groups initialization
    # Build the expert generalized tensor parallel group
    # Expert GTP_remat overlaps with the expert DP domain (experts don't use CP).
    expt_gtp_remat = None
    expt_gtp_remat_global_ranks = None
    # EGTP shard groups are get_ranks('gtp_remat') on the expert generator (singletons when
    # expert_gtp_remat_size == 1). See RankGenerator.get_gtp_ranks.
    for egtp_ranks in expert_decoder_rank_generator.get_gtp_ranks(expert_gtp_remat_size):
        group = create_group(
            egtp_ranks,
            timeout=timeout,
            pg_options=get_nccl_options("expt_gtp_remat", nccl_comm_cfgs),
            group_desc="EXPERT_GTP_WEIGHT_REMAT_GROUP",
        )
        if rank in egtp_ranks:
            expt_gtp_remat = group
            expt_gtp_remat_global_ranks = egtp_ranks

    # Build the expert model parallel group
    ep = None
    ep_global_ranks = None
    for ranks in expert_decoder_rank_generator.get_ranks('ep'):
        group = create_group(
            ranks,
            timeout=timeout,
            pg_options=get_nccl_options("ep", nccl_comm_cfgs),
            group_desc="EXPERT_MODEL_PARALLEL_GROUP",
        )
        if rank in ranks:
            ep = group
            ep_global_ranks = ranks

    # Build the expert tensor parallel group
    expt_tp = None
    for ranks in expert_decoder_rank_generator.get_ranks('tp'):
        group = create_group(
            ranks,
            timeout=timeout,
            pg_options=get_nccl_options("ep_tp", nccl_comm_cfgs),
            group_desc="EXPERT_TENSOR_PARALLEL_GROUP",
        )
        if rank in ranks:
            expt_tp = group

    # Build the tensor + expert parallel groups
    tp_ep = None
    for ranks in expert_decoder_rank_generator.get_ranks('tp-ep'):
        group = create_group(
            ranks,
            timeout=timeout,
            pg_options=get_nccl_options("tp_ep_mp", nccl_comm_cfgs),
            group_desc="EXPERT_TENSOR_AND_MODEL_PARALLEL_GROUP",
        )
        if rank in ranks:
            tp_ep = group

    # Build the expert+tensor+pipeline parallel groups
    tp_ep_pp = None
    for ranks in expert_decoder_rank_generator.get_ranks('tp-ep-pp'):
        group = create_group(
            ranks,
            timeout=timeout,
            pg_options=get_nccl_options("tp_ep_pp", nccl_comm_cfgs),
            group_desc="EXPERT_TENSOR_MODEL_PIPELINE_PARALLEL_GROUP",
        )
        if rank in ranks:
            tp_ep_pp = group

    # Expert+tensor+pipeline group merged across EGTP peers — expert analog of the dense
    # _MODEL_PARALLEL_GROUP merge (above). The 'tp-ep-gtp_remat-pp' token spans the egtp axis; with
    # expert_gtp_remat_size=1 it reduces to the plain tp-ep-pp groups. Merging gives EGTP peers
    # distinct ranks; see docs/api-guide/core/generalized_tensor_parallel.md §3.3
    # (Optimizer state) for the DCP-collision rationale.
    tp_ep_pp_with_egtp_remat = None
    for ranks in expert_decoder_rank_generator.get_ranks('tp-ep-gtp_remat-pp'):
        group = create_group(
            ranks,
            timeout=timeout,
            pg_options=get_nccl_options("tp_ep_gtp_remat_pp", nccl_comm_cfgs),
            group_desc="EXPERT_TENSOR_MODEL_PIPELINE_PARALLEL_GROUP_WITH_EGTP",
        )
        if rank in ranks:
            tp_ep_pp_with_egtp_remat = group

    # Build the expert data parallel group
    expt_dp = None
    expt_dp_gloo = None
    intra_expt_dp = None
    intra_expt_dp_gloo = None
    inter_expt_dist_opt = None

    assert (
        expert_data_parallel_size % expert_num_distributed_optimizer_instances == 0
    ), "Expert data parallel size should be divisible by partial DistOpt shard factor"
    intra_partial_expert_data_parallel_size = (
        expert_data_parallel_size // expert_num_distributed_optimizer_instances
    )

    # Gloo only on the non-EGTP path (EGTP + Gloo out of scope; the EGTP optimizer uses DCP).
    if expert_gtp_remat_size > 1:
        create_gloo_process_groups = False
    for ranks in expert_decoder_rank_generator.get_ranks("dp"):
        group = create_group(
            ranks,
            timeout=timeout,
            pg_options=get_nccl_options("ep_dp", nccl_comm_cfgs),
            group_desc="EXPERT_DATA_PARALLEL_GROUP",
        )
        if create_gloo_process_groups:
            group_gloo = create_group(
                ranks, timeout=timeout, backend="gloo", group_desc="EXPERT_DATA_PARALLEL_GROUP_GLOO"
            )
        else:
            group_gloo = None
        if rank in ranks:
            expt_dp = group
            expt_dp_gloo = group_gloo

        if expert_num_distributed_optimizer_instances > 1:
            # Create groups for Partial DistOpt, one for intra-partial DP domain
            # Another for inter-partial DP domain

            # Set NCCL_COLLNET_ENABLE to 1 to enable SHARP for the dp_replica group.
            if sharp_enabled_group == "dp_replica":
                os.environ["NCCL_COLLNET_ENABLE"] = "1"
            hierarchical_groups, hierarchical_groups_gloo = create_hierarchical_groups(
                rank,
                ranks,
                [
                    intra_partial_expert_data_parallel_size,
                    expert_num_distributed_optimizer_instances,
                ],
                create_gloo_process_groups=create_gloo_process_groups,
                pg_options=[
                    get_nccl_options("intra_ep_dp", nccl_comm_cfgs),
                    get_nccl_options("inter_ep_dp", nccl_comm_cfgs),
                ],
                timeout=timeout,
                group_desc="EXPERT_DATA_PARALLEL_GROUP",
            )
            if rank in ranks:
                intra_expt_dp = hierarchical_groups[0]
                intra_expt_dp_gloo = hierarchical_groups_gloo[0]
                inter_expt_dist_opt = hierarchical_groups[1]

            if sharp_enabled_group == "dp_replica":
                # PyTorch is performing lazy initialization of the communicator group.
                # Therefore, we need to perform a nccl call to ensure that the communicator group is created.
                if inter_expt_dist_opt is not None:
                    torch.distributed.barrier(
                        group=inter_expt_dist_opt, device_ids=[torch.cuda.current_device()]
                    )
                    torch.cuda.synchronize()
                # Set NCCL_COLLNET_ENABLE to 0 to restrict SHARP application to the dp_replica group.
                if "NCCL_COLLNET_ENABLE" in os.environ:
                    del os.environ["NCCL_COLLNET_ENABLE"]
        else:
            intra_expt_dp = expt_dp
            intra_expt_dp_gloo = expt_dp_gloo
    # Full expert data-distribution group: spans gtp_remat explicitly. Used only
    # where distinct-data distribution matters; no Gloo. Aliases the default when EGTP is inactive.
    expt_dp_gtp_remat = None
    intra_expt_dp_gtp_remat = None
    if expert_gtp_remat_size > 1:
        for dp_ranks in expert_decoder_rank_generator.get_ranks("gtp_remat-dp"):
            group = create_group(
                dp_ranks,
                timeout=timeout,
                pg_options=get_nccl_options("ep_gtp_remat_dp", nccl_comm_cfgs),
                group_desc="EXPERT_DATA_PARALLEL_GROUP_WITH_GTP_REMAT",
            )
            if rank in dp_ranks:
                expt_dp_gtp_remat = group
        intra_expt_dp_gtp_remat = expt_dp_gtp_remat
    else:
        expt_dp_gtp_remat = expt_dp
        intra_expt_dp_gtp_remat = intra_expt_dp

    ### End of expert related parallel groups initialization

    # Dense inter-instance group: the expert one when the counts match, else built from dense ranks.
    inter_dist_opt = None
    if num_distributed_optimizer_instances == expert_num_distributed_optimizer_instances:
        inter_dist_opt = inter_expt_dist_opt
    elif num_distributed_optimizer_instances > 1:
        for ranks_with_cp in weight_replica_rank_sets:
            for offset in range(intra_partial_data_parallel_size):
                inter_ranks = ranks_with_cp[offset::intra_partial_data_parallel_size]
                group = create_group(
                    inter_ranks,
                    timeout=timeout,
                    pg_options=get_nccl_options("inter_ep_dp", nccl_comm_cfgs),
                    group_desc="INTER_PARTIAL_DATA_PARALLEL_GROUP_WITH_CP",
                )
                if rank in inter_ranks:
                    inter_dist_opt = group

    # build the intra distributed optimizer instance group
    intra_dist_opt = None

    if gtp_remat_size > 1 or expert_gtp_remat_size > 1:
        # GTP_remat requires num_distributed_optimizer_instances == 1 (asserted above); dist-opt
        # grad-stats group (used only for grad-norm + num_zeros reductions) must span the ENTIRE
        # world. The per-instance accumulation below would NOT: gtp/egtp are factored out of
        # expert_data_parallel_size (via expert_gtp_remat_size), so expert-generator groups omit
        # gtp/egtp axes — under-counting the grad-norm for gtp/egtp-sharded params. Build one
        # full-world group from all tp-ep-pp groups instead (get_ranks already applies rank_offset).
        all_ranks = sorted(
            r for ranks in expert_decoder_rank_generator.get_ranks('tp-ep-pp') for r in ranks
        )
        intra_dist_opt_instance_group = create_group(
            all_ranks,
            timeout=timeout,
            pg_options=get_nccl_options("intra_dist_opt_instance", nccl_comm_cfgs),
            group_desc="INTRA_DISTRIBUTED_OPTIMIZER_INSTANCE_GROUP",
        )
        if rank in all_ranks:
            intra_dist_opt = intra_dist_opt_instance_group
    else:
        model_parallel_group_id = 0
        intra_dist_opt_ranks = []
        for ranks in expert_decoder_rank_generator.get_ranks('tp-ep-pp'):
            model_parallel_group_id += 1
            intra_dist_opt_ranks.extend(ranks)
            if model_parallel_group_id % intra_partial_expert_data_parallel_size == 0:
                intra_dist_opt_instance_group = create_group(
                    intra_dist_opt_ranks,
                    timeout=timeout,
                    pg_options=get_nccl_options("intra_dist_opt_instance", nccl_comm_cfgs),
                    group_desc="INTRA_DISTRIBUTED_OPTIMIZER_INSTANCE_GROUP",
                )
                if rank in intra_dist_opt_ranks:
                    intra_dist_opt = intra_dist_opt_instance_group
                intra_dist_opt_ranks = []

    # Imported here because process_groups_config imports this module.
    from megatron.core.process_groups_config import ProcessGroupCollection

    pg_collection = ProcessGroupCollection(
        tp=tp,
        pp=pp,
        mp=mp,
        embd=embd,
        pos_embd=pos_embd,
        cp=cp,
        dynamic_cp=dynamic_dp_cp,
        # With TP1 the runtime CP groups are already the TP x runtime-CP groups.
        dynamic_tp_cp=(dynamic_tp_dp_cp if tensor_model_parallel_size > 1 else dict(dynamic_dp_cp)),
        tp_cp=tp_cp,
        hcp=hcp,
        ep=ep,
        expt_tp=expt_tp,
        tp_ep=tp_ep,
        tp_ep_pp=tp_ep_pp,
        tp_ep_pp_with_egtp_remat=tp_ep_pp_with_egtp_remat,
        tp_dp_cp=tp_dp_cp,
        dp=dp,
        dp_gtp_remat=dp_gtp_remat,
        dp_cp=dp_cp,
        dp_cp_gtp_remat=dp_cp_gtp_remat,
        dp_cp_ag=None,
        gtp_remat=gtp_remat,
        expt_gtp_remat=expt_gtp_remat,
        expt_dp=expt_dp,
        expt_dp_gtp_remat=expt_dp_gtp_remat,
        expt_dp_ag=None,
        intra_dp_cp=intra_dp_cp,
        intra_expt_dp=intra_expt_dp,
        intra_dp_cp_gloo=intra_dp_cp_gloo,
        intra_expt_dp_gloo=intra_expt_dp_gloo,
        inter_dist_opt=inter_dist_opt,
        inter_expt_dist_opt=inter_expt_dist_opt,
        intra_dist_opt=intra_dist_opt,
    )
    extras = StandardGridExtras(
        tp_dp=tp_dp,
        intra_dp_cp_gtp_remat=intra_dp_cp_gtp_remat,
        intra_expt_dp_gtp_remat=intra_expt_dp_gtp_remat,
        dp_gloo=dp_gloo,
        dp_cp_gloo=dp_cp_gloo,
        intra_dp_cp_gloo=intra_dp_cp_gloo,
        expt_dp_gloo=expt_dp_gloo,
        intra_expt_dp_gloo=intra_expt_dp_gloo,
        weight_replica_rank_sets=weight_replica_rank_sets,
        tp_global_ranks=tp_global_ranks,
        pp_global_ranks=pp_global_ranks,
        mp_global_ranks=mp_global_ranks,
        dp_global_ranks=dp_global_ranks,
        dp_cp_global_ranks=dp_cp_global_ranks,
        cp_global_ranks=cp_global_ranks,
        embd_global_ranks=embd_global_ranks,
        pos_embd_global_ranks=pos_embd_global_ranks,
        ep_global_ranks=ep_global_ranks,
        gtp_remat_global_ranks=gtp_remat_global_ranks,
        expt_gtp_remat_global_ranks=expt_gtp_remat_global_ranks,
    )
    return pg_collection, extras


def initialize_model_parallel(
    tensor_model_parallel_size: int = 1,
    pipeline_model_parallel_size: int = 1,
    virtual_pipeline_model_parallel_size: Optional[int] = None,
    pipeline_model_parallel_comm_backend: Optional[str] = None,
    use_sharp: bool = False,
    context_parallel_size: int = 1,
    hierarchical_context_parallel_sizes: Optional[List[int]] = None,
    expert_model_parallel_size: int = 1,
    gtp_remat_size: int = 1,
    expert_gtp_remat_size: int = 1,
    num_distributed_optimizer_instances: int = 1,
    expert_tensor_parallel_size: Optional[int] = None,
    nccl_communicator_config_path: Optional[str] = None,
    distributed_timeout_minutes: int = 30,
    order: str = "tp-cp-ep-dp-pp",
    get_embedding_ranks: Optional[Callable[[List[int], Optional[int]], List[int]]] = None,
    get_position_embedding_ranks: Optional[Callable[[List[int], Optional[int]], List[int]]] = None,
    create_gloo_process_groups: bool = True,
    high_priority_stream_groups: Optional[List[str]] = None,
    sharp_enabled_group: Optional[str] = None,
    rank_offset: int = 0,
    local_world_size: Optional[int] = None,
    dynamic_context_parallel: bool = False,
    min_dynamic_context_parallel_size: int = 1,
    gtp_remat_num_sequence_shards: int = 1,
    expert_num_distributed_optimizer_instances: Optional[int] = None,
    create_separate_param_all_gather_groups: bool = False,
) -> "ProcessGroupCollection":
    """Initialize model data parallel groups.

    Creates the groups with build_process_group_collection() and registers them with
    register_process_groups(), so that the parallel_state accessors such as
    get_tensor_model_parallel_group() return them.

    Args:
        virtual_pipeline_model_parallel_size (int, optional):
            The number of stages that each pipeline group will have,
            interleaving as necessary. If None, no interleaving is
            performed. For example, if tensor_model_parallel_size is 1,
            pipeline_model_parallel_size is 4,
            virtual_pipeline_model_parallel_size is 2, and there are
            16 transformer layers in the model, the model will be
            split into 8 stages with two layers each and each GPU
            would get 2 stages as such (layer number starting with 1):

            GPU 0: [1, 2] [9, 10]
            GPU 1: [3, 4] [11, 12]
            GPU 2: [5, 6] [13, 14]
            GPU 3: [7, 8] [15, 16]

        create_separate_param_all_gather_groups (bool, default = False):
            Create separate dense and, when EP > 1, expert all-gather communicators
            over the inner shard ranks. Include them in the returned collection.
            This creates communicators; parameter-gather overlap is configured separately.

        The other arguments are documented in build_process_group_collection().

    Returns:
        ProcessGroupCollection: the registered groups of this rank, plus optional all-gather
        groups. It is the collection that get_registered_process_groups() returns, and
        ProcessGroupCollection.use_mpu_process_groups() returns its groups. The AG fields are None
        when create_separate_param_all_gather_groups is False; expt_dp_ag is also None when EP is
        1. Retain this collection and pass it to model components. No AG handles are stored in
        MPU globals.
    """
    if virtual_pipeline_model_parallel_size is not None:
        if not pipeline_model_parallel_size > 1:
            raise RuntimeError(
                "pipeline-model-parallel size should be greater than 1 with interleaved schedule"
            )

    # Fail before creating any group: registering would only fail after the whole grid is built.
    _assert_process_groups_not_initialized()

    pg_collection, extras = build_process_group_collection(
        tensor_model_parallel_size=tensor_model_parallel_size,
        pipeline_model_parallel_size=pipeline_model_parallel_size,
        pipeline_model_parallel_comm_backend=pipeline_model_parallel_comm_backend,
        use_sharp=use_sharp,
        context_parallel_size=context_parallel_size,
        hierarchical_context_parallel_sizes=hierarchical_context_parallel_sizes,
        expert_model_parallel_size=expert_model_parallel_size,
        gtp_remat_size=gtp_remat_size,
        expert_gtp_remat_size=expert_gtp_remat_size,
        num_distributed_optimizer_instances=num_distributed_optimizer_instances,
        expert_tensor_parallel_size=expert_tensor_parallel_size,
        nccl_communicator_config_path=nccl_communicator_config_path,
        distributed_timeout_minutes=distributed_timeout_minutes,
        order=order,
        get_embedding_ranks=get_embedding_ranks,
        get_position_embedding_ranks=get_position_embedding_ranks,
        create_gloo_process_groups=create_gloo_process_groups,
        high_priority_stream_groups=high_priority_stream_groups,
        sharp_enabled_group=sharp_enabled_group,
        rank_offset=rank_offset,
        local_world_size=local_world_size,
        dynamic_context_parallel=dynamic_context_parallel,
        min_dynamic_context_parallel_size=min_dynamic_context_parallel_size,
        gtp_remat_num_sequence_shards=gtp_remat_num_sequence_shards,
        expert_num_distributed_optimizer_instances=expert_num_distributed_optimizer_instances,
    )
    register_process_groups(pg_collection, extras=extras)

    # Set after registering, so that a call that fails leaves the virtual pipeline state as it was.
    if virtual_pipeline_model_parallel_size is not None:
        global _VIRTUAL_PIPELINE_MODEL_PARALLEL_RANK
        global _VIRTUAL_PIPELINE_MODEL_PARALLEL_WORLD_SIZE
        _VIRTUAL_PIPELINE_MODEL_PARALLEL_RANK = 0
        _VIRTUAL_PIPELINE_MODEL_PARALLEL_WORLD_SIZE = virtual_pipeline_model_parallel_size

    if create_separate_param_all_gather_groups:
        pg_collection.dp_cp_ag, pg_collection.expt_dp_ag = (
            _create_all_gather_groups_from_parallel_state(
                for_expert_parallelism=expert_model_parallel_size > 1,
                timeout=timedelta(minutes=distributed_timeout_minutes),
                nccl_comm_cfgs=_load_nccl_comm_cfgs(
                    nccl_communicator_config_path, high_priority_stream_groups
                ),
            )
        )
    return pg_collection


def create_all_gather_groups(
    for_expert_parallelism=False, timeout=None, nccl_comm_cfgs=None, pg_collection=None
):
    """
    Helper function to create all-gather process groups for AG/RS overlap.

    Creates separate communicators with the same ordered ranks as the inner data
    parallel shard groups, including CP for dense parameters. With one optimizer
    instance these are the full data parallel groups. This enables overlapping
    all-gather operations with reduce-scatter operations. Megatron-FSDP v1 rejects
    separate AG groups with HSDP and HFSDP.
    Prefer initialize_model_parallel(create_separate_param_all_gather_groups=True) for standard bootstrap
    and retain its returned collection. This helper always creates new, caller-owned groups;
    do not call it again to retrieve groups already created by the initializer.

    Group creation is collective: every rank of the default process group calls this function,
    with its own pg_collection. A rank whose collection has no data-parallel group, such as a
    rank outside the window of a grid built with a rank offset, gets None for that group.

    Args:
        for_expert_parallelism (bool): If True, also creates AG group for expert parameters.
        timeout (timedelta): Timeout for distributed collectives.
        nccl_comm_cfgs (dict): NCCL communicator configurations.
        pg_collection (ProcessGroupCollection): The process groups that the all-gather groups
            mirror: each all-gather group has the ranks of an ``intra_dp_cp`` group (``dp_cp``
            when unset), or, for expert parameters with expert parallelism (``ep`` larger than
            one rank), of an ``intra_expt_dp`` group (``expt_dp`` when unset), so any rank
            order is supported. Those groups of all ranks' collections must partition the
            ranks that have one, as a parallel grid's do. Omitting it is
            deprecated: the groups then come from the global parallel state, with a
            ProcessGroupFallbackWarning. That form needs the grid's
            ``StandardGridExtras.weight_replica_rank_sets``, which a grid registered without
            ``extras`` does not have, and its expert groups support only the default
            tp-cp-ep-dp-pp rank order, without a rank offset and without expert GTP weight
            rematerialization.

    Returns:
        tuple: (dp_cp_ag_group, expt_dp_ag_group) where expt_dp_ag_group is None
               if for_expert_parallelism=False.

    Example:
        pg_collection = initialize_model_parallel(...)
        # initialize_model_parallel() returns the registered collection itself, so add the
        # groups to a copy:
        pg_collection = copy.copy(pg_collection)
        pg_collection.dp_cp_ag, pg_collection.expt_dp_ag = (
            parallel_state.create_all_gather_groups(
                for_expert_parallelism=True, pg_collection=pg_collection
            )
        )
    """
    if pg_collection is not None:
        return _create_all_gather_groups_from_collection(
            pg_collection, for_expert_parallelism, timeout, nccl_comm_cfgs
        )
    # Imported here because process_groups_config imports this module.
    from megatron.core.process_groups_config import warn_global_process_group_fallback

    warn_global_process_group_fallback(
        "create_all_gather_groups", deprecated_in="0.21", removed_in="0.23"
    )
    return _create_all_gather_groups_from_parallel_state(
        for_expert_parallelism, timeout, nccl_comm_cfgs
    )


def _create_all_gather_groups_from_parallel_state(for_expert_parallelism, timeout, nccl_comm_cfgs):
    """Create the all-gather groups of create_all_gather_groups() from the global parallel state.

    initialize_model_parallel() calls it directly, so that it does not warn for the grid that it
    has just built.
    """
    if not is_initialized():
        raise RuntimeError(
            "create_all_gather_groups() requires parallel state to be initialized. "
            "Call initialize_model_parallel() first."
        )

    rank = torch.distributed.get_rank()
    pp_size = get_pipeline_model_parallel_world_size()
    ep_size = get_expert_model_parallel_world_size()
    # Reuse the resolved weight layout, including rank offsets and CP overlap.
    # Reconstructing it from CP and GTP sizes would count shared ranks twice.
    dp_cp_ag_group = None
    assert _WEIGHT_REPLICA_RANK_SETS is not None
    inner_dp_size = get_data_parallel_group(
        with_context_parallel=True, with_gtp_remat=False, partial_data_parallel=True
    ).size()
    for replica_ranks in _WEIGHT_REPLICA_RANK_SETS:
        # Match initialize_model_parallel's contiguous inner-DP partition. Enumerate
        # every group on every rank to preserve collective group-creation order.
        for start in range(0, len(replica_ranks), inner_dp_size):
            shard_ranks = replica_ranks[start : start + inner_dp_size]
            group_with_cp_ag = create_group(
                shard_ranks,
                timeout=timeout,
                pg_options=get_nccl_options('dp_cp', nccl_comm_cfgs or {}),
                group_desc='DATA_PARALLEL_GROUP_WITH_CP_AG',
            )
            if rank in shard_ranks:
                dp_cp_ag_group = group_with_cp_ag

    # Create expert DP all-gather group if requested
    expt_dp_ag_group = None
    if for_expert_parallelism and ep_size > 1:
        expert_tp_size = get_expert_tensor_parallel_world_size()
        expert_dp_size = get_expert_data_parallel_world_size()
        egtp_remat_size = get_expert_gtp_weight_remat_world_size() or 1

        expert_rank_gen = RankGenerator(
            tp=expert_tp_size,
            ep=ep_size,
            dp=expert_dp_size,
            pp=pp_size,
            cp=1,
            gtp_remat=egtp_remat_size,
            order=_inject_gtp_remat_axis('tp-cp-ep-dp-pp', after='ep'),
            rank_offset=0,
        )

        inner_expert_dp_size = get_expert_data_parallel_group(
            with_gtp_remat=False, partial_expert_data_parallel=True
        ).size()
        for expert_dp_ranks in expert_rank_gen.get_ranks('dp'):
            for start in range(0, len(expert_dp_ranks), inner_expert_dp_size):
                shard_ranks = expert_dp_ranks[start : start + inner_expert_dp_size]
                expert_dp_ag = create_group(
                    shard_ranks,
                    timeout=timeout,
                    pg_options=get_nccl_options("ep_dp", nccl_comm_cfgs or {}),
                    group_desc='EXPERT_DATA_PARALLEL_GROUP_AG',
                )
                if rank in shard_ranks:
                    expt_dp_ag_group = expert_dp_ag

    return dp_cp_ag_group, expt_dp_ag_group


def _create_all_gather_groups_from_collection(
    pg_collection, for_expert_parallelism, timeout, nccl_comm_cfgs
):
    """Create the all-gather groups of create_all_gather_groups() from pg_collection's groups.

    It mirrors the inner shard groups, as the global form does: ``intra_dp_cp`` for dense
    parameters and ``intra_expt_dp`` for experts, or ``dp_cp`` and ``expt_dp`` when those
    are unset. These groups of the ranks' collections must each partition the ranks that
    have one, as the groups of a parallel grid do.
    """

    def global_ranks(group):
        return None if group is None else torch.distributed.get_process_group_ranks(group)

    with_experts = (
        for_expert_parallelism and pg_collection.ep is not None and pg_collection.ep.size() > 1
    )
    # With more than one distributed-optimizer instance (HSDP), the shard groups are the
    # partial groups.
    dense = pg_collection.intra_dp_cp
    if dense is None:
        dense = pg_collection.dp_cp
    expert = pg_collection.intra_expt_dp
    if expert is None:
        expert = pg_collection.expt_dp
    own_ranks = (global_ranks(dense), global_ranks(expert) if with_experts else None)
    own_leaders = tuple(None if ranks is None else min(ranks) for ranks in own_ranks)
    # Each rank knows only its own groups, but every rank creates every group, in the same
    # order. The groups partition the ranks, so a group is the ranks that share its lowest
    # rank: gather that rank of each rank's groups, a constant amount of data per rank.
    all_leaders = [None] * torch.distributed.get_world_size()
    torch.distributed.all_gather_object(all_leaders, own_leaders)

    all_gather_groups = []
    for index, pg_name, group_desc in (
        (0, "dp_cp", "DATA_PARALLEL_GROUP_WITH_CP_AG"),
        (1, "ep_dp", "EXPERT_DATA_PARALLEL_GROUP_AG"),
    ):
        members = {}
        for rank, leaders in enumerate(all_leaders):
            if leaders[index] is not None:
                members.setdefault(leaders[index], []).append(rank)
        all_gather_group = None
        for leader in sorted(members):
            # A rank's own group takes the ranks of the group it mirrors. They equal
            # members[leader], except with the fake backend, whose all-gather returns the
            # rank's own entry from every rank.
            own = leader == own_leaders[index]
            group = create_group(
                own_ranks[index] if own else members[leader],
                timeout=timeout,
                pg_options=get_nccl_options(pg_name, nccl_comm_cfgs or {}),
                group_desc=group_desc,
            )
            if own:
                all_gather_group = group
        all_gather_groups.append(all_gather_group)
    return tuple(all_gather_groups)


def is_initialized():
    """Useful for code segments that may be accessed with or without mpu initialization"""
    return _DATA_PARALLEL_GROUP is not None


def model_parallel_is_initialized():
    """Check if model- and data-parallel groups are initialized."""
    if (
        _TENSOR_MODEL_PARALLEL_GROUP is None
        or _PIPELINE_MODEL_PARALLEL_GROUP is None
        or _DATA_PARALLEL_GROUP is None
    ):
        return False
    return True


@_deprecated_accessor("pg_collection.mp")
def get_model_parallel_group(check_initialized=True):
    """Get the model-parallel group the caller rank belongs to.

    Deprecated: reads the global parallel state. Use the caller-provided pg_collection.mp group.
    See docs/developer/parallel-state-deprecation.md for migration details and optional-group
    handling.
    """
    if check_initialized:
        assert _MODEL_PARALLEL_GROUP is not None, "model parallel group is not initialized"
    return _MODEL_PARALLEL_GROUP


@_deprecated_accessor("pg_collection.tp")
def get_tensor_model_parallel_group(check_initialized=True):
    """Get the tensor-model-parallel group the caller rank belongs to.

    Deprecated: reads the global parallel state. Use the caller-provided pg_collection.tp group.
    See docs/developer/parallel-state-deprecation.md for migration details and optional-group
    handling.
    """
    if check_initialized:
        assert (
            _TENSOR_MODEL_PARALLEL_GROUP is not None
        ), "tensor model parallel group is not initialized"
    return _TENSOR_MODEL_PARALLEL_GROUP


@_deprecated_accessor("pg_collection.gtp_remat")
def get_gtp_weight_remat_group(check_initialized=True):
    """Get the parameter-sharding group the caller rank belongs to.

    Deprecated: reads the global parallel state. Use the caller-provided pg_collection.gtp_remat
    group. See docs/developer/parallel-state-deprecation.md for migration details and
    optional-group handling.
    """
    if check_initialized:
        assert (
            _GTP_WEIGHT_REMAT_GROUP is not None
        ), "generalized tensor parallel group is not initialized"
    return _GTP_WEIGHT_REMAT_GROUP


@_deprecated_accessor("pg_collection.gtp_remat.size()")
def get_gtp_weight_remat_world_size():
    """Return world size for the parameter-sharding group.

    Deprecated: reads the global parallel state. Use pg_collection.gtp_remat.size() on the
    caller-provided group. See docs/developer/parallel-state-deprecation.md for migration
    details and optional-group handling.
    """
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        group = get_gtp_weight_remat_group(check_initialized=False)
        return group.size() if group is not None else 0
    else:
        return 0


@_deprecated_accessor("pg_collection.gtp_remat.rank()")
def get_gtp_weight_remat_rank():
    """Return caller's rank in the parameter-sharding group.

    Deprecated: reads the global parallel state. Use pg_collection.gtp_remat.rank() on the
    caller-provided group. See docs/developer/parallel-state-deprecation.md for migration
    details and optional-group handling.
    """
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        group = get_gtp_weight_remat_group(check_initialized=False)
        return group.rank() if group is not None else 0
    else:
        return 0


@_deprecated_accessor("torch.distributed.get_process_group_ranks(pg_collection.gtp_remat)")
def get_gtp_weight_remat_global_ranks(check_initialized=True):
    """Get all global ranks of the parameter-sharding group that the caller rank belongs to.

    Deprecated: reads the global parallel state. Use
    torch.distributed.get_process_group_ranks(pg_collection.gtp_remat) on the caller-provided
    group. See docs/developer/parallel-state-deprecation.md for migration details and
    optional-group handling.
    """
    if check_initialized:
        assert (
            _GTP_WEIGHT_REMAT_GLOBAL_RANKS is not None
        ), "generalized tensor parallel group is not initialized"
    return _GTP_WEIGHT_REMAT_GLOBAL_RANKS


@_deprecated_accessor("pg_collection.pp")
def get_pipeline_model_parallel_group(check_initialized=True):
    """Get the pipeline-model-parallel group the caller rank belongs to.

    Deprecated: reads the global parallel state. Use the caller-provided pg_collection.pp group.
    See docs/developer/parallel-state-deprecation.md for migration details and optional-group
    handling.
    """
    if check_initialized:
        assert (
            _PIPELINE_MODEL_PARALLEL_GROUP is not None
        ), "pipeline_model parallel group is not initialized"
    return _PIPELINE_MODEL_PARALLEL_GROUP


@_deprecated_accessor(
    "the data-parallel field of pg_collection that matches the arguments: dp_gtp_remat, dp "
    "(with_gtp_remat=False), dp_cp_gtp_remat or dp_cp (with_context_parallel=True), or "
    "intra_dp_cp (partial_data_parallel=True with with_gtp_remat=False)"
)
def get_data_parallel_group(
    with_context_parallel=False, with_gtp_remat=True, partial_data_parallel=False
):
    """Get the data-parallel group the caller rank belongs to.

    Deprecated: reads the global parallel state. Use the caller-provided data group matching the
    context, GTP-remat, and partial-group flags. See
    docs/developer/parallel-state-deprecation.md for migration details and optional-group
    handling.

    GTP_remat is an independent axis layered on DP.
    DEFAULT (``with_gtp_remat=True``): full data-distribution group (replicate_DP x
    gtp_remat) — gtp_remat peers hold distinct micro-batches, so use it for batch split,
    num-microbatches, grad scaling, and reductions over all distinct-data ranks.
    ``with_gtp_remat=False``: replicate group — grad all-reduce, optimizer-state
    sharding, checkpoint replicas.

    Args:
        with_context_parallel: If True, include context-parallel ranks.
        with_gtp_remat: True (default) = full data-distribution group; False = replicate.
        partial_data_parallel: If True, return partial DP group (requires with_context_parallel).
    """
    assert (
        with_context_parallel or not partial_data_parallel
    ), "Partial DP for Optimizer needs to include CP"
    # (with_cp, partial_data_parallel) -> (group, description). Globals are read at call time
    # (assigned during initialize_model_parallel). partial requires CP, so the (False, True) row
    # is unreachable and omitted.
    if with_gtp_remat:
        group_table = {
            (False, False): (
                _DATA_PARALLEL_GROUP_WITH_GTP_REMAT,
                "data parallel group (with GTP_remat)",
            ),
            (True, False): (
                _DATA_PARALLEL_GROUP_WITH_CP_WITH_GTP_REMAT,
                "data parallel group with CP (with GTP_remat)",
            ),
            (True, True): (
                _INTRA_PARTIAL_DATA_PARALLEL_GROUP_WITH_CP_WITH_GTP_REMAT,
                "intra partial data parallel group with CP (with GTP_remat)",
            ),
        }
    else:
        group_table = {
            (False, False): (_DATA_PARALLEL_GROUP, "data parallel group"),
            (True, False): (_DATA_PARALLEL_GROUP_WITH_CP, "data parallel group with CP"),
            (True, True): (
                _INTRA_PARTIAL_DATA_PARALLEL_GROUP_WITH_CP,
                "intra partial data parallel group with CP",
            ),
        }
    group, description = group_table[(with_context_parallel, partial_data_parallel)]
    assert group is not None, f"{description} is not initialized"
    return group


@_deprecated_accessor(
    "a Gloo group that the caller passes, such as pg_collection.intra_dp_cp_gloo for the "
    "partial data-parallel group"
)
def get_data_parallel_group_gloo(
    with_context_parallel=False, partial_data_parallel=False, check_initialized=True
):
    """Get the Gloo data-parallel group the caller rank belongs to.

    Deprecated: reads the global parallel state. Pass an explicit Gloo data-parallel group from
    the caller, such as pg_collection.intra_dp_cp_gloo for the partial data-parallel group; the
    other Gloo groups have no ProcessGroupCollection field. See
    docs/developer/parallel-state-deprecation.md for migration details and optional-group
    handling.

    Args:
        check_initialized: When False, return None instead of asserting if the gloo group was
            never created (``initialize_model_parallel(create_gloo_process_groups=False)``).
            Needed so a ProcessGroupCollection can be materialised in gloo-less jobs.
    """
    if with_context_parallel:
        if partial_data_parallel:
            if check_initialized:
                assert (
                    _INTRA_PARTIAL_DATA_PARALLEL_GROUP_WITH_CP_GLOO is not None
                ), "Intra partial data parallel group is not initialized"
            return _INTRA_PARTIAL_DATA_PARALLEL_GROUP_WITH_CP_GLOO
        if check_initialized:
            assert (
                _DATA_PARALLEL_GROUP_WITH_CP_GLOO is not None
            ), "data parallel group-gloo with context parallel combined is not initialized"
        return _DATA_PARALLEL_GROUP_WITH_CP_GLOO
    else:
        assert not partial_data_parallel, "Partial DP for Optimizer needs to include CP"
        if check_initialized:
            assert (
                _DATA_PARALLEL_GROUP_GLOO is not None
            ), "data parallel group-gloo is not initialized"
        return _DATA_PARALLEL_GROUP_GLOO


@_deprecated_accessor("pg_collection.cp")
def get_context_parallel_group(check_initialized=True):
    """Get the context-parallel group the caller rank belongs to.

    Deprecated: reads the global parallel state. Use the caller-provided pg_collection.cp group.
    See docs/developer/parallel-state-deprecation.md for migration details and optional-group
    handling.
    """
    if check_initialized:
        assert _CONTEXT_PARALLEL_GROUP is not None, "context parallel group is not initialized"
    return _CONTEXT_PARALLEL_GROUP


@_deprecated_accessor("torch.distributed.get_process_group_ranks(pg_collection.cp)")
def get_context_parallel_global_ranks(check_initialized=True):
    """Get all global ranks of the context-parallel group that the caller rank belongs to.

    Deprecated: reads the global parallel state. Use
    torch.distributed.get_process_group_ranks(pg_collection.cp) on the caller-provided group.
    See docs/developer/parallel-state-deprecation.md for migration details and optional-group
    handling.
    """
    if check_initialized:
        assert (
            _CONTEXT_PARALLEL_GLOBAL_RANKS is not None
        ), "context parallel group is not initialized"
    return _CONTEXT_PARALLEL_GLOBAL_RANKS


@_deprecated_accessor("pg_collection.hcp")
def get_hierarchical_context_parallel_groups(check_initialized=True):
    """Get the inner ring of context parallel group the caller rank belongs to.

    Deprecated: reads the global parallel state. Use the caller-provided pg_collection.hcp list.
    See docs/developer/parallel-state-deprecation.md for migration details and optional-group
    handling.
    """
    if check_initialized:
        assert _HIERARCHICAL_CONTEXT_PARALLEL_GROUPS is not None
    return _HIERARCHICAL_CONTEXT_PARALLEL_GROUPS


@_deprecated_accessor("pg_collection.dynamic_cp")
def get_dynamic_data_context_parallel_group_map() -> Dict[int, torch.distributed.ProcessGroup]:
    """Snapshot local runtime CP groups keyed by CP size.

    Deprecated: reads the global parallel state. Use the caller-provided pg_collection.dynamic_cp
    map. See docs/developer/parallel-state-deprecation.md for migration details and
    optional-group handling.

    The map includes the full DPxCP domain and, when initialized, the singleton
    CP-off group. It is empty before initialization and when dynamic CP is disabled.
    """
    return dict(_DYNAMIC_DP_CP_GROUPS)


@_deprecated_accessor("pg_collection.dynamic_tp_cp")
def get_dynamic_tensor_data_context_parallel_group_map() -> (
    Dict[int, torch.distributed.ProcessGroup]
):
    """Snapshot TP x runtime-CP groups, keyed by the runtime CP size.

    Deprecated: reads the global parallel state. Use the caller-provided
    pg_collection.dynamic_tp_cp map. See docs/developer/parallel-state-deprecation.md for
    migration details and optional-group handling.

    With TP1 these are the runtime CP groups themselves. The returned maps keep
    the original process-group handles without exposing the global dictionaries.
    """
    if not _DYNAMIC_DP_CP_GROUPS:
        return {}
    if get_tensor_model_parallel_world_size() == 1:
        return dict(_DYNAMIC_DP_CP_GROUPS)
    return dict(_DYNAMIC_TENSOR_DATA_CONTEXT_PARALLEL_GROUPS)


@_deprecated_accessor("pg_collection.dynamic_cp[group_size]")
def get_dynamic_data_context_parallel_groups(
    check_initialized: bool = True, group_size: Optional[int] = None
) -> torch.distributed.ProcessGroup:
    """Get the dynamic CP group of ``group_size`` containing the caller rank.

    Deprecated: reads the global parallel state. Use pg_collection.dynamic_cp[group_size] from
    the caller-provided collection. See docs/developer/parallel-state-deprecation.md for
    migration details and optional-group handling.
    """
    # Runtime DCP subdivides the replicate DPxCP domain, not the independent
    # GTP-remat data-distribution axis.
    if get_data_parallel_world_size(with_context_parallel=True, with_gtp_remat=False) == group_size:
        if check_initialized:
            assert _DATA_PARALLEL_GROUP_WITH_CP is not None
        return _DATA_PARALLEL_GROUP_WITH_CP
    if check_initialized:
        assert _DYNAMIC_DP_CP_GROUPS is not None
    return _DYNAMIC_DP_CP_GROUPS[group_size]


@_deprecated_accessor("pg_collection.dynamic_tp_cp[group_size]")
def get_dynamic_tensor_data_context_parallel_group(
    check_initialized: bool = True, group_size: Optional[int] = None
) -> torch.distributed.ProcessGroup:
    """Get the TP x runtime-DPxCP group containing the caller rank.

    Deprecated: reads the global parallel state. Use pg_collection.dynamic_tp_cp[group_size] from
    the caller-provided collection. See docs/developer/parallel-state-deprecation.md for
    migration details and optional-group handling.

    ``group_size`` is the runtime CP size; the returned process group has
    ``tensor_model_parallel_size * group_size`` ranks. With TP1 the dynamic
    DPxCP group itself is already the required Cartesian product.
    """
    if get_tensor_model_parallel_world_size() == 1:
        return get_dynamic_data_context_parallel_groups(check_initialized, group_size)
    if check_initialized:
        assert (
            group_size in _DYNAMIC_TENSOR_DATA_CONTEXT_PARALLEL_GROUPS
        ), f"Dynamic TPxDPxCP group of CP size {group_size} is not initialized"
    return _DYNAMIC_TENSOR_DATA_CONTEXT_PARALLEL_GROUPS[group_size]


@_deprecated_accessor("pg_collection.embd")
def get_embedding_group(check_initialized=True):
    """Get the embedding group the caller rank belongs to.

    Deprecated: reads the global parallel state. Use the caller-provided pg_collection.embd
    group. See docs/developer/parallel-state-deprecation.md for migration details and
    optional-group handling.
    """
    if check_initialized:
        assert _EMBEDDING_GROUP is not None, "embedding group is not initialized"
    return _EMBEDDING_GROUP


@_deprecated_accessor("pg_collection.pos_embd")
def get_position_embedding_group(check_initialized=True):
    """Get the position embedding group the caller rank belongs to.

    Deprecated: reads the global parallel state. Use the caller-provided pg_collection.pos_embd
    group. See docs/developer/parallel-state-deprecation.md for migration details and
    optional-group handling.
    """
    if check_initialized:
        assert _POSITION_EMBEDDING_GROUP is not None, "position embedding group is not initialized"
    return _POSITION_EMBEDDING_GROUP


@_deprecated_accessor(
    "megatron.core.process_groups_config.amax_reduction_group(pg_collection, tp_only_amax_red) "
    "for with_context_parallel=True; otherwise pg_collection.tp for tp_only_amax_red=True, or a "
    "TP x DP group that the caller passes"
)
def get_amax_reduction_group(with_context_parallel=False, tp_only_amax_red=False):
    """Get the FP8 amax reduction group the caller rank belongs to.

    Deprecated: reads the global parallel state. Pass the caller-provided reduction group
    matching both flags; tp, tp_cp, and tp_dp_cp cover three of the four variants. See
    docs/developer/parallel-state-deprecation.md for migration details and optional-group
    handling.
    """
    if with_context_parallel:
        if not tp_only_amax_red:
            assert (
                _TENSOR_AND_DATA_PARALLEL_GROUP_WITH_CP is not None
            ), "FP8 amax reduction group is not initialized"
            return _TENSOR_AND_DATA_PARALLEL_GROUP_WITH_CP
        else:
            assert (
                _TENSOR_AND_CONTEXT_PARALLEL_GROUP is not None
            ), "FP8 amax reduction group is not initialized"
            return _TENSOR_AND_CONTEXT_PARALLEL_GROUP
    else:
        if not tp_only_amax_red:
            assert (
                _TENSOR_AND_DATA_PARALLEL_GROUP is not None
            ), "FP8 amax reduction group is not initialized"
            return _TENSOR_AND_DATA_PARALLEL_GROUP
        else:
            assert (
                _TENSOR_MODEL_PARALLEL_GROUP is not None
            ), "FP8 amax reduction group is not initialized"
            return _TENSOR_MODEL_PARALLEL_GROUP


@_deprecated_accessor(
    "pg_collection.tp_dp_cp (with_context_parallel=True), or a group that the caller passes"
)
def get_tensor_and_data_parallel_group(check_initialized=True, with_context_parallel=False):
    """Get the tensor- and data-parallel group the caller rank belongs to.

    Deprecated: reads the global parallel state. Use pg_collection.tp_dp_cp when
    with_context_parallel=True; otherwise pass the tensor/data group explicitly. See
    docs/developer/parallel-state-deprecation.md for migration details and optional-group
    handling.

    The group spans gtp_remat (like dp), so it serves both FP8 amax reduction and the MoE router's
    expert-bias / load-balancing token reduction across every distinct-data rank.
    """
    if with_context_parallel:
        if check_initialized:
            assert (
                _TENSOR_AND_DATA_PARALLEL_GROUP_WITH_CP is not None
            ), 'tensor and data parallel group is not initialized'
        return _TENSOR_AND_DATA_PARALLEL_GROUP_WITH_CP
    else:
        if check_initialized:
            assert (
                _TENSOR_AND_DATA_PARALLEL_GROUP is not None
            ), 'tensor and data parallel group is not initialized'
        return _TENSOR_AND_DATA_PARALLEL_GROUP


@_deprecated_accessor("pg_collection.tp_cp")
def get_tensor_and_context_parallel_group(check_initialized=True):
    """Get the tensor- and context-parallel group the caller rank belongs to.

    Deprecated: reads the global parallel state. Use the caller-provided pg_collection.tp_cp
    group. See docs/developer/parallel-state-deprecation.md for migration details and
    optional-group handling.
    """
    if check_initialized:
        assert (
            _TENSOR_AND_CONTEXT_PARALLEL_GROUP is not None
        ), "tensor and context parallel group is not initialized"
    return _TENSOR_AND_CONTEXT_PARALLEL_GROUP


@_deprecated_accessor(
    "a ProcessGroupCollection whose groups have that rank and size, passed to the code that "
    "needs them or registered with register_process_groups()"
)
def set_tensor_model_parallel_world_size(world_size):
    """Set the tensor-model-parallel size"""
    global _MPU_TENSOR_MODEL_PARALLEL_WORLD_SIZE
    _MPU_TENSOR_MODEL_PARALLEL_WORLD_SIZE = world_size


@_deprecated_accessor(
    "a ProcessGroupCollection whose groups have that rank and size, passed to the code that "
    "needs them or registered with register_process_groups()"
)
def set_pipeline_model_parallel_world_size(world_size):
    """Set the pipeline-model-parallel size"""
    global _MPU_PIPELINE_MODEL_PARALLEL_WORLD_SIZE
    _MPU_PIPELINE_MODEL_PARALLEL_WORLD_SIZE = world_size


@_deprecated_accessor("the virtual_pipeline_model_parallel_size of the model's configuration")
def set_virtual_pipeline_model_parallel_world_size(world_size):
    """Set the pipeline-model-parallel size"""
    global _VIRTUAL_PIPELINE_MODEL_PARALLEL_WORLD_SIZE
    _VIRTUAL_PIPELINE_MODEL_PARALLEL_WORLD_SIZE = world_size


@_deprecated_accessor("pg_collection.tp.size()")
def get_tensor_model_parallel_world_size():
    """Return world size for the tensor-model-parallel group.

    Deprecated: reads the global parallel state. Use pg_collection.tp.size() on the
    caller-provided group. See docs/developer/parallel-state-deprecation.md for migration
    details and optional-group handling.
    """
    global _MPU_TENSOR_MODEL_PARALLEL_WORLD_SIZE
    if _MPU_TENSOR_MODEL_PARALLEL_WORLD_SIZE is not None:
        return _MPU_TENSOR_MODEL_PARALLEL_WORLD_SIZE
    return get_tensor_model_parallel_group().size()


@_deprecated_accessor("pg_collection.pp.size()")
def get_pipeline_model_parallel_world_size():
    """Return world size for the pipeline-model-parallel group.

    Deprecated: reads the global parallel state. Use pg_collection.pp.size() on the
    caller-provided group. See docs/developer/parallel-state-deprecation.md for migration
    details and optional-group handling.
    """
    global _MPU_PIPELINE_MODEL_PARALLEL_WORLD_SIZE
    if _MPU_PIPELINE_MODEL_PARALLEL_WORLD_SIZE is not None:
        return _MPU_PIPELINE_MODEL_PARALLEL_WORLD_SIZE
    return get_pipeline_model_parallel_group().size()


@_deprecated_accessor(
    "a ProcessGroupCollection whose groups have that rank and size, passed to the code that "
    "needs them or registered with register_process_groups()"
)
def set_tensor_model_parallel_rank(rank):
    """Set tensor-model-parallel rank."""
    global _MPU_TENSOR_MODEL_PARALLEL_RANK
    _MPU_TENSOR_MODEL_PARALLEL_RANK = rank


@_deprecated_accessor(
    "a ProcessGroupCollection whose groups have that rank and size, passed to the code that "
    "needs them or registered with register_process_groups()"
)
def set_pipeline_model_parallel_rank(rank):
    """Set pipeline-model-parallel rank."""
    global _MPU_PIPELINE_MODEL_PARALLEL_RANK
    _MPU_PIPELINE_MODEL_PARALLEL_RANK = rank


@_deprecated_accessor("pg_collection.tp.rank()")
def get_tensor_model_parallel_rank():
    """Return caller's rank for the tensor-model-parallel group.

    Deprecated: reads the global parallel state. Use pg_collection.tp.rank() on the
    caller-provided group. See docs/developer/parallel-state-deprecation.md for migration
    details and optional-group handling.
    """
    global _MPU_TENSOR_MODEL_PARALLEL_RANK
    if _MPU_TENSOR_MODEL_PARALLEL_RANK is not None:
        return _MPU_TENSOR_MODEL_PARALLEL_RANK
    return get_tensor_model_parallel_group().rank()


@_deprecated_accessor("pg_collection.pp.rank()")
def get_pipeline_model_parallel_rank():
    """Return caller's rank for the pipeline-model-parallel group.

    Deprecated: reads the global parallel state. Use pg_collection.pp.rank() on the
    caller-provided group. See docs/developer/parallel-state-deprecation.md for migration
    details and optional-group handling.
    """
    global _MPU_PIPELINE_MODEL_PARALLEL_RANK
    if _MPU_PIPELINE_MODEL_PARALLEL_RANK is not None:
        return _MPU_PIPELINE_MODEL_PARALLEL_RANK
    return get_pipeline_model_parallel_group().rank()


@_deprecated_accessor(
    "megatron.core.pipeline_parallel.utils.is_pp_first_stage(pg_collection.pp), and "
    "is_vp_first_stage(vp_stage, vp_size) for a virtual pipeline stage"
)
def is_pipeline_first_stage(ignore_virtual=True, vp_stage=None):
    """Return True if in the first pipeline model-parallel stage, False otherwise."""
    if not ignore_virtual and get_virtual_pipeline_model_parallel_world_size() is not None:
        assert vp_stage is not None, "vp_stage must be passed if virtual pipeline is enabled"

        if vp_stage != 0:
            return False
    return get_pipeline_model_parallel_rank() == 0


@_deprecated_accessor(
    "megatron.core.pipeline_parallel.utils.is_pp_last_stage(pg_collection.pp), and "
    "is_vp_last_stage(vp_stage, vp_size) for a virtual pipeline stage"
)
def is_pipeline_last_stage(ignore_virtual=True, vp_stage=None):
    """Return True if in the last pipeline-model-parallel stage, False otherwise."""
    if not ignore_virtual and get_virtual_pipeline_model_parallel_world_size() is not None:
        assert vp_stage is not None, "vp_stage must be passed if virtual pipeline is enabled"

        if vp_stage != (get_virtual_pipeline_model_parallel_world_size() - 1):
            return False
    return get_pipeline_model_parallel_rank() == (get_pipeline_model_parallel_world_size() - 1)


@_deprecated_accessor(
    "membership in pg_collection.embd, with is_vp_first_stage and is_vp_last_stage from "
    "megatron.core.pipeline_parallel.utils for a virtual pipeline stage"
)
def is_rank_in_embedding_group(ignore_virtual=True, vp_stage=None):
    """Return true if current rank is in embedding group, False otherwise."""
    rank = torch.distributed.get_rank()
    global _EMBEDDING_GLOBAL_RANKS
    if _EMBEDDING_GLOBAL_RANKS is None:
        return False
    if ignore_virtual:
        return rank in _EMBEDDING_GLOBAL_RANKS
    if rank in _EMBEDDING_GLOBAL_RANKS:
        if rank == _EMBEDDING_GLOBAL_RANKS[0]:
            return is_pipeline_first_stage(ignore_virtual=False, vp_stage=vp_stage)
        elif rank == _EMBEDDING_GLOBAL_RANKS[-1]:
            return is_pipeline_last_stage(ignore_virtual=False, vp_stage=vp_stage)
        else:
            return True
    return False


@_deprecated_accessor("membership in pg_collection.pos_embd")
def is_rank_in_position_embedding_group():
    """Return true if current rank is in position embedding group, False otherwise."""
    rank = torch.distributed.get_rank()
    global _POSITION_EMBEDDING_GLOBAL_RANKS
    return _POSITION_EMBEDDING_GLOBAL_RANKS is not None and rank in _POSITION_EMBEDDING_GLOBAL_RANKS


@_deprecated_accessor("the vp_stage of the model chunk, which the caller passes")
def get_virtual_pipeline_model_parallel_rank():
    """Return the virtual pipeline-parallel rank."""
    global _VIRTUAL_PIPELINE_MODEL_PARALLEL_RANK
    return _VIRTUAL_PIPELINE_MODEL_PARALLEL_RANK


@_deprecated_accessor("an explicit vp_stage argument of the functions that need the stage")
def set_virtual_pipeline_model_parallel_rank(rank):
    """Set the virtual pipeline-parallel rank."""
    global _VIRTUAL_PIPELINE_MODEL_PARALLEL_RANK
    _VIRTUAL_PIPELINE_MODEL_PARALLEL_RANK = rank


@_deprecated_accessor("the virtual_pipeline_model_parallel_size of the model's configuration")
def get_virtual_pipeline_model_parallel_world_size():
    """Return the virtual pipeline-parallel world size."""
    global _VIRTUAL_PIPELINE_MODEL_PARALLEL_WORLD_SIZE
    return _VIRTUAL_PIPELINE_MODEL_PARALLEL_WORLD_SIZE


@_deprecated_accessor("torch.distributed.get_global_rank(pg_collection.tp, 0)")
def get_tensor_model_parallel_src_rank():
    """Calculate the global rank corresponding to the first local rank
    in the tensor model parallel group.

    Deprecated: reads the global parallel state. Use
    torch.distributed.get_global_rank(pg_collection.tp, 0). See
    docs/developer/parallel-state-deprecation.md for migration details and optional-group
    handling.
    """
    assert (
        _TENSOR_MODEL_PARALLEL_GLOBAL_RANKS is not None
    ), "Tensor model parallel group is not initialized"
    return _TENSOR_MODEL_PARALLEL_GLOBAL_RANKS[0]


@_deprecated_accessor("torch.distributed.get_global_rank(pg_collection.mp, 0)")
def get_model_parallel_src_rank():
    """Calculate the global rank corresponding to the first local rank
    in the model parallel group.

    Deprecated: reads the global parallel state. Use
    torch.distributed.get_global_rank(pg_collection.mp, 0). See
    docs/developer/parallel-state-deprecation.md for migration details and optional-group
    handling.
    """
    assert _MODEL_PARALLEL_GLOBAL_RANKS is not None, "Model parallel group is not initialized"
    return _MODEL_PARALLEL_GLOBAL_RANKS[0]


@_deprecated_accessor(
    "torch.distributed.get_global_rank(pg_collection.dp, 0), with pg_collection.dp_cp for "
    "with_context_parallel=True"
)
def get_data_parallel_src_rank(with_context_parallel=False):
    """Calculate the global rank corresponding to the first local rank
    in the data parallel group.

    Deprecated: reads the global parallel state. Use torch.distributed.get_global_rank(pg, 0)
    with pg_collection.dp or dp_cp according to with_context_parallel. See
    docs/developer/parallel-state-deprecation.md for migration details and optional-group
    handling.
    """
    if with_context_parallel:
        assert (
            _DATA_PARALLEL_GLOBAL_RANKS_WITH_CP is not None
        ), "Data parallel group with context parallel combined is not initialized"
        return _DATA_PARALLEL_GLOBAL_RANKS_WITH_CP[0]
    else:
        assert _DATA_PARALLEL_GLOBAL_RANKS is not None, "Data parallel group is not initialized"
        return _DATA_PARALLEL_GLOBAL_RANKS[0]


@_deprecated_accessor("megatron.core.pipeline_parallel.utils.get_pp_first_rank(pg_collection.pp)")
def get_pipeline_model_parallel_first_rank():
    """Return the global rank of the first stage in the current rank's pipeline.

    Deprecated: reads the global parallel state. Derive the global pipeline peer rank from the
    caller-provided pp group; preserve pipeline ordering. See
    docs/developer/parallel-state-deprecation.md for migration details and optional-group
    handling.
    """
    assert _PIPELINE_GLOBAL_RANKS is not None, "Pipeline parallel group is not initialized"
    return _PIPELINE_GLOBAL_RANKS[0]


@_deprecated_accessor("megatron.core.pipeline_parallel.utils.get_pp_last_rank(pg_collection.pp)")
def get_pipeline_model_parallel_last_rank():
    """Return the global rank of the last stage in the current rank's pipeline.

    Deprecated: reads the global parallel state. Derive the global pipeline peer rank from the
    caller-provided pp group; preserve pipeline ordering. See
    docs/developer/parallel-state-deprecation.md for migration details and optional-group
    handling.
    """
    assert _PIPELINE_GLOBAL_RANKS is not None, "Pipeline parallel group is not initialized"
    last_rank_local = get_pipeline_model_parallel_world_size() - 1
    return _PIPELINE_GLOBAL_RANKS[last_rank_local]


@_deprecated_accessor(
    "megatron.core.pipeline_parallel.utils.get_pp_next_rank(pg_collection.pp), which does not "
    "wrap around: on the last stage it returns None instead of the first stage's rank. Code "
    "that relies on the wrap-around takes the next rank from "
    "torch.distributed.get_process_group_ranks(pg_collection.pp)"
)
def get_pipeline_model_parallel_next_rank():
    """Return the global rank that follows the caller in the pipeline.

    It wraps around: on the last stage, it returns the first stage's rank. The replacement,
    ``get_pp_next_rank(pg_collection.pp)``, returns None there instead.

    Deprecated: reads the global parallel state. Derive the global pipeline peer rank from the
    caller-provided pp group; preserve pipeline ordering. See
    docs/developer/parallel-state-deprecation.md for migration details and optional-group
    handling.
    """
    assert _PIPELINE_GLOBAL_RANKS is not None, "Pipeline parallel group is not initialized"
    rank_in_pipeline = get_pipeline_model_parallel_rank()
    world_size = get_pipeline_model_parallel_world_size()
    return _PIPELINE_GLOBAL_RANKS[(rank_in_pipeline + 1) % world_size]


@_deprecated_accessor(
    "megatron.core.pipeline_parallel.utils.get_pp_prev_rank(pg_collection.pp), which does not "
    "wrap around: on the first stage it returns None instead of the last stage's rank. Code "
    "that relies on the wrap-around takes the previous rank from "
    "torch.distributed.get_process_group_ranks(pg_collection.pp)"
)
def get_pipeline_model_parallel_prev_rank():
    """Return the global rank that precedes the caller in the pipeline.

    It wraps around: on the first stage, it returns the last stage's rank. The replacement,
    ``get_pp_prev_rank(pg_collection.pp)``, returns None there instead.

    Deprecated: reads the global parallel state. Derive the global pipeline peer rank from the
    caller-provided pp group; preserve pipeline ordering. See
    docs/developer/parallel-state-deprecation.md for migration details and optional-group
    handling.
    """
    assert _PIPELINE_GLOBAL_RANKS is not None, "Pipeline parallel group is not initialized"
    rank_in_pipeline = get_pipeline_model_parallel_rank()
    world_size = get_pipeline_model_parallel_world_size()
    return _PIPELINE_GLOBAL_RANKS[(rank_in_pipeline - 1) % world_size]


@_deprecated_accessor(
    "the size() of the data-parallel field of pg_collection that matches the arguments: "
    "dp_gtp_remat, dp (with_gtp_remat=False), dp_cp_gtp_remat or dp_cp "
    "(with_context_parallel=True), or intra_dp_cp (partial_data_parallel=True with "
    "with_gtp_remat=False)"
)
def get_data_parallel_world_size(
    with_context_parallel=False, with_gtp_remat=True, partial_data_parallel=False
):
    """Return the data-parallel world size.

    Deprecated: reads the global parallel state. Use pg.size() on the caller-provided group
    matching all accessor flags. See docs/developer/parallel-state-deprecation.md for migration
    details and optional-group handling.

    DEFAULT (with_gtp_remat=True): full degree (replicate_DP x gtp_remat).
    with_gtp_remat=False: replicate degree.
    """
    global _MPU_DATA_PARALLEL_WORLD_SIZE
    if _MPU_DATA_PARALLEL_WORLD_SIZE is not None:
        return _MPU_DATA_PARALLEL_WORLD_SIZE
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return get_data_parallel_group(
            with_context_parallel=with_context_parallel,
            with_gtp_remat=with_gtp_remat,
            partial_data_parallel=partial_data_parallel,
        ).size()
    else:
        return 0


@_deprecated_accessor(
    "a ProcessGroupCollection whose groups have that rank and size, passed to the code that "
    "needs them or registered with register_process_groups()"
)
def set_data_parallel_rank(rank):
    """Return world size for the data parallel group."""
    global _MPU_DATA_PARALLEL_RANK
    _MPU_DATA_PARALLEL_RANK = rank


@_deprecated_accessor(
    "the rank() of the data-parallel field of pg_collection that matches the arguments: "
    "dp_gtp_remat, dp (with_gtp_remat=False), dp_cp_gtp_remat or dp_cp "
    "(with_context_parallel=True), or intra_dp_cp (partial_data_parallel=True with "
    "with_gtp_remat=False)"
)
def get_data_parallel_rank(
    with_context_parallel=False, with_gtp_remat=True, partial_data_parallel=False
):
    """Return the caller's data-parallel rank.

    Deprecated: reads the global parallel state. Use pg.rank() on the caller-provided group
    matching all accessor flags. See docs/developer/parallel-state-deprecation.md for migration
    details and optional-group handling.

    DEFAULT (with_gtp_remat=True): rank in the full group (replicate_DP x gtp_remat).
    with_gtp_remat=False: rank in the replicate group.
    """
    global _MPU_DATA_PARALLEL_RANK
    if _MPU_DATA_PARALLEL_RANK is not None:
        return _MPU_DATA_PARALLEL_RANK
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return get_data_parallel_group(
            with_context_parallel=with_context_parallel,
            with_gtp_remat=with_gtp_remat,
            partial_data_parallel=partial_data_parallel,
        ).rank()
    else:
        return 0


@_deprecated_accessor("pg_collection.cp.size()")
def get_context_parallel_world_size():
    """Return world size for the context parallel group.

    Deprecated: reads the global parallel state. Use pg_collection.cp.size() on the
    caller-provided group. See docs/developer/parallel-state-deprecation.md for migration
    details and optional-group handling.
    """
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return get_context_parallel_group().size()
    else:
        return 0


@_deprecated_accessor("pg_collection.cp.rank()")
def get_context_parallel_rank():
    """Return caller's rank in the context-parallel group.

    Deprecated: reads the global parallel state. Use pg_collection.cp.rank() on the
    caller-provided group. See docs/developer/parallel-state-deprecation.md for migration
    details and optional-group handling.
    """
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return get_context_parallel_group().rank()
    else:
        return 0


@_deprecated_accessor("pg_collection.tp_cp.size()")
def get_tensor_and_context_parallel_world_size():
    """Return world size for the tensor and context-parallel group.

    Deprecated: reads the global parallel state. Use pg_collection.tp_cp.size() on the
    caller-provided group. See docs/developer/parallel-state-deprecation.md for migration
    details and optional-group handling.
    """
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return get_tensor_and_context_parallel_group().size()
    else:
        return 0


@_deprecated_accessor("pg_collection.tp_cp.rank()")
def get_tensor_and_context_parallel_rank():
    """Return caller's rank in the joint tensor-model-parallel and context-parallel group.

    Deprecated: reads the global parallel state. Use pg_collection.tp_cp.rank() on the
    caller-provided group. See docs/developer/parallel-state-deprecation.md for migration
    details and optional-group handling.
    """
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return get_tensor_and_context_parallel_group().rank()
    else:
        return 0


### Expert-related parallel states functions
@_deprecated_accessor("pg_collection.expt_gtp_remat")
def get_expert_gtp_weight_remat_group(check_initialized=True):
    """Get the expert-parameter-sharding group the caller rank belongs to.

    Deprecated: reads the global parallel state. Use the caller-provided
    pg_collection.expt_gtp_remat group. See docs/developer/parallel-state-deprecation.md for
    migration details and optional-group handling.
    """
    if check_initialized:
        assert (
            _EXPERT_GTP_WEIGHT_REMAT_GROUP is not None
        ), "expert generalized tensor parallel group is not initialized"
    return _EXPERT_GTP_WEIGHT_REMAT_GROUP


@_deprecated_accessor("pg_collection.expt_gtp_remat.size()")
def get_expert_gtp_weight_remat_world_size():
    """Return world size for the expert-parameter-sharding group.

    Deprecated: reads the global parallel state. Use pg_collection.expt_gtp_remat.size() on the
    caller-provided group. See docs/developer/parallel-state-deprecation.md for migration
    details and optional-group handling.
    """
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        group = get_expert_gtp_weight_remat_group(check_initialized=False)
        return group.size() if group is not None else 0
    else:
        return 0


@_deprecated_accessor("pg_collection.expt_gtp_remat.rank()")
def get_expert_gtp_weight_remat_rank():
    """Return caller's rank in the expert-parameter-sharding group.

    Deprecated: reads the global parallel state. Use pg_collection.expt_gtp_remat.rank() on the
    caller-provided group. See docs/developer/parallel-state-deprecation.md for migration
    details and optional-group handling.
    """
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        group = get_expert_gtp_weight_remat_group(check_initialized=False)
        return group.rank() if group is not None else 0
    else:
        return 0


@_deprecated_accessor("torch.distributed.get_process_group_ranks(pg_collection.expt_gtp_remat)")
def get_expert_gtp_weight_remat_global_ranks(check_initialized=True):
    """Get all global ranks of the expert-parameter-sharding group that the caller rank belongs to.

    Deprecated: reads the global parallel state. Use
    torch.distributed.get_process_group_ranks(pg_collection.expt_gtp_remat) on the
    caller-provided group. See docs/developer/parallel-state-deprecation.md for migration
    details and optional-group handling.
    """
    if check_initialized:
        assert (
            _EXPERT_GTP_WEIGHT_REMAT_GLOBAL_RANKS is not None
        ), "expert generalized tensor parallel group is not initialized"
    return _EXPERT_GTP_WEIGHT_REMAT_GLOBAL_RANKS


@_deprecated_accessor("pg_collection.ep")
def get_expert_model_parallel_group(check_initialized=True):
    """Get the expert-model-parallel group the caller rank belongs to.

    Deprecated: reads the global parallel state. Use the caller-provided pg_collection.ep group.
    See docs/developer/parallel-state-deprecation.md for migration details and optional-group
    handling.
    """
    if check_initialized:
        assert (
            _EXPERT_MODEL_PARALLEL_GROUP is not None
        ), "expert model parallel group is not initialized"
    return _EXPERT_MODEL_PARALLEL_GROUP


@_deprecated_accessor("torch.distributed.get_global_rank(pg_collection.ep, 0)")
def get_expert_model_parallel_src_rank():
    """Calculate the global rank corresponding to the first local rank
    in the expert model parallel group.

    Deprecated: reads the global parallel state. Use
    torch.distributed.get_global_rank(pg_collection.ep, 0). See
    docs/developer/parallel-state-deprecation.md for migration details and optional-group
    handling.
    """
    assert (
        _EXPERT_MODEL_PARALLEL_RANKS is not None
    ), "Expert model parallel group is not initialized"
    return _EXPERT_MODEL_PARALLEL_RANKS[0]


@_deprecated_accessor("pg_collection.ep.size()")
def get_expert_model_parallel_world_size():
    """Return world size for the expert-model-parallel group.

    Deprecated: reads the global parallel state. Use pg_collection.ep.size() on the
    caller-provided group. See docs/developer/parallel-state-deprecation.md for migration
    details and optional-group handling.
    """
    if _MPU_EXPERT_MODEL_PARALLEL_WORLD_SIZE is not None:
        return _MPU_EXPERT_MODEL_PARALLEL_WORLD_SIZE
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return get_expert_model_parallel_group().size()
    else:
        return 0


@_deprecated_accessor(
    "a ProcessGroupCollection whose groups have that rank and size, passed to the code that "
    "needs them or registered with register_process_groups()"
)
def set_expert_model_parallel_world_size(world_size):
    """Sets the expert-model-parallel world size."""
    global _MPU_EXPERT_MODEL_PARALLEL_WORLD_SIZE
    _MPU_EXPERT_MODEL_PARALLEL_WORLD_SIZE = world_size


@_deprecated_accessor("pg_collection.ep.rank()")
def get_expert_model_parallel_rank():
    """Return caller's rank in the expert-model-parallel group.

    Deprecated: reads the global parallel state. Use pg_collection.ep.rank() on the
    caller-provided group. See docs/developer/parallel-state-deprecation.md for migration
    details and optional-group handling.
    """
    if _MPU_EXPERT_MODEL_PARALLEL_RANK is not None:
        return _MPU_EXPERT_MODEL_PARALLEL_RANK
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return get_expert_model_parallel_group().rank()
    else:
        return 0


@_deprecated_accessor(
    "a ProcessGroupCollection whose groups have that rank and size, passed to the code that "
    "needs them or registered with register_process_groups()"
)
def set_expert_model_parallel_rank(rank):
    """Set expert-model-parallel rank."""
    global _MPU_EXPERT_MODEL_PARALLEL_RANK
    _MPU_EXPERT_MODEL_PARALLEL_RANK = rank


@_deprecated_accessor("pg_collection.expt_tp")
def get_expert_tensor_parallel_group(check_initialized=True):
    """Get the expert-tensor-parallel group the caller rank belongs to.

    Deprecated: reads the global parallel state. Use the caller-provided pg_collection.expt_tp
    group. See docs/developer/parallel-state-deprecation.md for migration details and
    optional-group handling.
    """
    if check_initialized:
        assert (
            _EXPERT_TENSOR_PARALLEL_GROUP is not None
        ), "Expert tensor parallel group is not initialized"
    return _EXPERT_TENSOR_PARALLEL_GROUP


@_deprecated_accessor("pg_collection.expt_tp.size()")
def get_expert_tensor_parallel_world_size():
    """Return world size for the expert tensor parallel group.

    Deprecated: reads the global parallel state. Use pg_collection.expt_tp.size() on the
    caller-provided group. See docs/developer/parallel-state-deprecation.md for migration
    details and optional-group handling.
    """
    global _MPU_EXPERT_TENSOR_PARALLEL_WORLD_SIZE
    if _MPU_EXPERT_TENSOR_PARALLEL_WORLD_SIZE is not None:
        return _MPU_EXPERT_TENSOR_PARALLEL_WORLD_SIZE
    # Use tensor parallel group world size for backward compability otherwise
    if not _EXPERT_TENSOR_PARALLEL_GROUP:
        return _MPU_TENSOR_MODEL_PARALLEL_WORLD_SIZE
    else:
        return get_expert_tensor_parallel_group().size()


@_deprecated_accessor(
    "a ProcessGroupCollection whose groups have that rank and size, passed to the code that "
    "needs them or registered with register_process_groups()"
)
def set_expert_tensor_parallel_world_size(world_size):
    "Set expert tensor model parallel size"
    global _MPU_EXPERT_TENSOR_PARALLEL_WORLD_SIZE
    _MPU_EXPERT_TENSOR_PARALLEL_WORLD_SIZE = world_size


@_deprecated_accessor("pg_collection.expt_tp.rank()")
def get_expert_tensor_parallel_rank():
    """Return my rank for the expert tensor parallel group.

    Deprecated: reads the global parallel state. Use pg_collection.expt_tp.rank() on the
    caller-provided group. See docs/developer/parallel-state-deprecation.md for migration
    details and optional-group handling.
    """
    global _MPU_EXPERT_TENSOR_PARALLEL_RANK
    if _MPU_EXPERT_TENSOR_PARALLEL_RANK is not None:
        return _MPU_EXPERT_TENSOR_PARALLEL_RANK
    # Use tensor parallel group rank for backward compability otherwise
    if not _EXPERT_TENSOR_PARALLEL_GROUP:
        return _MPU_TENSOR_MODEL_PARALLEL_RANK
    else:
        return get_expert_tensor_parallel_group().rank()


@_deprecated_accessor(
    "a ProcessGroupCollection whose groups have that rank and size, passed to the code that "
    "needs them or registered with register_process_groups()"
)
def set_expert_tensor_parallel_rank(rank):
    "Set expert tensor model parallel rank"
    global _MPU_EXPERT_TENSOR_PARALLEL_RANK
    _MPU_EXPERT_TENSOR_PARALLEL_RANK = rank


@_deprecated_accessor("pg_collection.tp_ep")
def get_expert_tensor_and_model_parallel_group(check_initialized=True):
    """Get the expert-tensor and expert-model group the caller rank belongs to.

    Deprecated: reads the global parallel state. Use the caller-provided pg_collection.tp_ep
    group. See docs/developer/parallel-state-deprecation.md for migration details and
    optional-group handling.
    """
    if check_initialized:
        assert (
            _EXPERT_TENSOR_AND_MODEL_PARALLEL_GROUP is not None
        ), "Expert tensor and model parallel group is not initialized"
    return _EXPERT_TENSOR_AND_MODEL_PARALLEL_GROUP


@_deprecated_accessor("pg_collection.tp_ep.size()")
def get_expert_tensor_and_model_parallel_world_size():
    """Return world size for the expert model parallel group times expert tensor parallel group.

    Deprecated: reads the global parallel state. Use pg_collection.tp_ep.size() on the
    caller-provided group. See docs/developer/parallel-state-deprecation.md for migration
    details and optional-group handling.
    """
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        world_size = get_expert_tensor_and_model_parallel_group().size()
        return world_size
    else:
        return 0


@_deprecated_accessor("pg_collection.tp_ep.rank()")
def get_expert_tensor_and_model_parallel_rank():
    """Return caller's rank in the joint tensor- and expert-model-parallel group.

    Deprecated: reads the global parallel state. Use pg_collection.tp_ep.rank() on the
    caller-provided group. See docs/developer/parallel-state-deprecation.md for migration
    details and optional-group handling.
    """
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return get_expert_tensor_and_model_parallel_group().rank()
    else:
        return 0


@_deprecated_accessor(
    "pg_collection.tp_ep_pp, or pg_collection.tp_ep_pp_with_egtp_remat (with_egtp_remat=True)"
)
def get_expert_tensor_model_pipeline_parallel_group(check_initialized=True, with_egtp_remat=False):
    """Get expert tensor-model-pipeline parallel group.

    Deprecated: reads the global parallel state. Use pg_collection.tp_ep_pp, or
    pg_collection.tp_ep_pp_with_egtp_remat when with_egtp_remat=True. See
    docs/developer/parallel-state-deprecation.md for migration details and optional-group
    handling.

    Args:
        check_initialized: If True (default), asserts the group has been created.
        with_egtp_remat: If True, return the EGTP-merged variant — the analog of dense
            ``get_model_parallel_group()`` (which merges across GTP peers). Use this when you
            need a group whose rank uniquely identifies each (ETP, EP, PP, EGTP) position;
            e.g. for the MoE distributed optimizer's ``data_parallel_group_idx``. Identical
            to the vanilla group when EGTP_remat_size=1.
    """
    if with_egtp_remat:
        if check_initialized:
            assert (
                _EXPERT_TENSOR_MODEL_PIPELINE_PARALLEL_GROUP_WITH_EGTP is not None
            ), "Expert tensor-model-pipeline parallel group with EGTP is not initialized"
        return _EXPERT_TENSOR_MODEL_PIPELINE_PARALLEL_GROUP_WITH_EGTP
    if check_initialized:
        assert (
            _EXPERT_TENSOR_MODEL_PIPELINE_PARALLEL_GROUP is not None
        ), "Expert tensor-model-pipeline parallel group is not initialized"
    return _EXPERT_TENSOR_MODEL_PIPELINE_PARALLEL_GROUP


@_deprecated_accessor(
    "the expert data-parallel field of pg_collection that matches the arguments: "
    "expt_dp_gtp_remat, expt_dp (with_gtp_remat=False), or intra_expt_dp "
    "(partial_expert_data_parallel=True with with_gtp_remat=False)"
)
def get_expert_data_parallel_group(
    check_initialized=True, with_gtp_remat=True, partial_expert_data_parallel=False
):
    """Get the expert data parallel group.

    Deprecated: reads the global parallel state. Use pg_collection.expt_dp_gtp_remat by default,
    expt_dp for with_gtp_remat=False, or the matching partial group. See
    docs/developer/parallel-state-deprecation.md for migration details and optional-group
    handling.

    DEFAULT (with_gtp_remat=True): full group for data distribution (EGTP_remat peers
    hold distinct micro-batches).
    with_gtp_remat=False: replicate group — expert grad all-reduce, optimizer state,
    checkpoint replicas.
    """
    # (with_gtp_remat, partial_expert_data_parallel) -> (group, description). Read at call time.
    group_table = {
        (False, False): (_EXPERT_DATA_PARALLEL_GROUP, "Expert data parallel group"),
        (False, True): (
            _INTRA_PARTIAL_EXPERT_DATA_PARALLEL_GROUP,
            "Intra partial expert data parallel group",
        ),
        (True, False): (
            _EXPERT_DATA_PARALLEL_GROUP_WITH_GTP_REMAT,
            "Expert data parallel group (with GTP_remat)",
        ),
        (True, True): (
            _INTRA_PARTIAL_EXPERT_DATA_PARALLEL_GROUP_WITH_GTP_REMAT,
            "Intra partial expert data parallel group (with GTP_remat)",
        ),
    }
    group, description = group_table[(with_gtp_remat, partial_expert_data_parallel)]
    if check_initialized:
        assert group is not None, f"{description} is not initialized"
    return group


@_deprecated_accessor(
    "a Gloo group that the caller passes, such as pg_collection.intra_expt_dp_gloo for the "
    "partial expert data-parallel group"
)
def get_expert_data_parallel_group_gloo(partial_expert_data_parallel=False, check_initialized=True):
    """Get expert data parallel group-gloo.

    Deprecated: reads the global parallel state. Pass an explicit Gloo expert-data-parallel
    group from the caller, such as pg_collection.intra_expt_dp_gloo for the partial expert
    data-parallel group; the other expert Gloo group has no ProcessGroupCollection field. See
    docs/developer/parallel-state-deprecation.md for migration details and optional-group
    handling.

    Args:
        check_initialized: When False, return None instead of asserting if the gloo group was
            never created. See get_data_parallel_group_gloo.
    """
    if partial_expert_data_parallel:
        if check_initialized:
            assert (
                _INTRA_PARTIAL_EXPERT_DATA_PARALLEL_GROUP_GLOO is not None
            ), "Intra partial expert data parallel group-gloo is not initialized"
        return _INTRA_PARTIAL_EXPERT_DATA_PARALLEL_GROUP_GLOO
    else:
        if check_initialized:
            assert (
                _EXPERT_DATA_PARALLEL_GROUP_GLOO is not None
            ), "Expert data parallel group-gloo is not initialized"
        return _EXPERT_DATA_PARALLEL_GROUP_GLOO


@_deprecated_accessor(
    "the rank() of the expert data-parallel field of pg_collection that matches the "
    "arguments: expt_dp_gtp_remat, expt_dp (with_gtp_remat=False), or intra_expt_dp "
    "(partial_expert_data_parallel=True with with_gtp_remat=False)"
)
def get_expert_data_parallel_rank(with_gtp_remat=True, partial_expert_data_parallel=False):
    """Return the caller's expert-data-parallel rank (default: EGTP_remat-inclusive).

    Deprecated: reads the global parallel state. Use pg.rank() on the caller-provided group
    matching all accessor flags. See docs/developer/parallel-state-deprecation.md for migration
    details and optional-group handling.
    """
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return get_expert_data_parallel_group(
            with_gtp_remat=with_gtp_remat, partial_expert_data_parallel=partial_expert_data_parallel
        ).rank()
    else:
        return 0


@_deprecated_accessor(
    "the size() of the expert data-parallel field of pg_collection that matches the "
    "arguments: expt_dp_gtp_remat, expt_dp (with_gtp_remat=False), or intra_expt_dp "
    "(partial_expert_data_parallel=True with with_gtp_remat=False)"
)
def get_expert_data_parallel_world_size(with_gtp_remat=True, partial_expert_data_parallel=False):
    """Return the expert-data-parallel world size (default: EGTP_remat-inclusive).

    Deprecated: reads the global parallel state. Use pg.size() on the caller-provided group
    matching all accessor flags. See docs/developer/parallel-state-deprecation.md for migration
    details and optional-group handling.
    """
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return get_expert_data_parallel_group(
            with_gtp_remat=with_gtp_remat, partial_expert_data_parallel=partial_expert_data_parallel
        ).size()
    else:
        return 0


@_deprecated_accessor("pg_collection.intra_dist_opt")
def get_intra_distributed_optimizer_instance_group(check_initialized=True):
    """Get the group of all GPUs in a distributed optimizer instance.

    Deprecated: reads the global parallel state. Use the caller-provided
    pg_collection.intra_dist_opt group. See docs/developer/parallel-state-deprecation.md for
    migration details and optional-group handling.
    """
    if check_initialized:
        assert (
            _INTRA_DISTRIBUTED_OPTIMIZER_INSTANCE_GROUP is not None
        ), "Intra distributed optimizer instance group is not initialized"
    return _INTRA_DISTRIBUTED_OPTIMIZER_INSTANCE_GROUP


@_deprecated_accessor(
    "pg_collection.inter_dist_opt, or pg_collection.inter_expt_dist_opt (expert=True)"
)
def get_inter_distributed_optimizer_instance_group(check_initialized=True, expert=False):
    """Get the group spanning the different distributed optimizer instances, for the dense
    (default) or expert parameters. Both are the same group when their instance counts match.

    Deprecated: reads the global parallel state. Use the caller-provided
    pg_collection.inter_dist_opt (dense) or pg_collection.inter_expt_dist_opt (expert) group.
    See docs/developer/parallel-state-deprecation.md for migration details and optional-group
    handling.
    """
    group = (
        _INTER_PARTIAL_EXPERT_DATA_PARALLEL_GROUP
        if expert
        else _INTER_PARTIAL_DATA_PARALLEL_GROUP_WITH_CP
    )
    if check_initialized:
        assert group is not None, "Inter distributed optimizer instance group is not initialized"
    return group


### End of expert-related functions region


@_deprecated_accessor(
    "megatron.core.utils.get_global_memory_buffer(), which creates the buffer on first use"
)
def _set_global_memory_buffer():
    """Create the process-wide GlobalMemoryBuffer if it does not exist yet.

    Calling this is optional: get_global_memory_buffer (from megatron.core.utils) creates the
    buffer on first use.
    """
    _get_global_memory_buffer()


@_deprecated_accessor("megatron.core.utils.get_global_memory_buffer()")
def get_global_memory_buffer():
    """Return the process-wide GlobalMemoryBuffer.

    An alias of megatron.core.utils.get_global_memory_buffer, kept for compatibility.
    """
    return _get_global_memory_buffer()


@_deprecated_accessor("megatron.core.utils.destroy_global_memory_buffer()")
def destroy_global_memory_buffer():
    """Drop the process-wide GlobalMemoryBuffer.

    An alias of megatron.core.utils.destroy_global_memory_buffer, kept for compatibility.
    """
    _destroy_global_memory_buffer()


@_deprecated_accessor("the rank() of each group of pg_collection")
def get_all_ranks():
    """Get caller's rank in tensor-model-parallel, data-parallel, context-parallel,
    pipeline-model-parallel and expert-model-parallel groups."""
    ranks = [
        get_tensor_model_parallel_rank(),
        get_gtp_weight_remat_rank(),
        get_data_parallel_rank(),
        get_context_parallel_rank(),
        get_pipeline_model_parallel_rank(),
        get_expert_model_parallel_rank(),
    ]
    return "_".join(map(lambda x: str(x or 0), ranks))


def _destroy_created_process_groups():
    """Destroy this rank's created groups in reverse order, preserving WORLD."""
    global _global_process_group_list
    # create_group records each creation once; aliases do not add entries. None is
    # the default group used by update_pg_timeout, which this function does not own.
    groups = _global_process_group_list or []
    _global_process_group_list = None
    first_error = None
    for group in reversed(groups):
        if group is not None and group in torch.distributed.distributed_c10d._world.pg_map:
            try:
                torch.distributed.destroy_process_group(group)
            except Exception as error:
                logger.warning("Failed to destroy a model-parallel process group.", exc_info=True)
                if first_error is None:
                    first_error = error
    if first_error is not None:
        raise first_error


def _clear_dtensor_sharding_cache():
    """Invalidate this thread's sharding specs, which can name a previous lifetime's groups."""
    from torch.distributed.tensor import DTensor

    cache = DTensor._op_dispatcher.sharding_propagator.propagate_op_sharding
    if is_torch_min_version("2.10.0"):
        cache.cache_clear()
        # The C++ dispatch fast path keeps its own sharding cache in front of the LRU.
        torch._C._clear_DTensor_sharding_propagator_cache()
    else:
        # LocalLRUCache exposes cache_clear() from torch 2.10; before that, clear the LRU
        # it wraps.
        cache.cache.cache_clear()


def destroy_model_parallel() -> None:
    """Destroy model-parallel process groups and clear their global state.

    Call on every member of each group after communications and Transformer Engine
    autocast contexts have finished. Release any CUDA graphs managed by the caller
    (including TE graphed callables) before invoking this function. The default
    process group is preserved.

    Teardown runs the registered TeardownStage.VALIDATE callbacks, runs the remaining
    stages' callbacks in stage order while the groups still exist, clears this module's
    state, and destroys the created groups last. See register_model_parallel_teardown().

    Raises:
        RuntimeError: A validation callback refused teardown, for example because a TE
            autocast context is still active. Nothing has been released.
        Exception: A resource or process group could not be released. If a callback
            fails, the remaining callbacks still run, and the first failure is raised
            before any group is destroyed or module state is cleared. Group destruction
            attempts all registered groups before reporting the first failure.
    """
    callbacks = _MODEL_PARALLEL_TEARDOWN_CALLBACKS
    for validate in reversed(callbacks[TeardownStage.VALIDATE]):
        validate()

    # Release cached resources while their process groups still exist. Run every
    # callback even if one fails: some releases rendezvous with peer ranks, which run
    # all of them.
    first_error = None
    for stage in (
        TeardownStage.RELEASE_COMMUNICATION,
        TeardownStage.RELEASE_CUDA_GRAPHS,
        TeardownStage.RESET_STATE,
    ):
        for release in reversed(callbacks[stage]):
            try:
                release()
            except Exception as error:
                logger.warning("Failed to release a model-parallel resource.", exc_info=True)
                if first_error is None:
                    first_error = error
    # A resource that failed to release may still use its communicator, so destroying
    # the group could wait forever. Keep the groups and this module's state.
    if first_error is not None:
        raise first_error

    # DTensor's sharding cache compares meshes by layout, not process-group identity.
    # A later initialization with the same layout would reuse specs naming dead groups.
    _clear_dtensor_sharding_cache()

    global _MODEL_PARALLEL_GROUP
    _MODEL_PARALLEL_GROUP = None

    global _MODEL_PARALLEL_GLOBAL_RANKS
    _MODEL_PARALLEL_GLOBAL_RANKS = None

    global _TENSOR_MODEL_PARALLEL_GROUP
    _TENSOR_MODEL_PARALLEL_GROUP = None

    global _TENSOR_MODEL_PARALLEL_GLOBAL_RANKS
    _TENSOR_MODEL_PARALLEL_GLOBAL_RANKS = None

    global _GTP_WEIGHT_REMAT_GROUP
    _GTP_WEIGHT_REMAT_GROUP = None

    global _GTP_WEIGHT_REMAT_GLOBAL_RANKS
    _GTP_WEIGHT_REMAT_GLOBAL_RANKS = None
    global _WEIGHT_REPLICA_RANK_SETS
    _WEIGHT_REPLICA_RANK_SETS = None

    global _PIPELINE_MODEL_PARALLEL_GROUP
    _PIPELINE_MODEL_PARALLEL_GROUP = None

    global _PIPELINE_GLOBAL_RANKS
    _PIPELINE_GLOBAL_RANKS = None

    global _DATA_PARALLEL_GROUP
    _DATA_PARALLEL_GROUP = None

    global _DATA_PARALLEL_GLOBAL_RANKS
    _DATA_PARALLEL_GLOBAL_RANKS = None

    global _DATA_PARALLEL_GROUP_WITH_GTP_REMAT
    _DATA_PARALLEL_GROUP_WITH_GTP_REMAT = None

    global _DATA_PARALLEL_GROUP_WITH_CP
    _DATA_PARALLEL_GROUP_WITH_CP = None

    global _DATA_PARALLEL_GLOBAL_RANKS_WITH_CP
    _DATA_PARALLEL_GLOBAL_RANKS_WITH_CP = None

    global _DATA_PARALLEL_GROUP_WITH_CP_WITH_GTP_REMAT
    _DATA_PARALLEL_GROUP_WITH_CP_WITH_GTP_REMAT = None

    global _INTRA_PARTIAL_DATA_PARALLEL_GROUP_WITH_CP_WITH_GTP_REMAT
    _INTRA_PARTIAL_DATA_PARALLEL_GROUP_WITH_CP_WITH_GTP_REMAT = None

    global _INTRA_PARTIAL_DATA_PARALLEL_GROUP_WITH_CP
    _INTRA_PARTIAL_DATA_PARALLEL_GROUP_WITH_CP = None

    global _INTRA_PARTIAL_DATA_PARALLEL_GROUP_WITH_CP_GLOO
    _INTRA_PARTIAL_DATA_PARALLEL_GROUP_WITH_CP_GLOO = None

    global _HIERARCHICAL_CONTEXT_PARALLEL_GROUPS
    _HIERARCHICAL_CONTEXT_PARALLEL_GROUPS = None

    global _CONTEXT_PARALLEL_GROUP
    _CONTEXT_PARALLEL_GROUP = None

    global _CONTEXT_PARALLEL_GLOBAL_RANKS
    _CONTEXT_PARALLEL_GLOBAL_RANKS = None

    global _DYNAMIC_DP_CP_GROUPS
    _DYNAMIC_DP_CP_GROUPS = {}

    global _DYNAMIC_TENSOR_DATA_CONTEXT_PARALLEL_GROUPS
    _DYNAMIC_TENSOR_DATA_CONTEXT_PARALLEL_GROUPS = {}

    global _EMBEDDING_GROUP
    _EMBEDDING_GROUP = None

    global _EMBEDDING_GLOBAL_RANKS
    _EMBEDDING_GLOBAL_RANKS = None

    global _POSITION_EMBEDDING_GROUP
    _POSITION_EMBEDDING_GROUP = None

    global _POSITION_EMBEDDING_GLOBAL_RANKS
    _POSITION_EMBEDDING_GLOBAL_RANKS = None

    global _TENSOR_AND_DATA_PARALLEL_GROUP
    _TENSOR_AND_DATA_PARALLEL_GROUP = None

    global _TENSOR_AND_DATA_PARALLEL_GROUP_WITH_CP
    _TENSOR_AND_DATA_PARALLEL_GROUP_WITH_CP = None

    global _TENSOR_AND_CONTEXT_PARALLEL_GROUP
    _TENSOR_AND_CONTEXT_PARALLEL_GROUP = None

    global _VIRTUAL_PIPELINE_MODEL_PARALLEL_RANK
    _VIRTUAL_PIPELINE_MODEL_PARALLEL_RANK = None

    global _VIRTUAL_PIPELINE_MODEL_PARALLEL_WORLD_SIZE
    _VIRTUAL_PIPELINE_MODEL_PARALLEL_WORLD_SIZE = None

    global _MPU_TENSOR_MODEL_PARALLEL_WORLD_SIZE
    _MPU_TENSOR_MODEL_PARALLEL_WORLD_SIZE = None

    global _MPU_PIPELINE_MODEL_PARALLEL_WORLD_SIZE
    _MPU_PIPELINE_MODEL_PARALLEL_WORLD_SIZE = None

    global _MPU_TENSOR_MODEL_PARALLEL_RANK
    _MPU_TENSOR_MODEL_PARALLEL_RANK = None

    global _MPU_PIPELINE_MODEL_PARALLEL_RANK
    _MPU_PIPELINE_MODEL_PARALLEL_RANK = None

    _destroy_global_memory_buffer()

    global _DATA_PARALLEL_GROUP_GLOO
    _DATA_PARALLEL_GROUP_GLOO = None

    global _DATA_PARALLEL_GROUP_WITH_CP_GLOO
    _DATA_PARALLEL_GROUP_WITH_CP_GLOO = None

    # Destroy parallel state related to expert parallelism.
    global _EXPERT_GTP_WEIGHT_REMAT_GROUP
    _EXPERT_GTP_WEIGHT_REMAT_GROUP = None

    global _EXPERT_GTP_WEIGHT_REMAT_GLOBAL_RANKS
    _EXPERT_GTP_WEIGHT_REMAT_GLOBAL_RANKS = None

    global _EXPERT_MODEL_PARALLEL_GROUP
    _EXPERT_MODEL_PARALLEL_GROUP = None

    global _EXPERT_MODEL_PARALLEL_RANKS
    _EXPERT_MODEL_PARALLEL_RANKS = None

    global _MPU_EXPERT_MODEL_PARALLEL_WORLD_SIZE
    _MPU_EXPERT_MODEL_PARALLEL_WORLD_SIZE = None

    global _MPU_EXPERT_MODEL_PARALLEL_RANK
    _MPU_EXPERT_MODEL_PARALLEL_RANK = None

    global _EXPERT_TENSOR_PARALLEL_GROUP
    _EXPERT_TENSOR_PARALLEL_GROUP = None

    global _MPU_EXPERT_TENSOR_PARALLEL_WORLD_SIZE
    _MPU_EXPERT_TENSOR_PARALLEL_WORLD_SIZE = None

    global _MPU_EXPERT_TENSOR_PARALLEL_RANK
    _MPU_EXPERT_TENSOR_PARALLEL_RANK = None

    global _EXPERT_TENSOR_AND_MODEL_PARALLEL_GROUP
    _EXPERT_TENSOR_AND_MODEL_PARALLEL_GROUP = None

    global _EXPERT_TENSOR_MODEL_PIPELINE_PARALLEL_GROUP
    _EXPERT_TENSOR_MODEL_PIPELINE_PARALLEL_GROUP = None

    global _EXPERT_TENSOR_MODEL_PIPELINE_PARALLEL_GROUP_WITH_EGTP
    _EXPERT_TENSOR_MODEL_PIPELINE_PARALLEL_GROUP_WITH_EGTP = None

    global _EXPERT_DATA_PARALLEL_GROUP
    _EXPERT_DATA_PARALLEL_GROUP = None

    global _EXPERT_DATA_PARALLEL_GROUP_WITH_GTP_REMAT
    _EXPERT_DATA_PARALLEL_GROUP_WITH_GTP_REMAT = None

    global _INTRA_PARTIAL_EXPERT_DATA_PARALLEL_GROUP_WITH_GTP_REMAT
    _INTRA_PARTIAL_EXPERT_DATA_PARALLEL_GROUP_WITH_GTP_REMAT = None

    global _EXPERT_DATA_PARALLEL_GROUP_GLOO
    _EXPERT_DATA_PARALLEL_GROUP_GLOO = None

    global _INTRA_PARTIAL_EXPERT_DATA_PARALLEL_GROUP
    _INTRA_PARTIAL_EXPERT_DATA_PARALLEL_GROUP = None

    global _INTRA_PARTIAL_EXPERT_DATA_PARALLEL_GROUP_GLOO
    _INTRA_PARTIAL_EXPERT_DATA_PARALLEL_GROUP_GLOO = None

    global _INTER_PARTIAL_EXPERT_DATA_PARALLEL_GROUP
    _INTER_PARTIAL_EXPERT_DATA_PARALLEL_GROUP = None
    # End of expert parallelism destroy.

    global _INTER_PARTIAL_DATA_PARALLEL_GROUP_WITH_CP
    _INTER_PARTIAL_DATA_PARALLEL_GROUP_WITH_CP = None

    global _INTRA_DISTRIBUTED_OPTIMIZER_INSTANCE_GROUP
    _INTRA_DISTRIBUTED_OPTIMIZER_INSTANCE_GROUP = None

    global _REGISTERED_PROCESS_GROUPS
    _REGISTERED_PROCESS_GROUPS = None

    SymmetricMemoryManager.destroy()

    # Destroy the tracked process groups last, after every cache above has released the
    # resources it held on their communicators.
    _destroy_created_process_groups()
