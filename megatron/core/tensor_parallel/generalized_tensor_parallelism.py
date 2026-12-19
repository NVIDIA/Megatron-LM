# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Generalized Tensor Parallelism (GTP).

GTP factors the weight-parallel domain into ``TP x GTP_remat`` (two orthogonal
sub-axes). A weight is sharded ``1/(TP * GTP_remat)`` along its partition dim:

* The ``TP`` slice stays sharded through the GEMM — ordinary tensor parallelism;
  the output is TP-sharded and reduced/gathered as usual.
* The ``GTP_remat`` slice is *rematerialized* just before the GEMM: only the
  ``gtp_remat`` sub-group async all-gathers its part, so each rank's GEMM sees
  the full TP slice. This trades extra all-gather traffic for ``1/GTP_remat``
  lower weight (and optimizer/grad) memory — ZeRO-3-on-the-weight on top of TP.

``GTP_remat`` (the rematerialization sub-axis) has degree ``gtp_weight_remat_size``,
derived from ``--tensor-parallel-num-weight-shards``.

Weights are grouped into prefetch chains. A chain gathers its weights into a small set of
reusable buffers and issues each gather ahead of the use that reads it (see _PrefetchChain).
Quantized AG (FP8 / MXFP8 / NVFP4) composes with the sharding
for compounding bandwidth reduction.

See ``docs/api-guide/core/generalized_tensor_parallel.md`` for design and usage.
"""

from __future__ import annotations

import logging
import math
import re
from collections import Counter, defaultdict
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Dict, Iterable, List, NamedTuple, Optional

import torch
from packaging.version import Version

from megatron.core.activation_policy.recompute.checkpointing import is_activation_recomputing
from megatron.core.parallel_state import TeardownStage, register_model_parallel_teardown
from megatron.core.tensor_parallel.gtp_cuda_graphs import (
    allocate_graph_wgrad_rings,
    clear_graph_wgrad_rings,
    cuda_graph_pool_allocation,
    register_capture_comm,
    register_capture_params_to_ensure_ready,
    register_capture_wgrad_finalize,
    register_capture_wgrad_ring_slot,
    set_cuda_graph_mempool,
)
from megatron.core.tensor_parallel.gtp_eager_wgrad import (
    EagerWgradRingSlot,
    bind_eager_wgrad_ring_slot,
    clear_eager_wgrad_rings,
)
from megatron.core.tensor_parallel.gtp_symmetric_memory import (
    gtp_symm_pool_ctx,
    register_external_pool,
    symmetric_wgrad_pool,
    uses_gtp_symm_pool,
)
from megatron.core.tensor_parallel.gtp_wgrad_accumulation import WgradAccumulationWindow
from megatron.core.utils import (
    ensure_params_ready,
    is_te_min_version,
    log_single_rank,
    resolve_gtp_pad_for_alignment,
)

logger = logging.getLogger(__name__)

_GTP_TE_MIN_VERSION = Version("2.19.0.dev0")

try:
    import transformer_engine as te  # noqa: F401

    _te_version = Version(te.__version__)
    if _te_version < _GTP_TE_MIN_VERSION:
        raise ImportError(
            f"megatron.core.tensor_parallel.gtp_api requires TransformerEngine "
            f">= {_GTP_TE_MIN_VERSION} (found {_te_version})."
        )

    from transformer_engine.pytorch.constants import (
        MXFP8_BLOCK_SCALING_SIZE,
        NVFP4_BLOCK_SCALING_SIZE,
    )
    from transformer_engine.pytorch.distributed import (
        _NVFP4AllGatherAsyncHandle,
        gather_along_first_dim,
        in_fp8_activation_recompute_phase,
        reduce_scatter_along_first_dim,
    )
    from transformer_engine.pytorch.quantized_tensor import QuantizedTensor
    from transformer_engine.pytorch.tensor import MXFP8TensorStorage, NVFP4TensorStorage
    from transformer_engine.pytorch.tensor.mxfp8_tensor import MXFP8Quantizer
    from transformer_engine.pytorch.utils import (
        nvtx_range_pop,
        nvtx_range_push,
        round_up_to_nearest_multiple,
    )

    HAVE_TE = True
except (ImportError, ModuleNotFoundError):
    # TE unavailable/too old -> stub the TE-backed names so this module still imports,
    # and flag GTP unusable via HAVE_TE (gtp_api.py surfaces this as HAVE_GTP=False). No
    # GTP path runs without TE. The `annotations` future-import keeps the lone
    # module-level TE reference (a dataclass field annotation) from being evaluated.
    from unittest.mock import MagicMock

    te = MagicMock()
    MXFP8_BLOCK_SCALING_SIZE = NVFP4_BLOCK_SCALING_SIZE = None
    _NVFP4AllGatherAsyncHandle = MagicMock()
    gather_along_first_dim = reduce_scatter_along_first_dim = MagicMock()
    in_fp8_activation_recompute_phase = MagicMock()
    QuantizedTensor = MagicMock()
    MXFP8TensorStorage = NVFP4TensorStorage = MagicMock()
    MXFP8Quantizer = MagicMock()
    nvtx_range_pop = nvtx_range_push = round_up_to_nearest_multiple = MagicMock()
    HAVE_TE = False


def in_activation_recompute_phase() -> bool:
    """Recognize activation replay through either the MCore or TE checkpoint path.

    MCore's marker covers native checkpointing and CheckpointWithoutOutput(fp8=None),
    which do not enter TE's recompute context. It also preserves outer replay across
    nested checkpoint contexts.

    TE's in_fp8_activation_recompute_phase is set for BF16 replay too, despite its name;
    is_fp8_activation_recompute_enabled is the FP8-gated helper. Keep the TE flag for
    checkpoints invoked directly through TE.
    """
    return is_activation_recomputing() or in_fp8_activation_recompute_phase()


class GTPChain(str, Enum):
    """Default prefetch chain identifiers of a GTPShardedParam.

    GRAPHED   — fwd/bwd captured by a CUDA graph (MLM _CudaGraphRunner).
    UNGRAPHED — fwd/bwd runs eagerly.

    A chain schedules and buffers its own gathers only. See _classify_param_chain for the
    GRAPHED/UNGRAPHED rule.
    """

    GRAPHED = "GTP_graphed"
    UNGRAPHED = "GTP_ungraphed"


# One-block-ahead prefetch for routed grouped experts (see docs §3.4 "Grouped-expert chains"):
#   - own chain per weight role -> the next use on the chain is the SAME role of the NEXT MoE
#     block, so each all-gather gets a whole block of runway instead of one GEMM;
#   - fc1/fc2 stay SEPARATE (merging leaves fc2 a GEMM behind) but share ONE stream via
#     _stream_key, so their gathers serialize instead of splitting bandwidth;
#   - the "_graphed"/"_ungraphed" suffix keeps captured and eager ops off the same stream.
_GTP_REMAT_GROUPED_PREFIX = "GTP_remat_grouped_"
_GTP_REMAT_GROUPED_FC1 = f"{_GTP_REMAT_GROUPED_PREFIX}fc1"
_GTP_REMAT_GROUPED_FC2 = f"{_GTP_REMAT_GROUPED_PREFIX}fc2"


@dataclass(frozen=True)
class _PrefetchChainMetadata:
    """Runtime metadata; a logical chain does not own a communication stream."""

    grouped: bool
    graphed: bool
    group_id: Optional[int] = None
    depth: int = 1  # gathers in flight ahead of the current use (see _build_plan)


_DEFAULT_PREFETCH_CHAIN_METADATA = {
    GTPChain.GRAPHED.value: _PrefetchChainMetadata(grouped=False, graphed=True),
    GTPChain.UNGRAPHED.value: _PrefetchChainMetadata(grouped=False, graphed=False),
    **{
        f"{role}_{'graphed' if graphed else 'ungraphed'}": _PrefetchChainMetadata(
            grouped=True, graphed=graphed
        )
        for role in (_GTP_REMAT_GROUPED_FC1, _GTP_REMAT_GROUPED_FC2)
        for graphed in (False, True)
    },
}
_PREFETCH_CHAIN_METADATA: Dict[str, _PrefetchChainMetadata] = (
    _DEFAULT_PREFETCH_CHAIN_METADATA.copy()
)


def register_prefetch_chain(name: str, weights: Iterable[torch.Tensor], depth: int = 1) -> None:
    """Assign GTP-sharded weights to a named prefetch chain before runtime initialization.

    Call after GTP wrapping (and any parameter-replacing wrappers), before
    ``classify_gtp_remat_chains`` and the first forward. Registration selects membership,
    not execution order: the chain learns the order of its uses at runtime. It does
    not enable sharding, change collective grouping, or allocate a communication stream.
    Model initialization registers default chains for weights without an override.

    Args:
        name: Logical chain name, containing letters, digits, underscores, dots or hyphens.
        weights: GTP-sharded weights. For a grouped projection, pass its leading weight
            (``weight0``); all local-expert weights in its existing ``weight_list`` are
            assigned together. Passing the complete group is also supported. An empty
            selection is a no-op, e.g. when an optional sharding policy is disabled.
        depth: How many gathers the chain keeps in flight ahead of the current use.
            1 issues each gather at the previous gather's use; a larger depth gives each
            gather more compute to hide behind, at the cost of up to ``depth`` more gather
            buffers per weight shape.

    Raises:
        ValueError: Invalid name or depth, conflicting membership, mixed dense/grouped weights,
            different process groups, or an incomplete grouped projection.
        TypeError: A supplied weight is not GTP-sharded.
        RuntimeError: Classification or warmup has already started for a selected weight.

    All ranks must register the same logical schedule. Registered chains inherit the
    existing CUDA-graph scope classification and are split at captured/eager boundaries.
    Dense chains share the default dense streams; grouped chains share the expert streams,
    each still keyed by process group and capture state. Registration is not a new
    operator integration: consumers must already implement the DistributedWeight protocol.
    """
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_.-]+", name):
        raise ValueError("Prefetch chain name must contain only letters, digits, '_', '.' or '-'")
    if not isinstance(depth, int) or depth < 1:
        raise ValueError(f"Prefetch depth must be a positive integer, got {depth!r}")
    chain_members = {}
    for weight in weights:
        if not is_gtp_param(weight):
            raise TypeError("Prefetch chains accept only already GTP-sharded weights")
        chain_members[id(weight)] = weight
    # A grouped projection is one consumer. Never split its local-expert collective.
    for weight in tuple(chain_members.values()):
        if weight.weight_list is not None:
            for member in weight.weight_list:
                chain_members[id(member)] = member
    grouped_member_ids = {
        id(member)
        for weight in chain_members.values()
        if weight.weight_list is not None
        for member in weight.weight_list
    }
    kinds = set()
    groups = set()
    for weight in chain_members.values():
        if weight.is_routed_expert and id(weight) not in grouped_member_ids:
            raise ValueError("Register a grouped projection through its leading weight (weight0)")
        if getattr(weight, "_gtp_chain_classified", False) or _is_chain_member(weight):
            raise RuntimeError("Register prefetch chains before classification and warmup")
        previous = getattr(weight, "_gtp_prefetch_chain_name", name)
        if previous != name:
            raise ValueError(f"Weight already belongs to prefetch chain {previous!r}")
        kinds.add(weight.is_routed_expert)
        groups.add(id(weight.group))
    if len(kinds) > 1 or len(groups) > 1:
        raise ValueError("A prefetch chain must have one weight kind and one process group")
    # Validate the entire request before mutating parameters.
    for weight in chain_members.values():
        weight._gtp_prefetch_chain_name = name
        weight._gtp_prefetch_depth = depth


def _registered_chain_id(param, default_chain: str) -> str:
    """Resolve explicit membership while retaining the default capture boundary."""
    name = getattr(param, "_gtp_prefetch_chain_name", None)
    if name is None:
        return default_chain
    graphed = _chain_is_graphed(default_chain)
    chain_id = f"GTP_registered_{name}_{_graphness_suffix(graphed)}"
    metadata = _PrefetchChainMetadata(
        param.is_routed_expert, graphed, id(param.group), param._gtp_prefetch_depth
    )
    previous = _PREFETCH_CHAIN_METADATA.get(chain_id)
    if previous is not None and previous != metadata:
        raise ValueError(f"Prefetch chain {name!r} mixes weight kinds, process groups or depths")
    _PREFETCH_CHAIN_METADATA[chain_id] = metadata
    return chain_id


def get_graphed_chain_ids() -> tuple[str, ...]:
    """Return the currently classified captured chain IDs for diagnostics."""
    return tuple(name for name, metadata in _PREFETCH_CHAIN_METADATA.items() if metadata.graphed)


def _graphness_suffix(graphed: bool) -> str:
    """Chain-id suffix encoding the CUDA-graph capture axis."""
    return "graphed" if graphed else "ungraphed"


def _chain_is_grouped(chain_id: str) -> bool:
    """Read whether a known chain uses grouped-expert scheduling from its metadata."""
    return _PREFETCH_CHAIN_METADATA[chain_id].grouped


def _chain_is_graphed(chain_id: str) -> bool:
    """Read whether a known chain is CUDA-graph-captured from its metadata."""
    return _PREFETCH_CHAIN_METADATA[chain_id].graphed


# Active cuda_graph config, set by the integrator via set_cuda_graph_modules() before
# classify_gtp_chains(); consumed by _classify_param_chain.
_CUDA_GRAPH_MODULES: Optional[set] = None  # scope tags, e.g. {"mamba","attn","moe_router"}
_MOE_SHARED_EXPERT_OVERLAP: bool = False  # overlapped shared_experts can't be captured -> UNGRAPHED
_FULL_ITERATION: bool = False  # whole step in one graph -> every param GRAPHED
# Empty cuda_graph_modules under per-layer CG = "graph every layer" == all tags present.
_ALL_LAYER_SCOPE_TAGS = frozenset({"mamba", "attn", "moe", "moe_router"})


def set_cuda_graph_modules(
    scope, moe_shared_expert_overlap: bool = False, cuda_graph_impl: str = "none"
):
    """Record the active cuda_graph config for GTP chain classification.

    Called by MLM at init, before classify_gtp_chains(). ``cuda_graph_impl``
    disambiguates the empty-``scope`` cases:
      - "none"           -> CG disabled; all params UNGRAPHED.
      - "full_iteration" -> whole step in one graph; all params GRAPHED.
      - "local"/"transformer_engine" + empty scope -> graph every layer.
    """
    global _CUDA_GRAPH_MODULES, _MOE_SHARED_EXPERT_OVERLAP, _FULL_ITERATION
    _MOE_SHARED_EXPERT_OVERLAP = bool(moe_shared_expert_overlap)
    _FULL_ITERATION = cuda_graph_impl == "full_iteration"
    if _FULL_ITERATION:
        _CUDA_GRAPH_MODULES = None  # scope unused
    elif cuda_graph_impl != "none" and not scope:
        _CUDA_GRAPH_MODULES = set(_ALL_LAYER_SCOPE_TAGS)  # graph every layer
    else:
        _CUDA_GRAPH_MODULES = set(scope) if scope else None


def _classify_param_chain(param_name: str) -> str:
    """Map a GTPShardedParam name + active cuda_graph config to its chain id (a string).

    Full-iteration -> GRAPHED. Otherwise embedding/output_layer are UNGRAPHED, and
    each layer kind (mixer, attention, shared experts) is GRAPHED iff its scope tag is in
    cuda_graph_modules. Routed grouped experts (``.mlp.experts.``) are special-cased FIRST:
    fc1/fc2 each go to their own homogeneous grouped chain (see ``_GTP_REMAT_GROUPED_FC1``), with
    graphness following the same "moe" scope rule.
    """
    n = param_name
    G = GTPChain.GRAPHED.value
    U = GTPChain.UNGRAPHED.value

    # Routed grouped experts: own homogeneous chain per weight-role (fc1/fc2) for one-block-ahead
    # prefetch. Checked BEFORE the generic rules (".mlp.shared_experts." is a distinct substring, so
    # shared experts never fall in here).
    if ".mlp.experts." in n:
        graphed = _FULL_ITERATION or bool(_CUDA_GRAPH_MODULES and "moe" in _CUDA_GRAPH_MODULES)
        suffix = _graphness_suffix(graphed)
        if ".linear_fc1." in n:
            return f"{_GTP_REMAT_GROUPED_FC1}_{suffix}"
        if ".linear_fc2." in n:
            return f"{_GTP_REMAT_GROUPED_FC2}_{suffix}"
        # Unknown grouped role (e.g. single fused weight): keep it in the general chain.
        return G if graphed else U

    if _FULL_ITERATION:
        return G

    # embedding/output_layer live outside any per-layer CG runner.
    if "embedding" in n or "output_layer" in n:
        return U

    scope = _CUDA_GRAPH_MODULES
    if not scope:  # CG disabled
        return U

    # MoE latent projections.
    if ".mlp.fc1_latent_proj." in n or ".mlp.fc2_latent_proj." in n:
        return G if "moe_router" in scope else U

    if ".mlp.shared_experts." in n:
        if _MOE_SHARED_EXPERT_OVERLAP:
            return U
        return G if ("moe" in scope or "moe_router" in scope) else U

    if ".self_attention." in n or ".cross_attention." in n:
        return G if "attn" in scope else U

    if ".mixer." in n:
        return G if "mamba" in scope else U

    return U


def classify_gtp_chains(model) -> None:
    """Walk model.named_parameters() and set chain_id on every GTPShardedParam.

    Call once at init, AFTER set_cuda_graph_modules() and BEFORE the first fwd of any
    graphed param. Raises if a param that already had a use on one chain would move to another
    (its gather buffers and position belong to the old chain).
    """
    conflicts = []
    for name, param in model.named_parameters():
        if not is_gtp_param(param):
            continue
        target = _registered_chain_id(param, _classify_param_chain(name))
        if _is_chain_member(param) and param.chain_id != target:
            conflicts.append((name, param.chain_id, target))
            continue
        param.chain_id = target
        param._gtp_chain_classified = True

        if _FULL_ITERATION and not _is_chain_member(param):
            # All producers and consumers belong to one graph. Internal events expose
            # their ordering to graph-pool reuse; partial graphs need external handoffs.
            param.rs_event = torch.cuda.Event()
    if conflicts:
        raise RuntimeError(
            "classify_gtp_chains: the following params already had uses on a chain other "
            "than the one the classifier would assign. Move classification "
            "earlier in init. Conflicts: "
            + ", ".join(f"{n}: {old!r}->{new!r}" for n, old, new in conflicts[:3])
            + ("..." if len(conflicts) > 3 else "")
        )


# Global reduce-scatter buffer cache (persists across clear(), released at model-parallel teardown).
_GTP_CACHE = None
_GTP_PARAMS = []

# Global set of GTPShardedParam with an in-flight async wgrad reduce-scatter.
_inflight_comm_params: set = set()
_AG_STREAMS: Dict[str, torch.cuda.Stream] = {}
_RS_STREAMS: Dict[str, torch.cuda.Stream] = {}


# Wgrad input buffer pool, keyed by (shape, dtype). UNGRAPHED-only: GRAPHED
# wgrad bufs need address stability for CG replay and are not pool-recycled.
_wgrad_buf_pool: Dict[tuple, list] = {}


def _alloc_symmetric_wgrad_buffer(weight, dtype, device) -> torch.Tensor:
    """Padded send buffer from the registered recycling pool, pad tail zeroed (the RS
    sends the whole buffer, and a recycled buffer may hold stale rows)."""
    buf = symmetric_wgrad_pool.alloc(weight._unsharded_shape_padded, dtype, device, weight.group)
    if weight.pad_length:
        buf[weight._unsharded_shape[0] :].zero_()
    return buf


def _wgrad_pool_get(shape: tuple, dtype: torch.dtype, device) -> torch.Tensor:
    """Allocate wgrad scratch: from the eager pool outside capture, from the graph pool inside.

    The decision keys on the capture state of the current stream rather than on the chain's
    classification, because that is what determines where the storage lives:

    * Capturing (full-iteration or partial CUDA graph): ``torch.empty`` lands in the graph's
      private pool and the captured kernels keep that address for every replay. The eager pool
      is neither read (an eager buffer baked into a graph would later be overwritten by eager
      reuse) nor written (the buffer is left untagged, so ``_wgrad_pool_put`` ignores it).
    * Not capturing (eager execution, including the warmup passes before capture): pop a
      cached buffer of this (shape, dtype) if there is one, waiting on its reuse event, else
      allocate; tag it so ``_wgrad_pool_put`` may return it. Whether it does return is decided
      at release by the chain: UNGRAPHED chains recycle it, GRAPHED chains drop it after
      ``record_stream`` (see ``_release_wgrad_scratch``).
    """
    capturing = torch.cuda.is_current_stream_capturing()
    # Graph region: never borrow eager storage.
    pool = None if capturing else _wgrad_buf_pool.get((shape, dtype))
    if pool:
        buf = pool.pop()
        ready_event = getattr(buf, "_gtp_wgrad_reuse_event", None)
        if ready_event is not None:
            torch.cuda.current_stream(device=device).wait_event(ready_event)
    else:
        buf = torch.empty(shape, dtype=dtype, device=device, requires_grad=False)
    # Only eager allocations may be recycled; graph-pool storage never enters the eager cache.
    buf._from_gtp_wgrad_pool = not capturing
    return buf


# Weights with active forward/backward counts. The fence resets even early-flushed windows.
_GTP_PENDING_WGRAD_ACCUM: set = set()

# In-flight async wgrad reduce-scatters, not yet added into main_grad, in issue order, one queue
# per chain (keyed by chain_id): an RS issued on a chain drains the ones issued before it (lag 1).
_INFLIGHT_WGRAD_RS: Dict[str, List["GTPShardedParam"]] = defaultdict(list)
# The output layer's accumulated RS: collected at the fence, or drained by that weight's next RS.
_INFLIGHT_WGRAD_RS_AT_FENCE: List["GTPShardedParam"] = []


def _drain_wgrad_reduce_scatters(
    queue: List["GTPShardedParam"], through: Optional["GTPShardedParam"] = None
) -> None:
    """Finalize ``queue``'s reduce-scatters in issue order: all, or up to and including ``through``
    (nothing if it is not queued). See GTPShardedParam._finalize_pending_wgrad_rs.
    """
    if through is not None and not any(param is through for param in queue):
        return
    while queue:
        param = queue.pop(0)
        param._finalize_pending_wgrad_rs()
        if param is through:
            return


def inflight_wgrad_reduce_scatter_weights() -> List["GTPShardedParam"]:
    """Every weight shard whose async reduce-scatter is not yet added into its main_grad."""
    return [
        w
        for queue in [*_INFLIGHT_WGRAD_RS.values(), _INFLIGHT_WGRAD_RS_AT_FENCE]
        for param in queue
        for w in param._weights
    ]


def _collect_inflight_wgrad_reduce_scatters() -> None:
    """Add a still-running reduce-scatter's result into main_grad.

    wait_async_comms() only waits for it, never adds it, so without this the gradient is lost.
    """
    for queue in [*_INFLIGHT_WGRAD_RS.values(), _INFLIGHT_WGRAD_RS_AT_FENCE]:
        _drain_wgrad_reduce_scatters(queue)


def _finalize_wgrad_accumulation() -> None:
    """Flush outstanding contributions and forget this accumulation window's counts."""
    for param in list(_GTP_PENDING_WGRAD_ACCUM):
        param.flush_accumulated_wgrad()  # no-op if the final consume already flushed
        param._wgrad_accum_window.reset()
    _GTP_PENDING_WGRAD_ACCUM.clear()


def finalize_gtp_forward_counts(model) -> None:
    """Seal forward counts so the final output-head backward can launch reduce-scatter.

    Call once after the last forward and before its backward; at most one backward per forward.
    The final GTP fence remains required; omitting this call defers reduction to that fence.
    """
    models = model if isinstance(model, list) else [model]
    for model_module in models:
        for param in model_module.parameters():
            if is_gtp_param(param) and param._can_accumulate_wgrad():
                param._wgrad_accum_window.finish_forward()
                _GTP_PENDING_WGRAD_ACCUM.add(param)


def _wgrad_pool_put(buf: torch.Tensor, ready_event=None):
    """Return a pool-owned buffer for reuse (no-op for untagged buffers; see
    _wgrad_pool_get). Pass a recorded event if prior use may still be in flight."""
    if not getattr(buf, "_from_gtp_wgrad_pool", False):
        return
    buf._gtp_wgrad_reuse_event = ready_event
    key = (tuple(buf.shape), buf.dtype)
    if key not in _wgrad_buf_pool:
        _wgrad_buf_pool[key] = []
    _wgrad_buf_pool[key].append(buf)


class _GTPCompositeWorkHandle:
    """Waits on several collective handles as one, so GTPShardHandle still sees one handle."""

    def __init__(self, handles):
        self.handles = [h for h in handles if h is not None]

    def wait(self):
        """Wait on every underlying handle, in issue order."""
        for handle in self.handles:
            handle.wait()


def _stream_key(chain_id: str, group) -> tuple:
    """Key for the per-(chain, group) AG/RS stream dicts.

    Partitioned on two axes: chain_id (captured GRAPHED vs eager UNGRAPHED ops must not
    share a stream) and group (independent NCCL, e.g. GTP_remat vs EGTP_remat, no serialization).

    By default, grouped fc1/fc2 chains on the same group share one stream, so their gathers
    serialize instead of splitting bandwidth: drop the role, keep the capture suffix.
    """
    metadata = _PREFETCH_CHAIN_METADATA[chain_id]
    if metadata.grouped:
        chain_id = _GTP_REMAT_GROUPED_PREFIX + _graphness_suffix(metadata.graphed)
    else:
        chain_id = GTPChain.GRAPHED.value if metadata.graphed else GTPChain.UNGRAPHED.value
    return (chain_id, id(group) if group is not None else 0)


def get_ag_stream(chain_id: str = GTPChain.GRAPHED.value, group=None) -> torch.cuda.Stream:
    """Return the GTP all-gather stream for (chain_id, group). See _stream_key."""
    key = _stream_key(chain_id, group)
    if key not in _AG_STREAMS:
        # Preserve communication priority when collectives dispatch directly on this stream.
        _AG_STREAMS[key] = torch.cuda.Stream(priority=torch.cuda.Stream.priority_range()[1])
    return _AG_STREAMS[key]


def get_rs_stream(chain_id: str = GTPChain.GRAPHED.value, group=None) -> torch.cuda.Stream:
    """Return the GTP reduce-scatter stream for (chain_id, group). See _stream_key."""
    key = _stream_key(chain_id, group)
    if key not in _RS_STREAMS:
        # Preserve communication priority when collectives dispatch directly on this stream.
        _RS_STREAMS[key] = torch.cuda.Stream(priority=torch.cuda.Stream.priority_range()[1])
    return _RS_STREAMS[key]


def initialize_graph_wgrad_rings() -> None:
    """Allocate persistent wgrad inputs before local CUDA-graph capture."""
    allocate_graph_wgrad_rings(
        _GTP_PARAMS,
        full_iteration=_FULL_ITERATION,
        async_reduction=GTP_CONFIG.async_reduction,
        ring_size=GTP_CONFIG.graph_wgrad_ring_size,
        chain_is_graphed=_chain_is_graphed,
        is_chain_head=_is_chain_head,
        stream_key=_stream_key,
    )


def wait_for_gtp_grad_reduction_on_current_stream() -> None:
    """Fence the current stream against all GTP backward grad work before the DP gradient sync.

    Drains the eager AG/RS side streams, then — outside CUDA-graph capture — waits on each CG
    runner's replay stream (its tail = captured Phase 2 main_grad.add_). Under whole-step capture
    there are no per-layer runners, so that second wait is skipped. No-op when GTP is inactive.

    It also ends GTP's gather iteration: every in-flight reduce-scatter is added into main_grad, the
    gather buffers' contents are forgotten and the recorded prefetch plans are built. Shards may
    therefore change only after it (finalize_model_grads calls it before the optimizer step).
    """
    # Before wait_async_comms(), which waits without adding; also while capturing, or an in-flight
    # RS would be lost. The adds run on this stream, so they precede any DP collective that their
    # grad-ready dispatches.
    _collect_inflight_wgrad_reduce_scatters()
    wait_async_comms()
    cur = torch.cuda.current_stream()
    # Join the async AG/RS side streams for both the eager and CUDA-graph capture paths.
    for s in _AG_STREAMS.values():
        cur.wait_stream(s)
    for s in _RS_STREAMS.values():
        cur.wait_stream(s)
    # The optimizer changes the shards next: no gather buffer holds a current weight after this.
    _end_gather_iteration()
    # AFTER the joins: this fires grad-ready, which can dispatch a DP collective that would
    # race peers' main_grad.add_ still queued on rs_stream.
    if not torch.cuda.is_current_stream_capturing():
        _finalize_wgrad_accumulation()
    # The per-layer CG runner replay streams exist only in the eager / per-layer-CG path; under
    # whole-step capture there are no runners, so stop here while capturing.
    if torch.cuda.is_current_stream_capturing():
        return
    # Local import: cuda_graphs imports this module, so a module-level import would be circular.
    from megatron.core.transformer.cuda_graphs import get_gtp_runner_streams

    for s in get_gtp_runner_streams():
        cur.wait_stream(s)


@dataclass
class GTPRematConfig:
    """Global configuration for Generalized Tensor Parallelism (weight remat)."""

    pad_for_alignment: int = 16
    # False: no prefetch and no reuse of an earlier gather; every use gathers on demand (debug).
    weight_prefetch: bool = True
    # Debug: compare every read of a prefetched or held gather with a fresh synchronous gather of
    # the weight's current shards, and raise on a mismatch (see GTPShardedParam._check_gather).
    # Host-synchronizing; skipped during CUDA-graph capture.
    check_param_states: bool = False
    # Gathers in flight ahead of the current use, for the default dense and routed-expert
    # chains (see register_prefetch_chain). An expert chain's use is a whole MoE block, so its
    # depth counts blocks.
    prefetch_depth: int = 1
    expert_prefetch_depth: int = 1
    # True (default): non-chain-head wgrad RS is async_op=True and finalizes
    # (handle.wait + main_grad.add_) in a later bwd's cascade walk, overlapping RS with
    # compute. False: every wgrad RS is synchronous + inline (no overlap).
    async_reduction: bool = True
    # Mirrors config.calculate_per_token_loss. When True, DDP applies NO 1/dp pre-scaling
    # (gradient_scaling_factor=1.0) and finalize_model_grads normalizes every gradient by
    # 1/total_global_tokens instead. In that mode the gtp_remat axis must be SUM-reduced (plain
    # reduce-scatter, like DP), NOT mean-reduced — a 1/gtp mean would double-count the
    # normalization. When False, the gtp_remat reduce-scatter takes the MEAN so it composes with
    # DDP's 1/replicate scaling to yield the full (replicate x gtp) mean.
    calculate_per_token_loss: bool = False
    # Run the gtp_remat wgrad reduce-scatter as all-to-all + local FP32 sum: same bytes on the
    # wire, but accumulation no longer loses precision as the axis grows, and the FP32 shard sum
    # is added into main_grad unrounded (one BF16 rounding per microbatch). Bypassed at axis
    # size <= 2. Independent of the DDP-axis --ddp-reduce-scatter-with-fp32-accumulation.
    reduce_scatter_with_fp32_accumulation: bool = False
    # Persistent slots per scheduling/shape domain. Two slots cover the usual case of one same-key
    # writer per graph. A graph containing multiple same-key writers may need more slots to keep
    # all in-flight RS inputs distinct.
    # TODO: Infer each domain's ring size automatically.
    graph_wgrad_ring_size: int = 2
    eager_wgrad_ring_size: int = 2


GTP_CONFIG = GTPRematConfig()


def update_gtp_config(**kwargs):
    """Update the global GTP configuration."""
    for key, value in kwargs.items():
        if not hasattr(GTP_CONFIG, key):
            raise ValueError(f"Unknown GTP config option: {key}")
        setattr(GTP_CONFIG, key, value)


def tag_gtp_params_with_names(model):
    """Populate _debug_name on every GTPShardedParam with its full dotted parameter name.

    Call once after model construction so the linking log prints human-readable names
    instead of raw tensor ids.
    """
    # Pipeline schedules can synchronize a chunk before the global GTP fence.
    # Until accumulation windows are chunk-aware, keep their per-consume reduction.
    pipeline_size = getattr(getattr(model, "config", None), "pipeline_model_parallel_size", 1)
    accum_ok = pipeline_size == 1
    for name, param in model.named_parameters():
        if is_gtp_param(param):
            param._debug_name = name
            # output_layer ONLY: the one GTP weight taking several backwards that also runs
            # mcore's linear backward. TE-backed weights never consume the flag.
            param._wgrad_accum_enabled = accum_ok and name.endswith("output_layer.weight")


def configure_gtp_remat_from_recipe(
    *,
    fp4=False,
    fp8_recipe=None,
    fp8=False,
    calculate_per_token_loss=False,
    reduce_scatter_with_fp32_accumulation=False,
):
    """
    Configure GTP weight-remat (padding + loss reduction) from the training recipe.
    Must be called once BEFORE model construction.
    """
    # gtp_remat grad reduction SUMs (not means) the gtp_remat axis under per-token-loss.
    update_gtp_config(
        calculate_per_token_loss=calculate_per_token_loss,
        reduce_scatter_with_fp32_accumulation=reduce_scatter_with_fp32_accumulation,
        pad_for_alignment=resolve_gtp_pad_for_alignment(fp4=fp4, fp8_recipe=fp8_recipe, fp8=fp8),
    )

    if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
        logger.info("> GTP_remat enabled. %s", GTP_CONFIG)


def _register_default_prefetch_chains(models):
    """Register model defaults after sharding/wrapping, preserving explicit overrides.

    Dense operators (including both Mamba projections) share a chain. Routed-expert
    FC1/FC2 projections have separate chains, with each local-expert group indivisible.
    Different process groups and independently scheduled virtual pipeline chunks must never
    share a chain or gather storage. Capture boundaries are resolved later. Depths come from
    ``GTP_CONFIG.prefetch_depth`` (dense) and ``GTP_CONFIG.expert_prefetch_depth`` (experts).
    """
    weights = {}
    for model_index, model in enumerate(models):
        for name, weight in model.named_parameters():
            if is_gtp_param(weight):
                weights.setdefault(id(weight), (model_index, name, weight))
    used_names = {
        weight._gtp_prefetch_chain_name
        for _, _, weight in weights.values()
        if hasattr(weight, "_gtp_prefetch_chain_name")
    }
    defaults = defaultdict(list)
    for model_index, name, weight in weights.values():
        if hasattr(weight, "_gtp_prefetch_chain_name") or _is_chain_member(weight):
            continue
        role = "dense"
        if weight.is_routed_expert:
            # Register only the leader: the API includes every local-expert member.
            if weight.weight_list is None:
                continue
            role = "expert"
            if ".linear_fc1." in f".{name}":
                role = "expert_fc1"
            elif ".linear_fc2." in f".{name}":
                role = "expert_fc2"
        defaults[(model_index, role, id(weight.group))].append(weight)
    for (_, role, _), members in defaults.items():
        name = f"default_{role}"
        suffix = 0
        while name in used_names:
            suffix += 1
            name = f"default_{role}_{suffix}"
        depth = GTP_CONFIG.prefetch_depth if role == "dense" else GTP_CONFIG.expert_prefetch_depth
        register_prefetch_chain(name, members, depth=depth)
        used_names.add(name)


def classify_gtp_remat_chains(
    model, *, cuda_graph_modules=None, moe_shared_expert_overlap=False, cuda_graph_impl="none"
):
    """
    Register default prefetch chains and finalize their captured/eager boundaries.

    Explicit registrations take precedence. All other eligible weights use the same
    registration API, with dense, expert-FC1 and expert-FC2 defaults per process group
    and model chunk.
    Must be called once AFTER model build + DDP wrap and before the first forward (which
    lazily builds chain links).
    """
    cg_modules = (
        {getattr(s, "name", str(s)) for s in cuda_graph_modules} if cuda_graph_modules else None
    )
    set_cuda_graph_modules(
        cg_modules,
        moe_shared_expert_overlap=moe_shared_expert_overlap,
        cuda_graph_impl=cuda_graph_impl,
    )
    # Clear stale process-global chain state so a rebuilt model starts fresh.
    reset_gtp_state()
    models = model if isinstance(model, list) else [model]
    _register_default_prefetch_chains(models)
    for model_module in models:
        tag_gtp_params_with_names(model_module)
        classify_gtp_chains(model_module)


def move_gtp_weights_to_symm_pool(model) -> None:
    """Move the all-gather inputs that opted into symmetric memory and that nothing else
    placed (e.g. frozen or CPU-initialized weights) into their group's registered pool.

    Call once AFTER model build + DDP wrap (DDP places the weights it remaps) and before
    the first forward.
    """
    models = model if isinstance(model, list) else [model]
    for model_module in models:
        for param in model_module.parameters():
            if getattr(param, "needs_nccl_mem", False):
                _move_weight_to_symm_pool(param, param.group)


def gtp_remat_shard_dim0(dim0, gtp_remat_group):
    """Return ``(shard_dim0, pad_length)`` for allocating a dim-0 GTP weight-remat shard."""
    gtp_remat_size = gtp_remat_group.size()
    if GTP_CONFIG.pad_for_alignment > 0:
        alignment = GTP_CONFIG.pad_for_alignment * gtp_remat_size
        pad_length = (alignment - dim0 % alignment) % alignment
    else:
        assert dim0 % gtp_remat_size == 0, (
            f"gtp_remat_shard_dim0: dim0={dim0} not divisible by gtp_remat_size={gtp_remat_size}. "
            "Enable padding (GTP_CONFIG.pad_for_alignment > 0) or make dim-0 a multiple of the "
            "GTP group size."
        )
        pad_length = 0
    padded = dim0 + pad_length
    return padded // gtp_remat_size, pad_length


def gtp_remat_slice_rows(unsharded, gtp_remat_group):
    """Take this rank's GTP_remat rows out of a tensor that is not yet GTP-sharded.

    Use this to fill a weight that was **already allocated pre-sharded**; padding matches
    :func:`gtp_remat_shard_dim0`, so the rows line up with that shard. Unlike
    :func:`_gtp_slice_one_param`, this returns a plain tensor and replaces nothing.

    Returns:
        This rank's rows, sized like one GTP shard (padding included).
    """
    shard_dim0, pad_length = gtp_remat_shard_dim0(unsharded.shape[0], gtp_remat_group)
    if pad_length > 0:
        # Append the alignment rows to the tail of dim 0. Spelled as a concat rather than F.pad,
        # whose spec is ordered last-dim-first and so reads backwards for a dim-0 pad.
        alignment_rows = unsharded.new_zeros(pad_length, *unsharded.shape[1:])
        unsharded = torch.cat([unsharded, alignment_rows], dim=0)
    gtp_rank = gtp_remat_group.rank()
    return unsharded[gtp_rank * shard_dim0 : (gtp_rank + 1) * shard_dim0]


def _gtp_slice_one_param(param, gtp_remat_group, *, name="<unnamed>"):
    """Pad + slice a full-size BF16 weight to this rank's GTP shard.

    Caller attaches GTP attrs (see _gtp_attach_attrs). On the legacy post-init path under
    fp8_model_init, tensor may be a QuantizedTensor — F.pad dequantizes it before slicing.
    """
    gtp_remat_size = gtp_remat_group.size()
    gtp_rank = gtp_remat_group.rank()
    tensor = param.data

    if GTP_CONFIG.pad_for_alignment > 0:
        # Pad before slicing so shards stay alignment-divisible and padding
        # ends up contiguous at the tail of the gathered result.
        alignment = GTP_CONFIG.pad_for_alignment * gtp_remat_size
        dim0 = tensor.shape[0]
        pad_length = (alignment - dim0 % alignment) % alignment
        if pad_length > 0:
            tensor = torch.nn.functional.pad(tensor, (0, 0, 0, pad_length))
    else:
        # No-pad mode: dim-0 must divide gtp_remat_size or AG output loses tail rows.
        assert tensor.shape[0] % gtp_remat_size == 0, (
            f"_gtp_slice_one_param: {name}.shape[0]={tensor.shape[0]} is not "
            f"divisible by gtp_remat_size={gtp_remat_size}. Either enable padding by "
            "setting GTP_CONFIG.pad_for_alignment > 0, or ensure the weight's "
            "dim-0 is a multiple of the GTP group size."
        )
        pad_length = 0

    shard_size = tensor.shape[0] // gtp_remat_size
    shard = tensor[gtp_rank * shard_size : (gtp_rank + 1) * shard_size]
    gtp_shard = GTPShardedParam(shard.clone())
    gtp_shard.pad_length = pad_length
    # Preserve duplicate-filtering metadata dropped when wrapping into GTPShardedParam.
    from megatron.core.tensor_parallel import (
        copy_gtp_attributes,
        copy_tensor_model_parallel_attributes,
    )

    copy_tensor_model_parallel_attributes(gtp_shard, param)
    copy_gtp_attributes(gtp_shard, param)
    return gtp_shard


def _gtp_attach_attrs(
    gtp_shard, gtp_remat_group, *, is_grouped=False, expert_idx=0, replica_group=None
):
    """Attach group / gtp_remat_size / routed-expert tags and register in _GTP_PARAMS.

    Separate from _gtp_slice_one_param so attrs land on the post-quantize param (when
    quantize fires between slice and attach).

    ``replica_group`` (the caller's gtp_remat-EXCLUDED DP x CP group) is stamped on the param so
    distributed checkpointing can elect a writer without reading the MPU globals; None leaves
    the checkpoint path on its MPU fallback. See :func:`gtp_replica_rank`.
    """
    # DistributedWeight requires implementers stay torch.Tensor subclasses; enforce at construction.
    assert isinstance(gtp_shard, torch.Tensor), (
        "GTP param must remain a torch.Tensor subclass (DistributedWeight requirement); got "
        f"{type(gtp_shard).__name__}."
    )
    if is_grouped:
        gtp_shard.expert_idx = expert_idx
        gtp_shard.is_routed_expert = True
        # Default to UNGRAPHED; classify_gtp_chains() reclassifies based on the
        # cuda_graph_modules at init time.
        gtp_shard.chain_id = GTPChain.UNGRAPHED.value
    gtp_shard.group = gtp_remat_group
    gtp_shard.gtp_remat_size = gtp_remat_group.size()
    # Flag to indicate that this GTP parameter needs symmetric ub backing for GTP all-gather
    gtp_shard.needs_nccl_mem = uses_gtp_symm_pool(gtp_remat_group, collective="ag")
    if replica_group is not None:
        gtp_shard.gtp_replica_group = replica_group
    global _GTP_PARAMS
    _GTP_PARAMS.append(gtp_shard)


def _gtp_wrap_bf16_shard(module, name, param):
    """Re-register a BF16 pre-sharded weight as a :class:`GTPShardedParam`.

    The weight already IS this rank's shard (built pre-sharded), so — unlike the post-init path
    :func:`_gtp_slice_one_param`, which slices a full weight — this only wraps it, no slicing.
    Returns the new param (also swapped into the module).
    """
    from megatron.core.tensor_parallel import (
        copy_gtp_attributes,
        copy_tensor_model_parallel_attributes,
    )

    gtp_shard = GTPShardedParam(param.data)
    copy_tensor_model_parallel_attributes(gtp_shard, param)
    copy_gtp_attributes(gtp_shard, param)
    delattr(module, name)
    module._parameters[name] = gtp_shard
    return gtp_shard


def _gtp_reclass_native_fp8_shard(param):
    """Reclass a native-FP8 pre-sharded weight into a GTP subclass in place (buffer-resident).

    The dynamic ``GTP_<Fp8TensorClass>`` subclass carries GTPShardedParam's gather/RS methods while
    keeping ``is_float8tensor`` True (so DDP/distopt keep it buffer-resident) and TE's forward can
    call ``weight.all_gather_and_prefetch()``. The param IS this rank's FP8 shard (``quantized`` is
    itself; never re-quantized). Returns the same (mutated) param.
    """
    # Preserve the param's own _quantizer (used by TE ops + the optimizer copy_->quantize_ update);
    # _init_gtp_runtime_attrs clears it, so stash/restore.
    native_quantizer = getattr(param, "_quantizer", None)
    param.__class__ = _gtp_native_fp8_subclass(type(param))
    _init_gtp_runtime_attrs(param)
    param._gtp_native_fp8 = True
    param._quantizer = native_quantizer
    # Gather uses a SEPARATE quantizer copy for its per-direction set_usage; reusing the param's own
    # would leave rowwise=False after a bwd gather, freezing the rowwise data the forward reads. The
    # copy also keeps MXFP8 scales compact for byte-concat scale all-gather.
    gather_q = None
    if native_quantizer is not None:
        gather_q = native_quantizer.copy()
        gather_q.internal = False
        gather_q.optimize_for_gemm = not isinstance(gather_q, MXFP8Quantizer)
    param._gtp_gather_quantizer = gather_q
    param.quantized = param
    return param


def _move_weight_to_symm_pool(param, gtp_remat_group):
    """Swap a weight's storage into the group's registered pool, unless it is already in a
    symmetric pool, still on CPU, or the group has no "ag" registration.

    Quantized weights are re-homed whole (data + scale tensors) with the same
    make_empty/copy_from_storage/data-setter sequence TE uses to re-home grouped
    weights; plain BF16 weights get an empty_like + copy_. The old storage is freed.
    """
    if (
        getattr(param, "is_in_symm_pool", False)
        or not param.is_cuda
        or not uses_gtp_symm_pool(gtp_remat_group, collective="ag")
    ):
        return
    quantizer = getattr(param, "_quantizer", None)
    with torch.no_grad():
        if quantizer is not None:
            # Allocate the full quantized layout (data + scales) in the pool, matching the
            # source tensor's populated buffers so copy_from_storage copies all of them.
            quantizer.set_usage(**param.get_usages())
            with gtp_symm_pool_ctx(gtp_remat_group):
                pooled = quantizer.make_empty(param.shape, dtype=param.dtype, device=param.device)
            pooled.copy_from_storage(param)
        else:
            with gtp_symm_pool_ctx(gtp_remat_group):
                pooled = torch.empty_like(param)
            pooled.copy_(param)
        old = param.data
        param.data = pooled
        if hasattr(old, "clear"):
            # Quantized storage: release the non-pooled buffers immediately.
            old.clear()
    param.is_in_symm_pool = True


def attach_gtp_to_presharded_module(
    module, gtp_remat_group, pad_length, is_grouped=False, replica_group=None
):
    """Turn each pre-sharded weight into a GTP param (FP8/BF16) and attach GTP wiring.

    ``replica_group``: the caller's gtp_remat-excluded DP x CP group
    (see :func:`_gtp_attach_attrs`).
    """
    # GTP shards per-expert weight0..weight{num_gemms-1}; a coalesced single weight has no sibling
    # shards to attach, so reject it here (once, at setup) instead of silently attaching nothing.
    if is_grouped:
        assert not getattr(
            module, "single_grouped_weight", False
        ), f"GTP grouped module {type(module).__name__} requires single_grouped_weight=False."
    # Use the module's weight_names if it declares them; otherwise create them (grouped modules
    # expose per-expert weight0..weight{num_gemms-1}, non-grouped a single "weight").
    weight_names = getattr(module, "weight_names", None)
    if not weight_names:
        weight_names = (
            [f"weight{idx}" for idx in range(module.num_gemms)] if is_grouped else ["weight"]
        )
    new_weights = []
    for idx, name in enumerate(weight_names):
        param = getattr(module, name, None)
        if param is None or is_gtp_param(param):
            continue
        if isinstance(param, QuantizedTensor):
            # Quantized parameters are pooled now, before an outside owner can
            # take part of its storage. Plain BF16 parameters are placed after
            # wrapping via move_gtp_weights_to_symm_pool.
            _move_weight_to_symm_pool(param, gtp_remat_group)
            gtp_param = _gtp_reclass_native_fp8_shard(param)
        else:
            gtp_param = _gtp_wrap_bf16_shard(module, name, param)
        gtp_param.pad_length = pad_length
        _gtp_attach_attrs(
            gtp_param,
            gtp_remat_group,
            is_grouped=is_grouped,
            expert_idx=idx,
            replica_group=replica_group,
        )
        new_weights.append(gtp_param)
    if is_grouped and new_weights:
        new_weights[0].weight_list = new_weights
    _gtp_restore_replicated_bias(module, gtp_remat_group, pad_length, is_grouped=is_grouped)


def _gtp_restore_replicated_bias(module, gtp_remat_group, pad_length, is_grouped=False):
    """Restore the module's linear bias(es) to full size, replicated across the GTP group.

    ``_gtp_pre_init`` passes TE a pre-sharded ``out_features`` so that TE builds the weight already
    sharded; TE sizes the bias from that same value, so the bias comes out sharded as well. GTP
    shards weights only, so this undoes that side effect.

    Re-allocating zeros reproduces the values exactly because TE zero-initializes every linear bias
    (``init_method_constant(0.0)``); a future non-zero bias init would need a gather instead.
    """
    # A packed bias has no per-gemm entries to re-allocate, so it would silently stay sharded.
    assert not getattr(
        module, "single_grouped_bias", False
    ), f"GTP grouped module {type(module).__name__} requires single_grouped_bias=False."
    # GroupedLinear does not declare bias_names; its biases are bias0..bias{num_gemms-1}.
    bias_names = getattr(module, "bias_names", None)
    if not bias_names:
        bias_names = [f"bias{idx}" for idx in range(module.num_gemms)] if is_grouped else ["bias"]
    gtp_remat_size = gtp_remat_group.size()
    for name in bias_names:
        bias = getattr(module, name, None)
        # TE registers an empty plain tensor (not a Parameter) for the bias-free case.
        if not isinstance(bias, torch.nn.Parameter) or bias.numel() == 0:
            continue
        # Resize in place: the Parameter keeps its identity, so its module registration and the
        # attributes DDP / the optimizer / checkpointing read off it all survive untouched.
        with torch.no_grad():
            bias.data = bias.new_zeros(bias.shape[0] * gtp_remat_size - pad_length)


# Cache of dynamic ``GTP_<Fp8TensorClass>`` subclasses, keyed by the FP8 base class.
_GTP_NATIVE_FP8_SUBCLASSES: Dict[type, type] = {}

# GTPShardedParam members NOT copied into the dynamic ``GTP_<Fp8Class>`` subclass (and why):
#   - __new__ / __init__: construction hooks — we only *reclass* an existing FP8 instance, never
#     construct one; GTP attrs are set afterwards by _init_gtp_runtime_attrs.
#   - __torch_function__: keep the FP8 tensor's OWN tensor dispatch, not GTPShardedParam's.
#   - __dict__ / __weakref__ / __module__ / __doc__ / __qualname__ / __slots__: per-class machinery
#     for GTPShardedParam itself; copying it would corrupt the new subclass's identity/layout.
_GTP_SUBCLASS_SKIP = frozenset(
    {
        "__new__",
        "__init__",
        "__torch_function__",
        "__dict__",
        "__weakref__",
        "__module__",
        "__doc__",
        "__qualname__",
        "__slots__",
    }
)


def _gtp_native_fp8_subclass(base_cls: type) -> type:
    """Cached ``base_cls`` subclass + GTPShardedParam's methods (isinstance(base_cls) kept True).

    CRITICAL: skip names already in the FP8 MRO — a GTPShardedParam method shadowing one TE needs
    (e.g. get_data_tensors) silently freezes optimizer updates.
    """
    sub = _GTP_NATIVE_FP8_SUBCLASSES.get(base_cls)
    if sub is None:
        base_mro_names = set()
        for klass in base_cls.__mro__:
            base_mro_names.update(vars(klass).keys())
        ns = {
            k: v
            for k, v in vars(GTPShardedParam).items()
            if k not in _GTP_SUBCLASS_SKIP and k not in base_mro_names
        }
        sub = type(f"GTP_{base_cls.__name__}", (base_cls,), ns)
        _GTP_NATIVE_FP8_SUBCLASSES[base_cls] = sub
    return sub


def is_gtp_param(param) -> bool:
    """True if ``param`` is a GTP weight-remat shard (BF16 or native-FP8)."""
    return getattr(param, "is_gtp_weight_remat", False)


def dequantize_gtp_native_fp8(param):
    """Dequantize a native-FP8 GTP shard, retaining compatibility with older TE dispatch."""
    from megatron.core.fp8_utils import dequantize_fp8_tensor

    # TE #3393 enables subclass dispatch in 2.20; prerelease builds may lack the fix.
    if is_te_min_version("2.20"):
        return dequantize_fp8_tensor(param)

    sub_cls = type(param)
    base_cls = sub_cls.__mro__[1]  # _gtp_native_fp8_subclass builds type("GTP_X", (base_cls,), ...)
    param.__class__ = base_cls
    try:
        return dequantize_fp8_tensor(param)
    finally:
        param.__class__ = sub_cls


@contextmanager
def gtp_native_fp8_load_context(module):
    """Allow checkpoint copies into native-FP8 GTP shards on older TE.

    TE >= 2.20 accepts GTP subclasses directly. Earlier versions temporarily need
    the base FP8 class, as in :func:`dequantize_gtp_native_fp8`.
    """
    if is_te_min_version("2.20"):
        yield
        return

    from megatron.core.fp8_utils import is_float8tensor

    swapped = []
    for param in module.parameters(recurse=True):
        if is_gtp_param(param) and is_float8tensor(param):
            sub_cls = type(param)
            base_cls = sub_cls.__mro__[1]
            if base_cls is not sub_cls:
                param.__class__ = base_cls
                swapped.append((param, sub_cls))
    try:
        yield
    finally:
        for param, sub_cls in swapped:
            param.__class__ = sub_cls


def wrap_module_params_gtp(
    module, weight_names, gtp_remat_group, is_grouped=None, replica_group=None
):
    """Shard and re-register module params as GTPShardedParam (post-init slice).

    Called post-init for Megatron-style local modules (ColumnParallelLinear, etc.), which build
    the full weight and slice it here. TE modules do NOT use this path — they are constructed
    already-shard-sized (GTP-agnostic init) and wired via :func:`attach_gtp_to_presharded_module`.
    Params that are already GTP are skipped.

    ``replica_group``: the caller's gtp_remat-excluded DP x CP group
    (see :func:`_gtp_attach_attrs`).
    """
    if gtp_remat_group.size() == 1:
        return

    for idx, name in enumerate(weight_names):
        param = getattr(module, name, None)
        if param is None:
            continue

        # Already a GTP param (TE-side slice, or native-FP8 attach) — skip.
        if is_gtp_param(param):
            continue

        # delete the original parameter, which will be replaced by an GTP sharded one
        delattr(module, name)
        gtp_shard = _gtp_slice_one_param(param, gtp_remat_group, name=name)
        del param
        _gtp_attach_attrs(
            gtp_shard,
            gtp_remat_group,
            is_grouped=bool(is_grouped),
            expert_idx=idx,
            replica_group=replica_group,
        )
        # register the newly sharded param back to the module
        module._parameters[name] = gtp_shard

    if is_grouped:
        allweights = [getattr(module, name) for name in weight_names]
        allweights[0].weight_list = allweights


class GTPShardHandle:
    """Wrapper around a ``dist`` async-work handle for a GTP wgrad reduce-scatter.

    Registers the param with the active capture tracker and in _inflight_comm_params until the
    wait-site retires it.
    """

    def __init__(self, handle, gtp_shards):
        self.handle = handle
        self.gtp_shards = gtp_shards
        param = gtp_shards[0]
        _inflight_comm_params.add(param)
        register_capture_comm(
            param, get_rs_stream(param.chain_id, param.group), reduce_scatter=True
        )

    def wait(self):
        """Wait on the underlying NCCL work."""
        if self.handle is not None:
            self.handle.wait()
            self.handle = None  # Release NCCL Work and its C++ tensor references promptly
        _inflight_comm_params.discard(self.gtp_shards[0])


def _init_gtp_runtime_attrs(obj):
    """Initialize the full GTP runtime-state attribute surface on ``obj``.

    Shared by :meth:`GTPShardedParam.__init__` (legacy BF16 slice path) and
    :func:`attach_gtp_to_presharded_module` (native-FP8 reclass path), so both param-class
    representations carry identical state. chain_id/group are set by the caller afterward.
    """
    # Canonical flag — also set on distopt's main_param copy so both kinds
    # of param can be classified via a single attribute check.
    obj.is_gtp_weight_remat = True
    # DDP backward hook (set by register_grad_accum_hook); invoked after
    # the wgrad RS accumulation completes (Graphed.backward / chain cascade).
    obj._grad_accum_hook = None
    # The weight's AccumulateGrad node (set by register_grad_accum_hook). Retained so the leaf
    # lands on the capture stream for full-iteration CUDA-graph capture; None until DDP registers.
    obj._grad_accum_node = None
    # Quantization. For native-FP8 GTP the reclass path overwrites _quantizer with the tensor's
    # own MXFP8 quantizer and points quantized at self; BF16 GTP leaves both unset.
    obj._quantizer = None
    obj.quantized = None
    # Pre-RS wgrad accumulation (output_layer under MTP).
    obj._wgrad_accum_enabled = False  # static per-weight opt-in
    obj._wgrad_accum_buf = None  # the buffer being summed into; non-None == a flush is owed
    obj._wgrad_accum_window = WgradAccumulationWindow()
    # The weight's prefetch chain: the key into _PREFETCH_CHAINS, and what selects its AG/RS
    # streams and whether its collectives are captured. One per weight; its forward, backward
    # and recompute uses are kinds of use within that chain, not separate chains. Defaults to
    # UNGRAPHED; classify_gtp_chains(model) sets the final id at init (after
    # set_cuda_graph_modules) from the registered chain and the active cuda_graph_modules.
    obj.chain_id = GTPChain.UNGRAPHED.value
    # Grouped gemm
    obj.is_routed_expert = False
    obj.expert_idx = None
    obj.group = None
    obj.weight_list = None
    # Reduce-scatter state (set during wgrad_reduce_scatter)
    obj._wgrad_rs_handle = None
    obj.rs_event = torch.cuda.Event(external=True)
    obj._rs_completion_recorded = False
    obj._rs_ticket = None
    obj._rs_a2a_bufs = None  # all-to-all scratch held by an in-flight fp32-accum RS
    # Symmetric wgrad slot
    obj._wgrad_symm_slot = None
    # Padding
    obj.pad_length = 0
    # Debug
    obj._debug_name = ""
    # Hot-path caches (populated lazily on first use).  chain_id/group are
    # set after init, so we can't resolve streams eagerly here.
    obj._cached_rs_stream = None
    obj._cached_dtypes = None


# A use is one point in an iteration where a layer needs a weight's gathered value. Its kind is
# fwd (forward GEMM), bwd (dgrad GEMM) or recompute (the forward re-run by activation
# recompute, in_activation_recompute_phase()).
_USE_KINDS = ("fwd", "bwd", "recompute")


class _HeldGather(NamedTuple):
    """The gather a buffer holds: ``param``'s, for a use of ``kind``.

    ``prefetched``:
      * True: the gather was issued as a prefetch (on the AG stream) and its use has not read it
        yet. Only then may a use read it before the first fence or on a graphed chain
        (_can_read), and an on-demand gather into the buffer must first wait for it to finish
        (_gather_into).
      * False: the gather was done on demand, or its use has read it (eager chains only;
        graphed chains keep True, because a capture replays its read on every replay).
    """

    param: "GTPShardedParam"
    kind: str
    prefetched: bool


class _GatherBuffer:
    """Where a chain gathers weights: one tensor per local expert (one for a non-grouped weight),
    the gather it holds, and the events that order gathers into it against its reads.
    """

    __slots__ = ("tensors", "held", "ready", "writable")

    def __init__(self):
        self.tensors: Optional[list] = None  # allocated by the first gather
        self.held: Optional[_HeldGather] = None
        # ready: the last gather into the buffer has finished (read after write).
        #
        #   AG stream       --[all-gather W -> buf]--(R)
        #                                              \
        #   current stream  --[earlier GEMMs]-----------(r)--[GEMM reads W from buf]-->
        #
        #   (R) ready.record()  in _gather_into, right after the collective on the same stream
        #   (r) ready.wait()    in _consume / _peek, before a prefetched or held gather is read
        #
        # An on-demand gather into a buffer whose prefetch is still unread also waits on (R) first,
        # so the two writes cannot race. Partial CUDA graphs can record (R) in one graph and wait
        # (r) in the next, so the event is external unless the whole iteration is one graph.
        self.ready = torch.cuda.Event(external=not _FULL_ITERATION)
        # writable: every read of the buffer enqueued so far has run (write after read).
        #
        #   current stream  --[GEMM reads V from buf]--(W)--[GEMM of the consuming use]-->
        #                                                \
        #   AG stream       ------------------------------(w)--[all-gather X -> buf]--(R)-->
        #
        #   (W) writable.record()            in _gather_into, on the issuing stream, per prefetch
        #   (w) ag_stream.wait_event(...)    before the prefetch's collective
        #
        # (W) covers only reads already enqueued. The consuming use's GEMM is enqueued after its
        # prefetches, so a prefetch never targets the consumer's buffer (_prefetch), and the plan
        # never issues a gather before its buffer's last read (_build_plan). Prefetches into one
        # chain's buffers run in order on one AG stream; an on-demand gather is on the reader's
        # stream, so neither needs another event.
        self.writable = torch.cuda.Event()


def _build_plan(uses: List[tuple], depth: int) -> Dict[int, List[int]]:
    """When to issue the gathers of one recorded iteration (pure).

    Args:
        uses: ``(weight, buffer)`` per use, in order.
        depth: gathers to keep in flight ahead of the use being consumed.

    Returns:
        ``{position: [uses whose gather the use at that position issues]}``; position -1 is the
        iteration start. A use whose buffer still holds its weight needs no gather. Any other is
        issued at the use of the ``depth``-th previous gather (the iteration start if there is
        none), but not before its buffer's last read nor before the previous gather (one FIFO
        stream: issue order is use order); if that leaves no earlier use, its own use gathers
        it on demand.
    """
    held, last_read, gathers, issues = {}, {}, [], defaultdict(list)
    last_at = -1  # gathers share a FIFO stream: never issue one before an earlier use's
    for j, (weight, buffer) in enumerate(uses):
        if held.get(buffer) != weight:
            at = gathers[-depth] if len(gathers) >= depth else -1
            at = last_at = max(at, last_read.get(buffer, -2) + 1, last_at)
            if at < j:
                issues[at].append(j)
            held[buffer] = weight
            gathers.append(j)
        last_read[buffer] = j
    return dict(issues)


class _PrefetchChain:
    """A chain is the list of uses (see _USE_KINDS) of its weights, in the order they run in an
    iteration: every fwd, bwd and recompute use of every weight whose ``param.chain_id`` names
    this chain. Recompute uses are part of the same list, not a separate chain. Prefetching
    walks this list: while one use computes, the gathers of the next uses are issued.

    The chain is not given the list up front; it learns it as the model runs. A weight joins
    the chain at its first use of each kind (``locate``), which also gives it a gather buffer for
    that kind. The weight keeps that buffer, so its gathered storage never moves (CUDA graphs
    and the virtual-expert pointer tables rely on this). Weights of the same shape share a
    buffer when their uses are far enough apart (_assign_buffer).

    The chain prefetches by one of two schedules:
      * First-use order: the list split by kind, each kind in order of first use. Each use
        prefetches the weight ``depth`` places later in its kind's order. Graphed chains always
        follow it; eager chains follow it until their plan is built.
      * Plan (eager chains only): one iteration's full list is recorded, all kinds mixed, and
        turned into exact issue points at the second fence (_build_plan).

    What keeps this correct: a use reads its buffer only if the buffer holds the use's weight;
    otherwise it gathers on demand. So the schedule only decides *when* gathers are issued. A
    wrong schedule costs overlap, never correctness.

    Example: two layers with dense weights Q and P (different shapes), BF16, depth 1, full
    activation recompute. The chain's list: the forward (f), then for each layer from the last,
    recompute its forward (r), then its backward (b):

        Q0f P0f Q1f P1f | Q1r P1r | P1b Q1b | Q0r P0r | P0b Q0b

    Buffers: Q0 and Q1 share buffer X; P0 and P1 share buffer Y. A BF16 weight's bwd use gets
    the same buffer as its fwd use. Recompute uses get their own buffers (R for Q, S for P), so
    a recompute gather never overwrites a gather that a backward use still has to read.

    First-use order: each use prefetches the next weight of its own kind (Q0f prefetches P0f,
    Q1r prefetches P1r, P1b prefetches Q1b, ...). The first use of each kind (Q0f, Q1r, P1b) has
    nothing earlier to prefetch it, so it gathers on demand.

    Plan, built from the recorded iteration (kinds mixed, in the order they ran):

        use:     start Q0f P0f Q1f P1f Q1r P1r P1b Q1b Q0r P0r P0b Q0b
        issues:  Q0f   P0f Q1f P1f Q1r P1r Q0r  -   -  P0r P0b Q0b  -

    P1b and Q1b issue no gather and need none: their buffers still hold the forward gathers.
    So P1r prefetches Q0r across them. Every gather is prefetched; nothing is gathered on demand.
    """

    def __init__(self, chain_id: str):
        metadata = _PREFETCH_CHAIN_METADATA[chain_id]
        self.chain_id = chain_id
        # Whether the chain runs inside CUDA graphs (then it never builds a plan).
        self.graphed = metadata.graphed
        # How many gathers to keep in flight ahead of the current use.
        self.depth = metadata.depth

        # ---- First-use order (filled by locate) ----
        # first_use_order[kind]: the chain's weights, in order of their first use of `kind`.
        self.first_use_order: Dict[str, list] = {kind: [] for kind in _USE_KINDS}
        # positions[(id(param), kind)]: the weight's index in first_use_order[kind], so a use
        #   does not search the list.
        self.positions: Dict[tuple, int] = {}

        # ---- Gather buffers (filled by locate) ----
        # buffers[(id(param), kind)]: the buffer the weight is gathered into for uses of `kind`.
        #   The only map a use reads; the two below only serve _assign_buffer.
        self.buffers: Dict[tuple, _GatherBuffer] = {}
        # _class_buffers[buffer_class]: every buffer of the class, as [buffer, position of the
        #   latest weight given it]. The position tells whether a new weight is far enough away
        #   to share the buffer.
        self._class_buffers: Dict[tuple, list] = defaultdict(list)
        # _weight_buffers[(id(param), buffer_class)]: the buffer the weight already has in that
        #   class. A BF16 weight's fwd and bwd uses fall in one class; this gives them one buffer.
        self._weight_buffers: Dict[tuple, _GatherBuffer] = {}

        # ---- Plan (eager chains only) ----
        # recorded_uses: the uses between the first and second fence, as (param, kind), in order.
        #   None until the first fence (iteration 1 does one-time setup and is not recorded).
        #   Kept after the plan is built: the plan names uses by their index here.
        self.recorded_uses: Optional[list] = None
        # plan: {index of a use: indices of the uses whose gathers it issues}; index -1 is the
        #   iteration start. Built at the second fence by _build_plan.
        self.plan: Optional[Dict[int, List[int]]] = None
        # plan_cursor: index of the use expected next. Reset to 0 at every fence.
        self.plan_cursor = 0
        # Graphed chains log their schedule once; whether that has happened.
        self._logged = False

    @property
    def reuses_held_gathers(self) -> bool:
        """Whether a use may read any gather of its weight still in its buffer. Eager chains past
        the first fence only: the fence forgets every held gather before the shards change, and a
        graph must not bake in a gather it did not issue.
        """
        return not self.graphed and self.recorded_uses is not None

    def locate(self, param, kind: str) -> tuple[int, _GatherBuffer]:
        """Where ``param`` sits on the chain for uses of ``kind``: its position in first-use order
        and its gather buffer. Both are fixed on the first call, i.e. the weight's first use of
        ``kind``, which appends it to the order and assigns the buffer.
        """
        key = (id(param), kind)
        position = self.positions.get(key)
        if position is None:
            position = len(self.first_use_order[kind])
            self.first_use_order[kind].append(param)
            self.positions[key] = position
            self.buffers[key] = self._assign_buffer(param, kind, position)
        return position, self.buffers[key]

    def _assign_buffer(self, param, kind: str, position: int) -> _GatherBuffer:
        """The buffer of ``param``'s class it will gather into for uses of ``kind``.

        The class is (padded gathered shape, gathered dtypes, number of local experts, layout); only
        weights of one class can share a buffer. Among the class's buffers, ``param`` takes one
        whose latest member's first use is more than ``depth`` positions before ``position``, else
        a new one. Gathers in flight at once are at most ``depth`` positions apart, so a prefetch
        never lands in a buffer whose gather is still unread; a class needs at most depth + 1
        buffers. Positions are per kind; a misjudged share only costs a gather on demand.
        """
        dtypes = tuple(param._gather_dtypes())
        # Layout: BF16 gathers serve forward and backward alike (None); quantized ones are rowwise
        # in forward and columnwise in backward (the kind); recompute always has buffers of its own.
        layout = (
            "recompute"
            if kind == "recompute"
            else (None if isinstance(dtypes[0], torch.dtype) else kind)
        )
        buffer_class = (param._unsharded_shape_padded, dtypes, len(param._weights), layout)
        buffer = self._weight_buffers.get((id(param), buffer_class))
        if buffer is None:
            free = [m for m in self._class_buffers[buffer_class] if m[1] < position - self.depth]
            if free:
                member = min(free, key=lambda m: m[1])
                member[1] = position
            else:
                member = [_GatherBuffer(), position]
                self._class_buffers[buffer_class].append(member)
            buffer = self._weight_buffers[(id(param), buffer_class)] = member[0]
        return buffer

    def advance_plan(self, param, kind: str) -> Optional[int]:
        """This use's position on the eager plan, or None.

        Before the plan exists, record the use (between the first and second fence) and return
        None. Afterwards, follow the plan with ``plan_cursor``: the expected use advances it; the
        plan's first use restarts it (a new pass, e.g. an evaluation forward); any other use is
        off the plan (None), gathers on demand and issues nothing.
        """
        if self.plan is None:
            if self.recorded_uses is not None:
                self.recorded_uses.append((param, kind))
            return None
        uses, cursor = self.recorded_uses, self.plan_cursor
        if cursor >= len(uses) or uses[cursor][0] is not param or uses[cursor][1] != kind:
            if uses[0][0] is not param or uses[0][1] != kind:
                return None
            cursor = 0  # a new pass over the plan, e.g. an evaluation forward
        self.plan_cursor = cursor + 1
        return cursor

    def prefetch_targets(self, kind: str, position: int, plan_position: Optional[int]) -> list:
        """``(param, kind)`` of the gathers this use issues.

        On the plan: the uses the plan assigns to ``plan_position``. Otherwise, by first-use
        order of ``kind``: the use at ``position`` issues position + depth, and position 0 issues
        1 .. depth, since no earlier use covers them.
        """
        if self.plan is not None:
            return [self.recorded_uses[j] for j in self.plan.get(plan_position, ())]
        order = self.first_use_order[kind]
        first = position + 1 if position == 0 else position + self.depth
        return [(param, kind) for param in order[first : position + self.depth + 1]]

    def end_iteration(self) -> None:
        """At the fence: forget every held gather; build the plan, or start recording one."""
        for buffer in self.buffers.values():
            buffer.held = None
        if self.graphed:
            if not self._logged and any(self.first_use_order.values()):
                self._logged = True
                self._log_schedule()  # graphed chains follow first-use order
        elif self.plan is None:
            if self.recorded_uses:
                self.plan = _build_plan(
                    [(id(p), id(self.buffers[(id(p), k)])) for p, k in self.recorded_uses],
                    self.depth,
                )
                self._log_schedule()
            else:
                self.recorded_uses = []
        self.plan_cursor = 0

    def _schedule_rows(self) -> list:
        """``(kind, param, buffer, gather)`` per use of the chain's schedule; ``gather`` says where
        the use's gather is issued: ``@p`` (by the use at position p), ``start`` (iteration
        start), ``held`` (the buffer still holds it: no gather) or ``demand`` (by the use itself).
        """
        if self.plan is None:
            rows = []
            for kind, order in self.first_use_order.items():
                for p, param in enumerate(order):
                    gather = "demand" if p == 0 else f"@{max(0, p - self.depth)}"
                    rows.append((kind, param, self.buffers[(id(param), kind)], gather))
            return rows
        issued_at = {j: at for at, targets in self.plan.items() for j in targets}
        rows, held = [], {}
        for j, (param, kind) in enumerate(self.recorded_uses):
            buffer = self.buffers[(id(param), kind)]
            if j in issued_at:
                gather = "start" if issued_at[j] < 0 else f"@{issued_at[j]}"
            else:
                gather = "held" if held.get(id(buffer)) is param else "demand"
            held[id(buffer)] = param
            rows.append((kind, param, buffer, gather))
        return rows

    def _log_schedule(self) -> None:
        """Log the chain's whole schedule as one table: every use, its gather buffer and where its
        gather is issued. The debugging view of what the prefetch will do each iteration.
        """
        rows = self._schedule_rows()
        buffer_ids: Dict[int, int] = {}
        for buffer in self.buffers.values():
            buffer_ids.setdefault(id(buffer), len(buffer_ids))
        gathers = Counter(gather if gather[0] != "@" else "prefetched" for *_, gather in rows)
        schedule = "first-use order" if self.plan is None else "plan"
        lines = [
            f"\n[GTP {schedule}: {self.chain_id}] depth {self.depth}, {len(rows)} uses, "
            f"{len(buffer_ids)} gather buffers; gathers: "
            + ", ".join(f"{n} {g}" for g, n in sorted(gathers.items())),
            f"{'pos':>5} | {'kind':<4} | {'layer':>5} | {'dtype':<8} | {'gathered shape':<20} | "
            f"{'buffer':>6} | {'gather':<7} | weight",
        ]
        for pos, (kind, param, buffer, gather) in enumerate(rows):
            lines.append(
                f"{pos:>5} | {kind:<4} | {_layer_id(param):>5} | {_gathered_format(param):<8} | "
                f"{str(tuple(param._unsharded_shape_padded)):<20} | {buffer_ids[id(buffer)]:>6} | "
                f"{gather:<7} | {getattr(param, '_debug_name', None) or repr(param)}"
            )
        log_single_rank(logger, logging.INFO, "\n".join(lines) + "\n")


def _gathered_data(tensor) -> list:
    """The data tensors of a gathered weight: a quantized one's raw data, else the tensor."""
    if isinstance(tensor, QuantizedTensor):
        get_data_tensors = getattr(tensor, "get_data_tensors", None)
        return list(get_data_tensors()) if get_data_tensors else [tensor.dequantize()]
    return [tensor]


def _layer_id(param) -> str:
    """The first number in the weight's debug name (its layer), for the schedule table."""
    match = re.search(r"\d+", getattr(param, "_debug_name", ""))
    return match.group() if match else "-"


def _gathered_format(param) -> str:
    """What the weight is gathered as: the quantized tensor's format for native-FP8 shards (the
    wrapper reports the params dtype), else the shard dtype."""
    quantized = getattr(param, "quantized", None)
    if getattr(param, "_gtp_native_fp8", False) and quantized is not None:
        name = type(quantized).__name__.removeprefix("GTP_")
        for suffix in ("QTensor", "Tensor"):
            name = name.removesuffix(suffix)
        return name
    return str(param._gather_dtypes()[0]).replace("torch.", "")


# Chain id -> _PrefetchChain. Cleared by reset_gtp_state.
_PREFETCH_CHAINS: Dict[str, _PrefetchChain] = {}
# Set at the fence. The next use on an eager chain (in _consume) is the iteration's first and
# issues every plan's iteration-start gathers (plan position -1), chains in creation order.
_ITERATION_START_PENDING = [False]


def _get_prefetch_chain(chain_id: str) -> _PrefetchChain:
    """The chain of ``chain_id``, created on its first use."""
    chain = _PREFETCH_CHAINS.get(chain_id)
    if chain is None:
        chain = _PREFETCH_CHAINS[chain_id] = _PrefetchChain(chain_id)
    return chain


@contextmanager
def preserve_graphed_gather_state():
    """Keep the graphed chains' gather buffers as the captures left them, across a warmup pass.

    A capture decides whether to read a prefetch from what the buffer holds at capture time;
    that decision matches replay only if the buffer holds what the earlier captures left in it.
    Warmup runs eagerly between captures and can change it: e.g. a BF16 weight's fwd and bwd
    uses share a buffer, so the warmup backward replaces the forward prefetch an earlier capture
    issued, and the forward capture would then gather on demand at every replay. Buffers whose
    first use is in the warmup are reset to empty: no capture has gathered into them yet.
    """
    graphed = [chain for chain in _PREFETCH_CHAINS.values() if chain.graphed]
    saved = {id(b): b.held for chain in graphed for b in chain.buffers.values()}
    try:
        yield
    finally:
        for chain in _PREFETCH_CHAINS.values():
            if chain.graphed:
                for buffer in chain.buffers.values():
                    buffer.held = saved.get(id(buffer))


def _is_chain_member(param) -> bool:
    """Whether ``param`` has had a use on its chain (and so owns buffers and a position there)."""
    chain = _PREFETCH_CHAINS.get(getattr(param, "chain_id", None))
    return chain is not None and any((id(param), kind) in chain.positions for kind in _USE_KINDS)


def _is_chain_head(param) -> bool:
    """Whether ``param`` comes first in its chain's forward order (or has no forward use)."""
    chain = _PREFETCH_CHAINS.get(param.chain_id)
    return chain is None or chain.positions.get((id(param), "fwd"), 0) == 0


def _issue_iteration_start_gathers() -> None:
    """Issue every plan's iteration-start gathers, chains in order of their first use."""
    _ITERATION_START_PENDING[0] = False
    for chain in _PREFETCH_CHAINS.values():
        if chain.plan is not None:
            for j in chain.plan.get(-1, ()):
                param, kind = chain.recorded_uses[j]
                param._prefetch(chain, kind)


def _end_gather_iteration() -> None:
    """At the fence, before the optimizer changes any shard: forget what every gather buffer holds,
    build the plans recorded since the previous fence (or start recording) and rewind them.
    """
    for chain in _PREFETCH_CHAINS.values():
        chain.end_iteration()
    _ITERATION_START_PENDING[0] = True


class GTPShardedParam(torch.nn.Parameter):
    """A weight parameter sharded 1/N across a GTP process group.

    Materialized via all-gather into its chain's gather buffers (prefetched ahead of use) and
    gradient-reduced via reduce-scatter.
    """

    # TransformerEngine DistributedWeight protocol (see te.pytorch.distributed_weight).
    # `is_distributed_weight` is the capability marker TE dispatches on; no other
    # GTP-specific state leaks to TE.
    is_distributed_weight: bool = True

    @staticmethod
    def __new__(cls, tensor, *args, **kwargs):  # pylint: disable=unused-argument
        requires_grad = kwargs.get("requires_grad", True)
        # pylint: disable-next=unexpected-keyword-arg
        return super(GTPShardedParam, cls).__new__(cls, tensor, requires_grad=requires_grad)

    def __init__(self, tensor, *args, **kwargs):
        del tensor, args, kwargs
        super().__init__()
        _init_gtp_runtime_attrs(self)

    @property
    def _weights(self):
        """Individual weight shards (self for non-routed, weight_list for routed)."""
        return list(self.weight_list if self.is_routed_expert else [self])

    @property
    def _unsharded_shape_padded(self):
        """Full unsharded shape *including* the pad rows on the last rank."""
        out_shape = list(self.size())
        out_shape[0] = out_shape[0] * self.group.size()
        return tuple(out_shape)

    @property
    def _unsharded_shape(self):
        """Full unsharded shape with the pad rows stripped (logical shape)."""
        out_shape = list(self._unsharded_shape_padded)
        out_shape[0] -= self.pad_length
        return tuple(out_shape)

    @property
    def _sharded_padded_shape(self):
        """This rank's local shard shape, padding included."""
        return tuple(self.size())

    def get_padded_shard(self):
        """Return the local shard already containing its share of padding (identity)."""
        return self

    def _gather_dtypes(self) -> list:
        """Per-weight gathered dtype: the FP8 gather quantizer's dtype, else the shard's."""
        if self._cached_dtypes is None:
            self._cached_dtypes = [
                q.dtype if q is not None else w.dtype
                for q, w in ((getattr(w, "_gtp_gather_quantizer", None), w) for w in self._weights)
            ]
        return self._cached_dtypes

    def _rs_cache_key(self, dtype) -> tuple:
        """Cache key of this weight's reduce-scatter output buffer.

        ``GTPWeightCache.release`` returns an eager buffer to its key's pool, so a key must not
        span communication scheduling domains: GRAPHED and UNGRAPHED chains, and different
        process groups, use independent streams. Experts of one grouped weight stay distinct.
        """
        scheduling_domain = (_stream_key(self.chain_id, self.group), self.chain_id)
        return (scheduling_domain, self._unsharded_shape_padded, dtype, self.expert_idx)

    def _strip_padding(self, tensor):
        if self.pad_length == 0:
            return tensor

        if isinstance(tensor, QuantizedTensor):
            assert isinstance(
                tensor, (NVFP4TensorStorage, MXFP8TensorStorage)
            ), f"Unsupported quantized tensor type for GTP padding: {type(tensor)}"

            metadata = tensor.get_metadata()
            if metadata.get("rowwise_data") is not None:
                metadata["rowwise_data"] = metadata["rowwise_data"][: -self.pad_length]
            if metadata.get("columnwise_data") is not None:
                if isinstance(tensor, NVFP4TensorStorage):
                    # NVFP4 transposes columnwise and packs 2 values per byte
                    metadata["columnwise_data"] = metadata["columnwise_data"][
                        ..., : -self.pad_length // 2
                    ].contiguous()
                else:
                    # MXFP8 columnwise is not transposed, strip first dim
                    metadata["columnwise_data"] = metadata["columnwise_data"][: -self.pad_length]
            M = self._unsharded_shape[0]
            if isinstance(tensor, NVFP4TensorStorage):
                # NVFP4 scale_inv shapes (see NVFP4Quantizer.get_scale_shape):
                #   rowwise_scale_inv:    [round_up(M, 128),  round_up(ceil(K/16), 4)]
                #   columnwise_scale_inv: [round_up(K, 128),  round_up(ceil(M/16), 4)]
                # GTP shards M (dim 0 of the weight), so strip to the unpadded sizes.
                if metadata.get("rowwise_scale_inv") is not None:
                    m_rows = round_up_to_nearest_multiple(M, 128)
                    metadata["rowwise_scale_inv"] = metadata["rowwise_scale_inv"][:m_rows]
                if metadata.get("columnwise_scale_inv") is not None:
                    m_tiles = round_up_to_nearest_multiple(
                        math.ceil(M / NVFP4_BLOCK_SCALING_SIZE), 4
                    )
                    metadata["columnwise_scale_inv"] = metadata["columnwise_scale_inv"][
                        :, :m_tiles
                    ].contiguous()
            else:
                # MXFP8 scale_inv shapes (see MXFP8Quantizer.get_scale_shape):
                #   rowwise_scale_inv:    [round_up(M, 128),     round_up(K//32, 4)]
                #   columnwise_scale_inv: [round_up(M//32, 4),   round_up(K, 128)]
                # GTP shards M (dim 0 of the weight), so strip to the unpadded sizes.
                if metadata.get("rowwise_scale_inv") is not None:
                    m_rows = round_up_to_nearest_multiple(M, 128)
                    metadata["rowwise_scale_inv"] = metadata["rowwise_scale_inv"][:m_rows]
                if metadata.get("columnwise_scale_inv") is not None:
                    m_tiles = round_up_to_nearest_multiple(M // MXFP8_BLOCK_SCALING_SIZE, 4)
                    metadata["columnwise_scale_inv"] = metadata["columnwise_scale_inv"][:m_tiles]

            return type(tensor)(**metadata, shape=self._unsharded_shape, dtype=torch.bfloat16)

        return tensor[: -self.pad_length]

    def _gather_into(
        self, buffer: _GatherBuffer, kind: str, *, prefetch: bool, nvtx_label=None
    ) -> None:
        """All-gather this weight (every local expert of a grouped weight) into ``buffer`` for a
        use of ``kind``, and record in ``buffer.held`` that the buffer now holds it.

        A prefetch runs asynchronously on the chain's AG stream; its reader waits on
        ``buffer.ready``. Otherwise the gather runs on demand on the current stream, ahead of
        the reading GEMM.
        """
        fwd = kind != "bwd"
        if nvtx_label is None:
            nvtx_label = f"{self._debug_name}.{kind}.{'async' if prefetch else 'sync'}"
        nvtx_range_push(f"{nvtx_label}.all_gather_weight")
        weights = self._weights

        # 0. Wait for DDP's asynchronous parameter all-gather (and its post-gather quantize), if
        #    any, to finish on the shards we are about to read. GTP prefetches ahead of the module
        #    that owns the target weight, so that module's DDP pre-hook may not have run yet and
        #    the shard can still hold last iteration's values.
        #
        #    Forward only: backward re-reads what forward published, and recompute runs inside
        #    backward where a dispatch could gather into the grad-aliased buffer.
        if kind == "fwd" and not in_activation_recompute_phase():
            register_capture_params_to_ensure_ready(weights)
            ensure_params_ready(weights)

        # 1. Set FP8 usage direction (rowwise for fwd, columnwise for bwd) on the GATHER
        #    quantizer copy — NEVER on the param's own quantizer: the optimizer's
        #    copy_ -> quantize_ update writes whichever usages the param quantizer has enabled,
        #    so leaving it rowwise=False after a bwd gather would freeze the rowwise (fwd) data.
        #    No re-quantize here: with mxfp8 + --fp8-param-gather the shard already IS a native
        #    FP8 tensor. BF16 GTP carries no quantizer and gathers the BF16 shard as-is.
        native_fp8 = getattr(self, "_gtp_native_fp8", False)
        quantizers = [getattr(w, "_gtp_gather_quantizer", None) for w in weights]
        if native_fp8:
            for q in quantizers:
                q.set_usage(rowwise=fwd, columnwise=not fwd)

        # 2. Gather inputs. The collective takes the per-weight quantizers so it can reconstruct
        #    the gathered FP8 tensor's scale/metadata (None for BF16 GTP).
        if native_fp8:
            gather_weights = [w.quantized for w in weights]
        else:
            gather_weights = [w.get_padded_shard() for w in weights]

        # 3. Output buffers: the buffer's, allocated by its first gather.
        if buffer.tensors is None:
            cache = get_global_GTP_cache()
            buffer.tensors = [
                cache.allocate_gather_buffer(w, dt, fwd)
                for w, dt in zip(weights, self._gather_dtypes())
            ]

        # 4. Communicate (see _GatherBuffer for both events). A prefetch first waits for the
        #    reads enqueued so far on the current stream (``writable``), then runs on the AG
        #    stream. An on-demand gather runs on the current stream, after any prefetch still
        #    writing the buffer (``ready``). The buffer owns the events, so they are not recycled
        #    between capture and replay.
        if prefetch:
            ag_stream = get_ag_stream(self.chain_id, self.group)
            buffer.writable.record()
            ag_stream.wait_event(buffer.writable)
            register_capture_comm(self, ag_stream, reduce_scatter=False)
            ag_ctx = torch.cuda.stream(ag_stream)
        else:
            if buffer.held is not None and buffer.held.prefetched:
                buffer.ready.wait()
            ag_ctx = nullcontext()
        with ag_ctx:
            # Enqueue directly on the active stream (the AG stream for a prefetch, the current
            # stream on demand) with no c10d Work: ``ready`` recorded right after the collective
            # on that stream marks its completion, before later prefetches append unrelated work.
            if len(gather_weights) > 1:
                nvtx_range_push(f"{nvtx_label}.batched_gtp_ag")
                results, _ = grouped_gather_along_first_dim(
                    gather_weights,
                    self.group,
                    async_op=False,
                    quantizers=quantizers,
                    output_tensors=buffer.tensors,
                )
                nvtx_range_pop(f"{nvtx_label}.batched_gtp_ag")
            else:
                nvtx_range_push(f"{nvtx_label}.gtp_ag")
                result, _ = gather_along_first_dim(
                    gather_weights[0],
                    self.group,
                    quantizer=quantizers[0],
                    async_op=False,
                    output_tensor=buffer.tensors[0],
                )
                nvtx_range_pop(f"{nvtx_label}.gtp_ag")
                results = [result]
            # TE fills ``output_tensor`` for BF16, MXFP8 and NVFP4 but returns new storage for
            # per-tensor (delayed / current-scaling) and blockwise FP8: copy those into the buffer,
            # which every reader and a graph replay addresses.
            for result, tensor in zip(results, buffer.tensors):
                if result is not tensor:
                    tensor.copy_(result)
            buffer.ready.record()
        buffer.held = _HeldGather(self, kind, prefetch)
        nvtx_range_pop(f"{nvtx_label}.all_gather_weight")

    def _gathered_view(self, buffer: _GatherBuffer, detach: bool = True):
        """The buffer's gathered weight(s), padding stripped; detached copies for the GEMM."""
        result = [self._strip_padding(buf) for buf in buffer.tensors]
        if detach:
            result = [
                r.detach().requires_grad_(w.requires_grad) for r, w in zip(result, self._weights)
            ]
        return result if self.is_routed_expert else result[0]

    def _can_read(
        self, chain: _PrefetchChain, buffer: _GatherBuffer, kind: str, position: int
    ) -> bool:
        """Whether this use (at ``position`` in first-use order) may read the gather ``buffer``
        holds instead of gathering again.

        On eager chains past the first fence: any gather of this weight the buffer still holds.
        Otherwise only an unread prefetch for this use's kind. On a graphed chain the capture
        bakes the answer into every replay, so it may only read a prefetch that replay also
        provides: one issued by an earlier use in first-use order. The first weight (position 0)
        has no earlier use; a prefetch it finds came from a warmup pass or a peek, so it gathers
        on demand.
        """
        held = buffer.held
        if not GTP_CONFIG.weight_prefetch or held is None or held.param is not self:
            return False
        if chain.reuses_held_gathers:
            return True
        return held.kind == kind and held.prefetched and (position > 0 or not chain.graphed)

    def _prefetch(
        self, chain: _PrefetchChain, kind: str, consumer_buffer=None, nvtx_label=None
    ) -> None:
        """Issue this weight's gather for a later use of ``kind``.

        Skipped if the buffer is the consumer's (``consumer_buffer``: its read is not enqueued yet),
        or, on an eager chain past the first fence, already holds this weight. Anywhere else the
        gather is always issued: a graph's capture must contain every prefetch it hands on.
        """
        _, buffer = chain.locate(self, kind)
        if buffer is consumer_buffer:
            return
        if chain.reuses_held_gathers and buffer.held is not None and buffer.held.param is self:
            return
        self._gather_into(buffer, kind, prefetch=True, nvtx_label=nvtx_label)

    def _consume(self, kind: str, nvtx_label=None):
        """One use of this weight: return its gathered tensor(s) for ``kind`` and issue the
        gathers its chain's schedule assigns to this use.
        """
        # 1. Find the weight's position and buffer on its chain, and its place on the eager plan.
        #    The first use of an iteration on an eager chain also issues the plans'
        #    iteration-start gathers.
        chain = _get_prefetch_chain(self.chain_id)
        position, buffer = chain.locate(self, kind)
        plan_position = chain.advance_plan(self, kind)
        if GTP_CONFIG.weight_prefetch and _ITERATION_START_PENDING[0] and not chain.graphed:
            _issue_iteration_start_gathers()

        # 2. Read the buffer if it holds this weight (``_can_read``; wait on ``ready``), else
        #    gather on demand.
        if self._can_read(chain, buffer, kind, position):
            buffer.ready.wait()
            if GTP_CONFIG.check_param_states:
                self._check_gather(buffer, kind)
            if not chain.graphed:
                # Mark the prefetch read. A graphed chain leaves it marked: the capture replays
                # this read every time, so the capture must find the prefetch as warmup did.
                buffer.held = buffer.held._replace(prefetched=False)
        else:
            self._gather_into(buffer, kind, prefetch=False, nvtx_label=nvtx_label)

        # 3. Issue this use's prefetches. They are enqueued before this use's GEMM, which the
        #    caller enqueues after this returns, so none may target this use's buffer.
        if GTP_CONFIG.weight_prefetch:
            for param, target_kind in chain.prefetch_targets(kind, position, plan_position):
                param._prefetch(chain, target_kind, buffer, nvtx_label)
        return self._gathered_view(buffer)

    def _check_gather(self, buffer: _GatherBuffer, kind: str) -> None:
        """Debug (``GTP_CONFIG.check_param_states``): the gather a use is about to read must equal
        a fresh synchronous gather of the weight's current shards.

        Catches a read of a stale gather (shards changed since it was issued), of another
        weight's or layout's gather, and of a gather that has not finished. Not a race detector
        for later writes: a prefetch that overwrites the buffer while this use's GEMM still reads
        it happens after the check.
        """
        if torch.cuda.is_current_stream_capturing():
            return
        native_fp8 = getattr(self, "_gtp_native_fp8", False)
        for expert, (weight, buf) in enumerate(zip(self._weights, buffer.tensors)):
            quantizer = getattr(weight, "_gtp_gather_quantizer", None)
            if native_fp8:
                quantizer.set_usage(rowwise=kind != "bwd", columnwise=kind == "bwd")
            fresh, _ = gather_along_first_dim(
                weight.quantized if native_fp8 else weight.get_padded_shard(),
                self.group,
                quantizer=quantizer,
            )
            pairs = zip(_gathered_data(buf), _gathered_data(fresh))
            if not all(a is None or torch.equal(a, b) for a, b in pairs):
                held = buffer.held
                raise RuntimeError(
                    f"[GTP] {self._debug_name} ({kind} use, expert {expert}): the gathered weight "
                    f"it reads differs from a fresh gather of its shards. Buffer held: "
                    f"{held.param._debug_name} ({held.kind}, prefetched={held.prefetched})."
                )

    def _peek(self, kind: str):
        """Return this weight's gathered tensor(s) without counting as a use on the chain.

        The virtual-expert weight bridge needs the gathered bytes before TE's GEMM consumes the
        weight (its push kernel copies them to the peers), while the use itself
        (``all_gather_and_prefetch`` / ``all_gather_and_prefetch_bwd``) stays where TE issues
        it, so the chain's schedule keeps its place. If the buffer does not hold a gather the use
        may read, the peek issues one as a prefetch, which the use then reads. The returned
        tensors are the buffer's own, padding stripped, not detached: the caller only reads
        their storage pointers, which the use hands out again.
        """
        if in_activation_recompute_phase():
            raise RuntimeError(
                f"[GTP] {self._debug_name}: peeking a gathered weight inside an activation-"
                "recompute phase is not supported."
            )
        chain = _get_prefetch_chain(self.chain_id)
        position, buffer = chain.locate(self, kind)
        if not GTP_CONFIG.weight_prefetch:
            self._gather_into(buffer, kind, prefetch=False)
        elif not self._can_read(chain, buffer, kind, position):
            self._gather_into(
                buffer, kind, prefetch=True, nvtx_label=f"{self._debug_name}.{kind}.peek"
            )
        buffer.ready.wait()
        return self._gathered_view(buffer, detach=False)

    def all_gather_and_prefetch(self, fwd: bool = True, nvtx_label: str = None):
        """Forward use: the gathered weight (``fwd`` must be True; kept for the call sites).

        Inside an activation-recompute forward this is a recompute use.

        Returns:
            weight_total
        """
        assert fwd, "use all_gather_and_prefetch_bwd for backward"
        return self._consume("recompute" if in_activation_recompute_phase() else "fwd", nvtx_label)

    def all_gather_and_prefetch_bwd(self, nvtx_label=None):
        """Backward use: the gathered weight for the dgrad GEMM.

        Returns:
            weight_total
        """
        return self._consume("bwd", nvtx_label)

    def batched_all_gather_and_prefetch_bwd(self, nvtx_label=None):
        """Batched backward all-gather + prefetch. Wrapper around all_gather_and_prefetch_bwd."""
        assert self.is_routed_expert and self.weight_list is not None
        return self.all_gather_and_prefetch_bwd(nvtx_label=nvtx_label)

    def batched_all_gather_and_prefetch(self, **kwargs):
        """Batched all-gather + prefetch for expert weights (wraps all_gather_and_prefetch)."""
        assert self.is_routed_expert and self.weight_list is not None
        return self.all_gather_and_prefetch(**kwargs)

    def use_zero_copy_wgrad(self, wgrad_dtype) -> bool:
        """True when the wgrad GEMM should write straight into this weight's symmetric
        RS send buffer (dtype permitting): direct writes keep the RS send out of the
        copy-into-registered-memory path. Deliberately symm-only so behavior off the
        --gtp*-remat-nccl-ub flags is unchanged; ring slots keep the copy fallback in
        _prepare_wgrad_reduce_scatter_inputs."""
        return self.main_grad.dtype == wgrad_dtype and uses_gtp_symm_pool(
            self.group, collective="rs"
        )

    def get_wgrad_tensor(self, *, persistent: bool = False):
        """Return writable logical-shape scratch; ``persistent`` keeps eager pointers fixed.

        Persistent buffers use bounded rings within each scheduling/shape domain and wait for
        their previous reduce-scatter reader before reuse. Ordinary callers retain pooled scratch.
        """
        ring_slot = getattr(self, "_gtp_graph_wgrad_ring_slot", None)
        if ring_slot is not None:
            return self._gtp_graph_wgrad_ring_view

        # Mid-accumulation: hand back the buffer the first backward filled, not a fresh one.
        if self._wgrad_accum_buf is not None:
            return self._wgrad_accum_buf

        ring_slot = getattr(self, "_gtp_eager_wgrad_ring_slot", None)
        if ring_slot is None and persistent:
            ring_slot = bind_eager_wgrad_ring_slot(
                self,
                _GTP_PARAMS,
                ring_size=GTP_CONFIG.eager_wgrad_ring_size,
                stream_key=_stream_key,
            )
        if ring_slot is not None:
            ring_slot.wait_for_reader()
            return ring_slot.tensor[: self._unsharded_shape[0]]

        # TODO: Merge the ring wgrad slot and symmetric wgrad slot into a single slot.
        if uses_gtp_symm_pool(self.group, collective="rs"):
            # Lifecycle invariant: get_wgrad_tensor -> GEMM -> _prepare consumes the slot -> RS.
            if self._wgrad_symm_slot is not None:
                raise RuntimeError(
                    "[GTP] get_wgrad_tensor called again before the previous symmetric "
                    f"wgrad buffer was consumed ({self._debug_name}). The previous backward "
                    "either aborted between the wgrad GEMM and its reduce-scatter, or a "
                    "deferred-wgrad schedule skipped the reduce-scatter for this weight."
                )
            # An RS still in flight here means this weight gets more than one backward per
            # iteration (MTP's repeated block is the case we hit), so its previous send buffer
            # is still busy. Allocating a second raises this bucket's high-water mark for good --
            # the pool never shrinks, so every buffer in it is live at the peak. Drain our own RS
            # so the alloc below recycles that buffer, trading one overlap for the permanent
            # bytes. Full-iteration capture needs the same drain as warmup to reuse
            # that one buffer. Partial graphs leave this scheduling to their runner.
            if (
                GTP_CONFIG.async_reduction
                and self._wgrad_rs_handle is not None
                and (_FULL_ITERATION or not torch.cuda.is_current_stream_capturing())
                and not symmetric_wgrad_pool.has_free(
                    self._unsharded_shape_padded, self.main_grad.dtype, self.group
                )
            ):
                # The drain waits on this stream: the wgrad GEMM cannot clobber an in-flight send.
                self._drain_own_reduce_scatter()

            buf = _alloc_symmetric_wgrad_buffer(self, self.main_grad.dtype, self.device)
            self._wgrad_symm_slot = buf
            return buf[: self._unsharded_shape[0]]
        return _wgrad_pool_get(self._unsharded_shape, self.main_grad.dtype, self.device)

    def register_ub_pool(self, pool: torch.cuda.MemPool) -> None:
        """Register the external pool backing this param's all-gather input on its group."""
        register_external_pool(pool, self.group)
        self.is_in_symm_pool = True

    def register_grad_accum_hook(
        self, grad_accum_node: torch.autograd.graph.Node | None, hook: Callable[..., None] | None
    ) -> None:
        """Register a DDP backward hook to call after the wgrad RS finalize.

        For GTP params autograd may receive None (async RS), so the normal grad-accumulator
        hook never fires; the integrator (Graphed.backward for captured chains, or the eager
        chain-tail cascade) calls this hook explicitly after RS wait + accumulation, so DDP's
        register_grad_ready fires at the right time. We retain grad_accum_node (the weight's
        AccumulateGrad) here. Keeping a live strong reference across the warmup->capture
        boundary is what places the node on the capture stream for full-iteration CG; an
        un-retained node stays stranded on the default stream and trips capture. The node is
        not added to DDP's grad_accs (that list is for autograd-hooked nodes) and never gets
        .register_hook'd, because grad-ready is fired manually via _grad_accum_hook.
        """
        self._grad_accum_node = grad_accum_node
        self._grad_accum_hook = hook

    @staticmethod
    def _handle_megatron_grad_accum(param):
        """Handle megatron DDP and gradient-accumulation fusion.

        The real gradient is already in main_grad; DDP only needs
        the readiness notification.
        """
        if hasattr(param, "grad_added_to_main_grad"):
            param.grad_added_to_main_grad = True
        hook = getattr(param, "_grad_accum_hook", None)
        if hook is not None:
            if _chain_is_graphed(param.chain_id):
                register_capture_wgrad_finalize(param)
            # The real reduced gradient is already in main_grad. Discard any
            # stale autograd gradient before notifying DDP.
            param.grad = None
            hook()

        return None

    def _wait_reduce_scatter(self, finalize_grad=False) -> bool:
        """Wait on this weight's in-flight wgrad reduce-scatter, optionally accumulating it.

        Ordinary RS already records ring-slot readiness and rs_event at issue time; this enters
        rs_stream so deferred FP32-accum handle.wait() + rs_event.record() (and main_grad.add_
        when finalize_grad=True) land on rs_stream right after the NCCL RS — starting during AG
        drain rather than after, avoiding SM-saturation that blocks cross-graph overlap.

        Returns:
            True if this weight had a reduce-scatter in flight and it was waited on, False if
            there was nothing to wait for. wgrad_reduce_scatter needs to tell those apart
            before it reads the result buffer.
        """
        waited = False
        rs_stream = self._cached_rs_stream
        if rs_stream is None:
            rs_stream = get_rs_stream(self.chain_id, self.group)
            self._cached_rs_stream = rs_stream
        with torch.cuda.stream(rs_stream):
            if self._wgrad_rs_handle is not None:
                waited = True
                self._wgrad_rs_handle.wait()
                if not self._rs_completion_recorded:
                    self._record_wgrad_ring_slots_ready()
                    self.rs_event.record()
                self._wgrad_rs_handle = None
                if finalize_grad:
                    cache = get_global_GTP_cache()
                    for w in self._weights:
                        wgrad_rs = cache.get(w._rs_ticket)
                        w.main_grad.add_(wgrad_rs)
                        cache.release(w._rs_ticket)
                    # Fire grad-ready AFTER all adds (separate loop so a bucket-completing
                    # grad-ready can't dispatch the RS before a sibling's add). With autograd
                    # grad-ready suppressed for GTP params (DDP register_grad_accum_hook), this
                    # is the only grad-ready for a weight finalized here; else the bucket orphans.
                    for w in self._weights:
                        self._handle_megatron_grad_accum(w)
                    self._already_finalized = True
        self._release_wgrad_scratch(stream=rs_stream, ready_event=self.rs_event)
        return waited

    def _release_wgrad_scratch(
        self, attrs=("_wgrad_input_bufs", "_rs_a2a_bufs"), stream=None, ready_event=None
    ):
        """Release the buffers a finished RS was reading.

        Its wgrad inputs, and the fp32-accum all-to-all scratch (input to the deferred FP32 sum,
        so only release once the handle has been waited on). Plain UNGRAPHED buffers return
        to the manual pool, graph-pool buffers drop their Python references, and symmetric
        buffers return to their registered pool. Reuse waits for the last reader.
        Work.wait() orders only its calling stream: pooled buffers carry the completion event
        so their next writer waits at checkout, without blocking unrelated compute here.
        """
        for attr in attrs:
            bufs = getattr(self, attr, None)
            if bufs is None:
                continue
            if not _chain_is_graphed(self.chain_id):
                for buf in bufs:
                    _wgrad_pool_put(buf, ready_event=ready_event)
            elif stream is not None:
                # The FP32 sum is enqueued by handle.wait(). Keep its input alive until
                # that side-stream read completes, including during graph capture.
                for buf in bufs:
                    buf.record_stream(stream)
            for buf in bufs:
                # Tag-gated no-op for buffers outside the registered pool.
                symmetric_wgrad_pool.free(buf, ready_event=ready_event)
            setattr(self, attr, None)

    def _record_wgrad_ring_slots_ready(self) -> None:
        """Publish that this RS has finished reading its persistent input slots."""
        seen = set()
        for weight in self._weights:
            slot = getattr(weight, "_gtp_graph_wgrad_ring_slot", None) or getattr(
                weight, "_gtp_eager_wgrad_ring_slot", None
            )
            if slot is None or id(slot) in seen:
                continue
            seen.add(id(slot))
            slot.ready_event.record()

    def _prescale_wgrads_for_mean_rs(self, wgrads):
        """Pre-scale wgrad by 1/gtp_remat so the SUM reduce-scatter yields the gtp_remat mean.

        Single choke point for every RS path. Composes with DDP's 1/replicate prescale and
        finalize's AVG to give the full (replicate x gtp_remat) mean. Skipped under
        calculate_per_token_loss, where DDP does no 1/dp scaling and total_global_tokens (which
        counts gtp_remat peers' tokens) normalizes instead — there the gtp_remat axis must SUM
        like the DP axis (a 1/gtp_remat mean would shrink every gtp_remat grad).
        """
        gtp_remat_size = self.group.size()
        if gtp_remat_size > 1 and not GTP_CONFIG.calculate_per_token_loss:
            torch._foreach_mul_(list(wgrads), 1.0 / gtp_remat_size)

    def _reduce_scatter_fp32_accum(self, tensor, out_buffer):
        """Issue one fp32-accum reduce-scatter (all-to-all now, FP32 sum at wait) -> (out, handle).

        ``out`` is FP32 whatever the wgrad dtype: the consumer's ``main_grad.add_`` then
        performs the only rounding of a BF16 gradient, instead of rounding the sum into a
        BF16 output first and again on the add.

        Always issued async, even for a sync RS: under a coalescing manager the all-to-all is
        only enqueued at context exit, so the handle's FP32 sum must never run inline here. The
        caller waits the handle (immediately when sync) and then releases the scratch.

        The all-to-all scratch is unsharded-sized, so it comes from the wgrad pool: GTP keeps
        several RS in flight and an empty_like each would add that much peak memory.
        """
        # Local import: tensor_parallel has no top-level dependency on core.distributed.
        from megatron.core.distributed.reduce_scatter_with_fp32_accumulation import (
            reduce_scatter_with_fp32_accumulation,
        )

        tensor = tensor.contiguous()
        if out_buffer is None:
            out_shape = [tensor.shape[0] // self.group.size(), *tensor.shape[1:]]
            out_buffer = torch.empty(out_shape, dtype=torch.float32, device=tensor.device)
        elif out_buffer.dtype != torch.float32:
            raise RuntimeError(
                "[GTP] fp32-accumulating reduce-scatter needs an FP32 output buffer, got "
                f"{out_buffer.dtype} for {self._debug_name}."
            )

        a2a_buf = _wgrad_pool_get(tuple(tensor.shape), tensor.dtype, tensor.device)
        handle = reduce_scatter_with_fp32_accumulation(
            out_buffer,
            tensor,
            op=torch.distributed.ReduceOp.SUM,
            group=self.group,
            async_op=True,
            all_to_all_output_tensor=a2a_buf,
        )
        # Input to the deferred FP32 sum: held until the handle is waited on, then released by
        # _release_wgrad_scratch (from _wait_reduce_scatter, or inline on the sync path).
        self._rs_a2a_bufs = (self._rs_a2a_bufs or []) + [a2a_buf]
        return out_buffer, handle

    def _reduce_scatter(self, wgrads, async_op, nvtx_label=None):
        """Reduce-scatter one or more wgrads → (outputs, handle, release_bufs). Single
        tensor: plain RS; multiple: coalesced RS. ``release_bufs`` are the send buffers
        to free once the collective has been waited on."""
        if nvtx_label is None:
            nvtx_label = self._debug_name + ".bwd" + (".async" if async_op else ".sync")

        # MEAN reduce-scatter: pre-scale wgrad so the SUM collective yields the gtp_remat mean.
        self._prescale_wgrads_for_mean_rs(wgrads)

        wgrads, release_bufs = self._prepare_wgrad_reduce_scatter_inputs(wgrads)

        # fp32-accum all-to-all: skipped at size <= 2 and on symm-registered groups. Its shard
        # sum stays FP32 all the way into main_grad.add_, so a BF16 main_grad rounds once per
        # microbatch instead of once into a BF16 output and again on the add.
        fp32_accumulation = (
            GTP_CONFIG.reduce_scatter_with_fp32_accumulation
            and self.group.size() > 2
            and not uses_gtp_symm_pool(self.group, collective="rs")
        )

        if async_op:
            dtypes = [torch.float32 if fp32_accumulation else w.dtype for w in wgrads]
            out_buffers = []
            cache = get_global_GTP_cache()
            for p, dt in zip(self._weights, dtypes):
                if p._rs_ticket is None:
                    p._rs_ticket = cache.reserve(p, dt)
                out_buffers.append(cache.get(p._rs_ticket))
        else:
            out_buffers = [None] * len(wgrads)

        # ASYNC RS: issue on rs_stream so its tail reflects the collective's full lifecycle
        # (what external wait_stream(rs_stream) drains depend on). The explicit outer→rs_stream
        # sync event preserves the wgrad-GEMM writer edge the bare stream context drops; held on
        # self so the event pool can't recycle it between capture and replay. Mirrors the AG path.
        # SYNC RS: stay on caller — output ready on return.
        if async_op:
            outer_stream = torch.cuda.current_stream()
            rs_stream = get_rs_stream(self.chain_id, self.group)
            if getattr(self, "_rs_outer_sync_event", None) is None:
                self._rs_outer_sync_event = torch.cuda.Event()
            outer_sync_event = self._rs_outer_sync_event
            outer_sync_event.record(outer_stream)
            rs_stream.wait_event(outer_sync_event)
            rs_ctx = torch.cuda.stream(rs_stream)
            self._rs_completion_recorded = False
        else:
            rs_ctx = nullcontext()

        with rs_ctx:
            # Deferred FP32 sums still need their asynchronous Work lifecycle. Ordinary RS
            # always dispatches directly on the active stream (rs_stream when async, caller
            # stream when sync) while preserving asynchronous finalization.
            if fp32_accumulation:
                nvtx_range_push(f"{nvtx_label}.gtp_rs_fp32accum")
                outputs, sum_handles = [], []
                if len(wgrads) > 1:
                    # Batched: group the all-to-alls into one ncclGroupStart/End, like the plain
                    # batched RS below. Because the manager waits only on the underlying NCCL
                    # collective while each fp32-accum handle still owes a local FP32 sum, defer
                    # the sums behind the manager's work in one composite handle.
                    with torch.distributed._coalescing_manager(
                        group=self.group, device=wgrads[0].device, async_ops=True
                    ) as cm:
                        for out_buffer, tensor in zip(out_buffers, wgrads):
                            out, h = self._reduce_scatter_fp32_accum(tensor, out_buffer)
                            outputs.append(out)
                            sum_handles.append(h)
                    # The grouped work from _end_coalescing is the real completion; the per-op
                    # handles returned inside the region are not, so drop them and let cm wait.
                    for h in sum_handles:
                        h.all_to_all_handle = None
                    handle = _GTPCompositeWorkHandle([cm, *sum_handles])
                else:
                    out, handle = self._reduce_scatter_fp32_accum(wgrads[0], out_buffers[0])
                    outputs.append(out)
                nvtx_range_pop(f"{nvtx_label}.gtp_rs_fp32accum")
                if async_op:
                    return outputs, handle, release_bufs
                # Sync RS: the FP32 sums were deferred out of the issue loop, so finish here.
                # Only the a2a scratch is ours to release — the wgrad inputs belong to the
                # caller on this path (recycled in wgrad_reduce_scatter).
                handle.wait()
                self.rs_event.record()
                self._release_wgrad_scratch(("_rs_a2a_bufs",), ready_event=self.rs_event)
                return outputs, None, release_bufs

            if async_op:
                # Padding may create temporary input tensors. Without a Work handle to
                # keep them alive, record their RS-stream use so the allocator cannot
                # reuse their memory before reduce-scatter finishes.
                for tensor in wgrads:
                    tensor.record_stream(rs_stream)

            if len(wgrads) == 1:
                nvtx_range_push(f"{nvtx_label}.gtp_rs")
                out, _ = reduce_scatter_along_first_dim(
                    wgrads[0], self.group, async_op=False, output=out_buffers[0]
                )
                nvtx_range_pop(f"{nvtx_label}.gtp_rs")
                outputs = [out]
            else:
                outputs = []
                nvtx_range_push(f"{nvtx_label}.batched_gtp_rs")
                # reduce_scatter_tensor uses fast-path coalescing. Adding device coalescing
                # can create an outer Work that retains input tensors across graph replay.
                with torch.distributed._coalescing_manager(group=self.group, async_ops=False):
                    for out_buffer, tensor in zip(out_buffers, wgrads):
                        out, _ = reduce_scatter_along_first_dim(
                            tensor, self.group, output=out_buffer
                        )
                        outputs.append(out)
                nvtx_range_pop(f"{nvtx_label}.batched_gtp_rs")

            if async_op:
                # Record completion at issue time (mirrors AG): recording at wait time on
                # rs_stream would order this weight's events behind later weights' RS on the
                # same stream and stall deferred lag-1 finalization.
                self._record_wgrad_ring_slots_ready()
                self.rs_event.record()
                self._rs_completion_recorded = True

            return outputs, None, release_bufs

    def _prepare_wgrad_reduce_scatter_inputs(self, wgrads):
        """Split each wgrad into what the reduce-scatter sends and what to free once it
        completes -> (send_bufs, release_bufs), both index-aligned with self._weights.

        Ring slots are sent but never released (their addresses must stay stable across
        iterations); the wgrad that fed them is released instead. A symmetric send
        buffer is both sent and released (ownership transfer). Plain wgrads are sent
        as-is (padded by copy if needed) and released themselves.
        """
        send_bufs = []
        release_bufs = []
        for weight, wgrad in zip(self._weights, wgrads):
            slot = getattr(weight, "_gtp_graph_wgrad_ring_slot", None) or getattr(
                weight, "_gtp_eager_wgrad_ring_slot", None
            )

            if slot is None:

                # With symmetric memory registration, send the padded parent tensor of the
                # logical view that get_wgrad_tensor handed the GEMM.
                if uses_gtp_symm_pool(weight.group, collective="rs"):
                    symm_slot = weight._wgrad_symm_slot
                    weight._wgrad_symm_slot = None
                    if symm_slot is None:
                        # wgrad.dtype on purpose: a foreign wgrad reduce-scatters in its own
                        # dtype (upstream behavior); main_grad.add_ upcasts on mismatch.
                        symm_slot = _alloc_symmetric_wgrad_buffer(weight, wgrad.dtype, wgrad.device)

                    # Alias check and copy
                    if wgrad.data_ptr() != symm_slot.data_ptr():
                        symm_slot[: weight._unsharded_shape[0]].copy_(wgrad)
                        if not _chain_is_graphed(self.chain_id):
                            copy_complete_event = torch.cuda.Event()
                            copy_complete_event.record()
                            _wgrad_pool_put(wgrad, ready_event=copy_complete_event)

                    send_bufs.append(symm_slot)
                    release_bufs.append(symm_slot)
                    continue

                release_bufs.append(wgrad)
                if weight.pad_length > 0:
                    wgrad = torch.nn.functional.pad(wgrad, (0, 0, 0, weight.pad_length))
                send_bufs.append(wgrad)
                continue

            register_capture_wgrad_ring_slot(slot, weight)
            logical_view = slot.tensor[: weight._unsharded_shape[0]]
            if tuple(wgrad.shape) != tuple(logical_view.shape):
                raise RuntimeError(
                    f"GTP wgrad shape {tuple(wgrad.shape)} does not match ring view "
                    f"{tuple(logical_view.shape)} for {weight._debug_name}"
                )
            if wgrad.data_ptr() != logical_view.data_ptr():
                if isinstance(slot, EagerWgradRingSlot):
                    slot.wait_for_reader()
                logical_view.copy_(wgrad)
            if isinstance(slot, EagerWgradRingSlot):
                slot.rs_owner = self
            send_bufs.append(slot.tensor)
            release_bufs.append(wgrad)

        return send_bufs, release_bufs

    def wgrad_reduce_scatter(self, wgrad, nvtx_label=None, async_op=None, collect_at_fence=False):
        """Reduce-scatter wgrad(s): sync for the last weight, async+deferred for others.
        Accepts a single tensor (non-routed) or a list (routed experts).

        An async RS is drained (added into main_grad) when its chain issues the next one, or
        collected at the fence. ``collect_at_fence`` (the accumulated flush) skips the former: it
        waits for the fence or for this weight's next RS.

        Returns:
            None for a single weight. For routed experts, a list or tuple of
            Nones matching the input count. The real grads are in main_grad.
        """
        batched = isinstance(wgrad, (list, tuple))
        wgrads = list(wgrad) if batched else [wgrad]
        weights = self._weights

        if self._wgrad_accum_buf is not None and wgrads[0] is self._wgrad_accum_buf:
            # Identity, not just "accumulating": only a wgrad that IS the buffer was summed
            # into it. Anything else (autograd's own grad_output) must still reduce now.
            ret = None  # accumulation is single-weight; the batched shape is unreachable
            if self._wgrad_accum_window.ready_to_reduce:
                # Sum complete: fire the one RS HERE, with backward left to overlap it; at the
                # end-of-backward drain it would be fully exposed.
                self.flush_accumulated_wgrad(async_op=None)
            return ret

        # MTP feeds embedding and output_layer into more than one GEMM per forward, so they get
        # more than one backward. The previous reduce-scatter may still be running: starting
        # another would reuse this weight's ticket, i.e. the same output buffer, and overwrite
        # the one handle we track -- discarding that gradient with no error. Finish it first.
        self._drain_own_reduce_scatter()

        if async_op is None:
            # The chain head's reduce-scatter is the last of the chain's backward: sync.
            async_op = GTP_CONFIG.async_reduction and not _is_chain_head(self)
        if async_op:
            # Async RS (not last weight — deferred finish). Pre-RS work on caller; NCCL wrap
            # lives at the collective site inside _reduce_scatter (mirrors the AG prefetch sites).
            _, rs_handle, release_bufs = self._reduce_scatter(
                wgrads, async_op=True, nvtx_label=nvtx_label
            )
            self._wgrad_rs_handle = GTPShardHandle(rs_handle, weights)
            # Cannot recycle yet: the async RS is still reading these on rs_stream.
            self._wgrad_input_bufs = release_bufs
            ret = tuple([None] * len(wgrads)) if batched else None
        else:
            # Sync reduce-scatter — reached as the natural chain-head case; the RS is
            # complete on return, so the send buffers recycle immediately.
            wgrads, _, release_bufs = self._reduce_scatter(
                wgrads, async_op=False, nvtx_label=nvtx_label
            )
            self._record_wgrad_ring_slots_ready()
            nvtx_range_push(f"{nvtx_label}.gtp_wgrad_accum")
            if len(weights) == 1:
                weights[0].main_grad.add_(wgrads[0])
            else:
                torch._foreach_add_([p.main_grad for p in weights], wgrads)
            nvtx_range_pop(f"{nvtx_label}.gtp_wgrad_accum")
            result = [self._handle_megatron_grad_accum(p) for p in weights]
            # The sync RS is complete: hand the inputs to the shared release path.
            self._wgrad_input_bufs = release_bufs
            self.rs_event.record()
            self._release_wgrad_scratch(ready_event=self.rs_event)
            ret = result if batched else result[0]

        # Lag 1: drain what the chain issued before this RS (in a backward walking the chain in
        # reverse, the next weight's), then queue this one behind it.
        queue = _INFLIGHT_WGRAD_RS[self.chain_id]
        _drain_wgrad_reduce_scatters(queue)
        if async_op:
            (_INFLIGHT_WGRAD_RS_AT_FENCE if collect_at_fence else queue).append(self)
        return ret

    def _drain_own_reduce_scatter(self) -> None:
        """Finalize this weight's pending reduce-scatter, and anything queued before it."""
        for queue in (_INFLIGHT_WGRAD_RS[self.chain_id], _INFLIGHT_WGRAD_RS_AT_FENCE):
            _drain_wgrad_reduce_scatters(queue, through=self)

    def _finalize_pending_wgrad_rs(self) -> None:
        """Wait for this weight's async reduce-scatter, add it into main_grad on the current
        stream, fire grad-ready and release the output tickets. Adding on the current stream
        orders a DP collective that grad-ready dispatches after the add.
        """
        if not self._wait_reduce_scatter():
            return  # something already waited on it (e.g. a CUDA-graph runner's drain)
        # Whoever finalizes a reduce-scatter also clears its handle, so this one is not in
        # main_grad yet: a set _already_finalized is left over from an earlier one.
        self._already_finalized = False
        self.rs_event.wait()
        cache = get_global_GTP_cache()
        weights = self._weights
        wgrads = [cache.get(w._rs_ticket) for w in weights]
        nvtx_range_push(f"{self._debug_name}.gtp_wgrad_accum_deferred")
        # Only batch with _foreach_add_ when finalizing multiple (routed) weights.
        if len(weights) == 1:
            weights[0].main_grad.add_(wgrads[0])
        else:
            torch._foreach_add_([w.main_grad for w in weights], wgrads)
        nvtx_range_pop(f"{self._debug_name}.gtp_wgrad_accum_deferred")
        for w in weights:
            self._handle_megatron_grad_accum(w)
            cache.release(w._rs_ticket)

    def batched_wgrad_reduce_scatter(self, wgrad_list, nvtx_label=None):
        """Batched version of wgrad_reduce_scatter."""
        assert self.is_routed_expert and self.weight_list is not None
        return self.wgrad_reduce_scatter(wgrad_list, nvtx_label=nvtx_label)

    # ------------------------------------------------------------------
    # TransformerEngine DistributedWeight protocol. TE's fwd/bwd dispatch through these generic
    # names (see te.pytorch.distributed_weight.materialize_weights_for_forward et al.). The leader
    # param encapsulates the whole group via self._weights, so a single call covers both the Linear
    # (one weight) and GroupedLinear (routed-expert list) cases; the underlying methods already
    # return a single tensor or a list accordingly. These are thin adapters over the GTP methods.
    # ------------------------------------------------------------------
    def materialize_group_for_forward(self):
        """Protocol: all-gather the group's shard(s) for the forward GEMM."""
        return self.all_gather_and_prefetch(fwd=True)

    def materialize_group_for_backward(self, nvtx_label=None):
        """Protocol: re-materialize the group's weight(s) for the backward GEMMs."""
        return self.all_gather_and_prefetch_bwd(nvtx_label=nvtx_label)

    def peek_group_for_forward(self):
        """Read the group's gathered forward weight(s) without consuming them in the chain.

        For a consumer that needs the gathered bytes ahead of the GEMM (the virtual-expert weight
        push); ``materialize_group_for_forward`` must still follow at the GEMM and hands out the
        same buffers. See ``_peek``.
        """
        return self._peek("fwd")

    def peek_group_for_backward(self):
        """Backward counterpart of :meth:`peek_group_for_forward`."""
        return self._peek("bwd")

    def finalize_group_grads(self, wgrads, nvtx_label=None):
        """Protocol: reduce-scatter the group's freshly computed weight grad(s)."""
        return self.wgrad_reduce_scatter(wgrads, nvtx_label=nvtx_label)

    def _can_accumulate_wgrad(self) -> bool:
        """Eligibility, not state: opted in, and not on a graphed or ring-slot path.

        Whether it IS accumulating right now is ``_wgrad_accum_buf is not None``.
        """
        if not self._wgrad_accum_enabled:
            return False
        # A graph bakes in the schedule and the ring slot owns its own lifecycle.
        if _chain_is_graphed(self.chain_id) or torch.cuda.is_current_stream_capturing():
            return False
        return getattr(self, "_gtp_graph_wgrad_ring_slot", None) is None

    def record_wgrad_forward(self) -> None:
        """Track output-head uses for reduction within the current accumulation window."""
        if self._can_accumulate_wgrad():
            self._wgrad_accum_window.record_forward(grad_enabled=torch.is_grad_enabled())
            _GTP_PENDING_WGRAD_ACCUM.add(self)

    def record_wgrad_consume(self, buf) -> bool:
        """Record this backward; True if it should ADD into ``buf`` rather than overwrite.

        False on the first -- that overwrite IS the zero-fill. Taking ``buf`` here, not in
        get_wgrad_tensor, is what makes _buf mean exactly "a flush is owed".
        """
        if not self._can_accumulate_wgrad():
            return False
        self._wgrad_accum_window.record_backward()
        first = self._wgrad_accum_buf is None
        self._wgrad_accum_buf = buf
        _GTP_PENDING_WGRAD_ACCUM.add(self)
        return not first

    def flush_accumulated_wgrad(self, async_op=False):
        """Reduce-scatter the accumulated wgrad once and fold it into main_grad.

        Clearing _buf first closes the window AND lets wgrad_reduce_scatter run its ordinary
        path. async_op: None = that path's own rule, False = forced sync for the fence, which
        has already drained the async comms. An async flush is collected at the fence (or drained by
        this weight's next RS), so the rest of backward hides it.
        """
        if self._wgrad_accum_buf is None:
            return
        wgrad = self._wgrad_accum_buf
        self._wgrad_accum_buf = None
        label = f"{self._debug_name}.gtp_wgrad_accum_flush"
        return self.wgrad_reduce_scatter(
            wgrad, nvtx_label=label, async_op=async_op, collect_at_fence=True
        )

    def grad_buffer(self):
        """Protocol: the wgrad accumulation scratch buffer for this weight."""
        return self.get_wgrad_tensor()

    def get_data_tensors(self):
        """Expose self as the lone data tensor for TE's offload-marking interface.

        TE's mark_activation_offload treats any non-plain tensor as a storage wrapper and calls
        get_data_tensors() on it; a sharded param has no inner buffers, so it is its own.
        """
        return (self,)

    def __torch_function__(self, func, types, args=(), kwargs=None):
        """Subclass-preserving dispatch for ``detach`` (other ops fall through)."""
        del types  # required by protocol, unused here
        if kwargs is None:
            kwargs = {}

        if func is torch.Tensor.detach:
            with torch._C.DisableTorchFunctionSubclass():
                # Perform the raw detach
                result = func(*args, **kwargs)
            # Re-wrap it in your subclass so PyTorch is happy
            return result.as_subclass(type(self))

        # 2. For everything else (add, mul, etc.), be transparent/decay.
        with torch._C.DisableTorchFunctionSubclass():
            return func(*args, **kwargs)


@dataclass
class _TicketSlot:
    """Internal slot backing a persistent reduce-scatter ticket in the GTP buffer cache."""

    key: tuple  # cache key (shape, dtype, ...)
    param: "GTPShardedParam"  # for lazy allocation metadata
    dtype: object  # torch.dtype
    chain_id: str = GTPChain.GRAPHED.value  # chain this slot belongs to
    buf: Optional[torch.Tensor] = field(default=None)  # None when released or after clear()


class GTPWeightCache:
    """Ticket-based buffer pool for GTP reduce-scatter outputs; allocates gather buffers too.

    - reserve(param, dtype) → ticket: assign a persistent ticket (no buffer yet).
    - get(ticket) → buffer: return the buffer, lazily (re)allocating from pool or fresh.
    - release(ticket): return the buffer to the pool; ticket stays valid.
    - clear(): drop all buffers/pools; tickets stay valid, next get() allocates fresh.
    - allocate_gather_buffer: one all-gather output buffer (owned by a chain's _GatherBuffer).
    """

    # Bytes per element for known dtypes (for logging). Add entries when GTP caches buffers of
    # new quantized dtypes supported by TE's public Python DType enum.
    _BYTES_PER_ELEMENT = {
        torch.bfloat16: 2,
        torch.float16: 2,
        torch.float32: 4,
        te.pytorch.DType.kFloat4E2M1: 0.5,
        te.pytorch.DType.kFloat8E4M3: 1,
        te.pytorch.DType.kFloat8E5M2: 1,
    }

    def __init__(self):
        self._pool: Dict[tuple, List[torch.Tensor]] = defaultdict(list)
        self._slots: Dict[int, _TicketSlot] = {}
        self._next_ticket: int = 0
        self._total_bytes: int = 0  # running total of allocated bytes

    @staticmethod
    def _buf_bytes(shape, dtype) -> int:
        """Estimate buffer size in bytes."""
        numel = 1
        for d in shape:
            numel *= d
        if dtype not in GTPWeightCache._BYTES_PER_ELEMENT:
            raise KeyError(
                f"GTPWeightCache._buf_bytes: unknown dtype {dtype!r}.  "
                "Add it to GTPWeightCache._BYTES_PER_ELEMENT with its bytes-per-element."
            )
        return int(numel * GTPWeightCache._BYTES_PER_ELEMENT[dtype])

    def _allocate_buffer(
        self, param: "GTPShardedParam", dtype, reduce_scatter, fwd
    ) -> torch.Tensor:
        if reduce_scatter:
            out_shape = param._sharded_padded_shape
        else:
            out_shape = param._unsharded_shape_padded

        chain_id = getattr(param, "chain_id", GTPChain.UNGRAPHED.value)
        # All-gather outputs go into the group's registered pool so the gather runs on
        # symmetric kernels; otherwise (reduce-scatter outputs, or no registration) keep
        # the CUDA-graph pool routing. Buffers are persistent and first allocated during
        # eager warmup, so a graphed chain replays stable pool addresses either way.
        if not reduce_scatter and uses_gtp_symm_pool(param.group, collective="ag"):
            alloc_ctx = gtp_symm_pool_ctx(param.group)
        else:
            alloc_ctx = cuda_graph_pool_allocation(_chain_is_graphed(chain_id))
        with alloc_ctx:
            if not isinstance(dtype, torch.dtype):
                # Use the gather quantizer copy: mutating the param's own quantizer usage
                # would corrupt the optimizer's quantize_ update direction (frozen weights).
                quantizer = getattr(param, "_gtp_gather_quantizer", None) or param._quantizer
                assert quantizer is not None
                quantizer.set_usage(rowwise=fwd, columnwise=not fwd)

                buf = quantizer.make_empty(
                    out_shape, dtype=torch.bfloat16, device=torch.cuda.current_device()
                )
            else:
                buf = torch.empty(
                    out_shape,
                    dtype=dtype,
                    device=param.device,
                    memory_format=torch.contiguous_format,
                )

        buf_bytes = self._buf_bytes(out_shape, dtype)
        self._total_bytes += buf_bytes
        dtype_str = (
            str(dtype) if isinstance(dtype, torch.dtype) else getattr(dtype, "name", str(dtype))
        )
        op_str = "RS(grad)" if reduce_scatter else ("AG(fwd)" if fwd else "AG(bwd)")
        log_single_rank(
            logger,
            logging.INFO,
            f"[GTP Cache] +{buf_bytes / 1024**2:.1f} MB  (shape={out_shape}, dtype={dtype_str})  "
            f"total={self._total_bytes / 1024**2:.1f} MB  param: {param._debug_name} "
            f"op: {op_str}",
        )
        return buf

    def allocate_gather_buffer(self, param: "GTPShardedParam", dtype, fwd: bool) -> torch.Tensor:
        """Allocate one all-gather output buffer (rowwise layout for ``fwd``, else columnwise)."""
        return self._allocate_buffer(param, dtype, reduce_scatter=False, fwd=fwd)

    def reserve(self, param: "GTPShardedParam", dtype) -> int:
        """Assign a persistent reduce-scatter ticket.  No buffer is allocated until ``get()``."""
        ticket = self._next_ticket
        self._next_ticket += 1
        self._slots[ticket] = _TicketSlot(
            key=param._rs_cache_key(dtype),
            param=param,
            dtype=dtype,
            chain_id=getattr(param, "chain_id", GTPChain.UNGRAPHED.value),
        )
        return ticket

    def get(self, ticket: int) -> torch.Tensor:
        """Return the buffer for *ticket*, lazily allocating if needed."""
        slot = self._slots[ticket]
        if slot.buf is None:
            pool = self._pool[slot.key]
            slot.buf = (
                pool.pop()
                if pool
                else self._allocate_buffer(slot.param, slot.dtype, reduce_scatter=True, fwd=False)
            )
        return slot.buf

    def release(self, ticket: int):
        """Release an eager ticket's buffer to the pool; the ticket stays valid.

        Captured tickets keep exclusive ownership: independently replayed graphs may overlap, so a
        captured RS output must not be recycled into another fixed-address ticket, and keeps a
        stable address across replays.
        """
        slot = self._slots[ticket]
        if slot.buf is None or _chain_is_graphed(slot.chain_id):
            return
        # Use identity check — tensor == tensor returns a multi-element bool tensor
        # which crashes in a boolean context ("Boolean value of Tensor is ambiguous").
        if not any(b is slot.buf for b in self._pool.get(slot.key, [])):
            self._pool[slot.key].append(slot.buf)
        # Returning the buffer relinquishes this ticket's ownership. Clear its reference so the
        # next get() must check out a buffer again. Otherwise, another ticket can acquire this
        # buffer and leave an RS result pending, while this ticket reuses its stale reference
        # and overwrites that result.
        slot.buf = None

    def clear(self):
        """Drop all buffers; tickets remain valid and lazily re-allocate on next get()."""
        for slot in self._slots.values():
            slot.buf = None
        self._pool.clear()
        self._total_bytes = 0


def get_global_GTP_cache() -> GTPWeightCache:
    """Get or lazily create the global cache instance."""
    global _GTP_CACHE
    if _GTP_CACHE is None:
        _GTP_CACHE = GTPWeightCache()
    return _GTP_CACHE


def wait_async_comms(
    chain_id: str = None,
    finalize_after_drain: bool = False,
    params: Optional[List[GTPShardedParam]] = None,
    *,
    graphed_only: bool = False,
):
    """Drain in-flight GTP wgrad reduce-scatters.

    All-gathers need no draining: each records its gather buffer's ready event where it is issued,
    and every reader waits on that event. Ordinary reduce-scatters also dispatch directly on
    ``rs_stream`` and record ``rs_event`` at issue, so draining them only retires host tracking;
    only a deferred FP32-accumulation reduce-scatter still carries a Work handle. During CUDA
    graph capture these events belong to the producer graph; partial graphs use ``external=True``
    events, whose record and wait nodes keep the dependency between separately captured graphs at
    replay (the host launches the producer graph first). Full-iteration graphs use internal events,
    exposing the dependencies to capture-time allocator reuse. When requested, an RS result is
    also accumulated into ``main_grad`` before graph completion.

    Args:
        chain_id: If specified, only drain params on this chain.
        graphed_only: Drain all captured chains, including separate grouped-expert
            FC1 and FC2 chains.
        finalize_after_drain: After RS drain, also accumulate wgrad into
                 main_grad. Runs main_grad.add_ on rs_stream (right after
                 NCCL RS) so it starts during AG drain rather than after,
                 avoiding SM-saturation that blocks cross-graph overlap.
                 Falls back to caller-stream accumulation if no RS handle.
        params: If specified, drain only the listed parameters' async work instead of the
                process-global in-flight set.

    Per-param side effect: ``_already_finalized = True`` if an RS result was finalized.
    """
    comm_params = list(_inflight_comm_params) if params is None else params
    for param in comm_params:
        param_chain_id = getattr(param, "chain_id", GTPChain.UNGRAPHED.value)
        if graphed_only and not _chain_is_graphed(param_chain_id):
            continue
        if chain_id is not None and param_chain_id != chain_id:
            continue
        had_rs = param._wgrad_rs_handle is not None
        rs_was_in_scope = (
            had_rs if params is not None else any(w._rs_ticket is not None for w in param._weights)
        )
        param._wait_reduce_scatter(finalize_grad=finalize_after_drain)
        # Fallback inline-accumulation: only when finalize is requested, _wait_reduce_scatter
        # didn't already finalize, and an RS actually ran (rs_ticket set). Skips params a capture
        # tracked only for their all-gathers (no wgrad).
        need_fallback_accumulation = (
            finalize_after_drain
            and rs_was_in_scope
            and not getattr(param, "_already_finalized", False)
        )
        if need_fallback_accumulation:
            cache = get_global_GTP_cache()
            param.rs_event.wait()
            for w in param._weights:
                wgrad_rs = cache.get(w._rs_ticket)
                w.main_grad.add_(wgrad_rs)
                cache.release(w._rs_ticket)
                if hasattr(w, "grad_added_to_main_grad"):
                    w.grad_added_to_main_grad = True
            param._already_finalized = True


@dataclass
class BatchedNVFP4AllGatherAsyncHandle:
    """Handle for batched asynchronous NVFP4 all-gathers."""

    output_handles: List[_NVFP4AllGatherAsyncHandle]
    outer_async_handle: torch.distributed.Work
    _synchronized: bool = False

    def wait(self) -> None:
        """Wait for the async operation to complete and post-process the tensor."""
        if self._synchronized:
            return
        self.outer_async_handle.wait()
        # Fixes interleaved data for transposed tensor/scale inv and pads scale inv if needed.
        for output_handle in self.output_handles:
            if output_handle is not None:
                assert output_handle.async_handle is None
                output_handle.wait()
                # release any tensor references just in case
                output_handle.output = None
                output_handle.columnwise_data_interleaved = None
                output_handle.columnwise_scale_inv_interleaved = None

        self._synchronized = True


def grouped_gather_along_first_dim(
    weights: list,
    process_group,
    async_op: bool = False,
    quantizers: list = None,
    output_tensors: list = None,
):
    """All-gather multiple weights in one coalesced op; handles NVFP4 post-processing for both
    sync and async paths."""
    # Determine device from first weight.
    inp = weights[0]
    if isinstance(inp, NVFP4TensorStorage):
        device = (
            inp._rowwise_data.device
            if inp._rowwise_data is not None
            else inp._columnwise_data.device
        )
    else:
        device = inp.device

    weights_all = []
    weight_handles = []
    with torch.distributed._coalescing_manager(
        group=process_group, device=device, async_ops=async_op
    ) as gather_coalescing_manager:
        for i, weight in enumerate(weights):
            weight_all, weight_handle = gather_along_first_dim(
                weight,
                process_group,
                quantizer=quantizers[i],
                output_tensor=output_tensors[i] if output_tensors is not None else None,
                external_coalescing=True,
            )
            weights_all.append(weight_all)
            weight_handles.append(weight_handle)

    if async_op:
        handle = gather_coalescing_manager
        has_nvfp4_handles = any(isinstance(wh, _NVFP4AllGatherAsyncHandle) for wh in weight_handles)
        if has_nvfp4_handles:
            handle = BatchedNVFP4AllGatherAsyncHandle(weight_handles, handle)
    else:
        for wh in weight_handles:
            if isinstance(wh, _NVFP4AllGatherAsyncHandle):
                wh.wait()
        handle = None

    return weights_all, handle


class GTPEmbeddingWeight(torch.autograd.Function):
    """All-gather the embedding weight across the GTP group in forward, reduce-scatter its
    gradient in backward.

    The weight is stored sharded along the vocab dimension; this materializes the full weight
    for the lookup and distributes the gradient back to the shard.
    """

    @staticmethod
    def forward(ctx, weight):
        """All-gather the full embedding weight across the GTP group for the lookup."""
        ctx.save_for_backward(weight)
        return weight.all_gather_and_prefetch(fwd=True)

    @staticmethod
    def backward(ctx, grad_output):
        """Reduce-scatter the gradient back to this rank's vocab-dim shard."""
        (weight,) = ctx.saved_tensors
        # Autograd returns the embedding gradient in the parameter's dtype. Promote it
        # before mean scaling and reduce-scatter when accumulating into FP32 main_grad.
        main_grad = getattr(weight, "main_grad", None)
        if (
            main_grad is not None
            and main_grad.dtype == torch.float32
            and grad_output.dtype in (torch.float16, torch.bfloat16)
        ):
            grad_output = _wgrad_pool_get(
                tuple(grad_output.shape), torch.float32, grad_output.device
            ).copy_(grad_output)
        return weight.wgrad_reduce_scatter(grad_output)


def reset_gtp_state():
    """Clear the process-global GTP prefetch-chain state (_PREFETCH_CHAINS: gather buffers,
    first-use orders, plans).

    It survives model teardown, so a GTP model rebuilt in-process would inherit stale chain
    positions and gather buffers. Call once before the per-chunk classify_gtp_chains loop;
    resetting inside it would discard earlier chunks' runtime state. No-op on a fresh process.
    """
    _PREFETCH_CHAIN_METADATA.clear()
    _PREFETCH_CHAIN_METADATA.update(_DEFAULT_PREFETCH_CHAIN_METADATA)
    _PREFETCH_CHAINS.clear()
    _ITERATION_START_PENDING[0] = False
    # A backward that never reached the fence leaves entries pointing at a torn-down model, and
    # a surviving _buf would make the next iteration's first backward ADD onto a stale sum.
    for param in _GTP_PENDING_WGRAD_ACCUM:
        param._wgrad_accum_buf = None
        param._wgrad_accum_window.reset()
    _GTP_PENDING_WGRAD_ACCUM.clear()
    _INFLIGHT_WGRAD_RS.clear()
    _INFLIGHT_WGRAD_RS_AT_FENCE.clear()
    clear_graph_wgrad_rings()
    clear_eager_wgrad_rings()
    for param in _GTP_PARAMS:
        for attr in (
            "_gtp_graph_wgrad_ring_slot",
            "_gtp_graph_wgrad_ring_view",
            "_gtp_eager_wgrad_ring_slot",
        ):
            if hasattr(param, attr):
                delattr(param, attr)


def _destroy_gtp_state():
    """Drop the ending lifetime's parameters, tickets and streams after graphs are released.

    Discard unfinished gradient accumulation without issuing new collectives: its groups
    are about to be destroyed (or were already aborted during failure recovery). Model
    construction's reset_gtp_state() intentionally preserves tickets, so it cannot perform
    this full cleanup while building another pipeline chunk.
    """
    global _GTP_CACHE
    reset_gtp_state()
    _GTP_PARAMS.clear()
    _inflight_comm_params.clear()
    _GTP_CACHE = None
    _AG_STREAMS.clear()
    _RS_STREAMS.clear()
    _wgrad_buf_pool.clear()
    set_cuda_graph_modules(None)
    set_cuda_graph_mempool(None, None)


register_model_parallel_teardown(TeardownStage.RESET_STATE, _destroy_gtp_state)


# ------------------------------------------------------------------------
# Distributed-checkpointing helpers
# ------------------------------------------------------------------------
# GTP shards axis 0 on top of TP, but the vanilla utils helpers only know TP, so their offsets
# miss the GTP slice. The helper below detects GTPShardedParam per-tensor and composes TP × GTP
# into one axis-0 offset (or two offsets), with replica_id = the DP-with-GTP-with-CP rank.


def gtp_replica_rank(param, explicit_group=None):
    """Rank of this process among the true replicas of ``param``'s GTP shard.

    The replicas of a GTP shard are the data-parallel peers EXCLUDING the gtp_remat axis
    (gtp_remat peers hold *different* shards). Electing over a gtp_remat-inclusive group would
    leave every shard but one without a writer, so the group must be known to exclude it. Which
    data-parallel axis applies depends on the param: a routed-expert weight (``allreduce=False``)
    is replicated over EXPERT DP (``expt_dp``), a dense weight over ``dp_cp``. Resolution order:

    1. ``explicit_group`` passed by the caller,
    2. ``param.gtp_replica_group``, stamped at wrap time from the caller's collection
       (``expt_dp`` for expert modules, ``dp_cp`` otherwise),
    3. the MPU globals, picking the expert or dense axis by the param's ``allreduce`` tag.

    A caller on an explicit process-group grid that never initializes ``parallel_state`` must
    supply that group in its collection; step 3 cannot serve it and raises instead of guessing.
    """
    from megatron.core.utils import get_pg_rank  # noqa: E402

    group = (
        explicit_group if explicit_group is not None else getattr(param, 'gtp_replica_group', None)
    )
    if group is not None:
        return get_pg_rank(group)

    from megatron.core import parallel_state  # noqa: E402

    if parallel_state.is_initialized():
        if not getattr(param, 'allreduce', True):  # routed-expert weight
            return parallel_state.get_expert_data_parallel_rank(with_gtp_remat=False)
        return parallel_state.get_data_parallel_rank(
            with_context_parallel=True, with_gtp_remat=False
        )
    if not (torch.distributed.is_available() and torch.distributed.is_initialized()):
        return 0  # single-process save: this rank is the only replica.
    raise RuntimeError(
        "GTP distributed checkpointing needs the gtp_remat-excluded DP x CP group to elect a "
        "shard writer, but parallel_state is not initialized and the param carries no "
        "gtp_replica_group. Pass a pg_collection containing `dp_cp` when building the model "
        "(it is stamped onto GTP params at wrap time)."
    )


def make_sharded_tensors_for_checkpoint_with_gtp_remat(
    state_dict,
    prefix,
    tensor_parallel_layers_axis_map=None,
    sharded_offsets=(),
    extra_state_suffix="_extra_state",
    *,
    tp_group,
    dp_cp_group,
    intra_dp_cp_group=None,
):
    """GTP-aware analogue of make_sharded_tensors_for_checkpoint.

    Per-tensor (is_gtp_param): GTP tensors layer the axis-0 GTP split on the vanilla offsets (FP8
    shards dequantized to BF16 for save); non-GTP tensors delegate to the vanilla helper unchanged,
    so this is zero-cost when GTP is inactive.

    ``intra_dp_cp_group`` optionally overrides the replica group behind the replica_ids of the
    GTP-REPLICATED entries here (bias / extra_state); it must EXCLUDE the gtp_remat axis. Left
    None, the group is taken from the params themselves. GTP-sharded tensors elect their writer
    inside :func:`make_tp_sharded_tensor_for_checkpoint`, always off their own stamped group.
    See :func:`gtp_replica_rank`.
    """
    from megatron.core.transformer.utils import (  # noqa: E402
        make_sharded_object_for_checkpoint,
        make_sharded_tensors_for_checkpoint,
    )
    from megatron.core.utils import (  # noqa: E402
        get_pg_rank,
        get_pg_size,
        make_sharded_tensor_for_checkpoint,
        make_tp_sharded_tensor_for_checkpoint,
    )

    # Fast path: no GTP-sharded params → defer to vanilla helper, same output.
    if not any(is_gtp_param(t) for t in state_dict.values()):
        return make_sharded_tensors_for_checkpoint(
            state_dict,
            prefix,
            tensor_parallel_layers_axis_map,
            sharded_offsets,
            extra_state_suffix=extra_state_suffix,
            tp_group=tp_group,
            dp_cp_group=dp_cp_group,
        )

    if tensor_parallel_layers_axis_map is None:
        tensor_parallel_layers_axis_map = {}

    tp_rank = get_pg_rank(tp_group)
    # All GTP params in this state_dict share the same gtp_remat_group (set by the
    # wrap hook at module init), so pick it off the first GTP shard.
    first_gtp_param = next(t for t in state_dict.values() if is_gtp_param(t))
    gtp_remat_group = first_gtp_param.group
    gtp_rank = get_pg_rank(gtp_remat_group)
    gtp_remat_size = get_pg_size(gtp_remat_group)

    # Replicate-group rank — the true replicas of a given GTP chunk live here.
    dp_replica_rank = gtp_replica_rank(first_gtp_param, intra_dp_cp_group)

    sharded_state_dict = {}
    for layer_name, tensor in state_dict.items():
        layer_key = f"{prefix}{layer_name}"
        is_gtp_weight_remat = is_gtp_param(tensor)

        if layer_name.endswith(extra_state_suffix):
            # ShardedObject (extra_state metadata): GTP-REPLICATED across the GTP group. Fold
            # gtp_rank into position 1 of the replica_id (PP, TP-replica-coord, DP) tuple so
            # GTP-peer ranks within the same TP slice get unique replica_ids.
            replica_id = (0, tp_rank * gtp_remat_size + gtp_rank, dp_replica_rank)
            sharded_state_dict[layer_key] = make_sharded_object_for_checkpoint(
                tensor, layer_key, sharded_offsets, replica_id=replica_id
            )
            continue

        if not is_gtp_weight_remat:
            # Non-GTPShardedParam under a GTP-active module (e.g. bias): GTP-replicated, so GTP
            # ranks would collide on the same replica_id. Inject gtp_rank into replica_id
            # position 1 (same as the GTP-sharded branch below).
            if layer_name in tensor_parallel_layers_axis_map:
                replica_id = (0, gtp_rank, dp_replica_rank)
                sharded_state_dict[layer_key] = make_tp_sharded_tensor_for_checkpoint(
                    tensor,
                    layer_key,
                    tp_axis=tensor_parallel_layers_axis_map[layer_name],
                    replica_id=replica_id,
                    prepend_offsets=sharded_offsets,
                    tp_group=tp_group,
                    dp_cp_group=dp_cp_group,
                )
            else:
                replica_id = (0, tp_rank * gtp_remat_size + gtp_rank, dp_replica_rank)
                sharded_state_dict[layer_key] = make_sharded_tensor_for_checkpoint(
                    tensor,
                    layer_key,
                    replica_id=replica_id,
                    prepend_offsets=sharded_offsets,
                    tp_group=tp_group,
                    dp_cp_group=dp_cp_group,
                )
            continue

        # Only tensors present in the axis map are also sharded across TP.
        tp_axis = tensor_parallel_layers_axis_map.get(layer_name, None)
        sharded_state_dict[layer_key] = make_tp_sharded_tensor_for_checkpoint(
            tensor,
            layer_key,
            tp_axis=tp_axis if tp_axis is not None else 0,
            replica_id=None if tp_axis is not None else (0, tp_rank, dp_replica_rank),
            prepend_offsets=sharded_offsets,
            tp_group=tp_group if tp_axis is not None else None,
            dp_cp_group=dp_cp_group,
        )

    return sharded_state_dict
