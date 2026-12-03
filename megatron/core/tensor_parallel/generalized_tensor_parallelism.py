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

Materialization uses a per-weight prefetch chain + ticket-based buffer cache
co-designed for CUDA graph capture/replay. Quantized AG (FP8 / MXFP8 / NVFP4)
composes with the sharding for compounding bandwidth reduction.

See ``docs/api-guide/core/generalized_tensor_parallel.md`` for design and usage.
"""

from __future__ import annotations

import logging
import math
import re
from collections import defaultdict
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Dict, Iterable, List, Optional, Tuple

import torch
from packaging.version import Version

from megatron.core.tensor_parallel import gtp_wgrad_stream
from megatron.core.tensor_parallel.gtp_cuda_graphs import (
    allocate_graph_wgrad_rings,
    clear_graph_wgrad_rings,
    cuda_graph_pool_allocation,
    register_capture_comm,
    register_capture_params_to_ensure_ready,
    register_capture_wgrad_finalize,
    register_capture_wgrad_ring_slot,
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
    log_on_each_pipeline_stage,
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

    import transformer_engine_torch as tex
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
    from transformer_engine.pytorch.module.base import get_dummy_wgrad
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

    te = tex = MagicMock()
    MXFP8_BLOCK_SCALING_SIZE = NVFP4_BLOCK_SCALING_SIZE = None
    _NVFP4AllGatherAsyncHandle = MagicMock()
    gather_along_first_dim = reduce_scatter_along_first_dim = MagicMock()
    in_fp8_activation_recompute_phase = MagicMock()
    get_dummy_wgrad = MagicMock()
    QuantizedTensor = MagicMock()
    MXFP8TensorStorage = NVFP4TensorStorage = MagicMock()
    MXFP8Quantizer = MagicMock()
    nvtx_range_pop = nvtx_range_push = round_up_to_nearest_multiple = MagicMock()
    HAVE_TE = False

# TE's name says fp8, but the flag it returns is set for BF16 activation recompute too (the
# FP8-gated helper is `is_fp8_activation_recompute_enabled`). Alias it so call sites read right.
in_activation_recompute_phase = in_fp8_activation_recompute_phase


class GTPChain(str, Enum):
    """Prefetch chain identifier for n GTPShardedParam.

    GRAPHED   — fwd/bwd captured by a CUDA graph (MLM _CudaGraphRunner).
    UNGRAPHED — fwd/bwd runs eagerly.

    Chains never cross-link (prev_w/next_w stay within one chain). See
    _classify_param_chain for the GRAPHED/UNGRAPHED rule.
    """

    GRAPHED = "GTP_graphed"
    UNGRAPHED = "GTP_ungraphed"


# One-block-ahead prefetch for routed grouped experts (see docs §3.4 "Grouped-expert chains"):
#   - own chain per weight role -> next_w links the SAME role of CONSECUTIVE MoE blocks,
#     so each all-gather gets a whole block of runway instead of one GEMM;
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


def register_prefetch_chain(name: str, weights: Iterable[torch.Tensor]) -> None:
    """Assign GTP-sharded weights to a named prefetch chain before runtime initialization.

    Call after GTP wrapping (and any parameter-replacing wrappers), before
    ``classify_gtp_remat_chains`` and the first forward. Registration selects membership,
    not execution order: warmup discovers forward/backward and recompute links. It does
    not enable sharding, change collective grouping, or allocate a communication stream.
    Model initialization registers default chains for weights without an override.

    Args:
        name: Logical chain name, containing letters, digits, underscores, dots or hyphens.
        weights: GTP-sharded weights. For a grouped projection, pass its leading weight
            (``weight0``); all local-expert weights in its existing ``weight_list`` are
            assigned together. Passing the complete group is also supported. An empty
            selection is a no-op, e.g. when an optional sharding policy is disabled.

    Raises:
        ValueError: Invalid name, conflicting membership, mixed dense/grouped weights,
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
        if (
            getattr(weight, "_gtp_chain_classified", False)
            or weight.prefetch_initialized
            or weight._recompute_initialized
        ):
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


def _registered_chain_id(param, default_chain: str) -> str:
    """Resolve explicit membership while retaining the default capture boundary."""
    name = getattr(param, "_gtp_prefetch_chain_name", None)
    if name is None:
        return default_chain
    graphed = _chain_is_graphed(default_chain)
    chain_id = f"GTP_registered_{name}_{_graphness_suffix(graphed)}"
    metadata = _PrefetchChainMetadata(param.is_routed_expert, graphed, id(param.group))
    previous = _PREFETCH_CHAIN_METADATA.get(chain_id)
    if previous is not None and previous != metadata:
        raise ValueError(f"Prefetch chain {name!r} mixes weight kinds or process groups")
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


# A weight's main-stack block is its entry in the decoder's layer list. A shortcut-connected
# MoE block (a mixer layer and the MoE after it) is one entry. Heads (embedding, output_layer)
# and MTP blocks have no block and keep their per-weight gathers.
_MAIN_STACK_BLOCK_RE = re.compile(r"(?:^|\.)decoder\.layers\.(\d+)\.")


def _main_stack_block(param_name: str) -> Optional[int]:
    """Return the index of the main-stack block owning ``param_name``, or None outside it."""
    if "mtp" in param_name:
        return None
    match = _MAIN_STACK_BLOCK_RE.search(param_name)
    return int(match.group(1)) if match else None


def classify_gtp_chains(model) -> None:
    """Walk model.named_parameters() and set chain_id on every GTPShardedParam.

    Call once at init, AFTER set_cuda_graph_modules() and BEFORE the first fwd of any
    graphed param. Raises if an already-initialized param would be reclassified into a
    different chain (its prev/next links are already wired into the wrong list).

    With ``GTP_CONFIG.block_weight_gather``, also tags every eager main-stack weight with its
    gather block (block index, process group), which ``_gather_batch_members`` uses to gather a
    block in one call, and pairs the routed fc1/fc2 weights of each block as partners. Warns
    when it tags none (every main-stack layer CUDA-graphed, or no ``decoder.layers``), and with
    ``GTP_CONFIG.block_entry_gather`` when it tags no dense weight.
    """
    conflicts = []
    routed_leaders = defaultdict(list)
    tagged = dense_tagged = False
    for name, param in model.named_parameters():
        if not is_gtp_param(param):
            continue
        target = _registered_chain_id(param, _classify_param_chain(name))
        if param.prefetch_initialized and param.chain_id != target:
            conflicts.append((name, param.chain_id, target))
            continue
        param.chain_id = target
        param._gtp_chain_classified = True

        if _FULL_ITERATION and not param.prefetch_initialized:
            # All producers and consumers belong to one graph. Internal events expose
            # their ordering to graph-pool reuse; partial graphs need external handoffs.
            param.ag_event = torch.cuda.Event()
            param._recompute_ag_event = torch.cuda.Event()
            param.rs_event = torch.cuda.Event()

        # Bwd-prefetch opt-out: embedding weight needs no bwd AG (wgrad is a
        # scatter-add on sharded rows, input has no dgrad) — saves one collective.
        if "embedding" in name:
            param._need_weight_prefetch_bwd = False

        block = _main_stack_block(name) if GTP_CONFIG.block_weight_gather else None
        if block is not None and not _chain_is_graphed(target):
            param._gather_block = (block, id(param.group))
            tagged = True
            if not (_chain_is_grouped(target) or param.is_routed_expert):
                dense_tagged = True
            if param.weight_list is not None and _chain_is_grouped(target):
                routed_leaders[param._gather_block].append(param)
    for leaders in routed_leaders.values():
        if len(leaders) == 2:
            leaders[0]._gather_partner, leaders[1]._gather_partner = leaders[1], leaders[0]
    if GTP_CONFIG.block_weight_gather and not tagged:
        log_single_rank(
            logger,
            logging.WARNING,
            "gtp_remat_block_weight_gather: no eager main-stack (decoder.layers) GTP_remat "
            "weight (every layer is CUDA-graphed), so every weight keeps its own gather",
        )
    if GTP_CONFIG.block_entry_gather and not dense_tagged:
        log_single_rank(
            logger,
            logging.WARNING,
            "gtp_remat_block_entry_weight_gather: no eager dense main-stack GTP_remat weight "
            "(every dense layer is CUDA-graphed), so no gather is issued at a layer entry",
        )
    if conflicts:
        raise RuntimeError(
            "classify_gtp_chains: the following params were already chain-initialized "
            "with a different chain_id than the classifier would assign — this means "
            "their chain links are already wired into the wrong list. Move classification "
            "earlier in init. Conflicts: "
            + ", ".join(f"{n}: {old!r}->{new!r}" for n, old, new in conflicts[:3])
            + ("..." if len(conflicts) > 3 else "")
        )


class GTPWeightState(Enum):
    """State of a GTPShardedParam's AG / RS lifecycle (debug / stale-read guard)."""

    NONE = "NONE"  # Sharded, no pending operation
    ASYNC_WAIT = "ASYNC_WAIT"  # Async all-gather in progress
    DATA_READY = "DATA_READY"  # Async all-gather complete, result in cache
    DATA_READY_SYNC = "DATA_READY_SYNC"  # Sync all-gather complete, result in cache


# Global GTP buffer cache (persists across clear(); never set to None after creation).
_GTP_CACHE = None
_GTP_PARAMS = []

# Weights holding their step's gather (see GTPShardedParam._hold_gather). Released at the grad
# reduction fence, before the optimizer changes the shards.
_GTP_HELD_GATHERS: set = set()


def _release_held_gathers() -> None:
    """Drop every weight's held gather (at the end of the step's backward)."""
    for param in _GTP_HELD_GATHERS:
        param._held_gather = None
    _GTP_HELD_GATHERS.clear()


# Forward-phase lookahead gathers (see GTPShardedParam._issue_lookahead). A forward phase runs
# from begin_gtp_forward() to the first output-layer consume; its non-recompute consumes are
# numbered from 1 in "seq", and "last" is the weight consumed at "seq". "idle_fences" counts the
# grad reduction fences reached before any lookahead was learned (a warning at the second).
_FWD_CONSUMES = {"seq": 0, "phase": False, "last": None, "idle_fences": 0}
# Learned from on-demand forward-phase consumes: the seq of the consume that issues a lookahead
# -> [(issuing weight, target weight)].
_LOOKAHEAD_AT: Dict[int, list] = {}
# Weights holding an issued lookahead gather that their consume has not taken yet.
_GTP_LOOKAHEADS: set = set()


def begin_gtp_forward() -> None:
    """Mark the start of a model forward: its forward-phase consumes are numbered from here.

    A no-op unless ``GTP_CONFIG.forward_lookahead_gather`` is set.
    """
    if not GTP_CONFIG.forward_lookahead_gather:
        return
    _drop_lookaheads()
    _FWD_CONSUMES.update(seq=0, phase=True, last=None)


def _drop_lookaheads() -> None:
    """Order the current stream after, and drop, every lookahead gather no consume took."""
    stream = torch.cuda.current_stream()
    for param in _GTP_LOOKAHEADS:
        stream.wait_event(param._lookahead_event)
        param._lookahead = None
    _GTP_LOOKAHEADS.clear()


def _transient_gather_buffer(param, dtype) -> torch.Tensor:
    """Return a forward (rowwise) gather output in caching-allocator memory, outside the cache."""
    shape = param._unsharded_shape_padded
    device = torch.cuda.current_device()
    if isinstance(dtype, torch.dtype):
        return torch.empty(shape, dtype=dtype, device=device)
    quantizer = getattr(param, "_gtp_gather_quantizer", None) or param._quantizer
    quantizer.set_usage(rowwise=True, columnwise=False)
    return quantizer.make_empty(shape, dtype=torch.bfloat16, device=device)


# Global set of GTPShardedParam with in-flight async comms (AG or RS).
_inflight_comm_params: set = set()
_AG_STREAMS: Dict[str, torch.cuda.Stream] = {}
_RS_STREAMS: Dict[str, torch.cuda.Stream] = {}

# group_name -> the communicator over the same ranks that runs that group's eager wgrad
# reduce-scatters (see register_gtp_rs_group).
_GTP_RS_GROUPS: Dict[str, torch.distributed.ProcessGroup] = {}


def register_gtp_rs_group(group, rs_group) -> None:
    """Run ``group``'s eager wgrad reduce-scatters on ``rs_group``, a second communicator over
    the same ranks with its own registered symmetric window.

    One communicator runs its collectives in issue order on one NCCL stream, so a backward
    re-gather issued behind a reduce-scatter used to wait for it. On ``rs_group`` the
    reduce-scatter has its own NCCL stream, and its fold into main_grad runs on the
    reduce-scatter stream at completion (see _fold_on_rs_stream). Call before the first backward,
    after both groups' pools are registered.
    """
    _GTP_RS_GROUPS[group.group_name] = rs_group


def create_gtp_rs_group(group) -> Optional[torch.distributed.ProcessGroup]:
    """Create a second communicator over the ranks of ``group``, for register_gtp_rs_group.

    Collective over the world: every rank passes its own GTP group (or None), the rank lists
    are exchanged, and one communicator is created per distinct list, in the same order on
    every rank.

    Args:
        group: This rank's GTP group, or None.

    Returns:
        The new communicator over ``group``'s ranks, or None when ``group`` is None.
    """
    rank = torch.distributed.get_rank()
    ranks = torch.distributed.get_process_group_ranks(group) if group is not None else [rank]
    every = [None] * torch.distributed.get_world_size()
    torch.distributed.all_gather_object(every, ranks)
    mine = None
    for rank_list in sorted({tuple(r) for r in every}):
        twin = torch.distributed.new_group(list(rank_list), group_desc="GTP_WEIGHT_REMAT_RS_GROUP")
        if group is not None and rank in rank_list:
            mine = twin
    return mine


# Wgrad input buffer pool, keyed by (shape, dtype). UNGRAPHED-only: GRAPHED
# wgrad bufs need address stability for CG replay and are not pool-recycled.
_wgrad_buf_pool: Dict[tuple, list] = {}

# Double-buffering for the grouped one-block-ahead chains (docs §3.4):
#   - the weight cache shares ONE buffer per (shape, dtype, expert_idx) -> safe only while at
#     most one same-key weight is live;
#   - one-block-ahead keeps blocks N and N+1 live at once, so without a tiebreak the prefetch
#     would clobber the weight the running GEMM is still reading;
#   - fold a chain-position parity (0,1,0,1...) into the cache key -> consecutive blocks
#     alternate between exactly TWO buffers.
# Parity is assigned on first cache-key use, which happens in forward (= chain) order, so this
# per-(shape, expert_idx, chain_id) counter yields the alternating sequence. Cleared by
# reset_gtp_state so a rebuilt model restarts numbering.
_GTP_GROUPED_BUF_PARITY_COUNTER: Dict[tuple, int] = {}


def _alloc_symmetric_wgrad_buffer(weight, dtype, device, held=False) -> torch.Tensor:
    """Padded send buffer from the registered recycling pool, pad tail zeroed (the RS
    sends the whole buffer, and a recycled buffer may hold stale rows).

    ``held``: the buffer of a wgrad GEMM that gtp_wgrad_stream holds. Nothing is enqueued
    here: the wait for the buffer's prior use and the pad zeroing go on the buffer
    (``gtp_wgrad_stream.PREPARE_ATTR``), for the stream that runs the GEMM, right before it.
    """
    buf = symmetric_wgrad_pool.alloc(
        weight._unsharded_shape_padded, dtype, device, weight._rs_comm_group(), wait=not held
    )
    if not held:
        if weight.pad_length:
            buf[weight._unsharded_shape[0] :].zero_()
        return buf
    reuse_event = buf._gtp_wgrad_reuse_event

    def prepare():
        if reuse_event is not None:
            torch.cuda.current_stream().wait_event(reuse_event)
        if weight.pad_length:
            buf[weight._unsharded_shape[0] :].zero_()

    setattr(buf, gtp_wgrad_stream.PREPARE_ATTR, prepare)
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


def _take_first_main_grad_write(w) -> bool:
    """Whether this fold is the step's first write of ``w.main_grad``, which copies instead of
    adding; clears the marks, so the weight's later folds of the step add.

    Two marks: ``_gtp_main_grad_zero`` (``GTP_CONFIG.copy_first_wgrad_fold``, main_grad still
    holds zero_grad_buffer's zero) and ``main_grad_first_write_pending`` (DDP's
    ``gtp_remat_overwrite_fp32_main_grads``: a separate FP32 main_grad the grad buffer did not
    zero, which still holds the previous step's values).
    """
    first = False
    if getattr(w, "_gtp_main_grad_zero", False):
        w._gtp_main_grad_zero = False
        _ENGAGED.add("copy_first_wgrad_fold")
        first = True
    if getattr(w, "main_grad_first_write_pending", False):
        w.main_grad_first_write_pending = False
        _ENGAGED.add("overwrite_fp32_main_grads")
        _warn_once(
            "overwrite_fp32_main_grads_engaged",
            "gtp_remat_overwrite_fp32_main_grads: engaged, a GTP_remat weight's FP32 main_grad "
            "is overwritten by its first fold of the step instead of being zeroed",
        )
        first = True
    return first


def _fold_wgrad_rs_into_main_grad(owner, wgrads) -> None:
    """Add each of ``owner``'s weights' reduce-scattered wgrad into its main_grad.

    With ``GTP_CONFIG.copy_first_wgrad_fold``, a weight whose main_grad still holds
    zero_grad_buffer's zero (``_gtp_main_grad_zero``, set by its forward consume while DDP's
    ``grad_added_to_main_grad`` is clear) is cast-written instead: ``0 + x == x`` in the add's
    opmath, so one copy gives the same rounded result without reading main_grad (only a ``-0.0``
    stays ``-0.0`` instead of becoming ``+0.0``). The fold clears the mark, so a later backward
    of the same weight, a later microbatch or an unmarked weight keeps the add. A separate FP32
    main_grad that the grad buffer does not zero is cast-written on its first fold the same way
    (``_take_first_main_grad_write``).

    With ``GTP_CONFIG.fused_wgrad_fold`` and the fold kernel loaded, see _fold_wgrad_rs_kernel.

    Args:
        owner: The GTP param whose reduce-scatter finished (one weight, or a routed-expert
            group's first weight).
        wgrads: The reduce-scattered wgrad shards, index-aligned with ``owner._weights``.
    """
    weights = owner._weights
    kernels = _wgrad_fold_kernel()
    if kernels is not None:
        _fold_wgrad_rs_kernel(kernels, owner, weights, wgrads)
        return
    copy_dst, copy_src, add_dst, add_src = [], [], [], []
    for w, g in zip(weights, wgrads):
        if _take_first_main_grad_write(w):
            copy_dst.append(w.main_grad)
            copy_src.append(g)
        else:
            add_dst.append(w.main_grad)
            add_src.append(g)
    if len(copy_dst) == 1:
        copy_dst[0].copy_(copy_src[0])
    elif copy_dst:
        torch._foreach_copy_(copy_dst, copy_src)
    if len(add_dst) == 1:
        add_dst[0].add_(add_src[0])
    elif add_dst:
        torch._foreach_add_(add_dst, add_src)


_WGRAD_FOLD_KERNEL = {}


def _wgrad_fold_kernel():
    """Return the CuTe DSL fold kernel module when ``GTP_CONFIG.fused_wgrad_fold`` is set and it
    can run (SM100+ GPU, ``nvidia-cutlass-dsl``), else None. Loaded once; the reason it is
    unavailable is logged once."""
    if not GTP_CONFIG.fused_wgrad_fold:
        return None
    if "module" not in _WGRAD_FOLD_KERNEL:
        module = None
        if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 10:
            _warn_once(
                "fused_wgrad_fold_kernel",
                "gtp_remat_fused_wgrad_fold: the CuTe DSL fold kernel needs an SM100+ GPU, so "
                "the wgrad folds use ATen",
            )
        else:
            try:
                from megatron.core.tensor_parallel import gtp_wgrad_fold_kernel as module
            except ImportError as e:
                _warn_once(
                    "fused_wgrad_fold_kernel",
                    f"gtp_remat_fused_wgrad_fold: the CuTe DSL fold kernel is unavailable ({e}), "
                    "so the wgrad folds use ATen",
                )
        _WGRAD_FOLD_KERNEL["module"] = module
    return _WGRAD_FOLD_KERNEL["module"]


_NO_FLAGS: Dict[int, torch.Tensor] = {}


def _fold_wgrad_rs_kernel(kernels, owner, weights, wgrads) -> None:
    """The fold as one kernel launch per (copy | add) group of ``owner``'s weights.

    A weight whose fp32-accumulation reduce-scatter left its all-to-all shards unsummed
    (``owner._rs_unsummed_shards``) is folded from those shards: the kernel sums the
    ``group.size()`` shards in fp32 in ATen's order and writes main_grad, so the separate sum
    and the fp32 reduce-scatter output copy are gone. Any other weight is folded from its
    reduce-scatter output. Each weight's reduced shard also sets its non-finite flag in the
    tracker, when one is attached. A weight the kernel does not support takes the ATen sum,
    flag record and fold. The shards' scratch is released after the launches.
    """
    shards = owner._rs_unsummed_shards or [None] * len(weights)
    assert len(shards) == len(weights), (len(shards), len(weights))
    tracker = getattr(owner, "_nonfinite_wgrad_tracker", None)
    if tracker is not None:
        flags, slots = tracker.flags, owner._nonfinite_wgrad_slots
    else:
        device = weights[0].main_grad.device
        flags = _NO_FLAGS.setdefault(device.index, torch.zeros(1, dtype=torch.int32, device=device))
        slots = (-1,) * len(weights)
    groups = {False: ([], [], [], []), True: ([], [], [], [])}
    for w, g, x, slot in zip(weights, wgrads, shards, slots):
        add = not _take_first_main_grad_write(w)
        src, rows = (x, owner.group.size()) if x is not None else (g, 1)
        if kernels.supported(src, rows, w.main_grad):
            for column, value in zip(groups[add], (src, w.main_grad, rows, slot)):
                column.append(value)
            continue
        _warn_once(
            "fused_wgrad_fold_fallback",
            "gtp_remat_fused_wgrad_fold: a reduce-scatter result the fold kernel cannot take "
            "(more than four fp32-accumulation shards, a size that is not a whole number of "
            "16-byte vectors, or a misaligned tensor) is folded with ATen",
        )
        out = torch.sum(src.view(rows, -1), dim=0, dtype=torch.float32) if rows > 1 else src
        out = out.view(w.main_grad.shape)
        if tracker is not None:
            tracker.record((slot,), [out])
        if add:
            w.main_grad.add_(out)
        else:
            w.main_grad.copy_(out)
    for add, (srcs, dsts, rows, group_slots) in groups.items():
        if srcs:
            kernels.fold_(srcs, dsts, rows, group_slots, add, flags)
    if owner._rs_unsummed_shards is not None:
        folded = torch.cuda.Event()
        folded.record()
        owner._release_unsummed_shards(folded)


class _ShardsOnlyWorkHandle:
    """An fp32-accumulation reduce-scatter whose shard sum is left to the fold kernel: waiting
    finishes the all-to-all only."""

    def __init__(self, all_to_all_handle):
        self.all_to_all_handle = all_to_all_handle

    def wait(self):
        """Wait for the all-to-all, if it is still this handle's to wait on."""
        if self.all_to_all_handle is not None:
            self.all_to_all_handle.wait()


# Chain heads whose fp32-accumulation reduce-scatter is still owed its fold, as
# [weight, wgrad reduce-scatters still to issue before the fold]. A chain head has no cascade
# predecessor to fold it, so by default it reduce-scatters synchronously: the compute stream
# waits on the all-to-all right after issuing it. With GTP_CONFIG.late_chain_head_fold its fold
# runs _LATE_FOLD_DEPTH reduce-scatters later (or at the fence) instead.
_GTP_LATE_FOLDS: list = []
_LATE_FOLD_DEPTH = 2


def _advance_late_folds(fold_all: bool = False) -> None:
    """Count one more issued wgrad reduce-scatter against each owed late fold, and fold those
    now due (every one with ``fold_all``, at the fence) on the current stream."""
    due = []
    for entry in _GTP_LATE_FOLDS:
        entry[1] -= 1
        if fold_all or entry[1] <= 0:
            due.append(entry)
    for entry in due:
        _GTP_LATE_FOLDS.remove(entry)
        entry[0]._fold_finished_reduce_scatter()


def _collect_inflight_wgrad_reduce_scatters() -> None:
    """Add a still-running reduce-scatter's result into main_grad.

    wait_async_comms() only waits for it, never adds it, so without this the gradient is lost.
    """
    for param in list(_GTP_PENDING_WGRAD_ACCUM):
        if param._wgrad_rs_handle is not None or param._rs_fold_done is not None:
            param._wait_reduce_scatter(finalize_grad=True)
            param._already_finalized = False  # the cascade must not skip the next one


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
        _AG_STREAMS[key] = torch.cuda.Stream()
    return _AG_STREAMS[key]


def get_rs_stream(chain_id: str = GTPChain.GRAPHED.value, group=None) -> torch.cuda.Stream:
    """Return the GTP reduce-scatter stream for (chain_id, group). See _stream_key."""
    key = _stream_key(chain_id, group)
    if key not in _RS_STREAMS:
        _RS_STREAMS[key] = torch.cuda.Stream()
    return _RS_STREAMS[key]


def initialize_graph_wgrad_rings() -> None:
    """Allocate persistent wgrad inputs before local CUDA-graph capture."""
    allocate_graph_wgrad_rings(
        _GTP_PARAMS,
        full_iteration=_FULL_ITERATION,
        async_reduction=GTP_CONFIG.async_reduction,
        ring_size=GTP_CONFIG.graph_wgrad_ring_size,
        chain_is_graphed=_chain_is_graphed,
        stream_key=_stream_key,
    )


class NonFiniteWgrads:
    """The GTP weights one check flagged, as ``(slot, name)`` pairs.

    The rerun state machine compares and logs this as the result of the check. Equality uses
    every pair, so a rerun reproduces only if exactly the same weights go non-finite again.
    Printing lists at most five names, since a NaN can reach thousands of weights and every rank
    logs the result.
    """

    __slots__ = ("weights",)

    def __init__(self, weights: Tuple[Tuple[int, str], ...]):
        self.weights = weights

    def __bool__(self) -> bool:
        return bool(self.weights)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, NonFiniteWgrads) and self.weights == other.weights

    def __hash__(self) -> int:
        return hash(self.weights)

    def __repr__(self) -> str:
        names = [name for _, name in self.weights]
        shown = ", ".join(names[:5]) + (f" and {len(names) - 5} more" if len(names) > 5 else "")
        return f"{len(names)} GTP weight(s): {shown}" if names else "no GTP weights"


def _nonfinite_wgrads_mismatch(initial: NonFiniteWgrads, current: NonFiniteWgrads) -> float:
    """Rerun comparison for NonFiniteWgrads: 0.0 if the same weights were flagged, else 1.0."""
    return 0.0 if initial == current else 1.0


def _load_wgrad_finite_kernel():
    """Return the CuTe DSL non-finite flag kernel module, or None where it cannot run.

    It needs CUDA on an SM100 or newer GPU and ``nvidia-cutlass-dsl``; otherwise this logs why
    and the tracker keeps its ATen record.
    """
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 10:
        _warn_once(
            "fused_wgrad_finite_check_kernel",
            "gtp_remat_fused_wgrad_finite_check: the CuTe DSL flag kernel needs an SM100+ GPU, "
            "so the wgrad NaN/Inf flags are recorded with ATen",
        )
        return None
    try:
        from megatron.core.tensor_parallel import gtp_wgrad_finite_kernel
    except ImportError as e:
        _warn_once(
            "fused_wgrad_finite_check_kernel",
            f"gtp_remat_fused_wgrad_finite_check: the CuTe DSL flag kernel is unavailable ({e}), "
            "so the wgrad NaN/Inf flags are recorded with ATen",
        )
        return None
    return gtp_wgrad_finite_kernel


class GTPNonFiniteWgradTracker:
    """One device flag per GTP weight, set when its local wgrad is NaN or Inf before the
    gtp_remat reduce-scatter.

    Each weight only ever adds to its own element, so recordings issued from different streams
    (eager layers on the current stream, graphed layers on their CUDA-graph runner's replay
    stream) never overwrite one another, and every offending weight is kept. The flags are
    allocated before any capture, so captured graphs add into the same storage on replay.

    One tracker covers every GTP weight of the model, and each GTP param holds a reference to
    it. Mid-backward DDP checks must select only their own weights, whose writers have been
    synchronized. A model-wide check is safe only after all GTP writer streams have joined.

    With ``kernels`` (the CuTe DSL flag kernel module), a record is one launch that tests every
    element's exponent, so a finite wgrad whose L2 norm overflows is not flagged.
    """

    def __init__(self, names: List[str], device, kernels=None):
        self.names = list(names)
        self.flags = torch.zeros(len(self.names), dtype=torch.int32, device=device)
        self.kernels = kernels
        if _wgrad_fold_kernel() is not None:
            self.message = "found non-finite reduced wgrad shard after the gtp_remat reduce-scatter"
        elif kernels is not None:
            self.message = "found non-finite local wgrad before the gtp_remat reduce-scatter"
        else:
            self.message = "found non-finite local wgrad norm before the gtp_remat reduce-scatter"
        self._slot_indices: Dict[Tuple[int, ...], torch.Tensor] = {}

    def slot_index(self, slots: Tuple[int, ...]) -> torch.Tensor:
        """Return a cached device int64 copy of ``slots`` (build it before any capture)."""
        index = self._slot_indices.get(slots)
        if index is None:
            index = torch.tensor(slots, dtype=torch.int64, device=self.flags.device)
            self._slot_indices[slots] = index
        return index

    def record(self, slots: Tuple[int, ...], wgrads: List[torch.Tensor]) -> None:
        """Flag the weights at ``slots`` whose wgrads are non-finite, without a host sync.

        With the flag kernel and every wgrad supported by it, one launch reads each wgrad
        once. Otherwise the call takes the batched ATen chain (``_foreach_norm``, then
        ``index_add_``).
        """
        if self.kernels is not None:
            if all(self.kernels.supported(w) for w in wgrads):
                self.kernels.finite_flags(wgrads, slots, self.flags)
                return
            _warn_once(
                "fused_wgrad_finite_check_fallback",
                "gtp_remat_fused_wgrad_finite_check: a wgrad the flag kernel cannot take (not "
                "fp32 or bf16, strided, misaligned, or an odd-length bf16 one) is checked with "
                "ATen",
            )
        norms = torch.stack(torch._foreach_norm(wgrads))
        self.flags.index_add_(
            0, self.slot_index(slots), (~torch.isfinite(norms)).to(self.flags.dtype)
        )

    def check(self, slots: torch.Tensor | None = None) -> None:
        """Validate and clear flags for weights whose writers the caller has synchronized.

        ``slots`` selects the weights owned by a ready DDP bucket group. Other slots may still
        be updated on other streams, so neither read nor clear them. Omit ``slots`` only after
        joining all writer streams. Fails (fatal) if any selected weight was flagged, naming
        it. No-op while capturing.
        """
        if torch.cuda.is_current_stream_capturing():
            return
        if slots is None:
            # One device max is read; the flagged weights are listed only when it is set.
            flagged = []
            if self.flags.max().item():
                flagged = torch.nonzero(self.flags).flatten().tolist()
                self.flags.zero_()
        else:
            flagged = slots.index_select(
                0, torch.nonzero(self.flags.index_select(0, slots)).flatten()
            ).tolist()
            if flagged:
                self.flags.index_fill_(0, slots, 0)
        # Local import: rerun_state_machine is a training-time dependency of this check only.
        from megatron.core.rerun_state_machine import get_rerun_state_machine

        # A rerun is paired with the initial run's validation by message and call count within
        # the step. So validate on every check, flagged or not, under a fixed message, and carry
        # the flagged weights in the result: a clean rerun then reads as not reproducible.
        get_rerun_state_machine().validate_result(
            result=NonFiniteWgrads(tuple((slot, self.names[slot]) for slot in flagged)),
            rejection_func=bool,
            message=self.message,
            comparison_func=_nonfinite_wgrads_mismatch,
            tolerance=0.0,
            fatal=True,
        )


def attach_nonfinite_wgrad_tracker(model) -> None:
    """Give every GTP weight of ``model`` a slot in one shared tracker.

    Call after the model is built and before any CUDA-graph capture. Each GTP param gets
    ``_nonfinite_wgrad_tracker`` (the shared tracker) and ``_nonfinite_wgrad_slots`` (the slots of
    the weights its reduce-scatter covers: itself, or its routed experts' weight list).
    ``_nonfinite_wgrad_slot`` is the parameter's own slot, used by DDP checks even when its
    reduce-scatter also records experts belonging to another bucket group.

    With ``GTP_CONFIG.fused_wgrad_finite_check`` the tracker records with the CuTe DSL flag
    kernel where it can run, and the params get no ``_nonfinite_wgrad_slot``: DDP's bucket
    checks then leave the flags alone, and the model-wide check after the GTP fence reads them
    once per step. With ``GTP_CONFIG.device_grad_finite_check`` as well, the tracker also gets a
    slot per DDP grad bucket (each DDP bucket group of a module gets ``nonfinite_grad_tracker``
    and ``nonfinite_grad_slots``) and one per module for its forward loss
    (``_gtp_nonfinite_loss_slot``), so those NaN/Inf checks need no host sync either. Each
    module of ``model`` gets ``_gtp_nonfinite_wgrad_tracker`` (the tracker, or None), so that
    check_gtp_wgrads_finite need not walk the parameters.
    """
    modules = model if isinstance(model, list) else [model]
    for module in modules:
        module._gtp_nonfinite_wgrad_tracker = None
    # Every chunk's parameter names start from the same prefix; tell the chunks apart in reports.
    prefixes = [f"chunk{index}." if len(modules) > 1 else "" for index in range(len(modules))]
    named = [
        (prefix + name, param)
        for prefix, module in zip(prefixes, modules)
        for name, param in module.named_parameters()
        if is_gtp_param(param)
    ]
    if not named:
        return
    names = [name for name, _ in named]
    once_per_step = GTP_CONFIG.fused_wgrad_finite_check
    bucket_groups, loss_slots = [], []
    if once_per_step and GTP_CONFIG.device_grad_finite_check:
        for prefix, module in zip(prefixes, modules):
            for kind, groups in (
                ("dense", getattr(module, "bucket_groups", None) or []),
                ("expert", getattr(module, "expert_parallel_bucket_groups", None) or []),
            ):
                for index, group in enumerate(groups):
                    first = len(names)
                    bucket_groups.append((group, tuple(range(first, first + len(group.buckets)))))
                    names.extend(
                        f"{prefix}{kind} DDP bucket group {index} bucket #{i} local grad before "
                        "the data-parallel collective"
                        for i in range(len(group.buckets))
                    )
        for prefix in prefixes:
            loss_slots.append(len(names))
            names.append(f"{prefix}local forward loss")
    param_id_to_slot_mapping = {id(param): slot for slot, (_, param) in enumerate(named)}
    tracker = GTPNonFiniteWgradTracker(
        names, named[0][1].device, kernels=_load_wgrad_finite_kernel() if once_per_step else None
    )
    for module in modules:
        module._gtp_nonfinite_wgrad_tracker = tracker
    for module, loss_slot in zip(modules, loss_slots):
        module._gtp_nonfinite_loss_slot = loss_slot
        tracker.slot_index((loss_slot,))  # Built before any capture.
    for group, slots in bucket_groups:
        group.nonfinite_grad_tracker = tracker
        group.nonfinite_grad_slots = slots
        tracker.slot_index(slots)
    for _, param in named:
        # Every routed expert is flagged is_routed_expert, but only the group's first expert
        # holds weight_list; the others never reduce-scatter themselves, so cover just their own.
        weight_list = getattr(param, "weight_list", None)
        weights = (
            weight_list if getattr(param, "is_routed_expert", False) and weight_list else [param]
        )
        slots = [param_id_to_slot_mapping.get(id(weight)) for weight in weights]
        if any(slot is None for slot in slots):
            continue  # A weight outside this model: leave this reduce-scatter unchecked.
        param._nonfinite_wgrad_tracker = tracker
        if not once_per_step:
            # Read by DDP's per-bucket-group checks; once per step, only the model check reads.
            param._nonfinite_wgrad_slot = param_id_to_slot_mapping[id(param)]
        param._nonfinite_wgrad_slots = tuple(slots)
        tracker.slot_index(param._nonfinite_wgrad_slots)  # Built before any capture.


def check_gtp_wgrads_finite(params) -> None:
    """Check every tracker reachable from ``params`` (or a model or list of modules)."""
    if isinstance(params, torch.nn.Module) or (
        isinstance(params, list) and params and isinstance(params[0], torch.nn.Module)
    ):
        modules = params if isinstance(params, list) else [params]
        if all(hasattr(module, "_gtp_nonfinite_wgrad_tracker") for module in modules):
            # Recorded by attach_nonfinite_wgrad_tracker: no per-step walk of the parameters.
            trackers = {}
            for module in modules:
                tracker = module._gtp_nonfinite_wgrad_tracker
                if tracker is not None:
                    trackers.setdefault(id(tracker), tracker)
            for tracker in trackers.values():
                tracker.check()
            return
        params = (param for module in modules for param in module.parameters())
    trackers = {}
    for param in params:
        tracker = getattr(param, "_nonfinite_wgrad_tracker", None)
        if tracker is not None:
            trackers.setdefault(id(tracker), tracker)
    for tracker in trackers.values():
        tracker.check()


# GTP_remat options whose work is all eager backward work, as option -> (whether it is on, the
# warning logged when it is on but a step's backward used it nowhere). The option's code adds
# its name to _ENGAGED where it takes effect; the fence checks and clears the set every step.
_ENGAGEMENT_CHECKS: Dict[str, Tuple[Callable[[], bool], str]] = {
    "copy_first_wgrad_fold": (
        lambda: GTP_CONFIG.copy_first_wgrad_fold,
        "gtp_remat_copy_first_wgrad_fold: no wgrad fold of a step's backward found its "
        "main_grad still zero outside a CUDA graph, so every fold adds into main_grad",
    ),
    "late_chain_head_fold": (
        lambda: GTP_CONFIG.late_chain_head_fold,
        "gtp_remat_late_chain_head_fold: no chain head of a step's backward ran the "
        "fp32-accumulation reduce-scatter outside a CUDA graph, so no fold was made late",
    ),
    "separate_rs_communicator": (
        lambda: bool(_GTP_RS_GROUPS),
        "gtp_remat_separate_rs_communicator: no dense GTP_remat wgrad reduce-scatter of a step's "
        "backward ran outside a CUDA graph, so none used the second communicator",
    ),
    "wgrad_side_stream": (
        lambda: GTP_CONFIG.wgrad_side_stream,
        "gtp_remat_wgrad_side_stream: no wgrad GEMM of a step's backward wrote a GTP_remat wgrad "
        "buffer from TE Linear or LayerNormLinear outside a CUDA graph, so none ran on the side "
        "stream",
    ),
    "hold_gdp_in_proj_wgrad": (
        lambda: GTP_CONFIG.hold_gdp_in_proj_wgrad,
        "gtp_remat_hold_gdp_in_proj_wgrad: no GDP in_proj wgrad GEMM of a step's backward was "
        "held (that needs two Gated Delta Product mixers on this pipeline stage, with GTP_remat "
        "in_proj weights outside CUDA graphs), so none ran beside a GDP scan",
    ),
    "overwrite_fp32_main_grads": (
        lambda: GTP_CONFIG.overwrite_fp32_main_grads,
        "gtp_remat_overwrite_fp32_main_grads: no fold of a step's backward overwrote a GTP_remat "
        "weight's FP32 main_grad (no dense GTP_remat weight matches "
        "--ddp-param-name-patterns-for-fp32-local-accumulation)",
    ),
    "direct_embedding_wgrad": (
        lambda: GTP_CONFIG.direct_embedding_wgrad,
        "gtp_remat_direct_embedding_wgrad: no embedding lookup of a step's backward wrote its "
        "wgrad with the kernel, so the table grad was built with ATen and copied",
    ),
}
_ENGAGED: set = set()
# Warnings already logged (by key), so each is logged once per process.
_WARNED: set = set()


def _warn_once(key: str, message: str) -> None:
    """Log ``message`` as a warning once per process, from the first rank of each pipeline
    stage (every rank before model parallelism is initialized)."""
    if key in _WARNED:
        return
    _WARNED.add(key)
    # Local import: parallel_state imports the tensor_parallel package.
    from megatron.core import parallel_state

    if torch.distributed.is_initialized() and parallel_state.model_parallel_is_initialized():
        log_on_each_pipeline_stage(logger, logging.WARNING, message)
    else:
        logger.warning(message)


def _check_engagement() -> None:
    """Warn once about each option in _ENGAGEMENT_CHECKS that is on but that this step's
    backward used nowhere, then start the next step's record."""
    _ENGAGED.update(gtp_wgrad_stream.take_used())
    for name, (enabled, message) in _ENGAGEMENT_CHECKS.items():
        if enabled() and name not in _ENGAGED:
            _warn_once(name, message)
    _ENGAGED.clear()


def wait_for_gtp_grad_reduction_on_current_stream() -> None:
    """Fence the current stream against all GTP backward grad work before the DP gradient sync.

    Drains the eager AG/RS side streams, then — outside CUDA-graph capture — waits on each CG
    runner's replay stream (its tail = captured Phase 2 main_grad.add_). Under whole-step capture
    there are no per-layer runners, so that second wait is skipped. No-op when GTP is inactive.
    """
    if gtp_wgrad_stream.hold_deferred() and not torch.cuda.is_current_stream_capturing():
        # Fold the owed late folds (an earlier held in_proj's among them) before the join
        # issues the last held reduce-scatter, so its output does not stack on theirs.
        _advance_late_folds(fold_all=True)
    # Side-stream wgrad GEMMs feed the folds and reduce-scatters below.
    gtp_wgrad_stream.join()
    # Before the drain: wait_async_comms() waits without adding, losing the result.
    if not torch.cuda.is_current_stream_capturing():
        _advance_late_folds(fold_all=True)
        _collect_inflight_wgrad_reduce_scatters()
    wait_async_comms()
    cur = torch.cuda.current_stream()
    # Join the async AG/RS side streams for both the eager and CUDA-graph capture paths.
    for s in _AG_STREAMS.values():
        cur.wait_stream(s)
    for s in _RS_STREAMS.values():
        cur.wait_stream(s)
    # AFTER the joins: this fires grad-ready, which can dispatch a DP collective that would
    # race peers' main_grad.add_ still queued on rs_stream.
    if not torch.cuda.is_current_stream_capturing():
        _finalize_wgrad_accumulation()
        _release_held_gathers()
        _drop_lookaheads()
        _FWD_CONSUMES.update(phase=False, last=None)
        _check_engagement()
        if GTP_CONFIG.forward_lookahead_gather and not _LOOKAHEAD_AT:
            _FWD_CONSUMES["idle_fences"] += 1
            if _FWD_CONSUMES["idle_fences"] == 2:
                log_single_rank(
                    logger,
                    logging.WARNING,
                    "gtp_remat_forward_lookahead_gather: two steps had no eager forward gather "
                    "on demand past a forward's first consume, so none is issued ahead",
                )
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
    check_param_states: bool = False
    weight_prefetch: bool = True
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
    # Prefetch the eager weights of one main-stack block (per process group) with one coalesced
    # all-gather instead of one per weight. See GTPShardedParam._gather_batch_members.
    block_weight_gather: bool = False
    # Gather the untied BF16 output-layer weight once per step and serve every head consume
    # (main and each MTP depth, forward and dgrad) from it. See tag_gtp_params_with_names.
    hold_output_layer_gather: bool = False
    # Issue the forward gathers that would otherwise run synchronously at their consume (chain
    # heads, re-consumed weights) one consume ahead. See GTPShardedParam._issue_lookahead.
    forward_lookahead_gather: bool = False
    # Gather the BF16 weights of a repeated MTP layer (--mtp-use-repeated-layer) once per step
    # and serve every depth (forward and dgrad) from it. See tag_gtp_params_with_names.
    hold_mtp_layer_gather: bool = False
    # With block_weight_gather: key the dense gather buffers by main-stack block parity and issue
    # the next block's batch at this block's first consume. See _issue_block_entry_gather.
    block_entry_gather: bool = False
    # Record whether any wgrad is NaN or Inf before its gtp_remat reduce-scatter, so the rank
    # that produced it is reported before the collective spreads it to every gtp_remat peer.
    check_for_nan_in_wgrad: bool = False
    # Cast-write a weight's first reduce-scattered wgrad of the step into its zeroed main_grad
    # instead of adding it. See _fold_wgrad_rs_into_main_grad.
    copy_first_wgrad_fold: bool = False
    # With check_for_nan_in_wgrad: record the flags with one CuTe DSL launch per reduce-scatter
    # and read them once per step, not per DDP bucket group. See attach_nonfinite_wgrad_tracker.
    fused_wgrad_finite_check: bool = False
    # With fused_wgrad_finite_check: flag the DDP grad buckets' and the forward loss's NaN/Inf
    # in the same tracker, instead of a host read per bucket group and per microbatch.
    device_grad_finite_check: bool = False
    # Fold reduce-scattered wgrads (and the fp32-accum all-to-all shards, unsummed) into
    # main_grad with one CuTe DSL launch per reduce-scatter. See _fold_wgrad_rs_kernel.
    fused_wgrad_fold: bool = False
    # Make an eager fp32-accumulation chain head's wgrad reduce-scatter async and fold it two
    # reduce-scatters later (or at the fence). See _GTP_LATE_FOLDS.
    late_chain_head_fold: bool = False
    # Run dense GTP wgrad GEMMs (TE Linear / LayerNormLinear) on one side stream. See
    # gtp_wgrad_stream; set through configure_gtp_remat_from_recipe, which installs it.
    wgrad_side_stream: bool = False
    # With wgrad_side_stream: hold a GDP in_proj's wgrad GEMM and reduce-scatter for the next
    # GDP backward scan. See gtp_wgrad_stream.hold.
    hold_gdp_in_proj_wgrad: bool = False
    # Mirrors DDP's gtp_remat_overwrite_fp32_main_grads, for its run-time check only.
    overwrite_fp32_main_grads: bool = False
    # Write the embedding's table grad straight into its reduce-scatter send buffer with the
    # CuTe DSL kernel. See GTPEmbeddingGatheredLookup.
    direct_embedding_wgrad: bool = False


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
    # The weights of a repeated MTP layer (--mtp-use-repeated-layer), read once per depth.
    repeated_mtp = (
        {
            id(p)
            for m in model.modules()
            if getattr(m, "mtp_use_repeated_layer", False)
            for p in m.parameters()
        }
        if GTP_CONFIG.hold_mtp_layer_gather
        else set()
    )
    for name, param in model.named_parameters():
        if is_gtp_param(param):
            param._debug_name = name
            # output_layer ONLY: the one GTP weight taking several backwards that also runs
            # mcore's linear backward. TE-backed weights never consume the flag.
            param._wgrad_accum_enabled = accum_ok and name.endswith("output_layer.weight")
            # The first output-layer consume ends a forward's lookahead phase (begin_gtp_forward).
            param._ends_forward_phase = name.endswith("output_layer.weight")
            # The untied output layer is read by every head (main and each MTP depth), and a
            # repeated MTP layer by every depth, forward and dgrad. A BF16 gather is the same
            # bytes in both directions, so one per step serves them all. Not under a
            # full-iteration CUDA graph, whose replay skips this host-side state.
            param._hold_step_gather = (
                not _FULL_ITERATION
                and not getattr(param, "_gtp_native_fp8", False)
                and (
                    (GTP_CONFIG.hold_output_layer_gather and name.endswith("output_layer.weight"))
                    or (GTP_CONFIG.hold_mtp_layer_gather and id(param) in repeated_mtp)
                )
            )
            if (
                GTP_CONFIG.hold_output_layer_gather
                and name.endswith("output_layer.weight")
                and not param._hold_step_gather
            ):
                log_on_each_pipeline_stage(
                    logger,
                    logging.WARNING,
                    "gtp_remat_hold_output_layer_gather: %s is native FP8 (fp8_param_gather), "
                    "so every head consume gathers it again",
                    name,
                )
    # A stage with the repeated MTP layer (any stage without pipelining) must hold some of it.
    if (
        GTP_CONFIG.hold_mtp_layer_gather
        and (repeated_mtp or pipeline_size == 1)
        and not any(
            p._hold_step_gather
            for p in model.parameters()
            if is_gtp_param(p) and id(p) in repeated_mtp
        )
    ):
        log_on_each_pipeline_stage(
            logger,
            logging.WARNING,
            "gtp_remat_hold_mtp_layer_gather: no BF16 GTP_remat weight of a repeated MTP layer "
            "(no MTP block, or native FP8 weights under fp8_param_gather), so every MTP depth "
            "gathers its weights again",
        )


def configure_gtp_remat_from_recipe(
    *,
    fp4=False,
    fp8_recipe=None,
    fp8=False,
    calculate_per_token_loss=False,
    reduce_scatter_with_fp32_accumulation=False,
    block_weight_gather=False,
    hold_output_layer_gather=False,
    forward_lookahead_gather=False,
    hold_mtp_layer_gather=False,
    block_entry_gather=False,
    check_for_nan_in_wgrad=False,
    copy_first_wgrad_fold=False,
    fused_wgrad_finite_check=False,
    device_grad_finite_check=False,
    fused_wgrad_fold=False,
    late_chain_head_fold=False,
    wgrad_side_stream=False,
    hold_gdp_in_proj_wgrad=False,
    overwrite_fp32_main_grads=False,
    direct_embedding_wgrad=False,
):
    """
    Configure GTP weight-remat (padding + loss reduction) from the training recipe.
    Must be called once BEFORE model construction.
    """
    # gtp_remat grad reduction SUMs (not means) the gtp_remat axis under per-token-loss.
    # check_param_states=False: GTP buffer reuse (notably under CUDA-graph capture) trips the
    # param-state debug asserts, so keep them off for GTP runs.
    update_gtp_config(
        calculate_per_token_loss=calculate_per_token_loss,
        check_param_states=False,
        reduce_scatter_with_fp32_accumulation=reduce_scatter_with_fp32_accumulation,
        block_weight_gather=block_weight_gather,
        hold_output_layer_gather=hold_output_layer_gather,
        forward_lookahead_gather=forward_lookahead_gather,
        hold_mtp_layer_gather=hold_mtp_layer_gather,
        block_entry_gather=block_entry_gather,
        check_for_nan_in_wgrad=check_for_nan_in_wgrad,
        copy_first_wgrad_fold=copy_first_wgrad_fold,
        fused_wgrad_finite_check=fused_wgrad_finite_check,
        device_grad_finite_check=device_grad_finite_check,
        fused_wgrad_fold=fused_wgrad_fold,
        late_chain_head_fold=late_chain_head_fold,
        wgrad_side_stream=wgrad_side_stream,
        hold_gdp_in_proj_wgrad=hold_gdp_in_proj_wgrad,
        overwrite_fp32_main_grads=overwrite_fp32_main_grads,
        direct_embedding_wgrad=direct_embedding_wgrad,
        pad_for_alignment=resolve_gtp_pad_for_alignment(fp4=fp4, fp8_recipe=fp8_recipe, fp8=fp8),
    )
    gtp_wgrad_stream.install(enabled=wgrad_side_stream, hold_deferred=hold_gdp_in_proj_wgrad)

    if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
        logger.info("> GTP_remat enabled. %s", GTP_CONFIG)


def _register_default_prefetch_chains(models):
    """Register model defaults after sharding/wrapping, preserving explicit overrides.

    Dense operators (including both Mamba projections) share a chain. Routed-expert
    FC1/FC2 projections have separate chains, with each local-expert group indivisible.
    Different process groups and independently scheduled virtual pipeline chunks must never
    be linked or share gather storage. Capture boundaries are resolved later.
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
        if hasattr(weight, "_gtp_prefetch_chain_name") or weight.prefetch_initialized:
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
        register_prefetch_chain(name, members)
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
    # Not under a full-iteration CUDA graph: its checks run inside the capture, where they are
    # no-ops, so nothing would ever read the flags.
    if GTP_CONFIG.check_for_nan_in_wgrad and not _FULL_ITERATION:
        attach_nonfinite_wgrad_tracker(model)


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
        # Share the (class-level) prefetch chain-state dicts with GTPShardedParam.
        ns["_chain_state"] = GTPShardedParam._chain_state
        ns["_recompute_chain_state"] = GTPShardedParam._recompute_chain_state
        sub = type(f"GTP_{base_cls.__name__}", (base_cls,), ns)
        _GTP_NATIVE_FP8_SUBCLASSES[base_cls] = sub
    return sub


def is_gtp_param(param) -> bool:
    """True if ``param`` is a GTP weight-remat shard (BF16 or native-FP8)."""
    return getattr(param, "is_gtp_weight_remat", False)


def dequantize_gtp_native_fp8(param):
    """Dequantize a native-FP8 GTP param to a plain BF16 tensor (used at the checkpoint boundary).

    TE's ``tex.dequantize`` dispatches on the *exact* FP8 class and rejects our dynamic
    ``GTP_<Fp8TensorClass>`` subclass, so restore the base FP8 class for the call and reclass after.
    """
    from megatron.core.fp8_utils import dequantize_fp8_tensor

    sub_cls = type(param)
    base_cls = sub_cls.__mro__[1]  # _gtp_native_fp8_subclass builds type("GTP_X", (base_cls,), ...)
    param.__class__ = base_cls
    try:
        return dequantize_fp8_tensor(param)
    finally:
        param.__class__ = sub_cls


@contextmanager
def gtp_native_fp8_load_context(module):
    """Restore the base FP8 class on native-FP8 GTP params under ``module`` for a load copy.

    ``load_state_dict`` does ``param.copy_(bf16)`` -> TE ``convert_and_update_tensor``, whose
    ``IsMXFP8Tensor`` C++ check rejects our dynamic subclass (the load-side twin of
    :func:`dequantize_gtp_native_fp8`). Presenting the base class lets TE re-quantize into the FP8
    storage; instance attrs live in ``__dict__`` and survive the swap, so the GTP surface persists.
    """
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
    """Wrapper around a ``dist`` async-work handle for a GTP AG / RS.

    Tracks the participating shards so the wait-site can transition their GTPWeightState
    and prune the param from _inflight_comm_params when the collective completes.
    """

    def __init__(self, handle, gtp_shards, reduce_scatter=False):
        self.handle = handle
        self.gtp_shards = gtp_shards
        self.reduce_scatter = reduce_scatter
        _inflight_comm_params.add(gtp_shards[0])
        param = gtp_shards[0]
        stream = (
            get_rs_stream(param.chain_id, param._rs_comm_group())
            if reduce_scatter
            else get_ag_stream(param.chain_id, param.group)
        )
        register_capture_comm(param, stream, reduce_scatter=reduce_scatter)

    def wait(self):
        """Wait on the underlying NCCL work and update the shards' state."""
        if self.handle is not None:
            self.handle.wait()
            self.handle = None  # Release NCCL Work and its C++ tensor references promptly
        if GTP_CONFIG.check_param_states:
            for w in self.gtp_shards:
                if self.reduce_scatter:
                    w._set_rs_state(GTPWeightState.DATA_READY)
                else:
                    w._set_state(GTPWeightState.DATA_READY)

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
    # all gather
    obj.state = GTPWeightState.NONE
    obj._ag_ticket_fwd = None
    obj._ag_ticket_bwd = None
    obj._prefetch_handle = None
    obj._need_weight_prefetch = True
    # Per-direction prefetch opt-outs (default True). The embedding weight needs no bwd AG
    # (wgrad is a token-indexed scatter-add, input non-differentiable). classify_gtp_chains()
    # sets this False for embedding.word_embeddings.weight.
    obj._need_weight_prefetch_bwd = True
    obj.ag_event = torch.cuda.Event(external=True)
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
    # Prefetching linked list
    obj.prefetch_initialized = False
    obj.next_w = None
    obj.prev_w = None
    # Block-batched prefetch (see _gather_batch_members). _gather_block: (main-stack block,
    # id(group)), None outside the main stack, on a graphed chain or with block_weight_gather
    # off; _gather_partner: the other routed projection (fc1 <-> fc2) of the same block;
    # _gather_batch_leader: set while this weight rides in another weight's batched gather,
    # whose one completion event covers it.
    obj._gather_block = None
    obj._gather_partner = None
    obj._gather_batch_leader = None
    # The handle _issue_block_entry_gather issued for this weight (it leads that batch), which
    # the per-weight issue at its chain predecessor's consume then leaves in flight.
    obj._block_entry_handle = None
    # Recompute-forward prefetch chain: a SEPARATE chain (own slot) for weights re-gathered
    # rowwise during an activation-recompute forward in backward. Distinct from the
    # state/_prefetch_handle/ag_event above so it never clobbers the concurrent columnwise
    # dgrad lifecycle. Self-populates from the first backward's recompute gathers.
    obj._recompute_initialized = False
    obj._recompute_next = None
    obj._recompute_prev = None
    obj._recompute_prefetch_handle = None
    obj._recompute_ag_event = torch.cuda.Event(external=True)
    obj._recompute_already_drained = False
    # Own AG buffer for the recompute chain, with its own parity so a one-ahead prefetch cannot
    # land in the buffer the previous recompute node is still reading. See
    # _ensure_no_shared_buffer_with.
    obj._ag_ticket_recompute = None
    obj._recompute_buf_parity = None
    # Pre-RS wgrad accumulation (output_layer under MTP).
    obj._wgrad_accum_enabled = False  # static per-weight opt-in
    obj._wgrad_accum_buf = None  # the buffer being summed into; non-None == a flush is owed
    obj._wgrad_accum_window = WgradAccumulationWindow()
    # One gather per step for every consume (set by tag_gtp_params_with_names). _held_gather:
    # the buffers (one per weight) holding this step's gather, None until the step's first
    # consume gathers and again from the grad reduction fence on.
    obj._hold_step_gather = False
    obj._held_gather = None
    # main_grad still holds zero_grad_buffer's zero: the first RS fold may copy, not add.
    obj._gtp_main_grad_zero = False
    # The tensor a consume returns, per GTP-cache ticket: (slot buffer, its stripped detached
    # leaf), kept while the slot holds that buffer (see _consume_weights).
    obj._consume_memo = {}
    # Forward-phase lookahead gather (see _issue_lookahead): (gathered tensors, seq of the
    # consume it serves), None while none is in flight; the event recorded when it completes.
    obj._lookahead = None
    obj._lookahead_event = torch.cuda.Event()
    obj._ends_forward_phase = False
    # Chain identity (GRAPHED/UNGRAPHED). Defaults to UNGRAPHED; classify_gtp_chains(model)
    # walks the model at init (after set_cuda_graph_modules) and reclassifies on param name +
    # active cuda_graph_modules.
    obj.chain_id = GTPChain.UNGRAPHED.value
    # Grouped gemm
    obj.is_routed_expert = False
    obj.expert_idx = None
    obj.group = None
    obj.weight_list = None
    # Reduce-scatter state (set during wgrad_reduce_scatter)
    obj.rs_state = GTPWeightState.NONE
    obj._wgrad_rs_handle = None
    obj.rs_event = torch.cuda.Event(external=True)
    # Set while a fold already run on the RS stream still owes its host side (grad-ready and the
    # buffer releases): the event that fold recorded.
    obj._rs_fold_done = None
    obj._rs_ticket = None
    obj._rs_a2a_bufs = None  # all-to-all scratch held by an in-flight fp32-accum RS
    # Per weight, the all-to-all shards an fp32-accum RS left for the fold kernel to sum.
    obj._rs_unsummed_shards = None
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
    obj._cached_gtp_remat_group = None


class GTPShardedParam(torch.nn.Parameter):
    """A weight parameter sharded 1/N across a GTP process group.

    Materialized on-demand via async all-gather and gradient-reduced via reduce-scatter.
    Carries its own prefetch-chain wiring (prev_w/next_w), per-chain state, AG/RS cache
    tickets, and the metadata the integrator needs to overlap with captured compute.
    """

    # TransformerEngine DistributedWeight protocol (see te.pytorch.distributed_weight).
    # `is_distributed_weight` is the capability marker TE dispatches on; no other
    # GTP-specific state leaks to TE.
    is_distributed_weight: bool = True

    # Per-chain linked-list state, keyed by chain_id; chains never cross-link (prev_w/next_w join
    # only same-chain params). Call reset_gtp_state() before rebuilding a GTP model in-process.
    _chain_state: Dict[str, dict] = {}

    # Recompute-forward prefetch cursor, keyed by chain_id; also cleared by reset_gtp_state().
    _recompute_chain_state: Dict[str, dict] = {}

    _link_tables_flushed: bool = False
    _recompute_link_tables_flushed: bool = False

    @classmethod
    def _get_chain_state(cls, chain_id: str) -> dict:
        if chain_id not in cls._chain_state:
            cls._chain_state[chain_id] = {
                "last_weight": None,
                "link_node_count": 0,
                "link_table_buffer": [],
            }
        return cls._chain_state[chain_id]

    @classmethod
    def _get_recompute_chain_state(cls, chain_id: str) -> dict:
        if chain_id not in cls._recompute_chain_state:
            cls._recompute_chain_state[chain_id] = {
                "last_weight": None,
                "link_node_count": 0,
                "link_table_buffer": [],
            }
        return cls._recompute_chain_state[chain_id]

    @classmethod
    def flush_link_tables(cls) -> None:
        """Log every chain's buffered prefetch-link table once, atomically.

        Call only where the chains are complete -- NOT on "this weight is already linked", which
        MTP hits mid-forward while later links are still being created.
        """
        # Clear each buffer on emit: the latch alone is not enough, since the dynamic GTP_*
        # subclasses each carry their own copy of it over this one shared buffer set.
        emitted = False
        for chain in cls._chain_state.values():
            if chain["link_table_buffer"]:
                log_single_rank(logger, logging.INFO, "\n".join(chain["link_table_buffer"]) + "\n")
                chain["link_table_buffer"] = []
                emitted = True
        cls._link_tables_flushed = emitted

    @classmethod
    def flush_recompute_link_tables(cls) -> None:
        """Log every recompute chain's link table once, atomically.

        Recompute links are built during backward, so call this only where one has finished --
        never on "this weight is already linked", which a replayed MTP block reaches too early.
        """
        # Latch on having emitted, not on having been called: the first forward runs before any
        # backward has built a chain, and must not suppress the real flush.
        emitted = False
        for rchain in cls._recompute_chain_state.values():
            if rchain["link_table_buffer"]:
                log_single_rank(logger, logging.INFO, "\n".join(rchain["link_table_buffer"]) + "\n")
                rchain["link_table_buffer"] = []
                emitted = True
        cls._recompute_link_tables_flushed = emitted

    @classmethod
    def _recompute_link_table_row(
        cls, prev: "GTPShardedParam", curr: "GTPShardedParam", rchain: dict
    ) -> None:
        """Buffer one recompute-chain link row, under its own table heading."""
        cls._buffer_link_table_row(prev, curr, rchain, label="RECOMPUTE chain")

    @classmethod
    def _buffer_link_table_row(
        cls, prev: "GTPShardedParam", curr: "GTPShardedParam", chain: dict, label: str = "chain"
    ) -> None:
        """Buffer one prefetch-link row (flushed atomically once the chain is complete).

        ``label`` lets the recompute chain reuse this with its own table heading.
        """
        _W = 70
        _D = 8  # widest realistic value is "bfloat16"; MXFP8/NVFP4 are 5
        _S = 20

        def _layer_id(name: str) -> str:
            m = re.search(r"\d+", name)
            return m.group() if m else "-"

        def _shape(param: "GTPShardedParam") -> str:
            # Full (unsharded) weight shape that will be all-gathered across the gtp_remat
            # group — i.e. the size actually prefetched into the chain, not the local shard.
            try:
                return str(tuple(param._unsharded_shape))
            except Exception:
                return str(tuple(param.shape))

        def _dtype(param: "GTPShardedParam") -> str:
            # ``.dtype`` lies here: the wrapper and the TE quantized tensor both report
            # params_dtype (bf16), so read the actually-gathered format off the quantized class.
            q = getattr(param, "quantized", None)
            if getattr(param, "_gtp_native_fp8", False) and q is not None:
                # GTP_MXFP8Tensor -> MXFP8. Derived, not hardcoded, so NVFP4/FP8 recipes work too.
                name = type(q).__name__
                if name.startswith("GTP_"):
                    name = name[len("GTP_") :]
                for suffix in ("QTensor", "Tensor"):
                    if name.endswith(suffix):
                        name = name[: -len(suffix)]
                        break
                return name
            return str(getattr(param, "dtype", "-")).replace("torch.", "")

        chain["link_node_count"] += 1
        if chain["link_node_count"] == 1:
            chain_id = getattr(curr, "chain_id", GTPChain.UNGRAPHED.value)
            chain["link_table_buffer"].append(
                f"\n[{chain_id} {label}]\n{'node_id':>7} | {'layer_id':>8} |"
                f" {'dtype':<{_D}} | {'shape':<{_S}} | weight_name\n"
                f"{'-'*7}-+-{'-'*8}-+-{'-'*_D}-+-{'-'*_S}-+-{'-'*_W}"
            )
            # Seed weight (chain head) as row 0
            chain["link_table_buffer"].append(
                f"{'0':>7} | {_layer_id(prev._debug_name):>8} | "
                f"{_dtype(prev):<{_D}} | {_shape(prev):<{_S}} | {prev._debug_name}"
            )
        chain["link_table_buffer"].append(
            f"{chain['link_node_count']:>7} | {_layer_id(curr._debug_name):>8} | "
            f"{_dtype(curr):<{_D}} | {_shape(curr):<{_S}} | {curr._debug_name}"
        )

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
        weights = self.weight_list if self.is_routed_expert else [self]
        # Only meaningful when _set_state is actively tracking transitions.
        if GTP_CONFIG.check_param_states:
            assert all(w.state == weights[0].state for w in weights)
        return list(weights)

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

    def _set_state(self, new_state: GTPWeightState):
        """Advance the AG state (only inspected when ``check_param_states`` is on)."""
        # Only inspected when check_param_states is on; skip writes otherwise.
        if not GTP_CONFIG.check_param_states:
            return
        self.state = new_state

    def _set_rs_state(self, new_state: GTPWeightState):
        """Advance the RS state (only inspected when ``check_param_states`` is on)."""
        if not GTP_CONFIG.check_param_states:
            return
        self.rs_state = new_state

    def _double_buffer_parity(self) -> int:
        """Chain-position parity (0/1) that keeps neighbouring blocks on different buffers.

        First use draws from a per-(shape, expert_idx, chain_id) counter; since first use follows
        chain order, consecutive weights get 0,1,0,1... The value is cached on the param, so the
        weight's fwd-AG, bwd-AG and RS buffers all share it. See ``_GTP_GROUPED_BUF_PARITY_COUNTER``
        """
        p = getattr(self, "_buf_parity", None)
        if p is None:
            counter_key = (self._unsharded_shape_padded, self.expert_idx, self.chain_id)
            n = _GTP_GROUPED_BUF_PARITY_COUNTER.get(counter_key, 0)
            p = n & 1
            _GTP_GROUPED_BUF_PARITY_COUNTER[counter_key] = n + 1
            self._buf_parity = p
        return p

    def _gather_buffer_identity(self, dtype) -> tuple:
        """The part of the cache key that decides which weights share a gather buffer."""
        return (self._unsharded_shape_padded, dtype, self.expert_idx)

    def _ensure_no_shared_buffer_with(self, predecessor, predecessor_dtype, dtype, parity_attr):
        """Guarantee that two adjacent weights on a prefetch chain never share a gather buffer.

        Sharing one is a data race: one-step-ahead prefetch keeps both neighbours live at once,
        so self's gather writes the buffer while the predecessor's GEMM is still reading it. They
        share a buffer exactly when they resolve to the same cache key (same gathered shape and
        dtype); flipping ``parity_attr`` moves self to a second buffer and breaks the tie.
        Differently-shaped neighbours never shared a key, so this is a no-op for them.

        Which chain to guard is the caller's to say: pass (``prev_w``, ``_buf_parity``) or
        (``_recompute_prev``, ``_recompute_buf_parity``). No default, because the chains disagree
        on who a weight's neighbour is. ``predecessor_dtype`` is the dtype that weight actually
        gathers in, ``None`` if it never has -- passed in rather than read off the predecessor,
        because grouped weights cache their dtypes on the batch anchor, not per expert.

        Callers on the fwd chain skip grouped weights, which get their parity from
        ``_GTP_GROUPED_BUF_PARITY_COUNTER`` instead.
        """
        if predecessor is None or predecessor_dtype is None:  # nothing gathered to collide with
            return
        if predecessor._gather_buffer_identity(predecessor_dtype) != self._gather_buffer_identity(
            dtype
        ):
            return
        setattr(self, parity_attr, 1 - (getattr(predecessor, parity_attr, None) or 0))

    def _get_cache_key(
        self, dtype, fwd: bool, reduce_scatter: bool, recompute: bool = False
    ) -> tuple:
        """Build a cache key that includes the communication scheduling domain.

        ``GTPWeightCache.release`` retains a ticket's buffer pointer while returning the storage to
        its key's pool. Reuse is therefore safe only for operations serialized on the same GTP chain
        and process group. GRAPHED and UNGRAPHED chains use independent streams, as do collectives
        on different process groups, so sharing across either boundary can race even when shape and
        dtype match.

        Within one scheduling domain, weights with matching gathered shape and dtype share a
        buffer. Expert weights gathered in parallel use self.expert_idx to remain distinct, while
        the same expert index across layers shares a buffer.

        Grouped one-block-ahead chains additionally fold in the logical fc1/fc2 chain and a
        double-buffer parity. This keeps simultaneously live fc1/fc2 weights distinct and prevents
        a prefetched layer N+1 weight from overwriting the buffer still consumed by layer N.
        """

        # Sharing a stream does not serialize consumers on independent chains.
        # Their materialized views can be live simultaneously.
        scheduling_domain = (_stream_key(self.chain_id, self.group), self.chain_id)

        key: tuple
        if not isinstance(dtype, torch.dtype):
            key = (
                scheduling_domain,
                self._unsharded_shape_padded,
                dtype,
                fwd,
                not fwd,
                self.expert_idx,
                reduce_scatter,
            )
        else:
            key = (
                scheduling_domain,
                self._unsharded_shape_padded,
                dtype,
                self.expert_idx,
                reduce_scatter,
            )
        if getattr(self, "_hold_step_gather", False) and not reduce_scatter:
            # Its own buffer: the gather must outlive every same-shaped weight's gathers between
            # its first consume and the step's last.
            key = key + ("held", self._debug_name)
        elif _chain_is_grouped(self.chain_id):
            # Chain identity above keeps fc1/fc2 apart; parity alternates consecutive
            # blocks between two buffers.
            key = key + (self._double_buffer_parity(),)
        elif not reduce_scatter and getattr(self, "_buf_parity", None):
            # Set by _ensure_no_shared_buffer_with. Parity 0 keeps the shared buffer, so
            # only the second weight of an adjacent same-key pair costs an extra allocation.
            # Gather buffers only: an eager RS output is owned by one ticket at a time (see
            # release), so adjacent reduce-scatters cannot collide.
            key = key + (self._buf_parity,)
        if GTP_CONFIG.block_entry_gather and not (
            self._hold_step_gather
            or _chain_is_grouped(self.chain_id)
            or self.is_routed_expert
            or reduce_scatter
            or recompute
        ):
            # Main-stack block index mod 2, beside the parity above: block b+1's gathers then
            # alias only block b-1's buffers, whose GEMMs are queued before block b's entry,
            # so _issue_block_entry_gather can issue them there. Blockless (MTP, head) weights
            # take residue 0 and open no third set.
            block = self._gather_block
            key = key + ("block", block[0] % 2 if block is not None else 0)
        if recompute:
            # Two components, guarding two different collisions:
            #   "recompute" keeps these buffers away from the fwd ones, which may still hold a
            #   prefetch in flight when a recompute gather lands;
            #   the parity keeps recompute NEIGHBOURS apart. _buf_parity above cannot do that --
            #   it is decided against prev_w, and the recompute chain links different weights.
            key = key + ("recompute", getattr(self, "_recompute_buf_parity", None) or 0)
        return key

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

    def _all_gather_weight(
        self, async_op, fwd, nvtx_label=None, recompute=False, recompute_prev=None
    ):
        """Quantize (if needed) and all-gather weight. Returns (weight_total, handle).

        ``recompute=True`` targets the recompute chain's own buffer, not the fwd/bwd one;
        ``recompute_prev`` is this node's recompute-chain predecessor, used once to pick a
        non-colliding buffer.
        """
        if nvtx_label is None:
            nvtx_label = (
                self._debug_name + (".fwd" if fwd else ".bwd") + (".async" if async_op else ".sync")
            )
        nvtx_range_push(f"{nvtx_label}.all_gather_weight")

        weights, gather_weights, quantizers, out_buffers = self._prepare_gather(
            async_op, fwd, recompute=recompute, recompute_prev=recompute_prev
        )

        # 5. Communicate.
        gtp_remat_group = self._gtp_remat_group()
        if GTP_CONFIG.check_param_states and len(gather_weights) > 1:
            # Debug invariant: batched AG needs distinct output buffers per expert.
            assert len(set(id(b) for b in out_buffers)) == len(
                out_buffers
            ), "Duplicate output buffers in batched all-gather — experts need distinct cache keys"

        # ASYNC AG: issue on ag_stream so its tail reflects the collective's full lifecycle
        # (what external wait_stream(ag_stream) drains depend on). SYNC AG: stay on caller —
        # output ready on return.
        ag_ctx = self._enter_ag_stream(gtp_remat_group) if async_op else nullcontext()

        with ag_ctx:
            if len(gather_weights) > 1:
                nvtx_range_push(f"{nvtx_label}.batched_gtp_ag")
                results, handle = grouped_gather_along_first_dim(
                    gather_weights,
                    gtp_remat_group,
                    async_op=async_op,
                    quantizers=quantizers,
                    output_tensors=out_buffers,
                )
                nvtx_range_pop(f"{nvtx_label}.batched_gtp_ag")
            else:
                nvtx_range_push(f"{nvtx_label}.gtp_ag")
                weight_total, handle = gather_along_first_dim(
                    gather_weights[0],
                    gtp_remat_group,
                    quantizer=quantizers[0],
                    async_op=async_op,
                    output_tensor=out_buffers[0] if out_buffers is not None else None,
                )
                nvtx_range_pop(f"{nvtx_label}.gtp_ag")
                results = [weight_total]

            # Record each asynchronous gather's completion at issue time, before later
            # prefetches append unrelated work to the AG stream. Work.wait() establishes
            # the NCCL-to-AG-stream dependency before recording the consumer's event.
            if async_op:
                # TE synchronous fallbacks can return no Work even with async_op=True.
                if handle is not None:
                    handle.wait()
                event = self._recompute_ag_event if recompute else self.ag_event
                event.record()
                handle = None

        result = results if self.is_routed_expert else results[0]

        # 6. Wrap handle.
        if async_op:
            handle = GTPShardHandle(handle, weights)
        else:
            handle = None

        nvtx_range_pop(f"{nvtx_label}.all_gather_weight")
        return result, handle

    def _gtp_remat_group(self):
        """Return the gather process group, cached on the anchor."""
        gtp_remat_group = self._cached_gtp_remat_group
        if gtp_remat_group is None:
            gtp_remat_group = self._weights[0].group
            self._cached_gtp_remat_group = gtp_remat_group
        return gtp_remat_group

    def _enter_ag_stream(self, gtp_remat_group):
        """Order this chain's ag_stream after the caller's stream and return its context.

        The explicit outer->ag_stream event preserves the upstream quantize-writer edge the bare
        stream context drops; it is held on self so the event pool cannot recycle it between
        capture and replay.
        """
        outer_stream = torch.cuda.current_stream()
        ag_stream = get_ag_stream(self.chain_id, gtp_remat_group)
        if getattr(self, "_ag_outer_sync_event", None) is None:
            self._ag_outer_sync_event = torch.cuda.Event()
        outer_sync_event = self._ag_outer_sync_event
        outer_sync_event.record(outer_stream)
        ag_stream.wait_event(outer_sync_event)
        return torch.cuda.stream(ag_stream)

    def _prepare_gather(self, async_op, fwd, recompute=False, recompute_prev=None, transient=False):
        """Steps 0-4 of _all_gather_weight: the gather inputs, quantizers and output buffers.

        ``transient`` (forward only): fresh output buffers outside the GTP cache.

        Returns:
            ``(weights, gather_weights, quantizers, out_buffers)``.
        """
        weights = self._weights

        # 0. Wait for DDP's asynchronous parameter all-gather (and its post-gather quantize), if
        #    any, to finish on the shards we are about to read. GTP prefetches ahead of the module
        #    that owns the target weight, so that module's DDP pre-hook may not have run yet and
        #    the shard can still hold last iteration's values.
        #
        #    Forward only: backward re-reads what forward published, and recompute runs inside
        #    backward where a dispatch could gather into the grad-aliased buffer.
        if fwd and not in_activation_recompute_phase():
            register_capture_params_to_ensure_ready(weights)
            ensure_params_ready(weights)

        # 1. Transition state for async gathers. Skip during recompute-forward: it gathers
        #    rowwise (_ag_ticket_fwd) while a bwd-chain prefetch may hold an in-flight columnwise
        #    AG state (_ag_ticket_bwd) on the same weight — clobbering breaks the dgrad consume.
        if GTP_CONFIG.check_param_states and not in_activation_recompute_phase():
            new_state = GTPWeightState.ASYNC_WAIT if async_op else GTPWeightState.DATA_READY_SYNC
            for w in weights:
                w._set_state(new_state)

        # 2. Set FP8 usage direction (rowwise for fwd, columnwise for bwd) on the GATHER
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

        # 3. Build gather inputs. The gather collective takes the per-weight quantizers so it can
        #    reconstruct the gathered FP8 tensor's scale/metadata (None for BF16 GTP).
        if native_fp8:
            gather_weights = [w.quantized for w in weights]
        else:
            gather_weights = list(w.get_padded_shard() for w in weights)

        # 4. Cache checkout — use pooled buffers for both async and sync gathers
        #    to avoid allocating fresh memory each iteration. gather-buffer dtypes are stable
        #    post-construction (FP8 quantizer dtype for native-FP8 shards, else the BF16 dtype),
        #    so cache them on the anchor (self == weights[0]) instead of rebuilding each call.
        dtypes = self._cached_dtypes
        if dtypes is None:
            dtypes = [q.dtype if q is not None else w.dtype for q, w in zip(quantizers, weights)]
            self._cached_dtypes = dtypes
        if transient:
            out_buffers = [_transient_gather_buffer(p, dt) for p, dt in zip(weights, dtypes)]
            return weights, gather_weights, quantizers, out_buffers
        out_buffers = []
        cache = get_global_GTP_cache()
        # Match experts index-for-index: the cache key carries expert_idx, so expert k collides
        # with expert k of the neighbouring block, never with that block's anchor.
        prev_weights = recompute_prev._weights if recompute_prev is not None else []
        prev_dtypes = recompute_prev._cached_dtypes if recompute_prev is not None else None
        for idx, (p, dt) in enumerate(zip(weights, dtypes)):
            if recompute:
                if p._ag_ticket_recompute is None:
                    # Must run before reserve — it decides which buffer the ticket gets.
                    p._ensure_no_shared_buffer_with(
                        predecessor=prev_weights[idx] if idx < len(prev_weights) else None,
                        predecessor_dtype=(
                            prev_dtypes[idx] if prev_dtypes and idx < len(prev_dtypes) else None
                        ),
                        dtype=dt,
                        parity_attr="_recompute_buf_parity",
                    )
                    p._ag_ticket_recompute = cache.reserve(p, dt, fwd=True, recompute=True)
                    cache.get(p._ag_ticket_recompute)
                    cache.release(p._ag_ticket_recompute)
                out_buffers.append(cache.get(p._ag_ticket_recompute))
            elif fwd:
                if p._ag_ticket_fwd is None:
                    p._ag_ticket_fwd = cache.reserve(p, dt, fwd=True)
                    cache.get(p._ag_ticket_fwd)
                    cache.release(p._ag_ticket_fwd)
                out_buffers.append(cache.get(p._ag_ticket_fwd))
            else:
                if p._ag_ticket_bwd is None:
                    p._ag_ticket_bwd = cache.reserve(p, dt, fwd=False)
                out_buffers.append(cache.get(p._ag_ticket_bwd))

        return weights, gather_weights, quantizers, out_buffers

    def _wait_param_gather(self):
        # The underlying Work wait and event record were issued on the AG stream
        # with the gather. Retire host tracking here; the consumer still waits on
        # ag_event. Never re-record it after unrelated prefetches have been queued.
        if self._prefetch_handle is not None:
            self._prefetch_handle.wait()
            self._prefetch_handle = None

    def _all_gather_weight_on_demand(self, fwd, recompute=False, recompute_prev=None):
        # Only pass the recompute kwargs when they apply, so the fwd/bwd path keeps calling
        # _all_gather_weight with its original signature.
        if recompute:
            result, _ = self._all_gather_weight(
                async_op=False, fwd=fwd, recompute=True, recompute_prev=recompute_prev
            )
        else:
            result, _ = self._all_gather_weight(async_op=False, fwd=fwd)
        result = result if self.is_routed_expert else [result]
        result = [self._strip_padding(r) for r in result]
        result = [r.detach().requires_grad_(w.requires_grad) for r, w in zip(result, self._weights)]
        return result if self.is_routed_expert else result[0]

    def _learn_lookahead(self, seq: int) -> None:
        """Have the previous forward-phase consume issue this weight's gather from now on.

        Called on an on-demand forward-phase consume at ``seq`` (a chain head, or a re-consume
        no chain neighbour prefetches); the weight consumed at ``seq - 1`` issues it next time.
        Eager chains only: a captured graph would replay the issue without this host state.
        """
        issuer = _FWD_CONSUMES["last"]
        if issuer is None or _chain_is_graphed(self.chain_id) or _chain_is_graphed(issuer.chain_id):
            return
        entries = _LOOKAHEAD_AT.setdefault(seq - 1, [])
        if not any(i is issuer and t is self for i, t in entries):
            entries.append((issuer, self))

    def _lookahead_into_slot(self) -> bool:
        """Whether this weight's lookahead may gather into its own forward cache slots.

        It may when no other weight's ticket shares them: between the issue and the consume
        only this weight's own consumes read them, and those read the bytes the lookahead
        writes (the shards do not change inside a forward). A re-consumed weight (the repeated
        MTP layer's) must: the module consuming it first may keep that tensor for its backward,
        which aliases the slot, so a transient buffer would stay live to the memory peak.
        """
        cache = get_global_GTP_cache()
        return all(
            w._ag_ticket_fwd is not None and cache.owns_exclusively(w._ag_ticket_fwd)
            for w in self._weights
        )

    def _issue_lookahead(self, seq: int) -> None:
        """Async-gather this weight for its forward-phase consume at ``seq``, one consume ahead.

        The gather runs on the chain's ag_stream into the weight's own forward cache slots when
        it holds them alone (``_lookahead_into_slot``), else into transient buffers (caching
        allocator, freed once that consume's GEMMs have read them), never into a new slot.
        """
        _, gather_weights, quantizers, out_buffers = self._prepare_gather(
            True, True, transient=not self._lookahead_into_slot()
        )
        gtp_remat_group = self._gtp_remat_group()
        with self._enter_ag_stream(gtp_remat_group):
            if len(gather_weights) > 1:
                results, handle = grouped_gather_along_first_dim(
                    gather_weights,
                    gtp_remat_group,
                    async_op=True,
                    quantizers=quantizers,
                    output_tensors=out_buffers,
                )
            else:
                result, handle = gather_along_first_dim(
                    gather_weights[0],
                    gtp_remat_group,
                    quantizer=quantizers[0],
                    async_op=True,
                    output_tensor=out_buffers[0],
                )
                results = [result]
            # Record completion at issue time, as _all_gather_weight does.
            if handle is not None:
                handle.wait()
            self._lookahead_event.record()
        self._lookahead = (results, seq)
        _GTP_LOOKAHEADS.add(self)

    def _take_lookahead(self):
        """Return this consume's lookahead gather; the current stream waits on it here."""
        results, _ = self._lookahead
        self._lookahead = None
        _GTP_LOOKAHEADS.discard(self)
        torch.cuda.current_stream().wait_event(self._lookahead_event)
        if self._hold_step_gather:
            self._hold_gather(results)
        results = [self._strip_padding(r) for r in results]
        results = [
            r.detach().requires_grad_(w.requires_grad) for r, w in zip(results, self._weights)
        ]
        return results if self.is_routed_expert else results[0]

    def _hold_gather(self, buffers=None) -> None:
        """Hold the forward gather just consumed, for the rest of the step's consumes.

        ``buffers``: its padded output, one per weight; default the weights' forward slots.
        """
        if buffers is None:
            cache = get_global_GTP_cache()
            buffers = [cache.get(w._ag_ticket_fwd) for w in self._weights]
        self._held_gather = list(buffers)
        _GTP_HELD_GATHERS.add(self)

    def _get_held_weight(self):
        """Return the step's held gather. Its gather's ag_event orders this consume after it."""
        self.ag_event.wait()
        slots = get_global_GTP_cache()._slots
        tickets = [
            (
                w._ag_ticket_fwd
                if w._ag_ticket_fwd is not None and slots[w._ag_ticket_fwd].buf is b
                else None
            )
            for b, w in zip(self._held_gather, self._weights)
        ]
        result = self._consume_weights(self._held_gather, tickets)
        return result if self.is_routed_expert else result[0]

    def _consume_weights(self, buffers, tickets):
        """Return the tensors a consume hands out: each buffer stripped, as a detached leaf.

        A buffer that is its ticket's GTP-cache slot (``tickets`` entry not None) keeps its
        leaf for the next consume of that ticket: the slot keeps its buffer across steps, so
        the leaf is built once per buffer, and rebuilt when the slot holds a different one.
        The gathers write the buffer in place, so the leaf reads each step's weights. Autograd
        never writes the leaf's ``.grad``: consumers read it inside an autograd Function, whose
        backward sends the wgrad to main_grad, or pass a frozen (no-grad) weight. A
        transient buffer gets a new leaf and is not kept, so it is freed with its consume; so
        does a padded NVFP4 buffer, whose stripped columnwise data is a copy, not a view.
        """
        memo = self._consume_memo
        result = []
        for b, w, ticket in zip(buffers, self._weights, tickets):
            if self.pad_length and isinstance(b, NVFP4TensorStorage):
                ticket = None  # Stripping NVFP4 padding copies the columnwise data.
            kept = memo.get(ticket) if ticket is not None else None
            if kept is not None and kept[0] is b:
                result.append(kept[1])
                continue
            leaf = self._strip_padding(b).detach().requires_grad_(w.requires_grad)
            if ticket is not None:
                memo[ticket] = (b, leaf)
            result.append(leaf)
        return result

    def _prefetch_available(self) -> bool:
        """True when an all-gather was actually issued for THIS consume (either direction).

        A weight is prefetched by its chain neighbour -- predecessor in forward, successor in
        backward -- so one pass of the chain issues one AG per weight. MTP with
        --mtp-use-repeated-layer replays the MTP block once per depth while those neighbours run
        only once, so the second consume has no AG of its own. Taking the prefetched path there
        would cache.get() the previous AG's buffer: stale weights, silently, since the state
        guard is compiled out unless check_param_states is on.

        Falling back to an on-demand AG costs the overlap for that consume but keeps it correct.

        A peek (``_peek_gathered_weight``) that found no AG issues one itself and leaves the
        drained marker, so the consume that follows takes the prefetched path even at a chain
        head, where no neighbour ever issues an AG.
        """
        return (
            self._prefetch_handle is not None
            or self._gather_batch_leader is not None
            or getattr(self, "_already_ag_drained", False)
        )

    def _gather_event(self) -> torch.cuda.Event:
        """Return the event recorded when this weight's pending gather completes.

        A weight that rides in another weight's batched gather shares that leader's event.
        """
        leader = self._gather_batch_leader
        return (leader if leader is not None else self).ag_event

    def _get_prefetched_weight(self, fwd):
        # Stale-read guard: state must reflect an AG issued for this cycle;
        # otherwise cache.get() would return the prior iter's AG buffer.
        if GTP_CONFIG.check_param_states:
            for w in self._weights:
                assert w.state in (
                    GTPWeightState.ASYNC_WAIT,
                    GTPWeightState.DATA_READY,
                    GTPWeightState.DATA_READY_SYNC,
                ), (
                    f"[GTP] _get_prefetched_weight({'fwd' if fwd else 'bwd'}) on "
                    f"{self._debug_name} with state={w.state!r} — no AG issued; "
                    "cache.get() would return stale data. Check the chain's "
                    "_need_weight_prefetch flag and issuer's prefetch logic."
                )
        if self._gather_batch_leader is not None:
            # This weight rode in its block's batched gather: wait on the leader's event, which
            # was recorded when the batch completed. The leader retires the batch's host handle.
            self._gather_event().wait()
            self._gather_batch_leader = None
        else:
            # This handoff marker is specific to CUDA graphs: capture-side wait_async_comms
            # drains the producer's Work handle and sets it. In eager execution, the consumer
            # drains the handle directly instead.
            _was_drained = getattr(self, "_already_ag_drained", False)
            if _was_drained:
                # The producer consumed the Work handle and recorded ag_event. Clear the
                # host-side handoff marker, but retain the event wait that orders this consumer
                # after the AG.
                self._already_ag_drained = False
            else:
                # Intra-graph or eager consume: drain inline.
                self._wait_param_gather()
            self.ag_event.wait()

        # Retrieve prefetched results from cache
        cache = get_global_GTP_cache()
        tickets = [w._ag_ticket_fwd if fwd else w._ag_ticket_bwd for w in self._weights]
        result = self._consume_weights([cache.get(t) for t in tickets], tickets)
        return result if self.is_routed_expert else result[0]

    def _peek_gathered_weight(self, fwd: bool):
        """Return this weight's gathered tensor(s) WITHOUT consuming it in the prefetch chain.

        The virtual-expert weight bridge needs the gathered bytes before TE's GEMM consumes the
        weight (its push kernel copies them to the peers), while the consume
        (``all_gather_and_prefetch`` / ``all_gather_and_prefetch_bwd``) has to stay where TE
        issues it, so the chain's next prefetch keeps its place. The peek leaves the chain
        links, tickets and debug states exactly as that consume expects them:

        * already ready (a previous peek or external drain finished this AG): retain its event
          wait, so the returned data is usable on the caller's stream without another gather;
        * a prefetch is in flight (a chain neighbour issued this weight's AG): retire its
          host tracking and leave the ``_already_ag_drained`` hand-off marker. Both peek and
          consume wait on the completion event recorded when the AG was issued;
        * no prefetch (chain head, first iteration, MTP's second consume of a repeated layer):
          issue this weight's AG asynchronously, as a predecessor would have, then drain and mark
          it the same way; the consume reads it through the marker instead of gathering again;
        * ``weight_prefetch`` off: a synchronous gather, which the consume repeats (debug mode).

        The returned tensors are the cache buffers the consume hands out (nothing recycles their
        tickets before it), padding stripped; unlike the consume's result they are not detached
        copies, since the caller only reads their storage pointers.
        """
        if in_activation_recompute_phase():
            raise RuntimeError(
                f"[GTP] {self._debug_name}: peeking a gathered weight inside an activation-"
                "recompute phase is not supported (the recompute chain owns other buffers)."
            )
        if not GTP_CONFIG.weight_prefetch:
            return self._all_gather_weight_on_demand(fwd)
        if not self._prefetch_available():
            nvtx_label = self._debug_name + (".fwd" if fwd else ".bwd") + ".peek"
            _, handle = self._all_gather_weight(async_op=True, fwd=fwd, nvtx_label=nvtx_label)
            self._prefetch_handle = handle
        if self._prefetch_handle is not None:
            self._wait_param_gather()
        self._gather_event().wait()
        if self._gather_batch_leader is None:
            self._already_ag_drained = True

        cache = get_global_GTP_cache()
        result = [cache.get(w._ag_ticket_fwd if fwd else w._ag_ticket_bwd) for w in self._weights]
        result = [self._strip_padding(r) for r in result]
        return result if self.is_routed_expert else result[0]

    def _gather_buffer_ids(self, fwd) -> Optional[List[int]]:
        """Return the ids of this weight's forward (rowwise) or backward gather buffers.

        None while any of them is unassigned: backward buffers are checked out on first use, so
        a block batches its backward only once the first backward has fixed them.
        """
        slots = get_global_GTP_cache()._slots
        ids = []
        for w in self._weights:
            ticket = w._ag_ticket_fwd if fwd else w._ag_ticket_bwd
            buf = slots[ticket].buf if ticket is not None else None
            if buf is None:
                return None
            ids.append(id(buf))
        return ids

    def _batchable_buffer_ids(self, fwd, taken) -> Optional[List[int]]:
        """Return this weight's gather buffer ids if it may join a batched prefetch, else None.

        It must want this direction's prefetch, have no gather of its own in flight, and own
        buffers that none of ``taken`` (the batch so far, and weights still to be read) holds.
        """
        if not self._need_weight_prefetch or not (fwd or self._need_weight_prefetch_bwd):
            return None
        if self._prefetch_available():
            return None
        ids = self._gather_buffer_ids(fwd)
        if ids is None or any(i in taken for i in ids):
            return None
        return ids

    def _gather_batch_members(self, fwd, issuer) -> List["GTPShardedParam"]:
        """Return the weights to prefetch in one call with ``self``, issued by ``issuer``.

        The members are the run of chain weights of ``self``'s block and group that starts at
        ``self`` (in chain direction), plus the routed partner (fc1 <-> fc2) of the block. The
        run stops at the first weight sharing a buffer with the batch or with ``issuer``, whose
        GEMM is not issued yet (the cache gives same-shaped weights one buffer); the rest keeps
        the per-weight prefetch. Every buffer is one the per-weight gathers already use, so
        batching allocates nothing.

        Only a main-stack issuer batches. Heads and MTP blocks keep their per-weight prefetch:
        they re-consume weights within one pass (the embedding in the MTP forward, the MTP
        block once per depth), and a batch issued from such a re-consume would cover a block
        that already ran and leave its weights flagged for a read that never comes.
        """
        block = self._gather_block
        if block is None or issuer._gather_block is None:
            return [self]
        # The issuer's block must be read up to the issuer (chain order held); otherwise one of
        # its weights may still have to read a buffer this batch would overwrite.
        back = issuer
        while back is not None and back._gather_block == issuer._gather_block:
            if back._gather_batch_leader is not None or back._prefetch_handle is not None:
                return [self]
            back = back.prev_w if fwd else back.next_w
        taken = set(issuer._gather_buffer_ids(fwd) or ())
        members = []
        weight = self
        while weight is not None and weight._gather_block == block:
            ids = weight._batchable_buffer_ids(fwd, taken)
            if ids is None:
                break
            taken.update(ids)
            members.append(weight)
            weight = weight.next_w if fwd else weight.prev_w
        if not members:
            return [self]
        partner = self._gather_partner
        if partner is not None:
            # The partner's chain predecessor is gathered but not read yet.
            pending = partner.prev_w if fwd else partner.next_w
            pending_ids = (pending._gather_buffer_ids(fwd) or ()) if pending is not None else ()
            if partner._batchable_buffer_ids(fwd, taken.union(pending_ids)) is not None:
                members.append(partner)
        return members

    def _issue_prefetch(self, target, fwd, nvtx_label=None):
        """Issue ``target``'s async prefetch from this weight's consume.

        Batched with the rest of its block when ``target`` opens one (see
        ``_gather_batch_members``).
        """
        if target._gather_batch_leader is not None:
            return  # already in flight inside its block's batch
        handle = target._prefetch_handle
        if handle is not None and handle is target._block_entry_handle:
            # Leads the batch issued at the previous block's entry (_issue_block_entry_gather).
            # Only that handle: any other one still in flight is replaced as before.
            return
        if target._hold_step_gather and (
            target._held_gather is not None or target._prefetch_handle is not None
        ):
            # Held, or in flight: an issuer re-consumed within the pass (the MTP layer, once per
            # depth) would re-issue the same gather.
            return
        members = target._gather_batch_members(fwd, issuer=self)
        if len(members) > 1:
            target._all_gather_batch(members, fwd, nvtx_label=nvtx_label)
        else:
            _, handle = target._all_gather_weight(async_op=True, fwd=fwd, nvtx_label=nvtx_label)
            target._prefetch_handle = handle

    def _issue_block_entry_gather(self, fwd: bool) -> None:
        """At this main-stack block's first dense consume, issue the next block's dense batch.

        "Next" and "first" follow chain direction (``next_w`` forward, ``prev_w`` backward).
        The block-index residue in the cache key gives the next block buffers that alias only
        the block before this one, whose GEMMs the compute stream has queued before this
        consume, and _enter_ag_stream orders the gather after them. ``taken`` holds every
        buffer this block has yet to read; the batch stops at the first weight that shares one
        and the rest keeps its per-weight prefetch. Never during a recompute forward: that runs
        on its own _recompute_* chain and must not touch the bwd chain's _prefetch_handle.
        """
        block = self._gather_block
        if (
            not GTP_CONFIG.block_entry_gather
            or block is None
            or in_activation_recompute_phase()
            or _chain_is_grouped(self.chain_id)
            or self.is_routed_expert
        ):
            return
        before = self.prev_w if fwd else self.next_w
        if before is not None and before._gather_block == block:
            return  # not the block's first consume
        taken = set()
        weight = self
        while weight is not None and weight._gather_block == block:
            ids = weight._gather_buffer_ids(fwd)
            if ids is None:
                return
            taken.update(ids)
            weight = weight.next_w if fwd else weight.prev_w
        target = weight
        if (
            target is None
            or target._gather_block is None
            or target._gather_block[1] != block[1]
            or target._hold_step_gather
        ):
            return
        members = []
        weight = target
        while weight is not None and weight._gather_block == target._gather_block:
            ids = weight._batchable_buffer_ids(fwd, taken)
            if ids is None:
                break
            taken.update(ids)
            members.append(weight)
            weight = weight.next_w if fwd else weight.prev_w
        if len(members) > 1:
            target._all_gather_batch(members, fwd)
        elif members:
            _, handle = target._all_gather_weight(async_op=True, fwd=fwd)
            target._prefetch_handle = handle
        else:
            return
        target._block_entry_handle = target._prefetch_handle

    def _all_gather_batch(self, members, fwd, nvtx_label=None):
        """Prefetch ``members`` (``self`` first) in one coalesced all-gather, data and scales.

        One stream handoff and one completion event, both on ``self``, which also holds the
        batch's handle. Every other member points at ``self`` and waits on its event at its
        consume (see ``_get_prefetched_weight``).
        """
        if nvtx_label is None:
            nvtx_label = self._debug_name + (".fwd" if fwd else ".bwd") + ".block"
        nvtx_range_push(f"{nvtx_label}.all_gather_block")
        shards, gather_weights, quantizers, out_buffers = [], [], [], []
        for member in members:
            weights, member_inputs, member_quantizers, member_buffers = member._prepare_gather(
                True, fwd
            )
            shards += weights
            gather_weights += member_inputs
            quantizers += member_quantizers
            out_buffers += member_buffers
        gtp_remat_group = self._gtp_remat_group()
        with self._enter_ag_stream(gtp_remat_group):
            _, handle = grouped_gather_along_first_dim(
                gather_weights,
                gtp_remat_group,
                async_op=True,
                quantizers=quantizers,
                output_tensors=out_buffers,
            )
            # Record completion at issue time, as _all_gather_weight does.
            if handle is not None:
                handle.wait()
            self.ag_event.record()
        self._prefetch_handle = GTPShardHandle(None, shards)
        for member in members[1:]:
            member._gather_batch_leader = self
        nvtx_range_pop(f"{nvtx_label}.all_gather_block")

    def _wait_recompute_param_gather(self):
        # Recompute gathers record their own completion event at issue time too.
        if self._recompute_prefetch_handle is not None:
            self._recompute_prefetch_handle.wait()
            self._recompute_prefetch_handle = None

    def _recompute_prefetch_next(self, target, nvtx_label=None):
        # Issue target's rowwise (fwd) AG into its recompute slot. _all_gather_weight skips the
        # AG-state transition under recompute, so target's dgrad state is untouched; the write
        # lands in target._ag_ticket_recompute, which self is guaranteed not to be reading.
        _, handle = target._all_gather_weight(
            async_op=True, fwd=True, nvtx_label=nvtx_label, recompute=True, recompute_prev=self
        )
        target._recompute_prefetch_handle = handle

    def _get_recompute_prefetched_weight(self):
        # Recompute-chain analogue of _get_prefetched_weight (state-neutral; reads the
        # rowwise gather via the _recompute_* slot).
        # CUDA-graph handoff marker equivalent to _already_ag_drained for recompute AGs.
        if self._recompute_already_drained:
            # The producer consumed the Work handle and recorded _recompute_ag_event. Clear the
            # host-side handoff marker, but retain the event wait that orders this consumer.
            self._recompute_already_drained = False
        else:
            self._wait_recompute_param_gather()
        self._recompute_ag_event.wait()

        result = []
        cache = get_global_GTP_cache()
        for w in self._weights:
            result.append(cache.get(w._ag_ticket_recompute))
        result = [self._strip_padding(r) for r in result]
        result = [r.detach().requires_grad_(w.requires_grad) for r, w in zip(result, self._weights)]
        return result if self.is_routed_expert else result[0]

    def all_gather_and_prefetch_bwd(self, nvtx_label=None):
        """Backward variant: get the current weight (cached if prefetched, else sync gather)
        and async-prefetch prev_w.

        Safe via the coat-check cache: get() returns the current buffer to the pool, and the
        prefetch's checkout allocates a separate buffer if the pool is empty (current buffer
        still live via the caller's reference).

        Returns:
            weight_total
        """
        # Links are only created during forward, so every chain is complete by the first
        # backward all-gather. Logging here rather than at the end of the iteration means the
        # tables are still emitted if backward then fails, which is when they are most useful.
        if not type(self)._link_tables_flushed:
            type(self).flush_link_tables()

        # A successor's prefetch or a peek's own AG: either way an AG was issued for this
        # consume (the chain tail only ever has the latter).
        held = False
        if GTP_CONFIG.weight_prefetch and self._prefetch_available():
            result = self._get_prefetched_weight(False)
        elif self._held_gather is not None:
            result = self._get_held_weight()
            held = True
        else:
            result = self._all_gather_weight_on_demand(False)

        if GTP_CONFIG.weight_prefetch:
            self._issue_block_entry_gather(fwd=False)
        if (
            GTP_CONFIG.weight_prefetch
            and self.prev_w is not None
            and self.prev_w._need_weight_prefetch
            and self.prev_w._need_weight_prefetch_bwd
        ):
            # Pre-AG work (quantize, ticket lookup) runs on caller's stream; the NCCL collective
            # is wrapped on ag_stream inside _all_gather_weight (see its async/sync gate).
            self._issue_prefetch(self.prev_w, fwd=False, nvtx_label=nvtx_label)

        # The unsharded tensor has been returned, no pending work so reset state to NONE
        if GTP_CONFIG.check_param_states:
            for w in self._weights:
                w._set_state(GTPWeightState.NONE)

        if GTP_CONFIG.weight_prefetch and self.next_w is not None and not held:
            cache = get_global_GTP_cache()
            for w in self._weights:
                cache.release(w._ag_ticket_bwd)

        return result

    def batched_all_gather_and_prefetch_bwd(self, nvtx_label=None):
        """Batched backward all-gather + prefetch. Wrapper around all_gather_and_prefetch_bwd."""
        assert self.is_routed_expert and self.weight_list is not None
        return self.all_gather_and_prefetch_bwd(nvtx_label=nvtx_label)

    def all_gather_and_prefetch(self, fwd: bool = True, nvtx_label: str = None):
        """All-gather the current weight and async-prefetch the next.

        Returns:
            weight_total
        """
        # During an activation-recompute forward (runs in backward), route consume +
        # prefetch through the recompute-forward chain on its own _recompute_* slot
        # (see __init__) instead of the fwd/bwd chains; lazy-built below.
        in_recompute = in_activation_recompute_phase()
        use_recompute_chain = in_recompute and GTP_CONFIG.weight_prefetch

        # Reaching a forward gather proves the previous backward finished, so the chains it
        # built are complete. Mirrors flush_link_tables, which fires on the first backward AG.
        if not in_recompute and not type(self)._recompute_link_tables_flushed:
            type(self).flush_recompute_link_tables()

        # Not under capture: a captured fold would replay its copy for every later write.
        if (
            GTP_CONFIG.copy_first_wgrad_fold
            and not in_recompute
            and not torch.cuda.is_current_stream_capturing()
        ):
            for w in self._weights:
                w._gtp_main_grad_zero = not getattr(w, "grad_added_to_main_grad", True)

        # Number the forward-phase consumes; the first output-layer consume ends the phase.
        seq = None
        if not in_recompute and _FWD_CONSUMES["phase"]:
            if self._ends_forward_phase:
                _FWD_CONSUMES["phase"] = False
            else:
                seq = _FWD_CONSUMES["seq"] = _FWD_CONSUMES["seq"] + 1

        # Consume current weight.
        if use_recompute_chain and self._recompute_prev is not None:
            result = self._get_recompute_prefetched_weight()
        elif not in_recompute and GTP_CONFIG.weight_prefetch and self._prefetch_available():
            # A predecessor's prefetch or a peek's own AG (chain head, first iteration, MTP
            # second consume): an AG was issued for this consume either way.
            result = self._get_prefetched_weight(True)
            if self._hold_step_gather:
                self._hold_gather()
        elif not in_recompute and self._held_gather is not None:
            result = self._get_held_weight()
        elif use_recompute_chain:
            # Recompute chain head. It still needs the recompute buffer, and on the first
            # backward the chain links do not exist yet, so take the predecessor from the cursor.
            result = self._all_gather_weight_on_demand(
                True,
                recompute=True,
                recompute_prev=(
                    self._recompute_prev
                    or type(self)._get_recompute_chain_state(self.chain_id)["last_weight"]
                ),
            )
        elif seq is not None and self._lookahead is not None and self._lookahead[1] == seq:
            # A forward-phase on-demand consume, gathered one consume ahead.
            result = self._take_lookahead()
        else:
            # On-demand: fwd chain head or first-iter build. Deliberately called with the
            # original signature so the recompute plumbing never perturbs the fwd path.
            result = self._all_gather_weight_on_demand(True)
            if self._hold_step_gather and not in_recompute:
                self._hold_gather()
            if seq is not None and seq > 1 and self.prefetch_initialized:
                self._learn_lookahead(seq)

        if not in_recompute and GTP_CONFIG.weight_prefetch:
            self._issue_block_entry_gather(fwd=fwd)
        # Prefetch next weight on the matching chain.
        if (
            use_recompute_chain
            and self._recompute_next is not None
            and self._recompute_next._need_weight_prefetch
        ):
            self._recompute_prefetch_next(self._recompute_next, nvtx_label=nvtx_label)
        elif (
            not in_recompute
            and GTP_CONFIG.weight_prefetch
            and self.next_w is not None
            and self.next_w._need_weight_prefetch
        ):
            # Pre-AG work on caller; NCCL wrap lives at the collective site
            # inside _all_gather_weight. See all_gather_and_prefetch_bwd.
            self._issue_prefetch(self.next_w, fwd=fwd, nvtx_label=nvtx_label)

        # Issue the lookahead gathers of the next forward-phase consume.
        if seq is not None:
            for issuer, target in _LOOKAHEAD_AT.get(seq, ()):
                if issuer is self and target._lookahead is None:
                    target._issue_lookahead(seq + 1)
            _FWD_CONSUMES["last"] = self

        # Unsharded tensor returned, no pending work → reset state to NONE. Skip during recompute:
        # a bwd-chain prefetch may hold an in-flight AG state this weight's later dgrad needs.
        if GTP_CONFIG.check_param_states and not in_recompute:
            for w in self._weights:
                w._set_state(GTPWeightState.NONE)

        cls = type(self)

        # Lazy-build the recompute-forward prefetch chain (first backward, in recompute order).
        # Consume/prefetch above used the prior iter's links, so the first backward runs on-demand
        # while these are established.
        if in_recompute and not self._recompute_initialized:
            rchain = cls._get_recompute_chain_state(self.chain_id)
            last_r = rchain["last_weight"]
            if last_r is not None and last_r._recompute_next is None:
                last_r._recompute_next = self
                self._recompute_prev = last_r
                # Only once a link exists, so the head lands in row 0 -- same as the fwd table.
                cls._recompute_link_table_row(last_r, self, rchain)
            self._recompute_initialized = True
            rchain["last_weight"] = self

        # Lazy population of the fwd/bwd linked list: link previous weight to current.
        # Uses per-chain state so dense and expert chains never cross-link.
        chain = cls._get_chain_state(self.chain_id)
        if not self.prefetch_initialized:
            last_w = chain["last_weight"]
            if last_w is not None and last_w.next_w is None:
                cls._buffer_link_table_row(last_w, self, chain)
                last_w.next_w = self
                self.prev_w = last_w

            cache = get_global_GTP_cache()

            # Set the fwd ag buffer (gather quantizer copy — the param's own quantizer is
            # reserved for the optimizer's update path; see attach_gtp_to_presharded_module).
            quantizers = [getattr(w, "_gtp_gather_quantizer", None) for w in self._weights]
            dtypes = [
                q.dtype if q is not None else w.dtype for q, w in zip(quantizers, self._weights)
            ]
            # Must run before the reserve below — it decides which buffer the ticket gets.
            # Grouped/routed weights take their fwd parity from _double_buffer_parity instead.
            prev_w = self.prev_w
            if not _chain_is_grouped(self.chain_id) and not self.is_routed_expert:
                self._ensure_no_shared_buffer_with(
                    predecessor=prev_w,
                    predecessor_dtype=(
                        prev_w._cached_dtypes[0]
                        if prev_w is not None and prev_w._cached_dtypes
                        else None
                    ),
                    dtype=dtypes[0],
                    parity_attr="_buf_parity",
                )

            for w, dt in zip(self._weights, dtypes):
                w._ag_ticket_fwd = cache.reserve(w, dt, fwd=True)
                cache.get(w._ag_ticket_fwd)
                cache.release(w._ag_ticket_fwd)

            self.prefetch_initialized = True
            chain["last_weight"] = self

        return result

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
            self._rs_comm_group(), collective="rs"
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

        # Its GEMM is held for the next GDP backward scan (gtp_wgrad_stream).
        held = (
            getattr(self, gtp_wgrad_stream.DEFER_ATTR, False)
            and not self._wgrad_accum_enabled
            and gtp_wgrad_stream.hold_deferred()
            and gtp_wgrad_stream.active()
        )
        # TODO: Merge the ring wgrad slot and symmetric wgrad slot into a single slot.
        rs_group = self._rs_comm_group()
        if uses_gtp_symm_pool(rs_group, collective="rs"):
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
                and (self._wgrad_rs_handle is not None or self._rs_fold_done is not None)
                and (_FULL_ITERATION or not torch.cuda.is_current_stream_capturing())
                and not symmetric_wgrad_pool.has_free(
                    self._unsharded_shape_padded, self.main_grad.dtype, rs_group
                )
            ):
                self._wait_reduce_scatter(finalize_grad=True)
                self._already_finalized = False  # cascade must not skip the next one
                # The drain orders only rs_stream; the wgrad GEMM writes this buffer on the
                # compute stream, so fence it or the GEMM clobbers an in-flight send.
                self.rs_event.wait()

            buf = _alloc_symmetric_wgrad_buffer(self, self.main_grad.dtype, self.device, held=held)
            self._wgrad_symm_slot = buf
            out = buf[: self._unsharded_shape[0]]
            if held:
                prepare = gtp_wgrad_stream.PREPARE_ATTR
                setattr(out, prepare, getattr(buf, prepare))
                delattr(buf, prepare)
        else:
            out = _wgrad_pool_get(self._unsharded_shape, self.main_grad.dtype, self.device)
        # Marks a GEMM writing it as a GTP wgrad GEMM (gtp_wgrad_stream), held or not.
        setattr(out, gtp_wgrad_stream.BUFFER_ATTR, True)
        setattr(out, gtp_wgrad_stream.DEFER_ATTR, held)
        return out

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

        Returns a cached dummy wgrad; sync callers use it as the graph-safe grad, async drains
        discard it. The real gradient is already in main_grad; DDP only needs
        the readiness notification.
        """
        if hasattr(param, "grad_added_to_main_grad"):
            param.grad_added_to_main_grad = True
        # Preserve the zero_out_wgrad convention for the placeholder returned to autograd.
        if getattr(param, "zero_out_wgrad", False):
            dummy_grad = get_dummy_wgrad(list(param.main_grad.shape), param.dtype, zero=True)
        else:
            dummy_grad = get_dummy_wgrad(list(param.main_grad.shape), param.dtype)
        hook = getattr(param, "_grad_accum_hook", None)
        if hook is not None:
            if _chain_is_graphed(param.chain_id):
                register_capture_wgrad_finalize(param)
            # The real reduced gradient is already in main_grad. Discard any
            # autograd placeholder before notifying DDP, including a dummy left
            # by a previous MTP use or an ordinary warmup allocation. Capturing
            # an add from that dummy could retain its address after it is freed.
            param.grad = None
            hook()

        param._set_rs_state(GTPWeightState.NONE)
        return dummy_grad

    def _wait_reduce_scatter(self, finalize_grad=False) -> bool:
        """Wait on this weight's in-flight wgrad reduce-scatter, optionally accumulating it.

        Enters the rs_stream context so handle.wait() + rs_event.record() land on rs_stream
        (mirrors _wait_param_gather). With finalize_grad=True, main_grad.add_ also runs on
        rs_stream right after the NCCL RS — starts during AG drain, not after, avoiding
        SM-saturation that blocks cross-graph overlap.

        Returns:
            True if this weight had a reduce-scatter in flight and it was waited on, False if
            there was nothing to wait for. wgrad_reduce_scatter needs to tell those apart
            before it reads the result buffer.
        """
        if self._rs_fold_done is not None:
            # Already waited and folded on the RS stream at issue; only its host side is owed.
            if finalize_grad:
                self._complete_rs_fold()
                self._already_finalized = True
            return True
        waited = False
        rs_stream = self._get_rs_stream()
        with torch.cuda.stream(rs_stream):
            if self._wgrad_rs_handle is not None:
                waited = True
                self._wgrad_rs_handle.wait()
                self._record_wgrad_ring_slots_ready()
                self._wgrad_rs_handle = None
                self.rs_event.record()
                if finalize_grad:
                    cache = get_global_GTP_cache()
                    _fold_wgrad_rs_into_main_grad(
                        self, [cache.get(w._rs_ticket) for w in self._weights]
                    )
                    for w in self._weights:
                        cache.release(w._rs_ticket)
                    # Fire grad-ready AFTER all adds (separate loop so a bucket-completing
                    # grad-ready can't dispatch the RS before a sibling's add). With autograd
                    # grad-ready suppressed for GTP params (DDP register_grad_accum_hook), this
                    # is the only grad-ready for a weight finalized here; else the bucket orphans.
                    for w in self._weights:
                        self._handle_megatron_grad_accum(w)
                    self._already_finalized = True
        if self._rs_unsummed_shards is None:
            self._release_wgrad_scratch(stream=rs_stream, ready_event=self.rs_event)
        else:
            # Unsummed shards still owe their fold, which releases the all-to-all scratch.
            self._release_wgrad_scratch(
                ("_wgrad_input_bufs",), stream=rs_stream, ready_event=self.rs_event
            )
        return waited

    def _rs_comm_group(self):
        """The communicator this weight's wgrad reduce-scatter runs on: the group's twin from
        register_gtp_rs_group for an eager chain, else the group itself."""
        if _chain_is_graphed(self.chain_id):
            return self.group
        return _GTP_RS_GROUPS.get(self.group.group_name, self.group)

    def _get_rs_stream(self) -> torch.cuda.Stream:
        """This weight's reduce-scatter stream (cached)."""
        rs_stream = self._cached_rs_stream
        if rs_stream is None:
            rs_stream = get_rs_stream(self.chain_id, self._rs_comm_group())
            self._cached_rs_stream = rs_stream
        return rs_stream

    def _fold_on_rs_stream(self) -> None:
        """Fold the reduce-scatter just issued into main_grad on its RS stream, at completion.

        The RS stream waits for the collective, then runs the fold, so no other stream waits
        here. The fold-done event it records orders what reads main_grad or reuses the buffers
        afterwards; _complete_rs_fold hands it on at the cascade's host point.
        """
        cache = get_global_GTP_cache()
        with torch.cuda.stream(self._get_rs_stream()):
            self._wgrad_rs_handle.wait()
            self._record_wgrad_ring_slots_ready()
            self._wgrad_rs_handle = None
            self.rs_event.record()
            nvtx_range_push(f"{self._debug_name}.gtp_wgrad_accum_on_rs")
            _fold_wgrad_rs_into_main_grad(self, [cache.get(w._rs_ticket) for w in self._weights])
            nvtx_range_pop(f"{self._debug_name}.gtp_wgrad_accum_on_rs")
            self._rs_fold_done = torch.cuda.Event()
            self._rs_fold_done.record()

    def _complete_rs_fold(self) -> None:
        """Host side of a fold already run on the RS stream, where the cascade folds.

        Fires grad-ready with the fold-done event on each weight, which the DDP grad sync waits
        on (``_gtp_main_grad_ready_event``) instead of the compute stream, then returns the RS
        outputs and the send buffers, tagged with that event.
        """
        done = self._rs_fold_done
        self._rs_fold_done = None
        cache = get_global_GTP_cache()
        for w in self._weights:
            w._gtp_main_grad_ready_event = done
            self._handle_megatron_grad_accum(w)
            cache.release(w._rs_ticket)
        self._release_wgrad_scratch(ready_event=done)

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
        if _wgrad_fold_kernel() is not None:
            # The fold kernel sums the shards straight into main_grad, so the handle only waits
            # and the scratch is held until that fold (index-aligned with self._weights).
            handle = _ShardsOnlyWorkHandle(handle.all_to_all_handle)
            self._rs_unsummed_shards = (self._rs_unsummed_shards or []) + [a2a_buf]
        return out_buffer, handle

    def _release_unsummed_shards(self, ready_event) -> None:
        """Drop the fp32-accum shards an RS left to the fold kernel, freeing their scratch."""
        if self._rs_unsummed_shards is None:
            return
        self._rs_unsummed_shards = None
        self._release_wgrad_scratch(
            ("_rs_a2a_bufs",), stream=torch.cuda.current_stream(), ready_event=ready_event
        )

    def _rs_uses_fp32_accumulation(self) -> bool:
        """Whether this weight's reduce-scatter is the fp32-accumulation all-to-all.

        It is skipped at group size <= 2 and on symm-registered groups. Its shard sum stays FP32
        all the way into main_grad.add_, so a BF16 main_grad rounds once per microbatch instead
        of once into a BF16 output and again on the add.
        """
        return (
            GTP_CONFIG.reduce_scatter_with_fp32_accumulation
            and self.group.size() > 2
            and not uses_gtp_symm_pool(self.group, collective="rs")
        )

    def _reduce_scatter(self, wgrads, async_op, nvtx_label=None):
        """Reduce-scatter one or more wgrads → (outputs, handle, release_bufs). Single
        tensor: plain RS; multiple: coalesced RS. ``release_bufs`` are the send buffers
        to free once the collective has been waited on."""
        if nvtx_label is None:
            nvtx_label = self._debug_name + ".bwd" + (".async" if async_op else ".sync")

        # With the fold kernel the flag is set on the reduced shard instead, by the fold.
        tracker = getattr(self, "_nonfinite_wgrad_tracker", None)
        if tracker is not None and _wgrad_fold_kernel() is None:
            tracker.record(self._nonfinite_wgrad_slots, wgrads)
        # Shards an earlier RS left for a fold that never came (that result is dropped, as the
        # summed output of such an RS would be).
        self._release_unsummed_shards(self.rs_event)

        # MEAN reduce-scatter: pre-scale wgrad so the SUM collective yields the gtp_remat mean.
        self._prescale_wgrads_for_mean_rs(wgrads)

        if GTP_CONFIG.check_param_states:
            new_rs_state = GTPWeightState.ASYNC_WAIT if async_op else GTPWeightState.DATA_READY_SYNC
            for w in self._weights:
                w._set_rs_state(new_rs_state)

        wgrads, release_bufs = self._prepare_wgrad_reduce_scatter_inputs(wgrads)

        # fp32-accum all-to-all: skipped at size <= 2 and on symm-registered groups. Its shard
        # sum stays FP32 all the way into main_grad.add_, so a BF16 main_grad rounds once per
        # microbatch instead of once into a BF16 output and again on the add.
        fp32_accumulation = self._rs_uses_fp32_accumulation()

        if async_op:
            dtypes = [torch.float32 if fp32_accumulation else w.dtype for w in wgrads]
            out_buffers = []
            cache = get_global_GTP_cache()
            for p, dt in zip(self._weights, dtypes):
                if p._rs_ticket is None:
                    p._rs_ticket = cache.reserve(p, dt, fwd=False, reduce_scatter=True)
                out_buffers.append(cache.get(p._rs_ticket))
        else:
            out_buffers = [None] * len(wgrads)

        # ASYNC RS: issue on rs_stream so its tail reflects the collective's full lifecycle
        # (what external wait_stream(rs_stream) drains depend on). The explicit outer→rs_stream
        # sync event preserves the wgrad-GEMM writer edge the bare stream context drops; held on
        # self so the event pool can't recycle it between capture and replay. Mirrors the AG path.
        # SYNC RS: stay on caller — output ready on return.
        rs_group = self._rs_comm_group()
        if rs_group is not self.group:
            _ENGAGED.add("separate_rs_communicator")
        if async_op:
            outer_stream = torch.cuda.current_stream()
            rs_stream = self._get_rs_stream()
            if getattr(self, "_rs_outer_sync_event", None) is None:
                self._rs_outer_sync_event = torch.cuda.Event()
            outer_sync_event = self._rs_outer_sync_event
            outer_sync_event.record(outer_stream)
            rs_stream.wait_event(outer_sync_event)
            rs_ctx = torch.cuda.stream(rs_stream)
        else:
            rs_ctx = nullcontext()

        with rs_ctx:
            if fp32_accumulation:
                nvtx_range_push(f"{nvtx_label}.gtp_rs_fp32accum")
                outputs, sum_handles = [], []
                if len(wgrads) > 1:
                    # Batched: group the all-to-alls into one ncclGroupStart/End, exactly like
                    # the plain batched RS below. Unlike that path we cannot hand the manager
                    # back as the handle: the manager waits only on the underlying NCCL collective
                    # to complete, and each fp32-accum handle still owes a local FP32 sum. So the
                    # sums are deferred behind the manager's work in one composite handle.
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
                if self._rs_unsummed_shards is None:  # else the fold releases it
                    self._release_wgrad_scratch(("_rs_a2a_bufs",), ready_event=self.rs_event)
                return outputs, None, release_bufs

            if len(wgrads) == 1:
                nvtx_range_push(f"{nvtx_label}.gtp_rs")
                out, handle = reduce_scatter_along_first_dim(
                    wgrads[0], rs_group, async_op=async_op, output=out_buffers[0]
                )
                nvtx_range_pop(f"{nvtx_label}.gtp_rs")
                return [out], handle, release_bufs

            outputs = []
            nvtx_range_push(f"{nvtx_label}.batched_gtp_rs")
            # reduce_scatter_tensor uses fast-path coalescing. Adding device coalescing
            # can replace its Work handle with an outer Work, retaining input tensors
            # after the returned handle is waited on.
            with torch.distributed._coalescing_manager(group=rs_group, async_ops=async_op) as cm:
                for out_buffer, tensor in zip(out_buffers, wgrads):
                    out, _ = reduce_scatter_along_first_dim(tensor, rs_group, output=out_buffer)
                    outputs.append(out)
            nvtx_range_pop(f"{nvtx_label}.batched_gtp_rs")

            return outputs, cm if async_op else None, release_bufs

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
                if uses_gtp_symm_pool(weight._rs_comm_group(), collective="rs"):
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

    def wgrad_reduce_scatter(self, wgrad, nvtx_label=None, async_op=None, held=False):
        """Reduce-scatter wgrad(s): sync for the last weight, async+deferred for others.
        Accepts a single tensor (non-routed) or a list (routed experts).

        A wgrad whose GEMM gtp_wgrad_stream holds is reduce-scattered when that GEMM is
        enqueued (``held``). By then the chain predecessor's cascade has passed it, so its fold
        is owed late, like a chain head's. Its own cascade step runs at the hold, where it would
        run without the hold, so the chain successor folds and frees its buffers there.

        Returns:
            Single tensor or list for sync (last weight) — backward returns this.
            None or tuple of Nones for async — backward returns this.
        """
        if gtp_wgrad_stream.holds(wgrad):
            gtp_wgrad_stream.hold_finalize(
                lambda: self.wgrad_reduce_scatter(wgrad, nvtx_label=nvtx_label, held=True)
            )
            if GTP_CONFIG.async_reduction:
                self._drain_next_w_reduce_scatter()
            return None
        if hasattr(wgrad, gtp_wgrad_stream.PREPARE_ATTR):
            raise RuntimeError(
                f"[GTP] {self._debug_name}: its wgrad GEMM wrote a held send buffer without "
                "being held, so it never waited for the buffer's prior use."
            )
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
            if GTP_CONFIG.async_reduction:
                self._drain_next_w_reduce_scatter()
            return ret

        # MTP feeds embedding and output_layer into more than one GEMM per forward, so they get
        # more than one backward. The previous reduce-scatter may still be running: starting
        # another would reuse this weight's ticket, i.e. the same output buffer, and overwrite
        # the one handle we track -- discarding that gradient with no error. Finish it first.
        if GTP_CONFIG.async_reduction and (
            self._wgrad_rs_handle is not None or self._rs_fold_done is not None
        ):
            self._wait_reduce_scatter(finalize_grad=True)
            # Accounted for here, so the cascade below must not skip the next one.
            self._already_finalized = False

        late_fold = False
        if async_op is None:
            # An eager fp32-accum chain head may go async too, and a held wgrad does; its fold
            # is then owed late (see _GTP_LATE_FOLDS) instead of waiting on the compute stream
            # right after issue.
            late_fold = (
                GTP_CONFIG.async_reduction
                and (
                    held
                    or (
                        GTP_CONFIG.late_chain_head_fold
                        and self.prev_w is None
                        and self._rs_uses_fp32_accumulation()
                    )
                )
                and not _chain_is_graphed(self.chain_id)
                and not torch.cuda.is_current_stream_capturing()
            )
            async_op = GTP_CONFIG.async_reduction and (self.prev_w is not None or late_fold)
        if async_op:
            # Async RS (not last weight — deferred finish). Pre-RS work on caller; NCCL wrap
            # lives at the collective site inside _reduce_scatter (mirrors the AG prefetch sites).
            with gtp_wgrad_stream.issue_context(async_op=True):
                _, rs_handle, release_bufs = self._reduce_scatter(
                    wgrads, async_op=True, nvtx_label=nvtx_label
                )
            self._wgrad_rs_handle = GTPShardHandle(rs_handle, weights, reduce_scatter=True)
            # Cannot recycle yet: the async RS is still reading these on rs_stream.
            self._wgrad_input_bufs = release_bufs
            if self._rs_comm_group() is not self.group:
                # Own communicator: fold at completion on the RS stream; the host side stays
                # one RS later (_complete_rs_fold), where the cascade folds on the compute stream.
                self._fold_on_rs_stream()
                if held:
                    # The late fold comes after the next held wgrad checks out its send buffer.
                    # Hand this one back now, tagged with the fold's completion, so the pool
                    # keeps one buffer; the next held GEMM waits for it (PREPARE_ATTR).
                    self._release_wgrad_scratch(
                        ("_wgrad_input_bufs",), ready_event=self._rs_fold_done
                    )
            ret = tuple([None] * len(wgrads)) if batched else None
        else:
            # Sync reduce-scatter — reached as the natural chain-head case; the RS is
            # complete on return, so the send buffers recycle immediately.
            with gtp_wgrad_stream.issue_context(async_op=False):
                wgrads, _, release_bufs = self._reduce_scatter(
                    wgrads, async_op=False, nvtx_label=nvtx_label
                )
            self._record_wgrad_ring_slots_ready()
            nvtx_range_push(f"{nvtx_label}.gtp_wgrad_accum")
            _fold_wgrad_rs_into_main_grad(self, wgrads)
            nvtx_range_pop(f"{nvtx_label}.gtp_wgrad_accum")
            result = [self._handle_megatron_grad_accum(p) for p in weights]
            # The sync RS is complete: hand the inputs to the shared release path.
            self._wgrad_input_bufs = release_bufs
            self.rs_event.record()
            self._release_wgrad_scratch(ready_event=self.rs_event)
            ret = result if batched else result[0]

        # Issued after this one, so an owed fold never waits ahead of it on the NIC.
        _advance_late_folds()
        if late_fold:
            _GTP_LATE_FOLDS.append([self, _LATE_FOLD_DEPTH])
            if not held:
                _ENGAGED.add("late_chain_head_fold")

        # Wait for last reduce scatter if it was async
        # Currently only support reduce scattering in reverse order
        if GTP_CONFIG.async_reduction and not held:
            self._drain_next_w_reduce_scatter()

        return ret

    def _drain_next_w_reduce_scatter(self):
        """Cascade step: finalize the chain successor's in-flight reduce-scatter, if any."""
        if self.next_w is not None:
            # Backward normally walks the chain in reverse, so next_w has already started its
            # reduce-scatter by now. That only holds while each weight is used once per forward.
            # MTP's second embedding lookup sits late in the forward, so the embedding's backward
            # runs before decoder layer 0 has reduce-scattered anything -- the fold checks first.
            self.next_w._fold_finished_reduce_scatter()

    def _fold_finished_reduce_scatter(self) -> None:
        """Fold this weight's async reduce-scatter into main_grad on the current stream, after
        waiting for it there, and fire grad-ready. Shared by the cascade and the late folds.

        A reduce-scatter already folded on its RS stream (_fold_on_rs_stream) only completes its
        host side here: no stream waits."""
        if self._rs_fold_done is not None:
            self._complete_rs_fold()
            return
        if not self._wait_reduce_scatter():
            return  # not reduce-scattered yet, or something already finalized it
        if getattr(self, "_already_finalized", False):
            self._already_finalized = False
            # No fence needed here: nothing else shares these weights' vocab-sized
            # bucket, and the one path that does re-pop them within this backward
            # (get_wgrad_tensor's high-water guard) fences on rs_event itself.
            return
        self.rs_event.wait()
        cache = get_global_GTP_cache()
        wgrads = [cache.get(w._rs_ticket) for w in self._weights]
        nvtx_range_push(f"{self._debug_name}.gtp_wgrad_accum_deferred")
        _fold_wgrad_rs_into_main_grad(self, wgrads)
        nvtx_range_pop(f"{self._debug_name}.gtp_wgrad_accum_deferred")
        for w in self._weights:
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
        same buffers. See ``_peek_gathered_weight``.
        """
        return self._peek_gathered_weight(fwd=True)

    def peek_group_for_backward(self):
        """Backward counterpart of :meth:`peek_group_for_forward`."""
        return self._peek_gathered_weight(fwd=False)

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
        has already drained the async comms.
        """
        if self._wgrad_accum_buf is None:
            return
        wgrad = self._wgrad_accum_buf
        self._wgrad_accum_buf = None
        label = f"{self._debug_name}.gtp_wgrad_accum_flush"
        return self.wgrad_reduce_scatter(wgrad, nvtx_label=label, async_op=async_op)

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
    """Internal slot backing a persistent ticket in the GTP buffer cache."""

    key: tuple  # cache key (shape, dtype, ...)
    param: "GTPShardedParam"  # for lazy allocation metadata
    dtype: object  # torch.dtype or tex.DType
    reduce_scatter: bool
    fwd: bool
    chain_id: str = GTPChain.GRAPHED.value  # chain this slot belongs to
    buf: Optional[torch.Tensor] = field(default=None)  # None when released or after clear()


class GTPWeightCache:
    """Ticket-based buffer pool for GTP all-gather / reduce-scatter buffers.

    - reserve(param, dtype, fwd) → ticket: assign a persistent ticket (no buffer yet).
    - get(ticket) → buffer: return the buffer, lazily (re)allocating from pool or fresh.
    - release(ticket): return the buffer to the pool; ticket stays valid.
    - clear(): drop all buffers/pools; tickets stay valid, next get() allocates fresh.
    """

    # Bytes per element for known dtypes (for logging). Add entries when GTP caches buffers of
    # new quantized dtypes — only DType values the TE pybind bindings expose (verify via
    # hasattr(tex.DType, ...) before adding speculative entries).
    _BYTES_PER_ELEMENT = {
        torch.bfloat16: 2,
        torch.float16: 2,
        torch.float32: 4,
        tex.DType.kFloat4E2M1: 0.5,
        tex.DType.kFloat8E4M3: 1,
        tex.DType.kFloat8E5M2: 1,
    }

    def __init__(self):
        self._pool: Dict[tuple, List[torch.Tensor]] = defaultdict(list)
        self._slots: Dict[int, _TicketSlot] = {}
        self._next_ticket: int = 0
        self._total_bytes: int = 0  # running total of allocated bytes
        # owns_exclusively() answers, valid until get() assigns a buffer or clear() drops them.
        self._exclusive: Dict[int, bool] = {}
        self.key_to_allocate_func = {}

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
        # the CUDA-graph pool routing. Tickets are persistent and first allocated during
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

    def reserve(
        self, param: "GTPShardedParam", dtype, fwd: bool, reduce_scatter=False, recompute=False
    ) -> int:
        """Assign a persistent ticket.  No buffer is allocated until ``get()``."""
        key = param._get_cache_key(dtype, fwd, reduce_scatter, recompute=recompute)
        ticket = self._next_ticket
        self._next_ticket += 1

        self._slots[ticket] = _TicketSlot(
            key=key,
            param=param,
            dtype=dtype,
            reduce_scatter=reduce_scatter,
            fwd=fwd,
            chain_id=getattr(param, "chain_id", GTPChain.UNGRAPHED.value),
        )
        return ticket

    def get(self, ticket: int) -> torch.Tensor:
        """Return the buffer for *ticket*, lazily allocating if needed."""
        slot = self._slots[ticket]
        if slot.buf is None:
            self._exclusive.clear()
            pool = self._pool[slot.key]
            slot.buf = (
                pool.pop()
                if pool
                else self._allocate_buffer(
                    slot.param, slot.dtype, slot.reduce_scatter, fwd=slot.fwd
                )
            )
            self.key_to_allocate_func[slot.key] = (
                slot.param,
                slot.dtype,
                slot.reduce_scatter,
                slot.fwd,
            )

        return slot.buf

    def owns_exclusively(self, ticket: int) -> bool:
        """Return True when *ticket* holds a buffer that no other weight's ticket holds.

        Tickets of the same weight do not count: a weight's first consume reserves a forward
        ticket on demand and its chain set-up reserves another, which takes the same buffer.
        """
        if ticket not in self._exclusive:
            owner = self._slots[ticket]
            self._exclusive[ticket] = owner.buf is not None and all(
                slot.param is owner.param for slot in self._slots.values() if slot.buf is owner.buf
            )
        return self._exclusive[ticket]

    def release(self, ticket: int):
        """Release a reusable buffer to the pool while keeping its ticket valid.

        Captured reduce-scatter tickets keep exclusive ownership. ``slot.buf`` is never cleared,
        so every CUDA-graph ticket retains a stable address across replays. Other tickets keep
        ``slot.buf`` too, except eager reduce-scatter outputs (see below).
        """
        slot = self._slots[ticket]
        if slot.buf is None:
            return
        # Independently replayed graphs may overlap, so a captured RS output must not be recycled
        # into another fixed-address ticket.
        if _chain_is_graphed(slot.chain_id) and slot.reduce_scatter:
            return
        # Use identity check — tensor == tensor returns a multi-element bool tensor
        # which crashes in a boolean context ("Boolean value of Tensor is ambiguous").
        if not any(b is slot.buf for b in self._pool.get(slot.key, [])):
            self._pool[slot.key].append(slot.buf)
        if slot.reduce_scatter:
            # Returning an eager RS output to the pool relinquishes this ticket's ownership.
            # Clear its reference so the next get() must check out a buffer again. Otherwise,
            # another ticket can acquire this buffer and leave an RS result pending, while
            # this ticket reuses its stale reference and overwrites that result.
            slot.buf = None

    def clear(self):
        """Drop all buffers; tickets remain valid and lazily re-allocate on next get()."""
        for slot in self._slots.values():
            slot.buf = None
        self._pool.clear()
        self._exclusive.clear()
        self._total_bytes = 0


def get_global_GTP_cache() -> GTPWeightCache:
    """Get or lazily create the global cache instance."""
    global _GTP_CACHE
    if _GTP_CACHE is None:
        _GTP_CACHE = GTPWeightCache()
    return _GTP_CACHE


def wait_async_comms(
    chain_id: str = None,
    skip_rs: bool = False,
    finalize_after_drain: bool = False,
    params: Optional[List[GTPShardedParam]] = None,
    *,
    graphed_only: bool = False,
):
    """Drain in-flight GTP asynchronous communication.

    This drains AG and recompute-AG handles and, unless ``skip_rs`` is set, wgrad RS handles.
    AG and recompute-AG issue their underlying Work wait and completion event at the gather
    site; draining them here only retires host tracking. During CUDA graph capture, these
    operations belong to the producer graph. Partial graphs use ``external=True`` to emit
    event-record and event-wait nodes that preserve the dependency
    between separately captured graphs at replay. The host must launch the producer graph before
    the consumer graph so its record is the one observed by the wait. An AG handoff marker prevents
    the consumer from draining the same Work handle again; the consumer still waits on the event.
    When requested, an RS result is also accumulated into ``main_grad`` before graph completion.
    Full-iteration graphs use internal events because the producer and consumer are in one
    graph, exposing their dependencies to capture-time allocator reuse.

    Args:
        chain_id: If specified, only drain params on this chain.
        graphed_only: Drain all captured chains, including separate grouped-expert
            FC1 and FC2 chains.
        skip_rs:  Drain AG only; leave RS in flight.
        finalize_after_drain: After RS drain, also accumulate wgrad into
                 main_grad. Runs main_grad.add_ on rs_stream (right after
                 NCCL RS) so it starts during AG drain rather than after,
                 avoiding SM-saturation that blocks cross-graph overlap.
                 Falls back to caller-stream accumulation if no RS handle.
        params: If specified, drain only the listed parameters' async work instead of the
                process-global in-flight set.

    Per-param side effects:
        * _already_ag_drained = True          (if an AG handle was drained)
        * _recompute_already_drained = True   (if a recompute AG handle was drained)
        * _already_finalized = True           (if an RS result was finalized)
    """
    comm_params = list(_inflight_comm_params) if params is None else params
    for param in comm_params:
        param_chain_id = getattr(param, "chain_id", GTPChain.UNGRAPHED.value)
        if graphed_only and not _chain_is_graphed(param_chain_id):
            continue
        if chain_id is not None and param_chain_id != chain_id:
            continue
        had_ag = param._prefetch_handle is not None
        param._wait_param_gather()
        if had_ag:
            param._already_ag_drained = True
        # Recompute-forward chain: drain its separate in-flight rowwise AG and mark the handoff.
        # The consumer skips re-draining the Work handle but still waits on the external event.
        if param._recompute_prefetch_handle is not None:
            param._wait_recompute_param_gather()
            param._recompute_already_drained = True
        if not skip_rs:
            had_rs = param._wgrad_rs_handle is not None
            rs_was_in_scope = (
                had_rs
                if params is not None
                else any(w._rs_ticket is not None for w in param._weights)
            )
            param._wait_reduce_scatter(finalize_grad=finalize_after_drain)
            # Fallback inline-accumulation: only when finalize is requested, _wait_reduce_scatter
            # didn't already finalize, and an RS actually ran (rs_ticket set). Skips pure-AG
            # prefetches in _inflight_comm_params (no wgrad).
            need_fallback_accumulation = (
                finalize_after_drain
                and rs_was_in_scope
                and not getattr(param, "_already_finalized", False)
            )
            if need_fallback_accumulation:
                cache = get_global_GTP_cache()
                param.rs_event.wait()
                _fold_wgrad_rs_into_main_grad(
                    param, [cache.get(w._rs_ticket) for w in param._weights]
                )
                for w in param._weights:
                    w._set_rs_state(GTPWeightState.NONE)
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
        # A fresh alias: the consume may return a leaf kept across steps (see
        # _consume_weights), which must not become this Function's output.
        return weight.all_gather_and_prefetch(fwd=True).detach()

    @staticmethod
    def backward(ctx, grad_output):
        """Reduce-scatter the gradient back to this rank's vocab-dim shard."""
        (weight,) = ctx.saved_tensors
        return weight.wgrad_reduce_scatter(grad_output)


_EMBEDDING_WGRAD_KERNEL = {}
# ATen's embedding_dense_backward takes its sorting path above this many ids; the kernel
# reproduces that path's summation order only.
_ATEN_EMBEDDING_BACKWARD_UNSORTED_MAX_IDS = 3072


def _embedding_wgrad_kernel():
    """Return the CuTe DSL embedding wgrad kernel module when
    ``GTP_CONFIG.direct_embedding_wgrad`` is set and it can run (SM100+ GPU,
    ``nvidia-cutlass-dsl``), else None. Loaded once; the reason it is unavailable is logged
    once."""
    if not GTP_CONFIG.direct_embedding_wgrad:
        return None
    if "module" not in _EMBEDDING_WGRAD_KERNEL:
        module = None
        if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 10:
            _warn_once(
                "direct_embedding_wgrad_kernel",
                "gtp_remat_direct_embedding_wgrad: the CuTe DSL kernel needs an SM100+ GPU, so "
                "the embedding wgrad is built with ATen",
            )
        else:
            try:
                from megatron.core.tensor_parallel import gtp_embedding_wgrad_kernel as module
            except ImportError as e:
                _warn_once(
                    "direct_embedding_wgrad_kernel",
                    f"gtp_remat_direct_embedding_wgrad: the CuTe DSL kernel is unavailable ({e}), "
                    "so the embedding wgrad is built with ATen",
                )
        _EMBEDDING_WGRAD_KERNEL["module"] = module
    return _EMBEDDING_WGRAD_KERNEL["module"]


class GTPEmbeddingGatheredLookup(torch.autograd.Function):
    """``F.embedding`` in the all-gathered GTP table, whose backward writes the table grad
    straight into the weight's reduce-scatter send buffer (``--gtp-remat-direct-embedding-wgrad``).

    Forward is ``F.embedding(ids, GTPEmbeddingWeight.forward(weight))``. Backward, with the
    kernel (``gtp_embedding_wgrad_kernel``) on the zero-copy symmetric path, writes every row of
    ``get_wgrad_tensor()`` once (the buffer is recycled and holds stale rows): the fp32 sum of
    the row's token grads in the order of ATen's sorting ``embedding_dense_backward``, rounded
    once, and zeros for the rows no token hits. The buffer is the reduce-scatter's send buffer,
    so the reduce-scatter copies nothing. Otherwise backward is ``embedding_dense_backward``
    then ``GTPEmbeddingWeight.backward``, as without the flag; the reason is logged once.

    Each lookup (the decoder's and each MTP depth's) writes its own buffer and issues its own
    reduce-scatter.
    """

    @staticmethod
    def forward(ctx, ids, weight):
        """``F.embedding(ids, all-gathered table)``."""
        table = weight.all_gather_and_prefetch(fwd=True)
        ctx.num_rows = table.shape[0]
        ctx.save_for_backward(ids, weight)
        return torch.nn.functional.embedding(ids, table)

    @staticmethod
    def backward(ctx, grad_output):
        """Write the table grad into the send buffer (or take ATen's), then reduce-scatter."""
        ids, weight = ctx.saved_tensors
        hidden = grad_output.shape[-1]
        grad = grad_output.reshape(-1, hidden).contiguous()
        ids = ids.reshape(-1)
        kernels = _embedding_wgrad_kernel()
        reason = None
        if kernels is not None:
            if ids.numel() <= _ATEN_EMBEDDING_BACKWARD_UNSORTED_MAX_IDS:
                reason = (
                    f"a lookup of at most {_ATEN_EMBEDDING_BACKWARD_UNSORTED_MAX_IDS} tokens "
                    "(ATen sums those in another order)"
                )
            elif weight._wgrad_accum_buf is not None:
                reason = "a lookup whose wgrad is accumulated across backward passes"
            elif not weight.use_zero_copy_wgrad(grad.dtype):
                reason = "a lookup whose grad dtype is not main_grad's, or no symmetric buffer"
            elif kernels.config(hidden) is None:
                reason = f"a hidden size of {hidden}, which the kernel does not cover"
        if kernels is not None and reason is None:
            wgrad = weight.get_wgrad_tensor()
            assert wgrad.shape[0] == ctx.num_rows, (wgrad.shape, ctx.num_rows)
            if kernels.supported(grad, wgrad):
                perm, offs = kernels.segments(ids, ctx.num_rows)
                kernels.write_rows_(grad, perm, offs, wgrad)
                _ENGAGED.add("direct_embedding_wgrad")
                _warn_once(
                    "direct_embedding_wgrad_engaged",
                    "gtp_remat_direct_embedding_wgrad: engaged, the embedding wgrad is written "
                    "into its reduce-scatter buffer by the CuTe DSL kernel",
                )
            else:
                reason = "a grad or send buffer the kernel cannot take (layout or alignment)"
                wgrad.copy_(
                    torch.ops.aten.embedding_dense_backward(grad, ids, ctx.num_rows, -1, False)
                )
        else:
            wgrad = torch.ops.aten.embedding_dense_backward(grad, ids, ctx.num_rows, -1, False)
        if reason is not None:
            _warn_once(
                "direct_embedding_wgrad_fallback",
                f"gtp_remat_direct_embedding_wgrad: {reason} builds its wgrad with ATen",
            )
        return None, weight.wgrad_reduce_scatter(wgrad)


def reset_gtp_state():
    """Clear the process-global GTP prefetch-chain state (GTPShardedParam._chain_state /
    ._recompute_chain_state).

    These class-level dicts survive model teardown, so a GTP model rebuilt in-process would
    inherit stale last_weight pointers / flushed link tables. Call once before the per-chunk
    classify_gtp_chains loop; resetting inside it would discard earlier chunks' runtime state.
    No-op on a fresh process.
    """
    _PREFETCH_CHAIN_METADATA.clear()
    _PREFETCH_CHAIN_METADATA.update(_DEFAULT_PREFETCH_CHAIN_METADATA)
    GTPShardedParam._chain_state.clear()
    GTPShardedParam._recompute_chain_state.clear()
    GTPShardedParam._link_tables_flushed = False
    GTPShardedParam._recompute_link_tables_flushed = False
    _GTP_GROUPED_BUF_PARITY_COUNTER.clear()
    # A backward that never reached the fence leaves entries pointing at a torn-down model, and
    # a surviving _buf would make the next iteration's first backward ADD onto a stale sum.
    for param in _GTP_PENDING_WGRAD_ACCUM:
        param._wgrad_accum_buf = None
        param._wgrad_accum_window.reset()
    _GTP_PENDING_WGRAD_ACCUM.clear()
    _GTP_LATE_FOLDS.clear()
    _release_held_gathers()
    _drop_lookaheads()
    _LOOKAHEAD_AT.clear()
    _FWD_CONSUMES.update(seq=0, phase=False, last=None, idle_fences=0)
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
