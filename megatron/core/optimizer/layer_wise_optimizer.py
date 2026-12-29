# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import heapq
import logging
import math
import re
from itertools import chain
from typing import Callable, Dict, List, Optional, Tuple

import torch
from torch._utils import _flatten_dense_tensors, _unflatten_dense_tensors

from megatron.core.dist_checkpointing.dict_utils import nested_values
from megatron.core.dist_checkpointing.mapping import LocalNonpersistentObject, ShardedStateDict
from megatron.core.distributed.param_and_grad_buffer import group_params_for_buffers
from megatron.core.full_cuda_graph import FullIterationGradCopy
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.utils import get_model_config, get_pg_rank, get_pg_size, log_single_rank

from ..fp8_utils import (
    _stage_param_to_bf16,
    copy_back_gathered_bf16_into_fp8_param,
    is_layerwise_fp8_param,
    post_all_gather_processing,
)
from .clip_grads import count_zeros_fp32, get_grad_norm_fp32
from .optimizer import (
    ChainedOptimizer,
    Float16OptimizerWithFloat16Params,
    FP32Optimizer,
    MegatronOptimizer,
    _get_param_grad_norm_group,
    _validate_grad_norm_group,
)
from .optimizer_config import OptimizerConfig
from .param_layout import (
    FullParamLayout,
    PerBufferParamLayout,
    bucket_end_divisor,
    pad_param_start,
    pad_to_divisor,
)

logger = logging.getLogger(__name__)


def is_managed_by_layer_wise_optimizer(param: torch.nn.Parameter) -> bool:
    """Whether a parameter is managed by :class:`LayerWiseDistributedOptimizer`.

    Returns True for matrices and TE expert matrix groups that Muon orthogonalizes
    via Newton-Schulz, and False for parameters routed to Muon's scalar fallback:
    explicit ``use_muon=False`` exclusions, embeddings, and non-matrix parameters.

    This DDP-buffer ownership rule must match Muon's parameter-group routing.
    """
    if not getattr(param, 'use_muon', True):
        return False
    if (
        param.dim() != 2
        and getattr(param, "muon_matrix_shape", None) is None
        and not getattr(param, "muon_grouped_experts", False)
    ):
        return False
    if getattr(param, 'is_embedding_or_output_parameter', False):
        return False
    return True


def _bucket_is_managed_by_layer_wise_optimizer(bucket, default_for_untagged: bool = True) -> bool:
    """Whether a DDP bucket belongs to a LayerWise-managed buffer.

    Buckets are built from params that share a :class:`BufferKey`, so checking
    the first param's tag is sufficient. ``default_for_untagged`` controls the
    legacy (no-tagging) case: callers asking "is this mine?" from the LayerWise
    side pass ``True`` (legacy LayerWise owns everything); callers asking from
    the DistOpt side pass ``False`` (legacy DistOpt also owns everything, so
    untagged buckets are *not* LayerWise-managed).
    """
    if not bucket.params_list:
        return False
    param = bucket.params_list[0]
    if not hasattr(param, 'is_managed_by_layer_wise_optimizer'):
        return default_for_untagged
    return param.is_managed_by_layer_wise_optimizer


def _param_sort_key(numel: int, identity: tuple) -> tuple:
    """Rank-independent total-order key for ping-pong ownership: ``(numel, *canonical-identity)``.

    ``numel`` alone is not a total order (stable sort tie-breaks by rank-local insertion order),
    so equal-numel params would get different owners across ranks; the canonical identity
    ``(chunk_idx, buffer_idx, global_start_index)`` makes it total and identical on every rank.
    """
    return (numel,) + tuple(identity)


def tag_params_for_buffer_routing(model_chunks) -> None:
    """Tag every requires-grad param with ``is_managed_by_layer_wise_optimizer``.

    Run this once on the un-DDP-wrapped model chunks before
    :class:`DistributedDataParallel` constructs its grad/param buffers — the
    grouping function ``group_params_for_buffers`` reads this attribute to
    decide which buffer each param lands in (LayerWise shard-aligned buffer vs
    DistOpt-style byte-level buffer).
    """
    for model_chunk in model_chunks:
        for param in model_chunk.parameters():
            if not param.requires_grad:
                continue
            param.is_managed_by_layer_wise_optimizer = is_managed_by_layer_wise_optimizer(param)


def _all_gather_param_group_metadata(param_group, pg_collection, dense_group=None):
    """Gather optimizer-group metadata within the group that owns the parameters."""
    process_group = (
        pg_collection.expt_dp
        if param_group.get('is_expert_parallel', False)
        else dense_group if dense_group is not None else pg_collection.dp_cp
    )
    assert process_group is not None, "LayerWise optimizer checkpoint group is not initialized"
    all_rank_groups = [None for _ in range(get_pg_size(process_group))]
    torch.distributed.all_gather_object(all_rank_groups, param_group, group=process_group)
    return all_rank_groups


def _build_gtp_replica_fold(pg_collection, model_chunks) -> Dict[str, Tuple[int, int]]:
    """Map each (E)GTP_remat-REPLICATED param to ``(gtp_rank, gtp_remat_size)`` for folding.

    PROBLEM: LayerWise keeps (E)GTP_remat-replicated params (identical per gtp_remat peer) WHOLE, so
    their optimizer-state ShardedTensors share one key+offset across those peers. The DP-coord reset
    in ``sharded_state_dict`` would then mark all peers the all-zero "main replica" -> DCP sees N
    writers for one shard and rejects the save.

    FIX: fold the (e)gtp_remat rank into ``replica_id[1]`` so one peer writes. (E)GTP_remat-SHARDED
    params (``is_gtp_param``) are offset-sharded and excluded -- each shard already has a
    distinct offset, hence a unique writer.

    Returns: ``{param_name: (gtp_rank, gtp_remat_size)}``, empty when GTP_remat is unavailable or
    no group spans >1 rank. Names are bare (all ``module.`` wrappers stripped, layer index
    collapsed) to match the optimizer-state checkpoint key suffix.
    """
    gtp_fold: Dict[str, Tuple[int, int]] = {}
    try:
        from megatron.core.tensor_parallel.gtp_api import HAVE_GTP, is_gtp_param
    except ImportError:
        return gtp_fold
    if not HAVE_GTP:
        return gtp_fold

    assert pg_collection is not None, (
        "_build_gtp_replica_fold requires a pg_collection carrying gtp_remat/expt_gtp_remat; "
        "the optimizer factory must materialize it before constructing the optimizer."
    )
    gtp_remat_group = getattr(pg_collection, 'gtp_remat', None)
    egtp_remat_group = getattr(pg_collection, 'expt_gtp_remat', None)

    for model_chunk in model_chunks:
        for name, p in model_chunk.named_parameters():
            # A dense replica with one owner across the full domain already has a single
            # optimizer writer. Folding its GTP rank would suppress nonzero-rank owners.
            if is_gtp_param(p) or getattr(p, "gtp_replicated_optimizer_sharded", False):
                continue
            grp = egtp_remat_group if getattr(p, 'is_expert_parallel', False) else gtp_remat_group
            if grp is None or grp.size() <= 1:
                continue
            # Normalize the param name so it matches the optimizer-state checkpoint key suffix,
            # which is wrapper-free and layer-collapsed. Three transforms, in order:
            #   1. drop every leading 'module.' (DDP + Float16Module can double-wrap the model),
            #   2. collapse the layer index (the checkpoint key drops it -- a sharded axis), and
            #   3. collapse SequentialMLP 'local_experts.<N>' to the grouped key 'experts' (the
            #      checkpoint groups them, matching TEGroupedMLP), else expert replicas collide.
            # e.g.  'module.module.decoder.layers.3.mlp.router.weight'
            #         -> 'decoder.layers.mlp.router.weight'
            nm = name
            while nm.startswith('module.'):
                nm = nm[len('module.') :]
            nm = re.sub(r'\.layers\.\d+\.', '.layers.', nm)
            nm = re.sub(r'\.local_experts\.\d+\.', '.experts.', nm)
            gtp_fold[nm] = (grp.rank(), grp.size())
    return gtp_fold


def _fold_replica_id(replica_id, key, gtp_fold: Dict[str, Tuple[int, int]]):
    """Compute a ShardedTensor's writer-disambiguating replica_id for fixed-DP checkpointing.

    Base reset: keep (PP, TP), zero DP -- every DP rank holds the same shard, so one writer
    remains. Correct for normal params.

    For an (e)gtp-replicated param (in ``gtp_fold``), reset leaves ``gtp_remat_size`` writers, so
    fold the peer gtp_remat rank into TP slot to re-spread: ``new_tp = old_tp * gtp_remat_size +
    gtp_rank`` (rank 0 stays the writer, the others move off the all-zero main replica) -> one
    writer per shard. Suffix-match (bare fold name vs fully-qualified key) and collapse the key's
    layer index too, so it matches per-layer and already-collapsed keys.
    """
    rid = (*replica_id[:2], 0)
    if not gtp_fold:
        return rid
    key = re.sub(r'\.layers\.\d+\.', '.layers.', key or '')
    for nm, (gtp_rank, gtp_remat_size) in gtp_fold.items():
        if key.endswith(nm):
            return (rid[0], rid[1] * gtp_remat_size + gtp_rank, rid[2])
    return rid


class GraphedGradCopyFloat16Optimizer(Float16OptimizerWithFloat16Params):
    """Float16 optimizer whose gradient conversion replays in the training graph's pool.

    Layer-wise DDP owns persistent main_grad buffers, so their FP32 conversion can
    reuse forward/backward scratch once the full-iteration training graph has finished.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._cudagraphed_grad_copy = FullIterationGradCopy()

    def _copy_model_grads_to_main_grads(self):
        self._cudagraphed_grad_copy.copy(
            super()._copy_model_grads_to_main_grads,
            chain(
                zip(self.float16_groups, self.fp32_from_float16_groups),
                ((group, group) for group in self.fp32_from_fp32_groups),
            ),
        )


class LayerWiseDistributedOptimizer(ChainedOptimizer):
    """Layer-wise distributed optimizer for Megatron-core models.

    Experimental distributed optimizer wrapper that distributes weight to DP ranks by layer.
    Implemented as ChainedOptimizer to support multiple optimizers (e.g. muon + adamW)
    When using, keep all megatron distributed-optimizer related options OFF.

    How LayerWiseDistributedOptimizer work:
    1. weights are splited into lists and each rank only keep its shard in its optimizer
    2. Megatron DDP handle allreduce grad, note that each rank have full model and grad
    3. optimizer is already modified so only param belong to this DP rank is updated
    4. grad_norm and zero counting will reduce metrics globally in step function
    5. Do regular update with chained optimizers, modified optimizer only update shard
    6. allgather updated params to every rank
    """

    @staticmethod
    def _shard_divisor(data_parallel_world_size: int, ddp_config) -> int:
        """Per-shard alignment divisor.

        Guarantees that ``dp_size * shard_size`` satisfies bucket-end alignment
        and that every shard start is 64-element aligned (required by
        :func:`pad_param_start`).
        """
        dp_size = data_parallel_world_size
        bucket_divisor = bucket_end_divisor(dp_size, ddp_config.pad_buckets_for_high_nccl_busbw)
        return math.lcm(64, bucket_divisor // dp_size)

    @staticmethod
    def _compute_per_buffer_param_layout(
        params: List[torch.nn.Parameter],
        bucket_size: Optional[int],
        data_parallel_world_size: int,
        ddp_config,
        param_indices: Optional[List[int]] = None,
    ) -> 'PerBufferParamLayout':
        """Compute parameter layout with shard-aligned buckets via LPT bin-packing.

        Assigns parameters to ``dp_size`` shards within each bucket so that no
        parameter is split across a shard boundary, while keeping each bucket
        confined to a contiguous range in backprop order.

        **Algorithm** (operates in reverse model / backprop order):

        1. Walk parameters in backprop order, accumulating them into a chunk.
           A shared (tied) embedding triggers an immediate finalisation
           followed by an isolated bucket for that embedding alone.
        2. When the chunk's total numel reaches ``bucket_size`` (or all
           params have been consumed), bin-pack the chunk into ``dp_size``
           shards: sort by estimated Newton-Schulz compute cost descending and
           assign each param to the shard with the smallest accumulated compute
           load, subject to a per-bucket numel cap that bounds shard-imbalance
           padding. Compute loads persist across buckets so expensive
           (GTP-sharded) matrices spread over the whole buffer instead of
           clustering inside each bucket.
        3. Pad each shard to ``max(shard_cursors)`` aligned to
           :meth:`_shard_divisor`, then emit the bucket.

        Each bucket therefore spans a contiguous backprop range so that
        ``overlap_grad_reduce`` can dispatch the bucket's reduce-scatter as
        soon as the bucket's backward segment finishes — preserving the
        original DDP overlap semantics.  Greedy bin-packing keeps shards close
        to balanced; for uniform transformer blocks where ``params_per_layer
        * num_layers`` is a multiple of ``dp_size`` the packing is perfect.

        Args:
            params: Parameters in model-definition (forward) order.
            bucket_size: Approximate elements per bucket (``None`` → single bucket).
            data_parallel_world_size: Size of the data-parallel group.
            ddp_config: :class:`DistributedDataParallelConfig`.
            param_indices: Optional per-param dtype indices (passed through).

        Returns:
            :class:`PerBufferParamLayout` with shard-aligned buckets.
        """
        dp_size = data_parallel_world_size
        shard_divisor = LayerWiseDistributedOptimizer._shard_divisor(dp_size, ddp_config)

        total_param_numel = sum(p.data.nelement() for p in params)

        param_index_map: Dict[torch.nn.Parameter, Tuple[int, int, int]] = {}
        bucket_indices: List[Tuple[int, int]] = []
        per_bucket_numel_unpadded: List[int] = []
        buffer_cursor = 0
        bucket_id = 0
        shard_imbalance_padding_numel = 0

        # Persistent compute loads across buckets so LPT spreads expensive
        # (GTP-sharded) params evenly instead of clustering them per bucket.
        shard_compute_loads = [0] * dp_size

        def _ns_compute_cost(param):
            """Estimate Newton-Schulz compute cost for a parameter.

            Newton-Schulz only runs on matrices, so anything that is not 2D falls
            back to its element count. For a 2D param the cost is
            ~ max(M,N) * min(M,N)^2, the dominant term in the orthogonalization;
            GTP-sharded params reconstruct the full post-AllGather shape first
            (GTP always shards along dim 0).
            """
            matrix_shape = getattr(param, "muon_matrix_shape", None)
            if param.dim() != 2 and matrix_shape is None:
                return param.data.nelement()
            m, n = matrix_shape if matrix_shape is not None else param.data.shape
            if getattr(param, 'is_gtp_weight_remat', False):
                m = m * getattr(param, 'gtp_remat_size', 1)
            small = min(m, n)
            return m * n * small

        def _emit_bucket(
            chunk_params: List[torch.nn.Parameter], shared_embedding: bool = False
        ) -> None:
            """Bin-pack *chunk_params* into ``dp_size`` shards and emit a bucket.

            With ``shared_embedding=True``, the chunk must contain a single
            parameter; it goes into shard 0 with same-size padding in
            shards 1..dp_size-1 so the embedding fits entirely within one
            shard (needed for the cross-stage tied-embedding all-reduce).
            """
            nonlocal buffer_cursor, bucket_id, shard_imbalance_padding_numel
            if not chunk_params:
                return

            shard_assignments: List[List[Tuple[Optional[torch.nn.Parameter], int]]] = [
                [] for _ in range(dp_size)
            ]
            shard_cursors = [0] * dp_size

            if shared_embedding:
                assert len(chunk_params) == 1
                param = chunk_params[0]
                numel = param.data.nelement()
                shard_assignments[0].append((param, numel))
                shard_cursors[0] = numel
                for shard_id in range(1, dp_size):
                    shard_assignments[shard_id].append((None, numel))
                    shard_cursors[shard_id] = numel
            else:
                # Compute-balanced LPT: sort by Newton-Schulz compute cost
                # (accounts for full post-AllGather shape under GTP), assign to
                # the shard with least accumulated compute load. Compute loads
                # persist across buckets; numel cursors reset per bucket.
                # A per-bucket numel cap prevents excessive padding.
                # The within-shard order is sorted-by-compute-cost, not backprop;
                # that is fine because all params in the chunk share the same
                # bucket_id, so DDP's backprop-order iteration still sees
                # monotonic bucket_ids across the chunk boundary.
                _NUMEL_EPSILON = 0.3
                total_chunk_numel = sum(p.data.nelement() for p in chunk_params)
                max_shard_numel = total_chunk_numel / dp_size * (1 + _NUMEL_EPSILON)
                for param in sorted(chunk_params, key=lambda p: -_ns_compute_cost(p)):
                    numel = param.data.nelement()
                    candidates = [
                        s
                        for s in range(dp_size)
                        if pad_param_start(shard_cursors[s]) + numel <= max_shard_numel
                    ]
                    if candidates:
                        min_shard = min(candidates, key=lambda s: shard_compute_loads[s])
                    else:
                        min_shard = min(range(dp_size), key=lambda s: shard_cursors[s])
                    placement = pad_param_start(shard_cursors[min_shard])
                    shard_assignments[min_shard].append((param, numel))
                    shard_cursors[min_shard] = placement + numel
                    shard_compute_loads[min_shard] += _ns_compute_cost(param)

            padded_shard_size = pad_to_divisor(max(shard_cursors), shard_divisor)
            # The shard is the fullest bin, so one outsized param forces every shard to
            # its size however well the rest pack. Log the largest to tell those apart.
            sizes = sorted((p.data.nelement() for p in chunk_params if p is not None), reverse=True)
            log_single_rank(
                logger,
                logging.INFO,
                f"Layerwise bucket {bucket_id}: shard={padded_shard_size} x dp={dp_size}, "
                f"real={sum(sizes)}, largest={sizes[:3]}",
            )
            bucket_start_index = buffer_cursor
            for shard_id in range(dp_size):
                shard_start_index = bucket_start_index + shard_id * padded_shard_size
                cursor = shard_start_index
                for p, numel in shard_assignments[shard_id]:
                    cursor = pad_param_start(cursor)
                    if p is not None:
                        param_index_map[p] = (cursor, cursor + numel, bucket_id)
                    cursor += numel
                shard_imbalance_padding_numel += padded_shard_size - shard_cursors[shard_id]
            bucket_end_index = bucket_start_index + dp_size * padded_shard_size
            bucket_indices.append((bucket_start_index, bucket_end_index))
            per_bucket_numel_unpadded.append(sum(p.data.nelement() for p in chunk_params))
            buffer_cursor = bucket_end_index
            bucket_id += 1

        # Each chunk spans a contiguous backprop range. Bucket ids therefore
        # increase monotonically when ``_ParamAndGradBuffer.__init__`` iterates
        # params in backprop order, satisfying its ``bucket_id == cur + 1``
        # invariant.
        #
        # Padding floor: the on-buffer bucket size is ``dp_size *
        # max_shard_cursor``, which is at least ``dp_size * chunk_max_param``
        # because some shard must hold that param whole. ``bucket_size`` is a
        # soft *minimum*: once it is reached we keep absorbing params as long
        # as each one fits into the existing shard padding (i.e., without
        # growing ``dp_size * max_shard_cursor``), and only close the bucket
        # when the next param would otherwise enlarge it. This fills shard
        # padding with real params instead of emitting padded-out buckets.
        # When the params pack evenly across ``dp_size`` shards the overhead
        # is zero. ``int(dp_size * chunk_max_param * PADDING_FLOOR)`` keeps the
        # soft minimum sensible when a single param dominates a shard.
        PADDING_FLOOR = 0.9
        chunk_params: List[torch.nn.Parameter] = []
        chunk_numel = 0
        chunk_max_param = 0
        # Approximate _emit_bucket's placement so we can decide, per param,
        # whether it still fits in the current bucket. This estimates rather
        # than mirrors, for two reasons: _emit_bucket sorts the chunk before
        # packing it, while this places params in backprop order, and
        # _emit_bucket assigns by Newton-Schulz compute cost, while this tracks
        # numel. Equal-sized params make both differences vanish, because
        # sorting is then a no-op and cost is proportional to numel. Mixed
        # sizes send params to different shards under the two orders, so the
        # real maximum shard load can exceed the estimated one. _absorbs then
        # admits a param that does grow the bucket, leaving a buffer larger
        # than closing the bucket early would have produced. The layout stays
        # valid either way; see test_mixed_sizes_can_absorb_into_larger_bucket.
        shard_loads = [0] * dp_size

        def _absorbs(numel: int) -> bool:
            """True if ``numel`` fits in the least-loaded shard without growing
            the bucket's padded size (``dp_size * padded_shard_size``), i.e.,
            it fills existing shard padding instead of adding a new row."""
            target = pad_to_divisor(max(shard_loads), shard_divisor)
            return pad_param_start(min(shard_loads)) + numel <= target

        def _place(numel: int) -> None:
            shard_id = min(range(dp_size), key=lambda s: shard_loads[s])
            shard_loads[shard_id] = pad_param_start(shard_loads[shard_id]) + numel

        for param in reversed(params):
            param_numel = param.data.nelement()
            if getattr(param, 'shared_embedding', False):
                # Finalize any in-progress chunk so the shared-embedding
                # bucket comes after it in backprop order.
                _emit_bucket(chunk_params)
                chunk_params = []
                chunk_numel = 0
                chunk_max_param = 0
                shard_loads[:] = [0] * dp_size
                _emit_bucket([param], shared_embedding=True)
                continue
            # Close the bucket once it has met its soft-minimum size *and* this
            # param can no longer be absorbed into the existing shard padding
            # (adding it would grow the bucket).
            if bucket_size is not None and chunk_params:
                threshold = max(bucket_size, int(dp_size * chunk_max_param * PADDING_FLOOR))
                if chunk_numel >= threshold and not _absorbs(param_numel):
                    _emit_bucket(chunk_params)
                    chunk_params = []
                    chunk_numel = 0
                    chunk_max_param = 0
                    shard_loads[:] = [0] * dp_size
            _place(param_numel)
            chunk_params.append(param)
            chunk_numel += param_numel
            chunk_max_param = max(chunk_max_param, param_numel)
        _emit_bucket(chunk_params)

        total_buffer_numel = bucket_indices[-1][1] if bucket_indices else 0
        total_padding = total_buffer_numel - total_param_numel
        log_single_rank(
            logger,
            logging.INFO,
            f"Layerwise param layout: {len(params)} params, "
            f"{len(bucket_indices)} buckets, "
            f"dp_size={dp_size}, "
            f"total_param_numel={total_param_numel}, "
            f"total_buffer_numel={total_buffer_numel}, "
            f"total_padding={total_padding} "
            f"(shard_imbalance={shard_imbalance_padding_numel}), "
            f"overhead={total_padding / max(total_param_numel, 1) * 100:.1f}%",
        )

        return PerBufferParamLayout(
            param_index_map=param_index_map,
            bucket_indices=bucket_indices,
            per_bucket_numel_unpadded=per_bucket_numel_unpadded,
            param_indices=param_indices if param_indices is not None else [],
            num_optimizer_shards=dp_size,
        )

    @staticmethod
    def _assign_ns_homes(params: list, specs: list, gtp_remat_size: int, tp_size: int) -> dict:
        """Assign each sharded param an NS home ``(g_home, t_home)`` in the domain.

        Longest Processing Time (LPT) bin-packing over ``gtp_remat_size * tp_size`` bins:
        params sorted by ``ParamShardSpec.ns_cost`` descending, each placed in the bin
        with the least accumulated cost. REPLICATED params are omitted: they are whole on
        every rank of the domain, so every rank orthogonalizes its own copy instead of
        electing a home, and giving them a bin would charge one rank for work all of
        them do.

        Args:
            params: The domain's parameters.
            specs: ``ParamShardSpec`` per param (same order).
            gtp_remat_size: Size of the gtp_remat axis.
            tp_size: Size of the tp axis.

        Returns:
            Dict mapping ``id(param)`` -> ``(g_home, t_home)``.
        """
        from megatron.core.optimizer.layer_sharded_muon import ParamSharding

        num_bins = gtp_remat_size * tp_size
        candidates = [
            (spec.ns_cost, p)
            for p, spec in zip(params, specs)
            if spec.sharding is not ParamSharding.REPLICATED
        ]
        candidates.sort(key=lambda c: -c[0])  # stable: equal costs keep param order
        bin_cost = [0] * num_bins
        assignment = {}
        for cost, p in candidates:
            min_bin = min(range(num_bins), key=lambda b: bin_cost[b])
            # Bin b -> (g_home, t_home) = (b // tp_size, b % tp_size).
            assignment[id(p)] = (min_bin // tp_size, min_bin % tp_size)
            bin_cost[min_bin] += cost
        return assignment

    @staticmethod
    def compute_full_param_layout(
        params: List[torch.nn.Parameter],
        bucket_size: Optional[int],
        data_parallel_world_size: int,
        ddp_config,
        expert_data_parallel_world_size: Optional[int] = None,
    ) -> 'FullParamLayout':
        """Compute parameter layouts for all buffer groups.

        Groups parameters by :class:`BufferKey` via :func:`group_params_for_buffers`
        and produces a layerwise shard-aligned size-matching layout per buffer.
        Every parameter stays within a single shard so the local optimizer step
        (e.g. Newton-Schulz iteration for Muon) can run on whole tensors.

        Args:
            params: All parameters to lay out.
            bucket_size: Approximate elements per bucket (``None`` → single bucket).
            data_parallel_world_size: DP group size for dense parameters.
            ddp_config: :class:`DistributedDataParallelConfig`.
            expert_data_parallel_world_size: Expert DP group size (defaults to
                ``data_parallel_world_size``).

        Returns:
            :class:`FullParamLayout` with a :class:`PerBufferParamLayout` per buffer group.
        """
        # Avoid a circular import: DistributedOptimizer imports LayerWise indirectly.
        from ..distributed.param_and_grad_buffer import _compute_default_per_buffer_param_layout
        from .distrib_optimizer import DistributedOptimizer

        # Decoupled layout (use_layer_wise_param_layout=False): LayerWise (Muon) buffers use a
        # compact no-padding DDP layout (and locally disable DistributedOptimizer semantics in
        # DDP), so they must NOT receive the shard-aligned ``dp_size * max(shard_load)`` padded
        # layout here. Non-LayerWise buffers keep DistOpt's byte-level layout regardless.
        decouple_ddp_layout = not ddp_config.use_layer_wise_param_layout

        # fp8 Muon grads key to uint8 (own buffer); partition_buckets later merges the non-fp8
        # bucket groups into the fp8 group to aggregate communication.
        buffer_groups = group_params_for_buffers(
            params,
            ddp_config.grad_reduce_in_fp32,
            merge_layerwise_fp8_grads=not getattr(ddp_config, 'use_layer_wise_param_layout', True),
            gtp_shard_replicated_optimizer=getattr(
                ddp_config, 'gtp_shard_replicated_optimizer', False
            ),
        )
        layouts = {}
        for buffer_key, (group_params, param_indices) in buffer_groups.items():
            # DDP must receive the original dense offsets and DistOpt padding.
            # Merely changing the communication hooks would still fragment the
            # synchronous parameter gathers into small per-gradient buckets.
            group_bucket_size = bucket_size
            if (
                getattr(ddp_config, "expert_only_grad_reduce_overlap", False)
                and not buffer_key.is_expert_parallel
            ):
                group_bucket_size = None
            if buffer_key.is_expert_parallel:
                dp_world_size = (
                    expert_data_parallel_world_size
                    if expert_data_parallel_world_size is not None
                    else data_parallel_world_size
                )
            else:
                dp_world_size = data_parallel_world_size

            # Dispatch per buffer: LayerWise (Muon) params get the shard-aligned
            # layout; non-LayerWise params (e.g. Adam-managed embeddings, biases)
            # get DistOpt's byte-level layout.
            if buffer_key.is_managed_by_layer_wise_optimizer and decouple_ddp_layout:
                # Decouple path (incl. FP8 param-gather): compact no-padding layout (DDP treats this
                # buffer as non-DistOpt). Attach param_indices so DDP's consistency check passes.
                per_buffer_layout = _compute_default_per_buffer_param_layout(
                    group_params, group_bucket_size
                )
                per_buffer_layout.param_indices = param_indices
                layouts[buffer_key] = per_buffer_layout
                continue
            if buffer_key.is_managed_by_layer_wise_optimizer:
                compute_per_buffer_layout = (
                    LayerWiseDistributedOptimizer._compute_per_buffer_param_layout
                )
            else:
                compute_per_buffer_layout = DistributedOptimizer._compute_per_buffer_param_layout
            layouts[buffer_key] = compute_per_buffer_layout(
                group_params, group_bucket_size, dp_world_size, ddp_config, param_indices
            )
        return FullParamLayout(layouts=layouts)

    def __init__(
        self,
        optimizers: List[MegatronOptimizer],
        config: OptimizerConfig,
        pg_collection: Optional[ProcessGroupCollection] = None,
        init_state_fn_list: Optional[List[Callable]] = None,
        model_chunks: Optional[List] = None,
    ) -> None:
        """
        Initialize LayerWiseDistributedOptimizer.

        Args:
            optimizers: List of MegatronOptimizers.
            config: OptimizerConfig.
            pg_collection: ProcessGroupCollection.
            init_state_fn_list: List of init state functions.
            model_chunks: DDP-wrapped model chunks.
        """

        self.pg_collection = pg_collection
        self.decouple_ddp_layout = not config.use_layer_wise_param_layout
        self.grad_stats_parallel_group = getattr(pg_collection, 'intra_dist_opt', None)

        # DDP owns the parameter-gather schedule. Heterogeneous modules can carry different
        # overlap policies, so use the wrapped chunks' DDP config just like DistributedOptimizer.
        self.ddp_config = None
        if model_chunks:
            self.ddp_config = model_chunks[0].ddp_config
            if any(model_chunk.ddp_config != self.ddp_config for model_chunk in model_chunks[1:]):
                raise ValueError("LayerWise optimizer model chunks must share one DDP config")

        # The data-parallel groups this optimizer shards parameters over. Cached here so the
        # sharding, all-gather and broadcast paths read one attribute instead of reaching back
        # into pg_collection at every use.
        self.dp_cp = getattr(pg_collection, 'dp_cp', None) if pg_collection is not None else None
        self.expt_dp = (
            getattr(pg_collection, 'expt_dp', None) if pg_collection is not None else None
        )

        # LayerWise assigns whole params to ranks of the full dp_cp group and all-gathers over
        # that same group, so it has no notion of optimizer instances. With more than one
        # instance, DDP reduce-scatters gradients over the smaller intra-instance group, so a
        # rank would be asked to update params whose gradients it does not hold. Reject the
        # combination instead of silently training on partial gradients.
        intra_dp_cp = (
            getattr(pg_collection, 'intra_dp_cp', None) if pg_collection is not None else None
        )
        assert intra_dp_cp is None or get_pg_size(intra_dp_cp) == get_pg_size(self.dp_cp), (
            "LayerWiseDistributedOptimizer does not support "
            "num_distributed_optimizer_instances > 1."
        )

        self.replicated_dp = None
        self.replicated_params_list = None
        if getattr(config, "gtp_shard_replicated_optimizer", False):
            if not self.decouple_ddp_layout or config.muon_tp_mode == "layer_sharded":
                raise ValueError("GTP replica ownership requires compact non-layer-sharded Muon")
            if self.ddp_config is not None and not self.ddp_config.gtp_shard_replicated_optimizer:
                raise ValueError("DDP and Muon must agree on GTP replica ownership")
            self.replicated_dp = getattr(pg_collection, "dp_cp_gtp_remat", None)
            gtp = getattr(pg_collection, "gtp_remat", None)
            if (
                gtp is None
                or gtp.size() <= 1
                or self.replicated_dp is None
                or self.replicated_dp.size() != self.dp_cp.size() * gtp.size()
            ):
                raise ValueError("Expected the full dense replica group (dp_cp x gtp_remat)")

        full_param_layouts = None
        if model_chunks is not None and not self.decouple_ddp_layout:
            full_param_layouts = [
                chunk.full_param_layout
                for chunk in model_chunks
                if hasattr(chunk, 'full_param_layout') and chunk.full_param_layout is not None
            ] or None
        # Mark all main weights as DP-sharded so parameter norms count only owners.
        if config.bf16:
            for optimizer in optimizers:
                for group in optimizer.param_groups:
                    for param in group['params']:
                        if param.requires_grad and param.type() in [
                            'torch.cuda.HalfTensor',
                            'torch.cuda.BFloat16Tensor',
                        ]:
                            param.main_param_sharded = True

        # Decouple path keeps whole-matrix ping-pong ownership (Newton-Schulz runs on whole
        # matrices on one rank; param sync via ``allgather_params``). ``model_chunks`` lets the
        # ping-pong fallback break equal-numel ties by a rank-independent identity (see below).
        self.shard_params(optimizers, full_param_layouts, model_chunks)

        # Engage FP8 param sync automatically when the decouple-managed params are actually
        # quantized (fp8_param_gather on + TE Float8/MXFP8 weights). Off -> plain bf16 path.
        # Also tag the gathered fp8 params: the fp8 all-gather (``_allgather_helper_fp8``)
        # requantizes bf16 -> each rank's fp8 ``param.data``, so the child optimizer's pre-gather
        # fp8 copy-back into ``param.data`` is redundant for them and is skipped. Params in these
        # per-rank lists are all-gathered (dp_cp / expt_dp size > 1 here); non-gathered fp8 params
        # (e.g. expt_dp == 1 experts, which are absent from these lists) still need the copy-back.
        self.use_fp8_param_sync = False
        if self.decouple_ddp_layout:
            for params_list in (
                self.dp_cp_params_list,
                self.expt_dp_params_list,
                self.replicated_params_list,
            ):
                if not params_list:
                    continue
                for per_rank in params_list:
                    for p in per_rank:
                        if is_layerwise_fp8_param(p):
                            self.use_fp8_param_sync = True
                            p._layer_wise_fp8_gathered = True

        # When a full_param_layout is available (and we are not decoupling),
        # ddp_config.use_distributed_optimizer is True and model params are views into the
        # DDP param buffer.  After the optimizer step copies updated fp32 main params → bf16
        # model params, the buffer is already up-to-date in-place.  We can use DDP's
        # buffer-based all-gather (start_param_sync) instead of the flatten/unflatten
        # allgather_params path.  In the decouple path (incl. FP8 param-gather), Muon buffers are
        # non-DistOpt and own whole params via ping-pong, so we use the legacy allgather_params.
        self.use_buffer_param_sync = full_param_layouts is not None

        # Fall back to OptimizerConfig only for direct construction without model chunks.
        self.overlap_param_gather = (
            self.ddp_config.overlap_param_gather
            if self.ddp_config is not None
            else config.overlap_param_gather
        )
        # Selects who executes LayerWise parameter synchronization. True means DDP bucket groups
        # launch it: a full layout uses the fixed-size parameter buffer, while the variable-size
        # path without a full layout uses grad_data. False means the optimizer calls
        # allgather_params() synchronously after its step, using temporary flatten/receive buffers.
        reuse_grad_buf_for_param_sync = (
            self.ddp_config.reuse_grad_buf_for_mxfp8_param_ag
            if self.ddp_config is not None
            else config.reuse_grad_buf_for_mxfp8_param_ag
        )
        # The model-level DistOpt flag can belong only to sibling AdamW buffers:
        # compact LayerWise buffers override it to False. Select our own gather path
        # from the LayerWise layout, while retaining DDP-owned overlap/reuse policies.
        self.layerwise_param_sync_via_bucket_group = (
            self.use_buffer_param_sync or self.overlap_param_gather or reuse_grad_buf_for_param_sync
        )

        needs_variable_size_bucket_metadata = (
            not self.use_buffer_param_sync and self.layerwise_param_sync_via_bucket_group
        )
        if needs_variable_size_bucket_metadata:
            # With use_layer_wise_param_layout=False, set up per-bucket param lists for
            # variable-size all-gather.
            # Overlap uses this from forward pre-hooks; synchronous MXFP8 reuse uses the same
            # path during optimizer step so both modes stage FP32 masters into BF16 grad_data.
            assert (
                model_chunks is not None
            ), "model_chunks must be provided for bucket-based LayerWise parameter sync"
            self.set_bucket_layerwise_params_list(model_chunks)

        if init_state_fn_list:
            assert len(init_state_fn_list) == len(
                optimizers
            ), "init_state_fn_list must be the same length as optimizers if provided"

        # Wrap base torch optimizers with Float16 for bf16 training.
        # Callers pass base optimizers; wrapping happens here *after*
        # shard_params so master weights are only created for the local shard.
        if config.bf16:
            for i in range(len(optimizers)):
                opt = optimizers[i]
                if isinstance(opt, (Float16OptimizerWithFloat16Params, FP32Optimizer)):
                    raise TypeError(
                        'LayerWiseDistributedOptimizer expects base torch optimizers, '
                        f'got {type(opt).__name__}. Do not pre-wrap with Megatron optimizers.'
                    )
                wrapper = Float16OptimizerWithFloat16Params
                if (
                    model_chunks
                    and getattr(get_model_config(model_chunks[0]), "cuda_graph_impl", "none")
                    == "full_iteration"
                    and not config.optimizer_cuda_graph
                    and not config.optimizer_cpu_offload
                ):
                    wrapper = GraphedGradCopyFloat16Optimizer
                optimizers[i] = wrapper(
                    opt, config, None, init_state_fn_list[i] if init_state_fn_list else None
                )
                # Non-DistOpt LayerWise child has no byte-shard param buffer, so tag it to route
                # step_with_ready_grads to copy fp32 master straight into model ``param.data`` even
                # under reuse_grad_buf (which would otherwise call the unsupported
                # ``_copy_main_params_to_param_buffer``); the gather staging reuses the grad buffer.
                optimizers[i]._layer_wise_non_distopt_child = True

            if (
                config.chunked_optimizer_state_offload
                and config.optimizer_state_offload_fraction > 0.0
            ):
                from .emerging_optimizers import TensorParallelMuon

                # The offload lifecycle (pre-forward master restore, forced LayerWise gather,
                # master offload) is wired for the compact layout, whose fp8 gather stages from
                # the fp32 masters. The padded layout all-gathers the DDP param buffer the
                # step updated in place and has no such staging point, so reject it here as
                # well as in OptimizerConfig.
                if not self.decouple_ddp_layout:
                    raise ValueError(
                        "Muon chunked optimizer-state offload requires the compact LayerWise "
                        "layout (use_layer_wise_param_layout=False); got the padded layout."
                    )

                offload_children = []
                state_dtypes = (torch.float32,)
                for optimizer in optimizers:
                    if optimizer.optimizer is None:
                        continue
                    # The chunk planner assumes exactly the state schema of TensorParallelMuon:
                    # one fp32 full-size momentum. Reject subclasses such as AdaptiveMuon rather
                    # than silently underestimating their tensor-state window.
                    raw_optimizer = optimizer.optimizer
                    assert type(raw_optimizer) is TensorParallelMuon, (
                        "LayerWise chunked optimizer state offload currently supports exactly "
                        "TensorParallelMuon with one fp32 full-size momentum tensor; got "
                        f"{type(raw_optimizer).__name__}. Only Muon-managed parameter groups may "
                        "be LayerWise optimizer children"
                    )
                    # Whole-parameter sharding can leave this rank with an optimizer object but
                    # no locally owned Muon parameters. Preserve the no-offloader path for it.
                    if not any(group["params"] for group in raw_optimizer.param_groups):
                        continue
                    master_params = [
                        param for group in optimizer.fp32_from_float16_groups for param in group
                    ]
                    offload_children.append((optimizer, master_params))

                assert len(offload_children) <= 1, (
                    "LayerWise chunked optimizer state offload assumes at most one non-empty "
                    f"TensorParallelMuon child; got {len(offload_children)}"
                )
                for optimizer, master_params in offload_children:
                    optimizer.enable_chunked_optimizer_state_offload(
                        master_params=master_params, state_dtypes=state_dtypes
                    )
                    # The compact FP8 gather reads fp32 main_param directly. With overlap
                    # enabled, force that gather at the next iteration boundary before
                    # master D2H so masters are still absent during forward/backward.
                    offloader = optimizer._optimizer_state_offloader
                    optimizer.set_optimizer_state_offload_deferred_lifecycle(
                        state_prefetch_to_step=offloader is not None,
                        master_offload_for_param_sync=(
                            offloader is not None
                            and bool(offloader.selected_params)
                            and self.use_fp8_param_sync
                            and self.overlap_param_gather
                        ),
                    )

            # shard_params() removed non-owned params from the local optimizer groups, so the
            # Float16 wrapping above only clears the TE high-precision init copy (a full-size CPU
            # tensor per fp8 param) for locally owned params. Without this sweep every DP rank
            # retains ~(dp-1)/dp of the LayerWise matrix params' bf16 CPU copies for the whole
            # run. The per-rank ownership lists cover all gathered params (owned entries were
            # already cleared during master creation; TE's clear is a no-op then). Scoped to
            # LayerWise-managed params only: sibling DistOpt params must keep their init val
            # until their own optimizer's master creation consumes it.
            for params_list in (
                self.dp_cp_params_list,
                self.expt_dp_params_list,
                self.replicated_params_list,
            ):
                if not params_list:
                    continue
                for per_rank_params in params_list:
                    for p in per_rank_params:
                        if hasattr(p, 'clear_high_precision_init_val'):
                            get_init = getattr(p, 'get_high_precision_init_val', None)
                            if callable(get_init) and get_init() is None:
                                continue
                            p.clear_high_precision_init_val()

        self.tp_group = getattr(self.pg_collection, 'tp', None)
        self.expert_tp_group = getattr(self.pg_collection, 'expt_tp', self.tp_group)
        # The module's own GTP axes: a MIMO module's grid carries these, and MPU has no
        # globals to fall back on there (see param_is_not_gtp_duplicate).
        self.gtp_group = getattr(self.pg_collection, 'gtp_remat', None)
        self.expert_gtp_group = getattr(self.pg_collection, 'expt_gtp_remat', None)
        for optimizer in optimizers:
            # Child optimizers perform duplicate filtering and gradient-stat reductions.
            optimizer.grad_stats_parallel_group = self.grad_stats_parallel_group
            optimizer.tp_group = self.tp_group
            optimizer.expert_tp_group = self.expert_tp_group
            optimizer.gtp_group = self.gtp_group
            optimizer.expert_gtp_group = self.expert_gtp_group

        super().__init__(optimizers)

        self._managed_optimizer_state_offload_indices = tuple(
            index
            for index, optimizer in enumerate(self.chained_optimizers)
            if getattr(optimizer, '_optimizer_state_offloader', None) is not None
        )

        # Assign self.model_chunks AFTER super().__init__: ChainedOptimizer.__init__
        # resets self.model_chunks to [] and then repopulates only from chained
        # children that have a model_chunks attribute (DistOpt does, Float16-wrapped
        # raw torch optimizers do not). Set it here so LayerWise.step's
        # ``for model_chunk in self.model_chunks`` actually iterates.
        self.model_chunks = model_chunks if model_chunks is not None else []

        # Wire up layer sharding NS home assignment for LayerShardedMuon. After
        # shard_params, group["params"] contains only this DP rank's assigned params;
        # dense and expert params are sharded over *different* domains, so the domain is
        # resolved per param group inside the helper.
        self._wire_layer_sharding_ns_homes(optimizers, pg_collection)

        # TODO(kunlun, deyuf): potential future perf optimization
        # since allreduce is unchanged and handled by megatron DDP, they're already in
        # contiguous gbuf. So instead of shard param by layer randomly, we can shard by
        # buf range but keep some "extras" to keep boundary weight not sharded.
        # This way each rank do some duplicated work but allgather_v is no longer needed
        # All current distopt optimization can also be potentially applied

    def _wire_layer_sharding_ns_homes(self, optimizers, pg_collection) -> None:
        """Wire up NS home assignments for any LayerShardedMuon inner optimizers.

        Each param group is matched to the domain it is sharded over, dense params over
        ``(gtp_remat, tp)`` and expert params over ``(expt_gtp_remat, expt_tp)``; every
        param's sharding is read once (``ParamShardSpec.from_param``), the domain's params
        are pooled so LPT balances all of them at once, and the ``(g_home, t_home)``
        assignments are pushed onto the ``LayerShardedMuon``.

        Params of a single-rank domain get no home; ``LayerShardedMuon.step`` runs plain
        local Newton-Schulz on them. Nothing here creates process groups or issues a
        collective: this code runs with rank-local inventory, which differs across
        pipeline and multimodal stages.
        """
        from megatron.core.optimizer.layer_sharded_muon import LayerShardedMuon, ParamShardSpec

        dense_axes = (getattr(pg_collection, 'gtp_remat', None), getattr(pg_collection, 'tp', None))
        expert_axes = (
            getattr(pg_collection, 'expt_gtp_remat', None),
            getattr(pg_collection, 'expt_tp', None),
        )

        for opt in optimizers:
            # Unwrap Float16OptimizerWithFloat16Params / FP32Optimizer if present.
            inner = getattr(opt, 'optimizer', opt)
            if not isinstance(inner, LayerShardedMuon):
                continue

            # Domain per param group (group['is_expert_parallel'] is the param-group-level
            # expert marker), pooling the params of groups that share a domain.
            group_axes: Dict[int, Tuple] = {}
            domains: Dict[Tuple, List] = {}
            for group_index, group in enumerate(inner.param_groups):
                axes = expert_axes if group.get('is_expert_parallel', False) else dense_axes
                group_axes[group_index] = axes
                domains.setdefault(axes, []).extend(group['params'])

            assignment: Dict[int, Tuple[int, int]] = {}
            for (gtp_remat_group, tp_group), domain_params in domains.items():
                gtp_remat_size = get_pg_size(gtp_remat_group)
                tp_size = get_pg_size(tp_group)
                if not domain_params or gtp_remat_size * tp_size <= 1:
                    continue
                # Classifying here (not only in step()) surfaces a misconfiguration at
                # optimizer construction instead of after data loading and the first
                # forward/backward.
                specs = [
                    ParamShardSpec.from_param(p, gtp_remat_size, tp_size) for p in domain_params
                ]
                self._check_gtp_group_matches(domain_params, specs, gtp_remat_group)
                homes = self._assign_ns_homes(domain_params, specs, gtp_remat_size, tp_size)
                assignment.update(homes)
                log_single_rank(
                    logger,
                    logging.INFO,
                    f'LayerShardedMuon: assigned {len(homes)} params across '
                    f'{tp_size} x {gtp_remat_size} (TP x GTP_remat) NS homes.',
                )

            if not assignment:
                log_single_rank(
                    logger,
                    logging.INFO,
                    'LayerShardedMuon: no NS homes to assign (single-rank domains or '
                    'replicated params only); step() runs local Newton-Schulz.',
                )
            inner.set_group_process_groups(group_axes)
            inner.set_param_ns_homes(assignment)

    @staticmethod
    def _check_gtp_group_matches(params: list, specs: list, gtp_remat_group) -> None:
        """The GTP layer records the group it sharded a weight over on the param
        (``p.group``); the gtp_remat axis picked for the domain must have the same ranks,
        or the stage-1 exchange would concatenate shards from the wrong ranks."""
        expected = None
        for p, spec in zip(params, specs):
            recorded = getattr(p, 'group', None)
            if not spec.gtp_sharded or recorded is None:
                continue
            if expected is None:
                expected = torch.distributed.get_process_group_ranks(gtp_remat_group)
            recorded_ranks = torch.distributed.get_process_group_ranks(recorded)
            if recorded_ranks != expected:
                raise ValueError(
                    f"LayerShardedMuon wiring: param of shape {tuple(p.shape)} was GTP-sharded "
                    f"over ranks {recorded_ranks} but its param group resolves to the "
                    f"gtp_remat axis with ranks {expected}; check the group's "
                    "is_expert_parallel marker against the module's process groups."
                )

    def shard_params(self, optimizers, full_param_layouts=None, model_chunks=None):
        """Shard params across ranks according to the computed param layout.

        Each param's shard assignment is derived from the :class:`FullParamLayout`
        stored on the DDP model chunks.  Within each bucket the buffer is divided
        into ``dp_size`` equal shards; a param's shard index is determined by its
        position in the buffer.

        Falls back to the legacy ping-pong-by-numel strategy when no layout is
        available (e.g. ``dp_size == 1`` or no DDP wrapper).

        Args:
            optimizers: Optimizers whose param groups will be narrowed to
                the local rank's shard.
            full_param_layouts: List of :class:`FullParamLayout` (one per model
                chunk).  ``None`` triggers the legacy fallback.
        """
        # Simplify when dp_cp group size is 1.
        dp_cp_size = get_pg_size(self.dp_cp)
        if dp_cp_size == 1 and self.replicated_dp is None:
            self.dp_cp_params_list = None
            self.expt_dp_params_list = None
            return

        expt_dp_size = get_pg_size(self.expt_dp)

        if full_param_layouts is not None:
            self._shard_params_from_layout(optimizers, full_param_layouts, dp_cp_size, expt_dp_size)
        else:
            self._shard_params_ping_pong(optimizers, dp_cp_size, expt_dp_size, model_chunks)

    def _shard_params_from_layout(self, optimizers, full_param_layouts, dp_cp_size, expt_dp_size):
        """Derive shard assignments from the param layout."""
        dp_cp_rank = get_pg_rank(self.dp_cp)
        expt_dp_rank = get_pg_rank(self.expt_dp)

        self.dp_cp_params_list = [[] for _ in range(dp_cp_size)]
        self.expt_dp_params_list = [[] for _ in range(expt_dp_size)]

        # Map each param to its shard index.
        param_to_shard: Dict[torch.nn.Parameter, int] = {}
        for full_layout in full_param_layouts:
            for buffer_key, layout in full_layout.layouts.items():
                # Non-LayerWise buffers (e.g. Adam-managed embeddings, biases,
                # layernorms with a DistOpt byte-level layout) are managed by a
                # separate DistributedOptimizer; LayerWise does not own them.
                if not buffer_key.is_managed_by_layer_wise_optimizer:
                    continue
                for param, (
                    param_start_index,
                    param_end_index,
                    bucket_id,
                ) in layout.param_index_map.items():
                    bucket_start_index, bucket_end_index = layout.bucket_indices[bucket_id]
                    shard_size = (
                        bucket_end_index - bucket_start_index
                    ) // layout.num_optimizer_shards
                    shard_id = (param_start_index - bucket_start_index) // shard_size
                    shard_end_index = bucket_start_index + (shard_id + 1) * shard_size
                    assert param_end_index <= shard_end_index, (
                        f"Param (shape={tuple(param.shape)}, numel={param.numel()}) at "
                        f"({param_start_index}, {param_end_index}) crosses shard boundary "
                        f"in bucket ({bucket_start_index}, {bucket_end_index}) with "
                        f"shard_size={shard_size}, shard_id={shard_id}, "
                        f"shard_end_index={shard_end_index}. The layout must keep every "
                        f"param fully within one shard."
                    )
                    param_to_shard[param] = shard_id

        # Collect all param groups and assign params to per-rank lists.
        param_groups = []
        for optimizer in optimizers:
            param_groups += optimizer.param_groups
        param_groups_this_rank = [[] for _ in param_groups]

        for group_index, group in enumerate(param_groups):
            is_expert = group.get("is_expert_parallel", False)
            local_rank = expt_dp_rank if is_expert else dp_cp_rank
            params_list = self.expt_dp_params_list if is_expert else self.dp_cp_params_list

            for param in group["params"]:
                assert param in param_to_shard, (
                    f"Optimizer param (shape={tuple(param.shape)}, numel={param.numel()}) "
                    f"not found in any param layout. Ensure all optimizer params are "
                    f"included in the full_param_layout passed to DDP."
                )
                shard_id = param_to_shard[param]
                params_list[shard_id].append(param)
                if shard_id == local_rank:
                    param_groups_this_rank[group_index].append(param)

        # Now we modify the group to only handle local params.
        for group, local_params in zip(param_groups, param_groups_this_rank):
            group["params"] = local_params

        # Simplify when expt_dp group size is 1 or expert parallel is off.
        if expt_dp_size == 1 or len(self.expt_dp_params_list[0]) == 0:
            self.expt_dp_params_list = None

    def _build_param_sort_keys(self, model_chunks):
        """Build ``{param: (chunk_idx, buffer_idx, global_start_index)}`` — a rank-independent key
        for every requires-grad param.

        Both the chunk/buffer enumeration order and the ``param_index_map`` offsets come purely
        from model construction (identical across DP ranks), so the key is the same on every rank.
        Used to break equal-numel ties in ``_shard_params_ping_pong``. Returns ``None`` if no layout
        info is available, so the caller falls back to legacy numel-only ordering.
        """
        if model_chunks is None:
            return None
        identity: Dict[torch.nn.Parameter, tuple] = {}
        for chunk_idx, chunk in enumerate(model_chunks):
            # A plain nn.Module exposes buffers() as a method, not DDP buffer metadata.
            # Leave it on the documented no-layout fallback instead of iterating that method.
            chunk_buffers = getattr(chunk, 'buffers', [])
            if callable(chunk_buffers):
                chunk_buffers = []
            buffers = list(chunk_buffers) + list(getattr(chunk, 'expert_parallel_buffers', []))
            for buffer_idx, buffer in enumerate(buffers):
                param_index_map = getattr(buffer, 'param_index_map', None)
                if param_index_map is None:
                    continue
                for param, (global_start, _global_end, _bucket_id) in param_index_map.items():
                    identity[param] = (chunk_idx, buffer_idx, global_start)
        return identity or None

    def _shard_params_ping_pong(self, optimizers, dp_cp_size, expt_dp_size, model_chunks=None):
        """Legacy ping-pong shard assignment (no layout available).

        Legacy: this method is a fallback for when no ``full_param_layout``
        is provided.  Once all call sites supply a layout, this can be removed
        in favor of :meth:`_shard_params_from_layout`.

        Parameters are sorted by a rank-independent TOTAL order and assigned ping-pong style. E.g.
        4 ranks, 10 params p0-p9 -> [[p0, p7, p8], [p1, p6, p9], [p2, p5], [p3, p4]].

        CRITICAL: the sort key MUST be identical across DP ranks. ``numel`` alone is not (stable
        sort tie-breaks equal-numel params by insertion order), which would give different owners
        per rank -> params double-owned or zero-owned on the first step. So we tie-break by the
        canonical identity ``(chunk_idx, buffer_idx, global_start_index)``.
        """
        dp_cp_idx, expt_dp_idx = 0, 0
        # Create ping-pong style loop so memory is more balanced.
        dp_cp_loop = list(range(dp_cp_size)) + list(range(dp_cp_size))[::-1]
        expt_dp_loop = list(range(expt_dp_size)) + list(range(expt_dp_size))[::-1]
        self.dp_cp_params_list = [[] for _ in range(dp_cp_size)]
        self.expt_dp_params_list = [[] for _ in range(expt_dp_size)]
        # Get all param groups.
        param_groups = []
        for optimizer in optimizers:
            param_groups += optimizer.param_groups

        # Sort param in all groups by a rank-independent TOTAL order, then assign to each rank.
        identity = self._build_param_sort_keys(model_chunks)
        param_list = []
        for group_index, group in enumerate(param_groups):
            for p in group["params"]:
                param_list.append((p, group_index))
        if identity is not None:
            # Total order: (numel, canonical-global-identity). Identical on every DP rank.
            missing = [p for (p, _) in param_list if p not in identity]
            assert not missing, (
                "ping-pong ownership requires a canonical identity for every Muon param, "
                f"but {len(missing)} param(s) were not found in any model-chunk buffer's "
                "param_index_map. Cannot guarantee identical ownership across ranks (the "
                "allgather_params gather assumes every rank agrees on each param's single owner)."
            )
            param_list.sort(key=lambda x: _param_sort_key(x[0].numel(), identity[x[0]]))
        else:
            # No layout info: keep the legacy numel-only ordering.
            param_list.sort(key=lambda x: x[0].numel())
        param_groups_this_rank = [[] for g in param_groups]

        # Dense GTP replicas have a separate pool of whole-matrix owners. Schedule
        # largest first and use the DDP identity above to break equal-size ties.
        # Sharded matrices must still visit the same GTP collectives on every peer.
        replica_owners = {}
        if self.replicated_dp is not None:
            owners = self.replicated_dp.size()
            loads = [(0, r) for r in range(owners)]
            self.replicated_params_list = [[] for _ in range(owners)]
            for p, index in reversed(param_list):
                if param_groups[index].get("is_expert_parallel", False):
                    continue
                if getattr(p, "is_gtp_weight_remat", False):
                    continue
                if self.ddp_config is not None and not getattr(
                    p, "gtp_replicated_optimizer_sharded", False
                ):
                    raise RuntimeError("Replicated Muon weight is missing its full-domain bucket")
                p.gtp_replicated_optimizer_sharded = True
                load, owner = loads[0]
                heapq.heapreplace(loads, (load + p.numel(), owner))
                replica_owners[p] = owner
                self.replicated_params_list[owner].append(p)
            local = self.replicated_dp.rank()
            logger.debug(
                "GTP optimizer rank=%d replicated_numel=%d owned_numel=%d owners=%d",
                torch.distributed.get_rank(),
                sum(load for load, _ in loads),
                sum(p.numel() for p in self.replicated_params_list[local]),
                owners,
            )

        # Assign params to rank in ping-pong style loop.
        for p, group_index in param_list:
            if param_groups[group_index].get("is_expert_parallel", False):
                if expt_dp_loop[expt_dp_idx] == get_pg_rank(self.expt_dp):
                    param_groups_this_rank[group_index].append(p)
                self.expt_dp_params_list[expt_dp_loop[expt_dp_idx]].append(p)
                expt_dp_idx = (expt_dp_idx + 1) % len(expt_dp_loop)
            elif p in replica_owners:
                if replica_owners[p] == self.replicated_dp.rank():
                    param_groups_this_rank[group_index].append(p)
                # Preserve legacy owner selection for GTP weight shards.
                dp_cp_idx = (dp_cp_idx + 1) % len(dp_cp_loop)
            else:
                if dp_cp_loop[dp_cp_idx] == get_pg_rank(self.dp_cp):
                    param_groups_this_rank[group_index].append(p)
                self.dp_cp_params_list[dp_cp_loop[dp_cp_idx]].append(p)
                dp_cp_idx = (dp_cp_idx + 1) % len(dp_cp_loop)

        # Now we modify the group to only handle local params.
        for groups, params in zip(param_groups, param_groups_this_rank):
            groups["params"] = params

        # Simplify when expt_dp group size is 1 or expert parallel is off.
        if expt_dp_size == 1 or len(self.expt_dp_params_list[0]) == 0:
            self.expt_dp_params_list = None

    def set_bucket_layerwise_params_list(self, model_chunks):
        """Map sharded params to DDP buckets for async all-gather.

        Legacy: only used by the variable-size all-gather path
        (``use_buffer_param_sync=False``).  Once all call sites supply a
        ``full_param_layout``, this can be removed — the standard distributed
        optimizer buffer all-gather handles param sync without per-bucket
        param lists.

        For each bucket in each model chunk's bucket groups, build per-rank param lists
        by cross-referencing the layer-wise sharded param lists with the bucket's params.

        Args:
            model_chunks: DDP-wrapped model chunks with bucket_groups.
        """
        for model_chunk in model_chunks:
            for group in model_chunk.bucket_groups:
                for bucket in group.buckets:
                    if not _bucket_is_managed_by_layer_wise_optimizer(bucket):
                        continue
                    owners = self.dp_cp_params_list
                    if getattr(bucket.params_list[0], "gtp_replicated_optimizer_sharded", False):
                        owners = self.replicated_params_list
                        if owners is None:
                            raise RuntimeError("Missing full-domain Muon optimizer owners")
                    if owners is not None:
                        bucket_params_list = [
                            [p for p in owned if p in bucket.params] for owned in owners
                        ]
                        if sum(map(len, bucket_params_list)) != len(bucket.params):
                            raise RuntimeError("Incomplete or mixed-domain LayerWise bucket")
                    else:
                        # dp_cp_size == 1: single rank owns all params, no
                        # all-gather needed but data structures must be initialized.
                        bucket_params_list = [list(bucket.params_list)]
                    bucket.set_layerwise_params_list(bucket_params_list)
            # Do the same for expert parallel bucket groups.
            for group in getattr(
                model_chunk, "expert_param_gather_groups", model_chunk.expert_parallel_bucket_groups
            ):
                for bucket in group.buckets:
                    if not _bucket_is_managed_by_layer_wise_optimizer(bucket):
                        continue
                    if self.expt_dp_params_list is not None:
                        bucket_params_list = [[] for _ in range(get_pg_size(self.expt_dp))]
                        for bucket_list, full_params_list in zip(
                            bucket_params_list, self.expt_dp_params_list
                        ):
                            for param in full_params_list:
                                if param in bucket.params:
                                    bucket_list.append(param)
                    else:
                        # expt_dp_size == 1: single rank owns all params, no
                        # all-gather needed but data structures must be initialized.
                        bucket_params_list = [list(bucket.params_list)]
                    if getattr(group.ddp_config, "expert_only_grad_reduce_overlap", False):
                        owners = [p for owned in bucket_params_list for p in owned]
                        if len(owners) != len(bucket.params) or set(owners) != bucket.params:
                            raise RuntimeError(
                                "Every expert gather weight requires exactly one owner"
                            )
                    bucket.set_layerwise_params_list(bucket_params_list)

    @torch.no_grad()
    def allgather_params(self) -> None:
        """All-gather updated params from all ranks.

        Legacy: only used when ``use_buffer_param_sync=False``.  Once all
        call sites supply a ``full_param_layout``, this can be removed — the
        standard distributed optimizer buffer all-gather (via
        ``start_param_sync``) replaces this flatten/unflatten path.

        Two transport variants share the same uneven (all-gather-v) shape:

        * **bf16** (``use_fp8_param_sync=False``): all-gather owned bf16 ``param.data``, copy_ into
          non-owned params.
        * **fp8** (``use_fp8_param_sync=True``): stage owned fp32 master->bf16, all-gather bf16,
          requantize into EVERY rank's ``param.data`` (owned included) so all hold
          ``Q(bf16(master))`` (== OFF/Adam). Then ``post_all_gather_processing`` rebuilds fp8
          columnwise/transpose (blockwise/Float8; mxfp8 noop since copy-back already forced it).
        """

        # FP8-aware variant: stage bf16, uneven all-gather bf16, requantize per rank.
        def _allgather_helper_fp8(params_list, group):
            # TODO(perf, blockwise-only): blockwise could gather the owner's fp8 rowwise data
            # (~2x less comm) instead of bf16; mxfp8 must stay on bf16. See the matching TODO in
            # ``_ParamAndGradBucketGroup.start_param_sync`` for the full rationale.
            rank = get_pg_rank(group)
            dp_size = get_pg_size(group)
            # Device from any non-empty owned list (rank 0 may own zero params in the layout).
            device = next((params[0].device for params in params_list if len(params) > 0), None)
            if device is None:
                # No rank owns any param in this buffer -> nothing to gather.
                return

            # Stage fp32 master->bf16 (high-precision source), not lossy dequant(fp8).
            owned = params_list[rank]
            src = (
                _flatten_dense_tensors([_stage_param_to_bf16(p) for p in owned])
                if len(owned) > 0
                else torch.empty(0, device=device, dtype=torch.bfloat16)
            )
            flat_sizes = [sum(p.numel() for p in params) for params in params_list]
            if max(flat_sizes) == 0:
                return

            gather_list = []
            for i in range(dp_size):
                if i == rank:
                    gather_list.append(src)
                else:
                    gather_list.append(
                        torch.empty(flat_sizes[i], device=device, dtype=torch.bfloat16)
                    )

            torch.distributed.all_gather(gather_list, src, group=group)

            # Requantize the gathered bf16 into EVERY rank's params (owned included) so all ranks
            # hold Q(bf16(master)), matching OFF/Adam. Unflatten by param shape (logical numel).
            for idx, params in enumerate(params_list):
                if len(params) == 0:
                    continue
                templates = [
                    torch.empty(p.shape, device="meta", dtype=torch.bfloat16) for p in params
                ]
                updated_params = _unflatten_dense_tensors(gather_list[idx], templates)
                for updated_bf16, model_p in zip(updated_params, params):
                    copy_back_gathered_bf16_into_fp8_param(model_p, updated_bf16)

            # Rebuild fp8 columnwise/transpose after the gather (mirrors the overlap / DistOpt
            # paths; blockwise/Float8 build it, mxfp8 is a noop). Else it'd be deferred to forward.
            fp8_params = [p for params in params_list for p in params if is_layerwise_fp8_param(p)]
            if fp8_params:
                post_all_gather_processing(fp8_params)

        # helper function to flatten local params, all-gather,
        # unflatten and copy to model params
        def _allgather_helper(params_list, group):
            sample = next(params[0] for params in params_list if params)
            device, dtype = sample.device, sample.dtype
            rank = get_pg_rank(group)
            dp_size = get_pg_size(group)
            # Flatten this rank's params.
            src = (
                _flatten_dense_tensors(params_list[rank])
                if len(params_list[rank]) > 0
                else torch.empty(0, device=device, dtype=dtype)
            )
            flat_sizes = [sum(p.numel() for p in params) for params in params_list]
            if max(flat_sizes) == 0:
                return

            # Allocate per-rank receive buffers with actual sizes (no padding).
            # PyTorch's NCCL backend handles uneven sizes in all_gather via
            # grouped send/recv internally. Reuse src for local rank's slot.
            gather_list = []
            for i in range(dp_size):
                if i == rank:
                    gather_list.append(src)
                else:
                    gather_list.append(torch.empty(flat_sizes[i], device=device, dtype=dtype))

            torch.distributed.all_gather(gather_list, src, group=group)

            # Unflatten and copy gathered params for each rank.
            for idx, params in enumerate(params_list):
                if len(params) == 0 or idx == rank:
                    continue
                updated_params = _unflatten_dense_tensors(gather_list[idx], params)
                for updated_p, model_p in zip(updated_params, params):
                    model_p.data.copy_(updated_p)

        if self.pg_collection is None:
            return

        def _dispatch(params_list, group):
            # Split each rank's owned params by transport dtype. fp8 and bf16 params ride the
            # bf16 transport (the fp8 helper stages master->bf16 / requantizes, a no-op in
            # precision for bf16); native fp32 params (e.g. weights marked keep_in_fp32 such as
            # the DeepSeek-V4 CSA ``ape``) must be gathered in fp32 -- routing them through the
            # bf16-staged path would silently downcast them, and mixing fp32 with bf16 in one
            # flatten is invalid. For a pure-bf16 model (no fp32 Muon params) the native group is
            # empty and this collapses to the original single-helper dispatch.
            staged = [
                [p for p in owned if is_layerwise_fp8_param(p) or p.dtype != torch.float32]
                for owned in params_list
            ]
            native = [
                [p for p in owned if not is_layerwise_fp8_param(p) and p.dtype == torch.float32]
                for owned in params_list
            ]
            if any(owned for owned in staged):
                staged_helper = (
                    _allgather_helper_fp8 if self.use_fp8_param_sync else _allgather_helper
                )
                staged_helper(staged, group)
            if any(owned for owned in native):
                _allgather_helper(native, group)

        if self.replicated_params_list:
            _dispatch(self.replicated_params_list, self.replicated_dp)
        if self.dp_cp_params_list:
            _dispatch(self.dp_cp_params_list, self.dp_cp)
        if self.expt_dp_params_list:
            _dispatch(self.expt_dp_params_list, self.expt_dp)

    @torch.no_grad()
    def broadcast_params(self):
        """All rank broadcast updated local params."""
        # Broadcast linear layer weights to all other ranks. Kept as reference test.
        for i, params in enumerate(self.replicated_params_list or []):
            src_global_rank = torch.distributed.get_global_rank(self.replicated_dp, i)
            for p in params:
                torch.distributed.broadcast(p, src_global_rank, self.replicated_dp)
        if self.dp_cp_params_list is None:
            return
        for i, params in enumerate(self.dp_cp_params_list):
            src_global_rank = torch.distributed.get_global_rank(self.dp_cp, i)
            for p in params:
                torch.distributed.broadcast(p, src_global_rank, self.dp_cp)
        if self.expt_dp_params_list is None:
            return
        for i, params in enumerate(self.expt_dp_params_list):
            src_global_rank = torch.distributed.get_global_rank(self.expt_dp, i)
            for p in params:
                torch.distributed.broadcast(p, src_global_rank, self.expt_dp)

    @torch.no_grad()
    def get_grad_norm(self):
        # Aggregate across the module-local optimizer domain.
        grads_for_norm = []
        for optimizer in self.chained_optimizers:
            grads_for_norm += optimizer.get_grads_for_grad_norm()
        grad_norm = get_grad_norm_fp32(
            grads_for_norm, grad_stats_parallel_group=self.grad_stats_parallel_group
        )
        return grad_norm

    def has_grad_norm_group(self, grad_norm_group: str) -> bool:
        """Whether any rank in this optimizer's module owns a registered grad-norm group.

        The existence check uses the same module-local group as the corresponding
        gradient-norm reductions so heterogeneous modules cannot mismatch collectives.
        """
        _validate_grad_norm_group(grad_norm_group)
        if getattr(self, '_has_grad_norm_group_cache', None) is None:
            self._has_grad_norm_group_cache = {}
        cache = self._has_grad_norm_group_cache
        if grad_norm_group not in cache:
            local = False
            for optimizer in self.chained_optimizers:
                for param in optimizer.get_parameters():
                    param_grad_norm_group = _get_param_grad_norm_group(param)
                    if param_grad_norm_group is None:
                        continue
                    _validate_grad_norm_group(param_grad_norm_group)
                    local = local or param_grad_norm_group == grad_norm_group
            flag = torch.tensor([1 if local else 0], dtype=torch.int, device='cuda')
            torch.distributed.all_reduce(
                flag, op=torch.distributed.ReduceOp.MAX, group=self.grad_stats_parallel_group
            )
            cache[grad_norm_group] = bool(flag.item() > 0)
        return cache[grad_norm_group]

    @torch.no_grad()
    def _get_grad_norm_for_group(self, grad_norm_group: str):
        # Aggregate across the module-local optimizer domain.
        grads_for_norm = []
        for optimizer in self.chained_optimizers:
            grads_for_norm += optimizer.get_grads_for_grad_norm(grad_norm_group)
        grad_norm = get_grad_norm_fp32(
            grads_for_norm, grad_stats_parallel_group=self.grad_stats_parallel_group
        )
        return grad_norm

    @torch.no_grad()
    def count_zeros(self):
        params = []
        for optimizer in self.chained_optimizers:
            params += optimizer.get_parameters()
        return count_zeros_fp32(
            params,
            grad_stats_parallel_group=self.grad_stats_parallel_group,
            use_decoupled_grad=self.config.use_precision_aware_optimizer_no_fp8_or_ds_fp8,
            tp_group=self.tp_group,
            expert_tp_group=self.expert_tp_group,
            gtp_group=self.gtp_group,
            expert_gtp_group=self.expert_gtp_group,
        )

    def _managed_optimizer_state_offload_child_indices(self) -> tuple[int, ...]:
        """Return child indices that execute through a chunked state offloader."""

        if (
            not self.config.chunked_optimizer_state_offload
            or self.config.optimizer_state_offload_fraction == 0.0
        ):
            return ()
        return self._managed_optimizer_state_offload_indices

    def prefetch_optimizer_state_for_gradient_finalization(self) -> None:
        """Prefetch all masters and, unless an outer chain deferred it to the step, the managed
        Muon child's first state chunk."""

        self.prefetch_optimizer_master_weights_for_step()
        if self._defer_optimizer_state_prefetch_to_step:
            return
        managed_indices = self._managed_optimizer_state_offload_child_indices()
        if managed_indices:
            self.chained_optimizers[managed_indices[0]].prefetch_optimizer_state_for_step()

    def _before_child_step(self, optimizer_idx: int) -> None:
        """Ensure the managed Muon child's state is prefetched before child steps."""

        managed_indices = self._managed_optimizer_state_offload_child_indices()
        if not managed_indices:
            return
        if optimizer_idx == 0:
            self.chained_optimizers[managed_indices[0]].prefetch_optimizer_state_for_step()

    def _sync_unbuffered_model_params(self) -> None:
        """Restore compact LayerWise shards using the same gather policy as a normal step."""
        if not self.is_stub_optimizer and not self.layerwise_param_sync_via_bucket_group:
            self.allgather_params()

    def start_param_sync_for_bucket_group_subset(
        self, force_sync: bool = False, *, host_masters_ready: bool = False
    ) -> None:
        """Trigger ``start_param_sync`` on LayerWise-managed bucket groups only.

        Walks each model chunk's dense + expert-parallel bucket groups and
        skips any group not managed by LayerWise, so a sibling
        :class:`DistributedOptimizer`'s own ``start_param_sync`` call does not
        double-sync the same buckets. Uses
        :meth:`DistributedDataParallel._start_bucket_group_param_sync` so FP8
        post-all-gather processing (and MXFP8 copy) still runs.
        """
        # A forced pre-forward sync under chunked optimizer-state offload is the last gather
        # that may read the fp32 masters before they move to CPU: pin those buckets so the
        # regular DDP dispatch (e.g. the aligned VPP schedule) does not re-gather them until
        # the next dispatch-state reset.
        # getattr: duck-typed callers (unit tests) may not carry the offload query.
        requires_pre_forward_sync = getattr(
            self, "optimizer_state_offload_requires_pre_forward_param_sync", None
        )
        pin = force_sync and requires_pre_forward_sync is not None and requires_pre_forward_sync()
        for model_chunk in self.model_chunks:
            expert_groups = getattr(
                model_chunk, "expert_param_gather_groups", model_chunk.expert_parallel_bucket_groups
            )
            for bucket_group in model_chunk.bucket_groups + expert_groups:
                if bucket_group.buckets and _bucket_is_managed_by_layer_wise_optimizer(
                    bucket_group.buckets[0]
                ):
                    if host_masters_ready:
                        model_chunk._start_bucket_group_param_sync(
                            bucket_group, force_sync=force_sync, host_masters_ready=True
                        )
                    else:
                        model_chunk._start_bucket_group_param_sync(
                            bucket_group, force_sync=force_sync
                        )
                    if pin:
                        bucket_group.param_gather_pinned_before_master_offload = True

    @torch.no_grad()
    def step_with_ready_grads(self) -> bool:
        """Step then all-gather LayerWise-managed param buffers.

        Placed on ``step_with_ready_grads`` (not ``step``) so the param sync also
        runs when this optimizer is a child of an outer ``ChainedOptimizer``,
        which calls ``step_with_ready_grads`` directly on each child and bypasses
        ``step``.
        """
        success = super().step_with_ready_grads()
        window = getattr(self, "_expert_grad_buffer_window", None)
        if window is not None:
            window.restore_before_gather()

        # All-gather updated params. If overlap_param_gather is True, the all-gather
        # is deferred to the forward pre-hooks via DDP bucket infrastructure.
        if not self.overlap_param_gather:
            if self.layerwise_param_sync_via_bucket_group:
                # Full layouts use the standard DDP buffer all-gather. With
                # use_layer_wise_param_layout=False, the variable-size path uses grad_data.
                # Both cases sync only the LayerWise-owned bucket groups.
                if window is None:
                    self.start_param_sync_for_bucket_group_subset()
                else:
                    self.start_param_sync_for_bucket_group_subset(host_masters_ready=True)
            else:
                self.allgather_params()

        return success

    # TODO(deyuf): need to improve dist checkpointing design to properly handle this
    # fp32_from_fp16_params is list, each sub list could be empty if group is empty
    # this breaks dist checkpointing assumption since extract_sharded_base drop list structure
    # for now, we convert it to dict with index as key and convert back in load_state_dict
    def load_state_dict(self, state_dict):
        if len(self.chained_optimizers) == 1:
            wrapped_state_dict = {1: state_dict}
        else:
            wrapped_state_dict = (
                dict(enumerate(state_dict)) if isinstance(state_dict, list) else state_dict
            )
        for sd in wrapped_state_dict.values():
            if 'fp32_from_fp16_params' in sd and isinstance(sd['fp32_from_fp16_params'], dict):
                log_single_rank(
                    logger,
                    logging.INFO,
                    '[layerwise] converting fp32_from_fp16_params from dict to list',
                )
                sd['fp32_from_fp16_params'] = [
                    v for k, v in sorted(sd['fp32_from_fp16_params'].items())
                ]
        super().load_state_dict(state_dict)

    def sharded_state_dict(
        self, model_sharded_state_dict: ShardedStateDict, is_loading: bool = False, **kwargs
    ):
        """
        Sharded state dict for torch_dist format checkpointing.
        For fixed DP usage only, set replica_id to 0 for all ShardedTensor.
        """
        sharded_state_dict = super().sharded_state_dict(
            model_sharded_state_dict, is_loading, **kwargs
        )

        # (E)GTP_remat-replicated -> (gtp_rank, gtp_remat_size), consumed by _fold_replica_id.
        gtp_fold = _build_gtp_replica_fold(self.pg_collection, self.model_chunks)

        # for fixed DP usage only
        for sh_base in nested_values(sharded_state_dict):
            if hasattr(sh_base, 'replica_id'):
                assert (
                    isinstance(sh_base.replica_id, int) or len(sh_base.replica_id) == 3
                ), f'Expected replica_id as int or (PP, TP, DP), got: {sh_base}'
                if isinstance(sh_base.replica_id, int):
                    sh_base.replica_id = 0
                    continue
                sh_base.replica_id = _fold_replica_id(
                    sh_base.replica_id, getattr(sh_base, 'key', ''), gtp_fold
                )

        # later code assume list but chained optimizer fallback to non-list if there's only one
        if len(self.chained_optimizers) == 1:
            wrapped_sharded_state_dict = {1: sharded_state_dict}
        else:
            wrapped_sharded_state_dict = sharded_state_dict

        # Adjust dict rank 0 output correct global metadata into common_dict
        for sd in wrapped_sharded_state_dict.values():
            # wrap empty containers into LocalNonpersistentObject so it won't be saved/loaded
            # params and fp32_from_fp16_params are already handled by the wrapped optimizers,
            # we only need to handle state
            # state is a single dict and will be empty if optimizer is fully empty
            if not sd['optimizer']['state']:
                sd['optimizer']['state'] = LocalNonpersistentObject(sd['optimizer']['state'])
            # group keys(e.g. 'step') might be missing or not updated
            for i, group in enumerate(sd['optimizer']['param_groups']):
                # keep local param tensor so we only gather metadata
                local_params = group.pop('params')
                # save whether this group is empty, so we can use non-empty rank for metadata
                group['params'] = bool(local_params.unwrap())
                all_rank_groups = _all_gather_param_group_metadata(
                    group, self.pg_collection, self.replicated_dp
                )
                # find first non-empty group if it exists
                nonempty_rank_group = next((g for g in all_rank_groups if g['params']), group)
                nonempty_rank_group['params'] = local_params
                sd['optimizer']['param_groups'][i] = nonempty_rank_group
        return sharded_state_dict
