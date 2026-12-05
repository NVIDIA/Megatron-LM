# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import logging
import math
import re
from functools import partial
from itertools import chain
from typing import Callable, Dict, List, Optional, Tuple

import torch

from megatron.core.dist_checkpointing.dict_utils import nested_values
from megatron.core.dist_checkpointing.mapping import LocalNonpersistentObject, ShardedStateDict
from megatron.core.distributed.param_and_grad_buffer import (
    _compute_default_per_buffer_param_layout,
    _param_uses_quantized_storage,
    group_params_for_buffers,
)
from megatron.core.distributed.param_gather import (
    _copy_back_layerwise_gather,
    start_layerwise_param_gather,
)
from megatron.core.full_cuda_graph import FullIterationGradCopy
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.utils import get_model_config, get_pg_rank, get_pg_size, log_single_rank

from ..fp4_utils import validate_grouped_nvfp4_primary_weight
from ..fp8_utils import (
    get_high_precision_storage_view,
    is_blockwise_float8tensor,
    is_grouped_mxfp8tensor,
    is_grouped_tensor,
    is_mxfp8tensor,
    requantize_whole_params_from_high_precision,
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
from .optimizer_config import OptimizerConfig, validate_layer_wise_param_layout
from .param_layout import (
    FullParamLayout,
    ParamShard,
    PerBufferParamLayout,
    bucket_end_divisor,
    pad_param_start,
    pad_to_divisor,
)

logger = logging.getLogger(__name__)


def is_managed_by_layer_wise_optimizer(param: torch.nn.Parameter) -> bool:
    """Whether a parameter is managed by :class:`LayerWiseDistributedOptimizer`.

    Returns True for matrices and explicitly marked grouped expert matrices that Muon
    orthogonalizes via Newton-Schulz, and False for parameters routed to its scalar fallback:
    explicit ``use_muon=False`` exclusions, embeddings, and non-matrix parameters.

    This DDP-buffer ownership rule must match Muon's parameter-group routing.
    """
    if not getattr(param, 'use_muon', True):
        return False
    is_grouped_matrix = getattr(param, 'is_grouped_expert_weight', False) and param.dim() == 3
    if param.dim() != 2 and not is_grouped_matrix:
        return False
    if getattr(param, 'is_embedding_or_output_parameter', False):
        return False
    return True


def _bucket_is_managed_by_layer_wise_optimizer(bucket) -> bool:
    """Whether a DDP bucket belongs to a LayerWise-managed buffer.

    Buckets are built from params that share a :class:`BufferKey`, so checking the first
    param's tag is sufficient. Params are tagged by :func:`tag_params_for_buffer_routing`
    whenever the layer-wise optimizer is used; untagged buckets belong to a standard
    distributed optimizer.
    """
    if not bucket.params_list:
        return False
    return getattr(bucket.params_list[0], 'is_managed_by_layer_wise_optimizer', False)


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


def configure_ddp_for_layer_wise_optimizer(
    model_chunks,
    ddp_config,
    *,
    use_layer_wise_distributed_optimizer: bool,
    layer_wise_param_layout: str = "padded",
) -> Optional[Callable]:
    """Prepare standard DDP wrapping for the selected optimizer; return its layout function.

    This is the one place that maps the optimizer choice onto the DDP config, shared by the
    ``get_model`` and ``ModelBuilder`` wrapping paths. Call it on the un-wrapped model chunks
    before constructing :class:`DistributedDataParallel`:

    - Without the layer-wise distributed optimizer, a distributed-optimizer config gets
      :meth:`DistributedOptimizer.compute_full_param_layout` and other configs get no layout.
    - With it, ``layer_wise_param_layout`` selects padded or compact LayerWise buffers. Both enable
      ``use_distributed_optimizer`` for the buffers of the sibling DistributedOptimizer, tag the
      params for buffer routing and get
      :meth:`LayerWiseDistributedOptimizer.compute_full_param_layout` for that layout.

    Args:
        model_chunks: Un-wrapped model chunks; their params are tagged in place.
        ddp_config: :class:`DistributedDataParallelConfig`, updated in place.
        use_layer_wise_distributed_optimizer: Whether the model is trained with
            :class:`LayerWiseDistributedOptimizer`.
        layer_wise_param_layout: See
            ``OptimizerConfig.layer_wise_param_layout``.

    Returns:
        The ``compute_full_param_layout`` callable for DDP, or ``None``.
    """
    from .distrib_optimizer import DistributedOptimizer

    if not use_layer_wise_distributed_optimizer:
        if ddp_config.use_distributed_optimizer:
            return DistributedOptimizer.compute_full_param_layout
        return None

    validate_layer_wise_param_layout(layer_wise_param_layout)
    if ddp_config.num_distributed_optimizer_instances != 1:
        raise ValueError(
            "LayerWiseDistributedOptimizer requires num_distributed_optimizer_instances == 1: "
            "it assigns whole parameters over the full data-parallel group."
        )
    # The non-LayerWise buffers are sharded by a sibling DistributedOptimizer in both layouts.
    # Padded LayerWise buffers are sharded too; compact layouts leave them replicated.
    ddp_config.use_distributed_optimizer = True
    # Tag params so DDP buffer grouping routes LayerWise-managed matrices (Muon's
    # Newton-Schulz domain) to their own buffers and routes everything else (embeddings,
    # biases, layernorm) to DistOpt-style buffers.
    tag_params_for_buffer_routing(model_chunks)
    return partial(
        LayerWiseDistributedOptimizer.compute_full_param_layout,
        param_layout=layer_wise_param_layout,
    )


def _all_gather_param_group_metadata(param_group, pg_collection):
    """Gather optimizer-group metadata within the group that owns the parameters."""
    process_group = (
        pg_collection.expt_dp
        if param_group.get('is_expert_parallel', False)
        else pg_collection.dp_cp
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
            if is_gtp_param(p):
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
        def source_gradient(param):
            gradient = param.main_grad
            shard = getattr(param, "optimizer_shard", None)
            return gradient if shard is None else shard.select(gradient)

        self._cudagraphed_grad_copy.copy(
            super()._copy_model_grads_to_main_grads,
            chain(
                zip(self.float16_groups, self.fp32_from_float16_groups),
                ((group, group) for group in self.fp32_from_fp32_groups),
            ),
            source_fn=source_gradient,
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
        """Compute a layout with whole matrices or expert-aligned ownership spans.

        Grouped experts use the constrained contiguous-parent planner below. Ordinary
        parameters use LPT bin-packing into ``dp_size`` shards so that no matrix is
        split, while keeping each bucket confined to a contiguous backprop range.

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
        if any(getattr(p, "is_grouped_expert_weight", False) and p.dim() == 3 for p in params):
            return LayerWiseDistributedOptimizer._compute_grouped_param_layout(
                params, bucket_size, data_parallel_world_size, ddp_config, param_indices
            )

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
            if getattr(param, 'is_grouped_expert_weight', False) and param.dim() == 3:
                experts, m, n = param.shape
                return experts * m * n * min(m, n)
            if param.dim() != 2:
                return param.data.nelement()
            m, n = param.data.shape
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
    def _compute_grouped_param_layout(
        params: List[torch.nn.Parameter],
        bucket_size: Optional[int],
        data_parallel_world_size: int,
        ddp_config,
        param_indices: Optional[List[int]] = None,
    ) -> "PerBufferParamLayout":
        """Keep grouped parents contiguous while cutting ownership at expert boundaries.

        Equal-size reduce-scatter shards must end between complete expert matrices. A
        bucket therefore contains only expert sizes that divide its largest expert;
        incompatible sizes start a new bucket instead of growing an LCM alignment.
        Ordinary matrices stay whole. They precede grouped parents within each bucket,
        so a parent may fill the remainder of one shard and continue into later shards.

        This constrained layout does not realize every possible expert assignment:
        five equal experts on four ranks use spans 2, 2, 1, 0. Compact ownership can
        distribute them as 2, 1, 1, 1 because its communication is not tied to equal
        physical shards. No padding is inserted inside a grouped parent.
        """
        dp_size = data_parallel_world_size
        shard_divisor = LayerWiseDistributedOptimizer._shard_divisor(dp_size, ddp_config)
        param_index_map = {}
        bucket_indices = []
        per_bucket_numel_unpadded = []
        buffer_cursor = 0
        chunk_params = []
        chunk_numel = 0
        chunk_expert_size = None

        def expert_size(param):
            if getattr(param, "is_grouped_expert_weight", False) and param.dim() == 3:
                return param.shape[1] * param.shape[2]
            return None

        def emit_bucket():
            nonlocal buffer_cursor, chunk_params, chunk_numel, chunk_expert_size
            if not chunk_params:
                return
            if chunk_expert_size is None:
                # Preserve the existing whole-matrix planner, including tied embeddings.
                layout = LayerWiseDistributedOptimizer._compute_per_buffer_param_layout(
                    list(reversed(chunk_params)), None, dp_size, ddp_config
                )
                bucket_offset = len(bucket_indices)
                for param, (start, end, bucket_id) in layout.param_index_map.items():
                    param_index_map[param] = (
                        buffer_cursor + start,
                        buffer_cursor + end,
                        bucket_offset + bucket_id,
                    )
                bucket_indices.extend(
                    (buffer_cursor + start, buffer_cursor + end)
                    for start, end in layout.bucket_indices
                )
                per_bucket_numel_unpadded.extend(layout.per_bucket_numel_unpadded)
                buffer_cursor += layout.bucket_indices[-1][1]
            else:
                ordinary = sorted(
                    (p for p in chunk_params if expert_size(p) is None), key=lambda p: -p.numel()
                )
                grouped = [p for p in chunk_params if expert_size(p) is not None]
                # This LCM only combines one expert size with the existing alignment.
                alignment = math.lcm(chunk_expert_size, shard_divisor)
                shard_size = pad_to_divisor(
                    max(
                        (chunk_numel + dp_size - 1) // dp_size,
                        max((p.numel() for p in ordinary), default=0),
                    ),
                    alignment,
                )
                while True:
                    positions = {}
                    cursor = 0
                    for param in ordinary:
                        start = pad_param_start(cursor)
                        if start // shard_size != (start + param.numel() - 1) // shard_size:
                            start = pad_to_divisor(start, shard_size)
                        cursor = start + param.numel()
                        positions[param] = (start, cursor)
                    for param in grouped:
                        start = pad_to_divisor(cursor, math.lcm(expert_size(param), 64))
                        cursor = start + param.numel()
                        positions[param] = (start, cursor)
                    if cursor <= dp_size * shard_size:
                        break
                    shard_size = pad_to_divisor(
                        max(shard_size + alignment, (cursor + dp_size - 1) // dp_size), alignment
                    )
                bucket_id = len(bucket_indices)
                for param, (start, end) in positions.items():
                    param_index_map[param] = (buffer_cursor + start, buffer_cursor + end, bucket_id)
                bucket_end = buffer_cursor + dp_size * shard_size
                bucket_indices.append((buffer_cursor, bucket_end))
                per_bucket_numel_unpadded.append(chunk_numel)
                buffer_cursor = bucket_end
            chunk_params = []
            chunk_numel = 0
            chunk_expert_size = None

        for param in reversed(params):
            size = expert_size(param)
            if getattr(param, "shared_embedding", False):
                emit_bucket()
                chunk_params = [param]
                chunk_numel = param.numel()
                emit_bucket()
                continue
            incompatible_size = (
                size is not None
                and chunk_expert_size is not None
                and max(size, chunk_expert_size) % min(size, chunk_expert_size) != 0
            )
            if incompatible_size or (bucket_size is not None and chunk_numel >= bucket_size):
                emit_bucket()
            chunk_params.append(param)
            chunk_numel += param.numel()
            if size is not None:
                chunk_expert_size = max(size, chunk_expert_size or size)
        emit_bucket()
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
        *,
        param_layout: str = "padded",
    ) -> 'FullParamLayout':
        """Compute parameter layouts for all buffer groups.

        Groups parameters by :class:`BufferKey` via :func:`group_params_for_buffers`.
        Buffers of parameters that LayerWise does not manage get DistributedOptimizer's
        byte-level layout. LayerWise buffers follow ``param_layout``:

        - ``"padded"`` (default): equal-size physical shards keep ordinary matrices whole
          and may divide grouped parents between complete experts. The local optimizer
          step (e.g. Newton-Schulz iteration for Muon) always sees complete matrices.
        - ``"compact"``: the unpadded default layout without optimizer shards. DDP keeps these
          buffers replicated; LayerWise assigns ordinary parameters and contiguous expert
          ranges to owners independently of physical buffer offsets.

        Args:
            params: All parameters to lay out.
            bucket_size: Approximate elements per bucket (``None`` → single bucket).
            data_parallel_world_size: DP group size for dense parameters.
            ddp_config: :class:`DistributedDataParallelConfig`.
            expert_data_parallel_world_size: Expert DP group size (defaults to
                ``data_parallel_world_size``).
            param_layout: ``"padded"`` or ``"compact"``.

        Returns:
            :class:`FullParamLayout` with a :class:`PerBufferParamLayout` per buffer group.
        """
        # Avoid a circular import: DistributedOptimizer imports LayerWise indirectly.
        from .distrib_optimizer import DistributedOptimizer

        validate_layer_wise_param_layout(param_layout)
        buffer_groups = group_params_for_buffers(params, ddp_config.grad_reduce_in_fp32)
        layouts = {}
        for buffer_key, (group_params, param_indices) in buffer_groups.items():
            if buffer_key.is_expert_parallel:
                dp_world_size = (
                    expert_data_parallel_world_size
                    if expert_data_parallel_world_size is not None
                    else data_parallel_world_size
                )
            else:
                dp_world_size = data_parallel_world_size

            # Dispatch per buffer: LayerWise (Muon) params get the selected LayerWise
            # layout; non-LayerWise params (e.g. Adam-managed embeddings, biases)
            # get DistOpt's byte-level layout.
            if buffer_key.is_managed_by_layer_wise_optimizer and param_layout == 'compact':
                layout = _compute_default_per_buffer_param_layout(group_params, bucket_size)
                layout.param_indices = param_indices
                layouts[buffer_key] = layout
                continue
            if buffer_key.is_managed_by_layer_wise_optimizer:
                compute_per_buffer_layout = (
                    LayerWiseDistributedOptimizer._compute_per_buffer_param_layout
                )
            else:
                compute_per_buffer_layout = DistributedOptimizer._compute_per_buffer_param_layout
            layouts[buffer_key] = compute_per_buffer_layout(
                group_params, bucket_size, dp_world_size, ddp_config, param_indices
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
        self.grad_stats_parallel_group = getattr(pg_collection, 'intra_dist_opt', None)
        if not config.bf16 and any(
            getattr(param, 'is_grouped_expert_weight', False)
            for optimizer in optimizers
            for group in optimizer.param_groups
            for param in group['params']
        ):
            raise ValueError(
                "Single grouped expert weights in LayerWise require bf16=True and FP32 masters."
            )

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

        # LayerWise assigns matrix-aligned intervals to ranks of the full dp_cp group and
        # gathers over that same group, so it has no notion of optimizer instances. With
        # multiple instances, DDP reduce-scatters gradients over the smaller group, so a
        # rank would be asked to update params whose gradients it does not hold. Reject the
        # combination instead of silently training on partial gradients.
        intra_dp_cp = (
            getattr(pg_collection, 'intra_dp_cp', None) if pg_collection is not None else None
        )
        assert intra_dp_cp is None or get_pg_size(intra_dp_cp) == get_pg_size(self.dp_cp), (
            "LayerWiseDistributedOptimizer does not support "
            "num_distributed_optimizer_instances > 1."
        )

        full_param_layouts = None
        if model_chunks is not None:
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

        for optimizer in optimizers:
            for group_index, group in enumerate(optimizer.param_groups):
                for index, param in enumerate(group['params']):
                    validate_grouped_nvfp4_primary_weight(
                        param, param_name=f"optimizer group {group_index} parameter {index}"
                    )

        # The layout DDP was built with decides who owns which parameter and who gathers it.
        self.param_layout = self._resolve_param_layout(config, self.ddp_config, full_param_layouts)
        if self.param_layout == 'padded':
            self._check_padded_param_gather_storage(optimizers, self.ddp_config)
            self.shard_params(optimizers, full_param_layouts)
        else:
            # Validate all replicas before sharding, including params in DP=1 domains
            # whose local master-to-model copy does not go through a gather.
            self._check_whole_param_gather_storage(optimizers, config)
            # Compact buffers carry no physical optimizer shards, so interval owners are chosen
            # here, breaking equal-numel ties by a rank-independent identity.
            self.shard_params(optimizers, param_sort_keys=self._build_param_sort_keys(model_chunks))
        for params_list in (self.dp_cp_params_list, self.expt_dp_params_list):
            for param in (p for owned in params_list or [] for p in owned):
                if _param_uses_quantized_storage(param):
                    # All ranges gather before publishing the complete quantized parent.
                    param.requantized_by_layer_wise_gather = True

        # Fall back to OptimizerConfig only for direct construction without model chunks.
        sync_config = self.ddp_config if self.ddp_config is not None else config
        self.overlap_param_gather = sync_config.overlap_param_gather
        # DDP owns every distributed gather, regardless of overlap or receive backing.
        # Direct construction without DDP retains the standalone gather implementation.
        self.layerwise_param_sync_via_bucket_group = bool(model_chunks)
        if model_chunks and config.overlap_param_gather_with_optimizer_step:
            if any(
                bucket.borrowed_grad_data is not None
                for chunk in model_chunks
                for group in chunk.bucket_groups + chunk.expert_parallel_bucket_groups
                if group.buckets and _bucket_is_managed_by_layer_wise_optimizer(group.buckets[0])
                for bucket in group.buckets
            ):
                raise ValueError(
                    "Overlapping parameter gather with optimizer step is incompatible with "
                    "borrowed gradient storage."
                )
        if self.layerwise_param_sync_via_bucket_group and self.param_layout == 'compact':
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
                # Whole-param layouts publish quantized params as Q(bf16(master)) (see
                # allgather_params); the step's master-to-model copy matches that.
                optimizers[i].quantize_from_bf16_master = self.param_layout != 'padded'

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

    @staticmethod
    def _resolve_param_layout(config, ddp_config, full_param_layouts) -> str:
        """Return the LayerWise layout (``"padded"`` or ``"compact"``) of the wrapped model
        chunks.

        The configured layout must match DDP's buffers. Padded LayerWise buckets have
        equal-size DDP shards. In the compact layout, LayerWise assigns matrix-aligned
        intervals to owners separately. Direct construction without DDP uses the compact layout.
        """
        if ddp_config is None:
            return 'compact'
        if not full_param_layouts and not getattr(ddp_config, 'use_distributed_optimizer', False):
            raise ValueError(
                "LayerWiseDistributedOptimizer needs model chunks wrapped for it. Wrap them "
                "through configure_ddp_for_layer_wise_optimizer(), e.g. with "
                "use_layer_wise_distributed_optimizer=True in wrap_model_chunks_with_ddp."
            )
        declared = config.layer_wise_param_layout
        validate_layer_wise_param_layout(declared)
        built_layouts = {
            'padded' if layout.num_optimizer_shards is not None else 'compact'
            for full_layout in full_param_layouts or []
            for buffer_key, layout in full_layout.layouts.items()
            if buffer_key.is_managed_by_layer_wise_optimizer
        }
        if len(built_layouts) > 1:
            raise ValueError("LayerWise buffers mix padded and compact layouts.")
        # Without LayerWise-managed parameters there is nothing to gather either way.
        built = next(iter(built_layouts), declared)
        if built != declared:
            raise ValueError(
                f"layer_wise_param_layout={declared!r} does not match the {built} "
                "layout that DDP was built with. Pass the same value to "
                "configure_ddp_for_layer_wise_optimizer() when wrapping the model."
            )
        return built

    @staticmethod
    def _check_padded_param_gather_storage(optimizers, ddp_config) -> None:
        """Reject quantized params whose scales the padded layout cannot publish.

        The padded layout all-gathers the parameter buffer as raw bytes, and FP8 scales live
        outside that buffer. Only MXFP8 params communicated as BF16 are requantized
        on every rank after the gather, independent of the receive storage backing;
        any other quantized param would keep stale scales on the ranks that do not own it.
        """
        for optimizer in optimizers:
            for group in optimizer.param_groups:
                for param in group['params']:
                    if not _param_uses_quantized_storage(param):
                        continue
                    if is_mxfp8tensor(param) or is_grouped_mxfp8tensor(param):
                        continue
                    raise ValueError(
                        "The padded layout all-gathers quantized params as raw "
                        "bytes and keeps their scales consistent only for MXFP8 communicated "
                        "as BF16; got "
                        f"{type(param.data).__name__}. Use MXFP8, use the compact layout with "
                        "MXFP8 or plain blockwise FP8, or disable --fp8-param-gather."
                    )

    def _check_whole_param_gather_storage(self, optimizers, config) -> None:
        """Validate compact-layout storage before assigning optimizer owners.

        The compact layout gathers quantized params as BF16 staged from the owners' FP32
        masters and requantizes them on every rank, supporting MXFP8 (including grouped)
        and plain blockwise FP8 storage. DP=1 parameters use the same BF16 publication
        locally, so validate them even though no gather will publish them.
        """
        for optimizer in optimizers:
            for group in optimizer.param_groups:
                for param in group["params"]:
                    if not _param_uses_quantized_storage(param):
                        if is_grouped_tensor(param):
                            # Some TE builds move the wrapper with .cuda() but leave
                            # grouped data on CPU. Check every replica before sharding.
                            get_high_precision_storage_view(param)
                        continue
                    if not (
                        is_mxfp8tensor(param)
                        or is_grouped_mxfp8tensor(param)
                        or is_blockwise_float8tensor(param)
                    ):
                        raise ValueError(
                            "Compact LayerWise BF16 publication supports MXFP8 and plain "
                            f"blockwise FP8 params; got {type(param.data).__name__}. "
                            "Use one of those recipes or disable --fp8-param-gather."
                        )
                    if not config.bf16:
                        raise ValueError(
                            f"Quantized params on the {self.param_layout} LayerWise layout need "
                            "the bf16 FP32 master copies (OptimizerConfig.bf16=True)."
                        )

    def shard_params(self, optimizers, full_param_layouts=None, param_sort_keys=None):
        """Shard params across ranks according to the computed param layout.

        With the padded layout, each param's shard assignment is derived from the
        :class:`FullParamLayout` stored on the DDP model chunks.  Within each bucket the
        buffer is divided into ``dp_size`` equal shards; a param's shard index is determined
        by its position in the buffer.

        Without a layout (the compact layout, or direct construction without DDP-wrapped
        model chunks), ordinary params use ping-pong-by-numel assignment and grouped
        parents are divided into contiguous expert ranges according to accumulated work.

        Args:
            optimizers: Optimizers whose param groups will be narrowed to
                the local rank's shard.
            full_param_layouts: List of :class:`FullParamLayout` (one per model
                chunk) of the padded layout.  ``None`` selects ping-pong assignment.
            param_sort_keys: Optional rank-independent tie-break key per param for ping-pong
                assignment (see :meth:`_build_param_sort_keys`).
        """
        # Dense params shard over dp_cp and expert params over expt_dp; either group can have
        # a single rank while the other does not (e.g. TP=2 with EP=ETP=1 on two GPUs).
        dp_cp_size = get_pg_size(self.dp_cp)
        expt_dp_size = get_pg_size(self.expt_dp)
        if dp_cp_size == 1 and expt_dp_size == 1:
            for optimizer in optimizers:
                for group in optimizer.param_groups:
                    for param in group["params"]:
                        if hasattr(param, "optimizer_shard"):
                            del param.optimizer_shard
                        param.requantized_by_layer_wise_gather = False
            self.dp_cp_params_list = None
            self.expt_dp_params_list = None
            return

        if full_param_layouts is not None:
            self._shard_params_from_layout(optimizers, full_param_layouts, dp_cp_size, expt_dp_size)
        else:
            self._shard_params_ping_pong(optimizers, dp_cp_size, expt_dp_size, param_sort_keys)
        # A single-rank group owns all of its params, so there is nothing to gather; neither is
        # there without expert params. Rank 0 can own no expert param while other ranks do, so
        # check every rank's list.
        if dp_cp_size == 1:
            self.dp_cp_params_list = None
        if expt_dp_size == 1 or not any(self.expt_dp_params_list):
            self.expt_dp_params_list = None

    @staticmethod
    def _build_param_sort_keys(model_chunks) -> Optional[Dict[torch.nn.Parameter, tuple]]:
        """Map every param in a DDP buffer to ``(chunk_idx, buffer_idx, buffer_start_index)``.

        Buffer order and offsets are derived from model construction only, so the key is the
        same on every rank of a data-parallel group. Returns ``None`` when the chunks carry no
        DDP buffers (e.g. direct construction with plain modules).
        """
        if not model_chunks:
            return None
        sort_keys: Dict[torch.nn.Parameter, tuple] = {}
        for chunk_idx, chunk in enumerate(model_chunks):
            # nn.Module.buffers is a method; only DDP chunks expose a list of param buffers.
            dense_buffers = getattr(chunk, 'buffers', [])
            if callable(dense_buffers):
                dense_buffers = []
            all_buffers = list(dense_buffers) + list(getattr(chunk, 'expert_parallel_buffers', []))
            for buffer_idx, buffer in enumerate(all_buffers):
                for param, (start_index, _, _) in buffer.param_index_map.items():
                    sort_keys[param] = (chunk_idx, buffer_idx, start_index)
        return sort_keys or None

    def _shard_params_from_layout(self, optimizers, full_param_layouts, dp_cp_size, expt_dp_size):
        """Derive matrix-aligned ownership from parent / DDP-shard intersections."""
        self.param_to_shards = {}
        for full_layout in full_param_layouts:
            for buffer_key, layout in full_layout.layouts.items():
                if not buffer_key.is_managed_by_layer_wise_optimizer:
                    continue
                for param, (start, end, bucket_id) in layout.param_index_map.items():
                    bucket_start, bucket_end = layout.bucket_indices[bucket_id]
                    shard_size = (bucket_end - bucket_start) // layout.num_optimizer_shards
                    shards = []
                    for rank in range(layout.num_optimizer_shards):
                        local_start = max(start, bucket_start + rank * shard_size)
                        local_end = min(end, bucket_start + (rank + 1) * shard_size)
                        if local_start < local_end:
                            shards.append(
                                ParamShard(param, local_start - start, local_end - start, rank)
                            )
                    self.param_to_shards[param] = shards
        self._assign_param_shards(optimizers, dp_cp_size, expt_dp_size)

    def _assign_param_shards(self, optimizers, dp_cp_size, expt_dp_size):
        """Keep original model parameters in local groups and attach their owned interval."""
        self.dp_cp_params_list = [[] for _ in range(dp_cp_size)]
        self.expt_dp_params_list = [[] for _ in range(expt_dp_size)]
        groups = [group for optimizer in optimizers for group in optimizer.param_groups]
        group_index = {
            param: index for index, group in enumerate(groups) for param in group["params"]
        }
        local_params = [[] for _ in groups]
        # Preserve the planner's canonical order for both communication and optimizer
        # groups, even if incoming parameter lists differ between replicas.
        for param, shards in self.param_to_shards.items():
            if param not in group_index:
                continue
            index = group_index[param]
            is_expert = groups[index].get("is_expert_parallel", False)
            local_rank = get_pg_rank(self.expt_dp if is_expert else self.dp_cp)
            params_list = self.expt_dp_params_list if is_expert else self.dp_cp_params_list
            # A model can be wrapped in another optimizer after reinitialization.
            # Never leave a previous owner's local interval on a nonowner.
            if hasattr(param, "optimizer_shard"):
                del param.optimizer_shard
            param.requantized_by_layer_wise_gather = False
            for shard in shards:
                params_list[shard.owner_rank].append(param)
                if shard.owner_rank == local_rank:
                    param.optimizer_shard = shard
                    local_params[index].append(param)
        for group, params in zip(groups, local_params):
            group["params"] = params

    def _shard_params_ping_pong(self, optimizers, dp_cp_size, expt_dp_size, param_sort_keys=None):
        """Assign ordinary parameters by ping-pong and grouped experts by matrix cost.

        Experts of one parent have the same shape and update rule. Allocate counts to
        owners using accumulated NS work (then state size as a tie-break), and turn
        those counts into one contiguous interval per owner. No model parameters or
        TE member tensors are created for those intervals.
        """
        groups = [group for optimizer in optimizers for group in optimizer.param_groups]
        params = [(p, i) for i, group in enumerate(groups) for p in group["params"]]
        if param_sort_keys is not None:
            missing = [p for p, _ in params if p not in param_sort_keys]
            assert not missing, "LayerWise parameters must have rank-independent layout identities."
            params.sort(key=lambda item: (item[0].numel(), param_sort_keys[item[0]]))
        else:
            params.sort(key=lambda item: item[0].numel())
        domains = {}
        for is_expert, size in ((False, dp_cp_size), (True, expt_dp_size)):
            domains[is_expert] = {
                "order": list(range(size)) + list(reversed(range(size))),
                "index": 0,
                "work": [0] * size,
                "elements": [0] * size,
            }
        self.param_to_shards = {}
        for param, group_index in params:
            domain = domains[bool(groups[group_index].get("is_expert_parallel", False))]
            work, elements = domain["work"], domain["elements"]
            if getattr(param, "is_grouped_expert_weight", False) and param.ndim == 3:
                experts, rows, cols = param.shape
                matrix_size = rows * cols
                cost = matrix_size * min(rows, cols)
                counts = [0] * len(work)
                for _ in range(experts):
                    rank = min(range(len(work)), key=lambda r: (work[r], elements[r], r))
                    counts[rank] += 1
                    work[rank] += cost
                    elements[rank] += matrix_size
                offset = 0
                shards = []
                for rank, count in enumerate(counts):
                    if count:
                        end = offset + count * matrix_size
                        shards.append(ParamShard(param, offset, end, rank))
                        offset = end
            else:
                rank = domain["order"][domain["index"]]
                domain["index"] = (domain["index"] + 1) % len(domain["order"])
                cost = param.numel()
                if param.ndim == 2:
                    rows, cols = param.shape
                    if getattr(param, "is_gtp_weight_remat", False):
                        rows *= getattr(param, "gtp_remat_size", 1)
                    cost = rows * cols * min(rows, cols)
                work[rank] += cost
                elements[rank] += param.numel()
                shards = [ParamShard(param, 0, param.numel(), rank)]
            self.param_to_shards[param] = shards
        self._assign_param_shards(optimizers, dp_cp_size, expt_dp_size)

    def set_bucket_layerwise_params_list(self, model_chunks):
        """Attach the per-owner intervals consumed by each compact bucket gather."""
        for model_chunk in model_chunks:
            for groups, process_group in (
                (model_chunk.bucket_groups, self.dp_cp),
                (model_chunk.expert_parallel_bucket_groups, self.expt_dp),
            ):
                size = get_pg_size(process_group)
                for group in groups:
                    for bucket in group.buckets:
                        if not _bucket_is_managed_by_layer_wise_optimizer(bucket):
                            continue
                        shards_by_rank = [[] for _ in range(size)]
                        for param in bucket.params_list:
                            shards = (
                                [ParamShard(param, 0, param.numel(), 0)]
                                if size == 1
                                else self.param_to_shards[param]
                            )
                            for shard in shards:
                                shards_by_rank[shard.owner_rank].append(shard)
                        bucket.set_layerwise_param_shards(shards_by_rank)

    @torch.no_grad()
    def allgather_params(self) -> None:
        """All-gather updated params from all ranks.

        Used by the compact layout when DDP bucket groups do not gather
        (``layerwise_param_sync_via_bucket_group=False``); the padded layout uses the
        standard distributed optimizer buffer all-gather (via ``start_param_sync``).

        Owners flatten their updated params into one uneven all-gather per transport dtype.
        Quantized params (plain MXFP8 / blockwise FP8) travel as BF16 staged from the owners'
        FP32 masters and are requantized on every rank, owner included, so all replicas hold
        identical quantized values.
        """

        def _allgather_by_transport(params_list, group):
            # Flattening needs one dtype; keep e.g. FP32 params out of a BF16 transport, and
            # quantized params apart from plain ones. The transport order follows the owner
            # lists, which are identical on every rank.
            transports = {}
            for rank, params in enumerate(params_list):
                for param in params:
                    key = (_param_uses_quantized_storage(param), param.dtype)
                    for shard in self.param_to_shards[param]:
                        if shard.owner_rank == rank:
                            transports.setdefault(key, [[] for _ in params_list])[rank].append(
                                shard
                            )
            rank = get_pg_rank(group)
            for (quantized, _), transport_params_list in transports.items():
                sizes = [sum(shard.numel for shard in shards) for shards in transport_params_list]
                slots, _ = start_layerwise_param_gather(
                    transport_params_list, sizes, group, quantized
                )
                if slots is not None:
                    _copy_back_layerwise_gather(transport_params_list, slots, rank, quantized)

        if self.pg_collection is None:
            return
        if self.dp_cp_params_list:
            _allgather_by_transport(self.dp_cp_params_list, self.dp_cp)
        if self.expt_dp_params_list:
            _allgather_by_transport(self.expt_dp_params_list, self.expt_dp)

    @torch.no_grad()
    def broadcast_params(self):
        """Broadcast each owned interval; retained as an independent gather reference."""
        for params_list, group in (
            (self.dp_cp_params_list, self.dp_cp),
            (self.expt_dp_params_list, self.expt_dp),
        ):
            for param in dict.fromkeys(chain.from_iterable(params_list or [])):
                quantized = _param_uses_quantized_storage(param)
                source = (
                    torch.empty(param.shape, dtype=torch.bfloat16, device=param.device)
                    if quantized
                    else get_high_precision_storage_view(param)
                )
                for shard in self.param_to_shards[param]:
                    interval = shard.select(source)
                    if quantized and shard.owner_rank == get_pg_rank(group):
                        interval.copy_(param.main_param)
                    torch.distributed.broadcast(
                        interval,
                        src=torch.distributed.get_global_rank(group, shard.owner_rank),
                        group=group,
                    )
                if quantized:
                    requantize_whole_params_from_high_precision([param], [source])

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

    def _sync_unbuffered_model_params(self) -> None:
        """Gather owner-updated params when DDP bucket groups do not publish them.

        Used only by standalone LayerWise optimizers constructed without DDP chunks.
        """
        if self.is_stub_optimizer or self.layerwise_param_sync_via_bucket_group:
            return
        self.allgather_params()

    def _reset_param_sync_dispatch_state(self, *, skip_in_flight: bool = False) -> None:
        """Reset this optimizer's DDP groups before publishing a new set of master values."""
        for model_chunk in self.model_chunks:
            groups = [
                group
                for group in model_chunk.bucket_groups + model_chunk.expert_parallel_bucket_groups
                if group.buckets
                and _bucket_is_managed_by_layer_wise_optimizer(group.buckets[0])
                and (not skip_in_flight or group.param_gather_handle is None)
            ]
            model_chunk.reset_param_sync_dispatch_state(groups)

    def _stage_model_params_after_step(self) -> None:
        # Check before copying native model-backed storage, which an outstanding gather may
        # still be writing. All gradient consumers have finished at the enclosing chain.
        self._reset_param_sync_dispatch_state()
        super()._stage_model_params_after_step()

    def _stage_model_params_from_main_params(self) -> None:
        self._reset_param_sync_dispatch_state()
        super()._stage_model_params_from_main_params()

    def prepare_model_params_for_param_sync(self) -> None:
        """Prepare eager, retry and graph paths; LayerWise packs masters at dispatch time."""
        super().prepare_model_params_for_param_sync()
        if self.overlap_param_gather:
            # An in-flight gather already has valid inputs. Explicit synchronization drains it;
            # resetting or staging over its receive storage would race the collective.
            self._reset_param_sync_dispatch_state(skip_in_flight=True)

    def start_param_sync_for_bucket_group_subset(self) -> None:
        """Trigger ``start_param_sync`` on LayerWise-managed bucket groups only.

        Walks each model chunk's dense + expert-parallel bucket groups and
        skips any group not managed by LayerWise, so a sibling
        :class:`DistributedOptimizer`'s own ``start_param_sync`` call does not
        double-sync the same buckets. Uses
        :meth:`DistributedDataParallel._start_bucket_group_param_sync` so FP8
        post-all-gather processing (and MXFP8 copy) still runs.
        """
        for model_chunk in self.model_chunks:
            for bucket_group in (
                model_chunk.bucket_groups + model_chunk.expert_parallel_bucket_groups
            ):
                if bucket_group.buckets and _bucket_is_managed_by_layer_wise_optimizer(
                    bucket_group.buckets[0]
                ):
                    model_chunk._start_bucket_group_param_sync(bucket_group, force_sync=False)

    def _sync_model_params_after_step(self) -> None:
        if not self.overlap_param_gather:
            if self.layerwise_param_sync_via_bucket_group:
                self.start_param_sync_for_bucket_group_subset()
            else:
                self._sync_unbuffered_model_params()

    # TODO(deyuf): need to improve dist checkpointing design to properly handle this
    # fp32_from_fp16_params is list, each sub list could be empty if group is empty
    # this breaks dist checkpointing assumption since extract_sharded_base drop list structure
    # for now, we convert it to dict with index as key and convert back in load_state_dict
    def load_state_dict(self, state_dict):
        if len(self.chained_optimizers) == 1:
            wrapped_state_dict = {1: state_dict}
        else:
            wrapped_state_dict = state_dict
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
            # params is already wrapped, we only need to handle fp32_from_fp16_params and state
            # more details in load_state_dict comment
            if 'fp32_from_fp16_params' in sd:
                sd['fp32_from_fp16_params'][:] = [
                    group if group else LocalNonpersistentObject(group)
                    for group in sd['fp32_from_fp16_params']
                ]
                sd['fp32_from_fp16_params'] = {
                    i: v for i, v in enumerate(sd['fp32_from_fp16_params'])
                }
            # state is a single dict and will be empty if optimizer is fully empty
            if not sd['optimizer']['state']:
                sd['optimizer']['state'] = LocalNonpersistentObject(sd['optimizer']['state'])
            # group keys(e.g. 'step') might be missing or not updated
            for i, group in enumerate(sd['optimizer']['param_groups']):
                # keep local param tensor so we only gather metadata
                local_params = group.pop('params')
                # save whether this group is empty, so we can use non-empty rank for metadata
                group['params'] = bool(local_params.unwrap())
                all_rank_groups = _all_gather_param_group_metadata(group, self.pg_collection)
                # find first non-empty group if it exists
                nonempty_rank_group = next((g for g in all_rank_groups if g['params']), group)
                nonempty_rank_group['params'] = local_params
                sd['optimizer']['param_groups'][i] = nonempty_rank_group
        return sharded_state_dict
