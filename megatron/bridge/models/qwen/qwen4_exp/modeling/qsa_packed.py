# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Fused cuDNN block selection and load-balanced CP for packed Qwen4 text.

The indexer scores the local zigzag queries against blocks of their own document.
Indexed attention then takes a contiguous query interval and the part of the KV
prefix reachable from that interval. Only geometry is shared across layers.
"""

from bisect import bisect_right
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch
from torch import Tensor

from megatron.bridge.models.qwen.qwen4_exp.modeling.context_parallel import (
    ContextParallelLayout,
    PermuteRows,
    build_context_parallel_layout,
)
from megatron.bridge.models.qwen.qwen4_exp.modeling.qsa_kernels import order_block_ids
from megatron.core.context_parallel import THDCPLayoutPlan
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.tensor_parallel.mappings import all_to_all, gather_from_sequence_parallel_region


@lru_cache(maxsize=1)
def _selection_ops():
    from megatron.bridge.models.qwen.qwen4_exp.modeling.cudnn_qsa import _indexed_ops

    _indexed_ops()
    try:
        from cudnn.deepseek_sparse_attention.indexer_forward import (
            compress_topk_cand_buffer_size_thd,
        )
        from cudnn.ops import qsa_select_forward
    except ImportError as error:
        raise ImportError(
            "Packed Qwen4 QSA needs the THD indexer from nvidia-cudnn-frontend>=1.35.0."
        ) from error
    return qsa_select_forward, compress_topk_cand_buffer_size_thd


@dataclass(frozen=True)
class QueryShard:
    """Contiguous queries ending at ``end`` attend within the KV slice ``[start, end)``."""

    plan: THDCPLayoutPlan
    start: int
    end: int
    cu_seqlens: Tensor
    gathered_rows: Tensor
    inverse_rows: Tensor

    def gather(self, local: Tensor, group: torch.distributed.ProcessGroup) -> Tensor:
        """Collect KV shards, then use the inverse row map in backward instead of scatter-add."""
        full = gather_from_sequence_parallel_region(
            local.contiguous(), tensor_parallel_output_grad=True, group=group
        )
        return PermuteRows.apply(full, self.gathered_rows, self.inverse_rows)

    def to_contiguous(self, local: Tensor, group: torch.distributed.ProcessGroup) -> Tensor:
        """Redistribute sorted zigzag inputs to variable-length contiguous intervals."""
        plan = self.plan
        # In this plan both the reverse send and forward receive maps are identity.
        # This shortcut does not apply to general THD plans with padding or gaps.
        received = all_to_all(
            group,
            local.contiguous(),
            output_split_sizes_=list(plan.forward_input_split_sizes),
            input_split_sizes=list(plan.forward_output_split_sizes),
        )
        return PermuteRows.apply(received, plan.reverse_receive_indices, plan.forward_send_indices)

    def to_zigzag(self, contiguous: Tensor, group: torch.distributed.ProcessGroup) -> Tensor:
        """Invert the redistribution. Concatenation already restores local token order."""
        plan = self.plan
        send = PermuteRows.apply(
            contiguous, plan.forward_send_indices, plan.reverse_receive_indices
        )
        return all_to_all(
            group,
            send,
            output_split_sizes_=list(plan.forward_output_split_sizes),
            input_split_sizes=list(plan.forward_input_split_sizes),
        )


def _query_cuts(bounds: list[int], size: int) -> list[int]:
    """Divide whole 256-row tiles by estimated indexed-QSA backward work."""
    total = bounds[-1]
    tile = 256
    if total % tile or total < 4 * tile * size:
        return [rank * (total // size) for rank in range(size + 1)]
    # cuDNN Frontend 1.35 serves a dense prefix per document in backward. On
    # GB300 the cost there rises from about 44% to 87% of a sparse query.
    # This estimates work only. The kernel still chooses its own crossover.
    mid = np.arange(tile // 2, total, tile)
    docs = np.asarray(bounds)
    pos = mid - docs[np.searchsorted(docs, mid, side="right") - 1]
    work = np.cumsum(np.where(pos < 20480, 0.44 + 0.43 * pos / 20480, 1.0))
    ends = np.searchsorted(work, work[-1] * np.arange(1, size) / size) + 1
    return [0, *(ends * tile).tolist(), total]


def _query_shard(
    layout: ContextParallelLayout, rank: int, bounds: list[int], cu: Tensor
) -> QueryShard:
    """Build Core's all-to-all-v plan for unequal contiguous and equal zigzag shards."""
    size = layout.cp_size
    cuts = _query_cuts(bounds, size)
    lo, end = cuts[rank : rank + 2]
    # The forward direction is contiguous -> zigzag. Group by destination,
    # retaining token order within a peer. Each zigzag shard is already sorted
    # by global index, so concatenating the received messages is sufficient.
    owners = layout.owner[lo:end]
    order = owners.argsort(stable=True)
    send = torch.searchsorted(
        owners.index_select(0, order), torch.arange(size + 1, device=cu.device)
    ).diff()
    receive = torch.searchsorted(
        layout.local_to_global, torch.tensor(cuts, device=cu.device)
    ).diff()
    splits = torch.cat((send, receive)).tolist()
    local = torch.arange(layout.local_to_global.numel(), device=cu.device)
    plan = THDCPLayoutPlan(
        contiguous_local_token_count=end - lo,
        zigzag_local_token_count=local.numel(),
        forward_send_indices=order,
        forward_receive_positions=local,
        forward_input_split_sizes=tuple(splits[:size]),
        forward_output_split_sizes=tuple(splits[size:]),
        reverse_send_indices=local,
        reverse_receive_indices=order.argsort(),
    )
    # The first query needs its document's entire causal prefix. All earlier
    # documents and all keys after the final query are unreachable.
    first = bisect_right(bounds, lo) - 1
    last = bisect_right(bounds, end - 1)
    start = bounds[first]
    offsets = cu[first : last + 1].clamp_max(end) - start
    gathered_rows = layout.gathered_index
    return QueryShard(
        plan, start, end, offsets.to(torch.int32), gathered_rows, gathered_rows.argsort()
    )


def _query_runs(bounds: list[int], size: int, rank: int) -> tuple[list[int], list[int], list[int]]:
    """Return local query offsets, document-relative positions and document numbers."""
    offsets, positions, docs = [0], [], []
    for doc, (a, b) in enumerate(zip(bounds, bounds[1:])):
        chunk = (b - a) // (2 * size)
        for part in (rank, 2 * size - 1 - rank):
            offsets.append(offsets[-1] + chunk)
            positions.append(part * chunk)
            docs.append(doc)
    # The scorer specializes on the number of runs. Use one shape for the
    # usual one to four conversations by splitting long runs in two. Both
    # halves still see the same keys with their own causal offset.
    while len(docs) < 8:
        i = max(range(len(docs)), key=lambda j: offsets[j + 1] - offsets[j])
        half = (offsets[i + 1] - offsets[i]) // 2
        if not half:
            break
        docs.insert(i + 1, docs[i])
        positions.insert(i + 1, positions[i] + half)
        offsets.insert(i + 1, offsets[i] + half)
    return offsets, positions, docs


@dataclass(frozen=True)
class PackedQSAPlan:
    """Per-microbatch metadata for 4-token blocks, 4 indexer heads and a 2048-token budget."""

    layout: ContextParallelLayout
    shard: QueryShard
    key_positions: Tensor
    query_offsets: Tensor
    query_starts: Tensor
    key_indices: Tensor
    candidate_offsets: Tensor
    candidate_elements: int

    def select(self, queries: Tensor, keys: Tensor) -> Tensor:
        """Score normalized, rotated block keys and return ordered local IDs with -1 tails."""
        qsa_select_forward, _ = _selection_ops()

        # The last key of each document is repeated for unused slots. Each run's
        # q_pos0 and length ensure the scorer never sees past its document.
        packed = keys.index_select(0, self.key_indices.flatten()).view(*self.key_indices.shape, -1)
        scratch = queries.new_empty((self.candidate_elements,), dtype=torch.float32)
        ids = qsa_select_forward(
            queries.contiguous(),
            packed,
            self.query_offsets,
            q_pos0=self.query_starts,
            max_seqlen_q=queries.shape[0] // 2,
            top_k=512,
            block_size=4,
            deterministic=True,
            cand_buffer=scratch,
            cand_batch_offsets=self.candidate_offsets,
        )["block_ids"]
        return order_block_ids(ids, packed.size(1))


def packed_qsa_plan(
    params: PackedSeqParams, group: torch.distributed.ProcessGroup, local_tokens: int
) -> PackedQSAPlan | None:
    """Reuse the layout while the physical offsets and CP coordinates stay unchanged."""
    if params.cp_partition_mode == "contiguous":
        return None
    cu = params.cu_seqlens_q_padded
    if cu is None:
        cu = params.cu_seqlens_q
    if cu is None or not cu.is_cuda or cu.is_inference() or torch.is_inference_mode_enabled():
        return None
    size, rank = group.size(), group.rank()
    key = (cu._version, size, rank, local_tokens)
    cached = getattr(params, "_qwen4_qsa_plan", None)
    if cached is not None and cached[0] is cu and cached[1] == key:
        return cached[2]
    bounds = cu.tolist()
    total = local_tokens * size
    if not bounds or bounds[0] != 0 or bounds[-1] != total:
        raise ValueError(f"Expected packed QSA boundaries covering [0, {total}].")
    lengths = [b - a for a, b in zip(bounds, bounds[1:])]
    if not lengths or min(lengths) <= 0 or max(lengths) < 2052:
        return None

    # The scorer needs two dense key rows per document, each as long as the
    # largest one. Bound replication by the eight-run fast path even if a single
    # long conversation shares its pack with thousands of short examples.
    if 2 * len(lengths) * max(lengths) > 8 * total:
        return None

    _, compress_topk_cand_buffer_size_thd = _selection_ops()

    layout = build_context_parallel_layout(cu, size, rank)
    shard = _query_shard(layout, rank, bounds, cu)
    rows = torch.arange(total, device=cu.device, dtype=torch.int32)
    key_positions = (rows - cu[torch.searchsorted(cu[1:], rows, right=True)]).to(torch.int32)
    offsets, starts, docs = _query_runs(bounds, size, rank)
    q_cu = cu.new_tensor(offsets, dtype=torch.int32)
    q_pos = cu.new_tensor(starts, dtype=torch.int32)
    doc = cu.new_tensor(docs, dtype=torch.long)
    # A fixed key extent avoids recompilation on every pack. Bound the
    # replicated storage on packs containing many short documents.
    width = total // 4 if len(docs) == 8 else max(lengths) // 4
    key_indices = (cu[doc, None] // 4 + torch.arange(width, device=cu.device)).minimum(
        cu[doc + 1, None] // 4 - 1
    )
    k_cu = torch.arange(len(offsets), device=cu.device, dtype=torch.int32) * width
    candidate_offsets, elements = compress_topk_cand_buffer_size_thd(q_cu, k_cu, 4, q_pos)
    plan = PackedQSAPlan(
        layout, shard, key_positions, q_cu, q_pos, key_indices, candidate_offsets, elements
    )
    params._qwen4_qsa_plan = (cu, key, plan)
    return plan
