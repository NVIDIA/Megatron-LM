# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Batch-invariant DSA-over-GQA routing and sparse attention, shared by training and inference.

Every query token is a row that routes to the indexer top-k of its causal prefix and attends to
the selected keys. Training tiles, prefill rows and decode rows all run the same three kernels,
so a token's output does not depend on the batch, the step type or the phase:

* Indexer scores: the native Gluon ``score_tcgen`` decode kernel, one row per program. Each
  128-key tile is one tcgen05 MMA and no score is reduced across programs.
* Top-k: FlashInfer GVR2 selects the exact top-k set; only ties at the k-th score may be broken
  differently across launch shapes. A canonicalization pass then keeps every score above the
  k-th and the smallest positions among the ties, in ascending order with trailing -1 padding.
* Attention: the Triton partial/combine kernels with a slice count fixed by top-k and the head
  dimension, so each row's reduction tree does not depend on the number of rows.
"""

from __future__ import annotations

import torch

from . import dsa_gqa_inference_kernels as kernels

try:
    import triton
    import triton.language as tl

    HAVE_TRITON = True
except ImportError:
    triton = None
    tl = None
    HAVE_TRITON = False

SCORE_BUFFER_BYTES = 1 << 30
PARTIAL_BUFFER_BYTES = 1 << 30
SUPPORTED_TOPK = (512, 1024, 2048)
SCORE_WORKERS = 8
SCORE_STAGES = 3
CANONICAL_BLOCK = 1024
CANONICAL_COUNT_BLOCK = 2048
CANONICAL_TARGET_CTAS = 256

_TRAINING_TOPK_WORKSPACE: dict = {}


if HAVE_TRITON:

    @triton.jit(do_not_specialize=["stride_scores", "stride_selected", "stride_out", "rows"])
    def _canonical_sort_and_meta_kernel(
        scores,
        row_lengths,
        selected,
        out,
        row_threshold,
        row_meta,
        rows,
        stride_scores,
        stride_selected,
        stride_out,
        TOPK: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        length = tl.load(row_lengths + row)
        slots = tl.arange(0, TOPK)
        position = tl.load(selected + row * stride_selected + slots)
        valid = (position >= 0) & (position < length)
        sorted_pos = tl.sort(tl.where(valid, position, 0x7FFFFFFF))
        tl.store(out + row * stride_out + slots, tl.where(sorted_pos == 0x7FFFFFFF, -1, sorted_pos))
        num_valid = tl.sum(valid.to(tl.int32), axis=0)
        if (num_valid == 0) | (length <= num_valid):
            tl.store(row_threshold + row, 0.0)
            tl.store(row_meta + row, 0)
            tl.store(row_meta + rows + row, 0)
            tl.store(row_meta + 2 * rows + row, 0)
            tl.store(row_meta + 3 * rows + row, 0)
            return
        value = tl.load(
            scores + row * stride_scores + tl.where(valid, position, 0),
            mask=valid,
            other=float("inf"),
        )
        threshold = tl.min(value, axis=0)
        num_above = tl.sum((valid & (value > threshold)).to(tl.int32), axis=0)
        ties_needed = num_valid - num_above
        max_tie_pos = tl.max(tl.where(valid & (value == threshold), position, 0), axis=0)
        max_pos = tl.max(tl.where(valid, position + 1, 0), axis=0)
        tl.store(row_threshold + row, threshold)
        tl.store(row_meta + row, ties_needed)
        tl.store(row_meta + rows + row, max_tie_pos)
        tl.store(row_meta + 2 * rows + row, max_pos)
        tl.store(row_meta + 3 * rows + row, 0)

    @triton.jit(do_not_specialize=["stride_scores", "rows", "workers"])
    def _count_ties_before_kernel(
        scores, row_threshold, row_meta, rows, workers, stride_scores, BLOCK: tl.constexpr
    ):
        row = tl.program_id(0).to(tl.int64)
        worker = tl.program_id(1)
        stop = tl.load(row_meta + rows + row)
        if stop <= 0:
            return
        threshold = tl.load(row_threshold + row)
        row_scores = scores + row * stride_scores
        count = stop * 0
        start = worker * BLOCK
        step = workers * BLOCK
        while start < stop:
            positions = start + tl.arange(0, BLOCK)
            in_range = positions < stop
            s = tl.load(row_scores + positions, mask=in_range, other=0.0)
            count += tl.sum((in_range & (s == threshold)).to(tl.int32), axis=0)
            start += step
        if count > 0:
            tl.atomic_add(row_meta + 3 * rows + row, count)

    @triton.jit(do_not_specialize=["stride_scores", "stride_out", "rows"])
    def _canonical_fixup_ties_kernel(
        scores,
        out,
        row_threshold,
        row_meta,
        rows,
        stride_scores,
        stride_out,
        TOPK: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        max_tie_pos = tl.load(row_meta + rows + row)
        if max_tie_pos <= 0:
            return
        ties_needed = tl.load(row_meta + row)
        ties_before = tl.load(row_meta + 3 * rows + row)
        if ties_before == ties_needed - 1:
            return
        threshold = tl.load(row_threshold + row)
        stop = tl.load(row_meta + 2 * rows + row)
        written = ties_needed * 0
        ties_seen = ties_needed * 0
        for start in range(0, stop, BLOCK):
            positions = start + tl.arange(0, BLOCK)
            in_row = positions < stop
            s = tl.load(scores + row * stride_scores + positions, mask=in_row, other=float("-inf"))
            above = in_row & (s > threshold)
            tie = (in_row & (s == threshold)).to(tl.int32)
            tie_rank = ties_seen + tl.cumsum(tie, axis=0) - tie
            keep = (above | ((tie > 0) & (tie_rank < ties_needed))).to(tl.int32)
            slot = written + tl.cumsum(keep, axis=0) - keep
            tl.store(out + row * stride_out + slot, positions, mask=keep > 0)
            written += tl.sum(keep, axis=0)
            ties_seen += tl.sum(tie, axis=0)
        slots = tl.arange(0, TOPK)
        tl.store(
            out + row * stride_out + slots, tl.full((TOPK,), -1, tl.int32), mask=slots >= written
        )


def canonicalize_topk(
    scores: torch.Tensor, row_lengths: torch.Tensor, selected: torch.Tensor, *, out: torch.Tensor
) -> None:
    """Rewrite an exact top-k selection into its canonical form.

    Args:
        scores: FP32 ``[rows,width]``; row ``t`` holds valid scores in ``[0, row_lengths[t])``.
        row_lengths: Int32 ``[rows]``.
        selected: Int32 ``[rows,topk]`` exact top-k positions in any order, -1 for empty slots.
        out: Int32 ``[rows,topk]``: every position scoring above the k-th score, then the
            smallest positions tied with it, in ascending order with trailing -1 padding.
    """
    rows, topk = selected.shape
    if rows == 0:
        return
    if topk & (topk - 1):
        raise ValueError(f"Canonical top-k requires a power-of-two top-k, got {topk}.")
    device = scores.device
    row_threshold = torch.empty(rows, dtype=torch.float32, device=device)
    row_meta = torch.empty((4, rows), dtype=torch.int32, device=device)
    _canonical_sort_and_meta_kernel[(rows,)](
        scores,
        row_lengths,
        selected,
        out,
        row_threshold,
        row_meta,
        rows,
        scores.stride(0),
        selected.stride(0),
        out.stride(0),
        TOPK=topk,
        num_warps=4,
    )
    max_workers = max(1, triton.cdiv(scores.size(1), CANONICAL_COUNT_BLOCK))
    workers = min(max_workers, max(1, triton.cdiv(CANONICAL_TARGET_CTAS, rows)))
    _count_ties_before_kernel[(rows, workers)](
        scores,
        row_threshold,
        row_meta,
        rows,
        workers,
        scores.stride(0),
        BLOCK=CANONICAL_COUNT_BLOCK,
        num_warps=8,
    )
    _canonical_fixup_ties_kernel[(rows,)](
        scores,
        out,
        row_threshold,
        row_meta,
        rows,
        scores.stride(0),
        out.stride(0),
        TOPK=topk,
        BLOCK=CANONICAL_BLOCK,
        num_warps=4,
    )


def score_width(max_length: int, topk: int) -> int:
    """Score row pitch: GVR2 reads float4 rows and needs at least top-k columns."""
    return triton.cdiv(max(max_length, topk), 4) * 4


def gvr2_workspace(device: torch.device) -> dict[str, torch.Tensor]:
    """FlashInfer GVR2 scratch shared by serial training-side calls on one device."""
    workspace = _TRAINING_TOPK_WORKSPACE.get(device.index)
    if workspace is None:
        from flashinfer.topk_varlen.kernels.gvr2_topk_host import workspace_bytes

        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Warm batch-invariant DSA before capturing its top-k scratch")
        workspace = {
            "gvr2_workspace": torch.zeros(workspace_bytes(), dtype=torch.uint8, device=device)
        }
        _TRAINING_TOPK_WORKSPACE[device.index] = workspace
    return workspace


def _require_supported(index_query: torch.Tensor, index_key_cache: torch.Tensor, topk: int):
    device = index_query.device
    if not kernels.HAVE_GLUON or torch.cuda.get_device_capability(device) not in ((10, 0), (10, 3)):
        raise ValueError("Batch-invariant DSA requires Gluon on SM100 or SM103.")
    if topk not in SUPPORTED_TOPK:
        raise ValueError(f"Batch-invariant DSA supports top-k {SUPPORTED_TOPK}, got {topk}.")
    if (
        index_query.dtype != torch.bfloat16
        or index_query.dim() != 2
        or index_query.size(1) != 128
        or not index_query.is_contiguous()
    ):
        raise ValueError("Batch-invariant DSA index queries must be contiguous BF16 [rows,128].")
    if (
        index_key_cache.dtype != torch.bfloat16
        or index_key_cache.dim() != 3
        or index_key_cache.size(1) % 128
        or index_key_cache.size(2) != 128
        or not index_key_cache.is_contiguous()
    ):
        raise ValueError(
            "Batch-invariant DSA index keys must be contiguous BF16 [pages,page_size,128] "
            "with pages divisible by 128."
        )


@torch.no_grad()
def route_rows(
    index_query: torch.Tensor,
    index_key_cache: torch.Tensor,
    block_table: torch.Tensor,
    row_requests: torch.Tensor,
    row_lengths: torch.Tensor,
    topk: int,
    width: int,
    workspace: dict[str, torch.Tensor],
) -> torch.Tensor:
    """Each row's canonical top-k positions among its request's keys ``[0, row_lengths[t])``.

    Args:
        index_query: Contiguous BF16 indexer queries ``[rows,128]``.
        index_key_cache: Contiguous BF16 paged indexer keys ``[pages,page_size,128]``.
        block_table: Int32 request-to-page table with compact rows.
        row_requests: Int32 ``[rows]`` block-table row of each row; padding rows have length 0.
        row_lengths: Int32 ``[rows]`` causal key count of each row, at most ``width``.
        topk: Selected keys per row, one of ``SUPPORTED_TOPK``.
        width: Upper bound on the row lengths; fixes the score buffer pitch.
        workspace: FlashInfer GVR2 scratch.

    Returns:
        Int32 ``[rows,topk]`` ascending positions with trailing -1 padding.
    """
    from flashinfer import top_k_varlen
    from triton.experimental.gluon import language as gl
    from triton.experimental.gluon.nvidia.hopper import TensorDescriptor

    _require_supported(index_query, index_key_cache, topk)
    device = index_query.device
    num_rows = index_query.size(0)
    width = score_width(width, topk)
    page_size = index_key_cache.size(1)
    indices = torch.empty(num_rows, topk, dtype=torch.int32, device=device)
    if num_rows == 0:
        return indices
    # Rows are scored and selected in windows so the score buffer stays bounded at long
    # context; the window depends only on the row count and the width (CUDA-graph safe).
    window = max(1, min(num_rows, SCORE_BUFFER_BYTES // (width * torch.float32.itemsize)))
    scores = torch.empty(window, width, dtype=torch.float32, device=device)
    selected = torch.empty(window, topk, dtype=torch.int32, device=device)
    layout = gl.NVMMASharedLayout(
        swizzle_byte_width=128, element_bitwidth=16, rank=2, transposed=False
    )
    key_descriptor = TensorDescriptor.from_tensor(index_key_cache.view(-1, 128), [128, 128], layout)
    with torch.cuda.device(device):
        for start in range(0, num_rows, window):
            stop = min(start + window, num_rows)
            rows = stop - start
            lengths = row_lengths[start:stop]
            query_descriptor = TensorDescriptor.from_tensor(
                index_query[start:stop], [8, 128], layout
            )
            kernels.score_tcgen[(rows, SCORE_WORKERS)](
                query_descriptor,
                key_descriptor,
                block_table,
                lengths,
                row_requests[start:stop],
                scores,
                stride_table=block_table.stride(0),
                WIDTH=width,
                PAGE=page_size,
                WORKERS=SCORE_WORKERS,
                STAGES=SCORE_STAGES,
                num_warps=4,
            )
            top_k_varlen(
                scores[:rows],
                lengths,
                topk,
                backend="gvr_2",
                out_indices=selected[:rows],
                workspace=workspace,
            )
            canonicalize_topk(scores[:rows], lengths, selected[:rows], out=indices[start:stop])
    return indices


def attention_slices(topk: int, head_dim: int) -> int:
    """Partial reductions per row, fixed by the model shape rather than the row count."""
    return topk // kernels.BLOCK_N if topk == 2048 and head_dim == 128 else triton.cdiv(topk, 256)


@torch.no_grad()
def attend_rows(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    block_table: torch.Tensor,
    row_requests: torch.Tensor,
    row_lengths: torch.Tensor,
    topk_indices: torch.Tensor,
    softmax_scale: float,
    *,
    out: torch.Tensor,
) -> None:
    """``dsa_gqa_sparse_attention`` with a fixed slice count, in row windows of bounded scratch."""
    num_rows, num_heads, head_dim = query.shape
    slices = attention_slices(topk_indices.size(1), head_dim)
    row_bytes = slices * num_heads * (value_cache.size(-1) + 2) * torch.float32.itemsize
    window = max(1, min(num_rows, PARTIAL_BUFFER_BYTES // row_bytes))
    for start in range(0, num_rows, window):
        stop = min(start + window, num_rows)
        kernels.dsa_gqa_sparse_attention(
            query[start:stop],
            key_cache,
            value_cache,
            block_table,
            row_requests[start:stop],
            row_lengths[start:stop],
            topk_indices[start:stop],
            softmax_scale,
            out=out[start:stop],
            slices=slices,
        )


@torch.no_grad()
def sparse_attention_rows(
    *,
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    index_query: torch.Tensor,
    index_key_cache: torch.Tensor,
    block_table: torch.Tensor,
    row_requests: torch.Tensor,
    row_lengths: torch.Tensor,
    width: int,
    index_topk: int,
    softmax_scale: float,
    workspace: dict[str, torch.Tensor],
) -> torch.Tensor:
    """Route every row to its canonical top-k and attend over the paged KV cache."""
    block_table = block_table.to(torch.int32).contiguous()
    topk_indices = route_rows(
        index_query.contiguous(),
        index_key_cache,
        block_table,
        row_requests,
        row_lengths,
        index_topk,
        width,
        workspace,
    )
    output = query.new_empty((query.size(0), query.size(1), value_cache.size(-1)))
    attend_rows(
        query,
        key_cache,
        value_cache,
        block_table,
        row_requests,
        row_lengths,
        topk_indices,
        softmax_scale,
        out=output,
    )
    return output


def _training_rows(batch: int, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Batch-major row requests and causal lengths for query rows at global ``positions``."""
    requests = torch.arange(batch, dtype=torch.int32, device=positions.device)
    lengths = (positions.to(torch.int32) + 1).repeat(batch)
    return requests.repeat_interleave(positions.numel()), lengths


@torch.no_grad()
def route_training_tile(
    q_index: torch.Tensor, k_index: torch.Tensor, positions: torch.Tensor, topk: int
) -> torch.Tensor:
    """Canonical top-k for SBHD training rows, through the inference routing kernels.

    Args:
        q_index: BF16 indexer queries ``[rows,batch,1,128]`` at global ``positions``.
        k_index: BF16 indexer keys ``[keys,batch,1,128]`` in global order.
        positions: Integer ``[rows]`` global position of each query row.
        topk: Selected keys per row.

    Returns:
        Int32 ``[batch,rows,topk]`` ascending positions with trailing -1 padding.
    """
    num_keys, batch, _, dim = k_index.shape
    pages = triton.cdiv(num_keys, 128)
    # One 128-key page per block-table entry, as the Gluon scorer's TMA tiles require.
    cache = k_index.new_zeros(batch, pages * 128, dim)
    cache[:, :num_keys] = k_index[:, :, 0].transpose(0, 1)
    block_table = torch.arange(batch * pages, dtype=torch.int32, device=k_index.device)
    requests, lengths = _training_rows(batch, positions)
    rows = q_index[:, :, 0].transpose(0, 1).reshape(-1, dim).contiguous()
    indices = route_rows(
        rows,
        cache.view(batch * pages, 128, dim),
        block_table.view(batch, pages),
        requests,
        lengths,
        topk,
        num_keys,
        gvr2_workspace(k_index.device),
    )
    return indices.view(batch, positions.numel(), topk)


@torch.no_grad()
def attend_training_tile(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    topk_indices: torch.Tensor,
    positions: torch.Tensor,
    softmax_scale: float,
) -> torch.Tensor:
    """Sparse attention for SBHD training rows, through the inference attention kernels.

    Args:
        query: BF16 ``[rows,batch,heads,head_dim]`` at global ``positions``.
        key, value: BF16 ``[keys,batch,groups,dim]`` in global order.
        topk_indices: Int32 ``[batch,rows,topk]`` canonical positions from
            ``route_training_tile``.
        positions: Integer ``[rows]`` global position of each query row.
        softmax_scale: Attention score scale.

    Returns:
        BF16 ``[rows,batch,heads,value_dim]``.
    """
    count, batch, heads, dim = query.shape
    requests, lengths = _training_rows(batch, positions)
    rows = query.transpose(0, 1).reshape(batch * count, heads, dim).contiguous()
    output = value.new_empty(batch * count, heads, value.size(-1))
    # Each sequence is a single page of a strided view; addresses differ from the paged
    # inference cache, the arithmetic does not.
    block_table = torch.arange(batch, dtype=torch.int32, device=query.device).view(batch, 1)
    attend_rows(
        rows,
        key.transpose(0, 1),
        value.transpose(0, 1),
        block_table,
        requests,
        lengths,
        topk_indices.reshape(batch * count, -1),
        softmax_scale,
        out=output,
    )
    return output.view(batch, count, heads, -1).transpose(0, 1)


def training_support(canonical: torch.Tensor, positions: torch.Tensor, width: int) -> torch.Tensor:
    """Canonical indices in the min-memory training layout.

    The min-memory kernels take ``width`` slots per row and mask positions after the query.
    Empty slots point at the last key, which every row but the last masks and the last never
    needs: it has at least ``width`` causal keys.
    """
    support = canonical[..., :width].long()
    return torch.where(support >= 0, support, positions.max().long())


def canonical_from_support(
    support: torch.Tensor, positions: torch.Tensor, topk: int
) -> torch.Tensor:
    """Undo ``training_support``: masked slots become -1 and rows widen back to ``topk``."""
    causal = support <= positions.view(1, -1, 1)
    canonical = torch.where(causal, support, -1).to(torch.int32)
    return torch.nn.functional.pad(canonical, (0, topk - canonical.size(-1)), value=-1)
