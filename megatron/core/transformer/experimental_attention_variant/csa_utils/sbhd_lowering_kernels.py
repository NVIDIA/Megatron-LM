# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Fused Triton lowering of SBHD CSA sparse-attention indices.

The CSA sparse attention in SBHD layout attends, per query row, to a group of
compressed-KV ids picked by the indexer followed by a group of sliding-window
ids. Both groups hold per-sequence LOCAL ids with ``-1`` for invalid slots.
FlashMLA and the cuDNN DSA backward need instead flat row addresses into
``kv.reshape(skv * b, d)`` packed into a valid prefix plus a per-row length.

The eager lowering takes about fourteen launches (offset the compressed ids,
concatenate with the window, globalize, compact). :func:`lower_sbhd_topk`
does it in one launch and returns the same indices and lengths, bit for bit.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
from torch import Tensor

try:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
except ImportError:
    triton = None
    tl = None
    _TRITON_AVAILABLE = False

# One program holds a whole output row in registers.
_MAX_BLOCK_WIDTH = 1 << 16


if _TRITON_AVAILABLE:

    @triton.jit
    def _csa_sbhd_lower_topk_kernel(
        head_ids,
        tail_ids,
        out_ids,
        out_length,
        head_row_valid,
        stride_head_b,
        stride_head_s,
        stride_head_k,
        stride_tail_b,
        stride_tail_s,
        stride_tail_k,
        stride_out_row,
        # Shape scalars stay runtime arguments: ``seqlen`` follows the micro-batch
        # and the widths are already quantized into the block sizes.
        batch_size,
        seqlen,
        head_offset,
        head_width,
        tail_width,
        out_width,
        HAS_HEAD_ROW_VALID: tl.constexpr,
        BLOCK_HEAD: tl.constexpr,
        BLOCK_TAIL: tl.constexpr,
        BLOCK_OUT: tl.constexpr,
    ):
        """Lower one flat SBHD row ``row = s * batch_size + b``.

        Valid ids (``>= 0``) are written in their original order, head group
        first, as ``(id + offset) * batch_size + b`` with ``offset`` equal to
        ``head_offset`` for the head group and 0 for the tail group. The rest
        of the row is ``-1`` and ``out_length[row]`` holds the valid count.
        """
        row = tl.program_id(0).to(tl.int64)
        s = row // batch_size
        b = row % batch_size
        out_row = out_ids + row * stride_out_row

        head_cols = tl.arange(0, BLOCK_HEAD)
        head_mask = head_cols < head_width
        head = tl.load(
            head_ids + b * stride_head_b + s * stride_head_s + head_cols * stride_head_k,
            mask=head_mask,
            other=-1,
        )
        head_valid = head_mask & (head >= 0)
        head_count = head_valid.to(tl.int32)
        # Exclusive prefix sum: the same stable order as a valid-first pack.
        head_pos = tl.cumsum(head_count, axis=0) - head_count
        num_head = tl.sum(head_count, axis=0)
        head_global = ((head + head_offset) * batch_size + b).to(tl.int32)
        tl.store(out_row + head_pos, head_global, mask=head_valid)

        tail_cols = tl.arange(0, BLOCK_TAIL)
        tail_mask = tail_cols < tail_width
        tail = tl.load(
            tail_ids + b * stride_tail_b + s * stride_tail_s + tail_cols * stride_tail_k,
            mask=tail_mask,
            other=-1,
        )
        tail_valid = tail_mask & (tail >= 0)
        tail_count = tail_valid.to(tl.int32)
        tail_pos = num_head + tl.cumsum(tail_count, axis=0) - tail_count
        num_valid = num_head + tl.sum(tail_count, axis=0)
        tail_global = (tail * batch_size + b).to(tl.int32)
        tl.store(out_row + tail_pos, tail_global, mask=tail_valid)

        out_cols = tl.arange(0, BLOCK_OUT)
        padding = tl.full((BLOCK_OUT,), -1, dtype=tl.int32)
        tl.store(out_row + out_cols, padding, mask=(out_cols >= num_valid) & (out_cols < out_width))
        tl.store(out_length + row, num_valid)
        if HAS_HEAD_ROW_VALID:
            tl.store(head_row_valid + b * seqlen + s, num_head > 0)


_INDEX_DTYPES = (torch.int32, torch.int64)


def can_lower_sbhd_topk(head_ids: Tensor, tail_ids: Tensor) -> bool:
    """Whether :func:`lower_sbhd_topk` supports these index groups.

    Both groups must be 3-D ``(b, sq, width)`` int32 / int64 CUDA tensors on the
    same device with matching ``(b, sq)``, and Triton must be importable.
    Callers keep their eager lowering for anything else (CPU, THD, CP).
    """
    if not _TRITON_AVAILABLE:
        return False
    if head_ids.ndim != 3 or tail_ids.ndim != 3:
        return False
    if not head_ids.is_cuda or head_ids.device != tail_ids.device:
        return False
    if head_ids.dtype not in _INDEX_DTYPES or tail_ids.dtype not in _INDEX_DTYPES:
        return False
    if head_ids.shape[:2] != tail_ids.shape[:2]:
        return False
    out_width = head_ids.shape[-1] + tail_ids.shape[-1]
    return 0 < out_width and triton.next_power_of_2(out_width) <= _MAX_BLOCK_WIDTH


def lower_sbhd_topk(
    head_ids: Tensor, tail_ids: Tensor, head_offset: int, return_head_row_valid: bool = False
) -> Tuple[Tensor, Tensor, Optional[Tensor]]:
    """Lower two local SBHD index groups to compact flat-global indices.

    Bitwise equivalent of the eager chain
    ``compact(local_to_global_flat(cat([where(h >= 0, h + head_offset, -1), t])))``
    used by the fused CSA SBHD path, where ``compact`` is the stable valid-first
    pack with ``-1`` tail padding (cuDNN ``compactify``).

    Args:
        head_ids: ``(b, sq, head_width)`` local ids of the first group (the
            indexer's compressed picks), ``-1`` invalid. Any strides.
        tail_ids: ``(b, sq, tail_width)`` local ids of the second group (the
            sliding window), ``-1`` invalid. Any strides, so the cached window
            ids may be passed as a stride-0 batch expansion.
        head_offset: added to every valid head id before globalization (the
            start of the compressed region in ``kv_full``).
        return_head_row_valid: also return ``(b, sq)`` bool, True where the
            head group has at least one valid id. That is the sparse indexer
            loss's row mask, ``(head_ids >= 0).any(-1)``.

    Returns:
        ``(indices (sq*b, head_width + tail_width) int32, length (sq*b,) int32,
        head_row_valid (b, sq) bool or None)`` with rows in SBHD flat order
        ``s * b + batch``.
    """
    if not can_lower_sbhd_topk(head_ids, tail_ids):
        raise ValueError(
            "lower_sbhd_topk needs Triton and 3-D int32/int64 CUDA index groups with "
            f"matching (b, sq); got {tuple(head_ids.shape)} {head_ids.dtype} "
            f"{head_ids.device} and {tuple(tail_ids.shape)} {tail_ids.dtype} {tail_ids.device}"
        )
    b, sq, head_width = head_ids.shape
    tail_width = tail_ids.shape[-1]
    out_width = head_width + tail_width
    rows = sq * b
    device = head_ids.device
    indices = torch.empty((rows, out_width), dtype=torch.int32, device=device)
    length = torch.empty((rows,), dtype=torch.int32, device=device)
    head_row_valid = (
        torch.empty((b, sq), dtype=torch.bool, device=device) if return_head_row_valid else None
    )
    if rows == 0:
        return indices, length, head_row_valid

    block_out = max(16, triton.next_power_of_2(out_width))
    with torch.cuda.device(device):
        _csa_sbhd_lower_topk_kernel[(rows,)](
            head_ids,
            tail_ids,
            indices,
            length,
            head_row_valid if head_row_valid is not None else length,
            head_ids.stride(0),
            head_ids.stride(1),
            head_ids.stride(2),
            tail_ids.stride(0),
            tail_ids.stride(1),
            tail_ids.stride(2),
            indices.stride(0),
            b,
            sq,
            int(head_offset),
            head_width,
            tail_width,
            out_width,
            HAS_HEAD_ROW_VALID=head_row_valid is not None,
            BLOCK_HEAD=max(16, triton.next_power_of_2(max(head_width, 1))),
            BLOCK_TAIL=max(16, triton.next_power_of_2(max(tail_width, 1))),
            BLOCK_OUT=block_out,
            num_warps=8 if block_out >= 1024 else 4,
        )
    return indices, length, head_row_valid


__all__ = ["can_lower_sbhd_topk", "lower_sbhd_topk"]
