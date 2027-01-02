# Copyright (c) 2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Order the 512 block IDs and expand them to cuDNN's causal token indices."""

import torch
from torch import Tensor

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


if triton is not None:

    @triton.jit
    def _expand_kernel(Ids, Positions, Out, first):
        # The last four entries are the current incomplete block, when nonempty.
        q = tl.program_id(0)
        slot = tl.arange(0, 512)
        lane = tl.arange(0, 4)
        ids = tl.load(Ids + q * 512 + slot)
        pos = tl.load(Positions + q)
        row = q + first
        start = row - pos + ids * 4
        index = start[:, None] + lane[None, :]
        valid = ((ids >= 0) & (start >= 0))[:, None] & (index <= row)
        base = Out + q * 2052
        tl.store(base + slot[:, None] * 4 + lane[None, :], tl.where(valid, index, -1))
        tail = row + 1 - ((pos + 1) % 4)
        tl.store(base + 2048 + lane, tl.where((tail >= 0) & (tail + lane <= row), tail + lane, -1))

    @triton.jit
    def _order_kernel(Ids, Out, sentinel):
        off = tl.program_id(0) * 512 + tl.arange(0, 512)
        idx = tl.load(Ids + off)
        # The scorer returns valid IDs below sentinel and unused negative slots.
        ordered = tl.sort(tl.where(idx < 0, sentinel, idx))
        tl.store(Out + off, tl.where(ordered == sentinel, -1, ordered))


def _supported(ids: Tensor) -> bool:
    # One program per query. Keep all offsets, including the four tail slots, in int32.
    return (
        triton is not None
        and ids.is_cuda
        and ids.device.index == torch.cuda.current_device()
        and ids.dtype == torch.int32
        and ids.ndim == 2
        and ids.size(1) == 512
        and ids.is_contiguous()
        and 0 < ids.size(0) * 2052 < 2**31
    )


def order_block_ids(ids: Tensor, sentinel: int) -> Tensor:
    """Sort valid document-local IDs ahead of the -1 slots without a row-sized argsort."""
    if not _supported(ids):
        ordered = ids.masked_fill(ids < 0, sentinel).sort(-1).values
        return ordered.masked_fill_(ordered == sentinel, -1)
    result = torch.empty_like(ids)
    _order_kernel[(ids.size(0),)](ids, result, sentinel, num_warps=1)
    return result


def expand_block_ids(ids: Tensor, positions: Tensor, prefix_end: int) -> Tensor | None:
    """Expand four-token blocks and the causal tail, or request the generic implementation."""
    if not (
        _supported(ids)
        and positions.shape == (ids.size(0),)
        and positions.device == ids.device
        and positions.dtype == torch.int32
        and positions.is_contiguous()
        and ids.size(0) <= prefix_end < 2**31
    ):
        return None
    result = ids.new_empty((ids.size(0), 2052))
    _expand_kernel[(ids.size(0),)](ids, positions, result, prefix_end - ids.size(0), num_warps=4)
    return result
