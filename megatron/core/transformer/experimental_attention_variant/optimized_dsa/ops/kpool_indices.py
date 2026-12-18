# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Source https://github.com/inclusionAI/megatron-lm/commit/ff74d2a351b1ba02b7144eea28ce92e48d26d5fb
# BSD-3-Clause, see LICENSE.
"""Prepare FlashMLA indices for packed causal self-attention with four-token pools."""

import torch
import triton
import triton.language as tl


@triton.jit
def _prepare_pool_indices(IDS, OUT, LENGTH, pools: tl.constexpr):
    row = tl.program_id(0)
    core_width: tl.constexpr = pools * 4
    base = row * (core_width + 3)
    pool = tl.arange(0, pools)
    first = tl.load(IDS + base + 4 * pool)
    valid = first >= 0
    core_length = 4 * tl.sum(valid.to(tl.int32), 0)
    ordered = tl.sort(tl.where(valid, first, 2147483647), descending=False)

    # Complete pools are disjoint. The incomplete causal pool follows all of
    # them, even when CP reorders query rows or the document starts off-grid.
    lane = tl.arange(0, 4)
    tail = tl.load(IDS + base + core_width + lane, lane < 3, other=-1)
    length = core_length + tl.sum((tail >= 0).to(tl.int32), 0)
    tail_start = tl.load(IDS + base + core_width)
    index = 4 * pool[:, None] + lane[None, :]
    core = ordered[:, None] + lane[None, :]
    token = tl.where(index < core_length, core, tail_start + index - core_length)
    tl.store(OUT + base + index, tl.where(index < length, token, -1))
    suffix = core_width + lane
    suffix_token = tl.where(suffix < length, tail_start + suffix - core_length, -1)
    tl.store(OUT + base + suffix, suffix_token, lane < 3)
    tl.store(LENGTH + row, length)


def prepare_pool_indices(indices):
    """Canonicalize contiguous int32 rows of 512 complete pools plus up to three tail tokens."""
    output = torch.empty_like(indices)
    lengths = indices.new_empty(indices.shape[:-1])
    _prepare_pool_indices[(lengths.numel(),)](indices, output, lengths, 512, num_warps=4)
    return output, lengths
