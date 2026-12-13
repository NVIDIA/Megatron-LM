# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Triton kernels for token permutation and unpermutation in fused MoE.

Includes:
- Token counting per expert
- Expert offset computation (aligned prefix sums)
- Permute tokens into expert-grouped order
- Unpermute expert outputs back to original token order
"""

from typing import Optional
from unittest.mock import MagicMock

import torch

from megatron.core.inference.quantization.mxfp8_quantize import (
    MXFP8_BLOCK_SIZE,
    MXFP8_SCALE_COL_BLOCK,
    MXFP8_SCALE_ROW_BLOCK,
)
from megatron.core.utils import null_decorator

from . import batch_invariant

try:
    import triton
    import triton.language as tl

    HAVE_TRITON = True
except ImportError:
    HAVE_TRITON = False

if not HAVE_TRITON:
    triton = MagicMock()
    triton.jit = null_decorator
    tl = MagicMock()


_NUM_SMS: Optional[int] = None


def _get_num_sms(device: torch.device) -> int:
    global _NUM_SMS
    if _NUM_SMS is None:
        _NUM_SMS = torch.cuda.get_device_properties(device).multi_processor_count
    return _NUM_SMS


def _ceil_div(a, b):
    return (a + b - 1) // b


@triton.jit
def _count_local_tokens_kernel(
    routing_map_ptr,  # [max_tokens, topk] expert assignments
    tokens_per_expert_ptr,  # [num_local_experts] output counters (zeroed by caller)
    valid_tokens_ptr,  # scalar int32 CUDA tensor: number of valid tokens this iteration
    max_tokens,  # routing-map height
    topk,  # number of expert choices per token
    routing_stride_tok,  # stride along token dim of routing_map
    routing_stride_k,  # stride along topk dim of routing_map
    local_expert_start,  # first global expert index owned by this rank
    num_local_experts: tl.constexpr,  # number of experts on this rank
    BLOCK_SIZE: tl.constexpr,  # number of pairs processed per program
):
    """Count tokens routed to experts on this rank, ignoring tokens routed elsewhere.

    Each program processes BLOCK_SIZE (token, topk) pairs. Tokens assigned to
    experts outside [local_expert_start, local_expert_start + num_local_experts)
    or beyond valid_tokens are silently skipped.

    Grid is launched at max size (max_tokens * topk); valid_tokens gates which
    pairs are actually processed — required for CUDA graph compatibility.
    """
    pid = tl.program_id(0)
    valid_tokens = tl.minimum(tl.load(valid_tokens_ptr), max_tokens)
    valid_pairs = valid_tokens.to(tl.int64) * topk
    offsets = pid.to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE).to(tl.int64)
    mask = offsets < valid_pairs
    tok = offsets // topk
    k = offsets % topk
    routing_offsets = tok * routing_stride_tok + k * routing_stride_k
    expert_ids = tl.load(routing_map_ptr + routing_offsets, mask=mask, other=-1)
    local_ids = expert_ids - local_expert_start
    is_local = (local_ids >= 0) & (local_ids < num_local_experts) & mask
    tl.atomic_add(tokens_per_expert_ptr + local_ids, 1, mask=is_local)


@triton.jit
def _count_local_tokens_kernel_persistent(
    routing_map_ptr,  # [max_tokens, topk] expert assignments
    tokens_per_expert_ptr,  # [num_local_experts] output counters (zeroed by caller)
    valid_tokens_ptr,  # scalar int32 CUDA tensor: number of valid tokens this iteration
    max_tokens,  # routing-map height
    topk,  # number of expert choices per token
    routing_stride_tok,  # stride along token dim of routing_map
    routing_stride_k,  # stride along topk dim of routing_map
    local_expert_start,  # first global expert index owned by this rank
    num_local_experts: tl.constexpr,  # number of experts on this rank
    num_sms,  # number of SMs (grid size for persistent kernel)
    BLOCK_SIZE: tl.constexpr,  # number of pairs processed per iteration
):
    """Count tokens routed to local experts using a persistent grid.

    Launches num_sms CTAs. Each CTA loops over its share of BLOCK_SIZE-sized
    chunks, with total work determined device-side from valid_tokens.
    """
    pid = tl.program_id(0)
    valid_tokens = tl.minimum(tl.load(valid_tokens_ptr), max_tokens)
    valid_pairs = valid_tokens.to(tl.int64) * topk

    total_blocks = tl.cdiv(valid_pairs, BLOCK_SIZE)
    blocks_per_cta = tl.cdiv(total_blocks, num_sms)
    block_start = pid * blocks_per_cta

    if block_start < total_blocks:
        block_end = tl.minimum(block_start + blocks_per_cta, total_blocks)

        for block_id in tl.range(block_start, block_end):
            offsets = block_id.to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE).to(tl.int64)
            mask = offsets < valid_pairs
            tok = offsets // topk
            k = offsets % topk
            routing_offsets = tok * routing_stride_tok + k * routing_stride_k
            expert_ids = tl.load(routing_map_ptr + routing_offsets, mask=mask, other=-1)
            local_ids = expert_ids - local_expert_start
            is_local = (local_ids >= 0) & (local_ids < num_local_experts) & mask
            tl.atomic_add(tokens_per_expert_ptr + local_ids, 1, mask=is_local)


def compute_local_tokens_per_expert(
    routing_map: torch.Tensor,
    local_expert_start: int,
    num_local_experts: int,
    valid_tokens: torch.Tensor,
    persistent: bool = False,
    pre_initialized_output_buffer: torch.Tensor | None = None,
) -> torch.Tensor:
    """Count tokens routed to each local expert.

    Args:
        routing_map: [max_tokens, topk] expert assignments. Only the first
            valid_tokens rows are processed; the rest are ignored.
        local_expert_start: first global expert index on this rank.
        num_local_experts: number of experts on this rank.
        valid_tokens: scalar int32 CUDA tensor with the number of valid tokens
            this iteration. Fixed address; value updated each step before graph replay.
        persistent: use persistent-grid kernel variant (fewer CTAs, looped).
        pre_initialized_output_buffer: Optional contiguous int32 output buffer, already zeroed on
            the current stream. The caller must zero it before every invocation or graph replay.
    """
    max_tokens, topk = routing_map.shape
    if pre_initialized_output_buffer is None:
        tokens_per_expert = torch.zeros(
            num_local_experts, dtype=torch.int32, device=routing_map.device
        )
    else:
        assert pre_initialized_output_buffer.shape == (num_local_experts,)
        assert (
            pre_initialized_output_buffer.dtype == torch.int32
            and pre_initialized_output_buffer.device == routing_map.device
        )
        assert pre_initialized_output_buffer.is_contiguous()
        tokens_per_expert = pre_initialized_output_buffer
    if max_tokens == 0 or topk == 0:
        return tokens_per_expert
    routing_stride_tok, routing_stride_k = routing_map.stride()
    BLOCK = 1024
    if persistent:
        num_sms = _get_num_sms(routing_map.device)
        _count_local_tokens_kernel_persistent[(num_sms,)](
            routing_map,
            tokens_per_expert,
            valid_tokens,
            max_tokens,
            topk,
            routing_stride_tok,
            routing_stride_k,
            local_expert_start,
            num_local_experts,
            num_sms,
            BLOCK_SIZE=BLOCK,
        )
    else:
        _count_local_tokens_kernel[(_ceil_div(routing_map.numel(), BLOCK),)](
            routing_map,
            tokens_per_expert,
            valid_tokens,
            max_tokens,
            topk,
            routing_stride_tok,
            routing_stride_k,
            local_expert_start,
            num_local_experts,
            BLOCK_SIZE=BLOCK,
        )
    return tokens_per_expert


@triton.jit
def _prefix_sum_kernel(
    tokens_per_expert_ptr,  # [num_local_experts] raw token counts
    exclusive_offsets_ptr,  # [num_local_experts] output: exclusive prefix sum of aligned counts
    inclusive_offsets_ptr,  # [num_local_experts] output: inclusive prefix sum of aligned counts
    num_local_experts,  # number of experts on this rank
    alignment: tl.constexpr,  # per-expert alignment (counts rounded up to this multiple)
    BLOCK_SIZE: tl.constexpr,  # next_power_of_2(num_local_experts) for tl.cumsum
):
    """Exclusive and inclusive prefix sums of aligned token counts.

    Each expert's token count is rounded up to the nearest multiple of
    `alignment` (experts with 0 tokens stay at 0). The inclusive offsets
    are used as `offs` by grouped_mm / scaled_grouped_mm.
    """
    r = tl.arange(0, BLOCK_SIZE)
    mask = r < num_local_experts
    h = tl.load(tokens_per_expert_ptr + r, mask=mask, other=0)
    # Round up non-zero counts to alignment boundary
    if alignment > 1:
        h = tl.where(h > 0, ((h + alignment - 1) // alignment) * alignment, h)
    inc = tl.cumsum(h, axis=0)
    tl.store(exclusive_offsets_ptr + r, inc - h, mask=mask)
    tl.store(inclusive_offsets_ptr + r, inc, mask=mask)


@triton.jit
def _init_permutation_map_kernel(
    perm_map_ptr,
    n_used_ptr,  # pointer to inclusive_expert_offsets[-1]: total used rows this iteration
    BLOCK_SIZE: tl.constexpr,
):
    """Initialize permutation_map entries to -1 up to n_used rows.

    Grid is launched at max size; entries beyond n_used are left untouched —
    the activation and unpermute kernels are gated by the same n_used pointer
    so they never read those entries.
    """
    pid = tl.program_id(0)
    n_used = tl.load(n_used_ptr)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_used
    tl.store(perm_map_ptr + offsets, tl.full([BLOCK_SIZE], -1, tl.int32), mask=mask)


def init_permutation_map(permutation_map: torch.Tensor, n_used: torch.Tensor) -> None:
    """Fill permutation_map[0:n_used] with -1.

    Args:
        permutation_map: [output_size] int32 buffer (pre-allocated at max size).
        n_used: scalar int32 CUDA tensor = inclusive_expert_offsets[-1].
    """
    output_size = permutation_map.shape[0]
    BLOCK_SIZE = 1024
    _init_permutation_map_kernel[(_ceil_div(output_size, BLOCK_SIZE),)](
        permutation_map, n_used, BLOCK_SIZE=BLOCK_SIZE
    )


def compute_expert_offsets(tokens_per_expert: torch.Tensor, alignment: int = 1) -> tuple:
    """Compute exclusive and inclusive prefix sums of aligned token counts."""
    n = tokens_per_expert.shape[0]
    exclusive_cumsum = torch.empty_like(tokens_per_expert)
    inclusive_cumsum = torch.empty_like(tokens_per_expert)
    _prefix_sum_kernel[(1,)](
        tokens_per_expert,
        exclusive_cumsum,
        inclusive_cumsum,
        n,
        alignment,
        BLOCK_SIZE=triton.next_power_of_2(n),
    )
    return exclusive_cumsum, inclusive_cumsum


# Tiling of the unpermute below. Each program strides over (token tile, column tile)
# pairs of the live tokens, _TOKEN_TILE tokens by up to _COL_TILE columns per tile, so
# the work scales with the live tokens (read on device) while the number of programs is
# capped per SM: enough programs to saturate HBM, but not a worst-case-sized grid of
# empty programs when few tokens are live. The tiles are latency-bound (top-k dependent
# row loads per tile), so the unpermute wants many programs in flight. Batch-invariant
# mode is bound by fp64 throughput instead; one token per tile lets each tile stop at its
# token's last local row.
_TOKEN_TILE = 8
_BI_TOKEN_TILE = 1
_COL_TILE = 256
_UNPERMUTE_PROGRAMS_PER_SM = 16


def _persistent_grid(max_tiles: int, device: torch.device, programs_per_sm: int) -> int:
    """Programs for a persistent tiled kernel over at most ``max_tiles`` tiles."""
    return max(1, min(max_tiles, programs_per_sm * _get_num_sms(device)))


@triton.jit
def _permute_tokens_kernel(
    hidden_ptr,  # [max_tokens, hidden_dim] input hidden states
    probs_ptr,  # [max_tokens, topk] routing probabilities
    routing_map_ptr,  # [max_tokens, topk] expert assignments (global IDs)
    out_hidden_ptr,  # [output_size, hidden_dim] output: permuted hidden states
    out_probs_ptr,  # [output_size] output: permuted probabilities
    out_src_idx_ptr,  # [output_size] output: permutation_map (original token index, -1 for padding)
    inverse_map_ptr,  # [max_tokens, num_local_experts] token/local-expert -> permuted row
    slot_map_ptr,  # [max_tokens, topk] output: permuted row of each (token, slot), -1 if non-local
    counters_ptr,  # [num_local_experts] exclusive offsets, atomically incremented
    valid_tokens_ptr,  # scalar int32 CUDA tensor: number of valid tokens this iteration
    hidden_dim,  # hidden dimension
    max_tokens,  # input buffer height (fixed for CG)
    hidden_stride_tok,  # stride along token dim of hidden_states
    hidden_stride_h,  # stride along hidden dim of hidden_states
    probs_stride_tok,  # stride along token dim of probs
    probs_stride_k,  # stride along topk dim of probs
    routing_stride_tok,  # stride along token dim of routing_map
    routing_stride_k,  # stride along topk dim of routing_map
    topk: tl.constexpr,  # number of expert choices per token
    local_expert_start,  # first global expert index on this rank
    num_local_experts: tl.constexpr,  # number of experts on this rank
    BLOCK_H: tl.constexpr,  # tile size for copying hidden_dim
    NUM_BLOCKS: tl.constexpr,  # grid size (fixed for CG)
    HAS_INVERSE: tl.constexpr,  # whether to write inverse_map_ptr
    HAS_SLOT_MAP: tl.constexpr,  # whether to write slot_map_ptr
):
    """Permute tokens into expert-grouped order.

    Grid: fixed NUM_BLOCKS CTAs, each iterating over multiple (token, topk) pairs.
    valid_tokens gates which pairs are actually processed — required for CUDA graph
    compatibility since the grid size never changes across steps. With HAS_SLOT_MAP, every
    live (token, slot) pair records its permuted row in slot_map, -1 when its expert is
    not local.
    """
    pid = tl.program_id(0)
    valid_tokens = tl.minimum(tl.load(valid_tokens_ptr), max_tokens)
    valid_pairs = valid_tokens.to(tl.int64) * topk
    if pid >= valid_pairs:
        return
    for pair in tl.range(pid.to(tl.int64), valid_pairs, NUM_BLOCKS):
        tok = pair // topk
        if tok < valid_tokens:
            k = pair % topk
            eid = tl.load(routing_map_ptr + tok * routing_stride_tok + k * routing_stride_k)
            lid = eid - local_expert_start
            # Skip tokens routed to non-local experts
            if lid >= 0 and lid < num_local_experts:
                # Atomically claim a position within this expert's aligned block
                pos = tl.atomic_add(counters_ptr + lid, 1)
                # Copy hidden state row
                for h in tl.range(0, hidden_dim, BLOCK_H):
                    o = h + tl.arange(0, BLOCK_H).to(tl.int64)
                    m = o < hidden_dim
                    tl.store(
                        out_hidden_ptr + pos.to(tl.int64) * hidden_dim + o,
                        tl.load(hidden_ptr + tok * hidden_stride_tok + o * hidden_stride_h, mask=m),
                        mask=m,
                    )
                tl.store(
                    out_probs_ptr + pos,
                    tl.load(probs_ptr + tok * probs_stride_tok + k * probs_stride_k),
                )
                # Record source token index for unpermute
                tl.store(out_src_idx_ptr + pos, tok.to(tl.int32))
                if HAS_INVERSE:
                    tl.store(inverse_map_ptr + tok * num_local_experts + lid, pos)
                if HAS_SLOT_MAP:
                    tl.store(slot_map_ptr + pair, pos)
            elif HAS_SLOT_MAP:
                tl.store(slot_map_ptr + pair, -1)


@triton.jit
def _zero_permutation_padding_kernel(
    hidden_ptr,
    permutation_map_ptr,
    n_used_ptr,
    hidden_dim,
    max_rows,
    BLOCK_H: tl.constexpr,
    NUM_BLOCKS: tl.constexpr,
):
    """Zero aligned padding rows without touching the unused buffer suffix."""
    pid = tl.program_id(0)
    n_used = tl.load(n_used_ptr)
    if pid >= n_used:
        return
    for row in tl.range(pid, tl.minimum(n_used, max_rows), NUM_BLOCKS):
        if row < n_used:
            if tl.load(permutation_map_ptr + row) < 0:
                for h in tl.range(0, hidden_dim, BLOCK_H):
                    offsets = h + tl.arange(0, BLOCK_H)
                    mask = offsets < hidden_dim
                    tl.store(hidden_ptr + row.to(tl.int64) * hidden_dim + offsets, 0.0, mask=mask)


def permute_tokens(
    hidden_states: torch.Tensor,
    probs: torch.Tensor,
    routing_map: torch.Tensor,
    local_expert_start: int,
    num_local_experts: int,
    valid_tokens: torch.Tensor,
    alignment: int = 1,
    return_batch_invariant_inverse_map: bool = False,
    row_alignment: int = 1,
    zero_padding: bool = False,
    return_slot_map: bool = False,
) -> tuple:
    """Permute tokens into expert-grouped order.

    Computes token counts, aligned expert offsets, output sizing, and
    permutation in a single call.

    Args:
        hidden_states: [max_tokens, hidden_size] input. Only the first valid_tokens
            rows are valid; the rest are ignored.
        probs: [max_tokens, topk] routing probabilities.
        routing_map: [max_tokens, topk] expert assignments.
        local_expert_start: first global expert index on this rank.
        num_local_experts: number of experts on this rank.
        valid_tokens: scalar int32 CUDA tensor with the number of valid tokens this
            iteration. Fixed address; value updated each step before graph replay.
        alignment: per-expert token alignment (default 1).
        return_batch_invariant_inverse_map: if True, also return the [max_tokens,
            num_local_experts] map of each (token, local expert) to its permuted row
            (-1 if none), read by ``moe_ep_invariant_combine``.
        row_alignment: alignment for the fixed output-buffer row count (default 1).
        zero_padding: explicitly zero alignment-padding rows inside the used prefix.
            Rows beyond the used prefix remain undefined. This is required by grouped
            GEMM backends that consume padding values rather than masking them.
        return_slot_map: if True, also return the [max_tokens, topk] map of each
            (token, slot) to its permuted row (-1 if the expert is not local), read by
            unpermute_tokens.

    Returns:
        By default, returns the original 4-tuple:
        (permuted_hidden, permuted_probs, permutation_map, inclusive_offsets).
        If return_batch_invariant_inverse_map=True, appends the inverse map; if
        return_slot_map=True, appends the slot map after it.
        - permuted_hidden: [output_size, hidden_size]
        - permuted_probs: [output_size]
        - permutation_map: [output_size] int32, maps each permuted row back to
          its original token index. Used by activation kernels to skip padding rows (-1).
        - inclusive_offsets: [num_local_experts] int32 cumulative offsets for grouped_mm
        - inverse map: [max_tokens, num_local_experts] int32 map from token/local-expert
          to permuted row, only present when requested.
        - slot map: [max_tokens, topk] int32 permuted row of each (token, slot), -1 when
          the slot's expert is not local, only present when requested. Rows at or beyond
          valid_tokens are undefined.
    """
    max_tokens, hidden_dim = hidden_states.shape
    topk = probs.shape[1]

    # Count how many (token, topk) pairs are routed to each local expert.
    # Non-local experts and rows beyond valid_tokens are ignored.
    tokens_per_expert = compute_local_tokens_per_expert(
        routing_map, local_expert_start, num_local_experts, valid_tokens
    )

    # exclusive_expert_offsets[i] = start of expert i's block in the padded output.
    #   Used as the initial counter for atomic position assignment in the permute kernel.
    # inclusive_expert_offsets[i] = end of expert i's block (= start of expert i+1).
    #   Passed as `offs` to grouped_mm / scaled_grouped_mm to delimit expert boundaries.
    exclusive_expert_offsets, inclusive_expert_offsets = compute_expert_offsets(
        tokens_per_expert, alignment=alignment
    )
    # Output sized at max to keep allocations fixed across steps (CUDA graph compatible).
    unaligned_output_size = (
        max_tokens * min(topk, num_local_experts) + alignment * num_local_experts
    )
    output_size = _ceil_div(unaligned_output_size, row_alignment) * row_alignment

    permuted_hidden = torch.empty(
        output_size, hidden_dim, dtype=hidden_states.dtype, device=hidden_states.device
    )
    permuted_probs = torch.empty(output_size, dtype=probs.dtype, device=probs.device)
    permutation_map = torch.empty(output_size, dtype=torch.int32, device=probs.device)
    batch_invariant_inverse_map = None
    if return_batch_invariant_inverse_map:
        batch_invariant_inverse_map = torch.full(
            (max_tokens, num_local_experts), -1, dtype=torch.int32, device=probs.device
        )
    slot_map = None
    if return_slot_map:
        slot_map = torch.empty(max_tokens, topk, dtype=torch.int32, device=probs.device)
    # Only initialize [0, n_used) to -1; the activation kernels are gated by the same
    # inclusive_expert_offsets[-1] pointer so they never read beyond n_used.
    init_permutation_map(permutation_map, inclusive_expert_offsets[-1:])
    BLOCK_H = min(triton.next_power_of_2(hidden_dim), 1024)
    max_pairs = max_tokens * topk
    NUM_BLOCKS = min(max_pairs, 512)
    # The inverse-map and slot-map pointers are unused when HAS_INVERSE / HAS_SLOT_MAP is
    # False. Reuse an existing int32 device tensor instead of allocating a dummy buffer
    # for those kernel variants.
    inverse_map_ptr = (
        batch_invariant_inverse_map if batch_invariant_inverse_map is not None else permutation_map
    )
    slot_map_ptr = slot_map if slot_map is not None else permutation_map
    if NUM_BLOCKS > 0:
        _permute_tokens_kernel[(NUM_BLOCKS,)](
            hidden_states,
            probs,
            routing_map,
            permuted_hidden,
            permuted_probs,
            permutation_map,
            inverse_map_ptr,
            slot_map_ptr,
            exclusive_expert_offsets,
            valid_tokens,
            hidden_dim,
            max_tokens,
            hidden_states.stride(0),
            hidden_states.stride(1),
            probs.stride(0),
            probs.stride(1),
            routing_map.stride(0),
            routing_map.stride(1),
            topk,
            local_expert_start,
            num_local_experts,
            BLOCK_H=BLOCK_H,
            NUM_BLOCKS=NUM_BLOCKS,
            HAS_INVERSE=batch_invariant_inverse_map is not None,
            HAS_SLOT_MAP=slot_map is not None,
        )
    if zero_padding:
        zero_blocks = min(output_size, 512)
        _zero_permutation_padding_kernel[(zero_blocks,)](
            permuted_hidden,
            permutation_map,
            inclusive_expert_offsets[-1:],
            hidden_dim,
            output_size,
            BLOCK_H=BLOCK_H,
            NUM_BLOCKS=zero_blocks,
        )
    result = [permuted_hidden, permuted_probs, permutation_map, inclusive_expert_offsets]
    if return_batch_invariant_inverse_map:
        result.append(batch_invariant_inverse_map)
    if return_slot_map:
        result.append(slot_map)
    return tuple(result)


@triton.jit
def _unpermute_tokens_kernel(
    expert_out_ptr,  # [output_size, hidden_dim] expert outputs in permuted order
    probs_ptr,  # [output_size] fp32 routing probabilities (permuted); unused if BATCH_INVARIANT
    slot_map_ptr,  # [max_tokens, topk] permuted row of each (token, slot), -1 if non-local
    output_ptr,  # [max_tokens, hidden_dim] output buffer
    valid_tokens_ptr,  # scalar int32 CUDA tensor: number of valid tokens
    hidden_dim,  # hidden dimension
    num_tokens,  # slot-map height and output capacity
    n_col_tiles,  # cdiv(hidden_dim, BLOCK_H)
    expert_stride_row,  # stride along row dim of expert_output
    expert_stride_h,  # stride along hidden dim of expert_output
    probs_stride,  # stride of 1-D permuted_probs
    slot_stride_tok,  # stride along token dim of slot_map
    slot_stride_k,  # stride along topk dim of slot_map
    out_stride_tok,  # stride along token dim of output
    out_stride_h,  # stride along hidden dim of output
    topk: tl.constexpr,
    TOPK_POW2: tl.constexpr,  # next power of two >= topk
    BLOCK_T: tl.constexpr,  # tokens per tile
    BLOCK_H: tl.constexpr,  # hidden columns per tile
    NUM_PROGRAMS: tl.constexpr,  # grid size (fixed for CG)
    BATCH_INVARIANT: tl.constexpr,  # fp64 sum in expert order without probs, see below
):
    """Gather each token's local expert outputs, summing over its top-k slots.

    Grid: NUM_PROGRAMS persistent programs striding over the (token tile, column tile)
    pairs of the live tokens, whose count is read on device, so the grid is CUDA-graph
    safe. Every row below valid_tokens is written, including zeros for tokens without a
    local expert, so no zeroing pass is needed. A token's sum reads only its own rows in
    an order fixed by its routing, so the result is deterministic and unaffected by the
    other tokens.

    The two modes differ only in the accumulation:
    - default: prob * row in fp32, in slot order.
    - BATCH_INVARIANT: the rows (probs were applied before FC2) in fp64, rounded once to
      fp32, as training's batch-invariant unpermute does; an fp32 accumulator drops small
      contributions next to a large one. Rows are added in increasing local expert id:
      the permuted buffer is expert-grouped, so that is a token's rows in ascending order.
    """
    valid_tokens = tl.minimum(tl.load(valid_tokens_ptr), num_tokens)
    num_tiles = tl.cdiv(valid_tokens, BLOCK_T) * n_col_tiles
    for tile in tl.range(tl.program_id(0), num_tiles, NUM_PROGRAMS):
        toks = (tile // n_col_tiles) * BLOCK_T + tl.arange(0, BLOCK_T)
        cols = (tile % n_col_tiles) * BLOCK_H + tl.arange(0, BLOCK_H)
        tok_mask = toks < valid_tokens
        col_mask = cols < hidden_dim
        toks_i64 = toks.to(tl.int64)
        cols_i64 = cols.to(tl.int64)
        if BATCH_INVARIANT:
            slots = tl.arange(0, TOPK_POW2)
            rows = tl.load(
                slot_map_ptr
                + toks_i64[:, None] * slot_stride_tok
                + slots.to(tl.int64)[None, :] * slot_stride_k,
                mask=tok_mask[:, None] & (slots[None, :] < topk),
                other=-1,
            )
            acc64 = tl.zeros([BLOCK_T, BLOCK_H], dtype=tl.float64)
            pos = tl.full([BLOCK_T], -1, tl.int32)
            # fp64 adds are the cost here, so loop only as far as the tile's rows go.
            for _ in tl.range(0, tl.max(tl.sum((rows >= 0).to(tl.int32), axis=1), axis=0)):
                # The token's next row above the previous one; INT32_MAX once it has no more.
                pos = tl.min(tl.where(rows > pos[:, None], rows, 2147483647), axis=1)
                v = tl.load(
                    expert_out_ptr
                    + pos.to(tl.int64)[:, None] * expert_stride_row
                    + cols_i64[None, :] * expert_stride_h,
                    mask=(pos != 2147483647)[:, None] & col_mask[None, :],
                    other=0.0,
                )
                acc64 += v.to(tl.float64)
            acc = acc64.to(tl.float32)
        else:
            acc = tl.zeros([BLOCK_T, BLOCK_H], dtype=tl.float32)
            for k in tl.static_range(topk):
                pos = tl.load(
                    slot_map_ptr + toks_i64 * slot_stride_tok + k * slot_stride_k,
                    mask=tok_mask,
                    other=-1,
                )
                live = tok_mask & (pos >= 0)
                prob = tl.load(probs_ptr + pos.to(tl.int64) * probs_stride, mask=live, other=0.0)
                v = tl.load(
                    expert_out_ptr
                    + pos.to(tl.int64)[:, None] * expert_stride_row
                    + cols_i64[None, :] * expert_stride_h,
                    mask=live[:, None] & col_mask[None, :],
                    other=0.0,
                )
                acc += v.to(tl.float32) * prob[:, None]
        tl.store(
            output_ptr + toks_i64[:, None] * out_stride_tok + cols_i64[None, :] * out_stride_h,
            acc,
            mask=tok_mask[:, None] & col_mask[None, :],
        )


def unpermute_tokens(
    expert_output: torch.Tensor,
    permuted_probs: Optional[torch.Tensor],
    slot_map: torch.Tensor,
    valid_tokens: torch.Tensor,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Unpermute expert outputs back to original token order.

    Each token gathers its local expert rows through ``slot_map`` and sums them, so the
    result is deterministic. Returns fp32 output. By default the sum is
    ``prob * row`` in fp32 in top-k slot order. In batch-invariant mode the same kernel
    sums the rows in fp64 in local-expert order and rounds once to fp32, matching
    training's batch-invariant unpermute bit for bit.

    Args:
        expert_output: [output_size, hidden_dim] expert outputs in permuted order.
        permuted_probs: [output_size] fp32 routing probabilities, or None in
            batch-invariant mode, which applies them before FC2.
        slot_map: [num_tokens, topk] int32 permuted row of each (token, slot), -1 when the
            slot's expert is not local (from ``permute_tokens(..., return_slot_map=True)``).
        valid_tokens: scalar int32 CUDA tensor = number of valid input tokens.
            Writes up to the slot-map height and leaves rows past the live count untouched.
        out: optional pre-allocated [num_tokens, hidden_dim] fp32 output buffer.
            Pass a symmetric memory tensor to write directly into it, avoiding
            a separate copy before RSV. If None, a local buffer is allocated.
    """
    hidden_dim = expert_output.shape[1]
    batch_invariant_mode = batch_invariant.enabled()

    if batch_invariant_mode:
        assert permuted_probs is None, "batch-invariant mode applies the probs before FC2"
    else:
        assert (
            permuted_probs is not None and permuted_probs.dtype == torch.float32
        ), "permuted_probs must be fp32"
    assert slot_map.dtype == torch.int32
    num_tokens, topk = slot_map.shape
    if out is None:
        out = torch.empty(num_tokens, hidden_dim, dtype=torch.float32, device=expert_output.device)
    if num_tokens == 0 or hidden_dim == 0:
        return out
    token_tile = _BI_TOKEN_TILE if batch_invariant_mode else _TOKEN_TILE
    BLOCK_H = min(triton.next_power_of_2(hidden_dim), _COL_TILE)
    n_col_tiles = _ceil_div(hidden_dim, BLOCK_H)
    num_programs = _persistent_grid(
        _ceil_div(num_tokens, token_tile) * n_col_tiles, out.device, _UNPERMUTE_PROGRAMS_PER_SM
    )
    probs_stride = 1 if batch_invariant_mode else permuted_probs.stride(0)
    _unpermute_tokens_kernel[(num_programs,)](
        expert_output,
        slot_map if batch_invariant_mode else permuted_probs,  # probs unused if batch-invariant
        slot_map,
        out,
        valid_tokens,
        hidden_dim,
        num_tokens,
        n_col_tiles,
        expert_output.stride(0),
        expert_output.stride(1),
        probs_stride,
        slot_map.stride(0),
        slot_map.stride(1),
        out.stride(0),
        out.stride(1),
        topk=topk,
        TOPK_POW2=triton.next_power_of_2(topk),
        BLOCK_T=token_tile,
        BLOCK_H=BLOCK_H,
        NUM_PROGRAMS=num_programs,
        BATCH_INVARIANT=batch_invariant_mode,
    )
    return out


@triton.jit
def _permute_quantize_mxfp8_kernel(
    hidden_ptr,
    probs_ptr,
    routing_map_ptr,
    out_fp8_ptr,
    out_scale_ptr,
    out_probs_ptr,
    out_src_idx_ptr,
    inverse_map_ptr,
    slot_map_ptr,  # [max_tokens, topk] permuted row of each (token, slot), -1 if non-local
    counters_ptr,
    valid_tokens_ptr,  # scalar int32 CUDA tensor: number of valid tokens this iteration
    K,
    n_col_blocks,
    max_tokens,  # input buffer height (fixed for CG)
    hidden_stride_tok,  # stride along token dim of hidden_states
    hidden_stride_k,  # stride along hidden dim of hidden_states
    probs_stride_tok,  # stride along token dim of probs
    probs_stride_k,  # stride along topk dim of probs
    routing_stride_tok,  # stride along token dim of routing_map
    routing_stride_k,  # stride along topk dim of routing_map
    topk: tl.constexpr,
    local_expert_start,
    num_local_experts: tl.constexpr,
    REAL_GROUPS: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_GROUPS: tl.constexpr,
    NUM_BLOCKS: tl.constexpr,  # grid size (fixed for CG)
    HAS_INVERSE: tl.constexpr,
    HAS_SLOT_MAP: tl.constexpr,
):
    """Fused permute + MXFP8 quantize + swizzle in one kernel.

    Grid: fixed NUM_BLOCKS CTAs, each iterating over multiple (token, topk) pairs.
    valid_tokens gates which pairs are actually processed — required for CUDA graph
    compatibility since the grid size never changes across steps. The slot map is
    recorded as in _permute_tokens_kernel.
    """
    pid = tl.program_id(0)
    valid_tokens = tl.minimum(tl.load(valid_tokens_ptr), max_tokens)
    valid_pairs = valid_tokens.to(tl.int64) * topk
    if pid >= valid_pairs:
        return

    for pair in tl.range(pid.to(tl.int64), valid_pairs, NUM_BLOCKS):
        tok = pair // topk
        if tok < valid_tokens:
            k = pair % topk
            eid = tl.load(routing_map_ptr + tok * routing_stride_tok + k * routing_stride_k)
            lid = eid - local_expert_start
            if lid >= 0 and lid < num_local_experts:
                pos = tl.atomic_add(counters_ptr + lid, 1)

                # Load full row from source token
                offs = tl.arange(0, BLOCK_K).to(tl.int64)
                mask = offs < K
                x = tl.load(
                    hidden_ptr + tok * hidden_stride_tok + offs * hidden_stride_k,
                    mask=mask,
                    other=0.0,
                ).to(tl.float32)

                # Per-group-of-32 quantization
                x_grouped = tl.reshape(x, [BLOCK_GROUPS, 32])
                abs_grouped = tl.abs(x_grouped)
                max_vals = tl.max(abs_grouped, axis=1)

                dequant_scale = max_vals / 448.0
                dequant_exp = (dequant_scale.to(tl.uint32, bitcast=True) + 0x007FFFFF) & 0x7F800000
                dequant_rounded = dequant_exp.to(tl.float32, bitcast=True)
                quant_scale = tl.where(dequant_rounded == 0, 0.0, 1.0 / dequant_rounded)

                quantized = x_grouped * quant_scale[:, None]
                quantized_flat = tl.reshape(quantized, [BLOCK_K])
                out_fp8 = quantized_flat.to(tl.float8e4nv)

                # Store FP8 data at permuted position
                tl.store(out_fp8_ptr + pos.to(tl.int64) * K + offs, out_fp8, mask=mask)

                # Store swizzled scales at permuted position
                scale_exp = (dequant_exp >> 23).to(tl.uint8)
                col_offs = tl.arange(0, BLOCK_GROUPS)
                col_mask = col_offs < REAL_GROUPS

                macro_row_block = pos.to(tl.int64) // 128
                macro_col_block = col_offs // 4
                local_row = pos % 128
                local_col = col_offs % 4
                group = local_row // 32
                sub_row = local_row % 32
                tile_idx = macro_row_block * n_col_blocks + macro_col_block
                swizzled_offs = tile_idx * 512 + sub_row * 16 + group * 4 + local_col

                tl.store(out_scale_ptr + swizzled_offs, scale_exp, mask=col_mask)

                # Store prob and source index
                tl.store(
                    out_probs_ptr + pos,
                    tl.load(probs_ptr + tok * probs_stride_tok + k * probs_stride_k),
                )
                tl.store(out_src_idx_ptr + pos, tok.to(tl.int32))
                if HAS_INVERSE:
                    tl.store(inverse_map_ptr + tok * num_local_experts + lid, pos)
                if HAS_SLOT_MAP:
                    tl.store(slot_map_ptr + pair, pos)
            elif HAS_SLOT_MAP:
                tl.store(slot_map_ptr + pair, -1)


def permute_and_quantize_mxfp8(
    hidden_states: torch.Tensor,
    probs: torch.Tensor,
    routing_map: torch.Tensor,
    local_expert_start: int,
    num_local_experts: int,
    valid_tokens: torch.Tensor,
    alignment: int = 128,
    return_batch_invariant_inverse_map: bool = False,
    zero_padding: bool = False,
    return_slot_map: bool = False,
) -> tuple:
    """Fused permute + MXFP8 quantize + swizzle.

    Self-contained API matching permute_tokens: computes token counts, aligned
    expert offsets, output sizing, permutation, and MXFP8 quantization in a
    single kernel launch.

    Args:
        hidden_states: [max_tokens, hidden_size] BF16 input. Only the first
            valid_tokens rows are valid; the rest are ignored.
        probs: [max_tokens, topk] routing probabilities.
        routing_map: [max_tokens, topk] expert assignments.
        local_expert_start: first global expert index on this rank.
        num_local_experts: number of experts on this rank.
        valid_tokens: scalar int32 CUDA tensor with the number of valid tokens this
            iteration. Fixed address; value updated each step before graph replay.
        alignment: per-expert token alignment (default 128, required for MXFP8 swizzle).
        return_batch_invariant_inverse_map: if True, append the inverse map read by
            ``moe_ep_invariant_combine`` to the returned tuple (see permute_tokens).
        zero_padding: initialize alignment-padding rows to MXFP8 zero. This is required
            by grouped GEMM backends that consume padding values rather than masking them.
        return_slot_map: if True, also return the [max_tokens, topk] slot map used by
            unpermute_tokens (see permute_tokens).

    Returns:
        By default, returns the original 4-tuple:
        (permuted_mxfp8, permuted_probs, permutation_map, inclusive_offsets).
        If return_batch_invariant_inverse_map=True, appends the inverse map; if
        return_slot_map=True, appends the slot map after it.
        - permuted_mxfp8: MXFP8Tensor with .data [output_size, K] and .scale (swizzled)
        - permuted_probs: [output_size] routing probs
        - permutation_map: [output_size] int32, original token index or -1 for padding
        - inclusive_offsets: [num_local_experts] int32 cumulative offsets for scaled_grouped_mm
        - inverse map: [max_tokens, num_local_experts] int32 map from token/local-expert
          to permuted row, only present when requested.
        - slot map: as in permute_tokens, only present when requested.
    """
    from megatron.core.inference.quantization.mxfp8_tensor import MXFP8Tensor

    max_tokens, K = hidden_states.shape
    topk = probs.shape[1]
    assert K % MXFP8_BLOCK_SIZE == 0

    # Count how many (token, topk) pairs are routed to each local expert.
    # Rows beyond valid_tokens are ignored.
    tokens_per_expert = compute_local_tokens_per_expert(
        routing_map, local_expert_start, num_local_experts, valid_tokens
    )

    # exclusive_expert_offsets[i] = start of expert i's block in the padded output.
    # inclusive_expert_offsets[i] = end of expert i's block (= start of expert i+1).
    exclusive_expert_offsets, inclusive_expert_offsets = compute_expert_offsets(
        tokens_per_expert, alignment=alignment
    )
    # Output sized at max to keep allocations fixed across steps (CUDA graph compatible).
    unaligned_output_size = (
        max_tokens * min(topk, num_local_experts) + alignment * num_local_experts
    )
    # Keep data rows consistent with the swizzled scale layout's fixed row block.
    output_size = _ceil_div(unaligned_output_size, MXFP8_SCALE_ROW_BLOCK) * MXFP8_SCALE_ROW_BLOCK

    scale_cols = K // MXFP8_BLOCK_SIZE
    n_row_blocks = _ceil_div(output_size, MXFP8_SCALE_ROW_BLOCK)
    n_col_blocks = _ceil_div(scale_cols, MXFP8_SCALE_COL_BLOCK)
    total_scale_bytes = n_row_blocks * n_col_blocks * MXFP8_SCALE_ROW_BLOCK * MXFP8_SCALE_COL_BLOCK

    # Only rows [0, n_used) are read by the grouped GEMMs. With zero_padding, the
    # alignment-padding rows among them are zeroed after the permute (below) instead of
    # memsetting the whole worst-case buffer every step.
    out_fp8 = torch.empty(output_size, K, dtype=torch.float8_e4m3fn, device=hidden_states.device)
    out_scale = torch.zeros(total_scale_bytes, dtype=torch.uint8, device=hidden_states.device)
    permuted_probs = torch.empty(output_size, dtype=probs.dtype, device=probs.device)
    permutation_map = torch.empty(output_size, dtype=torch.int32, device=probs.device)
    batch_invariant_inverse_map = None
    if return_batch_invariant_inverse_map:
        batch_invariant_inverse_map = torch.full(
            (max_tokens, num_local_experts), -1, dtype=torch.int32, device=probs.device
        )
    slot_map = None
    if return_slot_map:
        slot_map = torch.empty(max_tokens, topk, dtype=torch.int32, device=probs.device)
    init_permutation_map(permutation_map, inclusive_expert_offsets[-1:])

    BLOCK_K = triton.next_power_of_2(K)
    BLOCK_GROUPS = BLOCK_K // MXFP8_BLOCK_SIZE
    max_pairs = max_tokens * topk
    NUM_BLOCKS = min(max_pairs, 512)
    inverse_map_ptr = (
        batch_invariant_inverse_map if batch_invariant_inverse_map is not None else permutation_map
    )
    slot_map_ptr = slot_map if slot_map is not None else permutation_map
    if NUM_BLOCKS > 0:
        _permute_quantize_mxfp8_kernel[(NUM_BLOCKS,)](
            hidden_states,
            probs,
            routing_map,
            out_fp8,
            out_scale,
            permuted_probs,
            permutation_map,
            inverse_map_ptr,
            slot_map_ptr,
            exclusive_expert_offsets,
            valid_tokens,
            K,
            n_col_blocks,
            max_tokens,
            hidden_states.stride(0),
            hidden_states.stride(1),
            probs.stride(0),
            probs.stride(1),
            routing_map.stride(0),
            routing_map.stride(1),
            topk,
            local_expert_start,
            num_local_experts,
            REAL_GROUPS=scale_cols,
            BLOCK_K=BLOCK_K,
            BLOCK_GROUPS=BLOCK_GROUPS,
            NUM_BLOCKS=NUM_BLOCKS,
            HAS_INVERSE=batch_invariant_inverse_map is not None,
            HAS_SLOT_MAP=slot_map is not None,
        )
    if zero_padding:
        # MXFP8 zero is the all-zero byte; padding rows keep their zero scales.
        zero_blocks = min(output_size, 512)
        _zero_permutation_padding_kernel[(zero_blocks,)](
            out_fp8.view(torch.uint8),
            permutation_map,
            inclusive_expert_offsets[-1:],
            K,
            output_size,
            BLOCK_H=min(triton.next_power_of_2(K), 1024),
            NUM_BLOCKS=zero_blocks,
        )

    permuted_mxfp8 = MXFP8Tensor(
        data=out_fp8,
        scale=out_scale.view(torch.float8_e8m0fnu),
        dtype=hidden_states.dtype,
        backend="triton",
    )
    result = [permuted_mxfp8, permuted_probs, permutation_map, inclusive_expert_offsets]
    if return_batch_invariant_inverse_map:
        result.append(batch_invariant_inverse_map)
    if return_slot_map:
        result.append(slot_map)
    return tuple(result)
