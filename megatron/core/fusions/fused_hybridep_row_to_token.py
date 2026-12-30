# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

from unittest.mock import MagicMock

import torch
from packaging import version

from megatron.core.utils import null_decorator

try:
    import triton
    import triton.language as tl

    if version.parse(triton.__version__) < version.parse("3.4.0") and not torch.cuda.is_available():
        HAVE_TRITON = False
    else:
        HAVE_TRITON = tl.constexpr(version.parse(triton.__version__) >= version.parse("2.0.0"))
except ImportError:
    HAVE_TRITON = False

if not HAVE_TRITON:
    triton = MagicMock()
    triton.jit = null_decorator
    tl = MagicMock()


@triton.jit
def _row_to_token_kernel(
    sparse_to_dense_ptr,
    sparse_to_dense_stride,
    dense_to_expert_ptr,
    probs_ptr,
    row_to_token_ptr,
    permuted_probs_ptr,
    num_tokens,
    num_rows,
    NUM_EXPERTS: tl.constexpr,
    NUM_EXPERTS_P2: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    '''
    One program per BLOCK_T tokens: token t is dense row d = sparse_to_dense[t] and, for every local
    expert e with dense_to_expert[d, e] = p in [0, num_rows), row p of the permutation holds token t
    with weight probs[t, e]. HybridEP gives every routed (token, expert) pair its own row, so the
    scattered stores never collide.
    '''
    pid = tl.program_id(0)
    t = pid * BLOCK_T + tl.arange(0, BLOCK_T)
    t_mask = t < num_tokens
    dense_row = tl.load(
        sparse_to_dense_ptr + t.to(tl.int64) * sparse_to_dense_stride, mask=t_mask, other=-1
    )
    e = tl.arange(0, NUM_EXPERTS_P2)
    mask = (t_mask & (dense_row >= 0))[:, None] & (e < NUM_EXPERTS)[None, :]
    dest = tl.load(
        dense_to_expert_ptr + dense_row.to(tl.int64)[:, None] * NUM_EXPERTS + e[None, :],
        mask=mask,
        other=-1,
    )
    mask = mask & (dest >= 0) & (dest < num_rows)
    dest = tl.where(mask, dest, 0).to(tl.int64)
    tokens = tl.broadcast_to(t[:, None], (BLOCK_T, NUM_EXPERTS_P2)).to(tl.int32)
    tl.store(row_to_token_ptr + dest, tokens, mask=mask)
    probs = tl.load(
        probs_ptr + t.to(tl.int64)[:, None] * NUM_EXPERTS + e[None, :], mask=mask, other=0.0
    )
    tl.store(permuted_probs_ptr + dest, probs, mask=mask)


def _row_to_token_torch(sparse_to_dense_map, dense_to_expert_map, probs, num_tokens, num_rows):
    '''Reference implementation of hybridep_local_row_to_token (and the fallback without Triton).'''
    dense_row = sparse_to_dense_map[:num_tokens, 0].long()
    dest = dense_to_expert_map.index_select(0, dense_row.clamp(min=0)).long()
    routed = (dense_row >= 0).unsqueeze(1) & (dest >= 0) & (dest < num_rows)
    # Unrouted entries go to distinct dump slots past the end, so the scatter has unique indices.
    dump = num_rows + torch.arange(dest.numel(), device=dest.device).view_as(dest)
    dest = torch.where(routed, dest, dump).view(-1)
    tokens = torch.arange(num_tokens, device=dest.device, dtype=torch.int32)
    tokens = tokens.unsqueeze(1).expand(-1, dense_to_expert_map.size(1)).reshape(-1)
    num_slots = num_rows + dest.numel()
    row_to_token = torch.full((num_slots,), -1, dtype=torch.int32, device=dest.device)
    row_to_token = row_to_token.scatter_(0, dest, tokens)[:num_rows]
    permuted_probs = torch.zeros(num_slots, dtype=torch.float32, device=dest.device)
    permuted_probs = permuted_probs.scatter_(0, dest, probs[:num_tokens].reshape(-1))[:num_rows]
    return row_to_token, permuted_probs


def hybridep_local_row_to_token(
    sparse_to_dense_map: torch.Tensor,
    dense_to_expert_map: torch.Tensor,
    probs: torch.Tensor,
    num_tokens: int,
    num_rows: int,
):
    '''
    Invert the handle of a single-rank (EP=1) HybridEP dispatch.

    Args:
        sparse_to_dense_map (torch.Tensor): [num_token_slots, 1] int32, dense row of every token
            (-1: routed to no expert).
        dense_to_expert_map (torch.Tensor): [num_token_slots, num_local_experts] int32, permuted row
            of every (dense row, local expert) pair (-1: not routed there, or dropped over budget).
        probs (torch.Tensor): [num_tokens, num_local_experts] float32 routing weights.
        num_tokens (int): Number of valid tokens.
        num_rows (int): Number of permuted rows (the dispatch budget).

    Returns:
        row_to_token (torch.Tensor): [num_rows] int32, the token of every permuted row (-1 on the
            padding rows of the expert segments and on the unused rows past them).
        permuted_probs (torch.Tensor): [num_rows] float32, the routing weight of every permuted row
            (0 where row_to_token is -1). Same values as HybridEP's permuted probs.
    '''
    num_experts = dense_to_expert_map.size(1)
    assert (
        probs.dtype == torch.float32 and probs.size(-1) == num_experts
    ), f"probs must be float32 [num_tokens, {num_experts}], got {probs.dtype} {tuple(probs.shape)}"
    if not HAVE_TRITON:
        return _row_to_token_torch(
            sparse_to_dense_map, dense_to_expert_map, probs, num_tokens, num_rows
        )
    device = dense_to_expert_map.device
    row_to_token = torch.full((num_rows,), -1, dtype=torch.int32, device=device)
    permuted_probs = torch.zeros((num_rows,), dtype=torch.float32, device=device)
    if num_tokens == 0 or num_rows == 0:
        return row_to_token, permuted_probs
    block_t = max(1, 1024 // triton.next_power_of_2(num_experts))
    _row_to_token_kernel[(triton.cdiv(num_tokens, block_t),)](
        sparse_to_dense_map,
        sparse_to_dense_map.stride(0),
        dense_to_expert_map.contiguous(),
        probs.contiguous(),
        row_to_token,
        permuted_probs,
        num_tokens,
        num_rows,
        NUM_EXPERTS=num_experts,
        NUM_EXPERTS_P2=triton.next_power_of_2(num_experts),
        BLOCK_T=block_t,
    )
    return row_to_token, permuted_probs


@triton.jit
def _gather_rows_padded_kernel(
    src_ptr,
    src_stride,
    row_to_token_ptr,
    out_ptr,
    num_tokens,
    hidden,
    out_width,
    BLOCK_H: tl.constexpr,
):
    '''
    One program per (output row p, BLOCK_H columns): out[p, :hidden] = src[row_to_token[p]] and
    out[p, hidden:out_width] = 0; a row whose token is outside [0, num_tokens) is all zeros.
    '''
    p = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    token = tl.load(row_to_token_ptr + p)
    valid = (token >= 0) & (token < num_tokens)
    src_row = src_ptr + tl.maximum(token, 0).to(tl.int64) * src_stride
    values = tl.load(src_row + cols, mask=(cols < hidden) & valid, other=0.0)
    tl.store(out_ptr + p.to(tl.int64) * out_width + cols, values, mask=cols < out_width)


def _gather_rows_padded_torch(src, row_to_token, out_width):
    '''Reference implementation of hybridep_local_gather_rows (and the fallback without Triton).'''
    num_tokens, hidden = src.shape
    token = row_to_token.long()
    valid = (token >= 0) & (token < num_tokens)
    out = src.new_zeros((token.numel(), out_width))
    out[valid, :hidden] = src[token[valid]]
    return out


def hybridep_local_gather_rows(src: torch.Tensor, row_to_token: torch.Tensor, out_width: int):
    '''
    Gather the permuted rows of an EP=1 HybridEP dispatch into a wider, zero-padded buffer
    (moe_expert_width_pad_multiple): ``out[p, :H] = src[row_to_token[p]]``, ``out[p, H:] = 0``,
    and rows with ``row_to_token[p] = -1`` (expert padding and unused rows) are all zeros.

    Args:
        src (torch.Tensor): [num_tokens, H] token rows (row stride may exceed H).
        row_to_token (torch.Tensor): [num_rows] int32, from ``hybridep_local_row_to_token``.
        out_width (int): Width of the output rows, >= H.

    Returns:
        torch.Tensor: [num_rows, out_width] with the dtype of ``src``. Pure copies, so the rows are
        bitwise those of HybridEP's permute (whose padding rows are zero as well).
    '''
    assert src.dim() == 2 and src.stride(1) == 1, "src must be [num_tokens, H] with unit stride"
    num_tokens, hidden = src.shape
    assert out_width >= hidden, f"out_width {out_width} < hidden {hidden}"
    assert row_to_token.dim() == 1 and row_to_token.dtype == torch.int32
    num_rows = row_to_token.numel()
    if not HAVE_TRITON:
        return _gather_rows_padded_torch(src, row_to_token, out_width)
    out = torch.empty((num_rows, out_width), dtype=src.dtype, device=src.device)
    if num_rows == 0:
        return out
    block_h = 1024
    _gather_rows_padded_kernel[(num_rows, triton.cdiv(out_width, block_h))](
        src,
        src.stride(0),
        row_to_token.contiguous(),
        out,
        num_tokens,
        hidden,
        out_width,
        BLOCK_H=block_h,
        num_warps=4,
    )
    return out
