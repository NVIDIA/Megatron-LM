# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Fuse per-expert RMSNorm and route weighting for aligned BF16 expert outputs.

Keep the normalized activations and their derivatives in registers. A routed
batch can exceed 2**31 elements, so all activation row offsets are 64-bit.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _forward(X, W, P, IDS, Y, INV, stride_x, eps, WIDTH: tl.constexpr, TILE: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, WIDTH)
    expert = tl.load(IDS + row // TILE)
    x = tl.load(X + row * stride_x + col).to(tl.float32)
    gain = tl.load(W + expert * WIDTH + col).to(tl.float32)
    prob = tl.load(P + row).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, axis=0) * (1.0 / WIDTH) + eps)
    unit = x * inv
    branch = (unit * gain).to(tl.bfloat16).to(tl.float32)
    tl.store(INV + row, inv)
    tl.store(Y + row * WIDTH + col, (branch * prob).to(tl.bfloat16))


@triton.jit
def _backward(
    X,
    W,
    P,
    IDS,
    INV,
    DY,
    DX,
    DP,
    stride_x,
    stride_y,
    stride_c,
    WIDTH: tl.constexpr,
    TILE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, WIDTH)
    expert = tl.load(IDS + row // TILE)
    x = tl.load(X + row * stride_x + col).to(tl.float32)
    gain = tl.load(W + expert * WIDTH + col).to(tl.float32)
    prob = tl.load(P + row).to(tl.float32)
    inv = tl.load(INV + row)
    dy = tl.load(DY + row * stride_y + col * stride_c).to(tl.float32)
    unit = x * inv
    branch = (unit * gain).to(tl.bfloat16).to(tl.float32)
    # Backprop through normalized.bfloat16().float() also rounds its gradient.
    dbranch = (dy * prob).to(tl.bfloat16).to(tl.float32)
    du = dbranch * gain
    proj = tl.sum(du * unit, axis=0) * (1.0 / WIDTH)
    tl.store(DX + row * WIDTH + col, (inv * (du - unit * proj)).to(tl.bfloat16))
    tl.store(DP + row, tl.sum(dy * branch, axis=0))


@triton.jit
def _gain_partials(
    X,
    P,
    ENDS,
    INV,
    DY,
    DW,
    stride_x,
    stride_y,
    stride_c,
    WIDTH: tl.constexpr,
    SLOTS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    # Assign a fixed number of CTAs to each (expert, column tile). Each CTA
    # advances by SLOTS row tiles, regardless of the actual per-expert count.
    group = tl.program_id(1)
    expert = group // SLOTS
    slot = group % SLOTS
    col = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    begin = tl.load(ENDS + expert - 1, mask=expert > 0, other=0).to(tl.int32)
    end = tl.load(ENDS + expert).to(tl.int32)
    total = tl.full((BLOCK_N,), 0.0, tl.float32)
    # NCCL EP aligns each segment to TILE rows, a multiple of BLOCK_M.
    for base in tl.range(begin + slot * BLOCK_M, end, SLOTS * BLOCK_M):
        rows = (base + tl.arange(0, BLOCK_M)).to(tl.int64)
        x = tl.load(X + rows[:, None] * stride_x + col[None, :]).to(tl.float32)
        dy = tl.load(DY + rows[:, None] * stride_y + col[None, :] * stride_c).to(tl.float32)
        inv = tl.load(INV + rows)
        prob = tl.load(P + rows)
        dbranch = (dy * prob[:, None]).to(tl.bfloat16).to(tl.float32)
        total += tl.sum((x * inv[:, None]) * dbranch, axis=0)
    tl.store(DW + group * WIDTH + col, total)


class _ExpertRMSNorm(torch.autograd.Function):
    """Recompute normalized rows during backward, saving only one inverse RMS per row."""

    @staticmethod
    def forward(ctx, x, gains, probs, counts, eps, tile):
        """Normalize each expert segment and weight the rounded BF16 outputs."""
        rows, width = x.shape
        # Right insertion skips empty experts. Only one ID per aligned tile is needed.
        p = probs.reshape(-1).contiguous()
        ends = counts.cumsum(0)
        starts = torch.arange(0, rows, tile, device=x.device, dtype=ends.dtype)
        ids = torch.searchsorted(ends, starts, right=True, out_int32=True)
        inv = torch.empty(rows, device=x.device, dtype=torch.float32)
        y = torch.empty((rows, width), device=x.device, dtype=torch.bfloat16)
        if rows:
            _forward[(rows,)](
                x,
                gains,
                p,
                ids,
                y,
                inv,
                x.stride(0),
                eps,
                width,
                tile,
                num_warps=8 if width >= 4096 else 4,
            )
        ctx.save_for_backward(x, gains, p, ends, ids, inv)
        ctx.prob_shape = probs.shape
        ctx.tile = tile
        return y

    @staticmethod
    def backward(ctx, dy):
        """Differentiate activations, gains and route probabilities in FP32."""
        x, gains, p, ends, ids, inv = ctx.saved_tensors
        rows, width = x.shape
        dx = torch.empty((rows, width), device=x.device, dtype=x.dtype)
        dp = torch.empty_like(p)
        if rows:
            strides = x.stride(0), dy.stride(0), dy.stride(1)
            _backward[(rows,)](
                x,
                gains,
                p,
                ids,
                inv,
                dy,
                dx,
                dp,
                *strides,
                width,
                ctx.tile,
                num_warps=8 if width >= 4096 else 4,
            )
            # Use a bounded workspace and a fixed reduction order instead of atomics.
            slots = 16
            partials = gains.new_empty((gains.size(0), slots, width))
            _gain_partials[(width // 64, gains.size(0) * slots)](
                x, p, ends, inv, dy, partials, *strides, width, slots, 64, 64, num_warps=4
            )
            dg = partials.sum(1)
        else:
            dg = torch.zeros_like(gains)
        return dx, dg, dp.view(ctx.prob_shape), None, None, None


def fused_expert_rmsnorm(
    x: torch.Tensor,
    gains: torch.Tensor,
    probs: torch.Tensor,
    counts: torch.Tensor,
    eps: float,
    alignment: int,
) -> torch.Tensor:
    """Apply per-expert gains and FP32 routing probabilities before BF16 combine.

    Args:
        x: BF16 expert outputs in expert order, shaped [rows, hidden].
        gains: FP32 RMSNorm weights, shaped [experts, hidden].
        probs: One FP32 probability per row, zero on padding rows.
        counts: Integer row counts per expert, including dispatch padding.
        eps: RMSNorm epsilon.
        alignment: Rows per dispatch tile, a multiple of 64.

    Returns:
        A BF16 tensor shaped like x. The normalized branch is rounded to BF16
        before multiplying by the routing probability in FP32.
    """
    rows, width = x.shape
    if not x.is_cuda or any(t.device != x.device for t in (gains, probs, counts)):
        raise ValueError("Expert RMSNorm inputs must be on the same CUDA device.")
    if x.dtype != torch.bfloat16 or gains.dtype != torch.float32 or probs.dtype != torch.float32:
        raise ValueError(
            "Expert RMSNorm requires BF16 activations and FP32 gains and probabilities."
        )
    if counts.ndim != 1 or counts.dtype not in (torch.int32, torch.int64):
        raise ValueError("Expected one integer row count per expert.")
    if gains.shape != (counts.numel(), width) or probs.numel() != rows:
        raise ValueError("Expert gains or routing probabilities do not match the dispatched rows.")
    if width < 64 or width > 8192 or width & (width - 1) or x.stride(1) != 1:
        raise ValueError(
            "Expected a contiguous hidden dimension of power-of-two size in [64, 8192]."
        )
    if alignment <= 0 or alignment % 64 or rows % alignment:
        raise ValueError("Expert rows must be aligned to whole 64-row blocks.")
    torch._assert_async(
        ((counts % alignment == 0) & (counts >= 0)).all() & (counts.sum() == rows),
        "Expert counts must partition the dispatched rows into aligned segments.",
    )
    return _ExpertRMSNorm.apply(x, gains.contiguous(), probs, counts, eps, alignment)
