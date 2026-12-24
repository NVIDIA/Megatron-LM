# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Rolling width-four convolution for fused KDA training on packed BF16 chunks."""

import torch
import triton
import triton.language as tl

from megatron.core.fusions.fused_pre_gated_delta_rule import _L2NORM_EPS


@triton.jit
def _document_positions(cu_seqlens, out, offset, n, sequences, BLOCK: tl.constexpr):
    """Encode tap validity once per token instead of searching per head."""
    t = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    pos = t + offset
    lo = tl.full((BLOCK,), 0, tl.int32)
    hi = tl.full((BLOCK,), sequences, tl.int32)
    size = sequences
    while size > 1:
        mid = (lo + hi) // 2
        right = tl.load(cu_seqlens + mid) <= pos
        lo = tl.where(right, mid, lo)
        hi = tl.where(right, hi, mid)
        size = (size + 1) // 2
    tl.store(out + t, pos - tl.load(cu_seqlens + lo), t < n)


@triton.jit
def _roll(
    X,
    W,
    Left,
    DY,
    S,
    DX,
    DL,
    DW,
    Positions,
    eps,
    T: tl.constexpr,
    C: tl.constexpr,
    P: tl.constexpr,
    B: tl.constexpr,
    BACK: tl.constexpr,
    UNROLL: tl.constexpr,
    NH: tl.constexpr,
):
    """Slide the causal window in registers across B tokens of two heads.

    In backward, finish each input gradient three tokens after its input.
    The extra three iterations overlap the next tile for dX only. Accumulate
    the filter gradient once per tile. No full-size dSiLU tensor is written.
    """
    # Keep eight BF16 elements per lane to match the QK reduction layout.
    h = tl.program_id(0) * NH
    start = tl.program_id(1) * B
    j = (h + tl.arange(0, NH))[:, None] * 128 + tl.arange(0, 128)[None, :]
    c = P * C + j
    w0 = tl.load(W + c).to(tl.float32)
    w1 = tl.load(W + c + 1 * (3 * C)).to(tl.float32)
    w2 = tl.load(W + c + 2 * (3 * C)).to(tl.float32)
    w3 = tl.load(W + c + 3 * (3 * C)).to(tl.float32)
    x0 = tl.load(X + (start - 3) * (3 * C) + c, start > 0, 0.0).to(tl.float32)
    x1 = tl.load(X + (start - 2) * (3 * C) + c, start > 0, 0.0).to(tl.float32)
    x2 = tl.load(X + (start - 1) * (3 * C) + c, start > 0, 0.0).to(tl.float32)
    if Left is not None and not BACK:
        if start == 0:
            x0 = tl.load(Left + c).to(tl.float32)
            x1 = tl.load(Left + 3 * C + c).to(tl.float32)
            x2 = tl.load(Left + 6 * C + c).to(tl.float32)
    dx0 = tl.full([NH, 128], 0.0, tl.float32)
    dx1 = tl.full([NH, 128], 0.0, tl.float32)
    dx2 = tl.full([NH, 128], 0.0, tl.float32)
    dw0 = tl.full([NH, 128], 0.0, tl.float32)
    dw1 = tl.full([NH, 128], 0.0, tl.float32)
    dw2 = tl.full([NH, 128], 0.0, tl.float32)
    dw3 = tl.full([NH, 128], 0.0, tl.float32)
    for i in tl.range(0, B + (3 if BACK else 0), loop_unroll_factor=UNROLL):
        t = start + i
        x3 = tl.load(X + t * (3 * C) + c, t < T, 0.0).to(tl.float32)
        if Positions is not None:
            pos = tl.load(Positions + t, mask=t < T, other=0)
            x0 = tl.where(pos >= 3, x0, 0.0)
            x1 = tl.where(pos >= 2, x1, 0.0)
            x2 = tl.where(pos >= 1, x2, 0.0)
        z = x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3
        if BACK:
            dy = tl.load(DY + t * C + j, t < T, 0.0).to(tl.float32)
            if P != 2:
                s = tl.load(S + t * (2 * C) + c, t < T, 0.0).to(tl.float32)
                inv = 1.0 / tl.sqrt(tl.sum(s * s, 1) + eps)
                dot = tl.sum(s * dy, 1)
                dy = (
                    (inv[:, None] * dy - (inv * inv * inv)[:, None] * s * dot[:, None])
                    .to(tl.bfloat16)
                    .to(tl.float32)
                )
            sig = tl.sigmoid(z)
            dz = dy * (sig * (1.0 + z * (1.0 - sig)))
            partial_grad = tl.where(i < B, dz, 0.0)
            dw0 += partial_grad * x0
            dw1 += partial_grad * x1
            dw2 += partial_grad * x2
            dw3 += partial_grad * x3
            if Positions is not None:
                dx = dx0 + tl.where(pos >= 3, dz, 0.0) * w0
                dx0 = dx1 + tl.where(pos >= 2, dz, 0.0) * w1
                dx1 = dx2 + tl.where(pos >= 1, dz, 0.0) * w2
            else:
                dx = dx0 + dz * w0
                dx0 = dx1 + dz * w1
                dx1 = dx2 + dz * w2
            dx2 = dz * w3
            if DL is not None:
                # Reuse the regular packed CP correction for the first three
                # tokens so its BF16 accumulation order remains unchanged.
                tl.store(DL + i * (3 * C) + c, dy, t < 3)
            tl.store(DX + (t - 3) * (3 * C) + c, dx, i >= 3)
        else:
            u = z.to(tl.bfloat16).to(tl.float32)
            y = u * tl.sigmoid(u)
            if P != 2:
                y = y.to(tl.bfloat16).to(tl.float32)
                tl.store(S + t * (2 * C) + c, y)
                inv = 1.0 / tl.sqrt(tl.sum(y * y, 1) + eps)
                y *= inv[:, None]
            tl.store(DY + t * C + j, y)
        x0, x1, x2 = x1, x2, x3
    if BACK:
        tl.atomic_add(DW + c, dw0, sem='relaxed')
        tl.atomic_add(DW + c + 3 * C, dw1, sem='relaxed')
        tl.atomic_add(DW + c + 6 * C, dw2, sem='relaxed')
        tl.atomic_add(DW + c + 9 * C, dw3, sem='relaxed')


def supported(qkv, weight, head_dim, num_heads, cu_seqlens):
    """Check the specialized layout without synchronizing the device."""
    return (
        cu_seqlens is not None
        and qkv.shape[1] == 1
        and qkv.shape[0] % 32 == 0
        and qkv.shape[0] * qkv.shape[2] < 2**31 - 3 * qkv.shape[2]
        and head_dim == 128
        and num_heads % 2 == 0
        and qkv.dtype == torch.bfloat16
        and qkv.is_contiguous()
        and weight.shape[-1] == 4
        and weight.dtype == torch.bfloat16
        and weight.is_contiguous()
    )


def rolling_conv(x, weight, left, outputs, silu, cu_seqlens, offset, dx=None):
    """Run Q, K and V and return optional filter and CP correction buffers."""
    tokens, _, channels = x.shape
    c = channels // 3
    back = dx is not None
    boundary_grad = torch.empty_like(left) if left is not None and back else None
    dw = x.new_zeros((4, channels), dtype=torch.float32) if back else None
    # The weight transpose allows aligned eight-element loads for every tap.
    w = weight.view(-1, 4).t().contiguous()
    positions = None
    if cu_seqlens.numel() > 2:
        positions = cu_seqlens.new_empty((tokens,))
        _document_positions[(triton.cdiv(tokens, 256),)](
            cu_seqlens, positions, offset, tokens, cu_seqlens.numel() - 1, 256
        )
    for p, y in enumerate(outputs):
        _roll[(c // 256, tokens // 32)](
            x,
            w,
            left,
            y,
            silu,
            dx,
            boundary_grad,
            dw,
            positions,
            _L2NORM_EPS,
            tokens,
            c,
            p,
            32,
            back,
            2,
            2,
            num_warps=1,
            num_stages=2,
        )
    if back:
        return dw.t().to(dtype=weight.dtype, memory_format=torch.contiguous_format), boundary_grad
    return None
