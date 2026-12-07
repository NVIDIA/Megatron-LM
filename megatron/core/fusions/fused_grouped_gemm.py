# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Ragged BF16 expert projections with FP32 outputs and tiled FP32 gradient accumulation."""

import torch
import triton
import triton.language as tl


@triton.jit
def _forward(
    X,
    W,
    OFF,
    Y,
    K: tl.constexpr,
    N: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    M_SPLITS: tl.constexpr,
    EVEN_K: tl.constexpr,
    EVEN_N: tl.constexpr,
):
    expert = tl.program_id(0)
    nt = tl.program_id(1)
    msplit = tl.program_id(2)
    start = tl.load(OFF + expert - 1, mask=expert > 0, other=0)
    end = tl.load(OFF + expert)
    num_m_tiles = tl.cdiv(end - start, BM)
    if msplit >= num_m_tiles:
        return
    ns = nt * BN + tl.arange(0, BN)
    ks = tl.arange(0, BK)
    if EVEN_N:
        ns = tl.max_contiguous(tl.multiple_of(ns, BN), BN)
    if EVEN_K:
        ks = tl.max_contiguous(tl.multiple_of(ks, BK), BK)
    n_mask = ns < N
    w_base = W + expert.to(tl.int64) * (K * N)

    for tile in range(msplit, num_m_tiles, M_SPLITS):
        rows = start + tile * BM + tl.arange(0, BM)
        r_mask = rows < end
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for ki in range(0, K, BK):
            kvals = ki + ks
            if EVEN_K:
                x = tl.load(
                    X + rows[:, None].to(tl.int64) * K + kvals[None, :],
                    mask=r_mask[:, None],
                    other=0.0,
                ).to(tl.bfloat16)
            else:
                k_mask = kvals < K
                x = tl.load(
                    X + rows[:, None].to(tl.int64) * K + kvals[None, :],
                    mask=r_mask[:, None] & k_mask[None, :],
                    other=0.0,
                ).to(tl.bfloat16)
            if EVEN_K and EVEN_N:
                w = tl.load(w_base + kvals[:, None].to(tl.int64) * N + ns[None, :]).to(tl.bfloat16)
            elif EVEN_K:
                w = tl.load(
                    w_base + kvals[:, None].to(tl.int64) * N + ns[None, :],
                    mask=n_mask[None, :],
                    other=0.0,
                ).to(tl.bfloat16)
            elif EVEN_N:
                k_mask = kvals < K
                w = tl.load(
                    w_base + kvals[:, None].to(tl.int64) * N + ns[None, :],
                    mask=k_mask[:, None],
                    other=0.0,
                ).to(tl.bfloat16)
            else:
                k_mask = kvals < K
                w = tl.load(
                    w_base + kvals[:, None].to(tl.int64) * N + ns[None, :],
                    mask=k_mask[:, None] & n_mask[None, :],
                    other=0.0,
                ).to(tl.bfloat16)
            acc = tl.dot(x, w, acc)
        tl.store(
            Y + rows[:, None].to(tl.int64) * N + ns[None, :],
            acc,
            mask=r_mask[:, None] if EVEN_N else (r_mask[:, None] & n_mask[None, :]),
        )


@triton.jit
def _backward_input(
    DY,
    W,
    OFF,
    DX,
    K: tl.constexpr,
    N: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    M_SPLITS: tl.constexpr,
    EVEN_K: tl.constexpr,
    EVEN_N: tl.constexpr,
    DY_IS_BF16: tl.constexpr,
):
    expert = tl.program_id(0)
    kt = tl.program_id(1)
    msplit = tl.program_id(2)
    start = tl.load(OFF + expert - 1, mask=expert > 0, other=0)
    end = tl.load(OFF + expert)
    num_m_tiles = tl.cdiv(end - start, BM)
    if msplit >= num_m_tiles:
        return
    ks = kt * BK + tl.arange(0, BK)
    ns = tl.arange(0, BN)
    if EVEN_K:
        ks = tl.max_contiguous(tl.multiple_of(ks, BK), BK)
    if EVEN_N:
        ns = tl.max_contiguous(tl.multiple_of(ns, BN), BN)
    k_mask = ks < K
    w_base = W + expert.to(tl.int64) * (K * N)

    for tile in range(msplit, num_m_tiles, M_SPLITS):
        rows = start + tile * BM + tl.arange(0, BM)
        r_mask = rows < end
        acc = tl.zeros((BM, BK), dtype=tl.float32)
        for ni in range(0, N, BN):
            nvals = ni + ns
            n_mask = nvals < N
            if EVEN_K and EVEN_N:
                w = tl.load(w_base + ks[:, None].to(tl.int64) * N + nvals[None, :]).to(tl.bfloat16)
            elif EVEN_K:
                w = tl.load(
                    w_base + ks[:, None].to(tl.int64) * N + nvals[None, :],
                    mask=n_mask[None, :],
                    other=0.0,
                ).to(tl.bfloat16)
            elif EVEN_N:
                w = tl.load(
                    w_base + ks[:, None].to(tl.int64) * N + nvals[None, :],
                    mask=k_mask[:, None],
                    other=0.0,
                ).to(tl.bfloat16)
            else:
                w = tl.load(
                    w_base + ks[:, None].to(tl.int64) * N + nvals[None, :],
                    mask=k_mask[:, None] & n_mask[None, :],
                    other=0.0,
                ).to(tl.bfloat16)
            wt = tl.trans(w)
            dy_mask = r_mask[:, None] if EVEN_N else (r_mask[:, None] & n_mask[None, :])
            if DY_IS_BF16:
                dy_hi = tl.load(
                    DY + rows[:, None].to(tl.int64) * N + nvals[None, :], mask=dy_mask, other=0.0
                ).to(tl.bfloat16)
                acc = tl.dot(dy_hi, wt, acc)
            else:
                dy = tl.load(
                    DY + rows[:, None].to(tl.int64) * N + nvals[None, :], mask=dy_mask, other=0.0
                ).to(tl.float32)
                dy_0 = dy.to(tl.bfloat16)
                rem_1 = dy - dy_0.to(tl.float32)
                dy_1 = rem_1.to(tl.bfloat16)
                dy_2 = (rem_1 - dy_1.to(tl.float32)).to(tl.bfloat16)
                acc = tl.dot(dy_0, wt, acc)
                acc = tl.dot(dy_1, wt, acc)
                acc = tl.dot(dy_2, wt, acc)
        tl.store(
            DX + rows[:, None].to(tl.int64) * K + ks[None, :],
            acc,
            mask=r_mask[:, None] if EVEN_K else (r_mask[:, None] & k_mask[None, :]),
        )


@triton.jit
def _backward_weight(
    X,
    DY,
    OFF,
    DW,
    K: tl.constexpr,
    N: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    EVEN_K: tl.constexpr,
    EVEN_N: tl.constexpr,
    DY_IS_BF16: tl.constexpr,
):
    expert = tl.program_id(0)
    kt = tl.program_id(1)
    nt = tl.program_id(2)
    start = tl.load(OFF + expert - 1, mask=expert > 0, other=0)
    end = tl.load(OFF + expert)
    ks = kt * BK + tl.arange(0, BK)
    ns = nt * BN + tl.arange(0, BN)
    if EVEN_K:
        ks = tl.max_contiguous(tl.multiple_of(ks, BK), BK)
    if EVEN_N:
        ns = tl.max_contiguous(tl.multiple_of(ns, BN), BN)
    k_mask = ks < K
    n_mask = ns < N
    ms = tl.arange(0, BM)
    acc = tl.zeros((BK, BN), dtype=tl.float32)
    for mi in range(tl.cdiv(end - start, BM)):
        rows = start + mi * BM + ms
        r_mask = rows < end
        x = tl.load(
            X + rows[:, None].to(tl.int64) * K + ks[None, :],
            mask=r_mask[:, None] if EVEN_K else (r_mask[:, None] & k_mask[None, :]),
            other=0.0,
        ).to(tl.bfloat16)
        xt = tl.trans(x)
        dy_mask = r_mask[:, None] if EVEN_N else (r_mask[:, None] & n_mask[None, :])
        if DY_IS_BF16:
            dy_hi = tl.load(
                DY + rows[:, None].to(tl.int64) * N + ns[None, :], mask=dy_mask, other=0.0
            ).to(tl.bfloat16)
            acc = tl.dot(xt, dy_hi, acc)
        else:
            dy = tl.load(
                DY + rows[:, None].to(tl.int64) * N + ns[None, :], mask=dy_mask, other=0.0
            ).to(tl.float32)
            dy_0 = dy.to(tl.bfloat16)
            rem_1 = dy - dy_0.to(tl.float32)
            dy_1 = rem_1.to(tl.bfloat16)
            dy_2 = (rem_1 - dy_1.to(tl.float32)).to(tl.bfloat16)
            acc = tl.dot(xt, dy_0, acc)
            acc = tl.dot(xt, dy_1, acc)
            acc = tl.dot(xt, dy_2, acc)
    if EVEN_K and EVEN_N:
        tl.store(
            DW + expert.to(tl.int64) * (K * N) + ks[:, None].to(tl.int64) * N + ns[None, :], acc
        )
    else:
        tl.store(
            DW + expert.to(tl.int64) * (K * N) + ks[:, None].to(tl.int64) * N + ns[None, :],
            acc,
            mask=k_mask[:, None] & n_mask[None, :],
        )


class _GroupedBF16Matmul(torch.autograd.Function):
    """Autograd wrapper for ragged BF16-input, FP32-output grouped GEMM."""

    @staticmethod
    def forward(ctx, hidden, weights, offsets):
        """Compute ragged BF16 expert matmul with FP32 output."""
        if weights.dtype != torch.bfloat16:
            raise TypeError("Grouped BF16 matmul requires BF16 expert weights")
        if not hidden.is_contiguous() or not weights.is_contiguous():
            raise ValueError("Grouped BF16 matmul requires contiguous inputs and weights")
        inputs = hidden.bfloat16()
        e, k, n = weights.shape
        m = len(hidden)
        output = torch.empty((m, n), device=hidden.device, dtype=torch.float32)
        if m > 0:
            avg_m = m // max(e, 1)
            if k >= 64 and n >= 64 and avg_m >= 64:
                bm, bn, bk, nw, ns, msplits = 128, 128, 64, 8, 3, 2
            else:
                bm, bn, bk, nw, ns, msplits = 64, 64, 32, 4, 2, 1
            _forward[(e, triton.cdiv(n, bn), msplits)](
                inputs,
                weights,
                offsets,
                output,
                k,
                n,
                bm,
                bn,
                bk,
                msplits,
                k % bk == 0,
                n % bn == 0,
                num_warps=nw,
                num_stages=ns,
            )
        ctx.save_for_backward(inputs, weights, offsets)
        ctx.input_dtype = hidden.dtype
        return output

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, gradient):
        """Compute input and expert weight gradients using BF16x3 or single-dot kernels."""
        inputs, weights, offsets = ctx.saved_tensors
        dy_is_bf16 = gradient.dtype == torch.bfloat16
        gradient = gradient.contiguous() if dy_is_bf16 else gradient.float().contiguous()
        e, k, n = weights.shape
        m = inputs.shape[0]
        avg_m = m // max(e, 1)
        large = k >= 64 and n >= 64 and avg_m >= 64
        dx = dw = None
        if ctx.needs_input_grad[0]:
            dx = torch.empty_like(inputs, dtype=ctx.input_dtype)
            if m > 0:
                if large:
                    bm, bn, bk, nw, ns, msplits = 128, 64, 128, 8, 3, 2
                else:
                    bm, bn, bk, nw, ns, msplits = 64, 32, 64, 4, 2, 1
                _backward_input[(e, triton.cdiv(k, bk), msplits)](
                    gradient,
                    weights,
                    offsets,
                    dx,
                    k,
                    n,
                    bm,
                    bn,
                    bk,
                    msplits,
                    k % bk == 0,
                    n % bn == 0,
                    dy_is_bf16,
                    num_warps=nw,
                    num_stages=ns,
                )
        if ctx.needs_input_grad[1]:
            dw = torch.empty_like(weights)
            if large:
                bm, bn, bk, nw, ns = 64, 128, 128, 8, 3
            else:
                bm, bn, bk, nw, ns = 32, 64, 64, 4, 2
            _backward_weight[(e, triton.cdiv(k, bk), triton.cdiv(n, bn))](
                inputs,
                gradient,
                offsets,
                dw,
                k,
                n,
                bm,
                bn,
                bk,
                k % bk == 0,
                n % bn == 0,
                dy_is_bf16,
                num_warps=nw,
                num_stages=ns,
            )
        return dx, dw, None


def grouped_gemm_bf16_fp32(inputs, weights, offsets, *, input_is_bf16=False):
    """Multiply ragged token groups by independent BF16 expert matrices.

    Inputs have shape [tokens, K], weights [experts, K, N], and int32 offsets
    contain each expert's exclusive token end. Empty experts are supported.
    Outputs and dot-product accumulators are FP32. Backward uses BF16x3
    residual-split tensor-core products into FP32 accumulators, then stores the
    original gradient dtypes without materializing FP32 expert-weight copies.

    Inputs normally have BF16 dtype. A caller may explicitly set input_is_bf16
    for FP32 values lifted from a BF16 source, preserving FP32 input-gradient
    accumulation across several branches. Arbitrary FP32 inputs must use a
    different operator instead of being silently rounded to BF16.

    Offsets must be monotone, end at the token count, and lie within the input.
    The routing caller owns these invariants, avoiding a device synchronization
    on each projection.
    """
    if not inputs.is_cuda or not weights.is_cuda or offsets.device != inputs.device:
        raise ValueError("Grouped BF16 matmul requires tensors on one CUDA device")
    if weights.device != inputs.device or weights.dtype != torch.bfloat16:
        raise TypeError("Grouped BF16 matmul requires BF16 weights on the input device")
    if inputs.dtype != torch.bfloat16 and not (input_is_bf16 and inputs.dtype == torch.float32):
        raise TypeError("FP32 inputs require an explicit BF16-source contract")
    if inputs.ndim != 2 or weights.ndim != 3 or offsets.ndim != 1:
        raise ValueError("Expected inputs [tokens,K], weights [experts,K,N], offsets [experts]")
    if offsets.dtype != torch.int32 or offsets.numel() != weights.shape[0]:
        raise ValueError("Offsets must be int32 with one exclusive end per expert")
    if inputs.shape[1] != weights.shape[1] or min(weights.shape) <= 0:
        raise ValueError("Grouped BF16 matmul dimensions do not match")
    return _GroupedBF16Matmul.apply(inputs.contiguous(), weights.contiguous(), offsets.contiguous())
