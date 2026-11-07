# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Fused weightless per-head RMSNorm + MLA RoPE for the DeepSeek-v4 hybrid attention query.

The DSv4 query path computes, per (token, head),

    y = RoPE(x * rsqrt(mean(x ** 2) + eps))

where ``x`` is one ``[nope_dim + emb_dim]`` query head, the norm has no learnable weight and the
RoPE rotates the trailing ``emb_dim`` channels with the same interleaved-in / interleaved-out
layout as :func:`fused_mla_rope_inplace` with ``remove_interleaving=True``. Doing both in one
kernel removes a full read and write of the query tensor in forward, recompute and backward.

The backward uses only the output: RoPE is an orthogonal rotation ``R`` (unit-magnitude cos/sin
tables, i.e. ``mscale == 1``) that commutes with the per-head scalar ``r = rsqrt(...)``, so with
``y = r R x`` and ``g = dL/dy``::

    dx = r * R^T (g - y * mean(g * y))

That needs ``g``, ``y`` and the fp32 ``r`` (one value per token and head) but not the input. The
attention consumer saves ``y`` anyway, so saving it here costs no memory. When the consumer may
free ``y`` before backward (for example the fine-grained ``core_attn`` offload without
``mla_up_proj`` recompute), pass ``save_output=False`` and the input is saved instead; the
backward then rebuilds ``y`` in fp32 from it.

The formula assumes the RoPE tables are a pure rotation: ``cos[..., :E/2] == cos[..., E/2:]``,
the same for ``sin``, and ``cos ** 2 + sin ** 2 == 1``. Callers must not use it with a YaRN
``mscale != 1``.

Both kernels see each head as ``(nope_dim + emb_dim) // 2`` packed channel pairs (one int32 per
two 16-bit channels, one int64 per two fp32 channels). A RoPE pair then lives in one word, so the
whole head is processed with contiguous vector loads and stores and no register shuffles; the
nope pairs simply get the identity rotation. ``nope_dim`` must therefore be even.
"""

from typing import Optional

import torch

from megatron.core.fusions.fused_mla_yarn_rope_apply import (
    HAVE_TRITON,
    _get_thd_token_idx,
    tl,
    triton,
)


@triton.jit
def _load_pair_rope_tables(
    COS,
    SIN,
    token_idx,
    stride_cos_seq,
    stride_sin_seq,
    NOPE_DIM: tl.constexpr,
    EMB_DIM: tl.constexpr,
    BLOCK_P: tl.constexpr,
):
    """Per-pair fp32 ``[1, BLOCK_P]`` rotation tables covering a whole head.

    Pair ``p`` holds channels ``(2p, 2p + 1)``. The nope pairs get the identity rotation
    (cos 1, sin 0), so a whole head is rotated without splitting it into nope and rope parts.
    """
    pair = tl.arange(0, BLOCK_P) - NOPE_DIM // 2
    is_emb = (pair >= 0) & (pair < EMB_DIM // 2)
    cos_row = COS + token_idx * stride_cos_seq + pair
    sin_row = SIN + token_idx * stride_sin_seq + pair
    cos_left = tl.load(cos_row, mask=is_emb, other=1.0).to(tl.float32)[None, :]
    sin_left = tl.load(sin_row, mask=is_emb, other=0.0).to(tl.float32)[None, :]
    cos_right = tl.load(cos_row + EMB_DIM // 2, mask=is_emb, other=1.0).to(tl.float32)[None, :]
    sin_right = tl.load(sin_row + EMB_DIM // 2, mask=is_emb, other=0.0).to(tl.float32)[None, :]
    return cos_left, sin_left, cos_right, sin_right


@triton.jit
def _unpack_pairs(v, DTYPE: tl.constexpr):
    """Split packed ``(x[2p], x[2p + 1])`` words into two fp32 tensors (little endian)."""
    if DTYPE == tl.float32:
        lo = v.to(tl.int32).to(tl.float32, bitcast=True)
        hi = (v >> 32).to(tl.int32).to(tl.float32, bitcast=True)
    else:
        lo = v.to(tl.int16).to(DTYPE, bitcast=True).to(tl.float32)
        hi = (v >> 16).to(tl.int16).to(DTYPE, bitcast=True).to(tl.float32)
    return lo, hi


@triton.jit
def _pack_pairs(lo, hi, DTYPE: tl.constexpr):
    """Round two fp32 tensors to ``DTYPE`` and pack them as ``(lo, hi)`` channel pairs."""
    if DTYPE == tl.float32:
        lo_bits = lo.to(tl.int32, bitcast=True).to(tl.int64) & 0xFFFFFFFF
        hi_bits = hi.to(tl.int32, bitcast=True).to(tl.int64)
        packed = lo_bits | (hi_bits << 32)
    else:
        lo_bits = lo.to(DTYPE).to(tl.int16, bitcast=True).to(tl.int32) & 0xFFFF
        hi_bits = hi.to(DTYPE).to(tl.int16, bitcast=True).to(tl.int32)
        packed = lo_bits | (hi_bits << 16)
    return packed


@triton.jit
def _row_token_idx(pid_m, batch_size, seq_num, cu_seqlens_q, cp_rank, cp_size):
    """RoPE table row of query row ``pid_m`` (SBHD or zigzag-CP THD)."""
    if cu_seqlens_q is None:
        token_idx = pid_m // batch_size
    else:
        token_idx = _get_thd_token_idx(cu_seqlens_q, pid_m, seq_num, cp_rank, cp_size)
    return token_idx


@triton.jit
def _q_rms_norm_rope_fwd_kernel(
    X,
    Y,
    RSTD,
    COS,
    SIN,
    batch_size,
    seq_num,
    cu_seqlens_q,
    cp_rank,
    cp_size,
    stride_x_row,
    stride_x_head,
    stride_y_row,
    stride_y_head,
    stride_cos_seq,
    stride_sin_seq,
    eps,
    head_num: tl.constexpr,
    NOPE_DIM: tl.constexpr,
    EMB_DIM: tl.constexpr,
    DTYPE: tl.constexpr,
    BLOCK_P: tl.constexpr,
    STORE_RSTD: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Normalize ``BLOCK_H`` heads of one row and rotate their trailing ``EMB_DIM`` channels.

    X/Y: ``[rows, head_num, (NOPE_DIM + EMB_DIM) // 2]`` packed channel pairs (one int32 per
    two 16-bit channels, one int64 per two fp32 channels), strides in pairs. Y may not alias
    X. RSTD: ``[rows, head_num]`` fp32, written only when ``STORE_RSTD``. Working on packed
    pairs keeps the RoPE pairing inside a thread, so loads and stores stay fully vectorized
    without any register shuffles. The grid is flat with a row's head blocks adjacent.
    """
    HEAD_DIM: tl.constexpr = NOPE_DIM + EMB_DIM
    HEAD_BLOCKS: tl.constexpr = (head_num + BLOCK_H - 1) // BLOCK_H
    pid = tl.program_id(axis=0)
    pid_m = pid // HEAD_BLOCKS
    pid_head = pid % HEAD_BLOCKS

    token_idx = _row_token_idx(pid_m, batch_size, seq_num, cu_seqlens_q, cp_rank, cp_size)
    cos_left, sin_left, cos_right, sin_right = _load_pair_rope_tables(
        COS, SIN, token_idx, stride_cos_seq, stride_sin_seq, NOPE_DIM, EMB_DIM, BLOCK_P
    )

    heads = pid_head * BLOCK_H + tl.arange(0, BLOCK_H)
    head_valid = heads < head_num
    p_idx = tl.arange(0, BLOCK_P)[None, :]
    mask = head_valid[:, None] & (p_idx < HEAD_DIM // 2)

    row = pid_m.to(tl.int64)
    x_ptr = X + row * stride_x_row + heads[:, None] * stride_x_head + p_idx
    x_1, x_2 = _unpack_pairs(tl.load(x_ptr, mask=mask, other=0), DTYPE)

    rstd = tl.rsqrt(tl.sum(x_1 * x_1 + x_2 * x_2, axis=1) / HEAD_DIM + eps)
    r = rstd[:, None]

    # RoPE and the per-head scale commute; rotate first and round once at the store.
    y_1 = (x_1 * cos_left - x_2 * sin_left) * r
    y_2 = (x_1 * sin_right + x_2 * cos_right) * r

    y_ptr = Y + row * stride_y_row + heads[:, None] * stride_y_head + p_idx
    tl.store(y_ptr, _pack_pairs(y_1, y_2, DTYPE), mask=mask)
    if STORE_RSTD:
        tl.store(RSTD + row * head_num + heads, rstd, mask=head_valid)


@triton.jit
def _q_rms_norm_rope_bwd_kernel(
    G,
    SRC,
    RSTD,
    DX,
    COS,
    SIN,
    batch_size,
    seq_num,
    cu_seqlens_q,
    cp_rank,
    cp_size,
    stride_g_row,
    stride_g_head,
    stride_src_row,
    stride_src_head,
    stride_cos_seq,
    stride_sin_seq,
    head_num: tl.constexpr,
    NOPE_DIM: tl.constexpr,
    EMB_DIM: tl.constexpr,
    DTYPE: tl.constexpr,
    BLOCK_P: tl.constexpr,
    FROM_INPUT: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """``dx = rstd * R^T (g - y * mean(g * y))`` for ``BLOCK_H`` heads of one row.

    Same packed-pair layout as the forward. SRC is the forward output ``y`` or, when
    ``FROM_INPUT``, the forward input ``x`` from which ``y`` is rebuilt in fp32. G and DX share
    strides and may alias (in-place backward).
    """
    HEAD_DIM: tl.constexpr = NOPE_DIM + EMB_DIM
    HEAD_BLOCKS: tl.constexpr = (head_num + BLOCK_H - 1) // BLOCK_H
    pid = tl.program_id(axis=0)
    pid_m = pid // HEAD_BLOCKS
    pid_head = pid % HEAD_BLOCKS

    token_idx = _row_token_idx(pid_m, batch_size, seq_num, cu_seqlens_q, cp_rank, cp_size)
    cos_left, sin_left, cos_right, sin_right = _load_pair_rope_tables(
        COS, SIN, token_idx, stride_cos_seq, stride_sin_seq, NOPE_DIM, EMB_DIM, BLOCK_P
    )

    heads = pid_head * BLOCK_H + tl.arange(0, BLOCK_H)
    head_valid = heads < head_num
    p_idx = tl.arange(0, BLOCK_P)[None, :]
    mask = head_valid[:, None] & (p_idx < HEAD_DIM // 2)

    row = pid_m.to(tl.int64)
    r = tl.load(RSTD + row * head_num + heads, mask=head_valid, other=0.0)[:, None]

    g_ptr = G + row * stride_g_row + heads[:, None] * stride_g_head + p_idx
    g_1, g_2 = _unpack_pairs(tl.load(g_ptr, mask=mask, other=0), DTYPE)
    src_ptr = SRC + row * stride_src_row + heads[:, None] * stride_src_head + p_idx
    s_1, s_2 = _unpack_pairs(tl.load(src_ptr, mask=mask, other=0), DTYPE)
    if FROM_INPUT:
        y_1 = (s_1 * cos_left - s_2 * sin_left) * r
        y_2 = (s_1 * sin_right + s_2 * cos_right) * r
    else:
        y_1 = s_1
        y_2 = s_2

    # The inner product is rotation invariant, so it is taken in the rotated basis.
    c = (tl.sum(g_1 * y_1 + g_2 * y_2, axis=1) / HEAD_DIM)[:, None]
    u_1 = g_1 - c * y_1
    u_2 = g_2 - c * y_2

    # Transposed rotation, same pairing as ``_mla_rope_bwd_kernel``.
    dx_1 = (u_1 * cos_left + u_2 * sin_right) * r
    dx_2 = (u_2 * cos_right - u_1 * sin_left) * r

    dx_ptr = DX + row * stride_g_row + heads[:, None] * stride_g_head + p_idx
    tl.store(dx_ptr, _pack_pairs(dx_1, dx_2, DTYPE), mask=mask)


# Packed pairs per thread. The kernels are HBM bound; on GB200 ~16 pairs (64 B of bf16) per
# thread with one or two warps per program keeps enough loads in flight to reach copy-level
# bandwidth, while wider programs (more warps per head) lose ~2x to cross-warp reductions and
# low per-thread memory parallelism. Overridable for benchmarking.
_PAIRS_PER_THREAD = 16

_TL_DTYPES = {torch.bfloat16: tl.bfloat16, torch.float16: tl.float16, torch.float32: tl.float32}
_PAIR_DTYPES = {2: torch.int32, 4: torch.int64}


def _as_pairs(t: torch.Tensor):
    """``(t', pairs)``: ``t`` (copied if misaligned) and its packed channel-pair view."""
    pair_bytes = 2 * t.element_size()
    if (
        t.stride(-1) != 1
        or t.data_ptr() % pair_bytes != 0
        or any(stride % 2 != 0 for stride in t.stride()[:-1])
    ):
        t = t.contiguous()
    return t, t.view(_PAIR_DTYPES[t.element_size()])


def _launch_config(num_heads: int, pairs_per_head: int, min_warps: int = 1):
    """``(BLOCK_P, head_blocks, meta)``: fixed launch shape from the head size (no autotune).

    ``min_warps=2`` suits the input-rebuilding backward: with one-warp programs the per-SM block
    limit caps residency at half occupancy, which its extra math cannot hide (271 vs 240 us).
    """
    block_p = triton.next_power_of_2(pairs_per_head)
    num_warps = max(min_warps, min(8, block_p // (32 * _PAIRS_PER_THREAD)))
    block_h = max(1, 32 * num_warps * _PAIRS_PER_THREAD // block_p)
    block_h = min(block_h, triton.next_power_of_2(num_heads))
    return block_p, triton.cdiv(num_heads, block_h), dict(BLOCK_H=block_h, num_warps=num_warps)


def _layout_args(q: torch.Tensor, cu_seqlens_q: Optional[torch.Tensor]):
    """Return ``(batch_size, seq_num)`` for the SBHD or THD row-to-position mapping."""
    if cu_seqlens_q is None:
        # sbhd: rows are [s, b] flattened in that order.
        assert q.dim() >= 3, "SBHD input must be [s, b, ..., heads * head_dim]"
        return q.shape[1], None
    return None, cu_seqlens_q.numel() - 1


def _check_tables(cos: torch.Tensor, sin: torch.Tensor, emb_dim: int) -> None:
    """Validate the cos/sin table layout the kernels index into."""
    assert cos.stride(-1) == 1 and sin.stride(-1) == 1
    assert cos.shape[-1] == emb_dim and sin.shape[-1] == emb_dim
    assert emb_dim % 4 == 0 and (emb_dim & (emb_dim - 1)) == 0, "emb_dim must be a power of two"


class _FusedQRMSNormRoPE(torch.autograd.Function):
    """Autograd node for :func:`fused_q_rms_norm_rope`."""

    @staticmethod
    def forward(
        ctx,
        q,
        cos,
        sin,
        num_heads,
        nope_dim,
        emb_dim,
        eps,
        cu_seqlens_q,
        cp_rank,
        cp_size,
        save_output,
        needs_grad,
    ):
        """Out-of-place forward; returns ``[*q.shape[:-1], num_heads, nope_dim + emb_dim]``."""
        head_dim = nope_dim + emb_dim
        assert (
            q.shape[-1] == num_heads * head_dim
        ), f"query last dim {q.shape[-1]} != num_heads ({num_heads}) * head_dim ({head_dim})"
        _check_tables(cos, sin, emb_dim)
        assert nope_dim % 2 == 0, "nope_dim must be even so the RoPE pairs stay aligned"
        batch_size, seq_num = _layout_args(q, cu_seqlens_q)

        assert q.dtype in _TL_DTYPES, f"unsupported query dtype {q.dtype}"
        x, x_pairs = _as_pairs(q.reshape(-1, num_heads, head_dim))
        rows = x.shape[0]

        y = torch.empty((*q.shape[:-1], num_heads, head_dim), dtype=q.dtype, device=q.device)
        y_pairs = y.view(rows, num_heads, head_dim).view(_PAIR_DTYPES[y.element_size()])
        rstd = (
            torch.empty((rows, num_heads), dtype=torch.float32, device=q.device)
            if needs_grad
            else y_pairs
        )
        block_p, head_blocks, meta = _launch_config(num_heads, head_dim // 2)
        _q_rms_norm_rope_fwd_kernel[(rows * head_blocks,)](
            x_pairs,
            y_pairs,
            rstd,
            cos,
            sin,
            batch_size,
            seq_num,
            cu_seqlens_q,
            cp_rank,
            cp_size,
            x_pairs.stride(0),
            x_pairs.stride(1),
            y_pairs.stride(0),
            y_pairs.stride(1),
            cos.stride(0),
            sin.stride(0),
            eps,
            head_num=num_heads,
            NOPE_DIM=nope_dim,
            EMB_DIM=emb_dim,
            DTYPE=_TL_DTYPES[q.dtype],
            BLOCK_P=block_p,
            STORE_RSTD=needs_grad,
            **meta,
        )

        if needs_grad:
            # ``y`` is the tensor the attention consumer saves as well, so saving it is free.
            ctx.save_for_backward(y if save_output else x, rstd, cos, sin)
        ctx.save_output = save_output
        ctx.in_shape = q.shape
        ctx.num_heads = num_heads
        ctx.nope_dim = nope_dim
        ctx.emb_dim = emb_dim
        ctx.cu_seqlens_q = cu_seqlens_q
        ctx.cp_rank = cp_rank
        ctx.cp_size = cp_size
        ctx.batch_size = batch_size
        ctx.seq_num = seq_num
        return y

    @staticmethod
    def backward(ctx, grad):
        """Single-pass norm + RoPE backward; overwrites the (contiguous) incoming gradient."""
        src, rstd, cos, sin = ctx.saved_tensors
        num_heads = ctx.num_heads
        head_dim = ctx.nope_dim + ctx.emb_dim

        grad = grad.contiguous()
        g_pairs = grad.view(-1, num_heads, head_dim).view(_PAIR_DTYPES[grad.element_size()])
        src_pairs = src.reshape(-1, num_heads, head_dim).view(_PAIR_DTYPES[src.element_size()])
        rows = g_pairs.shape[0]
        block_p, head_blocks, meta = _launch_config(
            num_heads, head_dim // 2, min_warps=1 if ctx.save_output else 2
        )
        _q_rms_norm_rope_bwd_kernel[(rows * head_blocks,)](
            g_pairs,
            src_pairs,
            rstd,
            g_pairs,
            cos,
            sin,
            ctx.batch_size,
            ctx.seq_num,
            ctx.cu_seqlens_q,
            ctx.cp_rank,
            ctx.cp_size,
            g_pairs.stride(0),
            g_pairs.stride(1),
            src_pairs.stride(0),
            src_pairs.stride(1),
            cos.stride(0),
            sin.stride(0),
            head_num=num_heads,
            NOPE_DIM=ctx.nope_dim,
            EMB_DIM=ctx.emb_dim,
            DTYPE=_TL_DTYPES[grad.dtype],
            BLOCK_P=block_p,
            FROM_INPUT=not ctx.save_output,
            **meta,
        )
        return (grad.view(ctx.in_shape),) + (None,) * 11


def fused_q_rms_norm_rope(
    q: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    num_heads: int,
    nope_dim: int,
    emb_dim: int,
    eps: float,
    cu_seqlens_q: Optional[torch.Tensor] = None,
    cp_rank: int = 0,
    cp_size: int = 1,
    save_output: bool = True,
) -> torch.Tensor:
    """Per-head weightless RMSNorm followed by MLA RoPE on the trailing ``emb_dim`` channels.

    Equivalent to ``q.view(..., num_heads, nope_dim + emb_dim)``, then
    ``q * rsqrt(mean(q ** 2, -1) + eps)`` in fp32, then
    ``fused_mla_rope_inplace(..., nope_dim, emb_dim, remove_interleaving=True)``, with one
    rounding to ``q.dtype`` at the end instead of two.

    Args:
        q: ``[s, b, num_heads * head_dim]`` (SBHD, ``cu_seqlens_q=None``) or
            ``[t, num_heads * head_dim]`` (THD). The last dim may also be pre-split.
        cos/sin: ``[max_seq_len, 1, 1, emb_dim]`` pure-rotation tables (``mscale == 1``).
        num_heads: number of query heads in ``q``.
        nope_dim: leading channels per head that are only normalized.
        emb_dim: trailing channels per head that are normalized and rotated (power of two).
        eps: RMSNorm epsilon.
        cu_seqlens_q: ``[seq_num + 1]`` THD offsets, or None for SBHD.
        cp_rank/cp_size: zigzag context-parallel position mapping for THD rows, as in
            :func:`fused_mla_rope_inplace`.
        save_output: save the output for backward (memory free when the consumer also keeps
            it). Pass False when the consumer may release the output's storage before backward;
            the input is saved instead.

    Returns:
        A new ``[*q.shape[:-1], num_heads, nope_dim + emb_dim]`` tensor. In backward the
        incoming gradient buffer is overwritten with the input gradient.
    """
    if not HAVE_TRITON:
        raise RuntimeError("fused_q_rms_norm_rope requires Triton.")
    if q.shape[-1] != num_heads * (nope_dim + emb_dim):
        assert q.shape[-2:] == (num_heads, nope_dim + emb_dim)
        q = q.flatten(-2)
    needs_grad = torch.is_grad_enabled() and q.requires_grad
    return _FusedQRMSNormRoPE.apply(
        q,
        cos,
        sin,
        num_heads,
        nope_dim,
        emb_dim,
        float(eps),
        cu_seqlens_q,
        cp_rank,
        cp_size,
        save_output,
        needs_grad,
    )
