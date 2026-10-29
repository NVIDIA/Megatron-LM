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
def _load_rope_tables(COS, SIN, token_idx, stride_cos_seq, stride_sin_seq, EMB_DIM: tl.constexpr):
    """Load one token's cos/sin halves as fp32 ``[1, EMB_DIM // 2]`` rows."""
    half = tl.arange(0, EMB_DIM // 2)
    cos_row = COS + token_idx * stride_cos_seq
    sin_row = SIN + token_idx * stride_sin_seq
    cos_left = tl.load(cos_row + half).to(tl.float32)[None, :]
    sin_left = tl.load(sin_row + half).to(tl.float32)[None, :]
    cos_right = tl.load(cos_row + EMB_DIM // 2 + half).to(tl.float32)[None, :]
    sin_right = tl.load(sin_row + EMB_DIM // 2 + half).to(tl.float32)[None, :]
    return cos_left, sin_left, cos_right, sin_right


@triton.jit
def _rope_rotate(
    x_emb, cos_left, sin_left, cos_right, sin_right, BLOCK_H: tl.constexpr, EMB_DIM: tl.constexpr
):
    """Rotate interleaved pairs ``(x[2i], x[2i + 1])``; returns the interleaved result."""
    x_1, x_2 = tl.split(tl.reshape(x_emb, (BLOCK_H, EMB_DIM // 2, 2)))
    x_left = x_1 * cos_left - x_2 * sin_left
    x_right = x_1 * sin_right + x_2 * cos_right
    return tl.interleave(x_left, x_right)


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
    BLOCK_NOPE: tl.constexpr,
    STORE_RSTD: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Normalize ``BLOCK_H`` heads of one row and rotate their trailing ``EMB_DIM`` channels.

    X/Y: ``[rows, head_num, NOPE_DIM + EMB_DIM]`` with unit stride in the last dim. Y may not
    alias X. RSTD: ``[rows, head_num]`` fp32, written only when ``STORE_RSTD``.
    """
    pid_m = tl.program_id(axis=0)
    pid_head = tl.program_id(axis=1)

    if cu_seqlens_q is None:
        token_idx = pid_m // batch_size
    else:
        token_idx = _get_thd_token_idx(cu_seqlens_q, pid_m, seq_num, cp_rank, cp_size)
    cos_left, sin_left, cos_right, sin_right = _load_rope_tables(
        COS, SIN, token_idx, stride_cos_seq, stride_sin_seq, EMB_DIM
    )

    heads = pid_head * BLOCK_H + tl.arange(0, BLOCK_H)
    head_valid = heads < head_num
    head_mask = head_valid[:, None]
    nope_idx = tl.arange(0, BLOCK_NOPE)[None, :]
    nope_mask = head_mask & (nope_idx < NOPE_DIM)
    emb_idx = NOPE_DIM + tl.arange(0, EMB_DIM)[None, :]

    row = pid_m.to(tl.int64)
    x_ptr = X + row * stride_x_row + heads[:, None] * stride_x_head
    x_nope = tl.load(x_ptr + nope_idx, mask=nope_mask, other=0.0).to(tl.float32)
    x_emb = tl.load(x_ptr + emb_idx, mask=head_mask, other=0.0).to(tl.float32)

    sum_sq = tl.sum(x_nope * x_nope, axis=1) + tl.sum(x_emb * x_emb, axis=1)
    rstd = tl.rsqrt(sum_sq / (NOPE_DIM + EMB_DIM) + eps)
    r = rstd[:, None]

    # RoPE and the per-head scale commute; rotate first and round once at the store.
    y_emb = _rope_rotate(x_emb, cos_left, sin_left, cos_right, sin_right, BLOCK_H, EMB_DIM) * r

    y_ptr = Y + row * stride_y_row + heads[:, None] * stride_y_head
    tl.store(y_ptr + nope_idx, (x_nope * r).to(Y.dtype.element_ty), mask=nope_mask)
    tl.store(y_ptr + emb_idx, y_emb.to(Y.dtype.element_ty), mask=head_mask)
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
    BLOCK_NOPE: tl.constexpr,
    FROM_INPUT: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """``dx = rstd * R^T (g - y * mean(g * y))`` for ``BLOCK_H`` heads of one row.

    SRC is the forward output ``y`` or, when ``FROM_INPUT``, the forward input ``x`` from which
    ``y`` is rebuilt in fp32. G and DX share strides and may alias (in-place backward).
    """
    pid_m = tl.program_id(axis=0)
    pid_head = tl.program_id(axis=1)

    if cu_seqlens_q is None:
        token_idx = pid_m // batch_size
    else:
        token_idx = _get_thd_token_idx(cu_seqlens_q, pid_m, seq_num, cp_rank, cp_size)
    cos_left, sin_left, cos_right, sin_right = _load_rope_tables(
        COS, SIN, token_idx, stride_cos_seq, stride_sin_seq, EMB_DIM
    )

    heads = pid_head * BLOCK_H + tl.arange(0, BLOCK_H)
    head_valid = heads < head_num
    head_mask = head_valid[:, None]
    nope_idx = tl.arange(0, BLOCK_NOPE)[None, :]
    nope_mask = head_mask & (nope_idx < NOPE_DIM)
    emb_idx = NOPE_DIM + tl.arange(0, EMB_DIM)[None, :]

    row = pid_m.to(tl.int64)
    rstd = tl.load(RSTD + row * head_num + heads, mask=head_valid, other=0.0)
    r = rstd[:, None]

    g_ptr = G + row * stride_g_row + heads[:, None] * stride_g_head
    g_nope = tl.load(g_ptr + nope_idx, mask=nope_mask, other=0.0).to(tl.float32)
    g_emb = tl.load(g_ptr + emb_idx, mask=head_mask, other=0.0).to(tl.float32)

    src_ptr = SRC + row * stride_src_row + heads[:, None] * stride_src_head
    s_nope = tl.load(src_ptr + nope_idx, mask=nope_mask, other=0.0).to(tl.float32)
    s_emb = tl.load(src_ptr + emb_idx, mask=head_mask, other=0.0).to(tl.float32)
    if FROM_INPUT:
        y_nope = s_nope * r
        y_emb = _rope_rotate(s_emb, cos_left, sin_left, cos_right, sin_right, BLOCK_H, EMB_DIM) * r
    else:
        y_nope = s_nope
        y_emb = s_emb

    # The inner product is rotation invariant, so it is taken in the rotated basis.
    c = (tl.sum(g_nope * y_nope, axis=1) + tl.sum(g_emb * y_emb, axis=1)) / (NOPE_DIM + EMB_DIM)
    c = c[:, None]
    u_nope = g_nope - c * y_nope
    u_emb = g_emb - c * y_emb

    # Transposed rotation, same pairing as ``_mla_rope_bwd_kernel``.
    u_left, u_right = tl.split(tl.reshape(u_emb, (BLOCK_H, EMB_DIM // 2, 2)))
    dx_1 = u_left * cos_left + u_right * sin_right
    dx_2 = u_right * cos_right - u_left * sin_left
    dx_emb = tl.interleave(dx_1, dx_2) * r

    dx_ptr = DX + row * stride_g_row + heads[:, None] * stride_g_head
    tl.store(dx_ptr + nope_idx, (u_nope * r).to(DX.dtype.element_ty), mask=nope_mask)
    tl.store(dx_ptr + emb_idx, dx_emb.to(DX.dtype.element_ty), mask=head_mask)


_Q_NORM_ROPE_CONFIGS = [
    triton.Config({"BLOCK_H": 1}, num_warps=4),
    triton.Config({"BLOCK_H": 2}, num_warps=4),
    triton.Config({"BLOCK_H": 4}, num_warps=4),
    triton.Config({"BLOCK_H": 4}, num_warps=8),
    triton.Config({"BLOCK_H": 8}, num_warps=8),
]

_autotuned_q_rms_norm_rope_fwd_kernel = triton.autotune(
    configs=_Q_NORM_ROPE_CONFIGS, key=["head_num", "NOPE_DIM", "EMB_DIM", "STORE_RSTD"]
)(_q_rms_norm_rope_fwd_kernel)

# The backward may run in place (DX aliases G), so autotuning must restore it between trials.
_autotuned_q_rms_norm_rope_bwd_kernel = triton.autotune(
    configs=_Q_NORM_ROPE_CONFIGS,
    key=["head_num", "NOPE_DIM", "EMB_DIM", "FROM_INPUT"],
    restore_value=["DX"],
)(_q_rms_norm_rope_bwd_kernel)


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
        batch_size, seq_num = _layout_args(q, cu_seqlens_q)

        x = q.reshape(-1, num_heads, head_dim)
        if x.stride(-1) != 1:
            x = x.contiguous()
        rows = x.shape[0]

        y = torch.empty((*q.shape[:-1], num_heads, head_dim), dtype=q.dtype, device=q.device)
        y_flat = y.view(rows, num_heads, head_dim)
        rstd = (
            torch.empty((rows, num_heads), dtype=torch.float32, device=q.device)
            if needs_grad
            else y_flat
        )
        block_nope = triton.next_power_of_2(max(nope_dim, 1))

        grid = lambda META: (rows, triton.cdiv(num_heads, META["BLOCK_H"]))
        _autotuned_q_rms_norm_rope_fwd_kernel[grid](
            x,
            y_flat,
            rstd,
            cos,
            sin,
            batch_size,
            seq_num,
            cu_seqlens_q,
            cp_rank,
            cp_size,
            x.stride(0),
            x.stride(1),
            y_flat.stride(0),
            y_flat.stride(1),
            cos.stride(0),
            sin.stride(0),
            eps,
            head_num=num_heads,
            NOPE_DIM=nope_dim,
            EMB_DIM=emb_dim,
            BLOCK_NOPE=block_nope,
            STORE_RSTD=needs_grad,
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
        g = grad.view(-1, num_heads, head_dim)
        src = src.reshape(-1, num_heads, head_dim)
        rows = g.shape[0]
        block_nope = triton.next_power_of_2(max(ctx.nope_dim, 1))

        grid = lambda META: (rows, triton.cdiv(num_heads, META["BLOCK_H"]))
        _autotuned_q_rms_norm_rope_bwd_kernel[grid](
            g,
            src,
            rstd,
            g,
            cos,
            sin,
            ctx.batch_size,
            ctx.seq_num,
            ctx.cu_seqlens_q,
            ctx.cp_rank,
            ctx.cp_size,
            g.stride(0),
            g.stride(1),
            src.stride(0),
            src.stride(1),
            cos.stride(0),
            sin.stride(0),
            head_num=num_heads,
            NOPE_DIM=ctx.nope_dim,
            EMB_DIM=ctx.emb_dim,
            BLOCK_NOPE=block_nope,
            FROM_INPUT=not ctx.save_output,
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
