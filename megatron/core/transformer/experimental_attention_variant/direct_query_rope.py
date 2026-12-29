# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Source https://github.com/inclusionAI/megatron-lm/commit/ff74d2a351b1ba02b7144eea28ce92e48d26d5fb
# Adapted from yuzhongw-nvidia's NVIDIA/Megatron-LM PR #10807 at
# b44f1027146b116ecc0e8770cc415ee4415aae5c, optimized_dsa/rope.py.
# BSD-3-Clause, see LICENSE.

"""Packed absorbed-query projection with direct writes to the Q and dQ allocations.

Specialize the PR's zero-width prefix kernels for THD and the native fused
RoPE rounding policy. The original MLA position helper owns CP and padding.
"""

import torch

from megatron.core.fusions.fused_mla_yarn_rope_apply import _get_thd_token_idx, tl, triton


def _configs():
    return [triton.Config({"BLOCK_H": h}) for h in (1, 2, 4, 8, 16, 32, 64, 128)]


@triton.autotune(configs=_configs(), key=["emb_dim", "head_num"])
@triton.jit
def _direct_query_rope_fwd_kernel(
    X,
    Y,
    COS,
    SIN,
    cu,
    seq_num,
    cp_rank,
    cp_size,
    x_row,
    x_head,
    y_row,
    y_head,
    cos_row,
    sin_row,
    emb_dim: tl.constexpr,
    head_num: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    token = _get_thd_token_idx(cu, row, seq_num, cp_rank, cp_size)
    h = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = h[:, None] < head_num
    i = tl.arange(0, emb_dim // 2)
    src = X + row * x_row + h[:, None] * x_head + i[None, :] * 2
    x_1 = tl.load(src, mask=mask)
    x_2 = tl.load(src + 1, mask=mask)
    cos_left = tl.load(COS + token * cos_row + i)
    sin_left = tl.load(SIN + token * sin_row + i)
    cos_right = tl.load(COS + token * cos_row + emb_dim // 2 + i)
    sin_right = tl.load(SIN + token * sin_row + emb_dim // 2 + i)
    left = x_1 * cos_left[None, :] - x_2 * sin_left[None, :]
    right = x_2 * cos_right[None, :] + x_1 * sin_right[None, :]
    dst = Y + row * y_row + h[:, None] * y_head + i[None, :]
    tl.store(dst, left, mask=mask)
    tl.store(dst + emb_dim // 2, right, mask=mask)


@triton.autotune(configs=_configs(), key=["emb_dim", "head_num"])
@triton.jit
def _direct_query_rope_bwd_kernel(
    DY,
    DX,
    COS,
    SIN,
    cu,
    seq_num,
    cp_rank,
    cp_size,
    dy_row,
    dy_head,
    dx_row,
    dx_head,
    cos_row,
    sin_row,
    emb_dim: tl.constexpr,
    head_num: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    token = _get_thd_token_idx(cu, row, seq_num, cp_rank, cp_size)
    h = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = h[:, None] < head_num
    i = tl.arange(0, emb_dim // 2)
    src = DY + row * dy_row + h[:, None] * dy_head + i[None, :]
    left = tl.load(src, mask=mask)
    right = tl.load(src + emb_dim // 2, mask=mask)
    cos_left = tl.load(COS + token * cos_row + i)
    sin_left = tl.load(SIN + token * sin_row + i)
    cos_right = tl.load(COS + token * cos_row + emb_dim // 2 + i)
    sin_right = tl.load(SIN + token * sin_row + emb_dim // 2 + i)
    dx_1 = left * cos_left[None, :] + right * sin_right[None, :]
    dx_2 = -left * sin_left[None, :] + right * cos_right[None, :]
    dst = DX + row * dx_row + h[:, None] * dx_head + i[None, :] * 2
    tl.store(dst, dx_1, mask=mask)
    tl.store(dst + 1, dx_2, mask=mask)


def _rotate_into(x, y, cos, sin, cu, cp_rank, cp_size, *, adjoint):
    """The two suffix views can have different token and head strides."""
    tokens, heads, width = x.shape
    kernel = _direct_query_rope_bwd_kernel if adjoint else _direct_query_rope_fwd_kernel
    grid = lambda meta: (tokens, triton.cdiv(heads, meta["BLOCK_H"]))
    kernel[grid](
        x,
        y,
        cos,
        sin,
        cu,
        cu.numel() - 1,
        cp_rank,
        cp_size,
        x.stride(0),
        x.stride(1),
        y.stride(0),
        y.stride(1),
        cos.stride(0),
        sin.stride(0),
        emb_dim=width,
        head_num=heads,
        enable_fp_fusion=True,
    )


class _RotaryPart(torch.autograd.Function):
    """Keep higher-order derivatives differentiable without an out= GEMM."""

    @staticmethod
    def forward(ctx, x, cos, sin, cu, cp_rank, cp_size, adjoint):
        """Apply rotary embedding to the packed channels."""
        ctx.save_for_backward(cos, sin, cu)
        ctx.options = cp_rank, cp_size, adjoint
        y = torch.empty_like(x, memory_format=torch.contiguous_format)
        _rotate_into(x.contiguous(), y, cos, sin, cu, cp_rank, cp_size, adjoint=adjoint)
        return y

    @staticmethod
    def backward(ctx, grad):
        """Apply the adjoint to the packed rotary channels."""
        rank, size, adjoint = ctx.options
        dx = _RotaryPart.apply(grad, *ctx.saved_tensors, rank, size, not adjoint)
        return dx, None, None, None, None, None, None


class _PackedAbsorbedQuery(torch.autograd.Function):
    """Absorb the K projection and rotate the query into disjoint output slices."""

    @staticmethod
    def forward(ctx, q, weight, cos, sin, cu, cp_rank, cp_size):
        """Project and rotate directly into the absorbed query layout."""
        tokens, heads, channels = q.shape
        content, latent = weight.shape[1:]
        output = q.new_empty(tokens, heads, latent + channels - content)
        torch.bmm(
            q[..., :content].transpose(0, 1), weight, out=output[..., :latent].transpose(0, 1)
        )
        _rotate_into(
            q[..., content:], output[..., latent:], cos, sin, cu, cp_rank, cp_size, adjoint=False
        )
        ctx.save_for_backward(q, weight, cos, sin, cu)
        ctx.cp_rank, ctx.cp_size = cp_rank, cp_size
        return output

    @staticmethod
    def backward(ctx, grad_output):
        """Return the input and projection gradients in their original layouts."""
        q, weight, cos, sin, cu = ctx.saved_tensors
        content, latent = weight.shape[1:]
        grad_output = grad_output.contiguous()
        grad_content = grad_output[..., :latent].transpose(0, 1)
        dq = dw = None
        if ctx.needs_input_grad[0]:
            if torch.is_grad_enabled():
                dcontent = torch.bmm(grad_content, weight.transpose(1, 2)).transpose(0, 1)
                drope = _RotaryPart.apply(
                    grad_output[..., latent:], cos, sin, cu, ctx.cp_rank, ctx.cp_size, True
                )
                dq = torch.cat((dcontent, drope), dim=-1)
            else:
                dq = torch.empty_like(q, memory_format=torch.contiguous_format)
                torch.bmm(
                    grad_content, weight.transpose(1, 2), out=dq[..., :content].transpose(0, 1)
                )
                _rotate_into(
                    grad_output[..., latent:],
                    dq[..., content:],
                    cos,
                    sin,
                    cu,
                    ctx.cp_rank,
                    ctx.cp_size,
                    adjoint=True,
                )
        if ctx.needs_input_grad[1]:
            x = q[..., :content].transpose(0, 1)
            dw = torch.bmm(x.transpose(1, 2), grad_content)
        return dq, dw, None, None, None, None, None


def fused_mla_project_query_rope(q, weight, cos, sin, cu, cp_rank, cp_size):
    """Require the packed BF16 training path. Native MLA validates the CP layout."""
    if not (
        q.ndim == weight.ndim == 3
        and q.size(1) == weight.size(0)
        and q.size(0) > 0
        and weight.size(1) > 0
        and weight.size(2) > 0
        and q.is_cuda
        and q.dtype == weight.dtype == torch.bfloat16
        and q.device == weight.device == cos.device == sin.device == cu.device
        and cu.ndim == 1
        and cu.numel() >= 2
        and cu.dtype == torch.int32
        and cu.is_contiguous()
        and 0 <= cp_rank < cp_size
        and cos.shape == sin.shape
        and cos.ndim >= 2
        and cos.shape[-1] == q.size(-1) - weight.size(1) == 64
        and q.stride(-1) == cos.stride(-1) == sin.stride(-1) == 1
        and not (cos.requires_grad or sin.requires_grad)
        and (not torch.is_autocast_enabled() or torch.get_autocast_dtype("cuda") == q.dtype)
    ):
        raise ValueError(
            "Direct MLA query RoPE requires packed CUDA BF16 Q/K and 64 rotary channels"
        )
    return _PackedAbsorbedQuery.apply(q, weight, cos, sin, cu, cp_rank, cp_size)
