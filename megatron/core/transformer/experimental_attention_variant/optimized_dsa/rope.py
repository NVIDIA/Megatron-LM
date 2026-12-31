# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Source https://github.com/inclusionAI/megatron-lm/commit/ff74d2a351b1ba02b7144eea28ce92e48d26d5fb
# BSD-3-Clause, see LICENSE.

"""Packed absorbed query projection and RoPE with optional eager BF16 rounding."""

from typing import Optional

import torch

from megatron.core.fusions.fused_mla_yarn_rope_apply import _get_thd_token_idx, tl, triton


@triton.jit
def _rounded_rope_product(x, y):
    # Eager BF16 multiplication rounds each product before the two terms are added.
    # Express this explicitly so code generation cannot contract either term into an FMA.
    return (x.to(tl.float32) * y.to(tl.float32)).to(x.dtype).to(tl.float32)


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_H": 1}),
        triton.Config({"BLOCK_H": 2}),
        triton.Config({"BLOCK_H": 4}),
        triton.Config({"BLOCK_H": 8}),
        triton.Config({"BLOCK_H": 16}),
        triton.Config({"BLOCK_H": 32}),
        triton.Config({"BLOCK_H": 64}),
        triton.Config({"BLOCK_H": 128}),
    ],
    key=["nope_dim", "emb_dim", "head_num"],
)
@triton.jit
def _mla_rope_concat_fwd_kernel(
    NOPE,
    ROPE,
    OUTPUT,
    COS,
    SIN,
    nope_dim: tl.constexpr,
    emb_dim: tl.constexpr,
    head_num: tl.constexpr,
    batch_size,
    seq_num,
    cu_seqlens,
    stride_nope_seq,
    stride_nope_batch,
    stride_nope_head,
    stride_nope_dim,
    stride_rope_seq,
    stride_rope_batch,
    stride_rope_head,
    stride_rope_dim,
    stride_output_seq,
    stride_output_head,
    stride_cos_seq,
    stride_sin_seq,
    cp_rank,
    cp_size,
    IS_THD: tl.constexpr,
    ROPE_FIRST: tl.constexpr,
    ROUND_PRODUCTS: tl.constexpr,
    NOPE_BLOCK: tl.constexpr,
    ROT_BLOCK: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Concatenate the non-RoPE part with a rotated positional part."""
    pid_m = tl.program_id(axis=0).to(tl.int64)
    pid_head = tl.program_id(axis=1)

    if IS_THD:
        token_idx = _get_thd_token_idx(cu_seqlens, pid_m, seq_num, cp_rank, cp_size)
        nope_row = NOPE + pid_m * stride_nope_seq
        rope_row = ROPE + pid_m * stride_rope_seq
    else:
        seq_idx = pid_m // batch_size
        batch_idx = pid_m % batch_size
        token_idx = seq_idx
        nope_row = NOPE + seq_idx * stride_nope_seq + batch_idx * stride_nope_batch
        rope_row = ROPE + seq_idx * stride_rope_seq + batch_idx * stride_rope_batch

    head_idx = pid_head * BLOCK_H + tl.arange(0, BLOCK_H)
    head_mask = head_idx < head_num

    nope_idx = tl.arange(0, NOPE_BLOCK)
    nope_mask = head_mask[:, None] & (nope_idx[None, :] < nope_dim)
    nope_offsets = head_idx[:, None] * stride_nope_head + nope_idx[None, :] * stride_nope_dim
    nope = tl.load(nope_row + nope_offsets, mask=nope_mask)

    rope_idx = tl.arange(0, ROT_BLOCK)
    rope_mask = head_mask[:, None] & (rope_idx[None, :] < emb_dim // 2)
    rope_base = head_idx[:, None] * stride_rope_head
    rope_pair = rope_idx[None, :] * 2 * stride_rope_dim
    x_1 = tl.load(rope_row + rope_base + rope_pair, mask=rope_mask)
    x_2 = tl.load(rope_row + rope_base + rope_pair + stride_rope_dim, mask=rope_mask)

    cos_left = tl.load(COS + token_idx * stride_cos_seq + rope_idx, mask=rope_idx < emb_dim // 2)
    sin_left = tl.load(SIN + token_idx * stride_sin_seq + rope_idx, mask=rope_idx < emb_dim // 2)
    cos_right = tl.load(
        COS + token_idx * stride_cos_seq + emb_dim // 2 + rope_idx, mask=rope_idx < emb_dim // 2
    )
    sin_right = tl.load(
        SIN + token_idx * stride_sin_seq + emb_dim // 2 + rope_idx, mask=rope_idx < emb_dim // 2
    )
    if ROUND_PRODUCTS:
        # Eager BF16 pointwise multiplication rounds before the addition.
        x_left = _rounded_rope_product(x_1, cos_left[None, :]) - _rounded_rope_product(
            x_2, sin_left[None, :]
        )
        x_right = _rounded_rope_product(x_2, cos_right[None, :]) + _rounded_rope_product(
            x_1, sin_right[None, :]
        )
    else:
        x_left = x_1 * cos_left[None, :] - x_2 * sin_left[None, :]
        x_right = x_2 * cos_right[None, :] + x_1 * sin_right[None, :]

    output_row = OUTPUT + pid_m * stride_output_seq
    output_base = head_idx[:, None] * stride_output_head
    output_nope_offsets = output_base + (emb_dim if ROPE_FIRST else 0) + nope_idx[None, :]
    tl.store(output_row + output_nope_offsets, nope, mask=nope_mask)
    output_rope_offsets = output_base + (0 if ROPE_FIRST else nope_dim) + rope_idx[None, :]
    tl.store(output_row + output_rope_offsets, x_left, mask=rope_mask)
    tl.store(output_row + output_rope_offsets + emb_dim // 2, x_right, mask=rope_mask)


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_H": 1}),
        triton.Config({"BLOCK_H": 2}),
        triton.Config({"BLOCK_H": 4}),
        triton.Config({"BLOCK_H": 8}),
        triton.Config({"BLOCK_H": 16}),
        triton.Config({"BLOCK_H": 32}),
        triton.Config({"BLOCK_H": 64}),
        triton.Config({"BLOCK_H": 128}),
    ],
    key=["nope_dim", "emb_dim", "head_num"],
)
@triton.jit
def _mla_rope_concat_bwd_kernel(
    DOUTPUT,
    DNOPE,
    DROPE,
    COS,
    SIN,
    nope_dim: tl.constexpr,
    emb_dim: tl.constexpr,
    head_num: tl.constexpr,
    batch_size,
    seq_num,
    cu_seqlens,
    stride_doutput_seq,
    stride_doutput_head,
    stride_dnope_seq,
    stride_dnope_head,
    stride_drope_seq,
    stride_drope_head,
    stride_cos_seq,
    stride_sin_seq,
    cp_rank,
    cp_size,
    IS_THD: tl.constexpr,
    ROPE_FIRST: tl.constexpr,
    ROUND_PRODUCTS: tl.constexpr,
    NOPE_BLOCK: tl.constexpr,
    ROT_BLOCK: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Split the output gradient and apply the inverse rotation."""
    pid_m = tl.program_id(axis=0).to(tl.int64)
    pid_head = tl.program_id(axis=1)

    if IS_THD:
        token_idx = _get_thd_token_idx(cu_seqlens, pid_m, seq_num, cp_rank, cp_size)
    else:
        token_idx = pid_m // batch_size

    head_idx = pid_head * BLOCK_H + tl.arange(0, BLOCK_H)
    head_mask = head_idx < head_num
    doutput_row = DOUTPUT + pid_m * stride_doutput_seq
    doutput_base = head_idx[:, None] * stride_doutput_head

    nope_idx = tl.arange(0, NOPE_BLOCK)
    nope_mask = head_mask[:, None] & (nope_idx[None, :] < nope_dim)
    nope_offsets = doutput_base + (emb_dim if ROPE_FIRST else 0) + nope_idx[None, :]
    dnope = tl.load(doutput_row + nope_offsets, mask=nope_mask)
    dnope_row = DNOPE + pid_m * stride_dnope_seq
    dnope_offsets = head_idx[:, None] * stride_dnope_head + nope_idx[None, :]
    tl.store(dnope_row + dnope_offsets, dnope, mask=nope_mask)

    rope_idx = tl.arange(0, ROT_BLOCK)
    rope_mask = head_mask[:, None] & (rope_idx[None, :] < emb_dim // 2)
    rope_offsets = doutput_base + (0 if ROPE_FIRST else nope_dim) + rope_idx[None, :]
    dx_left = tl.load(doutput_row + rope_offsets, mask=rope_mask)
    dx_right = tl.load(doutput_row + rope_offsets + emb_dim // 2, mask=rope_mask)

    cos_left = tl.load(COS + token_idx * stride_cos_seq + rope_idx, mask=rope_idx < emb_dim // 2)
    sin_left = tl.load(SIN + token_idx * stride_sin_seq + rope_idx, mask=rope_idx < emb_dim // 2)
    cos_right = tl.load(
        COS + token_idx * stride_cos_seq + emb_dim // 2 + rope_idx, mask=rope_idx < emb_dim // 2
    )
    sin_right = tl.load(
        SIN + token_idx * stride_sin_seq + emb_dim // 2 + rope_idx, mask=rope_idx < emb_dim // 2
    )
    if ROUND_PRODUCTS:
        dx_1 = _rounded_rope_product(dx_left, cos_left[None, :]) + _rounded_rope_product(
            dx_right, sin_right[None, :]
        )
        dx_2 = _rounded_rope_product(dx_right, cos_right[None, :]) - _rounded_rope_product(
            dx_left, sin_left[None, :]
        )
    else:
        dx_1 = dx_left * cos_left[None, :] + dx_right * sin_right[None, :]
        dx_2 = -dx_left * sin_left[None, :] + dx_right * cos_right[None, :]

    drope_row = DROPE + pid_m * stride_drope_seq
    drope_base = head_idx[:, None] * stride_drope_head
    drope_pair = rope_idx[None, :] * 2
    tl.store(drope_row + drope_base + drope_pair, dx_1, mask=rope_mask)
    tl.store(drope_row + drope_base + drope_pair + 1, dx_2, mask=rope_mask)


def _write_mla_rope_concat(
    nope, rope, output, cos, sin, cu_seqlens, cp_rank, cp_size, rope_first, round_products
):
    """Write into a flat token-major destination. A zero-width prefix writes only RoPE."""
    total_seqlen, nheads, _ = output.shape
    nope_dim, emb_dim = nope.size(-1), rope.size(-1)
    is_thd = rope.ndim == 3
    if is_thd:
        batch_size, seq_num = 1, len(cu_seqlens) - 1
        nope_strides = (nope.stride(0), 0, nope.stride(1), nope.stride(2))
        rope_strides = (rope.stride(0), 0, rope.stride(1), rope.stride(2))
    else:
        batch_size, seq_num = rope.size(1), 0
        assert cu_seqlens is None
        nope_strides, rope_strides = nope.stride(), rope.stride()
    grid = lambda META: (total_seqlen, triton.cdiv(nheads, META["BLOCK_H"]))
    _mla_rope_concat_fwd_kernel[grid](
        nope,
        rope,
        output,
        cos,
        sin,
        nope_dim,
        emb_dim,
        nheads,
        batch_size,
        seq_num,
        cu_seqlens,
        *nope_strides,
        *rope_strides,
        output.stride(0),
        output.stride(1),
        cos.stride(0),
        sin.stride(0),
        cp_rank,
        cp_size,
        IS_THD=is_thd,
        ROPE_FIRST=rope_first,
        ROUND_PRODUCTS=round_products,
        enable_fp_fusion=not round_products,
        NOPE_BLOCK=triton.next_power_of_2(max(1, nope_dim)),
        ROT_BLOCK=triton.next_power_of_2(emb_dim // 2),
    )


def _write_mla_rope_grads(
    grad_output,
    dnope,
    drope,
    cos,
    sin,
    cu_seqlens,
    cp_rank,
    cp_size,
    batch_size,
    rope_first,
    round_products,
):
    """Write both gradients, optionally rotating directly into a suffix of a larger tensor."""
    total_seqlen, nheads, _ = grad_output.shape
    nope_dim, emb_dim = dnope.size(-1), drope.size(-1)
    is_thd = cu_seqlens is not None
    seq_num = len(cu_seqlens) - 1 if is_thd else 0
    grid = lambda META: (total_seqlen, triton.cdiv(nheads, META["BLOCK_H"]))
    _mla_rope_concat_bwd_kernel[grid](
        grad_output,
        dnope,
        drope,
        cos,
        sin,
        nope_dim,
        emb_dim,
        nheads,
        batch_size,
        seq_num,
        cu_seqlens,
        grad_output.stride(0),
        grad_output.stride(1),
        dnope.stride(0),
        dnope.stride(1),
        drope.stride(0),
        drope.stride(1),
        cos.stride(0),
        sin.stride(0),
        cp_rank,
        cp_size,
        IS_THD=is_thd,
        ROPE_FIRST=rope_first,
        ROUND_PRODUCTS=round_products,
        enable_fp_fusion=not round_products,
        NOPE_BLOCK=triton.next_power_of_2(max(1, nope_dim)),
        ROT_BLOCK=triton.next_power_of_2(emb_dim // 2),
    )


class _MLARoPEAdjoint(torch.autograd.Function):
    """Apply the rotary transpose with a differentiable dependence on the upstream gradient."""

    @staticmethod
    def forward(ctx, grad, cos, sin, cu, cp_rank, cp_size, round_products):
        """Apply the transpose rotation to a THD or SBHD gradient."""
        ctx.save_for_backward(cos, sin, cu)
        ctx.cp_rank, ctx.cp_size, ctx.round_products = cp_rank, cp_size, round_products
        batch_size = grad.size(1) if grad.ndim == 4 else 1
        flat = grad.flatten(0, 1) if grad.ndim == 4 else grad
        result = torch.empty_like(flat, memory_format=torch.contiguous_format)
        _write_mla_rope_grads(
            flat,
            result[..., :0],
            result,
            cos,
            sin,
            cu,
            cp_rank,
            cp_size,
            batch_size,
            False,
            round_products,
        )
        return result.view_as(grad)

    @staticmethod
    def backward(ctx, grad):
        """Rotate the incoming second derivative using the same position mapping."""
        # For fixed rotary tables the transpose's VJP is the original rotation.
        cos, sin, cu = ctx.saved_tensors
        rotated = fused_mla_rope_concat(
            grad[..., :0],
            grad,
            cos,
            sin,
            cu,
            ctx.cp_rank,
            ctx.cp_size,
            round_products=ctx.round_products,
        )
        return rotated, None, None, None, None, None, None


class _FusedMLARoPEConcat(torch.autograd.Function):
    """Autograd wrapper for fused MLA packing and RoPE."""

    @staticmethod
    def forward(
        ctx, nope, rope, cos, sin, cu_seqlens, cp_rank, cp_size, rope_first, round_products
    ):
        """Pack non-positional and RoPE channels while applying rotary embeddings."""
        assert nope.ndim in (3, 4)
        assert rope.ndim == nope.ndim
        assert nope.shape[:-1] == rope.shape[:-1]
        assert nope.dtype == rope.dtype
        assert nope.device == rope.device == cos.device == sin.device
        assert cos.stride(-1) == 1 and sin.stride(-1) == 1

        is_thd = nope.ndim == 3
        nheads, nope_dim = nope.shape[-2:]
        emb_dim = rope.size(-1)
        assert emb_dim % 4 == 0
        output = nope.new_empty(*nope.shape[:-1], nope_dim + emb_dim)
        flat_output = output.view(-1, nheads, nope_dim + emb_dim)
        _write_mla_rope_concat(
            nope,
            rope,
            flat_output,
            cos,
            sin,
            cu_seqlens,
            cp_rank,
            cp_size,
            rope_first,
            round_products,
        )
        ctx.save_for_backward(cos, sin)
        ctx.input_shape = nope.shape
        ctx.cu_seqlens = cu_seqlens
        ctx.cp_rank = cp_rank
        ctx.cp_size = cp_size
        ctx.nope_dim = nope_dim
        ctx.emb_dim = emb_dim
        ctx.is_thd = is_thd
        ctx.rope_first = rope_first
        ctx.round_products = round_products
        return output

    @staticmethod
    def backward(ctx, grad_output):
        """Compute gradients for the packed non-positional and RoPE inputs."""
        cos, sin = ctx.saved_tensors
        grad_output = grad_output.contiguous()
        if torch.is_grad_enabled():
            if ctx.rope_first:
                dy, dnope = grad_output.split((ctx.emb_dim, ctx.nope_dim), dim=-1)
            else:
                dnope, dy = grad_output.split((ctx.nope_dim, ctx.emb_dim), dim=-1)
            drope = _MLARoPEAdjoint.apply(
                dy, cos, sin, ctx.cu_seqlens, ctx.cp_rank, ctx.cp_size, ctx.round_products
            )
            return dnope, drope, None, None, None, None, None, None, None

        if ctx.is_thd:
            total_seqlen, nheads, _ = grad_output.shape
            batch_size = 1
        else:
            max_seqlen, batch_size, nheads, _ = grad_output.shape
            total_seqlen = max_seqlen * batch_size
            grad_output = grad_output.view(total_seqlen, nheads, -1)

        dnope = grad_output.new_empty(total_seqlen, nheads, ctx.nope_dim)
        drope = grad_output.new_empty(total_seqlen, nheads, ctx.emb_dim)
        _write_mla_rope_grads(
            grad_output,
            dnope,
            drope,
            cos,
            sin,
            ctx.cu_seqlens,
            ctx.cp_rank,
            ctx.cp_size,
            batch_size,
            ctx.rope_first,
            ctx.round_products,
        )
        dnope = dnope.view(ctx.input_shape)
        drope = drope.view(*ctx.input_shape[:-1], ctx.emb_dim)
        return dnope, drope, None, None, None, None, None, None, None


class _PackedAbsorbedQuery(torch.autograd.Function):
    """Write the content GEMM and rotary channels into disjoint slices of Q and dQ."""

    @staticmethod
    def forward(ctx, q, weight, cos, sin, cu, cp_rank, cp_size, round_products):
        """Project content and rotate the remaining query channels."""
        tokens, heads, channels = q.shape
        content, latent = weight.shape[1:]
        rope = q[..., content:]
        output = q.new_empty(tokens, heads, latent + channels - content)
        torch.bmm(
            q[..., :content].transpose(0, 1), weight, out=output[..., :latent].transpose(0, 1)
        )
        _write_mla_rope_concat(
            rope[..., :0],
            rope,
            output[..., latent:],
            cos,
            sin,
            cu,
            cp_rank,
            cp_size,
            False,
            round_products,
        )
        ctx.save_for_backward(q, weight, cos, sin, cu)
        ctx.cp_rank, ctx.cp_size, ctx.round_products = cp_rank, cp_size, round_products
        return output

    @staticmethod
    def backward(ctx, grad_output):
        """Differentiate the projection and rotation, sharing the query gradient buffer."""
        q, weight, cos, sin, cu = ctx.saved_tensors
        content, latent = weight.shape[1:]
        grad_output = grad_output.contiguous()
        grad_content = grad_output[..., :latent].transpose(0, 1)
        dq = dw = None
        if ctx.needs_input_grad[0]:
            if torch.is_grad_enabled():
                # out= cannot build a higher-order gradient graph.
                dcontent = torch.bmm(grad_content, weight.transpose(1, 2)).transpose(0, 1)
                drope = _MLARoPEAdjoint.apply(
                    grad_output[..., latent:],
                    cos,
                    sin,
                    cu,
                    ctx.cp_rank,
                    ctx.cp_size,
                    ctx.round_products,
                )
                dq = torch.cat((dcontent, drope), dim=-1)
            else:
                dq = torch.empty_like(q, memory_format=torch.contiguous_format)
                torch.bmm(
                    grad_content, weight.transpose(1, 2), out=dq[..., :content].transpose(0, 1)
                )
                drope = dq[..., content:]
                _write_mla_rope_grads(
                    grad_output[..., latent:],
                    drope[..., :0],
                    drope,
                    cos,
                    sin,
                    cu,
                    ctx.cp_rank,
                    ctx.cp_size,
                    1,
                    False,
                    ctx.round_products,
                )
        if ctx.needs_input_grad[1]:
            x = q[..., :content].transpose(0, 1)
            dw = torch.bmm(x.transpose(1, 2), grad_content)
        return dq, dw, None, None, None, None, None, None


def fused_mla_project_query_rope(
    q, weight, cos, sin, cu, cp_rank, cp_size, *, round_products=False
):
    """Absorb the key projection into the query and rotate its positional channels."""
    assert q.size(-2) == weight.size(0)
    assert (q.size(-1) - weight.size(1)) % 4 == 0
    if (
        q.ndim == 3
        and q.is_cuda
        and q.dtype == weight.dtype == torch.bfloat16
        and cu is not None
        and q.stride(-1) == cos.stride(-1) == sin.stride(-1) == 1
        and (not torch.is_autocast_enabled() or torch.get_autocast_dtype("cuda") == q.dtype)
    ):
        return _PackedAbsorbedQuery.apply(q, weight, cos, sin, cu, cp_rank, cp_size, round_products)
    content, rope = q.split((weight.size(1), q.size(-1) - weight.size(1)), dim=-1)
    projected = torch.einsum("...nd,ndk->...nk", content, weight)
    return fused_mla_rope_concat(
        projected, rope, cos, sin, cu, cp_rank, cp_size, round_products=round_products
    )


def fused_mla_rope_concat(
    nope: torch.Tensor,
    rope: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    cu_seqlens: Optional[torch.Tensor] = None,
    cp_rank: int = 0,
    cp_size: int = 1,
    *,
    rope_first: bool = False,
    round_products: bool = False,
) -> torch.Tensor:
    """Pack MLA's non-positional and positional parts while applying RoPE.

    ``nope`` and ``rope`` may use arbitrary input strides. The returned SBHD
    or THD tensor is contiguous and stores the rotated positional channels
    after the non-positional channels unless ``rope_first`` is set.
    ``round_products`` matches the intermediate rounding of eager BF16 RoPE.
    """
    return _FusedMLARoPEConcat.apply(
        nope, rope, cos, sin, cu_seqlens, cp_rank, cp_size, rope_first, round_products
    )
