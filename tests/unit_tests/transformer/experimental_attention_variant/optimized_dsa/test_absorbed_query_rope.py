# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Source https://github.com/inclusionAI/megatron-lm/commit/ff74d2a351b1ba02b7144eea28ce92e48d26d5fb
# BSD-3-Clause, see LICENSE.

import pytest
import torch

from megatron.core.models.common.embeddings import apply_rotary_pos_emb
from megatron.core.models.common.embeddings.rotary_pos_embedding import RotaryEmbedding
from megatron.core.transformer.experimental_attention_variant.optimized_dsa.rope import (
    _write_mla_rope_concat,
    _write_mla_rope_grads,
    fused_mla_project_query_rope,
    fused_mla_rope_concat,
)
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.utils import is_torch_min_version
from tests.unit_tests.fusions.test_mla_yarn_rope_apply import (
    FakeCPGroup,
    _make_noncontiguous_leaf,
    dtype_tols,
)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("cp_rank, rounding", [(0, True), (1, True), (1, False)])
@pytest.mark.parametrize("grad_q, grad_w", [(True, True), (False, True), (True, False)])
def test_packed_absorbed_query(cp_rank, rounding, grad_q, grad_w):
    """Check packed queries with optional input and projection weight gradients."""
    torch.manual_seed(506)
    cu = torch.tensor([0, 24, 64], dtype=torch.int32, device="cuda")
    q = torch.randn(32, 8, 96, dtype=torch.bfloat16, device="cuda").requires_grad_(grad_q)
    w = torch.randn(8, 96, 128, dtype=q.dtype, device=q.device)[:, :64].requires_grad_(grad_w)
    theta = torch.randn(64, 32, dtype=q.dtype, device=q.device)
    cos, sin = theta.cos(), theta.sin()
    content, rope = q.split((64, 32), dim=-1)
    ref = fused_mla_rope_concat(
        torch.einsum("thd,hdc->thc", content, w),
        rope,
        cos,
        sin,
        cu,
        cp_rank,
        2,
        round_products=rounding,
    )
    out = fused_mla_project_query_rope(q, w, cos, sin, cu, cp_rank, 2, round_products=rounding)
    dy = torch.randn(8, 32, 160, dtype=q.dtype, device=q.device).transpose(0, 1)
    inputs = tuple(t for t in (q, w) if t.requires_grad)
    assert out.is_contiguous()
    torch.testing.assert_close(out, ref, rtol=0.016, atol=0.03125)
    for graph in (False, True):
        opts = dict(retain_graph=True, create_graph=graph)
        for act, exp in zip(
            torch.autograd.grad(out, inputs, dy, **opts),
            torch.autograd.grad(ref, inputs, dy, **opts),
        ):
            torch.testing.assert_close(act, exp, rtol=0.016, atol=0.03125)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_packed_rope_large_row_offsets():
    """Exercise a single head of a strided 32K x 128 x 576 query across INT32_MAX."""
    rows, stride = 32768, 128 * 576
    # Keep a wrapped negative offset inside the allocation even on regression.
    guard = 1 << 31
    storage = torch.empty(guard + rows * stride, device="cuda", dtype=torch.bfloat16)
    view = storage[guard:].view(rows, stride)
    out = view[:, 512:576].unsqueeze(1)
    out.fill_(17)
    view[:, 511].fill_(19)
    view[:, 576].fill_(19)
    cu = torch.tensor([0, 2 * rows], device="cuda", dtype=torch.int32)
    x = torch.randn_like(out, memory_format=torch.contiguous_format)
    cos = x.new_zeros(2 * rows, 64)
    sin = torch.ones_like(cos)
    _write_mla_rope_concat(x[..., :0], x, out, cos, sin, cu, 0, 2, False, True)
    expected = torch.cat((-x[..., 1::2], x[..., ::2]), dim=-1)
    torch.testing.assert_close(out, expected, rtol=0, atol=0)
    torch.testing.assert_close(view[:, 511], x.new_full((rows,), 19))
    torch.testing.assert_close(view[:, 576], x.new_full((rows,), 19))
    dx = torch.empty_like(x)
    _write_mla_rope_grads(out, dx[..., :0], dx, cos, sin, cu, 0, 2, 1, False, True)
    torch.testing.assert_close(dx, x, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("layout", ["project", "thd", "sbhd"])
@pytest.mark.parametrize("round_products", [False, True])
def test_rotary_double_backward(layout, round_products):
    """Check a rotary-only Hessian-vector product against independent eager operations."""
    torch.manual_seed(215)
    device = "cuda"
    dtype = torch.bfloat16
    shape = (8, 2, 4, 24) if layout == "sbhd" else (16, 4, 24)
    q = torch.randn(shape, device=device, dtype=dtype, requires_grad=True)
    content, rope = q.split((16, 8), dim=-1)
    theta = torch.randn(32, 8, device=device, dtype=dtype)
    cos, sin = theta.cos(), theta.sin()
    if layout == "sbhd":
        cu, rank, size = None, 0, 1
        c, s = cos[:8, None, None, :], sin[:8, None, None, :]
    else:
        cu = torch.tensor([0, 12, 12, 32], device=device, dtype=torch.int32)
        rank, size = 1, 2
        # CP rank 1 owns the two middle quarters of each document.
        pos = list(range(3, 9)) + list(range(5, 15))
        c, s = cos[pos, None, :], sin[pos, None, :]
    if layout == "project":
        weight = torch.randn(4, 16, 32, device=device, dtype=dtype)
        out = fused_mla_project_query_rope(
            q, weight, cos, sin, cu, rank, size, round_products=round_products
        )[..., -8:]
    else:
        first = layout == "thd"
        packed = fused_mla_rope_concat(
            content, rope, cos, sin, cu, rank, size, rope_first=first, round_products=round_products
        )
        out = packed[..., :8] if first else packed[..., -8:]

    even, odd = rope[..., ::2], rope[..., 1::2]
    ref = torch.cat((even, odd), -1) * c + torch.cat((-odd, even), -1) * s
    direction = torch.randn_like(q)
    scale = torch.rand_like(out)

    def derivatives(y):
        loss = (y.float().square() * scale).sum()
        (grad,) = torch.autograd.grad(loss, q, create_graph=True)
        (hvp,) = torch.autograd.grad(grad, q, direction)
        return grad, hvp

    actual, expected = derivatives(out), derivatives(ref)
    assert expected[1][..., 16:].count_nonzero() > 0
    for got, want in zip((out, *actual), (ref, *expected)):
        if round_products:
            torch.testing.assert_close(got, want, rtol=0, atol=0)
        else:
            torch.testing.assert_close(got, want, rtol=0.025, atol=0.0625)


@pytest.mark.experimental
@pytest.mark.internal
@pytest.mark.skipif(not is_torch_min_version("2.5.0"), reason="Requires PyTorch >= 2.5.0")
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("num_heads", [1, 64])
@pytest.mark.parametrize("layout", ["sbhd", "thd", "thd_cp_padding"])
@pytest.mark.parametrize(
    "rope_first, round_products", [(False, False), (False, True), (True, True)]
)
def test_mla_rope_concat_matches_native(layout, num_heads, dtype, rope_first, round_products):
    """Fused packing must match an independent PyTorch RoPE + concat reference."""
    assert fused_mla_rope_concat is not None
    nope_dim = 512
    emb_dim = 64
    config = TransformerConfig(
        num_attention_heads=num_heads,
        num_layers=1,
        rotary_interleaved=False,
        multi_latent_attention=True,
    )

    if layout == "sbhd":
        max_seqlen = 16
        input_shape = (max_seqlen, 2, num_heads)
        cu_seqlens = None
        cp_size, cp_rank = 1, 0
        valid_tokens = input_shape[0] * input_shape[1]
    elif layout == "thd":
        seqlens = [12, 20, 24]
        max_seqlen = max(seqlens)
        cu_seqlens = torch.tensor([0, 12, 32, 56], dtype=torch.int32, device="cuda")
        input_shape = (56, num_heads)
        cp_size, cp_rank = 1, 0
        valid_tokens = input_shape[0]
    else:
        global_seqlens = [16, 24, 32]
        max_seqlen = max(global_seqlens)
        cu_seqlens = torch.tensor([0, 16, 40, 72], dtype=torch.int32, device="cuda")
        cp_size, cp_rank = 2, 1
        valid_tokens = sum(global_seqlens) // cp_size
        input_shape = (valid_tokens + 4, num_heads)

    rotary = RotaryEmbedding(emb_dim, rotary_percent=1.0, rotary_base=10000)
    freqs = rotary(max_seqlen, packed_seq=cu_seqlens is not None)
    cos = freqs.cos().to(device="cuda", dtype=dtype).contiguous()
    sin = freqs.sin().to(device="cuda", dtype=dtype).contiguous()
    nope_values = torch.randn(*input_shape, nope_dim, dtype=dtype, device="cuda")
    rope_values = torch.randn(*input_shape, emb_dim, dtype=dtype, device="cuda")

    native_nope = _make_noncontiguous_leaf(nope_values)
    native_rope = _make_noncontiguous_leaf(rope_values)
    fused_nope = _make_noncontiguous_leaf(nope_values)
    fused_rope = _make_noncontiguous_leaf(rope_values)
    assert not fused_nope.is_contiguous() and not fused_rope.is_contiguous()

    rotated = apply_rotary_pos_emb(
        native_rope,
        freqs,
        config,
        cu_seqlens=cu_seqlens,
        cp_group=FakeCPGroup(cp_size, cp_rank),
        mla_rotary_interleaved=True,
        max_seqlen=max_seqlen if cu_seqlens is not None else None,
    )
    native_output = torch.cat(
        (rotated, native_nope) if rope_first else (native_nope, rotated), dim=-1
    )
    fused_output = fused_mla_rope_concat(
        fused_nope,
        fused_rope,
        cos,
        sin,
        cu_seqlens=cu_seqlens,
        cp_rank=cp_rank,
        cp_size=cp_size,
        rope_first=rope_first,
        round_products=round_products,
    )
    assert fused_output.is_contiguous()

    if layout == "sbhd":
        valid_output = (slice(None),)
    else:
        valid_output = (slice(0, valid_tokens),)
    tols = dict(atol=0, rtol=0) if round_products else dtype_tols(dtype)
    torch.testing.assert_close(
        native_output[valid_output].float(), fused_output[valid_output].float(), **tols
    )

    grad = torch.randn_like(fused_output)
    if layout != "sbhd" and valid_tokens < grad.size(0):
        grad[valid_tokens:] = 0
    native_output.backward(grad)
    fused_output.backward(grad)
    torch.testing.assert_close(native_nope.grad.float(), fused_nope.grad.float(), **tols)
    torch.testing.assert_close(native_rope.grad.float(), fused_rope.grad.float(), **tols)
