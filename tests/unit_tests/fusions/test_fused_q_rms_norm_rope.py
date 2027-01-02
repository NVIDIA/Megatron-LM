# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Parity tests for the fused DSv4 query RMSNorm + MLA RoPE kernel pair."""

import pytest
import torch

from megatron.core.utils import is_torch_min_version

try:
    from megatron.core.fusions.fused_mla_yarn_rope_apply import HAVE_TRITON, fused_mla_rope_inplace
    from megatron.core.fusions.fused_q_rms_norm_rope import fused_q_rms_norm_rope
except ImportError:
    HAVE_TRITON = False
    fused_mla_rope_inplace = None
    fused_q_rms_norm_rope = None

_EPS = 1e-6

pytestmark = [
    pytest.mark.experimental,
    pytest.mark.internal,
    pytest.mark.skipif(not is_torch_min_version("2.5.0"), reason="Requires PyTorch >= 2.5.0"),
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available"),
    pytest.mark.skipif(not HAVE_TRITON, reason="Triton not available"),
]


def _rope_tables(max_seq_len, emb_dim, dtype):
    """Pure-rotation tables in the ``[max_seq_len, 1, 1, emb_dim]`` layout DSv4 caches."""
    angles = torch.randn(max_seq_len, emb_dim // 2, device="cuda", dtype=torch.float32) * 3.0
    cos = torch.cat((angles.cos(), angles.cos()), dim=-1)
    sin = torch.cat((angles.sin(), angles.sin()), dim=-1)
    shape = (max_seq_len, 1, 1, emb_dim)
    return cos.to(dtype).view(shape), sin.to(dtype).view(shape)


def _thd_positions(cu_seqlens, rows):
    """Position of every packed row within its sequence; rows past the end get position 0."""
    positions = torch.zeros(rows, dtype=torch.long)
    cu = cu_seqlens.tolist()
    for start, end in zip(cu[:-1], cu[1:]):
        positions[start:end] = torch.arange(end - start)
    return positions.cuda()


def _reference(q, cos, sin, num_heads, nope_dim, emb_dim, positions):
    """FP32 eager norm + RoPE with the interleaved layout of ``remove_interleaving=True``."""
    head_dim = nope_dim + emb_dim
    x = q.float().reshape(-1, num_heads, head_dim)
    rstd = torch.rsqrt(x.square().mean(-1, keepdim=True) + _EPS)
    cos_t = cos.reshape(cos.shape[0], emb_dim).float()[positions][:, None, :]
    sin_t = sin.reshape(sin.shape[0], emb_dim).float()[positions][:, None, :]
    half = emb_dim // 2
    nope, pe = x[..., :nope_dim], x[..., nope_dim:]
    x_1, x_2 = pe[..., 0::2], pe[..., 1::2]
    left = x_1 * cos_t[..., :half] - x_2 * sin_t[..., :half]
    right = x_1 * sin_t[..., half:] + x_2 * cos_t[..., half:]
    pe_out = torch.stack((left, right), dim=-1).flatten(-2)
    out = torch.cat((nope, pe_out), dim=-1) * rstd
    return out.reshape(*q.shape[:-1], num_heads, head_dim)


def _make_input(layout, seq_len, batch, num_heads, head_dim, dtype, non_contiguous):
    """Leaf tensor plus the (possibly strided) query view the kernel consumes."""
    width = num_heads * head_dim
    lead = (seq_len, batch) if layout == "sbhd" else (seq_len,)
    if non_contiguous:
        # Row stride wider than the head span; the last dim stays unit-stride.
        base = torch.randn(*lead, width + 32, device="cuda", dtype=dtype, requires_grad=True)
        return base, base[..., :width]
    base = torch.randn(*lead, width, device="cuda", dtype=dtype, requires_grad=True)
    return base, base


def _make_grad(shape, non_contiguous, dtype):
    if non_contiguous:
        return torch.randn(*shape[:-2], shape[-1], shape[-2], device="cuda", dtype=dtype).transpose(
            -1, -2
        )
    return torch.randn(*shape, device="cuda", dtype=dtype)


_SHAPES = [
    # (seq_len, batch, num_heads, nope_dim, emb_dim)
    (16, 2, 4, 448, 64),  # DSv4 head: 448 nope + 64 rope
    (33, 1, 16, 32, 32),  # DSv4 unit-test head; seq not a multiple of anything
    (9, 3, 3, 96, 32),  # head count not a multiple of BLOCK_H, non power-of-two nope
]


@pytest.mark.parametrize("non_contiguous", [False, True])
@pytest.mark.parametrize("save_output", [True, False])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("shape", _SHAPES)
def test_sbhd_matches_fp32_reference(shape, dtype, save_output, non_contiguous):
    """Forward and backward match an FP32 autograd reference in SBHD layout."""
    torch.manual_seed(0)
    seq_len, batch, num_heads, nope_dim, emb_dim = shape
    head_dim = nope_dim + emb_dim
    cos, sin = _rope_tables(seq_len + 5, emb_dim, dtype)
    base, q = _make_input("sbhd", seq_len, batch, num_heads, head_dim, dtype, non_contiguous)
    positions = torch.arange(seq_len, device="cuda").repeat_interleave(batch)

    out = fused_q_rms_norm_rope(
        q, cos, sin, num_heads, nope_dim, emb_dim, _EPS, save_output=save_output
    )
    ref_base = base.detach().float().requires_grad_(True)
    ref_q = ref_base[..., : num_heads * head_dim]
    ref = _reference(ref_q, cos, sin, num_heads, nope_dim, emb_dim, positions)

    assert out.shape == (seq_len, batch, num_heads, head_dim)
    assert out.dtype == dtype
    fwd_tol = dict(atol=1e-5, rtol=1e-5) if dtype == torch.float32 else dict(atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(out.float(), ref, **fwd_tol)

    grad = _make_grad(out.shape, non_contiguous, dtype)
    # The fused backward overwrites a contiguous incoming gradient; keep a copy.
    grad_ref = grad.detach().float().clone()
    out.backward(grad)
    ref.backward(grad_ref)
    bwd_tol = dict(atol=1e-4, rtol=1e-4) if dtype == torch.float32 else dict(atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(base.grad.float(), ref_base.grad, **bwd_tol)


@pytest.mark.parametrize("save_output", [True, False])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("non_contiguous", [False, True])
@pytest.mark.parametrize("num_heads", [5, 16])
def test_thd_matches_fp32_reference(num_heads, non_contiguous, dtype, save_output):
    """THD rows take their position from cu_seqlens; padding rows past the end use position 0."""
    torch.manual_seed(1)
    nope_dim, emb_dim = 448, 64
    head_dim = nope_dim + emb_dim
    # Includes an empty sequence and four padding rows after cu_seqlens[-1].
    cu_seqlens = torch.tensor([0, 5, 17, 17, 40], dtype=torch.int32, device="cuda")
    rows = 44
    cos, sin = _rope_tables(32, emb_dim, dtype)
    base, q = _make_input("thd", rows, None, num_heads, head_dim, dtype, non_contiguous)
    positions = _thd_positions(cu_seqlens.cpu(), rows)

    out = fused_q_rms_norm_rope(
        q,
        cos,
        sin,
        num_heads,
        nope_dim,
        emb_dim,
        _EPS,
        cu_seqlens_q=cu_seqlens,
        save_output=save_output,
    )
    ref_base = base.detach().float().requires_grad_(True)
    ref = _reference(
        ref_base[..., : num_heads * head_dim], cos, sin, num_heads, nope_dim, emb_dim, positions
    )

    assert out.shape == (rows, num_heads, head_dim)
    fwd_tol = dict(atol=1e-5, rtol=1e-5) if dtype == torch.float32 else dict(atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(out.float(), ref, **fwd_tol)

    grad = _make_grad(out.shape, non_contiguous, dtype)
    grad_ref = grad.detach().float().clone()
    out.backward(grad)
    ref.backward(grad_ref)
    bwd_tol = dict(atol=1e-4, rtol=1e-4) if dtype == torch.float32 else dict(atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(base.grad.float(), ref_base.grad, **bwd_tol)


@pytest.mark.parametrize("layout", ["sbhd", "thd"])
def test_matches_unfused_norm_then_mla_rope(layout):
    """The fused node reproduces the path it replaces: fp32 norm, bf16 round, in-place MLA RoPE.

    The fused kernel rounds once instead of twice, so agreement is to bf16 tolerance.
    """
    torch.manual_seed(2)
    num_heads, nope_dim, emb_dim = 8, 448, 64
    head_dim = nope_dim + emb_dim
    dtype = torch.bfloat16
    seq_len, batch = 24, 2
    cu_seqlens = None
    if layout == "thd":
        cu_seqlens = torch.tensor([0, 7, 24], dtype=torch.int32, device="cuda")
        batch = None
    cos, sin = _rope_tables(seq_len, emb_dim, dtype)
    base, q = _make_input(layout, seq_len, batch, num_heads, head_dim, dtype, False)
    ref_base = base.detach().clone().requires_grad_(True)

    out = fused_q_rms_norm_rope(
        q, cos, sin, num_heads, nope_dim, emb_dim, _EPS, cu_seqlens_q=cu_seqlens
    )

    ref = ref_base.view(*ref_base.shape[:-1], num_heads, head_dim)
    ref_f = ref.float()
    ref = (ref_f * torch.rsqrt(ref_f.square().mean(-1, keepdim=True) + _EPS)).to(dtype)
    ref = fused_mla_rope_inplace(
        ref, cos, sin, nope_dim, emb_dim, cu_seqlens, 0, 1, remove_interleaving=True
    )

    torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)

    grad = torch.randn_like(out)
    grad_ref = grad.clone()
    out.backward(grad)
    ref.backward(grad_ref)
    torch.testing.assert_close(base.grad, ref_base.grad, atol=3e-2, rtol=3e-2)


def test_pre_split_input_and_no_grad_forward():
    """A pre-split ``[.., heads, head_dim]`` input and a no-grad call give the same output."""
    torch.manual_seed(3)
    num_heads, nope_dim, emb_dim = 4, 448, 64
    head_dim = nope_dim + emb_dim
    cos, sin = _rope_tables(16, emb_dim, torch.bfloat16)
    q = torch.randn(
        16, 2, num_heads * head_dim, device="cuda", dtype=torch.bfloat16, requires_grad=True
    )

    with_grad = fused_q_rms_norm_rope(
        q.view(16, 2, num_heads, head_dim), cos, sin, num_heads, nope_dim, emb_dim, _EPS
    )
    with torch.no_grad():
        no_grad = fused_q_rms_norm_rope(q, cos, sin, num_heads, nope_dim, emb_dim, _EPS)

    assert with_grad.grad_fn is not None
    assert no_grad.grad_fn is None
    assert with_grad.shape == no_grad.shape == (16, 2, num_heads, head_dim)
    # Autotuning may pick a different head block per call, which can reorder the reduction.
    torch.testing.assert_close(no_grad, with_grad.detach())

    with_grad.backward(torch.randn_like(with_grad))
    assert q.grad is not None and q.grad.shape == q.shape
