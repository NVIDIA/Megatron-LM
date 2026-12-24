# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Unit tests for unified fused mHC kernels and native implementations.

Each test compares the fused kernel's forward output AND backward gradients
against a pure-PyTorch differentiable reference to catch numerical drift
introduced by kernel fusion. The public fused API tests also exercise backend
dispatch and fallback selection through the same entry points used by mHC.
"""

import math
from typing import Optional

import pytest
import torch
from torch import Tensor

from megatron.core.fusions.fused_mhc_kernels import is_cutile_available, is_triton_available
from megatron.core.transformer.hyper_connection import (
    native_h_aggregate,
    native_h_aggregate_into,
    native_h_post_bda,
    native_proj_rms,
    native_sinkhorn,
)

_require_cutile = pytest.mark.skipif(
    not is_cutile_available(), reason="cuTile unavailable for current device"
)
_require_triton = pytest.mark.skipif(not is_triton_available(), reason="Triton not installed")


@pytest.fixture(autouse=True)
def _skip_without_cuda():
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")


DTYPE = torch.bfloat16
DEVICE = "cuda"
FWD_ATOL, FWD_RTOL = 2e-2, 2e-2
BWD_ATOL, BWD_RTOL = 5e-2, 5e-2
RAND_LO, RAND_HI = -0.1, 0.1
COSINE_SIM_THRESH = 0.999


def _assert_cosine_similar(a: Tensor, b: Tensor, threshold: float, msg: str = ""):
    """Assert that flattened tensors have cosine similarity >= threshold."""
    a_flat = a.flatten().float()
    b_flat = b.flatten().float()
    sim = torch.nn.functional.cosine_similarity(a_flat.unsqueeze(0), b_flat.unsqueeze(0)).item()
    assert sim >= threshold, (
        f"{msg}: cosine similarity {sim:.6f} < {threshold} "
        f"(max_abs_diff={torch.max(torch.abs(a_flat - b_flat)):.6e})"
    )


def _rand(*shape, **kwargs):
    """Uniform in [RAND_LO, RAND_HI] to keep magnitudes small for bf16 stability."""
    return torch.empty(*shape, dtype=DTYPE, device=DEVICE, **kwargs).uniform_(RAND_LO, RAND_HI)


def _info():
    if is_triton_available() and is_cutile_available():
        backend = "triton+cuTile"
    elif is_triton_available():
        backend = "triton+native"
    elif is_cutile_available():
        backend = "cuTile"
    else:
        backend = "native"
    print(f"\n  [backend: {backend}]")


# ============================================================================
# Pure-PyTorch differentiable references (used by both fwd AND bwd tests)
# ============================================================================


def _ref_sinkhorn(logits: Tensor, num_iters: int, eps: float = 1e-6) -> Tensor:
    M = logits.softmax(dim=-1) + eps
    M = M / (M.sum(dim=-2, keepdim=True) + eps)
    for _ in range(num_iters - 1):
        M = M / (M.sum(dim=-1, keepdim=True) + eps)
        M = M / (M.sum(dim=-2, keepdim=True) + eps)
    return M


def _ref_h_aggregate(x: Tensor, h_pre: Tensor) -> Tensor:
    return (x * h_pre.unsqueeze(-1)).sum(dim=2)


def _ref_h_post_bda(
    h_res: Tensor, orig_res: Tensor, h_post: Tensor, x: Tensor, bias: Optional[Tensor]
) -> Tensor:
    s, b, n, C = orig_res.shape
    h_res_batched = h_res.view(s * b, n, n)
    orig_batched = orig_res.view(s * b, n, C)
    mixed = torch.bmm(h_res_batched.transpose(1, 2), orig_batched).view(s, b, n, C)
    x_exp = h_post.unsqueeze(-1) * x.unsqueeze(2)
    out = x_exp + mixed
    if bias is not None:
        out = out + h_post.unsqueeze(-1) * bias.view(1, 1, 1, C)
    return out


def _h_post_bda_transpose_case():
    h_res = torch.tensor([[[[1.0, 2.0], [3.0, 4.0]]]], dtype=DTYPE, device=DEVICE)
    orig = torch.tensor([[[[10.0, 100.0], [1.0, 2.0]]]], dtype=DTYPE, device=DEVICE)
    h_post = torch.zeros(1, 1, 2, dtype=DTYPE, device=DEVICE)
    x = torch.zeros(1, 1, 2, dtype=DTYPE, device=DEVICE)
    expected = torch.tensor([[[[13.0, 106.0], [24.0, 208.0]]]], dtype=DTYPE, device=DEVICE)
    return h_res, orig, h_post, x, expected


def _ref_proj_rms(x: Tensor, weight: Tensor, eps: float = 1e-6):
    proj = torch.matmul(x, weight.t())
    norm = x.norm(dim=-1, keepdim=True)
    K = x.shape[-1]
    r = 1.0 / (norm / math.sqrt(K) + eps)
    return proj, r


def _ref_proj_rms_compute_h(
    x: Tensor,
    weight: Tensor,
    alpha_pre: Tensor,
    alpha_post: Tensor,
    alpha_res: Tensor,
    bias: Tensor,
    n: int,
    eps: float = 1e-6,
    compute_h_eps: float = 1e-6,
):
    """Reference: fused proj_rms + compute_h."""
    proj = torch.matmul(x, weight.t())
    norm = x.norm(dim=-1, keepdim=True)
    K = x.shape[-1]
    r = norm / math.sqrt(K)  # [M, 1]
    N = proj.shape[-1]
    alpha = torch.cat([alpha_pre.expand(n), alpha_post.expand(n), alpha_res.expand(N - 2 * n)])
    h = proj * alpha.unsqueeze(0) / (r + eps) + bias.unsqueeze(0)
    h_pre = h[..., :n].sigmoid() + compute_h_eps
    h_post = h[..., n : 2 * n].sigmoid() * 2
    h_res = h[..., 2 * n :]
    return h_pre, h_post, h_res, r


# ============================================================================
# Sinkhorn
# ============================================================================


class TestNativeSinkhorn:
    """Tests for the native SinkhornKnopp implementation."""

    @pytest.mark.parametrize("s,b,n,iters", [(2, 4, 4, 5), (1, 1, 2, 10)])
    def test_fwd_bwd_vs_torch_reference(self, s, b, n, iters):
        """native_sinkhorn fwd output and bwd grad must match the inline PyTorch reference."""
        _info()
        eps = 1e-6
        data = _rand(s, b, n, n)
        grad_out = _rand(s, b, n, n)

        # -- native_sinkhorn path (autograd.Function) --
        inp_f = data.clone().requires_grad_(True)
        out_f = native_sinkhorn(inp_f, iters, eps)
        out_f.backward(grad_out)
        grad_f = inp_f.grad.clone()

        # -- inline torch reference (fully differentiable) --
        inp_r = data.clone().requires_grad_(True)
        out_r = _ref_sinkhorn(inp_r, iters, eps)
        out_r.backward(grad_out)
        grad_r = inp_r.grad.clone()

        torch.testing.assert_close(out_f, out_r, atol=FWD_ATOL, rtol=FWD_RTOL)
        torch.testing.assert_close(grad_f, grad_r, atol=BWD_ATOL, rtol=BWD_RTOL)


class TestFusedSinkhorn:
    """Public fused sinkhorn dispatch/fallback plus numerical correctness."""

    @pytest.mark.flaky_in_dev
    @_require_cutile
    @pytest.mark.parametrize("s,b,n,iters", [(2, 4, 4, 5), (1, 1, 2, 10)])
    def test_fwd_bwd_vs_reference(self, s, b, n, iters):
        """E2E: public fused fwd output and bwd grad must match the PyTorch reference."""
        from megatron.core.fusions.fused_mhc_kernels import fused_sinkhorn

        _info()
        eps = 1e-6
        data = _rand(s, b, n, n)
        grad_out = _rand(s, b, n, n)

        # -- fused path --
        inp_f = data.clone().requires_grad_(True)
        out_f = fused_sinkhorn(inp_f, iters, eps)
        out_f.backward(grad_out)
        grad_f = inp_f.grad.clone()

        # -- reference path (fully differentiable) --
        inp_r = data.clone().requires_grad_(True)
        out_r = _ref_sinkhorn(inp_r, iters, eps)
        out_r.backward(grad_out)
        grad_r = inp_r.grad.clone()

        torch.testing.assert_close(out_f, out_r, atol=FWD_ATOL, rtol=FWD_RTOL)
        torch.testing.assert_close(grad_f, grad_r, atol=BWD_ATOL, rtol=BWD_RTOL)


# ============================================================================
# H_aggregate
# ============================================================================


class TestNativeHAggregate:
    """Tests for native_h_aggregate."""

    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    @pytest.mark.parametrize("grad_enabled", [False, True])
    def test_caller_owned_forward_matches_allocating_path(self, dtype, grad_enabled):
        """A fixed graph input must receive the same aggregate without intermediate rounding."""
        torch.manual_seed(1234)
        x = torch.randn(8, 1, 2, 64, device=DEVICE, dtype=dtype, requires_grad=True)
        h_pre = torch.randn(8, 1, 2, device=DEVICE, dtype=dtype, requires_grad=True)
        out = torch.full((8, 1, 64), float("nan"), device=DEVICE, dtype=dtype)
        pointer = out.data_ptr()
        with torch.set_grad_enabled(grad_enabled):
            expected = native_h_aggregate(x, h_pre)
            actual = native_h_aggregate_into(x, h_pre, out)
        assert actual.data_ptr() == pointer
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    @pytest.mark.parametrize("s,b,n,C", [(2, 4, 4, 1024), (1, 1, 2, 256)])
    def test_fwd_bwd_vs_torch_reference(self, s, b, n, C):
        _info()
        x_data = _rand(s, b, n, C)
        h_data = _rand(s, b, n)
        grad_out = _rand(s, b, C)

        xf = x_data.clone().requires_grad_(True)
        hf = h_data.clone().requires_grad_(True)
        of = native_h_aggregate(xf, hf)
        of.backward(grad_out)

        xr = x_data.clone().requires_grad_(True)
        hr = h_data.clone().requires_grad_(True)
        oref = _ref_h_aggregate(xr, hr)
        oref.backward(grad_out)

        torch.testing.assert_close(of, oref, atol=FWD_ATOL, rtol=FWD_RTOL)
        torch.testing.assert_close(xf.grad, xr.grad, atol=BWD_ATOL, rtol=BWD_RTOL)
        torch.testing.assert_close(hf.grad, hr.grad, atol=BWD_ATOL, rtol=BWD_RTOL)

    def test_caller_owned_output_preserves_pointer_and_gradients(self):
        x_data = _rand(2, 3, 4, 64)
        h_data = _rand(2, 3, 4)
        grad_out = _rand(2, 3, 64)

        xf = x_data.clone().requires_grad_(True)
        hf = h_data.clone().requires_grad_(True)
        arena_view = torch.empty(2, 3, 64, dtype=xf.dtype, device=xf.device)
        expected_ptr = arena_view.data_ptr()
        of = native_h_aggregate_into(xf, hf, arena_view)
        assert of.data_ptr() == expected_ptr
        of.backward(grad_out)

        xr = x_data.clone().requires_grad_(True)
        hr = h_data.clone().requires_grad_(True)
        oref = _ref_h_aggregate(xr, hr)
        oref.backward(grad_out)

        torch.testing.assert_close(of, oref, atol=FWD_ATOL, rtol=FWD_RTOL)
        torch.testing.assert_close(xf.grad, xr.grad, atol=BWD_ATOL, rtol=BWD_RTOL)
        torch.testing.assert_close(hf.grad, hr.grad, atol=BWD_ATOL, rtol=BWD_RTOL)

    def test_torch_fallback_grad_h_upcasts_before_the_product(self):
        """The torch fallback must compute grad_h exactly like its fp32 siblings.

        ``FusedHAggregateInto.backward`` routes here whenever cuTile is absent,
        which includes ordinary Triton-only builds, so a precision difference
        here would make the numerics of a run depend on whether cuTile happens to
        be installed.
        """
        from megatron.core.fusions.fused_mhc_kernels import _torch_h_aggregate_bwd

        # Seeded: this asserts on error magnitudes, so the inputs must not vary
        # run to run.
        torch.manual_seed(1234)
        s, b, n, C = 2, 2, 4, 2048
        x_data = _rand(s, b, n, C)
        h_data = _rand(s, b, n)
        grad_out = _rand(s, b, C)

        xr = x_data.clone().requires_grad_(True)
        hr = h_data.clone().requires_grad_(True)
        arena_view = torch.empty(s, b, C, dtype=xr.dtype, device=xr.device)
        native_h_aggregate_into(xr, hr, arena_view).backward(grad_out)

        _, fallback_grad_h = _torch_h_aggregate_bwd(grad_out, x_data, h_data)
        # Same reduction, same inputs, same precision -> bitwise identical.
        assert torch.equal(fallback_grad_h, hr.grad)

        # What the upcast buys, measured against an fp64 reference. Note this
        # compares the *pre-cast* reductions: grad_h is returned in h_pre's dtype,
        # and that final bf16 rounding is ~one ulp of the result, which swamps the
        # difference the upcast makes. It is also specifically the elementwise
        # product that matters -- torch.sum already accumulates a bf16 input in
        # fp32, so rounding each go*x product to bf16 first is the whole cost.
        reference = torch.sum(grad_out.unsqueeze(2).double() * x_data.double(), dim=-1)
        upcast = torch.sum(grad_out.unsqueeze(2).float() * x_data.float(), dim=-1)
        bf16_product = torch.sum(grad_out.unsqueeze(2) * x_data, dim=-1)

        upcast_error = (upcast.double() - reference).abs().max()
        bf16_error = (bf16_product.double() - reference).abs().max()
        assert bf16_error > 10 * upcast_error, (
            f"a bf16 product ({bf16_error}) is no longer materially worse than an fp32 one "
            f"({upcast_error}), so this test no longer discriminates."
        )


class TestFusedHAggregate:
    """Public fused h_aggregate dispatch/fallback plus numerical correctness."""

    @pytest.mark.flaky_in_dev
    @_require_cutile
    @pytest.mark.parametrize("s,b,n,C", [(2, 4, 4, 1024), (1, 1, 2, 256)])
    def test_fwd_bwd_vs_reference(self, s, b, n, C):
        """E2E: public fused fwd output and bwd grads must match the PyTorch reference."""
        from megatron.core.fusions.fused_mhc_kernels import fused_h_aggregate

        _info()
        x_data = _rand(s, b, n, C)
        h_data = _rand(s, b, n)
        grad_out = _rand(s, b, C)

        # -- fused path --
        xf = x_data.clone().requires_grad_(True)
        hf = h_data.clone().requires_grad_(True)
        of = fused_h_aggregate(xf, hf)
        of.backward(grad_out)

        # -- reference path --
        xr = x_data.clone().requires_grad_(True)
        hr = h_data.clone().requires_grad_(True)
        oref = _ref_h_aggregate(xr, hr)
        oref.backward(grad_out)

        torch.testing.assert_close(of, oref, atol=FWD_ATOL, rtol=FWD_RTOL)
        torch.testing.assert_close(xf.grad, xr.grad, atol=BWD_ATOL, rtol=BWD_RTOL)
        torch.testing.assert_close(hf.grad, hr.grad, atol=BWD_ATOL, rtol=BWD_RTOL)

    def test_caller_owned_output_preserves_pointer_and_gradients(self):
        from megatron.core.fusions.fused_mhc_kernels import fused_h_aggregate_into

        x_data = _rand(2, 3, 4, 64)
        h_data = _rand(2, 3, 4)
        grad_out = _rand(2, 3, 64)

        xf = x_data.clone().requires_grad_(True)
        hf = h_data.clone().requires_grad_(True)
        arena_view = torch.empty(2, 3, 64, dtype=xf.dtype, device=xf.device)
        expected_ptr = arena_view.data_ptr()
        of = fused_h_aggregate_into(xf, hf, arena_view)
        assert of.data_ptr() == expected_ptr
        of.backward(grad_out)

        xr = x_data.clone().requires_grad_(True)
        hr = h_data.clone().requires_grad_(True)
        oref = _ref_h_aggregate(xr, hr)
        oref.backward(grad_out)

        torch.testing.assert_close(of, oref, atol=FWD_ATOL, rtol=FWD_RTOL)
        torch.testing.assert_close(xf.grad, xr.grad, atol=BWD_ATOL, rtol=BWD_RTOL)
        torch.testing.assert_close(hf.grad, hr.grad, atol=BWD_ATOL, rtol=BWD_RTOL)


class TestTritonHAggregate:
    """Tests for Triton h_aggregate forward against PyTorch reference."""

    @_require_triton
    @pytest.mark.parametrize("s,b,n,C", [(2, 4, 4, 1024), (1, 1, 2, 256), (64, 8, 4, 4096)])
    def test_fwd_vs_reference(self, s, b, n, C):
        from megatron.core.fusions.fused_mhc_kernels import _triton_h_aggregate_fwd

        _info()
        x_data = _rand(s, b, n, C)
        h_data = _rand(s, b, n)

        out_t = _triton_h_aggregate_fwd(x_data, h_data)
        out_r = _ref_h_aggregate(x_data, h_data)

        torch.testing.assert_close(out_t, out_r, atol=FWD_ATOL, rtol=FWD_RTOL)


# ============================================================================
# H_post BDA
# ============================================================================


class TestNativeHPostBDA:
    """Tests for native_h_post_bda."""

    def test_forward_uses_h_res_transpose(self):
        h_res, orig, h_post, x, expected = _h_post_bda_transpose_case()
        out = native_h_post_bda(h_res, orig, h_post, x, bias=None)

        torch.testing.assert_close(out, expected, atol=0.0, rtol=0.0)

    @pytest.mark.parametrize("with_bias", [True, False])
    @pytest.mark.parametrize("s,b,n,C", [(2, 4, 4, 1024), (1, 2, 2, 256)])
    def test_fwd_bwd_vs_torch_reference(self, s, b, n, C, with_bias):
        _info()
        hr_data = _rand(s, b, n, n)
        orig_data = _rand(s, b, n, C)
        hp_data = _rand(s, b, n)
        x_data = _rand(s, b, C)
        bias_data = _rand(C) if with_bias else None
        grad_out = _rand(s, b, n, C)

        def _make_inputs():
            hr = hr_data.clone().requires_grad_(True)
            orig = orig_data.clone().requires_grad_(True)
            hp = hp_data.clone().requires_grad_(True)
            x = x_data.clone().requires_grad_(True)
            bi = bias_data.clone().requires_grad_(True) if with_bias else None
            return hr, orig, hp, x, bi

        hr_f, orig_f, hp_f, x_f, bi_f = _make_inputs()
        out_f = native_h_post_bda(hr_f, orig_f, hp_f, x_f, bi_f)
        out_f.backward(grad_out)

        hr_r, orig_r, hp_r, x_r, bi_r = _make_inputs()
        out_r = _ref_h_post_bda(hr_r, orig_r, hp_r, x_r, bi_r)
        out_r.backward(grad_out)

        torch.testing.assert_close(out_f, out_r, atol=FWD_ATOL, rtol=FWD_RTOL)
        for name, gf, gr in [
            ("h_res", hr_f.grad, hr_r.grad),
            ("orig_res", orig_f.grad, orig_r.grad),
            ("h_post", hp_f.grad, hp_r.grad),
            ("x", x_f.grad, x_r.grad),
        ]:
            torch.testing.assert_close(
                gf, gr, atol=BWD_ATOL, rtol=BWD_RTOL, msg=f"backward mismatch on {name}"
            )
        if with_bias:
            torch.testing.assert_close(
                bi_f.grad, bi_r.grad, atol=BWD_ATOL, rtol=BWD_RTOL, msg="backward mismatch on bias"
            )


class TestFusedHPostBDA:
    """Public fused h_post_bda dispatch/fallback plus numerical correctness."""

    def test_forward_uses_h_res_transpose(self):
        from megatron.core.fusions.fused_mhc_kernels import fused_h_post_bda

        h_res, orig, h_post, x, expected = _h_post_bda_transpose_case()
        out = fused_h_post_bda(h_res, orig, h_post, x, bias=None)

        torch.testing.assert_close(out, expected, atol=0.0, rtol=0.0)

    @pytest.mark.flaky_in_dev
    @_require_cutile
    @pytest.mark.parametrize("with_bias", [True, False])
    @pytest.mark.parametrize("s,b,n,C", [(2, 4, 4, 1024), (1, 2, 2, 256)])
    def test_fwd_bwd_vs_reference(self, s, b, n, C, with_bias):
        """E2E: public fused fwd output and bwd grads must match the PyTorch reference."""
        from megatron.core.fusions.fused_mhc_kernels import fused_h_post_bda

        _info()
        hr_data = _rand(s, b, n, n)
        orig_data = _rand(s, b, n, C)
        hp_data = _rand(s, b, n)
        x_data = _rand(s, b, C)
        bias_data = _rand(C) if with_bias else None
        grad_out = _rand(s, b, n, C)

        def _make_inputs():
            hr = hr_data.clone().requires_grad_(True)
            orig = orig_data.clone().requires_grad_(True)
            hp = hp_data.clone().requires_grad_(True)
            x = x_data.clone().requires_grad_(True)
            bi = bias_data.clone().requires_grad_(True) if with_bias else None
            return hr, orig, hp, x, bi

        # -- fused path --
        hr_f, orig_f, hp_f, x_f, bi_f = _make_inputs()
        out_f = fused_h_post_bda(hr_f, orig_f, hp_f, x_f, bi_f)
        out_f.backward(grad_out)

        # -- reference path --
        hr_r, orig_r, hp_r, x_r, bi_r = _make_inputs()
        out_r = _ref_h_post_bda(hr_r, orig_r, hp_r, x_r, bi_r)
        out_r.backward(grad_out)

        torch.testing.assert_close(out_f, out_r, atol=FWD_ATOL, rtol=FWD_RTOL)
        for name, gf, gr in [
            ("h_res", hr_f.grad, hr_r.grad),
            ("orig_res", orig_f.grad, orig_r.grad),
            ("h_post", hp_f.grad, hp_r.grad),
            ("x", x_f.grad, x_r.grad),
        ]:
            torch.testing.assert_close(
                gf, gr, atol=BWD_ATOL, rtol=BWD_RTOL, msg=f"backward mismatch on {name}"
            )
        if with_bias:
            torch.testing.assert_close(
                bi_f.grad, bi_r.grad, atol=BWD_ATOL, rtol=BWD_RTOL, msg="backward mismatch on bias"
            )


class TestTritonHPostBDA:
    """Tests for Triton h_post_bda kernels against PyTorch reference."""

    @_require_triton
    @pytest.mark.parametrize("with_bias", [True, False])
    @pytest.mark.parametrize("s,b,n,C", [(2, 4, 4, 1024), (1, 2, 2, 256), (64, 8, 4, 4096)])
    def test_fwd_vs_reference(self, s, b, n, C, with_bias):
        """Triton hpb forward output must match the PyTorch reference."""
        from megatron.core.fusions.fused_mhc_kernels import _triton_h_post_bda_fwd

        _info()
        hr_data = _rand(s, b, n, n)
        orig_data = _rand(s, b, n, C)
        hp_data = _rand(s, b, n)
        x_data = _rand(s, b, C)
        bias_data = _rand(C) if with_bias else None

        out_t = _triton_h_post_bda_fwd(hr_data, orig_data, hp_data, x_data, bias_data)
        out_r = _ref_h_post_bda(hr_data, orig_data, hp_data, x_data, bias_data)

        torch.testing.assert_close(out_t, out_r, atol=FWD_ATOL, rtol=FWD_RTOL)

    @_require_triton
    @pytest.mark.parametrize("with_bias", [True, False])
    @pytest.mark.parametrize(
        "s,b,n,C", [(2, 4, 4, 1024), (1, 2, 2, 256), (64, 8, 4, 4096), (128, 1, 8, 7168)]
    )
    def test_bwd_vs_reference(self, s, b, n, C, with_bias):
        """Triton hpb backward grads must match the PyTorch reference."""
        from megatron.core.fusions.fused_mhc_kernels import _triton_h_post_bda_bwd

        _info()
        hr_data = _rand(s, b, n, n)
        orig_data = _rand(s, b, n, C)
        hp_data = _rand(s, b, n)
        x_data = _rand(s, b, C)
        bias_data = _rand(C) if with_bias else None
        grad_out = _rand(s, b, n, C)

        # -- Triton backward --
        g_hr_t, g_res_t, g_hp_t, g_x_t, g_bias_t = _triton_h_post_bda_bwd(
            grad_out, hr_data, orig_data, hp_data, x_data, bias_data
        )

        # -- Reference backward via autograd --
        hr_r = hr_data.clone().requires_grad_(True)
        orig_r = orig_data.clone().requires_grad_(True)
        hp_r = hp_data.clone().requires_grad_(True)
        x_r = x_data.clone().requires_grad_(True)
        bi_r = bias_data.clone().requires_grad_(True) if with_bias else None
        out_r = _ref_h_post_bda(hr_r, orig_r, hp_r, x_r, bi_r)
        out_r.backward(grad_out)

        for name, gt, gr in [
            ("h_res", g_hr_t, hr_r.grad),
            ("orig_res", g_res_t, orig_r.grad),
            ("h_post", g_hp_t, hp_r.grad),
            ("x", g_x_t, x_r.grad),
        ]:
            torch.testing.assert_close(
                gt, gr, atol=BWD_ATOL, rtol=BWD_RTOL, msg=f"Triton backward mismatch on {name}"
            )
        if with_bias:
            torch.testing.assert_close(
                g_bias_t,
                bi_r.grad,
                atol=BWD_ATOL,
                rtol=BWD_RTOL,
                msg="Triton backward mismatch on bias",
            )

    @_require_triton
    @_require_cutile
    @pytest.mark.parametrize("with_bias", [True, False])
    @pytest.mark.parametrize("s,b,n,C", [(2, 4, 4, 1024), (1, 2, 2, 256), (64, 8, 4, 4096)])
    def test_triton_vs_cutile(self, s, b, n, C, with_bias):
        """Triton and cuTile backward must produce identical results."""
        from megatron.core.fusions.fused_mhc_kernels import (
            _cutile_h_post_bda_bwd,
            _triton_h_post_bda_bwd,
        )

        _info()
        hr_data = _rand(s, b, n, n)
        orig_data = _rand(s, b, n, C)
        hp_data = _rand(s, b, n)
        x_data = _rand(s, b, C)
        bias_data = _rand(C) if with_bias else None
        grad_out = _rand(s, b, n, C)

        triton_out = _triton_h_post_bda_bwd(
            grad_out, hr_data, orig_data, hp_data, x_data, bias_data
        )
        cutile_out = _cutile_h_post_bda_bwd(
            grad_out, hr_data, orig_data, hp_data, x_data, bias_data
        )

        for i, name in enumerate(["h_res", "orig_res", "h_post", "x", "bias"]):
            if triton_out[i] is None:
                continue
            torch.testing.assert_close(
                triton_out[i],
                cutile_out[i],
                atol=BWD_ATOL,
                rtol=BWD_RTOL,
                msg=f"Triton vs cuTile mismatch on {name}",
            )


class TestTritonHPostBDABwdE2EDebug:
    """Debug: run E2E forward, then compare cuTile vs Triton backward per-output."""

    @_require_triton
    @_require_cutile
    def test_e2e_inputs_no_nan(self):
        """Feed actual E2E backward inputs to Triton kernel and check for NaN."""
        from megatron.core.fusions.fused_mhc_kernels import (
            _cutile_h_post_bda_bwd,
            _triton_h_post_bda_bwd,
            fused_h_aggregate,
            fused_h_post_bda,
            fused_sinkhorn,
        )

        s, b, n, C = 8, 4, 4, 1024
        eps = 1e-6
        sinkhorn_iters = 5

        hs_data = _rand(s, b, n * C)
        w_data = _rand(n * n + 2 * n, n * C)
        layer_out_data = _rand(s, b, C)
        layer_bias_data = _rand(C)

        # Run E2E forward to produce realistic backward inputs
        hs = hs_data.clone().requires_grad_(True)
        w = w_data.clone().requires_grad_(True)
        x_2d = hs.reshape(s * b, n * C)
        proj, r = native_proj_rms(x_2d, w, eps)
        proj = proj.view(s, b, -1)
        r = r.view(s, b, 1)
        h = r * proj
        h_pre = h[..., :n].sigmoid()
        h_post_val = h[..., n : 2 * n].sigmoid() * 2
        h_res = fused_sinkhorn(h[..., 2 * n :].view(s, b, n, n), sinkhorn_iters, eps)
        h_pre, h_post_val, h_res = h_pre.to(DTYPE), h_post_val.to(DTYPE), h_res.to(DTYPE)
        _ = fused_h_aggregate(hs.view(s, b, n, C), h_pre)
        output = fused_h_post_bda(
            h_res, hs.view(s, b, n, C), h_post_val, layer_out_data, layer_bias_data
        )
        go = torch.ones_like(output)

        # Capture inputs (detach from graph)
        hr = h_res.detach()
        orig = hs.view(s, b, n, C).detach()
        hp = h_post_val.detach()
        x = layer_out_data.detach()
        bias = layer_bias_data.detach()

        # Compare cuTile vs Triton per-output
        ct_out = _cutile_h_post_bda_bwd(go, hr, orig, hp, x, bias)
        tr_out = _triton_h_post_bda_bwd(go, hr, orig, hp, x, bias)

        names = ["g_hr", "g_res", "g_hp", "g_x", "g_bias"]
        for name, ct_t, tr_t in zip(names, ct_out, tr_out):
            if tr_t is None:
                continue
            assert not tr_t.isnan().any(), f"Triton {name} has NaN"
            assert not tr_t.isinf().any(), f"Triton {name} has Inf"
            torch.testing.assert_close(
                tr_t,
                ct_t,
                atol=BWD_ATOL,
                rtol=BWD_RTOL,
                msg=f"Triton vs cuTile mismatch on {name} (E2E inputs)",
            )


# ============================================================================
# Triton: Sinkhorn
# ============================================================================


class TestTritonSinkhorn:
    @_require_triton
    @pytest.mark.parametrize("hc", [4, 8])
    @pytest.mark.parametrize("num_warps", [1, 2, 4, 8])
    def test_bwd_reads_scratch_after_all_warps_store(self, monkeypatch, hc, num_warps):
        """Backward must not read Sinkhorn scratch before every warp has stored it.

        Deterministic algorithms fill uninitialized scratch with NaN, so a read that races
        ahead of another warp's store shows up as nonfinite input gradients. Without the
        CTA barrier, HC8 fails this way at two or more warps.
        """
        import triton

        from megatron.core.fusions import fused_mhc_kernels as kernels

        generator = torch.Generator().manual_seed(193)
        data = (torch.rand((3, 1, hc, hc), generator=generator) * 0.2 - 0.1).cuda()
        grad_out = (torch.rand((3, 1, hc, hc), generator=generator) * 0.2 - 0.1).cuda()
        reference_input = data.cpu().double().requires_grad_()
        reference_output = _ref_sinkhorn(reference_input, 5)
        reference_output.backward(grad_out.cpu().double())

        def run():
            inp = data.clone().requires_grad_()
            out = kernels.triton_fused_sinkhorn(inp, 5)
            out.backward(grad_out)
            return out.detach(), inp.grad

        was_deterministic = torch.are_deterministic_algorithms_enabled()
        was_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
        was_fill_uninitialized = torch.utils.deterministic.fill_uninitialized_memory
        try:
            torch.use_deterministic_algorithms(True)
            torch.utils.deterministic.fill_uninitialized_memory = True
            with monkeypatch.context() as patch:
                # A single candidate launches at this warp count without benchmarking.
                config = triton.Config({}, num_warps=num_warps)
                for tuner in (
                    kernels._triton_sinkhorn_fwd_kernel,
                    kernels._triton_sinkhorn_bwd_kernel,
                ):
                    for name in ("best_config", "configs_timings", "bench_time", "nargs"):
                        patch.setattr(tuner, name, getattr(tuner, name, None), raising=False)
                    patch.setattr(tuner, "configs", [config])
                    patch.setattr(tuner, "cache", {})
                    patch.setattr(tuner, "cache_results", False, raising=False)
                results = [run(), run()]
        finally:
            torch.use_deterministic_algorithms(was_deterministic, warn_only=was_warn_only)
            torch.utils.deterministic.fill_uninitialized_memory = was_fill_uninitialized

        for name, first, second, reference in zip(
            ("output", "input gradient"), *results, (reference_output, reference_input.grad)
        ):
            assert torch.isfinite(first).all() and torch.isfinite(second).all(), name
            assert torch.equal(
                first.contiguous().view(torch.uint8), second.contiguous().view(torch.uint8)
            ), name
            torch.testing.assert_close(
                first.cpu().double(), reference, atol=2e-6, rtol=2e-5, msg=name
            )

    @_require_triton
    @pytest.mark.parametrize("s,b,n,iters", [(2, 4, 4, 5), (1, 1, 2, 10), (8, 4, 4, 20)])
    def test_fwd_bwd_vs_reference(self, s, b, n, iters):
        from megatron.core.fusions.fused_mhc_kernels import triton_fused_sinkhorn

        eps = 1e-6
        data = _rand(s, b, n, n)
        grad_out = _rand(s, b, n, n)

        inp_f = data.clone().requires_grad_(True)
        out_f = triton_fused_sinkhorn(inp_f, iters, eps)
        out_f.backward(grad_out)

        inp_r = data.clone().requires_grad_(True)
        out_r = _ref_sinkhorn(inp_r, iters, eps)
        out_r.backward(grad_out)

        torch.testing.assert_close(out_f, out_r, atol=FWD_ATOL, rtol=FWD_RTOL)
        torch.testing.assert_close(inp_f.grad, inp_r.grad, atol=BWD_ATOL, rtol=BWD_RTOL)

    @_require_triton
    @_require_cutile
    @pytest.mark.parametrize("s,b,n,iters", [(2, 4, 4, 5)])
    def test_triton_vs_cutile(self, s, b, n, iters):
        from megatron.core.fusions.fused_mhc_kernels import (
            _cutile_sinkhorn_bwd,
            _cutile_sinkhorn_fwd,
            triton_fused_sinkhorn,
        )

        eps = 1e-6
        data = _rand(s, b, n, n)
        grad_out = _rand(s, b, n, n)

        inp_t = data.clone().requires_grad_(True)
        out_t = triton_fused_sinkhorn(inp_t, iters, eps)
        out_t.backward(grad_out)

        out_c, M_init = _cutile_sinkhorn_fwd(data.clone(), iters, eps)
        grad_c = _cutile_sinkhorn_bwd(grad_out, M_init, iters, eps)

        torch.testing.assert_close(out_t, out_c, atol=FWD_ATOL, rtol=FWD_RTOL)
        torch.testing.assert_close(inp_t.grad, grad_c, atol=BWD_ATOL, rtol=BWD_RTOL)


# ============================================================================
# Proj RMS
# ============================================================================


class TestNativeProjRms:
    """Tests for native_proj_rms."""

    @pytest.mark.parametrize("M,N,K", [(256, 20, 4096), (64, 8, 512)])
    def test_fwd_bwd_vs_torch_reference(self, M, N, K):
        _info()
        eps = 1e-6
        x_data = _rand(M, K)
        w_data = _rand(N, K)
        grad_proj = _rand(M, N)
        grad_r = _rand(M, 1)

        xf = x_data.clone().requires_grad_(True)
        wf = w_data.clone().requires_grad_(True)
        proj_f, r_f = native_proj_rms(xf, wf, eps)
        (proj_f * grad_proj + r_f * grad_r).sum().backward()

        xr = x_data.clone().requires_grad_(True)
        wr = w_data.clone().requires_grad_(True)
        proj_r, r_r = _ref_proj_rms(xr.float(), wr.float(), eps)
        (proj_r * grad_proj + r_r * grad_r).sum().backward()

        assert proj_f.dtype == r_f.dtype == torch.float32
        torch.testing.assert_close(proj_f, proj_r, atol=FWD_ATOL, rtol=FWD_RTOL)
        torch.testing.assert_close(r_f, r_r, atol=FWD_ATOL, rtol=FWD_RTOL)
        torch.testing.assert_close(
            xf.grad, xr.grad, atol=BWD_ATOL, rtol=BWD_RTOL, msg="backward mismatch on x"
        )
        torch.testing.assert_close(
            wf.grad, wr.grad, atol=BWD_ATOL, rtol=BWD_RTOL, msg="backward mismatch on weight"
        )


# ============================================================================
# Proj RMS + Compute H (fused)
# ============================================================================


class TestFusedProjRmsComputeH:
    """Public fused proj_rms_compute_h dispatch/fallback plus numerical correctness."""

    # K >= 8192 takes the M-split grad_x/grad_weight kernel; smaller K the work-stealing one.
    @pytest.mark.parametrize(
        "M,n,K", [(256, 4, 4096), (64, 2, 512), (128, 4, 2048), (256, 4, 16384)]
    )
    def test_fwd_bwd_vs_reference(self, M, n, K):
        """E2E: public fused fwd output and bwd grads must match the PyTorch reference."""
        from megatron.core.fusions.fused_mhc_kernels import fused_proj_rms_compute_h

        _info()
        N = n * n + 2 * n
        eps = 1e-6
        x_data = _rand(M, K)
        w_data = _rand(N, K)
        ap_data = _rand(1)
        apo_data = _rand(1)
        ar_data = _rand(1)
        bias_data = _rand(N)
        grad_y = _rand(M, N)
        grad_h_pre = grad_y[:, :n]
        grad_h_post = grad_y[:, n : 2 * n]
        grad_h_res = grad_y[:, 2 * n :]
        grad_r = _rand(M, 1)

        def _make_inputs():
            return (
                x_data.clone().requires_grad_(True),
                w_data.clone().requires_grad_(True),
                ap_data.clone().requires_grad_(True),
                apo_data.clone().requires_grad_(True),
                ar_data.clone().requires_grad_(True),
                bias_data.clone().requires_grad_(True),
            )

        # -- fused path --
        xf, wf, apf, apof, arf, bf = _make_inputs()
        h_pre_f, h_post_f, h_res_f, r_f = fused_proj_rms_compute_h(
            xf, wf, apf, apof, arf, bf, n, eps
        )
        loss_f = (
            (h_pre_f * grad_h_pre).sum()
            + (h_post_f * grad_h_post).sum()
            + (h_res_f * grad_h_res).sum()
            + (r_f * grad_r).sum()
        )
        loss_f.backward()

        # -- reference path --
        xr, wr, apr, apor, arr, br = _make_inputs()
        h_pre_r, h_post_r, h_res_r, r_r = _ref_proj_rms_compute_h(
            xr, wr, apr, apor, arr, br, n, eps
        )
        loss_r = (
            (h_pre_r * grad_h_pre).sum()
            + (h_post_r * grad_h_post).sum()
            + (h_res_r * grad_h_res).sum()
            + (r_r * grad_r).sum()
        )
        loss_r.backward()

        torch.testing.assert_close(
            h_pre_f, h_pre_r, atol=FWD_ATOL, rtol=FWD_RTOL, msg="h_pre mismatch"
        )
        torch.testing.assert_close(
            h_post_f, h_post_r, atol=FWD_ATOL, rtol=FWD_RTOL, msg="h_post mismatch"
        )
        torch.testing.assert_close(
            h_res_f, h_res_r, atol=FWD_ATOL, rtol=FWD_RTOL, msg="h_res mismatch"
        )
        torch.testing.assert_close(r_f, r_r, atol=FWD_ATOL, rtol=FWD_RTOL, msg="r mismatch")
        torch.testing.assert_close(
            xf.grad, xr.grad, atol=BWD_ATOL, rtol=BWD_RTOL, msg="backward mismatch on x"
        )
        torch.testing.assert_close(
            wf.grad, wr.grad, atol=BWD_ATOL, rtol=BWD_RTOL, msg="backward mismatch on weight"
        )
        _assert_cosine_similar(
            apf.grad, apr.grad, COSINE_SIM_THRESH, msg="backward mismatch on alpha_pre"
        )
        _assert_cosine_similar(
            apof.grad, apor.grad, COSINE_SIM_THRESH, msg="backward mismatch on alpha_post"
        )
        _assert_cosine_similar(
            arf.grad, arr.grad, COSINE_SIM_THRESH, msg="backward mismatch on alpha_res"
        )
        _assert_cosine_similar(bf.grad, br.grad, COSINE_SIM_THRESH, msg="backward mismatch on bias")


# ============================================================================
# End-to-end pipeline (all four kernels chained)
# ============================================================================


class TestEndToEndNative:
    """Full mHC pipeline using native modules.

    proj_rms -> compute_h -> sinkhorn -> aggregate -> h_post_bda.
    Compares the native modules against inline PyTorch reference.
    """

    def test_full_pipeline_fwd_bwd(self):
        _info()
        s, b, n, C = 2, 4, 4, 1024
        eps = 1e-6
        sinkhorn_iters = 5

        hs_data = _rand(s, b, n * C)
        w_data = _rand(n * n + 2 * n, n * C)
        layer_out_data = _rand(s, b, C)
        layer_bias_data = _rand(C)

        def _run_native_modules():
            hs = hs_data.clone().requires_grad_(True)
            w = w_data.clone().requires_grad_(True)

            x_2d = hs.reshape(s * b, n * C)
            proj, r = native_proj_rms(x_2d, w, eps)
            proj = proj.view(s, b, -1)
            r = r.view(s, b, 1)

            h = r * proj
            h_pre = h[..., :n].sigmoid()
            h_post = h[..., n : 2 * n].sigmoid() * 2
            h_res_logits = h[..., 2 * n :]
            h_res = native_sinkhorn(h_res_logits.view(s, b, n, n), sinkhorn_iters, eps)

            aggregated = native_h_aggregate(hs.view(s, b, n, C), h_pre)

            output = native_h_post_bda(
                h_res, hs.view(s, b, n, C), h_post, layer_out_data, layer_bias_data
            )

            loss = output.sum() + aggregated.sum()
            loss.backward()
            return output.detach(), aggregated.detach(), hs.grad.clone()

        def _run_inline_ref():
            hs = hs_data.clone().requires_grad_(True)
            w = w_data.clone().requires_grad_(True)

            x_2d = hs.reshape(s * b, n * C)
            proj, r = _ref_proj_rms(x_2d, w, eps)
            proj = proj.view(s, b, -1)
            r = r.view(s, b, 1)

            h = r * proj
            h_pre = h[..., :n].sigmoid()
            h_post = h[..., n : 2 * n].sigmoid() * 2
            h_res_logits = h[..., 2 * n :]
            h_res = _ref_sinkhorn(h_res_logits.view(s, b, n, n), sinkhorn_iters, eps)
            h_pre, h_post, h_res = h_pre.to(DTYPE), h_post.to(DTYPE), h_res.to(DTYPE)

            aggregated = _ref_h_aggregate(hs.view(s, b, n, C), h_pre)

            output = _ref_h_post_bda(
                h_res, hs.view(s, b, n, C), h_post, layer_out_data, layer_bias_data
            )

            loss = output.sum() + aggregated.sum()
            loss.backward()
            return output.detach(), aggregated.detach(), hs.grad.clone()

        out_m, agg_m, grad_m = _run_native_modules()
        out_r, agg_r, grad_r = _run_inline_ref()

        torch.testing.assert_close(
            agg_m, agg_r, atol=FWD_ATOL, rtol=FWD_RTOL, msg="aggregated output mismatch"
        )
        torch.testing.assert_close(
            out_m, out_r, atol=FWD_ATOL, rtol=FWD_RTOL, msg="h_post_bda output mismatch"
        )
        _assert_cosine_similar(
            grad_m, grad_r, COSINE_SIM_THRESH, msg="hidden_states grad (E2E backward)"
        )


class TestEndToEndFused:
    """Full mHC pipeline using the public fused API."""

    @_require_cutile
    def test_full_pipeline_fwd_bwd(self):
        from megatron.core.fusions.fused_mhc_kernels import (
            fused_h_aggregate,
            fused_h_post_bda,
            fused_sinkhorn,
        )

        _info()
        s, b, n, C = 8, 4, 4, 1024
        eps = 1e-6
        sinkhorn_iters = 5

        hs_data = _rand(s, b, n * C)
        w_data = _rand(n * n + 2 * n, n * C)
        layer_out_data = _rand(s, b, C)
        layer_bias_data = _rand(C)

        def _run_fused():
            hs = hs_data.clone().requires_grad_(True)
            w = w_data.clone().requires_grad_(True)

            x_2d = hs.reshape(s * b, n * C)
            proj, r = native_proj_rms(x_2d, w, eps)
            proj = proj.view(s, b, -1)
            r = r.view(s, b, 1)

            h = r * proj
            h_pre = h[..., :n].sigmoid()
            h_post = h[..., n : 2 * n].sigmoid() * 2
            h_res_logits = h[..., 2 * n :]
            h_res = fused_sinkhorn(h_res_logits.view(s, b, n, n), sinkhorn_iters, eps)
            # Match HyperConnectionModule's activation-dtype mappings for fused mixing.
            h_pre, h_post, h_res = h_pre.to(DTYPE), h_post.to(DTYPE), h_res.to(DTYPE)

            aggregated = fused_h_aggregate(hs.view(s, b, n, C), h_pre)

            output = fused_h_post_bda(
                h_res, hs.view(s, b, n, C), h_post, layer_out_data, layer_bias_data
            )

            loss = output.sum() + aggregated.sum()
            loss.backward()
            return proj.detach(), r.detach(), output.detach(), aggregated.detach(), hs.grad.clone()

        def _run_ref():
            hs = hs_data.clone().requires_grad_(True)
            w = w_data.clone().requires_grad_(True)

            x_2d = hs.reshape(s * b, n * C)
            proj, r = _ref_proj_rms(x_2d, w, eps)
            proj = proj.view(s, b, -1)
            r = r.view(s, b, 1)

            h = r * proj
            h_pre = h[..., :n].sigmoid()
            h_post = h[..., n : 2 * n].sigmoid() * 2
            h_res_logits = h[..., 2 * n :]
            h_res = _ref_sinkhorn(h_res_logits.view(s, b, n, n), sinkhorn_iters, eps)
            h_pre, h_post, h_res = h_pre.to(DTYPE), h_post.to(DTYPE), h_res.to(DTYPE)

            aggregated = _ref_h_aggregate(hs.view(s, b, n, C), h_pre)

            output = _ref_h_post_bda(
                h_res, hs.view(s, b, n, C), h_post, layer_out_data, layer_bias_data
            )

            loss = output.sum() + aggregated.sum()
            loss.backward()
            return proj.detach(), r.detach(), output.detach(), aggregated.detach(), hs.grad.clone()

        proj_f, r_f, out_f, agg_f, grad_f = _run_fused()
        proj_r, r_r, out_r, agg_r, grad_r = _run_ref()

        proj_32, r_32 = _ref_proj_rms(hs_data.reshape(s * b, n * C).float(), w_data.float(), eps)
        assert proj_f.dtype == r_f.dtype == torch.float32
        assert out_f.dtype == agg_f.dtype == DTYPE
        torch.testing.assert_close(proj_f, proj_32.view(s, b, -1), atol=FWD_ATOL, rtol=FWD_RTOL)
        torch.testing.assert_close(r_f, r_32.view(s, b, 1), atol=FWD_ATOL, rtol=FWD_RTOL)
        torch.testing.assert_close(agg_f, agg_r, atol=FWD_ATOL, rtol=FWD_RTOL)
        torch.testing.assert_close(
            out_f, out_r, atol=FWD_ATOL, rtol=FWD_RTOL, msg="h_post_bda output mismatch"
        )
        _assert_cosine_similar(
            grad_f, grad_r, COSINE_SIM_THRESH, msg="hidden_states grad (E2E backward)"
        )

    def test_full_pipeline_fused_compute_h(self):
        """E2E: fused proj_rms_compute_h replaces separate proj_rms + compute_h."""
        from megatron.core.fusions.fused_mhc_kernels import (
            fused_h_aggregate,
            fused_h_post_bda,
            fused_proj_rms_compute_h,
            fused_sinkhorn,
        )

        _info()
        s, b, n, C = 8, 4, 4, 1024
        N = n * n + 2 * n
        eps = 1e-6
        sinkhorn_iters = 5

        hs_data = _rand(s, b, n * C)
        w_data = _rand(N, n * C)
        ap_data = _rand(1)
        apo_data = _rand(1)
        ar_data = _rand(1)
        bias_data = _rand(N)
        layer_out_data = _rand(s, b, C)
        layer_bias_data = _rand(C)

        def _run_fused_compute_h():
            hs = hs_data.clone().requires_grad_(True)
            w = w_data.clone().requires_grad_(True)
            ap = ap_data.clone().requires_grad_(True)
            apo = apo_data.clone().requires_grad_(True)
            ar = ar_data.clone().requires_grad_(True)
            bias_p = bias_data.clone().requires_grad_(True)

            x_2d = hs.reshape(s * b, n * C)
            h_pre, h_post, h_res_logits, _ = fused_proj_rms_compute_h(
                x_2d, w, ap, apo, ar, bias_p, n, eps
            )

            h_pre = h_pre.view(s, b, n)
            h_post = h_post.view(s, b, n)
            h_res_logits = h_res_logits.view(s, b, n, n)
            h_res = fused_sinkhorn(h_res_logits, sinkhorn_iters, eps)

            aggregated = fused_h_aggregate(hs.view(s, b, n, C), h_pre)

            output = fused_h_post_bda(
                h_res, hs.view(s, b, n, C), h_post, layer_out_data, layer_bias_data
            )

            loss = output.sum() + aggregated.sum()
            loss.backward()
            return output.detach(), aggregated.detach(), hs.grad.clone()

        def _run_ref():
            hs = hs_data.clone().requires_grad_(True)
            w = w_data.clone().requires_grad_(True)
            ap = ap_data.clone().requires_grad_(True)
            apo = apo_data.clone().requires_grad_(True)
            ar = ar_data.clone().requires_grad_(True)
            bias_p = bias_data.clone().requires_grad_(True)

            x_2d = hs.reshape(s * b, n * C)
            h_pre, h_post, h_res_logits, _ = _ref_proj_rms_compute_h(
                x_2d, w, ap, apo, ar, bias_p, n, eps
            )

            h_pre = h_pre.view(s, b, n)
            h_post = h_post.view(s, b, n)
            h_res_logits = h_res_logits.view(s, b, n, n)
            h_res = _ref_sinkhorn(h_res_logits, sinkhorn_iters, eps)

            aggregated = _ref_h_aggregate(hs.view(s, b, n, C), h_pre)

            output = _ref_h_post_bda(
                h_res, hs.view(s, b, n, C), h_post, layer_out_data, layer_bias_data
            )

            loss = output.sum() + aggregated.sum()
            loss.backward()
            return output.detach(), aggregated.detach(), hs.grad.clone()

        out_f, agg_f, grad_f = _run_fused_compute_h()
        out_r, agg_r, grad_r = _run_ref()

        torch.testing.assert_close(
            agg_f, agg_r, atol=FWD_ATOL, rtol=FWD_RTOL, msg="aggregated mismatch"
        )
        torch.testing.assert_close(
            out_f, out_r, atol=FWD_ATOL, rtol=FWD_RTOL, msg="h_post_bda output mismatch"
        )
        _assert_cosine_similar(
            grad_f,
            grad_r,
            COSINE_SIM_THRESH,
            msg="hidden_states grad (E2E backward, fused compute_h)",
        )


# ============================================================================
# fused_add_3 kernel tests
# ============================================================================


class TestFusedAdd3:
    """Tests for fused_add_3 (torch.compile backend, no cuTile dependency)."""

    def test_fused_add_3_forward_bf16(self):
        """fused_add_3 matches a + b + c for bf16 tensors."""
        from megatron.core.fusions.fused_mhc_kernels import fused_add_3

        a = torch.randn(128, 256, dtype=DTYPE, device=DEVICE)
        b = torch.randn(128, 256, dtype=DTYPE, device=DEVICE)
        c = torch.randn(128, 256, dtype=DTYPE, device=DEVICE)
        result = fused_add_3(a, b, c)
        expected = (a.float() + b.float() + c.float()).to(DTYPE)
        torch.testing.assert_close(result, expected, atol=FWD_ATOL, rtol=FWD_RTOL)

    def test_fused_add_3_forward_fp32(self):
        """fused_add_3 matches a + b + c for fp32 tensors."""
        from megatron.core.fusions.fused_mhc_kernels import fused_add_3

        a = torch.randn(128, 256, dtype=torch.float32, device=DEVICE)
        b = torch.randn(128, 256, dtype=torch.float32, device=DEVICE)
        c = torch.randn(128, 256, dtype=torch.float32, device=DEVICE)
        result = fused_add_3(a, b, c)
        expected = a + b + c
        torch.testing.assert_close(result, expected, atol=1e-5, rtol=1e-5)

    def test_fused_add_3_large_tensor(self):
        """fused_add_3 handles large tensors."""
        from megatron.core.fusions.fused_mhc_kernels import fused_add_3

        a = torch.randn(8192, 4096, dtype=DTYPE, device=DEVICE)
        b = torch.randn(8192, 4096, dtype=DTYPE, device=DEVICE)
        c = torch.randn(8192, 4096, dtype=DTYPE, device=DEVICE)
        result = fused_add_3(a, b, c)
        expected = (a.float() + b.float() + c.float()).to(DTYPE)
        torch.testing.assert_close(result, expected, atol=FWD_ATOL, rtol=FWD_RTOL)

    def test_fused_add_3_gradient(self):
        """fused_add_3 produces correct gradients."""
        from megatron.core.fusions.fused_mhc_kernels import fused_add_3

        a = torch.randn(64, 128, dtype=torch.float32, device=DEVICE, requires_grad=True)
        b = torch.randn(64, 128, dtype=torch.float32, device=DEVICE, requires_grad=True)
        c = torch.randn(64, 128, dtype=torch.float32, device=DEVICE, requires_grad=True)
        result = fused_add_3(a, b, c)
        result.sum().backward()
        torch.testing.assert_close(a.grad, torch.ones_like(a))
        torch.testing.assert_close(b.grad, torch.ones_like(b))
        torch.testing.assert_close(c.grad, torch.ones_like(c))


# ============================================================================
# End-to-end pipeline with BroadcastTensorFused
# ============================================================================


class TestEndToEndNativeBroadcast:
    """Full mHC pipeline using native modules + BroadcastTensorFused.

    Same pipeline as TestEndToEndNative but hidden_states is split via
    BroadcastTensorFused so each consumer (proj_rms/compute_h, aggregate,
    h_post_bda) gets a distinct autograd graph node. Verifies gradient
    correctness versus the inline reference that uses the tensor directly.
    """

    def test_full_pipeline_fwd_bwd(self):
        from megatron.core.transformer.hyper_connection import (
            BroadcastTensorFused,
            native_fused_add_3,
        )

        _info()
        s, b, n, C = 2, 4, 4, 1024
        eps = 1e-6
        sinkhorn_iters = 5

        hs_data = _rand(s, b, n * C)
        w_data = _rand(n * n + 2 * n, n * C)
        layer_out_data = _rand(s, b, C)
        layer_bias_data = _rand(C)

        def _run_broadcast():
            hs = hs_data.clone().requires_grad_(True)
            w = w_data.clone().requires_grad_(True)

            # Split via BroadcastTensorFused
            hs_map, hs_agg, hs_res = BroadcastTensorFused.apply(hs, native_fused_add_3)

            x_2d = hs_map.reshape(s * b, n * C)
            proj, r = native_proj_rms(x_2d, w, eps)
            proj = proj.view(s, b, -1)
            r = r.view(s, b, 1)

            h = r * proj
            h_pre = h[..., :n].sigmoid()
            h_post = h[..., n : 2 * n].sigmoid() * 2
            h_res_logits = h[..., 2 * n :]
            h_res = native_sinkhorn(h_res_logits.view(s, b, n, n), sinkhorn_iters, eps)

            aggregated = native_h_aggregate(hs_agg.view(s, b, n, C), h_pre)

            output = native_h_post_bda(
                h_res, hs_res.view(s, b, n, C), h_post, layer_out_data, layer_bias_data
            )

            loss = output.sum() + aggregated.sum()
            loss.backward()
            return output.detach(), aggregated.detach(), hs.grad.clone()

        def _run_inline_ref():
            hs = hs_data.clone().requires_grad_(True)
            w = w_data.clone().requires_grad_(True)

            x_2d = hs.reshape(s * b, n * C)
            proj, r = _ref_proj_rms(x_2d, w, eps)
            proj = proj.view(s, b, -1)
            r = r.view(s, b, 1)

            h = r * proj
            h_pre = h[..., :n].sigmoid()
            h_post = h[..., n : 2 * n].sigmoid() * 2
            h_res_logits = h[..., 2 * n :]
            h_res = _ref_sinkhorn(h_res_logits.view(s, b, n, n), sinkhorn_iters, eps)

            aggregated = _ref_h_aggregate(hs.view(s, b, n, C), h_pre)

            output = _ref_h_post_bda(
                h_res, hs.view(s, b, n, C), h_post, layer_out_data, layer_bias_data
            )

            loss = output.sum() + aggregated.sum()
            loss.backward()
            return output.detach(), aggregated.detach(), hs.grad.clone()

        out_b, agg_b, grad_b = _run_broadcast()
        out_r, agg_r, grad_r = _run_inline_ref()

        torch.testing.assert_close(
            agg_b, agg_r, atol=FWD_ATOL, rtol=FWD_RTOL, msg="aggregated mismatch (broadcast)"
        )
        torch.testing.assert_close(
            out_b, out_r, atol=FWD_ATOL, rtol=FWD_RTOL, msg="h_post_bda output mismatch (broadcast)"
        )
        _assert_cosine_similar(
            grad_b, grad_r, COSINE_SIM_THRESH, msg="hidden_states grad (E2E backward, broadcast)"
        )


class TestEndToEndFusedBroadcast:
    """Full mHC pipeline through public fused dispatch + BroadcastTensorFused."""

    def test_full_pipeline_fwd_bwd(self):
        from megatron.core.fusions.fused_mhc_kernels import (
            fused_add_3,
            fused_h_aggregate,
            fused_h_post_bda,
            fused_sinkhorn,
        )
        from megatron.core.transformer.hyper_connection import BroadcastTensorFused

        _info()
        s, b, n, C = 8, 4, 4, 1024
        eps = 1e-6
        sinkhorn_iters = 5

        hs_data = _rand(s, b, n * C)
        w_data = _rand(n * n + 2 * n, n * C)
        layer_out_data = _rand(s, b, C)
        layer_bias_data = _rand(C)

        def _run_fused_broadcast():
            hs = hs_data.clone().requires_grad_(True)
            w = w_data.clone().requires_grad_(True)

            hs_map, hs_agg, hs_res = BroadcastTensorFused.apply(hs, fused_add_3)

            x_2d = hs_map.reshape(s * b, n * C)
            proj, r = native_proj_rms(x_2d, w, eps)
            proj = proj.view(s, b, -1)
            r = r.view(s, b, 1)

            h = r * proj
            h_pre = h[..., :n].sigmoid()
            h_post = h[..., n : 2 * n].sigmoid() * 2
            h_res_logits = h[..., 2 * n :]
            h_res = fused_sinkhorn(h_res_logits.view(s, b, n, n), sinkhorn_iters, eps)
            h_pre, h_post, h_res = h_pre.to(DTYPE), h_post.to(DTYPE), h_res.to(DTYPE)

            aggregated = fused_h_aggregate(hs_agg.view(s, b, n, C), h_pre)

            output = fused_h_post_bda(
                h_res, hs_res.view(s, b, n, C), h_post, layer_out_data, layer_bias_data
            )

            loss = output.sum() + aggregated.sum()
            loss.backward()
            return output.detach(), aggregated.detach(), hs.grad.clone()

        def _run_ref():
            hs = hs_data.clone().requires_grad_(True)
            w = w_data.clone().requires_grad_(True)

            x_2d = hs.reshape(s * b, n * C)
            proj, r = _ref_proj_rms(x_2d, w, eps)
            proj = proj.view(s, b, -1)
            r = r.view(s, b, 1)

            h = r * proj
            h_pre = h[..., :n].sigmoid()
            h_post = h[..., n : 2 * n].sigmoid() * 2
            h_res_logits = h[..., 2 * n :]
            h_res = _ref_sinkhorn(h_res_logits.view(s, b, n, n), sinkhorn_iters, eps)

            aggregated = _ref_h_aggregate(hs.view(s, b, n, C), h_pre)

            output = _ref_h_post_bda(
                h_res, hs.view(s, b, n, C), h_post, layer_out_data, layer_bias_data
            )

            loss = output.sum() + aggregated.sum()
            loss.backward()
            return output.detach(), aggregated.detach(), hs.grad.clone()

        out_f, agg_f, grad_f = _run_fused_broadcast()
        out_r, agg_r, grad_r = _run_ref()

        assert out_f.dtype == agg_f.dtype == DTYPE
        torch.testing.assert_close(
            agg_f, agg_r, atol=FWD_ATOL, rtol=FWD_RTOL, msg="aggregated mismatch (fused broadcast)"
        )
        torch.testing.assert_close(
            out_f,
            out_r,
            atol=FWD_ATOL,
            rtol=FWD_RTOL,
            msg="h_post_bda output mismatch (fused broadcast)",
        )
        _assert_cosine_similar(
            grad_f,
            grad_r,
            COSINE_SIM_THRESH,
            msg="hidden_states grad (E2E backward, fused broadcast)",
        )

    def test_full_pipeline_fused_compute_h_broadcast(self):
        """E2E: fused proj_rms_compute_h + BroadcastTensorFused."""
        from megatron.core.fusions.fused_mhc_kernels import (
            fused_add_3,
            fused_h_aggregate,
            fused_h_post_bda,
            fused_proj_rms_compute_h,
            fused_sinkhorn,
        )
        from megatron.core.transformer.hyper_connection import BroadcastTensorFused

        _info()
        s, b, n, C = 8, 4, 4, 1024
        N = n * n + 2 * n
        eps = 1e-6
        sinkhorn_iters = 5

        hs_data = _rand(s, b, n * C)
        w_data = _rand(N, n * C)
        ap_data = _rand(1)
        apo_data = _rand(1)
        ar_data = _rand(1)
        bias_data = _rand(N)
        layer_out_data = _rand(s, b, C)
        layer_bias_data = _rand(C)

        def _run_fused_compute_h_broadcast():
            hs = hs_data.clone().requires_grad_(True)
            w = w_data.clone().requires_grad_(True)
            ap = ap_data.clone().requires_grad_(True)
            apo = apo_data.clone().requires_grad_(True)
            ar = ar_data.clone().requires_grad_(True)
            bias_p = bias_data.clone().requires_grad_(True)

            hs_map, hs_agg, hs_res = BroadcastTensorFused.apply(hs, fused_add_3)

            x_2d = hs_map.reshape(s * b, n * C)
            h_pre, h_post, h_res_logits, _ = fused_proj_rms_compute_h(
                x_2d, w, ap, apo, ar, bias_p, n, eps
            )

            h_pre = h_pre.view(s, b, n)
            h_post = h_post.view(s, b, n)
            h_res_logits = h_res_logits.view(s, b, n, n)
            h_res = fused_sinkhorn(h_res_logits, sinkhorn_iters, eps)

            aggregated = fused_h_aggregate(hs_agg.view(s, b, n, C), h_pre)

            output = fused_h_post_bda(
                h_res, hs_res.view(s, b, n, C), h_post, layer_out_data, layer_bias_data
            )

            loss = output.sum() + aggregated.sum()
            loss.backward()
            return output.detach(), aggregated.detach(), hs.grad.clone()

        def _run_ref():
            hs = hs_data.clone().requires_grad_(True)
            w = w_data.clone().requires_grad_(True)
            ap = ap_data.clone().requires_grad_(True)
            apo = apo_data.clone().requires_grad_(True)
            ar = ar_data.clone().requires_grad_(True)
            bias_p = bias_data.clone().requires_grad_(True)

            x_2d = hs.reshape(s * b, n * C)
            h_pre, h_post, h_res_logits, _ = _ref_proj_rms_compute_h(
                x_2d, w, ap, apo, ar, bias_p, n, eps
            )

            h_pre = h_pre.view(s, b, n)
            h_post = h_post.view(s, b, n)
            h_res_logits = h_res_logits.view(s, b, n, n)
            h_res = _ref_sinkhorn(h_res_logits, sinkhorn_iters, eps)

            aggregated = _ref_h_aggregate(hs.view(s, b, n, C), h_pre)

            output = _ref_h_post_bda(
                h_res, hs.view(s, b, n, C), h_post, layer_out_data, layer_bias_data
            )

            loss = output.sum() + aggregated.sum()
            loss.backward()
            return output.detach(), aggregated.detach(), hs.grad.clone()

        out_f, agg_f, grad_f = _run_fused_compute_h_broadcast()
        out_r, agg_r, grad_r = _run_ref()

        torch.testing.assert_close(
            agg_f,
            agg_r,
            atol=FWD_ATOL,
            rtol=FWD_RTOL,
            msg="aggregated mismatch (fused compute_h broadcast)",
        )
        torch.testing.assert_close(
            out_f,
            out_r,
            atol=FWD_ATOL,
            rtol=FWD_RTOL,
            msg="h_post_bda output mismatch (fused compute_h broadcast)",
        )
        _assert_cosine_similar(
            grad_f,
            grad_r,
            COSINE_SIM_THRESH,
            msg="hidden_states grad (E2E backward, fused compute_h broadcast)",
        )


class TestFusedProjRmsComputeHKeepFp32:
    """Regression: the mHC mapping must stay fp32-accurate with bf16 activations.

    HyperConnectionModule marks mapping_proj.weight / alpha_* / bias as
    keep_in_fp32 and the unfused path upcasts the activations to fp32, so the
    fused path must not silently degrade the mapping to the activation dtype.
    Tolerances here are ~15x tighter than the module-level FWD_ATOL/RTOL: the
    bug this guards against (bf16 split-K partials and bf16 mapping outputs)
    cost 170x accuracy while staying well inside the loose tolerances.
    """

    # Native fp32 reference achieves ~8e-6 rms; the bf16-output bug gave ~1.5e-3.
    MAPPING_RMS_TOL = 1e-4
    # r is a pure reduction: native reaches ~5e-8, the bug gave ~2.7e-3.
    R_RMS_TOL = 1e-5

    @staticmethod
    def _rms_rel(actual: Tensor, ref64: Tensor) -> float:
        a = actual.detach().to(torch.float64)
        r = ref64.detach().to(torch.float64)
        return ((a - r).pow(2).mean().sqrt() / r.abs().max().clamp_min(1e-30)).item()

    @pytest.mark.parametrize("M,n,hidden", [(256, 4, 4096), (128, 4, 1024)])
    def test_bf16_activations_fp32_params(self, M, n, hidden):
        """Fused mapping with production dtypes must match an fp64 reference."""
        from megatron.core.fusions.fused_mhc_kernels import fused_proj_rms_compute_h

        _info()
        K = n * hidden
        N = n * n + 2 * n
        eps = compute_h_eps = 1e-6

        # Activations arrive in bf16; the mapping parameters are keep_in_fp32.
        x = torch.randn(M, K, device=DEVICE, dtype=torch.float32).to(torch.bfloat16)
        w = torch.randn(N, K, device=DEVICE, dtype=torch.float32) / math.sqrt(K)
        alpha_pre = torch.full((1,), 0.1, device=DEVICE, dtype=torch.float32)
        alpha_post = torch.full((1,), 0.1, device=DEVICE, dtype=torch.float32)
        alpha_res = torch.full((1,), 0.1, device=DEVICE, dtype=torch.float32)
        bias = torch.randn(N, device=DEVICE, dtype=torch.float32) * 0.1

        h_pre, h_post, h_res, r = fused_proj_rms_compute_h(
            x, w, alpha_pre, alpha_post, alpha_res, bias, n, eps, compute_h_eps
        )

        # fp64 reference from the same input values.
        x64, w64 = x.to(torch.float64), w.to(torch.float64)
        proj64 = x64 @ w64.t()
        r64 = x64.norm(dim=-1, keepdim=True) / math.sqrt(K)
        alpha64 = torch.cat(
            [
                alpha_pre.to(torch.float64).expand(n),
                alpha_post.to(torch.float64).expand(n),
                alpha_res.to(torch.float64).expand(N - 2 * n),
            ],
            dim=-1,
        )
        h64 = proj64 * alpha64.unsqueeze(0) / (r64 + eps) + bias.to(torch.float64).unsqueeze(0)

        assert self._rms_rel(h_pre, h64[..., :n].sigmoid() + compute_h_eps) < self.MAPPING_RMS_TOL
        assert self._rms_rel(h_post, h64[..., n : 2 * n].sigmoid() * 2) < self.MAPPING_RMS_TOL
        assert self._rms_rel(h_res, h64[..., 2 * n :]) < self.MAPPING_RMS_TOL
        assert self._rms_rel(r, r64) < self.R_RMS_TOL

    def test_native_fallback_accepts_mixed_dtypes(self):
        """The native fallback must run with bf16 activations x fp32 parameters."""
        from megatron.core.fusions.fused_mhc_kernels import _torch_proj_rms_compute_h

        M, n, K = 64, 4, 512
        N = n * n + 2 * n
        x = torch.randn(M, K, device=DEVICE, dtype=torch.bfloat16)
        w = torch.randn(N, K, device=DEVICE, dtype=torch.float32) / math.sqrt(K)
        one = torch.full((1,), 0.1, device=DEVICE, dtype=torch.float32)
        bias = torch.zeros(N, device=DEVICE, dtype=torch.float32)

        h_pre, h_post, h_res, r = _torch_proj_rms_compute_h(x, w, one, one, one, bias, n, 1e-6)
        for t in (h_pre, h_post, h_res, r):
            assert torch.isfinite(t).all()

    @_require_cutile
    def test_no_fp32_activation_copy(self):
        """cuTile must consume the bf16 activations, not an fp32 copy of them.

        The kernels load and cast each tile independently, so normalizing the
        activation dtype ahead of the launch would only cost memory.
        """
        from megatron.core.fusions.fused_mhc_kernels import fused_proj_rms_compute_h

        _info()
        M, n, hidden = 4096, 4, 4096
        K, N = n * hidden, n * n + 2 * n
        x = torch.randn(M, K, device=DEVICE, dtype=torch.bfloat16)
        w = torch.randn(N, K, device=DEVICE, dtype=torch.float32) / math.sqrt(K)
        one = torch.full((1,), 0.1, device=DEVICE, dtype=torch.float32)
        bias = torch.zeros(N, device=DEVICE, dtype=torch.float32)

        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        before = torch.cuda.memory_allocated()
        fused_proj_rms_compute_h(x, w, one, one, one, bias, n, 1e-6)
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() - before

        fp32_activation_copy = M * K * 4
        assert peak < fp32_activation_copy // 2, (
            f"peak allocation {peak} suggests the activations were upcast "
            f"(an fp32 copy of x is {fp32_activation_copy} bytes)"
        )

    def test_public_entry_point_native_branch(self, monkeypatch):
        """The public op must honor the explicit native backend policy."""
        from megatron.core.fusions import fused_mhc_kernels as fused_mod

        _info()
        monkeypatch.setattr(fused_mod, "is_cutile_available", lambda: False)

        M, n, K = 64, 4, 512
        N = n * n + 2 * n
        x = torch.randn(M, K, device=DEVICE, dtype=torch.bfloat16)
        w = torch.randn(N, K, device=DEVICE, dtype=torch.float32) / math.sqrt(K)
        one = torch.full((1,), 0.1, device=DEVICE, dtype=torch.float32)
        bias = torch.zeros(N, device=DEVICE, dtype=torch.float32)

        outs = fused_mod.fused_proj_rms_compute_h(
            x, w, one, one, one, bias, n, 1e-6, backend="native"
        )
        for t in outs:
            assert torch.isfinite(t).all()


def _skip_unless_backend(backend: str) -> None:
    if backend == "triton" and not is_triton_available():
        pytest.skip("Triton mHC backend unavailable")
    if backend == "cutile" and not is_cutile_available():
        pytest.skip("cuTile mHC backend unavailable")


class TestMappingOutputDtype:
    """The mapping kernels emit activation-dtype outputs bit-identical to a cast.

    ``compute_mappings`` used to cast the fp32 h_pre/h_post/h_res to the
    activation dtype with three separate kernels (plus three cast-backward
    kernels). The kernels now round their fp32 results straight to
    ``out_dtype``; forward outputs and every gradient must stay bit-identical.
    """

    @pytest.mark.parametrize("backend", ["triton", "cutile", "native"])
    def test_sinkhorn_out_dtype_is_bitwise_cast(self, backend):
        from megatron.core.fusions.fused_mhc_kernels import fused_sinkhorn

        _skip_unless_backend(backend)
        _info()
        iters, eps = 20, 1e-6
        logits = torch.randn(16, 2, 4, 4, device=DEVICE, dtype=torch.float32)
        grad_out = torch.randn(16, 2, 4, 4, device=DEVICE, dtype=torch.bfloat16)

        ref_in = logits.clone().requires_grad_(True)
        ref_out = fused_sinkhorn(ref_in, iters, eps, backend=backend).to(torch.bfloat16)
        ref_out.backward(grad_out)

        test_in = logits.clone().requires_grad_(True)
        test_out = fused_sinkhorn(test_in, iters, eps, backend=backend, out_dtype=torch.bfloat16)
        test_out.backward(grad_out)

        assert test_out.dtype == torch.bfloat16
        assert test_in.grad.dtype == torch.float32
        assert torch.equal(test_out, ref_out)
        assert torch.equal(test_in.grad, ref_in.grad)

    @pytest.mark.parametrize("backend", ["cutile", "native"])
    @pytest.mark.parametrize("M,n,hidden", [(256, 4, 1024), (128, 4, 4096)])
    def test_proj_rms_compute_h_out_dtype_is_bitwise_cast(self, backend, M, n, hidden):
        from megatron.core.fusions.fused_mhc_kernels import fused_proj_rms_compute_h

        _skip_unless_backend(backend)
        _info()
        K, N = n * hidden, n * n + 2 * n
        eps = compute_h_eps = 1e-6
        x = torch.randn(M, K, device=DEVICE, dtype=torch.bfloat16)
        w = torch.randn(N, K, device=DEVICE, dtype=torch.float32) / math.sqrt(K)
        scalars = [torch.full((1,), 0.1, device=DEVICE, dtype=torch.float32) for _ in range(3)]
        bias = torch.randn(N, device=DEVICE, dtype=torch.float32) * 0.1
        g_pre = torch.randn(M, n, device=DEVICE, dtype=torch.bfloat16)
        g_post = torch.randn(M, n, device=DEVICE, dtype=torch.bfloat16)
        g_res = torch.randn(M, n * n, device=DEVICE, dtype=torch.float32)

        def run(out_dtype):
            leaves = [t.clone().requires_grad_(True) for t in (x, w, *scalars, bias)]
            h_pre, h_post, h_res, _ = fused_proj_rms_compute_h(
                *leaves, n, eps, compute_h_eps, backend=backend, out_dtype=out_dtype
            )
            if out_dtype is None:
                h_pre, h_post = h_pre.to(torch.bfloat16), h_post.to(torch.bfloat16)
            torch.autograd.backward([h_pre, h_post, h_res], [g_pre, g_post, g_res])
            return (h_pre, h_post, h_res), tuple(leaf.grad for leaf in leaves)

        (ref_outs, ref_grads), (test_outs, test_grads) = run(None), run(torch.bfloat16)
        assert test_outs[0].dtype == test_outs[1].dtype == torch.bfloat16
        assert test_outs[2].dtype == torch.float32
        for ref, test in zip(ref_outs + ref_grads, test_outs + test_grads):
            assert test.dtype == ref.dtype
            assert torch.equal(test, ref)


def _assert_accumulated(actual: Tensor, prev: Tensor, fresh: Tensor, msg: str) -> None:
    """``actual`` must equal ``prev + fresh`` rounded once from fp32 (one bf16 ulp slack)."""
    expected = (prev.float() + fresh.float()).to(actual.dtype)
    torch.testing.assert_close(actual, expected, atol=1e-2, rtol=1e-2, msg=msg)


class TestBackwardAccumulateKernels:
    """In-place dX accumulation used by the shared residual-stream gradient sink."""

    @pytest.mark.parametrize("backend", ["triton", "cutile"])
    @pytest.mark.parametrize("with_bias", [True, False])
    @pytest.mark.parametrize("s,b,n,C", [(4, 2, 4, 1024), (64, 1, 4, 4096)])
    def test_h_post_bda_bwd_accumulates_g_res(self, backend, with_bias, s, b, n, C):
        from megatron.core.fusions import fused_mhc_kernels as fused_mod

        _skip_unless_backend(backend)
        bwd = (
            fused_mod._triton_h_post_bda_bwd
            if backend == "triton"
            else fused_mod._cutile_h_post_bda_bwd
        )
        go, orig = _rand(s, b, n, C), _rand(s, b, n, C)
        h_res, h_post, x = _rand(s, b, n, n), _rand(s, b, n), _rand(s, b, C)
        bias = _rand(C) if with_bias else None
        prev = _rand(s, b, n, C)

        fresh = bwd(go, h_res, orig, h_post, x, bias)
        target = prev.clone()
        accumulated = bwd(go, h_res, orig, h_post, x, bias, g_res_out=target)

        assert accumulated[1].data_ptr() == target.data_ptr()
        _assert_accumulated(accumulated[1], prev, fresh[1], "g_res")
        for index, name in ((0, "g_hr"), (2, "g_hp"), (3, "g_x")):
            assert torch.equal(accumulated[index], fresh[index]), name
        if with_bias:
            assert torch.equal(accumulated[4], fresh[4])

    @_require_cutile
    # C=3072: the accumulating launch's 2048-wide C tiles end in a partial tile.
    @pytest.mark.parametrize("s,b,n,C", [(4, 2, 4, 1024), (64, 1, 4, 4096), (8, 1, 4, 3072)])
    def test_h_aggregate_bwd_accumulates_gx(self, s, b, n, C):
        from megatron.core.fusions.fused_mhc_kernels import _cutile_h_aggregate_bwd

        go, x, h_pre = _rand(s, b, C), _rand(s, b, n, C), _rand(s, b, n)
        prev = _rand(s, b, n, C)

        fresh_gx, fresh_gh = _cutile_h_aggregate_bwd(go, x, h_pre)
        target = prev.clone()
        gx, gh = _cutile_h_aggregate_bwd(go, x, h_pre, gx_out=target)

        assert gx.data_ptr() == target.data_ptr()
        _assert_accumulated(gx, prev, fresh_gx, "gx")
        assert torch.equal(gh, fresh_gh)

    @_require_cutile
    @pytest.mark.parametrize(
        "M,n,hidden", [(256, 4, 4096), (384, 4, 2048), (64, 4, 2048), (128, 4, 1024)]
    )
    def test_proj_rms_compute_h_bwd_accumulates_grad_x(self, M, n, hidden):
        """Covers both the K >= 8192 kernel and the small-K work-stealing kernel.

        The K >= 8192 cases split the M loop 4, 2 and 1 ways.
        """
        from megatron.core.fusions.fused_mhc_kernels import (
            _cutile_fused_compute_h_proj_rms_bwd,
            _cutile_proj_rms_compute_h_fwd,
        )

        K, N = n * hidden, n * n + 2 * n
        eps = compute_h_eps = 1e-6
        x = torch.randn(M, K, device=DEVICE, dtype=torch.bfloat16)
        w = torch.randn(N, K, device=DEVICE, dtype=torch.float32) / math.sqrt(K)
        a_pre, a_post, a_res = (
            torch.full((1,), 0.1, device=DEVICE, dtype=torch.float32) for _ in range(3)
        )
        bias = torch.randn(N, device=DEVICE, dtype=torch.float32) * 0.1
        h_pre, h_post, h_res, r, proj, _, _ = _cutile_proj_rms_compute_h_fwd(
            x, w, bias, a_pre, a_post, a_res, n, eps, compute_h_eps
        )
        grads_in = (torch.randn_like(h_pre), torch.randn_like(h_post), torch.randn_like(h_res))

        def run(**kwargs):
            return _cutile_fused_compute_h_proj_rms_bwd(
                x,
                w,
                *grads_in,
                h_pre,
                h_post,
                h_res,
                proj,
                r,
                None,
                a_pre,
                a_post,
                a_res,
                bias,
                n,
                eps,
                compute_h_eps,
                **kwargs,
            )

        prev = torch.randn_like(x)
        fresh = run()
        target = prev.clone()
        accumulated = run(grad_x_out=target)

        assert accumulated[0].data_ptr() == target.data_ptr()
        _assert_accumulated(accumulated[0], prev, fresh[0], "grad_x")
        for got, want in zip(accumulated[1:], fresh[1:]):
            assert torch.equal(got, want)


class _SinkProducer(torch.autograd.Function):
    """Minimal sink-aware consumer: y = scale * x, dX written to or added into the sink."""

    @staticmethod
    def forward(ctx, x, scale, grad_sink):
        ctx.scale, ctx.grad_sink = scale, grad_sink
        return x * scale

    @staticmethod
    def backward(ctx, grad_output):
        from megatron.core.fusions.fused_mhc_kernels import _claim_grad_sink

        grad = grad_output * ctx.scale
        use_sink, target = _claim_grad_sink(ctx.grad_sink, grad, True)
        if not use_sink:
            return grad, None, None
        if target is not None:
            grad = target.add_(grad)
        ctx.grad_sink.publish(grad)
        return None, None, None


class TestStreamGradSinkProtocol:
    """BroadcastTensorFused + MHCStreamGradSink sum every consumer exactly once."""

    @pytest.mark.parametrize("sink_users", [(), (0,), (2,), (0, 1), (1, 2), (0, 1, 2)])
    @pytest.mark.parametrize("unused", [None, 1])
    def test_any_mix_of_sink_and_autograd_consumers(self, sink_users, unused):
        from megatron.core.transformer.hyper_connection import (
            BroadcastTensorFused,
            MHCStreamGradSink,
            native_fused_add_3,
        )

        x = torch.randn(4, 2, 32, device=DEVICE, requires_grad=True)
        scales = (2.0, 3.0, 5.0)
        sink = MHCStreamGradSink(x)
        aliases = BroadcastTensorFused.apply(x, native_fused_add_3, sink)
        outputs = [
            _SinkProducer.apply(alias, scale, sink if i in sink_users else None)
            for i, (alias, scale) in enumerate(zip(aliases, scales))
            if i != unused
        ]
        # Run backward in reverse forward order, as autograd does for a layer.
        torch.autograd.backward(outputs[::-1], [torch.ones_like(o) for o in outputs[::-1]])

        expected = sum(scale for i, scale in enumerate(scales) if i != unused)
        torch.testing.assert_close(x.grad, torch.full_like(x, expected), atol=0, rtol=0)
        assert sink.take() is None

    def test_sink_rejects_mismatched_gradients(self):
        from megatron.core.transformer.hyper_connection import MHCStreamGradSink

        x = torch.randn(4, 2, 32, device=DEVICE, dtype=torch.bfloat16)
        sink = MHCStreamGradSink(x)
        assert sink.accepts(torch.empty(8, 32, device=DEVICE, dtype=torch.bfloat16))
        assert not sink.accepts(torch.empty(8, 32, device=DEVICE, dtype=torch.float32))
        assert not sink.accepts(torch.empty(8, 31, device=DEVICE, dtype=torch.bfloat16))
        sink.publish(torch.zeros(8, 32, device=DEVICE, dtype=torch.bfloat16))
        with pytest.raises(RuntimeError, match="instead of accumulating"):
            sink.publish(torch.zeros(8, 32, device=DEVICE, dtype=torch.bfloat16))

    def test_unused_aliases_do_not_materialize_zero_grads(self):
        from megatron.core.transformer.hyper_connection import BroadcastTensorFused

        calls = []

        def counting_add_3(a, b, c):
            calls.append((a, b, c))
            return a + b + c

        x = torch.randn(4, 2, 32, device=DEVICE, requires_grad=True)
        first, _, _ = BroadcastTensorFused.apply(x, counting_add_3)
        (first * 2).sum().backward()

        assert calls == []
        torch.testing.assert_close(x.grad, torch.full_like(x, 2.0))


class TestCutileHAggregateBackwardReduction:
    """Regression: h_aggregate backward is the only other cuTile-only op.

    `grad_h` is a reduction over the hidden dimension; evaluating the product
    in bf16 before the fp32 accumulate made it ~2.5x noisier than the torch
    reference at production widths.
    """

    @_require_cutile
    @pytest.mark.parametrize("tokens,n,C", [(8192, 4, 1536), (2048, 4, 4096)])
    def test_grad_h_reduction_not_worse_than_torch(self, tokens, n, C):
        """cuTile grad_h must be at least as accurate as the torch reference."""
        from megatron.core.fusions.fused_mhc_kernels import (
            _cutile_h_aggregate_bwd,
            _torch_h_aggregate_bwd,
        )

        _info()
        s, b = 1, tokens
        x = torch.randn(s, b, n, C, device=DEVICE, dtype=torch.float32).to(DTYPE)
        h_pre = (torch.rand(s, b, n, device=DEVICE, dtype=torch.float32) + 0.5).to(DTYPE)
        go = torch.randn(s, b, C, device=DEVICE, dtype=torch.float32).to(DTYPE)

        goe = go.double().unsqueeze(2)
        ref_gx = goe * h_pre.double().unsqueeze(-1)
        ref_gh = (goe * x.double()).sum(-1)

        def rel(a: Tensor, r: Tensor) -> float:
            a, r = a.double().flatten(), r.double().flatten()
            return ((a - r).pow(2).mean().sqrt() / r.pow(2).mean().sqrt()).item()

        t_gx, t_gh = _torch_h_aggregate_bwd(go, x, h_pre)
        c_gx, c_gh = _cutile_h_aggregate_bwd(go, x, h_pre)

        # grad_x is a pure elementwise product — it must stay bit-identical.
        assert torch.equal(c_gx, t_gx)
        # A bf16 product before the fp32 accumulate showed up here as ~2.5x.
        assert rel(c_gh, ref_gh) <= rel(t_gh, ref_gh) * 1.1


def test_all_mhc_backends_declare_determinism():
    """Every concrete backend declares a valid bit-exact determinism status."""
    from megatron.core.fusions.fused_mhc_kernels import MHC_BACKEND_DETERMINISM

    valid_statuses = {"deterministic", "nondeterministic", "unknown"}
    assert set(MHC_BACKEND_DETERMINISM) == {"native", "triton", "cutile"}
    assert set(MHC_BACKEND_DETERMINISM.values()) <= valid_statuses


class TestExplicitBackendDispatch:
    """Configuration-driven dispatch must be strict and stable through backward."""

    def test_backend_logging_is_once_per_policy(self, monkeypatch):
        from megatron.core.fusions import fused_mhc_kernels as fused_mod

        log_calls = []
        warning_calls = []
        monkeypatch.setattr(fused_mod, "_BACKEND_INFO_LOGGED", set())
        monkeypatch.setattr(
            fused_mod,
            "_mhc_backend_status",
            lambda backend: (f"policy={backend}; all native", True),
        )
        monkeypatch.setattr(fused_mod, "safe_get_rank", lambda: 0)
        monkeypatch.setattr(fused_mod, "log_single_rank", lambda *args: log_calls.append(args))
        monkeypatch.setattr(
            fused_mod.warnings,
            "warn",
            lambda message, *args, **kwargs: warning_calls.append(message),
        )

        for backend in ("native", "native", "auto", "auto"):
            fused_mod.log_fused_mhc_backend_once(backend)

        assert len(log_calls) == 2
        assert [call[1] for call in log_calls] == [
            fused_mod.logging.INFO,
            fused_mod.logging.WARNING,
        ]
        assert len(warning_calls) == 1
        assert "falling back to native torch" in str(warning_calls[0])

    @pytest.mark.parametrize("backend", ["triton", "cutile"])
    def test_unavailable_explicit_backend_fails(self, monkeypatch, backend):
        from megatron.core.fusions import fused_mhc_kernels as fused_mod

        if backend == "triton":
            monkeypatch.setattr(fused_mod, "is_triton_available", lambda: False)
        else:
            monkeypatch.setattr(fused_mod, "is_cutile_available", lambda: False)

        logits = _rand(1, 1, 2, 2)
        with pytest.raises(RuntimeError, match=backend):
            fused_mod.fused_sinkhorn(logits, 2, backend=backend)

    def test_h_aggregate_forward_backward_share_backend_policy(self, monkeypatch):
        from megatron.core.fusions import fused_mhc_kernels as fused_mod

        seen = []

        def get_triton_forward(backend):
            seen.append(("forward", backend))
            return fused_mod.native_h_aggregate

        def use_cutile(backend):
            seen.append(("backward", backend))
            return False

        monkeypatch.setattr(fused_mod, "is_triton_available", lambda: True)
        monkeypatch.setattr(fused_mod, "_get_triton_h_aggregate_fwd", get_triton_forward)
        monkeypatch.setattr(fused_mod, "_backend_uses_cutile", use_cutile)

        x = _rand(2, 2, 2, 8).requires_grad_(True)
        h_pre = _rand(2, 2, 2).requires_grad_(True)
        fused_mod.fused_h_aggregate(x, h_pre, backend="triton").sum().backward()

        assert ("forward", "triton") in seen
        assert ("backward", "triton") in seen
        assert x.grad is not None
        assert h_pre.grad is not None

    def test_h_aggregate_auto_mixes_triton_forward_and_cutile_backward(self, monkeypatch):
        from megatron.core.fusions import fused_mhc_kernels as fused_mod

        seen = []

        def get_triton_forward(backend):
            seen.append(("forward", backend, "triton"))
            return fused_mod.native_h_aggregate

        def cutile_backward(grad_output, x, h_pre):
            seen.append(("backward", "auto", "cutile"))
            return fused_mod._torch_h_aggregate_bwd(grad_output, x, h_pre)

        monkeypatch.setattr(fused_mod, "is_triton_available", lambda: True)
        monkeypatch.setattr(fused_mod, "is_cutile_available", lambda: True)
        monkeypatch.setattr(fused_mod, "_get_triton_h_aggregate_fwd", get_triton_forward)
        monkeypatch.setattr(fused_mod, "_cutile_h_aggregate_bwd", cutile_backward, raising=False)

        x = _rand(2, 2, 2, 8).requires_grad_(True)
        h_pre = _rand(2, 2, 2).requires_grad_(True)
        fused_mod.fused_h_aggregate(x, h_pre, backend="auto").sum().backward()

        assert seen == [("forward", "auto", "triton"), ("backward", "auto", "cutile")]
        assert x.grad is not None
        assert h_pre.grad is not None

    def test_h_post_bda_forward_backward_share_backend_policy(self, monkeypatch):
        from megatron.core.fusions import fused_mhc_kernels as fused_mod

        seen = []

        def get_triton_forward(backend):
            seen.append(("forward", backend))
            return fused_mod.native_h_post_bda

        def get_triton_backward(backend):
            seen.append(("backward", backend))
            return fused_mod._torch_h_post_bda_bwd

        monkeypatch.setattr(fused_mod, "is_triton_available", lambda: True)
        monkeypatch.setattr(fused_mod, "_get_triton_h_post_bda_fwd", get_triton_forward)
        monkeypatch.setattr(fused_mod, "_get_triton_h_post_bda_bwd", get_triton_backward)

        h_res = _rand(2, 2, 2, 2).requires_grad_(True)
        residual = _rand(2, 2, 2, 8).requires_grad_(True)
        h_post = _rand(2, 2, 2).requires_grad_(True)
        x = _rand(2, 2, 8).requires_grad_(True)
        bias = _rand(8).requires_grad_(True)
        fused_mod.fused_h_post_bda(
            h_res, residual, h_post, x, bias, backend="triton"
        ).sum().backward()

        assert seen == [("forward", "triton"), ("backward", "triton")]
        assert all(tensor.grad is not None for tensor in (h_res, residual, h_post, x, bias))
