# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Tests for multi_read_rmsnorm (moe_fuse_input_grad) against an FP32 autograd reference."""

import pytest
import torch

from megatron.core.fusions.fused_multi_read_rmsnorm import (
    HAVE_TRITON,
    can_use_multi_read_rmsnorm,
    multi_read_rmsnorm,
    multi_read_rmsnorm_module,
    rmsnorm_module_supports_multi_read,
)

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and HAVE_TRITON), reason="needs a GPU and Triton"
)


def _rel(actual, expected):
    return ((actual.float() - expected).norm() / expected.norm()).item()


def reference_rmsnorm(x, weight, eps, zero_centered_gamma=False):
    """Plain PyTorch RMSNorm in FP32."""
    w = weight.float() + 1.0 if zero_centered_gamma else weight.float()
    xf = x.float()
    rstd = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return (xf * rstd * w).to(x.dtype)


def _reference(x, weight, eps, zero_centered, read_grads, residual_grad):
    """FP32 autograd: every read and the residual branch are separate consumers of x."""
    xr = x.detach().float().requires_grad_()
    wr = weight.detach().float().requires_grad_()
    y = reference_rmsnorm(xr, wr, eps, zero_centered)
    loss = sum((y * g.float()).sum() for g in read_grads if g is not None)
    if residual_grad is not None:
        loss = loss + (xr * residual_grad.float()).sum()
    loss.backward()
    return y.detach(), xr.grad, wr.grad


@pytest.mark.parametrize("num_reads", [1, 2, 3])
@pytest.mark.parametrize("return_residual", [False, True])
@pytest.mark.parametrize("zero_centered", [False, True])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("shape", [(64, 3, 1024), (257, 1, 7168), (5, 2, 1000)])
def test_matches_fp32_reference(num_reads, return_residual, zero_centered, dtype, shape):
    torch.manual_seed(0)
    hidden = shape[-1]
    x = torch.randn(shape, device="cuda", dtype=dtype)
    weight = (torch.randn(hidden, device="cuda") * 0.1 + (0.0 if zero_centered else 1.0)).to(dtype)
    read_grads = [torch.randn_like(x) for _ in range(num_reads)]
    residual_grad = torch.randn_like(x) if return_residual else None
    ref_y, ref_dx, ref_dw = _reference(x, weight, 1e-5, zero_centered, read_grads, residual_grad)

    xt = x.clone().requires_grad_()
    wt = weight.clone().requires_grad_()
    outputs = multi_read_rmsnorm(xt, wt, 1e-5, num_reads, zero_centered, return_residual)
    assert len(outputs) == num_reads + int(return_residual)
    # One storage: every read is the same normalized tensor.
    for out in outputs[1:num_reads]:
        assert out.data_ptr() == outputs[0].data_ptr()
    if return_residual:
        assert outputs[-1].data_ptr() == xt.data_ptr()
    tol = 1e-2 if dtype == torch.bfloat16 else 1e-5
    assert _rel(outputs[0], ref_y) < tol
    grads = read_grads + ([residual_grad] if return_residual else [])
    torch.autograd.backward(list(outputs), grads)
    assert _rel(xt.grad, ref_dx) < tol
    assert _rel(wt.grad, ref_dw) < tol


@pytest.mark.parametrize("used", [(True, False, True), (False, True, False), (False, False, False)])
def test_unused_reads_get_no_gradient(used):
    """A read that no consumer uses contributes nothing; the others are still summed."""
    torch.manual_seed(1)
    x = torch.randn(33, 2, 512, device="cuda", dtype=torch.bfloat16)
    weight = torch.ones(512, device="cuda", dtype=torch.bfloat16)
    read_grads = [torch.randn_like(x) if u else None for u in used]
    residual_grad = torch.randn_like(x)
    _, ref_dx, ref_dw = _reference(x, weight, 1e-6, False, read_grads, residual_grad)
    xt = x.clone().requires_grad_()
    wt = weight.clone().requires_grad_()
    reads = multi_read_rmsnorm(xt, wt, 1e-6, 3, return_residual=True)
    tensors = [r for r, u in zip(reads[:3], used) if u] + [reads[3]]
    grads = [g for g in read_grads if g is not None] + [residual_grad]
    torch.autograd.backward(tensors, grads)
    assert _rel(xt.grad, ref_dx) < 1e-2
    if any(used):
        assert _rel(wt.grad, ref_dw) < 1e-2
    else:
        assert wt.grad is None or wt.grad.abs().max() == 0


def test_sum_matches_autograd_of_separate_consumers():
    """Three consumers of separate reads give the same gradient as of one shared read."""
    torch.manual_seed(2)
    x = torch.randn(128, 1, 2048, device="cuda", dtype=torch.float32)
    weight = torch.randn(2048, device="cuda", dtype=torch.float32)
    # Elementwise readers, so no TF32 matmul changes the reader gradients.
    mats = [torch.randn(128, 1, 2048, device="cuda") for _ in range(3)]

    def loss_of(reads):
        return sum((r * m).sum() for r, m in zip(reads, mats))

    x1 = x.clone().requires_grad_()
    (y,) = multi_read_rmsnorm(x1, weight, 1e-6, 1)
    loss_of([y, y, y]).backward()
    x3 = x.clone().requires_grad_()
    loss_of(multi_read_rmsnorm(x3, weight, 1e-6, 3)).backward()
    torch.testing.assert_close(x3.grad, x1.grad, rtol=1e-5, atol=1e-5)


def test_retained_graph_double_backward():
    torch.manual_seed(3)
    x = torch.randn(16, 2, 256, device="cuda", dtype=torch.float32, requires_grad=True)
    weight = torch.randn(256, device="cuda", dtype=torch.float32, requires_grad=True)
    reads = multi_read_rmsnorm(x, weight, 1e-6, 2)
    loss = (reads[0] * 2).sum() + reads[1].square().sum()
    loss.backward(retain_graph=True)
    first = x.grad.clone()
    loss.backward()
    torch.testing.assert_close(x.grad, 2 * first)


def test_unsupported_inputs():
    x = torch.randn(4, 8, device="cuda")
    weight = torch.ones(8, device="cuda")
    assert not can_use_multi_read_rmsnorm(x, weight, 4)
    assert not can_use_multi_read_rmsnorm(x, weight, 0)
    assert not can_use_multi_read_rmsnorm(x.cpu(), weight.cpu(), 2)
    assert not can_use_multi_read_rmsnorm(x, torch.ones(9, device="cuda"), 2)
    with pytest.raises(ValueError, match="unsupported input"):
        multi_read_rmsnorm(x, weight, 1e-6, 4)


class _Norm(torch.nn.Module):
    def __init__(self, hidden, dtype, bias=False, zero_centered_gamma=None):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(hidden, device="cuda", dtype=dtype))
        self.bias = torch.nn.Parameter(torch.zeros_like(self.weight)) if bias else None
        self.eps = 1e-5
        if zero_centered_gamma is not None:
            self.zero_centered_gamma = zero_centered_gamma


def test_rmsnorm_module_helpers():
    """The module helpers use the module's weight, eps and zero_centered_gamma."""
    torch.manual_seed(5)
    x = torch.randn(16, 2, 512, device="cuda", dtype=torch.bfloat16)
    assert rmsnorm_module_supports_multi_read(_Norm(512, torch.bfloat16))
    assert not rmsnorm_module_supports_multi_read(_Norm(512, torch.bfloat16, bias=True))
    assert not rmsnorm_module_supports_multi_read(torch.nn.Linear(4, 4))
    for zero_centered in (False, True):
        norm = _Norm(512, torch.bfloat16, zero_centered_gamma=zero_centered)
        outs = multi_read_rmsnorm_module(norm, x, 2, zero_centered_gamma=not zero_centered)
        expected = multi_read_rmsnorm(x, norm.weight, norm.eps, 1, zero_centered)[0]
        assert len(outs) == 2 and torch.equal(outs[0], expected) and torch.equal(outs[1], expected)
    # A weight dtype that differs from the input: the caller runs the module itself.
    assert multi_read_rmsnorm_module(_Norm(512, torch.float32), x, 2) is None
