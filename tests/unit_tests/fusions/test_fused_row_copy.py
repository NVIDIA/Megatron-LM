# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import pytest
import torch

from megatron.core.fusions.fused_row_copy import HAVE_TRITON, cat_last_dim, contiguous_rows

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


def test_contiguous_input_is_returned_unchanged():
    x = torch.randn(64, 2, 128, device="cuda")
    assert contiguous_rows(x) is x


@pytest.mark.parametrize(
    "shape, sl", [((256, 2, 2112), slice(0, 1536)), ((256, 1, 576), slice(0, 512))]
)
def test_row_strided_view_matches_contiguous(shape, sl):
    base = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
    x = base[..., sl].requires_grad_(True)
    ref = base[..., sl].requires_grad_(True)
    y = contiguous_rows(x)
    y_ref = ref.contiguous()
    assert y.is_contiguous()
    assert torch.equal(y, y_ref)
    grad = torch.randn_like(y_ref)
    y.backward(grad)
    y_ref.backward(grad)
    assert torch.equal(x.grad, ref.grad)


@pytest.mark.parametrize(
    "shape, cols",
    [
        ((4096, 1344), 1280),  # 8-byte aligned uint8 (NVFP4 columnwise_data)
        ((4096, 168), 160),  # 8-byte aligned uint8 (NVFP4 columnwise_scale_inv)
        ((256, 132), 124),  # 4-byte aligned uint8
        ((256, 131), 123),  # unaligned uint8
    ],
)
def test_uint8_widened_row_copy_matches_contiguous(shape, cols):
    """Widened uint8 row copies must be bit-identical to Tensor.contiguous."""
    base = torch.randint(0, 256, shape, device="cuda", dtype=torch.uint8)
    x = base[:, :cols]
    y = contiguous_rows(x)
    assert y.is_contiguous()
    assert y.dtype == torch.uint8
    assert torch.equal(y, x.contiguous())


@pytest.mark.parametrize(
    "make",
    [lambda: torch.randn(64, 32, device="cuda").t(), lambda: torch.randn(64, 2, 32)[:, :, :16]],
)
def test_other_layouts_fall_back_to_contiguous(make):
    """Views that are not rows at a uniform stride, and CPU tensors, use Tensor.contiguous."""
    x = make()
    y = contiguous_rows(x)
    assert y.is_contiguous()
    assert torch.equal(y, x.contiguous())


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("widths", [(7168, 7168), (512, 1536), (300, 77)])
@pytest.mark.parametrize("needs_grad", [(True, True), (True, False), (False, True)])
def test_cat_last_dim_matches_torch_cat(dtype, widths, needs_grad):
    """Same output and same input gradients as torch.cat, and the gradients are contiguous."""
    a0 = torch.randn(256, 2, widths[0], device="cuda", dtype=dtype)
    b0 = torch.randn(256, 2, widths[1], device="cuda", dtype=dtype)
    grad = torch.randn(256, 2, sum(widths), device="cuda", dtype=dtype)
    a, a_ref = (a0.clone().requires_grad_(needs_grad[0]) for _ in range(2))
    b, b_ref = (b0.clone().requires_grad_(needs_grad[1]) for _ in range(2))
    y = cat_last_dim(a, b)
    y_ref = torch.cat((a_ref, b_ref), -1)
    assert torch.equal(y, y_ref)
    # torch.autograd.grad returns the gradients as the backward gives them. Accumulation into
    # a leaf's .grad can make a strided gradient contiguous, so .grad cannot show the strides.
    inputs = [x for x in (a, b) if x.requires_grad]
    inputs_ref = [x for x in (a_ref, b_ref) if x.requires_grad]
    grads = torch.autograd.grad(y, inputs, grad)
    grads_ref = torch.autograd.grad(y_ref, inputs_ref, grad)
    for g, g_ref in zip(grads, grads_ref):
        assert torch.equal(g, g_ref)
        if HAVE_TRITON:  # without Triton, cat_last_dim is torch.cat and gives strided views
            assert g.is_contiguous()
            assert not g_ref.is_contiguous()  # torch.cat gives strided views: the test can see it


def test_cat_last_dim_without_grad_is_torch_cat():
    a = torch.randn(16, 1, 64, device="cuda")
    b = torch.randn(16, 1, 32, device="cuda")
    with torch.no_grad():
        assert torch.equal(cat_last_dim(a, b), torch.cat((a, b), -1))
    assert torch.equal(cat_last_dim(a, b), torch.cat((a, b), -1))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_negative_view_gradient(dtype):
    """A lazy negative view stores -grad; the copy must give the values PyTorch reads."""
    a = torch.randn(64, 2, 96, device="cuda", dtype=dtype, requires_grad=True)
    b = torch.randn(64, 2, 32, device="cuda", dtype=dtype, requires_grad=True)
    grad = torch.randn(64, 2, 128, device="cuda", dtype=dtype)
    neg_grad = torch._neg_view(grad)
    assert neg_grad.is_neg()
    grads = torch.autograd.grad(cat_last_dim(a, b), (a, b), neg_grad)
    assert torch.equal(grads[0], -grad[..., :96])
    assert torch.equal(grads[1], -grad[..., 96:])

    x = torch._neg_view(grad)[..., :96]
    assert torch.equal(contiguous_rows(x), -grad[..., :96])


@pytest.mark.parametrize("rows", [1, 64])
def test_mixed_and_complex_dtypes_match_torch_cat(rows):
    """Inputs of different dtypes, complex included, give the gradients torch.cat gives."""
    a = torch.randn(rows, 2, 16, device="cuda", dtype=torch.float32, requires_grad=True)
    b = torch.randn(rows, 2, 8, device="cuda", dtype=torch.complex64, requires_grad=True)
    a_ref, b_ref = (x.detach().clone().requires_grad_(True) for x in (a, b))
    y = cat_last_dim(a, b)
    y_ref = torch.cat((a_ref, b_ref), -1)
    assert torch.equal(y, y_ref)
    grad = torch.randn_like(y_ref)
    grads = torch.autograd.grad(y, (a, b), grad)
    grads_ref = torch.autograd.grad(y_ref, (a_ref, b_ref), grad)
    for g, g_ref in zip(grads, grads_ref):
        assert g.dtype == g_ref.dtype
        assert torch.equal(g, g_ref)

    c = torch.randn(rows, 2, 8, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    c_ref = c.detach().clone().requires_grad_(True)
    grads = torch.autograd.grad(cat_last_dim(a, c), (a, c), grad[..., :24].real)
    grads_ref = torch.autograd.grad(
        torch.cat((a_ref, c_ref), -1), (a_ref, c_ref), grad[..., :24].real
    )
    for g, g_ref in zip(grads, grads_ref):
        assert g.dtype == g_ref.dtype
        assert torch.equal(g, g_ref)


def test_cat_last_dim_compiles_with_fullgraph():
    """Dynamo traces the forward and the backward without graph breaks; same values as torch.cat."""
    a = torch.randn(64, 2, 96, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    b = torch.randn(64, 2, 32, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    a_ref, b_ref = (x.detach().clone().requires_grad_(True) for x in (a, b))
    grad = torch.randn(64, 2, 128, device="cuda", dtype=torch.bfloat16)
    torch._dynamo.reset()
    compiled = torch.compile(cat_last_dim, backend="aot_eager", fullgraph=True)
    y = compiled(a, b)
    y_ref = torch.cat((a_ref, b_ref), -1)
    assert torch.equal(y, y_ref)
    grads = torch.autograd.grad(y, (a, b), grad)
    grads_ref = torch.autograd.grad(y_ref, (a_ref, b_ref), grad)
    for g, g_ref in zip(grads, grads_ref):
        assert torch.equal(g, g_ref)
