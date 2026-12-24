# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Source https://github.com/inclusionAI/megatron-lm/commit/ff74d2a351b1ba02b7144eea28ce92e48d26d5fb
# BSD-3-Clause, see LICENSE.

import pytest
import torch

from megatron.core.transformer.experimental_attention_variant.optimized_dsa.ops.absorbed_value_projection import (
    _TokenMajorValueProjection,
    project_absorbed_values,
)


@pytest.mark.parametrize("grad_x,grad_w", [(True, False), (False, True), (True, True)])
def test_token_major_derivatives(grad_x, grad_w):
    torch.manual_seed(114)
    x = torch.randn(2, 5, 3, 7, dtype=torch.double).transpose(0, 1).requires_grad_(grad_x)
    weight = torch.randn(3, 7, 4, dtype=torch.double).transpose(1, 2).requires_grad_(grad_w)
    dy = torch.randn(3, 2, 5, 4, dtype=torch.double).permute(2, 1, 0, 3)
    inputs = [t for t in (x, weight) if t.requires_grad]
    ref = torch.einsum("sbhc,hdc->sbhd", x, weight).contiguous()
    out = _TokenMajorValueProjection.apply(x, weight)
    torch.testing.assert_close(out, ref)
    assert out.is_contiguous()
    for higher_order in (False, True):
        opts = dict(create_graph=higher_order, retain_graph=True)
        expected = torch.autograd.grad(ref, inputs, dy, **opts)
        actual = torch.autograd.grad(out, inputs, dy, **opts)
        for grad, reference in zip(actual, expected):
            torch.testing.assert_close(grad, reference)
        if higher_order and grad_x and grad_w:
            tangents = [torch.randn_like(t) for t in expected]
            for grad, reference in zip(
                torch.autograd.grad(actual, inputs, tangents),
                torch.autograd.grad(expected, inputs, tangents),
            ):
                torch.testing.assert_close(grad, reference)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_token_major_projection():
    x = torch.randn(136, 1, 8, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(8, 32, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    ref = torch.einsum("sbhc,hdc->sbhd", x, w).contiguous()
    out = project_absorbed_values(x, w)
    dy = torch.randn_like(out)
    dx, dw = torch.autograd.grad(out, (x, w), dy)
    rx, rw = torch.autograd.grad(ref, (x, w), dy)
    assert out.is_contiguous() and dx.is_contiguous()
    for actual, expected in ((out, ref), (dx, rx), (dw, rw)):
        torch.testing.assert_close(actual, expected, atol=0.03125, rtol=0.016)
