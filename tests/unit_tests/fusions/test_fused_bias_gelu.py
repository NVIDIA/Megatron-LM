# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import pytest
import torch
import torch.nn.functional as F

from megatron.core.fusions.fused_bias_geglu import bias_geglu_impl
from megatron.core.fusions.fused_bias_gelu import bias_gelu_impl

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# In FP16 the derivative's 0.1070322243 * x * x term overflows past |x| of about 780, where the
# derivative is 0 or 1.
VALUES = [-1000.0, -300.0, -3.0, -0.5, 0.0, 0.5, 3.0, 300.0, 1000.0]


def _grads(fn, *inputs):
    inputs = [x.detach().clone().requires_grad_() if x is not None else None for x in inputs]
    out = fn(*inputs)
    out.backward(torch.ones_like(out))
    return out.detach(), [x.grad for x in inputs if x is not None]


@pytest.mark.parametrize("stance", ["default", "force_eager"])
def test_bias_gelu_backward_matches_torch_in_fp16(stance):
    """bias_gelu_impl's input and bias gradients equal F.gelu(approximate="tanh")'s in FP16,
    compiled and eager, including inputs whose square overflows FP16."""
    x = torch.tensor(VALUES, dtype=torch.float16, device=DEVICE)
    bias = torch.zeros_like(x)
    with torch.compiler.set_stance(stance):
        out, (dx, dbias) = _grads(bias_gelu_impl, x, bias)
    ref_out, (ref_dx, _) = _grads(lambda x, b: F.gelu(x + b, approximate="tanh"), x, bias)
    assert torch.isfinite(dx).all() and torch.isfinite(dbias).all(), dx
    torch.testing.assert_close(dx, ref_dx)
    torch.testing.assert_close(dbias, ref_dx)
    torch.testing.assert_close(out, ref_out, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("stance", ["default", "force_eager"])
@pytest.mark.parametrize("with_bias", [False, True])
def test_bias_geglu_backward_matches_torch_in_fp16(stance, with_bias):
    """bias_geglu_impl's gradients equal those of F.gelu(approximate="tanh") gating in FP16,
    compiled and eager, with and without a bias, including gates whose square overflows FP16."""
    gate = torch.tensor(VALUES, dtype=torch.float16, device=DEVICE)
    y = torch.cat([gate, torch.full_like(gate, 2.0)]).unsqueeze(0)
    bias = torch.zeros(y.shape[-1], dtype=y.dtype, device=DEVICE) if with_bias else None

    def reference(y, bias):
        if bias is not None:
            y = y + bias
        y_1, y_2 = torch.chunk(y, 2, -1)
        return F.gelu(y_1, approximate="tanh") * y_2

    with torch.compiler.set_stance(stance):
        out, grads = _grads(bias_geglu_impl, y, bias)
    ref_out, ref_grads = _grads(reference, y, bias)
    for grad, ref_grad in zip(grads, ref_grads):
        assert torch.isfinite(grad).all(), grad
        torch.testing.assert_close(grad, ref_grad)
    torch.testing.assert_close(out, ref_out, rtol=1e-2, atol=1e-2)
