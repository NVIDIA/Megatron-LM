# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Fused clipped activation parity with independent PyTorch arithmetic."""

import unittest

import torch

from megatron.core.models.dit.grouped_layers import swiglu7
from tests.unit_tests.models.dit.test_minimax_h3_te import assert_similarity


@unittest.skipUnless(torch.cuda.is_available(), "Fused activation requires CUDA")
class TestSwiGLU7(unittest.TestCase):
    def test_forward_backward_and_clamp_boundaries(self):
        torch.manual_seed(77)
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype):
                inputs = torch.randn(127, 514, device="cuda", dtype=dtype) * 8
                inputs[0, :14] = torch.tensor(
                    [-20, -8, -7, -7, -1, 0, 0, 1, 7, 7, 8, 8, 20, 10], device="cuda", dtype=dtype
                )
                inputs.requires_grad_()
                reference = inputs.detach().clone().requires_grad_()
                actual = swiglu7(inputs)
                gate = reference.float()[..., ::2].clamp(max=7)
                up = reference.float()[..., 1::2].clamp(-7, 7)
                expected = (gate * torch.sigmoid(1.702 * gate) * (up + 1)).to(dtype)
                assert_similarity(self, actual, expected, "clipped activation output")
                gradient = torch.randn_like(actual)
                actual.backward(gradient)
                expected.backward(gradient)
                assert_similarity(self, inputs.grad, reference.grad, "clipped activation gradient")
                # Saturated clamp branches must have exactly zero derivatives.
                self.assertTrue((inputs.grad[..., ::2][inputs.detach()[..., ::2] > 7] == 0).all())
                self.assertTrue(
                    (inputs.grad[..., 1::2][inputs.detach()[..., 1::2].abs() > 7] == 0).all()
                )
                torch.testing.assert_close(
                    inputs.grad[0, :14],
                    reference.grad[0, :14],
                    rtol=0.012 if dtype == torch.bfloat16 else 3e-6,
                    atol=2e-6,
                )

    def test_empty_rows_keep_backward_connection(self):
        inputs = torch.empty(0, 32, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        result = swiglu7(inputs)
        self.assertEqual(result.shape, (0, 16))
        result.sum().backward()
        self.assertEqual(inputs.grad.shape, inputs.shape)


if __name__ == "__main__":
    unittest.main()
