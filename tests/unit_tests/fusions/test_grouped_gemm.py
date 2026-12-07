# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Independent output and gradient checks for ragged BF16 grouped projections."""

import unittest

import torch


@unittest.skipUnless(torch.cuda.is_available(), "CUDA Triton grouped projection")
class TestGroupedBF16Matmul(unittest.TestCase):
    """Compare complete expert gradients against independent torch.matmul operations."""

    def test_ragged_empty_experts_and_projection_directions(self):
        from megatron.core.fusions.fused_grouped_gemm import grouped_gemm_bf16_fp32

        torch.manual_seed(852)
        previous_tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            for k, n in ((16, 16), (256, 1280), (1280, 256)):
                for dtype in (torch.bfloat16, torch.float32):
                    with self.subTest(k=k, n=n, dtype=dtype):
                        counts = (13, 0, 7, 65)
                        offsets = torch.tensor(counts, device="cuda", dtype=torch.int32)
                        offsets = offsets.cumsum(0).int()
                        source = torch.randn(sum(counts), k, device="cuda", dtype=torch.bfloat16)
                        inputs = source.to(dtype).requires_grad_()
                        weights = (
                            torch.randn(4, k, n, device="cuda", dtype=torch.bfloat16) * 0.02
                        ).requires_grad_()
                        reference_input = inputs.detach().clone().requires_grad_()
                        reference_weight = weights.detach().clone().requires_grad_()
                        actual = grouped_gemm_bf16_fp32(
                            inputs, weights, offsets, input_is_bf16=dtype == torch.float32
                        )
                        expected = torch.cat(
                            [
                                chunk.float() @ weight.float()
                                for chunk, weight in zip(
                                    reference_input.split(counts), reference_weight.unbind()
                                )
                            ]
                        )
                        upstream = torch.randn_like(actual)
                        actual.backward(upstream)
                        expected.backward(upstream)
                        self.assertEqual(actual.dtype, torch.float32)
                        torch.testing.assert_close(actual, expected, rtol=3e-5, atol=3e-5)
                        torch.testing.assert_close(
                            inputs.grad,
                            reference_input.grad,
                            rtol=0.025 if dtype == torch.bfloat16 else 3e-5,
                            atol=3e-5,
                        )
                        torch.testing.assert_close(
                            weights.grad, reference_weight.grad, rtol=0.025, atol=2e-5
                        )
                        self.assertEqual(torch.count_nonzero(weights.grad[1]).item(), 0)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = previous_tf32

    def test_fp32_inputs_require_explicit_bf16_source_contract(self):
        from megatron.core.fusions.fused_grouped_gemm import grouped_gemm_bf16_fp32

        inputs = torch.randn(3, 16, device="cuda", dtype=torch.float32)
        weights = torch.randn(2, 16, 16, device="cuda", dtype=torch.bfloat16)
        offsets = torch.tensor([0, 3], device="cuda", dtype=torch.int32)
        with self.assertRaisesRegex(TypeError, "explicit BF16-source contract"):
            grouped_gemm_bf16_fp32(inputs, weights, offsets)


if __name__ == "__main__":
    unittest.main()
