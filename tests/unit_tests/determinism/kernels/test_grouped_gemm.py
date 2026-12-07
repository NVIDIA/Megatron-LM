# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Bit-exact grouped-projection outputs and gradients under competing GPU work."""

import unittest

import torch

from megatron.core.fusions.fused_grouped_gemm import grouped_gemm_bf16_fp32
from tests.unit_tests.determinism.kernels.harness import assert_replays_bit_exact, seeded


@unittest.skipUnless(torch.cuda.is_available(), "CUDA Triton grouped projection")
class TestGroupedProjectionReplay(unittest.TestCase):
    """Replay fixed tiled reductions, including empty experts and both input dtypes."""

    def test_forward_and_all_gradients_replay_bit_exactly(self):
        seeded(853)
        counts = (257, 0, 31, 736)
        offsets = torch.tensor(counts, dtype=torch.int32, device="cuda").cumsum(0).int()
        for dtype in (torch.bfloat16, torch.float32):
            with self.subTest(dtype=dtype):
                inputs = (
                    torch.randn(sum(counts), 256, device="cuda", dtype=torch.bfloat16)
                    .to(dtype)
                    .requires_grad_()
                )
                weights = (
                    torch.randn(4, 256, 1280, device="cuda", dtype=torch.bfloat16) * 0.02
                ).requires_grad_()
                upstream = torch.randn(sum(counts), 1280, device="cuda")
                assert_replays_bit_exact(
                    lambda x, w: grouped_gemm_bf16_fp32(
                        x, w, offsets, input_is_bf16=dtype == torch.float32
                    ),
                    (inputs, weights),
                    grad_outputs={"out": upstream},
                    replays=3,
                    contention=True,
                    what=f"grouped_bf16_fp32_{dtype}",
                )


if __name__ == "__main__":
    unittest.main()
