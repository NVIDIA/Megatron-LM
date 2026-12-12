# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""The MoE row kernels on a tall buffer with few used rows, as the NVLS dispatcher
allocates: they compute exactly the used rows and leave the rest of the buffer alone."""

import pytest
import torch

from megatron.core.inference.moe.activations import padded_squared_relu
from megatron.core.inference.moe.permute import unpermute_tokens

SENTINEL = 7.0


def _scalar(n):
    return torch.tensor(n, dtype=torch.int32, device="cuda")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
class TestRowBound:

    @pytest.mark.parametrize("n_used", [0, 1, 37, 1000])
    def test_squared_relu_computes_used_rows_only(self, n_used):
        torch.manual_seed(0)
        height, width = 4096, 96
        x = torch.randn(height, width, device="cuda", dtype=torch.bfloat16)
        permutation_map = torch.randint(-1, 50, (height,), dtype=torch.int32, device="cuda")
        out = padded_squared_relu(x, permutation_map, _scalar(n_used), zero_padding=True)
        expected = torch.relu(x[:n_used].float()).square().to(torch.bfloat16)
        expected[permutation_map[:n_used] < 0] = 0
        torch.testing.assert_close(out[:n_used], expected)

    @pytest.mark.parametrize("n_used,valid", [(0, 0), (5, 3), (1500, 700)])
    def test_unpermute_leaves_rows_beyond_valid_untouched(self, n_used, valid):
        torch.manual_seed(1)
        height, num_tokens, hidden = 6000, 2048, 64
        expert_output = torch.randn(height, hidden, device="cuda", dtype=torch.bfloat16)
        probs = torch.rand(height, device="cuda", dtype=torch.float32)
        permutation_map = torch.full((height,), -1, dtype=torch.int32, device="cuda")
        if valid:
            permutation_map[:n_used] = torch.randint(0, valid, (n_used,), device="cuda").int()
            permutation_map[:n_used:7] = -1
        # Rows past n_used point at real tokens: reading them would corrupt the output.
        permutation_map[n_used:] = 0
        out = torch.full((num_tokens, hidden), SENTINEL, device="cuda", dtype=torch.float32)
        unpermute_tokens(
            expert_output, probs, permutation_map, num_tokens, _scalar(n_used), _scalar(valid), out
        )

        expected = torch.zeros(valid, hidden, device="cuda", dtype=torch.float32)
        live = permutation_map[:n_used] >= 0
        rows = torch.arange(n_used, device="cuda")[live]
        expected.index_add_(
            0, permutation_map[rows].long(), expert_output[rows].float() * probs[rows, None]
        )
        torch.testing.assert_close(out[:valid], expected, atol=1e-5, rtol=1e-5)
        assert torch.all(out[valid:] == SENTINEL)
