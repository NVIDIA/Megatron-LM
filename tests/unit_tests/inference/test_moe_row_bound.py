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
        height, num_tokens, hidden, topk = 6000, 2048, 64, 2
        expert_output = torch.randn(height, hidden, device="cuda", dtype=torch.bfloat16)
        probs = torch.rand(height, device="cuda", dtype=torch.float32)
        # Live tokens gather up to topk of the first n_used rows; -1 marks a non-local slot.
        slot_map = torch.full((num_tokens, topk), -1, dtype=torch.int32, device="cuda")
        if valid and n_used:
            slot_map[:valid] = torch.randint(0, n_used, (valid, topk), device="cuda").int()
            slot_map[:valid:5, 1] = -1
        # Slots of tokens past valid point at real rows: writing them would be visible.
        slot_map[valid:] = 0
        out = torch.full((num_tokens, hidden), SENTINEL, device="cuda", dtype=torch.float32)
        unpermute_tokens(expert_output, probs, slot_map, _scalar(valid), out)

        expected = torch.zeros(valid, hidden, device="cuda", dtype=torch.float32)
        for k in range(topk):
            rows = slot_map[:valid, k].long()
            live = rows >= 0
            expected[live] += expert_output[rows[live]].float() * probs[rows[live], None]
        torch.testing.assert_close(out[:valid], expected, atol=1e-5, rtol=1e-5)
        assert torch.all(out[valid:] == SENTINEL)
