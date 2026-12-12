# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Bit-exact replay of ``GroupedExpertLinear`` and ``MultiHeadLatentMoE`` under GPU contention."""

import pytest
import torch

from megatron.core.transformer.moe.multi_head_latent_moe import (
    GroupedExpertLinear,
    MultiHeadLatentMoE,
)
from tests.unit_tests.determinism.kernels.harness import (
    assert_module_replays_bit_exact,
    deterministic_algorithms,
    seeded,
)

pytestmark = [
    pytest.mark.single_rank,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU"),
]


class _GroupedLinearReplayWrapper(torch.nn.Module):
    def __init__(self, proj: GroupedExpertLinear, counts: torch.Tensor):
        super().__init__()
        self.proj = proj
        self.register_buffer("counts", counts)

    def forward(self, inp: torch.Tensor) -> torch.Tensor:
        return self.proj(inp, self.counts)


def test_grouped_expert_linear_replays_bit_exact():
    seeded(853)
    counts = torch.tensor([257, 0, 31, 736], device="cuda", dtype=torch.int64)
    proj = GroupedExpertLinear(4, 256, 1280, torch.bfloat16).cuda()
    wrapper = _GroupedLinearReplayWrapper(proj, counts)
    x = torch.randn(1024, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)

    with deterministic_algorithms(True):
        assert_module_replays_bit_exact(
            wrapper, (x,), replays=3, contention=True, what="te_grouped_expert_linear_bf16"
        )


@pytest.mark.parametrize("num_heads", [1, 4])
def test_multi_head_latent_moe_replays_bit_exact(num_heads: int):
    seeded(911 + num_heads)
    moe = MultiHeadLatentMoE(
        256 * num_heads,
        num_heads,
        8,
        2,
        128,
        torch.bfloat16,
        moe_permute_fusion=True,
        moe_router_fusion=True,
    ).cuda()
    with torch.no_grad():
        moe.router.expert_bias.copy_(
            torch.linspace(-0.05, 0.05, num_heads * 8, device="cuda", dtype=torch.float32)
        )
    h = torch.randn(512, 256 * num_heads, device="cuda", dtype=torch.bfloat16, requires_grad=True)

    with deterministic_algorithms(True):
        assert_module_replays_bit_exact(
            moe, (h,), replays=3, contention=True, what=f"multi_head_latent_moe_h{num_heads}_bf16"
        )
