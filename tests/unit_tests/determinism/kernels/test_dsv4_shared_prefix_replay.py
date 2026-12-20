# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Replay the shared DSv4 compressor gathers and one-to-many next-token edges."""

import pytest
import torch

from megatron.core.transformer.experimental_attention_variant.csa_utils.shared_prefix_cp import (
    build_shared_prefix_context,
)
from megatron.core.transformer.experimental_attention_variant.deepseek_v4_hybrid_attention import (
    _q_rms_norm_deterministic,
)
from megatron.rl.shared_prefix import RolloutLayout, plan_rollouts
from tests.unit_tests.determinism.kernels import harness

pytestmark = pytest.mark.single_rank


class _SingleRank:
    def size(self):
        return 1

    def rank(self):
        return 0


@pytest.mark.parametrize("ratio", [4, 128])
def test_shared_prefix_repeated_indices(ratio):
    """Both a partial compression group and the last prompt logit have fan-out."""
    group = _SingleRank()
    generator = torch.Generator().manual_seed(125)
    prompt, tail, replies = 129, 131, 8
    width = prompt + tail
    ids = torch.randint(0, 512, (replies, width), generator=generator)
    ids[:, :prompt] = ids[:1, :prompt].clone()
    ids[:, prompt] = torch.arange(replies)
    positions = torch.arange(width).expand_as(ids).reshape(1, -1)
    layout = RolloutLayout(
        tuple(range(0, ids.numel(), width)), (width,) * replies, positions >= prompt
    )
    plan, _, edges = plan_rollouts(ids.view(1, -1).cuda(), positions.cuda(), layout, group)
    context = build_shared_prefix_context(plan, 0, window_size=4, ratio=ratio).to("cuda")
    rows = context.compressor_rows.flatten()
    assert rows.unique().numel() < rows.numel()
    assert (edges.rows == prompt - 1).sum().item() == replies
    x = torch.randn(plan.num_rows, 512, generator=generator).cuda().requires_grad_()
    weights = torch.randn(1, ids.numel() - 1, generator=generator).cuda()
    multiplier = torch.randn(rows.numel(), 512, generator=generator).cuda()

    def evaluate(values):
        selected = context.hidden.gather(values, group).index_select(0, rows)
        q = _q_rms_norm_deterministic(selected.view(-1, 8, 64), 1e-6)
        return q.reshape_as(selected) * multiplier, edges.logprobs(values[None], group) * weights

    with harness.deterministic_algorithms(True):
        _, grads = harness.assert_replays_bit_exact(
            evaluate, (x,), contention=True, what=f"shared DSv4 ratio {ratio}"
        )
    (grad,) = grads.values()
    assert torch.isfinite(grad).all() and grad[prompt - 1].abs().sum() > 0
