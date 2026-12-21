# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Replay the gradients of shared K/V rows and the final prompt logit."""

from types import SimpleNamespace

import pytest
import torch

from megatron.core.ops.attention.qwen3_prefix import SharedPrefixParams
from megatron.rl.qwen3_prefix import attention_params, plan_rollouts
from megatron.rl.sequence_packing_utils import RolloutLayout
from tests.unit_tests.determinism.kernels import harness


@pytest.mark.single_rank
def test_qwen3_shared_prompt():
    group = SimpleNamespace(size=lambda: 1, rank=lambda: 0)
    positions = torch.arange(144).repeat(8)[None]
    tokens = positions.clone()
    tokens[0, 128::144] = torch.arange(8)
    layout = RolloutLayout(tuple(range(0, 1152, 144)), (144,) * 8, positions >= 128)
    plan, _, edges = plan_rollouts(tokens.cuda(), positions.cuda(), layout, group)
    params: SharedPrefixParams = attention_params(plan, group, "cuda")
    assert plan.num_rows == 256
    inputs = tuple(
        torch.randn(256, heads, 128, device="cuda", requires_grad=True) for heads in (32, 8, 8)
    )

    def evaluate(q, k, v):
        out = params.attend(q, k, v)
        return edges.logprobs(out.reshape(1, 256, -1), group)

    with harness.deterministic_algorithms(True):
        _, grads = harness.assert_replays_bit_exact(evaluate, inputs, contention=True)
    assert all(g.isfinite().all() and g[:128].abs().sum() > 0 for g in grads.values())
