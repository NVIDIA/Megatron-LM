# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Replay sparse vision injection, including a sequence shard with no vision tokens."""

import pytest
import torch

from megatron.bridge.models.qwen.qwen3_omni.modeling.deepstack import add_deepstack_rows
from tests.unit_tests.determinism.kernels.harness import assert_replays_bit_exact, seeded

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


@pytest.mark.parametrize("deterministic", [False, True])
@pytest.mark.parametrize("text_only", [False, True])
def test_deepstack_replay(deterministic, text_only):
    """Compare replays and check the row order and gradients against a dense mask."""
    seeded()
    hidden = torch.randn(512, 2, 2048, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    mask = torch.zeros(2, 512, device="cuda", dtype=torch.bool)
    if not text_only:
        mask[0, 12:316] = True
        mask[1, 37:53] = True
    indices = mask.flatten().nonzero().flatten()
    features = torch.randn(len(indices), 2048, device="cuda", requires_grad=True)
    upstream = torch.randn_like(hidden)
    enabled = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(deterministic)
        outputs, grads = assert_replays_bit_exact(
            add_deepstack_rows,
            dict(hidden_states=hidden, indices=indices, features=features),
            grad_outputs={"out": upstream},
            contention=True,
            what="Qwen3-Omni DeepStack",
        )
    finally:
        torch.use_deterministic_algorithms(enabled, warn_only=warn_only)

    expected = hidden.detach().transpose(0, 1).clone()
    expected[mask] += features.detach().to(hidden.dtype)
    assert torch.equal(outputs["out"], expected.transpose(0, 1))
    assert torch.equal(grads["in.hidden_states"], upstream)
    assert torch.equal(grads["in.features"], upstream.transpose(0, 1)[mask].float())
