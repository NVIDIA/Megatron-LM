# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Eager parity and bit-exact replay for routed expert RMSNorm."""

import pytest
import torch
from torch.nn import functional as F

from tests.unit_tests.determinism.kernels.harness import assert_replays_bit_exact, seeded

pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU"),
    pytest.mark.single_rank,
]


@pytest.mark.parametrize("width", [1024, 8192])
def test_expert_rmsnorm_replay(width):
    pytest.importorskip("triton")
    from megatron.bridge.models.ergo.modeling.ops.expert_rmsnorm import fused_expert_rmsnorm

    seeded()
    alignment, eps = 256, 1e-12
    # The busiest expert spans multiple passes of the gain-gradient reduction.
    sizes = [256, 0, 1280, 256]
    counts = torch.tensor(sizes, device="cuda", dtype=torch.int32)
    x = torch.randn(sum(sizes), width, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    gains = torch.randn(len(sizes), width, device="cuda", requires_grad=True)
    probs = torch.rand(sum(sizes), device="cuda")
    probs[::11] = 0  # Zero-weight padding rows from aligned dispatch.
    probs.requires_grad_()
    dy = torch.randn_like(x)
    outputs, grads = assert_replays_bit_exact(
        fused_expert_rmsnorm,
        (x, gains, probs, counts, eps, alignment),
        grad_outputs={"out": dy},
        contention=True,
        what="expert RMSNorm",
    )

    # Normalize each expert separately and round before weighting its routes.
    normalized = torch.cat(
        [
            F.rms_norm(part.float(), (width,), gain, eps).bfloat16()
            for part, gain in zip(x.split(sizes), gains.unbind(), strict=True)
        ]
    )
    expected = (normalized.float() * probs[:, None]).bfloat16()
    dx, dg, dp = torch.autograd.grad(expected, (x, gains, probs), dy)
    assert grads["in[1]"][1].count_nonzero().item() == 0
    for name, actual, ref in (
        ("output", outputs["out"], expected.detach()),
        ("activations", grads["in[0]"], dx),
        ("gains", grads["in[1]"], dg),
        ("probabilities", grads["in[2]"], dp),
    ):
        assert actual.shape == ref.shape and actual.dtype == ref.dtype
        # Different FP32 reduction orders can cross a BF16 rounding boundary.
        relative_l2 = (actual.float() - ref.float()).norm() / ref.float().norm()
        assert relative_l2.item() < 1e-3, f"{name} relative L2 error: {relative_l2.item()}"
