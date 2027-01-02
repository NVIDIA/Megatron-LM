# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Replay both fused BF16 gates and compare outputs and gradients with eager execution."""

import pytest
import torch

from megatron.bridge.models.qwen.qwen4_exp.modeling.gated_residual import (
    GatedResidualHyperConnection,
    mix_residual_streams,
)
from tests.unit_tests.determinism.kernels.harness import (
    CONTENTION_TOKENS,
    assert_replays_bit_exact,
    seeded,
)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("write", [False, True], ids=["mix", "inject"])
def test_gated_residual_replay(write):
    from megatron.bridge.models.qwen.qwen4_exp.modeling.fused_gated_residual import (
        InjectStreams,
        MixStreams,
    )

    seeded()

    def tensor(width):
        return torch.randn(
            CONTENTION_TOKENS, 1, width, device="cuda", dtype=torch.bfloat16, requires_grad=True
        )

    if write:
        inputs = (tensor(8192), tensor(4), tensor(2048))
        kernel = InjectStreams.apply
        ref = GatedResidualHyperConnection._inject(*inputs, None, 4)
    else:
        inputs = (tensor(8192), tensor(8192))
        kernel = MixStreams.apply
        ref = mix_residual_streams(*inputs, 4)
    output = kernel(*inputs)
    grad = torch.randn_like(output)
    expected = (ref, *torch.autograd.grad(ref, inputs, grad))
    actual = (output, *torch.autograd.grad(output, inputs, grad))
    # Sigmoid and reductions can round differently at BF16 boundaries.
    for x, y in zip(actual, expected):
        assert (x.float() - y.float()).norm() <= 0.005 * y.float().norm()
    assert_replays_bit_exact(kernel, inputs, contention=True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_fused_residual_projections():
    """Compare both gates, all projected weight gradients and the input gradient."""
    from types import SimpleNamespace

    seeded()
    config = SimpleNamespace(
        mhc_num_residual_streams=4,
        hidden_size=2048,
        mhc_gated_residual_rank=256,
        layernorm_epsilon=1e-6,
        params_dtype=torch.bfloat16,
        perform_initialization=True,
        init_method_std=0.02,
        sequence_parallel=False,
    )
    layer = GatedResidualHyperConnection(config).cuda()
    hidden = torch.randn(64, 1, 8192, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    inputs = (hidden, *layer.parameters())
    reference = layer._mix(hidden)
    config.fused_gated_residual = True
    actual = layer._mix(hidden)
    grads = tuple(torch.randn_like(t) for t in reference)
    expected_grads = torch.autograd.grad(reference, inputs, grads)
    actual_grads = torch.autograd.grad(actual, inputs, grads)
    for a, b in zip((*actual, *actual_grads), (*reference, *expected_grads)):
        assert (a.float() - b.float()).norm() <= 0.01 * b.float().norm()
