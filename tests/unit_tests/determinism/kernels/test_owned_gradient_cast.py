# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Bit-exact replay of private-gradient packing under side-stream contention."""

import pytest
import torch

from megatron.core.ops.loss.owned_gradient_cast import (
    cast_private_gradient,
    private_cast_statistics,
    register_private_gradient,
)
from tests.unit_tests.determinism.kernels.harness import assert_replays_bit_exact, seeded


class _PrivateGradient(torch.autograd.Function):
    @staticmethod
    def forward(ctx, sink, private):
        ctx.private = private
        return sink.new_zeros(())

    @staticmethod
    def backward(ctx, grad_output):
        private = ctx.private * grad_output.float()
        register_private_gradient(private)
        return cast_private_gradient(private, torch.bfloat16), None


@pytest.mark.parametrize("elements", [1, 1793, 65537])
def test_private_gradient_cast_replay(elements):
    seeded(5831)
    sink = torch.zeros(elements, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    private = torch.randn(elements, device="cuda", dtype=torch.float32)
    before = private_cast_statistics()["casts"]
    assert_replays_bit_exact(
        _PrivateGradient.apply,
        (sink, private),
        replays=3,
        contention=True,
        what="private FP32-to-BF16 gradient packing",
    )
    assert private_cast_statistics()["casts"] >= before + 3
    assert private_cast_statistics()["pending_storages"] == 0


def test_private_projection_gradient_replay(monkeypatch):
    from megatron.core import parallel_state
    from megatron.core.ops.loss.tiled_cross_entropy import triton_cross_entropy
    from megatron.core.tensor_parallel.layers import LinearWithGradAccumulationAndAsyncCommunication
    from tests.unit_tests.test_utilities import Utils

    monkeypatch.setenv("MEGATRON_OWNED_LOGIT_GRAD_CAST", "1")
    Utils.initialize_model_parallel(tensor_model_parallel_size=1)
    try:
        seeded(5832)
        group = parallel_state.get_tensor_model_parallel_group()
        source = torch.randn(17, 3, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        weight = torch.randn(4097, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        labels = torch.randint(4097, (17, 3), device="cuda")
        before = private_cast_statistics()["casts"]

        def run(source, weight):
            logits = LinearWithGradAccumulationAndAsyncCommunication.apply(
                source, weight, None, False, False, False, None, 0, group, 1, torch.float32
            )
            return triton_cross_entropy(logits, labels, group, inplace_backward=True)

        assert_replays_bit_exact(
            run,
            (source, weight),
            replays=3,
            contention=True,
            what="private loss gradient and output projection backward",
        )
        assert private_cast_statistics()["casts"] >= before + 3
        assert private_cast_statistics()["pending_storages"] == 0
    finally:
        Utils.destroy_model_parallel()
