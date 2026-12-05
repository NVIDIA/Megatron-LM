# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Adapted from NVIDIA-NeMo/nv-mistralai-megatron, revision e32d639c20, tests/unit_tests/fusions/test_owned_gradient_cast.py.
# Source: https://github.com/NVIDIA-NeMo/nv-mistralai-megatron/commit/e32d639c20
# License: BSD-3-Clause (repository LICENSE).

"""Gate ownership, cast values, full linear gradients, and bounded peak memory."""

import pytest
import torch

from megatron.core import parallel_state
from megatron.core.ops.loss.owned_gradient_cast import (
    cast_private_gradient,
    private_cast_statistics,
    register_private_gradient,
)
from megatron.core.ops.loss.tiled_cross_entropy import triton_cross_entropy
from megatron.core.tensor_parallel.layers import LinearWithGradAccumulationAndAsyncCommunication
from tests.unit_tests.test_utilities import Utils

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')


@pytest.fixture(autouse=True)
def tp1():
    Utils.initialize_model_parallel(tensor_model_parallel_size=1)
    yield
    assert private_cast_statistics()['pending_storages'] == 0
    Utils.destroy_model_parallel()


class _PrivateCast(torch.autograd.Function):
    @staticmethod
    def forward(ctx, sink, private, workspace, measurement):
        ctx.private, ctx.workspace, ctx.measurement = private, workspace, measurement
        return sink.new_zeros(())

    @staticmethod
    def backward(ctx, unused):
        register_private_gradient(ctx.private)
        torch.cuda.synchronize()
        baseline = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        result = cast_private_gradient(ctx.private, torch.bfloat16, workspace_bytes=ctx.workspace)
        torch.cuda.synchronize()
        ctx.measurement['extra_peak'] = torch.cuda.max_memory_allocated() - baseline
        return result, None, None, None


@pytest.mark.parametrize('elements,workspace', [(1, 2), (1793, 126), (2**26 + 17, 64 * 2**20)])
def test_private_cast_bitwise_and_workspace_bound(elements, workspace):
    torch.manual_seed(291)
    private = torch.randn(elements, device='cuda', dtype=torch.float32)
    if elements > 8:
        private[:8] = torch.tensor(
            [
                0.0,
                -0.0,
                float('inf'),
                -float('inf'),
                float('nan'),
                1.00390625,
                -1.00390625,
                1.0e-40,
            ],
            device='cuda',
        )
    expected = private.to(torch.bfloat16)
    sink = torch.zeros(elements, device='cuda', dtype=torch.bfloat16, requires_grad=True)
    measurement = {}
    (actual,) = torch.autograd.grad(_PrivateCast.apply(sink, private, workspace, measurement), sink)
    assert actual.data_ptr() == private.data_ptr()
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
    assert measurement['extra_peak'] <= workspace + 2**20


def test_unregistered_gradient_keeps_original_storage_and_values():
    source = torch.randn(19, 31, device='cuda')
    before = source.clone()
    result = cast_private_gradient(source, torch.bfloat16)
    assert result.data_ptr() != source.data_ptr()
    assert torch.equal(source, before)
    assert torch.equal(result, before.to(torch.bfloat16))


@pytest.mark.parametrize('inplace', [False, True])
def test_linear_ce_input_and_weight_gradients_bitwise(monkeypatch, inplace):
    torch.manual_seed(191)
    source = torch.randn(17, 3, 128, device='cuda', dtype=torch.bfloat16)
    weight = torch.randn(4097, 128, device='cuda', dtype=torch.bfloat16)
    labels = torch.randint(4097, (17, 3), device='cuda')
    scale = torch.randn(17, 3, device='cuda')
    scale[::3] = 0
    group = parallel_state.get_tensor_model_parallel_group()

    def evaluate(enabled):
        monkeypatch.setenv('MEGATRON_OWNED_LOGIT_GRAD_CAST', str(int(enabled)))
        x, w = source.clone().requires_grad_(), weight.clone().requires_grad_()
        logits = LinearWithGradAccumulationAndAsyncCommunication.apply(
            x, w, None, False, False, False, None, 0, group, 1, torch.float32
        )
        loss = triton_cross_entropy(logits, labels, group, inplace_backward=inplace)
        gradients = torch.autograd.grad((loss * scale).sum(), (x, w))
        return loss.detach(), gradients

    expected_loss, expected = evaluate(False)
    count = private_cast_statistics()['casts']
    loss, gradients = evaluate(True)
    assert torch.equal(loss, expected_loss)
    for actual, reference in zip(gradients, expected):
        assert torch.equal(actual, reference)
    assert private_cast_statistics()['casts'] - count == int(inplace), private_cast_statistics()


def test_unconsumed_private_ce_registration_expires(monkeypatch):
    monkeypatch.setenv('MEGATRON_OWNED_LOGIT_GRAD_CAST', '1')
    for _ in range(3):
        logits = torch.randn(7, 127, device='cuda', requires_grad=True)
        loss = triton_cross_entropy(
            logits,
            torch.zeros(7, dtype=torch.int64, device='cuda'),
            parallel_state.get_tensor_model_parallel_group(),
            inplace_backward=True,
        )
        torch.autograd.grad(loss.sum(), logits)
        assert private_cast_statistics()['pending_storages'] == 0
