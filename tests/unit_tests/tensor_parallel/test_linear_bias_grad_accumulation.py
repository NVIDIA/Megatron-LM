# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Numerical and wrapper-contract tests for FP32 bias gradient accumulation."""

from contextlib import nullcontext

import pytest
import torch
import torch.distributed as dist

from megatron.core import parallel_state
from megatron.core.distributed import DistributedDataParallel, DistributedDataParallelConfig
from megatron.core.fusions.fused_bias_grad import accumulate_bias_grad
from megatron.core.tensor_parallel.layers import LinearWithGradAccumulationAndAsyncCommunication
from megatron.core.transformer import TransformerConfig


def _inputs():
    x = torch.randn(4, 33, 8, device="cuda", dtype=torch.bfloat16)
    dy = torch.ones_like(x)
    dy[:, 0] = 1 / 256
    weight = torch.nn.Parameter(torch.randn(8, 8, device="cuda", dtype=torch.bfloat16))
    bias = torch.nn.Parameter(torch.zeros(8, device="cuda", dtype=torch.bfloat16))
    weight.main_grad = torch.zeros_like(weight, dtype=torch.float32)
    return x, dy, weight, bias


@pytest.mark.parametrize("layout", ["dense", "strided", "empty", "vector"])
@pytest.mark.parametrize("overwrite", [False, True])
def test_fused_bias_reduction_layouts(layout, overwrite):
    dy = torch.ones(4, 33, 8, device="cuda", dtype=torch.bfloat16)
    dy[:, 0] = 1 / 256
    if layout == "strided":
        dy = dy.transpose(0, 1)[::2, :, ::2]
    elif layout == "empty":
        dy = dy[:0]
    elif layout == "vector":
        dy = torch.arange(1, 9, device="cuda", dtype=torch.bfloat16)
    main_grad = torch.full((dy.shape[-1],), 0.25, device="cuda", dtype=torch.float32)
    for _ in range(2):
        accumulate_bias_grad(dy, main_grad, overwrite)
    expected = dy.double() if layout == "vector" else dy.double().sum((0, 1))
    if not overwrite:
        expected = 0.25 + 2 * expected
    torch.testing.assert_close(main_grad.double(), expected, rtol=0, atol=0)


def _linear(x, weight, bias, fusion=True, deferred=None):
    return LinearWithGradAccumulationAndAsyncCommunication.apply(
        x, weight, bias, fusion, False, False, deferred, 0, None, 1, None
    )


class _BiasLinear(torch.nn.Module):
    def __init__(self, bias_use, *, defer_wgrad):
        super().__init__()
        _, _, self.weight, self.bias = _inputs()
        self.bias_use = bias_use
        self.defer_wgrad = defer_wgrad
        if bias_use == "fused":
            self.second_weight = torch.nn.Parameter(self.weight.detach().clone())

    def forward(self, x):
        output = _linear(x, self.weight, self.bias, deferred=[] if self.defer_wgrad else None)
        if self.bias_use == "ordinary":
            return output + 2 * self.bias
        if self.bias_use == "fused":
            second_output = _linear(
                x, self.second_weight, self.bias, deferred=[] if self.defer_wgrad else None
            )
            return output + 2 * second_output
        return output


def _expected_bias_grad(dy, bias_use):
    expected = dy.float().sum((0, 1))
    if bias_use == "ordinary":
        expected += (2 * dy).sum((0, 1)).float()
    elif bias_use == "fused":
        expected *= 3
    return expected


@pytest.mark.parametrize("split", [None, 0, 1])
def test_fp32_bias_accumulation(split):
    x, dy, weight, bias = _inputs()
    bias.main_grad = torch.full_like(bias, 0.25, dtype=torch.float32)
    bias.grad_added_to_main_grad = False
    pairs = [(x, dy)] if split is None else zip(x.chunk(2, split), dy.chunk(2, split))
    for xx, dd in pairs:
        _linear(xx, weight, bias, deferred=[]).backward(dd)
        assert not bias.grad_added_to_main_grad
        assert torch.count_nonzero(bias.grad) == 0
        bias.grad = None
    expected = dy.double().sum((0, 1)) + 0.25
    torch.testing.assert_close(bias.main_grad.double(), expected, rtol=0, atol=0)


@pytest.mark.usefixtures("single_threaded_autograd")
@pytest.mark.parametrize("reason", ["no_buffer", "no_protocol", "bf16_buffer", "fusion_off"])
def test_bias_ordinary_autograd_fallback(reason):
    x, dy, weight, bias = _inputs()
    # The two BF16 reductions round differently from a single reduction.
    dy.zero_()
    dy[:, 0] = 2
    dy[0, 0] += 1 / 32
    dy[0, 1] = 1 / 32
    if reason != "no_buffer":
        bias.main_grad = torch.zeros_like(
            bias, dtype=torch.bfloat16 if reason == "bf16_buffer" else torch.float32
        )
    if reason != "no_protocol":
        bias.grad_added_to_main_grad = False
    fusion = reason != "fusion_off"
    _linear(x, weight, bias, fusion=fusion, deferred=[] if fusion else None).backward(dy)
    expected = dy.sum((0, 1))
    if fusion:
        legacy = dy.sum(dim=0).sum(dim=0)
        assert not torch.equal(legacy, expected)
        expected = legacy
    torch.testing.assert_close(bias.grad, expected, rtol=0, atol=0)
    if hasattr(bias, "main_grad"):
        assert torch.count_nonzero(bias.main_grad) == 0


@pytest.mark.usefixtures("single_threaded_autograd")
@pytest.mark.parametrize("with_bias", [False, True], ids=["biasless", "biased"])
def test_bias_accumulation_with_deferred_weight_gradient(with_bias):
    x, dy, weight, bias = _inputs()
    x.requires_grad_()
    if with_bias:
        bias.main_grad = torch.zeros_like(bias, dtype=torch.float32)
        bias.grad_added_to_main_grad = False
    deferred = []
    _linear(x, weight, bias if with_bias else None, deferred=deferred).backward(dy)
    assert len(deferred) == 1
    torch.testing.assert_close(deferred[0], dy, rtol=0, atol=0)
    torch.testing.assert_close(x.grad, dy @ weight.detach(), rtol=0, atol=0)
    assert torch.count_nonzero(weight.main_grad) == 0
    if with_bias:
        torch.testing.assert_close(bias.main_grad.double(), dy.double().sum((0, 1)), rtol=0, atol=0)


def test_bias_accumulation_with_rank_one_gradient():
    x, _, weight, bias = _inputs()
    bias.main_grad = torch.zeros_like(bias, dtype=torch.float32)
    bias.grad_added_to_main_grad = False
    dy = torch.arange(1, 9, device=x.device, dtype=x.dtype)
    _linear(x[0, 0], weight, bias, deferred=[]).backward(dy)
    torch.testing.assert_close(bias.main_grad, dy.float(), rtol=0, atol=0)


def test_native_linear_higher_order_bias_grad():
    x = torch.zeros(2, 4, device="cuda")
    weight = torch.eye(4, device="cuda")
    weight.main_grad = torch.zeros_like(weight)
    bias = torch.nn.Parameter(torch.full((4,), 2.0, device="cuda"))
    bias.main_grad = torch.full_like(bias, 17.0)
    bias.grad_added_to_main_grad = False
    initial = bias.main_grad.clone()

    reference = _linear(x, weight, bias, fusion=False).pow(3).sum()
    expected_first = torch.autograd.grad(reference, bias, create_graph=True)[0]
    expected_second = torch.autograd.grad(expected_first.sum(), bias)[0]

    output = _linear(x, weight, bias, deferred=[]).pow(3).sum()
    first = torch.autograd.grad(output, bias, create_graph=True)[0]
    assert first.requires_grad
    torch.testing.assert_close(first, expected_first, rtol=0, atol=0)
    torch.testing.assert_close(bias.main_grad, initial, rtol=0, atol=0)

    second = torch.autograd.grad(first.sum(), bias)[0]
    torch.testing.assert_close(second, expected_second, rtol=0, atol=0)
    torch.testing.assert_close(bias.main_grad, initial, rtol=0, atol=0)


def test_frozen_bias_does_not_acquire_fsdp_gradient_buffer():
    x, dy, weight, bias = _inputs()
    bias.requires_grad_(False)
    bias.__fsdp_param__ = True
    bias.grad_added_to_main_grad = False

    def forbidden():
        raise AssertionError("Frozen bias must not allocate a gradient bucket")

    bias.get_main_grad = forbidden
    _linear(x, weight, bias, deferred=[]).backward(dy)
    assert bias.grad is None


def test_fsdp_bias_buffer_is_acquired_in_backward_and_reacquired():
    x, dy, weight, bias = _inputs()
    bias.__fsdp_param__ = True
    bias.overwrite_main_grad = True
    bias.grad_added_to_main_grad = False
    buffers = []

    def get_main_grad():
        # Model a reused temporary bucket whose contents are not initialized.
        buffer = torch.full_like(bias, 31337, dtype=torch.float32)
        buffers.append(buffer)
        return buffer

    bias.get_main_grad = get_main_grad
    for _ in range(2):
        count = len(buffers)
        out = _linear(x, weight, bias, deferred=[])
        assert len(buffers) == count  # No forward-time gradient bucket allocation.
        out.backward(dy)
        assert len(buffers) == count + 1
        assert bias.bias_grad_added_to_main_grad
        assert not bias.grad_added_to_main_grad
        torch.testing.assert_close(buffers[-1].double(), dy.double().sum((0, 1)), rtol=0, atol=0)
        bias.grad = None
        bias.bias_grad_added_to_main_grad = False  # FSDP consumes this in its hook.


@pytest.mark.parametrize("overlap", [False, True])
@pytest.mark.parametrize("zero_out_wgrad", [False, True])
@pytest.mark.parametrize("bias_use", ["once", "ordinary", "fused"])
def test_ddp_bias_accumulation(overlap, zero_out_wgrad, bias_use, initialized_distributed):
    parallel_state.initialize_model_parallel()
    try:
        config = TransformerConfig(
            num_layers=1,
            hidden_size=8,
            num_attention_heads=1,
            bf16=True,
            calculate_per_token_loss=True,
        )
        model = _BiasLinear(bias_use, defer_wgrad=True)
        wrapped = DistributedDataParallel(
            config,
            DistributedDataParallelConfig(
                grad_reduce_in_fp32=True, overlap_grad_reduce=overlap, average_in_collective=False
            ),
            model,
        )
        model.bias.zero_out_wgrad = zero_out_wgrad
        x, dy, _, _ = _inputs()
        dy *= dist.get_rank() + 1
        expected = _expected_bias_grad(dy, bias_use) * 2
        dist.all_reduce(expected)
        # Two optimization cycles check buffer/flag reset; two microbatches
        # exercise no_sync and final hook registration with real collectives.
        for _ in range(2):
            wrapped.zero_grad_buffer()
            for microbatch in range(2):
                with wrapped.no_sync() if microbatch == 0 else nullcontext():
                    wrapped(x).backward(dy)
            wrapped.finish_grad_sync()
            torch.testing.assert_close(model.bias.main_grad, expected, rtol=0, atol=0)
    finally:
        parallel_state.destroy_model_parallel()


@pytest.mark.parametrize("strategy", ["no_shard", "optim_grads_params"])
@pytest.mark.parametrize("bias_use", ["once", "ordinary", "fused"])
def test_megatron_fsdp_bias_accumulation(strategy, bias_use, initialized_distributed):
    from megatron.core.distributed.fsdp.mcore_adapter_v1 import FullyShardedDataParallelV1
    from megatron.core.utils import is_te_min_version

    if not is_te_min_version("2.10"):
        pytest.skip("Megatron FSDP v1 fused accumulation requires Transformer Engine >= 2.10")
    parallel_state.initialize_model_parallel()
    try:
        config = TransformerConfig(
            num_layers=1,
            hidden_size=8,
            num_attention_heads=1,
            bf16=True,
            calculate_per_token_loss=True,
            gradient_accumulation_fusion=True,
        )
        model = _BiasLinear(bias_use, defer_wgrad=False)
        wrapped = FullyShardedDataParallelV1(
            config,
            DistributedDataParallelConfig(
                data_parallel_sharding_strategy=strategy,
                overlap_grad_reduce=True,
                overlap_param_gather=True,
                average_in_collective=False,
                megatron_fsdp_main_grads_dtype=torch.float32,
                megatron_fsdp_grad_comm_dtype=torch.float32,
            ),
            model,
            fsdp_unit_modules=[_BiasLinear],
        )
        x, dy, _, _ = _inputs()
        dy *= dist.get_rank() + 1
        expected = _expected_bias_grad(dy, bias_use)
        dist.all_reduce(expected)
        for _ in range(2):
            wrapped.zero_grad_buffer()
            for microbatch in range(2):
                with wrapped.no_sync() if microbatch == 0 else nullcontext():
                    wrapped(x).backward(dy)
            wrapped.finish_grad_sync()
            grad = model.bias.grad
            if hasattr(grad, "to_local"):
                grad = grad.to_local()
            # FSDP optimizer shards follow flattened bucket boundaries, not
            # necessarily DTensor's evenly chunked per-parameter layout. Check
            # each owned entry directly; this fixture has identical channels.
            # A rank that owns no entries of this parameter has grad=None.
            # Aggregate checks before asserting so all ranks take the same
            # path into the next iteration (or fail together).
            count = 0 if grad is None else grad.numel()
            mismatches = 0 if grad is None else int((grad != 2 * expected[0]).sum())
            coverage = torch.tensor([count, mismatches], device=x.device, dtype=torch.int64)
            dist.all_reduce(coverage)
            expected_count = expected.numel()
            if strategy == "no_shard":
                expected_count *= dist.get_world_size()
            assert coverage.tolist() == [expected_count, 0], (
                coverage.tolist(),
                dist.get_rank(),
                grad,
                2 * expected,
            )
    finally:
        parallel_state.destroy_model_parallel()
