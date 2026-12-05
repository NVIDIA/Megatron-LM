# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Transformer Engine fused weight-gradient tests for MFSDP v2.

TE modules built with ``fuse_wgrad_accumulation=True`` write their weight gradients into
``weight.main_grad``, which MFSDP points at its reduce-scatter input, or at main_grad itself when
no DP-inner reduction is needed. Buffer release is tested in ``test_memory.py``, the buffer dtype
in ``test_gradient_accumulation.py`` and MXFP8 in ``test_quantization.py``.
"""

import pytest
import torch
import transformer_engine.pytorch as te
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import Partial, Replicate, Shard
from torch.utils.checkpoint import checkpoint

from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental import (
    FsdpContext,
    GradientFinalizationMode,
    Placements,
    PrefetchOrder,
    RuntimePolicy,
    SchedulePolicy,
    fully_shard,
    fully_shard_context,
    fully_shard_optimizer,
)
from tests.unit_tests.distributed.mfsdp_v2.training_utils import train_model


_SHARDED = Placements(dp_axes=[0], parameter=[Shard(0)], gradient=[Shard(0)], optimizer=[Shard(0)])
_REPLICATED = Placements(
    dp_axes=[0], parameter=[Replicate()], gradient=[Replicate()], optimizer=[Replicate()]
)
_HSDP = Placements(
    dp_axes=[0, 1],
    parameter=[Replicate(), Shard(0)],
    gradient=[Partial("avg"), Shard(0)],
    optimizer=[Replicate(), Shard(0)],
)


def test_mixed_group_enables_wgrad_fusion(distributed_setup):
    device = distributed_setup.device
    mesh = init_device_mesh(device.type, (distributed_setup.world_size,))
    model = nn.Sequential(
        te.LayerNormLinear(16, 32, device=device, fuse_wgrad_accumulation=True),
        te.Linear(32, 16, device=device, fuse_wgrad_accumulation=False),
    )
    with fully_shard_context(FsdpContext(device=device)):
        fully_shard(model, mesh=mesh, placements=_SHARDED)

    (group,) = model.parameter_groups
    assert group.fuse_wgrad_accumulation


def test_frozen_fused_linear_computes_input_grad(distributed_setup):
    device = distributed_setup.device
    mesh = init_device_mesh(device.type, (distributed_setup.world_size,))
    frozen = te.Linear(16, 16, device=device, fuse_wgrad_accumulation=True)
    frozen.requires_grad_(False)
    with fully_shard_context(FsdpContext(device=device)):
        fully_shard(frozen, mesh=mesh, placements=_SHARDED)

    (group,) = frozen.parameter_groups
    assert group.fuse_wgrad_accumulation

    x = torch.randn(4, 16, device=device, requires_grad=True)
    frozen(x).sum().backward()
    assert x.grad is not None


def _make_microbatches(distributed_setup, num_microbatches):
    device = distributed_setup.device
    torch.manual_seed(5678 + distributed_setup.rank)
    # Inputs require grad: a reentrant checkpoint produces no parameter gradients otherwise.
    return [
        (torch.randn(2, 16, device=device, requires_grad=True), torch.randn(2, 16, device=device))
        for _ in range(num_microbatches)
    ]


@pytest.mark.parametrize("num_microbatches", [1, 3])
@pytest.mark.parametrize("set_to_none", [True, False])
def test_fused_wgrad_losses_match_unfused(distributed_setup, num_microbatches, set_to_none):
    device = distributed_setup.device
    world_size = distributed_setup.world_size
    mesh = init_device_mesh(device.type, (world_size,))
    microbatches = _make_microbatches(distributed_setup, num_microbatches)

    def run_training(*, fuse):
        torch.manual_seed(1234)
        model = nn.Sequential(
            te.LayerNormLinear(16, 32, device=device, fuse_wgrad_accumulation=fuse),
            te.Linear(32, 16, device=device, fuse_wgrad_accumulation=fuse),
        )
        with fully_shard_context(FsdpContext(device=device)) as context:
            for layer in model:
                fully_shard(layer, mesh=mesh, placements=_SHARDED, grad_scale=0.5)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
        fully_shard_optimizer(optimizer)
        return train_model(
            model,
            optimizer,
            microbatches,
            fsdp_context=context,
            num_steps=4,
            set_to_none=set_to_none,
        )

    unfused_losses = run_training(fuse=False)
    fused_losses = run_training(fuse=True)
    torch.testing.assert_close(fused_losses, unfused_losses, rtol=1e-5, atol=1e-5)


def test_mixed_fusion_in_one_unit_matches_unfused(distributed_setup):
    device = distributed_setup.device
    world_size = distributed_setup.world_size
    mesh = init_device_mesh(device.type, (world_size,))
    microbatches = _make_microbatches(distributed_setup, 3)

    def run_training(*, fuse):
        torch.manual_seed(1234)
        model = nn.Sequential(
            te.LayerNormLinear(16, 32, device=device, fuse_wgrad_accumulation=fuse),
            te.Linear(32, 16, device=device, fuse_wgrad_accumulation=False),
        )
        with fully_shard_context(FsdpContext(device=device)) as context:
            fully_shard(model, mesh=mesh, placements=_SHARDED, grad_scale=0.5)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
        fully_shard_optimizer(optimizer)
        return train_model(model, optimizer, microbatches, fsdp_context=context, num_steps=4)

    unfused_losses = run_training(fuse=False)
    fused_losses = run_training(fuse=True)
    torch.testing.assert_close(fused_losses, unfused_losses, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("use_reentrant", [False, True])
def test_checkpointed_fused_wgrad(distributed_setup, use_reentrant):
    device = distributed_setup.device
    mesh = init_device_mesh(device.type, (distributed_setup.world_size,))
    layer = te.LayerNormLinear(16, 32, eps=0, bias=False, device=device, fuse_wgrad_accumulation=True)
    with fully_shard_context(FsdpContext(device=device)):
        fully_shard(layer, mesh=mesh, placements=_SHARDED, grad_scale=0.5)

    # Mean zero and unit variance make LayerNorm preserve this input exactly with eps=0.
    x = torch.tensor([[-1.0, 1.0] * 8], device=device, requires_grad=True)
    checkpoint(layer, x, use_reentrant=use_reentrant).sum().backward()

    # Summing the outputs gives every weight row the normalized input, scaled by MFSDP.
    grad = layer.weight.grad.to_local().reshape(-1, 16)
    expected = (0.5 * x.detach()).expand_as(grad)
    torch.testing.assert_close(grad, expected, rtol=0, atol=0)


def test_hsdp_fused_wgrad_matches_unfused(distributed_setup):
    device = distributed_setup.device
    world_size = distributed_setup.world_size
    if world_size < 4 or world_size % 2 != 0:
        pytest.skip("HSDP requires an even number of at least 4 ranks for a 2-D DP mesh.")
    mesh = init_device_mesh(device.type, (2, world_size // 2))
    microbatches = _make_microbatches(distributed_setup, 3)

    def run_training(*, fuse):
        torch.manual_seed(1234)
        model = nn.Sequential(
            te.LayerNormLinear(16, 32, device=device, fuse_wgrad_accumulation=fuse),
            te.Linear(32, 16, device=device, fuse_wgrad_accumulation=fuse),
        )
        with fully_shard_context(FsdpContext(device=device)) as context:
            for layer in model:
                fully_shard(layer, mesh=mesh, placements=_HSDP, grad_scale=0.5)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
        fully_shard_optimizer(optimizer)
        return train_model(model, optimizer, microbatches, fsdp_context=context, num_steps=4)

    unfused_losses = run_training(fuse=False)
    fused_losses = run_training(fuse=True)
    torch.testing.assert_close(fused_losses, unfused_losses, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("num_microbatches", [1, 3])
def test_fused_wgrad_without_inner_reduction_matches_unfused(distributed_setup, num_microbatches):
    device = distributed_setup.device
    world_size = distributed_setup.world_size
    mesh = init_device_mesh(device.type, (world_size, 1))
    microbatches = _make_microbatches(distributed_setup, num_microbatches)

    def run_training(*, fuse):
        torch.manual_seed(1234)
        model = nn.Sequential(
            te.LayerNormLinear(16, 32, device=device, fuse_wgrad_accumulation=fuse),
            te.Linear(32, 16, device=device, fuse_wgrad_accumulation=fuse),
        )
        with fully_shard_context(FsdpContext(device=device)) as context:
            for layer in model:
                fully_shard(layer, mesh=mesh, placements=_HSDP, grad_scale=0.5)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
        fully_shard_optimizer(optimizer)
        return train_model(model, optimizer, microbatches, fsdp_context=context, num_steps=4)

    unfused_losses = run_training(fuse=False)
    fused_losses = run_training(fuse=True)
    torch.testing.assert_close(fused_losses, unfused_losses, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("placements", [_SHARDED, _REPLICATED], ids=["sharded", "replicated"])
def test_fused_wgrad_with_delayed_weight_gradient(distributed_setup, placements):
    """TE writes a delayed fused wgrad in backward_dw() into the buffer prepared before backward."""
    device = distributed_setup.device
    mesh = init_device_mesh(device.type, (distributed_setup.world_size,))
    x = torch.full(
        (1, 16), distributed_setup.rank + 1, device=device, dtype=torch.bfloat16, requires_grad=True
    )
    layer = te.Linear(
        16,
        16,
        bias=False,
        params_dtype=torch.bfloat16,
        device=device,
        delay_wgrad_compute=True,
        fuse_wgrad_accumulation=True,
    )
    with fully_shard_context(FsdpContext(device=device)) as context:
        fully_shard(layer, mesh=mesh, placements=placements, grad_scale=0.5)
    # backward_dw() runs after autograd's end-of-backward callback, so the caller finishes
    # gradient sync. A reduction that ran before backward_dw() would change the gradient.
    with context.finalize_gradients(mode=GradientFinalizationMode.REDUCE_OUTER):
        layer(x).sum().backward()
        layer.backward_dw()
    context.finish_grad_sync()

    # Summing the outputs gives each weight a gradient of rank + 1.
    # Averaging over ranks and applying grad_scale=0.5 gives (world_size + 1) / 4.
    grad = layer.weight.grad.full_tensor()
    expected = (distributed_setup.world_size + 1) / 4
    torch.testing.assert_close(grad, torch.full_like(grad, expected))


def test_fused_wgrad_accumulates_across_shared_layer_uses(distributed_setup):
    device = distributed_setup.device
    mesh = init_device_mesh(device.type, (distributed_setup.world_size,))
    layer = te.Linear(16, 16, bias=False, device=device, fuse_wgrad_accumulation=True)
    nn.init.eye_(layer.weight)
    runtime_policy = RuntimePolicy(prefetch_order=PrefetchOrder.RECORDED)
    with fully_shard_context(FsdpContext(device=device, runtime_policy=runtime_policy)):
        fully_shard(layer, mesh=mesh, placements=_REPLICATED)

    x = torch.ones(1, 16, device=device)
    layer(layer(x)).sum().backward()
    # The identity weight passes ones forward and backward. Each use contributes one per weight.
    grad = layer.weight.grad.to_local()
    torch.testing.assert_close(grad, torch.full_like(grad, 2), rtol=0, atol=0)


def test_fused_wgrad_accumulates_across_backward_calls(distributed_setup):
    device = distributed_setup.device
    mesh = init_device_mesh(device.type, (distributed_setup.world_size,))
    layer = te.Linear(16, 16, bias=False, device=device, fuse_wgrad_accumulation=True)
    with fully_shard_context(FsdpContext(device=device)):
        fully_shard(layer, mesh=mesh, placements=_REPLICATED, grad_scale=0.5)

    # With summed outputs, each weight receives the input value times grad_scale.
    layer(torch.full((1, 16), 2.0, device=device)).sum().backward()
    grad = layer.weight.grad.to_local()
    torch.testing.assert_close(grad, torch.ones_like(grad), rtol=0, atol=0)

    layer(torch.full((1, 16), 4.0, device=device)).sum().backward()
    grad = layer.weight.grad.to_local()
    torch.testing.assert_close(grad, torch.full_like(grad, 3), rtol=0, atol=0)


@pytest.mark.parametrize("backward_prefetch_size", [0, 1 << 30], ids=["disabled", "unbounded"])
def test_fused_wgrad_buffer_is_allocated_one_module_ahead(
    distributed_setup, backward_prefetch_size
):
    """Each backward allocates only the next module's buffer, whatever the prefetch budget.

    A buffer is dropped once its reduce-scatter is launched, so at most two are alive.
    """
    if distributed_setup.world_size < 2:
        pytest.skip("On one rank no DP-inner reduction is needed, so there is no fused buffer.")
    device = distributed_setup.device
    mesh = init_device_mesh(device.type, (distributed_setup.world_size,))
    model = nn.Sequential(
        *(te.Linear(16, 16, device=device, fuse_wgrad_accumulation=True) for _ in range(3))
    )
    policy = SchedulePolicy(backward_prefetch_size=backward_prefetch_size)
    with fully_shard_context(FsdpContext(device=device)):
        for unit in (*model, model):
            fully_shard(unit, mesh=mesh, placements=_SHARDED, schedule_policy=policy)

    groups = []
    for layer in model:
        (group,) = layer.parameter_groups
        groups.append(group)

    def check_buffers(*live_layers):
        def pre_hook(_module, _grad_output):
            for index, group in enumerate(groups):
                assert (group.partial_grad is not None) == (index in live_layers)

        return pre_hook

    # Backward runs 2 -> 1 -> 0. Each layer prepares the next layer's buffer.
    model[2].register_full_backward_pre_hook(check_buffers(2, 1))
    model[1].register_full_backward_pre_hook(check_buffers(1, 0))
    model[0].register_full_backward_pre_hook(check_buffers(0))
    model(torch.randn(4, 16, device=device)).sum().backward()

    assert all(group.partial_grad is None for group in groups)


@pytest.mark.parametrize(
    "overlap_allgather_reduction,delay_wgrad_compute",
    [(True, False), (False, False), (True, True)],
    ids=["separate_streams", "unified_stream", "delayed_wgrad"],
)
def test_fused_wgrad_waits_for_its_buffer_to_be_zeroed(
    distributed_setup, overlap_allgather_reduction, delay_wgrad_compute
):
    """Delay buffer zeroing so a missing wait can erase the fused weight gradient."""
    if distributed_setup.world_size < 2:
        pytest.skip("Requires an inner reduction.")
    device = distributed_setup.device
    mesh = init_device_mesh(device.type, (distributed_setup.world_size,))
    layer = te.Linear(
        16,
        16,
        bias=False,
        device=device,
        fuse_wgrad_accumulation=True,
        delay_wgrad_compute=delay_wgrad_compute,
    )
    model = nn.Sequential(layer)
    policy = RuntimePolicy(overlap_allgather_reduction=overlap_allgather_reduction)
    with fully_shard_context(FsdpContext(device=device, runtime_policy=policy)) as context:
        for unit in (layer, model):
            fully_shard(unit, mesh=mesh, placements=_SHARDED)

    def delay_zeroing(_module, _grad_output):
        with torch.cuda.stream(context.inner_reduction_stream):
            torch.cuda._sleep(1 << 28)

    x = torch.ones(1, 16, device=device, requires_grad=True)
    for warmup in (True, False):
        model.zero_grad()
        if not warmup:
            # Delay the root's preallocation after the first backward has loaded the kernels.
            model.register_full_backward_pre_hook(delay_zeroing, prepend=True)
        with context.finalize_gradients(mode=GradientFinalizationMode.REDUCE_OUTER):
            model(x).sum().backward()
            if delay_wgrad_compute:
                layer.backward_dw()
        context.finish_grad_sync()

    # A single all-ones input and a summed output give dL/dW = 1 on every rank.
    grad = layer.weight.grad.full_tensor()
    torch.testing.assert_close(grad, torch.ones_like(grad))
