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
from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental.parameter_group import (
    FsdpParameterGroup,
)


def _placements(placement=Shard(0)) -> Placements:
    return Placements(
        dp_axes=[0], parameter=[placement], gradient=[placement], optimizer=[placement]
    )


def _hsdp_placements() -> Placements:
    return Placements(
        dp_axes=[0, 1],
        parameter=[Replicate(), Shard(0)],
        gradient=[Partial("avg"), Shard(0)],
        optimizer=[Replicate(), Shard(0)],
    )


@pytest.mark.parametrize("fuse_first", [True, False], ids=["mixed", "all_unfused"])
def test_fuse_wgrad_accumulation_follows_te_modules(distributed_setup, fuse_first):
    device = distributed_setup.device
    mesh = init_device_mesh(device.type, (distributed_setup.world_size,))
    model = nn.Sequential(
        te.LayerNormLinear(16, 32, device=device, fuse_wgrad_accumulation=fuse_first),
        te.Linear(32, 16, device=device, fuse_wgrad_accumulation=False),
    )
    with fully_shard_context(FsdpContext(device=device)):
        fully_shard(model, mesh=mesh, placements=_placements())

    (group,) = model.parameter_groups
    assert group.fuse_wgrad_accumulation == fuse_first


def test_frozen_fused_linear_computes_input_grad(distributed_setup):
    device = distributed_setup.device
    mesh = init_device_mesh(device.type, (distributed_setup.world_size,))
    frozen = te.Linear(16, 16, device=device, fuse_wgrad_accumulation=True)
    frozen.requires_grad_(False)
    with fully_shard_context(FsdpContext(device=device)):
        fully_shard(frozen, mesh=mesh, placements=_placements())

    (group,) = frozen.parameter_groups
    assert group.fuse_wgrad_accumulation

    x = torch.randn(4, 16, device=device, requires_grad=True)
    frozen(x).sum().backward()
    assert x.grad is not None


@pytest.mark.parametrize("num_microbatches", [1, 3])
def test_fused_wgrad_losses_match_unfused(distributed_setup, num_microbatches):
    device = distributed_setup.device
    world_size = distributed_setup.world_size
    mesh = init_device_mesh(device.type, (world_size,))

    def run_training(*, fuse):
        torch.manual_seed(1234)
        model = nn.Sequential(
            te.LayerNormLinear(16, 32, device=device, fuse_wgrad_accumulation=fuse),
            te.Linear(32, 16, device=device, fuse_wgrad_accumulation=fuse),
        )
        with fully_shard_context(FsdpContext(device=device)) as context:
            for layer in model:
                fully_shard(layer, mesh=mesh, placements=_placements(), grad_scale=0.5)
        return _train(model, context, distributed_setup, num_microbatches=num_microbatches)

    unfused_baseline = run_training(fuse=False)
    fused_result = run_training(fuse=True)
    torch.testing.assert_close(fused_result, unfused_baseline, rtol=1e-5, atol=1e-5)


def test_mixed_fusion_in_one_unit_matches_unfused(distributed_setup):
    device = distributed_setup.device
    world_size = distributed_setup.world_size
    mesh = init_device_mesh(device.type, (world_size,))

    def run_training(*, fuse):
        torch.manual_seed(1234)
        model = nn.Sequential(
            te.LayerNormLinear(16, 32, device=device, fuse_wgrad_accumulation=fuse),
            te.Linear(32, 16, device=device, fuse_wgrad_accumulation=False),
        )
        with fully_shard_context(FsdpContext(device=device)) as context:
            fully_shard(model, mesh=mesh, placements=_placements(), grad_scale=0.5)
        return _train(model, context, distributed_setup, num_microbatches=3)

    unfused_baseline = run_training(fuse=False)
    fused_result = run_training(fuse=True)
    torch.testing.assert_close(fused_result, unfused_baseline, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("use_reentrant", [False, True])
def test_checkpointed_fused_wgrad_matches_unfused(distributed_setup, use_reentrant):
    class CheckpointFirstLayer(nn.Sequential):
        def forward(self, x):
            return self[1](checkpoint(self[0], x, use_reentrant=use_reentrant))

    device = distributed_setup.device
    world_size = distributed_setup.world_size
    mesh = init_device_mesh(device.type, (world_size,))

    def run_training(*, fuse):
        torch.manual_seed(1234)
        model = CheckpointFirstLayer(
            te.LayerNormLinear(16, 32, device=device, fuse_wgrad_accumulation=fuse),
            te.Linear(32, 16, device=device, fuse_wgrad_accumulation=fuse),
        )
        with fully_shard_context(FsdpContext(device=device)) as context:
            for layer in model:
                fully_shard(layer, mesh=mesh, placements=_placements(), grad_scale=0.5)
        return _train(model, context, distributed_setup, num_microbatches=3)

    unfused_baseline = run_training(fuse=False)
    fused_result = run_training(fuse=True)
    torch.testing.assert_close(fused_result, unfused_baseline, rtol=1e-5, atol=1e-5)


def test_hsdp_fused_wgrad_matches_unfused(distributed_setup):
    device = distributed_setup.device
    world_size = distributed_setup.world_size
    if world_size < 4 or world_size % 2 != 0:
        pytest.skip("HSDP requires an even number of at least 4 ranks for a 2-D DP mesh.")
    mesh = init_device_mesh(device.type, (2, world_size // 2))

    def run_training(*, fuse):
        torch.manual_seed(1234)
        model = nn.Sequential(
            te.LayerNormLinear(16, 32, device=device, fuse_wgrad_accumulation=fuse),
            te.Linear(32, 16, device=device, fuse_wgrad_accumulation=fuse),
        )
        with fully_shard_context(FsdpContext(device=device)) as context:
            for layer in model:
                fully_shard(layer, mesh=mesh, placements=_hsdp_placements(), grad_scale=0.5)
        return _train(model, context, distributed_setup, num_microbatches=3)

    unfused_baseline = run_training(fuse=False)
    fused_result = run_training(fuse=True)
    torch.testing.assert_close(fused_result, unfused_baseline, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("num_microbatches", [1, 3])
def test_fused_wgrad_without_inner_reduction_matches_unfused(distributed_setup, num_microbatches):
    device = distributed_setup.device
    world_size = distributed_setup.world_size
    mesh = init_device_mesh(device.type, (world_size, 1))

    def run_training(*, fuse):
        torch.manual_seed(1234)
        model = nn.Sequential(
            te.LayerNormLinear(16, 32, device=device, fuse_wgrad_accumulation=fuse),
            te.Linear(32, 16, device=device, fuse_wgrad_accumulation=fuse),
        )
        with fully_shard_context(FsdpContext(device=device)) as context:
            for layer in model:
                fully_shard(layer, mesh=mesh, placements=_hsdp_placements(), grad_scale=0.5)
        return _train(model, context, distributed_setup, num_microbatches=num_microbatches)

    unfused_baseline = run_training(fuse=False)
    fused_result = run_training(fuse=True)
    torch.testing.assert_close(fused_result, unfused_baseline, rtol=1e-5, atol=1e-5)


def _train(model, context, distributed_setup, num_microbatches):
    device = distributed_setup.device
    torch.manual_seed(5678 + distributed_setup.rank)
    # Inputs require grad: a reentrant checkpoint produces no parameter gradients otherwise.
    microbatches = [
        (torch.randn(2, 16, device=device, requires_grad=True), torch.randn(2, 16, device=device))
        for _ in range(num_microbatches)
    ]
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
    fully_shard_optimizer(optimizer)

    losses = []
    for step in range(4):
        # Alternate, so that both ways of zeroing reset what TE accumulated.
        optimizer.zero_grad(set_to_none=step % 2 == 0)
        for index, (x, target) in enumerate(microbatches):
            mode = (
                GradientFinalizationMode.REDUCE_OUTER_AND_WAIT
                if index == num_microbatches - 1
                else GradientFinalizationMode.SKIP_OUTER
            )
            with context.finalize_gradients(mode=mode):
                loss = nn.functional.mse_loss(model(x), target)
                (loss / num_microbatches).backward()
            losses.append(loss.detach())
        optimizer.step()
    # The row-atomic layout can place a whole parameter on one rank, which full_tensor()
    # rejects. Both runs share one layout, so compare local shards.
    return torch.stack(losses), [p.to_local().detach() for p in model.parameters()]


@pytest.mark.parametrize("placement", [Shard(0), Replicate()], ids=["sharded", "replicated"])
def test_fused_wgrad_with_delayed_weight_gradient(distributed_setup, placement):
    """TE writes a delayed fused wgrad in backward_dw() into the buffer prepared before backward."""
    device = distributed_setup.device
    mesh = init_device_mesh(device.type, (distributed_setup.world_size,))
    x = torch.randn(4, 16, device=device, dtype=torch.bfloat16, requires_grad=True)

    def compute_grad(*, fuse):
        torch.manual_seed(1234)
        layer = te.Linear(
            16,
            16,
            bias=False,
            params_dtype=torch.bfloat16,
            device=device,
            delay_wgrad_compute=True,
            fuse_wgrad_accumulation=fuse,
        )
        with fully_shard_context(FsdpContext(device=device)) as context:
            fully_shard(layer, mesh=mesh, placements=_placements(placement), grad_scale=0.5)
        # backward_dw() runs after autograd's end-of-backward callback, so the caller finishes
        # gradient sync. A reduction that ran before backward_dw() would change the gradient.
        with context.finalize_gradients(mode=GradientFinalizationMode.REDUCE_OUTER):
            layer(x).float().square().mean().backward()
            layer.backward_dw()
        context.finish_grad_sync()
        return layer.weight.grad.full_tensor()

    unfused_grad = compute_grad(fuse=False)
    fused_grad = compute_grad(fuse=True)
    torch.testing.assert_close(fused_grad, unfused_grad)


def test_fused_wgrad_without_inner_reduction_writes_into_main_grad(distributed_setup, monkeypatch):
    """With DP-inner size 1, TE writes into main_grad and no reduce-scatter input is allocated."""
    device = distributed_setup.device
    mesh = init_device_mesh(device.type, (distributed_setup.world_size, 1))
    layer = te.Linear(16, 16, bias=False, device=device, fuse_wgrad_accumulation=True)
    weight = layer.weight
    with fully_shard_context(FsdpContext(device=device)):
        fully_shard(layer, mesh=mesh, placements=_hsdp_placements())
    [group] = layer.parameter_groups

    def unexpected_allocation(self):
        pytest.fail("DP-inner size 1 should not allocate a partial gradient buffer.")

    monkeypatch.setattr(FsdpParameterGroup, "allocate_partial_gradients", unexpected_allocation)
    # Registered after fully_shard(), so this runs after MFSDP's backward pre-hook sets main_grad.
    storages = []
    layer.register_full_backward_pre_hook(
        lambda _module, _grad_output: storages.append(weight.main_grad.untyped_storage().data_ptr())
    )
    layer(torch.randn(4, 16, device=device)).square().sum().backward()

    assert storages == [group.main_grad.local_buffer.untyped_storage().data_ptr()]


def test_fused_wgrad_accumulates_across_uses_and_backward_calls(distributed_setup):
    """A layer used twice per forward, and two backwards without zero_grad, accumulate correctly."""
    device = distributed_setup.device
    mesh = init_device_mesh(device.type, (distributed_setup.world_size,))
    x = torch.randn(4, 16, device=device)

    def compute_grad(*, fuse):
        torch.manual_seed(1234)
        layer = te.Linear(16, 16, bias=False, device=device, fuse_wgrad_accumulation=fuse)
        # Unit-scale weights keep both uses' contributions well above assert_close's atol.
        with torch.no_grad():
            nn.init.normal_(layer.weight, std=16**-0.5)
        # Registration order has the layer once; execution calls it twice.
        runtime_policy = RuntimePolicy(prefetch_order=PrefetchOrder.RECORDED)
        with fully_shard_context(FsdpContext(device=device, runtime_policy=runtime_policy)):
            fully_shard(layer, mesh=mesh, placements=_placements(Replicate()), grad_scale=1 / 3)
        layer(layer(x)).square().sum().backward()
        first = layer.weight.grad.to_local().clone()
        layer(layer(x)).square().sum().backward()
        second = layer.weight.grad.to_local()
        torch.testing.assert_close(second, 2 * first)
        return second

    unfused_grad = compute_grad(fuse=False)
    fused_grad = compute_grad(fuse=True)
    torch.testing.assert_close(fused_grad, unfused_grad)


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
            fully_shard(unit, mesh=mesh, placements=_placements(), schedule_policy=policy)

    def allocated() -> list[int]:
        return [
            index
            for index, layer in enumerate(model)
            if any(group.partial_grad is not None for group in layer.parameter_groups)
        ]

    # Registered after fully_shard(), so these run after MFSDP's own backward pre-hooks.
    seen = {}
    for index, layer in enumerate(model):
        layer.register_full_backward_pre_hook(
            lambda _module, _grad_output, index=index: seen.update({index: allocated()})
        )
    model(torch.randn(4, 16, device=distributed_setup.device)).square().mean().backward()

    assert seen == {2: [1, 2], 1: [0, 1], 0: [0]}
    assert allocated() == []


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
            fully_shard(unit, mesh=mesh, placements=_placements())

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
