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


class _TwoLayers(nn.Sequential):
    """TE LayerNormLinear then TE Linear, optionally recomputing the first in backward."""

    def __init__(self, device, fuse_first, fuse_second, use_reentrant=None):
        super().__init__(
            te.LayerNormLinear(16, 32, device=device, fuse_wgrad_accumulation=fuse_first),
            te.Linear(32, 16, device=device, fuse_wgrad_accumulation=fuse_second),
        )
        self.use_reentrant = use_reentrant

    def forward(self, x):
        """Run both layers."""
        if self.use_reentrant is None:
            return super().forward(x)
        return self[1](checkpoint(self[0], x, use_reentrant=self.use_reentrant))


@pytest.mark.parametrize("num_microbatches", [1, 3])
def test_fused_wgrad_losses_match_unfused(distributed_setup, num_microbatches):
    device = distributed_setup.device
    world_size = distributed_setup.world_size
    mesh = init_device_mesh(device.type, (world_size,))
    results = []
    for fuse in (False, True):
        torch.manual_seed(1234)
        model = _TwoLayers(device, fuse_first=fuse, fuse_second=fuse)
        with fully_shard_context(FsdpContext(device=device)) as context:
            for layer in model:
                fully_shard(layer, mesh=mesh, placements=_placements(), grad_scale=0.5)
        results.append(_train(model, context, distributed_setup, num_microbatches=num_microbatches))
    torch.testing.assert_close(results[1], results[0], rtol=1e-5, atol=1e-5)


def test_mixed_fusion_in_one_unit_matches_unfused(distributed_setup):
    device = distributed_setup.device
    world_size = distributed_setup.world_size
    mesh = init_device_mesh(device.type, (world_size,))
    results = []
    for fuse in (False, True):
        torch.manual_seed(1234)
        model = _TwoLayers(device, fuse_first=fuse, fuse_second=False)
        with fully_shard_context(FsdpContext(device=device)) as context:
            fully_shard(model, mesh=mesh, placements=_placements(), grad_scale=0.5)
        results.append(_train(model, context, distributed_setup, num_microbatches=3))
    torch.testing.assert_close(results[1], results[0], rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("use_reentrant", [False, True])
def test_checkpointed_fused_wgrad_matches_unfused(distributed_setup, use_reentrant):
    device = distributed_setup.device
    world_size = distributed_setup.world_size
    mesh = init_device_mesh(device.type, (world_size,))
    results = []
    for fuse in (False, True):
        torch.manual_seed(1234)
        model = _TwoLayers(
            device, fuse_first=fuse, fuse_second=fuse, use_reentrant=use_reentrant
        )
        with fully_shard_context(FsdpContext(device=device)) as context:
            for layer in model:
                fully_shard(layer, mesh=mesh, placements=_placements(), grad_scale=0.5)
        results.append(_train(model, context, distributed_setup, num_microbatches=3))
    torch.testing.assert_close(results[1], results[0], rtol=1e-5, atol=1e-5)


def test_hsdp_fused_wgrad_matches_unfused(distributed_setup):
    device = distributed_setup.device
    world_size = distributed_setup.world_size
    if world_size < 4 or world_size % 2 != 0:
        pytest.skip("HSDP requires an even number of at least 4 ranks for a 2-D DP mesh.")
    mesh = init_device_mesh(device.type, (2, world_size // 2))
    results = []
    for fuse in (False, True):
        torch.manual_seed(1234)
        model = _TwoLayers(device, fuse_first=fuse, fuse_second=fuse)
        with fully_shard_context(FsdpContext(device=device)) as context:
            for layer in model:
                fully_shard(layer, mesh=mesh, placements=_hsdp_placements(), grad_scale=0.5)
        results.append(_train(model, context, distributed_setup, num_microbatches=3))
    torch.testing.assert_close(results[1], results[0], rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("num_microbatches", [1, 3])
def test_fused_wgrad_without_inner_reduction_matches_unfused(distributed_setup, num_microbatches):
    device = distributed_setup.device
    world_size = distributed_setup.world_size
    mesh = init_device_mesh(device.type, (world_size, 1))
    results = []
    for fuse in (False, True):
        torch.manual_seed(1234)
        model = _TwoLayers(device, fuse_first=fuse, fuse_second=fuse)
        with fully_shard_context(FsdpContext(device=device)) as context:
            for layer in model:
                fully_shard(layer, mesh=mesh, placements=_hsdp_placements(), grad_scale=0.5)
        results.append(_train(model, context, distributed_setup, num_microbatches=num_microbatches))
    torch.testing.assert_close(results[1], results[0], rtol=1e-5, atol=1e-5)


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
    grads = []
    for fuse in (False, True):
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
        grads.append(layer.weight.grad.full_tensor())
    torch.testing.assert_close(grads[1], grads[0])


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
    grads = []
    for fuse in (False, True):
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
        grads.append(second)
    torch.testing.assert_close(grads[1], grads[0])


def _linear_stack(
    distributed_setup,
    *,
    fuse=True,
    delay_wgrad_compute=False,
    overlap_allgather_reduction=True,
    schedule_policy=SchedulePolicy(),
):
    """Shard three TE Linears, then their parameterless nn.Sequential root, in one context.

    The root is first in backward order and owns no weights, so it allocates the last layer's
    buffer, and its own post-backward only runs after every layer.
    """
    if distributed_setup.world_size < 2:
        pytest.skip("On one rank no DP-inner reduction is needed, so there is no fused buffer.")
    device = distributed_setup.device
    mesh = init_device_mesh(device.type, (distributed_setup.world_size,))
    torch.manual_seed(1234)
    model = nn.Sequential(
        *(
            te.Linear(
                16,
                16,
                bias=not delay_wgrad_compute,
                device=device,
                delay_wgrad_compute=delay_wgrad_compute,
                fuse_wgrad_accumulation=fuse,
            )
            for _ in range(3)
        )
    )
    # TE's default initialization leaves these gradients near 1e-6, below assert_close's atol,
    # where a zeroed buffer would still match. Unit-scale weights keep them well above it.
    with torch.no_grad():
        for layer in model:
            nn.init.normal_(layer.weight, std=16**-0.5)
    runtime_policy = RuntimePolicy(overlap_allgather_reduction=overlap_allgather_reduction)
    context = FsdpContext(device=device, runtime_policy=runtime_policy)
    with fully_shard_context(context):
        for unit in (*model, model):
            fully_shard(unit, mesh=mesh, placements=_placements(), schedule_policy=schedule_policy)
    return model, context


@pytest.mark.parametrize("backward_prefetch_size", [0, 1 << 30], ids=["disabled", "unbounded"])
def test_fused_wgrad_buffer_is_allocated_one_module_ahead(
    distributed_setup, backward_prefetch_size
):
    """Each backward allocates only the next module's buffer, whatever the prefetch budget.

    A buffer is dropped once its reduce-scatter is launched, so at most two are alive.
    """
    model, _ = _linear_stack(
        distributed_setup,
        schedule_policy=SchedulePolicy(backward_prefetch_size=backward_prefetch_size),
    )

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


def _stalled_backward_grads(distributed_setup, *, fuse, delay_wgrad_compute, **kwargs):
    """Return the local gradients of a backward run with the inner reduction stream stalled."""
    model, context = _linear_stack(
        distributed_setup, fuse=fuse, delay_wgrad_compute=delay_wgrad_compute, **kwargs
    )
    torch.manual_seed(5678)
    x = torch.randn(4, 16, device=distributed_setup.device, requires_grad=True)

    def backward():
        with context.finalize_gradients(mode=GradientFinalizationMode.REDUCE_OUTER):
            model(x).square().mean().backward()
            if delay_wgrad_compute:
                # Forward order, the reverse of backward order.
                for layer in model:
                    layer.backward_dw()
        context.finish_grad_sync()

    def stall(_module, _grad_output):
        with torch.cuda.stream(context.inner_reduction_stream):
            # About 0.1 s on an H200: enough for compute that does not wait to finish first.
            torch.cuda._sleep(1 << 28)

    # With lazy module loading, a kernel's first launch can block the CPU until the stalled
    # stream drains, hiding a missing wait. So load every kernel in a backward without it.
    backward()
    model.zero_grad()
    # prepend=True: stall before MFSDP's pre-hook allocates the last layer's buffer.
    model.register_full_backward_pre_hook(stall, prepend=True)
    backward()
    return [parameter.grad.to_local() for parameter in model.parameters()]


@pytest.mark.parametrize(
    "overlap_allgather_reduction,delay_wgrad_compute",
    [(True, False), (False, False), (True, True)],
    ids=["separate_streams", "unified_stream", "delayed_wgrad"],
)
def test_fused_wgrad_waits_for_its_buffer_to_be_zeroed(
    distributed_setup, overlap_allgather_reduction, delay_wgrad_compute
):
    """TE writes a fused wgrad only after its buffer is zeroed on the inner reduction stream.

    No reduction runs between the root allocating the last layer's buffer and that layer's
    backward, and with delayed wgrads the caller picks the order of backward_dw(). So only the
    wait at the start of each backward orders the zeroing first; stalling the stream exposes a
    missing wait.
    """
    grads = {
        fuse: _stalled_backward_grads(
            distributed_setup,
            fuse=fuse,
            delay_wgrad_compute=delay_wgrad_compute,
            overlap_allgather_reduction=overlap_allgather_reduction,
        )
        for fuse in (False, True)
    }

    # A rank's shard can be empty, so take each gradient's largest entry over all ranks, in one
    # collective issued before any rank can fail an assertion. A zeroed buffer must not pass.
    largest = torch.stack(
        [grad.abs().amax() if grad.numel() else grad.new_zeros(()) for grad in grads[False]]
    )
    torch.distributed.all_reduce(largest, op=torch.distributed.ReduceOp.MAX)
    assert (largest > 1e-3).all(), largest
    torch.testing.assert_close(grads[True], grads[False], rtol=1e-5, atol=1e-5)
