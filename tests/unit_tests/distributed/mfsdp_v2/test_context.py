# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Unit tests for experimental Megatron-FSDP runtime contexts.

Test prefetch-order construction here; test communication/computation overlap
in ``test_overlap.py``.
"""

from unittest.mock import Mock
from weakref import ref

import pytest
import torch
import transformer_engine.pytorch as te
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import Partial, Replicate, Shard

from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental import (
    FsdpContext,
    GradientFinalizationMode,
    Placements,
    PrefetchOrder,
    RuntimePolicy,
    SchedulePolicy,
    fully_shard,
    fully_shard_context,
)
from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental.execution_order import (
    ExecutionEvent,
)


class NestedModel(nn.Module):
    """Model with direct and child-owned parameters."""

    def __init__(self) -> None:
        super().__init__()
        self.bias = nn.Parameter(torch.ones(4))
        self.inner = nn.Linear(4, 4, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run the nested model."""
        return self.inner(x) + self.bias


class MultiChildModel(nn.Module):
    """Model with direct parameters and multiple child FsdpModules."""

    def __init__(self, dim: int, num_children: int) -> None:
        super().__init__()
        self.bias = nn.Parameter(torch.ones(dim))
        self.layers = nn.ModuleList([nn.Linear(dim, dim, bias=False) for _ in range(num_children)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run through every child layer with a root-owned bias."""
        x = x + self.bias
        for layer in self.layers:
            x = torch.relu(layer(x))
        return x


class BranchModel(nn.Module):
    """Nested branch with its own child FsdpModule."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.bias = nn.Parameter(torch.ones(dim))
        self.inner = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run the nested branch."""
        return torch.relu(self.inner(x) + self.bias)


class NestedSiblingModel(nn.Module):
    """Model with a nested left subtree and a right sibling."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.bias = nn.Parameter(torch.ones(dim))
        self.left = BranchModel(dim)
        self.right = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run the nested subtree before the right sibling."""
        return self.right(self.left(x) + self.bias)


def _default_placements() -> Placements:
    return Placements(dp_axes=[0], parameter=[Shard(0)], gradient=[Shard(0)], optimizer=[Shard(0)])


def test_recorded_execution_order(distributed_setup):
    """Recording and replay complete while HSDP outer reduction is deferred."""
    world_size = distributed_setup.world_size
    if world_size < 4 or world_size % 2:
        pytest.skip("Requires an even number of at least four ranks for inner and outer DP.")
    inner_size = world_size // 2

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.second = nn.Linear(4, 4, bias=False)
            self.first = nn.Linear(4, 4, bias=False)

        def forward(self, x):
            return self.second(self.first(x))

    device = distributed_setup.device
    mesh = init_device_mesh(device.type, (2, inner_size), mesh_dim_names=("outer", "inner"))
    placements = Placements(
        [0, 1], [Replicate(), Shard(0)], [Partial("avg"), Shard(0)], [Replicate(), Shard(0)]
    )
    model = Model().to(device)
    unsharded_weights = {layer: layer.weight for layer in model.children()}
    with fully_shard_context(
        FsdpContext(
            device=device, runtime_policy=RuntimePolicy(prefetch_order=PrefetchOrder.RECORDED)
        )
    ) as context:
        for layer in model.children():
            fully_shard(layer, mesh, placements)
        fully_shard(model, mesh, placements)

    inputs = torch.ones(2, 4, device=device)
    assert context.is_recording_execution_order
    # Recording ends after this microbatch even while outer reduction is skipped.
    with context.finalize_gradients(mode=GradientFinalizationMode.REDUCE_INNER_ONLY):
        model(inputs).sum().backward()
    for parameter in model.parameters():
        assert parameter.grad.placements == (Partial("avg"), Shard(0))
    assert not context.is_recording_execution_order
    assert list(context.execution_order) == [
        ExecutionEvent(model, ExecutionEvent.Kind.PRE_FORWARD),
        ExecutionEvent(model.first, ExecutionEvent.Kind.PRE_FORWARD),
        ExecutionEvent(model.second, ExecutionEvent.Kind.PRE_FORWARD),
        ExecutionEvent(model, ExecutionEvent.Kind.PRE_BACKWARD),
        ExecutionEvent(model.second, ExecutionEvent.Kind.PRE_BACKWARD),
        ExecutionEvent(model.second, ExecutionEvent.Kind.POST_ACCUMULATE_GRAD),
        ExecutionEvent(model.first, ExecutionEvent.Kind.PRE_BACKWARD),
        ExecutionEvent(model.first, ExecutionEvent.Kind.POST_ACCUMULATE_GRAD),
    ]

    def check_prefetched(layer, _args):
        storage_bytes = unsharded_weights[layer].untyped_storage().nbytes()
        assert storage_bytes > 0

    for layer in model.children():
        # Check before FSDP's own hooks, so on-demand unsharding cannot satisfy the assertion.
        layer.register_forward_pre_hook(check_prefetched, prepend=True)
        layer.register_full_backward_pre_hook(check_prefetched, prepend=True)
    model.zero_grad(set_to_none=True)
    model(inputs).sum().backward()
    for parameter in model.parameters():
        assert parameter.grad.placements == (Replicate(), Shard(0))


@pytest.mark.parametrize("prefetch_order", [PrefetchOrder.REGISTRATION, PrefetchOrder.RECORDED])
def test_repeated_evaluation_between_training_steps(distributed_setup, prefetch_order):
    """Repeated evaluation must leave the training execution order ready for backward."""
    device = distributed_setup.device
    mesh = init_device_mesh(device.type, (distributed_setup.world_size,))
    model = MultiChildModel(dim=16, num_children=2).to(device)
    with fully_shard_context(
        FsdpContext(device=device, runtime_policy=RuntimePolicy(prefetch_order=prefetch_order))
    ):
        for layer in model.layers:
            fully_shard(layer, mesh, _default_placements())
        fully_shard(model, mesh, _default_placements())

    inputs = torch.ones(2, 16, device=device)
    model(inputs).sum().backward()

    model.eval()
    # Evaluation must leave the trace untouched with or without autograd enabled.
    with torch.no_grad():
        model(inputs)
    model(inputs)

    model.train()
    model.zero_grad(set_to_none=True)
    model(inputs).sum().backward()
    assert all(parameter.grad is not None for parameter in model.parameters())


def test_registration_order_rejects_reordered_execution(distributed_setup):
    """Execution must follow registration order when recording is disabled."""

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.first = nn.Linear(4, 4, bias=False)
            self.second = nn.Linear(4, 4, bias=False)

        def forward(self, x):
            return self.first(self.second(x))

    device = distributed_setup.device
    mesh = init_device_mesh(device.type, (distributed_setup.world_size,))
    model = Model().to(device)
    with fully_shard_context(FsdpContext(device=device)):
        for layer in model.children():
            fully_shard(layer, mesh, _default_placements())
        fully_shard(model, mesh, _default_placements())

    with pytest.raises(RuntimeError, match="diverged from the expected execution order"):
        model(torch.ones(2, 4, device=device))


@pytest.mark.parametrize("overlap_allgather_reduction", [False, True])
def test_context_defaults_to_current_cuda_device(distributed_setup, overlap_allgather_reduction):
    """The policy controls stream sharing without changing the default device."""
    context = FsdpContext(
        runtime_policy=RuntimePolicy(overlap_allgather_reduction=overlap_allgather_reduction)
    )
    assert context.allgather_stream.device == torch.device("cuda", torch.cuda.current_device())
    assert (
        context.allgather_stream is not context.inner_reduction_stream
    ) == overlap_allgather_reduction


def test_context_rejects_non_cuda_device(distributed_setup):
    """The context constructor should reject non-CUDA devices."""
    with pytest.raises(ValueError, match="CUDA device"):
        FsdpContext(device=torch.device("cpu"))


def test_child_then_parent_share_one_context(distributed_setup):
    """Modules constructed together should eagerly share one context."""
    device = distributed_setup.device

    mesh = init_device_mesh(device.type, (distributed_setup.world_size,))
    model = NestedModel()

    context = FsdpContext(device=device)
    with fully_shard_context(context):
        fully_shard(model.inner, mesh=mesh, placements=_default_placements())
        fully_shard(model, mesh=mesh, placements=_default_placements())
        assert model.context is context
        assert model.inner.context is context

    with torch.no_grad():
        model(torch.ones(2, 4, device=device))

    assert model.inner.context is model.context
    assert model.is_root()
    assert not model.inner.is_root()


def test_context_does_not_keep_modules_alive(distributed_setup):
    """Keeping a finalized context alive must not retain its roots or descendants."""
    device = distributed_setup.device
    mesh = init_device_mesh(device.type, (distributed_setup.world_size,))
    model = NestedModel().to(device)

    with fully_shard_context(FsdpContext(device=device)) as context:
        fully_shard(model.inner, mesh=mesh, placements=_default_placements())
        fully_shard(model, mesh=mesh, placements=_default_placements())

    model_ref = ref(model)
    child_ref = ref(model.inner)
    del model

    assert model_ref() is None
    assert child_ref() is None
    assert list(context.execution_order) == []


def test_two_child_subtrees_then_parent_share_one_context(distributed_setup):
    """One construction scope should assign one context across child subtrees."""
    device = distributed_setup.device

    mesh = init_device_mesh(device.type, (distributed_setup.world_size,))
    model = MultiChildModel(dim=4, num_children=2).to(device)

    with fully_shard_context(FsdpContext(device=device)):
        fully_shard(model.layers[0], mesh=mesh, placements=_default_placements())
        fully_shard(model.layers[1], mesh=mesh, placements=_default_placements())
        fully_shard(model, mesh=mesh, placements=_default_placements())

    with torch.no_grad():
        model(torch.ones(2, 4, device=device))

    assert model.layers[0].context is model.context
    assert model.layers[1].context is model.context


def test_sibling_roots_share_context_and_cross_root_orders(distributed_setup):
    """Independent roots should share streams and follow construction order."""
    device = distributed_setup.device

    mesh = init_device_mesh(device.type, (distributed_setup.world_size,))
    model = MultiChildModel(dim=4, num_children=2).to(device)

    with fully_shard_context(FsdpContext(device=device)):
        fully_shard(model.layers[0], mesh=mesh, placements=_default_placements())
        fully_shard(model.layers[1], mesh=mesh, placements=_default_placements())

    with torch.no_grad():
        model(torch.ones(2, 4, device=device))

    context = model.layers[0].context
    assert model.layers[1].context is context
    assert model.layers[0].is_root()
    assert model.layers[1].is_root()
    assert list(context.execution_order) == [
        ExecutionEvent(module, ExecutionEvent.Kind.PRE_FORWARD)
        for module in [model.layers[0], model.layers[1]]
    ] + [
        ExecutionEvent(module, ExecutionEvent.Kind.PRE_BACKWARD)
        for module in [model.layers[1], model.layers[0]]
    ]


@pytest.mark.parametrize(
    "gradient_finalization_mode",
    [GradientFinalizationMode.REDUCE_OUTER_AND_WAIT, GradientFinalizationMode.REDUCE_OUTER],
)
def test_sibling_roots_finish_grad_sync_once_after_last_microbatch(
    distributed_setup, monkeypatch, gradient_finalization_mode
):
    """Sibling roots should share one final wait across accumulated microbatches."""
    device = distributed_setup.device
    mesh = init_device_mesh(device.type, (distributed_setup.world_size,))
    model = MultiChildModel(dim=4, num_children=2).to(device)

    with fully_shard_context(FsdpContext(device=device)) as context:
        fully_shard(model.layers[0], mesh=mesh, placements=_default_placements())
        fully_shard(model.layers[1], mesh=mesh, placements=_default_placements())

    finish_grad_sync = Mock(wraps=context.finish_grad_sync)
    monkeypatch.setattr(context, "finish_grad_sync", finish_grad_sync)

    with context.finalize_gradients(mode=GradientFinalizationMode.REDUCE_INNER_ONLY):
        model(torch.ones(2, 4, device=device)).sum().backward()
    finish_grad_sync.assert_not_called()

    with context.finalize_gradients(mode=gradient_finalization_mode):
        model(torch.ones(2, 4, device=device)).sum().backward()

    if gradient_finalization_mode is GradientFinalizationMode.REDUCE_OUTER:
        finish_grad_sync.assert_not_called()
        context.finish_grad_sync()
    finish_grad_sync.assert_called_once_with()


def test_nested_prefetch_orders_use_dfs(distributed_setup):
    """Nested FsdpModules should use DFS orders for one-step prefetch."""
    device = distributed_setup.device

    mesh = init_device_mesh(device.type, (distributed_setup.world_size,))
    model = NestedSiblingModel(dim=4).to(device)

    with fully_shard_context(FsdpContext(device=device)):
        fully_shard(model.left.inner, mesh=mesh, placements=_default_placements())
        fully_shard(model.left, mesh=mesh, placements=_default_placements())
        fully_shard(model.right, mesh=mesh, placements=_default_placements())
        fully_shard(model, mesh=mesh, placements=_default_placements())

    with torch.no_grad():
        model(torch.ones(2, 4, device=device))

    context = model.context
    assert list(context.execution_order) == [
        ExecutionEvent(module, ExecutionEvent.Kind.PRE_FORWARD)
        for module in [model, model.left, model.left.inner, model.right]
    ] + [
        ExecutionEvent(module, ExecutionEvent.Kind.PRE_BACKWARD)
        for module in [model, model.right, model.left, model.left.inner]
    ]


def test_register_post_backward_hook_handles_parameterless_module(distributed_setup):
    """A parameterless FSDP unit should invoke the external scheduler callback."""
    device = distributed_setup.device
    mesh = init_device_mesh(device.type, (distributed_setup.world_size,))
    model = nn.Identity().to(device)

    with fully_shard_context(FsdpContext(device=device)):
        fully_shard(
            model,
            mesh=mesh,
            placements=_default_placements(),
            schedule_policy=SchedulePolicy(register_hooks=False),
        )

    callback_modules = []
    model.register_post_backward_hook(callback_modules.append)
    model(torch.ones(2, 4, device=device, requires_grad=True)).sum().backward()

    assert callback_modules == [model]


def test_nested_and_sibling_roots_use_cross_root_orders(distributed_setup):
    """Context orders should concatenate nested roots at construction boundaries."""
    device = distributed_setup.device
    mesh = init_device_mesh(device.type, (distributed_setup.world_size,))
    model = NestedSiblingModel(dim=4).to(device)

    with fully_shard_context(FsdpContext(device=device)):
        fully_shard(model.left.inner, mesh=mesh, placements=_default_placements())
        fully_shard(model.left, mesh=mesh, placements=_default_placements())
        fully_shard(model.right, mesh=mesh, placements=_default_placements())

    context = model.left.context
    assert model.left.is_root()
    assert model.right.is_root()
    assert not model.left.inner.is_root()
    assert list(context.execution_order) == [
        ExecutionEvent(module, ExecutionEvent.Kind.PRE_FORWARD)
        for module in [model.left, model.left.inner, model.right]
    ] + [
        ExecutionEvent(module, ExecutionEvent.Kind.PRE_BACKWARD)
        for module in [model.right, model.left, model.left.inner]
    ]


def test_fully_shard_requires_context(distributed_setup):
    """fully_shard should reject construction without an active context."""
    device = distributed_setup.device
    mesh = init_device_mesh(device.type, (distributed_setup.world_size,))
    model = nn.Linear(4, 4, bias=False).to(device)

    with pytest.raises(RuntimeError, match="inside fully_shard_context"):
        fully_shard(model, mesh=mesh, placements=_default_placements())


def test_forward_requires_finalized_context(distributed_setup):
    """Forward should be unavailable until construction scope exit."""
    device = distributed_setup.device
    mesh = init_device_mesh(device.type, (distributed_setup.world_size,))
    model = nn.Linear(4, 4, bias=False).to(device)
    x = torch.ones(2, 4, device=device)

    with fully_shard_context(FsdpContext(device=device)):
        fully_shard(model, mesh=mesh, placements=_default_placements())
        with pytest.raises(RuntimeError, match="Exit fully_shard_context"):
            model(x)

    model(x)


def test_fully_shard_context_rejects_nesting(distributed_setup):
    """A construction scope should reject an ambiguous nested context."""
    device = distributed_setup.device
    mesh = init_device_mesh(device.type, (distributed_setup.world_size,))
    model = nn.ModuleList([nn.Linear(4, 4, bias=False) for _ in range(2)]).to(device)

    with fully_shard_context(FsdpContext(device=device)):
        fully_shard(model[0], mesh=mesh, placements=_default_placements())
        outer_context = model[0].context
        with pytest.raises(RuntimeError, match="does not support nesting"):
            with fully_shard_context(FsdpContext(device=device)):
                pass
        fully_shard(model[1], mesh=mesh, placements=_default_placements())

    assert model[0].context is outer_context
    assert model[1].context is outer_context


def test_fully_shard_rejects_child_from_another_context(distributed_setup):
    """A parent cannot join a context different from an FSDP child context."""
    device = distributed_setup.device
    mesh = init_device_mesh(device.type, (distributed_setup.world_size,))
    model = NestedModel()

    with fully_shard_context(FsdpContext(device=device)) as first_context:
        fully_shard(model.inner, mesh=mesh, placements=_default_placements())

    with fully_shard_context(FsdpContext(device=device)):
        with pytest.raises(ValueError, match="another fully_shard_context"):
            fully_shard(model, mesh=mesh, placements=_default_placements())

    assert model.inner.context is first_context


@pytest.mark.parametrize(
    "mode", [GradientFinalizationMode.REDUCE_INNER_ONLY, GradientFinalizationMode.REDUCE_OUTER]
)
@pytest.mark.parametrize("initial_mode", list(GradientFinalizationMode))
def test_finalize_gradients_scopes_context(distributed_setup, mode, initial_mode):
    """Nested scopes restore the previous mode, including after an exception."""
    context = FsdpContext(device=distributed_setup.device, gradient_finalization_mode=initial_mode)
    context.finalize()
    assert context.gradient_finalization_mode is initial_mode
    with context.finalize_gradients(mode=mode):
        assert context.gradient_finalization_mode is mode
        with context.finalize_gradients():
            assert (
                context.gradient_finalization_mode is GradientFinalizationMode.REDUCE_OUTER_AND_WAIT
            )
        assert context.gradient_finalization_mode is mode
        with pytest.raises(RuntimeError, match="step failed"), context.finalize_gradients():
            raise RuntimeError("step failed")
        assert context.gradient_finalization_mode is mode
    assert context.gradient_finalization_mode is initial_mode


@pytest.mark.parametrize("overlap_allgather_reduction", [False, True])
@pytest.mark.parametrize("overlap_outer_communication", [False, True])
def test_communication_stream_assignment(
    distributed_setup, overlap_allgather_reduction, overlap_outer_communication
):
    """All-gather/reduction and inner/outer stream separation are independent."""
    context = FsdpContext(
        runtime_policy=RuntimePolicy(
            overlap_allgather_reduction=overlap_allgather_reduction,
            overlap_outer_communication=overlap_outer_communication,
        )
    )
    assert (
        context.allgather_stream != context.inner_reduction_stream
    ) == overlap_allgather_reduction
    assert (
        context.outer_reduction_stream != context.inner_reduction_stream
    ) == overlap_outer_communication
    if overlap_outer_communication:
        assert context.outer_reduction_stream != context.allgather_stream


def test_delayed_wgrad_requires_explicit_grad_wait(distributed_setup):
    """Delayed weight gradients require explicit gradient synchronization."""
    device = distributed_setup.device
    mesh = init_device_mesh(device.type, (distributed_setup.world_size,))
    model = te.Linear(16, 16, device=device, delay_wgrad_compute=True)
    with fully_shard_context(FsdpContext(device=device)):
        fully_shard(model, mesh=mesh, placements=_default_placements())

    with pytest.raises(RuntimeError, match="Delayed weight gradients require"):
        model(torch.ones(2, 16, device=device, requires_grad=True)).sum().backward()


def test_evaluation_before_first_training_step_does_not_corrupt_recorded_order(distributed_setup):
    """Eval forwards before step 1 must not pollute PrefetchOrder.RECORDED recording."""
    device = distributed_setup.device
    mesh = init_device_mesh(device.type, (distributed_setup.world_size,))
    model = MultiChildModel(dim=16, num_children=2).to(device)
    with fully_shard_context(
        FsdpContext(
            device=device, runtime_policy=RuntimePolicy(prefetch_order=PrefetchOrder.RECORDED)
        )
    ) as context:
        for layer in model.layers:
            fully_shard(layer, mesh, _default_placements())
        fully_shard(model, mesh, _default_placements())

    inputs = torch.ones(2, 16, device=device)

    # Initial validation before the first training step (with and without no_grad).
    model.eval()
    with torch.no_grad():
        eval_out_nograd = model(inputs)
    eval_out_grad = model(inputs)
    torch.testing.assert_close(eval_out_nograd, eval_out_grad)

    assert context.is_recording_execution_order
    assert list(context.execution_order) == []

    # First training step records the clean training trace; second step replays it.
    model.train()
    model(inputs).sum().backward()
    assert not context.is_recording_execution_order
    assert context.execution_order.position == 0

    model.zero_grad(set_to_none=True)
    model(inputs).sum().backward()
    assert context.execution_order.position == 0
    assert all(parameter.grad is not None for parameter in model.parameters())


@pytest.mark.parametrize("prefetch_order", [PrefetchOrder.REGISTRATION, PrefetchOrder.RECORDED])
@pytest.mark.parametrize("grad_guard", [torch.no_grad, torch.inference_mode])
def test_train_mode_grad_disabled_forwards_preserve_order_and_storage(
    distributed_setup, prefetch_order, grad_guard
):
    """Train-mode no_grad / inference_mode forwards must not advance order or leak weights."""

    class RootAndChildModel(nn.Module):
        """Toy root+child FSDP model for verifying grad-disabled forwards."""

        def __init__(self, dim: int):
            super().__init__()
            self.layers = nn.ModuleList(
                [nn.Linear(dim, dim, bias=False), nn.Linear(dim, dim, bias=False)]
            )
            self.head = nn.Linear(dim, dim, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            """Run sequential layers followed by the root head."""
            for layer in self.layers:
                x = layer(x)
            return self.head(x)

    device = distributed_setup.device
    mesh = init_device_mesh(device.type, (distributed_setup.world_size,))
    torch.manual_seed(1234)
    model = RootAndChildModel(dim=16).to(device)
    unsharded_weights = [model.head.weight, *(layer.weight for layer in model.layers)]

    with fully_shard_context(
        FsdpContext(device=device, runtime_policy=RuntimePolicy(prefetch_order=prefetch_order))
    ) as context:
        for layer in model.layers:
            fully_shard(layer, mesh, _default_placements())
        fully_shard(model, mesh, _default_placements())

    inputs = torch.randn(2, 16, device=device)

    # 1. Grad-disabled forward in train() mode BEFORE the first training step.
    assert model.training
    with grad_guard():
        out_before = model(inputs)
    torch.cuda.synchronize(device)
    assert context.execution_order.position == 0
    if prefetch_order is PrefetchOrder.RECORDED:
        assert context.is_recording_execution_order
        assert list(context.execution_order) == []
    if distributed_setup.world_size > 1:
        assert all(w.untyped_storage().nbytes() == 0 for w in unsharded_weights)

    # 2. First training step succeeds and finishes at cursor position 0.
    out_step1 = model(inputs)
    torch.testing.assert_close(out_before, out_step1.detach())
    out_step1.sum().backward()
    assert context.execution_order.position == 0
    assert all(parameter.grad is not None for parameter in model.parameters())

    # 3. Repeated grad-disabled forwards in train() mode BETWEEN training steps.
    model.zero_grad(set_to_none=True)
    with grad_guard():
        _ = model(inputs)
        _ = model(inputs)
    torch.cuda.synchronize(device)
    assert context.execution_order.position == 0
    if distributed_setup.world_size > 1:
        assert all(w.untyped_storage().nbytes() == 0 for w in unsharded_weights)

    # 4. Subsequent training step replays cleanly without divergence.
    model(inputs).sum().backward()
    assert context.execution_order.position == 0
    assert all(parameter.grad is not None for parameter in model.parameters())
