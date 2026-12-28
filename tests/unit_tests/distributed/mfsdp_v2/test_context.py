# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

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
    PartialGradPrefetch,
    Placements,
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
            # All-ones weights make every gradient entry equal, so each rank can check its
            # shard without knowing which part of the parameter it holds.
            for layer in (self.first, self.second):
                nn.init.ones_(layer.weight)

        def forward(self, x):
            return self.second(self.first(x))

    device = distributed_setup.device
    mesh = init_device_mesh(device.type, (2, inner_size), mesh_dim_names=("outer", "inner"))
    placements = Placements(
        [0, 1], [Replicate(), Shard(0)], [Partial("avg"), Shard(0)], [Replicate(), Shard(0)]
    )
    model = Model().to(device)
    unsharded_weights = {layer: layer.weight for layer in model.children()}
    with fully_shard_context(FsdpContext(device=device)) as context:
        for layer in model.children():
            fully_shard(layer, mesh, placements)
        fully_shard(model, mesh, placements)

    # With all-ones weights, a (2, 4) input filled with c gives every gradient entry
    # 2 * 4 * c. Outer replica r feeds c = r + 1, so its gradient is 8 * (r + 1) before
    # the outer reduction and the outer mean 8 * 1.5 = 12 after it.
    outer_rank = mesh.get_local_rank("outer")
    inputs = torch.full((2, 4), float(outer_rank + 1), device=device)
    assert context.is_recording_execution_order
    # Recording ends after this microbatch even while outer reduction is skipped.
    with context.finalize_gradients(mode=GradientFinalizationMode.REDUCE_INNER_ONLY):
        model(inputs).sum().backward()
    # finish_grad_sync() orders the copy after the inner reduction without blocking the CPU.
    # Copy because .grad views the accumulator, which the next microbatch overwrites in place.
    context.finish_grad_sync()
    inner_only_grads = [parameter.grad.to_local().clone() for parameter in model.parameters()]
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
    # Discard the unfinished sum, then run a microbatch that includes the outer reduction.
    model.zero_grad(set_to_none=True)
    model(inputs).sum().backward()
    context.finish_grad_sync()

    # Check values only now, so the CPU does not wait for the GPU between microbatches.
    for parameter, inner_only_grad in zip(model.parameters(), inner_only_grads):
        torch.testing.assert_close(
            inner_only_grad, torch.full_like(inner_only_grad, 8.0 * (outer_rank + 1))
        )
        grad = parameter.grad.to_local()
        torch.testing.assert_close(grad, torch.full_like(grad, 12.0))


@pytest.mark.parametrize("prefetch", list(PartialGradPrefetch), ids=lambda p: p.name)
def test_prefetch_partial_grads_policy(distributed_setup, prefetch):
    """Replay allocates non-fused inputs ahead only with PartialGradPrefetch.ALL."""
    if distributed_setup.world_size < 2:
        pytest.skip("Requires an inner reduce-scatter.")
    device = distributed_setup.device
    mesh = init_device_mesh(device.type, (distributed_setup.world_size,))
    model = nn.Sequential(nn.Linear(16, 16, bias=False), nn.Linear(16, 16, bias=False)).to(device)
    with fully_shard_context(FsdpContext(device=device)):
        for layer in model:
            fully_shard(
                layer,
                mesh=mesh,
                placements=_default_placements(),
                schedule_policy=SchedulePolicy(prefetch_partial_grads=prefetch),
            )

    inputs = torch.ones(2, 16, device=device)
    model(inputs).sum().backward()

    def check_prefetched(_parameter):
        prefetched = model[0].parameter_groups[0].partial_grad is not None
        assert prefetched == (prefetch is PartialGradPrefetch.ALL)

    # Registered after FSDP's hook, so it runs once model[1] has queued its reduction, which is
    # when the lookahead allocates model[0]'s input. model[0] hasn't packed its gradients yet.
    model[1].parameter_groups[0].fsdp_parameters[0].unsharded.register_post_accumulate_grad_hook(
        check_prefetched
    )
    model.zero_grad(set_to_none=True)
    model(inputs).sum().backward()


@pytest.mark.parametrize("window", [1, 2])
def test_partial_grad_prefetch_window(distributed_setup, window):
    """Replay allocates up to ``partial_grad_prefetch_window`` upcoming reduce-scatter inputs."""
    if distributed_setup.world_size < 2:
        pytest.skip("Requires an inner reduce-scatter.")
    device = distributed_setup.device
    mesh = init_device_mesh(device.type, (distributed_setup.world_size,))
    model = nn.Sequential(
        nn.Linear(16, 16, bias=False),
        nn.Linear(16, 16, bias=False),
        nn.Linear(16, 16, bias=False),
    ).to(device)
    for layer in model:
        nn.init.ones_(layer.weight)
    policy = SchedulePolicy(
        prefetch_partial_grads=PartialGradPrefetch.ALL, partial_grad_prefetch_window=window
    )
    with fully_shard_context(FsdpContext(device=device)):
        for layer in model:
            fully_shard(layer, mesh=mesh, placements=_default_placements(), schedule_policy=policy)

    inputs = torch.ones(2, 16, device=device)
    model(inputs).sum().backward()
    expected_grads = [p.grad.to_local().clone() for p in model.parameters()]

    def check_prefetched(_parameter):
        live = {
            i
            for i, layer in enumerate(model)
            if layer.parameter_groups[0].partial_grad is not None
        }
        expected = {1} if window == 1 else {0, 1}
        assert expected <= live
        if window == 1:
            assert 0 not in live

    model[2].parameter_groups[0].fsdp_parameters[0].unsharded.register_post_accumulate_grad_hook(
        check_prefetched
    )
    model.zero_grad(set_to_none=True)
    model(inputs).sum().backward()
    assert all(layer.parameter_groups[0].partial_grad is None for layer in model)
    for parameter, expected_grad in zip(model.parameters(), expected_grads):
        torch.testing.assert_close(parameter.grad.to_local(), expected_grad)


def test_repeated_evaluation_between_training_steps(distributed_setup):
    """Repeated evaluation must leave the training execution order ready for backward."""
    device = distributed_setup.device
    mesh = init_device_mesh(device.type, (distributed_setup.world_size,))
    model = MultiChildModel(dim=16, num_children=2).to(device)
    with fully_shard_context(FsdpContext(device=device)):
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
    """Independent roots should share one context and record one order across roots."""
    device = distributed_setup.device

    mesh = init_device_mesh(device.type, (distributed_setup.world_size,))
    model = MultiChildModel(dim=4, num_children=2).to(device)

    with fully_shard_context(FsdpContext(device=device)):
        fully_shard(model.layers[0], mesh=mesh, placements=_default_placements())
        fully_shard(model.layers[1], mesh=mesh, placements=_default_placements())

    model(torch.ones(2, 4, device=device)).sum().backward()

    context = model.layers[0].context
    assert model.layers[1].context is context
    assert model.layers[0].is_root()
    assert model.layers[1].is_root()
    first, second = model.layers
    Kind = ExecutionEvent.Kind
    assert list(context.execution_order) == [
        ExecutionEvent(first, Kind.PRE_FORWARD),
        ExecutionEvent(second, Kind.PRE_FORWARD),
        ExecutionEvent(second, Kind.PRE_BACKWARD),
        ExecutionEvent(second, Kind.POST_ACCUMULATE_GRAD),
        ExecutionEvent(first, Kind.PRE_BACKWARD),
        ExecutionEvent(first, Kind.POST_ACCUMULATE_GRAD),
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


def test_nested_modules_record_execution_order(distributed_setup):
    """Nested FsdpModules should record the hooks in the order they run."""
    device = distributed_setup.device

    mesh = init_device_mesh(device.type, (distributed_setup.world_size,))
    model = NestedSiblingModel(dim=4).to(device)

    with fully_shard_context(FsdpContext(device=device)):
        fully_shard(model.left.inner, mesh=mesh, placements=_default_placements())
        fully_shard(model.left, mesh=mesh, placements=_default_placements())
        fully_shard(model.right, mesh=mesh, placements=_default_placements())
        fully_shard(model, mesh=mesh, placements=_default_placements())

    model(torch.ones(2, 4, device=device)).sum().backward()

    Kind = ExecutionEvent.Kind
    assert list(model.context.execution_order) == [
        ExecutionEvent(model, Kind.PRE_FORWARD),
        ExecutionEvent(model.left, Kind.PRE_FORWARD),
        ExecutionEvent(model.left.inner, Kind.PRE_FORWARD),
        ExecutionEvent(model.right, Kind.PRE_FORWARD),
        ExecutionEvent(model, Kind.PRE_BACKWARD),
        ExecutionEvent(model.right, Kind.PRE_BACKWARD),
        ExecutionEvent(model.right, Kind.POST_ACCUMULATE_GRAD),
        # The root's bias gets its gradient before backward reaches the left subtree.
        ExecutionEvent(model, Kind.POST_ACCUMULATE_GRAD),
        ExecutionEvent(model.left, Kind.PRE_BACKWARD),
        ExecutionEvent(model.left, Kind.POST_ACCUMULATE_GRAD),
        ExecutionEvent(model.left.inner, Kind.PRE_BACKWARD),
        ExecutionEvent(model.left.inner, Kind.POST_ACCUMULATE_GRAD),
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
    """A nested root and a sibling root should record one order across both."""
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

    model(torch.ones(2, 4, device=device)).sum().backward()

    Kind = ExecutionEvent.Kind
    assert list(context.execution_order) == [
        ExecutionEvent(model.left, Kind.PRE_FORWARD),
        ExecutionEvent(model.left.inner, Kind.PRE_FORWARD),
        ExecutionEvent(model.right, Kind.PRE_FORWARD),
        ExecutionEvent(model.right, Kind.PRE_BACKWARD),
        ExecutionEvent(model.right, Kind.POST_ACCUMULATE_GRAD),
        ExecutionEvent(model.left, Kind.PRE_BACKWARD),
        ExecutionEvent(model.left, Kind.POST_ACCUMULATE_GRAD),
        ExecutionEvent(model.left.inner, Kind.PRE_BACKWARD),
        ExecutionEvent(model.left.inner, Kind.POST_ACCUMULATE_GRAD),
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


def test_delayed_wgrad_rejects_autograd_completed_execution(distributed_setup):
    """backward_dw() runs after autograd completes, so the caller must complete execution."""
    device = distributed_setup.device
    mesh = init_device_mesh(device.type, (distributed_setup.world_size,))
    model = te.Linear(16, 16, device=device, delay_wgrad_compute=True)
    with fully_shard_context(FsdpContext(device=device)) as context:
        fully_shard(model, mesh=mesh, placements=_default_placements())

    with (
        context.finalize_gradients(mode=GradientFinalizationMode.REDUCE_OUTER),
        pytest.raises(RuntimeError, match="autograd_completes_execution=False"),
    ):
        model(torch.ones(2, 16, device=device, requires_grad=True)).sum().backward()
