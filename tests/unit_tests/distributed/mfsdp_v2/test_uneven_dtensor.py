# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Gathering Megatron-FSDP v2 sharded parameters and gradients into full tensors.

``parameter_to_full_tensor`` must recover each parameter exactly, whatever packing, padding, and
mesh shape its group uses, including on ranks that hold none of it. ``gradient_to_full_tensor`` and
``copy_full_tensor_to_gradient`` must do the same for finalized gradients.
"""

import pytest
import torch
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Partial, Replicate, Shard

from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental import (
    FsdpContext,
    GradientFinalizationMode,
    Placements,
    ShardLayout,
    copy_full_tensor_to_gradient,
    fully_shard,
    fully_shard_context,
    gradient_to_full_tensor,
    parameter_to_full_tensor,
)
from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental.placement import TensorAtomic


class _Model(nn.Module):
    """Parameters with different row sizes, so they pack unevenly into one group.

    They are small enough that, at 8 ranks, some ranks hold none of a given parameter.
    """

    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(6, 10)
        self.fc2 = nn.Linear(10, 3)


_ZERO3_PLACEMENTS = Placements(
    dp_axes=(0,), parameter=(Shard(0),), gradient=(Shard(0),), optimizer=(Shard(0),)
)
_ZERO1_PLACEMENTS = Placements(
    dp_axes=(0,), parameter=(Replicate(),), gradient=(Partial("avg"),), optimizer=(Shard(0),)
)
_NO_SHARD_PLACEMENTS = Placements(
    dp_axes=(0,), parameter=(Replicate(),), gradient=(Partial("avg"),), optimizer=(Replicate(),)
)
_TENSOR_ATOMIC_PLACEMENTS = Placements(
    dp_axes=(0,),
    parameter=(TensorAtomic(),),
    gradient=(TensorAtomic(),),
    optimizer=(TensorAtomic(),),
)
_HSDP_PLACEMENTS = Placements(
    dp_axes=(0, 1),
    parameter=(Replicate(), Shard(0)),
    gradient=(Partial("avg"), Shard(0)),
    optimizer=(Replicate(), Shard(0)),
)
_HFSDP_PLACEMENTS = Placements(
    dp_axes=(0, 1),
    parameter=(Replicate(), Shard(0)),
    gradient=(Partial("avg"), Shard(0)),
    optimizer=(Shard(0), Shard(0)),
)


def _assert_full_parameters_equal(model: nn.Module, expected: dict[str, torch.Tensor]) -> None:
    """Assert every sharded parameter of ``model`` gathers to exactly ``expected[name]``."""
    for name, parameter in model.named_parameters():
        assert isinstance(parameter, DTensor), name
        full = parameter_to_full_tensor(parameter)
        torch.testing.assert_close(full, expected[name], rtol=0, atol=0, msg=name)


@pytest.mark.parametrize(
    "shard_layout", [ShardLayout.PADDED, ShardLayout.UNPADDED], ids=["padded", "unpadded"]
)
def test_zero3(distributed_setup, shard_layout):
    """Fully sharded parameters gather to their values, before and after an in-place update."""
    device = distributed_setup.device
    mesh = init_device_mesh(device.type, (distributed_setup.world_size,))
    torch.manual_seed(1234)
    model = _Model().to(device)
    expected = {name: p.detach().clone() for name, p in model.named_parameters()}

    with fully_shard_context(FsdpContext(device=device)):
        fully_shard(model, mesh=mesh, placements=_ZERO3_PLACEMENTS, shard_layout=shard_layout)

    _assert_full_parameters_equal(model, expected)

    # An optimizer updates the sharded parameters in place; the gather must see the update.
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.to_local().add_(1.0)
    _assert_full_parameters_equal(model, {name: tensor + 1.0 for name, tensor in expected.items()})


def test_zero1(distributed_setup):
    """Compute weights are replicated, but the sharded parameters wrap sharded optimizer weights."""
    device = distributed_setup.device
    mesh = init_device_mesh(device.type, (distributed_setup.world_size,))
    torch.manual_seed(1234)
    model = _Model().to(device)
    expected = {name: p.detach().clone() for name, p in model.named_parameters()}

    with fully_shard_context(FsdpContext(device=device)):
        fully_shard(model, mesh=mesh, placements=_ZERO1_PLACEMENTS)

    _assert_full_parameters_equal(model, expected)


def test_no_shard(distributed_setup):
    """Replicated optimizer weights need no gather."""
    device = distributed_setup.device
    mesh = init_device_mesh(device.type, (distributed_setup.world_size,))
    torch.manual_seed(1234)
    model = _Model().to(device)
    expected = {name: p.detach().clone() for name, p in model.named_parameters()}

    with fully_shard_context(FsdpContext(device=device)):
        fully_shard(model, mesh=mesh, placements=_NO_SHARD_PLACEMENTS)

    _assert_full_parameters_equal(model, expected)


def test_tensor_atomic(distributed_setup):
    """Each parameter lives whole on its owner rank and is empty everywhere else."""
    world_size = distributed_setup.world_size
    device = distributed_setup.device
    mesh = init_device_mesh(device.type, (world_size,))
    torch.manual_seed(1234)
    model = _Model().to(device)
    expected = {name: p.detach().clone() for name, p in model.named_parameters()}
    parameter_to_owner = {p: i % world_size for i, p in enumerate(model.parameters())}

    with fully_shard_context(FsdpContext(device=device, parameter_to_owner=parameter_to_owner)):
        fully_shard(model, mesh=mesh, placements=_TENSOR_ATOMIC_PLACEMENTS)

    _assert_full_parameters_equal(model, expected)


def test_hsdp(distributed_setup):
    """Parameters are sharded within each replica (inner axis) and replicated across them."""
    world_size = distributed_setup.world_size
    device = distributed_setup.device
    if world_size < 4 or world_size % 2 != 0:
        pytest.skip("This test requires an even number of at least 4 ranks for a 2-D DP mesh.")
    mesh = init_device_mesh(device.type, (2, world_size // 2))
    torch.manual_seed(1234)
    model = _Model().to(device)
    expected = {name: p.detach().clone() for name, p in model.named_parameters()}

    with fully_shard_context(FsdpContext(device=device)):
        fully_shard(model, mesh=mesh, placements=_HSDP_PLACEMENTS)

    _assert_full_parameters_equal(model, expected)


@pytest.mark.parametrize(
    "shard_layout", [ShardLayout.PADDED, ShardLayout.UNPADDED], ids=["padded", "unpadded"]
)
def test_hfsdp(distributed_setup, shard_layout):
    """Optimizer weights are sharded across both mesh axes, so the gather spans both."""
    world_size = distributed_setup.world_size
    device = distributed_setup.device
    if world_size < 4 or world_size % 2 != 0:
        pytest.skip("This test requires an even number of at least 4 ranks for a 2-D DP mesh.")
    mesh = init_device_mesh(device.type, (2, world_size // 2))
    torch.manual_seed(1234)
    model = _Model().to(device)
    expected = {name: p.detach().clone() for name, p in model.named_parameters()}

    with fully_shard_context(FsdpContext(device=device)):
        fully_shard(model, mesh=mesh, placements=_HFSDP_PLACEMENTS, shard_layout=shard_layout)

    _assert_full_parameters_equal(model, expected)


def test_rejects_tensors_not_sharded_by_megatron_fsdp(distributed_setup):
    device = distributed_setup.device
    mesh = init_device_mesh(device.type, (distributed_setup.world_size,))

    plain = DTensor.from_local(torch.ones(2, device=device), mesh, [Replicate()])
    for tensor in (torch.ones(2, device=device), plain):
        with pytest.raises(TypeError, match="owned by Megatron-FSDP"):
            parameter_to_full_tensor(tensor)
        with pytest.raises(TypeError, match="owned by Megatron-FSDP"):
            gradient_to_full_tensor(tensor)
        with pytest.raises(TypeError, match="owned by Megatron-FSDP"):
            copy_full_tensor_to_gradient(tensor, torch.ones(2, device=device))


def test_zero3_gradient_round_trip(distributed_setup):
    """Finalized gradients gather to the dense gradient, and a full gradient copies back."""
    device = distributed_setup.device
    mesh = init_device_mesh(device.type, (distributed_setup.world_size,))
    model = nn.Linear(6, 10).to(device)
    # Every rank draws the same data, so the averaged gradient equals the dense one.
    torch.manual_seed(1234)
    inputs = torch.randn(4, 6, device=device)
    output_grad = torch.randn(4, 10, device=device)
    # The loss is linear in the output, so the gradients do not depend on the weights.
    expected_grads = {"weight": output_grad.T @ inputs, "bias": output_grad.sum(dim=0)}

    with fully_shard_context(FsdpContext(device=device)) as context:
        fully_shard(model, mesh=mesh, placements=_ZERO3_PLACEMENTS)
    with context.finalize_gradients(mode=GradientFinalizationMode.REDUCE_OUTER):
        (model(inputs) * output_grad).sum().backward()
    context.finish_grad_sync()

    for name, parameter in model.named_parameters():
        full = gradient_to_full_tensor(parameter)
        torch.testing.assert_close(full, expected_grads[name], msg=name)
        # Doubling changes every row, so a row copied to the wrong place would show.
        doubled = full * 2
        copy_full_tensor_to_gradient(parameter, doubled)
        torch.testing.assert_close(gradient_to_full_tensor(parameter), doubled, msg=name)


def test_hsdp_gradient_round_trip(distributed_setup):
    """HSDP finalized gradients gather to the dense gradient, and a full gradient copies back.

    The outer reduction gives the optimizer-layout gradient a buffer of its own.
    """
    world_size = distributed_setup.world_size
    device = distributed_setup.device
    if world_size < 4 or world_size % 2 != 0:
        pytest.skip("This test requires an even number of at least 4 ranks for a 2-D DP mesh.")
    mesh = init_device_mesh(device.type, (2, world_size // 2))
    model = nn.Linear(6, 10).to(device)
    # Every rank draws the same data, so the averaged gradient equals the dense one.
    torch.manual_seed(1234)
    inputs = torch.randn(4, 6, device=device)
    output_grad = torch.randn(4, 10, device=device)
    # The loss is linear in the output, so the gradients do not depend on the weights.
    expected_grads = {"weight": output_grad.T @ inputs, "bias": output_grad.sum(dim=0)}

    with fully_shard_context(FsdpContext(device=device)) as context:
        fully_shard(model, mesh=mesh, placements=_HSDP_PLACEMENTS)
    with context.finalize_gradients(mode=GradientFinalizationMode.REDUCE_OUTER):
        (model(inputs) * output_grad).sum().backward()
    context.finish_grad_sync()

    for name, parameter in model.named_parameters():
        full = gradient_to_full_tensor(parameter)
        torch.testing.assert_close(full, expected_grads[name], msg=name)
        # Doubling changes every row, so a row copied to the wrong place would show.
        doubled = full * 2
        copy_full_tensor_to_gradient(parameter, doubled)
        torch.testing.assert_close(gradient_to_full_tensor(parameter), doubled, msg=name)
