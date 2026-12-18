# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Gathering Megatron-FSDP v2 sharded parameters into full tensors.

``uneven_dtensor_to_full_tensor`` must recover each parameter exactly, whatever packing, padding,
and mesh shape its group uses, including on ranks that hold none of it.
"""

import pytest
import torch
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Partial, Replicate, Shard

from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental import (
    FsdpContext,
    Placements,
    ShardLayout,
    fully_shard,
    fully_shard_context,
    uneven_dtensor_to_full_tensor,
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


def _assert_full_parameters_equal(model: nn.Module, expected: dict[str, torch.Tensor]) -> None:
    """Assert every sharded parameter of ``model`` gathers to exactly ``expected[name]``."""
    for name, parameter in model.named_parameters():
        assert isinstance(parameter, DTensor), name
        full = uneven_dtensor_to_full_tensor(parameter)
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
        fully_shard(
            model,
            mesh=mesh,
            placements=Placements(
                dp_axes=[0], parameter=[Shard(0)], gradient=[Shard(0)], optimizer=[Shard(0)]
            ),
            shard_layout=shard_layout,
        )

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
        fully_shard(
            model,
            mesh=mesh,
            placements=Placements(
                dp_axes=[0],
                parameter=[Replicate()],
                gradient=[Partial("avg")],
                optimizer=[Shard(0)],
            ),
        )

    _assert_full_parameters_equal(model, expected)


def test_no_shard(distributed_setup):
    """Replicated optimizer weights need no gather."""
    device = distributed_setup.device
    mesh = init_device_mesh(device.type, (distributed_setup.world_size,))
    torch.manual_seed(1234)
    model = _Model().to(device)
    expected = {name: p.detach().clone() for name, p in model.named_parameters()}

    with fully_shard_context(FsdpContext(device=device)):
        fully_shard(
            model,
            mesh=mesh,
            placements=Placements(
                dp_axes=[0],
                parameter=[Replicate()],
                gradient=[Partial("avg")],
                optimizer=[Replicate()],
            ),
        )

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
        fully_shard(
            model,
            mesh=mesh,
            placements=Placements(
                dp_axes=[0],
                parameter=[TensorAtomic()],
                gradient=[TensorAtomic()],
                optimizer=[TensorAtomic()],
            ),
        )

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
        fully_shard(
            model,
            mesh=mesh,
            placements=Placements(
                dp_axes=[0, 1],
                parameter=[Replicate(), Shard(0)],
                gradient=[Partial("avg"), Shard(0)],
                optimizer=[Replicate(), Shard(0)],
            ),
        )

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
        fully_shard(
            model,
            mesh=mesh,
            placements=Placements(
                dp_axes=[0, 1],
                parameter=[Replicate(), Shard(0)],
                gradient=[Partial("avg"), Shard(0)],
                optimizer=[Shard(0), Shard(0)],
            ),
            shard_layout=shard_layout,
        )

    _assert_full_parameters_equal(model, expected)


def test_rejects_tensors_not_sharded_by_megatron_fsdp(distributed_setup):
    device = distributed_setup.device
    mesh = init_device_mesh(device.type, (distributed_setup.world_size,))

    with pytest.raises(TypeError, match="must be a DTensor"):
        uneven_dtensor_to_full_tensor(torch.ones(2, device=device))

    plain = DTensor.from_local(torch.ones(2, device=device), mesh, [Replicate()])
    with pytest.raises(TypeError, match="owned by Megatron-FSDP"):
        uneven_dtensor_to_full_tensor(plain)
