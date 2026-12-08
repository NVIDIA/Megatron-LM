# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Gathering Megatron-FSDP v2 sharded parameters into full tensors.

``uneven_dtensor_to_full_tensor`` must recover each parameter exactly, whatever packing, padding,
and mesh shape its group uses, including on ranks that hold none of it.
"""

from collections.abc import Callable

import pytest
import torch
from torch import nn
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh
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


def _one_d_mesh(world_size: int, device: torch.device) -> DeviceMesh:
    return init_device_mesh(device.type, (world_size,))


def _two_d_mesh(world_size: int, device: torch.device) -> DeviceMesh:
    if world_size < 4 or world_size % 2 != 0:
        pytest.skip("This case requires an even number of at least 4 ranks for a 2-D DP mesh.")
    return init_device_mesh(device.type, (2, world_size // 2))


_CASES = {
    # Sharded parameters wrap the optimizer weights, so their placement is what is gathered.
    "no_shard": (
        _one_d_mesh,
        Placements(
            dp_axes=[0], parameter=[Replicate()], gradient=[Partial("avg")], optimizer=[Replicate()]
        ),
    ),
    "zero1": (
        _one_d_mesh,
        Placements(
            dp_axes=[0], parameter=[Replicate()], gradient=[Partial("avg")], optimizer=[Shard(0)]
        ),
    ),
    "zero3": (
        _one_d_mesh,
        Placements(dp_axes=[0], parameter=[Shard(0)], gradient=[Shard(0)], optimizer=[Shard(0)]),
    ),
    "tensor_atomic": (
        _one_d_mesh,
        Placements(
            dp_axes=[0],
            parameter=[TensorAtomic()],
            gradient=[TensorAtomic()],
            optimizer=[TensorAtomic()],
        ),
    ),
    "hsdp": (
        _two_d_mesh,
        Placements(
            dp_axes=[0, 1],
            parameter=[Replicate(), Shard(0)],
            gradient=[Partial("avg"), Shard(0)],
            optimizer=[Replicate(), Shard(0)],
        ),
    ),
    "hfsdp": (
        _two_d_mesh,
        Placements(
            dp_axes=[0, 1],
            parameter=[Replicate(), Shard(0)],
            gradient=[Partial("avg"), Shard(0)],
            optimizer=[Shard(0), Shard(0)],
        ),
    ),
}


@pytest.mark.parametrize("case", list(_CASES))
@pytest.mark.parametrize(
    "shard_layout", [ShardLayout.PADDED, ShardLayout.UNPADDED], ids=["padded", "unpadded"]
)
def test_gathers_full_parameters(distributed_setup, case, shard_layout):
    """Every sharded parameter gathers to its original value, and reflects in-place updates."""
    world_size = distributed_setup.world_size
    device = distributed_setup.device
    mesh_factory: Callable[[int, torch.device], DeviceMesh]
    mesh_factory, placements = _CASES[case]
    if case == "tensor_atomic" and shard_layout is ShardLayout.UNPADDED:
        pytest.skip("TensorAtomic assigns whole tensors to owners and ignores the shard layout.")
    mesh = mesh_factory(world_size, device)

    torch.manual_seed(1234)
    model = _Model().to(device)
    expected = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}
    parameter_to_owner = (
        {parameter: i % world_size for i, parameter in enumerate(model.parameters())}
        if case == "tensor_atomic"
        else None
    )
    with fully_shard_context(FsdpContext(device=device, parameter_to_owner=parameter_to_owner)):
        fully_shard(model, mesh=mesh, placements=placements, shard_layout=shard_layout)

    def assert_gathered(expected: dict[str, torch.Tensor]) -> None:
        for name, parameter in model.named_parameters():
            assert isinstance(parameter, DTensor), name
            full = uneven_dtensor_to_full_tensor(parameter)
            torch.testing.assert_close(full, expected[name], rtol=0, atol=0, msg=name)

    assert_gathered(expected)

    # An optimizer updates the sharded parameters in place; the gather must see the update.
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.to_local().add_(1.0)
    assert_gathered({name: tensor + 1.0 for name, tensor in expected.items()})


def test_rejects_tensors_not_sharded_by_megatron_fsdp(distributed_setup):
    device = distributed_setup.device
    mesh = _one_d_mesh(distributed_setup.world_size, device)

    with pytest.raises(TypeError, match="must be a DTensor"):
        uneven_dtensor_to_full_tensor(torch.ones(2, device=device))

    plain = DTensor.from_local(torch.ones(2, device=device), mesh, [Replicate()])
    with pytest.raises(TypeError, match="owned by Megatron-FSDP"):
        uneven_dtensor_to_full_tensor(plain)
