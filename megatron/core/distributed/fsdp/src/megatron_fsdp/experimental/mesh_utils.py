# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""DeviceMesh helpers for experimental Megatron-FSDP."""

import functools
import math

from torch.distributed import DeviceMesh
from torch.distributed.tensor import Shard
from torch.distributed.tensor.placement_types import Placement

MeshAxis = int | str


def mesh_axis_index(mesh: DeviceMesh, axis: MeshAxis) -> int:
    """Resolve an integer or named axis to a nonnegative mesh dimension index."""
    if isinstance(axis, int):
        axis_index = axis
        if axis_index < 0:
            axis_index += mesh.ndim
        if axis_index < 0 or axis_index >= mesh.ndim:
            raise ValueError(f"Mesh axis {axis} is out of bounds for mesh ndim {mesh.ndim}.")
        return axis_index

    dim_names = mesh.mesh_dim_names
    if dim_names is None or axis not in dim_names:
        raise ValueError(f"Mesh axis {axis!r} is not present in mesh dim names {dim_names}.")
    return dim_names.index(axis)


@functools.cache
def _barrier_channels(mesh_shape: tuple[int, ...]) -> tuple[int, ...]:
    """Assign each mesh axis a symmetric-memory barrier channel with disjoint signal slots.

    All process groups that rendezvous on the same symmetric-memory buffer share one
    signal pad (an array of uint32 flags). PyTorch's ``barrier(channel=c)`` over a group
    of size ``w`` uses slots ``[w * c, w * c + w)`` of that pad. Each axis gets a
    channel whose slot range does not overlap earlier axes (e.g. ``(2, 1, 2)`` ->
    channels ``(0, 2, 2)``, slots ``[0, 2)``, ``[2, 3)``, ``[4, 6)``).
    """
    channels, next_available_slot = [], 0
    for dim_size in mesh_shape:
        # To make sure channel * dim_size >= next_available_slot
        channel = math.ceil(next_available_slot / dim_size)
        channels.append(channel)
        next_available_slot = channel * dim_size + dim_size
    return tuple(channels)


def barrier_channel(mesh: DeviceMesh, axis: int) -> int:
    """Symmetric-memory barrier channel of ``axis``; see ``_barrier_channels``."""
    return _barrier_channels(tuple(mesh.shape))[mesh_axis_index(mesh, axis)]


def get_shard_ranks(mesh: DeviceMesh, placements: tuple[Placement, ...]) -> list[int]:
    """Return the global ranks that shard a buffer on ``mesh`` together with this rank.

    Take every rank along the sharded mesh axes and only this rank's position along the
    replicated ones: HSDP gives this rank's replica, HFSDP the whole mesh.
    """
    coordinate = mesh.get_coordinate()
    index = []
    for axis, placement in enumerate(placements):
        if isinstance(placement, Shard):
            index.append(slice(None))  # Every rank along a sharded axis holds a piece.
        else:
            index.append(coordinate[axis])  # Stay in this rank's replica.
    return mesh.mesh[tuple(index)].flatten().tolist()
