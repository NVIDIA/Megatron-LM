# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Unit tests for Megatron-FSDP DBuffer."""

import contextlib
import math
from collections.abc import Iterable

import pytest
import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import Partial, Replicate, Shard

from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental import (
    layout_builder,
    symm_mem_utils,
)
from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental.dbuffer import DBuffer
from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental.placement import (
    BlockAtomic,
    RowAtomic,
    ShardLayout,
    TensorAtomic,
)
from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental.range import Range


def _row_atomic_layout(tensors, mesh, shard_layout, *, block_size=1):
    return layout_builder.build_row_atomic_layout(
        (tensor.shape for tensor in tensors),
        dp_size=mesh.size(),
        block_size=block_size,
        shard_layout=shard_layout,
    )


def _assert_layout_matches_shard_layout(layout, tensors, shard_layout) -> None:
    """Both layouts align tensor starts. Only padded layouts require equal segments."""
    assert all(offset % layout_builder.TENSOR_ALIGNMENT == 0 for offset in layout.tensor_to_offset)
    if shard_layout is ShardLayout.PADDED:
        assert layout.has_equal_shard_sizes
    else:
        assert layout.size == layout.tensor_to_offset[-1] + tensors[-1].numel()


def _same_tensors_on_all_ranks(device: torch.device) -> list[torch.Tensor]:
    return [
        torch.arange(21, dtype=torch.float32, device=device).reshape(7, 3),
        torch.arange(10, dtype=torch.float32, device=device).reshape(2, 5) + 100,
        torch.arange(7, dtype=torch.float32, device=device) + 200,
    ]


def _init_symmetric_memory(distributed_setup, mesh, symmetric_memory: bool = True) -> None:
    """Prepare ``mesh`` for symmetric-memory DBuffers; call right after creating it."""
    if not symmetric_memory:
        return
    if distributed_setup.device.type != "cuda":
        pytest.skip("Symmetric memory requires CUDA.")
    # Symmetric-memory rendezvous requires an initialized NCCL communicator on each axis.
    for axis in range(mesh.ndim):
        dist.barrier(group=mesh.get_group(axis), device_ids=[distributed_setup.device.index])


def _allocation_context(distributed_setup, mesh, symmetric_memory: bool):
    """Allocate DBuffers in the symmetric-memory pool, or as regular tensors."""
    if not symmetric_memory:
        return contextlib.nullcontext()
    return torch.cuda.use_mem_pool(symm_mem.get_mem_pool(distributed_setup.device))


def _assert_dbuffer_local_tensors_close(buffer: DBuffer, expected: Iterable[torch.Tensor]) -> None:
    for index, tensor in enumerate(expected):
        torch.testing.assert_close(buffer.get_tensor_view(index), tensor)


@pytest.mark.parametrize(
    "shard_layout", [ShardLayout.PADDED, ShardLayout.UNPADDED], ids=["padded", "unpadded"]
)
def test_block_atomic_layout_keeps_bf16_blocks_on_one_rank(distributed_setup, shard_layout):
    """BlockAtomic keeps every local tensor shard aligned to its configured row block."""
    if distributed_setup.world_size < 2:
        pytest.skip("Requires at least 2 ranks.")

    mesh = init_device_mesh(distributed_setup.device.type, (2,))
    if mesh.get_coordinate() is None:
        pytest.skip("Rank is outside the 2-rank BlockAtomic test mesh.")
    tensors = [
        torch.arange(24, dtype=torch.bfloat16, device=distributed_setup.device).reshape(4, 6),
        torch.arange(32, dtype=torch.bfloat16, device=distributed_setup.device).reshape(8, 4),
    ]
    layout = _row_atomic_layout(tensors, mesh, shard_layout, block_size=2)
    _assert_layout_matches_shard_layout(layout, tensors, shard_layout)
    block_atomic = DBuffer.distribute_tensors(tensors, mesh, [BlockAtomic(2)], layout=layout)

    assert all(block_atomic.get_tensor_view(index).shape[0] % 2 == 0 for index in range(2))


def test_compute_layout_fills_lcm_padding_gaps(distributed_setup):
    """LCM packing fills row-aligned padding gaps on a 5-rank mesh using RowAtomic."""
    if distributed_setup.world_size < 5:
        pytest.skip("LCM padding-gap layout test requires at least 5 ranks.")

    # P0-P4 are zero-based logical tensor names matching tensor indices.
    shapes = [(2, 96), (4, 64), (4, 64), (1, 32), (1, 96)]

    mesh = init_device_mesh(distributed_setup.device.type, (5,))
    if mesh.get_coordinate() is None:
        pytest.skip("Rank is outside the 5-rank DBuffer mesh.")

    buffer = DBuffer.empty(
        mesh=mesh,
        placements=[RowAtomic()],
        tensor_shapes=shapes,
        dtype=torch.float32,
        device=distributed_setup.device,
    )
    layout = buffer.layout
    expected_rows_by_rank = [
        (2, 0, 0, 0, 0),
        (0, 3, 0, 0, 0),
        (0, 1, 1, 1, 0),
        (0, 0, 3, 0, 0),
        (0, 0, 0, 0, 1),
    ]

    assert layout.tensor_shapes == tuple(shapes)
    assert layout.tensor_to_offset == (0, 192, 512, 448, 768)
    assert layout.size == 960
    for index, rows in enumerate(expected_rows_by_rank[mesh.get_local_rank(0)]):
        assert buffer.get_tensor_view(index).shape == (rows, shapes[index][1])
        assert buffer.get_dtensor(index).shape == shapes[index]
    assert layout.has_equal_shard_sizes
    assert layout.dp_size == 5
    assert layout.rank_to_offset == (0, 192, 384, 576, 768)


def test_constructor_allocates_local_buffer(distributed_setup):
    """DBuffer allocates local storage from shape, mesh, placement, dtype, and device."""
    mesh = init_device_mesh(distributed_setup.device.type, (distributed_setup.world_size,))
    tensor_shapes = [torch.Size((7, 3)), torch.Size((2, 5)), torch.Size((7,))]
    mesh_size = mesh.size()

    replicated_buffer = DBuffer.empty(
        mesh=mesh,
        placements=[Replicate()],
        tensor_shapes=tensor_shapes,
        dtype=torch.float32,
        device=distributed_setup.device,
    )
    sharded_buffer = DBuffer.empty(
        mesh=mesh,
        placements=[RowAtomic()],
        tensor_shapes=tensor_shapes,
        dtype=torch.float32,
        device=distributed_setup.device,
    )

    assert replicated_buffer.layout == sharded_buffer.layout
    assert replicated_buffer.layout.tensor_shapes == tuple(tensor_shapes)
    assert replicated_buffer.offset == 0
    expected_sharded_local_numel = replicated_buffer.layout.size // distributed_setup.world_size
    assert sharded_buffer.offset == distributed_setup.rank * expected_sharded_local_numel
    assert replicated_buffer.local_buffer.numel() == replicated_buffer.layout.size
    assert (
        sharded_buffer.local_buffer.numel()
        == replicated_buffer.layout.size // distributed_setup.world_size
    )
    assert sharded_buffer.layout.size % (15 * mesh_size) == 0
    assert replicated_buffer.dtype == torch.float32
    assert sharded_buffer.local_buffer.device == distributed_setup.device


def test_cast_to_same_dtype_returns_self(distributed_setup):
    """DBuffer.cast returns self when the dtype already matches."""
    mesh = init_device_mesh(distributed_setup.device.type, (distributed_setup.world_size,))
    tensors = _same_tensors_on_all_ranks(distributed_setup.device)
    buffer = DBuffer.distribute_tensors(tensors, mesh, [Replicate()])

    assert buffer.cast(torch.float32) is buffer


def test_cast_preserves_layout_and_casts_values(distributed_setup):
    """DBuffer.cast preserves layout metadata and casts local values."""
    mesh = init_device_mesh(distributed_setup.device.type, (distributed_setup.world_size,))
    tensors = _same_tensors_on_all_ranks(distributed_setup.device)
    buffer = DBuffer.distribute_tensors(tensors, mesh, [Replicate()])

    cast_buffer = buffer.cast(torch.bfloat16)

    assert cast_buffer is not buffer
    assert cast_buffer.mesh == buffer.mesh
    assert cast_buffer.placements == buffer.placements
    assert cast_buffer.layout == buffer.layout
    assert cast_buffer.device == buffer.device
    assert cast_buffer.dtype is torch.bfloat16
    _assert_dbuffer_local_tensors_close(
        cast_buffer, [tensor.to(dtype=torch.bfloat16) for tensor in tensors]
    )


def test_cast_with_out_reuses_destination_and_casts_values(distributed_setup):
    """DBuffer.cast writes casted values into an existing destination buffer."""
    mesh = init_device_mesh(distributed_setup.device.type, (distributed_setup.world_size,))
    tensors = _same_tensors_on_all_ranks(distributed_setup.device)
    buffer = DBuffer.distribute_tensors(tensors, mesh, [Replicate()])
    destination = DBuffer.empty(
        mesh=mesh,
        placements=[Replicate()],
        tensor_shapes=buffer.layout.tensor_shapes,
        dtype=torch.bfloat16,
        device=distributed_setup.device,
    )
    destination_data_ptr = destination.local_buffer.data_ptr()

    result = buffer.cast(torch.bfloat16, out=destination)

    assert result is destination
    assert destination.local_buffer.data_ptr() == destination_data_ptr
    _assert_dbuffer_local_tensors_close(
        destination, [tensor.to(dtype=torch.bfloat16) for tensor in tensors]
    )


def test_release_and_reallocate_storage_preserves_buffer_views(distributed_setup):
    """DBuffer storage can be released and reallocated without replacing existing views."""
    mesh = init_device_mesh(distributed_setup.device.type, (distributed_setup.world_size,))
    buffer = DBuffer.empty(
        mesh=mesh,
        placements=[Replicate()],
        tensor_shapes=[torch.Size((4, 4))],
        dtype=torch.float32,
        device=distributed_setup.device,
    )
    tensor_view = buffer.get_tensor_view(0)

    buffer.release_storage()
    assert buffer.local_buffer.untyped_storage().nbytes() == 0

    buffer.reallocate_storage()
    assert (
        buffer.local_buffer.untyped_storage().nbytes()
        == buffer.local_buffer.numel() * buffer.local_buffer.element_size()
    )
    buffer.local_buffer.fill_(7.0)
    torch.testing.assert_close(tensor_view, torch.full_like(tensor_view, 7.0))


def test_is_alias_of(distributed_setup):
    """Views share storage identity even after release; independent buffers never alias."""
    mesh = init_device_mesh(distributed_setup.device.type, (distributed_setup.world_size,))
    buffer = DBuffer.empty(
        mesh=mesh,
        placements=[Replicate()],
        tensor_shapes=[torch.Size((4, 4))],
        dtype=torch.float32,
        device=distributed_setup.device,
    )
    view = buffer.view([RowAtomic()])
    separate = DBuffer(mesh, buffer.placements, buffer.layout, buffer.dtype, buffer.device)

    assert buffer.is_alias_of(view)
    assert view.is_alias_of(buffer)
    assert not buffer.is_alias_of(separate)

    buffer.release_storage()
    separate.release_storage()
    # Both data pointers are now null, but the underlying storage identities differ.
    assert buffer.is_alias_of(view)
    assert not buffer.is_alias_of(separate)

    buffer.reallocate_storage()
    assert buffer.is_alias_of(view)
    assert not buffer.is_alias_of(separate)


@pytest.mark.parametrize("mesh_axis", ["dp", "local"])
def test_can_redistribute_locally(distributed_setup, mesh_axis):
    """Replication can be sliced locally; gathering shards requires a singleton mesh."""
    mesh = init_device_mesh(
        distributed_setup.device.type,
        (distributed_setup.world_size, 1),
        mesh_dim_names=("dp", "local"),
    )[mesh_axis]
    buffer = DBuffer.empty(
        mesh=mesh,
        placements=[Replicate()],
        tensor_shapes=[torch.Size((4, 4))],
        dtype=torch.float32,
        device=distributed_setup.device,
    )
    view = buffer.view([RowAtomic()])

    assert buffer.can_redistribute_locally([Replicate()])
    assert buffer.can_redistribute_locally([RowAtomic()])
    assert view.can_redistribute_locally([RowAtomic()])
    assert view.can_redistribute_locally([Replicate()]) == (mesh.size() == 1)


def test_is_allocated_follows_storage_release(distributed_setup):
    """is_allocated tracks release and reallocation; empty local buffers count as allocated."""
    if distributed_setup.world_size < 2:
        pytest.skip("An empty local buffer requires at least two ranks.")

    mesh = init_device_mesh(distributed_setup.device.type, (distributed_setup.world_size,))
    # Rank 0 owns the only tensor, so every other rank has an empty local buffer.
    buffer = DBuffer(
        mesh=mesh,
        placements=[TensorAtomic()],
        layout=layout_builder.build_for_tensor_atomic(
            [torch.Size((4, 4))], dp_size=mesh.size(), tensor_owners=(0,)
        ),
        dtype=torch.float32,
        device=distributed_setup.device,
    )
    is_empty = mesh.get_local_rank() != 0
    assert (buffer.local_buffer.numel() == 0) == is_empty
    assert buffer.is_allocated

    buffer.release_storage()
    # An empty local buffer has no storage to release.
    assert buffer.is_allocated == is_empty

    buffer.reallocate_storage()
    assert buffer.is_allocated


def test_from_local_reuses_required_local_buffer(distributed_setup):
    """DBuffer.from_local reuses caller-provided local storage without allocation."""
    mesh = init_device_mesh(distributed_setup.device.type, (distributed_setup.world_size,))
    tensors = _same_tensors_on_all_ranks(distributed_setup.device)
    replicated_buffer = DBuffer.distribute_tensors(tensors, mesh, [Replicate()])
    local_numel = replicated_buffer.layout.size // distributed_setup.world_size
    offset = distributed_setup.rank * local_numel
    local_buffer = replicated_buffer.local_buffer.narrow(0, offset, local_numel)

    sharded_buffer = DBuffer.from_local(local_buffer, mesh, [RowAtomic()], replicated_buffer.layout)

    assert sharded_buffer.placements == (RowAtomic(),)
    assert sharded_buffer.layout == replicated_buffer.layout
    assert sharded_buffer.offset == offset
    assert sharded_buffer.local_buffer.data_ptr() == local_buffer.data_ptr()
    _assert_dbuffer_local_tensors_close(sharded_buffer.allgather(0), tensors)


def test_view_rejects_non_aliasing_placement_change(distributed_setup):
    """A view rejects placement changes that need communication."""
    if distributed_setup.world_size < 2:
        pytest.skip("DBuffer view test requires at least 2 ranks.")

    mesh = init_device_mesh(distributed_setup.device.type, (distributed_setup.world_size,))
    buffer = DBuffer.distribute_tensors(
        _same_tensors_on_all_ranks(distributed_setup.device), mesh, [RowAtomic()]
    )

    with pytest.raises(ValueError, match="DBuffer.view"):
        buffer.view([Replicate()])


def test_replicate_get_tensor_view_and_dtensor(distributed_setup):
    """Replicated DBuffer returns full local tensors and replicated DTensors."""
    mesh = init_device_mesh(distributed_setup.device.type, (distributed_setup.world_size,))
    tensors = _same_tensors_on_all_ranks(distributed_setup.device)

    buffer = DBuffer.distribute_tensors(tensors, mesh, [Replicate()])

    _assert_dbuffer_local_tensors_close(buffer, tensors)
    dtensor = buffer.get_dtensor(0)
    torch.testing.assert_close(dtensor.to_local(), tensors[0], rtol=0, atol=0)
    assert all(
        buffer.get_owned_rows(index) == Range(0, tensor.size(0))
        for index, tensor in enumerate(tensors)
    )


def test_distribute_tensors_moves_inputs_to_mesh_device(distributed_setup):
    """distribute_tensors moves full input tensors to the mesh device type."""
    mesh = init_device_mesh(distributed_setup.device.type, (distributed_setup.world_size,))
    tensors = _same_tensors_on_all_ranks(torch.device("cpu"))

    buffer = DBuffer.distribute_tensors(tensors, mesh, [Replicate()])

    assert buffer.local_buffer.device == distributed_setup.device
    _assert_dbuffer_local_tensors_close(
        buffer, [tensor.to(distributed_setup.device) for tensor in tensors]
    )


def test_distribute_tensors_rejects_layout_with_wrong_tensor_order(distributed_setup):
    """A supplied layout must describe tensors in the same logical order as the input."""
    mesh = init_device_mesh(distributed_setup.device.type, (distributed_setup.world_size,))
    tensors = _same_tensors_on_all_ranks(distributed_setup.device)
    layout = layout_builder.build_for_row_atomic(
        (tensor.shape for tensor in reversed(tensors)), dp_size=mesh.size()
    )
    with pytest.raises(ValueError, match="Layout tensor shapes must match"):
        DBuffer.distribute_tensors(tensors, mesh, [Replicate()], layout=layout)


def test_distribute_tensors_detaches_and_contiguizes_inputs(distributed_setup):
    """distribute_tensors treats input tensors as detached contiguous values."""
    mesh = init_device_mesh(distributed_setup.device.type, (distributed_setup.world_size,))
    parameter = torch.nn.Parameter(
        torch.arange(12, dtype=torch.float32, device=distributed_setup.device).view(3, 4).t()
    )

    buffer = DBuffer.distribute_tensors([parameter], mesh, [Replicate()])

    assert not parameter.is_contiguous()
    assert buffer.get_tensor_view(0).is_contiguous()
    assert not buffer.local_buffer.requires_grad
    torch.testing.assert_close(
        buffer.get_tensor_view(0), parameter.detach().contiguous(), rtol=0, atol=0
    )


@pytest.mark.parametrize(
    "shard_layout", [ShardLayout.PADDED, ShardLayout.UNPADDED], ids=["padded", "unpadded"]
)
def test_sharded_allgather_round_trip(distributed_setup, shard_layout):
    """Sharded buffers round-trip through all-gather as contiguous tensor fragments."""
    mesh = init_device_mesh(distributed_setup.device.type, (distributed_setup.world_size,))
    tensors = _same_tensors_on_all_ranks(distributed_setup.device)
    layout = _row_atomic_layout(tensors, mesh, shard_layout)
    _assert_layout_matches_shard_layout(layout, tensors, shard_layout)

    sharded_buffer = DBuffer.distribute_tensors(tensors, mesh, [RowAtomic()], layout=layout)
    assert sharded_buffer.local_buffer.numel() == layout.rank_size(mesh.get_local_rank())
    for index, tensor in enumerate(tensors):
        local_tensor = sharded_buffer.get_tensor_view(index)
        assert local_tensor.shape[1:] == tensor.shape[1:]
        assert local_tensor.is_contiguous()

    replicated_buffer = sharded_buffer.allgather(0)

    assert replicated_buffer.layout == layout
    assert replicated_buffer.local_buffer.numel() == layout.size
    _assert_dbuffer_local_tensors_close(replicated_buffer, tensors)


@pytest.mark.parametrize("symmetric_memory", [False, True], ids=["regular", "symmetric"])
@pytest.mark.parametrize(
    "shard_layout", [ShardLayout.PADDED, ShardLayout.UNPADDED], ids=["padded", "unpadded"]
)
def test_sharded_allgather_into_existing_buffer(distributed_setup, shard_layout, symmetric_memory):
    """Sharded buffers can all-gather directly into a preallocated replicated buffer."""
    mesh = init_device_mesh(distributed_setup.device.type, (distributed_setup.world_size,))
    _init_symmetric_memory(distributed_setup, mesh, symmetric_memory)
    tensors = _same_tensors_on_all_ranks(distributed_setup.device)
    with _allocation_context(distributed_setup, mesh, symmetric_memory):
        sharded_buffer = DBuffer.distribute_tensors(
            tensors, mesh, [RowAtomic()], layout=_row_atomic_layout(tensors, mesh, shard_layout)
        )
        destination = DBuffer.empty(
            mesh=mesh,
            placements=[Replicate()],
            tensor_shapes=sharded_buffer.layout.tensor_shapes,
            dtype=sharded_buffer.dtype,
            device=sharded_buffer.local_buffer.device,
            shard_layout=shard_layout,
        )
    assert destination.is_symmetric_memory == symmetric_memory
    destination_data_ptr = destination.local_buffer.data_ptr()

    result = sharded_buffer.allgather(0, out=destination)

    assert result is destination
    assert destination.local_buffer.data_ptr() == destination_data_ptr
    _assert_dbuffer_local_tensors_close(destination, tensors)


@pytest.mark.parametrize(
    "shard_layout", [ShardLayout.PADDED, ShardLayout.UNPADDED], ids=["padded", "unpadded"]
)
def test_replicate_view_round_trip(distributed_setup, shard_layout):
    """Replicated buffers view sharded local storage and all-gather back."""
    mesh = init_device_mesh(distributed_setup.device.type, (distributed_setup.world_size,))
    tensors = _same_tensors_on_all_ranks(distributed_setup.device)

    replicated_buffer = DBuffer.distribute_tensors(
        tensors, mesh, [Replicate()], layout=_row_atomic_layout(tensors, mesh, shard_layout)
    )
    sharded_buffer = replicated_buffer.view([RowAtomic()])
    redistribute_destination = DBuffer.empty(
        mesh=mesh,
        placements=[RowAtomic()],
        tensor_shapes=replicated_buffer.layout.tensor_shapes,
        dtype=replicated_buffer.dtype,
        device=replicated_buffer.local_buffer.device,
        shard_layout=shard_layout,
    )
    redistributed_sharded_buffer = replicated_buffer.redistribute(
        [RowAtomic()], out=redistribute_destination
    )

    assert sharded_buffer.placements == (RowAtomic(),)
    assert redistributed_sharded_buffer is redistribute_destination
    assert redistributed_sharded_buffer.placements == (RowAtomic(),)
    assert sharded_buffer.offset == replicated_buffer.layout.rank_to_offset[distributed_setup.rank]
    assert (
        sharded_buffer.local_buffer.untyped_storage()
        is replicated_buffer.local_buffer.untyped_storage()
    )
    # This compares the whole buffer, including uninitialized padding that may
    # contain NaNs. Matching NaNs copied from that padding must compare equal.
    torch.testing.assert_close(
        sharded_buffer.local_buffer,
        redistributed_sharded_buffer.local_buffer,
        rtol=0,
        atol=0,
        equal_nan=True,
    )
    _assert_dbuffer_local_tensors_close(sharded_buffer.allgather(0), tensors)


def test_partial_allreduce(distributed_setup):
    """Partial buffers all-reduce into replicated buffers."""
    mesh = init_device_mesh(distributed_setup.device.type, (distributed_setup.world_size,))
    rank_scale = float(distributed_setup.rank + 1)
    tensors = [
        torch.full((5, 3), rank_scale, dtype=torch.float32, device=distributed_setup.device),
        torch.full((4,), rank_scale * 10, dtype=torch.float32, device=distributed_setup.device),
    ]
    partial_buffer = DBuffer.distribute_tensors(tensors, mesh, [Partial()])

    replicated_buffer = partial_buffer.view([Replicate()])
    partial_buffer.allreduce(0, out=replicated_buffer)

    scale_sum = float(distributed_setup.world_size * (distributed_setup.world_size + 1) // 2)
    expected = [
        torch.full((5, 3), scale_sum, dtype=torch.float32, device=distributed_setup.device),
        torch.full((4,), scale_sum * 10, dtype=torch.float32, device=distributed_setup.device),
    ]
    assert replicated_buffer.local_buffer.data_ptr() == partial_buffer.local_buffer.data_ptr()
    _assert_dbuffer_local_tensors_close(replicated_buffer, expected)


def test_partial_allreduce_average(distributed_setup):
    """Partial buffers can all-reduce with AVG."""
    mesh = init_device_mesh(distributed_setup.device.type, (distributed_setup.world_size,))
    rank_scale = float(distributed_setup.rank + 1)
    tensors = [
        torch.full((5, 3), rank_scale, dtype=torch.float32, device=distributed_setup.device),
        torch.full((4,), rank_scale * 10, dtype=torch.float32, device=distributed_setup.device),
    ]
    partial_buffer = DBuffer.distribute_tensors(tensors, mesh, [Partial("avg")])

    destination = DBuffer.empty(
        mesh=mesh,
        placements=[Replicate()],
        tensor_shapes=partial_buffer.layout.tensor_shapes,
        dtype=partial_buffer.dtype,
        device=partial_buffer.local_buffer.device,
    )
    replicated_buffer = partial_buffer.allreduce(0, out=destination)

    assert replicated_buffer is destination
    scale_average = float(distributed_setup.world_size + 1) / 2.0
    expected = [
        torch.full((5, 3), scale_average, dtype=torch.float32, device=distributed_setup.device),
        torch.full((4,), scale_average * 10, dtype=torch.float32, device=distributed_setup.device),
    ]
    _assert_dbuffer_local_tensors_close(replicated_buffer, expected)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
@pytest.mark.parametrize("symmetric_memory", [False, True], ids=["regular", "symmetric"])
@pytest.mark.parametrize(
    "shard_layout", [ShardLayout.PADDED, ShardLayout.UNPADDED], ids=["padded", "unpadded"]
)
def test_partial_reduce_scatter_to_row_atomic(
    distributed_setup, shard_layout, symmetric_memory, dtype
):
    """Partial buffers reduce-scatter in place into sharded buffers."""
    mesh = init_device_mesh(distributed_setup.device.type, (distributed_setup.world_size,))
    _init_symmetric_memory(distributed_setup, mesh, symmetric_memory)
    rank_scale = float(distributed_setup.rank + 1)
    # Small integers keep every partial sum exact in bf16 too.
    tensors = [
        torch.full((5, 3), rank_scale, dtype=dtype, device=distributed_setup.device),
        torch.full((4,), rank_scale * 10, dtype=dtype, device=distributed_setup.device),
    ]
    layout = _row_atomic_layout(tensors, mesh, shard_layout)
    _assert_layout_matches_shard_layout(layout, tensors, shard_layout)
    with _allocation_context(distributed_setup, mesh, symmetric_memory):
        partial_buffer = DBuffer.distribute_tensors(tensors, mesh, [Partial()], layout=layout)
    assert partial_buffer.is_symmetric_memory == symmetric_memory

    destination = partial_buffer.view([RowAtomic()])
    sharded_buffer = partial_buffer.reduce_scatter(0, RowAtomic(), out=destination)
    replicated_buffer = sharded_buffer.allgather(0)

    assert sharded_buffer is destination
    assert sharded_buffer.placements == (RowAtomic(),)
    assert sharded_buffer.layout == layout
    assert sharded_buffer.local_buffer.numel() == layout.rank_size(mesh.get_local_rank())
    assert (
        sharded_buffer.local_buffer.untyped_storage()
        is partial_buffer.local_buffer.untyped_storage()
    )
    assert replicated_buffer.layout == layout
    scale_sum = float(distributed_setup.world_size * (distributed_setup.world_size + 1) // 2)
    expected_tensors = [
        torch.full((5, 3), scale_sum, dtype=dtype, device=distributed_setup.device),
        torch.full((4,), scale_sum * 10, dtype=dtype, device=distributed_setup.device),
    ]
    _assert_dbuffer_local_tensors_close(replicated_buffer, expected_tensors)


@pytest.mark.parametrize("symmetric_memory", [False, True], ids=["regular", "symmetric"])
@pytest.mark.parametrize(
    "shard_layout", [ShardLayout.PADDED, ShardLayout.UNPADDED], ids=["padded", "unpadded"]
)
def test_partial_reduce_scatter_to_row_atomic_average(
    distributed_setup, shard_layout, symmetric_memory
):
    """Partial buffers can reduce-scatter with AVG."""
    mesh = init_device_mesh(distributed_setup.device.type, (distributed_setup.world_size,))
    _init_symmetric_memory(distributed_setup, mesh, symmetric_memory)
    rank_scale = float(distributed_setup.rank + 1)
    tensors = [
        torch.full((5, 3), rank_scale, dtype=torch.float32, device=distributed_setup.device),
        torch.full((4,), rank_scale * 10, dtype=torch.float32, device=distributed_setup.device),
    ]
    layout = _row_atomic_layout(tensors, mesh, shard_layout)
    with _allocation_context(distributed_setup, mesh, symmetric_memory):
        partial_buffer = DBuffer.distribute_tensors(tensors, mesh, [Partial("avg")], layout=layout)
    assert partial_buffer.is_symmetric_memory == symmetric_memory

    sharded_buffer = partial_buffer.reduce_scatter(0, RowAtomic())
    replicated_buffer = sharded_buffer.allgather(0)

    assert sharded_buffer.placements == (RowAtomic(),)
    assert sharded_buffer.layout == layout
    assert replicated_buffer.layout == layout
    scale_average = float(distributed_setup.world_size + 1) / 2.0
    expected_tensors = [
        torch.full((5, 3), scale_average, dtype=torch.float32, device=distributed_setup.device),
        torch.full((4,), scale_average * 10, dtype=torch.float32, device=distributed_setup.device),
    ]
    _assert_dbuffer_local_tensors_close(replicated_buffer, expected_tensors)


def test_partial_reduce_scatter_to_row_atomic_average_without_symm_mem_detector(
    distributed_setup, monkeypatch
):
    """Ordinary AVG remains available when PyTorch lacks the symmetric-memory detector."""
    device, world_size = distributed_setup.device, distributed_setup.world_size
    mesh = init_device_mesh(device.type, (world_size,))
    monkeypatch.delattr(symm_mem, "is_symm_mem_tensor")
    rank_scale = float(distributed_setup.rank + 1)
    partial_buffer = DBuffer.distribute_tensors(
        [torch.full((5, 3), rank_scale, dtype=torch.float32, device=device)], mesh, [Partial("avg")]
    )

    replicated_buffer = partial_buffer.reduce_scatter(0, RowAtomic()).allgather(0)

    expected = torch.full((5, 3), (world_size + 1) / 2.0, dtype=torch.float32, device=device)
    _assert_dbuffer_local_tensors_close(replicated_buffer, [expected])


def test_symmetric_memory_partial_reduce_scatter_to_row_atomic_average(distributed_setup):
    """Symmetric-memory reduce-scatter preserves AVG semantics."""
    device, world_size = distributed_setup.device, distributed_setup.world_size
    mesh = init_device_mesh(device.type, (world_size,))
    dist.barrier(device_ids=[device.index])
    rank_scale = float(distributed_setup.rank + 1)
    tensors = [
        torch.full((5, 3), rank_scale, dtype=torch.float32, device=device),
        torch.full((4,), rank_scale * 10, dtype=torch.float32, device=device),
    ]
    pool = symm_mem.get_mem_pool(device)
    with torch.cuda.use_mem_pool(pool):
        partial_buffer = DBuffer.distribute_tensors(tensors, mesh, [Partial("avg")])
    assert symm_mem.is_symm_mem_tensor(partial_buffer.local_buffer)

    sharded_buffer = partial_buffer.reduce_scatter(0, RowAtomic())
    replicated_buffer = sharded_buffer.allgather(0)

    scale_average = (world_size + 1) / 2.0
    expected_tensors = [
        torch.full((5, 3), scale_average, dtype=torch.float32, device=device),
        torch.full((4,), scale_average * 10, dtype=torch.float32, device=device),
    ]
    _assert_dbuffer_local_tensors_close(replicated_buffer, expected_tensors)


def test_symmetric_memory_partial_reduce_scatter_to_row_atomic_sum(distributed_setup):
    """Symmetric-memory reduce-scatter preserves explicit SUM semantics."""
    device, world_size = distributed_setup.device, distributed_setup.world_size
    mesh = init_device_mesh(device.type, (world_size,))
    dist.barrier(device_ids=[device.index])
    rank_scale = float(distributed_setup.rank + 1)
    tensors = [
        torch.full((5, 3), rank_scale, dtype=torch.float32, device=device),
        torch.full((4,), rank_scale * 10, dtype=torch.float32, device=device),
    ]
    pool = symm_mem.get_mem_pool(device)
    with torch.cuda.use_mem_pool(pool):
        partial_buffer = DBuffer.distribute_tensors(tensors, mesh, [Partial("sum")])
    assert symm_mem.is_symm_mem_tensor(partial_buffer.local_buffer)

    sharded_buffer = partial_buffer.reduce_scatter(0, RowAtomic())
    replicated_buffer = sharded_buffer.allgather(0)

    scale_sum = float(world_size * (world_size + 1) // 2)
    expected_tensors = [
        torch.full((5, 3), scale_sum, dtype=torch.float32, device=device),
        torch.full((4,), scale_sum * 10, dtype=torch.float32, device=device),
    ]
    _assert_dbuffer_local_tensors_close(replicated_buffer, expected_tensors)


def test_get_dtensor_from_sharded_buffer(distributed_setup):
    """Sharded DBuffer exposes per-tensor local shards as DTensors."""
    mesh = init_device_mesh(distributed_setup.device.type, (distributed_setup.world_size,))
    tensors = _same_tensors_on_all_ranks(distributed_setup.device)
    sharded_buffer = DBuffer.distribute_tensors(tensors, mesh, [RowAtomic()])

    dtensor = sharded_buffer.get_dtensor(0)

    torch.testing.assert_close(
        dtensor.to_local(), sharded_buffer.get_tensor_view(0), rtol=0, atol=0
    )
    assert dtensor.shape == tensors[0].shape
    assert dtensor.placements == (Shard(0),)


def test_get_owned_rows_from_sharded_buffer(distributed_setup):
    """A sharded view holds the logical tensor's rows given by ``get_owned_rows``."""
    mesh = init_device_mesh(distributed_setup.device.type, (distributed_setup.world_size,))
    tensors = _same_tensors_on_all_ranks(distributed_setup.device)
    sharded_buffer = DBuffer.distribute_tensors(tensors, mesh, [RowAtomic()])

    for index, tensor in enumerate(tensors):
        view = sharded_buffer.get_tensor_view(index)
        rows = sharded_buffer.get_owned_rows(index)
        assert rows.numel == view.size(0)
        torch.testing.assert_close(view, tensor[rows.start : rows.end], rtol=0, atol=0)


@pytest.mark.parametrize(
    "shard_layout", [ShardLayout.PADDED, ShardLayout.UNPADDED], ids=["padded", "unpadded"]
)
def test_2d_mesh_replicate_row_atomic_round_trip(distributed_setup, shard_layout):
    """A 2D mesh can replicate on one axis and use RowAtomic on the other."""
    if distributed_setup.world_size < 4 or distributed_setup.world_size % 2 != 0:
        pytest.skip("2D DBuffer test requires an even world size of at least 4.")

    tensors = _same_tensors_on_all_ranks(distributed_setup.device)
    mesh = init_device_mesh(
        distributed_setup.device.type,
        (2, distributed_setup.world_size // 2),
        mesh_dim_names=("replicate", "row_atomic"),
    )
    sharded_buffer = DBuffer.distribute_tensors(
        tensors,
        mesh,
        [Replicate(), RowAtomic()],
        layout=_row_atomic_layout(tensors, mesh, shard_layout),
    )
    replicated_buffer = sharded_buffer.allgather(1)

    _assert_dbuffer_local_tensors_close(replicated_buffer, tensors)


@pytest.mark.parametrize(
    "shard_layout", [ShardLayout.PADDED, ShardLayout.UNPADDED], ids=["padded", "unpadded"]
)
def test_2d_mesh_shards_across_all_ranks(distributed_setup, shard_layout):
    """Multiple RowAtomic axes shard local storage by the product of their mesh sizes."""
    if distributed_setup.world_size < 4 or distributed_setup.world_size % 2 != 0:
        pytest.skip("2D DBuffer test requires an even world size of at least 4.")

    tensors = _same_tensors_on_all_ranks(distributed_setup.device)
    mesh = init_device_mesh(
        distributed_setup.device.type,
        (2, distributed_setup.world_size // 2),
        mesh_dim_names=("dp_outer", "dp_inner"),
    )
    layout = _row_atomic_layout(tensors, mesh, shard_layout)
    fully_sharded_buffer = DBuffer.distribute_tensors(
        tensors, mesh, [RowAtomic(), RowAtomic()], layout=layout
    )

    assert fully_sharded_buffer.layout.tensor_shapes == tuple(tensor.shape for tensor in tensors)
    # The inner axis is the most significant shard index, so this rank owns layout
    # segment inner_rank * outer_size + outer_rank.
    segment = mesh.get_local_rank(1) * mesh.size(0) + mesh.get_local_rank(0)
    assert fully_sharded_buffer.offset == layout.rank_to_offset[segment]
    assert fully_sharded_buffer.local_buffer.numel() == layout.rank_size(segment)
    if shard_layout is ShardLayout.PADDED:
        assert fully_sharded_buffer.local_buffer.numel() == layout.size // mesh.size()
    for index, _ in enumerate(tensors):
        assert fully_sharded_buffer.get_tensor_view(index).is_contiguous()

    # Gathering both axes restores every tensor; the inner-only view is the HSDP shard.
    replicated_buffer = fully_sharded_buffer.allgather((0, 1))
    _assert_dbuffer_local_tensors_close(replicated_buffer, tensors)
    inner_view = replicated_buffer.view([Replicate(), RowAtomic()])
    # Padded layouts gather uninitialized padding too; matching NaNs must compare equal.
    torch.testing.assert_close(
        inner_view.view([RowAtomic(), RowAtomic()]).local_buffer,
        fully_sharded_buffer.local_buffer,
        rtol=0,
        atol=0,
        equal_nan=True,
    )


@pytest.mark.parametrize(
    "shard_layout", [ShardLayout.PADDED, ShardLayout.UNPADDED], ids=["padded", "unpadded"]
)
def test_2d_mesh_partial_row_atomic_reduce_scatter_to_row_atomic_row_atomic(
    distributed_setup, shard_layout
):
    """Partial+RowAtomic reduce-scatter reduces the existing RowAtomic local shard."""
    if distributed_setup.world_size < 4 or distributed_setup.world_size % 2 != 0:
        pytest.skip("2D DBuffer test requires an even world size of at least 4.")

    mesh = init_device_mesh(
        distributed_setup.device.type,
        (2, distributed_setup.world_size // 2),
        mesh_dim_names=("dp_outer", "dp_inner"),
    )
    outer_scale = float(mesh.get_local_rank(0) + 1)
    tensors = [
        torch.full((6, 2), outer_scale, dtype=torch.float32, device=distributed_setup.device),
        torch.full((4,), outer_scale * 10, dtype=torch.float32, device=distributed_setup.device),
    ]
    layout = _row_atomic_layout(tensors, mesh, shard_layout)
    _assert_layout_matches_shard_layout(layout, tensors, shard_layout)

    partial_sharded_buffer = DBuffer.distribute_tensors(
        tensors, mesh, [Partial(), RowAtomic()], layout=layout
    )
    fully_sharded_buffer = partial_sharded_buffer.reduce_scatter(0, RowAtomic())
    replicated_buffer = fully_sharded_buffer.allgather(0).allgather(1)

    assert fully_sharded_buffer.placements == (RowAtomic(), RowAtomic())
    local_range = layout.get_local_range(mesh, (RowAtomic(), RowAtomic()))
    assert fully_sharded_buffer.offset == local_range.start
    assert fully_sharded_buffer.local_buffer.numel() == local_range.numel
    if shard_layout is ShardLayout.PADDED:
        assert (
            fully_sharded_buffer.local_buffer.numel()
            == partial_sharded_buffer.local_buffer.numel() // 2
        )

    outer_scale_sum = float(mesh.size(0) * (mesh.size(0) + 1) // 2)
    expected = [
        torch.full((6, 2), outer_scale_sum, dtype=torch.float32, device=distributed_setup.device),
        torch.full(
            (4,), outer_scale_sum * 10, dtype=torch.float32, device=distributed_setup.device
        ),
    ]
    _assert_dbuffer_local_tensors_close(replicated_buffer, expected)


def test_2d_mesh_symmetric_reduce_scatter_over_both_axes(distributed_setup):
    """Uneven reduce-scatters over both axes of a 2D mesh, in place in one symmetric buffer,
    sum every rank's partial."""
    if distributed_setup.world_size < 4 or distributed_setup.world_size % 2 != 0:
        pytest.skip("2D DBuffer test requires an even world size of at least 4.")

    device = distributed_setup.device
    mesh = init_device_mesh(device.type, (2, distributed_setup.world_size // 2))
    _init_symmetric_memory(distributed_setup, mesh)
    # 38 elements do not split evenly over the ranks, so the shards are uneven.
    shapes = [(7, 3), (2, 5), (7,)]
    rank_scale = float(distributed_setup.rank + 1)
    tensors = [
        torch.full(shape, rank_scale * 10**i, device=device) for i, shape in enumerate(shapes)
    ]
    layout = _row_atomic_layout(tensors, mesh, ShardLayout.UNPADDED)
    assert not layout.has_equal_shard_sizes
    with _allocation_context(distributed_setup, mesh, True):
        partial = DBuffer.distribute_tensors(tensors, mesh, [Partial(), Partial()], layout=layout)

    # Shard placements must be a suffix, so reduce the inner axis first.
    inner_sharded = partial.reduce_scatter(
        1, RowAtomic(), out=partial.view([Partial(), RowAtomic()])
    )
    sharded = inner_sharded.reduce_scatter(
        0, RowAtomic(), out=inner_sharded.view([RowAtomic(), RowAtomic()])
    )

    assert sharded.is_alias_of(partial)
    scale_sum = float(distributed_setup.world_size * (distributed_setup.world_size + 1) // 2)
    expected = [
        torch.full(shape, scale_sum * 10**i, device=device) for i, shape in enumerate(shapes)
    ]
    _assert_dbuffer_local_tensors_close(sharded.allgather((0, 1)), expected)


@pytest.mark.parametrize("destination", ["allocated", "separate", "aliased"])
def test_multi_axis_view_and_allgather(distributed_setup, destination):
    if distributed_setup.world_size % 2:
        pytest.skip("Requires an even world size.")
    mesh = init_device_mesh(distributed_setup.device.type, (2, distributed_setup.world_size // 2))
    tensors = _same_tensors_on_all_ranks(distributed_setup.device)
    replicated = DBuffer.distribute_tensors(tensors, mesh, [Replicate(), Replicate()])
    sharded = replicated.redistribute([RowAtomic(), RowAtomic()])
    assert sharded.local_buffer.untyped_storage() is replicated.local_buffer.untyped_storage()
    # Invalidate everything except this rank's optimizer shard to catch missing gathers.
    replicated.local_buffer.fill_(-1)
    for index, tensor in enumerate(tensors):
        sharded.copy_from(index, tensor)
    out = None if destination == "allocated" else replicated
    if destination == "separate":
        out = DBuffer(mesh, replicated.placements, replicated.layout, sharded.dtype, sharded.device)
    result = sharded.allgather((1, 0), out=out)
    if out is not None:
        assert result is out
    _assert_dbuffer_local_tensors_close(result, tensors)


@pytest.mark.parametrize("shard_layout", [ShardLayout.PADDED, ShardLayout.UNPADDED])
@pytest.mark.parametrize("axes", [(0, 1), (1, 2), (0, 1, 2)])
@pytest.mark.parametrize("symmetric_memory", [False, True])
def test_multi_axis_allgather_on_3d_mesh(distributed_setup, axes, symmetric_memory, shard_layout):
    if distributed_setup.world_size % 4:
        pytest.skip("Requires a world size divisible by four.")
    mesh = init_device_mesh(
        distributed_setup.device.type, (2, 2, distributed_setup.world_size // 4)
    )
    tensors = _same_tensors_on_all_ranks(distributed_setup.device)
    layout = _row_atomic_layout(tensors, mesh, shard_layout)
    source_placements = [Replicate() if axis < min(axes) else RowAtomic() for axis in range(3)]
    target_placements = [Replicate() if axis <= max(axes) else RowAtomic() for axis in range(3)]
    expected = DBuffer.distribute_tensors(tensors, mesh, target_placements, layout=layout)
    out = None
    if symmetric_memory:
        if distributed_setup.device.type != "cuda":
            pytest.skip("Symmetric memory requires CUDA.")
        # Symmetric-memory rendezvous requires an initialized NCCL communicator.
        for axis in axes:
            dist.barrier(group=mesh.get_group(axis), device_ids=[distributed_setup.device.index])
        with torch.cuda.use_mem_pool(symm_mem.get_mem_pool(distributed_setup.device)):
            source = DBuffer.distribute_tensors(tensors, mesh, source_placements, layout=layout)
            out = DBuffer(mesh, target_placements, source.layout, source.dtype, source.device)
        assert source.is_symmetric_memory
        assert out.is_symmetric_memory
    else:
        source = DBuffer.distribute_tensors(tensors, mesh, source_placements, layout=layout)
    result = source.allgather(axes, out=out)
    if out is not None:
        assert result is out
    assert result.placements == tuple(target_placements)
    for index in range(len(tensors)):
        torch.testing.assert_close(result.get_tensor_view(index), expected.get_tensor_view(index))


def test_2d_mesh_replicate_row_atomic_view_to_row_atomic_row_atomic(distributed_setup):
    """A Replicate+RowAtomic view chunks the existing RowAtomic local shard."""
    if distributed_setup.world_size < 4 or distributed_setup.world_size % 2 != 0:
        pytest.skip("2D DBuffer test requires an even world size of at least 4.")

    tensors = _same_tensors_on_all_ranks(distributed_setup.device)
    mesh = init_device_mesh(
        distributed_setup.device.type,
        (2, distributed_setup.world_size // 2),
        mesh_dim_names=("dp_outer", "dp_inner"),
    )

    replicated_sharded_buffer = DBuffer.distribute_tensors(
        tensors, mesh, [Replicate(), RowAtomic()]
    )
    fully_sharded_buffer = replicated_sharded_buffer.view([RowAtomic(), RowAtomic()])
    replicated_buffer = fully_sharded_buffer.allgather(0).allgather(1)

    assert fully_sharded_buffer.placements == (RowAtomic(), RowAtomic())
    expected_local_numel = fully_sharded_buffer.layout.size // mesh.size()
    expected_inner_axis_shard_numel = fully_sharded_buffer.layout.size // mesh.size(1)
    expected_offset = (
        mesh.get_local_rank(1) * expected_inner_axis_shard_numel
        + mesh.get_local_rank(0) * expected_local_numel
    )
    assert fully_sharded_buffer.offset == expected_offset
    assert (
        fully_sharded_buffer.local_buffer.numel()
        == replicated_sharded_buffer.local_buffer.numel() // 2
    )
    _assert_dbuffer_local_tensors_close(replicated_buffer, tensors)


def test_tensor_atomic_init_normal(distributed_setup):
    "DBuffer initialization with correct TensorAtomic placement"
    if distributed_setup.world_size < 4:
        pytest.skip("DBuffer layout test requires at least 4 ranks.")

    mesh = init_device_mesh(distributed_setup.device.type, (4,))
    if mesh.get_coordinate() is None:
        pytest.skip("Rank is outside the 4-rank TensorAtomic test mesh.")

    # Already ordered by owner rank: rank 0 -> P0, rank 1 -> P1, rank 3 -> P2, P3.
    shapes = [torch.Size((2, 6)), torch.Size((4, 4)), torch.Size((3,)), torch.Size((7, 3))]
    tensor_owners = (0, 1, 3, 3)

    buffer = DBuffer(
        mesh=mesh,
        placements=[TensorAtomic()],
        layout=layout_builder.build_for_tensor_atomic(
            shapes, dp_size=mesh.size(), tensor_owners=tensor_owners
        ),
        dtype=torch.float32,
        device=distributed_setup.device,
    )

    expected_offset_numel_by_rank = [(0, 64), (64, 64), (128, 0), (128, 85)]
    offset_numel = expected_offset_numel_by_rank[mesh.get_local_rank(0)]
    assert buffer.layout.tensor_shapes == tuple(shapes)
    assert buffer.layout.tensor_to_offset == (0, 64, 128, 192)
    assert buffer.layout.size == 213
    assert buffer.layout.rank_to_offset == (0, 64, 128, 128)
    assert [buffer.layout.rank_size(rank) for rank in range(4)] == [64, 64, 0, 85]
    assert buffer.layout.dp_size == 4
    assert not buffer.layout.has_equal_shard_sizes
    assert (buffer.offset, buffer.local_buffer.numel()) == offset_numel


@pytest.mark.parametrize("block_size", [1, 2])
@pytest.mark.parametrize("construction", ["empty", "from_local", "view"])
def test_tensor_atomic_rejects_split_tensors(distributed_setup, block_size, construction):
    """Every construction path rejects a TensorAtomic layout that splits a tensor."""
    if distributed_setup.world_size < 2:
        pytest.skip("Requires at least 2 ranks.")
    mesh = init_device_mesh(distributed_setup.device.type, (distributed_setup.world_size,))
    shapes = [(4 * mesh.size(), 4)]
    layout = layout_builder.build_for_row_atomic(shapes, dp_size=mesh.size(), block_size=block_size)

    with pytest.raises(ValueError, match="crosses a rank segment boundary"):
        if construction == "empty":
            DBuffer.empty(
                mesh=mesh,
                placements=[TensorAtomic()],
                tensor_shapes=shapes,
                dtype=torch.float32,
                device=distributed_setup.device,
                block_size=block_size,
            )
        elif construction == "from_local":
            local = torch.empty(16, device=distributed_setup.device)
            DBuffer.from_local(local, mesh, [TensorAtomic()], layout)
        else:
            DBuffer(mesh, [Replicate()], layout, torch.float32, distributed_setup.device).view(
                [TensorAtomic()]
            )


@pytest.mark.parametrize("placement", [RowAtomic(), TensorAtomic()])
def test_accepts_compatible_layout_from_either_builder(distributed_setup, placement):
    """Compatibility depends on offsets, regardless of which builder produced them."""
    mesh = init_device_mesh(distributed_setup.device.type, (distributed_setup.world_size,))
    tensors = [
        torch.full((4, 4), float(rank), device=distributed_setup.device)
        for rank in range(mesh.size())
    ]
    shapes = [tensor.shape for tensor in tensors]
    if isinstance(placement, TensorAtomic):
        layout = layout_builder.build_for_row_atomic(shapes, dp_size=mesh.size())
    else:
        layout = layout_builder.build_for_tensor_atomic(
            shapes, dp_size=mesh.size(), tensor_owners=range(mesh.size())
        )
    buffer = DBuffer.distribute_tensors(tensors, mesh, [placement], layout=layout)

    _assert_dbuffer_local_tensors_close(buffer.allgather(0), tensors)


def test_block_atomic_rejects_shards_that_split_blocks(distributed_setup):
    """Equal-size row-aligned shards must also respect the requested block size."""
    if distributed_setup.world_size < 2 or distributed_setup.world_size % 2:
        pytest.skip("Requires an even number of at least 2 ranks.")
    mesh = init_device_mesh(distributed_setup.device.type, (distributed_setup.world_size,))
    layout = layout_builder.build_for_row_atomic([(4 * mesh.size(), 4)], dp_size=mesh.size())

    with pytest.raises(ValueError, match="Rank offsets.*incompatible with alignment"):
        DBuffer(mesh, [BlockAtomic(8)], layout, torch.float32, distributed_setup.device)


@pytest.mark.parametrize("rows_per_rank", [16, 32])
def test_quantized_dbuffer_validates_replicated_layout_alignment(distributed_setup, rows_per_rank):
    """MXFP8 checks block boundaries even when its current placement is Replicate.

    Only allocate the physical planes, so this does not require MXFP8 compute support.
    """
    if distributed_setup.world_size < 2 or distributed_setup.world_size % 2:
        pytest.skip("Requires an even number of at least 2 ranks.")
    quantized_dbuffer = pytest.importorskip(
        "megatron.core.distributed.fsdp.src.megatron_fsdp.experimental.quantized_dbuffer"
    )
    mesh = init_device_mesh(distributed_setup.device.type, (distributed_setup.world_size,))
    layout = layout_builder.build_for_row_atomic(
        [(rows_per_rank * mesh.size(), 32)], dp_size=mesh.size()
    )
    if rows_per_rank == 16:
        with pytest.raises(ValueError, match="Rank offsets.*incompatible with alignment"):
            quantized_dbuffer.QuantizedDBuffer(
                mesh, [Replicate()], layout, distributed_setup.device
            )
    else:
        buffer = quantized_dbuffer.QuantizedDBuffer(
            mesh, [Replicate()], layout, distributed_setup.device
        )
        assert buffer.rowwise_data.layout == layout
        assert buffer.rowwise_scale.layout.rank_to_offset == tuple(
            offset // 32 for offset in layout.rank_to_offset
        )
        assert buffer.columnwise_scale.layout.rank_to_offset == tuple(
            offset // 32 for offset in layout.rank_to_offset
        )


def test_replicate_placement_with_tensor_atomic_layout(distributed_setup):
    "DBuffer with Replicate placement and TensorAtomic layout"
    if distributed_setup.world_size < 4:
        pytest.skip("DBuffer layout test requires at least 4 ranks.")
    mesh = init_device_mesh(distributed_setup.device.type, (4,))
    if mesh.get_coordinate() is None:
        pytest.skip("Rank is outside the 4-rank TensorAtomic test mesh.")

    shapes = [torch.Size((2, 6)), torch.Size((4, 4)), torch.Size((3,)), torch.Size((7, 3))]
    tensor_owners = (0, 1, 3, 3)

    buffer = DBuffer(
        mesh=mesh,
        placements=[Replicate()],
        layout=layout_builder.build_for_tensor_atomic(
            shapes, dp_size=mesh.size(), tensor_owners=tensor_owners
        ),
        dtype=torch.float32,
        device=distributed_setup.device,
    )

    assert buffer.layout.tensor_shapes == tuple(shapes)
    assert buffer.layout.tensor_to_offset == (0, 64, 128, 192)
    assert buffer.layout.size == 213
    assert buffer.layout.rank_to_offset == (0, 64, 128, 128)
    # The layout itself is uneven, but a Replicate buffer holds it whole on every rank.
    assert not buffer.layout.has_equal_shard_sizes
    assert (buffer.offset, buffer.local_buffer.numel()) == (0, 213)


def test_partial_placement_with_tensor_atomic_layout(distributed_setup):
    "DBuffer with Partial placement and TensorAtomic layout"
    if distributed_setup.world_size < 4:
        pytest.skip("DBuffer layout test requires at least 4 ranks.")
    mesh = init_device_mesh(distributed_setup.device.type, (4,))
    if mesh.get_coordinate() is None:
        pytest.skip("Rank is outside the 4-rank TensorAtomic test mesh.")

    shapes = [torch.Size((2, 6)), torch.Size((4, 4)), torch.Size((3,)), torch.Size((7, 3))]
    tensor_owners = (0, 1, 3, 3)

    buffer = DBuffer(
        mesh=mesh,
        placements=[Partial()],
        layout=layout_builder.build_for_tensor_atomic(
            shapes, dp_size=mesh.size(), tensor_owners=tensor_owners
        ),
        dtype=torch.float32,
        device=distributed_setup.device,
    )

    assert buffer.layout.tensor_shapes == tuple(shapes)
    assert buffer.layout.tensor_to_offset == (0, 64, 128, 192)
    assert buffer.layout.rank_to_offset == (0, 64, 128, 128)
    assert buffer.layout.size == 213
    assert (buffer.offset, buffer.local_buffer.numel()) == (0, 213)


def test_tensor_atomic_rejects_2d_mesh(distributed_setup):
    """DBuffer.empty rejects TensorAtomic placements on a multi-dimensional mesh."""
    if distributed_setup.world_size < 4:
        pytest.skip("DBuffer layout test requires at least 4 ranks.")

    mesh = init_device_mesh(distributed_setup.device.type, (2, 2))
    if mesh.get_coordinate() is None:
        pytest.skip("Rank is outside the 4-rank TensorAtomic test mesh.")

    shapes = [torch.Size((4, 4)), torch.Size((3,)), torch.Size((2, 6)), torch.Size((7, 3))]

    with pytest.raises(NotImplementedError, match="requires a 1-D device mesh"):
        DBuffer.empty(
            mesh=mesh,
            placements=[TensorAtomic(), RowAtomic()],
            tensor_shapes=shapes,
            dtype=torch.float32,
            device=distributed_setup.device,
        )


@pytest.mark.parametrize("tensor_owners", [(1, 0, 1), (1, 1, 1)])
def test_sharded_allgather_round_trip_with_tensor_atomic(distributed_setup, tensor_owners):
    """Sharded TensorAtomic buffers round-trip through all-gather as contiguous tensor fragments."""
    if distributed_setup.world_size < 2:
        pytest.skip("DBuffer layout test requires at least 2 ranks.")

    mesh = init_device_mesh(distributed_setup.device.type, (distributed_setup.world_size,))
    tensors = _same_tensors_on_all_ranks(distributed_setup.device)

    sharded_buffer = DBuffer.distribute_tensors(
        tensors,
        mesh,
        [TensorAtomic()],
        layout=layout_builder.build_for_tensor_atomic(
            (tensor.shape for tensor in tensors), dp_size=mesh.size(), tensor_owners=tensor_owners
        ),
    )
    layout = sharded_buffer.layout
    for index, tensor in enumerate(tensors):
        local_tensor = sharded_buffer.get_tensor_view(index)
        assert local_tensor.shape[1:] == tensor.shape[1:]
        assert local_tensor.is_contiguous()

    replicated_buffer = sharded_buffer.allgather(0)

    assert replicated_buffer.layout == layout
    assert replicated_buffer.local_buffer.numel() == layout.size
    _assert_dbuffer_local_tensors_close(replicated_buffer, tensors)


def test_sharded_allgather_into_existing_buffer_rejects_mismatched_layout(distributed_setup):
    """All-gather into a preallocated buffer rejects an output whose layout differs."""
    if distributed_setup.world_size < 3:
        pytest.skip("DBuffer layout test requires at least 3 ranks.")

    mesh = init_device_mesh(distributed_setup.device.type, (distributed_setup.world_size,))
    tensors = _same_tensors_on_all_ranks(distributed_setup.device)
    tensor_owners = (1, 2, 0)

    sharded_buffer = DBuffer.distribute_tensors(
        tensors,
        mesh,
        [TensorAtomic()],
        layout=layout_builder.build_for_tensor_atomic(
            (tensor.shape for tensor in tensors), dp_size=mesh.size(), tensor_owners=tensor_owners
        ),
    )
    destination = DBuffer.empty(
        mesh=mesh,
        placements=[Replicate()],
        tensor_shapes=sharded_buffer.layout.tensor_shapes,
        dtype=sharded_buffer.dtype,
        device=sharded_buffer.local_buffer.device,
    )

    with pytest.raises(ValueError, match="GlobalLayout"):
        sharded_buffer.allgather(0, out=destination)


@pytest.mark.parametrize("symmetric_memory", [False, True], ids=["regular", "symmetric"])
def test_sharded_allgather_into_existing_buffer_with_tensor_atomic(
    distributed_setup, symmetric_memory
):
    """TensorAtomic buffers, with empty shards on ranks >= 2, all-gather into a buffer."""
    if distributed_setup.world_size < 3:
        pytest.skip("DBuffer layout test requires at least 3 ranks.")

    mesh = init_device_mesh(distributed_setup.device.type, (distributed_setup.world_size,))
    _init_symmetric_memory(distributed_setup, mesh, symmetric_memory)
    tensors = _same_tensors_on_all_ranks(distributed_setup.device)
    tensor_owners = (1, 1, 0)

    with _allocation_context(distributed_setup, mesh, symmetric_memory):
        sharded_buffer = DBuffer.distribute_tensors(
            tensors,
            mesh,
            [TensorAtomic()],
            layout=layout_builder.build_for_tensor_atomic(
                (tensor.shape for tensor in tensors),
                dp_size=mesh.size(),
                tensor_owners=tensor_owners,
            ),
        )
        destination = DBuffer(
            mesh=mesh,
            placements=[Replicate()],
            layout=layout_builder.build_for_tensor_atomic(
                sharded_buffer.layout.tensor_shapes,
                dp_size=mesh.size(),
                tensor_owners=tensor_owners,
            ),
            dtype=sharded_buffer.dtype,
            device=sharded_buffer.local_buffer.device,
        )
    assert not sharded_buffer.layout.has_equal_shard_sizes
    assert destination.is_symmetric_memory == symmetric_memory
    destination_data_ptr = destination.local_buffer.data_ptr()

    result = sharded_buffer.allgather(0, out=destination)

    assert result is destination
    assert destination.local_buffer.data_ptr() == destination_data_ptr
    _assert_dbuffer_local_tensors_close(destination, tensors)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
def test_allgather_into_symmetric_view_keeps_surrounding_data(distributed_setup, dtype):
    """Uneven shards gather into a DBuffer whose local buffer is a view inside a larger
    symmetric tensor, and nowhere else."""
    if distributed_setup.world_size < 2:
        pytest.skip("Requires at least 2 ranks.")

    device = distributed_setup.device
    mesh = init_device_mesh(device.type, (distributed_setup.world_size,))
    _init_symmetric_memory(distributed_setup, mesh)
    tensors = [tensor.to(dtype) for tensor in _same_tensors_on_all_ranks(device)]
    layout = _row_atomic_layout(tensors, mesh, ShardLayout.UNPADDED)
    assert not layout.has_equal_shard_sizes
    sharded_buffer = DBuffer.distribute_tensors(tensors, mesh, [RowAtomic()], layout=layout)
    reference = sharded_buffer.allgather(0)
    numel, pad = reference.local_buffer.numel(), 5
    with _allocation_context(distributed_setup, mesh, True):
        base = torch.full((pad + numel + pad,), -1.0, dtype=sharded_buffer.dtype, device=device)
    destination = DBuffer.from_local(base.narrow(0, pad, numel), mesh, [Replicate()], layout)
    assert destination.is_symmetric_memory

    sharded_buffer.allgather(0, out=destination)

    for index in range(len(tensors)):
        torch.testing.assert_close(
            destination.get_tensor_view(index), reference.get_tensor_view(index), rtol=0, atol=0
        )
    untouched = torch.full((pad,), -1.0, dtype=base.dtype, device=device)
    torch.testing.assert_close(base[:pad], untouched, rtol=0, atol=0)
    torch.testing.assert_close(base[-pad:], untouched, rtol=0, atol=0)


@pytest.mark.parametrize("pad", [5, 8], ids=["unaligned", "aligned"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
def test_reduce_scatter_from_symmetric_view(distributed_setup, dtype, pad):
    """Uneven partials reduce-scatter from a DBuffer whose local buffer is a view inside a
    larger symmetric tensor.

    ``pad`` offsets the view: 8 elements keeps it 16-byte aligned, 5 leaves unaligned ends.
    Small integers keep every partial sum exact in bf16 too.
    """
    if distributed_setup.world_size < 2:
        pytest.skip("Requires at least 2 ranks.")

    device = distributed_setup.device
    mesh = init_device_mesh(device.type, (distributed_setup.world_size,))
    _init_symmetric_memory(distributed_setup, mesh)
    scale = distributed_setup.rank + 1
    shapes = ((64, 8), (37, 5), (19,))
    tensors = [
        (torch.arange(math.prod(shape), device=device) % 3 * scale).to(dtype).reshape(shape)
        for shape in shapes
    ]
    layout = _row_atomic_layout(tensors, mesh, ShardLayout.UNPADDED)
    assert not layout.has_equal_shard_sizes
    regular = DBuffer.distribute_tensors(tensors, mesh, [Partial()], layout=layout)
    reference = regular.reduce_scatter(0, RowAtomic())
    numel = regular.local_buffer.numel()
    with _allocation_context(distributed_setup, mesh, True):
        base = torch.full((pad + numel + pad,), -1.0, dtype=dtype, device=device)
    source = base.narrow(0, pad, numel)
    source.copy_(regular.local_buffer)
    partial_buffer = DBuffer.from_local(source, mesh, [Partial()], layout)
    assert partial_buffer.is_symmetric_memory

    sharded_buffer = partial_buffer.reduce_scatter(0, RowAtomic())

    for index in range(len(tensors)):
        torch.testing.assert_close(
            sharded_buffer.get_tensor_view(index), reference.get_tensor_view(index), rtol=0, atol=0
        )


def test_replicate_view_to_tensor_atomic_rejects_split_tensors(distributed_setup):
    """Viewing a Replicate buffer as TensorAtomic rejects tensors that span rank segments."""
    if distributed_setup.world_size < 2:
        pytest.skip("DBuffer layout test requires at least 2 ranks.")

    mesh = init_device_mesh(distributed_setup.device.type, (distributed_setup.world_size,))
    tensors = [torch.ones((mesh.size(), 64), device=distributed_setup.device)]

    replicated_buffer = DBuffer.distribute_tensors(tensors, mesh, [Replicate()])
    with pytest.raises(ValueError, match="incompatible"):
        replicated_buffer.view([TensorAtomic()])


def test_replicate_view_round_trip_with_tensor_atomic(distributed_setup):
    """Replicated TensorAtomic buffers view the local shard, redistribute, and all-gather back."""
    if distributed_setup.world_size < 3:
        pytest.skip("DBuffer layout test requires at least 3 ranks.")

    mesh = init_device_mesh(distributed_setup.device.type, (distributed_setup.world_size,))
    tensors = _same_tensors_on_all_ranks(distributed_setup.device)
    tensor_owners = (1, 1, 0)

    replicated_buffer = DBuffer.distribute_tensors(
        tensors,
        mesh,
        [Replicate()],
        layout=layout_builder.build_for_tensor_atomic(
            (tensor.shape for tensor in tensors), dp_size=mesh.size(), tensor_owners=tensor_owners
        ),
    )
    sharded_buffer = replicated_buffer.view([TensorAtomic()])
    assert sharded_buffer.placements == (TensorAtomic(),)

    redistribute_destination = DBuffer(
        mesh=mesh,
        placements=[TensorAtomic()],
        layout=layout_builder.build_for_tensor_atomic(
            replicated_buffer.layout.tensor_shapes, dp_size=mesh.size(), tensor_owners=tensor_owners
        ),
        dtype=replicated_buffer.dtype,
        device=replicated_buffer.local_buffer.device,
    )

    redistributed_sharded_buffer = replicated_buffer.redistribute(
        [TensorAtomic()], out=redistribute_destination
    )
    assert redistributed_sharded_buffer is redistribute_destination
    assert redistributed_sharded_buffer.placements == (TensorAtomic(),)

    # Rank 0 owns the 7-element tensor [0, 64), rank 1 owns the 21- and 10-element
    # tensors [64, 138), and the remaining ranks own nothing.
    expected_offsets = [0, 64] + [138] * (distributed_setup.world_size - 2)
    rank = mesh.get_local_rank(0)
    assert sharded_buffer.offset == expected_offsets[rank]

    assert (
        sharded_buffer.local_buffer.untyped_storage()
        is replicated_buffer.local_buffer.untyped_storage()
    )
    for index in range(len(tensors)):
        torch.testing.assert_close(
            sharded_buffer.get_tensor_view(index),
            redistributed_sharded_buffer.get_tensor_view(index),
            rtol=0,
            atol=0,
        )
    _assert_dbuffer_local_tensors_close(sharded_buffer.allgather(0), tensors)


@pytest.mark.parametrize("symmetric_memory", [False, True], ids=["regular", "symmetric"])
@pytest.mark.parametrize(
    "tensor_owners, expected_rank0_rank1",
    [((1, 0, 1), [(0, 64), (64, 85)]), ((1, 1, 1), [(0, 0), (0, 149)])],
    ids=["mixed_owners", "single_owner"],
)
def test_partial_reduce_scatter_to_tensor_atomic(
    distributed_setup, tensor_owners, expected_rank0_rank1, symmetric_memory
):
    """Partial buffers reduce-scatter in place into TensorAtomic shards with SUM."""
    if distributed_setup.world_size < 2:
        pytest.skip("TensorAtomic reduce-scatter test requires at least 2 ranks.")

    mesh = init_device_mesh(distributed_setup.device.type, (distributed_setup.world_size,))
    _init_symmetric_memory(distributed_setup, mesh, symmetric_memory)
    rank_scale = float(distributed_setup.rank + 1)
    tensors = [
        torch.full((5, 3), rank_scale, dtype=torch.float32, device=distributed_setup.device),
        torch.full((4,), rank_scale * 10, dtype=torch.float32, device=distributed_setup.device),
        torch.full((3, 7), rank_scale, dtype=torch.float32, device=distributed_setup.device),
    ]
    with _allocation_context(distributed_setup, mesh, symmetric_memory):
        partial_buffer = DBuffer.distribute_tensors(
            tensors,
            mesh,
            [Partial()],
            layout=layout_builder.build_for_tensor_atomic(
                (tensor.shape for tensor in tensors),
                dp_size=mesh.size(),
                tensor_owners=tensor_owners,
            ),
        )
    assert partial_buffer.is_symmetric_memory == symmetric_memory
    layout = partial_buffer.layout
    rank = mesh.get_local_rank(0)

    destination = partial_buffer.view([TensorAtomic()])
    sharded_buffer = partial_buffer.reduce_scatter(0, TensorAtomic(), out=destination)
    assert sharded_buffer is destination
    assert sharded_buffer.placements == (TensorAtomic(),)
    assert sharded_buffer.layout == layout
    assert (
        sharded_buffer.local_buffer.untyped_storage()
        is partial_buffer.local_buffer.untyped_storage()
    )

    expected_offset, expected_numel = expected_rank0_rank1[rank] if rank < 2 else (149, 0)
    assert sharded_buffer.local_buffer.numel() == expected_numel
    assert sharded_buffer.offset == expected_offset

    scale_sum = float(distributed_setup.world_size * (distributed_setup.world_size + 1) // 2)
    expected_tensors = [
        torch.full((5, 3), scale_sum, dtype=torch.float32, device=distributed_setup.device),
        torch.full((4,), scale_sum * 10, dtype=torch.float32, device=distributed_setup.device),
        torch.full((3, 7), scale_sum, dtype=torch.float32, device=distributed_setup.device),
    ]
    for tensor_id, expected in enumerate(expected_tensors):
        local = sharded_buffer.get_tensor_view(tensor_id)
        if tensor_owners[tensor_id] == rank:
            torch.testing.assert_close(local, expected)
        else:
            assert local.shape == torch.Size((0, *expected.shape[1:]))

    replicated_buffer = sharded_buffer.allgather(0)
    assert replicated_buffer.layout == layout
    assert replicated_buffer.placements == (Replicate(),)
    _assert_dbuffer_local_tensors_close(replicated_buffer, expected_tensors)


def test_partial_reduce_scatter_to_tensor_atomic_average(distributed_setup):
    """Partial buffers reduce-scatter into TensorAtomic shards with AVG."""
    if distributed_setup.world_size < 3:
        pytest.skip("TensorAtomic reduce-scatter test assigns tensors to ranks 1 and 2.")

    mesh = init_device_mesh(distributed_setup.device.type, (distributed_setup.world_size,))
    rank_scale = float(distributed_setup.rank + 1)
    tensors = [
        torch.full((5, 3), rank_scale, dtype=torch.float32, device=distributed_setup.device),
        torch.full((4,), rank_scale * 10, dtype=torch.float32, device=distributed_setup.device),
    ]
    tensor_owners = (1, 2)

    partial_buffer = DBuffer.distribute_tensors(
        tensors,
        mesh,
        [Partial("avg")],
        layout=layout_builder.build_for_tensor_atomic(
            (tensor.shape for tensor in tensors), dp_size=mesh.size(), tensor_owners=tensor_owners
        ),
    )
    layout = partial_buffer.layout

    sharded_buffer = partial_buffer.reduce_scatter(0, TensorAtomic())
    replicated_buffer = sharded_buffer.allgather(0)

    assert sharded_buffer.placements == (TensorAtomic(),)
    assert sharded_buffer.layout == layout
    assert replicated_buffer.layout == layout
    scale_average = float(distributed_setup.world_size + 1) / 2.0
    expected_tensors = [
        torch.full((5, 3), scale_average, dtype=torch.float32, device=distributed_setup.device),
        torch.full((4,), scale_average * 10, dtype=torch.float32, device=distributed_setup.device),
    ]
    _assert_dbuffer_local_tensors_close(replicated_buffer, expected_tensors)


@pytest.mark.parametrize(
    "shard_layout", [ShardLayout.PADDED, ShardLayout.UNPADDED], ids=["padded", "unpadded"]
)
def test_symmetric_memory_collectives_fall_back_on_non_lsa_axis(
    distributed_setup, monkeypatch, shard_layout
):
    """Cross-domain axes skip symmetric-memory rendezvous while LSA axes keep using it."""
    world_size = distributed_setup.world_size
    if world_size < 4 or world_size % 2 != 0:
        pytest.skip("Requires an even world size >= 4 for a 2D mesh.")

    device = distributed_setup.device
    outer_size, inner_size = 2, world_size // 2
    mesh = init_device_mesh(device.type, (outer_size, inner_size))
    _init_symmetric_memory(distributed_setup, mesh)
    outer_group = mesh.get_group(0)
    inner_group = mesh.get_group(1)

    outer_coord = mesh.get_coordinate()[0]
    monkeypatch.setattr(symm_mem_utils, "_GROUP_FULL_LSA", {})
    monkeypatch.setattr(
        symm_mem_utils, "_local_nvlink_domain_id", lambda _dev: f"domain-{outer_coord}"
    )

    rendezvous_groups: set[str] = set()
    real_rendezvous = symm_mem.rendezvous

    def _checked_rendezvous(tensor, group, *args, **kwargs):
        group_name = group.group_name if isinstance(group, dist.ProcessGroup) else group
        assert group_name != outer_group.group_name, "Unexpected rendezvous on non-LSA outer axis."
        rendezvous_groups.add(group_name)
        return real_rendezvous(tensor, group, *args, **kwargs)

    monkeypatch.setattr(symm_mem, "rendezvous", _checked_rendezvous)

    assert symm_mem_utils.is_group_lsa(inner_group, device)
    assert not symm_mem_utils.is_group_lsa(outer_group, device)

    tensors = _same_tensors_on_all_ranks(device)
    layout = _row_atomic_layout(tensors, mesh, shard_layout)
    with _allocation_context(distributed_setup, mesh, True):
        sharded = DBuffer.distribute_tensors(
            tensors, mesh, [RowAtomic(), RowAtomic()], layout=layout
        )
        gathered = DBuffer(
            mesh=mesh,
            placements=[Replicate(), Replicate()],
            layout=layout,
            dtype=sharded.dtype,
            device=device,
        )
    assert sharded.is_symmetric_memory and gathered.is_symmetric_memory

    sharded.allgather([0, 1], out=gathered)
    _assert_dbuffer_local_tensors_close(gathered, tensors)
    assert inner_group.group_name in rendezvous_groups
    assert outer_group.group_name not in rendezvous_groups

    # Reduce-scatter AVG on the LSA inner axis and then on the non-LSA outer axis.
    rendezvous_groups.clear()
    rank_scale = float(distributed_setup.rank + 1)
    partial_tensors = [
        torch.full((7, 3), rank_scale, dtype=torch.float32, device=device),
        torch.full((2, 5), rank_scale * 10, dtype=torch.float32, device=device),
        torch.full((7,), rank_scale * 100, dtype=torch.float32, device=device),
    ]
    with _allocation_context(distributed_setup, mesh, True):
        partial = DBuffer.distribute_tensors(
            partial_tensors, mesh, [Partial("avg"), Partial("avg")], layout=layout
        )
    assert partial.is_symmetric_memory

    inner_reduced = partial.reduce_scatter(
        1, RowAtomic(), out=partial.view([Partial("avg"), RowAtomic()])
    )
    assert inner_group.group_name in rendezvous_groups

    outer_reduced = inner_reduced.reduce_scatter(
        0, RowAtomic(), out=inner_reduced.view([RowAtomic(), RowAtomic()])
    )
    assert outer_group.group_name not in rendezvous_groups

    reconstructed = outer_reduced.allgather([0, 1])
    avg_scale = (world_size + 1) / 2.0
    expected_avg = [
        torch.full((7, 3), avg_scale, dtype=torch.float32, device=device),
        torch.full((2, 5), avg_scale * 10, dtype=torch.float32, device=device),
        torch.full((7,), avg_scale * 100, dtype=torch.float32, device=device),
    ]
    _assert_dbuffer_local_tensors_close(reconstructed, expected_avg)
