# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Tests for MFSDP v2 MXFP8 buffers."""

import pytest
import torch
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import Replicate

from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental.dbuffer import DBuffer
from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental.placement import (
    BlockAtomic,
    RowAtomic,
    ShardLayout,
)

quantized_dbuffer = pytest.importorskip(
    "megatron.core.distributed.fsdp.src.megatron_fsdp.experimental.quantized_dbuffer",
    reason="Transformer Engine MXFP8 support is required.",
)
QuantizedDBuffer = quantized_dbuffer.QuantizedDBuffer
update_mxfp8_tensor = quantized_dbuffer.update_mxfp8_tensor

import transformer_engine_torch as tex
from transformer_engine.pytorch import is_mxfp8_available
from transformer_engine.pytorch.cpp_extensions import general_gemm
from transformer_engine.pytorch.tensor.mxfp8_tensor import MXFP8Quantizer

pytestmark = pytest.mark.launch_on_gb200

requires_mxfp8 = pytest.mark.skipif(
    not is_mxfp8_available(), reason="MXFP8 quantization is not available."
)


@requires_mxfp8
@pytest.mark.parametrize(
    "placements",
    [
        pytest.param((BlockAtomic(32),), id="shard"),
        pytest.param((Replicate(), BlockAtomic(32)), id="replicate_shard"),
        pytest.param((BlockAtomic(32), BlockAtomic(32)), id="shard_shard"),
    ],
)
@pytest.mark.parametrize(
    "make_shapes",
    [
        pytest.param(lambda num_ranks: [(128, 128), (128, 128), (64, 64), (32, 64)], id="mixed"),
        # One 32-row tensor per layout chunk, so every shard ends with a 32-row tensor.
        # TE's quantize kernel writes scales for whole 64-row chunks, so compact scale
        # views would be written beyond: https://github.com/NVIDIA/TransformerEngine/issues/3689
        pytest.param(lambda num_ranks: [(32, 128)] * num_ranks, id="short_tensors"),
    ],
)
@pytest.mark.parametrize(
    "shard_layout", [ShardLayout.PADDED, ShardLayout.UNPADDED], ids=["padded", "unpadded"]
)
def test_quantized_dbuffer_quantization_matches_te(
    distributed_setup, placements, make_shapes, shard_layout
):
    """Quantizing a sharded view matches TE and writes only this rank's shard.

    The view is taken from a replicated buffer filled with a canary, so any write
    outside this rank's shard lands in memory the test owns and is detected.
    """
    device = distributed_setup.device
    world_size = distributed_setup.world_size
    if len(placements) == 1:
        mesh = init_device_mesh(device.type, (world_size,))
    else:
        if world_size < 4 or world_size % 2:
            pytest.skip("Two-dimensional placements require an even world size of at least 4.")
        mesh = init_device_mesh(device.type, (2, world_size // 2))
    shapes = make_shapes(mesh.size())
    canary = 0xAA
    replicated = QuantizedDBuffer.empty(
        mesh, [Replicate()] * mesh.ndim, shapes, device, shard_layout=shard_layout
    )
    if shard_layout is ShardLayout.UNPADDED:
        assert replicated.rowwise_data.layout.size == sum(rows * cols for rows, cols in shapes)
    for plane in replicated.planes:
        plane.local_buffer.fill_(canary)
    quantized = replicated.view(placements)
    main_weight = DBuffer(mesh, placements, quantized.rowwise_data.layout, torch.float32, device)
    torch.manual_seed(1234 + distributed_setup.rank)
    main_weight.local_buffer.normal_()
    quantized.quantize_(main_weight)

    for index in range(len(shapes)):
        view = quantized.get_tensor_view(index)
        assert view._rowwise_scale_inv.shape == (view.shape[0], view.shape[1] // 32)
        assert view._columnwise_scale_inv.shape == (view.shape[0] // 32, view.shape[1])
        reference = MXFP8Quantizer(tex.DType.kFloat8E4M3)(main_weight.get_tensor_view(index))
        assert view.shape == reference.shape
        for attribute in (
            "_rowwise_data",
            "_columnwise_data",
            "_rowwise_scale_inv",
            "_columnwise_scale_inv",
        ):
            actual = getattr(view, attribute)
            expected = getattr(reference, attribute)
            # TE's allocating quantizer pads scales; our views keep them compact.
            # Ignore the padding. GEMM support for compact scales is tracked in:
            # https://github.com/NVIDIA/TransformerEngine/issues/3518
            torch.testing.assert_close(
                actual, expected[: actual.shape[0], : actual.shape[1]], rtol=0, atol=0
            )

    # Restore the canary in this rank's shard; anything else that changed was written outside it.
    for plane in quantized.planes:
        plane.local_buffer.fill_(canary)
    assert all(plane.local_buffer.eq(canary).all() for plane in replicated.planes)


@requires_mxfp8
def test_quantized_dbuffer_updated_tensor_supports_gemm(distributed_setup):
    """Compute tensors prepare gathered scales for rowwise and columnwise GEMMs."""
    device = distributed_setup.device
    mesh = init_device_mesh(device.type, (distributed_setup.world_size,))
    shapes = [(128, 128), (128, 128), (64, 64), (32, 64)]
    quantized = QuantizedDBuffer.empty(mesh, [BlockAtomic(32)], shapes, device)
    main_weight = DBuffer(
        mesh, [BlockAtomic(32)], quantized.rowwise_data.layout, torch.float32, device
    )
    torch.manual_seed(1234 + distributed_setup.rank)
    main_weight.local_buffer.normal_()
    quantized.quantize_(main_weight)
    gathered = quantized.redistribute([Replicate()])
    gathered_main = main_weight.redistribute([Replicate()])
    quantizer = MXFP8Quantizer(tex.DType.kFloat8E4M3)
    for index, shape in enumerate(shapes):
        tensor_view = gathered.get_tensor_view(index)
        compute_tensor = tensor_view.detach()
        update_mxfp8_tensor(tensor_view, compute_tensor)
        reference = quantizer(gathered_main.get_tensor_view(index))
        for layout, inner_dim in (("TN", shape[1]), ("NN", shape[0])):
            activation = quantizer(torch.randn((64, inner_dim), device=device))
            actual = general_gemm(
                compute_tensor, activation, out_dtype=torch.bfloat16, layout=layout
            )[0]
            expected = general_gemm(reference, activation, out_dtype=torch.bfloat16, layout=layout)[
                0
            ]
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@requires_mxfp8
@pytest.mark.parametrize("keep_scale_addresses", [False, True], ids=["new_scales", "kept_scales"])
def test_update_mxfp8_tensor_refreshes_padded_scales_in_place(
    distributed_setup, keep_scale_addresses
):
    """Captured CUDA graphs read padded scale copies by address across weight updates."""
    device = distributed_setup.device
    mesh = init_device_mesh(device.type, (distributed_setup.world_size,))
    # 32 x 64 weights need TE's padded scale copies in both directions.
    shapes = [(32, 64)] * distributed_setup.world_size
    quantized = QuantizedDBuffer.empty(mesh, [BlockAtomic(32)], shapes, device)
    main_weight = DBuffer(
        mesh, [BlockAtomic(32)], quantized.rowwise_data.layout, torch.float32, device
    )
    quantizer = MXFP8Quantizer(tex.DType.kFloat8E4M3)
    torch.manual_seed(1234 + distributed_setup.rank)
    main_weight.local_buffer.normal_()
    quantized.quantize_(main_weight)
    tensor_view = quantized.redistribute([Replicate()]).get_tensor_view(0)
    compute_tensor = tensor_view.detach()
    update_mxfp8_tensor(tensor_view, compute_tensor, keep_scale_addresses=True)
    installed = (compute_tensor._rowwise_scale_inv, compute_tensor._columnwise_scale_inv)
    gathered_scales = (tensor_view._rowwise_scale_inv, tensor_view._columnwise_scale_inv)
    assert all(a.data_ptr() != b.data_ptr() for a, b in zip(installed, gathered_scales))

    for padded, compact in zip(installed, gathered_scales):
        rows, cols = compact.shape
        padded[rows:, :].fill_(127)
        padded[:rows, cols:].fill_(127)

    main_weight.local_buffer.normal_()
    quantized.quantize_(main_weight)
    tensor_view = quantized.redistribute([Replicate()]).get_tensor_view(0)
    update_mxfp8_tensor(tensor_view, compute_tensor, keep_scale_addresses=keep_scale_addresses)
    scales = (compute_tensor._rowwise_scale_inv, compute_tensor._columnwise_scale_inv)
    assert all((scale is old) == keep_scale_addresses for scale, old in zip(scales, installed))
    for padded, compact in zip(scales, gathered_scales):
        rows, cols = compact.shape
        assert not padded[rows:, :].count_nonzero()
        assert not padded[:rows, cols:].count_nonzero()
    reference = quantizer(main_weight.redistribute([Replicate()]).get_tensor_view(0))
    for layout, inner_dim in (("TN", 64), ("NN", 32)):
        activation = quantizer(torch.randn((64, inner_dim), device=device))
        actual = general_gemm(compute_tensor, activation, out_dtype=torch.bfloat16, layout=layout)[
            0
        ]
        expected = general_gemm(reference, activation, out_dtype=torch.bfloat16, layout=layout)[0]
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_quantized_dbuffer_redistributes_every_plane(distributed_setup):
    """Redistribution shards into a destination and gathers every plane back."""
    if distributed_setup.world_size < 2:
        pytest.skip("QuantizedDBuffer redistribution requires at least two ranks.")

    mesh = init_device_mesh(distributed_setup.device.type, (distributed_setup.world_size,))
    shapes = [(64, 64)]
    source = QuantizedDBuffer.empty(mesh, [Replicate()], shapes, distributed_setup.device)
    for plane in source.planes:
        shard_size = plane.local_buffer.numel() // mesh.size()
        plane.local_buffer.copy_(
            torch.arange(plane.local_buffer.numel(), device=plane.device) // shard_size
        )
    destination = QuantizedDBuffer.empty(mesh, [BlockAtomic(32)], shapes, distributed_setup.device)
    result = source.redistribute([BlockAtomic(32)], out=destination)
    assert result is destination

    gathered = result.redistribute([Replicate()])
    assert gathered.placements == (Replicate(),)
    for actual, expected in zip(gathered.planes, source.planes):
        torch.testing.assert_close(actual.local_buffer, expected.local_buffer)


@pytest.mark.parametrize("rowwise", [True, False], ids=["rowwise", "columnwise"])
def test_quantized_dbuffer_redistributes_selected_planes(distributed_setup, rowwise):
    """Selecting rowwise or columnwise planes gathers only those planes.

    Compute tensors carry only allocated planes, with a quantizer advertising the
    same usages.
    """
    columnwise = not rowwise
    if distributed_setup.world_size < 2:
        pytest.skip("QuantizedDBuffer redistribution requires at least two ranks.")

    device = distributed_setup.device
    mesh = init_device_mesh(device.type, (distributed_setup.world_size,))
    shapes = [(128, 64), (32, 128)]
    source = QuantizedDBuffer.empty(mesh, [BlockAtomic(32)], shapes, device)
    for index, plane in enumerate(source.planes):
        plane.local_buffer.fill_(index * mesh.size() + mesh.get_local_rank())
    expected = source.redistribute([Replicate()])
    destination = QuantizedDBuffer.empty(mesh, [Replicate()], shapes, device)
    sentinel = 255
    for plane in destination.planes:
        plane.local_buffer.fill_(sentinel)

    result = source.redistribute(
        [Replicate()], out=destination, rowwise=rowwise, columnwise=columnwise
    )
    assert result is destination
    selected = destination.planes_for(rowwise=rowwise, columnwise=columnwise)
    for actual, reference in zip(destination.planes, expected.planes):
        if any(actual is plane for plane in selected):
            torch.testing.assert_close(actual.local_buffer, reference.local_buffer)
        else:
            assert actual.local_buffer.eq(sentinel).all()

    # Release the unselected planes, as unsharding does, so compute tensors omit them.
    for plane in destination.planes_for(rowwise=not rowwise, columnwise=not columnwise):
        plane.release_storage()
    assert destination.is_rowwise_allocated == rowwise
    assert destination.is_columnwise_allocated == columnwise
    for index in range(len(shapes)):
        tensor = destination.get_tensor_view(index)
        assert tensor.shape == shapes[index]
        assert (tensor._rowwise_data is not None) == rowwise
        assert (tensor._rowwise_scale_inv is not None) == rowwise
        assert (tensor._columnwise_data is not None) == columnwise
        assert (tensor._columnwise_scale_inv is not None) == columnwise
        # TE's primary-weight path requests the quantizer's usages from the tensor.
        assert tensor._quantizer.rowwise_usage == rowwise
        assert tensor._quantizer.columnwise_usage == columnwise

    with pytest.raises(NotImplementedError, match="requires every plane"):
        source.redistribute([Replicate()], rowwise=rowwise, columnwise=columnwise)
    destination.release_storage()
    with pytest.raises(RuntimeError, match="no allocated"):
        destination.get_tensor_view(0)


@requires_mxfp8
@pytest.mark.parametrize("rowwise", [True, False], ids=["rowwise", "columnwise"])
def test_quantized_dbuffer_partial_updated_tensor_supports_gemm(distributed_setup, rowwise):
    """Compute tensors carrying only gathered rowwise or columnwise planes support their GEMMs.

    Forward GEMMs (TN) read rowwise planes and backward data-gradient GEMMs (NN)
    read columnwise planes. The (64, 64) and (32, 64) shapes need padded scales.
    """
    columnwise = not rowwise
    device = distributed_setup.device
    mesh = init_device_mesh(device.type, (distributed_setup.world_size,))
    shapes = [(128, 128), (64, 64), (32, 64)]
    quantized = QuantizedDBuffer.empty(mesh, [BlockAtomic(32)], shapes, device)
    main_weight = DBuffer(
        mesh, [BlockAtomic(32)], quantized.rowwise_data.layout, torch.float32, device
    )
    torch.manual_seed(1234 + distributed_setup.rank)
    main_weight.local_buffer.normal_()
    quantized.quantize_(main_weight)
    gathered = QuantizedDBuffer.empty(mesh, [Replicate()], shapes, device)
    quantized.redistribute([Replicate()], out=gathered, rowwise=rowwise, columnwise=columnwise)
    # Release the unselected planes, as unsharding does, so compute tensors omit them.
    for plane in gathered.planes_for(rowwise=not rowwise, columnwise=not columnwise):
        plane.release_storage()
    gathered_main = main_weight.redistribute([Replicate()])

    quantizer = MXFP8Quantizer(tex.DType.kFloat8E4M3)
    for index, shape in enumerate(shapes):
        tensor_view = gathered.get_tensor_view(index)
        compute_tensor = tensor_view.detach()
        update_mxfp8_tensor(tensor_view, compute_tensor)
        reference = quantizer(gathered_main.get_tensor_view(index))
        layout, inner_dim = ("TN", shape[1]) if rowwise else ("NN", shape[0])
        activation = quantizer(torch.randn((64, inner_dim), device=device))
        actual = general_gemm(compute_tensor, activation, out_dtype=torch.bfloat16, layout=layout)
        expected = general_gemm(reference, activation, out_dtype=torch.bfloat16, layout=layout)
        torch.testing.assert_close(actual[0], expected[0], rtol=0, atol=0)


def test_quantized_dbuffer_is_alias_of(distributed_setup):
    """Views alias every plane across storage release; independent buffers do not."""
    mesh = init_device_mesh(distributed_setup.device.type, (distributed_setup.world_size,))
    source = QuantizedDBuffer.empty(
        mesh, [Replicate()], [(128, 64), (32, 128)], distributed_setup.device
    )
    view = source.view([BlockAtomic(32)])
    separate = QuantizedDBuffer.empty(
        mesh, [Replicate()], [(128, 64), (32, 128)], distributed_setup.device
    )

    assert source.is_alias_of(view)
    assert view.is_alias_of(source)
    assert not source.is_alias_of(separate)
    assert not source.is_alias_of(source.rowwise_data)
    assert not source.rowwise_data.is_alias_of(source)

    source.release_storage()
    separate.release_storage()
    assert source.is_alias_of(view)
    assert not source.is_alias_of(separate)

    source.reallocate_storage()
    assert source.is_alias_of(view)
    assert not source.is_alias_of(separate)


@pytest.mark.parametrize("mesh_axis", ["dp", "local"])
def test_quantized_dbuffer_can_redistribute_locally(distributed_setup, mesh_axis):
    """Replication can be sliced locally; gathering shards requires a singleton mesh."""
    mesh = init_device_mesh(
        distributed_setup.device.type,
        (distributed_setup.world_size, 1),
        mesh_dim_names=("dp", "local"),
    )[mesh_axis]
    source = QuantizedDBuffer.empty(
        mesh, [Replicate()], [(128, 64), (32, 128)], distributed_setup.device
    )
    view = source.view([BlockAtomic(32)])

    assert source.can_redistribute_locally([Replicate()])
    assert source.can_redistribute_locally([BlockAtomic(32)])
    assert view.can_redistribute_locally([BlockAtomic(32)])
    assert view.can_redistribute_locally([Replicate()]) == (mesh.size() == 1)


def test_quantized_dbuffer_view_shares_every_plane(distributed_setup):
    """A sharded view aliases exactly this rank's slice of each replicated plane."""
    mesh = init_device_mesh(distributed_setup.device.type, (distributed_setup.world_size,))
    source = QuantizedDBuffer.empty(
        mesh, [Replicate()], [(128, 64), (32, 128)], distributed_setup.device
    )
    for plane in source.planes:
        plane.local_buffer.zero_()
    assert source.view([Replicate()]) is source

    view = source.view([BlockAtomic(32)])
    assert view.view([BlockAtomic(32)]) is view
    for index, (actual, original) in enumerate(zip(view.planes, source.planes)):
        assert actual.placements == ((RowAtomic(),) if index == 3 else (BlockAtomic(32),))
        chunks = original.local_buffer.view(mesh.size(), -1)
        expected = chunks[mesh.get_local_rank()]
        assert actual.local_buffer.shape == expected.shape
        assert actual.local_buffer.data_ptr() == expected.data_ptr()

        actual.local_buffer.fill_(index + 1)
        assert expected.eq(index + 1).all()
        for rank in range(mesh.size()):
            if rank != mesh.get_local_rank():
                assert chunks[rank].eq(0).all()


@pytest.mark.parametrize("use_out", [False, True])
@pytest.mark.parametrize(
    "shard_layout", [ShardLayout.PADDED, ShardLayout.UNPADDED], ids=["padded", "unpadded"]
)
def test_quantized_dbuffer_allgathers_every_plane(distributed_setup, use_out, shard_layout):
    """All-gather preserves rank order in every plane, with or without an output buffer.

    Unpadded planes have unequal, possibly empty, rank segments; the scale planes
    follow the data partition in 32x smaller coordinates.
    """
    if distributed_setup.world_size < 2:
        pytest.skip("QuantizedDBuffer all-gather requires at least two ranks.")
    mesh = init_device_mesh(distributed_setup.device.type, (distributed_setup.world_size,))
    shapes = [(96, 64), (32, 128)]
    source = QuantizedDBuffer.empty(
        mesh, [BlockAtomic(32)], shapes, distributed_setup.device, shard_layout=shard_layout
    )
    data_layout = source.rowwise_data.layout
    assert source.columnwise_data.layout == data_layout
    assert data_layout.has_equal_shard_sizes == (shard_layout is ShardLayout.PADDED)
    if shard_layout is ShardLayout.UNPADDED:
        assert data_layout.size == 96 * 64 + 32 * 128

    for index, plane in enumerate(source.planes):
        plane.local_buffer.fill_(index * mesh.size() + mesh.get_local_rank())
    if use_out:
        destination = QuantizedDBuffer.empty(
            mesh, [Replicate()], shapes, distributed_setup.device, shard_layout=shard_layout
        )
        result = source.allgather(0, out=destination)
        assert result is destination
    else:
        result = source.allgather(0)

    for index, plane in enumerate(result.planes):
        assert plane.placements == (Replicate(),)
        layout = plane.layout
        for rank in range(mesh.size()):
            chunk = plane.local_buffer.narrow(
                0, layout.rank_to_offset[rank], layout.rank_size(rank)
            )
            assert chunk.eq(index * mesh.size() + rank).all()


@pytest.mark.parametrize("use_out", [False, True])
@pytest.mark.parametrize(
    "shard_layout", [ShardLayout.PADDED, ShardLayout.UNPADDED], ids=["padded", "unpadded"]
)
def test_quantized_dbuffer_allgathers_every_plane_on_2d_mesh(
    distributed_setup, use_out, shard_layout
):
    """Gather an axis iterator in every plane, allocating or reusing output."""
    world_size = distributed_setup.world_size
    if world_size < 2 or world_size % 2:
        pytest.skip("Requires an even world size of at least two.")
    mesh = init_device_mesh(distributed_setup.device.type, (2, world_size // 2))
    source = QuantizedDBuffer.empty(
        mesh,
        [BlockAtomic(32), BlockAtomic(32)],
        [(128, 64), (32, 128)],
        distributed_setup.device,
        shard_layout=shard_layout,
    )
    for index, plane in enumerate(source.planes):
        values = (
            torch.arange(plane.local_buffer.numel(), device=plane.device) + plane.offset + index
        )
        plane.local_buffer.copy_(values % 251)
    # A one-shot iterator must be reusable across all four planes.
    if use_out:
        out = QuantizedDBuffer.empty(
            mesh,
            [Replicate(), Replicate()],
            [(128, 64), (32, 128)],
            distributed_setup.device,
            shard_layout=shard_layout,
        )
        result = source.allgather(iter((0, 1)), out=out)
        assert result is out
    else:
        out = source.allgather(iter((0, 1)))
    for index, plane in enumerate(out.planes):
        assert plane.placements == (Replicate(), Replicate())
        expected = (
            (torch.arange(plane.local_buffer.numel(), device=plane.device) + index) % 251
        ).to(plane.dtype)
        torch.testing.assert_close(plane.local_buffer, expected, rtol=0, atol=0)

    if use_out:
        # Reuse the gather plans after releasing/reallocating the destination storage.
        for plane in out.planes:
            plane.release_storage()
            plane.reallocate_storage()
        source.allgather(iter((0, 1)), out=out)
        for index, plane in enumerate(out.planes):
            expected = (
                (torch.arange(plane.local_buffer.numel(), device=plane.device) + index) % 251
            ).to(plane.dtype)
            torch.testing.assert_close(plane.local_buffer, expected, rtol=0, atol=0)
        # A different destination must not reuse views into the first destination.
        replacement = QuantizedDBuffer.empty(
            mesh,
            [Replicate(), Replicate()],
            [(128, 64), (32, 128)],
            distributed_setup.device,
            shard_layout=shard_layout,
        )
        source.allgather(iter((0, 1)), out=replacement)
        for actual, reference in zip(replacement.planes, out.planes):
            torch.testing.assert_close(actual.local_buffer, reference.local_buffer, rtol=0, atol=0)
