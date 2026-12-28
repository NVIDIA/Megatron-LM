# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Zigzag DSv4 THD attention on single and packed documents.

CPU tests compare each rank's rows, causal keys, halos and gradients with the full sequence.
CUDA tests check the CuTe maps and run real CP attention against contiguous and CP1 references.
"""

import os
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from megatron.core.transformer.experimental_attention_variant import dsa_layout
from megatron.core.transformer.experimental_attention_variant.csa import (
    _pool_compressor_values,
    unfused_compressed_sparse_attn,
)
from megatron.core.transformer.experimental_attention_variant.csa_utils import (
    cp_utils,
    packed_layout,
    thd_layout_kernels,
)

_ROPE_CONFIG = SimpleNamespace(
    apply_rope_fusion=False, rotary_interleaved=False, multi_latent_attention=False
)


def _cu(total, device="cpu"):
    return torch.tensor([0, total], dtype=torch.int32, device=device)


def _zigzag_rows(cp_rank, cp_size, segment_rows, device="cpu"):
    """Use MCore's THD partition as an independent oracle for the DSv4 implementation."""
    total = 2 * cp_size * segment_rows
    return dsa_layout.build_packed_allgather_cp_local_positions_from_host(
        [0, total], cp_size, cp_rank, torch.device(device)
    ).long()


def _halo_rows(starts, d_window, device="cpu"):
    """Global rows of the left windows of the given segment starts (negative: no row)."""
    return torch.cat([torch.arange(start - d_window, start, device=device) for start in starts])


def _take_rows(values, rows):
    """values[rows] with zero rows for negative row ids; differentiable."""
    padded = torch.cat((values.new_zeros((1,) + tuple(values.shape[1:])), values))
    return padded.index_select(0, torch.where(rows >= 0, rows + 1, 0).long())


def _use_host_maps(monkeypatch):
    """Run layout construction with the PyTorch oracles in place of the CuTe launches."""
    monkeypatch.setattr(thd_layout_kernels, "_require_cute", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        thd_layout_kernels, "_compressor_row_maps", packed_layout.compressor_row_maps_reference
    )
    monkeypatch.setattr(
        thd_layout_kernels, "_compressor_rank_rows", packed_layout.compressor_rank_rows_reference
    )


@pytest.fixture
def cpu_layout_kernels(monkeypatch):
    _use_host_maps(monkeypatch)


def _expected_keys(position, window, ratio, total):
    """Number window keys by token position and complete blocks from total onwards."""
    keys = list(range(max(0, position - window + 1), position + 1))
    if ratio > 1:
        keys.extend(range(total, total + (position + 1) // ratio))
    return keys


def _compressed_kwargs(compressor):
    if compressor is None:
        return {}
    return dict(
        cu_seqlens_compressed=compressor.cu_seqlens_compressed,
        seq_to_rank_row=compressor.seq_to_rank_row,
        compressed_rows=compressor.cp_size * compressor.group_ids.numel(),
    )


@pytest.mark.parametrize("cp_size", [2, 4, 8, 64])
@pytest.mark.parametrize("segment_rows", [128, 256])
def test_zigzag_segments_partition_rows_like_mcore_zigzag(cp_size, segment_rows):
    """Every row is held once; the order matches MCore's per-sequence zigzag partition."""
    total = 2 * cp_size * segment_rows
    partitions = []
    for rank in range(cp_size):
        size, starts = cp_utils.thd_cp_zigzag_segments(2 * segment_rows, rank, cp_size)
        rows = torch.cat([torch.arange(start, start + size) for start in starts])
        assert torch.equal(rows, _zigzag_rows(rank, cp_size, segment_rows))
        partitions.append(rows)
    assert torch.equal(torch.cat(partitions).sort().values, torch.arange(total))


def test_zigzag_segments_reject_odd_rows():
    with pytest.raises(ValueError, match="even number of local rows"):
        cp_utils.thd_cp_zigzag_segments(255, 0, 2)


@pytest.mark.parametrize("cp_size", [2, 4, 64])
@pytest.mark.parametrize("compress_ratio,window", [(128, 128), (0, 128), (8, 12)])
def test_zigzag_layout_positions(cpu_layout_kernels, cp_size, compress_ratio, window):
    """q positions cover [A | B]; kv positions cover [halo_A | halo_B | A | B]."""
    d_window = max(compress_ratio, window)
    segment_rows = 128 if compress_ratio != 8 else 16
    local_rows = 2 * segment_rows
    total = cp_size * local_rows
    cu = _cu(total)
    for cp_rank in range(cp_size):
        layout = cp_utils.build_dsv4_zigzag_cp_layout(
            cu, cp_rank, cp_size, local_rows, compress_ratio, window
        )
        rows = _zigzag_rows(cp_rank, cp_size, segment_rows)
        assert layout.segment_rows == segment_rows
        assert layout.d_window == d_window
        assert layout.segment_starts == (int(rows[0]), int(rows[segment_rows]))
        assert torch.equal(layout.q_position_ids.long(), rows)
        halo = _halo_rows(layout.segment_starts, d_window)
        expected_kv = torch.cat((halo.clamp_min(0), rows))
        assert torch.equal(layout.kv_position_ids.long(), expected_kv)
        assert (layout.compressor_layout is None) == (compress_ratio <= 1)


@pytest.mark.parametrize("cp_size,segment_rows,ratio", [(4, 260, 128), (16, 32, 0)])
def test_single_document_zigzag_falls_back_to_packed_layout(cp_size, segment_rows, ratio):
    """An unused metadata slot must not change how a valid document is partitioned."""
    local_rows = 2 * segment_rows
    total = local_rows * cp_size
    for rank in range(cp_size):
        group = SimpleNamespace(size=lambda: cp_size, rank=lambda: rank)
        layouts = [
            cp_utils.get_dsv4_zigzag_cp_layout(
                None, torch.tensor(bounds, dtype=torch.int32), group, local_rows, ratio, 128, None
            )
            for bounds in ([0, total], [0, total, total])
        ]
        single, padded = layouts
        assert isinstance(single, cp_utils.PackedZigzagLayout)
        assert torch.equal(single.q_position_ids.long(), _zigzag_rows(rank, cp_size, segment_rows))
        assert torch.equal(single.kv_position_ids, padded.kv_position_ids)
        assert torch.equal(single.row_geometry, padded.row_geometry)
        assert single.send_splits == padded.send_splits and single.recv_splits == padded.recv_splits
        assert torch.equal(single.send_indices, padded.send_indices)
        assert torch.equal(single.recv_order, padded.recv_order)


def test_packed_zigzag_has_no_compressed_keys_when_every_document_is_short():
    """Two short documents never combine into one 128-token compression group."""
    for rank in range(4):
        group = SimpleNamespace(size=lambda: 4, rank=lambda: rank)
        cu = torch.tensor([0, 64, 128], dtype=torch.int32)
        layout = cp_utils.get_dsv4_zigzag_cp_layout(None, cu, group, 32, 128, 128, None)
        compressor = layout.compressor_layout
        assert compressor.cu_seqlens_compressed.tolist() == [0, 0, 0]
        assert compressor.seq_to_rank_row.numel() == 0
        assert compressor.seq_to_rank_row.dtype == torch.int32
        assert compressor.seq_to_rank_row.stride() == (1,)
        assert compressor.requires_split_projection
        assert compressor.group_ids.tolist() == [-1]
        assert (compressor.compact_to_source == -1).all()
        assert (compressor.source_to_compact == -1).all()
        assert layout.kv_position_ids.numel() == layout.halo_rows + 32
        halo = torch.arange(layout.halo_rows)
        assert torch.equal(compressor.compressor_boundary(halo), halo)


def test_zigzag_layout_is_cached_per_microbatch(cpu_layout_kernels):
    """Layers of one microbatch share one layout; graphs and new microbatches rebuild it."""
    group = SimpleNamespace(size=lambda: 4, rank=lambda: 1)
    eager = SimpleNamespace(cuda_graph_impl="none")
    packed = SimpleNamespace()
    cu = _cu(4 * 512)

    def get(params, ratio=128, config=eager):
        return cp_utils.get_dsv4_zigzag_cp_layout(params, cu, group, 512, ratio, 128, config)

    first = get(packed)
    assert isinstance(first, cp_utils.DSv4ZigzagCpLayout)
    assert get(packed) is first and get(SimpleNamespace()) is not first
    assert first.q_position_ids._do_not_offload
    assert first.compressor_layout is not None and get(packed, ratio=0).compressor_layout is None
    graph_packed = SimpleNamespace()
    graphs = SimpleNamespace(cuda_graph_impl="transformer_engine")
    graph_layout = get(graph_packed, config=graphs)
    assert get(graph_packed, config=graphs) is not graph_layout
    assert torch.equal(graph_layout.q_position_ids, first.q_position_ids)


@pytest.mark.parametrize(
    "cu_values,local_rows,ratio,error,match",
    [
        ([0, 256, 512], 256, 128, NotImplementedError, "one sequence per pack"),
        ([0, 512], 255, 128, ValueError, "two equal chunks"),
        ([0, 512], 128, 128, ValueError, "two equal chunks"),
        ([0, 768], 384, 128, ValueError, "whole compression blocks"),
        ([0, 1024], 512, 4, NotImplementedError, "ratio-4"),
    ],
    ids=["multi-sequence", "odd-rows", "chunk-below-window", "misaligned-chunk", "ratio-4"],
)
def test_zigzag_layout_fails_closed(cu_values, local_rows, ratio, error, match):
    """Unsupported packs raise before any kernel launch (no CuTe on CPU)."""
    cu = torch.tensor(cu_values, dtype=torch.int32)
    with pytest.raises(error, match=match):
        cp_utils.build_dsv4_zigzag_cp_layout(cu, 0, 2, local_rows, ratio, 128)


def test_zigzag_layout_rejects_a_pack_shorter_than_the_cp_rows(cpu_layout_kernels):
    with pytest.raises(RuntimeError, match="local_rows \\* cp_size"):
        cp_utils.build_dsv4_zigzag_cp_layout(_cu(1000), 0, 2, 512, 128, 128)


@pytest.mark.parametrize(
    "lengths,ratio,cp_size,global_start_rank",
    [((1024,), 128, 4, 0), ((1024,), 128, 4, 2), ((300, 724), 128, 4, 1), ((60, 30, 102), 8, 3, 1)],
)
def test_row_map_oracles_match_compaction_oracle(lengths, ratio, cp_size, global_start_rank):
    """The new row-map oracles agree with the existing torch compaction oracle."""
    cu = torch.tensor([0] + torch.tensor(lengths).cumsum(0).tolist(), dtype=torch.int32)
    local_rows = sum(lengths) // cp_size
    global_start = global_start_rank * local_rows
    d_comp, c_cap = thd_layout_kernels._cp_compressor_capacity(local_rows, ratio)
    maps = packed_layout.compressor_row_maps_reference(
        cu, global_start, local_rows, ratio, d_comp, c_cap
    )
    rank_rows = packed_layout.compressor_rank_rows_reference(
        cu, maps[6], local_rows, cp_size, ratio, d_comp, c_cap
    )
    hidden = torch.arange(1, local_rows + 1, dtype=torch.float64).unsqueeze(1)
    boundary = torch.arange(-d_comp, 0, dtype=torch.float64).unsqueeze(1)
    gathered, group_ids, positions, comp_cu, row_map = packed_layout._compact_compressor_input(
        hidden, boundary, cu, global_start, ratio, d_comp, c_cap, cp_size
    )
    assert torch.equal(maps[2], group_ids.int())
    assert torch.equal(maps[3], positions.int())
    assert torch.equal(maps[6], comp_cu.int())
    assert torch.equal(rank_rows, row_map.int())
    source = torch.cat((boundary, hidden)).squeeze(1)
    from_map = torch.where(maps[0] >= 0, source[maps[0].clamp_min(0).long()], 0)
    assert torch.equal(from_map, gathered.squeeze(1))


def _check_inverse_maps(forward, inverse):
    for source, target in ((forward, inverse), (inverse, forward)):
        valid = torch.where(source >= 0)[0]
        assert torch.equal(target[source[valid].long()].long(), valid)


@pytest.mark.parametrize(
    "cp_size,segment_rows,ratio", [(2, 128, 128), (4, 256, 128), (8, 128, 128), (64, 128, 128)]
)
def test_zigzag_compressor_layout_owns_every_block_once(
    cpu_layout_kernels, cp_size, segment_rows, ratio
):
    """Each compression block is pooled from its own rows in exactly one owner slot."""
    total = 2 * cp_size * segment_rows
    cu = _cu(total)
    d_comp, c_cap = thd_layout_kernels._cp_compressor_capacity(segment_rows, ratio)
    block_ids, local_only = [], []
    for cp_rank in range(cp_size):
        _, starts = cp_utils.thd_cp_zigzag_segments(2 * segment_rows, cp_rank, cp_size)
        layout = thd_layout_kernels.build_cp_zigzag_compressor_layout(
            cu, starts, segment_rows, cp_size, ratio
        )
        assert layout.boundary_rows == 2 * d_comp
        assert layout.requires_split_projection
        # A wider attention window contributes only the suffix of each halo.
        halo = _halo_rows(starts, d_comp + 7)
        assert torch.equal(layout.compressor_boundary(halo), _halo_rows(starts, d_comp))
        assert layout.global_start == starts[0]
        assert layout.group_ids.shape == (2 * c_cap,)
        assert torch.equal(layout.local_cu_seqlens, torch.tensor([0, 1, 2]) * c_cap * ratio)
        assert torch.equal(layout.local_cu_seqlens_compressed, torch.tensor([0, 1, 2]) * c_cap)
        assert torch.equal(layout.cu_seqlens_compressed, torch.tensor([0, total // ratio]))
        _check_inverse_maps(layout.compact_to_source, layout.source_to_compact)
        # Global row of each merged source row [halo_A[-dc:] | halo_B[-dc:] | A | B].
        source_rows = torch.cat(
            (_halo_rows(starts, d_comp), _zigzag_rows(cp_rank, cp_size, segment_rows))
        )
        valid = layout.group_ids >= 0
        sources = layout.compact_to_source.view(-1, ratio)
        assert (sources[~valid] < 0).all() and (layout.position_ids[~valid] == 0).all()
        first = layout.group_ids[valid] * ratio
        assert torch.equal(layout.position_ids[valid], first)
        assert (sources[valid] >= 0).all()
        assert torch.equal(source_rows[sources[valid].long()], first[:, None] + torch.arange(ratio))
        block_ids.append(layout.group_ids)
        local_only.append((sources >= 2 * d_comp).all(dim=1))

    # The gather map must choose a local block, never a duplicate from the halo.
    owners = layout.seq_to_rank_row.long()
    assert (owners >= 0).all() and torch.cat(local_only)[owners].all()
    assert torch.equal(torch.cat(block_ids)[owners], torch.arange(total // ratio))


def test_zigzag_rank_rows_remap_matches_brute_force():
    cp_size, capacity = 4, 5
    physical = torch.arange(2 * cp_size * capacity, dtype=torch.int32).view(cp_size, 2, capacity)
    # Read the first segment of every rank, then the second segments in reverse rank order.
    logical = torch.cat((physical[:, 0], physical[:, 1].flip(0))).flatten()
    virtual = torch.arange(physical.numel(), dtype=torch.int32)
    sentinel = torch.tensor([-1], dtype=torch.int32)
    remapped = thd_layout_kernels.cp_zigzag_rank_rows(
        torch.cat((virtual, sentinel)), cp_size, capacity
    )
    assert remapped.dtype == torch.int32
    assert torch.equal(remapped, torch.cat((logical, sentinel)))


def test_zigzag_compressor_layout_rejects_non_zigzag_starts(cpu_layout_kernels):
    with pytest.raises(ValueError, match="not the zigzag chunks"):
        thd_layout_kernels.build_cp_zigzag_compressor_layout(_cu(1024), (0, 256), 128, 4, 128)


@pytest.mark.parametrize(
    "cp_size,segment_rows,ratio,window",
    [
        (2, 128, 128, 128),
        (4, 256, 128, 128),
        (8, 128, 128, 128),
        (64, 128, 128, 128),
        (4, 16, 8, 12),
        (2, 32, 0, 16),
    ],
)
@pytest.mark.parametrize("output_alignment", [1, 64])
def test_zigzag_attention_indices_match_contiguous_keys(
    cpu_layout_kernels, cp_size, segment_rows, ratio, window, output_alignment
):
    """Every zigzag row sees the same keys, in the same order, as the causal reference."""
    total = 2 * cp_size * segment_rows
    cu = _cu(total)
    d_window = cp_utils.dsv4_cp_window_rows(ratio, window)
    compressed_width = total // ratio if ratio > 1 else 0
    for cp_rank in range(cp_size):
        layout = cp_utils.build_dsv4_zigzag_cp_layout(
            cu, cp_rank, cp_size, 2 * segment_rows, ratio, window
        )
        kwargs = _compressed_kwargs(layout.compressor_layout)
        indices, lengths, _, _ = packed_layout._build_attention_indices(
            cu,
            layout.segment_starts[0],
            2 * segment_rows,
            d_window,
            window,
            ratio,
            compressed_width,
            output_alignment=output_alignment,
            **layout.attention_index_kwargs(),
            **kwargs,
        )
        assert indices.shape[1] % output_alignment == 0

        # Translate every physical slot to its global key. A dummy slot must never be used.
        rows = _zigzag_rows(cp_rank, cp_size, segment_rows)
        blocks = torch.full((kwargs.get("compressed_rows", 0),), -2)
        if compressed_width:
            slots = layout.compressor_layout.seq_to_rank_row.long()
            assert slots.min() >= 0 and slots.unique().numel() == compressed_width
            blocks[slots] = total + torch.arange(compressed_width)
        physical_keys = torch.cat((_halo_rows(layout.segment_starts, d_window), rows, blocks))
        for i, position in enumerate(rows.tolist()):
            expected = _expected_keys(position, window, ratio, total)
            valid = indices[i][indices[i] >= 0].long()
            assert physical_keys[valid].tolist() == expected, f"rank {cp_rank} row {position}"
            assert int(lengths[i]) == len(expected)


def test_contiguous_attention_indices_unchanged_by_segment_support():
    """The oracle's one-segment path is unchanged (defaults reproduce the old formula)."""
    cu = torch.tensor([0, 100, 256], dtype=torch.int32)
    seq_to_rank_row = torch.arange(32, dtype=torch.int32).flip(0)
    args = (cu, 64, 64, 8, 6, 8, 12)
    kwargs = dict(
        cu_seqlens_compressed=torch.tensor([0, 12, 32], dtype=torch.int32),
        seq_to_rank_row=seq_to_rank_row,
        compressed_rows=32,
    )
    indices, lengths, _, _ = packed_layout._build_attention_indices(*args, **kwargs)
    rows = torch.arange(64, 128)
    window = torch.maximum(rows - 5, torch.where(rows >= 100, 100, 0))[:, None] + torch.arange(6)
    expected_window = torch.where(window <= rows[:, None], window - 64 + 8, -1)
    assert torch.equal(indices[:, :6], expected_window.int())
    assert int(indices[:, 6:].max()) < 8 + 64 + 32


def _check_halo_exchange(group, window, segment_rows, width, device, dtype, seed):
    """Check the peer buffers and the exact return of their gradients to local rows."""
    rank, size = group.rank(), group.size()
    total = 2 * size * segment_rows
    generator = torch.Generator(device=device).manual_seed(seed)
    options = dict(device=device, dtype=dtype, generator=generator)
    full = torch.randn(total, width, **options)
    grads = torch.randn(size, 2 * window, width, **options)
    rows = _zigzag_rows(rank, size, segment_rows, device)
    local = full[rows].unsqueeze(1).requires_grad_()
    layout = cp_utils.build_dsv4_zigzag_cp_layout(
        _cu(total, device), rank, size, 2 * segment_rows, 0, window
    )
    halo = layout.exchange(local, group)
    assert layout.halo_rows == 2 * window
    assert halo.shape == (layout.halo_rows, 1, width)
    halo.squeeze(1).backward(grads[rank])

    expected = torch.zeros_like(full)
    for peer in range(size):
        starts = _zigzag_rows(peer, size, segment_rows)[::segment_rows].tolist()
        source = _halo_rows(starts, window, device)
        if peer == rank:
            assert torch.equal(halo.squeeze(1), _take_rows(full, source))
        valid = source >= 0
        expected[source[valid]] += grads[peer, valid]
    assert torch.equal(local.grad.squeeze(1), expected[rows])


def _zigzag_exchange_worker(rank, world_size, store_path):
    dist.init_process_group(
        "gloo", init_method=f"file://{store_path}", rank=rank, world_size=world_size
    )
    try:
        for window, segment_rows in ((4, 4), (3, 8)):
            _check_halo_exchange(
                dist.group.WORLD, window, segment_rows, 5, "cpu", torch.float64, 1234
            )
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("world_size", [2, 4])
def test_zigzag_boundary_exchange_gloo(tmp_path, world_size):
    """Exercise both whole-chunk and partial halos on each process group."""
    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip("gloo is not available")
    mp.spawn(_zigzag_exchange_worker, args=(world_size, str(tmp_path / "store")), nprocs=world_size)


@pytest.mark.parametrize("inverse", [False, True])
def test_unfused_rope_position_ids_match_global_start(inverse):
    """Explicit positions reproduce the consecutive-interval path, forward and backward."""
    torch.manual_seed(5)
    cu = torch.tensor([0, 9, 30], dtype=torch.int32)
    freqs = torch.randn(32, 1, 1, 4, dtype=torch.float64)
    x = torch.randn(7, 2, 8, dtype=torch.float64)
    expected_x = x.clone().requires_grad_(True)
    expected = cp_utils.apply_thd_cp_local_rope_unfused(
        expected_x, freqs, 4, 4, cu, 5, _ROPE_CONFIG, inverse=inverse
    )
    positions = cp_utils.thd_cp_position_ids(cu, 5, 7)
    actual_x = x.clone().requires_grad_(True)
    actual = cp_utils.apply_thd_cp_local_rope_unfused(
        actual_x, freqs, 4, 4, cu, None, _ROPE_CONFIG, inverse=inverse, position_ids=positions
    )
    grad = torch.randn_like(expected)
    expected.backward(grad)
    actual.backward(grad)
    assert torch.equal(actual, expected)
    assert torch.equal(actual_x.grad, expected_x.grad)


def test_rope_helpers_require_one_row_source(monkeypatch):
    x = torch.zeros(4, 1, 8)
    cu = _cu(8)
    with pytest.raises(ValueError, match="exactly one of global_start"):
        cp_utils.apply_thd_cp_local_rope_unfused(
            x, torch.zeros(8, 1, 1, 4), 4, 4, cu, 0, _ROPE_CONFIG, position_ids=torch.arange(4)
        )
    with pytest.raises(ValueError, match="exactly one of global_start"):
        cp_utils.apply_thd_cp_local_rope_fused(x, None, None, 4, 4, cu, None)
    with pytest.raises(ValueError, match="must have shape"):
        cp_utils.apply_thd_cp_local_rope_fused(
            x, None, None, 4, 4, cu, None, position_ids=torch.arange(3)
        )

    calls = []

    def fake_fused(rope_input, *_args, **kwargs):
        calls.append(kwargs)
        return rope_input

    monkeypatch.setattr(cp_utils, "fused_mla_rope_inplace", fake_fused)
    positions = torch.arange(4, dtype=torch.int32)
    cp_utils.apply_thd_cp_local_rope_fused(x, None, None, 4, 4, cu, None, position_ids=positions)
    assert calls[-1]["position_ids"] is positions and "thd_global_start" not in calls[-1]


@pytest.mark.parametrize(
    "cp_size,segment_rows,ratio,window",
    [(2, 16, 8, 6), (4, 16, 8, 12), (2, 32, 16, 16), (4, 8, 0, 8), (8, 16, 16, 16)],
    ids=["cp2-r8-w6", "cp4-r8-w12", "cp2-r16-w16", "cp4-window-only", "cp8-r16-w16"],
)
def test_emulated_core_zigzag_matches_contiguous_and_reference(
    cpu_layout_kernels, cp_size, segment_rows, ratio, window
):
    """Compare outputs, dX and every projection gradient with an unpartitioned CPU oracle."""
    torch.manual_seed(1000 + cp_size * 31 + ratio)
    local_rows = 2 * segment_rows
    total = cp_size * local_rows
    cu = _cu(total)
    hidden, heads, nope, pos = 16, 2, 6, 4
    dim = nope + pos
    blocks = total // ratio if ratio else 0
    d_window = max(window, ratio)

    def projection(width):
        return (torch.randn(hidden, width, dtype=torch.float64) * hidden**-0.5).requires_grad_()

    wq, wkv = projection(heads * dim), projection(dim)
    wc, gate = projection(dim), projection(dim)
    ape = torch.randn(max(ratio, 1), dim, dtype=torch.float64, requires_grad=True)
    sink = torch.randn(heads, dtype=torch.float64, requires_grad=True)
    freq = 1.0 / (100.0 ** (torch.arange(0, pos, 2, dtype=torch.float64) / pos))
    angles = torch.outer(torch.arange(total, dtype=torch.float64), freq)
    freqs = torch.cat((angles, angles), dim=-1).view(total, 1, 1, pos)
    x = torch.randn(total, hidden, dtype=torch.float64, requires_grad=True)
    dy = torch.randn(total, heads, dim, dtype=torch.float64)
    inputs = dict(x=x, wq=wq, wkv=wkv, sink=sink)
    if blocks:
        inputs.update(wc=wc, gate=gate, ape=ape)

    def rope(values, positions, inverse=False):
        return cp_utils.apply_thd_cp_local_rope_unfused(
            values,
            freqs,
            nope,
            pos,
            cu,
            None,
            _ROPE_CONFIG,
            inverse=inverse,
            position_ids=positions,
        )

    def pool(source, positions):
        kv = (source @ wc).view(-1, ratio, dim)
        logits = (source @ gate).view(-1, ratio, dim) + ape
        return rope(_pool_compressor_values(kv, logits, x.dtype), positions)

    def attend(rows, kv, indices, positions):
        q = rope((x[rows] @ wq).view(-1, heads, dim), positions)
        out = unfused_compressed_sparse_attn(q, kv, sink, indices, softmax_scale=dim**-0.5)
        return rope(out.view_as(q), positions, inverse=True)

    def gradients(output):
        return dict(
            zip(inputs, torch.autograd.grad(output, tuple(inputs.values()), dy), strict=True)
        )

    # The oracle uses consecutive rows, complete blocks and logical causal keys only.
    positions = torch.arange(total, dtype=torch.int32)
    kv = rope(x @ wkv, positions)
    if blocks:
        kv = torch.cat((kv, pool(x, positions[::ratio])))
    indices = torch.full((total, window + blocks), -1, dtype=torch.int32)
    for row in range(total):
        keys = _expected_keys(row, window, ratio, total)
        indices[row, : len(keys)] = torch.tensor(keys)
    reference = attend(positions, kv, indices, positions)
    expected_grads = gradients(reference)

    outputs = []
    for partition in ("contiguous", "zigzag"):
        ranks, gathered = [], []
        for rank in range(cp_size):
            if partition == "zigzag":
                layout = cp_utils.build_dsv4_zigzag_cp_layout(
                    cu, rank, cp_size, local_rows, ratio, window
                )
                rows = _zigzag_rows(rank, cp_size, segment_rows)
                starts, compressor = layout.segment_starts, layout.compressor_layout
                q_pos, kv_pos = layout.q_position_ids, layout.kv_position_ids
                kwargs = layout.attention_index_kwargs()
            else:
                start = rank * local_rows
                starts, rows = (start,), torch.arange(start, start + local_rows)
                q_pos = positions[rows]
                kv_pos = cp_utils.thd_cp_position_ids(cu, start - d_window, local_rows + d_window)
                kwargs, compressor = {}, None
                if blocks:
                    compressor = thd_layout_kernels.build_cp_compressor_layout(
                        cu, start, local_rows, cp_size, ratio
                    )
            halo = _take_rows(x, _halo_rows(starts, d_window))
            if blocks:
                source = torch.cat((compressor.compressor_boundary(halo), x[rows]))
                gathered.append(
                    pool(_take_rows(source, compressor.compact_to_source), compressor.position_ids)
                )
            local_kv = rope(torch.cat((halo, x[rows])) @ wkv, kv_pos)
            ids, *_ = packed_layout._build_attention_indices(
                cu,
                starts[0],
                local_rows,
                d_window,
                window,
                ratio,
                blocks,
                **_compressed_kwargs(compressor),
                **kwargs,
            )
            ranks.append((rows, local_kv, ids, q_pos))

        by_rank = [
            attend(rows, torch.cat([local, *gathered]), ids, q_pos)
            for rows, local, ids, q_pos in ranks
        ]
        order = torch.argsort(torch.cat([rows for rows, *_ in ranks]))
        output = torch.cat(by_rank)[order]
        torch.testing.assert_close(output, reference, rtol=1e-6, atol=1e-6, msg=partition)
        for name, grad in gradients(output).items():
            torch.testing.assert_close(
                grad, expected_grads[name], rtol=1e-5, atol=1e-5, msg=f"{partition}/{name}"
            )
        outputs.append(output.detach())
    torch.testing.assert_close(*outputs, rtol=1e-6, atol=1e-6)


def _dsv4_config(**overrides):
    from megatron.core.transformer.transformer_config import MLATransformerConfig

    kwargs = dict(
        num_layers=4,
        hidden_size=256,
        num_attention_heads=16,
        use_cpu_initialization=True,
        add_bias_linear=False,
        q_lora_rank=64,
        kv_lora_rank=32,
        qk_head_dim=32,
        qk_pos_emb_head_dim=32,
        v_head_dim=64,
        output_projection_groups=8,
        output_projection_lora_rank=64,
        rope_type="rope",
        multi_latent_attention=True,
        experimental_attention_variant="dsv4_hybrid",
        csa_compress_ratios=[0, 128, 0, 128],
        csa_window_size=128,
        csa_dense_mode=True,
        dsa_kernel_backend="none",
        context_parallel_size=4,
        max_seqlen_per_dp_cp_rank=1024,
    )
    kwargs.update(overrides)
    return MLATransformerConfig(**kwargs)


_ZIGZAG = dict(cp_partition_mode="zigzag", dsv4_cp_zigzag=True)


@pytest.mark.parametrize(
    "overrides,error",
    [
        (dict(cp_partition_mode="contiguous"), None),
        (dict(cp_partition_mode="zigzag"), "requires cp_partition_mode='contiguous'"),
        (_ZIGZAG, None),
        (_ZIGZAG | dict(thd_max_packed_sequences=1), None),
        (dict(cp_partition_mode="contiguous", dsv4_cp_zigzag=True), "to be 'zigzag'"),
        (_ZIGZAG | dict(csa_compress_ratios=[0, 4, 128, 4]), "compress ratio 4"),
        (_ZIGZAG | dict(dsa_cp_balance_indexer=True), "dsa_cp_balance_indexer"),
        (_ZIGZAG | dict(delay_wgrad_compute=True), "delay_wgrad_compute"),
        (_ZIGZAG | dict(thd_max_packed_sequences=2), None),
        (_ZIGZAG | dict(sequence_packing_scheduler="dp_balanced"), None),
        (_ZIGZAG | dict(cuda_graph_impl="local"), "CUDA graphs"),
        (_ZIGZAG | dict(context_parallel_size=1), None),
    ],
    ids=[
        "default-contiguous",
        "zigzag-without-flag",
        "zigzag-with-flag",
        "zigzag-one-sequence",
        "flag-with-contiguous",
        "ratio-4",
        "balanced-indexer",
        "delay-wgrad",
        "multi-sequence-packs",
        "packing-scheduler",
        "cuda-graphs",
        "cp1-no-op",
    ],
)
def test_dsv4_cp_zigzag_config_guards(overrides, error):
    context = pytest.raises(ValueError, match=error) if error else nullcontext()
    with context:
        config = _dsv4_config(**overrides)
    if error is None and overrides.get("dsv4_cp_zigzag"):
        assert config.attention_cp_layout == config.linear_cp_layout == "zigzag"


def test_dsv4_cp_zigzag_flag_requires_dsv4():
    from megatron.core.transformer.transformer_config import TransformerConfig

    with pytest.raises(ValueError, match="experimental_attention_variant='dsv4_hybrid'"):
        TransformerConfig(num_layers=2, hidden_size=64, num_attention_heads=4, dsv4_cp_zigzag=True)


def test_dsv4_attention_rejects_mismatched_partition_metadata():
    from megatron.core.transformer.experimental_attention_variant import (
        deepseek_v4_hybrid_attention as dsv4,
    )

    zigzag_packed = SimpleNamespace(cp_partition_mode="zigzag")
    contiguous_packed = SimpleNamespace(cp_partition_mode="contiguous")
    on, off = SimpleNamespace(dsv4_cp_zigzag=True), SimpleNamespace(dsv4_cp_zigzag=False)
    assert dsv4._uses_dsv4_zigzag_cp(on, zigzag_packed)
    assert not dsv4._uses_dsv4_zigzag_cp(off, contiguous_packed)
    for config, packed in ((off, zigzag_packed), (on, contiguous_packed)):
        with pytest.raises(ValueError, match="dsv4_cp_zigzag"):
            dsv4._uses_dsv4_zigzag_cp(config, packed)


def test_validate_packed_inputs_accepts_opted_in_zigzag():
    cu = _cu(1024)
    packed = SimpleNamespace(
        qkv_format="thd",
        local_cp_size=None,
        cp_group=None,
        max_seqlen_q=1024,
        max_seqlen_kv=1024,
        cu_seqlens_q=cu,
        cu_seqlens_kv=cu,
        cu_seqlens_q_padded=None,
        cu_seqlens_kv_padded=None,
    )
    group = SimpleNamespace(size=lambda: 2)
    config = SimpleNamespace(
        attention_cp_layout="zigzag", dsa_kernel_backend="cudnn", deterministic_mode=False
    )
    with pytest.raises(ValueError, match="attention_cp_layout='contiguous'"):
        cp_utils.validate_packed_inputs(packed, config, group)
    config.dsv4_cp_zigzag = True
    cp_utils.validate_packed_inputs(packed, config, group)


def _require_cute_cuda():
    if not torch.cuda.is_available() or not thd_layout_kernels._CUTE_AVAILABLE:
        pytest.skip("CuTe DSv4 THD layout kernels require CUDA and CuTeDSL.")


def _valid_first(indices):
    """Move each row's valid entries to the front, keeping their order."""
    order = torch.argsort((indices < 0).int(), dim=1, stable=True)
    return indices.gather(1, order)


@pytest.mark.parametrize(
    "cp_size,segment_rows,ratio,window",
    [
        (2, 128, 128, 128),
        (4, 512, 128, 128),
        (8, 256, 128, 128),
        (64, 128, 128, 128),
        (4, 128, 0, 128),
    ],
)
@pytest.mark.parametrize("output_alignment", [1, 64])
def test_cuda_zigzag_layout_and_indices_match_oracles(
    cp_size, segment_rows, ratio, window, output_alignment
):
    """The CuTe row maps, rank-row map and two-segment indices equal the host oracles."""
    _require_cute_cuda()
    total = 2 * cp_size * segment_rows
    cu = _cu(total, "cuda")
    d_window = cp_utils.dsv4_cp_window_rows(ratio, window)
    for cp_rank in sorted({0, 1, cp_size // 2, cp_size - 1}):
        actual = cp_utils.build_dsv4_zigzag_cp_layout(
            cu, cp_rank, cp_size, 2 * segment_rows, ratio, window
        )
        with pytest.MonkeyPatch.context() as patch:
            _use_host_maps(patch)
            expected = cp_utils.build_dsv4_zigzag_cp_layout(
                _cu(total), cp_rank, cp_size, 2 * segment_rows, ratio, window
            )
        assert torch.equal(actual.q_position_ids.cpu(), expected.q_position_ids)
        assert torch.equal(actual.kv_position_ids.cpu(), expected.kv_position_ids)
        kwargs = _compressed_kwargs(actual.compressor_layout)
        if ratio > 1:
            for field in thd_layout_kernels.CPCompressorLayout._fields[:8]:
                assert torch.equal(
                    getattr(actual.compressor_layout, field).cpu(),
                    getattr(expected.compressor_layout, field),
                ), field
        args = (
            cu,
            actual.segment_starts[0],
            2 * segment_rows,
            d_window,
            window,
            ratio,
            total // ratio if ratio > 1 else 0,
        )
        segments = actual.attention_index_kwargs()
        indices, lengths, _, _ = thd_layout_kernels.build_attention_indices(
            *args, output_alignment=output_alignment, **kwargs, **segments
        )
        reference, reference_lengths, _, _ = packed_layout._build_attention_indices(
            *args, output_alignment=output_alignment, **kwargs, **segments
        )
        width = max(indices.shape[1], reference.shape[1])
        pad = lambda t: torch.nn.functional.pad(t, (0, width - t.shape[1]), value=-1)
        assert torch.equal(_valid_first(pad(indices)), _valid_first(pad(reference)))
        assert torch.equal(lengths, reference_lengths)


@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("all_short", [False, True])
def test_cuda_packed_zigzag_window_and_compressed_keys_replay(rank, all_short):
    """Decode actual CuTe indices into global token/block IDs and compare every slot."""
    _require_cute_cuda()
    ratio, window = 128, 5
    if all_short:
        # The all-gather still has one dummy slot per rank, but the logical map is empty.
        cp_size, boundaries, real_lengths = 4, [0, 64, 128], [64, 64]
        rank_rows, gathered_blocks = [], [-2] * cp_size
    else:
        # Distinct document sizes, a repeated boundary and a padded tail in each document.
        cp_size, boundaries, real_lengths = 2, [0, 8, 8, 264, 392], [7, 0, 251, 126]
        rank_rows, gathered_blocks = [2, 0, 1], [1, 2, 0, -2]
    total = boundaries[-1]
    cu = torch.tensor(boundaries, dtype=torch.int32, device="cuda")
    real_cu = torch.tensor([0, *real_lengths], device="cuda").cumsum(0, dtype=torch.int32)
    layout = cp_utils.build_packed_zigzag_layout(
        boundaries, rank, cp_size, total // cp_size, ratio, ratio, cu.device
    )
    compressor = layout.compressor_layout

    # [halo for each segment | local query rows | rank-major compressed blocks].
    # In the mixed pack, blocks 0 and 1 finish on ranks 1 and 0 in the 256-row doc.
    # Block 2 finishes on rank 0 in the 128-row doc.
    halo, local, expected, padding = [], [], [], []
    first_block = 0
    for start, stop, real_len in zip(boundaries[:-1], boundaries[1:], real_lengths):
        chunk = (stop - start) // (2 * cp_size)
        for virtual_rank in (rank, 2 * cp_size - 1 - rank):
            first = start + virtual_rank * chunk
            if chunk:
                halo.extend(range(max(start, first - ratio), first))
            for row in range(first, first + chunk):
                local.append(row)
                padding.append(row - start >= real_len)
                keys = list(range(max(start, row - window + 1), row + 1))
                visible_blocks = (row - start + 1) // ratio
                keys.extend(range(total + first_block, total + first_block + visible_blocks))
                expected.append(keys)
        first_block += (stop - start) // ratio
    # Mark the unused compressed slot differently from an invalid top-k padding slot.
    physical_to_logical = torch.tensor(
        halo + local + [total + block if block >= 0 else -2 for block in gathered_blocks]
    )
    assert compressor.seq_to_rank_row.tolist() == rank_rows
    assert layout.halo_rows == len(halo)

    def run():
        ids, lengths, _, mask = thd_layout_kernels.build_attention_indices(
            cu,
            layout.global_start,
            len(local),
            layout.d_window,
            window,
            ratio,
            max(stop - start for start, stop in zip(boundaries, boundaries[1:])) // ratio,
            cu_seqlens_compressed=compressor.cu_seqlens_compressed,
            seq_to_rank_row=compressor.seq_to_rank_row,
            compressed_rows=len(gathered_blocks),
            cu_seqlens_unpadded=real_cu,
            output_alignment=8,
            **layout.attention_index_kwargs(),
        )
        return ids.cpu(), lengths.cpu(), mask.cpu()

    ids, lengths, mask = run()
    for actual, original in zip(run(), (ids, lengths, mask)):
        assert torch.equal(actual, original)
    assert torch.equal(mask, torch.tensor(padding))
    assert lengths.tolist() == [len(row) for row in expected]
    decoded = physical_to_logical[ids.clamp_min(0).long()].masked_fill(ids < 0, -1)
    assert decoded.tolist() == [row + [-1] * (ids.size(1) - len(row)) for row in expected]


def test_cuda_contiguous_attention_indices_unchanged():
    """Without segment args the kernel reproduces the one-segment oracle exactly."""
    _require_cute_cuda()
    cu = torch.tensor([0, 300, 1024, 2048], dtype=torch.int32, device="cuda")
    layout = thd_layout_kernels.build_cp_compressor_layout(cu, 512, 512, 4, 128)
    args = (cu, 512, 512, 128, 128, 128, 16)
    kwargs = _compressed_kwargs(layout)
    indices, lengths, _, _ = thd_layout_kernels.build_attention_indices(*args, **kwargs)
    reference, reference_lengths, _, _ = packed_layout._build_attention_indices(*args, **kwargs)
    assert torch.equal(_valid_first(indices), _valid_first(reference))
    assert torch.equal(lengths, reference_lengths)


@pytest.mark.parametrize("cp_size,cp_rank", [(2, 0), (4, 1), (4, 3)])
def test_cuda_zigzag_projection_compaction_forward_backward(cp_size, cp_rank):
    """CompressorProjectionCompact gathers and scatters through the merged zigzag maps."""
    _require_cute_cuda()
    segment_rows, ratio, width = 256, 128, 64
    _, starts = cp_utils.thd_cp_zigzag_segments(2 * segment_rows, cp_rank, cp_size)
    layout = thd_layout_kernels.build_cp_zigzag_compressor_layout(
        _cu(2 * cp_size * segment_rows, "cuda"), starts, segment_rows, cp_size, ratio
    )
    values = [
        torch.randn(rows, 1, width, dtype=torch.bfloat16, device="cuda", requires_grad=True)
        for rows in (2 * segment_rows, 2 * segment_rows, 2 * ratio, 2 * ratio)
    ]
    compact = thd_layout_kernels.CompressorProjectionCompact.apply(*values, layout)
    for local, boundary, output in (
        (values[0], values[2], compact[0]),
        (values[1], values[3], compact[1]),
    ):
        source = torch.cat((boundary, local))
        expected = _take_rows(source, layout.compact_to_source)
        assert torch.equal(output, expected)
    grads = [torch.randn_like(output) for output in compact]
    actual_grads = torch.autograd.grad(compact, values, grads)
    for local_grad, boundary_grad, grad in (
        (actual_grads[0], actual_grads[2], grads[0]),
        (actual_grads[1], actual_grads[3], grads[1]),
    ):
        expected = _take_rows(grad, layout.source_to_compact)
        assert torch.equal(torch.cat((boundary_grad, local_grad)), expected)


def test_cuda_zigzag_layout_graph_replay_matches_eager():
    """Layout and index construction are capturable and replay to the eager result.

    Zigzag CP does not support CUDA graphs yet (config guard); this checks that the per-pack
    layout itself does not block a later H-layer graph.
    """
    _require_cute_cuda()
    cp_size, segment_rows, ratio = 4, 256, 128
    total = 2 * cp_size * segment_rows
    cu = _cu(total, "cuda")

    def run():
        layout = cp_utils.build_dsv4_zigzag_cp_layout(cu, 1, cp_size, 2 * segment_rows, ratio, 128)
        indices = thd_layout_kernels.build_attention_indices(
            cu,
            layout.segment_starts[0],
            2 * segment_rows,
            layout.d_window,
            128,
            ratio,
            total // ratio,
            **_compressed_kwargs(layout.compressor_layout),
            **layout.attention_index_kwargs(),
        )
        return (layout.q_position_ids, layout.kv_position_ids, *layout.compressor_layout[:8]) + (
            indices[0],
            indices[1],
        )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(2):
            run()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = run()
    graph.replay()
    expected = run()
    for actual, reference in zip(captured, expected):
        assert torch.equal(actual, reference)


def _distributed_cp_size():
    if not torch.cuda.is_available() or not dist.is_available():
        return 0
    return int(os.environ.get("WORLD_SIZE", "1"))


@pytest.mark.skipif(_distributed_cp_size() < 2, reason="needs torchrun with >= 2 CUDA ranks")
class TestDSv4ZigzagCPDistributed:
    """Zigzag CP module parity on CP2/CP4 (``torchrun --nproc-per-node 2|4``)."""

    @pytest.fixture(scope="class", autouse=True)
    def model_parallel(self):
        from tests.unit_tests.test_utilities import Utils

        cp_size = Utils.world_size
        if cp_size not in (2, 4):
            pytest.skip("zigzag CP parity runs with 2 or 4 ranks")
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=1,
            pipeline_model_parallel_size=1,
            context_parallel_size=cp_size,
        )
        yield cp_size
        Utils.destroy_model_parallel()

    def test_nccl_zigzag_boundary_exchange(self, model_parallel):
        from megatron.core.process_groups_config import ProcessGroupCollection

        group = ProcessGroupCollection.use_mpu_process_groups().cp
        _check_halo_exchange(group, 128, 512, 256, "cuda", torch.float32, 7)

    @pytest.mark.parametrize(
        "layer_number,segment_rows",
        [(1, 512), (2, 512), (1, 64), (2, 260)],
        ids=["window_only", "ratio_128", "short_window", "misaligned_ratio_128"],
    )
    @pytest.mark.parametrize("apply_rope_fusion", [True, False], ids=["fused_rope", "unfused_rope"])
    def test_zigzag_matches_contiguous_and_cp1(
        self, model_parallel, layer_number, apply_rope_fusion, segment_rows
    ):
        """Zigzag output and gradients match the CP1 reference and the contiguous partition."""
        from megatron.core.extensions.transformer_engine import HAVE_TE
        from megatron.core.process_groups_config import ProcessGroupCollection
        from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
        from tests.unit_tests.transformer.experimental_attention_variant.test_dsv4_hybrid_attention import (
            _build_attention,
        )
        from tests.unit_tests.transformer.experimental_attention_variant.test_dsv4_hybrid_attention_cp import (
            _assert_cp_tensor_match,
            _copy_module_parameters,
            _dsv4_cp_fused_kernels_available,
            _make_dsv4_cp_config,
            _make_thd_packed_seq_params,
            _ReferenceCPGroup,
        )

        if not HAVE_TE:
            pytest.skip("transformer_engine not available")
        cp_size = model_parallel
        pg = ProcessGroupCollection.use_mpu_process_groups()
        ref_pg = ProcessGroupCollection.use_mpu_process_groups()
        ref_pg.cp = _ReferenceCPGroup()
        cp_rank = pg.cp.rank()
        total = 2 * cp_size * segment_rows
        use_fused = _dsv4_cp_fused_kernels_available()
        common = dict(
            dsa_indexer_loss_coeff=0.0,
            use_fused_kernels=use_fused,
            apply_rope_fusion=apply_rope_fusion,
            csa_compress_ratios=[0, 128, 0, 128],
            csa_dense_mode=True,
        )
        configs = {
            "zigzag": _make_dsv4_cp_config(
                context_parallel_size=cp_size,
                cp_partition_mode="zigzag",
                dsv4_cp_zigzag=True,
                sequence_packing_scheduler=None,
                **common,
            ),
            "contiguous": _make_dsv4_cp_config(context_parallel_size=cp_size, **common),
            "cp1": _make_dsv4_cp_config(context_parallel_size=1, **common),
        }
        torch.manual_seed(1234 + layer_number)
        model_parallel_cuda_manual_seed(1234 + layer_number)
        modules = {
            name: _build_attention(
                config, layer_number=layer_number, pg_collection=ref_pg if name == "cp1" else pg
            ).cuda()
            for name, config in configs.items()
        }
        for name in ("contiguous", "cp1"):
            _copy_module_parameters(modules["zigzag"], modules[name])
        rows = {
            "zigzag": _zigzag_rows(cp_rank, cp_size, segment_rows, "cuda"),
            "contiguous": torch.arange(
                cp_rank * 2 * segment_rows, (cp_rank + 1) * 2 * segment_rows, device="cuda"
            ),
            "cp1": torch.arange(total, device="cuda"),
        }
        full_hidden = torch.randn(
            total, 1, configs["cp1"].hidden_size, dtype=torch.bfloat16, device="cuda"
        )
        dist.broadcast(full_hidden, src=dist.get_global_rank(pg.cp, 0), group=pg.cp)
        full_grad = torch.randn_like(full_hidden)
        dist.broadcast(full_grad, src=dist.get_global_rank(pg.cp, 0), group=pg.cp)
        results = {}
        for name, module in modules.items():
            packed = _make_thd_packed_seq_params([total])
            packed.cp_partition_mode = "zigzag" if name == "zigzag" else "contiguous"
            hidden = full_hidden.index_select(0, rows[name]).detach().clone().requires_grad_(True)
            output, _ = module(hidden_states=hidden, attention_mask=None, packed_seq_params=packed)
            output.backward(full_grad.index_select(0, rows[name]))
            grads = {}
            for param_name, param in module.named_parameters():
                assert param.grad is not None, f"{name}: missing grad for {param_name}"
                grad = param.grad.detach().clone()
                if name != "cp1":
                    dist.all_reduce(grad, group=pg.cp)
                grads[param_name] = grad
            results[name] = (output.detach(), hidden.grad.detach(), grads)

        label = f"layer={layer_number}:rope_fusion={apply_rope_fusion}:fused={use_fused}"
        reference_output, reference_dx, reference_grads = results["cp1"]
        for name in ("zigzag", "contiguous"):
            output, dx, grads = results[name]
            _assert_cp_tensor_match(output, reference_output[rows[name]], f"{label}:{name}:output")
            _assert_cp_tensor_match(dx, reference_dx[rows[name]], f"{label}:{name}:dx")
            for param_name, grad in grads.items():
                _assert_cp_tensor_match(
                    grad, reference_grads[param_name], f"{label}:{name}:grad:{param_name}"
                )

        # Zigzag against contiguous in global row order. Per row, both partitions see the same
        # keys in the same order; only kv_proj runs a different row count, so the forward is
        # expected to be (nearly) bitwise and gradients to agree at BF16 level.
        def to_global(name, index):
            local = results[name][index].contiguous()
            gathered = [torch.empty_like(local) for _ in range(cp_size)]
            dist.all_gather(gathered, local, group=pg.cp)
            output = torch.empty(
                (total,) + tuple(local.shape[1:]), dtype=local.dtype, device="cuda"
            )
            for peer, values in enumerate(gathered):
                if name == "zigzag":
                    peer_rows = _zigzag_rows(peer, cp_size, segment_rows, "cuda")
                else:
                    peer_rows = torch.arange(
                        peer * 2 * segment_rows, (peer + 1) * 2 * segment_rows, device="cuda"
                    )
                output[peer_rows] = values
            return output

        for index, what, max_rel_l2, min_cosine in (
            (0, "output", 5e-3, 0.99999),
            (1, "dx", 1e-2, 0.9999),
        ):
            zigzag_global, contiguous_global = to_global("zigzag", index), to_global(
                "contiguous", index
            )
            equal_rows = (zigzag_global == contiguous_global).flatten(1).all(dim=1).float().mean()
            difference = (zigzag_global.double() - contiguous_global.double()).norm()
            rel_l2 = (difference / contiguous_global.double().norm().clamp_min(1e-30)).item()
            cosine = torch.nn.functional.cosine_similarity(
                zigzag_global.double().flatten(), contiguous_global.double().flatten(), dim=0
            ).item()
            if cp_rank == 0:
                print(
                    f"[{label}] zigzag vs contiguous {what}: bitwise-equal rows "
                    f"{equal_rows.item():.4f}, rel L2 {rel_l2:.3e}, cosine {cosine:.9f}"
                )
            assert (
                rel_l2 <= max_rel_l2 and cosine >= min_cosine
            ), f"{label}: zigzag vs contiguous {what}: rel L2 {rel_l2:.3e}, cosine {cosine:.9f}"


def _packed_document_zigzag_rows(padded_lengths, cp_rank, cp_size):
    """Independent oracle for TE's per-document two-chunk THD partition."""
    parts = []
    start = 0
    for length in padded_lengths:
        chunk, remainder = divmod(length, 2 * cp_size)
        assert remainder == 0
        for index in (cp_rank, 2 * cp_size - 1 - cp_rank):
            parts.append(torch.arange(start + index * chunk, start + (index + 1) * chunk))
        start += length
    return torch.cat(parts).cuda()


def _packed_h_error(actual, reference, label, limit, group, sharded):
    """Measure the entire CP group, including the worst single element, under one tolerance."""
    a, b = actual.detach().double(), reference.detach().double()
    assert a.shape == b.shape, label
    delta = a - b
    sums = torch.stack((delta.square().sum(), b.square().sum()))
    absolute = delta.abs().amax()
    if sharded:
        dist.all_reduce(sums, group=group)
        dist.all_reduce(absolute, op=dist.ReduceOp.MAX, group=group)
    relative = (sums[0] / sums[1].clamp_min(1e-30)).sqrt().item()
    if group.rank() == 0:
        print(
            f"[packed-H] group={dist.get_rank()} {label} "
            f"rel_l2={relative:.8g} max_abs={absolute.item():.8g} limit={limit}",
            flush=True,
        )
    assert relative <= limit, f"{label}: relative L2 {relative}, max absolute {absolute.item()}"


@pytest.mark.skipif(_distributed_cp_size() < 2, reason="needs torchrun with >= 2 CUDA ranks")
class TestPackedDSv4ZigzagCPDistributed:
    """Real H attention against independent one-document CP1 forwards and backwards."""

    @pytest.fixture(scope="class", autouse=True)
    def packed_cp(self):
        from tests.unit_tests.test_utilities import Utils

        cp_size = min(16, Utils.world_size)
        if cp_size not in (2, 4, 8, 16) or Utils.world_size % cp_size:
            pytest.skip("requires complete CP2/4/8/16 groups")
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=1,
            pipeline_model_parallel_size=1,
            context_parallel_size=cp_size,
        )
        yield cp_size
        Utils.destroy_model_parallel()

    @pytest.mark.parametrize(
        "recipe,alignment",
        [("tensorwise", 16), pytest.param("mxfp8", 32, marks=pytest.mark.launch_on_gb200)],
    )
    def test_quantized_multi_document_halo_projection(self, packed_cp, recipe, alignment):
        """Run the actual TE KV GEMM and its backward with unaligned, rank-dependent halos."""
        te = pytest.importorskip("transformer_engine.pytorch")
        from megatron.core.fp8_utils import get_fp8_context
        from megatron.core.process_groups_config import ProcessGroupCollection
        from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
        from tests.unit_tests.transformer.experimental_attention_variant.test_dsv4_hybrid_attention import (
            _build_attention,
            _make_config,
        )
        from tests.unit_tests.transformer.experimental_attention_variant.test_dsv4_hybrid_attention_cp import (
            _make_thd_packed_seq_params,
        )

        supported = te.is_mxfp8_available if recipe == "mxfp8" else te.is_fp8_available
        available, reason = supported(return_reason=True)
        if not available:
            pytest.skip(reason)
        torch.manual_seed(524)
        model_parallel_cuda_manual_seed(524)
        pg = ProcessGroupCollection.use_mpu_process_groups()
        rows = 1024 // packed_cp
        # CP4: [8, 1016] creates [135, 262, 263, 263] halo rows on the four ranks.
        packed = _make_thd_packed_seq_params([2 * packed_cp, 1024 - 2 * packed_cp])
        packed.cp_partition_mode = "zigzag"
        config = _make_config(
            fp8="e4m3",
            fp8_recipe=recipe,
            context_parallel_size=packed_cp,
            max_seqlen_per_dp_cp_rank=rows,
            cp_partition_mode="zigzag",
            sequence_packing_scheduler="dp_balanced",
            dsv4_cp_zigzag=True,
            csa_compress_ratios=[0, 128, 0, 128],
            csa_window_size=128,
            csa_dense_mode=True,
            apply_rope_fusion=False,
        )
        attention = _build_attention(config, layer_number=2, pg_collection=pg).cuda()
        layout = cp_utils.get_dsv4_zigzag_cp_layout(
            packed, packed.cu_seqlens_q_padded, pg.cp, rows, 128, 128, config
        )
        local = torch.randn(
            rows, 1, config.hidden_size, device="cuda", dtype=torch.bfloat16, requires_grad=True
        )
        halo = layout.exchange(local, pg.cp)
        logical = halo.shape[0] + rows
        assert logical % alignment != 0
        projected_rows = []
        attention.linear_kv_proj.register_forward_pre_hook(
            lambda _module, args: projected_rows.append(args[0].shape[0])
        )
        with get_fp8_context(config):
            query, key, _, _, _, boundary_kv = attention.get_query_key_value_tensors(
                local, packed_seq_params=packed, boundary_hidden=halo, zigzag_cp_layout=layout
            )
        assert projected_rows == [logical + (-logical % alignment)]
        assert key.shape[0] == query.shape[0] == rows
        assert boundary_kv.shape[0] == layout.halo_rows
        outputs = (query, key, boundary_kv)
        torch.autograd.backward(outputs, tuple(torch.randn_like(x) for x in outputs))
        for tensor in (*outputs, local.grad, attention.linear_kv_proj.weight.grad):
            assert tensor is not None and torch.isfinite(tensor).all()
            assert tensor.count_nonzero() > 0

    @pytest.mark.parametrize("layer_number", [1, 2], ids=["window_only", "ratio_128"])
    def test_multi_document_forward_backward_and_isolation(self, packed_cp, layer_number):
        from megatron.core.extensions.transformer_engine import HAVE_TE
        from megatron.core.process_groups_config import ProcessGroupCollection
        from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
        from tests.unit_tests.transformer.experimental_attention_variant.test_dsv4_hybrid_attention import (
            _build_attention,
        )
        from tests.unit_tests.transformer.experimental_attention_variant.test_dsv4_hybrid_attention_cp import (
            _copy_module_parameters,
            _dsv4_cp_fused_kernels_available,
            _make_dsv4_cp_config,
            _make_thd_packed_seq_params,
            _ReferenceCPGroup,
        )

        if not HAVE_TE:
            pytest.skip("requires Transformer Engine")
        pg = ProcessGroupCollection.use_mpu_process_groups()
        ref_pg = ProcessGroupCollection.use_mpu_process_groups()
        ref_pg.cp = _ReferenceCPGroup()
        group, cp_size = pg.cp, packed_cp
        leader = dist.get_global_rank(group, 0)
        fused = _dsv4_cp_fused_kernels_available()
        # With CP16 the per-document chunks are 1, 3, 5, 11, 26, and 82 rows.
        # Every 128-row compressor block spans multiple chunks, and two docs are shorter
        # than one sliding window. CP groups get different document order and contents.
        lengths = [31, 95, 129, 337, 811, 2603]
        padded = [32, 96, 160, 352, 832, 2624]
        if leader:
            lengths.reverse()
            padded.reverse()
        total = sum(padded)
        local = total // cp_size
        packed_args = dict(
            dsa_indexer_loss_coeff=0.0,
            use_fused_kernels=fused,
            csa_compress_ratios=[0, 128, 0, 128],
            csa_dense_mode=True,
            cuda_graph_impl="none",
        )
        configs = {
            "zigzag": _make_dsv4_cp_config(
                context_parallel_size=cp_size,
                max_seqlen_per_dp_cp_rank=local,
                cp_partition_mode="zigzag",
                dsv4_cp_zigzag=True,
                sequence_packing_scheduler="dp_balanced",
                **packed_args,
            ),
            "contiguous": _make_dsv4_cp_config(
                context_parallel_size=cp_size, max_seqlen_per_dp_cp_rank=local, **packed_args
            ),
            "cp1": _make_dsv4_cp_config(context_parallel_size=1, **packed_args),
        }
        seed = 1234 + layer_number + leader
        torch.manual_seed(seed)
        model_parallel_cuda_manual_seed(seed)
        modules = {
            name: _build_attention(
                config, layer_number=layer_number, pg_collection=ref_pg if name == "cp1" else pg
            ).cuda()
            for name, config in configs.items()
        }
        for parameter in modules["zigzag"].parameters():
            dist.broadcast(parameter.data, src=leader, group=group)
        for name in ("contiguous", "cp1"):
            _copy_module_parameters(modules["zigzag"], modules[name])
        generator = torch.Generator(device="cuda").manual_seed(seed + 53)
        shape = (total, 1, configs["cp1"].hidden_size)
        x = torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=generator)
        dy = torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=generator)
        valid = torch.cat([torch.arange(n, device="cuda") < v for n, v in zip(padded, lengths)])
        dy[~valid] = 0
        oracle_y, oracle_dx, oracle_grads = [], [], {}
        start = 0
        for length, span in zip(lengths, padded):
            model = modules["cp1"]
            model.zero_grad(set_to_none=True)
            sample = x[start : start + span].detach().requires_grad_(True)
            packed = _make_thd_packed_seq_params([length], [span])
            out = model(hidden_states=sample, attention_mask=None, packed_seq_params=packed)[0]
            out.backward(dy[start : start + span])
            oracle_y.append(out.detach())
            oracle_dx.append(sample.grad.detach())
            for name, parameter in model.named_parameters():
                if (
                    name.startswith("core_attention.compressor.")
                    and span < model.core_attention.compress_ratio
                ):
                    # No full compressed KV row exists. The CP1 compressor returns before its
                    # projections and APE, so this document contributes zero to their VJP.
                    assert (
                        parameter.grad is None or parameter.grad.count_nonzero().item() == 0
                    ), name
                    continue
                assert parameter.grad is not None, (name, length, span)
                if name not in oracle_grads:
                    oracle_grads[name] = parameter.grad.detach().float().clone()
                else:
                    oracle_grads[name].add_(parameter.grad.detach().float())
            start += span
        assert set(oracle_grads) == set(dict(modules["cp1"].named_parameters()))
        oracle_y = torch.cat(oracle_y)
        oracle_dx = torch.cat(oracle_dx)
        rows = {
            "contiguous": torch.arange(
                group.rank() * local, (group.rank() + 1) * local, device="cuda"
            ),
            "zigzag": _packed_document_zigzag_rows(padded, group.rank(), cp_size),
        }
        for name in ("contiguous", "zigzag"):
            packed = _make_thd_packed_seq_params(lengths, padded)
            packed.cp_partition_mode = name
            indices = rows[name]
            is_valid = valid[indices]
            model = modules[name]
            sample = x[indices].detach().requires_grad_(True)
            out = model(hidden_states=sample, attention_mask=None, packed_seq_params=packed)[0]
            out.backward(dy[indices])
            label = f"cp={cp_size} layer={layer_number} fused={fused} {name}"
            _packed_h_error(
                out[is_valid], oracle_y[indices][is_valid], label + "/y", 0.01, group, True
            )
            _packed_h_error(
                sample.grad[is_valid],
                oracle_dx[indices][is_valid],
                label + "/dX",
                0.02,
                group,
                True,
            )
            for key, parameter in model.named_parameters():
                assert parameter.grad is not None, key
                grad = parameter.grad.detach().float()
                dist.all_reduce(grad, group=group)
                _packed_h_error(grad, oracle_grads[key], label + "/grad/" + key, 0.05, group, False)
            if name == "zigzag":
                # Change exactly one document. Independently seed only its outputs for the VJP.
                # Every other document's forward must remain identical, and dX must be exactly zero.
                target = padded.index(352)
                first = sum(padded[:target])
                here = (indices >= first) & (indices < first + lengths[target])
                other = is_valid & ~here
                perturbed = sample.detach().clone()
                perturbed[here] *= -2
                perturbed.requires_grad_(True)
                changed = model(
                    hidden_states=perturbed, attention_mask=None, packed_seq_params=packed
                )[0]
                upstream = torch.zeros_like(changed)
                upstream[here] = dy[indices][here]
                delta_x = torch.autograd.grad(changed, perturbed, upstream)[0]
                leaks = torch.stack(
                    ((changed[other] != out.detach()[other]).sum(), delta_x[other].count_nonzero())
                )
                changed_rows = (changed[here] != out.detach()[here]).sum()
                dist.all_reduce(leaks, group=group)
                dist.all_reduce(changed_rows, group=group)
                assert not leaks.any() and changed_rows > 0, (
                    label,
                    leaks.tolist(),
                    changed_rows.item(),
                )
                if group.rank() == 0:
                    print(
                        f"[packed-H-isolation] group={leader} layer={layer_number} output_leaks=0 dx_leaks=0",
                        flush=True,
                    )
