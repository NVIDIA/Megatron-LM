# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Tests for the fixed-shape (CUDA graph replayable) THD CP layout conversion.

Index tests run on any rank count without a GPU. The distributed tests need
``torchrun --nproc_per_node 2`` (or more) and compare the graph path against the eager
all-to-all route and against shards cut directly from the global tensor.
"""

import gc
import warnings
from types import SimpleNamespace

import pytest
import torch

import megatron.core.context_parallel_layout.conversion as context_parallel_layout_conversion
from megatron.core import parallel_state
from megatron.core.context_parallel_layout import (
    CpPartitionModeConverter,
    convert_graph_packed_layout,
)
from megatron.core.context_parallel_layout.conversion import convert_cp_partition_mode
from megatron.core.context_parallel_layout.graph import _packed_layout_indices
from megatron.core.context_parallel_layout.routes import (
    _build_thd_layout_segments,
    _compact_thd_cu_seqlens_to_list,
)
from tests.unit_tests.test_utilities import Utils

_LAYOUT_EDGES = [("zigzag", "contiguous"), ("contiguous", "zigzag")]

# (cp_size, max_num_seqs, sequence lengths): every length is a multiple of 2 * cp_size and the
# packs fill 64 global tokens, so every rank holds 64 // cp_size tokens.
_INDEX_PACKS = [
    pytest.param(2, 4, [64], id="cp2-single-sequence"),
    pytest.param(2, 4, [16, 48], id="cp2-two-sequences"),
    pytest.param(2, 4, [4, 12, 8, 40], id="cp2-sequences-shorter-than-rank-interval"),
    pytest.param(2, 4, [12, 20, 32], id="cp2-tail-padding"),
    pytest.param(4, 6, [64], id="cp4-single-sequence"),
    pytest.param(4, 6, [8, 56], id="cp4-sequence-shorter-than-rank-interval"),
    pytest.param(4, 6, [8, 8, 16, 32], id="cp4-mixed-tail-padding"),
    pytest.param(4, 6, [16, 16, 16, 16], id="cp4-rank-interval-sized-sequences"),
    pytest.param(4, 6, [8, 8, 8, 8, 8, 24], id="cp4-full-sequence-count"),
]

# (max_num_seqs, sequence lengths) for the two-rank distributed tests: 64 global tokens, lengths
# divisible by 2 * cp_size = 4, zero-length tail padding to max_num_seqs + 1 boundaries.
_CP2_PACKS = [(4, [64]), (4, [16, 48]), (4, [4, 12, 8, 40]), (4, [12, 20, 32])]
_CP2_CAPACITY = 64
_HIDDEN = 64


class _FakeGroup:

    def __init__(self, size, rank):
        self._size = size
        self._rank = rank

    def size(self):
        return self._size

    def rank(self):
        return self._rank


def _padded_cu_seqlens(seqlens, max_num_seqs, dtype=torch.int32, device="cpu"):
    """Global boundaries padded with zero-length tail sequences to ``max_num_seqs + 1`` entries."""
    assert len(seqlens) <= max_num_seqs
    boundaries = [0]
    for seqlen in seqlens:
        boundaries.append(boundaries[-1] + seqlen)
    boundaries.extend([boundaries[-1]] * (max_num_seqs - len(seqlens)))
    return torch.tensor(boundaries, dtype=dtype, device=device)


def _global_positions_of_local_slots(cu_seqlens, cp_size, cp_rank, cp_partition_mode):
    """Global token position of every local slot of one rank, from the eager route's segments."""
    cu = _compact_thd_cu_seqlens_to_list(cu_seqlens)
    segments, local_tokens = _build_thd_layout_segments(cu, cp_size, cp_rank, cp_partition_mode)
    positions = [None] * local_tokens
    for global_start, length, local_start in segments:
        for offset in range(length):
            positions[local_start + offset] = global_start + offset
    assert None not in positions
    return positions


def _shard(full, cu_seqlens, cp_size, cp_rank, cp_partition_mode, seq_dim=0):
    """Cut one rank's shard of the given layout directly out of the global tensor."""
    positions = torch.tensor(
        _global_positions_of_local_slots(cu_seqlens, cp_size, cp_rank, cp_partition_mode),
        device=full.device,
    )
    return full.index_select(seq_dim, positions).contiguous()


def _global_tokens(total_tokens, seed, device, seq_dim=0):
    """Deterministic bf16 global token tensor, identical on every rank."""
    generator = torch.Generator(device="cpu").manual_seed(seed)
    shape = (total_tokens, 1, _HIDDEN) if seq_dim == 0 else (1, total_tokens, _HIDDEN)
    return torch.randn(shape, generator=generator).to(dtype=torch.bfloat16, device=device)


def _skip_unless_two_cuda_ranks():
    if not torch.cuda.is_available() or Utils.world_size < 2:
        pytest.skip("Graph-safe THD CP layout conversion needs at least two CUDA ranks.")


# =============================================================================
# Device-side index construction (no GPU needed)
# =============================================================================


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize(("cp_size", "max_num_seqs", "seqlens"), _INDEX_PACKS)
def test_packed_layout_indices_match_route_segments(cp_size, max_num_seqs, seqlens, dtype):
    cu_seqlens = _padded_cu_seqlens(seqlens, max_num_seqs, dtype=dtype)
    total_tokens = sum(seqlens)
    local_tokens = total_tokens // cp_size

    zigzag_positions = [
        _global_positions_of_local_slots(cu_seqlens, cp_size, rank, "zigzag")
        for rank in range(cp_size)
    ]
    contiguous_positions = [
        _global_positions_of_local_slots(cu_seqlens, cp_size, rank, "contiguous")
        for rank in range(cp_size)
    ]
    zigzag_row_of_global = {}
    for rank, positions in enumerate(zigzag_positions):
        for slot, position in enumerate(positions):
            zigzag_row_of_global[position] = rank * local_tokens + slot
    assert sorted(zigzag_row_of_global) == list(range(total_tokens))

    to_zigzag_by_rank = []
    to_contiguous_by_rank = []
    for rank in range(cp_size):
        to_zigzag, to_contiguous = _packed_layout_indices(cu_seqlens, local_tokens, cp_size, rank)
        assert to_zigzag.dtype == torch.long
        assert to_contiguous.dtype == torch.long
        assert to_zigzag.shape == (local_tokens,)
        assert to_contiguous.shape == (local_tokens,)
        # Slot p of my zigzag shard holds this global position (= row of the gathered
        # contiguous shards).
        assert to_zigzag.tolist() == zigzag_positions[rank]
        # Slot p of my contiguous shard is this row of the gathered zigzag shards.
        assert to_contiguous.tolist() == [
            zigzag_row_of_global[position] for position in contiguous_positions[rank]
        ]
        to_zigzag_by_rank.append(to_zigzag.tolist())
        to_contiguous_by_rank.append(to_contiguous.tolist())

    # Composing the two permutations over all ranks is the identity in both orders.
    for rank in range(cp_size):
        for slot in range(local_tokens):
            row = rank * local_tokens + slot
            source_rank, source_slot = divmod(to_zigzag_by_rank[rank][slot], local_tokens)
            assert to_contiguous_by_rank[source_rank][source_slot] == row
            source_rank, source_slot = divmod(to_contiguous_by_rank[rank][slot], local_tokens)
            assert to_zigzag_by_rank[source_rank][source_slot] == row


def test_packed_layout_indices_ignore_zero_length_tail_padding():
    seqlens = [12, 20, 32]
    compact = _padded_cu_seqlens(seqlens, len(seqlens))
    padded = _padded_cu_seqlens(seqlens, 8)
    for rank in range(2):
        for compact_index, padded_index in zip(
            _packed_layout_indices(compact, 32, 2, rank),
            _packed_layout_indices(padded, 32, 2, rank),
        ):
            assert torch.equal(compact_index, padded_index)


# =============================================================================
# Dispatch inside conversion.py (no GPU needed)
# =============================================================================


def test_convert_graph_packed_layout_validates_modes_and_trivial_edges():
    group = _FakeGroup(size=2, rank=0)
    cu_seqlens = torch.tensor([0, 8, 16], dtype=torch.int32)
    value = torch.arange(8.0).view(8, 1)

    with pytest.raises(ValueError, match="Unsupported target CP partition mode"):
        convert_graph_packed_layout(value, cu_seqlens, group, 0, "headwise")
    with pytest.raises(ValueError, match="Unsupported source CP partition mode"):
        convert_graph_packed_layout(
            value, cu_seqlens, group, 0, "zigzag", source_partition_mode="sbhd"
        )
    with pytest.raises(ValueError, match="1-D"):
        convert_graph_packed_layout(value, cu_seqlens.view(1, 3), group, 0, "zigzag")

    assert (
        convert_graph_packed_layout(
            value, cu_seqlens, group, 0, "zigzag", source_partition_mode="zigzag"
        )
        is value
    )
    assert (
        convert_graph_packed_layout(value, cu_seqlens, _FakeGroup(size=1, rank=0), 0, "zigzag")
        is value
    )


@pytest.mark.parametrize("validated", [True, False])
def test_converter_takes_graph_path_only_for_validated_packed_metadata(monkeypatch, validated):
    calls = []

    def fake_graph_convert(value, cu_seqlens, group, seq_dim, target_partition_mode, **kwargs):
        calls.append(("graph", value, cu_seqlens, group, seq_dim, target_partition_mode, kwargs))
        return value + 1

    def fake_redistribute(**kwargs):
        calls.append(("route", kwargs))
        return kwargs["x"] + 2

    def fake_get_route(packed_seq_params, source_partition_mode, target_partition_mode):
        calls.append(("lookup", packed_seq_params))
        return packed_seq_params.cp_partition_route

    monkeypatch.setattr(
        context_parallel_layout_conversion, "convert_graph_packed_layout", fake_graph_convert
    )
    monkeypatch.setattr(
        context_parallel_layout_conversion, "_redistribute_thd_layout", fake_redistribute
    )
    monkeypatch.setattr(
        context_parallel_layout_conversion, "get_thd_cp_partition_route", fake_get_route
    )
    cp_group = _FakeGroup(size=2, rank=1)
    cu_seqlens = torch.tensor([0, 8, 16, 16], dtype=torch.int32)
    route = object()
    packed_seq_params = SimpleNamespace(
        qkv_format="thd",
        cu_seqlens_q=cu_seqlens,
        cu_seqlens_q_padded=cu_seqlens,
        cp_partition_mode="zigzag",
        cp_partition_route=route,
        cu_seqlens_validated=validated,
    )
    x = torch.arange(16.0).view(8, 1, 2)

    converter = CpPartitionModeConverter(
        cp_group=cp_group,
        packed_seq_params=packed_seq_params,
        source_partition_mode="zigzag",
        target_partition_mode="contiguous",
        config=SimpleNamespace(cuda_graph_impl="chunk_wise"),
    )
    converted = converter.convert(value=x, seq_dim=0)

    assert packed_seq_params.cp_partition_mode == "contiguous"
    assert packed_seq_params.cp_partition_route is route
    if validated:
        # The static boundary buffer never reaches the host: no route lookup, graph path only.
        assert torch.equal(converted, x + 1)
        assert [call[0] for call in calls] == ["graph"]
        _, value, call_cu_seqlens, group, seq_dim, target, kwargs = calls[0]
        assert value is x
        assert call_cu_seqlens is cu_seqlens
        assert group is cp_group
        assert seq_dim == 0
        assert target == "contiguous"
        assert kwargs == {"source_partition_mode": "zigzag"}
    else:
        assert torch.equal(converted, x + 2)
        assert [call[0] for call in calls] == ["lookup", "route"]
        assert calls[1][1]["thd_cp_partition_route"] is route


def test_sequence_parallel_graph_safe_thd_conversion_keeps_tp_gather_and_scatter(monkeypatch):
    from megatron.core.tensor_parallel import mappings

    calls = []
    cp_group = _FakeGroup(size=2, rank=0)
    tp_group = _FakeGroup(size=2, rank=0)
    cu_seqlens = torch.tensor([0, 12, 24], dtype=torch.int32)
    x = torch.arange(24.0).view(2, 6, 2)

    def fake_gather(*, input_, tensor_parallel_output_grad, group):
        calls.append(("gather", tensor_parallel_output_grad, group))
        return input_

    def fake_graph_convert(value, cu_seqlens, group, seq_dim, target_partition_mode, **kwargs):
        calls.append(("graph", value, cu_seqlens, group, seq_dim, target_partition_mode, kwargs))
        return value

    def fail_redistribute(**kwargs):
        raise AssertionError("the eager all-to-all route must not run on the graph-safe path")

    def fake_scatter(*, input_, group):
        calls.append(("scatter", group))
        return input_

    monkeypatch.setattr(mappings, "gather_from_sequence_parallel_region", fake_gather)
    monkeypatch.setattr(
        context_parallel_layout_conversion, "convert_graph_packed_layout", fake_graph_convert
    )
    monkeypatch.setattr(
        context_parallel_layout_conversion, "_redistribute_thd_layout", fail_redistribute
    )
    monkeypatch.setattr(mappings, "scatter_to_sequence_parallel_region", fake_scatter)

    with pytest.warns(RuntimeWarning, match="naive TP gather"):
        converted = convert_cp_partition_mode(
            x=x,
            source_partition_mode="contiguous",
            target_partition_mode="zigzag",
            seq_dim=1,
            cu_seqlens=cu_seqlens,
            sequence_parallel=True,
            cp_group=cp_group,
            tp_group=tp_group,
            graph_safe=True,
        )

    assert torch.equal(converted, x)
    assert [call[0] for call in calls] == ["gather", "graph", "scatter"]
    assert calls[0] == ("gather", False, tp_group)
    _, value, call_cu_seqlens, group, seq_dim, target, kwargs = calls[1]
    assert torch.equal(value, x.movedim(1, 0))
    assert call_cu_seqlens is cu_seqlens
    assert group is cp_group
    assert seq_dim == 0
    assert target == "zigzag"
    assert kwargs == {"source_partition_mode": "contiguous"}
    assert calls[2] == ("scatter", tp_group)


# =============================================================================
# Distributed data movement (two CUDA ranks)
# =============================================================================


@pytest.mark.internal
@pytest.mark.parametrize(("source_layout", "target_layout"), _LAYOUT_EDGES)
@pytest.mark.parametrize(("max_num_seqs", "seqlens"), _CP2_PACKS)
def test_graph_packed_layout_matches_eager_route(
    source_layout, target_layout, max_num_seqs, seqlens
):
    _skip_unless_two_cuda_ranks()
    cp_size = 2
    Utils.initialize_model_parallel(tensor_model_parallel_size=1, context_parallel_size=cp_size)
    try:
        cp_group = parallel_state.get_context_parallel_group()
        cp_rank = cp_group.rank()
        device = torch.device(f"cuda:{torch.cuda.current_device()}")
        cu_seqlens = _padded_cu_seqlens(seqlens, max_num_seqs, device=device)
        full = _global_tokens(_CP2_CAPACITY, seed=1, device=device)
        full_upstream = _global_tokens(_CP2_CAPACITY, seed=2, device=device)

        source = _shard(full, cu_seqlens, cp_size, cp_rank, source_layout)
        graph_input = source.clone().requires_grad_(True)
        eager_input = source.clone().requires_grad_(True)
        upstream = _shard(full_upstream, cu_seqlens, cp_size, cp_rank, target_layout)

        graph_output = convert_graph_packed_layout(
            graph_input, cu_seqlens, cp_group, 0, target_layout
        )
        eager_output = convert_cp_partition_mode(
            x=eager_input,
            source_partition_mode=source_layout,
            target_partition_mode=target_layout,
            seq_dim=0,
            cu_seqlens=cu_seqlens,
            cp_group=cp_group,
        )
        expected_output = _shard(full, cu_seqlens, cp_size, cp_rank, target_layout)
        assert graph_output.shape == source.shape
        assert torch.equal(graph_output, expected_output)
        assert torch.equal(graph_output, eager_output)

        graph_output.backward(upstream)
        eager_output.backward(upstream)
        expected_grad = _shard(full_upstream, cu_seqlens, cp_size, cp_rank, source_layout)
        assert torch.equal(graph_input.grad, expected_grad)
        assert torch.equal(graph_input.grad, eager_input.grad)
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.internal
@pytest.mark.parametrize("seq_dim", [0, 1])
def test_graph_packed_layout_round_trip_restores_input(seq_dim):
    _skip_unless_two_cuda_ranks()
    cp_size = 2
    Utils.initialize_model_parallel(tensor_model_parallel_size=1, context_parallel_size=cp_size)
    try:
        cp_group = parallel_state.get_context_parallel_group()
        cp_rank = cp_group.rank()
        device = torch.device(f"cuda:{torch.cuda.current_device()}")
        for seed, (max_num_seqs, seqlens) in enumerate(_CP2_PACKS):
            cu_seqlens = _padded_cu_seqlens(seqlens, max_num_seqs, device=device)
            full = _global_tokens(_CP2_CAPACITY, seed=seed, device=device, seq_dim=seq_dim)
            full_upstream = _global_tokens(
                _CP2_CAPACITY, seed=seed + 100, device=device, seq_dim=seq_dim
            )
            zigzag = _shard(full, cu_seqlens, cp_size, cp_rank, "zigzag", seq_dim=seq_dim)
            upstream = _shard(
                full_upstream, cu_seqlens, cp_size, cp_rank, "zigzag", seq_dim=seq_dim
            )
            value = zigzag.clone().requires_grad_(True)

            contiguous = convert_graph_packed_layout(
                value, cu_seqlens, cp_group, seq_dim, "contiguous"
            )
            expected_contiguous = _shard(
                full, cu_seqlens, cp_size, cp_rank, "contiguous", seq_dim=seq_dim
            )
            assert torch.equal(contiguous, expected_contiguous)
            restored = convert_graph_packed_layout(
                contiguous, cu_seqlens, cp_group, seq_dim, "zigzag"
            )
            assert torch.equal(restored, zigzag)

            restored.backward(upstream)
            assert torch.equal(value.grad, upstream)
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.internal
@pytest.mark.parametrize(("source_layout", "target_layout"), _LAYOUT_EDGES)
def test_converter_with_validated_metadata_matches_eager_route(source_layout, target_layout):
    _skip_unless_two_cuda_ranks()
    cp_size = 2
    Utils.initialize_model_parallel(tensor_model_parallel_size=1, context_parallel_size=cp_size)
    try:
        cp_group = parallel_state.get_context_parallel_group()
        cp_rank = cp_group.rank()
        device = torch.device(f"cuda:{torch.cuda.current_device()}")
        config = SimpleNamespace(cuda_graph_impl="chunk_wise")
        for seed, (max_num_seqs, seqlens) in enumerate(_CP2_PACKS):
            cu_seqlens = _padded_cu_seqlens(seqlens, max_num_seqs, device=device)
            full = _global_tokens(_CP2_CAPACITY, seed=seed, device=device)
            source = _shard(full, cu_seqlens, cp_size, cp_rank, source_layout)
            # The metadata the chunk-wise graph rebuilds inside the captured block: static
            # boundary buffers, validated on the host before the replay, and no route.
            graph_metadata = SimpleNamespace(
                qkv_format="thd",
                cu_seqlens_q=cu_seqlens,
                cu_seqlens_q_padded=cu_seqlens,
                cp_partition_mode=source_layout,
                cp_partition_route=None,
                cu_seqlens_validated=True,
            )
            eager_metadata = SimpleNamespace(
                qkv_format="thd",
                cu_seqlens_q=cu_seqlens,
                cu_seqlens_q_padded=cu_seqlens,
                cp_partition_mode=source_layout,
                cp_partition_route=None,
            )
            with warnings.catch_warnings():
                # The missing-route fallback of the eager path warns; the graph path must not
                # even look for the route. (Only that warning is promoted: the collective
                # itself may carry a torch deprecation warning.)
                warnings.filterwarnings(
                    "error", category=FutureWarning, message=".*missing precomputed.*"
                )
                graph_output = CpPartitionModeConverter(
                    cp_group=cp_group,
                    packed_seq_params=graph_metadata,
                    source_partition_mode=source_layout,
                    target_partition_mode=target_layout,
                    config=config,
                ).convert(value=source, seq_dim=0)
            with pytest.warns(FutureWarning, match="missing precomputed"):
                eager_output = CpPartitionModeConverter(
                    cp_group=cp_group,
                    packed_seq_params=eager_metadata,
                    source_partition_mode=source_layout,
                    target_partition_mode=target_layout,
                    config=config,
                ).convert(value=source, seq_dim=0)
            assert graph_metadata.cp_partition_mode == target_layout
            assert graph_metadata.cp_partition_route is None
            assert torch.equal(graph_output, eager_output)
            assert torch.equal(
                graph_output, _shard(full, cu_seqlens, cp_size, cp_rank, target_layout)
            )
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.internal
def test_graph_packed_layout_replays_with_live_cu_seqlens():
    """Capture one conversion and replay it for other packs by refreshing the static buffers."""
    _skip_unless_two_cuda_ranks()
    cp_size = 2
    Utils.initialize_model_parallel(tensor_model_parallel_size=1, context_parallel_size=cp_size)
    try:
        cp_group = parallel_state.get_context_parallel_group()
        cp_rank = cp_group.rank()
        device = torch.device(f"cuda:{torch.cuda.current_device()}")
        max_num_seqs = max(max_num_seqs for max_num_seqs, _ in _CP2_PACKS)
        local_tokens = _CP2_CAPACITY // cp_size
        static_cu_seqlens = torch.zeros(max_num_seqs + 1, dtype=torch.int32, device=device)
        static_input = torch.zeros(
            local_tokens, 1, _HIDDEN, dtype=torch.bfloat16, device=device, requires_grad=True
        )
        static_upstream = torch.zeros_like(static_input)

        def load_pack(seqlens, seed):
            cu_seqlens = _padded_cu_seqlens(seqlens, max_num_seqs, device=device)
            full = _global_tokens(_CP2_CAPACITY, seed=seed, device=device)
            full_upstream = _global_tokens(_CP2_CAPACITY, seed=seed + 100, device=device)
            with torch.no_grad():
                static_cu_seqlens.copy_(cu_seqlens)
                static_input.copy_(_shard(full, cu_seqlens, cp_size, cp_rank, "zigzag"))
                static_upstream.copy_(
                    _shard(full_upstream, cu_seqlens, cp_size, cp_rank, "contiguous")
                )
            return (
                _shard(full, cu_seqlens, cp_size, cp_rank, "contiguous"),
                _shard(full_upstream, cu_seqlens, cp_size, cp_rank, "zigzag"),
            )

        packs = [seqlens for _, seqlens in _CP2_PACKS]
        # Warm up on a side stream: communicator creation is not capturable.
        load_pack(packs[0], seed=0)
        side_stream = torch.cuda.Stream()
        side_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side_stream):
            for _ in range(2):
                warmup = convert_graph_packed_layout(
                    static_input, static_cu_seqlens, cp_group, 0, "contiguous"
                )
                warmup.backward(static_upstream)
        torch.cuda.current_stream().wait_stream(side_stream)
        torch.cuda.synchronize()
        torch.distributed.barrier()
        # Allocate the gradient inside the capture so that replays write it in place.
        static_input.grad = None

        graph = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(
                graph, stream=side_stream, capture_error_mode="thread_local"
            ):
                static_output = convert_graph_packed_layout(
                    static_input, static_cu_seqlens, cp_group, 0, "contiguous"
                )
                static_output.backward(static_upstream)

            for seed, seqlens in enumerate(packs, start=1):
                expected_output, expected_grad = load_pack(seqlens, seed)
                graph.replay()
                torch.cuda.synchronize()
                assert torch.equal(static_output, expected_output)
                assert torch.equal(static_input.grad, expected_grad)
        finally:
            # Release the captured NCCL graph nodes before tearing down the CP process group.
            graph.reset()
            del graph
            gc.collect()
            torch.cuda.synchronize()
    finally:
        Utils.destroy_model_parallel()
