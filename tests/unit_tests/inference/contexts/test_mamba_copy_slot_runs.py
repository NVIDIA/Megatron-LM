# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Recurrent-state copies and clears match indexed assignment for both state tensors."""

from types import SimpleNamespace

import pytest
import torch

from megatron.core.inference.contexts.mamba_slot_allocator import (
    MambaSlotAllocator,
    _copy_slot_runs,
    _slot_runs,
    _zero_slot_runs,
)


def _states(rows):
    return torch.randn(3, rows, 2, 4), torch.randn(3, rows, 3, 2, 4)


@pytest.mark.parametrize(
    "dst_rows,src_rows",
    [
        ([], []),
        ([3], [0]),
        ([2, 3, 4, 9, 10], [0, 1, 2, 5, 6]),
        ([7, 1, 2, 0], [3, 4, 5, 1]),
        ([5, 6, 7], [-1, 0, 1]),
        ([-12, -1, 3], [-8, 3, 3]),
    ],
)
def test_copy_slot_runs_matches_fancy_indexing(dst_rows, src_rows):
    src = _states(8)
    expected = _states(12)
    actual = tuple(t.clone() for t in expected)
    for dst, live in zip(expected, src):
        dst[:, dst_rows] = live[:, src_rows]
    _copy_slot_runs(actual, dst_rows, src, src_rows)
    for got, reference in zip(actual, expected):
        assert torch.equal(got, reference)


@pytest.mark.parametrize("rows", [[], [3], [2, 3, 4, 9], [7, 1, 2, 0, 2], [-12, -1, 0, 5]])
def test_zero_slot_runs_matches_fancy_indexing(rows):
    expected = _states(12)
    actual = tuple(t.clone() for t in expected)
    for state in expected:
        state[:, rows] = 0.0
    _zero_slot_runs(actual, rows)
    for got, reference in zip(actual, expected):
        assert torch.equal(got, reference)


@pytest.mark.parametrize("bad_row", [-9, 8])
def test_slot_bounds_checked_before_writes(bad_row):
    dst, src = _states(8), _states(8)
    before = tuple(t.clone() for t in dst)
    with pytest.raises(IndexError):
        _zero_slot_runs(dst, [0, bad_row])
    with pytest.raises(IndexError):
        _copy_slot_runs(dst, [0, bad_row], src, [0, 1])
    with pytest.raises(IndexError):
        _copy_slot_runs(dst, [0, 1], src, [0, bad_row])
    for got, reference in zip(dst, before):
        assert torch.equal(got, reference)


def test_fragmented_rows_still_use_slices():
    assert _slot_runs([0, 2, 4, 6], [0, 1, 2, 3]) == [(2 * i, i, 1) for i in range(4)]
    assert _slot_runs([1, 2, 5, 6, 8, 9], [0, 1, 2, 3, 4, 5]) == [(1, 0, 2), (5, 2, 2), (8, 4, 2)]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("rows", [1, 8, 32, 128])
@pytest.mark.parametrize("fragmented", [False, True])
def test_slot_updates_do_not_allocate_device_storage(rows, fragmented):
    """Include index bookkeeping and both state tensors in the allocation check."""
    if torch.cuda.get_allocator_backend() != "native":
        pytest.skip("requires native CUDA allocator counters")
    live = tuple(t.cuda() for t in _states(2 * rows))
    cache = tuple(t.cuda() for t in _states(2 * rows))
    indices = list(range(rows))
    slots = [2 * i for i in indices] if fragmented else indices
    mapping = torch.arange(rows, dtype=torch.int32, device="cpu")
    if fragmented:
        mapping = 2 * mapping.flip(0)
    allocator = SimpleNamespace(
        conv_states=cache[0],
        ssm_states=cache[1],
        context=SimpleNamespace(
            mamba_conv_states=live[0],
            mamba_ssm_states=live[1],
            mamba_metadata=SimpleNamespace(request_to_mamba_state_idx=mapping),
        ),
    )
    expected = tuple(t.clone() for t in cache)
    for dst, src in zip(expected, live):
        dst[:, slots] = src[:, mapping.tolist()]

    clear = mapping.tolist()
    expected_live = tuple(t.clone() for t in live)
    for state in expected_live:
        state[:, clear] = 0

    with torch.device("cuda"):
        before = torch.cuda.memory_stats()["allocation.all.allocated"]
        MambaSlotAllocator.store_from_live_batch(allocator, slots, indices)
        _zero_slot_runs(live, clear)
        assert torch.cuda.memory_stats()["allocation.all.allocated"] == before
    for dst, reference in zip(cache, expected):
        assert torch.equal(dst, reference)
    for src, reference in zip(live, expected_live):
        assert torch.equal(src, reference)
