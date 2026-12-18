# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Run-coalesced recurrent-state copies match fancy-indexed assignment."""

import pytest
import torch

from megatron.core.inference.contexts.mamba_slot_allocator import _copy_slot_runs


@pytest.mark.parametrize(
    "dst_rows,src_rows",
    [
        ([], []),
        ([3], [0]),
        ([2, 3, 4, 9, 10], [0, 1, 2, 5, 6]),
        ([7, 1, 2, 0], [3, 4, 5, 1]),
        ([5, 6, 7], [-1, 0, 1]),
        ([-1, 0], [2, 3]),
    ],
)
def test_copy_slot_runs_matches_fancy_indexing(dst_rows, src_rows):
    torch.manual_seed(0)
    src = torch.randn(3, 8, 2, 4)
    expected = torch.randn(3, 12, 2, 4)
    actual = expected.clone()
    if dst_rows:
        expected[:, torch.tensor(dst_rows)] = src[:, torch.tensor(src_rows)]
    _copy_slot_runs(actual, dst_rows, src, src_rows)
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("rows", [[], [3], [2, 3, 4, 9], [7, 1, 2, 0, 2], [-1, 0]])
def test_zero_slot_runs_matches_fancy_indexing(rows):
    from megatron.core.inference.contexts.mamba_slot_allocator import _zero_slot_runs

    torch.manual_seed(0)
    expected = torch.randn(3, 12, 2, 4)
    actual = expected.clone()
    if rows:
        expected[:, torch.tensor(rows)] = 0.0
    _zero_slot_runs(actual, rows)
    assert torch.equal(actual, expected)
