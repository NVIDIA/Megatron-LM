# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Unit tests for the CheckpointableTensor coordinate helpers.

The helpers only set attributes, so these tests need neither DCP nor a process group.
"""

import pytest
import torch

from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental.checkpointable import (
    copy_checkpoint_coordinates,
    set_checkpoint_coordinates,
    split_checkpointable_tensor,
)


def _coordinates(tensor: torch.Tensor) -> tuple:
    return (tensor.global_shape, tensor.global_offsets, tensor.local_offsets, tensor.local_sizes)


def test_set_checkpoint_coordinates_places_rows():
    """A shard of rows 6-10 of a (16, 4) tensor is one chunk at offset (6, 0)."""
    shard = torch.zeros(5, 4)
    set_checkpoint_coordinates(shard, (16, 4), 6)
    assert _coordinates(shard) == ((16, 4), ((6, 0),), ((0, 0),), ((5, 4),))


def test_set_checkpoint_coordinates_empty_shard_has_no_chunks():
    """An empty shard keeps the global shape but describes no chunk."""
    shard = torch.zeros(0, 4)
    set_checkpoint_coordinates(shard, (16, 4), 0)
    assert _coordinates(shard) == ((16, 4), (), (), ())


def test_copy_checkpoint_coordinates():
    """Elementwise state takes its parameter's coordinates; other shapes are rejected."""
    parameter = torch.zeros(5, 4)
    set_checkpoint_coordinates(parameter, (16, 4), 6)

    state = torch.zeros(5, 4)
    copy_checkpoint_coordinates(parameter, state)
    assert _coordinates(state) == _coordinates(parameter)

    with pytest.raises(ValueError):
        copy_checkpoint_coordinates(parameter, torch.zeros(5))


def test_split_checkpointable_tensor():
    """Rows 6-10 of a fused (16, 4) tensor split into its two (8, 4) halves."""
    shard = torch.arange(20.0).view(5, 4)
    set_checkpoint_coordinates(shard, (16, 4), 6)

    first, second = split_checkpointable_tensor(shard, (8, 8), 0)

    assert first.data_ptr() == shard[0:2].data_ptr()
    torch.testing.assert_close(first, shard[0:2], rtol=0, atol=0)
    assert _coordinates(first) == ((8, 4), ((6, 0),), ((0, 0),), ((2, 4),))

    assert second.data_ptr() == shard[2:5].data_ptr()
    torch.testing.assert_close(second, shard[2:5], rtol=0, atol=0)
    assert _coordinates(second) == ((8, 4), ((0, 0),), ((0, 0),), ((3, 4),))


def test_split_checkpointable_tensor_section_outside_shard():
    """A section the shard does not reach is an empty view with no chunks."""
    shard = torch.zeros(3, 4)
    set_checkpoint_coordinates(shard, (16, 4), 0)

    first, second = split_checkpointable_tensor(shard, (8, 8), 0)

    assert first.shape == (3, 4)
    assert second.shape == (0, 4)
    assert _coordinates(second) == ((8, 4), (), (), ())


def test_split_checkpointable_tensor_rejects_uncovered_dimension():
    """Split sizes must add up to the logical tensor's size along the split dimension."""
    shard = torch.zeros(3, 4)
    set_checkpoint_coordinates(shard, (16, 4), 0)
    with pytest.raises(ValueError):
        split_checkpointable_tensor(shard, (8, 4), 0)
