# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Unit tests for the CheckpointableTensor coordinate helpers.

The helpers only set attributes, so most tests need neither DCP nor a process group.
"""

import pytest
import torch
import torch.distributed.checkpoint as dcp

from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental.checkpointable import (
    copy_checkpoint_coordinates,
    set_checkpoint_coordinates,
    split_checkpointable_tensor,
)


def test_set_checkpoint_coordinates_places_rows():
    """A shard of rows 6-10 of a (16, 4) tensor is one chunk at offset (6, 0)."""
    shard = torch.zeros(5, 4)
    set_checkpoint_coordinates(shard, (16, 4), 6)
    assert shard.global_shape == (16, 4)
    assert shard.global_offsets == ((6, 0),)
    assert shard.local_offsets == ((0, 0),)
    assert shard.local_sizes == ((5, 4),)


def test_set_checkpoint_coordinates_empty_shard_is_one_empty_chunk():
    """An empty shard is one chunk of zero rows, so DCP still sees the tensor."""
    shard = torch.zeros(0, 4)
    set_checkpoint_coordinates(shard, (16, 4), 16)
    assert shard.global_shape == (16, 4)
    assert shard.global_offsets == ((16, 0),)
    assert shard.local_offsets == ((0, 0),)
    assert shard.local_sizes == ((0, 4),)


@pytest.mark.parametrize(
    "shape, global_shape, row_offset",
    [
        ((5,), (16, 4), 0),  # different number of dims
        ((5, 3), (16, 4), 0),  # different trailing dim
        ((0, 3), (16, 4), 0),  # empty, but still a different trailing dim
        ((5, 4), (16, 4), 12),  # rows past the end
        ((0, 4), (16, 4), 17),  # empty, but its offset is past the end
        ((5, 4), (16, 4), -1),  # negative offset
    ],
)
def test_set_checkpoint_coordinates_rejects_invalid_shards(shape, global_shape, row_offset):
    """A shard that is not rows of the logical tensor gets no coordinates."""
    with pytest.raises(ValueError):
        set_checkpoint_coordinates(torch.zeros(shape), global_shape, row_offset)


def test_tensor_empty_on_every_rank_round_trips_through_dcp(tmp_path):
    """A tensor with no rows is still saved, so loading it does not report a missing key."""

    def empty_shard():
        shard = torch.zeros(0, 4)
        set_checkpoint_coordinates(shard, (0, 4), 0)
        return shard

    dcp.save({"weight": empty_shard()}, checkpoint_id=tmp_path, no_dist=True)
    dcp.load({"weight": empty_shard()}, checkpoint_id=tmp_path, no_dist=True)


def test_copy_checkpoint_coordinates():
    """Elementwise state takes its parameter's coordinates; other shapes are rejected."""
    parameter = torch.zeros(5, 4)
    set_checkpoint_coordinates(parameter, (16, 4), 6)

    state = torch.zeros(5, 4)
    copy_checkpoint_coordinates(parameter, state)
    assert state.global_shape == parameter.global_shape
    assert state.global_offsets == parameter.global_offsets
    assert state.local_offsets == parameter.local_offsets
    assert state.local_sizes == parameter.local_sizes

    with pytest.raises(ValueError):
        copy_checkpoint_coordinates(parameter, torch.zeros(5))


def test_split_checkpointable_tensor():
    """Rows 6-10 of a fused (16, 4) tensor split into its two (8, 4) halves."""
    shard = torch.arange(20.0).view(5, 4)
    set_checkpoint_coordinates(shard, (16, 4), 6)

    first, second = split_checkpointable_tensor(shard, (8, 8))

    assert first.data_ptr() == shard[0:2].data_ptr()
    torch.testing.assert_close(first, shard[0:2], rtol=0, atol=0)
    assert first.global_shape == (8, 4)
    assert first.global_offsets == ((6, 0),)
    assert first.local_offsets == ((0, 0),)
    assert first.local_sizes == ((2, 4),)

    assert second.data_ptr() == shard[2:5].data_ptr()
    torch.testing.assert_close(second, shard[2:5], rtol=0, atol=0)
    assert second.global_shape == (8, 4)
    assert second.global_offsets == ((0, 0),)
    assert second.local_offsets == ((0, 0),)
    assert second.local_sizes == ((3, 4),)


def test_split_checkpointable_tensor_section_outside_shard():
    """A section the shard does not reach is an empty chunk inside that section."""
    # Rows 0-2: the second section starts after the shard.
    shard = torch.zeros(3, 4)
    set_checkpoint_coordinates(shard, (16, 4), 0)
    first, second = split_checkpointable_tensor(shard, (8, 8))
    assert first.shape == (3, 4)
    assert second.global_shape == (8, 4)
    assert second.global_offsets == ((0, 0),)
    assert second.local_offsets == ((0, 0),)
    assert second.local_sizes == ((0, 4),)

    # Rows 13-15: the first section ends before the shard.
    shard = torch.zeros(3, 4)
    set_checkpoint_coordinates(shard, (16, 4), 13)
    first, second = split_checkpointable_tensor(shard, (8, 8))
    assert first.global_shape == (8, 4)
    assert first.global_offsets == ((8, 0),)
    assert first.local_offsets == ((0, 0),)
    assert first.local_sizes == ((0, 4),)
    assert second.global_shape == (8, 4)
    assert second.global_offsets == ((5, 0),)
    assert second.local_offsets == ((0, 0),)
    assert second.local_sizes == ((3, 4),)


def test_split_checkpointable_tensor_rejects_uncovered_rows():
    """Split sizes must add up to the logical tensor's rows."""
    shard = torch.zeros(3, 4)
    set_checkpoint_coordinates(shard, (16, 4), 0)
    with pytest.raises(ValueError):
        split_checkpointable_tensor(shard, (8, 4))
