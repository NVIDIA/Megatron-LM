# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

from unittest.mock import Mock

import pytest
import torch

from megatron.core.dist_checkpointing import ShardedTensor, validation
from megatron.core.dist_checkpointing.core import CheckpointingException
from megatron.core.dist_checkpointing.validation import determine_global_metadata


def test_determine_global_metadata_uses_explicit_process_group(monkeypatch):
    process_group = Mock()
    metadata = Mock()
    shard = Mock()
    shard.without_data.return_value = metadata
    get_world_size = Mock(return_value=2)
    all_gather_object = Mock()
    monkeypatch.setattr(torch.distributed, "get_world_size", get_world_size)
    monkeypatch.setattr(torch.distributed, "all_gather_object", all_gather_object)

    local_metadata, global_metadata = determine_global_metadata(
        {"model": shard}, process_group=process_group
    )

    assert local_metadata == [metadata]
    assert global_metadata == [None, None]
    get_world_size.assert_called_once_with(group=process_group)
    all_gather_object.assert_called_once_with(global_metadata, local_metadata, group=process_group)


def test_integrity_checks_use_subgroup_leader(monkeypatch, tmp_path):
    """Global rank 2 leads a group loading a different checkpoint from rank 0."""
    group = Mock()
    dist = torch.distributed
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda group=None: 2 if group else 4)
    monkeypatch.setattr(dist, "get_rank", lambda group=None: 0 if group else 2)
    monkeypatch.setattr(dist, "get_global_rank", lambda pg, rank: 2 + rank)
    broadcast = Mock()
    monkeypatch.setattr(dist, "broadcast_object_list", broadcast)

    with pytest.raises(CheckpointingException, match="manifest not found"):
        validation.verify_integrity_manifest(tmp_path, process_group=group)
    assert broadcast.call_args.kwargs == {"src": 2, "group": group}

    common = {"iteration": 5}
    validation.validate_sharding_integrity([[], []], common, process_group=group)
    broadcast.assert_called_with([common], src=2, group=group)

    shard = ShardedTensor.from_rank_offsets("weight", torch.ones(1))
    with pytest.raises(CheckpointingException, match="Invalid sharding pattern"):
        validation.validate_integrity_and_strict_load(
            {},
            validation.StrictHandling.ASSUME_OK_UNEXPECTED,
            validate_access_integrity=True,
            global_metadata=[[shard], [shard]],
            process_group=group,
        )
