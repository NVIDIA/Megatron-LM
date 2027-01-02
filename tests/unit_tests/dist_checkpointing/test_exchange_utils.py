# Copyright (c) 2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Unit tests for gather-object exchange helpers in ``exchange_utils``."""

from unittest import mock

import pytest
import torch

from megatron.core.dist_checkpointing.core import CheckpointingException
from megatron.core.dist_checkpointing.exchange_utils import (
    ShardDistribution,
    exchange_loaded_objects_gather_object,
    exchange_loaded_tensors_gather_object,
)


def _fake_all_gather(per_rank_payloads):
    """Return a side_effect mimicking ``torch.distributed.all_gather_object``."""

    def _all_gather(output_list, _local_obj, group=None):
        assert len(output_list) == len(per_rank_payloads)
        for idx, payload in enumerate(per_rank_payloads):
            output_list[idx] = payload

    return _all_gather


class TestExchangeLoadedGatherObject:
    def test_exchange_loaded_objects_merges_all_ranks_without_mutating_inputs(self):
        rank_dicts = [
            {("obj0", (0,), (1,)): {"rank": 0}, ("obj1", (1,), (1,)): {"rank": 0}},
            {},
            {("obj2", (2,), (1,)): {"rank": 2}},
        ]
        snapshots = [dict(d) for d in rank_dicts]

        with (
            mock.patch("torch.distributed.get_world_size", return_value=len(rank_dicts)),
            mock.patch(
                "torch.distributed.all_gather_object", side_effect=_fake_all_gather(rank_dicts)
            ),
        ):
            merged = exchange_loaded_objects_gather_object(rank_dicts[0])

        assert merged == {
            ("obj0", (0,), (1,)): {"rank": 0},
            ("obj1", (1,), (1,)): {"rank": 0},
            ("obj2", (2,), (1,)): {"rank": 2},
        }
        assert rank_dicts == snapshots

    def test_exchange_loaded_objects_empty_gather_list(self):
        """Synthetic 0-rank boundary test for an empty gathered list."""
        with (
            mock.patch("torch.distributed.get_world_size", return_value=0),
            mock.patch("torch.distributed.all_gather_object", side_effect=_fake_all_gather([])),
        ):
            merged = exchange_loaded_objects_gather_object({})

        assert merged == {}

    def test_exchange_loaded_objects_duplicate_shard_ids_raises(self):
        dup_id = ("dup_obj", (0,), (1,))
        rank_dicts = [{dup_id: 1}, {dup_id: 2}]

        with (
            mock.patch("torch.distributed.get_world_size", return_value=len(rank_dicts)),
            mock.patch(
                "torch.distributed.all_gather_object", side_effect=_fake_all_gather(rank_dicts)
            ),
        ):
            with pytest.raises(CheckpointingException, match="Duplicate shard ids"):
                exchange_loaded_objects_gather_object(rank_dicts[0])

    def test_exchange_loaded_tensors_merges_all_ranks_without_mutating_inputs(self):
        t0 = torch.tensor([1.0])
        t1 = torch.tensor([2.0])
        rank_dicts = [{("t0", (0,), None): t0}, {}, {("t1", (1,), None): t1}]
        snapshots = [dict(d) for d in rank_dicts]
        shard_distribution = ShardDistribution({}, set(), {}, {})

        with (
            mock.patch("torch.distributed.get_world_size", return_value=len(rank_dicts)),
            mock.patch(
                "torch.distributed.all_gather_object", side_effect=_fake_all_gather(rank_dicts)
            ),
        ):
            merged = exchange_loaded_tensors_gather_object(rank_dicts[0], {}, shard_distribution)

        assert set(merged.keys()) == {("t0", (0,), None), ("t1", (1,), None)}
        assert merged[("t0", (0,), None)] is t0
        assert merged[("t1", (1,), None)] is t1
        assert rank_dicts == snapshots

    def test_exchange_loaded_tensors_empty_gather_list(self):
        """Synthetic 0-rank boundary test for an empty gathered list."""
        shard_distribution = ShardDistribution({}, set(), {}, {})

        with (
            mock.patch("torch.distributed.get_world_size", return_value=0),
            mock.patch("torch.distributed.all_gather_object", side_effect=_fake_all_gather([])),
        ):
            merged = exchange_loaded_tensors_gather_object({}, {}, shard_distribution)

        assert merged == {}

    def test_exchange_loaded_tensors_duplicate_shard_ids_raises(self):
        dup_id = ("dup_tensor", (0,), None)
        rank_dicts = [{dup_id: torch.tensor([1.0])}, {dup_id: torch.tensor([2.0])}]
        shard_distribution = ShardDistribution({}, set(), {}, {})

        with (
            mock.patch("torch.distributed.get_world_size", return_value=len(rank_dicts)),
            mock.patch(
                "torch.distributed.all_gather_object", side_effect=_fake_all_gather(rank_dicts)
            ),
        ):
            with pytest.raises(CheckpointingException, match="Duplicate shard ids"):
                exchange_loaded_tensors_gather_object(rank_dicts[0], {}, shard_distribution)
