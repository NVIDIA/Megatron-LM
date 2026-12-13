# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Unit and distributed regression tests for parallel_state.create_all_gather_groups (#4261)."""

from unittest.mock import patch

import pytest
import torch

from megatron.core import parallel_state as ps


class _FakeGroup:
    """Minimal ProcessGroup stand-in recording member ranks."""

    def __init__(self, ranks):
        self.ranks = list(ranks)

    def size(self):
        """Return group size."""
        return len(self.ranks)


def test_create_all_gather_groups_reuses_saved_expert_rank_sets_custom_order_and_offset():
    """Verify create_all_gather_groups uses _EXPERT_WEIGHT_REPLICA_RANK_SETS directly.

    Guards against hardcoding `order='tp-cp-ep-dp-pp'` or `rank_offset=0` when
    constructing the expert DP all-gather communicator.
    """
    dense_rank_sets = [[8, 9, 10, 11], [12, 13, 14, 15]]
    expert_rank_sets = [[8, 12], [9, 13], [10, 14], [11, 15]]
    created = []

    def _fake_create_group(ranks, timeout=None, pg_options=None, group_desc=None):
        del timeout, pg_options
        grp = _FakeGroup(ranks)
        created.append((group_desc, list(ranks), grp))
        return grp

    with (
        patch.object(ps, "_WEIGHT_REPLICA_RANK_SETS", dense_rank_sets),
        patch.object(ps, "_EXPERT_WEIGHT_REPLICA_RANK_SETS", expert_rank_sets),
        patch.object(ps, "is_initialized", return_value=True),
        patch.object(ps, "get_expert_model_parallel_world_size", return_value=2),
        patch.object(ps, "get_data_parallel_group", return_value=_FakeGroup([8, 9, 10, 11])),
        patch.object(ps, "get_expert_data_parallel_group", return_value=_FakeGroup([8, 12])),
        patch.object(ps, "create_group", side_effect=_fake_create_group),
        patch.object(torch.distributed, "get_rank", return_value=12),
    ):
        dp_ag, expt_ag = ps.create_all_gather_groups(for_expert_parallelism=True)

    assert dp_ag is not None and dp_ag.ranks == [12, 13, 14, 15]
    assert expt_ag is not None and expt_ag.ranks == [8, 12]
    expert_calls = [ranks for desc, ranks, _ in created if desc == "EXPERT_DATA_PARALLEL_GROUP_AG"]
    assert expert_calls == expert_rank_sets


def test_create_all_gather_groups_partial_distopt_expert_shards():
    """Verify expert AG groups chunk saved rank sets by inner partial-DistOpt size."""
    dense_rank_sets = [[0, 1, 2, 3, 4, 5, 6, 7]]
    expert_rank_sets = [[0, 1, 2, 3], [4, 5, 6, 7]]
    created = []

    def _fake_create_group(ranks, timeout=None, pg_options=None, group_desc=None):
        del timeout, pg_options
        grp = _FakeGroup(ranks)
        created.append((group_desc, list(ranks), grp))
        return grp

    with (
        patch.object(ps, "_WEIGHT_REPLICA_RANK_SETS", dense_rank_sets),
        patch.object(ps, "_EXPERT_WEIGHT_REPLICA_RANK_SETS", expert_rank_sets),
        patch.object(ps, "is_initialized", return_value=True),
        patch.object(ps, "get_expert_model_parallel_world_size", return_value=2),
        patch.object(ps, "get_data_parallel_group", return_value=_FakeGroup([0, 1, 2, 3])),
        patch.object(ps, "get_expert_data_parallel_group", return_value=_FakeGroup([0, 1])),
        patch.object(ps, "create_group", side_effect=_fake_create_group),
        patch.object(torch.distributed, "get_rank", return_value=6),
    ):
        dp_ag, expt_ag = ps.create_all_gather_groups(for_expert_parallelism=True)

    assert dp_ag is not None and dp_ag.ranks == [4, 5, 6, 7]
    assert expt_ag is not None and expt_ag.ranks == [6, 7]
    expert_calls = [ranks for desc, ranks, _ in created if desc == "EXPERT_DATA_PARALLEL_GROUP_AG"]
    assert expert_calls == [[0, 1], [2, 3], [4, 5], [6, 7]]


def test_destroy_model_parallel_resets_expert_weight_replica_rank_sets():
    """Verify destroy_model_parallel clears _EXPERT_WEIGHT_REPLICA_RANK_SETS."""
    if not torch.distributed.is_initialized():
        with patch.object(ps, "_EXPERT_WEIGHT_REPLICA_RANK_SETS", [[0, 1]]):
            ps.destroy_model_parallel()
            assert ps._EXPERT_WEIGHT_REPLICA_RANK_SETS is None
        return

    ps.initialize_model_parallel(
        tensor_model_parallel_size=1, pipeline_model_parallel_size=1, expert_model_parallel_size=1
    )
    assert ps._EXPERT_WEIGHT_REPLICA_RANK_SETS is not None
    ps.destroy_model_parallel()
    assert ps._EXPERT_WEIGHT_REPLICA_RANK_SETS is None


@pytest.mark.parametrize(
    "order,tp_size,etp_size,ep_size,pp_size",
    [
        ("tp-cp-ep-pp-dp", 2, 1, 2, 2),
        ("tp-cp-dp-ep-pp", 1, 1, 2, 2),
        ("tp-cp-ep-dp-pp", 1, 1, 2, 2),
    ],
)
def test_expert_all_gather_group_matches_expt_dp_across_orders(
    order, tp_size, etp_size, ep_size, pp_size
):
    """Distributed NCCL check that expt_dp_ag matches expt_dp for custom orders."""
    if not torch.distributed.is_initialized() or torch.distributed.get_world_size() < 8:
        pytest.skip("Requires distributed world_size >= 8")

    pg_collection = ps.initialize_model_parallel(
        tensor_model_parallel_size=tp_size,
        expert_tensor_parallel_size=etp_size,
        pipeline_model_parallel_size=pp_size,
        expert_model_parallel_size=ep_size,
        order=order,
        create_separate_param_all_gather_groups=True,
    )
    try:
        assert pg_collection.expt_dp_ag is not None
        assert pg_collection.expt_dp_ag is not pg_collection.expt_dp
        expected_ranks = torch.distributed.get_process_group_ranks(pg_collection.expt_dp)
        actual_ranks = torch.distributed.get_process_group_ranks(pg_collection.expt_dp_ag)
        assert actual_ranks == expected_ranks

        # Exercise a live collective on expt_dp_ag to verify membership end-to-end.
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        rank = torch.distributed.get_rank()
        local_val = torch.tensor([rank], dtype=torch.int64, device=device)
        gathered = torch.empty(len(expected_ranks), dtype=torch.int64, device=device)
        torch.distributed.all_gather_into_tensor(
            gathered, local_val, group=pg_collection.expt_dp_ag
        )
        assert gathered.cpu().tolist() == expected_ranks
    finally:
        ps.destroy_model_parallel()
