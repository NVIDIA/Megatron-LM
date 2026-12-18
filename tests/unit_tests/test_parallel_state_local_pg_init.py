# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Rank-local process-group membership, fallback and scaling checks."""

import os
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
import torch.distributed as dist

from megatron.core import parallel_state as ps
from megatron.core._local_pg_sync import can_use_local_sync
from megatron.core.hyper_comm_grid import HyperCommGrid
from megatron.core.utils import is_torch_min_version
from tests.unit_tests.test_utilities import Utils


def _ranks(group):
    """Read ordered membership, including hierarchy levels and dynamic CP maps."""
    if group is None:
        return None
    if isinstance(group, dict):
        return {key: _ranks(value) for key, value in group.items()}
    if isinstance(group, list):
        return [_ranks(value) for value in group]
    return dist.get_process_group_ranks(group)


def _snapshot(config, local):
    """Exercise the groups before teardown, including a cross-stage rendezvous."""
    ps.destroy_model_parallel()
    try:
        groups = ps.initialize_model_parallel(**config, use_local_synchronization=local)
        snapshot = _ranks(vars(groups))
        assert ps.is_rank_in_embedding_group() == (groups.embd is not None)
        assert ps.is_rank_in_position_embedding_group() == (groups.pos_embd is not None)
        if groups.dp is not None:
            if config.get("create_separate_param_all_gather_groups"):
                assert snapshot["dp_cp_ag"] == snapshot["intra_dp_cp"]
                if config.get("expert_model_parallel_size", 1) > 1:
                    assert snapshot["expt_dp_ag"] == snapshot["intra_expt_dp"]
            for size, ranks in snapshot["dynamic_cp"].items():
                assert len(ranks) == size
                assert _ranks(ps.get_dynamic_data_context_parallel_groups(group_size=size)) == ranks
                assert len(snapshot["dynamic_tp_cp"][size]) == size * len(snapshot["tp"])
            value = torch.tensor(dist.get_rank(), device="cuda")
            dist.all_reduce(value, group=groups.tp_ep_pp)
            assert value.item() == sum(snapshot["tp_ep_pp"])
        else:
            assert dist.get_rank() < config["rank_offset"]
        return snapshot
    finally:
        ps.destroy_model_parallel()


@pytest.mark.parametrize(
    "config",
    [
        pytest.param(
            dict(tensor_model_parallel_size=2, pipeline_model_parallel_size=4),
            id="asymmetric-embeddings",
        ),
        pytest.param(
            dict(
                tensor_model_parallel_size=2,
                pipeline_model_parallel_size=2,
                expert_model_parallel_size=2,
                virtual_pipeline_model_parallel_size=2,
            ),
            id="virtual-pipeline",
        ),
        pytest.param(
            dict(
                context_parallel_size=4,
                hierarchical_context_parallel_sizes=[2, 2],
                expert_model_parallel_size=2,
                num_distributed_optimizer_instances=2,
                create_separate_param_all_gather_groups=True,
            ),
            id="hierarchical",
        ),
        pytest.param(
            dict(
                context_parallel_size=2,
                tensor_model_parallel_size=2,
                dynamic_context_parallel=True,
                expert_tensor_parallel_size=1,
                expert_model_parallel_size=2,
            ),
            id="dynamic-tp",
        ),
        pytest.param(
            dict(
                context_parallel_size=2,
                gtp_remat_size=2,
                expert_gtp_remat_size=2,
                gtp_remat_num_sequence_shards=2,
                expert_model_parallel_size=2,
                create_separate_param_all_gather_groups=True,
            ),
            id="shared-gtp-sequence",
        ),
        pytest.param(
            dict(
                tensor_model_parallel_size=2,
                context_parallel_size=2,
                gtp_remat_size=2,
                gtp_remat_num_sequence_shards=2,
                dynamic_context_parallel=True,
            ),
            id="dynamic-shared-sequence",
        ),
        pytest.param(
            dict(
                pipeline_model_parallel_size=2,
                context_parallel_size=2,
                expert_model_parallel_size=2,
                order="tp-cp-ep-pp-dp",
                create_separate_param_all_gather_groups=True,
            ),
            id="pipeline-before-dp",
        ),
        pytest.param(
            dict(
                local_world_size=4,
                rank_offset=4,
                expert_model_parallel_size=2,
                create_separate_param_all_gather_groups=True,
            ),
            id="offset",
        ),
        pytest.param(
            dict(
                num_distributed_optimizer_instances=4,
                expert_model_parallel_size=2,
                expert_num_distributed_optimizer_instances=2,
                create_separate_param_all_gather_groups=True,
            ),
            id="asymmetric-optimizer",
        ),
    ],
)
def test_local_group_parity(config):
    """Compare the public process-group collection on every rank of a real launch."""
    if not torch.cuda.is_available() or int(os.getenv("WORLD_SIZE", "1")) != 8:
        pytest.skip("requires an eight-GPU torchrun launch")
    Utils.initialize_distributed()
    expected = _snapshot(config, False)
    assert _snapshot(config, True) == expected
    assert not ps.is_rank_in_embedding_group()


def test_offset_grid_followed_by_full_grid():
    """Non-members must stay in sync for the next group across the grid boundary."""
    if not torch.cuda.is_available() or int(os.getenv("WORLD_SIZE", "1")) != 8:
        pytest.skip("requires an eight-GPU torchrun launch")
    Utils.initialize_distributed()
    sub = HyperCommGrid([2, 2], ["tp", "dp"], rank_offset=4, use_local_synchronization=True)
    full = HyperCommGrid([4, 2], ["tp", "dp"], use_local_synchronization=True)
    try:
        group = sub.create_pg("tp")
        assert (group is None) == (dist.get_rank() < 4)
        assert sub.get_pg("tp") is group
        full.register_view("expert", [2, 2, 2], ["etp", "ep", "dp"], shared_dims=["dp"])
        peers = full.create_pg("dp", view="expert")
        assert full.get_pg("dp") is peers
        value = torch.tensor(dist.get_rank(), device="cuda")
        dist.all_reduce(value, group=peers)
        assert value.item() == 2 * (dist.get_rank() % 4) + 4
    finally:
        full.destroy()
        sub.destroy()


def test_partial_group_helpers():
    """Nonmembers must still agree on the next global group name."""
    if "RANK" not in os.environ or int(os.getenv("WORLD_SIZE", "1")) < 2:
        pytest.skip("requires a multi-rank torchrun launch")
    timeout = timedelta(seconds=10)
    if torch.cuda.is_available():
        Utils.initialize_distributed()
    owns_world = not dist.is_initialized()
    if owns_world:
        dist.init_process_group("gloo", timeout=timeout)
    try:
        rank = dist.get_rank()
        world = dist.get_world_size()
        for local in (False, True):
            groups, mirrors = ps.create_hierarchical_groups(
                rank, [0], [1], create_gloo_process_groups=True, use_local_synchronization=local
            )
            expected = [[0]] if rank == 0 else []
            assert _ranks(groups) == _ranks(mirrors) == expected
            if world > 2:
                dynamic = ps.create_dynamic_dp_cp_groups(
                    rank, [0, 1], None, use_local_synchronization=local
                )
                assert _ranks(dynamic) == ({1: [rank]} if rank < 2 else {})
            group = ps.create_group(list(range(world)), backend="gloo", timeout=timeout)
            value = torch.tensor(rank)
            dist.all_reduce(value, group=group)
            assert value.item() == sum(range(world))
    finally:
        ps.destroy_model_parallel()
        if owns_world:
            dist.destroy_process_group()


@pytest.mark.skipif(
    is_torch_min_version("2.14.0"), reason="Newer PyTorch counts even member-only group creations"
)
def test_explicit_local_group_before_global_group():
    """A member-only call must not consume the next global group name on older PyTorch."""
    if int(os.getenv("WORLD_SIZE", "1")) != 2 or "RANK" not in os.environ:
        pytest.skip("requires a two-rank torchrun launch")
    timeout = timedelta(seconds=10)
    owns_world = not dist.is_initialized()
    if owns_world:
        dist.init_process_group("gloo", timeout=timeout)
    try:
        rank = dist.get_rank()
        if rank == 0:
            ps.create_group([0], backend="gloo", use_local_synchronization=True, timeout=timeout)
        dist.barrier()
        group = ps.create_group([0, 1], backend="gloo", timeout=timeout)
        value = torch.tensor(rank)
        dist.all_reduce(value, group=group)
        assert value.item() == 1
    finally:
        ps.destroy_model_parallel()
        if owns_world:
            dist.destroy_process_group()


def test_numpy_integer_strides(monkeypatch):
    """The pipeline stride of 256 must not wrap to zero in an int8 shape."""
    monkeypatch.setenv("WORLD_SIZE", "512")
    shape = [np.int8(16), np.int8(16), np.int8(2)]
    dims = ["tp", "dp", "pp"]
    grid = HyperCommGrid([256, 2], ["inner", "pp"])
    grid.register_view("split", shape, dims)
    expected = grid.get_rank_enum("pp", view="split")[0]
    assert expected == [0, 256]
    assert grid._gen_local_rank_list_for(shape, dims, ["pp"], 0) == expected
    grid.register_view("shared", shape, dims, shared_dims=["pp"])

    tp, dp, pp = shape
    gen = ps.RankGenerator(tp=tp, ep=1, dp=dp, pp=pp, cp=1, order="tp-dp-pp")
    assert gen.get_local_ranks("pp", 0) == gen.get_ranks("pp")[0] == expected


def test_local_ranks_with_offset():
    """Resolve just the member group, including the two subgrid boundaries."""
    gen = ps.RankGenerator(tp=2, ep=1, dp=4, pp=2, cp=2, order="tp-cp-ep-dp-pp", rank_offset=16)
    for token in ("tp", "cp", "dp", "pp", "dp-cp", "tp-cp", "tp-pp", "tp-dp-cp"):
        for group in gen.get_ranks(token):
            for rank in group:
                assert gen.get_local_ranks(token, rank) == group
        assert gen.get_local_ranks(token, 15) == []
        assert gen.get_local_ranks(token, 48) == []


@pytest.mark.parametrize("condition", ["bound", "barrier", "mpi", "legacy", "partial"])
def test_global_fallback(monkeypatch, condition):
    """Unsupported worlds must select global enumeration before filtering ranks."""
    monkeypatch.setenv("WORLD_SIZE", "8")
    if condition == "barrier":
        monkeypatch.setenv("TORCH_DIST_INIT_BARRIER", "1")
    if condition == "legacy":
        monkeypatch.setattr("megatron.core.utils.is_torch_min_version", lambda version: False)
    device = torch.device("cuda:0") if condition == "bound" else None
    backend = "mpi" if condition == "mpi" else "nccl"
    with (
        patch.multiple(
            dist,
            is_initialized=lambda: True,
            get_rank=lambda: 1,
            get_world_size=lambda: 8,
            get_backend=lambda: backend,
            group=SimpleNamespace(WORLD=SimpleNamespace(bound_device_id=device)),
        ),
        patch.object(dist, "new_subgroups_by_enumeration", return_value=(None, [])) as create,
    ):
        offset = 4 if condition == "partial" else 0
        grid = HyperCommGrid(
            [2, (8 - offset) // 2], ["tp", "dp"], rank_offset=offset, use_local_synchronization=True
        )
        grid.create_pg("tp")
        assert create.call_args.args[0] == [[i, i + 1] for i in range(offset, 8, 2)]


@pytest.fixture
def local_calls(monkeypatch):
    """Record member calls at scale without allocating communicators."""
    if not can_use_local_sync(True):
        pytest.skip("requires PyTorch 2.14+ with an unbound default group")
    rank = 1234
    calls = []
    global_calls = []

    class RecordedGroup(tuple):
        """Expose membership and the group size used by dynamic CP."""

        def size(self):
            """Return the number of ranks in the recorded group."""
            return len(self)

    def record(ranks, use_local_synchronization=False, **kwargs):
        if not use_local_synchronization:
            global_calls.append(kwargs["group_desc"])
            if rank not in ranks:
                return dist.GroupMember.NON_GROUP_MEMBER
            return RecordedGroup(ranks)
        assert rank in ranks
        calls.append(ranks)
        return RecordedGroup(ranks)

    monkeypatch.setenv("WORLD_SIZE", "32768")
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda: 32768)
    monkeypatch.setattr(dist, "get_rank", lambda: rank)
    monkeypatch.setattr(dist, "get_backend", lambda: "nccl")
    monkeypatch.setattr(dist, "new_group", record)
    monkeypatch.setattr(dist, "barrier", lambda **kwargs: None)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    try:
        yield calls, global_calls
    finally:
        ps.destroy_model_parallel()


@pytest.mark.parametrize(
    "config,limit",
    [
        (
            dict(
                context_parallel_size=8,
                expert_model_parallel_size=8,
                num_distributed_optimizer_instances=128,
            ),
            30,
        ),
        (
            dict(
                tensor_model_parallel_size=8,
                pipeline_model_parallel_size=4,
                context_parallel_size=4,
                expert_model_parallel_size=8,
                dynamic_context_parallel=True,
            ),
            45,
        ),
        (
            dict(
                tensor_model_parallel_size=4,
                pipeline_model_parallel_size=4,
                context_parallel_size=2,
                expert_model_parallel_size=4,
                gtp_remat_size=2,
                expert_gtp_remat_size=2,
                gtp_remat_num_sequence_shards=2,
            ),
            30,
        ),
    ],
)
def test_large_scale_local_groups(local_calls, config, limit):
    """Only asymmetric pipeline lanes may require globally ordered calls."""
    calls, global_calls = local_calls
    groups = ps.initialize_model_parallel(**config, use_local_synchronization=True)
    assert 0 < len(calls) <= limit
    pipeline_size = config.get("pipeline_model_parallel_size", 1)
    lanes = 32768 // pipeline_size if pipeline_size > 1 else 0
    assert (
        global_calls
        == ["PIPELINE_MODEL_PARALLEL_GROUP", "EMBEDDING_GROUP", "POSITION_EMBEDDING_GROUP"] * lanes
    )
    calls.clear()
    global_calls.clear()
    dense, expert = ps.create_all_gather_groups(for_expert_parallelism=True)
    assert len(calls) == 2 and not global_calls
    assert dense == groups.intra_dp_cp
    assert expert == groups.intra_expt_dp


def test_large_scale_local_views(local_calls):
    """Shared-axis validation and private groups must not build a world rank tensor."""
    shape = [1, 8, 32, 128]
    grid = HyperCommGrid(shape, ["tp", "cp", "dp_shard", "dp_rep"], use_local_synchronization=True)
    with patch("numpy.arange", side_effect=AssertionError("global rank tensor")):
        grid.register_view(
            "expert", shape, ["etp", "ep", "edp_shard", "dp_rep"], shared_dims=["dp_rep"]
        )
        for dim in ("tp", "cp", "dp_shard", "dp_rep", ["cp", "dp_shard"]):
            grid.create_pg(dim)
        for dim in ("etp", "ep", "edp_shard"):
            grid.create_pg(dim, view="expert")
    calls, global_calls = local_calls
    assert len(calls) == 8 and not global_calls
    assert grid.get_pg("dp_rep", view="expert") is grid.get_pg("dp_rep")
