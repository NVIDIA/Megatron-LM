# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Parametrized unit tests for O(1) rank-local process group initialization.

To cover a new parallelism mode or interaction, append a ``pytest.param`` entry to
``PARITY_CASES`` (CPU mocked worlds), ``PARITY_CASES_8_GPU`` (real 8-GPU NCCL/Gloo),
or ``LARGE_SCALE_CASES`` (large-world O(1) call-count scaling).
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist

from megatron.core import _local_pg_sync as local_sync_mod
from megatron.core import parallel_state as ps
from megatron.core.hyper_comm_grid import HyperCommGrid
from tests.unit_tests.test_utilities import Utils

NON_MEMBER = dist.GroupMember.NON_GROUP_MEMBER

# ---------------------------------------------------------------------------
# Extend these case tables whenever a new parallelism dimension is added.
# ---------------------------------------------------------------------------

# (world_size, sampled_ranks, init_kwargs, check_all_ranks_alignment)
PARITY_CASES = [
    pytest.param(
        64,
        (0, 17, 37, 63),
        dict(
            tensor_model_parallel_size=2,
            pipeline_model_parallel_size=2,
            context_parallel_size=2,
            expert_model_parallel_size=2,
            num_distributed_optimizer_instances=2,
            order="tp-cp-ep-dp-pp",
            create_gloo_process_groups=True,
            create_separate_param_all_gather_groups=True,
        ),
        False,
        id="dp_cp_ep_partial_dp_default_order",
    ),
    pytest.param(
        64,
        (0, 17, 37, 63),
        dict(
            tensor_model_parallel_size=2,
            pipeline_model_parallel_size=2,
            num_distributed_optimizer_instances=2,
            order="tp-cp-pp-ep-dp",
            create_gloo_process_groups=True,
            create_separate_param_all_gather_groups=True,
        ),
        False,
        id="dp_partial_dp_pp_middle_order",
    ),
    pytest.param(
        64,
        (0, 29, 63),
        dict(
            tensor_model_parallel_size=2,
            pipeline_model_parallel_size=2,
            context_parallel_size=2,
            expert_model_parallel_size=4,
            expert_tensor_parallel_size=2,
            num_distributed_optimizer_instances=2,
            hierarchical_context_parallel_sizes=[2],
            create_gloo_process_groups=True,
        ),
        False,
        id="intra_inter_dp_expert_dense_hierarchical_cp",
    ),
    pytest.param(
        64,
        (0, 43, 63),
        dict(
            tensor_model_parallel_size=2,
            pipeline_model_parallel_size=2,
            context_parallel_size=4,
            expert_model_parallel_size=2,
            gtp_remat_size=2,
            expert_gtp_remat_size=2,
            dynamic_context_parallel=True,
            create_gloo_process_groups=True,
        ),
        False,
        id="gtp_and_dynamic_cp",
    ),
    pytest.param(
        12,
        tuple(range(12)),
        dict(
            tensor_model_parallel_size=2,
            pipeline_model_parallel_size=3,
            create_gloo_process_groups=True,
            create_separate_param_all_gather_groups=True,
        ),
        True,
        id="asymmetric_pipeline_embedding_groups",
    ),
    pytest.param(
        8,
        tuple(range(8)),
        dict(
            tensor_model_parallel_size=2,
            pipeline_model_parallel_size=2,
            virtual_pipeline_model_parallel_size=2,
            expert_model_parallel_size=2,
            create_gloo_process_groups=True,
            create_separate_param_all_gather_groups=True,
        ),
        True,
        id="virtual_pipeline_and_expert_groups",
    ),
]

# Real 8-GPU parity recipes (append any 8-rank combination of parallelisms here).
PARITY_CASES_8_GPU = [
    pytest.param(
        dict(
            tensor_model_parallel_size=2,
            pipeline_model_parallel_size=1,
            context_parallel_size=2,
            expert_model_parallel_size=2,
            create_gloo_process_groups=True,
            create_separate_param_all_gather_groups=True,
        ),
        id="tp_cp_ep",
    ),
    pytest.param(
        dict(
            tensor_model_parallel_size=2,
            pipeline_model_parallel_size=2,
            context_parallel_size=2,
            create_gloo_process_groups=True,
        ),
        id="pipeline_and_context_parallel",
    ),
    pytest.param(
        dict(
            tensor_model_parallel_size=2,
            pipeline_model_parallel_size=2,
            virtual_pipeline_model_parallel_size=2,
            expert_model_parallel_size=2,
            create_gloo_process_groups=True,
        ),
        id="virtual_pipeline_and_expert_parallel",
    ),
    pytest.param(
        dict(
            tensor_model_parallel_size=2,
            pipeline_model_parallel_size=4,
            create_gloo_process_groups=True,
        ),
        id="deep_pipeline_asymmetric_embeddings",
    ),
    pytest.param(
        dict(
            tensor_model_parallel_size=1,
            pipeline_model_parallel_size=1,
            context_parallel_size=2,
            expert_model_parallel_size=2,
            num_distributed_optimizer_instances=2,
            create_gloo_process_groups=True,
            create_separate_param_all_gather_groups=True,
        ),
        id="intra_inter_dp_with_cp_and_ep",
    ),
    pytest.param(
        dict(
            tensor_model_parallel_size=1,
            pipeline_model_parallel_size=1,
            context_parallel_size=2,
            gtp_remat_size=2,
            dynamic_context_parallel=True,
            create_gloo_process_groups=True,
        ),
        id="gtp_and_dynamic_cp",
    ),
]

# (kind, world_size, rank, config, max_calls)
LARGE_SCALE_CASES = [
    pytest.param(
        "parallel_state",
        32768,
        12345,
        dict(
            context_parallel_size=8,
            expert_model_parallel_size=8,
            num_distributed_optimizer_instances=128,
            create_gloo_process_groups=True,
        ),
        30,
        id="parallel_state_cp_ep_dist_opt",
    ),
    pytest.param(
        "parallel_state",
        32768,
        21005,
        dict(
            tensor_model_parallel_size=8,
            pipeline_model_parallel_size=8,
            context_parallel_size=4,
            expert_model_parallel_size=8,
            num_distributed_optimizer_instances=16,
            create_gloo_process_groups=True,
        ),
        30,
        id="parallel_state_full_five_dim",
    ),
    pytest.param(
        "hyper_comm_grid",
        32768,
        21005,
        dict(
            base_shape=[1, 8, 32, 128],
            base_dims=["tp", "cp", "dp_shard", "dp_rep"],
            expert_dims=["etp", "ep", "edp_shard", "dp_rep"],
        ),
        8,
        id="hyper_comm_grid_base_and_expert_views",
    ),
]


@pytest.fixture(autouse=True)
def _clear_init_barrier(monkeypatch):
    monkeypatch.delenv("TORCH_DIST_INIT_BARRIER", raising=False)


class _FakePG:
    def __init__(self, ranks):
        self.ranks = tuple(ranks)

    def size(self) -> int:
        return len(self.ranks)


def _pg_ranks(val):
    """Recursively convert ProcessGroup objects into sorted rank lists via c10d."""
    if val is None or val == NON_MEMBER:
        return None
    if isinstance(val, (dist.ProcessGroup, _FakePG)):
        return dist.get_process_group_ranks(val)
    if isinstance(val, list):
        return [_pg_ranks(g) for g in val]
    if isinstance(val, dict):
        return {k: _pg_ranks(v) for k, v in sorted(val.items())}
    return None


def _snapshot_all_groups(pg_collection) -> dict:
    """Snapshot dist.get_process_group_ranks for every initialized group and collection field."""
    snap = {
        name: _pg_ranks(val)
        for name, val in vars(ps).items()
        if name.isupper() and "_GROUP" in name
    }
    for name, val in vars(pg_collection).items():
        if val is None or isinstance(val, (dist.ProcessGroup, _FakePG, list)):
            snap[f"collection.{name}"] = _pg_ranks(val)
    return snap


@contextmanager
def _mock_dist(world_size: int, rank: int):
    calls, created, destroyed = [], [], []
    world_pg = _FakePG(range(world_size))
    pg_map: dict = {world_pg: ("nccl", None)}
    world_state = SimpleNamespace(pg_map=pg_map, group_count=1, default_pg=world_pg)

    def _new_group(ranks=None, use_local_synchronization=False, backend=None, **_kw):
        rlist = list(range(world_size)) if ranks is None else list(ranks)
        if use_local_synchronization and rank not in rlist:
            calls.append({"ranks": tuple(rlist), "local": True, "group_name": None})
            return NON_MEMBER
        gc = world_state.group_count
        gname = (
            f"{'_'.join(map(str, sorted(rlist)))}_{gc}" if use_local_synchronization else str(gc)
        )
        world_state.group_count += 1
        calls.append(
            {
                "ranks": tuple(rlist),
                "local": use_local_synchronization,
                "group_count": gc,
                "group_name": gname,
                "desc": _kw.get("group_desc"),
            }
        )
        if rank not in rlist:
            return NON_MEMBER
        pg = _FakePG(rlist)
        created.append(pg)
        pg_map[pg] = (backend or "nccl", None)
        return pg

    def _new_subgroups_by_enumeration(ranks_per_subgroup_list, backend=None, **kw):
        pgs = [_new_group(ranks=rlist, backend=backend, **kw) for rlist in ranks_per_subgroup_list]
        member = next((p for p in pgs if p != NON_MEMBER), NON_MEMBER)
        return member, pgs

    with (
        patch.multiple(
            dist,
            is_initialized=lambda: True,
            get_world_size=lambda g=None: world_size if g in (None, world_pg) else len(g.ranks),
            get_rank=lambda g=None: rank if g in (None, world_pg) else g.ranks.index(rank),
            get_backend=lambda *_a, **_k: "nccl",
            new_group=_new_group,
            new_subgroups_by_enumeration=_new_subgroups_by_enumeration,
            destroy_process_group=lambda pg=None: (destroyed.append(pg), pg_map.pop(pg, None)),
            get_process_group_ranks=lambda pg: list(pg.ranks),
            group=SimpleNamespace(WORLD=world_pg),
        ),
        patch.object(dist.distributed_c10d, "_world", world_state),
        patch.object(
            dist.distributed_c10d,
            "_hash_ranks_to_str",
            lambda ranks: f"{ranks}_{dist.distributed_c10d._world.group_count}",
            create=True,
        ),
    ):
        ps.destroy_model_parallel()
        try:
            yield SimpleNamespace(
                calls=calls,
                created=created,
                destroyed=destroyed,
                world=world_pg,
                world_state=world_state,
            )
        finally:
            ps.destroy_model_parallel()


@pytest.mark.parametrize("world_size,sampled_ranks,init_kwargs,check_all_ranks", PARITY_CASES)
def test_barrier_versus_local_pg_rank_parity(
    monkeypatch, world_size, sampled_ranks, init_kwargs, check_all_ranks
):
    """Verify barrier vs local-sync init produces identical ``dist.get_process_group_ranks``.

    Compares every process group created by ``initialize_model_parallel`` (including Gloo,
    partial-DP, expert/dense, GTP, hierarchical/dynamic CP, asymmetric pipeline embedding
    groups, and separate AG groups) as well as ``HyperCommGrid`` and ``RankGenerator``
    with ``rank_offset``. When ``check_all_ranks`` is True, also confirms ``_world.group_count``
    and hashed group names stay aligned across every rank in the world.
    """
    monkeypatch.setenv("WORLD_SIZE", str(world_size))
    final_counts, seen_names = [], {}

    for rank in sampled_ranks:
        snaps, call_counts = {}, {}
        for local_sync in (False, True):
            with (
                _mock_dist(world_size, rank) as ctx,
                patch("torch.cuda.current_device", return_value=0),
                patch("torch.distributed.barrier"),
                patch("torch.cuda.synchronize"),
            ):
                pg_col = ps.initialize_model_parallel(
                    **init_kwargs, use_local_synchronization=local_sync
                )
                snap = _snapshot_all_groups(pg_col)
                if init_kwargs.get("context_parallel_size", 1) > 1:
                    dp_cp = ps.get_data_parallel_group(with_context_parallel=True)
                    dyn = ps.create_dynamic_dp_cp_groups(
                        rank,
                        dist.get_process_group_ranks(dp_cp),
                        pg_options=None,
                        min_cp_size=1,
                        use_local_synchronization=local_sync,
                    )
                    snap["dynamic_dp_cp_helper"] = _pg_ranks(dyn)
                # Partial-world HyperCommGrid with non-zero offset plus full grid parity.
                half = world_size // 2
                sub = HyperCommGrid(
                    [2, half // 2],
                    ["tp", "dp"],
                    rank_offset=half,
                    use_local_synchronization=local_sync,
                )
                full = HyperCommGrid(
                    [2, world_size // 2], ["tp", "dp"], use_local_synchronization=local_sync
                )
                snap["grid.sub.tp"] = _pg_ranks(sub.create_pg(["tp"]))
                snap["grid.full.dp"] = _pg_ranks(full.create_pg(["dp"]))
                snaps[local_sync] = snap
                call_counts[local_sync] = len(ctx.calls)
                if local_sync and check_all_ranks:
                    final_counts.append(ctx.world_state.group_count)
                    for c in ctx.calls:
                        if c["group_name"] is not None:
                            key = (c["desc"], tuple(sorted(c["ranks"])))
                            seen_names.setdefault(key, set()).add(c["group_name"])
                sub.destroy()
                full.destroy()

        assert snaps[True] == snaps[False], f"Rank {rank} group parity mismatch"
        assert call_counts[True] <= call_counts[False]

    if check_all_ranks:
        assert len(set(final_counts)) == 1, f"group_count diverged: {final_counts}"
        mismatched = {k: v for k, v in seen_names.items() if len(v) > 1}
        assert not mismatched, f"mismatched local-sync group names: {mismatched}"

    # Verify RankGenerator.get_local_ranks matches full get_ranks with a non-zero rank_offset.
    gen = ps.RankGenerator(tp=2, ep=1, dp=4, pp=2, cp=2, order="tp-cp-ep-dp-pp", rank_offset=16)
    for token in ("tp", "cp", "dp", "pp", "dp-cp", "tp-cp", "tp-pp", "tp-dp-cp"):
        groups = gen.get_ranks(token)
        for r in (16, 21, 35, 47):
            assert gen.get_local_ranks(token, r) == next(g for g in groups if r in g)
        assert gen.get_local_ranks(token, 0) == [] and gen.get_local_ranks(token, 48) == []


@pytest.mark.parametrize("init_kwargs", PARITY_CASES_8_GPU)
def test_barrier_versus_local_pg_rank_parity_8_gpu(init_kwargs):
    """Verify barrier vs local-sync rank parity and zero hangs on a real 8-GPU launch.

    Initializes ``parallel_state`` and ``HyperCommGrid`` twice per case—once with
    ``use_local_synchronization=False`` and once with ``True``—and asserts that every
    created process group reports identical ``dist.get_process_group_ranks`` on all 8 ranks.
    """
    if not torch.cuda.is_available() or int(os.environ.get("WORLD_SIZE", "1")) != 8:
        pytest.skip("requires an 8-GPU torch.distributed launch")
    Utils.initialize_distributed()
    snaps = {}
    try:
        for local_sync in (False, True):
            ps.destroy_model_parallel()
            dist.barrier()
            pg_col = ps.initialize_model_parallel(
                **init_kwargs, use_local_synchronization=local_sync
            )
            snap = _snapshot_all_groups(pg_col)
            sub = HyperCommGrid(
                [2, 2], ["tp", "dp"], rank_offset=4, use_local_synchronization=local_sync
            )
            full = HyperCommGrid([2, 4], ["tp", "dp"], use_local_synchronization=local_sync)
            snap["grid.sub.tp"] = _pg_ranks(sub.create_pg(["tp"]))
            snap["grid.full.dp"] = _pg_ranks(full.create_pg(["dp"]))
            snaps[local_sync] = snap
            sub.destroy()
            full.destroy()
            dist.barrier()
    finally:
        ps.destroy_model_parallel()
        dist.barrier()
    assert snaps[True] == snaps[False]


@pytest.mark.parametrize("case_kind,world_size,rank,cfg,max_calls", LARGE_SCALE_CASES)
def test_large_scale_local_pg_init_call_count(
    monkeypatch, case_kind, world_size, rank, cfg, max_calls
):
    """Verify O(1) ``new_group`` call count at large scale plus barrier/AG fallbacks and teardown.

    Confirms large-world initialization stays O(1) in ``dist.new_group`` calls and sub-second on
    CPU, honors ``TORCH_DIST_INIT_BARRIER=1`` and ``create_all_gather_groups`` fallback modes,
    and safely ignores ``WORLD``, ``NON_GROUP_MEMBER``, and duplicate groups on teardown.
    """
    monkeypatch.setenv("WORLD_SIZE", str(world_size))
    with _mock_dist(world_size, rank) as ctx:
        t0 = time.monotonic()
        if case_kind == "parallel_state":
            pg_col = ps.initialize_model_parallel(**cfg, use_local_synchronization=True)
            assert len(ctx.calls) <= max_calls and time.monotonic() - t0 < 1.0
            assert all(c["local"] and rank in c["ranks"] for c in ctx.calls)
            assert pg_col.dp is not None and rank in ps.get_data_parallel_group(True).ranks
            before = len(ctx.calls)
            dp_ag, ex_ag = ps.create_all_gather_groups(for_expert_parallelism=True)
            assert len(ctx.calls) - before == 2 and rank in dp_ag.ranks and rank in ex_ag.ranks
            # Teardown must skip WORLD, NON_GROUP_MEMBER, and duplicates.
            ps._global_process_group_list.extend([ctx.world, NON_MEMBER, ctx.created[0]])
            ps.destroy_model_parallel()
            assert ctx.world not in ctx.destroyed and NON_MEMBER not in ctx.destroyed
            assert len(ctx.destroyed) == len({id(p) for p in ctx.destroyed}) == len(ctx.created)
            assert ps._USE_LOCAL_SYNCHRONIZATION is False and ps._WEIGHT_REPLICA_RANK_SPEC is None
        else:
            grid = HyperCommGrid(
                cfg["base_shape"], cfg["base_dims"], use_local_synchronization=True
            )
            grid.register_view(
                "expert", cfg["base_shape"], cfg["expert_dims"], shared_dims=["dp_rep"]
            )
            pgs = [
                grid.create_pg(d)
                for d in (["tp"], ["cp"], ["dp_shard"], ["dp_rep"], ["cp", "dp_shard"])
            ]
            pgs += [grid.create_pg([d], view="expert") for d in ("etp", "ep", "edp_shard")]
            assert len(ctx.calls) == max_calls and time.monotonic() - t0 < 0.5
            assert all(isinstance(p, _FakePG) and rank in p.ranks for p in pgs)
            assert all(c["local"] for c in ctx.calls)
            assert grid.get_pg(["dp_rep"], view="expert") is grid.get_pg(["dp_rep"])
            ctx.calls.clear()
            sub = HyperCommGrid([2, 4], ["tp", "dp"], rank_offset=0, use_local_synchronization=True)
            assert sub.create_pg(["tp"]) == NON_MEMBER and len(ctx.calls) == 0
            grid.destroy()
            assert ctx.world not in ctx.destroyed and NON_MEMBER not in ctx.destroyed

    # Verify TORCH_DIST_INIT_BARRIER=1 guard and create_all_gather_groups barrier fallback.
    if case_kind == "parallel_state":
        monkeypatch.setenv("WORLD_SIZE", "16")
        for explicit_false in (True, False):
            calls_by_rank, ag_by_rank = {}, {}
            for r in (0, 1):
                with _mock_dist(16, r) as ctx:
                    ps.initialize_model_parallel(
                        2,
                        1,
                        context_parallel_size=2,
                        expert_model_parallel_size=2,
                        num_distributed_optimizer_instances=2,
                        use_local_synchronization=True,
                    )
                    ctx.calls.clear()
                    if explicit_false:
                        dp_ag, ex_ag = ps.create_all_gather_groups(
                            True, use_local_synchronization=False
                        )
                    else:
                        monkeypatch.setenv("TORCH_DIST_INIT_BARRIER", "1")
                        dp_ag, ex_ag = ps.create_all_gather_groups(True)
                        monkeypatch.delenv("TORCH_DIST_INIT_BARRIER", raising=False)
                    assert dp_ag and ex_ag and all(not c["local"] for c in ctx.calls)
                    calls_by_rank[r] = [c["ranks"] for c in ctx.calls]
                    ag_by_rank[r] = dp_ag.ranks
            assert calls_by_rank[0] == calls_by_rank[1] and len(calls_by_rank[0]) > 2
            assert 0 in ag_by_rank[0] and 1 not in ag_by_rank[0] and 1 in ag_by_rank[1]


def test_local_sync_skip_with_bound_default_device(monkeypatch):
    """Verify non-member local-sync skips with a device-bound default PG and real c10d.

    Exercises PyTorch's real ``_get_split_source`` on a device-bound Gloo default group so
    1-arg and 2-arg signatures both succeed without ``TypeError``, then checks eager
    ``perform_nocolor_split`` dispatch for both signature arities and pre-2.14 group_count no-op.
    """
    # 1. Real PyTorch _get_split_source against a device-bound 1-rank Gloo default PG.
    if not dist.is_initialized():
        dist.init_process_group(backend="gloo", store=dist.HashStore(), rank=0, world_size=1)
        try:
            dist.distributed_c10d._world.default_pg.bound_device_id = torch.device("cpu:0")
            assert ps.create_group(ranks=[1], use_local_synchronization=True) == NON_MEMBER
        finally:
            dist.destroy_process_group()
    else:
        code = (
            "import torch, torch.distributed as dist; "
            "from megatron.core import parallel_state as ps; "
            "dist.init_process_group('gloo', store=dist.HashStore(), rank=0, world_size=1); "
            "dist.distributed_c10d._world.default_pg.bound_device_id = torch.device('cpu:0'); "
            "assert ps.create_group(ranks=[1], use_local_synchronization=True) == "
            "dist.GroupMember.NON_GROUP_MEMBER; "
            "dist.destroy_process_group()"
        )
        subprocess.run([sys.executable, "-c", code], check=True)

    # 2. Explicit 2-arg and 1-arg _get_split_source eager no-color split dispatch.
    monkeypatch.setenv("WORLD_SIZE", "8")
    for arity in (1, 2):
        nocolor_devices, requested_backends = [], []
        split_src = SimpleNamespace(perform_nocolor_split=lambda dev: nocolor_devices.append(dev))
        if arity == 2:

            def _split_source_fn(_pg, requested_backend):
                requested_backends.append(requested_backend)
                return split_src

        else:

            def _split_source_fn(_pg):
                return split_src

        with (
            _mock_dist(8, 5) as ctx,
            patch.object(dist.distributed_c10d, "_get_split_source", _split_source_fn),
            patch.object(dist.distributed_c10d, "_use_torchcomms_enabled", lambda: False),
        ):
            assert ps.create_group([0, 1, 2, 3], use_local_synchronization=True) == NON_MEMBER
            assert nocolor_devices == []

            ctx.world.bound_device_id = "cuda:5"
            assert ps.create_group([0, 1, 2, 3], use_local_synchronization=True) == NON_MEMBER
            assert (
                ps.create_group([0, 1, 2, 3], backend="gloo", use_local_synchronization=True)
                == NON_MEMBER
            )
            ps.create_hierarchical_groups(
                5,
                [0, 1, 2, 3],
                [2, 2],
                create_gloo_process_groups=True,
                use_local_synchronization=True,
            )
            sub = HyperCommGrid([2, 2], ["tp", "dp"], rank_offset=0, use_local_synchronization=True)
            assert sub.create_pg(["tp"]) == NON_MEMBER
            assert nocolor_devices == ["cuda:5"] * 4
            if arity == 2:
                assert requested_backends == ["nccl"] * 3

    # 3. Pre-2.14 _hash_ranks_to_str without group_count must leave _world.group_count untouched.
    with (
        _mock_dist(8, 5) as ctx,
        patch.object(
            dist.distributed_c10d, "_hash_ranks_to_str", lambda ranks: "_".join(map(str, ranks))
        ),
    ):
        assert local_sync_mod.local_sync_advances_group_count() is False
        assert ps.create_group([0, 1, 2, 3], use_local_synchronization=True) == NON_MEMBER
        assert ctx.world_state.group_count == 1
