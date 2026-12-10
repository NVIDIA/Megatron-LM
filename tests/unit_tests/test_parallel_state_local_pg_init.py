# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""CPU-only unit tests for O(1) rank-local process group initialization."""

from __future__ import annotations

import time
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch.distributed as dist

from megatron.core import parallel_state as ps
from megatron.core.hyper_comm_grid import HyperCommGrid

NON_MEMBER = dist.GroupMember.NON_GROUP_MEMBER


@pytest.fixture(autouse=True)
def _clear_init_barrier(monkeypatch):
    monkeypatch.delenv("TORCH_DIST_INIT_BARRIER", raising=False)


class _FakePG:
    def __init__(self, ranks):
        self.ranks = tuple(ranks)

    def size(self) -> int:
        return len(self.ranks)


@contextmanager
def _mock_dist(world_size: int, rank: int):
    calls, created, destroyed = [], [], []
    world_pg = _FakePG(range(world_size))
    pg_map: dict = {world_pg: ("nccl", None)}

    def _new_group(ranks=None, use_local_synchronization=False, backend=None, **_kw):
        rlist = list(range(world_size)) if ranks is None else list(ranks)
        calls.append({"ranks": tuple(rlist), "local": use_local_synchronization})
        if rank not in rlist:
            return NON_MEMBER
        pg = _FakePG(rlist)
        created.append(pg)
        pg_map[pg] = (backend or "nccl", None)
        return pg

    with (
        patch.multiple(
            dist,
            is_initialized=lambda: True,
            get_world_size=lambda g=None: world_size if g in (None, world_pg) else len(g.ranks),
            get_rank=lambda g=None: rank if g in (None, world_pg) else g.ranks.index(rank),
            get_backend=lambda *_a, **_k: "nccl",
            new_group=_new_group,
            destroy_process_group=lambda pg=None: (destroyed.append(pg), pg_map.pop(pg, None)),
            get_process_group_ranks=lambda pg: list(pg.ranks),
            group=SimpleNamespace(WORLD=world_pg),
        ),
        patch.object(dist.distributed_c10d, "_world", SimpleNamespace(pg_map=pg_map)),
    ):
        ps.destroy_model_parallel()
        try:
            yield SimpleNamespace(calls=calls, created=created, destroyed=destroyed, world=world_pg)
        finally:
            ps.destroy_model_parallel()


def test_32768_rank_local_sync_o1_call_count_and_latency():
    rank = 12345
    with _mock_dist(32768, rank) as ctx:
        t0 = time.monotonic()
        pg_col = ps.initialize_model_parallel(
            context_parallel_size=8,
            expert_model_parallel_size=8,
            num_distributed_optimizer_instances=128,
            create_gloo_process_groups=True,
            use_local_synchronization=True,
        )
        assert len(ctx.calls) <= 30 and time.monotonic() - t0 < 1.0
        assert all(c["local"] and rank in c["ranks"] for c in ctx.calls)
        assert rank in ps.get_data_parallel_group(with_context_parallel=True).ranks
        assert len(ps.get_context_parallel_global_ranks()) == 8
        assert len(ps.get_expert_model_parallel_group().ranks) == 8
        intra = ps.get_data_parallel_group(with_context_parallel=True, partial_data_parallel=True)
        assert len(intra.ranks) == 256 and pg_col.dp is not None
        before = len(ctx.calls)
        dp_ag, ex_ag = ps.create_all_gather_groups(for_expert_parallelism=True)
        assert len(ctx.calls) - before == 2 and rank in dp_ag.ranks and rank in ex_ag.ranks


def test_non_member_short_circuit_and_init_barrier_fallback(monkeypatch):
    with _mock_dist(8, 5) as ctx:
        assert ps.create_group([0, 1, 2, 3], use_local_synchronization=True) == NON_MEMBER
        assert len(ctx.calls) == 0
        assert isinstance(ps.create_group([4, 5, 6, 7], use_local_synchronization=True), _FakePG)
        assert len(ctx.calls) == 1 and ctx.calls[0]["local"] is True
        monkeypatch.setenv("TORCH_DIST_INIT_BARRIER", "1")
        ctx.calls.clear()
        assert ps.create_group([0, 1, 2, 3], use_local_synchronization=True) == NON_MEMBER
        assert len(ctx.calls) == 1 and ctx.calls[0]["local"] is False
        ps.destroy_model_parallel()
        ctx.calls.clear()
        ps.initialize_model_parallel(2, 1, context_parallel_size=2, use_local_synchronization=True)
        assert any(5 not in c["ranks"] for c in ctx.calls) and all(
            not c["local"] for c in ctx.calls
        )


@pytest.mark.parametrize("order", ["tp-cp-ep-dp-pp", "tp-cp-pp-ep-dp"])
@pytest.mark.parametrize("sampled_rank", [0, 17, 37, 63])
def test_w64_membership_parity_between_local_sync_and_baseline(order, sampled_rank):
    cp = ep = 2 if order == "tp-cp-ep-dp-pp" else 1

    def _snap(use_local: bool):
        with _mock_dist(64, sampled_rank) as ctx:
            pg_col = ps.initialize_model_parallel(
                2,
                2,
                context_parallel_size=cp,
                expert_model_parallel_size=ep,
                num_distributed_optimizer_instances=2,
                order=order,
                create_gloo_process_groups=True,
                create_separate_param_all_gather_groups=True,
                use_local_synchronization=use_local,
            )
            snap = {
                k: None if v is None else v.ranks
                for k, v in vars(pg_col).items()
                if v is None or isinstance(v, _FakePG)
            }
            snap["dp_gloo"] = ps.get_data_parallel_group_gloo().ranks
            snap["dp_cp_gloo"] = ps.get_data_parallel_group_gloo(with_context_parallel=True).ranks
            snap["intra_opt"] = ps.get_intra_distributed_optimizer_instance_group().ranks
            snap["cp_ranks"] = tuple(ps.get_context_parallel_global_ranks())
            return snap, len(ctx.calls)

    (base_snap, base_calls), (local_snap, local_calls) = _snap(False), _snap(True)
    assert local_snap == base_snap and local_calls < base_calls


def test_rank_generator_get_local_ranks_parity_and_rank_offset():
    gen = ps.RankGenerator(tp=2, ep=1, dp=4, pp=2, cp=2, order="tp-cp-ep-dp-pp", rank_offset=16)
    for tok in ("tp", "cp", "dp", "pp", "dp-cp", "tp-cp", "tp-pp", "tp-dp-cp"):
        groups = gen.get_ranks(tok)
        for r in range(16, 48):
            assert gen.get_local_ranks(tok, r) == next(g for g in groups if r in g)
        assert gen.get_local_ranks(tok, 0) == [] and gen.get_local_ranks(tok, 48) == []


def test_hyper_comm_grid_32k_o1_create_pg_and_parity(monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "96")
    sm = HyperCommGrid([2, 2, 4, 4], ["tp", "cp", "dp_shard", "dp_rep"], rank_offset=16)
    for dims in (["tp"], ["cp"], ["dp_shard"], ["dp_rep"], ["cp", "dp_shard"], ["tp", "dp_rep"]):
        ordered, _ = sm._order_dims_for(sm.dim_names, dims)
        full = sm._gen_rank_enum_for(sm.shape, sm.dim_names, ordered)
        for r in (16, 17, 35, 79):
            got = sm._gen_local_rank_list_for(sm.shape, sm.dim_names, ordered, r)
            assert got == next(g for g in full if r in g)
        assert sm._gen_local_rank_list_for(sm.shape, sm.dim_names, ordered, 5) == []

    monkeypatch.setenv("WORLD_SIZE", "32768")
    rank = 21005
    b_dims, e_dims = ["tp", "cp", "dp_shard", "dp_rep"], ["etp", "ep", "edp_shard", "dp_rep"]
    with _mock_dist(32768, rank) as ctx:
        t0 = time.monotonic()
        grid = HyperCommGrid([1, 8, 32, 128], b_dims, use_local_synchronization=True)
        grid.register_view("expert", [1, 8, 32, 128], e_dims, shared_dims=["dp_rep"])
        pgs = [
            grid.create_pg(d)
            for d in (["tp"], ["cp"], ["dp_shard"], ["dp_rep"], ["cp", "dp_shard"])
        ]
        pgs += [grid.create_pg([d], view="expert") for d in ("etp", "ep", "edp_shard")]
        assert len(ctx.calls) == 8 and time.monotonic() - t0 < 0.5
        assert all(isinstance(p, _FakePG) and rank in p.ranks for p in pgs) and all(
            c["local"] for c in ctx.calls
        )
        assert grid.get_pg(["dp_rep"], view="expert") is grid.get_pg(["dp_rep"])
        ctx.calls.clear()
        sub = HyperCommGrid([2, 4], ["tp", "dp"], rank_offset=0, use_local_synchronization=True)
        assert sub.create_pg(["tp"]) == NON_MEMBER and len(ctx.calls) == 0
        grid.destroy()
        assert ctx.world not in ctx.destroyed and NON_MEMBER not in ctx.destroyed


def test_destroy_and_all_gather_global_fallback(monkeypatch):
    kw = {"context_parallel_size": 2, "expert_model_parallel_size": 2}
    with _mock_dist(16, 3) as ctx:
        ps.initialize_model_parallel(2, 1, **kw, use_local_synchronization=True)
        ps._global_process_group_list.extend([ctx.world, NON_MEMBER, ctx.created[0]])
        ps.destroy_model_parallel()
        assert ctx.world not in ctx.destroyed and NON_MEMBER not in ctx.destroyed
        assert len(ctx.destroyed) == len({id(p) for p in ctx.destroyed}) == len(ctx.created)
        assert ps._USE_LOCAL_SYNCHRONIZATION is False and ps._WEIGHT_REPLICA_RANK_SPEC is None

    def _ag(r: int, explicit_false: bool):
        with _mock_dist(16, r) as ctx:
            ps.initialize_model_parallel(
                2, 1, **kw, num_distributed_optimizer_instances=2, use_local_synchronization=True
            )
            assert len(ps._WEIGHT_REPLICA_RANK_SETS) == 1
            ctx.calls.clear()
            if explicit_false:
                dp_ag, ex_ag = ps.create_all_gather_groups(True, use_local_synchronization=False)
            else:
                monkeypatch.setenv("TORCH_DIST_INIT_BARRIER", "1")
                dp_ag, ex_ag = ps.create_all_gather_groups(True)
                monkeypatch.delenv("TORCH_DIST_INIT_BARRIER", raising=False)
            assert dp_ag and ex_ag and all(not c["local"] for c in ctx.calls)
            return [c["ranks"] for c in ctx.calls], dp_ag.ranks

    for explicit_false in (True, False):
        (c0, ag0), (c1, ag1) = _ag(0, explicit_false), _ag(1, explicit_false)
        assert c0 == c1 and len(c0) > 2 and 0 in ag0 and 1 not in ag0 and 1 in ag1 and 0 not in ag1
