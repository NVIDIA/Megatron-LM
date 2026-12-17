# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Parametrized unit tests for O(1) rank-local process group initialization.

To cover a new parallelism mode or interaction, append an entry to ``PARITY_CASES``
(CPU mocked worlds), ``PARITY_CASES_8_GPU`` (real 8-GPU NCCL/Gloo), or
``LARGE_SCALE_CASES`` (large-world O(1) call-count scaling).
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from contextlib import ExitStack, contextmanager, nullcontext
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist

from megatron.core import _local_pg_sync as local_sync_mod
from megatron.core import parallel_state as ps
from megatron.core.hyper_comm_grid import HyperCommGrid
from megatron.core.tensor_parallel.gtp_parallel_layout import GTPParallelLayout, _RankView
from tests.unit_tests.test_utilities import Utils

NON_MEMBER = dist.GroupMember.NON_GROUP_MEMBER
_LOCAL: dict[str, Any] = {"use_local_synchronization": True}
_MP_KEYS = {
    "vpp": "virtual_pipeline_model_parallel_size",
    "etp": "expert_tensor_parallel_size",
    "dist_opt": "num_distributed_optimizer_instances",
    "hcp": "hierarchical_context_parallel_sizes",
    "gtp": "gtp_remat_size",
    "egtp": "expert_gtp_remat_size",
    "seq_shards": "gtp_remat_num_sequence_shards",
    "dyn_cp": "dynamic_context_parallel",
    "sep_ag": "create_separate_param_all_gather_groups",
}


def _mp(tp=1, pp=1, cp=1, ep=1, **kw) -> dict:
    """Build ``initialize_model_parallel`` kwargs with Gloo groups enabled."""
    return {
        "tensor_model_parallel_size": tp,
        "pipeline_model_parallel_size": pp,
        "context_parallel_size": cp,
        "expert_model_parallel_size": ep,
        "create_gloo_process_groups": True,
        **{_MP_KEYS.get(k, k): v for k, v in kw.items()},
    }


def _params(cases: dict[str, tuple]) -> list:
    """Convert ``{case_id: args_tuple}`` mapping into ``pytest.param`` entries."""
    return [pytest.param(*args, id=cid) for cid, args in cases.items()]


# case_id -> (world_size, sampled_ranks_or_None_for_all, init_kwargs)
PARITY_CASES = _params(
    {
        "dp_cp_ep_partial_dp_default_order": (
            64,
            (0, 17, 37, 63),
            _mp(2, 2, 2, 2, dist_opt=2, sep_ag=True, order="tp-cp-ep-dp-pp"),
        ),
        "dp_partial_dp_pp_middle_order": (
            64,
            (0, 17, 37, 63),
            _mp(2, 2, dist_opt=2, sep_ag=True, order="tp-cp-pp-ep-dp"),
        ),
        "intra_inter_dp_expert_dense_hierarchical_cp": (
            64,
            (0, 29, 63),
            _mp(2, 2, 2, 4, dist_opt=2, etp=2, hcp=[2]),
        ),
        "asymmetric_dense_expert_dist_opt": (
            64,
            (0, 29, 63),
            _mp(2, 1, 2, 2, dist_opt=4, expert_num_distributed_optimizer_instances=2, sep_ag=True),
        ),
        "gtp_and_dynamic_cp": (64, (0, 43, 63), _mp(2, 2, 4, 2, gtp=2, egtp=2, dyn_cp=True)),
        "gtp_cp_overlap_pp_ep_sep_ag": (
            64,
            (0, 19, 41, 63),
            _mp(2, 2, 4, 2, gtp=4, seq_shards=2, egtp=2, sep_ag=True),
        ),
        "gtp_cp_overlap_dynamic_cp": (
            32,
            (0, 13, 31),
            _mp(2, 1, 4, 1, gtp=4, seq_shards=2, dyn_cp=True, sep_ag=True),
        ),
        "asymmetric_pipeline_embedding_groups": (12, None, _mp(2, 3, sep_ag=True)),
        "virtual_pipeline_and_expert_groups": (8, None, _mp(2, 2, ep=2, sep_ag=True, vpp=2)),
    }
)

# Real 8-GPU parity recipes (append any 8-rank combination of parallelisms here).
PARITY_CASES_8_GPU = _params(
    {
        "tp_cp_ep": (_mp(2, 1, 2, 2, sep_ag=True),),
        "pipeline_and_context_parallel": (_mp(2, 2, 2),),
        "virtual_pipeline_and_expert_parallel": (_mp(2, 2, ep=2, vpp=2),),
        "deep_pipeline_asymmetric_embeddings": (_mp(2, 4),),
        "intra_inter_dp_with_cp_and_ep": (_mp(1, 1, 2, 2, dist_opt=2, sep_ag=True),),
        "gtp_and_dynamic_cp": (_mp(1, 1, 2, gtp=2, dyn_cp=True),),
        "gtp_cp_overlap_and_sep_ag": (_mp(2, 1, 2, gtp=2, seq_shards=2, sep_ag=True),),
        "gtp_cp_overlap_pipeline_and_ep": (_mp(1, 2, 2, ep=2, gtp=2, seq_shards=2, sep_ag=True),),
        "tp_and_dynamic_cp": (_mp(2, 1, 2, dyn_cp=True),),
    }
)

# case_id -> (kind, world_size, rank, config, max_calls)
_PS = "parallel_state"
_GRID_32K = (
    [1, 8, 32, 128],
    ["tp", "cp", "dp_shard", "dp_rep"],
    ["etp", "ep", "edp_shard", "dp_rep"],
)
LARGE_SCALE_CASES = _params(
    {
        "parallel_state_cp_ep_dist_opt": (_PS, 32768, 12345, _mp(cp=8, ep=8, dist_opt=128), 30),
        "parallel_state_full_five_dim": (_PS, 32768, 21005, _mp(8, 8, 4, 8, dist_opt=16), 30),
        "parallel_state_dynamic_cp_tp": (_PS, 32768, 21005, _mp(8, 4, 4, 8, dyn_cp=True), 45),
        "parallel_state_gtp_egtp": (_PS, 32768, 21005, _mp(4, 4, 2, 4, gtp=2, egtp=2), 30),
        "parallel_state_gtp_cp_overlap": (
            _PS,
            32768,
            21005,
            _mp(4, 4, 8, 4, gtp=4, seq_shards=2, egtp=2),
            30,
        ),
        "hyper_comm_grid_base_and_expert_views": ("hyper_comm_grid", 32768, 21005, _GRID_32K, 8),
    }
)


@pytest.fixture(autouse=True)
def _clear_init_barrier(monkeypatch):
    """Ensure ``TORCH_DIST_INIT_BARRIER`` is unset before every test."""
    monkeypatch.delenv("TORCH_DIST_INIT_BARRIER", raising=False)


class _FakePG:
    """Minimal mock ProcessGroup storing its member ranks."""

    def __init__(self, ranks) -> None:
        self.ranks = tuple(ranks)

    def size(self) -> int:
        """Return the number of ranks in this mock group."""
        return len(self.ranks)


def _pg_ranks(val):
    """Recursively convert ProcessGroup objects into rank lists via c10d."""
    if val is None or val == NON_MEMBER:
        return None
    if isinstance(val, (dist.ProcessGroup, _FakePG)):
        return dist.get_process_group_ranks(val)
    if isinstance(val, list):
        return [_pg_ranks(g) for g in val]
    return {k: _pg_ranks(v) for k, v in sorted(val.items())} if isinstance(val, dict) else None


@contextmanager
def _forbid_global_rank_enumeration():
    """Fail if any rank generator or GTP layout enumerates all groups across the world."""
    with ExitStack() as stack:
        for target, attr in (
            (ps.RankGenerator, "get_ranks"),
            (_RankView, "get_ranks"),
            (GTPParallelLayout, "_groups"),
        ):
            stack.enter_context(
                patch.object(
                    target,
                    attr,
                    side_effect=AssertionError(f"{target.__name__}.{attr} called in local sync"),
                )
            )
        yield


def _snapshot_all_groups(pg_collection) -> dict:
    """Snapshot ``dist.get_process_group_ranks`` for every group and collection field."""
    snap = {k: _pg_ranks(v) for k, v in vars(ps).items() if k.isupper() and "_GROUP" in k}
    for k, v in vars(ps).items():
        if k.isupper() and (k.endswith("_RANKS") or k.endswith("_RANKS_WITH_CP")):
            snap[k] = v
    for name, val in vars(pg_collection).items():
        if val is None or isinstance(val, (dist.ProcessGroup, _FakePG, list, dict)):
            snap[f"collection.{name}"] = _pg_ranks(val)
    return snap


@contextmanager
def _dist_env(world_size: int, rank: int, mocked: bool = True):
    """Enter mocked single-process distributed state or a real barriered session."""
    if not mocked:
        ps.destroy_model_parallel()
        dist.barrier()
        try:
            yield None
        finally:
            dist.barrier()
        return

    calls, created, destroyed = [], [], []
    wpg = _FakePG(range(world_size))
    pg_map: dict = {wpg: ("nccl", None)}
    st = SimpleNamespace(pg_map=pg_map, group_count=1, default_pg=wpg)

    def _new_group(ranks=None, use_local_synchronization=False, backend=None, **kw):
        rt = tuple(range(world_size)) if ranks is None else tuple(ranks)
        local = use_local_synchronization
        if local and rank not in rt:
            calls.append(SimpleNamespace(ranks=rt, local=True, name=None, desc=None))
            return NON_MEMBER
        gc = st.group_count
        gname = f"{'_'.join(map(str, sorted(rt)))}_{gc}" if local else str(gc)
        st.group_count += 1
        calls.append(SimpleNamespace(ranks=rt, local=local, name=gname, desc=kw.get("group_desc")))
        if rank not in rt:
            return NON_MEMBER
        pg = _FakePG(rt)
        created.append(pg)
        pg_map[pg] = (backend or "nccl", None)
        return pg

    def _new_subgroups(ranks_per_subgroup_list, backend=None, **kw):
        pgs = [_new_group(ranks=rlist, backend=backend, **kw) for rlist in ranks_per_subgroup_list]
        return next((p for p in pgs if p != NON_MEMBER), NON_MEMBER), pgs

    def _destroy(pg=None):
        destroyed.append(pg)
        pg_map.pop(pg, None)

    c10d = dist.distributed_c10d
    with (
        patch.multiple(
            dist,
            is_initialized=lambda: True,
            get_world_size=lambda g=None: world_size if g in (None, wpg) else len(g.ranks),
            get_rank=lambda g=None: rank if g in (None, wpg) else g.ranks.index(rank),
            get_backend=lambda *_a, **_k: "nccl",
            barrier=lambda *_a, **_k: None,
            new_group=_new_group,
            new_subgroups_by_enumeration=_new_subgroups,
            destroy_process_group=_destroy,
            get_process_group_ranks=lambda pg: list(pg.ranks),
            group=SimpleNamespace(WORLD=wpg),
        ),
        patch.multiple(
            c10d,
            _world=st,
            _hash_ranks_to_str=lambda r: f"{r}_{c10d._world.group_count}",
            create=True,
        ),
        patch.multiple(torch.cuda, current_device=lambda: 0, synchronize=lambda: None),
    ):
        ps.destroy_model_parallel()
        try:
            yield SimpleNamespace(
                calls=calls, created=created, destroyed=destroyed, world=wpg, st=st
            )
        finally:
            ps.destroy_model_parallel()


def _run_pg_init_case(
    ws: int,
    cfg,
    *,
    ranks=None,
    monkeypatch=None,
    kind: str = "parallel_state",
    cap: int | None = None,
) -> None:
    """Shared setup, snapshot, parity, and large-scale call-count verification helper."""
    mocked = monkeypatch is not None
    if mocked:
        monkeypatch.setenv("WORLD_SIZE", str(ws))

    if cap is not None:
        rank = ranks[0]
        if kind == _PS:
            with _dist_env(ws, rank) as ctx, _forbid_global_rank_enumeration():
                start_time = time.monotonic()
                pg_col = ps.initialize_model_parallel(**cfg, **_LOCAL)
                assert len(ctx.calls) <= cap and time.monotonic() - start_time < 1.0
                assert all(c.local and rank in c.ranks for c in ctx.calls)
                assert pg_col.dp is not None and rank in ps.get_data_parallel_group(True).ranks
                before = len(ctx.calls)
                dp_ag, ex_ag = ps.create_all_gather_groups(for_expert_parallelism=True)
                assert len(ctx.calls) - before == 2 and rank in dp_ag.ranks and rank in ex_ag.ranks
                ps._global_process_group_list.extend([ctx.world, NON_MEMBER, ctx.created[0]])
                ps.destroy_model_parallel()
                assert ctx.world not in ctx.destroyed and NON_MEMBER not in ctx.destroyed
                assert len(ctx.destroyed) == len({id(p) for p in ctx.destroyed}) == len(ctx.created)
                assert not ps._USE_LOCAL_SYNCHRONIZATION and ps._WEIGHT_REPLICA_RANK_SPEC is None
        else:
            shape, base_dims, expert_dims = cfg
            with _dist_env(ws, rank) as ctx:
                start_time = time.monotonic()
                grid = HyperCommGrid(shape, base_dims, **_LOCAL)
                grid.register_view("expert", shape, expert_dims, shared_dims=["dp_rep"])
                base_q = (["tp"], ["cp"], ["dp_shard"], ["dp_rep"], ["cp", "dp_shard"])
                pgs = [grid.create_pg(d) for d in base_q]
                pgs += [grid.create_pg([d], view="expert") for d in ("etp", "ep", "edp_shard")]
                assert len(ctx.calls) == cap and time.monotonic() - start_time < 0.5
                assert all(isinstance(p, _FakePG) and rank in p.ranks for p in pgs)
                assert all(c.local for c in ctx.calls)
                assert grid.get_pg(["dp_rep"], view="expert") is grid.get_pg(["dp_rep"])
                ctx.calls.clear()
                sub = HyperCommGrid([2, 4], ["tp", "dp"], rank_offset=0, **_LOCAL)
                assert sub.create_pg(["tp"]) == NON_MEMBER and len(ctx.calls) == 0
                grid.destroy()
                assert ctx.world not in ctx.destroyed and NON_MEMBER not in ctx.destroyed
        return

    check_all = mocked and ranks is None
    iter_ranks = tuple(range(ws)) if check_all else (ranks or (0,))
    if not mocked:
        Utils.initialize_distributed()

    final_counts: list[int] = []
    seen_names: dict[tuple[Any, tuple[int, ...]], set[str]] = {}
    try:
        for rank in iter_ranks:
            snaps, call_counts = {}, {}
            for local_sync in (False, True):
                sync_kw: dict[str, Any] = {"use_local_synchronization": local_sync}
                no_global_enum = _forbid_global_rank_enumeration() if local_sync else nullcontext()
                with _dist_env(ws, rank, mocked) as ctx, no_global_enum:
                    snap = _snapshot_all_groups(ps.initialize_model_parallel(**cfg, **sync_kw))
                    if mocked and cfg.get("context_parallel_size", 1) > 1:
                        dp_cp = dist.get_process_group_ranks(ps.get_data_parallel_group(True))
                        dyn = ps.create_dynamic_dp_cp_groups(rank, dp_cp, None, 1, **sync_kw)
                        snap["dynamic_dp_cp_helper"] = _pg_ranks(dyn)
                    half = ws // 2
                    for key, shape, off, dim in (
                        ("grid.sub.tp", [2, half // 2], half, ["tp"]),
                        ("grid.full.dp", [2, half], 0, ["dp"]),
                    ):
                        g = HyperCommGrid(shape, ["tp", "dp"], rank_offset=off, **sync_kw)
                        snap[key] = _pg_ranks(g.create_pg(dim))
                        g.destroy()
                    snaps[local_sync] = snap
                    if mocked:
                        call_counts[local_sync] = len(ctx.calls)
                        if local_sync and check_all:
                            final_counts.append(ctx.st.group_count)
                            for c in ctx.calls:
                                if c.name is not None:
                                    k = (c.desc, tuple(sorted(c.ranks)))
                                    seen_names.setdefault(k, set()).add(c.name)
            assert snaps[True] == snaps[False], f"Rank {rank} group parity mismatch"
            if mocked:
                assert call_counts[True] <= call_counts[False]
    finally:
        if not mocked:
            ps.destroy_model_parallel()
            dist.barrier()

    if check_all:
        assert len(set(final_counts)) == 1, f"group_count diverged: {final_counts}"
        assert not {k: v for k, v in seen_names.items() if len(v) > 1}


@pytest.mark.parametrize("ws,ranks,cfg", PARITY_CASES)
def test_barrier_versus_local_pg_rank_parity(monkeypatch, ws, ranks, cfg):
    """Verify barrier vs local-sync init produces identical ``dist.get_process_group_ranks``."""
    _run_pg_init_case(ws, cfg, ranks=ranks, monkeypatch=monkeypatch)


@pytest.mark.parametrize("cfg", PARITY_CASES_8_GPU)
def test_barrier_versus_local_pg_rank_parity_8_gpu(cfg):
    """Verify barrier vs local-sync rank parity and zero hangs on a real 8-GPU launch."""
    if not torch.cuda.is_available() or int(os.environ.get("WORLD_SIZE", "1")) != 8:
        pytest.skip("requires an 8-GPU torch.distributed launch")
    _run_pg_init_case(8, cfg)


@pytest.mark.parametrize("kind,ws,rank,cfg,cap", LARGE_SCALE_CASES)
def test_large_scale_local_pg_init_call_count(monkeypatch, kind, ws, rank, cfg, cap):
    """Verify O(1) ``new_group`` call count, barrier/AG fallbacks, and safe teardown."""
    _run_pg_init_case(ws, cfg, ranks=(rank,), monkeypatch=monkeypatch, kind=kind, cap=cap)


def test_local_sync_rank_offset_and_all_gather_fallback(monkeypatch):
    """Verify ``RankGenerator.get_local_ranks`` with rank offset and AG global fallback."""
    gen = ps.RankGenerator(tp=2, ep=1, dp=4, pp=2, cp=2, order="tp-cp-ep-dp-pp", rank_offset=16)
    for token in ("tp", "cp", "dp", "pp", "dp-cp", "tp-cp", "tp-pp", "tp-dp-cp"):
        groups = gen.get_ranks(token)
        for r in (16, 21, 35, 47):
            assert gen.get_local_ranks(token, r) == next(g for g in groups if r in g)
        assert gen.get_local_ranks(token, 0) == [] and gen.get_local_ranks(token, 48) == []

    monkeypatch.setenv("WORLD_SIZE", "16")
    for explicit_false in (True, False):
        calls_by_rank, ag_by_rank = {}, {}
        for r in (0, 1):
            with _dist_env(16, r) as ctx:
                ps.initialize_model_parallel(**_mp(2, 1, 2, 2, dist_opt=2), **_LOCAL)
                ctx.calls.clear()
                if not explicit_false:
                    monkeypatch.setenv("TORCH_DIST_INIT_BARRIER", "1")
                kw = {"use_local_synchronization": False} if explicit_false else {}
                dp_ag, ex_ag = ps.create_all_gather_groups(True, **kw)
                monkeypatch.delenv("TORCH_DIST_INIT_BARRIER", raising=False)
                assert dp_ag and ex_ag and all(not c.local for c in ctx.calls)
                calls_by_rank[r] = [c.ranks for c in ctx.calls]
                ag_by_rank[r] = dp_ag.ranks
        assert calls_by_rank[0] == calls_by_rank[1] and len(calls_by_rank[0]) > 2
        assert 0 in ag_by_rank[0] and 1 not in ag_by_rank[0] and 1 in ag_by_rank[1]


def test_local_sync_skip_with_bound_default_device(monkeypatch):
    """Verify non-member local-sync skips with a device-bound default PG and real c10d."""
    c10d = dist.distributed_c10d
    if not dist.is_initialized():
        dist.init_process_group(backend="gloo", store=dist.HashStore(), rank=0, world_size=1)
        try:
            c10d._world.default_pg.bound_device_id = torch.device("cpu:0")
            assert ps.create_group(ranks=[1], **_LOCAL) == NON_MEMBER
        finally:
            dist.destroy_process_group()
    else:
        code = (
            "import torch, torch.distributed as dist; "
            "from megatron.core import parallel_state as ps; "
            "dist.init_process_group('gloo', store=dist.HashStore(), rank=0, world_size=1); "
            "dist.distributed_c10d._world.default_pg.bound_device_id = torch.device('cpu:0'); "
            "assert ps.create_group(ranks=[1], use_local_synchronization=True) == "
            "dist.GroupMember.NON_GROUP_MEMBER; dist.destroy_process_group()"
        )
        subprocess.run([sys.executable, "-c", code], check=True)

    monkeypatch.setenv("WORLD_SIZE", "8")
    g = [0, 1, 2, 3]
    for arity in (1, 2):
        nocolor_devices, requested_backends = [], []
        split_src = SimpleNamespace(perform_nocolor_split=lambda dev: nocolor_devices.append(dev))

        def _split_1(_pg):
            return split_src

        def _split_2(_pg, backend):
            requested_backends.append(backend)
            return split_src

        with (
            _dist_env(8, 5) as ctx,
            patch.multiple(
                c10d,
                _get_split_source=_split_2 if arity == 2 else _split_1,
                _use_torchcomms_enabled=lambda: False,
            ),
        ):
            assert ps.create_group(g, **_LOCAL) == NON_MEMBER and not nocolor_devices
            ctx.world.bound_device_id = "cuda:5"
            assert ps.create_group(g, **_LOCAL) == NON_MEMBER
            assert ps.create_group(g, backend="gloo", **_LOCAL) == NON_MEMBER
            ps.create_hierarchical_groups(5, g, [2, 2], create_gloo_process_groups=True, **_LOCAL)
            sub = HyperCommGrid([2, 2], ["tp", "dp"], rank_offset=0, **_LOCAL)
            assert sub.create_pg(["tp"]) == NON_MEMBER and nocolor_devices == ["cuda:5"] * 4
            if arity == 2:
                assert requested_backends == ["nccl"] * 3

    with (
        _dist_env(8, 5) as ctx,
        patch.object(c10d, "_hash_ranks_to_str", lambda r: "_".join(map(str, r))),
    ):
        assert local_sync_mod.local_sync_advances_group_count() is False
        assert ps.create_group(g, **_LOCAL) == NON_MEMBER and ctx.st.group_count == 1
