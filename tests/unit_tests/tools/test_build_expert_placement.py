# Copyright (c) 2026, Zyphra Technologies Inc. All rights reserved.
"""Token-load cap of the co-activation expert placement builder (--max-load-ratio)."""

import itertools
import json

import numpy as np
import pytest

from tools.build_expert_placement import (
    build_placement_json,
    coactivation_placement,
    kl_partition,
    load_imbalance,
)


def _rank_loads(load, rank, ep_size):
    return np.bincount(rank, weights=load, minlength=ep_size)


def _order_to_rank(order, ep_size):
    rank = np.empty(len(order), dtype=np.int64)
    per_rank = len(order) // ep_size
    for slot, expert in enumerate(order):
        rank[expert] = slot // per_rank
    return rank


def _min_peak_load(load, ep_size):
    """Smallest achievable max rank load over all equal-count partitions (brute force)."""

    def partitions(items):
        if not items:
            yield []
            return
        first, rest = items[0], items[1:]
        for comb in itertools.combinations(rest, len(load) // ep_size - 1):
            left = [x for x in rest if x not in comb]
            for p in partitions(left):
                yield [(first,) + comb] + p

    return min(max(load[list(g)].sum() for g in p) for p in partitions(list(range(len(load)))))


def _random_coact(rng, num_experts):
    load = rng.integers(0, 50, num_experts) * (rng.random(num_experts) < 0.8)
    load = load + rng.zipf(1.6, num_experts).clip(max=200)
    off = np.triu(rng.integers(0, 30, (num_experts, num_experts)), 1)
    return (off + off.T + np.diag(load)).astype(np.float64)


def test_load_cap_repairs_skewed_start():
    # Dealt by load, these experts start as {2,1,1} / {1,1,0} = [4, 2]; no affinity swap
    # gains anything, so only a load repair reaches the feasible [3, 3].
    load = np.array([2.0, 1, 1, 1, 1, 0])
    rank = kl_partition(np.diag(load), 2, max_load_ratio=1.1)
    assert sorted(_rank_loads(load, rank, 2).tolist()) == [3.0, 3.0]


@pytest.mark.parametrize("ep_size,nodes", [(2, 1), (4, 1), (4, 2)])
def test_load_cap_met_when_reachable(ep_size, nodes):
    # The repair is a local search, so this is checked on 8 experts, where it finds every
    # reachable cap; with 12 experts and 3+ ranks it can miss caps that need load passed
    # through a third rank.
    rng = np.random.default_rng(ep_size * 10 + nodes)
    num_experts, checked = 8, 0
    for trial in range(200):
        coact = _random_coact(rng, num_experts)
        load = np.diag(coact)
        ratio = (1.05, 1.1, 1.25)[trial % 3]
        cap = ratio * load.sum() / ep_size
        if _min_peak_load(load, ep_size) > cap:
            continue
        checked += 1
        order = coactivation_placement(coact, ep_size, nodes, max_load_ratio=ratio)
        rank = _order_to_rank(order, ep_size)
        assert np.bincount(rank, minlength=ep_size).tolist() == [num_experts // ep_size] * ep_size
        assert _rank_loads(load, rank, ep_size).max() <= cap + 1e-9, (trial, ratio)
    assert checked >= 10


def test_unreachable_cap_lowers_peak_and_keeps_other_ranks_within_cap():
    # Mean rank load 10, cap 11; the rank holding the load-10 expert needs two more
    # experts, so its best is 10 + 1 + 1 = 12. The load-ordered start gives it 13.
    load = np.array([10.0, 3, 3, 2, 1, 1])
    rank = kl_partition(np.diag(load), 2, max_load_ratio=1.1)
    loads = _rank_loads(load, rank, 2)
    hot = rank[0]
    assert loads[hot] == 12.0
    assert loads[1 - hot] <= 11.0


def _write_trace(trace_dir, top_indices):
    record = {"block": "decoder", "step": 0, "layer": 0, "topk": 2, "top_indices": top_indices}
    (trace_dir / "router_trace_rank0.jsonl").write_text(json.dumps(record) + "\n")


def test_trace_placement_meets_feasible_cap(tmp_path, capsys):
    # Expert 1 takes three tokens and experts 0, 4 and 5 one each: [3, 3] is feasible.
    _write_trace(tmp_path, [[0, 1], [1, 4], [1, 5]])

    out = build_placement_json(str(tmp_path), None, num_experts=6, ep_size=2, max_load_ratio=1.1)

    load = np.array([1, 3, 0, 0, 1, 1], dtype=np.float64)
    for order in (out["layers"]["1"], out["default"]):
        rank = _order_to_rank(order, 2)
        assert sorted(_rank_loads(load, rank, 2).tolist()) == [3.0, 3.0]
    assert "WARNING" not in capsys.readouterr().out


def test_unreachable_cap_is_reported(tmp_path, capsys):
    # Expert 1 takes all four tokens; its rank also needs two more experts, so it holds at
    # least 4 + 0 + 1 = 5 of the 8 routed slots, 1.25x the mean: a 1.1 cap is unreachable.
    _write_trace(tmp_path, [[0, 1], [1, 2], [1, 3], [1, 4]])

    out = build_placement_json(str(tmp_path), None, num_experts=6, ep_size=2, max_load_ratio=1.1)

    counts = np.zeros((6, 6))
    np.fill_diagonal(counts, [1, 4, 1, 1, 1, 0])
    assert load_imbalance(counts, out["default"], 2) > 1.1
    printed = capsys.readouterr().out
    assert "WARNING: layer 1: load" in printed
    assert "unreachable" in printed
