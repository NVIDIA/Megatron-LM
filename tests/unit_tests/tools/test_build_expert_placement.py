# Copyright (c) 2026, Zyphra Technologies Inc. All rights reserved.
"""Token-load cap of the co-activation expert placement builder (--max-load-ratio)."""

import itertools

import numpy as np
import pytest

from tools.build_expert_placement import coactivation_placement, kl_partition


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
