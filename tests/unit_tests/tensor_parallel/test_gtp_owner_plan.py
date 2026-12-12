# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Ownership invariants for the GTP whole-matrix metadata planner."""

from dataclasses import replace

import pytest

from megatron.core.tensor_parallel.gtp_owner_plan import (
    GTPMatrixDescriptor,
    GTPOwnerLoad,
    plan_gtp_matrix_owners,
)


def test_incremental_construction_preserves_existing_owners():
    previous = plan_gtp_matrix_owners([_matrix("fc1")], {0: 200, 1: 200})
    current = plan_gtp_matrix_owners(
        [_matrix("fc2")], {0: 200, 1: 200}, initial_loads=previous.rank_loads
    )
    assert _owners(previous) == {"fc1": 0}
    assert _owners(current) == {"fc2": 1}
    assert [load.matrix_count for load in current.rank_loads] == [1, 1]
    with pytest.raises(ValueError, match="initial load exceeds"):
        plan_gtp_matrix_owners([], {0: 99}, initial_loads=[GTPOwnerLoad(0, 100, 1, 1)])


def _matrix(name, *, ranks=(0, 1), size=100, cost=10):
    return GTPMatrixDescriptor(name, (64, 32), ranks, size, cost)


def _owners(plan):
    return {entry.matrix.matrix_id: entry.owner_rank for entry in plan.assignments}


def test_equal_experts_balance_across_independent_fc1_fc2():
    # Supply a complete owner-state estimate, not only the FP8 payload size.
    matrices = [
        _matrix(f"expert.{expert}.{role}", ranks=(4, 5, 6, 7), size=512, cost=1000)
        for role in ("fc1", "fc2")
        for expert in range(8)
    ]
    plan = plan_gtp_matrix_owners(matrices, dict.fromkeys((4, 5, 6, 7), 2048))
    assert len(plan.assignments) == 16
    assert len(_owners(plan)) == 16
    assert all(load.matrix_count == 4 for load in plan.rank_loads)
    assert all(load.resident_bytes == 2048 for load in plan.rank_loads)
    assert all(load.compute_cost == 4000 for load in plan.rank_loads)

    # Match the design's separate FC1/FC2 owner example without forcing colocation.
    explicit = {
        f"expert.{expert}.{role}": 4 + expert // 4 + (2 if role == "fc2" else 0)
        for role in ("fc1", "fc2")
        for expert in range(8)
    }
    manual = plan_gtp_matrix_owners(
        matrices, dict.fromkeys((4, 5, 6, 7), 2048), owner_by_matrix=explicit
    )
    assert _owners(manual) == explicit
    assert manual.rank_loads == plan.rank_loads


def test_plan_is_independent_of_enumeration_order():
    matrices = [_matrix("c", cost=8), _matrix("a", cost=10), _matrix("b", cost=9)]
    forward = plan_gtp_matrix_owners(matrices, {0: 300, 1: 300})
    reverse = plan_gtp_matrix_owners(
        [replace(matrix, eligible_ranks=(1, 0)) for matrix in reversed(matrices)], {1: 300, 0: 300}
    )
    assert forward == reverse
    assert _owners(forward) == {"a": 0, "b": 1, "c": 1}


def test_compute_and_memory_balancing_are_distinct():
    matrices = [
        _matrix("a", size=12, cost=1),
        _matrix("b", size=8, cost=10),
        _matrix("c", size=7, cost=9),
        _matrix("d", size=3, cost=2),
    ]
    compute = plan_gtp_matrix_owners(matrices, {0: 30, 1: 30})
    memory = plan_gtp_matrix_owners(matrices, {0: 30, 1: 30}, balance_by="memory")
    assert [load.compute_cost for load in compute.rank_loads] == [11, 11]
    assert [load.resident_bytes for load in compute.rank_loads] == [20, 10]
    assert [load.resident_bytes for load in memory.rank_loads] == [15, 15]
    assert [load.compute_cost for load in memory.rank_loads] == [3, 19]


def test_memory_budget_overrides_compute_balance():
    matrices = [_matrix("a", size=8, cost=10), _matrix("b", size=7, cost=9)]
    plan = plan_gtp_matrix_owners(matrices, {0: 15, 1: 6})
    assert _owners(plan) == {"a": 0, "b": 0}
    assert [load.resident_bytes for load in plan.rank_loads] == [15, 0]


def test_expert_domains_and_empty_owners():
    matrices = [
        _matrix("ep0.expert0.fc1", ranks=(8, 10)),
        _matrix("ep1.expert1.fc2", ranks=(9, 11)),
    ]
    plan = plan_gtp_matrix_owners(matrices, {8: 100, 9: 100, 10: 100, 11: 0})
    assert _owners(plan) == {"ep0.expert0.fc1": 8, "ep1.expert1.fc2": 9}
    assert [load.matrix_count for load in plan.rank_loads] == [1, 1, 0, 0]
    assert sum(load.resident_bytes for load in plan.rank_loads) == 200


def test_restricted_matrix_keeps_its_only_owner():
    matrices = [_matrix("flexible", cost=100), _matrix("restricted", ranks=(0,), cost=1)]
    plan = plan_gtp_matrix_owners(matrices, {0: 100, 1: 100})
    assert _owners(plan) == {"flexible": 1, "restricted": 0}


def test_empty_domain_plan_reports_all_ranks():
    plan = plan_gtp_matrix_owners([], {3: 0, 7: 100})
    assert plan.assignments == ()
    assert [load.rank for load in plan.rank_loads] == [3, 7]
    assert all(
        load.matrix_count == load.resident_bytes == load.compute_cost == 0
        for load in plan.rank_loads
    )


def test_failed_greedy_fit_can_use_explicit_plan():
    # Largest-first gives 13/13 with a four-byte matrix left; 15/15 is feasible.
    matrices = [_matrix(str(size), size=size, cost=size) for size in (8, 7, 6, 5, 4)]
    with pytest.raises(ValueError, match="greedy planning does not prove infeasibility"):
        plan_gtp_matrix_owners(matrices, {0: 15, 1: 15})
    plan = plan_gtp_matrix_owners(
        matrices, {0: 15, 1: 15}, owner_by_matrix={"8": 0, "7": 0, "6": 1, "5": 1, "4": 1}
    )
    assert [load.resident_bytes for load in plan.rank_loads] == [15, 15]


@pytest.mark.parametrize(
    "owners,match",
    [
        ({}, "cover exactly"),
        ({"a": 0, "extra": 1}, "cover exactly"),
        ({"a": 2}, "outside eligible_ranks"),
        ({"a": True}, "owner rank"),
        ({"a": 1}, "Cannot place"),
    ],
)
def test_invalid_explicit_map(owners, match):
    with pytest.raises(ValueError, match=match):
        plan_gtp_matrix_owners([_matrix("a")], {0: 100, 1: 99}, owner_by_matrix=owners)


@pytest.mark.parametrize(
    "changes,match",
    [
        ({"matrix_id": ""}, "matrix_id"),
        ({"shape": (2, 64, 32)}, "one complete 2-D matrix"),
        ({"shape": (0, 32)}, "matrix dimension"),
        ({"eligible_ranks": ()}, "must not be empty"),
        ({"eligible_ranks": (0, 0)}, "duplicate eligible"),
        ({"eligible_ranks": (-1,)}, "eligible rank"),
        ({"resident_bytes": -1}, "resident_bytes"),
        ({"compute_cost": float("nan")}, "compute_cost"),
    ],
)
def test_invalid_descriptor(changes, match):
    with pytest.raises(ValueError, match=match):
        replace(_matrix("a"), **changes)


def test_invalid_plan_metadata():
    matrix = _matrix("a")
    with pytest.raises(ValueError, match="Duplicate matrix_id"):
        plan_gtp_matrix_owners([matrix, matrix], {0: 200, 1: 200})
    with pytest.raises(ValueError, match="missing rank budgets"):
        plan_gtp_matrix_owners([matrix], {0: 100})
    with pytest.raises(ValueError, match="rank memory budget"):
        plan_gtp_matrix_owners([matrix], {0: 100, 1: -1})
    with pytest.raises(ValueError, match="at least one rank"):
        plan_gtp_matrix_owners([], {})
    with pytest.raises(ValueError, match="Unknown balance_by"):
        plan_gtp_matrix_owners([matrix], {0: 100, 1: 100}, balance_by="unknown")
