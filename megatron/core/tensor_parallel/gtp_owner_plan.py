# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Initialization-time ownership of complete GTP matrices.

This module plans metadata only: it does not allocate tensors, create process
groups, select optimizer matrix boundaries, or launch communication. Callers
describe complete logical matrices before sharding and provide a common global
rank namespace. Each expert's FC1 and FC2 are independent entries.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal


def _check_int(value: int, name: str, minimum: int = 0) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")


@dataclass(frozen=True)
class GTPMatrixDescriptor:
    """One complete optimizer matrix, with caller-supplied resource estimates.

    ``matrix_id`` is a stable logical identity, independent of rank and input
    enumeration order (for example a checkpoint key plus global expert ID).
    It need not be a module FQN. Packed members must have distinct identities.
    ``shape`` excludes padding and describes exactly one 2-D optimizer matrix;
    the planner never infers or changes its boundaries.

    ``resident_bytes`` includes all owner-resident representations and state:
    for MXFP8, include data/scales for required orientations, master weights,
    gradients and momentum. Reserve transient compute/communication memory in
    the rank budgets separately. ``compute_cost`` is a positive integer estimate
    in common units; a Muon caller can supply NS work without an optimizer
    dependency here. Neither estimate is inferred from the storage dtype.
    """

    matrix_id: str
    shape: tuple[int, int]
    eligible_ranks: tuple[int, ...]
    resident_bytes: int
    compute_cost: int

    def __post_init__(self) -> None:
        if not isinstance(self.matrix_id, str) or not self.matrix_id:
            raise ValueError("matrix_id must be a nonempty string")
        shape = tuple(self.shape)
        if len(shape) != 2:
            raise ValueError(f"{self.matrix_id}: expected one complete 2-D matrix")
        for dim in shape:
            _check_int(dim, "matrix dimension", minimum=1)
        ranks = tuple(self.eligible_ranks)
        if not ranks:
            raise ValueError(f"{self.matrix_id}: eligible_ranks must not be empty")
        for rank in ranks:
            _check_int(rank, "eligible rank")
        if len(set(ranks)) != len(ranks):
            raise ValueError(f"{self.matrix_id}: duplicate eligible ranks")
        _check_int(self.resident_bytes, "resident_bytes", minimum=1)
        _check_int(self.compute_cost, "compute_cost", minimum=1)
        object.__setattr__(self, "shape", shape)
        object.__setattr__(self, "eligible_ranks", tuple(sorted(ranks)))


@dataclass(frozen=True)
class GTPMatrixOwner:
    """A complete logical matrix and its single owner in the caller's rank namespace."""

    matrix: GTPMatrixDescriptor
    owner_rank: int


@dataclass(frozen=True)
class GTPOwnerLoad:
    """Estimated owner load, including zero-load ranks that still participate in compute."""

    rank: int
    resident_bytes: int
    compute_cost: int
    matrix_count: int


@dataclass(frozen=True)
class GTPOwnerPlan:
    """Immutable plan, ordered by matrix ID and rank for cross-rank comparison.

    The caller must verify agreement across participating ranks before allocating
    storage. Determinism requires identical descriptors and budgets on all ranks.
    """

    assignments: tuple[GTPMatrixOwner, ...]
    rank_loads: tuple[GTPOwnerLoad, ...]


def plan_gtp_matrix_owners(
    matrices: Sequence[GTPMatrixDescriptor],
    rank_memory_bytes: Mapping[int, int],
    *,
    balance_by: Literal["compute", "memory"] = "compute",
    owner_by_matrix: Mapping[str, int] | None = None,
    initial_loads: Sequence[GTPOwnerLoad] = (),
) -> GTPOwnerPlan:
    """Assign each matrix to one eligible owner within hard resident-memory budgets.

    Plan across FC1 and FC2 together to balance total owner state without coupling
    their ownership or prefetch chains. Budgets are available bytes *after* other
    model state and transient buffers are reserved; zero-budget ranks are allowed.
    Every eligible rank must have a budget, even if it will own no matrices.

    The greedy policy places the most restricted matrices first, then the largest
    compute (or memory) costs. Among ranks that fit, choose the least-loaded rank
    for that metric, breaking ties by the other metric and then rank. Input order
    does not affect the result. This is a heuristic, not an optimal bin-packing
    solver: failure to place a matrix does not prove infeasibility.

    ``owner_by_matrix`` overrides the heuristic with a complete explicit map;
    it must cover exactly the supplied matrices and still pass eligibility and
    budget checks. This supports reproducible experiments and alternate planners.
    ``initial_loads`` accounts for already allocated matrices without moving them;
    returned rank loads include that state. This allows incremental module construction.

    Raises:
        ValueError: Invalid/duplicate metadata, an incomplete explicit map, or no
            assignment found within the supplied budgets. No partial plan escapes.
    """
    if balance_by not in ("compute", "memory"):
        raise ValueError(f"Unknown balance_by: {balance_by!r}")
    budgets = dict(rank_memory_bytes)
    if not budgets:
        raise ValueError("rank_memory_bytes must include at least one rank")
    for rank, budget in budgets.items():
        _check_int(rank, "budget rank")
        _check_int(budget, "rank memory budget")
    descriptors = sorted(matrices, key=lambda matrix: matrix.matrix_id)
    ids = {matrix.matrix_id for matrix in descriptors}
    if len(ids) != len(descriptors):
        raise ValueError("Duplicate matrix_id in owner plan")
    for matrix in descriptors:
        missing = set(matrix.eligible_ranks) - budgets.keys()
        if missing:
            raise ValueError(f"{matrix.matrix_id}: missing rank budgets for {sorted(missing)}")

    explicit = None if owner_by_matrix is None else dict(owner_by_matrix)
    if explicit is not None:
        if explicit.keys() != ids:
            raise ValueError("owner_by_matrix must cover exactly the supplied matrix IDs")
        for matrix in descriptors:
            owner = explicit[matrix.matrix_id]
            _check_int(owner, "owner rank")
            if owner not in matrix.eligible_ranks:
                raise ValueError(f"{matrix.matrix_id}: owner {owner} is outside eligible_ranks")

    # Keep exact integer accounting: large matrices can exceed float precision.
    resident = dict.fromkeys(budgets, 0)
    compute = dict.fromkeys(budgets, 0)
    counts = dict.fromkeys(budgets, 0)
    seen_loads = set()
    for load in initial_loads:
        if load.rank not in budgets or load.rank in seen_loads:
            raise ValueError("initial_loads must name distinct ranks with budgets")
        seen_loads.add(load.rank)
        _check_int(load.resident_bytes, "initial resident_bytes")
        _check_int(load.compute_cost, "initial compute_cost")
        _check_int(load.matrix_count, "initial matrix_count")
        if load.resident_bytes > budgets[load.rank]:
            raise ValueError("initial load exceeds rank memory budget")
        resident[load.rank] = load.resident_bytes
        compute[load.rank] = load.compute_cost
        counts[load.rank] = load.matrix_count
    primary, secondary = (compute, resident) if balance_by == "compute" else (resident, compute)

    def priority(matrix: GTPMatrixDescriptor) -> tuple[int, int, int, str]:
        cost, size = matrix.compute_cost, matrix.resident_bytes
        first, second = (cost, size) if balance_by == "compute" else (size, cost)
        return (len(matrix.eligible_ranks), -first, -second, matrix.matrix_id)

    owners = {}
    for matrix in sorted(descriptors, key=priority):
        candidates = matrix.eligible_ranks if explicit is None else (explicit[matrix.matrix_id],)
        fitting = [
            rank for rank in candidates if resident[rank] + matrix.resident_bytes <= budgets[rank]
        ]
        if not fitting:
            available = {rank: budgets[rank] - resident[rank] for rank in candidates}
            raise ValueError(
                f"Cannot place {matrix.matrix_id!r}: needs {matrix.resident_bytes} resident bytes; "
                f"remaining candidate budgets: {available}. "
                "Adjust budgets or supply a different complete owner_by_matrix map; "
                "greedy planning does not prove infeasibility."
            )
        owner = min(fitting, key=lambda rank: (primary[rank], secondary[rank], rank))
        owners[matrix.matrix_id] = owner
        resident[owner] += matrix.resident_bytes
        compute[owner] += matrix.compute_cost
        counts[owner] += 1

    return GTPOwnerPlan(
        assignments=tuple(
            GTPMatrixOwner(matrix, owners[matrix.matrix_id]) for matrix in descriptors
        ),
        rank_loads=tuple(
            GTPOwnerLoad(rank, resident[rank], compute[rank], counts[rank])
            for rank in sorted(budgets)
        ),
    )
