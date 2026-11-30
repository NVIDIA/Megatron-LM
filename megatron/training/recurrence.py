# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Caller-side loop-depth selection for recurrent HybridModel runs."""

import math
import random
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import lru_cache

from megatron.core.models.hybrid.recurrence import validate_loop_count

_EVALUATION_LOOP_COUNT: ContextVar[int | None] = ContextVar("evaluation_loop_count", default=None)


def validate_evaluation_loop_counts(counts: Sequence[int] | None, pattern: str | None) -> None:
    """Validate the depth list and reject sweeps on architectures without recurrent regions."""
    if counts is None:
        return
    if ":" not in (pattern or ""):
        raise ValueError("--eval-n-loops requires ':' boundaries in --hybrid-layer-pattern")
    if not counts:
        raise ValueError("--eval-n-loops requires at least one loop count")
    for count in counts:
        validate_loop_count(count, "Each --eval-n-loops count")
    if len(set(counts)) != len(counts):
        raise ValueError("--eval-n-loops counts must be distinct")


@contextmanager
def evaluation_loop_count(count: int) -> Iterator[None]:
    """Supply one depth to the evaluation forward caller without mutating its run config."""
    token = _EVALUATION_LOOP_COUNT.set(count)
    try:
        yield
    finally:
        _EVALUATION_LOOP_COUNT.reset(token)


@dataclass(frozen=True)
class LoopDistribution:
    """A categorical loop-count distribution that normalizes positive input weights."""

    counts: tuple[int, ...]
    """Distinct positive loop counts in sampling order."""

    probabilities: tuple[float, ...]
    """Probabilities normalized from positive finite input weights, aligned with counts."""

    def __post_init__(self) -> None:
        if not self.counts or len(self.counts) != len(self.probabilities):
            raise ValueError("Loop counts and probabilities must be non-empty and aligned")
        if any(
            isinstance(count, bool) or not isinstance(count, int) or count < 1
            for count in self.counts
        ) or len(set(self.counts)) != len(self.counts):
            raise ValueError("Loop counts must be unique positive integers")
        if any(not math.isfinite(p) or p <= 0 for p in self.probabilities):
            raise ValueError("Loop probabilities must be finite and positive")
        # Scale first to avoid overflowing the sum of otherwise finite input weights.
        scale = max(self.probabilities)
        scaled = tuple(p / scale for p in self.probabilities)
        total = math.fsum(scaled)
        object.__setattr__(self, "probabilities", tuple(p / total for p in scaled))

    @classmethod
    @lru_cache(maxsize=32)
    def from_string(cls, value: str | None) -> "LoopDistribution":
        """Parse and normalize ``count:weight,...``; an omitted policy executes one loop."""
        if value is None:
            return cls((1,), (1.0,))
        try:
            entries = [entry.split(":") for entry in value.split(",")]
            counts = tuple(int(count) for count, _ in entries)
            probabilities = tuple(float(probability) for _, probability in entries)
        except (ValueError, TypeError) as error:
            raise ValueError(
                "n_loops_distribution must have the form '1:0.5,2:0.5'; "
                "per-region pipe syntax is not supported"
            ) from error
        return cls(counts, probabilities)

    def sample(
        self, training: bool, step: int | None = None, *, microbatch: int | None = None
    ) -> int:
        """Sample a depth from the logical step and optional microbatch index."""
        if not training:
            return max(self.counts)
        if len(self.counts) == 1:
            return self.counts[0]
        if isinstance(step, bool) or not isinstance(step, int) or step < 0:
            raise ValueError("Stochastic hybrid recurrence requires a non-negative integer step")
        if microbatch is not None and (
            isinstance(microbatch, bool) or not isinstance(microbatch, int) or microbatch < 0
        ):
            raise ValueError(
                "Stochastic hybrid recurrence requires a non-negative microbatch index"
            )
        # Python hashes string seeds reproducibly; preserve the default step-only stream.
        seed = step if microbatch is None else f"hybrid-loop-microbatch:{step}:{microbatch}"
        return random.Random(seed).choices(self.counts, weights=self.probabilities, k=1)[0]


def recurrence_forward_kwargs(
    config, *, training: bool, step: int | None = None, microbatch: int | None = None
) -> dict[str, int]:
    """Select an explicit depth using the same logical step and microbatch on every rank."""
    if ":" not in (getattr(config, "hybrid_layer_pattern", None) or ""):
        return {}
    if not training:
        eval_count = _EVALUATION_LOOP_COUNT.get()
        if eval_count is not None:
            return {"n_loops": eval_count}
        inference_count = getattr(config, "inference_n_loops", None)
        if inference_count is not None:
            validate_loop_count(inference_count, "inference_n_loops")
            return {"n_loops": inference_count}
    policy = LoopDistribution.from_string(getattr(config, "n_loops_distribution", None))
    if (
        training
        and len(policy.counts) > 1
        and getattr(config, "resample_loops_per_microbatch", False)
    ):
        if microbatch is None:
            from megatron.core.pipeline_parallel.schedules import get_current_forward_microbatch

            microbatch = get_current_forward_microbatch()
        if microbatch is None:
            raise ValueError(
                "--resample-loops-per-microbatch requires a scheduled microbatch index"
            )
    else:
        microbatch = None
    return {"n_loops": policy.sample(training, step, microbatch=microbatch)}
