# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Caller-side loop-depth selection for recurrent HybridModel runs."""

import math
import random
from dataclasses import dataclass
from functools import lru_cache

from megatron.core.models.hybrid.recurrence import validate_loop_count
from megatron.core.process_groups_config import ProcessGroupCollection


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

    def sample(self, training: bool, step: int | None = None, *, dp_rank: int | None = None) -> int:
        """Choose a depth locally; only stochastic training uses a step or DP rank."""
        if not training:
            return max(self.counts)
        if len(self.counts) == 1:
            return self.counts[0]
        if isinstance(step, bool) or not isinstance(step, int) or step < 0:
            raise ValueError("Stochastic hybrid recurrence requires a non-negative integer step")
        # Python hashes the string seed reproducibly. Keep the original integer
        # seed for shared sampling and separate the rank and step domains.
        seed = step if dp_rank is None else f"hybrid-loop-depth:{step}:{dp_rank}"
        return random.Random(seed).choices(self.counts, weights=self.probabilities, k=1)[0]


def recurrence_forward_kwargs(
    config,
    *,
    training: bool,
    step: int | None = None,
    pg_collection: ProcessGroupCollection | None = None,
) -> dict[str, int]:
    """Translate the run's loop policy into an explicit forward-call depth.

    The caller owns the policy, iteration and process groups. Every model-parallel
    participant in a replica must pass that replica's same data-parallel rank.
    """
    if ":" not in (getattr(config, "hybrid_layer_pattern", None) or ""):
        return {}
    policy = LoopDistribution.from_string(getattr(config, "n_loops_distribution", None))
    inference_count = getattr(config, "inference_n_loops", None)
    if not training and inference_count is not None:
        validate_loop_count(inference_count, "inference_n_loops")
        return {"n_loops": inference_count}
    dp_rank = None
    if training and len(policy.counts) > 1 and getattr(config, "independent_dp_loop_counts", False):
        if pg_collection is None or getattr(pg_collection, "dp", None) is None:
            raise ValueError("Independent loop counts require the model's data-parallel group")
        validate_independent_dp_loop_counts(config, pg_collection)
        dp_rank = pg_collection.dp.rank()
    return {"n_loops": policy.sample(training, step, dp_rank=dp_rank)}


def validate_independent_dp_loop_counts(
    config, pg_collection: ProcessGroupCollection | None = None
) -> None:
    """Reject MoE collectives that could span replicas taking different depths."""
    ep_group = getattr(pg_collection, "ep", None)
    tp_size = getattr(config, "tensor_model_parallel_size", 1)
    etp_size = getattr(config, "expert_tensor_parallel_size", None) or tp_size
    if (
        getattr(config, "expert_model_parallel_size", 1) > 1
        or (ep_group is not None and ep_group.size() > 1)
        or etp_size != tp_size
    ):
        raise ValueError("Independent loop counts require EP=1 and matching expert/dense TP sizes")
    load_balancing = getattr(config, "moe_router_load_balancing_type", ()) or ()
    if "global_aux_loss" in load_balancing:
        raise ValueError("Independent loop counts do not support MoE global_aux_loss")
