# Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Backend-agnostic helpers for latent recurrent models: initial state and loop sampling."""

import hashlib
from typing import Optional

import torch
import torch.nn as nn

from .latent_recurrent_config import LatentRecurrentConfig


def get_initial_state(
    x: torch.Tensor,
    config: LatentRecurrentConfig,
    state_init: Optional[nn.Parameter] = None,
    state_projection: Optional[nn.Module] = None,
) -> torch.Tensor:
    """Initialize the recurrent state from the input-block output ``x`` ([s, b, h])."""
    mode = config.initial_state

    if mode == "input_copy":
        return x.clone()
    if mode == "zero":
        return torch.zeros_like(x)
    if mode == "learned_init":
        assert state_init is not None, "state_init parameter required for 'learned_init'"
        s, b, _h = x.shape
        return state_init.unsqueeze(0).unsqueeze(0).expand(s, b, -1)
    if mode == "learned_projection":
        assert state_projection is not None, "state_projection required for 'learned_projection'"
        return state_projection(x)
    raise ValueError(f"Unknown initial_state: {mode}")


def _deterministic_sample(
    distribution: dict, step: int, micro_id: int = 0, rank: Optional[int] = None
) -> int:
    """Pick a loop count from ``distribution`` with an MD5 hash of (step, rank, micro_id).

    Deterministic: the same (step, micro_id, rank) always yields the same loop count,
    across restarts and across ranks (when ``rank`` is None).
    """
    parts = [str(step)]
    if rank is not None:
        parts.append(str(rank))
    if micro_id:
        parts.append(f"m{micro_id}")
    digest = hashlib.md5(",".join(parts).encode()).hexdigest()
    val = int(digest[:8], 16) / 0x100000000  # uniform in [0, 1)

    cumulative = 0.0
    for loops, prob in sorted(distribution.items()):
        cumulative += prob
        if val < cumulative:
            return loops
    return max(distribution.keys())  # floating-point edge case


def _is_override_rank(
    dp_rank: int, dp_world_size: int, step: int, micro_id: int, override_count: int
) -> bool:
    """True if ``dp_rank`` is in the rotating override set for this (step, micro_id).

    The set is a contiguous block of ``override_count`` ranks sliding by one per
    (step + micro_id), so every rank is overridden equally often.
    """
    if override_count <= 0 or dp_world_size <= 1:
        return False
    override_offset = (step + micro_id) % dp_world_size
    return (dp_rank - override_offset) % dp_world_size < override_count


def sample_n_loops(
    config: LatentRecurrentConfig,
    training: bool,
    step: int = 0,
    micro_id: int = 0,
    dp_rank: Optional[int] = None,
    dp_world_size: int = 1,
) -> int:
    """Number of recurrent loops for this forward pass.

    Order of precedence: inference override (eval) > independent per-rank sampling >
    rotating k=1 rank override > synchronized distribution sample > fixed n_recurrent_loops.
    """
    if not training and config.inference_n_recurrent_loops is not None:
        return config.inference_n_recurrent_loops

    if (
        training
        and config.recurrent_loop_distribution is not None
        and config.independent_rank_sampling
    ):
        return _deterministic_sample(config.recurrent_loop_distribution, step, micro_id, dp_rank)

    if (
        training
        and config.rank_loop_override_fraction > 0
        and dp_rank is not None
        and dp_world_size > 1
    ):
        override_count = max(1, round(config.rank_loop_override_fraction * dp_world_size))
        if _is_override_rank(dp_rank, dp_world_size, step, micro_id, override_count):
            return 1

    if training and config.recurrent_loop_distribution is not None:
        return _deterministic_sample(config.recurrent_loop_distribution, step, micro_id, None)
    return config.n_recurrent_loops
