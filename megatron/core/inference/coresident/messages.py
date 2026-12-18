# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Messages between the decode engine thread and the prefill executor thread on one GPU.

Each round the engine sends a `Round`, or None to stop. The executor answers with a
`RoundStarted` when its joint forward starts and a `RoundResult` when it ends. If its
thread fails, it sends a `PrefillFailure` instead. Messages pass by reference through one
`queue.SimpleQueue` in each direction, so a sender must not change a message after
sending it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, List, NamedTuple, Optional

if TYPE_CHECKING:
    from torch import Tensor

    from megatron.core.inference.contexts.dynamic_context import PlannedPrefill
    from megatron.core.inference.sampling_params import SamplingParams


@dataclass
class PlannedPrompt:
    """A prompt chunk the engine planned for the executor to compute in place."""

    request_id: int
    prompt_tokens: Tensor
    sampling_params: SamplingParams
    block_hashes: List[int]
    start: int
    """Number of prompt tokens the request's earlier chunks already computed."""
    matched_prefix_blocks: int
    plan: PlannedPrefill
    """The engine's `PlannedPrefill`, which both threads only read."""


@dataclass
class Round:
    """Engine to executor: the prompts queued since the last round."""

    prompts: List[PlannedPrompt]
    level: int
    """Index of the SM level the engine asks for."""
    tokens: int
    """Number of prompt tokens to compute for `prompts`."""


@dataclass
class RoundStarted:
    """Executor to engine: the round's joint forward started on SM level `level`."""

    level: int


class MambaCommit(NamedTuple):
    """State from one forward, valid until the engine sends the next round."""

    intermediate_bids: List[int]
    src_offsets: List[int]
    eos_bids: List[int]
    eos_live_slots: List[int]
    intermediate_ssm: Tensor
    intermediate_conv: Tensor


@dataclass
class RoundResult:
    """Executor to engine: the round ended."""

    decode_inputs: Optional[List[List[int]]] = None
    """Sampled token followed by draft tokens per prompt, or None when the engine sent no prompts."""
    commit: Optional[MambaCommit] = None
    """Prefix-cache states the forward extracted, for the engine to commit."""
    scores: Optional[List] = None
    """First-token log-probs where requested, or None."""
    tokens: int = 0
    """Prompt tokens in the joint forward, or 0 when none ran."""
    seconds: float = 0.0
    """Time of the joint forward in seconds, not counting the wait for the engine's writes."""


@dataclass
class PrefillFailure:
    """The error that stopped the executor thread, sent in place of an answer."""

    error: BaseException
