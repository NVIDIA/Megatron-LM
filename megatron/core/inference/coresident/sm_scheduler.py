# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Choose which SMs each co-resident prefill round runs on.

Decode steps always run on every SM. Prefill rounds run on one of a few green-context SM
levels, one of which is the whole GPU. The engine calls `SmScheduler.decide` when it starts
a round, and reports each decode step and each round as they happen.
"""

import math
from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple


@dataclass(frozen=True)
class SmState:
    """What the engine knows when it starts a round."""

    now: float
    """Current time in seconds, from any monotonic clock."""
    decode_requests: int
    """Number of requests in the decode batch."""
    round_tokens: int
    """Prompt tokens of the round being started."""
    queued_tokens: int
    """Prompt tokens queued behind that round."""
    round_requests: int
    """Number of prompts in the round being started."""


class RoundTimeModel:
    """Estimate how long a prefill round takes.

    A round costs a fixed time plus its prompt tokens divided by a throughput that is
    proportional to its SMs. Both terms are fitted by least squares over past rounds, with
    older rounds weighted down exponentially. `smoothing` is the weight of the newest round.
    """

    def __init__(self, smoothing: float = 0.2):
        self.smoothing = smoothing
        # Weighted sums of (1, x, x^2, t, x*t) over rounds, x = tokens / SMs, t = seconds.
        self._sums: Optional[Tuple[float, float, float, float, float]] = None

    def observe(self, prefill_sms: int, tokens: int, seconds: float) -> None:
        """Record that a round of `tokens` prompt tokens on `prefill_sms` SMs took `seconds`."""
        if tokens and seconds > 0 and prefill_sms:
            x = tokens / prefill_sms
            new = (1.0, x, x * x, seconds, x * seconds)
            old = self._sums or (0.0,) * 5
            keep = 1 - self.smoothing
            self._sums = tuple(keep * a + b for a, b in zip(old, new))

    def model(self) -> Optional[Tuple[float, float]]:
        """Return (seconds per round, seconds per token per SM), or None before any round.

        Both values are non-negative, so a round's estimated time never rises when it gets
        more SMs.
        """
        if self._sums is None:
            return None
        n, sx, sxx, st, sxt = self._sums
        variance = n * sxx - sx * sx
        slope = (n * sxt - sx * st) / variance if variance > 1e-9 * n * sxx else 0.0
        if slope <= 0:  # all rounds had one size, or noise hid the trend: no fixed cost
            return 0.0, st / sx
        cost = (st - slope * sx) / n
        if cost < 0:
            return 0.0, sxt / sxx
        return cost, slope

    def seconds(self, prefill_sms: int, tokens: int) -> Optional[float]:
        """Estimate the seconds a round of `tokens` prompt tokens takes on `prefill_sms` SMs."""
        model = self.model()
        if model is None:
            return None
        cost, per_token = model
        return cost + per_token * tokens / prefill_sms


def _smooth(old: Optional[float], new: float, weight: float) -> float:
    return new if old is None else old + weight * (new - old)


class SmScheduler:
    """Give prefill the SM share that adds the least request latency per second.

    Each share's cost is judged from measurements of how it performed.

    Under steady load, prefill runs rounds back to back, because a joint forward runs
    whenever any engine in the expert-parallel group has prompts. So a share slows decode
    for as long as it is in use, not just for one round. Per second, share `p` costs this
    many request-seconds:

        D * (1 - r_min / r_p) + lambda * 1.5 * R_p(n) / (1 - rho_p)

    The first term is the decode slowdown. `D` requests are decoding. `r_p` is the decode
    step time beside rounds on `p` SMs, divided by the mean step time at the same batch
    size. `r_min` is the smallest `r_p` of all shares.

    The second term is the prompt wait. Prompts arrive at `lambda` per second. Each one
    waits for the round already running, half a round on average, and then for its own
    round. `R_p(n)` is the time of a round on `p` SMs over `n` tokens, the round's plus the
    queued prompt tokens. It is fitted per share as a fixed cost plus a cost per token.
    `rho_p` is the share's busy fraction: arriving tokens per second times its seconds per
    token. Waits grow as `rho_p` nears 1, and a share that cannot keep up has no bound on
    its cost. Both terms are in request-seconds.

    Exploration: all of these terms are measured, so every share is tried first. Rounds run
    on each share for `block` rounds, from the largest down, and then on the cheapest share.
    Every `period` rounds end with `block` rounds on a neighbouring share, alternately
    smaller and larger, to keep the estimates current. The schedule counts joint rounds,
    which every engine in an expert-parallel group sees the same way, so all engines survey
    and probe on the same rounds. `block` and `period` change how fast the estimates settle,
    not where they settle.

    While no decode request runs, prefill gets the whole GPU (the largest level).

    Args:
        total_sms: Number of SMs on the GPU.
        prefill_levels: SM counts prefill rounds can run on, including the whole GPU.
    """

    def __init__(
        self,
        total_sms: int,
        prefill_levels: Sequence[int],
        block: int = 8,
        period: int = 64,
        smoothing: float = 0.2,
    ):
        self.total_sms = total_sms
        self.prefill_levels = sorted(set(prefill_levels))
        self.partitions = [level for level in self.prefill_levels if level < total_sms]
        self.block = block
        self.period = period
        self.smoothing = smoothing
        self._rounds: Dict[int, RoundTimeModel] = {}
        self._mean_step: Dict[int, float] = {}  # batch bucket -> mean decode step seconds
        self._ratio: Dict[int, float] = {}  # prefill SMs (0: none) -> r_p
        self._joint_rounds = 0
        self._probe_up = False
        self._best = self.partitions[-1] if self.partitions else total_sms
        self._starts = []  # (seconds, prompts, tokens) of this engine's recent rounds
        self._round_sms = 0  # SMs of the joint forward running now (0: none)
        self._step_sms = 0  # SMs of the round beside the current decode step (0: none)
        self._last_step = None

    @staticmethod
    def _bucket(requests: int) -> int:
        """Round `requests` up to a power of two."""
        return 1 << (requests - 1).bit_length()

    # Engine events. Each step the engine calls `begin_step`, then possibly `round_finished`
    # and `round_sent`. It calls `round_started` whenever the executor reports a start, and
    # `pause` while no steps run.

    def begin_step(self, now: float, decode_requests: int) -> None:
        """Record that a decode step begins now, which ends the previous one."""
        if self._last_step is not None:
            self.observe_decode_step(
                decode_requests, now - self._last_step, self._step_sms or self._round_sms
            )
        self._last_step = now
        self._step_sms = self._round_sms

    def pause(self) -> None:
        """Record that no decode step runs until the next `begin_step`.

        The engine paused or stopped its worker, so the time until then is not a step's.
        """
        self._last_step = None

    def round_started(self, prefill_sms: int) -> None:
        """Record that the current round's joint forward started on `prefill_sms` SMs."""
        self._round_sms = prefill_sms

    def round_finished(self, tokens: int, seconds: float) -> None:
        """Record that the current round ended and its joint forward of `tokens` took `seconds`."""
        self.observe_round(self._round_sms, tokens, seconds)
        self._round_sms = self._step_sms = 0

    def round_sent(self, prefill_sms: int) -> None:
        """Record that a round with prompts starts beside this step, on `prefill_sms` SMs."""
        self._step_sms = prefill_sms

    def observe_round(self, prefill_sms, tokens, seconds):
        if tokens and seconds > 0 and prefill_sms:
            self._joint_rounds += 1
            model = self._rounds.setdefault(prefill_sms, RoundTimeModel(self.smoothing))
            model.observe(prefill_sms, tokens, seconds)

    def observe_decode_step(self, decode_requests, seconds, prefill_sms):
        if not decode_requests or seconds <= 0:
            return
        bucket = self._bucket(decode_requests)
        # Decode steps are far more frequent than rounds, so each one gets less weight.
        mean = _smooth(self._mean_step.get(bucket), seconds, self.smoothing / 8)
        self._mean_step[bucket] = mean
        level = prefill_sms if prefill_sms < self.total_sms else 0
        self._ratio[level] = _smooth(self._ratio.get(level), seconds / mean, self.smoothing / 8)

    def arrival_rate(self, now: float) -> Tuple[float, float]:
        """Return the prompts and prompt tokens per second this engine started rounds for.

        The rates are measured over the engine's recent rounds.
        """
        starts = self._starts
        if len(starts) < 2 or now <= starts[0][0]:
            return 0.0, 0.0
        span = now - starts[0][0]
        return (
            sum(prompts for _, prompts, _ in starts) / span,
            sum(tokens for _, _, tokens in starts) / span,
        )

    def rate_cost(self, prefill_sms: int, state: SmState) -> Optional[float]:
        """Return the request-seconds per second that a share of `prefill_sms` SMs costs.

        Returns None if the share is not measured yet.
        """
        model = self._rounds.get(prefill_sms)
        ratio = self._ratio.get(prefill_sms)
        if model is None or model.model() is None or ratio is None:
            return None
        best = min(self._ratio.values())
        decode = state.decode_requests * (1.0 - best / ratio)
        prompts_per_second, tokens_per_second = self.arrival_rate(state.now)
        # The share's busy fraction is arriving tokens times its seconds per token. The fixed
        # cost per round is left out: rounds batch whatever has arrived, so it does not limit
        # throughput.
        busy = tokens_per_second * model.model()[1] / prefill_sms
        if busy >= 1.0:
            return math.inf
        wait = 1.5 * model.seconds(prefill_sms, state.round_tokens + state.queued_tokens)
        return decode + prompts_per_second * wait / (1.0 - busy)

    def _scheduled(self) -> Optional[int]:
        """Return the share the survey or a probe sets for the next round, or None."""
        survey = self.block * len(self.partitions)
        rounds = self._joint_rounds
        if rounds < survey:
            return self.partitions[-1 - rounds // self.block]
        phase = (rounds - survey) % self.period
        if phase < self.period - self.block:
            return None
        index = self.partitions.index(self._best)
        if phase == self.period - self.block:
            self._probe_up = not self._probe_up
        step = 1 if self._probe_up else -1
        if not 0 <= index + step < len(self.partitions):
            step = -step
        if not 0 <= index + step < len(self.partitions):
            return None
        return self.partitions[index + step]

    def decide(self, state: SmState) -> int:
        """Return the number of prefill SMs for a round that starts now."""
        if not (state.decode_requests and state.round_tokens):
            return self.prefill_levels[-1]
        if not self.partitions:
            return self.total_sms
        self._starts.append((state.now, state.round_requests, state.round_tokens))
        del self._starts[: -self.period]
        costs = {level: self.rate_cost(level, state) for level in self.partitions}
        known = {level: cost for level, cost in costs.items() if cost is not None}
        if known:
            # If every measured share is saturated, the largest keeps the queue shortest.
            self._best = min(known, key=lambda level: (known[level], -level))
        scheduled = self._scheduled()
        return self._best if scheduled is None else scheduled
