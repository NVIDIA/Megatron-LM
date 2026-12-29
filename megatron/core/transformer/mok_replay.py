# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Per-checkpoint routing of expert weight gathers for the eager GLM loop."""

from contextlib import contextmanager
from contextvars import ContextVar

import torch

from megatron.core.transformer.forward_replay import in_forward_replay, routing_tape_active

_ACTIVE = ContextVar("loop_mok_checkpoint", default=None)


def _owner(weight):
    return getattr(weight, "_gtp_saved_weight_owner", weight)


@torch.no_grad()
def _prefetch_one(weight, previous):
    """Issue only into the verified recompute slot, without changing TE or backward state."""
    if not weight._verify_gathers():
        raise RuntimeError("Loop MoK replay requires eager GTP gather verification")
    if not weight._need_weight_prefetch:
        return False
    # A repeated or non-adjacent visit may alias the current consumer's buffer.
    # Skip the lookahead in that case. The next consumer will gather on demand.
    if previous is not None and (
        weight is previous
        or weight.chain_id != previous.chain_id
        or weight._double_buffer_parity() == previous._double_buffer_parity()
    ):
        return False
    if weight._recompute_prefetch_handle is not None or weight._recompute_already_drained:
        raise RuntimeError("Unconsumed GTP replay prefetch on Loop MoK entry")
    _, handle = weight._all_gather_weight(
        async_op=True, fwd=True, recompute=True, recompute_prev=previous
    )
    weight._recompute_prefetch_handle = handle
    return True


def _consume_one(weight, issued):
    if issued:
        # Native GTP waits on its completion event and verifies all expert tickets.
        # A stale ticket causes a synchronous gather before any weight is used.
        return weight._get_recompute_prefetched_weight()
    return weight._all_gather_weight_on_demand(True, recompute=True)


class MoKReplayPlan:
    """Capture ordered FC1/FC2 leaders per checkpoint, including repeated visits."""

    def __init__(self):
        self.pairs = []

    def _start(self):
        return tuple(_prefetch_one(w, None) for w in self.pairs[0])

    @contextmanager
    def visit(self):
        """Record an expert pair sequence or replay the same sequence during backward."""
        if not routing_tape_active():
            raise RuntimeError("MoK replay plan must be scoped to a Loop checkpoint")
        replay = in_forward_replay()
        if not replay:
            self.pairs.clear()
        self.cursor = 0
        self.pending = self._start() if replay and self.pairs else None
        token = _ACTIVE.set((self, replay))
        try:
            yield
            if replay and self.cursor != len(self.pairs):
                raise RuntimeError("Missing routed FFN during Loop checkpoint replay")
        finally:
            _ACTIVE.reset(token)

    def consume(self, pair):
        """Wait for both current expert projections before prefetching the next pair."""
        if self.cursor >= len(self.pairs) or any(
            a is not b for a, b in zip(self.pairs[self.cursor], pair)
        ):
            raise RuntimeError("Routed FFN order changed within a Loop checkpoint")
        # Wait for both current weights before issuing either next gather.
        full = tuple(_consume_one(w, issued) for w, issued in zip(pair, self.pending))
        self.cursor += 1
        if self.cursor < len(self.pairs):
            self.pending = tuple(
                _prefetch_one(w, prev) for w, prev in zip(self.pairs[self.cursor], pair)
            )
        else:
            self.pending = None
        return full


def materialize_mok_replay(fc1, fc2):
    """Return None on the original forward and outside opted-in Loop blocks."""
    active = _ACTIVE.get()
    if active is None:
        return None
    plan, replay = active
    pair = (_owner(fc1), _owner(fc2))
    if not replay:
        plan.pairs.append(pair)
        return None
    return plan.consume(pair)
