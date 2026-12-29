# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Selective regions of the original, retained part of a fixed GLM decoder visit."""

from contextlib import contextmanager, nullcontext
from contextvars import ContextVar

_LIVE = ContextVar("loop_ring_live_modules", default=None)


def is_live():
    """Whether the current call belongs to a retained range with an active policy."""
    if _LIVE.get() is None:
        return False
    from megatron.core.transformer.forward_replay import in_forward_replay, routing_tape_active

    return not (routing_tape_active() or in_forward_replay())


def requested(module):
    """Look up a per-visit request without mutating a tied layer's configuration."""
    modules = _LIVE.get()
    return modules is not None and module in modules and is_live()


def dp_ranges(config, lap, start, end):
    """Yield disjoint sublayer spans and whether they replay as whole blocks."""
    keep = config.loop_dp_live_tail_blocks[lap]
    split = end - 2 * keep
    if not (start <= split <= end) or (start | end) % 2:
        raise ValueError("Retention must select complete DSA and FFN pairs in one visit")
    if start < split:
        yield start, split, True
    if split < end:
        yield split, end, False


@contextmanager
def live_range(config, expected_visits):
    """Scope both inner checkpoints and backward KV registration to this range."""
    modules = getattr(config, "loop_ring_live_recompute_modules", None)
    rebuild = getattr(config, "loop_kv_rebuild_mode", "none") != "none"
    if not modules and not rebuild:
        yield
        return

    from megatron.core.transformer.forward_replay import in_forward_replay, routing_tape_active

    if (
        _LIVE.get() is not None
        or routing_tape_active()
        or in_forward_replay()
        or expected_visits <= 0
    ):
        raise RuntimeError("Expected one nonempty retained range outside checkpoint replay")
    kv_scope = nullcontext()
    if rebuild:
        from megatron.core.transformer.experimental_attention_variant.dsa_kv_prefetch import (
            live_kv_range,
        )

        kv_scope = live_kv_range(config, expected_visits=expected_visits)

    token = _LIVE.set(frozenset(modules or ()))
    try:
        with kv_scope:
            yield
    finally:
        _LIVE.reset(token)
