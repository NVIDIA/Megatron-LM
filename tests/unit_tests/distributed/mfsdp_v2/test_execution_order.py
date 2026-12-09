# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Coverage for one cursor over registration or recorded execution sequences."""

import gc
from weakref import ref

import pytest
from torch import nn

from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental.execution_order import (
    ExecutionEvent,
    ExecutionOrder,
)


def test_cursor_wraps_across_phases():
    """One cursor follows the complete trace, including adjacent repeated calls."""
    first, second = nn.Module(), nn.Module()
    events = [
        ExecutionEvent(first, ExecutionEvent.Kind.PRE_FORWARD),
        ExecutionEvent(first, ExecutionEvent.Kind.PRE_FORWARD),
        ExecutionEvent(second, ExecutionEvent.Kind.PRE_FORWARD),
        ExecutionEvent(first, ExecutionEvent.Kind.PRE_BACKWARD),
        ExecutionEvent(second, ExecutionEvent.Kind.PRE_BACKWARD),
        ExecutionEvent(second, ExecutionEvent.Kind.POST_ACCUMULATE_GRAD),
        ExecutionEvent(first, ExecutionEvent.Kind.PRE_BACKWARD),
        ExecutionEvent(first, ExecutionEvent.Kind.POST_ACCUMULATE_GRAD),
    ]
    order = ExecutionOrder(events)
    # The second pass wraps when its first event arrives.
    for _ in range(2):
        for index, event in enumerate(events):
            order.consume(event)
            # The last event has no successors, so the end of a matching schedule
            # never prefetches the start of the next one.
            assert list(order.successors()) == events[index + 1 :]


def test_rewind_restarts_a_partial_pass():
    """A shorter schedule stops mid-trace, and the next one starts from the first event."""
    first, second = nn.Module(), nn.Module()
    events = [
        ExecutionEvent(first, ExecutionEvent.Kind.PRE_FORWARD),
        ExecutionEvent(second, ExecutionEvent.Kind.PRE_FORWARD),
    ]
    order = ExecutionOrder(events)
    order.consume(events[0])
    order.rewind()
    assert list(order.successors()) == events
    order.consume(events[0])


def test_consume_rejects_divergent_event():
    """A hook that does not match the trace fails without moving the cursor."""
    first, second = nn.Module(), nn.Module()
    expected = ExecutionEvent(first, ExecutionEvent.Kind.PRE_FORWARD)
    order = ExecutionOrder([expected])
    with pytest.raises(RuntimeError, match="diverged"):
        order.consume(ExecutionEvent(second, ExecutionEvent.Kind.PRE_FORWARD))
    with pytest.raises(RuntimeError, match="diverged"):
        order.consume(ExecutionEvent(first, ExecutionEvent.Kind.PRE_BACKWARD))
    order.consume(expected)


def test_empty_order_can_be_populated():
    """Recording does not move the cursor, so replay starts at the first event."""
    order = ExecutionOrder()
    event = ExecutionEvent(nn.Module(), ExecutionEvent.Kind.PRE_FORWARD)
    with pytest.raises(RuntimeError, match="diverged"):
        order.consume(event)
    order.append(event)
    assert list(order.successors()) == [event]
    for _ in range(2):
        order.consume(event)
        assert list(order.successors()) == []


def test_order_does_not_keep_modules_alive():
    """The sequence holds weak references and iteration skips dead modules."""
    first, second = nn.Module(), nn.Module()
    order = ExecutionOrder(
        [
            ExecutionEvent(first, ExecutionEvent.Kind.PRE_FORWARD),
            ExecutionEvent(second, ExecutionEvent.Kind.PRE_FORWARD),
        ]
    )
    second_ref = ref(second)
    del second
    gc.collect()
    assert second_ref() is None
    assert list(order) == [ExecutionEvent(first, ExecutionEvent.Kind.PRE_FORWARD)]
    order.consume(ExecutionEvent(first, ExecutionEvent.Kind.PRE_FORWARD))
    assert list(order.successors()) == []
