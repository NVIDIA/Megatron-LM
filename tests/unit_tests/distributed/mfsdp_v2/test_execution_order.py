# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Coverage for one cursor over registration or recorded execution sequences."""

import gc
from weakref import ref

import pytest
from torch import nn

from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental.execution_order import (
    ExecutionEvent,
    ExecutionEventKind,
    ExecutionOrder,
)
from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental.phase import Phase


def test_cursor_wraps_across_phases():
    """One cursor follows the complete trace, including adjacent repeated calls."""
    first, second = nn.Module(), nn.Module()
    events = [
        ExecutionEvent(first, Phase.FORWARD),
        ExecutionEvent(first, Phase.FORWARD),
        ExecutionEvent(second, Phase.FORWARD),
        ExecutionEvent(first, Phase.BACKWARD),
        ExecutionEvent(second, Phase.BACKWARD),
        ExecutionEvent(first, Phase.BACKWARD),
    ]
    order = ExecutionOrder(events).unshard
    for _ in range(2):
        for index, event in enumerate(events):
            assert order.peek() == event
            assert list(order.successors()) == events[index + 1 :]
            order.advance()
        assert order.position == 0


def test_cursor_skips_gradient_packs():
    """Pack events stay in the trace and out of the unshard cursor, including later appends."""
    first, second = nn.Module(), nn.Module()
    unshards = [
        ExecutionEvent(first, Phase.FORWARD),
        ExecutionEvent(second, Phase.BACKWARD),
    ]
    packs = [
        ExecutionEvent(first, Phase.BACKWARD, ExecutionEventKind.GRADIENT_PACK),
        ExecutionEvent(second, Phase.BACKWARD, ExecutionEventKind.GRADIENT_PACK),
    ]
    order = ExecutionOrder([unshards[0], packs[0], unshards[1]])
    order.append(packs[1])
    unshard = order.unshard
    for index, event in enumerate(unshards):
        assert unshard.peek() == event
        assert list(unshard.successors()) == unshards[index + 1 :]
        unshard.advance()
    assert unshard.position == 0
    assert [event for event in order if event.kind is ExecutionEventKind.GRADIENT_PACK] == packs


def test_empty_order_can_be_populated():
    """Recording does not move the cursor, so replay starts at the first event."""
    order = ExecutionOrder()
    assert order.unshard.peek() is None
    with pytest.raises(RuntimeError, match="empty"):
        order.unshard.advance()
    event = ExecutionEvent(nn.Module(), Phase.FORWARD)
    order.append(event)
    assert order.unshard.peek() == event
    assert list(order.unshard.successors()) == []
    order.unshard.advance()
    assert order.unshard.position == 0
    assert order.unshard.peek() == event


def test_order_does_not_keep_modules_alive():
    """The sequence holds weak references and iteration skips dead modules."""
    first, second = nn.Module(), nn.Module()
    order = ExecutionOrder(
        [ExecutionEvent(first, Phase.FORWARD), ExecutionEvent(second, Phase.FORWARD)]
    )
    second_ref = ref(second)
    del second
    gc.collect()
    assert second_ref() is None
    assert list(order) == [ExecutionEvent(first, Phase.FORWARD)]
    assert list(order.unshard.successors()) == []
