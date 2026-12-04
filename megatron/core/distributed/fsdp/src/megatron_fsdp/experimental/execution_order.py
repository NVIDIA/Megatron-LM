# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Weak, phase-tagged execution sequences."""

from collections.abc import Iterable, Iterator
from enum import Enum, auto
from typing import NamedTuple
from weakref import ref

from torch import nn

from .phase import Phase


class ExecutionEventKind(Enum):
    """Weight prefetch and gradient-pack actions stored in one execution trace."""

    UNSHARD = auto()
    """Gather this module's parameters for the event's phase."""

    GRADIENT_PACK = auto()
    """Pack this module's reduce-scatter input. The unshard view skips these."""


class ExecutionEvent(NamedTuple):
    """A module action and its compute phase."""

    module: nn.Module
    phase: Phase
    kind: ExecutionEventKind = ExecutionEventKind.UNSHARD


class ExecutionOrderView:
    """Cursor over one kind of event in an execution order.

    The cursor counts only that kind, so appending other events does not move it.
    """

    def __init__(self, order: "ExecutionOrder", kind: ExecutionEventKind) -> None:
        """Read `kind` events from `order`."""
        self._order = order
        self._kind = kind
        self._position = 0

    @property
    def position(self) -> int:
        """Index of the next matching event to consume."""
        return self._position

    def peek(self, offset: int = 0) -> ExecutionEvent | None:
        """Read a matching event relative to the cursor without wrapping or advancing."""
        remaining = self._position + offset
        for index, (_, _, kind) in enumerate(self._order._items):
            if kind is not self._kind:
                continue
            if remaining == 0:
                return self._order._event_at(index)
            remaining -= 1
        return None

    def successors(self) -> Iterator[ExecutionEvent]:
        """Look ahead from the current event without wrapping or advancing."""
        offset = 1
        while (event := self.peek(offset)) is not None:
            yield event
            offset += 1

    def advance(self) -> None:
        """Consume one matching event and wrap to the first matching event."""
        count = sum(kind is self._kind for _, _, kind in self._order._items)
        if count == 0:
            if not self._order._items:
                raise RuntimeError("Cannot advance an empty FSDP execution order.")
            raise RuntimeError("Cannot advance an FSDP execution order with no unshard events.")
        self._position = (self._position + 1) % count


class ExecutionOrder:
    """Weak execution trace. Weight prefetch follows `unshard`."""

    def __init__(self, items: Iterable[ExecutionEvent] = ()) -> None:
        """Create a weak sequence, preserving every repeated occurrence."""
        self._items: list[tuple[ref[nn.Module], Phase, ExecutionEventKind]] = []
        self.unshard = ExecutionOrderView(self, ExecutionEventKind.UNSHARD)
        for item in items:
            self.append(item)

    def append(self, item: ExecutionEvent) -> None:
        """Append an event without moving the unshard cursor."""
        self._items.append((ref(item.module), item.phase, item.kind))

    def __iter__(self) -> Iterator[ExecutionEvent]:
        """Iterate over live events without retaining their modules."""
        for index in range(len(self._items)):
            event = self._event_at(index)
            if event is not None:
                yield event

    def _event_at(self, index: int) -> ExecutionEvent | None:
        module_ref, phase, kind = self._items[index]
        module = module_ref()
        if module is None:
            return None
        return ExecutionEvent(module, phase, kind)
