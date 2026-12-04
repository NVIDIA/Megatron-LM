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

"""Weak, phase-tagged execution sequences with a sequential cursor."""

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
    """Pack this module's reduce-scatter input. The weight-prefetch cursor skips these."""


class ExecutionEvent(NamedTuple):
    """A module action and its compute phase."""

    module: nn.Module
    phase: Phase
    kind: ExecutionEventKind = ExecutionEventKind.UNSHARD


class ExecutionOrder:
    """Store an execution trace whose cursor visits unshard events only.

    Gradient-pack events remain in the trace so reduce-scatter prefetch can scan
    them in order. Appending them does not change the unshard cursor.
    """

    def __init__(self, items: Iterable[ExecutionEvent] = ()) -> None:
        """Create a weak sequence, preserving every repeated occurrence."""
        self._items: list[tuple[ref[nn.Module], Phase, ExecutionEventKind]] = []
        self._position = 0
        for item in items:
            self.append(item)

    @property
    def position(self) -> int:
        """Index of the next unshard event to consume."""
        return self._position

    def append(self, item: ExecutionEvent) -> None:
        """Append an event without consuming it."""
        self._items.append((ref(item.module), item.phase, item.kind))

    def __iter__(self) -> Iterator[ExecutionEvent]:
        """Iterate over live occurrences without retaining their modules."""
        for index in range(len(self._items)):
            event = self._event_at(index)
            if event is not None:
                yield event

    def peek(self, offset: int = 0) -> ExecutionEvent | None:
        """Read an unshard event relative to the cursor without wrapping or advancing."""
        remaining = offset
        for index in range(self._position, len(self._items)):
            _, _, kind = self._items[index]
            if kind is not ExecutionEventKind.UNSHARD:
                continue
            if remaining == 0:
                return self._event_at(index)
            remaining -= 1
        return None

    def successors(self) -> Iterator[ExecutionEvent]:
        """Look ahead from the current unshard event without wrapping or advancing."""
        offset = 1
        while (event := self.peek(offset)) is not None:
            yield event
            offset += 1

    def advance(self) -> None:
        """Consume one unshard event and wrap to the first unshard event."""
        count = len(self._items)
        if count == 0:
            raise RuntimeError("Cannot advance an empty FSDP execution order.")
        index = self._position + 1
        if (
            self._position < count
            and self._items[self._position][2] is not ExecutionEventKind.UNSHARD
        ):
            index = self._position
        for _ in range(count):
            if index == count:
                index = 0
            if self._items[index][2] is ExecutionEventKind.UNSHARD:
                self._position = index
                return
            index += 1
        raise RuntimeError("Cannot advance an FSDP execution order with no unshard events.")

    def _event_at(self, index: int) -> ExecutionEvent | None:
        module_ref, phase, kind = self._items[index]
        module = module_ref()
        if module is None:
            return None
        return ExecutionEvent(module, phase, kind)
