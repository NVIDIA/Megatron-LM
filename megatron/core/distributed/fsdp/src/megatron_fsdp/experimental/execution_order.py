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

"""Weak hook trace with one sequential cursor."""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from enum import Enum, auto
from weakref import ref

from torch import nn


@dataclass(frozen=True, slots=True)
class ExecutionEvent:
    """One recorded hook on a module."""

    class Kind(Enum):
        """Hooks recorded on one execution trace."""

        PRE_FORWARD = auto()
        """This module is about to run forward."""

        PRE_BACKWARD = auto()
        """This module is about to run backward."""

        POST_ACCUMULATE_GRAD = auto()
        """This module has accumulated its parameter gradients."""

    module: nn.Module
    kind: Kind


class ExecutionOrder:
    """Store one execution trace with one sequential cursor."""

    def __init__(self, items: Iterable[ExecutionEvent] = ()) -> None:
        """Create a weak sequence, preserving every repeated occurrence."""
        self._items: list[tuple[ref[nn.Module], ExecutionEvent.Kind]] = []
        self._weight_releases: dict[int, list[ref[nn.Module]]] = {}
        self._position = 0
        for item in items:
            self.append(item)

    @property
    def position(self) -> int:
        """Number of events consumed since the cursor last returned to the start."""
        return self._position

    def append(self, item: ExecutionEvent) -> None:
        """Append a hook without consuming it."""
        self._items.append((ref(item.module), item.kind))

    def record_weight_release(self, module: nn.Module) -> None:
        """Mark the end of a gather lifetime without adding a hook to replay."""
        self._weight_releases.setdefault(len(self._items) - 1, []).append(ref(module))

    def released_after(self, index: int) -> Iterator[nn.Module]:
        """Yield weights released between this hook and the next one."""
        for entry in self._weight_releases.get(index, ()):
            if (module := entry()) is not None:
                yield module

    def __iter__(self) -> Iterator[ExecutionEvent]:
        """Iterate over live occurrences without retaining their modules."""
        for module_ref, kind in self._items:
            module = module_ref()
            if module is not None:
                yield ExecutionEvent(module, kind)

    def consume(self, event: ExecutionEvent) -> None:
        """Check that ``event`` comes next in the trace and move the cursor past it.

        After the last event the cursor stays at the end, so ``remaining()`` is empty
        and nothing past the trace is prefetched. The cursor wraps to the first event
        only when another event arrives, as in a schedule with more microbatches than
        the recorded one.
        """
        if self._position == len(self._items):
            self._position = 0
        expected = self._event_at(self._position)
        if expected != event:
            raise RuntimeError(
                "FSDP module calls diverged from the expected execution order "
                f"at position {self._position}: expected {expected}, got {event}."
            )
        self._position += 1

    def remaining(self) -> Iterator[ExecutionEvent]:
        """Yield the events not yet consumed, up to the end of the trace without wrapping."""
        index = self._position
        while (event := self._event_at(index)) is not None:
            yield event
            index += 1

    def _event_at(self, index: int) -> ExecutionEvent | None:
        """Return the live event at ``index``, or None past the end of the trace."""
        if not 0 <= index < len(self._items):
            return None
        module_ref, kind = self._items[index]
        module = module_ref()
        return None if module is None else ExecutionEvent(module, kind)

    def rewind(self) -> None:
        """Move the cursor back to the first event."""
        self._position = 0
