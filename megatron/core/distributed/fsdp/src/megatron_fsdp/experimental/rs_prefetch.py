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

"""Prefetch packed gradient inputs on the inner reduction stream."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterator
from typing import TYPE_CHECKING
from weakref import ReferenceType, WeakKeyDictionary, ref

import torch

if TYPE_CHECKING:
    from torch import nn

    from .dbuffer import DBuffer
    from .parameter_group import FsdpParameterGroup


class ReduceScatterPrefetch:
    """Replay a bounded window of the gradient reduction order for each backward root."""

    def __init__(self, window: int, stream: torch.cuda.Stream) -> None:
        self.window = window
        self.stream = stream
        self._orders: WeakKeyDictionary[nn.Module, list[ReferenceType[FsdpParameterGroup]]] = (
            WeakKeyDictionary()
        )
        self._root: nn.Module | None = None
        self._recording: list[ReferenceType[FsdpParameterGroup]] | None = None
        self._remaining: Iterator[ReferenceType[FsdpParameterGroup]] | None = None
        self._pending: deque[
            tuple[ReferenceType[FsdpParameterGroup], DBuffer, torch.cuda.Event]
        ] = deque()

    def begin(self, root: nn.Module) -> None:
        """Record the first backward for this root or prepare its first window."""
        if self._root is not None:
            return
        self._root = root
        order = self._orders.get(root)
        if order is None:
            self._recording = []
        elif order:
            self._remaining = iter(order)
            self.replenish()

    def take(self, group: FsdpParameterGroup) -> tuple[DBuffer, torch.cuda.Event] | None:
        """Consume the next input or fall back to demand allocation."""
        if self._recording is not None:
            self._recording.append(ref(group))
        if self._pending:
            expected, buffer, ready = self._pending[0]
            if expected() is group:
                self._pending.popleft()
                return buffer, ready
            # The actual reductions determine ordering. Discard speculation for
            # the rest of this backward if a different group arrives.
            self._discard_pending()
        return None

    def replenish(self) -> None:
        """Prepare new inputs after submitting the previous reduction."""
        if self._remaining is None:
            return
        while len(self._pending) < self.window:
            group_ref = next(self._remaining, None)
            if group_ref is None:
                self._remaining = None
                break
            group = group_ref()
            if group is not None:
                with torch.cuda.stream(self.stream):
                    buffer = group.allocate_partial_grad_buffer()
                    self._pending.append((group_ref, buffer, self.stream.record_event()))

    def finish(self) -> None:
        """Save the warmup order and discard inputs for groups that never ran."""
        if self._recording is not None:
            assert self._root is not None
            self._orders[self._root] = self._recording
            self._recording = None
        self._discard_pending()
        self._root = None

    def _discard_pending(self) -> None:
        self._remaining = None
        self._pending.clear()
