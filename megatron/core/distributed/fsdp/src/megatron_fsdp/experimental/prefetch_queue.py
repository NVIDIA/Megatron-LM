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

"""Buffers allocated ahead of the consumer that uses them."""

from collections.abc import Callable, Iterable

import torch


class PrefetchQueue:
    """Keep up to `depth` buffers allocated ahead of their consumer.

    A key has at most one waiting buffer. Seeing that key again while its
    buffer is still waiting is a bug. `release` drops buffers still waiting.
    """

    def __init__(
        self, depth: int, keys: Iterable, *, allocate: Callable, stream: torch.cuda.Stream
    ) -> None:
        """Create a queue that keeps at most `depth` buffers waiting."""
        if depth < 0:
            raise ValueError(f"Prefetch depth must be non-negative, got {depth}.")
        if keys is None:
            raise ValueError("Keys must be provided.")
        self._depth = depth
        self._keys = iter(keys)
        self._allocate = allocate
        self._stream = stream
        self._ready = {}

    def prefetch(self) -> None:
        """Allocate until `depth` buffers are waiting or the sequence ends."""
        stream = self._stream
        with torch.cuda.stream(stream):
            while len(self._ready) < self._depth:
                key = next(self._keys, None)
                if key is None:
                    break
                if key in self._ready:
                    raise RuntimeError("A prefetch key already has a waiting buffer.")
                self._ready[key] = (self._allocate(key), stream.record_event())

    def take(self, key, consumer: torch.cuda.Stream):
        """Return the waiting buffer for `key` and allocate the next one."""
        value = self._ready.pop(key, None)
        if value is None:
            return None
        buffer, ready = value
        consumer.wait_event(ready)
        self.prefetch()
        return buffer

    def release(self) -> None:
        """Drop buffers still waiting and end the sequence."""
        if not self._ready:
            return
        with torch.cuda.stream(self._stream):
            self._ready.clear()
