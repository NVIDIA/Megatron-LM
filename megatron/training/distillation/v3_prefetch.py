# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Replay I/O lookahead using MSC's existing shared cache and download locks.

No second disk cache, node daemon, automatic policy selector, or shared decode
service. The budget bounds speculative cached bytes per reader; demand is never
blocked by that budget. MSC owns the machine-shared cache's total disk capacity.
"""

import os
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass


@dataclass
class _Request:
    future: Future
    size: int
    demanded: bool


class ReplayPrefetch:
    def __init__(self, storage, mode, workers=2, budget_bytes=None):
        if mode not in ("file", "progressive") or workers < 1:
            raise ValueError("Invalid Replay I/O prefetch mode or worker count")
        self.storage = storage
        self.mode = mode
        self.auto_budget = mode == "file" and budget_bytes is None
        self.budget = (
            ((8 << 30) if mode == "file" else (256 << 20)) if budget_bytes is None else budget_bytes
        )
        if self.budget <= 0:
            raise ValueError("Replay I/O budget must be positive")
        self.pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="kd-replay-io")
        self.lock = threading.RLock()
        self.parts = {}
        self.next_part = {}
        self.requests = {}
        self.reserved = 0
        self.closed = False
        self.chunk_bytes = None

    def plan(self, parts):
        """Register only the current and next published part of a writer stream."""
        with self.lock:
            for part in parts:
                old = self.parts.setdefault(part["path"], part["size"])
                if old != part["size"]:
                    raise ValueError("Replay part changed size")
            for first, second in zip(parts, parts[1:]):
                self.next_part[first["path"]] = second["path"]
            if self.auto_budget:
                # Each lane registers its current/next indexed parts. Account
                # for their union rather than assuming one writer per student.
                unit = 8 << 30
                needed = sum(self.parts.values())
                budget = max(unit, ((needed + unit - 1) // unit) * unit)
                if budget != self.budget:
                    self.budget = budget
                    print(f"Replay file I/O budget: {budget >> 20} MiB (automatic)", flush=True)

    def _drop(self, key):
        request = self.requests.pop(key, None)
        if request is not None:
            self.reserved -= request.size
            request.future.cancel()

    def _submit(self, key, size, fetch, demand=False):
        # Called under lock. Cancel queued speculation before queuing demand;
        # running downloads are bounded by workers and cannot be preempted.
        request = self.requests.get(key)
        if request is not None and (
            not demand or request.future.running() or request.future.done()
        ):
            request.demanded |= demand
            return request.future
        if (
            demand
            and request is not None
            and not request.future.running()
            and not request.future.done()
        ):
            self._drop(key)
            request = None
        if demand:
            for other, pending in list(self.requests.items()):
                if (
                    other != key
                    and not pending.demanded
                    and not pending.future.running()
                    and not pending.future.done()
                ):
                    self._drop(other)
        if request is not None:
            request.demanded |= demand
            return request.future
        if not demand and self.reserved + size > self.budget:
            return None
        if self.closed:
            raise RuntimeError("Replay prefetcher is closed")
        future = self.pool.submit(fetch)
        self.requests[key] = _Request(future, size, demand)
        self.reserved += size
        return future

    def _materialize(self, name):
        with self.storage.backend.open(self.storage.path(name), "rb", prefetch_file=True) as stream:
            return stream.resolve_filesystem_path()

    def _file(self, name, demand):
        return self._submit((name, None), self.parts[name], lambda: self._materialize(name), demand)

    def _warm(self, name, offset, size):
        from multistorageclient.types import Range

        client, path = self.storage._client(name)
        data = client.read(path, byte_range=Range(offset=offset, size=size))
        if len(data) != size:
            raise IOError("Short Replay cache-line prefetch")
        # Return no payload: MSC owns the cached bytes, not this future.

    def _chunk(self, name, index, demand):
        offset = index * self.chunk_bytes
        size = min(self.chunk_bytes, self.parts[name] - offset)
        return self._submit((name, index), size, lambda: self._warm(name, offset, size), demand)

    def open(self, name):
        if name not in self.parts:
            raise RuntimeError("Replay part was not registered")
        if self.mode == "progressive" and self.chunk_bytes is None:
            client, _ = self.storage._client(name)
            cache = client._cache_manager
            self.chunk_bytes = getattr(cache, "_cache_line_size", None)
            if not self.chunk_bytes or self.budget < self.chunk_bytes:
                raise ValueError(
                    "Progressive Replay requires an MSC chunk cache and at least one cache line of budget"
                )
        handle = _PartReader(self, name)
        if self.mode == "file":
            with self.lock:
                current = self._file(name, True)
                following = self.next_part.get(name)
                if following is not None:
                    self._file(following, False)
            # MSC may evict a completed speculative file before we open it.
            for attempt in range(2):
                path = current.result()
                try:
                    handle.fd = os.open(path, os.O_RDONLY)
                    if os.fstat(handle.fd).st_size != self.parts[name]:
                        os.close(handle.fd)
                        handle.fd = None
                        raise IOError("Cached Replay part has the wrong size")
                    break
                except FileNotFoundError:
                    with self.lock:
                        self._drop((name, None))
                        current = self._file(name, True)
            else:
                raise IOError("Replay part repeatedly evicted before opening")
            with self.lock:
                # New demand can cancel queued speculation from another lane.
                # Refill after demand completes so multi-writer readers retain
                # their next-file lookahead instead of waiting for a boundary.
                for following in dict.fromkeys(self.next_part.values()):
                    self._file(following, False)
        return handle

    def ready(self, name, offset, size):
        if offset < 0 or size < 0 or offset + size > self.parts[name]:
            raise ValueError("Replay read outside indexed part")
        if not size:
            return
        first, last = offset // self.chunk_bytes, (offset + size - 1) // self.chunk_bytes
        with self.lock:
            for key in list(self.requests):
                if key[0] == name and key[1] < first:
                    self._drop(key)
            required = [self._chunk(name, index, True) for index in range(first, last + 1)]
            following, index = name, last + 1
            seen = set()
            while self.reserved < self.budget:
                if index * self.chunk_bytes >= self.parts[following]:
                    following = self.next_part.get(following)
                    if following is None:
                        break
                    index = 0
                key = (following, index)
                if key in seen:
                    break
                seen.add(key)
                if self._chunk(following, index, False) is None:
                    break
                index += 1
                # Completed requests also reserve cached bytes until consumed.
        for future in required:
            future.result()

    def release(self, name):
        with self.lock:
            for key in list(self.requests):
                if key[0] == name:
                    self._drop(key)
            self.parts.pop(name, None)
            self.next_part.pop(name, None)

    def close(self):
        with self.lock:
            if self.closed:
                return
            self.closed = True
        self.pool.shutdown(wait=True, cancel_futures=True)
        self.requests.clear()
        self.reserved = 0
        self.parts.clear()
        self.next_part.clear()


class _PartReader:
    """A lane owns its descriptor; decoded blocks retain bytes, not this handle."""

    def __init__(self, owner, name):
        self.owner = owner
        self.name = name
        self.fd = None

    def read(self, offset, size):
        if self.fd is not None:
            data = os.pread(self.fd, size, offset)
        else:
            self.owner.ready(self.name, offset, size)
            data = self.owner.storage.read_range(self.name, offset, size)
        if len(data) != size:
            raise IOError("Short cached Replay read")
        return data

    def close(self):
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None
        self.owner.release(self.name)
