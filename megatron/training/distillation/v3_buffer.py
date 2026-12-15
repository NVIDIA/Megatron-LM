# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Full-interval shared memory handed to the existing async checkpoint worker.

Only segment names, sizes and a schema cross the multiprocessing queue. The
worker unlinks each segment after appending it to a compressed local Arrow file,
then uploads that file without materializing another full-flush bytes object.
"""

from __future__ import annotations

import atexit
import json
import os
import tempfile
import time
import uuid
import weakref
from multiprocessing.shared_memory import SharedMemory
from typing import Any, Callable

import pyarrow as pa

from .format.arrow import IncrementalFileWriter, merge_schemas

_LOCAL_TRACKED: set[str] = set()


def _unregister_tracked(name: str) -> None:
    """Drop a segment unlinked by another process from this process's resource tracker."""
    try:
        from multiprocessing import resource_tracker

        resource_tracker.unregister("/" + name.lstrip("/"), "shared_memory")
    except Exception:
        pass


def _unlink(name: str) -> None:
    try:
        segment = SharedMemory(name=name)
    except FileNotFoundError:
        if name in _LOCAL_TRACKED:
            _LOCAL_TRACKED.discard(name)
            _unregister_tracked(name)
        return
    try:
        segment.unlink()
    except FileNotFoundError:
        _unregister_tracked(name)
    finally:
        _LOCAL_TRACKED.discard(name)
        segment.close()


def _close_buffer_ref(ref: weakref.ReferenceType[SharedFlushBuffer], owner_pid: int) -> None:
    if os.getpid() != owner_pid:
        return
    buffer = ref()
    if buffer is not None:
        buffer.close()


def shared_memory_budget(local_writers: int) -> int:
    """Return one writer's share of 80% of the currently free /dev/shm space.

    Call before any writer on the node allocates, so every writer sees the same space.
    """
    stats = os.statvfs("/dev/shm")
    available = stats.f_bavail * stats.f_frsize
    budget = available * 4 // (5 * max(1, local_writers))
    if budget <= 0:
        raise ValueError(
            f"Offline KD V3 dumps need free /dev/shm space; {available} bytes are available"
        )
    return budget


class SharedFlushBuffer:
    """Hold the current interval and at most one earlier flush in flight.

    The earlier flush is the one the async checkpoint worker is still compressing and
    uploading. ``max_bytes`` caps their combined shared-memory size in case a single flush
    is large.
    """

    _WARN_SECONDS = 600

    def __init__(
        self,
        max_bytes: int,
        failure_event: Any = None,
        worker_alive: Callable[[], bool] | None = None,
        flush_done: Callable[[str], bool] | None = None,
    ) -> None:
        if max_bytes <= 0:
            raise ValueError("The offline KD shared-memory budget must be positive")
        self.max_bytes = max_bytes
        self.failure_event = failure_event
        self.worker_alive = worker_alive
        self.flush_done = flush_done
        self.current: list[dict[str, Any]] = []
        self.current_bytes = 0
        # One {segment name: size} map per flush handed to the worker and not yet complete.
        self.outstanding: list[dict[str, int]] = []
        self._outstanding_keys: list[str | None] = []
        self._completed: set[str] = set()
        self.schema = None
        owner_pid = os.getpid()
        ref = weakref.ref(self)
        self._atexit_close = lambda: _close_buffer_ref(ref, owner_pid)
        atexit.register(self._atexit_close)

    @property
    def owned(self) -> dict[str, int]:
        """Segments this writer must remove if the worker never consumes them."""
        owned = {part["name"]: part["size"] for part in self.current}
        for flush in self.outstanding:
            owned.update(flush)
        return owned

    @property
    def held_bytes(self) -> int:
        return self.current_bytes + sum(sum(flush.values()) for flush in self.outstanding)

    def mark_completed(self, key: str) -> None:
        """Record that ``key``'s upload was confirmed by the finalizer."""
        self._completed.add(key)
        self._reap()

    def _is_completed(self, key: str | None) -> bool:
        if key is None:
            return True
        if key in self._completed:
            return True
        return self.flush_done is not None and self.flush_done(key)

    def _reap(self) -> None:
        """Forget segments the worker has unlinked and flushes whose upload completed."""
        kept_flushes: list[dict[str, int]] = []
        kept_keys: list[str | None] = []
        for flush, key in zip(self.outstanding, self._outstanding_keys):
            for name in [name for name in flush if not os.path.exists("/dev/shm/" + name)]:
                del flush[name]
                if name in _LOCAL_TRACKED:
                    _LOCAL_TRACKED.discard(name)
                    _unregister_tracked(name)
            if not flush and self._is_completed(key):
                if key is not None:
                    self._completed.discard(key)
                continue
            kept_flushes.append(flush)
            kept_keys.append(key)
        self.outstanding = kept_flushes
        self._outstanding_keys = kept_keys

    def _must_wait(self, size: int) -> bool:
        return len(self.outstanding) > 1 or self.held_bytes + size > self.max_bytes

    def _wait_for_worker(self, size: int) -> None:
        """Block until the worker releases enough space, failing if it cannot."""
        started = last_warning = time.monotonic()
        while True:
            self._reap()
            if not self._must_wait(size):
                return
            if self.failure_event is not None and self.failure_event.is_set():
                raise RuntimeError("Offline KD shared-buffer writer failed")
            if self.worker_alive is not None and not self.worker_alive():
                raise RuntimeError(
                    "The async checkpoint worker exited before releasing offline KD shared memory"
                )
            now = time.monotonic()
            if now - last_warning >= self._WARN_SECONDS:
                last_warning = now
                print(
                    f"WARNING: offline KD teacher has waited {now - started:.0f}s for the async "
                    "checkpoint worker to upload earlier flushes",
                    flush=True,
                )
            # Uploads can legitimately take longer than the interval. Bound RAM,
            # rather than rejecting a healthy worker because of an arbitrary timeout.
            time.sleep(0.1)

    def append(self, batch: pa.RecordBatch) -> None:
        """Copy one committed iteration directly into an uncompressed IPC segment."""
        if not batch.num_rows:
            return
        schema = batch.schema if self.schema is None else merge_schemas(self.schema, batch.schema)
        size_sink = pa.MockOutputStream()
        with pa.ipc.new_stream(size_sink, batch.schema) as stream:
            stream.write_batch(batch)
        size = size_sink.size()
        if self.current_bytes + size > self.max_bytes:
            raise MemoryError(
                "The current offline KD flush exceeds this writer's share of /dev/shm; "
                "shorten --save-interval or give the job more shared memory"
            )
        if self._must_wait(size):
            self._wait_for_worker(size)
        segment = SharedMemory(create=True, size=size, name="offline_kd_" + uuid.uuid4().hex)
        error = None
        try:
            sink = pa.FixedSizeBufferWriter(pa.py_buffer(segment.buf))
            stream = None
            try:
                with pa.ipc.new_stream(sink, batch.schema) as stream:
                    stream.write_batch(batch)
            finally:
                sink.close()
                del stream, sink
        except BaseException as caught:
            # Tracebacks can retain Arrow views onto segment.buf; release those frames
            # before closing the shared mapping, while preserving the original exception.
            error = caught.with_traceback(None)
        segment.close()
        if error is not None:
            segment.unlink()
            raise error from None
        _LOCAL_TRACKED.add(segment.name)
        self.current.append({"name": segment.name, "size": size})
        self.current_bytes += size
        self.schema = schema

    def take(self, *, key: str | None = None) -> dict | None:
        """Hand off descriptors; keep cleanup ownership until the worker consumes them."""
        self._reap()
        if not self.current:
            return None
        descriptor = {"batches": self.current, "schema": self.schema.serialize().to_pybytes()}
        self.outstanding.append({part["name"]: part["size"] for part in self.current})
        self._outstanding_keys.append(key)
        self.current, self.current_bytes, self.schema = [], 0, None
        return descriptor

    def close(self) -> None:
        """Remove abandoned segments after async finalization or a failed run."""
        atexit.unregister(self._atexit_close)
        for name in self.owned:
            _unlink(name)
        self.current, self.current_bytes, self.outstanding = [], 0, []
        self._outstanding_keys.clear()
        self._completed.clear()
        self.schema = None


def stage_shared_file(descriptor: dict, metadata: bytes | str) -> dict:
    """Compress in the existing async worker, freeing input segments as it proceeds."""
    schema = pa.ipc.read_schema(pa.BufferReader(descriptor["schema"]))
    with tempfile.NamedTemporaryFile(
        prefix="offline-kd-v3-", suffix=".arrow", delete=False
    ) as file:
        path = file.name
    writer = IncrementalFileWriter(path, json.loads(metadata), schema)
    try:
        for part in descriptor["batches"]:
            segment = SharedMemory(name=part["name"])
            error = None
            try:
                _append_segment(writer, segment, part["size"])
            except BaseException as caught:
                # Tracebacks can retain Arrow views; release those frames before
                # closing their shared mapping, while preserving the exception.
                error = caught.with_traceback(None)
            segment.close()
            if error is not None:
                # In the worker process, drop the segment from its resource tracker while
                # leaving /dev/shm intact for the owner's close() to remove.
                if part["name"] not in _LOCAL_TRACKED:
                    _unregister_tracked(part["name"])
                raise error from None
            segment.unlink()
            _LOCAL_TRACKED.discard(part["name"])
        return {"local_path": path, "index": writer.finish()}
    except BaseException:
        writer.abort()
        print(f"Offline KD v3 retained incomplete staging file: {path}", flush=True)
        raise


def _append_segment(writer: IncrementalFileWriter, segment: SharedMemory, size: int) -> None:
    with pa.ipc.open_stream(pa.BufferReader(segment.buf[:size])) as reader:
        writer.append(reader.read_next_batch())
