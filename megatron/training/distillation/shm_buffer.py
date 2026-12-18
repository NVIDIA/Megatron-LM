# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Full-interval shared memory handed to the existing async checkpoint worker.

Only segment names, sizes and a schema cross the multiprocessing queue. The
worker unlinks each segment after appending it to a compressed local Arrow file,
then uploads that file without materializing another full-flush bytes object.
"""

from __future__ import annotations

import json
import os
import tempfile
import time
import uuid
from multiprocessing.shared_memory import SharedMemory
from typing import Any, Callable

import pyarrow as pa

from .format.arrow import IncrementalFileWriter, merge_schemas


def _unlink(name: str) -> None:
    try:
        segment = SharedMemory(name=name)
    except FileNotFoundError:
        return
    try:
        segment.unlink()
    except FileNotFoundError:
        pass
    finally:
        segment.close()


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
    """Hold the current interval and earlier flushes in shared memory until the worker takes them.

    The async checkpoint worker handles one flush at a time: it compresses the flush into a
    local file, releasing its segments, then uploads that file. Appending blocks while two
    earlier flushes still wait in shared memory, or when ``max_bytes`` would be exceeded.
    """

    _WARN_SECONDS = 600

    def __init__(
        self,
        max_bytes: int,
        failure_event: Any = None,
        worker_alive: Callable[[], bool] | None = None,
    ) -> None:
        if max_bytes <= 0:
            raise ValueError("The offline KD shared-memory budget must be positive")
        self.max_bytes = max_bytes
        self.failure_event = failure_event
        self.worker_alive = worker_alive
        self.current: list[dict[str, Any]] = []
        self.current_bytes = 0
        # One {segment name: size} map per flush handed to the worker and not yet consumed.
        self.outstanding: list[dict[str, int]] = []
        self.schema = None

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

    def _reap(self) -> None:
        """Forget segments the worker has already consumed and unlinked."""
        for flush in self.outstanding:
            for name in [name for name in flush if not os.path.exists("/dev/shm/" + name)]:
                del flush[name]
        self.outstanding = [flush for flush in self.outstanding if flush]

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
            # As in stage_shared_file: release traceback frames holding Arrow views
            # before closing the shared mapping, while preserving the exception.
            error = caught.with_traceback(None)
        segment.close()
        if error is not None:
            segment.unlink()
            raise error from None
        self.current.append({"name": segment.name, "size": size})
        self.current_bytes += size
        self.schema = schema

    def take(self) -> dict | None:
        """Hand off descriptors; keep cleanup ownership until the worker consumes them."""
        if not self.current:
            return None
        descriptor = {"batches": self.current, "schema": self.schema.serialize().to_pybytes()}
        self.outstanding.append({part["name"]: part["size"] for part in self.current})
        self.current, self.current_bytes, self.schema = [], 0, None
        return descriptor

    def close(self) -> None:
        """Remove abandoned segments after async finalization or a failed run."""
        for name in self.owned:
            _unlink(name)
        self.current, self.current_bytes, self.outstanding = [], 0, []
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
                raise error from None
            segment.unlink()
        return {"local_path": path, "index": writer.finish()}
    except BaseException:
        writer.abort()
        print(f"Offline KD v3 retained incomplete staging file: {path}", flush=True)
        raise


def _append_segment(writer: IncrementalFileWriter, segment: SharedMemory, size: int) -> None:
    with pa.ipc.open_stream(pa.BufferReader(segment.buf[:size])) as reader:
        writer.append(reader.read_next_batch())
