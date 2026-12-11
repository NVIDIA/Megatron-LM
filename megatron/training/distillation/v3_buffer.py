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
from typing import Any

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


class SharedFlushBuffer:
    """Bound current and outstanding flush data by a per-writer byte budget."""

    def __init__(self, max_bytes: int | None = None, failure_event: Any = None) -> None:
        available = os.statvfs("/dev/shm")
        available_bytes = available.f_bavail * available.f_frsize
        local_size = int(
            os.environ.get("LOCAL_WORLD_SIZE", os.environ.get("SLURM_NTASKS_PER_NODE", "1")).split(
                "("
            )[0]
        )
        self.max_bytes = available_bytes * 4 // (5 * local_size) if max_bytes is None else max_bytes
        if self.max_bytes <= 0 or self.max_bytes * local_size > available_bytes:
            raise ValueError(
                f"V3 shared-memory budget {self.max_bytes} bytes/writer does not fit "
                f"{available_bytes} available /dev/shm bytes across {local_size} local processes"
            )
        self.failure_event = failure_event
        self.current: list[dict[str, Any]] = []
        self.owned: dict[str, int] = {}
        self.current_bytes = self.held_bytes = 0
        self.schema = None

    def _reap(self) -> None:
        for name, size in list(self.owned.items()):
            if not os.path.exists("/dev/shm/" + name):
                self.held_bytes -= size
                del self.owned[name]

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
                "The current offline KD flush exceeds its shared-memory budget; increase "
                "--logits-save-shared-memory-gb or shorten --save-interval"
            )
        while self.held_bytes + size > self.max_bytes:
            self._reap()
            if self.held_bytes + size <= self.max_bytes:
                break
            if self.failure_event is not None and self.failure_event.is_set():
                raise RuntimeError("Offline KD shared-buffer writer failed")
            # Uploads can legitimately take longer than the interval. Bound RAM,
            # rather than rejecting a healthy worker because of an arbitrary timeout.
            time.sleep(0.1)
        segment = SharedMemory(create=True, size=size, name="offline_kd_" + uuid.uuid4().hex)
        try:
            sink = pa.FixedSizeBufferWriter(pa.py_buffer(segment.buf))
            try:
                with pa.ipc.new_stream(sink, batch.schema) as stream:
                    stream.write_batch(batch)
            finally:
                sink.close()
                del stream, sink
        except BaseException:
            segment.unlink()
            raise
        finally:
            segment.close()
        self.current.append({"name": segment.name, "size": size})
        self.owned[segment.name] = size
        self.current_bytes += size
        self.held_bytes += size
        self.schema = schema

    def take(self) -> dict | None:
        """Hand off descriptors; keep cleanup ownership until the worker consumes them."""
        if not self.current:
            return None
        descriptor = {"batches": self.current, "schema": self.schema.serialize().to_pybytes()}
        self.current, self.current_bytes, self.schema = [], 0, None
        return descriptor

    def close(self) -> None:
        """Remove abandoned segments after async finalization or a failed run."""
        for name in self.owned:
            _unlink(name)
        self.owned.clear()
        self.current.clear()
        self.current_bytes = self.held_bytes = 0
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
