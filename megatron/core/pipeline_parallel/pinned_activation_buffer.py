# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Bounded pinned storage for fine-grained activation offloading."""

import ctypes
import logging
import math
import time
import weakref

import torch

from megatron.core.utils import log_single_rank

logger = logging.getLogger(__name__)


def _cuda_runtime():
    """Return the cuda-python runtime bindings."""
    try:
        import cuda.bindings.runtime as cuda_runtime  # type: ignore[import-untyped]
    except ImportError as error:
        raise RuntimeError("A fixed pinned activation buffer requires cuda-python") from error
    return cuda_runtime


def _free_host(address: int, device: int) -> None:
    """Free a cudaHostAlloc allocation with the allocating device current.

    Garbage collection may run this on any thread; selecting the device keeps the
    runtime from creating a context on another GPU.
    """
    cuda_runtime = _cuda_runtime()
    with torch.cuda.device(device):
        (error,) = cuda_runtime.cudaFreeHost(address)
    if error != cuda_runtime.cudaError_t.cudaSuccess:
        logger.warning("cudaFreeHost of the pinned activation buffer failed: %s", error)


class PinnedActivationBuffer:
    """Pack saved activations into one fixed, reusable pinned buffer.

    Within one eager epoch or one graph capture, a returned aligned slot may
    be reused before the last outstanding backup is consumed. A reader event
    orders its last H2D before the next D2H. Use only exact-size slots. At
    full drain, wait for all reader streams and repack from the epoch start.

    Captured addresses remain reserved for this object's lifetime: replay does
    not execute Python allocation/release bookkeeping. Each capture owns a
    separate range, reusable within that capture after its readers finish.
    Eager epochs use the remaining tail and cannot overwrite graph backups.

    Capacity may be any positive multiple of 256 bytes and is pinned at that size:
    the storage comes from cudaHostAlloc directly rather than from the PyTorch
    pinned host allocator, which would round the request up to the next power
    of two. Storage is allocated at construction and freed once this object and
    every view of it are gone. Captured graphs hold raw addresses, so keep this
    object alive while any graph that uses it can replay. Exhaustion raises an
    error; the buffer never grows.
    """

    ALIGNMENT = 256

    def __init__(self, capacity_bytes: int) -> None:
        if capacity_bytes < self.ALIGNMENT or capacity_bytes % self.ALIGNMENT:
            raise ValueError(
                "Pinned activation buffer capacity must be a positive multiple of 256 bytes"
            )
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Create the pinned activation buffer before CUDA graph capture")
        self.capacity_bytes = capacity_bytes
        self.peak_live_bytes = 0
        self.live_bytes = 0
        self._storage = self._allocate_storage(capacity_bytes)
        self._typed_storage: dict[torch.dtype, torch.Tensor] = {}
        self._offset = 0
        self.graph_reserved_bytes = 0
        self._capture_id: int | None = None
        self._capture_start = 0
        # Keep the allocated tensor identity alive until the actual release.
        # Each record holds the original byte interval and its capture owner.
        self._live: dict[int, tuple[torch.Tensor, int, int, int, int | None]] = {}
        self._slot_owner: int | None = None
        self._free_slots: dict[int, list[tuple[int, torch.cuda.Event]]] = {}
        self.recycled_allocations = 0
        self.recycled_bytes = 0
        self.reader_waits = 0
        self.high_water_bytes = 0
        self._reader_streams: dict[int, torch.cuda.Stream] = {}
        self._pending_events: list[torch.cuda.Event] = []
        self._captured_events: list[torch.cuda.Event] = []
        self._writers_waited: set[int] = set()

    def _allocate_storage(self, capacity_bytes: int) -> torch.Tensor:
        """Pin exactly ``capacity_bytes`` (rounded up to whole pages) with cudaHostAlloc.

        This is the same page-locked, mapped allocation the PyTorch pinned host
        allocator makes, without its power-of-two rounding. ``torch.frombuffer`` keeps
        the backing object alive while any view of the storage exists, so its finalizer
        frees the pages only after the last view is gone. The finalizer does not run at
        interpreter exit: cudaFreeHost synchronizes the device, and process exit
        releases the pages anyway.
        """
        cuda_runtime = _cuda_runtime()
        started = time.perf_counter()
        error, address = cuda_runtime.cudaHostAlloc(
            capacity_bytes, cuda_runtime.cudaHostAllocDefault
        )
        if error != cuda_runtime.cudaError_t.cudaSuccess:
            raise RuntimeError(
                f"cudaHostAlloc of {capacity_bytes} bytes for the pinned activation "
                f"buffer failed: {error}"
            )
        memory = (ctypes.c_uint8 * capacity_bytes).from_address(address)
        self._free = weakref.finalize(memory, _free_host, address, torch.cuda.current_device())
        self._free.atexit = False
        log_single_rank(
            logger,
            logging.INFO,
            f"Pinned {capacity_bytes / 2**30:.2f} GiB for the activation offload buffer in "
            f"{time.perf_counter() - started:.1f} s",
        )
        return torch.frombuffer(memory, dtype=torch.uint8)

    @staticmethod
    def _capture_for_stream(stream: torch.cuda.Stream) -> int | None:
        """Return a capture ID without synchronizing or probing completion."""
        if not torch.cuda.is_current_stream_capturing():
            return None
        runtime = _cuda_runtime()
        error, _, capture_id, *_ = runtime.cudaStreamGetCaptureInfo(stream.cuda_stream)
        if error != runtime.cudaError_t.cudaSuccess:
            raise RuntimeError(f"Cannot identify pinned buffer capture: {error}")
        return capture_id

    def allocate(
        self, shape: tuple, dtype: torch.dtype, *, stream: torch.cuda.Stream | None = None
    ) -> torch.Tensor:
        """Allocate a view whose first write uses the current stream.

        Pass the already-active stream to avoid rediscovering it for every tensor.
        This does not switch streams; the caller still enqueues the copy on it.
        """
        if stream is None:
            stream = torch.cuda.current_stream(torch.cuda.current_device())
        capture_id = self._capture_for_stream(stream)
        capturing = capture_id is not None
        epoch_start = self.graph_reserved_bytes
        if capturing:
            if capture_id != self._capture_id:
                self._capture_id = capture_id
                self._capture_start = max(epoch_start, self._offset if self._live else 0)
            epoch_start = self._capture_start
        if self._slot_owner != capture_id or not self._live:
            # A second graph or an eager writer cannot borrow a slot owned
            # by another capture, even when the request size is identical.
            self._free_slots.clear()
            self._slot_owner = capture_id
            self._writers_waited.clear()
        if not self._live:
            self._offset = epoch_start
        else:
            self._offset = max(self._offset, epoch_start)
        if stream.cuda_stream not in self._writers_waited:
            if capturing:
                # External event nodes retain CUDA handles, not Python owners.
                # Keep every captured wait/record handle alive with the buffer.
                self._captured_events.extend(self._pending_events)
            for event in self._pending_events:
                stream.wait_event(event)
            self._writers_waited.add(stream.cuda_stream)
        if any(dim < 0 for dim in shape):
            raise ValueError("Pinned activation buffer dimensions must be nonnegative")
        itemsize = dtype.itemsize
        nbytes = math.prod(shape) * itemsize
        aligned = ((nbytes + self.ALIGNMENT - 1) & -self.ALIGNMENT) or self.ALIGNMENT
        slots = self._free_slots.get(aligned)
        if not slots and self.capacity_bytes - self._offset < aligned:
            raise RuntimeError(
                "Pinned activation buffer budget exceeded: "
                f"request={aligned} bytes, capacity={self.capacity_bytes} bytes, "
                f"live={self.live_bytes} bytes, "
                f"graph_reserved={self.graph_reserved_bytes} bytes, "
                f"unused_tail={self.capacity_bytes - self._offset} bytes. "
                "Increase fine_grained_offloading_buffer_size_gib or reduce offloaded activations."
            )
        start = slots[-1][0] if slots else self._offset
        if start < epoch_start or start + aligned > self.capacity_bytes:
            raise RuntimeError("Pinned activation slot escaped its owning epoch")
        typed_storage = self._typed_storage.get(dtype)
        if typed_storage is None:
            typed_storage = self._storage.view(dtype)
            self._typed_storage[dtype] = typed_storage
        strides = [1] * len(shape)
        for axis in range(len(shape) - 2, -1, -1):
            strides[axis] = strides[axis + 1] * max(shape[axis + 1], 1)
        tensor = typed_storage.as_strided(shape, strides, start // itemsize)
        if slots:
            # The caller enqueues its D2H copy only after allocate returns.
            # During capture this internal event becomes a graph dependency.
            stream.wait_event(slots[-1][1])
            slots.pop()
            self.reader_waits += 1
            self.recycled_allocations += 1
            self.recycled_bytes += aligned
        else:
            self._offset += aligned
            self.high_water_bytes = max(self.high_water_bytes, self._offset)
        if capturing:
            self.graph_reserved_bytes = max(self.graph_reserved_bytes, self._offset)
        self._live[id(tensor)] = (tensor, nbytes, start, aligned, capture_id)
        self.live_bytes += nbytes
        self.peak_live_bytes = max(self.peak_live_bytes, self.live_bytes)
        return tensor

    def release(self, tensor: torch.Tensor, *, stream: torch.cuda.Stream | None = None) -> None:
        """Retire a backup after its final H2D read is enqueued on the active stream."""
        record = self._live.get(id(tensor))
        if record is None or record[0] is not tensor:
            raise ValueError("Foreign or already released pinned activation")
        _, nbytes, start, aligned, owner = record
        if stream is None:
            stream = torch.cuda.current_stream(torch.cuda.current_device())
        capture_id = self._capture_for_stream(stream)
        if capture_id is not None:
            # Even an eager backup can be read by a graph. From this point
            # its address belongs to the reserved prefix, including zero-sized
            # tensors whose slot still occupies one alignment unit.
            self.graph_reserved_bytes = max(self.graph_reserved_bytes, start + aligned)
            if capture_id != self._slot_owner:
                self._free_slots.clear()
        self._reader_streams[stream.cuda_stream] = stream
        if (
            len(self._live) > 1
            and owner == capture_id == self._slot_owner
            and (owner is not None or start >= self.graph_reserved_bytes)
        ):
            # Every read of the previous occupant is ordered before this
            # event. Sealing a slot must precede publishing it to writers.
            done = torch.cuda.Event()
            done.record(stream)
            self._free_slots.setdefault(aligned, []).append((start, done))
        self.live_bytes -= nbytes
        del self._live[id(tensor)]
        if not self._live:
            self._free_slots.clear()
            # Events protect reuse across streams and across iterations. External
            # events also remain observable after a captured graph is replayed.
            self._pending_events = []
            for reader in self._reader_streams.values():
                event = torch.cuda.Event(external=True)
                event.record(reader)
                self._pending_events.append(event)
                if torch.cuda.is_current_stream_capturing():
                    self._captured_events.append(event)
            self._reader_streams.clear()
