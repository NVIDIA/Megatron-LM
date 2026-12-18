# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Lazy-initialized symmetric memory manager for inference.

Provides a registry of SymmetricMemoryBuffer instances keyed by a
user-supplied identifier (e.g. "tp", "ep").  Buffers are created on first
access so that callers never need to worry about initialization ordering
relative to the inference context.
"""

from __future__ import annotations

import operator
from functools import reduce
from typing import Optional

import torch

from megatron.core.inference.thread_state import ThreadScopedMeta

try:
    import torch.distributed._symmetric_memory as symm_mem

    HAVE_TORCH_SYMM_MEM = True
except ImportError:
    HAVE_TORCH_SYMM_MEM = False

try:
    import triton  # pylint: disable=unused-import

    HAVE_TRITON = True
except ImportError:
    HAVE_TRITON = False


def _ensure_signal_pad_size(world_size: int) -> None:
    """Grow torch's signal pad so the Triton collectives' barrier slots fit for this group.

    symm_mem_sync uses one int32 slot per (block, peer). torch reads the signal pad size
    when each allocation is made, so this must run before symm_mem.empty. It only grows
    the size, and every rank runs the same allocations in the same order, so all ranks of
    a group allocate the same pad.
    """
    # Imported here to avoid an import cycle: parallel_state imports this module, and the
    # kernel package imports megatron.core.utils, which imports parallel_state.
    from megatron.core.inference.communication.torch_symm_triton.kernel_config import (
        SYMM_MEM_KERNEL_CONFIG,
    )

    if not hasattr(symm_mem, "set_signal_pad_size"):
        # Older torch (e.g. 2.9) has a fixed 2 KiB pad and no setter. Its allocator puts the
        # pad after the data and zeroes the whole granularity-rounded block, so barrier slots
        # past the pad land in zeroed memory that nothing else uses.
        return
    needed = SYMM_MEM_KERNEL_CONFIG.signal_pad_bytes(world_size)
    if symm_mem.get_signal_pad_size() < needed:
        symm_mem.set_signal_pad_size(needed)


class SymmetricMemoryBuffer:
    """
     symmetric memory buffer used in inference.
    This buffer is used by mcore-inference's low-latency
    NVLS all-gather and reduce-scatter collectives.
    """

    def __init__(self, size_in_mb, process_group):
        self.size_mb = size_in_mb
        self.init_failure_reason: Optional[str] = None
        self._multicast_missing = False
        if not HAVE_TORCH_SYMM_MEM:
            self.init_failure_reason = "torch.distributed._symmetric_memory not importable"
            self.symm_buffer = None
            self.symm_mem_hdl = None
        elif not HAVE_TRITON:
            self.init_failure_reason = "triton not installed"
            self.symm_buffer = None
            self.symm_mem_hdl = None
        else:
            numel = int(size_in_mb * 1024 * 1024)  # size in bytes
            try:
                symm_mem.enable_symm_mem_for_group(process_group.group_name)
                _ensure_signal_pad_size(process_group.size())
                self.symm_buffer = symm_mem.empty(numel, dtype=torch.uint8, device='cuda')
                self.symm_mem_hdl = symm_mem.rendezvous(self.symm_buffer, process_group)
            except RuntimeError as e:
                self.init_failure_reason = f"{type(e).__name__}: {e}"
                self.symm_buffer = None
                self.symm_mem_hdl = None
            else:
                # PyTorch maps the buffer without multicast when the fabric cannot provide
                # it ("Gracefully skipping multicast initialization"), e.g. when the multicast
                # objects, which every job on an NVLink domain shares, are exhausted.
                # Peer-to-peer kernels can still use the buffer; multimem kernels cannot.
                if process_group.size() > 1 and not self.has_multicast:
                    self._multicast_missing = True
                    self.init_failure_reason = (
                        "no NVLS multicast mapping: PyTorch skipped multicast initialization, "
                        "most likely because the NVLink domain's multicast objects, which "
                        "every job on it shares, are exhausted"
                    )

    @property
    def has_multicast(self) -> bool:
        """Whether the buffer has the NVLS multicast mapping the multimem collectives use."""
        return self.symm_mem_hdl is not None and bool(self.symm_mem_hdl.multicast_ptr)

    def _check_multicast(self, multicast: bool) -> None:
        """Multimem kernels would address the missing mapping's null pointer: fail here."""
        if multicast and self._multicast_missing:
            raise RuntimeError(
                f"Symmetric memory buffer has {self.init_failure_reason}; the NVLS "
                "collectives need it"
            )

    def _can_allocate(self, numel, dtype) -> bool:
        """
        Returns whether enough symmetric memory is available
        for the given tensor shape and dtype.
        """
        if self.symm_mem_hdl is None:
            return False
        size_of_dtype = torch.tensor([], dtype=dtype).element_size()
        required_len = numel * size_of_dtype
        return required_len <= self.symm_buffer.numel()

    def _allocate(self, numel, dtype) -> torch.Tensor:
        """
        Allocates a sub-tensor from the self.symm_buffer for the given numel and dtype"""
        required_bytes = numel * torch.tensor([], dtype=dtype).element_size()
        return self.symm_buffer[0:required_bytes].view(dtype).view(numel)

    def maybe_get_tensors(self, tensor_specs, alignment=16, multicast=True):
        """
        Pack multiple tensors contiguously in the symmetric buffer with alignment.

        Each tensor's starting offset is aligned to `alignment` bytes (default 16
        for 128-bit multimem access).

        Args:
            tensor_specs: list of (numel, dtype) tuples.
            alignment: byte alignment for each tensor's start offset (default 16).
            multicast: whether the caller runs multimem kernels, which need the NVLS
                multicast mapping (raises if PyTorch created the buffer without one);
                peer-to-peer kernels pass False.

        Returns:
            {"handle": None, "tensors": None} if unavailable or insufficient space.
            {"handle": symm_mem_hdl, "tensors": [(raw_byte_view, byte_offset), ...]}
            on success, where raw_byte_view is a uint8 slice of the buffer.
        """
        _NONE_RESULT = {"handle": None, "tensors": None}
        if self.symm_mem_hdl is None:
            return _NONE_RESULT
        self._check_multicast(multicast)

        # Compute aligned byte sizes and running offsets
        slices = []
        current_offset = 0
        for numel, dtype in tensor_specs:
            nbytes = numel * torch.tensor([], dtype=dtype).element_size()
            aligned_nbytes = ((nbytes + alignment - 1) // alignment) * alignment
            slices.append((current_offset, nbytes))
            current_offset += aligned_nbytes

        if not self._can_allocate(current_offset, torch.uint8):
            return _NONE_RESULT

        tensors = []
        for offset, nbytes in slices:
            tensors.append((self.symm_buffer[offset : offset + nbytes], offset))

        return {"handle": self.symm_mem_hdl, "tensors": tensors}

    def maybe_get_tensor(self, tensor_shape, dtype, multicast=True):
        """
        Returns (potentially) a sub-tensor from the self.symm_buffer for the given shape.
        If enough symmetric memory is not available, returns None. Raises if the caller
        runs multimem kernels (`multicast`) and the buffer has no NVLS multicast mapping.
        """
        if self.symm_mem_hdl is None:
            return {"tensor": None, "handle": None}
        self._check_multicast(multicast)
        numel = reduce(operator.mul, tensor_shape, 1)
        if not self._can_allocate(numel, dtype):
            return {"tensor": None, "handle": None}
        return {
            "tensor": self._allocate(numel, dtype).view(*tensor_shape),
            "handle": self.symm_mem_hdl,
        }


def _default_group_timeout_ms() -> int:
    """Return the default process group's timeout in milliseconds, or 0 if there is none.

    PyTorch has no public way to read a group's timeout, so this reads the CUDA backend's
    options. A world without a CUDA backend (for example gloo only) gives 0.
    """
    if not torch.distributed.is_initialized():
        return 0
    try:
        backend = torch.distributed.group.WORLD._get_backend(torch.device("cuda"))
    except RuntimeError:
        return 0
    return int(backend.options._timeout.total_seconds() * 1000)


class SymmetricMemoryManager(metaclass=ThreadScopedMeta):
    """Registry of lazily-initialized symmetric memory buffers.

    Each thread state has its own registry (see `megatron.core.inference.thread_state`).

    Usage::

        buf = SymmetricMemoryManager.get_buffer("tp", process_group=tp_group)
        result = buf.maybe_get_tensor(shape, dtype)
    """

    _buffers: dict[str, SymmetricMemoryBuffer] = {}
    _retired_buffers: dict[str, list[SymmetricMemoryBuffer]] = {}
    _decoupled_barriers: bool = False
    _barrier_timeout_ms: int = 0
    _thread_scoped = ("_buffers", "_retired_buffers", "_decoupled_barriers", "_barrier_timeout_ms")
    _default_size_mb: int = 512

    @classmethod
    def get_buffer(
        cls,
        key: str,
        process_group: Optional[torch.distributed.ProcessGroup] = None,
        size_mb: Optional[int] = None,
    ) -> SymmetricMemoryBuffer:
        """Return the buffer for *key*, creating it on first call.

        Args:
            key: Unique identifier (e.g. "tp", "ep").
            process_group: Required when creating or growing a buffer.
                Subsequent calls may omit it.
            size_mb: Minimum buffer capacity in MiB (default 512 on first access).
                Growing retains earlier allocations for already captured CUDA graphs.
        """
        buffer = cls._buffers.get(key)
        if buffer is None or (size_mb is not None and size_mb > buffer.size_mb):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Reserve symmetric buffers before CUDA graph capture")
            assert (
                process_group is not None
            ), f"SymmetricMemoryManager: process_group is required to allocate key='{key}'"
            new = SymmetricMemoryBuffer(
                size_in_mb=size_mb or cls._default_size_mb, process_group=process_group
            )
            cls._buffers[key] = new
            if buffer is not None:
                cls._retired_buffers.setdefault(key, []).append(buffer)
        return cls._buffers[key]

    @classmethod
    def destroy(cls, key: Optional[str] = None) -> None:
        """Destroy one or all buffers.

        Args:
            key: If provided, destroy only that buffer. Otherwise destroy all.
        """
        if key is not None:
            cls._buffers.pop(key, None)
            cls._retired_buffers.pop(key, None)
        else:
            cls._buffers.clear()
            cls._retired_buffers.clear()

    @classmethod
    def set_decoupled_barriers(cls, enabled: bool) -> None:
        """Set whether collectives over these buffers sync in one-block barrier kernels.

        See `torch_symm_triton.barrier.symm_mem_sync_if`. It is set from
        `InferenceConfig.symm_mem_decoupled_barriers` when an engine is built, and it holds
        for the calling thread's state. The barriers wait for peers as long as an NCCL
        collective would, which is the default process group's timeout (see
        `barrier_timeout_ms`).
        """
        cls._decoupled_barriers = enabled
        cls._barrier_timeout_ms = _default_group_timeout_ms() if enabled else 0

    @classmethod
    def decoupled_barriers(cls) -> bool:
        """Return the value set by `set_decoupled_barriers` (default False)."""
        return cls._decoupled_barriers

    @classmethod
    def barrier_timeout_ms(cls) -> int:
        """Return how long, in ms, a decoupled barrier waits for a peer before failing.

        0 means it waits forever. When decoupled barriers are on, this is the default
        process group's timeout.
        """
        return cls._barrier_timeout_ms

    @classmethod
    def is_initialized(cls, key: str) -> bool:
        """Check whether a buffer has been created for *key*."""
        return key in cls._buffers
