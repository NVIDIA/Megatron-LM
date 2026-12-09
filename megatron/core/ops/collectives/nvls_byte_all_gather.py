# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Bounded NVLink-multicast staging for byte-preserving weight all-gathers.

The caller supplies process-group-ordered (offset, size) byte ranges. Supported
ranges tile the output, may be uneven or empty, and are eight-byte aligned.
Other geometries use the caller's ordinary collective. This operation does not
reduce or interpret bytes, including quantized weights and their scale planes.
"""

import math
from dataclasses import dataclass

import torch
import torch.distributed as dist

from megatron.core.inference.communication.torch_symm_triton import variable_collectives
from megatron.core.inference.symmetric_memory import SymmetricMemoryBuffer


def _row_width(ranges: tuple[tuple[int, int], ...], total: int, capacity: int) -> int | None:
    """Choose aligned rows only for a complete, nonoverlapping output partition."""
    if total > capacity or total < 0 or not ranges:
        return None
    cursor = 0
    for offset, size in sorted(ranges):
        if offset < 0 or size < 0 or offset + size > total:
            return None
        if size:
            if offset != cursor:
                return None
            cursor += size
    if cursor != total:
        return None
    divisor = math.gcd(*(offset for offset, _ in ranges), *(size for _, size in ranges))
    if total and divisor % 8:
        return None
    width = 2048
    while total and divisor % width:
        width //= 2
    if total // width >= 2**31:
        return None
    return width


@dataclass
class _Plan:
    output: torch.Tensor
    offset: torch.Tensor
    maximum: torch.Tensor
    width: int
    rows: int


class _Pool:
    def __init__(self, group: dist.ProcessGroup, device: torch.device, size_mb: int):
        self.buffer = SymmetricMemoryBuffer(size_mb, group)
        handle = self.buffer.symm_mem_hdl
        available = handle is not None and bool(handle.multicast_ptr)
        agreement = [None] * dist.get_world_size(group)
        dist.all_gather_object(agreement, available, group=group)
        if not all(agreement):
            raise RuntimeError(
                "NVLS byte all-gather requires CUDA symmetric memory with NVLink multicast "
                f"on every process-group member: {self.buffer.init_failure_reason}"
            )
        self.plans: dict[tuple[tuple[int, int], ...], _Plan] = {}
        self.last_stream: torch.cuda.Stream | None = None
        self.copy_complete = torch.cuda.Event()
        self.empty = torch.empty((0, 8), device=device, dtype=torch.uint8)
        self.zero = torch.zeros((), device=device, dtype=torch.int32)
        self.one = torch.ones((), device=device, dtype=torch.int32)

    def wait_for_consumers(self, stream: torch.cuda.Stream) -> None:
        """Join local and peer output copies before overwriting shared scratch."""
        if self.last_stream is not None and stream != self.last_stream:
            stream.wait_event(self.copy_complete)
        # The previous gather's trailing barrier orders multicast writes, but
        # its output copy runs afterward. Join every rank's copy before scratch
        # reuse. An empty gather executes only the existing signal-pad barrier.
        variable_collectives.multimem_all_gather_v(
            self.empty,
            self.empty,
            self.buffer.symm_mem_hdl,
            self.zero,
            self.one,
            1,
            max_num_blocks=64,
        )


class NVLSByteAllGather:
    """Own one reusable scratch allocation per explicitly supplied process group.

    All group members must use the same capacity and collective sequence. The
    object belongs to a communication context, rather than a global registry.
    The active PyTorch symmetric-memory allocator must expose NVLink multicast.
    Initialization follows SymmetricMemoryBuffer; no process-global backend is switched.
    """

    def __init__(self, device: torch.device, scratch_size_mb: int):
        if device.type != "cuda" or scratch_size_mb <= 0:
            raise ValueError("NVLS byte all-gather needs a CUDA device and positive scratch size.")
        if not variable_collectives.HAVE_TRITON:
            raise ImportError("NVLS byte all-gather requires Triton.")
        self.device = (
            torch.device("cuda", torch.cuda.current_device()) if device.index is None else device
        )
        self.scratch_size_mb = scratch_size_mb
        self._pools: dict[dist.ProcessGroup, _Pool] = {}

    def try_all_gather(
        self,
        source: torch.Tensor,
        destination: torch.Tensor,
        ranges: tuple[tuple[int, int], ...],
        group: dist.ProcessGroup,
    ) -> bool:
        """Gather eligible bytes, or return False without touching the destination.

        Eligibility must agree across ranks: ranges describe the complete group,
        and dtype/device/contiguity are contracts of the distributed buffer.
        CUDA graph capture, non-byte planes, and oversized or unaligned layouts
        retain the caller's original collective. Inputs must be eight-byte aligned.
        """
        if (
            source.dtype != torch.uint8
            or destination.dtype != torch.uint8
            or source.device != self.device
            or destination.device != self.device
            or not source.is_contiguous()
            or not destination.is_contiguous()
            or torch.cuda.is_current_stream_capturing()
        ):
            return False
        world_size = dist.get_world_size(group)
        if world_size < 2 or world_size & (world_size - 1):
            return False
        if len(ranges) != world_size:
            raise ValueError("NVLS ranges must contain one entry per process-group rank.")
        width = _row_width(ranges, destination.numel(), self.scratch_size_mb * 1024**2)
        if width is None:
            return False
        if source.numel() != ranges[dist.get_rank(group)][1] or source.data_ptr() % 8:
            raise ValueError("NVLS source does not match its aligned process-group byte range.")
        if not destination.numel():
            return True
        pool = self._pools.get(group)
        if pool is None:
            pool = self._pools[group] = _Pool(group, self.device, self.scratch_size_mb)
        plan = pool.plans.get(ranges)
        if plan is None:
            output = pool.buffer.maybe_get_tensors([(destination.numel(), torch.uint8)])
            raw, byte_offset = output['tensors'][0]
            assert byte_offset == 0
            offset = ranges[dist.get_rank(group)][0] // width
            rows = max(size for _, size in ranges) // width
            plan = pool.plans[ranges] = _Plan(
                raw.view(-1, width),
                torch.tensor(offset, device=self.device, dtype=torch.int32),
                torch.tensor(rows, device=self.device, dtype=torch.int32),
                width,
                rows,
            )
        stream = torch.cuda.current_stream(self.device)
        pool.wait_for_consumers(stream)
        variable_collectives.multimem_all_gather_v(
            plan.output,
            source.view(-1, plan.width),
            pool.buffer.symm_mem_hdl,
            plan.offset,
            plan.maximum,
            plan.rows,
            max_num_blocks=64,
        )
        destination.view(-1).copy_(plan.output.view(-1))
        pool.copy_complete.record(stream)
        pool.last_stream = stream
        # Preserve allocations if the owning context is discarded while a
        # different stream still has queued gather/copy work.
        for tensor in [
            source,
            destination,
            pool.buffer.symm_buffer,
            pool.empty,
            pool.zero,
            pool.one,
            plan.offset,
            plan.maximum,
        ]:
            tensor.record_stream(stream)
        return True
