# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Split a GPU's SMs between the co-resident threads of one process with green contexts.

A green context (`torch.cuda.GreenContext`) limits the kernels launched on its streams to a
set of SMs. `sm_partitions` builds several partitions of different sizes for the prefill
worker to choose from. `whole_device_partition` gives a thread every SM.
`release_partitions` hands partitions back for the next engine to reuse.

Each green context has its own work queues, so its launches never wait behind another
context's. Kernels run on the SMs of the stream they are launched or captured on. A CUDA
graph captured on a thread's stream therefore stays on that stream's SMs wherever it is
replayed.
"""

import inspect
from collections import defaultdict
from dataclasses import dataclass
from typing import Optional

import torch


@dataclass
class GreenPartition:
    """One thread's share of a GPU."""

    sm_count: int
    """Number of SMs the thread's kernels run on."""
    stream: torch.cuda.Stream
    """A stream of the thread's green context."""
    context: "torch.cuda.GreenContext | _DriverGreenContext"
    """The green context that owns `stream`. The stream is invalid once it is freed."""
    device: int
    """The device the partition belongs to."""


# Maps each partition stream, and each sibling stream, to its partition. Green contexts are
# never freed, because CUDA graphs captured on their streams may outlive an engine.
_partitions: dict = {}
# Released partitions by (device, SM count). A process that rebuilds engines reuses them
# instead of creating new green contexts every time.
_free_partitions: dict = defaultdict(list)


def green_contexts_supported() -> bool:
    """Return whether PyTorch can create green contexts with work-queue settings (2.12+)."""
    create = getattr(getattr(torch.cuda, "GreenContext", None), "create", None)
    return create is not None and "workqueue_scope" in inspect.signature(create).parameters


class _DriverGreenContext:
    """Use the CUDA driver when torch was compiled without workqueue support."""

    @staticmethod
    def _check(result):
        from cuda.bindings import driver

        status, *values = result
        if status != driver.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"CUDA green context driver call failed: {status}")
        return values[0] if len(values) == 1 else values

    def __init__(self, device, num_sms):
        from cuda.bindings import driver

        self.device = device
        cu_device = self._check(driver.cuDeviceGet(device))
        resource = driver.CUdevResourceType
        if not hasattr(resource, "CU_DEV_RESOURCE_TYPE_WORKQUEUE_CONFIG"):
            raise RuntimeError("Green context work queues require CUDA 13.1+ bindings")
        queues = self._check(
            driver.cuDeviceGetDevResource(cu_device, resource.CU_DEV_RESOURCE_TYPE_WORKQUEUE_CONFIG)
        )
        queues.wqConfig.sharingScope = (
            driver.CUdevWorkqueueConfigScope.CU_WORKQUEUE_SCOPE_GREEN_CTX_BALANCED
        )
        sms = self._check(
            driver.cuDeviceGetDevResource(cu_device, resource.CU_DEV_RESOURCE_TYPE_SM)
        )
        if num_sms is not None:
            groups, count, _ = self._check(driver.cuDevSmResourceSplitByCount(1, sms, 0, num_sms))
            if count != 1 or groups[0].sm.smCount != num_sms:
                raise RuntimeError(f"Could not partition {num_sms} SMs")
            sms = groups[0]
        resources = [sms, queues]
        desc = self._check(driver.cuDevResourceGenerateDesc(resources, len(resources)))
        self.handle = self._check(
            driver.cuGreenCtxCreate(
                desc, cu_device, driver.CUgreenCtxCreate_flags.CU_GREEN_CTX_DEFAULT_STREAM
            )
        )

    def Stream(self):
        """Return a nonblocking stream retained for the partition's lifetime."""
        from cuda.bindings import driver

        stream = self._check(
            driver.cuGreenCtxStreamCreate(
                self.handle, driver.CUstream_flags.CU_STREAM_NON_BLOCKING, 0
            )
        )
        return torch.cuda.ExternalStream(int(stream), device=torch.device("cuda", self.device))


def _partition(sm_count: int, whole_device: bool = False) -> GreenPartition:
    """Create a green context over `sm_count` SMs with balanced work queues.

    The whole-device partition takes every SM without a split. A split rounds up to whole
    SM groups and could ask for more SMs than the device has.
    """
    if not green_contexts_supported():
        raise RuntimeError(
            "Co-resident prefill requires torch.cuda.GreenContext with work-queue "
            f"configuration (PyTorch 2.12 or newer), found PyTorch {torch.__version__}"
        )
    device = torch.cuda.current_device()
    free = _free_partitions[(device, sm_count)]
    if free:
        return free.pop()
    num_sms = None if whole_device else sm_count
    try:
        context = torch.cuda.GreenContext.create(num_sms=num_sms, workqueue_scope="balanced")
    except RuntimeError as exc:
        if "Workqueue configuration for green contexts requires CUDA 13.1+" not in str(exc):
            raise
        context = _DriverGreenContext(device, num_sms)
    partition = GreenPartition(sm_count, context.Stream(), context, device)
    _partitions[partition.stream.cuda_stream] = partition
    return partition


def release_partitions(partitions) -> None:
    """Hand partitions back for later engines on the same device to reuse.

    The caller must no longer use them. A released partition is given out again by
    `sm_partitions` or `whole_device_partition` for the same SM count.
    """
    for partition in partitions:
        _free_partitions[(partition.device, partition.sm_count)].append(partition)


def sibling_stream(stream: torch.cuda.Stream) -> Optional[torch.cuda.Stream]:
    """Return a new stream on the green context of `stream`.

    Returns None if `stream` does not belong to a partition.
    """
    partition = _partitions.get(stream.cuda_stream)
    if partition is None:
        return None
    sibling = partition.context.Stream()
    _partitions[sibling.cuda_stream] = partition
    return sibling


def sm_granularity() -> tuple:
    """Return the current device's SM count and the SM group size partitions round up to.

    From compute capability 9.0 on, green-context partitions are multiples of 8 SMs.
    Earlier GPUs allow any multiple of 4 (see `cuDevSmResourceSplitByCount`).
    """
    device = torch.cuda.current_device()
    total = torch.cuda.get_device_properties(device).multi_processor_count
    return total, 8 if torch.cuda.get_device_capability(device)[0] >= 9 else 4


def halving_sm_counts(total: int, granularity: int) -> list:
    """Return partition sizes that cover a wide range, largest first.

    The largest size leaves the other thread at least one SM group. Each next size halves
    the previous one, rounded up to whole groups, down to a single group.
    """
    counts = [(total - granularity) // granularity * granularity]
    while counts[-1] > granularity:
        half = max(granularity, -(-(counts[-1] // 2) // granularity) * granularity)
        if half >= counts[-1]:
            break
        counts.append(half)
    return counts


def sm_partitions(sm_counts) -> list:
    """Create one green context per entry of `sm_counts` on the current device.

    Each count is rounded up to the device's SM group size. Every partition is cut from the
    whole device, so they overlap. They are alternatives for one thread, not shares for
    several threads. Returns the `GreenPartition`s in the order of `sm_counts`.
    """
    total, granularity = sm_granularity()
    sizes = []
    for count in sm_counts:
        rounded = -(-count // granularity) * granularity
        if not 0 < rounded < total:
            raise ValueError(
                f"Expected a partition of 1 to {total - 1} SMs in groups of {granularity}, "
                f"got {count}"
            )
        sizes.append(rounded)
    partitions = []
    try:
        for size in sizes:
            partitions.append(_partition(size))
    except BaseException:
        release_partitions(partitions)
        raise
    return partitions


def whole_device_partition() -> GreenPartition:
    """Create a green context over every SM of the current device, with its own work queues.

    A thread that runs on the whole GPU uses it so its work never shares a hardware queue
    with the other thread. Streams of the primary context share CUDA_DEVICE_MAX_CONNECTIONS
    queues, often just one. There, one thread's work could wait behind the other thread's
    kernels. Those can be collectives that spin until peer GPUs join, and the peers' matching
    work may be stuck the same way.
    """
    total, _ = sm_granularity()
    return _partition(total, whole_device=True)
