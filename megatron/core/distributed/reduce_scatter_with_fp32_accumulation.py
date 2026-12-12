# Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.


from typing import Any, List, Optional

import torch


class _ReduceScatterWithFP32AccumulationWorkHandle:
    """Work handle to return to user when using reduce_scatter_with_fp32_accumulation with
    async_op=True."""

    def __init__(
        self,
        all_to_all_handle: Any,
        all_to_all_output_tensor: torch.Tensor,
        output_tensor: torch.Tensor,
        world_size: int,
    ):
        """Initialize WorkHandle object."""
        self.all_to_all_handle = all_to_all_handle
        self.all_to_all_output_tensor = all_to_all_output_tensor
        self.output_tensor = output_tensor
        self.world_size = world_size

    def wait(self):
        """Wait until communication (and associated computation) is completed."""
        # Wait for communication to complete if needed.
        if self.all_to_all_handle is not None:
            self.all_to_all_handle.wait()

        # Accumulate into a fp32 sum.
        output_tensor_in_fp32 = torch.sum(
            self.all_to_all_output_tensor.view((self.world_size, -1)), dim=0, dtype=torch.float32
        )
        assert output_tensor_in_fp32.dtype == torch.float32

        # Copy downcasted sum into output_tensor.
        self.output_tensor.copy_(output_tensor_in_fp32.view(self.output_tensor.shape))


class _CompletedWorkHandle:
    """Work handle for a reduce-scatter that finished synchronously (single-rank group)."""

    def wait(self):
        """Nothing to wait for."""


def reduce_scatter_with_fp32_accumulation(
    output_tensor: torch.Tensor,
    input_tensor: torch.Tensor,
    op: torch.distributed.ReduceOp,
    group: torch.distributed.ProcessGroup,
    async_op: bool,
    all_to_all_output_tensor: Optional[torch.Tensor] = None,
):
    """Reduce-scatter with FP32 accumulation.

    Collects input_tensor in lower precision using an all-to-all, then locally accumulates in FP32
    precision, then downcasts final sum back into right location in input_tensor.


    Args:
        output_tensor (torch.Tensor): Output tensor with reduce-scattered output (only the shard).
        input_tensor (torch.Tensor): Input tensor that needs to be reduce-scattered.
        op (torch.distributed.ReduceOp): Only torch.distributed.ReduceOp.SUM is supported.
        group (torch.distributed.ProcessGroup): Process group to use for reduce-scatter.
        async_op (bool): Only False is supported right now.
        all_to_all_output_tensor (torch.Tensor, optional): Caller-provided scratch matching
            input_tensor's shape and dtype, for callers with their own buffer pool. Allocated
            internally when omitted; must stay alive until .wait() returns.
    """
    # Make sure arguments conform to the implementation.
    assert op == torch.distributed.ReduceOp.SUM

    # Get world_size.
    if group is None:
        world_size = torch.distributed.get_world_size()
    else:
        world_size = group.size()

    # Make sure input_tensor size is divisible by world size.
    assert input_tensor.numel() % world_size == 0

    # A single-rank reduce-scatter is the identity: no all-to-all, FP32 sum or downcast.
    if world_size == 1:
        if output_tensor.data_ptr() != input_tensor.data_ptr():
            output_tensor.copy_(input_tensor.view(output_tensor.shape))
        return _CompletedWorkHandle() if async_op else None

    # Call all_to_all (every rank should have their respective gradient shards collected from
    # all ranks). We also create a tensor for the all-to-all output (the all-to-all collective
    # cannot be performed in-place).
    if all_to_all_output_tensor is None:
        all_to_all_output_tensor = torch.empty_like(input_tensor)
    else:
        assert all_to_all_output_tensor.shape == input_tensor.shape, (
            f"all_to_all_output_tensor shape {tuple(all_to_all_output_tensor.shape)} does not "
            f"match input_tensor shape {tuple(input_tensor.shape)}"
        )
        assert all_to_all_output_tensor.dtype == input_tensor.dtype
    all_to_all_handle = torch.distributed.all_to_all_single(
        output=all_to_all_output_tensor, input=input_tensor, group=group, async_op=async_op
    )

    # Create a work handle to finish communication and reduction.
    reduce_scatter_handle = _ReduceScatterWithFP32AccumulationWorkHandle(
        all_to_all_handle, all_to_all_output_tensor, output_tensor, world_size
    )
    if async_op:
        # Return work handle; consumers can call .wait() to ensure communication and associated
        # reduction complete.
        return reduce_scatter_handle
    else:
        # Wait on work handle.
        reduce_scatter_handle.wait()


def _sum_chunks_in_rank_order(
    all_to_all_output_tensor: torch.Tensor,
    output_tensor: torch.Tensor,
    world_size: int,
    average: bool,
):
    """Write the sum of the world_size chunks of all_to_all_output_tensor into output_tensor.

    Adds the chunks one at a time in group-rank order, (((c_0 + c_1) + c_2) + ...), in FP32,
    then multiplies by FP32(1 / world_size) when average is True (exact for a power-of-two
    group size). Each step is an element-wise IEEE FP32 operation, so the result depends only
    on the inputs and the group size: not on the network topology, the GPU type, or the
    reduction kernel that a library selects.
    """
    chunks = all_to_all_output_tensor.view(world_size, -1)
    if output_tensor.dtype == torch.float32 and output_tensor.is_contiguous():
        # Accumulate in place. output_tensor and all_to_all_output_tensor do not overlap.
        accumulator = output_tensor.view(-1)
        accumulator.copy_(chunks[0])
    else:
        accumulator = torch.empty(chunks.shape[1], dtype=torch.float32, device=chunks.device)
        accumulator.copy_(chunks[0])
    for rank in range(1, world_size):
        accumulator.add_(chunks[rank])
    if average:
        # An explicit multiply: div_ by a scalar is a reciprocal multiply on CUDA but a true
        # division on the CPU, so spelling it out keeps the result defined on every device.
        accumulator.mul_(1.0 / world_size)
    if accumulator.data_ptr() != output_tensor.data_ptr():
        output_tensor.copy_(accumulator.view(output_tensor.shape))


class _RankOrderReduceScatterWorkHandle:
    """Work handle returned by reduce_scatter_in_rank_order when async_op=True."""

    def __init__(
        self,
        all_to_all_handle: Any,
        all_to_all_output_tensor: torch.Tensor,
        output_tensor: torch.Tensor,
        world_size: int,
        average: bool,
    ):
        """Initialize WorkHandle object."""
        self.all_to_all_handle = all_to_all_handle
        self.all_to_all_output_tensor = all_to_all_output_tensor
        self.output_tensor = output_tensor
        self.world_size = world_size
        self.average = average

    def wait(self):
        """Wait for the all-to-all, then add the received chunks in rank order."""
        if self.all_to_all_handle is not None:
            self.all_to_all_handle.wait()
        _sum_chunks_in_rank_order(
            self.all_to_all_output_tensor, self.output_tensor, self.world_size, self.average
        )
        # Release the all-to-all buffer as soon as the sum is done.
        self.all_to_all_output_tensor = None


class MultiWorkHandle:
    """Wait on several work handles in the order they were issued."""

    def __init__(self, handles: List[Any]):
        """Initialize MultiWorkHandle object."""
        self.handles = handles

    def wait(self):
        """Wait on every handle."""
        for handle in self.handles:
            handle.wait()
        self.handles = []


def reduce_scatter_in_rank_order(
    output_tensor: torch.Tensor,
    input_tensor: torch.Tensor,
    op: torch.distributed.ReduceOp,
    group: Optional[torch.distributed.ProcessGroup],
    async_op: bool,
):
    """Reduce-scatter that adds the contributions in a fixed group-rank order.

    A ring reduce-scatter adds the contributions in the order of the ring that NCCL builds
    from the topology. When a group spans several NVLink domains, the ring order changes
    with the allocation, so the floating-point sum can change in the last bits. This
    function does an all_to_all_single, which moves the same number of bytes per rank as
    a ring reduce-scatter, and then adds the W received chunks locally in group-rank order
    0, 1, ..., W-1 with FP32 accumulation. The result is the same on every allocation.

    Args:
        output_tensor (torch.Tensor): Output shard. It can be a view into input_tensor.
        input_tensor (torch.Tensor): Input tensor to reduce-scatter. Its numel must be a
            multiple of the group size.
        op (torch.distributed.ReduceOp): ReduceOp.SUM, or ReduceOp.AVG (the FP32 sum
            multiplied by FP32(1 / group size)).
        group (torch.distributed.ProcessGroup, optional): Process group. None means the
            default group.
        async_op (bool): If True, return a handle; the local sum runs in handle.wait(), on
            the stream that is current then. The all-to-all buffer (the size of
            input_tensor) stays allocated until wait() returns.
    """
    assert op in (
        torch.distributed.ReduceOp.SUM,
        torch.distributed.ReduceOp.AVG,
    ), f"reduce_scatter_in_rank_order supports SUM and AVG only, got {op}"
    world_size = torch.distributed.get_world_size(group)
    assert input_tensor.numel() % world_size == 0
    assert output_tensor.numel() * world_size == input_tensor.numel()

    all_to_all_output_tensor = torch.empty_like(input_tensor)
    all_to_all_handle = torch.distributed.all_to_all_single(
        output=all_to_all_output_tensor, input=input_tensor, group=group, async_op=async_op
    )
    handle = _RankOrderReduceScatterWorkHandle(
        all_to_all_handle,
        all_to_all_output_tensor,
        output_tensor,
        world_size,
        average=(op == torch.distributed.ReduceOp.AVG),
    )
    if async_op:
        return handle
    handle.wait()
