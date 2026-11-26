# Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.


from typing import Any, Dict, Optional

import torch

# group (None: the default group) -> the stream that runs its all-to-all reductions
# (reduce_on_comm_stream).
_REDUCTION_STREAMS: Dict[Any, torch.cuda.Stream] = {}


def _reduction_stream(group: Optional[torch.distributed.ProcessGroup]) -> torch.cuda.Stream:
    if group not in _REDUCTION_STREAMS:
        _REDUCTION_STREAMS[group] = torch.cuda.Stream()
    return _REDUCTION_STREAMS[group]


def _sum_shards_into(output_tensor, all_to_all_output_tensor, world_size) -> None:
    """``output_tensor`` = fp32 sum of the ``world_size`` shards, downcast if it is not fp32."""
    shards = all_to_all_output_tensor.view((world_size, -1))
    if output_tensor.dtype == torch.float32:
        torch.sum(shards, dim=0, dtype=torch.float32, out=output_tensor.view(-1))
        return
    output_tensor_in_fp32 = torch.sum(shards, dim=0, dtype=torch.float32)
    output_tensor.copy_(output_tensor_in_fp32.view(output_tensor.shape))


class _ReducedOnCommStreamWorkHandle:
    """Handle of a reduce_scatter_with_fp32_accumulation whose reduction already ran on the
    group's reduction stream: waiting orders the current stream after it."""

    def __init__(self, done: torch.cuda.Event):
        self.done = done

    def wait(self):
        """Make the current stream wait for the all-to-all and its reduction."""
        torch.cuda.current_stream().wait_event(self.done)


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

        _sum_shards_into(self.output_tensor, self.all_to_all_output_tensor, self.world_size)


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
    reduce_on_comm_stream: bool = False,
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
        reduce_on_comm_stream (bool): With async_op, run the fp32 sum and the copy on the
            group's reduction stream right after the all-to-all, and return a handle whose
            wait() is an event wait: the caller's stream never waits for the all-to-all itself.
            The scratch is allocated and released on that stream, so it is reused in stream
            order and nothing stays pinned until wait(). The all-to-all must launch at the call
            (no enclosing coalescing manager), and no caller scratch is taken.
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

    if async_op and reduce_on_comm_stream:
        assert all_to_all_output_tensor is None, "reduce_on_comm_stream owns its scratch"
        stream = _reduction_stream(group)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            all_to_all_output_tensor = torch.empty_like(input_tensor)
            torch.distributed.all_to_all_single(
                output=all_to_all_output_tensor, input=input_tensor, group=group, async_op=True
            ).wait()
            _sum_shards_into(output_tensor, all_to_all_output_tensor, world_size)
            done = torch.cuda.Event()
            done.record()
        return _ReducedOnCommStreamWorkHandle(done)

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
