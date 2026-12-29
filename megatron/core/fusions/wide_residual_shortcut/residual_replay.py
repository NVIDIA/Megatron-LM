# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Reconstruct the inputs that fused wide-residual writes and their consumers need in backward.

An interval keeps its first residual and each write's forward state. In backward, the write
that consumes the interval's final branch update replays the interval before returning any
gradients to that branch. Seam and GEMM backwards then read their own prepared activations.
"""

from dataclasses import dataclass

import torch


@dataclass(eq=False)
class ColumnSlot:
    """Share a reader's replayed columnwise MXFP8 activation with its GEMM consumers.

    columns [MXFP8Tensor | None]: Empty until replay materializes the [M, H] activation
        needed to compute the weight gradient.
    """

    columns: object = None


@dataclass(eq=False)
class _ResidualSlot:
    """One seam's input residual, consumed once in backward."""

    residual: torch.Tensor | None = None


class ReplayInterval:
    """Collect consecutive writes until the closing write takes this forward's records."""

    def __init__(self, *, checkpoint_residuals=True):
        self.checkpoint_residuals = checkpoint_residuals
        self.pending = None
        self._last_output_ptr = None

    def record(self, previous, current, saved, mxfp8_columnwise_slots):
        """Keep one checkpoint and record where to deliver this write's backward operands."""
        if self.pending is None:
            self.pending = _ReplayRecords(previous.detach(), [])
        elif previous.data_ptr() != self._last_output_ptr:
            raise ValueError("replayed writes must form one connected chain")
        predecessor = _ResidualSlot()
        self.pending.writes.append((saved, predecessor, mxfp8_columnwise_slots))
        self._last_output_ptr = current.data_ptr()
        return predecessor

    def take(self):
        """Transfer this forward's records to its closing write, freeing the interval for reuse."""
        records, self.pending = self.pending, None
        self._last_output_ptr = None
        return records

    def close_on(self, output):
        """The ordinary final write has no fused backward, so replay at its autograd entry."""
        if self.pending is None:
            return
        records = self.take()
        if output.grad_fn is not None:
            output.grad_fn.register_prehook(records.materialize)


def link_replay_intervals(seams, final_write, block_ends):
    """Assign each seam the interval it records into and the interval its backward closes."""
    current = None
    for index, seam in enumerate(seams):
        closing = None
        if block_ends is None or index == 0 or block_ends[index - 1]:
            closing, current = current, ReplayInterval(checkpoint_residuals=block_ends is not None)
        seam.replay_intervals = current, closing
    final_write.replay_intervals = None, current


@dataclass(eq=False)
class _ReplayRecords:
    """Checkpoint and destinations for a single microbatch."""

    checkpoint: torch.Tensor | None
    writes: list

    @torch.no_grad()
    def materialize(self, _grad_outputs=None):
        """Publish this microbatch's backward operands and release its forward records."""
        from .replay_kernel import replay_interval

        if not self.writes:
            raise RuntimeError("fused seams do not support a retained graph's second backward")
        tapes, destinations, readers = zip(*self.writes)
        checkpoint = self.checkpoint.view(-1, tapes[0].num_streams * tapes[0].update.shape[-1])
        requested = tuple(tuple(slot is not None for slot in slots) for slots in readers)
        predecessors, columns = replay_interval(checkpoint, tapes, prepare_columns=requested)
        for destination, residual, slots, operands in zip(
            destinations, predecessors, readers, columns, strict=True
        ):
            destination.residual = residual
            for slot, operand in zip(slots, operands, strict=True):
                if slot is not None:
                    slot.columns = operand
        self.checkpoint = None
        self.writes.clear()


def column_slot(operand):
    """Find the replay slot on a fused reader, including a view passed to a GEMM.

    operand [Tensor]: Activation supplied to the consumer.

    Returns:
        The ColumnSlot attached to the underlying MXFP8 rowwise data, or None.
    """
    data = getattr(operand, "_rowwise_data", None)
    data = data if data is None or data._base is None else data._base
    return getattr(data, "_shortcut_columns", None)


def install_columns(output, operand, slot) -> None:
    """Make TE unpack a replayed columnwise input when computing the GEMM weight gradient.

    output [Tensor | tuple]: TE linear output whose autograd node saved the input activation.
    operand [MXFP8Tensor]: Rowwise reader activation supplied to the forward GEMM.
    slot [ColumnSlot]: Destination for this reader's columnwise activation during replay.
    """

    row_data = operand._rowwise_data

    def unpack(size):
        if slot.columns is None:
            raise RuntimeError(
                "MXFP8 activation unpacked before the closing residual write's backward"
            )
        return slot.columns.view(size)

    node = (output[0] if isinstance(output, tuple) else output).grad_fn
    # TE may have saved a view. Match its storage so only the activation gets hooks and
    # saved weights keep their distributed-gradient metadata. The pack hook keeps just the shape.
    row_storage = row_data.untyped_storage()._cdata
    matched = 0
    for value, saved_tensor in zip(node.saved_tensors, node._raw_saved_tensors):
        saved_row_data = getattr(value, "_rowwise_data", None)
        if saved_row_data is not None and saved_row_data.untyped_storage()._cdata == row_storage:
            saved_tensor.register_hooks(torch.Tensor.size, unpack)
            matched += 1
    if matched != 1:
        raise RuntimeError("TE did not save exactly one shortcut MXFP8 activation")
