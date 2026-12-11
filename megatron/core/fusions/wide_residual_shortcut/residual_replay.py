# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Reconstruct the inputs that fused wide-residual writes and their consumers need in backward.

An interval keeps the first residual and each write's forward state. The first seam backward
or GEMM weight gradient that needs an activation triggers replay of the entire interval.
The training schedule uses a single stream for these operations.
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


class ReplayInterval:
    """Consecutive fused writes replayed together from their first input residual."""

    def __init__(self):
        self.checkpoint = None
        self._last_output_ptr = None
        self.predecessors = None
        self.tapes, self.slots = [], []

    def record(self, previous, current, saved, slots) -> int:
        """Append one connected write to this interval.

        previous [Tensor]: Input residual [..., S * H]. Only the first input is kept.
        current [Tensor]: Output residual of the same shape. Its address identifies the input
            expected by the next write without keeping the output alive.
        saved [SavedWrite]: Forward operands and reader statistics for this write.
        slots [Sequence[ColumnSlot | None]]: One slot per reader that needs MXFP8 columns,
            with None for the other readers.

        Returns:
            The write's index, used to retrieve its input during backward.
        """
        if self.checkpoint is None:
            self.checkpoint = previous
        elif previous.data_ptr() != self._last_output_ptr:
            raise ValueError("replayed writes must form one connected chain")
        self.tapes.append(saved)
        self.slots.append(tuple(slots))
        self._last_output_ptr = current.data_ptr()
        return len(self.tapes) - 1

    @torch.no_grad()
    def replay(self):
        """Rebuild every write's input residual and fill the requested reader columns once.

        The first caller launches the replay. Later callers reuse the same residuals and
        column slots, even when several GEMMs consume one reader.
        """
        if self.predecessors is not None:
            return
        from .replay_kernel import replay_interval

        tapes = tuple(self.tapes)
        checkpoint = self.checkpoint.view(-1, tapes[0].num_streams * tapes[0].update.shape[-1])
        requested = tuple(tuple(slot is not None for slot in slots) for slots in self.slots)
        predecessors, columns = replay_interval(checkpoint, tapes, prepare_columns=requested)
        for reader_slots, reader_columns in zip(self.slots, columns):
            for slot, column in zip(reader_slots, reader_columns):
                if slot is not None:
                    slot.columns = column
        self.predecessors = list(predecessors)
        self.checkpoint, self.tapes, self.slots = None, (), ()

    def take(self, index):
        """Hand a write its input residual and release the interval's reference to it.

        index [int]: Write index returned by record() during forward.

        Returns:
            The reconstructed residual [M, S * H]. Each write can take its input once.
        """
        self.replay()
        previous, self.predecessors[index] = self.predecessors[index], None
        if previous is None:
            raise RuntimeError("fused seams do not support a retained graph's second backward")
        return previous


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
    interval = (row_data if row_data._base is None else row_data._base)._shortcut_replay

    # The usual LM loss backpropagates through the final residual write first. A loss on this
    # projection can bypass that write, so replay here if its columns are still missing.
    def unpack(size):
        if slot.columns is None:
            interval.replay()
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
