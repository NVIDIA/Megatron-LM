# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Reconstruct the inputs that fused wide-residual writes and their consumers need in backward.

An interval keeps its first residual and each write's forward state. In backward, the write
that consumes the interval's final branch update replays the interval before returning any
gradients to that branch. Seam and GEMM backwards then read their own prepared activations.
"""

from contextlib import contextmanager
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
class ActivationSlot:
    """Share a reader's replayed BF16 activation with consumers that saved it for backward.

    activation [Tensor | None]: Empty until replay materializes the [M, H] BF16 activation.
    used [bool]: Set when a consumer packs this activation through ``bf16_replay_hooks``.
        Unused slots are skipped during replay.
    """

    activation: torch.Tensor | None = None
    used: bool = False


class _PackedActivation:
    __slots__ = ("slot", "shape", "stride", "offset", "requires_grad")

    def __init__(self, slot: ActivationSlot, tensor: torch.Tensor):
        self.slot = slot
        self.shape = tensor.shape
        self.stride = tensor.stride()
        self.offset = tensor.storage_offset()
        self.requires_grad = tensor.requires_grad

    def unpack(self) -> torch.Tensor:
        """Restore the replayed BF16 activation view for backward."""
        activation = self.slot.activation
        if activation is None:
            raise RuntimeError(
                "BF16 shortcut activation unpacked before the closing residual write's backward"
            )
        out = activation.as_strided(self.shape, self.stride, self.offset)
        if self.requires_grad:
            out = out.detach().requires_grad_(True)
        return out


class _DeferredColumnPack:
    __slots__ = ("tensor", "row_storage", "slot", "size")

    def __init__(self, tensor):
        self.tensor = tensor.detach() if tensor.grad_fn is not None else tensor
        self.row_storage = tensor._rowwise_data.untyped_storage()._cdata
        self.slot = None
        self.size = None

    def install(self, slot: ColumnSlot) -> None:
        """Release the saved MXFP8 tensor and bind this entry to its replay column slot."""
        self.size = self.tensor.size()
        self.slot = slot
        self.tensor = None

    def unpack(self):
        """Return the replayed MXFP8 columnwise tensor if installed, else the original tensor."""
        if self.slot is not None:
            if self.slot.columns is None:
                raise RuntimeError(
                    "MXFP8 activation unpacked before the closing residual write's backward"
                )
            return self.slot.columns.view(self.size)
        return self.tensor


_REPLAY_HOOK_DEPTH = 0
_ACTIVE_COLUMN_INSTALL = None


def _bf16_slot(tensor):
    if type(tensor) is not torch.Tensor or tensor.dtype != torch.bfloat16:
        return None
    base = tensor if tensor._base is None else tensor._base
    return getattr(base, "_shortcut_bf16", None)


def _pack_bf16_activation(tensor):
    slot = _bf16_slot(tensor)
    if slot is not None:
        slot.used = True
        return _PackedActivation(slot, tensor)
    if column_slot(tensor) is not None:
        return _DeferredColumnPack(tensor)
    return tensor.detach() if tensor.grad_fn is not None else tensor


def _unpack_bf16_activation(packed):
    if _ACTIVE_COLUMN_INSTALL is not None:
        target_storage, target_slot, target_operand, count = _ACTIVE_COLUMN_INSTALL
        if (
            isinstance(packed, _DeferredColumnPack)
            and packed.row_storage == target_storage
            and packed.slot is None
        ):
            packed.install(target_slot)
            count[0] += 1
            return target_operand
        if isinstance(packed, _PackedActivation):
            return target_operand
    if isinstance(packed, _PackedActivation):
        return packed.unpack()
    if isinstance(packed, _DeferredColumnPack):
        return packed.unpack()
    return packed


@contextmanager
def bf16_replay_hooks():
    """Discard fused BF16 activations until replay while cooperating with MXFP8 column hooks."""
    global _REPLAY_HOOK_DEPTH
    _REPLAY_HOOK_DEPTH += 1
    try:
        with torch.autograd.graph.saved_tensors_hooks(
            _pack_bf16_activation, _unpack_bf16_activation
        ):
            yield
    finally:
        _REPLAY_HOOK_DEPTH -= 1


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

    def record(self, previous, current, saved, mxfp8_columnwise_slots, bf16_replay_slots=None):
        """Keep one checkpoint and record where to deliver this write's backward operands."""
        if self.pending is None:
            self.pending = _ReplayRecords(previous.detach(), [])
        elif previous.data_ptr() != self._last_output_ptr:
            raise ValueError("replayed writes must form one connected chain")
        if bf16_replay_slots is None:
            bf16_replay_slots = (None,) * len(mxfp8_columnwise_slots)
        predecessor = _ResidualSlot()
        self.pending.writes.append((saved, predecessor, mxfp8_columnwise_slots, bf16_replay_slots))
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
        tapes, destinations, readers, bf16_readers = zip(*self.writes)
        checkpoint = self.checkpoint.view(-1, tapes[0].num_streams * tapes[0].update.shape[-1])
        requested = tuple(tuple(slot is not None for slot in slots) for slots in readers)
        requested_bf16 = tuple(
            tuple(slot is not None and slot.used for slot in slots) for slots in bf16_readers
        )
        predecessors, columns, bf16_activations = replay_interval(
            checkpoint, tapes, prepare_columns=requested, prepare_bf16=requested_bf16
        )
        for destination, residual, slots, operands, b_slots, b_acts in zip(
            destinations,
            predecessors,
            readers,
            columns,
            bf16_readers,
            bf16_activations,
            strict=True,
        ):
            destination.residual = residual
            for slot, operand in zip(slots, operands, strict=True):
                if slot is not None:
                    slot.columns = operand
            for b_slot, b_act in zip(b_slots, b_acts, strict=True):
                if b_slot is not None and b_act is not None:
                    b_slot.activation = b_act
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
    global _ACTIVE_COLUMN_INSTALL
    if _REPLAY_HOOK_DEPTH > 0:
        count = [0]
        prev = _ACTIVE_COLUMN_INSTALL
        _ACTIVE_COLUMN_INSTALL = (row_storage, slot, operand, count)
        try:
            _ = node.saved_tensors
        finally:
            _ACTIVE_COLUMN_INSTALL = prev
        if count[0] != 1:
            raise RuntimeError("TE did not save exactly one shortcut MXFP8 activation")
        return
    matched = 0
    for value, saved_tensor in zip(node.saved_tensors, node._raw_saved_tensors):
        saved_row_data = getattr(value, "_rowwise_data", None)
        if saved_row_data is not None and saved_row_data.untyped_storage()._cdata == row_storage:
            saved_tensor.register_hooks(torch.Tensor.size, unpack)
            matched += 1
    if matched != 1:
        raise RuntimeError("TE did not save exactly one shortcut MXFP8 activation")
