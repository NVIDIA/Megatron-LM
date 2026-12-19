# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Padding and optional metadata checks shared by packed CSA attention kernels."""

import torch
from torch import Tensor

# Limit the number of full-width rows saved for the sparse backward. A host-known
# upper bound selects this path before capture, independently of device mask values.
_MAX_SPARSE_ROWS = 512


def padding_rows(
    invalid: Tensor, max_padding_rows: int | None = None
) -> tuple[Tensor, Tensor] | None:
    """Build a fixed-shape row list, or use masked_fill when its bound is too large.

    max_padding_rows, when provided, must be a packing invariant across all replays.
    For an arbitrary device mask only its length supplies such a bound.
    """
    invalid = invalid.reshape(-1)
    count = invalid.numel()
    if max_padding_rows is not None and (type(max_padding_rows) is not int or max_padding_rows < 0):
        raise ValueError("max_padding_rows must be a nonnegative packing bound")
    capacity = count if max_padding_rows is None else min(max_padding_rows, count)
    if capacity > _MAX_SPARSE_ROWS:
        return None
    if capacity == count:
        return torch.arange(count, device=invalid.device), ~invalid
    position = invalid.cumsum(0) - 1
    torch._assert_async(
        position[-1] < capacity, "packed input exceeds its guaranteed padding bound"
    )
    slot = torch.where(invalid & (position < capacity), position, capacity)
    rows = torch.full((capacity + 1,), -1, dtype=torch.long, device=invalid.device)
    rows = rows.scatter(0, slot, torch.arange(count, device=invalid.device))[:capacity]
    used = rows >= 0
    anchor = (~invalid).int().argmax().view(1)
    keep = ~used & ~invalid.index_select(0, anchor)
    return torch.where(used, rows, anchor), keep


def zero_rows_(tensor: Tensor, rows: Tensor, keep: Tensor) -> Tensor:
    """Zero ``tensor[rows]`` where ``keep`` is unset, in place along dim 0, outside autograd.

    Writes go through ``.data``, so tensors that other autograd nodes saved stay usable;
    callers keep the gradients of padding rows at zero themselves (see
    :func:`zero_padding_rows_`). Returns ``tensor``.
    """
    if tensor.numel() == 0:
        # Empty THD batches: view(0, -1) is ambiguous, and padding_rows names row 0.
        return tensor
    flat = tensor.data.view(tensor.shape[0], -1)
    # where, not a 0/1 product: padding rows may hold NaN or inf, and NaN * 0 is NaN.
    flat.index_copy_(0, rows, torch.where(keep[:, None], flat.index_select(0, rows), 0))
    return tensor


def save_rows(tensor: Tensor, rows: Tensor) -> Tensor | None:
    """Copy ``tensor[rows]`` along dim 0, outside autograd, for :func:`restore_rows_`."""
    if tensor.numel() == 0:
        return None
    return tensor.data.view(tensor.shape[0], -1).index_select(0, rows)


def restore_rows_(tensor: Tensor, rows: Tensor, saved: Tensor | None) -> Tensor:
    """Write rows copied by :func:`save_rows` back in place, undoing a :func:`zero_rows_`.

    Duplicate row entries carry identical values, so their write order does not matter.
    """
    if saved is not None:
        tensor.data.view(tensor.shape[0], -1).index_copy_(0, rows, saved)
    return tensor


def zero_padding_rows_(
    invalid: Tensor, *tensors: Tensor, max_padding_rows: int | None = None
) -> tuple[Tensor, ...]:
    """In-place counterpart of ``masked_fill(invalid, 0)`` over dim 0 for contiguous tensors.

    Zeroes the padding rows of each tensor and, through a gradient hook, the same rows of
    each tensor's gradient, as masked_fill's backward does.
    """
    plan = (
        padding_rows(invalid, max_padding_rows) if all(t.is_contiguous() for t in tensors) else None
    )
    if plan is None:
        return tuple(t.masked_fill(invalid.reshape(-1, *[1] * (t.ndim - 1)), 0) for t in tensors)
    rows, keep = plan

    def zero_grad_rows(grad):
        """Zero the padding rows of an incoming gradient."""
        return zero_rows_(grad.contiguous(), rows, keep)

    for tensor in tensors:
        zero_rows_(tensor, rows, keep)
        if tensor.requires_grad:
            tensor.register_hook(zero_grad_rows)
    return tensors
