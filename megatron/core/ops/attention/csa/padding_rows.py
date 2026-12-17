# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""One-launch THD padding-row writes for CSA2 (MCORE_CSA2_FUSED_PAD_MASK).

CSA2 keeps the THD padding rows of its attention inputs, outputs and gradients at zero. With
ATen ops, listing the padding rows (``thd_utils.padding_rows``) takes about 15 small kernels,
zeroing a list's rows (``thd_utils.zero_rows_``) an index_select, a scalar fill, a where and an
index_copy per tensor, and a masked copy (``masked_fill(~valid, 0)``) a device copy plus a
strided pass over the whole tensor. These kernels make the same writes in one launch each:

* :func:`padding_rows` builds the same row list (and keeps its device assert);
* :func:`zero_rows_` zeroes the listed rows of up to three tensors, skipping the list entries
  whose ``keep`` flag is set, so its work follows the real padding rows;
* :func:`save_rows` and :func:`restore_rows_` copy the listed rows (``keep`` unset) of up to three
  tensors out and back;
* :func:`mask_rows` copies a tensor with the rows flagged invalid zeroed, one pass, and is its
  own backward (:class:`MaskRows`).

Rows move as integer words, never as floats, so every value (NaN payloads, signed zeros) is
copied bit for bit and the zeros written are +0. Row lists are ``thd_utils.padding_rows``'s
(``rows`` int64 and ``keep`` bool, one entry per slot of the static capacity). All tensors must
be contiguous CUDA tensors; callers fall back to the ATen ops otherwise. No kernel synchronizes
with the host or depends on device values for its launch shape, so all of them can be captured
in CUDA graphs. Each output word is written by one program (duplicate list entries write equal
values), so results do not depend on the schedule.
"""

from typing import List, Sequence

import torch
import triton
import triton.language as tl
from torch import Tensor

# Words (of the common integer width) per program along a row.
_ROW_BLOCK = 1024
# Tensors one zero/save/restore launch handles.
_GROUP = 3


@triton.jit(do_not_specialize=["n"])
def _padding_rows_kernel(
    invalid, n, rows, keep, fits, CAPACITY: tl.constexpr, SLOTS: tl.constexpr, BLOCK: tl.constexpr
):
    """One program lists the rows flagged in ``invalid`` (n flags), as thd_utils.padding_rows:
    the first CAPACITY flagged rows in order, then the first unflagged row (or row 0 if there
    is none) with ``keep`` set (unset if there is none); ``fits`` = count <= CAPACITY."""
    count = n * 0
    anchor = n
    for start in range(0, n, BLOCK):
        index = start + tl.arange(0, BLOCK)
        inside = index < n
        flag = tl.load(invalid + index, mask=inside, other=0) != 0
        position = count + tl.cumsum(flag.to(tl.int32), 0) - 1
        tl.store(rows + position, index.to(tl.int64), mask=flag & (position < CAPACITY))
        count += tl.sum(flag.to(tl.int32), 0)
        anchor = tl.minimum(anchor, tl.min(tl.where(inside & ~flag, index, n), 0))
    slot = tl.arange(0, SLOTS)
    in_list = slot < CAPACITY
    tail = in_list & (slot >= count)
    has_anchor = anchor < n
    anchor_row = tl.zeros_like(slot) + tl.where(has_anchor, anchor, 0)
    tl.store(rows + slot, anchor_row.to(tl.int64), mask=tail)
    tl.store(keep + slot, (tail & has_anchor).to(tl.uint8), mask=in_list)
    tl.store(fits, (count <= CAPACITY).to(tl.uint8))


@triton.jit
def _zero_row(ptr, words, row, cols, active):
    tl.store(ptr + row * words + cols, tl.zeros_like(cols).to(ptr.dtype.element_ty), mask=active)


@triton.jit
def _zero_rows_kernel(rows, keep, t0, w0, t1, w1, t2, w2, BLOCK: tl.constexpr):
    """Program (entry, column block, tensor): zero that block of row ``rows[entry]`` unless
    ``keep[entry]``. Duplicate entries write the same zeros."""
    entry = tl.program_id(0)
    which = tl.program_id(2)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    zero = tl.load(keep + entry) == 0
    row = tl.load(rows + entry).to(tl.int64)
    if which == 0:
        _zero_row(t0, w0, row, cols, zero & (cols < w0))
    elif which == 1:
        _zero_row(t1, w1, row, cols, zero & (cols < w1))
    else:
        _zero_row(t2, w2, row, cols, zero & (cols < w2))


@triton.jit
def _copy_row(tensor, saved, words, row, entry, cols, active, SAVE: tl.constexpr):
    in_tensor = tensor + row * words + cols
    in_saved = saved + entry * words + cols
    if SAVE:
        tl.store(in_saved, tl.load(in_tensor, mask=active), mask=active)
    else:
        tl.store(in_tensor, tl.load(in_saved, mask=active), mask=active)


@triton.jit
def _copy_rows_kernel(
    rows, keep, t0, s0, w0, t1, s1, w1, t2, s2, w2, SAVE: tl.constexpr, BLOCK: tl.constexpr
):
    """Program (entry, column block, tensor): copy that block of row ``rows[entry]`` to row
    ``entry`` of the saved copy (SAVE) or back, unless ``keep[entry]``."""
    entry = tl.program_id(0).to(tl.int64)
    which = tl.program_id(2)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    copy = tl.load(keep + entry) == 0
    row = tl.load(rows + entry).to(tl.int64)
    if which == 0:
        _copy_row(t0, s0, w0, row, entry, cols, copy & (cols < w0), SAVE)
    elif which == 1:
        _copy_row(t1, s1, w1, row, entry, cols, copy & (cols < w1), SAVE)
    else:
        _copy_row(t2, s2, w2, row, entry, cols, copy & (cols < w2), SAVE)


@triton.jit
def _mask_rows_kernel(
    src, dst, valid, n_rows, words, BLOCK_ROWS: tl.constexpr, BLOCK_WORDS: tl.constexpr
):
    """dst[r] = src[r] where valid[r], else zeros; invalid rows are not read."""
    r = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    c = tl.program_id(1) * BLOCK_WORDS + tl.arange(0, BLOCK_WORDS)
    in_rows = r < n_rows
    keep_row = tl.load(valid + r, mask=in_rows, other=0) != 0
    offsets = r.to(tl.int64)[:, None] * words + c[None, :]
    bounds = in_rows[:, None] & (c < words)[None, :]
    values = tl.load(src + offsets, mask=bounds & keep_row[:, None], other=0)
    tl.store(dst + offsets, values, mask=bounds)


def _word_dtype(tensors: Sequence[Tensor]) -> torch.dtype:
    """Widest integer word (4, 2 or 1 bytes) dividing every tensor's row size and address."""
    for dtype, size in ((torch.int32, 4), (torch.int16, 2)):
        if all(
            (t.numel() // t.shape[0]) * t.element_size() % size == 0 and t.data_ptr() % size == 0
            for t in tensors
        ):
            return dtype
    return torch.int8


def _as_words(tensor: Tensor, dtype: torch.dtype) -> Tensor:
    """A contiguous tensor's storage as [rows, words] of ``dtype`` (no copy)."""
    return tensor.view(tensor.shape[0], -1).view(dtype)


def _check(tensors: Sequence[Tensor]) -> None:
    for tensor in tensors:
        if not (tensor.is_cuda and tensor.is_contiguous()):
            raise ValueError("padding-row kernels need contiguous CUDA tensors")


def _groups(tensors: Sequence[Tensor]):
    """Non-empty tensors as word views of one common width, in launch groups of up to three,
    with each group's start index, word counts and column block."""
    tensors = [t for t in tensors if t.numel()]
    _check(tensors)
    dtype = _word_dtype(tensors) if tensors else torch.int32
    views = [_as_words(t, dtype) for t in tensors]
    for start in range(0, len(views), _GROUP):
        group = views[start : start + _GROUP]
        words = [view.shape[1] for view in group]
        block = min(_ROW_BLOCK, triton.next_power_of_2(max(words)))
        yield start, group, words, block


def _padded(items: list, filler) -> list:
    """``items`` filled up to a launch group (the extra slots are never launched)."""
    return items + [filler] * (_GROUP - len(items))


def padding_rows(invalid: Tensor, capacity: int, message: str) -> tuple:
    """``thd_utils.padding_rows`` of a contiguous 1-D CUDA bool tensor in one launch, plus the
    same ``torch._assert_async`` (when there are flags) that more than ``capacity`` padding rows
    trip. Returns ``rows`` (int64) and ``keep`` (bool), ``capacity`` entries each."""
    _check((invalid,))
    n = invalid.numel()
    rows = torch.empty(capacity, dtype=torch.long, device=invalid.device)
    keep = torch.empty(capacity, dtype=torch.bool, device=invalid.device)
    fits = torch.empty(1, dtype=torch.bool, device=invalid.device)
    _padding_rows_kernel[(1,)](
        invalid.view(torch.uint8),
        n,
        rows,
        keep.view(torch.uint8),
        fits.view(torch.uint8),
        CAPACITY=capacity,
        SLOTS=triton.next_power_of_2(capacity),
        BLOCK=2048,
        num_warps=8,
    )
    if n:
        torch._assert_async(fits, message)
    return rows, keep


def zero_rows_(tensors: Sequence[Tensor], rows: Tensor, keep: Tensor) -> None:
    """Zero row ``rows[i]`` (dim 0) of each tensor where ``keep[i]`` is unset, in place and
    outside autograd (as writes through ``.data``), in one launch per three tensors."""
    keep = keep.view(torch.uint8)
    for _, group, words, block in _groups(tensors):
        args = []
        for view, count in zip(_padded(group, group[0]), _padded(words, 0)):
            args += [view, count]
        grid = (rows.numel(), triton.cdiv(max(words), block), len(group))
        _zero_rows_kernel[grid](rows, keep, *args, BLOCK=block, num_warps=4)


def _copy_rows(tensors, rows, keep, saved, save):
    keep = keep.view(torch.uint8)
    for start, group, words, block in _groups(tensors):
        args = []
        copies = saved[start : start + len(group)]
        for view, copy, count in zip(
            _padded(group, group[0]), _padded(copies, copies[0]), _padded(words, 0)
        ):
            args += [view, copy, count]
        grid = (rows.numel(), triton.cdiv(max(words), block), len(group))
        _copy_rows_kernel[grid](rows, keep, *args, SAVE=save, BLOCK=block, num_warps=4)


def save_rows(tensors: Sequence[Tensor], rows: Tensor, keep: Tensor) -> List[Tensor]:
    """Copy row ``rows[i]`` of each non-empty tensor where ``keep[i]`` is unset into entry ``i``
    of a [len(rows), row words] buffer per tensor, for :func:`restore_rows_`, in one launch per
    three tensors. The other entries stay uninitialized."""
    present = [t for t in tensors if t.numel()]
    if not present:
        return []
    dtype = _word_dtype(present)
    saved = [
        torch.empty((rows.numel(), _as_words(t, dtype).shape[1]), dtype=dtype, device=t.device)
        for t in present
    ]
    _copy_rows(present, rows, keep, saved, True)
    return saved


def restore_rows_(
    tensors: Sequence[Tensor], rows: Tensor, keep: Tensor, saved: Sequence[Tensor]
) -> None:
    """Write the rows :func:`save_rows` copied (same tensors, rows and keep) back in place.
    Duplicate entries were saved before any zeroing and carry identical values."""
    present = [t for t in tensors if t.numel()]
    if present:
        _copy_rows(present, rows, keep, list(saved), False)


def mask_rows(tensor: Tensor, valid: Tensor) -> Tensor:
    """A new contiguous tensor with the rows of ``tensor`` (dim 0) where ``valid`` is unset
    zeroed and the others copied bit for bit: ``tensor.masked_fill(~valid, 0)`` with ``valid``
    broadcast over the trailing dims, in one pass."""
    _check((tensor,))
    out = torch.empty_like(tensor, memory_format=torch.contiguous_format)
    if tensor.numel() == 0:
        return out
    dtype = _word_dtype((tensor, out))
    src, dst = _as_words(tensor, dtype), _as_words(out, dtype)
    n_rows, words = src.shape
    block_words = min(_ROW_BLOCK, triton.next_power_of_2(words))
    block_rows = max(1, 4096 // block_words)
    grid = (triton.cdiv(n_rows, block_rows), triton.cdiv(words, block_words))
    _mask_rows_kernel[grid](
        src,
        dst,
        valid.view(torch.uint8),
        n_rows,
        words,
        BLOCK_ROWS=block_rows,
        BLOCK_WORDS=block_words,
        num_warps=4,
    )
    return out


class MaskRows(torch.autograd.Function):
    """``tensor.masked_fill(~valid, 0)`` over dim 0, forward and backward, with :func:`mask_rows`:
    the same bits as masked_fill's output and gradient."""

    @staticmethod
    def forward(ctx, tensor: Tensor, valid: Tensor) -> Tensor:
        """Copy ``tensor`` with its invalid rows zeroed."""
        ctx.save_for_backward(valid)
        return mask_rows(tensor, valid)

    @staticmethod
    def backward(ctx, grad: Tensor):
        """The gradient with the invalid rows zeroed, as masked_fill's backward."""
        (valid,) = ctx.saved_tensors
        return mask_rows(grad.contiguous(), valid), None
