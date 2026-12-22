# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Contiguous copy of a row-strided tensor: contiguous rows at a uniform stride, such as a slice
of the last dimension.

``Tensor.contiguous`` copies such a view with PyTorch's generic strided copy kernel, which does
not vectorize its accesses. This kernel copies 2D tiles instead. The values are copied unchanged
and the gradient is passed through, as for ``Tensor.contiguous``.

``cat_last_dim`` concatenates two tensors along the last dimension and copies the two halves of
its gradient with this kernel, instead of handing the inputs' backward strided views of it.
"""

from typing import Optional, Tuple
from unittest.mock import MagicMock

import torch

from megatron.core.utils import null_decorator

try:
    import triton
    import triton.language as tl

    HAVE_TRITON = True
except ImportError:
    HAVE_TRITON = False

if not HAVE_TRITON:
    triton = MagicMock()
    triton.jit = null_decorator
    tl = MagicMock()


@triton.jit
def _row_copy_kernel(
    x_ptr, y_ptr, n_rows, n_cols, row_stride, BLOCK_R: tl.constexpr, BLOCK_C: tl.constexpr
):
    rows = tl.program_id(0) * BLOCK_R + tl.arange(0, BLOCK_R)
    cols = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = (rows[:, None] < n_rows) & (cols[None, :] < n_cols)
    rows64 = rows[:, None].to(tl.int64)
    values = tl.load(x_ptr + rows64 * row_stride + cols[None, :], mask=mask)
    tl.store(y_ptr + rows64 * n_cols + cols[None, :], values, mask=mask)


def _row_layout(x: torch.Tensor) -> Optional[Tuple[int, int, int]]:
    """Return (rows, columns, row stride) if ``x`` is contiguous rows at a uniform stride."""
    if x.dim() < 2 or x.stride(-1) != 1 or x.numel() == 0:
        return None
    leading = [(x.size(i), x.stride(i)) for i in range(x.dim() - 1) if x.size(i) != 1]
    n_cols = x.size(-1)
    if not leading:
        return 1, n_cols, n_cols
    for (_, outer_stride), (inner_size, inner_stride) in zip(leading[:-1], leading[1:]):
        if outer_stride != inner_stride * inner_size:
            return None
    row_stride = leading[-1][1]
    if row_stride < n_cols:
        return None
    return x.numel() // n_cols, n_cols, row_stride


_WIDEN_DTYPES = ((8, torch.int64), (4, torch.int32), (2, torch.int16))


def _widen_copy_views(
    x: torch.Tensor, y: torch.Tensor, n_rows: int, n_cols: int, row_stride: int
) -> Tuple[torch.Tensor, torch.Tensor, int, int]:
    """Reinterpret byte-aligned narrow-element tensors as wider ints for vectorized loads/stores."""
    es = x.element_size()
    if es >= 8:
        return x, y, n_cols, row_stride
    x_ptr = x.data_ptr()
    y_ptr = y.data_ptr()
    n_cols_bytes = n_cols * es
    row_stride_bytes = row_stride * es
    offset_bytes = x.storage_offset() * es
    outer_strides = x.stride()[:-1]
    for width, wide_dtype in _WIDEN_DTYPES:
        if (
            width > es
            and x_ptr % width == 0
            and y_ptr % width == 0
            and offset_bytes % width == 0
            and n_cols_bytes % width == 0
            and row_stride_bytes % width == 0
            and all((st * es) % width == 0 for st in outer_strides)
        ):
            factor = width // es
            return (
                x.detach().view(wide_dtype),
                y.view(wide_dtype),
                n_cols // factor,
                row_stride // factor,
            )
    return x, y, n_cols, row_stride


def _launch_row_copy(x: torch.Tensor, n_rows: int, n_cols: int, row_stride: int) -> torch.Tensor:
    y = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    x_view, y_view, copy_cols, copy_stride = _widen_copy_views(x, y, n_rows, n_cols, row_stride)
    max_tile_elems = max(1, 16384 // x_view.element_size())
    block_c = min(1024, triton.next_power_of_2(copy_cols))
    block_r = max(1, min(32, max_tile_elems // block_c))
    grid = (triton.cdiv(n_rows, block_r), triton.cdiv(copy_cols, block_c))
    _row_copy_kernel[grid](
        x_view,
        y_view,
        n_rows,
        copy_cols,
        copy_stride,
        BLOCK_R=block_r,
        BLOCK_C=block_c,
        num_warps=4,
    )
    return y


class _RowContiguous(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, n_rows, n_cols, row_stride):
        """Copy the rows of ``x`` into a contiguous tensor."""
        return _launch_row_copy(x, n_rows, n_cols, row_stride)

    @staticmethod
    def backward(ctx, grad):
        """Pass the gradient through, as the backward of ``Tensor.contiguous`` does."""
        return grad, None, None, None


def contiguous_rows(x: torch.Tensor) -> torch.Tensor:
    """Return ``x.contiguous()``, copying row-strided CUDA tensors with a 2D-tiled kernel.

    Args:
        x (torch.Tensor): Input tensor.

    Returns:
        torch.Tensor: ``x`` itself if it is contiguous, otherwise a contiguous copy.
    """
    if x.is_contiguous():
        return x
    # Dynamo cannot trace the view-bit checks below (is_neg, is_conj); under torch.compile the
    # compiler generates the copy itself.
    if torch.compiler.is_compiling():
        return x.contiguous()
    # The kernel reads the stored values, so lazy negative and conjugate views (whose values
    # PyTorch resolves at read time) and complex tensors use Tensor.contiguous.
    if not HAVE_TRITON or not x.is_cuda or x.is_neg() or x.is_conj() or x.is_complex():
        return x.contiguous()
    layout = _row_layout(x)
    if layout is None:
        return x.contiguous()
    if not x.requires_grad or not torch.is_grad_enabled():
        return _launch_row_copy(x, *layout)
    return _RowContiguous.apply(x, *layout)


class _CatLastDim(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, b):
        """``torch.cat((a, b), -1)``."""
        ctx.split = a.size(-1)
        return torch.cat((a, b), -1)

    @staticmethod
    def backward(ctx, grad):
        """The two halves of ``grad``, each copied to contiguous memory with ``contiguous_rows``."""
        grad_a = contiguous_rows(grad[..., : ctx.split]) if ctx.needs_input_grad[0] else None
        grad_b = contiguous_rows(grad[..., ctx.split :]) if ctx.needs_input_grad[1] else None
        return grad_a, grad_b


def cat_last_dim(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Return ``torch.cat((a, b), -1)`` whose backward gives contiguous input gradients.

    The backward of ``torch.cat`` returns column slices of the output gradient. Consumers that
    need contiguous gradients, such as Transformer Engine's normalization backward, then copy
    each slice with PyTorch's strided copy kernel. Here the backward copies them with the
    vectorized ``contiguous_rows`` instead. Forward values and gradients are the same as with
    ``torch.cat``.

    Args:
        a (torch.Tensor): First input.
        b (torch.Tensor): Second input, with the same shape as ``a`` except in the last dimension.

    Returns:
        torch.Tensor: The concatenation of ``a`` and ``b`` along the last dimension.
    """
    if not (HAVE_TRITON and a.is_cuda and torch.is_grad_enabled()):
        return torch.cat((a, b), -1)
    # With different dtypes torch.cat promotes the output, and its backward casts each gradient
    # slice back to the input's dtype (a complex gradient to a real input takes the real part).
    # This backward does not, so such inputs use torch.cat.
    if a.dtype != b.dtype or a.is_complex():
        return torch.cat((a, b), -1)
    if not (a.requires_grad or b.requires_grad):
        return torch.cat((a, b), -1)
    return _CatLastDim.apply(a, b)
