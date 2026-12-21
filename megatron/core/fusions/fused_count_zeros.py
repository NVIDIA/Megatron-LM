# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Vectorized zero-element counting over a collection of CUDA tensors.

Replaces per-parameter PyTorch ``grad.numel() - torch.count_nonzero(grad)`` loops
(which launch separate compare, bool-to-int64 cast, reduction, and 1-element
accumulation kernels per parameter) with storage-coalesced, grid-strided Triton
launches that accumulate exact ``int64`` counts directly into a single device scalar.
"""

from typing import Sequence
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

_BLOCK = 4096
_MAX_CTAS = 4096
_SUPPORTED_DTYPES = (torch.float32, torch.bfloat16, torch.float16)


@triton.jit
def _count_zeros_kernel(x_ptr, out_ptr, n, stride, BLOCK: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    acc = tl.zeros((), dtype=tl.int64)
    base = pid * BLOCK
    while base < n:
        offsets = base + tl.arange(0, BLOCK)
        mask = offsets < n
        x = tl.load(x_ptr + offsets, mask=mask, other=1.0, eviction_policy="evict_first")
        acc += tl.sum((x == 0.0).to(tl.int32), axis=0).to(tl.int64)
        base += stride
    if acc > 0:
        tl.atomic_add(out_ptr, acc)


def _coalesce_contiguous_ranges(tensors: Sequence[torch.Tensor]):
    """Merge strictly adjacent contiguous views sharing the same storage and dtype.

    Returns ``(runs, fallback)`` where each run is ``(tensor, start, end)`` describing a
    contiguous element slice in ``tensor``'s storage with zero gaps, and ``fallback`` holds
    any non-contiguous or unsupported-dtype tensors.
    """
    entries = []
    fallback = []
    for t in tensors:
        numel = t.numel()
        if numel == 0:
            continue
        if t.is_cuda and t.is_contiguous() and t.dtype in _SUPPORTED_DTYPES:
            entries.append((t.untyped_storage().data_ptr(), t.dtype, t.storage_offset(), numel, t))
        else:
            fallback.append(t)

    entries.sort(key=lambda e: (e[0], str(e[1]), e[2]))
    runs = []
    last_key = None
    for storage_ptr, dtype, start, numel, t in entries:
        if last_key == (storage_ptr, dtype) and start == runs[-1][2]:
            runs[-1][2] = start + numel
        else:
            runs.append([t, start, start + numel])
            last_key = (storage_ptr, dtype)
    return runs, fallback


def count_zeros_in_tensors(tensors: Sequence[torch.Tensor], out: torch.Tensor) -> torch.Tensor:
    """Add the exact number of zero elements across ``tensors`` into ``out`` (1-element int64).

    Semantics match ``sum(t.numel() - torch.count_nonzero(t) for t in tensors)`` bit for bit
    (``-0.0`` counts as zero; ``NaN`` and ``±inf`` count as non-zero). Safe under CUDA graph
    capture because no host synchronization or host-to-device copies are performed.
    """
    if not tensors:
        return out

    if not HAVE_TRITON or not out.is_cuda:
        for t in tensors:
            out.add_(t.numel() - torch.count_nonzero(t))
        return out

    runs, fallback = _coalesce_contiguous_ranges(tensors)
    for rep, start, end in runs:
        n = end - start
        src = rep.as_strided((n,), (1,), start)
        grid_x = min(triton.cdiv(n, _BLOCK), _MAX_CTAS)
        stride = grid_x * _BLOCK
        _count_zeros_kernel[(grid_x,)](src, out, n, stride, BLOCK=_BLOCK, num_warps=4)

    for t in fallback:
        out.add_(t.numel() - torch.count_nonzero(t))

    return out
