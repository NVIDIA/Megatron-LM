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
_BATCH_SIZE = 32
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


@triton.jit
def _accum_zeros_one(ptr, n, pid, grid_x, stride, step, idx: tl.constexpr, BLOCK: tl.constexpr):
    acc = tl.zeros((), dtype=tl.int64)
    if n > 0:
        base = ((pid + idx * step) % grid_x) * BLOCK
        while base < n:
            offsets = base + tl.arange(0, BLOCK)
            mask = offsets < n
            x = tl.load(ptr + offsets, mask=mask, other=1.0, eviction_policy="evict_first")
            acc += tl.sum((x == 0.0).to(tl.int32), axis=0).to(tl.int64)
            base += stride
    return acc


@triton.jit
def _count_zeros_batch32_kernel(  # pylint: disable=too-many-arguments,too-many-locals
    out_ptr,
    grid_x,
    step,
    p0,
    n0,
    p1,
    n1,
    p2,
    n2,
    p3,
    n3,
    p4,
    n4,
    p5,
    n5,
    p6,
    n6,
    p7,
    n7,
    p8,
    n8,
    p9,
    n9,
    p10,
    n10,
    p11,
    n11,
    p12,
    n12,
    p13,
    n13,
    p14,
    n14,
    p15,
    n15,
    p16,
    n16,
    p17,
    n17,
    p18,
    n18,
    p19,
    n19,
    p20,
    n20,
    p21,
    n21,
    p22,
    n22,
    p23,
    n23,
    p24,
    n24,
    p25,
    n25,
    p26,
    n26,
    p27,
    n27,
    p28,
    n28,
    p29,
    n29,
    p30,
    n30,
    p31,
    n31,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    stride = (grid_x + tl.zeros((), dtype=tl.int64)) * BLOCK
    acc = _accum_zeros_one(p0, n0, pid, grid_x, stride, step, 0, BLOCK)
    acc += _accum_zeros_one(p1, n1, pid, grid_x, stride, step, 1, BLOCK)
    acc += _accum_zeros_one(p2, n2, pid, grid_x, stride, step, 2, BLOCK)
    acc += _accum_zeros_one(p3, n3, pid, grid_x, stride, step, 3, BLOCK)
    acc += _accum_zeros_one(p4, n4, pid, grid_x, stride, step, 4, BLOCK)
    acc += _accum_zeros_one(p5, n5, pid, grid_x, stride, step, 5, BLOCK)
    acc += _accum_zeros_one(p6, n6, pid, grid_x, stride, step, 6, BLOCK)
    acc += _accum_zeros_one(p7, n7, pid, grid_x, stride, step, 7, BLOCK)
    acc += _accum_zeros_one(p8, n8, pid, grid_x, stride, step, 8, BLOCK)
    acc += _accum_zeros_one(p9, n9, pid, grid_x, stride, step, 9, BLOCK)
    acc += _accum_zeros_one(p10, n10, pid, grid_x, stride, step, 10, BLOCK)
    acc += _accum_zeros_one(p11, n11, pid, grid_x, stride, step, 11, BLOCK)
    acc += _accum_zeros_one(p12, n12, pid, grid_x, stride, step, 12, BLOCK)
    acc += _accum_zeros_one(p13, n13, pid, grid_x, stride, step, 13, BLOCK)
    acc += _accum_zeros_one(p14, n14, pid, grid_x, stride, step, 14, BLOCK)
    acc += _accum_zeros_one(p15, n15, pid, grid_x, stride, step, 15, BLOCK)
    acc += _accum_zeros_one(p16, n16, pid, grid_x, stride, step, 16, BLOCK)
    acc += _accum_zeros_one(p17, n17, pid, grid_x, stride, step, 17, BLOCK)
    acc += _accum_zeros_one(p18, n18, pid, grid_x, stride, step, 18, BLOCK)
    acc += _accum_zeros_one(p19, n19, pid, grid_x, stride, step, 19, BLOCK)
    acc += _accum_zeros_one(p20, n20, pid, grid_x, stride, step, 20, BLOCK)
    acc += _accum_zeros_one(p21, n21, pid, grid_x, stride, step, 21, BLOCK)
    acc += _accum_zeros_one(p22, n22, pid, grid_x, stride, step, 22, BLOCK)
    acc += _accum_zeros_one(p23, n23, pid, grid_x, stride, step, 23, BLOCK)
    acc += _accum_zeros_one(p24, n24, pid, grid_x, stride, step, 24, BLOCK)
    acc += _accum_zeros_one(p25, n25, pid, grid_x, stride, step, 25, BLOCK)
    acc += _accum_zeros_one(p26, n26, pid, grid_x, stride, step, 26, BLOCK)
    acc += _accum_zeros_one(p27, n27, pid, grid_x, stride, step, 27, BLOCK)
    acc += _accum_zeros_one(p28, n28, pid, grid_x, stride, step, 28, BLOCK)
    acc += _accum_zeros_one(p29, n29, pid, grid_x, stride, step, 29, BLOCK)
    acc += _accum_zeros_one(p30, n30, pid, grid_x, stride, step, 30, BLOCK)
    acc += _accum_zeros_one(p31, n31, pid, grid_x, stride, step, 31, BLOCK)
    if acc > 0:
        tl.atomic_add(out_ptr, acc)


def _launch_single_run(rep: torch.Tensor, start: int, end: int, out: torch.Tensor) -> None:
    n = end - start
    src = rep.as_strided((n,), (1,), start)
    grid_x = min(triton.cdiv(n, _BLOCK), _MAX_CTAS)
    stride = grid_x * _BLOCK
    _count_zeros_kernel[(grid_x,)](src, out, n, stride, BLOCK=_BLOCK, num_warps=4)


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
    by_dtype = {}
    for rep, start, end in runs:
        by_dtype.setdefault(rep.dtype, []).append((rep, start, end))

    for group in by_dtype.values():
        n_runs = len(group)
        for batch_start in range(0, n_runs, _BATCH_SIZE):
            chunk = group[batch_start : batch_start + _BATCH_SIZE]
            if len(chunk) == 1:
                rep, start, end = chunk[0]
                _launch_single_run(rep, start, end, out)
                continue
            views = [rep.as_strided((end - start,), (1,), start) for rep, start, end in chunk]
            total_n = sum(v.numel() for v in views)
            grid_x = min(max(len(views), triton.cdiv(total_n, _BLOCK)), _MAX_CTAS)
            step = max(1, grid_x // len(views))
            dummy = views[0]
            flat_args = []
            for idx in range(_BATCH_SIZE):
                if idx < len(views):
                    flat_args.append(views[idx])
                    flat_args.append(views[idx].numel())
                else:
                    flat_args.append(dummy)
                    flat_args.append(0)
            _count_zeros_batch32_kernel[(grid_x,)](
                out, grid_x, step, *flat_args, BLOCK=_BLOCK, num_warps=4
            )

    for t in fallback:
        out.add_(t.numel() - torch.count_nonzero(t))

    return out
