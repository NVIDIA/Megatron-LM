# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Vectorized in-place mixed-dtype addition (BF16/FP16 += FP32).

PyTorch's ``torch._foreach_add_`` falls back to per-tensor unvectorized
``unrolled_elementwise_kernel<CUDAFunctor_add<float>, LoadWithCast, StoreWithCast>``
when destination and source dtypes differ (e.g., BF16 ``main_grad`` accumulated with
FP32 GTP reduce-scatter outputs). This Triton kernel performs the exact same FP32
addition and single destination cast with 16-byte vectorized memory accesses.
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
_LOW_PRECISION_DTYPES = (torch.bfloat16, torch.float16)


@triton.jit
def _add_inplace_mixed_kernel(dst_ptr, src_ptr, n, BLOCK: tl.constexpr):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    d = tl.load(dst_ptr + offsets, mask=mask, eviction_policy="evict_first")
    s = tl.load(src_ptr + offsets, mask=mask, eviction_policy="evict_first")
    out = (d.to(tl.float32) + s.to(tl.float32)).to(d.dtype)
    tl.store(dst_ptr + offsets, out, mask=mask, cache_modifier=".cs")


def _can_use_triton_mixed_add(dst: torch.Tensor, src: torch.Tensor) -> bool:
    return (
        HAVE_TRITON
        and dst.is_cuda
        and src.is_cuda
        and dst.is_contiguous()
        and src.is_contiguous()
        and dst.numel() > 0
        and dst.numel() == src.numel()
        and dst.dtype in _LOW_PRECISION_DTYPES
        and src.dtype == torch.float32
    )


def add_inplace_mixed_dtype(dsts: Sequence[torch.Tensor], srcs: Sequence[torch.Tensor]) -> None:
    """In-place ``dst += src`` using vectorized Triton for BF16/FP16 += FP32.

    Adjacent contiguous pairs that abut in both destination and source storage are coalesced
    into a single launch. Same-dtype pairs delegate to ``torch._foreach_add_`` / ``Tensor.add_``.
    """
    assert len(dsts) == len(srcs)
    if not dsts:
        return

    triton_pairs = []
    same_dsts = []
    same_srcs = []
    other_pairs = []

    for d, s in zip(dsts, srcs):
        if _can_use_triton_mixed_add(d, s):
            triton_pairs.append((d, s))
        elif d.dtype == s.dtype:
            same_dsts.append(d)
            same_srcs.append(s)
        else:
            other_pairs.append((d, s))

    if triton_pairs:
        # Coalesce pairs that are strictly adjacent in both dst and src storages.
        entries = [
            (
                d.untyped_storage().data_ptr(),
                d.dtype,
                d.storage_offset(),
                s.untyped_storage().data_ptr(),
                s.storage_offset(),
                d.numel(),
                d,
                s,
            )
            for d, s in triton_pairs
        ]
        entries.sort(key=lambda e: (e[0], str(e[1]), e[2]))
        runs = []
        for d_ptr, d_dtype, d_off, s_ptr, s_off, numel, d, s in entries:
            if (
                runs
                and runs[-1][0] == d_ptr
                and runs[-1][1] == d_dtype
                and runs[-1][2] == d_off
                and runs[-1][3] == s_ptr
                and runs[-1][4] == s_off
            ):
                runs[-1][2] = d_off + numel
                runs[-1][4] = s_off + numel
                runs[-1][5] += numel
            else:
                runs.append(
                    [d_ptr, d_dtype, d_off + numel, s_ptr, s_off + numel, numel, d, d_off, s, s_off]
                )

        for _, _, _, _, _, n, d_rep, d_start, s_rep, s_start in runs:
            d_view = d_rep.as_strided((n,), (1,), d_start)
            s_view = s_rep.as_strided((n,), (1,), s_start)
            grid = (triton.cdiv(n, _BLOCK),)
            _add_inplace_mixed_kernel[grid](d_view, s_view, n, BLOCK=_BLOCK, num_warps=4)

    if len(same_dsts) == 1:
        same_dsts[0].add_(same_srcs[0])
    elif same_dsts:
        torch._foreach_add_(same_dsts, same_srcs)

    for d, s in other_pairs:
        d.add_(s)
