# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""In-place gradient buffer scaling with FP32 multiplication precision.

When ``grad_data`` is BF16/FP16 and ``scaling_factor`` is a 0-D FP32 CUDA tensor,
reshaping the scalar to ``(1,)`` to force FP32 promotion sends PyTorch through its
non-vectorized dynamic-casting ``gpu_kernel_impl`` fallback (~1 TB/s). This Triton
kernel keeps the exact same FP32 multiplication and single destination cast while
issuing 16-byte vectorized loads and streaming stores.
"""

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


@triton.jit
def _scale_inplace_fp32_kernel(x_ptr, scale_ptr, n, BLOCK: tl.constexpr):
    s = tl.load(scale_ptr).to(tl.float32)
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    x = tl.load(x_ptr + offsets, mask=mask, eviction_policy="evict_first")
    y = (x.to(tl.float32) * s).to(x.dtype)
    tl.store(x_ptr + offsets, y, mask=mask, cache_modifier=".cs")


def scale_inplace_with_fp32_precision(tensor: torch.Tensor, scaling_factor: torch.Tensor) -> None:
    """Scale ``tensor`` in-place by ``scaling_factor`` preserving FP32 multiply precision.

    For contiguous CUDA BF16/FP16/FP32 tensors and single-element FP32 CUDA factors,
    dispatches a vectorized Triton kernel that multiplies in FP32 and rounds once to
    ``tensor.dtype`` (bit-identical to ``(tensor.float() * scaling_factor).to(tensor.dtype)``).
    Falls back to PyTorch for CPU factors, non-contiguous tensors, or other dtypes.
    """
    if (
        HAVE_TRITON
        and tensor.is_cuda
        and tensor.is_contiguous()
        and tensor.numel() > 0
        and tensor.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and isinstance(scaling_factor, torch.Tensor)
        and scaling_factor.is_cuda
        and scaling_factor.numel() == 1
        and scaling_factor.dtype == torch.float32
    ):
        flat = tensor.view(-1)
        n = flat.numel()
        grid = (triton.cdiv(n, _BLOCK),)
        _scale_inplace_fp32_kernel[grid](
            flat, scaling_factor.view(-1), n, BLOCK=_BLOCK, num_warps=4
        )
        return

    buffer_scale = scaling_factor
    if isinstance(buffer_scale, torch.Tensor) and buffer_scale.is_cuda and buffer_scale.ndim == 0:
        buffer_scale = buffer_scale.reshape(1)
    tensor *= buffer_scale
