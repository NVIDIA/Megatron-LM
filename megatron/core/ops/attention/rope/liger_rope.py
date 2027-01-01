# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Apply Liger's out-of-place strided RoPE to Megatron Q/K views."""

from collections.abc import Callable

from torch import Tensor


def apply_paired_rope(
    kernel: Callable, q: Tensor, k: Tensor, freqs: Tensor, mscale: float
) -> tuple[Tensor, Tensor]:
    """Rotate [S,B,H,D] tensors with the shared, duplicated split-half [S,1,1,R] table."""
    if q.ndim != 4 or k.ndim != 4 or q.shape[:2] != k.shape[:2] or q.size(-1) != k.size(-1):
        raise ValueError("Liger paired RoPE requires aligned sequence, batch and head width")
    if q.dtype != k.dtype or q.device != k.device or freqs.device != q.device:
        raise ValueError("Liger paired RoPE requires matching Q/K dtype and colocated angles")
    if freqs.ndim != 4 or freqs.shape[:3] != (q.size(0), 1, 1) or freqs.requires_grad:
        raise ValueError("Liger paired RoPE requires shared, non-trainable [S,1,1,R] angles")
    width = freqs.size(-1)
    if width == 0 or width % 2 or width > q.size(-1):
        raise ValueError("Liger paired RoPE requires an even rotary width in (0, head_dim]")

    # Only the first half is needed. Keep the tables in FP32 until the rotation is done.
    angles = freqs[:, 0, 0, : width // 2].float()
    return kernel(q, k, angles.cos() * mscale, angles.sin() * mscale, width, 0)
