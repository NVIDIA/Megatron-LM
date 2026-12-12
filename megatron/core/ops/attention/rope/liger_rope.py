# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Adapt the released paired Liger kernel to dense Megatron Q/K and shared angles."""

from collections.abc import Callable

import torch
from torch import Tensor


class _PrivateOutputGrad(torch.autograd.Function):
    """Liger rotates its incoming gradients in place; they may belong to another consumer."""

    @staticmethod
    def forward(ctx, output):
        return output

    @staticmethod
    def backward(ctx, grad):
        # Return private storage in the BSHD layout used by the kernel.
        return grad.transpose(1, 2).clone(memory_format=torch.contiguous_format).transpose(1, 2)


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

    # Q and K are often views into one QKV allocation. Liger writes its inputs, even
    # when B=1 makes a layout conversion a no-op; contiguous() alone is not sufficient.
    def private_bhsd(x: Tensor) -> Tensor:
        return x.transpose(0, 1).clone(memory_format=torch.contiguous_format).transpose(1, 2)

    angles = freqs[:, 0, 0, : width // 2]
    cos = (angles.cos() * mscale).to(q.dtype)
    sin = (angles.sin() * mscale).to(q.dtype)
    q_out, k_out = kernel(private_bhsd(q), private_bhsd(k), cos, sin, None, 1, width)
    return (
        _PrivateOutputGrad.apply(q_out).permute(2, 0, 1, 3).contiguous(),
        _PrivateOutputGrad.apply(k_out).permute(2, 0, 1, 3).contiguous(),
    )
