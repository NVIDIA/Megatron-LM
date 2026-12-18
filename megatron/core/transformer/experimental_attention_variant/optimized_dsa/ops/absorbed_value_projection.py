# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Source https://github.com/inclusionAI/megatron-lm/commit/ff74d2a351b1ba02b7144eea28ce92e48d26d5fb
# BSD-3-Clause, see LICENSE.

import torch
from torch import Tensor


class _TokenMajorValueProjection(torch.autograd.Function):
    """Per-head BMM with an interleaved output stride for both Y and dX."""

    @staticmethod
    def forward(ctx, x: Tensor, weight: Tensor) -> Tensor:
        """Write projected values in token-major order."""
        seq, batch, heads, latent = x.shape
        x_by_head = x.reshape(seq * batch, heads, latent).transpose(0, 1)
        y = x.new_empty(seq * batch, heads, weight.size(1))
        torch.bmm(x_by_head, weight.transpose(1, 2), out=y.transpose(0, 1))
        ctx.save_for_backward(x, weight)
        return y.view(seq, batch, heads, weight.size(1))

    @staticmethod
    def backward(ctx, dy: Tensor):
        """Compute requested input and weight gradients with head-wise BMM."""
        x, weight = ctx.saved_tensors
        seq, batch, heads, latent = x.shape
        dy_by_head = dy.reshape(seq * batch, heads, weight.size(1)).transpose(0, 1)
        dx = dw = None
        if ctx.needs_input_grad[0]:
            if torch.is_grad_enabled():
                # out= operations cannot build the graph for a higher-order derivative.
                dx = torch.bmm(dy_by_head, weight).transpose(0, 1).contiguous()
            else:
                dx = x.new_empty(seq * batch, heads, latent)
                torch.bmm(dy_by_head, weight, out=dx.transpose(0, 1))
            dx = dx.reshape_as(x)
        if ctx.needs_input_grad[1]:
            x_by_head = x.reshape(seq * batch, heads, latent).transpose(0, 1)
            dw = torch.bmm(dy_by_head.transpose(1, 2), x_by_head)
        return dx, dw


def project_absorbed_values(x: Tensor, weight: Tensor) -> Tensor:
    """Project each head's absorbed latent value to its output channels."""
    if (
        x.is_cuda
        and x.dtype == weight.dtype == torch.bfloat16
        and (not torch.is_autocast_enabled() or torch.get_autocast_dtype("cuda") == x.dtype)
    ):
        return _TokenMajorValueProjection.apply(x, weight)
    return torch.einsum("sbhc,hdc->sbhd", x, weight).contiguous()
