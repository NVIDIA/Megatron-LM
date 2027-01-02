# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Four 2048-channel BF16 residual streams for Qwen4-35B-A3B training.

The read gate is recomputed from its logits in backward. The write gate uses a
row-local reduction so neither pass materializes four copies of the update.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _bf(v):
    return v.to(tl.bfloat16).to(tl.float32)


@triton.jit
def _mix_fwd(U, N, Y, BLOCK: tl.constexpr):
    # One CTA owns BLOCK consecutive channels of all four streams.
    pos = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    origin = (pos // 2048) * 8192 + pos % 2048
    total = tl.zeros((BLOCK,), tl.float32)
    for i in tl.static_range(4):
        col = origin + 2048 * i
        g = _bf(tl.sigmoid(tl.load(U + col).to(tl.float32)))
        n = tl.load(N + col).to(tl.float32)
        total += _bf(g * n)
    tl.store(Y + pos, total * 0.25)


@triton.jit
def _mix_bwd(U, N, DY, DU, DN, BLOCK: tl.constexpr):
    # Recompute the gates to avoid writing and retaining a full-width activation.
    col = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    pos = (col // 8192) * 2048 + col % 2048
    g = _bf(tl.sigmoid(tl.load(U + col).to(tl.float32)))
    n = tl.load(N + col).to(tl.float32)
    d = _bf(tl.load(DY + pos).to(tl.float32) * 0.25)
    dg = _bf(d * n)
    # Preserve CUDA BF16 sigmoid_backward's scalar operator boundaries.
    du = _bf(dg * _bf(1.0 - g)) * g
    tl.store(DU + col, du)
    tl.store(DN + col, d * g)


@triton.jit
def _inject_fwd(R, W, X, Y, BLOCK: tl.constexpr):
    row = tl.program_id(0) // (2048 // BLOCK)
    ch = (tl.program_id(0) % (2048 // BLOCK)) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + row * 2048 + ch).to(tl.float32)
    for i in tl.static_range(4):
        col = row * 8192 + i * 2048 + ch
        r = tl.load(R + col).to(tl.float32)
        w = tl.load(W + row * 4 + i).to(tl.float32)
        tl.store(Y + col, r + _bf(w * x))


@triton.jit
def _inject_bwd(W, X, DY, DW, DX):
    # A row-local reduction avoids temporary full-width products and atomics.
    row = tl.program_id(0)
    ch = tl.arange(0, 2048)
    x = tl.load(X + row * 2048 + ch).to(tl.float32)
    dx = tl.zeros((2048,), tl.float32)
    for i in tl.static_range(4):
        w = tl.load(W + row * 4 + i).to(tl.float32)
        d = tl.load(DY + row * 8192 + i * 2048 + ch).to(tl.float32)
        dx += _bf(d * w)
        tl.store(DW + row * 4 + i, tl.sum(_bf(d * x), axis=0))
    tl.store(DX + row * 2048 + ch, dx)


def _check_inputs(streams, *operands):
    if not (
        streams.ndim == 3
        and streams.size(-1) == 8192
        and 0 < streams.numel() < 2**31
        and streams.is_cuda
        and streams.device.index == torch.cuda.current_device()
        and all(
            t.shape == (*streams.shape[:-1], width)
            and t.device == streams.device
            and t.dtype == torch.bfloat16
            and t.is_contiguous()
            for t, width in ((streams, 8192), *operands)
        )
    ):
        raise ValueError("Expected contiguous BF16 CUDA inputs with four 2048-channel streams.")


class MixStreams(torch.autograd.Function):
    """Apply the read gate and average four streams."""

    @staticmethod
    def forward(ctx, up, normalized):
        _check_inputs(normalized, (up, 8192))
        ctx.save_for_backward(up, normalized)
        out = up.new_empty((*up.shape[:-1], 2048))
        _mix_fwd[(out.numel() // 512,)](
            up, normalized, out, 512, num_warps=4, enable_fp_fusion=False
        )
        return out

    @staticmethod
    def backward(ctx, grad):
        up, normalized = ctx.saved_tensors
        if torch.is_grad_enabled():
            gate = up.sigmoid()
            d = (grad / 4).unsqueeze(-2).expand(*grad.shape[:-1], 4, 2048).flatten(-2)
            return (d * normalized) * (1.0 - gate) * gate, d * gate
        du = torch.empty_like(up)
        dn = torch.empty_like(normalized)
        _mix_bwd[(up.numel() // 1024,)](
            up, normalized, grad.contiguous(), du, dn, 1024, num_warps=4, enable_fp_fusion=False
        )
        return du, dn


class InjectStreams(torch.autograd.Function):
    """Accumulate the gated update into each residual stream."""

    @staticmethod
    def forward(ctx, residual, inject, x):
        _check_inputs(residual, (inject, 4), (x, 2048))
        ctx.save_for_backward(inject, x)
        out = torch.empty_like(residual)
        _inject_fwd[(x.numel() // 512,)](
            residual, inject, x, out, 512, num_warps=4, enable_fp_fusion=False
        )
        return out

    @staticmethod
    def backward(ctx, grad):
        inject, x = ctx.saved_tensors
        if torch.is_grad_enabled():
            d = grad.unflatten(-1, (4, 2048))
            return grad, (d * x.unsqueeze(-2)).sum(-1), (d * inject.unsqueeze(-1)).sum(-2)
        dw = torch.empty_like(inject)
        dx = torch.empty_like(x)
        _inject_bwd[(x.numel() // 2048,)](
            inject, x, grad.contiguous(), dw, dx, num_warps=4, enable_fp_fusion=False
        )
        return grad, dw, dx
