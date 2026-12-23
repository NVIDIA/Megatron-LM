# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""RMSNorm with one output per reader; its backward adds the readers' gradients.

A normalized tensor that several ops read (for example the MoE layer input: token dispatch,
router and shared-expert fc1) gets its gradients summed by autograd, one elementwise add per
extra reader, before the norm backward runs. ``multi_read_rmsnorm`` returns one output for each
reader instead. The outputs share one storage, so the forward is the same as one RMSNorm. In
backward each reader's gradient arrives separately, and one kernel adds them in FP32 inside the
RMSNorm backward. With ``return_residual``, it also adds the gradient of the residual branch
(the input that the caller adds back after the block), like ``fused_residual_rmsnorm``.

The sum is rounded once, so the input gradient is not bitwise identical to autograd's
sequential adds. The weight gradient comes from a fixed-order reduction and is deterministic.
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

_MAX_READS = 3
_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


@triton.jit
def _rmsnorm_fwd_kernel(
    x_ptr,
    w_ptr,
    y_ptr,
    rstd_ptr,
    num_rows,
    hidden,
    eps,
    ZERO_CENTERED: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """One program per row: y = x * rstd * w (w + 1 with zero-centered gamma)."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_H)
    mask = cols < hidden
    x = tl.load(x_ptr + row * hidden + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    if ZERO_CENTERED:
        w = w + 1.0
    rstd = 1.0 / tl.sqrt(tl.sum(x * x, axis=0) / hidden + eps)
    tl.store(rstd_ptr + row, rstd)
    tl.store(y_ptr + row * hidden + cols, (x * rstd * w).to(y_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _rmsnorm_bwd_multi_read_kernel(
    x_ptr,
    w_ptr,
    rstd_ptr,
    g0_ptr,
    g1_ptr,
    g2_ptr,
    res_ptr,
    dx_ptr,
    dw_partial_ptr,
    num_rows,
    hidden,
    NUM_READS: tl.constexpr,
    HAS_RES: tl.constexpr,
    ZERO_CENTERED: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Persistent programs over rows.

    g = sum of the NUM_READS reader gradients (FP32), then the RMSNorm backward
    dx = rstd * (w * g - xhat * mean(w * g * xhat)) (+ the residual-branch gradient), and the
    per-program partial weight gradient sum(g * xhat), reduced by the caller in fixed order.
    """
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)
    cols = tl.arange(0, BLOCK_H)
    mask = cols < hidden
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    if ZERO_CENTERED:
        w = w + 1.0
    dw_acc = tl.zeros([BLOCK_H], dtype=tl.float32)
    for row in range(pid, num_rows, num_programs):
        offsets = row.to(tl.int64) * hidden + cols
        x = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.load(rstd_ptr + row)
        g = tl.load(g0_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        if NUM_READS > 1:
            g += tl.load(g1_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        if NUM_READS > 2:
            g += tl.load(g2_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        xhat = x * rstd
        wg = w * g
        c = tl.sum(wg * xhat, axis=0) / hidden
        dx = rstd * (wg - xhat * c)
        if HAS_RES:
            dx += tl.load(res_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        tl.store(dx_ptr + offsets, dx.to(dx_ptr.dtype.element_ty), mask=mask)
        dw_acc += g * xhat
    tl.store(dw_partial_ptr + pid.to(tl.int64) * hidden + cols, dw_acc, mask=mask)


def _block_h(hidden: int) -> int:
    return triton.next_power_of_2(hidden)


def _num_warps(block_h: int) -> int:
    return 4 if block_h <= 2048 else (8 if block_h <= 8192 else 16)


def _num_bwd_programs(device: torch.device, num_rows: int) -> int:
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    return max(1, min(num_rows, 2 * sms))


class _MultiReadRMSNorm(torch.autograd.Function):
    """RMSNorm forward with ``num_reads`` aliasing outputs (+ the residual branch)."""

    @staticmethod
    def forward(ctx, x, weight, eps, zero_centered, num_reads, return_residual):
        """Normalize ``x``; return ``num_reads`` outputs of one storage (+ ``x``)."""
        hidden = x.shape[-1]
        x2 = x.reshape(-1, hidden)
        if not x2.is_contiguous():
            x2 = x2.contiguous()
        num_rows = x2.shape[0]
        y = torch.empty_like(x2)
        rstd = torch.empty(num_rows, device=x.device, dtype=torch.float32)
        block_h = _block_h(hidden)
        if num_rows > 0:
            _rmsnorm_fwd_kernel[(num_rows,)](
                x2,
                weight,
                y,
                rstd,
                num_rows,
                hidden,
                eps,
                ZERO_CENTERED=zero_centered,
                BLOCK_H=block_h,
                num_warps=_num_warps(block_h),
            )
        ctx.save_for_backward(x2, weight, rstd)
        ctx.zero_centered = zero_centered
        ctx.num_reads = num_reads
        ctx.return_residual = return_residual
        ctx.x_shape = x.shape
        ctx.set_materialize_grads(False)
        y = y.view(x.shape)
        outputs = tuple(y.view(x.shape) for _ in range(num_reads))
        if return_residual:
            outputs += (x.view(x.shape),)
        return outputs

    @staticmethod
    def backward(ctx, *grads):
        """One kernel: sum of the reader gradients, RMSNorm backward and residual add."""
        x2, weight, rstd = ctx.saved_tensors
        hidden = x2.shape[-1]
        num_rows = x2.shape[0]
        reads = [g for g in grads[: ctx.num_reads] if g is not None]
        res = grads[ctx.num_reads] if ctx.return_residual else None
        reads = [g.reshape(-1, hidden).contiguous() for g in reads]
        if res is not None:
            res = res.reshape(-1, hidden).contiguous()
        if not reads:
            dx = None if res is None else res.view(ctx.x_shape)
            return dx, None, None, None, None, None
        dx = torch.empty_like(x2)
        num_programs = _num_bwd_programs(x2.device, num_rows)
        dw_partial = torch.empty(num_programs, hidden, device=x2.device, dtype=torch.float32)
        padded = reads + [reads[0]] * (_MAX_READS - len(reads))
        block_h = _block_h(hidden)
        _rmsnorm_bwd_multi_read_kernel[(num_programs,)](
            x2,
            weight,
            rstd,
            padded[0],
            padded[1],
            padded[2],
            res if res is not None else reads[0],
            dx,
            dw_partial,
            num_rows,
            hidden,
            NUM_READS=len(reads),
            HAS_RES=res is not None,
            ZERO_CENTERED=ctx.zero_centered,
            BLOCK_H=block_h,
            num_warps=_num_warps(block_h),
        )
        dw = dw_partial.sum(dim=0).to(weight.dtype)
        return dx.view(ctx.x_shape), dw, None, None, None, None


def can_use_multi_read_rmsnorm(x: torch.Tensor, weight: torch.Tensor, num_reads: int) -> bool:
    """True if the Triton kernels support this input."""
    return (
        HAVE_TRITON
        and x.is_cuda
        and x.dtype in _SUPPORTED_DTYPES
        and weight.dtype in _SUPPORTED_DTYPES
        and weight.dim() == 1
        and weight.shape[0] == x.shape[-1]
        and 1 <= num_reads <= _MAX_READS
        and x.shape[-1] <= 65536
    )


def multi_read_rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    num_reads: int,
    zero_centered_gamma: bool = False,
    return_residual: bool = False,
) -> Tuple[torch.Tensor, ...]:
    """RMSNorm of ``x`` returned once per reader (``num_reads`` outputs, one storage).

    Give each reader its own output: autograd then hands each reader's gradient to this
    function's backward separately, which adds them in FP32 inside the RMSNorm backward kernel
    instead of with separate elementwise adds. With ``return_residual``, ``x`` is also returned
    as the last output, and the gradient of that residual branch is added in the same kernel.

    Readers must not modify their output in place.
    """
    if not can_use_multi_read_rmsnorm(x, weight, num_reads):
        raise ValueError("multi_read_rmsnorm: unsupported input (see can_use_multi_read_rmsnorm)")
    return _MultiReadRMSNorm.apply(
        x, weight, float(eps), bool(zero_centered_gamma), int(num_reads), bool(return_residual)
    )


def rmsnorm_module_supports_multi_read(norm: torch.nn.Module) -> bool:
    """True if ``norm`` is an RMSNorm module whose forward ``multi_read_rmsnorm`` can replace:
    a 1-D weight, no bias and a float ``eps``."""
    weight = getattr(norm, "weight", None)
    return (
        isinstance(weight, torch.Tensor)
        and weight.dim() == 1
        and getattr(norm, "bias", None) is None
        and isinstance(getattr(norm, "eps", None), float)
    )


def multi_read_rmsnorm_module(
    norm: torch.nn.Module,
    x: torch.Tensor,
    num_reads: int,
    zero_centered_gamma: bool = False,
    return_residual: bool = False,
) -> Optional[Tuple[torch.Tensor, ...]]:
    """``multi_read_rmsnorm`` with the weight and ``eps`` of the RMSNorm module ``norm``.

    ``norm`` must pass ``rmsnorm_module_supports_multi_read``. Its ``zero_centered_gamma``
    attribute, if it has one, overrides the argument. Returns ``None`` if the kernels do not
    support this input (the caller then runs ``norm`` itself).
    """
    weight = norm.weight
    if weight.dtype != x.dtype or not can_use_multi_read_rmsnorm(x, weight, num_reads):
        return None
    return multi_read_rmsnorm(
        x,
        weight,
        norm.eps,
        num_reads,
        zero_centered_gamma=getattr(norm, "zero_centered_gamma", zero_centered_gamma),
        return_residual=return_residual,
    )


__all__ = [
    "multi_read_rmsnorm",
    "multi_read_rmsnorm_module",
    "can_use_multi_read_rmsnorm",
    "rmsnorm_module_supports_multi_read",
]
