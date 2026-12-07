# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""GDN output RMSNorm/SiLU fusion preserving intermediate activation rounding."""

import math

import torch
import triton
import triton.language as tl

# The row count and the sequence length change with the token count. Triton would type each as i32
# or i64 by its value and specialize it on divisibility by 16 and on equality to 1, compiling the
# kernels again whenever that changes, so the kernels take them as unspecialized int64. The strides
# stay compile-time: they are fixed per model, and their exact values let the loads vectorize.
# _layout passes 0 for the batch stride of a flat view, which follows the sequence length.
_TOKEN_DEPENDENT_ARGS = ("rows", "sequence")

# When x or the gate does not fold its batch into the token dimension, the batch row of a program
# is its second grid index, so the kernels never divide a token index by the runtime sequence
# length. CUDA limits that grid dimension to 65535.
_MAX_BATCH_GRID = 65535


@triton.jit
def _row_offset(
    row,
    batch,
    sequence,
    HEADS: tl.constexpr,
    STRIDE_B: tl.constexpr,
    STRIDE_S: tl.constexpr,
    STRIDE_H: tl.constexpr,
    FLAT_TOKENS: tl.constexpr,
    BATCH_GRID: tl.constexpr,
):
    """Address logical [batch, sequence, head] rows without copying tensor views.

    With BATCH_GRID, ``row`` counts the rows of batch row ``batch``; otherwise every view is flat
    and ``row`` counts the rows from the start of the view. The token offsets are 64-bit, as a
    token's stride times the token count can pass 2**31.
    """
    token = (row // HEADS).to(tl.int64)
    if BATCH_GRID and FLAT_TOKENS:
        # The batch stride of a flat view follows the sequence length, so it is not passed.
        offset = (batch.to(tl.int64) * sequence + token) * STRIDE_S
    elif BATCH_GRID:
        offset = batch.to(tl.int64) * STRIDE_B + token * STRIDE_S
    else:
        offset = token * STRIDE_S
    return offset + (row % HEADS) * STRIDE_H


@triton.jit(do_not_specialize=_TOKEN_DEPENDENT_ARGS)
def gated_norm_fwd(
    x,
    gate,
    weight,
    out,
    rstd,
    rows: tl.int64,
    HEADS: tl.constexpr,
    D: tl.constexpr,
    sequence: tl.int64,
    X_STRIDES: tl.constexpr,
    GATE_STRIDES: tl.constexpr,
    X_FLAT_TOKENS: tl.constexpr,
    GATE_FLAT_TOKENS: tl.constexpr,
    BATCH_GRID: tl.constexpr,
    EPS: tl.constexpr,
    ZERO_CENTERED: tl.constexpr,
    BT: tl.constexpr,
):
    """Apply output RMSNorm and SiLU gating."""
    row = tl.program_id(0) * BT + tl.arange(0, BT)
    d = tl.arange(0, D)
    if BATCH_GRID:
        batch = tl.program_id(1)
        bound = sequence * HEADS
        flat_row = batch.to(tl.int64) * bound + row
    else:
        batch = 0
        bound = rows
        flat_row = row
    # 64-bit, as the row count times D can pass 2**31.
    off = flat_row.to(tl.int64)[:, None] * D + d[None, :]
    if X_FLAT_TOKENS and X_STRIDES[1] == HEADS * D and X_STRIDES[2] == D and X_STRIDES[3] == 1:
        xoff = off
    else:
        xrow = _row_offset(
            row,
            batch,
            sequence,
            HEADS,
            X_STRIDES[0],
            X_STRIDES[1],
            X_STRIDES[2],
            X_FLAT_TOKENS,
            BATCH_GRID,
        )
        xoff = xrow[:, None] + d[None, :] * X_STRIDES[3]
    xv = tl.load(x + xoff, row[:, None] < bound, 0).to(tl.float32)
    w = tl.load(weight + d).to(tl.float32)
    if ZERO_CENTERED:
        w += 1
    inv = tl.rsqrt(tl.sum(xv * xv, 1) / D + EPS)
    # TE materializes RMSNorm in the activation dtype before FP32 gating.
    norm = (xv * inv[:, None] * w[None, :]).to(x.dtype.element_ty).to(tl.float32)
    grow = _row_offset(
        row,
        batch,
        sequence,
        HEADS,
        GATE_STRIDES[0],
        GATE_STRIDES[1],
        GATE_STRIDES[2],
        GATE_FLAT_TOKENS,
        BATCH_GRID,
    )
    goff = grow[:, None] + d[None, :] * GATE_STRIDES[3]
    gv = tl.load(gate + goff, row[:, None] < bound, 0).to(tl.float32)
    result = norm * (gv * tl.sigmoid(gv))
    tl.store(out + off, result, row[:, None] < bound)
    tl.store(rstd + flat_row, inv, row < bound)


@triton.jit(do_not_specialize=_TOKEN_DEPENDENT_ARGS)
def gated_norm_bwd(
    x,
    gate,
    weight,
    rstd,
    dy,
    dx,
    dgate,
    dw_partial,
    rows: tl.int64,
    HEADS: tl.constexpr,
    D: tl.constexpr,
    sequence: tl.int64,
    X_STRIDES: tl.constexpr,
    GATE_STRIDES: tl.constexpr,
    X_FLAT_TOKENS: tl.constexpr,
    GATE_FLAT_TOKENS: tl.constexpr,
    BATCH_GRID: tl.constexpr,
    ZERO_CENTERED: tl.constexpr,
    BT: tl.constexpr,
):
    """Differentiate output RMSNorm and SiLU gating."""
    row = tl.program_id(0) * BT + tl.arange(0, BT)
    d = tl.arange(0, D)
    if BATCH_GRID:
        batch = tl.program_id(1)
        bound = sequence * HEADS
        flat_row = batch.to(tl.int64) * bound + row
        tile = batch.to(tl.int64) * tl.num_programs(0) + tl.program_id(0)
    else:
        batch = 0
        bound = rows
        flat_row = row
        tile = tl.program_id(0)
    # 64-bit, as the row count times D can pass 2**31.
    off = flat_row.to(tl.int64)[:, None] * D + d[None, :]
    if X_FLAT_TOKENS and X_STRIDES[1] == HEADS * D and X_STRIDES[2] == D and X_STRIDES[3] == 1:
        xoff = off
    else:
        xrow = _row_offset(
            row,
            batch,
            sequence,
            HEADS,
            X_STRIDES[0],
            X_STRIDES[1],
            X_STRIDES[2],
            X_FLAT_TOKENS,
            BATCH_GRID,
        )
        xoff = xrow[:, None] + d[None, :] * X_STRIDES[3]
    xv = tl.load(x + xoff, row[:, None] < bound, 0).to(tl.float32)
    w = tl.load(weight + d).to(tl.float32)
    if ZERO_CENTERED:
        w += 1
    inv = tl.load(rstd + flat_row, row < bound, 0)
    xn = xv * inv[:, None]
    norm = (xn * w[None, :]).to(x.dtype.element_ty).to(tl.float32)
    grad = tl.load(dy + off, row[:, None] < bound, 0).to(tl.float32)
    grow = _row_offset(
        row,
        batch,
        sequence,
        HEADS,
        GATE_STRIDES[0],
        GATE_STRIDES[1],
        GATE_STRIDES[2],
        GATE_FLAT_TOKENS,
        BATCH_GRID,
    )
    goff = grow[:, None] + d[None, :] * GATE_STRIDES[3]
    gv = tl.load(gate + goff, row[:, None] < bound, 0).to(tl.float32)
    sig = tl.sigmoid(gv)
    grad_norm = (grad * (gv * sig)).to(x.dtype.element_ty).to(tl.float32)
    grad_gate = (grad * norm) * (sig * (1 + gv * (1 - sig)))
    weighted_grad = grad_norm * w[None, :]
    dot = tl.sum(weighted_grad * xn, 1) / D
    grad_x = (weighted_grad - xn * dot[:, None]) * inv[:, None]
    tl.store(dx + off, grad_x, row[:, None] < bound)
    tl.store(dgate + off, grad_gate, row[:, None] < bound)
    dw = tl.sum(tl.where(row[:, None] < bound, grad_norm * xn, 0), 0)
    tl.store(dw_partial + tile.to(tl.int64) * D + d, dw)


def _layout(view: torch.Tensor) -> tuple[tuple[int, ...], bool]:
    """Return the strides the kernels take for a [batch, sequence, head, dimension] view.

    A view is flat when its batch folds into the token dimension. The kernels then ignore its batch
    stride, which follows the token count, so it is passed as 0.
    """
    batch, sequence = view.shape[:2]
    strides = view.stride()
    flat = batch == 1 or strides[0] == sequence * strides[1]
    return ((0, *strides[1:]) if flat else strides), flat


def _grid(batch: int, sequence: int, heads: int, batch_grid: bool, bt: int) -> tuple[int, ...]:
    """Return the launch grid: tiles of ``bt`` rows, and the batch row with ``batch_grid``.

    Without ``batch_grid`` the tiles cover all rows. With it, they cover the rows of one batch row,
    so a tile never spans two batch rows.
    """
    if batch_grid:
        return (triton.cdiv(sequence * heads, bt), batch)
    return (triton.cdiv(batch * sequence * heads, bt),)


def forward_impl(
    x: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    zero_centered: bool = False,
    bt: int = 4,
    warps: int = 2,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Normalize and gate [batch, sequence, head, dimension] tensor views."""
    batch, sequence, heads, d = x.shape
    rows = batch * sequence * heads
    x_strides, x_flat = _layout(x)
    gate_strides, gate_flat = _layout(gate)
    batch_grid = not (x_flat and gate_flat)
    out = torch.empty_like(x, memory_format=torch.contiguous_format)
    rstd = torch.empty((rows,), device=x.device, dtype=torch.float32)
    gated_norm_fwd[_grid(batch, sequence, heads, batch_grid, bt)](
        x,
        gate,
        weight,
        out,
        rstd,
        rows=rows,
        HEADS=heads,
        D=d,
        sequence=sequence,
        X_STRIDES=x_strides,
        GATE_STRIDES=gate_strides,
        X_FLAT_TOKENS=x_flat,
        GATE_FLAT_TOKENS=gate_flat,
        BATCH_GRID=batch_grid,
        EPS=eps,
        ZERO_CENTERED=zero_centered,
        BT=bt,
        num_warps=warps,
        enable_fp_fusion=True,
    )
    return out, rstd


def backward_impl(
    x: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    rstd: torch.Tensor,
    dy: torch.Tensor,
    zero_centered: bool = False,
    bt: int = 16,
    warps: int = 2,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute activation, gate, and RMSNorm-weight gradients."""
    dy = dy.contiguous()
    batch, sequence, heads, d = x.shape
    rows = batch * sequence * heads
    x_strides, x_flat = _layout(x)
    gate_strides, gate_flat = _layout(gate)
    batch_grid = not (x_flat and gate_flat)
    grid = _grid(batch, sequence, heads, batch_grid, bt)
    dx = torch.empty_like(x, memory_format=torch.contiguous_format)
    dgate = torch.empty_like(gate, memory_format=torch.contiguous_format)
    dw = torch.empty((math.prod(grid), d), device=x.device, dtype=torch.float32)
    gated_norm_bwd[grid](
        x,
        gate,
        weight,
        rstd,
        dy,
        dx,
        dgate,
        dw,
        rows=rows,
        HEADS=heads,
        D=d,
        sequence=sequence,
        X_STRIDES=x_strides,
        GATE_STRIDES=gate_strides,
        X_FLAT_TOKENS=x_flat,
        GATE_FLAT_TOKENS=gate_flat,
        BATCH_GRID=batch_grid,
        ZERO_CENTERED=zero_centered,
        BT=bt,
        num_warps=warps,
        enable_fp_fusion=True,
    )
    return dx, dgate, dw.sum(0).to(weight.dtype)


class _FusedGatedNorm(torch.autograd.Function):
    """First-order autograd for fused output gating."""

    @staticmethod
    def forward(ctx, x, gate, weight, eps, zero_centered):
        """Save activations and inverse norms for backward."""
        out, rstd = forward_impl(x, gate, weight, eps, zero_centered)
        ctx.save_for_backward(x, gate, weight, rstd)
        ctx.zero_centered = zero_centered
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dy):
        """Return activation, gate, and norm-weight gradients."""
        return (*backward_impl(*ctx.saved_tensors, dy, ctx.zero_centered), None, None)


@torch.compiler.disable
def fused_gated_norm(
    x: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    zero_centered: bool = False,
) -> torch.Tensor:
    """Run fused RMSNorm/SiLU gating with first-order autograd support."""
    return _FusedGatedNorm.apply(x, gate, weight, eps, zero_centered)


def validate_gated_norm(module: torch.nn.Module, x: torch.Tensor, gate: torch.Tensor) -> None:
    """Reject unsupported GDN output fusion configurations and layouts.

    Called on every fused module forward, including output-norm recomputation.
    These checks inspect host-side metadata only and do not synchronize CUDA.
    """
    prefix = "gdn_gated_output_norm_fusion requires "
    if module.config.deterministic_mode:
        raise ValueError(prefix + "deterministic_mode=False.")
    if module.activation not in ("silu", "swish"):
        raise ValueError(prefix + "SiLU/Swish activation.")
    if type(module.out_norm).__name__ != "RMSNorm":
        raise ValueError(prefix + "an RMSNorm output normalization module.")
    if not x.is_cuda or x.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError(prefix + "CUDA BF16 or FP16 core attention output.")
    if x.ndim != 4 or gate.shape != x.shape:
        raise ValueError(prefix + "matching output and gate shapes [batch, sequence, heads, dim].")
    if x.numel() == 0:
        raise ValueError(prefix + "nonempty core attention output and gate.")
    d = x.shape[-1]
    if d & (d - 1):
        raise ValueError(prefix + "a power-of-two head dimension.")
    if gate.dtype not in (x.dtype, torch.float32):
        raise ValueError(prefix + "a gate in the activation dtype or FP32.")
    if gate.device != x.device:
        raise ValueError(prefix + "core attention output and gate on the same CUDA device.")
    weight = module.out_norm.weight
    if weight.device != x.device or weight.shape != (d,) or not weight.is_contiguous():
        raise ValueError(prefix + "a contiguous RMSNorm weight of size dim on the input device.")
    if weight.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise ValueError(prefix + "a BF16, FP16 or FP32 RMSNorm weight.")
    if x.numel() // d >= 2**31:
        raise ValueError(prefix + "fewer than 2**31 rows (batch x sequence x heads).")
    if x.shape[0] > _MAX_BATCH_GRID and not (_layout(x)[1] and _layout(gate)[1]):
        raise ValueError(
            prefix + f"a batch of at most {_MAX_BATCH_GRID} when the output or gate does not "
            "fold its batch into the token dimension."
        )
