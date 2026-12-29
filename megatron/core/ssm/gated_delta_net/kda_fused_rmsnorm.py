# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""2D-tiled fused strided Sigmoid/SiLU RMSNorm for Kimi Delta Attention (THD layout).

Operates directly on outer-strided `[T, H, D]` views (`stride(-1) == 1`) from fused
`[T, 5, H, D]` projections without `.contiguous()` copies, avoids view-pinning wide
parent buffers across layers, and provides a deterministic atomic-free Triton backward
supporting direct writes into a pre-allocated strided `dz_out` slice.
"""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl


@triton.jit
def _fused_sigmoid_rmsnorm_fwd_kernel(
    O_ptr,
    Z_ptr,
    W_ptr,
    Y_ptr,
    RSTD_ptr,
    stride_o_t,
    stride_o_h,
    stride_z_t,
    stride_z_h,
    stride_y_t,
    stride_y_h,
    N_ROWS,
    H: tl.constexpr,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    EPS: tl.constexpr,
    USE_SILU: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = rows < N_ROWS
    t = rows // H
    h = rows % H
    offs_d = tl.arange(0, D)

    o_ptrs = O_ptr + t[:, None] * stride_o_t + h[:, None] * stride_o_h + offs_d[None, :]
    z_ptrs = Z_ptr + t[:, None] * stride_z_t + h[:, None] * stride_z_h + offs_d[None, :]
    y_ptrs = Y_ptr + t[:, None] * stride_y_t + h[:, None] * stride_y_h + offs_d[None, :]

    o = tl.load(o_ptrs, mask=mask_m[:, None], other=0.0).to(tl.float32)
    z = tl.load(z_ptrs, mask=mask_m[:, None], other=0.0).to(tl.float32)
    w = tl.load(W_ptr + offs_d).to(tl.float32)

    mean_sq = tl.sum(o * o, axis=1) * (1.0 / D)
    rstd = tl.math.rsqrt(mean_sq + EPS)
    tl.store(RSTD_ptr + rows, rstd, mask=mask_m)

    sig = tl.sigmoid(z)
    gate = z * sig if USE_SILU else sig
    y = (o * rstd[:, None]) * w[None, :] * gate
    tl.store(y_ptrs, y.to(Y_ptr.dtype.element_ty), mask=mask_m[:, None])


@triton.jit
def _fused_sigmoid_rmsnorm_bwd_kernel(
    DY_ptr,
    O_ptr,
    Z_ptr,
    W_ptr,
    RSTD_ptr,
    DO_ptr,
    DZ_ptr,
    DW_PART_ptr,
    stride_dy_t,
    stride_dy_h,
    stride_o_t,
    stride_o_h,
    stride_z_t,
    stride_z_h,
    stride_do_t,
    stride_do_h,
    stride_dz_t,
    stride_dz_h,
    N_ROWS,
    N_TILES,
    H: tl.constexpr,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    USE_SILU: tl.constexpr,
    GRID_N: tl.constexpr,
):
    """High-occupancy 2D-tiled persistent backward kernel (BLOCK_M=16, 8 CTAs/SM):
    saturates B200 HBM bandwidth with deterministic atomic-free `dw_part[pid, D]`."""
    pid = tl.program_id(0)
    offs_d = tl.arange(0, D)
    w = tl.load(W_ptr + offs_d).to(tl.float32)
    dw_acc = tl.zeros([D], dtype=tl.float32)

    tile_id = pid
    while tile_id < N_TILES:
        rows = tile_id * BLOCK_M + tl.arange(0, BLOCK_M)
        mask_m = rows < N_ROWS
        t = rows // H
        h = rows % H

        dy = tl.load(
            DY_ptr + t[:, None] * stride_dy_t + h[:, None] * stride_dy_h + offs_d[None, :],
            mask=mask_m[:, None],
            other=0.0,
        ).to(tl.float32)
        o = tl.load(
            O_ptr + t[:, None] * stride_o_t + h[:, None] * stride_o_h + offs_d[None, :],
            mask=mask_m[:, None],
            other=0.0,
        ).to(tl.float32)
        z = tl.load(
            Z_ptr + t[:, None] * stride_z_t + h[:, None] * stride_z_h + offs_d[None, :],
            mask=mask_m[:, None],
            other=0.0,
        ).to(tl.float32)
        rstd = tl.load(RSTD_ptr + rows, mask=mask_m, other=0.0).to(tl.float32)

        o_hat = o * rstd[:, None]
        sig = tl.sigmoid(z)
        if USE_SILU:
            gate = z * sig
            dgate_dz = sig * (1.0 + z * (1.0 - sig))
        else:
            gate = sig
            dgate_dz = sig * (1.0 - sig)

        dz = dy * (o_hat * w[None, :]) * dgate_dz
        tl.store(
            DZ_ptr + t[:, None] * stride_dz_t + h[:, None] * stride_dz_h + offs_d[None, :],
            dz.to(DZ_ptr.dtype.element_ty),
            mask=mask_m[:, None],
        )

        dy_g = dy * gate
        dw_acc += tl.sum(dy_g * o_hat, axis=0)

        g_ohat = dy_g * w[None, :]
        dot = tl.sum(g_ohat * o_hat, axis=1) * (1.0 / D)
        do_val = (g_ohat - o_hat * dot[:, None]) * rstd[:, None]
        tl.store(
            DO_ptr + t[:, None] * stride_do_t + h[:, None] * stride_do_h + offs_d[None, :],
            do_val.to(DO_ptr.dtype.element_ty),
            mask=mask_m[:, None],
        )

        tile_id += GRID_N

    tl.store(DW_PART_ptr + pid * D + offs_d, dw_acc)


def _rmsnorm_fwd_raw(
    o: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    use_silu: bool,
):
    T, H, D = o.shape
    n_rows = T * H
    BLOCK_M = 16
    y = torch.empty((T, H, D), dtype=o.dtype, device=o.device)
    rstd = torch.empty((n_rows,), dtype=torch.float32, device=o.device)
    grid_fwd = (triton.cdiv(n_rows, BLOCK_M),)
    _fused_sigmoid_rmsnorm_fwd_kernel[grid_fwd](
        o, z, weight, y, rstd,
        o.stride(0), o.stride(1),
        z.stride(0), z.stride(1),
        y.stride(0), y.stride(1),
        n_rows,
        H=H, D=D, BLOCK_M=BLOCK_M, EPS=float(eps), USE_SILU=bool(use_silu),
        num_warps=4,
    )
    return y, rstd


def _rmsnorm_bwd_raw(
    dy: torch.Tensor,
    o: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
    rstd: torch.Tensor,
    use_silu: bool,
    dz_out: Optional[torch.Tensor] = None,
):
    T, H, D = o.shape
    if dy.stride(-1) != 1:
        dy = dy.contiguous()
    n_rows = T * H
    BLOCK_M = 16
    n_tiles = triton.cdiv(n_rows, BLOCK_M)
    do = torch.empty((T, H, D), dtype=o.dtype, device=o.device)
    dz = dz_out if dz_out is not None else torch.empty((T, H, D), dtype=z.dtype, device=z.device)
    num_sms = torch.cuda.get_device_properties(o.device).multi_processor_count
    grid_n = min(num_sms * 8, n_tiles)
    dw_part = torch.empty((grid_n, D), dtype=torch.float32, device=o.device)
    _fused_sigmoid_rmsnorm_bwd_kernel[(grid_n,)](
        dy, o, z, weight, rstd, do, dz, dw_part,
        dy.stride(0), dy.stride(1),
        o.stride(0), o.stride(1),
        z.stride(0), z.stride(1),
        do.stride(0), do.stride(1),
        dz.stride(0), dz.stride(1),
        n_rows, n_tiles,
        H=H, D=D, BLOCK_M=BLOCK_M, USE_SILU=bool(use_silu), GRID_N=grid_n,
        num_warps=4,
    )
    dw = dw_part.sum(dim=0).to(weight.dtype)
    return do, dz, dw


class _FusedStridedSigmoidRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        o: torch.Tensor,
        z: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        use_silu: bool,
        clone_narrow_z: bool,
    ) -> torch.Tensor:
        assert o.ndim == 3 and z.ndim == 3, "Expected [T, H, D] THD layout"
        assert o.stride(-1) == 1 and z.stride(-1) == 1, "Last dim must be unit-stride (stride(-1) == 1)"
        T, H, D = o.shape
        assert z.shape == (T, H, D) and weight.shape == (D,)
        y, rstd = _rmsnorm_fwd_raw(o, z, weight, eps, use_silu)
        # P2 View-Pinning Elimination: only clone narrow z when retained across layers
        # (skip redundant clone during checkpoint Forward #1 where saved tensors are discarded,
        # and during Replay #2 where backward executes immediately before freeing parent!).
        if (
            clone_narrow_z
            and torch.is_grad_enabled()
            and z.untyped_storage().nbytes() > int(1.5 * z.numel() * z.element_size())
        ):
            top = torch._C._autograd._top_saved_tensors_default_hooks(True)
            in_recomp = top is not None and top[0] is not None and "_recomputation_hook" in getattr(top[0], "__qualname__", "")
            z_save = z if in_recomp else z.detach().contiguous()
        else:
            z_save = z
        ctx.save_for_backward(o, z_save, weight, rstd)
        ctx.meta = (use_silu,)
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        o, z, weight, rstd = ctx.saved_tensors
        (use_silu,) = ctx.meta
        do, dz, dw = _rmsnorm_bwd_raw(dy, o, z, weight, rstd, use_silu)
        return do, dz, dw, None, None, None


def fused_strided_sigmoid_rmsnorm(
    o: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
    *,
    eps: float = 1e-6,
    use_silu: bool = False,
    clone_narrow_z: bool = True,
) -> torch.Tensor:
    """Zero-copy 2D-tiled fused `rmsnorm(o, weight) * sigmoid(z)` (or `silu(z)`)."""
    return _FusedStridedSigmoidRMSNormFn.apply(o, z, weight, eps, use_silu, clone_narrow_z)

