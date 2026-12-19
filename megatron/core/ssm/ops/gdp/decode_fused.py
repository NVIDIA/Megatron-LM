# Copyright (c) 2023-2026 Songlin Yang, Yu Zhang, Zhiyuan Li
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Fuses kernels of this package, whose files name their origins and licenses:
# the conv update of megatron/core/ssm/ops/common/causal_conv1d_triton.py,
# the prepare step of megatron/core/ssm/ops/gdp/prepare.py,
# the recurrence of megatron/core/ssm/ops/gdp/fused_recurrent.py
# and the gated norm that megatron/core/ssm/gated_delta_product.py applies as `ExtendedRMSNorm`.

import torch

from megatron.core.inference.triton_pdl import gdc_wait, pdl_kwargs

from .common import HAVE_TRITON, exp, tl, triton
from .prepare import HAVE_TRITON_LIBDEVICE, libdevice, softplus

# Two warps per program: level with four at 4 rows, ahead of them beside a second stream's
# kernels at 16 and 64 rows; one and eight are slower than the five-kernel chain.
_NUM_WARPS = 2


@triton.jit
def _conv_channels(
    x_row,
    cs_row,
    cs_c_stride,
    cs_l_stride,
    w_ptr,
    w_c_stride,
    w_l_stride,
    b_ptr,
    b_stride,
    ch,
    mask,
    BLOCK: tl.constexpr,
    WIDTH: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    """causal_conv1d_update_kernel for channels `ch` of one request: shifts the state, returns
    the fp32 SiLU output."""
    cs = cs_row + ch * cs_c_stride
    wp = w_ptr + ch * w_c_stride
    if HAS_BIAS:
        out_val = tl.load(b_ptr + ch * b_stride, mask=mask).to(tl.float32)
    else:
        out_val = tl.zeros([BLOCK], dtype=tl.float32)
    x_val = tl.load(x_row + ch, mask=mask)
    out_dtype = cs.dtype.element_ty
    if WIDTH == 2:
        x0 = tl.load(cs + 1 * cs_l_stride, mask=mask).to(tl.float32)
        w0 = tl.load(wp + 0 * w_l_stride, mask=mask).to(tl.float32)
        w1 = tl.load(wp + 1 * w_l_stride, mask=mask).to(tl.float32)
        tl.store(cs + 0 * cs_l_stride, x0.to(out_dtype), mask=mask)
        out_val += w0 * x0 + w1 * x_val.to(tl.float32)
    elif WIDTH == 3:
        x0 = tl.load(cs + 1 * cs_l_stride, mask=mask).to(tl.float32)
        x1 = tl.load(cs + 2 * cs_l_stride, mask=mask).to(tl.float32)
        w0 = tl.load(wp + 0 * w_l_stride, mask=mask).to(tl.float32)
        w1 = tl.load(wp + 1 * w_l_stride, mask=mask).to(tl.float32)
        w2 = tl.load(wp + 2 * w_l_stride, mask=mask).to(tl.float32)
        tl.store(cs + 0 * cs_l_stride, x0.to(out_dtype), mask=mask)
        tl.store(cs + 1 * cs_l_stride, x1.to(out_dtype), mask=mask)
        out_val += w0 * x0 + w1 * x1 + w2 * x_val.to(tl.float32)
    else:
        x0 = tl.load(cs + 1 * cs_l_stride, mask=mask).to(tl.float32)
        x1 = tl.load(cs + 2 * cs_l_stride, mask=mask).to(tl.float32)
        x2 = tl.load(cs + 3 * cs_l_stride, mask=mask).to(tl.float32)
        w0 = tl.load(wp + 0 * w_l_stride, mask=mask).to(tl.float32)
        w1 = tl.load(wp + 1 * w_l_stride, mask=mask).to(tl.float32)
        w2 = tl.load(wp + 2 * w_l_stride, mask=mask).to(tl.float32)
        w3 = tl.load(wp + 3 * w_l_stride, mask=mask).to(tl.float32)
        tl.store(cs + 0 * cs_l_stride, x0.to(out_dtype), mask=mask)
        tl.store(cs + 1 * cs_l_stride, x1.to(out_dtype), mask=mask)
        tl.store(cs + 2 * cs_l_stride, x2.to(out_dtype), mask=mask)
        out_val += w0 * x0 + w1 * x1 + w2 * x2 + w3 * x_val.to(tl.float32)
    tl.store(cs + (WIDTH - 1) * cs_l_stride, x_val, mask=mask)
    return out_val * tl.sigmoid(out_val)


@triton.jit
def gdp_decode_fused_kernel(
    zx,
    zx_row_stride,
    idx,
    conv_state,
    cs_slot_stride,
    cs_c_stride,
    cs_l_stride,
    conv_w,
    w_c_stride,
    w_l_stride,
    conv_b,
    b_stride,
    A_log,
    dt_bias,
    norm_w,
    ssm_state,
    st_slot_stride,
    st_head_stride,
    out,
    scale,
    eps,
    g_clamp,
    N_GROUP,
    H: tl.constexpr,
    M: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    WIDTH: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    HAS_G_CLAMP: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    """One (request, head): the head's conv channels, its M Householder steps on one [K, V]
    tile, the gate and the norm. A request with slot -1 writes zeros and touches no state."""
    if USE_PDL:
        gdc_wait()
    row = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1)
    D_INNER: tl.constexpr = H * V
    # Projection columns: z, then the conv input (values, keys, the query), then b and a.
    K_BASE: tl.constexpr = M * H * V
    Q_BASE: tl.constexpr = K_BASE + M * H * K
    BA_BASE: tl.constexpr = D_INNER + Q_BASE + H * K
    slot = tl.load(idx + row).to(tl.int64)
    zx_row = zx + row * zx_row_stride
    act_dtype = zx.dtype.element_ty
    o_k = tl.arange(0, BK)
    o_v = tl.arange(0, BV)
    mask_k = o_k < K
    mask_v = o_v < V
    mask_h = mask_k[:, None] & mask_v[None, :]
    y = tl.zeros([BV], dtype=tl.float32)
    if slot >= 0:
        x_row = zx_row + D_INNER
        cs_row = conv_state + slot * cs_slot_stride
        ba_row = zx_row + BA_BASE
        p_h = (
            ssm_state + slot * st_slot_stride + h * st_head_stride + o_k[:, None] * V + o_v[None, :]
        )
        b_h = tl.load(p_h, mask=mask_h, other=0).to(tl.float32)
        for m in tl.static_range(M):
            b_v = _conv_channels(
                x_row,
                cs_row,
                cs_c_stride,
                cs_l_stride,
                conv_w,
                w_c_stride,
                w_l_stride,
                conv_b,
                b_stride,
                (m * H + h) * V + o_v,
                mask_v,
                BV,
                WIDTH,
                HAS_BIAS,
            )
            b_k = _conv_channels(
                x_row,
                cs_row,
                cs_c_stride,
                cs_l_stride,
                conv_w,
                w_c_stride,
                w_l_stride,
                conv_b,
                b_stride,
                K_BASE + (m * H + h) * K + o_k,
                mask_k,
                BK,
                WIDTH,
                HAS_BIAS,
            )
            # The chain rounds the conv output and beta to the activation dtype between kernels.
            b_v = b_v.to(act_dtype).to(tl.float32)
            b_k = b_k.to(act_dtype).to(tl.float32)
            b_b = tl.load(ba_row + m * H + h).to(tl.float32)
            b_beta = libdevice.div_rn(1.0, 1.0 + libdevice.exp(-b_b)).to(act_dtype).to(tl.float32)
            b_k = b_k / tl.sqrt(tl.sum(b_k * b_k) + 1e-6)
            if m == 0:
                # The decay belongs to the first copy; the others carry none.
                b_a = tl.load(ba_row + M * H + h).to(tl.float32)
                b_g = -libdevice.exp(tl.load(A_log + h).to(tl.float32)) * softplus(
                    b_a + tl.load(dt_bias + h).to(tl.float32)
                )
                if HAS_G_CLAMP:
                    b_g = tl.maximum(b_g, -g_clamp)
                b_h *= exp(b_g)
            b_v = b_beta * (b_v - tl.sum(b_h * b_k[:, None], 0))
            b_h += b_k[:, None] * b_v
        b_q = _conv_channels(
            x_row,
            cs_row,
            cs_c_stride,
            cs_l_stride,
            conv_w,
            w_c_stride,
            w_l_stride,
            conv_b,
            b_stride,
            Q_BASE + h * K + o_k,
            mask_k,
            BK,
            WIDTH,
            HAS_BIAS,
        )
        b_q = b_q.to(act_dtype).to(tl.float32)
        b_q = b_q / tl.sqrt(tl.sum(b_q * b_q) + 1e-6) * scale
        y = tl.sum(b_h * b_q[:, None], 0).to(act_dtype).to(tl.float32)
        tl.store(p_h, b_h.to(p_h.dtype.element_ty), mask=mask_h)
    # Gated RMS norm of the head's group: norm(y * silu(z)) * weight.
    z = tl.load(zx_row + h * V + o_v, mask=mask_v).to(tl.float32)
    y *= z * tl.sigmoid(z)
    y_bar = tl.where(mask_v, y, 0.0)
    rstd = 1 / tl.sqrt(tl.sum(y_bar * y_bar, axis=0) / N_GROUP + eps)
    weight = tl.load(norm_w + h * V + o_v, mask=mask_v).to(tl.float32)
    tl.store(out + row * D_INNER + h * V + o_v, y * rstd * weight, mask=mask_v)


def gdp_decode_fused(
    zVKQba: torch.Tensor,
    conv_state: torch.Tensor,
    ssm_state: torch.Tensor,
    state_indices: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_bias: torch.Tensor | None,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_eps: float,
    num_householder: int,
    num_heads: int,
    head_dim: int,
    state_dim: int,
    g_clamp: float | None = None,
) -> torch.Tensor:
    """Decode one token per request from the input projection `[n, 1, proj]`; the conv and
    SSM caches are updated in place at `state_indices`. Returns `[n, 1, num_heads * head_dim]`.

    Needs groups equal to heads, a conv state as long as the conv is wide, and the gate
    applied before the norm.
    """
    assert HAVE_TRITON and HAVE_TRITON_LIBDEVICE, "gdp_decode_fused requires Triton >= 3.0"
    M, H, V, K = num_householder, num_heads, head_dim, state_dim
    n, tokens, proj = zVKQba.shape
    d_inner, width = H * V, conv_weight.shape[-1]
    conv_dim = M * H * V + (M + 1) * H * K
    assert tokens == 1 and zVKQba.is_contiguous(), "one token per request, contiguous rows"
    assert proj == d_inner + conv_dim + (M + 1) * H, "unexpected projection width"
    assert 2 <= width <= 4 and conv_state.shape[1:] == (conv_dim, width), "unexpected conv state"
    assert ssm_state.shape[1:] == (H, K, V), "unexpected SSM state"
    assert ssm_state.stride(3) == 1 and ssm_state.stride(2) == V, "strided SSM state"
    out = torch.empty(n, 1, d_inner, device=zVKQba.device, dtype=zVKQba.dtype)
    if n == 0:
        return out
    has_bias = conv_bias is not None
    gdp_decode_fused_kernel[(n, H)](
        zx=zVKQba,
        zx_row_stride=zVKQba.stride(0),
        idx=state_indices,
        conv_state=conv_state,
        cs_slot_stride=conv_state.stride(0),
        cs_c_stride=conv_state.stride(1),
        cs_l_stride=conv_state.stride(2),
        conv_w=conv_weight,
        w_c_stride=conv_weight.stride(0),
        w_l_stride=conv_weight.stride(1),
        conv_b=conv_bias if has_bias else conv_weight,
        b_stride=conv_bias.stride(0) if has_bias else 0,
        A_log=A_log,
        dt_bias=dt_bias,
        norm_w=norm_weight,
        ssm_state=ssm_state,
        st_slot_stride=ssm_state.stride(0),
        st_head_stride=ssm_state.stride(1),
        out=out,
        scale=K**-0.5,
        eps=norm_eps,
        g_clamp=0.0 if g_clamp is None else g_clamp,
        N_GROUP=V,
        H=H,
        M=M,
        K=K,
        V=V,
        BK=triton.next_power_of_2(K),
        BV=triton.next_power_of_2(V),
        WIDTH=width,
        HAS_BIAS=has_bias,
        HAS_G_CLAMP=g_clamp is not None,
        num_warps=_NUM_WARPS,
        **pdl_kwargs(),
    )
    return out
