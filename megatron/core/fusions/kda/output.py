# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Feed TE's MXFP8 output projection directly from KDA's gated RMSNorm.

One program owns 32 tokens of a single head. This covers whole scaling
blocks in both GEMM directions, including the columnwise input needed
for the weight gradient. Normalization and gating still round to BF16.
"""

import functools
import inspect

import torch
import triton
import triton.language as tl

from megatron.core.fusions.fused_gated_norm import backward_impl, validate_gated_norm


@triton.jit
def _scale(amax):
    """E8M0 scale and reciprocal for E4M3, whose largest value is 1.75 * 2**8."""
    bits = amax.to(tl.int32, bitcast=True)
    exponent = bits >> 23
    # Round amax / 448 up to a power of two, including zero and infinity.
    exp = exponent - 8 + ((bits & 0x7FFFFF) > 0x600000).to(tl.int32)
    e = tl.where(exponent == 255, 254, tl.maximum(exp, 0))
    inv = ((254 - e) << 23).to(tl.float32, bitcast=True)
    return e.to(tl.uint8), inv


@functools.lru_cache(maxsize=1)
def _has_swizzled_scales():
    """Older versions of TE expect linear scales when constructing MXFP8Tensor."""
    from transformer_engine.pytorch.tensor.mxfp8_tensor import MXFP8Tensor

    return "with_gemm_swizzled_scales" in inspect.signature(MXFP8Tensor.__new__).parameters


def _can_fuse_output(module, x, gate):
    """Only pre-quantize for a local, E4M3 MXFP8 projection with no layout conversion."""
    if (
        not module.training
        or not torch.is_grad_enabled()
        or module.recompute_norm_out
        or module.config.tensor_model_parallel_size != 1
        or module.config.sequence_parallel
        or x.dtype != torch.bfloat16
        or gate.dtype != x.dtype
        or x.ndim != 4
        or x.shape != gate.shape
        or not 0 < x.numel() < 2**31
        or x.shape[0] != 1
        or x.shape[-1] != 128
        or x.shape[1] % 128
        or x.data_ptr() % 16
        or gate.data_ptr() % 16
        or not x.is_contiguous()
        or not gate.is_contiguous()
    ):
        return False

    from transformer_engine.pytorch.fp8 import FP8GlobalStateManager

    from megatron.core.extensions.transformer_engine import TERowParallelLinear

    if (
        type(module.out_proj) is not TERowParallelLinear
        or module.out_proj.te_quant_params is not None
        or not FP8GlobalStateManager.is_fp8_enabled()
    ):
        return False
    recipe = FP8GlobalStateManager.get_fp8_recipe()
    return (
        recipe.mxfp8() and recipe.fp8_format.name in ("E4M3", "HYBRID") and _has_swizzled_scales()
    )


@triton.jit
def _mx_fwd(
    X,
    G,
    W,
    R,
    C,
    RS,
    CS,
    S,
    H: tl.constexpr,
    T: tl.constexpr,
    EPS: tl.constexpr,
    ZERO: tl.constexpr,
):
    """Generate both FP8 operands with GEMM-ready block scaling factors."""
    pid = tl.program_id(0)
    h = pid // (T // 32)
    tile = pid % (T // 32)
    t = tile * 32 + tl.arange(0, 32)
    d = tl.arange(0, 128)
    row = t * H + h
    off = row[:, None] * 128 + d[None, :]
    x = tl.load(X + off).to(tl.float32)
    g = tl.load(G + off).to(tl.float32)
    w = tl.load(W + d).to(tl.float32)
    if ZERO:
        w += 1.0
    inv = tl.rsqrt(tl.sum(x * x, 1) / 128 + EPS)
    norm = (x * inv[:, None] * w[None, :]).to(tl.bfloat16).to(tl.float32)
    # Adding positive zero matches the sign of TE's quantized zero.
    y = (tl.fma(norm, tl.sigmoid(g), 0.0)).to(tl.bfloat16).to(tl.float32)
    tl.store(S + row, inv)
    z = tl.reshape(y, (32, 4, 32))
    re, ri = _scale(tl.max(tl.abs(z), 2))
    ce, ci = _scale(tl.max(tl.abs(y), 0))
    # The GEMM layout groups 128 x 4 scales as [32, 4, 4]. The
    # columnwise operand uses the same layout with transposed axes.
    rout = (tile // 4 * H + h) * 512 + (t % 32) * 16 + (tile % 4) * 4
    tl.store(RS + rout[:, None] + tl.arange(0, 4)[None, :], re)
    cout = (h * (T // 128) + tile // 4) * 512 + (d % 32) * 16 + (d // 32) * 4 + tile % 4
    tl.store(CS + cout, ce)
    qr = tl.reshape(z * ri[:, :, None], (32, 128))
    qc = y * ci[None, :]
    # Eight adjacent values per lane preserve the standalone RMSNorm
    # reduction order. A flat byte store can induce 16-wide loads instead.
    off3 = (
        row[:, None, None] * 128
        + tl.arange(0, 16)[None, :, None] * 8
        + tl.arange(0, 8)[None, None, :]
    )
    tl.store(R + off3, tl.reshape(qr, (32, 16, 8)).to(tl.float8e4nv).to(tl.uint8, bitcast=True))
    tl.store(C + off3, tl.reshape(qc, (32, 16, 8)).to(tl.float8e4nv).to(tl.uint8, bitcast=True))


def _forward(x, g, w, eps, zero):
    """Allocate the tensor subclass expected by TE Linear and fill its storage."""
    import transformer_engine_torch as tex
    from transformer_engine.pytorch.tensor.mxfp8_tensor import MXFP8Quantizer

    _, t, h, d = x.shape
    q = MXFP8Quantizer(tex.DType.kFloat8E4M3, rowwise=True, columnwise=True)
    out = q.make_empty((t, 1, h * d), dtype=x.dtype, device=x.device)
    s = torch.empty((t * h,), device=x.device, dtype=torch.float32)
    _mx_fwd[(t * h // 32,)](
        x,
        g,
        w,
        out._rowwise_data,
        out._columnwise_data,
        out._rowwise_scale_inv,
        out._columnwise_scale_inv,
        s,
        h,
        t,
        eps,
        zero,
        num_warps=2,
    )
    out._with_gemm_swizzled_scales = True
    return out, s


@triton.jit
def _fold_four(values, D: tl.constexpr):
    """Combine the two halves before the adjacent pair, like a four-row block reduction."""
    lo, hi = tl.split(tl.permute(tl.reshape(values, (2, 2, D)), (1, 2, 0)))
    a, b = tl.split(tl.trans(lo + hi))
    return a + b


@triton.jit
def _reduce_tiles(X, Part, CTA: tl.constexpr):
    """Reduce 64 partial vectors per program, retaining the four FP32 accumulators."""
    pid = tl.program_id(0)
    d = tl.arange(0, 128)
    off = (pid * 4 + tl.arange(0, 4))[:, None] * 128 + d[None, :]
    res = tl.full((4, 128), 0.0, tl.float32)
    for i in tl.static_range(4):
        acc = tl.full((4, 128), 0.0, tl.float32)
        for j in tl.static_range(i, 16, 4):
            acc += tl.load(X + off + j * CTA * 4 * 128)
        if i == 0:
            res = acc
        else:
            res += acc
    tl.store(Part + pid * 128 + d, _fold_four(res, 128))


@triton.jit
def _finish_weight(Part, Result, CTA: tl.constexpr):
    """Parallelize the final sum across channels, preserving each channel's order."""
    d = tl.program_id(0) * 16 + tl.arange(0, 16)
    off = tl.arange(0, 4)[:, None] * 128 + d[None, :]
    acc = tl.full((4, 16), 0.0, tl.float32)
    for base in tl.range(0, CTA, 4, loop_unroll_factor=16):
        acc += tl.load(Part + off + base * 128)
    tl.store(Result + d, _fold_four(acc, 16))


def _weight_grad(dw):
    """Match the vectorized ATen FP32 sum for aligned 128-channel matrices on GB300."""
    n = dw.shape[0]
    blocks = n // 64
    if (
        n % 256
        or blocks < 64
        or blocks > torch.cuda.get_device_properties(dw.device).multi_processor_count * 16
    ):
        return dw.sum(0)
    part = dw.new_empty((blocks, 128))
    out = dw.new_empty(128)
    _reduce_tiles[(blocks,)](dw, part, blocks, num_warps=4)
    _finish_weight[(8,)](part, out, blocks, num_warps=1)
    return out


class _Output(torch.autograd.Function):
    """Pass the dense projection gradient through the two MXFP8 representations."""

    @staticmethod
    def forward(ctx, x, gate, weight, eps, zero):
        """Retain only the regular fused norm inputs and inverse norms."""
        z, r = _forward(x, gate, weight, eps, zero)
        ctx.save_for_backward(x, gate, weight, r)
        ctx.zero = zero
        return z

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dy):
        """Apply the original BF16 gate and RMSNorm derivatives."""
        return (
            *backward_impl(
                *ctx.saved_tensors,
                dy,
                ctx.zero,
                gate_activation="sigmoid",
                reduce_weight=_weight_grad,
            ),
            None,
            None,
        )


@torch.compiler.disable
def fused_output(x, gate, weight, eps, zero):
    """Return the MXFP8 projection input in [sequence, 1, heads * 128] layout."""
    return _Output.apply(x, gate, weight, eps, zero)


def quantized_output(module, x, gate):
    """Return a projection-ready activation, or None when the dense path is required."""
    if not _can_fuse_output(module, x, gate):
        return None
    validate_gated_norm(module, x, gate, gate_activation="sigmoid")
    norm = module.out_norm
    return fused_output(x, gate, norm.weight, norm.eps, norm.zero_centered_gamma)
