# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Fused elementwise passes of the Muon step with RMS scaling (``MCORE_MUON_FUSED_ELEMENTWISE``).

``TensorParallelMuon.step`` (``emerging_optimizers.py``) uses these kernels for a matrix when
``MCORE_MUON_FUSED_ELEMENTWISE=1`` (read once at import, off by default) and Triton is available;
every other parameter, and every parameter with the switch off, takes Emerging-Optimizers' step,
which stays the reference. Per parameter (an FP32 matrix p with FP32 gradient g and momentum m,
beta the momentum, wd the weight decay, s the extra scale factor) the reference computes

    p = p + (-wd * lr) * p                             decoupled weight decay
    m = lerp(m, g, 1 - beta);  G = lerp(g, m, beta)    Nesterov momentum
    x = G, or G^T when G has more rows than columns
    X = bf16(x / max(||x||_F, 1e-15))                  F.normalize, then the BF16 cast
    X = NS step(X), num_ns_steps times                 Newton-Schulz GEMMs (BF16 in and out)
    O = float(X), transposed back like x
    a = max |O|;  N = O / (a, or 1 if a == 0)
    r = sqrt(mean(N * N));  U = (N / (r, or 1 if r == 0)) * s
    p = p + (-lr) * U

with about 20 PyTorch kernels besides the Newton-Schulz GEMMs, most of them full passes over FP32
matrices (several of them strided: the divisions by a 0-dim device tensor and the update of a
transposed O), about 116 bytes of HBM traffic per element. On the DeepSeek-V4.1 proxy they take
about 120 ms of each step's eager optimizer phase per GPU, almost all of it in expert matrices of
12M and 24M elements, where every kernel is bandwidth-bound (launch counts do not matter there).

The fused path keeps the two reductions whose result depends on the summation order -- the
Frobenius norm and the mean of N * N -- as the same PyTorch calls on tensors of the same shape,
strides and values, and the Newton-Schulz steps as the same Emerging-Optimizers functions on the
same input, and does everything else in five Triton passes (about 48 bytes per element):

1. momentum: m and G from g and m, in place and into a new tensor (16 bytes per element);
   with ``MCORE_MUON_CLIP_FOLD`` it also does the gradient clip's multiply of g in registers
   (``muon_clip_fold``), which then no longer reads and writes g in a pass of its own;
2. prenormalize: X0 = bf16(x / max(norm, eps)) in x's memory order, which is the layout PyTorch
   gives ``x / denom`` and the BF16 copy (6 bytes); it also zeroes the maxima of pass 3;
3. absmax: max |X| per matrix, as an atomic maximum of the bit patterns (2 bytes);
4. square: N * N from X and a, in O's memory order (X's), the layout of the reference's
   ``N.square()`` (6 bytes); PyTorch's mean then reads it (4 bytes);
5. update: p = fma(-lr, ((float(X) / a) / r) * s, fma(-wd * lr, p, p)), transposing X through
   register tiles where O is X^T (10 bytes).

Bit-identical to the reference, not just close: every elementwise result is the same IEEE
operation on the same operands as in PyTorch's kernels. torch.lerp is ``start + w * (end -
start)`` for |w| < 0.5 and ``end - (end - start) * (1 - w)`` otherwise, which nvcc contracts into
one fused multiply-add each (spelled out with ``tl.fma``, as in ``sinkhorn_fused``); an add with
alpha is ``fma(alpha, b, a)``; divisions and square roots are correctly rounded (``tl.div_rn``,
``tl.sqrt_rn``: nvcc's defaults); casts to BF16 round to nearest even; clamp_min keeps NaN;
scalar arguments are rounded to FP32 as PyTorch converts Python numbers. The weight decay moves
from the start of the parameter's update to the last pass: nothing reads p in between, and the two
updates of p keep their order and roundings. A maximum is exact in any order: the absolute values
are non-negative, so their FP32 bit patterns order like the values, with NaN above infinity, and
an integer atomic maximum of the bits gives the reference's NaN-propagating amax. The kernels do
not contract or reassociate anything else (``enable_fp_fusion=False``).

Nothing synchronizes with the host and there are no data-dependent shapes; launch configurations
depend on the shapes only, the only atomics compute an exact maximum, so the step is deterministic
run to run. Extra memory: none beyond the reference's (its peak holds about three FP32 copies of
the matrix besides the gradient and momentum; the fused path holds G and N * N, and the BF16 X).
"""

import contextlib
import struct
import warnings
from typing import Optional

import torch

from megatron.core.env_flags import env_flag

from . import muon_syrk_configs

try:
    import triton
    import triton.language as tl
    from triton import knobs as _triton_knobs

    HAVE_TRITON = True
except ImportError:  # Triton ships with the PyTorch container; keep CPU-only imports working.
    HAVE_TRITON = False

# Read once at import; TensorParallelMuon.step dispatches on it (and on HAVE_TRITON).
MUON_FUSED_ELEMENTWISE = env_flag("MCORE_MUON_FUSED_ELEMENTWISE", False)
if MUON_FUSED_ELEMENTWISE and not HAVE_TRITON:
    warnings.warn(
        "MCORE_MUON_FUSED_ELEMENTWISE=1 but Triton is unavailable; Muon keeps its reference step"
    )

# Elements per program of the flat passes (FP32: 16 KB per streamed tensor) and their warps.
_BLOCK = 4096
_WARPS = 8
# The absmax pass reduces _ABSMAX_ITERS blocks per program before its one atomic.
_ABSMAX_ITERS = 8
# Register tile of the transposing update: _TILE_I rows x _TILE_J columns of p (7.3 TB/s for
# the transposed expert fc2, 5120 x 2304, on GB300; 64 x 64 tiles reach 5.2).
_TILE_I = 32
_TILE_J = 64
_TILE_WARPS = 4
# At most this many matrices per call (the prenormalize pass zeroes the maxima in one block).
_MAX_BATCH = 4096
# Tensors with this many elements index with int64 offsets.
_INT32_LIMIT = 2**31


def _f32(value: float) -> float:
    """``value`` rounded to the nearest FP32 number, as PyTorch converts scalar arguments."""
    return struct.unpack("f", struct.pack("f", float(value)))[0]


if HAVE_TRITON:

    @triton.jit
    def _lerp(start, end, weight, one_minus_weight, SMALL_WEIGHT: tl.constexpr):
        """``torch.lerp(start, end, weight)`` for FP32, as PyTorch's CUDA kernel rounds it."""
        diff = end - start
        if SMALL_WEIGHT:
            return tl.fma(weight, diff, start)
        return tl.fma(-diff, one_minus_weight, end)

    @triton.jit
    def _offsets(pid, BLOCK: tl.constexpr, INT64: tl.constexpr):
        if INT64:
            return pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        return pid * BLOCK + tl.arange(0, BLOCK)

    @triton.jit
    def _clip_multiply(x, scale):
        """``x * scale`` as TE's ``multi_tensor_scale_tensor`` computes it (gradient clipping).

        TE compiles that kernel with ``--use_fast_math``, so its FP32 multiply is FMUL.FTZ:
        subnormal inputs and results become zeros of the same sign, also when the coefficient
        is 1. ``mul.rn.ftz.f32`` is that instruction; its explicit rounding mode keeps ptxas
        from contracting it into a following add.
        """
        return tl.inline_asm_elementwise(
            "mul.rn.ftz.f32 $0, $1, $2;",
            "=f,f,f",
            [x, tl.broadcast_to(scale, x.shape)],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )

    @triton.jit
    def _muon_momentum_kernel(
        grad,
        momentum,
        nesterov,
        grad_scale,
        numel,
        momentum_weight,
        momentum_one_minus,
        nesterov_weight,
        nesterov_one_minus,
        MOMENTUM_SMALL: tl.constexpr,
        NESTEROV_SMALL: tl.constexpr,
        NESTEROV: tl.constexpr,
        SCALE_GRAD: tl.constexpr,
        BLOCK: tl.constexpr,
        INT64: tl.constexpr,
    ):
        """m = lerp(m, g, 1 - beta) in place; with NESTEROV also G = lerp(g, m, beta).

        With SCALE_GRAD, g is first multiplied by the clip coefficient ``grad_scale[0]`` as the
        gradient clip would have done in memory (``MCORE_MUON_CLIP_FOLD``); ``grad`` is not
        written.
        """
        offs = _offsets(tl.program_id(0), BLOCK, INT64)
        ok = offs < numel
        g = tl.load(grad + offs, ok, other=0.0)
        if SCALE_GRAD:
            g = _clip_multiply(g, tl.load(grad_scale))
        m = tl.load(momentum + offs, ok, other=0.0)
        m = _lerp(m, g, momentum_weight, momentum_one_minus, MOMENTUM_SMALL)
        tl.store(momentum + offs, m, ok)
        if NESTEROV:
            tl.store(
                nesterov + offs,
                _lerp(g, m, nesterov_weight, nesterov_one_minus, NESTEROV_SMALL),
                ok,
            )

    @triton.jit
    def _nonzero_or_one(value):
        """The reference's ``value.masked_fill(value == 0, 1)``."""
        return tl.where(value == 0.0, 1.0, value)

    @triton.jit
    def _muon_prenormalize_kernel(
        src,
        norms,
        dst,
        amax_bits,
        numel,
        batch_numel,
        num_batches,
        eps,
        BLOCK: tl.constexpr,
        BATCH_BLOCK: tl.constexpr,
        BATCHED: tl.constexpr,
        INT64: tl.constexpr,
    ):
        """dst = (src / max(norm[b], eps)) in dst's dtype, elementwise in memory order.

        ``x / denom`` and the BF16 copy keep x's memory layout, so the flat order of src (the
        contiguous matrix whose possibly transposed view NS normalizes) is the flat order of the
        reference's X0. Program 0 also zeroes the absmax words of the batch.
        """
        pid = tl.program_id(0)
        if pid == 0:
            batches = tl.arange(0, BATCH_BLOCK)
            tl.store(amax_bits + batches, tl.zeros((BATCH_BLOCK,), tl.int32), batches < num_batches)
        offs = _offsets(pid, BLOCK, INT64)
        ok = offs < numel
        x = tl.load(src + offs, ok, other=0.0)
        # The matrix's norm (one load for a single matrix).
        if BATCHED:
            norm = tl.load(norms + offs // batch_numel, ok, other=1.0)
        else:
            norm = tl.load(norms)
        # clamp_min(eps) as PyTorch's clamp kernel: NaN stays NaN.
        denom = tl.where(norm != norm, norm, tl.maximum(norm, eps))
        tl.store(dst + offs, tl.div_rn(x, denom).to(dst.dtype.element_ty), ok)

    @triton.jit
    def _muon_absmax_kernel(
        x, amax_bits, batch_numel, BLOCK: tl.constexpr, ITERS: tl.constexpr, INT64: tl.constexpr
    ):
        """amax_bits[b] = max over programs of the bit patterns of |x| in matrix b.

        Non-negative FP32 values order like their bits (NaN above infinity), so the integer
        maximum is the reference's NaN-propagating amax, exactly and in any order.
        """
        chunk = tl.program_id(0)
        batch = tl.program_id(1)
        if INT64:
            base = batch.to(tl.int64) * batch_numel
            start = chunk.to(tl.int64) * (BLOCK * ITERS)
        else:
            base = batch * batch_numel
            start = chunk * (BLOCK * ITERS)
        best = tl.zeros((BLOCK,), tl.int32)
        for it in tl.static_range(ITERS):
            offs = start + it * BLOCK + tl.arange(0, BLOCK)
            ok = offs < batch_numel
            v = tl.load(x + base + offs, ok, other=0.0).to(tl.float32)
            best = tl.maximum(best, tl.abs(v).to(tl.int32, bitcast=True))
        tl.atomic_max(amax_bits + batch, tl.max(best, axis=0))

    @triton.jit
    def _muon_square_kernel(
        x,
        amax_bits,
        out,
        numel,
        batch_numel,
        BLOCK: tl.constexpr,
        BATCHED: tl.constexpr,
        INT64: tl.constexpr,
    ):
        """out = (float(x) / a') ** 2 elementwise in memory order (the reference's N.square())."""
        offs = _offsets(tl.program_id(0), BLOCK, INT64)
        ok = offs < numel
        v = tl.load(x + offs, ok, other=0.0).to(tl.float32)
        if BATCHED:
            bits = tl.load(amax_bits + offs // batch_numel, ok, other=0)
        else:
            bits = tl.load(amax_bits)
        n = tl.div_rn(v, _nonzero_or_one(bits.to(tl.float32, bitcast=True)))
        tl.store(out + offs, n * n, ok)

    @triton.jit
    def _scaled_update(
        v, amax, mean_sq, param_value, scale, neg_lr, decay_alpha, DECAY: tl.constexpr
    ):
        """p + (-lr) * (((v / a') / r') * s), after the weight decay p + alpha * p."""
        a = _nonzero_or_one(amax)
        r = _nonzero_or_one(tl.sqrt_rn(mean_sq))
        u = tl.div_rn(tl.div_rn(v, a), r) * scale
        if DECAY:
            param_value = tl.fma(decay_alpha, param_value, param_value)
        return tl.fma(neg_lr, u, param_value)

    @triton.jit
    def _muon_update_kernel(
        param,
        x,
        amax_bits,
        mean_sq,
        numel,
        batch_numel,
        scale,
        neg_lr,
        decay_alpha,
        DECAY: tl.constexpr,
        BLOCK: tl.constexpr,
        BATCHED: tl.constexpr,
        INT64: tl.constexpr,
    ):
        """In-place update of p where O = float(X) has p's layout (no transpose)."""
        offs = _offsets(tl.program_id(0), BLOCK, INT64)
        ok = offs < numel
        v = tl.load(x + offs, ok, other=0.0).to(tl.float32)
        p = tl.load(param + offs, ok, other=0.0)
        if BATCHED:
            batch = offs // batch_numel
            amax = tl.load(amax_bits + batch, ok, other=0).to(tl.float32, bitcast=True)
            mean_sq_value = tl.load(mean_sq + batch, ok, other=1.0)
        else:
            amax = tl.load(amax_bits).to(tl.float32, bitcast=True)
            mean_sq_value = tl.load(mean_sq)
        new = _scaled_update(v, amax, mean_sq_value, p, scale, neg_lr, decay_alpha, DECAY)
        tl.store(param + offs, new, ok)

    @triton.jit
    def _muon_update_transposed_kernel(
        param,
        x,
        amax_bits,
        mean_sq,
        rows,
        cols,
        scale,
        neg_lr,
        decay_alpha,
        DECAY: tl.constexpr,
        TILE_I: tl.constexpr,
        TILE_J: tl.constexpr,
        INT64: tl.constexpr,
    ):
        """In-place update of p ([B, rows, cols]) where O[b, i, j] = float(X[b, j, i]).

        One program per TILE_I x TILE_J tile of p; X's tile is loaded along its contiguous
        dimension and transposed in registers.
        """
        batch = tl.program_id(2)
        i = tl.program_id(0) * TILE_I + tl.arange(0, TILE_I)
        j = tl.program_id(1) * TILE_J + tl.arange(0, TILE_J)
        if INT64:
            base = batch.to(tl.int64) * rows * cols
            i = i.to(tl.int64)
            j = j.to(tl.int64)
        else:
            base = batch * rows * cols
        ok = (i < rows)[:, None] & (j < cols)[None, :]
        ok_t = (j < cols)[:, None] & (i < rows)[None, :]
        v = tl.load(x + base + j[:, None] * rows + i[None, :], ok_t, other=0.0).to(tl.float32)
        v = tl.trans(v)
        p_offs = base + i[:, None] * cols + j[None, :]
        p = tl.load(param + p_offs, ok, other=0.0)
        amax = tl.load(amax_bits + batch).to(tl.float32, bitcast=True)
        mean_sq_value = tl.load(mean_sq + batch)
        new = _scaled_update(v, amax, mean_sq_value, p, scale, neg_lr, decay_alpha, DECAY)
        tl.store(param + p_offs, new, ok)


def _spec_key(args) -> tuple:
    """What Triton specializes a kernel on, for the runtime arguments of one launch.

    Pointers specialize on dtype and 16-byte alignment; integers on being 1, divisible by 16,
    and fitting in 32 bits; floats not at all.
    """
    key = []
    for arg in args:
        if isinstance(arg, torch.Tensor):
            key.append((arg.dtype, arg.data_ptr() % 16 == 0))
        elif isinstance(arg, bool) or arg is None:
            key.append(arg)
        elif isinstance(arg, int):
            key.append((arg == 1, arg % 16 == 0, -(2**31) <= arg < 2**31))
        elif isinstance(arg, float):
            key.append(float)
        else:
            key.append(arg)
    return tuple(key)


class _Launcher:
    """Launch one ``@triton.jit`` kernel through its cached ``CompiledKernel``.

    ``JITFunction.run`` binds, specializes and hashes every argument on every call, tens of
    microseconds of host time on Grace, and the optimizer phase of the proxy is partly bound by
    the host. The first launch per specialization goes through Triton (compile and cache); later
    ones key on what Triton specializes on (``_spec_key``) and call the compiled launcher
    directly. The kernels take their runtime arguments first and their constexprs last. While a
    Triton launch hook is installed (e.g. a profiler), every launch takes Triton's own path;
    kernels first compiled during CUDA-graph capture are not cached.
    """

    __slots__ = ("fn", "options", "cache")

    def __init__(self, fn, **options):
        self.fn = fn
        self.options = options
        self.cache = {}

    def __call__(self, grid, args, constexprs):
        key = (_spec_key(args), constexprs)
        kernel = self.cache.get(key)
        hook = _triton_knobs.runtime.launch_enter_hook
        if kernel is None or (hook is not None and getattr(hook, "calls", True)):
            compiled = self.fn[grid](*args, *constexprs, **self.options)
            if kernel is None and not torch.cuda.is_current_stream_capturing():
                self.cache[key] = compiled
            return
        grid = (*grid, 1, 1)
        kernel.run(
            grid[0],
            grid[1],
            grid[2],
            torch._C._cuda_getCurrentRawStream(args[0].device.index),
            kernel.function,
            kernel.packed_metadata,
            None,
            None,
            None,
            *args,
            *constexprs,
        )


if HAVE_TRITON:
    _momentum_launch = _Launcher(_muon_momentum_kernel, num_warps=_WARPS, enable_fp_fusion=False)
    _prenormalize_launch = _Launcher(
        _muon_prenormalize_kernel, num_warps=_WARPS, enable_fp_fusion=False
    )
    _absmax_launch = _Launcher(_muon_absmax_kernel, num_warps=_WARPS, enable_fp_fusion=False)
    _square_launch = _Launcher(_muon_square_kernel, num_warps=_WARPS, enable_fp_fusion=False)
    _update_launch = _Launcher(_muon_update_kernel, num_warps=_WARPS, enable_fp_fusion=False)
    _update_transposed_launch = _Launcher(
        _muon_update_transposed_kernel, num_warps=_TILE_WARPS, enable_fp_fusion=False
    )
else:  # Callers check HAVE_TRITON first.
    _momentum_launch = _prenormalize_launch = _absmax_launch = None
    _square_launch = _update_launch = _update_transposed_launch = None


def _device(tensor: torch.Tensor):
    """Run on ``tensor``'s device (Triton launches on the current device)."""
    if tensor.device.index == torch.cuda.current_device():
        return contextlib.nullcontext()
    return torch.cuda.device(tensor.device)


def _int64(numel: int) -> bool:
    return numel >= _INT32_LIMIT


def momentum_update(
    grad: torch.Tensor,
    momentum_buffer: torch.Tensor,
    momentum: float,
    nesterov: bool,
    grad_scale: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """``momentum_buffer.lerp_(grad, 1 - momentum)`` and, with ``nesterov``, returns
    ``grad.lerp(momentum_buffer, momentum)`` (a new contiguous tensor); else the buffer.

    ``grad_scale`` (a one-element FP32 tensor on grad's device): use ``grad * grad_scale``,
    multiplied as the gradient clip's TE kernel multiplies (``_clip_multiply``), in place of
    ``grad``, which is left unchanged.
    """
    numel = grad.numel()
    out = torch.empty_like(grad) if nesterov else momentum_buffer
    momentum_weight = _f32(1 - momentum)
    nesterov_weight = _f32(momentum)
    scale_grad = grad_scale is not None
    if scale_grad and (
        grad_scale.dtype != torch.float32
        or grad_scale.numel() != 1
        or grad_scale.device != grad.device
    ):
        raise ValueError("grad_scale must be a one-element FP32 tensor on the gradient's device")
    with _device(grad):
        _momentum_launch(
            (triton.cdiv(numel, _BLOCK),),
            (
                grad,
                momentum_buffer,
                out,
                grad_scale if scale_grad else grad,  # unread without SCALE_GRAD
                numel,
                momentum_weight,
                _f32(1.0 - momentum_weight),
                nesterov_weight,
                _f32(1.0 - nesterov_weight),
            ),
            (
                abs(momentum_weight) < 0.5,
                abs(nesterov_weight) < 0.5,
                nesterov,
                scale_grad,
                _BLOCK,
                _int64(numel),
            ),
        )
    return out


def prenormalize(
    src: torch.Tensor, norms: torch.Tensor, eps: float, dtype: torch.dtype, amax_bits: torch.Tensor
) -> torch.Tensor:
    """``(src / norms.clamp_min(eps)).to(dtype)`` for a contiguous ``src`` ([..., M, N]) and its
    per-matrix ``norms`` ([..., 1, 1]); returns a contiguous tensor of src's shape. Zeroes
    ``amax_bits`` (one int32 per matrix) for ``absmax``."""
    numel = src.numel()
    batch_numel = src.shape[-1] * src.shape[-2]
    num_batches = numel // batch_numel
    out = torch.empty(src.shape, dtype=dtype, device=src.device)
    with _device(src):
        _prenormalize_launch(
            (triton.cdiv(numel, _BLOCK),),
            (src, norms, out, amax_bits, numel, batch_numel, num_batches, _f32(eps)),
            (_BLOCK, max(16, triton.next_power_of_2(num_batches)), num_batches > 1, _int64(numel)),
        )
    return out


def absmax(x: torch.Tensor, amax_bits: torch.Tensor) -> None:
    """Atomic max of the bits of |x| per matrix of the contiguous ``x`` into ``amax_bits``
    (zeroed by ``prenormalize``)."""
    batch_numel = x.shape[-1] * x.shape[-2]
    num_batches = x.numel() // batch_numel
    with _device(x):
        _absmax_launch(
            (triton.cdiv(batch_numel, _BLOCK * _ABSMAX_ITERS), num_batches),
            (x, amax_bits, batch_numel),
            (_BLOCK, _ABSMAX_ITERS, _int64(x.numel())),
        )


def square(x: torch.Tensor, amax_bits: torch.Tensor) -> torch.Tensor:
    """``(float(x) / a') ** 2`` for the contiguous ``x``, as a contiguous FP32 tensor."""
    numel = x.numel()
    out = torch.empty(x.shape, dtype=torch.float32, device=x.device)
    with _device(x):
        _square_launch(
            (triton.cdiv(numel, _BLOCK),),
            (x, amax_bits, out, numel, x.shape[-1] * x.shape[-2]),
            (_BLOCK, x.dim() == 3 and x.shape[0] > 1, _int64(numel)),
        )
    return out


def update(
    param: torch.Tensor,
    x: torch.Tensor,
    transposed: bool,
    amax_bits: torch.Tensor,
    mean_sq: torch.Tensor,
    *,
    scale: float,
    lr: float,
    decay_alpha: Optional[float],
) -> None:
    """p = p (+ decay_alpha * p) + (-lr) * ((float(O) / a') / r') * scale, in place.

    ``x`` is the contiguous last Newton-Schulz iterate; O = x, or x with its last two dims
    transposed (``transposed``), has p's shape when viewed per matrix.
    """
    numel = param.numel()
    decay = decay_alpha is not None
    scalars = (_f32(scale), _f32(-lr), _f32(decay_alpha) if decay else 0.0)
    with _device(param):
        if not transposed:
            _update_launch(
                (triton.cdiv(numel, _BLOCK),),
                (param, x, amax_bits, mean_sq, numel, x.shape[-1] * x.shape[-2], *scalars),
                (decay, _BLOCK, x.dim() == 3 and x.shape[0] > 1, _int64(numel)),
            )
            return
        rows, cols = x.shape[-1], x.shape[-2]
        num_batches = numel // (rows * cols)
        _update_transposed_launch(
            (triton.cdiv(rows, _TILE_I), triton.cdiv(cols, _TILE_J), num_batches),
            (param, x, amax_bits, mean_sq, rows, cols, *scalars),
            (decay, _TILE_I, _TILE_J, _int64(numel)),
        )


def tensors_supported(param: torch.Tensor, grad: torch.Tensor, momentum: torch.Tensor) -> bool:
    """Whether the kernels can update ``param`` (tensor properties only).

    FP32 2D or 3D CUDA tensors of one shape on one device, contiguous and non-overlapping, at
    most ``_MAX_BATCH`` matrices and no empty matrix. The optimizer checks its own settings.
    """
    if not HAVE_TRITON or momentum is None:
        return False
    tensors = (param, grad, momentum)
    if any(
        not isinstance(t, torch.Tensor)
        or not t.is_cuda
        or t.dtype != torch.float32
        or t.dim() not in (2, 3)
        or t.shape != param.shape
        or t.device != param.device
        or not t.is_contiguous()
        for t in tensors
    ):
        return False
    if param.numel() == 0 or param.numel() // (param.shape[-1] * param.shape[-2]) > _MAX_BATCH:
        return False
    nbytes = param.numel() * 4
    spans = sorted((t.data_ptr(), t.data_ptr() + nbytes) for t in tensors)
    return all(end <= start for (_, end), (start, _) in zip(spans, spans[1:]))


def newton_schulz_supported(coefficient_type: str, num_ns_steps: int, use_syrk: bool) -> bool:
    """Whether ``newton_schulz_rms_update`` reproduces the installed Emerging-Optimizers'
    ``newton_schulz`` for these settings (its coefficient tables and step functions exist, the
    coefficient type has a table and the step count is valid for it)."""
    if not HAVE_TRITON:
        return False
    try:
        from emerging_optimizers.orthogonalized_optimizers import muon_utils
    except ImportError:
        return False
    names = [
        "_COEFFICIENT_SETS",
        "_COEFFICIENT_ITER_MODES",
        "get_coefficient_iterator",
        "newton_schulz_step",
        "batched_newton_schulz_step",
    ]
    if use_syrk:
        names += ["newton_schulz_step_tsyrk", "batched_newton_schulz_step_tsyrk"]
    if not all(hasattr(muon_utils, name) for name in names):
        return False
    sets = muon_utils._COEFFICIENT_SETS.get(coefficient_type)
    return (
        sets is not None
        and type(num_ns_steps) is int
        and num_ns_steps >= 1
        and (coefficient_type != "cubic5" or num_ns_steps == len(sets))
    )


def _newton_schulz_plan(
    muon_utils, x: torch.Tensor, steps: int, coefficient_type: str, use_syrk: bool
):
    """Coefficients and step function of Emerging-Optimizers' ``newton_schulz`` for ``x``.

    Mirrors its dispatch for an unsharded input (no TP group): the coefficient iterator, the
    batched step for 3D input, and with FP32 matmul precision "medium" the BF16 iterate and,
    with ``use_syrk``, the SYRK steps for 8-aligned shapes (not for the shapes that
    ``MCORE_MUON_SYRK_BY_SHAPE`` keeps on cuBLAS, as the reference is then called without
    ``use_syrk``). Returns (coefficients, step function, iterate dtype); raises like the
    reference for unknown coefficient types.
    """
    if coefficient_type not in muon_utils._COEFFICIENT_SETS:
        raise ValueError(f"Invalid coefficient type: {coefficient_type}")
    coefficient_sets = muon_utils._COEFFICIENT_SETS[coefficient_type]
    if coefficient_type == "cubic5" and steps != len(coefficient_sets):
        raise ValueError(f"cubic5 is a fixed {len(coefficient_sets)}-step schedule; got {steps}")
    mode = muon_utils._COEFFICIENT_ITER_MODES.get(coefficient_type, "cycle")
    coefficients = list(muon_utils.get_coefficient_iterator(steps, coefficient_sets, mode=mode))
    batched = x.ndim == 3
    step_fn = muon_utils.batched_newton_schulz_step if batched else muon_utils.newton_schulz_step
    if torch.get_float32_matmul_precision() != "medium":
        return coefficients, step_fn, torch.float32
    # MCORE_MUON_SYRK_BY_SHAPE: the inputs listed for the GPU keep the cuBLAS steps.
    if (
        use_syrk
        and x.size(-1) % 8 == 0
        and x.size(-2) % 8 == 0
        and muon_syrk_configs.use_syrk_for(x)
    ):
        step_fn = (
            muon_utils.batched_newton_schulz_step_tsyrk
            if batched
            else muon_utils.newton_schulz_step_tsyrk
        )
    return coefficients, step_fn, torch.bfloat16


def newton_schulz_rms_update(
    param: torch.Tensor,
    x: torch.Tensor,
    *,
    lr: float,
    decay_alpha: Optional[float],
    num_ns_steps: int,
    coefficient_type: str,
    use_syrk: bool,
    scale: float,
    eps: float = 1e-15,
) -> None:
    """Orthogonalize ``x`` and apply the RMS-scaled update (with weight decay) to ``param``.

    The reference is Emerging-Optimizers' ``newton_schulz`` without a TP group followed by
    ``TensorParallelMuon``'s RMS scaling and ``p.add_(update, alpha=-lr)``, with the decoupled
    weight decay ``p.add_(p, alpha=decay_alpha)`` (if given) applied first. ``x`` is the
    contiguous momentum (or Nesterov) matrix, 2D or a 3D batch of matrices, as the reference's
    ``orthogonalize`` hands it to Newton-Schulz; ``param`` is contiguous with x's number of
    elements and the update's layout. Call under the optimizer's FP32 matmul precision.
    """
    from emerging_optimizers.orthogonalized_optimizers import muon_utils

    transpose = x.size(-2) > x.size(-1)
    view = x.mT if transpose else x
    # F.normalize's reduction, on the same view as the reference's.
    norms = view.norm(2, (-2, -1), keepdim=True)
    coefficients, step_fn, dtype = _newton_schulz_plan(
        muon_utils, x, num_ns_steps, coefficient_type, use_syrk
    )
    num_batches = x.numel() // (x.shape[-1] * x.shape[-2])
    amax_bits = torch.empty(num_batches, dtype=torch.int32, device=x.device)
    iterate = prenormalize(x, norms.reshape(-1).contiguous(), eps, dtype, amax_bits)
    if transpose:
        iterate = iterate.mT
    for a, b, c in coefficients:
        iterate = step_fn(iterate, a, b, c, tp_group=None)
    if not iterate.is_contiguous():  # Not produced by the GEMM steps; keep the reference ops.
        _reference_rms_update(param, iterate, transpose, lr, decay_alpha, scale)
        return
    absmax(iterate, amax_bits)
    squares = square(iterate, amax_bits)
    mean_sq = (squares.mT if transpose else squares).mean(dim=(-2, -1), keepdim=True)
    update(
        param,
        iterate,
        transpose,
        amax_bits,
        mean_sq.reshape(-1).contiguous(),
        scale=scale,
        lr=lr,
        decay_alpha=decay_alpha,
    )


def _reference_rms_update(param, iterate, transpose, lr, decay_alpha, scale) -> None:
    """The reference's RMS scaling and update from the last Newton-Schulz iterate."""
    orth = iterate.to(torch.float32)
    if transpose:
        orth = orth.mT
    maximum = orth.abs().amax(dim=(-2, -1), keepdim=True)
    normalized = orth / maximum.masked_fill(maximum == 0, 1)
    rms = normalized.square().mean(dim=(-2, -1), keepdim=True).sqrt()
    orth = normalized / rms.masked_fill(rms == 0, 1) * scale
    if decay_alpha is not None:
        param.add_(param, alpha=decay_alpha)
    param.add_(orth.reshape(param.shape), alpha=-lr)
