# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""CuTe DSL kernels for packed KDA preprocessing on Blackwell SM10x.

Each warp applies a causal four-tap filter to one or two 128-channel heads.
Q and K stay unnormalized when the recurrence owns L2 normalization.
Independent warps in the grid compute beta. NCCL exchanges the three
boundary rows between CP neighbors.
Only the local L2 backward needs to reconstruct Q/K SiLU and save the CP halo.
"""

from typing import Callable

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
import triton
import triton.language as tl
from cutlass import BFloat16, Float32, const_expr
from cutlass._mlir.dialects import llvm
from cutlass.cute.runtime import from_dlpack, make_fake_stream
from cutlass.cutlass_dsl import T, dsl_user_op
from torch import Tensor

from megatron.core.fusions import fused_pre_kda as pre
from megatron.core.fusions.fused_pre_gated_delta_rule import _L2NORM_EPS


@triton.jit
def _document_positions(cu_seqlens, out, offset, n, sequences, BLOCK: tl.constexpr):
    """Encode tap validity once per token instead of searching per head."""
    t = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    pos = t + offset
    lo = tl.full((BLOCK,), 0, tl.int32)
    hi = tl.full((BLOCK,), sequences, tl.int32)
    size = sequences
    while size > 1:
        mid = (lo + hi) // 2
        right = tl.load(cu_seqlens + mid) <= pos
        lo = tl.where(right, mid, lo)
        hi = tl.where(right, hi, mid)
        size = (size + 1) // 2
    tl.store(out + t, pos - tl.load(cu_seqlens + lo), t < n)


@dsl_user_op
def _op(op, *args, loc=None, ip=None):
    """Emit a scalar FP32 operation with explicit rounding semantics."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(x).ir_value(loc=loc, ip=ip) for x in args],
            op,
            "=f" + ",f" * len(args),
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


@dsl_user_op
def _accumulate(ptr, a, b, c, d, loc=None, ip=None):
    """Reduce four naturally aligned filter gradients per lane."""
    llvm.inline_asm(
        None,
        [ptr.toint().ir_value(loc=loc, ip=ip)]
        + [Float32(x).ir_value(loc=loc, ip=ip) for x in (a, b, c, d)],
        "red.relaxed.gpu.global.add.v4.f32 [$0], {$1, $2, $3, $4};",
        "l,f,f,f,f,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@cute.jit
def _sigmoid(x):
    return cute.arch.rcp_approx(1.0 + _op("ex2.approx.f32 $0, $1;", x * (-1.4426950408889634)))


@cute.jit
def _inv(x):
    return _op(
        "div.full.f32 $0, 0f3F800000, $1;", _op("sqrt.approx.ftz.f32 $0, $1;", x + _L2NORM_EPS)
    )


@cute.jit
def _load(x, off, width: cutlass.Constexpr):
    return (
        cute.make_tensor(x.iterator + cute.assume(off, divby=width), cute.make_layout(width))
        .load()
        .to(Float32)
    )


@cute.jit
def _store(x, off, v):
    width = cute.size(v.shape)
    cute.make_tensor(x.iterator + cute.assume(off, divby=width), cute.make_layout(width)).store(
        v.to(BFloat16)
    )


@cute.jit
def _sig(x):
    width = cute.size(x.shape)
    result = cute.make_rmem_tensor(width, Float32)
    for i in cutlass.range_constexpr(width):
        result[i] = _sigmoid(x[i])
    return result.load()


@cute.jit
def _dot(a, b):
    # Accumulate eight elements per lane, then reduce each 128-wide head.
    acc = Float32(0.0)
    for i in cutlass.range_constexpr(8):
        acc = _op("fma.rn.f32 $0,$1,$2,$3;", a[i], b[i], acc)
    for lg in cutlass.range_constexpr(4):
        acc = acc + cute.arch.shuffle_sync_bfly(acc, 8 >> lg)
    return acc


@cute.jit
def _dots(a, b):
    # Accumulate dot(s, s) and dot(s, dy) together without reassociation.
    t = Float32(0.0)
    v = Float32(0.0)
    for i in cutlass.range_constexpr(8):
        t, v = cute.arch.fma_packed_f32x2((a[i], a[i]), (a[i], b[i]), (t, v))
    for lg in cutlass.range_constexpr(4):
        tt = cute.arch.shuffle_sync_bfly(t, 8 >> lg)
        vv = cute.arch.shuffle_sync_bfly(v, 8 >> lg)
        t, v = cute.arch.add_packed_f32x2((t, v), (tt, vv))
    return _inv(t), v


@cute.jit
def _fma(a, b, c):
    width = cute.size(a.shape)
    result = cute.make_rmem_tensor(width, Float32)
    for i in cutlass.range_constexpr(width // 2):
        j = 2 * i
        x, y = cute.arch.fma_packed_f32x2((a[j], a[j + 1]), (b[j], b[j + 1]), (c[j], c[j + 1]))
        result[j] = x
        result[j + 1] = y
    return result.load()


@cute.jit
def _mul(a, b):
    """Round each tap product before adding it, matching packed causal-conv1d."""
    width = cute.size(a.shape)
    result = cute.make_rmem_tensor(width, Float32)
    for i in cutlass.range_constexpr(width // 2):
        j = 2 * i
        x, y = cute.arch.mul_packed_f32x2((a[j], a[j + 1]), (b[j], b[j + 1]))
        result[j] = x
        result[j + 1] = y
    return result.load()


class _Plan:
    """Shape-specialized forward or backward launch on the current CUDA stream."""

    def __init__(self, n: int, c: int, back: bool, halo: bool, packed: bool, normalize: bool):
        self.n = n
        self.c = c
        self.back = back
        self.halo = halo
        self.packed = packed
        self.normalize = normalize
        # L2 reduction order depends on eight elements per lane. Without
        # the reduction, a narrower vector frees registers in backward.
        self.width = 8 if normalize else 4
        self.tile = 64 if n % 64 == 0 else 32
        if back and n % 128 == 0:
            self.tile = 128
        elif not back and normalize:
            self.tile = 32
        self.unroll = 4 if not (normalize or back) else 1
        self.warps = 1 if back else 2
        self.stripes = c // (32 * self.width)
        self.ntiles = n // self.tile
        self.count = 3 * self.stripes * self.ntiles

    @cute.jit
    def __call__(
        self,
        x: cute.Tensor,
        w: cute.Tensor,
        left: cute.Tensor,
        q: cute.Tensor,
        k: cute.Tensor,
        v: cute.Tensor,
        s: cute.Tensor,
        dx: cute.Tensor,
        dl: cute.Tensor,
        dw: cute.Tensor,
        pos: cute.Tensor,
        beta: cute.Tensor,
        db: cute.Tensor,
        out: cute.Tensor,
        stream: cuda.CUstream,
    ):
        # Additional warps apply beta sigmoid (or its backward) at one scalar per lane.
        nwarps = self.count + self.n * (self.c // 128) // 32
        self.kernel(x, w, left, q, k, v, s, dx, dl, dw, pos, beta, db, out).launch(
            grid=[(nwarps + self.warps - 1) // self.warps, 1, 1],
            block=[32 * self.warps, 1, 1],
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        x: cute.Tensor,
        w: cute.Tensor,
        left: cute.Tensor,
        q: cute.Tensor,
        k: cute.Tensor,
        v: cute.Tensor,
        s: cute.Tensor,
        dx: cute.Tensor,
        dl: cute.Tensor,
        dw: cute.Tensor,
        pos: cute.Tensor,
        beta: cute.Tensor,
        db: cute.Tensor,
        out: cute.Tensor,
    ):
        """Assign each warp to a Q, K, V tile or to a group of beta elements."""
        tid, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        lane = tid % 32
        pid = bid * self.warps + tid // 32
        if pid >= self.count:
            i = (pid - self.count) * 32 + lane
            if i < self.n * (self.c // 128):
                b = _sigmoid(Float32(beta[i]))
                if const_expr(self.back):
                    b = Float32(db[i]) * b * (1.0 - b)
                out[i] = b.to(out.element_type)
        else:
            plane = pid // (self.stripes * self.ntiles)
            j = ((pid % self.stripes) * 32 + lane) * self.width
            start = (pid // self.stripes % self.ntiles) * self.tile
            col = plane * self.c + j
            if const_expr(self.packed):
                # A tile needs per-row masks only when its entire input window
                # (including up to three backward lookahead rows) spans a boundary.
                last = start + self.tile - 1
                if const_expr(self.back):
                    if last + 3 < self.n:
                        last = last + 3
                if pos[last] < last - start + 3:
                    self.project(
                        x, w, left, q, k, v, s, dx, dl, dw, pos, start, j, col, plane, True
                    )
                else:
                    self.project(
                        x, w, left, q, k, v, s, dx, dl, dw, pos, start, j, col, plane, False
                    )
            else:
                self.project(x, w, left, q, k, v, s, dx, dl, dw, pos, start, j, col, plane, False)

    @cute.jit
    def project(
        self,
        x,
        w,
        left,
        q,
        k,
        v,
        s,
        dx,
        dl,
        dw,
        pos,
        start,
        j,
        col,
        plane,
        masked: cutlass.Constexpr,
    ):
        """Specialize L2 normalization away for V."""
        ptr = q.iterator
        if plane == 1:
            ptr = k.iterator
        if plane == 2:
            ptr = v.iterator
        y = cute.make_tensor(ptr, q.layout)
        if const_expr(self.normalize):
            if plane == 2:
                self.roll(x, w, left, y, s, dx, dl, dw, pos, start, j, col, False, masked)
            else:
                self.roll(x, w, left, y, s, dx, dl, dw, pos, start, j, col, True, masked)
        else:
            self.roll(x, w, left, y, s, dx, dl, dw, pos, start, j, col, False, masked)

    @cute.jit
    def roll(
        self,
        x,
        w,
        left,
        y,
        s,
        dx,
        dl,
        dw,
        pos,
        start,
        j,
        col,
        qk: cutlass.Constexpr,
        masked: cutlass.Constexpr,
    ):
        """Roll over a time tile with lookahead for input and gradient loads."""
        width = self.width
        c = self.c
        stride = 3 * c
        tile = self.tile
        zero = cute.full((width,), 0.0, Float32)
        one = cute.full((width,), 1.0, Float32)
        w0 = _load(w, col, width)
        w1 = _load(w, col + stride, width)
        w2 = _load(w, col + stride * 2, width)
        w3 = _load(w, col + stride * 3, width)
        x0, x1, x2 = zero, zero, zero
        if start > 0:
            x0 = _load(x, (start - 3) * stride + col, width)
            x1 = _load(x, (start - 2) * stride + col, width)
            x2 = _load(x, (start - 1) * stride + col, width)
        else:
            if const_expr(self.halo and not self.back):
                x0 = _load(left, col, width)
                x1 = _load(left, col + stride, width)
                x2 = _load(left, col + stride * 2, width)
        dw0, dw1, dw2, dw3 = zero, zero, zero, zero
        g0, g1, prev = zero, zero, zero
        limit = tile + 3 if const_expr(self.back) else tile
        next_x = _load(x, start * stride + col, width).to(BFloat16)
        next_dy = zero.to(BFloat16)
        if const_expr(self.back):
            next_dy = _load(y, start * c + j, width).to(BFloat16)
        # Use two rows of lookahead for local L2. The shorter backward
        # prefers one row while the lighter forward can hide three loads.
        future_x = zero.to(BFloat16)
        future_dy = zero.to(BFloat16)
        ahead = zero.to(BFloat16)
        if const_expr(self.normalize or not self.back):
            future_x = _load(x, (start + 1) * stride + col, width).to(BFloat16)
        if const_expr(self.normalize and self.back):
            future_dy = _load(y, (start + 1) * c + j, width).to(BFloat16)
        if const_expr(not self.normalize and not self.back):
            ahead = _load(x, (start + 2) * stride + col, width).to(BFloat16)
        for i in cutlass.range(0, limit, unroll=self.unroll):
            t = start + i
            x3 = next_x.to(Float32)
            dy = next_dy.to(Float32)
            if const_expr(self.normalize):
                next_x = future_x
                next_dy = future_dy
                if t + 2 < self.n:
                    future_x = _load(x, (t + 2) * stride + col, width).to(BFloat16)
                    if const_expr(self.back):
                        future_dy = _load(y, (t + 2) * c + j, width).to(BFloat16)
                elif const_expr(self.back):
                    future_x = zero.to(BFloat16)
                    future_dy = zero.to(BFloat16)
            elif const_expr(self.back):
                if t + 1 < self.n:
                    next_x = _load(x, (t + 1) * stride + col, width).to(BFloat16)
                    next_dy = _load(y, (t + 1) * c + j, width).to(BFloat16)
                else:
                    next_x = zero.to(BFloat16)
                    next_dy = zero.to(BFloat16)
            else:
                next_x = future_x
                future_x = ahead
                ahead = zero.to(BFloat16)
                if t + 3 < self.n:
                    ahead = _load(x, (t + 3) * stride + col, width).to(BFloat16)
            p = cutlass.Int32(3)
            if const_expr(masked):
                if t < self.n:
                    p = pos[t]
                if p < 3:
                    x0 = zero
                if p < 2:
                    x1 = zero
                if p < 1:
                    x2 = zero
            z = _fma(x3, w3, _fma(x2, w2, _fma(x0, w0, x1 * w1)))
            if const_expr(self.back):
                if const_expr(qk):
                    # Rebuild SiLU with both BF16 round trips. Local convolution
                    # omits the CP halo in backward, so reuse its first three rows.
                    u = z.to(BFloat16).to(Float32)
                    act = (u * _sig(u)).to(BFloat16).to(Float32)
                    if const_expr(self.halo):
                        if t < 3:
                            act = _load(s, t * 2 * c + col, width)
                    inv, dot = _dots(act, dy)
                    scale = cute.full((width,), inv, Float32)
                    dy = (
                        _fma(scale, dy, (act * (inv * inv * inv)) * (-dot)).to(BFloat16).to(Float32)
                    )
                if const_expr(self.halo):
                    if t < 3:
                        _store(dl, t * stride + col, dy)
                sig = _sig(z)
                dz = dy * (sig * _fma(z, one - sig, one))
                part = dz
                if i >= tile:
                    part = zero
                dw0 = _fma(part, x0, dw0)
                dw1 = _fma(part, x1, dw1)
                dw2 = _fma(part, x2, dw2)
                dw3 = _fma(part, x3, dw3)
                a, b, d = dz, dz, dz
                if const_expr(masked):
                    if p < 3:
                        a = zero
                    if p < 2:
                        b = zero
                    if p < 1:
                        d = zero
                # Packed causal convolution masks each product before accumulation.
                grad = _mul(a, w0) + g0
                g0 = _mul(b, w1) + g1
                g1 = _mul(d, w2) + _mul(prev, w3)
                prev = dz
                if i >= 3:
                    _store(dx, (t - 3) * stride + col, grad)
            else:
                u = z.to(BFloat16).to(Float32)
                act = u * _sig(u)
                if const_expr(qk):
                    act = act.to(BFloat16).to(Float32)
                    if const_expr(self.halo):
                        if t < 3:
                            _store(s, t * 2 * c + col, act)
                    act = act * _inv(_dot(act, act))
                _store(y, t * c + j, act)
            x0, x1, x2 = x1, x2, x3
        if const_expr(self.back):
            for z in cutlass.range_constexpr(width // 4):
                k = z * 4
                ptr = dw.iterator + col + k
                _accumulate(ptr, dw0[k], dw0[k + 1], dw0[k + 2], dw0[k + 3])
                _accumulate(ptr + stride, dw1[k], dw1[k + 1], dw1[k + 2], dw1[k + 3])
                _accumulate(ptr + stride * 2, dw2[k], dw2[k + 1], dw2[k + 2], dw2[k + 3])
                _accumulate(ptr + stride * 3, dw3[k], dw3[k + 1], dw3[k + 2], dw3[k + 3])


_CACHE: dict[tuple, Callable] = {}


def _launch(x, weight, left, vectors, silu, beta, dbeta, bout, cu, offset, dx, normalize):
    """Compile once per layout. Unused operands alias valid tensors.

    With local normalization, forward returns the three rows needed at the
    CP boundary. Backward returns the filter gradient and, on ranks with a
    left neighbor, the local convolution gradient for boundary correction.
    """
    n, _, channels = x.shape
    c = channels // 3
    back = dx is not None
    if not back:
        silu = x.new_empty((3, 2 * c)) if normalize else None
    halo = left is not None
    pos = cu
    packed = cu.numel() > 2
    if packed:
        pos = cu.new_empty((n,))
        _document_positions[((n + 255) // 256,)](cu, pos, offset, n, cu.numel() - 1, 256)
    dl = torch.empty_like(left) if back and halo else x
    dw = x.new_zeros((4, channels), dtype=torch.float32) if back else bout
    w = weight.view(-1, 4).t().contiguous()
    args = [
        x,
        w,
        left if halo else x,
        *vectors,
        silu if silu is not None else x,
        dx if back else x,
        dl,
        dw,
        pos,
        beta,
        dbeta if back else bout,
        bout,
    ]
    args = [v.view(-1) for v in args]
    if any(v.data_ptr() % 16 for v in args):
        raise ValueError("CuTe KDA requires 16-byte aligned inputs and gradients.")
    key = (x.device, n, c, back, halo, packed, normalize, tuple((a.dtype, a.numel()) for a in args))
    if key not in _CACHE:
        spec = _Plan(n, c, back, halo, packed, normalize)
        desc = [from_dlpack(a.detach(), assumed_align=16, enable_tvm_ffi=True) for a in args]
        _CACHE[key] = cute.compile(
            spec, *desc, make_fake_stream(use_tvm_ffi_env_stream=False), options="--enable-tvm-ffi"
        )
    _CACHE[key](*args, cuda.CUstream(torch.cuda.current_stream(x.device).cuda_stream))
    if back:
        return dw.t().to(dtype=weight.dtype, memory_format=torch.contiguous_format), (
            dl if halo else None
        )

    return silu


def _aligned(tensor: Tensor) -> Tensor:
    """Keep the alignment promised by the grid even for contiguous slices."""
    if tensor.data_ptr() % 16:
        return tensor.clone(memory_format=torch.contiguous_format)
    return tensor.contiguous()


class _CuTePreKDA(torch.autograd.Function):
    """Coordinate the forward and backward grids with the existing CP boundary exchange."""

    @staticmethod
    def forward(ctx, x, raw, gate, beta, weight, cu, group, normalize):
        """Compute recurrence inputs with a single QKV and beta launch."""
        t, _, channels = x.shape
        heads = channels // 384
        shape = (1, t, heads, 128)
        left, recv, send, send_buffer = pre._start_left_boundary_exchange(
            x, conv_dim=channels, boundary=3, cp_group=group
        )
        ctx.group = group
        ctx.normalize = normalize
        ctx.offset = t * group.rank()
        q, k = x.new_empty((2, *shape)).unbind()
        v = x.new_empty(shape)
        bo = beta.new_empty((1, t, heads), dtype=torch.float32)
        # Also wait on the send-only rank. Otherwise this long-running
        # grid can delay the NCCL send needed by its neighbor.
        pre._wait_distributed_ops(send)
        del send_buffer
        pre._wait_distributed_ops(recv)
        silu = _launch(
            x, weight, left, (q, k, v), None, beta, None, bo, cu, ctx.offset, None, normalize
        )
        ctx.save_for_backward(x, weight, beta, silu, left, cu)
        return q, k, v, gate.view(shape), bo, raw.view(shape)

    @staticmethod
    def backward(ctx, dq, dk, dv, dgate, dbeta, draw):
        """Differentiate projections and apply the existing packed CP gradient correction."""
        x, weight, beta, silu, left, cu = ctx.saved_tensors
        t, _, channels = x.shape
        group = ctx.group
        dx = torch.empty_like(x)
        db = torch.empty_like(beta)
        dw, halo = _launch(
            x,
            weight,
            left,
            (_aligned(dq), _aligned(dk), _aligned(dv)),
            silu,
            beta,
            _aligned(dbeta),
            db,
            cu,
            ctx.offset,
            dx,
            ctx.normalize,
        )
        dl = None
        if left is not None:
            dl = pre._triton_conv_silu_boundary_backward(
                x,
                weight,
                dw,
                halo.permute(1, 2, 0),
                dx,
                left,
                cu_seqlens=cu,
                global_token_offset=ctx.offset,
                global_seq_len=t * group.size(),
                apply_main_correction=True,
            )
        dr, recv, send, send_buffer = pre._start_boundary_grad_exchange(
            x, dl, conv_dim=channels, boundary=3, cp_group=group
        )
        pre._wait_distributed_ops(recv)
        dw = pre._triton_finalize_kda_backward(dw, weight, dx, dr, conv_dim=channels, boundary=3)
        pre._wait_distributed_ops(send)
        del send_buffer
        return dx, draw.reshape(t, 1, -1), dgate.reshape(t, 1, -1), db, dw, None, None, None


def cute_pre_kda(
    qkv: Tensor,
    raw_g: Tensor,
    gate: Tensor,
    beta: Tensor,
    weight: Tensor,
    cu_seqlens: Tensor | None,
    cp_group: torch.distributed.ProcessGroup | None,
    num_heads: int,
    head_dim: int,
    defer_qk_l2norm: bool = False,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Check the CuTe specialization after the common pre-GDR validation."""
    if torch.are_deterministic_algorithms_enabled():
        raise RuntimeError("CuTe KDA filter gradients use atomic reductions.")
    if torch.cuda.get_device_capability(qkv.device)[0] != 10:
        raise RuntimeError("CuTe KDA requires a Blackwell SM10x GPU.")
    if cp_group is None or cp_group.size() < 2 or cu_seqlens is None:
        raise ValueError("CuTe KDA requires packed THD with chunkwise CP > 1.")
    if (
        num_heads <= 0
        or num_heads % 2
        or head_dim != 128
        or weight.shape != (qkv.shape[-1], 1, 4)
        or qkv.shape[0] % 32
        or (qkv.shape[0] + 3) * qkv.shape[-1] >= 2**31
    ):
        raise ValueError(
            "CuTe KDA requires pairs of 128-wide heads, a width-four filter, "
            "a local token count divisible by 32 and 32-bit element offsets."
        )
    if any(
        t.dtype != torch.bfloat16 or t.device != qkv.device or not t.is_contiguous()
        for t in (qkv, raw_g, gate, beta, weight)
    ):
        raise ValueError("CuTe KDA requires contiguous BF16 projections and weights on one GPU.")
    if cu_seqlens.device != qkv.device or any(t.data_ptr() % 16 for t in (qkv, beta)):
        raise ValueError("CuTe KDA requires local sequence offsets and aligned QKV and beta.")
    return _CuTePreKDA.apply(
        qkv, raw_g, gate, beta, weight, _aligned(cu_seqlens), cp_group, not defer_qk_l2norm
    )
