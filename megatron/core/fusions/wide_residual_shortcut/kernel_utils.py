# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Shared tensor contracts, numerical primitives and storage utilities."""

import types
from dataclasses import dataclass
from typing import NamedTuple

import torch
import triton
import triton.language as tl
from triton.experimental import gluon as g
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language import BlockedLayout, NVMMASharedLayout
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor

# A reader output or update gradient can emit both formats from the same values.
OUTPUT_FORMATS = ("bf16", "mxfp8", "both")

# Host forms of Triton's integer helpers: their constexpr-function wrappers cost ~1 us a call.
cdiv, next_power_of_2 = triton.cdiv.fn, triton.next_power_of_2.fn


@dataclass(frozen=True)
class SavedWrite:
    """Forward state for replaying one write and differentiating its readers.

    update [Tensor]: BF16 branch update [M, H], or the BF16 sum of both shortcut branches.
    coefficients [Tensor]: FP32 table [8 * S] for S streams. The first four rows hold
        write, retention and up to two read coefficients. The last four hold their derivatives.
    gammas [tuple[Tensor, ...]]: One detached RMSNorm weight [H] per reader.
    rstd [tuple[Tensor, ...]]: One saved FP32 inverse RMS [M] per reader.
    controller_sizes [tuple[int, ...]]: Original logit buffer lengths in write, retention,
        then reader order. They include padding. Zero denotes an absent retention parameter.
    num_streams [int]: Number of residual streams S.
    has_retention [bool]: True for learned retention. Fixed retention has coefficient one.
    update_count [int]: Number of branch updates that contributed to the write, one or two.
    compact_scales_for_tp [tuple[bool, ...]]: Per-reader flags selecting compact MXFP8
        scales for tensor-parallel gathering. An empty tuple selects GEMM layout for all.
    """

    update: torch.Tensor
    coefficients: torch.Tensor
    gammas: tuple
    rstd: tuple
    controller_sizes: tuple
    num_streams: int = 3
    has_retention: bool = True
    update_count: int = 1
    compact_scales_for_tp: tuple = ()


def validate_num_streams(num_streams):
    """Check that the stream count is supported by the fused kernels.

    num_streams [int]: Number of residual streams per token, from one through six.
    """
    if type(num_streams) is not int or not 1 <= num_streams <= 6:
        raise ValueError("num_streams must be an integer from 1 through 6")


def _tensor(tensor, shape, dtype, device, name):
    if (
        not isinstance(tensor, torch.Tensor)
        or tuple(tensor.shape) != tuple(shape)
        or tensor.dtype != dtype
        or tensor.device != device
        or not tensor.is_contiguous()
    ):
        raise ValueError(f"{name} must be contiguous {dtype} {tuple(shape)} on {device}")


def allocate_operand(shape, device, *, rowwise=True, columnwise=False, compact_scales_for_tp=False):
    """Allocate the MXFP8 data and scales consumed by Transformer Engine (TE).

    shape [tuple[int, int]]: Logical activation shape [token rows, hidden features].
    device [torch.device]: Device that will produce and consume the operand.
    rowwise [bool]: Allocate data with a scale for each group of 32 adjacent features.
    columnwise [bool]: Allocate data with a scale for each group of 32 adjacent token rows.
    compact_scales_for_tp [bool]: Use compact scales for a tensor-parallel gather. The
        default uses TE's swizzled scale layout for a local GEMM.

    Returns:
        A TE MXFP8Tensor with its own quantizer so TE can adjust its usage independently.
    """
    from transformer_engine.pytorch.tensor.mxfp8_tensor import MXFP8Quantizer
    from transformer_engine_torch import DType  # constants does not re-export it in every TE

    quantizer = MXFP8Quantizer(DType.kFloat8E4M3, rowwise=rowwise, columnwise=columnwise)
    quantizer.optimize_for_gemm = not compact_scales_for_tp
    if rowwise and not columnwise and shape[0] % 32:
        # The TE allocator enforces its GEMM row alignment. MCore consumes the raw rowwise
        # bytes at their logical shape and requires padding only in the scale storage.
        data = torch.empty(shape, dtype=torch.uint8, device=device)
        scales = data.new_empty(quantizer.get_scale_shape(shape, columnwise=False))
        operand = quantizer.create_tensor_from_data(data, scales, torch.bfloat16)
        operand._with_gemm_swizzled_scales = quantizer.optimize_for_gemm
        return operand
    return quantizer.make_empty(shape, dtype=torch.bfloat16, device=device)


def _descriptor(tensor, tile_shape=(16, 128)):
    """Describe a backward TMA copy, normally one column half of a 16-row tile."""
    if tensor is None:
        return None
    bits = tensor.element_size() * 8
    layout = NVMMASharedLayout(swizzle_byte_width=bits * 4, element_bitwidth=bits, rank=2)
    return TensorDescriptor.from_tensor(tensor, list(tile_shape), layout)


@g.jit
def _volatile_asm(asm: gl.constexpr, constraints: gl.constexpr, args):
    """One volatile PTX invocation per element, including side-effect-only instructions."""
    return gl.inline_asm_elementwise(asm, constraints, args, dtype=gl.int32, is_pure=False, pack=1)


@g.jit
def _coefficient(table, INDEX: gl.constexpr):
    """One coefficient-table entry (registers or shared memory) as a scalar."""
    indices = gl.full(
        (1,), INDEX, gl.int32, gl.constexpr(BlockedLayout([1], [32], [gl.num_warps()], [0]))
    )
    return gl.sum(table.gather(indices, 0), 0)


@g.jit
def _e8m0_scale(amax):
    """TE's E8M0 exponent of each block amax and the FP32 reciprocal scale it encodes.

    Inline PTX: Gluon has no E8M0 conversion. ``cvt.rp.satfinite.ue8m0x2.f32`` produces the
    scale exponent (rounded toward +inf, finite values saturated to 254, NaN kept as 255) in one
    instruction; the scales match TE's MXFP8 quantizer bit for bit (tested against it).
    """
    exponent = (
        gl.inline_asm_elementwise(
            "cvt.rp.satfinite.ue8m0x2.f32 $0, 0.0, $1;",
            "=h,f",
            [amax * (1.0 / 448.0)],
            dtype=gl.uint16,
            is_pure=True,
            pack=1,
        ).to(gl.uint32)
        & 255
    )
    # TE's E8M0 exponent; 254 has a subnormal reciprocal and 255 preserves NaN encoding.
    bits = gl.where(exponent == 254, 0x00400000, (254 - exponent) << 23)
    bits = gl.where(exponent == 255, 0x7FFFFFFF, bits)
    return exponent, bits


@g.jit
def _swizzled_scale_index(outer, inner, width):
    """Offset of the E8M0 scale of 32-value block ``inner`` of row ``outer`` in TE's GEMM-ready
    layout (128 x 4 scale tiles, ``width`` values per row)."""
    # Left-associated, so constant per-thread offsets fold into store immediates.
    index = ((outer // 128) * gl.cdiv(width, 128) + inner // 4) * 512 + (outer % 32) * 16
    return index + (outer % 128 // 32) * 4 + inner % 4


# Blackwell can perform two FP32 operations in one instruction. Explicit PTX keeps the
# operations packed and preserves the separate round-to-nearest step for each product.


@g.jit
def _fma2(a, b, c):
    """Two independent RN FP32 FMAs ``a * b + c`` as one packed f32x2 instruction."""
    return gl.inline_asm_elementwise(
        """
        {
            .reg .b64 a,b,c,r;
            mov.b64 a,{$2,$3};
            mov.b64 b,{$4,$5};
            mov.b64 c,{$6,$7};
            fma.rn.f32x2 r,a,b,c;
            mov.b64 {$0,$1},r;
        }
        """,
        "=f,=f,f,f,f,f,f,f",
        [a, b, c],
        dtype=gl.float32,
        is_pure=True,
        pack=2,
    )


@g.jit
def _mul2(a, b):
    """Two independent RN FP32 products as one packed f32x2 instruction."""
    return gl.inline_asm_elementwise(
        """
        {
            .reg .b64 a,b,r;
            mov.b64 a,{$2,$3};
            mov.b64 b,{$4,$5};
            mul.rn.f32x2 r,a,b;
            mov.b64 {$0,$1},r;
        }
        """,
        "=f,=f,f,f,f,f",
        [a, b],
        dtype=gl.float32,
        is_pure=True,
        pack=2,
    )


@g.jit
def _round_bf16(x):
    """FP32 -> BF16, round to nearest even, two values per ``cvt.rn.bf16x2.f32`` (the scalar
    conversion runs on the quarter-rate conversion pipe)."""
    return gl.inline_asm_elementwise(
        "cvt.rn.bf16x2.f32 $0, $2, $1;", "=r,f,f", [x], dtype=gl.bfloat16, is_pure=True, pack=2
    )


@g.jit
def _store_bf16x4(pointer, x):
    """Store FP32 ``x`` RN-rounded to BF16, four contiguous 8-byte-aligned values per store, and
    return the stored values widened back to FP32 (exact). Inline PTX: packing in the conversion
    and widening from the packed words avoids the compiler's half-word repacking."""
    return gl.inline_asm_elementwise(
        """
        {
            .reg .b32 p, q;
            cvt.rn.bf16x2.f32 p, $5, $4;
            cvt.rn.bf16x2.f32 q, $7, $6;
            st.global.v2.b32 [$8], {p, q};
            shl.b32 $0, p, 16;
            and.b32 $1, p, 0xffff0000;
            shl.b32 $2, q, 16;
            and.b32 $3, q, 0xffff0000;
        }
        """,
        "=f,=f,=f,=f,f,f,f,f,l,l,l,l",
        [x, pointer.to(gl.int64, bitcast=True)],
        dtype=gl.float32,
        is_pure=False,
        pack=4,
    )


@g.jit
def _load_f32x4(pointer):
    """Four FP32 scalars from a 16-byte-aligned address in one vector load (one L1 wavefront
    instead of four uniform scalar loads)."""
    return gl.inline_asm_elementwise(
        "ld.global.nc.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,l",
        [pointer.to(gl.int64, bitcast=True)],
        dtype=(gl.float32, gl.float32, gl.float32, gl.float32),
        is_pure=True,
        pack=1,
    )


@g.jit
def _widen_bf16(x):
    """Exact widening to FP32; BF16 bits become the upper half of the FP32 word. Inline PTX on
    the packed pair: one shift or mask per value, without unpacking the halves first."""
    if x.dtype == gl.bfloat16:
        return gl.inline_asm_elementwise(
            """
            shl.b32 $0, $2, 16;
            and.b32 $1, $2, 0xffff0000;
            """,
            "=f,=f,r",
            [x],
            dtype=gl.float32,
            is_pure=True,
            pack=2,
        )
    return x.to(gl.float32)


# Replay needs the same rounded product as forward, including subnormals. Explicit PTX
# prevents contraction into the following FMA and avoids a flush-to-zero multiply.


@g.jit
def _mul_rn(a, b):
    """``a * b`` rounded to nearest, never fused into an FMA."""
    return gl.inline_asm_elementwise(
        "mul.rn.f32 $0,$1,$2;", "=f,f,f", [a, b], dtype=gl.float32, is_pure=True, pack=1
    )


@g.jit
def _forward_value(wr_input_residual, wr_update, wr_write_coeff, wr_retain_coeff):
    """The forward's residual write: the rounded retain product, then one fused write."""
    return gl.fma(wr_write_coeff, wr_update, _mul_rn(wr_retain_coeff, wr_input_residual))


def named_jit(fn, name):
    """Compile a kernel under the variant name shown by profilers.

    fn [Callable]: Shared Gluon kernel implementation.
    name [str]: Profiler name for this variant, which has its own specializations.

    Returns:
        The Gluon JIT kernel for this variant.
    """
    copy = types.FunctionType(fn.__code__, fn.__globals__, name, fn.__defaults__, fn.__closure__)
    copy.__qualname__, copy.__module__, copy.__doc__ = name, fn.__module__, fn.__doc__
    copy.__annotations__, copy.__kwdefaults__ = dict(fn.__annotations__), fn.__kwdefaults__
    return g.jit(copy)


class _Reduction(NamedTuple):
    width: int
    height: int
    tile: int
    chunk: int
    axis: int
    output_size: int
    begin: int
    end: int
    term_ranks: tuple
    accumulate: int  # 0 store, 1 add, 2 round to BF16 then add


@triton.jit
def _reduce_tile(
    grad_partials,
    grad_output,
    logit_derivative,
    weighted_terms,
    base_weight,
    REDUCTION: tl.constexpr,
):
    if tl.program_id(0) >= REDUCTION.begin and tl.program_id(0) < REDUCTION.end:
        width: tl.constexpr = REDUCTION.width
        height: tl.constexpr = REDUCTION.height
        chunks: tl.constexpr = tl.cdiv(height, REDUCTION.chunk)
        tiles: tl.constexpr = tl.cdiv(width, REDUCTION.tile)
        bid = tl.program_id(0) - REDUCTION.begin
        rows = bid % tiles * REDUCTION.tile + tl.arange(0, REDUCTION.tile)
        cols = bid // tiles * REDUCTION.chunk + tl.arange(0, REDUCTION.chunk)
        i, j = (
            (cols[:, None], rows[None, :])
            if REDUCTION.axis == 0
            else (rows[:, None], cols[None, :])
        )
        h, w = (height, width) if REDUCTION.axis == 0 else (width, height)
        total = tl.sum(tl.load(grad_partials + i * w + j, (i < h) & (j < w), 0), REDUCTION.axis)
        # Some gradient terms have one row per stream. Others are shared across all streams.
        # Reduce each term over its own rows before multiplying by the stream coefficient.
        for k in tl.static_range(len(weighted_terms)):
            partial, weight = weighted_terms[k]
            if REDUCTION.term_ranks[k] == 2:
                part = tl.sum(tl.load(partial + i * w + j, (i < h) & (j < w), 0), REDUCTION.axis)
            else:
                part = tl.sum(tl.load(partial + cols, cols < height, 0), 0)
            w_k = tl.load(weight + rows, rows < width, 0)
            if k == 0 and base_weight is not None:
                total *= tl.load(base_weight + rows, rows < width, 0)
            total += w_k * part
        if logit_derivative is not None:
            total *= tl.load(logit_derivative + rows, rows < width, 0)
        if REDUCTION.accumulate:
            if REDUCTION.accumulate == 2:
                total = total.to(tl.bfloat16).to(tl.float32)
            total += tl.load(grad_output + rows, rows < width, 0).to(tl.float32)
        tl.store(grad_output + rows * chunks + bid // tiles, total, rows < width)
        if REDUCTION.output_size > width and bid == 0 and not REDUCTION.accumulate:
            padding = tl.arange(0, triton.next_power_of_2(REDUCTION.output_size))
            tl.store(
                grad_output + padding, 0, (padding >= width) & (padding < REDUCTION.output_size)
            )


@triton.jit
def bwd_wr_writeread_reduce(
    grad_partials, grad_outputs, logit_derivatives, weighted_terms, base_weights, REDUCTIONS
):
    """Reduce each parameter's partial gradients over its assigned range of CTAs."""
    for job in tl.static_range(len(REDUCTIONS)):
        _reduce_tile(
            grad_partials=grad_partials[job],
            grad_output=grad_outputs[job],
            logit_derivative=logit_derivatives[job],
            weighted_terms=weighted_terms[job],
            base_weight=base_weights[job],
            REDUCTION=REDUCTIONS[job],
        )


def reduce_jobs(jobs):
    """Reduce controller or RMSNorm parameter-gradient partials in one GPU launch.

    jobs [Sequence[tuple]]: Each entry is (source, output, axis, tile, chunk, factor,
        combo, accumulate). Sum the 2D source along axis, processing tile output values
        per CTA and chunk inputs per sum. A zero chunk reduces the whole axis. Optional
        combo supplies (weighted terms, base weight) for controller gradients, and factor
        applies the logit derivative. Mode 0 stores the result. Modes 1 and 2 add a final
        single-chunk result to main_grad, with mode 2 rounding to BF16 before the add.
    """
    packed, grid = [], 0
    for job in jobs:
        source, output, axis, tile, chunk, factor, combo, accumulate = job
        width, height = source.shape[1 - axis], source.shape[axis]
        chunk = chunk or next_power_of_2(height)
        size = output.numel() if output.ndim == 1 else width
        end = grid + cdiv(width, tile) * cdiv(height, chunk)
        terms, base_weight = combo or ((), None)
        ranks = tuple(partial.ndim for partial, _ in terms)
        spec = _Reduction(width, height, tile, chunk, axis, size, grid, end, ranks, accumulate)
        # Triton specializes each job on its own geometry and accumulation mode.
        packed.append((source, output, factor, terms, base_weight, tl.constexpr(spec)))
        grid = end
    if packed:
        grad_partials, grad_outputs, logit_derivatives, weighted_terms, base_weights, reductions = (
            zip(*packed)
        )
        bwd_wr_writeread_reduce[(grid,)](
            grad_partials=grad_partials,
            logit_derivatives=logit_derivatives,
            weighted_terms=weighted_terms,
            base_weights=base_weights,
            grad_outputs=grad_outputs,
            num_warps=4,
            enable_fp_fusion=False,
            REDUCTIONS=reductions,
        )
