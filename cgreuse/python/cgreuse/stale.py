# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Argument bytes of kernels that are never read (stale words).

PyTorch's legacy elementwise and reduction kernels take OffsetCalculator structs by value; the
slots beyond the tensor's dims are not written on the host, so they hold old stack bytes, among
them old device addresses. The multi-tensor kernels (PyTorch's, Transformer Engine's, Apex's) take
a TensorListMetadata whose slots beyond the launch's tensors are the same. A scan of kernel
arguments would take those for pointers. These checks recognize the layouts and return the byte
ranges that hold no address the kernel reads.

The audit applies these rules in the hook (hook.cpp, namespace stale), launch by launch, before
it counts a hit: which slots are used depends on the launch, so a slot one launch of a kernel
leaves unused can be read by the next. This module is the reference; tests/stale_test.py checks
that the hook agrees with it.
"""

import re
import struct

# PyTorch's legacy elementwise kernels (at::native::elementwise_kernel<nt, vt, func>: TensorIterator
# operands that are not contiguous) take their closure as argument 1. It starts with an
# OffsetCalculator<NARGS>: int dims, IntDivider<uint32_t> sizes_[25] (divisor, m1, shift), uint32
# strides_[25][NARGS], then the NARGS operand pointers (8-byte aligned), then the functor. The host
# fills the first `dims` dividers and strides only; the other slots hold whatever its stack held,
# old device addresses among them, and the kernel never reads them.
_LEGACY_ELEMENTWISE = "_ZN2at6native18elementwise_kernel"
_OC_MAX_DIMS = 25
_OC_STRIDES = 4 + 12 * _OC_MAX_DIMS  # byte offset of strides_
_OC_MAX_FUNCTOR = 64  # bytes after the operand pointers; one more operand would need 108


def _int_divider_ok(divisor: int, m1: int, shift: int) -> bool:
    """Whether (divisor, m1, shift) is what at::cuda::detail::IntDivider<uint32_t> holds."""
    if not 1 <= divisor <= 0x7FFFFFFF:
        return False
    want = next(k for k in range(32) if (1 << k) >= divisor)
    return shift == want and m1 == ((1 << 32) * ((1 << want) - divisor)) // divisor + 1


def unused_argument_ranges(
    function_name: str, index: int, raw: bytes, lo: int, hi: int
) -> list[tuple[int, int]]:
    """``[(start, end)]`` byte ranges of kernel argument ``index`` (bytes ``raw``) that the kernel
    never reads: the OffsetCalculator slots beyond ``dims`` of PyTorch's legacy elementwise
    kernels (see above). Only when the layout checks out: ``dims`` 1..25, every used size divider
    exactly as IntDivider computes it, and exactly one operand count NARGS for which the words
    after the strides are NARGS pointers into ``[lo, hi)`` followed by at most 64 bytes. Anything
    else: no range (every word stays a candidate)."""
    if index != 1 or not function_name.startswith(_LEGACY_ELEMENTWISE):
        return []
    if len(raw) < _OC_STRIDES + 4:
        return []
    dims = int.from_bytes(raw[:4], "little", signed=True)
    if not 1 <= dims <= _OC_MAX_DIMS:
        return []
    for i in range(dims):
        if not _int_divider_ok(*struct.unpack_from("<III", raw, 4 + 12 * i)):
            return []
    fits = []
    for nargs in range(1, 9):
        strides_end = _OC_STRIDES + 4 * nargs * _OC_MAX_DIMS
        data = -(-strides_end // 8) * 8
        tail = len(raw) - (data + 8 * nargs)
        if tail < 0:
            break
        if tail <= _OC_MAX_FUNCTOR and all(
            lo <= v < hi for v in struct.unpack_from(f"<{nargs}Q", raw, data)
        ):
            fits.append((nargs, strides_end))
    if len(fits) != 1:
        return []
    nargs, strides_end = fits[0]
    return [(4 + 12 * dims, _OC_STRIDES), (_OC_STRIDES + 4 * nargs * dims, strides_end)]


# PyTorch's reduction kernels (at::native::reduce_kernel<nt, vt, ReduceOp>) take the ReduceOp as
# argument 0: ops and identity, a ReduceConfig of 16 4-byte fields, OffsetCalculator<1>
# input_calc and OffsetCalculator<2> output_calc (int dims, IntDivider<uint32_t> sizes_[25],
# uint32 strides_[25][NARGS]), then the pointers src, dst[2], acc_buf, cta_buf and semaphores
# (8-byte aligned). Config and calculators are 4-byte integers: an 8-byte word there is no
# address, whether it lies in a used slot, beyond `dims`, or across both (a used stride of 8 next
# to an old address's high half reads as an address).
_REDUCE_KERNEL = "_ZN2at6native13reduce_kernel"
_STALE_WORD_KERNELS = (_LEGACY_ELEMENTWISE, _REDUCE_KERNEL)


def _reduce_op_integer_range(raw: bytes) -> list[tuple[int, int]]:
    """``[(config start, pointers start)]`` of a ReduceOp argument (see above), or ``[]`` unless
    the layout checks out: a plausible ReduceConfig (element size, input and output counts, block
    shape, output vector size), both calculators' ``dims`` 0..25 with every used size divider
    exactly as IntDivider computes it, and room for the six pointers after them."""
    calc_bytes = {1: 4 + 16 * _OC_MAX_DIMS, 2: 4 + 20 * _OC_MAX_DIMS}  # by NARGS

    def calculator_ok(off: int) -> bool:
        dims = int.from_bytes(raw[off : off + 4], "little", signed=True)
        return 0 <= dims <= _OC_MAX_DIMS and all(
            _int_divider_ok(*struct.unpack_from("<III", raw, off + 4 + 12 * i)) for i in range(dims)
        )

    for config in (8, 16, 24, 32, 40):  # after ops and the identity, whose sizes vary
        out_calc = config + 64 + calc_bytes[1]
        pointers = -(-(out_calc + calc_bytes[2]) // 8) * 8
        if len(raw) < pointers + 48:
            break
        c = struct.unpack_from("<16i", raw, config)
        esize, n_in, n_out, ctas = c[0], c[1], c[2], c[5]
        width, height, threads, out_vec = c[11], c[12], c[13], c[15]
        if (
            esize in (1, 2, 4, 8, 16)
            and n_in >= 1
            and n_out >= 1
            and ctas >= 1
            and 1 <= threads <= 1024
            and threads == width * height
            and out_vec in (1, 2, 4, 8)
            and calculator_ok(config + 64)
            and calculator_ok(out_calc)
        ):
            return [(config, pointers)]
    return []


# Multi-tensor kernels (PyTorch's _foreach and fused optimizers, Transformer Engine's and Apex's
# multi_tensor_apply_kernel) take a TensorListMetadata<n> by value: void* addresses[n][M],
# int64 sizes[M], uint8 block_to_tensor[320], int block_to_chunk[320], int
# start_tensor_this_launch (M = 110, 64, 48, 36, 30, 24 for n = 1..6; TE 2.16, Apex and PyTorch
# alike), and in TE's FP8 variant then void* fp8_meta_addresses[3][M]. Block b of the launch reads
# tensor slot block_to_tensor[b] only, so with gridDim.x blocks the slots from
# block_to_tensor[grid - 1] + 1 on, and the block entries from grid on, are never read. The host
# fills a launch's slots from 0 and leaves the others as they were: an earlier launch's tensors,
# or old stack bytes (on the DeepSeek-V4 proxy, a window address in TE Adam's sizes[29]).
_TENSOR_LIST = re.compile(r"18TensorListMetadataILi(\d)E(?:Lb([01])E)?E")
_TL_MAX_TENSORS = (110, 64, 48, 36, 30, 24)
_TL_MAX_BLOCKS = 320


def _tensor_list_unused_ranges(function_name: str, raw: bytes, grid: int):
    """``[(start, end)]`` of a TensorListMetadata argument (see above) that the launch never
    reads, or ``[]`` unless the layout checks out: the argument's size, a grid of 1..320 blocks
    whose tensor slots rise and stay below M, and a positive size for every slot they read."""
    m = _TENSOR_LIST.search(function_name)
    if "multi_tensor_apply_kernel" not in function_name or not m or not 1 <= grid <= _TL_MAX_BLOCKS:
        return []
    n, fp8 = int(m.group(1)), m.group(2) == "1"
    if not 1 <= n <= len(_TL_MAX_TENSORS):
        return []
    tensors = _TL_MAX_TENSORS[n - 1]
    sizes = 8 * n * tensors
    to_tensor = sizes + 8 * tensors
    to_chunk = -(-(to_tensor + _TL_MAX_BLOCKS) // 4) * 4
    base = -(-(to_chunk + 4 * _TL_MAX_BLOCKS + 4) // 8) * 8
    if len(raw) != base + (24 * tensors if fp8 else 0):
        return []
    slots = raw[to_tensor : to_tensor + grid]
    chunks = struct.unpack_from(f"<{grid}i", raw, to_chunk)
    if (
        any(t >= tensors for t in slots)
        or any(b < a for a, b in zip(slots, slots[1:]))
        or any(c < 0 for c in chunks)
    ):
        return []
    used = slots[-1] + 1
    if any(not 0 < s < 1 << 40 for s in struct.unpack_from(f"<{used}q", raw, sizes)):
        return []
    out = [(8 * (r * tensors + used), 8 * (r + 1) * tensors) for r in range(n)]
    out += [
        (sizes + 8 * used, to_tensor),
        (to_tensor + grid, to_chunk),
        (to_chunk + 4 * grid, to_chunk + 4 * _TL_MAX_BLOCKS),
    ]
    if fp8:
        out += [(base + 8 * (i * tensors + used), base + 8 * (i + 1) * tensors) for i in range(3)]
    return [(a, b) for a, b in out if a < b]


def stale_ranges(function_name: str, index: int, raw: bytes, lo: int, hi: int, grid: int = 0):
    """Byte ranges of argument ``index`` of kernel ``function_name`` (launched with ``grid``
    blocks in x) that hold no address the kernel reads."""
    if function_name.startswith(_REDUCE_KERNEL) and index == 0:
        return _reduce_op_integer_range(raw)
    tensor_list = _tensor_list_unused_ranges(function_name, raw, grid)
    if tensor_list:
        return tensor_list
    return unused_argument_ranges(function_name, index, raw, lo, hi)
