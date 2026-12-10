# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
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

"""NVLS ``multimem.ld_reduce`` reduce-scatter kernels for symmetric-memory DBuffers.

Triton is optional: without it, ``supports`` is False and callers keep their PyTorch path.
"""

import torch

from .symm_mem_utils import view_offset

try:
    import triton
    import triton.language as tl

    HAVE_TRITON = True
except ImportError:
    HAVE_TRITON = False

# Each ld_reduce reads one 16-byte vector at the same multicast address on every peer.
_VECTOR_BYTES = 16
_BLOCK = 1024

if HAVE_TRITON:

    @triton.jit
    def _ld_reduce_bf16x8(addr):
        """Sum 8 bf16 at ``addr`` over every peer.

        NVSwitch accumulates above bf16 precision, but its result is not the exact sum
        rounded once: it can be one bf16 ulp off (measured on 4 and 8 GB300s).
        """
        return tl.inline_asm_elementwise(
            asm="multimem.ld_reduce.relaxed.sys.global.add.acc::f32.v4.bf16x2 "
            "{$0, $1, $2, $3}, [$4];",
            constraints="=r,=r,=r,=r,l",
            args=[addr],
            dtype=(tl.uint32, tl.uint32, tl.uint32, tl.uint32),
            is_pure=False,
            pack=1,
        )

    @triton.jit
    def _ld_reduce_f32x4(addr):
        """Sum 4 fp32 at ``addr`` over every peer."""
        return tl.inline_asm_elementwise(
            asm="multimem.ld_reduce.relaxed.sys.global.add.v4.f32 {$0, $1, $2, $3}, [$4];",
            constraints="=r,=r,=r,=r,l",
            args=[addr],
            dtype=(tl.uint32, tl.uint32, tl.uint32, tl.uint32),
            is_pure=False,
            pack=1,
        )

    @triton.jit
    def _store_bf16_pair(ptr, word, mask):
        """Store the two bf16 packed in a 32-bit ``word`` (low half first) at ``ptr``."""
        low = (word & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True)
        high = (word >> 16).to(tl.uint16).to(tl.bfloat16, bitcast=True)
        tl.store(ptr, low, mask=mask)
        tl.store(ptr + 1, high, mask=mask)

    @triton.jit
    def _store_vector(out_ptr, vec, a, b, c, d, mask, WORD_STORES: tl.constexpr):
        """Store one 16-byte vector, given as four 32-bit words, to vector ``vec`` of ``out``.

        With ``WORD_STORES``, ``out_ptr`` is the output viewed as int32 and the vector is
        stored as four 32-bit words; otherwise ``out_ptr`` is the bf16 output, only 2-byte
        aligned, and the vector is stored as eight bf16.
        """
        if WORD_STORES:
            out = out_ptr + vec * 4
            tl.store(out + 0, a.to(tl.int32, bitcast=True), mask=mask)
            tl.store(out + 1, b.to(tl.int32, bitcast=True), mask=mask)
            tl.store(out + 2, c.to(tl.int32, bitcast=True), mask=mask)
            tl.store(out + 3, d.to(tl.int32, bitcast=True), mask=mask)
        else:
            out = out_ptr + vec * 8
            _store_bf16_pair(out + 0, a, mask)
            _store_bf16_pair(out + 2, b, mask)
            _store_bf16_pair(out + 4, c, mask)
            _store_bf16_pair(out + 6, d, mask)

    @triton.jit
    def _multimem_reduce_kernel(
        mc_base,
        out_ptr,
        nvec,
        BLOCK: tl.constexpr,
        IS_BF16: tl.constexpr,
        WORD_STORES: tl.constexpr,
    ):
        """Write the peer sum of 16-byte vector ``v`` at ``mc_base`` to vector ``v`` of ``out``.

        ``WORD_STORES`` selects how ``_store_vector`` writes ``out``.
        """
        vec = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mask = vec < nvec
        # The asm cannot be masked, so tail lanes reload the last valid vector.
        safe = tl.where(mask, vec, nvec - 1)
        addr = mc_base.to(tl.uint64) + safe.to(tl.uint64) * 16
        if IS_BF16:
            a, b, c, d = _ld_reduce_bf16x8(addr)
        else:
            a, b, c, d = _ld_reduce_f32x4(addr)
        _store_vector(out_ptr, vec, a, b, c, d, mask, WORD_STORES)

else:
    _multimem_reduce_kernel = None


def supports(handle, dtype: torch.dtype) -> bool:
    """Whether ``reduce_aligned`` can sum ``dtype`` over ``handle``'s group."""
    return (
        HAVE_TRITON
        and dtype in (torch.bfloat16, torch.float32)
        and handle.world_size > 1
        and bool(getattr(handle, "multicast_ptr", 0))
    )


def reduce_aligned(handle, src: torch.Tensor, out: torch.Tensor, start: int) -> tuple[int, int]:
    """Sum ``src[start:start + out.numel()]`` over every peer into ``out``, 16 bytes at a time.

    Covers the 16-byte-aligned middle of the range and returns it as ``(lo, hi)``, element
    indices into ``out``; the caller sums the unaligned head ``[0, lo)`` and tail ``[hi, n)``.
    NVSwitch picks the summation order, so results repeat bit for bit but may differ from a
    rank-order sum by rounding. Callers barrier before (partials written) and after.
    """
    elem = src.element_size()
    per_vec = _VECTOR_BYTES // elem
    # multicast_ptr points at src's storage; add src's view offset and start, as in
    # uneven_all_gather._multicast_to_peers.
    address = handle.multicast_ptr + (view_offset(src) + start) * elem
    n = out.numel()
    lo = min(n, (-address % _VECTOR_BYTES) // elem)
    nvec = (n - lo) // per_vec
    hi = lo + nvec * per_vec
    if not nvec:
        return 0, 0
    middle = out.narrow(0, lo, hi - lo)
    # Store 32-bit words when out[lo] allows it; a bf16 out offset by an odd number of
    # elements from src's alignment stores element by element instead.
    word_stores = middle.data_ptr() % 4 == 0
    _multimem_reduce_kernel[(triton.cdiv(nvec, _BLOCK),)](
        address + lo * elem,
        middle.view(torch.int32) if word_stores else middle,
        nvec,
        BLOCK=_BLOCK,
        IS_BF16=src.dtype == torch.bfloat16,
        WORD_STORES=word_stores,
        num_warps=8,
    )
    return lo, hi
