# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""FP32 -> BF16 copies with a selectable rounding mode.

Round-to-nearest maps an FP32 value to the closest BF16 value, so any change smaller than
half a BF16 ULP is lost. Stochastic rounding picks one of the two neighbouring BF16 values
with probability proportional to proximity, so the BF16 result equals the FP32 input in
expectation:

    P(round up) = (w - w_lo) / (w_hi - w_lo)

The optimizer uses this when copying FP32 main params back to BF16 model params: with the
small learning rates typical of RL post-training, an Adam update is often much smaller than
half a BF16 ULP, and round-to-nearest would leave the BF16 weights unchanged for many steps
while the FP32 main params keep drifting. See "Closing the BF16-FP16 Convergence Speed Gap
in RL Post-Training with Stochastic Rounding" (arXiv:2611.13545).

The random bits come from a stateless integer hash of (FP32 bit pattern, element index,
seed) rather than from an RNG. Ranks holding replicas of the same tensor therefore round
identically without communication, nothing needs to be checkpointed, and a run is
reproducible. When the input changes (e.g. main params after each step), so do the hash
inputs.
"""

from typing import Literal, TypeVar

import torch

try:
    import triton
    import triton.language as tl

    HAVE_TRITON = True
except ImportError:
    triton = None
    tl = None
    HAVE_TRITON = False

RoundingMode = Literal["nearest", "stochastic"]

# Elements processed per chunk; bounds the temporary workspace on CPU-to-GPU staging or
# eager fallback (<= ~16 MiB FP32 staging with Triton, <= ~128 MiB with the PyTorch fallback).
_CHUNK = 1 << 22
_MASK32 = 0xFFFFFFFF
# 4 elements/thread with 8 warps gives 128-bit FP32 loads and 64-bit BF16 stores without spills.
_BLOCK_SIZE = 1024
_NUM_WARPS = 8


_HashWord = TypeVar("_HashWord", int, torch.Tensor)


def _fmix32_(h: _HashWord) -> _HashWord:
    """Mix unsigned 32-bit words; mutate int64 tensor inputs in place."""
    h ^= h >> 16
    h *= 0x85EBCA6B
    h &= _MASK32
    h ^= h >> 13
    h *= 0xC2B2AE35
    h &= _MASK32
    h ^= h >> 16
    return h


def _to_int32(value: int) -> int:
    """Map low 32 bits to signed int32 so Triton compiles a single kernel specialization."""
    value &= _MASK32
    return value - 0x100000000 if value >= 0x80000000 else value


if HAVE_TRITON:

    # Runtime scalar parameters are excluded from specialization so varying shard sizes,
    # offsets, and seeds reuse one compiled binary.
    @triton.jit(do_not_specialize=["numel", "offset_i32", "seed_mix_i32"])
    def _stochastic_round_to_bf16_kernel(
        src_ptr, dst_ptr, numel, offset_i32, seed_mix_i32, BLOCK_SIZE: tl.constexpr
    ):
        pid = tl.program_id(0).to(tl.int64)
        idx = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = idx < numel
        x = tl.load(src_ptr + idx, mask=mask, other=0.0)
        bits = x.to(tl.uint32, bitcast=True)

        # Bit-exact 32-bit unsigned equivalent of ``_fmix32_`` on masked int64.
        pos = offset_i32.to(tl.uint32) + idx.to(tl.uint32)
        h = (pos * tl.full([], 0x9E3779B1, tl.uint32) + seed_mix_i32.to(tl.uint32)) ^ bits
        h = h ^ (h >> 16)
        h = h * tl.full([], 0x85EBCA6B, tl.uint32)
        h = h ^ (h >> 13)
        h = h * tl.full([], 0xC2B2AE35, tl.uint32)
        h = h ^ (h >> 16)

        rounded_u16 = ((bits + (h >> 16)) >> 16).to(tl.uint16)
        # Match PyTorch's CUDA ``src.masked_fill_(nan, float("nan")); dst.copy_(src)`` encoding.
        rounded_u16 = tl.where(x != x, tl.full([], 0x7FFF, tl.uint16), rounded_u16)
        tl.store(dst_ptr + idx, rounded_u16.to(tl.bfloat16, bitcast=True), mask=mask)


def _can_use_triton(dst: torch.Tensor, src: torch.Tensor) -> bool:
    """Return whether the fused Triton kernel can operate directly on ``dst`` and ``src``."""
    return (
        HAVE_TRITON
        and dst.is_cuda
        and src.is_cuda
        and dst.device == src.device
        and dst.dtype == torch.bfloat16
        and src.dtype == torch.float32
        and dst.is_contiguous()
        and src.is_contiguous()
    )


def _stochastic_round_to_bf16_triton(
    dst: torch.Tensor, src: torch.Tensor, offset: int, seed: int
) -> None:
    """Launch the fused Triton FP32 -> BF16 stochastic rounding kernel without modifying ``src``."""
    numel = dst.numel()
    if numel == 0:
        return
    grid = (triton.cdiv(numel, _BLOCK_SIZE),)
    _stochastic_round_to_bf16_kernel[grid](
        src,
        dst,
        numel,
        _to_int32(offset),
        _to_int32(_fmix32_(seed & _MASK32)),
        BLOCK_SIZE=_BLOCK_SIZE,
        num_warps=_NUM_WARPS,
    )


def _stochastic_round_to_bf16_torch_(
    dst: torch.Tensor, src: torch.Tensor, offset: int, seed: int
) -> None:
    """PyTorch fallback for FP32 -> BF16 stochastic rounding. ``src`` is overwritten."""
    nan = src.isnan()
    bits = src.view(torch.int32)
    h = torch.arange(offset, offset + src.numel(), dtype=torch.int64, device=src.device)
    h.mul_(0x9E3779B1).add_(_fmix32_(seed & _MASK32)).bitwise_xor_(bits.to(torch.int64))
    h.bitwise_and_(_MASK32)
    bits += (_fmix32_(h) >> 16).to(torch.int32)
    # With the low 16 bits cleared, the FP32 -> BF16 cast below is exact.
    bits &= -(1 << 16)
    src.masked_fill_(nan, float("nan"))
    dst.copy_(src)


def stochastic_round_to_bf16_(dst: torch.Tensor, src: torch.Tensor, offset: int, seed: int) -> None:
    """Stochastically round FP32 ``src`` into BF16 ``dst``. ``src`` may be overwritten.

    Args:
        dst: BF16 output, same number of elements as ``src``.
        src: FP32 tensor on the same device as ``dst``; modified in place on the PyTorch fallback.
        offset: index of ``src[0]`` within the full tensor, so that results do not depend on
            how the tensor is chunked.
        seed: user seed mixed into the hash.

    NaN is preserved; +-0, +-inf and values exactly representable in BF16 are unchanged.
    """
    if _can_use_triton(dst, src):
        _stochastic_round_to_bf16_triton(dst, src, offset, seed)
        return
    _stochastic_round_to_bf16_torch_(dst, src, offset, seed)


def round(
    dst: torch.Tensor, src: torch.Tensor, rounding: RoundingMode = "nearest", seed: int = 0
) -> None:
    """Copy ``src`` into ``dst`` with the given rounding mode.

    ``src`` may live on another device (e.g. CPU); rounding is done on ``dst``'s device.
    ``rounding="nearest"`` is a plain non-blocking ``copy_``. With ``"stochastic"``,
    same-dtype copies are exact and only FP32 -> BF16 casts are supported.
    """
    if rounding not in ("nearest", "stochastic"):
        raise ValueError(f"Unknown rounding mode: {rounding}")
    if rounding == "nearest" or src.dtype == dst.dtype:
        dst.copy_(src, non_blocking=True)
        return
    if src.dtype != torch.float32 or dst.dtype != torch.bfloat16:
        raise ValueError(
            f"Stochastic rounding only supports FP32 -> BF16 casts, got {src.dtype} -> {dst.dtype}"
        )
    flat_dst, flat_src = dst.view(-1), src.view(-1)
    if flat_dst.numel() == 0:
        return
    if _can_use_triton(flat_dst, flat_src):
        _stochastic_round_to_bf16_triton(flat_dst, flat_src, 0, seed)
        return
    use_triton_staged = HAVE_TRITON and flat_dst.is_cuda and flat_dst.is_contiguous()
    for start in range(0, flat_dst.numel(), _CHUNK):
        chunk = slice(start, start + _CHUNK)
        if use_triton_staged:
            staged = flat_src[chunk].to(dst.device, non_blocking=True).contiguous()
            _stochastic_round_to_bf16_triton(flat_dst[chunk], staged, start, seed)
        else:
            scratch = flat_src[chunk].to(dst.device, non_blocking=True, copy=True)
            _stochastic_round_to_bf16_torch_(flat_dst[chunk], scratch, start, seed)
