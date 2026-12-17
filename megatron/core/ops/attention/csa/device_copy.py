# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Device copies of contiguous CUDA tensors as one Triton launch (MCORE_CSA2_COPY_KERNELS).

``Tensor.copy_`` between two contiguous CUDA tensors of one dtype, and ``Tensor.clone``, issue a
``cudaMemcpyAsync``, which a captured CUDA graph keeps as a memcpy node. In CSA2's
full-iteration graph the device idles about 1.3 us after a memcpy node against about 0.55 us
between two kernels, and a copy kernel that follows a kernel ends sooner than the node does.
:func:`copy_` and :func:`clone` make the same copy with one kernel: the bytes move as integer
words (8, 4, 2 or 1 bytes, the widest dividing the size and both addresses), so every value,
NaN payloads and signed zeros included, is reproduced bit for bit. Launch shapes come from host
sizes only and nothing synchronizes with the host, so the copies can be captured in CUDA graphs.
Each output word is written by exactly one program. Writes go to the destination's storage
directly (no autograd, no version-counter bump), as ``Tensor.data.copy_`` would.
"""

import torch
import triton
import triton.language as tl
from torch import Tensor

# Words per program and warps: 8 KiB of 8-byte words per program, the fastest of the variants
# measured on GB300 as CUDA-graph replays at 2 KiB, 4.3 MB, 32 MB and 64 MB (all as fast as or
# faster than the memcpy node). ``n`` is specialized (Triton's divisibility by 16), which the
# vectorized loads and stores need: without it the 32 MB copy took 60% longer.
_BLOCK = 1024
_WARPS = 4


@triton.jit
def _copy_words_kernel(src, dst, n, BLOCK: tl.constexpr):
    """dst[i] = src[i] for i < n (integer words)."""
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    inside = offsets < n
    tl.store(dst + offsets, tl.load(src + offsets, mask=inside), mask=inside)


def supported(dst: Tensor, src: Tensor) -> bool:
    """Whether :func:`copy_` copies ``src`` into ``dst`` with the kernel: contiguous CUDA tensors
    of one device, dtype and shape."""
    return (
        dst.is_cuda
        and src.is_cuda
        and dst.device == src.device
        and dst.dtype == src.dtype
        and dst.shape == src.shape
        and dst.is_contiguous()
        and src.is_contiguous()
    )


def _word_dtype(nbytes: int, *tensors: Tensor) -> tuple[torch.dtype, int]:
    """Widest integer word (8, 4, 2 or 1 bytes) dividing ``nbytes`` and every tensor's start,
    and its size."""
    for dtype, size in ((torch.int64, 8), (torch.int32, 4), (torch.int16, 2)):
        if nbytes % size == 0 and all(
            t.data_ptr() % size == 0 and (t.storage_offset() * t.element_size()) % size == 0
            for t in tensors
        ):
            return dtype, size
    return torch.uint8, 1


def _words(tensor: Tensor, dtype: torch.dtype) -> Tensor:
    """A contiguous tensor's bytes as a flat ``dtype`` view (no copy)."""
    return tensor.reshape(-1).view(torch.uint8).view(dtype)


def copy_(dst: Tensor, src: Tensor) -> Tensor:
    """``dst.copy_(src)`` with one kernel launch instead of a memcpy (bit for bit) when
    :func:`supported`, else ``dst.copy_(src)``. Returns ``dst``. ``src`` and ``dst`` must not
    overlap."""
    if not supported(dst, src):
        return dst.copy_(src)
    nbytes = src.numel() * src.element_size()
    if nbytes == 0:
        return dst
    dtype, size = _word_dtype(nbytes, src, dst)
    words = nbytes // size
    _copy_words_kernel[(triton.cdiv(words, _BLOCK),)](
        _words(src, dtype), _words(dst, dtype), words, BLOCK=_BLOCK, num_warps=_WARPS
    )
    return dst


def clone(src: Tensor) -> Tensor:
    """``src.clone()`` of a contiguous CUDA tensor with one kernel launch (else ``clone``),
    without autograd history: for non-differentiable tensors."""
    if not (src.is_cuda and src.is_contiguous()):
        return src.clone()
    return copy_(torch.empty_like(src, memory_format=torch.contiguous_format), src)
