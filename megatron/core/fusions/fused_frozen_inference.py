# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Single-pass elementwise kernels for a frozen encoder running under no_grad.

The unfused interleaved RoPE and gated-linear-unit activation each make several
full passes over strided tensors. A frozen encoder keeps no autograd state, so
each can be one read and one write. In BF16 every intermediate is rounded
exactly where the unfused reference rounds, so results match the reference bit
for bit; FP32 results agree to rounding error. The GPU unit tests check both.

Both entry points return ``None`` when the fused path does not apply, and the
caller then runs its unfused reference.
"""

import threading
import weakref
from typing import Callable, Optional, Tuple

import torch

try:
    import triton
    import triton.language as tl

    HAVE_TRITON = True
except ImportError:  # pragma: no cover - exercised only without Triton
    HAVE_TRITON = False

_BLOCK = 1024

_calls = {'rope': 0, 'swiglu': 0, 'rope_fallback': 0, 'swiglu_fallback': 0, 'rope_table_reuse': 0}

# Per thread, the most recent packed RoPE tables: (source tensor references, key, (cos, sin)).
# A prefetch thread and the training thread may each run an encoder forward.
_rope_tables = threading.local()


def fused_frozen_inference_statistics() -> dict:
    """Return per-process fused and fallback call counts."""
    return dict(_calls)


def fused_frozen_inference_applies(x: torch.Tensor) -> bool:
    """Whether the fused kernels can run on x in the current grad mode."""
    return (
        HAVE_TRITON
        and x.is_cuda
        and x.dtype in (torch.bfloat16, torch.float32)
        and not torch.is_grad_enabled()
    )


if HAVE_TRITON:

    @triton.jit
    def _round_to_bf16(x):
        """Round FP32 to the nearest-even BF16 value, kept in FP32.

        A cast to BF16 and back can be elided by the compiler, which keeps the
        excess precision; the integer form cannot.
        """
        bits = x.to(tl.uint32, bitcast=True)
        bits = ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16) << 16
        return bits.to(tl.float32, bitcast=True)

    @triton.jit
    def _rope_interleaved_kernel(
        T,
        COS,
        SIN,
        OUT,
        token_stride,
        head_stride,
        row_width,
        DIM: tl.constexpr,
        BF16: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        # One program covers BLOCK output channels of one token. DIM is a
        # compile-time constant, so the head and channel indices are cheap.
        row = tl.program_id(0).to(tl.int64)
        inner = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        mask = inner < row_width
        column = inner % DIM
        even = (inner % 2) == 0
        # Interleaved rotation pairs adjacent channels: (-x[2i + 1], x[2i]).
        partner = tl.where(even, column + 1, column - 1)
        # Heads of one token may be strided, as in a slice of the QKV projection.
        base = row * token_stride + (inner // DIM).to(tl.int64) * head_stride
        value = tl.load(T + base + column, mask, other=0.0)
        paired = tl.load(T + base + partner, mask, other=0.0)
        cos = tl.load(COS + row * DIM + column, mask, other=0.0).to(tl.float32)
        sin = tl.load(SIN + row * DIM + column, mask, other=0.0).to(tl.float32)
        rotated = paired.to(tl.float32)
        rotated = tl.where(even, -rotated, rotated)
        first = value.to(tl.float32) * cos
        second = rotated * sin
        if BF16:
            # Round each product, then the sum, as the unfused reference does.
            first = _round_to_bf16(first)
            second = _round_to_bf16(second)
        tl.store(OUT + row * row_width + inner, (first + second).to(T.dtype.element_ty), mask)

    @triton.jit
    def _swiglu_kernel(X, OUT, row_stride, width, BF16: tl.constexpr, BLOCK: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)
        column = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        mask = column < width
        base = row * row_stride + column
        gate = tl.load(X + base, mask, other=0.0).to(tl.float32)
        linear = tl.load(X + base + width, mask, other=0.0).to(tl.float32)
        activated = gate / (1.0 + tl.exp(-gate))
        if BF16:
            # SiLU is rounded before the product, as in the reference.
            activated = _round_to_bf16(activated)
        tl.store(OUT + row * width + column, (activated * linear).to(X.dtype.element_ty), mask)


def frozen_rope_tables(
    sources: Tuple[torch.Tensor, ...],
    key: tuple,
    build: Callable[[], Tuple[torch.Tensor, torch.Tensor]],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return ``build()``'s cosine and sine tables, reusing a recent call's result.

    Every layer of a frozen encoder rotates queries and keys by the same angles, so
    one forward needs the tables once for each. The two most recent results are
    kept, and reused only while ``sources`` are the same unmodified tensor objects
    and ``key`` is equal.

    Args:
        sources: Tensors the tables are computed from.
        key: Every other value the tables depend on.
        build: Computes ``(cos, sin)``.
    """
    versions = tuple(source._version for source in sources)
    entries = _rope_tables.__dict__.setdefault('entries', [])
    for entry in entries:
        if (
            entry[1] == (key, versions)
            and len(entry[0]) == len(sources)
            and all(reference() is source for reference, source in zip(entry[0], sources))
        ):
            _calls['rope_table_reuse'] += 1
            return entry[2]
    tables = build()
    # Queries and keys carry separate sequence-length tensors: keep one entry for each.
    entries.insert(0, (tuple(weakref.ref(source) for source in sources), (key, versions), tables))
    del entries[2:]
    return tables


def _rows(x: torch.Tensor, rows: int) -> torch.Tensor:
    """View ``x`` as rows whose elements are contiguous; copy only if required."""
    x = x.reshape(rows, -1)
    if x.shape[1] > 1 and x.stride(1) != 1:
        x = x.contiguous()
    return x


def fused_rope_interleaved(
    t: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> Optional[torch.Tensor]:
    """Apply interleaved RoPE: ``t * cos + rotate_half(t) * sin``.

    Args:
        t: ``[tokens, ..., dim]`` with an even ``dim``.
        cos: Cosines in ``t``'s dtype, one ``dim``-vector per token.
        sin: Sines with the same layout as ``cos``.

    Returns:
        The rotated tensor with ``t``'s shape, or ``None`` if the fused path does not apply.
    """
    tokens, dim = t.shape[0], t.shape[-1]
    if (
        not fused_frozen_inference_applies(t)
        or t.numel() == 0
        or dim % 2
        or cos.dtype != t.dtype
        or sin.dtype != t.dtype
        or cos.numel() != tokens * dim
        or sin.numel() != tokens * dim
    ):
        _calls['rope_fallback'] += 1
        return None
    # [tokens, heads, dim]; a view when each head's channels are contiguous.
    heads = t.reshape(tokens, -1, dim)
    if dim > 1 and heads.stride(2) != 1:
        heads = heads.contiguous()
    out = torch.empty(t.shape, dtype=t.dtype, device=t.device)
    width = heads.shape[1] * dim
    _rope_interleaved_kernel[(tokens, triton.cdiv(width, _BLOCK))](
        heads,
        cos.reshape(tokens, dim).contiguous(),
        sin.reshape(tokens, dim).contiguous(),
        out,
        heads.stride(0),
        heads.stride(1),
        width,
        DIM=dim,
        BF16=t.dtype == torch.bfloat16,
        BLOCK=_BLOCK,
    )
    _calls['rope'] += 1
    return out


def fused_swiglu(x: torch.Tensor) -> Optional[torch.Tensor]:
    """Return ``silu(x[..., :half]) * x[..., half:]`` in one pass.

    Returns ``None`` if the fused path does not apply.
    """
    if not fused_frozen_inference_applies(x) or x.numel() == 0 or x.shape[-1] % 2:
        _calls['swiglu_fallback'] += 1
        return None
    width = x.shape[-1] // 2
    rows = _rows(x, x.numel() // x.shape[-1])
    out = torch.empty((*x.shape[:-1], width), dtype=x.dtype, device=x.device)
    _swiglu_kernel[(rows.shape[0], triton.cdiv(width, _BLOCK))](
        rows, out, rows.stride(0), width, BF16=x.dtype == torch.bfloat16, BLOCK=_BLOCK
    )
    _calls['swiglu'] += 1
    return out
