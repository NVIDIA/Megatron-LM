# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

from typing import Optional
from unittest.mock import MagicMock

import torch
from packaging import version

from megatron.core.utils import null_decorator

try:
    import triton
    import triton.language as tl

    if version.parse(triton.__version__) < version.parse("3.4.0") and not torch.cuda.is_available():
        HAVE_TRITON = False
    else:
        HAVE_TRITON = tl.constexpr(version.parse(triton.__version__) >= version.parse("2.0.0"))
except ImportError:
    HAVE_TRITON = False

if not HAVE_TRITON:
    triton = MagicMock()
    triton.jit = null_decorator
    triton.autotune = null_decorator
    triton.heuristics = null_decorator
    tl = MagicMock()


@triton.jit
def _get_thd_token_idx(cu_seqlens, pid_m, seq_num, cp_rank, cp_size):
    # Cast ``pid_m`` and ``cu_seqlens`` loads to a single shared dtype so
    # the reassignments below don't surface as
    # "initial value is int32 but redefined as int64" in newer Triton
    # versions (which promote ``// Python_int`` to int64).
    pid_m = pid_m.to(tl.int64)
    seq_count = tl.full((), seq_num, dtype=tl.int32)

    # Binary search for the first sequence whose CP-local end offset
    # cu_seqlens[i + 1] // cp_size is greater than pid_m, as in
    # _get_contiguous_thd_token_idx: log2(seq_num) steps per row instead of a walk
    # over every packed sequence, and zero-length sequences (duplicate offsets) are
    # skipped. The test is written as cu_seqlens[i + 1] >= (pid_m + 1) * cp_size to
    # keep the division out of the loop, and start_offset / end_offset carry
    # cu_seqlens[low] / cu_seqlens[high + 1], so the sequence found needs no reload.
    row_end = (pid_m + 1) * cp_size
    start_offset = tl.load(cu_seqlens)
    end_offset = start_offset
    low = tl.full((), 0, dtype=tl.int32)
    high = seq_count
    while low < high:
        mid = (low + high) >> 1
        offset = tl.load(cu_seqlens + mid + 1)
        go_left = row_end <= offset
        low = tl.where(go_left, low, mid + 1)
        high = tl.where(go_left, mid, high)
        start_offset = tl.where(go_left, start_offset, offset)
        end_offset = tl.where(go_left, offset, end_offset)

    # Padding tokens beyond cu_seqlens[-1] (from THD CUDA-graph padding)
    # never match any sequence.  Give them position 0 and length 0 so the
    # cos/sin table loads stay in-bounds; the wrong RoPE result is harmless
    # because padding positions are excluded by loss_mask.
    in_sequence = low < seq_count
    seq_start = start_offset.to(tl.int64) // cp_size
    seq_end = end_offset.to(tl.int64) // cp_size
    token_idx = tl.where(in_sequence, pid_m - seq_start, 0)
    this_seq_len = tl.where(in_sequence, seq_end - seq_start, 0)
    if cp_size > 1:
        first_cp_seg = (this_seq_len + 1) // 2
        second_cp_seg = this_seq_len // 2
        if token_idx < first_cp_seg:
            token_idx = token_idx + cp_rank * first_cp_seg
        else:
            token_idx = (
                token_idx
                - first_cp_seg
                + cp_size * first_cp_seg
                + (cp_size - cp_rank - 1) * second_cp_seg
            )
    return token_idx


@triton.jit
def _get_contiguous_thd_token_idx(cu_seqlens, pid_m, seq_num, global_start):
    """Map a row in a contiguous THD slice to its position within the packed sequence."""
    global_row = pid_m.to(tl.int64) + global_start
    seq_count = tl.full((), seq_num, dtype=tl.int32)

    # Find the first sequence whose end offset is greater than global_row,
    # equivalent to torch.bucketize(global_row, cu_seqlens[1:], right=True).
    # This keeps the per-row lookup logarithmic for batches with many short
    # packed sequences. Using an upper bound also skips zero-length sequences
    # represented by duplicate prefix offsets.
    low = tl.full((), 0, dtype=tl.int32)
    high = seq_count
    while low < high:
        mid = (low + high) >> 1
        go_left = global_row < tl.load(cu_seqlens + mid + 1).to(tl.int64)
        low = tl.where(go_left, low, mid + 1)
        high = tl.where(go_left, mid, high)

    in_sequence = low < seq_count
    seq_start = tl.load(cu_seqlens + low, mask=in_sequence, other=0).to(tl.int64)
    in_sequence = in_sequence & (global_row >= seq_start)
    # Boundary and CUDA-graph padding rows outside every packed sequence use
    # position zero so COS/SIN loads remain in bounds. Those rows are masked by
    # their downstream consumers.
    return tl.where(in_sequence, global_row - seq_start, 0)


@triton.jit
def _mla_rope_fwd_inplace_kernel(
    Q,
    COS,
    SIN,
    nope_dim,
    emb_dim: tl.constexpr,
    head_num: tl.constexpr,
    batch_size,
    seq_num,
    cu_seqlens_q,
    position_ids,
    thd_global_start,
    stride_x_seq,
    stride_x_nheads,
    stride_cos_seq,
    stride_sin_seq,
    cp_rank,
    cp_size,
    INVERSE: tl.constexpr,
    REMOVE_INTERLEAVING: tl.constexpr,
    ROPE_FIRST: tl.constexpr,
    HAS_THD_GLOBAL_START: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """
    Forward pass: apply RoPE inplace to the leading emb_dim elements when ROPE_FIRST is true,
    otherwise to the trailing emb_dim elements.
    Reads from interleaved layout, writes back to interleaved layout.

    Input:
        Q: [seq_len, batch_size, head_num, nope_dim + emb_dim]
            or [total_seq_len, head_num, nope_dim + emb_dim]
        COS/SIN: [max_seq_len, emb_dim]

        batch_size: batch size for sbhd format, not used for thd format
        seq_num: number of sequences for thd format, not used for sbhd format
        cu_seqlens_q: [seq_num + 1] accumulated sequence lengths for thd format
    """
    # Row offsets are pid_m * row stride; keep them 64-bit for inputs of 2**31+ elements.
    pid_m = tl.program_id(axis=0).to(tl.int64)
    pid_head = tl.program_id(axis=1)

    if position_ids is not None:
        token_idx = tl.load(position_ids + pid_m)
    elif cu_seqlens_q is None:
        token_idx = pid_m // batch_size
    elif HAS_THD_GLOBAL_START:
        token_idx = _get_contiguous_thd_token_idx(cu_seqlens_q, pid_m, seq_num, thd_global_start)
    else:
        token_idx = _get_thd_token_idx(cu_seqlens_q, pid_m, seq_num, cp_rank, cp_size)

    cos_left = tl.load(COS + token_idx * stride_cos_seq + tl.arange(0, emb_dim // 2))
    sin_left = tl.load(SIN + token_idx * stride_sin_seq + tl.arange(0, emb_dim // 2))
    cos_right = tl.load(
        COS + token_idx * stride_cos_seq + emb_dim // 2 + tl.arange(0, emb_dim // 2)
    )
    sin_right = tl.load(
        SIN + token_idx * stride_sin_seq + emb_dim // 2 + tl.arange(0, emb_dim // 2)
    )
    if INVERSE:
        sin_left = -sin_left
        sin_right = -sin_right
    cos_left = cos_left.expand_dims(0).broadcast_to(BLOCK_H, emb_dim // 2)
    sin_left = sin_left.expand_dims(0).broadcast_to(BLOCK_H, emb_dim // 2)
    cos_right = cos_right.expand_dims(0).broadcast_to(BLOCK_H, emb_dim // 2)
    sin_right = sin_right.expand_dims(0).broadcast_to(BLOCK_H, emb_dim // 2)

    Q = Q + pid_m * stride_x_seq + pid_head * BLOCK_H * stride_x_nheads

    rope_offset = 0 if ROPE_FIRST else nope_dim
    x_off = tl.arange(0, BLOCK_H)[:, None] * stride_x_nheads + rope_offset
    mask = (pid_head * BLOCK_H + tl.arange(0, BLOCK_H))[:, None] < head_num
    # x1 = t[..., 0::2], x2 = t[..., 1::2], split from one contiguous load of the emb_dim elements.
    x_emb_off = x_off + tl.arange(0, emb_dim)[None, :]
    x = tl.load(Q + x_emb_off, mask=mask)
    x_1, x_2 = tl.split(tl.reshape(x, (BLOCK_H, emb_dim // 2, 2)))

    # x_left = x_1 * cos_left - x_2 * sin_left, x_right = x_2 * cos_right + x_1 * sin_right.
    # The products are paired into FMAs explicitly: the pairing the compiler picks on its own
    # changes with the load pattern and with BLOCK_H. These are the pairings the kernel compiled
    # to with two stride-2 loads, so the rounding is unchanged.
    x_left = tl.fma(x_1, cos_left, -(x_2 * sin_left))
    if INVERSE:
        x_right = tl.fma(x_2, cos_right, x_1 * sin_right)
    else:
        x_right = tl.fma(x_1, sin_right, x_2 * cos_right)

    if REMOVE_INTERLEAVING:
        tl.store(Q + x_emb_off, tl.interleave(x_left, x_right), mask=mask)
    else:
        # The interleaved input and split output layouts alias. Finish all loads
        # before any warp stores to the overlapping destination addresses.
        tl.debug_barrier()
        x_left_off = x_off + tl.arange(0, emb_dim // 2)[None, :]
        x_right_off = x_left_off + emb_dim // 2
        tl.store(Q + x_left_off, x_left, mask=mask)
        tl.store(Q + x_right_off, x_right, mask=mask)


_autotuned_mla_rope_fwd_inplace_kernel = triton.autotune(
    configs=[
        triton.Config({"BLOCK_H": 1}),
        triton.Config({"BLOCK_H": 2}),
        triton.Config({"BLOCK_H": 4}),
        triton.Config({"BLOCK_H": 8}),
        triton.Config({"BLOCK_H": 16}),
        triton.Config({"BLOCK_H": 32}),
        triton.Config({"BLOCK_H": 64}),
        triton.Config({"BLOCK_H": 128}),
    ],
    key=["emb_dim", "head_num"],
    restore_value=["Q"],
)(_mla_rope_fwd_inplace_kernel)


@triton.jit
def _mla_rope_bwd_kernel(
    DO_IN,
    DO_OUT,
    COS,
    SIN,
    nope_dim,
    emb_dim: tl.constexpr,
    head_num: tl.constexpr,
    batch_size,
    seq_num,
    cu_seqlens_q,
    position_ids,
    thd_global_start,
    stride_x_seq,
    stride_x_nheads,
    stride_cos_seq,
    stride_sin_seq,
    cp_rank,
    cp_size,
    INVERSE: tl.constexpr,
    REMOVE_INTERLEAVING: tl.constexpr,
    ROPE_FIRST: tl.constexpr,
    HAS_THD_GLOBAL_START: tl.constexpr,
    COPY_NOPE: tl.constexpr,
    BLOCK_NOPE: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """
    Backward pass: inverse RoPE on the leading emb_dim elements when ROPE_FIRST is true,
    otherwise on the trailing emb_dim elements.
    Reads from interleaved layout, writes to interleaved layout.

    ``DO_IN`` and ``DO_OUT`` may alias, which gives the in-place form. When they
    are distinct buffers, ``COPY_NOPE`` must be set so the leading ``nope_dim``
    elements, which the rotation never touches, are copied across and ``DO_OUT``
    is left fully populated. ``BLOCK_NOPE`` is then the next power of two at or
    above ``nope_dim``.

    Input:
        DO_IN: [seq_len, batch_size, head_num, nope_dim + emb_dim]
            or [total_seq_len, head_num, nope_dim + emb_dim]
        COS/SIN: [max_seq_len, emb_dim]

        batch_size, seq_num, and cu_seqlens_q are the same as in the forward pass

    Output:
        DO_OUT: same shape and strides as DO_IN
    """
    # Row offsets are pid_m * row stride; keep them 64-bit for inputs of 2**31+ elements.
    pid_m = tl.program_id(axis=0).to(tl.int64)
    pid_head = tl.program_id(axis=1)

    if position_ids is not None:
        token_idx = tl.load(position_ids + pid_m)
    elif cu_seqlens_q is None:
        token_idx = pid_m // batch_size
    elif HAS_THD_GLOBAL_START:
        token_idx = _get_contiguous_thd_token_idx(cu_seqlens_q, pid_m, seq_num, thd_global_start)
    else:
        token_idx = _get_thd_token_idx(cu_seqlens_q, pid_m, seq_num, cp_rank, cp_size)

    cos_left = tl.load(COS + token_idx * stride_cos_seq + tl.arange(0, emb_dim // 2))
    sin_left = tl.load(SIN + token_idx * stride_sin_seq + tl.arange(0, emb_dim // 2))
    cos_right = tl.load(
        COS + token_idx * stride_cos_seq + emb_dim // 2 + tl.arange(0, emb_dim // 2)
    )
    sin_right = tl.load(
        SIN + token_idx * stride_sin_seq + emb_dim // 2 + tl.arange(0, emb_dim // 2)
    )
    if INVERSE:
        sin_left = -sin_left
        sin_right = -sin_right
    cos_left = cos_left.expand_dims(0).broadcast_to(BLOCK_H, emb_dim // 2)
    sin_left = sin_left.expand_dims(0).broadcast_to(BLOCK_H, emb_dim // 2)
    cos_right = cos_right.expand_dims(0).broadcast_to(BLOCK_H, emb_dim // 2)
    sin_right = sin_right.expand_dims(0).broadcast_to(BLOCK_H, emb_dim // 2)

    row_off = pid_m * stride_x_seq + pid_head * BLOCK_H * stride_x_nheads
    DO_IN = DO_IN + row_off
    DO_OUT = DO_OUT + row_off

    head_off = tl.arange(0, BLOCK_H)[:, None] * stride_x_nheads
    rope_offset = 0 if ROPE_FIRST else nope_dim
    x_off = head_off + rope_offset
    mask = (pid_head * BLOCK_H + tl.arange(0, BLOCK_H))[:, None] < head_num
    if REMOVE_INTERLEAVING:
        x_1_off = x_off + tl.arange(0, emb_dim // 2)[None, :] * 2
        x_2_off = x_1_off + 1
        x_left = tl.load(DO_IN + x_1_off, mask=mask)
        x_right = tl.load(DO_IN + x_2_off, mask=mask)
    else:
        x_left_off = x_off + tl.arange(0, emb_dim // 2)[None, :]
        x_right_off = x_left_off + emb_dim // 2
        x_left = tl.load(DO_IN + x_left_off, mask=mask)
        x_right = tl.load(DO_IN + x_right_off, mask=mask)
        x_1_off = x_off + tl.arange(0, emb_dim // 2)[None, :] * 2
        x_2_off = x_1_off + 1

    x_1 = x_left * cos_left + x_right * sin_right
    x_2 = -x_left * sin_left + x_right * cos_right

    if not REMOVE_INTERLEAVING:
        # In-place split/interleaved layouts overlap across warps.
        tl.debug_barrier()
    tl.store(DO_OUT + x_1_off, x_1, mask=mask)
    tl.store(DO_OUT + x_2_off, x_2, mask=mask)

    if COPY_NOPE:
        nope_idx = tl.arange(0, BLOCK_NOPE)[None, :]
        nope_off = head_off + (emb_dim if ROPE_FIRST else 0) + nope_idx
        nope_mask = mask & (nope_idx < nope_dim)
        tl.store(DO_OUT + nope_off, tl.load(DO_IN + nope_off, mask=nope_mask), mask=nope_mask)


def _flatten_rope_input(x, cu_seqlens_q, position_ids):
    """Normalize an sbhd or thd RoPE input to a ``(rows, head_num, head_dim)`` view.

    Returns ``(x_flat, batch_size, seq_num)``.  ``batch_size`` is only meaningful
    for sbhd and ``seq_num`` only for thd; the unused one is None, matching what
    the kernels expect.
    """
    if cu_seqlens_q is None:
        # sbhd
        assert position_ids is None
        _max_seqlen, batch_size, nheads, headdim = x.shape
        return x.view(-1, nheads, headdim), batch_size, None
    # thd
    total_seqlen = x.shape[0]
    if position_ids is not None:
        assert position_ids.shape == (total_seqlen,)
    return x, None, len(cu_seqlens_q) - 1


def _check_rope_layout(x, cos, sin, nope_dim, emb_dim):
    """Validate the contiguity and head-dim invariants both RoPE kernels rely on."""
    assert x.stride(-1) == 1
    assert cos.stride(-1) == 1
    assert sin.stride(-1) == 1
    assert x.shape[-1] == nope_dim + emb_dim
    assert emb_dim % 4 == 0


def mla_rope_apply_raw_(
    t: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    nope_dim: int,
    emb_dim: int,
    cu_seqlens_q: Optional[torch.Tensor] = None,
    cp_rank: int = 0,
    cp_size: int = 1,
    inverse: bool = False,
    remove_interleaving: bool = False,
    position_ids: Optional[torch.Tensor] = None,
    rope_first: bool = False,
    thd_global_start: Optional[int] = None,
) -> torch.Tensor:
    """Apply the MLA RoPE rotation to ``t`` in place, bypassing autograd.

    Same kernel and semantics as :func:`fused_mla_rope_inplace`, but without the
    autograd node.  Intended for callers that already run inside a custom
    ``torch.autograd.Function`` and take care of the backward themselves.

    Args:
        t: [seq_len, batch_size, head_num, nope_dim + emb_dim]
            or [total_seq_len, head_num, nope_dim + emb_dim]
        cos/sin: [max_seq_len, 1, 1, emb_dim]
        cu_seqlens_q: [seq_num + 1] accumulated sequence lengths for thd format
        inverse: if True, apply the inverse rotation
        remove_interleaving: if True, output RoPE dims in non-interleaved layout
        position_ids: optional thd row positions overriding the CP row mapping
        rope_first: if True, rotate the leading emb_dim elements instead of the trailing ones
        thd_global_start: first global packed row for a contiguous THD slice, derived from
            ``cu_seqlens_q`` instead of materializing ``position_ids``

    Returns:
        t: the same tensor, modified in place
    """
    x, batch_size, seq_num = _flatten_rope_input(t, cu_seqlens_q, position_ids)
    _check_rope_layout(x, cos, sin, nope_dim, emb_dim)
    total_seqlen, nheads, _ = x.shape
    has_thd_global_start = thd_global_start is not None

    grid = lambda META: (total_seqlen, triton.cdiv(nheads, META["BLOCK_H"]))
    _autotuned_mla_rope_fwd_inplace_kernel[grid](
        x,
        cos,
        sin,
        nope_dim,
        emb_dim,
        nheads,
        batch_size,
        seq_num,
        cu_seqlens_q,
        position_ids,
        0 if thd_global_start is None else int(thd_global_start),
        x.stride(0),
        x.stride(1),
        cos.stride(0),
        sin.stride(0),
        cp_rank,
        cp_size,
        INVERSE=inverse,
        REMOVE_INTERLEAVING=remove_interleaving,
        ROPE_FIRST=rope_first,
        HAS_THD_GLOBAL_START=has_thd_global_start,
    )
    return t


def mla_rope_unapply_raw(
    t: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    nope_dim: int,
    emb_dim: int,
    cu_seqlens_q: Optional[torch.Tensor] = None,
    cp_rank: int = 0,
    cp_size: int = 1,
    inverse: bool = False,
    remove_interleaving: bool = False,
    position_ids: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
    rope_first: bool = False,
    thd_global_start: Optional[int] = None,
) -> torch.Tensor:
    """Undo :func:`mla_rope_apply_raw_`, bypassing autograd.

    This is the exact transpose of the forward rotation, so for a unit-magnitude
    rotation (``mscale == 1.0``) it is also its exact inverse.  Pass the same
    ``inverse`` and ``remove_interleaving`` flags that were used to apply it.

    With ``out=None`` the un-rotation happens in place.  Pass ``out`` when ``t``
    is aliased by a tensor another autograd node still expects to hold the
    rotated values; the leading ``nope_dim`` elements are copied across so
    ``out`` is fully populated in a single pass.

    Returns:
        ``t`` when ``out`` is None, otherwise ``out``.
    """
    x, batch_size, seq_num = _flatten_rope_input(t, cu_seqlens_q, position_ids)
    _check_rope_layout(x, cos, sin, nope_dim, emb_dim)
    total_seqlen, nheads, _ = x.shape
    has_thd_global_start = thd_global_start is not None

    if out is None:
        y = x
    else:
        assert out.shape == t.shape
        assert out.stride() == t.stride()
        assert out.dtype == t.dtype
        y, _, _ = _flatten_rope_input(out, cu_seqlens_q, position_ids)

    grid = lambda META: (total_seqlen, triton.cdiv(nheads, META["BLOCK_H"]))
    _autotuned_mla_rope_bwd_inplace_kernel[grid](
        x,
        y,
        cos,
        sin,
        nope_dim,
        emb_dim,
        nheads,
        batch_size,
        seq_num,
        cu_seqlens_q,
        position_ids,
        0 if thd_global_start is None else int(thd_global_start),
        x.stride(0),
        x.stride(1),
        cos.stride(0),
        sin.stride(0),
        cp_rank,
        cp_size,
        INVERSE=inverse,
        REMOVE_INTERLEAVING=remove_interleaving,
        ROPE_FIRST=rope_first,
        HAS_THD_GLOBAL_START=has_thd_global_start,
        COPY_NOPE=out is not None,
        BLOCK_NOPE=triton.next_power_of_2(nope_dim) if out is not None else 1,
    )
    return t if out is None else out


_autotuned_mla_rope_bwd_inplace_kernel = triton.autotune(
    configs=[
        triton.Config({"BLOCK_H": 1}),
        triton.Config({"BLOCK_H": 2}),
        triton.Config({"BLOCK_H": 4}),
        triton.Config({"BLOCK_H": 8}),
        triton.Config({"BLOCK_H": 16}),
        triton.Config({"BLOCK_H": 32}),
        triton.Config({"BLOCK_H": 64}),
        triton.Config({"BLOCK_H": 128}),
    ],
    key=["emb_dim", "head_num"],
    restore_value=["DO_OUT"],
)(_mla_rope_bwd_kernel)


class _FusedMLARoPEInplace(torch.autograd.Function):
    """
    Autograd function for applying RoPE inplace to either end of a multi-head tensor.
    """

    @staticmethod
    def forward(
        ctx,
        q,
        cos,
        sin,
        nope_dim,
        emb_dim,
        cu_seqlens_q,
        cp_rank,
        cp_size,
        rotary_interleaved=False,
        inverse=False,
        remove_interleaving=False,
        position_ids=None,
        rope_first=False,
        thd_global_start=None,
    ):
        """
        Forward function for _FusedMLARoPEInplace.

        Args:
            q: [seq_len, batch_size, head_num, nope_dim + emb_dim]
                or [total_seq_len, head_num, nope_dim + emb_dim]
            cos/sin: [max_seq_len, 1, 1, emb_dim]
            cu_seqlens_q: [seq_num + 1] accumulated sequence lengths for thd format
            rotary_interleaved: whether to apply RoPE interleaved, only supports False for now
            inverse: if True, negate sin inside the kernel to apply the inverse rotation
            rope_first: if True, rotate the leading emb_dim elements instead of the trailing ones
            thd_global_start: first global packed row for a contiguous THD input slice
        """
        assert not rotary_interleaved
        mla_rope_apply_raw_(
            q,
            cos,
            sin,
            nope_dim,
            emb_dim,
            cu_seqlens_q=cu_seqlens_q,
            cp_rank=cp_rank,
            cp_size=cp_size,
            inverse=inverse,
            remove_interleaving=remove_interleaving,
            position_ids=position_ids,
            rope_first=rope_first,
            thd_global_start=thd_global_start,
        )
        ctx.save_for_backward(cos, sin, *(() if position_ids is None else (position_ids,)))
        ctx.has_position_ids = position_ids is not None
        ctx.nope_dim = nope_dim
        ctx.emb_dim = emb_dim
        ctx.cu_seqlens_q = cu_seqlens_q
        ctx.rotary_interleaved = rotary_interleaved
        ctx.inverse = inverse
        ctx.remove_interleaving = remove_interleaving
        ctx.rope_first = rope_first
        ctx.cp_rank = cp_rank
        ctx.cp_size = cp_size
        ctx.thd_global_start = thd_global_start
        return q

    @staticmethod
    def backward(ctx, grad):
        """
        Backward function for _FusedMLARoPEInplace.

        Args:
            grad: [seq_len, batch_size, head_num, nope_dim + emb_dim]
                or [total_seq_len, head_num, nope_dim + emb_dim]
        """
        if ctx.has_position_ids:
            cos, sin, position_ids = ctx.saved_tensors
        else:
            cos, sin = ctx.saved_tensors
            position_ids = None
        if ctx.cu_seqlens_q is None or ctx.has_position_ids or ctx.thd_global_start is not None:
            grad = grad.contiguous()

        mla_rope_unapply_raw(
            grad,
            cos,
            sin,
            ctx.nope_dim,
            ctx.emb_dim,
            cu_seqlens_q=ctx.cu_seqlens_q,
            cp_rank=ctx.cp_rank,
            cp_size=ctx.cp_size,
            inverse=ctx.inverse,
            remove_interleaving=ctx.remove_interleaving,
            position_ids=position_ids,
            rope_first=ctx.rope_first,
            thd_global_start=ctx.thd_global_start,
        )
        return grad, None, None, None, None, None, None, None, None, None, None, None, None, None


def fused_mla_rope_inplace(
    t: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    nope_dim: int,
    emb_dim: int,
    cu_seqlens_q: Optional[torch.Tensor] = None,
    cp_rank: int = 0,
    cp_size: int = 1,
    rotary_interleaved: bool = False,
    inverse: bool = False,
    remove_interleaving: bool = False,
    position_ids: Optional[torch.Tensor] = None,
    rope_first: bool = False,
    thd_global_start: int | None = None,
) -> torch.Tensor:
    """
    Fused RoPE applied inplace to emb_dim elements at either end of a tensor,
    leaving the nope_dim elements unchanged.
    It supports both sbhd and thd input formats.

    When ``inverse=True`` the rotation is reversed, which is useful for
    undoing RoPE on the attention output.

    For the notations below, seq_len is the length of the sequence per batch for sbhd format,
    total_seq_len is the total length of the sequences for thd format.
    max_seq_len is the maximum length of the sequences in the input tensor.

    Args:
        t: [seq_len, batch_size, head_num, nope_dim + emb_dim]
            or [total_seq_len, head_num, nope_dim + emb_dim]
        cos/sin: [max_seq_len, 1, 1, emb_dim]
        cu_seqlens_q: [seq_num + 1] accumulated sequence lengths for thd format
        rotary_interleaved: whether to apply RoPE interleaved, only supports False for now
        inverse: if True, apply the inverse rotation
        remove_interleaving: if True, output RoPE dims in non-interleaved layout
        position_ids: optional THD row positions. When supplied, these positions
            replace the built-in CP row-to-position mapping.
        rope_first: if True, rotate the leading emb_dim elements instead of the trailing ones.
        thd_global_start: first global packed row for a contiguous THD slice. When supplied,
            the kernel derives row positions directly from ``cu_seqlens_q`` instead of
            materializing ``position_ids``.

    Returns:
        t: inplace modified input tensor
    """
    if thd_global_start is not None:
        if cu_seqlens_q is None:
            raise ValueError("thd_global_start requires cu_seqlens_q.")
        if position_ids is not None:
            raise ValueError("thd_global_start and position_ids are mutually exclusive.")
        if cp_rank != 0 or cp_size != 1:
            raise ValueError("thd_global_start cannot be combined with zigzag CP mapping.")

    return _FusedMLARoPEInplace.apply(
        t,
        cos,
        sin,
        nope_dim,
        emb_dim,
        cu_seqlens_q,
        cp_rank,
        cp_size,
        rotary_interleaved,
        inverse,
        remove_interleaving,
        position_ids,
        rope_first,
        thd_global_start,
    )


def fused_mla_rope_out_of_place(
    t: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    nope_dim: int,
    emb_dim: int,
    cu_seqlens_q: Optional[torch.Tensor] = None,
    cp_rank: int = 0,
    cp_size: int = 1,
    rotary_interleaved: bool = False,
    inverse: bool = False,
    remove_interleaving: bool = False,
    position_ids: Optional[torch.Tensor] = None,
    rope_first: bool = False,
    thd_global_start: int | None = None,
) -> torch.Tensor:
    """Apply the fused RoPE kernel without modifying the input tensor.

    Use this wrapper when an upstream autograd function may have retained its
    output for backward. The underlying kernel remains in-place, so a private
    copy is required to keep the retained tensor unchanged.
    """
    return fused_mla_rope_inplace(
        t.clone(),
        cos,
        sin,
        nope_dim,
        emb_dim,
        cu_seqlens_q=cu_seqlens_q,
        cp_rank=cp_rank,
        cp_size=cp_size,
        rotary_interleaved=rotary_interleaved,
        inverse=inverse,
        remove_interleaving=remove_interleaving,
        position_ids=position_ids,
        rope_first=rope_first,
        thd_global_start=thd_global_start,
    )


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_H": 1}),
        triton.Config({"BLOCK_H": 2}),
        triton.Config({"BLOCK_H": 4}),
        triton.Config({"BLOCK_H": 8}),
        triton.Config({"BLOCK_H": 16}),
        triton.Config({"BLOCK_H": 32}),
        triton.Config({"BLOCK_H": 64}),
        triton.Config({"BLOCK_H": 128}),
    ],
    key=["nope_dim", "emb_dim", "head_num"],
)
@triton.jit
def _mla_rope_concat_fwd_kernel(
    NOPE,
    ROPE,
    OUTPUT,
    COS,
    SIN,
    nope_dim: tl.constexpr,
    emb_dim: tl.constexpr,
    head_num: tl.constexpr,
    batch_size,
    seq_num,
    cu_seqlens,
    stride_nope_seq,
    stride_nope_batch,
    stride_nope_head,
    stride_nope_dim,
    stride_rope_seq,
    stride_rope_batch,
    stride_rope_head,
    stride_rope_dim,
    stride_output_seq,
    stride_output_head,
    stride_cos_seq,
    stride_sin_seq,
    cp_rank,
    cp_size,
    IS_THD: tl.constexpr,
    NOPE_BLOCK: tl.constexpr,
    ROT_BLOCK: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Concatenate the non-RoPE part with a rotated positional part."""
    # Row offsets are pid_m * row stride; keep them 64-bit for inputs of 2**31+ elements.
    pid_m = tl.program_id(axis=0).to(tl.int64)
    pid_head = tl.program_id(axis=1)

    if IS_THD:
        token_idx = _get_thd_token_idx(cu_seqlens, pid_m, seq_num, cp_rank, cp_size)
        nope_row = NOPE + pid_m * stride_nope_seq
        rope_row = ROPE + pid_m * stride_rope_seq
    else:
        seq_idx = pid_m // batch_size
        batch_idx = pid_m % batch_size
        token_idx = seq_idx
        nope_row = NOPE + seq_idx * stride_nope_seq + batch_idx * stride_nope_batch
        rope_row = ROPE + seq_idx * stride_rope_seq + batch_idx * stride_rope_batch

    # The inputs may have any strides, and the absorbed MLA query (an einsum output) is
    # head-major, so head and channel offsets can pass 2**31 too; keep these indices 64-bit.
    head_idx = (pid_head * BLOCK_H + tl.arange(0, BLOCK_H)).to(tl.int64)
    head_mask = head_idx < head_num

    nope_idx = tl.arange(0, NOPE_BLOCK).to(tl.int64)
    nope_mask = head_mask[:, None] & (nope_idx[None, :] < nope_dim)
    nope_offsets = head_idx[:, None] * stride_nope_head + nope_idx[None, :] * stride_nope_dim
    nope = tl.load(nope_row + nope_offsets, mask=nope_mask)

    rope_idx = tl.arange(0, ROT_BLOCK).to(tl.int64)
    rope_mask = head_mask[:, None] & (rope_idx[None, :] < emb_dim // 2)
    rope_base = head_idx[:, None] * stride_rope_head
    rope_pair = rope_idx[None, :] * 2 * stride_rope_dim
    x_1 = tl.load(rope_row + rope_base + rope_pair, mask=rope_mask)
    x_2 = tl.load(rope_row + rope_base + rope_pair + stride_rope_dim, mask=rope_mask)

    cos_left = tl.load(COS + token_idx * stride_cos_seq + rope_idx, mask=rope_idx < emb_dim // 2)
    sin_left = tl.load(SIN + token_idx * stride_sin_seq + rope_idx, mask=rope_idx < emb_dim // 2)
    cos_right = tl.load(
        COS + token_idx * stride_cos_seq + emb_dim // 2 + rope_idx, mask=rope_idx < emb_dim // 2
    )
    sin_right = tl.load(
        SIN + token_idx * stride_sin_seq + emb_dim // 2 + rope_idx, mask=rope_idx < emb_dim // 2
    )
    x_left = x_1 * cos_left[None, :] - x_2 * sin_left[None, :]
    x_right = x_2 * cos_right[None, :] + x_1 * sin_right[None, :]

    output_row = OUTPUT + pid_m * stride_output_seq
    output_base = head_idx[:, None] * stride_output_head
    output_nope_offsets = output_base + nope_idx[None, :]
    tl.store(output_row + output_nope_offsets, nope, mask=nope_mask)
    output_rope_offsets = output_base + nope_dim + rope_idx[None, :]
    tl.store(output_row + output_rope_offsets, x_left, mask=rope_mask)
    tl.store(output_row + output_rope_offsets + emb_dim // 2, x_right, mask=rope_mask)


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_H": 1}),
        triton.Config({"BLOCK_H": 2}),
        triton.Config({"BLOCK_H": 4}),
        triton.Config({"BLOCK_H": 8}),
        triton.Config({"BLOCK_H": 16}),
        triton.Config({"BLOCK_H": 32}),
        triton.Config({"BLOCK_H": 64}),
        triton.Config({"BLOCK_H": 128}),
    ],
    key=["nope_dim", "emb_dim", "head_num"],
)
@triton.jit
def _mla_rope_concat_bwd_kernel(
    DOUTPUT,
    DNOPE,
    DROPE,
    COS,
    SIN,
    nope_dim: tl.constexpr,
    emb_dim: tl.constexpr,
    head_num: tl.constexpr,
    batch_size,
    seq_num,
    cu_seqlens,
    stride_doutput_seq,
    stride_doutput_head,
    stride_dnope_seq,
    stride_dnope_head,
    stride_drope_seq,
    stride_drope_head,
    stride_cos_seq,
    stride_sin_seq,
    cp_rank,
    cp_size,
    IS_THD: tl.constexpr,
    NOPE_BLOCK: tl.constexpr,
    ROT_BLOCK: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Split the output gradient and apply the inverse rotation."""
    # Row offsets are pid_m * row stride; keep them 64-bit for inputs of 2**31+ elements.
    pid_m = tl.program_id(axis=0).to(tl.int64)
    pid_head = tl.program_id(axis=1)

    if IS_THD:
        token_idx = _get_thd_token_idx(cu_seqlens, pid_m, seq_num, cp_rank, cp_size)
    else:
        token_idx = pid_m // batch_size

    head_idx = pid_head * BLOCK_H + tl.arange(0, BLOCK_H)
    head_mask = head_idx < head_num
    doutput_row = DOUTPUT + pid_m * stride_doutput_seq
    doutput_base = head_idx[:, None] * stride_doutput_head

    nope_idx = tl.arange(0, NOPE_BLOCK)
    nope_mask = head_mask[:, None] & (nope_idx[None, :] < nope_dim)
    nope_offsets = doutput_base + nope_idx[None, :]
    dnope = tl.load(doutput_row + nope_offsets, mask=nope_mask)
    dnope_row = DNOPE + pid_m * stride_dnope_seq
    dnope_offsets = head_idx[:, None] * stride_dnope_head + nope_idx[None, :]
    tl.store(dnope_row + dnope_offsets, dnope, mask=nope_mask)

    rope_idx = tl.arange(0, ROT_BLOCK)
    rope_mask = head_mask[:, None] & (rope_idx[None, :] < emb_dim // 2)
    rope_offsets = doutput_base + nope_dim + rope_idx[None, :]
    dx_left = tl.load(doutput_row + rope_offsets, mask=rope_mask)
    dx_right = tl.load(doutput_row + rope_offsets + emb_dim // 2, mask=rope_mask)

    cos_left = tl.load(COS + token_idx * stride_cos_seq + rope_idx, mask=rope_idx < emb_dim // 2)
    sin_left = tl.load(SIN + token_idx * stride_sin_seq + rope_idx, mask=rope_idx < emb_dim // 2)
    cos_right = tl.load(
        COS + token_idx * stride_cos_seq + emb_dim // 2 + rope_idx, mask=rope_idx < emb_dim // 2
    )
    sin_right = tl.load(
        SIN + token_idx * stride_sin_seq + emb_dim // 2 + rope_idx, mask=rope_idx < emb_dim // 2
    )
    dx_1 = dx_left * cos_left[None, :] + dx_right * sin_right[None, :]
    dx_2 = -dx_left * sin_left[None, :] + dx_right * cos_right[None, :]

    drope_row = DROPE + pid_m * stride_drope_seq
    drope_base = head_idx[:, None] * stride_drope_head
    drope_pair = rope_idx[None, :] * 2
    tl.store(drope_row + drope_base + drope_pair, dx_1, mask=rope_mask)
    tl.store(drope_row + drope_base + drope_pair + 1, dx_2, mask=rope_mask)


class _FusedMLARoPEConcat(torch.autograd.Function):
    """Autograd wrapper for fused MLA packing and RoPE."""

    @staticmethod
    def forward(ctx, nope, rope, cos, sin, cu_seqlens, cp_rank, cp_size):
        """Pack non-positional and RoPE channels while applying rotary embeddings."""
        assert nope.ndim in (3, 4)
        assert rope.ndim == nope.ndim
        assert nope.shape[:-1] == rope.shape[:-1]
        assert nope.dtype == rope.dtype
        assert nope.device == rope.device == cos.device == sin.device
        assert cos.stride(-1) == 1 and sin.stride(-1) == 1

        is_thd = nope.ndim == 3
        if is_thd:
            total_seqlen, nheads, nope_dim = nope.shape
            seq_num = len(cu_seqlens) - 1
            batch_size = 1
            nope_strides = (nope.stride(0), 0, nope.stride(1), nope.stride(2))
            rope_strides = (rope.stride(0), 0, rope.stride(1), rope.stride(2))
        else:
            max_seqlen, batch_size, nheads, nope_dim = nope.shape
            total_seqlen = max_seqlen * batch_size
            seq_num = 0
            assert cu_seqlens is None
            nope_strides = nope.stride()
            rope_strides = rope.stride()

        emb_dim = rope.size(-1)
        assert emb_dim % 4 == 0
        nope_block = triton.next_power_of_2(nope_dim)
        rot_block = triton.next_power_of_2(emb_dim // 2)

        output = nope.new_empty(total_seqlen, nheads, nope_dim + emb_dim)
        grid = lambda META: (total_seqlen, triton.cdiv(nheads, META["BLOCK_H"]))
        _mla_rope_concat_fwd_kernel[grid](
            nope,
            rope,
            output,
            cos,
            sin,
            nope_dim,
            emb_dim,
            nheads,
            batch_size,
            seq_num,
            cu_seqlens,
            *nope_strides,
            *rope_strides,
            output.stride(0),
            output.stride(1),
            cos.stride(0),
            sin.stride(0),
            cp_rank,
            cp_size,
            IS_THD=is_thd,
            NOPE_BLOCK=nope_block,
            ROT_BLOCK=rot_block,
        )

        ctx.save_for_backward(cos, sin)
        ctx.input_shape = nope.shape
        ctx.cu_seqlens = cu_seqlens
        ctx.cp_rank = cp_rank
        ctx.cp_size = cp_size
        ctx.nope_dim = nope_dim
        ctx.emb_dim = emb_dim
        ctx.is_thd = is_thd
        if not is_thd:
            output = output.view(max_seqlen, batch_size, nheads, nope_dim + emb_dim)
        return output

    @staticmethod
    def backward(ctx, grad_output):
        """Compute gradients for the packed non-positional and RoPE inputs."""
        cos, sin = ctx.saved_tensors
        grad_output = grad_output.contiguous()
        if ctx.is_thd:
            total_seqlen, nheads, _ = grad_output.shape
            batch_size = 1
            seq_num = len(ctx.cu_seqlens) - 1
        else:
            max_seqlen, batch_size, nheads, _ = grad_output.shape
            total_seqlen = max_seqlen * batch_size
            grad_output = grad_output.view(total_seqlen, nheads, -1)
            seq_num = 0

        dnope = grad_output.new_empty(total_seqlen, nheads, ctx.nope_dim)
        drope = grad_output.new_empty(total_seqlen, nheads, ctx.emb_dim)
        nope_block = triton.next_power_of_2(ctx.nope_dim)
        rot_block = triton.next_power_of_2(ctx.emb_dim // 2)
        grid = lambda META: (total_seqlen, triton.cdiv(nheads, META["BLOCK_H"]))
        _mla_rope_concat_bwd_kernel[grid](
            grad_output,
            dnope,
            drope,
            cos,
            sin,
            ctx.nope_dim,
            ctx.emb_dim,
            nheads,
            batch_size,
            seq_num,
            ctx.cu_seqlens,
            grad_output.stride(0),
            grad_output.stride(1),
            dnope.stride(0),
            dnope.stride(1),
            drope.stride(0),
            drope.stride(1),
            cos.stride(0),
            sin.stride(0),
            ctx.cp_rank,
            ctx.cp_size,
            IS_THD=ctx.is_thd,
            NOPE_BLOCK=nope_block,
            ROT_BLOCK=rot_block,
        )
        dnope = dnope.view(ctx.input_shape)
        drope = drope.view(*ctx.input_shape[:-1], ctx.emb_dim)
        return dnope, drope, None, None, None, None, None


def fused_mla_rope_concat(
    nope: torch.Tensor,
    rope: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    cu_seqlens: Optional[torch.Tensor] = None,
    cp_rank: int = 0,
    cp_size: int = 1,
) -> torch.Tensor:
    """Pack MLA's non-positional and positional parts while applying RoPE.

    ``nope`` and ``rope`` may use arbitrary input strides. The returned SBHD
    or THD tensor is contiguous and stores the rotated positional channels
    after the non-positional channels.
    """
    return _FusedMLARoPEConcat.apply(nope, rope, cos, sin, cu_seqlens, cp_rank, cp_size)


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_H": 1}),
        triton.Config({"BLOCK_H": 2}),
        triton.Config({"BLOCK_H": 4}),
        triton.Config({"BLOCK_H": 8}),
        triton.Config({"BLOCK_H": 16}),
        triton.Config({"BLOCK_H": 32}),
        triton.Config({"BLOCK_H": 64}),
        triton.Config({"BLOCK_H": 128}),
    ],
    key=["emb_dim", "k_dim", "v_dim", "head_num"],
)
@triton.jit
def _mla_rope_fwd_kv_split_kernel(
    KV,
    K_POS_EMB,
    O_KEY,
    O_VALUE,
    COS,
    SIN,
    emb_dim: tl.constexpr,
    k_dim: tl.constexpr,
    v_dim: tl.constexpr,
    head_num: tl.constexpr,
    batch_size,
    seq_num,
    cu_seqlens_kv,
    stride_kv_seq,
    stride_kv_nheads,
    stride_emb_seq,
    stride_k_seq,
    stride_k_nheads,
    stride_v_seq,
    stride_v_nheads,
    cp_rank,
    cp_size,
    REMOVE_INTERLEAVING: tl.constexpr,
    K_BLOCK: tl.constexpr,
    V_BLOCK: tl.constexpr,
    ROT_BLOCK: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """
    Forward pass: split KV into key and value, apply RoPE to k_pos_emb,
    and concatenate the result onto key.

    k_dim, v_dim and emb_dim // 2 need not be powers of two: they are covered by K_BLOCK,
    V_BLOCK and ROT_BLOCK lanes (the next powers of two), and the lanes past them are masked.

    Input:
        KV: [seq_len, batch_size, head_num, k_dim + v_dim]
            or [total_seq_len, head_num, k_dim + v_dim]
        K_POS_EMB: [seq_len, batch_size, emb_dim] or [total_seq_len, emb_dim]
        COS/SIN: [max_seq_len, emb_dim]

        batch_size: batch size for sbhd format, not used for thd format
        seq_num: number of sequences for thd format, not used for sbhd format
        cu_seqlens_kv: [seq_num + 1] accumulated sequence lengths for thd format

    Output:
        O_KEY: [seq_len, batch_size, head_num, emb_dim + k_dim]
            or [total_seq_len, head_num, emb_dim + k_dim]
        O_VALUE: [seq_len, batch_size, head_num, v_dim] or [total_seq_len, head_num, v_dim]
    """
    # Row offsets are pid_m * row stride; keep them 64-bit for inputs of 2**31+ elements.
    pid_m = tl.program_id(axis=0).to(tl.int64)
    pid_head = tl.program_id(axis=1)

    if cu_seqlens_kv is None:
        token_idx = pid_m // batch_size
    else:
        token_idx = _get_thd_token_idx(cu_seqlens_kv, pid_m, seq_num, cp_rank, cp_size)

    # Lane masks are only built for padded dims; power-of-two dims need none.
    rot_mask = None if ROT_BLOCK == emb_dim // 2 else tl.arange(0, ROT_BLOCK) < emb_dim // 2
    cos_left = tl.load(COS + token_idx * emb_dim + tl.arange(0, ROT_BLOCK), mask=rot_mask)
    sin_left = tl.load(SIN + token_idx * emb_dim + tl.arange(0, ROT_BLOCK), mask=rot_mask)
    cos_right = tl.load(
        COS + token_idx * emb_dim + emb_dim // 2 + tl.arange(0, ROT_BLOCK), mask=rot_mask
    )
    sin_right = tl.load(
        SIN + token_idx * emb_dim + emb_dim // 2 + tl.arange(0, ROT_BLOCK), mask=rot_mask
    )

    KV_ptr = KV + pid_m * stride_kv_seq + pid_head * BLOCK_H * stride_kv_nheads
    kv_off = tl.arange(0, BLOCK_H)[:, None] * stride_kv_nheads
    mask = (pid_head * BLOCK_H + tl.arange(0, BLOCK_H))[:, None] < head_num
    k_in_off = kv_off + tl.arange(0, K_BLOCK)[None, :]
    v_in_off = kv_off + k_dim + tl.arange(0, V_BLOCK)[None, :]
    k_mask = mask if K_BLOCK == k_dim else mask & (tl.arange(0, K_BLOCK)[None, :] < k_dim)
    v_mask = mask if V_BLOCK == v_dim else mask & (tl.arange(0, V_BLOCK)[None, :] < v_dim)
    k = tl.load(KV_ptr + k_in_off, mask=k_mask)
    v = tl.load(KV_ptr + v_in_off, mask=v_mask)

    K_ptr = O_KEY + pid_m * stride_k_seq + pid_head * BLOCK_H * stride_k_nheads
    V_ptr = O_VALUE + pid_m * stride_v_seq + pid_head * BLOCK_H * stride_v_nheads

    k_out_off = tl.arange(0, BLOCK_H)[:, None] * stride_k_nheads + tl.arange(0, K_BLOCK)[None, :]
    v_out_off = tl.arange(0, BLOCK_H)[:, None] * stride_v_nheads + tl.arange(0, V_BLOCK)[None, :]
    tl.store(K_ptr + k_out_off, k, mask=k_mask)
    tl.store(V_ptr + v_out_off, v, mask=v_mask)

    EMB = K_POS_EMB + pid_m * stride_emb_seq
    # x1 = t[..., 0::2], x2 = t[..., 1::2]
    x_1 = tl.load(EMB + tl.arange(0, ROT_BLOCK) * 2, mask=rot_mask)
    x_2 = tl.load(EMB + tl.arange(0, ROT_BLOCK) * 2 + 1, mask=rot_mask)

    x_left = x_1 * cos_left - x_2 * sin_left
    x_right = x_2 * cos_right + x_1 * sin_right
    x_left = x_left.expand_dims(0).broadcast_to(BLOCK_H, ROT_BLOCK)
    x_right = x_right.expand_dims(0).broadcast_to(BLOCK_H, ROT_BLOCK)
    x_mask = mask if rot_mask is None else mask & rot_mask[None, :]

    if REMOVE_INTERLEAVING:
        x_1_off = (
            tl.arange(0, BLOCK_H)[:, None] * stride_k_nheads
            + k_dim
            + tl.arange(0, ROT_BLOCK)[None, :] * 2
        )
        x_2_off = x_1_off + 1
        tl.store(K_ptr + x_1_off, x_left, mask=x_mask)
        tl.store(K_ptr + x_2_off, x_right, mask=x_mask)
    else:
        x_left_off = (
            tl.arange(0, BLOCK_H)[:, None] * stride_k_nheads
            + k_dim
            + tl.arange(0, ROT_BLOCK)[None, :]
        )
        x_right_off = x_left_off + emb_dim // 2
        tl.store(K_ptr + x_left_off, x_left, mask=x_mask)
        tl.store(K_ptr + x_right_off, x_right, mask=x_mask)


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_H": 1}),
        triton.Config({"BLOCK_H": 2}),
        triton.Config({"BLOCK_H": 4}),
        triton.Config({"BLOCK_H": 8}),
        triton.Config({"BLOCK_H": 16}),
        triton.Config({"BLOCK_H": 32}),
        triton.Config({"BLOCK_H": 64}),
        triton.Config({"BLOCK_H": 128}),
    ],
    key=["emb_dim", "k_dim", "v_dim", "head_num"],
)
@triton.jit
def _mla_rope_bwd_kv_split_kernel(
    dK,
    dV,
    dKV,
    dEMB,
    COS,
    SIN,
    emb_dim: tl.constexpr,
    k_dim: tl.constexpr,
    v_dim: tl.constexpr,
    head_num: tl.constexpr,
    batch_size,
    seq_num,
    cu_seqlens_kv,
    stride_dk_seq,
    stride_dk_nheads,
    stride_dv_seq,
    stride_dv_nheads,
    stride_dkv_seq,
    stride_dkv_nheads,
    stride_demb_seq,
    cp_rank,
    cp_size,
    REMOVE_INTERLEAVING: tl.constexpr,
    K_BLOCK: tl.constexpr,
    V_BLOCK: tl.constexpr,
    ROT_BLOCK: tl.constexpr,
    STORE_D_KV: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """
    Backward pass for the KV-split RoPE.

    K_BLOCK, V_BLOCK and ROT_BLOCK pad k_dim, v_dim and emb_dim // 2 to powers of two, as in
    the forward pass.

    Input:
        dK: [seq_len, batch_size, head_num, emb_dim + k_dim]
            or [total_seq_len, head_num, emb_dim + k_dim]
        dV: [seq_len, batch_size, head_num, v_dim] or [total_seq_len, head_num, v_dim]
        COS/SIN: [max_seq_len, emb_dim]

        batch_size, seq_num, and cu_seqlens_kv are the same as in the forward pass

    Output:
        dKV: [seq_len, batch_size, head_num, k_dim + v_dim]
            or [total_seq_len, head_num, k_dim + v_dim]
        dEMB: [seq_len, batch_size, emb_dim] or [total_seq_len, emb_dim]

    With STORE_D_KV=False only dEMB is computed (by the programs with pid_head == 0); dV and dKV
    are not accessed.
    """
    # Row offsets are pid_m * row stride; keep them 64-bit for inputs of 2**31+ elements.
    pid_m = tl.program_id(axis=0).to(tl.int64)
    pid_head = tl.program_id(axis=1)

    if cu_seqlens_kv is None:
        token_idx = pid_m // batch_size
    else:
        token_idx = _get_thd_token_idx(cu_seqlens_kv, pid_m, seq_num, cp_rank, cp_size)

    if STORE_D_KV:
        dKV_ptr = dKV + pid_m * stride_dkv_seq + pid_head * BLOCK_H * stride_dkv_nheads
        dkv_off = tl.arange(0, BLOCK_H)[:, None] * stride_dkv_nheads
        mask = (pid_head * BLOCK_H + tl.arange(0, BLOCK_H))[:, None] < head_num
        dk_out_off = dkv_off + tl.arange(0, K_BLOCK)[None, :]
        dv_out_off = dkv_off + k_dim + tl.arange(0, V_BLOCK)[None, :]
        k_mask = mask if K_BLOCK == k_dim else mask & (tl.arange(0, K_BLOCK)[None, :] < k_dim)
        v_mask = mask if V_BLOCK == v_dim else mask & (tl.arange(0, V_BLOCK)[None, :] < v_dim)

        dK_ptr = dK + pid_m * stride_dk_seq + pid_head * BLOCK_H * stride_dk_nheads
        dV_ptr = dV + pid_m * stride_dv_seq + pid_head * BLOCK_H * stride_dv_nheads
        dk_in_off = (
            tl.arange(0, BLOCK_H)[:, None] * stride_dk_nheads + tl.arange(0, K_BLOCK)[None, :]
        )
        dv_in_off = (
            tl.arange(0, BLOCK_H)[:, None] * stride_dv_nheads + tl.arange(0, V_BLOCK)[None, :]
        )
        dk = tl.load(dK_ptr + dk_in_off, mask=k_mask)
        dv = tl.load(dV_ptr + dv_in_off, mask=v_mask)
        tl.store(dKV_ptr + dk_out_off, dk, mask=k_mask)
        tl.store(dKV_ptr + dv_out_off, dv, mask=v_mask)

    if pid_head == 0:
        rot_mask = None if ROT_BLOCK == emb_dim // 2 else tl.arange(0, ROT_BLOCK) < emb_dim // 2
        x_left_accum = tl.zeros((BLOCK_H, ROT_BLOCK), dtype=tl.float32)
        x_right_accum = tl.zeros((BLOCK_H, ROT_BLOCK), dtype=tl.float32)
        for i in tl.static_range(triton.cdiv(head_num, BLOCK_H)):
            dK_ptr = dK + pid_m * stride_dk_seq + i * BLOCK_H * stride_dk_nheads
            x_off = tl.arange(0, BLOCK_H)[:, None] * stride_dk_nheads + k_dim
            mask = (i * BLOCK_H + tl.arange(0, BLOCK_H))[:, None] < head_num
            # ``other=0`` is required, not cosmetic: a masked-out lane is undefined without it,
            # and these values are added unconditionally into the accumulators below and then
            # reduced with ``tl.sum``. Every other masked load in this file feeds a masked store,
            # which discards the invalid lanes; a reduction cannot.
            x_mask = mask if rot_mask is None else mask & rot_mask[None, :]
            if REMOVE_INTERLEAVING:
                x_1_off = x_off + tl.arange(0, ROT_BLOCK)[None, :] * 2
                x_2_off = x_1_off + 1
                x_left = tl.load(dK_ptr + x_1_off, mask=x_mask, other=0.0)
                x_right = tl.load(dK_ptr + x_2_off, mask=x_mask, other=0.0)
            else:
                x_left_off = x_off + tl.arange(0, ROT_BLOCK)[None, :]
                x_right_off = x_left_off + emb_dim // 2
                x_left = tl.load(dK_ptr + x_left_off, mask=x_mask, other=0.0)
                x_right = tl.load(dK_ptr + x_right_off, mask=x_mask, other=0.0)
            x_left_accum += x_left
            x_right_accum += x_right
        x_left_accum = tl.sum(x_left_accum, axis=0)
        x_right_accum = tl.sum(x_right_accum, axis=0)
        x_left_accum = x_left_accum.to(dEMB.dtype.element_ty)
        x_right_accum = x_right_accum.to(dEMB.dtype.element_ty)

        cos_left = tl.load(COS + token_idx * emb_dim + tl.arange(0, ROT_BLOCK), mask=rot_mask)
        sin_left = tl.load(SIN + token_idx * emb_dim + tl.arange(0, ROT_BLOCK), mask=rot_mask)
        cos_right = tl.load(
            COS + token_idx * emb_dim + emb_dim // 2 + tl.arange(0, ROT_BLOCK), mask=rot_mask
        )
        sin_right = tl.load(
            SIN + token_idx * emb_dim + emb_dim // 2 + tl.arange(0, ROT_BLOCK), mask=rot_mask
        )

        x_1 = x_left_accum * cos_left + x_right_accum * sin_right
        x_2 = -x_left_accum * sin_left + x_right_accum * cos_right
        dEMB_ptr = dEMB + pid_m * stride_demb_seq
        tl.store(dEMB_ptr + tl.arange(0, ROT_BLOCK) * 2, x_1, mask=rot_mask)
        tl.store(dEMB_ptr + tl.arange(0, ROT_BLOCK) * 2 + 1, x_2, mask=rot_mask)


class _FusedMLARoPEKVSplit(torch.autograd.Function):
    """
    Autograd function for applying RoPE to MLA's key and value.
    Splits KV, applies RoPE to k_pos_emb, concatenates onto key.
    """

    @staticmethod
    def forward(
        ctx,
        kv,
        k_pos_emb,
        cos,
        sin,
        emb_dim,
        k_dim,
        v_dim,
        cu_seqlens_kv,
        cp_rank,
        cp_size,
        rotary_interleaved=False,
        remove_interleaving=False,
    ):
        """
        Forward function for _FusedMLARoPEKVSplit.

        Args:
            kv: [seq_len, batch_size, head_num, k_dim + v_dim]
                or [total_seq_len, head_num, k_dim + v_dim]
            k_pos_emb: [seq_len, batch_size, 1, emb_dim] or [total_seq_len, 1, emb_dim]
            cos/sin: [max_seq_len, 1, 1, emb_dim]
            cu_seqlens_kv: [seq_num + 1] accumulated sequence lengths for thd format
            rotary_interleaved: whether to apply RoPE interleaved, only supports False for now
        """
        assert not rotary_interleaved
        max_seqlen = None
        batch_size = None
        seq_num = None
        if cu_seqlens_kv is None:
            # sbhd
            max_seqlen, batch_size, nheads, headdim = kv.shape
            kv = kv.view(-1, nheads, headdim)
            k_pos_emb = k_pos_emb.view(-1, emb_dim)
            total_seqlen = kv.shape[0]
        else:
            # thd
            seq_num = len(cu_seqlens_kv) - 1
            total_seqlen, nheads, headdim = kv.shape
        assert headdim == k_dim + v_dim
        assert kv.stride(-1) == 1
        assert k_pos_emb.stride(-1) == 1
        assert cos.is_contiguous()
        assert sin.is_contiguous()
        assert emb_dim % 4 == 0

        o_key = kv.new_empty(total_seqlen, nheads, emb_dim + k_dim)
        o_value = kv.new_empty(total_seqlen, nheads, v_dim)

        grid = lambda META: (total_seqlen, triton.cdiv(nheads, META["BLOCK_H"]))
        _mla_rope_fwd_kv_split_kernel[grid](
            kv,
            k_pos_emb,
            o_key,
            o_value,
            cos,
            sin,
            emb_dim,
            k_dim,
            v_dim,
            nheads,
            batch_size,
            seq_num,
            cu_seqlens_kv,
            kv.stride(0),
            kv.stride(1),
            k_pos_emb.stride(0),
            o_key.stride(0),
            o_key.stride(1),
            o_value.stride(0),
            o_value.stride(1),
            cp_rank,
            cp_size,
            REMOVE_INTERLEAVING=remove_interleaving,
            K_BLOCK=triton.next_power_of_2(k_dim),
            V_BLOCK=triton.next_power_of_2(v_dim),
            ROT_BLOCK=triton.next_power_of_2(emb_dim // 2),
        )
        ctx.save_for_backward(cos, sin)
        ctx.remove_interleaving = remove_interleaving
        ctx.rotary_interleaved = rotary_interleaved
        ctx.emb_dim = emb_dim
        ctx.k_dim = k_dim
        ctx.v_dim = v_dim
        ctx.cu_seqlens_kv = cu_seqlens_kv
        ctx.cp_rank = cp_rank
        ctx.cp_size = cp_size
        if cu_seqlens_kv is None:
            o_key = o_key.view(max_seqlen, -1, nheads, emb_dim + k_dim)
            o_value = o_value.view(max_seqlen, -1, nheads, v_dim)
        return o_key, o_value

    @staticmethod
    def backward(ctx, dk, dv):
        """
        Backward function for _FusedMLARoPEKVSplit.

        Args:
            dk: [seq_len, batch_size, head_num, emb_dim + k_dim]
                or [total_seq_len, head_num, emb_dim + k_dim]
            dv: [seq_len, batch_size, head_num, v_dim] or [total_seq_len, head_num, v_dim]
        """
        cos, sin = ctx.saved_tensors
        max_seqlen = None
        batch_size = None
        seq_num = None
        if ctx.cu_seqlens_kv is None:
            # sbhd
            max_seqlen, batch_size, nheads, _ = dk.shape
            dk = dk.contiguous().view(-1, nheads, ctx.emb_dim + ctx.k_dim)
            dv = dv.contiguous().view(-1, nheads, ctx.v_dim)
            total_seqlen = dk.shape[0]
        else:
            # thd
            seq_num = len(ctx.cu_seqlens_kv) - 1
            total_seqlen, nheads, _ = dk.shape
        assert dk.stride(-1) == 1
        assert dv.stride(-1) == 1

        d_kv = dk.new_empty(total_seqlen, nheads, ctx.k_dim + ctx.v_dim)
        d_emb = dk.new_empty(total_seqlen, 1, ctx.emb_dim)

        grid = lambda META: (total_seqlen, triton.cdiv(nheads, META["BLOCK_H"]))
        _mla_rope_bwd_kv_split_kernel[grid](
            dk,
            dv,
            d_kv,
            d_emb,
            cos,
            sin,
            ctx.emb_dim,
            ctx.k_dim,
            ctx.v_dim,
            nheads,
            batch_size,
            seq_num,
            ctx.cu_seqlens_kv,
            dk.stride(0),
            dk.stride(1),
            dv.stride(0),
            dv.stride(1),
            d_kv.stride(0),
            d_kv.stride(1),
            d_emb.stride(0),
            ctx.cp_rank,
            ctx.cp_size,
            REMOVE_INTERLEAVING=ctx.remove_interleaving,
            K_BLOCK=triton.next_power_of_2(ctx.k_dim),
            V_BLOCK=triton.next_power_of_2(ctx.v_dim),
            ROT_BLOCK=triton.next_power_of_2(ctx.emb_dim // 2),
            STORE_D_KV=True,
        )
        if ctx.cu_seqlens_kv is None:
            d_kv = d_kv.view(max_seqlen, batch_size, nheads, ctx.k_dim + ctx.v_dim)
            d_emb = d_emb.view(max_seqlen, batch_size, 1, ctx.emb_dim)
        return d_kv, d_emb, None, None, None, None, None, None, None, None, None, None


def fused_mla_rope_kv_split_emb_grad(
    dk: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, emb_dim: int, k_dim: int, v_dim: int
) -> torch.Tensor:
    """Gradient of k_pos_emb in the backward of :func:`fused_mla_rope_kv_split` (sbhd, without
    interleaving removal), without the key/value gradient.

    Launches the backward kernel of :func:`fused_mla_rope_kv_split` with the same autotuning key,
    so that it shares its tuned BLOCK_H (and with it the order of the sum over heads): within a
    process, the result is bitwise identical to the d_emb of that backward. For callers that
    produce the key/value gradient by other means.

    Args:
        dk: [seq_len, batch_size, head_num, k_dim + emb_dim]
        cos/sin: [max_seq_len, 1, 1, emb_dim]
        emb_dim, k_dim, v_dim: as for :func:`fused_mla_rope_kv_split`

    Returns:
        d_emb: [seq_len, batch_size, 1, emb_dim]
    """
    max_seqlen, batch_size, nheads, _ = dk.shape
    dk = dk.contiguous().view(-1, nheads, emb_dim + k_dim)
    assert cos.is_contiguous() and sin.is_contiguous()
    total_seqlen = dk.shape[0]
    d_emb = dk.new_empty(total_seqlen, 1, emb_dim)
    # dV and dKV are not accessed; dk stands in for them, so that the autotuning key (which
    # includes the tensors' dtypes) is that of the full backward.
    _mla_rope_bwd_kv_split_kernel[(total_seqlen, 1)](
        dk,
        dk,
        dk,
        d_emb,
        cos,
        sin,
        emb_dim,
        k_dim,
        v_dim,
        nheads,
        batch_size,
        None,
        None,
        dk.stride(0),
        dk.stride(1),
        dk.stride(0),
        dk.stride(1),
        dk.stride(0),
        dk.stride(1),
        d_emb.stride(0),
        0,
        1,
        REMOVE_INTERLEAVING=False,
        K_BLOCK=triton.next_power_of_2(k_dim),
        V_BLOCK=triton.next_power_of_2(v_dim),
        ROT_BLOCK=triton.next_power_of_2(emb_dim // 2),
        STORE_D_KV=False,
    )
    return d_emb.view(max_seqlen, batch_size, 1, emb_dim)


def fused_mla_rope_kv_split(
    kv: torch.Tensor,
    k_pos_emb: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    emb_dim: int,
    k_dim: int,
    v_dim: int,
    cu_seqlens_kv: Optional[torch.Tensor] = None,
    cp_rank: int = 0,
    cp_size: int = 1,
    rotary_interleaved: bool = False,
    remove_interleaving: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Fused function for applying RoPE to MLA's key and value.
    It splits the input tensor kv into key and value,
    and concatenates the processed RoPE to the key.

    For the notations below, seq_len is the length of sequence per batch for sbhd format,
    total_seq_len is the total length of the sequences for thd format.
    max_seq_len is the maximum length of the sequences in the input tensor.

    Args:
        kv: [seq_len, batch_size, head_num, k_dim + v_dim]
            or [total_seq_len, head_num, k_dim + v_dim]
        k_pos_emb: [seq_len, batch_size, 1, emb_dim] or [total_seq_len, 1, emb_dim]
        cos/sin: [max_seq_len, 1, 1, emb_dim]
        cu_seqlens_kv: [seq_num + 1] accumulated sequence lengths for thd format
        rotary_interleaved: whether to apply RoPE interleaved, only supports False for now
        remove_interleaving: if True, output RoPE dims in non-interleaved layout

    Returns:
        key: [seq_len, batch_size, head_num, emb_dim + k_dim]
            or [total_seq_len, head_num, emb_dim + k_dim]
        value: [seq_len, batch_size, head_num, v_dim] or [total_seq_len, head_num, v_dim]
    """
    return _FusedMLARoPEKVSplit.apply(
        kv,
        k_pos_emb,
        cos,
        sin,
        emb_dim,
        k_dim,
        v_dim,
        cu_seqlens_kv,
        cp_rank,
        cp_size,
        rotary_interleaved,
        remove_interleaving,
    )


def fused_apply_mla_rope_for_q(
    t: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    qk_head_dim: int,
    emb_dim: int,
    cu_seqlens_q: Optional[torch.Tensor] = None,
    cp_rank: int = 0,
    cp_size: int = 1,
    rotary_interleaved: bool = False,
) -> torch.Tensor:
    """Backward-compatible in-place MLA query RoPE API.

    New callers should choose :func:`fused_mla_rope_inplace` or
    :func:`fused_mla_rope_out_of_place` explicitly. This legacy name keeps
    its original mutation behavior and does not add a clone to the hot path.
    """
    return fused_mla_rope_inplace(
        t,
        cos,
        sin,
        qk_head_dim,
        emb_dim,
        cu_seqlens_q=cu_seqlens_q,
        cp_rank=cp_rank,
        cp_size=cp_size,
        rotary_interleaved=rotary_interleaved,
    )


def fused_apply_mla_rope_for_kv(
    kv: torch.Tensor,
    k_pos_emb: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    emb_dim: int,
    k_dim: int,
    v_dim: int,
    cu_seqlens_kv: Optional[torch.Tensor] = None,
    cp_rank: int = 0,
    cp_size: int = 1,
    rotary_interleaved: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Backward-compatible name for the MLA key/value split RoPE API."""
    return fused_mla_rope_kv_split(
        kv,
        k_pos_emb,
        cos,
        sin,
        emb_dim,
        k_dim,
        v_dim,
        cu_seqlens_kv=cu_seqlens_kv,
        cp_rank=cp_rank,
        cp_size=cp_size,
        rotary_interleaved=rotary_interleaved,
    )
