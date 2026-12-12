# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Checkpoint forward replay and reader-column materialization.

Replayed residuals reproduce the forward's row/stream RN/FMA choices in FP32, rounded to the
residual's dtype as the forward stores them. MXFP8 columns encode the forward's folded FP32
reader value before output rounding. Callers own interval scheduling and buffer reuse.
"""

import torch
import triton
import triton.language as tl
from triton.experimental import gluon as g
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language import BlockedLayout

from .configs import _MX_SCHEDULES
from .kernel_utils import (
    _e8m0_scale,
    _fma2,
    _forward_value,
    _load_f32x4,
    _mul2,
    _mul_rn,
    _round_bf16,
    _store_bf16x4,
    allocate_operand,
    cdiv,
)


@g.jit
def bwd_wr_writeread_recompute_bf16(
    wr_checkpoint_residual,
    wr_updates_for_bwd,
    wr_coefficients_for_bwd,
    wr_output_residuals,
    H: gl.constexpr,
    WR_NUM_STREAMS: gl.constexpr,
    HAS_RETENTION: gl.constexpr,
    BLOCK_COLS: gl.constexpr,
):
    """Replay the writes for one token row and one block of hidden features."""
    pid = gl.program_id(0)
    row = pid // gl.cdiv(H, BLOCK_COLS)
    col = (pid % gl.cdiv(H, BLOCK_COLS)) * BLOCK_COLS + gl.arange(
        0, BLOCK_COLS, layout=gl.constexpr(BlockedLayout([1], [32], [4], [0]))
    )
    mask = col < H
    wr_stream_values = ()
    for s in gl.static_range(WR_NUM_STREAMS):
        wr_stream_values += (
            gl.load(
                wr_checkpoint_residual + row * WR_NUM_STREAMS * H + s * H + col,
                mask,
                0,
                cache_modifier=".cg",
            ).to(gl.float32),
        )
    for step in gl.static_range(len(wr_updates_for_bwd)):
        wr_update = gl.load(
            wr_updates_for_bwd[step] + row * H + col, mask, 0, cache_modifier=".cg"
        ).to(gl.float32)
        next_stream_values = ()
        for s in gl.static_range(WR_NUM_STREAMS):
            wr_write_coeff = gl.load(wr_coefficients_for_bwd[step] + s)
            wr_retain_coeff = (
                gl.load(wr_coefficients_for_bwd[step] + WR_NUM_STREAMS + s)
                if HAS_RETENTION[step]
                else 1.0
            )
            value = _forward_value(wr_stream_values[s], wr_update, wr_write_coeff, wr_retain_coeff)
            wr_output_residual = wr_output_residuals[step]
            # The next write starts from the stored residual, including any BF16 rounding.
            value = value.to(wr_output_residual.dtype.element_ty)
            gl.store(
                wr_output_residual + row * WR_NUM_STREAMS * H + s * H + col,
                value,
                mask,
                cache_modifier=".cs",
            )
            next_stream_values += (value.to(gl.float32),)
        wr_stream_values = next_stream_values


@g.jit
def _emit_columns(rmsnorm_output, col_data_ptrs, compact_col_scales, scale_offsets, data_mask):
    """Quantize each feature across 32 token rows and write one E8M0 scale per feature.
    The caller supplies zeros for padded rows and columns so the full scale tile is initialized.
    """
    exponent, bits = _e8m0_scale(gl.max(gl.abs(rmsnorm_output), 0))
    q = _mul2(rmsnorm_output, gl.expand_dims(bits.to(gl.float32, bitcast=True), 0))
    q = q.to(gl.float8e4nv).to(gl.uint8, bitcast=True)
    gl.store(col_data_ptrs, q, data_mask)
    gl.store(compact_col_scales + scale_offsets, exponent.to(gl.uint8))


@g.jit
def bwd_wr_writeread_recompute_mxfp8(
    wr_checkpoint_residual,
    wr_updates_for_bwd,
    wr_coefficients_for_bwd,
    rmsnorm_inv_rms_for_bwd,
    rmsnorm_gammas,
    wr_output_residuals,
    rmsnorm_mxfp8_col_data,
    rmsnorm_mxfp8_compact_col_scales,
    compact_scale_scratch,
    M: gl.constexpr,
    H: gl.constexpr,
    WR_NUM_STREAMS: gl.constexpr,
    HAS_RETENTION: gl.constexpr,
    READER_INDICES: gl.constexpr,
    COEFFICIENT_COUNTS: gl.constexpr,
    ALIGNED_COEFFICIENTS: gl.constexpr,
    COLS_PER_THREAD: gl.constexpr,
    LANES_PER_ROW: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    PREFETCH_STEPS: gl.constexpr,
):
    """Reconstruct each requested reader on 32-row tiles and emit its columnwise MXFP8 input.

    At each write, the read uses the same FP32 mix as forward and its saved inverse RMS.
    Compact TP scales go directly to the reader's buffer. Local GEMMs use scales that the
    next kernel rearranges from scratch into GEMM order.
    """
    BLOCK_COLS: gl.constexpr = COLS_PER_THREAD * LANES_PER_ROW
    # Interior 128 x 128 tiles need no padding. Mask the edges when either dimension has a tail.
    EVEN: gl.constexpr = (M % 128 == 0) and (H % 128 == 0)
    L: gl.constexpr = gl.BlockedLayout(
        [1, COLS_PER_THREAD], [32 // LANES_PER_ROW, LANES_PER_ROW], [NUM_WARPS, 1], [1, 0]
    )
    COL_TILES: gl.constexpr = gl.cdiv(H, 128) * (128 // BLOCK_COLS)
    row_tile = gl.program_id(0) // COL_TILES
    col_tile = gl.program_id(0) % COL_TILES
    lane = gl.arange(0, 32, layout=gl.constexpr(gl.SliceLayout(1, L)))
    rr = row_tile * 32 + lane
    cc = col_tile * BLOCK_COLS + gl.arange(0, BLOCK_COLS, layout=gl.constexpr(gl.SliceLayout(0, L)))
    mask = None if EVEN else (rr[:, None] < M) & (cc[None, :] < H)
    other = None if EVEN else 0
    wr_stream_values = ()
    for s in gl.static_range(WR_NUM_STREAMS):
        ptr = wr_checkpoint_residual + rr[:, None] * (WR_NUM_STREAMS * H) + s * H + cc[None, :]
        wr_stream_values += (gl.load(ptr, mask, other).to(gl.float32),)
    NUM_WRITES: gl.constexpr = len(wr_updates_for_bwd)
    COEFFS_PER_LOAD: gl.constexpr = 4 if ALIGNED_COEFFICIENTS else 1
    # Updates and columnwise data both use [M, H]. The checkpoint packs S streams per row.
    # Compact scales hold one byte per feature for each group of 32 rows.
    offsets = rr[:, None] * H + cc[None, :]
    residual_offsets = rr[:, None] * (WR_NUM_STREAMS * H) + cc[None, :]
    PADDED_H: gl.constexpr = gl.cdiv(H, 128) * 128
    SCALE_BYTES_PER_OPERAND: gl.constexpr = gl.cdiv(M, 128) * 4 * PADDED_H
    scale_index = row_tile * PADDED_H + cc
    scratch_index = 0
    # Prefetch later updates while earlier writes are still in flight.
    pending = ()
    for k in gl.static_range(min(PREFETCH_STEPS, NUM_WRITES)):
        pending += (gl.load(wr_updates_for_bwd[k] + offsets, mask, other),)
    for step in gl.static_range(NUM_WRITES):
        if PREFETCH_STEPS == 0:
            pending = (gl.load(wr_updates_for_bwd[step] + offsets, mask, other),)
        wr_update = pending[0].to(gl.float32)
        pending = pending[1:]
        if PREFETCH_STEPS and step + PREFETCH_STEPS < NUM_WRITES:
            pending += (gl.load(wr_updates_for_bwd[step + PREFETCH_STEPS] + offsets, mask, other),)
        # Stop after the last requested reader's coefficients. A residual-only step needs
        # just the write and retention coefficients.
        wr_coefficients = ()
        for k in gl.static_range(gl.cdiv(COEFFICIENT_COUNTS[step], COEFFS_PER_LOAD)):
            if ALIGNED_COEFFICIENTS:
                wr_coefficients += _load_f32x4(wr_coefficients_for_bwd[step] + 4 * k)
            else:
                wr_coefficients += (gl.load(wr_coefficients_for_bwd[step] + k),)
        for reader_slot in gl.static_range(len(READER_INDICES[step])):
            wr_read_activation = None
            wr_update_mix = 0.0
            for s in gl.static_range(WR_NUM_STREAMS):
                wr_read_coeff = wr_coefficients[
                    (2 + READER_INDICES[step][reader_slot]) * WR_NUM_STREAMS + s
                ]
                # Forward rounds this product before accumulating the read across streams.
                retained_read_coeff = _mul_rn(
                    wr_read_coeff,
                    (wr_coefficients[WR_NUM_STREAMS + s] if HAS_RETENTION[step] else 1.0),
                )
                wr_read_activation = (
                    _mul2(retained_read_coeff, wr_stream_values[s])
                    if wr_read_activation is None
                    else _fma2(retained_read_coeff, wr_stream_values[s], wr_read_activation)
                )
                wr_update_mix = gl.fma(wr_read_coeff, wr_coefficients[s], wr_update_mix)
            wr_read_activation = _fma2(wr_update_mix, wr_update, wr_read_activation)
            inv_rms = gl.load(
                rmsnorm_inv_rms_for_bwd[step][reader_slot] + rr, None if EVEN else rr < M, other
            )
            rmsnorm_gamma = gl.load(
                rmsnorm_gammas[step][reader_slot] + cc, None if EVEN else cc < H, other
            ).to(gl.float32)
            rmsnorm_output = _mul2(
                _mul2(wr_read_activation, inv_rms[:, None]), rmsnorm_gamma[None, :]
            )
            if not EVEN:
                rmsnorm_output = gl.where(mask, rmsnorm_output, 0.0)
            col_data = rmsnorm_mxfp8_col_data[step][reader_slot]
            compact_col_scales = rmsnorm_mxfp8_compact_col_scales[step][reader_slot]
            if compact_col_scales is None:
                compact_col_scales = compact_scale_scratch + scratch_index * SCALE_BYTES_PER_OPERAND
                scratch_index += 1
            _emit_columns(rmsnorm_output, col_data + offsets, compact_col_scales, scale_index, mask)
        if step < len(wr_output_residuals):
            next_stream_values = ()
            for s in gl.static_range(WR_NUM_STREAMS):
                retained_residual = (
                    _mul2(wr_coefficients[WR_NUM_STREAMS + s], wr_stream_values[s])
                    if HAS_RETENTION[step]
                    else wr_stream_values[s]
                )
                value = _fma2(wr_coefficients[s], wr_update, retained_residual)
                wr_output_residual = wr_output_residuals[step]
                wr_output_ptr = wr_output_residual + s * H + residual_offsets
                if (
                    EVEN
                    and COLS_PER_THREAD % 4 == 0
                    and wr_output_residual.dtype.element_ty == gl.bfloat16
                ):
                    value = _store_bf16x4(wr_output_ptr, value)
                else:
                    if wr_output_residual.dtype.element_ty == gl.bfloat16:
                        value = _round_bf16(value)
                    else:
                        value = value.to(wr_output_residual.dtype.element_ty)
                    gl.store(wr_output_ptr, value, mask)
                    value = value.to(gl.float32)
                next_stream_values += (value,)
            wr_stream_values = next_stream_values


@triton.jit
def bwd_wr_writeread_swizzle_scales(
    compact_scale_scratch, rmsnorm_mxfp8_gemm_col_scales, num_rows, PADDED_H: tl.constexpr
):
    """Copy compact column scales into TE's GEMM layout, one 512-byte tile per program.
    Each tile covers 128 token rows (four scale rows) and 128 hidden features.
    """
    tile = tl.program_id(0)
    reader_index = tl.program_id(1)
    COL_TILES: tl.constexpr = PADDED_H // 128
    row_tile = tile // COL_TILES
    col_tile = tile % COL_TILES
    t = tl.arange(0, 32)[:, None]
    j = tl.arange(0, 16)[None, :]
    padded_row_blocks = tl.cdiv(num_rows, 128) * 4
    source = (
        compact_scale_scratch
        + reader_index * padded_row_blocks * PADDED_H
        + (row_tile * 4 + j % 4) * PADDED_H
    )
    value = tl.load(source + col_tile * 128 + j // 4 * 32 + t)
    offset = (col_tile * tl.cdiv(num_rows, 128) + row_tile) * 512 + t * 16 + j
    for k in tl.static_range(len(rmsnorm_mxfp8_gemm_col_scales)):
        if reader_index == k:
            tl.store(rmsnorm_mxfp8_gemm_col_scales[k] + offset, value)


def _check_scratch(checkpoint, tapes, targets, columns):
    """Check caller-owned buffers before handing their storage to the replay kernels."""
    m, h = tapes[0].update.shape
    supplied = list(targets)
    for out in targets:
        if (
            out.shape != checkpoint.shape
            or out.dtype != checkpoint.dtype
            or out.device != checkpoint.device
            or not out.is_contiguous()
            or out.storage_offset() != 0
            or out.untyped_storage().nbytes() != out.numel() * out.element_size()
        ):
            raise ValueError(
                "predecessor buffers require full contiguous storage of the checkpoint dtype"
            )
    for per_tape in columns:
        for column in per_tape:
            if column is None:
                continue
            data = getattr(column, "_columnwise_data", None)
            scale = getattr(column, "_columnwise_scale_inv", None)
            if (
                data is None
                or scale is None
                or data.shape != (m, h)
                or scale.numel() != cdiv(m, 128) * cdiv(h, 128) * 512
                or any(
                    t.dtype != torch.uint8 or t.device != checkpoint.device or not t.is_contiguous()
                    for t in (data, scale)
                )
            ):
                raise ValueError("invalid MXFP8 column allocation")
            supplied.extend((data, scale))

    def address(t):
        return t.untyped_storage().data_ptr()

    occupied = {address(checkpoint)}
    for tape in tapes:
        occupied.update(
            address(t) for t in (tape.update, tape.coefficients, *tape.gammas, *tape.rstd)
        )
    for buffer in supplied:
        ptr = address(buffer)
        if ptr in occupied:
            raise ValueError("replay, column and input buffers must not alias")
        occupied.add(ptr)


def _launch_column_replay(
    wr_checkpoint_residual, saved_writes, wr_output_residuals, reader_columns
):
    """Launch one interval replay, followed by a swizzle only for readers that need GEMM scales."""
    m, h = saved_writes[0].update.shape
    wr_num_streams = saved_writes[0].num_streams
    reader_indices, rmsnorm_inv_rms_for_bwd, rmsnorm_gammas = [], [], []
    rmsnorm_mxfp8_col_data = []
    rmsnorm_mxfp8_compact_col_scales = []
    rmsnorm_mxfp8_gemm_col_scales = []
    for saved, columns in zip(saved_writes, reader_columns):
        selected = tuple(i for i, column in enumerate(columns) if column is not None)
        reader_indices.append(selected)
        rmsnorm_inv_rms_for_bwd.append(tuple(saved.rstd[i] for i in selected))
        rmsnorm_gammas.append(tuple(saved.gammas[i] for i in selected))
        compact_col_scales = []
        rmsnorm_mxfp8_col_data.append(tuple(columns[i]._columnwise_data for i in selected))
        for i in selected:
            column = columns[i]
            if column._with_gemm_swizzled_scales:
                # A None destination directs this reader to the next plane in scratch.
                rmsnorm_mxfp8_gemm_col_scales.append(column._columnwise_scale_inv)
                compact_col_scales.append(None)
            else:
                compact_col_scales.append(column._columnwise_scale_inv)
        rmsnorm_mxfp8_compact_col_scales.append(tuple(compact_col_scales))

    cols_per_thread, lanes_per_row, num_warps, maxnreg, prefetch_steps = _MX_SCHEDULES[
        wr_checkpoint_residual.dtype
    ]
    block_cols = cols_per_thread * lanes_per_row
    padded_h = cdiv(h, 128) * 128
    padded_row_blocks = cdiv(m, 128) * 4
    tiles = padded_row_blocks * (padded_h // block_cols)
    compact_scale_scratch = None
    if rmsnorm_mxfp8_gemm_col_scales:
        compact_scale_scratch = torch.empty(
            (len(rmsnorm_mxfp8_gemm_col_scales), padded_row_blocks, padded_h),
            dtype=torch.uint8,
            device=wr_checkpoint_residual.device,
        )
    bwd_wr_writeread_recompute_mxfp8[(tiles,)](
        # Checkpoint and saved forward operands, grouped by write in execution order.
        wr_checkpoint_residual=wr_checkpoint_residual,
        wr_updates_for_bwd=tuple(saved.update for saved in saved_writes),
        wr_coefficients_for_bwd=tuple(saved.coefficients for saved in saved_writes),
        rmsnorm_inv_rms_for_bwd=tuple(rmsnorm_inv_rms_for_bwd),
        rmsnorm_gammas=tuple(rmsnorm_gammas),
        # Residuals and columnwise MXFP8 activations needed by backward.
        wr_output_residuals=wr_output_residuals,
        rmsnorm_mxfp8_col_data=tuple(rmsnorm_mxfp8_col_data),
        rmsnorm_mxfp8_compact_col_scales=tuple(rmsnorm_mxfp8_compact_col_scales),
        compact_scale_scratch=compact_scale_scratch,
        maxnreg=maxnreg,
        num_warps=num_warps,
        M=m,
        H=h,
        WR_NUM_STREAMS=wr_num_streams,
        HAS_RETENTION=tuple(saved.has_retention for saved in saved_writes),
        READER_INDICES=tuple(reader_indices),
        COEFFICIENT_COUNTS=tuple(
            (3 + max(indices, default=-1)) * wr_num_streams for indices in reader_indices
        ),
        ALIGNED_COEFFICIENTS=all(saved.coefficients.data_ptr() % 16 == 0 for saved in saved_writes),
        COLS_PER_THREAD=cols_per_thread,
        LANES_PER_ROW=lanes_per_row,
        NUM_WARPS=num_warps,
        PREFETCH_STEPS=prefetch_steps,
    )
    if rmsnorm_mxfp8_gemm_col_scales:
        grid = (cdiv(m, 128) * cdiv(h, 128), len(rmsnorm_mxfp8_gemm_col_scales))
        bwd_wr_writeread_swizzle_scales[grid](
            compact_scale_scratch=compact_scale_scratch,
            rmsnorm_mxfp8_gemm_col_scales=tuple(rmsnorm_mxfp8_gemm_col_scales),
            num_rows=m,
            num_warps=1,
            PADDED_H=padded_h,
        )


def column_requests(tapes, prepare_columns):
    """Normalize column requests into reader order for each write.

    tapes [Sequence[SavedWrite]]: Writes in forward order, each with one or two readers.
    prepare_columns [bool | Sequence]: A single bool applies to reader zero of every write.
        A sequence supplies one bool or one sequence of reader flags per write.

    Returns:
        A tuple per write containing one bool per reader.
    """
    entries = (
        (prepare_columns,) * len(tapes)
        if isinstance(prepare_columns, bool)
        else tuple(prepare_columns)
    )
    if len(entries) != len(tapes):
        raise ValueError("one column request per transition is required")
    requested = []
    for tape, entry in zip(tapes, entries):
        readers = len(tape.rstd)
        needs = (entry,) + (False,) * (readers - 1) if isinstance(entry, bool) else tuple(entry)
        if len(needs) != readers or not all(isinstance(need, bool) for need in needs):
            raise ValueError("a transition's column request needs one bool per reader")
        requested.append(needs)
    return tuple(requested)


@torch.no_grad()
def replay_interval(
    checkpoint, tapes, outputs=None, columns=None, *, prepare_columns=False, terminal_output=None
):
    """Rebuild the residual before each write and the columnwise activations requested by GEMMs.

    M is the number of token rows, S the stream count, H the hidden width and N the number
    of consecutive writes. A replay uses the same FP32 arithmetic and residual storage
    dtype as forward so that backward sees the original activations.

    checkpoint [Tensor]: Contiguous BF16 or FP32 residual [M, S * H] before the first write.
    tapes [Sequence[SavedWrite]]: N saved writes in forward order, with the same M, S and H.
    outputs [Sequence[Tensor] | None]: N - 1 buffers [M, S * H] for the intermediate residuals.
        None allocates these buffers on the checkpoint device.
    columns [Sequence[Sequence[MXFP8Tensor | None]] | None]: Optional output buffers in write
        and reader order. Requested entries hold columnwise activations [M, H]. Others are None.
    prepare_columns [bool | Sequence]: Request reader zero for every write with a single flag,
        or supply a flag or sequence of reader flags per write.
    terminal_output [Tensor | None]: Optional [M, S * H] buffer for the residual after the
        final write. It has the checkpoint dtype, as do the intermediate residuals.

    Returns:
        (predecessors, columns). The N predecessors start with the checkpoint itself.
        Each requested reader receives its columnwise MXFP8 activation. Keep supplied
        buffers live until all consumers, including deferred weight-gradient GEMMs, finish.
    """
    tapes = tuple(tapes)
    # Forward validated each saved write; check only how the interval fits together.
    if not tapes:
        raise ValueError("replay requires at least one transition")
    m, h = tapes[0].update.shape
    streams = tapes[0].num_streams
    if (
        checkpoint.shape != (m, streams * h)
        or not checkpoint.is_contiguous()
        or any(t.update.shape != (m, h) or t.num_streams != streams for t in tapes)
    ):
        raise ValueError("inconsistent replay interval geometry")
    requested = column_requests(tapes, prepare_columns)
    scratch = () if outputs is None else tuple(outputs)
    terminal = () if terminal_output is None else (terminal_output,)
    if outputs is not None and len(scratch) != len(tapes) - 1:
        raise ValueError("need N-1 predecessor buffers")
    if columns is not None:
        columns = tuple(tuple(per_tape) for per_tape in columns)
        if tuple(tuple(col is not None for col in cols) for cols in columns) != requested:
            raise ValueError("column entries must match requested transitions and readers")
    if scratch or terminal or columns is not None:
        _check_scratch(checkpoint, tapes, scratch + terminal, columns or ())
    if outputs is None:
        scratch = tuple(torch.empty_like(checkpoint) for _ in tapes[:-1])
    if columns is None:
        columns = tuple(
            tuple(
                (
                    allocate_operand(
                        (m, h),
                        checkpoint.device,
                        rowwise=False,
                        columnwise=True,
                        compact_scales_for_tp=bool(
                            tape.compact_scales_for_tp and tape.compact_scales_for_tp[i]
                        ),
                    )
                    if need
                    else None
                )
                for i, need in enumerate(needs)
            )
            for tape, needs in zip(tapes, requested)
        )
    targets = scratch + terminal
    if any(any(needs) for needs in requested):
        _launch_column_replay(checkpoint, tapes, targets, columns)
    elif transitions := (tapes if terminal_output is not None else tapes[:-1]):
        bwd_wr_writeread_recompute_bf16[(m * cdiv(h, 512),)](
            wr_checkpoint_residual=checkpoint,
            wr_updates_for_bwd=tuple(saved.update for saved in transitions),
            wr_coefficients_for_bwd=tuple(saved.coefficients for saved in transitions),
            wr_output_residuals=targets,
            enable_fp_fusion=False,
            num_warps=4,
            H=h,
            WR_NUM_STREAMS=streams,
            HAS_RETENTION=tuple(saved.has_retention for saved in transitions),
            BLOCK_COLS=512,
        )
    return (checkpoint, *scratch), columns
