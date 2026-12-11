# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Fused backward of a seam: one persistent kernel plus the final gradient reductions.

Groups of CTAs span the width (256 columns each) and walk 16-row tiles, pipelining reader
projections, predecessor/carry TMA transfers and the residual/update/controller gradients.
"""

from itertools import product

import torch
import triton
import triton.language as tl
from triton.experimental import gluon as g
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language import BlockedLayout, SliceLayout, SwizzledSharedLayout
from triton.experimental.gluon.language.nvidia.hopper import fence_async_shared, mbarrier, tma

from .configs import choose_backward_layout, get_backward_knobs, qualified_device
from .kernel_utils import (
    OUTPUT_FORMATS,
    _coefficient,
    _descriptor,
    _e8m0_scale,
    _fma2,
    _mul2,
    _round_bf16,
    _volatile_asm,
    _widen_bf16,
    allocate_operand,
    cdiv,
    named_jit,
    reduce_jobs,
    validate_num_streams,
)

# Triton renamed this API in 3.9; both names use the same TMA operation.
_tma_load = tma.async_load if hasattr(tma, "async_load") else tma.async_copy_global_to_shared

_GRADIENT_LAYOUT = gl.constexpr(BlockedLayout([1, 4], [4, 8], [1, 4], [1, 0]))
_ROWS = gl.constexpr(SliceLayout(1, _GRADIENT_LAYOUT))  # one value per slice row
_COLUMNS = gl.constexpr(SliceLayout(0, _GRADIENT_LAYOUT))  # one value per slice column


def _describe_tensor(tensor):
    """Describe an invalid operand without reading its values."""
    if not isinstance(tensor, torch.Tensor):
        return type(tensor).__name__
    return f"{tuple(tensor.shape)} {tensor.dtype} on {tensor.device} (stride {tensor.stride()})"


def _reader_gradients(rmsnorm_output_grads, update):
    """Group each reader's live gradients in the flat row order used by the kernel."""
    gradients = []
    for index, dy in enumerate(rmsnorm_output_grads):
        if isinstance(dy, tuple):
            if len(dy) != 2:
                raise ValueError(
                    f"Reader {index} received {len(dy)} gradients. Pass a single gradient, "
                    "None, or a pair of consumer gradients."
                )
            first, second = dy
        else:
            first, second = dy, None
        if second is not None and index != len(rmsnorm_output_grads) - 1:
            raise ValueError(
                f"Reader {index} has two consumer gradients. Only the last reader "
                f"(index {len(rmsnorm_output_grads) - 1}) can pass a pair."
            )
        if first is None:
            if second is not None:
                raise ValueError(
                    f"Reader {index} has only a second gradient. Pass it as one tensor."
                )
            first = torch.zeros_like(update, dtype=torch.bfloat16)
        group = (first,) if second is None else (first, second)
        for g in group:
            if (
                not isinstance(g, torch.Tensor)
                or g.shape != update.shape
                or g.device != update.device
            ):
                raise ValueError(
                    f"Each gradient for reader {index} must match its output, "
                    f"shape {tuple(update.shape)} on {update.device}. Got {_describe_tensor(g)}."
                )
        if second is not None and first.dtype != second.dtype:
            raise ValueError(
                f"The two gradients for reader {index} must have the same dtype. "
                f"Got {first.dtype} and {second.dtype}."
            )
        gradients.append(tuple(g.contiguous() for g in group))
    return tuple(gradients)


def _validate_backward_tensors(
    saved_write_for_bwd,
    wr_input_residual,
    rmsnorm_output_grads,
    wr_output_residual_grad,
    wr_update_grad_formats,
):
    """Check the saved geometry and normalize the residual gradient, reader gradients and formats."""
    streams = saved_write_for_bwd.num_streams
    readers = len(saved_write_for_bwd.gammas)
    updates = saved_write_for_bwd.update_count
    validate_num_streams(streams)
    update = saved_write_for_bwd.update
    if not isinstance(update, torch.Tensor) or update.ndim != 2:
        raise ValueError(
            "The saved branch update must be a matrix with one row per token and one column "
            f"per hidden feature. Got {_describe_tensor(update)}."
        )
    m, h = update.shape
    if m <= 0 or m % 32 or not 32 <= h <= 16384 or h % 32:
        raise ValueError(
            f"The saved update has {m} token rows and hidden width {h}. Backward needs a positive "
            "multiple of 32 rows and a hidden width divisible by 32 between 32 and 16384."
        )
    if readers not in (1, 2) or updates not in (1, 2) or len(rmsnorm_output_grads) != readers:
        raise ValueError(
            "A residual write takes one or two branch updates and feeds one or two RMSNorm "
            f"readers. Pass one gradient entry per reader. Got updates={updates}, readers={readers}, "
            f"len(rmsnorm_output_grads)={len(rmsnorm_output_grads)}."
        )
    formats = (
        ("bf16",) * updates if wr_update_grad_formats is None else tuple(wr_update_grad_formats)
    )
    if len(formats) != updates or any(f not in ("bf16", "mxfp8") for f in formats):
        raise ValueError(
            f"Expected {updates} entries in wr_update_grad_formats, one per branch update. "
            f"Each must be 'bf16' or 'mxfp8'. Got {formats!r}."
        )
    if (
        not isinstance(wr_input_residual, torch.Tensor)
        or wr_input_residual.shape != (m, streams * h)
        or wr_input_residual.dtype not in (torch.float32, torch.bfloat16)
        or wr_input_residual.device != update.device
        or not wr_input_residual.is_contiguous()
    ):
        raise ValueError(
            f"The residual before the write holds {streams} streams of width {h}. "
            f"Expected a contiguous FP32 or BF16 tensor of shape {(m, streams * h)} on "
            f"{update.device}. Got {_describe_tensor(wr_input_residual)}."
        )
    properties = (
        torch.cuda.get_device_properties(wr_input_residual.device)
        if wr_input_residual.is_cuda
        else None
    )
    if properties is None or not qualified_device(properties):
        raise ValueError(
            "The backward kernel requires a GB300 GPU with compute capability 10.3 and 152 SMs. "
            f"Got {properties or wr_input_residual.device}."
        )
    if wr_output_residual_grad is None:
        wr_output_residual_grad = torch.zeros_like(wr_input_residual)
    elif (
        not isinstance(wr_output_residual_grad, torch.Tensor)
        or wr_output_residual_grad.shape != wr_input_residual.shape
        or wr_output_residual_grad.dtype != wr_input_residual.dtype
        or wr_output_residual_grad.device != wr_input_residual.device
    ):
        raise ValueError(
            "The gradient of the updated residual must match the residual input "
            f"in shape {tuple(wr_input_residual.shape)}, dtype {wr_input_residual.dtype} and device "
            f"{wr_input_residual.device}. Got {_describe_tensor(wr_output_residual_grad)}."
        )
    elif not wr_output_residual_grad.is_contiguous() or wr_output_residual_grad.data_ptr() % 16:
        # TMA needs an aligned base even for a contiguous offset view.
        wr_output_residual_grad = wr_output_residual_grad.clone(
            memory_format=torch.contiguous_format
        )
    return wr_output_residual_grad, _reader_gradients(rmsnorm_output_grads, update), formats


def _parameter_grad_buffers(saved_write_for_bwd, main_grads):
    """Choose each parameter's returned gradient or DDP accumulation destination."""
    h = saved_write_for_bwd.update.shape[1]
    sizes = saved_write_for_bwd.controller_sizes + (h,) * len(saved_write_for_bwd.gammas)
    targets = (None,) * len(sizes) if main_grads is None else tuple(main_grads)
    if len(targets) != len(sizes):
        raise ValueError(
            f"main_grads needs {len(sizes)} entries in parameter order (write, retention, "
            f"each read controller, then each RMSNorm weight). Got {len(targets)} entries."
        )
    buffers, modes = [], []
    for i, (size, target) in enumerate(zip(sizes, targets)):
        if target is None or not size:
            buffers.append(saved_write_for_bwd.coefficients.new_empty((size,)) if size else None)
            modes.append(0)
            continue
        try:
            out, dtype = target
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"main_grads[{i}] must be None or a (gradient buffer, parameter dtype) pair."
            ) from exc
        if dtype not in (torch.bfloat16, torch.float32):
            raise ValueError(
                f"main_grads[{i}] must specify a BF16 or FP32 parameter dtype so accumulation "
                f"rounds the gradient as autograd would. Got {dtype}."
            )
        # The reduction writes active entries and leaves controller padding intact.
        width = (
            saved_write_for_bwd.num_streams if i < len(saved_write_for_bwd.controller_sizes) else h
        )
        if (
            not isinstance(out, torch.Tensor)
            or out.device != saved_write_for_bwd.update.device
            or not out.is_contiguous()
            or out.numel() < width
        ):
            raise ValueError(
                f"The main_grad must be contiguous with at least {width} elements on "
                f"{saved_write_for_bwd.update.device} to accumulate this parameter's gradient. "
                f"Got {_describe_tensor(out)} in main_grads[{i}]."
            )
        buffers.append(out)
        modes.append(2 if dtype == torch.bfloat16 else 1)  # BF16 params round before the add.
    return buffers, modes


@torch.no_grad()
def backward(
    saved_write_for_bwd,
    wr_input_residual,
    rmsnorm_output_grads,
    wr_output_residual_grad,
    *,
    columns,
    save_columns,
    grid,
    on_columns_ready,
    main_grads,
    wr_update_grad_formats,
    output_fp8_compact_scales_for_tp,
):
    """Backpropagate through each RMSNorm read and the wide-residual write they share.

    The persistent kernel computes activation gradients and partial sums for the gradients of
    the WR controller logits and RMSNorm weights. The final reductions combine those sums.

    M is the number of token rows, S the number of residual streams, and H the hidden width
    of one stream. M and H must be divisible by 32. Each controller has its own length P >= S.

    saved_write_for_bwd [SavedWrite]: Forward's branch update (or shortcut sum) [M, H],
        FP32 coefficient and derivative table [8 * S], and each reader's RMSNorm weight [H]
        and inverse RMS [M].
    wr_input_residual [Tensor]: Contiguous BF16 or FP32 residual [M, S * H] before the write.
    rmsnorm_output_grads [Sequence[Tensor | tuple[Tensor, Tensor] | None]]: One gradient
        [M, H] per reader. None contributes zero. The last reader can supply two consumer
        gradients of the same dtype and shape [M, H]. The kernel sums them in FP32.
    wr_output_residual_grad [Tensor | None]: Incoming gradient of the updated residual
        [M, S * H], in the residual dtype. None contributes zero.
    columns [Sequence[MXFP8Tensor | None] | None]: Existing columnwise reader activations
        [M, H], or None per reader. None for the sequence means no columns have been prepared.
    save_columns [bool | Sequence[bool]]: Replay the forward read for missing columns.
        A single flag applies to reader zero. A sequence supplies one flag per reader.
    grid [int | str]: "auto" selects the grid. An explicit CTA count must be a positive
        multiple of the number of 256-column tiles spanning H.
    on_columns_ready [Callable | None]: Receives the tuple of columns before the gradient
        kernel launches, so consumers can schedule their weight-gradient GEMMs.
    main_grads [Sequence[tuple[Tensor, dtype] | None] | None]: Optional accumulation targets
        in parameter return order. A (buffer, parameter dtype) pair adds the gradient to the
        buffer after rounding to the parameter dtype. None returns the gradient directly.
    wr_update_grad_formats [Sequence[str] | None]: One "bf16" or "mxfp8" per branch update.
        None selects BF16 for all updates. MXFP8 emits rowwise and columnwise E4M3 operands
        from the BF16-rounded gradient for the producer's dgrad and wgrad GEMMs.
    output_fp8_compact_scales_for_tp [bool]: Use tensor-parallel all-gather order for the
        MXFP8 update-gradient scales. False uses the GEMM layout.

    Returns:
        (gradients, columns). Gradients are ordered by input residual [M, S * H], branch
        updates [M, H], write logits [P], retain logits [P], each reader's logits [P],
        then each RMSNorm weight [H]. A shortcut add shares its gradient between updates
        that request the same format. Absent or directly accumulated parameters return None.
        The columns tuple holds one columnwise MXFP8 activation [M, H] or None per reader.
    """
    wr_output_residual_grad, rmsnorm_output_grads, wr_update_grad_formats = (
        _validate_backward_tensors(
            saved_write_for_bwd,
            wr_input_residual,
            rmsnorm_output_grads,
            wr_output_residual_grad,
            wr_update_grad_formats,
        )
    )
    m, h = saved_write_for_bwd.update.shape
    n, wr_num_streams = len(rmsnorm_output_grads), saved_write_for_bwd.num_streams
    second_consumer_grad = (
        rmsnorm_output_grads[-1][1] if len(rmsnorm_output_grads[-1]) == 2 else None
    )
    ctas_per_group = cdiv(h, 256)
    if grid != "auto" and (type(grid) is not int or grid <= 0 or grid % ctas_per_group):
        raise ValueError(
            f"Width {h} needs {ctas_per_group} thread blocks per group (256 columns per block). "
            f"Pass grid='auto' or a positive grid size divisible by {ctas_per_group}. Got {grid!r}."
        )
    bf16 = wr_input_residual.dtype == torch.bfloat16
    grid, maxnreg, spare = get_backward_knobs(
        m, h, wr_num_streams, n, grid=grid, bf16=bf16, second=second_consumer_grad is not None
    )
    # Each row tile has a 16-word header and one projection word per (reader, row, column tile).
    tiles, block = m // 16, 16 + n * 16 * ctas_per_group
    counter_bound = max(grid, tiles) * block + 16
    if counter_bound >= 2**31:
        raise ValueError(
            f"The backward kernel uses signed 32-bit counters. A grid of {grid} blocks and "
            f"{m} token rows give a counter bound of {counter_bound}, which must be below 2^31."
        )
    routes = (
        (save_columns,) + (False,) * (n - 1)
        if isinstance(save_columns, bool)
        else tuple(save_columns)
    )
    columns = (None,) * n if columns is None else tuple(columns)
    if len(routes) != n or len(columns) != n:
        raise ValueError(
            "Pass one save_columns flag and one columns entry (an existing columnwise MXFP8 "
            f"operand or None) per reader. Got readers={n}, flags={len(routes)}, "
            f"operands={len(columns)}."
        )
    parameters, accumulate = _parameter_grad_buffers(saved_write_for_bwd, main_grads)
    missing = tuple(needed and column is None for needed, column in zip(routes, columns))
    if any(missing):
        from .replay_kernel import replay_interval

        # Replay materializes every missing reader together.
        generated = replay_interval(
            wr_input_residual, (saved_write_for_bwd,), prepare_columns=(missing,)
        )[1][0]
        columns = tuple(old if old is not None else new for old, new in zip(columns, generated))
    if on_columns_ready is not None:
        on_columns_ready(columns)
    has_retention = saved_write_for_bwd.has_retention
    planes = (1 + n + has_retention) * wr_num_streams
    shares = sum(_share_planes.fn(planes + n, k) for k in (0, 1)) * 512  # paired shares' bytes
    stash_shared, tma_store, paired = choose_backward_layout(
        spare, h, n, bf16=bf16, mxfp8="mxfp8" in wr_update_grad_formats, paired_shares=shares
    )
    # A shortcut add sends the same update gradient to both branches, once per requested format.
    wr_coefficients_for_bwd = saved_write_for_bwd.coefficients
    rmsnorm_inv_rms_for_bwd = saved_write_for_bwd.rstd
    rmsnorm_gammas = saved_write_for_bwd.gammas
    empty = wr_coefficients_for_bwd.new_empty
    wr_update_grad_bf16 = (
        empty((m, h), dtype=torch.bfloat16) if "bf16" in wr_update_grad_formats else None
    )
    wr_update_grad_mxfp8 = None
    wr_update_grad_row_data = wr_update_grad_row_scales = None
    wr_update_grad_col_data = wr_update_grad_col_scales = None
    if "mxfp8" in wr_update_grad_formats:
        wr_update_grad_mxfp8 = allocate_operand(
            (m, h),
            wr_input_residual.device,
            columnwise=True,
            compact_scales_for_tp=output_fp8_compact_scales_for_tp,
        )
        wr_update_grad_row_data = wr_update_grad_mxfp8._rowwise_data
        wr_update_grad_row_scales = wr_update_grad_mxfp8._rowwise_scale_inv
        wr_update_grad_col_data = wr_update_grad_mxfp8._columnwise_data
        wr_update_grad_col_scales = wr_update_grad_mxfp8._columnwise_scale_inv
        if m % 128 or h % 128:
            # The kernel writes active scales. TE expects zero in the scale-tile padding.
            wr_update_grad_row_scales.zero_()
            wr_update_grad_col_scales.zero_()
    # An even tile's BF16 gradient waits for the odd tile to quantize their 32-row columns.
    wr_update_grad_stash = (
        empty((grid * 4096,), dtype=torch.bfloat16)
        if wr_update_grad_mxfp8 is not None and not stash_shared
        else None
    )
    wr_input_residual_grad = empty((m, wr_num_streams * h), dtype=wr_input_residual.dtype)
    # Eight partials per controller plane and (row tile, column tile or half).
    partials_per_plane = tiles * cdiv(h, 256 if paired else 128) * 8
    rmsnorm_gamma_grad_partials = tuple(empty((tiles, h)) for _ in range(n))
    wr_controller_grad_partials = empty((planes + n, partials_per_plane))
    wr_controller_grad_chunks = empty((planes + n, cdiv(partials_per_plane, 1024)))

    # One zeroed workspace: the handoff words, then the admission and row-tile counters.
    workspace = empty((tiles * block + 1,), dtype=torch.int64)
    rmsnorm_projection_handoff = workspace[:-1]
    tile_counters = workspace[-1:].view(torch.int32)

    # TMA stages aligned BF16 reader gradients. The global-load path also accepts offset views.
    staged = wr_num_streams < 6 and all(
        g.dtype == torch.bfloat16 and g.data_ptr() % 16 == 0
        for group in rmsnorm_output_grads
        for g in group
    )
    # Reset on every invocation (also under graph replay) so every handoff word starts at tag 0.
    workspace.zero_()
    kernel_grad_format = wr_update_grad_formats[0]
    if kernel_grad_format != wr_update_grad_formats[-1]:
        kernel_grad_format = "both"
    kernel = BACKWARD_KERNELS[n, second_consumer_grad is not None, kernel_grad_format]
    kernel[(grid,)](
        # Forward state and incoming activation gradients.
        wr_coefficients_for_bwd=wr_coefficients_for_bwd,
        rmsnorm_inv_rms_for_bwd=rmsnorm_inv_rms_for_bwd,
        rmsnorm_gammas=rmsnorm_gammas,
        wr_output_residual_grad=wr_output_residual_grad,
        rmsnorm_output_grads=rmsnorm_output_grads,
        # TMA loads. Triton requires each descriptor to be a top-level argument.
        wr_input_residual_desc=_descriptor(wr_input_residual),
        wr_update_desc=_descriptor(saved_write_for_bwd.update),
        wr_output_residual_grad_desc=_descriptor(wr_output_residual_grad),
        rmsnorm_grad0_desc=_descriptor(rmsnorm_output_grads[0][0] if staged else None),
        rmsnorm_grad1_desc=_descriptor(rmsnorm_output_grads[1][0] if staged and n == 2 else None),
        rmsnorm_extra_grad_desc=_descriptor(second_consumer_grad if staged else None),
        # Activation gradients and parameter-gradient partials written by the kernel.
        wr_input_residual_grad=wr_input_residual_grad,
        wr_update_grad_bf16=wr_update_grad_bf16,
        wr_update_grad_row_data=wr_update_grad_row_data,
        wr_update_grad_row_scales=wr_update_grad_row_scales,
        wr_update_grad_col_data=wr_update_grad_col_data,
        wr_update_grad_col_scales=wr_update_grad_col_scales,
        wr_controller_grad_partials=wr_controller_grad_partials,
        rmsnorm_gamma_grad_partials=rmsnorm_gamma_grad_partials,
        # TMA stores when the selected layout uses the shared-memory store ring.
        wr_input_residual_grad_desc=_descriptor(wr_input_residual_grad if tma_store else None),
        wr_update_grad_bf16_desc=_descriptor(wr_update_grad_bf16 if tma_store else None),
        # Scratch shared across tiles or CTAs in this launch.
        wr_update_grad_stash=wr_update_grad_stash,
        rmsnorm_projection_handoff=rmsnorm_projection_handoff,
        tile_counters=tile_counters,
        # Triton launch options.
        maxnreg=maxnreg,
        num_warps=4,
        enable_fp_fusion=True,
        # Kernel constexpr arguments.
        M=m,
        H=h,
        WR_NUM_STREAMS=wr_num_streams,
        HAS_RETENTION=has_retention,
        GRID=grid,
        PAIRED=paired,
        OUTPUT_FP8_COMPACT_SCALES_FOR_TP=output_fp8_compact_scales_for_tp,
    )

    # Per stream, A[r] = sum(previous * dx[r]). B[r] = sum(update * dx[r]) is shared.
    # The primary partials occupy one [streams, chunks] plane per controller.
    primary = wr_controller_grad_chunks[:planes].view(1 + has_retention + n, wr_num_streams, -1)
    a, b = primary[1 + has_retention :].unbind(), wr_controller_grad_chunks[planes:].unbind()
    coefficients = wr_coefficients_for_bwd.view(8, wr_num_streams)
    write, retain = coefficients[0], coefficients[1] if has_retention else None
    betas = coefficients[2 : 2 + n].unbind()
    # Write adds sum(beta * B), retention adds sum(beta * A), read forms t * A + w * B.
    controllers = (
        (primary[0], tuple(zip(b, betas)), None),
        (primary[1], tuple(zip(a, betas)), None),
        *((ar, ((br, write),), retain) for ar, br in zip(a, b)),
    )
    final = [
        (partial, out, 0, 8, 0, None, None, mode)
        for partial, out, mode in zip(rmsnorm_gamma_grad_partials, parameters[-n:], accumulate[-n:])
    ]
    for index, (source, terms, weight) in enumerate(controllers):
        if (out := parameters[index]) is not None:
            final.append(
                (source, out, 1, 1, 0, coefficients[4 + index], (terms, weight), accumulate[index])
            )
    reduce_jobs(
        [(wr_controller_grad_partials, wr_controller_grad_chunks, 1, 1, 1024, None, None, 0)]
    )
    reduce_jobs(final)
    updates_out = (
        wr_update_grad_bf16 if fmt == "bf16" else wr_update_grad_mxfp8
        for fmt in wr_update_grad_formats
    )
    returned = (None if mode else out for out, mode in zip(parameters, accumulate))
    return (wr_input_residual_grad, *updates_out, *returned), columns


# Fence-free cross-CTA handoff (projection partials, next row tile): each value travels in one
# aligned 64-bit word ``value_bits | (row_tile + 1) << 32``, written once per launch (one owning
# group per tile, no reuse) after the host zeroed it. The producer's st.relaxed.gpu.b64 and the
# consumers' strong 64-bit loads are morally strong, so seeing the tag implies seeing its value.
# No other data crosses CTAs, so no fence (no MEMBAR.GPU wait for the tile's dR/du stores) is
# needed. Arrival counts and L2 warm-ups only pace the wait: every thread checks the tag of
# each copy it sums (layouts may replicate words, so a CTA-wide count would see one replica).
# Progress comes from ticket admission (co-resident groups) and eventually visible stores.
#
# Inline PTX: the per-thread poll is what Gluon cannot express. A Gluon wait loop must reduce its
# condition across the CTA, so each check becomes a CTA-wide reduction; with relaxed
# gl.atomic_xchg/atomic_add publishing and such loops, the two-reader backward measured ~7%
# slower. The PTX also stores only from the owning replica (``OWNER_MASK``) with plain relaxed
# stores rather than atomic exchanges.


@g.jit
def _publish_word(pointer, value, tag, OWNER_MASK: gl.constexpr):
    """Store value|tag<<32 (st.relaxed.gpu, morally strong) once, from the threads whose
    (tid & OWNER_MASK) == 0: one replica of each word in the layout."""
    return _volatile_asm(
        """
        {
            .reg .pred owner;
            .reg .u32 tid;
            .reg .b64 word;
            mov.u32 tid,%tid.x;
            and.b32 tid,tid,$4;
            setp.eq.u32 owner,tid,0;
            mov.b64 word,{$2,$3};
            @owner st.relaxed.gpu.global.b64 [$1],word;
            mov.u32 $0,0;
        }
        """,
        "=r,l,r,r,n",
        [pointer, value, tag, OWNER_MASK],
    )


@g.jit
def _arrive_hint(pointer):
    """Count this CTA's publication with one relaxed reduction from thread 0 (no fence)."""
    return _volatile_asm(
        """
        {
            .reg .pred leader;
            .reg .u32 tid;
            mov.u32 tid,%tid.x;
            setp.eq.u32 leader,tid,0;
            @leader red.relaxed.gpu.global.add.u32 [$1],1;
            mov.u32 $0,0;
        }
        """,
        "=r,l",
        [pointer],
    )


@g.jit
def _await_hint(pointer, expected):
    """Spin on relaxed loads until the arrival hint reaches ``expected`` (pacing only; the
    words themselves are verified by ``_verify_word``)."""
    return _volatile_asm(
        """
        {
            .reg .pred ready;
            .reg .u32 count;
        WAIT:
            ld.relaxed.gpu.global.u32 count,[$1];
            setp.ge.u32 ready,count,$2;
            @!ready bra WAIT;
            mov.u32 $0,count;
        }
        """,
        "=r,l,n",
        [pointer, expected],
    )


@g.jit
def _verify_word(word, pointer, tag):
    """Return word once its high half equals tag, each thread re-polling only its own copy
    (no CTA-wide reduction per check)."""
    return gl.inline_asm_elementwise(
        """
        {
            .reg .pred ready;
            .reg .b32 value,seen;
            .reg .b64 word;
            mov.b64 word,$1;
        CHECK:
            mov.b64 {value,seen},word;
            setp.eq.u32 ready,seen,$3;
            @ready bra DONE;
            ld.relaxed.gpu.global.b64 word,[$2];
            bra CHECK;
        DONE:
            mov.b64 $0,word;
        }
        """,
        "=l,l,l,r",
        [word, pointer, tag],
        dtype=gl.int64,
        is_pure=False,
        pack=1,
    )


@g.jit
def _gradient_slice(pointer, tile, start: gl.constexpr, offset, mask):
    if tile is None:
        value = gl.load(pointer + offset, mask, 0).to(gl.float32)
    else:
        value = _widen_bf16(tile.slice(start, 16).load(_GRADIENT_LAYOUT))
    return value


@g.jit
def _load_rmsnorm_output_grad(
    rmsnorm_output_grads,
    reader_grad_tile,
    extra_grad_tile,
    reader: gl.constexpr,
    part: gl.constexpr,
    offset,
    mask,
):
    """Sum the reader's consumer gradients in FP32."""
    grads = rmsnorm_output_grads[reader]
    dy = _gradient_slice(grads[0], reader_grad_tile, reader * 32 + part * 16, offset, mask)
    if len(grads) == 2:
        dy += _gradient_slice(grads[1], extra_grad_tile, part * 16, offset, mask)
    return dy


@g.jit
def _thread_pairs(value):
    """Eight per-thread (128, 2) column pairs of a 16x128 slice, in _controller_partial order."""
    owned = gl.permute(gl.reshape(value, (4, 4, 4, 8, 4)), (2, 1, 3, 0, 4))
    # Per-thread index a*4 + e = (a_hi, a_lo, e_hi, e_lo); e_lo pairs adjacent columns. Peel
    # e_hi, a_lo, then a_hi off the last axis.
    halves = gl.split(gl.permute(gl.reshape(owned, (128, 2, 2, 2, 2)), (0, 4, 1, 2, 3)))
    pairs = ()
    for half in gl.static_range(2):
        quarters = gl.split(halves[half])
        for quarter in gl.static_range(2):
            pairs += gl.split(quarters[quarter])
    return pairs


@g.jit
def _controller_partial(a, b):
    """This thread's share of sum(a * b) over a 16x128 slice: its products accumulated as one
    packed FMA chain, then its pair summed; _store_partial reduces the shares into eight fixed
    lane-group controller partials (stores are deferred to the end of each stream)."""
    pa = _thread_pairs(a)
    pb = _thread_pairs(b)
    acc = _mul2(pa[0], pb[0])
    for k in gl.static_range(1, 8):
        acc = _fma2(pa[k], pb[k], acc)
    return gl.sum(acc, 1)


@g.jit
def _store_partial(destination, partial, valid):
    """Reduce _controller_partial shares into eight lane-group partials and store them."""
    total = gl.sum(gl.reshape(partial, (8, 16)), 1)
    gl.store(destination + gl.arange(0, 8, layout=total.type.layout), total, valid)


@triton.constexpr_function
def _share_planes(planes, buffer):
    """Planes in buffer 0 or 1 of a pair's controller shares (512 B per plane): two power-of-two
    buffers, the first the largest power of two below ``planes + 1``."""
    first = 1 << (planes.bit_length() - 1)  # integer-only: cheap as a host call (``.fn``)
    return first if buffer == 0 else 1 << max(planes - first - 1, 0).bit_length()


@g.jit
def _defer(queued, a, b, PLANE: gl.constexpr, at, PART: gl.constexpr):
    """Queue this thread's share of sum(a * b) for controller plane PLANE, stored at
    ``row + PLANE * stride`` for ``at = (row, stride, valid[, shares])``. With ``shares``,
    paired halves leave half zero's share in slot PLANE and queue the pair's sum from half one
    (``valid`` zeroes a half past H)."""
    share = _controller_partial(a, b)
    destination = at[0] + PLANE * at[1]
    if len(at) == 3:
        queued += ((destination, share),)
    else:
        share = gl.where(at[2], share, 0)
        FIRST: gl.constexpr = at[3][0].shape[0] // 128
        if PLANE < FIRST:
            slot = at[3][0].slice(PLANE * 128, 128)
        else:
            slot = at[3][1].slice((PLANE - FIRST) * 128, 128)
        if PART == 0:
            slot.store(share)
        else:
            queued += ((destination, slot.load(share.type.layout) + share),)
    return queued


@g.jit
def _pick(cs, scalars, INDEX: gl.constexpr):
    """Coefficient INDEX: a uniform scalar when loaded once (one reader), else the shared table."""
    return scalars[INDEX] if len(scalars) else _coefficient(cs, INDEX)


@g.jit
def _partial_offset(reader, rr, cc, NT: gl.constexpr):
    TILE: gl.constexpr = min(16, NT & -NT)
    return reader * 16 * NT + (cc // TILE * 16 + rr) * TILE + cc % TILE


@g.jit
def _prefetch_warp_rows(base, rows, ROW: gl.constexpr, STRIDE: gl.constexpr, BYTES: gl.constexpr):
    """Warm BYTES in L2 at ``base + (warp * 4 + ROW) * STRIDE`` from lane 0 of each of the four
    warps when that tile row is below ``rows`` (a hint). The address is uniform within a warp,
    so the bulk prefetch stays one instruction (per-thread addresses make the compiler loop).

    Inline PTX: Gluon has no bulk L2 prefetch (``cp.async.bulk.prefetch.L2``). Warming the next
    claimed tile measured 4-13% of the backward (e.g. hidden 10240: 512 -> 580 us without it).
    """
    return _volatile_asm(
        """
        {
            .reg .pred p, q;
            .reg .u32 tid, lane, row;
            .reg .u64 offset, address;
            mov.u32 tid,%tid.x;
            and.b32 lane,tid,31;
            shr.u32 row,tid,5;
            mad.lo.u32 row,row,4,$3;
            setp.lt.u32 q,row,$2;
            setp.eq.and.u32 p,lane,0,q;
            mul.wide.u32 offset,row,$4;
            add.s64 address,$1,offset;
            @p cp.async.bulk.prefetch.L2.global [address],$5;
            mov.u32 $0,0;
        }
        """,
        "=r,l,r,n,n,n",
        [base, rows, ROW, STRIDE, BYTES],
    )


@g.jit
def _prefetch(
    wr_output_residual_grad, rp, cp, M: gl.constexpr, H: gl.constexpr, WR_NUM_STREAMS: gl.constexpr
):
    """Warm this tile's carry rows (every stream's 256 columns) in L2: each warp four rows (a
    width's partial last column tile gets no hint)."""
    ELEMENT: gl.constexpr = wr_output_residual_grad.dtype.element_ty.primitive_bitwidth // 8
    cc = cp * 256
    rows = gl.minimum(M - rp * 16, 16)
    if H % 256:
        rows = gl.where(cc + 256 <= H, rows, 0)
    for stream in gl.static_range(WR_NUM_STREAMS):
        base = wr_output_residual_grad + rp * 16 * (WR_NUM_STREAMS * H) + stream * H + cc
        for r in gl.static_range(4):
            _prefetch_warp_rows(base, rows, r, WR_NUM_STREAMS * H * ELEMENT, 256 * ELEMENT)


@g.jit
def _in_range(rows, cols, M: gl.constexpr, H: gl.constexpr):
    """The slice elements inside the [M, H] tensor."""
    mask = rows < M
    if H % 256:
        mask &= cols < H
    return mask


@g.jit
def _load_carry_zero(
    wr_output_residual_grad,
    rows,
    cols,
    M: gl.constexpr,
    H: gl.constexpr,
    WR_NUM_STREAMS: gl.constexpr,
    MASKED: gl.constexpr,
):
    """Carry stream zero of a slice, from global memory (later streams arrive by TMA)."""
    pointer = wr_output_residual_grad + rows * (WR_NUM_STREAMS * H) + cols
    if MASKED:
        return _widen_bf16(gl.load(pointer, _in_range(rows, cols, M, H), 0))
    return _widen_bf16(gl.load(pointer))


@g.jit
def _tma_store(DESC, slot, value, row, column):
    """Store one 16x128 slice through a ring slot and a TMA bulk store (rows past M clip)."""
    slot.store(value)
    fence_async_shared()
    # The issuer's earlier bulk stores have read their slots (the other ring slot, written
    # next, among them) before the barrier releases any thread to write it.
    tma.store_wait(0)
    gl.barrier()
    tma.async_copy_shared_to_global(DESC, [row, column], slot)


@g.jit
def _emit_update_mxfp8(
    row_data,
    row_scales,
    col_data,
    col_scales,
    stash,
    du,
    row_tile,
    column,
    PART: gl.constexpr,
    SHARED: gl.constexpr,
    M: gl.constexpr,
    H: gl.constexpr,
    OUTPUT_FP8_COMPACT_SCALES_FOR_TP: gl.constexpr,
):
    """Quantize a 16x128 du slice (its BF16 rounding, as TE quantizes the BF16 gradient; column
    half PART, first column ``column``) to MXFP8. Rowwise 1x32 blocks now;
    columnwise 32x1 blocks span a row-tile pair, so an even tile stashes its BF16 slice (shared
    memory, or a per-CTA global slot each thread rereads itself) and the odd tile quantizes both.
    Row tiles are 16 aligned rows and slices 128 aligned columns, so every scale index
    (kernel_utils._swizzled_scale_index) splits into a per-tile scalar plus a per-thread constant.
    """
    L: gl.constexpr = du.type.layout
    EVEN: gl.constexpr = H % 256 == 0  # every slice column inside H (rows always are)
    r = gl.arange(0, 16, layout=gl.constexpr(SliceLayout(1, L)))[:, None]
    cc = gl.arange(0, 128, layout=gl.constexpr(SliceLayout(0, L)))
    c = cc[None, :]
    mask = (c + column < H) if not EVEN else None
    local = r * H + c
    base = row_tile * 16 * H + column
    y = _widen_bf16(_round_bf16(du))
    # Rowwise: a warp holds each 32-column block of four rows.
    blocks = gl.reshape(y, (16, 4, 32))
    exponent, bits = _e8m0_scale(gl.max(gl.abs(blocks), 2))
    blocks, block_scale = gl.broadcast(blocks, gl.expand_dims(bits.to(gl.float32, bitcast=True), 2))
    q = gl.reshape(
        _mul2(blocks, block_scale).to(gl.float8e4nv).to(gl.uint8, bitcast=True), (16, 128)
    )
    gl.store(row_data + base + local, gl.convert_layout(q, L), mask)
    SL: gl.constexpr = exponent.type.layout
    br = gl.arange(0, 16, layout=gl.constexpr(SliceLayout(1, SL)))[:, None]
    bb = gl.arange(0, 4, layout=gl.constexpr(SliceLayout(0, SL)))[None, :]
    # Scale index of row row_tile * 16 + br, block column // 32 + bb.
    if OUTPUT_FP8_COMPACT_SCALES_FOR_TP:
        row_offset = (row_tile * 16 + br) * (gl.cdiv(H, 128) * 4) + column // 32 + bb
    else:
        row_scale = (row_tile // 8 * gl.cdiv(H, 128) + column // 128) * 512
        row_scale += row_tile % 2 * 256 + row_tile % 8 // 2 * 4
        row_offset = row_scale + (br * 16 + bb)
    gl.store(
        row_scales + row_offset, exponent.to(gl.uint8), (column + bb * 32 < H) if not EVEN else None
    )
    # Columnwise: the pair's 32 rows of each column share one scale.
    if row_tile % 2 == 0:
        if SHARED:
            stash.slice(PART * 16, 16).store(y.to(gl.bfloat16))
        else:
            gl.store(stash + PART * 2048 + r * 128 + c, y.to(gl.bfloat16))
    else:
        if SHARED:
            first = _widen_bf16(stash.slice(PART * 16, 16).load(L))
        else:
            first = _widen_bf16(gl.load(stash + PART * 2048 + r * 128 + c))
        amax = gl.max(gl.maximum(gl.abs(first), gl.abs(y)), 0)  # one cross-lane reduction
        column_exponent, column_bits = _e8m0_scale(amax)
        first, column_scale = gl.broadcast(first, column_bits.to(gl.float32, bitcast=True)[None, :])
        for k in gl.static_range(2):
            value = first if k == 0 else y
            quantized = _mul2(value, column_scale).to(gl.float8e4nv).to(gl.uint8, bitcast=True)
            gl.store(col_data + base - (1 - k) * 16 * H + local, quantized, mask)
        # Scale index of column column + cc, block row_tile // 2.
        pair = row_tile // 2
        if OUTPUT_FP8_COMPACT_SCALES_FOR_TP:
            col_offset = pair * (gl.cdiv(H, 128) * 128) + column + cc
        else:
            col_scale = (column // 128 * gl.cdiv(M, 128) + pair // 4) * 512 + pair % 4
            col_offset = col_scale + (cc % 32 * 16 + cc // 32 * 4)
        gl.store(
            col_scales + col_offset,
            column_exponent.to(gl.uint8),
            (column + cc < H) if not EVEN else None,
        )


@g.jit
def _sync():
    """Order every thread's shared-memory reads before the TMA copies issued next."""
    gl.barrier()
    fence_async_shared()


@triton.constexpr_function
def _half_bytes(tile_types):
    """Bytes expected at a column half's TMA barrier across all copy descriptors."""
    return sum(
        tile.shape[0] // 2 * tile.shape[1] * tile.element_ty.primitive_bitwidth // 8
        for tile in tile_types
    )


@g.jit
def _copy_tiles(plan, row_tile, barrier, part: gl.constexpr):
    """Copy column half ``part`` of each planned slice into its rows of the [32, 128] tile."""
    for i in gl.static_range(len(plan)):
        descriptor, tile, column = plan[i]
        tile = tile.slice(part * 16, 16)
        _tma_load(descriptor, [row_tile * 16, column + part * 128], barrier, tile)


@g.jit
def _copy_carry(load, row, part: gl.constexpr):
    copy, barrier = load
    mbarrier.expect(barrier, 16 * 128 * copy[0].dtype.primitive_bitwidth // 8)
    _copy_tiles((copy,), row, barrier, part)


@g.jit
def _refill(carries, next_inputs, tile, part: gl.constexpr):
    """After a slice's last use, load the current carry and/or the next row's inputs.
    Each carry has a private barrier. All next-row inputs share the column half's barrier.
    """
    row, next_row, has_next, next_barrier = tile
    if len(carries) or (len(next_inputs) and has_next):
        _sync()
        for i in gl.static_range(len(carries)):
            _copy_carry(carries[i], row, part)
        if len(next_inputs) and has_next:
            _copy_tiles(next_inputs, next_row, next_barrier, part)


@g.jit
def _load_residual(residuals, cols, part, stream: gl.constexpr, h: gl.constexpr):
    # A BF16 residual is widened exactly; every product and sum below runs in FP32.
    value = _widen_bf16(residuals[stream].slice(part * 16, 16).load(_GRADIENT_LAYOUT))
    if h % 256:
        value = gl.where(cols < h, value, 0)
    return value


def _backward_body(
    wr_coefficients_for_bwd,
    rmsnorm_inv_rms_for_bwd,
    rmsnorm_gammas,
    wr_output_residual_grad,
    rmsnorm_output_grads,
    wr_input_residual_desc,
    wr_update_desc,
    wr_output_residual_grad_desc,
    rmsnorm_grad0_desc,
    rmsnorm_grad1_desc,
    rmsnorm_extra_grad_desc,
    wr_input_residual_grad,
    wr_update_grad_bf16,
    wr_update_grad_row_data,
    wr_update_grad_row_scales,
    wr_update_grad_col_data,
    wr_update_grad_col_scales,
    wr_controller_grad_partials,
    rmsnorm_gamma_grad_partials,
    wr_input_residual_grad_desc,
    wr_update_grad_bf16_desc,
    wr_update_grad_stash,
    rmsnorm_projection_handoff,
    tile_counters,
    M: gl.constexpr,
    H: gl.constexpr,
    WR_NUM_STREAMS: gl.constexpr,
    HAS_RETENTION: gl.constexpr,
    GRID: gl.constexpr,
    PAIRED: gl.constexpr,
    OUTPUT_FP8_COMPACT_SCALES_FOR_TP: gl.constexpr,
):
    """Compute the residual and branch-update gradients for a 16-row tile.

    Each CTA owns 256 hidden features. The CTAs spanning a row combine their partial sums
    to differentiate each reader's RMSNorm across H. The saved WR coefficients distribute
    those gradients, together with the incoming residual gradient, to the streams and the
    branch update. Each CTA also writes partial controller-logit and RMSNorm weight gradients.

    Resident CTAs take tickets to form complete groups before claiming more tiles. TMA
    prefetches reuse consumed slices of shared memory. PAIRED combines controller partials
    across the two 128-column halves. MXFP8 column scales span two successive 16-row tiles.
    """
    NUM_READERS: gl.constexpr = len(rmsnorm_output_grads)
    TWO_READERS: gl.constexpr = NUM_READERS == 2
    CTAS_PER_GROUP: gl.constexpr = gl.cdiv(H, 256)
    L: gl.constexpr = _GRADIENT_LAYOUT
    residuals = ()
    for stream in gl.static_range(WR_NUM_STREAMS):
        residuals += (
            gl.allocate_shared_memory(
                wr_input_residual_desc.dtype, [32, 128], wr_input_residual_desc.layout
            ),
        )
    # Staged unscaled BF16 dy; six streams skip it to keep two-CTA residency.
    STAGE_READER_GRADS: gl.constexpr = rmsnorm_grad0_desc is not None
    STAGE_EXTRA_GRAD: gl.constexpr = rmsnorm_extra_grad_desc is not None
    reader_grad_tile = None
    if STAGE_READER_GRADS:
        reader_grad_tile = gl.allocate_shared_memory(
            rmsnorm_grad0_desc.dtype, [NUM_READERS * 32, 128], rmsnorm_grad0_desc.layout
        )
    extra_grad_tile = None  # the last reader's second consumer gradient
    if STAGE_EXTRA_GRAD:
        extra_grad_tile = gl.allocate_shared_memory(
            rmsnorm_extra_grad_desc.dtype, [32, 128], rmsnorm_extra_grad_desc.layout
        )
    update_shared = gl.allocate_shared_memory(
        wr_update_desc.dtype, [32, 128], wr_update_desc.layout
    )
    # Two readers' dR and any BF16 du leave through a two-slot ring, RING stores per column half
    # (every tile issues an even count, so consecutive stores alternate slots).
    TMA_STORE: gl.constexpr = wr_input_residual_grad_desc is not None
    RING: gl.constexpr = (
        WR_NUM_STREAMS + 1 if wr_update_grad_bf16_desc is not None else WR_NUM_STREAMS
    )
    out_shared = None
    if TMA_STORE:
        out_shared = gl.allocate_shared_memory(
            wr_input_residual_grad_desc.dtype, [32, 128], wr_input_residual_grad_desc.layout
        )

    # One column half of a tile's TMA copies: every predecessor stream, the staged BF16 dys, U.
    copy_deps = (
        ((reader_grad_tile,) if STAGE_READER_GRADS else ())
        + ((extra_grad_tile,) if STAGE_EXTRA_GRAD else ())
        + (update_shared,)
    )
    copy_deps += residuals
    HALF_BYTES: gl.constexpr = _half_bytes(copy_deps.type)
    # Carry s > 0 lands on barrier s - 1; the last two complete each half's copy phase.
    storage = gl.allocate_shared_memory(
        gl.int64, [WR_NUM_STREAMS + 1, 1], mbarrier.MBarrierLayout()
    )
    barriers = ()
    for index in gl.static_range(WR_NUM_STREAMS + 1):
        mbarrier.init(storage.index(index), count=1)
        barriers += (storage.index(index),)
    gl.barrier()  # every init before any shared write
    copy_barrier = barriers[WR_NUM_STREAMS - 1]
    copy_barriers = (copy_barrier, barriers[WR_NUM_STREAMS])
    LINEAR_SHARED: gl.constexpr = SwizzledSharedLayout(1, 1, 1, [0])
    # Shared projection storage avoids register spills.
    local_projection = gl.allocate_shared_memory(gl.float32, [NUM_READERS, 16], LINEAR_SHARED)

    GROUPS: gl.constexpr = GRID // CTAS_PER_GROUP
    TOTAL_TILES: gl.constexpr = gl.cdiv(M, 16)
    cta_ticket_counter = tile_counters
    row_tile_counter = cta_ticket_counter + 1
    BLOCK: gl.constexpr = 16 + NUM_READERS * 16 * CTAS_PER_GROUP
    # Tickets are taken only once resident.
    bid = gl.atomic_add(cta_ticket_counter, 1, sem="relaxed")
    column_tile, group = bid % CTAS_PER_GROUP, bid // CTAS_PER_GROUP

    rr0 = gl.arange(0, 16, layout=_ROWS)
    cc = column_tile * 256 + gl.arange(0, 128, layout=_COLUMNS)
    residual_copies, reader_copies = (), ()
    for stream in gl.static_range(WR_NUM_STREAMS):
        residual_copies += (
            (wr_input_residual_desc, residuals[stream], stream * H + column_tile * 256),
        )
    if STAGE_READER_GRADS:
        for reader in gl.static_range(NUM_READERS):
            reader_copies += (
                (
                    (rmsnorm_grad0_desc, rmsnorm_grad1_desc)[reader],
                    reader_grad_tile.slice(reader * 32, 32),
                    column_tile * 256,
                ),
            )
        if STAGE_EXTRA_GRAD:
            reader_copies += ((rmsnorm_extra_grad_desc, extra_grad_tile, column_tile * 256),)
    reader_copies += ((wr_update_desc, update_shared, column_tile * 256),)
    # One reader with a BF16 residual lands carries s > 0 in the dy and U slices, free once a
    # column half's gradient phase holds dy and U, so they are requested a whole half early.
    EARLY_CARRY: gl.constexpr = (
        not TWO_READERS
        and WR_NUM_STREAMS <= 3
        and STAGE_READER_GRADS
        and wr_input_residual_desc.dtype == gl.bfloat16
        and wr_update_desc.dtype == gl.bfloat16
    )
    carry_loads = ()
    for s in gl.static_range(WR_NUM_STREAMS - 1):
        target = reader_copies[s][1] if EARLY_CARRY else residuals[s]
        copy = (wr_output_residual_grad_desc, target, (s + 1) * H + column_tile * 256)
        carry_loads += ((copy, barriers[s]),)
    rmsnorm_gamma_tile = gl.allocate_shared_memory(gl.float32, [NUM_READERS * 256], LINEAR_SHARED)
    # Half zero's controller shares, one word per thread and plane (write, retention and read
    # per stream, then raw b); only the owning thread touches a word.
    # Two power-of-two buffers cover the planes (10 = 8 + 2 for three streams with retention).
    shares = None
    if PAIRED:
        PLANES: gl.constexpr = (2 + HAS_RETENTION) * WR_NUM_STREAMS + 1
        shares = (
            gl.allocate_shared_memory(gl.float32, [_share_planes(PLANES, 0) * 128], LINEAR_SHARED),
            gl.allocate_shared_memory(gl.float32, [_share_planes(PLANES, 1) * 128], LINEAR_SHARED),
        )
    gamma_cc = column_tile * 256 + gl.arange(0, 256, layout=_COLUMNS)
    for reader in gl.static_range(NUM_READERS):
        saved_gamma = gl.load(rmsnorm_gammas[reader] + gamma_cc, gamma_cc < H, 0)
        rmsnorm_gamma_tile.slice(reader * 256, 256).store(saved_gamma.to(gl.float32))
    # One reader keeps the launch's coefficients as uniform scalars, loaded once (identical
    # FP32 values); two readers have no registers to spare and read a shared table.
    coefficient, cs = (), None
    if TWO_READERS:
        COEFFICIENTS: gl.constexpr = triton.next_power_of_2(4 * WR_NUM_STREAMS)
        cs = gl.allocate_shared_memory(gl.float32, [COEFFICIENTS], LINEAR_SHARED)
        ci = gl.arange(0, COEFFICIENTS, layout=gl.constexpr(BlockedLayout([1], [32], [4], [0])))
        cs.store(gl.load(wr_coefficients_for_bwd + ci, ci < 4 * WR_NUM_STREAMS, 0))
    else:
        for i in gl.static_range(4 * WR_NUM_STREAMS):
            coefficient += (gl.load(wr_coefficients_for_bwd + i),)
    # MXFP8 du's 32-row column blocks: a group takes row tiles in pairs (even, then odd).
    TILE_PAIRS: gl.constexpr = wr_update_grad_row_data is not None
    STASH_SHARED: gl.constexpr = TILE_PAIRS and wr_update_grad_stash is None
    stash = None
    if STASH_SHARED:
        BF16_SHARED: gl.constexpr = gl.NVMMASharedLayout(64, 16, 2)
        stash = gl.allocate_shared_memory(gl.bfloat16, [32, 128], BF16_SHARED)
    row_tile = group * 2 if TILE_PAIRS else group
    iteration = 0

    # Bootstrap only active groups; gradient slices prefetch subsequent inputs.
    if row_tile < TOTAL_TILES:
        gl.barrier()
        mbarrier.expect(copy_barriers[0], HALF_BYTES)
        mbarrier.expect(copy_barriers[1], HALF_BYTES)
        for part in gl.static_range(2):
            _copy_tiles(residual_copies + reader_copies, row_tile, copy_barriers[part], part)

    # Each iteration completes 16 rows in two 16x128 column halves.
    while tl.condition(row_tile < TOTAL_TILES, disable_licm=True):
        tag = row_tile + 1
        handoff = rmsnorm_projection_handoff + row_tile * BLOCK
        arrival_hint = handoff  # int32 counter in the low half of header word 0.
        next_tile_word = handoff + 1
        projection_words = handoff + 16
        rr = row_tile * 16 + rr0

        # The group leader claims the next row tile, publishes it in this tile's word and
        # warms the claimed tile's block in L2 (its zeroed lines are long evicted by now).
        if column_tile == 0:
            if TILE_PAIRS:
                claimed = row_tile + 1
                if row_tile % 2:
                    claimed = (GROUPS + gl.atomic_add(row_tile_counter, 1, sem="relaxed")) * 2
            else:
                claimed = GROUPS + gl.atomic_add(row_tile_counter, 1, sem="relaxed")
            _publish_word(next_tile_word, claimed, tag, 127)
            block = rmsnorm_projection_handoff + claimed * BLOCK
            _prefetch_warp_rows(block, (claimed < TOTAL_TILES).to(gl.int32), 0, 0, BLOCK * 8)

        # Wait for column half zero only; half one is awaited inside the reader phase.
        mbarrier.wait(copy_barrier, iteration & 1, deps=copy_deps)
        _sync()

        # Reader phase: x = sum_s beta t R_s + q u, z = r x, p = sum(dy gamma z) / H per reader.
        reader_inv_rms = ()
        for reader in gl.static_range(NUM_READERS):
            reader_inv_rms += (gl.load(rmsnorm_inv_rms_for_bwd[reader] + rr, rr < M, 0),)
        alphas, mixes = ((),) * NUM_READERS, (0.0,) * NUM_READERS
        for s in gl.static_range(WR_NUM_STREAMS):
            retain = _pick(cs, coefficient, WR_NUM_STREAMS + s) if HAS_RETENTION else 1.0
            write = _pick(cs, coefficient, s)
            new_alphas, new_mixes = (), ()
            for reader in gl.static_range(NUM_READERS):
                beta = _pick(cs, coefficient, (2 + reader) * WR_NUM_STREAMS + s)
                new_alphas += (alphas[reader] + (beta * retain,),)
                new_mixes += (gl.fma(beta, write, mixes[reader]),)
            alphas, mixes = new_alphas, new_mixes
        projections = (gl.full((16, 128), 0, gl.float32, L),) * NUM_READERS
        for part in gl.static_range(2):
            if part == 1:
                mbarrier.wait(copy_barriers[1], iteration & 1, deps=copy_deps)
            cols = (cc + part * 128)[None, :]
            mask = _in_range(rr[:, None], cols, M, H)
            u = _widen_bf16(update_shared.slice(part * 16, 16).load(L))
            xs = (gl.full((16, 128), 0, gl.float32, L),) * NUM_READERS
            for s in gl.static_range(WR_NUM_STREAMS):
                rv = _load_residual(residuals, cols, part, s, H)
                new_xs = ()
                for reader in gl.static_range(NUM_READERS):
                    new_xs += (_fma2(alphas[reader][s], rv, xs[reader]),)
                xs = new_xs
            new_projections = ()
            for reader in gl.static_range(NUM_READERS):
                z = _mul2(_fma2(mixes[reader], u, xs[reader]), reader_inv_rms[reader][:, None])
                dy = _load_rmsnorm_output_grad(
                    rmsnorm_output_grads,
                    reader_grad_tile,
                    extra_grad_tile,
                    reader,
                    part,
                    rr[:, None] * H + cols,
                    mask,
                )
                gamma = rmsnorm_gamma_tile.slice(reader * 256 + part * 128, 128).load(_COLUMNS)
                new_projections += (_fma2(_mul2(dy, gamma[None, :]), z, projections[reader]),)
                # Gamma partials: sum over this tile's 16 rows of dy * z.
                gamma_partials = (
                    rmsnorm_gamma_grad_partials[reader] + row_tile * H + cc + part * 128
                )
                gl.store(
                    gamma_partials, gl.sum(dy * z, 0), (row_tile * 16 < M) & (cc + part * 128 < H)
                )
            projections = new_projections
        # Publish this CTA's projection partials. In SliceLayout(1, L) each row sum is
        # replicated over tid bits 0-2 and 5-6; replica zero publishes.
        for reader in gl.static_range(NUM_READERS):
            _publish_word(
                projection_words + _partial_offset(reader, rr0, column_tile, CTAS_PER_GROUP),
                (gl.sum(projections[reader], 1) / H).to(gl.int32, bitcast=True),
                tag,
                7 | (3 << 5),
            )

        gl.barrier()
        _arrive_hint(arrival_hint)
        _prefetch(wr_output_residual_grad, row_tile, column_tile, M, H, WR_NUM_STREAMS)
        # Finish the projection: sum the width participants' partials.
        PL: gl.constexpr = BlockedLayout([1, 2], [4, 8], [4, 1], [1, 0])
        PROJECTION_COLS: gl.constexpr = triton.next_power_of_2(CTAS_PER_GROUP)
        pcc = gl.arange(0, PROJECTION_COLS, layout=gl.constexpr(SliceLayout(0, PL)))
        prr = gl.arange(0, 16, layout=gl.constexpr(SliceLayout(1, PL)))
        partial_valid = (prr[:, None] >= 0) & (pcc[None, :] < CTAS_PER_GROUP)
        # Padding columns read the zero word, expect tag 0 and contribute +0.
        partial_tag = gl.where(partial_valid, tag, 0)
        _await_hint(arrival_hint, CTAS_PER_GROUP)
        # ld.volatile is relaxed.sys: morally strong with the producers' stores.
        next_word = gl.load(next_tile_word, volatile=True)
        words0 = projection_words + _partial_offset(0, prr[:, None], pcc[None, :], CTAS_PER_GROUP)
        words1 = words0 + 16 * CTAS_PER_GROUP  # Second reader's words follow the first's.
        w0 = gl.load(words0, partial_valid, 0, volatile=True)
        w1 = gl.load(words1, partial_valid, 0, volatile=True) if TWO_READERS else w0
        next_rp = _verify_word(next_word, next_tile_word, tag).to(gl.int32)
        # Each thread verifies its own copies (the layout may replicate words across threads).
        w0 = _verify_word(w0, words0, partial_tag)
        w1 = _verify_word(w1, words1, partial_tag) if TWO_READERS else w0
        for reader in gl.static_range(NUM_READERS):
            partial = (w1 if reader else w0).to(gl.int32).to(gl.float32, bitcast=True)
            local_projection.index(reader).store(gl.sum(partial, 1))
        gl.barrier()

        if next_rp < TOTAL_TILES:
            # Arm the whole next tile now (each column half receives every predecessor stream
            # plus its dy/U slice, HALF_BYTES); gradient slices issue it as buffers free up.
            mbarrier.expect(copy_barriers[0], HALF_BYTES)
            mbarrier.expect(copy_barriers[1], HALF_BYTES)

        # Gradient phase: dx = r * (dz - z * p); per stream dR = t * dR + sum alpha * dx and du.
        # Two readers start transfers first; one reader releases each slice after its
        # controller reductions.
        OUTPUT_CACHE: gl.constexpr = ".cs" if not TWO_READERS else ""
        HELD: gl.constexpr = min(
            2, WR_NUM_STREAMS
        )  # predecessor slices read before the first barrier
        # Two readers skip the carry mask when every scheduled element is in range.
        MASKED: gl.constexpr = not TWO_READERS or H % 256 != 0
        prefetch_active = next_rp < TOTAL_TILES
        COLUMN_SLOTS: gl.constexpr = gl.cdiv(H, 256) if PAIRED else gl.cdiv(H, 128)
        stride = gl.cdiv(M, 16) * COLUMN_SLOTS * 8  # between controller partial planes
        # Planes: write and retention per stream, each reader's read per stream, then raw b.
        READ_PLANE: gl.constexpr = (1 + HAS_RETENTION) * WR_NUM_STREAMS
        U_PLANE: gl.constexpr = (1 + HAS_RETENTION + NUM_READERS) * WR_NUM_STREAMS
        for part in gl.static_range(2):
            cols = (cc + part * 128)[None, :]
            rows = rr[:, None]
            mask = _in_range(rows, cols, M, H)
            offset = rows * H + cols
            column_slot = column_tile if PAIRED else column_tile * 2 + part
            controller_row = (
                wr_controller_grad_partials + (row_tile * COLUMN_SLOTS + column_slot) * 8
            )
            valid = (row_tile * 16 < M) & (column_tile * 2 + part < gl.cdiv(H, 128))
            # Half one's paired store also covers a half zero whose half one lies past H.
            store_valid = (row_tile * 16 < M) if PAIRED else valid
            at = (controller_row, stride, valid if H % 256 else True)
            at += (shares,) if PAIRED else ()
            refill = (row_tile, next_rp, prefetch_active, copy_barriers[part])
            # One dR row pointer per slice; stream offsets become store immediates.
            residual_grad_rows = wr_input_residual_grad + (rows * (WR_NUM_STREAMS * H) + cols)

            joint_coefficients = ()
            for i in gl.static_range(4 * WR_NUM_STREAMS):
                joint_coefficients += (_pick(cs, coefficient, i),)

            queued = ()
            u = _widen_bf16(update_shared.slice(part * 16, 16).load(L))
            incoming_zero = _load_carry_zero(
                wr_output_residual_grad, rows, cols, M, H, WR_NUM_STREAMS, MASKED
            )
            dxs = ()
            update_mixes = ()
            for reader in gl.static_range(NUM_READERS):
                dy = _load_rmsnorm_output_grad(
                    rmsnorm_output_grads,
                    reader_grad_tile,
                    extra_grad_tile,
                    reader,
                    part,
                    offset,
                    mask,
                )
                gamma = rmsnorm_gamma_tile.slice(reader * 256 + part * 128, 128).load(_COLUMNS)[
                    None, :
                ]
                p = gl.gather(local_projection.index(reader).load(_ROWS), rr0, 0)[:, None]
                r = gl.gather(reader_inv_rms[reader], rr0, 0)[:, None]
                # Packed multiplies round every product exactly like scalar ones.
                dz = _mul2(dy, gamma)
                x = gl.full((16, 128), 0, gl.float32, L)
                update_mix = 0.0
                for s in gl.static_range(WR_NUM_STREAMS):
                    R_prev = _load_residual(residuals, cols, part, s, H)
                    beta = joint_coefficients[(2 + reader) * WR_NUM_STREAMS + s]
                    retain = joint_coefficients[WR_NUM_STREAMS + s] if HAS_RETENTION else 1.0
                    x = _fma2(beta * retain, R_prev, x)
                    update_mix = gl.fma(beta, joint_coefficients[s], update_mix)
                x = _fma2(update_mix, u, x)
                dxs += (_mul2(_fma2(_mul2(x, -r), p, dz), r),)
                update_mixes += (update_mix,)

            if EARLY_CARRY:
                _refill(carry_loads, (), refill, part)
            if not TWO_READERS:
                for reader in gl.static_range(NUM_READERS):
                    queued = _defer(queued, u, dxs[reader], U_PLANE + reader, at, part)
            du = gl.full((16, 128), 0, gl.float32, L)

            if TWO_READERS:
                # Held slices stay in registers, so their refills and the next dy/U start now.
                held = ()
                for first in gl.static_range(HELD):
                    held += (_load_residual(residuals, cols, part, first, H),)
                released = residual_copies[-1:] if HELD == WR_NUM_STREAMS else ()
                _refill(carry_loads[:HELD], released + reader_copies, refill, part)

            for s in gl.static_range(WR_NUM_STREAMS):
                if TWO_READERS and s < HELD:
                    R_prev_s = held[s]
                else:
                    R_prev_s = _load_residual(residuals, cols, part, s, H)
                # Stream s's own release: before its controller reductions for two readers past
                # HELD, after them for one reader.
                carry = carry_loads[s : s + 1]
                last_slice = residual_copies[s : s + 1] if s + 1 == WR_NUM_STREAMS else ()
                if TWO_READERS and s >= HELD:
                    _refill(carry, last_slice, refill, part)
                w = joint_coefficients[s]
                t = joint_coefficients[WR_NUM_STREAMS + s] if HAS_RETENTION else 1.0
                if TWO_READERS and s == 0:
                    for reader in gl.static_range(NUM_READERS):
                        queued = _defer(queued, u, dxs[reader], U_PLANE + reader, at, part)
                # Raw a[r, s] = sum(Rprev_s * dx_r); the final reduction forms t * a + w * b.
                for reader in gl.static_range(NUM_READERS):
                    queued = _defer(
                        queued,
                        R_prev_s,
                        dxs[reader],
                        READ_PLANE + reader * WR_NUM_STREAMS + s,
                        at,
                        part,
                    )
                if EARLY_CARRY and prefetch_active:
                    # Slice s goes straight to the next tile; so does the dy/U slice whose
                    # carry the previous stream consumed.
                    _sync()
                    _copy_tiles((residual_copies[s],), next_rp, copy_barriers[part], part)
                    if s > 1:
                        _copy_tiles((reader_copies[s - 2],), next_rp, copy_barriers[part], part)
                if (
                    not TWO_READERS
                    and not EARLY_CARRY
                    and (s + 1 < WR_NUM_STREAMS or prefetch_active)
                ):
                    _sync()
                    if s + 1 < WR_NUM_STREAMS:
                        _copy_carry(carry_loads[s], row_tile, part)
                    else:
                        _copy_tiles(last_slice, next_rp, copy_barriers[part], part)
                    if s > 0 and prefetch_active:
                        # The previous stream's consumed carry slice (or dy/U) for the next tile.
                        deferred = reader_copies if s == 1 else (residual_copies[s - 2],)
                        _copy_tiles(deferred, next_rp, copy_barriers[part], part)

                if s == 0:
                    incoming_dR_s = incoming_zero
                else:
                    copy, barrier = carry_loads[s - 1]
                    tile = copy[1]
                    mbarrier.wait(barrier, part & 1, deps=(tile,))
                    incoming_dR_s = _widen_bf16(tile.slice(part * 16, 16).load(L))
                if TWO_READERS and s > 0 and prefetch_active:
                    # Release the consumed carry slice to the next tile's predecessor s - 1.
                    _sync()
                    _copy_tiles((residual_copies[s - 1],), next_rp, copy_barriers[part], part)
                if HAS_RETENTION:
                    queued = _defer(queued, incoming_dR_s, R_prev_s, WR_NUM_STREAMS + s, at, part)
                if H % 256:
                    incoming_dR_s = gl.where(cols < H, incoming_dR_s, 0)
                # Differentiate the rounded folded coefficients alpha = FP32(beta * t).
                d_previous = _mul2(t, incoming_dR_s) if HAS_RETENTION else incoming_dR_s
                for reader in gl.static_range(NUM_READERS):
                    alpha = joint_coefficients[(2 + reader) * WR_NUM_STREAMS + s] * t
                    d_previous = _fma2(alpha, dxs[reader], d_previous)

                if (
                    not TWO_READERS
                    and not EARLY_CARRY
                    and s + 1 == WR_NUM_STREAMS
                    and prefetch_active
                ):
                    _sync()
                    # Start the next tile into the consumed column half (the last stream's slice;
                    # earlier ones went out at the following stream's release barrier).
                    pending = reader_copies if s == 0 else (residual_copies[s - 1],)
                    _copy_tiles(pending, next_rp, copy_barriers[part], part)

                d_previous = d_previous.to(wr_input_residual_grad.dtype.element_ty)  # RN for BF16
                if TMA_STORE:
                    store_column = s * H + column_tile * 256 + part * 128
                    slot = out_shared.slice((part * RING + s) % 2 * 16, 16)
                    _tma_store(
                        wr_input_residual_grad_desc, slot, d_previous, row_tile * 16, store_column
                    )
                else:
                    pointer = residual_grad_rows + s * H
                    gl.store(pointer, d_previous, mask, cache_modifier=OUTPUT_CACHE)
                # du accumulates the carry here and the readers' q * dx after the streams.
                du = _fma2(w, incoming_dR_s, du)
                queued = _defer(queued, incoming_dR_s, u, s, at, part)
                for k in gl.static_range(len(queued)):
                    _store_partial(queued[k][0], queued[k][1], store_valid)
                queued = ()

            if EARLY_CARRY:
                _refill((), reader_copies[max(0, WR_NUM_STREAMS - 2) :], refill, part)
            for reader in gl.static_range(NUM_READERS):
                du = _fma2(update_mixes[reader], dxs[reader], du)

            du_column = column_tile * 256 + part * 128
            if wr_update_grad_bf16_desc is not None:
                slot = out_shared.slice((part * RING + WR_NUM_STREAMS) % 2 * 16, 16)
                _tma_store(
                    wr_update_grad_bf16_desc, slot, du.to(gl.bfloat16), row_tile * 16, du_column
                )
            elif wr_update_grad_bf16 is not None:
                gl.store(wr_update_grad_bf16 + offset, du, mask, cache_modifier=OUTPUT_CACHE)
            if TILE_PAIRS:  # a global stash slot is rebuilt here: kept live, it costs registers
                slot = stash if STASH_SHARED else wr_update_grad_stash + bid * 4096
                _emit_update_mxfp8(
                    wr_update_grad_row_data,
                    wr_update_grad_row_scales,
                    wr_update_grad_col_data,
                    wr_update_grad_col_scales,
                    slot,
                    du,
                    row_tile,
                    du_column,
                    part,
                    STASH_SHARED,
                    M,
                    H,
                    OUTPUT_FP8_COMPACT_SCALES_FOR_TP,
                )

        row_tile = next_rp
        iteration += 1
    if TMA_STORE:
        tma.store_wait(0)


def _backward_kernel_name(readers, second, du):
    """Include reader count, incoming gradient count and update gradient formats in the name."""
    tag = "bf16mxfp8" if du == "both" else du
    return f"bwd_wr_writeread_{readers}reader_{readers + second}grad_{tag}"


BACKWARD_KERNELS = {
    key: named_jit(_backward_body, _backward_kernel_name(*key))
    for key in product((1, 2), (False, True), OUTPUT_FORMATS)
}
