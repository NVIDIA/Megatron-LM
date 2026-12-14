# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Forward seam kernel: write the current residual and the folded RMSNorm reader operands.

``configs.choose_forward_config`` selects a GB300-tuned schedule; inference skips backward state.
"""

from functools import lru_cache
from itertools import product

import torch
import triton
from triton.experimental import gluon as g
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language import BlockedLayout, SwizzledSharedLayout
from triton.language.extra.cuda import gdc_wait

from .configs import _BATCH_INVARIANT_ROWS, choose_forward_config
from .kernel_utils import (
    OUTPUT_FORMATS,
    SavedWrite,
    _coefficient,
    _e8m0_scale,
    _swizzled_scale_index,
    _tensor,
    allocate_operand,
    cdiv,
    named_jit,
    next_power_of_2,
    validate_num_streams,
)


@lru_cache
def _programmatic_launch(device):
    """PDL launches and CTA clusters need sm_90+."""
    return torch.cuda.get_device_capability(device)[0] >= 9


def _validate_forward_tensors(
    residual,
    wr_updates,
    wr_write_logits,
    wr_retain_logits,
    wr_read_logits,
    rmsnorm_gammas,
    outputs,
    wr_num_streams,
    inference,
):
    """Validate the forward operands and return the row count, width, formats and MXFP8 usage."""
    validate_num_streams(wr_num_streams)
    n = len(wr_read_logits)
    if n not in (1, 2) or len(rmsnorm_gammas) != n or len(wr_updates) not in (1, 2):
        raise ValueError(
            "expected one or two updates, one or two readers, and one RMSNorm weight per reader "
            f"(got wr_updates={len(wr_updates)}, readers={n}, weights={len(rmsnorm_gammas)})"
        )

    bf16_outputs = ("bf16",) * n
    outputs = bf16_outputs if outputs is None else tuple(outputs)
    if len(outputs) != n or any(f not in OUTPUT_FORMATS for f in outputs):
        raise ValueError(f"each reader's output format must be one of {OUTPUT_FORMATS}")
    mxfp8 = outputs != bf16_outputs

    if (
        not isinstance(residual, torch.Tensor)
        or not residual.is_cuda
        or residual.dtype not in (torch.float32, torch.bfloat16)
    ):
        raise ValueError("expected a BF16 or FP32 CUDA residual")
    if not isinstance(wr_updates[0], torch.Tensor) or wr_updates[0].ndim != 2:
        raise ValueError("expected [M, H] tensors in wr_updates")
    m, h = wr_updates[0].shape
    if m == 0 or h == 0:
        raise ValueError(f"row count and hidden width must be positive, got update shape {(m, h)}")
    device = residual.device
    if residual.shape != (m, wr_num_streams * h) or not residual.is_contiguous():
        raise ValueError(f"residual must be contiguous with shape {(m, wr_num_streams * h)}")
    for wr_update in wr_updates:
        _tensor(wr_update, (m, h), torch.bfloat16, device, "wr_updates entry")
    wr_logits = (
        (wr_write_logits, *wr_read_logits)
        if wr_retain_logits is None
        else (wr_write_logits, wr_retain_logits, *wr_read_logits)
    )
    for logits in wr_logits:
        if (
            not isinstance(logits, torch.Tensor)
            or logits.ndim != 1
            or logits.numel() < wr_num_streams
            or logits.dtype not in (torch.float32, torch.bfloat16)
            or logits.device != device
            or not logits.is_contiguous()
        ):
            raise ValueError(
                f"wide-residual controllers require a contiguous FP32 or BF16 vector on {device} "
                f"with at least {wr_num_streams} logits"
            )
    for rmsnorm_gamma in rmsnorm_gammas:
        _tensor(rmsnorm_gamma, (h,), torch.bfloat16, device, "rmsnorm_gammas entry")
    if type(residual).__name__ not in ("FakeTensor", "FunctionalTensor"):
        # Packet loads need an aligned FP32 residual. Backward TMA also reads the updates.
        packets = h % 4 == 0 and residual.dtype == torch.float32
        tma = not inference and m % 32 == 0 and h % 32 == 0
        aligned = ((residual,) if packets or tma else ()) + (tuple(wr_updates) if tma else ())
        if any(t.data_ptr() % 16 for t in aligned):
            raise ValueError("FP32 packet or training TMA operands must be 16-byte aligned")
    if mxfp8 and (h % 32 or (not inference and m % 32)):
        raise ValueError("MXFP8 requires aligned hidden width and, for training, aligned rows")
    return m, h, outputs, mxfp8


@torch.no_grad()
def forward(
    residual,
    wr_updates,
    wr_write_logits,
    wr_retain_logits,
    wr_read_logits,
    rmsnorm_gammas,
    *,
    outputs,
    output_fp8_compact_scales_for_tp,
    wr_num_streams,
    rmsnorm_epsilon,
    inference,
    batch_invariant,
):
    """Update the residual streams and compute the normalized input for each consuming branch.

    Each stream keeps a fraction of its previous value and adds a weighted branch update.
    Each reader mixes the updated streams in FP32 and applies RMSNorm across the hidden
    dimension, before any rounding to the stored residual dtype.

    M is the number of token rows, S the number of residual streams, and H the hidden width
    of one stream. Each wide-residual logit vector has its own length P >= S. The kernel
    uses the first S entries and ignores any trailing padding.

    residual [Tensor]: Incoming BF16 or FP32 residual activations of shape [M, S * H].
    wr_updates [Sequence[Tensor]]: One or two BF16 branch activations, each of shape [M, H].
        A shortcut add sums two activations and rounds the sum to BF16 before the write.
    wr_write_logits [Tensor]: BF16 or FP32 vector of shape [P]. Each stream adds the
        branch update multiplied by ``2 * sigmoid(logit)``.
    wr_retain_logits [Tensor | None]: BF16 or FP32 vector of shape [P]. Each stream keeps
        its previous activation scaled by ``1 - 0.1 * sigmoid(-logit)``. None keeps it in full.
    wr_read_logits [Sequence[Tensor]]: One BF16 or FP32 vector of shape [P] per reader
        (one or two readers). Each reader sums the streams with weights ``sigmoid(logit)``.
    rmsnorm_gammas [Sequence[Tensor]]: One BF16 weight vector of shape [H] per reader,
        in wr_read_logits order. It scales the normalized activation feature by feature.
    outputs [Sequence[str] | None]: One format per reader. Use "bf16", "mxfp8" for rowwise
        MXFP8, or "both" for an (MXFP8, BF16) pair. None selects BF16 for every reader.
    output_fp8_compact_scales_for_tp [Sequence[bool] | None]: One flag per reader. True uses
        tensor-parallel all-gather order for its MXFP8 output scales, including during replay.
        None selects the GEMM layout for every reader.
    wr_num_streams [int]: Number of residual streams S packed side by side in each row (1 to 6).
    rmsnorm_epsilon [float]: Constant added to the mean square before the reciprocal square root.
    inference [bool]: True skips saving replay and backward state. MXFP8 needs H divisible by
        32 in both modes. Training also needs M divisible by 32.
    batch_invariant [bool]: During inference, use the same kernel schedule for every row count.

    Returns:
        (wr_output_residual, saved_write_for_bwd, reader_operands). The output residual has
        shape [M, S * H] and the input residual's dtype. In training, saved_write_for_bwd holds
        the update [M, H], the coefficient and derivative table [8 * S], and each reader's RMSNorm
        weight [H] and inverse RMS [M]. In inference it is None. Each reader operand has shape
        [M, H] and uses the requested formats.
    """
    m, h, outputs, mxfp8 = _validate_forward_tensors(
        residual,
        wr_updates,
        wr_write_logits,
        wr_retain_logits,
        wr_read_logits,
        rmsnorm_gammas,
        outputs,
        wr_num_streams,
        inference,
    )
    wr_input_residual = residual
    wr_branch_update = wr_updates[0]
    wr_shortcut_addend = wr_updates[1] if len(wr_updates) == 2 else None
    wr_read_logits = tuple(wr_read_logits)
    rmsnorm_gammas = tuple(rmsnorm_gammas)
    n = len(wr_read_logits)
    device = wr_input_residual.device
    rows = _BATCH_INVARIANT_ROWS if inference and batch_invariant else m
    config = choose_forward_config(
        rows,
        h,
        wr_num_streams,
        n,
        outputs=outputs,
        inference=inference,
        bf16_residual=wr_input_residual.dtype == torch.bfloat16,
    )
    wr_output_residual = torch.empty_like(wr_input_residual)
    rmsnorm_output_buffers, reader_operands = [], []
    output_fp8_compact_scales_for_tp = (
        (False,) * n
        if output_fp8_compact_scales_for_tp is None
        else tuple(output_fp8_compact_scales_for_tp)
    )
    for fmt, compact in zip(outputs, output_fp8_compact_scales_for_tp, strict=True):
        rmsnorm_bf16_output = None if fmt == "mxfp8" else torch.empty_like(wr_branch_update)
        if fmt == "bf16":
            rmsnorm_output_buffers.append((rmsnorm_bf16_output, None, None))
            reader_operands.append(rmsnorm_bf16_output)
            continue
        rmsnorm_mxfp8_output = allocate_operand((m, h), device, compact_scales_for_tp=compact)
        rmsnorm_output_buffers.append(
            (
                rmsnorm_bf16_output,
                rmsnorm_mxfp8_output._rowwise_data,
                rmsnorm_mxfp8_output._rowwise_scale_inv,
            )
        )
        reader_operands.append(
            rmsnorm_mxfp8_output
            if rmsnorm_bf16_output is None
            else (rmsnorm_mxfp8_output, rmsnorm_bf16_output)
        )
    rmsnorm_bf16_outputs, rmsnorm_mxfp8_output_data, rmsnorm_mxfp8_output_scales = zip(
        *rmsnorm_output_buffers
    )

    if inference:
        saved_write_for_bwd = wr_shortcut_sum_for_bwd = wr_coefficients_for_bwd = None
        rmsnorm_inv_rms_for_bwd = (None,) * n
    else:
        wr_shortcut_sum_for_bwd = (
            torch.empty_like(wr_branch_update) if wr_shortcut_addend is not None else None
        )
        wr_coefficients_for_bwd = torch.empty(
            8 * wr_num_streams, device=device, dtype=torch.float32
        )
        rmsnorm_inv_rms_for_bwd = tuple(
            torch.empty(m, device=device, dtype=torch.float32) for _ in wr_read_logits
        )
        saved_write_for_bwd = SavedWrite(
            (
                wr_shortcut_sum_for_bwd
                if wr_shortcut_sum_for_bwd is not None
                else wr_branch_update.detach()
            ),
            wr_coefficients_for_bwd,
            tuple(rmsnorm_gamma.detach() for rmsnorm_gamma in rmsnorm_gammas),
            rmsnorm_inv_rms_for_bwd,
            tuple(
                0 if v is None else v.numel()
                for v in (wr_write_logits, wr_retain_logits, *wr_read_logits)
            ),
            wr_num_streams,
            wr_retain_logits is not None,
            len(wr_updates),
            output_fp8_compact_scales_for_tp,
        )

    # During decode, blocks in a cluster split a row and exchange partial sums of squares.
    # Clusters and dependent launches both require SM90+. Unclustered training skips this check.
    clustered = config.CLUSTER > 1
    supports_pdl = (inference or clustered) and _programmatic_launch(device)
    # A dependent launch can compute the coefficients while the previous kernel finishes.
    dependent = inference and supports_pdl
    # Grid axes are token rows, reader groups, and column partitions. Training uses (m, 1, 1).
    grid = (m, 2 if config.SPLIT else 1, config.PARTS)
    # Clear the unused rows of the last MXFP8 scale tile in this launch. Divide the work
    # among token rows, column partitions and the CTAs within each cluster.
    pad_words = cdiv(128 * cdiv(h, 128), m * config.PARTS) if mxfp8 and m % 128 else 0
    kwargs = dict(
        # Tensors read by the kernel.
        wr_input_residual=wr_input_residual,
        wr_branch_update=wr_branch_update,
        wr_shortcut_addend=wr_shortcut_addend,
        wr_write_logits=wr_write_logits,
        wr_retain_logits=wr_retain_logits,
        wr_read_logits=wr_read_logits,
        rmsnorm_gammas=rmsnorm_gammas,
        # Tensors written by the kernel.
        wr_output_residual=wr_output_residual,
        rmsnorm_bf16_outputs=rmsnorm_bf16_outputs,
        rmsnorm_mxfp8_output_data=rmsnorm_mxfp8_output_data,
        rmsnorm_mxfp8_output_scales=rmsnorm_mxfp8_output_scales,
        wr_shortcut_sum_for_bwd=wr_shortcut_sum_for_bwd,
        wr_coefficients_for_bwd=wr_coefficients_for_bwd,
        rmsnorm_inv_rms_for_bwd=rmsnorm_inv_rms_for_bwd,
        # Triton launch options.
        enable_fp_fusion=False,
        launch_pdl=dependent,
        num_warps=config.NUM_WARPS,
        maxnreg=config.MAXNREG,
        # Kernel constexpr arguments in _forward_body signature order.
        H=h,
        WR_NUM_STREAMS=wr_num_streams,
        CONFIG=config,
        RMSNORM_EPSILON=rmsnorm_epsilon,
        OUTPUT_FP8_COMPACT_SCALES_FOR_TP=output_fp8_compact_scales_for_tp,
        PAD_BLOCK=next_power_of_2(cdiv(pad_words, config.CLUSTER)) if pad_words else 0,
        DEPENDENT=dependent,
        PREFETCH_L2=dependent and rows >= 1024,
        EXCHANGE=_exchange_asm(config.CLUSTER, 1 if config.SPLIT else n) if clustered else None,
    )
    kernel = FORWARD_KERNELS[outputs]
    # Warmup and launch share the ordered kwargs so Triton reuses the patched metadata.
    if clustered and not (supports_pdl and _as_cluster(kernel, grid, config.CLUSTER, kwargs)):
        # If the device or Triton's launch metadata cannot support the cluster, each CTA
        # computes its own RMSNorm sum. Waiting for peer CTAs here would hang.
        kwargs.update(CONFIG=config._replace(CLUSTER=1), EXCHANGE=None)
        if pad_words:
            # This CTA now clears the MXFP8 scale padding its cluster would have shared.
            kwargs["PAD_BLOCK"] = next_power_of_2(pad_words)
    kernel[grid](**kwargs)
    return wr_output_residual, saved_write_for_bwd, tuple(reader_operands)


def _as_cluster(kernel, grid, ctas, kwargs):
    """Set the cluster size in Triton 3.7's private packed metadata during warmup.

    An exchange without its peers would hang, so an unexpected form returns False (unclustered).
    """
    kernel = kernel.warmup(grid=grid, **kwargs)
    meta = kernel.packed_metadata
    if not (isinstance(meta, tuple) and len(meta) == 3 and meta[1] in (1, ctas)):
        return False
    kernel.packed_metadata = (meta[0], ctas, meta[2])
    return True


@lru_cache
def _exchange_asm(ctas, partials):
    """PTX ``(init, exchange, constraints)``: peers ``st.async`` reader k's partial into
    ``xbuf[k * ctas + rank]``; every CTA sums the partials in rank order, so all compute
    identical bits.

    Inline PTX: Gluon cannot address a peer CTA's shared memory (``mapa.shared::cluster``,
    ``st.async.shared::cluster``), which the cluster schedule's partial-norm exchange needs;
    exchanging through global memory instead would defeat the latency-bound decode schedule.
    """
    init = f"""
        .shared .align 8 .b64 xbar;
        .shared .align 16 .f32 xbuf[{ctas * partials}];
        {{
            .reg .pred lead;
            .reg .u32 tid, mbar;
            mov.u32 tid, %tid.x;
            setp.eq.u32 lead, tid, 0;
            mov.u32 mbar, xbar;
            @lead mbarrier.init.shared::cta.b64 [mbar], 1;
            @lead mbarrier.arrive.expect_tx.shared::cta.b64 _, [mbar], {ctas * partials * 4};
            fence.mbarrier_init.release.cluster;
            barrier.cluster.arrive.relaxed.aligned;
            mov.u32 $0, 0;
        }}
    """
    lines = ["""
        {
            .reg .pred send, done;
            .reg .u32 tid, rank, buf, mbar, slot, peer_mbar, peer_slot;
            .reg .f32 v;
            mov.u32 tid, %tid.x;
            mov.u32 rank, %cluster_ctarank;
            mov.u32 buf, xbuf;
            mov.u32 mbar, xbar;
            mad.lo.u32 slot, rank, 4, buf;
            barrier.cluster.wait.aligned;
    """]
    # Lane p sends the local partial to CTA p, including this CTA. Every receiver
    # then reads a complete contiguous row of partials in the same rank order.
    lines += [
        f"setp.lt.u32 send, tid, {ctas};",
        "@send mapa.shared::cluster.u32 peer_mbar, mbar, tid;",
        "@send mapa.shared::cluster.u32 peer_slot, slot, tid;",
    ]
    for k in range(partials):
        if k:
            lines.append(f"@send add.u32 peer_slot, peer_slot, {ctas * 4};")
        lines.append(
            f"@send st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [peer_slot], ${partials + k}, [peer_mbar];"
        )
    lines += [
        "WAIT_${:uid}:",
        "mbarrier.try_wait.parity.shared::cta.b64 done, [mbar], 0;",
        "@!done bra WAIT_${:uid};",
    ]
    for k in range(partials):
        for peer in range(ctas):
            lines.append(f"ld.shared.f32 v, [buf + {(k * ctas + peer) * 4}];")
            if peer:
                lines.append(f"add.rn.f32 ${k}, ${k}, v;")
            else:
                lines.append(f"mov.f32 ${k}, v;")
    lines.append("}")
    constraints = ",".join(["=f"] * partials + ["f"] * partials)
    return init, "\n".join(lines), constraints


@g.jit
def _load_residual(
    wr_input_residual,
    row,
    stream,
    cols,
    H: gl.constexpr,
    WR_NUM_STREAMS: gl.constexpr,
    CONFIG: gl.constexpr,
):
    """One stream's residual fragment: FP32 4-wide packets when H allows, else plain loads.

    Inline PTX: each thread issues one predicated 16-byte read-only load
    (``ld.global.nc.v4.f32``) per packet. ``gl.load`` emits a plain ``ld.global.v4`` (no
    ``.nc``), which was 14% slower on GB300 with six streams, two MXFP8 readers,
    H=3072 and 16384 rows.
    """
    residual = wr_input_residual + row * (WR_NUM_STREAMS * H) + stream * H + cols
    if wr_input_residual.dtype.element_ty != gl.float32 or H % 4:
        old = gl.load(residual, cols < H, 0)  # BF16 stays packed until _mix_fragment widens it
    else:
        # Packets are wholly valid or wholly masked; whole tiles pass a constant-true predicate.
        if H % CONFIG.WIDTH:
            valid = (cols < H).to(gl.int32)
        else:
            valid = gl.full(cols.shape, 1, gl.int32, cols.type.layout)
        old = gl.inline_asm_elementwise(
            """
            {
                .reg .pred p;
                setp.ne.u32 p, $8, 0;
                mov.b32 $0, 0;
                mov.b32 $1, 0;
                mov.b32 $2, 0;
                mov.b32 $3, 0;
                @p ld.global.nc.v4.f32 {$0,$1,$2,$3},[$4];
            }
            """,
            "=f,=f,=f,=f,l,l,l,l,r,r,r,r",
            (residual.to(gl.uint64), valid),
            dtype=gl.float32,
            is_pure=False,
            pack=4,
        )
    return old


@g.jit
def _load_fragment(
    wr_input_residual,
    wr_branch_update,
    wr_shortcut_addend,
    row,
    cols,
    H: gl.constexpr,
    WR_NUM_STREAMS: gl.constexpr,
    CONFIG: gl.constexpr,
):
    """Load the branch update, optional shortcut addend and any prefetched residual streams."""
    mask = cols < H
    update = gl.load(wr_branch_update + (row * H + cols), mask, 0)
    addend = update  # unused without a shortcut add
    if wr_shortcut_addend is not None:
        addend = gl.load(wr_shortcut_addend + (row * H + cols), mask, 0)
    olds = ()
    if CONFIG.LOADS_FIRST:
        for stream in gl.static_range(WR_NUM_STREAMS):
            olds += (
                _load_residual(wr_input_residual, row, stream, cols, H, WR_NUM_STREAMS, CONFIG),
            )
    return update, addend, olds


@g.jit
def _owns_columns(cols, H: gl.constexpr, CONFIG: gl.constexpr):
    """Columns (or 32-column groups) this CTA stores of its row's PARTS replicas.

    A CLUSTER CTA's columns already lie in its own slice (WIDTH divides H / CLUSTER).
    """
    if CONFIG.SPLIT and CONFIG.PARTS == 2:
        owned = (cols < H // 2) == (gl.program_id(2) == 0)
    else:
        owned = True if CONFIG.PARTS == 1 else cols // (H // CONFIG.PARTS) == gl.program_id(2)
    return owned


@g.jit
def _mix_fragment(
    wr_input_residual,
    wr_branch_update,
    wr_shortcut_addend,
    wr_output_residual,
    wr_shortcut_sum_for_bwd,
    wr_coefficients,
    row,
    cols,
    H: gl.constexpr,
    WR_NUM_STREAMS: gl.constexpr,
    LEARNED_RETENTION: gl.constexpr,
    TWO_READERS: gl.constexpr,
    CONFIG: gl.constexpr,
    loaded,
):
    """Write this CTA's residual columns and return the FP32 inputs to RMSNorm.

    Factor the common update out of the stream sum. Each reader accumulates the retained
    streams and the scalar weight of the update separately, then combines them in one FMA.
    Replay uses the same order. Tail columns and an unused second reader contribute zero.
    """
    mask = cols < H
    if not CONFIG.LOADS_FIRST:
        loaded = _load_fragment(
            wr_input_residual,
            wr_branch_update,
            wr_shortcut_addend,
            row,
            cols,
            H,
            WR_NUM_STREAMS,
            CONFIG,
        )
    update, addend, olds = loaded
    update = update.to(gl.float32)
    if wr_shortcut_addend is not None:
        addend = addend.to(gl.float32)
        update = (update + addend).to(gl.bfloat16).to(gl.float32)
        if wr_shortcut_sum_for_bwd is not None:
            gl.store(wr_shortcut_sum_for_bwd + row * H + cols, update, mask)
    x0 = gl.full(mask.shape, 0, gl.float32, mask.type.layout)
    x1 = gl.full(mask.shape, 0, gl.float32, mask.type.layout)
    update_mix0 = 0.0
    update_mix1 = 0.0
    owned = _owns_columns(cols, H, CONFIG)
    for stream in gl.static_range(WR_NUM_STREAMS):
        # Split readers share stores. Group 1 writes the last stream and group 0 writes the rest.
        owner = owned & (not CONFIG.SPLIT or gl.program_id(1) == (stream == WR_NUM_STREAMS - 1))
        if CONFIG.LOADS_FIRST:
            old = olds[stream]
        else:
            old = _load_residual(wr_input_residual, row, stream, cols, H, WR_NUM_STREAMS, CONFIG)
        old = old.to(gl.float32)  # exact for BF16

        wr_write_coeff = _coefficient(wr_coefficients, stream)
        wr_retain_coeff = (
            _coefficient(wr_coefficients, WR_NUM_STREAMS + stream) if LEARNED_RETENTION else 1.0
        )

        # Replay also rounds the retained value once before the fused multiply-add.
        value = gl.fma(wr_write_coeff, update, wr_retain_coeff * old)

        output = wr_output_residual + row * (WR_NUM_STREAMS * H) + stream * H + cols
        stored = value.to(wr_output_residual.dtype.element_ty)
        # The schedule places this store before or after the independent reader FMAs.
        if not CONFIG.STORE_LATE:
            gl.store(output, stored, mask & owner)
        wr_read_coeff0 = _coefficient(wr_coefficients, 2 * WR_NUM_STREAMS + stream)
        x0 = gl.fma(wr_read_coeff0 * wr_retain_coeff, old, x0)
        update_mix0 = gl.fma(wr_read_coeff0, wr_write_coeff, update_mix0)
        if TWO_READERS:
            wr_read_coeff1 = _coefficient(wr_coefficients, 3 * WR_NUM_STREAMS + stream)
            x1 = gl.fma(wr_read_coeff1 * wr_retain_coeff, old, x1)
            update_mix1 = gl.fma(wr_read_coeff1, wr_write_coeff, update_mix1)
        if CONFIG.STORE_LATE:
            gl.store(output, stored, mask & owner)
    x0 = gl.fma(update_mix0, update, x0)
    if TWO_READERS:
        x1 = gl.fma(update_mix1, update, x1)
    return gl.where(mask, x0, 0.0), gl.where(mask, x1, 0.0)


@g.jit
def _emit_mxfp8(
    y, data, scale, row, group, H: gl.constexpr, OUTPUT_FP8_COMPACT_SCALES_FOR_TP: gl.constexpr
):
    """Store rowwise E4M3 data and E8M0 scales, including the unused scale columns."""
    exponent, bits = _e8m0_scale(gl.max(gl.abs(y), 1))
    stride: gl.constexpr = gl.cdiv(H, 128) * 4
    index = (
        row * stride + group
        if OUTPUT_FP8_COMPACT_SCALES_FOR_TP
        else _swizzled_scale_index(row, group, H)
    )
    scale_pointer, scale_mask = scale
    data_pointer, data_mask = data
    q = y * gl.expand_dims(bits.to(gl.float32, bitcast=True), 1)
    q = q.to(gl.float8e4nv).to(gl.uint8, bitcast=True)
    gl.store(data_pointer, gl.reshape(q, data_pointer.shape), data_mask)
    gl.store(scale_pointer + index, exponent.to(gl.uint8), scale_mask)
    for offset in gl.static_range(1, 1 + stride - H // 32):
        gl.store(scale_pointer + index + offset, 0, scale_mask & (group == H // 32 - 1))


@g.jit
def _emit(
    fragment,
    rmsnorm_bf16_output,
    rmsnorm_mxfp8_output_data,
    rmsnorm_mxfp8_output_scales,
    row,
    cols,
    H: gl.constexpr,
    CONFIG: gl.constexpr,
    OUTPUT_FP8_COMPACT_SCALES_FOR_TP: gl.constexpr,
):
    """Normalize a queued fragment and emit its reader's requested formats."""
    x, rmsnorm_gamma, rstd = fragment
    mask = (cols < H) & _owns_columns(cols, H, CONFIG)
    y = (x * rstd) * rmsnorm_gamma
    if rmsnorm_bf16_output is not None:
        gl.store(rmsnorm_bf16_output + row * H + cols, y.to(gl.bfloat16), mask)
    if rmsnorm_mxfp8_output_data is not None:
        grouped = gl.reshape(y, (x.numel // 32, 32))
        group = gl.min(gl.reshape(cols, (x.numel // 32, 32)), 1) // 32
        _emit_mxfp8(
            grouped,
            (rmsnorm_mxfp8_output_data + row * H + cols, mask),
            (
                rmsnorm_mxfp8_output_scales,
                (group < H // 32) & _owns_columns(group, H // 32, CONFIG),
            ),
            row,
            group,
            H,
            OUTPUT_FP8_COMPACT_SCALES_FOR_TP,
        )


@g.jit
def _prefetch_l2(pointers, cols, H: gl.constexpr):
    """Issue one L2 hint per 128-byte line. Gluon has no native NVIDIA prefetch."""
    LINE: gl.constexpr = 1024 // pointers.dtype.element_ty.primitive_bitwidth
    first = (cols < H) & (cols % LINE == 0)
    gl.inline_asm_elementwise(
        """
        {
            .reg .pred p;
            setp.ne.u32 p, $2, 0;
            @p prefetch.global.L2 [$1];
            mov.u32 $0, 0;
        }
        """,
        "=r,l,r",
        [pointers.to(gl.uint64), first.to(gl.int32)],
        dtype=gl.int32,
        is_pure=False,
        pack=1,
    )


@g.jit
def _prepare_coefficients(
    wr_logits, wr_coefficients_for_bwd, row, WR_NUM_STREAMS: gl.constexpr, SPLIT: gl.constexpr
):
    """Turn the write, retention and read logits into per-stream coefficients.

    Fixed retention has coefficient 1.0 and derivative zero. During training, row zero
    saves four rows of coefficients followed by four rows of their logit derivatives.
    """
    RETENTION: gl.constexpr = wr_logits[1] is not None
    L: gl.constexpr = BlockedLayout([1], [32], [gl.num_warps()], [0])
    i = gl.arange(0, triton.next_power_of_2(4 * WR_NUM_STREAMS), layout=L)
    controller, stream = i // WR_NUM_STREAMS, i % WR_NUM_STREAMS
    # Each controller can have its own dtype. Widen before combining its logits.
    logit = gl.zeros(i.shape, gl.float32, layout=L)
    for index in gl.static_range(len(wr_logits)):
        if index != 1 or RETENTION:
            slot = controller == index
            if SPLIT and index >= 2:
                # Each inference CTA computes one read using coefficient slot 2.
                slot = (controller == 2) & (gl.program_id(1) == index - 2)
            logit += gl.load(wr_logits[index] + stream, slot, 0).to(gl.float32)
    sigmoid = 1.0 / (1.0 + gl.exp(gl.where(controller == 1, logit, -logit)))
    sigmoid = gl.where(
        ((controller != 1) | RETENTION) & ((controller != 3) | (len(wr_logits) == 4 and not SPLIT)),
        sigmoid,
        0.0,
    )
    factor = gl.where(controller == 0, 2.0, gl.where(controller == 1, 0.1, 1.0))
    wr_coefficient = gl.where(controller == 1, gl.fma(-0.1, sigmoid, 1.0), factor * sigmoid)
    if wr_coefficients_for_bwd is not None:
        gl.store(wr_coefficients_for_bwd + i, wr_coefficient, (row == 0) & (i < 4 * WR_NUM_STREAMS))
        gl.store(
            wr_coefficients_for_bwd + i + 4 * WR_NUM_STREAMS,
            (factor * sigmoid) * (1 - sigmoid),
            (row == 0) & (i < 4 * WR_NUM_STREAMS),
        )
    return wr_coefficient


@g.jit
def _clear_scale_rows(
    rmsnorm_mxfp8_output_scales,
    OUTPUT_FP8_COMPACT_SCALES_FOR_TP: gl.constexpr,
    H: gl.constexpr,
    CONFIG: gl.constexpr,
    BLOCK: gl.constexpr,
):
    """Zero the unused rows of the final scale tile in disjoint four-byte stores."""
    rows = gl.num_programs(0) // CONFIG.CLUSTER
    tile_words: gl.constexpr = 128 * gl.cdiv(H, 128)
    pid = gl.program_id(0) * CONFIG.PARTS + gl.program_id(2)
    if pid * BLOCK < tile_words:
        layout: gl.constexpr = BlockedLayout([1], [32], [gl.num_warps()], [0])
        word = pid * BLOCK + gl.arange(0, BLOCK, layout=layout)
        for target in gl.static_range(len(rmsnorm_mxfp8_output_scales)):
            if rmsnorm_mxfp8_output_scales[target] is not None:
                if not CONFIG.SPLIT or target == gl.program_id(1):
                    # In a swizzled tile, four consecutive words belong to rows 32 apart.
                    tile_row = (
                        word // gl.cdiv(H, 128)
                        if OUTPUT_FP8_COMPACT_SCALES_FOR_TP[target]
                        else word % 128 // 4 + word % 4 * 32
                    )
                    ptr = (
                        rmsnorm_mxfp8_output_scales[target].to(gl.pointer_type(gl.uint32))
                        + rows // 128 * tile_words
                    )
                    gl.store(ptr + word, 0, (word < tile_words) & (tile_row >= rows % 128))


@g.jit
def _inverse_rms(
    totals,
    reader: gl.constexpr,
    H: gl.constexpr,
    RMSNORM_EPSILON: gl.constexpr,
    PAIRED: gl.constexpr,
    REDUCE_VECTOR: gl.constexpr,
    MXFP8_FIRST: gl.constexpr,
):
    """Finish one RMSNorm reduction, or both together when the schedule pairs the readers."""
    warps: gl.constexpr = gl.num_warps()
    if PAIRED:
        # The two columns of each pair remain independent through the reduction.
        if MXFP8_FIRST:
            lanes: gl.constexpr = BlockedLayout([1], [32], [warps], [0])
            totals = (gl.convert_layout(totals[0], lanes), gl.convert_layout(totals[1], lanes))
        pairs: gl.constexpr = BlockedLayout([1, 2], [32, 1], [warps, 1], [0, 1])
        values = gl.convert_layout(gl.join(totals[0], totals[1]), pairs)
    else:
        values = totals[reader]
        if REDUCE_VECTOR:
            layout: gl.constexpr = BlockedLayout([REDUCE_VECTOR], [32], [warps], [0])
            values = gl.convert_layout(values, layout)
    rstd = gl.rsqrt(gl.sum(values, 0) / H + RMSNORM_EPSILON)
    return gl.split(rstd) if PAIRED else (rstd,)


def _forward_body(
    wr_input_residual,
    wr_branch_update,
    wr_shortcut_addend,
    wr_write_logits,
    wr_retain_logits,
    wr_read_logits,
    rmsnorm_gammas,
    wr_output_residual,
    rmsnorm_bf16_outputs,
    rmsnorm_mxfp8_output_data,
    rmsnorm_mxfp8_output_scales,
    wr_shortcut_sum_for_bwd,
    wr_coefficients_for_bwd,
    rmsnorm_inv_rms_for_bwd,
    H: gl.constexpr,
    WR_NUM_STREAMS: gl.constexpr,
    CONFIG: gl.constexpr,
    RMSNORM_EPSILON: gl.constexpr = 1.0e-5,
    OUTPUT_FP8_COMPACT_SCALES_FOR_TP: gl.constexpr = (False, False),
    PAD_BLOCK: gl.constexpr = 0,
    DEPENDENT: gl.constexpr = False,
    PREFETCH_L2: gl.constexpr = False,
    EXCHANGE: gl.constexpr = None,
):
    """Write the residual and compute each reader's RMSNorm activation for one row or row slice.

    The write and retention logits determine how much of the branch update and previous
    residual each stream keeps. The read logits weight the streams for each reader. RMSNorm
    scales that reader's normalized features with its [H] weight from rmsnorm_gammas.

    DEPENDENT lets inference prepare coefficients and optionally prefetch before the wait.
    EXCHANGE supplies the PTX for sharing partial sums of squares across a CTA cluster.
    """
    NUM_READERS: gl.constexpr = len(rmsnorm_gammas)  # A split CTA computes one reader.
    K: gl.constexpr = CONFIG.CLUSTER
    if CONFIG.SPLIT:
        reader = gl.program_id(1)
        rmsnorm_gammas = (gl.where(reader == 0, rmsnorm_gammas[0], rmsnorm_gammas[1]),)
    READERS_PER_CTA: gl.constexpr = len(rmsnorm_gammas)
    row = gl.program_id(0) // K
    lead = gl.program_id(0) % K == 0  # one owner of per-row statistics
    # Only row zero saves coefficients (in a cluster, only its lead CTA).
    wr_coefficients = _prepare_coefficients(
        (wr_write_logits, wr_retain_logits) + wr_read_logits,
        wr_coefficients_for_bwd,
        gl.where(lead, row, 1),
        WR_NUM_STREAMS,
        CONFIG.SPLIT,
    )
    width: gl.constexpr = CONFIG.WIDTH
    warps: gl.constexpr = gl.num_warps()
    lane_layout: gl.constexpr = BlockedLayout([1], [32], [warps], [0])
    paired: gl.constexpr = CONFIG.PAIRED_REDUCE and not CONFIG.SPLIT and K == 1
    NUM_SEGMENTS: gl.constexpr = triton.cdiv(H // K, width)

    cols = gl.arange(
        0, width, layout=gl.constexpr(BlockedLayout([CONFIG.VECTOR], [32], [gl.num_warps()], [0]))
    )
    cols += (gl.program_id(0) % K) * (H // K)  # this CTA's column slice
    if PREFETCH_L2:
        # Long prefill can hide memory latency behind the producer. In short batches
        # the extra instructions cost more than they save, especially during decode.
        for segment in gl.static_range(NUM_SEGMENTS):
            cc = cols + segment * width
            for stream in gl.static_range(WR_NUM_STREAMS):
                _prefetch_l2(
                    wr_input_residual + row * (WR_NUM_STREAMS * H) + stream * H + cc, cc, H
                )
            for reader in gl.static_range(READERS_PER_CTA):
                _prefetch_l2(rmsnorm_gammas[reader] + cc, cc, H)
    if DEPENDENT:
        # Only parameters and cache hints may precede the wait for the producer.
        gdc_wait()
    mixed = ()
    totals = (0.0,) * READERS_PER_CTA
    loaded = ()
    if CONFIG.LOADS_FIRST:
        for segment in gl.static_range(NUM_SEGMENTS):
            loaded += (
                _load_fragment(
                    wr_input_residual,
                    wr_branch_update,
                    wr_shortcut_addend,
                    row,
                    cols + segment * width,
                    H,
                    WR_NUM_STREAMS,
                    CONFIG,
                ),
            )
    early_rmsnorm_gamma = None
    if EXCHANGE is not None:
        # A single segment tiles this CTA's slice exactly. Overlap one RMSNorm weight load
        # with the residual loads. Holding both readers' weights here costs occupancy on wide rows.
        if NUM_SEGMENTS == 1 and READERS_PER_CTA == 1:
            early_rmsnorm_gamma = gl.load(rmsnorm_gammas[0] + cols).to(gl.float32)
        # With the loads in flight, arm this CTA's exchange barrier and signal the cluster
        # (``_exchange_asm``'s PTX: Gluon cannot address peer shared memory).
        zero = gl.full([1], 0, gl.int32, layout=lane_layout)
        gl.inline_asm_elementwise(
            EXCHANGE[0], "=r,r", [zero], dtype=gl.int32, is_pure=False, pack=1
        )

    # Wide six-stream rows use the registers for the residual loads before clearing scales.
    pad_late: gl.constexpr = WR_NUM_STREAMS == 6 and H >= 8192
    if PAD_BLOCK and not pad_late:
        _clear_scale_rows(
            rmsnorm_mxfp8_output_scales, OUTPUT_FP8_COMPACT_SCALES_FOR_TP, H, CONFIG, PAD_BLOCK
        )

    for segment in gl.static_range(NUM_SEGMENTS):
        cc = cols + segment * width
        fragments = _mix_fragment(
            wr_input_residual,
            wr_branch_update,
            wr_shortcut_addend,
            wr_output_residual,
            wr_shortcut_sum_for_bwd,
            wr_coefficients,
            row,
            cc,
            H,
            WR_NUM_STREAMS,
            wr_retain_logits is not None,
            READERS_PER_CTA == 2,
            CONFIG,
            loaded[segment] if CONFIG.LOADS_FIRST else None,
        )
        next_totals = ()
        for reader in gl.static_range(READERS_PER_CTA):
            x = fragments[reader]
            fragment = x
            if segment < CONFIG.OFFLOAD_SEGMENTS:
                fragment = gl.allocate_shared_memory(
                    gl.float32, [width], gl.constexpr(SwizzledSharedLayout(1, 1, 1, [0])), x
                )
            # Group square sums to balance reduction work and register pressure.
            squares = gl.reshape(x * x, (width // 16, 16))
            next_totals += (totals[reader] + gl.sum(squares, 1),)
            mixed += (fragment,)
        totals = next_totals

    if EXCHANGE is not None:
        # Exchange the partial sums of squares across the cluster (``_exchange_asm``'s PTX).
        partials = ()
        for reader in gl.static_range(READERS_PER_CTA):
            partials += (gl.zeros([1], gl.float32, layout=lane_layout) + gl.sum(totals[reader], 0),)
        totals = gl.inline_asm_elementwise(
            EXCHANGE[1],
            EXCHANGE[2],
            list(partials),
            dtype=(gl.float32,) * len(partials),
            is_pure=False,
            pack=1,
        )
    queue = ()
    # Queue the segments in reader order. The final steps only drain the pipeline.
    for reader in gl.static_range(READERS_PER_CTA):
        for segment in gl.static_range(
            NUM_SEGMENTS + (CONFIG.PIPELINE_DEPTH if reader == READERS_PER_CTA - 1 else 0)
        ):
            if segment < NUM_SEGMENTS:
                cc = cols + segment * width
                if early_rmsnorm_gamma is not None:
                    rmsnorm_gamma = early_rmsnorm_gamma
                else:
                    # Keep the segment as a load immediate after forming the base pointer.
                    rmsnorm_gamma = gl.load(
                        rmsnorm_gammas[reader] + cols + segment * width,
                        (cc < H) & _owns_columns(cc, H, CONFIG),
                        0,
                    ).to(gl.float32)

                if segment == 0 and (not paired or reader == 0):
                    norms = _inverse_rms(
                        totals,
                        reader,
                        H,
                        RMSNORM_EPSILON,
                        paired,
                        CONFIG.REDUCE_VECTOR if K == 1 else 0,
                        rmsnorm_mxfp8_output_scales[0] is not None,
                    )
                    if rmsnorm_inv_rms_for_bwd[0] is not None:
                        for i in gl.static_range(len(norms)):
                            gl.store(
                                rmsnorm_inv_rms_for_bwd[i if paired else reader] + row,
                                norms[i],
                                mask=lead,
                            )
                inv_rms = norms[reader if paired else 0]
                x = mixed[segment * READERS_PER_CTA + reader]
                if segment < CONFIG.OFFLOAD_SEGMENTS:
                    x = x.load(cols.type.layout)
                queue += ((x, rmsnorm_gamma, inv_rms),)

            if reader * NUM_SEGMENTS + segment >= CONFIG.PIPELINE_DEPTH:
                stage = reader * NUM_SEGMENTS + segment - CONFIG.PIPELINE_DEPTH
                for target in gl.static_range(NUM_READERS):
                    if target == (gl.program_id(1) if CONFIG.SPLIT else stage // NUM_SEGMENTS):
                        output_cols = cols + (stage % NUM_SEGMENTS) * width
                        _emit(
                            queue[0],
                            rmsnorm_bf16_outputs[target],
                            rmsnorm_mxfp8_output_data[target],
                            rmsnorm_mxfp8_output_scales[target],
                            row,
                            output_cols,
                            H,
                            CONFIG,
                            OUTPUT_FP8_COMPACT_SCALES_FOR_TP[target],
                        )
                queue = queue[1:]

    if PAD_BLOCK and pad_late:
        _clear_scale_rows(
            rmsnorm_mxfp8_output_scales, OUTPUT_FP8_COMPACT_SCALES_FOR_TP, H, CONFIG, PAD_BLOCK
        )


def _forward_kernel_name(outputs):
    """Include the reader count and each reader's output formats in the profiler name."""
    tags = "_".join("bf16mxfp8" if fmt == "both" else fmt for fmt in outputs)
    return f"fwd_wr_writeread_{len(outputs)}reader_{tags}"


FORWARD_KERNELS = {
    formats: named_jit(_forward_body, _forward_kernel_name(formats))
    for readers in (1, 2)
    for formats in product(OUTPUT_FORMATS, repeat=readers)
}
