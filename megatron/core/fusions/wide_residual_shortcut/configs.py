# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Select forward, backward, and replay schedules for the wide-residual kernels."""

from typing import NamedTuple


def _cdiv(a, b):
    return -(-a // b)


def _next_power_of_2(x):
    return 1 << (x - 1).bit_length()


# ---------------------------------------------------------------- device and shapes

SMS, SM_SHARED_BYTES = 152, 232_000  # the qualified GB300


def qualified_device(properties):
    """Check that the GPU can use the persistent backward schedule.

    properties [torch.cuda._CudaDeviceProperties]: Result of torch.cuda.get_device_properties().

    Returns:
        True for a qualified GB300 (SM 10.3, 152 SMs) or Rubin (SM 10.7) GPU with enough shared
        memory per block for the staged persistent backward schedule.
    """
    if (
        "GB300" in properties.name
        and properties.major == 10
        and properties.minor == 3
        and properties.multi_processor_count == SMS
    ):
        return True
    return (
        properties.major == 10
        and properties.minor == 7
        and properties.multi_processor_count > 0
        and getattr(properties, "shared_memory_per_block_optin", SM_SHARED_BYTES) >= SM_SHARED_BYTES
    )


# ---------------------------------------------------------------- forward


class _ForwardConfig(NamedTuple):
    """Schedule for the fused wide-residual write, read and RMSNorm forward kernel.

    WIDTH: Hidden features in one segment of a token row.
    PIPELINE_DEPTH: Number of segments to queue before emitting normalized reader outputs.
        Zero emits each segment as soon as its inputs are ready.
    OFFLOAD_SEGMENTS: Number of leading segments whose mixed reader activations live in shared
        memory until RMSNorm uses them. The remaining segments stay in registers.
    PAIRED_REDUCE: Reduce the two readers' RMSNorm sums of squares together. Each reader
        still gets its own inverse RMS.
    REDUCE_VECTOR: Contiguous values per thread in the layout used to reduce each reader separately.
        Zero keeps the layout of the partial sums.
    NUM_WARPS: Warps per CUDA thread block (CTA).
    MAXNREG: Maximum 32-bit registers per thread. None lets the compiler choose.
    STORE_LATE: Store each updated residual stream after accumulating its contribution to the
        readers. False stores it before the accumulation.
    PARTS: CTAs that repeat a row's computation and divide ownership of the output columns.
        One disables this replication.
    SPLIT: Give each of two readers its own CTA or cluster for the same token row.
    LOADS_FIRST: Load the residual streams and branch updates for all segments before mixing.
    CLUSTER: Cooperating CTAs per row and reader group. Each processes a slice of the hidden
        width and exchanges partial sums for RMSNorm. One disables the exchange. A cluster
        needs SM90 or newer, LOADS_FIRST, PARTS equal to one and WIDTH dividing H / CLUSTER.
    VECTOR: Contiguous hidden features per thread in the residual mixing layout.
    """

    WIDTH: int = 128
    PIPELINE_DEPTH: int = 0
    OFFLOAD_SEGMENTS: int = 0
    PAIRED_REDUCE: bool = False
    REDUCE_VECTOR: int = 16
    NUM_WARPS: int = 4
    MAXNREG: int | None = None
    STORE_LATE: bool = False
    PARTS: int = 1
    SPLIT: bool = False
    LOADS_FIRST: bool = False
    CLUSTER: int = 1
    VECTOR: int = 4


# Batch-invariant inference uses this row count's schedule at every row count, so a row's
# arithmetic does not depend on the batch (a decode-cluster schedule, MXFP8-aligned).
_BATCH_INVARIANT_ROWS = 32


def _replicated(cfg, replicas, readers, h):
    """Spread ``replicas`` CTAs per row over split readers and column parts."""
    split = replicas > 1 and readers == 2
    # Whole 32-column groups keep both data and MXFP8 scale ownership exhaustive.
    parts = min(replicas // (1 + split), (h // 32) & -(h // 32)) if h % 32 == 0 else 1
    return cfg._replace(PARTS=parts, SPLIT=split)


def _inference_config(m, h, streams, readers, bf16_residual, outputs):
    """GB300 inference tuned over 1–8192 rows, H=2048–16384 and 1–6 residual streams.

    Small batches can use multiple CTAs per row. Once the grid fills, row traffic and reader
    formats determine the schedule. Above 1024 rows all tuned widths use the prefill rule.
    """
    if m <= 128 or (m <= 1024 and h > 12288):
        cfg = _ForwardConfig(4096, 4, 0, False, 0, 16, 128, True, LOADS_FIRST=True)
        if m > 128:
            if readers == 2 and any(fmt != "bf16" for fmt in outputs):
                return cfg._replace(PIPELINE_DEPTH=2, PAIRED_REDUCE=True, MAXNREG=None)
            return cfg
        if readers == 2 and 32 <= m <= 64:
            # Without a suitable cluster, dedicate a CTA to each reader of a short batch.
            cfg = cfg._replace(PIPELINE_DEPTH=1, SPLIT=True)
        mxfp8 = m < 128 and any(fmt != "bf16" for fmt in outputs)
        if m * readers <= 192 or mxfp8:
            widths = (512, 1024, 2048) if h <= 4096 else (2048, 1024)
            if (
                mxfp8
                and h % 1024 == 0
                and ((m >= 32 and h <= 4096) or (m * readers <= 16 and 4096 < h <= 8192))
            ):
                widths = (1024, 2048)
            elif mxfp8 and h >= 12288 and m * (h // 2048) >= 512:
                widths = (4096, 2048, 1024)
            for width in widths:
                ctas, tail = divmod(h, width)
                # Once single-reader clusters fill the device, sharing the residual loads
                # across both MXFP8 decode readers is cheaper than doubling the grid.
                shared = mxfp8 and m * ctas >= 256
                split = readers == 2 and not shared
                four_warps = shared and width <= 1024
                if mxfp8 and split and width >= 1024 and m * ctas >= SMS:
                    four_warps = True
                warps = 4 if four_warps else 4 * readers
                if not tail and 1 < ctas <= 8 and width >= 128 * warps:
                    if m * (1 + split) * ctas > 512:
                        return cfg
                    return _ForwardConfig(
                        width,
                        REDUCE_VECTOR=0,
                        NUM_WARPS=warps,
                        STORE_LATE=True,
                        SPLIT=split,
                        LOADS_FIRST=True,
                        CLUSTER=ctas,
                    )
            if m <= 64 and not cfg.SPLIT:
                # Replicate a row when the grid is small and its width cannot tile a cluster.
                return _replicated(cfg, 4 if m <= 32 else 2, readers, h)
        return cfg
    row_bytes = streams * h * (2 if bf16_residual else 4)
    if m <= 1024 and 4096 < h <= 9216 and (m <= 256 or readers == 2 or row_bytes > 98304):
        return _ForwardConfig(2048, 2, 1, readers == 2, 0, 8, 128, LOADS_FIRST=True)

    vector = 4
    if row_bytes <= 24576:
        if bf16_residual and m >= 512:
            fields, vector = (1024, 2, 0, False, 0, 4, None, False), 8
        else:
            fields = (4096, 1, 0, True, 0, 8, None, True)
    elif row_bytes <= 73728:
        if h <= 6144:
            if row_bytes <= 36864:
                fields = (1024, 4, 1, True, 16, 8, 80, True)
            else:
                fields = (2048, 2, 1, True, 0, 8, 128, False)
        elif readers == 1:
            fields, vector = (2048, 2, 1, True, 0, 8, 128, False), 8
        else:
            fields, vector = (2048, 2, 2, True, 0, 8, 128, False), 8
    elif h > 12288:
        fields = (4096, 2, 0, True, 0, 16, None, True)
    elif row_bytes <= 98304:
        fields = (2048, 2, 1, True, 0, 8, 128, False)
    elif "both" in outputs:
        fields = (4096, 1, 0, False, 0, 16, 128, True)
    else:
        fields = (4096, 4, 0, False, 0, 16, 128, True)
    return _ForwardConfig(*fields, LOADS_FIRST=True, VECTOR=vector)


def _training_config(h, streams, readers, bf16_residual):
    """Training decision tree (rows >= 2048, hidden 2048-16384, 1-6 streams).

    Fit to a cold-L2 GB300 sweep of 578 cells (hidden 2048-16384, 1-6 streams, 2K-16K rows, both
    residual dtypes, one and two readers with and without a shortcut add, every output format):
    each leaf holds the schedule with the lowest mean slowdown against its cells' best. The
    residual row's bytes decide first; no leaf depends on the readers' output formats. Mean
    slowdown 1.3% against the per-cell best of the sweep's schedules.
    """
    row_bytes = streams * h * (2 if bf16_residual else 4)
    vector = 4
    if row_bytes <= 12288:
        fields, vector = (1024, 2, 0, False, 0, 4, None, False), 8
    elif row_bytes <= 24576:
        if not bf16_residual:
            fields = (1024, 4, 0, False, 4, 8, 64, False)
        elif readers == 1:
            fields, vector = (1024, 2, 0, False, 0, 4, None, False), 8
        elif h <= 4096:
            fields, vector = (2048, 4, 1, False, 0, 4, None, False), 8
        else:
            fields, vector = (2048, 2, 1, True, 0, 8, 128, False), 8
    elif row_bytes <= 73728:
        if h <= 4096:
            fields = (1024, 4, 1, True, 16, 8, 80, True)
        elif bf16_residual:
            fields, vector = (2048, 2, 2, True, 0, 8, 128, False), 8
        else:
            fields = (2048, 2, 1, False, 0, 8, 128, False)
    elif row_bytes <= 98304:
        fields = (2048, 2, 1, True, 0, 8, 128, False)
    else:
        fields = (4096, 4, 0, False, 0, 16, 128, True)
    return _ForwardConfig(*fields, LOADS_FIRST=True, VECTOR=vector)


def choose_forward_config(
    m, h, streams, readers=1, *, outputs=None, inference=False, updates=None, bf16_residual=False
):
    """Choose the forward schedule for one local batch.

    m [int]: Number of token rows.
    h [int]: Hidden features per residual stream.
    streams [int]: Number of residual streams per token.
    readers [int]: Number of RMSNorm outputs produced by the seam, one or two.
    outputs [Sequence[str] | None]: Format per reader (bf16, mxfp8 or both). None uses BF16.
    inference [bool]: Select the inference schedule, including short decode batches.
    updates [int | None]: Branch update count accepted by benchmark callers. Both counts
        use the same schedule.
    bf16_residual [bool]: The stored residual is BF16. FP32 doubles its memory traffic.

    Returns:
        A _ForwardConfig for the row kernel.
    """
    outputs = ("bf16",) * readers if outputs is None else tuple(outputs)
    if 2048 <= h <= 16384 and not inference and m >= 2048:
        cfg = _training_config(h, streams, readers, bf16_residual)
    elif 2048 <= h <= 16384 and inference:
        cfg = _inference_config(m, h, streams, readers, bf16_residual, outputs)
    else:
        cfg = _fallback_forward_config(m, h, streams, readers, inference)
    # Pairing the two readers' reductions needs two readers.
    return cfg._replace(PAIRED_REDUCE=False) if cfg.PAIRED_REDUCE and readers == 1 else cfg


def _fallback_forward_config(m, h, streams, readers, inference):
    """Fallback for short training batches and untuned widths."""
    if inference and m <= 1024:
        if h < 3072:
            profile = "row" if readers == 1 else "paired"
        else:
            profile = "pipelined" if readers == 1 else "wide"
    else:
        if h * streams <= 10240:
            profile = "compact" if h * streams <= 5120 else "paired"
        elif h <= 13312:
            profile = "pipelined" if m <= 128 else "streamed"
        else:
            profile = "streamed" if readers == 1 else "wide"
    # Untuned fallback profiles.
    width = max(32, _next_power_of_2(h))
    tile = min(width, 4096)
    cfg = {
        "compact": lambda: _ForwardConfig(tile, REDUCE_VECTOR=0),
        "row": lambda: _ForwardConfig(width, 0, 0, False, 16, 8, 128, True),
        "paired": lambda: _ForwardConfig(tile, 2, 0, readers == 2, 0, 8, 80),
        "pipelined": lambda: _ForwardConfig(tile, 4, 1, readers == 2, 0, 16, 64, True),
        "streamed": lambda: _ForwardConfig(tile, 2, 1, False, 0, 8, 128, True),
        "wide": lambda: _ForwardConfig(min(width, 8192), 0, 0, readers == 2, 0, 16),
    }[profile]()
    replicas = min(8, 128 // _next_power_of_2(m)) if inference and m <= 64 else 1
    return _replicated(cfg, replicas, readers, h)


# ---------------------------------------------------------------- backward


class _BackwardConfig(NamedTuple):
    """Launch budget for the persistent backward kernel.

    TARGET_CTAS: Total thread blocks in the grid. A group covers the hidden width in
        256-column tiles and works on 16 token rows at a time.
    MAXNREG: Maximum 32-bit registers per thread at the selected number of resident blocks
        per streaming multiprocessor (SM).
    SPARE_SHARED: Shared-memory bytes available per block after staging the input tile,
        while keeping that many blocks resident. The layout selector spends this budget on
        MXFP8 gradient staging, bulk stores, or sharing partials between column halves.
    """

    TARGET_CTAS: int
    MAXNREG: int
    SPARE_SHARED: int


def get_backward_knobs(
    m,
    h,
    streams,
    readers=1,
    *,
    grid="auto",
    bf16=False,
    second=False,
    sms=SMS,
    sm_shared_bytes=SM_SHARED_BYTES,
):
    """Choose a persistent grid and register limit that fit the staged inputs.

    m [int]: Number of token rows.
    h [int]: Hidden features per stream.
    streams [int]: Number of residual streams per token.
    readers [int]: Number of RMSNorm readers, one or two.
    grid [int | str]: Total CTAs, or "auto" to fit whole row groups on the GPU.
    bf16 [bool]: The input residual uses two bytes per value. FP32 uses four.
    second [bool]: One reader also has a second consumer gradient to stage.
    sms [int]: Number of streaming multiprocessors on the target GPU.
    sm_shared_bytes [int]: Usable shared memory per SM in bytes.

    Returns:
        A _BackwardConfig with the grid size, register cap and remaining shared memory.
    """
    reader_grad_bytes = 2 * (readers + second) if streams < 6 else 0
    # A CTA stages 16 rows by 256 features, including a two-byte branch update per feature.
    # Six-stream tiles leave the reader gradients in global memory.
    shared_bytes = 4096 * ((2 if bf16 else 4) * streams + reader_grad_bytes + 2) + 3000
    # Two readers on multiple FP32 streams need more registers for their gradients.
    max_ctas = 4 if readers == 1 or streams == 1 else (3 if bf16 else 2)
    ctas_per_sm = min(sm_shared_bytes // shared_bytes, max_ctas)
    if grid == "auto":
        ctas_per_group = _cdiv(h, 256)
        grid = min(_cdiv(m, 16), max(1, ctas_per_sm * sms // ctas_per_group)) * ctas_per_group
    # Register caps preserve the target residency measured on GB300 for 2K–10K hidden features.
    maxnreg = {4: 128, 3: 168}.get(ctas_per_sm, 255)
    return _BackwardConfig(grid, maxnreg, sm_shared_bytes // ctas_per_sm - shared_bytes)


def choose_backward_layout(spare, h, readers, *, bf16, mxfp8, paired_shares):
    """Select the optional stages that fit in a backward CTA's shared memory.

    spare [int]: Shared-memory budget in bytes per CTA after staging inputs.
    h [int]: Hidden features per stream.
    readers [int]: Number of RMSNorm readers, one or two.
    bf16 [bool]: The residual gradient is stored in BF16.
    mxfp8 [bool]: The kernel must emit an MXFP8 update gradient.
    paired_shares [int]: Bytes needed to pass controller partials between column halves.

    Returns:
        (stash_shared, tma_store, paired). These flags select shared storage for an MXFP8
        gradient tile, TMA stores for two readers, and paired column halves for one reader.
    """
    stash_shared = mxfp8 and spare >= 8192
    ring = 8192 if readers == 2 else paired_shares
    resident = bf16 and ring + 8192 * stash_shared <= spare
    return stash_shared, resident and readers == 2 and h % 256 == 0, resident and readers == 1


# ---------------------------------------------------------------- replay

# BF16 and FP32 residuals shared the fastest column replay schedule in the 8K-token sweep.
# Columns per thread, lanes per row, warps per CTA, registers per thread.
_MX_REPLAY_SCHEDULE = (4, 8, 2, 128)
