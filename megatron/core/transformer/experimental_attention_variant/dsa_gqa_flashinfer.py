# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""DSA-over-GQA inference through FlashInfer's DSA (SDSA) kernels, on Megatron's paged caches.

Without FlashInfer's DSA kernels (``flashinfer.sdsa`` and ``flashinfer.token_sparse``) or FA4
(at least ``MIN_FA4_VERSION``) this module still imports, and ``require_flashinfer_dsa`` raises
when the path is requested.

- **Decode rows** (single-token requests): dense indexer scores (``indexer_scores``), exact top-k
  (gvr_2), then trtllm-gen token-sparse attention.
- **Prefill rows**, in 128-row tiles of one request each: a threshold from sampled scores, one
  fused sweep that keeps the keys above it (``indexer_threshold_select``, with an exact in-launch
  repair), the exact top-k among them (``top_k_from_candidates``), then FA4 attention over the
  union of selected keys of each group of consecutive tokens, with a per-token bitmask (the
  "union" core; at every context length measured, 4K prompts to 2K-token chunks on 1M keys, it
  beat attending per token). A group has ``union_group(heads)`` tokens (as many as fit FA4's
  128-row tile: 8 for 16 query heads), or fewer when FlashInfer's ``union_key_limit`` needs a
  smaller group to cover ``max_sequence_length`` keys (``fitting_union_group``); the group is
  fixed for the context, so it does not depend on the batch.

Megatron's caches are used as they are: the ``[blocks, block_size, Di]`` indexer cache is viewed
as FlashInfer's 64-key pages (a derived block table), and the ``[blocks, block_size, 1, D]`` K/V
caches as page-size-1 slots. The per-step plan (``dsa_flashinfer_plan.build_step_plan``,
re-exported here) is built on the CPU from the step's request lengths with sizes fixed by the
padded batch, so every launch has a static shape and the whole path can run inside a CUDA graph.

``flashinfer_sparse_attention`` runs the step as a pipeline of named stages:

- prefill: ``_tiled_index_queries`` -> ``_sampled_thresholds`` -> ``_select_prefill_topk``
  -> ``_union_core_attention``;
- decode: ``_decode_attention``.

gvr_2 and the threshold select admit keys that tie at the top-k cutoff in an order set by
atomics, so when the cutoff splits equal scores the selected set can vary between runs. In
deterministic mode (``use_deterministic_mode()`` or batch-invariant mode) every row instead
takes the exact top-k of its dense indexer scores with ties broken toward smaller positions
(FlashInfer's deterministic ragged top-k, as in ``dsa_gqa_inference``): decode rows from the
decode score rows, prefill rows from score rows of their compacted live rows, in windows that
bound the score buffer (``_select_prefill_topk_deterministic``). In batch-invariant mode the
decode rows' trtllm-gen attention also runs without split-KV (``_invariant_core_rows``), so a
row's reduction order does not change with the batch.

Indexer keys are BF16 by default. With NVFP4 index keys (``dsa_indexer_key_dtype="nvfp4"``) the
cache holds, for every 64-key page, the keys' packed E2M1 values (64 bytes a key) followed by
their E4M3 scales (one per 16 values, 8 bytes a key), and ``quantize_write_index_qk_nvfp4``
quantizes a step's keys into it and its indexer queries into rows of the same format, so decode
and prefill selection both score NVFP4 queries against NVFP4 keys.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass
from typing import Optional

import torch

# The step-plan helpers are re-exported here for callers and tests.
# pylint: disable=unused-import
from megatron.core.inference.contexts.attention_context.dsa_flashinfer_plan import (  # noqa: F401
    FI_PAGE,
    MAX_TOPK_ROWS,
    PAGES,
    SAMPLES,
    TILE_ROWS,
    StepPlan,
    build_step_plan,
    ceil_div,
    check_plan_rows,
    fill_page_table,
    page_table_columns,
    plan_sizes,
    union_group,
)

# pylint: enable=unused-import
from megatron.core.tuning import use_deterministic_mode

# FA4's SM100 head-dim-256 forward takes the union core's mask_mod from this release on.
MIN_FA4_VERSION = "4.0.0b34"


def _fa4_runs_union_core() -> bool:
    """Whether the installed FA4 (``flash-attn-4``) is at least ``MIN_FA4_VERSION``; an FA4
    without distribution metadata is assumed to be."""
    from importlib.metadata import PackageNotFoundError, version

    from packaging.version import Version

    try:
        return Version(version("flash-attn-4")) >= Version(MIN_FA4_VERSION)
    except PackageNotFoundError:
        return True


try:
    import cutlass
    import cutlass.cute as cute
    from flash_attn.cute.interface import _flash_attn_fwd
    from flash_attn.cute.utils import ssa_to_scalar
    from flashinfer.decode import trtllm_batch_decode_with_kv_cache
    from flashinfer.sdsa import (
        gather_key_sample,
        indexer_scores,
        indexer_threshold_select,
        thresholds_from_sample,
        top_k_from_candidates,
    )
    from flashinfer.token_sparse import group_union_masks, token_sparse_kv_indices, union_key_limit
    from flashinfer.topk import TopKTieBreak, top_k_ragged_transform
    from flashinfer.topk_varlen.kernels.gvr2_topk_host import run_varlen, workspace_bytes
    from flashinfer.utils import get_trtllm_gen_multi_ctas_kv_counter_bytes

    HAVE_FLASHINFER_DSA_KERNELS = True
except ImportError:
    HAVE_FLASHINFER_DSA_KERNELS = False
HAVE_FA4_UNION_CORE = HAVE_FLASHINFER_DSA_KERNELS and _fa4_runs_union_core()
HAVE_FLASHINFER_DSA = HAVE_FLASHINFER_DSA_KERNELS and HAVE_FA4_UNION_CORE

try:
    from flashinfer.sdsa import quantize_write_index_qk_nvfp4

    HAVE_FLASHINFER_DSA_NVFP4 = HAVE_FLASHINFER_DSA
except ImportError:
    HAVE_FLASHINFER_DSA_NVFP4 = False

# Threshold selection per top-k: (RANK, CAPACITY). A prefill row's threshold is the RANK-th
# largest of its sampled scores (SAMPLES keys per run of PAGES pages, dsa_flashinfer_plan), and
# it has CAPACITY candidate slots after its top-k tie slots; a row the threshold misses is
# repaired exactly inside the select launch.
SELECTOR = {512: (39, 4608), 1024: (60, 6144), 2048: (96, 9216)}
# NVFP4 index keys of the 128-dim indexer: packed E2M1 bytes and E4M3 scales (one per 16 values)
# per key; a 64-key cache page holds its keys' bytes, then their scales.
INDEX_KEY_DTYPES = ("bf16", "nvfp4")
NVFP4_KEY_BYTES, NVFP4_SCALES = 64, 8
NVFP4_PAGE_BYTES = FI_PAGE * (NVFP4_KEY_BYTES + NVFP4_SCALES)
# NVFP4 scores take few distinct values, so keys often tie at a row's top-k boundary, and the
# selection kernels keep any of the tied keys, in an order that can vary between runs.
NVFP4_BATCH_INVARIANT_ERROR = (
    "NVFP4 DSA index keys do not support deterministic or batch-invariant inference: NVFP4 "
    "scores often tie at the top-k boundary, and which tied key is selected can vary between "
    "runs. Use dsa_indexer_key_dtype='bf16'."
)
# trtllm-gen token-sparse attention workspace, and the most attention rows it is sized for.
CORE_WORKSPACE_BYTES = 128 << 20
MAX_CORE_ROWS = 65535


# Score rows are padded to a multiple of this many keys (indexer_scores' vector width).
SCORE_ALIGN = 4
# The fixed random threshold-sample offsets: seed and count (a key's offset into its run of
# PAGES pages is drawn once per device and reused by every step).
SAMPLE_OFFSET_SEED = 0x5D5A
SAMPLE_OFFSET_COUNT = 1 << 20
# Deterministic mode: the most bytes of FP32 prefill score rows held at once.
SCORE_BUFFER_BYTES = 1 << 30
# FA4's varlen forward compiles a separate kernel, with a batch lookup in its scheduler, for more
# than this many batches (union-core groups; flash_attn.cute.interface.BIN_BATCH_SEARCH_THRESH).
FA4_BATCH_LOOKUP_THRESHOLD = 256


def require_flashinfer_dsa(index_key_dtype: str = "bf16") -> None:
    """Raise unless the packages this path needs, with ``index_key_dtype`` index keys, are
    installed."""
    if index_key_dtype not in INDEX_KEY_DTYPES:
        raise ValueError(
            f"Unknown DSA indexer key dtype {index_key_dtype!r}; expected one of "
            f"{INDEX_KEY_DTYPES}."
        )
    missing = [
        name
        for name, present in (
            ("FlashInfer with DSA kernels (flashinfer.sdsa) and FA4", HAVE_FLASHINFER_DSA_KERNELS),
            (
                f"FA4 (flash-attn-4) >= {MIN_FA4_VERSION}",
                HAVE_FA4_UNION_CORE or not HAVE_FLASHINFER_DSA_KERNELS,
            ),
            (
                "FlashInfer's NVFP4 indexer kernels (quantize_write_index_qk_nvfp4)",
                HAVE_FLASHINFER_DSA_NVFP4 or index_key_dtype != "nvfp4",
            ),
        )
        if not present
    ]
    if missing:
        raise ImportError(
            "DSA-over-GQA inference with dsa_backend='flashinfer' needs " + ", ".join(missing) + "."
        )


def flashinfer_dsa_supported(
    device: torch.device, index_topk: int, index_dim: int, page_size: int, heads: int
) -> bool:
    """Whether this device and model shape can take the FlashInfer DSA path (packages aside)."""
    return (
        index_topk in SELECTOR
        and index_dim == 128
        and page_size % FI_PAGE == 0
        and heads <= TILE_ROWS
        and torch.cuda.get_device_capability(device) in ((10, 0), (10, 3))
    )


def union_key_limits(device, heads: int, index_topk: int) -> dict:
    """FlashInfer's ``union_key_limit`` on ``device`` for each union-core group size the planner
    can pick (powers of two up to ``union_group(heads)``), for ``fitting_union_group``; empty
    (no limit) without FlashInfer's DSA kernels."""
    if not HAVE_FLASHINFER_DSA_KERNELS:
        return {}
    limits, group = {}, union_group(heads)
    while group >= 1:
        limits[group] = union_key_limit(group, index_topk, device)
        group //= 2
    return limits


if HAVE_FLASHINFER_DSA:

    @cute.jit
    def _union_mask_mod(batch, head, q_idx, kv_idx, seqlen_info, aux_tensors):
        """Bits of union columns kv_idx .. kv_idx + 127 for query q_idx of its batch, from that
        query's row of the bitmask aux_tensors[0] (FA4's tile padding rows read the batch's
        last row)."""
        q = cutlass.min(ssa_to_scalar(q_idx), seqlen_info.seqlen_q - 1)
        row = aux_tensors[0][seqlen_info.offset_q + q, None]
        words = cute.make_rmem_tensor(4, cutlass.Int32)
        cute.autovec_copy(cute.local_tile(row, (4,), (ssa_to_scalar(kv_idx) >> 7,)), words)
        return cute.recast_tensor(words, cutlass.Uint32).load()

    _union_mask_mod.__vec_size__ = 128


@functools.cache
def _arrivals(device_index: int, tiles: int) -> torch.Tensor:
    """indexer_threshold_select's arrival counts for up to ``tiles`` query tiles (zeroed once,
    left zeroed by every call), for plans beyond the default count."""
    return torch.zeros(tiles, dtype=torch.int32, device=torch.device("cuda", device_index))


@functools.cache
def _persistent(device_index: int, heads: int, max_tiles_hint: int):
    """Per device: trtllm-gen workspace and split-KV counters (left zeroed by every call),
    gvr_2's workspace, indexer_threshold_select's arrival counts (zeroed once, left zeroed), and
    the fixed random sample offsets.

    One set serves every layer and step on the device, as in ``dsa_gqa_inference``: this
    assumes one active inference context per device, whose steps run in order on one stream.
    Callers take every buffer from one call (``flashinfer_sparse_attention``), so the cache holds
    one entry per device and head count."""
    device = torch.device("cuda", device_index)
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    core = torch.zeros(CORE_WORKSPACE_BYTES, dtype=torch.uint8, device=device)
    counters = torch.zeros(
        get_trtllm_gen_multi_ctas_kv_counter_bytes(MAX_CORE_ROWS, heads, sms),
        dtype=torch.uint8,
        device=device,
    )
    topk = torch.zeros(workspace_bytes() // 4, dtype=torch.int32, device=device)
    arrivals = torch.zeros(max_tiles_hint, dtype=torch.int32, device=device)
    generator = torch.Generator(device).manual_seed(SAMPLE_OFFSET_SEED)
    offsets = torch.randint(
        PAGES * FI_PAGE,
        (SAMPLE_OFFSET_COUNT,),
        generator=generator,
        dtype=torch.uint8,
        device=device,
    )
    return core, counters, topk, arrivals, offsets


def nvfp4_index_cache_shape(num_blocks: int, block_size: int) -> tuple:
    """Shape of one layer's NVFP4 index-key cache (uint8): each block's 64-key pages, every page
    its keys' packed values, then their scales."""
    if block_size % FI_PAGE:
        raise ValueError(
            f"NVFP4 DSA index keys need a KV block size that is a multiple of {FI_PAGE}, "
            f"got {block_size}."
        )
    return (num_blocks, block_size // FI_PAGE, NVFP4_PAGE_BYTES)


def nvfp4_index_pages(cache: torch.Tensor):
    """FlashInfer's views of an NVFP4 index-key cache (``nvfp4_index_cache_shape``): packed keys
    uint8 ``[pages, 64, 64]`` and their E4M3 scale bytes uint8 ``[pages, 64, 8]``."""
    pages = cache.view(-1, NVFP4_PAGE_BYTES)
    split = FI_PAGE * NVFP4_KEY_BYTES
    keys = pages[:, :split].unflatten(1, (FI_PAGE, NVFP4_KEY_BYTES))
    scales = pages[:, split:].unflatten(1, (FI_PAGE, NVFP4_SCALES))
    return keys, scales


def write_nvfp4_index_keys(
    key: torch.Tensor,
    query: torch.Tensor,
    cache: torch.Tensor,
    block_idx: torch.Tensor,
    positions: torch.Tensor,
):
    """Quantize a step's indexer keys ``[tokens, 128]`` into an NVFP4 index-key cache at
    (``block_idx[t]``, ``positions[t]``) (tokens with a negative block are skipped), and its
    indexer queries ``[rows, 128]`` into NVFP4 rows, in one launch.

    Returns:
        The packed queries, uint8 ``[rows, 64]``, and their E4M3 scale bytes, uint8 ``[rows, 8]``.
    """
    block_size = cache.size(1) * FI_PAGE
    keys, scales = nvfp4_index_pages(cache)
    block_idx = block_idx[: key.size(0)].long()
    slots = torch.where(
        block_idx >= 0, block_idx * block_size + positions[: key.size(0)].long(), -1
    )
    rows = query.size(0)
    packed_query = torch.empty(rows, NVFP4_KEY_BYTES, device=query.device, dtype=torch.uint8)
    query_scales = torch.empty(rows, NVFP4_SCALES, device=query.device, dtype=torch.uint8)
    quantize_write_index_qk_nvfp4(
        key.contiguous(),
        slots,
        query.contiguous(),
        torch.arange(rows, device=query.device, dtype=torch.int64),
        key_cache=keys,
        key_scales=scales,
        packed_query=packed_query,
        query_scales=query_scales,
    )
    return packed_query, query_scales


def _invariant_core_rows(device: torch.device) -> int:
    """The fewest rows for which trtllm-gen gives each row one CTA (no split-KV).

    trtllm-gen splits a row's keys over up to ``SMs // CTAs`` CTAs, where CTAs is at least the
    row count; its opt-in multi-wave split (``FLASHINFER_TRTLLM_GEN_MULTI_WAVE_KV_SPLIT=1``)
    allows ``4 * SMs // CTAs``. Above ``2 * SMs`` rows neither splits, so a row's reduction
    order no longer depends on the batch."""
    return 2 * torch.cuda.get_device_properties(device).multi_processor_count + 1


def _token_core(
    query, keys, requests, table, key_rows, value_rows, out, *, index_topk, scale, core
):
    """Each row of `query` attends to its selected key positions `keys` (-1: none) of request
    `requests[row]` with trtllm-gen token-sparse attention (page size 1). `core` holds the
    trtllm-gen workspace and split-KV counters (``_persistent``)."""
    core_ws, counters = core
    rows = query.size(0)
    slot_tables = torch.empty(rows, 2, index_topk, device=query.device, dtype=torch.int32)
    lengths = torch.empty(rows, device=query.device, dtype=torch.int32)
    token_sparse_kv_indices(
        keys, requests, table, block_tables=slot_tables, seq_lens=lengths, requests_per_token=1
    )
    trtllm_batch_decode_with_kv_cache(
        query,
        (key_rows, value_rows),
        core_ws,
        slot_tables,
        lengths,
        index_topk,
        bmm1_scale=scale,
        bmm2_scale=1.0,
        out=out,
        backend="trtllm-gen",
        uses_shared_paged_kv_idx=False,
        multi_ctas_kv_counter_buffer=counters,
        sparse_top_k=index_topk,
    )
    return lengths


@dataclass
class _CacheViews:
    """FlashInfer's views of a layer's paged caches."""

    pages: torch.Tensor  # indexer keys as 64-key pages: BF16 [pages,64,Di], or NVFP4 [pages,64,64]
    key_scales: Optional[torch.Tensor]  # NVFP4 key scale bytes [pages,64,8]; None for BF16
    key_rows: torch.Tensor  # K cache as page-size-1 slots [slots,1,1,D]
    value_rows: torch.Tensor  # V cache as page-size-1 slots [slots,1,1,Dv]


def _with_empty_row(t: torch.Tensor) -> torch.Tensor:
    """``t`` with one zero row appended (the row every padding entry reads)."""
    return torch.cat((t, t.new_zeros((1, *t.shape[1:]))))


def _tiled_index_queries(plan, index_query, index_query_scales):
    """Each tiled row's indexer query (zero for padding rows), and its NVFP4 scales (zero
    scales for padding rows, as BF16 padding rows are zero); scales are None for BF16."""
    query_rows = plan.query_rows
    live_rows = query_rows.clamp(min=0).long()
    packed = index_query[live_rows] * (query_rows >= 0).to(index_query.dtype)[:, None]
    packed_scales = None
    if index_query_scales is not None:
        packed_scales = index_query_scales[live_rows] * (query_rows >= 0).to(torch.uint8)[:, None]
    return packed, packed_scales


def _sampled_thresholds(plan, caches, packed, packed_scales, *, rank, offsets, topk_ws):
    """Each tiled row's selection threshold, and its counters for the select launch.

    Gathers ``SAMPLES`` keys per run of ``PAGES`` pages of every prefill request
    (``gather_key_sample``), scores the live tiled rows against their request's samples
    (``indexer_scores``), and takes each row's ``rank``-th largest score (gvr_2 top-k and
    ``thresholds_from_sample``). The per-row kernels run on the live rows only (compacted, plus
    one empty row every padding tiled row reads), so their rows are bounded by the step's tokens
    rather than by its tiles.
    """
    device = packed.device
    pages, key_scales = caches.pages, caches.key_scales
    sample_cap = TILE_ROWS * ceil_div(plan.max_context * SAMPLES, TILE_ROWS * FI_PAGE * PAGES)
    num_requests = plan.request_rows.numel()
    sample_keys = torch.empty(
        num_requests, sample_cap, pages.size(-1), dtype=pages.dtype, device=device
    )
    sample_scales = None
    if key_scales is not None:
        sample_scales = torch.empty(
            num_requests, sample_cap, NVFP4_SCALES, dtype=torch.uint8, device=device
        )
    gather_key_sample(
        pages,
        plan.page_table.index_select(0, plan.request_rows.long()),
        offsets[:sample_cap],
        plan.sample_ends,
        sample_keys=sample_keys,
        samples_per_run=SAMPLES,
        pages_per_run=PAGES,
        key_scales=key_scales,
        sample_scales=sample_scales,
    )
    sample_table = torch.arange(
        num_requests * sample_cap // FI_PAGE, dtype=torch.int32, device=device
    ).view(num_requests, -1)
    compact = plan.compact_rows.long()
    compact_query = _with_empty_row(packed[compact])
    compact_scales = None if packed_scales is None else _with_empty_row(packed_scales[compact])
    compact_ends = _with_empty_row(plan.compact_ends)
    sample_row_ends = (compact_ends // (PAGES * FI_PAGE) * SAMPLES).to(torch.int32)
    compact_rows = compact_ends.numel()
    sample_scores = torch.empty(compact_rows, sample_cap, dtype=torch.float32, device=device)
    indexer_scores(
        compact_query,
        sample_keys.view(-1, FI_PAGE, pages.size(-1)),
        sample_table,
        sample_row_ends,
        requests=_with_empty_row(plan.compact_ordinals),
        scores=sample_scores,
        query_scales=compact_scales,
        key_scales=(
            None if sample_scales is None else sample_scales.view(-1, FI_PAGE, NVFP4_SCALES)
        ),
    )
    sample_top = torch.empty(compact_rows, rank, dtype=torch.int32, device=device)
    run_varlen(
        sample_scores,
        None,
        sample_row_ends,
        sample_top,
        next_n=1,
        max_seq_len=sample_cap,
        workspace=topk_ws,
        top_k=rank,
    )
    compact_thresholds = torch.empty(compact_rows, dtype=torch.float32, device=device)
    compact_counters = torch.empty(compact_rows, 2, dtype=torch.int32, device=device)
    thresholds_from_sample(
        sample_scores, sample_top, thresholds=compact_thresholds, counters=compact_counters
    )
    tiled_compact = plan.tiled_compact.long()
    return compact_thresholds[tiled_compact], compact_counters[tiled_compact].contiguous()


def _select_prefill_topk(
    plan, caches, packed, packed_scales, thresholds, counters, *, index_topk, capacity, arrivals
):
    """The keys of each tiled row's exact top-k (``[tiled, index_topk]``, -1 last).

    One fused sweep keeps every key above the row's threshold plus its ties
    (``indexer_threshold_select``, which repairs a row the threshold missed inside the launch),
    then ``top_k_from_candidates`` takes the exact top-k among them.
    """
    device = packed.device
    tiled = plan.num_tiles * TILE_ROWS
    ranges = torch.empty(2, tiled, dtype=torch.int32, device=device)
    candidates = torch.empty(tiled, index_topk + capacity, 2, dtype=torch.int32, device=device)
    indexer_threshold_select(
        packed,
        caches.pages,
        plan.row_ends,
        plan.tile_requests,
        plan.page_table,
        thresholds=thresholds,
        counters=counters,
        candidates=candidates,
        max_context=plan.max_context,
        top_k=index_topk,
        arrivals=arrivals[: plan.num_tiles],
        ranges=ranges,
        query_scales=packed_scales,
        key_scales=caches.key_scales,
    )
    positions = torch.empty(tiled, index_topk, dtype=torch.int32, device=device)
    top_k_from_candidates(candidates, ranges, top_keys=positions)
    return positions


def _exact_topk(scores, lengths, index_topk):
    """Each row's top ``index_topk`` positions among its first ``lengths[row]`` scores, ties
    broken toward smaller positions, in descending position order with -1 (none) last. Repeats
    bit-exactly: FlashInfer's deterministic ragged top-k (CUDA-graph safe), then a sort that
    fixes the order whichever top-k backend the row count picks."""
    offsets = torch.zeros(scores.size(0), dtype=torch.int32, device=scores.device)
    keys = top_k_ragged_transform(
        scores,
        offsets,
        lengths,
        index_topk,
        deterministic=True,
        tie_break=TopKTieBreak.SMALL,
        dsa_graph_safe=True,
    )
    return keys.sort(dim=-1, descending=True).values


def _select_prefill_topk_deterministic(plan, caches, packed, *, index_topk, width):
    """The keys of each tiled row's exact top-k (``[tiled, index_topk]``, -1 last), ties broken
    toward smaller positions (``_exact_topk``), for deterministic mode.

    Scores each live prefill row (the plan's compact rows) against all its causal keys
    (``indexer_scores``, one row per group), in windows of rows that keep the score buffer within
    ``SCORE_BUFFER_BYTES``; the window count depends only on the padded rows and ``width``, so
    the path can run as a CUDA graph.
    """
    device = packed.device
    compact = plan.compact_rows.long()
    queries = packed[compact]
    requests = plan.request_rows.index_select(0, plan.compact_ordinals.long())
    lengths = plan.compact_ends
    rows = compact.numel()
    # One more row of -1, which every padding tiled row reads.
    keys = torch.full((rows + 1, index_topk), -1, dtype=torch.int32, device=device)
    window = max(1, min(rows, SCORE_BUFFER_BYTES // (width * torch.float32.itemsize)))
    scores = torch.empty(window, width, dtype=torch.float32, device=device)
    for start in range(0, rows, window):
        stop = min(start + window, rows)
        window_scores = scores[: stop - start]
        indexer_scores(
            queries[start:stop],
            caches.pages,
            plan.page_table,
            lengths[start:stop],
            requests=requests[start:stop],
            scores=window_scores,
        )
        keys[start:stop] = _exact_topk(window_scores, lengths[start:stop], index_topk)
    return keys[plan.tiled_compact.long()]


def _union_columns(group: int, num_keys: int, index_topk: int) -> int:
    """Columns of a union-core group's union and mask rows: the most keys its union can hold,
    in whole 128-key tiles."""
    return ceil_div(min(group * index_topk, TILE_ROWS * ceil_div(num_keys, TILE_ROWS)), 128) * 128


def _union_core_fa4(
    query,
    key_rows,
    value_rows,
    unions,
    union_sizes,
    batch_starts,
    group,
    mask,
    out,
    *,
    softmax_scale,
):
    """FA4 attention of each ``group``-row batch of ``query`` (FA4 ``cu_seqlens_q``
    ``batch_starts``) over its union of slots of the page-size-1 K/V caches (``unions``,
    ``union_sizes``), each row masked to its own keys by its row of ``mask``
    (``_union_mask_mod``)."""
    _flash_attn_fwd(
        query,
        key_rows,
        value_rows,
        page_table=unions,
        seqused_k=union_sizes,
        softmax_scale=softmax_scale,
        out=out,
        cu_seqlens_q=batch_starts,
        max_seqlen_q=group,
        mask_mod=_union_mask_mod,
        aux_tensors=[mask],
    )


def warm_up_union_core(metadata, key_cache, value_cache, *, index_topk: int) -> None:
    """Compile the union core's kernel variants up front, so that no step compiles one
    mid-serve. A no-op without FlashInfer's DSA kernels; run it outside CUDA graph capture.

    - ``group_union_masks``, in ``metadata.group``-row groups over the context's
      ``max_sequence_length`` keys: the one variant every step runs (FlashInfer specializes it
      on the group and on the size of its key bitmap, which follows the key bound).
    - FA4's forward for one group, for ``FA4_BATCH_LOOKUP_THRESHOLD`` groups, and for one more
      (as far as ``metadata``'s prefill tiles reach): FA4 compiles a separate kernel with a
      batch lookup in its scheduler above that many batches, and for head counts that do not
      divide 128 it picks the head packing from the batch count. It does not specialize on
      the key bound or on the union sizes.

    Every launch is over padding: rows without keys, unions of size 0, union and mask rows of
    -1, which write nothing to the caches. The arguments take their dtypes, ranks and
    alignments from the real ones (the metadata's page table, a layer's K/V caches
    ``[blocks, block_size, 1, D]``, union and mask rows of whole 128-key tiles), which is what
    FlashInfer and FA4 compile for.
    """
    if not HAVE_FLASHINFER_DSA:
        return
    group, page_table = metadata.group, metadata.page_table[:1]
    device, heads = page_table.device, metadata.query_heads
    dim, value_dim = key_cache.size(-1), value_cache.size(-1)

    def int32(*shape, fill=0):
        return torch.full(shape, fill, dtype=torch.int32, device=device)

    num_keys = metadata.max_sequence_length
    columns = _union_columns(group, num_keys, index_topk)
    group_union_masks(
        int32(group, index_topk, fill=-1),
        int32(group, fill=-1),
        int32(1, fill=-1),
        int32(1),
        page_table,
        union=int32(1, columns),
        union_sizes=int32(1),
        mask=int32(group, columns // 32),
        num_keys=num_keys,
    )
    key_rows, value_rows = key_cache.view(-1, 1, 1, dim), value_cache.view(-1, 1, 1, value_dim)
    max_groups = metadata.max_prefill_tiles * TILE_ROWS // group
    for groups in sorted(
        {
            min(n, max_groups)
            for n in (1, FA4_BATCH_LOOKUP_THRESHOLD, FA4_BATCH_LOOKUP_THRESHOLD + 1)
        }
    ):
        rows = groups * group
        _union_core_fa4(
            torch.zeros(rows, heads, dim, dtype=key_cache.dtype, device=device),
            key_rows,
            value_rows,
            int32(groups, columns),
            int32(groups),
            torch.arange(0, rows + 1, group, dtype=torch.int32, device=device),
            group,
            int32(rows, columns // 32),
            torch.empty(rows, heads, value_dim, dtype=key_cache.dtype, device=device),
            softmax_scale=dim**-0.5,
        )


def _union_core_attention(plan, caches, query, positions, out, *, index_topk, softmax_scale):
    """FA4 attention of the prefill rows into ``out``, in union-core groups.

    Each group of ``plan.group`` consecutive tiled rows attends to the union of its rows'
    selected keys (``group_union_masks`` over ``plan.max_context`` keys, the same bound for
    every step), with a per-row bitmask (``_union_mask_mod``) that keeps each row on its own
    keys; ``plan.batch_starts`` are the groups' FA4 ``cu_seqlens_q``. The metadata fixes the
    group so that ``max_context`` fits FlashInfer's ``union_key_limit``.
    """
    rows, _, _ = query.shape
    device = query.device
    group = plan.group
    groups = plan.num_tiles * TILE_ROWS // group
    columns = _union_columns(group, plan.max_context, index_topk)
    unions = torch.zeros(groups, columns, dtype=torch.int32, device=device)
    union_sizes = torch.zeros(groups, dtype=torch.int32, device=device)
    mask = torch.zeros(rows, columns // 32, dtype=torch.int32, device=device)
    group_union_masks(
        positions,
        plan.query_rows,
        torch.arange(groups, dtype=torch.int32, device=device),
        plan.tile_requests.repeat_interleave(TILE_ROWS // group),
        plan.page_table,
        union=unions,
        union_sizes=union_sizes,
        mask=mask,
        num_keys=plan.max_context,
    )
    _union_core_fa4(
        query,
        caches.key_rows,
        caches.value_rows,
        unions,
        union_sizes,
        plan.batch_starts,
        group,
        mask,
        out,
        softmax_scale=softmax_scale,
    )


def _decode_attention(
    plan,
    caches,
    query,
    index_query,
    index_query_scales,
    out,
    *,
    index_topk,
    width,
    softmax_scale,
    deterministic,
    batch_invariant,
    topk_ws,
    core,
):
    """Attention of the decode rows: dense indexer scores of all their keys, exact top-k
    (gvr_2; ``_exact_topk`` when ``deterministic``), then trtllm-gen token-sparse attention.
    Returns the step output: ``out`` with its decode rows replaced (mixed step), or the decode
    rows' output (decode-only step) with its padding rows zeroed.

    trtllm-gen splits each row's keys over a number of CTAs that it picks from the row count,
    which changes the row's reduction order. When ``batch_invariant``, the attention therefore
    runs on at least ``_invariant_core_rows`` rows (padding rows have no keys), where every row
    takes one CTA whatever the batch."""
    _, heads, _ = query.shape
    device = query.device
    decode_rows = plan.decode_rows
    scores = torch.empty(decode_rows, width, dtype=torch.float32, device=device)
    indexer_scores(
        index_query[:decode_rows],
        caches.pages,
        plan.page_table,
        plan.decode_lengths,
        requests=plan.decode_requests,
        scores=scores,
        query_scales=None if index_query_scales is None else index_query_scales[:decode_rows],
        key_scales=caches.key_scales,
    )
    if deterministic:
        # gvr_2 may admit different keys among scores tied at the cutoff from run to run, and
        # returns them in a varying order that attention sums in.
        topk = _exact_topk(scores, plan.decode_lengths, index_topk)
    else:
        topk = torch.empty(decode_rows, index_topk, device=device, dtype=torch.int32)
        run_varlen(
            scores,
            None,
            plan.decode_lengths,
            topk,
            next_n=1,
            max_seq_len=width,
            workspace=topk_ws,
            top_k=index_topk,
        )
    value_dim = caches.value_rows.size(-1)
    core_query, requests = query[:decode_rows], plan.decode_requests
    core_rows = max(decode_rows, _invariant_core_rows(device)) if batch_invariant else decode_rows
    if core_rows > decode_rows:
        pad = core_rows - decode_rows
        core_query = torch.cat((core_query, core_query.new_zeros(pad, *core_query.shape[1:])))
        topk = torch.cat((topk, topk.new_full((pad, index_topk), -1)))
        requests = torch.cat((requests, requests.new_zeros(pad)))
    decode_out = torch.empty(core_rows, heads, value_dim, device=device, dtype=query.dtype)
    _token_core(
        core_query,
        topk,
        requests,
        plan.page_table,
        caches.key_rows,
        caches.value_rows,
        decode_out,
        index_topk=index_topk,
        scale=softmax_scale,
        core=core,
    )
    decode_out = decode_out[:decode_rows]
    on_decode = (plan.decode_lengths > 0)[:, None, None]
    if out is not None:
        out[:decode_rows] = torch.where(on_decode, decode_out, out[:decode_rows])
        return out
    # Decode-only: every row is a decode row or padding (no keys). Padding rows are zeroed with
    # a select, not a multiply, so whatever the kernel left in them (even NaN) becomes 0.
    return decode_out.masked_fill_(~on_decode, 0)


@torch.no_grad()
def flashinfer_sparse_attention(
    *,
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    index_query: torch.Tensor,
    index_key_cache: torch.Tensor,
    plan: StepPlan,
    index_topk: int,
    softmax_scale: float,
    deterministic: bool = False,
    index_query_scales: torch.Tensor | None = None,
    batch_invariant: bool = False,
) -> torch.Tensor:
    """Attention output ``[rows,Hq,Dv]`` of every step row through FlashInfer's DSA kernels;
    rows with no keys (padding) are zero.

    Args:
        query: BF16 ``[rows,Hq,D]``.
        key_cache, value_cache: Paged BF16 ``[blocks,block_size,1,D]``.
        index_query: Indexer queries: BF16 ``[rows,Di]``, or with ``index_query_scales`` NVFP4
            packed uint8 ``[rows,Di/2]`` (``write_nvfp4_index_keys``).
        index_key_cache: Paged indexer keys: BF16 ``[blocks,block_size,Di]``, or with NVFP4
            queries the uint8 NVFP4 cache (``nvfp4_index_cache_shape``).
        plan: The step's plan (``StepPlan``), whose page table maps the requests' KV blocks.
        index_topk: Keys each row selects.
        softmax_scale: Attention softmax scale.
        deterministic: Select every row's keys with ``_exact_topk`` (ties broken toward
            smaller positions), so that the step replays bit-exactly even when the top-k cutoff
            splits equal scores.
        index_query_scales: E4M3 scale bytes ``[rows,Di/16]`` of NVFP4 indexer queries; None for
            BF16 queries and keys.
        batch_invariant: Also make each decode row's attention independent of the batch
            (``_decode_attention``); implies ``deterministic``.
    """
    deterministic = deterministic or batch_invariant
    if deterministic and index_query_scales is not None:
        raise ValueError(NVFP4_BATCH_INVARIANT_ERROR)
    device = query.device
    rows, heads, dim = query.shape
    value_dim = value_cache.size(-1)
    width = ceil_div(max(plan.max_context, index_topk), SCORE_ALIGN) * SCORE_ALIGN
    key_tiles = ceil_div(plan.max_context, TILE_ROWS)
    assert plan.page_table.size(1) >= max(
        ceil_div(width, FI_PAGE), 2 * key_tiles
    ), "page table too narrow"
    if index_query_scales is not None:
        pages, key_scales = nvfp4_index_pages(index_key_cache)
        index_query_scales = index_query_scales.contiguous()
    else:
        pages, key_scales = index_key_cache.view(-1, FI_PAGE, index_key_cache.size(-1)), None
    caches = _CacheViews(
        pages=pages,
        key_scales=key_scales,
        key_rows=key_cache.view(-1, 1, 1, dim),
        value_rows=value_cache.view(-1, 1, 1, value_dim),
    )
    index_query = index_query.contiguous()
    query = query.contiguous()
    # The only lookup of the per-device buffers, so that one cache entry serves every call.
    core_ws, counters, topk_ws, arrivals, offsets = _persistent(device.index, heads, 4096)
    out = None

    if plan.num_tiles:
        out = torch.zeros(rows, heads, value_dim, device=device, dtype=query.dtype)
        rank, capacity = SELECTOR[index_topk]
        if plan.num_tiles > arrivals.numel():
            arrivals = _arrivals(device.index, 1 << (plan.num_tiles - 1).bit_length())
        packed, packed_scales = _tiled_index_queries(plan, index_query, index_query_scales)
        if deterministic:
            positions = _select_prefill_topk_deterministic(
                plan, caches, packed, index_topk=index_topk, width=width
            )
        else:
            # Not ``counters``: that name holds trtllm-gen's split-KV counters for the decode rows.
            thresholds, select_counters = _sampled_thresholds(
                plan, caches, packed, packed_scales, rank=rank, offsets=offsets, topk_ws=topk_ws
            )
            positions = _select_prefill_topk(
                plan,
                caches,
                packed,
                packed_scales,
                thresholds,
                select_counters,
                index_topk=index_topk,
                capacity=capacity,
                arrivals=arrivals,
            )
        _union_core_attention(
            plan, caches, query, positions, out, index_topk=index_topk, softmax_scale=softmax_scale
        )

    if plan.decode_rows:
        out = _decode_attention(
            plan,
            caches,
            query,
            index_query,
            index_query_scales,
            out,
            index_topk=index_topk,
            width=width,
            softmax_scale=softmax_scale,
            deterministic=deterministic,
            batch_invariant=batch_invariant,
            topk_ws=topk_ws,
            core=(core_ws, counters),
        )
    return out


@torch.no_grad()
def dynamic_sparse_attention(
    *,
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    index_query: torch.Tensor,
    index_key_cache: torch.Tensor,
    inference_context,
    index_topk: int,
    softmax_scale: float,
    index_query_scales: torch.Tensor | None = None,
) -> torch.Tensor:
    """DSA attention over paged caches for a decode, prefill, or mixed dynamic batch, through
    FlashInfer's DSA kernels and the step plan in ``inference_context.dsa_metadata``
    (``FlashInferDSAMetadata``). Takes the arguments of
    ``dsa_gqa_inference.dynamic_sparse_attention``. Selection is deterministic
    (``flashinfer_sparse_attention(deterministic=True)``) in deterministic mode
    (``use_deterministic_mode()``) and in batch-invariant mode, which also fixes each decode
    row's attention reduction whatever the batch (``batch_invariant=True``).

    Args:
        query: Queries ``[T,1,Hq,D]`` for the step's padded active tokens.
        key_cache: Paged keys ``[blocks,block_size,1,D]``.
        value_cache: Paged values ``[blocks,block_size,1,Dv]``.
        index_query: Indexer queries ``[T,1,1,Di]``, or NVFP4 packed uint8 ``[T,Di/2]``.
        index_key_cache: Paged indexer keys ``[blocks,block_size,Di]``, or the NVFP4 cache.
        inference_context: The step's dynamic inference context.
        index_topk: Number of keys each query attends to.
        softmax_scale: Attention softmax scale.
        index_query_scales: E4M3 scale bytes ``[T,Di/16]`` of NVFP4 indexer queries (the cache
            then holds NVFP4 keys); None for BF16.

    Returns:
        Attention output ``[T,1,Hq*Dv]``; rows of padding tokens are zero.
    """
    num_tokens, _, num_query_heads, _ = query.shape
    if key_cache.size(2) != 1:
        raise NotImplementedError(
            f"DSA-over-GQA inference needs one local KV group, got {key_cache.size(2)}."
        )
    # NVFP4 queries pack two values a byte.
    index_dim = index_query.size(-1) * (2 if index_query_scales is not None else 1)
    if not flashinfer_dsa_supported(
        query.device, index_topk, index_dim, key_cache.size(1), num_query_heads
    ):
        raise NotImplementedError(
            "FlashInfer's DSA kernels need SM100/SM103, top-k 512/1024/2048, indexer head dim "
            "128, at most 128 query heads per rank, and a KV block size that is a multiple of 64."
        )
    output = flashinfer_sparse_attention(
        query=query[:, 0],
        key_cache=key_cache,
        value_cache=value_cache,
        index_query=index_query.reshape(num_tokens, -1),
        index_key_cache=index_key_cache,
        plan=inference_context.dsa_metadata.plan(),
        index_topk=index_topk,
        softmax_scale=softmax_scale,
        deterministic=use_deterministic_mode(),
        batch_invariant=inference_context.batch_invariant_mode,
        index_query_scales=index_query_scales,
    )
    return output.view(num_tokens, 1, num_query_heads * value_cache.size(-1))
