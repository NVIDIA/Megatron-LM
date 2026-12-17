# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Candidate-aware CSA2 selection and indexer supervision.

Candidate IDs are read directly by the kernels. Selection uses TE MXFP8 data
and E8M0 scales or BF16, followed by DSv4 radix Top-K. Supervision uses the
original projections. Forward consumes bounded score/target tiles once for loss
and unit-loss gradients; backward only scales those gradients, as in V4. Shared
K gradients still reach the owning Full layer.
"""

import os
import warnings
from dataclasses import dataclass
from functools import cached_property, lru_cache
from typing import TYPE_CHECKING

import torch
from torch import Tensor

from megatron.core.component_nvtx import forward_range
from megatron.core.env_flags import env_flag
from megatron.core.ops.attention.csa.indexer_quantization import (
    indexer_mxfp8_thd_scale_capacity,
    indexer_mxfp8_thd_scale_shape,
    make_indexer_mxfp8_scale_cu_seqlens,
    quantize_indexer_mxfp8,
    quantize_indexer_mxfp8_logical,
)
from megatron.core.ops.attention.csa.output_rope import (
    OutputRopeParams,
    undo_output_rope_for_backward,
)

from . import fused_sparse_attention
from .csa2_candidates import (
    CSA2CandidateBlocks,
    fused_candidate_blocks,
    mxfp8_selection_heads,
    select_compact_positions,
)
from .csa2_teacher_lse import fused_csa_window_lse
from .csa_indexer_loss_kernels import sparse_kl_loss
from .thd_utils import (
    FUSED_PAD_MASK,
    SPARSE_PAD_ZERO,
    CSA2THDCompressionLayout,
    CSA2THDLayout,
    copy_into_,
    lengths_with_padding_rows,
    masked_fill_owned,
    padding_rows,
    restore_rows_,
    save_rows,
    zero_backward_padding_rows_,
    zero_rows_,
)

if TYPE_CHECKING:
    from .packed_sparse_attention import SparseIndexMetadata

try:
    import triton
    import triton.language as tl

    HAVE_TRITON = True
except ImportError:
    triton = None
    tl = None
    HAVE_TRITON = False


_QUERY_CHUNK_SIZE = 128
# MCORE_CSA2_TOPK_PAD_SEGMENTS=0 restores compact Top-K's previous THD segments, which score
# padding rows against their sequence's keys. Zeroed padding rows then tie on every causal
# candidate, the deterministic tie-break's worst case, and that one block stalls the whole
# stage-2 launch. The default gives padding rows segments with empty key spans (see
# CSA2IndexerInputs.compact_topk_metadata).
_COMPACT_TOPK_PAD_SEGMENTS = env_flag("MCORE_CSA2_TOPK_PAD_SEGMENTS", True)
# MCORE_CSA2_CUDNN_INDEXER_LOSS=1 (opt-in) computes the sparse (Top-K) indexer objective of the
# joint attention/KL function with the cuDNN-FE DSA kernels the V4 CSA path uses (sparse indexer
# and attention score recompute, indexer backward) instead of the chunked Triton score, target,
# KL and score-backward kernels. It is not bit-identical: the score gradient is rounded to BF16
# before the dQ/dK MMAs, and dK accumulates with unordered FP32 adds. Other inputs keep Triton;
# see _cudnn_indexer_loss_unsupported.
_CUDNN_INDEXER_LOSS = env_flag("MCORE_CSA2_CUDNN_INDEXER_LOSS", False)
# cuDNN sparse score recompute and indexer backward walk Top-K slots in 128-slot blocks.
_CUDNN_LOSS_BLOCK = 128
_CUDNN_LOSS_MAX_SLOTS = 2048
_SCORE_CHUNK_MAX_BYTES = 32 * 1024 * 1024


def _positive_env_int(name: str) -> int | None:
    """Parse the environment variable ``name`` as a positive integer; None when it is unset."""
    value = os.environ.get(name)
    if value is None:
        return None
    try:
        number = int(value)
    except ValueError:
        number = 0
    if number < 1:
        raise ValueError(f"Environment variable {name}={value!r} is not a positive integer")
    return number


# MCORE_CSA2_REINDEX_CHUNK_ROWS=N (opt-in; unset keeps _chunk_rows, 128 rows here) sets the query
# rows of each chunk of the Reindex selection loop (fused_candidate_topk). Every chunk launches the
# scorer, cuDNN's radix Top-K, the compaction and the map kernel once; with 128 rows the last
# three have fewer CTAs than the GPU has SMs, so at the 64K CP16 proxy shape (4096 rows, 16,384
# candidate keys) a call is 32 rounds of latency-bound launches. Rows are scored, ranked and
# mapped independently, and the compaction keeps the radix's exact winners with boundary ties
# broken by column (it reads only their minimum score), so every N selects the same bits, also
# above 148 rows, where cuDNN compiles another radix specialization that may pick other tied
# winners. A chunk holds FP32 scores and the radix's int32 scratch (two words per score), 12 B
# per candidate key and row (192 KiB at the proxy shape), within N / 128 times the default's
# 32 MiB: N = 128 chunks like the default at every width, and wider candidate sets get fewer
# rows. Read once at import.
_REINDEX_CHUNK_ROWS = _positive_env_int("MCORE_CSA2_REINDEX_CHUNK_ROWS")


@dataclass(frozen=True)
class CSA2IndexerInputs:
    """Prepared BF16 projections and bounds for one indexer invocation.

    Q/K/weights are contiguous, batch-major flat rows for SBHD, or physical
    packed rows for THD. Weights remain unscaled. Prepare these tensors with
    autograd enabled when supervising the indexer; selection only reads them
    under no_grad. Q/weights belong to this layer, while K may share its Full
    owner's storage and autograd edge across Reindex layers in the same forward.
    No original-layout copies or selection-only padding are retained here.
    """

    q: Tensor
    k: Tensor
    weights: Tensor
    ratio: int
    starts: Tensor
    visible: Tensor
    valid: Tensor
    max_keys: int
    key_capacity: int
    output_shape: tuple[int, ...]
    candidates: CSA2CandidateBlocks | None = None
    thd_layout: CSA2THDLayout | None = None
    compressed_layout: CSA2THDCompressionLayout | None = None

    @cached_property
    def packed_metadata(self) -> tuple[Tensor, Tensor, int, int]:
        """Prepare cuDNN prefixes with host-known bounds, without reading device values."""
        if self.thd_layout is None:
            batch, seq_len = self.output_shape
            prefix = torch.arange(batch + 1, dtype=torch.int32, device=self.q.device)
            return prefix * seq_len, prefix * self.key_capacity, seq_len, self.max_keys
        cu_q = self.thd_layout.cu_seqlens_padded.to(torch.int32).contiguous()
        cu_k = self.compressed_layout.cu_seqlens_padded.to(torch.int32).contiguous()
        if self.thd_layout.cp_size > 1:
            # Q owns a contiguous slice; K retains every sequence's global prefix.
            cu_q = (cu_q - self.thd_layout.global_start).clamp(0, self.q.shape[0])
        # Compact Top-K scans every physical row, including unassigned capacity.
        # Split that tail into bounded padding segments on the device. Like V4,
        # launch bounds come from host metadata, not a device-to-host length read;
        # they stay per-sequence instead of growing with the whole packed batch.
        max_q, max_k = max(self.thd_layout.max_seqlen, 1), self.max_keys
        tail_segments = max(
            (self.q.shape[0] + max_q - 1) // max_q,
            (self.k.shape[0] + max(max_k, 1) - 1) // max(max_k, 1),
            1,
        )
        steps = torch.arange(1, tail_segments + 1, device=cu_q.device, dtype=torch.int64)
        tail_q = (cu_q[-1] + steps * max_q).clamp_max(self.q.shape[0]).int()
        tail_k = (cu_k[-1] + steps * max_k).clamp_max(self.k.shape[0]).int()
        return torch.cat((cu_q, tail_q)), torch.cat((cu_k, tail_k)), max_q, max_k

    @cached_property
    def packed_causal_offsets(self) -> Tensor:
        """Original sequence positions of the first local Q row, including padding segments."""
        offsets = torch.zeros_like(self.packed_metadata[0][:-1])
        if self.thd_layout is not None and self.thd_layout.cp_size > 1:
            cu_q = self.thd_layout.cu_seqlens_padded
            # The slice assignment (copy_), with MCORE_CSA2_COPY_KERNELS a copy kernel.
            copy_into_(
                offsets[: cu_q.numel() - 1], (self.thd_layout.global_start - cu_q[:-1]).clamp_min(0)
            )
        return offsets

    @cached_property
    def compact_topk_metadata(self) -> tuple[Tensor, Tensor, int, int, Tensor]:
        """THD compact Top-K prefixes and causal offsets in which padding rows score no keys.

        Splits each sequence's physical Q span into its real rows, which keep the
        sequence's K span and causal offset, and its padding rows, whose K span is
        empty at the real span's K end. Tail capacity keeps its bounded Q segments,
        also with empty K spans. cuDNN then emits empty lists for rows whose results
        fused_compact_topk discards anyway, instead of ranking their scores. Spans
        only shrink, so the host-known bounds stay valid; no device value is read.
        Returns ``(cu_q, cu_k, max_q, max_k, causal_offsets)``.
        """
        cu_q, cu_k, max_q, max_k = self.packed_metadata
        offsets, layout = self.packed_causal_offsets, self.thd_layout
        n = layout.cu_seqlens.numel() - 1
        # Physical end of each sequence's real rows, made local like the Q prefixes under CP.
        real_end = layout.cu_seqlens_padded[:-1] + layout.cu_seqlens.diff()
        if layout.cp_size > 1:
            real_end = (real_end - layout.global_start).clamp(0, self.q.shape[0])

        def interleave(first: Tensor, second: Tensor, rest: Tensor) -> Tensor:
            pairs = torch.stack((first, second.to(first.dtype)), dim=1).flatten()
            return torch.cat((pairs, rest))

        return (
            # Q: start_0, real_end_0, start_1, ..., real_end_{n-1}, start_n, tail ends.
            interleave(cu_q[:n], real_end, cu_q[n:]),
            # K: real spans unchanged. Padding spans are empty at their real span's end,
            # tail spans at the last sequence's end.
            interleave(cu_k[:n], cu_k[1 : n + 1], cu_k[n : n + 1].expand(cu_k.numel() - n)),
            max_q,
            max_k,
            # Real segments keep their offsets. Empty-K segments have no candidates at
            # any offset; zero keeps their compact candidate slabs minimal.
            interleave(offsets[:n], torch.zeros_like(offsets[:n]), offsets[n:]),
        )

    def loss_divisor(self, calculate_per_token_loss: bool) -> Tensor:
        """Match DSv4: local sum divided by the global real-token count for mean loss."""
        if calculate_per_token_loss:
            return self.q.new_ones((), dtype=torch.float32)
        if self.thd_layout is not None and self.thd_layout.cp_size > 1:
            return self.thd_layout.cu_seqlens[-1].to(torch.float32).clamp_min(1)
        return self.valid.sum(dtype=torch.float32).clamp_min(1)


def prepare_csa2_indexer_inputs(
    q: Tensor,
    k: Tensor,
    weights: Tensor,
    ratio: int,
    candidates: CSA2CandidateBlocks | None = None,
    thd_layout: CSA2THDLayout | None = None,
    compressed_layout: CSA2THDCompressionLayout | None = None,
    *,
    k_flat: Tensor | None = None,
) -> CSA2IndexerInputs:
    """Pack projections once, using the Full owner's prepared K when supplied.

    SBHD inputs have shapes [S, B, H, D], [K, B, D], and [S, B, H]. THD
    inputs have shapes [T, H, D], [C, D], and [T, H]. Shared k_flat must have
    the same values and autograd provenance as K, in contiguous flat layout.
    """
    key_capacity = k.shape[0]
    if thd_layout is None:
        seq_len, batch, heads, dim = q.shape
        q = q.permute(1, 0, 2, 3).reshape(-1, heads, dim).contiguous()
        expected_k_shape = (batch * key_capacity, dim)
        k = k.transpose(0, 1).reshape(-1, dim).contiguous() if k_flat is None else k
        weights = weights.transpose(0, 1).reshape(-1, heads).contiguous()
        starts = torch.arange(batch, device=q.device, dtype=torch.int32).repeat_interleave(seq_len)
        starts = starts * key_capacity
        visible = ((torch.arange(seq_len, device=q.device) + 1) // ratio).clamp(max=key_capacity)
        visible = visible.repeat(batch).int()
        valid = torch.ones(batch * seq_len, device=q.device, dtype=torch.bool)
        max_keys, shape = key_capacity, (batch, seq_len)
    else:
        if compressed_layout is None or compressed_layout.ratio != ratio:
            raise ValueError("CSA2 indexer requires a matching THD compression layout")
        expected_k_shape = tuple(k.shape)
        starts = compressed_layout.cu_seqlens_padded[thd_layout.sequence_ids.clamp_min(0)].int()
        # A new tensor of this call: masked in place with MCORE_CSA2_COPY_KERNELS.
        visible = masked_fill_owned(
            (thd_layout.position_ids + 1) // ratio, ~thd_layout.valid_tokens, 0
        )
        visible = visible.int()
        valid, max_keys, shape = (
            thd_layout.valid_tokens,
            compressed_layout.max_seqlen,
            (q.shape[0],),
        )
    if k_flat is not None:
        if (
            k_flat.shape != expected_k_shape
            or k_flat.dtype != k.dtype
            or k_flat.device != k.device
            or not k_flat.is_contiguous()
        ):
            raise ValueError("CSA2 shared flat indexer K must match its projected keys")
        k = k_flat
    return CSA2IndexerInputs(
        q=q.contiguous(),
        k=k.contiguous(),
        weights=weights.contiguous(),
        ratio=ratio,
        starts=starts,
        visible=visible,
        valid=valid,
        max_keys=max_keys,
        key_capacity=key_capacity,
        output_shape=shape,
        candidates=candidates,
        thd_layout=thd_layout,
        compressed_layout=compressed_layout,
    )


def _chunk_rows(width: int) -> int:
    # A loss chunk has scores, teacher mass, and (in backward) score gradients.
    return min(_QUERY_CHUNK_SIZE, max(1, _SCORE_CHUNK_MAX_BYTES // (max(width, 1) * 12)))


def _reindex_chunk_rows(width: int) -> int:
    """Query rows per Reindex selection chunk: MCORE_CSA2_REINDEX_CHUNK_ROWS, else _chunk_rows."""
    if _REINDEX_CHUNK_ROWS is None:
        return _chunk_rows(width)
    # FP32 scores plus the radix's two int32 scratch words per score, within N / 128 times the
    # default's budget (multiplied first, so N = 128 gets exactly the default's 32 MiB).
    budget = _SCORE_CHUNK_MAX_BYTES * _REINDEX_CHUNK_ROWS // _QUERY_CHUNK_SIZE
    return min(_REINDEX_CHUNK_ROWS, max(1, budget // (max(width, 1) * 12)))


@torch.compile
def _compact_candidate_offsets(cu_q: Tensor, offsets: Tensor, ratio: int) -> Tensor:
    """Compute cuDNN's causal candidate prefixes from live device metadata."""
    lengths = cu_q[1:].to(torch.int64) - cu_q[:-1]
    starts = offsets.to(torch.int64)

    def count(length):
        quotient = torch.div(length, ratio, rounding_mode="floor")
        remainder = length - quotient * ratio
        return ratio * quotient * (quotient - 1) // 2 + quotient * (remainder + 1)

    counts = count(starts + lengths) - count(starts)
    return torch.cat((counts.new_zeros(1), counts.cumsum(0)))


@torch.no_grad()
def fused_compact_topk(inputs: CSA2IndexerInputs, topk: int, precision: str) -> Tensor:
    """Use cuDNN's compact BF16/MXFP8 scorer for unrestricted key selection.

    All layouts use the existing packed rows, including CP-local queries and
    global keys. Dispatch-local scratch and host-known bounds keep capture
    independent of live prefix values without a second workspace/cache API.
    BF16 retains bounded scoring on devices/frontends without compact support.
    THD padding rows get empty key spans (MCORE_CSA2_TOPK_PAD_SEGMENTS). MXFP8
    scores H32 natively unless MCORE_CSA2_MXFP8_NATIVE_H32=0 pads it to H64.
    """
    if precision not in ("bf16", "mxfp8"):
        raise ValueError("CSA2 compact selection precision must be bf16 or mxfp8")
    q, k, weights = inputs.q, inputs.k, inputs.weights
    width = min(topk, inputs.key_capacity)
    shape = (*inputs.output_shape, width)
    if q.shape[0] == 0 or k.shape[0] == 0 or width == 0 or inputs.max_keys == 0:
        return torch.full(shape, -1, dtype=torch.int32, device=q.device)
    fused_sparse_attention._ensure_dsa_namespace()
    compact = getattr(fused_sparse_attention._DSA, "indexer_forward_top_k_wrapper", None)
    if not callable(compact) or torch.cuda.get_device_capability(q.device)[0] < 10:
        if precision == "bf16":
            indices, _ = fused_candidate_blocks(
                inputs, topk_blocks=0, block_size=1, precision=precision, token_topk=topk
            )
            return indices
        raise RuntimeError("CSA2 MXFP8 selection requires cuDNN compact support and SM100 or later")
    heads = q.shape[-2]
    weights = (weights.float() * (q.shape[-1] ** -0.5 * heads**-0.5)).to(weights.dtype)
    if precision == "mxfp8" and mxfp8_selection_heads(heads) != heads:
        q = torch.nn.functional.pad(q, (0, 0, 0, 32))
        weights = torch.nn.functional.pad(weights, (0, 32))
    if _COMPACT_TOPK_PAD_SEGMENTS and inputs.thd_layout is not None:
        cu_q, cu_k, max_q, max_k, offsets = inputs.compact_topk_metadata
        # max_seqlen_q only sizes cuDNN's stage-1 grid of m-block tiles per segment.
        # Every segment lies within the local rows, so under CP they bound it more
        # tightly than the global max_q, and the padding segments add fewer empty
        # tiles. max_k keeps the global bound because causal offsets reach global keys.
        grid_q = min(max_q, q.shape[0])
    else:
        cu_q, cu_k, max_q, max_k = inputs.packed_metadata
        offsets = inputs.packed_causal_offsets
        grid_q = max_q
    # Odd r2 spans can have one more causal candidate than complete K groups.
    max_k = max(max_k, (max_q + inputs.ratio - 1) // inputs.ratio)
    precision_kwargs = {}
    if precision == "mxfp8":
        quantized = []
        for value, prefix, num_heads in ((q, cu_q, q.shape[-2]), (k, cu_k, 1)):
            scale_prefix = make_indexer_mxfp8_scale_cu_seqlens(prefix, num_heads)
            capacity = indexer_mxfp8_thd_scale_capacity(
                value.shape[0], prefix.numel() - 1, num_heads
            )
            scales = torch.empty(
                indexer_mxfp8_thd_scale_shape(capacity, num_heads, value.shape[-1]),
                dtype=torch.float8_e8m0fnu,
                device=value.device,
            )
            data, scales = quantize_indexer_mxfp8(
                value, cu_seqlens=prefix, cu_seqlens_scale_padded=scale_prefix, out_scale=scales
            )
            quantized.append((data, scales, scale_prefix))
        (q, qs, q_prefix), (k, ks, k_prefix) = quantized
        precision_kwargs.update(
            q_scale=qs,
            k_scale=ks,
            cu_seqlens_q_scale_padded=q_prefix,
            cu_seqlens_k_scale_padded=k_prefix,
        )
    result = compact(
        q,
        k.unsqueeze(1),
        weights,
        top_k=width,
        ratio=inputs.ratio,
        cu_seqlens_q=cu_q,
        cu_seqlens_k=cu_k,
        max_seqlen_q=grid_q,
        max_seqlen_k=max_k,
        q_causal_offsets=offsets,
        precision=precision,
        cand_buffer=torch.empty(q.shape[0] * max_k, dtype=torch.float32, device=q.device),
        cand_batch_offsets=_compact_candidate_offsets(cu_q, offsets, inputs.ratio),
        # cuDNN requires explicit stage-2 outputs during capture. Allocate them
        # in the caller's graph pool, not a module cache shared by in-flight slots.
        out_indices=torch.empty((q.shape[0], width), dtype=torch.int32, device=q.device),
        out_logits=torch.empty((q.shape[0], width), dtype=torch.float32, device=q.device),
        deterministic=True,
        return_softmax=False,
        topk_indices_global=False,
        **precision_kwargs,
    )
    indices = result["indices"]
    valid = (indices >= 0) & (indices < inputs.visible[:, None]) & inputs.valid[:, None]
    if inputs.thd_layout is not None:
        indices = indices + inputs.starts[:, None]
    sentinel = torch.iinfo(torch.int32).max
    indices = indices.masked_fill(~valid, sentinel).sort(-1).values
    return indices.masked_fill(indices == sentinel, -1).reshape(shape).contiguous()


if HAVE_TRITON:

    @triton.jit
    def _key_ids(
        ids,
        counts,
        starts,
        visible,
        row,
        cols,
        WIDTH: tl.constexpr,
        ID_WIDTH: tl.constexpr,
        MODE: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        """MODE 0: causal keys; 1: local blocks; 2/3: physical/local sparse Top-K."""
        start, length = tl.load(starts + row), tl.load(visible + row)
        if MODE == 1:
            slots = cols // BLOCK_SIZE
            count = tl.load(counts + row)
            block = tl.load(
                ids + row * ID_WIDTH + slots, (cols < WIDTH) & (slots < count), other=-1
            )
            local = block * BLOCK_SIZE + cols % BLOCK_SIZE
            valid = (cols < WIDTH) & (slots < count) & (block >= 0)
            valid = valid & (local < length)
            physical = start + local
        elif MODE == 2 or MODE == 3:
            physical = tl.load(ids + row * ID_WIDTH + cols, cols < WIDTH, other=-1)
            if MODE == 3:
                physical += start
            valid = (cols < WIDTH) & (physical >= start) & (physical < start + length)
        else:
            physical = start + cols
            valid = (cols < WIDTH) & (cols < length)
        return physical, valid

    @triton.jit
    def _score_kernel(
        q,
        k,
        weights,
        q_scale,
        k_scale,
        ids,
        counts,
        starts,
        visible,
        scores,
        Q_SCALE_STRIDE: tl.constexpr,
        K_SCALE_STRIDE: tl.constexpr,
        HEADS: tl.constexpr,
        DIM: tl.constexpr,
        STRIDE: tl.constexpr,
        WIDTH: tl.constexpr,
        ID_WIDTH: tl.constexpr,
        MODE: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        MXFP8: tl.constexpr,
        SCALE: tl.constexpr,
        ROUND_WEIGHTS: tl.constexpr,
        TILE_K: tl.constexpr,
    ):
        row = tl.program_id(0)
        cols = tl.program_id(1) * TILE_K + tl.arange(0, TILE_K)
        keys, valid = _key_ids(
            ids, counts, starts, visible, row, cols, WIDTH, ID_WIDTH, MODE, BLOCK_SIZE
        )
        h, d = tl.arange(0, HEADS), tl.arange(0, DIM)
        qv = tl.load(
            q + (row * HEADS + h[:, None]) * DIM + d[None, :], h[:, None] < HEADS, other=0.0
        )
        kv = tl.load(k + keys[None, :] * DIM + d[:, None], valid[None, :], other=0.0)
        if MXFP8:
            groups = tl.arange(0, DIM // 32)
            qs = tl.load(
                q_scale + (row * HEADS + h[:, None]) * Q_SCALE_STRIDE + groups[None, :],
                h[:, None] < HEADS,
                other=127,
            )
            ks = tl.load(
                k_scale + keys[:, None] * K_SCALE_STRIDE + groups[None, :],
                valid[:, None],
                other=127,
            )
            # Triton's SM100 scaled MMA lowering requires M >= 128. Use the
            # candidate-key axis as M and real H32/H64 as N, then transpose.
            # This avoids padding Q or silently emulating MXFP8 through BF16.
            dots = tl.trans(tl.dot_scaled(tl.trans(kv), ks, "e4m3", tl.trans(qv), qs, "e4m3"))
        else:
            dots = tl.dot(qv, kv)
        w = tl.load(weights + row * HEADS + h, h < HEADS, other=0.0).to(tl.float32) * SCALE
        if ROUND_WEIGHTS:
            w = w.to(tl.bfloat16).to(tl.float32)
        result = tl.sum(tl.maximum(dots, 0.0) * w[:, None], 0)
        tl.store(
            scores + row * STRIDE + cols, tl.where(valid, result, -float("inf")), cols < STRIDE
        )

    @triton.jit
    def _map_selected_kernel(
        slots,
        ids,
        counts,
        starts,
        visible,
        output,
        WIDTH: tl.constexpr,
        ID_WIDTH: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        TOPK: tl.constexpr,
        PHYSICAL: tl.constexpr,
        TILE: tl.constexpr,
    ):
        row, cols = tl.program_id(0), tl.arange(0, TILE)
        slot = tl.load(slots + row * TOPK + cols, cols < TOPK, other=-1)
        keys, valid = _key_ids(
            ids, counts, starts, visible, row, tl.maximum(slot, 0), WIDTH, ID_WIDTH, 1, BLOCK_SIZE
        )
        if not PHYSICAL:
            keys -= tl.load(starts + row)
        tl.store(output + row * TOPK + cols, tl.where((slot >= 0) & valid, keys, -1), cols < TOPK)

    @triton.jit
    def _teacher_lse_kernel(
        q,
        k,
        non_compressed_lse,
        ids,
        counts,
        starts,
        visible,
        lse,
        HEADS: tl.constexpr,
        DIM: tl.constexpr,
        WIDTH: tl.constexpr,
        ID_WIDTH: tl.constexpr,
        MODE: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        SCALE: tl.constexpr,
        TILE_H: tl.constexpr,
        TILE_K: tl.constexpr,
    ):
        # This launch spans the full flattened batch, before loss query chunking.
        row = tl.program_id(0).to(tl.int64)
        h = tl.program_id(1) * TILE_H + tl.arange(0, TILE_H)
        d = tl.arange(0, DIM)
        qv = tl.load(q + (row * HEADS + h[:, None]) * DIM + d[None, :], h[:, None] < HEADS, other=0)
        maximum = tl.load(non_compressed_lse + row * HEADS + h, h < HEADS, other=-float("inf"))
        denom = tl.where(maximum > -float("inf"), 1.0, 0.0)
        for start in range(0, tl.cdiv(WIDTH, TILE_K)):
            cols = start * TILE_K + tl.arange(0, TILE_K)
            keys, valid = _key_ids(
                ids, counts, starts, visible, row, cols, WIDTH, ID_WIDTH, MODE, BLOCK_SIZE
            )
            kv = tl.load(k + keys[None, :].to(tl.int64) * DIM + d[:, None], valid[None, :], other=0)
            logits = tl.where(valid[None, :], tl.dot(qv, kv) * SCALE, -float("inf"))
            new_max = tl.maximum(maximum, tl.max(logits, 1))
            old_scale = tl.where(maximum > -float("inf"), tl.exp(maximum - new_max), 0.0)
            denom = denom * old_scale + tl.sum(
                tl.where(valid[None, :], tl.exp(logits - new_max[:, None]), 0.0), 1
            )
            maximum = new_max
        tl.store(
            lse + row * HEADS + h,
            tl.where(denom > 0, maximum + tl.log(denom), -float("inf")),
            h < HEADS,
        )

    @triton.jit
    def _teacher_target_kernel(
        q,
        k,
        lse,
        ids,
        counts,
        starts,
        visible,
        target,
        HEADS: tl.constexpr,
        DIM: tl.constexpr,
        STRIDE: tl.constexpr,
        WIDTH: tl.constexpr,
        ID_WIDTH: tl.constexpr,
        MODE: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        SCALE: tl.constexpr,
        TILE_H: tl.constexpr,
        TILE_K: tl.constexpr,
    ):
        row = tl.program_id(0)
        cols = tl.program_id(1) * TILE_K + tl.arange(0, TILE_K)
        keys, valid = _key_ids(
            ids, counts, starts, visible, row, cols, WIDTH, ID_WIDTH, MODE, BLOCK_SIZE
        )
        d = tl.arange(0, DIM)
        kv = tl.load(k + keys[None, :] * DIM + d[:, None], valid[None, :], other=0)
        result = tl.full((TILE_K,), 0.0, tl.float32)
        for head_start in range(0, tl.cdiv(HEADS, TILE_H)):
            h = head_start * TILE_H + tl.arange(0, TILE_H)
            qv = tl.load(
                q + (row * HEADS + h[:, None]) * DIM + d[None, :], h[:, None] < HEADS, other=0
            )
            denom = tl.load(lse + row * HEADS + h, h < HEADS, other=0.0)
            probs = tl.exp(tl.dot(qv, kv) * SCALE - denom[:, None])
            result += tl.sum(tl.where((h[:, None] < HEADS) & valid[None, :], probs, 0.0), 0)
        tl.store(target + row * STRIDE + cols, result, cols < STRIDE)

    @triton.jit
    def _loss_kernel(
        scores,
        target,
        stats,
        losses,
        divisor,
        STRIDE: tl.constexpr,
        COEFFICIENT: tl.constexpr,
        TILE: tl.constexpr,
    ):
        """Stable log-softmax and the same unclamped-target KL as native DSA."""
        row = tl.program_id(0)
        offsets = tl.arange(0, TILE)
        maximum = tl.full((), -float("inf"), tl.float32)
        denom, mass = tl.full((), 0.0, tl.float32), tl.full((), 0.0, tl.float32)
        for start in range(0, tl.cdiv(STRIDE, TILE)):
            cols = start * TILE + offsets
            score = tl.load(scores + row * STRIDE + cols, cols < STRIDE, other=-float("inf"))
            valid = score > -float("inf")
            next_max = tl.maximum(maximum, tl.max(score, 0))
            denom = denom * tl.where(maximum > -float("inf"), tl.exp(maximum - next_max), 0.0)
            denom += tl.sum(tl.where(valid, tl.exp(score - next_max), 0.0), 0)
            mass += tl.sum(tl.load(target + row * STRIDE + cols, cols < STRIDE, other=0.0), 0)
            maximum = next_max
        logsum = tl.where(denom > 0, maximum + tl.log(denom), 0.0)
        safe_mass = tl.maximum(mass, 1.1754943508222875e-38)
        loss = tl.full((), 0.0, tl.float32)
        for start in range(0, tl.cdiv(STRIDE, TILE)):
            cols = start * TILE + offsets
            score = tl.load(scores + row * STRIDE + cols, cols < STRIDE, other=-float("inf"))
            t = tl.load(target + row * STRIDE + cols, cols < STRIDE, other=0.0) / safe_mass
            term = t * (tl.log(tl.maximum(t, 1.0e-10)) - (score - logsum))
            loss += tl.sum(tl.where(score > -float("inf"), term, 0.0), 0)
        tl.store(stats + row * 3, logsum)
        tl.store(stats + row * 3 + 1, safe_mass)
        tl.store(stats + row * 3 + 2, mass / safe_mass)
        tl.store(losses + row, loss * COEFFICIENT / tl.maximum(tl.load(divisor), 1.0))

    @triton.jit
    def _loss_grad_kernel(
        scores,
        target,
        stats,
        divisor,
        grad_loss,
        grad_scores,
        STRIDE: tl.constexpr,
        COEFFICIENT: tl.constexpr,
        TILE: tl.constexpr,
    ):
        row, cols = tl.program_id(0), tl.program_id(1) * TILE + tl.arange(0, TILE)
        score = tl.load(scores + row * STRIDE + cols, cols < STRIDE, other=-float("inf"))
        t = tl.load(target + row * STRIDE + cols, cols < STRIDE, other=0.0)
        logsum, mass = tl.load(stats + row * 3), tl.load(stats + row * 3 + 1)
        target_sum = tl.load(stats + row * 3 + 2)
        scale = COEFFICIENT * tl.load(grad_loss) / tl.maximum(tl.load(divisor), 1.0)
        grad = (tl.exp(score - logsum) * target_sum - t / mass) * scale
        tl.store(grad_scores + row * STRIDE + cols, grad, cols < STRIDE)

    @triton.jit
    def _score_backward_kernel(
        q,
        k,
        weights,
        ids,
        counts,
        starts,
        visible,
        grad_scores,
        dq,
        dk,
        dw,
        HEADS: tl.constexpr,
        DIM: tl.constexpr,
        STRIDE: tl.constexpr,
        WIDTH: tl.constexpr,
        ID_WIDTH: tl.constexpr,
        MODE: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        SCALE: tl.constexpr,
        TILE_K: tl.constexpr,
    ):
        row = tl.program_id(0)
        cols = tl.program_id(1) * TILE_K + tl.arange(0, TILE_K)
        keys, valid = _key_ids(
            ids, counts, starts, visible, row, cols, WIDTH, ID_WIDTH, MODE, BLOCK_SIZE
        )
        h, d = tl.arange(0, HEADS), tl.arange(0, DIM)
        qv = tl.load(q + (row * HEADS + h[:, None]) * DIM + d[None, :])
        kv = tl.load(k + keys[None, :] * DIM + d[:, None], valid[None, :], other=0)
        dots = tl.dot(qv, kv)
        ds = tl.load(grad_scores + row * STRIDE + cols, valid, other=0.0)
        w = tl.load(weights + row * HEADS + h).to(tl.float32) * SCALE
        ddot = tl.where(dots > 0.0, w[:, None] * ds[None, :], 0.0)
        # Keep score derivatives and repeated K contributions in FP32. Casting
        # ddot to BF16 would change the auxiliary objective's backward math.
        grad_q = tl.dot(ddot, tl.trans(kv).to(tl.float32), input_precision="tf32x3")
        grad_k = tl.dot(tl.trans(ddot), qv.to(tl.float32), input_precision="tf32x3")
        grad_w = tl.sum(tl.maximum(dots, 0.0) * ds[None, :], 1) * SCALE
        tl.atomic_add(dq + (row * HEADS + h[:, None]) * DIM + d[None, :], grad_q, sem="relaxed")
        tl.atomic_add(dk + keys[:, None] * DIM + d[None, :], grad_k, valid[:, None], sem="relaxed")
        tl.atomic_add(dw + row * HEADS + h, grad_w, sem="relaxed")

    @triton.jit
    def _sparse_loss_slots_kernel(
        ids,
        counts,
        starts,
        visible,
        slots,
        WIDTH: tl.constexpr,
        ID_WIDTH: tl.constexpr,
        STRIDE: tl.constexpr,
        TILE: tl.constexpr,
    ):
        """Store the keys MODE 2 supervises as cuDNN slots, -1 elsewhere and in the tail."""
        row = tl.program_id(0)
        cols = tl.arange(0, TILE)
        keys, valid = _key_ids(ids, counts, starts, visible, row, cols, WIDTH, ID_WIDTH, 2, 1)
        tl.store(slots + row * STRIDE + cols, tl.where(valid, keys, -1), cols < STRIDE)


def _score_chunk(
    q: Tensor,
    k: Tensor,
    weights: Tensor,
    ids: Tensor,
    counts: Tensor,
    starts: Tensor,
    visible: Tensor,
    *,
    width: int,
    stride: int,
    mode: int,
    block_size: int,
    selection: bool = False,
    q_scale: Tensor | None = None,
    k_scale: Tensor | None = None,
) -> Tensor:
    scores = torch.empty((q.shape[0], stride), dtype=torch.float32, device=q.device)
    tile_k = 128 if q_scale is not None else 64
    _score_kernel[(q.shape[0], triton.cdiv(stride, tile_k))](
        q,
        k,
        weights,
        q_scale,
        k_scale,
        ids,
        counts,
        starts,
        visible,
        scores,
        q_scale.stride(0) if q_scale is not None else 0,
        k_scale.stride(0) if k_scale is not None else 0,
        q.shape[-2],
        q.shape[-1],
        stride,
        width,
        ids.shape[-1],
        mode,
        block_size,
        q_scale is not None,
        q.shape[-1] ** -0.5 * q.shape[-2] ** -0.5,
        selection,
        tile_k,
    )
    return scores


@torch.no_grad()
def fused_candidate_topk(inputs: CSA2IndexerInputs, topk: int, precision: str) -> Tensor:
    """Score only candidate blocks and select sorted local/physical key positions."""
    if not HAVE_TRITON or not inputs.q.is_cuda:
        raise RuntimeError("Fused CSA2 Reindex requires CUDA and Triton")
    if precision not in ("bf16", "mxfp8"):
        raise ValueError("CSA2 Reindex precision must be bf16 or mxfp8")
    if inputs.candidates is None:
        raise ValueError("Candidate-aware Reindex requires compact candidate blocks")
    q, k, w = inputs.q, inputs.k, inputs.weights
    starts, visible, shape = inputs.starts, inputs.visible, inputs.output_shape
    if q.dtype != torch.bfloat16 or k.dtype != q.dtype or w.dtype != q.dtype:
        raise ValueError("CSA2 Reindex projections must be BF16")
    if q.shape[-2] not in (32, 64) or q.shape[-1] != 128:
        raise ValueError("Fused CSA2 Reindex requires H32/H64 and D128")
    topk = min(topk, inputs.key_capacity)
    output = torch.full((*shape, topk), -1, dtype=torch.int32, device=q.device)
    candidate = inputs.candidates
    width = candidate.indices.shape[-1] * candidate.block_size
    if q.shape[0] == 0 or k.shape[0] == 0 or width == 0 or topk == 0:
        return output
    ids = candidate.indices.reshape(q.shape[0], -1).contiguous()
    counts = candidate.lengths.reshape(-1).contiguous()
    stride = triton.cdiv(max(width, topk), 8) * 8
    flat_output = output.reshape(q.shape[0], topk)
    kernel_k, k_scale = quantize_indexer_mxfp8_logical(k) if precision == "mxfp8" else (k, None)
    chunk_rows = _reindex_chunk_rows(stride)
    for start in range(0, q.shape[0], chunk_rows):
        end = min(start + chunk_rows, q.shape[0])
        kernel_q, q_scale = (
            quantize_indexer_mxfp8_logical(q[start:end])
            if precision == "mxfp8"
            else (q[start:end], None)
        )
        scores = _score_chunk(
            kernel_q,
            kernel_k,
            w[start:end],
            ids[start:end],
            counts[start:end],
            starts[start:end],
            visible[start:end],
            width=width,
            stride=stride,
            mode=1,
            block_size=candidate.block_size,
            selection=True,
            q_scale=q_scale,
            k_scale=k_scale,
        )
        slots, _ = select_compact_positions(
            scores, torch.full_like(counts[start:end], stride), topk
        )
        _map_selected_kernel[(end - start,)](
            slots,
            ids[start:end],
            counts[start:end],
            starts[start:end],
            visible[start:end],
            flat_output[start:end],
            width,
            ids.shape[-1],
            candidate.block_size,
            topk,
            inputs.thd_layout is not None,
            triton.next_power_of_2(topk),
        )
        del scores, slots
    return output


def _target_chunk(
    q: Tensor,
    k: Tensor,
    lse: Tensor,
    ids: Tensor,
    counts: Tensor,
    starts: Tensor,
    visible: Tensor,
    *,
    width: int,
    stride: int,
    mode: int,
    block_size: int,
    scale: float,
) -> Tensor:
    target = torch.empty((q.shape[0], stride), dtype=torch.float32, device=q.device)
    _teacher_target_kernel[(q.shape[0], triton.cdiv(stride, 64))](
        q,
        k,
        lse,
        ids,
        counts,
        starts,
        visible,
        target,
        q.shape[1],
        q.shape[2],
        stride,
        width,
        ids.shape[-1],
        mode,
        block_size,
        scale,
        32,
        64,
        num_stages=1,
    )
    return target


def _precompute_indexer_loss(
    q,
    k,
    weights,
    teacher_q,
    teacher_k,
    lse,
    ids,
    counts,
    starts,
    visible,
    divisor,
    options,
    *,
    full_lse=False,
):
    """Consume each score/target tile once for KL and unit-loss gradients.

    Only dK needs a full FP32 accumulator. dQ/dW accumulate within one query
    chunk, then round to their input dtype. Retain gradients instead of teacher
    tensors, projections, scores or targets until the main backward.
    """
    width, mode, block_size, scale, coefficient = options
    stride = triton.cdiv(width, 8) * 8
    rows = q.shape[0]
    if rows == 0 or k.shape[0] == 0 or width == 0:
        return q.new_zeros((), dtype=torch.float32), tuple(
            torch.zeros_like(t) for t in (q, k, weights)
        )
    if not full_lse:
        full = torch.empty_like(lse)
        _teacher_lse_kernel[(rows, triton.cdiv(teacher_q.shape[1], 16))](
            teacher_q,
            teacher_k,
            lse,
            ids,
            counts,
            starts,
            visible,
            full,
            teacher_q.shape[1],
            teacher_q.shape[2],
            width,
            ids.shape[-1],
            mode,
            block_size,
            scale,
            16,
            64,
            num_stages=1,
        )
        lse = full
    losses = torch.empty((rows,), device=q.device, dtype=torch.float32)
    dq, dw = torch.empty_like(q), torch.empty_like(weights)
    dk = torch.zeros_like(k, dtype=torch.float32)
    unit = q.new_ones((), dtype=torch.float32)
    for start in range(0, rows, _chunk_rows(stride)):
        end = min(start + _chunk_rows(stride), rows)
        bounds = (ids[start:end], counts[start:end], starts[start:end], visible[start:end])
        scores = _score_chunk(
            q[start:end],
            k,
            weights[start:end],
            *bounds,
            width=width,
            stride=stride,
            mode=mode,
            block_size=block_size,
        )
        target = _target_chunk(
            teacher_q[start:end],
            teacher_k,
            lse[start:end],
            *bounds,
            width=width,
            stride=stride,
            mode=mode,
            block_size=block_size,
            scale=scale,
        )
        stats = torch.empty((end - start, 3), device=q.device, dtype=torch.float32)
        _loss_kernel[(end - start,)](
            scores, target, stats, losses[start:end], divisor, stride, coefficient, 1024
        )
        # Turn the score tile into dScore while its target and row stats are live.
        _loss_grad_kernel[(end - start, triton.cdiv(stride, 1024))](
            scores, target, stats, divisor, unit, scores, stride, coefficient, 1024
        )
        del target, stats
        dq_chunk = torch.zeros_like(q[start:end], dtype=torch.float32)
        dw_chunk = torch.zeros_like(weights[start:end], dtype=torch.float32)
        _score_backward_kernel[(end - start, triton.cdiv(width, 64))](
            q[start:end],
            k,
            weights[start:end],
            *bounds,
            scores,
            dq_chunk,
            dk,
            dw_chunk,
            q.shape[1],
            q.shape[2],
            stride,
            width,
            ids.shape[-1],
            mode,
            block_size,
            q.shape[-1] ** -0.5 * q.shape[-2] ** -0.5,
            64,
        )
        dq[start:end].copy_(dq_chunk)
        dw[start:end].copy_(dw_chunk)
        del scores, dq_chunk, dw_chunk
    return losses.sum(), (dq, dk.to(k.dtype), dw)


_CUDNN_INDEXER_LOSS_FALLBACKS: set = set()


@lru_cache(maxsize=None)
def _cudnn_loss_wrappers_available() -> bool:
    try:
        fused_sparse_attention._ensure_dsa_namespace()
        dsa = fused_sparse_attention._DSA
        names = (
            "sparse_indexer_score_recompute_wrapper",
            "sparse_attn_score_recompute_wrapper",
            "indexer_backward_wrapper",
        )
        return all(callable(getattr(dsa, name, None)) for name in names)
    except Exception:
        # DSA imports each wrapper's cutlass-DSL module on first access and, unlike cudnn's
        # top-level lazy import, does not turn its failures (e.g. a RuntimeError from a broken
        # DSL install) into ImportError. Any of them keeps the Triton objective.
        return False


def _cudnn_indexer_loss_unsupported(
    q, k, weights, teacher_q, teacher_k, lse, ids, options
) -> str | None:
    """Return why _precompute_indexer_loss_cudnn cannot take these inputs, or None."""
    width = options[0]
    rows, heads, dim = q.shape
    if not (q.is_cuda and HAVE_TRITON) or torch.cuda.get_device_capability(q.device)[0] != 10:
        # cuDNN-FE 1.29 builds these tcgen05 kernels only for SM100/SM103/SM107 (_ARCH_MAP in
        # deepseek_sparse_attention/utils/compiler.py). Its own SM >= 10 check admits SM11x and
        # SM12x, which then raise in cute.compile.
        return "requires CUDA SM10x and Triton"
    if not _cudnn_loss_wrappers_available():
        return "requires cuDNN-FE DSA score recompute and indexer backward"
    if rows == 0 or k.shape[0] == 0 or teacher_k.shape[0] == 0 or width == 0:
        return "empty rows, keys or Top-K"
    if any(t.dtype != torch.bfloat16 for t in (q, k, weights, teacher_q, teacher_k)):
        return "requires BF16 indexer projections and teacher Q/KV"
    if lse.dtype != torch.float32:
        return "requires an FP32 teacher LSE"
    if dim != 128 or heads != 32:
        # The predict wrapper takes no score scale, so W is pre-scaled in BF16. Only H32 D128
        # (scale 128^-0.5 * 32^-0.5 = 2^-6) makes that exact; H64 keeps Triton's FP32 scale.
        return "requires an H32 D128 indexer"
    if teacher_q.shape[1] not in (64, 128) or teacher_q.shape[2] not in (512, 576):
        return "requires a 64/128-head teacher with head dim 512 or 576"
    if ids.shape[-1] != width or width > _CUDNN_LOSS_MAX_SLOTS:
        return f"requires at most {_CUDNN_LOSS_MAX_SLOTS} Top-K slots"
    return None


def _use_cudnn_indexer_loss(
    q, k, weights, teacher_q, teacher_k, lse, ids, counts, starts, visible, divisor, options
) -> bool:
    """Whether the cuDNN sparse objective takes these inputs; warns once per fallback reason."""
    reason = _cudnn_indexer_loss_unsupported(q, k, weights, teacher_q, teacher_k, lse, ids, options)
    if reason is not None and reason not in _CUDNN_INDEXER_LOSS_FALLBACKS:
        _CUDNN_INDEXER_LOSS_FALLBACKS.add(reason)
        warnings.warn(f"MCORE_CSA2_CUDNN_INDEXER_LOSS keeps the Triton indexer loss: {reason}")
    return reason is None


def _precompute_indexer_loss_cudnn(
    q, k, weights, teacher_q, teacher_k, lse, ids, counts, starts, visible, divisor, options
):
    """Sparse (MODE 2) objective of _precompute_indexer_loss(full_lse=True) on cuDNN-FE DSA.

    Mirrors the V4 CSA path in one launch chain per layer. All rows form one fake
    batch, so the physical ids index the flat indexer K and teacher KV directly
    (global ids; no causal offsets) for THD, SBHD and CP alike. Sparse indexer
    score recompute gives the predict softmax, sparse attention score recompute
    the L1-normalized teacher over the same slots (``lse`` already includes the
    FlashMLA window/Top-K mass and the sink), sparse_kl_loss the KL, and indexer
    backward the unit-loss Q/K/W gradients. Slots MODE 2 does not supervise
    (out-of-span ids, THD padding rows, the 128-slot tail) become -1, which every
    kernel masks; rows without a supervised slot get zero loss and gradients.
    Shapes are host-known and nothing reads device values, so the chain can be
    captured in a CUDA graph.
    """
    width, _, _, scale, coefficient = options
    rows, heads, dim = q.shape
    stride = triton.cdiv(width, _CUDNN_LOSS_BLOCK) * _CUDNN_LOSS_BLOCK
    slots = torch.empty((1, rows, stride), dtype=torch.int32, device=q.device)
    _sparse_loss_slots_kernel[(rows,)](
        ids,
        counts,
        starts,
        visible,
        slots,
        width,
        ids.shape[-1],
        stride,
        triton.next_power_of_2(stride),
    )
    fused_sparse_attention._ensure_dsa_namespace()
    dsa = fused_sparse_attention._DSA
    # Triton's SCALE; it rounds to exactly 2^-6 in FP32 for H32 D128.
    index_scale = dim**-0.5 * heads**-0.5
    predict = dsa.sparse_indexer_score_recompute_wrapper(
        q.unsqueeze(0),
        k.unsqueeze(0),
        # The wrapper has no score scale; a power-of-two W scale is exact in BF16.
        (weights * index_scale).unsqueeze(0),
        slots,
        qhead_per_kv_head=heads,
        topk_indices_global=True,
    )["predict"]
    target = dsa.sparse_attn_score_recompute_wrapper(
        teacher_q.unsqueeze(0),
        teacher_k.unsqueeze(0),
        lse.unsqueeze(0),
        slots,
        scale,
        qhead_per_kv_head=teacher_q.shape[1],
        topk_indices_global=True,
    )["target"]
    divisor = divisor.float().clamp_min(1)
    # Read target before indexer backward overwrites it with the score gradient.
    loss = sparse_kl_loss(
        target, predict, slots, coefficient, calculate_per_token_loss=True, loss_divisor=divisor
    )
    # cuDNN scales the score gradient by coefficient / rows * grad_loss. A device-side
    # grad_loss of rows / divisor gives Triton's coefficient / divisor without a sync.
    row_scale = divisor.new_full((1,), float(rows)).div_(divisor)
    if heads < 64:
        # cuDNN-FE 1.29 indexer backward needs 64 heads. Zero Q heads score 0, which closes
        # their ReLU gate: they add nothing to dK, and their dQ/dW are dropped below.
        q = torch.nn.functional.pad(q, (0, 0, 0, 64 - heads))
        weights = torch.nn.functional.pad(weights, (0, 64 - heads))
    grads = dsa.indexer_backward_wrapper(
        q.unsqueeze(0),
        weights.unsqueeze(0),
        k.unsqueeze(0),
        target,
        predict,
        slots,
        grad_loss=row_scale,
        sm_scale=index_scale,
        loss_coeff=coefficient,
        block_I=_CUDNN_LOSS_BLOCK,
    )
    dq = grads["d_index_q"][0, :, :heads].contiguous()
    dw = grads["d_weights"][0, :, :heads].contiguous()
    return loss, (dq, grads["d_index_k"][0], dw)


class _CSA2IndexerLoss(torch.autograd.Function):
    """V4-style eager indexer backward, retaining only unit-loss gradients."""

    @staticmethod
    def forward(
        ctx,
        q,
        k,
        weights,
        teacher_q,
        teacher_k,
        lse,
        ids,
        counts,
        starts,
        visible,
        divisor,
        options,
    ):
        """Evaluate the objective and retain its unscaled indexer gradients."""
        loss, gradients = _precompute_indexer_loss(
            q, k, weights, teacher_q, teacher_k, lse, ids, counts, starts, visible, divisor, options
        )
        ctx.save_for_backward(*gradients)
        return loss

    @staticmethod
    def backward(ctx, grad_loss):
        """Scale the saved indexer gradients by the upstream loss gradient."""
        return *(g * grad_loss for g in ctx.saved_tensors), *([None] * 9)


class _CSA2IndexerSparseAttn(torch.autograd.Function):
    """Joint attention/KL forward with V4-style eager indexer gradients.

    Keep the producer's local/global KV tensors, not a concatenated KV allocation
    per consumer. The same shared global storage is reused by every layer and
    concatenated only while a forward or backward kernel is running. With
    ``kv_buffer`` (MCORE_CSA2_SHARED_KV), the kernels read a buffer whose tail
    already holds ``global_kv``, and forward and backward copy only ``local`` into
    its head (see packed_sparse_attention.CSASharedKVSparseAttnFunc). With
    ``index_metadata`` (MCORE_CSA2_REUSE_INDICES), the backward's indices, lengths
    and padding-row list are shared with the index source's other consumers.
    """

    @staticmethod
    def forward(
        ctx,
        q,
        local,
        global_kv,
        sink,
        iq,
        ik,
        weights,
        window,
        indices,
        topk_length,
        q_padding_mask,
        starts,
        visible,
        divisor,
        ids,
        counts,
        options,
        query_shape,
        out_rope=None,
        kv_buffer=None,
        index_metadata=None,
    ):
        """Evaluate sparse attention and its detached teacher objective."""
        width, mode, block_size, scale, coefficient = options
        if kv_buffer is None:
            kv = torch.cat((local, global_kv))
        else:
            if kv_buffer.shape != (
                local.shape[0] + global_kv.shape[0],
                *global_kv.shape[1:],
            ) or not (kv_buffer.dtype == local.dtype == global_kv.dtype):
                raise ValueError(
                    "The shared KV buffer must hold the local rows, then the global rows, "
                    "in their dtype"
                )
            kv = kv_buffer
            # MCORE_CSA2_COPY_KERNELS: a copy kernel instead of a memcpy node.
            copy_into_(kv[: local.shape[0]], local)
        out, lse, _ = fused_sparse_attention._csa_fwd_flash_mla(
            q, kv, indices, scale, attn_sink=sink, topk_length=topk_length
        )
        del kv
        with forward_range("indexer_loss"):
            # Sparse supervision has exactly the main attention's support. FlashMLA
            # returns natural-log LSE excluding sink, matching V4's Path B contract.
            sparse = mode == 2
            teacher_q, teacher_lse = q, lse
            if query_shape is not None:
                seq_len, batch = query_shape
                teacher_q = (
                    q.reshape(seq_len, batch, q.shape[1], q.shape[2])
                    .transpose(0, 1)
                    .reshape(-1, q.shape[1], q.shape[2])
                    .contiguous()
                )
                teacher_lse = (
                    lse.reshape(seq_len, batch, -1)
                    .transpose(0, 1)
                    .reshape(-1, lse.shape[-1])
                    .contiguous()
                )
            teacher_lse = (
                torch.logaddexp(teacher_lse, sink.unsqueeze(0))
                if sparse
                else fused_csa_window_lse(teacher_q, local, sink, window, scale)
            )
            loss_args = (
                iq,
                ik,
                weights,
                teacher_q,
                global_kv,
                teacher_lse,
                ids,
                counts,
                starts,
                visible,
                divisor,
                options,
            )
            if sparse and _CUDNN_INDEXER_LOSS and _use_cudnn_indexer_loss(*loss_args):
                loss, gradients = _precompute_indexer_loss_cudnn(*loss_args)
            else:
                loss, gradients = _precompute_indexer_loss(*loss_args, full_lse=sparse)
        if topk_length is not None:
            if index_metadata is None:
                indices = indices.clamp_min(0)
                # clone and masked_fill_, or one torch.where (MCORE_CSA2_COPY_KERNELS).
                topk_length = lengths_with_padding_rows(topk_length, q_padding_mask)
            else:
                indices = index_metadata.backward_indices(indices)
                topk_length = index_metadata.backward_length()
        ctx.pad_rows = None
        if q_padding_mask is not None:
            if SPARSE_PAD_ZERO and out.is_contiguous():
                # Touch only the padding rows; backward reuses their indices.
                ctx.pad_rows = (
                    padding_rows(q_padding_mask)
                    if index_metadata is None
                    else index_metadata.pad_rows()
                )
                zero_rows_(out, *ctx.pad_rows)
            else:
                out.masked_fill_(q_padding_mask[:, None, None], 0)
        if out_rope is not None:
            out_rope.apply_(out)
        ctx.out_rope = out_rope
        ctx.kv_buffer = kv_buffer
        ctx.num_forward_inputs = len(ctx.needs_input_grad)
        ctx.save_for_backward(
            q, local, global_kv, sink, indices, topk_length, q_padding_mask, out, lse, *gradients
        )
        ctx.scale = scale
        ctx.set_materialize_grads(False)
        return out, loss

    @staticmethod
    def backward(ctx, grad_out, grad_loss):
        """Combine attention gradients and the saved indexer gradients."""
        q, local, global_kv, sink, indices, topk_length, q_padding_mask, out, lse, diq, dik, dw = (
            ctx.saved_tensors
        )
        dq = dlocal = dglobal = dsink = None
        if grad_out is not None:
            if ctx.kv_buffer is None:
                kv = torch.cat((local, global_kv))
            else:
                # Other consumers have written their local KV into the head since forward.
                kv = ctx.kv_buffer
                copy_into_(kv[: local.shape[0]], local)
            restore = ()
            restore_fused = None
            if q_padding_mask is not None:
                with forward_range("pad_mask.bwd"):
                    if SPARSE_PAD_ZERO and FUSED_PAD_MASK and q.is_cuda:
                        # The same writes in three launches, the restore included.
                        grad_out, lse, restore_fused = zero_backward_padding_rows_(
                            q, grad_out, lse, *(ctx.pad_rows or padding_rows(q_padding_mask))
                        )
                    elif SPARSE_PAD_ZERO:
                        rows, keep = ctx.pad_rows or padding_rows(q_padding_mask)
                        if q.is_contiguous():
                            # mla_up_proj recompute refills q, zeroed in place by csa2, with raw
                            # padding rows, which backward scores against lse 0 (exp can overflow).
                            zero_rows_(q, rows, keep)
                        # Zero grad_out/lse padding rows in place for the kernel and restore them
                        # after it: the incoming gradient may be shared with another autograd
                        # consumer, and lse is this Function's saved tensor.
                        grad_out, lse = grad_out.contiguous(), lse.contiguous()
                        restore = tuple((t, save_rows(t, rows)) for t in (grad_out, lse))
                        zero_rows_(grad_out, rows, keep)
                        zero_rows_(lse, rows, keep)
                    else:
                        grad_out = grad_out.masked_fill(q_padding_mask[:, None, None], 0)
                        lse = lse.masked_fill(q_padding_mask[:, None], 0)
            out, grad_out = undo_output_rope_for_backward(ctx.out_rope, out, grad_out)
            dq, dkv, dsink = fused_sparse_attention._csa_sparse_attention_backward(
                q, kv, out, grad_out, lse, sink, indices, ctx.scale, topk_length=topk_length
            )
            for tensor, saved in restore:
                restore_rows_(tensor, rows, saved)
            if restore_fused is not None:
                restore_fused()
            dlocal, dglobal = dkv.split((local.shape[0], global_kv.shape[0]))
        gradients = (
            (None, None, None)
            if grad_loss is None
            else tuple(g * grad_loss for g in (diq, dik, dw))
        )
        return (dq, dlocal, dglobal, dsink, *gradients, *([None] * 14))[: ctx.num_forward_inputs]


def fused_csa2_indexer_sparse_attn(
    inputs: CSA2IndexerInputs,
    query: Tensor,
    local_kv: Tensor,
    global_kv: Tensor,
    attn_sink: Tensor,
    window_indices: Tensor | None,
    global_indices: Tensor,
    softmax_scale: float,
    loss_coeff: float,
    sparse_loss: bool,
    calculate_per_token_loss: bool = False,
    *,
    global_kv_flat: Tensor | None = None,
    attention_indices: Tensor | None = None,
    attention_topk_length: Tensor | None = None,
    q_padding_mask: Tensor | None = None,
    out_rope: OutputRopeParams | None = None,
    kv_buffer: Tensor | None = None,
    index_metadata: "SparseIndexMetadata | None" = None,
) -> tuple[Tensor, Tensor]:
    """Keep V4 attention layout; pack the detached teacher only for the loss work.

    Returning a view of the kernel output avoids retaining a second full output
    allocation for the following projection, especially at SBHD batch > 1.
    THD sparse loss reuses the main attention LSE and can omit ``window_indices``
    when final ``attention_indices`` have already been built.

    ``kv_buffer`` (THD only, MCORE_CSA2_SHARED_KV) holds ``[local rows; global rows]``
    with the global rows already written. ``index_metadata`` (MCORE_CSA2_REUSE_INDICES,
    a packed_sparse_attention.SparseIndexMetadata) supplies the compact attention
    indices, lengths and padding mask in place of the three arguments.
    """
    if window_indices is None and (
        inputs.thd_layout is None or not sparse_loss or attention_indices is None
    ):
        raise ValueError("Only THD sparse loss with final attention indices can omit the window.")
    iq, ik, w = inputs.q, inputs.k, inputs.weights
    starts, visible, valid = inputs.starts, inputs.visible, inputs.valid
    max_keys = inputs.max_keys
    if inputs.thd_layout is None:
        seq_len, batch, heads, dim = query.shape
        q = query.reshape(-1, heads, dim)
        local = local_kv.transpose(0, 1).reshape(-1, dim).contiguous()
        global_flat = (
            global_kv.transpose(0, 1).reshape(-1, dim).contiguous()
            if global_kv_flat is None
            else global_kv_flat
        )
        window = window_indices.reshape(iq.shape[0], -1)
        offset = torch.arange(batch, device=q.device).repeat_interleave(seq_len) * seq_len
        window = torch.where(window >= 0, window + offset[:, None], -1).int()
        topk = global_indices.reshape(iq.shape[0], -1)
        topk = torch.where(topk >= 0, topk + starts[:, None], -1).int()
    else:
        q, local = query.contiguous(), local_kv.contiguous()
        global_flat = global_kv.squeeze(1) if global_kv_flat is None else global_kv_flat
        window = None if window_indices is None else window_indices.contiguous()
        topk = global_indices.contiguous()
    counts = visible
    if sparse_loss:
        ids, width, mode, block_size = topk, topk.shape[-1], 2, 1
    elif inputs.candidates is not None:
        candidate = inputs.candidates
        ids = candidate.indices.reshape(iq.shape[0], -1).contiguous()
        counts = candidate.lengths.reshape(-1).contiguous()
        width, mode, block_size = ids.shape[-1] * candidate.block_size, 1, candidate.block_size
    else:
        ids = torch.empty((iq.shape[0], 0), dtype=torch.int32, device=q.device)
        width, mode, block_size = max_keys, 0, 1
    divisor = inputs.loss_divisor(calculate_per_token_loss)
    if index_metadata is not None:
        attention_indices = index_metadata.indices
        attention_topk_length = index_metadata.topk_length
        q_padding_mask = index_metadata.q_padding_mask
    if kv_buffer is not None and inputs.thd_layout is None:
        raise ValueError("The shared KV buffer requires THD input")
    if attention_indices is None:
        attention_indices = torch.cat(
            (window, torch.where(topk >= 0, topk + local.shape[0], -1)), -1
        )
        if inputs.thd_layout is None:
            attention_indices = (
                attention_indices.reshape(batch, seq_len, -1)
                .transpose(0, 1)
                .reshape(batch * seq_len, -1)
                .contiguous()
            )
    if attention_topk_length is None:
        attention_indices, attention_topk_length = fused_sparse_attention._compact_flat_topk_idxs(
            attention_indices
        )
    if q_padding_mask is None and inputs.thd_layout is not None:
        q_padding_mask = attention_topk_length == 0
    output, loss = _CSA2IndexerSparseAttn.apply(
        q,
        local,
        global_flat,
        attn_sink,
        iq,
        ik,
        w,
        window,
        attention_indices,
        attention_topk_length,
        q_padding_mask,
        starts,
        visible,
        divisor,
        ids,
        counts,
        (width, mode, block_size, softmax_scale, loss_coeff),
        (seq_len, batch) if inputs.thd_layout is None else None,
        out_rope,
        kv_buffer,
        index_metadata,
    )
    if inputs.thd_layout is None:
        output = output.reshape(seq_len, batch, -1)
    else:
        output = output.flatten(1)
    return output, loss


def fused_csa2_indexer_loss(
    inputs: CSA2IndexerInputs,
    query: Tensor,
    local_kv: Tensor,
    global_kv: Tensor,
    attn_sink: Tensor,
    window_indices: Tensor,
    global_indices: Tensor,
    softmax_scale: float,
    loss_coeff: float,
    sparse_loss: bool,
    calculate_per_token_loss: bool = False,
) -> Tensor:
    """Apply the DSv4 KL objective over causal/candidate keys or this layer's Top-K.

    The teacher normalizes with the sliding window and sink before summing
    heads, then renormalizes over the supervised global keys. Padding does
    not enter the token divisor. Only indexer Q/K/W receive gradients.
    """
    if not HAVE_TRITON or not inputs.q.is_cuda:
        raise RuntimeError("Fused CSA2 indexer loss requires CUDA and Triton")
    q, k, w = inputs.q, inputs.k, inputs.weights
    starts, visible, valid = inputs.starts, inputs.visible, inputs.valid
    max_keys = inputs.max_keys
    if q.shape[0] == 0 or k.shape[0] == 0 or max_keys == 0:
        return (q.float().sum() + k.float().sum() + w.float().sum()) * 0.0
    if q.dtype != torch.bfloat16 or k.dtype != q.dtype or w.dtype != q.dtype:
        raise ValueError("Fused CSA2 supervision requires original BF16 projections")
    if q.shape[-2] not in (32, 64) or q.shape[-1] != 128:
        raise ValueError("Fused CSA2 supervision requires indexer H32/H64 and D128")
    if query.shape[-1] not in (16, 32, 64, 128, 256, 512):
        raise ValueError("Fused CSA2 teacher head dimension must be a power of two from 16 to 512")
    if inputs.thd_layout is None:
        seq_len, batch, heads, dim = query.shape
        teacher_q = query.detach().permute(1, 0, 2, 3).reshape(-1, heads, dim).contiguous()
        teacher_k = global_kv.detach().transpose(0, 1).reshape(-1, dim).contiguous()
        local = local_kv.detach().transpose(0, 1).reshape(-1, dim).contiguous()
        window = window_indices.reshape(q.shape[0], -1)
        offset = torch.arange(batch, device=q.device).repeat_interleave(seq_len) * local_kv.shape[0]
        window = torch.where(window >= 0, window + offset[:, None], -1).int()
        topk = global_indices.reshape(q.shape[0], -1)
    else:
        teacher_q = query.detach().contiguous()
        teacher_k = global_kv.detach().squeeze(1).contiguous()
        local = local_kv.detach().contiguous()
        window, topk = window_indices.contiguous(), global_indices.contiguous()
    counts = visible
    if sparse_loss:
        ids, width, mode, block_size = (
            topk,
            topk.shape[-1],
            (3 if inputs.thd_layout is None else 2),
            1,
        )
    elif inputs.candidates is not None:
        candidate = inputs.candidates
        ids = candidate.indices.reshape(q.shape[0], -1).contiguous()
        counts = candidate.lengths.reshape(-1).contiguous()
        width, mode, block_size = ids.shape[-1] * candidate.block_size, 1, candidate.block_size
    else:
        ids = torch.empty((q.shape[0], 0), dtype=torch.int32, device=q.device)
        width, mode, block_size = max_keys, 0, 1
    if width == 0:
        return (q.float().sum() + k.float().sum() + w.float().sum()) * 0.0
    non_compressed_lse = fused_csa_window_lse(teacher_q, local, attn_sink, window, softmax_scale)
    divisor = inputs.loss_divisor(calculate_per_token_loss)
    return _CSA2IndexerLoss.apply(
        q,
        k,
        w,
        teacher_q,
        teacher_k,
        non_compressed_lse,
        ids,
        counts,
        starts,
        visible,
        divisor,
        (width, mode, block_size, softmax_scale, loss_coeff),
    )
