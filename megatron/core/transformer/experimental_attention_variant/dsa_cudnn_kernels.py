# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""cuDNN/FlashMLA wrappers for fused DeepSeek sparse attention."""

from __future__ import annotations

import functools
import gc
import inspect
import logging
import math
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, List, Optional, Protocol, Tuple, Union

import torch
from torch import Tensor

from megatron.core.quantization import indexer_quantization
from megatron.core.transformer.enums import AttnMaskType
from megatron.core.transformer.experimental_attention_variant import (
    dsa_deepgemm_scorer,
    dsa_deepselect_topk,
    dsa_indexer_loss,
    dsa_layout,
    dsa_masking,
    dsa_topk_zero_ties,
)
from megatron.core.transformer.experimental_attention_variant.dsa_fused_safety import (
    FUSED_INDEXER_MAX_SAFE_ROWS,
    warn_fused_indexer_row_limit_once,
)
from megatron.core.transformer.experimental_attention_variant.dsa_loop_kv import PackedR2KV
from megatron.core.transformer.experimental_attention_variant.dsa_scoring_plan import (
    IndexerScoringDecision,
    IndexerScoringPlan,
    report_unfused_scoring_once,
    resolve_indexer_scoring_plan,
)
from megatron.core.transformer.experimental_attention_variant.dsa_topk_zero_ties import (
    ZERO_TIE_SENTINEL,
    select_lowest_index_zero_ties,
)
from megatron.core.transformer.experimental_attention_variant.head_batched_matmul import (
    _token_major_bmm,
)
from megatron.core.utils import (
    filter_kwargs_for_callable,
    get_pg_size,
    round_up_to_nearest_multiple,
)

if TYPE_CHECKING:
    from megatron.core.packed_seq_params import PackedSeqParams
    from megatron.core.process_groups_config import ProcessGroupCollection
    from megatron.core.transformer.experimental_attention_variant.dsa_kernels import (
        CheckpointIndexerLoss,
    )
    from megatron.core.transformer.experimental_attention_variant.dsa_kv_prefetch import (
        PackedKVRebuild,
    )
    from megatron.core.transformer.transformer_config import TransformerConfig

_flash_mla_sparse_fwd = None


class CudnnDsaInterface(Protocol):
    """Subset of the cudnn-frontend ``DSA`` namespace these fused kernels call.

    Each wrapper returns a ``dict`` of named output tensors (e.g. ``"indices"``/``"values"``,
    ``"scores"``, ``"out"``/``"denom"``, ``"target"``, ``"dq"``/``"dkv"``,
    ``"d_index_q"``/``"d_weights"``/``"d_index_k"``).
    """

    def indexer_top_k_wrapper(
        self,
        scores: Tensor,
        seq_lens: Tensor,
        top_k: int,
        next_n: int,
        return_val: bool,
        tie_break: int = 0,
    ) -> dict:
        """Select the top-``top_k`` key indices (and optional scores) per query row.

        ``tie_break`` (cuDNN frontend >= 1.31 only) picks among equal radix keys at the
        cutoff: 0 arbitrary, 1 lowest source column, 2 highest source column.
        """

    def indexer_forward_wrapper(
        self,
        index_q: Tensor,
        index_k: Tensor,
        weights: Tensor,
        ratio: int,
        sm_scale: float,
        cu_seqlens_q: Optional[Tensor] = None,
        cu_seqlens_k: Optional[Tensor] = None,
        max_seqlen_q: Optional[int] = None,
        max_seqlen_k: Optional[int] = None,
        q_causal_offsets: Optional[Tensor] = None,
    ) -> dict:
        """Compute the head-summed indexer logits over the key axis (``"scores"``)."""

    def indexer_backward_wrapper(
        self,
        index_q: Tensor,
        weights: Tensor,
        index_k: Tensor,
        attn_score: Tensor,
        index_score: Tensor,
        topk_indices: Tensor,
        sm_scale: float,
        loss_coeff: float,
        grad_loss: Tensor,
        block_I: int,
        topk_indices_global: bool = False,
    ) -> dict:
        """Backprop the sparse (top-k) indexer KL loss to the indexer q/k/weights."""

    def dense_attn_score_recompute_wrapper(
        self,
        query: Tensor,
        key: Tensor,
        lse: Tensor,
        softmax_scale: float,
        qhead_per_kv_head: int,
        ratio: int,
        q_causal_offsets: Optional[Tensor] = None,
    ) -> dict:
        """Recompute the dense head-summed attention distribution and its L1 norm."""

    def dense_indexer_backward_wrapper(
        self,
        index_q: Tensor,
        weights: Tensor,
        index_k: Tensor,
        attn_score: Tensor,
        attn_l1norm: Tensor,
        index_score: Tensor,
        index_lse: Tensor,
        sm_scale: float,
        loss_coeff: float,
        grad_loss: Tensor,
        ratio: int,
        block_I: int,
        q_causal_offsets: Optional[Tensor] = None,
    ) -> dict:
        """Backprop the dense (full-KV) indexer KL loss to the indexer q/k/weights."""

    def sparse_attention_backward_wrapper(
        self,
        query: Tensor,
        kv: Tensor,
        out: Tensor,
        d_out: Tensor,
        lse: Tensor,
        attn_sink: Tensor,
        indices: Tensor,
        softmax_scale: float,
        topk_length: Tensor,
        deterministic: bool = False,
        workspace: Optional[Tensor] = None,
    ) -> dict:
        """Backprop FlashMLA sparse attention to query and compressed KV (``"dq"``/``"dkv"``)."""

    def sparse_attn_score_recompute_wrapper(
        self,
        query: Tensor,
        key: Tensor,
        lse: Tensor,
        topk_indices: Tensor,
        softmax_scale: float,
        qhead_per_kv_head: int,
        topk_indices_global: bool,
        topk_length: Optional[Tensor] = None,
    ) -> dict:
        """Recompute the head-summed sparse attention target over the top-k keys."""

    def sparse_indexer_score_recompute_wrapper(
        self,
        q_indexer: Tensor,
        k_indexer: Tensor,
        weights: Tensor,
        topk_indices: Tensor,
        qhead_per_kv_head: Optional[int] = None,
        topk_length: Optional[Tensor] = None,
        topk_indices_global: bool = False,
    ) -> dict:
        """FP32 softmax over the selected keys of ``sum_h relu(q_h . k) * w_h`` (``"predict"``).

        Without ``topk_length`` slots with a negative index are masked; the top-k must be a
        multiple of 128.
        """


_cudnn_dsa: Optional[CudnnDsaInterface] = None
# Every cudnn-frontend DSA entry point MCore calls; _ensure_dsa_namespace resolves them all.
_CUDNN_DSA_ENTRY_POINTS = (
    "indexer_forward_wrapper",
    "indexer_top_k_wrapper",
    "indexer_backward_wrapper",
    "sparse_attention_backward_wrapper",
    "SparseAttentionBackward",
    "sparse_attn_score_recompute_wrapper",
    "dense_attn_score_recompute_wrapper",
    "dense_indexer_backward_wrapper",
    "sparse_indexer_score_recompute_wrapper",
)
_CLIP_PROB_MIN = torch.finfo(torch.float32).tiny
_TOPK_TIE_BREAK_EPS = 1.0e-12
_INDEXER_RATIO = 1
_INDEXER_SOFTMAX_SCALE = 1.0
# cuDNN radix top-k allocates an int32 scratch of ``rows x 2 x num_cols`` per launch, twice the
# FP32 scores of those rows. Launches are sized to a transient budget, the configured
# ``dsa_cudnn_topk_scratch_gib`` (IndexerScorerOptions.topk_scratch_bytes) or else this
# default, which matches the config default: 256 rows at 1M keys.
_TOPK_WRAPPER_MAX_SCRATCH_BYTES = 2 * 1024 * 1024 * 1024
_TOPK_WRAPPER_SCRATCH_INT32_FACTOR = 2
# The frontend indexes that scratch with int32: one launch may hold at most 2**31 elements, so
# the highest scratch index is 2**31 - 1 (FE 1.21 has no internal split). The limit is on
# elements, not rows, so short rows still get large launches. At 1M keys an 8 GiB budget hits
# exactly 2**31 elements (1024 rows). That deliberately takes FE >= 1.31's own split branch
# (it splits only above 2**31 - 1 elements, into ``(2**31 - 1) // (2 * cols) + 1`` = 1024 rows,
# i.e. the same single 2**31-element buffer); both FE 1.21 and FE 1.31 were validated exact
# there. 2**31 - 1 would cost a 17th launch per 1M rank-0 call.
_TOPK_WRAPPER_MAX_SCRATCH_INT32_ELEMENTS = 2**31
# The compiled kernel assumes a 32-byte aligned score base pointer; chunk starts keep it.
_TOPK_WRAPPER_INPUT_ALIGNMENT_BYTES = 32
_DETERMINISTIC_TOPK_REPAIR_MAX_BYTES = 512 * 1024 * 1024
_INDEXER_SCORE_CHUNK_MAX_BYTES = 1024 * 1024 * 1024
_INDEXER_SCORE_CHUNK_ROW_ALIGNMENT = 512
_DENSE_ATTN_LSE_CHUNK_MAX_BYTES = 1024 * 1024 * 1024
_FLASH_MLA_REQUIRED_VALUE_DIM = 512
_CUDA_GRID_Y_MAX = 65535
_SPARSE_INDEXER_BACKWARD_CHUNK_ROWS = 32768
_DETERMINISTIC_INDEXER_DK_CHUNK_MAX_BYTES = 256 * 1024 * 1024
_DETERMINISTIC_SPARSE_BWD_HEAD_COUNTS = frozenset((16, 32, 64, 96, 128))
_DETERMINISTIC_SPARSE_BWD_WORKSPACES: dict[tuple[torch.device, int], Tensor] = {}
# First cuDNN frontend release whose dense DSA kernels default to a zero (top-left)
# q_causal_offset instead of the legacy bottom-right alignment (NVIDIA/cudnn-frontend#316).
_TOP_LEFT_DEFAULT_Q_OFFSET_FE_VERSION = (1, 26)
# First cuDNN frontend release whose varlen radix top-k never reads past a row's length.
_TOPK_OOB_LANE_GUARD_FE_VERSION = (1, 29)
# First cuDNN frontend release whose radix top-k takes ``tie_break`` (1: the lowest source
# columns among copies of the cutoff key). Older frontends have no such parameter.
_TOPK_TIE_BREAK_FE_VERSION = (1, 31)
_TOPK_LOWEST_INDEX_TIE_BREAK = 1
# cuDNN radix top-k (frontends 1.29 and 1.31) reads a row as a scalar prologue up to the next
# 32-byte boundary, a vectorized body and a scalar tail, without clamping the prologue to the
# row's length. A row longer than top_k but shorter than its prologue (at most 32 bytes / score
# size - 1 elements, set by the row's address) is selected from a corrupt set: every in-row id
# twice, plus columns past its length, in the next row, or before its start (wrapped to uint16
# ids 655xx). Such a row has at most 32 / score size - 2 elements, so it exists only for
# top_k <= 32 / score size - 3: 5 for FP32 scores, 13 for BF16 (both measured on SM90 and SM100,
# with and without tie_break). Rows of every other length come out right.
_CUDNN_TOPK_VECTOR_BYTES = 32


def _cudnn_topk_min_reliable_k(dtype: torch.dtype) -> int:
    """Smallest ``top_k`` for which cuDNN radix top-k is right on every row (FP32 6, BF16 14).

    Below it, the rows the kernel can get wrong are those longer than ``top_k`` and at most
    this many elements long (:func:`_indexer_top_k_wrapper_chunked` selects them in PyTorch).
    """
    element_size = torch.empty((), dtype=dtype).element_size()
    return _CUDNN_TOPK_VECTOR_BYTES // element_size - 2


_NAMED_PARAMETER_CACHE: dict[int, tuple[object, frozenset]] = {}
_CLEAN_LOGITS_UNAVAILABLE_LOGGED = False
_MXFP8_SCORER_HEAD_COUNTS = frozenset((32, 64))
_MXFP8_SCORER_HEAD_DIM = 128
_MXFP8_SCORER_MIN_SM_MAJOR = 10
_MXFP8_SCORER_WRAPPER_PARAMETERS = (
    "precision",
    "q_scale",
    "k_scale",
    "cu_seqlens_q_scale_padded",
    "cu_seqlens_k_scale_padded",
    "sf_vec_size",
)
_MXFP8_SF_VEC_SIZE = 32
# cuDNN's sparse indexer score recompute tiles the top-k by 128 keys.
_SPARSE_INDEXER_RECOMPUTE_TOPK_ALIGNMENT = 128
# Row granularity of DeepGEMM scorer chunks (see _deepgemm_row_chunks).
_DEEPGEMM_CHUNK_ROW_ALIGNMENT = 128
# Transformer Engine's MXFP8 cast launches one grid row (y block) per 64 rows of 128 elements,
# and CUDA caps a grid's y dimension at 65535, so one cast takes at most 65535 * 64 such rows:
# 65535 query rows with 64 indexer heads, 131070 with 32 (on GB300 a 65536-row x 64-head Q
# raised "CUDA Error: invalid argument" in quantize_mxfp8.cuh). That is TE's generic cast
# kernel, the one TE 2.16.0.dev0 (01aef4fc) runs by default on GB300. Its
# specialized rowwise cast-only kernel takes 4 rows per y block (at most 262140 rows of 128,
# 8191 query rows with 32 heads, below one 1M-token K): that TE runs it only with
# ENABLE_CAST_ONLY=1 and without a grid-fit check, so a run that sets it fails at such sizes
# (newer TE checks the grid and keeps the generic kernel). Nothing in these paths sets it. The
# cuDNN MXFP8 scorer, the DeepGEMM path's fallback, casts the whole Q of a call, so it takes at
# most 131070 query rows with 32 heads (65535 with 64); a 1M-token CP64 call has 16384.
_TE_MXFP8_CAST_MAX_ROWS = 65535 * 64


@dataclass(frozen=True)
class IndexerScorerOptions:
    """Opt-in behaviour of the dense cuDNN indexer scorer, resolved from the config.

    Attributes:
        skip_masked_score_fill: Let the general packed THD scorer pass
            ``clean_logits=False`` so cuDNN skips the ``-inf`` prefill of the dense score
            buffer, when the installed frontend supports it. Columns at or past each row's
            causal limit are then unspecified; every reader is clamped to that limit.
        precision: Compute precision of the selection scorer, ``"bf16"`` or ``"mxfp8"``.
            With ``"mxfp8"`` the general packed THD scorer quantizes the indexer Q and K to
            E4M3 with E8M0 1x32 scales and runs the cuDNN MXFP8 dense scorer, which then
            decides only the top-k selection: the selected scores returned for the indexer
            loss are recomputed in FP32 from the BF16 Q/K/weights over the selected keys
            (:func:`_selected_scores_for_indexer_loss`). Weights stay BF16, and the indexer
            loss and backward keep using the BF16 Q/K. ``"bf16"`` returns the scorer's own
            FP32 values. Every other scorer path rejects ``"mxfp8"``.
        topk_backend: Kernel of the non-deterministic top-k over the scores, ``'cudnn'`` or
            ``'deepselect'`` (``dsa_indexer_topk_backend``). DeepSelect runs only where
            :func:`dsa_deepselect_topk.fallback_reason` allows it; other calls use cuDNN.
        scorer_backend: Kernel of the MXFP8 selection scorer, ``'cudnn'`` or ``'deepgemm'``
            (``dsa_indexer_scorer_backend``; ``'deepgemm'`` needs ``precision='mxfp8'``).
            ``'deepgemm'`` scores the general packed THD path with DeepGEMM's BF16 logits
            where :func:`_deepgemm_scorer_fallback_reason` allows it, else with the cuDNN
            MXFP8 scorer. It changes only which kernel selects: the selected scores returned
            for the indexer loss follow ``precision`` (recomputed from the BF16 Q/K/weights
            for ``'mxfp8'``, :func:`_selected_scores_for_indexer_loss`) whichever ran.
        topk_scratch_bytes: Budget for a DeepGEMM BF16 score slab and, separately, a cuDNN
            top-k scratch allocation. DeepSelect reads the slab in place. The budget in bytes
            comes from ``dsa_cudnn_topk_scratch_gib``; None uses
            ``_TOPK_WRAPPER_MAX_SCRATCH_BYTES``.
    """

    skip_masked_score_fill: bool = False
    precision: str = "bf16"
    topk_backend: str = "cudnn"
    scorer_backend: str = "cudnn"
    topk_scratch_bytes: Optional[int] = None


def _per_token_scorer_backend(config: Optional["TransformerConfig"]) -> str:
    """The per-token selection scorer that ``dsa_indexer_scorer_backend`` names.

    Unset is the cuDNN scorer. ``'torch'`` is the PyTorch KPool scorer; KPool selection never
    runs the per-token scorer, so it reads as ``'cudnn'`` here.
    """
    backend = getattr(config, "dsa_indexer_scorer_backend", None) or "cudnn"
    return "cudnn" if backend == "torch" else backend


def _scorer_options_from_config(config: Optional["TransformerConfig"]) -> IndexerScorerOptions:
    """Read the indexer scorer options from ``config`` (defaults when absent)."""
    return IndexerScorerOptions(
        skip_masked_score_fill=bool(getattr(config, "dsa_indexer_skip_masked_score_fill", False)),
        precision=str(getattr(config, "dsa_indexer_precision", "bf16")),
        topk_backend=getattr(config, "dsa_indexer_topk_backend", "cudnn") or "cudnn",
        scorer_backend=_per_token_scorer_backend(config),
        topk_scratch_bytes=_topk_scratch_bytes_from_config(config),
    )


def _topk_scratch_bytes_from_config(config: Optional["TransformerConfig"]) -> Optional[int]:
    """``dsa_cudnn_topk_scratch_gib`` in bytes, or None (the module default) when absent."""
    scratch_gib = getattr(config, "dsa_cudnn_topk_scratch_gib", None)
    if scratch_gib is None:
        return None
    return int(scratch_gib * 1024 * 1024 * 1024)


def _indexer_forward_wrapper_with_warning(
    index_q: Tensor, index_k: Tensor, weights: Tensor, **kwargs
) -> dict:
    """Call cuDNN indexer forward after the shared above-limit diagnostic."""
    if index_q.ndim == 4:
        total_q = int(index_q.shape[0] * index_q.shape[1])
    elif index_q.ndim == 3:
        total_q = int(index_q.shape[0])
    else:
        raise RuntimeError(
            f"cuDNN DSA indexer expects 3-D THD or 4-D BSHD query input, got {index_q.shape}."
        )
    if total_q > FUSED_INDEXER_MAX_SAFE_ROWS:
        warn_fused_indexer_row_limit_once(total_q, logger=logging.getLogger(__name__))
    return _cudnn_dsa.indexer_forward_wrapper(index_q, index_k, weights, **kwargs)


def _indexer_forward_bshd_bottom_right(
    q_bshd: Tensor, k_bshd: Tensor, w_bsh: Tensor, *, ratio: int
) -> Tensor:
    """Dense BSHD indexer scores with the bottom-right causal alignment on any frontend."""
    return _indexer_forward_wrapper_with_warning(
        q_bshd,
        k_bshd,
        w_bsh,
        ratio=ratio,
        sm_scale=_INDEXER_SOFTMAX_SCALE,
        **_bottom_right_q_offset_kwargs(
            _cudnn_dsa.indexer_forward_wrapper,
            batch=q_bshd.size(0),
            seqlen_q=q_bshd.size(1),
            seqlen_k=k_bshd.size(1),
            ratio=ratio,
            device=q_bshd.device,
        ),
    )["scores"]


def _assert_supported_indexer_scoring(use_relu: bool) -> None:
    """Check that the cuDNN indexer scoring mode matches the fused kernel implementation."""
    if not use_relu:
        raise RuntimeError(
            "cuDNN fused DSA kernels currently require dsa_indexer_scoring_relu=True."
        )


def _supports_flash_mla_value_layout(kv_width: int, d_v: int) -> bool:
    """Return whether FlashMLA sparse prefill supports the requested value layout."""
    return d_v == _FLASH_MLA_REQUIRED_VALUE_DIM and kv_width >= _FLASH_MLA_REQUIRED_VALUE_DIM


def _get_packed_thd_metadata(
    use_local_indexer_varlen: bool, packed_seq_params: Optional["PackedSeqParams"]
) -> Tuple[Optional[Tensor], Optional[Tensor], Optional[int], Optional[int]]:
    """Return packed metadata needed by the general cuDNN THD indexer."""
    if not use_local_indexer_varlen or packed_seq_params is None:
        return None, None, None, None
    cu_seqlens_q = getattr(packed_seq_params, "cu_seqlens_q_padded", None)
    if cu_seqlens_q is None:
        cu_seqlens_q = getattr(packed_seq_params, "cu_seqlens_q", None)
    cu_seqlens_k = getattr(packed_seq_params, "cu_seqlens_kv_padded", None)
    if cu_seqlens_k is None:
        cu_seqlens_k = getattr(packed_seq_params, "cu_seqlens_kv", None)
    if cu_seqlens_q is None:
        cu_seqlens_q = cu_seqlens_k
    if cu_seqlens_k is None:
        cu_seqlens_k = cu_seqlens_q
    if cu_seqlens_q is None:
        return None, None, None, None
    return (
        cu_seqlens_q,
        cu_seqlens_k,
        getattr(packed_seq_params, "max_seqlen_q", None),
        getattr(packed_seq_params, "max_seqlen_kv", None),
    )


def _resolve_packed_layout_flags(
    *,
    use_local_indexer_varlen: bool,
    single_packed_thd_sequence: bool,
    packed_thd_causal_identity_layout: Optional[bool],
    packed_thd_single_sequence: Optional[bool],
) -> Tuple[bool, bool]:
    """Prefer the new CP-independent facts while accepting direct legacy calls."""
    return (
        (
            use_local_indexer_varlen
            if packed_thd_causal_identity_layout is None
            else packed_thd_causal_identity_layout
        ),
        (
            single_packed_thd_sequence
            if packed_thd_single_sequence is None
            else packed_thd_single_sequence
        ),
    )


def run_fused_dsa_attention(
    *,
    config: TransformerConfig,
    query: Tensor,
    key: Tensor,
    value: Optional[Tensor],
    up_v_weight: Optional[Tensor],
    q_indexer: Tensor,
    k_indexer: Tensor,
    indexer_weights: Tensor,
    indexer_topk: int,
    softmax_scale: float,
    loss_coeff: float,
    sparse_loss: bool,
    calculate_per_token_loss: bool,
    absorbed_mla: bool,
    cp_size: int,
    attn_mask_type: Optional[AttnMaskType],
    packed_seq_params: Optional[PackedSeqParams],
    varlen_starts: Optional[Tensor],
    varlen_ends: Optional[Tensor],
    key_positions: Optional[Tensor],
    query_valid_rows: Optional[Tensor],
    varlen_is_plain_causal: bool = False,
    sbhd_cp_zigzag: bool = False,
    use_relu: bool,
    use_local_indexer_varlen: bool = False,
    single_packed_thd_sequence: bool = False,
    packed_thd_causal_identity_layout: Optional[bool] = None,
    packed_thd_single_sequence: Optional[bool] = None,
    local_packed_cp_rank: int = 0,
    local_packed_cp_query_start: int = 0,
    local_packed_cp_query_len: Optional[int] = None,
    pg_collection: Optional["ProcessGroupCollection"] = None,
    kv_rebuild: Optional[PackedKVRebuild] = None,
) -> Optional[Tuple[Tensor, Tensor]]:
    """Optional full fused DSA hook for backends that fuse indexer and attention together.

    The dispatcher only routes here for the cuDNN backend and ``dsa.py`` already gates on
    ``use_fused_dsa_kernels`` before calling, so this hook assumes it was selected (matching
    the TileLang backend) and only validates that the requested shapes/layout are supported.
    """
    use_local_indexer_varlen, single_packed_thd_sequence = _resolve_packed_layout_flags(
        use_local_indexer_varlen=use_local_indexer_varlen,
        single_packed_thd_sequence=single_packed_thd_sequence,
        packed_thd_causal_identity_layout=packed_thd_causal_identity_layout,
        packed_thd_single_sequence=packed_thd_single_sequence,
    )
    _assert_supported_indexer_scoring(use_relu)
    # A nonpositive top-k or empty KV has no valid slot for the fixed-shape
    # backward safe tile, so decline instead of entering the fused path.
    if (
        not absorbed_mla
        or value is not None
        or attn_mask_type != AttnMaskType.causal
        or indexer_topk <= 0
        or key.size(0) == 0
        or key.size(2) != 1
    ):
        return None
    if not torch.is_grad_enabled():
        loss_coeff = 0.0
    # Plain causal bounds are equivalent to the no-varlen causal path the dense fused indexer
    # loss was written for, so normalize them away: plain causal then takes the same fused path
    # (relying on the kernel's internal causal masking) it took before that mask change, instead
    # of declining dense loss and falling back to the slow reference-loss path. Genuine
    # packed/CP/custom-position varlen is left untouched and is gated below, where it would
    # otherwise trip the padded-row assert in FusedIndexerSparseAttnFunc.forward.
    varlen_starts, varlen_ends = _normalize_plain_causal_bounds(
        varlen_starts,
        varlen_ends,
        cp_size=cp_size,
        packed_seq_params=packed_seq_params,
        varlen_is_plain_causal=varlen_is_plain_causal,
    )
    has_varlen = varlen_starts is not None or varlen_ends is not None or key_positions is not None
    if has_varlen:
        if varlen_starts is None or varlen_ends is None:
            return None
        if loss_coeff > 0 and not sparse_loss:
            return None
        if not use_local_indexer_varlen and key_positions is not None:
            return None
    elif cp_size != 1 or packed_seq_params is not None or query.size(0) != key.size(0):
        return None

    latent_v_channels = int(getattr(config, "kv_lora_rank", 0) or 0)
    if latent_v_channels <= 0:
        return None
    if up_v_weight is None:
        return None
    if not _supports_flash_mla_value_layout(key.size(-1), latent_v_channels):
        return None
    if not _flash_mla_supports_head_count(query):
        return None
    sq, b, num_heads, _ = query.size()
    kv_full = key.squeeze(2).contiguous()
    packed_cu_seqlens_q, packed_cu_seqlens_k, packed_max_seqlen_q, packed_max_seqlen_k = (
        _get_packed_thd_metadata(use_local_indexer_varlen, packed_seq_params)
    )
    packed_thd_kwargs = {}
    if packed_cu_seqlens_q is not None:
        packed_thd_kwargs = {
            "packed_cu_seqlens_q": packed_cu_seqlens_q,
            "packed_cu_seqlens_k": packed_cu_seqlens_k,
            "packed_max_seqlen_q": packed_max_seqlen_q,
            "packed_max_seqlen_k": packed_max_seqlen_k,
            "packed_cp_size": cp_size,
        }

    if sbhd_cp_zigzag and packed_seq_params is None:
        packed_thd_kwargs.update(packed_cp_size=cp_size, sbhd_cp_zigzag=True)

    output, indexer_loss = fused_indexer_sparse_attn(
        query.contiguous(),
        kv_full,
        q_indexer.contiguous(),
        k_indexer.contiguous(),
        indexer_weights.contiguous(),
        min(indexer_topk, key.size(0)),
        softmax_scale,
        loss_coeff,
        sparse_loss=sparse_loss,
        calculate_per_token_loss=calculate_per_token_loss,
        d_v=latent_v_channels,
        varlen_starts=varlen_starts,
        varlen_ends=varlen_ends,
        key_positions=key_positions,
        query_valid_rows=query_valid_rows,
        use_local_indexer_varlen=use_local_indexer_varlen,
        single_packed_thd_sequence=single_packed_thd_sequence,
        local_packed_cp_rank=local_packed_cp_rank,
        local_packed_cp_query_start=local_packed_cp_query_start,
        local_packed_cp_query_len=local_packed_cp_query_len,
        tp_group=getattr(pg_collection, "tp", None),
        scorer_options=_scorer_options_from_config(config),
        **({"kv_rebuild": kv_rebuild} if kv_rebuild is not None else {}),
        **packed_thd_kwargs,
    )

    output = output.view(sq, b, num_heads, latent_v_channels)
    output = torch.einsum("sbhc,hdc->sbhd", output, up_v_weight).contiguous()
    return output.view(sq, b, -1), indexer_loss


def _ensure_flash_mla() -> None:
    """Lazily import the FlashMLA sparse-forward kernel.

    FlashMLA ships ``flash_mla_sparse_fwd`` with a multi-head-KV signature;
    :func:`_dsa_fwd_flash_mla` below adapts the DSA-shape inputs and pads
    ``topk`` to the alignment expected by the active FlashMLA sparse-prefill kernel.
    """
    global _flash_mla_sparse_fwd
    if _flash_mla_sparse_fwd is not None:
        return

    try:
        from flash_mla import flash_mla_sparse_fwd as _fwd
    except ImportError as e:
        raise ImportError(
            "FlashMLA is required for DSA sparse attention forward. "
            "Install from https://github.com/deepseek-ai/FlashMLA/tree/nv_dev "
            "so that `from flash_mla import flash_mla_sparse_fwd` succeeds."
        ) from e
    _flash_mla_sparse_fwd = _fwd


@functools.lru_cache(maxsize=None)
def _device_sm(device_index: int) -> Tuple[int, int]:
    """Memoized ``(major, minor)`` SM capability of a CUDA device (static for a device)."""
    return torch.cuda.get_device_capability(device_index)


def _current_sm() -> Tuple[int, int]:
    """Return the current CUDA device's SM capability, memoized per device index."""
    return _device_sm(torch.cuda.current_device())


def _get_topk_alignment() -> int:
    """Minimum top-K alignment required by the active FlashMLA sparse-prefill kernel."""
    sm = _current_sm()
    if sm[0] >= 9:
        return 512
    raise RuntimeError(f"cudnn fused DSA requires SM90+ (Hopper or later), got SM{sm[0]}{sm[1]}.")


def _get_score_recompute_topk_alignment() -> int:
    """Physical top-K multiple compatible with cuDNN's sparse attention target kernel."""
    sm = _current_sm()
    if sm[0] >= 9:
        # SM100's noncompact teacher uses 128-wide tiles for head dim 512/576.
        # This also satisfies its 64-wide compact variants and the SM90 tile.
        return 128
    raise RuntimeError(f"cudnn fused DSA requires SM90+ (Hopper or later), got SM{sm[0]}{sm[1]}.")


def _flash_mla_head_padding(num_heads: int) -> Optional[int]:
    """Padded query-head count FlashMLA supports for ``num_heads``, or None if unsupported.

    Returns None when the device is pre-SM90 or the head count cannot be aligned, so callers
    can decline (return None) and fall back to the unfused path instead of raising.
    """
    sm = _current_sm()
    if sm[0] >= 10:
        for padded_heads in (64, 128):
            if num_heads == padded_heads:
                return num_heads
            if num_heads < padded_heads and padded_heads % num_heads == 0:
                return padded_heads
        head_align = 128
    elif sm[0] >= 9:
        head_align = 64
    else:
        return None

    if num_heads % head_align == 0:
        return num_heads
    if num_heads < head_align and head_align % num_heads == 0:
        return head_align
    return None


def _get_head_padding(num_heads: int) -> int:
    """Return the query-head count supported by the FlashMLA sparse prefill kernel."""
    sm = _current_sm()
    if sm[0] < 9:
        raise RuntimeError(
            f"cudnn fused DSA requires SM90+ (Hopper or later), got SM{sm[0]}{sm[1]}."
        )
    padded = _flash_mla_head_padding(num_heads)
    if padded is None:
        head_align = 128 if sm[0] >= 10 else 64
        raise RuntimeError(
            "FlashMLA sparse prefill requires the local query-head count to divide "
            f"{head_align}, got h_q={num_heads}."
        )
    return padded


def _flash_mla_supports_head_count(query: Tensor) -> bool:
    """Whether the attention query head count is FlashMLA-supported on the query's device.

    Non-CUDA tensors return True (the fused path is CUDA-only and declines elsewhere), so a
    caller can gate with ``if not _flash_mla_supports_head_count(query): return None``.
    """
    if not query.is_cuda:
        return True
    return _flash_mla_head_padding(query.size(2)) is not None


def _bytes_to_chunk_rows(n_rows: int, bytes_per_row: int, max_bytes: int, alignment: int) -> int:
    """Rows fitting in ``max_bytes``, rounded down to ``alignment`` when the budget permits.

    ``alignment == 1`` performs no rounding (the result is just the byte-budget cap).
    """
    chunk_rows = max(1, max_bytes // max(1, bytes_per_row))
    if chunk_rows >= alignment:
        chunk_rows = (chunk_rows // alignment) * alignment
    return min(n_rows, chunk_rows)


def _topk_wrapper_row_alignment(num_cols: int, element_size: int) -> int:
    """Smallest row multiple that keeps every top-k chunk start 32-byte aligned.

    Rows whose byte width is already a multiple of 32 need no alignment (1); otherwise chunk
    starts are multiples of ``32 / gcd(32, row_bytes)`` rows (at most 8 for FP32 scores).
    """
    row_bytes = max(1, num_cols) * element_size
    return _TOPK_WRAPPER_INPUT_ALIGNMENT_BYTES // math.gcd(
        _TOPK_WRAPPER_INPUT_ALIGNMENT_BYTES, row_bytes
    )


def _topk_wrapper_chunk_rows(
    n_rows: int, num_cols: int, element_size: int, max_scratch_bytes: Optional[int] = None
) -> int:
    """Rows per cuDNN top-k launch under the scratch budget and the frontend's int32 limit.

    ``max_scratch_bytes`` defaults to ``_TOPK_WRAPPER_MAX_SCRATCH_BYTES``. A launch takes at
    least one 32-byte-aligned row group (:func:`_topk_wrapper_row_alignment` rows, at most 8
    for FP32 and 16 for BF16 scores), even when that group's scratch exceeds the budget.
    """
    if max_scratch_bytes is None:
        max_scratch_bytes = _TOPK_WRAPPER_MAX_SCRATCH_BYTES
    scratch_elements_per_row = max(1, num_cols) * _TOPK_WRAPPER_SCRATCH_INT32_FACTOR
    int32_bytes = torch.iinfo(torch.int32).bits // 8
    max_scratch_bytes = min(
        max_scratch_bytes, _TOPK_WRAPPER_MAX_SCRATCH_INT32_ELEMENTS * int32_bytes
    )
    alignment = _topk_wrapper_row_alignment(num_cols, element_size)
    chunk_rows = _bytes_to_chunk_rows(
        n_rows, scratch_elements_per_row * int32_bytes, max_scratch_bytes, alignment
    )
    if chunk_rows < n_rows and chunk_rows % alignment:
        # The budget fits less than one aligned row group, which _bytes_to_chunk_rows does not
        # round; such a chunk would start every later chunk off a 32-byte boundary.
        chunk_rows = min(n_rows, alignment)
    return chunk_rows


def _causal_seq_lens(q_positions: Tensor, ratio: int, sk: int) -> Tensor:
    """Per-query causal key length under the indexer ``ratio``, clamped to ``sk``."""
    return ((q_positions + 1) // ratio).clamp(max=sk)


def _normalize_plain_causal_bounds(
    starts: Optional[Tensor],
    ends: Optional[Tensor],
    *,
    cp_size: int,
    packed_seq_params: Optional["PackedSeqParams"],
    varlen_is_plain_causal: bool,
) -> Tuple[Optional[Tensor], Optional[Tensor]]:
    """Drop plain-causal varlen bounds so the single-kernel indexer scorer stays reachable.

    ``build_dsattention_forward_mask`` emits explicit bounds even for the plain
    (non-packed, non-CP) causal case and flags them via ``varlen_is_plain_causal``.
    Those bounds are ``starts = 0`` and ``ends = arange(1, sq + 1).clamp(max=sk)``,
    which is exactly what :func:`_causal_seq_lens` reconstructs internally under
    ``_INDEXER_RATIO == 1``. Returning ``None`` here is therefore a no-op on
    semantics, but it lets :func:`_indexer_topk_bshd` take its ``starts is None``
    branch, which reaches the fused single-kernel ``indexer_forward_wrapper``
    instead of the per-head scoring loop in
    :func:`_compute_indexer_scores_chunk_with_global_rows`.

    The flag carries the mask builder's structural knowledge, so we avoid the
    per-forward host/device sync that a ``torch.equal`` bounds comparison would
    force on this common path. Genuine packed/CP/custom-position varlen is left
    untouched (``varlen_is_plain_causal`` is False there).
    """
    if cp_size == 1 and packed_seq_params is None and varlen_is_plain_causal:
        return None, None
    return starts, ends


def _topk_tie_break_bias(positions: Tensor, key_count: int, dtype: torch.dtype) -> Tensor:
    """Per-position tie-break bias; lower key indices get a larger bias.

    Shared by :func:`_add_indexer_topk_tie_break` and
    :func:`_remove_indexer_topk_tie_break` so the add and remove sides stay exact inverses.
    """
    step = _TOPK_TIE_BREAK_EPS / float(key_count - 1)
    return ((key_count - 1 - positions) * step).to(dtype=dtype)


def _add_indexer_topk_tie_break(scores: Tensor, *, inplace: bool = False) -> Tensor:
    """Prefer lower key indices for exact top-k score ties."""
    sk = scores.size(-1)
    if sk <= 1:
        return scores
    positions = torch.arange(sk, device=scores.device, dtype=torch.float32)
    bias = _topk_tie_break_bias(positions, sk, scores.dtype).view(*((1,) * (scores.ndim - 1)), sk)
    if inplace:
        return scores.add_(bias)
    return scores + bias


def _use_dense_indexer_topk_tie_break(scores: Tensor, topk_k: int) -> bool:
    """Return whether to bias the full score matrix before cuDNN top-k.

    The dense bias is useful for deterministic small-shape parity tests, but on
    long-context CUDA runs it is a full score-matrix elementwise pass before
    every top-k and dominates runtime. Real indexer scores are not expected to
    rely on exact finite ties for correctness, so keep the expensive full-matrix
    tie-break off the CUDA training path.
    """
    return topk_k < scores.size(-1) and not scores.is_cuda


def _remove_indexer_topk_tie_break(
    topk_scores: Tensor, topk_indices: Tensor, key_count: int
) -> Tensor:
    """Remove the deterministic top-k tie-break from selected score values."""
    if key_count <= 1:
        return topk_scores
    positions = topk_indices.clamp(min=0, max=key_count - 1).to(dtype=torch.float32)
    bias = _topk_tie_break_bias(positions, key_count, topk_scores.dtype)
    return torch.where(topk_indices >= 0, topk_scores - bias, topk_scores)


def _selectable_topk_scores(scores: Tensor) -> Tensor:
    """Scores the deterministic top-k may select: every value except NaN and ``-inf``.

    ``-inf`` is the mask value of the indexer scores (causal prefill, varlen starts), so it is
    never a member. ``+inf`` is the largest score, not a masked one, and must be selected like
    any other: the radix kernel ranks it above every finite score. NaN is dropped and a slot
    the raw kernel spent on a NaN is not refilled, so the members never include a NaN, but the
    member count does depend on where the kernel ranks NaN: radix keys put a positive NaN above
    ``+inf`` (it takes a top-K slot, and the row returns one member fewer per such NaN) and a
    sign-bit NaN below ``-inf`` (it takes no slot, and the row returns K). Both deterministic
    paths apply the same rule to the same raw result, so they agree either way.
    """
    return scores > float("-inf")


def _check_deterministic_topk_geometry(
    scores_flat: Tensor, seq_lens: Tensor, topk_indices: Tensor, topk_k: int
) -> None:
    n_rows, sk = scores_flat.shape
    if sk <= 0 or topk_k <= 0 or topk_k > sk:
        raise RuntimeError(
            f"invalid deterministic top-k geometry: rows={n_rows}, sk={sk}, topk={topk_k}"
        )
    if seq_lens.ndim != 1 or seq_lens.numel() != n_rows:
        raise RuntimeError(f"deterministic top-k sequence lengths must have shape ({n_rows},)")
    if topk_indices.numel() != n_rows * topk_k:
        raise RuntimeError(
            "deterministic top-k indices have an unexpected number of elements: "
            f"expected={n_rows * topk_k}, actual={topk_indices.numel()}"
        )


def _canonicalize_deterministic_topk_membership(
    scores_flat: Tensor,
    seq_lens: Tensor,
    topk_indices: Tensor,
    *,
    topk_k: int,
    return_topk_scores: bool,
) -> dict:
    """Resolve cutoff-score ties by ascending key index without dynamic shapes.

    The cuDNN CuTe radix kernel may return different members when more candidates
    share the final cutoff score than there are remaining top-k slots. Its raw
    result still determines the exact cutoff value. Reconstruct the selected set
    as every selectable score (:func:`_selectable_topk_scores`: not NaN, not ``-inf``)
    strictly above that cutoff plus the lowest-index cutoff ties, as many as the raw
    result holds selectable members. Prefix ranks and ``searchsorted`` compact that set
    into a fixed ``[R,K]`` result, so deterministic mode remains compatible with CUDA
    Graph capture.

    This is the canonical rule. It reads every in-row score, so it is used only when the
    installed frontend cannot break ties itself (see
    :func:`_canonicalize_lowest_index_tie_break_topk`).
    """
    n_rows, sk = scores_flat.shape
    _check_deterministic_topk_geometry(scores_flat, seq_lens, topk_indices, topk_k)

    raw_indices = topk_indices.reshape(n_rows, topk_k)
    row_limits = seq_lens.to(dtype=torch.int64).clamp(min=0, max=sk).view(n_rows, 1)
    safe_raw_indices = raw_indices.clamp(min=0, max=sk - 1).to(dtype=torch.int64)
    raw_scores = torch.gather(scores_flat, dim=1, index=safe_raw_indices)
    raw_valid = (
        (raw_indices >= 0)
        & (raw_indices < sk)
        & (raw_indices.to(dtype=torch.int64) < row_limits)
        & _selectable_topk_scores(raw_scores)
    )
    # A row without selectable raw members gets an +inf cutoff and a zero quota below.
    cutoff = torch.where(raw_valid, raw_scores, torch.full_like(raw_scores, float("inf"))).amin(
        dim=1
    )

    columns = torch.arange(sk, device=scores_flat.device, dtype=torch.int64).view(1, sk)
    candidate_valid = (columns < row_limits) & _selectable_topk_scores(scores_flat)
    desired_count = raw_valid.sum(dim=1, dtype=torch.int32)
    strictly_above = candidate_valid & (scores_flat > cutoff.unsqueeze(1))
    cutoff_ties = candidate_valid & (scores_flat == cutoff.unsqueeze(1))
    tie_quota = (desired_count - strictly_above.sum(dim=1, dtype=torch.int32)).clamp(min=0)
    tie_rank = torch.cumsum(cutoff_ties, dim=1, dtype=torch.int32)
    selected = strictly_above | (cutoff_ties & (tie_rank <= tie_quota.unsqueeze(1)))

    selected_prefix = torch.cumsum(selected, dim=1, dtype=torch.int32)
    targets = (
        torch.arange(1, topk_k + 1, device=scores_flat.device, dtype=torch.int32)
        .view(1, topk_k)
        .expand(n_rows, topk_k)
        .contiguous()
    )
    canonical_indices = torch.searchsorted(
        selected_prefix.contiguous(), targets, right=False, out_int32=True
    )
    canonical_valid = targets <= desired_count.unsqueeze(1)
    safe_canonical_indices = canonical_indices.clamp(max=sk - 1).to(dtype=torch.int64)
    canonical_indices = torch.where(
        canonical_valid, canonical_indices, torch.full_like(canonical_indices, -1)
    )

    canonical_scores = None
    if return_topk_scores:
        canonical_scores = torch.gather(scores_flat, dim=1, index=safe_canonical_indices)
        canonical_scores = torch.where(
            canonical_valid,
            canonical_scores,
            torch.full_like(canonical_scores, torch.finfo(scores_flat.dtype).min),
        )
    return {"indices": canonical_indices, "values": canonical_scores}


def _canonicalize_lowest_index_tie_break_topk(
    scores_flat: Tensor,
    seq_lens: Tensor,
    topk_indices: Tensor,
    *,
    topk_k: int,
    return_topk_scores: bool,
) -> dict:
    """Canonical deterministic top-k from a cuDNN ``tie_break=1`` result in O(rows * K).

    Returns exactly what :func:`_canonicalize_deterministic_topk_membership` returns for the
    same raw result: every selectable in-row score (not NaN, not ``-inf``; ``+inf`` is
    selected) strictly above the cutoff plus the lowest-index cutoff ties, in ascending index
    order, padded with ``-1`` indices and ``finfo.min`` values.

    That rule depends on the raw result only through its selectable in-row members, whose
    count and minimum (the cutoff) do not depend on how the kernel broke ties. With
    ``tie_break=1`` the radix kernel keeps every key above the cutoff key plus the lowest-index
    copies of the cutoff key, so the raw selectable members already are the canonical set
    (``+inf`` has a single radix key, so an ``+inf`` cutoff needs nothing more), except in one
    case:
    radix keys order ``+0.0`` above ``-0.0`` while the rule compares values. When the cutoff
    value is zero, the raw result holds every positive score plus ``q`` zeros chosen by sign;
    those rows replace their zeros with the ``q`` lowest-index in-row zeros of either sign
    (:func:`select_lowest_index_zero_ties`, which reads only those rows). Rows no longer
    than ``topk_k`` keep every in-row score and need no repair.

    Sorting the selected indices gives the canonical order. Shapes are fixed and no step
    synchronizes with the host, so the result stays CUDA Graph capturable.
    """
    n_rows, sk = scores_flat.shape
    _check_deterministic_topk_geometry(scores_flat, seq_lens, topk_indices, topk_k)

    raw_indices = topk_indices.reshape(n_rows, topk_k).to(dtype=torch.int32)
    row_limits = seq_lens.to(dtype=torch.int64).clamp(min=0, max=sk)
    safe_raw_indices = raw_indices.clamp(min=0, max=sk - 1).to(dtype=torch.int64)
    raw_scores = torch.gather(scores_flat, dim=1, index=safe_raw_indices)
    raw_valid = (
        (raw_indices >= 0)
        & (raw_indices < sk)
        & (raw_indices.to(dtype=torch.int64) < row_limits.view(n_rows, 1))
        & _selectable_topk_scores(raw_scores)
    )
    cutoff = torch.where(raw_valid, raw_scores, torch.full_like(raw_scores, float("inf"))).amin(
        dim=1
    )
    raw_zero = raw_valid & (raw_scores == 0)
    zero_cutoff = (cutoff == 0) & (row_limits > topk_k)
    zero_quotas = torch.where(
        zero_cutoff,
        raw_zero.sum(dim=1, dtype=torch.int32),
        torch.zeros((n_rows,), dtype=torch.int32, device=scores_flat.device),
    )
    zero_ties = select_lowest_index_zero_ties(
        scores_flat, row_limits.to(dtype=torch.int32), zero_quotas, topk_k
    )

    kept = raw_valid & ~(raw_zero & zero_cutoff.view(n_rows, 1))
    candidates = torch.cat(
        (
            torch.where(kept, raw_indices, torch.full_like(raw_indices, ZERO_TIE_SENTINEL)),
            zero_ties,
        ),
        dim=1,
    )
    # Valid indices are distinct, so stability only orders the sentinel padding.
    ordered = torch.sort(candidates, dim=1, stable=True)
    canonical_indices = ordered.values[:, :topk_k]
    canonical_valid = canonical_indices != ZERO_TIE_SENTINEL
    canonical_indices = torch.where(
        canonical_valid, canonical_indices, torch.full_like(canonical_indices, -1)
    )

    canonical_scores = None
    if return_topk_scores:
        # Zero-tie values come from the score buffer, so their sign bit is preserved.
        safe_zero_ties = zero_ties.clamp(max=sk - 1).to(dtype=torch.int64)
        candidate_scores = torch.cat(
            (raw_scores, torch.gather(scores_flat, dim=1, index=safe_zero_ties)), dim=1
        )
        canonical_scores = torch.gather(candidate_scores, dim=1, index=ordered.indices[:, :topk_k])
        canonical_scores = torch.where(
            canonical_valid,
            canonical_scores,
            torch.full_like(canonical_scores, torch.finfo(scores_flat.dtype).min),
        )
    return {"indices": canonical_indices, "values": canonical_scores}


def _supports_lowest_index_topk_tie_break() -> bool:
    """Whether cuDNN top-k can keep the lowest-index copies of the cutoff key itself.

    Requires an ``indexer_top_k_wrapper`` that names ``tie_break`` (``**kwargs`` does not
    count) on cuDNN frontend >= 1.31, the first release whose ``tie_break=1`` semantics were
    verified. Otherwise deterministic top-k falls back to the full-row canonicalization.
    """
    if _cudnn_dsa is None:
        return False
    wrapper = getattr(_cudnn_dsa, "indexer_top_k_wrapper", None)
    return (
        wrapper is not None
        and _accepts_named_parameter(wrapper, "tie_break")
        and _cudnn_frontend_at_least(_TOPK_TIE_BREAK_FE_VERSION)
    )


_SHORT_ROWS_PATH_LOGGED: set = set()


def _log_short_rows_path_once(topk_k: int, dtype: torch.dtype) -> None:
    """Log once per K and score dtype that short rows of a small-K top-k run in PyTorch."""
    key = (topk_k, dtype)
    if key in _SHORT_ROWS_PATH_LOGGED:
        return
    _SHORT_ROWS_PATH_LOGGED.add(key)
    logging.getLogger(__name__).info(
        "DSA top-k with K=%d on %s scores: rows of %d to %d keys are selected in PyTorch "
        "(cuDNN radix top-k returns duplicate or out-of-row ids on them).",
        topk_k,
        dtype,
        topk_k + 1,
        _cudnn_topk_min_reliable_k(dtype),
    )


def _exact_small_topk(
    scores_flat: Tensor, seq_lens: Tensor, *, topk_k: int, return_topk_scores: bool
) -> dict:
    """Top-k of the rows' in-row scores in PyTorch, for the rows cuDNN's kernel gets wrong.

    See :func:`_cudnn_topk_min_reliable_k` and :func:`_select_short_rows_exactly`.

    Returns what :func:`_canonicalize_deterministic_topk_membership` returns for a raw result
    holding a true top-K of each row's selectable in-row scores (not NaN, not ``-inf``): the
    ``min(K, selectable count)`` best, cutoff ties by ascending index, ``-1`` indices and
    ``finfo.min`` values in the unused slots. That is the deterministic contract, so it also
    serves deterministic mode, and it is a valid top-k for the non-deterministic one (whose
    order and tie choice are unspecified). Unlike the radix kernel, a NaN never takes a slot.

    Row chunks bound the full-width temporaries (masked scores and the canonicalization's
    masks and prefix ranks) to ``_DETERMINISTIC_TOPK_REPAIR_MAX_BYTES``. Shapes are fixed
    and nothing synchronizes with the host, so it stays CUDA Graph capturable.
    """
    n_rows, sk = scores_flat.shape
    device = scores_flat.device
    bytes_per_row = sk * (scores_flat.element_size() + 16) + 40 * topk_k
    chunk_rows = _bytes_to_chunk_rows(
        n_rows, bytes_per_row, _DETERMINISTIC_TOPK_REPAIR_MAX_BYTES, alignment=1
    )
    indices = torch.empty((n_rows, topk_k), dtype=torch.int32, device=device)
    values = (
        torch.empty((n_rows, topk_k), dtype=scores_flat.dtype, device=device)
        if return_topk_scores
        else None
    )
    columns = torch.arange(sk, device=device, dtype=torch.int64).view(1, sk)
    for row_start in range(0, n_rows, max(1, chunk_rows)):
        row_end = min(row_start + chunk_rows, n_rows)
        scores = scores_flat[row_start:row_end]
        lens = seq_lens[row_start:row_end]
        in_row = columns < lens.to(torch.int64).clamp(min=0, max=sk).view(-1, 1)
        candidates = torch.where(
            in_row & _selectable_topk_scores(scores), scores, torch.full_like(scores, float("-inf"))
        )
        top_values, top_indices = torch.topk(candidates, topk_k, dim=1)
        raw_indices = torch.where(
            top_values > float("-inf"), top_indices, torch.full_like(top_indices, -1)
        ).to(torch.int32)
        del candidates, top_values, top_indices
        result = _canonicalize_deterministic_topk_membership(
            scores.contiguous(),
            lens.contiguous(),
            raw_indices,
            topk_k=topk_k,
            return_topk_scores=return_topk_scores,
        )
        indices[row_start:row_end].copy_(result["indices"])
        if return_topk_scores:
            values[row_start:row_end].copy_(result["values"])
    return {"indices": indices, "values": values}


def _select_short_rows_exactly(
    result: dict,
    scores_flat: Tensor,
    seq_lens: Tensor,
    short_rows: Optional[Tensor],
    *,
    topk_k: int,
    return_topk_scores: bool,
) -> dict:
    """Replace the ``short_rows`` of a cuDNN top-k result by :func:`_exact_small_topk`.

    The kernel saw those rows with length 0 (all ``-1``); they hold at most
    :func:`_cudnn_topk_min_reliable_k` elements, so they are selected from that many leading
    columns, which costs ``rows x 14`` elements at most.
    """
    if short_rows is None:
        return result
    n_rows, sk = scores_flat.shape
    width = min(sk, _cudnn_topk_min_reliable_k(scores_flat.dtype))
    exact = _exact_small_topk(
        scores_flat[:, :width],
        seq_lens.clamp(max=width),
        topk_k=topk_k,
        return_topk_scores=return_topk_scores,
    )
    rows = short_rows.view(n_rows, 1)
    indices = torch.where(rows, exact["indices"], result["indices"].reshape(n_rows, topk_k))
    values = None
    if return_topk_scores:
        values = torch.where(rows, exact["values"], result["values"].reshape(n_rows, topk_k))
    return {"indices": indices, "values": values}


def _indexer_top_k_wrapper_chunked(
    scores_flat: Tensor,
    seq_lens: Tensor,
    topk_k: int,
    return_topk_scores: bool,
    deterministic: bool = False,
    topk_backend: str = "cudnn",
    topk_scratch_bytes: Optional[int] = None,
) -> dict:
    """Run cuDNN top-k in row chunks to bound wrapper scratch allocation.

    Each launch's scratch fits ``topk_scratch_bytes`` (``_TOPK_WRAPPER_MAX_SCRATCH_BYTES`` when
    None) and the frontend's int32 limit (:func:`_topk_wrapper_chunk_rows`).

    Deterministic mode returns the canonical membership and order of
    :func:`_canonicalize_deterministic_topk_membership`. With a frontend that supports
    ``tie_break`` it is derived from a ``tie_break=1`` launch at the same chunking as the
    non-deterministic path; otherwise the full-row canonicalization runs in small chunks.

    Every cuDNN top-k call in this module goes through here. The CSA paths
    (``csa_utils/fused_sparse_attention.py``) call the frontend directly with their own sizing
    and deterministic selection (the dense fallback row-chunks under its own 1 GiB score
    budget when only top-k is needed), so neither this scratch budget nor the ``tie_break``
    path applies to them.

    With ``topk_backend='deepselect'`` an eligible non-deterministic call
    (:func:`dsa_deepselect_topk.fallback_reason`) runs one DeepSelect launch over all rows
    instead, with the same output contract and no scratch; any other call runs cuDNN. Which
    one ran is logged once per reason and score dtype.

    Below :func:`_cudnn_topk_min_reliable_k` of the scores' dtype (``topk_k`` < 6 for FP32,
    < 14 for BF16), the radix kernel gets rows longer than ``topk_k`` but at most that many
    elements long wrong. Those rows reach it with length 0 and are selected by
    :func:`_exact_small_topk` (:func:`_select_short_rows_exactly`), which returns the
    deterministic canonical result for them in either mode; every other row is the kernel's.

    Scores may be FP32 or BF16; the selected values come back in the scores' dtype from either
    backend. The cuDNN radix top-k is compiled for a compact row-major ``[rows, cols]``
    tensor, so callers hand it contiguous scores, and its scratch is sized by the FP32 budget
    below, which over-estimates BF16 (one int32 buffer instead of two).
    """
    n_rows, sk = scores_flat.shape
    deterministic = bool(deterministic or torch.are_deterministic_algorithms_enabled())
    if topk_backend == "deepselect":
        reason = dsa_deepselect_topk.fallback_reason(scores_flat, seq_lens, topk_k, deterministic)
        dsa_deepselect_topk.log_topk_backend_once(topk_backend, reason, scores_flat.dtype)
        if reason is None:
            return dsa_deepselect_topk.deepselect_topk(
                scores_flat, seq_lens, topk_k, return_topk_scores
            )
    elif topk_backend != "cudnn":
        raise ValueError(
            f"DSA indexer top-k backend must be one of {dsa_deepselect_topk.TOPK_BACKENDS}, "
            f"got {topk_backend!r}."
        )
    all_seq_lens, short_rows = seq_lens, None
    reliable_k = _cudnn_topk_min_reliable_k(scores_flat.dtype)
    if topk_k < reliable_k:
        # Rows the kernel can get wrong at this K: length 0 takes its trivial branch, which
        # reads nothing; _select_short_rows_exactly selects them afterwards.
        short_rows = (seq_lens > topk_k) & (seq_lens <= reliable_k)
        seq_lens = torch.where(short_rows, torch.zeros_like(seq_lens), seq_lens).contiguous()
        _log_short_rows_path_once(topk_k, scores_flat.dtype)

    def finish(result: dict) -> dict:
        return _select_short_rows_exactly(
            result,
            scores_flat,
            all_seq_lens,
            short_rows,
            topk_k=topk_k,
            return_topk_scores=return_topk_scores,
        )

    chunk_rows = _topk_wrapper_chunk_rows(
        n_rows, sk, scores_flat.element_size(), max_scratch_bytes=topk_scratch_bytes
    )
    use_frontend_tie_break = deterministic and _supports_lowest_index_topk_tie_break()
    if deterministic and not use_frontend_tie_break:
        # Bound the masks, prefix ranks, and K-wide gather buffers used by the
        # fixed-shape cutoff repair. The estimate is deliberately conservative.
        alignment = _topk_wrapper_row_alignment(sk, scores_flat.element_size())
        repair_bytes_per_row = max(1, 16 * sk + 40 * topk_k)
        chunk_rows = min(
            chunk_rows,
            _bytes_to_chunk_rows(
                n_rows, repair_bytes_per_row, _DETERMINISTIC_TOPK_REPAIR_MAX_BYTES, alignment
            ),
        )
        if chunk_rows < n_rows and chunk_rows % alignment:
            # With the default budget, rows of more than about 4.2M FP32 columns fit less than
            # one aligned row group; launch one group so later chunk starts stay aligned.
            chunk_rows = min(n_rows, alignment)
    if deterministic:
        _log_deterministic_topk_path_once(use_frontend_tie_break, scores_flat.is_cuda)

    def run_chunk(chunk_scores: Tensor, chunk_seq_lens: Tensor) -> dict:
        if use_frontend_tie_break:
            result = _cudnn_dsa.indexer_top_k_wrapper(
                chunk_scores,
                chunk_seq_lens,
                top_k=topk_k,
                next_n=1,
                return_val=False,
                tie_break=_TOPK_LOWEST_INDEX_TIE_BREAK,
            )
            return _canonicalize_lowest_index_tie_break_topk(
                chunk_scores,
                chunk_seq_lens,
                result["indices"],
                topk_k=topk_k,
                return_topk_scores=return_topk_scores,
            )
        result = _cudnn_dsa.indexer_top_k_wrapper(
            chunk_scores, chunk_seq_lens, top_k=topk_k, next_n=1, return_val=return_topk_scores
        )
        if deterministic:
            return _canonicalize_deterministic_topk_membership(
                chunk_scores,
                chunk_seq_lens,
                result["indices"],
                topk_k=topk_k,
                return_topk_scores=return_topk_scores,
            )
        return result

    if chunk_rows >= n_rows:
        return finish(run_chunk(scores_flat, seq_lens))

    # Each chunk's result is copied into outputs allocated before the first launch and dropped
    # before the next one. The frontend allocates a launch's outputs before its scratch, so a
    # chunk result still alive at the next launch (as in the former collect-then-torch.cat) is
    # carved out of the scratch block just freed, and every later launch needs a second
    # scratch-sized segment, likewise cached eagerly: with an 8 GiB budget, two 8 GiB blocks in a
    # CUDA graph's private pool at 1M (16.02 GiB reserved against an 8.25 GiB allocated peak).
    indices = torch.empty((n_rows, topk_k), dtype=torch.int32, device=scores_flat.device)
    values = (
        torch.empty((n_rows, topk_k), dtype=scores_flat.dtype, device=scores_flat.device)
        if return_topk_scores
        else None
    )
    for row_start in range(0, n_rows, chunk_rows):
        row_end = min(row_start + chunk_rows, n_rows)
        tk_result = run_chunk(
            scores_flat[row_start:row_end].contiguous(), seq_lens[row_start:row_end].contiguous()
        )
        _copy_topk_chunk(indices[row_start:row_end], tk_result["indices"], "indices")
        if return_topk_scores:
            if tk_result["values"] is None:
                raise RuntimeError("cuDNN indexer_top_k_wrapper did not return values.")
            _copy_topk_chunk(values[row_start:row_end], tk_result["values"], "values")
        del tk_result

    return finish({"indices": indices, "values": values})


def _copy_topk_chunk(destination: Tensor, chunk: Tensor, name: str) -> None:
    """Copy one top-k chunk result into its output rows without a silent dtype or shape cast."""
    if chunk.dtype != destination.dtype or chunk.numel() != destination.numel():
        raise RuntimeError(
            f"cuDNN top-k chunk {name} have dtype {chunk.dtype} and {chunk.numel()} elements; "
            f"expected {destination.dtype} and {destination.numel()} ({tuple(destination.shape)})."
        )
    destination.copy_(chunk.reshape(destination.shape))


_DETERMINISTIC_TOPK_PATHS_LOGGED: set = set()


def _log_deterministic_topk_path_once(use_frontend_tie_break: bool, on_cuda: bool) -> None:
    """Log once per selection which deterministic top-k path runs and why.

    The fallback full-row canonicalization costs about 2.2 s per 1M CP64 rank-0 call
    against about 19 ms for ``tie_break=1``, and the zero-tie repair's PyTorch fallback
    (CUDA without Triton) scans whole rows, so both are reported as warnings.
    """
    wrapper = None if _cudnn_dsa is None else getattr(_cudnn_dsa, "indexer_top_k_wrapper", None)
    names_tie_break = wrapper is not None and _accepts_named_parameter(wrapper, "tie_break")
    zero_tie_backend = (
        "triton" if on_cuda and dsa_topk_zero_ties.HAVE_TRITON else ("torch" if on_cuda else "cpu")
    )
    key = (use_frontend_tie_break, names_tie_break, zero_tie_backend)
    if key in _DETERMINISTIC_TOPK_PATHS_LOGGED:
        return
    _DETERMINISTIC_TOPK_PATHS_LOGGED.add(key)
    frontend = _cudnn_frontend_version()
    logger = logging.getLogger(__name__)
    if not use_frontend_tie_break:
        logger.warning(
            "Deterministic DSA top-k uses the full-row canonicalization (slow: it reads every "
            "in-row score in small row chunks): cuDNN frontend %s, indexer_top_k_wrapper "
            "names tie_break=%s; tie_break=1 needs a wrapper naming it and frontend >= %s.",
            frontend,
            names_tie_break,
            _TOPK_TIE_BREAK_FE_VERSION,
        )
    elif zero_tie_backend == "torch":
        logger.warning(
            "Deterministic DSA top-k uses cuDNN tie_break=1 (frontend %s), but Triton is not "
            "installed: the signed-zero cutoff repair runs its PyTorch fallback over whole rows.",
            frontend,
        )
    else:
        logger.info(
            "Deterministic DSA top-k uses cuDNN tie_break=1 (frontend %s) with the %s "
            "signed-zero cutoff repair.",
            frontend,
            zero_tie_backend,
        )


def _indexer_score_chunk_rows(b: int, sq: int, sk: int) -> int:
    score_bytes_per_seq_row = max(1, b) * max(1, sk) * torch.finfo(torch.float32).bits // 8
    return _bytes_to_chunk_rows(
        sq,
        score_bytes_per_seq_row,
        _INDEXER_SCORE_CHUNK_MAX_BYTES,
        _INDEXER_SCORE_CHUNK_ROW_ALIGNMENT,
    )


def _compute_indexer_scores_chunk_with_global_rows(
    q_chunk_bshd: Tensor,
    k_bshd: Tensor,
    w_chunk_bsh: Tensor,
    *,
    row_start: int,
    indexer_ratio: int,
    sm_scale: float,
    seq_lens: Optional[Tensor] = None,
    k_bdk: Optional[Tensor] = None,
    key_positions: Optional[Tensor] = None,
) -> Tensor:
    """Compute indexer scores for a query chunk using global causal row positions.

    ``k_bdk`` (fp32 ``[b, idx_hd, sk]`` key) and ``key_positions`` (``arange(sk)``) are
    loop-invariant across query chunks; callers that chunk may precompute and pass them to
    avoid recomputing the key cast/transpose and arange on every chunk.
    """
    if indexer_ratio <= 0:
        raise RuntimeError(f"cuDNN DSA indexer ratio must be positive, got {indexer_ratio}.")
    if k_bshd.size(2) != 1:
        raise RuntimeError(f"cuDNN DSA indexer expects one key head, got {k_bshd.size(2)}.")

    b, sq, idx_nh, _idx_hd = q_chunk_bshd.shape
    sk = k_bshd.size(1)
    scores_chunk = torch.zeros((b, sq, sk), dtype=torch.float32, device=q_chunk_bshd.device)
    if k_bdk is None:
        k_bdk = k_bshd[:, :, 0, :].to(dtype=torch.float32).transpose(1, 2).contiguous()

    # Accumulate one head at a time to avoid materializing a [b, sq, idx_nh, sk] tensor.
    for head_idx in range(idx_nh):
        head_scores = torch.bmm(q_chunk_bshd[:, :, head_idx, :].to(dtype=torch.float32), k_bdk)
        head_scores.relu_()
        head_scores.mul_(w_chunk_bsh[:, :, head_idx].to(dtype=torch.float32).unsqueeze(-1))
        scores_chunk.add_(head_scores)

    if sm_scale != 1.0:
        scores_chunk.mul_(sm_scale)

    if seq_lens is None:
        query_positions = torch.arange(row_start, row_start + sq, device=q_chunk_bshd.device)
        seq_lens = _causal_seq_lens(query_positions, indexer_ratio, sk)
    else:
        if seq_lens.ndim != 1 or seq_lens.numel() != sq:
            raise RuntimeError(f"cuDNN DSA score chunk seq_lens must have shape ({sq},).")
        seq_lens = seq_lens.to(device=q_chunk_bshd.device, dtype=torch.int64).clamp(max=sk)
    if key_positions is None:
        key_positions = torch.arange(sk, device=q_chunk_bshd.device)
    scores_chunk.masked_fill_(
        key_positions.view(1, 1, sk) >= seq_lens.view(1, sq, 1), float("-inf")
    )
    return scores_chunk


def _indexer_topk_from_score_chunks(
    q_bshd: Tensor,
    k_bshd: Tensor,
    w_bsh: Tensor,
    seq_lens: Tensor,
    topk_k: int,
    return_topk_scores: bool,
    *,
    starts: Optional[Tensor] = None,
    ends: Optional[Tensor] = None,
    key_positions_i64: Optional[Tensor] = None,
    indexer_ratio: int = _INDEXER_RATIO,
    score_seq_lens: Optional[Tensor] = None,
    query_causal_start: Optional[int] = None,
    deterministic: bool = False,
    topk_backend: str = "cudnn",
    topk_scratch_bytes: Optional[int] = None,
) -> Tuple[Tensor, Optional[Tensor]]:
    b, sq, _idx_nh, _idx_hd = q_bshd.shape
    sk = k_bshd.size(1)
    if query_causal_start is not None:
        if query_causal_start < 0:
            raise RuntimeError("cuDNN DSA query causal start must be non-negative.")
        if score_seq_lens is not None:
            raise RuntimeError(
                "cuDNN DSA score chunks cannot combine a causal query offset "
                "with explicit score sequence lengths."
            )
    chunk_rows = _indexer_score_chunk_rows(b, sq, sk)
    seq_lens_b = seq_lens.view(b, sq)
    indices_chunks = []
    values_chunks = [] if return_topk_scores else None
    # Loop-invariant across chunks; computed lazily on first global-row chunk and reused.
    global_rows_k_bdk = None
    global_rows_key_positions = None

    for row_start in range(0, sq, chunk_rows):
        row_end = min(row_start + chunk_rows, sq)
        q_chunk = q_bshd[:, row_start:row_end].contiguous()
        w_chunk = w_bsh[:, row_start:row_end].contiguous()
        score_k_bshd = k_bshd
        score_sk = sk
        chunk_topk_k = topk_k
        if query_causal_start is not None:
            score_sk = min(sk, query_causal_start + row_end)
            score_k_bshd = k_bshd[:, :score_sk].contiguous()
            chunk_topk_k = min(topk_k, score_sk)
        score_chunk_seq_lens = (
            None if score_seq_lens is None else score_seq_lens[row_start:row_end].contiguous()
        )
        if query_causal_start is not None:
            scores_chunk = _indexer_forward_bshd_bottom_right(
                q_chunk, score_k_bshd, w_chunk, ratio=indexer_ratio
            )
        elif score_seq_lens is None and row_start == 0 and row_end == sq:
            scores_chunk = _indexer_forward_bshd_bottom_right(
                q_chunk, k_bshd, w_chunk, ratio=indexer_ratio
            )
        else:
            if global_rows_k_bdk is None:
                global_rows_k_bdk = (
                    k_bshd[:, :, 0, :].to(dtype=torch.float32).transpose(1, 2).contiguous()
                )
                global_rows_key_positions = torch.arange(sk, device=q_bshd.device)
            scores_chunk = _compute_indexer_scores_chunk_with_global_rows(
                q_chunk,
                k_bshd,
                w_chunk,
                row_start=row_start,
                indexer_ratio=indexer_ratio,
                sm_scale=_INDEXER_SOFTMAX_SCALE,
                seq_lens=score_chunk_seq_lens,
                k_bdk=global_rows_k_bdk,
                key_positions=global_rows_key_positions,
            )
        if starts is not None:
            scores_chunk = dsa_masking.apply_starts_ends_mask_to_scores(
                scores_chunk, starts[row_start:row_end], ends[row_start:row_end], key_positions_i64
            )
        scores_flat = scores_chunk.reshape(b * (row_end - row_start), score_sk).contiguous()
        use_tie_break = _use_dense_indexer_topk_tie_break(scores_flat, chunk_topk_k)
        scores_for_topk = (
            _add_indexer_topk_tie_break(scores_flat, inplace=True) if use_tie_break else scores_flat
        )
        chunk_seq_lens = seq_lens_b[:, row_start:row_end].reshape(-1).contiguous()
        tk_result = _indexer_top_k_wrapper_chunked(
            scores_for_topk,
            chunk_seq_lens,
            topk_k=chunk_topk_k,
            return_topk_scores=return_topk_scores,
            deterministic=deterministic,
            topk_backend=topk_backend,
            topk_scratch_bytes=topk_scratch_bytes,
        )
        topk_indices = tk_result["indices"].view(b, row_end - row_start, chunk_topk_k)
        topk_values = None
        if return_topk_scores:
            topk_values = tk_result["values"]
            if topk_values is None:
                raise RuntimeError("cuDNN indexer_top_k_wrapper did not return values.")
            topk_values = topk_values.view(b, row_end - row_start, chunk_topk_k)
            if use_tie_break:
                topk_values = _remove_indexer_topk_tie_break(topk_values, topk_indices, score_sk)
        topk_indices, topk_values = _pad_topk_result(topk_indices, topk_values, topk_k)
        indices_chunks.append(topk_indices)
        if return_topk_scores:
            values_chunks.append(topk_values)
        del scores_for_topk, scores_flat, scores_chunk

    return (
        torch.cat(indices_chunks, dim=1),
        torch.cat(values_chunks, dim=1) if return_topk_scores else None,
    )


def _pad_topk_result(
    topk_indices: Tensor, topk_scores: Optional[Tensor], target_topk: int
) -> Tuple[Tensor, Optional[Tensor]]:
    """Pad segment-local top-k results to the caller-requested K."""
    pad = target_topk - topk_indices.size(-1)
    if pad <= 0:
        return topk_indices, topk_scores
    index_pad = torch.full(
        (*topk_indices.shape[:-1], pad), -1, dtype=topk_indices.dtype, device=topk_indices.device
    )
    topk_indices = torch.cat((topk_indices, index_pad), dim=-1)
    if topk_scores is not None:
        score_pad = torch.full(
            (*topk_scores.shape[:-1], pad),
            torch.finfo(torch.float32).min,
            dtype=topk_scores.dtype,
            device=topk_scores.device,
        )
        topk_scores = torch.cat((topk_scores, score_pad), dim=-1)
    return topk_indices, topk_scores


def _packed_thd_kernel_applicable(
    *,
    b: int,
    sq: int,
    sk: int,
    device: torch.device,
    packed_cu_seqlens_q: Optional[Tensor],
    packed_cu_seqlens_k: Optional[Tensor],
    packed_max_seqlen_q: Optional[int],
    packed_max_seqlen_k: Optional[int],
    cp_size: int,
    cp_rank: int,
    local_packed_cp_query_start: int,
    local_packed_cp_query_len: Optional[int],
) -> bool:
    """Whether the general THD scorer can safely consume this metadata.

    This check is intentionally limited to structural facts available without reading a
    CUDA tensor on the host. Value-level validation remains the packed-layout builder's
    responsibility; doing it here would put a synchronization back in the layer hot path.
    """
    if (
        b != 1
        or cp_size < 1
        or not 0 <= cp_rank < cp_size
        or sk != sq * cp_size
        or local_packed_cp_query_start != 0
        or local_packed_cp_query_len not in (None, sq)
        or packed_cu_seqlens_q is None
        or packed_cu_seqlens_k is None
        or packed_max_seqlen_q is None
        or packed_max_seqlen_k is None
        or packed_max_seqlen_q <= 0
        or packed_max_seqlen_k <= 0
    ):
        return False
    if (
        packed_cu_seqlens_q.ndim != 1
        or packed_cu_seqlens_k.ndim != 1
        or packed_cu_seqlens_q.shape != packed_cu_seqlens_k.shape
        or packed_cu_seqlens_q.numel() < 2
    ):
        return False
    same_view = packed_cu_seqlens_q.device == packed_cu_seqlens_k.device and (
        packed_cu_seqlens_q is packed_cu_seqlens_k
        or (
            packed_cu_seqlens_q.data_ptr() == packed_cu_seqlens_k.data_ptr()
            and packed_cu_seqlens_q.storage_offset() == packed_cu_seqlens_k.storage_offset()
            and packed_cu_seqlens_q.stride() == packed_cu_seqlens_k.stride()
        )
    )
    same_boundaries = same_view or (
        not packed_cu_seqlens_q.is_cuda
        and not packed_cu_seqlens_k.is_cuda
        and torch.equal(packed_cu_seqlens_q, packed_cu_seqlens_k)
    )
    # The packed scorer restores sequence-local top-k indices with the Q-derived
    # row bounds. Differing K boundaries would silently map selected columns into
    # another packed sequence, so decline unless equality is provable without a
    # CUDA synchronization. Canonical self-attention schedulers preserve aliases.
    if not same_boundaries:
        return False
    if cp_size > 1:
        return sk % (2 * cp_size) == 0

    # The CP1 path forwards cu-seqlens directly to cuDNN, so prove its stricter
    # device, dtype, maximum-length, and contiguity requirements as well.
    if (
        packed_cu_seqlens_q.device != device
        or packed_cu_seqlens_k.device != device
        or packed_cu_seqlens_q.dtype != torch.int32
        or packed_cu_seqlens_k.dtype != torch.int32
        or packed_max_seqlen_q != packed_max_seqlen_k
        or packed_max_seqlen_q > sq
        or not packed_cu_seqlens_q.is_contiguous()
        or not packed_cu_seqlens_k.is_contiguous()
    ):
        return False
    return True


def _indexer_topk_packed_thd(
    q_bshd: Tensor,
    k_bshd: Tensor,
    w_bsh: Tensor,
    topk_k: int,
    return_topk_scores: bool,
    starts: Tensor,
    ends: Tensor,
    packed_cu_seqlens_q: Tensor,
    packed_cu_seqlens_k: Tensor,
    packed_max_seqlen_q: int,
    packed_max_seqlen_k: int,
    cp_size: int,
    cp_rank: int,
    local_packed_cp_query_start: int,
    local_packed_cp_query_len: Optional[int],
    deterministic: bool = False,
    scorer_options: Optional[IndexerScorerOptions] = None,
) -> Tuple[Tensor, Optional[Tensor]]:
    """Run cuDNN's general THD indexer for packed sequences at any CP size.

    At CP1 the original packed Q/K/W tensors and cu-seqlens are passed directly to
    cuDNN in one call. CP>1 retains the front/back segmented representation required by
    zigzag context parallelism. Top-k selection and sequence-local to global index
    restoration are shared by both representations.

    With ``scorer_options.skip_masked_score_fill`` and a frontend that supports it, the
    scorer is asked not to prefill the dense score buffer with ``-inf``. Every reader
    below is then clamped to the kernel's per-row column limit derived from the same
    segment layout that the kernel consumes.

    The selected scores returned for the indexer loss (``return_topk_scores``) follow the
    scorer's compute precision on every path, the every-column one included
    (:func:`_selected_scores_for_indexer_loss`): the BF16 scorer's own values, or, for
    ``scorer_options.precision == 'mxfp8'``, the selected keys' scores recomputed in FP32
    from the BF16 inputs.

    With ``scorer_options.scorer_backend == 'deepgemm'`` an eligible call
    (:func:`_deepgemm_scorer_fallback_reason`) is scored by DeepGEMM instead
    (:func:`_indexer_topk_packed_thd_deepgemm`), any other one by the cuDNN MXFP8 scorer
    below. The backend decides only which kernel selects; the loss-score rule above does not
    depend on it.
    """
    if scorer_options is None:
        scorer_options = IndexerScorerOptions()
    b, sq, _idx_nh, _idx_hd = q_bshd.shape
    sk = k_bshd.size(1)
    if not _packed_thd_kernel_applicable(
        b=b,
        sq=sq,
        sk=sk,
        device=q_bshd.device,
        packed_cu_seqlens_q=packed_cu_seqlens_q,
        packed_cu_seqlens_k=packed_cu_seqlens_k,
        packed_max_seqlen_q=packed_max_seqlen_q,
        packed_max_seqlen_k=packed_max_seqlen_k,
        cp_size=cp_size,
        cp_rank=cp_rank,
        local_packed_cp_query_start=local_packed_cp_query_start,
        local_packed_cp_query_len=local_packed_cp_query_len,
    ):
        raise RuntimeError("general packed THD scorer received incompatible layout metadata")
    max_score_k = _packed_thd_score_width(
        cp_size=cp_size, cp_rank=cp_rank, packed_max_seqlen_k=packed_max_seqlen_k
    )
    common = dict(
        q_bshd=q_bshd,
        k_bshd=k_bshd,
        w_bsh=w_bsh,
        topk_k=topk_k,
        return_topk_scores=return_topk_scores,
        starts=starts,
        ends=ends,
        packed_cu_seqlens_q=packed_cu_seqlens_q,
        cp_size=cp_size,
        max_score_k=max_score_k,
        scorer_options=scorer_options,
    )
    use_deepgemm = False
    if scorer_options.scorer_backend == "deepgemm":
        reason = _deepgemm_scorer_fallback_reason(
            q_bshd, k_bshd, w_bsh, deterministic=deterministic
        )
        dsa_deepgemm_scorer.log_scorer_backend_once(reason)
        use_deepgemm = reason is None
    if use_deepgemm:
        topk_indices, selection_scores = _indexer_topk_packed_thd_deepgemm(**common)
    else:
        topk_indices, selection_scores = _indexer_topk_packed_thd_cudnn(
            **common,
            packed_cu_seqlens_k=packed_cu_seqlens_k,
            packed_max_seqlen_q=packed_max_seqlen_q,
            packed_max_seqlen_k=packed_max_seqlen_k,
            cp_rank=cp_rank,
            deterministic=deterministic,
        )
    topk_indices, topk_scores = _selected_scores_for_indexer_loss(
        topk_indices,
        selection_scores,
        return_topk_scores=return_topk_scores,
        q_bshd=q_bshd,
        k_bshd=k_bshd,
        w_bsh=w_bsh,
        starts=starts,
        ends=ends,
        topk_k=topk_k,
        precision=scorer_options.precision,
    )
    return _pad_topk_result(topk_indices, topk_scores, topk_k)


def _packed_thd_score_width(*, cp_size: int, cp_rank: int, packed_max_seqlen_k: int) -> int:
    """Host bound on every row's key range of the general packed THD scorer.

    At CP1 the longest sequence. At CP>1 the longest segment prefix: the front segment of
    rank ``r`` sees ``(r + 1) * half`` keys of its sequence, the back one ``L - r * half``.
    """
    if cp_size == 1:
        return packed_max_seqlen_k
    max_k_half = packed_max_seqlen_k // (2 * cp_size)
    return max((cp_rank + 1) * max_k_half, packed_max_seqlen_k - cp_rank * max_k_half)


def _indexer_topk_packed_thd_cudnn(
    *,
    q_bshd: Tensor,
    k_bshd: Tensor,
    w_bsh: Tensor,
    topk_k: int,
    return_topk_scores: bool,
    starts: Tensor,
    ends: Tensor,
    packed_cu_seqlens_q: Tensor,
    packed_cu_seqlens_k: Tensor,
    packed_max_seqlen_q: int,
    packed_max_seqlen_k: int,
    cp_size: int,
    cp_rank: int,
    max_score_k: int,
    deterministic: bool,
    scorer_options: IndexerScorerOptions,
) -> Tuple[Tensor, Optional[Tensor]]:
    """cuDNN dense scorer + top-k of :func:`_indexer_topk_packed_thd`.

    Returns global top-k indices ``(1, sq, min(topk_k, max_score_k))`` and, when asked, the
    scorer's own values in the same slots (both unpadded).
    """
    _b, sq, _idx_nh, _idx_hd = q_bshd.shape
    sk = k_bshd.size(1)
    device = q_bshd.device
    score_q_causal_offsets: Optional[Tensor] = None
    if cp_size == 1:
        score_q = q_bshd[0]
        score_k = k_bshd[0]
        score_w = w_bsh[0]
        score_cu_q = packed_cu_seqlens_q
        score_cu_k = packed_cu_seqlens_k
        max_score_q = packed_max_seqlen_q
    else:
        segment_divisor = 2 * cp_size
        layout = dsa_layout.build_packed_cp_indexer_layout(
            packed_cu_seqlens_q.to(device=device),
            packed_cu_seqlens_k.to(device=device),
            cp_size=cp_size,
            cp_rank=cp_rank,
            key_size=sk,
        )
        score_q = q_bshd[0]
        score_k = k_bshd[0].index_select(0, layout.source_indices).contiguous()
        score_w = w_bsh[0]
        score_cu_q = layout.segment_cu_q.to(dtype=torch.int32)
        score_cu_k = layout.segment_cu_k.to(dtype=torch.int32)
        # Restore each Q segment's sequence-relative position within its K prefix.
        score_q_causal_offsets = (
            (layout.segment_k_lengths - layout.segment_q_lengths).to(dtype=torch.int32).contiguous()
        )
        max_score_q = packed_max_seqlen_q // segment_divisor

    skip_fill = scorer_options.skip_masked_score_fill and _supports_indexer_clean_logits()
    if scorer_options.skip_masked_score_fill and not skip_fill:
        _log_clean_logits_unavailable_once()
    precision_kwargs = {}
    if scorer_options.precision == "mxfp8":
        # Only the scorer consumes the quantized tensors; the loss and indexer backward
        # keep the caller's BF16 Q/K.
        score_q, score_k, precision_kwargs = _quantize_packed_thd_scorer_inputs_mxfp8(
            score_q, score_k, score_w, score_cu_q, score_cu_k
        )
    scores = _indexer_forward_wrapper_with_warning(
        score_q,
        score_k,
        score_w,
        ratio=_INDEXER_RATIO,
        sm_scale=_INDEXER_SOFTMAX_SCALE,
        cu_seqlens_q=score_cu_q,
        cu_seqlens_k=score_cu_k,
        max_seqlen_q=max_score_q,
        max_seqlen_k=max_score_k,
        **(
            {"q_causal_offsets": score_q_causal_offsets}
            if score_q_causal_offsets is not None
            else {}
        ),
        **({"clean_logits": False} if skip_fill else {}),
        **precision_kwargs,
        **_deepselect_score_out_kwargs(
            n_rows=score_q.size(0),
            width=max_score_k,
            topk_k=min(topk_k, max_score_k),
            device=device,
            deterministic=deterministic,
            topk_backend=scorer_options.topk_backend,
        ),
    )["scores"]

    # Without the prefill only [0, column_limit) of each row is defined. Rows outside
    # every segment are never written, so their limit is zero.
    column_limits = (
        _packed_thd_score_column_limits(
            score_cu_q, score_cu_k, score_q_causal_offsets, num_rows=sq, ratio=_INDEXER_RATIO
        )
        if skip_fill
        else None
    )

    score_topk = min(topk_k, max_score_k)
    if score_topk == max_score_k:
        # Ranking is unnecessary when K covers every score column. This also
        # avoids cuDNN FE's vectorized-output restriction for large odd K.
        columns = torch.arange(score_topk, dtype=torch.int32, device=device).view(1, 1, score_topk)
        topk_indices = columns + starts.view(1, sq, 1).to(dtype=torch.int32)
        if column_limits is not None:
            # The caller masks by bounds and finiteness; drop undefined columns first.
            topk_indices = torch.where(
                columns < column_limits.view(1, sq, 1),
                topk_indices,
                torch.full_like(topk_indices, -1),
            )
        topk_scores = scores.view(1, sq, score_topk) if return_topk_scores else None
        return topk_indices, topk_scores

    local_seq_lens = ends - starts
    if column_limits is not None:
        local_seq_lens = torch.minimum(
            local_seq_lens, column_limits.to(local_seq_lens.dtype)
        ).clamp(min=0)
    local_seq_lens = local_seq_lens.clamp(max=max_score_k).to(torch.int32).contiguous()
    use_tie_break = _use_dense_indexer_topk_tie_break(scores, score_topk)
    scores_for_topk = _add_indexer_topk_tie_break(scores, inplace=True) if use_tie_break else scores
    tk_result = _indexer_top_k_wrapper_chunked(
        scores_for_topk,
        local_seq_lens,
        topk_k=score_topk,
        return_topk_scores=return_topk_scores,
        deterministic=deterministic,
        topk_backend=scorer_options.topk_backend,
        topk_scratch_bytes=scorer_options.topk_scratch_bytes,
    )
    topk_indices = tk_result["indices"].view(1, sq, score_topk)
    topk_scores = None
    if return_topk_scores:
        topk_scores = tk_result["values"]
        if topk_scores is None:
            raise RuntimeError("cuDNN indexer_top_k_wrapper did not return values.")
        topk_scores = topk_scores.view(1, sq, score_topk)
        if use_tie_break:
            topk_scores = _remove_indexer_topk_tie_break(topk_scores, topk_indices, max_score_k)

    valid = topk_indices >= 0
    topk_indices = torch.where(
        valid, topk_indices + starts.view(1, sq, 1).to(dtype=topk_indices.dtype), topk_indices
    )
    return topk_indices, topk_scores


def _recomputes_indexer_loss_scores(precision: str) -> bool:
    """Whether the selected scores for the indexer loss are recomputed from the BF16 inputs.

    True exactly when the selection scorer computes in MXFP8 (``dsa_indexer_precision=
    'mxfp8'``), whichever kernel scores and whatever dtype its scores come in: MXFP8 then
    decides only which keys are selected. A scorer that computes in BF16 keeps its own
    values, which already are the BF16 path's: the dense BF16 scorer's FP32 scores today,
    and a future BF16-compute scorer that writes BF16 scores would keep its values as well.
    """
    return precision == "mxfp8"


def _selected_scores_for_indexer_loss(
    topk_indices: Tensor,
    selection_scores: Optional[Tensor],
    *,
    return_topk_scores: bool,
    q_bshd: Tensor,
    k_bshd: Tensor,
    w_bsh: Tensor,
    starts: Tensor,
    ends: Tensor,
    topk_k: int,
    precision: str,
) -> Tuple[Tensor, Optional[Tensor]]:
    """The selected scores the indexer loss consumes for one packed THD selection.

    ``topk_indices`` ``(1, sq, n)`` holds global key ids (``-1`` unselected) and
    ``selection_scores`` the selection scorer's values in the same slots. The loss is on
    exactly when the caller asked for scores (``return_topk_scores``), whatever the kernel
    returned: a call without them (a frozen indexer or a selection-only call) keeps its
    indices, returns no scores and never recomputes, and a loss-on call without values
    raises. A BF16-compute scorer's values are returned unchanged
    (:func:`_recomputes_indexer_loss_scores`). For an MXFP8-compute scorer they only mark the
    selections the caller would drop: a slot whose value is not finite (a ``-inf`` prefill
    column, a NaN score), outside its row's ``[starts, ends)`` or past the keys becomes
    ``-1``, so such a slot or row still ends with no key, and the remaining keys are scored
    again by :func:`_recompute_selected_indexer_log_probs`. Given the selection, the KL
    predict and its gradient are then the BF16 path's.
    """
    if not return_topk_scores:
        return topk_indices, None
    if selection_scores is None:
        raise RuntimeError(
            "the DSA indexer selection scorer returned no selected scores for a call with the "
            "indexer loss on (return_topk_scores=True)."
        )
    if not _recomputes_indexer_loss_scores(precision):
        return topk_indices, selection_scores
    sq, sk = q_bshd.size(1), k_bshd.size(1)
    valid = (
        (topk_indices >= 0)
        & (topk_indices >= starts.view(1, sq, 1))
        & (topk_indices < ends.view(1, sq, 1))
        & (topk_indices < sk)
        & torch.isfinite(selection_scores)
    )
    topk_indices = torch.where(valid, topk_indices, torch.full_like(topk_indices, -1))
    return topk_indices, _recompute_selected_indexer_log_probs(
        q_bshd, k_bshd, w_bsh, topk_indices, topk_k=topk_k
    )


def _recompute_selected_indexer_log_probs(
    q_bshd: Tensor, k_bshd: Tensor, w_bsh: Tensor, topk_indices: Tensor, *, topk_k: int
) -> Tensor:
    """FP32 indexer log-probabilities over each row's selected keys (``-inf`` at ``-1``).

    cuDNN's sparse indexer score recompute evaluates ``softmax_S(sum_h relu(q_h . k_j) w_h)``
    in FP32 from the BF16 ``q_bshd`` ``(1, sq, H, D)``, ``k_bshd`` ``(1, sk, 1, D)`` and
    ``w_bsh`` over the selected set ``S`` (``topk_indices`` ``(1, sq, n)``, global packed
    key ids, ``-1`` unselected; masked by the kernel, so the valid slots need not be a
    prefix). The same math as the dense BF16 scorer, on the selected keys only. The result is
    ``log(max(p, FLT_MIN))``: the selected logits minus the row's log-sum-exp over ``S``.
    Every consumer of the selected scores takes a per-row softmax over a subset of ``S``
    (``masked_log_softmax``), which is shift invariant, so this equals passing the logits
    themselves; only slots with ``p < FLT_MIN`` read -87.3 instead of their exact
    log-probability. Those are the logits more than 87.3 below the row's log-sum-exp over
    ``S``, which exceeds the row's maximum by up to ``ln |S|``: every logit more than 87.3
    below the maximum, and at ``|S| = 2048`` possibly one only about 79.7 below it. The backward
    clamps ``p`` to ``FLT_MIN`` as well, so the gradient is unchanged; the reported KL value
    is not: where the attention target puts mass on such a slot, its term is capped near
    87.3 nats while the BF16 path's keeps growing with the gap, so the KL reads lower than
    the BF16 path's. The indices are padded with ``-1`` to ``topk_k`` rounded up to 128 (the
    kernel's tile), one shape per configured top-k, so a narrow call never compiles a new
    kernel variant.
    """
    recompute = getattr(_cudnn_dsa, "sparse_indexer_score_recompute_wrapper", None)
    if recompute is None:
        raise RuntimeError(
            f"cuDNN frontend {_cudnn_frontend_version()} lacks "
            "sparse_indexer_score_recompute_wrapper, needed for the indexer loss of "
            "dsa_indexer_precision='mxfp8' (it recomputes the selected scores in FP32 from "
            "the BF16 indexer inputs)."
        )
    n_selected = topk_indices.size(-1)
    padded_topk = round_up_to_nearest_multiple(
        max(topk_k, n_selected), _SPARSE_INDEXER_RECOMPUTE_TOPK_ALIGNMENT
    )
    indices = torch.nn.functional.pad(
        topk_indices.to(torch.int32), (0, padded_topk - n_selected), value=-1
    ).contiguous()
    predict = recompute(
        q_bshd.contiguous(),
        k_bshd.squeeze(2).contiguous(),
        w_bsh.contiguous(),
        indices,
        qhead_per_kv_head=q_bshd.size(2),
        topk_indices_global=False,
    )["predict"][..., :n_selected]
    log_probs = torch.log(predict.float().clamp_min(_CLIP_PROB_MIN))
    return torch.where(topk_indices >= 0, log_probs, torch.full_like(log_probs, float("-inf")))


def _packed_thd_row_lengths(
    starts: Tensor,
    ends: Tensor,
    packed_cu_seqlens_q: Tensor,
    *,
    cp_size: int,
    num_rows: int,
    width: int,
) -> Tensor:
    """Per-row key count ``[starts, starts + length)`` the DeepGEMM scorer covers (int32).

    Rows inside a packed segment get ``min(ends - starts, width)``: their causal key range,
    which equals the cuDNN scorer's per-row column limit (front segment of CP rank ``r``:
    offset ``r * half``; back segment: ``L - r * half - half``; both give the query's
    position in its sequence plus one). Rows past the covered rows (``cu_q[-1]`` at CP1,
    ``2 * sum(len // (2 * cp))`` at CP>1) belong to no segment and get 0, as on the
    skip-fill cuDNN path; their ``ks = ke = starts`` (``cu_q[-1]``) can only widen the key
    span of the one DeepGEMM query block that straddles the covered boundary. Device ops
    only; ``width`` is a host bound.
    """
    cu_q = packed_cu_seqlens_q.to(device=starts.device, dtype=torch.int64)
    if cp_size == 1:
        covered = cu_q[-1]
    else:
        covered = 2 * torch.div(cu_q[1:] - cu_q[:-1], 2 * cp_size, rounding_mode="floor").sum()
    rows = torch.arange(num_rows, dtype=torch.int64, device=starts.device)
    lengths = (ends.to(torch.int64) - starts.to(torch.int64)).clamp(min=0, max=width)
    return torch.where(rows < covered, lengths, torch.zeros_like(lengths)).to(torch.int32)


def _deepgemm_scorer_fallback_reason(
    q_bshd: Tensor, k_bshd: Tensor, w_bsh: Tensor, *, deterministic: bool
) -> Optional[str]:
    """Why this call cannot use the DeepGEMM scorer (``None`` if it can); host facts only.

    Adds the runtime deterministic flag, the cuDNN frontend and the JIT state to
    :func:`dsa_deepgemm_scorer.static_fallback_reason`. The frontend must have the radix
    top-k out-of-bounds lane guard (>= 1.29), as for the skip-fill scorer: DeepGEMM leaves
    the logits past each row's length unwritten, and a call DeepSelect does not take is read
    by cuDNN's top-k. The rule holds for every call, so a run with dynamic CP never switches
    scorers between batches. A cold specialization is warmed up here on the first eager call;
    inside CUDA graph capture it raises instead, before any deep_gemm call. A device other
    than the first one this process ran DeepGEMM on falls back (one DeepGEMM device per
    process, :mod:`dsa_deepgemm_scorer`).
    """
    num_heads, head_dim = q_bshd.size(2), q_bshd.size(3)
    reason = dsa_deepgemm_scorer.static_fallback_reason(
        device=q_bshd.device,
        num_heads=num_heads,
        head_dim=head_dim,
        q_dtype=q_bshd.dtype,
        k_dtype=k_bshd.dtype,
        w_dtype=w_bsh.dtype,
        deterministic=bool(deterministic or torch.are_deterministic_algorithms_enabled()),
    )
    if reason is None and not _cudnn_frontend_at_least(_TOPK_OOB_LANE_GUARD_FE_VERSION):
        reason = (
            f"cuDNN frontend {_cudnn_frontend_version()} is older than 1.29: its top-k lacks "
            "the out-of-bounds lane guard that reading DeepGEMM's logits needs"
        )
    if reason is None:
        reason = dsa_deepgemm_scorer.jit_problem(q_bshd.device, num_heads, head_dim)
    return reason


def _deepgemm_quantized_q(q_rows: Tensor) -> Tuple[Tensor, Tensor]:
    """TE MXFP8 Q ``[rows, H, 128]`` with packed UE8M0 scales ``[rows, H]`` of one call's rows.

    Quantized per DeepGEMM call (row chunk): one TE MXFP8 cast takes at most
    :data:`_TE_MXFP8_CAST_MAX_ROWS` // H query rows, which every chunk of
    :func:`_deepgemm_row_chunks` respects.
    """
    return indexer_quantization.quantize_indexer_mxfp8_packed_ue8m0(q_rows.contiguous())


def _deepgemm_quantized_k(k_bshd: Tensor) -> Tuple[Tensor, Tensor]:
    """TE MXFP8 K ``[sk, 128]`` with packed UE8M0 scales ``[sk]``, shared by every row chunk.

    One cast, so at most :data:`_TE_MXFP8_CAST_MAX_ROWS` (4194240) keys; a 1M-token call
    gathers 1048576.
    """
    return indexer_quantization.quantize_indexer_mxfp8_packed_ue8m0(k_bshd[0, :, 0].contiguous())


def _deepgemm_packed_thd_logits(
    q_bshd: Tensor, k_bshd: Tensor, w_bsh: Tensor, ks: Tensor, ke: Tensor, width: int
) -> Tensor:
    """DeepGEMM BF16 logits ``[sq, width]`` of the packed THD rows over the original K.

    One DeepGEMM call, so at most :func:`dsa_deepgemm_scorer.max_rows_per_call` rows.
    """
    q_fp8, q_scale = _deepgemm_quantized_q(q_bshd[0])
    k_fp8, k_scale = _deepgemm_quantized_k(k_bshd)
    return dsa_deepgemm_scorer.mqa_logits(
        q_fp8, q_scale, k_fp8, k_scale, w_bsh[0].contiguous(), ks, ke, max_seqlen_k=width
    )


def _deepgemm_row_chunks(
    n_rows: int, num_heads: int, *, score_width: int = 0, scratch_bytes: Optional[int] = None
) -> list[tuple[int, int]]:
    """Partition independent queries by kernel limits and physical BF16 score bytes.

    A slab covers every candidate key for each query. The SM100 MXFP8 provider
    pads its 384-key tile to a 1024-byte stride and its row count to 128/H.
    Chunk starts use 128-row alignment for the
    TE and DeepGEMM inputs. One aligned group is the minimum for long inputs.
    DeepSelect reads the scores in place. A cuDNN selection fallback has its
    own bounded scratch allocation, which can coexist with the score slab.
    """
    alignment = _DEEPGEMM_CHUNK_ROW_ALIGNMENT
    limit = min(
        dsa_deepgemm_scorer.max_rows_per_call(num_heads), _TE_MXFP8_CAST_MAX_ROWS // num_heads
    )
    if score_width:
        score_alignment = dsa_deepgemm_scorer.LOGITS_ROW_ALIGNMENT_BYTES
        # DeepGEMM csrc/apis/attention.hpp allocates [align(Sq, 128/H),
        # align(align(Sk, kMQALogitsSplitKV), 1024/sizeof(BF16))] before slicing.
        tiled_width = round_up_to_nearest_multiple(score_width, 384)
        row_bytes = round_up_to_nearest_multiple(2 * tiled_width, score_alignment)
        budget = _TOPK_WRAPPER_MAX_SCRATCH_BYTES if scratch_bytes is None else scratch_bytes
        q_tile = 128 // num_heads
        rows = (budget // row_bytes // q_tile) * q_tile
        limit = min(limit, max(alignment, rows))
    if n_rows <= limit:
        return [(0, n_rows)]
    step = limit // alignment * alignment
    return [(start, min(start + step, n_rows)) for start in range(0, n_rows, step)]


def _deepgemm_logits_topk(
    logits: Tensor,
    lengths: Tensor,
    topk_k: int,
    topk_backend: str,
    topk_scratch_bytes: Optional[int] = None,
) -> Tuple[Tensor, Tensor]:
    """Local top-k indices (int32) and BF16 values of DeepGEMM logits ``[rows, width]``.

    The backend is chosen once, on the tensor it will read. DeepSelect reads the logits in
    place when :func:`dsa_deepselect_topk.fallback_reason` allows it. Otherwise cuDNN's BF16
    radix top-k reads the compact full-row view (it is compiled for compact rows), and its
    out-of-bounds lane guard (frontend >= 1.29, required by
    :func:`_deepgemm_scorer_fallback_reason`) keeps it inside each row's length, so the
    unwritten columns are never read. The values are always returned.
    """
    backend, scores = "cudnn", dsa_deepgemm_scorer.full_row_view(logits)
    if topk_backend == "deepselect":
        reason = dsa_deepselect_topk.fallback_reason(logits, lengths, topk_k, False)
        if reason is None:
            backend, scores = "deepselect", logits
        else:
            dsa_deepselect_topk.log_topk_backend_once(topk_backend, reason, logits.dtype)
    result = _indexer_top_k_wrapper_chunked(
        scores,
        lengths,
        topk_k=topk_k,
        return_topk_scores=True,
        deterministic=False,
        topk_backend=backend,
        topk_scratch_bytes=topk_scratch_bytes,
    )
    if result["values"] is None:
        raise RuntimeError("the DSA top-k did not return the selected values.")
    return result["indices"], result["values"]


def _indexer_topk_packed_thd_deepgemm(
    *,
    q_bshd: Tensor,
    k_bshd: Tensor,
    w_bsh: Tensor,
    topk_k: int,
    return_topk_scores: bool,
    starts: Tensor,
    ends: Tensor,
    packed_cu_seqlens_q: Tensor,
    cp_size: int,
    max_score_k: int,
    scorer_options: IndexerScorerOptions,
) -> Tuple[Tensor, Optional[Tensor]]:
    """DeepGEMM MXFP8 scorer + BF16 top-k of :func:`_indexer_topk_packed_thd`.

    Row ``r`` is scored over keys ``[ks, ke)`` = ``[starts, starts + length)`` of the
    original K (:func:`_packed_thd_row_lengths`), so a selected column ``t`` restores to the
    global key ``ks + t``, exactly what the cuDNN path returns (``topk_indices + starts``).
    No duplicated-prefix K pool is built. The top-k always asks for the selected values, so
    an indices-only call (a checkpoint's first call) and a call that keeps the scores (its
    replay) run the identical top-k invocation on bitwise-identical logits; the values only
    mark non-finite selections for the caller. Each call's top-k backend is chosen once
    (:func:`_deepgemm_logits_topk`). Query rows are quantized, scored, and selected in slabs
    within the configured score budget and the TE and DeepGEMM kernel limits. Only the
    selected outputs survive each slab. K is quantized once for all query slabs.

    Returns global top-k indices ``(1, sq, min(topk_k, max_score_k))`` and, when
    ``return_topk_scores``, the selected BF16 logits in the same slots (both unpadded).
    """
    sq = q_bshd.size(1)
    sk = k_bshd.size(1)
    device = q_bshd.device
    width = max_score_k
    lengths = _packed_thd_row_lengths(
        starts, ends, packed_cu_seqlens_q, cp_size=cp_size, num_rows=sq, width=width
    )
    ks = starts.clamp(min=0, max=sk).to(torch.int32).contiguous()
    ke = (ks + lengths).contiguous()
    score_topk = min(topk_k, width)
    every_key = score_topk == width
    if every_key:
        # Every in-row key is selected: no ranking. The logits are needed only to mark
        # non-finite selections when the scores are kept.
        columns = torch.arange(width, dtype=torch.int32, device=device).view(1, width)
        every_key_indices = torch.where(
            columns < lengths.view(sq, 1), columns + ks.view(sq, 1), torch.full_like(columns, -1)
        ).view(1, sq, width)
        if not return_topk_scores:
            return every_key_indices, None

    chunks = _deepgemm_row_chunks(
        sq, q_bshd.size(2), score_width=width, scratch_bytes=scorer_options.topk_scratch_bytes
    )
    k_fp8, k_scale = _deepgemm_quantized_k(k_bshd)
    w = w_bsh[0].contiguous()
    local_indices: Optional[Tensor] = None
    values: Optional[Tensor] = None
    if len(chunks) > 1:
        values = torch.empty((sq, score_topk), dtype=torch.bfloat16, device=device)
        if not every_key:
            local_indices = torch.empty((sq, score_topk), dtype=torch.int32, device=device)
    for row_start, row_end in chunks:
        rows = slice(row_start, row_end)
        q_fp8, q_scale = _deepgemm_quantized_q(q_bshd[0, rows])
        logits = dsa_deepgemm_scorer.mqa_logits(
            q_fp8, q_scale, k_fp8, k_scale, w[rows], ks[rows], ke[rows], max_seqlen_k=width
        )
        del q_fp8, q_scale
        if every_key:
            chunk_indices, chunk_values = None, logits
        else:
            chunk_indices, chunk_values = _deepgemm_logits_topk(
                logits,
                lengths[rows],
                score_topk,
                scorer_options.topk_backend,
                scorer_options.topk_scratch_bytes,
            )
        del logits
        if len(chunks) == 1:
            local_indices, values = chunk_indices, chunk_values
        else:
            values[rows].copy_(chunk_values)
            if chunk_indices is not None:
                local_indices[rows].copy_(chunk_indices)
        del chunk_indices, chunk_values

    if every_key:
        return every_key_indices, values.unsqueeze(0)
    local_indices = local_indices.view(1, sq, score_topk)
    topk_indices = torch.where(
        local_indices >= 0, local_indices + ks.view(1, sq, 1), torch.full_like(local_indices, -1)
    )
    if not return_topk_scores:
        return topk_indices, None
    return topk_indices, values.view(1, sq, score_topk)


# cuDNN's SM100 scorer binds a caller ``out`` directly only when its row width is a multiple of
# 4 FP32 elements (its TMA store alignment); otherwise it stages through a padded buffer and
# copies back, and rejects that copy with ``clean_logits=False``. Only frontend 1.31 was
# checked to bind a row-padded ``out`` without a copy.
_CUDNN_SCORE_OUT_WIDTH_ALIGNMENT = 4
_SCORE_OUT_FE_VERSION = (1, 31)


def _deepselect_score_out_kwargs(
    *,
    n_rows: int,
    width: int,
    topk_k: int,
    device: torch.device,
    deterministic: bool,
    topk_backend: str,
) -> dict:
    """``out=`` for the dense THD scorer when DeepSelect will read a padded-stride buffer.

    DeepSelect needs a score row stride that is a multiple of 1024 bytes. The scorer
    allocates ``[rows, width]`` (``width`` rounded to 4 elements), which already satisfies
    that for every rank width of 1M-token CP64 and 128K-token CP32 calls: 1M CP64 widths are
    multiples of 8192 elements, 128K ones multiples of 2048 at CP32 (and of 1024 at CP64).
    For other widths that DeepSelect would take, the scorer writes into a view of a buffer
    whose rows are padded to the stride instead: frontend >= 1.31 binds such an ``out``
    directly (its own row padding uses the same strided view), so nothing is copied. Calls
    that will not use DeepSelect, and older frontends, keep the default buffer (and the
    top-k then falls back to cuDNN for an unaligned width).
    """
    if topk_backend != "deepselect" or topk_k >= width:
        return {}
    deterministic = bool(deterministic or torch.are_deterministic_algorithms_enabled())
    if (
        dsa_deepselect_topk.static_fallback_reason(
            n_rows=n_rows,
            width=width,
            topk_k=topk_k,
            dtype=torch.float32,
            device=device,
            deterministic=deterministic,
        )
        is not None
    ):
        return {}
    row_stride = dsa_deepselect_topk.score_row_stride(width, torch.float32)
    if (
        row_stride == width
        or width % _CUDNN_SCORE_OUT_WIDTH_ALIGNMENT
        or not _cudnn_frontend_at_least(_SCORE_OUT_FE_VERSION)
        or not _accepts_named_parameter(_cudnn_dsa.indexer_forward_wrapper, "out")
    ):
        return {}
    buffer = torch.empty((n_rows, row_stride), dtype=torch.float32, device=device)
    return {"out": buffer[:, :width]}


def _mxfp8_scorer_device_problem(device: torch.device) -> Optional[str]:
    """Why ``device`` cannot run the cuDNN MXFP8 dense indexer scorer, or None."""
    if device.type != "cuda":
        return f"the MXFP8 scorer needs CUDA tensors, got device {device}"
    capability = torch.cuda.get_device_capability(device)
    if capability[0] < _MXFP8_SCORER_MIN_SM_MAJOR:
        return f"SM{_MXFP8_SCORER_MIN_SM_MAJOR}0+ is required, got SM{capability[0]}{capability[1]}"
    return None


def _check_mxfp8_scorer_supported(q_thd: Tensor, k_thd: Tensor, w_th: Tensor) -> None:
    """Raise unless this process can run the cuDNN MXFP8 dense indexer scorer."""
    problems = []
    if q_thd.ndim != 3 or q_thd.size(1) not in _MXFP8_SCORER_HEAD_COUNTS:
        problems.append(f"indexer heads must be 32 or 64, got q shape {tuple(q_thd.shape)}")
    if q_thd.size(-1) != _MXFP8_SCORER_HEAD_DIM or k_thd.size(-1) != _MXFP8_SCORER_HEAD_DIM:
        problems.append(f"indexer head_dim must be {_MXFP8_SCORER_HEAD_DIM}")
    if q_thd.dtype != torch.bfloat16 or k_thd.dtype != torch.bfloat16:
        problems.append(f"indexer q/k must be BF16, got {q_thd.dtype}/{k_thd.dtype}")
    if w_th.dtype != torch.bfloat16:
        problems.append(
            f"indexer weights must be BF16 (dsa_indexer_weights_proj_output_dtype='bf16'), "
            f"got {w_th.dtype}"
        )
    device_problem = _mxfp8_scorer_device_problem(q_thd.device)
    if device_problem is not None:
        problems.append(device_problem)
    missing = [
        name
        for name in _MXFP8_SCORER_WRAPPER_PARAMETERS
        if not _accepts_named_parameter(_cudnn_dsa.indexer_forward_wrapper, name)
    ]
    if missing:
        problems.append(
            "the installed cuDNN frontend indexer_forward_wrapper lacks "
            f"{', '.join(missing)} (cuDNN frontend >= 1.29 provides the MXFP8 dense scorer)"
        )
    if not indexer_quantization.HAVE_TE_MXFP8:
        problems.append("Transformer Engine MXFP8 quantization is unavailable")
    if not indexer_quantization.HAVE_TRITON:
        problems.append("Triton (MXFP8 scale packing) is unavailable")
    if problems:
        raise RuntimeError(
            "dsa_indexer_precision='mxfp8' cannot run the cuDNN dense indexer scorer: "
            + "; ".join(problems)
        )


def _quantize_packed_thd_scorer_inputs_mxfp8(
    q_thd: Tensor, k_thd: Tensor, w_th: Tensor, cu_seqlens_q: Tensor, cu_seqlens_k: Tensor
) -> Tuple[Tensor, Tensor, dict]:
    """Quantize the packed THD scorer Q ``(T_q, H, D)`` and K ``(T_k, 1, D)`` to MXFP8.

    Returns the E4M3 Q/K and the ``indexer_forward_wrapper`` kwargs carrying the packed
    E8M0 1x32 scales and their per-segment padded prefixes.

    CUDA graph safety: no tensor is read on the host. The padded scale prefixes are
    computed on the device, and the scale storage is sized from tensor shapes alone:
    ``indexer_mxfp8_thd_scale_capacity`` bounds the padded scale rows of any boundaries
    with these token and segment counts, which covers every dynamic-CP layout that maps
    onto the same static shapes. All storage is dispatch-local, so a capture pool can
    reuse it and replay never depends on an earlier call's pointers.
    """
    _check_mxfp8_scorer_supported(q_thd, k_thd, w_th)
    total_q, num_heads, head_dim = q_thd.shape
    total_k = k_thd.size(0)
    num_segments = cu_seqlens_q.numel() - 1
    device = q_thd.device
    cu_seqlens_q = cu_seqlens_q.to(dtype=torch.int32).contiguous()
    cu_seqlens_k = cu_seqlens_k.to(dtype=torch.int32).contiguous()
    q_scale_cu = indexer_quantization.make_indexer_mxfp8_scale_cu_seqlens(cu_seqlens_q, num_heads)
    k_scale_cu = indexer_quantization.make_indexer_mxfp8_scale_cu_seqlens(cu_seqlens_k, 1)
    q_scale = torch.empty(
        _packed_thd_mxfp8_scale_shape(total_q, num_segments, num_heads, head_dim),
        dtype=torch.float8_e8m0fnu,
        device=device,
    )
    k_scale = torch.empty(
        _packed_thd_mxfp8_scale_shape(total_k, num_segments, 1, head_dim),
        dtype=torch.float8_e8m0fnu,
        device=device,
    )
    q_fp8, q_scale = indexer_quantization.quantize_indexer_mxfp8(
        q_thd.contiguous(),
        cu_seqlens=cu_seqlens_q,
        cu_seqlens_scale_padded=q_scale_cu,
        out_scale=q_scale,
        sf_vec_size=_MXFP8_SF_VEC_SIZE,
    )
    k_fp8, k_scale = indexer_quantization.quantize_indexer_mxfp8(
        k_thd.reshape(total_k, head_dim).contiguous(),
        cu_seqlens=cu_seqlens_k,
        cu_seqlens_scale_padded=k_scale_cu,
        out_scale=k_scale,
        sf_vec_size=_MXFP8_SF_VEC_SIZE,
    )
    return (
        q_fp8,
        k_fp8.view(total_k, 1, head_dim),
        {
            "precision": "mxfp8",
            "q_scale": q_scale,
            "k_scale": k_scale,
            "cu_seqlens_q_scale_padded": q_scale_cu,
            "cu_seqlens_k_scale_padded": k_scale_cu,
            "sf_vec_size": _MXFP8_SF_VEC_SIZE,
        },
    )


def _packed_thd_mxfp8_scale_shape(
    total_tokens: int, num_segments: int, num_heads: int, head_dim: int
) -> Tuple[int, int, int]:
    """Static packed E8M0 scale shape covering any segment boundaries of this geometry."""
    capacity = indexer_quantization.indexer_mxfp8_thd_scale_capacity(
        max(1, total_tokens), max(1, num_segments), num_heads
    )
    return indexer_quantization.indexer_mxfp8_thd_scale_shape(
        capacity, num_heads, head_dim, _MXFP8_SF_VEC_SIZE
    )


def _log_clean_logits_unavailable_once() -> None:
    global _CLEAN_LOGITS_UNAVAILABLE_LOGGED
    if _CLEAN_LOGITS_UNAVAILABLE_LOGGED:
        return
    _CLEAN_LOGITS_UNAVAILABLE_LOGGED = True
    logging.getLogger(__name__).info(
        "dsa_indexer_skip_masked_score_fill is set, but the installed cuDNN frontend "
        "(%s) lacks indexer_forward_wrapper(clean_logits=...) or the top-k out-of-bounds "
        "lane guard of frontend >= 1.29; keeping the -inf prefill of the indexer scores.",
        _cudnn_frontend_version(),
    )


def _packed_thd_score_column_limits(
    cu_seqlens_q: Tensor,
    cu_seqlens_k: Tensor,
    q_causal_offsets: Optional[Tensor],
    *,
    num_rows: int,
    ratio: int,
) -> Tensor:
    """Per-row column count the THD indexer kernel writes, without host synchronization.

    Row ``r`` of segment ``s`` (``cu_q[s] <= r < cu_q[s + 1]``) is written on columns
    ``[0, min((offset_s + r - cu_q[s] + 1) // ratio, len_k[s]))``. ``offset_s`` is the
    explicit q causal offset, or zero, which is the default of every frontend that can
    skip the prefill. Rows at or after ``cu_q[-1]`` belong to no segment and get zero.
    """
    device = cu_seqlens_q.device
    cu_q = cu_seqlens_q.to(dtype=torch.int64)
    cu_k = cu_seqlens_k.to(dtype=torch.int64)
    num_segments = cu_q.numel() - 1
    rows = torch.arange(num_rows, dtype=torch.int64, device=device)
    segment = torch.searchsorted(cu_q[1:].contiguous(), rows, right=True).clamp(
        max=num_segments - 1
    )
    local_row = rows - cu_q.index_select(0, segment)
    if q_causal_offsets is None:
        offsets = torch.zeros_like(local_row)
    else:
        offsets = q_causal_offsets.to(dtype=torch.int64).index_select(0, segment)
    key_lengths = (cu_k[1:] - cu_k[:-1]).index_select(0, segment)
    limits = torch.div(offsets + local_row + 1, ratio, rounding_mode="floor")
    limits = torch.minimum(limits.clamp(min=0), key_lengths)
    return torch.where(rows < cu_q[-1], limits, torch.zeros_like(limits))


def _indexer_topk_single_sequence_segments(
    q_bshd: Tensor,
    k_bshd: Tensor,
    w_bsh: Tensor,
    topk_k: int,
    return_topk_scores: bool,
    cp_size: int,
    local_packed_cp_rank: int,
    local_packed_cp_query_start: int = 0,
    local_packed_cp_query_len: Optional[int] = None,
    deterministic: bool = False,
    topk_backend: str = "cudnn",
    topk_scratch_bytes: Optional[int] = None,
) -> Tuple[Tensor, Optional[Tensor]]:
    """Fast cuDNN top-k for one sequence whose CP queries own the front/back slices."""
    b, sq, _idx_nh, _idx_hd = q_bshd.shape
    sk = k_bshd.size(1)
    local_query_len = local_packed_cp_query_len if local_packed_cp_query_len is not None else sq
    local_query_start = local_packed_cp_query_start
    local_query_end = local_query_start + sq
    # Halving is what the zigzag context-parallel layout needs: every rank owns a front
    # and a back chunk of equal length. A rank holding the whole sequence has no zigzag
    # to undo, so it needs neither the split nor the even length that the split implies.
    if not _segment_kernel_applicable(
        b,
        sq,
        sk,
        local_packed_cp_query_len,
        cp_size,
        local_packed_cp_rank,
        local_packed_cp_query_start,
    ):
        raise RuntimeError(
            "single-sequence segment scorer received incompatible CP/query/key geometry"
        )

    half = local_query_len // 2
    if cp_size == 1:
        # One causal segment over the whole local sequence; per-row key lengths are still
        # built from arange inside the loop, so this is the same masking as the split form
        # and it does not require an even length.
        segment_specs = ((0, local_query_len, local_query_len),)
    else:
        segment_specs = (
            (0, half, (local_packed_cp_rank + 1) * half),
            (half, local_query_len, sk - local_packed_cp_rank * half),
        )
    indices_chunks = []
    values_chunks = [] if return_topk_scores else None
    for segment_start, segment_end, key_end in segment_specs:
        row_start_global = max(local_query_start, segment_start)
        row_end_global = min(local_query_end, segment_end)
        if row_start_global >= row_end_global:
            continue
        row_start = row_start_global - local_query_start
        row_end = row_end_global - local_query_start
        if key_end <= 0 or key_end > sk:
            raise RuntimeError(
                "single-sequence segment scorer derived invalid key prefix: "
                f"key_end={key_end}, sk={sk}, cp_rank={local_packed_cp_rank}, sq={sq}"
            )
        segment_topk = min(topk_k, key_end)
        key_start = key_end - (segment_end - segment_start)
        rel_start = row_start_global - segment_start
        rel_end = row_end_global - segment_start
        seq_lens = torch.arange(
            key_start + rel_start + 1,
            key_start + rel_end + 1,
            dtype=torch.int32,
            device=q_bshd.device,
        )
        # The cropped key prefix starts at global key zero. Each score chunk
        # passes its absolute query origin to the cuDNN causal mask.
        topk_indices, topk_scores = _indexer_topk_from_score_chunks(
            q_bshd[:, row_start:row_end].contiguous(),
            k_bshd[:, :key_end].contiguous(),
            w_bsh[:, row_start:row_end].contiguous(),
            seq_lens,
            segment_topk,
            return_topk_scores,
            query_causal_start=key_start + rel_start,
            deterministic=deterministic,
            topk_backend=topk_backend,
            topk_scratch_bytes=topk_scratch_bytes,
        )
        topk_indices, topk_scores = _pad_topk_result(topk_indices, topk_scores, topk_k)
        indices_chunks.append(topk_indices)
        if return_topk_scores:
            values_chunks.append(topk_scores)

    if not indices_chunks:
        raise RuntimeError(
            "single-sequence segment scorer query slice did not intersect any segment"
        )

    return (
        torch.cat(indices_chunks, dim=1),
        torch.cat(values_chunks, dim=1) if return_topk_scores else None,
    )


def _dsa_fwd_flash_mla(
    q: Tensor,
    kv: Tensor,
    topk_idxs: Tensor,
    softmax_scale: float,
    d_v: int,
    attn_sink: Tensor,
    topk_length: Tensor,
) -> Tuple[Tensor, Tensor]:
    """DSA-shaped adapter around :func:`flash_mla.flash_mla_sparse_fwd`.

    Accepts flat tensors with global indices; pads ``topk`` to
    the GPU-specific alignment; returns ``(out, lse)``.
    """
    _ensure_flash_mla()

    topk_count = topk_idxs.shape[-1]
    topk_align = _get_topk_alignment()
    topk_padded = round_up_to_nearest_multiple(topk_count, topk_align)
    if topk_padded != topk_count:
        pad_width = topk_padded - topk_count
        topk_idxs = torch.nn.functional.pad(topk_idxs, (0, pad_width), value=-1)

    kv_3d = kv.unsqueeze(1)  # (total_S_kv, 1, D)  h_kv=1
    indices = topk_idxs.unsqueeze(1)  # (total_S_q, 1, topk_padded) h_kv=1

    actual_num_heads = q.size(1)
    padded_num_heads = _get_head_padding(actual_num_heads)
    if padded_num_heads != actual_num_heads:
        q_padded = q.new_zeros((q.size(0), padded_num_heads, q.size(2)))
        q_padded[:, :actual_num_heads, :] = q
        q = q_padded

        attn_sink_padded = attn_sink.new_full((padded_num_heads,), float("-inf"))
        attn_sink_padded[:actual_num_heads] = attn_sink
        attn_sink = attn_sink_padded

    with torch.cuda.nvtx.range("flash_mla_sparse_fwd"):
        out, _max_logits, lse = _flash_mla_sparse_fwd(
            q,
            kv_3d,
            indices,
            softmax_scale,
            d_v=d_v,
            attn_sink=attn_sink,
            topk_length=topk_length,
            indexer_topk=0,
        )

    if padded_num_heads != actual_num_heads:
        out = out[:, :actual_num_heads, :]
        lse = lse[:, :actual_num_heads]

    return out, lse


def _ensure_dsa_namespace() -> None:
    """Import the cudnn-frontend DSA namespace and every entry point MCore calls.

    ``cudnn.DSA`` imports the kernel modules behind an entry point on its first attribute
    access. Under CUTLASS DSL 4.6 each ``@cute.kernel`` decoration in those modules leaves
    a frame that references itself (``CuTeDSL.kernel`` keeps ``inspect.currentframe()`` in
    a local), and that frame's ``f_back`` chain runs through the import into the frame that
    touched the entry point. A first access from inside a training step therefore pins
    every tensor on the Python stack at that moment (the activations and gradients of the
    first recompute/backward on the rank) until the cyclic collector runs, which
    ``--manual-gc`` defers to the GC interval or to the collection before full-iteration
    CUDA graph capture: 1.3-3.6 GB per rank through the eager warmup steps (measured on a
    16-GPU PP4/CP4 model at 16K tokens). Resolve all entry points in this one-time call
    and collect the import's reference cycles before returning, so later calls import
    nothing and no caller frame is kept alive.
    """
    global _cudnn_dsa
    if _cudnn_dsa is not None:
        return
    try:
        from cudnn import DSA as _ns
    except ImportError as e:
        raise ImportError(
            "cudnn-frontend DSA namespace not available. Install with "
            "`pip install nvidia-cudnn-frontend[cutedsl]`."
        ) from e
    for name in _CUDNN_DSA_ENTRY_POINTS:
        try:
            getattr(_ns, name)
        except AttributeError:
            # Not provided by this frontend; its call sites probe for it.
            pass
    if not (torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()):
        gc.collect()
    _cudnn_dsa = _ns


def _supports_indexer_q_causal_offsets() -> bool:
    """Whether the installed cuDNN frontend accepts per-segment Q offsets."""
    if _cudnn_dsa is None:
        return False
    return bool(
        filter_kwargs_for_callable(_cudnn_dsa.indexer_forward_wrapper, {"q_causal_offsets": None})
    )


def _accepts_named_parameter(fn, name: str) -> bool:
    """Whether ``fn`` declares ``name`` explicitly (``**kwargs`` does not count).

    A wrapper that only forwards ``**kwargs`` might drop or reject a capability flag, so
    capability probes for optional behaviour require the parameter to be named.
    """
    cached = _NAMED_PARAMETER_CACHE.get(id(fn))
    if cached is None or cached[0] is not fn:
        try:
            parameters = inspect.signature(fn).parameters
        except (TypeError, ValueError):
            names = frozenset()
        else:
            names = frozenset(
                parameter.name
                for parameter in parameters.values()
                if parameter.kind
                not in (inspect.Parameter.VAR_KEYWORD, inspect.Parameter.VAR_POSITIONAL)
            )
        cached = (fn, names)
        _NAMED_PARAMETER_CACHE[id(fn)] = cached
    return name in cached[1]


def _supports_indexer_clean_logits() -> bool:
    """Whether the dense indexer scorer may leave columns past each row's causal limit unset.

    Requires an ``indexer_forward_wrapper`` that names a ``clean_logits`` parameter and
    the radix top-k out-of-bounds-lane guard of cuDNN frontend >= 1.29
    (NVIDIA/cudnn-frontend#410). Older top-k kernels can re-read register-only lanes past
    a degenerate row from memory, which the ``-inf`` prefill hides today.
    """
    if _cudnn_dsa is None:
        return False
    return _accepts_named_parameter(
        _cudnn_dsa.indexer_forward_wrapper, "clean_logits"
    ) and _cudnn_frontend_at_least(_TOPK_OOB_LANE_GUARD_FE_VERSION)


@functools.lru_cache(maxsize=1)
def _cudnn_frontend_version() -> Optional[Tuple[int, int]]:
    """Return the installed cuDNN frontend ``(major, minor)``, or None if unknown."""
    try:
        import cudnn
    except ImportError:
        return None
    match = re.match(r"(\d+)\.(\d+)", str(getattr(cudnn, "__version__", "")))
    if match is None:
        return None
    return int(match.group(1)), int(match.group(2))


def _cudnn_frontend_at_least(version: Tuple[int, int]) -> bool:
    """Whether the installed cuDNN frontend is known to be at least ``version``."""
    installed = _cudnn_frontend_version()
    return installed is not None and installed >= version


def _bottom_right_q_offset_kwargs(
    wrapper, *, batch: int, seqlen_q: int, seqlen_k: int, ratio: int, device: torch.device
) -> dict:
    """Pin the bottom-right causal alignment of a cuDNN BSHD dense DSA call.

    The dense indexer forward, dense attention score recompute and dense indexer backward
    kernels of cuDNN frontend <= 1.25 align the causal mask bottom-right, i.e. local query
    row ``i`` sees keys ``[0, (seqlen_k * ratio - seqlen_q + i + 1) // ratio)``. Frontend
    1.26 (NVIDIA/cudnn-frontend#316) added ``q_causal_offsets`` and, when it is not given,
    uses a zero offset (top-left), so FE >= 1.26 masks differently by default. The cropped
    segment scorer in ``_indexer_topk_from_score_chunks`` crops the key prefix so that
    bottom-right masking reproduces each row's absolute length, so pass the legacy offset
    explicitly whenever the default differs. The plain-causal and dense-loss call sites are
    square (``run_fused_dsa_attention`` requires ``sq == sk`` there), so their offset is
    zero; their PyTorch-side masks (``_causal_seq_lens``, ``_compute_dense_attn_lse``) are
    top-left and must change too before a non-square call can reach them.

    Returns no kwargs when the offset is zero (both conventions agree) or when the
    installed frontend still has the legacy default, which keeps those calls, and their
    kernel compile keys, exactly as before.
    """
    offset = seqlen_k * ratio - seqlen_q
    if offset == 0 or not _cudnn_frontend_at_least(_TOP_LEFT_DEFAULT_Q_OFFSET_FE_VERSION):
        return {}
    if not filter_kwargs_for_callable(wrapper, {"q_causal_offsets": None}):
        raise RuntimeError(
            f"cuDNN frontend {_cudnn_frontend_version()} aligns causal masks top-left by "
            f"default, but {getattr(wrapper, '__name__', wrapper)!r} does not accept "
            "q_causal_offsets to restore the bottom-right alignment MCore requires."
        )
    return {"q_causal_offsets": torch.full((batch,), offset, dtype=torch.int32, device=device)}


def _supports_deterministic_sparse_attention_backward(query: Tensor) -> bool:
    """Return whether the installed cuDNN DSA backend can run deterministic backward."""
    if not query.is_cuda or query.size(2) not in _DETERMINISTIC_SPARSE_BWD_HEAD_COUNTS:
        return False
    major, _minor = torch.cuda.get_device_capability(query.device)
    if major != 10:
        return False

    _ensure_dsa_namespace()
    wrapper = getattr(_cudnn_dsa, "sparse_attention_backward_wrapper", None)
    backward_api = getattr(_cudnn_dsa, "SparseAttentionBackward", None)
    if wrapper is None or backward_api is None:
        return False
    try:
        parameters = inspect.signature(wrapper).parameters
    except (TypeError, ValueError):
        return False
    return "deterministic" in parameters and "workspace" in parameters


def _get_deterministic_sparse_attention_workspace(
    q_flat: Tensor,
    kv_flat: Tensor,
    out_flat: Tensor,
    lse: Tensor,
    attn_sink: Tensor,
    global_idxs: Tensor,
    topk_length: Tensor,
    softmax_scale: float,
) -> Tensor:
    """Return retained per-shape scratch shared by serial DSA backward calls.

    The default MCore execution path serializes DSA backward calls within one
    process. Keep one buffer per device and shape rather than one per CUDA
    stream: full-iteration graph capture uses a capture stream after eager
    warmup, and retaining both stream-local buffers can duplicate many GiB of
    scratch. A caller that intentionally overlaps independent DSA backward
    calls must pass an explicit ``deterministic_workspace`` to
    ``_run_sparse_attention_backward`` for each concurrent lane.
    """
    backward_api = _cudnn_dsa.SparseAttentionBackward(
        sample_q=q_flat,
        sample_kv=kv_flat,
        sample_out=out_flat,
        # Only the descriptor is consumed while sizing scratch; output has the same contract.
        sample_dout=out_flat,
        sample_lse=lse,
        sample_attn_sink=attn_sink,
        sample_topk_idxs=global_idxs,
        sample_topk_length=topk_length,
        softmax_scale=softmax_scale,
        deterministic=True,
    )
    if not backward_api.check_support():
        raise RuntimeError("cuDNN rejected deterministic DSA sparse-attention backward")
    required_bytes = backward_api.scratch_workspace_bytes()
    device = q_flat.device
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    # Retain every captured pointer for the process lifetime. Replacing one grow-only
    # buffer would let a later, larger shape free storage embedded in an older graph.
    # The pointer is intentionally shared across serial eager and graph streams so a
    # pre-capture warmup does not leave a second workspace resident on the device.
    cache_key = (device, int(required_bytes))
    workspace = _DETERMINISTIC_SPARSE_BWD_WORKSPACES.get(cache_key)
    if workspace is None:
        workspace = torch.empty(required_bytes, dtype=torch.uint8, device=device)
        _DETERMINISTIC_SPARSE_BWD_WORKSPACES[cache_key] = workspace
    return workspace


def _local_to_global_flat(local_idxs: Tensor, batch_size: int) -> Tensor:
    """Convert local per-batch indices to global flat indices.

    Follows the convention used by FlashMLA / SparseAttentionBackward:
    flat row order is SBHD ``row[s * B + b]``; global index is
    ``local * B + b`` for valid entries and ``-1`` otherwise.

    Args:
        local_idxs: ``(b, sq, topk)`` int, values in the local KV range or -1.
        batch_size: ``B``.

    Returns:
        ``(sq*b, topk)`` int32.
    """
    b, sq, topk = local_idxs.shape
    assert b == batch_size

    idxs_sb = local_idxs.permute(1, 0, 2).reshape(sq * b, topk)
    valid = idxs_sb >= 0
    # int32 throughout: the global index must fit int32 for the kernel (skv*b < 2**31), so the
    # int32 product cannot overflow before the result would, and we avoid an int64 allocation.
    batch_ids = torch.arange(sq * b, dtype=torch.int32, device=local_idxs.device) % b
    batch_ids_exp = batch_ids.unsqueeze(1).expand_as(idxs_sb)
    idxs_sb = torch.where(valid, idxs_sb * b + batch_ids_exp, idxs_sb)
    return idxs_sb.int()


def _trailing_positions(t: Tensor) -> Tensor:
    """Return a ``[1, ..., 1, N]`` index vector along the last axis of ``t`` for broadcasting."""
    return torch.arange(t.size(-1), device=t.device).view(*((1,) * (t.ndim - 1)), -1)


def _stable_compaction_order(valid: Tensor) -> Tensor:
    """Return a gather index that moves valid entries left, preserving their order.

    The permutation equals a stable argsort of ``position if valid else N``: valid entries
    first, then invalid ones, each in position order. A prefix sum gives every entry its
    destination and one scatter inverts that, instead of a sort per call (1.5 ms at 1M).
    """
    positions = _trailing_positions(valid).expand_as(valid)
    valid_before_or_at = valid.to(torch.int64).cumsum(dim=-1)
    num_valid = valid_before_or_at[..., -1:]
    destination = torch.where(
        valid, valid_before_or_at - 1, num_valid + positions - valid_before_or_at
    )
    order = torch.empty(valid.shape, dtype=torch.int64, device=valid.device)
    return order.scatter_(-1, destination, positions)


def _compact_valid_topk_indices(topk_indices: Tensor) -> Tuple[Tensor, Tensor]:
    """Move valid top-K entries to the left so ``topk_length`` is semantically correct."""
    valid = topk_indices >= 0
    topk_length = valid.sum(dim=-1).int()
    order = _stable_compaction_order(valid)
    compacted = torch.gather(topk_indices, dim=-1, index=order)
    compacted_valid = torch.gather(valid, dim=-1, index=order)
    compacted = compacted.masked_fill(~compacted_valid, -1)
    return compacted.contiguous(), topk_length.contiguous()


def _compact_valid_topk_indices_and_scores(
    topk_indices: Tensor, topk_scores: Tensor
) -> Tuple[Tensor, Tensor, Tensor]:
    """Move valid top-K entries and their aligned score payload to the left."""
    if topk_indices.shape != topk_scores.shape:
        raise RuntimeError(
            "top-k indices and score payload must have the same shape, "
            f"got {topk_indices.shape} and {topk_scores.shape}."
        )
    valid = (topk_indices >= 0) & torch.isfinite(topk_scores)
    topk_length = valid.sum(dim=-1).int()
    order = _stable_compaction_order(valid)
    compacted_indices = torch.gather(topk_indices, dim=-1, index=order)
    compacted_scores = torch.gather(topk_scores, dim=-1, index=order)
    compacted_valid = torch.gather(valid, dim=-1, index=order)
    compacted_indices = compacted_indices.masked_fill(~compacted_valid, -1)
    compacted_scores = compacted_scores.masked_fill(
        ~compacted_valid, torch.finfo(torch.float32).min
    )
    return compacted_indices.contiguous(), topk_length.contiguous(), compacted_scores.contiguous()


def _sort_valid_topk_indices_by_index(topk_indices: Tensor, topk_length: Tensor, sk: int) -> Tensor:
    """Canonicalize consumed top-K indices while keeping ignored suffix slots invalid."""
    positions = _trailing_positions(topk_indices)
    valid = positions < topk_length.unsqueeze(-1)
    sorted_indices, _ = dsa_masking.sort_topk_by_index(topk_indices, valid, sk=sk)
    return sorted_indices


def _sort_valid_topk_indices_and_scores_by_index(
    topk_indices: Tensor, topk_scores: Tensor, topk_length: Tensor, sk: int
) -> Tuple[Tensor, Tensor]:
    """Sort valid top-K indices and keep the selected score payload aligned."""
    positions = _trailing_positions(topk_indices)
    valid = positions < topk_length.unsqueeze(-1)
    sorted_indices, sorted_scores = dsa_masking.sort_topk_by_index(
        topk_indices,
        valid,
        sk=sk,
        topk_scores=topk_scores,
        invalid_score=torch.finfo(torch.float32).min,
    )
    assert sorted_scores is not None
    return sorted_indices, sorted_scores


def _prepare_attention_topk_indices(topk_indices: Tensor, sk: int) -> Tuple[Tensor, Tensor]:
    """Prepare top-K indices for FlashMLA without changing indexer-loss ordering."""
    compacted, topk_length = _compact_valid_topk_indices(topk_indices)
    sorted_indices = _sort_valid_topk_indices_by_index(compacted, topk_length, sk)
    return sorted_indices.int().contiguous(), topk_length.contiguous()


def _topk_in_bounds(
    topk_indices: Tensor,
    starts: Optional[Tensor],
    ends: Optional[Tensor],
    key_positions_i64: Optional[Tensor],
    seq_lens: Tensor,
    use_local_indexer_varlen: bool,
    sk: int,
    b: int,
    sq: int,
) -> Tensor:
    """Mask of top-K slots that are in ``[0, sk)`` and within causal/varlen key bounds."""
    in_range = (topk_indices >= 0) & (topk_indices < sk)
    if starts is not None and use_local_indexer_varlen:
        valid_bounds = (topk_indices >= starts.view(1, sq, 1)) & (
            topk_indices < ends.view(1, sq, 1)
        )
    elif starts is not None:
        safe_indices = topk_indices.clamp(min=0, max=sk - 1).long()
        selected_positions = key_positions_i64.index_select(0, safe_indices.reshape(-1))
        selected_positions = selected_positions.view_as(topk_indices)
        valid_bounds = (selected_positions >= starts.view(1, sq, 1)) & (
            selected_positions < ends.view(1, sq, 1)
        )
    else:
        valid_bounds = topk_indices < seq_lens.view(b, sq, 1)
    return in_range & valid_bounds


def _segment_kernel_applicable(
    b: int,
    sq: int,
    sk: int,
    local_packed_cp_query_len: Optional[int],
    cp_size: int,
    cp_rank: int,
    local_packed_cp_query_start: int,
) -> bool:
    """Whether ``_indexer_topk_single_sequence_segments`` can take this shape.

    That kernel raises rather than returning None when its preconditions fail, so the
    scoring plan has to ask before promising it. Kept next to the kernel so the two
    cannot drift apart.
    """
    local_query_len = local_packed_cp_query_len if local_packed_cp_query_len is not None else sq
    if (
        b != 1
        or _INDEXER_RATIO != 1
        or cp_size < 1
        or not 0 <= cp_rank < cp_size
        or local_query_len <= 0
        or local_packed_cp_query_start < 0
        or local_packed_cp_query_start + sq > local_query_len
    ):
        return False
    # An odd local length only rules out the halved zigzag form; a rank holding the whole
    # sequence takes the single-segment form, which has no parity requirement.
    expected_key_len = local_query_len if cp_size == 1 else local_query_len * cp_size
    if sk != expected_key_len:
        return False
    whole_sequence_local = cp_size == 1
    if not whole_sequence_local and local_query_len % 2 != 0:
        return False
    if cp_size > 1:
        half = local_query_len // 2
        if (cp_rank + 1) * half > sk or sk - cp_rank * half <= 0:
            return False
    return True


def _resolve_scoring_plan_for_call(
    *,
    starts: Optional[Tensor],
    ends: Optional[Tensor],
    varlen_is_plain_causal: bool,
    packed_thd: bool,
    cp_size: int,
    use_local_indexer_varlen: bool,
    single_packed_thd_sequence: bool,
    packed_metadata_available: bool,
    explicit_key_positions: bool,
    segment_kernel_applicable: bool = True,
    sbhd_cp_zigzag: bool = False,
) -> IndexerScoringDecision:
    """Map this call's layout facts onto a scoring plan.

    ``use_local_indexer_varlen`` encodes "packed, causal, identity key positions" -- it
    is how the caller reports a layout the packed kernels can accept. CP size is an
    independent geometry fact consumed by the selected executor.
    It is unpacked here rather than re-tested downstream, so each resolver argument
    keeps exactly one meaning.
    """
    no_explicit_bounds = starts is None and ends is None
    return resolve_indexer_scoring_plan(
        bounds_available=no_explicit_bounds or (starts is not None and ends is not None),
        varlen_is_plain_causal=varlen_is_plain_causal or no_explicit_bounds,
        packed_thd=packed_thd,
        cp_size=cp_size,
        # Non-packed callers cannot report their mask type from here; they are
        # treated as causal, so a non-causal non-packed layout lands on the generic
        # "not reconstructible" reason rather than the dedicated non-causal one.
        # Likewise packed_thd below is inferred from what the packed kernels could
        # consume, so a packed layout no packed kernel claims is diagnosed with the
        # non-packed reason. The dispatch outcome (UNFUSED_BOUNDS) is the same in
        # every such case; only the diagnostic wording is generic.
        mask_is_causal=use_local_indexer_varlen or not packed_thd,
        explicit_key_positions=explicit_key_positions,
        single_sequence_pack=single_packed_thd_sequence,
        packed_metadata_available=packed_metadata_available,
        segment_kernel_applicable=segment_kernel_applicable,
        sbhd_cp_zigzag=sbhd_cp_zigzag and starts is not None and ends is not None,
    )


def _indexer_topk_bshd(
    q_bshd: Tensor,
    k_bsd: Tensor,
    w_bsh: Tensor,
    topk: int,
    varlen_starts: Optional[Tensor] = None,
    varlen_ends: Optional[Tensor] = None,
    key_positions: Optional[Tensor] = None,
    return_scores: bool = True,
    return_topk_scores: bool = False,
    use_local_indexer_varlen: bool = False,
    single_packed_thd_sequence: bool = False,
    local_packed_cp_rank: int = 0,
    local_packed_cp_query_start: int = 0,
    local_packed_cp_query_len: Optional[int] = None,
    packed_cu_seqlens_q: Optional[Tensor] = None,
    packed_cu_seqlens_k: Optional[Tensor] = None,
    packed_max_seqlen_q: Optional[int] = None,
    packed_max_seqlen_k: Optional[int] = None,
    packed_cp_size: int = 1,
    varlen_is_plain_causal: bool = False,
    deterministic: bool = False,
    scorer_options: Optional[IndexerScorerOptions] = None,
    sbhd_cp_zigzag: bool = False,
) -> Tuple[Tensor, Tensor, Optional[Tensor]]:
    """BSHD-layout indexer scoring and top-K selection.

    Args:
        q_bshd: ``(b, sq, idx_nh, idx_hd)`` bf16, C-contiguous.
        k_bsd:  ``(b, sk, idx_hd)`` bf16, C-contiguous.
        w_bsh:  ``(b, sq, idx_nh)`` bf16, C-contiguous raw weights.
        topk:   number of top-K indices to return per query.

    Returns:
        ``(topk_indices, topk_length, score_payload)`` where:

        * ``topk_indices``: ``(b, sq, topk)`` int32, invalid slots ``-1``.
        * ``topk_length``:  ``(b, sq)`` int32, per-row valid count.
        * ``score_payload``: full scores when ``return_scores=True``, top-k
          scores when ``return_topk_scores=True``, otherwise ``None``.

    ``use_local_indexer_varlen`` identifies a packed causal identity-key layout. The
    selected packed executor scores compact local query rows directly, then restores
    sequence-local top-k indices to the global packed key coordinate space.

    ``scorer_options`` carries the config-level scorer opt-ins: the skipped prefill applies
    to the general packed THD executor only, the top-k backend and scratch budget to every
    executor.
    """
    _ensure_dsa_namespace()
    topk_options = scorer_options or IndexerScorerOptions()
    topk_backend = topk_options.topk_backend
    topk_scratch_bytes = topk_options.topk_scratch_bytes

    b, sq, _idx_nh, _idx_hd = q_bshd.shape
    sk = k_bsd.shape[1]
    device = q_bshd.device
    topk_k = min(topk, sk)
    topk_indices = None
    topk_scores = None

    starts = ends = key_positions_i64 = None
    explicit_key_positions = key_positions is not None
    if varlen_starts is not None:
        starts, ends, key_positions_i64 = dsa_masking.normalize_varlen_bounds(
            mask=None,
            varlen_starts=varlen_starts,
            varlen_ends=varlen_ends,
            key_positions=key_positions,
            sk=sk,
            device=device,
        )
    k_bshd = k_bsd.unsqueeze(2)  # (b, sk, 1, idx_hd)

    packed_metadata_available = _packed_thd_kernel_applicable(
        b=b,
        sq=sq,
        sk=sk,
        device=device,
        packed_cu_seqlens_q=packed_cu_seqlens_q,
        packed_cu_seqlens_k=packed_cu_seqlens_k,
        packed_max_seqlen_q=packed_max_seqlen_q,
        packed_max_seqlen_k=packed_max_seqlen_k,
        cp_size=packed_cp_size,
        cp_rank=local_packed_cp_rank,
        local_packed_cp_query_start=local_packed_cp_query_start,
        local_packed_cp_query_len=local_packed_cp_query_len,
    )
    scoring_plan = _resolve_scoring_plan_for_call(
        segment_kernel_applicable=_segment_kernel_applicable(
            b,
            sq,
            sk,
            local_packed_cp_query_len,
            packed_cp_size,
            local_packed_cp_rank,
            local_packed_cp_query_start,
        ),
        starts=starts,
        ends=ends,
        sbhd_cp_zigzag=sbhd_cp_zigzag,
        varlen_is_plain_causal=varlen_is_plain_causal,
        packed_thd=use_local_indexer_varlen or packed_cu_seqlens_q is not None,
        cp_size=packed_cp_size,
        use_local_indexer_varlen=use_local_indexer_varlen,
        explicit_key_positions=explicit_key_positions,
        single_packed_thd_sequence=single_packed_thd_sequence,
        packed_metadata_available=packed_metadata_available,
    )
    # One SBHD sequence is split into two mirror-image chunks on each CP
    # rank. Its global boundaries are exactly those of a one-document pack.
    packed_scorer = scorer_options is not None and scorer_options.precision == "mxfp8"
    if packed_scorer and scoring_plan.plan is IndexerScoringPlan.SBHD_ZIGZAG_SEGMENTS:
        assert b == 1 and sk == sq * packed_cp_size
        # Keep the metadata on device during CUDA graph capture.
        packed_cu_seqlens_q = packed_cu_seqlens_k = torch.arange(
            2, dtype=torch.int32, device=device
        ).mul_(sk)
        packed_max_seqlen_q = packed_max_seqlen_k = sk
        scoring_plan = IndexerScoringDecision(
            IndexerScoringPlan.PACKED_THD_GENERAL, "one SBHD sequence in canonical zigzag CP order"
        )
    elif (
        packed_scorer
        and scoring_plan.plan is IndexerScoringPlan.PACKED_SINGLE_SEGMENTS
        and packed_metadata_available
    ):
        scoring_plan = IndexerScoringDecision(
            IndexerScoringPlan.PACKED_THD_GENERAL,
            "single-sequence pack scored by the general THD scorer",
        )
    if (
        scoring_plan.plan is IndexerScoringPlan.PACKED_THD_GENERAL
        and packed_cp_size > 1
        and not _supports_indexer_q_causal_offsets()
    ):
        scoring_plan = IndexerScoringDecision(
            IndexerScoringPlan.UNFUSED_BOUNDS,
            "cuDNN indexer_forward_wrapper lacks q_causal_offsets "
            "required for causal query segments",
        )
    plan = scoring_plan.plan
    report_unfused_scoring_once(scoring_plan, "indexer scoring")
    if plan is IndexerScoringPlan.DECLINE:
        raise RuntimeError(f"invalid DSA scoring dispatch: {scoring_plan.reason}")
    if scorer_options is not None:
        _check_scorer_precision_supported(
            scorer_options, plan=plan, reason=scoring_plan.reason, return_scores=return_scores
        )

    # PLAIN_CAUSAL means the bounds, if any, are the trivial whole-sequence causal ones
    # that ``_causal_seq_lens`` rebuilds exactly, so the single-kernel scorer applies.
    if starts is None or plan is IndexerScoringPlan.PLAIN_CAUSAL:
        q_idx = torch.arange(sq, device=device)
        seq_lens = _causal_seq_lens(q_idx, _INDEXER_RATIO, sk).to(torch.int32).repeat(b)
        if not return_scores:
            topk_indices, topk_scores = _indexer_topk_from_score_chunks(
                q_bshd,
                k_bshd,
                w_bsh,
                seq_lens,
                topk_k,
                return_topk_scores,
                deterministic=deterministic,
                topk_backend=topk_backend,
                topk_scratch_bytes=topk_scratch_bytes,
            )
        else:
            # (b, sq, sk) fp32, -inf on masked positions
            scores = _indexer_forward_bshd_bottom_right(q_bshd, k_bshd, w_bsh, ratio=_INDEXER_RATIO)
    else:
        seq_lens = ends.clamp(max=sk).to(torch.int32).repeat(b)
        if not return_scores and plan in (
            IndexerScoringPlan.SBHD_ZIGZAG_SEGMENTS,
            IndexerScoringPlan.PACKED_SINGLE_SEGMENTS,
        ):
            topk_indices, topk_scores = _indexer_topk_single_sequence_segments(
                q_bshd,
                k_bshd,
                w_bsh,
                topk_k,
                return_topk_scores,
                packed_cp_size,
                local_packed_cp_rank,
                local_packed_cp_query_start,
                local_packed_cp_query_len,
                deterministic=deterministic,
                topk_backend=topk_backend,
                topk_scratch_bytes=topk_scratch_bytes,
            )
        elif not return_scores and plan is IndexerScoringPlan.PACKED_THD_GENERAL:
            topk_indices, topk_scores = _indexer_topk_packed_thd(
                q_bshd,
                k_bshd,
                w_bsh,
                topk_k,
                return_topk_scores,
                starts,
                ends,
                packed_cu_seqlens_q,
                packed_cu_seqlens_k,
                packed_max_seqlen_q,
                packed_max_seqlen_k,
                packed_cp_size,
                local_packed_cp_rank,
                local_packed_cp_query_start,
                local_packed_cp_query_len,
                deterministic=deterministic,
                scorer_options=scorer_options,
            )
        elif not return_scores:
            topk_indices, topk_scores = _indexer_topk_from_score_chunks(
                q_bshd,
                k_bshd,
                w_bsh,
                seq_lens,
                topk_k,
                return_topk_scores,
                starts=starts,
                ends=ends,
                key_positions_i64=key_positions_i64,
                indexer_ratio=_INDEXER_RATIO,
                score_seq_lens=ends,
                deterministic=deterministic,
                topk_backend=topk_backend,
                topk_scratch_bytes=topk_scratch_bytes,
            )
        else:
            # This branch runs only when ``starts`` is set; normalize_varlen_bounds then
            # guarantees ``ends`` is non-None, so the global-row score path always applies.
            scores = _compute_indexer_scores_chunk_with_global_rows(
                q_bshd,
                k_bshd,
                w_bsh,
                row_start=0,
                indexer_ratio=_INDEXER_RATIO,
                sm_scale=_INDEXER_SOFTMAX_SCALE,
                seq_lens=ends,
            )
            scores = dsa_masking.apply_starts_ends_mask_to_scores(
                scores, starts, ends, key_positions_i64
            )

    # Top-K selection via the TRT-LLM CuTe-DSL radix kernel.
    if topk_indices is None:
        n_rows = b * sq
        scores_flat = scores.reshape(n_rows, sk).contiguous()
        use_tie_break = _use_dense_indexer_topk_tie_break(scores_flat, topk_k)
        scores_for_topk = (
            _add_indexer_topk_tie_break(scores_flat, inplace=not return_scores)
            if use_tie_break
            else scores_flat
        )

        tk_result = _indexer_top_k_wrapper_chunked(
            scores_for_topk,
            seq_lens,
            topk_k=topk_k,
            return_topk_scores=return_topk_scores,
            deterministic=deterministic,
            topk_backend=topk_backend,
            topk_scratch_bytes=topk_scratch_bytes,
        )
        del scores_for_topk, scores_flat
        if not return_scores:
            del scores
        topk_indices = tk_result["indices"].view(b, sq, topk_k)
        if return_topk_scores:
            topk_scores = tk_result["values"]
            if topk_scores is None:
                raise RuntimeError("cuDNN indexer_top_k_wrapper did not return values.")
            topk_scores = topk_scores.view(b, sq, topk_k)
            if use_tie_break:
                topk_scores = _remove_indexer_topk_tie_break(topk_scores, topk_indices, sk)

    if return_topk_scores:
        topk_scores = topk_scores.to(dtype=torch.float32)
        valid = _topk_in_bounds(
            topk_indices,
            starts,
            ends,
            key_positions_i64,
            seq_lens,
            use_local_indexer_varlen,
            sk,
            b,
            sq,
        ) & torch.isfinite(topk_scores)
        topk_indices = torch.where(valid, topk_indices, torch.full_like(topk_indices, -1))
        topk_scores = torch.where(
            valid, topk_scores, torch.full_like(topk_scores, torch.finfo(torch.float32).min)
        )
    elif return_scores:
        in_range = (topk_indices >= 0) & (topk_indices < sk)
        gather_indices = topk_indices.clamp(min=0, max=sk - 1).long()
        gathered_scores = torch.gather(scores, dim=2, index=gather_indices)
        topk_indices = torch.where(
            in_range & torch.isfinite(gathered_scores),
            topk_indices,
            torch.full_like(topk_indices, -1),
        )
    else:
        valid = _topk_in_bounds(
            topk_indices,
            starts,
            ends,
            key_positions_i64,
            seq_lens,
            use_local_indexer_varlen,
            sk,
            b,
            sq,
        )
        topk_indices = torch.where(valid, topk_indices, torch.full_like(topk_indices, -1))

    topk_indices, topk_scores = _pad_topk_result(topk_indices, topk_scores, topk)

    if return_topk_scores:
        topk_indices, topk_length, topk_scores = _compact_valid_topk_indices_and_scores(
            topk_indices, topk_scores
        )
        return topk_indices.int().contiguous(), topk_length, topk_scores

    if return_scores:
        topk_indices, topk_length = _compact_valid_topk_indices(topk_indices)
        return topk_indices.int(), topk_length, scores

    # FlashMLA consumes only the prefix described by topk_length. Keep that
    # prefix deterministic across the global-scatter and local packed-CP paths.
    topk_indices, topk_length = _compact_valid_topk_indices(topk_indices)
    topk_indices = _sort_valid_topk_indices_by_index(topk_indices, topk_length, sk)
    return topk_indices.int().contiguous(), topk_length, None


def _check_scorer_precision_supported(
    scorer_options: IndexerScorerOptions,
    *,
    plan: IndexerScoringPlan,
    reason: str,
    return_scores: bool,
) -> None:
    """Reject a requested scorer precision that this call's scoring path cannot honour."""
    precision = scorer_options.precision
    if scorer_options.scorer_backend not in dsa_deepgemm_scorer.SCORER_BACKENDS:
        raise ValueError(
            f"dsa_indexer_scorer_backend must be one of {dsa_deepgemm_scorer.SCORER_BACKENDS}, "
            f"got {scorer_options.scorer_backend!r}"
        )
    if scorer_options.scorer_backend == "deepgemm" and precision != "mxfp8":
        raise ValueError(
            "dsa_indexer_scorer_backend='deepgemm' is the MXFP8 selection scorer; set "
            f"dsa_indexer_precision='mxfp8', got {precision!r}"
        )
    if precision == "bf16":
        return
    if precision != "mxfp8":
        raise ValueError(f"dsa_indexer_precision must be 'bf16' or 'mxfp8', got {precision!r}")
    if plan is IndexerScoringPlan.PACKED_THD_GENERAL and not return_scores:
        return
    path = "the dense indexer loss (full scores)" if return_scores else f"the {plan.value} plan"
    raise RuntimeError(
        "dsa_indexer_precision='mxfp8' is implemented only by the general packed THD cuDNN "
        f"scorer with the sparse indexer loss, but this call takes {path} ({reason}). "
        "Use dsa_indexer_precision='bf16' for this layout."
    )


def _sbhd_to_bshd_indexer_inputs(
    q_indexer: Tensor, k_indexer: Tensor, weights: Tensor
) -> Tuple[Tensor, Tensor, Tensor]:
    """Permute the indexer inputs SBHD→BSHD once."""
    q_bshd = q_indexer.permute(1, 0, 2, 3).contiguous()
    k_bsd = k_indexer.permute(1, 0, 2).contiguous()
    # cuDNN BF16 scoring requires matching weights even with the logits-only hook.
    w_bsh = weights.permute(1, 0, 2).to(dtype=q_indexer.dtype).contiguous()
    return q_bshd, k_bsd, w_bsh


def run_fused_qk_topk(
    q: Tensor,
    k: Tensor,
    weights: Tensor,
    index_topk: int,
    starts: Tensor,
    ends: Tensor,
    block_size: int,
    use_relu: bool = True,
    use_local_indexer_varlen: bool = False,
    single_packed_thd_sequence: bool = False,
    local_packed_cp_rank: int = 0,
    local_packed_cp_query_start: int = 0,
    local_packed_cp_query_len: Optional[int] = None,
    packed_seq_params: Optional["PackedSeqParams"] = None,
    cp_size: int = 1,
    varlen_is_plain_causal: bool = False,
    packed_thd_causal_identity_layout: Optional[bool] = None,
    packed_thd_single_sequence: Optional[bool] = None,
    deterministic: bool = False,
    config: Optional["TransformerConfig"] = None,
    sbhd_cp_zigzag: bool = False,
) -> Optional[Tuple[Tensor, Tensor]]:
    """Run the cuDNN fused indexer and return top-k indices for split DSA."""
    use_local_indexer_varlen, single_packed_thd_sequence = _resolve_packed_layout_flags(
        use_local_indexer_varlen=use_local_indexer_varlen,
        single_packed_thd_sequence=single_packed_thd_sequence,
        packed_thd_causal_identity_layout=packed_thd_causal_identity_layout,
        packed_thd_single_sequence=packed_thd_single_sequence,
    )
    _assert_supported_indexer_scoring(use_relu)
    del block_size
    if q.ndim != 4 or k.ndim != 3 or weights.ndim != 3:
        return None
    if q.size(0) != weights.size(0) or q.size(1) != k.size(1) or q.size(1) != weights.size(1):
        return None
    if q.size(2) != weights.size(2) or q.size(3) != k.size(2):
        return None
    # Bounds the caller could not build at all are a genuine decline, which is a
    # different thing from bounds that exist but describe a layout a fused kernel can
    # rebuild for itself. The scoring plan distinguishes the two.
    if starts is None or ends is None:
        return None

    packed_cu_seqlens_q, packed_cu_seqlens_k, packed_max_seqlen_q, packed_max_seqlen_k = (
        _get_packed_thd_metadata(use_local_indexer_varlen, packed_seq_params)
    )
    q_bshd, k_bsd, w_bsh = _sbhd_to_bshd_indexer_inputs(q, k, weights)
    topk_indices, topk_length, _score_payload = _indexer_topk_bshd(
        q_bshd,
        k_bsd,
        w_bsh,
        index_topk,
        varlen_starts=starts,
        varlen_ends=ends,
        key_positions=None,
        return_scores=False,
        return_topk_scores=False,
        use_local_indexer_varlen=use_local_indexer_varlen,
        single_packed_thd_sequence=single_packed_thd_sequence,
        local_packed_cp_rank=local_packed_cp_rank,
        local_packed_cp_query_start=local_packed_cp_query_start,
        local_packed_cp_query_len=local_packed_cp_query_len,
        packed_cu_seqlens_q=packed_cu_seqlens_q,
        packed_cu_seqlens_k=packed_cu_seqlens_k,
        packed_max_seqlen_q=packed_max_seqlen_q,
        packed_max_seqlen_k=packed_max_seqlen_k,
        packed_cp_size=cp_size,
        varlen_is_plain_causal=varlen_is_plain_causal,
        deterministic=deterministic,
        scorer_options=_scorer_options_from_config(config),
        sbhd_cp_zigzag=sbhd_cp_zigzag and packed_seq_params is None,
    )
    return topk_indices, topk_length


_KPOOL_DECLINES_LOGGED: set = set()
_KPOOL_FUSED_SELECTION_LOGGED = False


def _log_kpool_decline_once(reason: str) -> None:
    """Warn once per reason that a cuDNN KPool selection request falls back to PyTorch."""
    if reason in _KPOOL_DECLINES_LOGGED:
        return
    _KPOOL_DECLINES_LOGGED.add(reason)
    logging.getLogger(__name__).warning(
        "dsa_indexer_scorer_backend='cudnn' falls back to the PyTorch KPool scorer: %s", reason
    )


def _normalize_kpool_query_runs(
    query_runs: Tuple[Tuple[int, ...], ...], num_pools: int
) -> Optional[List[Tuple[int, int, int, int, int]]]:
    """``query_runs`` as ``(row_start, row_end, position, key_start, key_count)`` tuples.

    A three-field run ``(row_start, row_end, position)`` sees the whole pooled-key axis
    (``key_start=0``, ``key_count=num_pools``). Returns None if a run has another arity.
    """
    runs = []
    for run in query_runs:
        if len(run) == 3:
            runs.append((run[0], run[1], run[2], 0, num_pools))
        elif len(run) == 5:
            runs.append(tuple(run))
        else:
            return None
    return runs


def _kpool_pool_topk_decline_reason(
    q: Tensor,
    k_pooled: Tensor,
    weights: Tensor,
    query_runs: Optional[Tuple[Tuple[int, ...], ...]],
    use_relu: bool,
    hf_scoring: bool,
    packed_cu_seqlens: Optional[Tensor] = None,
    packed_max_seqlen: Optional[int] = None,
) -> Optional[str]:
    """Why :func:`run_kpool_pool_topk` cannot take this call (None if it can); host facts."""
    if not use_relu:
        return "the cuDNN indexer kernel scores with ReLU only"
    if query_runs is None and packed_cu_seqlens is None:
        return "this layout's query positions are not known on the host"
    if query_runs is not None and packed_cu_seqlens is not None:
        return "a call takes either host query runs or the packed device boundaries, not both"
    if q.ndim != 4 or k_pooled.ndim != 3 or weights.ndim != 3:
        return "expected q [sq, b, h, d], pooled keys [pools, b, d] and weights [sq, b, h]"
    sq, b, h, d = q.shape
    if k_pooled.size(1) != b or k_pooled.size(2) != d or tuple(weights.shape) != (sq, b, h):
        return "q, pooled key and weight shapes disagree"
    if q.dtype != torch.bfloat16 or k_pooled.dtype != torch.bfloat16:
        return f"the kernel needs BF16 q and pooled keys, got {q.dtype} and {k_pooled.dtype}"
    if not hf_scoring and weights.dtype != torch.bfloat16:
        return f"the kernel needs BF16 head weights, got {weights.dtype}"
    if packed_cu_seqlens is not None:
        if b != 1:
            return f"packed THD selection takes one packed sequence (batch 1), got batch {b}"
        if packed_cu_seqlens.ndim != 1 or packed_cu_seqlens.numel() < 2:
            return "the packed boundaries must be a 1-D cu_seqlens with at least two entries"
        if packed_max_seqlen is None or packed_max_seqlen < 1:
            return "packed THD selection needs a positive host bound on the document length"
        if sq > FUSED_INDEXER_MAX_SAFE_ROWS:
            return (
                f"a packed THD call scores all {sq} query rows at once, above the fused "
                f"indexer's safe row count {FUSED_INDEXER_MAX_SAFE_ROWS}"
            )
        try:
            _ensure_dsa_namespace()
        except ImportError as exc:
            return f"the cuDNN frontend DSA namespace is unavailable ({exc})"
        if not _supports_indexer_q_causal_offsets():
            return (
                "this cuDNN frontend has no q_causal_offsets, which restart the causal pool "
                "count at every packed document"
            )
        return None
    runs = _normalize_kpool_query_runs(query_runs, k_pooled.size(0))
    if runs is None:
        return "a host query run is neither (rows, position) nor (rows, position, key range)"
    covered = 0
    for row_start, row_end, position, key_start, key_count in runs:
        if row_start != covered or row_end < row_start or position < 0:
            return "the host query runs do not tile the query rows in order"
        if key_start < 0 or key_count < 0 or key_start + key_count > k_pooled.size(0):
            return "a host query run's key range falls outside the pooled keys"
        covered = row_end
    if covered != sq:
        return "the host query runs do not tile the query rows in order"
    try:
        _ensure_dsa_namespace()
    except ImportError as exc:
        return f"the cuDNN frontend DSA namespace is unavailable ({exc})"
    return None


def _kpool_q_offset_kwargs(
    *, batch: int, n_rows: int, n_keys: int, ratio: int, first_position: int, device
) -> Optional[dict]:
    """Kwargs under which chunk row ``i`` sees keys ``[0, (first_position + i + 1) // ratio)``.

    When the chunk's keys end exactly where its last row's view ends, the bottom-right
    alignment (offset ``n_keys * ratio - n_rows``) is that rule on every frontend
    (:func:`_bottom_right_q_offset_kwargs`). Otherwise an explicit ``q_causal_offsets`` sets it,
    which needs a frontend that accepts the argument. Returns None when neither applies.
    """
    if n_keys * ratio - n_rows == first_position:
        return _bottom_right_q_offset_kwargs(
            _cudnn_dsa.indexer_forward_wrapper,
            batch=batch,
            seqlen_q=n_rows,
            seqlen_k=n_keys,
            ratio=ratio,
            device=device,
        )
    if _supports_indexer_q_causal_offsets():
        return {
            "q_causal_offsets": torch.full(
                (batch,), first_position, dtype=torch.int32, device=device
            )
        }
    return None


def _kpool_packed_pool_topk(
    q_bshd: Tensor,
    k_bshd: Tensor,
    w_bsh: Tensor,
    *,
    pool_ids: Tensor,
    pool_scores: Optional[Tensor],
    pool_topk: int,
    pool_size: int,
    packed_cu_seqlens: Tensor,
    packed_max_seqlen: int,
    deterministic: bool,
    options: IndexerScorerOptions,
) -> None:
    """Fill ``pool_ids`` (and ``pool_scores``) of one packed sequence from device boundaries.

    ``q_bshd`` ``[1, sq, h, d]``, ``k_bshd`` ``[1, pools, 1, d]`` and ``w_bsh`` ``[1, sq, h]``
    (BF16) are the scoring inputs of :func:`run_kpool_pool_topk`. Document ``i`` holds rows
    ``[cu[i], cu[i + 1])`` and pooled keys ``[offset[i], offset[i + 1])`` with
    ``offset = [0, cumsum((cu[1:] - cu[:-1]) // pool_size)]``, the layout of
    ``_kpool_compress_keys_per_seg``. One THD indexer call scores each row against its
    document's pools at ``ratio=pool_size`` with a zero causal offset per document; a row at
    document position ``p`` has ``min((p + 1) // pool_size, document pools)`` selectable
    columns, which is its top-k length, and rows past ``cu[-1]`` have none. Column ``j`` of
    a row is pool ``offset[i] + j`` of the whole pooled-key axis. Only host shapes and
    ``packed_max_seqlen`` reach the host, so one CUDA graph serves every pack.
    """
    sq = q_bshd.size(1)
    device = q_bshd.device
    width = packed_max_seqlen // pool_size
    if width == 0:
        return  # no document holds a complete pool
    cu = packed_cu_seqlens.to(device=device, dtype=torch.int64)
    num_docs = cu.numel() - 1
    doc_pools = torch.div(cu[1:] - cu[:-1], pool_size, rounding_mode="floor")
    pool_offsets = torch.cat((cu.new_zeros(1), doc_pools.cumsum(0)))
    scores = _indexer_forward_wrapper_with_warning(
        q_bshd[0].contiguous(),
        k_bshd[0].contiguous(),
        w_bsh[0].contiguous(),
        ratio=pool_size,
        sm_scale=_INDEXER_SOFTMAX_SCALE,
        cu_seqlens_q=cu.to(torch.int32).contiguous(),
        cu_seqlens_k=pool_offsets.to(torch.int32).contiguous(),
        max_seqlen_q=packed_max_seqlen,
        max_seqlen_k=width,
        q_causal_offsets=torch.zeros(num_docs, dtype=torch.int32, device=device),
    )["scores"]
    rows = torch.arange(sq, device=device, dtype=torch.int64)
    doc = torch.searchsorted(cu[1:].contiguous(), rows, right=True).clamp_max(num_docs - 1)
    seq_lens = torch.minimum((rows - cu[doc] + 1) // pool_size, doc_pools[doc]).clamp(0, width)
    seq_lens = torch.where(rows < cu[-1], seq_lens, torch.zeros_like(seq_lens))
    select_k = min(pool_topk, width)
    scores_flat = scores.reshape(sq, width).contiguous()
    del scores
    selected = _indexer_top_k_wrapper_chunked(
        scores_flat,
        seq_lens.to(torch.int32).contiguous(),
        topk_k=select_k,
        return_topk_scores=False,
        deterministic=deterministic,
        topk_backend=options.topk_backend,
        topk_scratch_bytes=options.topk_scratch_bytes,
    )["indices"].to(torch.int64)
    if pool_scores is not None:
        # The selected values, read where the top-k found them; -inf at unused slots.
        values = torch.gather(scores_flat, 1, selected.clamp_min(0)).float()
        pool_scores[0, :, :select_k] = values.masked_fill(selected < 0, float("-inf"))
        del values
    del scores_flat
    # Back from each document's columns to the whole pooled-key axis.
    pool_ids[0, :, :select_k] = torch.where(
        selected >= 0, selected + pool_offsets[doc].unsqueeze(-1), selected
    )


def run_kpool_pool_topk(
    q: Tensor,
    k_pooled: Tensor,
    weights: Tensor,
    pool_topk: int,
    pool_size: int,
    query_runs: Optional[Tuple[Tuple[int, ...], ...]],
    hf_scoring: bool,
    use_relu: bool = True,
    deterministic: bool = False,
    config: Optional["TransformerConfig"] = None,
    return_scores: bool = False,
    packed_cu_seqlens: Optional[Tensor] = None,
    packed_max_seqlen: Optional[int] = None,
) -> Optional[Union[Tensor, Tuple[Tensor, Tensor]]]:
    """Select KPool pools with the cuDNN indexer kernel at ``ratio=pool_size``.

    ``q`` is ``[sq, b, h, d]`` (after any rotation), ``k_pooled`` the compressed keys
    ``[pools, b, d]`` of the whole (CP-gathered) sequence, ``weights`` ``[sq, b, h]`` as the
    KPool scorer receives them. The query positions come either from host-side
    ``query_runs`` or, for one packed THD sequence without context parallelism, from its
    device boundaries ``packed_cu_seqlens`` (below). ``query_runs`` lists
    ``(row_start, row_end, position)``: local
    rows ``[row_start, row_end)`` sit at consecutive global token positions starting at
    ``position``, in row order, covering every row. A row at position ``p`` may select pools
    ``[0, (p + 1) // pool_size)``, the pools whose last token comes before it, which is the
    cuDNN indexer's causal rule at ``ratio=pool_size``.

    A run may also name its key range, ``(row_start, row_end, position, key_start,
    key_count)``: its rows see only pooled keys ``[key_start, key_start + key_count)``, and
    ``position`` counts tokens from the first token of pool ``key_start``. A packed document
    is such a range (its pools restart at the document's first token, as
    ``_kpool_compress_keys_per_seg`` lays them out), so a row at document position ``p``
    may select the document's pools ``[0, (p + 1) // pool_size)``. The returned ids index the
    whole pooled-key axis (``key_start`` added back).

    Per run and row chunk (at most ``FUSED_INDEXER_MAX_SAFE_ROWS`` query rows per call), the
    pooled keys are cropped to the chunk's last row, the kernel computes
    ``sum_h w_h * relu(q_h . k)`` from BF16 inputs, and the indexer top-k of
    ``dsa_indexer_topk_backend`` keeps ``pool_topk`` pools per row with the row's pool count
    as its length. The weights are BF16 as given; with ``hf_scoring`` (FP32 weights carrying
    only the head-count scale) they are the BF16 projection rebuilt exactly, and the HF
    uniform factor ``(heads * head_dim)**-0.5`` is dropped, which no selection depends on.

    ``packed_cu_seqlens`` (device, ``[documents + 1]``) instead gives the document boundaries
    of one packed sequence (``b == 1``) whose rows are its tokens in order, with the pooled
    keys laid out document by document as ``_kpool_compress_keys_per_seg`` builds them from
    the same boundaries (``(end - start) // pool_size`` complete pools per document). One THD
    call of the kernel scores every row against its own document's pools, with a zero causal
    offset per document, so a row at document position ``p`` sees the document's pools
    ``[0, (p + 1) // pool_size)``; rows past the last boundary select nothing.
    ``packed_max_seqlen`` is a host bound on any document's length (the score buffer is
    ``[sq, packed_max_seqlen // pool_size]``). Every value that depends on the pack stays on
    the device, so the call is the same for every pack and can run inside a CUDA graph.
    It needs a frontend with ``q_causal_offsets`` and at most ``FUSED_INDEXER_MAX_SAFE_ROWS``
    rows (one call).

    Returns ``[b, sq, pool_topk]`` int64 pool ids in the top-k kernel's slot order (not by
    score) with ``-1`` for unused slots, or None (warned once per reason) when the call is not
    supported, so the caller keeps the PyTorch scorer.

    With ``return_scores`` it returns ``(pool_ids, pool_scores)`` instead: ``pool_scores`` is
    FP32 ``[b, sq, pool_topk]``, aligned slot for slot with ``pool_ids`` and ``-inf`` at its
    ``-1`` slots, and holds the selector's score of each selected pool, the student of the
    trainable KPool loss. The values are read from the kernel's score buffer at the selected
    ids, so the top-k launch, and with it the selection, is the same with or without
    ``return_scores``. With ``hf_scoring`` they carry the HF factor ``(heads * head_dim)**-0.5``
    that selection drops, so they equal ``sum_h weights_h * relu(q_h . k * head_dim**-0.5)``;
    otherwise they are the kernel's ``sum_h weights_h * relu(q_h . k)`` as they are.
    """
    reason = _kpool_pool_topk_decline_reason(
        q,
        k_pooled,
        weights,
        query_runs,
        use_relu,
        hf_scoring,
        packed_cu_seqlens=packed_cu_seqlens,
        packed_max_seqlen=packed_max_seqlen,
    )
    if reason is not None:
        _log_kpool_decline_once(reason)
        return None
    sq, b, heads, head_dim = q.shape
    num_pools = k_pooled.size(0)
    device = q.device
    pool_ids = torch.full((b, sq, pool_topk), -1, dtype=torch.int64, device=device)
    pool_scores = (
        torch.full((b, sq, pool_topk), float("-inf"), dtype=torch.float32, device=device)
        if return_scores
        else None
    )
    if sq == 0 or num_pools == 0 or pool_topk == 0:
        return (pool_ids, pool_scores) if return_scores else pool_ids

    q_bshd = q.permute(1, 0, 2, 3)
    k_bshd = k_pooled.permute(1, 0, 2).unsqueeze(2)
    if hf_scoring:
        # HF scores sum_h (w_h * n**-0.5) * relu(q_h.k * d**-0.5) with w_h the BF16 projection
        # upcast. Selection depends only on the order of the scores, so drop the uniform factor
        # (n * d)**-0.5 and hand the kernel w_h itself: undoing n**-0.5 in FP32 lands within a
        # few FP32 ulps of the BF16 value, which the cast restores exactly for any head count.
        weights = weights.float() * (heads**0.5)
    w_bsh = weights.to(torch.bfloat16).permute(1, 0, 2)
    options = _scorer_options_from_config(config)

    if packed_cu_seqlens is not None:
        _kpool_packed_pool_topk(
            q_bshd,
            k_bshd,
            w_bsh,
            pool_ids=pool_ids,
            pool_scores=pool_scores,
            pool_topk=pool_topk,
            pool_size=pool_size,
            packed_cu_seqlens=packed_cu_seqlens,
            packed_max_seqlen=packed_max_seqlen,
            deterministic=deterministic,
            options=options,
        )
    runs = (
        [] if packed_cu_seqlens is not None else _normalize_kpool_query_runs(query_runs, num_pools)
    )
    for run_start, run_end, run_position, key_start, key_count in runs:
        if run_end == run_start:
            continue
        run_keys = max(1, min(key_count, (run_position + run_end - run_start) // pool_size))
        # One call scores b * chunk_rows query rows; stay at or below the fused indexer's
        # documented safe row count (dsa_fused_safety), whatever the batch size.
        chunk_rows = min(
            _indexer_score_chunk_rows(b, run_end - run_start, run_keys),
            max(1, FUSED_INDEXER_MAX_SAFE_ROWS // b),
        )
        for row_start in range(run_start, run_end, chunk_rows):
            row_end = min(row_start + chunk_rows, run_end)
            n_rows = row_end - row_start
            first_position = run_position + (row_start - run_start)
            n_keys = min(key_count, (first_position + n_rows) // pool_size)
            if n_keys == 0:
                continue  # no row of the chunk sees a complete pool
            keys = k_bshd[:, key_start : key_start + n_keys]
            # The kernel needs n_rows <= keys * ratio. A chunk that starts near the sequence
            # start (or a sequence shorter than its rows' view) can have fewer complete pools;
            # pad zero pools that no row can see (each row's view and length stay n_keys-bound).
            pad = max(0, -(-n_rows // pool_size) - n_keys)
            if pad:
                keys = torch.cat((keys, keys.new_zeros(b, pad, 1, keys.size(-1))), dim=1)
            offset_kwargs = _kpool_q_offset_kwargs(
                batch=b,
                n_rows=n_rows,
                n_keys=n_keys + pad,
                ratio=pool_size,
                first_position=first_position,
                device=device,
            )
            if offset_kwargs is None:
                _log_kpool_decline_once(
                    "this cuDNN frontend has no q_causal_offsets, and a query chunk does not end "
                    "on a pool boundary"
                )
                return None
            scores = _indexer_forward_wrapper_with_warning(
                q_bshd[:, row_start:row_end].contiguous(),
                keys.contiguous(),
                w_bsh[:, row_start:row_end].contiguous(),
                ratio=pool_size,
                sm_scale=_INDEXER_SOFTMAX_SCALE,
                **offset_kwargs,
            )["scores"]
            positions = torch.arange(
                first_position + 1, first_position + n_rows + 1, device=device, dtype=torch.int64
            )
            seq_lens = (
                (positions // pool_size).clamp(max=n_keys).to(torch.int32).repeat(b).contiguous()
            )
            select_k = min(pool_topk, n_keys)
            scores_flat = scores.reshape(b * n_rows, n_keys + pad).contiguous()
            selected = _indexer_top_k_wrapper_chunked(
                scores_flat,
                seq_lens,
                topk_k=select_k,
                return_topk_scores=False,
                deterministic=deterministic,
                topk_backend=options.topk_backend,
                topk_scratch_bytes=options.topk_scratch_bytes,
            )["indices"]
            if return_scores:
                # The selected values, read where the top-k found them; -inf at unused slots.
                chosen = selected.to(torch.int64)
                values = torch.gather(scores_flat, 1, chosen.clamp_min(0)).float()
                values = values.masked_fill(chosen < 0, float("-inf"))
                pool_scores[:, row_start:row_end, :select_k] = values.view(b, n_rows, select_k)
                del chosen, values
            del scores, scores_flat
            selected = selected.view(b, n_rows, select_k).to(torch.int64)
            if key_start:
                # Back from the run's key range to the whole pooled-key axis.
                selected = torch.where(selected >= 0, selected + key_start, selected)
            pool_ids[:, row_start:row_end, :select_k] = selected
    if return_scores and hf_scoring:
        # Restore the uniform HF factor that selection drops (see above).
        pool_scores.mul_((heads * head_dim) ** -0.5)
    global _KPOOL_FUSED_SELECTION_LOGGED
    if not _KPOOL_FUSED_SELECTION_LOGGED:
        _KPOOL_FUSED_SELECTION_LOGGED = True
        logging.getLogger(__name__).info(
            "DSA KPool selection uses the cuDNN indexer kernel (ratio=%d, top-k backend %s).",
            pool_size,
            options.topk_backend,
        )
    return (pool_ids, pool_scores) if return_scores else pool_ids


def run_fused_qk_topk_with_loss(
    q: Tensor,
    k: Tensor,
    weights: Tensor,
    index_topk: int,
    starts: Tensor,
    ends: Tensor,
    block_size: int,
    query: Tensor,
    key: Tensor,
    softmax_scale: float,
    loss_coeff: float,
    pg_collection: "ProcessGroupCollection",
    query_valid_rows: Optional[Tensor] = None,
    calculate_per_token_loss: bool = False,
    use_relu: bool = True,
    config: Optional["TransformerConfig"] = None,
    use_local_indexer_varlen: bool = False,
    single_packed_thd_sequence: bool = False,
    local_packed_cp_rank: int = 0,
    local_packed_cp_query_start: int = 0,
    local_packed_cp_query_len: Optional[int] = None,
    packed_seq_params: Optional["PackedSeqParams"] = None,
    cp_size: int = 1,
    varlen_is_plain_causal: bool = False,
    packed_thd_causal_identity_layout: Optional[bool] = None,
    packed_thd_single_sequence: Optional[bool] = None,
    deterministic: bool = False,
    sbhd_cp_zigzag: bool = False,
) -> Optional[Tuple[Tensor, Tensor, Tensor]]:
    """Run cuDNN fused indexer and sparse indexer loss for split DSA."""
    use_local_indexer_varlen, single_packed_thd_sequence = _resolve_packed_layout_flags(
        use_local_indexer_varlen=use_local_indexer_varlen,
        single_packed_thd_sequence=single_packed_thd_sequence,
        packed_thd_causal_identity_layout=packed_thd_causal_identity_layout,
        packed_thd_single_sequence=packed_thd_single_sequence,
    )
    del block_size
    tp_group = getattr(pg_collection, "tp", None)
    _assert_supported_indexer_scoring(use_relu)
    if loss_coeff <= 0:
        return None
    if q.ndim != 4 or k.ndim != 3 or weights.ndim != 3:
        return None
    if query.ndim != 4 or key.ndim != 4 or key.size(2) != 1:
        return None
    if q.size(0) != weights.size(0) or q.size(1) != k.size(1) or q.size(1) != weights.size(1):
        return None
    if q.size(2) != weights.size(2) or q.size(3) != k.size(2):
        return None
    if query.size(0) != q.size(0) or query.size(1) != q.size(1) or key.size(1) != q.size(1):
        return None
    if query.size(3) != key.size(3):
        return None
    # Bounds the caller could not build at all are a genuine decline, which is a
    # different thing from bounds that exist but describe a layout a fused kernel can
    # rebuild for itself. The scoring plan distinguishes the two.
    if starts is None or ends is None:
        return None

    latent_v_channels = int(getattr(config, "kv_lora_rank", 0) or 0)
    if latent_v_channels <= 0:
        return None
    if not _supports_flash_mla_value_layout(key.size(-1), latent_v_channels):
        return None
    if not _flash_mla_supports_head_count(query):
        return None

    packed_cu_seqlens_q, packed_cu_seqlens_k, packed_max_seqlen_q, packed_max_seqlen_k = (
        _get_packed_thd_metadata(use_local_indexer_varlen, packed_seq_params)
    )
    # The cuDNN indexer kernel requires the weights tensor to match q's dtype.
    if weights.dtype != q.dtype:
        weights = weights.to(dtype=q.dtype)
    return FusedQKTopKWithSparseLossFunc.apply(
        q.contiguous(),
        k.contiguous(),
        weights.contiguous(),
        query.contiguous(),
        key.squeeze(2).contiguous(),
        index_topk,
        softmax_scale,
        loss_coeff,
        calculate_per_token_loss,
        latent_v_channels,
        starts.contiguous(),
        ends.contiguous(),
        query_valid_rows,
        use_local_indexer_varlen,
        single_packed_thd_sequence,
        local_packed_cp_rank,
        local_packed_cp_query_start,
        local_packed_cp_query_len,
        packed_cu_seqlens_q,
        packed_cu_seqlens_k,
        packed_max_seqlen_q,
        packed_max_seqlen_k,
        cp_size,
        tp_group,
        varlen_is_plain_causal,
        bool(
            deterministic
            or getattr(config, "deterministic_mode", False)
            or torch.are_deterministic_algorithms_enabled()
        ),
        _scorer_options_from_config(config),
        sbhd_cp_zigzag and packed_seq_params is None,
    )


def _sparse_indexer_loss_layout_supported(
    q: Tensor, query: Optional[Tensor], key: Optional[Tensor], config
) -> bool:
    """Whether ``run_sparse_indexer_loss_from_topk`` can consume this attention layout."""
    if query is None or key is None or query.ndim != 4 or key.ndim != 4 or key.size(2) != 1:
        return False
    if query.size(0) != q.size(0) or query.size(1) != q.size(1) or key.size(1) != q.size(1):
        return False
    if query.size(3) != key.size(3):
        return False
    latent_v_channels = int(getattr(config, "kv_lora_rank", 0) or 0)
    return (
        latent_v_channels > 0
        and _supports_flash_mla_value_layout(key.size(-1), latent_v_channels)
        and _flash_mla_supports_head_count(query)
    )


def run_fused_qk_topk_with_scores(
    q: Tensor,
    k: Tensor,
    weights: Tensor,
    index_topk: int,
    starts: Tensor,
    ends: Tensor,
    block_size: int,
    use_relu: bool = True,
    use_local_indexer_varlen: bool = False,
    single_packed_thd_sequence: bool = False,
    local_packed_cp_rank: int = 0,
    local_packed_cp_query_start: int = 0,
    local_packed_cp_query_len: Optional[int] = None,
    packed_seq_params: Optional["PackedSeqParams"] = None,
    cp_size: int = 1,
    varlen_is_plain_causal: bool = False,
    sbhd_cp_zigzag: bool = False,
    packed_thd_causal_identity_layout: Optional[bool] = None,
    packed_thd_single_sequence: Optional[bool] = None,
    deterministic: bool = False,
    query: Optional[Tensor] = None,
    key: Optional[Tensor] = None,
    config: Optional["TransformerConfig"] = None,
) -> Optional[Tuple[Tensor, Tensor, Tensor]]:
    """Run the cuDNN fused indexer and return index-sorted top-k plus aligned scores.

    The indices and lengths have the same index-sorted prefix layout as
    ``run_fused_qk_topk``. The fp32 scores are the selected indexer logits in the same
    slots, which ``run_sparse_indexer_loss_from_topk`` consumes in a checkpoint replay.
    Declines when that replay could not consume the attention ``query``/``key`` layout,
    so no scores are kept for nothing. The kept scores are exactly what the non-reusing
    path feeds the loss: with ``dsa_indexer_precision='mxfp8'`` the fp32 payload is the
    selected keys' scores recomputed in FP32 from the BF16 indexer inputs, as
    log-probabilities over the selection floored at ``log(FLT_MIN)``
    (:func:`_recompute_selected_indexer_log_probs`); every consumer applies a per-row
    softmax, which is shift invariant.
    """
    if not _sparse_indexer_loss_layout_supported(q, query, key, config):
        return None
    use_local_indexer_varlen, single_packed_thd_sequence = _resolve_packed_layout_flags(
        use_local_indexer_varlen=use_local_indexer_varlen,
        single_packed_thd_sequence=single_packed_thd_sequence,
        packed_thd_causal_identity_layout=packed_thd_causal_identity_layout,
        packed_thd_single_sequence=packed_thd_single_sequence,
    )
    _assert_supported_indexer_scoring(use_relu)
    del block_size
    if q.ndim != 4 or k.ndim != 3 or weights.ndim != 3:
        return None
    if q.size(0) != weights.size(0) or q.size(1) != k.size(1) or q.size(1) != weights.size(1):
        return None
    if q.size(2) != weights.size(2) or q.size(3) != k.size(2):
        return None
    if starts is None or ends is None:
        return None

    packed_cu_seqlens_q, packed_cu_seqlens_k, packed_max_seqlen_q, packed_max_seqlen_k = (
        _get_packed_thd_metadata(use_local_indexer_varlen, packed_seq_params)
    )
    q_bshd, k_bsd, w_bsh = _sbhd_to_bshd_indexer_inputs(q, k, weights)
    topk_indices, topk_length, topk_scores = _indexer_topk_bshd(
        q_bshd,
        k_bsd,
        w_bsh,
        index_topk,
        varlen_starts=starts,
        varlen_ends=ends,
        key_positions=None,
        return_scores=False,
        return_topk_scores=True,
        use_local_indexer_varlen=use_local_indexer_varlen,
        single_packed_thd_sequence=single_packed_thd_sequence,
        local_packed_cp_rank=local_packed_cp_rank,
        local_packed_cp_query_start=local_packed_cp_query_start,
        local_packed_cp_query_len=local_packed_cp_query_len,
        packed_cu_seqlens_q=packed_cu_seqlens_q,
        packed_cu_seqlens_k=packed_cu_seqlens_k,
        packed_max_seqlen_q=packed_max_seqlen_q,
        packed_max_seqlen_k=packed_max_seqlen_k,
        packed_cp_size=cp_size,
        varlen_is_plain_causal=varlen_is_plain_causal,
        sbhd_cp_zigzag=sbhd_cp_zigzag and packed_seq_params is None,
        deterministic=deterministic,
        scorer_options=_scorer_options_from_config(config),
    )
    if topk_scores is None:
        return None
    topk_indices, topk_scores = _sort_valid_topk_indices_and_scores_by_index(
        topk_indices, topk_scores, topk_length, k_bsd.size(1)
    )
    return topk_indices.int().contiguous(), topk_length, topk_scores.contiguous()


def run_sparse_indexer_loss_from_topk(
    q: Tensor,
    k: Tensor,
    weights: Tensor,
    topk_indices: Tensor,
    topk_length: Tensor,
    topk_scores: Tensor,
    query: Tensor,
    key: Tensor,
    softmax_scale: float,
    loss_coeff: float,
    pg_collection: "ProcessGroupCollection",
    query_valid_rows: Optional[Tensor] = None,
    calculate_per_token_loss: bool = False,
    config: Optional["TransformerConfig"] = None,
    deterministic: bool = False,
    lse: Optional[Tensor] = None,
    checkpoint_loss: Optional[CheckpointIndexerLoss] = None,
) -> Optional[Tensor]:
    """Run the cuDNN sparse indexer loss for top-k selected by an earlier call.

    ``topk_indices``/``topk_length``/``topk_scores`` must come from
    ``run_fused_qk_topk_with_scores`` on the same layer inputs. The scores enter the loss
    only through a per-row softmax over the valid slots, so the log-probability payload of
    ``dsa_indexer_precision='mxfp8'`` is consumed exactly like logits. ``lse``, when given,
    is the FP32 ``[sq, b, np]`` LSE that ``run_fused_absorbed_sparse_attention`` returned
    (``return_lse=True``) for exactly these ``topk_indices`` and ``topk_length``; the loss then
    reuses it instead of running the sparse attention forward a second time.
    """
    tp_group = getattr(pg_collection, "tp", None)
    if loss_coeff <= 0:
        return None
    if q.ndim != 4 or k.ndim != 3 or weights.ndim != 3:
        return None
    if q.size(0) != weights.size(0) or q.size(1) != k.size(1) or q.size(1) != weights.size(1):
        return None
    if q.size(2) != weights.size(2) or q.size(3) != k.size(2):
        return None
    if not _sparse_indexer_loss_layout_supported(q, query, key, config):
        return None
    batch, rows = q.size(1), q.size(0)
    if topk_indices.ndim != 3 or tuple(topk_indices.shape[:2]) != (batch, rows):
        return None
    if topk_scores.shape != topk_indices.shape or topk_scores.dtype != torch.float32:
        return None
    if tuple(topk_length.shape) != (batch, rows):
        return None
    lse_flat = None
    if lse is not None:
        if tuple(lse.shape) != tuple(query.shape[:3]) or lse.dtype != torch.float32:
            return None
        lse_flat = lse.reshape(rows * batch, query.size(2))

    latent_v_channels = int(config.kv_lora_rank)
    return SparseIndexerLossFromTopKFunc.apply(
        q.contiguous(),
        k.contiguous(),
        weights.contiguous(),
        query.contiguous(),
        key.squeeze(2).contiguous(),
        topk_indices,
        topk_length,
        topk_scores,
        softmax_scale,
        loss_coeff,
        calculate_per_token_loss,
        latent_v_channels,
        query_valid_rows,
        tp_group,
        bool(
            deterministic
            or getattr(config, "deterministic_mode", False)
            or torch.are_deterministic_algorithms_enabled()
        ),
        lse_flat,
        *((checkpoint_loss,) if checkpoint_loss is not None and lse is not None else ()),
    )


def _all_reduce_tp_target(target: Tensor, tp_group) -> Tensor:
    """Sum a local attention target across TP ranks when TP is enabled."""
    if get_pg_size(tp_group) > 1:
        torch.distributed.all_reduce(target, group=tp_group)
    return target


def _pad_indexer_heads_for_backward(q_bshd: Tensor, w_bsh: Tensor) -> Tuple[Tensor, Tensor, int]:
    """Pad indexer heads for cuDNN backward kernels that require at least 64 heads."""
    actual_heads = q_bshd.size(2)
    if actual_heads >= 64:
        return q_bshd, w_bsh, actual_heads

    q_padded = q_bshd.new_zeros((q_bshd.size(0), q_bshd.size(1), 64, q_bshd.size(3)))
    q_padded[:, :, :actual_heads, :] = q_bshd

    w_padded = w_bsh.new_zeros((w_bsh.size(0), w_bsh.size(1), 64))
    w_padded[:, :, :actual_heads] = w_bsh
    return q_padded.contiguous(), w_padded.contiguous(), actual_heads


def _slice_indexer_backward_head_grads(
    grad_q_bshd: Tensor, grad_w_bsh: Tensor, actual_heads: int
) -> Tuple[Tensor, Tensor]:
    """Slice padded indexer head gradients back to the real indexer head count."""
    if grad_q_bshd.size(2) != actual_heads:
        grad_q_bshd = grad_q_bshd[:, :, :actual_heads, :].contiguous()
    if grad_w_bsh.size(2) != actual_heads:
        grad_w_bsh = grad_w_bsh[:, :, :actual_heads].contiguous()
    return grad_q_bshd, grad_w_bsh


def _pad_sparse_backward_topk(
    attn_score: Tensor, index_score: Tensor, topk_indices: Tensor, block_size: int
) -> Tuple[Tensor, Tensor, Tensor]:
    """Pad sparse indexer-backward top-k tensors to cuDNN's block-size multiple."""
    topk = topk_indices.size(-1)
    padded_topk = round_up_to_nearest_multiple(topk, block_size)
    if padded_topk == topk:
        return attn_score, index_score, topk_indices

    pad_width = padded_topk - topk
    attn_score = torch.nn.functional.pad(attn_score, (0, pad_width), value=0.0)
    index_score = torch.nn.functional.pad(index_score, (0, pad_width), value=0.0)
    # Negative indices are rejected by the kernel's bounds guard before K loads
    # and dK atomics, so preserve the invalid-slot sentinel through padding.
    topk_indices = torch.nn.functional.pad(topk_indices, (0, pad_width), value=-1)
    return attn_score.contiguous(), index_score.contiguous(), topk_indices.contiguous()


def _deterministic_indexer_dk_chunk_rows(
    q_idx_bshd: Tensor, k_idx_bsd: Tensor, topk_indices: Tensor, compute_grad_w: bool = False
) -> int:
    """Choose a bounded flattened-query-row chunk for deterministic sparse gradients."""
    batch, sq, indexer_heads, indexer_dim = q_idx_bshd.shape
    topk = topk_indices.size(2)
    total_keys = k_idx_bsd.size(0) * k_idx_bsd.size(1)
    fp32_bytes = torch.finfo(torch.float32).bits // 8
    # Per selected slot the implementation holds up to four fp32 D-vectors
    # (selected K, contribution, sorted contribution, prefix), two fp32 H-vectors
    # (dot products and their coefficients), plus integer sort metadata.  Three
    # full-K tensors cover the running output and the left/right prefix gathers.
    bytes_per_selected_key = (
        4 * indexer_dim * fp32_bytes
        + 2 * indexer_heads * torch.finfo(torch.float32).bits // 8
        + 4 * torch.iinfo(torch.int64).bits // 8
    )
    grad_w_reduction_bytes = indexer_heads * fp32_bytes if compute_grad_w else 0
    bytes_per_query = (
        indexer_heads * indexer_dim + indexer_heads
    ) * fp32_bytes + grad_w_reduction_bytes
    bytes_per_flat_row = max(1, topk) * bytes_per_selected_key + bytes_per_query
    fixed_key_bytes = total_keys * (
        3 * indexer_dim * fp32_bytes + 3 * torch.iinfo(torch.int64).bits // 8
    )
    grad_w_output_bytes = (
        batch * sq * indexer_heads * q_idx_bshd.element_size() if compute_grad_w else 0
    )
    row_budget = max(
        1, _DETERMINISTIC_INDEXER_DK_CHUNK_MAX_BYTES - fixed_key_bytes - grad_w_output_bytes
    )
    return _bytes_to_chunk_rows(batch * sq, bytes_per_flat_row, row_budget, 1)


def _requires_native_deterministic_indexer_grad_w(q_idx_bshd: Tensor) -> bool:
    """Whether cuDNN's sparse indexer dW needs a deterministic replacement."""
    if not q_idx_bshd.is_cuda:
        return False
    device_index = q_idx_bshd.device.index
    if device_index is None:
        device_index = torch.cuda.current_device()
    return _device_sm(device_index) == (9, 0)


def _deterministic_sparse_indexer_grads_wk(
    q_idx_bshd: Tensor,
    w_bsh: Tensor,
    k_idx_bsd: Tensor,
    attn_score: Tensor,
    index_score: Tensor,
    topk_indices: Tensor,
    *,
    loss_coeff: float,
    grad_loss: Tensor,
    compute_grad_w: bool,
    sm_scale: float = _INDEXER_SOFTMAX_SCALE,
) -> Tuple[Optional[Tensor], Tensor]:
    """Recompute sparse-indexer dK, and optionally dW, without floating-point atomics.

    cuDNN's sparse backward atomically accumulates every selected query contribution into
    ``d_index_k``.  The arrival order changes between launches.  This deterministic-mode
    replacement keeps the sparse score-gradient work bounded by query-row chunks.
    Contributions are stable-sorted by flattened key id, prefix-summed in their original
    row-major order, and gathered at fixed left/right boundaries for every key before a
    dense fixed-order add to dK.  No scatter, atomic, or data-dependent output shape is used.

    ``topk_indices`` follows the cuDNN contract and therefore indexes flattened ``(B, S_k)``
    keys.  Negative/padded entries are mapped to one private sentinel row and contribute
    exact zeros.  SM90 also merges per-thread dW partials with shared-memory atomics, so its
    deterministic path computes dW from the same dot products and score gradients.  SM100
    uses fixed-order, unique dW stores and keeps cuDNN's result.

    ``sm_scale`` is the indexer score scale of the cuDNN wrapper, the ``s`` of
    ``I = sum_h w_h * relu(s * q_h . k)``.
    """
    batch, sq, indexer_heads, indexer_dim = q_idx_bshd.shape
    if k_idx_bsd.shape[0] != batch or w_bsh.shape[:2] != (batch, sq):
        raise ValueError("sparse indexer backward expects matching B and S_q dimensions")
    if w_bsh.size(2) != indexer_heads or k_idx_bsd.size(2) != indexer_dim:
        raise ValueError("sparse indexer backward expects matching indexer head dimensions")
    if attn_score.shape != index_score.shape or attn_score.shape != topk_indices.shape:
        raise ValueError("sparse indexer backward scores and top-k indices must have one shape")

    total_keys = k_idx_bsd.size(0) * k_idx_bsd.size(1)
    if total_keys == 0 or batch * sq == 0:
        grad_w = torch.zeros_like(w_bsh) if compute_grad_w else None
        return grad_w, torch.zeros_like(k_idx_bsd)

    topk = topk_indices.size(2)
    if topk == 0:
        grad_w = torch.zeros_like(w_bsh) if compute_grad_w else None
        return grad_w, torch.zeros_like(k_idx_bsd)
    q_flat = q_idx_bshd.reshape(batch * sq, indexer_heads, indexer_dim)
    w_flat = w_bsh.reshape(batch * sq, indexer_heads)
    k_flat = k_idx_bsd.reshape(total_keys, indexer_dim)
    attn_flat = attn_score.reshape(batch * sq, topk)
    index_flat = index_score.reshape(batch * sq, topk)
    topk_flat = topk_indices.reshape(batch * sq, topk)

    # The cuDNN KL backward normalizes by B*S_q.  The caller already folds the
    # per-token-loss and valid-row corrections into loss_coeff/grad_loss.
    grad_scale = grad_loss.to(dtype=torch.float32) * (loss_coeff / (batch * sq))
    grad_scale = grad_scale * sm_scale
    grad_k_flat = torch.zeros(
        (total_keys, indexer_dim), device=k_idx_bsd.device, dtype=torch.float32
    )
    grad_w_flat = torch.empty_like(w_flat) if compute_grad_w else None
    sentinel = total_keys
    key_ids = torch.arange(total_keys, device=topk_indices.device, dtype=torch.int64)
    chunk_rows = _deterministic_indexer_dk_chunk_rows(
        q_idx_bshd, k_idx_bsd, topk_indices, compute_grad_w
    )

    for row_start in range(0, batch * sq, chunk_rows):
        row_end = min(row_start + chunk_rows, batch * sq)
        q_chunk = q_flat[row_start:row_end].float()
        w_chunk = w_flat[row_start:row_end].float()
        indices_chunk = topk_flat[row_start:row_end]
        valid = (indices_chunk >= 0) & (indices_chunk < total_keys)
        safe_indices = torch.where(valid, indices_chunk, sentinel).long()

        # Sentinel slots gather an arbitrary real key and are then zeroed by ``valid``.
        selected_k = k_flat.index_select(0, safe_indices.clamp_max(total_keys - 1).reshape(-1))
        selected_k = selected_k.reshape(row_end - row_start, topk, indexer_dim).float()
        dot = torch.bmm(q_chunk, selected_k.transpose(1, 2))
        score_grad = (index_flat[row_start:row_end] - attn_flat[row_start:row_end]).float()
        score_grad = (score_grad * grad_scale).masked_fill(~valid, 0.0)
        head_coeff = (dot > 0).to(dtype=torch.float32)
        if grad_w_flat is not None:
            dot.relu_()
            dot.mul_(score_grad.unsqueeze(1))
            grad_w_flat[row_start:row_end].copy_(dot.sum(dim=-1))
        head_coeff.mul_(w_chunk.unsqueeze(-1))
        head_coeff.mul_(score_grad.unsqueeze(1))
        contributions = torch.bmm(head_coeff.transpose(1, 2), q_chunk)

        # Stable sorting fixes the within-key summation order.  Prefix boundaries are
        # gathered for every key, which keeps all output shapes independent of index data
        # and makes the operation CUDA-Graph capturable.
        sorted_keys, order = torch.sort(safe_indices.reshape(-1), stable=True)
        sorted_contributions = contributions.reshape(-1, indexer_dim).index_select(0, order)
        prefix = torch.nn.functional.pad(torch.cumsum(sorted_contributions, dim=0), (0, 0, 1, 0))
        left = torch.searchsorted(sorted_keys, key_ids, right=False)
        right = torch.searchsorted(sorted_keys, key_ids, right=True)
        chunk_grad_k = prefix.index_select(0, right)
        chunk_grad_k.sub_(prefix.index_select(0, left))
        grad_k_flat.add_(chunk_grad_k)

    grad_k = grad_k_flat.reshape_as(k_idx_bsd).to(dtype=k_idx_bsd.dtype)
    grad_w = grad_w_flat.reshape_as(w_bsh) if grad_w_flat is not None else None
    return grad_w, grad_k


def _call_sparse_indexer_backward(
    q_idx_bshd: Tensor,
    w_bsh: Tensor,
    k_idx_bsd: Tensor,
    attn_score: Tensor,
    index_score: Tensor,
    topk_indices: Tensor,
    *,
    loss_coeff: float,
    grad_loss: Tensor,
    block_i: int,
    sm_scale: float = _INDEXER_SOFTMAX_SCALE,
) -> dict:
    """Call either generation of the cuDNN wrapper with global flattened KV ids.

    Historical wrappers accepted only global ids and therefore exposed no selector.
    Newer wrappers default to local ids and expose ``topk_indices_global``.  MCore's
    sparse-loss path has always materialized global ``B * S_k + local`` ids, so set
    the selector whenever the installed wrapper supports it while preserving the
    historical call signature.

    ``sm_scale`` is the wrapper's indexer score scale ``s`` in
    ``I = sum_h w_h * relu(s * q_h . k)``.
    """
    wrapper = _cudnn_dsa.indexer_backward_wrapper
    kwargs = {
        "sm_scale": sm_scale,
        "loss_coeff": loss_coeff,
        "grad_loss": grad_loss,
        "block_I": block_i,
        # Newer frontends default to batch-local ids; MCore passes global ids.
        **filter_kwargs_for_callable(wrapper, {"topk_indices_global": True}),
    }
    return wrapper(q_idx_bshd, w_bsh, k_idx_bsd, attn_score, index_score, topk_indices, **kwargs)


def _run_sparse_indexer_backward(
    q_idx_bshd: Tensor,
    w_bsh: Tensor,
    k_idx_bsd: Tensor,
    attn_score: Tensor,
    index_score: Tensor,
    topk_indices: Tensor,
    *,
    loss_coeff: float,
    grad_loss: Tensor,
    block_i: int,
    deterministic: bool = False,
    sm_scale: float = _INDEXER_SOFTMAX_SCALE,
) -> Tuple[Tensor, Tensor, Tensor]:
    """Run cuDNN sparse indexer backward with deterministic atomic-free replacements.

    ``sm_scale`` is the indexer score scale ``s`` in ``I = sum_h w_h * relu(s * q_h . k)``,
    the scores whose softmax ``index_score`` holds; for ``s > 0`` dQ, dW and dK are
    proportional to it. The default, ``_INDEXER_SOFTMAX_SCALE``, is the scale of the
    token-level indexer loss.
    """
    deterministic_grad_w = None
    deterministic_grad_k = None
    if deterministic:
        # cuDNN Frontend overwrites its score operands, so consume them before the wrapper.
        deterministic_grad_w, deterministic_grad_k = _deterministic_sparse_indexer_grads_wk(
            q_idx_bshd,
            w_bsh,
            k_idx_bsd,
            attn_score,
            index_score,
            topk_indices,
            loss_coeff=loss_coeff,
            grad_loss=grad_loss,
            compute_grad_w=_requires_native_deterministic_indexer_grad_w(q_idx_bshd),
            sm_scale=sm_scale,
        )

    sq = q_idx_bshd.size(1)
    if sq <= _CUDA_GRID_Y_MAX:
        result = _call_sparse_indexer_backward(
            q_idx_bshd,
            w_bsh,
            k_idx_bsd,
            attn_score,
            index_score,
            topk_indices,
            loss_coeff=loss_coeff,
            grad_loss=grad_loss,
            block_i=block_i,
            sm_scale=sm_scale,
        )
        grad_w = deterministic_grad_w if deterministic_grad_w is not None else result["d_weights"]
        grad_k = deterministic_grad_k if deterministic_grad_k is not None else result["d_index_k"]
        return result["d_index_q"], grad_w, grad_k

    grad_q = torch.empty_like(q_idx_bshd)
    grad_w = torch.empty_like(w_bsh) if deterministic_grad_w is None else deterministic_grad_w
    grad_k = torch.zeros_like(k_idx_bsd, dtype=torch.float32)
    for row_start in range(0, sq, _SPARSE_INDEXER_BACKWARD_CHUNK_ROWS):
        row_end = min(row_start + _SPARSE_INDEXER_BACKWARD_CHUNK_ROWS, sq)
        chunk_rows = row_end - row_start
        result = _call_sparse_indexer_backward(
            q_idx_bshd[:, row_start:row_end].contiguous(),
            w_bsh[:, row_start:row_end].contiguous(),
            k_idx_bsd,
            attn_score[:, row_start:row_end].contiguous(),
            index_score[:, row_start:row_end].contiguous(),
            topk_indices[:, row_start:row_end].contiguous(),
            loss_coeff=loss_coeff * chunk_rows / sq,
            grad_loss=grad_loss,
            block_i=block_i,
            sm_scale=sm_scale,
        )
        grad_q[:, row_start:row_end].copy_(result["d_index_q"])
        if deterministic_grad_w is None:
            grad_w[:, row_start:row_end].copy_(result["d_weights"])
        if not deterministic:
            grad_k.add_(result["d_index_k"].float())
    if deterministic:
        return grad_q, grad_w, deterministic_grad_k
    return grad_q, grad_w, grad_k.to(dtype=k_idx_bsd.dtype)


def _pad_attn_target_heads(q_attn_bshd: Tensor, lse: Tensor) -> Tuple[Tensor, Tensor, int]:
    """Pad local query heads to cuDNN sparse-score-recompute MMA constraints."""
    actual_heads = q_attn_bshd.size(2)
    if q_attn_bshd.is_cuda:
        padded_heads = _get_head_padding(actual_heads)
    else:
        padded_heads = max(8, round_up_to_nearest_multiple(actual_heads, 8))
    if padded_heads == actual_heads:
        return q_attn_bshd, lse, actual_heads

    q_padded = q_attn_bshd.new_zeros(
        (q_attn_bshd.size(0), q_attn_bshd.size(1), padded_heads, q_attn_bshd.size(3))
    )
    q_padded[:, :, :actual_heads, :] = q_attn_bshd

    lse_padded = lse.new_full((lse.size(0), lse.size(1), padded_heads), float("inf"))
    lse_padded[:, :, :actual_heads] = lse
    return q_padded.contiguous(), lse_padded.contiguous(), padded_heads


def _compute_attn_target(
    q_attn_bshd: Tensor,
    k_attn_bsd: Tensor,
    lse: Tensor,
    topk_indices: Tensor,
    topk_length: Optional[Tensor],
    softmax_scale: float,
    qhead_per_kv_head: int,
) -> Tensor:
    """Compute sparse indexer-loss target with cuDNN Frontend DSA.

    ``topk_indices`` carries invalid suffix entries as ``-1`` and
    ``topk_length`` marks the consumed compact prefix for each row.
    """
    _ensure_dsa_namespace()
    q_attn_bshd, lse, qhead_per_kv_head = _pad_attn_target_heads(q_attn_bshd, lse)
    logical_topk = topk_indices.size(-1)
    if topk_indices.is_cuda:
        topk_alignment = _get_score_recompute_topk_alignment()
        padded_topk = round_up_to_nearest_multiple(logical_topk, topk_alignment)
        if padded_topk != logical_topk:
            topk_indices = torch.nn.functional.pad(
                topk_indices, (0, padded_topk - logical_topk), value=-1
            )
    kwargs = {"qhead_per_kv_head": qhead_per_kv_head, "topk_indices_global": False}
    if topk_length is not None:
        kwargs["topk_length"] = topk_length.to(dtype=torch.int32, device=topk_indices.device)
    result = _cudnn_dsa.sparse_attn_score_recompute_wrapper(
        q_attn_bshd,
        k_attn_bsd,
        lse.contiguous(),
        topk_indices.contiguous(),
        softmax_scale,
        **kwargs,
    )
    return result["target"][..., :logical_topk].contiguous()


def _dense_attn_lse_chunk_rows(b: int, qhead_per_kv_head: int, sk: int, sq: int) -> int:
    """Return a query chunk size that bounds dense attention LSE score scratch."""
    score_bytes_per_row = (
        max(1, b) * max(1, qhead_per_kv_head) * max(1, sk) * torch.finfo(torch.float32).bits // 8
    )
    return _bytes_to_chunk_rows(sq, score_bytes_per_row, _DENSE_ATTN_LSE_CHUNK_MAX_BYTES, 1)


def _compute_dense_attn_lse(
    q_attn_bshd: Tensor, k_attn_bshd: Tensor, softmax_scale: float, qhead_per_kv_head: int
) -> Tensor:
    """Compute full-KV per-query-head attention LSE for dense indexer loss."""
    b, sq, num_heads, _d = q_attn_bshd.shape
    kb, sk, num_kv_heads, _kd = k_attn_bshd.shape
    if kb != b:
        raise RuntimeError(f"attention Q/K batch sizes must match, got {b} and {kb}.")
    if num_heads != num_kv_heads * qhead_per_kv_head:
        raise RuntimeError(
            "query-head count must equal key-value heads times qhead_per_kv_head, "
            f"got h_q={num_heads}, h_kv={num_kv_heads}, qhead_per_kv_head={qhead_per_kv_head}."
        )

    lse = torch.empty((b, sq, num_heads), device=q_attn_bshd.device, dtype=torch.float32)
    key_positions = torch.arange(sk, device=q_attn_bshd.device).view(1, sk)
    q_positions = torch.arange(sq, device=q_attn_bshd.device)
    seq_lens = _causal_seq_lens(q_positions, _INDEXER_RATIO, sk)
    chunk_rows = _dense_attn_lse_chunk_rows(b, qhead_per_kv_head, sk, sq)

    for kv_head in range(num_kv_heads):
        head_start = kv_head * qhead_per_kv_head
        head_end = head_start + qhead_per_kv_head
        k_group = k_attn_bshd[:, :, kv_head, :].float()
        for q_start in range(0, sq, chunk_rows):
            q_end = min(q_start + chunk_rows, sq)
            q_group = q_attn_bshd[:, q_start:q_end, head_start:head_end, :].float()
            scores = torch.einsum("bqhd,bkd->bqhk", q_group, k_group) * softmax_scale
            valid = key_positions < seq_lens[q_start:q_end].view(-1, 1)
            scores.masked_fill_(~valid.view(1, q_end - q_start, 1, sk), float("-inf"))
            lse[:, q_start:q_end, head_start:head_end] = torch.logsumexp(scores, dim=-1)

    return lse.contiguous()


def _kl_loss_from_target_predict(
    target: Tensor,
    predict_log_probs: Tensor,
    loss_coeff: float,
    query_valid_rows: Optional[Tensor] = None,
    calculate_per_token_loss: bool = False,
) -> Tensor:
    """KL(target || predict) over selected top-K entries.

    Invalid top-K slots must already be zeroed in ``target`` and ``predict_log_probs``.
    """
    return dsa_indexer_loss.indexer_loss_from_target(
        target,
        predict_log_probs,
        loss_coeff,
        query_valid_rows=query_valid_rows,
        calculate_per_token_loss=calculate_per_token_loss,
    )


def _compute_dense_attn_score(
    q_attn_bshd: Tensor,
    k_attn_bshd: Tensor,
    lse: Tensor,
    qhead_per_kv_head: int,
    softmax_scale: float,
) -> Tuple[Tensor, Tensor]:
    """Dense attention score forward over the full ``S_k`` axis.

    Wraps :attr:`cudnn.DSA.dense_attn_score_recompute_wrapper`. Returns
    ``(out, denom)`` where

    * ``out``   : ``(B, S_q, S_k)`` fp32, the head-summed unnormalized
      attention probability ``S[b,q,k] = sum_h exp(Q_h · K_k^T · scale - LSE[b,q,h])``
      with ``ratio`` causal mask applied.
    * ``denom`` : ``(B, S_q)`` fp32, the L1-norm denom ``sum_k S[b,q,:]``.
      ``target = out / denom[..., None]`` is the L1-normalized
      head-summed attention distribution.
    """
    _ensure_dsa_namespace()
    result = _cudnn_dsa.dense_attn_score_recompute_wrapper(
        q_attn_bshd,
        k_attn_bshd,
        lse,
        softmax_scale,
        qhead_per_kv_head=qhead_per_kv_head,
        ratio=_INDEXER_RATIO,
        **_bottom_right_q_offset_kwargs(
            _cudnn_dsa.dense_attn_score_recompute_wrapper,
            batch=q_attn_bshd.size(0),
            seqlen_q=q_attn_bshd.size(1),
            seqlen_k=k_attn_bshd.size(1),
            ratio=_INDEXER_RATIO,
            device=q_attn_bshd.device,
        ),
    )
    return result["out"], result["denom"]


def _kl_loss_from_dense_scores(
    attn_score: Tensor,
    attn_l1norm: Tensor,
    index_score: Tensor,
    index_lse: Tensor,
    loss_coeff: float,
    calculate_per_token_loss: bool = False,
) -> Tensor:
    """KL(target || predict) over the **full** KV axis, averaged over ``(B, S_q)``.

    Derives ``target = attn_score / attn_l1norm`` (L1-normalised, matches
    ``compute_dsa_indexer_loss``'s ``attention_scores / sum`` step) and
    ``log_predict = index_score - index_lse`` (LSE-normalised log-softmax),
    then computes ``KL = sum_k target * (log target - log predict)`` and
    scales by ``loss_coeff``.

    Rows where the kernel's ``ratio`` causal mask leaves no valid KV
    position have ``attn_l1norm <= 0`` (L1) or ``index_lse == -inf``
    (LSE); those rows contribute 0 to the loss — the same ``row_valid``
    semantics as the reference ``compute_dsa_indexer_loss``.
    """
    eps = dsa_indexer_loss.INDEXER_LOSS_EPS
    # row_valid: rows with at least one un-masked KV position.
    row_valid = (attn_l1norm > eps) & torch.isfinite(index_lse)

    # Safe denoms: replace invalid rows with a finite value so target /
    # log-predict don't produce NaN; the row mask zeroes their KL below.
    safe_l1 = attn_l1norm.clamp(min=eps)
    safe_lse = torch.where(row_valid, index_lse, torch.zeros_like(index_lse))

    target = attn_score / safe_l1.unsqueeze(-1)
    # Per-position validity: the indexer-score kernel emits -inf at
    # ratio-masked positions; those contribute 0 to KL by the
    # ``0 · log(0/p) = 0`` convention. Without this gate, the eps-clamp
    # on target makes the term ``eps · (log eps - (-inf)) = +inf``.
    position_valid = torch.isfinite(index_score)
    safe_index_score = torch.where(position_valid, index_score, torch.zeros_like(index_score))
    log_predict = safe_index_score - safe_lse.unsqueeze(-1)

    kl_terms = target * (torch.log(target.clamp_min(eps)) - log_predict)
    kl_terms = torch.where(position_valid, kl_terms, torch.zeros_like(kl_terms))
    kl_per_row = kl_terms.sum(dim=-1)  # (B, S_q)
    kl_per_row = torch.where(row_valid, kl_per_row, torch.zeros_like(kl_per_row))
    loss = kl_per_row.sum() if calculate_per_token_loss else kl_per_row.mean()
    return loss_coeff * loss


def _sparse_indexer_loss_inputs(
    *,
    topk_indices_cmp: Tensor,
    topk_length_cmp: Tensor,
    indexer_score_payload: Tensor,
    query: Tensor,
    kv_full: Tensor,
    lse: Tensor,
    softmax_scale: float,
    loss_coeff: float,
    query_valid_rows: Optional[Tensor],
    calculate_per_token_loss: bool,
    tp_group,
    deterministic: bool = False,
    checkpoint_loss: Optional[CheckpointIndexerLoss] = None,
) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Compute KL and its ordered, masked operands without producing indexer gradients."""
    sq, b, num_heads, _d = query.shape
    skv = kv_full.shape[0]
    if deterministic or get_pg_size(tp_group) > 1:
        # cuDNN top-k does not guarantee an order within the selected set. Canonicalize
        # selected-key slots for deterministic reductions and before the positional
        # target all-reduce across TP ranks.
        topk_indices_cmp, indexer_score_payload = _sort_valid_topk_indices_and_scores_by_index(
            topk_indices_cmp, indexer_score_payload, topk_length_cmp, skv
        )
    positions = _trailing_positions(topk_indices_cmp)
    valid_positions = (positions < topk_length_cmp.unsqueeze(-1)) & (topk_indices_cmp >= 0)
    if query_valid_rows is not None:
        valid_positions = valid_positions & query_valid_rows.unsqueeze(-1)
    predict_log_probs = dsa_masking.masked_log_softmax(
        indexer_score_payload, valid_positions, dim=-1
    )

    target = checkpoint_loss.target if checkpoint_loss is not None else None
    if target is None:
        q_attn_bshd = query.detach().permute(1, 0, 2, 3).contiguous()
        k_attn_compressed_bsd = kv_full.detach().permute(1, 0, 2).contiguous()
        lse_bsqh = lse.reshape(sq, b, num_heads).permute(1, 0, 2)
        target = _compute_attn_target(
            q_attn_bshd,
            k_attn_compressed_bsd,
            lse_bsqh,
            topk_indices_cmp,
            topk_length_cmp,
            softmax_scale,
            qhead_per_kv_head=num_heads,
        )
        target.masked_fill_(~valid_positions, 0.0)
        # Attention heads are sharded across TP ranks. Match native DSA by
        # combining each rank's attention target before final row normalization.
        _all_reduce_tp_target(target, tp_group)
        target = dsa_indexer_loss.normalize_indexer_target(target)
        target.masked_fill_(~valid_positions, 0.0)
        if checkpoint_loss is not None and checkpoint_loss.retain_target:
            checkpoint_loss.target = target.detach()
    indexer_loss = _kl_loss_from_target_predict(
        target, predict_log_probs, loss_coeff, query_valid_rows, calculate_per_token_loss
    )

    return indexer_loss, topk_indices_cmp, valid_positions, target, predict_log_probs


def _sparse_indexer_grads(
    q_idx_bshd: Tensor,
    k_idx_bsd: Tensor,
    w_bsh: Tensor,
    topk_indices_cmp: Tensor,
    valid_positions: Tensor,
    target: Tensor,
    predict_log_probs: Tensor,
    query_valid_rows: Optional[Tensor],
    skv: int,
    loss_coeff: float,
    calculate_per_token_loss: bool,
    deterministic: bool,
) -> Tuple[Tensor, Tensor, Tensor]:
    """Compute the three unit-loss gradients before applying the autograd scale."""
    b, sq = q_idx_bshd.shape[:2]
    indexer_loss_coeff = loss_coeff * (b * sq) if calculate_per_token_loss else loss_coeff
    unit_grad_loss = torch.ones((), device=q_idx_bshd.device, dtype=torch.float32)
    if query_valid_rows is not None and not calculate_per_token_loss:
        valid_row_count = query_valid_rows.sum().to(dtype=torch.float32).clamp_min(1.0)
        unit_grad_loss = unit_grad_loss * ((b * sq) / valid_row_count)

    q_idx_bshd_for_bwd, w_bsh_for_bwd, actual_indexer_heads = _pad_indexer_heads_for_backward(
        q_idx_bshd, w_bsh
    )

    predict = predict_log_probs.exp().masked_fill(~valid_positions, 0.0)

    topk_indices_for_bwd = topk_indices_cmp
    if b > 1:
        batch_offsets = (
            torch.arange(b, device=q_idx_bshd.device, dtype=topk_indices_cmp.dtype)
            .view(b, 1, 1)
            .mul(skv)
        )
        topk_indices_for_bwd = topk_indices_for_bwd + batch_offsets
    topk_indices_for_bwd = topk_indices_for_bwd.masked_fill(~valid_positions, -1)
    attn_score_for_bwd = target
    # The cuDNN sparse indexer-backward score-grad kernel gates the KL gradient
    # on positive predicted probabilities. Preserve the mathematically correct
    # ``predict - target`` gradient for underflowed softmax entries by keeping
    # selected probabilities nonzero before handing them to cuDNN. Invalid slots
    # stay zero and use negative indices so the main kernel skips their K/dK work.
    index_score_for_bwd = predict.clamp_min(_CLIP_PROB_MIN)
    index_score_for_bwd.masked_fill_(~valid_positions, 0.0)
    block_i = 128
    attn_score_for_bwd, index_score_for_bwd, topk_indices_for_bwd = _pad_sparse_backward_topk(
        attn_score_for_bwd, index_score_for_bwd, topk_indices_for_bwd, block_i
    )
    grad_q_bshd, grad_w_bsh, grad_k_bsd = _run_sparse_indexer_backward(
        q_idx_bshd_for_bwd,
        w_bsh_for_bwd,
        k_idx_bsd,
        attn_score_for_bwd,
        index_score_for_bwd,
        topk_indices_for_bwd,
        loss_coeff=indexer_loss_coeff,
        grad_loss=unit_grad_loss,
        block_i=block_i,
        deterministic=deterministic,
    )

    grad_q_bshd, grad_w_bsh = _slice_indexer_backward_head_grads(
        grad_q_bshd, grad_w_bsh, actual_indexer_heads
    )
    precomputed_grad_q_indexer = grad_q_bshd.permute(1, 0, 2, 3).contiguous()
    precomputed_grad_k_indexer = grad_k_bsd.permute(1, 0, 2).contiguous()
    precomputed_grad_weights = grad_w_bsh.permute(1, 0, 2).contiguous()
    return precomputed_grad_q_indexer, precomputed_grad_k_indexer, precomputed_grad_weights


def _compute_sparse_indexer_loss_and_grads(
    *,
    q_idx_bshd: Tensor,
    k_idx_bsd: Tensor,
    w_bsh: Tensor,
    topk_indices_cmp: Tensor,
    topk_length_cmp: Tensor,
    indexer_score_payload: Tensor,
    query: Tensor,
    kv_full: Tensor,
    lse: Tensor,
    softmax_scale: float,
    loss_coeff: float,
    query_valid_rows: Optional[Tensor],
    calculate_per_token_loss: bool,
    tp_group,
    deterministic: bool = False,
) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    """Compute sparse indexer KL loss and precomputed indexer gradients."""
    loss, indices, valid, target, log_probs = _sparse_indexer_loss_inputs(
        topk_indices_cmp=topk_indices_cmp,
        topk_length_cmp=topk_length_cmp,
        indexer_score_payload=indexer_score_payload,
        query=query,
        kv_full=kv_full,
        lse=lse,
        softmax_scale=softmax_scale,
        loss_coeff=loss_coeff,
        query_valid_rows=query_valid_rows,
        calculate_per_token_loss=calculate_per_token_loss,
        tp_group=tp_group,
        deterministic=deterministic,
    )
    grads = _sparse_indexer_grads(
        q_idx_bshd,
        k_idx_bsd,
        w_bsh,
        indices,
        valid,
        target,
        log_probs,
        query_valid_rows,
        kv_full.shape[0],
        loss_coeff,
        calculate_per_token_loss,
        deterministic,
    )
    return loss, *grads


def _sparse_indexer_loss_and_grads_for_selected_topk(
    *,
    q_idx_bshd: Tensor,
    k_idx_bsd: Tensor,
    w_bsh: Tensor,
    topk_indices_cmp: Tensor,
    topk_length_cmp: Tensor,
    topk_scores: Tensor,
    topk_indices_attn: Tensor,
    topk_length_attn: Tensor,
    query: Tensor,
    kv_full: Tensor,
    softmax_scale: float,
    d_v: int,
    loss_coeff: float,
    query_valid_rows: Optional[Tensor],
    calculate_per_token_loss: bool,
    tp_group,
    deterministic: bool,
    lse: Optional[Tensor] = None,
) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    """Sparse indexer loss and precomputed gradients for an already selected top-k set.

    The attention target needs the LSE of the sparse attention over the attention-ordered
    indices. A caller that ran that attention passes its ``lse`` (``(sq * b, heads)``, rows
    ``s * b + b_idx``); otherwise one sparse-attention forward computes it here, because
    FlashMLA returns only the output and LSE. The loss then reads the indexer scores aligned
    with ``topk_indices_cmp``.
    """
    if lse is None:
        _out_flat, lse, *_ = _run_sparse_attention_forward(
            query, kv_full, topk_indices_attn, softmax_scale, d_v, topk_length=topk_length_attn
        )
    return _compute_sparse_indexer_loss_and_grads(
        q_idx_bshd=q_idx_bshd,
        k_idx_bsd=k_idx_bsd,
        w_bsh=w_bsh,
        topk_indices_cmp=topk_indices_cmp,
        topk_length_cmp=topk_length_cmp,
        indexer_score_payload=topk_scores,
        query=query,
        kv_full=kv_full,
        lse=lse,
        softmax_scale=softmax_scale,
        loss_coeff=loss_coeff,
        query_valid_rows=query_valid_rows,
        calculate_per_token_loss=calculate_per_token_loss,
        tp_group=tp_group,
        deterministic=deterministic,
    )


def _compute_dense_indexer_loss_and_grads(
    *,
    query: Tensor,
    kv_full: Tensor,
    q_idx_bshd: Tensor,
    k_idx_bsd: Tensor,
    w_bsh: Tensor,
    indexer_score_payload: Optional[Tensor],
    softmax_scale: float,
    loss_coeff: float,
    calculate_per_token_loss: bool,
    tp_group,
) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    """Dense (full-KV) indexer KL loss and precomputed indexer gradients.

    Sibling of :func:`_compute_sparse_indexer_loss_and_grads` for the non-sparse-loss path.
    """
    sq, b, num_heads, _d = query.shape
    # Attention-path tensors are detached; the KL loss trains only the indexer.
    q_attn_bshd = query.detach().permute(1, 0, 2, 3).contiguous()
    k_attn_compressed_bsd = kv_full.detach().permute(1, 0, 2).contiguous()
    k_attn_bshd = k_attn_compressed_bsd.unsqueeze(2)
    dense_lse_bsqh = _compute_dense_attn_lse(
        q_attn_bshd, k_attn_bshd, softmax_scale, qhead_per_kv_head=num_heads
    )
    indexer_loss_coeff = loss_coeff * (b * sq) if calculate_per_token_loss else loss_coeff
    unit_grad_loss = torch.ones((), device=query.device, dtype=torch.float32)
    q_idx_bshd_for_bwd, w_bsh_for_bwd, actual_indexer_heads = _pad_indexer_heads_for_backward(
        q_idx_bshd, w_bsh
    )
    index_score = indexer_score_payload
    if index_score is None:
        raise RuntimeError("cuDNN dense indexer loss requires full indexer scores.")
    index_lse = torch.logsumexp(index_score, dim=-1)
    attn_score, attn_l1norm = _compute_dense_attn_score(
        q_attn_bshd,
        k_attn_bshd,
        dense_lse_bsqh,
        qhead_per_kv_head=num_heads,
        softmax_scale=softmax_scale,
    )
    _all_reduce_tp_target(attn_score, tp_group)
    _all_reduce_tp_target(attn_l1norm, tp_group)
    indexer_loss = _kl_loss_from_dense_scores(
        attn_score, attn_l1norm, index_score, index_lse, loss_coeff, calculate_per_token_loss
    )
    attn_score_for_bwd = attn_score.clone()
    index_score_for_bwd = index_score.clone()
    ig = _cudnn_dsa.dense_indexer_backward_wrapper(
        q_idx_bshd_for_bwd,
        w_bsh_for_bwd,
        k_idx_bsd,
        attn_score_for_bwd,
        attn_l1norm,
        index_score_for_bwd,
        index_lse,
        sm_scale=_INDEXER_SOFTMAX_SCALE,
        loss_coeff=indexer_loss_coeff,
        grad_loss=unit_grad_loss,
        ratio=_INDEXER_RATIO,
        block_I=128,
        **_bottom_right_q_offset_kwargs(
            _cudnn_dsa.dense_indexer_backward_wrapper,
            batch=q_idx_bshd_for_bwd.size(0),
            seqlen_q=q_idx_bshd_for_bwd.size(1),
            seqlen_k=k_idx_bsd.size(1),
            ratio=_INDEXER_RATIO,
            device=q_idx_bshd_for_bwd.device,
        ),
    )
    # BSHD -> SBHD (match input layout).
    grad_q_bshd, grad_w_bsh = _slice_indexer_backward_head_grads(
        ig["d_index_q"], ig["d_weights"], actual_indexer_heads
    )
    precomputed_grad_q_indexer = grad_q_bshd.permute(1, 0, 2, 3).contiguous()
    precomputed_grad_k_indexer = ig["d_index_k"].permute(1, 0, 2).contiguous()
    precomputed_grad_weights = grad_w_bsh.permute(1, 0, 2).contiguous()
    return (
        indexer_loss,
        precomputed_grad_q_indexer,
        precomputed_grad_k_indexer,
        precomputed_grad_weights,
    )


def _run_sparse_attention_forward(
    query: Tensor,
    kv_full: Tensor,
    topk_indices: Tensor,
    softmax_scale: float,
    d_v: int,
    topk_length: Optional[Tensor] = None,
    sanitize_topk_for_backward_in_place: bool = False,
) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Run FlashMLA sparse attention from local DSA top-k indices."""
    sq, b, num_heads, d = query.shape
    skv = kv_full.shape[0]

    attn_sink = torch.full((num_heads,), float("-inf"), dtype=torch.float32, device=query.device)
    if topk_length is None:
        topk_indices_attn, topk_length_attn = _prepare_attention_topk_indices(topk_indices, skv)
    else:
        topk_indices_attn = topk_indices.int().contiguous()
        topk_length_attn = topk_length.to(dtype=torch.int32, device=query.device).contiguous()
    if b == 1:
        global_idxs = topk_indices_attn.reshape(sq * b, topk_indices_attn.size(-1))
    else:
        global_idxs = _local_to_global_flat(topk_indices_attn, b)
    topk_length_flat = topk_length_attn.permute(1, 0).reshape(-1)

    q_flat = query.reshape(sq * b, num_heads, d)
    kv_flat = kv_full.reshape(skv * b, kv_full.size(-1))
    out_flat, lse = _dsa_fwd_flash_mla(
        q_flat,
        kv_flat,
        global_idxs,
        softmax_scale,
        d_v=d_v,
        attn_sink=attn_sink,
        topk_length=topk_length_flat,
    )

    # ``topk_indices_attn`` is compacted by construction, so invalid suffix
    # entries are already ``-1``. Backward only needs non-negative placeholders
    # for ignored slots. The full-fused path owns its top-k tensor, so it can
    # sanitize in-place and avoid a large per-layer allocation.
    if sanitize_topk_for_backward_in_place:
        global_idxs.clamp_min_(0)
        global_idxs_for_bwd = global_idxs
    else:
        global_idxs_for_bwd = global_idxs.clamp_min(0).contiguous()
    return out_flat, lse, q_flat, kv_flat, attn_sink, global_idxs_for_bwd, topk_length_flat


def _run_sparse_attention_backward(
    *,
    q_flat: Tensor,
    kv_flat: Tensor,
    attn_sink: Tensor,
    global_idxs: Tensor,
    out_flat: Tensor,
    lse: Tensor,
    topk_length: Tensor,
    softmax_scale: float,
    sq: int,
    b: int,
    num_heads: int,
    d: int,
    skv: int,
    grad_output: Tensor,
    all_topk_rows_nonempty: bool = False,
    deterministic: bool = False,
    deterministic_workspace: Optional[Tensor] = None,
    private_value_grad: bool = False,
) -> Tuple[Tensor, Tensor]:
    """Run sparse attention backward with fixed-shape handling for empty top-k rows."""
    d_v = out_flat.shape[-1]
    dO_flat = grad_output.reshape(sq * b, num_heads, d_v)

    bwd_q_flat = q_flat
    bwd_out_flat = out_flat
    bwd_dO_flat = dO_flat
    bwd_lse = lse
    bwd_attn_sink = attn_sink
    padded_num_heads = num_heads
    if q_flat.is_cuda and not deterministic:
        padded_num_heads = _get_head_padding(num_heads)
    if padded_num_heads != num_heads:
        bwd_q_flat = q_flat.new_zeros((q_flat.size(0), padded_num_heads, q_flat.size(2)))
        bwd_q_flat[:, :num_heads, :] = q_flat

        bwd_out_flat = out_flat.new_zeros((out_flat.size(0), padded_num_heads, out_flat.size(2)))
        bwd_out_flat[:, :num_heads, :] = out_flat

        bwd_dO_flat = dO_flat.new_zeros((dO_flat.size(0), padded_num_heads, dO_flat.size(2)))
        bwd_dO_flat[:, :num_heads, :] = dO_flat

        bwd_lse = lse.new_zeros((lse.size(0), padded_num_heads))
        bwd_lse[:, :num_heads] = lse

        bwd_attn_sink = attn_sink.new_full((padded_num_heads,), float("-inf"))
        bwd_attn_sink[:num_heads] = attn_sink

    _ensure_dsa_namespace()
    empty_rows = None
    original_lengths = topk_length
    if not all_topk_rows_nonempty:
        empty_rows = topk_length <= 0
        topk_length = topk_length.masked_fill(empty_rows, 1)
        # FlashMLA already returns zero output and LSE=+inf for empty rows. Preserve
        # that LSE invariant after promoting them to one safe tile so probabilities stay zero.
        if padded_num_heads != num_heads:
            # Head padding allocated private buffers above, so masking them in-place avoids
            # copying the padded dO and LSE a second time.
            bwd_dO_flat.masked_fill_(empty_rows[:, None, None], 0)
            bwd_lse.masked_fill_(empty_rows[:, None], float("inf"))
        elif private_value_grad:
            # The V derivative just allocated this tensor. Never edit an upstream
            # gradient owned by the caller, or the LSE shared with the indexer.
            dsa_masking.clear_empty_attention_rows_(bwd_dO_flat, original_lengths)
            bwd_lse = bwd_lse.masked_fill(empty_rows[:, None], float("inf"))
        else:
            # Without padding these alias grad_output and the saved forward LSE.
            bwd_dO_flat = bwd_dO_flat.masked_fill(empty_rows[:, None, None], 0)
            bwd_lse = bwd_lse.masked_fill(empty_rows[:, None], float("inf"))

    if deterministic and deterministic_workspace is None:
        deterministic_workspace = _get_deterministic_sparse_attention_workspace(
            bwd_q_flat,
            kv_flat,
            bwd_out_flat,
            bwd_lse,
            bwd_attn_sink,
            global_idxs,
            topk_length,
            softmax_scale,
        )
    backward_kwargs = {"softmax_scale": softmax_scale, "topk_length": topk_length}
    if deterministic:
        backward_kwargs.update(deterministic=True, workspace=deterministic_workspace)
    attn_bwd = _cudnn_dsa.sparse_attention_backward_wrapper(
        bwd_q_flat,
        kv_flat,
        bwd_out_flat,
        bwd_dO_flat,
        bwd_lse,
        bwd_attn_sink,
        global_idxs,
        **backward_kwargs,
    )
    grad_query_flat = attn_bwd["dq"]
    if padded_num_heads != num_heads:
        grad_query_flat = grad_query_flat[:, :num_heads, :].contiguous()
    if empty_rows is not None:
        if private_value_grad and padded_num_heads == num_heads:
            dsa_masking.clear_empty_attention_rows_(grad_query_flat, original_lengths)
        else:
            grad_query_flat.masked_fill_(empty_rows[:, None, None], 0)
    grad_kv_flat = attn_bwd["dkv"]

    grad_query = grad_query_flat.reshape(sq, b, num_heads, d)
    grad_kv_full = grad_kv_flat.reshape(skv, b, kv_flat.size(-1))
    return grad_query, grad_kv_full


def _consume_packed_kv(ctx, q_flat: Tensor) -> Tensor:
    """Rebuild values only. dKV must follow the original forward's gather adjoint."""
    handle = ctx.kv_rebuild
    ctx.kv_rebuild = None
    with torch.no_grad():
        flat = handle.rebuild_flat()
    if (
        flat.shape != (ctx.skv * ctx.b, ctx.d)
        or flat.dtype != q_flat.dtype
        or flat.device != q_flat.device
        or not flat.is_contiguous()
        or flat.requires_grad
    ):
        raise RuntimeError("Rebuilt packed KV does not match the original attention layout.")
    return flat


class FusedIndexerSparseAttnFunc(torch.autograd.Function):
    """Fused DSv3.2 indexer, sparse attention, and indexer-loss autograd.

    Differentiable w.r.t. ``query``, ``kv_full``, ``q_indexer``, ``k_indexer``, ``weights``.

    Two indexer-loss variants, selected by the ``sparse_loss`` argument
    (matches ``compute_dsa_indexer_loss`` in the reference ``dsa.py``):

    * **Sparse loss** (``sparse_loss=True``) — KL is computed only over
      the top-K KV positions the indexer has selected.
    * **Dense loss** (``sparse_loss=False``, the default) — KL is
      computed over *all* causally valid KV positions.

    Both variants share the FlashMLA sparse-attention forward + the
    cuDNN sparse-attn backward; only the indexer-loss path branches.

    ``varlen_starts`` and ``varlen_ends`` may both be ``None`` for plain
    causal scoring, where the scorer reconstructs the bounds internally.
    """

    @staticmethod
    def forward(
        ctx,
        query: Tensor,
        kv_full: Tensor,
        q_indexer: Tensor,
        k_indexer: Tensor,
        weights: Tensor,
        indexer_topk: int,
        softmax_scale: float,
        loss_coeff: float,
        sparse_loss: bool,
        calculate_per_token_loss: bool,
        d_v: int,
        varlen_starts: Optional[Tensor],
        varlen_ends: Optional[Tensor],
        key_positions: Optional[Tensor],
        query_valid_rows: Optional[Tensor],
        use_local_indexer_varlen: bool,
        single_packed_thd_sequence: bool,
        local_packed_cp_rank: int,
        local_packed_cp_query_start: int,
        local_packed_cp_query_len: Optional[int],
        packed_cu_seqlens_q: Optional[Tensor],
        packed_cu_seqlens_k: Optional[Tensor],
        packed_max_seqlen_q: Optional[int],
        packed_max_seqlen_k: Optional[int],
        packed_cp_size: int,
        tp_group,
        scorer_options: Optional[IndexerScorerOptions] = None,
        sbhd_cp_zigzag: bool = False,
        kv_rebuild: Optional[PackedKVRebuild] = None,
    ) -> Tuple[Tensor, Tensor]:
        """Fused forward: indexer scoring, sparse attention, KL loss, and indexer backward."""
        ctx.num_inputs = len(ctx.needs_input_grad)
        _ensure_dsa_namespace()

        sq, b, num_heads, d = query.shape
        skv = kv_full.shape[0]
        n_comp = k_indexer.shape[0]
        query_valid_rows = dsa_masking.normalize_query_valid_rows(
            query_valid_rows, b=b, sq=sq, device=query.device
        )

        effective_topk = min(indexer_topk, n_comp)
        q_idx_bshd, k_idx_bsd, w_bsh = _sbhd_to_bshd_indexer_inputs(q_indexer, k_indexer, weights)

        need_indexer_loss = loss_coeff > 0
        need_dense_scores = need_indexer_loss and not sparse_loss
        need_sparse_scores = need_indexer_loss and sparse_loss
        topk_indices_cmp, topk_length_cmp, indexer_score_payload = _indexer_topk_bshd(
            q_idx_bshd,
            k_idx_bsd,
            w_bsh,
            effective_topk,
            varlen_starts=varlen_starts,
            varlen_ends=varlen_ends,
            key_positions=key_positions,
            return_scores=need_dense_scores,
            return_topk_scores=need_sparse_scores,
            use_local_indexer_varlen=use_local_indexer_varlen,
            single_packed_thd_sequence=single_packed_thd_sequence,
            local_packed_cp_rank=local_packed_cp_rank,
            local_packed_cp_query_start=local_packed_cp_query_start,
            local_packed_cp_query_len=local_packed_cp_query_len,
            packed_cu_seqlens_q=packed_cu_seqlens_q,
            packed_cu_seqlens_k=packed_cu_seqlens_k,
            packed_max_seqlen_q=packed_max_seqlen_q,
            packed_max_seqlen_k=packed_max_seqlen_k,
            packed_cp_size=packed_cp_size,
            scorer_options=scorer_options,
            sbhd_cp_zigzag=sbhd_cp_zigzag,
        )

        prepared_topk_length = (
            topk_length_cmp if not need_dense_scores and not need_sparse_scores else None
        )
        out_flat, lse, q_flat, kv_flat, attn_sink, global_idxs, topk_length_flat = (
            _run_sparse_attention_forward(
                query,
                kv_full,
                topk_indices_cmp,
                softmax_scale,
                d_v,
                topk_length=prepared_topk_length,
                sanitize_topk_for_backward_in_place=loss_coeff <= 0,
            )
        )

        # Plain-causal bounds are normalized to None before this low-level entry;
        # full fusion also implies the helper's computes-top-k and no-mask gates.
        normalized_plain_causal = (
            varlen_starts is None and varlen_ends is None and key_positions is None
        )
        all_topk_rows_nonempty = dsa_masking.can_prove_all_topk_rows_nonempty(
            computes_topk=True,
            indexer_topk=effective_topk,
            kv_sequence_length=skv,
            attention_mask=None,
            query_valid_rows=query_valid_rows,
            varlen_is_plain_causal=normalized_plain_causal,
            use_local_indexer_varlen=use_local_indexer_varlen,
            varlen_starts=varlen_starts,
            varlen_ends=varlen_ends,
            key_positions=key_positions,
        )
        if not all_topk_rows_nonempty:
            # The dummy may reference any in-range global KV row: backward forces
            # dO=0 and LSE=+inf, so this tile contributes no gradient across batches.
            global_idxs[:, 0].masked_fill_(topk_length_flat <= 0, 0)

        if need_indexer_loss:
            if sparse_loss:
                if indexer_score_payload is None:
                    raise RuntimeError("cuDNN sparse indexer loss requires selected top-k scores.")
                (
                    indexer_loss,
                    precomputed_grad_q_indexer,
                    precomputed_grad_k_indexer,
                    precomputed_grad_weights,
                ) = _compute_sparse_indexer_loss_and_grads(
                    q_idx_bshd=q_idx_bshd,
                    k_idx_bsd=k_idx_bsd,
                    w_bsh=w_bsh,
                    topk_indices_cmp=topk_indices_cmp,
                    topk_length_cmp=topk_length_cmp,
                    indexer_score_payload=indexer_score_payload,
                    query=query,
                    kv_full=kv_full,
                    lse=lse,
                    softmax_scale=softmax_scale,
                    loss_coeff=loss_coeff,
                    query_valid_rows=query_valid_rows,
                    calculate_per_token_loss=calculate_per_token_loss,
                    tp_group=tp_group,
                )
            else:
                # The dense fused indexer loss has no query-row masking and is only
                # reached with query_valid_rows is None: run_fused_dsa_attention declines
                # dense loss for packed/varlen inputs, the only source of padded rows.
                # Guard so a future gating change fails loudly instead of silently
                # averaging padded rows into the loss/grads, unlike the reference
                # compute_dsa_indexer_loss which masks both loss modes. To support padded
                # rows here, thread query_valid_rows through
                # _compute_dense_indexer_loss_and_grads (mirroring the sparse branch).
                assert query_valid_rows is None, (
                    "dense fused indexer loss does not support padded query rows "
                    "(query_valid_rows must be None); thread query_valid_rows through "
                    "_compute_dense_indexer_loss_and_grads to add support"
                )
                (
                    indexer_loss,
                    precomputed_grad_q_indexer,
                    precomputed_grad_k_indexer,
                    precomputed_grad_weights,
                ) = _compute_dense_indexer_loss_and_grads(
                    query=query,
                    kv_full=kv_full,
                    q_idx_bshd=q_idx_bshd,
                    k_idx_bsd=k_idx_bsd,
                    w_bsh=w_bsh,
                    indexer_score_payload=indexer_score_payload,
                    softmax_scale=softmax_scale,
                    loss_coeff=loss_coeff,
                    calculate_per_token_loss=calculate_per_token_loss,
                    tp_group=tp_group,
                )
        else:
            indexer_loss = torch.zeros((), device=query.device, dtype=torch.float32)
            # No indexer loss this step: no precomputed grads to save. backward gates on
            # ctx.has_precomputed_indexer_grads (False here) and never reads these slots.
            precomputed_grad_q_indexer = None
            precomputed_grad_k_indexer = None
            precomputed_grad_weights = None

        # kv_full is the original differentiable CP edge. The local bank
        # replaces only the saved value needed by the sparse backward.
        ctx.kv_rebuild = kv_rebuild
        ctx.save_for_backward(
            q_flat,
            kv_flat if kv_rebuild is None else None,
            attn_sink,
            global_idxs,
            out_flat,
            lse,
            precomputed_grad_q_indexer,
            precomputed_grad_k_indexer,
            precomputed_grad_weights,
        )
        ctx.has_precomputed_indexer_grads = need_indexer_loss
        ctx.softmax_scale = softmax_scale
        ctx.topk_length = topk_length_flat
        ctx.sq = sq
        ctx.b = b
        ctx.num_heads = num_heads
        ctx.d = d
        ctx.skv = skv
        ctx.all_topk_rows_nonempty = all_topk_rows_nonempty

        output = out_flat.reshape(sq, b, num_heads, d_v).reshape(sq, b, num_heads * d_v)
        return output, indexer_loss

    @staticmethod
    def backward(ctx, grad_output, grad_loss):
        """Backward: sparse attention bwd + scale pre-computed indexer grads."""
        (
            q_flat,
            kv_flat,
            attn_sink,
            global_idxs,
            out_flat,
            lse,
            precomputed_grad_q_indexer,
            precomputed_grad_k_indexer,
            precomputed_grad_weights,
        ) = ctx.saved_tensors
        if ctx.kv_rebuild is not None:
            if grad_output is None:
                raise RuntimeError("Missing gradient for a live KV visit")
            kv_flat = _consume_packed_kv(ctx, q_flat)

        sq, b, num_heads, d = ctx.sq, ctx.b, ctx.num_heads, ctx.d
        skv = ctx.skv

        grad_query, grad_kv_full = _run_sparse_attention_backward(
            q_flat=q_flat,
            kv_flat=kv_flat,
            attn_sink=attn_sink,
            global_idxs=global_idxs,
            out_flat=out_flat,
            lse=lse,
            topk_length=ctx.topk_length,
            softmax_scale=ctx.softmax_scale,
            sq=sq,
            b=b,
            num_heads=num_heads,
            d=d,
            skv=skv,
            grad_output=grad_output,
            all_topk_rows_nonempty=ctx.all_topk_rows_nonempty,
        )

        if ctx.has_precomputed_indexer_grads and grad_loss is not None:
            grad_q_indexer = precomputed_grad_q_indexer * grad_loss
            grad_k_indexer = precomputed_grad_k_indexer * grad_loss
            grad_weights = precomputed_grad_weights * grad_loss
        else:
            grad_q_indexer = None
            grad_k_indexer = None
            grad_weights = None

        # The five differentiable arguments precede the optional metadata and provider.
        return (grad_query, grad_kv_full, grad_q_indexer, grad_k_indexer, grad_weights) + (
            None,
        ) * (ctx.num_inputs - 5)


class FusedQKTopKWithSparseLossFunc(torch.autograd.Function):
    """Fused cuDNN indexer top-k plus sparse indexer-loss autograd."""

    @staticmethod
    def forward(
        ctx,
        q_indexer: Tensor,
        k_indexer: Tensor,
        weights: Tensor,
        query: Tensor,
        kv_full: Tensor,
        indexer_topk: int,
        softmax_scale: float,
        loss_coeff: float,
        calculate_per_token_loss: bool,
        d_v: int,
        varlen_starts: Tensor,
        varlen_ends: Tensor,
        query_valid_rows: Optional[Tensor],
        use_local_indexer_varlen: bool,
        single_packed_thd_sequence: bool,
        local_packed_cp_rank: int,
        local_packed_cp_query_start: int,
        local_packed_cp_query_len: Optional[int],
        packed_cu_seqlens_q: Optional[Tensor],
        packed_cu_seqlens_k: Optional[Tensor],
        packed_max_seqlen_q: Optional[int],
        packed_max_seqlen_k: Optional[int],
        packed_cp_size: int,
        tp_group,
        varlen_is_plain_causal: bool = False,
        deterministic: bool = False,
        scorer_options: Optional[IndexerScorerOptions] = None,
        sbhd_cp_zigzag: bool = False,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """Compute shared attention top-k metadata and sparse indexer loss."""
        _ensure_dsa_namespace()

        sq, b, _num_heads, _d = query.shape
        query_valid_rows = dsa_masking.normalize_query_valid_rows(
            query_valid_rows, b=b, sq=sq, device=query.device
        )

        q_idx_bshd, k_idx_bsd, w_bsh = _sbhd_to_bshd_indexer_inputs(q_indexer, k_indexer, weights)
        topk_indices_cmp, topk_length_cmp, indexer_score_payload = _indexer_topk_bshd(
            q_idx_bshd,
            k_idx_bsd,
            w_bsh,
            indexer_topk,
            varlen_starts=varlen_starts,
            varlen_ends=varlen_ends,
            key_positions=None,
            return_scores=False,
            return_topk_scores=True,
            use_local_indexer_varlen=use_local_indexer_varlen,
            single_packed_thd_sequence=single_packed_thd_sequence,
            local_packed_cp_rank=local_packed_cp_rank,
            local_packed_cp_query_start=local_packed_cp_query_start,
            local_packed_cp_query_len=local_packed_cp_query_len,
            packed_cu_seqlens_q=packed_cu_seqlens_q,
            packed_cu_seqlens_k=packed_cu_seqlens_k,
            packed_max_seqlen_q=packed_max_seqlen_q,
            packed_max_seqlen_k=packed_max_seqlen_k,
            packed_cp_size=packed_cp_size,
            varlen_is_plain_causal=varlen_is_plain_causal,
            deterministic=deterministic,
            scorer_options=scorer_options,
            sbhd_cp_zigzag=sbhd_cp_zigzag,
        )

        if indexer_score_payload is None:
            raise RuntimeError("cuDNN sparse indexer loss requires selected top-k scores.")
        topk_indices_attn, topk_length_attn = _prepare_attention_topk_indices(
            topk_indices_cmp, kv_full.size(0)
        )
        (
            indexer_loss,
            precomputed_grad_q_indexer,
            precomputed_grad_k_indexer,
            precomputed_grad_weights,
        ) = _sparse_indexer_loss_and_grads_for_selected_topk(
            q_idx_bshd=q_idx_bshd,
            k_idx_bsd=k_idx_bsd,
            w_bsh=w_bsh,
            topk_indices_cmp=topk_indices_cmp,
            topk_length_cmp=topk_length_cmp,
            topk_scores=indexer_score_payload,
            topk_indices_attn=topk_indices_attn,
            topk_length_attn=topk_length_attn,
            query=query,
            kv_full=kv_full,
            softmax_scale=softmax_scale,
            d_v=d_v,
            loss_coeff=loss_coeff,
            query_valid_rows=query_valid_rows,
            calculate_per_token_loss=calculate_per_token_loss,
            tp_group=tp_group,
            deterministic=deterministic,
        )

        ctx.save_for_backward(
            precomputed_grad_q_indexer, precomputed_grad_k_indexer, precomputed_grad_weights
        )
        ctx.num_inputs = len(ctx.needs_input_grad)
        ctx.mark_non_differentiable(topk_indices_attn, topk_length_attn)
        return topk_indices_attn, topk_length_attn, indexer_loss

    @staticmethod
    def backward(ctx, grad_topk_indices, grad_topk_length, grad_loss):
        """Scale saved indexer-loss gradients for autograd."""
        del grad_topk_indices, grad_topk_length
        precomputed_grad_q_indexer, precomputed_grad_k_indexer, precomputed_grad_weights = (
            ctx.saved_tensors
        )
        if grad_loss is not None:
            grad_q_indexer = precomputed_grad_q_indexer * grad_loss
            grad_k_indexer = precomputed_grad_k_indexer * grad_loss
            grad_weights = precomputed_grad_weights * grad_loss
        else:
            grad_q_indexer = None
            grad_k_indexer = None
            grad_weights = None

        # Grads: q_indexer, k_indexer, weights, then None for query, kv_full,
        #   indexer_topk, softmax_scale, loss_coeff, calculate_per_token_loss, d_v,
        #   varlen_starts, varlen_ends, query_valid_rows, use_local_indexer_varlen,
        #   single_packed_thd_sequence, local_packed_cp_rank,
        #   local_packed_cp_query_start, local_packed_cp_query_len,
        #   packed_cu_seqlens_q, packed_cu_seqlens_k, packed_max_seqlen_q,
        #   packed_max_seqlen_k, packed_cp_size, tp_group,
        #   varlen_is_plain_causal, deterministic, scorer_options, sbhd_cp_zigzag.
        gradients = (
            grad_q_indexer,
            grad_k_indexer,
            grad_weights,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,  # varlen_is_plain_causal
            None,  # deterministic
            None,  # scorer_options
            None,  # sbhd_cp_zigzag
        )
        return gradients[: ctx.num_inputs]


class SparseIndexerLossFromTopKFunc(torch.autograd.Function):
    """Sparse indexer-loss autograd for a top-k set selected by an earlier call.

    ``FusedQKTopKWithSparseLossFunc`` without the dense indexer scoring and top-k: the
    index-sorted indices and their aligned scores come from the checkpoint's first call.
    """

    @staticmethod
    def forward(
        ctx,
        q_indexer: Tensor,
        k_indexer: Tensor,
        weights: Tensor,
        query: Tensor,
        kv_full: Tensor,
        topk_indices: Tensor,
        topk_length: Tensor,
        topk_scores: Tensor,
        softmax_scale: float,
        loss_coeff: float,
        calculate_per_token_loss: bool,
        d_v: int,
        query_valid_rows: Optional[Tensor],
        tp_group,
        deterministic: bool = False,
        lse: Optional[Tensor] = None,
        checkpoint_loss: Optional[CheckpointIndexerLoss] = None,
    ) -> Tensor:
        """Compute the sparse indexer loss from stored top-k indices and scores.

        ``lse``, when given, is the main sparse attention's LSE over ``topk_indices``
        (``(sq * b, heads)``); the loss then runs no sparse-attention forward of its own.
        """
        _ensure_dsa_namespace()

        sq, b, _num_heads, _d = query.shape
        query_valid_rows = dsa_masking.normalize_query_valid_rows(
            query_valid_rows, b=b, sq=sq, device=query.device
        )
        q_idx_bshd, k_idx_bsd, w_bsh = _sbhd_to_bshd_indexer_inputs(q_indexer, k_indexer, weights)
        ctx.num_inputs = len(ctx.needs_input_grad)
        ctx.delay_grads = checkpoint_loss is not None
        if ctx.delay_grads:
            assert lse is not None
            loss, indices, valid, target, log_probs = _sparse_indexer_loss_inputs(
                topk_indices_cmp=topk_indices,
                topk_length_cmp=topk_length,
                indexer_score_payload=topk_scores,
                query=query,
                kv_full=kv_full,
                lse=lse,
                softmax_scale=softmax_scale,
                loss_coeff=loss_coeff,
                query_valid_rows=query_valid_rows,
                calculate_per_token_loss=calculate_per_token_loss,
                tp_group=tp_group,
                deterministic=deterministic,
                checkpoint_loss=checkpoint_loss,
            )
            # Both checkpoint executions save the same tensors in the same order. Keep
            # the attention inputs and the checkpoint carrier out of the autograd context.
            ctx.save_for_backward(
                q_idx_bshd, k_idx_bsd, w_bsh, indices, valid, target, log_probs, query_valid_rows
            )
            ctx.grad_options = (
                kv_full.shape[0],
                loss_coeff,
                calculate_per_token_loss,
                deterministic,
            )
            return loss

        (
            indexer_loss,
            precomputed_grad_q_indexer,
            precomputed_grad_k_indexer,
            precomputed_grad_weights,
        ) = _sparse_indexer_loss_and_grads_for_selected_topk(
            q_idx_bshd=q_idx_bshd,
            k_idx_bsd=k_idx_bsd,
            w_bsh=w_bsh,
            topk_indices_cmp=topk_indices,
            topk_length_cmp=topk_length,
            topk_scores=topk_scores,
            topk_indices_attn=topk_indices,
            topk_length_attn=topk_length,
            query=query,
            kv_full=kv_full,
            softmax_scale=softmax_scale,
            d_v=d_v,
            loss_coeff=loss_coeff,
            query_valid_rows=query_valid_rows,
            calculate_per_token_loss=calculate_per_token_loss,
            tp_group=tp_group,
            deterministic=deterministic,
            lse=lse,
        )

        ctx.save_for_backward(
            precomputed_grad_q_indexer, precomputed_grad_k_indexer, precomputed_grad_weights
        )
        return indexer_loss

    @staticmethod
    def backward(ctx, grad_loss):
        """Apply the upstream scale once to either delayed or precomputed gradients."""
        if ctx.delay_grads:
            q, k, w, indices, valid, target, log_probs, rows = ctx.saved_tensors
            # cuDNN overwrites both scores. Prediction is rebuilt out of place, and
            # the normalized teacher may still alias its checkpoint's retained target.
            grads = _sparse_indexer_grads(
                q, k, w, indices, valid, target.clone(), log_probs, rows, *ctx.grad_options
            )
        else:
            grads = ctx.saved_tensors
        scaled = tuple(g * grad_loss for g in grads) if grad_loss is not None else (None,) * 3
        return scaled + (None,) * (ctx.num_inputs - 3)


# ---------------------------------------------------------------------------------------
# Trainable KPool indexer: the sparse pool-level KL on cuDNN frontend kernels
# ---------------------------------------------------------------------------------------

# First cuDNN frontend release whose SM100 sparse attention score recompute is right at the
# trainable KPool shapes (absorbed MLA, 64 heads, latent 512). Earlier releases have no
# producer/consumer barrier on the kernel's per-tile LSE and top-k-id slots and return wrong
# targets without raising; cudnn-frontend #1225 fixed that, first released in 1.31.0.
_KPOOL_SPARSE_LOSS_MIN_FE_VERSION = (1, 31)
# Width alignment of the token ids handed to the KPool score recompute. Without
# ``topk_length`` the kernel's tile at latent 512 and 64 heads is 128 slots wide and asserts on
# a width that is only a multiple of 64; it zeroes interior ``-1`` slots. ``topk_length`` is
# never passed: over interior ``-1`` ids it reads memory before the keys.
_KPOOL_SCORE_RECOMPUTE_TOPK_ALIGNMENT = 128
# Top-k block of the sparse indexer backward; the pool slots are padded to a multiple of it.
_KPOOL_INDEXER_BACKWARD_BLOCK_I = 128


def kpool_sparse_indexer_loss_decline_reason(
    query: Tensor, key: Tensor, v_channels: int, deterministic: bool = False
) -> Optional[str]:
    """Why the cuDNN KPool indexer loss cannot run for this forward, or None when it can.

    Host facts only, checked before selection: the installed cuDNN frontend (at least
    ``_KPOOL_SPARSE_LOSS_MIN_FE_VERSION``), its DSA namespace, and whether the fused sparse
    attention, whose LSE the teacher reads, accepts ``query`` ``[sq, b, np, hn]`` and the
    absorbed latent ``key`` ``[skv, b, 1, hn]`` with ``v_channels`` latent value channels.
    """
    if not _cudnn_frontend_at_least(_KPOOL_SPARSE_LOSS_MIN_FE_VERSION):
        installed = _cudnn_frontend_version()
        version = "of unknown version" if installed is None else "%d.%d" % installed
        return (
            f"cuDNN frontend {version} is older than "
            f"{'%d.%d' % _KPOOL_SPARSE_LOSS_MIN_FE_VERSION}: before cudnn-frontend #1225 "
            "(1.31) its SM100 sparse attention score recompute returns wrong targets without "
            "raising"
        )
    try:
        _ensure_dsa_namespace()
    except ImportError as exc:
        return f"the cuDNN frontend DSA namespace is unavailable ({exc})"
    reason = _fused_absorbed_sparse_attention_decline_reason(
        query, key, v_channels, deterministic=deterministic
    )
    if reason is not None:
        return f"the fused sparse attention, whose LSE the teacher reads, declines: {reason}"
    return None


@torch.no_grad()
def run_kpool_attention_token_target(
    query: Tensor, key: Tensor, lse: Tensor, token_topk: Tensor, softmax_scale: float
) -> Tensor:
    """Main-attention mass of each attended KPool token slot, from FE score recompute.

    Args:
        query: Absorbed main-attention query ``[sq, b, np, hn]`` (read detached).
        key: Absorbed latent key ``[skv, b, 1, hn]`` (read detached).
        lse: FP32 ``[sq, b, np]`` natural-log LSE that the fused sparse attention returned
            (``return_lse=True``) for exactly the ids of ``token_topk``.
        token_topk: ``[b, sq, width]`` local key ids the attention attended, ``-1`` for unused
            slots: the selector's own layout, pool slots then the query-local tail.
        softmax_scale: The main attention's softmax scale.

    FE ``sparse_attn_score_recompute`` computes ``S_j = sum_h exp(softmax_scale * query_h .
    key_j - lse_h)`` over the slots passed and L1-normalizes each row. With each head's own
    LSE over these same ids, ``sum_j S_j`` is the local head count, so the result is the
    head-summed attention probability of each slot divided by that count: a per-row constant
    that the caller's pool normalization and tail-mass ratio cancel. The ids keep the
    selector's layout, interior ``-1`` included, padded with ``-1`` to a multiple of
    ``_KPOOL_SCORE_RECOMPUTE_TOPK_ALIGNMENT`` and passed without ``topk_length``.

    Returns:
        FP32 ``[b, sq, width]``, zero at ``-1`` slots.
    """
    if query.ndim != 4 or key.ndim != 4 or key.size(2) != 1 or token_topk.ndim != 3:
        raise ValueError(
            "KPool score recompute expects query [sq, b, np, hn], key [skv, b, 1, hn] and "
            f"token ids [b, sq, width], got {tuple(query.shape)}, {tuple(key.shape)} and "
            f"{tuple(token_topk.shape)}."
        )
    sq, batch, heads, _dim = query.shape
    if tuple(lse.shape) != (sq, batch, heads) or tuple(token_topk.shape[:2]) != (batch, sq):
        raise ValueError(
            f"KPool score recompute expects lse [{sq}, {batch}, {heads}] and token ids "
            f"[{batch}, {sq}, width], got {tuple(lse.shape)} and {tuple(token_topk.shape)}."
        )
    width = token_topk.size(-1)
    valid = token_topk >= 0
    if sq == 0 or width == 0 or key.size(0) == 0:
        return torch.zeros((batch, sq, width), dtype=torch.float32, device=query.device)
    ids = token_topk.to(torch.int32)
    padded = round_up_to_nearest_multiple(width, _KPOOL_SCORE_RECOMPUTE_TOPK_ALIGNMENT)
    if padded != width:
        ids = torch.nn.functional.pad(ids, (0, padded - width), value=-1)
    target = _compute_attn_target(
        query.detach().permute(1, 0, 2, 3).contiguous(),
        key.detach().squeeze(2).permute(1, 0, 2).contiguous(),
        # A private copy: the attention's backward reads the LSE it returned.
        lse.detach().permute(1, 0, 2).clone(memory_format=torch.contiguous_format),
        ids.contiguous(),
        None,
        softmax_scale,
        qhead_per_kv_head=heads,
    )
    target = target[..., :width].float()
    return torch.where(valid, target, torch.zeros_like(target))


def _kpool_sparse_indexer_loss_and_grads(
    *,
    q: Tensor,
    weights: Tensor,
    k_pooled: Tensor,
    pool_ids: Tensor,
    pool_scores: Tensor,
    target: Tensor,
    row_mask: Tensor,
    row_count: Union[float, Tensor],
    loss_coeff: float,
    hf_scoring: bool,
    deterministic: bool,
) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    """The KPool sparse KL and its ``q``, ``weights`` and ``k_pooled`` gradients.

    See :class:`KPoolSparseIndexerLossFromScoresFunc` for the arguments. The loss is computed
    in PyTorch from the selector's pool scores; the gradients come from FE
    ``indexer_backward_wrapper`` on the pooled keys, whose score is
    ``I = sum_h w_h * relu(sm_scale * q_h . k)``. Under HF scoring ``weights`` carries
    ``heads**-0.5``, so the kernel gets ``w = weights * heads**0.5`` (the BF16 projection,
    exact after the cast) and ``sm_scale = (heads * head_dim)**-0.5``, and its ``d_weights``
    is multiplied by ``heads**0.5``. Under legacy scoring both scales are already in
    ``weights``: ``sm_scale = 1``. Slots outside the loss (``-1`` ids and rows outside
    ``row_mask``) reach the kernel as ``-1`` with zero target and probability, so they get
    exactly zero gradient.
    """
    sq, batch, heads, head_dim = q.shape
    num_pools = k_pooled.size(0)
    budget = pool_ids.size(-1)
    if q.dtype != torch.bfloat16 or k_pooled.dtype != torch.bfloat16:
        raise ValueError(
            "The cuDNN KPool indexer loss needs BF16 q and pooled keys, got "
            f"{q.dtype} and {k_pooled.dtype}."
        )
    if (
        tuple(weights.shape) != (sq, batch, heads)
        or tuple(k_pooled.shape[1:]) != (batch, head_dim)
        or tuple(pool_ids.shape[:2]) != (batch, sq)
        or pool_scores.shape != pool_ids.shape
        or target.shape != pool_ids.shape
        or tuple(row_mask.shape) != (batch, sq)
    ):
        raise ValueError(
            "The cuDNN KPool indexer loss got inconsistent shapes: q "
            f"{tuple(q.shape)}, weights {tuple(weights.shape)}, k_pooled "
            f"{tuple(k_pooled.shape)}, pool_ids {tuple(pool_ids.shape)}, pool_scores "
            f"{tuple(pool_scores.shape)}, target {tuple(target.shape)}, row_mask "
            f"{tuple(row_mask.shape)}."
        )
    device = q.device
    valid = pool_ids >= 0
    row_mask = row_mask.to(dtype=torch.bool, device=device)
    log_probs = dsa_masking.masked_log_softmax(pool_scores.float(), valid)
    kl_per_row = dsa_indexer_loss.indexer_kl_per_row(target.float(), log_probs, valid)
    kl_sum = kl_per_row.masked_fill(~row_mask, 0.0).sum()
    if isinstance(row_count, Tensor):
        row_count = row_count.detach().to(dtype=torch.float32, device=device)
    loss = kl_sum / row_count * loss_coeff

    grad_q = torch.zeros_like(q)
    grad_weights = torch.zeros_like(weights)
    grad_k = torch.zeros_like(k_pooled)
    if sq == 0 or batch == 0 or budget == 0 or num_pools == 0:
        return loss, grad_q, grad_weights, grad_k

    slot_mask = valid & row_mask.unsqueeze(-1)
    predict = log_probs.exp().masked_fill(~slot_mask, 0.0)
    # As the token loss: the FE score-gradient stage gates the KL gradient on a positive
    # probability, so keep selected probabilities at least FP32 tiny.
    index_score = predict.clamp_min(_CLIP_PROB_MIN).masked_fill(~slot_mask, 0.0)
    attn_score = target.float().masked_fill(~slot_mask, 0.0)
    # Global ids over the flattened (batch, pool) keys, as _call_sparse_indexer_backward passes.
    batch_offsets = torch.arange(batch, device=device, dtype=torch.int64).view(batch, 1, 1)
    flat_ids = torch.where(slot_mask, pool_ids.to(torch.int64) + batch_offsets * num_pools, -1).to(
        torch.int32
    )
    head_scale = heads**0.5 if hf_scoring else 1.0
    sm_scale = (heads * head_dim) ** -0.5 if hf_scoring else 1.0
    w_bsh = (weights.float() * head_scale if hf_scoring else weights).to(torch.bfloat16)
    q_bshd, w_bsh, actual_heads = _pad_indexer_heads_for_backward(
        q.permute(1, 0, 2, 3).contiguous(), w_bsh.permute(1, 0, 2).contiguous()
    )
    attn_score, index_score, flat_ids = _pad_sparse_backward_topk(
        attn_score, index_score, flat_ids, _KPOOL_INDEXER_BACKWARD_BLOCK_I
    )
    # The kernel scales by grad_loss * loss_coeff / (batch * sq); the loss divides by row_count.
    unit_grad_loss = torch.ones((), dtype=torch.float32, device=device) / row_count
    grad_q_bshd, grad_w_bsh, grad_k_bsd = _run_sparse_indexer_backward(
        q_bshd,
        w_bsh,
        k_pooled.permute(1, 0, 2).contiguous(),
        attn_score.contiguous(),
        index_score.contiguous(),
        flat_ids.contiguous(),
        loss_coeff=loss_coeff * batch * sq,
        grad_loss=unit_grad_loss,
        block_i=_KPOOL_INDEXER_BACKWARD_BLOCK_I,
        deterministic=deterministic,
        sm_scale=sm_scale,
    )
    grad_q_bshd, grad_w_bsh = _slice_indexer_backward_head_grads(
        grad_q_bshd, grad_w_bsh, actual_heads
    )
    grad_q = grad_q_bshd.permute(1, 0, 2, 3).to(q.dtype).contiguous()
    grad_weights = (grad_w_bsh.float() * head_scale).permute(1, 0, 2).to(weights.dtype)
    grad_k = grad_k_bsd.permute(1, 0, 2).to(k_pooled.dtype).contiguous()
    return loss, grad_q, grad_weights.contiguous(), grad_k


class KPoolSparseIndexerLossFromScoresFunc(torch.autograd.Function):
    """Sparse pool-level KL of a trainable KPool indexer, on cuDNN frontend kernels.

    The ``SparseIndexerLossFromTopKFunc`` pattern: the forward computes the loss and, eagerly,
    the gradients of ``q``, ``weights`` and ``k_pooled``; the backward returns them times the
    incoming loss gradient, so autograd continues from ``k_pooled`` through the pool
    compression and the CP gather of the pooled keys.
    """

    @staticmethod
    def forward(
        ctx,
        q: Tensor,
        weights: Tensor,
        k_pooled: Tensor,
        pool_ids: Tensor,
        pool_scores: Tensor,
        target: Tensor,
        row_mask: Tensor,
        row_count: Union[float, Tensor],
        loss_coeff: float,
        hf_scoring: bool,
        deterministic: bool = False,
    ) -> Tensor:
        """Compute the loss and save its precomputed gradients.

        Args:
            q: BF16 indexer query ``[sq, b, heads, head_dim]`` as the selector scored it
                (after any rotation).
            weights: Indexer head weights ``[sq, b, heads]`` (FP32 carrying ``heads**-0.5``
                under HF scoring, BF16 carrying every scale under legacy scoring).
            k_pooled: BF16 pooled keys ``[pools, b, head_dim]`` as the selector scored them.
            pool_ids: Selected pool ids ``[b, sq, slots]``, ``-1`` for unused slots.
            pool_scores: The selector's FP32 score of each selected pool, aligned with
                ``pool_ids``: the student logits.
            target: Teacher ``[b, sq, slots]``, L1-normalized over the valid slots of rows
                with pool mass, zero elsewhere.
            row_mask: Rows that count ``[b, sq]`` (bool).
            row_count: Divisor of the summed KL (Python number or 0-dim tensor).
            loss_coeff: Indexer loss coefficient.
            hf_scoring: Whether the indexer uses HF KPool scoring.
            deterministic: Accumulate the pooled-key gradient without atomics.

        Returns:
            ``loss_coeff * sum_rows(row_mask * KL(target || softmax(pool_scores))) / row_count``,
            a 0-dim FP32 tensor.
        """
        loss, grad_q, grad_weights, grad_k = _kpool_sparse_indexer_loss_and_grads(
            q=q,
            weights=weights,
            k_pooled=k_pooled,
            pool_ids=pool_ids,
            pool_scores=pool_scores,
            target=target,
            row_mask=row_mask,
            row_count=row_count,
            loss_coeff=loss_coeff,
            hf_scoring=hf_scoring,
            deterministic=deterministic,
        )
        ctx.save_for_backward(grad_q, grad_weights, grad_k)
        ctx.num_inputs = len(ctx.needs_input_grad)
        return loss

    @staticmethod
    def backward(ctx, grad_loss):
        """Scale the saved gradients by the incoming loss gradient."""
        grad_q, grad_weights, grad_k = ctx.saved_tensors
        if grad_loss is None:
            gradients = (None, None, None)
        else:
            gradients = (grad_q * grad_loss, grad_weights * grad_loss, grad_k * grad_loss)
        # Grads: q, weights, k_pooled, then None for pool_ids, pool_scores, target, row_mask,
        #   row_count, loss_coeff, hf_scoring, deterministic.
        return (gradients + (None,) * 8)[: ctx.num_inputs]


def run_kpool_sparse_indexer_loss(
    q: Tensor,
    weights: Tensor,
    k_pooled: Tensor,
    pool_ids: Tensor,
    pool_scores: Tensor,
    target: Tensor,
    row_mask: Tensor,
    row_count: Union[float, Tensor],
    loss_coeff: float,
    hf_scoring: bool,
    use_relu: bool = True,
    deterministic: bool = False,
) -> Tensor:
    """The trainable KPool indexer loss on cuDNN frontend kernels, graph-connected to ``q``,
    ``weights`` and ``k_pooled``; see :class:`KPoolSparseIndexerLossFromScoresFunc`.

    Raises instead of declining: the caller chose this path for the forward.
    """
    if not use_relu:
        raise ValueError("The cuDNN KPool indexer loss scores with ReLU only.")
    _ensure_dsa_namespace()
    return KPoolSparseIndexerLossFromScoresFunc.apply(
        q,
        weights,
        k_pooled,
        pool_ids,
        pool_scores,
        target,
        row_mask,
        row_count,
        loss_coeff,
        hf_scoring,
        bool(deterministic or torch.are_deterministic_algorithms_enabled()),
    )


class FusedSparseAttentionFunc(torch.autograd.Function):
    """Fused sparse attention with provided top-k indices for DSA index sharing.

    Differentiable w.r.t. ``query`` and ``kv_full``. With ``return_lse=True`` the forward
    also returns the attention LSE, which is not differentiable; see
    :func:`run_fused_absorbed_sparse_attention` for its layout.
    """

    @staticmethod
    def forward(
        ctx,
        query: Tensor,
        kv_full: Tensor,
        topk_indices: Tensor,
        softmax_scale: float,
        d_v: int,
        topk_length: Optional[Tensor],
        all_topk_rows_nonempty: bool,
        deterministic: bool,
        return_lse: bool = False,
        r2_kv: Optional[PackedR2KV] = None,
        loop_v_weight: Optional[Tensor] = None,
        kv_rebuild: Optional[PackedKVRebuild] = None,
    ) -> Union[Tensor, Tuple[Tensor, Tensor]]:
        """Run fused sparse attention for precomputed top-k metadata."""
        if kv_rebuild is not None and r2_kv is not None:
            raise RuntimeError("A KV visit cannot own two reconstruction paths")
        sq, b, num_heads, d = query.shape
        skv = kv_full.shape[0]
        out_flat, lse, q_flat, kv_flat, attn_sink, global_idxs, topk_length_flat = (
            _run_sparse_attention_forward(
                query, kv_full, topk_indices, softmax_scale, d_v, topk_length=topk_length
            )
        )
        if not all_topk_rows_nonempty:
            # The dummy may reference any in-range global KV row: backward forces
            # dO=0 and LSE=+inf, so this tile contributes no gradient across batches.
            global_idxs[:, 0].masked_fill_(topk_length_flat <= 0, 0)

        # kv_flat aliases the entire concatenation. Keep kv_full as the sole gradient
        # edge but never hand that storage to saved-tensor hooks on a rebuilt visit.
        ctx.r2_cp_group = None if r2_kv is None else r2_kv.cp_group
        ctx.kv_rebuild = kv_rebuild
        if kv_rebuild is not None:
            saved_kv = ()
        else:
            saved_kv = (kv_flat,) if r2_kv is None else r2_kv.resident_tensors()
        ctx.project_inside = loop_v_weight is not None
        if ctx.project_inside:
            saved_kv = (*saved_kv, loop_v_weight)
        ctx.save_for_backward(q_flat, *saved_kv, attn_sink, global_idxs, out_flat, lse)
        ctx.softmax_scale = softmax_scale
        ctx.topk_length = topk_length_flat
        ctx.sq = sq
        ctx.b = b
        ctx.num_heads = num_heads
        ctx.d = d
        ctx.skv = skv
        ctx.all_topk_rows_nonempty = all_topk_rows_nonempty
        ctx.deterministic = deterministic
        # Direct ``apply`` callers may omit the optional trailing arguments.
        ctx.num_inputs = len(ctx.needs_input_grad)

        if ctx.project_inside:
            # Same token-major BMM as head_batched_matmul. Placing its backward
            # here gives attention sole ownership of the latent dO allocation.
            projected = _token_major_bmm(
                out_flat, loop_v_weight.transpose(1, 2), loop_v_weight.size(1)
            )
            output = projected.view(sq, b, num_heads, loop_v_weight.size(1))
        else:
            output = out_flat.reshape(sq, b, num_heads, d_v)
        if not return_lse:
            return output
        # ``lse`` is ``(sq * b, num_heads)`` with flattened row ``s * b + b_idx``, as
        # ``q_flat``. The view shares the saved tensor's version counter, so an in-place
        # change by the caller fails backward's saved-tensor check instead of changing dQ/dKV.
        lse_sbh = lse.view(sq, b, num_heads)
        ctx.mark_non_differentiable(lse_sbh)
        # Only ``output`` carries a gradient; do not allocate a zero gradient for the LSE.
        ctx.set_materialize_grads(False)
        return output, lse_sbh

    @staticmethod
    def backward(ctx, grad_output, *_unused_grad_lse):
        """Run sparse attention backward for saved cuDNN graph inputs.

        The LSE output of ``return_lse=True`` is non-differentiable, so its incoming
        gradient (``None``) is ignored.
        """
        if grad_output is None:
            if ctx.kv_rebuild is not None:
                raise RuntimeError("Missing gradient for a live KV visit")
            # With ``return_lse=True`` gradients are not materialized, so an undefined output
            # gradient arrives as None: no gradient flows to Q or KV.
            return (None,) * ctx.num_inputs
        q_flat, *saved_kv, attn_sink, global_idxs, out_flat, lse = ctx.saved_tensors
        grad_v_weight = None
        if ctx.project_inside:
            weight = saved_kv.pop()
            dy = grad_output.reshape(ctx.sq * ctx.b, ctx.num_heads, weight.size(1))
            if dy.stride(-1) != 1:
                dy = dy.contiguous()
            # Match _HeadBatchedMatmul.backward exactly, including dW's reduction
            # order. Only the fresh dO is sanitized. The incoming dy is untouched.
            grad_output = _token_major_bmm(dy, weight, weight.size(2))
            if ctx.needs_input_grad[10]:
                grad_v_weight = torch.bmm(out_flat.permute(1, 2, 0), dy.transpose(0, 1)).transpose(
                    1, 2
                )
        if ctx.kv_rebuild is not None:
            kv_flat = _consume_packed_kv(ctx, q_flat)
        elif ctx.r2_cp_group is None:
            (kv_flat,) = saved_kv
        else:
            kv_flat = PackedR2KV(*saved_kv, ctx.r2_cp_group).rebuild_flat()

        sq, b, num_heads, d = ctx.sq, ctx.b, ctx.num_heads, ctx.d
        skv = ctx.skv
        grad_query, grad_kv_full = _run_sparse_attention_backward(
            q_flat=q_flat,
            kv_flat=kv_flat,
            attn_sink=attn_sink,
            global_idxs=global_idxs,
            out_flat=out_flat,
            lse=lse,
            topk_length=ctx.topk_length,
            softmax_scale=ctx.softmax_scale,
            sq=sq,
            b=b,
            num_heads=num_heads,
            d=d,
            skv=skv,
            grad_output=grad_output,
            all_topk_rows_nonempty=ctx.all_topk_rows_nonempty,
            deterministic=ctx.deterministic,
            **({"private_value_grad": True} if ctx.project_inside else {}),
        )

        if ctx.project_inside:
            # V is argument 10 even when the optional provider follows it.
            grads = [grad_query, grad_kv_full] + [None] * (ctx.num_inputs - 2)
            grads[10] = grad_v_weight
            return tuple(grads)
        # The original concatenation and CP gathers distribute dKV exactly once.
        return (grad_query, grad_kv_full) + (None,) * (ctx.num_inputs - 2)


def _fused_absorbed_sparse_attention_decline_reason(
    query: Tensor, key: Tensor, v_channels: int, *, deterministic: bool = False
) -> Optional[str]:
    """Why :func:`run_fused_absorbed_sparse_attention` declines this query and key, or None.

    The checks that do not depend on the top-k ids, so a caller can learn before selecting
    whether the fused sparse attention (and its LSE) will run.
    """
    if query.ndim != 4 or key.ndim != 4:
        return "expected query [sq, b, np, hn] and key [skv, b, 1, hn]"
    # Empty KV cannot provide a valid fixed-shape backward safe tile.
    if key.size(0) == 0 or key.size(2) != 1 or v_channels <= 0:
        return "the key is empty, has more than one head, or there are no latent value channels"
    if key.size(1) != query.size(1) or key.size(3) != query.size(3):
        return "the query and key batch or channel counts differ"
    if not _supports_flash_mla_value_layout(key.size(-1), v_channels):
        return (
            f"FlashMLA needs {_FLASH_MLA_REQUIRED_VALUE_DIM} latent value channels in a key at "
            f"least that wide, got {v_channels} in {key.size(-1)}"
        )
    if not _flash_mla_supports_head_count(query):
        return f"FlashMLA does not support {query.size(2)} local query heads"
    if deterministic and not _supports_deterministic_sparse_attention_backward(query):
        return "no deterministic sparse attention backward supports this device and head count"
    return None


def fused_absorbed_sparse_attention_decline_reason(
    query: Tensor, key: Tensor, v_channels: int, deterministic: bool = False
) -> Optional[str]:
    """Why :func:`run_fused_absorbed_sparse_attention` would decline this query and key.

    None when it runs, and so returns the LSE that ``return_lse=True`` asks for. Host facts
    only: tensor metadata, never data.
    """
    return _fused_absorbed_sparse_attention_decline_reason(
        query, key, v_channels, deterministic=deterministic
    )


def run_fused_absorbed_sparse_attention(
    query: Tensor,
    key: Tensor,
    topk_indices: Tensor,
    softmax_scale: float,
    v_channels: int,
    topk_length: Optional[Tensor] = None,
    all_topk_rows_nonempty: bool = False,
    deterministic: bool = False,
    return_lse: bool = False,
    r2_kv: Optional[PackedR2KV] = None,
    loop_v_weight: Optional[Tensor] = None,
    kv_rebuild: Optional[PackedKVRebuild] = None,
) -> Optional[Union[Tensor, Tuple[Tensor, Tensor]]]:
    """Run cuDNN/FlashMLA sparse attention using externally supplied top-k indices.

    Args:
        query: ``[sq, b, np, hn]`` absorbed attention query.
        key: ``[skv, b, 1, hn]`` absorbed latent key; its first ``v_channels`` channels are
            the latent value.
        topk_indices: ``[b, sq, topk]`` local key ids of each query row, ``-1`` for unused
            slots.
        topk_length: optional ``[b, sq]`` count of leading slots to attend; without it the
            ids are compacted and ``-1`` slots dropped.
        return_lse: also return the attention log-sum-exp (see Returns).
        r2_kv: optional local components to rebuild the combined key in backward.
        kv_rebuild: single-use live-range descriptor for the original CP key.
        loop_v_weight: optional Loop V projection. When supplied, return projected
            channels instead of latent channels and mask the private dO in backward.

    Returns:
        None when this kernel does not support the shapes or layout (the caller falls back).
        Otherwise the latent output ``[sq, b, np, v_channels]``, or with ``return_lse=True``
        the tuple ``(output, lse)``:

        * ``lse`` is FP32 ``[sq, b, np]``: axis 0 the query row, axis 1 the batch, axis 2
          the local attention head, the order of ``query``'s first three axes.
        * ``lse[s, b, h] = log(sum_j exp(softmax_scale * query[s, b, h, :] . key[j, b, 0, :]))``
          in the natural log, over the keys ``j`` that row ``s`` attends. It is the LSE that
          FlashMLA's forward returns and that the sparse attention backward and the cuDNN
          frontend's sparse score recompute read. A row that attends no key has ``+inf``.
        * It is not differentiable: backward ignores it. It is the tensor the backward
          reads, so callers must not modify it in place.
    """
    if query.ndim != 4 or key.ndim != 4 or topk_indices.ndim != 3:
        return None
    # A zero-width top-k cannot provide a valid fixed-shape backward safe tile.
    if topk_indices.size(2) == 0:
        return None
    if query.size(0) != topk_indices.size(1) or query.size(1) != topk_indices.size(0):
        return None
    if _fused_absorbed_sparse_attention_decline_reason(
        query, key, v_channels, deterministic=deterministic
    ):
        return None

    kv_full = key.squeeze(2).contiguous()
    extra = (r2_kv,) if r2_kv is not None else ()
    if loop_v_weight is not None:
        extra = (r2_kv, loop_v_weight)
    if kv_rebuild is not None:
        extra = (r2_kv, loop_v_weight, kv_rebuild)
    return FusedSparseAttentionFunc.apply(
        query,
        kv_full,
        topk_indices,
        softmax_scale,
        v_channels,
        topk_length,
        all_topk_rows_nonempty,
        deterministic,
        return_lse,
        *extra,
    )


def fused_indexer_sparse_attn(
    query: Tensor,
    kv_full: Tensor,
    q_indexer: Tensor,
    k_indexer: Tensor,
    weights: Tensor,
    indexer_topk: int,
    softmax_scale: float,
    loss_coeff: float = 0.0,
    sparse_loss: bool = False,
    calculate_per_token_loss: bool = False,
    d_v: int = 0,
    varlen_starts: Optional[Tensor] = None,
    varlen_ends: Optional[Tensor] = None,
    key_positions: Optional[Tensor] = None,
    query_valid_rows: Optional[Tensor] = None,
    use_local_indexer_varlen: bool = False,
    single_packed_thd_sequence: bool = False,
    local_packed_cp_rank: int = 0,
    local_packed_cp_query_start: int = 0,
    local_packed_cp_query_len: Optional[int] = None,
    packed_cu_seqlens_q: Optional[Tensor] = None,
    packed_cu_seqlens_k: Optional[Tensor] = None,
    packed_max_seqlen_q: Optional[int] = None,
    packed_max_seqlen_k: Optional[int] = None,
    packed_cp_size: int = 1,
    tp_group=None,
    scorer_options: Optional[IndexerScorerOptions] = None,
    sbhd_cp_zigzag: bool = False,
    kv_rebuild: Optional[PackedKVRebuild] = None,
) -> Tuple[Tensor, Tensor]:
    """Fused DSv3.2 indexer, sparse attention, and optional indexer loss.

    Args:
        query: ``(sq, b, np, d)`` bf16 SBHD attention query.
        kv_full: ``(skv, b, d)`` bf16 SBD compressed KV.
        q_indexer: ``(sq, b, idx_nh, idx_hd)`` bf16 indexer query.
        k_indexer: ``(skv, b, idx_hd)`` bf16 indexer key.
        weights: ``(sq, b, idx_nh)`` bf16 indexer weights.
        indexer_topk: number of top-K compressed positions to select.
        softmax_scale: attention ``Q @ K^T`` scale.
        loss_coeff: coefficient scaling the KL divergence loss.
        sparse_loss: whether to compute KL only over selected top-K positions.
        calculate_per_token_loss: whether to report a raw local KL sum.
        d_v: number of value channels returned by FlashMLA.

    Returns:
        ``(output, indexer_loss)`` where ``output`` is ``(sq, b, np * d_v)``
        bf16 and ``indexer_loss`` is a scalar f32.
    """
    if not torch.is_grad_enabled():
        loss_coeff = 0.0
    return FusedIndexerSparseAttnFunc.apply(
        query,
        kv_full,
        q_indexer,
        k_indexer,
        weights,
        indexer_topk,
        softmax_scale,
        loss_coeff,
        sparse_loss,
        calculate_per_token_loss,
        d_v,
        varlen_starts,
        varlen_ends,
        key_positions,
        query_valid_rows,
        use_local_indexer_varlen,
        single_packed_thd_sequence,
        local_packed_cp_rank,
        local_packed_cp_query_start,
        local_packed_cp_query_len,
        packed_cu_seqlens_q,
        packed_cu_seqlens_k,
        packed_max_seqlen_q,
        packed_max_seqlen_k,
        packed_cp_size,
        tp_group,
        scorer_options,
        sbhd_cp_zigzag,
        *((kv_rebuild,) if kv_rebuild is not None else ()),
    )


__all__ = [
    "fused_absorbed_sparse_attention_decline_reason",
    "fused_indexer_sparse_attn",
    "run_fused_absorbed_sparse_attention",
    "run_fused_dsa_attention",
    "run_fused_qk_topk",
    "run_fused_qk_topk_with_loss",
    "run_fused_qk_topk_with_scores",
    "run_sparse_indexer_loss_from_topk",
]
