# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Source https://github.com/inclusionAI/megatron-lm/commit/ff74d2a351b1ba02b7144eea28ce92e48d26d5fb
# BSD-3-Clause, see LICENSE.

"""GLM5Next-compatible KPool math and optional packed SM100 kernels."""

import importlib.util
from typing import Optional

import torch

from .. import dsa_masking
from ..dsa import _KPOOL_SCORE_CHUNK_BYTES, _pool_validity_from_token_mask
from .layout import packed_kpool_score_ranges


def _kpool_scale_relu(scores: torch.Tensor, scale: float) -> torch.Tensor:
    return torch.relu(scores * scale)


# Fuse the two passes over the FP32 score tile while keeping both matmuls unchanged.
_compiled_kpool_scale_relu = torch.compile(_kpool_scale_relu, fullgraph=True, dynamic=True)


def _can_tile_kpool_scores(q, k_pooled, weights, mask):
    # On SM100 the reference uses TF32 QK and a serial FP32 GEMV for this
    # 64K/pool-4 score geometry. cuBLAS can change reduction order for smaller
    # matrices, including enough to change near-tied top-k IDs.
    return (
        q.is_cuda
        and mask is None
        and q.shape[1:] == (1, 32, 128)
        and k_pooled.shape[1:] == (1, 128)
        and q.dtype == k_pooled.dtype == torch.bfloat16
        and weights.dtype in (torch.bfloat16, torch.float32)
        and q.stride(-1) == k_pooled.stride(-1) == 1
        and torch.backends.cuda.matmul.allow_tf32
        and importlib.util.find_spec("triton") is not None
        and k_pooled.size(0) == 16384
        and q.size(0) >= 1024
        and q.size(0) % 1024 == 0
        and torch.cuda.get_device_capability(q.device) == (10, 0)
    )


def compute_scores(q: torch.Tensor, k_pooled: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """HF GLM5Next FP32 score scaling, ReLU and matrix-product head reduction.

    ``weights`` contains only the head-count scale, not the QK head-dimension
    scale. Preserve the pinned HF operation ordering rather than moving that
    scale through ReLU or replacing the head-reduction GEMM with mul/sum.
    """
    with torch.autocast(device_type=q.device.type, enabled=False):
        queries = q.permute(1, 0, 2, 3).float()  # [batch, query, heads, dim]
        keys = k_pooled.permute(1, 2, 0).float().unsqueeze(1)
        scores = torch.matmul(queries, keys)
        scale_relu = (
            _compiled_kpool_scale_relu
            if scores.is_cuda and not scores.requires_grad
            else _kpool_scale_relu
        )
        scores = scale_relu(scores, q.size(-1) ** -0.5)
        head_weights = weights.permute(1, 0, 2).float().unsqueeze(-2)
        return torch.matmul(head_weights, scores).squeeze(-2)


@torch.no_grad()
def select_chunks(
    q: torch.Tensor,
    k_pooled: torch.Tensor,
    weights: torch.Tensor,
    index_topk: int,
    pool_size: int,
    pool_exists: Optional[torch.Tensor],
    mask: Optional[torch.Tensor],
    varlen_starts: Optional[torch.Tensor],
    varlen_ends: Optional[torch.Tensor],
    key_positions: Optional[torch.Tensor],
    pool_token_base: torch.Tensor,
    sk: int,
    use_relu: bool,
) -> torch.Tensor:
    """Compute KPool scores and selection in query chunks.

    KPool selection is discrete and runs under ``no_grad``. Only the fixed-width pool IDs
    are retained, not the full ``[batch, query, pool]`` score tensor.
    """
    if not use_relu:
        raise ValueError("HF KPool scoring requires ReLU.")
    sq, batch, n_heads, _ = q.shape
    num_pools = k_pooled.size(0)
    budget = index_topk // pool_size
    pool_topk = torch.full((batch, sq, budget), -1, dtype=torch.int64, device=q.device)
    if sq == 0 or budget == 0 or num_pools == 0:
        return pool_topk

    bytes_per_token = batch * n_heads * num_pools * 4
    chunk_size = min(sq, max(1, _KPOOL_SCORE_CHUNK_BYTES // max(1, bytes_per_token)))
    select_k = min(budget, num_pools)
    tiled = _can_tile_kpool_scores(q, k_pooled, weights, mask)
    if tiled:
        from .ops.kpool_scores import pooled_scores

        if varlen_starts is not None:
            assert varlen_ends is not None and key_positions is not None
            varlen_starts = varlen_starts.contiguous()
            varlen_ends = varlen_ends.contiguous()
            key_positions = key_positions.contiguous()
        if pool_exists is not None:
            pool_exists = pool_exists.contiguous()
    pool_exists_mask = pool_exists.view(1, 1, -1) if pool_exists is not None else None

    for start in range(0, sq, chunk_size):
        end = min(start + chunk_size, sq)
        if tiled:
            score_chunk = pooled_scores(
                q[start:end],
                k_pooled,
                weights[start:end],
                None if varlen_starts is None else varlen_starts[start:end],
                None if varlen_ends is None else varlen_ends[start:end],
                key_positions,
                pool_exists,
            )
        else:
            score_chunk = compute_scores(q[start:end], k_pooled, weights[start:end])

        if not tiled and varlen_starts is not None:
            assert varlen_ends is not None
            valid = dsa_masking.build_valid_mask_from_starts_ends(
                varlen_starts[start:end], varlen_ends[start:end], key_positions
            )
            score_chunk.masked_fill_(~valid.unsqueeze(0), float('-inf'))
        elif mask is not None:
            mask_chunk = mask[start:end] if mask.ndim == 2 else mask[:, start:end]
            pool_valid = _pool_validity_from_token_mask(mask_chunk, pool_token_base, pool_size, sk)
            score_chunk.masked_fill_(~pool_valid, float('-inf'))
        if not tiled and pool_exists_mask is not None:
            score_chunk.masked_fill_(~pool_exists_mask, float('-inf'))

        topk_scores, topk_indices = score_chunk.topk(select_k, dim=-1)
        topk_indices.masked_fill_(topk_scores == float('-inf'), -1)
        pool_topk[:, start:end, :select_k] = topk_indices

    return pool_topk


def compress_keys(k, gate_score, ape, pool_size):
    """Round both probabilities and weighted keys in the incoming key dtype."""
    usable = k.size(0) // pool_size * pool_size
    keys = k[:usable].reshape(usable // pool_size, pool_size, *k.shape[1:])
    logits = ape.to(device=k.device, dtype=torch.float32)[None, :, None, :]
    if gate_score is not None:
        logits = logits + gate_score[:usable].reshape_as(keys).float()
    probabilities = torch.nan_to_num(logits.softmax(dim=1)).to(k.dtype)
    return (probabilities * keys).sum(dim=1)


def try_compress(k, gate_score, ape, pool_size, cu_seqlens_kv):
    """Fuse packed inference of discrete IDs only. Score outputs need autograd."""
    sk = k.size(0)
    fused_compression = (
        pool_size == 4
        and sk == 65536
        and k.is_cuda
        and k.shape[1:] == (1, 128)
        and k.dtype == torch.bfloat16
        and k.stride(-1) == 1
        and gate_score is not None
        and gate_score.shape == k.shape
        and gate_score.stride(-1) == 1
        and ape.shape == (4, 128)
        and ape.stride(-1) == 1
        and gate_score.dtype in (torch.bfloat16, torch.float32)
        and ape.dtype in (torch.bfloat16, torch.float32)
        and cu_seqlens_kv.ndim == 1
        and cu_seqlens_kv.is_contiguous()
        and cu_seqlens_kv.numel() <= 17
        and cu_seqlens_kv.dtype in (torch.int32, torch.int64)
        and k.device == gate_score.device == ape.device == cu_seqlens_kv.device
        and torch.cuda.get_device_capability(k.device) == (10, 0)
        and importlib.util.find_spec("triton") is not None
    )
    if fused_compression:
        from .ops.kpool_compress import compress_packed_keys

        return compress_packed_keys(k, gate_score, ape, cu_seqlens_kv)
    return None


def try_select(
    q,
    k_pooled,
    weights,
    index_topk,
    pool_size,
    always_select_tail,
    mask,
    v_starts,
    v_ends,
    k_pos,
    pool_exists,
    pool_token_base,
    packed_cp_layout,
):
    """Select and expand visible pools directly for the supported SM100 geometry."""
    if (
        always_select_tail
        and pool_size == 4
        and index_topk == 2048
        and v_starts is not None
        and v_starts.shape == v_ends.shape == (q.size(0),)
        and _can_tile_kpool_scores(q, k_pooled, weights, mask)
    ):
        from .ops.kpool_scores import pooled_topk_tokens

        ranges = ()
        if packed_cp_layout is not None:
            host_cu, cp_size, cp_rank = packed_cp_layout
            ranges = packed_kpool_score_ranges(
                host_cu, q.size(0), k_pooled.size(0) * 4, cp_size, cp_rank
            )
        return pooled_topk_tokens(
            q, k_pooled, weights, v_starts, v_ends, k_pos, pool_exists, pool_token_base, ranges
        )
    return None


def scale_weights(weights, heads):
    """Apply the head scale in FP32 and defer the QK scale to the score GEMM."""
    return weights.float() * (heads**-0.5)
