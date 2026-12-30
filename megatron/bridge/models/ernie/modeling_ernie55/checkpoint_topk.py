# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""D-layer selection lifetime for a single ERNIE training forward and its checkpoint replays."""

from copy import copy
from typing import Any

import torch
from torch import Tensor, nn

from megatron.core.transformer.experimental_attention_variant import dsa_cudnn_kernels as cudnn
from megatron.core.transformer.experimental_attention_variant.dsa_kernels import (
    resolve_dsa_indexer_topk_tie_break,
)

_SELECTIONS = "_ernie55_checkpoint_selections"


def prepare_checkpoint_topk(kwargs: dict[str, Any]) -> None:
    """Attach private replay state to this call's packed metadata.

    HybridStack closes over packed metadata in each checkpoint. The decoder and
    MTP layers share weights but have distinct attention modules. Key by module
    so each replay reads its own selection, including out-of-order backwards.
    Shallow copies retain device tensors, process groups and the prepared CP route.
    The caller can reuse the input metadata for another in-flight microbatch.
    """
    selections: dict[nn.Module, tuple[Tensor, Tensor, Tensor]] = {}
    copies = {}

    def bind(params):
        if params is None or params.qkv_format != "thd":
            return params
        if id(params) not in copies:
            local = copy(params)
            setattr(local, _SELECTIONS, selections)
            copies[id(params)] = local
        return copies[id(params)]

    if kwargs.get("packed_seq_params") is not None:
        kwargs["packed_seq_params"] = bind(kwargs["packed_seq_params"])
    batch = kwargs.get("cp_batch")
    if batch is not None:
        local_batch = copy(batch)
        local_batch.packed_seq_params_by_layout = {
            layout: bind(params) for layout, params in batch.packed_seq_params_by_layout.items()
        }
        kwargs["cp_batch"] = local_batch


def checkpoint_selections(params):
    """Return this forward's D-layer selections, if reuse was enabled."""
    return getattr(params, _SELECTIONS, None)


def select_for_checkpoint(
    config, q, k, weights, index_topk, starts, ends, *, packed_seq_params, cp_size, **layout
):
    """Run the native packed scorer once. Only attention consumes sorted key IDs."""
    cudnn._assert_supported_indexer_scoring(config.dsa_indexer_scoring_relu)
    cu_q, cu_k, max_q, max_k = cudnn._get_packed_thd_metadata(True, packed_seq_params)
    ids, lengths, scores = cudnn._indexer_topk_bshd(
        *cudnn._sbhd_to_bshd_indexer_inputs(q, k, weights),
        index_topk,
        varlen_starts=starts,
        varlen_ends=ends,
        key_positions=None,
        return_scores=False,
        return_topk_scores=True,
        packed_cu_seqlens_q=cu_q,
        packed_cu_seqlens_k=cu_k,
        packed_max_seqlen_q=max_q,
        packed_max_seqlen_k=max_k,
        packed_cp_size=cp_size,
        topk_tie_break=resolve_dsa_indexer_topk_tie_break(config.dsa_indexer_topk_tie_break),
        **layout,
    )
    if scores is None:
        raise RuntimeError("cuDNN did not return the selected indexer scores.")
    attention = cudnn._sort_valid_topk_indices_by_index(ids, lengths, k.size(0))
    return attention.int().contiguous(), (ids, lengths, scores)


class _IndexerLoss(torch.autograd.Function):
    """Apply the upstream scalar to cuDNN's precomputed gradients in the input precision."""

    @staticmethod
    def forward(ctx, q, k, weights, loss, dq, dk, dw):
        ctx.save_for_backward(dq, dk, dw)
        ctx.weights_dtype = weights.dtype
        return loss

    @staticmethod
    def backward(ctx, grad_loss):
        dq, dk, dw = ctx.saved_tensors
        dw = cudnn._scale_precomputed_grad_weights(dw, grad_loss, ctx.weights_dtype)
        return dq * grad_loss, dk * grad_loss, dw, None, None, None, None


def replay_checkpoint_topk(
    config,
    q,
    k,
    weights,
    index_topk,
    *,
    selection,
    query,
    key,
    softmax_scale,
    loss_coeff,
    tp_group,
    **_layout,
):
    """Reuse the loss slots, but compute the teacher and the VJP from the replay tensors."""
    ids, lengths, scores = selection
    if (
        ids.shape != (q.size(1), q.size(0), index_topk)
        or lengths.shape != ids.shape[:2]
        or scores.shape != ids.shape
        or ids.dtype != torch.int32
        or lengths.dtype != torch.int32
        or scores.dtype != torch.float32
        or any(t.device != q.device for t in selection)
    ):
        raise ValueError("Stored indexer selection is incompatible with its checkpoint replay.")

    if not cudnn._supports_flash_mla_value_layout(
        key.size(-1), config.kv_lora_rank
    ) or not cudnn._flash_mla_supports_head_count(query):
        raise ValueError("Unsupported FlashMLA value layout or head count for checkpoint replay.")

    with torch.no_grad():
        kv = key.squeeze(2).contiguous()
        query = query.contiguous()
        attention, attention_lengths = cudnn._prepare_attention_topk_indices(ids, kv.size(0))
        lse = cudnn._run_sparse_attention_forward(
            query, kv, attention, softmax_scale, config.kv_lora_rank, topk_length=attention_lengths
        )[1]
        q_idx, k_idx, w = cudnn._sbhd_to_bshd_indexer_inputs(q, k, weights)
        loss, dq, dk, dw = cudnn._compute_sparse_indexer_loss_and_grads(
            q_idx_bshd=q_idx,
            k_idx_bsd=k_idx,
            w_bsh=w,
            topk_indices_cmp=ids,
            topk_length_cmp=lengths,
            indexer_score_payload=scores,
            query=query,
            kv_full=kv,
            lse=lse,
            softmax_scale=softmax_scale,
            loss_coeff=loss_coeff,
            query_valid_rows=None,
            calculate_per_token_loss=config.calculate_per_token_loss,
            tp_group=tp_group,
        )
    return attention, _IndexerLoss.apply(q, k, weights, loss, dq, dk, dw)
