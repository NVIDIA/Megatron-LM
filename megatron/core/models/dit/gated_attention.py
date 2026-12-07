# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Packed modality-specific attention with scalar head gates and learnable sink logits."""

from copy import copy
from functools import partial

import torch
from torch import nn

from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.transformer.enums import AttnMaskType
from megatron.core.transformer.module import MegatronModule, mark_keep_in_fp32

from .grouped_layers import GroupedLinear, GroupedRMSNorm, apply_coordinate_rotary


class _ReplicatedSinkGradient(torch.autograd.Function):
    """Normalize TE's already CP-global sink gradient before native DP x CP reduction."""

    @staticmethod
    def forward(ctx, value, cp_size):
        """Pass sink tensor unchanged while recording CP world size."""
        ctx.cp_size = cp_size
        return value

    @staticmethod
    def backward(ctx, gradient):
        """Divide replicated sink gradient by CP world size."""
        return gradient / ctx.cp_size, None


def _normalize_sink_gradient(module, args, kwargs, *, cp_size):
    """Preserve forward sink logits while correcting TE a2a's replicated backward."""
    # TE a2a all-gathers d_softmax_offset to every CP rank. Other parameter
    # gradients remain partial across CP, so native FSDP reduces them together.
    # Attach to the forward tensor, not the Parameter: meta/FSDP may replace it.
    kwargs = dict(kwargs)
    kwargs["softmax_offset"] = _ReplicatedSinkGradient.apply(kwargs["softmax_offset"], cp_size)
    return args, kwargs


class _LocalSinkAttention(nn.Module):
    """Exact differentiable reference for local CPU execution; CUDA uses native TE."""

    def __init__(self, heads):
        super().__init__()
        self.softmax_offset = nn.Parameter(torch.zeros(heads, dtype=torch.float32))
        mark_keep_in_fp32(self.softmax_offset)

    def reset_parameters(self):
        """Initialize sink logits after materialization."""
        nn.init.zeros_(self.softmax_offset)
        mark_keep_in_fp32(self.softmax_offset)

    def forward(self, query, key, value, boundaries):
        """Attend independently inside each document, including a zero-valued sink."""
        outputs = []
        offsets = boundaries.tolist()
        for start, end in zip(offsets[:-1], offsets[1:]):
            q, k, v = (item[start:end].transpose(0, 1).float() for item in (query, key, value))
            if q.shape[0] != k.shape[0]:
                factor = q.shape[0] // k.shape[0]
                k, v = k.repeat_interleave(factor, 0), v.repeat_interleave(factor, 0)
            scores = (q @ k.transpose(-2, -1)) * (query.shape[-1] ** -0.5)
            sink = self.softmax_offset.float()[:, None, None].expand(-1, end - start, 1)
            probabilities = torch.cat((scores, sink), dim=-1).softmax(dim=-1)[..., :-1]
            outputs.append((probabilities @ v).transpose(0, 1).to(value.dtype))
        return torch.cat(outputs, dim=0)


class GatedGroupedAttention(MegatronModule):
    """Native TE packed attention with modality-specific QKV/projections and head gates."""

    def __init__(self, config, num_groups, pg_collection, layer_number):
        super().__init__(config)
        hidden, head_dim = config.hidden_size, config.kv_channels
        self.q_heads, self.kv_heads = config.num_attention_heads, config.num_query_groups
        self.head_dim = head_dim
        self.q_size, self.kv_size = self.q_heads * head_dim, self.kv_heads * head_dim
        self.pre_norm = GroupedRMSNorm(hidden, num_groups=num_groups, eps=config.layernorm_epsilon)
        self.linear_g = GroupedLinear(hidden, self.q_heads, num_groups, dtype=config.params_dtype)
        self.linear_qkv = GroupedLinear(
            hidden, self.q_size + 2 * self.kv_size, num_groups, dtype=config.params_dtype
        )
        self.linear_proj = GroupedLinear(self.q_size, hidden, num_groups, dtype=config.params_dtype)
        self.q_norm = GroupedRMSNorm(
            head_dim, num_groups=num_groups, eps=config.layernorm_epsilon, out_dtype=torch.float32
        )
        self.k_norm = GroupedRMSNorm(
            head_dim, num_groups=num_groups, eps=config.layernorm_epsilon, out_dtype=torch.float32
        )
        if config.transformer_impl == "transformer_engine":
            from megatron.core.extensions.transformer_engine import TEDotProductAttention

            attention_config = copy(config)
            attention_config.softmax_type = "learnable"
            self.core_attention = TEDotProductAttention(
                config=attention_config,
                layer_number=layer_number,
                attn_mask_type=AttnMaskType.no_mask,
                attention_type="self",
                attention_dropout=0.0,
                cp_comm_type="a2a",
                pg_collection=pg_collection,
            )
            self.core_attention.softmax_offset.data = (
                self.core_attention.softmax_offset.data.float()
            )
            mark_keep_in_fp32(self.core_attention.softmax_offset)
            if config.context_parallel_size > 1:
                self.core_attention.fused_attention.register_forward_pre_hook(
                    partial(_normalize_sink_gradient, cp_size=config.context_parallel_size),
                    with_kwargs=True,
                )
        else:
            if config.context_parallel_size != 1:
                raise ValueError("Context-parallel gated attention requires Transformer Engine")
            self.core_attention = _LocalSinkAttention(self.q_heads)

    def forward(self, hidden, token_tags, rotary, cu_seqlens, max_seqlen, cu_seqlens_padded=None):
        """Apply QK normalization, rotary coordinates, sink softmax and sigmoid head gates."""
        normalized = self.pre_norm(hidden, token_tags)
        gates = self.linear_g(normalized, token_tags).view(-1, self.q_heads, 1)
        qkv = self.linear_qkv(normalized, token_tags)
        query, key, value = qkv.split((self.q_size, self.kv_size, self.kv_size), dim=-1)
        query = self.q_norm(query.reshape(-1, self.q_heads, self.head_dim), token_tags)
        key = self.k_norm(key.reshape(-1, self.kv_heads, self.head_dim), token_tags)
        query = apply_coordinate_rotary(query, *rotary).to(value.dtype)
        key = apply_coordinate_rotary(key, *rotary).to(value.dtype)
        value = value.reshape(-1, self.kv_heads, self.head_dim)
        if isinstance(self.core_attention, _LocalSinkAttention):
            output = self.core_attention(query, key, value, cu_seqlens)
        else:
            packed = PackedSeqParams(
                qkv_format="thd",
                cu_seqlens_q=cu_seqlens,
                cu_seqlens_kv=cu_seqlens,
                cu_seqlens_q_padded=cu_seqlens_padded,
                cu_seqlens_kv_padded=cu_seqlens_padded,
                max_seqlen_q=max_seqlen,
                max_seqlen_kv=max_seqlen,
                pad_between_seqs=True if cu_seqlens_padded is not None else None,
            )
            output = self.core_attention(
                query,
                key,
                value,
                attention_mask=None,
                attn_mask_type=AttnMaskType.no_mask,
                packed_seq_params=packed,
            ).reshape(-1, self.q_heads, self.head_dim)
        output = (output * gates.sigmoid()).flatten(1).to(hidden.dtype)
        return self.linear_proj(output, token_tags)
