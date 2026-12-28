# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Asymmetric GQA with partial RoPE and Transformer Engine sink attention."""

import copy

import torch

from megatron.core.extensions.transformer_engine import (
    TEColumnParallelLinear,
    TEDotProductAttention,
    TENorm,
    TERowParallelLinear,
)
from megatron.core.models.common.embeddings.rope_utils import apply_rotary_pos_emb
from megatron.core.models.common.embeddings.rotary_pos_embedding import RotaryEmbedding
from megatron.core.models.hybrid.hybrid_layer_specs import hybrid_stack_spec
from megatron.core.transformer.enums import AttnMaskType
from megatron.core.transformer.module import MegatronModule, mark_keep_in_fp32
from megatron.core.transformer.spec_utils import ModuleSpec


class XiaomiMiMoAttention(MegatronModule):
    """Compose existing TE projections, RoPE, and cuDNN attention for text training."""

    def __init__(self, config, layer_number, pg_collection, **kwargs) -> None:
        local = copy.deepcopy(config)
        index = (layer_number - 1) // 2
        swa = bool(config.xiaomi_mimo_swa_pattern[index])
        local.num_attention_heads = (
            config.xiaomi_mimo_swa_heads if swa else config.num_attention_heads
        )
        local.num_query_groups = config.xiaomi_mimo_swa_groups if swa else config.num_query_groups
        local.kv_channels = config.xiaomi_mimo_swa_head_dim if swa else config.kv_channels
        local.window_size = (config.xiaomi_mimo_window - 1, 0) if swa else None
        local.window_attn_skip_freq = None
        sink = config.xiaomi_mimo_swa_sink if swa else config.xiaomi_mimo_global_sink
        local.softmax_type = "learnable" if sink else "vanilla"
        local.softmax_scale = local.kv_channels**-0.5
        super().__init__(config=local)
        self.layer_number = layer_number
        self.pg_collection = pg_collection
        self.tp_group = pg_collection.tp
        tp = self.tp_group.size()
        self.groups = local.num_query_groups // tp
        self.heads_per_group = local.num_attention_heads // local.num_query_groups
        self.qk_dim = local.kv_channels
        self.v_dim = config.xiaomi_mimo_swa_value_dim if swa else config.xiaomi_mimo_value_dim
        self.value_scale = config.xiaomi_mimo_value_scale
        qkv_width = local.num_attention_heads * self.qk_dim + local.num_query_groups * (
            self.qk_dim + self.v_dim
        )
        self.linear_qkv = TEColumnParallelLinear(
            local.hidden_size,
            qkv_width,
            config=local,
            init_method=local.init_method,
            gather_output=False,
            bias=False,
            skip_bias_add=True,
            tp_group=self.tp_group,
            pg_collection=pg_collection,
            is_expert=False,
        )
        self.core_attention = TEDotProductAttention(
            config=local,
            layer_number=layer_number,
            attn_mask_type=AttnMaskType.causal,
            attention_type="self",
            k_channels=self.qk_dim,
            v_channels=self.v_dim,
            softmax_scale=local.softmax_scale,
            pg_collection=pg_collection,
            cp_comm_type="a2a" if swa or sink else "p2p",
        )
        if sink:
            # The native HF checkpoint treats the learned sink as a frozen parameter.
            self.core_attention.softmax_offset.requires_grad_(False)
            mark_keep_in_fp32(self.core_attention.softmax_offset)
        self.linear_proj = TERowParallelLinear(
            local.num_attention_heads * self.v_dim,
            local.hidden_size,
            config=local,
            init_method=local.output_layer_init_method,
            bias=False,
            input_is_parallel=True,
            skip_bias_add=True,
            tp_group=self.tp_group,
            pg_collection=pg_collection,
            is_expert=False,
        )
        self.rotary = RotaryEmbedding(
            self.qk_dim,
            config.xiaomi_mimo_rotary_fraction,
            rotary_base=(
                config.xiaomi_mimo_swa_rope_base if swa else config.xiaomi_mimo_global_rope_base
            ),
            use_cpu_initialization=config.use_cpu_initialization,
            cp_group=pg_collection.cp,
        )

    def forward(
        self,
        hidden_states,
        attention_mask=None,
        *,
        inference_context=None,
        packed_seq_params=None,
        attention_bias=None,
        **kwargs,
    ):
        """Run independent dense or packed sequences using the same attention math."""
        if inference_context is not None or attention_bias is not None:
            raise ValueError(
                "xiaomi-mimo training does not support cached decoding or an additive attention bias."
            )
        packed = packed_seq_params is not None
        if packed and packed_seq_params.qkv_format != "thd":
            raise ValueError("xiaomi-mimo packed sequence metadata must use THD format.")
        qkv, _ = self.linear_qkv(hidden_states)
        seq, batch = qkv.shape[:2]
        qkv = qkv.view(seq, batch, self.groups, -1)
        q, k, v = qkv.split((self.heads_per_group * self.qk_dim, self.qk_dim, self.v_dim), dim=-1)
        q = q.reshape(seq, batch, self.groups * self.heads_per_group, self.qk_dim)
        cp = self.pg_collection.cp
        cu_q = cu_k = None
        max_seqlen = seq * cp.size()
        if packed:
            if batch != 1:
                raise ValueError("THD uses a singleton batch dimension.")
            if packed_seq_params.cp_group is not None and packed_seq_params.cp_group != cp:
                raise ValueError("xiaomi-mimo currently requires the configured static CP group.")
            cu_q = packed_seq_params.cu_seqlens_q_padded
            cu_k = packed_seq_params.cu_seqlens_kv_padded
            if cu_q is None:
                cu_q = packed_seq_params.cu_seqlens_q
            if cu_k is None:
                cu_k = packed_seq_params.cu_seqlens_kv
            max_seqlen = max(packed_seq_params.max_seqlen_q, packed_seq_params.max_seqlen_kv)
            q, k, v = q.squeeze(1), k.squeeze(1), v.squeeze(1)
        # THD RoPE restarts within each sequence; CP slices each sequence separately.
        freqs = self.rotary(max_seqlen, packed_seq=packed, cp_group=cp)
        q = apply_rotary_pos_emb(
            q, freqs, self.config, cu_seqlens=cu_q, cp_group=cp, max_seqlen=max_seqlen
        )
        k = apply_rotary_pos_emb(
            k, freqs, self.config, cu_seqlens=cu_k, cp_group=cp, max_seqlen=max_seqlen
        )
        out = self.core_attention(
            q.contiguous(),
            k.contiguous(),
            (v * self.value_scale).contiguous(),
            attention_mask,
            attn_mask_type=AttnMaskType.causal,
            packed_seq_params=packed_seq_params,
        )
        return self.linear_proj(out.reshape(seq, batch, -1))

    def estimate_flops(
        self, *, total_real_tokens_in_batch, seqlen_squared_sum_in_batch, include_backward=False
    ):
        """Count projections and attention; window work is an upper bound.

        Backward costs twice forward. Elementwise RoPE, scaling, and softmax
        are omitted, consistently with the standard attention estimator.
        """
        tokens = total_real_tokens_in_batch
        config = self.config
        heads, groups = config.num_attention_heads, config.num_query_groups
        width = (heads + groups) * (self.qk_dim + self.v_dim)
        flops = 2 * tokens * config.hidden_size * width
        pairs = (seqlen_squared_sum_in_batch + tokens) / 2
        if config.window_size is not None:
            pairs = min(pairs, tokens * (config.window_size[0] + 1))
        flops += 2 * heads * (self.qk_dim + self.v_dim) * pairs
        return flops * (3 if include_backward else 1)


def xiaomi_mimo_stack_spec(config=None):
    """Use stock Hybrid FFNs/MoE and replace only the attention composition."""
    spec = copy.deepcopy(hybrid_stack_spec)
    layer = spec.submodules.attention_layer.submodules
    layer.input_layernorm = TENorm
    layer.self_attention = ModuleSpec(module=XiaomiMiMoAttention)
    return spec
