# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Local rotary and global NoPE attention for Amazon Ergo."""

import math
from functools import partial

import torch

from megatron.bridge.models.ergo.modeling.norms import ErgoRMSNorm
from megatron.core.extensions.transformer_engine import (
    TEColumnParallelLinear,
    TEDotProductAttention,
    TERowParallelLinear,
)
from megatron.core.models.common.embeddings.rotary_pos_embedding import RotaryEmbedding
from megatron.core.transformer.attention import SelfAttention, SelfAttentionSubmodules
from megatron.core.transformer.enums import AttnMaskType


class ErgoRotaryEmbedding(RotaryEmbedding):
    """Preserve long-context phase accuracy while feeding FP32 angles to TE."""

    def get_freqs_non_repeated(self, max_seq_len: int, offset: int = 0):
        positions = torch.arange(
            offset, offset + max_seq_len, dtype=torch.float64, device=self.inv_freq.device
        )
        # Casting an unreduced angle to FP32 loses the low bits at long positions.
        # Reducing modulo 2π in FP64 preserves the reference sin/cos to FP32 accuracy.
        return torch.outer(positions, self.inv_freq.double()).remainder(2 * math.pi).float()


class _RotaryInputNorm(ErgoRMSNorm):
    """Round normalized Q/K to the branch dtype before doing rotary arithmetic in FP32."""

    def forward(self, x):
        return super().forward(x).float()


class _RotaryDotProductAttention(TEDotProductAttention):
    """Round the rotated queries and keys once at the attention-kernel boundary."""

    def forward(self, query, key, value, *args, **kwargs):
        return super().forward(query.to(value.dtype), key.to(value.dtype), value, *args, **kwargs)


class _ScaledQKNorm(ErgoRMSNorm):
    def __init__(self, *args, scale, **kwargs):
        super().__init__(*args, **kwargs)
        self.scale = scale

    def forward(self, x):
        x = super().forward(x)
        return x * x.new_tensor(self.scale)


class ErgoSelfAttention(SelfAttention):
    """Select local rotary or global NoPE attention by the physical Hybrid layer number."""

    def __init__(self, config, layer_number, **kwargs):
        global_attention = config.no_rope_freq[layer_number - 1]
        norm = ErgoRMSNorm if global_attention else _RotaryInputNorm
        if global_attention and config.ergo_global_attention_scale is not None:
            norm = partial(_ScaledQKNorm, scale=config.ergo_global_attention_scale**0.5)
        super().__init__(
            config=config,
            layer_number=layer_number,
            attn_mask_type=AttnMaskType.causal,
            submodules=SelfAttentionSubmodules(
                linear_qkv=TEColumnParallelLinear,
                core_attention=(
                    TEDotProductAttention if global_attention else _RotaryDotProductAttention
                ),
                linear_proj=TERowParallelLinear,
                q_layernorm=norm,
                k_layernorm=norm,
            ),
            **kwargs,
        )
