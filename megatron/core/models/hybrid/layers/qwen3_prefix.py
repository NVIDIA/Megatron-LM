# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Select logical RoPE phases for packed Qwen3 attention."""

from torch import Tensor

from megatron.core.ops.attention.qwen3_prefix import SharedPrefixParams
from megatron.core.transformer.attention import SelfAttention


class SharedPrefixSelfAttention(SelfAttention):
    """Select RoPE phases by logical position before running normal QKV projection and QK norm."""

    def forward(self, *args, rotary_pos_emb=None, packed_seq_params=None, **kwargs):
        if packed_seq_params is None:
            return super().forward(*args, rotary_pos_emb=rotary_pos_emb, **kwargs)
        if not isinstance(packed_seq_params, SharedPrefixParams) or not isinstance(
            rotary_pos_emb, Tensor
        ):
            raise ValueError(
                "The shared-prefix Qwen3 spec requires a packed policy pass with RoPE."
            )
        return super().forward(
            *args,
            rotary_pos_emb=rotary_pos_emb.index_select(0, packed_seq_params.positions),
            packed_seq_params=packed_seq_params,
            **kwargs,
        )
