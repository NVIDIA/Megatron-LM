# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Causal grouped-query attention over shared packed prompts."""

from dataclasses import dataclass

import torch
from torch import Tensor

from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.tensor_parallel.mappings import all_to_all
from megatron.core.transformer.dot_product_attention import DotProductAttention
from megatron.core.transformer.enums import AttnMaskType
from megatron.core.transformer.module import MegatronModule


@dataclass(kw_only=True)
class SharedPrefixParams(PackedSeqParams):
    """Queries are contiguous. Each run reads its own ancestors followed by itself."""

    positions: Tensor
    # (number of consecutive paths, query length, key length) for batched SDPA.
    batches: tuple[tuple[int, int, int], ...]
    path_indices: Tensor
    send_indices: Tensor
    sends: list[int]
    receives: list[int]

    def attend(
        self, query: Tensor, key: Tensor, value: Tensor, *, scale: float | None = None
    ) -> Tensor:
        """Use bottom-right causality when a query run starts partway down a path."""
        kv = torch.stack((key, value), dim=1)
        if len(self.sends) > 1:
            # Send a shared row only once per consuming rank. Reverse the exchange
            # and sum the branch gradients through both index_selects in backward.
            remote = all_to_all(
                self.cp_group, kv.index_select(0, self.send_indices), self.receives, self.sends
            )
            kv = torch.cat((kv, remote))
        k, v = kv.index_select(0, self.path_indices).unbind(1)
        from torch.nn.attention.bias import causal_lower_right

        # Group sibling runs without padding or a dense tree mask.
        outputs = []
        q_start = k_start = 0
        for count, nq, nk in self.batches:
            q_end = q_start + count * nq
            k_end = k_start + count * nk
            out = torch.nn.functional.scaled_dot_product_attention(
                query[q_start:q_end].unflatten(0, (count, nq)).transpose(1, 2),
                k[k_start:k_end].unflatten(0, (count, nk)).transpose(1, 2),
                v[k_start:k_end].unflatten(0, (count, nk)).transpose(1, 2),
                attn_mask=causal_lower_right(nq, nk) if 1 < nq < nk else None,
                is_causal=nq == nk,
                enable_gqa=query.size(1) != key.size(1),
                scale=scale,
            )
            outputs.append(out.transpose(1, 2).flatten(0, 1))
            q_start, k_start = q_end, k_end
        return torch.cat(outputs)


class BranchAttention(MegatronModule):
    """A parameter-free core attention module. Checkpointing stays in SelfAttention."""

    def __init__(self, config, softmax_scale=None, **kwargs):
        super().__init__(config=config)
        self.scale = softmax_scale
        if config.context_parallel_size == 1:
            self.dense = DotProductAttention(config=config, softmax_scale=softmax_scale, **kwargs)

    def forward(
        self,
        query,
        key,
        value,
        attention_mask,
        *,
        packed_seq_params,
        attn_mask_type,
        attention_bias=None,
    ):
        """Score a packed causal path or an ordinary unpacked single-rank sequence."""
        if packed_seq_params is None and self.config.context_parallel_size == 1:
            return self.dense(
                query,
                key,
                value,
                attention_mask,
                attn_mask_type=attn_mask_type,
                attention_bias=attention_bias,
            )
        if (
            attention_mask is not None
            or attention_bias is not None
            or attn_mask_type != AttnMaskType.causal
            or not isinstance(packed_seq_params, SharedPrefixParams)
        ):
            raise ValueError("Expected a shared prefix pack and unmodified causal attention.")
        return packed_seq_params.attend(query, key, value, scale=self.scale)
