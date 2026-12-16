# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Model config and layer spec for Kimi-Linear (``KimiLinearForCausalLM``).

Kimi-Linear is a text-only hybrid of Kimi Delta Attention (KDA) and MLA layers with a dense first FFN and
DeepSeek-V3-style MoE FFNs, built as a Megatron Core ``HybridModel``. Every HF layer becomes an attention position
(``K`` for KDA, ``+`` for MLA) followed by an FFN position (``-`` dense, ``E`` MoE), so HF layer ``i`` is
Megatron layers ``2i`` and ``2i + 1``.

Kimi-Linear's MLA keeps a 64-wide ``qk_rope`` slice per head but never rotates it (``mla_use_nope``). Core's MLA
always rotates that slice, so ``KimiLinearMLASelfAttention`` zeroes the rotary frequencies: every angle is 0 and the
rotation is the identity. (Core de-interleaves the slice before rotating; queries and keys get the same permutation,
so attention scores are unchanged.)
"""

from copy import deepcopy
from dataclasses import dataclass
from typing import ClassVar

import torch

from megatron.bridge.models.common.hybrid.model_config import BridgeHybridModelConfig
from megatron.bridge.models.common.transformer_config import MLATransformerConfig, TransformerConfig
from megatron.core.extensions.transformer_engine import TENorm
from megatron.core.models.hybrid.hybrid_layer_specs import hybrid_stack_spec
from megatron.core.ssm.kda_layer_config import KDALayerConfig
from megatron.core.transformer.multi_latent_attention import MLASelfAttention
from megatron.core.transformer.spec_utils import ModuleSpec


@dataclass
class KimiLinearTransformerConfig(MLATransformerConfig, KDALayerConfig):
    """MLA transformer config with the KDA layer fields."""


@dataclass(kw_only=True)
class KimiLinearModelConfig(BridgeHybridModelConfig):
    """Kimi-Linear as a Hybrid MLA + KDA language model."""

    transformer_config_class: ClassVar[type[TransformerConfig]] = KimiLinearTransformerConfig


class KimiLinearMLASelfAttention(MLASelfAttention):
    """Core MLA whose rotary embedding is the identity (Kimi-Linear's ``mla_use_nope``)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        rotary = getattr(self, "rotary_pos_emb", None)
        if rotary is None or not hasattr(rotary, "inv_freq"):
            raise RuntimeError(
                "Kimi-Linear MLA expects a RotaryEmbedding with inv_freq (rope_type='rope')."
            )
        rotary.inv_freq = torch.zeros_like(rotary.inv_freq)

    def _resolve_qk_norm_config(self, submodules):
        """Keep the latent KV norm but no query norm.

        With ``qk_layernorm`` on and no query LoRA, Core fuses a query norm into ``linear_q_proj``; Kimi-Linear
        has none.
        """
        resolved = super()._resolve_qk_norm_config(submodules)
        resolved["linear_q_proj"] = submodules.linear_q_proj
        return resolved


def kimi_linear_hybrid_stack_spec() -> ModuleSpec:
    """Core's hybrid stack with Kimi-Linear's no-RoPE MLA and its latent KV norm."""
    spec = deepcopy(hybrid_stack_spec)
    mla = spec.submodules.mla_layer.submodules.self_attention
    mla.module = KimiLinearMLASelfAttention
    mla.submodules.kv_layernorm = TENorm
    return spec


def kimi_linear_layer_types(hf_config) -> tuple[list[bool], list[bool]]:
    """Per HF layer: (is KDA, is MoE). ``linear_attn_config`` layer lists are 1-indexed."""
    linear = hf_config.linear_attn_config
    count = hf_config.num_hidden_layers
    kda = {int(i) - 1 for i in linear["kda_layers"]}
    full = {int(i) - 1 for i in linear.get("full_attn_layers", [])}
    if kda & full or len(kda | full) != count or not (kda | full) <= set(range(count)):
        raise ValueError(f"kda_layers and full_attn_layers must partition layers 1..{count}")
    first_dense = int(getattr(hf_config, "first_k_dense_replace", 0) or 0)
    freq = int(getattr(hf_config, "moe_layer_freq", 1) or 1)
    num_experts = int(getattr(hf_config, "num_experts", 0) or 0)
    is_moe = [
        bool(num_experts) and i >= first_dense and (i - first_dense) % freq == 0
        for i in range(count)
    ]
    return [i in kda for i in range(count)], is_moe


def kimi_linear_hybrid_pattern(hf_config) -> str:
    """Hybrid layer pattern: one attention and one FFN position per HF layer."""
    is_kda, is_moe = kimi_linear_layer_types(hf_config)
    return "".join(
        ("K" if kda else "+") + ("E" if moe else "-")
        for kda, moe in zip(is_kda, is_moe, strict=True)
    )


__all__ = [
    "KimiLinearMLASelfAttention",
    "KimiLinearModelConfig",
    "KimiLinearTransformerConfig",
    "kimi_linear_hybrid_pattern",
    "kimi_linear_hybrid_stack_spec",
    "kimi_linear_layer_types",
]
