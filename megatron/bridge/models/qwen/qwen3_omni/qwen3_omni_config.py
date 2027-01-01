# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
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

"""Qwen3-Omni Thinker configuration."""

from dataclasses import dataclass
from typing import Any, ClassVar

import torch

from megatron.bridge.models.qwen.qwen35.modeling.model_config import Qwen35HybridModelConfig
from megatron.bridge.models.qwen.qwen35.qwen35_vl_config import Qwen35VLTransformerConfig


@dataclass(kw_only=True)
class Qwen3OmniConfig(Qwen35HybridModelConfig):
    """The original Thinker has an attention and a routed MoE in every block."""

    thinker_config: Any
    builder: ClassVar[str] = f"{__package__}.qwen3_omni_builder.Qwen3OmniBuilder"
    transformer_config_class: ClassVar[type] = Qwen35VLTransformerConfig

    @classmethod
    def from_thinker(
        cls, thinker: Any, *, ep: int = 1, dtype: torch.dtype = torch.float32
    ) -> "Qwen3OmniConfig":
        """Translate each attention and MoE pair into two HybridModel layers."""
        text = thinker.text_config
        if text.decoder_sparse_step != 1 or text.mlp_only_layers or not text.norm_topk_prob:
            raise ValueError("Expected normalized top-k MoE in every Thinker block")
        pattern = "*E" * text.num_hidden_layers
        transformer = cls.transformer_config_class(
            num_layers=len(pattern),
            is_hybrid_model=True,
            hidden_size=text.hidden_size,
            ffn_hidden_size=text.moe_intermediate_size,
            kv_channels=text.head_dim,
            num_attention_heads=text.num_attention_heads,
            num_query_groups=text.num_key_value_heads,
            num_moe_experts=text.num_experts,
            moe_router_topk=text.num_experts_per_tok,
            moe_ffn_hidden_size=text.moe_intermediate_size,
            moe_layer_freq=[int(p == "E") for p in pattern],
            expert_model_parallel_size=ep,
            moe_router_load_balancing_type="none",
            moe_token_dispatcher_type="alltoall",
            moe_grouped_gemm=True,
            moe_router_dtype="fp32",
            gated_linear_unit=True,
            activation_func=torch.nn.functional.silu,
            add_bias_linear=False,
            normalization="RMSNorm",
            layernorm_epsilon=text.rms_norm_eps,
            qk_layernorm=True,
            attention_dropout=text.attention_dropout,
            hidden_dropout=0.0,
            params_dtype=dtype,
            bf16=dtype == torch.bfloat16,
            mrope_section=list(text.rope_parameters["mrope_section"]),
            use_cpu_initialization=False,
        )
        return cls(
            transformer=transformer,
            thinker_config=thinker,
            vocab_size=text.vocab_size,
            seq_length=text.max_position_embeddings,
            hybrid_layer_pattern=pattern,
            position_embedding_type="mrope",
            rotary_base=int(text.rope_parameters["rope_theta"]),
            parallel_output=False,
        )
