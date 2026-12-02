# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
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

# Adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/98c67c6336235e790d7cd3c5b48b58f8b57baf32/src/megatron/bridge/models/qwen/qwen3_bridge.py
# Source license: Apache-2.0.

import math
from typing import Any

import torch
from transformers import PretrainedConfig, Qwen3ForCausalLM

from megatron.bridge.models.conversion.mapping_registry import MegatronMappingRegistry
from megatron.bridge.models.conversion.model_bridge import MegatronModelBridge
from megatron.bridge.models.conversion.param_mapping import AutoMapping, GatedMLPMapping, QKVMapping
from megatron.bridge.models.gpt.model_config import BridgeGPTModelConfig
from megatron.core.models.common.embeddings.yarn_rotary_pos_embedding import (
    _yarn_get_concentration_factor,
    _yarn_get_mscale,
)
from megatron.core.models.gpt.gpt_model import GPTModel


def _hf_yarn_attention_factor(rope_scaling: dict[str, Any]) -> float:
    """Return the YaRN attention factor Transformers applies (its ``_compute_yarn_parameters``)."""
    factor = rope_scaling["factor"]
    if rope_scaling.get("attention_factor") is not None:
        return float(rope_scaling["attention_factor"])
    mscale, mscale_all_dim = rope_scaling.get("mscale"), rope_scaling.get("mscale_all_dim")
    if mscale and mscale_all_dim:
        return _yarn_get_mscale(factor, mscale) / _yarn_get_mscale(factor, mscale_all_dim)
    return _yarn_get_mscale(factor)


@MegatronModelBridge.register_bridge(source=Qwen3ForCausalLM, target=GPTModel, model_type="qwen3")
class Qwen3Bridge(MegatronModelBridge):
    """
    Megatron Bridge for Qwen3 Causal LM.

    This bridge handles the conversion between HuggingFace Qwen3ForCausalLM
    and Megatron-Core GPTModel formats. Qwen3 differs from Qwen2 by using
    QK layernorm and no QKV bias.

    Example:
        >>> from megatron.bridge import AutoBridge
        >>> bridge = AutoBridge.from_hf_pretrained("Qwen/Qwen3-1.7B")
        >>> model_config = bridge.get_model_config()
    """

    MODEL_CONFIG_CLASS = BridgeGPTModelConfig

    # RoPE types this bridge converts. Megatron Core implements no others for Qwen3, such as
    # dynamic NTK scaling.
    _SUPPORTED_ROPE_TYPES = (None, "default", "linear", "yarn")

    def hf_config_to_model_config_kwargs(self, hf_config: PretrainedConfig) -> dict[str, Any]:
        """Convert a Hugging Face Qwen3 config to builder config kwargs.

        Raises:
            ValueError: If the checkpoint uses a RoPE type, or a YaRN attention factor, that
                Megatron Core cannot apply.
        """
        rope_scaling = getattr(hf_config, "rope_scaling", None) or {}
        rope_type = rope_scaling.get("type") or rope_scaling.get("rope_type")
        if rope_type not in self._SUPPORTED_ROPE_TYPES:
            raise ValueError(
                f"Unsupported RoPE type {rope_type!r}. Megatron Core applies default, linear and "
                "yarn RoPE to Qwen3 models, so converting this checkpoint would change its rotary "
                "frequencies."
            )
        if rope_type == "yarn":
            # Megatron Core computes YaRN's attention factor from mscale and mscale_all_dim only.
            expected = _hf_yarn_attention_factor(rope_scaling)
            applied = _yarn_get_concentration_factor(
                rope_scaling["factor"],
                rope_scaling.get("mscale"),
                rope_scaling.get("mscale_all_dim"),
            )
            if not math.isclose(expected, applied, rel_tol=1e-9, abs_tol=0.0):
                raise ValueError(
                    f"Unsupported YaRN attention factor {expected!r}. Megatron Core would "
                    f"apply {applied!r}, computed from the factor, mscale and mscale_all_dim, so "
                    "converting this checkpoint would change its attention scaling."
                )

        config_kwargs = super().hf_config_to_model_config_kwargs(hf_config)
        config_kwargs.update(
            normalization="RMSNorm",
            gated_linear_unit=True,
            add_bias_linear=False,
            add_qkv_bias=False,  # Qwen3 does NOT have QKV bias (unlike Qwen2)
            hidden_dropout=0.0,
            qk_layernorm=True,  # Qwen3 uses QK layernorm
            autocast_dtype=torch.bfloat16,
            masked_softmax_fusion=True,
            rope_scaling=False,
            rope_scaling_factor=1.0,
        )
        # The shared mapping already selects "yarn" and its Hugging Face defaults for
        # YaRN-scaled checkpoints.
        config_kwargs.setdefault("position_embedding_type", "rope")
        if rope_type == "linear":
            # Linear RoPE divides the positions by the factor, which Megatron Core applies as
            # sequence-length interpolation.
            config_kwargs["seq_len_interpolation_factor"] = rope_scaling["factor"]
        return config_kwargs

    @classmethod
    def megatron_to_hf_config(cls, model_config: BridgeGPTModelConfig) -> dict[str, Any]:
        """Convert a Megatron Qwen3 config to a Hugging Face config dict, with linear RoPE."""
        hf_config = super().megatron_to_hf_config(model_config)
        if model_config.seq_len_interpolation_factor is not None:
            hf_config["rope_scaling"] = {
                "rope_type": "linear",
                "factor": model_config.seq_len_interpolation_factor,
            }
        return hf_config

    def mapping_registry(self) -> MegatronMappingRegistry:
        """Return the MegatronMappingRegistry for Qwen3 parameter conversion.

        Covers all Megatron-Core parameter names for both the standard decoder
        layers and the MTP (Multi-Token Prediction) layer, with TE or local layer
        specs. Qwen3's Hugging Face MTP names hold one layer, so conversion accepts
        one MTP layer, or several that share its weights; the parameters of a
        second independent MTP layer have no mapping, and conversion rejects them.

        Simple 1:1 renames are expressed as :class:`AutoMapping` entries.
        The fused QKV matrix is handled by :class:`QKVMapping` and the gated
        MLP gate+up projection by :class:`GatedMLPMapping`.
        """
        # Dictionary maps Megatron parameter names -> HF parameter names
        # Supports wildcard (*) patterns for layer-specific parameters
        param_mappings = {
            # Embedding and output
            "embedding.word_embeddings.weight": "model.embed_tokens.weight",
            "output_layer.weight": "lm_head.weight",
            "decoder.final_layernorm.weight": "model.norm.weight",
            # Decoder layer attention norms and projections
            "decoder.layers.*.self_attention.linear_qkv.layer_norm_weight": "model.layers.*.input_layernorm.weight",
            "decoder.layers.*.mlp.linear_fc1.layer_norm_weight": "model.layers.*.post_attention_layernorm.weight",
            "decoder.layers.*.self_attention.q_layernorm.weight": "model.layers.*.self_attn.q_norm.weight",  # Qwen3 specific
            "decoder.layers.*.self_attention.k_layernorm.weight": "model.layers.*.self_attn.k_norm.weight",  # Qwen3 specific
            "decoder.layers.*.self_attention.linear_proj.weight": "model.layers.*.self_attn.o_proj.weight",
            "decoder.layers.*.mlp.linear_fc2.weight": "model.layers.*.mlp.down_proj.weight",
            # MTP projection and norms (used when mtp_num_layers >= 1)
            "mtp.layers.0.eh_proj.weight": "mtp.fc.weight",
            "mtp.layers.0.enorm.weight": "mtp.pre_fc_norm_embedding.weight",
            "mtp.layers.0.hnorm.weight": "mtp.pre_fc_norm_hidden.weight",
            "mtp.layers.0.final_layernorm.weight": "mtp.norm.weight",
            # MTP transformer layer attention
            "mtp.layers.0.mtp_model_layer.self_attention.linear_qkv.layer_norm_weight": "mtp.layers.0.input_layernorm.weight",
            "mtp.layers.0.mtp_model_layer.self_attention.q_layernorm.weight": "mtp.layers.0.self_attn.q_norm.weight",
            "mtp.layers.0.mtp_model_layer.self_attention.k_layernorm.weight": "mtp.layers.0.self_attn.k_norm.weight",
            "mtp.layers.0.mtp_model_layer.self_attention.linear_proj.weight": "mtp.layers.0.self_attn.o_proj.weight",
            # MTP transformer layer MLP
            "mtp.layers.0.mtp_model_layer.mlp.linear_fc1.layer_norm_weight": "mtp.layers.0.post_attention_layernorm.weight",
            "mtp.layers.0.mtp_model_layer.mlp.linear_fc2.weight": "mtp.layers.0.mlp.down_proj.weight",
            # MTP layer norms of a local (non-TE) layer spec. The registry derives these aliases
            # only for wildcard layer names, so the concrete MTP names list them here.
            "mtp.layers.0.mtp_model_layer.input_layernorm.weight": "mtp.layers.0.input_layernorm.weight",
            "mtp.layers.0.mtp_model_layer.pre_mlp_layernorm.weight": "mtp.layers.0.post_attention_layernorm.weight",
        }

        mapping_list = []
        # Convert each dictionary entry to AutoMapping(megatron_param, hf_param)
        for megatron_param, hf_param in param_mappings.items():
            mapping_list.append(AutoMapping(megatron_param=megatron_param, hf_param=hf_param))

        # Add special mappings that require parameter concatenation/transformation
        mapping_list.extend(
            [
                # QKV: Combine separate Q, K, V matrices into single QKV matrix
                # Note: Qwen3 does NOT have bias in QKV projections (unlike Qwen2)
                QKVMapping(
                    megatron_param="decoder.layers.*.self_attention.linear_qkv.weight",
                    q="model.layers.*.self_attn.q_proj.weight",
                    k="model.layers.*.self_attn.k_proj.weight",
                    v="model.layers.*.self_attn.v_proj.weight",
                ),
                # Gated MLP: Combine gate and up projection matrices into single FC1 matrix
                GatedMLPMapping(
                    megatron_param="decoder.layers.*.mlp.linear_fc1.weight",
                    gate="model.layers.*.mlp.gate_proj.weight",
                    up="model.layers.*.mlp.up_proj.weight",
                ),
                # MTP QKV: same split/merge as decoder layers
                QKVMapping(
                    megatron_param="mtp.layers.*.mtp_model_layer.self_attention.linear_qkv.weight",
                    q="mtp.layers.*.self_attn.q_proj.weight",
                    k="mtp.layers.*.self_attn.k_proj.weight",
                    v="mtp.layers.*.self_attn.v_proj.weight",
                ),
                # MTP Gated MLP
                GatedMLPMapping(
                    megatron_param="mtp.layers.0.mtp_model_layer.mlp.linear_fc1.weight",
                    gate="mtp.layers.0.mlp.gate_proj.weight",
                    up="mtp.layers.0.mlp.up_proj.weight",
                ),
            ]
        )

        return MegatronMappingRegistry(*mapping_list)
