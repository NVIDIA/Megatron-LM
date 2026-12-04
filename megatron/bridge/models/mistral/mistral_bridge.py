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

# Adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/98c436ee3a9a484643e40cc6814dcd1e531073ef/src/megatron/bridge/models/mistral/mistral_bridge.py
# Source license: Apache-2.0.

import math
from typing import Any

import torch.nn.functional as F
from transformers import MistralForCausalLM, PretrainedConfig

from megatron.bridge.models.conversion.mapping_registry import MegatronMappingRegistry
from megatron.bridge.models.conversion.model_bridge import MegatronModelBridge
from megatron.bridge.models.conversion.param_mapping import AutoMapping, GatedMLPMapping, QKVMapping
from megatron.bridge.models.conversion.transformers_compat import rope_theta_from_hf
from megatron.bridge.models.conversion.utils import mcore_to_hf_window_size
from megatron.bridge.models.gpt.model_config import BridgeGPTModelConfig
from megatron.core.models.common.embeddings.yarn_rotary_pos_embedding import (
    _yarn_get_concentration_factor,
    _yarn_get_mscale,
)
from megatron.core.models.gpt.gpt_model import GPTModel
from megatron.core.transformer.utils import is_layer_window_attention


def _hf_yarn_attention_factor(rope_scaling: dict[str, Any]) -> float:
    """Return the YaRN attention factor Transformers applies (its ``_compute_yarn_parameters``)."""
    factor = rope_scaling["factor"]
    if rope_scaling.get("attention_factor") is not None:
        return float(rope_scaling["attention_factor"])
    mscale, mscale_all_dim = rope_scaling.get("mscale"), rope_scaling.get("mscale_all_dim")
    if mscale and mscale_all_dim:
        return _yarn_get_mscale(factor, mscale) / _yarn_get_mscale(factor, mscale_all_dim)
    return _yarn_get_mscale(factor)


@MegatronModelBridge.register_bridge(source=MistralForCausalLM, target=GPTModel)
class MistralBridge(MegatronModelBridge):
    """
    Megatron Bridge for Mistral Causal LM.

    As a user you would not use this bridge directly, but through `AutoBridge`.

    Example:
        >>> from megatron.bridge import AutoBridge
        >>> bridge = AutoBridge.from_hf_pretrained("mistralai/Ministral-8B-Instruct-2410")
        >>> model_config = bridge.get_model_config()
    """

    MODEL_CONFIG_CLASS = BridgeGPTModelConfig

    # RoPE types this bridge converts. Megatron Core applies default RoPE, and the shared mapping
    # converts YaRN; others, such as linear or dynamic scaling, would be dropped.
    _SUPPORTED_ROPE_TYPES = (None, "default", "yarn")

    # Hugging Face per-layer attention types as entries of Megatron Core's window_attn_skip_freq
    # pattern, in which 1 marks a sliding-window layer.
    _LAYER_TYPE_WINDOWS = {"sliding_attention": 1, "full_attention": 0}

    def hf_config_to_model_config_kwargs(self, hf_config: PretrainedConfig) -> dict[str, Any]:
        """Convert a Hugging Face Mistral config to builder config kwargs.

        YaRN-scaled checkpoints are handled by the shared mapping, which sets
        ``position_embedding_type="yarn"`` and the ``yarn_*`` fields.

        Raises:
            ValueError: If the checkpoint uses a RoPE type, or a YaRN attention factor, that this
                bridge does not convert, or ``layer_types`` that are not one sliding or full
                attention type per layer.
        """
        rope_scaling = getattr(hf_config, "rope_scaling", None) or {}
        rope_type = rope_scaling.get("type") or rope_scaling.get("rope_type")
        if rope_type not in self._SUPPORTED_ROPE_TYPES:
            raise ValueError(
                f"Unsupported RoPE type {rope_type!r}. Megatron Core applies default and yarn RoPE "
                "to Mistral models, so converting this checkpoint would change its rotary "
                "frequencies."
            )
        if rope_type == "yarn":
            # Megatron Core computes YaRN's attention factor from the factor, mscale and
            # mscale_all_dim only.
            expected = _hf_yarn_attention_factor(rope_scaling)
            applied = _yarn_get_concentration_factor(
                rope_scaling["factor"],
                rope_scaling.get("mscale"),
                rope_scaling.get("mscale_all_dim"),
            )
            if not math.isclose(expected, applied, rel_tol=1e-9, abs_tol=0.0):
                raise ValueError(
                    f"Unsupported YaRN attention factor {expected!r}. Megatron Core would apply "
                    f"{applied!r}, computed from the factor, mscale and mscale_all_dim, so "
                    "converting this checkpoint would change its attention scaling."
                )

        config_kwargs = super().hf_config_to_model_config_kwargs(hf_config)

        window_size, window_attn_skip_freq, cp_comm_type = (None, None, None)
        if getattr(hf_config, "sliding_window", None) is not None:
            window_size = [hf_config.sliding_window - 1, 0]
            window_attn_skip_freq = self._window_attn_skip_freq(hf_config)
            cp_comm_type = "a2a"

        config_kwargs.update(
            normalization="RMSNorm",
            activation_func=F.silu,
            gated_linear_unit=True,
            add_bias_linear=False,
            attention_dropout=0.0,
            hidden_dropout=0.0,
            init_method_std=hf_config.initializer_range,
            layernorm_epsilon=hf_config.rms_norm_eps,
            rotary_base=rope_theta_from_hf(hf_config),
            window_size=window_size,
            window_attn_skip_freq=window_attn_skip_freq,
            cp_comm_type=cp_comm_type,
            share_embeddings_and_output_weights=getattr(hf_config, "tie_word_embeddings", False),
            kv_channels=getattr(hf_config, "head_dim", None),
            masked_softmax_fusion=True,
            rope_scaling=False,
            rope_scaling_factor=1.0,
        )
        config_kwargs.setdefault("position_embedding_type", "rope")
        return config_kwargs

    @classmethod
    def _window_attn_skip_freq(cls, hf_config: PretrainedConfig) -> list[int] | None:
        """Return Megatron Core's per-layer sliding-window pattern for ``layer_types``.

        Transformers loads a Mistral config that lists ``layer_types``, such as Ministral 8B's, as
        a Ministral config, whose model uses full attention on the ``full_attention`` layers.
        Without ``layer_types``, every layer uses the sliding window.
        """
        layer_types = getattr(hf_config, "layer_types", None)
        if layer_types is None:
            return None
        layer_types = list(layer_types)
        if len(layer_types) != hf_config.num_hidden_layers or not set(layer_types) <= set(
            cls._LAYER_TYPE_WINDOWS
        ):
            raise ValueError(
                f"Unsupported layer_types {layer_types!r}. Mistral conversion expects one "
                "'sliding_attention' or 'full_attention' entry for each of the "
                f"{hf_config.num_hidden_layers} layers."
            )
        return [cls._LAYER_TYPE_WINDOWS[layer_type] for layer_type in layer_types]

    @classmethod
    def megatron_to_hf_config(cls, model_config: BridgeGPTModelConfig) -> dict:
        """Convert a Megatron Mistral model config back to Hugging Face format.

        ``layer_types`` always states each layer's own attention type, and RoPE without scaling is
        exported as ``{"rope_type": "default"}``, so a config-only export keeps neither a reference
        checkpoint's per-layer pattern nor its RoPE scaling.
        """
        hf_config = super().megatron_to_hf_config(model_config)
        if "rope_scaling" not in hf_config:
            hf_config["rope_scaling"] = {"rope_type": "default"}
        window_size = model_config.window_size
        hf_config["sliding_window"] = mcore_to_hf_window_size(window_size)
        hf_config["layer_types"] = [
            (
                "sliding_attention"
                if is_layer_window_attention(
                    window_size, model_config.window_attn_skip_freq, layer_number
                )
                else "full_attention"
            )
            for layer_number in range(1, model_config.num_layers + 1)
        ]
        return hf_config

    def mapping_registry(self) -> MegatronMappingRegistry:
        # Return MegatronMappingRegistry containing parameter mappings from Megatron to HF format
        # First create simple 1:1 parameter mappings using a dictionary for readability

        # Dictionary maps Megatron parameter names -> HF parameter names
        # Supports wildcard (*) patterns for layer-specific parameters
        param_mappings = {
            "embedding.word_embeddings.weight": "model.embed_tokens.weight",
            "output_layer.weight": "lm_head.weight",
            "decoder.final_layernorm.weight": "model.norm.weight",
            "decoder.layers.*.self_attention.linear_qkv.layer_norm_weight": "model.layers.*.input_layernorm.weight",
            "decoder.layers.*.mlp.linear_fc1.layer_norm_weight": "model.layers.*.post_attention_layernorm.weight",
            "decoder.layers.*.self_attention.linear_proj.weight": "model.layers.*.self_attn.o_proj.weight",
            "decoder.layers.*.mlp.linear_fc2.weight": "model.layers.*.mlp.down_proj.weight",
        }

        mapping_list = []
        # Convert each dictionary entry to AutoMapping(megatron_param, hf_param)
        for megatron_param, hf_param in param_mappings.items():
            mapping_list.append(AutoMapping(megatron_param=megatron_param, hf_param=hf_param))

        # Add special mappings that require parameter concatenation/transformation
        mapping_list.extend(
            [
                # QKV: Combine separate Q, K, V matrices into single QKV matrix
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
            ]
        )

        return MegatronMappingRegistry(*mapping_list)
