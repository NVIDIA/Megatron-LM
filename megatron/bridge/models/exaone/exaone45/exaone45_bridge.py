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

# Adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/98c67c6336235e790d7cd3c5b48b58f8b57baf32/src/megatron/bridge/models/exaone/exaone45/exaone45_bridge.py
# Source license: Apache-2.0.

"""Megatron Bridge for EXAONE 4.5 (LG AI Research) vision-language models."""

from typing import Any

import torch.nn.functional as F
from transformers import Exaone4_5_ForConditionalGeneration, PretrainedConfig

from megatron.bridge.models.conversion.mapping_registry import MegatronMappingRegistry
from megatron.bridge.models.conversion.model_bridge import MegatronModelBridge
from megatron.bridge.models.conversion.param_mapping import (
    AutoMapping,
    ConcatenatedQKVMapping,
    GatedMLPMapping,
    QKVMapping,
    ReplicatedMapping,
)
from megatron.bridge.models.exaone.exaone45.exaone45_config import Exaone45ModelConfig
from megatron.bridge.models.exaone.exaone45.modeling_exaone45.exaone45_layer_spec import (
    exaone_45_transformer_layer_spec,
)
from megatron.bridge.models.exaone.exaone45.modeling_exaone45.model import Exaone45Model

# TERowParallelLinearLayerNorm is a row-parallel linear with a post-layernorm on its output.
AutoMapping.register_module_type("TERowParallelLinearLayerNorm", "row")

# Megatron Core applies llama3 RoPE scaling with these fixed values; only the factor is configurable.
_MCORE_LLAMA3_ROPE_SCALING = {
    "low_freq_factor": 1.0,
    "high_freq_factor": 4.0,
    "original_max_position_embeddings": 8192,
}


def _exaone45_rope_scaling_factor(rope_parameters: dict[str, Any]) -> float | None:
    """Return the llama3 RoPE scaling factor of an EXAONE 4.5 text config, or None without scaling.

    Raises:
        ValueError: If the config sets a RoPE type, or llama3 scaling values, that Megatron Core
            cannot apply.
    """
    rope_type = rope_parameters.get("rope_type", "default")
    if rope_type == "default":
        return None
    if rope_type != "llama3":
        raise ValueError(
            f"Unsupported RoPE type {rope_type!r}. Megatron Core applies default and llama3 RoPE to "
            "EXAONE 4.5, so converting this checkpoint would change its rotary frequencies."
        )
    unsupported = {
        key: rope_parameters[key]
        for key, value in _MCORE_LLAMA3_ROPE_SCALING.items()
        if key in rope_parameters and rope_parameters[key] != value
    }
    if unsupported:
        raise ValueError(
            f"Unsupported llama3 RoPE scaling values {unsupported}. Megatron Core applies llama3 RoPE "
            f"scaling with the fixed values {_MCORE_LLAMA3_ROPE_SCALING} and only the factor is "
            "configurable, so converting this checkpoint would change its rotary frequencies."
        )
    return rope_parameters["factor"]


@MegatronModelBridge.register_bridge(
    source=Exaone4_5_ForConditionalGeneration, target=Exaone45Model, model_type="exaone4_5"
)
class Exaone45Bridge(MegatronModelBridge):
    """
    Megatron Bridge for EXAONE 4.5 conditional generation.

    This bridge handles the conversion between HuggingFace Exaone4_5_ForConditionalGeneration
    and Megatron-Core Exaone45Model formats, including weight mappings and
    configuration translation for vision-language models.

    The weight mappings are based on the yan-mbridge implementation which defines:
    - Vision model direct mappings
    - Vision attention layer mappings
    - Vision MLP layer mappings
    - Language model mappings

    Example:
        >>> from megatron.bridge import AutoBridge
        >>> bridge = AutoBridge.from_hf_pretrained("LGAI-EXAONE/EXAONE-4.5-33B")
        >>> model_config = bridge.get_model_config()
    """

    MODEL_CONFIG_CLASS = Exaone45ModelConfig

    # Multimodal token IDs, which ``Exaone4_5_Config`` keeps at the top level.
    MULTIMODAL_TOKEN_FIELDS = (
        "image_token_id",
        "video_token_id",
        "vision_start_token_id",
        "vision_end_token_id",
        "vision_token_id",
    )

    def hf_config_to_model_config_kwargs(self, hf_config: PretrainedConfig) -> dict[str, Any]:
        """Convert a Hugging Face EXAONE 4.5 config to builder config kwargs.

        The language-model fields are those of the EXAONE 4.0 Post-LN decoder, read from
        ``text_config``, plus the hybrid sliding-window attention, MTP and vision-language fields.

        Raises:
            ValueError: If the text config sets a RoPE type, or llama3 scaling values, that Megatron
                Core cannot apply.
        """
        text_config = hf_config.text_config
        config_kwargs = super().hf_config_to_model_config_kwargs(text_config)
        # The EXAONE 4.0 Post-LN decoder settings.
        config_kwargs.update(
            normalization="RMSNorm",
            activation_func=F.silu,
            gated_linear_unit=True,
            position_embedding_type="rope",
            add_bias_linear=False,
            qk_layernorm=True,
            hidden_dropout=0.0,
            attention_dropout=0.0,
            masked_softmax_fusion=True,
        )

        window_attn_skip_freq, no_rope_freq = [], []
        layer_types = getattr(text_config, "layer_types", None) or []
        sliding_window = getattr(text_config, "sliding_window", None)
        for layer_idx in range(text_config.num_hidden_layers):
            layer_type = (
                layer_types[layer_idx] if layer_idx < len(layer_types) else "sliding_attention"
            )
            is_sliding = layer_type == "sliding_attention"
            # Transformers drops RoPE on the global layers only when a sliding window is configured.
            no_rope_freq.append(0 if is_sliding or sliding_window is None else 1)
            window_attn_skip_freq.append(1 if is_sliding else 0)

        # window_attn_skip_freq applies the window to the sliding layers only. Keep it even when
        # every layer is global: it is what turns their RoPE off, and export writes it back.
        window_size = None if sliding_window is None else (sliding_window - 1, 0)

        rope_parameters = text_config.rope_parameters
        rope_scaling_factor = _exaone45_rope_scaling_factor(rope_parameters)

        # Set vision config dtype to match the language model dtype
        vision_config = hf_config.vision_config
        vision_config.torch_dtype = config_kwargs["params_dtype"]

        config_kwargs.update(
            transformer_layer_spec=exaone_45_transformer_layer_spec,
            # VLM weight tying is defined on the top-level config.
            share_embeddings_and_output_weights=getattr(hf_config, "tie_word_embeddings", False),
            add_qkv_bias=getattr(text_config, "attention_bias", False),
            # Hybrid attention config for EXAONE architecture
            no_rope_freq=no_rope_freq,
            window_attn_skip_freq=window_attn_skip_freq,
            window_size=window_size,
            rotary_base=rope_parameters["rope_theta"],
            rope_scaling=rope_scaling_factor is not None,
            rope_scaling_factor=rope_scaling_factor,
            moe_layer_freq=[0] * text_config.num_hidden_layers,
            # MTP
            mtp_num_layers=getattr(text_config, "num_nextn_predict_layers", None),
            mtp_loss_scaling_factor=getattr(text_config, "mtp_loss_scaling_factor", 0.1),
            mtp_use_repeated_layer=getattr(text_config, "mtp_share_layers", False),
            # finalize() resolves an unset autocast_dtype to params_dtype.
            autocast_dtype=None,
            attention_softmax_in_fp32=True,
            apply_rope_fusion=False,
            bias_activation_fusion=False,
            bias_dropout_fusion=False,
            gradient_accumulation_fusion=False,
            # Vision configuration
            vision_config=vision_config,
            language_max_sequence_length=text_config.max_position_embeddings,
            # VL-specific token IDs
            bos_token_id=getattr(hf_config, "bos_token_id", 1),
            eos_token_id=getattr(hf_config, "eos_token_id", 53),
            vision_start_token_id=getattr(hf_config, "vision_start_token_id", 73),
            vision_end_token_id=getattr(hf_config, "vision_end_token_id", 74),
            vision_token_id=getattr(hf_config, "vision_token_id", 67),
            image_token_id=getattr(hf_config, "image_token_id", 67),
            video_token_id=getattr(hf_config, "video_token_id", 68),
        )
        return config_kwargs

    @classmethod
    def megatron_to_hf_config(cls, provider: Exaone45ModelConfig) -> dict:
        """Return the HF config of an EXAONE 4.5 model config.

        ``Exaone4_5_Config`` keeps the language model's settings in ``text_config``, and export
        keeps only the keys the reference config has. So the language settings the import reads are
        written under ``text_config``; the vision config, the multimodal token IDs and
        ``tie_word_embeddings`` stay at the top level.

        Args:
            provider: EXAONE 4.5 model config.

        Returns:
            HF config dict.

        Raises:
            ValueError: If the model config sets a RoPE or sliding-window layout that the HF config
                cannot describe.
        """
        text_config = super().megatron_to_hf_config(provider)
        # The outer config names the model.
        for key in ("architectures", "model_type"):
            text_config.pop(key, None)

        num_layers = provider.num_layers
        window_attn_skip_freq = provider.window_attn_skip_freq or [0] * num_layers
        no_rope_freq = provider.no_rope_freq or [0] * num_layers
        if not isinstance(window_attn_skip_freq, list) or not isinstance(no_rope_freq, list):
            raise ValueError(
                "EXAONE 4.5 export reads per-layer window_attn_skip_freq and no_rope_freq lists; got "
                f"{window_attn_skip_freq!r} and {no_rope_freq!r}."
            )
        is_sliding = [bool(skip) for skip in window_attn_skip_freq]
        window_size = provider.window_size
        sliding_window = None
        if window_size is not None:
            if tuple(window_size)[1] != 0:
                raise ValueError(
                    f"EXAONE 4.5 sliding-window attention looks back only; got window_size={window_size}."
                )
            sliding_window = window_size[0] + 1
        # Transformers applies RoPE to every layer without a sliding window, else to sliding layers only.
        expected_no_rope = [
            int(sliding_window is not None and not sliding) for sliding in is_sliding
        ]
        if [int(bool(no_rope)) for no_rope in no_rope_freq] != expected_no_rope:
            raise ValueError(
                "EXAONE 4.5 applies RoPE to the sliding-window layers only, or to every layer without a "
                f"sliding window; got no_rope_freq={no_rope_freq} for window_attn_skip_freq="
                f"{window_attn_skip_freq} and window_size={window_size}."
            )

        if provider.rope_scaling:
            rope_scaling = {
                "rope_type": "llama3",
                "factor": provider.rope_scaling_factor,
                **_MCORE_LLAMA3_ROPE_SCALING,
            }
        else:
            rope_scaling = {"rope_type": "default"}
        mtp_num_layers = provider.mtp_num_layers or 0
        text_config.update(
            max_position_embeddings=provider.language_max_sequence_length,
            layer_types=[
                "sliding_attention" if sliding else "full_attention" for sliding in is_sliding
            ],
            sliding_window=sliding_window,
            rope_scaling=rope_scaling,
            num_nextn_predict_layers=mtp_num_layers,
            _num_mtp_layers=mtp_num_layers,
            mtp_loss_scaling_factor=provider.mtp_loss_scaling_factor,
            mtp_share_layers=provider.mtp_use_repeated_layer,
            tie_word_embeddings=provider.share_embeddings_and_output_weights,
        )

        hf_config = {
            "architectures": [cls.SOURCE_NAME],
            "model_type": cls.MODEL_TYPE,
            "text_config": text_config,
            "tie_word_embeddings": provider.share_embeddings_and_output_weights,
            "vocab_size": provider.vocab_size,
        }
        hf_config.update({field: getattr(provider, field) for field in cls.MULTIMODAL_TOKEN_FIELDS})
        if provider.vision_config is not None:
            hf_config["vision_config"] = provider.vision_config.to_dict()
        return hf_config

    def mapping_registry(self) -> MegatronMappingRegistry:
        """
        Return MegatronMappingRegistry containing parameter mappings from Megatron to HF format.

        The mappings are organized into:
        1. Simple 1:1 mappings for embeddings, layer norms, and output layers
        2. Vision model mappings (replicated without modification)
        3. QKV mappings that combine separate Q, K, V matrices
        4. Gated MLP mappings that combine gate and up projections

        Returns:
            MegatronMappingRegistry with all parameter mappings
        """
        # Dictionary maps Megatron parameter names -> HF parameter names
        # Based on yan-mbridge weight mappings in __init__.py

        # Language model direct mappings
        hf_config = getattr(self, "hf_config", None)
        text_config = getattr(hf_config, "text_config", hf_config)
        share_embeddings_and_output_weights = getattr(
            hf_config,
            "share_embeddings_and_output_weights",
            getattr(
                hf_config, "tie_word_embeddings", getattr(text_config, "tie_word_embeddings", False)
            ),
        )
        output_layer_hf_param = (
            "model.language_model.embed_tokens.weight"
            if share_embeddings_and_output_weights
            else "lm_head.weight"
        )
        mtp_num_layers = getattr(text_config, "num_nextn_predict_layers", 0) or 0
        add_qkv_bias = getattr(text_config, "attention_bias", False)

        param_mappings = {
            # Language
            "language_model.embedding.word_embeddings.weight": "model.language_model.embed_tokens.weight",
            "language_model.decoder.layers.*.self_attention.linear_proj.weight": "model.language_model.layers.*.self_attn.o_proj.weight",
            "language_model.decoder.layers.*.mlp.linear_fc2.weight": "model.language_model.layers.*.mlp.down_proj.weight",
            "language_model.decoder.layers.*.self_attention.q_layernorm.weight": "model.language_model.layers.*.self_attn.q_norm.weight",
            "language_model.decoder.layers.*.self_attention.k_layernorm.weight": "model.language_model.layers.*.self_attn.k_norm.weight",
            "language_model.decoder.layers.*.self_attention.linear_proj.post_layernorm.weight": (
                "model.language_model.layers.*.post_attention_layernorm.weight"
            ),
            "language_model.decoder.layers.*.mlp.linear_fc2.post_layernorm.weight": (
                "model.language_model.layers.*.post_feedforward_layernorm.weight"
            ),
            "language_model.decoder.final_layernorm.weight": "model.language_model.norm.weight",
            # vision module self-attention
            "vision_model.decoder.layers.*.self_attention.linear_proj.weight": "model.visual.blocks.*.attn.proj.weight",
            "vision_model.decoder.layers.*.self_attention.linear_proj.bias": "model.visual.blocks.*.attn.proj.bias",
            "vision_model.decoder.layers.*.self_attention.linear_qkv.layer_norm_weight": "model.visual.blocks.*.norm1.weight",
            "vision_model.decoder.layers.*.self_attention.linear_qkv.layer_norm_bias": "model.visual.blocks.*.norm1.bias",
            # vision module mlp
            "vision_model.decoder.layers.*.mlp.linear_fc2.weight": "model.visual.blocks.*.mlp.down_proj.weight",
            "vision_model.decoder.layers.*.mlp.linear_fc2.bias": "model.visual.blocks.*.mlp.down_proj.bias",
            "vision_model.decoder.layers.*.mlp.linear_fc1.layer_norm_weight": "model.visual.blocks.*.norm2.weight",
            "vision_model.decoder.layers.*.mlp.linear_fc1.layer_norm_bias": "model.visual.blocks.*.norm2.bias",
            # vision module merger
            "vision_model.merger.patch_norm.weight": "model.visual.merger.ln_q.weight",
            "vision_model.merger.linear_fc1.weight": "model.visual.merger.mlp.0.weight",
            "vision_model.merger.linear_fc1.bias": "model.visual.merger.mlp.0.bias",
            "vision_model.merger.linear_fc2.weight": "model.visual.merger.mlp.2.weight",
            "vision_model.merger.linear_fc2.bias": "model.visual.merger.mlp.2.bias",
        }

        output_layer_mappings = {"language_model.output_layer.weight": output_layer_hf_param}

        mtp_param_mappings = {
            "language_model.mtp.layers.0.enorm.weight": "mtp.pre_fc_norm_embedding.weight",
            "language_model.mtp.layers.0.hnorm.weight": "mtp.pre_fc_norm_hidden.weight",
            "language_model.mtp.layers.0.eh_proj.weight": "mtp.fc.weight",
            "language_model.mtp.layers.*.mtp_model_layer.self_attention.linear_proj.weight": "mtp.layers.*.self_attn.o_proj.weight",
            "language_model.mtp.layers.*.mtp_model_layer.self_attention.q_layernorm.weight": "mtp.layers.*.self_attn.q_norm.weight",
            "language_model.mtp.layers.*.mtp_model_layer.self_attention.k_layernorm.weight": "mtp.layers.*.self_attn.k_norm.weight",
            "language_model.mtp.layers.*.mtp_model_layer.mlp.linear_fc2.weight": "mtp.layers.*.mlp.down_proj.weight",
            "language_model.mtp.layers.*.mtp_model_layer.self_attention.linear_proj.post_layernorm.weight": (
                "mtp.layers.*.post_attention_layernorm.weight"
            ),
            "language_model.mtp.layers.*.mtp_model_layer.mlp.linear_fc2.post_layernorm.weight": (
                "mtp.layers.*.post_feedforward_layernorm.weight"
            ),
            "language_model.mtp.layers.0.final_layernorm.weight": "mtp.norm.weight",
        }

        mapping_list = []
        # Convert simple 1:1 mappings to AutoMapping objects
        param_mappings.update(output_layer_mappings)
        if hf_config is None or mtp_num_layers > 0:
            param_mappings.update(mtp_param_mappings)
        for megatron_param, hf_param in param_mappings.items():
            mapping_list.append(AutoMapping(megatron_param=megatron_param, hf_param=hf_param))

        # Add special mappings that require parameter transformation
        mapping_list.extend(
            [
                # Language Setting
                # QKV: Combine separate Q, K, V matrices into single QKV matrix
                QKVMapping(
                    megatron_param="language_model.decoder.layers.*.self_attention.linear_qkv.weight",
                    q="model.language_model.layers.*.self_attn.q_proj.weight",
                    k="model.language_model.layers.*.self_attn.k_proj.weight",
                    v="model.language_model.layers.*.self_attn.v_proj.weight",
                ),
                # Gated MLP: Combine gate and up projection matrices into single FC1 matrix
                GatedMLPMapping(
                    megatron_param="language_model.decoder.layers.*.mlp.linear_fc1.weight",
                    gate="model.language_model.layers.*.mlp.gate_proj.weight",
                    up="model.language_model.layers.*.mlp.up_proj.weight",
                ),
                # Vision setting
                # Vision MLP
                GatedMLPMapping(
                    megatron_param="vision_model.decoder.layers.*.mlp.linear_fc1.weight",
                    gate="model.visual.blocks.*.mlp.gate_proj.weight",
                    up="model.visual.blocks.*.mlp.up_proj.weight",
                ),
                GatedMLPMapping(
                    megatron_param="vision_model.decoder.layers.*.mlp.linear_fc1.bias",
                    gate="model.visual.blocks.*.mlp.gate_proj.bias",
                    up="model.visual.blocks.*.mlp.up_proj.bias",
                ),
                # Vision Patch Embedding
                ReplicatedMapping(
                    megatron_param="vision_model.patch_embed.proj.**",
                    hf_param="model.visual.patch_embed.proj.**",
                ),
                ## Vision Self Attention
                ConcatenatedQKVMapping(
                    megatron_param="vision_model.decoder.layers.*.self_attention.linear_qkv.weight",
                    hf_param="model.visual.blocks.*.attn.qkv.weight",
                ),
                ConcatenatedQKVMapping(
                    megatron_param="vision_model.decoder.layers.*.self_attention.linear_qkv.bias",
                    hf_param="model.visual.blocks.*.attn.qkv.bias",
                ),
            ]
        )

        if hf_config is None or add_qkv_bias:
            mapping_list.append(
                QKVMapping(
                    megatron_param="language_model.decoder.layers.*.self_attention.linear_qkv.bias",
                    q="model.language_model.layers.*.self_attn.q_proj.bias",
                    k="model.language_model.layers.*.self_attn.k_proj.bias",
                    v="model.language_model.layers.*.self_attn.v_proj.bias",
                )
            )

        if hf_config is None or mtp_num_layers > 0:
            mapping_list.extend(
                [
                    # MTP setting
                    # MTP QKV
                    QKVMapping(
                        megatron_param="language_model.mtp.layers.*.mtp_model_layer.self_attention.linear_qkv.weight",
                        q="mtp.layers.*.self_attn.q_proj.weight",
                        k="mtp.layers.*.self_attn.k_proj.weight",
                        v="mtp.layers.*.self_attn.v_proj.weight",
                    ),
                    # MTP Gate
                    GatedMLPMapping(
                        megatron_param="language_model.mtp.layers.*.mtp_model_layer.mlp.linear_fc1.weight",
                        gate="mtp.layers.*.mlp.gate_proj.weight",
                        up="mtp.layers.*.mlp.up_proj.weight",
                    ),
                ]
            )

        return MegatronMappingRegistry(*mapping_list)


__all__ = ["Exaone45Bridge"]
