# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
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

# Adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/c9451327102e19cffb8f7702425160e37e78c9d5/src/megatron/bridge/models/bailing/bailing_moe2_bridge.py
# Source license: Apache-2.0.

"""
Megatron Bridge for Ling MoE2 Model.

This module provides the bridge implementation for converting between HuggingFace
Bailing MoE2 models and Megatron-Core format. Transformers has no Ling 2.0 model; the checkpoints
ship their config and model classes as remote code, so load them with ``trust_remote_code=True``.

Supported models:
- inclusionAI/Ling-mini-base-2.0-5T
- inclusionAI/Ling-mini-base-2.0-10T
- inclusionAI/Ling-mini-base-2.0-15T
- inclusionAI/Ling-mini-base-2.0-20T
- inclusionAI/Ling-mini-base-2.0
- inclusionAI/Ling-mini-2.0
- inclusionAI/Ling-flash-base-2.0
- inclusionAI/Ling-flash-2.0
- inclusionAI/Ling-1T
"""

from typing import Any

from transformers import PretrainedConfig

from megatron.bridge.models.conversion.mapping_registry import MegatronMappingRegistry
from megatron.bridge.models.conversion.model_bridge import MegatronModelBridge
from megatron.bridge.models.conversion.param_mapping import (
    AutoMapping,
    ConcatenatedQKVMapping,
    GatedMLPMapping,
)
from megatron.bridge.models.gpt.model_config import BridgeGPTModelConfig
from megatron.core.models.gpt.gpt_model import GPTModel

# RoPE types the conversion maps: Megatron Core applies plain RoPE, or YaRN through the shared
# config mapping.
_SUPPORTED_ROPE_TYPES = (None, "default", "yarn")

# The released checkpoints' remote config and model classes.
_AUTO_MAP = {
    "AutoConfig": "configuration_bailing_moe_v2.BailingMoeV2Config",
    "AutoModel": "modeling_bailing_moe_v2.BailingMoeV2Model",
    "AutoModelForCausalLM": "modeling_bailing_moe_v2.BailingMoeV2ForCausalLM",
}


def _check_supported_hf_config(hf_config: PretrainedConfig) -> None:
    """Reject Ling MoE V2 settings that this conversion cannot reproduce in Megatron Core.

    Args:
        hf_config: Hugging Face Ling MoE V2 configuration.

    Raises:
        ValueError: If the checkpoint scales RoPE in a way the conversion does not map, biases the
            attention projections, leaves out the query and key RMSNorm, has other than one shared
            expert, or selects expert groups by more or fewer than their top two experts.
    """
    rope_scaling = getattr(hf_config, "rope_scaling", None) or {}
    rope_type = rope_scaling.get("rope_type", rope_scaling.get("type"))
    if rope_type not in _SUPPORTED_ROPE_TYPES:
        raise ValueError(
            f"Unsupported RoPE type {rope_type!r}. The conversion maps default and YaRN RoPE only, "
            "so converting this checkpoint would change its rotary frequencies."
        )
    if getattr(hf_config, "use_bias", False):
        raise ValueError(
            "use_bias=True adds a bias to the attention output projection, which this conversion "
            "neither builds nor maps."
        )
    if getattr(hf_config, "use_qkv_bias", False):
        raise ValueError(
            "use_qkv_bias=True adds a bias to the query, key and value projection, which this "
            "conversion neither builds nor maps."
        )
    if not getattr(hf_config, "use_qk_norm", True):
        raise ValueError(
            "use_qk_norm=False leaves out the query and key RMSNorm, which this conversion builds "
            "and maps."
        )
    num_shared_experts = getattr(hf_config, "num_shared_experts", None)
    if num_shared_experts != 1:
        raise ValueError(
            f"num_shared_experts={num_shared_experts}: this conversion builds and maps one shared "
            "expert, as wide as a routed expert."
        )
    n_group = getattr(hf_config, "n_group", None) or 1
    if n_group > 1 and hf_config.num_experts_per_tok // hf_config.topk_group != 2:
        # Hugging Face scores each expert group by the sum of its top-2 experts; Megatron Core
        # sums the top num_experts_per_tok // topk_group experts.
        raise ValueError(
            f"num_experts_per_tok={hf_config.num_experts_per_tok} and "
            f"topk_group={hf_config.topk_group} make Megatron Core score each expert group by its "
            f"top {hf_config.num_experts_per_tok // hf_config.topk_group} experts, while the "
            "Hugging Face model scores groups by their top 2."
        )


def _first_k_dense_replace(moe_layer_freq: int | list[int], num_layers: int) -> int:
    """Count the leading dense layers of a dense-first ``moe_layer_freq`` pattern.

    Args:
        moe_layer_freq: Megatron's MoE layer pattern: a period, or one 0/1 entry per layer.
        num_layers: Number of decoder layers.

    Returns:
        Number of dense layers before the first MoE layer.

    Raises:
        ValueError: If dense and MoE layers interleave, which ``first_k_dense_replace`` cannot
            describe.
    """
    if isinstance(moe_layer_freq, int):
        pattern = [int(layer % moe_layer_freq == 0) for layer in range(num_layers)]
    else:
        pattern = list(moe_layer_freq)
    num_dense = next((index for index, is_moe in enumerate(pattern) if is_moe), len(pattern))
    if pattern != [0] * num_dense + [1] * (len(pattern) - num_dense):
        raise ValueError(
            f"moe_layer_freq={moe_layer_freq} interleaves dense and MoE layers; Ling MoE V2 "
            "configs only describe dense layers followed by MoE layers."
        )
    return num_dense


@MegatronModelBridge.register_bridge(
    source="BailingMoeV2ForCausalLM", target=GPTModel, model_type="bailing_moe"
)
class BailingMoeV2Bridge(MegatronModelBridge):
    """
    Megatron Bridge for Ling MoE V2 Model

    Example:
        >>> from megatron.bridge import AutoBridge
        >>> bridge = AutoBridge.from_hf_pretrained(
        ...     "inclusionAI/Ling-mini-2.0", trust_remote_code=True
        ... )
        >>> model_config = bridge.get_model_config()
    """

    MODEL_CONFIG_CLASS = BridgeGPTModelConfig

    @property
    def SUPPORTS_HF_PRETRAINED_EXPORT(self) -> bool:  # pylint: disable=invalid-name
        """Allow a Hugging Face export only when it can include the releases' remote code.

        Transformers has no Ling 2.0 classes, so an exported checkpoint loads only through the
        remote code that its ``auto_map`` names. AutoBridge keeps that ``auto_map`` and copies the
        code files only when it trusts remote code. It reads this flag on every rank before it
        writes anything, so an export without that trust fails here.

        Raises:
            ValueError: If the bridge does not trust remote code.
        """
        if not self.trust_remote_code:
            raise ValueError(
                "A Ling 2.0 export loads only through the remote code of the released checkpoints, "
                "which AutoBridge exports only when it trusts remote code. Export from a bridge "
                "created with trust_remote_code=True from a checkpoint that has that code: "
                "AutoBridge.from_hf_pretrained(path, trust_remote_code=True) or "
                "AutoBridge.from_auto_config(megatron_path, hf_model_id, trust_remote_code=True)."
            )
        return True

    def hf_config_to_model_config_kwargs(self, hf_config: PretrainedConfig) -> dict[str, Any]:
        """Convert a Hugging Face Ling MoE V2 config to builder config kwargs.

        The builder's default MoE layer spec already uses the GPT decoder block
        spec, which honors the dense-first ``moe_layer_freq``.

        Raises:
            ValueError: If the checkpoint uses a setting this conversion does not map or that
                Megatron Core computes differently.
        """
        _check_supported_hf_config(hf_config)
        config_kwargs = super().hf_config_to_model_config_kwargs(hf_config)
        config_kwargs.update(
            normalization="RMSNorm",
            gated_linear_unit=True,
            add_bias_linear=False,
            share_embeddings_and_output_weights=False,
            qk_layernorm=True,
            add_qkv_bias=False,
            masked_softmax_fusion=True,
            rope_scaling=False,
            rope_scaling_factor=1.0,
            moe_grouped_gemm=True,
            moe_router_pre_softmax=True,
            moe_router_load_balancing_type="none",
            moe_router_score_function="sigmoid",
            moe_router_enable_expert_bias=True,
            moe_router_dtype="fp32",
            moe_token_dispatcher_type="alltoall",
            moe_permute_fusion=True,
            hidden_dropout=0.0,
            moe_layer_freq=[0] * hf_config.first_k_dense_replace
            + [1] * (hf_config.num_hidden_layers - hf_config.first_k_dense_replace),
            moe_shared_expert_intermediate_size=hf_config.moe_intermediate_size,
        )
        config_kwargs.setdefault("position_embedding_type", "rope")
        return config_kwargs

    @classmethod
    def megatron_to_hf_config(cls, model_config) -> dict:
        """Convert a Megatron model config to a Hugging Face Ling MoE V2 config dict.

        The Hugging Face config describes the layer pattern by its number of leading dense
        layers, ``first_k_dense_replace``, and counts MTP layers in ``num_nextn_predict_layers``,
        where 0 means none. Like the released checkpoints, it declares ``model_type``
        ``bailing_moe`` and loads its config and model classes as remote code through
        ``auto_map``.

        Raises:
            ValueError: If ``moe_layer_freq`` interleaves dense and MoE layers.
        """
        hf_config = super().megatron_to_hf_config(model_config)
        hf_config["first_k_dense_replace"] = _first_k_dense_replace(
            model_config.moe_layer_freq, model_config.num_layers
        )
        hf_config["num_nextn_predict_layers"] = model_config.mtp_num_layers or 0
        hf_config["auto_map"] = dict(_AUTO_MAP)
        return hf_config

    def mapping_registry(self) -> MegatronMappingRegistry:
        """Map Megatron parameters to Ling MoE V2 checkpoint tensors, MTP layers included."""
        mapping_list = []

        param_mappings = {
            # Embed
            "embedding.word_embeddings.weight": "model.word_embeddings.weight",
            # LM Head
            "decoder.final_layernorm.weight": "model.norm.weight",
            "output_layer.weight": "lm_head.weight",
        }

        layer_specific_mappings = {
            # Attention
            "decoder.layers.*.input_layernorm.weight": "model.layers.*.input_layernorm.weight",
            "decoder.layers.*.pre_mlp_layernorm.weight": "model.layers.*.post_attention_layernorm.weight",
            "decoder.layers.*.self_attention.linear_qkv.layer_norm_weight": "model.layers.*.input_layernorm.weight",
            "decoder.layers.*.self_attention.linear_proj.weight": "model.layers.*.attention.dense.weight",
            "decoder.layers.*.self_attention.q_layernorm.weight": "model.layers.*.attention.query_layernorm.weight",
            "decoder.layers.*.self_attention.k_layernorm.weight": "model.layers.*.attention.key_layernorm.weight",
            # MLP
            "decoder.layers.*.mlp.linear_fc1.layer_norm_weight": "model.layers.*.post_attention_layernorm.weight",
            "decoder.layers.*.mlp.linear_fc2.weight": "model.layers.*.mlp.down_proj.weight",
            "decoder.layers.*.mlp.router.weight": "model.layers.*.mlp.gate.weight",
            "decoder.layers.*.mlp.router.expert_bias": "model.layers.*.mlp.gate.expert_bias",
            "decoder.layers.*.mlp.experts.linear_fc2.weight*": "model.layers.*.mlp.experts.*.down_proj.weight",
            "decoder.layers.*.mlp.shared_experts.linear_fc2.weight": "model.layers.*.mlp.shared_experts.down_proj.weight",
        }

        for megatron_param, hf_param in param_mappings.items():
            mapping_list.append(AutoMapping(megatron_param=megatron_param, hf_param=hf_param))

        for megatron_param, hf_param in layer_specific_mappings.items():
            mapping_list.append(AutoMapping(megatron_param=megatron_param, hf_param=hf_param))

        mapping_list.extend(
            [
                ConcatenatedQKVMapping(
                    megatron_param="decoder.layers.*.self_attention.linear_qkv.weight",
                    hf_param="model.layers.*.attention.query_key_value.weight",  # [num_heads + 2 * num_key_value_heads] * head_dim
                ),
                # Gated MLP: Combine gate and up projection matrices into single FC1 matrix
                GatedMLPMapping(
                    megatron_param="decoder.layers.*.mlp.linear_fc1.weight",
                    gate="model.layers.*.mlp.gate_proj.weight",
                    up="model.layers.*.mlp.up_proj.weight",
                ),
                GatedMLPMapping(
                    megatron_param="decoder.layers.*.mlp.shared_experts.linear_fc1.weight",
                    gate="model.layers.*.mlp.shared_experts.gate_proj.weight",
                    up="model.layers.*.mlp.shared_experts.up_proj.weight",
                ),
                GatedMLPMapping(
                    megatron_param="decoder.layers.*.mlp.experts.linear_fc1.weight*",
                    gate="model.layers.*.mlp.experts.*.gate_proj.weight",
                    up="model.layers.*.mlp.experts.*.up_proj.weight",
                ),
            ]
        )

        # The checkpoint stores MTP layer i as decoder layer num_hidden_layers + i. Megatron Core
        # names the MTP layer's transformer layer mtp_model_layer.
        hf_config = self.hf_config
        num_mtp_layers = getattr(hf_config, "num_nextn_predict_layers", 0) or 0
        num_transformer_layers = hf_config.num_hidden_layers
        for mtp_layer in range(num_mtp_layers):
            hf_layer = mtp_layer + num_transformer_layers
            for megatron_param, hf_param in layer_specific_mappings.items():
                megatron_param = (
                    megatron_param.replace(".*", ".*.mtp_model_layer")
                    .replace("decoder", "mtp")
                    .replace(".*", f".{mtp_layer}")
                )
                hf_param = hf_param.replace("layers.*", f"layers.{hf_layer}")
                mapping_list.append(AutoMapping(megatron_param=megatron_param, hf_param=hf_param))

            mapping_list.extend(
                [
                    ConcatenatedQKVMapping(
                        megatron_param=f"mtp.layers.{mtp_layer}.mtp_model_layer.self_attention.linear_qkv.weight",
                        hf_param=f"model.layers.{hf_layer}.attention.query_key_value.weight",
                    ),
                    GatedMLPMapping(
                        megatron_param=f"mtp.layers.{mtp_layer}.mtp_model_layer.mlp.linear_fc1.weight",
                        gate=f"model.layers.{hf_layer}.mlp.gate_proj.weight",
                        up=f"model.layers.{hf_layer}.mlp.up_proj.weight",
                    ),
                    GatedMLPMapping(
                        megatron_param=f"mtp.layers.{mtp_layer}.mtp_model_layer.mlp.shared_experts.linear_fc1.weight",
                        gate=f"model.layers.{hf_layer}.mlp.shared_experts.gate_proj.weight",
                        up=f"model.layers.{hf_layer}.mlp.shared_experts.up_proj.weight",
                    ),
                    GatedMLPMapping(
                        megatron_param=f"mtp.layers.{mtp_layer}.mtp_model_layer.mlp.experts.linear_fc1.weight*",
                        gate=f"model.layers.{hf_layer}.mlp.experts.*.gate_proj.weight",
                        up=f"model.layers.{hf_layer}.mlp.experts.*.up_proj.weight",
                    ),
                    # MTP specific mappings
                    AutoMapping(
                        megatron_param=f"mtp.layers.{mtp_layer}.enorm.weight",
                        hf_param=f"model.layers.{hf_layer}.enorm.weight",
                    ),
                    AutoMapping(
                        megatron_param=f"mtp.layers.{mtp_layer}.hnorm.weight",
                        hf_param=f"model.layers.{hf_layer}.hnorm.weight",
                    ),
                    AutoMapping(
                        megatron_param=f"mtp.layers.{mtp_layer}.eh_proj.weight",
                        hf_param=f"model.layers.{hf_layer}.eh_proj.weight",
                    ),
                    AutoMapping(
                        megatron_param=f"mtp.layers.{mtp_layer}.final_layernorm.weight",
                        hf_param=f"model.layers.{hf_layer}.final_layernorm.weight",
                    ),
                ]
            )

        return MegatronMappingRegistry(*mapping_list)
