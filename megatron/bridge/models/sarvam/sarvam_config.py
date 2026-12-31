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

# Adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/c9451327102e19cffb8f7702425160e37e78c9d5/src/megatron/bridge/models/sarvam/sarvam_config.py
# and https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/c9451327102e19cffb8f7702425160e37e78c9d5/src/megatron/bridge/models/sarvam/common.py
# Source license: Apache-2.0.

"""Builder-backed model config for Sarvam MoE, and the config fields both Sarvam families share."""

from dataclasses import dataclass

from transformers import PretrainedConfig

from megatron.bridge.conversion.transformers_compat import rope_theta_from_hf
from megatron.bridge.models.common.gpt.model_config import BridgeGPTModelConfig


def get_common_config(hf_config: PretrainedConfig) -> dict:
    """
    Returns a dictionary of common configurations for the Sarvam family of models.
    """
    config = {}

    config["num_layers"] = hf_config.num_hidden_layers
    config["hidden_size"] = hf_config.hidden_size
    config["ffn_hidden_size"] = hf_config.intermediate_size
    config["moe_ffn_hidden_size"] = hf_config.moe_intermediate_size
    config["num_attention_heads"] = hf_config.num_attention_heads
    config["num_moe_experts"] = hf_config.num_experts
    config["moe_router_topk"] = hf_config.num_experts_per_tok
    config["moe_shared_expert_intermediate_size"] = (
        hf_config.num_shared_experts * hf_config.moe_intermediate_size
    )
    config["moe_layer_freq"] = [0] * hf_config.first_k_dense_replace + [1] * (
        hf_config.num_hidden_layers - hf_config.first_k_dense_replace
    )
    config["vocab_size"] = hf_config.vocab_size
    config["seq_length"] = hf_config.max_position_embeddings
    # Transformers 5 keeps rope_theta only in rope_parameters for configs that standardize RoPE.
    config["rotary_base"] = rope_theta_from_hf(hf_config)

    return config


def _get_sarvam_moe_pipeline_layout(pp_size: int):
    """Return supported pipeline layouts for Sarvam MoE's 19 decoder layers."""
    map_pp_to_layout = {
        1: None,
        2: [["embedding"] + ["decoder"] * 10, ["decoder"] * 9 + ["loss"]],
        4: [
            ["embedding"] + ["decoder"] * 5,
            ["decoder"] * 5,
            ["decoder"] * 5,
            ["decoder"] * 4 + ["loss"],
        ],
        8: [
            ["embedding"] + ["decoder"] * 3,
            ["decoder"] * 3,
            ["decoder"] * 3,
            ["decoder"] * 2,
            ["decoder"] * 2,
            ["decoder"] * 2,
            ["decoder"] * 2,
            ["decoder"] * 2 + ["loss"],
        ],
    }
    if pp_size not in map_pp_to_layout:
        raise ValueError(
            f"Unsupported PP size {pp_size} for Sarvam MoE pipeline layout. "
            f"Supported sizes: {sorted(map_pp_to_layout)}. "
            "Set pipeline_model_parallel_layout explicitly for other PP sizes."
        )
    layout = map_pp_to_layout[pp_size]
    if layout is not None:
        layout = [list(stage) for stage in layout]
    return layout


def apply_sarvam_moe_pipeline_layout(config: BridgeGPTModelConfig) -> None:
    """Select a supported pipeline layout when the decoder layers do not divide evenly across PP.

    Sarvam MoE has 19 transformer layers, so uneven PP requires an explicit
    layout rather than a generic first-stage override. Use known-good layouts
    for PP=2/4/8 unless the caller has already configured a custom flexible
    pipeline split, including counting the embedding or the loss as a layer.

    Args:
        config: Sarvam MoE builder-backed model config, updated in place.
    """
    pp = config.pipeline_model_parallel_size or 1
    # Megatron Core rejects a layout combined with any of the other pipeline split settings.
    has_explicit_flexible_pp = (
        getattr(config, "pipeline_model_parallel_layout", None) is not None
        or getattr(config, "num_layers_in_first_pipeline_stage", None) is not None
        or getattr(config, "num_layers_in_last_pipeline_stage", None) is not None
        or getattr(config, "account_for_embedding_in_pipeline_split", False)
        or getattr(config, "account_for_loss_in_pipeline_split", False)
    )
    if pp > 1 and config.num_layers % pp != 0 and not has_explicit_flexible_pp:
        config.pipeline_model_parallel_layout = _get_sarvam_moe_pipeline_layout(pp)


@dataclass(kw_only=True)
class SarvamMoEModelConfig(BridgeGPTModelConfig):
    """GPT model config that keeps Sarvam MoE's supported uneven pipeline layouts.

    Sarvam MoE builds with the standard GPT builder. The only addition over
    ``BridgeGPTModelConfig`` is the pipeline layout ``finalize()`` selects when
    the pipeline size does not divide the decoder layer count.
    """

    def finalize(self) -> None:
        """Apply a supported layout for uneven pipeline parallelism, then finalize."""
        apply_sarvam_moe_pipeline_layout(self)
        super().finalize()


__all__ = ["SarvamMoEModelConfig", "apply_sarvam_moe_pipeline_layout", "get_common_config"]
