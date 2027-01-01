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

"""Weight conversion for Qwen3-Omni Thinker."""

import torch

from megatron.bridge.conversion.mapping_registry import MegatronMappingRegistry
from megatron.bridge.conversion.model_bridge import MegatronModelBridge
from megatron.bridge.conversion.param_mapping import (
    AutoMapping,
    ConcatenatedQKVMapping,
    QKVMapping,
    ReplicatedMapping,
)
from megatron.bridge.models.qwen.qwen35.modeling.hybrid import qwen35_hybrid_mappings
from megatron.bridge.models.qwen.qwen35.qwen35_bridge import _moe_routed_expert_mappings

from .modeling.model import Qwen3OmniThinker
from .qwen3_omni_config import Qwen3OmniConfig


def _vision_mappings():
    """Omni uses separate merger heads and a concatenated QKV in each vision block."""
    src = "thinker.visual."
    dst = "vision_model."
    yield ReplicatedMapping(dst + "patch_embed.proj.**", src + "patch_embed.proj.**")
    yield ReplicatedMapping(dst + "pos_embed.weight", src + "pos_embed.weight")
    for suffix in ("weight", "bias"):
        layer = dst + "decoder.layers.*."
        block = src + "blocks.*."
        yield ConcatenatedQKVMapping(
            layer + "self_attention.linear_qkv." + suffix, block + "attn.qkv." + suffix
        )
        for local, hf in (
            ("self_attention.linear_qkv.layer_norm_", "norm1."),
            ("mlp.linear_fc1.layer_norm_", "norm2."),
            ("self_attention.linear_proj.", "attn.proj."),
            ("mlp.linear_fc1.", "mlp.linear_fc1."),
            ("mlp.linear_fc2.", "mlp.linear_fc2."),
        ):
            yield AutoMapping(layer + local + suffix, block + hf + suffix)
        for local, hf in (
            ("merger.", "merger."),
            ("decoder.deepstack_merger_list.*.", "merger_list.*."),
        ):
            for target, source in (
                ("patch_norm.", "ln_q."),
                ("linear_fc1.", "mlp.0."),
                ("linear_fc2.", "mlp.2."),
            ):
                yield AutoMapping(dst + local + target + suffix, src + hf + source + suffix)


def thinker_registry(num_blocks: int) -> MegatronMappingRegistry:
    """Map each HF attention/MoE pair onto two consecutive Hybrid layers."""
    if num_blocks < 1:
        raise ValueError("Expected at least one Thinker decoder block")
    prefix = "thinker.model."
    block = "decoder.layers.*."
    hf_block = prefix + "layers.*."
    mappings = [
        AutoMapping(
            megatron_param="embedding.word_embeddings.weight",
            hf_param=prefix + "embed_tokens.weight",
        ),
        AutoMapping(megatron_param="decoder.final_norm.weight", hf_param=prefix + "norm.weight"),
        AutoMapping(megatron_param="output_layer.weight", hf_param="thinker.lm_head.weight"),
        QKVMapping(
            megatron_param=block + "self_attention.linear_qkv.weight",
            q=hf_block + "self_attn.q_proj.weight",
            k=hf_block + "self_attn.k_proj.weight",
            v=hf_block + "self_attn.v_proj.weight",
        ),
    ]
    for dst, src in (
        ("self_attention.linear_proj.weight", "self_attn.o_proj.weight"),
        ("self_attention.linear_qkv.layer_norm_weight", "input_layernorm.weight"),
        ("self_attention.q_layernorm.weight", "self_attn.q_norm.weight"),
        ("self_attention.k_layernorm.weight", "self_attn.k_norm.weight"),
        ("pre_mlp_layernorm.weight", "post_attention_layernorm.weight"),
        ("mlp.router.weight", "mlp.gate.weight"),
    ):
        mappings.append(AutoMapping(megatron_param=block + dst, hf_param=hf_block + src))
    mappings.extend(_moe_routed_expert_mappings(prefix, "", experts_packed=False))
    return MegatronMappingRegistry(
        *qwen35_hybrid_mappings(mappings, num_layers=num_blocks),
        *_vision_mappings(),
        ReplicatedMapping("audio_tower.**", "thinker.audio_tower.**"),
    )


@MegatronModelBridge.register_bridge(
    source="Qwen3OmniMoeForConditionalGeneration",
    target=Qwen3OmniThinker,
    model_type="qwen3_omni_moe",
)
class Qwen3OmniBridge(MegatronModelBridge):
    """Map the full understanding stage, excluding speech generation."""

    HF_EXPORT_IGNORED_SOURCE_PREFIXES = ("talker.", "code2wav.")
    MODEL_CONFIG_CLASS = Qwen3OmniConfig

    def hf_config_to_model_config(self, hf_config) -> Qwen3OmniConfig:
        """Build the Thinker configuration using the text model's preferred dtype."""
        text = hf_config.thinker_config.text_config
        dtype = text.dtype or hf_config.dtype or torch.float32
        return self.MODEL_CONFIG_CLASS.from_thinker(hf_config.thinker_config, dtype=dtype)

    def mapping_registry(self) -> MegatronMappingRegistry:
        """Map the checkpoint's decoder depth and both media encoders."""
        return thinker_registry(self.hf_config.thinker_config.text_config.num_hidden_layers)
