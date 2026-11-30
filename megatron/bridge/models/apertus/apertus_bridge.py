# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Apertus HF conversion with separate Hybrid attention and feed-forward positions."""

from typing import Any

from megatron.bridge.models.apertus.model_config import (
    ApertusModelConfig,
    apertus_hybrid_stack_spec,
)
from megatron.bridge.models.conversion.mapping_registry import MegatronMappingRegistry
from megatron.bridge.models.conversion.model_bridge import MegatronModelBridge
from megatron.bridge.models.conversion.param_mapping import (
    AutoMapping,
    QKVMapping,
    ReplicatedMapping,
)
from megatron.core.models.hybrid.hybrid_model import HybridModel


@MegatronModelBridge.register_bridge(
    source="ApertusForCausalLM", target=HybridModel, model_type="apertus"
)
class ApertusBridge(MegatronModelBridge):
    """Import and export Apertus through the stock Hybrid builder lifecycle."""

    MODEL_CONFIG_CLASS = ApertusModelConfig
    _LLAMA3_SHAPE = {
        "low_freq_factor": 1.0,
        "high_freq_factor": 4.0,
        "original_max_position_embeddings": 8192,
    }

    def hf_config_to_model_config_kwargs(self, hf_config: Any) -> dict[str, Any]:
        """Preserve source vocabulary widths and reject unsupported attention variants."""
        if hf_config.hidden_act != "xielu" or getattr(hf_config, "attention_bias", False):
            raise ValueError("Apertus conversion requires xIELU and bias-free attention.")
        rope = (
            getattr(hf_config, "rope_parameters", None)
            or getattr(hf_config, "rope_scaling", None)
            or {}
        )
        rope_type = rope.get("rope_type", rope.get("type", "default"))
        if rope_type not in ("default", "llama3"):
            raise ValueError(f"Unsupported Apertus RoPE type: {rope_type!r}.")
        if rope_type == "llama3":
            for name, value in self._LLAMA3_SHAPE.items():
                if rope.get(name, value) != value:
                    raise ValueError(f"Apertus llama3 RoPE requires {name}={value}.")
        kwargs = super().hf_config_to_model_config_kwargs(hf_config)
        kwargs.update(
            num_layers=2 * hf_config.num_hidden_layers,
            hybrid_layer_pattern="*-" * hf_config.num_hidden_layers,
            hybrid_stack_spec=apertus_hybrid_stack_spec,
            is_hybrid_model=True,
            normalization="RMSNorm",
            qk_layernorm=True,
            gated_linear_unit=False,
            use_te_activation_func=False,
            bias_activation_fusion=False,
            add_bias_linear=False,
            add_qkv_bias=False,
            hidden_dropout=0.0,
            position_embedding_type="rope",
            rotary_percent=1.0,
            rope_scaling=rope_type == "llama3",
            rope_scaling_factor=rope.get("factor", 8.0),
            output_vocab_size=getattr(hf_config, "output_vocab_size", None) or hf_config.vocab_size,
            should_pad_vocab=True,
            embedding_padding_idx=hf_config.pad_token_id,
        )
        return kwargs

    @classmethod
    def megatron_to_hf_config(cls, model_config: ApertusModelConfig) -> dict:
        """Restore HF block coordinates and the source head width."""
        result = super().megatron_to_hf_config(model_config)
        result["num_hidden_layers"] = model_config.num_layers // 2
        result["pad_token_id"] = model_config.embedding_padding_idx
        result["rope_scaling"] = (
            {"rope_type": "llama3", "factor": model_config.rope_scaling_factor, **cls._LLAMA3_SHAPE}
            if model_config.rope_scaling
            else {"rope_type": "default"}
        )
        return result

    def mapping_registry(self) -> MegatronMappingRegistry:
        """Map each HF block to its attention position and following MLP position."""
        mappings = [
            AutoMapping("embedding.word_embeddings.weight", "model.embed_tokens.weight"),
            AutoMapping("output_layer.weight", "lm_head.weight"),
            AutoMapping("decoder.final_norm.weight", "model.norm.weight"),
        ]
        for block in range(self.hf_config.num_hidden_layers):
            attention = f"decoder.layers.{2 * block}"
            mlp = f"decoder.layers.{2 * block + 1}"
            hf = f"model.layers.{block}"
            pairs = {
                f"{attention}.self_attention.linear_qkv.layer_norm_weight": f"{hf}.attention_layernorm.weight",
                f"{attention}.input_layernorm.weight": f"{hf}.attention_layernorm.weight",
                f"{attention}.self_attention.linear_proj.weight": f"{hf}.self_attn.o_proj.weight",
                f"{attention}.self_attention.q_layernorm.weight": f"{hf}.self_attn.q_norm.weight",
                f"{attention}.self_attention.k_layernorm.weight": f"{hf}.self_attn.k_norm.weight",
                f"{mlp}.mlp.linear_fc1.layer_norm_weight": f"{hf}.feedforward_layernorm.weight",
                f"{mlp}.pre_mlp_layernorm.weight": f"{hf}.feedforward_layernorm.weight",
                f"{mlp}.mlp.linear_fc1.weight": f"{hf}.mlp.up_proj.weight",
                f"{mlp}.mlp.linear_fc2.weight": f"{hf}.mlp.down_proj.weight",
            }
            mappings.extend(AutoMapping(name, target) for name, target in pairs.items())
            mappings.append(
                QKVMapping(
                    f"{attention}.self_attention.linear_qkv.weight",
                    q=f"{hf}.self_attn.q_proj.weight",
                    k=f"{hf}.self_attn.k_proj.weight",
                    v=f"{hf}.self_attn.v_proj.weight",
                )
            )
            mappings.extend(
                ReplicatedMapping(f"{mlp}.mlp.activation_func.{name}", f"{hf}.mlp.act_fn.{name}")
                for name in ("alpha_p", "alpha_n", "beta", "eps")
            )
        return MegatronMappingRegistry(*mappings)
