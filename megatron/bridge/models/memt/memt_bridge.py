# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Megatron Bridge for MemT-1.0-Pro on Nemotron-H HybridModel backbones."""

from __future__ import annotations

from typing import Any

from transformers import PretrainedConfig

from megatron.bridge.conversion.mapping_registry import MegatronMappingRegistry
from megatron.bridge.conversion.model_bridge import MegatronModelBridge
from megatron.bridge.conversion.param_mapping import AutoMapping, ReplicatedMapping
from megatron.bridge.models.memt.memt_config import MemTConfig, MemTModelConfig
from megatron.bridge.models.nemotron.nemotron_3.nemotron_3_bridge import Nemotron3Bridge
from megatron.core.models.hybrid.hybrid_model import HybridModel


@MegatronModelBridge.register_bridge(
    source="MemTNemotronHForCausalLM", target=HybridModel, model_type="memt_nemotron_h"
)
class MemTBridge(Nemotron3Bridge):
    """Megatron Bridge for MemT-1.0-Pro models built on a Nemotron-H hybrid backbone.

    Extends :class:`Nemotron3Bridge` with explicit pre-attention ``input_layernorm`` and
    replicated ``memt_memory`` parameter mappings while keeping ``NemotronHForCausalLM``
    registered exclusively to :class:`Nemotron3Bridge`.
    """

    MODEL_CONFIG_CLASS = MemTModelConfig

    def hf_config_to_model_config_kwargs(self, hf_config: PretrainedConfig) -> dict[str, Any]:
        """Translate a Nemotron-H + MemT Hugging Face config into ``MemTModelConfig`` kwargs."""
        config_kwargs = super().hf_config_to_model_config_kwargs(hf_config)
        memt_raw = getattr(hf_config, "memt_config", None)
        if isinstance(memt_raw, MemTConfig):
            config_kwargs["memt"] = memt_raw
        elif isinstance(memt_raw, dict):
            config_kwargs["memt"] = MemTConfig.from_dict(memt_raw)
        else:
            config_kwargs["memt"] = MemTConfig(enabled=True)
        return config_kwargs

    def mapping_registry(self) -> MegatronMappingRegistry:
        """Return parameter mappings for the Nemotron-H backbone and MemT memory branches."""
        base_registry = super().mapping_registry()
        memt_param_names = (
            "in_proj.weight",
            "b_up.weight",
            "w_up.weight",
            "f_down.weight",
            "g_down.weight",
            "g_down.bias",
            "g_bias",
            "b_norm.weight",
            "w_norm.weight",
            "f_norm.weight",
            "g_norm.weight",
            "decay_scale_log",
            "decay_bias",
            "o_norm.weight",
            "fusion_gate_proj.weight",
            "fusion_gate_proj.bias",
        )
        m_prefix = "decoder.layers.*.self_attention.memt_memory"
        h_prefix = "backbone.layers.*.mixer.memt"
        extra_mappings = [
            # memt_hybrid_stack_spec uses an explicit pre-attention TENorm rather than fused
            # TELayerNormColumnParallelLinear so QKV and MemTMemoryBlock share normalized input.
            AutoMapping(
                megatron_param="decoder.layers.*.input_layernorm.weight",
                hf_param="backbone.layers.*.norm.weight",
            ),
            *(
                ReplicatedMapping(
                    megatron_param=f"{m_prefix}.{name}", hf_param=f"{h_prefix}.{name}"
                )
                for name in memt_param_names
            ),
        ]
        return MegatronMappingRegistry(*base_registry.mappings, *extra_mappings)


__all__ = ["MemTBridge"]
