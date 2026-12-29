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

# Adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/98c67c6336235e790d7cd3c5b48b58f8b57baf32/src/megatron/bridge/models/gemma/gemma4_bridge.py
# Source license: Apache-2.0.

"""Megatron Bridge for Gemma 4 text-only (CausalLM).

Supports all Gemma 4 text variants:
  - MoE (``enable_moe_block=True``): ``Gemma4ForCausalLM`` (26B-A4B and similar)
  - Dense (``enable_moe_block=False``): same HF class, built from ``Gemma4DenseModelConfig``

Usage::

  AutoBridge.from_hf_pretrained("google/gemma-4-26B-A4B")
    └─ Gemma4Bridge (registered for Gemma4ForCausalLM)
         ├─ get_model_config()  MoE   → Gemma4ModelConfig
         │                      Dense → Gemma4DenseModelConfig
         └─ mapping_registry()  MoE path   → _moe_mapping_registry()
                                 Dense path → _dense_mapping_registry()
"""

import re
from copy import copy
from typing import Any, Mapping

import torch

from megatron.bridge.conversion.mapping_registry import MegatronMappingRegistry
from megatron.bridge.conversion.model_bridge import MegatronModelBridge, WeightConversionTask
from megatron.bridge.conversion.param_mapping import (
    AutoMapping,
    FusedExpertMapping,
    FusedGatedExpertMapping,
    GatedMLPMapping,
    QKVMapping,
    ReplicatedMapping,
    split_qkv_weights,
)
from megatron.bridge.conversion.peft_bridge import ABSENT_PROJECTION
from megatron.bridge.conversion.transformers_compat import (
    rope_local_base_freq_from_hf,
    rope_theta_from_hf,
)
from megatron.bridge.conversion.utils import mcore_to_hf_window_size
from megatron.bridge.hf_pretrained.causal_lm import PreTrainedCausalLM
from megatron.bridge.models.gemma.gemma4_builder import gemma4_moe_layer_spec
from megatron.bridge.models.gemma.gemma4_config import Gemma4DenseModelConfig, Gemma4ModelConfig
from megatron.bridge.utils import fusions
from megatron.core.activations import fast_gelu
from megatron.core.models.gpt.gpt_model import GPTModel
from megatron.core.transformer.enums import AttnBackend

# Register Gemma4 custom module types for AutoMapping
AutoMapping.register_module_type("Gemma4TEDotProductAttention", "replicated")
AutoMapping.register_module_type("Gemma4SelfAttention", "replicated")
AutoMapping.register_module_type("Gemma4TransformerLayer", "replicated")
AutoMapping.register_module_type("Gemma4TopKRouter", "replicated")
AutoMapping.register_module_type("Gemma4MoELayer", "replicated")
AutoMapping.register_module_type("SharedExpertMLP", "column")
# The MoE layer spec uses this post-norm linear as linear_proj. Unregistered, its name falls
# through to AutoMapping's norm fallback and the weight would be treated as replicated.
AutoMapping.register_module_type("TERowParallelLinearLayerNorm", "row")


class _Gemma4QKVMapping(QKVMapping):
    """QKV mapping tolerating missing v_proj on global attention layers (K=V)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.allow_hf_name_mismatch = True


class _Gemma4DenseQKVMapping(QKVMapping):
    """QKV mapping tolerating missing k_proj AND v_proj on shared-KV layers."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.allow_hf_name_mismatch = True


class _Gemma4DenseKNormMapping(AutoMapping):
    """K-norm mapping tolerating a missing k_norm on shared-KV layers."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.allow_hf_name_mismatch = True


def _infer_attn_pattern(layer_types: list[str]) -> tuple[int, int] | list[str]:
    """Use a compact cycle when possible, otherwise preserve the per-layer pattern."""
    for i, lt in enumerate(layer_types):
        if lt == "full_attention":
            sliding_count = i
            full_count = 0
            for j in range(i, len(layer_types)):
                if layer_types[j] == "full_attention":
                    full_count += 1
                else:
                    break
            pattern = (sliding_count, full_count)
            cycle = ["sliding_attention"] * sliding_count + ["full_attention"] * full_count
            reconstructed = [cycle[index % len(cycle)] for index in range(len(layer_types))]
            return pattern if reconstructed == layer_types else list(layer_types)
    return (len(layer_types), 0)


def _attention_config_value(
    hf_config: Any,
    layer_type: str,
    field_name: str,
    default: Any,
    *,
    legacy_field_name: str | None = None,
) -> Any:
    """Read an attention field from a concrete HF layer config when available."""
    layer_types = getattr(hf_config, "layer_types", None)
    per_layer_config = getattr(hf_config, "per_layer_config", None)
    if isinstance(layer_types, (list, tuple)) and per_layer_config is not None:
        try:
            layer_index = layer_types.index(layer_type)
        except ValueError:
            pass
        else:
            return getattr(per_layer_config[layer_index], field_name, default)

    # Transformers 5.15 rejects direct reads of fields that vary by layer.
    # Older configs instead serialize separate flat local/global field names.
    fallback_name = legacy_field_name or field_name
    return getattr(hf_config, "__dict__", {}).get(fallback_name, default)


# Builder configs describing a Gemma 4 variant.
_Gemma4Config = Gemma4ModelConfig | Gemma4DenseModelConfig


def _is_dense(config: _Gemma4Config) -> bool:
    """Return whether a builder config describes a dense Gemma 4 model."""
    return isinstance(config, Gemma4DenseModelConfig)


def _layer_types_from_provider(provider: _Gemma4Config) -> list[str]:
    """Reconstruct the Hugging Face per-layer attention pattern."""
    if _is_dense(provider):
        pattern = provider.window_attn_skip_freq
    else:
        pattern = provider.interleaved_attn_pattern

    if (
        not _is_dense(provider)
        and isinstance(pattern, (list, tuple))
        and len(pattern) == 2
        and all(isinstance(value, int) and not isinstance(value, bool) for value in pattern)
    ):
        sliding_count, full_count = pattern
        cycle = ["sliding_attention"] * sliding_count + ["full_attention"] * full_count
        layer_types = (
            [cycle[index % len(cycle)] for index in range(provider.num_layers)] if cycle else []
        )
    elif isinstance(pattern, list):
        layer_types = [
            (
                value
                if isinstance(value, str)
                else "sliding_attention" if bool(value) else "full_attention"
            )
            for value in pattern
        ]
    elif isinstance(pattern, tuple) and len(pattern) == 2:
        sliding_count, full_count = pattern
        cycle = ["sliding_attention"] * sliding_count + ["full_attention"] * full_count
        layer_types = (
            [cycle[index % len(cycle)] for index in range(provider.num_layers)] if cycle else []
        )
    elif isinstance(pattern, int) and pattern > 0:
        layer_types = [
            "sliding_attention" if layer_number % pattern else "full_attention"
            for layer_number in range(1, provider.num_layers + 1)
        ]
    else:
        layer_types = ["full_attention"] * provider.num_layers

    if layer_types:
        layer_types[-1] = "full_attention"
    return layer_types


def _rope_parameters_from_provider(provider: _Gemma4Config) -> dict[str, dict]:
    """Reconstruct Gemma 4's dual local/global RoPE configuration."""
    if _is_dense(provider):
        local_base = provider.sliding_window_rope_base
        global_base = provider.full_attention_rope_base
        global_partial_factor = provider.full_attention_rope_partial_factor
    else:
        rotary_base = provider.rotary_base
        if isinstance(rotary_base, (list, tuple)) and len(rotary_base) == 2:
            local_base, global_base = rotary_base
        else:
            local_base = global_base = rotary_base
        global_partial_factor = provider.global_rotary_percent

    return {
        "full_attention": {
            "partial_rotary_factor": global_partial_factor,
            "rope_theta": global_base,
            "rope_type": "proportional",
        },
        "sliding_attention": {"rope_theta": local_base, "rope_type": "default"},
    }


# Gemma 4 dense settings the HF config does not carry; Megatron Bridge's provider held them as class defaults.
_GEMMA4_DENSE_DEFAULTS: dict[str, Any] = {
    "make_vocab_size_divisible_by": 128,
    "gated_linear_unit": True,
    "add_bias_linear": False,
    # fast_gelu == gelu(x, approximate="tanh"), registered as "gelu_pytorch_tanh" for HF export.
    "activation_func": fast_gelu,
    "scale_embeddings_by_hidden_size": True,
    "share_embeddings_and_output_weights": True,
    "position_embedding_type": "rope",
    "rotary_percent": 1.0,
    "attention_dropout": 0.0,
    "hidden_dropout": 0.0,
    "fp16": False,
    "params_dtype": torch.bfloat16,
    "autocast_dtype": torch.bfloat16,
    "use_cpu_initialization": False,
    "num_moe_experts": None,
    "moe_router_topk": None,
    "moe_ffn_hidden_size": None,
}

# Gemma 4 MoE settings Megatron Bridge's provider held as class defaults; values mapped from HF take precedence.
_GEMMA4_MOE_DEFAULTS: dict[str, Any] = {
    "seq_length": 262_144,
    "position_embedding_type": "rope",
    "share_embeddings_and_output_weights": True,
    "normalization": "RMSNorm",
    "layernorm_zero_centered_gamma": False,
    "layernorm_epsilon": 1e-6,
    "interleaved_attn_pattern": (5, 1),
    "attention_dropout": 0.0,
    "hidden_dropout": 0.0,
    "attention_backend": AttnBackend.auto,
    "global_rotary_percent": 0.25,
    "gated_linear_unit": True,
    "add_bias_linear": False,
    "activation_func": fast_gelu,
    "num_moe_experts": 128,
    "moe_router_topk": 8,
    "moe_ffn_hidden_size": 704,
    "moe_shared_expert_intermediate_size": 2112,
    "moe_shared_expert_overlap": False,
    "moe_shared_expert_gate": False,
    "moe_grouped_gemm": True,
    "moe_token_dispatcher_type": "alltoall",
    "moe_router_load_balancing_type": "aux_loss",
    "moe_router_pre_softmax": True,
    "moe_router_dtype": "fp32",
    "moe_aux_loss_coeff": 0.001,
    "moe_permute_fusion": True,
    "moe_layer_freq": 1,
    "flash_decode": False,
    "scatter_embedding_sequence_parallel": True,
    "fp16": False,
}

# Bridge's GPTModelProvider defaults that differ from the builder config's. The builder config takes them
# so it builds the same model as Megatron Bridge's provider path.
_GPT_PROVIDER_PARITY_DEFAULTS: dict[str, Any] = {
    "masked_softmax_fusion": True,
    "rope_scaling_factor": 1.0,
}


# ---------------------------------------------------------------------------
# Gemma4Bridge — text-only CausalLM bridge (MoE and Dense)
# ---------------------------------------------------------------------------


@MegatronModelBridge.register_bridge(
    source="Gemma4ForCausalLM", target=GPTModel, model_type="gemma4"
)
class Gemma4Bridge(MegatronModelBridge):
    """Megatron Bridge for Gemma 4 text-only (CausalLM).

    Dispatches to Dense or MoE path based on ``enable_moe_block`` in HF config:
    ``get_model_config()`` returns a ``Gemma4DenseModelConfig`` or ``Gemma4ModelConfig``.
    """

    MODEL_CONFIG_CLASS = Gemma4ModelConfig

    _CONDITIONAL_MOE_FIELDS = frozenset(
        {"num_moe_experts", "moe_router_topk", "moe_ffn_hidden_size"}
    )
    CONFIG_MAPPING = [
        mapping
        for mapping in MegatronModelBridge.CONFIG_MAPPING
        if mapping[0] not in {"head_dim", "num_key_value_heads"}
    ]

    def _should_map_hf_config_field(
        self, hf_config: Any, hf_name: str, megatron_name: str, value: Any
    ) -> bool:
        if megatron_name in self._CONDITIONAL_MOE_FIELDS:
            return getattr(hf_config, "enable_moe_block", True)
        return super()._should_map_hf_config_field(hf_config, hf_name, megatron_name, value)

    def text_only_pretrained(self, hf_pretrained: PreTrainedCausalLM) -> PreTrainedCausalLM:
        """A standalone Gemma 4 text checkpoint already contains only language weights."""
        return hf_pretrained

    def _text_config(self) -> Any | None:
        """Return the text config used to dispatch dense vs MoE behavior."""
        return getattr(self, "hf_config", None)

    def _is_dense_config(self) -> bool:
        """Return whether the current HF config describes a dense Gemma 4 model."""
        if getattr(self, "_is_dense", False):
            return True
        text_config = self._text_config()
        return text_config is not None and not getattr(text_config, "enable_moe_block", False)

    def hf_config_to_model_config(
        self, hf_config: Any
    ) -> Gemma4ModelConfig | Gemma4DenseModelConfig:
        """Build the dense or MoE Gemma 4 builder config from a Gemma 4 text config."""
        if self.MODEL_CONFIG_CLASS is None:
            return super().hf_config_to_model_config(hf_config)
        config_class = (
            Gemma4ModelConfig
            if getattr(hf_config, "enable_moe_block", False)
            else Gemma4DenseModelConfig
        )
        return self._build_model_config(config_class, self._text_model_config_kwargs(hf_config))

    def _text_model_config_kwargs(self, hf_config: Any) -> dict[str, Any]:
        """Flat builder config kwargs for a Gemma 4 text config, dense or MoE.

        The vision-language bridge reuses them for its language model. They omit the MoE layer
        spec, which ``_build_model_config()`` adds for builder configs only.
        """
        if not getattr(hf_config, "enable_moe_block", False):
            self._is_dense = True
            config_kwargs = {
                **_GPT_PROVIDER_PARITY_DEFAULTS,
                **self._dense_config_kwargs(hf_config),
            }
            # MegatronModelBridge.hf_config_to_model_config_kwargs() adds these builder defaults on
            # the MoE path; the dense path maps its fields by hand, so add them here.
            config_kwargs.update(
                attention_softmax_in_fp32=False,
                cross_entropy_loss_fusion=True,
                deallocate_pipeline_outputs=True,
                gradient_accumulation_fusion=fusions.can_enable_gradient_accumulation_fusion(),
            )
            return config_kwargs

        self._is_dense = False
        config_kwargs = self._moe_config_kwargs(
            super().hf_config_to_model_config_kwargs(hf_config), hf_config
        )
        for name, value in _GPT_PROVIDER_PARITY_DEFAULTS.items():
            config_kwargs.setdefault(name, value)
        return config_kwargs

    def _build_model_config(
        self,
        config_class: type[Gemma4ModelConfig] | type[Gemma4DenseModelConfig],
        config_kwargs: dict[str, Any],
    ) -> Gemma4ModelConfig | Gemma4DenseModelConfig:
        """Construct a Gemma 4 builder config, or a subclass of one, from flat kwargs."""
        if issubclass(config_class, Gemma4ModelConfig):
            config_kwargs = {**config_kwargs, "transformer_layer_spec": gemma4_moe_layer_spec}
        transformer_config_class = config_class.transformer_config_class
        model_kwargs, transformer_kwargs = self._partition_model_config_kwargs(
            config_kwargs, config_class, transformer_config_class
        )
        return config_class(
            transformer=transformer_config_class(**transformer_kwargs), **model_kwargs
        )

    def _dense_config_kwargs(self, hf_config) -> dict[str, Any]:
        """Flat dense settings for ``Gemma4DenseModelConfig``."""
        rope_params = getattr(hf_config, "rope_parameters", {}) or {}
        sliding_rope = rope_params.get("sliding_attention", {})
        full_rope = rope_params.get("full_attention", {})
        num_attention_heads = hf_config.num_attention_heads
        num_query_groups = _attention_config_value(
            hf_config,
            "sliding_attention",
            "num_key_value_heads",
            getattr(hf_config, "__dict__", {}).get("num_key_value_heads", 4),
        )
        num_global_query_groups = _attention_config_value(
            hf_config,
            "full_attention",
            "num_key_value_heads",
            num_query_groups,
            legacy_field_name="num_global_key_value_heads",
        )

        self._dense_num_attention_heads = num_attention_heads
        self._dense_num_query_groups = num_query_groups
        self._dense_num_global_query_groups = num_global_query_groups

        layer_types = getattr(hf_config, "layer_types", None)
        if layer_types is not None:
            layer_types = [layer_type == "sliding_attention" for layer_type in layer_types]

        sliding_window = getattr(hf_config, "sliding_window", 512)

        return dict(
            _GEMMA4_DENSE_DEFAULTS,
            num_layers=hf_config.num_hidden_layers,
            hidden_size=hf_config.hidden_size,
            ffn_hidden_size=hf_config.intermediate_size,
            num_attention_heads=num_attention_heads,
            num_query_groups=num_query_groups,
            kv_channels=_attention_config_value(hf_config, "sliding_attention", "head_dim", 256),
            global_kv_channels=_attention_config_value(
                hf_config, "full_attention", "head_dim", 512, legacy_field_name="global_head_dim"
            ),
            num_global_query_groups=num_global_query_groups,
            seq_length=hf_config.max_position_embeddings,
            vocab_size=hf_config.vocab_size,
            normalization="RMSNorm",
            layernorm_epsilon=hf_config.rms_norm_eps,
            window_size=(sliding_window - 1, 0),
            window_attn_skip_freq=layer_types if layer_types is not None else 6,
            sliding_window_rope_base=sliding_rope.get("rope_theta", 10000.0),
            full_attention_rope_base=full_rope.get("rope_theta", 1000000.0),
            full_attention_rope_partial_factor=full_rope.get("partial_rotary_factor", 0.25),
            num_kv_shared_layers=getattr(hf_config, "num_kv_shared_layers", 0),
            use_double_wide_mlp=getattr(hf_config, "use_double_wide_mlp", False),
            attention_k_eq_v=getattr(hf_config, "attention_k_eq_v", False),
            per_layer_embed_vocab_size=getattr(
                hf_config, "vocab_size_per_layer_input", hf_config.vocab_size
            ),
            per_layer_embed_dim=getattr(hf_config, "hidden_size_per_layer_input", 256),
            final_logit_softcapping=getattr(hf_config, "final_logit_softcapping", None),
            bf16=True,
        )

    def _moe_config_kwargs(self, base_kwargs: dict[str, Any], hf_config) -> dict[str, Any]:
        """Add Gemma 4 MoE settings to kwargs mapped from ``CONFIG_MAPPING`` for ``Gemma4ModelConfig``."""
        config_kwargs = dict(base_kwargs)
        config_kwargs["num_query_groups"] = _attention_config_value(
            hf_config,
            "sliding_attention",
            "num_key_value_heads",
            getattr(hf_config, "__dict__", {}).get("num_key_value_heads", 4),
        )
        for name, value in _GEMMA4_MOE_DEFAULTS.items():
            config_kwargs.setdefault(name, value)

        config_kwargs.update(
            window_size=getattr(hf_config, "sliding_window", 1024),
            rotary_base=(rope_local_base_freq_from_hf(hf_config), rope_theta_from_hf(hf_config)),
            softmax_scale=1.0,
            kv_channels=_attention_config_value(hf_config, "sliding_attention", "head_dim", 256),
            qk_layernorm=True,
            global_head_dim=_attention_config_value(
                hf_config, "full_attention", "head_dim", 512, legacy_field_name="global_head_dim"
            ),
            num_global_key_value_heads=_attention_config_value(
                hf_config,
                "full_attention",
                "num_key_value_heads",
                2,
                legacy_field_name="num_global_key_value_heads",
            ),
            attention_k_eq_v=getattr(hf_config, "attention_k_eq_v", False),
        )

        rope_params = getattr(hf_config, "rope_parameters", {})
        if isinstance(rope_params, dict):
            full_attn_rope = rope_params.get("full_attention", {})
            config_kwargs["global_rotary_percent"] = full_attn_rope.get(
                "partial_rotary_factor", 0.25
            )

        layer_types = getattr(hf_config, "layer_types", None)
        if layer_types:
            config_kwargs["interleaved_attn_pattern"] = _infer_attn_pattern(layer_types)

        if getattr(hf_config, "enable_moe_block", False):
            config_kwargs.update(
                num_moe_experts=getattr(hf_config, "num_experts", 128),
                moe_router_topk=getattr(hf_config, "top_k_experts", 8),
                moe_ffn_hidden_size=getattr(hf_config, "moe_intermediate_size", 704),
                moe_shared_expert_intermediate_size=getattr(hf_config, "intermediate_size", 2112),
                moe_shared_expert_overlap=False,
                moe_shared_expert_gate=False,
                moe_layer_freq=1,
            )

        config_kwargs.update(
            final_logit_softcapping=getattr(hf_config, "final_logit_softcapping", 30.0),
            bf16=True,
            params_dtype=torch.bfloat16,
            autocast_dtype=torch.bfloat16,
            make_vocab_size_divisible_by=128,
        )
        return config_kwargs

    @classmethod
    def megatron_to_hf_config(cls, provider: _Gemma4Config) -> dict:
        """Preserve Gemma 4 architecture fields affected by config conversion.

        Accepts a builder config, which exposes its nested transformer fields as attributes.
        """
        hf_config = super().megatron_to_hf_config(provider)
        dtype = hf_config.pop("torch_dtype", None)
        if dtype is not None:
            hf_config["dtype"] = dtype
        hf_config.pop("partial_rotary_factor", None)
        hf_config.pop("rope_theta", None)
        is_moe = provider.num_moe_experts is not None
        window_size = provider.window_size
        hf_config.update(
            {
                "attention_k_eq_v": provider.attention_k_eq_v,
                "enable_moe_block": is_moe,
                "final_logit_softcapping": provider.final_logit_softcapping,
                "global_head_dim": (
                    provider.global_head_dim if is_moe else provider.global_kv_channels
                ),
                "head_dim": provider.kv_channels,
                "hidden_size_per_layer_input": getattr(provider, "per_layer_embed_dim", 0),
                "layer_types": _layer_types_from_provider(provider),
                "num_kv_shared_layers": getattr(provider, "num_kv_shared_layers", 0),
                "num_global_key_value_heads": (
                    provider.num_global_key_value_heads
                    if is_moe
                    else provider.num_global_query_groups
                ),
                "num_key_value_heads": provider.num_query_groups,
                "rope_parameters": _rope_parameters_from_provider(provider),
                "sliding_window": mcore_to_hf_window_size(window_size),
                "use_double_wide_mlp": getattr(provider, "use_double_wide_mlp", False),
                "vocab_size_per_layer_input": getattr(
                    provider, "per_layer_embed_vocab_size", provider.vocab_size
                ),
            }
        )
        if is_moe:
            hf_config.update(
                {
                    "intermediate_size": provider.moe_shared_expert_intermediate_size,
                    "moe_intermediate_size": provider.moe_ffn_hidden_size,
                    "num_experts": provider.num_moe_experts,
                    "top_k_experts": provider.moe_router_topk,
                }
            )
            hf_config.pop("num_experts_per_tok", None)
        return hf_config

    def _get_fused_adapter_linear_out_slices(
        self, megatron_model, base_hf_weight_names, linear_out_tensor, is_expert=False
    ):
        """Split LoRA B with this layer's QKV geometry and omit HF's shared projections."""
        prefix = self._hf_layer_prefix() + "layers."
        if not self._is_fused_qkv(base_hf_weight_names) or not all(
            name.startswith(prefix) for name in base_hf_weight_names
        ):
            return super()._get_fused_adapter_linear_out_slices(
                megatron_model, base_hf_weight_names, linear_out_tensor, is_expert
            )

        config = megatron_model[0].config
        layer_index = int(base_hf_weight_names[0].removeprefix(prefix).split(".", 1)[0])
        layer_types = getattr(self._text_config(), "layer_types", None)
        if layer_types is None:
            # Older HF configs omit layer_types. Infer the geometry from the fused rows as in Bridge.
            sliding_rows = (
                config.num_attention_heads + 2 * config.num_query_groups
            ) * config.kv_channels
            is_global = linear_out_tensor.shape[0] != sliding_rows
        else:
            is_global = layer_types[layer_index] == "full_attention"
        if is_global:
            config = copy(config)
            if hasattr(config, "global_head_dim"):  # MoE
                config.kv_channels = config.global_head_dim
                config.num_query_groups = config.num_global_key_value_heads
            else:  # Dense
                config.kv_channels = config.global_kv_channels
                config.num_query_groups = config.num_global_query_groups
        q, k, v = split_qkv_weights(
            config, linear_out_tensor, feature_dim=linear_out_tensor.shape[-1]
        )
        projections = {"q_proj": q, "k_proj": k, "v_proj": v}
        return {
            name: (
                ABSENT_PROJECTION
                if self._is_synthesized_kv_weight(name)
                or (is_global and config.attention_k_eq_v and name.endswith(".v_proj.weight"))
                else projections[self._infer_qkv_projection_from_name(name)]
            )
            for name in base_hf_weight_names
        }

    def _get_base_hf_param_names_for_adapter(
        self, mapping_registry, global_base_prefix, adapter_key, base_suffix
    ):
        names = super()._get_base_hf_param_names_for_adapter(
            mapping_registry, global_base_prefix, adapter_key, base_suffix
        )
        if adapter_key in ("adapter_k", "adapter_v"):
            return [name for name in names if not self._is_synthesized_kv_weight(name)]
        return names

    def _is_synthesized_kv_weight(self, hf_name: str) -> bool:
        """Return whether a K/V projection or K norm exists only in the Megatron model.

        Transformers neither creates nor saves the K/V projections and K norm of shared-KV
        layers, and global layers with K = V have no V projection.
        """
        match = re.search(
            r"(?:^|\.)layers\.(\d+)\.self_attn\.(k_proj|v_proj|k_norm)\.weight$", hf_name
        )
        if match is None:
            return False

        layer_index = int(match.group(1))
        weight = match.group(2)
        text_config = self._text_config()
        if text_config is None:
            return False

        num_hidden_layers = getattr(text_config, "num_hidden_layers", 0)
        num_kv_shared_layers = getattr(text_config, "num_kv_shared_layers", 0)
        first_kv_shared_layer = num_hidden_layers - num_kv_shared_layers
        if num_kv_shared_layers > 0 and layer_index >= first_kv_shared_layer:
            return True

        layer_types = getattr(text_config, "layer_types", None)
        if weight != "v_proj" or not getattr(text_config, "attention_k_eq_v", False):
            return False
        if layer_types is None:
            # Gemma4TextConfig defaults to global attention every sixth layer and on the last.
            return (layer_index + 1) % 6 == 0 or layer_index + 1 == num_hidden_layers
        return layer_index < len(layer_types) and layer_types[layer_index] == "full_attention"

    def maybe_modify_converted_hf_weight(
        self,
        task: WeightConversionTask | None,
        converted_weights_dict: dict[str, torch.Tensor],
        hf_state_dict: Mapping[str, torch.Tensor] | None,
    ) -> dict[str, torch.Tensor]:
        """Drop the K/V weights that exist only in the Megatron model on export."""
        if hf_state_dict:
            return {
                hf_name: tensor
                for hf_name, tensor in converted_weights_dict.items()
                if hf_name in hf_state_dict
            }

        synthesized_names = {
            hf_name for hf_name in converted_weights_dict if self._is_synthesized_kv_weight(hf_name)
        }
        if not synthesized_names:
            return converted_weights_dict
        return {
            hf_name: tensor
            for hf_name, tensor in converted_weights_dict.items()
            if hf_name not in synthesized_names
        }

    def maybe_modify_loaded_hf_weight(
        self, hf_param: str | dict[str, str], hf_state_dict: Mapping[str, torch.Tensor]
    ) -> torch.Tensor:
        """Handle special weight loading for Gemma 4."""
        if (
            isinstance(hf_param, str)
            and hf_param.endswith("self_attn.k_norm.weight")
            and hf_param not in hf_state_dict
        ):
            if not self._is_synthesized_kv_weight(hf_param):
                raise ValueError(
                    f"Hugging Face checkpoint is missing {hf_param}; only shared-KV layers may omit "
                    "their K norm."
                )
            # Shared-KV layers reuse an earlier layer's keys, so this norm never runs. Transformers
            # neither creates nor saves it there and initializes a K norm to ones.
            q_norm_name = hf_param[: -len("k_norm.weight")] + "q_norm.weight"
            return torch.ones_like(hf_state_dict[q_norm_name])
        if isinstance(hf_param, dict) and "v" in hf_param:
            k_name = hf_param["k"]
            v_name = hf_param["v"]
            q_name = hf_param["q"]

            if k_name not in hf_state_dict and v_name not in hf_state_dict:
                q_weight = hf_state_dict[q_name]
                text_config = self._text_config()
                num_q_heads = getattr(
                    text_config,
                    "num_attention_heads",
                    getattr(self, "_dense_num_attention_heads", 8),
                )
                kv_head_dim = q_weight.shape[0] // num_q_heads
                num_kv_heads = _attention_config_value(
                    text_config,
                    "sliding_attention",
                    "num_key_value_heads",
                    getattr(self, "_dense_num_query_groups", 2),
                )
                layer_match = re.search(r"layers\.(\d+)\.", q_name)
                layer_types = getattr(text_config, "layer_types", None)
                if layer_match and layer_types:
                    layer_idx = int(layer_match.group(1))
                    if layer_idx < len(layer_types) and layer_types[layer_idx] == "full_attention":
                        num_global_kv_heads = _attention_config_value(
                            text_config,
                            "full_attention",
                            "num_key_value_heads",
                            getattr(self, "_dense_num_global_query_groups", None),
                            legacy_field_name="num_global_key_value_heads",
                        )
                        if num_global_kv_heads is not None:
                            num_kv_heads = num_global_kv_heads
                elif getattr(self, "_dense_num_global_query_groups", None) is not None:
                    num_kv_heads = self._dense_num_global_query_groups
                kv_shape = (num_kv_heads * kv_head_dim, q_weight.shape[1])
                k_zero = torch.zeros(kv_shape, dtype=q_weight.dtype, device=q_weight.device)
                return {"q": q_weight, "k": k_zero, "v": torch.zeros_like(k_zero)}

            if v_name not in hf_state_dict and k_name in hf_state_dict:
                hf_weights = {}
                for role, name in hf_param.items():
                    if role == "v":
                        hf_weights[role] = hf_state_dict[k_name].clone()
                    else:
                        hf_weights[role] = hf_state_dict[name]
                return hf_weights

        return super().maybe_modify_loaded_hf_weight(hf_param, hf_state_dict)

    def mapping_registry(self) -> MegatronMappingRegistry:
        if self._is_dense_config():
            return self._dense_mapping_registry()
        return self._moe_mapping_registry()

    def _dense_mapping_registry(self, megatron_prefix: str = "") -> MegatronMappingRegistry:
        """Parameter mappings for the Dense variant."""
        mp = megatron_prefix
        hp = self._hf_layer_prefix()
        param_mappings = {
            f"{mp}embedding.word_embeddings.weight": f"{hp}embed_tokens.weight",
            f"{mp}decoder.final_layernorm.weight": f"{hp}norm.weight",
            f"{mp}per_layer_embedding.weight": f"{hp}embed_tokens_per_layer.weight",
            f"{mp}per_layer_model_proj.weight": f"{hp}per_layer_model_projection.weight",
            f"{mp}decoder.layers.*.input_layernorm.weight": f"{hp}layers.*.input_layernorm.weight",
            f"{mp}decoder.layers.*.post_self_attn_layernorm.weight": f"{hp}layers.*.post_attention_layernorm.weight",
            f"{mp}decoder.layers.*.pre_mlp_layernorm.weight": f"{hp}layers.*.pre_feedforward_layernorm.weight",
            f"{mp}decoder.layers.*.post_mlp_layernorm.weight": f"{hp}layers.*.post_feedforward_layernorm.weight",
            f"{mp}decoder.layers.*.self_attention.q_layernorm.weight": f"{hp}layers.*.self_attn.q_norm.weight",
            f"{mp}decoder.layers.*.self_attention.linear_proj.weight": f"{hp}layers.*.self_attn.o_proj.weight",
            f"{mp}decoder.layers.*.mlp.linear_fc2.weight": f"{hp}layers.*.mlp.down_proj.weight",
        }
        mapping_list = [
            AutoMapping(megatron_param=m, hf_param=h) for m, h in param_mappings.items()
        ]
        mapping_list.append(
            _Gemma4DenseKNormMapping(
                megatron_param=f"{mp}decoder.layers.*.self_attention.k_layernorm.weight",
                hf_param=f"{hp}layers.*.self_attn.k_norm.weight",
            )
        )

        mapping_list.append(
            ReplicatedMapping(
                megatron_param=f"{mp}per_layer_proj_norm.weight",
                hf_param=f"{hp}per_layer_projection_norm.weight",
            )
        )
        mapping_list.extend(
            [
                ReplicatedMapping(
                    megatron_param=f"{mp}decoder.layers.*.per_layer_input_gate.weight",
                    hf_param=f"{hp}layers.*.per_layer_input_gate.weight",
                ),
                ReplicatedMapping(
                    megatron_param=f"{mp}decoder.layers.*.per_layer_projection.weight",
                    hf_param=f"{hp}layers.*.per_layer_projection.weight",
                ),
                ReplicatedMapping(
                    megatron_param=f"{mp}decoder.layers.*.post_per_layer_input_norm.weight",
                    hf_param=f"{hp}layers.*.post_per_layer_input_norm.weight",
                ),
                ReplicatedMapping(
                    megatron_param=f"{mp}decoder.layers.*.layer_scalar",
                    hf_param=f"{hp}layers.*.layer_scalar",
                ),
                _Gemma4DenseQKVMapping(
                    megatron_param=f"{mp}decoder.layers.*.self_attention.linear_qkv.weight",
                    q=f"{hp}layers.*.self_attn.q_proj.weight",
                    k=f"{hp}layers.*.self_attn.k_proj.weight",
                    v=f"{hp}layers.*.self_attn.v_proj.weight",
                ),
                GatedMLPMapping(
                    megatron_param=f"{mp}decoder.layers.*.mlp.linear_fc1.weight",
                    gate=f"{hp}layers.*.mlp.gate_proj.weight",
                    up=f"{hp}layers.*.mlp.up_proj.weight",
                ),
            ]
        )
        return MegatronMappingRegistry(*mapping_list)

    def _hf_layer_prefix(self) -> str:
        """Text-only CausalLM: weights at ``model.*``; override in VL subclass."""
        return "model."

    def _moe_mapping_registry(self, megatron_prefix: str = "") -> MegatronMappingRegistry:
        """Parameter mappings for the MoE variant."""
        mp = megatron_prefix
        hp = self._hf_layer_prefix()
        param_mappings = {
            f"{mp}embedding.word_embeddings.weight": f"{hp}embed_tokens.weight",
            f"{mp}decoder.final_layernorm.weight": f"{hp}norm.weight",
            f"{mp}decoder.layers.*.self_attention.linear_qkv.layer_norm_weight": (
                f"{hp}layers.*.input_layernorm.weight"
            ),
            f"{mp}decoder.layers.*.self_attention.q_layernorm.weight": f"{hp}layers.*.self_attn.q_norm.weight",
            f"{mp}decoder.layers.*.self_attention.k_layernorm.weight": f"{hp}layers.*.self_attn.k_norm.weight",
            f"{mp}decoder.layers.*.self_attention.linear_proj.weight": f"{hp}layers.*.self_attn.o_proj.weight",
            f"{mp}decoder.layers.*.self_attention.linear_proj.post_layernorm.weight": (
                f"{hp}layers.*.post_attention_layernorm.weight"
            ),
            f"{mp}decoder.layers.*.pre_mlp_layernorm.weight": f"{hp}layers.*.pre_feedforward_layernorm_2.weight",
            f"{mp}decoder.layers.*.mlp.shared_experts.linear_fc2.weight": f"{hp}layers.*.mlp.down_proj.weight",
            f"{mp}decoder.layers.*.mlp.post_shared_expert_layernorm.weight": (
                f"{hp}layers.*.post_feedforward_layernorm_1.weight"
            ),
            f"{mp}decoder.layers.*.mlp.router.weight": f"{hp}layers.*.router.proj.weight",
        }

        mapping_list = [
            AutoMapping(megatron_param=m, hf_param=h) for m, h in param_mappings.items()
        ]
        mapping_list.extend(
            [
                _Gemma4QKVMapping(
                    megatron_param=f"{mp}decoder.layers.*.self_attention.linear_qkv.weight",
                    q=f"{hp}layers.*.self_attn.q_proj.weight",
                    k=f"{hp}layers.*.self_attn.k_proj.weight",
                    v=f"{hp}layers.*.self_attn.v_proj.weight",
                ),
                GatedMLPMapping(
                    megatron_param=f"{mp}decoder.layers.*.mlp.shared_experts.linear_fc1.weight",
                    gate=f"{hp}layers.*.mlp.gate_proj.weight",
                    up=f"{hp}layers.*.mlp.up_proj.weight",
                ),
                FusedGatedExpertMapping(
                    megatron_param=f"{mp}decoder.layers.*.mlp.experts.linear_fc1.weight*",
                    hf_param=f"{hp}layers.*.experts.gate_up_proj",
                ),
                FusedExpertMapping(
                    megatron_param=f"{mp}decoder.layers.*.mlp.experts.linear_fc2.weight*",
                    hf_param=f"{hp}layers.*.experts.down_proj",
                ),
                ReplicatedMapping(
                    megatron_param=f"{mp}decoder.layers.*.layer_scalar",
                    hf_param=f"{hp}layers.*.layer_scalar",
                ),
                ReplicatedMapping(
                    megatron_param=f"{mp}decoder.layers.*.mlp.router.per_expert_scale",
                    hf_param=f"{hp}layers.*.router.per_expert_scale",
                ),
                ReplicatedMapping(
                    megatron_param=f"{mp}decoder.layers.*.mlp.router.scale",
                    hf_param=f"{hp}layers.*.router.scale",
                ),
                ReplicatedMapping(
                    megatron_param=f"{mp}decoder.layers.*.pre_shared_expert_layernorm.weight",
                    hf_param=f"{hp}layers.*.pre_feedforward_layernorm.weight",
                ),
                ReplicatedMapping(
                    megatron_param=f"{mp}decoder.layers.*.mlp.post_moe_layernorm.weight",
                    hf_param=f"{hp}layers.*.post_feedforward_layernorm_2.weight",
                ),
                ReplicatedMapping(
                    megatron_param=f"{mp}decoder.layers.*.post_ffn_layernorm.weight",
                    hf_param=f"{hp}layers.*.post_feedforward_layernorm.weight",
                ),
            ]
        )
        return MegatronMappingRegistry(*mapping_list)
