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

# Adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/98c67c6336235e790d7cd3c5b48b58f8b57baf32/src/megatron/bridge/models/inkling/inkling2_bridge.py
# Source license: Apache-2.0.

# Mini support adapted from:
# https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/9881ba7165616907b072dc0147fb81b9e4e9772d/src/megatron/bridge/models/inkling/inkling2_bridge.py
# Source license: Apache-2.0.

"""Hugging Face <-> Megatron conversion for Inkling2."""

import json
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from safetensors import safe_open
from transformers import PretrainedConfig

from megatron.bridge.conversion.mapping_registry import MegatronMappingRegistry
from megatron.bridge.conversion.model_bridge import (
    ExportWeightDtype,
    MegatronModelBridge,
    WeightConversionTask,
    validate_export_weight_dtype,
)
from megatron.bridge.conversion.param_mapping import (
    AutoMapping,
    ColumnParallelMapping,
    FusedExpertMapping,
    FusedGatedExpertMapping,
    ReplicatedMapping,
    RowParallelMapping,
)
from megatron.bridge.models.inkling.inkling2.inkling2_config import Inkling2ModelConfig
from megatron.bridge.models.inkling.inkling2.inkling2_quantization import (
    LazyQuantizedExperts,
    align_precision_config,
    companion_keys,
    expert_format,
    quantize_mxfp8_like,
    quantize_nvfp4_like,
)
from megatron.bridge.models.inkling.inkling2.modeling.model import Inkling2Model
from megatron.bridge.utils.common import extract_expert_number_from_param

_LLM = "model.llm"
# The release's vision_config keys, which the image encoder reads.
_VISION_KEYS = (
    "temporal_patch_size",
    "native_patch_size",
    "adapter_merge_size",
    "projection_hidden_dim",
    "projector_bias",
    "hidden_size",
    "num_hidden_layers",
    "num_attention_heads",
    "mlp_ratio",
    "posemb_grid_size",
    "layer_norm_eps",
)
# Release vision_config keys that Transformers' own Inkling2 vision config (v5.23.0) names differently.
_VISION_KEY_ALIASES = {
    "native_patch_size": "patch_size",
    "adapter_merge_size": "spatial_merge_size",
}
_EXPERT_SUFFIXES = (".mlp.experts.w13_weight", ".mlp.experts.w2_weight")
_SCALE_SUFFIXES = ("_scale", "_amax", "_outer_scale_denominator")
# Tensors the model holds in FP32 and the release stores in FP32: the AttnRes queries and the router biases.
_FLOAT32_PARAM_SUFFIXES = (
    ".attn_res_query",
    ".mlp_res_query",
    ".output_res_query",
    ".mlp.router.expert_bias",
)
# The dtypes of a plain export: hf_quant_config.json lists plain tensors in BF16 or FP32 groups only
# (align_precision_config).
_PLAIN_EXPORT_WEIGHT_DTYPES = (torch.bfloat16, torch.float32)
# Safetensors header dtypes of the tensors an Inkling2 checkpoint stores.
_SAFETENSORS_DTYPES = {
    "BF16": "bfloat16",
    "F16": "float16",
    "F32": "float32",
    "U8": "uint8",
    "F8_E4M3": "float8_e4m3fn",
}


def _replace_text(path: Path, text: str) -> None:
    """Write ``text`` to a staged file and move it over ``path``, so a reader never sees a partial file."""
    staged = path.with_name(f".{path.name}.tmp")
    staged.write_text(text)
    staged.replace(path)


def _vision_config_dict(
    vision_config: Mapping[str, Any] | PretrainedConfig | None,
) -> dict[str, Any]:
    """Return the image encoder settings under the release's keys.

    The release stores ``vision_config`` as a dict; native Transformers configs hold it as a config object
    that reads the same keys as attributes and writes two of them under aliases, which a dict read here may use. Keys the encoder does not read, such as the decoder width that Transformers'
    classes add, are left out.
    """
    if vision_config is None:
        return {}
    if not isinstance(vision_config, Mapping):
        return {key: getattr(vision_config, key) for key in _VISION_KEYS}
    settings = {}
    for key in _VISION_KEYS:
        alias = _VISION_KEY_ALIASES.get(key)
        if key in vision_config:
            settings[key] = vision_config[key]
        elif alias in vision_config:
            settings[key] = vision_config[alias]
    return settings


class _InterleavedGatedExpertMapping(FusedGatedExpertMapping):
    """Fused ``[E, 2I, H]`` experts whose gate and up rows alternate: ``g0, u0, g1, u1, ...``."""

    def local_hf_param_specs(self, global_param_name: str | None = None) -> tuple:
        """Interleaved rows have no contiguous per-expert gate/up views."""
        return ()

    def local_mxfp8_params(self, *args, **kwargs):
        """Native MXFP8 transport cannot express the interleaved row layout."""
        raise ValueError(
            f"{self.megatron_param}: native MXFP8 export does not support interleaved gate/up rows"
        )

    def hf_to_megatron(self, hf_weights, megatron_module: torch.nn.Module) -> torch.Tensor:
        """Split one expert's interleaved rows into gate and up before TP distribution."""
        expert_weight = hf_weights[extract_expert_number_from_param(self.megatron_param)]
        return self._gated_mapping.hf_to_megatron(
            {"gate": expert_weight[0::2].contiguous(), "up": expert_weight[1::2].contiguous()},
            megatron_module,
        )

    @staticmethod
    def _interleave_gate_up(gate, up):
        return torch.stack((gate, up), dim=-2).flatten(-3, -2)

    def adapter_output_to_hf(self, weight: torch.Tensor) -> torch.Tensor:
        """Alternate gate and up rows independently for each expert's LoRA B."""
        gate, up = weight.chunk(2, dim=-2)
        return self._interleave_gate_up(gate, up)

    def megatron_to_hf(self, megatron_weights, megatron_module) -> dict[str, torch.Tensor]:
        """Interleave gate and up rows back into the HF expert layout."""
        converted = self._gated_mapping.megatron_to_hf(megatron_weights, megatron_module)
        fused = {}
        for name, gate in converted.items():
            if not name.endswith(".gate"):
                continue
            base_name = name[: -len(".gate")]
            up = converted.get(f"{base_name}.up")
            if up is not None:
                fused[base_name] = self._interleave_gate_up(gate, up)
        return fused


@MegatronModelBridge.register_bridge(
    source="Inkling2ForConditionalGeneration", target=Inkling2Model, model_type="inkling2"
)
class Inkling2Bridge(MegatronModelBridge):
    """Megatron Bridge for Inkling2 checkpoints.

    Routed experts stored as NVFP4 or MXFP8 are imported in BF16 and quantized
    back against their source scales on export, so an unchanged model exports
    the source bytes. Other tensors keep their source dtype, including the FP32
    AttnRes queries and router biases.

    A plain export (``weight_dtype=torch.bfloat16``, ``--export-weight-dtype
    bfloat16``) writes the experts in BF16 without their scale tensors, keeps
    the FP32 tensors in FP32 as ``hf_quant_config.json`` requires, and lists
    the experts there as BF16. That is the model as Bridge trains it, so a
    fine-tuned model exports without quantizing onto the source scales.

    Example:
        >>> from megatron.bridge import AutoBridge
        >>> bridge = AutoBridge.from_hf_pretrained("thinkingmachines/Inkling-2-Small")
        >>> model_config = bridge.get_model_config()
    """

    FLOAT32_PARAM_SUFFIXES = _FLOAT32_PARAM_SUFFIXES
    MODEL_CONFIG_CLASS = Inkling2ModelConfig
    ADDITIONAL_FILE_PATTERNS = [
        "hf_quant_config.json",
        "processor_config.json",
        "chat_template.jinja",
        "tiktoken/*",
        "mtp.safetensors",
    ]
    PLAIN_EXPORT_IGNORED_SOURCE_KEY_SUFFIXES = (
        MegatronModelBridge.PLAIN_EXPORT_IGNORED_SOURCE_KEY_SUFFIXES
        + tuple(f"{expert}{scale}" for expert in _EXPERT_SUFFIXES for scale in _SCALE_SUFFIXES)
    )

    def prepare_hf_adapter(self, adapter_state: dict, adapter_config: dict) -> None:
        """Translate release checkpoint targets to their names and row order in Transformers."""
        from transformers.conversion_mapping import get_checkpoint_conversion_mapping
        from transformers.core_model_loading import (
            WeightConverter,
            WeightRenaming,
            rename_source_key,
        )

        from megatron.bridge.conversion.peft_bridge import (
            _build_target_parameter_prefixes,
            _order_target_parameters,
        )

        # A custom modeling implementation consumes its own checkpoint names.
        if self.trust_remote_code and any(
            key.startswith("AutoModel") for key in (getattr(self.hf_config, "auto_map", None) or {})
        ):
            return
        # Transformers applies the outer model's renames, then the nested text model's.
        rules = get_checkpoint_conversion_mapping(self.hf_config.model_type)
        if not rules:
            return
        text_type = getattr(self.hf_config.text_config, "model_type", None)
        text_rules = get_checkpoint_conversion_mapping(text_type) or []
        for rule in text_rules:
            rule.scope_prefix = "model.language_model"
        rules.extend(text_rules)
        renames = [rule for rule in rules if isinstance(rule, WeightRenaming)]
        converters = [rule for rule in rules if isinstance(rule, WeightConverter)]

        def native_target(name):
            return rename_source_key(name, renames, converters)[0]

        modules = adapter_config["target_modules"]
        parameters = adapter_config.get("target_parameters", [])
        native = {name: native_target(name + ".weight").removesuffix(".weight") for name in modules}
        native.update({name: native_target(name) for name in parameters})
        native_parameters = _order_target_parameters([native[name] for name in parameters])
        # PEFT nests parameter wrappers in name order, which changes when both expert
        # projections are targeted (w13/w2 become gate_up_proj/down_proj).
        old_prefixes = _build_target_parameter_prefixes(parameters)
        new_prefixes = _build_target_parameter_prefixes(native_parameters)
        old_prefixes.update({name: f"base_model.model.{name}" for name in modules})
        new_prefixes.update({native[name]: f"base_model.model.{native[name]}" for name in modules})
        renamed = {}
        for source, old_prefix in old_prefixes.items():
            for suffix in (".lora_A.weight", ".lora_B.weight"):
                tensor = adapter_state[old_prefix + suffix]
                if (
                    source.endswith(".mlp.experts.w13_weight")
                    and native[source].endswith(".experts.gate_up_proj")
                    and suffix == ".lora_B.weight"
                ):
                    # Packed PEFT B is [out, rank * experts]. Transformers groups gate rows first.
                    tensor = torch.cat((tensor[0::2], tensor[1::2]))
                elif native[source] == "lm_head" and suffix == ".lora_B.weight":
                    # Older Transformers only renames unembed. Newer versions also unpad it.
                    _, converter = rename_source_key(source + ".weight", renames, converters)
                    text = self.hf_config.text_config
                    rows = text.unpadded_vocab_size if converter is not None else text.vocab_size
                    tensor = tensor[:rows].contiguous()
                renamed[new_prefixes[native[source]] + suffix] = tensor
        adapter_state.clear()
        adapter_state.update(renamed)
        adapter_config["target_modules"] = [native[name] for name in modules]
        if parameters:
            adapter_config["target_parameters"] = native_parameters
        adapter_config["rank_pattern"] = {
            native[name]: rank for name, rank in adapter_config["rank_pattern"].items()
        }

    def hf_config_to_model_config_kwargs(self, hf_config: PretrainedConfig) -> dict[str, Any]:
        """Map the nested Inkling2 text configuration onto ``Inkling2ModelConfig`` kwargs."""
        text = hf_config.text_config
        unsupported = {
            "n_shared_experts": getattr(text, "n_shared_experts", 0) != 0,
            # Native Mini omits the pre-affine flags, which are always off.
            "pre_norm_pre_affine": getattr(text, "pre_norm_pre_affine", False),
            "final_norm_pre_affine": getattr(text, "final_norm_pre_affine", False),
            "q_bias": getattr(text, "q_bias", False),
            "o_bias": getattr(text, "o_bias", False),
            "distinct local attention shapes": (
                text.swa_head_dim != text.head_dim
                or text.swa_num_attention_heads != text.num_attention_heads
                or text.swa_num_key_value_heads != text.num_key_value_heads
            ),
            # Megatron Core's SiTU-GLU soft-caps the up projection only together with the gate.
            "mlp_up_softcap without mlp_gate_softcap": bool(text.mlp_up_softcap)
            and not text.mlp_gate_softcap,
        }
        if any(unsupported.values()):
            raise ValueError(
                f"Unsupported Inkling2 configuration: {[name for name, value in unsupported.items() if value]}"
            )
        config_kwargs = super().hf_config_to_model_config_kwargs(text)
        vision_config = _vision_config_dict(hf_config.vision_config)
        config_kwargs.update(
            normalization="RMSNorm",
            gated_linear_unit=True,
            add_bias_linear=False,
            add_qkv_bias=False,
            position_embedding_type="none",
            share_embeddings_and_output_weights=False,
            seq_length=4096,
            ffn_hidden_size=text.intermediate_size,
            moe_ffn_hidden_size=text.intermediate_size,
            moe_router_score_function="sigmoid",
            moe_router_enable_expert_bias=getattr(text, "use_gate_bias", True),
            moe_router_bias_update_rate=0.0,
            moe_router_topk_scaling_factor=text.route_scale,
            moe_router_dtype="fp32",
            moe_router_load_balancing_type="none",
            moe_aux_loss_coeff=0.0,
            moe_grouped_gemm=True,
            moe_token_dispatcher_type="alltoall",
            moe_permute_fusion=True,
            expert_tensor_parallel_size=1,
            # The experts' softcapped SwiGLU is Megatron Core's SiTU-GLU, run by the fused weighted kernel.
            activation_func=F.silu,
            activation_func_tanh_clamp_scale=text.mlp_gate_softcap or None,
            activation_func_tanh_clamp_scale_linear=text.mlp_up_softcap or None,
            use_te_activation_func=False,
            bias_activation_fusion=True,
            bias_dropout_fusion=False,
            hidden_dropout=0.0,
            attention_dropout=0.0,
            should_pad_vocab=False,
            # Each decoder block is a Hybrid attention layer followed by a MoE layer.
            num_layers=2 * text.num_hidden_layers,
            hybrid_layer_pattern="*E" * text.num_hidden_layers,
            # Layer outputs pack the AttnRes bank with the partial block; keep stage outputs allocated, as Kimi K3 does.
            deallocate_pipeline_outputs=False,
            logit_dtype=torch.float32,
            inkling2_local_layers=tuple(_local_layer_ids(text)),
            inkling2_sliding_window=text.sliding_window_size,
            inkling2_rel_dim=text.d_rel,
            inkling2_rel_extent=text.rel_extent,
            inkling2_qk_clip_threshold=text.qk_l2_clip_threshold,
            inkling2_rel_clip_threshold=text.rel_l2_clip_threshold,
            inkling2_value_norm=getattr(text, "use_value_norm_no_gamma", True),
            inkling2_log_scaling_n_floor=float(text.log_scaling_n_floor),
            inkling2_log_scaling_alpha=text.log_scaling_alpha,
            inkling2_sconv_kernel_size=text.sconv_kernel_size,
            inkling2_attn_res_block_size=text.n_layers_per_attn_res_block,
            inkling2_attn_res_normalize_values=getattr(text, "attn_res_normalize_values", True),
            inkling2_final_logit_softcap=text.final_logit_softcapping,
            inkling2_unpadded_vocab_size=text.unpadded_vocab_size,
            vision_config=vision_config,
            image_token_id=hf_config.image_token_id if vision_config else None,
        )
        return config_kwargs

    @classmethod
    def megatron_to_hf_config(cls, model_config: Inkling2ModelConfig) -> dict[str, Any]:
        """Translate a saved ``Inkling2ModelConfig`` back into the release's nested config layout.

        This inverts ``hf_config_to_model_config_kwargs``. ``AutoBridge.from_auto_config`` projects the
        result onto the reference config and takes what the Megatron model does not hold from it: the
        draft model's ``mtp_config``, ``model_max_length``, ``dtype``, and ``eos_token_id``.

        Raises:
            ValueError: If the model was built without the image encoder. Transformers' ``Inkling2Config``
                always builds one, so such a model has no release-format config.
        """
        if not isinstance(model_config, Inkling2ModelConfig):
            raise TypeError(f"Expected Inkling2ModelConfig, got {type(model_config).__name__}.")
        if not model_config.vision_config:
            raise ValueError(
                "Inkling2 exports need the image encoder: Transformers' Inkling2Config always builds one, so a "
                "model converted without it has no release-format config."
            )
        transformer = model_config.transformer
        n_floor = transformer.inkling2_log_scaling_n_floor
        num_blocks = transformer.num_layers // 2
        local_layers = set(transformer.inkling2_local_layers)
        text_config = {
            "hidden_size": transformer.hidden_size,
            # Each decoder block is a Hybrid attention layer followed by a MoE layer.
            "num_hidden_layers": num_blocks,
            "num_attention_heads": transformer.num_attention_heads,
            "num_key_value_heads": transformer.num_query_groups,
            "head_dim": transformer.kv_channels,
            "vocab_size": model_config.vocab_size,
            "unpadded_vocab_size": transformer.inkling2_unpadded_vocab_size,
            "d_rel": transformer.inkling2_rel_dim,
            "rel_extent": transformer.inkling2_rel_extent,
            # The import rejects attention biases, pre-affine norms, shared experts, and distinct local attention
            # shapes, so the Megatron model has none of them.
            "q_bias": False,
            "o_bias": False,
            "log_scaling_n_floor": int(n_floor) if float(n_floor).is_integer() else n_floor,
            "log_scaling_alpha": transformer.inkling2_log_scaling_alpha,
            "rms_norm_eps": transformer.layernorm_epsilon,
            "pre_norm_pre_affine": False,
            "final_norm_pre_affine": False,
            "use_value_norm_no_gamma": transformer.inkling2_value_norm,
            "qk_l2_clip_threshold": transformer.inkling2_qk_clip_threshold,
            "rel_l2_clip_threshold": transformer.inkling2_rel_clip_threshold,
            "local_layer_ids": list(transformer.inkling2_local_layers),
            "sconv_kernel_size": transformer.inkling2_sconv_kernel_size,
            "final_logit_softcapping": transformer.inkling2_final_logit_softcap,
            "swa_head_dim": transformer.kv_channels,
            "swa_num_attention_heads": transformer.num_attention_heads,
            "swa_num_key_value_heads": transformer.num_query_groups,
            "sliding_window_size": transformer.inkling2_sliding_window,
            "n_layers_per_attn_res_block": transformer.inkling2_attn_res_block_size,
            "attn_res_normalize_values": transformer.inkling2_attn_res_normalize_values,
            "n_routed_experts": transformer.num_moe_experts,
            "num_experts_per_tok": transformer.moe_router_topk,
            "n_shared_experts": 0,
            "intermediate_size": transformer.moe_ffn_hidden_size,
            "mlp_gate_softcap": transformer.activation_func_tanh_clamp_scale or 0.0,
            "mlp_up_softcap": transformer.activation_func_tanh_clamp_scale_linear or 0.0,
            "route_scale": transformer.moe_router_topk_scaling_factor,
            "use_gate_bias": transformer.moe_router_enable_expert_bias,
            # Transformers' own Inkling2 config (v5.23.0) holds two of these fields under other names and derives a
            # per-layer layout. AutoBridge.from_auto_config keeps only the keys of the reference config, so these are
            # written in both layouts, and the one the reference uses is kept.
            "moe_intermediate_size": transformer.moe_ffn_hidden_size,
            "conv_kernel_size": transformer.inkling2_sconv_kernel_size,
            "layer_types": [
                "hybrid_sliding" if layer in local_layers else "hybrid"
                for layer in range(num_blocks)
            ],
        }
        # The same for the image encoder: Transformers' layout renames two keys, derives the MLP width, and
        # records the decoder width, which it checks against the decoder.
        vision_config = dict(model_config.vision_config)
        for key, alias in _VISION_KEY_ALIASES.items():
            if key in vision_config:
                vision_config[alias] = vision_config[key]
        if "hidden_size" in vision_config and "mlp_ratio" in vision_config:
            vision_config["intermediate_size"] = int(
                vision_config["hidden_size"] * vision_config["mlp_ratio"]
            )
        vision_config["text_hidden_size"] = transformer.hidden_size
        hf_config = {
            "architectures": ["Inkling2ForConditionalGeneration"],
            "model_type": "inkling2",
            "text_config": text_config,
            "vision_config": vision_config,
            "tie_word_embeddings": model_config.share_embeddings_and_output_weights,
        }
        if model_config.image_token_id is not None:
            hf_config["image_token_id"] = model_config.image_token_id
        return hf_config

    def mapping_registry(self) -> MegatronMappingRegistry:
        """Map each Inkling2 block to its Hybrid attention and MoE layers, the AttnRes queries, and the image encoder.

        Decoder block ``i`` is Hybrid layer ``2 * i`` (attention) and ``2 * i + 1`` (MoE).
        """
        if self.hf_config is None:
            raise ValueError("Inkling2 mapping construction requires the Hugging Face config")
        text = self.hf_config.text_config
        local_layers = set(_local_layer_ids(text))
        mappings: list = [
            AutoMapping("embedding.word_embeddings.weight", f"{_LLM}.embed.weight"),
            AutoMapping("output_layer.weight", f"{_LLM}.unembed.weight"),
            ReplicatedMapping("embed_norm.weight", f"{_LLM}.embed_norm.weight"),
            ReplicatedMapping("decoder.final_norm.weight", f"{_LLM}.norm.weight"),
            ReplicatedMapping("vision.**", "model.visual.**"),
        ]
        for index in range(text.num_hidden_layers):
            hf_layer = f"{_LLM}.layers.{index}"
            hf_attention = f"{hf_layer}.attn"
            attention_layer = f"decoder.layers.{2 * index}"
            attention = f"{attention_layer}.self_attention"
            moe_layer = f"decoder.layers.{2 * index + 1}"
            for megatron_name, hf_name in (
                ("linear_q.weight", "wq_du.weight"),
                ("linear_k.weight", "wk_dv.weight"),
                ("linear_v.weight", "wv_dv.weight"),
                ("linear_r.weight", "wr_du.weight"),
                ("linear_gate.weight", "gate_attn.weight"),
                ("linear_sink.weight", "attn_sink_proj.weight"),
                ("q_clip_scale", "q_l2_clip.scale"),
                ("r_clip_scale", "rel_l2_clip.scale"),
            ):
                mappings.append(
                    ColumnParallelMapping(
                        f"{attention}.{megatron_name}", f"{hf_attention}.{hf_name}"
                    )
                )
            mappings += [
                RowParallelMapping(
                    f"{attention}.linear_proj.weight", f"{hf_attention}.wo_ud.weight"
                ),
                ReplicatedMapping(f"{attention}.rel_proj", f"{hf_attention}.rel_logits_proj.proj"),
                ReplicatedMapping(f"{attention}.out_conv_weight", f"{hf_layer}.attn_sconv.weight"),
                ReplicatedMapping(
                    f"{moe_layer}.pre_mlp_layernorm.weight", f"{hf_layer}.mlp_norm.weight"
                ),
                ReplicatedMapping(f"{moe_layer}.mlp_conv_weight", f"{hf_layer}.mlp_sconv.weight"),
                ReplicatedMapping(f"{moe_layer}.mlp.router.weight", f"{hf_layer}.mlp.gate.weight"),
                ReplicatedMapping(
                    f"{moe_layer}.mlp.router.expert_bias", f"{hf_layer}.mlp.gate.bias"
                ),
                _InterleavedGatedExpertMapping(
                    f"{moe_layer}.mlp.experts.linear_fc1.weight*",
                    f"{hf_layer}.mlp.experts.w13_weight",
                ),
                FusedExpertMapping(
                    f"{moe_layer}.mlp.experts.linear_fc2.weight*",
                    f"{hf_layer}.mlp.experts.w2_weight",
                ),
                _InterleavedGatedExpertMapping(
                    f"{moe_layer}.mlp.experts.local_experts.*.linear_fc1.weight",
                    f"{hf_layer}.mlp.experts.w13_weight",
                ),
                FusedExpertMapping(
                    f"{moe_layer}.mlp.experts.local_experts.*.linear_fc2.weight",
                    f"{hf_layer}.mlp.experts.w2_weight",
                ),
                ReplicatedMapping(
                    f"{moe_layer}.mlp_res_query", f"{_LLM}.attn_res.mlp_queries.{index}"
                ),
            ]
            # Local blocks have static K/V convolutions and one input norm; full-attention
            # blocks have dynamic K/V convolutions and separate Q/K/V input norms.
            if index in local_layers:
                mappings += [
                    ReplicatedMapping(
                        f"{attention_layer}.input_layernorm.weight", f"{hf_layer}.attn_norm.weight"
                    ),
                    ColumnParallelMapping(
                        f"{attention}.k_conv_weight", f"{hf_attention}.k_sconv.weight"
                    ),
                    ColumnParallelMapping(
                        f"{attention}.v_conv_weight", f"{hf_attention}.v_sconv.weight"
                    ),
                ]
            else:
                mappings += [
                    ReplicatedMapping(
                        f"{attention_layer}.input_layernorm.weight",
                        f"{hf_layer}.q_input_norm.weight",
                    ),
                    ReplicatedMapping(
                        f"{attention_layer}.k_input_norm.weight", f"{hf_layer}.k_input_norm.weight"
                    ),
                    ReplicatedMapping(
                        f"{attention_layer}.v_input_norm.weight", f"{hf_layer}.v_input_norm.weight"
                    ),
                ]
                for prefix in ("k", "v"):
                    mappings += [
                        RowParallelMapping(
                            f"{attention}.{prefix}_conv_static",
                            f"{hf_attention}.{prefix}_sconv.static_w",
                        ),
                        ColumnParallelMapping(
                            f"{attention}.{prefix}_conv_proj",
                            f"{hf_attention}.{prefix}_sconv.weight_proj",
                        ),
                    ]
            if index > 0:
                mappings.append(
                    ReplicatedMapping(
                        f"{attention_layer}.attn_res_query",
                        f"{_LLM}.attn_res.attn_queries.{index - 1}",
                    )
                )
        last_moe_layer = 2 * text.num_hidden_layers - 1
        mappings.append(
            ReplicatedMapping(
                f"decoder.layers.{last_moe_layer}.output_res_query", f"{_LLM}.attn_res.output_query"
            )
        )
        return MegatronMappingRegistry(*mappings)

    def build_conversion_tasks(
        self,
        hf_pretrained: Any,
        megatron_model: list[torch.nn.Module],
        weight_dtype: ExportWeightDtype = "source",
        *,
        exclude_module_types: tuple[type[torch.nn.Module], ...] = (),
        exclude_param_patterns: tuple[str, ...] = (),
    ) -> list[WeightConversionTask]:
        """Build the conversion tasks, with the FP32 tensors exported in FP32 by a plain export.

        A plain export casts each task's weights to the task's ``weight_dtype``. The AttnRes queries and router
        biases are FP32 in the model and in the release, whose ``hf_quant_config.json`` lists them as FP32, so
        their tasks export in FP32 whatever dtype the export requests.

        Raises:
            ValueError: If a plain export requests a dtype other than BF16 or FP32, which
                ``hf_quant_config.json`` cannot list. The export then stops before writing any weight.
        """
        validate_export_weight_dtype(weight_dtype)
        if (
            isinstance(weight_dtype, torch.dtype)
            and weight_dtype not in _PLAIN_EXPORT_WEIGHT_DTYPES
        ):
            raise ValueError(
                "Inkling2 plain exports write BF16 or FP32, the dtypes hf_quant_config.json can list; "
                f"got {weight_dtype}."
            )
        tasks = super().build_conversion_tasks(
            hf_pretrained,
            megatron_model,
            weight_dtype,
            exclude_module_types=exclude_module_types,
            exclude_param_patterns=exclude_param_patterns,
        )
        if not isinstance(weight_dtype, torch.dtype):
            return tasks
        return [
            (
                replace(task, weight_dtype=torch.float32)
                if task.global_param_name.endswith(self.FLOAT32_PARAM_SUFFIXES)
                else task
            )
            for task in tasks
        ]

    @staticmethod
    def get_hf_import_param_names(
        hf_param: str | dict[str, str], available_hf_param_names: set[str] | None = None
    ) -> tuple[str, ...]:
        """Declare the scale tensors consumed with quantized expert weights."""
        names = MegatronModelBridge.get_hf_import_param_names(hf_param, available_hf_param_names)
        if available_hf_param_names is None:
            return names
        extra = []
        for name in names:
            if name.endswith(_EXPERT_SUFFIXES):
                extra.extend(companion_keys(name, expert_format(name, available_hf_param_names)))
        return tuple(dict.fromkeys((*names, *extra)))

    def maybe_modify_loaded_hf_weight(
        self, hf_param: str | dict[str, str], hf_state_dict: Mapping[str, torch.Tensor]
    ) -> torch.Tensor | dict[str, torch.Tensor] | LazyQuantizedExperts:
        """Read fused quantized experts lazily, one dequantized expert per access."""
        if isinstance(hf_param, str) and hf_param.endswith(_EXPERT_SUFFIXES):
            source = getattr(hf_state_dict, "source", None)
            keys = set(hf_state_dict.keys())
            fmt = expert_format(hf_param, keys)
            if fmt is not None and source is not None and hasattr(source, "key_to_filename_map"):
                return LazyQuantizedExperts(source, hf_param, fmt)
            if fmt is not None:
                raise ValueError(
                    f"Quantized Inkling2 experts {hf_param} require a safetensors checkpoint source"
                )
        return super().maybe_modify_loaded_hf_weight(hf_param, hf_state_dict)

    def _accumulate_grouped_export(
        self,
        task: WeightConversionTask,
        converted_weights_dict: dict[str, torch.Tensor],
        model_config,
        grouped_buffers: dict[str, dict[int, torch.Tensor]],
        hf_state_dict: Mapping[str, torch.Tensor],
        grouped_sources: dict[str, list[str]] | None = None,
    ) -> dict[str, torch.Tensor] | None:
        """Quantize each completed fused expert tensor back to its source format and scales."""
        merged = super()._accumulate_grouped_export(
            task,
            converted_weights_dict,
            model_config,
            grouped_buffers,
            hf_state_dict,
            grouped_sources,
        )
        if merged is None or task.skip_requantize:
            return merged
        keys = set(hf_state_dict.keys())
        result: dict[str, torch.Tensor] = {}
        for name, weight in merged.items():
            fmt = expert_format(name, keys) if name.endswith(_EXPERT_SUFFIXES) else None
            if fmt is None:
                result[name] = weight
                continue
            scales = {key: hf_state_dict[key] for key in companion_keys(name, fmt)}
            scale = scales[f"{name}_scale"]
            quantized = []
            for expert in range(weight.shape[0]):
                if fmt == "nvfp4":
                    quantized.append(
                        quantize_nvfp4_like(
                            weight[expert],
                            scale[expert].to(weight.device),
                            scales[f"{name}_amax"][expert],
                            scales[f"{name}_outer_scale_denominator"],
                        )
                    )
                else:
                    quantized.append(
                        quantize_mxfp8_like(weight[expert], scale[expert].to(weight.device))
                    )
            result[name] = torch.stack(quantized)
            result.update(scales)
        return result

    def postprocess_hf_export_weights(self, path: Path) -> None:
        """Describe the experts as the export wrote them, in ``hf_quant_config.json`` and ``config.json``.

        The precision config copied from the source still names the experts
        NVFP4 or MXFP8 after a plain export writes them in BF16. Runtimes that
        read it, such as the reference SGLang runtime, check each tensor's dtype
        against it, so the experts move to the BF16 group. A default export
        writes the source dtypes and leaves the file unchanged.

        Transformers, from v5.23.0, applies the release's MXFP8 quantization to
        an Inkling2 ``config.json`` without ``transformers_version``, which marks
        the release's own. A default export writes the experts as the source
        stores them, so its ``config.json`` drops the version, as the release's
        has none; a plain export's BF16 experts keep it, which tells Transformers
        that they are not quantized.
        """
        path = Path(path)
        config_path = path / "hf_quant_config.json"
        if not config_path.is_file():
            return
        index_path = path / "model.safetensors.index.json"
        if index_path.is_file():
            shards = sorted(set(json.loads(index_path.read_text())["weight_map"].values()))
        else:
            shards = sorted(shard.name for shard in path.glob("*.safetensors"))
        written_dtypes = {}
        for shard in shards:
            with safe_open(path / shard, framework="pt") as handle:
                for name in handle.keys():
                    dtype = handle.get_slice(name).get_dtype()
                    written_dtypes[name] = _SAFETENSORS_DTYPES.get(dtype, dtype.lower())
        config = json.loads(config_path.read_text())
        if align_precision_config(config, written_dtypes):
            _replace_text(config_path, json.dumps(config, indent=2) + "\n")
        hf_config_path = path / "config.json"
        quantized = any(
            name.endswith(_EXPERT_SUFFIXES) and dtype in ("uint8", "float8_e4m3fn")
            for name, dtype in written_dtypes.items()
        )
        if quantized and hf_config_path.is_file():
            hf_config = json.loads(hf_config_path.read_text())
            if hf_config.pop("transformers_version", None) is not None:
                # Laid out as Transformers writes it.
                _replace_text(
                    hf_config_path, json.dumps(hf_config, indent=2, sort_keys=True) + "\n"
                )


def _local_layer_ids(text):
    """Accept both release local-layer IDs and native Transformers layer types."""
    if hasattr(text, "local_layer_ids"):
        return text.local_layer_ids
    return [index for index, kind in enumerate(text.layer_types) if kind == "hybrid_sliding"]


LOOP_ARCHITECTURE = "Inkling2LoopForConditionalGeneration"
LOOP_MODEL_TYPE = "inkling2_loop"
# Native text config keeps both these loop fields and the release's ``loop_config``.
_LOOP_FIELDS = (
    ("loop_layer_index_start", "inkling2_loop_core_start", "core_start"),
    ("loop_layer_index_end", "inkling2_loop_core_end", "core_end"),
    ("loop_num_passes", "inkling2_loop_num_passes", "num_passes"),
    ("loop_gate_rank", "inkling2_loop_gate_rank", "gate_rank"),
)


@MegatronModelBridge.register_bridge(
    source=LOOP_ARCHITECTURE, target=Inkling2Model, model_type=LOOP_MODEL_TYPE
)
class Inkling2LoopBridge(Inkling2Bridge):
    """Bridge for Inkling 2 Mini (``model_type: inkling2_loop``).

    Core blocks share weights across fixed passes (``modeling_inkling2/loop.py``).
    Each has four low-rank controllers: attn/k/v on its attention layer and mlp
    on its MoE layer. The decoder holds FP32 cross-pass message queries.

    Example:
        >>> from megatron.bridge import AutoBridge
        >>> bridge = AutoBridge.from_hf_pretrained("thinkingmachines/Inkling-2-Mini")
        >>> model_config = bridge.get_model_config()
    """

    FLOAT32_PARAM_SUFFIXES = _FLOAT32_PARAM_SUFFIXES + (
        ".middle_cycle_cross_pass_queries",
        ".middle_cycle_cross_pass_kv_queries",
        ".gain_weight",
        ".forget_weight",
    )

    def hf_config_to_model_config_kwargs(self, hf_config: PretrainedConfig) -> dict[str, Any]:
        """Add the loop fields to the Inkling2 ``Inkling2ModelConfig`` kwargs."""
        text = hf_config.text_config
        if (
            getattr(text, "scoring_func", "sigmoid") != "sigmoid"
            or getattr(text, "attention_dropout", 0.0) != 0.0
            or not getattr(text, "use_value_norm_no_gamma", True)
            or not getattr(text, "attn_res_normalize_values", True)
        ):
            raise ValueError(
                "Mini requires sigmoid routing, zero attention dropout "
                "and normalized V/AttnRes values"
            )
        if hasattr(text, "local_layer_ids") and set(text.local_layer_ids) != {
            index for index, kind in enumerate(text.layer_types) if kind == "hybrid_sliding"
        }:
            raise ValueError(
                "Mini local_layer_ids and native layer_types must describe the same layers"
            )
        config_kwargs = super().hf_config_to_model_config_kwargs(hf_config)
        if getattr(text, "loop_config", None) and text.loop_config.get("is_varloop", False):
            raise ValueError(
                "Variable-pass looped Inkling2 checkpoints (is_varloop) are not supported."
            )
        for hf_name, megatron_name, _ in _LOOP_FIELDS:
            config_kwargs[megatron_name] = getattr(text, hf_name)
        return config_kwargs

    @classmethod
    def megatron_to_hf_config(cls, model_config: Inkling2ModelConfig) -> dict[str, Any]:
        """Write the looped architecture and its ``loop_config`` (in both of its layouts)."""
        hf_config = super().megatron_to_hf_config(model_config)
        transformer = model_config.transformer
        hf_config["architectures"] = [LOOP_ARCHITECTURE]
        hf_config["model_type"] = LOOP_MODEL_TYPE
        text_config = hf_config["text_config"]
        loop_config = {"is_varloop": False}
        for hf_name, megatron_name, release_name in _LOOP_FIELDS:
            text_config[hf_name] = getattr(transformer, megatron_name)
            loop_config[release_name] = getattr(transformer, megatron_name)
        text_config["loop_config"] = loop_config
        return hf_config

    def mapping_registry(self) -> MegatronMappingRegistry:
        """Map core controllers and cross-pass queries in addition to Inkling2 tensors."""
        registry = super().mapping_registry()
        text = self.hf_config.text_config
        mappings = list(registry.mappings)
        for block in range(text.loop_layer_index_start, text.loop_layer_index_end):
            for module, layer in (
                ("attn", 2 * block),
                ("k", 2 * block),
                ("v", 2 * block),
                ("mlp", 2 * block + 1),
            ):
                for weight in ("down_weight", "gain_weight", "forget_weight"):
                    mappings.append(
                        ReplicatedMapping(
                            f"decoder.layers.{layer}.controllers.{module}.{weight}",
                            f"{_LLM}.layers.{block}.controllers.{module}.{weight}",
                        )
                    )
        for name in ("middle_cycle_cross_pass_queries", "middle_cycle_cross_pass_kv_queries"):
            mappings.append(ReplicatedMapping(f"decoder.loop_queries.{name}", f"{_LLM}.{name}"))
        return MegatronMappingRegistry(*mappings)
