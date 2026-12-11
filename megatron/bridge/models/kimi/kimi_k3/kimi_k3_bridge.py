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

# Adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/98c67c6336235e790d7cd3c5b48b58f8b57baf32/src/megatron/bridge/models/kimi/kimi_k3_bridge.py
# Source license: Apache-2.0.

"""Hugging Face ↔ Megatron conversion for the Kimi K3 language backbone.

The initial parameter mapping was adapted from the Apache-2.0 Miles implementation:
https://github.com/radixark/miles/blob/dc62a0bd4b7af1c59ee2084852eb18b5585ec082/miles_plugins/mbridge/kimi_k3.py
"""

from collections.abc import Iterable, Mapping
from copy import copy
from typing import Any

import torch
import torch.nn.functional as F
from transformers import PretrainedConfig

from megatron.bridge.conversion import quantization_utils
from megatron.bridge.conversion.mapping_registry import MegatronMappingRegistry
from megatron.bridge.conversion.model_bridge import (
    ExportWeightDtype,
    HFSourcedWeightTuple,
    HFWeightTuple,
    MegatronModelBridge,
    WeightConversionTask,
    validate_export_weight_dtype,
)
from megatron.bridge.conversion.param_mapping import (
    AutoMapping,
    ColumnParallelMapping,
    GatedMLPMapping,
    ReplicatedMapping,
    RowParallelMapping,
)
from megatron.bridge.hf_pretrained.causal_lm import PreTrainedCausalLM
from megatron.bridge.hf_pretrained.state import SafeTensorsStateSource
from megatron.bridge.models.kimi.kimi_k3.kimi_k3_config import (
    KimiK3ModelConfig,
    kimi_k3_layer_pattern,
    validate_kimi_k3_geometry,
)
from megatron.core.models.hybrid.hybrid_model import HybridModel
from megatron.core.transformer.enums import AttnBackend


@MegatronModelBridge.register_bridge(
    source="KimiK3ForConditionalGeneration", target=HybridModel, model_type="kimi_k3"
)
class KimiK3Bridge(MegatronModelBridge):
    """Checkpoint conversion for the Kimi K3 language backbone.

    Example:
        >>> from megatron.bridge import AutoBridge
        >>> bridge = AutoBridge.from_hf_pretrained("moonshotai/Kimi-K3", trust_remote_code=True)
        >>> model_config = bridge.get_model_config()
    """

    MODEL_CONFIG_CLASS = KimiK3ModelConfig

    _HF_PASSTHROUGH_PREFIXES = ("vision_tower.", "mm_projector.")

    @classmethod
    def hf_to_megatron_activation(cls, hidden_act: str):
        """Use SiLU as the config marker; the K3 spec installs the exact SiTU module."""
        if hidden_act == "situ":
            return F.silu
        return super().hf_to_megatron_activation(hidden_act)

    @classmethod
    def megatron_to_hf_activation(cls, activation_func) -> str:
        """Serialize the custom activation with its Hugging Face name."""
        if activation_func is F.silu:
            return "situ"
        return super().megatron_to_hf_activation(activation_func)

    def hf_config_to_model_config_kwargs(self, hf_config: PretrainedConfig) -> dict[str, Any]:
        """Map the nested K3 language configuration to ``KimiK3ModelConfig`` kwargs."""
        text_config = getattr(hf_config, "text_config", hf_config)
        config_kwargs = super().hf_config_to_model_config_kwargs(text_config)

        moe_layer_freq = [0] * text_config.num_hidden_layers
        for layer_idx in range(text_config.first_k_dense_replace, text_config.num_hidden_layers):
            if layer_idx % text_config.moe_layer_freq == 0:
                moe_layer_freq[layer_idx] = 1
        linear_config = text_config.linear_attn_config

        config_kwargs.update(
            normalization="RMSNorm",
            gated_linear_unit=True,
            add_bias_linear=False,
            add_qkv_bias=False,
            share_embeddings_and_output_weights=False,
            qk_layernorm=True,
            multi_latent_attention=True,
            # K3's MLA layers apply no rotary embedding, and its KDA layers need none.
            position_embedding_type="none",
            attention_backend=AttnBackend.auto,
            moe_latent_size=text_config.routed_expert_hidden_size,
            moe_router_topk=text_config.num_experts_per_token,
            moe_router_score_function=text_config.moe_router_activation_func,
            moe_router_pre_softmax=True,
            moe_router_enable_expert_bias=True,
            moe_router_bias_update_rate=0.0,
            moe_router_dtype="fp32",
            moe_router_load_balancing_type="none",
            moe_aux_loss_coeff=0.0,
            moe_grouped_gemm=True,
            moe_shared_expert_intermediate_size=text_config.moe_intermediate_size
            * text_config.num_shared_experts,
            moe_shared_expert_overlap=False,
            moe_token_dispatcher_type="alltoall",
            moe_permute_fusion=True,
            num_layers=2 * text_config.num_hidden_layers,
            hybrid_layer_pattern=kimi_k3_layer_pattern(
                num_layers=text_config.num_hidden_layers,
                kda_layers=linear_config["kda_layers"],
                moe_layers=moe_layer_freq,
            ),
            is_hybrid_model=True,
            linear_conv_kernel_dim=linear_config["short_conv_kernel_size"],
            linear_key_head_dim=linear_config["head_dim"],
            linear_value_head_dim=linear_config["head_dim"],
            linear_num_key_heads=linear_config["num_heads"],
            linear_num_value_heads=linear_config["num_heads"],
            kimi_kda_layers=tuple(linear_config["kda_layers"]),
            kimi_linear_num_heads=linear_config["num_heads"],
            kimi_linear_head_dim=linear_config["head_dim"],
            kimi_linear_conv_kernel_size=linear_config["short_conv_kernel_size"],
            kimi_kda_gate_lower_bound=linear_config["gate_lower_bound"],
            kimi_attn_res_block_size=text_config.attn_res_block_size,
            use_te_activation_func=True,
            bias_activation_fusion=False,
            bias_dropout_fusion=False,
            hidden_dropout=0.0,
            attention_dropout=0.0,
            attention_softmax_in_fp32=True,
            disable_bf16_reduced_precision_matmul=True,
            apply_rope_fusion=False,
            gradient_accumulation_fusion=True,
            cross_entropy_fusion_impl="te",
            cross_entropy_loss_fusion=True,
            masked_softmax_fusion=True,
            persist_layer_norm=True,
            should_pad_vocab=False,
            deallocate_pipeline_outputs=False,
        )
        if text_config.use_grouped_topk:
            config_kwargs.update(
                moe_router_num_groups=text_config.num_expert_group,
                moe_router_group_topk=text_config.topk_group,
            )
        if text_config.attn_res_block_size < 1:
            raise ValueError("Kimi K3 AttnRes block size must be positive.")
        return config_kwargs

    @classmethod
    def megatron_to_hf_config(cls, config) -> dict:
        """Recover HF block counts and architecture from the native layer pattern."""
        validate_kimi_k3_geometry(config)
        pattern = config.hybrid_layer_pattern.replace("|", "")
        if len(pattern) % 2 or any(
            pattern[i] not in "K+" or pattern[i + 1] not in "-E" for i in range(0, len(pattern), 2)
        ):
            raise ValueError("Kimi K3 export requires alternating KDA/MLA and dense/expert layers.")
        blocks = len(pattern) // 2
        mask = [int(layer == "E") for layer in pattern[1::2]]
        first_moe = next((i for i, flag in enumerate(mask) if flag), blocks)
        frequency = next(
            (
                stride
                for stride in range(1, blocks + 1)
                if mask == [int(i >= first_moe and i % stride == 0) for i in range(blocks)]
            ),
            None,
        )
        if frequency is None:
            raise ValueError(
                "This expert-layer pattern cannot be represented by Kimi K3's HF MoE frequency."
            )
        shared = config.moe_shared_expert_intermediate_size or 0
        if shared % config.moe_ffn_hidden_size:
            raise ValueError(
                "Kimi K3 shared-expert width must be divisible by its expert intermediate size."
            )
        text = super().megatron_to_hf_config(config)
        text.pop("architectures", None)
        text.pop("model_type", None)
        text.update(
            num_hidden_layers=blocks,
            first_k_dense_replace=first_moe,
            moe_layer_freq=frequency,
            linear_attn_config={
                "kda_layers": [i + 1 for i, layer in enumerate(pattern[::2]) if layer == "K"],
                "num_heads": config.linear_num_key_heads,
                "head_dim": config.linear_key_head_dim,
                "short_conv_kernel_size": config.linear_conv_kernel_dim,
                "gate_lower_bound": config.kimi_kda_gate_lower_bound,
            },
            attn_res_block_size=config.kimi_attn_res_block_size,
            routed_expert_hidden_size=config.moe_latent_size,
            latent_moe_use_norm=True,
            num_shared_experts=shared // config.moe_ffn_hidden_size,
            num_experts_per_token=config.moe_router_topk,
            moe_router_activation_func=config.moe_router_score_function,
            use_grouped_topk=config.moe_router_num_groups is not None,
            num_expert_group=config.moe_router_num_groups,
            topk_group=config.moe_router_group_topk,
        )
        return {
            "architectures": ["KimiK3ForConditionalGeneration"],
            "model_type": "kimi_k3",
            "text_config": text,
        }

    def mapping_registry(self) -> MegatronMappingRegistry:
        """Map K3's nested language model and custom layer parameters."""
        prefix = "language_model.model"
        megatron_layer = "decoder.layers.*"
        hf_layer = f"{prefix}.layers.*"
        megatron_attention = f"{megatron_layer}.self_attention"
        hf_attention = f"{hf_layer}.self_attn"

        auto_mappings = [
            ("embedding.word_embeddings.weight", f"{prefix}.embed_tokens.weight"),
            ("output_layer.weight", "language_model.lm_head.weight"),
        ]
        replicated_mappings = [
            ("decoder.final_norm.weight", f"{prefix}.norm.weight"),
            (f"{megatron_layer}.input_layernorm.weight", f"{hf_layer}.input_layernorm.weight"),
            (f"{megatron_attention}.f_a_proj.weight", f"{hf_attention}.f_a_proj.weight"),
            (f"{megatron_attention}.o_norm.weight", f"{hf_attention}.o_norm.weight"),
            (f"{megatron_attention}.q_a_proj.weight", f"{hf_attention}.q_a_proj.weight"),
            (f"{megatron_attention}.q_a_layernorm.weight", f"{hf_attention}.q_a_layernorm.weight"),
            (
                f"{megatron_attention}.kv_a_proj_with_mqa.weight",
                f"{hf_attention}.kv_a_proj_with_mqa.weight",
            ),
            (
                f"{megatron_attention}.kv_a_layernorm.weight",
                f"{hf_attention}.kv_a_layernorm.weight",
            ),
            (
                f"{megatron_layer}.self_attention_res_norm.weight",
                f"{hf_layer}.self_attention_res_norm.weight",
            ),
            (
                f"{megatron_layer}.self_attention_res_proj.weight",
                f"{hf_layer}.self_attention_res_proj.weight",
            ),
            (
                f"{megatron_layer}.pre_mlp_layernorm.weight",
                f"{hf_layer}.post_attention_layernorm.weight",
            ),
            (f"{megatron_layer}.mlp_res_norm.weight", f"{hf_layer}.mlp_res_norm.weight"),
            (f"{megatron_layer}.mlp_res_proj.weight", f"{hf_layer}.mlp_res_proj.weight"),
            (f"{megatron_layer}.mlp.router.weight", f"{hf_layer}.block_sparse_moe.gate.weight"),
            (
                f"{megatron_layer}.mlp.router.expert_bias",
                f"{hf_layer}.block_sparse_moe.gate.e_score_correction_bias",
            ),
            (
                f"{megatron_layer}.mlp.fc1_latent_proj.weight",
                f"{hf_layer}.block_sparse_moe.routed_expert_down_proj.weight",
            ),
            (
                f"{megatron_layer}.mlp.routed_expert_norm.weight",
                f"{hf_layer}.block_sparse_moe.routed_expert_norm.weight",
            ),
            (
                f"{megatron_layer}.mlp.fc2_latent_proj.weight",
                f"{hf_layer}.block_sparse_moe.routed_expert_up_proj.weight",
            ),
        ]
        column_parallel_mappings = [
            (f"{megatron_attention}.{name}", f"{hf_attention}.{name}")
            for name in (
                "q_proj.weight",
                "k_proj.weight",
                "v_proj.weight",
                "q_conv1d.weight",
                "k_conv1d.weight",
                "v_conv1d.weight",
                "A_log",
                "dt_bias",
                "f_b_proj.weight",
                "b_proj.weight",
                "g_proj.weight",
                "q_b_proj.weight",
                "kv_b_proj.weight",
            )
        ]
        row_parallel_mappings = [
            (f"{megatron_attention}.o_proj.weight", f"{hf_attention}.o_proj.weight"),
            (f"{megatron_layer}.mlp.linear_fc2.weight", f"{hf_layer}.mlp.down_proj.weight"),
            (
                f"{megatron_layer}.mlp.shared_experts.linear_fc2.weight",
                f"{hf_layer}.block_sparse_moe.shared_experts.down_proj.weight",
            ),
            (
                f"{megatron_layer}.mlp.experts.linear_fc2.weight*",
                f"{hf_layer}.block_sparse_moe.experts.*.w2.weight",
            ),
            (
                f"{megatron_layer}.mlp.experts.local_experts.*.linear_fc2.weight",
                f"{hf_layer}.block_sparse_moe.experts.*.w2.weight",
            ),
        ]
        mappings = [
            *(AutoMapping(*mapping) for mapping in auto_mappings),
            *(ReplicatedMapping(*mapping) for mapping in replicated_mappings),
            *(ColumnParallelMapping(*mapping) for mapping in column_parallel_mappings),
            *(RowParallelMapping(*mapping) for mapping in row_parallel_mappings),
            GatedMLPMapping(
                f"{megatron_layer}.mlp.linear_fc1.weight",
                gate=f"{hf_layer}.mlp.gate_proj.weight",
                up=f"{hf_layer}.mlp.up_proj.weight",
            ),
            GatedMLPMapping(
                f"{megatron_layer}.mlp.shared_experts.linear_fc1.weight",
                gate=f"{hf_layer}.block_sparse_moe.shared_experts.gate_proj.weight",
                up=f"{hf_layer}.block_sparse_moe.shared_experts.up_proj.weight",
            ),
            GatedMLPMapping(
                f"{megatron_layer}.mlp.experts.linear_fc1.weight*",
                gate=f"{hf_layer}.block_sparse_moe.experts.*.w1.weight",
                up=f"{hf_layer}.block_sparse_moe.experts.*.w3.weight",
            ),
            GatedMLPMapping(
                f"{megatron_layer}.mlp.experts.local_experts.*.linear_fc1.weight",
                gate=f"{hf_layer}.block_sparse_moe.experts.*.w1.weight",
                up=f"{hf_layer}.block_sparse_moe.experts.*.w3.weight",
            ),
        ]

        if self.hf_config is None:
            raise ValueError("Kimi K3 mapping construction requires the Hugging Face config")
        mappings.extend(
            [
                ReplicatedMapping(
                    "decoder.output_attn_res_norm.weight", f"{prefix}.output_attn_res_norm.weight"
                ),
                ReplicatedMapping(
                    "decoder.output_attn_res_proj.weight", f"{prefix}.output_attn_res_proj.weight"
                ),
            ]
        )
        text = getattr(self.hf_config, "text_config", self.hf_config)
        translated_mappings = []
        for mapping in mappings:
            if mapping.megatron_param.startswith("decoder.layers.*."):
                for index in range(text.num_hidden_layers):
                    translated = copy(mapping)
                    suffix = mapping.megatron_param.removeprefix("decoder.layers.*.")
                    branch = int(suffix.startswith(("mlp", "pre_mlp")))
                    translated.megatron_param = f"decoder.layers.{2 * index + branch}.{suffix}"
                    if isinstance(mapping.hf_param, dict):
                        translated.hf_param = {
                            k: v.replace("layers.*.", f"layers.{index}.", 1)
                            for k, v in mapping.hf_param.items()
                        }
                    else:
                        translated.hf_param = mapping.hf_param.replace(
                            "layers.*.", f"layers.{index}.", 1
                        )
                    translated_mappings.append(translated)
            else:
                translated = copy(mapping)
                translated_mappings.append(translated)
        return MegatronMappingRegistry(*translated_mappings)

    @staticmethod
    def _load_one_hf_weight(name: str, hf_state_dict: Mapping[str, torch.Tensor]) -> torch.Tensor:
        packed_key = f"{name}_packed" if name.endswith(".weight") else ""
        scale_key = f"{name}_scale" if name.endswith(".weight") else ""
        if packed_key and packed_key in hf_state_dict:
            if scale_key not in hf_state_dict:
                raise ValueError(f"Missing MXFP4 scale for {packed_key}")
            return quantization_utils.dequantize_mxfp4_e2m1_packed(
                hf_state_dict[packed_key], hf_state_dict[scale_key]
            )
        return hf_state_dict[name]

    def maybe_modify_loaded_hf_weight(
        self, hf_param: str | dict[str, str], hf_state_dict: Mapping[str, torch.Tensor]
    ) -> torch.Tensor | dict[str, torch.Tensor]:
        """Load K3 weights, dequantizing routed experts from MXFP4 when needed."""
        if isinstance(hf_param, dict):
            return {
                key: self._load_one_hf_weight(name, hf_state_dict) for key, name in hf_param.items()
            }
        weight = self._load_one_hf_weight(hf_param, hf_state_dict)
        if hf_param.endswith(".self_attn.A_log"):
            num_heads = self.hf_config.text_config.linear_attn_config["num_heads"]
            padding = weight[num_heads:]
            if padding.numel() and torch.count_nonzero(padding).item():
                raise ValueError(
                    f"Kimi K3 requires zero-padded inactive A_log layers in {hf_param}"
                )
            weight = weight[:num_heads]
        return weight

    def maybe_modify_converted_hf_weight(
        self,
        task: WeightConversionTask,
        converted_weights_dict: dict[str, torch.Tensor],
        hf_state_dict: Mapping[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        """Restore KDA padding and the source routed-expert MXFP4 representation."""
        result: dict[str, torch.Tensor] = {}
        for name, weight in converted_weights_dict.items():
            if name.endswith(".self_attn.A_log"):
                if name not in hf_state_dict:
                    raise ValueError(f"Missing source Kimi K3 A_log tensor {name}")
                source_weight = hf_state_dict[name]
                if (
                    weight.ndim != 1
                    or source_weight.ndim != 1
                    or weight.shape[0] > source_weight.shape[0]
                ):
                    raise ValueError(
                        f"Cannot restore Kimi K3 A_log padding for {name}: "
                        f"Megatron shape {tuple(weight.shape)}, HF shape {tuple(source_weight.shape)}"
                    )
                padding_size = source_weight.shape[0] - weight.shape[0]
                result[name] = torch.cat((weight, weight.new_zeros(padding_size)))
                continue

            if task.skip_requantize:
                result[name] = weight
                continue

            packed_key = f"{name}_packed" if name.endswith(".weight") else ""
            scale_key = f"{name}_scale" if name.endswith(".weight") else ""
            if packed_key and packed_key in hf_state_dict:
                source_scale = hf_state_dict[scale_key]
                packed, scale = quantization_utils.quantize_mxfp4_e2m1_like_scale(
                    weight, source_scale, name=name
                )
                result[packed_key] = packed.view(hf_state_dict[packed_key].dtype)
                result[scale_key] = scale
            else:
                result[name] = weight
        return result

    def hf_source_encoding_key_renames(self, hf_pretrained) -> dict[str, str]:
        """Keep each packed routed expert required under its plain weight name."""
        from safetensors import safe_open

        source = getattr(getattr(hf_pretrained, "state", None), "source", None)
        if not isinstance(source, SafeTensorsStateSource):
            return {}
        key_map = source.key_to_filename_map
        by_file: dict[str, list[str]] = {}
        for key, filename in key_map.items():
            if ".block_sparse_moe.experts." in key and key.endswith(
                (".w1.weight_packed", ".w2.weight_packed", ".w3.weight_packed")
            ):
                if key.removesuffix("_packed") + "_scale" not in key_map:
                    raise ValueError(f"Missing MXFP4 scale for {key}")
                by_file.setdefault(filename, []).append(key)
        renames = {}
        for filename, keys in by_file.items():
            with safe_open(source.path / filename, framework="pt", device="cpu") as handle:
                for key in keys:
                    packed = handle.get_slice((source.key_prefix or "") + key)
                    if packed.get_dtype() not in ("I8", "U8"):
                        raise ValueError(f"Kimi K3 MXFP4 payload {key!r} must use byte storage")
                    renames[key] = key.removesuffix("_packed")
        return renames

    def hf_source_encoding_scale_keys(self, hf_pretrained) -> set[str] | None:
        """Omit only the scales paired with confirmed packed expert payloads."""
        ignored = super().hf_source_encoding_scale_keys(hf_pretrained)
        return (ignored or set()) | {
            name + "_scale" for name in self.hf_source_encoding_key_renames(hf_pretrained).values()
        }

    def build_conversion_tasks(
        self,
        hf_pretrained,
        megatron_model,
        weight_dtype: ExportWeightDtype = None,
        *,
        exclude_module_types: tuple[type[torch.nn.Module], ...] = (),
        exclude_param_patterns: tuple[str, ...] = (),
    ) -> list[WeightConversionTask]:
        """Expose virtual BF16 expert weights for MXFP4 packed/scale pairs.

        Raises:
            ValueError: If ``weight_dtype`` is a torch dtype and the source stores experts as
                MXFP4. Their source tensors are the packed codes and scales, so a plain
                expert weight has no source tensor to be saved under.
        """
        validate_export_weight_dtype(weight_dtype)
        if weight_dtype == "source":
            weight_dtype = None
        original_get_all_keys = hf_pretrained.state.source.get_all_keys

        def _virtual_expert_keys(keys: list[str]) -> list[str]:
            all_keys = set(keys)
            virtual_keys = []
            for key in keys:
                if key.endswith(".weight_packed"):
                    virtual_key = key[: -len("_packed")]
                    if f"{virtual_key}_scale" in all_keys:
                        virtual_keys.append(virtual_key)
            return virtual_keys

        if isinstance(weight_dtype, torch.dtype):
            mxfp4_experts = _virtual_expert_keys(original_get_all_keys())
            if mxfp4_experts:
                raise ValueError(
                    f"Kimi K3 cannot export its MXFP4 routed experts as plain {weight_dtype} "
                    f"weights: the source stores them as packed codes and scales, such as "
                    f"{mxfp4_experts[0]}_packed. Omit --export-weight-dtype to export them in "
                    "the source MXFP4 layout."
                )

        def _get_all_keys_with_virtual() -> list[str]:
            keys = original_get_all_keys()
            return keys + _virtual_expert_keys(keys)

        hf_pretrained.state.source.get_all_keys = _get_all_keys_with_virtual
        try:
            return super().build_conversion_tasks(
                hf_pretrained,
                megatron_model,
                weight_dtype=weight_dtype,
                **({"exclude_module_types": exclude_module_types} if exclude_module_types else {}),
                **(
                    {"exclude_param_patterns": exclude_param_patterns}
                    if exclude_param_patterns
                    else {}
                ),
            )
        finally:
            hf_pretrained.state.source.get_all_keys = original_get_all_keys

    @torch.no_grad()
    def stream_weights_megatron_to_hf(
        self,
        megatron_model: HybridModel | list[HybridModel],
        hf_pretrained: PreTrainedCausalLM,
        cpu: bool = True,
        show_progress: bool = True,
        conversion_tasks: list[WeightConversionTask] | None = None,
        weight_dtype: ExportWeightDtype = None,
        with_megatron_names: bool = False,
        current_pp_stage_only: bool = False,
    ) -> Iterable[HFWeightTuple | HFSourcedWeightTuple]:
        """Export the language model and preserve unchanged multimodal weights."""
        yield from super().stream_weights_megatron_to_hf(
            megatron_model,
            hf_pretrained,
            cpu=cpu,
            show_progress=show_progress,
            conversion_tasks=conversion_tasks,
            weight_dtype=weight_dtype,
            with_megatron_names=with_megatron_names,
            current_pp_stage_only=current_pp_stage_only,
        )
        if not self._should_emit_hf_passthrough(
            megatron_model, current_pp_stage_only=current_pp_stage_only
        ):
            return
        # Passthrough tensors are copied straight from the HF checkpoint and have no
        # Megatron counterpart, so with ``with_megatron_names`` they carry zero sources.
        passthrough_sources = () if with_megatron_names else None

        state = getattr(hf_pretrained, "state", None)
        source = getattr(state, "source", None)
        if source is None:
            return
        for name in source.get_all_keys():
            if name.startswith(self._HF_PASSTHROUGH_PREFIXES):
                yield from HFWeightTuple(name, state[name]).iter_finalized(
                    cpu=cpu, megatron_param_names=passthrough_sources
                )
