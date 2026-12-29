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

"""Hugging Face ↔ Megatron conversion for Kimi-Linear (``KimiLinearForCausalLM``).

KDA layers use Core's ``KimiDeltaAttention`` with two-stage (low-rank) forget and output gates and the unbounded
softplus gate, as the HF model's ``fused_kda_gate`` and ``chunk_kda``. MLA layers have no query LoRA and no
rotary embedding (see ``kimi_linear_config``). Supported checkpoints: moonshotai/Kimi-Linear-48B-A3B-Base and
-Instruct (``trust_remote_code=True``).
"""

from collections.abc import Mapping
from typing import Any

import torch
from transformers import PretrainedConfig

from megatron.bridge.conversion.mapping_registry import MegatronMappingRegistry
from megatron.bridge.conversion.model_bridge import MegatronModelBridge, WeightConversionTask
from megatron.bridge.conversion.param_mapping import (
    AutoMapping,
    ColumnParallelMapping,
    GatedMLPMapping,
    ReplicatedMapping,
    RowParallelMapping,
)
from megatron.bridge.models.glm.glm53flash.glm53flash_bridge import _ColumnParallelConcatMapping
from megatron.bridge.models.kimi.kimi_linear.kimi_linear_config import (
    KimiLinearModelConfig,
    kimi_linear_hybrid_pattern,
    kimi_linear_hybrid_stack_spec,
    kimi_linear_layer_types,
)
from megatron.core.models.hybrid.hybrid_model import HybridModel
from megatron.core.transformer.enums import AttnBackend


class _ReshapedColumnParallelMapping(ColumnParallelMapping):
    """Column-parallel mapping for a 1-D Megatron parameter that HF stores with unit dims (KDA ``A_log``)."""

    def __init__(self, megatron_param: str, hf_param: str, hf_shape: tuple[int, ...]):
        super().__init__(megatron_param, hf_param)
        self._hf_shape = hf_shape

    def resolve(self, captures, *, from_hf: bool = False):
        resolved_mg, resolved_hf = self._resolve_names(captures)
        return _ReshapedColumnParallelMapping(resolved_mg, resolved_hf, self._hf_shape)

    def hf_to_megatron(self, hf_weights, megatron_module):
        weights = None if hf_weights is None else hf_weights.reshape(-1)
        return super().hf_to_megatron(weights, megatron_module)

    def megatron_to_hf(self, megatron_weights, megatron_module):
        exported = super().megatron_to_hf(megatron_weights, megatron_module)
        return {key: value.reshape(self._hf_shape) for key, value in exported.items()}


@MegatronModelBridge.register_bridge(
    source="KimiLinearForCausalLM", target=HybridModel, model_type="kimi_linear"
)
class KimiLinearBridge(MegatronModelBridge):
    """Checkpoint conversion for Kimi-Linear.

    Example:
        >>> from megatron.bridge import AutoBridge
        >>> bridge = AutoBridge.from_hf_pretrained(
        ...     "moonshotai/Kimi-Linear-48B-A3B-Instruct", trust_remote_code=True
        ... )
        >>> model_config = bridge.get_model_config()
    """

    MODEL_CONFIG_CLASS = KimiLinearModelConfig

    def hf_config_to_model_config_kwargs(self, hf_config: PretrainedConfig) -> dict[str, Any]:
        """Map the HF config to ``KimiLinearModelConfig`` kwargs."""
        if not getattr(hf_config, "mla_use_nope", False):
            raise NotImplementedError("Only Kimi-Linear with mla_use_nope=True is supported.")
        if getattr(hf_config, "q_lora_rank", None) is not None:
            raise NotImplementedError("Kimi-Linear MLA with a query LoRA is not supported.")
        if not getattr(hf_config, "moe_renormalize", True):
            raise NotImplementedError("Kimi-Linear without top-k renormalization is not supported.")
        config_kwargs = super().hf_config_to_model_config_kwargs(hf_config)
        linear = hf_config.linear_attn_config
        pattern = kimi_linear_hybrid_pattern(hf_config)
        config_kwargs.update(
            normalization="RMSNorm",
            layernorm_epsilon=hf_config.rms_norm_eps,
            gated_linear_unit=True,
            add_bias_linear=False,
            add_qkv_bias=False,
            hidden_dropout=0.0,
            attention_dropout=0.0,
            share_embeddings_and_output_weights=bool(
                getattr(hf_config, "tie_word_embeddings", False)
            ),
            autocast_dtype=torch.bfloat16,
            # With TE's FA4 (CuTe DSL) kernels the MLA backward for these head sizes (qk 192, v 128) stalled in its
            # JIT compile on the first training step; cuDNN fused attention trains normally.
            attention_backend=AttnBackend.fused,
            # Hybrid pattern
            num_layers=len(pattern),
            hybrid_layer_pattern=pattern,
            hybrid_stack_spec=kimi_linear_hybrid_stack_spec,
            is_hybrid_model=True,
            moe_layer_freq=[int(symbol == "E") for symbol in pattern],
            position_embedding_type="none",
            # MLA: no query LoRA; the rope slice is kept but its rotation is the identity
            multi_latent_attention=True,
            q_lora_rank=None,
            kv_lora_rank=hf_config.kv_lora_rank,
            qk_head_dim=hf_config.qk_nope_head_dim,
            qk_pos_emb_head_dim=hf_config.qk_rope_head_dim,
            v_head_dim=hf_config.v_head_dim,
            kv_channels=hf_config.v_head_dim,  # HF head_dim is unused by the model
            num_query_groups=hf_config.num_attention_heads,
            qk_layernorm=True,  # without a query LoRA this builds only the latent KV norm
            rope_type="rope",
            rotary_base=float(getattr(hf_config, "rope_theta", 10000.0)),
            apply_rope_fusion=False,
            mla_proj_use_quantization=False,
            # KDA
            kda_two_stage_gates=True,
            kda_safe_gate=False,
            kda_lower_bound=None,
            kda_disable_fp8=True,
            linear_num_key_heads=int(linear["num_heads"]),
            linear_num_value_heads=int(linear["num_heads"]),
            linear_key_head_dim=int(linear["head_dim"]),
            linear_value_head_dim=int(linear["head_dim"]),
            linear_conv_kernel_dim=int(linear["short_conv_kernel_size"]),
            gdn_pre_gated_delta_rule_fusion=False,
            gdn_conv_pad_alignment=None,
            # MoE: DeepSeek-V3 router (sigmoid scores, expert bias, renormalized and scaled top-k)
            num_moe_experts=hf_config.num_experts,
            moe_router_topk=hf_config.num_experts_per_token,
            moe_ffn_hidden_size=hf_config.moe_intermediate_size,
            moe_shared_expert_intermediate_size=hf_config.moe_intermediate_size
            * hf_config.num_shared_experts,
            moe_shared_expert_gate=False,
            moe_shared_expert_overlap=False,
            moe_router_score_function=hf_config.moe_router_activation_func,
            moe_router_enable_expert_bias=True,
            moe_router_topk_scaling_factor=float(hf_config.routed_scaling_factor),
            moe_router_num_groups=int(getattr(hf_config, "num_expert_group", 1) or 1),
            moe_router_group_topk=int(getattr(hf_config, "topk_group", 1) or 1),
            moe_router_pre_softmax=False,
            moe_router_dtype="fp32",
            moe_router_load_balancing_type="seq_aux_loss",
            moe_aux_loss_coeff=0.0,
            moe_grouped_gemm=True,
            moe_token_dispatcher_type="alltoall",
            moe_permute_fusion=True,
            mtp_num_layers=None,
        )
        return config_kwargs

    def maybe_modify_converted_hf_weight(
        self,
        task: WeightConversionTask,
        converted_weights_dict: dict[str, torch.Tensor],
        hf_state_dict: Mapping[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        """Export the router's correction bias in the checkpoint's dtype.

        Megatron keeps ``router.expert_bias`` in fp32; the published checkpoints store
        ``e_score_correction_bias`` in bf16. With the default ``"source"`` export dtype, the bias is
        cast back so an HF -> Megatron -> HF round trip reproduces the checkpoint exactly.
        """
        if task.weight_dtype != "source":
            return converted_weights_dict
        result = {}
        for name, weight in converted_weights_dict.items():
            if name.endswith(".gate.e_score_correction_bias") and name in hf_state_dict:
                weight = weight.to(hf_state_dict[name].dtype)
            result[name] = weight
        return result

    @classmethod
    def megatron_to_hf_config(cls, provider) -> dict:
        """Count HF layers as attention-FFN pairs of the hybrid pattern."""
        config = super().megatron_to_hf_config(provider)
        main = provider.hybrid_layer_pattern.split("/")[0].replace("|", "")
        config["num_hidden_layers"] = len(main) // 2
        return config

    def mapping_registry(self) -> MegatronMappingRegistry:
        """Per-layer mappings for KDA, MLA, dense and MoE layers."""
        hf_config = self.hf_config
        is_kda, is_moe = kimi_linear_layer_types(hf_config)
        heads = int(hf_config.linear_attn_config["num_heads"])
        mappings = [
            AutoMapping("embedding.word_embeddings.weight", "model.embed_tokens.weight"),
            AutoMapping("decoder.final_norm.weight", "model.norm.weight"),
            AutoMapping("output_layer.weight", "lm_head.weight"),
        ]
        for i, (kda, moe) in enumerate(zip(is_kda, is_moe, strict=True)):
            hf = f"model.layers.{i}"
            attn, ffn = f"decoder.layers.{2 * i}", f"decoder.layers.{2 * i + 1}"
            mappings.append(
                AutoMapping(f"{attn}.input_layernorm.weight", f"{hf}.input_layernorm.weight")
            )
            mappings.extend(
                self._kda_mappings(attn, hf, heads) if kda else self._mla_mappings(attn, hf)
            )
            mappings.extend(
                self._moe_mappings(ffn, hf) if moe else self._dense_mappings(ffn, hf)
            )
        return MegatronMappingRegistry(*mappings)

    @staticmethod
    def _kda_mappings(mg: str, hf: str, heads: int) -> list:
        sa, ha = f"{mg}.self_attention", f"{hf}.self_attn"
        return [
            _ColumnParallelConcatMapping(
                f"{sa}.in_proj.weight", [f"{ha}.{p}_proj.weight" for p in "qkv"]
            ),
            ColumnParallelMapping(f"{sa}.beta_proj.weight", f"{ha}.b_proj.weight"),
            ReplicatedMapping(f"{sa}.f_a_proj.weight", f"{ha}.f_a_proj.weight"),
            ColumnParallelMapping(f"{sa}.f_b_proj.weight", f"{ha}.f_b_proj.weight"),
            ReplicatedMapping(f"{sa}.g_a_proj.weight", f"{ha}.g_a_proj.weight"),
            ColumnParallelMapping(f"{sa}.g_b_proj.weight", f"{ha}.g_b_proj.weight"),
            _ColumnParallelConcatMapping(
                f"{sa}.conv1d.weight", [f"{ha}.{p}_conv1d.weight" for p in "qkv"]
            ),
            _ReshapedColumnParallelMapping(f"{sa}.A_log", f"{ha}.A_log", (1, 1, heads, 1)),
            ColumnParallelMapping(f"{sa}.dt_bias", f"{ha}.dt_bias"),
            ReplicatedMapping(f"{sa}.out_norm.weight", f"{ha}.o_norm.weight"),
            RowParallelMapping(f"{sa}.out_proj.weight", f"{ha}.o_proj.weight"),
        ]

    @staticmethod
    def _mla_mappings(mg: str, hf: str) -> list:
        sa, ha = f"{mg}.self_attention", f"{hf}.self_attn"
        return [
            ColumnParallelMapping(f"{sa}.linear_q_proj.weight", f"{ha}.q_proj.weight"),
            ReplicatedMapping(
                f"{sa}.linear_kv_down_proj.weight", f"{ha}.kv_a_proj_with_mqa.weight"
            ),
            ReplicatedMapping(f"{sa}.kv_layernorm.weight", f"{ha}.kv_a_layernorm.weight"),
            ColumnParallelMapping(f"{sa}.linear_kv_up_proj.weight", f"{ha}.kv_b_proj.weight"),
            RowParallelMapping(f"{sa}.linear_proj.weight", f"{ha}.o_proj.weight"),
        ]

    @staticmethod
    def _dense_mappings(mg: str, hf: str) -> list:
        return [
            AutoMapping(
                f"{mg}.mlp.linear_fc1.layer_norm_weight", f"{hf}.post_attention_layernorm.weight"
            ),
            GatedMLPMapping(
                f"{mg}.mlp.linear_fc1.weight",
                gate=f"{hf}.mlp.gate_proj.weight",
                up=f"{hf}.mlp.up_proj.weight",
            ),
            RowParallelMapping(f"{mg}.mlp.linear_fc2.weight", f"{hf}.mlp.down_proj.weight"),
        ]

    @staticmethod
    def _moe_mappings(mg: str, hf: str) -> list:
        mlp, hm = f"{mg}.mlp", f"{hf}.block_sparse_moe"
        experts = f"{hm}.experts.*"
        return [
            AutoMapping(f"{mg}.pre_mlp_layernorm.weight", f"{hf}.post_attention_layernorm.weight"),
            AutoMapping(f"{mlp}.router.weight", f"{hm}.gate.weight"),
            AutoMapping(f"{mlp}.router.expert_bias", f"{hm}.gate.e_score_correction_bias"),
            GatedMLPMapping(
                f"{mlp}.shared_experts.linear_fc1.weight",
                gate=f"{hm}.shared_experts.gate_proj.weight",
                up=f"{hm}.shared_experts.up_proj.weight",
            ),
            RowParallelMapping(
                f"{mlp}.shared_experts.linear_fc2.weight", f"{hm}.shared_experts.down_proj.weight"
            ),
            GatedMLPMapping(
                f"{mlp}.experts.linear_fc1.weight*",
                gate=f"{experts}.w1.weight",
                up=f"{experts}.w3.weight",
            ),
            RowParallelMapping(f"{mlp}.experts.linear_fc2.weight*", f"{experts}.w2.weight"),
            GatedMLPMapping(
                f"{mlp}.experts.local_experts.*.linear_fc1.weight",
                gate=f"{experts}.w1.weight",
                up=f"{experts}.w3.weight",
            ),
            RowParallelMapping(
                f"{mlp}.experts.local_experts.*.linear_fc2.weight", f"{experts}.w2.weight"
            ),
        ]


__all__ = ["KimiLinearBridge"]
