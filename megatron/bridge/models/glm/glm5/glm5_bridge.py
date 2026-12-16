# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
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

# Adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/98c436ee3a9a484643e40cc6814dcd1e531073ef/src/megatron/bridge/models/glm_moe_dsa/glm5_bridge.py
# Source license: Apache-2.0.

import logging
from typing import Any

from transformers import GlmMoeDsaForCausalLM, PretrainedConfig

from megatron.bridge.conversion.mapping_registry import MegatronMappingRegistry
from megatron.bridge.conversion.model_bridge import MegatronModelBridge
from megatron.bridge.conversion.param_mapping import AutoMapping, GatedMLPMapping, QKVMapping
from megatron.bridge.models.glm.glm5.glm5_config import GLM5ModelConfig, glm_hybrid_pattern
from megatron.core.models.hybrid.hybrid_model import HybridModel
from megatron.core.transformer.enums import AttnBackend
from megatron.core.transformer.experimental_attention_variant.dsa import is_dsa_skip_topk_layer

logger = logging.getLogger(__name__)


def _glm_hybrid_pattern_from_hf_config(hf_config: PretrainedConfig) -> str:
    """Build the GLM hybrid pattern from the HF config's per-layer MLP types.

    Transformers builds each GLM-5 decoder layer from ``mlp_layer_types`` and only derives that list from
    ``first_k_dense_replace`` when it is unset, so ``mlp_layer_types`` wins whenever it is present.
    """
    num_layers = hf_config.num_hidden_layers
    mlp_layer_types = getattr(hf_config, "mlp_layer_types", None)
    if mlp_layer_types is None:
        return glm_hybrid_pattern(
            num_layers=num_layers, first_k_dense_replace=hf_config.first_k_dense_replace
        )
    mlp_layer_types = list(mlp_layer_types)
    # a load-time num_hidden_layers override leaves the full-depth list in place and transformers only reads
    # the first num_hidden_layers entries, so a longer list is sliced and a shorter one is an error
    if len(mlp_layer_types) < num_layers:
        raise ValueError(
            f"GLM-5 mlp_layer_types has {len(mlp_layer_types)} entries but num_hidden_layers is {num_layers}."
        )
    mlp_layer_types = mlp_layer_types[:num_layers]
    unsupported = sorted(set(mlp_layer_types) - {"dense", "sparse"})
    if unsupported:
        raise ValueError(f"Unsupported GLM-5 mlp_layer_types: {unsupported}.")
    return "".join("D-" if layer_type == "dense" else "DE" for layer_type in mlp_layer_types)


def _indexer_types_from_schedule(
    num_layers: int, skip_topk_offset: int, topk_freq: int
) -> list[str]:
    """Return the per-layer HF ``indexer_types`` for a Megatron DSA top-k schedule."""
    return [
        (
            "shared"
            if is_dsa_skip_topk_layer(layer_number, skip_topk_offset or 0, topk_freq or 1)
            else "full"
        )
        for layer_number in range(1, num_layers + 1)
    ]


def _dsa_schedule_from_hf_config(hf_config: PretrainedConfig) -> tuple[int, int]:
    """Return ``(topk_freq, skip_topk_offset)`` for the HF config's DSA indexer schedule.

    ``indexer_types`` ("full" computes top-k, "shared" reuses the previous result) is what transformers builds
    the layers from, and the export writes it without the two scalars when the reference checkpoint lacks them
    (GLM-5, GLM-5.1). When the list is present it is therefore authoritative: the scalars are kept if they
    reproduce it, otherwise they are derived from it.
    """
    scalar_freq = getattr(hf_config, "index_topk_freq", None) or 1
    scalar_offset = getattr(hf_config, "index_skip_topk_offset", None) or 0
    indexer_types = getattr(hf_config, "indexer_types", None)
    if indexer_types is None:
        return scalar_freq, scalar_offset
    num_layers = hf_config.num_hidden_layers
    indexer_types = list(indexer_types)
    if len(indexer_types) < num_layers:
        raise ValueError(
            f"GLM-5 indexer_types has {len(indexer_types)} entries but num_hidden_layers is {num_layers}."
        )
    indexer_types = indexer_types[:num_layers]
    unsupported = sorted(set(indexer_types) - {"full", "shared"})
    if unsupported:
        raise ValueError(f"Unsupported GLM-5 indexer_types: {unsupported}.")
    if _indexer_types_from_schedule(num_layers, scalar_offset, scalar_freq) == indexer_types:
        return scalar_freq, scalar_offset
    for freq in range(1, num_layers + 1):
        for offset in range(num_layers + 1):
            if _indexer_types_from_schedule(num_layers, offset, freq) == indexer_types:
                return freq, offset
    raise ValueError(
        f"GLM-5 indexer_types {indexer_types} is not a periodic top-k schedule that Megatron can represent."
    )


@MegatronModelBridge.register_bridge(
    source=GlmMoeDsaForCausalLM, target=HybridModel, model_type="glm_moe_dsa"
)
class GLM5Bridge(MegatronModelBridge):
    """
    Megatron Bridge for the GLM-5 family (MoE + MLA + DSA).

    This bridge handles conversion between HuggingFace GlmMoeDsaForCausalLM
    and Megatron-Core HybridModel formats. ``zai-org/GLM-5``,
    ``zai-org/GLM-5.1``, ``zai-org/GLM-5.2``, and ``zai-org/GLM-5.3`` are auto-detected through
    this bridge, with version-specific DSA settings read from the HF config.

    The architecture uses Multi-Latent Attention (MLA), Dynamic Sparse Attention
    (DSA) indexer layers, and Mixture-of-Experts (MoE).
    GLM-5.2/5.3 share the same architecture; the base loader dequantizes the
    block-scaled FP8 checkpoint weights (``*_scale_inv``) to BF16 on import, and
    export writes BF16 weights without the inverse scales.
    This does not cover GLM-5.3-Flash, which uses a different architecture.

    Example:
        >>> from megatron.bridge import AutoBridge
        >>> bridge = AutoBridge.from_hf_pretrained("zai-org/GLM-5.1")
        >>> model_config = bridge.get_model_config()
    """

    MODEL_CONFIG_CLASS = GLM5ModelConfig
    # The FP8 releases' inverse scales are consumed on import and never exported, so strict saving
    # does not expect them; the router biases keep their FP32 dtype without an export dtype override.
    DEQUANTIZED_SOURCE_KEY_SUFFIXES = ("_scale_inv",)
    # vLLM loads GLM-5's K/V-cache scales only under the attention, SGLang only under k_proj /
    # v_proj.
    KV_SCALE_NAMES = "both"

    @classmethod
    def megatron_to_hf_config(cls, provider: GLM5ModelConfig) -> dict:
        """Export HF block counts and preserve the reference model's context length."""
        config = super().megatron_to_hf_config(provider)
        pattern = provider.hybrid_layer_pattern.split("/")[0].replace("|", "")
        mlp_layer_types = [
            "dense" if pattern[i + 1] == "-" else "sparse" for i in range(0, len(pattern), 2)
        ]
        num_layers = len(mlp_layer_types)
        topk_freq = provider.dsa_indexer_topk_freq
        skip_topk_offset = provider.dsa_indexer_skip_topk_offset
        config["num_hidden_layers"] = num_layers
        # Transformers builds the layers from the per-layer lists below; write them so the export does not
        # backfill the reference checkpoint's lists, whose length and pattern may differ from this model's.
        config["mlp_layer_types"] = mlp_layer_types
        config["first_k_dense_replace"] = next(
            (index for index, layer_type in enumerate(mlp_layer_types) if layer_type != "dense"),
            num_layers,
        )
        config["layer_types"] = ["indexed_attention"] * num_layers
        config["index_topk_freq"] = topk_freq
        config["index_skip_topk_offset"] = skip_topk_offset
        config["indexer_types"] = _indexer_types_from_schedule(
            num_layers, skip_topk_offset, topk_freq
        )
        # The indexer shapes describe this model; the reference checkpoint's may differ.
        for hf_name, megatron_name in (
            ("index_head_dim", "dsa_indexer_head_dim"),
            ("index_n_heads", "dsa_indexer_n_heads"),
            ("index_topk", "dsa_indexer_topk"),
            ("indexer_rope_interleave", "dsa_indexer_rope_interleaved"),
        ):
            value = getattr(provider, megatron_name, None)
            if value is not None:
                config[hf_name] = value
        # Training seq_length is not the pretrained context limit. Let the HF
        # reference config supply max_position_embeddings (or use its default).
        config.pop("max_position_embeddings", None)
        return config

    def _should_map_hf_config_field(
        self, hf_config: Any, hf_name: str, megatron_name: str, value: Any
    ) -> bool:
        """Return whether an HF config field should be mapped to the Megatron model config."""
        # Transformers 5.11-5.12 has an upstream GLM config bug: ``GlmMoeDsaConfig`` declares an independent
        # ``num_experts=256`` default alongside the model's authoritative ``n_routed_experts`` field. The generic
        # config mapping is first-wins, so that injected default can shadow the checkpoint's routed-expert count.
        # Transformers 5.13 removed the duplicate field and redirects legacy ``num_experts`` input to
        # ``n_routed_experts``. Detect the affected config shape instead of version-gating so this compatibility
        # workaround applies only while both fields exist and does not become the default GLM mapping behavior.
        if (
            hf_name == "num_experts"
            and hasattr(hf_config, "num_experts")
            and hasattr(hf_config, "n_routed_experts")
        ):
            return False
        return super()._should_map_hf_config_field(hf_config, hf_name, megatron_name, value)

    def hf_config_to_model_config_kwargs(self, hf_config: PretrainedConfig) -> dict[str, Any]:
        """Map a GLM-5 HF config to ``GLM5ModelConfig`` kwargs."""
        config_kwargs = super().hf_config_to_model_config_kwargs(hf_config)
        hybrid_layer_pattern = _glm_hybrid_pattern_from_hf_config(hf_config)
        dsa_topk_freq, dsa_skip_topk_offset = _dsa_schedule_from_hf_config(hf_config)
        config_kwargs.update(
            normalization="RMSNorm",
            gated_linear_unit=True,
            add_bias_linear=False,
            share_embeddings_and_output_weights=False,
            qk_layernorm=True,
            multi_latent_attention=True,
            # Megatron Core DSA prohibits rope fusion
            apply_rope_fusion=False,
            is_hybrid_model=True,
            # Disable MTP (Multi-Token Prediction) by default
            # HF config has num_nextn_predict_layers=1
            mtp_num_layers=None,
            moe_grouped_gemm=True,
            moe_router_pre_softmax=True,
            moe_token_dispatcher_type="flex",
            moe_flex_dispatcher_backend="hybridep",
            moe_flex_dispatcher_num_sms=16,
            moe_permute_fusion_into_hybridep=False,
            moe_router_load_balancing_type="seq_aux_loss",
            moe_shared_expert_overlap=True,
            moe_router_score_function="sigmoid",
            moe_router_enable_expert_bias=True,
            moe_router_bias_update_rate=0,
            moe_router_dtype="fp32",
            moe_permute_fusion=True,
            hidden_dropout=0.0,
            attention_softmax_in_fp32=False,
            make_vocab_size_divisible_by=1280,
            # Megatron Bridge's HybridModelProvider defaults, which the builder config does not share.
            attention_backend=AttnBackend.flash,
            bias_dropout_fusion=True,
            # GLM5-specific: computed fields not in CONFIG_MAPPING
            hybrid_layer_pattern=hybrid_layer_pattern,
            num_layers=2 * hf_config.num_hidden_layers,
            moe_layer_freq=[int(symbol == "E") for symbol in hybrid_layer_pattern],
            moe_shared_expert_intermediate_size=hf_config.moe_intermediate_size
            * hf_config.n_shared_experts,
            # GlmMoeDsaConfig may normalize qk_rope_head_dim to head_dim while
            # loading GLM-5.2. Recover the RoPE width from the model's invariant:
            # total QK width = non-RoPE width + RoPE width.
            qk_pos_emb_head_dim=hf_config.qk_head_dim - hf_config.qk_nope_head_dim,
            # GLM5-specific: rotary_base is nested in rope_parameters
            rotary_base=hf_config.rope_parameters["rope_theta"],
            # GLM5 uses default rope (no YaRN scaling)
            rotary_scaling_factor=1.0,
            mscale=1.0,
            mscale_all_dim=1.0,
            cp_comm_type="allgather",
            # DSA indexer params
            experimental_attention_variant="dsa",
            dsa_indexer_head_dim=hf_config.index_head_dim,
            dsa_indexer_n_heads=hf_config.index_n_heads,
            dsa_indexer_topk=hf_config.index_topk,
            # Transformers' GLM-5 indexer always applies interleaved RoPE; the released configs also say so.
            dsa_indexer_rope_interleaved=getattr(hf_config, "indexer_rope_interleave", True),
            dsa_indexer_topk_freq=dsa_topk_freq,
            dsa_indexer_skip_topk_offset=dsa_skip_topk_offset,
            dsa_indexer_rotate_activation=False,
            dsa_indexer_k_norm_epsilon=1e-6,
            dsa_indexer_loss_coeff=0.001,
            dsa_indexer_use_sparse_loss=True,
        )
        return config_kwargs

    def mapping_registry(self) -> MegatronMappingRegistry:
        param_mappings = {
            # Embed
            "embedding.word_embeddings.weight": "model.embed_tokens.weight",
            # LM Head
            "decoder.final_layernorm.weight": "model.norm.weight",
            "output_layer.weight": "lm_head.weight",
            # Attention layernorm
            "decoder.layers.*.self_attention.linear_qkv.layer_norm_weight": "model.layers.*.input_layernorm.weight",
            "decoder.layers.*.input_layernorm.weight": "model.layers.*.input_layernorm.weight",
            # Attention output
            "decoder.layers.*.self_attention.linear_proj.weight": "model.layers.*.self_attn.o_proj.weight",
            # Post-attention layernorm — MoE layers use pre_mlp_layernorm, dense layers use layer_norm_weight
            "decoder.layers.*.pre_mlp_layernorm.weight": "model.layers.*.post_attention_layernorm.weight",
            "decoder.layers.*.mlp.linear_fc1.layer_norm_weight": "model.layers.*.post_attention_layernorm.weight",
            # MLA weights
            "decoder.layers.*.self_attention.linear_q_down_proj.weight": "model.layers.*.self_attn.q_a_proj.weight",
            "decoder.layers.*.self_attention.linear_q_up_proj.weight": "model.layers.*.self_attn.q_b_proj.weight",
            "decoder.layers.*.self_attention.linear_q_up_proj.layer_norm_weight": "model.layers.*.self_attn.q_a_layernorm.weight",
            "decoder.layers.*.self_attention.q_layernorm.weight": "model.layers.*.self_attn.q_a_layernorm.weight",
            "decoder.layers.*.self_attention.linear_kv_down_proj.weight": "model.layers.*.self_attn.kv_a_proj_with_mqa.weight",
            "decoder.layers.*.self_attention.linear_kv_up_proj.weight": "model.layers.*.self_attn.kv_b_proj.weight",
            "decoder.layers.*.self_attention.linear_kv_up_proj.layer_norm_weight": "model.layers.*.self_attn.kv_a_layernorm.weight",
            "decoder.layers.*.self_attention.kv_layernorm.weight": "model.layers.*.self_attn.kv_a_layernorm.weight",
            # For non-MLA attention (fallback)
            "decoder.layers.*.self_attention.linear_q_proj.weight": "model.layers.*.self_attn.q_proj.weight",
            # DSA indexer
            "decoder.layers.*.self_attention.core_attention.indexer.linear_wq_b.weight": "model.layers.*.self_attn.indexer.wq_b.weight",
            "decoder.layers.*.self_attention.core_attention.indexer.linear_wk.weight": "model.layers.*.self_attn.indexer.wk.weight",
            "decoder.layers.*.self_attention.core_attention.indexer.k_norm.weight": "model.layers.*.self_attn.indexer.k_norm.weight",
            "decoder.layers.*.self_attention.core_attention.indexer.k_norm.bias": "model.layers.*.self_attn.indexer.k_norm.bias",
            "decoder.layers.*.self_attention.core_attention.indexer.linear_weights_proj.weight": "model.layers.*.self_attn.indexer.weights_proj.weight",
            # Dense MLP
            "decoder.layers.*.mlp.linear_fc2.weight": "model.layers.*.mlp.down_proj.weight",
            # MoE router
            "decoder.layers.*.mlp.router.weight": "model.layers.*.mlp.gate.weight",
            "decoder.layers.*.mlp.router.expert_bias": "model.layers.*.mlp.gate.e_score_correction_bias",
            # MoE shared experts
            "decoder.layers.*.mlp.shared_experts.router.weight": "model.layers.*.mlp.shared_experts.gate.weight",
            "decoder.layers.*.mlp.shared_experts.linear_fc2.weight": "model.layers.*.mlp.shared_experts.down_proj.weight",
            # MoE expert weights (per-expert format: experts.N.down_proj)
            "decoder.layers.*.mlp.experts.linear_fc2.weight*": "model.layers.*.mlp.experts.*.down_proj.weight",
            "decoder.layers.*.mlp.experts.local_experts.*.linear_fc2.weight": "model.layers.*.mlp.experts.*.down_proj.weight",
        }

        mapping_list = [
            AutoMapping(megatron_param=k, hf_param=v) for k, v in param_mappings.items()
        ]

        # Attention (non-MLA fallback: combined QKV)
        mapping_list.extend(
            [
                QKVMapping(
                    megatron_param="decoder.layers.*.self_attention.linear_qkv.weight",
                    q="model.layers.*.self_attn.q_proj.weight",
                    k="model.layers.*.self_attn.k_proj.weight",
                    v="model.layers.*.self_attn.v_proj.weight",
                ),
                QKVMapping(
                    megatron_param="decoder.layers.*.self_attention.linear_qkv.bias",
                    q="model.layers.*.self_attn.q_proj.bias",
                    k="model.layers.*.self_attn.k_proj.bias",
                    v="model.layers.*.self_attn.v_proj.bias",
                ),
                # Dense MLP gate+up → fc1
                GatedMLPMapping(
                    megatron_param="decoder.layers.*.mlp.linear_fc1.weight",
                    gate="model.layers.*.mlp.gate_proj.weight",
                    up="model.layers.*.mlp.up_proj.weight",
                ),
                # Shared expert gate+up → fc1
                GatedMLPMapping(
                    megatron_param="decoder.layers.*.mlp.shared_experts.linear_fc1.weight",
                    gate="model.layers.*.mlp.shared_experts.gate_proj.weight",
                    up="model.layers.*.mlp.shared_experts.up_proj.weight",
                ),
            ]
        )

        # MoE expert weights (per-expert format: experts.N.gate_proj / up_proj)
        mapping_list.extend(
            [
                GatedMLPMapping(
                    megatron_param="decoder.layers.*.mlp.experts.linear_fc1.weight*",
                    gate="model.layers.*.mlp.experts.*.gate_proj.weight",
                    up="model.layers.*.mlp.experts.*.up_proj.weight",
                ),
                GatedMLPMapping(
                    megatron_param="decoder.layers.*.mlp.experts.local_experts.*.linear_fc1.weight",
                    gate="model.layers.*.mlp.experts.*.gate_proj.weight",
                    up="model.layers.*.mlp.experts.*.up_proj.weight",
                ),
            ]
        )

        # Expand block indices explicitly; remaining wildcards only identify experts.
        # The same templates describe each MTP depth's inner D/E pair.
        def remap(mapping, megatron_name, hf_layer):
            hf = mapping.hf_param
            if isinstance(hf, dict):
                return type(mapping)(
                    megatron_param=megatron_name,
                    **{
                        key: value.replace("layers.*", f"layers.{hf_layer}")
                        for key, value in hf.items()
                    },
                )
            return AutoMapping(
                megatron_param=megatron_name, hf_param=hf.replace("layers.*", f"layers.{hf_layer}")
            )

        mappings = []
        num_blocks = self.hf_config.num_hidden_layers
        num_mtp = getattr(self.hf_config, "num_nextn_predict_layers", 0) or 0
        for mapping in mapping_list:
            name = mapping.megatron_param
            if not name.startswith("decoder.layers.*."):
                mappings.append(remap(mapping, name.replace("final_layernorm", "final_norm"), 0))
                continue
            suffix = name.removeprefix("decoder.layers.*.")
            is_mlp = suffix.startswith(("mlp.", "pre_mlp_layernorm."))
            inner = int(is_mlp)
            for block in range(num_blocks):
                mappings.append(
                    remap(mapping, f"decoder.layers.{2 * block + inner}.{suffix}", block)
                )
            for depth in range(num_mtp):
                mappings.append(
                    remap(
                        mapping,
                        f"mtp.layers.{depth}.mtp_model_layer.layers.{inner}.{suffix}",
                        num_blocks + depth,
                    )
                )
        for depth in range(num_mtp):
            for name, suffix in {
                "enorm.weight": "enorm.weight",
                "hnorm.weight": "hnorm.weight",
                "eh_proj.weight": "eh_proj.weight",
                "final_layernorm.weight": "shared_head.norm.weight",
            }.items():
                mappings.append(
                    AutoMapping(
                        megatron_param=f"mtp.layers.{depth}.{name}",
                        hf_param=f"model.layers.{num_blocks + depth}.{suffix}",
                    )
                )
        return MegatronMappingRegistry(*mappings)
