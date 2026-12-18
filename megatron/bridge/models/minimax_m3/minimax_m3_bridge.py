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

# Adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/98c67c6336235e790d7cd3c5b48b58f8b57baf32/src/megatron/bridge/models/minimax_m3/minimax_m3_bridge.py
# Source license: Apache-2.0.

import copy
from typing import Any

import torch
from transformers import PretrainedConfig

from megatron.bridge.models.conversion.mapping_registry import MegatronMappingRegistry
from megatron.bridge.models.conversion.model_bridge import MegatronModelBridge
from megatron.bridge.models.conversion.param_mapping import (
    AutoMapping,
    GatedMLPMapping,
    QKVMapping,
    ReplicatedMapping,
)
from megatron.bridge.models.minimax_m3.minimax_m3_config import (
    MiniMaxM3ModelConfig,
    MiniMaxM3VLModelConfig,
)

# Megatron Bridge's run configs name the block spec in this module, so it stays importable here.
from megatron.bridge.models.minimax_m3.modeling_minimax_m3_vl.layer_spec import (
    minimax_m3_block_spec,
)
from megatron.bridge.models.minimax_m3.modeling_minimax_m3_vl.model import MiniMaxM3VLModel
from megatron.core.fusions.fused_bias_geglu import quick_gelu

AutoMapping.register_module_type("MiniMaxM3TopKRouter", "replicated")


def _config_value(config: Any, name: str, default: Any = None) -> Any:
    """Read a value from either a Hugging Face config object or a dictionary."""
    if isinstance(config, dict):
        return config.get(name, default)
    return getattr(config, name, default)


def _config_to_dict(config: Any) -> dict[str, Any]:
    """Return a detached dictionary representation of an HF config."""
    if config is None:
        return {}
    if isinstance(config, dict):
        return copy.deepcopy(config)
    to_dict = getattr(config, "to_dict", None)
    if callable(to_dict):
        return copy.deepcopy(to_dict())
    return copy.deepcopy(vars(config))


@MegatronModelBridge.register_bridge(
    source="MiniMaxM3SparseForConditionalGeneration",
    target=MiniMaxM3VLModel,
    model_type="minimax_m3_vl",
)
class MiniMaxM3Bridge(MegatronModelBridge):
    """
    Megatron Bridge for the complete MiniMax-M3 vision-language model.

    MiniMax-M3 ships as a natively multimodal checkpoint
    (``MiniMaxM3SparseForConditionalGeneration``): a CLIP-style vision tower
    plus a sparse-MoE text backbone. This bridge converts the vision tower,
    both multimodal projector MLPs, and the language model into a
    ``MiniMaxM3VLModel``. The vision stack is replicated across TP ranks while
    the language model retains Megatron TP/PP/EP sharding.

    Text backbone architecture:
        - Mixed dense/MoE decoder: the first layers are dense
          (``dense_intermediate_size`` MLP), the rest use 128 routed experts
          (top-4) plus one shared expert.
        - Sigmoid router scoring with expert-bias correction and
          ``routed_scaling_factor`` applied to the normalized top-k weights
          (same routing math as DeepSeek-V3).
        - SwiGLU-OAI expert/MLP activation: clamped gate/up projections with a
          ``+1`` linear offset (same as GPT-OSS), expressed via
          ``activation_func_clamp_value`` and ``glu_linear_offset``.
        - Gemma-style RMSNorm (``x * (1 + w)``) on every norm, expressed via
          ``layernorm_zero_centered_gamma``.
        - GQA attention with per-head QK RMSNorm and partial RoPE
          (``rotary_dim`` of ``head_dim`` channels rotated).

    Known limitations:
        - The lightning-indexer block-sparse attention branch
          (``self_attn.index_{q,k}_{proj,norm}``) is stored as frozen model
          state but is not executed; Megatron runs full causal attention on
          every layer. Selection happens at ``index_block_size`` granularity
          with ``index_topk_blocks`` kept per query, so full attention is
          mathematically identical for sequences up to
          ``index_topk_blocks * index_block_size`` tokens (2048 for the
          released checkpoint) and an approximation beyond that.
        - MTP (Multi-Token Prediction) modules are not mapped. The released
          checkpoint advertises ``num_nextn_predict_layers`` in its config but
          ships no ``mtp.*`` weights, so ``mtp_num_layers`` is forced to None.

    Example:
        >>> from megatron.bridge import AutoBridge
        >>> bridge = AutoBridge.from_hf_pretrained("MiniMaxAI/MiniMax-M3")
        >>> model_config = bridge.get_model_config()
        >>> text_model_config = model_config.to_text_config()
    """

    MODEL_CONFIG_CLASS = MiniMaxM3VLModelConfig

    @classmethod
    def hf_to_megatron_activation(cls, hidden_act: str):
        """Convert HF activation name to Megatron activation function.

        The released MiniMax-M3 checkpoint declares ``hidden_act="swigluoai"``,
        which is not a standard ACT2FN key (transformers normalizes it to
        ``silu`` and computes the gate inline from ``swiglu_alpha`` /
        ``swiglu_limit``). Map it to ``quick_gelu`` — the SwiGLU-OAI gate is
        ``gate * sigmoid(1.702 * gate)``, i.e. exactly quick-GELU; the clamp
        and ``+1`` offset are carried by separate config fields.
        """
        if hidden_act == "swigluoai":
            return quick_gelu
        return super().hf_to_megatron_activation(hidden_act)

    def hf_config_to_model_config_kwargs(self, hf_config: PretrainedConfig) -> dict[str, Any]:
        """Convert the Hugging Face MiniMax-M3 config to builder config kwargs.

        The language-model fields are read from ``text_config``, the vision-language fields from
        the top-level config and its ``vision_config``.
        """
        text_config = getattr(hf_config, "text_config", hf_config)
        config_kwargs = super().hf_config_to_model_config_kwargs(text_config)
        config_kwargs.pop("_mla_rope_params", None)
        config_kwargs.update(
            # Use decoder block spec to properly handle moe_layer_freq (mixed dense/MoE layers)
            transformer_layer_spec=minimax_m3_block_spec,
            # Gemma-style RMSNorm: weights stored zero-centered, applied as x * (1 + w)
            normalization="RMSNorm",
            layernorm_zero_centered_gamma=bool(getattr(text_config, "use_gemma_norm", True)),
            qk_layernorm=bool(getattr(text_config, "use_qk_norm", True)),
            position_embedding_type="rope",
            gated_linear_unit=True,
            add_bias_linear=False,
            add_qkv_bias=False,
            hidden_dropout=0.0,
            # tie_word_embeddings lives on text_config for MiniMax-M3 and is False
            # for the released checkpoint (distinct lm_head and embed_tokens tensors)
            share_embeddings_and_output_weights=bool(
                getattr(
                    hf_config,
                    "tie_word_embeddings",
                    getattr(text_config, "tie_word_embeddings", False),
                )
            ),
            # SwiGLU-OAI activation (same as GPT-OSS, but non-interleaved weights):
            # gate = clamp(gate, max=limit); up = clamp(up, +-limit)
            # out = (up + 1) * gate * sigmoid(alpha * gate), alpha = 1.702 (quick-GELU)
            activation_func=quick_gelu,
            activation_func_clamp_value=float(getattr(text_config, "swiglu_limit", 7.0)),
            glu_linear_offset=1.0,
            # Dense layers use dense_intermediate_size; text_config.intermediate_size
            # is the per-expert FFN size (CONFIG_MAPPING would put it in ffn_hidden_size)
            moe_ffn_hidden_size=text_config.intermediate_size,
            # MoE settings — sigmoid routing with expert bias correction and
            # normalized top-k weights scaled by routed_scaling_factor (DeepSeek-V3 style)
            moe_grouped_gemm=True,
            moe_token_dispatcher_type="flex",
            moe_flex_dispatcher_backend="hybridep",
            moe_flex_dispatcher_num_sms=16,
            moe_permute_fusion_into_hybridep=False,
            moe_permute_fusion=True,
            moe_router_pre_softmax=False,
            moe_router_score_function="sigmoid",
            moe_router_enable_expert_bias=True,
            moe_router_dtype="fp32",
            # HF exposes a token-global Switch auxiliary loss. MCore's closest
            # equivalent uses normalized sigmoid scores rather than HF's softmax
            # scores, but preserves the global (rather than per-sequence) scope.
            moe_router_load_balancing_type="aux_loss",
            moe_aux_loss_coeff=getattr(text_config, "router_aux_loss_coef", 1e-3),
            moe_router_topk_scaling_factor=getattr(text_config, "routed_scaling_factor", 1.0),
            # The overlapped shared-expert path applies a generic GLU and does not
            # honor activation_func_clamp_value or glu_linear_offset. Keep it off so
            # the shared expert uses MiniMax-M3's clamped (up + 1) SwiGLU-OAI math.
            moe_shared_expert_overlap=False,
            # The released checkpoint advertises num_nextn_predict_layers in its
            # config but ships no mtp.* weights — keep MTP disabled so conversion
            # does not look for weights that do not exist.
            mtp_num_layers=None,
            persist_layer_norm=True,
            # The fused bias-activation path only supports quick-GELU when MoE
            # routing probabilities are supplied. MiniMax-M3 also uses the same
            # activation in dense layers and the shared expert, so use the
            # unfused path that applies the clamp and linear offset in both cases.
            bias_activation_fusion=False,
            bias_dropout_fusion=True,
            # Released checkpoints are bf16; text_config carries no dtype of its own
            fp16=False,
            bf16=True,
            params_dtype=torch.bfloat16,
            autocast_dtype=torch.bfloat16,
            # max_position_embeddings is 1M; keep the default conservative
            # (callers set seq_length explicitly)
            seq_length=4096,
            # Defaults of Megatron Bridge's provider that the builder config does not share.
            masked_softmax_fusion=True,
            rope_scaling_factor=1.0,
        )

        # Partial RoPE: only rotary_dim of head_dim channels are rotated
        rotary_dim = getattr(text_config, "rotary_dim", None)
        head_dim = getattr(text_config, "head_dim", None)
        if rotary_dim is not None and head_dim:
            config_kwargs["rotary_percent"] = rotary_dim / head_dim

        dense_ffn_hidden_size = getattr(text_config, "dense_intermediate_size", None)
        if dense_ffn_hidden_size is not None:
            config_kwargs["ffn_hidden_size"] = dense_ffn_hidden_size

        n_shared_experts = getattr(text_config, "n_shared_experts", None)
        shared_intermediate_size = getattr(text_config, "shared_intermediate_size", 0) or 0
        if n_shared_experts is None:
            n_shared_experts = 1 if shared_intermediate_size else 0
        config_kwargs["moe_shared_expert_intermediate_size"] = (
            n_shared_experts * shared_intermediate_size
        ) or None

        # Per-layer dense/MoE pattern. The checkpoint config carries a 0/1
        # moe_layer_freq list; the native transformers config converts it into
        # mlp_layer_types ("dense"/"sparse") strings.
        moe_layer_freq = getattr(text_config, "moe_layer_freq", None)
        if moe_layer_freq is None:
            mlp_layer_types = getattr(text_config, "mlp_layer_types", None)
            if mlp_layer_types is not None:
                moe_layer_freq = [
                    1 if layer_type == "sparse" else 0 for layer_type in mlp_layer_types
                ]
        if moe_layer_freq is not None:
            config_kwargs["moe_layer_freq"] = [int(f) for f in moe_layer_freq]

        config_kwargs.update(
            self._vision_language_config_kwargs(
                hf_config, text_config, config_kwargs["hidden_size"]
            )
        )
        return config_kwargs

    @staticmethod
    def _vision_language_config_kwargs(
        hf_config: Any, text_config: Any, hidden_size: int
    ) -> dict[str, Any]:
        """Read the multimodal and Lightning Indexer fields of the model config."""
        # The legacy public config stores temporal and spatial merge sizes in
        # img_token_compression_config, while the native Transformers config
        # exposes them directly on vision_config.
        vision_config = getattr(hf_config, "vision_config", None)
        hf_config_dict = _config_to_dict(hf_config)
        compression_config = _config_value(hf_config, "img_token_compression_config", None)
        if compression_config is None and vision_config is not None:
            compression_config = _config_value(vision_config, "img_token_compression_config", None)
        compression_config = compression_config or {}
        spatial_merge_size = int(
            _config_value(
                vision_config,
                "spatial_merge_size",
                _config_value(compression_config, "spatial_merge_size", 2),
            )
        )
        temporal_patch_size = int(
            _config_value(
                vision_config,
                "temporal_patch_size",
                _config_value(compression_config, "temporal_patch_size", 2),
            )
        )
        # Normalize the legacy schema for the local vision implementation.
        if vision_config is not None:
            if isinstance(vision_config, dict):
                vision_config.setdefault("spatial_merge_size", spatial_merge_size)
                vision_config.setdefault("temporal_patch_size", temporal_patch_size)
            else:
                if not hasattr(vision_config, "spatial_merge_size"):
                    vision_config.spatial_merge_size = spatial_merge_size
                if not hasattr(vision_config, "temporal_patch_size"):
                    vision_config.temporal_patch_size = temporal_patch_size

        image_token_id = _config_value(hf_config, "image_token_id")
        if image_token_id is None:
            image_token_id = _config_value(hf_config, "image_token_index", 200025)
        video_token_id = _config_value(hf_config, "video_token_id")
        if video_token_id is None:
            video_token_id = _config_value(hf_config, "video_token_index", 200026)

        sparse_config = _config_value(text_config, "sparse_attention_config", {}) or {}
        layer_types = _config_value(text_config, "layer_types")
        if layer_types is not None:
            lightning_indexer_layers = [
                layer_idx
                for layer_idx, layer_type in enumerate(layer_types)
                if layer_type == "minimax_m3_sparse"
            ]
        else:
            sparse_attention_freq = _config_value(sparse_config, "sparse_attention_freq", []) or []
            lightning_indexer_layers = [
                layer_idx for layer_idx, enabled in enumerate(sparse_attention_freq) if enabled
            ]

        return {
            "vision_config": vision_config,
            "hf_config_dict": hf_config_dict,
            "spatial_merge_size": spatial_merge_size,
            "temporal_patch_size": temporal_patch_size,
            "image_token_id": int(image_token_id),
            "video_token_id": int(video_token_id),
            "projector_hidden_size": int(
                _config_value(hf_config, "projector_hidden_size", hidden_size)
            ),
            "multimodal_projector_bias": bool(
                _config_value(hf_config, "multimodal_projector_bias", True)
            ),
            "lightning_indexer_layers": lightning_indexer_layers,
            "index_n_heads": int(
                _config_value(
                    text_config,
                    "index_n_heads",
                    _config_value(sparse_config, "sparse_num_index_heads", 4),
                )
            ),
            "index_head_dim": int(
                _config_value(
                    text_config,
                    "index_head_dim",
                    _config_value(sparse_config, "sparse_index_dim", 128),
                )
            ),
        }

    @classmethod
    def megatron_to_hf_config(cls, provider: MiniMaxM3ModelConfig) -> dict[str, Any]:
        """Build the nested MiniMax-M3 VLM config used for Hugging Face export.

        Accepts the text-only and the vision-language builder configs.
        """
        is_vision_language = isinstance(provider, MiniMaxM3VLModelConfig)
        hf_config = (
            copy.deepcopy(provider.hf_config_dict)
            if is_vision_language and provider.hf_config_dict
            else {}
        )
        text_config = copy.deepcopy(hf_config.get("text_config", {}))
        generated_text_config = super().megatron_to_hf_config(provider)
        standard_text_config_keys = (
            "hidden_size",
            "num_hidden_layers",
            "num_attention_heads",
            "num_key_value_heads",
            "head_dim",
            "vocab_size",
            "rms_norm_eps",
            "rope_theta",
            "partial_rotary_factor",
            "use_qk_norm",
            "tie_word_embeddings",
            "num_local_experts",
            "num_experts_per_tok",
            "scoring_func",
            "routed_scaling_factor",
        )
        text_config.update(
            {
                key: generated_text_config[key]
                for key in standard_text_config_keys
                if key in generated_text_config
            }
        )
        moe_layer_freq = list(provider.moe_layer_freq)
        rope_parameters = copy.deepcopy(text_config.get("rope_parameters", {})) or {}
        rope_parameters.update(
            {"rope_theta": provider.rotary_base, "partial_rotary_factor": provider.rotary_percent}
        )
        text_config.update(
            {
                "architectures": ["MiniMaxM3SparseForCausalLM"],
                "intermediate_size": provider.moe_ffn_hidden_size,
                "dense_intermediate_size": provider.ffn_hidden_size,
                "shared_intermediate_size": provider.moe_shared_expert_intermediate_size,
                "rotary_dim": round(provider.rotary_percent * provider.kv_channels),
                "hidden_act": "swigluoai",
                "use_gemma_norm": provider.layernorm_zero_centered_gamma,
                "n_shared_experts": 1 if provider.moe_shared_expert_intermediate_size else 0,
                "use_routing_bias": provider.moe_router_enable_expert_bias,
                "moe_layer_freq": moe_layer_freq,
                "mlp_layer_types": ["sparse" if enabled else "dense" for enabled in moe_layer_freq],
                "rope_parameters": rope_parameters,
                "swiglu_alpha": 1.702,
                "swiglu_limit": provider.activation_func_clamp_value,
            }
        )
        text_config.setdefault("max_position_embeddings", provider.seq_length)

        if is_vision_language:
            sparse_layer_indices = set(provider.lightning_indexer_layers)
            sparse_attention_freq = [
                int(layer_idx in sparse_layer_indices) for layer_idx in range(provider.num_layers)
            ]
            text_config.update(
                {
                    "index_n_heads": provider.index_n_heads,
                    "index_head_dim": provider.index_head_dim,
                    "layer_types": [
                        "minimax_m3_sparse" if enabled else "full_attention"
                        for enabled in sparse_attention_freq
                    ],
                }
            )
            sparse_config = copy.deepcopy(text_config.get("sparse_attention_config", {}))
            sparse_config.update(
                {
                    "sparse_num_index_heads": provider.index_n_heads,
                    "sparse_index_dim": provider.index_head_dim,
                    "sparse_attention_freq": sparse_attention_freq,
                    "sparse_disable_index_value": sparse_attention_freq,
                }
            )
            text_config["sparse_attention_config"] = sparse_config

            vision_config = copy.deepcopy(
                hf_config.get("vision_config", _config_to_dict(provider.vision_config))
            )
            vision_config.update(
                {
                    "spatial_merge_size": provider.spatial_merge_size,
                    "temporal_patch_size": provider.temporal_patch_size,
                }
            )
            compression_config = copy.deepcopy(hf_config.get("img_token_compression_config", {}))
            compression_config.update(
                {
                    "image_token_compression_method": "patch_merge",
                    "spatial_merge_size": provider.spatial_merge_size,
                    "temporal_patch_size": provider.temporal_patch_size,
                }
            )
            hf_config.update(
                {
                    "vision_config": vision_config,
                    "img_token_compression_config": compression_config,
                    "image_token_index": provider.image_token_id,
                    "video_token_index": provider.video_token_id,
                    "projector_hidden_size": provider.projector_hidden_size,
                    "multimodal_projector_bias": provider.multimodal_projector_bias,
                }
            )

        dtype_name = str(provider.params_dtype).removeprefix("torch.")
        hf_config.update(
            {
                "architectures": ["MiniMaxM3SparseForConditionalGeneration"],
                "model_type": "minimax_m3_vl",
                "text_config": text_config,
                "tie_word_embeddings": provider.share_embeddings_and_output_weights,
                "torch_dtype": dtype_name,
            }
        )
        return hf_config

    def mapping_registry(self) -> MegatronMappingRegistry:
        """Return parameter mappings for the MiniMax-M3 VLM.

        Text mappings target the nested ``language_model``. Vision and
        projector modules intentionally preserve the legacy checkpoint names,
        so their mappings are replicated identity mappings.
        """
        language_prefix = "language_model."
        param_mappings = {
            # Global weights
            f"{language_prefix}embedding.word_embeddings.weight": "language_model.model.embed_tokens.weight",
            f"{language_prefix}output_layer.weight": "language_model.lm_head.weight",
            f"{language_prefix}decoder.final_layernorm.weight": "language_model.model.norm.weight",
            # Input layernorm (fused into linear_qkv for the TE backend)
            f"{language_prefix}decoder.layers.*.input_layernorm.weight": "language_model.model.layers.*.input_layernorm.weight",
            f"{language_prefix}decoder.layers.*.self_attention.linear_qkv.layer_norm_weight": "language_model.model.layers.*.input_layernorm.weight",
            # Post-attention layernorm: pre_mlp_layernorm on MoE layers,
            # fused into linear_fc1 on dense layers
            f"{language_prefix}decoder.layers.*.pre_mlp_layernorm.weight": "language_model.model.layers.*.post_attention_layernorm.weight",
            f"{language_prefix}decoder.layers.*.mlp.linear_fc1.layer_norm_weight": "language_model.model.layers.*.post_attention_layernorm.weight",
            # Attention
            f"{language_prefix}decoder.layers.*.self_attention.linear_proj.weight": "language_model.model.layers.*.self_attn.o_proj.weight",
            # Per-head QK RMSNorm (weight shape = head_dim)
            f"{language_prefix}decoder.layers.*.self_attention.q_layernorm.weight": "language_model.model.layers.*.self_attn.q_norm.weight",
            f"{language_prefix}decoder.layers.*.self_attention.k_layernorm.weight": "language_model.model.layers.*.self_attn.k_norm.weight",
            # Dense-layer MLP down projection
            f"{language_prefix}decoder.layers.*.mlp.linear_fc2.weight": "language_model.model.layers.*.mlp.down_proj.weight",
            # MoE router and expert bias — on-disk uses the block_sparse_moe prefix
            f"{language_prefix}decoder.layers.*.mlp.router.weight": "language_model.model.layers.*.block_sparse_moe.gate.weight",
            f"{language_prefix}decoder.layers.*.mlp.router.expert_bias": "language_model.model.layers.*.block_sparse_moe.e_score_correction_bias",
            # Shared expert down projection
            f"{language_prefix}decoder.layers.*.mlp.shared_experts.linear_fc2.weight": "language_model.model.layers.*.block_sparse_moe.shared_experts.down_proj.weight",
        }

        mapping_list = [
            AutoMapping(megatron_param=megatron_param, hf_param=hf_param)
            for megatron_param, hf_param in param_mappings.items()
        ]

        mapping_list.extend(
            [
                # QKV
                QKVMapping(
                    megatron_param=f"{language_prefix}decoder.layers.*.self_attention.linear_qkv.weight",
                    q="language_model.model.layers.*.self_attn.q_proj.weight",
                    k="language_model.model.layers.*.self_attn.k_proj.weight",
                    v="language_model.model.layers.*.self_attn.v_proj.weight",
                ),
                # Dense-layer gated MLP
                GatedMLPMapping(
                    megatron_param=f"{language_prefix}decoder.layers.*.mlp.linear_fc1.weight",
                    gate="language_model.model.layers.*.mlp.gate_proj.weight",
                    up="language_model.model.layers.*.mlp.up_proj.weight",
                ),
                # Shared expert gated MLP
                GatedMLPMapping(
                    megatron_param=f"{language_prefix}decoder.layers.*.mlp.shared_experts.linear_fc1.weight",
                    gate="language_model.model.layers.*.block_sparse_moe.shared_experts.gate_proj.weight",
                    up="language_model.model.layers.*.block_sparse_moe.shared_experts.up_proj.weight",
                ),
                # Routed experts — on-disk layout: per-expert w1 (gate), w3 (up), w2 (down)
                GatedMLPMapping(
                    megatron_param=f"{language_prefix}decoder.layers.*.mlp.experts.linear_fc1.weight*",
                    gate="language_model.model.layers.*.block_sparse_moe.experts.*.w1.weight",
                    up="language_model.model.layers.*.block_sparse_moe.experts.*.w3.weight",
                ),
                AutoMapping(
                    megatron_param=f"{language_prefix}decoder.layers.*.mlp.experts.linear_fc2.weight*",
                    hf_param="language_model.model.layers.*.block_sparse_moe.experts.*.w2.weight",
                ),
                ReplicatedMapping(
                    megatron_param="lightning_indexers.*.q_proj.weight",
                    hf_param="language_model.model.layers.*.self_attn.index_q_proj.weight",
                ),
                ReplicatedMapping(
                    megatron_param="lightning_indexers.*.k_proj.weight",
                    hf_param="language_model.model.layers.*.self_attn.index_k_proj.weight",
                ),
                ReplicatedMapping(
                    megatron_param="lightning_indexers.*.q_norm.weight",
                    hf_param="language_model.model.layers.*.self_attn.index_q_norm.weight",
                ),
                ReplicatedMapping(
                    megatron_param="lightning_indexers.*.k_norm.weight",
                    hf_param="language_model.model.layers.*.self_attn.index_k_norm.weight",
                ),
                ReplicatedMapping(megatron_param="vision_tower.**", hf_param="vision_tower.**"),
                ReplicatedMapping(
                    megatron_param="multi_modal_projector.**", hf_param="multi_modal_projector.**"
                ),
                ReplicatedMapping(
                    megatron_param="patch_merge_mlp.**", hf_param="patch_merge_mlp.**"
                ),
            ]
        )

        return MegatronMappingRegistry(*mapping_list)
