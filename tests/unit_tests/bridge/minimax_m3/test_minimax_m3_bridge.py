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

# Adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/98c67c6336235e790d7cd3c5b48b58f8b57baf32/tests/unit_tests/models/minimax_m3/test_minimax_m3_bridge.py
# Source license: Apache-2.0.

"""
Unit tests for the MiniMax-M3 bridge.
"""

from functools import partial
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from transformers import GenerationConfig

from megatron.bridge.models.conversion.model_bridge import MegatronModelBridge
from megatron.bridge.models.conversion.model_builder import _apply_mixed_precision_wrapper
from megatron.bridge.models.conversion.param_mapping import AutoMapping, ReplicatedMapping
from megatron.bridge.models.hf_pretrained.causal_lm import PreTrainedCausalLM
from megatron.bridge.models.minimax_m3.minimax_m3_bridge import MiniMaxM3Bridge
from megatron.bridge.models.minimax_m3.minimax_m3_config import (
    MiniMaxM3ModelConfig,
    MiniMaxM3VLModelConfig,
)
from megatron.bridge.models.minimax_m3.modeling_minimax_m3_vl.layer_spec import (
    MiniMaxM3TopKRouter,
    _promote_router_weights_to_float32,
    minimax_m3_block_spec,
)
from megatron.bridge.models.minimax_m3.modeling_minimax_m3_vl.model import (
    MiniMaxM3LightningIndexerState,
)
from megatron.core.extensions.transformer_engine import TEDotProductAttention
from megatron.core.fusions.fused_bias_geglu import quick_gelu
from megatron.core.transformer.dot_product_attention import DotProductAttention
from megatron.core.transformer.enums import AttnBackend
from megatron.core.transformer.moe.router import TopKRouter
from megatron.training.config.instantiate_utils import instantiate

_LAYER_SPEC_MODULE = "megatron.bridge.models.minimax_m3.modeling_minimax_m3_vl.layer_spec"


# Toy text-backbone config (mirrors the shape of MiniMaxAI/MiniMax-M3 text_config)
_MINIMAX_M3_TEXT_CONFIG = {
    "architectures": ["MiniMaxM3SparseForCausalLM"],
    "hidden_size": 64,
    "intermediate_size": 32,
    "dense_intermediate_size": 128,
    "shared_intermediate_size": 32,
    "n_shared_experts": 1,
    "num_hidden_layers": 4,
    "num_attention_heads": 8,
    "num_key_value_heads": 4,
    "head_dim": 16,
    "hidden_act": "swigluoai",
    "max_position_embeddings": 4096,
    "rms_norm_eps": 1e-06,
    "rope_theta": 5000000.0,
    "rotary_dim": 8,
    "partial_rotary_factor": 0.5,
    "vocab_size": 1024,
    "tie_word_embeddings": False,
    "attention_dropout": 0.0,
    "num_local_experts": 8,
    "num_experts_per_tok": 2,
    "scoring_func": "sigmoid",
    "use_routing_bias": True,
    "use_qk_norm": True,
    "use_gemma_norm": True,
    "qk_norm_type": "per_head",
    "routed_scaling_factor": 2.0,
    "router_aux_loss_coef": 0.001,
    "moe_layer_freq": [0, 1, 1, 1],
    "sparse_attention_config": {
        "sparse_num_index_heads": 2,
        "sparse_index_dim": 8,
        "sparse_attention_freq": [0, 1, 1, 1],
    },
    "num_nextn_predict_layers": 1,
    "swiglu_alpha": 1.702,
    "swiglu_limit": 7.0,
    "torch_dtype": "bfloat16",
}

_MINIMAX_M3_VL_CONFIG = {
    "architectures": ["MiniMaxM3SparseForConditionalGeneration"],
    "model_type": "minimax_m3_vl",
    "image_token_index": 200025,
    "video_token_index": 200026,
    "projector_hidden_size": 64,
    "multimodal_projector_bias": True,
    "img_token_compression_config": {
        "image_token_compression_method": "patch_merge",
        "spatial_merge_size": 2,
        "temporal_patch_size": 2,
    },
    "torch_dtype": "bfloat16",
}

_MINIMAX_M3_VISION_CONFIG = {
    "hidden_size": 32,
    "intermediate_size": 64,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "patch_size": 2,
    "image_size": 4,
    "rope_theta": 10000.0,
    "attention_dropout": 0.0,
    "hidden_act": "gelu",
    "layer_norm_eps": 1e-5,
    "num_channels": 3,
}


_DELETE = object()


def _make_text_config(overrides: dict | None = None) -> Mock:
    values = dict(_MINIMAX_M3_TEXT_CONFIG)
    if overrides:
        for key, value in overrides.items():
            if value is _DELETE:
                values.pop(key, None)
            else:
                values[key] = value
    cfg = Mock(spec=list(values.keys()))
    for k, v in values.items():
        setattr(cfg, k, v)
    return cfg


def _make_pretrained(text_overrides: dict | None = None) -> Mock:
    text_cfg = _make_text_config(text_overrides)

    vision_cfg = Mock(spec=list(_MINIMAX_M3_VISION_CONFIG.keys()))
    for key, value in _MINIMAX_M3_VISION_CONFIG.items():
        setattr(vision_cfg, key, value)

    outer_keys = list(_MINIMAX_M3_VL_CONFIG.keys()) + ["text_config", "vision_config", "to_dict"]
    outer_cfg = Mock(spec=outer_keys)
    for k, v in _MINIMAX_M3_VL_CONFIG.items():
        setattr(outer_cfg, k, v)
    outer_cfg.text_config = text_cfg
    outer_cfg.vision_config = vision_cfg
    outer_cfg.to_dict.return_value = {
        **_MINIMAX_M3_VL_CONFIG,
        "text_config": dict(_MINIMAX_M3_TEXT_CONFIG),
        "vision_config": dict(_MINIMAX_M3_VISION_CONFIG),
    }

    m = Mock(spec=PreTrainedCausalLM)
    m.config = outer_cfg
    m.generation_config = Mock(spec=GenerationConfig)
    return m


class TestMiniMaxM3Bridge:
    """Unit tests for MiniMaxM3Bridge config mapping and mapping registry."""

    @pytest.fixture
    def mock_pretrained(self):
        return _make_pretrained()

    def test_registration(self):
        assert issubclass(MiniMaxM3Bridge, MegatronModelBridge)

    def test_model_config_maps_core_config(self, mock_pretrained):
        bridge = MiniMaxM3Bridge()
        model_config = bridge.hf_config_to_model_config(mock_pretrained.config)

        text_config = mock_pretrained.config.text_config
        assert model_config.hidden_size == text_config.hidden_size
        assert model_config.num_layers == text_config.num_hidden_layers
        assert model_config.num_attention_heads == text_config.num_attention_heads
        assert model_config.num_query_groups == text_config.num_key_value_heads
        assert model_config.kv_channels == text_config.head_dim
        assert model_config.vocab_size == text_config.vocab_size
        assert model_config.layernorm_epsilon == text_config.rms_norm_eps
        assert model_config.rotary_base == text_config.rope_theta
        assert model_config.num_moe_experts == text_config.num_local_experts
        assert model_config.moe_router_topk == text_config.num_experts_per_tok
        assert model_config.share_embeddings_and_output_weights is False
        assert isinstance(model_config, MiniMaxM3VLModelConfig)
        assert model_config.lightning_indexer_layers == [1, 2, 3]
        assert model_config.index_n_heads == 2
        assert model_config.index_head_dim == 8

    def test_model_config_maps_native_lightning_indexer_config(self):
        mock_pretrained = _make_pretrained(
            {
                "sparse_attention_config": _DELETE,
                "layer_types": [
                    "full_attention",
                    "minimax_m3_sparse",
                    "full_attention",
                    "minimax_m3_sparse",
                ],
                "index_n_heads": 3,
                "index_head_dim": 12,
            }
        )

        model_config = MiniMaxM3Bridge().hf_config_to_model_config(mock_pretrained.config)

        assert model_config.lightning_indexer_layers == [1, 3]
        assert model_config.index_n_heads == 3
        assert model_config.index_head_dim == 12

    def test_model_config_maps_multimodal_config(self, mock_pretrained):
        model_config = MiniMaxM3Bridge().hf_config_to_model_config(mock_pretrained.config)

        assert model_config.vision_config is mock_pretrained.config.vision_config
        assert model_config.image_token_id == 200025
        assert model_config.video_token_id == 200026
        assert model_config.projector_hidden_size == 64
        assert model_config.multimodal_projector_bias is True
        assert model_config.spatial_merge_size == 2
        assert model_config.temporal_patch_size == 2
        assert model_config.hf_config_dict["model_type"] == "minimax_m3_vl"

    def test_vlm_config_can_recover_checkpoint_compatible_text_config(self, mock_pretrained):
        vlm_config = MiniMaxM3Bridge().hf_config_to_model_config(mock_pretrained.config)

        text_config = vlm_config.to_text_config()

        assert type(text_config) is MiniMaxM3ModelConfig
        assert text_config.hidden_size == vlm_config.hidden_size
        assert text_config.num_layers == vlm_config.num_layers
        assert text_config.transformer_layer_spec == vlm_config.transformer_layer_spec
        assert text_config.moe_token_dispatcher_type == "flex"
        assert text_config.moe_flex_dispatcher_backend == "hybridep"
        assert text_config.moe_flex_dispatcher_num_sms == 16
        assert text_config.moe_permute_fusion_into_hybridep is False
        assert not hasattr(text_config, "vision_config")

    def test_model_config_uses_top_level_embedding_tie_contract(self):
        mock_pretrained = _make_pretrained({"tie_word_embeddings": False})
        mock_pretrained.config.tie_word_embeddings = True

        model_config = MiniMaxM3Bridge().hf_config_to_model_config(mock_pretrained.config)

        assert model_config.share_embeddings_and_output_weights is True

    def test_model_config_splits_dense_and_expert_ffn_sizes(self, mock_pretrained):
        """intermediate_size is the per-expert size; dense layers use dense_intermediate_size."""
        bridge = MiniMaxM3Bridge()
        model_config = bridge.hf_config_to_model_config(mock_pretrained.config)

        text_config = mock_pretrained.config.text_config
        assert model_config.ffn_hidden_size == text_config.dense_intermediate_size
        assert model_config.moe_ffn_hidden_size == text_config.intermediate_size

    def test_model_config_sets_moe_sigmoid_routing(self, mock_pretrained):
        bridge = MiniMaxM3Bridge()
        model_config = bridge.hf_config_to_model_config(mock_pretrained.config)

        assert model_config.moe_grouped_gemm is True
        assert model_config.moe_router_pre_softmax is False
        assert model_config.moe_router_score_function == "sigmoid"
        assert model_config.moe_router_enable_expert_bias is True
        assert model_config.moe_token_dispatcher_type == "flex"
        assert model_config.moe_flex_dispatcher_backend == "hybridep"
        assert model_config.moe_flex_dispatcher_num_sms == 16
        assert model_config.moe_permute_fusion_into_hybridep is False
        assert model_config.moe_router_load_balancing_type == "aux_loss"
        assert model_config.moe_router_topk_scaling_factor == 2.0
        assert model_config.moe_shared_expert_intermediate_size == 32
        assert model_config.moe_shared_expert_overlap is False
        assert model_config.moe_layer_freq == [0, 1, 1, 1]

    def test_model_config_derives_moe_layer_freq_from_mlp_layer_types(self):
        """The native transformers config exposes mlp_layer_types instead of moe_layer_freq."""
        mock_pretrained = _make_pretrained(
            {"moe_layer_freq": _DELETE, "mlp_layer_types": ["dense", "sparse", "sparse", "sparse"]}
        )
        bridge = MiniMaxM3Bridge()
        model_config = bridge.hf_config_to_model_config(mock_pretrained.config)

        assert model_config.moe_layer_freq == [0, 1, 1, 1]

    def test_model_config_disables_mtp(self, mock_pretrained):
        """The checkpoint config advertises MTP layers but ships no mtp.* weights."""
        bridge = MiniMaxM3Bridge()
        model_config = bridge.hf_config_to_model_config(mock_pretrained.config)

        assert model_config.mtp_num_layers is None

    def test_model_config_sets_gemma_style_norm(self, mock_pretrained):
        bridge = MiniMaxM3Bridge()
        model_config = bridge.hf_config_to_model_config(mock_pretrained.config)

        assert model_config.normalization == "RMSNorm"
        assert model_config.layernorm_zero_centered_gamma is True
        assert model_config.qk_layernorm is True

    def test_model_config_sets_swigluoai_activation(self, mock_pretrained):
        bridge = MiniMaxM3Bridge()
        model_config = bridge.hf_config_to_model_config(mock_pretrained.config)

        assert model_config.gated_linear_unit is True
        assert model_config.activation_func is quick_gelu
        assert model_config.activation_func_clamp_value == 7.0
        assert model_config.glu_linear_offset == 1.0
        assert model_config.bias_activation_fusion is False

    def test_hf_to_megatron_activation_swigluoai(self):
        assert MiniMaxM3Bridge.hf_to_megatron_activation("swigluoai") is quick_gelu

    def test_hf_to_megatron_activation_unknown_raises(self):
        with pytest.raises(ValueError):
            MiniMaxM3Bridge.hf_to_megatron_activation("not_a_real_activation")

    def test_model_config_calculates_rotary_percent(self, mock_pretrained):
        bridge = MiniMaxM3Bridge()
        model_config = bridge.hf_config_to_model_config(mock_pretrained.config)

        text_config = mock_pretrained.config.text_config
        expected = text_config.rotary_dim / text_config.head_dim
        assert abs(model_config.rotary_percent - expected) < 1e-6

    def test_model_config_rotary_percent_missing_fields(self):
        """When rotary_dim is absent, no AttributeError is raised."""
        mock_pretrained = _make_pretrained({"rotary_dim": None})
        bridge = MiniMaxM3Bridge()
        model_config = bridge.hf_config_to_model_config(mock_pretrained.config)
        assert hasattr(model_config, "rotary_percent")

    def test_model_config_dtype_bfloat16(self, mock_pretrained):
        bridge = MiniMaxM3Bridge()
        model_config = bridge.hf_config_to_model_config(mock_pretrained.config)

        assert model_config.bf16 is True
        assert model_config.fp16 is False
        assert model_config.params_dtype == torch.bfloat16
        assert model_config.autocast_dtype == torch.bfloat16

    def test_model_config_caps_seq_length(self, mock_pretrained):
        bridge = MiniMaxM3Bridge()
        model_config = bridge.hf_config_to_model_config(mock_pretrained.config)

        assert model_config.seq_length == 4096

    def test_mapping_registry_contains_critical_weights(self):
        bridge = MiniMaxM3Bridge()
        registry = bridge.mapping_registry()

        megatron_params = [str(m.megatron_param) for m in registry]
        assert any("word_embeddings" in p for p in megatron_params), "Embedding mapping missing"
        assert any("output_layer" in p for p in megatron_params), "LM head mapping missing"
        assert any("linear_qkv.weight" in p for p in megatron_params), "QKV mapping missing"
        assert any("linear_proj" in p for p in megatron_params), "o_proj mapping missing"
        assert any("q_layernorm" in p for p in megatron_params), "Q norm mapping missing"
        assert any("k_layernorm" in p for p in megatron_params), "K norm mapping missing"
        assert any("mlp.router.weight" in p for p in megatron_params), "MoE router mapping missing"
        assert any(
            "mlp.router.expert_bias" in p for p in megatron_params
        ), "Expert bias mapping missing"
        assert any(
            "mlp.experts.linear_fc1" in p for p in megatron_params
        ), "Expert gate/up mapping missing"
        assert any(
            "mlp.experts.linear_fc2" in p for p in megatron_params
        ), "Expert down mapping missing"
        assert any(
            "mlp.shared_experts.linear_fc1" in p for p in megatron_params
        ), "Shared expert mapping missing"
        assert any(
            "mlp.linear_fc1.weight" in p for p in megatron_params
        ), "Dense MLP mapping missing"

    def test_router_hook_preserves_float32_during_native_state_reload(self):
        router = TopKRouter.__new__(TopKRouter)
        torch.nn.Module.__init__(router)
        router.qb_bias_space = "score"
        router.weight = torch.nn.Parameter(torch.empty(8, 64, dtype=torch.bfloat16))
        model = torch.nn.Module()
        model.router = router
        source_weight = torch.randn(8, 64, dtype=torch.float32)

        _promote_router_weights_to_float32([model])
        model.load_state_dict({"router.weight": source_weight})

        assert router.weight.dtype == torch.float32
        assert torch.equal(router.weight, source_weight)

    def test_router_weight_survives_mixed_precision_wrapper(self):
        router = TopKRouter.__new__(TopKRouter)
        torch.nn.Module.__init__(router)
        router.qb_bias_space = "score"
        router.weight = torch.nn.Parameter(torch.empty(8, 64, dtype=torch.bfloat16))
        model = torch.nn.Module()
        model.router = router
        source_weight = torch.randn(8, 64, dtype=torch.float32)

        _promote_router_weights_to_float32([model])
        model.load_state_dict({"router.weight": source_weight})
        wrapped = _apply_mixed_precision_wrapper(
            [model], object(), lambda _config, module: module.bfloat16()
        )

        assert wrapped == [model]
        assert router.weight.dtype == torch.float32
        assert torch.equal(router.weight, source_weight)

    def test_router_gating_casts_input_to_float32_weight_dtype(self, monkeypatch):
        captured_inputs = []

        def fake_gating(_router, hidden_states):
            captured_inputs.append(hidden_states)
            return hidden_states

        monkeypatch.setattr(TopKRouter, "gating", fake_gating)
        router = object.__new__(MiniMaxM3TopKRouter)
        torch.nn.Module.__init__(router)
        router.weight = torch.nn.Parameter(torch.randn(8, 64, dtype=torch.float32))
        hidden_states = torch.randn(2, 3, 64, dtype=torch.bfloat16)

        output = MiniMaxM3TopKRouter.gating(router, hidden_states)

        assert captured_inputs[0].dtype == torch.float32
        assert torch.equal(captured_inputs[0], hidden_states.float())
        assert output is captured_inputs[0]
        assert hidden_states.dtype == torch.bfloat16

    def test_router_gating_does_not_copy_matching_dtype_input(self, monkeypatch):
        captured_inputs = []

        def fake_gating(_router, hidden_states):
            captured_inputs.append(hidden_states)
            return hidden_states

        monkeypatch.setattr(TopKRouter, "gating", fake_gating)
        router = object.__new__(MiniMaxM3TopKRouter)
        torch.nn.Module.__init__(router)
        router.weight = torch.nn.Parameter(torch.randn(8, 64, dtype=torch.float32))
        hidden_states = torch.randn(2, 3, 64, dtype=torch.float32)

        MiniMaxM3TopKRouter.gating(router, hidden_states)

        assert captured_inputs[0] is hidden_states

    def test_block_spec_installs_minimax_router_only_for_moe_layers(self, monkeypatch):
        from megatron.core.transformer.moe.moe_layer import MoELayer, MoESubmodules

        moe_submodules = MoESubmodules(experts=object())
        moe_layer_spec = SimpleNamespace(
            submodules=SimpleNamespace(mlp=partial(MoELayer, submodules=moe_submodules))
        )
        dense_mlp_spec = object()
        dense_layer_spec = SimpleNamespace(submodules=SimpleNamespace(mlp=dense_mlp_spec))
        block_spec = SimpleNamespace(layer_specs=[dense_layer_spec, moe_layer_spec])
        calls = []

        def fake_get_gpt_decoder_block_spec(config, use_transformer_engine=True, **kwargs):
            calls.append((config, use_transformer_engine, kwargs))
            return block_spec

        monkeypatch.setattr(
            f"{_LAYER_SPEC_MODULE}.get_gpt_decoder_block_spec", fake_get_gpt_decoder_block_spec
        )
        config = SimpleNamespace(attention_backend=AttnBackend.auto)

        output = minimax_m3_block_spec(
            config, use_transformer_engine=True, vp_stage=2, pp_rank=1, extra="value"
        )

        assert output is block_spec
        assert calls == [
            (
                config,
                True,
                {
                    "normalization": None,
                    "qk_l2_norm": False,
                    "vp_stage": 2,
                    "pp_rank": 1,
                    "extra": "value",
                },
            )
        ]
        assert dense_layer_spec.submodules.mlp is dense_mlp_spec
        assert moe_layer_spec.submodules.mlp.func is MoELayer
        assert moe_layer_spec.submodules.mlp.keywords["submodules"].router is MiniMaxM3TopKRouter
        assert moe_submodules.router is TopKRouter

    def test_minimax_router_is_registered_as_replicated(self):
        assert "MiniMaxM3TopKRouter" in AutoMapping._MODULE_TYPE_REGISTRY["replicated"]

    @pytest.mark.parametrize("backend", ["local", AttnBackend.local])
    def test_block_spec_uses_local_core_attention_for_the_local_backend(self, monkeypatch, backend):
        """Megatron-LM's GPT builder swaps the core attention of a single layer spec only."""
        attention = SimpleNamespace(
            submodules=SimpleNamespace(core_attention=TEDotProductAttention)
        )
        other = SimpleNamespace(submodules=SimpleNamespace(core_attention=object))
        layer_specs = [
            SimpleNamespace(submodules=SimpleNamespace(self_attention=attention, mlp=object())),
            SimpleNamespace(submodules=SimpleNamespace(self_attention=attention, mlp=object())),
            SimpleNamespace(submodules=SimpleNamespace(self_attention=other, mlp=object())),
        ]
        monkeypatch.setattr(
            f"{_LAYER_SPEC_MODULE}.get_gpt_decoder_block_spec",
            lambda *args, **kwargs: SimpleNamespace(layer_specs=layer_specs),
        )

        minimax_m3_block_spec(
            SimpleNamespace(attention_backend=backend), use_transformer_engine=True
        )

        assert attention.submodules.core_attention is DotProductAttention
        # A core attention other than Transformer Engine's is left as it is.
        assert other.submodules.core_attention is object

    def test_block_spec_keeps_transformer_engine_core_attention_by_default(self, monkeypatch):
        attention = SimpleNamespace(
            submodules=SimpleNamespace(core_attention=TEDotProductAttention)
        )
        layer_spec = SimpleNamespace(submodules=SimpleNamespace(self_attention=attention, mlp=None))
        monkeypatch.setattr(
            f"{_LAYER_SPEC_MODULE}.get_gpt_decoder_block_spec",
            lambda *args, **kwargs: SimpleNamespace(layer_specs=[layer_spec]),
        )

        minimax_m3_block_spec(
            SimpleNamespace(attention_backend=AttnBackend.auto), use_transformer_engine=True
        )

        assert attention.submodules.core_attention is TEDotProductAttention

    def test_block_spec_serialized_target_can_be_instantiated(self):
        layer_spec = instantiate(
            {
                "_target_": (
                    "megatron.bridge.models.minimax_m3.minimax_m3_bridge.minimax_m3_block_spec"
                ),
                "_partial_": True,
                "use_transformer_engine": True,
            }
        )

        assert layer_spec.func is minimax_m3_block_spec
        assert layer_spec.keywords == {"use_transformer_engine": True}

    @pytest.mark.parametrize(
        "target",
        [
            # Megatron Bridge's builder-backed run configs name the bridge module.
            "megatron.bridge.models.minimax_m3.minimax_m3_bridge.minimax_m3_block_spec",
            f"{_LAYER_SPEC_MODULE}.minimax_m3_block_spec",
        ],
    )
    def test_block_spec_run_config_target_restores_the_function(self, target):
        assert instantiate({"_target_": target, "_call_": False}) is minimax_m3_block_spec

    def test_mapping_registry_uses_language_model_prefix(self):
        """Text params are nested under language_model on both sides."""
        bridge = MiniMaxM3Bridge()
        registry = bridge.mapping_registry()

        for mapping in registry:
            hf_param = mapping.hf_param
            hf_params = hf_param.values() if isinstance(hf_param, dict) else [hf_param]
            if not all(str(param).startswith("language_model.") for param in hf_params):
                continue
            if str(mapping.megatron_param).startswith("lightning_indexers."):
                continue
            assert str(mapping.megatron_param).startswith("language_model.")
            for p in hf_params:
                assert str(p).startswith(
                    "language_model."
                ), f"HF param missing language_model. prefix: {p}"

    def test_mapping_registry_maps_complete_vision_namespace(self):
        bridge = MiniMaxM3Bridge()
        registry = bridge.mapping_registry()

        replicated = {
            mapping.megatron_param: mapping.hf_param
            for mapping in registry
            if isinstance(mapping, ReplicatedMapping)
        }
        assert replicated["vision_tower.**"] == "vision_tower.**"
        assert replicated["multi_modal_projector.**"] == "multi_modal_projector.**"
        assert replicated["patch_merge_mlp.**"] == "patch_merge_mlp.**"

    def test_mapping_registry_covers_every_released_vision_and_projector_key(self):
        registry = MiniMaxM3Bridge().mapping_registry()
        vision_keys = [
            "vision_tower.vision_model.embeddings.patch_embedding.weight",
            "vision_tower.vision_model.pre_layrnorm.weight",
            "vision_tower.vision_model.pre_layrnorm.bias",
        ]
        layer_suffixes = [
            "layer_norm1.weight",
            "layer_norm1.bias",
            "self_attn.q_proj.weight",
            "self_attn.q_proj.bias",
            "self_attn.k_proj.weight",
            "self_attn.k_proj.bias",
            "self_attn.v_proj.weight",
            "self_attn.v_proj.bias",
            "self_attn.out_proj.weight",
            "self_attn.out_proj.bias",
            "layer_norm2.weight",
            "layer_norm2.bias",
            "mlp.fc1.weight",
            "mlp.fc1.bias",
            "mlp.fc2.weight",
            "mlp.fc2.bias",
        ]
        vision_keys.extend(
            f"vision_tower.vision_model.encoder.layers.{layer}.{suffix}"
            for layer in range(32)
            for suffix in layer_suffixes
        )
        projector_keys = [
            f"{module}.linear_{layer}.{parameter}"
            for module in ("multi_modal_projector", "patch_merge_mlp")
            for layer in (1, 2)
            for parameter in ("weight", "bias")
        ]

        assert len(vision_keys) == 515
        assert len(projector_keys) == 8
        for key in [*vision_keys, *projector_keys]:
            mapping = registry.hf_to_megatron_lookup(key)
            assert mapping is not None, key
            assert mapping.megatron_param == key

    def test_mapping_registry_covers_every_released_lightning_indexer_key(self):
        registry = MiniMaxM3Bridge().mapping_registry()
        suffixes = {
            "index_q_proj": "q_proj",
            "index_k_proj": "k_proj",
            "index_q_norm": "q_norm",
            "index_k_norm": "k_norm",
        }
        hf_keys = []

        for layer_idx in range(3, 60):
            for hf_suffix, megatron_suffix in suffixes.items():
                hf_key = f"language_model.model.layers.{layer_idx}.self_attn.{hf_suffix}.weight"
                megatron_key = f"lightning_indexers.{layer_idx}.{megatron_suffix}.weight"
                hf_keys.append(hf_key)

                hf_mapping = registry.hf_to_megatron_lookup(hf_key)
                assert hf_mapping is not None, hf_key
                assert hf_mapping.megatron_param == megatron_key

                megatron_mapping = registry.megatron_to_hf_lookup(megatron_key)
                assert megatron_mapping is not None, megatron_key
                assert megatron_mapping.hf_param == hf_key

        assert len(hf_keys) == 228

    def test_lightning_indexer_mapping_round_trip_is_self_contained(self):
        hf_key = "language_model.model.layers.3.self_attn.index_q_proj.weight"
        mapping = MiniMaxM3Bridge().mapping_registry().hf_to_megatron_lookup(hf_key)
        indexer = MiniMaxM3LightningIndexerState(
            SimpleNamespace(
                hidden_size=16, index_n_heads=2, index_head_dim=4, params_dtype=torch.bfloat16
            )
        )
        source_weight = torch.randn(8, 16, dtype=torch.bfloat16)

        converted_weight = mapping.hf_to_megatron(source_weight, indexer.q_proj)
        with torch.no_grad():
            indexer.q_proj.weight.copy_(converted_weight)
        exported = mapping.megatron_to_hf(indexer.q_proj.weight, indexer.q_proj)

        assert set(exported) == {hf_key}
        torch.testing.assert_close(exported[hf_key], source_weight, rtol=0, atol=0)

    def test_megatron_to_hf_config_preserves_nested_vlm_contract(self, mock_pretrained):
        bridge = MiniMaxM3Bridge()
        model_config = bridge.hf_config_to_model_config(mock_pretrained.config)
        config = MiniMaxM3Bridge.megatron_to_hf_config(model_config)

        assert config["architectures"] == ["MiniMaxM3SparseForConditionalGeneration"]
        assert config["model_type"] == "minimax_m3_vl"
        assert config["image_token_index"] == 200025
        assert config["video_token_index"] == 200026
        assert config["projector_hidden_size"] == 64
        assert config["vision_config"]["hidden_size"] == 32
        assert config["vision_config"]["spatial_merge_size"] == 2
        assert config["vision_config"]["temporal_patch_size"] == 2
        assert config["text_config"]["hidden_size"] == 64
        assert config["text_config"]["intermediate_size"] == 32
        assert config["text_config"]["dense_intermediate_size"] == 128
        assert config["text_config"]["moe_layer_freq"] == [0, 1, 1, 1]
        assert config["text_config"]["mlp_layer_types"] == ["dense", "sparse", "sparse", "sparse"]
        assert config["text_config"]["rope_parameters"]["rope_theta"] == 5000000.0
        assert config["text_config"]["rope_parameters"]["partial_rotary_factor"] == 0.5
        assert config["text_config"]["index_n_heads"] == 2
        assert config["text_config"]["index_head_dim"] == 8
        assert config["text_config"]["layer_types"] == [
            "full_attention",
            "minimax_m3_sparse",
            "minimax_m3_sparse",
            "minimax_m3_sparse",
        ]
        assert config["text_config"]["sparse_attention_config"]["sparse_attention_freq"] == [
            0,
            1,
            1,
            1,
        ]
        assert config["text_config"]["sparse_attention_config"]["sparse_disable_index_value"] == [
            0,
            1,
            1,
            1,
        ]
        assert config["tie_word_embeddings"] is False

    def test_megatron_to_hf_config_refreshes_standard_fields_without_generic_aliases(
        self, mock_pretrained
    ):
        bridge = MiniMaxM3Bridge()
        model_config = bridge.hf_config_to_model_config(mock_pretrained.config)
        model_config.hidden_size = 96
        model_config.num_moe_experts = 16
        model_config.hf_config_dict["text_config"]["max_position_embeddings"] = 1_048_576
        model_config.hf_config_dict["text_config"].pop("torch_dtype")

        config = MiniMaxM3Bridge.megatron_to_hf_config(model_config)
        text_config = config["text_config"]

        assert text_config["hidden_size"] == 96
        assert text_config["num_local_experts"] == 16
        assert text_config["architectures"] == ["MiniMaxM3SparseForCausalLM"]
        assert text_config["hidden_act"] == "swigluoai"
        assert text_config["max_position_embeddings"] == 1_048_576
        assert text_config["num_nextn_predict_layers"] == 1
        assert "model_type" not in text_config
        assert "torch_dtype" not in text_config
        assert "num_experts" not in text_config
        assert "n_routed_experts" not in text_config
        assert "moe_intermediate_size" not in text_config
        assert config["torch_dtype"] == "bfloat16"
