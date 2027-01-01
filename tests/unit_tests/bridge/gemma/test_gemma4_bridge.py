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

# Adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/98c67c6336235e790d7cd3c5b48b58f8b57baf32/tests/unit_tests/models/gemma/test_gemma4_bridge.py
# Source license: Apache-2.0.

"""Unit tests for Gemma4Bridge (CausalLM text-only)."""

from collections import Counter
from unittest.mock import Mock

import pytest
import torch
from transformers import Gemma4TextConfig

from megatron.bridge.conversion.mapping_registry import MegatronMappingRegistry
from megatron.bridge.conversion.model_bridge import MegatronModelBridge
from megatron.bridge.hf_pretrained.causal_lm import PreTrainedCausalLM
from megatron.bridge.models.gemma.gemma4_bridge import (
    Gemma4Bridge,
    _Gemma4QKVMapping,
    _infer_attn_pattern,
)
from megatron.bridge.models.gemma.gemma4_config import Gemma4DenseModelConfig, Gemma4ModelConfig
from megatron.bridge.models.gemma.modules import _is_local_attn_layer
from tests.unit_tests.test_utilities import Utils

# ===========================================================================
# Fixtures
# ===========================================================================


@pytest.fixture
def mock_hf_config_moe():
    """Flat Gemma4 CausalLM config (MoE: 26B-A4B)."""
    cfg = Mock(spec=[])
    cfg.num_hidden_layers = 62
    cfg.hidden_size = 2816
    cfg.intermediate_size = 2112
    cfg.moe_intermediate_size = 704
    cfg.num_attention_heads = 8
    cfg.num_key_value_heads = 4
    cfg.head_dim = 256
    cfg.global_head_dim = 512
    cfg.num_global_key_value_heads = 2
    cfg.attention_k_eq_v = True
    cfg.initializer_range = 0.02
    cfg.rms_norm_eps = 1e-6
    cfg.vocab_size = 262144
    cfg.max_position_embeddings = 131072
    cfg.sliding_window = 1024
    cfg.rope_theta = 1000000.0
    cfg.rope_local_base_freq = 10000.0
    cfg.rope_parameters = {"full_attention": {"partial_rotary_factor": 0.25}}
    cfg.query_pre_attn_scalar = 1.0
    cfg.hidden_act = "gelu_pytorch_tanh"
    cfg.torch_dtype = "bfloat16"
    cfg.enable_moe_block = True
    cfg.num_experts = 128
    cfg.top_k_experts = 8
    cfg.layer_types = (
        ["sliding_attention"] * 5
        + ["full_attention"]
        + ["sliding_attention"] * 5
        + ["full_attention"]
    )
    cfg.final_logit_softcapping = 30.0
    return cfg


@pytest.fixture
def mock_hf_config_dense():
    """Flat Gemma4 CausalLM config (Dense: enable_moe_block=False)."""
    cfg = Mock(spec=[])
    cfg.num_hidden_layers = 62
    cfg.hidden_size = 2816
    cfg.intermediate_size = 2112
    cfg.moe_intermediate_size = 1408
    cfg.num_attention_heads = 8
    cfg.num_key_value_heads = 4
    cfg.head_dim = 256
    cfg.global_head_dim = 512
    cfg.num_global_key_value_heads = 2
    cfg.attention_k_eq_v = True
    cfg.initializer_range = 0.02
    cfg.rms_norm_eps = 1e-6
    cfg.vocab_size = 262144
    cfg.max_position_embeddings = 131072
    cfg.sliding_window = 1024
    cfg.rope_theta = 1000000.0
    cfg.rope_local_base_freq = 10000.0
    cfg.rope_parameters = {"full_attention": {"partial_rotary_factor": 0.25}}
    cfg.query_pre_attn_scalar = 1.0
    cfg.hidden_act = "gelu_pytorch_tanh"
    cfg.torch_dtype = "bfloat16"
    cfg.enable_moe_block = False
    cfg.use_double_wide_mlp = True
    cfg.num_kv_shared_layers = 20
    cfg.num_experts = 256
    cfg.top_k_experts = 16
    cfg.layer_types = (
        ["sliding_attention"] * 5
        + ["full_attention"]
        + ["sliding_attention"] * 5
        + ["full_attention"]
    )
    cfg.final_logit_softcapping = 30.0
    return cfg


@pytest.fixture
def mock_pretrained_moe(mock_hf_config_moe):
    p = Mock(spec=PreTrainedCausalLM)
    p.config = mock_hf_config_moe
    return p


@pytest.fixture
def mock_pretrained_dense(mock_hf_config_dense):
    p = Mock(spec=PreTrainedCausalLM)
    p.config = mock_hf_config_dense
    return p


@pytest.fixture
def bridge():
    return Gemma4Bridge()


def _model_config(bridge, hf_config, **overrides):
    """Build the Gemma 4 builder config for ``hf_config`` and override existing fields."""
    config = bridge.hf_config_to_model_config(hf_config)
    for name, value in overrides.items():
        if not hasattr(config, name):
            raise ValueError(f"{type(config).__name__} has no field {name!r}")
        setattr(config, name, value)
    return config


# ===========================================================================
# Registration
# ===========================================================================


class TestGemma4BridgeRegistration:
    def test_is_subclass_of_model_bridge(self):
        assert issubclass(Gemma4Bridge, MegatronModelBridge)


# ===========================================================================
# hf_config_to_model_config — MoE path
# ===========================================================================


class TestGemma4BridgeModelConfigMoE:
    def test_returns_moe_config(self, bridge, mock_pretrained_moe):
        assert isinstance(
            bridge.hf_config_to_model_config(mock_pretrained_moe.config), Gemma4ModelConfig
        )

    def test_basic_transformer_config(self, bridge, mock_pretrained_moe):
        p = bridge.hf_config_to_model_config(mock_pretrained_moe.config)
        assert p.num_layers == 62
        assert p.hidden_size == 2816
        assert p.num_attention_heads == 8
        assert p.num_query_groups == 4
        assert p.kv_channels == 256
        assert p.vocab_size == 262144
        assert p.seq_length == 131072
        assert p.init_method_std == 0.02
        assert p.layernorm_epsilon == 1e-6

    def test_moe_config(self, bridge, mock_pretrained_moe):
        p = bridge.hf_config_to_model_config(mock_pretrained_moe.config)
        assert p.num_moe_experts == 128
        assert p.moe_router_topk == 8
        assert p.moe_ffn_hidden_size == 704
        assert p.moe_shared_expert_intermediate_size == 2112
        assert p.moe_layer_freq == 1
        assert p.moe_shared_expert_overlap is False
        assert p.moe_shared_expert_gate is False

    def test_window_size(self, bridge, mock_pretrained_moe):
        assert bridge.hf_config_to_model_config(mock_pretrained_moe.config).window_size == 1024

    def test_rotary_base_tuple(self, bridge, mock_pretrained_moe):
        rb = bridge.hf_config_to_model_config(mock_pretrained_moe.config).rotary_base
        assert isinstance(rb, tuple) and len(rb) == 2
        assert rb[0] == 10000.0
        assert rb[1] == 1000000.0

    def test_softmax_scale_is_one(self, bridge, mock_pretrained_moe):
        assert bridge.hf_config_to_model_config(mock_pretrained_moe.config).softmax_scale == 1.0

    def test_qk_layernorm_enabled(self, bridge, mock_pretrained_moe):
        assert bridge.hf_config_to_model_config(mock_pretrained_moe.config).qk_layernorm is True

    def test_global_attention_config(self, bridge, mock_pretrained_moe):
        p = bridge.hf_config_to_model_config(mock_pretrained_moe.config)
        assert p.global_head_dim == 512
        assert p.num_global_key_value_heads == 2
        assert p.global_rotary_percent == 0.25
        assert p.attention_k_eq_v is True

    def test_interleaved_attn_pattern(self, bridge, mock_pretrained_moe):
        assert bridge.hf_config_to_model_config(
            mock_pretrained_moe.config
        ).interleaved_attn_pattern == (5, 1)

    def test_runtime_preserves_consecutive_full_attention_layers(self, bridge, mock_pretrained_moe):
        layer_types = ["sliding_attention"] * 3 + ["full_attention"] * 2
        mock_pretrained_moe.config.num_hidden_layers = len(layer_types)
        mock_pretrained_moe.config.layer_types = layer_types

        provider = bridge.hf_config_to_model_config(mock_pretrained_moe.config)
        runtime_layer_types = [
            (
                "sliding_attention"
                if _is_local_attn_layer(layer_number, provider.interleaved_attn_pattern)
                else "full_attention"
            )
            for layer_number in range(1, provider.num_layers + 1)
        ]

        assert runtime_layer_types == layer_types

    def test_runtime_preserves_nonperiodic_attention_schedule(self, bridge):
        layer_types = ["full_attention", "sliding_attention", "full_attention"]
        hf_config = Gemma4TextConfig(
            num_hidden_layers=len(layer_types),
            enable_moe_block=True,
            num_experts=2,
            top_k_experts=1,
            moe_intermediate_size=4,
            layer_types=layer_types,
        )
        pretrained = Mock(spec=PreTrainedCausalLM)
        pretrained.config = hf_config

        provider = bridge.hf_config_to_model_config(pretrained.config)
        assert provider.kv_channels == 256
        assert provider.global_head_dim == 512
        assert provider.num_query_groups == hf_config.per_layer_config[1].num_key_value_heads
        assert (
            provider.num_global_key_value_heads == hf_config.per_layer_config[0].num_key_value_heads
        )
        runtime_layer_types = [
            (
                "sliding_attention"
                if _is_local_attn_layer(layer_number, provider.interleaved_attn_pattern)
                else "full_attention"
            )
            for layer_number in range(1, provider.num_layers + 1)
        ]

        assert runtime_layer_types == layer_types

    def test_logit_softcapping(self, bridge, mock_pretrained_moe):
        assert (
            bridge.hf_config_to_model_config(mock_pretrained_moe.config).final_logit_softcapping
            == 30.0
        )

    def test_dtype_is_bf16(self, bridge, mock_pretrained_moe):
        p = bridge.hf_config_to_model_config(mock_pretrained_moe.config)
        assert p.bf16 is True
        assert p.params_dtype == torch.bfloat16

    def test_different_hidden_sizes(self, bridge, mock_pretrained_moe):
        for hs in [2048, 2816, 4096]:
            mock_pretrained_moe.config.hidden_size = hs
            assert bridge.hf_config_to_model_config(mock_pretrained_moe.config).hidden_size == hs

    def test_different_layer_counts(self, bridge, mock_pretrained_moe):
        for nl in [32, 46, 62]:
            mock_pretrained_moe.config.num_hidden_layers = nl
            assert bridge.hf_config_to_model_config(mock_pretrained_moe.config).num_layers == nl

    def test_vocab_size_variants(self, bridge, mock_pretrained_moe):
        for vs in [256000, 262144, 300000]:
            mock_pretrained_moe.config.vocab_size = vs
            assert bridge.hf_config_to_model_config(mock_pretrained_moe.config).vocab_size == vs


# ===========================================================================
# hf_config_to_model_config — Dense path
# ===========================================================================


class TestGemma4BridgeModelConfigDense:
    def test_returns_dense_config(self, bridge, mock_pretrained_dense):
        assert isinstance(
            bridge.hf_config_to_model_config(mock_pretrained_dense.config), Gemma4DenseModelConfig
        )

    def test_basic_config_preserved(self, bridge, mock_pretrained_dense):
        p = bridge.hf_config_to_model_config(mock_pretrained_dense.config)
        assert p.num_layers == 62
        assert p.hidden_size == 2816
        assert p.num_attention_heads == 8
        assert p.num_query_groups == 4
        assert p.vocab_size == 262144
        assert p.num_moe_experts is None

    def test_does_not_return_moe_config(self, bridge, mock_pretrained_dense):
        assert not isinstance(
            bridge.hf_config_to_model_config(mock_pretrained_dense.config), Gemma4ModelConfig
        )

    def test_logit_softcapping(self, bridge, mock_pretrained_dense):
        """Dense configs must preserve HF's final-logit softcap configuration."""
        assert (
            bridge.hf_config_to_model_config(mock_pretrained_dense.config).final_logit_softcapping
            == 30.0
        )

    def test_missing_logit_softcapping_disables_it(self, bridge, mock_pretrained_dense):
        del mock_pretrained_dense.config.final_logit_softcapping
        assert (
            bridge.hf_config_to_model_config(mock_pretrained_dense.config).final_logit_softcapping
            is None
        )


@pytest.mark.parametrize("hf_config_fixture", ["mock_hf_config_dense", "mock_hf_config_moe"])
def test_megatron_to_hf_config_preserves_final_logit_softcapping(
    bridge, hf_config_fixture, request
):
    config = _model_config(
        bridge, request.getfixturevalue(hf_config_fixture), final_logit_softcapping=17.0
    )
    assert Gemma4Bridge.megatron_to_hf_config(config)["final_logit_softcapping"] == 17.0


class TestGemma4DenseArchitectureConfig:
    def test_double_wide_mlp_config(self, bridge, mock_pretrained_dense):
        """E2B shared-KV layers require twice the base FFN width."""
        provider = bridge.hf_config_to_model_config(mock_pretrained_dense.config)

        assert provider.use_double_wide_mlp is True
        assert provider.num_kv_shared_layers == 20

    def test_dense_attention_config(self, bridge, mock_pretrained_dense):
        provider = bridge.hf_config_to_model_config(mock_pretrained_dense.config)

        assert provider.window_size == (1023, 0)
        assert provider.attention_k_eq_v is True


class TestGemma4BridgeConfigExport:
    def test_dense_architecture_fields(self, bridge, mock_hf_config_dense):
        provider = _model_config(
            bridge,
            mock_hf_config_dense,
            window_size=(1023, 0),
            attention_k_eq_v=True,
            num_kv_shared_layers=20,
            use_double_wide_mlp=True,
        )

        config = Gemma4Bridge.megatron_to_hf_config(provider)

        assert config["enable_moe_block"] is False
        assert config["sliding_window"] == 1024
        assert config["attention_k_eq_v"] is True
        assert config["dtype"] == "bfloat16"
        assert config["global_head_dim"] == provider.global_kv_channels
        assert config["layer_types"][:6] == ["sliding_attention"] * 5 + ["full_attention"]
        assert config["num_global_key_value_heads"] == provider.num_global_query_groups
        assert config["num_kv_shared_layers"] == 20
        assert config["rope_parameters"]["full_attention"]["partial_rotary_factor"] == 0.25
        assert config["use_double_wide_mlp"] is True

    def test_dense_architecture_fields_after_checkpoint_config_reload(
        self, bridge, mock_hf_config_dense
    ):
        """Checkpoint YAML reloads MCore's window tuple as a list."""
        # The fixture lists 12 layer types; match the layer count so the exported config validates.
        provider = _model_config(bridge, mock_hf_config_dense, window_size=[511, 0], num_layers=12)

        config = Gemma4Bridge.megatron_to_hf_config(provider)

        assert config["sliding_window"] == 512
        Gemma4TextConfig(**config)

    def test_moe_architecture_fields(self, bridge, mock_hf_config_moe):
        provider = _model_config(
            bridge,
            mock_hf_config_moe,
            attention_k_eq_v=True,
            num_layers=6,
            num_moe_experts=128,
            moe_router_topk=8,
            moe_ffn_hidden_size=704,
            moe_shared_expert_intermediate_size=2112,
        )

        config = Gemma4Bridge.megatron_to_hf_config(provider)

        assert config["enable_moe_block"] is True
        assert config["attention_k_eq_v"] is True
        assert config["dtype"] == "bfloat16"
        assert config["layer_types"][:6] == ["sliding_attention"] * 5 + ["full_attention"]
        assert config["num_global_key_value_heads"] == provider.num_global_key_value_heads
        assert config["num_experts"] == 128
        assert config["top_k_experts"] == 8
        assert config["moe_intermediate_size"] == 704
        assert config["intermediate_size"] == 2112

    def test_moe_architecture_fields_after_checkpoint_config_reload(
        self, bridge, mock_hf_config_moe
    ):
        """Checkpoint YAML reloads the interleaved attention tuple as a list."""
        provider = _model_config(
            bridge,
            mock_hf_config_moe,
            interleaved_attn_pattern=[5, 1],
            num_layers=30,
            vocab_size=262_144,
        )

        config = Gemma4Bridge.megatron_to_hf_config(provider)

        assert len(config["layer_types"]) == provider.num_layers
        assert config["layer_types"][:6] == ["sliding_attention"] * 5 + ["full_attention"]
        Gemma4TextConfig(**config)

    def test_moe_rope_fields_after_checkpoint_config_reload(self, bridge, mock_hf_config_moe):
        """Checkpoint YAML reloads the dual rotary-base tuple as a list."""
        provider = _model_config(
            bridge, mock_hf_config_moe, rotary_base=[10_000, 1_000_000], vocab_size=262_144
        )

        config = Gemma4Bridge.megatron_to_hf_config(provider)

        rope_parameters = config["rope_parameters"]
        assert rope_parameters["sliding_attention"]["rope_theta"] == 10_000
        assert rope_parameters["full_attention"]["rope_theta"] == 1_000_000
        Gemma4TextConfig(**config)


# ===========================================================================
# _infer_attn_pattern helper
# ===========================================================================


class TestInferAttnPattern:
    def test_5_sliding_1_global(self):
        lt = (
            ["sliding_attention"] * 5
            + ["full_attention"]
            + ["sliding_attention"] * 5
            + ["full_attention"]
        )
        assert _infer_attn_pattern(lt) == (5, 1)

    def test_all_sliding(self):
        assert _infer_attn_pattern(["sliding_attention"] * 8) == (8, 0)

    def test_single_sliding_then_global(self):
        assert _infer_attn_pattern(
            ["sliding_attention", "full_attention", "sliding_attention"]
        ) == (1, 1)

    def test_consecutive_global_layers(self):
        lt = ["sliding_attention"] * 3 + ["full_attention", "full_attention"]
        assert _infer_attn_pattern(lt) == (3, 2)

    def test_global_at_start(self):
        layer_types = ["full_attention"] + ["sliding_attention"] * 5
        assert _infer_attn_pattern(layer_types) == layer_types


# ===========================================================================
# maybe_modify_loaded_hf_weight
# ===========================================================================


class TestMaybeModifyLoadedHFWeight:
    def _make_sd(self, layer_idx=0, hidden=8, num_experts=4):
        p = f"model.layers.{layer_idx}"
        return {
            f"{p}.self_attn.q_proj.weight": torch.randn(hidden, hidden),
            f"{p}.self_attn.k_proj.weight": torch.randn(hidden // 2, hidden),
            f"{p}.router.proj.weight": torch.randn(num_experts, hidden),
            f"{p}.router.scale": torch.ones(hidden),
            f"{p}.pre_feedforward_layernorm_2.weight": torch.ones(hidden) * 2.0,
            f"{p}.mlp.gate_proj.weight": torch.randn(16, hidden),
            f"{p}.mlp.up_proj.weight": torch.randn(16, hidden),
            f"{p}.pre_feedforward_layernorm.weight": torch.ones(hidden) * 3.0,
        }

    def test_kv_synthesis_when_both_absent(self, bridge):
        sd = self._make_sd()
        hf_param = {
            "q": "model.layers.0.self_attn.q_proj.weight",
            "k": "model.layers.0.self_attn.k_proj.weight",
            "v": "model.layers.0.self_attn.v_proj.weight",
        }
        result = bridge.maybe_modify_loaded_hf_weight(hf_param, sd)
        assert isinstance(result, dict)
        torch.testing.assert_close(result["v"], result["k"])

    def test_shared_kv_layer_without_k_norm_loads_a_unit_norm(self, bridge, mock_hf_config_dense):
        # Layers 42-61 share KV in the 62-layer fixture.
        bridge.hf_config = mock_hf_config_dense
        q_norm = torch.randn(256, dtype=torch.bfloat16)
        sd = {"model.layers.42.self_attn.q_norm.weight": q_norm}

        result = bridge.maybe_modify_loaded_hf_weight("model.layers.42.self_attn.k_norm.weight", sd)

        assert result.dtype == torch.bfloat16
        torch.testing.assert_close(result, torch.ones_like(q_norm), rtol=0, atol=0)

    def test_shared_kv_layer_keeps_a_saved_k_norm(self, bridge, mock_hf_config_dense):
        bridge.hf_config = mock_hf_config_dense
        k_norm = torch.randn(256)
        sd = {"model.layers.42.self_attn.k_norm.weight": k_norm}

        result = bridge.maybe_modify_loaded_hf_weight("model.layers.42.self_attn.k_norm.weight", sd)

        torch.testing.assert_close(result, k_norm, rtol=0, atol=0)

    def test_unshared_layer_without_k_norm_raises(self, bridge, mock_hf_config_dense):
        bridge.hf_config = mock_hf_config_dense
        sd = {"model.layers.41.self_attn.q_norm.weight": torch.ones(256)}

        with pytest.raises(ValueError, match="only shared-KV layers may omit"):
            bridge.maybe_modify_loaded_hf_weight("model.layers.41.self_attn.k_norm.weight", sd)

    def test_kv_synthesis_uses_dense_config_head_metadata(self, bridge, mock_pretrained_dense):
        bridge.hf_config_to_model_config(mock_pretrained_dense.config)
        q_weight = torch.randn(16, 8)
        sd = {"model.layers.0.self_attn.q_proj.weight": q_weight}
        hf_param = {
            "q": "model.layers.0.self_attn.q_proj.weight",
            "k": "model.layers.0.self_attn.k_proj.weight",
            "v": "model.layers.0.self_attn.v_proj.weight",
        }

        result = bridge.maybe_modify_loaded_hf_weight(hf_param, sd)

        # q_weight has 8 query heads and global K/V uses 2 heads in the fixture.
        assert result["k"].shape == (4, 8)
        assert result["v"].shape == (4, 8)

    def test_kv_synthesis_uses_hf_config_without_model_config(self, bridge, mock_hf_config_dense):
        bridge.hf_config = mock_hf_config_dense
        mock_hf_config_dense.num_attention_heads = 6
        mock_hf_config_dense.num_key_value_heads = 5
        mock_hf_config_dense.num_global_key_value_heads = 3
        mock_hf_config_dense.layer_types = ["full_attention"]
        q_weight = torch.randn(24, 8)
        sd = {"model.layers.0.self_attn.q_proj.weight": q_weight}
        hf_param = {
            "q": "model.layers.0.self_attn.q_proj.weight",
            "k": "model.layers.0.self_attn.k_proj.weight",
            "v": "model.layers.0.self_attn.v_proj.weight",
        }

        result = bridge.maybe_modify_loaded_hf_weight(hf_param, sd)

        assert result["k"].shape == (12, 8)
        assert result["v"].shape == (12, 8)

    def test_kv_synthesis_uses_local_head_count_when_global_count_is_none(self, bridge):
        bridge.hf_config = Gemma4TextConfig(
            hidden_size=8,
            intermediate_size=16,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=1,
            head_dim=2,
            global_head_dim=4,
            num_global_key_value_heads=None,
            num_kv_shared_layers=1,
            layer_types=["sliding_attention", "full_attention"],
        )
        q_weight = torch.randn(16, 8)
        q_name = "model.layers.1.self_attn.q_proj.weight"
        hf_param = {
            "q": q_name,
            "k": "model.layers.1.self_attn.k_proj.weight",
            "v": "model.layers.1.self_attn.v_proj.weight",
        }

        result = bridge.maybe_modify_loaded_hf_weight(hf_param, {q_name: q_weight})

        assert result["k"].shape == (4, 8)
        assert result["v"].shape == (4, 8)
        assert torch.count_nonzero(result["k"]) == 0
        assert torch.count_nonzero(result["v"]) == 0

    def test_kv_passthrough_when_v_present(self, bridge):
        sd = self._make_sd()
        sd["model.layers.0.self_attn.v_proj.weight"] = torch.randn(4, 8)
        hf_param = {
            "q": "model.layers.0.self_attn.q_proj.weight",
            "k": "model.layers.0.self_attn.k_proj.weight",
            "v": "model.layers.0.self_attn.v_proj.weight",
        }
        result = bridge.maybe_modify_loaded_hf_weight(hf_param, sd)
        assert result is not None

    def test_router_weight_passthrough(self, bridge):
        sd = self._make_sd(hidden=8)
        hf_param = "model.layers.0.router.proj.weight"

        result = bridge.maybe_modify_loaded_hf_weight(hf_param, sd)

        torch.testing.assert_close(result, sd[hf_param], rtol=0, atol=0)

    def test_router_fusion_missing_keys_passthrough(self, bridge):
        sd = {"model.layers.0.router.proj.weight": torch.randn(4, 8)}
        result = bridge.maybe_modify_loaded_hf_weight("model.layers.0.router.proj.weight", sd)
        torch.testing.assert_close(result, sd["model.layers.0.router.proj.weight"])

    def test_shared_expert_weights_passthrough(self, bridge):
        sd = self._make_sd(hidden=8)
        hf_param = {
            "gate": "model.layers.0.mlp.gate_proj.weight",
            "up": "model.layers.0.mlp.up_proj.weight",
        }

        result = bridge.maybe_modify_loaded_hf_weight(hf_param, sd)

        torch.testing.assert_close(result["gate"], sd[hf_param["gate"]], rtol=0, atol=0)
        torch.testing.assert_close(result["up"], sd[hf_param["up"]], rtol=0, atol=0)

    def test_shared_expert_fusion_missing_keys_passthrough(self, bridge):
        sd = {
            "model.layers.0.mlp.gate_proj.weight": torch.randn(4, 8),
            "model.layers.0.mlp.up_proj.weight": torch.randn(4, 8),
        }
        hf_param = {
            "gate": "model.layers.0.mlp.gate_proj.weight",
            "up": "model.layers.0.mlp.up_proj.weight",
        }
        result = bridge.maybe_modify_loaded_hf_weight(hf_param, sd)
        torch.testing.assert_close(result["gate"], sd["model.layers.0.mlp.gate_proj.weight"])


# ===========================================================================
# maybe_modify_converted_hf_weight
# ===========================================================================


class TestMaybeModifyConvertedHFWeight:
    def _make_ref_sd(self, layer_idx=0, hidden=8, num_experts=4):
        p = f"model.layers.{layer_idx}"
        return {
            f"{p}.router.proj.weight": torch.randn(num_experts, hidden),
            f"{p}.router.scale": torch.ones(hidden),
            f"{p}.pre_feedforward_layernorm_2.weight": torch.ones(hidden) * 2.0,
            f"{p}.mlp.gate_proj.weight": torch.randn(16, hidden),
            f"{p}.mlp.up_proj.weight": torch.randn(16, hidden),
            f"{p}.pre_feedforward_layernorm.weight": torch.ones(hidden) * 3.0,
        }

    def test_drops_keys_absent_from_hf_sd(self, bridge):
        hf_sd = {"model.layers.0.self_attn.q_proj.weight": torch.randn(8, 8)}
        converted = {
            "model.layers.0.self_attn.q_proj.weight": torch.randn(8, 8),
            "model.layers.0.self_attn.v_proj.weight": torch.randn(4, 8),
        }
        result = bridge.maybe_modify_converted_hf_weight(None, converted, hf_sd)
        assert "model.layers.0.self_attn.v_proj.weight" not in result
        assert "model.layers.0.self_attn.q_proj.weight" in result

    def test_router_weight_export_passthrough(self, bridge):
        ref_sd = self._make_ref_sd(hidden=8)
        converted = {"model.layers.0.router.proj.weight": torch.randn(4, 8)}

        result = bridge.maybe_modify_converted_hf_weight(None, converted, ref_sd)

        torch.testing.assert_close(
            result["model.layers.0.router.proj.weight"],
            converted["model.layers.0.router.proj.weight"],
            rtol=0,
            atol=0,
        )

    def test_shared_expert_weight_export_passthrough(self, bridge):
        ref_sd = self._make_ref_sd(hidden=8)
        converted = {"model.layers.0.mlp.gate_proj.weight": torch.randn(16, 8)}

        result = bridge.maybe_modify_converted_hf_weight(None, converted, ref_sd)

        torch.testing.assert_close(
            result["model.layers.0.mlp.gate_proj.weight"],
            converted["model.layers.0.mlp.gate_proj.weight"],
            rtol=0,
            atol=0,
        )

    def test_config_only_export_drops_tied_global_v_proj(self, bridge, mock_hf_config_moe):
        bridge.hf_config = mock_hf_config_moe
        converted = {
            "model.layers.4.self_attn.v_proj.weight": torch.randn(4, 8),
            "model.layers.5.self_attn.q_proj.weight": torch.randn(8, 8),
            "model.layers.5.self_attn.k_proj.weight": torch.randn(4, 8),
            "model.layers.5.self_attn.v_proj.weight": torch.randn(4, 8),
        }

        result = bridge.maybe_modify_converted_hf_weight(None, converted, {})

        assert set(result) == {
            "model.layers.4.self_attn.v_proj.weight",
            "model.layers.5.self_attn.q_proj.weight",
            "model.layers.5.self_attn.k_proj.weight",
        }

    def test_config_only_export_drops_shared_kv_projections(self, bridge, mock_hf_config_dense):
        bridge.hf_config = mock_hf_config_dense
        converted = {
            "model.layers.41.self_attn.k_proj.weight": torch.randn(4, 8),
            "model.layers.41.self_attn.v_proj.weight": torch.randn(4, 8),
            "model.layers.42.self_attn.q_proj.weight": torch.randn(8, 8),
            "model.layers.42.self_attn.k_proj.weight": torch.randn(4, 8),
            "model.layers.42.self_attn.v_proj.weight": torch.randn(4, 8),
        }

        result = bridge.maybe_modify_converted_hf_weight(None, converted, None)

        assert set(result) == {
            "model.layers.41.self_attn.k_proj.weight",
            "model.layers.41.self_attn.v_proj.weight",
            "model.layers.42.self_attn.q_proj.weight",
        }

    def test_config_only_export_drops_shared_kv_k_norm(self, bridge, mock_hf_config_dense):
        bridge.hf_config = mock_hf_config_dense
        converted = {
            "model.layers.41.self_attn.k_norm.weight": torch.ones(256),
            "model.layers.42.self_attn.q_norm.weight": torch.ones(256),
            "model.layers.42.self_attn.k_norm.weight": torch.ones(256),
        }

        result = bridge.maybe_modify_converted_hf_weight(None, converted, None)

        assert set(result) == {
            "model.layers.41.self_attn.k_norm.weight",
            "model.layers.42.self_attn.q_norm.weight",
        }

    def test_export_keeps_a_shared_kv_k_norm_the_source_stores(self, bridge, mock_hf_config_dense):
        bridge.hf_config = mock_hf_config_dense
        converted = {
            "model.layers.42.self_attn.q_norm.weight": torch.ones(256),
            "model.layers.42.self_attn.k_norm.weight": torch.ones(256),
        }
        source = {name: torch.zeros(256) for name in converted}

        result = bridge.maybe_modify_converted_hf_weight(None, converted, source)

        assert set(result) == set(converted)

    def test_empty_hf_state_dict_passthrough(self, bridge):
        converted = {"some.weight": torch.randn(4, 4)}
        result = bridge.maybe_modify_converted_hf_weight(None, converted, {})
        assert result is converted

    def test_none_hf_state_dict_passthrough(self, bridge):
        converted = {"some.weight": torch.randn(4, 4)}
        result = bridge.maybe_modify_converted_hf_weight(None, converted, None)
        assert result is converted


# ===========================================================================
# mapping_registry
# ===========================================================================


class TestGemma4BridgeMappingRegistry:
    def _collect_names(self, registry):
        names = []
        for m in registry.mappings:
            if hasattr(m, "megatron_param"):
                names.append(str(m.megatron_param))
            hf = getattr(m, "hf_param", None)
            if isinstance(hf, dict):
                names.extend(str(v) for v in hf.values())
            elif isinstance(hf, str):
                names.append(hf)
        return names

    def _collect_hf_targets(self, registry):
        targets = []
        for m in registry.mappings:
            hf = getattr(m, "hf_param", None)
            if isinstance(hf, dict):
                targets.extend(str(v) for v in hf.values())
            elif isinstance(hf, str):
                targets.append(hf)
        return targets

    def test_returns_registry(self, bridge):
        assert isinstance(bridge.mapping_registry(), MegatronMappingRegistry)

    def test_has_mappings(self, bridge):
        assert len(bridge.mapping_registry().mappings) > 0

    def test_has_embeddings_mapping(self, bridge):
        names = self._collect_names(bridge.mapping_registry())
        assert any("embed_tokens" in n or "word_embeddings" in n for n in names)

    def test_has_final_norm_mapping(self, bridge):
        names = self._collect_names(bridge.mapping_registry())
        assert any("norm" in n for n in names)

    def test_dense_k_norm_mapping_tolerates_shared_kv_layers_without_it(
        self, bridge, mock_hf_config_dense
    ):
        bridge.hf_config = mock_hf_config_dense

        mapping = bridge.mapping_registry().megatron_to_hf_lookup(
            "decoder.layers.42.self_attention.k_layernorm.weight"
        )

        assert mapping.hf_param == "model.layers.42.self_attn.k_norm.weight"
        assert mapping.allow_hf_name_mismatch is True

    def test_has_qkv_mapping(self, bridge):
        names = self._collect_names(bridge.mapping_registry())
        assert any("linear_qkv" in n for n in names)

    def test_has_router_mapping(self, bridge):
        names = self._collect_names(bridge.mapping_registry())
        assert any("router" in n for n in names)

    def test_has_shared_expert_mapping(self, bridge):
        names = self._collect_names(bridge.mapping_registry())
        assert any("shared_experts" in n for n in names)

    def test_has_direct_pre_shared_expert_norm_mapping(self, bridge):
        names = self._collect_names(bridge.mapping_registry())
        assert "decoder.layers.*.pre_shared_expert_layernorm.weight" in names
        assert "model.layers.*.pre_feedforward_layernorm.weight" in names

    def test_has_post_moe_layernorm(self, bridge):
        names = self._collect_names(bridge.mapping_registry())
        assert any("post_moe_layernorm" in n for n in names)

    def test_selects_dense_registry_from_hf_config_without_model_config(
        self, bridge, mock_hf_config_dense
    ):
        bridge.hf_config = mock_hf_config_dense

        names = self._collect_names(bridge.mapping_registry())

        assert "per_layer_embedding.weight" in names
        assert "decoder.layers.*.mlp.router.weight" not in names

    def test_selects_dense_registry_when_enable_moe_block_missing(self, bridge):
        bridge.hf_config = Mock(spec=[])

        names = self._collect_names(bridge.mapping_registry())

        assert "per_layer_embedding.weight" in names
        assert "decoder.layers.*.mlp.router.weight" not in names

    def test_selects_moe_registry_from_hf_config_without_model_config(
        self, bridge, mock_hf_config_moe
    ):
        bridge.hf_config = mock_hf_config_moe

        names = self._collect_names(bridge.mapping_registry())

        assert "decoder.layers.*.mlp.router.weight" in names
        assert "per_layer_embedding.weight" not in names

    def test_has_layer_scalar_mapping(self, bridge):
        names = self._collect_names(bridge.mapping_registry())
        assert any("layer_scalar" in n for n in names)

    def test_uses_causal_lm_prefix(self, bridge):
        """CausalLM bridge uses model.layers.* (not model.language_model.layers.*)."""
        names = self._collect_names(bridge.mapping_registry())
        hf_layer_names = [n for n in names if "layers" in n]
        assert all("language_model" not in n for n in hf_layer_names)

    def test_moe_registry_has_no_duplicate_non_layernorm_hf_targets(self, bridge):
        targets = self._collect_hf_targets(bridge.mapping_registry())
        duplicates = {
            name: count
            for name, count in Counter(targets).items()
            if count > 1 and "input_layernorm" not in name
        }
        assert duplicates == {}

    def test_moe_registry_does_not_map_plain_mlp_params(self, bridge):
        names = self._collect_names(bridge.mapping_registry())
        assert "decoder.layers.*.mlp.linear_fc1.weight" not in names
        assert "decoder.layers.*.mlp.linear_fc2.weight" not in names


# ===========================================================================
# HF -> Megatron -> HF weight round trip (GPU)
# ===========================================================================

_TEXT_TOY_CONFIG = dict(
    hidden_size=64,
    intermediate_size=128,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=16,
    global_head_dim=32,
    num_global_key_value_heads=1,
    attention_k_eq_v=True,
    vocab_size=512,
    max_position_embeddings=1024,
    rms_norm_eps=1e-6,
    sliding_window=128,
    rope_parameters={
        "full_attention": {
            "rope_theta": 1_000_000.0,
            "partial_rotary_factor": 0.25,
            "rope_type": "proportional",
        },
        "sliding_attention": {"rope_theta": 10_000.0, "rope_type": "default"},
    },
    final_logit_softcapping=30.0,
    hidden_activation="gelu_pytorch_tanh",
    dtype="bfloat16",
)
_TEXT_TOY_VARIANTS = {
    # Dense with per-layer embeddings, like the E2B/E4B checkpoints.
    "dense": dict(
        num_hidden_layers=4,
        layer_types=["sliding_attention", "full_attention"] * 2,
        enable_moe_block=False,
        hidden_size_per_layer_input=8,
        vocab_size_per_layer_input=512,
        num_kv_shared_layers=0,
    ),
    # The same with the last two layers reusing the KV of earlier layers, as in E2B/E4B.
    # Transformers saves those layers without their K/V projections and K norm.
    "dense-shared-kv": dict(
        num_hidden_layers=4,
        layer_types=["sliding_attention", "full_attention"] * 2,
        enable_moe_block=False,
        hidden_size_per_layer_input=8,
        vocab_size_per_layer_input=512,
        num_kv_shared_layers=2,
    ),
    # MoE, like the 26B-A4B checkpoint.
    "moe": dict(
        num_hidden_layers=2,
        layer_types=["sliding_attention", "full_attention"],
        enable_moe_block=True,
        num_experts=4,
        top_k_experts=2,
        moe_intermediate_size=32,
        hidden_size_per_layer_input=0,
    ),
}


def _saved_tensors(path):
    """Load every tensor of a saved Hugging Face checkpoint."""
    from pathlib import Path

    from safetensors.torch import load_file

    tensors = {}
    for shard in sorted(Path(path).glob("*.safetensors")):
        tensors.update(load_file(shard))
    return tensors


def _add_dormant_shared_kv_weights(path, config):
    """Store K/V projections and K norms on the shared-KV layers, as the released E2B/E4B do."""
    from pathlib import Path

    from safetensors.torch import load_file, save_file

    (shard,) = Path(path).glob("*.safetensors")
    tensors = load_file(shard)
    first_shared = config.num_hidden_layers - config.num_kv_shared_layers
    generator = torch.Generator().manual_seed(0)
    for layer in range(first_shared, config.num_hidden_layers):
        source = max(
            index
            for index in range(first_shared)
            if config.layer_types[index] == config.layer_types[layer]
        )
        for name in ("k_proj", "v_proj", "k_norm"):
            reference = tensors.get(f"model.layers.{source}.self_attn.{name}.weight")
            if reference is not None:
                tensors[f"model.layers.{layer}.self_attn.{name}.weight"] = torch.randn(
                    reference.shape, generator=generator
                ).to(reference.dtype)
    save_file(tensors, shard, metadata={"format": "pt"})


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Builds a Megatron model on GPU.")
class TestGemma4WeightRoundTrip:
    """HF -> Megatron -> HF weight round trip through the Gemma 4 builders."""

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    @pytest.mark.parametrize(
        ("variant", "tp", "dormant_shared_kv"),
        [
            ("dense", 1, False),
            ("dense-shared-kv", 1, False),
            ("dense-shared-kv", 1, True),
            ("moe", 1, False),
            ("moe", 2, False),
        ],
        ids=["dense", "dense-shared-kv", "dense-shared-kv-dormant", "moe", "moe-tp2"],
    )
    def test_hf_weights_round_trip_exactly(
        self, tmp_path_dist_ckpt, variant, tp, dormant_shared_kv
    ):
        from transformers import Gemma4ForCausalLM

        from megatron.bridge.models import AutoBridge
        from tests.unit_tests.dist_checkpointing import TempNamedDir

        if Utils.world_size % tp:
            pytest.skip(f"Needs a world size divisible by TP={tp}.")
        Utils.initialize_model_parallel(tp, 1)
        # TP=2 needs every attention type's KV heads to split; the toy's global layers have one.
        overrides = {"num_global_key_value_heads": 2} if tp > 1 else {}
        config = Gemma4TextConfig(
            **{**_TEXT_TOY_CONFIG, **_TEXT_TOY_VARIANTS[variant], **overrides}
        )
        torch.manual_seed(1234)
        hf_model = Gemma4ForCausalLM(config).to(torch.bfloat16)

        # Transformers saves only on rank 0 once torch.distributed is initialized, so every rank
        # reads the checkpoint from one shared directory.
        name = f"gemma4_{variant}{'_dormant' if dormant_shared_kv else ''}_tp{tp}_round_trip"
        with TempNamedDir(tmp_path_dist_ckpt / name) as hf_path:
            if torch.distributed.get_rank() == 0:
                hf_model.save_pretrained(hf_path)
                if dormant_shared_kv:
                    _add_dormant_shared_kv_weights(hf_path, config)
            torch.distributed.barrier()
            expected = _saved_tensors(hf_path)
            bridge = AutoBridge.from_hf_pretrained(hf_path)
            model_config = bridge.get_model_config()
            model_config.transformer.tensor_model_parallel_size = tp
            models = bridge.get_model(model_config, wrap_with_ddp=False)
            exported = {
                name: tensor
                for name, tensor in bridge.export_hf_weights(models, cpu=True, show_progress=False)
            }

        if config.num_kv_shared_layers:
            # The shared layers' K norm is present only when the checkpoint stores it.
            assert ("model.layers.2.self_attn.k_norm.weight" in expected) is dormant_shared_kv
        is_dense = variant.startswith("dense")
        expected_config_class = Gemma4DenseModelConfig if is_dense else Gemma4ModelConfig
        assert type(models[0].model_config) is expected_config_class
        assert set(exported) == set(expected)
        for name, tensor in exported.items():
            assert tensor.dtype == expected[name].dtype, name
            torch.testing.assert_close(tensor, expected[name], rtol=0, atol=0, msg=name)


@pytest.mark.parametrize("layer_types", [["full_attention", "full_attention"], None])
@pytest.mark.parametrize("layout", ["untied", "tied", "shared", "shared_with_dormant_kv"])
def test_gemma4_global_lora_export_and_merge(layout, layer_types):
    from types import SimpleNamespace

    tied = layout == "tied"
    shared = layout.startswith("shared")
    bridge = Gemma4Bridge()
    bridge.hf_config = SimpleNamespace(
        num_hidden_layers=2,
        num_kv_shared_layers=int(shared),
        layer_types=layer_types,
        attention_k_eq_v=tied,
    )
    config = SimpleNamespace(
        num_layers=1,
        num_attention_heads=2,
        num_query_groups=1,
        kv_channels=2,
        num_kv_shared_layers=shared,
        attention_k_eq_v=tied,
    )
    names = {p: f"model.layers.1.self_attn.{p}_proj.weight" for p in "qkv"}
    mapping = _Gemma4QKVMapping("decoder.layers.1.self_attention.linear_qkv.weight", **names)
    fused = torch.arange(16, dtype=torch.float32).reshape(8, 2)
    q, k, v = fused.split([4, 2, 2])
    expected_keys = "q" if shared else "qk" if tied else "qkv"
    expected = {names[key]: value for key, value in zip("qkv", (q, k, v)) if key in expected_keys}
    slices = mapping.split_output_rows(fused, config, tp_size=1)
    registry = MegatronMappingRegistry(mapping)
    exported_names = bridge._get_base_hf_param_names_for_adapter(
        registry, "decoder.layers.1.self_attention.linear_qkv", None, ".weight"
    )
    assert set(exported_names) == set(expected)
    # A saved dormant weight belongs in the merged base, but receives no adapter.
    bridge.hf_pretrained = SimpleNamespace(state=dict.fromkeys(names.values()))
    assert set(
        bridge._get_base_hf_param_names_for_adapter(
            registry, "decoder.layers.1.self_attention.linear_qkv", None, ".weight"
        )
    ) == set(expected)
    adapter = SimpleNamespace(
        global_base_prefix="decoder.layers.1.self_attention.linear_qkv",
        adapter_key=None,
        alpha=2,
        dim=2,
        linear_in_weight=SimpleNamespace(weight=torch.eye(2)),
        linear_out_weight=SimpleNamespace(weight=fused),
        output_projections=slices,
    )
    base = {name: torch.full_like(rows, 7) for name, rows in slices.items()}
    source = {
        name: weight.clone()
        for name, weight in base.items()
        if name in expected or layout == "shared_with_dormant_kv"
    }
    models = [SimpleNamespace(config=SimpleNamespace(num_moe_experts=None))]
    merged = bridge._merge_lora_adapter_weights(models, base, [adapter])
    merged = bridge.maybe_modify_converted_hf_weight(None, merged, source)
    assert merged.keys() == source.keys()
    for name in source:
        torch.testing.assert_close(merged[name], source[name] + expected.get(name, 0))


@pytest.mark.parametrize(
    "shared_layers,active", [(0, {"adapter_q", "adapter_k"}), (1, {"adapter_q"})]
)
def test_gemma4_canonical_lora_tasks_only_include_active_projections(
    monkeypatch, shared_layers, active
):
    from types import SimpleNamespace

    from megatron.bridge.conversion.param_mapping import QKVMapping
    from megatron.core import parallel_state

    bridge = Gemma4Bridge()
    bridge.hf_config = SimpleNamespace(
        num_hidden_layers=2,
        num_kv_shared_layers=shared_layers,
        attention_k_eq_v=True,
        layer_types=["sliding_attention", "full_attention"],
    )
    prefix = "decoder.layers.1.self_attention.linear_qkv"
    # All three Megatron adapters exist even when HF shares or ties the projections.
    discovered = [
        (f"{prefix}.adapter.adapter_{role}", prefix, False, False, False, 2, 2, 0, 0)
        for role in "qkv"
    ]
    monkeypatch.setattr(bridge, "_megatron_global_adapters_info_all_pp_ranks", lambda _: discovered)
    monkeypatch.setattr(parallel_state, "get_pipeline_model_parallel_rank", lambda: 1)
    # Simulate the geometry broadcast from the owning pipeline rank.
    monkeypatch.setattr(
        QKVMapping,
        "broadcast_layer_config",
        lambda self, module, key: SimpleNamespace(attention_output_gate=False),
    )
    # Both standalone export and merged export consume these tasks. A dormant base
    # weight can therefore be kept on merged export without applying a canonical delta.
    tasks = bridge.build_adapter_conversion_tasks([])
    assert {task.adapter_key for task in tasks[prefix]} == active
