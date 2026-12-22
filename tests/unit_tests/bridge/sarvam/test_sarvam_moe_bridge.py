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

# Adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/c9451327102e19cffb8f7702425160e37e78c9d5/tests/unit_tests/models/sarvam/test_sarvam_moe_bridge.py
# and the builder-relevant cases of tests/unit_tests/models/sarvam/test_sarvam_provider.py at the same commit.
# Source license: Apache-2.0.

"""Unit tests for the Sarvam MoE bridge."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F
from transformers import PretrainedConfig

from megatron.bridge.conversion.model_bridge import MegatronModelBridge
from megatron.bridge.conversion.utils import conform_config_to_reference
from megatron.bridge.models.common.gpt.model_config import BridgeGPTModelConfig
from megatron.bridge.models.sarvam.sarvam_config import SarvamMoEModelConfig, get_common_config
from megatron.bridge.models.sarvam.sarvam_moe_bridge import SarvamMoEBridge
from megatron.core.models.gpt.gpt_layer_specs import get_gpt_decoder_block_spec
from megatron.training.models.gpt import default_layer_spec


class TestSarvamMoEBridge:
    @pytest.fixture
    def sarvam_moe_config_dict_small(self):
        # Minimal but complete for the model config mappings.
        return {
            "architectures": ["SarvamMoEForCausalLM"],
            "auto_map": {"AutoModelForCausalLM": "modeling_sarvam.SarvamMoEForCausalLM"},
            # Common Sarvam fields
            "num_hidden_layers": 19,
            "hidden_size": 4096,
            "intermediate_size": 8192,
            "moe_intermediate_size": 1024,
            "num_attention_heads": 64,
            "num_experts": 128,
            "num_experts_per_tok": 6,
            "num_shared_experts": 1,
            "first_k_dense_replace": 1,
            "vocab_size": 262144,
            "max_position_embeddings": 131072,
            "rope_theta": 8_000_000.0,
            # dtype
            "torch_dtype": "bfloat16",
            # GQA fields (MoE bridge specific)
            "num_key_value_heads": 4,
            "head_dim": 64,
        }

    @pytest.fixture
    def sarvam_moe_config_dict_large(self):
        # A second config to ensure mappings don't depend on a single hardcoded set.
        return {
            "architectures": ["SarvamMoEForCausalLM"],
            "auto_map": {"AutoModelForCausalLM": "modeling_sarvam.SarvamMoEForCausalLM"},
            "num_hidden_layers": 32,
            "hidden_size": 5120,
            "intermediate_size": 10240,
            "moe_intermediate_size": 1536,
            "num_attention_heads": 80,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "num_shared_experts": 2,
            "first_k_dense_replace": 0,
            "vocab_size": 128000,
            "max_position_embeddings": 65536,
            "rope_theta": 5_000_000.0,
            "torch_dtype": "float16",
            "num_key_value_heads": 8,
            "head_dim": 64,
        }

    def test_registration(self):
        assert issubclass(SarvamMoEBridge, MegatronModelBridge)
        assert SarvamMoEBridge.SOURCE_NAME == "SarvamMoEForCausalLM"

    def test_model_config_maps_common_config(self, sarvam_moe_config_dict_small):
        # The shared config mapping reads every attribute a Mock() would invent, so mirror the HF config instead.
        cfg = SimpleNamespace(**sarvam_moe_config_dict_small)
        model_config = SarvamMoEBridge().hf_config_to_model_config(cfg)

        assert isinstance(model_config, SarvamMoEModelConfig)
        assert model_config.num_layers == cfg.num_hidden_layers
        assert model_config.hidden_size == cfg.hidden_size
        assert model_config.ffn_hidden_size == cfg.intermediate_size
        assert model_config.moe_ffn_hidden_size == cfg.moe_intermediate_size
        assert model_config.num_attention_heads == cfg.num_attention_heads
        assert model_config.num_moe_experts == cfg.num_experts
        assert model_config.moe_router_topk == cfg.num_experts_per_tok
        assert (
            model_config.moe_shared_expert_intermediate_size
            == cfg.num_shared_experts * cfg.moe_intermediate_size
        )
        assert model_config.vocab_size == cfg.vocab_size
        assert model_config.seq_length == cfg.max_position_embeddings
        assert model_config.rotary_base == cfg.rope_theta

        expected_freq = [0] * cfg.first_k_dense_replace + [1] * (
            cfg.num_hidden_layers - cfg.first_k_dense_replace
        )
        assert model_config.moe_layer_freq == expected_freq

        # Sarvam family defaults (fixed behavior)
        assert model_config.qk_layernorm is True
        assert model_config.add_qkv_bias is False
        assert model_config.gated_linear_unit is True
        assert model_config.position_embedding_type == "rope"

    def test_model_config_maps_moe_specific_gqa_fields(self, sarvam_moe_config_dict_small):
        cfg = SimpleNamespace(**sarvam_moe_config_dict_small)
        model_config = SarvamMoEBridge().hf_config_to_model_config(cfg)

        assert model_config.num_query_groups == cfg.num_key_value_heads
        assert model_config.kv_channels == cfg.head_dim

    @pytest.mark.parametrize(
        ("torch_dtype", "expected"),
        [("bfloat16", torch.bfloat16), ("float16", torch.float16), ("float32", torch.float32)],
    )
    def test_dtype_handling_multiple_precisions(
        self, sarvam_moe_config_dict_small, torch_dtype, expected
    ):
        cfg = SimpleNamespace(**{**sarvam_moe_config_dict_small, "torch_dtype": torch_dtype})

        model_config = SarvamMoEBridge().hf_config_to_model_config(cfg)

        assert model_config.params_dtype == expected
        assert model_config.bf16 is (expected == torch.bfloat16)
        assert model_config.fp16 is (expected == torch.float16)

    def test_model_config_requires_torch_dtype_attribute(self, sarvam_moe_config_dict_small):
        """torch_dtype is required for dtype mapping."""
        cfg_dict = dict(sarvam_moe_config_dict_small)
        cfg_dict.pop("torch_dtype", None)
        cfg = SimpleNamespace(**cfg_dict)

        with pytest.raises(AssertionError, match="torch_dtype"):
            SarvamMoEBridge().hf_config_to_model_config(cfg)

    @pytest.mark.parametrize("first_k_dense_replace", [0, 1, 4])
    def test_model_config_moe_layer_freq_edge_cases(
        self, sarvam_moe_config_dict_small, first_k_dense_replace
    ):
        cfg = SimpleNamespace(**sarvam_moe_config_dict_small)
        cfg.first_k_dense_replace = first_k_dense_replace
        cfg.num_hidden_layers = 6

        model_config = SarvamMoEBridge().hf_config_to_model_config(cfg)

        expected = [0] * first_k_dense_replace + [1] * (
            cfg.num_hidden_layers - first_k_dense_replace
        )
        assert model_config.moe_layer_freq == expected

    def test_model_config_second_config_variant(self, sarvam_moe_config_dict_large):
        cfg = SimpleNamespace(**sarvam_moe_config_dict_large)

        model_config = SarvamMoEBridge().hf_config_to_model_config(cfg)

        assert model_config.num_layers == cfg.num_hidden_layers
        assert model_config.hidden_size == cfg.hidden_size
        assert model_config.num_attention_heads == cfg.num_attention_heads
        assert model_config.ffn_hidden_size == cfg.intermediate_size
        assert model_config.moe_ffn_hidden_size == cfg.moe_intermediate_size
        assert model_config.num_moe_experts == cfg.num_experts
        assert model_config.moe_router_topk == cfg.num_experts_per_tok
        assert model_config.vocab_size == cfg.vocab_size
        assert model_config.seq_length == cfg.max_position_embeddings
        assert model_config.rotary_base == cfg.rope_theta
        assert model_config.num_query_groups == cfg.num_key_value_heads
        assert model_config.kv_channels == cfg.head_dim

    def test_mapping_registry_basic_lookups(self):
        bridge = SarvamMoEBridge()
        reg = bridge.mapping_registry()

        assert reg is not None
        assert len(reg) > 0

        # Direct mapping
        m = reg.megatron_to_hf_lookup("embedding.word_embeddings.weight")
        assert m is not None
        assert m.hf_param == "model.word_embeddings.weight"

        # Wildcard mapping resolves layer index
        m = reg.megatron_to_hf_lookup("decoder.layers.0.self_attention.linear_proj.weight")
        assert m is not None
        assert m.hf_param == "model.layers.0.attention.dense.weight"

        # QKV concatenation mapping
        m = reg.megatron_to_hf_lookup("decoder.layers.0.self_attention.linear_qkv.weight")
        assert m is not None
        assert m.hf_param == "model.layers.0.attention.query_key_value.weight"

    def test_mapping_registry_types(self):
        bridge = SarvamMoEBridge()
        registry = bridge.mapping_registry()

        assert registry is not None
        assert len(registry.mappings) > 0

        mapping_types = [type(m).__name__ for m in registry.mappings]
        assert "AutoMapping" in mapping_types
        assert "ConcatenatedQKVMapping" in mapping_types
        assert "GatedMLPMapping" in mapping_types

    def test_mapping_registry_contains_expected_auto_mapping_patterns(self):
        """Validate that key AutoMapping patterns exist."""
        bridge = SarvamMoEBridge()
        registry = bridge.mapping_registry()

        auto_mappings = [m for m in registry.mappings if type(m).__name__ == "AutoMapping"]
        hf_params = [m.hf_param for m in auto_mappings]
        megatron_params = [m.megatron_param for m in auto_mappings]

        expected_pairs = [
            # Embedding / output / final norm
            ("embedding.word_embeddings.weight", "model.word_embeddings.weight"),
            ("output_layer.weight", "lm_head.weight"),
            ("decoder.final_layernorm.weight", "model.norm.weight"),
            # Attention QK norm
            (
                "decoder.layers.*.self_attention.q_layernorm.weight",
                "model.layers.*.attention.query_layernorm.weight",
            ),
            (
                "decoder.layers.*.self_attention.k_layernorm.weight",
                "model.layers.*.attention.key_layernorm.weight",
            ),
            # Attention output projection
            (
                "decoder.layers.*.self_attention.linear_proj.weight",
                "model.layers.*.attention.dense.weight",
            ),
            # Router mappings (including expert_bias)
            ("decoder.layers.*.mlp.router.weight", "model.layers.*.mlp.gate.weight"),
            ("decoder.layers.*.mlp.router.expert_bias", "model.layers.*.mlp.gate.expert_bias"),
            # Dense MLP down-proj
            ("decoder.layers.*.mlp.linear_fc2.weight", "model.layers.*.mlp.down_proj.weight"),
            # Expert + shared expert down-proj
            (
                "decoder.layers.*.mlp.experts.linear_fc2.weight*",
                "model.layers.*.mlp.experts.*.down_proj.weight",
            ),
            (
                "decoder.layers.*.mlp.shared_experts.linear_fc2.weight",
                "model.layers.*.mlp.shared_experts.down_proj.weight",
            ),
        ]

        for megatron_param, hf_param in expected_pairs:
            assert megatron_param in megatron_params
            assert hf_param in hf_params

    def test_mapping_registry_post_attention_layernorm_maps_to_two_targets(self):
        """
        Sarvam MoE maps HF post_attention_layernorm to two possible Megatron params
        (dense vs MoE layer type). Validate both mappings exist.
        """
        bridge = SarvamMoEBridge()
        registry = bridge.mapping_registry()

        auto_mappings = [m for m in registry.mappings if type(m).__name__ == "AutoMapping"]
        pairs = {(m.megatron_param, m.hf_param) for m in auto_mappings}

        assert (
            "decoder.layers.*.pre_mlp_layernorm.weight",
            "model.layers.*.post_attention_layernorm.weight",
        ) in pairs
        assert (
            "decoder.layers.*.mlp.linear_fc1.layer_norm_weight",
            "model.layers.*.post_attention_layernorm.weight",
        ) in pairs

        # Reverse lookup returns the *first* matching mapping; ensure it's one of the two.
        rev = registry.hf_to_megatron_lookup("model.layers.0.post_attention_layernorm.weight")
        assert rev is not None
        assert rev.megatron_param in {
            "decoder.layers.0.pre_mlp_layernorm.weight",
            "decoder.layers.0.mlp.linear_fc1.layer_norm_weight",
        }

    def test_mapping_registry_gated_mlp_mappings_structure(self):
        """Check GatedMLPMapping objects include expected megatron patterns for dense+experts+shared."""
        bridge = SarvamMoEBridge()
        registry = bridge.mapping_registry()

        gated = [m for m in registry.mappings if type(m).__name__ == "GatedMLPMapping"]
        assert len(gated) >= 3

        megatron_params = {m.megatron_param for m in gated}
        assert "decoder.layers.*.mlp.linear_fc1.weight" in megatron_params
        assert "decoder.layers.*.mlp.experts.linear_fc1.weight*" in megatron_params
        assert "decoder.layers.*.mlp.shared_experts.linear_fc1.weight" in megatron_params

    def test_mapping_registry_concatenated_qkv_mapping_shape(self):
        """Validate ConcatenatedQKVMapping uses a single HF qkv tensor name (not dict)."""
        bridge = SarvamMoEBridge()
        registry = bridge.mapping_registry()

        qkv = [m for m in registry.mappings if type(m).__name__ == "ConcatenatedQKVMapping"]
        assert len(qkv) == 1
        qkv = qkv[0]
        assert isinstance(qkv.hf_param, str)
        assert qkv.megatron_param == "decoder.layers.*.self_attention.linear_qkv.weight"

        # Wildcard resolution should work
        resolved = registry.megatron_to_hf_lookup(
            "decoder.layers.12.self_attention.linear_qkv.weight"
        )
        assert resolved is not None
        assert resolved.hf_param == "model.layers.12.attention.query_key_value.weight"

    @pytest.mark.parametrize("canonical", [False, True])
    def test_lora_concatenated_qkv_export(self, monkeypatch, request, canonical):
        from tests.unit_tests.test_utilities import Utils

        Utils.initialize_model_parallel()
        request.addfinalizer(Utils.destroy_model_parallel)
        config = SimpleNamespace(
            num_query_groups=2, num_attention_heads=2, kv_channels=1, hidden_size=2
        )
        # Native B contains Q0,K0,V0,Q1,K1,V1. Its trailing dimension is rank 1.
        b = torch.nn.Linear(1, 6, bias=False, device="cuda")
        b.config = config
        b.tensor_model_parallel, b.partition_dim = True, 0
        b.weight.data.copy_(torch.arange(6, device="cuda").reshape(6, 1))
        adapter = SimpleNamespace(
            linear_in=torch.nn.Linear(2, 1, bias=False, device="cuda"), linear_out=b
        )
        prefix = "decoder.layers.0.self_attention.linear_qkv"
        suffix = ".adapter.adapter_q" if canonical else ".adapter"
        bridge = SarvamMoEBridge()
        monkeypatch.setattr(
            bridge,
            "_megatron_global_adapters_info_all_pp_ranks",
            lambda _: [(prefix + suffix, prefix, False, True, False, 1, 1, 0, 0)],
        )
        monkeypatch.setattr(bridge, "_get_adapter_wrap_module", lambda *_: (adapter, None))
        if canonical:
            with pytest.raises(ValueError, match="Cannot export canonical Q/K/V"):
                bridge.build_adapter_conversion_tasks([torch.nn.Module()])
            return
        tasks = bridge.build_adapter_conversion_tasks([torch.nn.Module()])
        result = bridge.materialize_adapter_weights(tasks[prefix])[0].linear_out_weight.weight
        torch.testing.assert_close(result.flatten(), result.new_tensor([0, 3, 1, 4, 2, 5]))

    def test_mapping_registry_parameter_mappings(self):
        bridge = SarvamMoEBridge()
        registry = bridge.mapping_registry()

        auto_mappings = [m for m in registry.mappings if type(m).__name__ == "AutoMapping"]
        hf_params = [m.hf_param for m in auto_mappings]
        megatron_params = [m.megatron_param for m in auto_mappings]

        # Embedding / output
        assert "model.word_embeddings.weight" in hf_params
        assert "embedding.word_embeddings.weight" in megatron_params
        assert "lm_head.weight" in hf_params
        assert "output_layer.weight" in megatron_params

        # Norm
        assert "model.norm.weight" in hf_params
        assert "decoder.final_layernorm.weight" in megatron_params

        # Router
        assert "model.layers.*.mlp.gate.weight" in hf_params
        assert "decoder.layers.*.mlp.router.weight" in megatron_params

    def test_mapping_registry_reverse_lookup(self):
        bridge = SarvamMoEBridge()
        registry = bridge.mapping_registry()

        m = registry.hf_to_megatron_lookup("model.layers.5.attention.dense.weight")
        assert m is not None
        assert m.megatron_param == "decoder.layers.5.self_attention.linear_proj.weight"

        m = registry.hf_to_megatron_lookup("model.layers.3.attention.query_key_value.weight")
        assert m is not None
        assert m.megatron_param == "decoder.layers.3.self_attention.linear_qkv.weight"

        # Router
        m = registry.hf_to_megatron_lookup("model.layers.2.mlp.gate.weight")
        assert m is not None
        assert m.megatron_param == "decoder.layers.2.mlp.router.weight"


# The published sarvamai/sarvam-30b architecture.
_SARVAM_30B_CONFIG = dict(
    architectures=["SarvamMoEForCausalLM"],
    num_hidden_layers=19,
    hidden_size=4096,
    intermediate_size=8192,
    moe_intermediate_size=1024,
    num_attention_heads=64,
    num_key_value_heads=4,
    head_dim=64,
    num_experts=128,
    num_experts_per_tok=6,
    num_shared_experts=1,
    first_k_dense_replace=1,
    n_group=1,
    topk_group=1,
    routed_scaling_factor=2.5,
    score_function="sigmoid",
    router_dtype="fp32",
    use_qk_norm=True,
    hidden_act="silu",
    rms_norm_eps=1e-6,
    initializer_range=0.006,
    attention_dropout=0.0,
    tie_word_embeddings=False,
    vocab_size=262144,
    max_position_embeddings=131072,
    rope_theta=8_000_000,
    torch_dtype="float32",
)


def _sarvam_30b_config(**overrides) -> PretrainedConfig:
    """Return the published Sarvam 30B architecture as a Hugging Face config."""
    return PretrainedConfig(**{**_SARVAM_30B_CONFIG, **overrides})


class TestSarvamMoEBuilderConfig:
    """Builder-backed ModelConfig path for Sarvam MoE."""

    def test_conversion_uses_builder_config(self):
        assert SarvamMoEBridge.MODEL_CONFIG_CLASS is SarvamMoEModelConfig
        assert issubclass(SarvamMoEModelConfig, BridgeGPTModelConfig)

    def test_hf_config_to_model_config_uses_direct_mapping(self):
        result = SarvamMoEBridge().hf_config_to_model_config(_sarvam_30b_config())

        assert type(result) is SarvamMoEModelConfig
        # The builder's default MoE spec is the decoder block spec, so none is configured here.
        assert result.transformer_layer_spec is None
        assert result.moe_layer_freq == [0] + [1] * 18
        assert result.moe_shared_expert_intermediate_size == 1024
        assert result.num_query_groups == 4
        assert result.kv_channels == 64
        assert result.qk_layernorm is True
        assert result.position_embedding_type == "rope"
        assert result.moe_router_score_function == "sigmoid"
        assert result.moe_router_topk_scaling_factor == 2.5
        assert result.attention_softmax_in_fp32 is True
        assert result.recompute_modules == ["layernorm", "shared_experts", "mlp", "moe_act"]
        # n_group = topk_group = 1 in the checkpoint: no group-limited routing.
        assert result.moe_router_num_groups is None
        assert result.moe_router_group_topk is None
        # The published checkpoint is float32.
        assert result.params_dtype == torch.float32
        assert result.bf16 is False

    def test_model_config_keeps_sarvam_moe_settings(self):
        """The fixed Sarvam MoE settings that Megatron Bridge's Sarvam MoE provider defined."""
        model_config = SarvamMoEBridge().hf_config_to_model_config(_sarvam_30b_config())

        expected = dict(
            normalization="RMSNorm",
            activation_func=F.silu,
            gated_linear_unit=True,
            add_bias_linear=False,
            share_embeddings_and_output_weights=False,
            make_vocab_size_divisible_by=128,
            add_qkv_bias=False,
            init_method_std=0.006,
            hidden_dropout=0.0,
            attention_dropout=0.0,
            layernorm_epsilon=1e-6,
            masked_softmax_fusion=True,
            rope_scaling=False,
            rope_scaling_factor=1.0,
            moe_aux_loss_coeff=0,
            moe_router_pre_softmax=True,
            moe_router_enable_expert_bias=True,
            moe_router_bias_update_rate=1e-3,
            moe_grouped_gemm=True,
            moe_permute_fusion=True,
            moe_shared_expert_overlap=False,
            moe_router_dtype="fp32",
            moe_token_dispatcher_type="alltoall",
            persist_layer_norm=True,
            cross_entropy_fusion_impl="te",
            cp_comm_type="p2p",
            recompute_granularity="selective",
        )
        for name, value in expected.items():
            assert getattr(model_config, name) == value, name

    def test_common_config_reads_rope_theta_from_rope_parameters(self):
        """Transformers 5 configs that standardize RoPE keep rope_theta only in rope_parameters."""
        hf_config = SimpleNamespace(
            **{k: v for k, v in _SARVAM_30B_CONFIG.items() if k != "rope_theta"},
            rope_parameters={"rope_type": "default", "rope_theta": 8_000_000.0},
        )

        assert get_common_config(hf_config)["rotary_base"] == 8_000_000.0

    def test_megatron_to_hf_config_exports_integer_router_groups(self):
        # Import maps n_group = topk_group = 1 to None; export must write 1 back, since the HF gate needs ints.
        config = _sarvam_30b_config()
        model_config = SarvamMoEBridge().hf_config_to_model_config(config)

        hf_cfg = SarvamMoEBridge.megatron_to_hf_config(model_config)
        assert hf_cfg["n_group"] == 1
        assert hf_cfg["topk_group"] == 1

        exported = conform_config_to_reference(hf_cfg, config.to_dict())
        assert exported["n_group"] == 1
        assert exported["topk_group"] == 1

    def test_export_of_an_unchanged_model_reproduces_the_release_config(self):
        reference = dict(_SARVAM_30B_CONFIG)
        model_config = SarvamMoEBridge().hf_config_to_model_config(SimpleNamespace(**reference))

        exported = conform_config_to_reference(
            SarvamMoEBridge.megatron_to_hf_config(model_config), reference
        )

        changed = {
            key: (value, exported[key])
            for key, value in reference.items()
            if exported[key] != value
        }
        assert changed == {}

    def test_default_layer_spec_is_the_dense_first_decoder_block_spec(self):
        hf_config = _sarvam_30b_config(num_hidden_layers=4, num_experts=8, num_experts_per_tok=2)
        model_config = SarvamMoEBridge().hf_config_to_model_config(hf_config)

        with patch("megatron.core.parallel_state.get_pipeline_model_parallel_rank", return_value=0):
            builder_spec = default_layer_spec(model_config, vp_stage=None)
            # Megatron Bridge's Sarvam MoE provider built this spec.
            provider_spec = get_gpt_decoder_block_spec(
                model_config.transformer,
                use_transformer_engine=True,
                normalization="RMSNorm",
                vp_stage=None,
            )

        # Layer 0 is dense and the rest are MoE.
        assert len(builder_spec.layer_specs) == 4
        assert "MoELayer" not in repr(builder_spec.layer_specs[0].submodules.mlp)
        assert all("MoELayer" in repr(spec.submodules.mlp) for spec in builder_spec.layer_specs[1:])
        # functools.partial compares by identity, so compare structure.
        assert repr(builder_spec) == repr(provider_spec)

    def test_yarn_rope_scaling_maps_to_yarn_position_embedding(self):
        # The remote SarvamMoEConfig stores rope_scaling as a plain attribute.
        config = SimpleNamespace(
            **_SARVAM_30B_CONFIG,
            rope_scaling={
                "rope_type": "yarn",
                "factor": 4.0,
                "original_max_position_embeddings": 32768,
            },
        )

        model_config = SarvamMoEBridge().hf_config_to_model_config(config)

        assert model_config.position_embedding_type == "yarn"
        assert model_config.yarn_rotary_scaling_factor == 4.0
        assert model_config.yarn_original_max_position_embeddings == 32768
