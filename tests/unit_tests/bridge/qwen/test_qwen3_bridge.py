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

# Adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/98c67c6336235e790d7cd3c5b48b58f8b57baf32/tests/unit_tests/models/qwen/test_qwen3_bridge.py
# Source license: Apache-2.0.

import math
import tempfile
from dataclasses import fields
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
import torch
import torch.nn.functional as F
from transformers import Qwen2Config, Qwen3Config, Qwen3ForCausalLM

from megatron.bridge.models import AutoBridge
from megatron.bridge.models.conversion.model_bridge import MegatronModelBridge
from megatron.bridge.models.conversion.transformers_compat import rope_theta_from_hf
from megatron.bridge.models.gpt.model_config import BridgeGPTModelConfig
from megatron.bridge.models.hf_pretrained.causal_lm import PreTrainedCausalLM
from megatron.bridge.models.qwen.qwen3_bridge import Qwen3Bridge
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from tests.unit_tests.dist_checkpointing import TempNamedDir
from tests.unit_tests.test_utilities import Utils


class TestMegatronQwen3Bridge:
    """Test cases for MegatronQwen3Bridge class."""

    @pytest.fixture
    def qwen3_1p7b_config_dict(self):
        """Create a sample Qwen3 configuration matching the provided example."""
        return {
            "architectures": ["Qwen3ForCausalLM"],
            "attention_dropout": 0.0,
            "bos_token_id": 151643,
            "eos_token_id": 151645,
            "hidden_act": "silu",
            "hidden_size": 2048,
            "initializer_range": 0.02,
            "intermediate_size": 6144,
            "max_position_embeddings": 40960,
            "model_type": "qwen2",  # Qwen3 uses qwen2 model type in transformers
            "num_attention_heads": 16,
            "num_hidden_layers": 28,
            "num_key_value_heads": 8,
            "rms_norm_eps": 1e-06,
            "rope_parameters": {"rope_type": "default", "rope_theta": 1000000.0},
            "sliding_window": 4096,
            "tie_word_embeddings": True,
            "torch_dtype": "bfloat16",
            "transformers_version": "5.0.0",
            "use_cache": True,
            "vocab_size": 151936,
        }

    @pytest.fixture
    def qwen3_config(self, qwen3_1p7b_config_dict):
        """Create a Qwen2Config instance (used for Qwen3)."""
        return Qwen2Config(**qwen3_1p7b_config_dict)

    @pytest.fixture
    def mock_qwen3_model(self, qwen3_config):
        """Create a mock Qwen3ForCausalLM model."""
        mock_model = Mock(spec=Qwen3ForCausalLM)
        mock_model.config = qwen3_config
        mock_model.dtype = torch.bfloat16
        return mock_model

    @pytest.fixture
    def mock_pretrained_qwen3(self, qwen3_config):
        """Create a mock PreTrainedCausalLM with Qwen3 model."""
        mock_pretrained = Mock(spec=PreTrainedCausalLM)
        mock_pretrained.config = qwen3_config
        mock_pretrained.model = Mock(spec=Qwen3ForCausalLM)
        mock_pretrained.model.dtype = torch.bfloat16
        return mock_pretrained

    def test_bridge_registration(self):
        """Test that MegatronQwen3Bridge is properly registered."""
        # The @MegatronModelBridge.register_bridge decorator should register the bridge
        # Check that the class exists and has the expected base class
        assert issubclass(Qwen3Bridge, MegatronModelBridge)

    def test_conversion_uses_builder_config(self):
        """Qwen3 converts through the builder-backed GPT config, with no provider path."""
        assert Qwen3Bridge.MODEL_CONFIG_CLASS is BridgeGPTModelConfig
        assert "provider_bridge" not in Qwen3Bridge.__dict__

    def test_hf_config_to_model_config_maps_architecture(self, mock_pretrained_qwen3, qwen3_config):
        """Map a Hugging Face Qwen3 config to the builder config."""
        bridge = Qwen3Bridge()

        result = bridge.hf_config_to_model_config(mock_pretrained_qwen3.config)

        assert isinstance(result, BridgeGPTModelConfig)
        assert result.num_layers == qwen3_config.num_hidden_layers
        assert result.hidden_size == qwen3_config.hidden_size
        assert result.ffn_hidden_size == qwen3_config.intermediate_size
        assert result.num_attention_heads == qwen3_config.num_attention_heads
        assert result.num_query_groups == qwen3_config.num_key_value_heads
        assert result.seq_length == qwen3_config.max_position_embeddings
        assert result.rotary_base == rope_theta_from_hf(qwen3_config)
        assert result.vocab_size == qwen3_config.vocab_size
        assert result.share_embeddings_and_output_weights is True
        assert result.layernorm_epsilon == qwen3_config.rms_norm_eps
        assert result.activation_func is F.silu
        assert result.normalization == "RMSNorm"
        assert result.gated_linear_unit is True
        assert result.add_bias_linear is False
        assert result.add_qkv_bias is False
        assert result.qk_layernorm is True
        assert result.hidden_dropout == 0.0
        assert result.position_embedding_type == "rope"

    def test_model_config_maps_yarn_to_transformer_config(self):
        """YaRN checkpoints keep YaRN and place its parameters where Megatron Core reads them."""
        config = Qwen3Config(
            architectures=["Qwen3ForCausalLM"],
            hidden_size=64,
            intermediate_size=128,
            head_dim=16,
            max_position_embeddings=131072,
            num_attention_heads=8,
            num_hidden_layers=2,
            num_key_value_heads=4,
            rope_scaling={
                "rope_type": "yarn",
                "factor": 4.0,
                "original_max_position_embeddings": 32768,
            },
            vocab_size=128,
        )

        result = Qwen3Bridge().hf_config_to_model_config(config)

        assert result.position_embedding_type == "yarn"
        assert result.transformer.yarn_rotary_scaling_factor == 4.0
        assert result.transformer.yarn_original_max_position_embeddings == 32768
        # Absent keys take the Hugging Face YaRN defaults rather than None.
        assert result.transformer.yarn_beta_fast == 32.0
        assert result.transformer.yarn_beta_slow == 1.0
        assert result.transformer.yarn_correction_range_round_to_int is True

        hf_config = Qwen3Bridge.megatron_to_hf_config(result)
        assert hf_config["rope_scaling"]["rope_type"] == "yarn"
        assert hf_config["rope_scaling"]["factor"] == 4.0
        assert hf_config["rope_scaling"]["original_max_position_embeddings"] == 32768

    def test_model_config_preserves_explicit_yarn_parameters(self):
        """Explicit YaRN keys from the checkpoint win over the Hugging Face defaults."""
        config = Qwen3Config(
            architectures=["Qwen3ForCausalLM"],
            hidden_size=64,
            intermediate_size=128,
            head_dim=16,
            max_position_embeddings=131072,
            num_attention_heads=8,
            num_hidden_layers=2,
            num_key_value_heads=4,
            rope_scaling={
                "rope_type": "yarn",
                "factor": 4.0,
                "original_max_position_embeddings": 32768,
                "beta_fast": 16.0,
                "beta_slow": 2.0,
                "truncate": False,
            },
            vocab_size=128,
        )

        result = Qwen3Bridge().hf_config_to_model_config(config)

        assert result.transformer.yarn_beta_fast == 16.0
        assert result.transformer.yarn_beta_slow == 2.0
        assert result.transformer.yarn_correction_range_round_to_int is False

    def test_model_config_basic(self, mock_pretrained_qwen3, qwen3_config):
        """Test basic config mapping."""
        bridge = Qwen3Bridge()

        result = bridge.hf_config_to_model_config(mock_pretrained_qwen3.config)

        # Check that it returns the builder-backed GPT config
        assert isinstance(result, BridgeGPTModelConfig)

        # Check basic configuration mapping
        assert result.num_layers == qwen3_config.num_hidden_layers
        assert result.hidden_size == qwen3_config.hidden_size
        assert result.num_attention_heads == qwen3_config.num_attention_heads
        assert result.seq_length == qwen3_config.max_position_embeddings
        assert result.rotary_base == rope_theta_from_hf(qwen3_config)

    def test_model_config_vocabulary(self, mock_pretrained_qwen3, qwen3_config):
        """Test vocabulary size mapping."""
        bridge = Qwen3Bridge()

        result = bridge.hf_config_to_model_config(mock_pretrained_qwen3.config)

        # Check vocabulary configuration
        assert result.vocab_size == qwen3_config.vocab_size
        assert result.share_embeddings_and_output_weights == qwen3_config.tie_word_embeddings

    def test_model_config_attention_config(self, mock_pretrained_qwen3, qwen3_config):
        """Test attention configuration mapping."""
        bridge = Qwen3Bridge()

        result = bridge.hf_config_to_model_config(mock_pretrained_qwen3.config)

        # Check attention configuration
        assert result.num_attention_heads == qwen3_config.num_attention_heads
        assert result.num_query_groups == qwen3_config.num_key_value_heads

    def test_model_config_mlp_config(self, mock_pretrained_qwen3, qwen3_config):
        """Test MLP configuration mapping."""
        bridge = Qwen3Bridge()

        result = bridge.hf_config_to_model_config(mock_pretrained_qwen3.config)

        # Check MLP configuration
        assert result.ffn_hidden_size == qwen3_config.intermediate_size
        assert result.gated_linear_unit == True  # Qwen3 uses gated MLP

    def test_model_config_normalization(self, mock_pretrained_qwen3, qwen3_config):
        """Test normalization configuration."""
        bridge = Qwen3Bridge()

        result = bridge.hf_config_to_model_config(mock_pretrained_qwen3.config)

        # Check normalization settings
        assert result.layernorm_epsilon == qwen3_config.rms_norm_eps

    def test_model_config_position_embedding(self, mock_pretrained_qwen3, qwen3_config):
        """Test position embedding configuration."""
        bridge = Qwen3Bridge()

        result = bridge.hf_config_to_model_config(mock_pretrained_qwen3.config)

        # Check position embedding
        assert result.rotary_base == rope_theta_from_hf(qwen3_config)

    def test_model_config_qwen3_specific_features(self, mock_pretrained_qwen3):
        """Test Qwen3-specific features."""
        bridge = Qwen3Bridge()

        result = bridge.hf_config_to_model_config(mock_pretrained_qwen3.config)

        # Check Qwen3-specific features
        assert result.qk_layernorm == True  # Qwen3 uses QK layernorm
        assert result.add_qkv_bias == False  # Qwen3 does not have QKV bias

    def test_model_config_dtype_handling(self, qwen3_config):
        """Test dtype handling in the config mapping."""
        # Create model with specific dtype
        mock_pretrained = Mock(spec=PreTrainedCausalLM)
        mock_pretrained.config = qwen3_config
        mock_pretrained.model = Mock(spec=Qwen3ForCausalLM)
        mock_pretrained.model.dtype = torch.bfloat16

        bridge = Qwen3Bridge()
        result = bridge.hf_config_to_model_config(mock_pretrained.config)

        # The config should respect the checkpoint's dtype
        assert result.params_dtype == torch.bfloat16
        assert result.bf16 == True
        assert result.fp16 == False

    def test_model_config_fp16_dtype_handling(self, qwen3_config):
        """Test FP16 dtype handling in the config mapping."""
        # Create model with FP16 dtype - set it in the config
        mock_pretrained = Mock(spec=PreTrainedCausalLM)
        mock_pretrained.config = qwen3_config
        mock_pretrained.config.torch_dtype = torch.float16  # Set config dtype to fp16
        mock_pretrained.model = Mock(spec=Qwen3ForCausalLM)

        bridge = Qwen3Bridge()
        result = bridge.hf_config_to_model_config(mock_pretrained.config)

        # The config should respect the checkpoint's dtype
        assert result.params_dtype == torch.float16
        assert result.fp16 == True
        assert result.bf16 == False

    def test_model_config_with_custom_kwargs(self, mock_pretrained_qwen3):
        """Test the config mapping for the fixture model."""
        bridge = Qwen3Bridge()

        # Pass model only
        result = bridge.hf_config_to_model_config(mock_pretrained_qwen3.config)

        # Just verify that we got a valid builder config
        assert isinstance(result, BridgeGPTModelConfig)

    def test_model_config_without_tie_embeddings(self, qwen3_config):
        """Test the config mapping when tie_word_embeddings is not present."""
        # Remove tie_word_embeddings from config
        config_dict = qwen3_config.to_dict()
        del config_dict["tie_word_embeddings"]
        config = Qwen2Config(**config_dict)

        mock_pretrained = Mock(spec=PreTrainedCausalLM)
        mock_pretrained.config = config
        mock_pretrained.model = Mock(spec=Qwen3ForCausalLM)
        mock_pretrained.model.dtype = torch.float32

        bridge = Qwen3Bridge()
        result = bridge.hf_config_to_model_config(mock_pretrained.config)

        # Should default to False when tie_word_embeddings is not present
        assert result.share_embeddings_and_output_weights == False

    def test_mapping_registry_implementation(self, mock_pretrained_qwen3):
        """Test that mapping_registry returns a proper MegatronMappingRegistry."""
        bridge = Qwen3Bridge()

        # Get the mapping registry
        mapping_registry = bridge.mapping_registry()

        # Check it's not None
        assert mapping_registry is not None
        # Check it has param mappings (they are passed as args to __init__)
        # The mapping registry should have embedding, layer norm, attention, and MLP mappings
        # We can't directly access _param_mappings, but we know it was created with them

    def test_model_config_make_vocab_size_divisible_by(self, mock_pretrained_qwen3):
        """Test make_vocab_size_divisible_by calculation."""
        bridge = Qwen3Bridge()

        result = bridge.hf_config_to_model_config(mock_pretrained_qwen3.config)

        # The method should calculate a reasonable divisor based on vocab size
        assert hasattr(result, "make_vocab_size_divisible_by")
        assert result.make_vocab_size_divisible_by > 0


class TestAutoBridgeIntegration:
    """Integration tests for AutoBridge with Qwen3 models."""

    @pytest.fixture
    def qwen3_configs(self):
        """Different Qwen3 model configurations for testing."""
        return {
            "qwen3-600m": {
                "architectures": ["Qwen3ForCausalLM"],
                "model_type": "qwen2",
                "hidden_size": 1024,
                "num_hidden_layers": 28,
                "num_attention_heads": 16,
                "num_key_value_heads": 8,
                "intermediate_size": 3072,
                "vocab_size": 151936,
                "max_position_embeddings": 40960,
                "rope_parameters": {"rope_type": "default", "rope_theta": 1000000.0},
                "rms_norm_eps": 1e-06,
                "tie_word_embeddings": True,
            },
            "qwen3-1p7b": {
                "architectures": ["Qwen3ForCausalLM"],
                "model_type": "qwen2",
                "hidden_size": 2048,
                "num_hidden_layers": 28,
                "num_attention_heads": 16,
                "num_key_value_heads": 8,
                "intermediate_size": 6144,
                "vocab_size": 151936,
                "max_position_embeddings": 40960,
                "rope_parameters": {"rope_type": "default", "rope_theta": 1000000.0},
                "rms_norm_eps": 1e-06,
                "tie_word_embeddings": True,
            },
            "qwen3-8b": {
                "architectures": ["Qwen3ForCausalLM"],
                "model_type": "qwen2",
                "hidden_size": 4096,
                "num_hidden_layers": 36,
                "num_attention_heads": 32,
                "num_key_value_heads": 8,
                "intermediate_size": 12288,
                "vocab_size": 151936,
                "max_position_embeddings": 40960,
                "rope_parameters": {"rope_type": "default", "rope_theta": 1000000.0},
                "rms_norm_eps": 1e-06,
                "tie_word_embeddings": False,
            },
        }

    def create_mock_model_files(self, config_dict, save_dir):
        """Create mock model files in a directory."""
        import json

        # Save config
        config_path = Path(save_dir) / "config.json"
        with open(config_path, "w") as f:
            json.dump(config_dict, f, indent=2)

        # Create a dummy safetensors index file
        index_path = Path(save_dir) / "model.safetensors.index.json"
        index_data = {
            "metadata": {"total_size": 1000000},
            "weight_map": {
                "model.embed_tokens.weight": "model-00001-of-00001.safetensors",
                "model.layers.0.self_attn.q_proj.weight": "model-00001-of-00001.safetensors",
            },
        }
        with open(index_path, "w") as f:
            json.dump(index_data, f, indent=2)

        # Create tokenizer files
        tokenizer_config = {
            "tokenizer_class": "Qwen2Tokenizer",
            "model_max_length": config_dict["max_position_embeddings"],
        }
        tokenizer_path = Path(save_dir) / "tokenizer_config.json"
        with open(tokenizer_path, "w") as f:
            json.dump(tokenizer_config, f, indent=2)

        # Create dummy tokenizer.json
        tokenizer_json_path = Path(save_dir) / "tokenizer.json"
        tokenizer_data = {"version": "1.0", "model": {"type": "BPE"}}
        with open(tokenizer_json_path, "w") as f:
            json.dump(tokenizer_data, f, indent=2)

    @patch("megatron.bridge.models.conversion.auto_bridge.PreTrainedCausalLM.from_pretrained")
    @patch("transformers.AutoConfig.from_pretrained")
    def test_from_pretrained_with_temp_dir(self, mock_autoconfig, mock_pretrained, qwen3_configs):
        """Test AutoBridge.from_hf_pretrained with temporary directory."""
        with tempfile.TemporaryDirectory() as temp_dir:
            # Test with Qwen3 1.7B config
            config_dict = qwen3_configs["qwen3-1p7b"]
            self.create_mock_model_files(config_dict, temp_dir)

            # Mock the config loading
            config = Qwen2Config(**config_dict)
            mock_autoconfig.return_value = config

            # Mock the pretrained model
            mock_model = Mock(spec=PreTrainedCausalLM)
            mock_model.config = config
            mock_model.model_name_or_path = temp_dir
            mock_pretrained.return_value = mock_model

            # Create bridge from the temp directory
            bridge = AutoBridge.from_hf_pretrained(temp_dir)

            # Verify
            assert isinstance(bridge, AutoBridge)
            assert bridge.hf_pretrained == mock_model
            mock_autoconfig.assert_called_once_with(temp_dir, trust_remote_code=False)
            mock_pretrained.assert_called_once_with(temp_dir)

    @patch("megatron.bridge.models.conversion.auto_bridge.PreTrainedCausalLM.from_pretrained")
    @patch("transformers.AutoConfig.from_pretrained")
    def test_from_pretrained_multiple_models(self, mock_autoconfig, mock_pretrained, qwen3_configs):
        """Test AutoBridge.from_hf_pretrained with different Qwen3 model configs."""
        for model_name, config_dict in qwen3_configs.items():
            with tempfile.TemporaryDirectory() as temp_dir:
                self.create_mock_model_files(config_dict, temp_dir)

                # Mock the config loading
                config = Qwen2Config(**config_dict)
                mock_autoconfig.return_value = config

                # Mock the pretrained model
                mock_model = Mock(spec=PreTrainedCausalLM)
                mock_model.config = config
                mock_model.model_name_or_path = temp_dir
                mock_pretrained.return_value = mock_model

                # Create bridge
                bridge = AutoBridge.from_hf_pretrained(temp_dir, torch_dtype=torch.float16)

                # Verify
                assert isinstance(bridge, AutoBridge)

                # The builder config carries the model-specific settings
                model_config = bridge.get_model_config()
                assert isinstance(model_config, BridgeGPTModelConfig)
                assert model_config.num_layers == config_dict["num_hidden_layers"]

                # Clear mocks for next iteration
                mock_autoconfig.reset_mock()
                mock_pretrained.reset_mock()

    @patch("megatron.bridge.models.conversion.auto_bridge.PreTrainedCausalLM.from_pretrained")
    @patch("transformers.AutoConfig.from_pretrained")
    def test_from_pretrained_with_kwargs(self, mock_autoconfig, mock_pretrained, qwen3_configs):
        """Test AutoBridge.from_hf_pretrained with various kwargs."""
        with tempfile.TemporaryDirectory() as temp_dir:
            config_dict = qwen3_configs["qwen3-8b"]
            self.create_mock_model_files(config_dict, temp_dir)

            # Mock the config loading
            config = Qwen2Config(**config_dict)
            mock_autoconfig.return_value = config

            # Mock the pretrained model
            mock_model = Mock(spec=PreTrainedCausalLM)
            mock_model.config = config
            mock_pretrained.return_value = mock_model

            # Test with various kwargs
            kwargs = {
                "torch_dtype": torch.bfloat16,
                "device_map": "auto",
                "trust_remote_code": True,
                "attn_implementation": "flash_attention_2",
            }

            _ = AutoBridge.from_hf_pretrained(temp_dir, **kwargs)

            # Verify kwargs were passed through
            mock_pretrained.assert_called_once_with(temp_dir, **kwargs)

    def test_supports_qwen3_architectures(self, qwen3_configs):
        """Test that AutoBridge.supports correctly identifies Qwen3 models."""
        for model_name, config_dict in qwen3_configs.items():
            config = Qwen2Config(**config_dict)
            assert AutoBridge.supports(config) == True

        # Test non-causal LM architecture
        non_causal_config = Mock()
        non_causal_config.architectures = ["Qwen2Model"]  # Not ForCausalLM
        assert AutoBridge.supports(non_causal_config) == False


class TestQwen3BridgeMTPMapping:
    """Tests for MTP (Multi-Token Prediction) weight mappings in Qwen3Bridge.

    Covers the regression reported in GitHub issue #3348 where
    AutoBridge.export_ckpt() silently dropped all MTP parameters because
    Qwen3Bridge had no megatron_to_hf mappings for any mtp.* keys.
    """

    # All Megatron-side MTP parameter patterns exactly as stored in the registry.
    # Derived from the WARNING lines in issue #3348 plus the full MTP
    # parameter set seen in Qwen3NextBridge (which already had MTP support).
    # Note: QKVMapping uses a wildcard pattern (mtp.layers.*) while all
    # AutoMapping / GatedMLPMapping entries use a concrete index (mtp.layers.0).
    EXPECTED_MTP_MEGATRON_PARAMS: tuple = (
        "mtp.layers.0.eh_proj.weight",
        "mtp.layers.0.enorm.weight",
        "mtp.layers.0.hnorm.weight",
        "mtp.layers.0.final_layernorm.weight",
        "mtp.layers.0.mtp_model_layer.self_attention.linear_qkv.layer_norm_weight",
        "mtp.layers.0.mtp_model_layer.self_attention.q_layernorm.weight",
        "mtp.layers.0.mtp_model_layer.self_attention.k_layernorm.weight",
        "mtp.layers.0.mtp_model_layer.self_attention.linear_proj.weight",
        # QKVMapping stores a wildcard pattern, not a concrete layer index
        "mtp.layers.*.mtp_model_layer.self_attention.linear_qkv.weight",
        "mtp.layers.0.mtp_model_layer.mlp.linear_fc1.layer_norm_weight",
        "mtp.layers.0.mtp_model_layer.mlp.linear_fc1.weight",
        "mtp.layers.0.mtp_model_layer.mlp.linear_fc2.weight",
    )

    def _get_all_megatron_params(self, mapping_registry):
        """Return the set of Megatron parameter patterns as stored in the registry."""
        return {mapping.megatron_param for mapping in mapping_registry.get_all_mappings()}

    def test_mtp_params_are_registered(self):
        """All MTP Megatron parameter patterns must appear in the mapping registry."""
        bridge = Qwen3Bridge()
        registry = bridge.mapping_registry()
        registered = self._get_all_megatron_params(registry)

        missing = [p for p in self.EXPECTED_MTP_MEGATRON_PARAMS if p not in registered]
        assert not missing, (
            f"Qwen3Bridge.mapping_registry() is missing MTP mappings for: {missing}\n"
            "These parameters are silently dropped during AutoBridge.export_ckpt() "
            "when mtp_num_layers >= 1 (see issue #3348)."
        )


def _small_qwen3_config(**kwargs) -> Qwen3Config:
    values = dict(
        architectures=["Qwen3ForCausalLM"],
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        max_position_embeddings=4096,
        vocab_size=128,
    )
    values.update(kwargs)
    return Qwen3Config(**values)


class TestQwen3RopeScaling:
    """RoPE settings either convert to the same rotary embedding as Transformers or raise."""

    def test_linear_scaling_matches_hf_rotary_angles(self):
        from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding

        from megatron.core.models.common.embeddings.rotary_pos_embedding import RotaryEmbedding

        config = _small_qwen3_config(rope_scaling={"rope_type": "linear", "factor": 4.0})
        model_config = Qwen3Bridge().hf_config_to_model_config(config)
        assert model_config.position_embedding_type == "rope"
        assert model_config.seq_len_interpolation_factor == 4.0

        positions = 64
        hf_cos, hf_sin = Qwen3RotaryEmbedding(config)(
            torch.zeros(1, positions, config.head_dim), torch.arange(positions).unsqueeze(0)
        )
        # The rotary embedding Megatron Core's GPT model builds from this config.
        rotary = RotaryEmbedding(
            kv_channels=model_config.kv_channels,
            rotary_percent=model_config.rotary_percent,
            seq_len_interpolation_factor=model_config.seq_len_interpolation_factor,
            rotary_base=model_config.rotary_base,
            use_cpu_initialization=True,
        )
        # get_emb repeats these frequencies over both halves of the head (non-interleaved RoPE).
        freqs = rotary.get_freqs_non_repeated(positions)
        angles = torch.cat((freqs, freqs), dim=-1)
        torch.testing.assert_close(angles.cos(), hf_cos[0], rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(angles.sin(), hf_sin[0], rtol=1e-6, atol=1e-6)

    def test_linear_scaling_exports_as_linear(self):
        config = _small_qwen3_config(rope_scaling={"rope_type": "linear", "factor": 4.0})
        model_config = Qwen3Bridge().hf_config_to_model_config(config)

        exported = Qwen3Bridge.megatron_to_hf_config(model_config)

        assert exported["rope_scaling"] == {"rope_type": "linear", "factor": 4.0}

    @pytest.mark.parametrize(
        "rope_scaling",
        [
            {"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 1024},
            {
                "rope_type": "yarn",
                "factor": 4.0,
                "original_max_position_embeddings": 1024,
                "attention_factor": 0.1 * math.log(4.0) + 1.0,
            },
            {
                "rope_type": "yarn",
                "factor": 4.0,
                "original_max_position_embeddings": 1024,
                "mscale": 0.707,
                "mscale_all_dim": 0.707,
            },
        ],
        ids=["default_attention_factor", "explicit_default_attention_factor", "mscale_pair"],
    )
    def test_yarn_attention_factors_megatron_core_applies_convert(self, rope_scaling):
        model_config = Qwen3Bridge().hf_config_to_model_config(
            _small_qwen3_config(rope_scaling=rope_scaling)
        )

        assert model_config.position_embedding_type == "yarn"

    @pytest.mark.parametrize(
        "rope_scaling",
        [
            {
                "rope_type": "yarn",
                "factor": 4.0,
                "original_max_position_embeddings": 1024,
                "attention_factor": 1.5,
            },
            {
                "rope_type": "yarn",
                "factor": 4.0,
                "original_max_position_embeddings": 1024,
                "mscale": 2.0,
                "mscale_all_dim": 0.0,
            },
        ],
        ids=["explicit_attention_factor", "mscale_without_mscale_all_dim"],
    )
    def test_yarn_attention_factors_megatron_core_cannot_apply_raise(self, rope_scaling):
        with pytest.raises(ValueError, match="YaRN attention factor"):
            Qwen3Bridge().hf_config_to_model_config(_small_qwen3_config(rope_scaling=rope_scaling))

    def test_rope_types_megatron_core_cannot_apply_raise(self):
        config = _small_qwen3_config(rope_scaling={"rope_type": "dynamic", "factor": 2.0})

        with pytest.raises(ValueError, match="Unsupported RoPE type 'dynamic'"):
            Qwen3Bridge().hf_config_to_model_config(config)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Builds a Megatron model on GPU.")
class TestQwen3MTPParameterNames:
    """A built model's MTP parameter names resolve to mappings, or conversion rejects them."""

    def setup_method(self, method):
        Utils.initialize_model_parallel(1, 1)
        # Building without weights initializes them, which needs the model-parallel RNG.
        model_parallel_cuda_manual_seed(123)

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    def _mtp_parameter_names(self, *, transformer_impl, mtp_num_layers, mtp_use_repeated_layer):
        bridge = AutoBridge.from_hf_config(_small_qwen3_config(dtype="bfloat16"))
        model_config = bridge.get_model_config()
        model_config.transformer_impl = transformer_impl
        model_config.mtp_num_layers = mtp_num_layers
        model_config.mtp_use_repeated_layer = mtp_use_repeated_layer
        (model,) = bridge.get_model(model_config, load_weights=False, wrap_with_ddp=False)
        names = [name.removeprefix("module.") for name, _ in model.named_parameters()]
        return [name for name in names if name.startswith("mtp.")]

    @pytest.mark.parametrize("transformer_impl", ["transformer_engine", "local"])
    @pytest.mark.parametrize(
        "mtp_num_layers,mtp_use_repeated_layer", [(1, False), (2, True)], ids=["one", "shared"]
    )
    def test_one_mtp_layer_or_a_shared_one_converts(
        self, transformer_impl, mtp_num_layers, mtp_use_repeated_layer
    ):
        names = self._mtp_parameter_names(
            transformer_impl=transformer_impl,
            mtp_num_layers=mtp_num_layers,
            mtp_use_repeated_layer=mtp_use_repeated_layer,
        )
        registry = Qwen3Bridge().mapping_registry()

        assert names
        assert {name: registry.megatron_to_hf_lookup(name) is not None for name in names} == {
            name: True for name in names
        }

    def test_a_second_independent_mtp_layer_is_rejected(self):
        names = self._mtp_parameter_names(
            transformer_impl="transformer_engine", mtp_num_layers=2, mtp_use_repeated_layer=False
        )
        bridge = Qwen3Bridge()

        assert any(name.startswith("mtp.layers.1.") for name in names)
        with pytest.raises(ValueError, match="No mapping found") as error:
            bridge._validate_conversion_mappings(bridge.mapping_registry(), names)
        assert "mtp.layers.1." in str(error.value)
        assert "mtp.layers.0." not in str(error.value)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Builds a Megatron model on GPU.")
class TestQwen3WeightRoundTrip:
    """HF -> Megatron -> HF weight round trip through Megatron-LM's GPT builder."""

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    @pytest.mark.parametrize("tie_word_embeddings", [False, True], ids=["untied", "tied"])
    @pytest.mark.parametrize("tensor_model_parallel_size", [1, 2], ids=["tp1", "tp2"])
    def test_hf_weights_round_trip_exactly(
        self, tmp_path_dist_ckpt, tensor_model_parallel_size, tie_word_embeddings
    ):
        if Utils.world_size % tensor_model_parallel_size:
            pytest.skip(f"Needs a multiple of {tensor_model_parallel_size} ranks.")
        Utils.initialize_model_parallel(tensor_model_parallel_size, 1)
        config = Qwen3Config(
            architectures=["Qwen3ForCausalLM"],
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=32,
            max_position_embeddings=256,
            vocab_size=128,
            tie_word_embeddings=tie_word_embeddings,
        )
        torch.manual_seed(1234)
        hf_model = Qwen3ForCausalLM(config).to(torch.bfloat16)
        with torch.no_grad():
            # Norm gains start at one; distinct gains expose a swapped or misplaced norm mapping.
            for name, parameter in hf_model.named_parameters():
                if name.endswith("norm.weight"):
                    parameter.normal_(1.0, 0.1)
        expected = {name: tensor.detach().cpu() for name, tensor in hf_model.state_dict().items()}
        if tie_word_embeddings:
            # The tied head is the embedding; the checkpoint stores it once.
            expected.pop("lm_head.weight")

        # Transformers saves only on rank 0 once torch.distributed is initialized, so every rank
        # reads the checkpoint from one shared directory.
        directory = f"qwen3_round_trip_tp{tensor_model_parallel_size}_{int(tie_word_embeddings)}"
        with TempNamedDir(tmp_path_dist_ckpt / directory) as hf_path:
            if torch.distributed.get_rank() == 0:
                hf_model.save_pretrained(hf_path)
            torch.distributed.barrier()
            bridge = AutoBridge.from_hf_pretrained(hf_path)
            model_config = bridge.get_model_config()
            model_config.tensor_model_parallel_size = tensor_model_parallel_size
            models = bridge.get_model(model_config, wrap_with_ddp=False)
            exported = {
                name: tensor
                for name, tensor in bridge.export_hf_weights(models, cpu=True, show_progress=False)
            }

        assert isinstance(models[0].model_config, BridgeGPTModelConfig)
        assert models[0].model_config.qk_layernorm is True
        assert set(exported) == set(expected)
        for name, tensor in exported.items():
            assert tensor.dtype == expected[name].dtype, name
            torch.testing.assert_close(tensor, expected[name], rtol=0, atol=0, msg=name)
