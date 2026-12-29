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

# Adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/c9451327102e19cffb8f7702425160e37e78c9d5/tests/unit_tests/models/sarvam/test_sarvam_autobridge.py
# Source license: Apache-2.0.

"""Unit tests for AutoBridge integration/validation for Sarvam architectures."""

import json
import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest
from transformers import PretrainedConfig

from megatron.bridge.models import AutoBridge
from megatron.bridge.models.gpt.model_config import BridgeGPTMLAModelConfig
from megatron.bridge.models.hf_pretrained.causal_lm import PreTrainedCausalLM
from megatron.bridge.models.sarvam.sarvam_config import SarvamMoEModelConfig

# The architecture fields of sarvamai/sarvam-30b's config.json.
_SARVAM_MOE_FIELDS = {
    "num_hidden_layers": 19,
    "hidden_size": 4096,
    "intermediate_size": 8192,
    "moe_intermediate_size": 1024,
    "num_attention_heads": 64,
    "num_key_value_heads": 4,
    "head_dim": 64,
    "num_experts": 128,
    "num_experts_per_tok": 6,
    "num_shared_experts": 1,
    "first_k_dense_replace": 1,
    "n_group": 1,
    "topk_group": 1,
    "vocab_size": 262144,
    "max_position_embeddings": 131072,
    "rope_theta": 8000000,
    "torch_dtype": "float32",
}

# The architecture fields of sarvamai/sarvam-105b's config.json.
_SARVAM_MLA_FIELDS = {
    "num_hidden_layers": 32,
    "hidden_size": 4096,
    "intermediate_size": 16384,
    "moe_intermediate_size": 2048,
    "num_attention_heads": 64,
    "num_experts": 128,
    "num_experts_per_tok": 8,
    "num_shared_experts": 1,
    "first_k_dense_replace": 1,
    "kv_lora_rank": 512,
    "qk_nope_head_dim": 128,
    "qk_rope_head_dim": 64,
    "v_head_dim": 128,
    "head_dim": 576,
    "vocab_size": 262144,
    "max_position_embeddings": 131072,
    "rope_theta": 10000.0,
    "torch_dtype": "float32",
}


class TestAutoBridgeSarvamConfigValidation:
    def _write_minimal_model_dir(self, config_dict, save_dir: str) -> None:
        config_path = Path(save_dir) / "config.json"
        with open(config_path, "w") as f:
            json.dump(config_dict, f, indent=2)

        # minimal safetensors index to resemble HF layout (not used directly in these unit tests)
        index_path = Path(save_dir) / "model.safetensors.index.json"
        with open(index_path, "w") as f:
            json.dump({"metadata": {"total_size": 1}, "weight_map": {}}, f, indent=2)

    @pytest.mark.parametrize("architecture", ["SarvamMoEForCausalLM", "SarvamMLAForCausalLM"])
    @patch("megatron.bridge.models.conversion.auto_bridge.PreTrainedCausalLM.from_pretrained")
    @patch("megatron.bridge.models.conversion.auto_bridge.safe_load_config_with_retry")
    def test_from_pretrained_with_temp_dir(
        self, mock_safe_load_cfg, mock_from_pretrained, architecture
    ):
        with tempfile.TemporaryDirectory() as temp_dir:
            cfg_dict = {
                "architectures": [architecture],
                "auto_map": {"AutoModelForCausalLM": f"modeling_sarvam.{architecture}"},
            }
            self._write_minimal_model_dir(cfg_dict, temp_dir)

            config = PretrainedConfig(**cfg_dict)
            mock_safe_load_cfg.return_value = config

            # Must be a real PreTrainedCausalLM instance to satisfy AutoBridge's isinstance checks.
            # Note: we cannot call PreTrainedCausalLM.from_pretrained here because it is patched in this test.
            hf_model = PreTrainedCausalLM(model_name_or_path=temp_dir)
            hf_model.config = config
            mock_from_pretrained.return_value = hf_model

            bridge = AutoBridge.from_hf_pretrained(temp_dir)

            assert isinstance(bridge, AutoBridge)
            assert bridge.hf_pretrained == hf_model

            mock_safe_load_cfg.assert_called_once_with(temp_dir, trust_remote_code=False)
            mock_from_pretrained.assert_called_once_with(temp_dir)

    @pytest.mark.parametrize(
        ("architecture", "fields", "model_config_class"),
        [
            ("SarvamMoEForCausalLM", _SARVAM_MOE_FIELDS, SarvamMoEModelConfig),
            ("SarvamMLAForCausalLM", _SARVAM_MLA_FIELDS, BridgeGPTMLAModelConfig),
        ],
    )
    @patch("megatron.bridge.models.conversion.auto_bridge.PreTrainedCausalLM.from_pretrained")
    @patch("megatron.bridge.models.conversion.auto_bridge.safe_load_config_with_retry")
    def test_from_pretrained_get_model_config_dispatches_to_sarvam_bridge(
        self, mock_safe_load_cfg, mock_from_pretrained, architecture, fields, model_config_class
    ):
        with tempfile.TemporaryDirectory() as temp_dir:
            cfg_dict = {
                "architectures": [architecture],
                "auto_map": {"AutoModelForCausalLM": f"modeling_sarvam_moe.{architecture}"},
                **fields,
            }
            self._write_minimal_model_dir(cfg_dict, temp_dir)

            config = PretrainedConfig(**cfg_dict)
            mock_safe_load_cfg.return_value = config
            hf_model = PreTrainedCausalLM(model_name_or_path=temp_dir)
            hf_model.config = config
            mock_from_pretrained.return_value = hf_model

            model_config = AutoBridge.from_hf_pretrained(temp_dir).get_model_config()

            assert type(model_config) is model_config_class
            assert model_config.num_layers == fields["num_hidden_layers"]
            assert model_config.num_moe_experts == fields["num_experts"]
            assert model_config.extra_checkpoint_metadata["hf_model_id"] == temp_dir
