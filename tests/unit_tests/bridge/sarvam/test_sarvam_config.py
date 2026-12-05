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

# Adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/c9451327102e19cffb8f7702425160e37e78c9d5/tests/unit_tests/models/sarvam/test_sarvam_config.py
# and the pipeline-layout cases of tests/unit_tests/models/sarvam/test_sarvam_provider.py at the same commit.
# Source license: Apache-2.0.

"""Unit tests for the builder-backed Sarvam MoE model config."""

import pytest
import yaml
from transformers import PretrainedConfig

from megatron.bridge.models.common.base import ModelConfig
from megatron.bridge.models.conversion.checkpoint import load_model_config
from megatron.bridge.models.sarvam.sarvam_config import (
    SarvamMoEModelConfig,
    _get_sarvam_moe_pipeline_layout,
)
from megatron.bridge.models.sarvam.sarvam_moe_bridge import SarvamMoEBridge
from megatron.core.dist_checkpointing.core import CheckpointingConfig, save_config
from megatron.training.config.utils import serialize_value
from megatron.training.config.yaml_utils import safe_yaml_representers

_PP2_LAYOUT = [["embedding"] + ["decoder"] * 10, ["decoder"] * 9 + ["loss"]]
_PP4_LAYOUT = [
    ["embedding"] + ["decoder"] * 5,
    ["decoder"] * 5,
    ["decoder"] * 5,
    ["decoder"] * 4 + ["loss"],
]
_PP8_LAYOUT = [
    ["embedding"] + ["decoder"] * 3,
    ["decoder"] * 3,
    ["decoder"] * 3,
    ["decoder"] * 2,
    ["decoder"] * 2,
    ["decoder"] * 2,
    ["decoder"] * 2,
    ["decoder"] * 2 + ["loss"],
]


def _model_config(**overrides) -> SarvamMoEModelConfig:
    """Map a Sarvam 30B-shaped Hugging Face config to its builder config."""
    values = dict(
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
        vocab_size=262144,
        max_position_embeddings=131072,
        rope_theta=8_000_000,
        torch_dtype="float32",
    )
    values.update(overrides)
    return SarvamMoEBridge().hf_config_to_model_config(PretrainedConfig(**values))


def _save_run_config(model_config: ModelConfig, directory) -> None:
    """Write the model config as a torch_dist checkpoint's run_config.yaml."""
    with safe_yaml_representers():
        (directory / "run_config.yaml").write_text(
            yaml.safe_dump({"model": serialize_value(model_config)})
        )
    save_config(
        CheckpointingConfig(sharded_backend="torch_dist", sharded_backend_version=1), directory
    )


class TestSarvamMoEPipelineLayout:
    """The Sarvam MoE pipeline layout helper."""

    @pytest.mark.parametrize(
        ("pp", "expected_layout"), [(1, None), (2, _PP2_LAYOUT), (4, _PP4_LAYOUT), (8, _PP8_LAYOUT)]
    )
    def test_get_pipeline_layout_supported_sizes(self, pp, expected_layout):
        """The helper returns the known-good layouts for the supported PP sizes."""
        assert _get_sarvam_moe_pipeline_layout(pp) == expected_layout

    def test_get_pipeline_layout_returns_fresh_lists(self):
        """Callers may edit the layout they receive without changing the next one."""
        layout = _get_sarvam_moe_pipeline_layout(2)
        layout[0].append("decoder")

        assert _get_sarvam_moe_pipeline_layout(2) == _PP2_LAYOUT

    def test_get_pipeline_layout_invalid_pp(self):
        """Unsupported PP sizes raise a helpful error."""
        with pytest.raises(ValueError, match="Unsupported PP size 16"):
            _get_sarvam_moe_pipeline_layout(16)


class TestSarvamMoEModelConfigFinalize:
    """SarvamMoEModelConfig.finalize() applies Sarvam MoE's uneven pipeline layouts."""

    @pytest.mark.parametrize("pp", [2, 4, 8])
    def test_finalize_sets_pipeline_layout_when_pp_uneven(self, pp):
        model_config = _model_config()
        model_config.pipeline_model_parallel_size = pp

        model_config.finalize()

        assert model_config.pipeline_model_parallel_layout.input_data == (
            _get_sarvam_moe_pipeline_layout(pp)
        )
        assert model_config.num_layers_in_first_pipeline_stage is None

    def test_finalize_no_change_when_pp_is_one(self):
        model_config = _model_config()

        model_config.finalize()

        assert model_config.pipeline_model_parallel_layout is None

    def test_finalize_no_change_when_pp_evenly_divides(self):
        model_config = _model_config(num_hidden_layers=20)
        model_config.pipeline_model_parallel_size = 4

        model_config.finalize()

        assert model_config.pipeline_model_parallel_layout is None

    def test_finalize_raises_for_unsupported_uneven_pp(self):
        model_config = _model_config()
        model_config.pipeline_model_parallel_size = 3

        with pytest.raises(ValueError, match="Unsupported PP size 3"):
            model_config.finalize()

    def test_finalize_respects_explicit_pipeline_layout(self):
        custom_layout = [
            ["embedding"] + ["decoder"] * 7,
            ["decoder"] * 6,
            ["decoder"] * 6 + ["loss"],
        ]
        model_config = _model_config()
        model_config.pipeline_model_parallel_size = 3
        model_config.pipeline_model_parallel_layout = custom_layout

        model_config.finalize()

        assert model_config.pipeline_model_parallel_layout.input_data == custom_layout

    def test_finalize_respects_explicit_first_stage_size(self):
        model_config = _model_config()
        model_config.pipeline_model_parallel_size = 2
        model_config.num_layers_in_first_pipeline_stage = 9

        model_config.finalize()

        assert model_config.pipeline_model_parallel_layout is None
        assert model_config.num_layers_in_first_pipeline_stage == 9

    @pytest.mark.parametrize(
        ("account_for_embedding", "account_for_loss"),
        [(True, False), (False, True)],
        ids=["embedding", "loss"],
    )
    def test_finalize_respects_an_embedding_or_loss_pipeline_split(
        self, account_for_embedding, account_for_loss
    ):
        # Counting the embedding or the loss as a layer splits the 19 decoder layers evenly at PP2.
        model_config = _model_config()
        model_config.pipeline_model_parallel_size = 2
        model_config.account_for_embedding_in_pipeline_split = account_for_embedding
        model_config.account_for_loss_in_pipeline_split = account_for_loss

        model_config.finalize()

        assert model_config.pipeline_model_parallel_layout is None
        assert model_config.account_for_embedding_in_pipeline_split is account_for_embedding
        assert model_config.account_for_loss_in_pipeline_split is account_for_loss


class TestSarvamMoEModelConfigCheckpoint:
    """Saved run configs restore the Sarvam MoE builder config and its pipeline layout."""

    @pytest.mark.parametrize("pp", [1, 2])
    def test_run_config_round_trip(self, tmp_path, pp):
        model_config = _model_config()
        model_config.pipeline_model_parallel_size = pp
        model_config.finalize()
        expected_layout = _get_sarvam_moe_pipeline_layout(pp)

        _save_run_config(model_config, tmp_path)
        loaded, _ = load_model_config(str(tmp_path))

        assert type(loaded) is SarvamMoEModelConfig
        assert loaded.pipeline_model_parallel_layout == expected_layout
        assert loaded.moe_layer_freq == model_config.moe_layer_freq
        assert loaded.moe_router_score_function == "sigmoid"
        assert loaded.moe_router_num_groups is None
        loaded.finalize()
        if expected_layout is not None:
            assert loaded.pipeline_model_parallel_layout.input_data == expected_layout
