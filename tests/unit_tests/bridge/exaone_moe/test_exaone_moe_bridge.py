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

# Adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/98c67c6336235e790d7cd3c5b48b58f8b57baf32/tests/unit_tests/models/exaone_moe/test_exaone_moe_bridge.py
# Source license: Apache-2.0.

"""Unit tests for the builder-backed K-EXAONE bridge."""

import inspect
import json
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from transformers import ExaoneMoeConfig

from megatron.bridge.models import AutoBridge
from megatron.bridge.models.conversion.model_bridge import get_model_bridge
from megatron.bridge.models.exaone.exaone_moe.exaone_moe_bridge import ExaoneMoeBridge
from megatron.bridge.models.exaone.exaone_moe.exaone_moe_config import (
    SLIDING_WINDOW_CP_COMM_TYPES,
    ExaoneMoeModelConfig,
    ExaoneMoeTransformerConfig,
)
from megatron.bridge.models.exaone.exaone_moe.modeling_exaone_moe.layer_spec import (
    ExaoneMoeDecoderLayer,
    _layer_specific_config,
    build_exaone_moe_layer_spec,
    build_exaone_moe_mtp_layer_spec,
)
from megatron.core.transformer.mlp import MLP
from megatron.core.transformer.transformer_block import TransformerBlockSubmodules
from megatron.training.models.gpt import mtp_block_spec


def _make_config(**overrides) -> SimpleNamespace:
    values = {
        "num_hidden_layers": 4,
        "hidden_size": 256,
        "intermediate_size": 768,
        "moe_intermediate_size": 128,
        "num_attention_heads": 8,
        "num_key_value_heads": 2,
        "head_dim": 32,
        "num_experts": 8,
        "num_experts_per_tok": 2,
        "n_group": 4,
        "topk_group": 1,
        "routed_scaling_factor": 2.5,
        "scoring_func": "sigmoid",
        "num_shared_experts": 1,
        "mlp_layer_types": ["dense", "sparse", "sparse", "sparse"],
        "initializer_range": 0.02,
        "rms_norm_eps": 1e-5,
        "vocab_size": 153600,
        "max_position_embeddings": 4096,
        "attention_dropout": 0.0,
        "tie_word_embeddings": False,
        "torch_dtype": "bfloat16",
        "rope_parameters": {"rope_type": "default", "rope_theta": 1000000.0},
        "sliding_window": 1024,
        "layer_types": ["sliding_attention", "full_attention"] * 2,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _make_k_exaone_2_0_config(**overrides) -> SimpleNamespace:
    """K-EXAONE 2.0 layout: dense-first MoE, per-layer windows and clamps, one repeated MTP layer."""
    values = {
        "layer_types": [
            "full_attention",
            "sliding_attention",
            "sliding_attention",
            "full_attention",
        ],
        "sliding_windows": [0, 4096, 128, 0],
        "mlp_layer_types": ["dense", "dense", "sparse", "sparse"],
        "swiglu_limits": [0.0, 0.0, 7.0, 7.0],
        "num_nextn_predict_layers": 1,
        "mtp_num_speculative_steps": 4,
        "mtp_layer_types": ["sliding_attention"],
        "mtp_sliding_windows": [128],
        "mtp_loss_scaling_factor": 0.05,
        "topk_method": "noaux_tc",
    }
    values.update(overrides)
    return _make_config(**values)


def _release_k_exaone_236b_config() -> dict:
    """config.json of LGAI-EXAONE/K-EXAONE-236B-A23B at revision 61e6d578eb10."""
    num_layers = 48
    layer_types = [
        "full_attention" if index % 4 == 3 else "sliding_attention" for index in range(num_layers)
    ]
    return {
        "architectures": ["ExaoneMoeForCausalLM"],
        "attention_dropout": 0.0,
        "bos_token_id": 1,
        "dtype": "bfloat16",
        "eos_token_id": 53,
        "first_k_dense_replace": 1,
        "head_dim": 128,
        "hidden_act": "silu",
        "hidden_size": 6144,
        "initializer_range": 0.02,
        "intermediate_size": 18432,
        "is_moe_layer": [index >= 1 for index in range(num_layers)],
        "layer_types": layer_types,
        "max_position_embeddings": 262144,
        "mlp_layer_types": ["dense" if index < 1 else "sparse" for index in range(num_layers)],
        "model_type": "exaone_moe",
        "moe_intermediate_size": 2048,
        "mtp_layer_types": ["full_attention"],
        "mtp_sliding_windows": [0],
        "n_group": 1,
        "norm_topk_prob": True,
        "num_attention_heads": 64,
        "num_experts": 128,
        "num_experts_per_tok": 8,
        "num_hidden_layers": num_layers,
        "num_key_value_heads": 8,
        "num_nextn_predict_layers": 1,
        "num_shared_experts": 1,
        "pad_token_id": 0,
        "rms_norm_eps": 1e-05,
        "rope_parameters": {"rope_theta": 1000000, "rope_type": "default"},
        "routed_scaling_factor": 2.5,
        "scoring_func": "sigmoid",
        "sliding_window": 128,
        "sliding_window_pattern": "LLLG",
        "sliding_windows": [0 if kind == "full_attention" else 128 for kind in layer_types],
        "tie_word_embeddings": False,
        "tokenizer_class": "GPT2Tokenizer",
        "topk_group": 1,
        "transformers_version": "5.1.0",
        "use_cache": True,
        "vocab_size": 153600,
    }


def _release_k_exaone_2_0_config() -> dict:
    """config.json of LGAI-EXAONE/K-EXAONE-2.0-750B-A37B at revision fec0c8dd25fd."""
    num_layers = 78

    def is_full(index: int) -> bool:
        return index == 0 or (index >= 5 and (index - 1) % 4 == 0)

    return {
        "architectures": ["ExaoneMoeForCausalLM"],
        "attention_dropout": 0.0,
        "bos_token_id": 1,
        "dtype": "bfloat16",
        "eos_token_id": 53,
        "head_dim": 128,
        "hidden_act": "silu",
        "hidden_size": 6144,
        "initializer_range": 0.02,
        "intermediate_size": 18432,
        "layer_types": [
            "full_attention" if is_full(index) else "sliding_attention"
            for index in range(num_layers)
        ],
        "max_position_embeddings": 262144,
        "mlp_layer_types": ["dense" if index < 2 else "sparse" for index in range(num_layers)],
        "model_type": "exaone_moe",
        "moe_intermediate_size": 2048,
        "mtp_layer_types": ["sliding_attention"],
        "mtp_sliding_windows": [128],
        "mtp_loss_scaling_factor": 0.05,
        "mtp_num_speculative_steps": 4,
        "n_group": 1,
        "norm_topk_prob": True,
        "num_attention_heads": 64,
        "num_experts": 256,
        "num_experts_per_tok": 8,
        "num_hidden_layers": num_layers,
        "num_key_value_heads": 8,
        "num_nextn_predict_layers": 1,
        "num_shared_experts": 1,
        "pad_token_id": 0,
        "rms_norm_eps": 1e-05,
        "rope_parameters": {"rope_theta": 1000000, "rope_type": "default"},
        "routed_scaling_factor": 2.5,
        "scoring_func": "sigmoid",
        "sliding_windows": [
            0 if is_full(index) else (4096 if index == 1 else 128) for index in range(num_layers)
        ],
        "swiglu_limits": [7.0 if index >= 62 else 0.0 for index in range(num_layers)],
        "tie_word_embeddings": False,
        "tokenizer_class": "GPT2Tokenizer",
        "topk_group": 1,
        "topk_method": "noaux_tc",
        "transformers_version": "5.9.0",
        "use_cache": True,
        "vocab_size": 153600,
    }


def _write_run_config(model_config: ExaoneMoeModelConfig, path) -> None:
    """Write ``model_config`` to run_config.yaml as MLM's checkpoint saver does."""
    from megatron.bridge.models.conversion import checkpoint as checkpoint_module
    from megatron.training.config import (
        CheckpointConfig,
        InferenceConfigContainer,
        InferenceSetupConfig,
    )

    run_config = InferenceConfigContainer(
        model=model_config,
        inference=InferenceSetupConfig(),
        checkpoint=CheckpointConfig(save=str(path), save_optim=False, save_rng=False),
    )
    run_config.to_yaml(checkpoint_module.get_checkpoint_run_config_filename(str(path)))


@contextmanager
def _as_distributed_checkpoint():
    """The loaders expect a torch_dist checkpoint; these tests only exercise its config path."""
    from megatron.bridge.models.conversion import checkpoint as checkpoint_module

    with patch.object(
        checkpoint_module.dist_checkpointing, "check_is_distributed_checkpoint", return_value=True
    ):
        yield


def _exported_config(model_config: ExaoneMoeModelConfig, reference: dict, path) -> dict:
    """The config that the conversion CLI exports for ``model_config`` against ``reference``."""
    hf_dir, checkpoint_dir = path / "hf", path / "checkpoint"
    hf_dir.mkdir()
    checkpoint_dir.mkdir()
    (hf_dir / "config.json").write_text(json.dumps(reference))
    _write_run_config(model_config, checkpoint_dir)
    with _as_distributed_checkpoint():
        bridge = AutoBridge.from_auto_config(checkpoint_dir, hf_dir)
    exported = bridge.hf_pretrained.to_dict()
    exported.pop("_name_or_path")
    return exported


def _mlp_is_dense(layer_spec) -> bool:
    return getattr(layer_spec.submodules.mlp, "func", None) == MLP.as_mlp_submodule


class TestExaoneMoeBridge:
    @pytest.mark.parametrize("architecture", ["ExaoneMoeForCausalLM", "ExaoneMoEForCausalLM"])
    def test_autobridge_registration(self, architecture):
        config = _make_config(architectures=[architecture], model_type="exaone_moe")

        assert AutoBridge.supports(config)
        AutoBridge._validate_config(config, "LGAI-EXAONE/K-EXAONE-236B-A23B")
        assert isinstance(get_model_bridge(architecture, hf_config=config), ExaoneMoeBridge)

    def test_top_level_model_registration(self):
        from megatron.bridge.models import ExaoneMoeBridge as RegisteredExaoneMoeBridge

        assert RegisteredExaoneMoeBridge is ExaoneMoeBridge

    def test_model_config_maps_hf_config(self):
        model_config = ExaoneMoeBridge().hf_config_to_model_config(_make_config())

        assert isinstance(model_config, ExaoneMoeModelConfig)
        assert model_config.num_layers == 4
        assert model_config.hidden_size == 256
        assert model_config.ffn_hidden_size == 768
        assert model_config.moe_ffn_hidden_size == 128
        assert model_config.num_attention_heads == 8
        assert model_config.num_query_groups == 2
        assert model_config.kv_channels == 32
        assert model_config.num_moe_experts == 8
        assert model_config.moe_router_topk == 2
        assert model_config.moe_router_num_groups == 4
        assert model_config.moe_router_group_topk == 1
        assert model_config.moe_router_topk_scaling_factor == 2.5
        assert model_config.moe_router_score_function == "sigmoid"
        assert model_config.moe_shared_expert_intermediate_size == 128
        assert model_config.params_dtype == torch.bfloat16
        assert model_config.bf16 is True
        assert model_config.fp16 is False
        assert model_config.share_embeddings_and_output_weights is False
        assert model_config.rope_scaling is False
        assert model_config.moe_layer_freq == [0, 1, 1, 1]
        assert model_config.no_rope_freq == [0, 1, 0, 1]
        assert model_config.window_attn_skip_freq == [1, 0, 1, 0]
        assert model_config.window_size == (1023, 0)

    def test_model_config_uses_only_mlp_layer_types_for_moe_schedule(self):
        model_config = ExaoneMoeBridge().hf_config_to_model_config(
            _make_config(
                mlp_layer_types=["dense", "sparse", "sparse", "dense"],
                is_moe_layer=[True, False, True, False],
                first_k_dense_replace=2,
            )
        )

        assert model_config.moe_layer_freq == [0, 1, 1, 0]

    @pytest.mark.parametrize(
        ("config_overrides", "expected"),
        [
            (
                {
                    "mlp_layer_types": None,
                    "is_moe_layer": [False, True, False, True],
                    "first_k_dense_replace": 2,
                },
                [0, 1, 0, 1],
            ),
            ({"mlp_layer_types": None, "first_k_dense_replace": 2}, [0, 0, 1, 1]),
        ],
    )
    def test_model_config_supports_legacy_moe_layer_schedules(self, config_overrides, expected):
        model_config = ExaoneMoeBridge().hf_config_to_model_config(_make_config(**config_overrides))

        assert model_config.moe_layer_freq == expected

    def test_model_config_uses_sliding_window_fallback(self):
        model_config = ExaoneMoeBridge().hf_config_to_model_config(
            _make_config(layer_types=["full_attention"] * 4, sliding_window=1024)
        )

        assert model_config.sliding_windows == [0, 0, 0, 0]
        assert model_config.no_rope_freq == [1, 1, 1, 1]
        assert model_config.window_attn_skip_freq == [0, 0, 0, 0]
        assert model_config.window_size is None

    def test_model_config_infers_layer_types_from_sliding_windows(self):
        model_config = ExaoneMoeBridge().hf_config_to_model_config(
            _make_config(layer_types=None, sliding_windows=[0, 4096, 128, 0])
        )

        assert model_config.layer_types == [
            "full_attention",
            "sliding_attention",
            "sliding_attention",
            "full_attention",
        ]
        assert model_config.no_rope_freq == [1, 0, 0, 1]

    def test_model_config_infers_head_dim_and_score_function(self):
        config = _make_config()
        del config.head_dim
        del config.scoring_func

        model_config = ExaoneMoeBridge().hf_config_to_model_config(config)

        assert model_config.kv_channels == 32
        assert model_config.moe_router_score_function == "sigmoid"

    def test_model_config_maps_mtp(self):
        config = _make_config(
            rope_parameters={"rope_type": "default", "rope_theta": 500000.0},
            num_nextn_predict_layers=1,
            mtp_loss_scaling_factor=0.25,
            mtp_share_layers=True,
        )

        model_config = ExaoneMoeBridge().hf_config_to_model_config(config)

        assert model_config.rotary_base == 500000.0
        assert model_config.rope_scaling is False
        assert model_config.mtp_num_layers == 1
        assert model_config.mtp_loss_scaling_factor == 0.25
        assert model_config.mtp_use_repeated_layer is True
        assert model_config.mtp_layer_types == ["full_attention"]
        assert model_config.mtp_sliding_windows == [0]

    def test_model_config_maps_k_exaone_2nd_per_layer_config(self):
        config = _make_config(
            layer_types=[
                "full_attention",
                "sliding_attention",
                "sliding_attention",
                "full_attention",
            ],
            sliding_windows=[0, 4096, 128, 0],
            mlp_layer_types=["dense", "dense", "sparse", "sparse"],
            swiglu_limits=[0.0, 0.0, 7.0, 7.0],
            num_nextn_predict_layers=3,
            mtp_num_speculative_steps=4,
            mtp_layer_types=["sliding_attention"],
            mtp_sliding_windows=[128],
            topk_method="noaux_tc",
        )
        del config.torch_dtype
        config.dtype = "bfloat16"

        model_config = ExaoneMoeBridge().hf_config_to_model_config(config)

        assert model_config.moe_layer_freq == [0, 0, 1, 1]
        assert model_config.no_rope_freq == [1, 0, 0, 1]
        assert model_config.window_attn_skip_freq == [0, 1, 1, 0]
        assert model_config.window_size == (4095, 0)
        assert model_config.sliding_windows == [0, 4096, 128, 0]
        assert model_config.swiglu_limits == [0.0, 0.0, 7.0, 7.0]
        assert model_config.mtp_num_layers == 4
        assert model_config.mtp_use_repeated_layer is True
        assert model_config.mtp_layer_types == ["sliding_attention"]
        assert model_config.mtp_sliding_windows == [128]

        exported_config = ExaoneMoeBridge.megatron_to_hf_config(model_config)
        assert exported_config["num_nextn_predict_layers"] == 1
        assert exported_config["mtp_num_speculative_steps"] == 4
        assert model_config.moe_router_load_balancing_type == "none"
        assert model_config.moe_aux_loss_coeff == 0.0
        assert model_config.params_dtype is torch.bfloat16

    def test_layer_specific_config_applies_main_and_mtp_settings(self):
        model_config = ExaoneMoeBridge().hf_config_to_model_config(
            _make_config(
                layer_types=[
                    "full_attention",
                    "sliding_attention",
                    "sliding_attention",
                    "full_attention",
                ],
                sliding_windows=[0, 4096, 128, 0],
                swiglu_limits=[0.0, 0.0, 7.0, 7.0],
                num_nextn_predict_layers=1,
                mtp_num_speculative_steps=4,
                mtp_layer_types=["sliding_attention"],
                mtp_sliding_windows=[128],
            )
        )
        transformer_config = model_config.transformer

        full_layer = _layer_specific_config(transformer_config, layer_idx=0, is_mtp_layer=False)
        wide_sliding_layer = _layer_specific_config(
            transformer_config, layer_idx=1, is_mtp_layer=False
        )
        clamped_sliding_layer = _layer_specific_config(
            transformer_config, layer_idx=2, is_mtp_layer=False
        )
        mtp_layer = _layer_specific_config(transformer_config, layer_idx=0, is_mtp_layer=True)

        assert full_layer.window_size is None
        assert full_layer.activation_func_clamp_value is None
        assert wide_sliding_layer.window_size == (4095, 0)
        assert wide_sliding_layer.window_attn_skip_freq is None
        assert clamped_sliding_layer.window_size == (127, 0)
        assert clamped_sliding_layer.activation_func_clamp_value == 7.0
        assert mtp_layer.window_size == (127, 0)
        assert mtp_layer.no_rope_freq == [0, 0, 0, 0]
        assert mtp_layer.activation_func_clamp_value is None
        # The per-layer settings live on copies; the model's config is unchanged.
        assert transformer_config.window_size == (4095, 0)
        assert transformer_config.no_rope_freq == [1, 0, 0, 1]

    def test_mtp_layer_spec_is_dense(self):
        model_config = ExaoneMoeBridge().hf_config_to_model_config(
            _make_config(num_nextn_predict_layers=1)
        )

        block_spec = build_exaone_moe_layer_spec(model_config, pp_rank=0)
        mtp_spec = build_exaone_moe_mtp_layer_spec(model_config)

        assert len(block_spec.layer_specs) == model_config.num_layers
        assert all(spec.module is ExaoneMoeDecoderLayer for spec in block_spec.layer_specs)
        assert [_mlp_is_dense(spec) for spec in block_spec.layer_specs] == [
            True,
            False,
            False,
            False,
        ]
        assert isinstance(mtp_spec, TransformerBlockSubmodules)
        assert len(mtp_spec.layer_specs) == 1
        assert mtp_spec.layer_specs[0].module is ExaoneMoeDecoderLayer
        assert _mlp_is_dense(mtp_spec.layer_specs[0])

    def test_layer_specs_are_public_for_checkpoint_config_reload(self):
        model_config = ExaoneMoeBridge().hf_config_to_model_config(_make_k_exaone_2_0_config())

        assert model_config.transformer_layer_spec is build_exaone_moe_layer_spec
        assert model_config.mtp_layer_spec is build_exaone_moe_mtp_layer_spec
        assert not build_exaone_moe_layer_spec.__name__.startswith("_")
        assert not build_exaone_moe_mtp_layer_spec.__name__.startswith("_")

    def test_layer_spec_declares_the_virtual_pipeline_stage(self):
        # The GPT builder forwards vp_stage only to layer spec callables that declare it.
        assert "vp_stage" in inspect.signature(build_exaone_moe_layer_spec).parameters

    def test_layer_spec_builds_each_virtual_pipeline_chunk(self):
        model_config = ExaoneMoeBridge().hf_config_to_model_config(
            _make_config(
                num_hidden_layers=8,
                mlp_layer_types=["dense", "dense"] + ["sparse"] * 6,
                layer_types=["sliding_attention", "full_attention"] * 4,
            )
        )
        model_config.pipeline_model_parallel_size = 2
        model_config.virtual_pipeline_model_parallel_size = 2

        chunks = {
            (pp_rank, vp_stage): [
                _mlp_is_dense(spec)
                for spec in build_exaone_moe_layer_spec(
                    model_config, vp_stage=vp_stage, pp_rank=pp_rank
                ).layer_specs
            ]
            for pp_rank in (0, 1)
            for vp_stage in (0, 1)
        }

        # Two layers per chunk: stage 0 holds layers 0-1 and 4-5, stage 1 layers 2-3 and 6-7.
        assert chunks == {
            (0, 0): [True, True],
            (1, 0): [False, False],
            (0, 1): [False, False],
            (1, 1): [False, False],
        }

    @pytest.mark.parametrize(
        ("config_overrides", "message"),
        [
            ({"mlp_layer_types": None}, "mlp_layer_types, is_moe_layer, or first_k_dense_replace"),
            ({"mlp_layer_types": ["dense"]}, "MoE layer schedule"),
            ({"sliding_window": None}, "sliding_windows or sliding_window"),
            ({"sliding_windows": [128]}, "sliding_windows"),
            ({"swiglu_limits": [7.0]}, "swiglu_limits"),
            ({"mtp_num_speculative_steps": 4, "num_nextn_predict_layers": 0}, "repeated MTP"),
            ({"num_nextn_predict_layers": 2}, "at most one physical MTP layer"),
            (
                {"mtp_num_speculative_steps": 4, "num_nextn_predict_layers": 2},
                "at most one physical MTP layer",
            ),
            (
                {"mtp_layer_types": ["sliding_attention"] * 2, "mtp_sliding_windows": [128, 128]},
                "at most one physical MTP layer",
            ),
            ({"mtp_layer_types": ["sliding_attention"]}, "mtp_sliding_windows"),
            (
                {"mtp_layer_types": ["sliding_attention"], "mtp_sliding_windows": []},
                "mtp_sliding_windows",
            ),
        ],
    )
    def test_model_config_rejects_invalid_per_layer_config(self, config_overrides, message):
        with pytest.raises(ValueError, match=message):
            ExaoneMoeBridge().hf_config_to_model_config(_make_config(**config_overrides))

    @pytest.mark.parametrize(
        ("config_overrides", "message"),
        [
            (
                {"rope_parameters": {"rope_type": "linear", "rope_theta": 1e6, "factor": 4.0}},
                "RoPE type 'linear'",
            ),
            (
                {"rope_parameters": {"rope_type": "yarn", "rope_theta": 1e6, "factor": 4.0}},
                "RoPE type 'yarn'",
            ),
            (
                {"rope_parameters": {"rope_type": "llama3", "rope_theta": 1e6, "factor": 8.0}},
                "RoPE type 'llama3'",
            ),
            ({"hidden_act": "gelu"}, "activation 'gelu'"),
            ({"scoring_func": "softmax"}, "scoring function 'softmax'"),
            ({"norm_topk_prob": False}, "norm_topk_prob=False"),
            ({"num_experts_per_tok": 1}, "num_experts_per_tok < 2"),
            ({"n_group": 4, "topk_group": 2, "num_experts_per_tok": 2}, "top two experts"),
        ],
    )
    def test_model_config_rejects_settings_core_computes_differently(
        self, config_overrides, message
    ):
        with pytest.raises(ValueError, match=message):
            ExaoneMoeBridge().hf_config_to_model_config(_make_config(**config_overrides))

    def test_model_config_accepts_group_routing_scored_by_two_experts(self):
        model_config = ExaoneMoeBridge().hf_config_to_model_config(
            _make_config(n_group=4, topk_group=2, num_experts_per_tok=4)
        )

        assert model_config.moe_router_num_groups == 4
        assert model_config.moe_router_group_topk == 2
        assert model_config.moe_router_topk == 4

    @pytest.mark.parametrize("tie_word_embeddings", [True, False])
    def test_output_mapping_follows_weight_tying(self, tie_word_embeddings):
        bridge = ExaoneMoeBridge()
        bridge.hf_config = _make_config(tie_word_embeddings=tie_word_embeddings)

        mapping = bridge.mapping_registry().megatron_to_hf_lookup("output_layer.weight")

        expected = "model.embed_tokens.weight" if tie_word_embeddings else "lm_head.weight"
        assert mapping.hf_param == expected

    def test_mapping_registry_contains_core_and_moe_mappings(self):
        bridge = ExaoneMoeBridge()
        bridge.hf_config = _make_config()
        registry = bridge.mapping_registry()

        assert (
            registry.megatron_to_hf_lookup(
                "decoder.layers.0.self_attention.linear_proj.weight"
            ).hf_param
            == "model.layers.0.self_attn.o_proj.weight"
        )
        assert (
            registry.hf_to_megatron_lookup("model.layers.0.self_attn.q_proj.weight").megatron_param
            == "decoder.layers.0.self_attention.linear_qkv.weight"
        )
        assert (
            registry.hf_to_megatron_lookup(
                "model.layers.0.mlp.experts.3.gate_proj.weight"
            ).megatron_param
            == "decoder.layers.0.mlp.experts.linear_fc1.weight3"
        )
        assert (
            registry.hf_to_megatron_lookup(
                "model.layers.0.mlp.e_score_correction_bias"
            ).megatron_param
            == "decoder.layers.0.mlp.router.expert_bias"
        )
        assert (
            registry.megatron_to_hf_lookup(
                "decoder.layers.0.mlp.linear_fc1.layer_norm_weight"
            ).hf_param
            == "model.layers.0.post_attention_layernorm.weight"
        )
        assert (
            registry.hf_to_megatron_lookup(
                "model.layers.0.mlp.shared_experts.up_proj.weight"
            ).megatron_param
            == "decoder.layers.0.mlp.shared_experts.linear_fc1.weight"
        )
        assert (
            registry.hf_to_megatron_lookup("model.layers.0.mlp.down_proj.weight").megatron_param
            == "decoder.layers.0.mlp.linear_fc2.weight"
        )

    def test_mapping_registry_prioritizes_mtp_layer_types(self):
        bridge = ExaoneMoeBridge()
        bridge.hf_config = _make_config(num_nextn_predict_layers=1, mtp_layer_types=[])

        assert (
            bridge.mapping_registry().hf_to_megatron_lookup("mtp.layers.0.self_attn.q_proj.weight")
            is None
        )

        bridge.hf_config = _make_config(
            num_nextn_predict_layers=0, mtp_layer_types=["sliding_attention"]
        )
        registry = bridge.mapping_registry()

        mapping = registry.hf_to_megatron_lookup("mtp.layers.0.self_attn.q_proj.weight")
        assert (
            mapping.megatron_param
            == "mtp.layers.0.mtp_model_layer.self_attention.linear_qkv.weight"
        )

        dense_fc1_mapping = registry.hf_to_megatron_lookup("mtp.layers.0.mlp.gate_proj.weight")
        assert (
            dense_fc1_mapping.megatron_param == "mtp.layers.0.mtp_model_layer.mlp.linear_fc1.weight"
        )

        dense_fc1_norm_mapping = registry.megatron_to_hf_lookup(
            "mtp.layers.0.mtp_model_layer.mlp.linear_fc1.layer_norm_weight"
        )
        assert dense_fc1_norm_mapping.hf_param == "mtp.layers.0.post_attention_layernorm.weight"

        dense_fc2_mapping = registry.hf_to_megatron_lookup("mtp.layers.0.mlp.down_proj.weight")
        assert (
            dense_fc2_mapping.megatron_param == "mtp.layers.0.mtp_model_layer.mlp.linear_fc2.weight"
        )

        assert registry.hf_to_megatron_lookup("mtp.layers.0.mlp.experts.3.gate_proj.weight") is None
        assert (
            registry.megatron_to_hf_lookup("mtp.layers.0.mtp_model_layer.mlp.router.weight") is None
        )


class TestExaoneMoeBridgeModelConfig:
    def test_conversion_uses_builder_config(self):
        assert ExaoneMoeBridge.MODEL_CONFIG_CLASS is ExaoneMoeModelConfig
        assert ExaoneMoeModelConfig.transformer_config_class is ExaoneMoeTransformerConfig
        assert (
            ExaoneMoeModelConfig(
                transformer=ExaoneMoeTransformerConfig(
                    num_layers=1, hidden_size=8, num_attention_heads=1
                )
            )
            .get_builder_cls()
            .__name__
            == "GPTModelBuilder"
        )

    def test_model_config_maps_k_exaone_2_0_config(self):
        config = _make_k_exaone_2_0_config()
        del config.torch_dtype
        config.dtype = "bfloat16"

        model_config = ExaoneMoeBridge().hf_config_to_model_config(config)

        assert isinstance(model_config, ExaoneMoeModelConfig)
        assert isinstance(model_config.transformer, ExaoneMoeTransformerConfig)
        assert model_config.transformer_layer_spec is build_exaone_moe_layer_spec
        assert model_config.mtp_layer_spec is build_exaone_moe_mtp_layer_spec
        assert model_config.position_embedding_type == "rope"
        assert model_config.params_dtype is torch.bfloat16
        assert model_config.moe_layer_freq == [0, 0, 1, 1]
        assert model_config.window_size == (4095, 0)
        assert model_config.transformer.layer_types == config.layer_types
        assert model_config.transformer.sliding_windows == [0, 4096, 128, 0]
        assert model_config.transformer.swiglu_limits == [0.0, 0.0, 7.0, 7.0]
        assert model_config.transformer.mtp_layer_types == ["sliding_attention"]
        assert model_config.transformer.mtp_sliding_windows == [128]
        assert model_config.mtp_num_layers == 4
        assert model_config.mtp_use_repeated_layer is True
        assert model_config.mtp_loss_scaling_factor == 0.05
        assert model_config.moe_router_load_balancing_type == "none"
        assert model_config.moe_aux_loss_coeff == 0.0
        # EXAONE settings that differ from the builder config defaults.
        assert model_config.attention_softmax_in_fp32 is True
        assert model_config.gradient_accumulation_fusion is False
        assert model_config.moe_token_dispatcher_type == "alltoall"
        assert model_config.moe_router_pre_softmax is True

    def test_layer_spec_accepts_model_config_without_mutating_it(self):
        model_config = ExaoneMoeBridge().hf_config_to_model_config(_make_k_exaone_2_0_config())
        before = (
            model_config.num_moe_experts,
            list(model_config.moe_layer_freq),
            model_config.moe_grouped_gemm,
        )

        block_spec = build_exaone_moe_layer_spec(model_config, pp_rank=0)
        # The GPT builder derives the MTP block from the config's mtp_layer_spec.
        mtp_spec = mtp_block_spec(model_config, block_spec, vp_stage=None, pp_rank=0)

        after = (
            model_config.num_moe_experts,
            list(model_config.moe_layer_freq),
            model_config.moe_grouped_gemm,
        )
        assert after == before
        assert all(
            layer_spec.module is ExaoneMoeDecoderLayer for layer_spec in block_spec.layer_specs
        )
        mtp_layer_spec = mtp_spec.layer_specs[0].submodules.mtp_model_layer
        assert mtp_layer_spec.module is ExaoneMoeDecoderLayer
        assert _mlp_is_dense(mtp_layer_spec)

    def test_mtp_spec_is_dense_on_a_stage_without_decoder_layers(self):
        # A pipeline layout can place the MTP layer on a stage that builds no decoder layers.
        model_config = ExaoneMoeBridge().hf_config_to_model_config(_make_k_exaone_2_0_config())

        mtp_spec = mtp_block_spec(
            model_config, TransformerBlockSubmodules(layer_specs=[]), vp_stage=None, pp_rank=0
        )

        mtp_layer_spec = mtp_spec.layer_specs[0].submodules.mtp_model_layer
        assert mtp_layer_spec.module is ExaoneMoeDecoderLayer
        assert _mlp_is_dense(mtp_layer_spec)

    def test_model_config_round_trips_through_serialization(self):
        model_config = ExaoneMoeBridge().hf_config_to_model_config(_make_k_exaone_2_0_config())

        restored = ExaoneMoeModelConfig.from_dict(model_config.as_dict())

        assert isinstance(restored, ExaoneMoeModelConfig)
        assert isinstance(restored.transformer, ExaoneMoeTransformerConfig)
        assert restored.transformer_layer_spec is build_exaone_moe_layer_spec
        assert restored.mtp_layer_spec is build_exaone_moe_mtp_layer_spec
        for name in (
            "layer_types",
            "sliding_windows",
            "swiglu_limits",
            "mtp_layer_types",
            "mtp_sliding_windows",
        ):
            assert getattr(restored.transformer, name) == getattr(
                model_config.transformer, name
            ), name

    def test_model_config_round_trips_through_run_config(self, tmp_path):
        from megatron.bridge.models.conversion.checkpoint import load_model_config

        model_config = ExaoneMoeBridge().hf_config_to_model_config(
            ExaoneMoeConfig(**_release_k_exaone_2_0_config())
        )
        _write_run_config(model_config, tmp_path)
        with _as_distributed_checkpoint():
            restored, _ = load_model_config(tmp_path)

        assert isinstance(restored, ExaoneMoeModelConfig)
        assert restored.transformer_layer_spec is build_exaone_moe_layer_spec
        assert restored.mtp_layer_spec is build_exaone_moe_mtp_layer_spec
        for name in (
            "layer_types",
            "sliding_windows",
            "swiglu_limits",
            "mtp_layer_types",
            "mtp_sliding_windows",
            "no_rope_freq",
            "moe_layer_freq",
            "mtp_num_layers",
            "mtp_use_repeated_layer",
        ):
            assert getattr(restored, name) == getattr(model_config, name), name

    def test_exported_config_keeps_physical_and_repeated_mtp_layers(self):
        model_config = ExaoneMoeBridge().hf_config_to_model_config(_make_k_exaone_2_0_config())

        exported_config = ExaoneMoeBridge.megatron_to_hf_config(model_config)

        assert exported_config["num_nextn_predict_layers"] == 1
        assert exported_config["mtp_num_speculative_steps"] == 4

    def test_dtype_defaults_to_float32_without_dtype_fields(self):
        config = _make_config()
        del config.torch_dtype

        model_config = ExaoneMoeBridge().hf_config_to_model_config(config)

        assert model_config.params_dtype is torch.float32
        assert model_config.bf16 is False


class TestExaoneMoeReleaseConfigs:
    """The released K-EXAONE configs map to Megatron and export back unchanged."""

    @pytest.mark.parametrize(
        "release_config", [_release_k_exaone_236b_config, _release_k_exaone_2_0_config]
    )
    def test_release_config_exports_unchanged(self, release_config, tmp_path):
        reference = release_config()
        model_config = ExaoneMoeBridge().hf_config_to_model_config(ExaoneMoeConfig(**reference))

        exported = _exported_config(model_config, reference, tmp_path)

        source = ExaoneMoeConfig(**reference).to_dict()
        source.pop("_name_or_path")
        assert exported == source

    @pytest.mark.parametrize(
        "release_config", [_release_k_exaone_236b_config, _release_k_exaone_2_0_config]
    )
    @pytest.mark.parametrize("disabled_mtp", [0, None])
    def test_export_keeps_disabled_mtp_disabled(self, release_config, disabled_mtp, tmp_path):
        reference = release_config()
        model_config = ExaoneMoeBridge().hf_config_to_model_config(ExaoneMoeConfig(**reference))
        _overridden(model_config, mtp_num_layers=disabled_mtp)

        exported = _exported_config(model_config, reference, tmp_path)

        assert exported["num_nextn_predict_layers"] == 0
        assert (exported["mtp_layer_types"], exported["mtp_sliding_windows"]) == ([], [])
        # Only the 2.0 release config names its speculative steps.
        assert exported.get("mtp_num_speculative_steps", 0) == 0
        bridge = ExaoneMoeBridge()
        bridge.hf_config = ExaoneMoeConfig(**exported)
        assert bridge.hf_config_to_model_config(bridge.hf_config).mtp_num_layers is None
        assert not [
            mapping.megatron_param
            for mapping in bridge.mapping_registry().mappings
            if mapping.megatron_param.startswith("mtp.")
        ]

    def test_k_exaone_236b_layers(self):
        model_config = ExaoneMoeBridge().hf_config_to_model_config(
            ExaoneMoeConfig(**_release_k_exaone_236b_config())
        )
        transformer_config = model_config.transformer

        layers = [
            _layer_specific_config(transformer_config, layer_idx=index, is_mtp_layer=False)
            for index in range(4)
        ]
        mtp_layer = _layer_specific_config(transformer_config, layer_idx=0, is_mtp_layer=True)

        assert [layer.window_size for layer in layers] == [(127, 0)] * 3 + [None]
        assert transformer_config.no_rope_freq[:4] == [0, 0, 0, 1]
        assert [layer.activation_func_clamp_value for layer in layers] == [None] * 4
        assert model_config.moe_layer_freq[:2] == [0, 1]
        assert (mtp_layer.window_size, mtp_layer.no_rope_freq[0]) == (None, 1)
        assert (model_config.mtp_num_layers, model_config.mtp_use_repeated_layer) == (1, False)

    def test_k_exaone_2_0_layers(self):
        model_config = ExaoneMoeBridge().hf_config_to_model_config(
            ExaoneMoeConfig(**_release_k_exaone_2_0_config())
        )
        transformer_config = model_config.transformer

        def layer(index):
            return _layer_specific_config(transformer_config, layer_idx=index, is_mtp_layer=False)

        mtp_layer = _layer_specific_config(transformer_config, layer_idx=0, is_mtp_layer=True)

        assert [layer(index).window_size for index in (0, 1, 2, 5, 61, 62, 65)] == [
            None,
            (4095, 0),
            (127, 0),
            None,
            None,
            (127, 0),
            None,
        ]
        assert [transformer_config.no_rope_freq[index] for index in (0, 1, 2, 5, 62, 65)] == [
            1,
            0,
            0,
            1,
            0,
            1,
        ]
        assert [layer(index).activation_func_clamp_value for index in (0, 61, 62, 77)] == [
            None,
            None,
            7.0,
            7.0,
        ]
        assert model_config.moe_layer_freq[:3] == [0, 0, 1]
        assert (mtp_layer.window_size, mtp_layer.no_rope_freq[0]) == ((127, 0), 0)
        assert mtp_layer.activation_func_clamp_value is None
        assert (model_config.mtp_num_layers, model_config.mtp_use_repeated_layer) == (4, True)
        assert model_config.moe_router_load_balancing_type == "none"

    def test_export_describes_a_model_with_a_different_depth(self, tmp_path):
        reference = _release_k_exaone_236b_config()
        sliced = dict(reference)
        sliced.update(
            num_hidden_layers=4,
            layer_types=reference["layer_types"][:4],
            sliding_windows=reference["sliding_windows"][:4],
            mlp_layer_types=reference["mlp_layer_types"][:4],
            is_moe_layer=reference["is_moe_layer"][:4],
        )
        model_config = ExaoneMoeBridge().hf_config_to_model_config(ExaoneMoeConfig(**sliced))

        exported = _exported_config(model_config, reference, tmp_path)

        assert exported["num_hidden_layers"] == 4
        for name in ("layer_types", "sliding_windows", "mlp_layer_types", "is_moe_layer"):
            assert exported[name] == sliced[name], name
        assert exported["first_k_dense_replace"] == 1
        assert exported["sliding_window"] == 128


def _overridden(model_config: ExaoneMoeModelConfig, **overrides) -> ExaoneMoeModelConfig:
    for name, value in overrides.items():
        if not hasattr(model_config, name):
            raise ValueError(f"{type(model_config).__name__} has no field {name!r}")
        setattr(model_config, name, value)
    return model_config


class TestExaoneMoeContextParallel:
    """finalize() admits context parallelism only where Transformer Engine keeps sliding windows."""

    @staticmethod
    def _k_exaone_2_0(**overrides) -> ExaoneMoeModelConfig:
        # Layers: full, sliding 4096, sliding 128, full; the MTP layer slides (window 128).
        model_config = ExaoneMoeBridge().hf_config_to_model_config(_make_k_exaone_2_0_config())
        return _overridden(model_config, **overrides)

    @pytest.mark.parametrize("cp_comm_type", [None, "p2p", "a2a+p2p"])
    def test_rejects_point_to_point_context_parallelism(self, cp_comm_type):
        model_config = self._k_exaone_2_0(context_parallel_size=2, cp_comm_type=cp_comm_type)

        with pytest.raises(ValueError, match="cp_comm_type all_gather or a2a"):
            model_config.finalize()

    @pytest.mark.parametrize("cp_comm_type", SLIDING_WINDOW_CP_COMM_TYPES)
    def test_accepts_comm_types_that_keep_sliding_windows(self, cp_comm_type):
        model_config = self._k_exaone_2_0(context_parallel_size=2, cp_comm_type=cp_comm_type)

        model_config.finalize()

        assert model_config.context_parallel_size == 2

    def test_checks_each_sliding_layers_comm_type(self):
        # Full-attention layers may use p2p. The MTP layer's attention is layer number one, so it
        # takes the first entry.
        self._k_exaone_2_0(
            context_parallel_size=2, cp_comm_type=["a2a", "all_gather", "a2a", "p2p"]
        ).finalize()
        for cp_comm_type in (
            ["p2p", "all_gather", "a2a", "p2p"],
            ["a2a", "p2p", "a2a", "p2p"],
            ["a2a", "all_gather", "a2a+p2p", "p2p"],
        ):
            model_config = self._k_exaone_2_0(context_parallel_size=2, cp_comm_type=cp_comm_type)
            with pytest.raises(ValueError, match="cp_comm_type all_gather or a2a"):
                model_config.finalize()

    def test_rejects_dynamic_context_parallelism(self):
        model_config = self._k_exaone_2_0(dynamic_context_parallel=True)

        with pytest.raises(ValueError, match="dynamic context parallelism"):
            model_config.finalize()

    def test_model_without_sliding_windows_keeps_point_to_point(self):
        model_config = ExaoneMoeBridge().hf_config_to_model_config(
            _make_config(layer_types=["full_attention"] * 4, sliding_window=1024)
        )
        _overridden(model_config, context_parallel_size=2, cp_comm_type="p2p")

        model_config.finalize()

        assert model_config.cp_comm_type == "p2p"


class TestExaoneMoeSwigluClamps:
    """finalize() keeps K-EXAONE's per-layer SwiGLU clamps on an activation that applies them."""

    def test_rejects_te_activation_for_clamped_layers(self):
        model_config = ExaoneMoeBridge().hf_config_to_model_config(_make_k_exaone_2_0_config())
        _overridden(model_config, use_te_activation_func=True, bias_activation_fusion=False)

        with pytest.raises(ValueError, match="use_te_activation_func=False"):
            model_config.finalize()

    def test_accepts_te_activation_without_clamps(self):
        model_config = ExaoneMoeBridge().hf_config_to_model_config(
            _make_k_exaone_2_0_config(swiglu_limits=[0.0] * 4)
        )
        _overridden(model_config, use_te_activation_func=True, bias_activation_fusion=False)

        model_config.finalize()

        assert model_config.use_te_activation_func

    def test_default_activation_keeps_the_clamps(self):
        model_config = ExaoneMoeBridge().hf_config_to_model_config(_make_k_exaone_2_0_config())

        model_config.finalize()

        transformer = model_config.transformer
        assert not transformer.use_te_activation_func
        clamps = [
            _layer_specific_config(
                transformer, layer_idx=index, is_mtp_layer=False
            ).activation_func_clamp_value
            for index in range(transformer.num_layers)
        ]
        assert clamps == [None, None, 7.0, 7.0]
