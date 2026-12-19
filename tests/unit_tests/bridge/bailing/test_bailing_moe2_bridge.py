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

# Adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/c9451327102e19cffb8f7702425160e37e78c9d5/tests/unit_tests/models/bailing/test_bailing_moe2_bridge.py
# Source license: Apache-2.0.

"""Unit tests for the Ling 2.0 (Bailing MoE V2) bridge.

Transformers has no Ling 2.0 model and the released checkpoints load their config class as remote
code, so these tests set the equivalent config fields on a plain ``PretrainedConfig``. The export
tests use a stand-in for the releases' configuration module.
"""

import importlib.util
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import PretrainedConfig, PreTrainedTokenizerFast

from megatron.bridge.conversion.model_bridge import get_model_bridge
from megatron.bridge.models import AutoBridge
from megatron.bridge.models.bailing.bailing_moe_v2.bailing_moe2_bridge import BailingMoeV2Bridge
from megatron.bridge.models.common.gpt.model_config import BridgeGPTModelConfig

_ABSENT = object()

_AUTO_MAP = {
    "AutoConfig": "configuration_bailing_moe_v2.BailingMoeV2Config",
    "AutoModel": "modeling_bailing_moe_v2.BailingMoeV2Model",
    "AutoModelForCausalLM": "modeling_bailing_moe_v2.BailingMoeV2ForCausalLM",
}

# Defaults of the releases' remote config class for fields that conversion reads and that a
# config.json may leave out (Ling-flash-2.0 and Ling-1T list no num_nextn_predict_layers).
_REMOTE_CONFIG_DEFAULTS = {
    "num_nextn_predict_layers": 0,
    "num_shared_experts": 1,
    "use_qk_norm": True,
}

# config.json of inclusionAI/Ling-mini-base-2.0 @ 1b53ca4c.
_LING_MINI_BASE = {
    "architectures": ["BailingMoeV2ForCausalLM"],
    "auto_map": _AUTO_MAP,
    "attention_dropout": 0.0,
    "num_hidden_layers": 20,
    "hidden_size": 2048,
    "intermediate_size": 5120,
    "eos_token_id": 156892,
    "pad_token_id": 156892,
    "first_k_dense_replace": 1,
    "hidden_act": "silu",
    "max_position_embeddings": 32768,
    "model_type": "bailing_moe",
    "moe_intermediate_size": 512,
    "norm_topk_prob": True,
    "num_experts_per_tok": 8,
    "num_attention_heads": 16,
    "num_experts": 256,
    "num_key_value_heads": 4,
    "rope_theta": 600000,
    "rope_scaling": None,
    "tie_word_embeddings": False,
    "torch_dtype": "bfloat16",
    "transformers_version": "4.52.3",
    "use_bias": False,
    "use_rmsnorm": True,
    "rms_norm_eps": 1e-06,
    "head_dim": 128,
    "num_shared_experts": 1,
    "use_cache": True,
    "use_qkv_bias": False,
    "embedding_dropout": 0.0,
    "output_dropout": 0.0,
    "vocab_size": 157184,
    "partial_rotary_factor": 0.5,
    "router_dtype": "fp32",
    "moe_router_enable_expert_bias": True,
    "routed_scaling_factor": 2.5,
    "n_group": 8,
    "topk_group": 4,
    "use_qk_norm": True,
    "score_function": "sigmoid",
    "moe_shared_expert_intermediate_size": 512,
    "num_nextn_predict_layers": 1,
}

_FLASH = {
    "hidden_size": 4096,
    "intermediate_size": 9216,
    "moe_intermediate_size": 1024,
    "moe_shared_expert_intermediate_size": 1024,
    "num_attention_heads": 32,
    "num_hidden_layers": 32,
}

# How the other releases' config.json files differ from Ling-mini-base-2.0's.
_RELEASE_OVERRIDES = {
    "Ling-mini-base-2.0": {},
    "Ling-mini-2.0": {"eos_token_id": 156895, "num_nextn_predict_layers": 0},
    "Ling-flash-base-2.0": _FLASH,
    "Ling-flash-2.0": {**_FLASH, "eos_token_id": 156895, "num_nextn_predict_layers": _ABSENT},
    "Ling-1T": {
        "first_k_dense_replace": 4,
        "hidden_size": 8192,
        "intermediate_size": 18432,
        "moe_intermediate_size": 2048,
        "moe_shared_expert_intermediate_size": _ABSENT,
        "norm_head": False,
        "norm_softmax": False,
        "num_attention_heads": 64,
        "num_hidden_layers": 80,
        "num_key_value_heads": 8,
        "num_nextn_predict_layers": _ABSENT,
        "partial_rotary_factor": _ABSENT,
        "rotary_dim": 64,
        "using_split_qkv_in_self_attention": False,
    },
}

# (num_layers, hidden_size, ffn_hidden_size, heads, query groups, expert FFN, dense layers,
#  MTP layers, rotary_percent)
_EXPECTED_ARCHITECTURE = {
    "Ling-mini-base-2.0": (20, 2048, 5120, 16, 4, 512, 1, 1, 0.5),
    "Ling-mini-2.0": (20, 2048, 5120, 16, 4, 512, 1, 0, 0.5),
    "Ling-flash-base-2.0": (32, 4096, 9216, 32, 4, 1024, 1, 1, 0.5),
    "Ling-flash-2.0": (32, 4096, 9216, 32, 4, 1024, 1, 0, 0.5),
    # Ling-1T sets rotary_dim instead of partial_rotary_factor; its remote code reads only the
    # latter, so it rotates every channel.
    "Ling-1T": (80, 8192, 18432, 64, 8, 2048, 4, 0, 1.0),
}


def _release_config_dict(name: str) -> dict:
    values = {**_LING_MINI_BASE, **_RELEASE_OVERRIDES[name]}
    return {key: value for key, value in values.items() if value is not _ABSENT}


def _release_config(name: str) -> PretrainedConfig:
    """The release's config fields, as its remote config class sets them."""
    values = {**_REMOTE_CONFIG_DEFAULTS, **_release_config_dict(name)}
    values.pop("model_type")
    return PretrainedConfig(**values)


def _toy_config_dict(**overrides) -> dict:
    """config.json of a four-layer toy without MTP layers, otherwise Ling-mini-base-2.0's."""
    values = _release_config_dict("Ling-mini-base-2.0")
    values.update(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=8,
        num_key_value_heads=4,
        head_dim=8,
        num_experts=8,
        num_shared_experts=1,
        num_experts_per_tok=2,
        n_group=2,
        topk_group=1,
        moe_intermediate_size=32,
        first_k_dense_replace=1,
        max_position_embeddings=4096,
        pad_token_id=0,
        eos_token_id=1,
        num_nextn_predict_layers=0,
    )
    values.update(overrides)
    return values


def _toy_config(**overrides) -> PretrainedConfig:
    """The toy's config fields, as its remote config class sets them."""
    values = _toy_config_dict(**overrides)
    values.pop("model_type")
    return PretrainedConfig(**values)


# A stand-in for the configuration module that the releases ship as remote code.
_REMOTE_CONFIG_MODULE = '''from transformers import PretrainedConfig


class BailingMoeV2Config(PretrainedConfig):
    model_type = "bailing_moe"
'''


class _RemoteConfig(PretrainedConfig):
    """A stand-in for the releases' remote config class."""

    model_type = "bailing_moe"


def _remote_toy_config() -> _RemoteConfig:
    """The toy's config, as the stand-in remote config class loads it."""
    values = _toy_config_dict()
    values.pop("model_type")
    return _RemoteConfig(**values)


def _write_remote_code_checkpoint(directory: Path) -> None:
    """Write the toy's config.json, its remote code modules and a tokenizer, but no weights."""
    directory.mkdir()
    (directory / "config.json").write_text(json.dumps(_toy_config_dict()))
    (directory / "configuration_bailing_moe_v2.py").write_text(_REMOTE_CONFIG_MODULE)
    (directory / "modeling_bailing_moe_v2.py").write_text("# The released model classes.\n")
    vocab = {f"token{i}": i for i in range(8)}
    PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel(vocab, unk_token="token0")), unk_token="token0"
    ).save_pretrained(directory)


def _checkpoint_tensor_shapes(config: PretrainedConfig) -> dict[str, tuple[int, ...]]:
    """The released checkpoints' tensor names and shapes for ``config``, MTP layers included.

    MTP layer i is stored as decoder layer num_hidden_layers + i, and every MTP layer is an MoE
    layer. The router's ``expert_bias`` is the only FP32 tensor of the released checkpoints.
    """
    hidden, head_dim = config.hidden_size, config.head_dim
    attention_heads, query_groups = config.num_attention_heads, config.num_key_value_heads
    shared_width = config.moe_intermediate_size * config.num_shared_experts
    shapes = {
        "model.word_embeddings.weight": (config.vocab_size, hidden),
        "model.norm.weight": (hidden,),
        "lm_head.weight": (config.vocab_size, hidden),
    }
    num_mtp_layers = getattr(config, "num_nextn_predict_layers", 0) or 0
    for index in range(config.num_hidden_layers + num_mtp_layers):
        layer = f"model.layers.{index}"
        shapes[f"{layer}.input_layernorm.weight"] = (hidden,)
        shapes[f"{layer}.post_attention_layernorm.weight"] = (hidden,)
        shapes[f"{layer}.attention.query_key_value.weight"] = (
            (attention_heads + 2 * query_groups) * head_dim,
            hidden,
        )
        shapes[f"{layer}.attention.dense.weight"] = (hidden, attention_heads * head_dim)
        shapes[f"{layer}.attention.query_layernorm.weight"] = (head_dim,)
        shapes[f"{layer}.attention.key_layernorm.weight"] = (head_dim,)
        if index < config.first_k_dense_replace:
            mlps = {f"{layer}.mlp": config.intermediate_size}
        else:
            shapes[f"{layer}.mlp.gate.weight"] = (config.num_experts, hidden)
            shapes[f"{layer}.mlp.gate.expert_bias"] = (config.num_experts,)
            mlps = {
                f"{layer}.mlp.experts.{expert}": config.moe_intermediate_size
                for expert in range(config.num_experts)
            }
            mlps[f"{layer}.mlp.shared_experts"] = shared_width
        for mlp, width in mlps.items():
            shapes[f"{mlp}.gate_proj.weight"] = (width, hidden)
            shapes[f"{mlp}.up_proj.weight"] = (width, hidden)
            shapes[f"{mlp}.down_proj.weight"] = (hidden, width)
        if index >= config.num_hidden_layers:
            shapes[f"{layer}.enorm.weight"] = (hidden,)
            shapes[f"{layer}.hnorm.weight"] = (hidden,)
            shapes[f"{layer}.eh_proj.weight"] = (hidden, 2 * hidden)
            shapes[f"{layer}.final_layernorm.weight"] = (hidden,)
    return shapes


class TestBailingMoeV2Registration:
    def test_autobridge_registration(self):
        config = _release_config("Ling-mini-2.0")

        assert AutoBridge.supports(config)
        bridge = get_model_bridge("BailingMoeV2ForCausalLM", hf_config=config)
        assert isinstance(bridge, BailingMoeV2Bridge)

    def test_top_level_model_registration(self):
        from megatron.bridge.models import BailingMoeV2Bridge as RegisteredBailingMoeV2Bridge

        assert RegisteredBailingMoeV2Bridge is BailingMoeV2Bridge


class TestBailingMoeV2ModelConfig:
    """Builder-backed model config of the released checkpoints."""

    def test_conversion_uses_builder_config(self):
        assert BailingMoeV2Bridge.MODEL_CONFIG_CLASS is BridgeGPTModelConfig

    @pytest.mark.parametrize("name", list(_RELEASE_OVERRIDES))
    def test_released_configs_map_to_megatron(self, name):
        (
            num_layers,
            hidden_size,
            ffn_hidden_size,
            num_attention_heads,
            num_query_groups,
            moe_ffn_hidden_size,
            num_dense_layers,
            mtp_num_layers,
            rotary_percent,
        ) = _EXPECTED_ARCHITECTURE[name]

        model_config = BailingMoeV2Bridge().hf_config_to_model_config(_release_config(name))
        transformer = model_config.transformer

        assert isinstance(model_config, BridgeGPTModelConfig)
        # The builder's default MoE spec is the decoder block spec, so none is configured here.
        assert model_config.transformer_layer_spec is None
        assert model_config.vocab_size == 157184
        assert model_config.seq_length == 32768
        assert model_config.position_embedding_type == "rope"
        assert model_config.rotary_base == 600000
        assert model_config.rotary_percent == rotary_percent
        assert model_config.rope_scaling is False
        assert model_config.share_embeddings_and_output_weights is False
        assert transformer.num_layers == num_layers
        assert transformer.hidden_size == hidden_size
        assert transformer.ffn_hidden_size == ffn_hidden_size
        assert transformer.num_attention_heads == num_attention_heads
        assert transformer.num_query_groups == num_query_groups
        assert transformer.kv_channels == 128
        assert transformer.normalization == "RMSNorm"
        assert transformer.layernorm_epsilon == 1e-6
        assert transformer.gated_linear_unit is True
        assert transformer.activation_func is torch.nn.functional.silu
        assert transformer.add_bias_linear is False
        assert transformer.add_qkv_bias is False
        assert transformer.qk_layernorm is True
        assert transformer.num_moe_experts == 256
        assert transformer.moe_ffn_hidden_size == moe_ffn_hidden_size
        assert transformer.moe_shared_expert_intermediate_size == moe_ffn_hidden_size
        assert transformer.moe_layer_freq == [0] * num_dense_layers + [1] * (
            num_layers - num_dense_layers
        )
        assert transformer.moe_router_topk == 8
        assert transformer.moe_router_num_groups == 8
        assert transformer.moe_router_group_topk == 4
        assert transformer.moe_router_topk_scaling_factor == 2.5
        assert transformer.moe_router_score_function == "sigmoid"
        assert transformer.moe_router_enable_expert_bias is True
        assert transformer.moe_router_dtype == "fp32"
        assert transformer.moe_router_load_balancing_type == "none"
        assert transformer.moe_token_dispatcher_type == "alltoall"
        assert transformer.mtp_num_layers == mtp_num_layers
        assert transformer.bf16 is True
        assert transformer.params_dtype == torch.bfloat16

    def test_hf_config_to_model_config_uses_direct_mapping(self):
        config = _toy_config()

        result = BailingMoeV2Bridge().hf_config_to_model_config(config)

        assert isinstance(result, BridgeGPTModelConfig)
        assert result.transformer_layer_spec is None
        assert result.moe_layer_freq == [0, 1, 1, 1]
        assert result.moe_shared_expert_intermediate_size == config.moe_intermediate_size
        assert result.qk_layernorm is True
        assert result.add_qkv_bias is False
        assert result.moe_router_score_function == "sigmoid"
        assert result.moe_router_enable_expert_bias is True
        assert result.position_embedding_type == "rope"

    def test_rejects_qkv_bias(self):
        with pytest.raises(ValueError, match="use_qkv_bias=True"):
            BailingMoeV2Bridge().hf_config_to_model_config(_toy_config(use_qkv_bias=True))

    def test_rejects_disabled_qk_norm(self):
        with pytest.raises(ValueError, match="use_qk_norm=False"):
            BailingMoeV2Bridge().hf_config_to_model_config(_toy_config(use_qk_norm=False))

    @pytest.mark.parametrize("num_shared_experts", [None, 0, 2])
    def test_rejects_shared_expert_counts_other_than_one(self, num_shared_experts):
        config = _toy_config(num_shared_experts=num_shared_experts)

        with pytest.raises(ValueError, match=f"num_shared_experts={num_shared_experts}:"):
            BailingMoeV2Bridge().hf_config_to_model_config(config)

    def test_rejects_rope_scaling_megatron_does_not_apply(self):
        config = _toy_config(rope_scaling={"rope_type": "linear", "factor": 2.0})

        with pytest.raises(ValueError, match="Unsupported RoPE type 'linear'"):
            BailingMoeV2Bridge().hf_config_to_model_config(config)

    def test_rejects_attention_output_bias(self):
        with pytest.raises(ValueError, match="use_bias=True"):
            BailingMoeV2Bridge().hf_config_to_model_config(_toy_config(use_bias=True))

    def test_rejects_group_scores_other_than_top2(self):
        """Megatron Core scores expert groups by their top num_experts_per_tok // topk_group."""
        config = _release_config("Ling-mini-2.0")
        config.topk_group = 2

        with pytest.raises(ValueError, match="scores groups by their top 2"):
            BailingMoeV2Bridge().hf_config_to_model_config(config)

    def test_ungrouped_routing_accepts_any_top_k(self):
        config = _toy_config(n_group=1, topk_group=1, num_experts_per_tok=3)

        model_config = BailingMoeV2Bridge().hf_config_to_model_config(config)

        assert model_config.moe_router_topk == 3


class TestBailingMoeV2HFExportConfig:
    """The exported Hugging Face config follows the Megatron model's layer pattern and MTP."""

    @pytest.mark.parametrize("mtp_num_layers,expected", [(1, 1), (0, 0), (None, 0)])
    def test_mtp_layer_count(self, mtp_num_layers, expected):
        model_config = BailingMoeV2Bridge().hf_config_to_model_config(
            _release_config("Ling-mini-base-2.0")
        )
        model_config.mtp_num_layers = mtp_num_layers

        hf_config = BailingMoeV2Bridge.megatron_to_hf_config(model_config)

        assert hf_config["num_nextn_predict_layers"] == expected

    @pytest.mark.parametrize(
        "moe_layer_freq,expected", [([0, 0, 1, 1], 2), ([1, 1, 1, 1], 0), (1, 0)]
    )
    def test_leading_dense_layers(self, moe_layer_freq, expected):
        model_config = BailingMoeV2Bridge().hf_config_to_model_config(_toy_config())
        model_config.moe_layer_freq = moe_layer_freq

        hf_config = BailingMoeV2Bridge.megatron_to_hf_config(model_config)

        assert hf_config["first_k_dense_replace"] == expected

    def test_rejects_interleaved_dense_layers(self):
        model_config = BailingMoeV2Bridge().hf_config_to_model_config(_toy_config())
        model_config.moe_layer_freq = [0, 1, 0, 1]

        with pytest.raises(ValueError, match="interleaves dense and MoE layers"):
            BailingMoeV2Bridge.megatron_to_hf_config(model_config)

    def test_released_config_round_trips(self):
        hf_config = _release_config("Ling-mini-base-2.0")
        model_config = BailingMoeV2Bridge().hf_config_to_model_config(hf_config)

        exported = BailingMoeV2Bridge.megatron_to_hf_config(model_config)

        # Like the releases, the export loads its config and model classes as remote code.
        assert exported["model_type"] == "bailing_moe"
        assert exported["auto_map"] == _AUTO_MAP

        for key in (
            "num_hidden_layers",
            "hidden_size",
            "intermediate_size",
            "num_attention_heads",
            "num_key_value_heads",
            "head_dim",
            "vocab_size",
            "max_position_embeddings",
            "rms_norm_eps",
            "rope_theta",
            "partial_rotary_factor",
            "num_experts",
            "num_experts_per_tok",
            "moe_intermediate_size",
            "n_group",
            "topk_group",
            "routed_scaling_factor",
            "first_k_dense_replace",
            "num_nextn_predict_layers",
            "tie_word_embeddings",
            "use_qk_norm",
            "hidden_act",
        ):
            assert exported[key] == _LING_MINI_BASE[key], key
        assert exported["architectures"] == ["BailingMoeV2ForCausalLM"]

    @pytest.mark.parametrize(
        "name", ["Ling-mini-base-2.0", "Ling-mini-2.0", "Ling-flash-base-2.0", "Ling-flash-2.0"]
    )
    def test_exported_config_reimports_to_the_same_model(self, name):
        bridge = BailingMoeV2Bridge()
        model_config = bridge.hf_config_to_model_config(_release_config(name))

        exported = BailingMoeV2Bridge.megatron_to_hf_config(model_config)
        exported.pop("model_type")
        reimported = bridge.hf_config_to_model_config(
            PretrainedConfig(**{**_REMOTE_CONFIG_DEFAULTS, **exported})
        )

        assert reimported == model_config


class TestBailingMoeV2HFExport:
    """An export includes the releases' remote code, or fails before writing anything."""

    @pytest.mark.parametrize("with_source", [False, True])
    @pytest.mark.parametrize("weight_dtype", ["source", "megatron"])
    def test_export_without_trusting_remote_code_raises(self, tmp_path, with_source, weight_dtype):
        bridge = AutoBridge.from_hf_config(_remote_toy_config())
        source = None
        if with_source:
            source = tmp_path / "source"
            _write_remote_code_checkpoint(source)
        output = tmp_path / "export"

        with (
            patch.object(bridge, "save_hf_weights") as save_weights,
            pytest.raises(
                (
                    ValueError
                    if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0
                    else RuntimeError
                ),
                match="trust_remote_code=True",
            ),
        ):
            bridge.save_hf_pretrained([], output, source_path=source, weight_dtype=weight_dtype)

        save_weights.assert_not_called()
        assert not output.exists()

    def test_export_with_the_source_remote_code_reloads(self, tmp_path, monkeypatch):
        # The artifacts are saved from rank 0 only; here every rank saves and reloads its own copy.
        monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)
        # Ranks share Transformers' cache of remote-code modules, which is keyed by directory name.
        source = tmp_path / f"ling-source-{os.getpid()}"
        _write_remote_code_checkpoint(source)
        config = _remote_toy_config()
        bridge = AutoBridge.from_hf_config(config)
        # AutoBridge.from_auto_config sets this for a reference checkpoint with remote code.
        bridge.trust_remote_code = True
        output = tmp_path / f"ling-export-{os.getpid()}"

        with patch.object(bridge, "save_hf_weights"):
            bridge.save_hf_pretrained([], output, source_path=source)

        exported = json.loads((output / "config.json").read_text())
        assert exported["model_type"] == "bailing_moe"
        assert exported["auto_map"] == _AUTO_MAP
        for name in ("configuration_bailing_moe_v2.py", "modeling_bailing_moe_v2.py"):
            assert (output / name).read_text() == (source / name).read_text()
        # Reload the config through the class that its auto_map names.
        module_name, class_name = exported["auto_map"]["AutoConfig"].split(".")
        spec = importlib.util.spec_from_file_location(module_name, output / f"{module_name}.py")
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, module_name, module)
        spec.loader.exec_module(module)
        reloaded = getattr(module, class_name).from_pretrained(output)
        ling = BailingMoeV2Bridge()
        assert ling.hf_config_to_model_config(reloaded) == ling.hf_config_to_model_config(config)


class TestBailingMoeV2Mappings:
    """Weight mappings cover every checkpoint tensor, MTP layers included."""

    def test_every_checkpoint_tensor_has_a_mapping(self):
        config = _toy_config(num_nextn_predict_layers=1)
        bridge = BailingMoeV2Bridge()
        bridge.hf_config = config
        registry = bridge.mapping_registry()
        names = _checkpoint_tensor_shapes(config)

        unmapped = [name for name in names if registry.hf_to_megatron_lookup(name) is None]

        assert unmapped == []
        # The MTP layer is checkpoint layer num_hidden_layers.
        assert "model.layers.4.eh_proj.weight" in names
        assert "model.layers.4.mlp.gate.expert_bias" in names

    @pytest.mark.parametrize(
        "name", ["Ling-mini-base-2.0", "Ling-mini-2.0", "Ling-flash-base-2.0", "Ling-flash-2.0"]
    )
    def test_every_released_checkpoint_tensor_has_a_mapping(self, name):
        """The tensor names of the full released checkpoints, MTP layer included."""
        config = _release_config(name)
        bridge = BailingMoeV2Bridge()
        bridge.hf_config = config
        registry = bridge.mapping_registry()

        unmapped = [
            tensor
            for tensor in _checkpoint_tensor_shapes(config)
            if registry.hf_to_megatron_lookup(tensor) is None
        ]

        assert unmapped == []

    def test_mtp_mappings_resolve_live_mcore_parameter_names(self) -> None:
        bridge = BailingMoeV2Bridge()
        bridge.hf_config = SimpleNamespace(num_hidden_layers=2, num_nextn_predict_layers=1)
        registry = bridge.mapping_registry()

        mtp_parameter_names = [
            "mtp.layers.0.enorm.weight",
            "mtp.layers.0.hnorm.weight",
            "mtp.layers.0.eh_proj.weight",
            "mtp.layers.0.final_layernorm.weight",
            "mtp.layers.0.mtp_model_layer.input_layernorm.weight",
            "mtp.layers.0.mtp_model_layer.self_attention.linear_qkv.weight",
            "mtp.layers.0.mtp_model_layer.self_attention.linear_qkv.layer_norm_weight",
            "mtp.layers.0.mtp_model_layer.self_attention.linear_proj.weight",
            "mtp.layers.0.mtp_model_layer.self_attention.q_layernorm.weight",
            "mtp.layers.0.mtp_model_layer.self_attention.k_layernorm.weight",
            "mtp.layers.0.mtp_model_layer.pre_mlp_layernorm.weight",
            "mtp.layers.0.mtp_model_layer.mlp.linear_fc1.layer_norm_weight",
            "mtp.layers.0.mtp_model_layer.mlp.router.weight",
            "mtp.layers.0.mtp_model_layer.mlp.router.expert_bias",
            "mtp.layers.0.mtp_model_layer.mlp.experts.linear_fc1.weight0",
            "mtp.layers.0.mtp_model_layer.mlp.experts.linear_fc2.weight0",
            "mtp.layers.0.mtp_model_layer.mlp.shared_experts.linear_fc1.weight",
            "mtp.layers.0.mtp_model_layer.mlp.shared_experts.linear_fc2.weight",
        ]

        missing = [
            name for name in mtp_parameter_names if registry.megatron_to_hf_lookup(name) is None
        ]

        assert missing == []
        mapping = registry.megatron_to_hf_lookup(
            "mtp.layers.0.mtp_model_layer.mlp.router.expert_bias"
        )
        assert mapping.hf_param == "model.layers.2.mlp.gate.expert_bias"

    def test_no_mtp_mappings_without_mtp_layers(self):
        bridge = BailingMoeV2Bridge()
        bridge.hf_config = SimpleNamespace(num_hidden_layers=2, num_nextn_predict_layers=0)
        registry = bridge.mapping_registry()

        assert registry.megatron_to_hf_lookup("mtp.layers.0.eh_proj.weight") is None
