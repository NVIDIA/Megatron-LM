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

# Adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/98c436ee3a9a484643e40cc6814dcd1e531073ef/tests/unit_tests/models/mistral/test_mistral_bridge.py
# Source license: Apache-2.0.

"""Unit tests for the builder-backed Mistral bridge."""

import json
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch
import torch.nn.functional as F
import yaml
from transformers import AutoConfig, AutoModelForCausalLM, MistralConfig, MistralForCausalLM
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

from megatron.bridge.models import AutoBridge
from megatron.bridge.models.gpt.model_config import BridgeGPTModelConfig
from megatron.bridge.models.mistral.mistral_bridge import MistralBridge
from megatron.core.models.common.embeddings.yarn_rotary_pos_embedding import (
    _yarn_get_concentration_factor,
)
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.training.config import (
    CheckpointConfig,
    InferenceConfigContainer,
    InferenceSetupConfig,
)
from tests.unit_tests.dist_checkpointing import TempNamedDir
from tests.unit_tests.test_utilities import Utils

_YARN = {
    "rope_type": "yarn",
    "factor": 4.0,
    "original_max_position_embeddings": 1024,
    "beta_fast": 24.0,
    "beta_slow": 2.0,
    "mscale": 0.8,
    "mscale_all_dim": 0.5,
    "truncate": False,
}

# Ministral 8B Instruct 2410's config.json (revision 2f494a19): full attention on every fourth
# layer, sliding-window attention on the others.
_MINISTRAL_8B_LAYER_TYPES = ["full_attention"] + ["sliding_attention"] * 3
_MINISTRAL_8B_CONFIG = {
    "architectures": ["MistralForCausalLM"],
    "head_dim": 128,
    "hidden_size": 4096,
    "intermediate_size": 12288,
    "layer_types": _MINISTRAL_8B_LAYER_TYPES * 9,
    "max_position_embeddings": 32768,
    "model_type": "mistral",
    "num_attention_heads": 32,
    "num_hidden_layers": 36,
    "num_key_value_heads": 8,
    "rms_norm_eps": 1e-05,
    "rope_theta": 100000000.0,
    "sliding_window": 32768,
    "tie_word_embeddings": False,
    "torch_dtype": "bfloat16",
    "vocab_size": 131072,
}


def _mistral_config(**overrides) -> MistralConfig:
    values = dict(
        num_hidden_layers=2,
        hidden_size=64,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=4096,
        vocab_size=128,
        rope_theta=1000000.0,
        torch_dtype="bfloat16",
    )
    values.update(overrides)
    config = MistralConfig(**values)
    config.architectures = ["MistralForCausalLM"]
    return config


def test_conversion_uses_builder_config():
    assert MistralBridge.MODEL_CONFIG_CLASS is BridgeGPTModelConfig
    assert "provider_bridge" not in MistralBridge.__dict__


def test_hf_config_to_model_config_uses_direct_mapping():
    config = _mistral_config(sliding_window=32, head_dim=32)

    model_config = MistralBridge().hf_config_to_model_config(config)

    assert isinstance(model_config, BridgeGPTModelConfig)
    assert model_config.normalization == "RMSNorm"
    assert model_config.activation_func is F.silu
    assert model_config.gated_linear_unit is True
    assert model_config.add_bias_linear is False
    assert model_config.position_embedding_type == "rope"
    assert model_config.rotary_base == 1000000.0
    assert model_config.kv_channels == 32
    assert list(model_config.window_size) == [31, 0]
    assert model_config.cp_comm_type == "a2a"


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        (
            {"sliding_window": 32},
            {
                "window_size": [31, 0],
                "cp_comm_type": "a2a",
                "kv_channels": 16,
                "share_embeddings_and_output_weights": False,
                "params_dtype": torch.bfloat16,
            },
        ),
        (
            {"sliding_window": None, "head_dim": 32},
            {"window_size": None, "cp_comm_type": None, "kv_channels": 32},
        ),
        (
            {"sliding_window": None, "tie_word_embeddings": True, "torch_dtype": "float16"},
            {
                "share_embeddings_and_output_weights": True,
                "fp16": True,
                "bf16": False,
                "params_dtype": torch.float16,
            },
        ),
        ({"sliding_window": None, "rope_scaling": _YARN}, {"position_embedding_type": "yarn"}),
    ],
    ids=["ministral_like", "nemo_like", "tied_fp16", "yarn"],
)
def test_model_config_maps_checkpoint_variants(overrides, expected):
    model_config = MistralBridge().hf_config_to_model_config(_mistral_config(**overrides))

    assert model_config.num_layers == 2
    assert model_config.hidden_size == 64
    assert model_config.ffn_hidden_size == 128
    assert model_config.num_attention_heads == 4
    assert model_config.num_query_groups == 2
    assert model_config.vocab_size == 128
    assert model_config.seq_length == 4096
    assert model_config.layernorm_epsilon == 1e-6
    assert model_config.init_method_std == 0.02
    assert model_config.attention_dropout == 0.0
    assert model_config.hidden_dropout == 0.0
    for field_name, value in expected.items():
        actual = getattr(model_config, field_name)
        if field_name == "window_size" and actual is not None:
            actual = list(actual)
        assert actual == value, field_name


def test_yarn_rope_scaling_maps_to_yarn_fields():
    """YaRN-scaled checkpoints build with the YaRN fields of the shared mapping."""
    config = _mistral_config(sliding_window=None, rope_scaling=_YARN)

    built = MistralBridge().hf_config_to_model_config(config)

    assert built.position_embedding_type == "yarn"
    assert built.yarn_rotary_scaling_factor == 4.0
    assert built.yarn_original_max_position_embeddings == 1024
    assert built.yarn_beta_fast == 24.0
    assert built.yarn_beta_slow == 2.0
    assert built.yarn_mscale == 0.8
    assert built.yarn_mscale_all_dim == 0.5
    assert built.yarn_correction_range_round_to_int is False
    # Megatron Core scales attention by the factor Transformers applies to this checkpoint.
    _, hf_attention_factor = ROPE_INIT_FUNCTIONS["yarn"](config, device="cpu")
    applied = _yarn_get_concentration_factor(
        built.yarn_rotary_scaling_factor, built.yarn_mscale, built.yarn_mscale_all_dim
    )
    assert applied == pytest.approx(hf_attention_factor, rel=1e-12)


@pytest.mark.parametrize(
    "rope_scaling",
    [dict(_YARN, attention_factor=1.7), dict(_YARN, mscale_all_dim=0.0)],
    ids=["explicit_attention_factor", "zero_mscale_all_dim"],
)
def test_rejects_yarn_attention_factors_megatron_core_cannot_apply(rope_scaling):
    """A YaRN attention factor that Megatron Core would compute differently fails conversion."""
    config = _mistral_config(sliding_window=None, rope_scaling=rope_scaling)
    _, hf_attention_factor = ROPE_INIT_FUNCTIONS["yarn"](config, device="cpu")
    megatron_core_factor = _yarn_get_concentration_factor(
        rope_scaling["factor"], rope_scaling["mscale"], rope_scaling["mscale_all_dim"]
    )
    assert hf_attention_factor != pytest.approx(megatron_core_factor)

    with pytest.raises(ValueError, match="Unsupported YaRN attention factor"):
        MistralBridge().hf_config_to_model_config(config)


@pytest.mark.parametrize(
    "rope_scaling",
    [{"rope_type": "linear", "factor": 2.0}, {"rope_type": "dynamic", "factor": 2.0}],
    ids=["linear", "dynamic"],
)
def test_rejects_rope_types_the_bridge_does_not_convert(rope_scaling):
    """Scaled RoPE that the shared mapping does not convert fails instead of becoming plain RoPE."""
    config = _mistral_config(sliding_window=None, rope_scaling=rope_scaling)

    with pytest.raises(ValueError, match="Unsupported RoPE type"):
        MistralBridge().hf_config_to_model_config(config)


def _ministral_8b_model_config(tmp_path) -> BridgeGPTModelConfig:
    (tmp_path / "config.json").write_text(json.dumps(_MINISTRAL_8B_CONFIG))
    config = AutoConfig.from_pretrained(tmp_path)
    # Transformers reads a Mistral config that lists layer_types as a Ministral config.
    assert config.model_type == "ministral"

    bridge = AutoBridge.from_hf_config(config)

    assert type(bridge._model_bridge) is MistralBridge
    return bridge.get_model_config()


def test_layer_types_map_to_per_layer_sliding_windows(tmp_path):
    model_config = _ministral_8b_model_config(tmp_path)

    assert list(model_config.window_size) == [32767, 0]
    assert model_config.window_attn_skip_freq == [0, 1, 1, 1] * 9
    hf_config = MistralBridge.megatron_to_hf_config(model_config)
    assert hf_config["sliding_window"] == 32768
    assert hf_config["layer_types"] == _MINISTRAL_8B_CONFIG["layer_types"]


def test_per_layer_sliding_windows_survive_the_run_config(tmp_path):
    model_config = _ministral_8b_model_config(tmp_path)
    _save_run_config(tmp_path / "checkpoint", model_config)

    run_config = tmp_path / "checkpoint" / "run_config.yaml"
    restored = BridgeGPTModelConfig.from_dict(yaml.safe_load(run_config.read_text())["model"])

    assert restored.window_attn_skip_freq == [0, 1, 1, 1] * 9
    hf_config = MistralBridge.megatron_to_hf_config(restored)
    assert hf_config["layer_types"] == _MINISTRAL_8B_CONFIG["layer_types"]


@pytest.mark.parametrize(
    "layer_types",
    [["sliding_attention"] * 3, ["full_attention", "chunked_attention"]],
    ids=["wrong_length", "unknown_type"],
)
def test_rejects_layer_types_that_are_not_one_window_type_per_layer(layer_types):
    config = _mistral_config(sliding_window=32)
    config.layer_types = layer_types

    with pytest.raises(ValueError, match="Unsupported layer_types"):
        MistralBridge().hf_config_to_model_config(config)


def test_layer_types_without_sliding_window_set_no_window():
    config = _mistral_config(sliding_window=None)
    config.layer_types = ["sliding_attention", "full_attention"]

    model_config = MistralBridge().hf_config_to_model_config(config)

    assert model_config.window_size is None
    assert model_config.window_attn_skip_freq is None
    hf_config = MistralBridge.megatron_to_hf_config(model_config)
    assert hf_config["layer_types"] == ["full_attention"] * 2


@pytest.mark.parametrize(
    ("sliding_window", "layer_type"), [(32, "sliding_attention"), (None, "full_attention")]
)
def test_megatron_to_hf_config_from_model_config(sliding_window, layer_type):
    model_config = MistralBridge().hf_config_to_model_config(
        _mistral_config(sliding_window=sliding_window)
    )

    hf_config = MistralBridge.megatron_to_hf_config(model_config)

    assert hf_config["sliding_window"] == sliding_window
    assert hf_config["num_hidden_layers"] == 2
    assert hf_config["architectures"] == ["MistralForCausalLM"]
    assert hf_config["layer_types"] == [layer_type] * 2


def _save_run_config(checkpoint_dir: Path, model_config: BridgeGPTModelConfig) -> None:
    """Write the run config of a Megatron checkpoint, which a config-only export reads."""
    checkpoint_dir.mkdir()
    InferenceConfigContainer(
        model=model_config,
        inference=InferenceSetupConfig(),
        checkpoint=CheckpointConfig(save=str(checkpoint_dir), save_optim=False, save_rng=False),
    ).to_yaml(str(checkpoint_dir / "run_config.yaml"))


@pytest.fixture
def config_only_checkpoint(monkeypatch):
    """The run-config loader expects a torch_dist checkpoint; these tests use only its config."""
    from megatron.bridge.models.conversion import checkpoint as checkpoint_module

    monkeypatch.setattr(
        checkpoint_module.dist_checkpointing,
        "check_is_distributed_checkpoint",
        lambda *args, **kwargs: True,
    )


def _export_config(tmp_path: Path, model_config: BridgeGPTModelConfig, reference: MistralConfig):
    """Return the Hugging Face config that an export of ``model_config`` against ``reference`` writes."""
    _save_run_config(tmp_path / "checkpoint", model_config)
    reference.save_pretrained(tmp_path / "reference")
    bridge = AutoBridge.from_auto_config(str(tmp_path / "checkpoint"), str(tmp_path / "reference"))
    return bridge.hf_pretrained


@pytest.mark.parametrize(
    ("sliding_window", "layer_type"),
    [(16, "sliding_attention"), (None, "full_attention")],
    ids=["every_layer_windowed", "no_window"],
)
def test_config_only_export_keeps_the_checkpoint_layer_types(
    tmp_path, config_only_checkpoint, sliding_window, layer_type
):
    """A reference's per-layer attention types do not replace the checkpoint's own."""
    model_config = MistralBridge().hf_config_to_model_config(
        _mistral_config(sliding_window=sliding_window, num_hidden_layers=4)
    )
    reference = _mistral_config(
        sliding_window=16, num_hidden_layers=4, layer_types=_MINISTRAL_8B_LAYER_TYPES
    )

    exported = _export_config(tmp_path, model_config, reference)

    assert exported.layer_types == [layer_type] * 4
    assert exported.sliding_window == sliding_window


@pytest.mark.parametrize(
    ("checkpoint_rope_scaling", "reference_rope_scaling", "rope_type"),
    [(None, _YARN, "default"), (_YARN, None, "yarn")],
    ids=["unscaled_checkpoint", "yarn_checkpoint"],
)
def test_config_only_export_keeps_the_checkpoint_rope_scaling(
    tmp_path, config_only_checkpoint, checkpoint_rope_scaling, reference_rope_scaling, rope_type
):
    """The exported RoPE scaling is the checkpoint's, whatever the reference uses."""
    model_config = MistralBridge().hf_config_to_model_config(
        _mistral_config(sliding_window=None, rope_scaling=checkpoint_rope_scaling)
    )
    reference = _mistral_config(sliding_window=None, rope_scaling=reference_rope_scaling)

    exported = _export_config(tmp_path, model_config, reference)

    assert exported.rope_parameters["rope_type"] == rope_type
    reimported = MistralBridge().hf_config_to_model_config(exported)
    assert reimported.position_embedding_type == model_config.position_embedding_type


def test_autobridge_selects_mistral_bridge():
    config = _mistral_config(sliding_window=32)

    bridge = AutoBridge.from_hf_config(config)

    assert AutoBridge.supports(config) is True
    assert type(bridge._model_bridge) is MistralBridge
    assert isinstance(bridge.get_model_config(), BridgeGPTModelConfig)

    non_causal_config = Mock()
    non_causal_config.architectures = ["MistralModel"]
    assert AutoBridge.supports(non_causal_config) is False


@pytest.mark.parametrize(
    ("megatron_param", "hf_param"),
    [
        ("embedding.word_embeddings.weight", "model.embed_tokens.weight"),
        ("output_layer.weight", "lm_head.weight"),
        ("decoder.final_layernorm.weight", "model.norm.weight"),
        (
            "decoder.layers.0.self_attention.linear_qkv.layer_norm_weight",
            "model.layers.0.input_layernorm.weight",
        ),
        (
            "decoder.layers.1.mlp.linear_fc1.layer_norm_weight",
            "model.layers.1.post_attention_layernorm.weight",
        ),
        (
            "decoder.layers.0.self_attention.linear_proj.weight",
            "model.layers.0.self_attn.o_proj.weight",
        ),
        ("decoder.layers.1.mlp.linear_fc2.weight", "model.layers.1.mlp.down_proj.weight"),
    ],
)
def test_one_to_one_mappings(megatron_param, hf_param):
    mapping = MistralBridge().mapping_registry().megatron_to_hf_lookup(megatron_param)

    assert mapping is not None
    assert mapping.hf_param == hf_param


def test_fused_mappings():
    registry = MistralBridge().mapping_registry()

    qkv = registry.megatron_to_hf_lookup("decoder.layers.3.self_attention.linear_qkv.weight")
    assert qkv.hf_param == {
        "q": "model.layers.3.self_attn.q_proj.weight",
        "k": "model.layers.3.self_attn.k_proj.weight",
        "v": "model.layers.3.self_attn.v_proj.weight",
    }
    fc1 = registry.megatron_to_hf_lookup("decoder.layers.3.mlp.linear_fc1.weight")
    assert fc1.hf_param == {
        "gate": "model.layers.3.mlp.gate_proj.weight",
        "up": "model.layers.3.mlp.up_proj.weight",
    }


def _bf16_mistral_model(config: MistralConfig) -> MistralForCausalLM:
    """Return a seeded BF16 model whose norm gains are not all ones, so a swapped norm fails."""
    torch.manual_seed(1234)
    model = MistralForCausalLM(config)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name.endswith("norm.weight"):
                parameter.uniform_(0.5, 1.5)
    return model.to(torch.bfloat16).eval()


def _megatron_logits(model, input_ids: torch.Tensor, vocab_size: int) -> torch.Tensor:
    model.eval()
    with torch.no_grad():
        logits = model(
            input_ids=input_ids.cuda(),
            position_ids=torch.arange(input_ids.shape[1], device="cuda").unsqueeze(0),
            attention_mask=None,
        )
    return logits[..., :vocab_size].float().cpu()


def _eager_logits(model, input_ids: torch.Tensor) -> torch.Tensor:
    model.config._attn_implementation = "eager"
    with torch.no_grad():
        return model.eval()(input_ids).logits


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Builds a Megatron model on GPU.")
class TestMistralGPU:
    """Conversion through Megatron-LM's GPT builder, against Transformers' Mistral model."""

    def setup_method(self, method):
        Utils.initialize_model_parallel(1, 1)
        model_parallel_cuda_manual_seed(1234)

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    @pytest.mark.parametrize(
        ("overrides", "expected_window", "expected_skip_freq"),
        [
            ({"sliding_window": 16}, [15, 0], None),
            (
                {
                    "sliding_window": 16,
                    "num_hidden_layers": 4,
                    "layer_types": _MINISTRAL_8B_LAYER_TYPES,
                },
                [15, 0],
                [0, 1, 1, 1],
            ),
            ({"sliding_window": None, "head_dim": 32}, None, None),
            ({"sliding_window": None, "tie_word_embeddings": True}, None, None),
        ],
        ids=["sliding_window", "ministral_layer_types", "nemo_like_head_dim", "tied"],
    )
    def test_hf_weights_round_trip_exactly(
        self, tmp_path_dist_ckpt, overrides, expected_window, expected_skip_freq
    ):
        config = _mistral_config(**overrides)
        hf_model = _bf16_mistral_model(config)
        expected = {name: tensor.detach().cpu() for name, tensor in hf_model.state_dict().items()}
        if config.tie_word_embeddings:
            # The tied head is the embedding; the checkpoint stores it once.
            expected.pop("lm_head.weight")

        # Transformers saves only on rank 0 once torch.distributed is initialized, so every rank
        # reads the checkpoint from one shared directory.
        with TempNamedDir(tmp_path_dist_ckpt / "mistral_round_trip") as hf_path:
            if torch.distributed.get_rank() == 0:
                hf_model.save_pretrained(hf_path)
            torch.distributed.barrier()
            bridge = AutoBridge.from_hf_pretrained(hf_path)
            models = bridge.get_model(wrap_with_ddp=False)
            exported = {
                name: tensor
                for name, tensor in bridge.export_hf_weights(models, cpu=True, show_progress=False)
            }

        transformer = models[0].model_config.transformer
        window = transformer.window_size
        assert (list(window) if window is not None else None) == expected_window
        assert transformer.window_attn_skip_freq == expected_skip_freq
        assert transformer.kv_channels == config.head_dim
        assert set(exported) == set(expected)
        for name, tensor in exported.items():
            assert tensor.dtype == expected[name].dtype, name
            torch.testing.assert_close(tensor, expected[name], rtol=0, atol=0, msg=name)

    def test_sliding_window_logits_match_transformers(self, tmp_path_dist_ckpt):
        """Megatron attends to the same ``sliding_window`` tokens as Transformers.

        The Hugging Face window counts the current token, so it is one more than MCore's left
        window; a window off by one either way moves the logits far more than BF16 does.
        """
        window, seq_length = 4, 32
        config = _mistral_config(sliding_window=window)
        hf_model = _bf16_mistral_model(config)
        input_ids = torch.randint(
            0, config.vocab_size, (1, seq_length), generator=torch.Generator().manual_seed(0)
        )

        with TempNamedDir(tmp_path_dist_ckpt / "mistral_sliding_window") as hf_path:
            if torch.distributed.get_rank() == 0:
                hf_model.save_pretrained(hf_path)
            torch.distributed.barrier()
            model = AutoBridge.from_hf_pretrained(hf_path).get_model(wrap_with_ddp=False)[0]

        logits = _megatron_logits(model, input_ids, config.vocab_size)

        # FP32 references on the converted BF16 weights; only the attention window differs.
        reference_model = hf_model.float()

        def reference_logits(sliding_window):
            reference_model.config.sliding_window = sliding_window
            return _eager_logits(reference_model, input_ids)

        def max_error(reference):
            # Windows differ from the first position whose context exceeds them.
            return (logits - reference)[:, window - 1 :].abs().max().item()

        error = max_error(reference_logits(window))
        off_by_one = min(
            max_error(reference_logits(window - 1)), max_error(reference_logits(window + 1))
        )
        assert error < 0.1 * off_by_one, (error, off_by_one)

    def test_layer_types_logits_match_transformers_ministral(self, tmp_path_dist_ckpt):
        """Megatron leaves the ``full_attention`` layers unwindowed, like Transformers.

        Transformers runs a Mistral checkpoint that lists ``layer_types`` as its Ministral model;
        its Mistral model would window every layer.
        """
        window, seq_length = 4, 32
        config = _mistral_config(
            sliding_window=window, num_hidden_layers=4, layer_types=_MINISTRAL_8B_LAYER_TYPES
        )
        hf_model = _bf16_mistral_model(config)
        input_ids = torch.randint(
            0, config.vocab_size, (1, seq_length), generator=torch.Generator().manual_seed(0)
        )

        with TempNamedDir(tmp_path_dist_ckpt / "mistral_layer_types") as hf_path:
            if torch.distributed.get_rank() == 0:
                hf_model.save_pretrained(hf_path)
            torch.distributed.barrier()
            model = AutoBridge.from_hf_pretrained(hf_path).get_model(wrap_with_ddp=False)[0]
            reference_model = AutoModelForCausalLM.from_pretrained(hf_path, dtype=torch.float32)

        assert type(reference_model).__name__ == "MinistralForCausalLM"
        logits = _megatron_logits(model, input_ids, config.vocab_size)

        def max_error(reference):
            return (logits - reference)[:, window - 1 :].abs().max().item()

        error = max_error(_eager_logits(reference_model, input_ids))
        every_layer_windowed = max_error(_eager_logits(hf_model.float(), input_ids))
        assert error < 0.1 * every_layer_windowed, (error, every_layer_windowed)
