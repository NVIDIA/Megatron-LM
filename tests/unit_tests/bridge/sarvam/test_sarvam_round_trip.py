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

"""Toy Sarvam MoE and Sarvam MLA checkpoints convert to Megatron and back exactly."""

import json
import types

import pytest
import torch
from safetensors.torch import save_file
from transformers import AutoConfig, PretrainedConfig

from megatron.bridge.models import AutoBridge
from megatron.bridge.models.sarvam.sarvam_config import _get_sarvam_moe_pipeline_layout
from megatron.bridge.models.sarvam.sarvam_mla_bridge import SarvamMLABridge
from megatron.bridge.models.sarvam.sarvam_moe_bridge import SarvamMoEBridge
from megatron.core import parallel_state
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from tests.unit_tests.bridge.sarvam.test_sarvam_config import _save_run_config
from tests.unit_tests.dist_checkpointing import TempNamedDir
from tests.unit_tests.test_utilities import Utils


class _SarvamMoEConfig(PretrainedConfig):
    """Reads sarvamai/sarvam-30b's ``config.json``; the release defines this class in remote code."""

    model_type = "sarvam_moe"


class _SarvamMLAConfig(PretrainedConfig):
    """Reads sarvamai/sarvam-105b's ``config.json``; the release defines this class in remote code."""

    model_type = "sarvam_mla"


_CONFIG_CLASSES = (_SarvamMoEConfig, _SarvamMLAConfig)


@pytest.fixture
def sarvam_config_classes():
    """Register the releases' config model types for the duration of a test, without remote code."""
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING

    for config_class in _CONFIG_CLASSES:
        AutoConfig.register(config_class.model_type, config_class, exist_ok=True)
    yield
    for config_class in _CONFIG_CLASSES:
        CONFIG_MAPPING._extra_content.pop(config_class.model_type, None)


def _toy_config(family: str, num_layers: int = 4) -> dict:
    """A toy in the ``config.json`` schema of the released checkpoints, which are FP32."""
    common = {
        "num_hidden_layers": num_layers,
        "hidden_size": 64,
        "intermediate_size": 128,
        "moe_intermediate_size": 32,
        "num_attention_heads": 4,
        "num_experts": 8,
        "num_experts_per_tok": 2,
        "num_shared_experts": 1,
        "first_k_dense_replace": 1,
        "routed_scaling_factor": 2.5,
        "moe_router_enable_expert_bias": True,
        "use_qk_norm": True,
        "hidden_act": "silu",
        "rms_norm_eps": 1e-6,
        "initializer_range": 0.006,
        "attention_dropout": 0.0,
        "tie_word_embeddings": False,
        "vocab_size": 256,
        "max_position_embeddings": 512,
        "dtype": "float32",
    }
    if family == "moe":
        return {
            "architectures": ["SarvamMoEForCausalLM"],
            "model_type": "sarvam_moe",
            **common,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "n_group": 1,
            "topk_group": 1,
            "norm_topk_prob": True,
            "score_function": "sigmoid",
            "router_dtype": "fp32",
            "rope_theta": 8000000,
            "rope_scaling": None,
        }
    if family == "mla":
        return {
            "architectures": ["SarvamMLAForCausalLM"],
            "model_type": "sarvam_mla",
            **common,
            "kv_lora_rank": 32,
            "qk_nope_head_dim": 16,
            "qk_rope_head_dim": 8,
            "v_head_dim": 16,
            "q_head_dim": 24,
            # The release sets head_dim to kv_lora_rank + qk_rope_head_dim for vLLM.
            "head_dim": 40,
            "rope_theta": 10000.0,
            "rope_scaling": {
                "type": "deepseek_yarn",
                "factor": 40,
                "beta_fast": 32,
                "beta_slow": 1,
                "mscale": 1.0,
                "mscale_all_dim": 1.0,
                "original_max_position_embeddings": 4096,
            },
        }
    raise ValueError(f"Unknown Sarvam family {family!r}.")


def _toy_state_dict(config: dict) -> dict[str, torch.Tensor]:
    """Random FP32 weights with the released checkpoints' tensor names."""
    hidden, heads = config["hidden_size"], config["num_attention_heads"]
    experts = config["num_experts"]
    generator = torch.Generator().manual_seed(1234)

    def matrix(*shape: int) -> torch.Tensor:
        return torch.randn(*shape, generator=generator).mul_(0.05)

    def norm(size: int) -> torch.Tensor:
        return torch.randn(size, generator=generator).mul_(0.1).add_(1.0)

    def mlp(prefix: str, intermediate: int) -> dict[str, torch.Tensor]:
        return {
            f"{prefix}.gate_proj.weight": matrix(intermediate, hidden),
            f"{prefix}.up_proj.weight": matrix(intermediate, hidden),
            f"{prefix}.down_proj.weight": matrix(hidden, intermediate),
        }

    is_mla = "kv_lora_rank" in config
    embedding = "model.embed_tokens.weight" if is_mla else "model.word_embeddings.weight"
    state = {
        embedding: matrix(config["vocab_size"], hidden),
        "model.norm.weight": norm(hidden),
        "lm_head.weight": matrix(config["vocab_size"], hidden),
    }
    for index in range(config["num_hidden_layers"]):
        prefix = f"model.layers.{index}"
        state[f"{prefix}.input_layernorm.weight"] = norm(hidden)
        state[f"{prefix}.post_attention_layernorm.weight"] = norm(hidden)
        if is_mla:
            rank, rope = config["kv_lora_rank"], config["qk_rope_head_dim"]
            nope, value = config["qk_nope_head_dim"], config["v_head_dim"]
            state.update(
                {
                    f"{prefix}.self_attn.q_proj.weight": matrix(heads * (nope + rope), hidden),
                    f"{prefix}.self_attn.kv_a_proj_with_mqa.weight": matrix(rank + rope, hidden),
                    f"{prefix}.self_attn.kv_a_layernorm.weight": norm(rank),
                    f"{prefix}.self_attn.kv_b_proj.weight": matrix(heads * (nope + value), rank),
                    f"{prefix}.self_attn.o_proj.weight": matrix(hidden, heads * value),
                }
            )
        else:
            head_dim, kv_heads = config["head_dim"], config["num_key_value_heads"]
            state.update(
                {
                    f"{prefix}.attention.query_key_value.weight": matrix(
                        (heads + 2 * kv_heads) * head_dim, hidden
                    ),
                    f"{prefix}.attention.dense.weight": matrix(hidden, heads * head_dim),
                    f"{prefix}.attention.query_layernorm.weight": norm(head_dim),
                    f"{prefix}.attention.key_layernorm.weight": norm(head_dim),
                }
            )
        if index < config["first_k_dense_replace"]:
            state.update(mlp(f"{prefix}.mlp", config["intermediate_size"]))
            continue
        bias_name = "e_score_correction_bias" if is_mla else "expert_bias"
        state[f"{prefix}.mlp.gate.weight"] = matrix(experts, hidden)
        state[f"{prefix}.mlp.gate.{bias_name}"] = torch.randn(experts, generator=generator)
        for expert in range(experts):
            state.update(mlp(f"{prefix}.mlp.experts.{expert}", config["moe_intermediate_size"]))
        state.update(
            mlp(
                f"{prefix}.mlp.shared_experts",
                config["moe_intermediate_size"] * config["num_shared_experts"],
            )
        )
    return state


def _write_checkpoint(path, config: dict, state: dict[str, torch.Tensor]) -> None:
    """Write the toy checkpoint on rank 0, then wait for it on every rank."""
    if torch.distributed.get_rank() == 0:
        path.mkdir(parents=True, exist_ok=True)
        (path / "config.json").write_text(json.dumps(config))
        save_file(state, path / "model.safetensors")
    torch.distributed.barrier()


class TestSarvamCheckpointCoverage:
    """Every tensor of a released-format checkpoint maps to a Megatron parameter."""

    @pytest.mark.parametrize(
        ("family", "bridge_class"), [("moe", SarvamMoEBridge), ("mla", SarvamMLABridge)]
    )
    def test_every_source_tensor_has_a_mapping(self, family, bridge_class):
        config = _toy_config(family)
        bridge = bridge_class()
        bridge.hf_config = types.SimpleNamespace(**config)
        registry = bridge.mapping_registry()

        unmapped = [
            key for key in _toy_state_dict(config) if registry.hf_to_megatron_lookup(key) is None
        ]

        assert unmapped == []


_MLA_ROTARY_FIELDS = (
    "rope_type",
    "rotary_scaling_factor",
    "original_max_position_embeddings",
    "beta_fast",
    "beta_slow",
    "mscale",
    "mscale_all_dim",
)


class TestSarvamMLAConfigExport:
    """A config export through AutoBridge keeps the saved model's MLA rotary settings."""

    @pytest.mark.parametrize(
        ("rope_type", "rotary_scaling_factor", "original_max_position_embeddings"),
        [("yarn", 40, 4096), ("yarn", 8.0, 2048), ("yarn", 1.0, 4096), ("rope", 40, 4096)],
        ids=["release", "changed", "no-scaling", "plain-rope"],
    )
    def test_auto_config_export_keeps_the_rotary_settings(
        self,
        sarvam_config_classes,
        tmp_path,
        rope_type,
        rotary_scaling_factor,
        original_max_position_embeddings,
    ):
        reference_path = tmp_path / "reference"
        reference_path.mkdir()
        (reference_path / "config.json").write_text(json.dumps(_toy_config("mla")))
        model_config = SarvamMLABridge().hf_config_to_model_config(
            AutoConfig.from_pretrained(reference_path)
        )
        model_config.rope_type = rope_type
        model_config.rotary_scaling_factor = rotary_scaling_factor
        model_config.original_max_position_embeddings = original_max_position_embeddings
        megatron_path = tmp_path / "megatron"
        megatron_path.mkdir()
        _save_run_config(model_config, megatron_path)

        bridge = AutoBridge.from_auto_config(str(megatron_path), str(reference_path))
        restored = SarvamMLABridge().hf_config_to_model_config(bridge.hf_pretrained)

        # Plain RoPE uses only the factor and mscale_all_dim, which scale MLA's softmax.
        if rope_type == "yarn":
            fields = _MLA_ROTARY_FIELDS
        else:
            fields = ("rope_type", "rotary_scaling_factor", "mscale_all_dim")
        for name in fields:
            assert getattr(restored, name) == getattr(model_config, name), name


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Builds a Megatron model on GPU.")
class TestSarvamWeightRoundTrip:
    """Toy checkpoints with the released layouts convert to Megatron and back exactly.

    The model is built like the conversion CLI builds it, without the mixed-precision wrapper, and
    in the releases' FP32, so every exported tensor must equal its source, dtype included.
    """

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    def _round_trip(self, tmp_path_dist_ckpt, name, config, tp, pp, ep):
        Utils.initialize_model_parallel(tp, pp, expert_model_parallel_size=ep)
        model_parallel_cuda_manual_seed(123)
        expected = _toy_state_dict(config)
        with TempNamedDir(tmp_path_dist_ckpt / name) as hf_path:
            _write_checkpoint(hf_path, config, expected)
            bridge = AutoBridge.from_hf_pretrained(hf_path)
            model_config = bridge.get_model_config()
            model_config.tensor_model_parallel_size = tp
            model_config.pipeline_model_parallel_size = pp
            model_config.expert_model_parallel_size = ep
            models = bridge.get_model(
                model_config, wrap_with_ddp=False, mixed_precision_wrapper=None
            )
            exported = dict(bridge.export_hf_weights(models, cpu=True, show_progress=False))
            torch.distributed.barrier()
        return models, expected, exported

    @staticmethod
    def _assert_exact(expected, exported):
        assert set(exported) == set(expected)
        for name, tensor in exported.items():
            assert tensor.dtype == expected[name].dtype, name
            assert torch.equal(tensor, expected[name]), name

    @pytest.mark.parametrize("family", ["moe", "mla"])
    @pytest.mark.parametrize(
        "tensor_parallel_size,pipeline_parallel_size,expert_parallel_size",
        [(1, 1, 1), (2, 1, 1), (1, 2, 1), (1, 1, 2), (2, 1, 2)],
        ids=("tp1", "tp2", "pp2", "ep2", "tp2_ep2"),
    )
    def test_checkpoint_round_trips_exactly(
        self,
        tmp_path_dist_ckpt,
        sarvam_config_classes,
        family,
        tensor_parallel_size,
        pipeline_parallel_size,
        expert_parallel_size,
    ):
        ranks = tensor_parallel_size * pipeline_parallel_size * expert_parallel_size
        if Utils.world_size % ranks:
            pytest.skip(f"Needs a multiple of {ranks} ranks.")
        name = (
            f"sarvam_{family}_round_trip_tp{tensor_parallel_size}"
            f"_pp{pipeline_parallel_size}_ep{expert_parallel_size}"
        )
        models, expected, exported = self._round_trip(
            tmp_path_dist_ckpt,
            name,
            _toy_config(family),
            tensor_parallel_size,
            pipeline_parallel_size,
            expert_parallel_size,
        )

        self._assert_exact(expected, exported)
        if family == "mla":
            # Sarvam MLA has no query LoRA and its checkpoints no query norm, so the model builds
            # none, while the KV norm stays fused into the KV up-projection.
            names = [name for model in models for name, _ in model.named_parameters()]
            query_norms = ("linear_q_proj.layer_norm_weight", "q_layernorm.weight")
            assert not [name for name in names if name.endswith(query_norms)]
            assert any(name.endswith("linear_kv_up_proj.layer_norm_weight") for name in names)

    def test_uneven_pipeline_layout_round_trips_exactly(
        self, tmp_path_dist_ckpt, sarvam_config_classes
    ):
        """Sarvam MoE's 19 decoder layers split 10 + 9 across two pipeline stages."""
        if Utils.world_size % 2:
            pytest.skip("Needs a multiple of 2 ranks.")
        models, expected, exported = self._round_trip(
            tmp_path_dist_ckpt,
            "sarvam_moe_round_trip_uneven_pp2",
            _toy_config("moe", num_layers=19),
            tp=1,
            pp=2,
            ep=1,
        )

        model_config = models[0].model_config
        assert model_config.pipeline_model_parallel_layout.input_data == (
            _get_sarvam_moe_pipeline_layout(2)
        )
        stage = parallel_state.get_pipeline_model_parallel_rank()
        assert len(models[0].decoder.layers) == (10, 9)[stage]
        self._assert_exact(expected, exported)
