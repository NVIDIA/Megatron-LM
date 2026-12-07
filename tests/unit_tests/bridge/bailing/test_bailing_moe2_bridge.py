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

"""Unit tests for the Ling 2.0 (Bailing MoE V2) bridge and its local Hugging Face classes."""

import json
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from safetensors.torch import save_file
from transformers import AutoConfig, AutoModelForCausalLM

from megatron.bridge.conversion.model_bridge import get_model_bridge
from megatron.bridge.models import AutoBridge
from megatron.bridge.models.bailing.bailing_moe_v2.bailing_moe2_bridge import BailingMoeV2Bridge
from megatron.bridge.models.bailing.bailing_moe_v2.modeling.configuration_bailing_moe_v2 import (
    BailingMoeV2Config,
)
from megatron.bridge.models.bailing.bailing_moe_v2.modeling.modeling_bailing_moe_v2 import (
    BailingMoeV2Attention,
    BailingMoeV2ForCausalLM,
    BailingMoeV2Gate,
    BailingMoeV2RotaryEmbedding,
    BailingMoeV2SdpaAttention,
    apply_rotary_pos_emb,
)
from megatron.bridge.models.common.gpt.model_config import BridgeGPTModelConfig
from megatron.core.models.common.embeddings.rope_utils import _apply_rotary_pos_emb_bshd
from megatron.core.models.common.embeddings.rotary_pos_embedding import RotaryEmbedding
from megatron.core.transformer.moe.moe_utils import topk_routing_with_score_function

_ABSENT = object()

# config.json of inclusionAI/Ling-mini-base-2.0 @ 1b53ca4c, without auto_map. The release
# declares model_type "bailing_moe"; the local config class registers "bailing_moe_v2".
_LING_MINI_BASE = {
    "architectures": ["BailingMoeV2ForCausalLM"],
    "attention_dropout": 0.0,
    "num_hidden_layers": 20,
    "hidden_size": 2048,
    "intermediate_size": 5120,
    "eos_token_id": 156892,
    "pad_token_id": 156892,
    "first_k_dense_replace": 1,
    "hidden_act": "silu",
    "max_position_embeddings": 32768,
    "model_type": "bailing_moe_v2",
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


def _release_config(name: str) -> BailingMoeV2Config:
    values = _release_config_dict(name)
    architectures = values.pop("architectures")
    values.pop("model_type")
    config = BailingMoeV2Config(**values)
    config.architectures = architectures
    return config


def _toy_config(**overrides) -> BailingMoeV2Config:
    values = dict(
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
        torch_dtype="bfloat16",
    )
    values.update(overrides)
    config = BailingMoeV2Config(**values)
    config.architectures = ["BailingMoeV2ForCausalLM"]
    return config


def _write_run_config(model_config: BridgeGPTModelConfig, path) -> None:
    """Write ``model_config`` to run_config.yaml as MLM's checkpoint saver does."""
    from megatron.bridge.conversion import checkpoint as checkpoint_module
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
    from megatron.bridge.conversion import checkpoint as checkpoint_module

    with patch.object(
        checkpoint_module.dist_checkpointing, "check_is_distributed_checkpoint", return_value=True
    ):
        yield


def _exported_config(model_config: BridgeGPTModelConfig, reference: dict, path) -> dict:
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


class TestBailingMoeV2Registration:
    def test_autobridge_registration(self):
        config = _release_config("Ling-mini-2.0")

        assert AutoBridge.supports(config)
        bridge = get_model_bridge("BailingMoeV2ForCausalLM", hf_config=config)
        assert isinstance(bridge, BailingMoeV2Bridge)

    def test_top_level_model_registration(self):
        from megatron.bridge.models import BailingMoeV2Bridge as RegisteredBailingMoeV2Bridge

        assert RegisteredBailingMoeV2Bridge is BailingMoeV2Bridge


class TestBailingMoeV2ExportedConfig:
    """The config the conversion CLI exports through AutoBridge.from_auto_config."""

    @pytest.mark.parametrize("name", ["Ling-mini-base-2.0", "Ling-mini-2.0", "Ling-flash-2.0"])
    def test_release_config_exports_unchanged(self, tmp_path, name):
        model_config = BailingMoeV2Bridge().hf_config_to_model_config(_release_config(name))

        exported = _exported_config(model_config, _release_config_dict(name), tmp_path)

        expected = BailingMoeV2Config.from_pretrained(tmp_path / "hf").to_dict()
        expected.pop("_name_or_path")
        assert exported == expected

    def test_model_without_mtp_exports_no_mtp_layers(self, tmp_path):
        model_config = BailingMoeV2Bridge().hf_config_to_model_config(
            _release_config("Ling-mini-base-2.0")
        )
        model_config.mtp_num_layers = None

        exported = _exported_config(
            model_config, _release_config_dict("Ling-mini-base-2.0"), tmp_path
        )

        assert exported["num_nextn_predict_layers"] == 0
        reimported = BailingMoeV2Bridge().hf_config_to_model_config(
            BailingMoeV2Config.from_dict(exported)
        )
        assert reimported.mtp_num_layers == 0

    def test_dense_layer_count_follows_model(self, tmp_path):
        model_config = BailingMoeV2Bridge().hf_config_to_model_config(
            _release_config("Ling-mini-2.0")
        )
        model_config.moe_layer_freq = [0, 0] + [1] * 18

        exported = _exported_config(model_config, _release_config_dict("Ling-mini-2.0"), tmp_path)

        assert exported["first_k_dense_replace"] == 2


class TestBailingMoeV2LocalClasses:
    """The local config and model classes resolve through the Transformers Auto classes."""

    def test_auto_classes_resolve_local_classes(self, tmp_path):
        _release_config("Ling-mini-2.0").save_pretrained(tmp_path)

        config = AutoConfig.from_pretrained(tmp_path)

        assert type(config) is BailingMoeV2Config
        assert AutoModelForCausalLM._model_mapping[BailingMoeV2Config] is BailingMoeV2ForCausalLM

    def test_attention_rope_dim_reads_partial_rotary_factor(self) -> None:
        """Transformers 5.20+ keeps partial_rotary_factor only in rope_parameters, not as an attribute."""
        config = BailingMoeV2Config(
            hidden_size=64,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            partial_rotary_factor=0.5,
        )

        assert BailingMoeV2Attention(config, layer_idx=0).rope_dim == 8

    def test_default_rope_rotates_partial_head_dim_like_remote_code(self):
        """Ling 2.0 rotates the first half of each head with Transformers 4's default RoPE."""
        config = _release_config("Ling-mini-2.0")
        rotary_embedding = BailingMoeV2RotaryEmbedding(config)
        position_ids = torch.arange(16)[None]

        cos, sin = rotary_embedding(torch.zeros(1, 16, 8), position_ids)

        # Transformers 4.52 _compute_default_rope_parameters with partial_rotary_factor=0.5.
        dim = 64
        expected = 1.0 / (600000 ** (torch.arange(0, dim, 2, dtype=torch.int64).float() / dim))
        assert torch.equal(rotary_embedding.inv_freq, expected)
        assert cos.shape[-1] == sin.shape[-1] == dim

    def test_from_pretrained_restores_rotary_frequencies(self, tmp_path):
        """Transformers 5 restores the non-persistent inv_freq buffer only through _init_weights."""
        config = _toy_config(partial_rotary_factor=0.5, torch_dtype="float32")
        config._attn_implementation = "eager"
        torch.manual_seed(0)
        model = BailingMoeV2ForCausalLM(config).eval()
        config.save_pretrained(tmp_path)
        state_dict = {name: tensor.contiguous() for name, tensor in model.state_dict().items()}
        save_file(state_dict, tmp_path / "model.safetensors")

        loaded = BailingMoeV2ForCausalLM.from_pretrained(
            tmp_path, dtype=torch.float32, attn_implementation="eager"
        ).eval()

        # head_dim 8 with partial_rotary_factor 0.5 rotates 4 channels.
        expected = 1.0 / (
            config.rope_theta ** (torch.arange(0, 4, 2, dtype=torch.int64).float() / 4)
        )
        assert torch.equal(model.model.rotary_emb.inv_freq, expected)
        assert torch.equal(loaded.model.rotary_emb.inv_freq, expected)
        input_ids = torch.arange(12)[None]
        with torch.no_grad():
            actual = loaded(input_ids=input_ids, use_cache=False).logits
            reference = model(input_ids=input_ids, use_cache=False).logits
        assert torch.equal(actual, reference)

    def test_generation_with_mtp_layer_matches_model_without_it(self):
        """Cached generation runs only the decoder layers, so the MTP layer changes no token."""
        config = _toy_config(num_nextn_predict_layers=1, torch_dtype="float32")
        config._attn_implementation = "eager"
        torch.manual_seed(0)
        model = BailingMoeV2ForCausalLM(config).eval()
        reference_config = _toy_config(torch_dtype="float32")
        reference_config._attn_implementation = "eager"
        reference = BailingMoeV2ForCausalLM(reference_config).eval()
        missing, unexpected = reference.load_state_dict(model.state_dict(), strict=False)
        assert not missing
        assert unexpected and all(name.startswith("model.layers.4.") for name in unexpected)
        input_ids = torch.arange(2, 14).reshape(2, 6)
        generate_kwargs = dict(
            attention_mask=torch.ones_like(input_ids),
            max_new_tokens=3,
            do_sample=False,
            output_scores=True,
            return_dict_in_generate=True,
        )

        with torch.no_grad():
            generated = model.generate(input_ids, **generate_kwargs)
            expected = reference.generate(input_ids, **generate_kwargs)

        assert torch.equal(generated.sequences, expected.sequences)
        assert len(generated.scores) == len(expected.scores) == 3
        for scores, expected_scores in zip(generated.scores, expected.scores):
            assert torch.equal(scores, expected_scores)

    def test_mtp_layer_keeps_out_of_the_cache(self):
        """Without cached tokens the MTP layer runs, but it adds no cache entry of its own."""
        config = _toy_config(num_nextn_predict_layers=1, torch_dtype="float32")
        config._attn_implementation = "eager"
        torch.manual_seed(0)
        model = BailingMoeV2ForCausalLM(config).eval()
        input_ids = torch.arange(2, 14).reshape(2, 6)

        with torch.no_grad():
            cached = model(input_ids=input_ids, use_cache=True)
            uncached = model(input_ids=input_ids, use_cache=False)

        assert len(cached.past_key_values) == config.num_hidden_layers
        assert torch.equal(cached.logits, uncached.logits)
        assert torch.equal(cached.mtp_logits[0], uncached.mtp_logits[0])

    def test_mtp_loss_shifts_labels_within_each_sequence(self):
        """The MTP layer at position t predicts token t + 2 of the same sequence."""
        config = _toy_config(
            num_nextn_predict_layers=1, mtp_loss_scaling_factor=0.3, torch_dtype="float32"
        )
        config._attn_implementation = "eager"
        torch.manual_seed(0)
        model = BailingMoeV2ForCausalLM(config).eval()
        input_ids = torch.arange(2, 14).reshape(2, 6)

        with torch.no_grad():
            output = model(input_ids=input_ids, labels=input_ids, use_cache=False)

        vocab_size = config.vocab_size
        expected_loss = torch.nn.functional.cross_entropy(
            output.logits[:, :-1].reshape(-1, vocab_size), input_ids[:, 1:].reshape(-1)
        )
        expected_mtp_loss = torch.nn.functional.cross_entropy(
            output.mtp_logits[0][:, :-2].reshape(-1, vocab_size), input_ids[:, 2:].reshape(-1)
        )
        torch.testing.assert_close(output.mtp_loss[0], expected_mtp_loss)
        torch.testing.assert_close(output.loss, expected_loss + 0.3 * expected_mtp_loss)

    def test_sdpa_returns_attention_weights_through_eager_attention(self):
        """SDPA cannot return attention weights, so it runs eager attention when asked for them."""
        config = _toy_config(torch_dtype="float32")
        config._attn_implementation = "eager"
        torch.manual_seed(0)
        eager = BailingMoeV2ForCausalLM(config).eval()
        sdpa_config = _toy_config(torch_dtype="float32")
        sdpa_config._attn_implementation = "sdpa"
        sdpa = BailingMoeV2ForCausalLM(sdpa_config).eval()
        sdpa.load_state_dict(eager.state_dict())
        input_ids = torch.arange(2, 14).reshape(2, 6)

        with torch.no_grad():
            expected = eager(input_ids=input_ids, output_attentions=True, use_cache=False)
            actual = sdpa(input_ids=input_ids, output_attentions=True, use_cache=False)

        assert type(sdpa.model.layers[0].attention) is BailingMoeV2SdpaAttention
        assert len(actual.attentions) == config.num_hidden_layers
        for attention, expected_attention in zip(actual.attentions, expected.attentions):
            assert torch.equal(attention, expected_attention)
        assert torch.equal(actual.logits, expected.logits)

    def test_rope_matches_megatron_core_partial_rope(self, monkeypatch):
        """Both sides rotate the first rotary_percent of each head and pass the rest through."""
        monkeypatch.setattr(torch.cuda, "current_device", lambda: "cpu")
        config = _release_config("Ling-mini-2.0")
        seq_len, heads, head_dim = 12, 4, config.head_dim
        generator = torch.Generator().manual_seed(0)
        query = torch.randn(1, heads, seq_len, head_dim, generator=generator)
        key = torch.randn(1, heads, seq_len, head_dim, generator=generator)
        cos, sin = BailingMoeV2RotaryEmbedding(config)(query, torch.arange(seq_len)[None])

        hf_query, hf_key = apply_rotary_pos_emb(query, key, cos, sin)
        rotary = RotaryEmbedding(
            kv_channels=head_dim,
            rotary_percent=0.5,
            rotary_base=config.rope_theta,
            use_cpu_initialization=True,
        )
        emb = rotary.get_emb(seq_len)
        # Megatron Core attention tensors are [seq, batch, heads, head_dim].
        mcore_query = _apply_rotary_pos_emb_bshd(query.permute(2, 0, 1, 3), emb)
        mcore_key = _apply_rotary_pos_emb_bshd(key.permute(2, 0, 1, 3), emb)

        assert torch.equal(hf_query, mcore_query.permute(1, 2, 0, 3))
        assert torch.equal(hf_key, mcore_key.permute(1, 2, 0, 3))
        assert torch.equal(hf_query[..., head_dim // 2 :], query[..., head_dim // 2 :])
        assert not torch.equal(hf_query[..., 1:, : head_dim // 2], query[..., 1:, : head_dim // 2])

    def test_gate_routes_like_megatron_core(self):
        """Sigmoid scores, expert bias, top-2 group scores, normalization and scaling all agree."""
        config = _release_config("Ling-mini-2.0")
        config.hidden_size = 64
        gate = BailingMoeV2Gate(config)
        generator = torch.Generator().manual_seed(0)
        with torch.no_grad():
            gate.weight.copy_(torch.randn(gate.weight.shape, generator=generator))
            gate.expert_bias.copy_(torch.randn(config.num_experts, generator=generator) * 0.1)
        hidden_states = torch.randn(1, 256, config.hidden_size, generator=generator)

        hf_indices, hf_weights, logits = gate(hidden_states)
        probs, indices = topk_routing_with_score_function(
            logits,
            topk=config.num_experts_per_tok,
            use_pre_softmax=True,
            num_groups=config.n_group,
            group_topk=config.topk_group,
            scaling_factor=config.routed_scaling_factor,
            score_function="sigmoid",
            expert_bias=gate.expert_bias,
            dense_output=True,
        )

        assert torch.equal(indices, hf_indices)
        assert torch.equal(probs, hf_weights)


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
        config.hidden_size = 64
        gate = BailingMoeV2Gate(config)
        generator = torch.Generator().manual_seed(0)
        with torch.no_grad():
            gate.weight.copy_(torch.randn(gate.weight.shape, generator=generator))
        hf_indices, _, logits = gate(torch.randn(1, 256, config.hidden_size, generator=generator))
        _, indices = topk_routing_with_score_function(
            logits,
            topk=config.num_experts_per_tok,
            num_groups=config.n_group,
            group_topk=config.topk_group,
            scaling_factor=config.routed_scaling_factor,
            score_function="sigmoid",
            expert_bias=gate.expert_bias,
            dense_output=True,
        )

        # Top-4 group scores pick other experts than the model's top-2 scores do.
        assert not torch.equal(indices, hf_indices)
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


class TestBailingMoeV2Mappings:
    """Weight mappings cover every checkpoint tensor, MTP layers included."""

    def test_every_checkpoint_tensor_has_a_mapping(self):
        config = _toy_config(num_nextn_predict_layers=1)
        bridge = BailingMoeV2Bridge()
        bridge.hf_config = config
        registry = bridge.mapping_registry()
        state_dict = BailingMoeV2ForCausalLM(config).state_dict()

        unmapped = [name for name in state_dict if registry.hf_to_megatron_lookup(name) is None]

        assert unmapped == []
        # The MTP layer is checkpoint layer num_hidden_layers.
        assert "model.layers.4.eh_proj.weight" in state_dict
        assert "model.layers.4.mlp.gate.expert_bias" in state_dict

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
