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

# Adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/98c436ee3a9a484643e40cc6814dcd1e531073ef/tests/unit_tests/models/qwen/test_qwen4_exp_bridge.py
# Source license: Apache-2.0.

"""Unit tests for the Qwen4-Exp (Qwen3.8-Flash-Next) bridge."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import yaml
from transformers import PretrainedConfig

from megatron.bridge.conversion.checkpoint import load_model_config
from megatron.bridge.conversion.param_mapping import AutoMapping
from megatron.bridge.hf_pretrained.causal_lm import PreTrainedCausalLM
from megatron.bridge.models import qwen
from megatron.bridge.models.common.base import ModelConfig
from megatron.bridge.models.qwen.qwen4_exp.modeling import context_parallel
from megatron.bridge.models.qwen.qwen4_exp.modeling.model import (
    Qwen4ExpGatedDeltaNet,
    Qwen4ExpHybridModel,
    _validate_padding_mask,
)
from megatron.bridge.models.qwen.qwen4_exp.qwen4_exp_bridge import (
    PLENGramEmbeddingMapping,
    Qwen4ExpBridge,
    Qwen4ExpTextBridge,
    linear_attention_pattern_from_hf,
    ple_local_rows_from_shards,
)
from megatron.bridge.models.qwen.qwen4_exp.qwen4_exp_builder import (
    Qwen4ExpModelBuilder,
    Qwen4ExpVLModelBuilder,
)
from megatron.bridge.models.qwen.qwen4_exp.qwen4_exp_config import (
    Qwen4ExpModelConfig,
    Qwen4ExpTransformerConfig,
    Qwen4ExpVLModelConfig,
)
from megatron.bridge.models.qwen.qwen4_moe import Qwen4MoeBridge, Qwen4MoeTextBridge
from megatron.bridge.models.qwen.qwen4_moe.recipes.gb300 import qwen4_35b_a3b
from megatron.core.context_parallel.utils import ContextParallelBatch
from megatron.core.dist_checkpointing.core import CheckpointingConfig, save_config
from megatron.core.models.hybrid.hybrid_model import HybridModel
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.transformer.moe.moe_utils import z_loss_func
from megatron.training.config.utils import serialize_value
from megatron.training.config.yaml_utils import safe_yaml_representers

pytestmark = pytest.mark.unit


def _text_config_dict(num_layers=8):
    layer_types = [
        "qwen_sparse_attention" if (i + 1) % 4 == 0 else "linear_attention"
        for i in range(num_layers)
    ]
    return {
        "attention_bias": False,
        "attention_dropout": 0.0,
        "bos_token_id": 248044,
        "eos_token_id": 248044,
        "hc_count": 4,
        "hc_lowrank": 320,
        "head_dim": 256,
        "heads_per_ngram": 8,
        "hidden_act": "silu",
        "hidden_size": 2560,
        "indexer_budget": 2048,
        "indexer_compress_ratio": 4,
        "indexer_head_dim": 128,
        "indexer_kv_heads": 1,
        "indexer_n_heads": 4,
        "initializer_range": 0.02,
        "layer_types": layer_types,
        "linear_conv_kernel_dim": 4,
        "linear_key_head_dim": 128,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 48,
        "linear_value_head_dim": 128,
        "make_ngram_vocab_size_divisible_by": 128,
        "max_position_embeddings": 262144,
        "model_type": "qwen4_exp_text",
        "moe_intermediate_size": 640,
        "mtp_num_hidden_layers": 1,
        "ngram_size": 3,
        "ngram_vocab_size_base": 20000000,
        "num_attention_heads": 24,
        "num_experts": 512,
        "num_experts_per_tok": 10,
        "num_hidden_layers": num_layers,
        "num_key_value_heads": 2,
        "output_gate_type": "sigmoid",
        "ple_conv_kernel_size": 4,
        "ple_embed_dim": 2560,
        "ple_layer_ids": [2],
        "rms_norm_eps": 1e-06,
        "rope_parameters": {
            "mrope_interleaved": True,
            "mrope_section": [11, 11, 10],
            "partial_rotary_factor": 0.25,
            "rope_theta": 10000000,
            "rope_type": "default",
        },
        "router_aux_loss_coef": 0.001,
        "seed": 1234,
        "shared_expert_intermediate_size": 640,
        "split_ngram_parts": 128,
        "tie_word_embeddings": False,
        "vocab_size": 248320,
    }


def _namespace(d):
    return SimpleNamespace(**d)


@pytest.fixture
def vl_config():
    return _namespace(
        {
            "architectures": ["Qwen4ExpForConditionalGeneration"],
            "model_type": "qwen4_exp",
            "tie_word_embeddings": False,
            "text_config": _namespace(_text_config_dict()),
            "vision_config": PretrainedConfig(
                depth=27,
                hidden_size=1536,
                intermediate_size=4304,
                num_heads=16,
                out_hidden_size=2560,
                patch_size=16,
                spatial_merge_size=2,
                temporal_patch_size=2,
                in_channels=3,
                num_position_embeddings=2304,
                hidden_act="gelu_pytorch_tanh",
                deepstack_visual_indexes=[],
            ),
            "image_token_id": 248056,
            "video_token_id": 248057,
            "vision_start_token_id": 248053,
            "vision_end_token_id": 248054,
        }
    )


@pytest.fixture
def mock_pretrained(vl_config):
    pretrained = Mock(spec=PreTrainedCausalLM)
    pretrained.config = vl_config
    pretrained.model = Mock()
    pretrained.model.dtype = torch.bfloat16
    # Checkpoint keys: fused experts and 128 PLE shards, like the released checkpoint.
    source = Mock()
    source.get_all_keys.return_value = [
        "model.language_model.layers.0.mlp.experts.gate_up_proj",
        "model.language_model.layers.0.mlp.experts.down_proj",
    ] + [
        f"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{i}.weight"
        for i in range(128)
    ]
    pretrained.state = Mock()
    pretrained.state.source = source
    return pretrained


class TestQwen4ExpModelConfig:
    @pytest.mark.parametrize("qsa_type", ["qwen_sparse_attention", "indexed_attention"])
    def test_layer_pattern_accepts_qsa_layer_type(self, vl_config, qsa_type):
        vl_config.text_config.layer_types = [
            qsa_type if layer == "qwen_sparse_attention" else layer
            for layer in vl_config.text_config.layer_types
        ]
        pattern = linear_attention_pattern_from_hf(vl_config.text_config)
        assert pattern == [1, 1, 1, 0, 1, 1, 1, 0]
        with pytest.raises(ValueError):
            linear_attention_pattern_from_hf(_namespace({"layer_types": ["bogus"]}))

    def test_model_config_bridge(self, mock_pretrained, vl_config):
        provider = Qwen4ExpBridge().hf_config_to_model_config(mock_pretrained.config)
        text = vl_config.text_config

        assert isinstance(provider, Qwen4ExpVLModelConfig)
        assert provider.num_layers == text.num_hidden_layers
        assert provider.hidden_size == 2560
        assert provider.num_attention_heads == 24 and provider.num_query_groups == 2
        assert provider.kv_channels == 256
        assert provider.rotary_base == 10000000 and provider.rotary_percent == 0.25
        assert provider.vocab_size == 248320 and not provider.share_embeddings_and_output_weights

        # Qwen3.5-MoE base
        assert provider.experimental_attention_variant == "gdn"
        assert provider.linear_attention_freq == [1, 1, 1, 0, 1, 1, 1, 0]
        assert provider.linear_num_value_heads == 48 and provider.linear_num_key_heads == 16
        assert provider.linear_attention_output_gate_activation == "sigmoid"
        assert (
            provider.attention_output_gate
            and provider.qk_layernorm
            and provider.layernorm_zero_centered_gamma
        )
        assert provider.num_moe_experts == 512 and provider.moe_router_topk == 10
        assert (
            provider.moe_ffn_hidden_size == 640
            and provider.moe_shared_expert_intermediate_size == 640
        )
        assert provider.moe_shared_expert_gate and provider.moe_grouped_gemm

        # Qwen4-Exp additions
        assert not provider.enable_mhc_connections and provider.mhc_variant == "gated_residual"
        assert provider.mhc_num_residual_streams == 4 and provider.mhc_gated_residual_rank == 320
        assert provider.qsa_indexer_n_heads == 4 and provider.qsa_indexer_head_dim == 128
        assert provider.qsa_indexer_budget == 2048 and provider.qsa_indexer_compress_ratio == 4
        assert provider.transformer.qsa_sparse_backend == "flex"
        assert provider.ple_layer_ids == [2] and provider.ple_eos_token_id == 248044
        assert (
            provider.ple_unigram_vocab_size == 248320
            and provider.ple_ngram_vocab_size_base == 20000000
        )
        assert provider.mtp_num_layers is None

    def test_model_config_round_trip_and_strict_override(self):
        config = Qwen4ExpTextBridge().hf_config_to_model_config(_namespace(_text_config_dict()))
        config.qsa_indexer_budget = 1024
        config.rotary_base = 500_000
        config.mrope_section = [11, 11, 10]
        serialized = config.as_dict()
        assert "mrope_section" not in serialized
        assert "hetereogenous_dist_checkpoint" not in serialized
        assert "share_embeddings_and_output_weights" not in serialized["transformer"]
        restored = Qwen4ExpModelConfig.from_dict(serialized)
        assert restored.mrope_section == [11, 11, 10]
        assert restored.hetereogenous_dist_checkpoint is True
        # Legacy outer values took precedence over the stale nested copies.
        legacy = dict(serialized, mrope_section=[10, 11, 11], hetereogenous_dist_checkpoint=False)
        migrated = ModelConfig.from_dict(legacy)
        assert migrated.transformer.mrope_section == [10, 11, 11]
        assert migrated.transformer.hetereogenous_dist_checkpoint is False
        assert serialized["transformer"]["activation_func"] == "silu"
        assert restored.transformer.activation_func is torch.nn.functional.silu
        assert restored.transformer.qsa_indexer_budget == 1024
        assert "qsa_indexer_budget" not in restored.__dict__
        assert restored.rotary_base == 500_000
        assert restored.get_builder_cls() is Qwen4ExpModelBuilder
        with pytest.raises(AttributeError, match="declares a field"):
            restored.unknown_qwen4_field = True

    @pytest.mark.parametrize("params_dtype", [torch.bfloat16, torch.float32])
    def test_fp32_residuals_need_fp32_params(self, params_dtype):
        """The gated-residual projections cannot mix FP32 streams with BF16 weights."""
        config = Qwen4ExpTextBridge().hf_config_to_model_config(_namespace(_text_config_dict()))
        config.params_dtype = config.pipeline_dtype = params_dtype
        config.bf16 = params_dtype == torch.bfloat16
        config.fp16 = False
        config.fp32_residual_connection = True
        if params_dtype == torch.float32:
            config.finalize()
        else:
            with pytest.raises(NotImplementedError, match="fp32_residual_connection"):
                config.finalize()

    @pytest.mark.parametrize(
        "settings",
        [
            {"recompute_granularity": "selective"},
            {
                "recompute_granularity": "full",
                "recompute_method": "uniform",
                "recompute_num_layers": 1,
            },
        ],
        ids=("selective", "full"),
    )
    def test_activation_recomputation_is_rejected(self, settings):
        """The per-layer embedding and the multimodal rotary embedding read state that is set
        for one forward; a layer replayed for recomputation would run without it."""
        config = Qwen4ExpTextBridge().hf_config_to_model_config(_namespace(_text_config_dict()))
        for name, value in settings.items():
            setattr(config, name, value)
        with pytest.raises(NotImplementedError, match="activation recomputation"):
            config.finalize()

    def test_context_parallelism_limits(self, vl_config):
        """Context parallelism is for the text model at TP=1: QSA and PLE exchange rows across
        the context-parallel group only, and the vision-language model does not split its inputs."""

        def text_config(**settings):
            config = Qwen4ExpTextBridge().hf_config_to_model_config(_namespace(_text_config_dict()))
            for name, value in settings.items():
                setattr(config, name, value)
            return config

        text_config(context_parallel_size=2).finalize()
        with pytest.raises(NotImplementedError, match="tensor_model_parallel_size=1"):
            text_config(context_parallel_size=2, tensor_model_parallel_size=2).finalize()
        # The per-layer embedding reads the boundary layout and maps zigzag rows only.
        with pytest.raises(NotImplementedError, match="zigzag attention and global layouts"):
            text_config(context_parallel_size=2, global_cp_layout="contiguous").finalize()
        config = Qwen4ExpBridge().hf_config_to_model_config(vl_config)
        config.context_parallel_size = 2
        with pytest.raises(NotImplementedError, match="vision-language"):
            config.finalize()


def test_sft_padding_mask_preserves_prompt_tokens(monkeypatch):
    """The SFT loader pads to physical boundaries, and its replay iterator only has next."""
    from megatron.training import global_vars
    from megatron.training.forward_steps import llm_step

    sample = {
        "tokens": torch.tensor([[1, 2, 0, 3, 0]]),
        "loss_mask": torch.tensor([[0, 1, 0, 0, 0]]),
    }

    class ReplayIterator:
        def __next__(self):
            return sample

    monkeypatch.setattr(global_vars, "get_tokenizer", lambda: SimpleNamespace(pad=0))
    monkeypatch.setattr(llm_step, "forward_step", lambda batches, model, **kwargs: next(batches))
    batch = qwen4_35b_a3b.forward_step(ReplayIterator(), None)
    assert batch["padding_mask"].tolist() == [[False, False, True, False, True]]
    assert "padding_mask" not in sample


@pytest.mark.parametrize("packed,use_cp_batch", [(False, False), (True, False), (True, True)])
def test_padding_excludes_only_padded_tokens_from_router_loss(monkeypatch, packed, use_cp_batch):
    """MoE excludes the first document's padding in both batch and packed layouts."""
    model = Qwen4ExpHybridModel.__new__(Qwen4ExpHybridModel)
    torch.nn.Module.__init__(model)
    model.config = SimpleNamespace(ple_layer_ids=[], mhc_num_residual_streams=1)
    model.pg_collection = SimpleNamespace(cp=None)
    model.rotary_pos_emb = torch.nn.Identity()

    def router_loss(self, decoder_input, padding_mask, **kwargs):
        return z_loss_func(decoder_input.flatten(0, 1), 1.0, padding_mask.T.reshape(-1))

    monkeypatch.setattr(HybridModel, "forward", router_loss)
    tokens = torch.tensor([[1, 2, 0, 0, 3, 4, 5, 6]])
    positions = torch.arange(4).repeat(1, 2)
    params = PackedSeqParams(
        qkv_format="thd",
        cu_seqlens_q=torch.tensor([0, 2, 6]),
        cu_seqlens_q_padded=torch.tensor([0, 4, 8]),
    )
    if not packed:
        params = None
        tokens, positions = tokens.view(2, 4), positions.view(2, 4)
    logits = torch.arange(16, dtype=torch.float32).reshape(*tokens.shape, 2).requires_grad_()
    kwargs = {"packed_seq_params": params, "padding_mask": tokens == 0}
    if use_cp_batch:
        kwargs = {
            "cp_batch": ContextParallelBatch.from_single_layout(
                "zigzag", {"padding_mask": tokens == 0}, params
            )
        }
    loss = model.forward(tokens, positions, None, decoder_input=logits.transpose(0, 1), **kwargs)
    expected = logits.reshape(-1, 2)[[0, 1, 4, 5, 6, 7]].logsumexp(-1).square().mean()
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert (logits.grad[tokens == 0] == 0).all()
    assert (logits.grad[tokens != 0] > 0).all()


def test_padding_must_be_a_suffix_within_each_sequence():
    tokens = torch.zeros((1, 6), dtype=torch.long)
    for mask in (tokens, tokens.bool()[0], tokens[:, :4].bool()):
        with pytest.raises(ValueError, match="boolean padding_mask matching input_ids"):
            _validate_padding_mask(mask, tokens, None, None)
    _validate_padding_mask(tokens.bool(), tokens, None, None)
    rows = torch.tensor([[1, 2, 0], [3, 4, 5]])
    _validate_padding_mask(rows == 0, rows, None, None)
    for invalid in ([0, 1, 2], [1, 0, 2]):
        rows[1] = torch.tensor(invalid)
        with pytest.raises(ValueError, match="right padding"):
            _validate_padding_mask(rows == 0, rows, None, None)
    params = PackedSeqParams(qkv_format="thd", cu_seqlens_q=torch.tensor([0, 3, 6]))
    mask = torch.tensor([[False, False, True, False, True, False]])
    with pytest.raises(ValueError, match="right padding"):
        _validate_padding_mask(mask, tokens, params, None)


@pytest.mark.parametrize("packed", [False, True])
def test_padding_rejects_a_hole_across_context_parallel_shards(monkeypatch, packed):
    # Both rank-local masks look right padded. Restoring zigzag order puts a
    # valid token at index 6 after the other rank's four padding tokens.
    first = torch.tensor([[False, False, False, True]])
    second = torch.ones_like(first)
    group = SimpleNamespace(size=lambda: 2, rank=lambda: 0)
    monkeypatch.setattr(
        context_parallel,
        "gather_from_sequence_parallel_region",
        lambda local, **kwargs: torch.cat([local, second.T]),
    )
    params = PackedSeqParams(qkv_format="thd", cu_seqlens_q=torch.tensor([0, 8]))
    with pytest.raises(ValueError, match="right padding"):
        _validate_padding_mask(first, first.long(), params if packed else None, group)


class TestMegatronBridgeCheckpointPaths:
    """Megatron Bridge keeps the configs and builders in ``modeling_qwen4_exp``; its checkpoints load."""

    PACKAGE = "megatron.bridge.models.qwen.qwen4_exp.modeling"

    @pytest.mark.parametrize("vl", [False, True], ids=("text", "vl"))
    def test_run_config_with_megatron_bridge_targets_loads(self, tmp_path, vl_config, vl):
        if vl:
            config = Qwen4ExpBridge().hf_config_to_model_config(vl_config)
            targets = (
                f"{self.PACKAGE}.vl_model.Qwen4ExpVLModelConfig",
                f"{self.PACKAGE}.vl_model.Qwen4ExpVLModelBuilder",
            )
            builder = Qwen4ExpVLModelBuilder
        else:
            config = Qwen4ExpTextBridge().hf_config_to_model_config(_namespace(_text_config_dict()))
            targets = (
                f"{self.PACKAGE}.model_config.Qwen4ExpModelConfig",
                f"{self.PACKAGE}.Qwen4ExpModelBuilder",
            )
            builder = Qwen4ExpModelBuilder
        serialized = serialize_value(config)
        # The paths Megatron Bridge's serializer writes for its classes.
        serialized["_target_"], serialized["_builder_"] = targets
        serialized["transformer"][
            "_target_"
        ] = f"{self.PACKAGE}.model_config.Qwen4ExpTransformerConfig"
        with safe_yaml_representers():
            (tmp_path / "run_config.yaml").write_text(yaml.safe_dump({"model": serialized}))
        save_config(
            CheckpointingConfig(sharded_backend="torch_dist", sharded_backend_version=1), tmp_path
        )

        restored, _ = load_model_config(str(tmp_path))

        assert type(restored) is type(config)
        assert type(restored.transformer) is Qwen4ExpTransformerConfig
        assert restored.get_builder_cls() is builder
        assert restored.as_dict()["transformer"] == config.as_dict()["transformer"]
        if vl:
            assert restored.vision_config == config.vision_config

    def test_package_exports(self):
        from megatron.bridge.models.qwen.qwen4_exp import modeling as modeling_qwen4_exp

        assert modeling_qwen4_exp.Qwen4ExpModelBuilder is Qwen4ExpModelBuilder
        assert modeling_qwen4_exp.Qwen4ExpModelConfig is Qwen4ExpModelConfig
        assert {name: getattr(qwen, name) for name in qwen.__all__} == {
            "Qwen4ExpBridge": Qwen4ExpBridge,
            "Qwen4ExpModelBuilder": Qwen4ExpModelBuilder,
            "Qwen4ExpModelConfig": Qwen4ExpModelConfig,
            "Qwen4ExpTextBridge": Qwen4ExpTextBridge,
            "Qwen4ExpTransformerConfig": Qwen4ExpTransformerConfig,
            "Qwen4ExpVLModelBuilder": Qwen4ExpVLModelBuilder,
            "Qwen4ExpVLModelConfig": Qwen4ExpVLModelConfig,
            "Qwen4MoeBridge": Qwen4MoeBridge,
            "Qwen4MoeTextBridge": Qwen4MoeTextBridge,
        }


class TestQwen4ExpMappings:
    @pytest.mark.unit
    @pytest.mark.parametrize("parameter", ["A_log", "dt_bias"])
    def test_local_gdn_parallelism_detection(
        self, mock_pretrained: Mock, monkeypatch: pytest.MonkeyPatch, parameter: str
    ) -> None:
        # AutoMapping dispatches on the concrete class name, rather than its bases.
        registry_types = {
            kind: names - {"Qwen4ExpGatedDeltaNet"}
            for kind, names in AutoMapping._MODULE_TYPE_REGISTRY.items()
        }
        monkeypatch.setattr(AutoMapping, "_MODULE_TYPE_REGISTRY", registry_types)
        bridge = Qwen4ExpBridge()
        bridge.hf_pretrained = mock_pretrained
        registry = bridge.mapping_registry()
        mapping = registry.megatron_to_hf_lookup(
            f"language_model.decoder.layers.0.self_attention.{parameter}"
        )
        assert isinstance(mapping, AutoMapping)

        # Exercise the actual module type without allocating a model or initializing CUDA.
        module = Qwen4ExpGatedDeltaNet.__new__(Qwen4ExpGatedDeltaNet)
        torch.nn.Module.__init__(module)
        assert mapping._detect_parallelism_type(module) == "column"

    def test_mapping_registry_covers_all_components(self, mock_pretrained, vl_config):
        bridge = Qwen4ExpBridge()
        bridge.hf_pretrained = mock_pretrained
        registry = bridge.mapping_registry()
        hf = "model.language_model."

        expectations = {
            "language_model.embedding.word_embeddings.weight": f"{hf}embed_tokens.weight",
            "language_model.output_layer.weight": "lm_head.weight",
            "language_model.decoder.final_norm.hc_norm.weight": f"{hf}hyper_connection_mixer.hc_norm.weight",
            "language_model.decoder.final_norm.input_mix_weight_down.weight": f"{hf}hyper_connection_mixer.input_mix_weight_down.weight",
            "language_model.decoder.layers.3.self_attention_hyper_connection.block_inject_weight.weight": f"{hf}layers.3.attn_hyper_connection.block_inject_weight.weight",
            "language_model.decoder.layers.3.mlp_hyper_connection.input_mix_weight_up.weight": f"{hf}layers.3.mlp_hyper_connection.input_mix_weight_up.weight",
            "language_model.decoder.layers.3.self_attention.indexer.index_qk_proj.weight": f"{hf}layers.3.self_attn.indexer.index_qk_proj.weight",
            "language_model.decoder.layers.3.self_attention.indexer.k_layernorm.weight": f"{hf}layers.3.self_attn.indexer.k_layernorm.weight",
            "language_model.decoder.layers.3.self_attention.q_layernorm.weight": f"{hf}layers.3.self_attn.q_norm.weight",
            "language_model.decoder.layers.3.self_attention.linear_proj.weight": f"{hf}layers.3.self_attn.o_proj.weight",
            "language_model.decoder.layers.0.self_attention.out_norm.weight": f"{hf}layers.0.linear_attn.norm.weight",
            "language_model.decoder.layers.0.self_attention.A_log": f"{hf}layers.0.linear_attn.A_log",
            "language_model.decoder.layers.0.mlp.router.weight": f"{hf}layers.0.mlp.gate.weight",
            "language_model.decoder.layers.0.mlp.shared_experts.gate_weight": f"{hf}layers.0.mlp.shared_expert_gate.weight",
            "language_model.decoder.layers.1.per_layer_embedding.key_proj.weight": f"{hf}layers.1.ple.key_proj.weight",
            "language_model.decoder.layers.1.per_layer_embedding.conv1d.weight": f"{hf}layers.1.ple.conv1d.weight",
        }
        for megatron_name, hf_name in expectations.items():
            mapping = registry.megatron_to_hf_lookup(megatron_name)
            assert mapping is not None, megatron_name
            assert mapping.hf_param == hf_name, (megatron_name, mapping.hf_param)

        qkv = registry.megatron_to_hf_lookup(
            "language_model.decoder.layers.3.self_attention.linear_qkv.weight"
        )
        assert qkv.hf_param == {
            "q": f"{hf}layers.3.self_attn.q_proj.weight",
            "k": f"{hf}layers.3.self_attn.k_proj.weight",
            "v": f"{hf}layers.3.self_attn.v_proj.weight",
        }
        in_proj = registry.megatron_to_hf_lookup(
            "language_model.decoder.layers.0.self_attention.in_proj.weight"
        )
        assert set(in_proj.hf_param) == {"qkv", "z", "b", "a"}
        experts = registry.megatron_to_hf_lookup(
            "language_model.decoder.layers.0.mlp.experts.linear_fc1.weight5"
        )
        assert experts.hf_param == f"{hf}layers.0.mlp.experts.gate_up_proj"

        ple = registry.megatron_to_hf_lookup(
            "language_model.decoder.layers.1.per_layer_embedding.ple_embedding.ngram_embedding.weight"
        )
        assert isinstance(ple, PLENGramEmbeddingMapping)
        assert ple.num_shards == 128
        assert (
            ple.hf_param["shard_0"]
            == f"{hf}layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight"
        )
        assert ple.hf_param["shard_127"].endswith("shard_127.weight")

    def test_num_ple_shards_from_checkpoint_keys(self, mock_pretrained, vl_config):
        mock_pretrained.state.source.get_all_keys.return_value = [
            f"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{i}.weight"
            for i in range(16)
        ]
        bridge = Qwen4ExpBridge()
        bridge.hf_pretrained = mock_pretrained
        assert bridge._num_ple_shards(vl_config.text_config) == 16


class TestPLEShardLoading:
    def test_rejects_indivisible_tables(self):
        with pytest.raises(ValueError):
            ple_local_rows_from_shards(lambda i: torch.zeros(5, 2), 3, 15, 5, 0, 2)

    @pytest.mark.parametrize("tp_size,num_shards", [(1, 4), (2, 4), (4, 6), (3, 5)])
    def test_tp_shard_import_and_lazy_export(self, monkeypatch, tp_size, num_shards):
        """Each shard is assembled from the ranks' row slices (one collective per shard)."""
        dim = 3
        rows_per_rank = 12
        full = torch.arange(float(tp_size * rows_per_rank * dim)).view(-1, dim)
        shard_rows = -(-full.shape[0] // num_shards)

        # Stand in for the TP group: one mapping per rank (the TP coordinates are class
        # properties), run every rank's contribution for the same shard and sum them, which is
        # what the all_reduce does.
        mappings = []
        for rank in range(tp_size):
            rank_cls = type(
                f"RankMapping{rank}",
                (PLENGramEmbeddingMapping,),
                {
                    "tp_size": property(lambda self, n=tp_size: n),
                    "tp_rank": property(lambda self, r=rank: r),
                    "tp_group": property(lambda self: None),
                },
            )
            mappings.append(rank_cls("x.weight", "hf.shard_{}.weight", num_shards=num_shards))
            loaded = []

            def load_shard(index):
                loaded.append(index)
                return full[index * shard_rows : (index + 1) * shard_rows]

            rows = ple_local_rows_from_shards(
                load_shard, num_shards, len(full), shard_rows, rank, tp_size
            )
            torch.testing.assert_close(
                rows, full[rank * rows_per_rank : (rank + 1) * rows_per_rank]
            )
            assert loaded == list(
                range(
                    rank * rows_per_rank // shard_rows,
                    ((rank + 1) * rows_per_rank - 1) // shard_rows + 1,
                )
            )
        contributions = []
        monkeypatch.setattr(
            torch.distributed, "all_reduce", lambda t, group=None: contributions.append(t.clone())
        )

        for i in range(num_shards):
            contributions.clear()
            for rank, m in enumerate(mappings):
                local = full[rank * rows_per_rank : (rank + 1) * rows_per_rank]
                gathered = m.gather_shard(local, i)
            assert len(contributions) == (tp_size if tp_size > 1 else 0)
            shard = torch.stack(contributions).sum(0) if contributions else gathered
            torch.testing.assert_close(shard, full[i * shard_rows : (i + 1) * shard_rows])

        # The export mapping is lazy: building and listing it gathers nothing.
        contributions.clear()
        mappings[0].broadcast_from_pp_rank = lambda t, cache_key=None: t
        out = mappings[0].megatron_to_hf(full[:rows_per_rank], None)
        assert len(out) == num_shards and list(out) == [
            f"hf.shard_{i}.weight" for i in range(num_shards)
        ]
        assert contributions == []

    def test_export_dtype_casts_each_shard_when_it_is_assembled(self, monkeypatch):
        """An explicit export dtype keeps the table streamed: one shard per item, cast."""
        mapping_cls = type(
            "SingleRankMapping",
            (PLENGramEmbeddingMapping,),
            {
                "tp_size": property(lambda self: 1),
                "tp_rank": property(lambda self: 0),
                "tp_group": property(lambda self: None),
            },
        )
        mapping = mapping_cls("x.weight", "hf.shard_{}.weight", num_shards=4)
        mapping.broadcast_from_pp_rank = lambda t, cache_key=None: t
        table = torch.randn(16, 3, dtype=torch.float32)
        assembled = []
        gather_shard = PLENGramEmbeddingMapping.gather_shard

        def recording_gather_shard(self, local_rows, shard_index, **kwargs):
            assembled.append(shard_index)
            return gather_shard(self, local_rows, shard_index, **kwargs)

        monkeypatch.setattr(mapping_cls, "gather_shard", recording_gather_shard)

        export = Qwen4ExpBridge._cast_export_weight_dtype(
            mapping.megatron_to_hf(table, None), torch.bfloat16
        )
        assert assembled == []
        for index, (name, shard) in enumerate(export.items()):
            assert assembled == list(range(index + 1))
            assert name == f"hf.shard_{index}.weight" and shard.dtype == torch.bfloat16
            assert torch.equal(shard, table[4 * index : 4 * (index + 1)].to(torch.bfloat16))

        plain = Qwen4ExpBridge._cast_export_weight_dtype(
            mapping.megatron_to_hf(table, None), "source"
        )
        assert torch.equal(plain["hf.shard_1.weight"], table[4:8])
        other = Qwen4ExpBridge._cast_export_weight_dtype(
            {"w": torch.ones(2), "ids": torch.ones(2, dtype=torch.long)}, torch.bfloat16
        )
        assert other["w"].dtype == torch.bfloat16 and other["ids"].dtype == torch.long
