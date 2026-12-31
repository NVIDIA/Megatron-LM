# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Tests for the exporter routing and BF16 export of examples/post_training/modelopt/export.py."""

import json
from types import SimpleNamespace

import modelopt.torch.quantization as mtq
import pytest
import torch
from modelopt.torch.export import quantized_weight_export
from modelopt.torch.quantization.nn import TensorQuantizer
from safetensors import safe_open
from tokenizers import Tokenizer, models
from transformers import LlamaConfig, PreTrainedTokenizerFast

from examples.post_training.modelopt import convert_speculative
from examples.post_training.modelopt import export as export_example
from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_with_transformer_engine_spec
from megatron.core.models.gpt.gpt_model import GPTModel
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer import TransformerConfig
from tests.unit_tests.test_utilities import Utils


class TestModelOptExportExample:
    def setup_method(self, method):
        Utils.initialize_model_parallel(1, 1)

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    @pytest.mark.parametrize(
        "module, draft_export, vllm_fq, draft",
        [
            ("eagle_module", True, False, True),
            # Without export_megatron_speculative_draft, export_mcore_gpt_to_hf exports it at TP=1.
            ("eagle_module", False, False, False),
            ("eagle_module", True, True, False),
            # Medusa heads only export with export_mcore_gpt_to_hf.
            ("medusa_heads", True, False, False),
        ],
    )
    def test_speculative_module_on_last_rank_routes_every_rank(
        self, monkeypatch, module, draft_export, vllm_fq, draft
    ):
        # Only the last pipeline stage holds the module; every rank must pick the same exporter.
        monkeypatch.setattr(export_example, "MODELOPT_SUPPORTS_DRAFT_EXPORT", draft_export)
        chunk = torch.nn.Linear(4, 4)
        if Utils.rank == Utils.world_size - 1:
            setattr(chunk, module, torch.nn.Linear(4, 4))
        args = SimpleNamespace(
            modelopt_megatron_exporter=False,
            export_extra_modules=False,
            export_vllm_fq=vllm_fq,
            pretrained_model_name="unused",
        )

        route = export_example.export_route([chunk], args, trust_remote_code=False)

        assert route.reason == "the checkpoint has a speculative-decoding module"
        assert route.speculative
        assert route.draft == draft
        assert not route.quantized

    def test_kv_cache_quantized_model_routes_to_bridge(self, tmp_path):
        LlamaConfig(architectures=["LlamaForCausalLM"]).save_pretrained(tmp_path)
        attention = torch.nn.Module()
        attention.k_bmm_quantizer = TensorQuantizer()
        attention.v_bmm_quantizer = TensorQuantizer()
        chunk = torch.nn.Module()
        chunk.core_attention = attention
        args = SimpleNamespace(
            modelopt_megatron_exporter=False,
            export_extra_modules=False,
            export_vllm_fq=False,
            pretrained_model_name=str(tmp_path),
        )

        route = export_example.export_route([chunk], args, trust_remote_code=False)

        # Megatron-Bridge exports the KV-cache scales, with or without --no-clamp-kv-scales.
        assert route.quantized
        assert route.reason is None

    @pytest.mark.parametrize("in_features", [64, 48])
    def test_ggml_routes_to_bridge_when_it_packs_the_weights(self, tmp_path, in_features):
        LlamaConfig(architectures=["LlamaForCausalLM"]).save_pretrained(tmp_path)
        chunk = torch.nn.Sequential(torch.nn.Linear(in_features, 8))
        q8_0 = {"num_bits": "q8_0", "block_sizes": {-1: 32}, "backend": "ggml"}
        quant_cfg = [
            {"quantizer_name": "*", "enable": False},
            {"quantizer_name": "*weight_quantizer", "cfg": q8_0},
        ]
        mtq.quantize(chunk, {"quant_cfg": quant_cfg, "algorithm": "max"})
        args = SimpleNamespace(
            modelopt_megatron_exporter=False,
            export_extra_modules=False,
            export_vllm_fq=False,
            pretrained_model_name=str(tmp_path),
        )

        route = export_example.export_route([chunk], args, trust_remote_code=False)

        assert route.ggml and route.quantized
        # Megatron-Bridge packs whole 32-weight blocks, with a ModelOpt that exports GGML.
        packs = in_features % 32 == 0 and hasattr(quantized_weight_export, "GGML_FORMATS")
        assert (route.reason is None) == packs, route.reason

    def test_bf16_export_drops_quant_config_and_keeps_quantizer_files(self, tmp_path):
        class FakeBridge:
            """Writes what Megatron-Bridge's save_hf_pretrained writes for a pre-quantized source."""

            def save_hf_pretrained(self, model, path):
                config = {"architectures": ["LlamaForCausalLM"], "quantization_config": {}}
                (path / "config.json").write_text(json.dumps(config))
                (path / "hf_quant_config.json").write_text("{}")
                torch.save({"input_quantizer._amax": torch.ones(())}, path / "quantizer_state.pth")
                (path / "quant_recipe.yaml").write_text("format: modelopt_quantizer_recipe\n")

        export_example.export_bf16(FakeBridge(), [torch.nn.Linear(4, 4)], tmp_path, vllm_fq=True)

        if Utils.rank == 0:
            config = json.loads((tmp_path / "config.json").read_text())
            assert config == {"architectures": ["LlamaForCausalLM"]}
            assert not (tmp_path / "hf_quant_config.json").exists()
            assert (tmp_path / "quantizer_state.pth").exists()
            assert (tmp_path / "quant_recipe.yaml").exists()

    def test_config_only_reference_exports_loaded_model_dimensions(self, tmp_path):
        # A reference with only a config and tokenizer, for a larger model than the pruned one.
        reference = tmp_path / "reference"
        LlamaConfig(
            architectures=["LlamaForCausalLM"],
            vocab_size=128,
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=32,
        ).save_pretrained(reference)
        tokenizer = Tokenizer(models.WordLevel({"<unk>": 0}, unk_token="<unk>"))
        PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="<unk>").save_pretrained(
            reference
        )
        model_parallel_cuda_manual_seed(123)
        config = TransformerConfig(
            num_layers=1,
            hidden_size=64,
            ffn_hidden_size=96,
            num_attention_heads=2,
            num_query_groups=1,
            kv_channels=32,
            normalization="RMSNorm",
            gated_linear_unit=True,
            activation_func=torch.nn.functional.silu,
            add_bias_linear=False,
        )
        model = GPTModel(
            config=config,
            transformer_layer_spec=get_gpt_layer_with_transformer_engine_spec(),
            vocab_size=128,
            max_sequence_length=32,
            position_embedding_type="rope",
            share_embeddings_and_output_weights=False,
        ).cuda()
        args = SimpleNamespace(pretrained_model_name=str(reference))

        bridge = export_example.build_bridge([model], args, trust_remote_code=False)
        export_example.export_bf16(bridge, [model], tmp_path / "export", vllm_fq=False)

        if Utils.rank == 0:
            exported = json.loads((tmp_path / "export" / "config.json").read_text())
            assert {
                key: exported[key]
                for key in (
                    "num_hidden_layers",
                    "hidden_size",
                    "intermediate_size",
                    "num_attention_heads",
                    "num_key_value_heads",
                    "head_dim",
                )
            } == {
                "num_hidden_layers": 1,
                "hidden_size": 64,
                "intermediate_size": 96,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "head_dim": 32,
            }
            with safe_open(tmp_path / "export" / "model.safetensors", "pt") as tensors:
                shapes = {
                    name: tuple(tensors.get_slice(name).get_shape()) for name in tensors.keys()
                }
            assert not any(name.startswith("model.layers.1.") for name in shapes)
            assert shapes["model.layers.0.self_attn.q_proj.weight"] == (64, 64)
            assert shapes["model.layers.0.self_attn.k_proj.weight"] == (32, 64)
            assert shapes["model.layers.0.mlp.gate_proj.weight"] == (96, 64)


@pytest.mark.parametrize("source", ["model", "tokenizer_only", "override"])
def test_draft_max_position_embeddings_source(tmp_path, source):
    if source == "tokenizer_only":
        tokenizer = Tokenizer(models.WordLevel({"<unk>": 0}, unk_token="<unk>"))
        PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="<unk>").save_pretrained(
            tmp_path
        )
    else:
        LlamaConfig(max_position_embeddings=1234).save_pretrained(tmp_path)
    arch_config = {"max_position_embeddings": 77} if source == "override" else {}

    if source == "tokenizer_only":
        # No model config: keep ModelOpt's default rather than fail the conversion.
        with pytest.warns(UserWarning, match="falls back to the max sequence length"):
            convert_speculative.set_draft_max_position_embeddings(arch_config, str(tmp_path), False)
        assert arch_config == {}
    else:
        convert_speculative.set_draft_max_position_embeddings(arch_config, str(tmp_path), False)
        assert arch_config == {"max_position_embeddings": 77 if source == "override" else 1234}
