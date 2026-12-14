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

# Adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/98c67c6336235e790d7cd3c5b48b58f8b57baf32/tests/unit_tests/models/test_auto_bridge.py
# Source license: Apache-2.0.

"""Source checkpoint keys that a strict plain Hugging Face export leaves out."""

import json
from importlib.metadata import PackageNotFoundError
from types import SimpleNamespace
from unittest.mock import PropertyMock, patch

import pytest
import torch
from safetensors.torch import save_file
from transformers import PretrainedConfig

from megatron.bridge.conversion import quantization_utils
from megatron.bridge.conversion.auto_bridge import AutoBridge
from megatron.bridge.conversion.mapping_registry import MegatronMappingRegistry
from megatron.bridge.conversion.model_bridge import MegatronModelBridge, WeightConversionTask
from megatron.bridge.conversion.param_mapping import DirectMapping
from megatron.bridge.hf_pretrained.causal_lm import PreTrainedCausalLM
from megatron.bridge.hf_pretrained.state import SafeTensorsStateSource
from megatron.bridge.models.deepseek.deepseek_v3.deepseek_v3_bridge import DeepSeekV3Bridge
from megatron.bridge.models.deepseek.deepseek_v4.deepseek_v4_bridge import DeepSeekV4Bridge


@pytest.mark.parametrize("entry", ["save_hf_weights", "save_hf_pretrained", "export_hf_weights"])
def test_source_requires_reference_weights(tmp_path, entry):
    auto = AutoBridge(PretrainedConfig(architectures=["DeepseekV3ForCausalLM"]))
    output = tmp_path / "output"
    with pytest.raises(ValueError, match="megatron"):
        if entry == "export_hf_weights":
            auto.export_hf_weights([])
        else:
            getattr(auto, entry)([], output)
    assert not output.exists()


@pytest.mark.parametrize("entry", ["save_hf_weights", "save_hf_pretrained", "export_hf_weights"])
def test_dequantized_source_rejected_from_index_before_writing(tmp_path, entry):
    source = tmp_path / "source"
    source.mkdir()
    (source / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"proj.weight_scale_inv": "unavailable.safetensors"}})
    )
    pretrained = PreTrainedCausalLM(source)
    pretrained.config = PretrainedConfig(architectures=["DeepseekV3ForCausalLM"])
    auto = AutoBridge(pretrained)
    output = tmp_path / "output"
    with pytest.raises(ValueError, match="proj.weight_scale_inv.*megatron"):
        if entry == "export_hf_weights":
            auto.export_hf_weights([])
        else:
            getattr(auto, entry)([], output)
    assert not output.exists()


def test_custom_plain_suffix_keeps_mapped_tensor(tmp_path):
    class Custom(DeepSeekV3Bridge):
        PLAIN_EXPORT_IGNORED_SOURCE_KEY_SUFFIXES = ("_scale_inv", ".scale")

        def mapping_registry(self):
            return MegatronMappingRegistry(DirectMapping("learned", "learned.scale"))

    source = PreTrainedCausalLM(tmp_path)
    save_file(
        {"learned.scale": torch.ones(1), "codec.scale": torch.ones(1)},
        tmp_path / "model.safetensors",
    )
    assert Custom().hf_source_encoding_scale_keys(source) == {"codec.scale"}


def test_dsv4_plain_export_recognizes_packed_expert_without_dtype_hint(tmp_path):
    name = "layers.0.ffn.experts.0.w1"
    save_file(
        {name + ".weight": torch.zeros(1, 16, dtype=torch.int8), name + ".scale": torch.ones(1, 1)},
        tmp_path / "model.safetensors",
    )
    reference = PreTrainedCausalLM(tmp_path)
    reference.config = PretrainedConfig()
    assert DeepSeekV4Bridge().hf_source_encoding_scale_keys(reference) == {name + ".scale"}


@pytest.mark.parametrize("source_call", ["default", "explicit", "prebuilt"])
def test_default_export_accepts_legacy_task_builder(source_call):
    class LegacyBridge(MegatronModelBridge):
        def provider_bridge(self, hf_pretrained):
            return None

        def mapping_registry(self):
            return MegatronMappingRegistry()

        def build_conversion_tasks(self, hf_pretrained, models, weight_dtype=None):
            mapping = DirectMapping("weight", "weight")
            mapping.set_process_groups_from_pg_collection(models[0].pg_collection)
            return [
                WeightConversionTask(
                    param_name="weight",
                    global_param_name="weight",
                    mapping=mapping,
                    megatron_module=models[0],
                    param_weight=models[0].weight,
                    weight_dtype=weight_dtype,
                )
            ]

    expected = torch.tensor([[0.25, -0.5], [1.0, 0.0]], dtype=torch.bfloat16)
    model = torch.nn.Linear(2, 2, bias=False, dtype=torch.bfloat16)
    model.weight = torch.nn.Parameter(expected.clone())
    model.config = SimpleNamespace(share_embeddings_and_output_weights=False)
    model.pg_collection = SimpleNamespace(pp=SimpleNamespace(size=lambda: 1, rank=lambda: 0))
    bridge = LegacyBridge()
    config = PretrainedConfig()
    options = {"weight_dtype": "source"} if source_call == "explicit" else {}
    if source_call == "prebuilt":
        options["conversion_tasks"] = bridge.build_conversion_tasks(
            config, [model], weight_dtype="source"
        )
    actual = dict(
        bridge.stream_weights_megatron_to_hf([model], config, show_progress=False, **options)
    )
    assert set(actual) == {"weight"}
    torch.testing.assert_close(actual["weight"], expected, rtol=0, atol=0)


class TestPreservedExportDtype:
    @pytest.mark.parametrize("missing", ["ninja", "nvidia-modelopt"])
    def test_plain_export_propagates_broken_modelopt_installation(self, tmp_path, missing):
        bridge = object.__new__(AutoBridge)
        bridge.hf_pretrained = PretrainedConfig()
        error = (
            PackageNotFoundError(missing)
            if missing == "nvidia-modelopt"
            else ModuleNotFoundError("Missing nested dependency", name=missing)
        )
        original_import = __import__

        def broken_modelopt(name, *args, **kwargs):
            if name.startswith("modelopt."):
                raise error
            return original_import(name, *args, **kwargs)

        with (
            patch("builtins.__import__", side_effect=broken_modelopt),
            patch.object(
                AutoBridge,
                "_model_bridge",
                new_callable=PropertyMock,
                return_value=DeepSeekV4Bridge(),
            ),
            pytest.raises(type(error)) as captured,
        ):
            bridge.save_hf_weights(
                [torch.nn.Linear(2, 2)], tmp_path / "output", weight_dtype="megatron"
            )
        assert captured.value is error and not (tmp_path / "output").exists()

    @pytest.mark.parametrize(
        "method", ["save_hf_pretrained", "save_hf_weights", "export_hf_weights"]
    )
    @pytest.mark.parametrize("weight_dtype", [None, "invalid"])
    def test_invalid_export_dtype_rejected_before_writing(self, tmp_path, method, weight_dtype):
        bridge = object.__new__(AutoBridge)
        output = tmp_path / "output"
        with pytest.raises(ValueError, match="weight_dtype"):
            if method == "export_hf_weights":
                bridge.export_hf_weights([], weight_dtype=weight_dtype)
            else:
                getattr(bridge, method)([], output, weight_dtype=weight_dtype)
        assert not output.exists()

    @pytest.mark.parametrize("weight_dtype", ["source", "megatron"])
    @pytest.mark.parametrize("phase", ["artifacts", "postprocess"])
    def test_export_reports_artifact_failures(self, tmp_path, monkeypatch, phase, weight_dtype):
        monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)

        class Hooks:
            def postprocess_hf_export_weights(self, path):
                if phase == "postprocess":
                    raise OSError("Artifact write failed")

        bridge = object.__new__(AutoBridge)
        with (
            patch.object(AutoBridge, "_check_export_source"),
            patch.object(AutoBridge, "_model_bridge", new_callable=PropertyMock),
            patch.object(
                AutoBridge,
                "_save_hf_artifacts",
                side_effect=OSError("Artifact write failed") if phase == "artifacts" else None,
                return_value=Hooks(),
            ),
            patch.object(AutoBridge, "save_hf_weights"),
            pytest.raises(RuntimeError, match="Artifact write failed"),
        ):
            bridge.save_hf_pretrained([], tmp_path, weight_dtype=weight_dtype)

    @pytest.mark.parametrize("weight_dtype", ["megatron", torch.bfloat16, "source"])
    @pytest.mark.parametrize("family", ["v4-mixed", "v3-fp8"])
    @pytest.mark.parametrize("omit_hc", [False, True], ids=["exact-values", "strict-missing"])
    def test_preserved_dtype_saves_folded_values_and_mixed_dtypes(
        self, tmp_path, monkeypatch, family, omit_hc, weight_dtype
    ):
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from transformers import AutoConfig, AutoTokenizer, PreTrainedTokenizerFast

        from megatron.bridge.conversion import model_bridge as conversion
        from megatron.bridge.conversion import quantization_utils

        model = torch.nn.Module()
        model.linear = torch.nn.Linear(256, 2, bias=False, dtype=torch.bfloat16)
        model.dense = torch.nn.Linear(256, 2, bias=False, dtype=torch.bfloat16)
        model.norm = torch.nn.Linear(2, 1, bias=False, dtype=torch.bfloat16)
        model.hc = torch.nn.Parameter(torch.tensor([0.123456789, 1.000000119]))
        model.register_buffer("routing", torch.tensor([2**40 + 1, 17], dtype=torch.int64))
        model.config = SimpleNamespace(
            mtp_num_layers=0,
            num_moe_experts=0,
            share_embeddings_and_output_weights=False,
            params_dtype=torch.bfloat16,
        )
        model.pg_collection = SimpleNamespace(pp=SimpleNamespace(size=lambda: 1, rank=lambda: 0))
        # Already-folded values: export must not run the reference's FP8/FP4 codecs again.
        with torch.no_grad():
            model.linear.weight.copy_(
                torch.tensor([0.0, 0.25, -0.5, 1.0], dtype=torch.bfloat16)
                .repeat(128)
                .reshape(2, 256)
            )
        v3 = family == "v3-fp8"
        names = {
            "linear.weight": "layers.0.ffn.experts.0.w2.weight",
            "dense.weight": "layers.0.attn.wq_a.weight",
            "hc": "layers.0.hc_ffn_scale",
            "routing": "layers.0.ffn.gate.tid2eid",
        }
        if v3:
            names = {
                "linear.weight": "model.layers.0.mlp.experts.0.down_proj.weight",
                "dense.weight": "model.layers.0.self_attn.q_a_proj.weight",
                "norm.weight": "model.layers.0.input_layernorm.weight",
                "hc": "model.layers.0.post_attention_layernorm.weight",
            }
        native = {**dict(model.named_parameters()), **dict(model.named_buffers())}
        values = {name: native[name] for name in names}
        expected = {names[name]: value.detach().clone() for name, value in values.items()}
        reference = {name: torch.full_like(value, 3) for name, value in expected.items()}
        if v3:
            rotary = "model.layers.0.self_attn.rotary_emb.inv_freq"
            expected[rotary] = torch.tensor([0.111111119, 0.999999940], dtype=torch.float32)
            reference[rotary] = expected[rotary].clone()
            for name in (names["linear.weight"], names["dense.weight"]):
                reference[name] = torch.full((2, 256), 0.5, dtype=torch.float8_e4m3fn)
                reference[name + "_scale_inv"] = torch.ones((1, 2))
        else:
            reference[names["linear.weight"]] = torch.zeros((2, 128), dtype=torch.uint8)
            reference["layers.0.ffn.experts.0.w2.scale"] = torch.ones((2, 8))
            reference[names["dense.weight"]] = torch.full((2, 256), 0.5, dtype=torch.float8_e4m3fn)
            reference["layers.0.attn.wq_a.scale"] = torch.ones((1, 2))
            reference["mtp.0.e_proj.weight"] = torch.ones((2, 256), dtype=torch.bfloat16)
        source, output = tmp_path / "source", tmp_path / "output"
        source.mkdir()
        config = AutoConfig.for_model(
            "deepseek_v3" if v3 else "deepseek_v4",
            dtype="bfloat16",
            architectures=["DeepseekV3ForCausalLM" if v3 else "DeepseekV4ForCausalLM"],
            num_hidden_layers=1,
            num_nextn_predict_layers=0,
            expert_dtype="bf16" if v3 else "fp4",
        )
        config.quantization_config = {"quant_method": "fp8"}
        config.save_pretrained(source)
        save_file(reference, source / "model.safetensors")
        (source / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": dict.fromkeys(reference, "model.safetensors")})
        )
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=Tokenizer(WordLevel({"[UNK]": 0, "hello": 1}, unk_token="[UNK]")),
            unk_token="[UNK]",
        )
        tokenizer.save_pretrained(source)
        source_files = {p.name: p.read_bytes() for p in source.iterdir()}
        auto = AutoBridge.from_hf_pretrained(source, local_files_only=True)
        original_config = auto.hf_pretrained.config.to_dict()
        original_state = auto.hf_pretrained.state

        class PlainBridge(DeepSeekV3Bridge if v3 else DeepSeekV4Bridge):
            def mapping_registry(self):
                return MegatronMappingRegistry()

            def build_conversion_tasks(self, hf_pretrained, models, weight_dtype="source"):
                self.hf_pretrained = hf_pretrained
                self.hf_config = hf_pretrained.config
                group = SimpleNamespace(size=lambda: 1, rank=lambda: 0)
                tasks = []
                for name, tensor in values.items():
                    if omit_hc and name == "hc":
                        continue
                    global_name = (
                        "decoder.layers.0.input_layernorm.weight" if name == "norm.weight" else name
                    )
                    mapping = DirectMapping(name, names[name])
                    mapping.set_process_groups_from_pg_collection(SimpleNamespace(pp=group))
                    tasks.append(
                        WeightConversionTask(
                            param_name=name,
                            global_param_name=global_name,
                            mapping=mapping,
                            megatron_module=model,
                            param_weight=tensor,
                            weight_dtype=weight_dtype,
                        )
                    )
                return tasks

        original_import = __import__

        def without_modelopt(name, *args, **kwargs):
            if name == "modelopt" or name.startswith("modelopt."):
                raise ModuleNotFoundError("No module named 'modelopt'", name="modelopt")
            return original_import(name, *args, **kwargs)

        bridge = PlainBridge()
        bridge.hf_config = auto.hf_pretrained.config
        bridge._cached_param_objects_adapter = []
        monkeypatch.setattr(conversion, "unwrap_model", lambda models: models)
        with (
            # Exercise plain Bridge export in a hermetic environment without ModelOpt.
            patch("builtins.__import__", side_effect=without_modelopt),
            patch.object(
                AutoBridge, "_model_bridge", new_callable=PropertyMock, return_value=bridge
            ),
            patch.object(
                quantization_utils,
                "quantize_fp8_e4m3fn_like_scale",
                wraps=quantization_utils.quantize_fp8_e4m3fn_like_scale,
            ) as fp8,
            patch.object(
                quantization_utils,
                "quantize_mxfp4_e2m1_like_scale",
                wraps=quantization_utils.quantize_mxfp4_e2m1_like_scale,
            ) as fp4,
        ):
            if weight_dtype == "source" and v3:
                with pytest.raises(ValueError, match="cannot re-encode"):
                    auto.save_hf_pretrained([model], output, show_progress=False)
                assert not output.exists()
                return
            if omit_hc:
                with pytest.raises(RuntimeError, match="original checkpoint were not written"):
                    auto.save_hf_pretrained(
                        [model], output, weight_dtype=weight_dtype, show_progress=False
                    )
            else:
                auto.save_hf_pretrained(
                    [model], output, weight_dtype=weight_dtype, show_progress=False
                )
            if weight_dtype == "source":
                assert fp8.called and fp4.called
            else:
                fp8.assert_not_called()
                fp4.assert_not_called()
        assert auto.hf_pretrained.state is original_state
        assert auto.hf_pretrained.config.to_dict() == original_config
        assert {p.name: p.read_bytes() for p in source.iterdir()} == source_files
        assert set(tmp_path.iterdir()) == {source, output}
        if omit_hc:
            return
        saved = SafeTensorsStateSource(output)
        actual = saved.load_tensors(saved.get_all_keys())
        if weight_dtype == "source":
            assert {key: value.dtype for key, value in actual.items()} == {
                key: value.dtype for key, value in reference.items() if not key.startswith("mtp.")
            }
            assert (
                json.loads((output / "config.json").read_text())["quantization_config"]
                == original_config["quantization_config"]
            )
            return
        if isinstance(weight_dtype, torch.dtype):
            expected = {
                key: value.to(weight_dtype) if value.is_floating_point() else value
                for key, value in expected.items()
            }
        assert set(actual) == set(expected)
        for name, value in expected.items():
            assert actual[name].dtype == value.dtype
            assert torch.equal(actual[name].view(torch.uint8), value.view(torch.uint8))
        saved_config = AutoConfig.from_pretrained(output, local_files_only=True).to_dict()
        assert "quantization_config" not in saved_config
        assert saved_config.get("expert_dtype", "bf16") == "bf16"
        assert saved_config["num_nextn_predict_layers"] == 0
        assert (
            AutoTokenizer.from_pretrained(output, local_files_only=True).get_vocab()
            == tokenizer.get_vocab()
        )
        assert not (output / "quantizer_state.pth").exists()
        assert not (output / "quant_recipe.yaml").exists()


def test_preserved_dtype_skips_kimi_expert_requantization(monkeypatch):
    # This codec-only case needs no optional KDA execution kernel.
    from megatron.bridge.models.kimi.kimi_k3.kimi_k3_bridge import KimiK3Bridge

    name = "language_model.model.layers.0.mlp.experts.0.down_proj.weight"
    weight = torch.full((2, 32), 0.25, dtype=torch.bfloat16)
    source = {f"{name}_packed": torch.zeros((2, 16), dtype=torch.uint8)}
    task = WeightConversionTask(
        param_name="w", global_param_name="w", mapping=None, weight_dtype="megatron"
    )

    def fail_requantize(*args, **kwargs):
        raise AssertionError("preserved weights must not be requantized")

    monkeypatch.setattr(quantization_utils, "quantize_mxfp4_e2m1_like_scale", fail_requantize)
    result = KimiK3Bridge().maybe_modify_converted_hf_weight(task, {name: weight}, source)
    assert result[name] is weight and set(result) == {name}


@pytest.mark.parametrize("policy", ["source", "megatron", torch.float16])
def test_stream_uses_dtype_of_each_final_name(tmp_path, monkeypatch, policy):
    from megatron.bridge.conversion import model_bridge as conversion

    class Split(DirectMapping):
        def megatron_to_hf(self, weight, module):
            return {"left": weight[:1], "right": weight[1:]}

    class Export(DeepSeekV3Bridge):
        def build_conversion_tasks(self, hf_pretrained, models, weight_dtype="source"):
            return [
                WeightConversionTask(
                    "weight",
                    "weight",
                    Split("weight", "left"),
                    megatron_module=models[0],
                    param_weight=models[0].weight,
                    weight_dtype=weight_dtype,
                )
            ]

    save_file(
        {"left": torch.ones(1, 2).bfloat16(), "right": torch.ones(1, 2).double()},
        tmp_path / "model.safetensors",
    )
    pretrained = PreTrainedCausalLM(tmp_path)
    pretrained.config = PretrainedConfig()
    auto = AutoBridge(pretrained)
    model = torch.nn.Linear(2, 2, bias=False)
    model.config = SimpleNamespace(share_embeddings_and_output_weights=False)
    bridge = Export()
    bridge._cached_param_objects_adapter = []
    monkeypatch.setattr(conversion, "unwrap_model", lambda models: models)
    with patch.object(AutoBridge, "_model_bridge", new_callable=PropertyMock, return_value=bridge):
        got = dict(auto.export_hf_weights([model], weight_dtype=policy, show_progress=False))
    expected = {
        "source": (torch.bfloat16, torch.float64),
        "megatron": (torch.float32, torch.float32),
        torch.float16: (torch.float16, torch.float16),
    }[policy]
    for (name, tensor), dtype, row in zip(got.items(), expected, model.weight.split(1)):
        torch.testing.assert_close(tensor, row.to(dtype), rtol=0, atol=0)
