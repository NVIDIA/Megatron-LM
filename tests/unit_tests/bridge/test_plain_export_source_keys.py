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

import sys
from types import SimpleNamespace
from unittest.mock import Mock, PropertyMock, patch

import pytest
import torch
from safetensors.torch import save_file
from transformers import PretrainedConfig

from megatron.bridge.models.conversion.auto_bridge import AutoBridge
from megatron.bridge.models.conversion.mapping_registry import MegatronMappingRegistry
from megatron.bridge.models.conversion.model_bridge import MegatronModelBridge, WeightConversionTask
from megatron.bridge.models.conversion.param_mapping import DirectMapping
from megatron.bridge.models.deepseek.deepseek_v4_bridge import DeepSeekV4Bridge
from megatron.bridge.models.hf_pretrained.causal_lm import PreTrainedCausalLM
from megatron.bridge.models.hf_pretrained.state import SafeTensorsStateSource


def _ignored_source_key_suffixes(tmp_path, *, weight_dtype, model_bridge_cls=Mock):
    """Run ``save_hf_weights`` with a stubbed bridge and model; return the suffixes strict saving ignores."""

    class _PreTrained(PreTrainedCausalLM):
        def __init__(self):
            pass  # Skip loading a checkpoint.

    hf_pretrained = _PreTrained()
    # The model keeps its MTP head, so the export ignores no MTP source keys.
    hf_pretrained.config = SimpleNamespace(num_hidden_layers=47)
    model_instance = SimpleNamespace(config=SimpleNamespace(mtp_num_layers=1))

    source = Mock(spec=SafeTensorsStateSource)
    source.has_glob.return_value = False
    captured = {}

    def _save_generator(generator, path, **kwargs):
        captured.update(kwargs)
        return set()

    source.save_generator.side_effect = _save_generator
    model_bridge = model_bridge_cls()
    model_bridge.stream_weights_megatron_to_hf.return_value = iter([])
    bridge = object.__new__(AutoBridge)
    bridge.hf_pretrained = hf_pretrained
    # save_hf_weights asks ModelOpt whether the model holds quantizers; this one holds none.
    modelopt_utils = SimpleNamespace(is_quantized=lambda module: False)
    with (
        patch.object(
            type(hf_pretrained),
            "state",
            new_callable=PropertyMock,
            return_value=SimpleNamespace(source=source),
        ),
        patch.object(
            AutoBridge, "_model_bridge", new_callable=PropertyMock, return_value=model_bridge
        ),
        patch.object(AutoBridge, "_get_model_instance", return_value=model_instance),
        patch.dict(sys.modules, {"modelopt.torch.quantization.utils": modelopt_utils}),
    ):
        bridge.save_hf_weights([Mock()], tmp_path, show_progress=False, weight_dtype=weight_dtype)
    return captured["ignored_source_key_suffixes"]


def test_plain_export_ignores_scale_inv_by_default(tmp_path):
    assert MegatronModelBridge.PLAIN_EXPORT_IGNORED_SOURCE_KEY_SUFFIXES == ("_scale_inv",)
    assert _ignored_source_key_suffixes(tmp_path, weight_dtype=None) is None
    assert _ignored_source_key_suffixes(tmp_path, weight_dtype=torch.bfloat16) == ("_scale_inv",)


@pytest.mark.parametrize(
    ("weight_dtype", "expected"), [(None, None), (torch.bfloat16, ("_scale_inv", "_amax"))]
)
def test_plain_export_ignores_the_bridge_suffixes(tmp_path, weight_dtype, expected):
    """A bridge that quantizes back on its default export names the scales a plain export leaves out."""

    class _RequantizingBridge(Mock):
        PLAIN_EXPORT_IGNORED_SOURCE_KEY_SUFFIXES = ("_scale_inv", "_amax")

    suffixes = _ignored_source_key_suffixes(
        tmp_path, weight_dtype=weight_dtype, model_bridge_cls=_RequantizingBridge
    )

    assert suffixes == expected


def test_plain_export_rejects_empty_suffixes(tmp_path):
    class _MisconfiguredBridge(Mock):
        PLAIN_EXPORT_IGNORED_SOURCE_KEY_SUFFIXES = ("",)

    with pytest.raises(ValueError, match="PLAIN_EXPORT_IGNORED_SOURCE_KEY_SUFFIXES"):
        _ignored_source_key_suffixes(
            tmp_path, weight_dtype=torch.bfloat16, model_bridge_cls=_MisconfiguredBridge
        )


class TestPreservedExportDtype:
    @pytest.mark.parametrize("preserve", [False, True])
    def test_pretrained_save_forwards_preserved_dtype(self, tmp_path, preserve):
        bridge = object.__new__(AutoBridge)
        with (
            patch.object(AutoBridge, "_save_hf_artifacts", return_value=None),
            patch.object(AutoBridge, "save_hf_weights") as save_weights,
        ):
            bridge.save_hf_pretrained([], tmp_path, preserve_parameter_dtype=preserve)
        save_weights.assert_called_once_with(
            [],
            tmp_path,
            True,
            True,
            distributed_save=False,
            save_every_n_ranks=1,
            weight_dtype=None,
            **({"preserve_parameter_dtype": True} if preserve else {}),
        )

    @pytest.mark.parametrize("method", ["save_hf_pretrained", "save_hf_weights"])
    def test_preserved_dtype_rejects_global_cast_before_writing(self, tmp_path, method):
        bridge = object.__new__(AutoBridge)
        output = tmp_path / "output"
        with pytest.raises(ValueError, match="mutually exclusive"):
            getattr(bridge, method)(
                [], output, weight_dtype=torch.bfloat16, preserve_parameter_dtype=True
            )
        assert not output.exists()

    @pytest.mark.parametrize("metadata", ["remote", "conflicting", "missing"])
    def test_preserved_dtype_records_remote_pipeline_owner(self, monkeypatch, metadata):
        from megatron.bridge.models.conversion import model_bridge as conversion

        tasks = [
            WeightConversionTask(
                "local", "local", Mock(), param_weight=torch.ones(1, dtype=torch.bfloat16)
            ),
            WeightConversionTask("remote", "remote", Mock()),
        ]
        native = Mock()
        native.build_conversion_tasks.return_value = tasks
        bridge = object.__new__(AutoBridge)
        bridge.hf_pretrained = PretrainedConfig()
        group = object()
        remote = {"remote": torch.float32} if metadata != "missing" else {}
        if metadata == "conflicting":
            remote["local"] = torch.float32

        def gather(stages, local, *, group):
            stages[:] = [local, remote]

        monkeypatch.setattr(conversion, "unwrap_model", lambda models: models)
        monkeypatch.setattr(conversion, "_get_pp_group", lambda models: group)
        monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
        monkeypatch.setattr(torch.distributed, "get_world_size", lambda group: 2)
        monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
        with patch.object(
            AutoBridge, "_model_bridge", new_callable=PropertyMock, return_value=native
        ):
            if metadata != "remote":
                with pytest.raises(ValueError, match="parameter dtype"):
                    bridge._dtype_preserving_export_tasks([Mock()])
            else:
                planned = bridge._dtype_preserving_export_tasks([Mock()])
                assert [task.weight_dtype for task in planned] == [torch.bfloat16, torch.float32]
                assert all(task.weight_dtype is None for task in tasks)

    @pytest.mark.parametrize("preserve", [False, True])
    def test_preserved_dtype_saves_folded_iq_values_and_mixed_dtypes(
        self, tmp_path, monkeypatch, preserve
    ):
        mtq = pytest.importorskip("modelopt.torch.quantization")
        from megatron.bridge.models.conversion import model_bridge as conversion
        from megatron.bridge.models.deepseek import deepseek_v4_bridge

        model = torch.nn.Module()
        model.linear = torch.nn.Linear(256, 2, bias=False, dtype=torch.bfloat16)
        model.hc = torch.nn.Parameter(torch.tensor([0.123456789, 1.000000119], dtype=torch.float32))
        model.register_buffer("routing", torch.tensor([2, 0], dtype=torch.int64))
        model.config = SimpleNamespace(
            mtp_num_layers=0, num_moe_experts=0, share_embeddings_and_output_weights=False
        )
        mtq.quantize(
            model.linear,
            {
                "quant_cfg": [
                    {"quantizer_name": "*", "enable": False},
                    {
                        "quantizer_name": "*weight_quantizer",
                        "cfg": {"num_bits": "iq2_xxs", "backend": "ggml"},
                        "enable": True,
                    },
                ],
                "algorithm": "max",
            },
            forward_loop=lambda linear: linear(torch.ones(1, 256, dtype=torch.bfloat16)),
        )
        mtq.fold_weight(model.linear)
        names = {
            "linear.weight": "layers.0.ffn.experts.0.w1.weight",
            "hc": "layers.0.hc_ffn_scale",
            "routing": "layers.0.attn.routing_table",
        }
        values = {"linear.weight": model.linear.weight, "hc": model.hc, "routing": model.routing}
        expected = {names[name]: weight.detach().clone() for name, weight in values.items()}
        scale_name = "layers.0.ffn.experts.0.w1.scale"
        source, output = tmp_path / "source", tmp_path / "output"
        source.mkdir()
        output.mkdir()
        save_file({**expected, scale_name: torch.ones(1)}, source / "model.safetensors")

        class SourceState(dict):
            pass

        state = SourceState(expected)
        state.source = SafeTensorsStateSource(source)

        class PlainBridge(DeepSeekV4Bridge):
            PLAIN_EXPORT_IGNORED_SOURCE_KEY_SUFFIXES = (".scale",)

            def mapping_registry(self):
                return MegatronMappingRegistry()

            def build_conversion_tasks(self, hf_pretrained, models, weight_dtype=None):
                group = SimpleNamespace(size=lambda: 1, rank=lambda: 0)
                tasks = []
                for name, tensor in values.items():
                    mapping = DirectMapping(name, names[name])
                    mapping.set_process_groups_from_pg_collection(SimpleNamespace(pp=group))
                    tasks.append(
                        WeightConversionTask(
                            param_name=name,
                            global_param_name=name,
                            mapping=mapping,
                            megatron_module=model,
                            param_weight=tensor,
                            weight_dtype=weight_dtype,
                        )
                    )
                return tasks

        requantized = []

        def source_format(weights, source_weights, **kwargs):
            # Stand in for the source-format GPU encoder, not the conversion or writer.
            requantized.append(True)
            result = dict(weights)
            if names["linear.weight"] in result:
                result[names["linear.weight"]] = result[names["linear.weight"]] * 2
                result[scale_name] = torch.ones(1)
            return result

        monkeypatch.setattr(
            deepseek_v4_bridge.quantization_utils, "requantize_hf_weight_scale_pairs", source_format
        )
        monkeypatch.setattr(conversion, "unwrap_model", lambda models: models)
        monkeypatch.setattr("modelopt.torch.quantization.utils.is_quantized", lambda module: False)
        bridge = object.__new__(AutoBridge)
        bridge.hf_pretrained = SimpleNamespace(config=PretrainedConfig(), state=state)
        with patch.object(
            AutoBridge, "_model_bridge", new_callable=PropertyMock, return_value=PlainBridge()
        ):
            bridge.save_hf_weights(
                [model], output, show_progress=False, preserve_parameter_dtype=preserve
            )
        source = SafeTensorsStateSource(output)
        actual = source.load_tensors(source.get_all_keys())
        if preserve:
            assert not requantized
            assert set(actual) == set(expected)
        else:
            assert requantized
            assert scale_name in actual
            expected[names["linear.weight"]] *= 2
        for name, reference in expected.items():
            assert actual[name].dtype == reference.dtype
            torch.testing.assert_close(actual[name], reference, rtol=0, atol=0)
        assert not (output / "quantizer_state.pth").exists()
        assert not (output / "quant_recipe.yaml").exists()
