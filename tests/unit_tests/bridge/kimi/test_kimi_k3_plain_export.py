# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Strict plain exports replace Kimi packed expert names without relaxing completeness."""

import json
import sys
from types import SimpleNamespace
from unittest.mock import PropertyMock, patch

import pytest
import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import PretrainedConfig, PreTrainedTokenizerFast

from megatron.bridge.conversion import model_bridge as conversion
from megatron.bridge.conversion.auto_bridge import AutoBridge
from megatron.bridge.conversion.model_bridge import WeightConversionTask
from megatron.bridge.conversion.param_mapping import DirectMapping
from megatron.bridge.hf_pretrained.causal_lm import PreTrainedCausalLM
from megatron.bridge.hf_pretrained.state import SafeTensorsStateSource
from megatron.bridge.models.kimi.kimi_k3.kimi_k3_bridge import KimiK3Bridge

_EXPERT = "language_model.model.layers.0.block_sparse_moe.experts.0.w2.weight"
_LEARNED = "language_model.model.layers.0.learned.scale"


@pytest.mark.parametrize("distributed_save", [False, True])
@pytest.mark.parametrize(
    ("weight_dtype", "missing"),
    [("source", None), ("megatron", None), ("megatron", "expert"), ("megatron", "learned_scale")],
)
def test_kimi_packed_source_saves_plain_expert_strictly(
    tmp_path, monkeypatch, distributed_save, weight_dtype, missing
):
    # Exercise both saver implementations without optional KDA kernels or GPU model construction.
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)
    model = torch.nn.Module()
    model.expert = torch.nn.Parameter(torch.full((2, 32), 0.25, dtype=torch.bfloat16))
    model.learned_scale = torch.nn.Parameter(torch.tensor([1.000000119], dtype=torch.float32))
    model.config = SimpleNamespace(
        mtp_num_layers=0,
        num_moe_experts=0,
        share_embeddings_and_output_weights=False,
        params_dtype=torch.bfloat16,
    )
    group = SimpleNamespace(size=lambda: 1, rank=lambda: 0)
    model.pg_collection = SimpleNamespace(pp=group)
    config = PretrainedConfig(
        architectures=["KimiK3ForConditionalGeneration"],
        dtype="bfloat16",
        text_config=PretrainedConfig(num_hidden_layers=1, dtype="bfloat16"),
        quantization_config={"quant_method": "compressed-tensors"},
    )
    source_dir, output = tmp_path / "source", tmp_path / "output"
    source_dir.mkdir()
    config.save_pretrained(source_dir)
    reference = {
        _EXPERT + "_packed": torch.full((2, 16), 0x77, dtype=torch.uint8),
        _EXPERT + "_scale": torch.full((2, 1), 127, dtype=torch.uint8),
        _LEARNED: model.learned_scale.detach().clone(),
    }
    save_file(reference, source_dir / "model.safetensors")
    (source_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(reference, "model.safetensors")})
    )
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel({"[UNK]": 0}, unk_token="[UNK]")), unk_token="[UNK]"
    )
    tokenizer.save_pretrained(source_dir)
    source_files = {file.name: file.read_bytes() for file in source_dir.iterdir()}
    pretrained = PreTrainedCausalLM(source_dir)
    pretrained.config = config
    source = pretrained.state.source
    original_inventory = dict(source.key_to_filename_map)
    original_config = config.to_dict()
    auto = AutoBridge(pretrained)

    class PlainKimi(KimiK3Bridge):
        def build_conversion_tasks(self, hf_pretrained, models, weight_dtype="source"):
            self.hf_pretrained = hf_pretrained
            self.hf_config = hf_pretrained.config
            tasks = []
            for param_name, hf_name in (("expert", _EXPERT), ("learned_scale", _LEARNED)):
                if param_name == missing:
                    continue
                mapping = DirectMapping(param_name, hf_name)
                mapping.set_process_groups_from_pg_collection(model.pg_collection)
                tasks.append(
                    WeightConversionTask(
                        param_name=param_name,
                        global_param_name=param_name,
                        mapping=mapping,
                        megatron_module=model,
                        param_weight=getattr(model, param_name),
                        weight_dtype=weight_dtype,
                    )
                )
            return tasks

        def _should_emit_hf_passthrough(self, *_args, **_kwargs):
            return False

    bridge = PlainKimi()
    bridge.hf_config = config
    bridge._cached_param_objects_adapter = []
    monkeypatch.setattr(conversion, "unwrap_model", lambda models: models)
    with (
        patch.object(AutoBridge, "_model_bridge", new_callable=PropertyMock, return_value=bridge),
        patch.dict(
            sys.modules,
            {"modelopt.torch.quantization.utils": SimpleNamespace(is_quantized=lambda _: False)},
        ),
    ):
        if missing:
            with pytest.raises(RuntimeError, match="original checkpoint were not written"):
                auto.save_hf_pretrained(
                    [model],
                    output,
                    weight_dtype=weight_dtype,
                    distributed_save=distributed_save,
                    show_progress=False,
                )
        else:
            auto.save_hf_pretrained(
                [model],
                output,
                weight_dtype=weight_dtype,
                distributed_save=distributed_save,
                show_progress=False,
            )
    assert dict(source.key_to_filename_map) == original_inventory
    assert config.to_dict() == original_config
    assert {file.name: file.read_bytes() for file in source_dir.iterdir()} == source_files
    if missing:
        return
    saved = SafeTensorsStateSource(output)
    tensors = saved.load_tensors(saved.get_all_keys())
    saved_config = json.loads((output / "config.json").read_text())
    assert torch.equal(tensors[_LEARNED], model.learned_scale)
    assert tensors[_LEARNED].dtype == torch.float32
    if weight_dtype == "megatron":
        assert set(tensors) == {_EXPERT, _LEARNED}
        assert tensors[_EXPERT].dtype == torch.bfloat16
        assert torch.equal(tensors[_EXPERT], model.expert)
        assert "quantization_config" not in saved_config
    else:
        assert set(tensors) == set(reference)
        restored = bridge._load_one_hf_weight(_EXPERT, tensors)
        assert torch.equal(restored, model.expert)


def test_kimi_plain_name_collision_fails_before_conversion(tmp_path, monkeypatch):
    """Reject ambiguous source inventory before starting tensor-conversion collectives."""
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    save_file(
        {
            _EXPERT + "_packed": torch.zeros((2, 16), dtype=torch.uint8),
            _EXPERT + "_scale": torch.ones((2, 1), dtype=torch.uint8),
            _EXPERT: torch.ones((2, 32), dtype=torch.bfloat16),
        },
        source_dir / "model.safetensors",
    )
    source = SafeTensorsStateSource(source_dir)
    original_inventory = dict(source.key_to_filename_map)
    auto = object.__new__(AutoBridge)
    auto.hf_pretrained = SimpleNamespace(state=SimpleNamespace(source=source))
    bridge = KimiK3Bridge()
    output = tmp_path / "output"
    with (
        patch.object(AutoBridge, "_model_bridge", new_callable=PropertyMock, return_value=bridge),
        patch.object(bridge, "stream_weights_megatron_to_hf") as stream,
        pytest.raises(ValueError, match="Source tensor renames collide"),
    ):
        auto.save_hf_weights([], output, weight_dtype="megatron")
    stream.assert_not_called()
    assert source.key_to_filename_map == original_inventory
    assert not output.exists()


def test_kimi_plain_rename_needs_only_the_source_index(tmp_path):
    """Packed-to-plain inventory renaming must not download or inspect original shards."""
    index = {
        _EXPERT + "_packed": "not-downloaded.safetensors",
        _EXPERT + "_scale": "not-downloaded.safetensors",
        _LEARNED: "not-downloaded.safetensors",
    }
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": index}))
    source = SafeTensorsStateSource(tmp_path)
    pretrained = SimpleNamespace(state=SimpleNamespace(source=source))
    assert KimiK3Bridge().hf_source_encoding_key_renames(pretrained) == {
        _EXPERT + "_packed": _EXPERT
    }
    assert {path.name for path in tmp_path.iterdir()} == {"model.safetensors.index.json"}
