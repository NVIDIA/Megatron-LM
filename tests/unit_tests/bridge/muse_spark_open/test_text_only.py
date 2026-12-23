# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.

# Adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/98c67c6336235e790d7cd3c5b48b58f8b57baf32/tests/unit_tests/models/muse_spark_open/test_text_only.py
# Source license: Apache-2.0.

"""Language-only checkpoint selection must remain lazy, complete, and reversible."""

import importlib.util
import json
import sys
from unittest.mock import Mock

import pytest
import torch
from safetensors.torch import save_file
from transformers import PretrainedConfig

pytest.importorskip("transformers.models.muse_spark")

from megatron.bridge.models.hf_pretrained.causal_lm import PreTrainedCausalLM
from megatron.bridge.models.hf_pretrained.state import SafeTensorsStateSource
from megatron.bridge.models.muse_spark_open.text_only import (
    MuseSparkTextStateSource,
    export_text_artifacts,
    select_text_pretrained,
)

pytestmark = pytest.mark.unit


def test_projection_streams_decoder_and_separate_head_without_opening_perception(tmp_path):
    weights = {
        "model.language_model.embed_tokens.weight": torch.randn(8, 4),
        "model.language_model.norm.weight": torch.ones(4),
        "lm_head.weight": torch.randn(8, 4),
    }
    save_file(weights, tmp_path / "language.safetensors")
    weight_map = dict.fromkeys(weights, "language.safetensors")
    weight_map["model.vision_tower.weight"] = "deliberately-absent.safetensors"
    index = json.dumps({"weight_map": weight_map, "metadata": {}})
    (tmp_path / "model.safetensors.index.json").write_text(index)
    source = MuseSparkTextStateSource(tmp_path, revision=None, hub_kwargs={})
    expected = {
        key.replace("model.language_model.", "model."): value for key, value in weights.items()
    }
    assert set(source.keys()) == set(expected)
    for key, value in source.load_tensors(list(expected)).items():
        torch.testing.assert_close(value, expected[key], rtol=0, atol=0)
    with pytest.raises(KeyError, match="Not a selected language tensor"):
        source.load_tensors(["model.vision_tower.weight"])
    output = tmp_path / "export"
    written = source.save_generator(iter(expected.items()), output, strict=True)
    # Once torch.distributed is initialized (an earlier test in a launched run leaves it up),
    # only rank 0 writes; the other ranks consume the generator and write nothing.
    if torch.distributed.is_initialized() and torch.distributed.get_rank() != 0:
        assert written == set()
    else:
        saved = SafeTensorsStateSource(output)
        assert set(saved.keys()) == set(expected)
        for key, value in expected.items():
            torch.testing.assert_close(saved[key], value, rtol=0, atol=0)
    assert (tmp_path / "model.safetensors.index.json").read_text() == index


def test_projection_preserves_parent_tying_and_artifacts_without_mutating_source(tmp_path):
    source = PreTrainedCausalLM(tmp_path, local_files_only=True)
    source.config = PretrainedConfig(
        text_config=PretrainedConfig(tie_word_embeddings=True),
        tie_word_embeddings=False,
        dtype="bfloat16",
    )
    source._tokenizer = Mock()
    source._generation_config = Mock()
    before = source.config.to_dict()
    text = select_text_pretrained(source)
    assert text is not source
    assert text._text_only
    assert not text.config.tie_word_embeddings
    assert text.config.architectures == ["MuseSparkForCausalLM"]
    assert not hasattr(text.config, "text_config")
    assert text._tokenizer is source._tokenizer
    assert text._generation_config is source._generation_config
    assert text._processor is None and text._image_processor is None
    assert text.custom_file_patterns == []
    assert source.config.to_dict() == before
    assert select_text_pretrained(text) is text


def _tiny_text_model():
    """A two-layer Muse Spark text decoder (sliding, then full attention) with the export's head."""
    pytest.importorskip("transformers.models.muse_spark.modeling_muse_spark")
    from transformers.models.muse_spark.configuration_muse_spark import MuseSparkTextConfig

    from megatron.bridge.models.muse_spark_open.modeling_muse_spark_open import (
        muse_spark_open_transformers_patch as exported,
    )

    config = MuseSparkTextConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=64,
        sliding_window=4,
        num_local_experts=4,
        num_experts_per_tok=2,
        moe_hidden_size=16,
        moe_intermediate_size=16,
        bos_token_id=0,
        eos_token_id=1,
    )
    torch.manual_seed(0)
    return exported.MuseSparkForCausalLM(config).eval()


def test_exported_text_model_returns_tuples_and_requested_router_logits():
    """return_dict=False, passed or set in the config, returns the same outputs as a tuple."""
    model = _tiny_text_model()
    input_ids = torch.randint(2, 64, (2, 6))
    reference = model(input_ids, labels=input_ids, use_cache=True)
    assert reference.router_logits is None
    as_tuple = model(input_ids, labels=input_ids, use_cache=True, return_dict=False)
    model.config.return_dict = False
    try:
        from_config = model(input_ids, labels=input_ids, use_cache=True)
    finally:
        model.config.return_dict = True
    for outputs in (as_tuple, from_config):
        assert isinstance(outputs, tuple)
        loss, logits, cache = outputs
        torch.testing.assert_close(loss, reference.loss, rtol=0, atol=0)
        torch.testing.assert_close(logits, reference.logits, rtol=0, atol=0)
        assert cache.get_seq_length() == input_ids.shape[1]

    requested = model(input_ids, output_router_logits=True)
    decoder = model.model(input_ids, output_router_logits=True)
    torch.testing.assert_close(requested.logits, reference.logits, rtol=0, atol=0)
    assert len(requested.router_logits) == model.config.num_hidden_layers
    for actual, expected in zip(requested.router_logits, decoder.router_logits, strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    generated = model.generate(input_ids, max_new_tokens=2, do_sample=False)
    assert torch.equal(generated[:, : input_ids.shape[1]], input_ids)


def test_text_export_reloads_offline_through_its_auto_map_class(tmp_path, monkeypatch):
    """The class file the export installs loads the exported weights, with both output forms."""
    model = _tiny_text_model()
    input_ids = torch.randint(2, 64, (2, 6))
    expected = model(input_ids, output_router_logits=True)
    # Every rank writes its own copy: once torch.distributed is up, save_pretrained writes only
    # on rank 0, while config saving and save_file write on every rank.
    model.config.save_pretrained(tmp_path)
    save_file(model.state_dict(), tmp_path / "model.safetensors")
    export_text_artifacts(tmp_path)
    auto_map = json.loads((tmp_path / "config.json").read_text())["auto_map"]
    module_name, class_name = auto_map["AutoModelForCausalLM"].split(".")
    spec = importlib.util.spec_from_file_location(module_name, tmp_path / f"{module_name}.py")
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, module_name, module)
    spec.loader.exec_module(module)
    reloaded = getattr(module, class_name).from_pretrained(tmp_path).eval()

    logits, router_logits = reloaded(
        input_ids, use_cache=False, output_router_logits=True, return_dict=False
    )
    torch.testing.assert_close(logits, expected.logits, rtol=0, atol=0)
    for actual, reference in zip(router_logits, expected.router_logits, strict=True):
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)
