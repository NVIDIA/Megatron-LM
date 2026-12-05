# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Config-only HF export should release completed shards as conversion proceeds."""

import json
import weakref

import pytest
import torch
from safetensors.torch import load_file, save_file
from transformers import GptOssConfig

from megatron.bridge import AutoBridge
from megatron.bridge.models.conversion import modelopt_utils


def test_config_only_streams_shards(tmp_path, monkeypatch):
    bridge = AutoBridge.from_hf_config(GptOssConfig(architectures=["GptOssForCausalLM"]))
    first = None

    def weights(*args, **kwargs):
        nonlocal first
        for i in range(5):
            if i == 4:
                assert first() is None, "the exporter still holds tensors from a completed shard"
            tensor = torch.full((4, 4), float(i))
            if i == 1:
                tensor = tensor.T
            if i == 0:
                first = weakref.ref(tensor)
            yield f"weight{i}", tensor

    monkeypatch.setattr(type(bridge._model_bridge), "stream_weights_megatron_to_hf", weights)
    writer = modelopt_utils.save_safetensors_shards

    def small_shards(tensors, path, *, max_shard_size):
        assert max_shard_size == 5_000_000_000
        return writer(tensors, path, max_shard_size=128)

    monkeypatch.setattr(modelopt_utils, "save_safetensors_shards", small_shards)
    save_file({"stale": torch.ones(1)}, tmp_path / "model.safetensors")
    bridge.save_hf_weights([torch.nn.Linear(1, 1)], tmp_path, show_progress=False)

    assert not (tmp_path / "model.safetensors").exists()
    index = json.loads((tmp_path / "model.safetensors.index.json").read_text())
    assert index["metadata"]["total_size"] == 320
    assert len(set(index["weight_map"].values())) == 3
    for i in range(5):
        name = f"weight{i}"
        shard = load_file(tmp_path / index["weight_map"][name])
        torch.testing.assert_close(shard[name], torch.full((4, 4), float(i)))


def test_config_only_drains_after_write_error(tmp_path, monkeypatch):
    import safetensors.torch

    bridge = AutoBridge.from_hf_config(GptOssConfig(architectures=["GptOssForCausalLM"]))
    converted = []

    def weights(*args, **kwargs):
        for i in range(5):
            converted.append(i)
            yield f"weight{i}", torch.ones(4)

    monkeypatch.setattr(type(bridge._model_bridge), "stream_weights_megatron_to_hf", weights)
    writer = modelopt_utils.save_safetensors_shards
    monkeypatch.setattr(
        modelopt_utils,
        "save_safetensors_shards",
        lambda tensors, path, **kwargs: writer(tensors, path, max_shard_size=16),
    )
    save_file({"old": torch.zeros(1)}, tmp_path / "model.safetensors")

    def fail(*args, **kwargs):
        raise OSError("test write failure")

    monkeypatch.setattr(safetensors.torch, "save_file", fail)
    with pytest.raises(RuntimeError, match="test write failure"):
        bridge.save_hf_weights([torch.nn.Linear(1, 1)], tmp_path, show_progress=False)
    assert converted == list(range(5))
    assert {f.name for f in tmp_path.iterdir()} == {"model.safetensors"}
    torch.testing.assert_close(load_file(tmp_path / "model.safetensors")["old"], torch.zeros(1))
