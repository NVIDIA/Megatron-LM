# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Repeated reads must be independent without caching a whole first pass.

Saving writes the keys a bridge declares as extra to their own shard, and still rejects other keys
the source checkpoint lacks.
"""

import json

import pytest
import torch
from safetensors.torch import load_file, save_file

from megatron.bridge.models.hf_pretrained.state import (
    EXTRA_KEYS_SHARD_FILENAME,
    SafeTensorsStateSource,
)

_BIAS = "layers.3.ffn.gate.bias"


@pytest.mark.parametrize("reuse_handles", ["0", "1"])
def test_cache_only_reused_weights_and_preserve_original_values(
    tmp_path, monkeypatch, reuse_handles
):
    monkeypatch.setenv("MBRIDGE_STATE_REUSE_HANDLES", reuse_handles)
    monkeypatch.setenv("MBRIDGE_STATE_CACHE_SMALL_TENSORS", "1")
    expected = torch.arange(8, dtype=torch.float32)
    save_file({"weight": expected, "scale": expected + 1}, tmp_path / "model.safetensors")
    source = SafeTensorsStateSource(tmp_path)
    first = source.load_tensors(["weight", "scale"])
    assert not source._small_tensor_cache
    first["weight"].zero_()
    second = source.load_tensors(["weight"])
    torch.testing.assert_close(second["weight"], expected)
    assert set(source._small_tensor_cache) == {"weight"}
    second["weight"].zero_()
    torch.testing.assert_close(source.load_tensors(["weight"])["weight"], expected)


def _write_source(directory, *, sharded):
    """A two-tensor source checkpoint, as one file or as two shards with an index."""
    weights = {"a.weight": torch.arange(4.0), "b.weight": torch.arange(4.0) + 4}
    directory.mkdir()
    if sharded:
        weight_map = {}
        for number, (key, value) in enumerate(weights.items(), start=1):
            filename = f"model-{number:05d}-of-00002.safetensors"
            save_file({key: value}, directory / filename)
            weight_map[key] = filename
        index = {"metadata": {"total_size": 32}, "weight_map": weight_map}
        (directory / "model.safetensors.index.json").write_text(json.dumps(index))
    else:
        save_file(weights, directory / "model.safetensors")
    return weights


def _read_output(directory):
    """The saved index's weight map and every tensor it lists."""
    weight_map = json.loads((directory / "model.safetensors.index.json").read_text())["weight_map"]
    return weight_map, {key: load_file(directory / name)[key] for key, name in weight_map.items()}


@pytest.fixture
def single_process(monkeypatch):
    # Both save paths write from rank 0 only; run them as one process under a distributed launch too.
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)


@pytest.mark.usefixtures("single_process")
@pytest.mark.parametrize("distributed_save", [False, True], ids=["rank0-save", "distributed-save"])
@pytest.mark.parametrize("strict", [True, False], ids=["strict", "not-strict"])
@pytest.mark.parametrize("sharded", [True, False], ids=["sharded-source", "single-file-source"])
def test_save_generator_writes_declared_extra_keys_to_their_own_shard(
    tmp_path, sharded, strict, distributed_save
):
    weights = _write_source(tmp_path / "source", sharded=sharded)
    bias = torch.tensor([0.5, -0.25])

    saved = SafeTensorsStateSource(tmp_path / "source").save_generator(
        iter([*weights.items(), (_BIAS, bias)]),
        tmp_path / "out",
        strict=strict,
        distributed_save=distributed_save,
        extra_key_suffixes=(".ffn.gate.bias",),
    )

    weight_map, state = _read_output(tmp_path / "out")
    if sharded:
        expected_shards = {"model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"}
        extra_shard = EXTRA_KEYS_SHARD_FILENAME
    else:
        # Transformers loads model.safetensors whenever it exists and then ignores the index.
        expected_shards = {"model-00001-of-00002.safetensors"}
        extra_shard = "model-00002-of-00002.safetensors"
    assert saved == {*expected_shards, extra_shard, "model.safetensors.index.json"}
    assert {path.name for path in (tmp_path / "out").glob("*.safetensors")} == {
        *expected_shards,
        extra_shard,
    }
    assert weight_map[_BIAS] == extra_shard
    assert set(state) == {*weights, _BIAS}
    for key, value in {**weights, _BIAS: bias}.items():
        torch.testing.assert_close(state[key], value, rtol=0, atol=0)


@pytest.mark.usefixtures("single_process")
@pytest.mark.parametrize("distributed_save", [False, True], ids=["rank0-save", "distributed-save"])
def test_save_generator_keeps_a_single_file_when_no_extra_key_arrives(tmp_path, distributed_save):
    weights = _write_source(tmp_path / "source", sharded=False)

    saved = SafeTensorsStateSource(tmp_path / "source").save_generator(
        iter(weights.items()),
        tmp_path / "out",
        distributed_save=distributed_save,
        extra_key_suffixes=(".ffn.gate.bias",),
    )

    assert saved == {"model.safetensors"}
    assert sorted(path.name for path in (tmp_path / "out").iterdir()) == ["model.safetensors"]
    state = load_file(tmp_path / "out" / "model.safetensors")
    for key, value in weights.items():
        torch.testing.assert_close(state[key], value, rtol=0, atol=0)


@pytest.mark.usefixtures("single_process")
@pytest.mark.parametrize("distributed_save", [False, True], ids=["rank0-save", "distributed-save"])
def test_save_generator_still_rejects_undeclared_keys(tmp_path, distributed_save):
    weights = _write_source(tmp_path / "source", sharded=True)
    source = SafeTensorsStateSource(tmp_path / "source")
    stream = [*weights.items(), (_BIAS, torch.ones(2)), ("layers.3.ffn.gate.other", torch.ones(2))]

    with pytest.raises(KeyError, match="layers.3.ffn.gate.other"):
        source.save_generator(
            iter(stream),
            tmp_path / "strict",
            distributed_save=distributed_save,
            extra_key_suffixes=(".ffn.gate.bias",),
        )
    with pytest.raises(KeyError, match=_BIAS):
        source.save_generator(
            iter(stream), tmp_path / "undeclared", distributed_save=distributed_save
        )
    source.save_generator(
        iter(stream),
        tmp_path / "not-strict",
        strict=False,
        distributed_save=distributed_save,
        extra_key_suffixes=(".ffn.gate.bias",),
    )

    weight_map, _ = _read_output(tmp_path / "not-strict")
    assert set(weight_map) == {*weights, _BIAS}
