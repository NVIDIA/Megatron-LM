# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Repeated reads must be independent without caching a whole first pass.

Saving writes the tensors a mapping exports although the source checkpoint lacks them to their own
shard, named apart from every source shard, and still rejects other keys the source lacks.
"""

import json

import pytest
import torch
from safetensors.torch import load_file, save_file

from megatron.bridge.hf_pretrained.state import (
    EXTRA_KEYS_SHARD_FILENAME,
    SafeTensorsStateSource,
    _extra_keys_shards,
)

_BIAS = "layers.3.ffn.gate.bias"


def _is_router_bias(name):
    """Stands in for MegatronMappingRegistry.exports_if_missing_from_source."""
    return name.endswith(".ffn.gate.bias")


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


def _write_source(directory, *, sharded, second_shard="model-00002-of-00002.safetensors"):
    """A two-tensor source checkpoint, as one file or as two shards with an index."""
    weights = {"a.weight": torch.arange(4.0), "b.weight": torch.arange(4.0) + 4}
    directory.mkdir()
    if sharded:
        weight_map = {}
        filenames = ("model-00001-of-00002.safetensors", second_shard)
        for filename, (key, value) in zip(filenames, weights.items()):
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
def test_save_generator_writes_keys_missing_from_source_to_their_own_shard(
    tmp_path, sharded, strict, distributed_save
):
    weights = _write_source(tmp_path / "source", sharded=sharded)
    bias = torch.tensor([0.5, -0.25])

    saved = SafeTensorsStateSource(tmp_path / "source").save_generator(
        iter([*weights.items(), (_BIAS, bias)]),
        tmp_path / "out",
        strict=strict,
        distributed_save=distributed_save,
        export_if_missing_from_source=_is_router_bias,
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
@pytest.mark.parametrize("missing_key", [False, True], ids=["no-missing-key", "missing-key"])
def test_save_generator_names_the_extra_shard_apart_from_source_shards(
    tmp_path, missing_key, distributed_save
):
    # A checkpoint saved with an extra shard already has one with that name: it can still be the
    # source of the next save, which numbers its own extra shard.
    weights = _write_source(
        tmp_path / "source", sharded=True, second_shard=EXTRA_KEYS_SHARD_FILENAME
    )
    bias = torch.tensor([0.5, -0.25])
    stream = [*weights.items(), (_BIAS, bias)] if missing_key else list(weights.items())

    saved = SafeTensorsStateSource(tmp_path / "source").save_generator(
        iter(stream),
        tmp_path / "out",
        distributed_save=distributed_save,
        export_if_missing_from_source=_is_router_bias,
    )

    weight_map, state = _read_output(tmp_path / "out")
    shards = {"model-00001-of-00002.safetensors", EXTRA_KEYS_SHARD_FILENAME}
    if missing_key:
        shards.add("model-extra-keys-1.safetensors")
    assert saved == {*shards, "model.safetensors.index.json"}
    assert {path.name for path in (tmp_path / "out").glob("*.safetensors")} == shards
    assert weight_map["b.weight"] == EXTRA_KEYS_SHARD_FILENAME
    expected = {**weights, _BIAS: bias} if missing_key else weights
    if missing_key:
        assert weight_map[_BIAS] == "model-extra-keys-1.safetensors"
    assert set(state) == set(expected)
    for key, value in expected.items():
        torch.testing.assert_close(state[key], value, rtol=0, atol=0)


@pytest.mark.parametrize(
    ("source_shards", "extra_shard", "renames"),
    [
        (
            {"model.safetensors"},
            "model-00002-of-00002.safetensors",
            {"model.safetensors": "model-00001-of-00002.safetensors"},
        ),
        (
            {"model-00001-of-00001.safetensors", "model-extra-keys.safetensors"},
            "model-extra-keys-1.safetensors",
            {},
        ),
        (
            {"model-extra-keys.safetensors", "model-extra-keys-1.safetensors"},
            "model-extra-keys-2.safetensors",
            {},
        ),
        (
            {"model.safetensors", "model-00002-of-00002.safetensors"},
            "model-00002-of-00002-1.safetensors",
            {"model.safetensors": "model-00001-of-00002.safetensors"},
        ),
    ],
    ids=["single-file", "extra-shard-taken", "numbered-shard-taken", "mixed"],
)
def test_extra_shard_names_never_reuse_a_source_shard_name(source_shards, extra_shard, renames):
    assert _extra_keys_shards(source_shards) == (extra_shard, renames)


@pytest.mark.usefixtures("single_process")
@pytest.mark.parametrize("distributed_save", [False, True], ids=["rank0-save", "distributed-save"])
def test_save_generator_keeps_a_single_file_when_no_extra_key_arrives(tmp_path, distributed_save):
    weights = _write_source(tmp_path / "source", sharded=False)

    saved = SafeTensorsStateSource(tmp_path / "source").save_generator(
        iter(weights.items()),
        tmp_path / "out",
        distributed_save=distributed_save,
        export_if_missing_from_source=_is_router_bias,
    )

    assert saved == {"model.safetensors"}
    assert sorted(path.name for path in (tmp_path / "out").iterdir()) == ["model.safetensors"]
    state = load_file(tmp_path / "out" / "model.safetensors")
    for key, value in weights.items():
        torch.testing.assert_close(state[key], value, rtol=0, atol=0)


@pytest.mark.usefixtures("single_process")
@pytest.mark.parametrize("distributed_save", [False, True], ids=["rank0-save", "distributed-save"])
def test_save_generator_still_rejects_other_keys_missing_from_source(tmp_path, distributed_save):
    weights = _write_source(tmp_path / "source", sharded=True)
    source = SafeTensorsStateSource(tmp_path / "source")
    stream = [*weights.items(), (_BIAS, torch.ones(2)), ("layers.3.ffn.gate.other", torch.ones(2))]

    with pytest.raises(KeyError, match="layers.3.ffn.gate.other"):
        source.save_generator(
            iter(stream),
            tmp_path / "strict",
            distributed_save=distributed_save,
            export_if_missing_from_source=_is_router_bias,
        )
    with pytest.raises(KeyError, match=_BIAS):
        source.save_generator(
            iter(stream), tmp_path / "not-exported", distributed_save=distributed_save
        )
    source.save_generator(
        iter(stream),
        tmp_path / "not-strict",
        strict=False,
        distributed_save=distributed_save,
        export_if_missing_from_source=_is_router_bias,
    )

    weight_map, _ = _read_output(tmp_path / "not-strict")
    assert set(weight_map) == {*weights, _BIAS}


@pytest.mark.usefixtures("single_process")
@pytest.mark.parametrize("distributed_save", [False, True], ids=["rank0-save", "distributed-save"])
def test_plain_export_omits_only_encoded_scale_companions(tmp_path, distributed_save):
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    encoded = {
        "fp8.weight": torch.ones((2, 4), dtype=torch.float8_e4m3fn),
        "fp8.weight_scale_inv": torch.ones((1, 1)),
        "fp4.weight": torch.zeros((2, 4), dtype=torch.int8),
        "fp4.scale": torch.ones((2, 1)),
    }
    retained = {
        "learned.weight": torch.arange(8.0).reshape(2, 4),
        "learned.scale": torch.tensor([1.25, 2.5]),
        "inverse.weight": torch.ones((2, 4)),
        "inverse.weight_scale_inv": torch.tensor([0.5, 0.25]),
        "hc_scale": torch.tensor([1.000000119], dtype=torch.float32),
        "standalone.scale": torch.tensor([0.125, 2.0], dtype=torch.float32),
    }
    weight_map = {}
    for filename, tensors in (("encoded.safetensors", encoded), ("retained.safetensors", retained)):
        save_file(tensors, source_dir / filename)
        weight_map.update(dict.fromkeys(tensors, filename))
    (source_dir / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    source = SafeTensorsStateSource(source_dir)
    ignored = source.encoded_scale_keys(packed_weights=True)
    assert ignored == {"fp8.weight_scale_inv", "fp4.scale"}
    expected = {
        **retained,
        "fp8.weight": torch.arange(8, dtype=torch.bfloat16).reshape(2, 4),
        "fp4.weight": torch.arange(16, dtype=torch.bfloat16).reshape(2, 8),
    }
    source.save_generator(
        iter(expected.items()),
        tmp_path / "out",
        distributed_save=distributed_save,
        ignored_source_keys=ignored,
    )
    index, actual = _read_output(tmp_path / "out")
    assert set(index) == set(expected)
    for name, value in expected.items():
        assert actual[name].dtype == value.dtype
        torch.testing.assert_close(actual[name], value, rtol=0, atol=0)
    assert set(source.get_all_keys()) == set(weight_map)
    # Matching names alone must not make learned floating-point scales optional.
    for missing in ("learned.scale", "inverse.weight_scale_inv", "standalone.scale"):
        with pytest.raises(RuntimeError):
            source.save_generator(
                ((key, value) for key, value in expected.items() if key != missing),
                tmp_path / ("missing-" + missing),
                distributed_save=distributed_save,
                ignored_source_keys=ignored,
            )


@pytest.mark.parametrize("layout", ["ambiguous", "unsupported-storage"])
def test_encoded_scale_inspection_refuses_invalid_pairs(tmp_path, layout):
    tensors = {"linear.weight": torch.ones((2, 4)), "linear.scale": torch.ones(2)}
    if layout == "ambiguous":
        tensors["linear.weight_scale_inv"] = torch.ones(2)
    else:
        tensors["linear.weight"] = torch.ones((2, 4), dtype=torch.int32)
    save_file(tensors, tmp_path / "model.safetensors")
    with pytest.raises(ValueError):
        SafeTensorsStateSource(tmp_path).encoded_scale_keys()


@pytest.mark.usefixtures("single_process")
@pytest.mark.parametrize("distributed_save", [False, True])
@pytest.mark.parametrize(
    "renames", [{"missing": "plain"}, {"a.weight": "b.weight"}, {"a.weight": ""}]
)
def test_save_rejects_invalid_source_key_renames(tmp_path, distributed_save, renames):
    weights = _write_source(tmp_path / "source", sharded=True)
    source = SafeTensorsStateSource(tmp_path / "source")
    with pytest.raises(ValueError, match="rename"):
        source.save_generator(
            iter(weights.items()),
            tmp_path / "output",
            distributed_save=distributed_save,
            source_key_renames=renames,
        )
