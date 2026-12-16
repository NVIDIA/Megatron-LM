# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Released V4.1 safetensors -> independently checked weights in a trainable Engram."""

import json

import numpy as np
import pytest
import torch
from safetensors import SafetensorError
from safetensors.torch import load_file, save_file

from tools.engram import convert_deepseek_v41
from tools.engram.convert_deepseek_v41 import convert, load_into_engram

# The source searches for unused primes globally, including across layers. A request
# for layer 14 alone must start its fused table with the fifth prime and not the first.
_HEAD_SIZES = {1: (17, 19, 23, 29), 14: (31, 37, 41, 43)}
_HEAD_DIM = 64
_HIDDEN = 16
_STREAMS = 2
_EPSILON = 1e-20


def _source(checkpoint, fp8=True):
    """Build real HF keys and an oracle that expands scales by directly indexing each element."""
    checkpoint.mkdir()
    config = {
        "text_config": {
            "engram_layer_ids": list(_HEAD_SIZES),
            "engram_num_embeddings": [sum(sizes) for sizes in _HEAD_SIZES.values()],
            "engram_max_ngram_size": 3,
            "engram_n_heads": 2,
            "engram_head_dim": _HEAD_DIM,
            "engram_vocab_size": 17,
            "engram_pad_token_id": 2,
            "engram_compressed_vocab_size": 32,
            "rms_norm_eps": _EPSILON,
            "hc_mult": _STREAMS,
            "hidden_size": _HIDDEN,
        },
        "quantization_config": {
            "quant_method": "fp8",
            "weight_block_size": [32, 32],
            "scale_fmt": "ue8m0",
        },
    }
    (checkpoint / "config.json").write_text(json.dumps(config))
    index, expected = {}, {}
    for layer, sizes in _HEAD_SIZES.items():
        tensors, decoded = {}, {}
        prefix = f"layers.{layer}.engram."
        matrices = {
            "embed": (sum(sizes), _HEAD_DIM, 1),
            "wkv": ((_STREAMS + 1) * _HIDDEN, len(sizes) * _HEAD_DIM, 32),
        }
        for name, (rows, cols, block_rows) in matrices.items():
            row = torch.arange(rows)[:, None]
            col = torch.arange(cols)[None, :]
            values = ((row * 3 + col + layer) % 13 - 6).to(torch.bfloat16)
            if fp8:
                weight = values.to(torch.float8_e4m3fn)
                scale_rows = torch.arange((rows + block_rows - 1) // block_rows)[:, None]
                scale_cols = torch.arange((cols + 31) // 32)[None, :]
                factors = torch.exp2(((scale_rows + scale_cols) % 5 - 2).float())
                tensors[prefix + name + ".scale"] = factors.to(torch.float8_e8m0fnu)
                decoded[name] = (values.float() * factors[row // block_rows, col // 32]).bfloat16()
            else:
                weight = values
                decoded[name] = values
            tensors[prefix + name + ".weight"] = weight
        for name, sign in (("q_weight", 1), ("k_weight", -1)):
            weight = (sign * torch.arange(_STREAMS * _HIDDEN)).to(torch.bfloat16)
            tensors[prefix + name] = weight.reshape(_STREAMS, _HIDDEN)
            decoded[name] = weight
        filename = f"layer-{layer}.safetensors"
        save_file(tensors, checkpoint / filename)
        index.update(dict.fromkeys(tensors, filename))
        expected[layer] = decoded
    (checkpoint / "model.safetensors.index.json").write_text(json.dumps({"weight_map": index}))
    return expected


def _target(tmp_path, source_layer, *, seed=-10007, epsilon=_EPSILON, bad_multiplier=False):
    from megatron.core.models.engram.config import EngramConfig
    from megatron.core.models.engram.engram import Engram

    from ._test_utils import make_module_config, make_pg_collection, write_tokenizer_map

    layers = tuple(i + 1 for i in _HEAD_SIZES)
    path = write_tokenizer_map(
        tmp_path / "target-tokenizer.json", layer_ids=layers, hash_seed=seed, pad_token_id=2
    )
    artifact = json.loads(path.read_text())
    for layer in layers:
        generator = np.random.default_rng(10007 * layer + seed)
        half_bound = (np.iinfo(np.int64).max // 32) // 2
        samples = generator.integers(0, half_bound, size=3, dtype=np.int64)
        artifact["layer_multipliers"][str(layer)] = (samples * 2 + 1).tolist()
    if bad_multiplier:
        artifact["layer_multipliers"][str(source_layer + 1)][0] += 2
    path.write_text(json.dumps(artifact))
    cfg = EngramConfig(
        variant="deepseek_v41",
        global_vocab_sizes=(17, 17),
        layer_ids=layers,
        max_ngram_order=3,
        num_hash_heads=2,
        memory_dim=2 * _HEAD_DIM,
        kernel_size=1,
        hash_seed=seed,
        boundary_token_id=2,
        tokenizer_map_path=str(path),
    )
    host = make_module_config(num_streams=_STREAMS, dtype=torch.bfloat16)
    host.hidden_size = _HIDDEN
    host.layernorm_epsilon = epsilon
    return Engram(host, cfg, source_layer + 1, make_pg_collection())


@pytest.mark.parametrize("fp8", [False, True], ids=["bf16", "released_fp8"])
def test_import_second_layer_without_first(tmp_path, fp8):
    checkpoint, output = tmp_path / "checkpoint", tmp_path / "output"
    source = _source(checkpoint, fp8)[14]
    # A missing unrequested layer shard must not prevent this conversion.
    (checkpoint / "layer-1.safetensors").unlink()
    convert(checkpoint, output, [14], chunk_rows=11)
    assert [p.name for p in output.iterdir()] == ["layer_14"]
    model = _target(tmp_path, 14)
    load_into_engram(model, output / "layer_14")
    for table, rows in zip(model.embedding.tables, source["embed"].split(_HEAD_SIZES[14])):
        torch.testing.assert_close(table.weight, rows, rtol=0, atol=0)
    for key, weight in (
        ("wkv", model.wkv.weight),
        ("q_weight", model.q_weight),
        ("k_weight", model.k_weight),
    ):
        torch.testing.assert_close(weight, source[key], rtol=0, atol=0)


@pytest.mark.parametrize("defect", ["missing_scale", "wrong_scale_shape", "wrong_index"])
def test_invalid_source_leaves_no_bundle(tmp_path, defect):
    checkpoint, output = tmp_path / "checkpoint", tmp_path / "out"
    _source(checkpoint)
    index_path = checkpoint / "model.safetensors.index.json"
    index = json.loads(index_path.read_text())
    key = "layers.14.engram.wkv.scale"
    if defect == "missing_scale":
        del index["weight_map"][key]
    elif defect == "wrong_index":
        index["weight_map"][key] = "layer-1.safetensors"
    else:
        path = checkpoint / "layer-14.safetensors"
        tensors = load_file(path)
        tensors[key] = tensors[key][:1].clone()
        save_file(tensors, path)
    index_path.write_text(json.dumps(index))
    with pytest.raises((KeyError, ValueError, SafetensorError)):
        convert(checkpoint, output, [14], chunk_rows=11)
    assert not list(output.glob("*"))


def test_interrupted_write_can_be_retried(tmp_path, monkeypatch):
    checkpoint, output = tmp_path / "checkpoint", tmp_path / "out"
    _source(checkpoint, fp8=False)

    def fail_second_head(tensors, filename):
        if "embedding.tables.1.weight" in tensors:
            assert (filename.parent / "embedding.tables.0.weight.0.safetensors").exists()
            raise OSError("checkpoint disk is full")
        save_file(tensors, filename)

    with monkeypatch.context() as patch:
        patch.setattr(convert_deepseek_v41, "save_file", fail_second_head)
        with pytest.raises(OSError, match="disk is full"):
            convert(checkpoint, output, [14], chunk_rows=11)
    assert list(output.iterdir()) == []
    convert(checkpoint, output, [14], chunk_rows=11)
    with pytest.raises(FileExistsError):
        convert(checkpoint, output, [14], chunk_rows=11)
    assert (output / "layer_14/bundle.json").is_file()


@pytest.mark.parametrize(
    "incompatibility", ["layer", "seed", "epsilon", "multipliers", "corrupt_chunk"]
)
def test_rejected_load_preserves_parameters(tmp_path, incompatibility):
    checkpoint, output = tmp_path / "checkpoint", tmp_path / "out"
    _source(checkpoint)
    convert(checkpoint, output, [14], chunk_rows=11)
    folder = output / "layer_14"
    model = _target(
        tmp_path,
        1 if incompatibility == "layer" else 14,
        seed=0 if incompatibility == "seed" else -10007,
        epsilon=1e-5 if incompatibility == "epsilon" else _EPSILON,
        bad_multiplier=incompatibility == "multipliers",
    )
    if incompatibility == "corrupt_chunk":
        # The last parameter is invalid; none of the earlier table or dense weights may change.
        save_file({"k_weight": torch.zeros(1)}, folder / "k_weight.0.safetensors")
    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    with pytest.raises(ValueError):
        load_into_engram(model, folder)
    for name, param in model.named_parameters():
        torch.testing.assert_close(param, before[name], rtol=0, atol=0)
