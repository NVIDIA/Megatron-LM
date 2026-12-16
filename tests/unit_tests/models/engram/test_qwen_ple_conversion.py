# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Round-trip and layer-selection tests for the HF PLE -> Megatron Engram weight converter."""

import json
import sys

import pytest
import torch

from megatron.core.models.engram.config import allocate_qwen_table_sizes
from megatron.core.models.engram.engram import Engram
from tools.engram import convert_qwen_ple

from ._test_utils import make_module_config, make_pg_collection
from .test_qwen_variant import _EOS, _qwen_config


def _fake_hf_state(module: Engram, hf_layer_index: int, pad_to: int = 8):
    """Serialize an Engram module into the HF PLE key layout (fused padded table)."""
    prefix = f"model.layers.{hf_layer_index}.ple."
    state = {
        f"{prefix}ple_embedding.layer_multipliers": module.hash_multipliers.clone(),
        f"{prefix}key_proj.weight": module.key_projection.weight.detach().clone(),
        f"{prefix}value_proj.weight": module.value_projection.weight.detach().clone(),
        f"{prefix}norm_key.weight": module.key_norm.weight.detach().clone(),
        f"{prefix}norm_query.weight": module.query_norm.weight.detach().clone(),
        f"{prefix}norm_conv.weight": module.conv_norm.weight.detach().clone(),
        f"{prefix}conv1d.weight": module.short_conv.weight.detach().clone(),
    }
    state[f"{prefix}ple_embedding.ngram_heads_vocab_sizes"] = torch.tensor(
        [table.global_num_embeddings for table in module.embedding.tables]
    )
    full = torch.cat([table.weight.detach() for table in module.embedding.tables], dim=0)
    padded_rows = -(-full.shape[0] // pad_to) * pad_to
    padding = full.new_zeros((padded_rows - full.shape[0], full.shape[1]))
    full_padded = torch.cat([full, padding], dim=0)
    # Split the table into uneven dim-0 shards, as HF checkpoints store it.
    split = full_padded.shape[0] // 2
    state[f"{prefix}ple_embedding.ngram_embedding.weight.part_0"] = full_padded[:split]
    state[f"{prefix}ple_embedding.ngram_embedding.weight.part_1"] = full_padded[split:]
    return state


def _build_module(seed: int, layer_ids=(1,), layer_number: int = 1) -> Engram:
    torch.manual_seed(seed)
    return Engram(
        config=make_module_config(num_streams=4),
        engram_config=_qwen_config(layer_ids=layer_ids),
        layer_number=layer_number,
        pg_collection=make_pg_collection(),
    )


# Table budget, n-gram order and hash heads of _qwen_config: four heads per PLE layer, taking
# consecutive primes from 17 on.
_HF = dict(
    ngram_vocab_size_base=17,
    ngram_size=3,
    heads_per_ngram=2,
    vocab_size=32,
    eos_token_id=[_EOS, 31],
)


def _two_layer_hf_state():
    """HF state with PLE on decoder layers 2 and 5 (``ple_layer_ids`` 3 and 6), padded tables."""
    modules = {
        hf_layer_index: _build_module(
            seed=hf_layer_index, layer_ids=(3, 6), layer_number=hf_layer_index + 1
        )
        for hf_layer_index in (2, 5)
    }
    state = {}
    for hf_layer_index, module in modules.items():
        state.update(_fake_hf_state(module, hf_layer_index, pad_to=64))
    return state, modules


def test_hf_bundle_round_trip_restores_module_exactly():
    source = _build_module(seed=5)
    with torch.no_grad():
        source.short_conv.weight.normal_(std=0.05)
        source.key_norm.weight.normal_(std=0.02)
    state = _fake_hf_state(source, hf_layer_index=0)

    bundle = convert_qwen_ple.convert_hf_ple_layer(
        state,
        state.__getitem__,
        hf_layer_index=0,
        text_config=_HF,
        ple_layer_index=0,
        table_sizes=source.engram_config.table_sizes(1),
    )
    # Cross-check against an independent allocation, not the value we just passed in.
    assert bundle["table_sizes"] == list(allocate_qwen_table_sizes(17, (1,), 3, 2)[1])

    target = _build_module(seed=11)  # different init; must be fully overwritten
    convert_qwen_ple.load_bundle_into_engram(target, bundle)

    for (name, source_param), target_param in zip(source.named_parameters(), target.parameters()):
        torch.testing.assert_close(target_param, source_param, msg=name)

    tokens = torch.tensor([[3, 9, _EOS, 4, 2, 6, 1, 5, 8, 2, 11, 4]], dtype=torch.int64)
    hidden = torch.randn(tokens.shape[1], 1, 32, dtype=torch.float64)
    torch.testing.assert_close(target(hidden, tokens), source(hidden, tokens))


@pytest.mark.parametrize(
    "key,value",
    [
        ("hash_seed", 0),
        ("unigram_vocab_size", 64),
        ("eos_token_id", 3),
        ("hf_layer_index", 1),
        ("ple_layer_index", 1),
        ("max_ngram_order", 4),
        ("table_sizes", []),
        ("width", None),
        ("legacy", None),
    ],
)
def test_rejected_bundle_preserves_all_parameters(key, value):
    source, target = _build_module(5), _build_module(11)
    state = _fake_hf_state(source, 0)
    [bundle] = convert_qwen_ple.convert_hf_ple_layers(state, state.__getitem__, [0], _HF)
    if key == "width":
        bundle["tables"][-1] = bundle["tables"][-1][:, :1]  # copy_ would broadcast.
        key = "Table shape"
    elif key == "legacy":
        bundle.pop("format")
        key = "Reconvert"
    else:
        bundle[key] = value
    before = [p.detach().clone() for p in target.parameters()]
    with pytest.raises(ValueError, match=key):
        convert_qwen_ple.load_bundle_into_engram(target, bundle)
    assert all(torch.equal(p, old) for p, old in zip(target.parameters(), before))


def test_config_and_source_hashes_must_agree(tmp_path, monkeypatch):
    from safetensors.torch import save_file

    source, target = _build_module(5), _build_module(11)
    save_file(_fake_hf_state(source, 0), tmp_path / "state.safetensors")
    path = tmp_path / "config.json"
    cfg = dict(_HF, ple_layer_ids=[1])
    args = ["convert", "--hf-checkpoint", str(tmp_path), "--hf-layer-indices", "0"]
    monkeypatch.setattr(sys, "argv", args + ["--output", str(tmp_path)])
    path.write_text(json.dumps({"text_config": dict(cfg, seed=0)}))
    with pytest.raises(ValueError, match="layer_multipliers"):
        convert_qwen_ple.main()
    # An omitted seed uses 1234. A list of EOS IDs uses the first entry.
    path.write_text(json.dumps({"text_config": cfg}))
    convert_qwen_ple.main()
    convert_qwen_ple.load_bundle_into_engram(target, tmp_path / "ple_layer_0_hf0.pt")
    for actual, expected in zip(target.parameters(), source.parameters()):
        assert torch.equal(actual, expected)


def test_selected_layer_keeps_its_ordinal_among_the_checkpoint_ple_layers():
    state, modules = _two_layer_hf_state()
    config = dict(_HF, ple_layer_ids=[3, 6])

    # Only the second PLE layer is selected; its heads still take the fifth to eighth prime.
    [bundle] = convert_qwen_ple.convert_hf_ple_layers(state, state.__getitem__, [5], config)
    convert_qwen_ple.load_bundle_into_engram(modules[5], bundle)
    assert bundle["ple_layer_index"] == 1
    assert bundle["table_sizes"] == [31, 37, 41, 43]
    for table, converted in zip(modules[5].embedding.tables, bundle["tables"]):
        assert torch.equal(converted, table.weight)

    with pytest.raises(ValueError, match="carry no PLE"):
        convert_qwen_ple.convert_hf_ple_layers(state, state.__getitem__, [4], config)
    # A configuration that names a PLE layer the checkpoint holds no weights for.
    with pytest.raises(ValueError, match="stores no PLE weights"):
        convert_qwen_ple.convert_hf_ple_layers(
            state, state.__getitem__, [8], dict(_HF, ple_layer_ids=[3, 6, 9])
        )
    # A configuration that puts the layer at another ordinal than the one its table was built
    # with: the head sizes stored next to the table tell.
    with pytest.raises(ValueError, match="records the head sizes"):
        list(
            convert_qwen_ple.convert_hf_ple_layers(
                state, state.__getitem__, [5], dict(_HF, ple_layer_ids=[6])
            )
        )


def test_checkpoint_without_ple_layer_ids_needs_the_complete_ordered_list():
    state, _ = _two_layer_hf_state()

    for selection in ([5], [5, 2]):
        with pytest.raises(ValueError, match="every PLE layer"):
            convert_qwen_ple.convert_hf_ple_layers(state, state.__getitem__, selection, _HF)

    bundles = convert_qwen_ple.convert_hf_ple_layers(state, state.__getitem__, [2, 5], _HF)
    assert [bundle["table_sizes"] for bundle in bundles] == [[17, 19, 23, 29], [31, 37, 41, 43]]


def test_released_row_shards_restore_tables_across_head_and_file_boundaries(tmp_path):
    from safetensors.torch import save_file

    sizes = (71, 73, 79)
    # The released layer uses 128 numbered tensor keys across safetensors files. Every row
    # is identifiable; prime head boundaries cut through shards and the tail is padding.
    padded = torch.arange(256 * 2, dtype=torch.float32).reshape(256, 2)
    prefix = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding"
    weight_map = {}
    for part in range(2):
        filename = f"model-{part}.safetensors"
        state = {}
        for i in reversed(range(part, 128, 2)):
            key = f"{prefix}.shard_{i}.weight"
            state[key] = padded[2 * i : 2 * i + 2]
            weight_map[key] = filename
        save_file(state, tmp_path / filename)
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))

    index, load = convert_qwen_ple._open_hf_state(tmp_path)
    converted = convert_qwen_ple._load_head_tables(index, load, prefix, sizes)
    for actual, expected in zip(converted, padded[: sum(sizes)].split(sizes)):
        assert torch.equal(actual, expected)

    del index[f"{prefix}.shard_17.weight"]
    with pytest.raises(ValueError, match="consecutive shards"):
        convert_qwen_ple._load_head_tables(index, load, prefix, sizes)
