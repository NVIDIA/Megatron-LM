# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Convert Qwen PLE weights from the HF layout into Megatron Engram modules.

HF layout (per PLE layer ``layers.{idx}.ple.``):
    ple_embedding.ngram_embedding.weight  -- one fused table over all heads, rows laid out
        head-major with per-head prime row counts, padded to a multiple of
        ``make_ngram_vocab_size_divisible_by`` (pad rows are never indexed and are dropped);
        checkpoints may store it whole or split into dim-0 shards (e.g. shard_0.weight).
    key_proj.weight / value_proj.weight   -- fused bias-free projections.
    norm_key.weight / norm_query.weight / norm_conv.weight -- zero-centered group RMSNorms.
    conv1d.weight                          -- depthwise dilated causal convolution.

The head primes are chained over the checkpoint's PLE layers in ascending layer order, so a
layer is converted with its ordinal among them (``ple_layer_ids`` of the checkpoint's
config.json), whichever layers are selected and in whatever order.

Megatron layout: one canonical bundle per Engram layer with per-head tables of exactly prime
row counts; ``load_bundle_into_engram`` copies each EP rank's row slice into an initialized
Engram module. The dense weights map 1:1 because the Megatron module uses the same fused
projections and group norms.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import torch

# Allow running as a script from the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from megatron.core.models.engram.config import (  # noqa: E402
    allocate_qwen_table_sizes,
    build_qwen_layer_multipliers,
)

_FORMAT = "megatron-qwen-ple-v1"

_DENSE_KEY_MAP = {
    "key_proj.weight": "key_projection.weight",
    "value_proj.weight": "value_projection.weight",
    "norm_key.weight": "key_norm.weight",
    "norm_query.weight": "query_norm.weight",
    "norm_conv.weight": "conv_norm.weight",
    "conv1d.weight": "short_conv.weight",
}

_PLE_LAYER_KEY = re.compile(r"(?:^|\.)layers\.(\d+)\.ple\.")


def _eos(config: dict) -> int | None:
    """Qwen uses the first EOS token to reset its hash windows."""
    eos = config.get("eos_token_id")
    if isinstance(eos, list):
        return eos[0] if eos else None
    return eos


def _read_text_config(checkpoint_dir: Path) -> dict:
    """Read the HF text model's PLE settings, including multimodal wrappers."""
    path = checkpoint_dir / "config.json"
    config = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    return config.get("text_config") or config


def resolve_ple_layer_indices(
    hf_layer_indices, weight_map, checkpoint_ple_layers: list[int] | None
) -> list[int]:
    """Return the ordinal of every selected HF layer among the checkpoint's PLE layers.

    Without configured layer IDs, require all stored PLE layers in ascending order.
    """
    selected = list(hf_layer_indices)
    stored = sorted(
        {int(match.group(1)) for match in map(_PLE_LAYER_KEY.search, weight_map) if match}
    )
    if checkpoint_ple_layers is None:
        if selected != stored:
            raise ValueError(
                f"Without ple_layer_ids, select every PLE layer in ascending order {stored}."
            )
        return list(range(len(stored)))

    unknown = set(selected).difference(checkpoint_ple_layers)
    if unknown:
        raise ValueError(f"HF layers {sorted(unknown)} carry no PLE according to config.json.")
    missing = set(selected).difference(stored)
    if missing:
        raise ValueError(f"The checkpoint stores no PLE weights for HF layers {sorted(missing)}.")
    return [checkpoint_ple_layers.index(index) for index in selected]


def _open_hf_state(checkpoint_dir: Path):
    """Return a key -> tensor loader over the safetensors files of an HF checkpoint."""
    from safetensors import safe_open

    index_path = checkpoint_dir / "model.safetensors.index.json"
    if index_path.is_file():
        weight_map = json.loads(index_path.read_text())["weight_map"]
    else:
        single = sorted(checkpoint_dir.glob("*.safetensors"))
        if not single:
            raise FileNotFoundError(f"No safetensors files under {checkpoint_dir}.")
        weight_map = {}
        for shard in single:
            with safe_open(shard, framework="pt") as handle:
                for key in handle.keys():
                    weight_map[key] = shard.name

    def load(key: str) -> torch.Tensor:
        # A returned tensor keeps its mapping alive. Release each file when the caller has
        # copied its rows, even for a layer that spans many physical safetensors files.
        with safe_open(checkpoint_dir / weight_map[key], framework="pt") as handle:
            return handle.get_tensor(key)

    return weight_map, load


def _table_keys(weight_map, table_prefix: str) -> list[str]:
    """Return the HF embedding tensors in logical row order, independent of file order."""
    whole_key = f"{table_prefix}.weight"
    if whole_key in weight_map:
        return [whole_key]

    pattern = re.compile(re.escape(table_prefix) + r"\.shard_(\d+)\.weight")
    numbered = sorted((int(m[1]), key) for key in weight_map if (m := pattern.fullmatch(key)))
    if numbered:
        if any(index != expected for expected, (index, _) in enumerate(numbered)):
            raise ValueError(f"Expected consecutive shards starting at 0 under {table_prefix}.")
        return [key for _, key in numbered]

    # Older checkpoints place the shard suffix after "weight" (for example weight.part_10).
    keys = sorted(
        (key for key in weight_map if key.startswith(whole_key)),
        key=lambda key: [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", key)],
    )
    if not keys:
        raise KeyError(f"No table weights found under {table_prefix} in the checkpoint index.")
    return keys


def _load_head_tables(weight_map, load, table_prefix: str, table_sizes: tuple[int, ...]) -> list:
    """Copy contiguous input row shards directly into independent per-head tensors."""
    tables = []
    shard_start = 0
    for key in _table_keys(weight_map, table_prefix):
        shard = load(key)
        if shard.ndim != 2:
            raise ValueError(f"Expected a two-dimensional embedding shard at {key}.")
        if not tables:
            tables = [shard.new_empty((rows, shard.shape[1])) for rows in table_sizes]
        if shard.shape[1] != tables[0].shape[1] or shard.dtype != tables[0].dtype:
            raise ValueError(f"Inconsistent embedding width or dtype at {key}.")

        shard_end = shard_start + len(shard)
        head_start = 0
        for table in tables:
            head_end = head_start + len(table)
            start, end = max(head_start, shard_start), min(head_end, shard_end)
            if start < end:
                table[start - head_start : end - head_start].copy_(
                    shard[start - shard_start : end - shard_start]
                )
            head_start = head_end
        shard_start = shard_end
        del shard

    if shard_start < sum(table_sizes):
        raise ValueError(
            f"HF table has {shard_start} rows but the head primes need {sum(table_sizes)}; "
            "check ngram_vocab_size_base / heads / order."
        )
    return tables


def convert_hf_ple_layer(
    weight_map,
    load,
    hf_layer_index: int,
    ple_layer_index: int,
    *,
    table_sizes: tuple[int, ...],
    text_config: dict,
) -> dict:
    """Extract one HF PLE layer into the canonical Megatron Engram bundle."""
    prefix = f"model.layers.{hf_layer_index}.ple."
    if f"{prefix}key_proj.weight" not in weight_map:
        # Text-only checkpoints may omit the leading "model." or use a different stem.
        candidates = {key.split("ple.")[0] for key in weight_map if ".ple." in key}
        for candidate in candidates:
            if candidate.endswith(f"layers.{hf_layer_index}."):
                prefix = f"{candidate}ple."
                break
        else:
            raise KeyError(f"No PLE weights found for HF layer {hf_layer_index}.")

    sizes_key = f"{prefix}ple_embedding.ngram_heads_vocab_sizes"
    if sizes_key in weight_map and load(sizes_key).tolist() != list(table_sizes):
        raise ValueError(
            f"HF layer {hf_layer_index} records the head sizes for a different layout."
        )

    # Qwen4-Exp defaults seed to 1234 even when omitted from config.json.
    seed = text_config.get("seed", 1234)
    vocab = text_config.get("vocab_size")
    eos = _eos(text_config)
    if type(vocab) is not int or type(eos) is not int or not 0 <= eos < vocab:
        raise ValueError("Qwen PLE requires vocab_size and a valid eos_token_id from the source.")
    order = text_config.get("ngram_size", 3)
    multipliers = build_qwen_layer_multipliers(vocab, order, ple_layer_index, seed)
    key = f"{prefix}ple_embedding.layer_multipliers"
    if key in weight_map and load(key).tolist() != list(multipliers):
        raise ValueError(f"{key} disagrees with the source seed, vocabulary or PLE ordinal.")

    bundle = dict(
        format=_FORMAT,
        hf_layer_index=hf_layer_index,
        ple_layer_index=ple_layer_index,
        hash_seed=seed,
        unigram_vocab_size=vocab,
        eos_token_id=eos,
        max_ngram_order=order,
        table_sizes=list(table_sizes),
    )
    for hf_name, megatron_name in _DENSE_KEY_MAP.items():
        bundle[megatron_name] = load(f"{prefix}{hf_name}").clone()

    bundle["tables"] = _load_head_tables(
        weight_map, load, f"{prefix}ple_embedding.ngram_embedding", table_sizes
    )
    return bundle


def convert_hf_ple_layers(weight_map, load, hf_layer_indices, text_config: dict):
    """Return an iterator over the canonical bundles of the selected HF layers.

    The selection is validated here; each layer is converted when the iterator reaches it.
    """
    hf_layer_indices = list(hf_layer_indices)
    layers = text_config.get("ple_layer_ids")
    ple_layer_indices = resolve_ple_layer_indices(
        hf_layer_indices,
        weight_map,
        sorted({i - 1 for i in layers}) if layers is not None else None,
    )
    # One incremental prime scan covers every PLE layer up to the last selected one
    # (order-major heads, layers chained).
    all_table_sizes = allocate_qwen_table_sizes(
        text_config.get("ngram_vocab_size_base", 20_000_000),
        tuple(range(max(ple_layer_indices, default=-1) + 1)),
        text_config.get("ngram_size", 3),
        text_config.get("heads_per_ngram", 8),
    )
    return (
        convert_hf_ple_layer(
            weight_map,
            load,
            hf_layer_index,
            ple_layer_index,
            table_sizes=all_table_sizes[ple_layer_index],
            text_config=text_config,
        )
        for hf_layer_index, ple_layer_index in zip(hf_layer_indices, ple_layer_indices)
    )


@torch.no_grad()
def load_bundle_into_engram(module, bundle: dict | str | Path) -> None:
    """Validate addressing before any copy. A path maps the tables for rank-local reads."""
    if isinstance(bundle, (str, Path)):
        bundle = torch.load(bundle, map_location="cpu", weights_only=True, mmap=True)
    if bundle.get("format") != _FORMAT:
        raise ValueError("Expected a versioned Qwen PLE bundle. Reconvert the HF checkpoint.")
    cfg = module.engram_config
    if cfg.variant != "qwen":
        raise ValueError("Qwen PLE weights require the qwen variant.")
    expected = dict(
        hf_layer_index=module.layer_number - 1,
        ple_layer_index=cfg.layer_ids.index(module.layer_number),
        hash_seed=cfg.hash_seed,
        unigram_vocab_size=cfg.unigram_vocab_size,
        eos_token_id=cfg.boundary_token_id,
        max_ngram_order=cfg.max_ngram_order,
        table_sizes=list(cfg.table_sizes(module.layer_number)),
    )
    for key, value in expected.items():
        if bundle.get(key) != value:
            raise ValueError(f"Qwen PLE {key} mismatch: expected {value}, got {bundle.get(key)}.")

    dense = []
    for name in _DENSE_KEY_MAP.values():
        parameter = module.get_parameter(name)
        source = bundle[name]
        if parameter.shape != source.shape:
            raise ValueError(f"{name}: module {tuple(parameter.shape)} vs HF {tuple(source.shape)}")
        dense.append((parameter, source))
    tables = list(zip(module.embedding.tables, bundle["tables"], strict=True))
    for table, source in tables:
        shape = (table.global_num_embeddings, table.embedding_dim)
        if source.shape != shape:
            raise ValueError(f"Table shape mismatch: module {shape} vs HF {tuple(source.shape)}.")
    for parameter, source in dense:
        parameter.copy_(source)
    for table, source in tables:
        table.load_rows(0, source[table.row_start : table.row_end])


def main() -> None:
    """Convert the PLE weights of the selected HF layers into one bundle file per layer."""
    parser = argparse.ArgumentParser(description=__doc__, argument_default=argparse.SUPPRESS)
    parser.add_argument("--hf-checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--hf-layer-indices",
        required=True,
        type=int,
        nargs="+",
        help="0-based HF decoder layer indices to convert (config.ple_layer_ids minus one): any "
        "of the PLE layers when the checkpoint's config.json records ple_layer_ids, otherwise "
        "all of them in ascending order.",
    )
    parser.add_argument("--ngram-vocab-size-base", type=int)
    parser.add_argument("--max-ngram-order", dest="ngram_size", type=int)
    parser.add_argument("--num-hash-heads", dest="heads_per_ngram", type=int)
    parser.add_argument("--unigram-vocab-size", dest="vocab_size", type=int)
    parser.add_argument("--eos-token-id", type=int)
    parser.add_argument("--hash-seed", dest="seed", type=int)
    overrides = vars(parser.parse_args())
    checkpoint = overrides.pop("hf_checkpoint")
    output = overrides.pop("output")
    layers = overrides.pop("hf_layer_indices")
    config = _read_text_config(checkpoint)
    for key, value in overrides.items():
        recorded = _eos(config) if key == "eos_token_id" else config.get(key)
        if recorded is not None and recorded != value:
            parser.error(f"{key} conflicts with config.json")
        config[key] = value
    weight_map, load = _open_hf_state(checkpoint)
    output.mkdir(parents=True, exist_ok=True)
    for bundle in convert_hf_ple_layers(weight_map, load, layers, config):
        ple_layer_index, hf_layer_index = bundle["ple_layer_index"], bundle["hf_layer_index"]
        destination = output / f"ple_layer_{ple_layer_index}_hf{hf_layer_index}.pt"
        torch.save(bundle, destination)
        rows = sum(bundle["table_sizes"])
        print(
            f"Wrote {destination} ({len(bundle['table_sizes'])} hash-head tables, rows={rows}, "
            f"dense keys={len(_DENSE_KEY_MAP)})"
        )
        del bundle  # Release this layer's tables before requesting the next bundle.


if __name__ == "__main__":
    main()
