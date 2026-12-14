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

from megatron.core.models.engram.config import allocate_qwen_table_sizes  # noqa: E402

_DENSE_KEY_MAP = {
    "key_proj.weight": "key_projection.weight",
    "value_proj.weight": "value_projection.weight",
    "norm_key.weight": "key_norm.weight",
    "norm_query.weight": "query_norm.weight",
    "norm_conv.weight": "conv_norm.weight",
    "conv1d.weight": "short_conv.weight",
}

_PLE_LAYER_KEY = re.compile(r"(?:^|\.)layers\.(\d+)\.ple\.")


def read_hf_ple_layers(checkpoint_dir: Path) -> list[int] | None:
    """Return the 0-based decoder layers that carry PLE according to the checkpoint's config.json.

    The HF configuration records them 1-based as ``ple_layer_ids`` (under ``text_config`` in
    the multimodal wrapper) and numbers the PLE layers in ascending layer order. Returns None
    when the directory has no config.json or the configuration does not record them.
    """
    config_path = checkpoint_dir / "config.json"
    if not config_path.is_file():
        return None
    config = json.loads(config_path.read_text(encoding="utf-8"))
    for section in (config.get("text_config"), config):
        if isinstance(section, dict) and section.get("ple_layer_ids") is not None:
            return sorted({layer_id - 1 for layer_id in section["ple_layer_ids"]})
    return None


def resolve_ple_layer_indices(
    hf_layer_indices, weight_map, checkpoint_ple_layers: list[int] | None
) -> list[int]:
    """Return the ordinal of every selected HF layer among the checkpoint's PLE layers.

    ``checkpoint_ple_layers`` is the result of ``read_hf_ple_layers``. Without it the ordinals
    are known only when the selection is the complete ascending list of the PLE layers stored
    in the checkpoint, so any other selection is rejected.
    """
    selected = list(hf_layer_indices)
    stored = sorted(
        {int(match.group(1)) for match in map(_PLE_LAYER_KEY.search, weight_map) if match}
    )
    if checkpoint_ple_layers is not None:
        unknown = [index for index in selected if index not in checkpoint_ple_layers]
        if unknown:
            raise ValueError(
                f"HF layers {unknown} carry no PLE: the checkpoint configuration records PLE on "
                f"the 0-based decoder layers {checkpoint_ple_layers} (ple_layer_ids minus one)."
            )
        missing = [index for index in selected if index not in stored]
        if missing:
            raise ValueError(
                f"The checkpoint stores no PLE weights for the HF layers {missing}; it stores "
                f"them for the 0-based decoder layers {stored}."
            )
        return [checkpoint_ple_layers.index(index) for index in selected]
    if selected != stored:
        raise ValueError(
            "The checkpoint has no config.json recording ple_layer_ids, so the PLE ordinal of a "
            "layer is known only from the complete list: --hf-layer-indices must name every PLE "
            f"layer of the checkpoint in ascending order ({stored}), got {selected}."
        )
    return list(range(len(selected)))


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
    weight_map, load, hf_layer_index: int, ple_layer_index: int, *, table_sizes: tuple[int, ...]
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

    # HF records the head sizes of every PLE layer next to its table. They must be the ones
    # this layer is converted with, or its rows would be cut at the wrong boundaries.
    sizes_key = f"{prefix}ple_embedding.ngram_heads_vocab_sizes"
    if sizes_key in weight_map:
        recorded = load(sizes_key).tolist()
        if recorded != list(table_sizes):
            raise ValueError(
                f"HF layer {hf_layer_index} records the head sizes {recorded}, but PLE ordinal "
                f"{ple_layer_index} with the given ngram_vocab_size_base / heads / order gives "
                f"{list(table_sizes)}."
            )

    bundle = {"hf_layer_index": hf_layer_index, "ple_layer_index": ple_layer_index}
    for hf_name, megatron_name in _DENSE_KEY_MAP.items():
        bundle[megatron_name] = load(f"{prefix}{hf_name}").clone()

    bundle["tables"] = _load_head_tables(
        weight_map, load, f"{prefix}ple_embedding.ngram_embedding", table_sizes
    )
    bundle["table_sizes"] = list(table_sizes)
    return bundle


def convert_hf_ple_layers(
    weight_map,
    load,
    hf_layer_indices,
    checkpoint_ple_layers: list[int] | None,
    *,
    ngram_vocab_size_base: int,
    max_ngram_order: int,
    num_hash_heads: int,
):
    """Return an iterator over the canonical bundles of the selected HF layers.

    The selection is validated here; each layer is converted when the iterator reaches it.
    """
    hf_layer_indices = list(hf_layer_indices)
    ple_layer_indices = resolve_ple_layer_indices(
        hf_layer_indices, weight_map, checkpoint_ple_layers
    )
    # One incremental prime scan covers every PLE layer up to the last selected one
    # (order-major heads, layers chained).
    all_table_sizes = allocate_qwen_table_sizes(
        ngram_vocab_size_base,
        tuple(range(max(ple_layer_indices, default=-1) + 1)),
        max_ngram_order,
        num_hash_heads,
    )
    return (
        convert_hf_ple_layer(
            weight_map,
            load,
            hf_layer_index,
            ple_layer_index,
            table_sizes=all_table_sizes[ple_layer_index],
        )
        for hf_layer_index, ple_layer_index in zip(hf_layer_indices, ple_layer_indices)
    )


@torch.no_grad()
def load_bundle_into_engram(module, bundle: dict) -> None:
    """Copy a canonical bundle into an initialized Engram module (EP-local row slices)."""
    dense = []
    for name in _DENSE_KEY_MAP.values():
        owner, attribute = name.rsplit(".", 1)
        parameter = getattr(getattr(module, owner.split(".")[0]), attribute)
        source = bundle[name]
        if parameter.shape != source.shape:
            raise ValueError(f"{name}: module {tuple(parameter.shape)} vs HF {tuple(source.shape)}")
        dense.append((parameter, source))
    if len(module.embedding.tables) != len(bundle["tables"]):
        raise ValueError(
            f"Table count mismatch: module {len(module.embedding.tables)} vs "
            f"bundle {len(bundle['tables'])}."
        )
    for table, source in zip(module.embedding.tables, bundle["tables"]):
        expected = (table.global_num_embeddings, table.embedding_dim)
        if source.shape != expected:
            raise ValueError(
                f"Table shape mismatch: module {expected} vs HF {tuple(source.shape)}."
            )
    for parameter, source in dense:
        parameter.copy_(source)
    for table, source in zip(module.embedding.tables, bundle["tables"]):
        table.load_rows(0, source[table.row_start : table.row_end])


def main() -> None:
    """Convert the PLE weights of the selected HF layers into one bundle file per layer."""
    parser = argparse.ArgumentParser(description=__doc__)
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
    parser.add_argument("--ngram-vocab-size-base", type=int, default=20_000_000)
    parser.add_argument("--max-ngram-order", type=int, default=3)
    parser.add_argument("--num-hash-heads", type=int, default=8)
    args = parser.parse_args()

    weight_map, load = _open_hf_state(args.hf_checkpoint)
    bundles = convert_hf_ple_layers(
        weight_map,
        load,
        args.hf_layer_indices,
        read_hf_ple_layers(args.hf_checkpoint),
        ngram_vocab_size_base=args.ngram_vocab_size_base,
        max_ngram_order=args.max_ngram_order,
        num_hash_heads=args.num_hash_heads,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    for bundle in bundles:
        ple_layer_index, hf_layer_index = bundle["ple_layer_index"], bundle["hf_layer_index"]
        destination = args.output / f"ple_layer_{ple_layer_index}_hf{hf_layer_index}.pt"
        torch.save(bundle, destination)
        rows = sum(bundle["table_sizes"])
        print(
            f"Wrote {destination} ({len(bundle['table_sizes'])} hash-head tables, rows={rows}, "
            f"dense keys={len(_DENSE_KEY_MAP)})"
        )
        del bundle  # Release this layer's tables before requesting the next bundle.


if __name__ == "__main__":
    main()
