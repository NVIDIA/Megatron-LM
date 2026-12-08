# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Verify a distributed BF16 Ergo export using safetensors headers and tokenizer assets."""

import argparse
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

from safetensors import safe_open


def indexed_headers(directory):
    """Read the index and the declared shapes and dtypes, without reading tensor data."""
    index = json.loads((directory / "model.safetensors.index.json").read_text())
    by_file = defaultdict(set)
    for name, filename in index["weight_map"].items():
        if Path(filename).name != filename:
            raise ValueError(f"Invalid shard filename in {directory}: {filename}")
        by_file[filename].add(name)
    if not by_file or set(by_file) != {path.name for path in directory.glob("*.safetensors")}:
        raise ValueError(f"Shard filenames disagree with the index in {directory}")
    headers = {}
    for filename, names in by_file.items():
        with safe_open(directory / filename, framework="np") as shard:
            if set(shard.keys()) != names:
                raise ValueError(f"The index and {filename} disagree on tensor names")
            for name in names:
                tensor = shard.get_slice(name)
                headers[name] = (tuple(tensor.get_shape()), tensor.get_dtype())
    return headers, len(by_file), index["metadata"]["total_size"]


def verify(release: Path, exported: Path) -> dict:
    """Require a complete, unquantized export of the release shape and vocabulary."""
    source, _, _ = indexed_headers(release)
    actual, num_files, indexed_size = indexed_headers(exported)
    expected = {}
    projections = (
        ".wqkv.weight",
        ".wo.weight",
        ".up.weight",
        ".down.weight",
        ".shared_up_proj",
        ".shared_down_proj",
        ".up_proj",
        ".down_proj",
    )
    for name, (shape, _) in source.items():
        if name.endswith((".up_proj_scale", ".down_proj_scale")):
            if name.removesuffix("_scale") not in source:
                raise ValueError(f"Orphan MXFP4 exponent tensor: {name}")
            continue
        if name.endswith((".feed_forward.up_proj", ".feed_forward.down_proj")):
            # E2M1 stores [expert, out, packed in]. The raw BF16 release stores
            # [expert, in, out]; there are 32 input values per E8M0 exponent.
            (experts, rows, blocks), _ = source[name + "_scale"]
            if shape not in ((experts, rows, blocks * 16), (experts, rows, blocks, 16)):
                raise ValueError(f"Invalid MXFP4 geometry for {name}: {shape}")
            shape = (experts, blocks * 32, rows)
        dtype = "BF16" if name == "output.weight" or name.endswith(projections) else "F32"
        expected[name] = (shape, dtype)
    if set(actual) != set(expected):
        raise ValueError(
            f"HF export has missing={set(expected)-set(actual)}, extra={set(actual)-set(expected)}"
        )
    total = 0
    for name, (shape, dtype) in actual.items():
        if (shape, dtype) != expected[name]:
            raise ValueError(f"{name}: got {(shape, dtype)}, expected {expected[name]}")
        total += math.prod(shape) * (2 if dtype == "BF16" else 4)
    if total != indexed_size:
        raise ValueError(
            f"Index declares {indexed_size} tensor bytes, shard headers declare {total}"
        )
    raw_config = json.loads((release / "config.json").read_text())
    config = json.loads((exported / "config.json").read_text())
    if (
        "quantization_config" in config
        or config.get("dtype", config.get("torch_dtype")) != "bfloat16"
    ):
        raise ValueError("Export config must describe unquantized BF16 weights")
    for key in (
        "architectures",
        "model_type",
        "num_hidden_layers",
        "hidden_size",
        "vocab_size",
        "max_position_embeddings",
    ):
        if raw_config[key] != config[key]:
            raise ValueError(f"Export config changes {key}")
    assets = {}
    for filename in (
        "tokenizer.json",
        "tokenizer.model",
        "tokenizer_config.json",
        "chat_template.jinja",
    ):
        with (release / filename).open("rb") as original, (exported / filename).open("rb") as copy:
            digest = hashlib.file_digest(original, "sha256").hexdigest()
            if digest != hashlib.file_digest(copy, "sha256").hexdigest():
                raise ValueError(f"Export changes {filename}")
            assets[filename] = digest
    generation = json.loads((exported / "generation_config.json").read_text())
    for key, value in json.loads((release / "generation_config.json").read_text()).items():
        if key == "transformers_version":
            continue
        # GenerationConfig.save_pretrained omits its default temperature.
        if generation.get(key, 1.0 if key == "temperature" else None) != value:
            raise ValueError(f"Export changes generation setting {key}")
    return {
        "shards": num_files,
        "tensors": len(actual),
        "tensor_bytes": total,
        "tokenizer_sha256": assets,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path)
    parser.add_argument("exported", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.release, args.exported), sort_keys=True, indent=2))
