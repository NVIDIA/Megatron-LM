# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Verify a distributed BF16 Ergo export using safetensors headers and tokenizer assets."""

import argparse
import hashlib
import json
import math
import shutil
from collections import defaultdict
from pathlib import Path

from safetensors import safe_open

PREFLIGHT_MODES = ("checkpoint-and-export", "checkpoint-then-export", "export")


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


def export_layout(source):
    """Return the tensor shapes and dtypes in the unquantized Ergo checkpoint."""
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
    return expected


def export_tensor_bytes(layout):
    return sum(math.prod(shape) * (2 if dtype == "BF16" else 4) for shape, dtype in layout.values())


def preflight(release: Path, run_dir: Path, mode: str) -> dict:
    """Check available bytes for the tensor payloads written during the final job."""
    if mode not in PREFLIGHT_MODES:
        raise ValueError(f"Unknown scratch preflight mode: {mode}")
    source, _, _ = indexed_headers(release)
    layout = export_layout(source)
    hf_bytes = export_tensor_bytes(layout)
    # MFSDPv2 writes FP32 main weights and two FP32 Adam moments per trainable
    # parameter. The router bias is a persistent FP32 buffer with no moments.
    checkpoint_bytes = sum(
        math.prod(shape) * (4 if name.endswith(".feed_forward.router_bias") else 12)
        for name, (shape, _) in layout.items()
    )
    required = {
        "checkpoint-and-export": checkpoint_bytes + hf_bytes,
        # The native checkpoint is removed after replay, before the HF save.
        "checkpoint-then-export": max(checkpoint_bytes, hf_bytes),
        "export": hf_bytes,
    }[mode]
    available = shutil.disk_usage(run_dir).free
    if available < required:
        raise ValueError(
            f"Insufficient scratch space in {run_dir}: {mode} needs {required} tensor bytes, "
            f"but {available} bytes are available."
        )
    return {
        "mode": mode,
        "run_directory": str(run_dir),
        "available_bytes": available,
        "required_free_bytes": required,
        "checkpoint_tensor_bytes": checkpoint_bytes,
        "export_tensor_bytes": hf_bytes,
    }


def verify(release: Path, exported: Path) -> dict:
    """Require a complete, unquantized export of the release shape and vocabulary."""
    source, _, _ = indexed_headers(release)
    actual, num_files, indexed_size = indexed_headers(exported)
    expected = export_layout(source)
    if set(actual) != set(expected):
        raise ValueError(
            f"HF export has missing={set(expected)-set(actual)}, extra={set(actual)-set(expected)}"
        )
    for name, (shape, dtype) in actual.items():
        if (shape, dtype) != expected[name]:
            raise ValueError(f"{name}: got {(shape, dtype)}, expected {expected[name]}")
    total = export_tensor_bytes(actual)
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
    parser.add_argument(
        "destination", type=Path, help="Exported checkpoint or preflight run directory"
    )
    parser.add_argument("--preflight", choices=PREFLIGHT_MODES)
    args = parser.parse_args()
    if args.preflight:
        report = preflight(args.release, args.destination, args.preflight)
    else:
        report = verify(args.release, args.destination)
    print(json.dumps(report, sort_keys=True, indent=2))
