# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Strict, import-light checkpoint planning for the MiniMax H3 DiT.

The supported source is the mixed-precision Diffusers transformer component.
Its parameter names and layouts match the native H3 implementation exactly.

Source format: https://huggingface.co/MiniMaxAI/MiniMax-H3-diffusers
Optional original release: https://huggingface.co/MiniMaxAI/MiniMax-H3
Checkpoint files are supplied separately under the source model license.
"""

from __future__ import annotations

import hashlib
import json
import math
import struct
from pathlib import Path
from typing import Any

ARCHITECTURE_FIELDS = (
    "num_attention_heads",
    "attention_head_dim",
    "hidden_size",
    "num_layers",
    "num_refiner_layers",
    "ffn_dim",
    "in_channels",
    "audio_in_channels",
    "patch_size",
    "text_dim",
    "freq_dim",
    "time_embed_hidden_dim",
    "time_embed_dim",
    "rope_freq_dim",
    "rope_theta",
    "norm_eps",
    "qk_norm_eps",
    "final_norm_eps",
)
FP32_PREFIXES = ("proj_in.", "audio_proj_in.", "time_embedder.", "proj_out.", "audio_proj_out.")
ORIGINAL_CONFIG_FIELDS = {
    "num_refiner_layers": "token_refiner_num_layers",
    "ffn_dim": "ffn_hidden_size",
    "in_channels": "latents_dim",
    "audio_in_channels": "audio_latents_dim",
    "freq_dim": "timestep_input_dim",
    "time_embed_hidden_dim": "time_embed_hidden_size",
    "rope_freq_dim": "rope_inv_freq_len",
}


def sha256_bytes(data: bytes) -> str:
    """Return a hexadecimal SHA256 digest of the supplied metadata bytes."""
    return hashlib.sha256(data).hexdigest()


def read_safetensors_headers(root: str | Path) -> dict[str, Any]:
    """Read metadata only, checking index coverage, offsets and shard paths."""
    root = Path(root).resolve()
    indexes = [
        root / n
        for n in ("diffusion_pytorch_model.safetensors.index.json", "model.safetensors.index.json")
        if (root / n).is_file()
    ]
    if len(indexes) > 1:
        raise ValueError("Ambiguous checkpoint: multiple safetensors indexes")
    weight_map = None
    index_sha = None
    if indexes:
        raw = indexes[0].read_bytes()
        index_sha = sha256_bytes(raw)
        weight_map = json.loads(raw).get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError("Safetensors index has no weight_map")
        names = sorted(set(weight_map.values()))
    else:
        names = [p.name for p in root.glob("*.safetensors")]
        if len(names) != 1:
            raise ValueError("Expected one safetensors file or an explicit shard index")
    tensors, shards = {}, {}
    dtype_sizes = {"BF16": 2, "F32": 4}
    for name in names:
        if not isinstance(name, str) or Path(name).name != name:
            raise ValueError(f"Unsafe or unsupported shard path: {name!r}")
        path = root / name
        if path.resolve().parent != root:
            raise ValueError(f"Shard points outside checkpoint: {name}")
        with path.open("rb") as handle:
            prefix = handle.read(8)
            if len(prefix) != 8:
                raise ValueError(f"Truncated safetensors prefix: {name}")
            length = struct.unpack("<Q", prefix)[0]
            if length > 64 * 1024 * 1024:
                raise ValueError(f"Unreasonable safetensors header size: {name}")
            raw = handle.read(length)
        header = json.loads(raw)
        file_size = path.stat().st_size
        spans = []
        for key, info in header.items():
            if key == "__metadata__":
                continue
            shape, dtype, offsets = info["shape"], info["dtype"], info["data_offsets"]
            if (
                dtype not in dtype_sizes
                or not shape
                or any(type(n) is not int or n < 1 for n in shape)
            ):
                raise ValueError(f"Unsupported tensor metadata: {key}: {info}")
            size = math.prod(shape) * dtype_sizes[dtype]
            if len(offsets) != 2 or offsets[0] < 0 or offsets[1] - offsets[0] != size:
                raise ValueError(f"Invalid storage offsets: {key}")
            if 8 + length + offsets[1] > file_size or key in tensors:
                raise ValueError(f"Truncated or duplicate tensor: {key}")
            spans.append((offsets[0], offsets[1]))
            tensors[key] = {"shape": shape, "dtype": dtype, "shard": name, "nbytes": size}
        spans.sort()
        if not spans or spans[0][0] != 0 or any(a[1] != b[0] for a, b in zip(spans, spans[1:])):
            raise ValueError(f"Non-contiguous safetensors storage: {name}")
        if 8 + length + spans[-1][1] != file_size:
            raise ValueError(f"Safetensors file length disagrees with header: {name}")
        shards[name] = {"header_sha256": sha256_bytes(prefix + raw), "size_bytes": file_size}
    actual = {key: info["shard"] for key, info in tensors.items()}
    if weight_map is not None and weight_map != actual:
        raise ValueError("Index and actual safetensors keys/shards disagree")
    return {"root": str(root), "index_sha256": index_sha, "shards": shards, "tensors": tensors}


def parameter_shapes(config: dict[str, Any]) -> dict[str, list[int]]:
    """Derive every learned parameter shape from H3 architecture dimensions."""
    missing = set(ARCHITECTURE_FIELDS) - set(config)
    unexpected = set(config) - set(ARCHITECTURE_FIELDS) - {"_class_name", "_diffusers_version"}
    if missing or unexpected:
        raise ValueError(
            f"Architecture fields missing={sorted(missing)}, unexpected={sorted(unexpected)}"
        )
    if config.get("_class_name") != "MiniMaxH3Transformer3DModel":
        raise ValueError("Source must be a Diffusers MiniMaxH3Transformer3DModel transformer")
    for key in ARCHITECTURE_FIELDS:
        value = config[key]
        if key == "patch_size":
            if (
                not isinstance(value, (list, tuple))
                or len(value) != 3
                or any(type(n) is not int or n < 1 for n in value)
            ):
                raise ValueError("patch_size must contain three positive integers")
        elif key in ("rope_theta", "norm_eps", "qk_norm_eps", "final_norm_eps"):
            if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"Invalid architecture field {key}")
        elif type(value) is not int or value < (0 if key == "num_refiner_layers" else 1):
            raise ValueError(f"Invalid architecture field {key}")
    if config["freq_dim"] % 2 or 6 * config["rope_freq_dim"] > config["attention_head_dim"]:
        raise ValueError("Invalid timestep or rotary dimension")
    h, a, f = (
        config["hidden_size"],
        config["num_attention_heads"] * config["attention_head_dim"],
        config["ffn_dim"],
    )
    d, t, th = (
        config["attention_head_dim"],
        config["time_embed_dim"],
        config["time_embed_hidden_dim"],
    )
    p = config["in_channels"] * math.prod(config["patch_size"])
    shapes = {}

    def linear(name, out_features, in_features, bias=False):
        shapes[name + ".weight"] = [out_features, in_features]
        if bias:
            shapes[name + ".bias"] = [out_features]

    linear("proj_in", h, p, True)
    linear("audio_proj_in", h, config["audio_in_channels"], True)
    linear("context_embedder", h, config["text_dim"], True)
    linear("time_embedder.linear_1", th, config["freq_dim"], True)
    linear("time_embedder.linear_2", t, th, True)
    linear("proj_out", p, h, True)
    linear("audio_proj_out", config["audio_in_channels"], h, True)
    linear("norm_out.linear", 2 * h, t, True)
    shapes["norm_out.norm.weight"] = [h]
    shapes["token_refiner.final_norm.weight"] = [h]
    for prefix, count, modulated in (
        ("transformer_blocks", config["num_layers"], True),
        ("token_refiner.refiner_blocks", config["num_refiner_layers"], False),
    ):
        for i in range(count):
            block = f"{prefix}.{i}"
            for name in ("norm1", "norm2"):
                shapes[f"{block}.{name}.weight"] = [h]
            for name in ("to_q", "to_k", "to_v"):
                linear(f"{block}.attn.{name}", a, h)
            for name in ("norm_q", "norm_k"):
                shapes[f"{block}.attn.{name}.weight"] = [d]
            linear(f"{block}.attn.to_out.0", h, a)
            linear(f"{block}.ff.net.0.proj", 2 * f, h)
            linear(f"{block}.ff.net.2", h, f)
            if modulated:
                linear(f"{block}.adaln_proj.linear", 18 * h, t, True)
    return shapes


def original_mapping(key: str) -> tuple[str, str]:
    """Map a Diffusers key to the official raw checkpoint key and row transform."""
    replacements = (
        ("token_refiner.refiner_blocks.", "token_refiner.blocks."),
        ("transformer_blocks.", "blocks."),
        ("time_embedder.linear_1.", "time_embedder.proj_in."),
        ("time_embedder.linear_2.", "time_embedder.proj_out."),
        ("audio_proj_in.", "audio_patch_proj."),
        ("proj_in.", "video_patch_proj."),
        ("context_embedder.", "condition_proj."),
        ("norm_out.norm.", "final_layer.norm."),
        ("norm_out.linear.", "final_layer.adaln_proj.linear."),
        ("audio_proj_out.", "final_layer.audio_out."),
        ("proj_out.", "final_layer.video_out."),
    )
    original = key
    # Prefix replacement is single-shot; otherwise timestep proj_in could be renamed twice.
    for source, target in replacements:
        if original.startswith(source):
            original = target + original[len(source) :]
            break
    for source, target in (
        (".attn.norm_q.", ".attn.q_norm."),
        (".attn.norm_k.", ".attn.k_norm."),
        (".attn.to_out.0.", ".attn.out_proj."),
        (".ff.net.2.", ".mlp.fc2."),
    ):
        original = original.replace(source, target)
    for i, name in enumerate(("to_q", "to_k", "to_v")):
        suffix = f".attn.{name}.weight"
        if original.endswith(suffix):
            return (original[: -len(suffix)] + ".attn.qkv_proj.weight", f"qkv_head_interleave_{i}")
    if original.endswith(".ff.net.0.proj.weight"):
        return (
            original.replace(".ff.net.0.proj.weight", ".mlp.fc1.weight"),
            "swap_gate_value_halves",
        )
    return original, "identity"


def downloaded_revision(root: Path, names: list[str]) -> str | None:
    """Read local HF download metadata, without claiming unverified payload hashes."""
    revisions = set()
    for parent in list(root.parents)[:3]:
        cache = parent / ".cache/huggingface/download"
        if not cache.is_dir():
            continue
        relative = root.relative_to(parent)
        for name in names:
            metadata = cache / relative / (name + ".metadata")
            if metadata.is_file():
                revisions.add(metadata.read_text().splitlines()[0])
    if len(revisions) > 1:
        raise ValueError(f"Mixed downloaded source revisions: {sorted(revisions)}")
    return next(iter(revisions), None)


def build_h3_plan(source: str | Path, upstream: str | Path | None = None) -> dict[str, Any]:
    """Validate complete config/header coverage; tensor payloads are never read."""
    source = Path(source).resolve()
    raw = (source / "config.json").read_bytes()
    config = json.loads(raw)
    expected = parameter_shapes(config)
    manifest = read_safetensors_headers(source)
    actual = manifest["tensors"]
    if set(expected) != set(actual):
        raise ValueError(
            f"Parameter coverage mismatch: missing={sorted(set(expected)-set(actual))}, "
            f"unexpected={sorted(set(actual)-set(expected))}"
        )
    for key, shape in expected.items():
        dtype = "F32" if key.startswith(FP32_PREFIXES) else "BF16"
        if actual[key]["shape"] != shape or actual[key]["dtype"] != dtype:
            raise ValueError(
                f"Shape/dtype mismatch for {key}: expected {shape}/{dtype}, got {actual[key]}"
            )
    plan = {
        "kind": "megatron.minimax_h3.fsdp_dtensor",
        "version": 1,
        "config": config,
        "config_sha256": sha256_bytes(raw),
        "source": manifest,
        "mapping": {key: key for key in sorted(expected)},
        "parameter_count": sum(math.prod(shape) for shape in expected.values()),
        "tensor_bytes": sum(x["nbytes"] for x in actual.values()),
        "source_revision": downloaded_revision(source, ["config.json", *manifest["shards"]]),
    }
    if upstream is not None:
        upstream = Path(upstream).resolve()
        original_raw = (upstream / "config.json").read_bytes()
        original_config = json.loads(original_raw)
        if original_config.get("_class_name") != "MiniMaxH3DiTModel":
            raise ValueError("Upstream source must be the official MiniMaxH3DiTModel transformer")
        for key in ARCHITECTURE_FIELDS:
            source_name = ORIGINAL_CONFIG_FIELDS.get(key, key)
            value = original_config.get(source_name, 10000.0 if key == "rope_theta" else None)
            if value != config[key]:
                raise ValueError(
                    f"Upstream architecture mismatch for {key}: {value} != {config[key]}"
                )
        original = read_safetensors_headers(upstream)
        original_expected = {"rope.inv_freq": ([config["rope_freq_dim"]], "F32")}
        mapping = {}
        for key, info in actual.items():
            name, transform = original_mapping(key)
            shape = list(info["shape"])
            if transform.startswith("qkv_head_interleave_"):
                shape[0] *= 3
            original_expected[name] = (shape, info["dtype"])
            mapping[key] = {"source_key": name, "transform": transform}
        if set(original_expected) != set(original["tensors"]):
            raise ValueError("Official upstream checkpoint has missing or unexpected parameters")
        for key, (shape, dtype) in original_expected.items():
            info = original["tensors"][key]
            if info["shape"] != shape or info["dtype"] != dtype:
                raise ValueError(f"Upstream tensor metadata mismatch for {key}")
        plan["upstream"] = original
        plan["upstream_config_sha256"] = sha256_bytes(original_raw)
        plan["upstream_mapping"] = mapping
        plan["upstream_revision"] = downloaded_revision(
            upstream, ["config.json", *original["shards"]]
        )
        plan["upstream_payload_verified"] = False
    return plan
