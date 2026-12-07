# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Strict metadata-only conversion plan for the MAGI-2 Preview DiT.

The format follows https://huggingface.co/sand-ai/MAGI-2-preview and the
architecture/checkpoint contract at https://github.com/SandAI-org/MAGI-2-preview,
revision f68a0f9bbccbea56e0177a9bd912abc3b18ffe61. This is an independent
implementation; weights and the official configuration JSON are supplied separately.
"""

from __future__ import annotations

import hashlib
import json
import math
import struct
from pathlib import Path
from typing import Any

REFERENCE_REVISION = "f68a0f9bbccbea56e0177a9bd912abc3b18ffe61"
INSPECTED_WEIGHT_REVISION = "2dea51b64db47ee5b4402d36fd90829a0c58913b"
DTYPE_BYTES = {"F32": 4, "BF16": 2}
ROPE_KEY = "pre_adapter.rope.bands"


def _read_json(raw: bytes) -> Any:
    """Reject duplicate keys, including inside architecture dictionaries."""

    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError(f"Duplicate JSON key: {key}")
            result[key] = value
        return result

    return json.loads(raw, object_pairs_hook=pairs)


def _positive(config, key):
    value = config[key]
    if type(value) is not int or value <= 0:
        raise ValueError(f"{key} must be a positive integer")
    return value


def _require(config, key, expected):
    if config.get(key) != expected:
        raise ValueError(f"Unsupported {key}: {config.get(key)!r}; expected {expected!r}")


def read_architecture(config_path: str | Path) -> dict[str, Any]:
    """Resolve the supported MAGI-2 Preview architecture without loading code or models."""
    raw = Path(config_path).read_bytes()
    document = _read_json(raw)
    source = document.get("arch_config")
    if not isinstance(source, dict):
        raise ValueError(f"Expected official arch_config in {config_path}")
    allowed = {
        "num_layers",
        "hidden_size",
        "head_dim",
        "num_query_groups",
        "video_in_channels",
        "audio_in_channels",
        "text_in_channels",
        "params_dtype",
        "mm_layers",
        "activation_type",
        "layer_activation_types",
        "num_heads_q",
        "num_heads_kv",
        "intermediate_factor",
        "attn_softcap",
        "attn_gating",
        "attn_sinks",
        "mhc_config",
        "moe_config",
    }
    unknown = set(source) - allowed
    if unknown:
        raise ValueError(f"Unsupported architecture fields: {sorted(unknown)}")
    required = allowed - {"layer_activation_types", "num_heads_q", "num_heads_kv"}
    missing = required - set(source)
    if missing:
        raise ValueError(f"Missing architecture fields: {sorted(missing)}")
    for key in (
        "num_layers",
        "hidden_size",
        "head_dim",
        "num_query_groups",
        "video_in_channels",
        "audio_in_channels",
        "text_in_channels",
    ):
        _positive(source, key)
    layers, width, head = source["num_layers"], source["hidden_size"], source["head_dim"]
    if layers < 5 or width % head or head % 8:
        raise ValueError(
            "Require at least five layers, hidden/head divisibility and head_dim % 8 == 0"
        )
    heads = width // head
    if heads % source["num_query_groups"]:
        raise ValueError("Query heads must be divisible by query groups")
    if source.get("num_heads_q", 0) not in (0, heads):
        raise ValueError("num_heads_q conflicts with hidden_size/head_dim")
    if source.get("num_heads_kv", 0) not in (0, source["num_query_groups"]):
        raise ValueError("num_heads_kv conflicts with num_query_groups")
    _require(source, "params_dtype", "bfloat16")
    _require(source, "activation_type", "swiglu7")
    if source.get("layer_activation_types", {}):
        raise ValueError("Per-layer activation overrides are unsupported")
    _require(source, "mm_layers", [0, 1, layers - 2, layers - 1])
    _require(source, "intermediate_factor", 4)
    _require(source, "attn_softcap", -1.0)
    _require(source, "attn_gating", {"enable": True})
    _require(source, "attn_sinks", {"enable": True, "sink_token_num": 1})
    _require(source, "mhc_config", {"enable": True, "num_stream": 4, "alpha_init": 0.01})
    moe = source.get("moe_config", {})
    expected_keys = {
        "num_experts",
        "top_k",
        "score_func",
        "route_norm",
        "route_scale",
        "moe_layers",
        "expert_intermediate_size",
        "shared_expert_intermediate_size",
        "modality_specific_expert_intermediate_size",
        "num_heads",
    }
    if set(moe) - expected_keys - {"split_merge_intermediate_size"} or expected_keys - set(moe):
        raise ValueError("Incomplete or unsupported MoE architecture")
    for key in (
        "num_experts",
        "top_k",
        "expert_intermediate_size",
        "shared_expert_intermediate_size",
        "modality_specific_expert_intermediate_size",
        "num_heads",
    ):
        _positive(moe, key)
    if width % moe["num_heads"] or moe["top_k"] > moe["num_experts"]:
        raise ValueError("Invalid MoE head partition or top-k")
    _require(moe, "num_heads", 12)
    for name in ("shared_expert_intermediate_size", "modality_specific_expert_intermediate_size"):
        _require(moe, name, moe["expert_intermediate_size"])
    _require(moe, "score_func", "sigmoid")
    _require(moe, "route_norm", True)
    _require(moe, "route_scale", 4.9)
    _require(moe, "moe_layers", list(range(2, layers - 2)))
    if moe.get("split_merge_intermediate_size") not in (None, width):
        raise ValueError("Nonidentity MoE split/merge width is unsupported")
    architecture = dict(source)
    architecture.update(
        num_attention_heads=heads,
        norm_epsilon=1e-6,
        rope_theta=10000.0,
        ffn_hidden_size=int(width * 4 * 2 / 3) // 128 * 128,
    )
    if architecture["ffn_hidden_size"] < 1:
        raise ValueError("FFN width rounded to zero")
    return {
        "variant": "preview",
        "architecture": architecture,
        "config_path": str(Path(config_path).resolve()),
        "config_sha256": hashlib.sha256(raw).hexdigest(),
        "reference_revision": REFERENCE_REVISION,
    }


def source_tensor_specs(architecture: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Derive the complete released keyspace, shapes and storage precision."""
    c = architecture
    h, d, q, kv = c["hidden_size"], c["head_dim"], c["num_attention_heads"], c["num_query_groups"]
    f = c["ffn_hidden_size"]
    streams = 4
    adapter = h * streams
    specs = {}

    def add(key, shape, dtype="F32", kind="parameter"):
        if key in specs:
            raise ValueError(f"Duplicate planned key {key}")
        specs[key] = {"shape": list(shape), "dtype": dtype, "kind": kind}

    for name in ("video", "audio", "text"):
        channels = c[f"{name}_in_channels"]
        add(f"pre_adapter.{name}_embedder.weight", (adapter, channels))
        add(f"pre_adapter.{name}_embedder.bias", (adapter,))
    for name in ("video", "audio"):
        add(f"post_adapter.final_norm_{name}.weight", (adapter,))
        add(f"post_adapter.final_linear_{name}.weight", (c[f"{name}_in_channels"], adapter))
    add(ROPE_KEY, (d // 8,), kind="derived")
    for layer in range(c["num_layers"]):
        p = f"block.layers.{layer}."
        groups = 3 if layer in c["mm_layers"] else 1
        add(p + "attention.pre_norm.weight", (groups * h,))
        add(p + "attention.q_norm.weight", (groups * d,))
        add(p + "attention.k_norm.weight", (groups * d,))
        add(p + "attention.linear_qkv.weight", (groups * (q + 2 * kv) * d, h), "BF16")
        add(p + "attention.linear_g.weight", (groups * q, h), "BF16")
        add(p + "attention.linear_proj.weight", (groups * h, q * d), "BF16")
        add(p + "attention.sinks", (1, q))
        for part in ("attn", "mlp"):
            for stage in ("pre", "post", "res"):
                add(p + f"mhc_alpha_{stage}_{part}", (1,))
                shape = (streams, streams) if stage == "res" else (streams,)
                add(p + f"mhc_bias_{stage}_{part}", shape)
            add(p + f"mhc_phi_fused_{part}", (streams * h, 2 * streams + streams * streams))
        add(p + "mhc_norm.weight", (groups * streams * h,))
        if layer in c["moe_config"]["moe_layers"]:
            moe = c["moe_config"]
            e, mh = moe["num_experts"], moe["num_heads"]
            dh, ef = h // mh, moe["expert_intermediate_size"]
            add(p + "mlp.pre_norm.weight", (3 * h,))
            for name in ("split_linear", "merge_linear"):
                add(p + f"mlp.{name}.weight", (h, h), "BF16")
            for name, size, count in (
                ("shared_expert", moe["shared_expert_intermediate_size"], 1),
                (
                    "modality_specific_shared_expert",
                    moe["modality_specific_expert_intermediate_size"],
                    3,
                ),
            ):
                add(p + f"mlp.{name}_fc1.weight", (count * 2 * size, h), "BF16")
                add(p + f"mlp.{name}_fc2.weight", (count * h, size), "BF16")
            add(p + "mlp.moe_mlp.gate", (mh * e, dh))
            add(p + "mlp.moe_mlp.W_gate", (mh * e, dh, ef), "BF16")
            add(p + "mlp.moe_mlp.W_up", (mh * e, dh, ef), "BF16")
            add(p + "mlp.moe_mlp.W_down", (mh * e, ef, dh), "BF16")
            for name in ("expert_bias", "expert_bias_ema"):
                add(p + f"mlp.moe_mlp.router.{name}", (mh * e,), kind="buffer")
        else:
            add(p + "mlp.pre_norm.weight", (groups * h,))
            add(p + "mlp.up_gate_proj.weight", (groups * 2 * f, h), "BF16")
            add(p + "mlp.down_proj.weight", (groups * h, f), "BF16")
    return specs


def read_headers(source: str | Path) -> dict[str, Any]:
    """Read only local headers; reject unsafe/incomplete shard indexes."""
    root = Path(source).resolve()
    index_raw = (root / "model.safetensors.index.json").read_bytes()
    index = _read_json(index_raw)
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        raise ValueError("Official safetensors index must contain a nonempty weight_map")
    if any(not isinstance(v, str) for v in weight_map.values()):
        raise ValueError("All shard paths must be strings")
    tensors, shards = {}, {}
    for name in sorted(set(weight_map.values())):
        if Path(name).name != name:
            raise ValueError(f"Unsupported shard path: {name!r}")
        path = root / name
        if path.resolve().parent != root:
            raise ValueError(f"Shard points outside checkpoint: {name}")
        with path.open("rb") as handle:
            prefix = handle.read(8)
            if len(prefix) != 8:
                raise ValueError(f"Truncated safetensors prefix: {name}")
            length = struct.unpack("<Q", prefix)[0]
            if length < 2 or length > 64 * 1024 * 1024:
                raise ValueError(f"Invalid safetensors header size: {name}")
            raw = handle.read(length)
        header = _read_json(raw)
        spans = []
        for key, info in header.items():
            if key == "__metadata__":
                continue
            shape, dtype, offsets = info["shape"], info["dtype"], info["data_offsets"]
            if (
                dtype not in DTYPE_BYTES
                or not isinstance(shape, list)
                or not shape
                or any(type(n) is not int or n < 1 for n in shape)
            ):
                raise ValueError(f"Unsupported tensor metadata: {key}")
            nbytes = math.prod(shape) * DTYPE_BYTES[dtype]
            if (
                not isinstance(offsets, list)
                or len(offsets) != 2
                or any(type(n) is not int for n in offsets)
                or offsets[0] < 0
                or offsets[1] - offsets[0] != nbytes
            ):
                raise ValueError(f"Invalid tensor storage span: {key}")
            if key in tensors:
                raise ValueError(f"Duplicate tensor: {key}")
            spans.append(tuple(offsets))
            tensors[key] = {"shape": shape, "dtype": dtype, "shard": name, "nbytes": nbytes}
        spans.sort()
        if not spans or spans[0][0] != 0 or any(a[1] != b[0] for a, b in zip(spans, spans[1:])):
            raise ValueError(f"Noncontiguous safetensors storage: {name}")
        size = path.stat().st_size
        if size != 8 + length + spans[-1][1]:
            raise ValueError(f"Safetensors payload length mismatch: {name}")
        shards[name] = {
            "size_bytes": size,
            "header_sha256": hashlib.sha256(prefix + raw).hexdigest(),
        }
    if weight_map != {key: value["shard"] for key, value in tensors.items()}:
        raise ValueError("Index/header key or shard coverage mismatch")
    total = sum(info["nbytes"] for info in tensors.values())
    if index.get("metadata", {}).get("total_size") != total:
        raise ValueError("Index total_size disagrees with tensor headers")
    return {
        "root": str(root),
        "index_sha256": hashlib.sha256(index_raw).hexdigest(),
        "shards": shards,
        "tensors": tensors,
        "tensor_bytes": total,
    }


def build_conversion_plan(source, config, router_bias_source="ema"):
    """Validate source coverage and define every native model-state mapping."""
    if router_bias_source not in {"ema", "main"}:
        raise ValueError("router_bias_source must be ema or main")
    plan = read_architecture(config)
    expected = source_tensor_specs(plan["architecture"])
    manifest = read_headers(source)
    actual = manifest["tensors"]
    if set(expected) != set(actual):
        raise ValueError(
            f"Source coverage mismatch: missing={sorted(set(expected) - set(actual))}, "
            f"unexpected={sorted(set(actual) - set(expected))}"
        )
    mapping = {}
    for key, spec in expected.items():
        if any(actual[key][field] != spec[field] for field in ("shape", "dtype")):
            raise ValueError(
                f"Source shape/dtype mismatch for {key}: expected {spec}, got {actual[key]}"
            )
        if key == ROPE_KEY:
            continue
        target, source_key, transform = key, key, "identity"
        shape = spec["shape"]
        if key.endswith(".attention.sinks"):
            target = key.removesuffix("sinks") + "core_attention.softmax_offset"
            shape = [shape[1]]
            transform = "squeeze_sink"
        elif key.rsplit(".", 1)[-1] in {"W_gate", "W_up", "W_down"}:
            # Separate native FSDP projection units; source payload/layout is unchanged.
            prefix, projection = key.rsplit(".", 1)
            target = (
                prefix
                + "."
                + {
                    "W_gate": "gate_proj.weight",
                    "W_up": "up_proj.weight",
                    "W_down": "down_proj.weight",
                }[projection]
            )
        elif key.endswith(".router.expert_bias") and router_bias_source == "ema":
            source_key = key + "_ema"
            transform = "ema_router_bias"
        if target in mapping:
            raise ValueError(f"Duplicate native target key: {target}")
        mapping[target] = {**spec, "shape": shape, "source_key": source_key, "transform": transform}
    plan.update(
        kind="megatron.magi2.fsdp_dtensor",
        version=2,
        native_parameter_layout="expert_projection_units_v2",
        source=manifest,
        mapping=mapping,
        router_bias_source=router_bias_source,
        omitted_derived_tensors=[ROPE_KEY],
        parameter_count=sum(
            math.prod(x["shape"]) for x in mapping.values() if x["kind"] == "parameter"
        ),
        buffer_count=sum(x["kind"] == "buffer" for x in mapping.values()),
        inspected_weight_revision=INSPECTED_WEIGHT_REVISION,
        source_revision=None,
        payload_verified=False,
        native_model_execution_verified=False,
    )
    return plan
