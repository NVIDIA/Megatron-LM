# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Import DeepSeek V4.1 Engram weights into a per-layer, row-sharded training bundle.

Layer indices on the command line use the source's zero-based numbering. Convert once
on CPU; load_into_engram reads the table intervals owned by the target rank.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from contextlib import ExitStack, contextmanager
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from sympy import nextprime

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.engram.generate_tokenizer_map import build_layer_multipliers  # noqa: E402

_FORMAT = "megatron-deepseek-v41-engram-v1"


def _layouts(config):
    text = config.get("text_config", config)
    layers = text["engram_layer_ids"]
    totals = text["engram_num_embeddings"]
    orders = text["engram_max_ngram_size"] - 1
    heads = text["engram_n_heads"]
    if not layers or len(set(layers)) != len(layers) or any(i < 0 for i in layers):
        raise ValueError("Expected distinct, zero-based Engram layer indices")
    if len(totals) != len(layers) or min(orders, heads, text["engram_vocab_size"]) < 1:
        raise ValueError("Invalid Engram table configuration")
    # V4.1 uses one common lower bound and never reuses a prime across layers, orders or heads.
    prime = text["engram_vocab_size"] - 1
    result = {}
    for ordinal, (layer, total) in enumerate(zip(layers, totals)):
        head_sizes = []
        for _ in range(orders * heads):
            prime = int(nextprime(prime))
            head_sizes.append(prime)
        if sum(head_sizes) != total:
            raise ValueError(f"Layer {layer}: head sizes do not cover the configured {total} rows")
        result[layer] = dict(
            layer_index=layer,
            layer_ordinal=ordinal,
            head_sizes=head_sizes,
            head_dim=text["engram_head_dim"],
            num_streams=text["hc_mult"],
            hidden_size=text["hidden_size"],
            pad_id=text["engram_pad_token_id"],
            max_ngram_order=orders + 1,
            num_hash_heads=heads,
            compressed_vocab_size=text["engram_compressed_vocab_size"],
            epsilon=text["rms_norm_eps"],
        )
    return result


def _source_shapes(layout):
    hidden, streams = layout["hidden_size"], layout["num_streams"]
    heads, width = layout["head_sizes"], layout["head_dim"]
    return {
        "embed": (sum(heads), width),
        "wkv": ((streams + 1) * hidden, len(heads) * width),
        "q_weight": (streams, hidden),
        "k_weight": (streams, hidden),
    }


@contextmanager
def _hf_layer(checkpoint, layer, layout, quantization, index):
    """Select only this layer's tensors, retaining absolute fused-table row coordinates."""
    prefix = f"layers.{layer}.engram."
    with ExitStack() as stack:
        files = {}

        def get(suffix):
            key = prefix + suffix
            file = checkpoint / index[key]
            if file not in files:
                files[file] = stack.enter_context(safe_open(file, framework="pt", device="cpu"))
            return files[file].get_slice(key)

        weights, scales = {}, {}
        for name, shape in _source_shapes(layout).items():
            matrix = name in ("embed", "wkv")
            weight = get(name + ".weight" if matrix else name)
            if tuple(weight.get_shape()) != shape:
                raise ValueError(f"{prefix}{name}: expected {shape}, found {weight.get_shape()}")
            dtype = weight.get_dtype()
            if dtype == "F8_E4M3" and matrix:
                blocks = quantization.get("weight_block_size", ())
                if len(blocks) != 2 or min(blocks) < 1 or quantization.get("scale_fmt") != "ue8m0":
                    raise ValueError(
                        f"{prefix}{name}: expected FP8 weights with UE8M0 block scales"
                    )
                # Embeddings use an independent scale vector for each row. WKV scales span
                # a rectangular block and a converted chunk may start inside that block.
                row_block = 1 if name == "embed" else blocks[0]
                col_block = blocks[1]
                expected = tuple((n + b - 1) // b for n, b in zip(shape, (row_block, col_block)))
                scale = get(name + ".scale")
                if scale.get_dtype() != "F8_E8M0" or tuple(scale.get_shape()) != expected:
                    raise ValueError(f"{prefix}{name}.scale: expected UE8M0 {expected}")
                scales[name] = scale, row_block, col_block
            elif dtype not in ("F32", "BF16", "F16"):
                raise ValueError(f"{prefix}{name}: unsupported source dtype {dtype}")
            elif matrix and prefix + name + ".scale" in index:
                raise ValueError(f"{prefix}{name}: unexpected scale for {dtype} weights")
            weights[name] = weight

        def read_rows(name, start, stop):
            if name in ("q_weight", "k_weight"):
                return weights[name][:].reshape(-1)[start:stop]
            values = weights[name][start:stop]
            if name not in scales:
                return values
            scale, row_block, col_block = scales[name]
            first = start // row_block
            factors = scale[first : (stop - 1) // row_block + 1].float()
            if row_block > 1:
                indices = torch.arange(start, stop) // row_block - first
                factors = factors[indices]
            width = values.shape[1]
            if width % col_block == 0:
                result = values.float().reshape(len(values), -1, col_block) * factors.unsqueeze(-1)
                return result.reshape_as(values).bfloat16()
            return (
                values.float() * factors.repeat_interleave(col_block, dim=1)[:, :width]
            ).bfloat16()

        yield read_rows


def _parameters(layout):
    """Yield target key, source key, source row offset, number of rows and trailing shape."""
    offset = 0
    for i, count in enumerate(layout["head_sizes"]):
        yield f"embedding.tables.{i}.weight", "embed", offset, count, (layout["head_dim"],)
        offset += count
    shapes = _source_shapes(layout)
    rows, width = shapes["wkv"]
    yield "wkv.weight", "wkv", 0, rows, (width,)
    for name in ("q_weight", "k_weight"):
        yield name, name, 0, layout["num_streams"] * layout["hidden_size"], ()


def _chunks(count, tail, row_cap, begin=0, end=None):
    # Keep even the broad projection matrix bounded to 64 MiB of FP32 values per read.
    end = count if end is None else end
    stride = min(row_cap, max(1, (64 << 20) // (4 * (tail[0] if tail else 1))))
    if begin < end:
        for start in range(begin // stride * stride, end, stride):
            yield start, min(start + stride, count)


def convert(
    checkpoint, output, layer_indices, *, chunk_rows=262144, source_format="hf", config=None
):
    """Convert selected layers, publishing each complete layer directory atomically."""
    checkpoint, output = Path(checkpoint), Path(output)
    if chunk_rows <= 0 or len(set(layer_indices)) != len(layer_indices) or not layer_indices:
        raise ValueError("Select distinct layer indices and a positive chunk size")
    config_path = Path(config) if config else checkpoint / "config.json"
    config_data = json.loads(config_path.read_text())
    layouts = _layouts(config_data)
    if any(i not in layouts for i in layer_indices):
        raise ValueError(f"Selected layer is missing from configured Engram layers {list(layouts)}")
    if source_format == "hf":
        index = json.loads((checkpoint / "model.safetensors.index.json").read_text())["weight_map"]
    elif source_format == "torch-dist":
        from tools.engram.deepseek_v41_dcp import open_dcp_layer
    else:
        raise ValueError(f"Unknown source format {source_format}")

    output.mkdir(parents=True, exist_ok=True)
    for layer in layer_indices:
        if (output / f"layer_{layer}").exists():
            raise FileExistsError(f"Layer bundle already exists: {output / f'layer_{layer}'}")
    for layer in layer_indices:
        dest = output / f"layer_{layer}"
        layout = layouts[layer]
        source = (
            _hf_layer(checkpoint, layer, layout, config_data.get("quantization_config", {}), index)
            if source_format == "hf"
            else open_dcp_layer(checkpoint, layer, layout)
        )
        with (
            tempfile.TemporaryDirectory(dir=output, prefix=f".layer_{layer}-") as tmp,
            source as read_rows,
        ):
            folder = Path(tmp)
            for key, name, offset, count, tail in _parameters(layout):
                for start, stop in _chunks(count, tail, chunk_rows):
                    data = read_rows(name, offset + start, offset + stop)
                    if tuple(data.shape) != (stop - start, *tail):
                        raise ValueError(f"{key}: source returned the wrong shape at row {start}")
                    save_file({key: data.contiguous()}, folder / f"{key}.{start}.safetensors")
            manifest = dict(format=_FORMAT, chunk_rows=chunk_rows, **layout)
            (folder / "bundle.json").write_text(json.dumps(manifest, indent=2) + "\n")
            folder.rename(dest)


@torch.no_grad()
def load_into_engram(module, bundle_dir):
    """Load the converted dense weights and this Engram rank's exact per-head row intervals."""
    folder = Path(bundle_dir)
    layout = json.loads((folder / "bundle.json").read_text())
    cfg = module.engram_config
    if layout["format"] != _FORMAT or cfg.variant != "deepseek_v41":
        raise ValueError("Expected a DeepSeek V4.1 bundle and variant")
    if (
        module.layer_number != layout["layer_index"] + 1
        or list(cfg.table_sizes(module.layer_number)) != layout["head_sizes"]
        or cfg.head_dim != layout["head_dim"]
        or module.num_streams != layout["num_streams"]
        or module.hidden_size != layout["hidden_size"]
    ):
        raise ValueError("Engram layer number or parameter geometry differs from the bundle")
    # The source seeds its hash with a zero-based layer ID; Engram layers use one-based IDs.
    native_multipliers = build_layer_multipliers(
        layout["compressed_vocab_size"], [module.layer_number], layout["max_ngram_order"], -10007
    )[str(module.layer_number)]
    if (
        cfg.max_ngram_order != layout["max_ngram_order"]
        or cfg.num_hash_heads != layout["num_hash_heads"]
        or list(cfg.multipliers(module.layer_number)) != native_multipliers
        or int(cfg.tokenizer_remap.max()) + 1 != layout["compressed_vocab_size"]
        or cfg.boundary_token_id != layout["pad_id"]
        or module.config.layernorm_epsilon != layout["epsilon"]
    ):
        raise ValueError(
            "Engram hashing, boundary token or gate epsilon differs from the checkpoint"
        )
    if layout["chunk_rows"] <= 0:
        raise ValueError("Invalid bundle chunk size")

    transfers = []
    parameters = dict(module.named_parameters())
    for i, (key, name, _, count, tail) in enumerate(_parameters(layout)):
        begin, end = 0, count
        table = None
        shape = parameters[key].shape
        if name == "embed":
            table = module.embedding.tables[i]
            begin, end = table.row_start, table.row_end
            shape = (table.local_num_embeddings, table.embedding_dim)
        if tuple(shape) != (end - begin, *tail):
            raise ValueError(f"{key}: invalid destination shape {tuple(shape)}")
        for start, stop in _chunks(count, tail, layout["chunk_rows"], begin, end):
            path = folder / f"{key}.{start}.safetensors"
            lo, hi = max(start, begin), min(stop, end)
            with safe_open(path, framework="pt", device="cpu") as source:
                tensor = source.get_slice(key)
                if tuple(tensor.get_shape()) != (stop - start, *tail) or tensor.get_dtype() not in (
                    "BF16",
                    "F16",
                    "F32",
                ):
                    raise ValueError(f"{path}: invalid parameter chunk")
            transfers.append((path, key, lo - start, hi - start, lo - begin, table))

    for path, key, begin, end, offset, table in transfers:
        with safe_open(path, framework="pt", device="cpu") as source:
            rows = source.get_slice(key)[begin:end]
            if table is None:
                parameters[key][offset : offset + len(rows)].copy_(rows)
            else:
                table.load_rows(offset, rows)


def main():
    """Convert a released HF checkpoint or a native Megatron torch_dist iteration directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--layer-indices", required=True, nargs="+", type=int)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--source-format", choices=("hf", "torch-dist"), default="hf")
    parser.add_argument(
        "--config", type=Path, help="DeepSeek config.json (required for torch-dist)"
    )
    parser.add_argument(
        "--chunk-rows", type=int, default=262144, help="Maximum rows per output file"
    )
    args = parser.parse_args()
    if args.source_format == "torch-dist" and args.config is None:
        parser.error("--source-format torch-dist requires --config")
    convert(
        args.checkpoint,
        args.output,
        args.layer_indices,
        source_format=args.source_format,
        config=args.config,
        chunk_rows=args.chunk_rows,
    )


if __name__ == "__main__":
    main()
