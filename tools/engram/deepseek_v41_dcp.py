# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Read Engram row ranges from a native DeepSeek V4.1 Megatron torch_dist checkpoint."""

from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from math import prod
from pathlib import Path
from typing import Any

import torch
from torch.distributed.checkpoint import DefaultLoadPlanner, FileSystemReader
from torch.distributed.checkpoint.metadata import MetadataIndex, TensorStorageMetadata
from torch.distributed.checkpoint.planner import LoadItemType, LoadPlan, ReadItem


@contextmanager
def open_dcp_layer(
    checkpoint_dir: str | Path, layer_index: int, layout: Mapping[str, Any]
) -> Iterator[Callable[[str, int, int], torch.Tensor]]:
    """Yield a row reader for one logical DeepSeek block from an iteration directory.

    Native HybridStack has separate attention and FFN layers. Logical block i's Engram lives
    at decoder.layers.{2*i}. A native training checkpoint stores one global fused embedding
    and records its physical rank-local row shards in the DCP metadata.
    """
    reader = FileSystemReader(checkpoint_dir)
    metadata = reader.read_metadata()
    reader.set_up_storage_reader(metadata, is_coordinator=True)
    prefix = f"decoder.layers.{2 * layer_index}.engram."
    head_sizes = layout["head_sizes"]
    width = layout["head_dim"]
    hidden = layout["hidden_size"]
    streams = layout["num_streams"]
    ordinal = layout["layer_ordinal"]
    keys = dict(
        embed=prefix + "embed.tables.0.weight",
        wkv=prefix + "wkv.weight",
        q_weight=prefix + "q_weight",
        k_weight=prefix + "k_weight",
    )
    shapes = dict(
        embed=(sum(head_sizes), width),
        wkv=((streams + 1) * hidden, len(head_sizes) * width),
        q_weight=(streams * hidden,),
        k_weight=(streams * hidden,),
    )
    fields = metadata.state_dict_metadata

    for name, key in keys.items():
        field = fields.get(key)
        if not isinstance(field, TensorStorageMetadata):
            raise ValueError(f"Missing native Megatron torch_dist tensor {key}")
        if tuple(field.size) != shapes[name]:
            raise ValueError(f"{key} has shape {tuple(field.size)}, expected {shapes[name]}")
        if field.properties.dtype not in (torch.bfloat16, torch.float32):
            raise ValueError(
                f"{key} requires a BF16 or FP32 training tensor, got {field.properties.dtype}"
            )

    cached_tensor = None
    cached_key = None

    def load_chunk(key: str, index: int) -> torch.Tensor:
        nonlocal cached_key, cached_tensor
        if cached_key == (key, index):
            return cached_tensor
        cached_key, cached_tensor = None, None
        # FileSystemReader deserializes a saved chunk as a unit. Cache that unit while the
        # caller streams smaller output row ranges (often several heads per source shard).
        field = fields[key]
        chunk = field.chunks[index]
        target = torch.empty(tuple(chunk.sizes), dtype=field.properties.dtype, device="cpu")
        planner = DefaultLoadPlanner(flatten_state_dict=False)
        planner.set_up_planner({key: target})
        zeros = torch.Size([0] * target.ndim)
        request = ReadItem(
            type=LoadItemType.TENSOR,
            dest_index=MetadataIndex(key),
            dest_offsets=zeros,
            storage_index=MetadataIndex(key, chunk.offsets, index=index),
            storage_offsets=zeros,
            lengths=chunk.sizes,
        )
        reader.read_data(LoadPlan([request]), planner).wait()
        cached_key, cached_tensor = (key, index), target
        return target

    # All four native fields are full-width row chunks (dense fields are normally replicated).
    # Sorting by the recorded offsets makes the result independent of filesystem/rank order.
    keys["primes"] = "engram_hash.primes"
    primes = fields.get(keys["primes"])
    if (
        not isinstance(primes, TensorStorageMetadata)
        or len(primes.size) != 3
        or not 0 <= ordinal < primes.size[0]
        or prod(primes.size[1:]) != len(head_sizes)
        or primes.properties.dtype != torch.int64
    ):
        raise ValueError(
            "The native checkpoint's engram_hash.primes does not match the configured layout"
        )
    chunks = {}
    for name, key in keys.items():
        field = fields[key]
        ordered = sorted(enumerate(field.chunks), key=lambda pair: pair[1].offsets[0])
        previous_end = 0
        for _, chunk in ordered:
            if (
                chunk.offsets[0] != previous_end
                or any(chunk.offsets[1:])
                or chunk.sizes[1:] != field.size[1:]
            ):
                raise ValueError(f"Expected consecutive full-width row chunks for {key}")
            previous_end += chunk.sizes[0]
        if previous_end != field.size[0]:
            raise ValueError(f"Incomplete row chunks for {key}")
        chunks[name] = ordered

    def read_rows(name: str, start: int, stop: int) -> torch.Tensor:
        key = keys[name]
        field = fields[key]
        if not 0 <= start <= stop <= field.size[0]:
            raise ValueError(
                f"Row interval [{start}, {stop}) is outside {key} with {field.size[0]} rows"
            )
        result = torch.empty(
            (stop - start, *field.size[1:]), dtype=field.properties.dtype, device="cpu"
        )
        for index, chunk in chunks[name]:
            low = max(start, chunk.offsets[0])
            high = min(stop, chunk.offsets[0] + chunk.sizes[0])
            if low < high:
                source_offset = low - chunk.offsets[0]
                result.narrow(0, low - start, high - low).copy_(
                    load_chunk(key, index).narrow(0, source_offset, high - low)
                )
        return result

    try:
        if read_rows("primes", ordinal, ordinal + 1).flatten().tolist() != list(head_sizes):
            raise ValueError(
                "The native checkpoint's saved hash-head primes disagree with the source config"
            )
        yield read_rows
    finally:
        cached_tensor = None
