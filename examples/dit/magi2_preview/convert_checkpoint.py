# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Stream the official MAGI-2 Preview transformer into native model-only FSDP DCP.

No model is instantiated. Native DCP metadata describes dim-0 chunks; the
writer requests each payload lazily from safetensors. Optimizer/RNG state,
encoders, VAEs and inference schedulers are not synthesized.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import os
import sys
from pathlib import Path

from .checkpoint_mapping import DTYPE_BYTES, ROPE_KEY, build_conversion_plan


def checkpoint_args(plan):
    """Native model-only checkpoint metadata; complete launch YAML remains required."""
    c = plan["architecture"]
    moe = c["moe_config"]
    return argparse.Namespace(
        num_layers=c["num_layers"],
        hidden_size=c["hidden_size"],
        num_attention_heads=c["num_attention_heads"],
        num_query_groups=c["num_query_groups"],
        group_query_attention=True,
        kv_channels=c["head_dim"],
        ffn_hidden_size=c["ffn_hidden_size"],
        tensor_model_parallel_size=1,
        pipeline_model_parallel_size=1,
        expert_model_parallel_size=1,
        expert_tensor_parallel_size=1,
        context_parallel_size=1,
        virtual_pipeline_model_parallel_size=None,
        add_position_embedding=True,
        position_embedding_type="none",
        bf16=True,
        fp16=False,
        swiglu=True,
        normalization="RMSNorm",
        norm_epsilon=1e-6,
        tokenizer_type="NullTokenizer",
        vocab_size=1,
        padded_vocab_size=1,
        make_vocab_size_divisible_by=1,
        num_experts=moe["num_experts"],
        num_moe_experts=moe["num_experts"],
        moe_router_topk=moe["top_k"],
        moe_ffn_hidden_size=moe["expert_intermediate_size"],
        consumed_train_samples=0,
        consumed_valid_samples=0,
        ckpt_format="fsdp_dtensor",
        use_megatron_fsdp=True,
        use_megatron_fsdp_v2=True,
        no_save_optim=True,
        no_save_rng=True,
        no_load_optim=True,
        no_load_rng=True,
        magi2_variant="preview",
        magi2_architecture=c,
    )


def _collective_call(function):
    """Let all conversion ranks report preparation failures before entering DCP."""
    import torch.distributed as dist

    result, error = None, None
    try:
        result = function()
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    errors = [error]
    if dist.is_initialized():
        errors = [None] * dist.get_world_size()
        dist.all_gather_object(errors, error)
    failures = [f"rank {rank}: {message}" for rank, message in enumerate(errors) if message]
    if failures:
        raise RuntimeError("Conversion preparation failed: " + "; ".join(failures))
    return result


def validate_derived_payloads(plan):
    """Verify omitted RoPE state and every router buffer, including unused raw bias."""
    import torch
    from safetensors import safe_open

    c = plan["architecture"]
    source = plan["source"]
    info = source["tensors"][ROPE_KEY]
    with safe_open(
        str(Path(source["root"]) / info["shard"]), framework="pt", device="cpu"
    ) as handle:
        bands = handle.get_tensor(ROPE_KEY)
    count = c["head_dim"] // 8
    expected = 1.0 / (c["rope_theta"] ** (torch.arange(count, dtype=torch.int64).float() / count))
    if not torch.equal(bands, expected):
        raise ValueError("Released RoPE bands do not match the native fixed-frequency convention")
    for key, info in source["tensors"].items():
        if ".router.expert_bias" not in key:
            continue
        with safe_open(
            str(Path(source["root"]) / info["shard"]), framework="pt", device="cpu"
        ) as handle:
            value = handle.get_tensor(key)
        if not bool(torch.isfinite(value).all()):
            raise ValueError(f"Nonfinite router buffer: {key}")


def make_streaming_planner(plan, rank, world_size, max_chunk_bytes):
    """Extend the native planner with lazy source-backed, nonoverlapping chunks."""
    import torch
    from safetensors import safe_open
    from torch.distributed.checkpoint.default_planner import DefaultSavePlanner
    from torch.distributed.checkpoint.metadata import (
        ChunkStorageMetadata,
        MetadataIndex,
        TensorProperties,
    )
    from torch.distributed.checkpoint.planner import TensorWriteData, WriteItem, WriteItemType

    if type(max_chunk_bytes) is not int or max_chunk_bytes <= 0:
        raise ValueError("max_chunk_bytes must be a positive integer")
    if world_size < 1 or not 0 <= rank < world_size:
        raise ValueError("Invalid conversion rank/world size")
    dtypes = {"F32": torch.float32, "BF16": torch.bfloat16}

    class StreamingSavePlanner(DefaultSavePlanner):
        def __init__(self):
            super().__init__()
            self.local_tensor_bytes = 0
            self.local_chunks = 0

        def set_up_planner(self, state_dict, storage_meta=None, is_coordinator=False):
            super().set_up_planner(state_dict, storage_meta, is_coordinator)
            # Native DCP flat FQNs map back to the ordinary model state dictionary.
            for key in plan["mapping"]:
                self.mappings["model." + key] = ("model", key)

        def create_local_plan(self):
            local_plan = super().create_local_plan()
            items = list(local_plan.items)
            for key, info in sorted(plan["mapping"].items()):
                shape = info["shape"]
                row_bytes = math.prod(shape[1:]) * DTYPE_BYTES[info["dtype"]]
                if row_bytes > max_chunk_bytes:
                    raise ValueError(f"One row of {key} exceeds --max-chunk-bytes")
                if info["kind"] == "buffer":
                    # These buffers are replicated by native MFSDP, not parameter shards.
                    start, end = (0, shape[0]) if rank == 0 else (0, 0)
                else:
                    rows_per_rank = math.ceil(shape[0] / world_size)
                    start = min(rank * rows_per_rank, shape[0])
                    end = min(start + rows_per_rank, shape[0])
                rows_per_chunk = max_chunk_bytes // row_bytes
                for offset in range(start, end, rows_per_chunk):
                    count = min(rows_per_chunk, end - offset)
                    offsets = torch.Size((offset, *([0] * (len(shape) - 1))))
                    sizes = torch.Size((count, *shape[1:]))
                    items.append(
                        WriteItem(
                            index=MetadataIndex("model." + key, offsets),
                            type=WriteItemType.SHARD,
                            tensor_data=TensorWriteData(
                                chunk=ChunkStorageMetadata(offsets=offsets, sizes=sizes),
                                properties=TensorProperties(dtype=dtypes[info["dtype"]]),
                                size=torch.Size(shape),
                            ),
                        )
                    )
                    self.local_tensor_bytes += count * row_bytes
                    self.local_chunks += 1
            self.plan = dataclasses.replace(
                local_plan, items=items, planner_data=dict(self.mappings)
            )
            return self.plan

        def resolve_data(self, write_item):
            if not write_item.index.fqn.startswith("model."):
                return super().resolve_data(write_item)
            key = write_item.index.fqn.removeprefix("model.")
            info = plan["mapping"][key]
            source_key = info["source_key"]
            source_info = plan["source"]["tensors"][source_key]
            chunk = write_item.tensor_data.chunk
            start, end = chunk.offsets[0], chunk.offsets[0] + chunk.sizes[0]
            path = Path(plan["source"]["root"]) / source_info["shard"]
            with safe_open(str(path), framework="pt", device="cpu") as handle:
                view = handle.get_slice(source_key)
                if info["transform"] == "squeeze_sink":
                    value = view[:, start:end].reshape(end - start).clone()
                else:
                    value = view[start:end].contiguous().clone()
            if list(value.shape) != list(chunk.sizes) or value.dtype != dtypes[info["dtype"]]:
                raise ValueError(f"Payload disagrees with metadata for {key}")
            if not bool(torch.isfinite(value).all()):
                raise ValueError(f"Nonfinite source values for {key}, rows [{start}:{end}]")
            return value

    return StreamingSavePlanner()


def convert_checkpoint(
    source, config, output, *, router_bias_source="ema", max_chunk_bytes=256 * 1024 * 1024
):
    """Write a new native checkpoint; only publish tracker after DCP completes."""
    import torch.distributed as dist
    import torch.distributed.checkpoint as dcp

    plan = _collective_call(lambda: build_conversion_plan(source, config, router_bias_source))
    rank = dist.get_rank() if dist.is_initialized() else 0
    world_size = dist.get_world_size() if dist.is_initialized() else 1
    digest = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
    if dist.is_initialized():
        digests = [None] * world_size
        dist.all_gather_object(digests, digest)
        if len(set(digests)) != 1:
            raise ValueError("Conversion ranks disagree on source/configuration metadata")
    _collective_call(lambda: validate_derived_payloads(plan))
    output = Path(output).resolve()

    def create_output():
        if rank == 0:
            output.mkdir(parents=True, exist_ok=False)

    _collective_call(create_output)
    planner = make_streaming_planner(plan, rank, world_size, max_chunk_bytes)
    destination = output / "iter_0000000"
    # One file per chunk is deliberate: some PyTorch writer versions retain every
    # tensor in a file until close. Serial loading + separate files bounds live
    # payload memory to O(max_chunk_bytes), rather than O(model/world_size).
    writer = dcp.FileSystemWriter(
        destination,
        single_file_per_rank=False,
        thread_count=1,
        per_thread_copy_ahead=0,
        overwrite=False,
    )
    dcp.save(
        {
            "args": checkpoint_args(plan),
            "iteration": 0,
            "checkpoint_version": 3.1,
            "num_floating_point_operations_so_far": 0,
        },
        storage_writer=writer,
        planner=planner,
    )
    if dist.is_initialized():
        dist.barrier()
    plan.update(
        output=str(output),
        conversion_world_size=world_size,
        checkpoint_format="fsdp_dtensor",
        model_only=True,
        iteration=0,
        max_chunk_bytes=max_chunk_bytes,
        rank0_tensor_bytes=planner.local_tensor_bytes if rank == 0 else None,
        rank0_chunks=planner.local_chunks if rank == 0 else None,
        payload_verified=True,
        payload_verification="All mapped slices finite; omitted RoPE exact; router buffers finite. No output parity run.",
    )
    if rank == 0:
        (output / "magi2_conversion.json").write_text(
            json.dumps(plan, indent=2, sort_keys=True) + "\n"
        )
        (output / "latest_checkpointed_iteration.txt").write_text("0\n")
        print(
            json.dumps(
                {
                    "output": str(output),
                    "variant": "preview",
                    "model_only": True,
                    "parameters": plan["parameter_count"],
                    "native_model_execution_verified": False,
                }
            )
        )
    if dist.is_initialized():
        dist.barrier()
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", required=True, help="Official MAGI-2 preview/ safetensors directory"
    )
    parser.add_argument("--config", required=True, help="Matching official magi2_preview.json")
    parser.add_argument(
        "--output", help="New native checkpoint root; existing directories are rejected"
    )
    parser.add_argument(
        "--router-bias-source",
        choices=("ema", "main"),
        default="ema",
        help="Default matches official EMA-weight loading; explicit main uses raw bias",
    )
    parser.add_argument("--max-chunk-bytes", type=int, default=256 * 1024 * 1024)
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Read config/index/headers only; no Torch import, model, or tensor payload",
    )
    args = parser.parse_args()
    if args.validate_only:
        plan = build_conversion_plan(args.source, args.config, args.router_bias_source)
        json.dump(plan, sys.stdout, indent=2, sort_keys=True)
        sys.stdout.write("\n")
        return
    if args.output is None:
        parser.error("--output is required for conversion")
    if args.max_chunk_bytes <= 0:
        parser.error("--max-chunk-bytes must be positive")
    import torch
    import torch.distributed as dist

    torch.set_num_threads(1)
    initialized_here = False
    if "RANK" in os.environ and not dist.is_initialized():
        dist.init_process_group("gloo")
        initialized_here = True
    try:
        convert_checkpoint(
            args.source,
            args.config,
            args.output,
            router_bias_source=args.router_bias_source,
            max_chunk_bytes=args.max_chunk_bytes,
        )
    finally:
        if initialized_here:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
