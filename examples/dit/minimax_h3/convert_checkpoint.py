# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Convert mixed-precision H3 Diffusers weights to native Megatron FSDP DCP.

Run with CPU torchrun; each rank owns only its dim-0 shard of model parameters.
No optimizer, RNG state, encoder or VAE is synthesized.

Invoke from the Megatron-LM root with
``torchrun --standalone --nproc-per-node=8 -m
examples.dit.minimax_h3.convert_checkpoint --source ... --output ...``.
The caller supplies Diffusers H3 transformer weights under their source license;
``--upstream`` verifies all values against the original MiniMax H3 FL2VA release.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import sys
from contextlib import ExitStack
from pathlib import Path

from .checkpoint_mapping import ARCHITECTURE_FIELDS, build_h3_plan

logger = logging.getLogger(__name__)


def validate_native_model(plan):
    """Independently check all parameter names/shapes/dtypes on a real meta model."""
    import torch

    from megatron.core.models.dit.minimax_h3_spec import (
        build_minimax_h3_model,
        get_minimax_h3_config,
    )
    from megatron.core.transformer.module import Float16Module
    from megatron.core.transformer.transformer_config import TransformerConfig

    source_config = plan["config"]
    transformer_fields = {
        "num_layers",
        "hidden_size",
        "num_attention_heads",
        "attention_head_dim",
        "ffn_dim",
        "norm_eps",
    }
    # The released source counts frequencies per axis; native DiT counts rotary channels.
    c = get_minimax_h3_config(
        **{
            key: source_config[key]
            for key in ARCHITECTURE_FIELDS
            if key not in transformer_fields and key != "rope_freq_dim"
        },
        rope_dims=(2 * source_config["rope_freq_dim"],) * 3,
    )
    runtime = TransformerConfig(
        num_layers=source_config["num_layers"],
        hidden_size=source_config["hidden_size"],
        num_attention_heads=source_config["num_attention_heads"],
        kv_channels=source_config["attention_head_dim"],
        ffn_hidden_size=source_config["ffn_dim"],
        num_query_groups=source_config["num_attention_heads"],
        hidden_dropout=0.0,
        attention_dropout=0.0,
        normalization="RMSNorm",
        layernorm_epsilon=source_config["norm_eps"],
        transformer_impl="local",
        add_bias_linear=False,
        gated_linear_unit=True,
        activation_func=torch.nn.functional.silu,
        bf16=True,
        params_dtype=torch.bfloat16,
        use_cpu_initialization=True,
        init_model_with_meta_device=True,
        cuda_graph_impl="none",
        gradient_accumulation_fusion=False,
    )
    with torch.device("meta"):
        model = Float16Module(runtime, build_minimax_h3_model(runtime, c))
    state = model.state_dict_for_save_checkpoint()
    source = plan["source"]["tensors"]
    if set(state) != set(source):
        raise ValueError("Native model parameter keys differ from source checkpoint")
    for key, tensor in state.items():
        info = source[key]
        dtype = {"F32": torch.float32, "BF16": torch.bfloat16}[info["dtype"]]
        if not tensor.is_meta or list(tensor.shape) != info["shape"] or tensor.dtype != dtype:
            raise ValueError(f"Native meta parameter mismatch for {key}")
    return {"parameters": len(state), "numel": sum(t.numel() for t in state.values())}


def dim0_slice(length: int, rank: int, world_size: int) -> tuple[int, int]:
    """Use DTensor Shard(0)'s ceil-chunk convention, including empty ranks."""
    if length < 1 or world_size < 1 or not 0 <= rank < world_size:
        raise ValueError("Invalid tensor sharding dimensions")
    chunk = math.ceil(length / world_size)
    start = min(rank * chunk, length)
    return start, min(start + chunk, length)


def transformed_upstream_slice(handle, key, transform, start, end, config):
    """Read only the official rows needed to verify one target rank's slice."""
    import torch

    tensor = handle.get_slice(key)
    if transform == "identity":
        return tensor[start:end]
    if transform == "swap_gate_value_halves":
        ffn = config["ffn_dim"]
        parts = []
        if start < min(end, ffn):
            parts.append(tensor[start + ffn : min(end, ffn) + ffn])
        if max(start, ffn) < end:
            parts.append(tensor[max(start, ffn) - ffn : end - ffn])
        return torch.cat(parts, dim=0) if len(parts) > 1 else parts[0]
    if transform.startswith("qkv_head_interleave_"):
        component = int(transform.rsplit("_", 1)[1])
        width = config["attention_head_dim"]
        first_head, last_head = start // width, math.ceil(end / width)
        raw = tensor[first_head * 3 * width : last_head * 3 * width]
        shape = raw.shape[1:]
        selected = raw.reshape(last_head - first_head, 3, width, *shape)[:, component]
        return selected.reshape(-1, *shape)[start % width : start % width + end - start]
    raise ValueError(f"Unsupported upstream transform {transform}")


def checkpoint_args(config):
    """Metadata for native model-only finetuning, with all parallel model sizes 1."""
    return argparse.Namespace(
        num_layers=config["num_layers"],
        hidden_size=config["hidden_size"],
        num_attention_heads=config["num_attention_heads"],
        num_query_groups=config["num_attention_heads"],
        kv_channels=config["attention_head_dim"],
        ffn_hidden_size=config["ffn_dim"],
        tensor_model_parallel_size=1,
        pipeline_model_parallel_size=1,
        expert_model_parallel_size=1,
        context_parallel_size=1,
        expert_tensor_parallel_size=1,
        virtual_pipeline_model_parallel_size=None,
        add_position_embedding=True,
        position_embedding_type="none",
        bf16=True,
        fp16=False,
        swiglu=True,
        normalization="RMSNorm",
        norm_epsilon=config["norm_eps"],
        tokenizer_type="NullTokenizer",
        vocab_size=1,
        padded_vocab_size=1,
        make_vocab_size_divisible_by=1,
        num_moe_experts=None,
        consumed_train_samples=0,
        consumed_valid_samples=0,
        ckpt_format="fsdp_dtensor",
        use_megatron_fsdp=True,
        use_megatron_fsdp_v2=True,
        no_save_optim=True,
        no_save_rng=True,
        no_load_optim=True,
        no_load_rng=True,
        minimax_h3_config={k: config[k] for k in ARCHITECTURE_FIELDS},
    )


def convert_h3_checkpoint(source, output, upstream=None):
    """Write native DCP; caller initializes Gloo for multi-rank conversion.

    For a single-process CPU test, ordinary tensors represent replicated state.
    Multi-rank production conversion stores DTensors sharded along dimension 0.
    Existing output directories are rejected. The tracker is written last.
    """
    import torch
    import torch.distributed as dist
    import torch.distributed.checkpoint as dcp
    from safetensors import safe_open
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import DTensor, Shard

    plan = build_h3_plan(source, upstream)
    plan["native_validation"] = validate_native_model(plan)
    rank = dist.get_rank() if dist.is_initialized() else 0
    world_size = dist.get_world_size() if dist.is_initialized() else 1
    output = Path(output).resolve()
    # Rank 0 owns creation; synchronize creation errors before loading any payload.
    creation_error = None
    if rank == 0:
        try:
            output.mkdir(parents=True, exist_ok=False)
        except OSError as error:
            creation_error = {"type": type(error).__name__, "message": str(error)}
    if dist.is_initialized():
        status = [creation_error]
        dist.broadcast_object_list(status, src=0)
        creation_error = status[0]
    if creation_error:
        error_type = FileExistsError if creation_error["type"] == "FileExistsError" else OSError
        raise error_type(creation_error["message"])
    mesh = None
    if world_size > 1:
        mesh = init_device_mesh("cpu", (world_size,))
    state = {}
    local_bytes = 0
    with ExitStack() as stack:
        source_handles = {
            name: stack.enter_context(
                safe_open(str(Path(source) / name), framework="pt", device="cpu")
            )
            for name in plan["source"]["shards"]
        }
        upstream_handles = {
            name: stack.enter_context(
                safe_open(str(Path(upstream) / name), framework="pt", device="cpu")
            )
            for name in plan.get("upstream", {}).get("shards", {})
        }
        if upstream is not None:
            info = plan["upstream"]["tensors"]["rope.inv_freq"]
            actual = upstream_handles[info["shard"]].get_tensor("rope.inv_freq")
            width = plan["config"]["rope_freq_dim"]
            expected = 1.0 / plan["config"]["rope_theta"] ** (
                torch.arange(0, 2 * width, 2, dtype=torch.float32) / (2 * width)
            )
            if not torch.equal(actual, expected):
                raise ValueError(
                    "Official upstream RoPE frequencies disagree with H3 configuration"
                )
        for index, (key, info) in enumerate(sorted(plan["source"]["tensors"].items()), 1):
            shape = tuple(info["shape"])
            start, end = dim0_slice(shape[0], rank, world_size)
            local = source_handles[info["shard"]].get_slice(key)[start:end].contiguous().clone()
            if upstream is not None and end > start:
                mapping = plan["upstream_mapping"][key]
                original_info = plan["upstream"]["tensors"][mapping["source_key"]]
                expected = transformed_upstream_slice(
                    upstream_handles[original_info["shard"]],
                    mapping["source_key"],
                    mapping["transform"],
                    start,
                    end,
                    plan["config"],
                )
                if not torch.equal(local, expected):
                    raise ValueError(
                        f"Source/upstream payload mismatch for {key}, rows [{start}:{end}]"
                    )
                del expected
            if not bool(torch.isfinite(local).all()):
                raise ValueError(f"Non-finite checkpoint values in {key}")
            local_bytes += local.numel() * local.element_size()
            if mesh is None:
                state[key] = local
            else:
                stride = tuple(math.prod(shape[i + 1 :]) for i in range(len(shape)))
                state[key] = DTensor.from_local(
                    local, mesh, [Shard(0)], run_check=False, shape=torch.Size(shape), stride=stride
                )
            if index % 100 == 0 and rank == 0:
                logger.info(
                    "H3 conversion loaded %d/%d parameter shards", index, len(plan["mapping"])
                )
    if dist.is_initialized():
        dist.barrier()
    destination = output / "iter_0000000"
    dcp.save(
        {
            "model": state,
            "args": checkpoint_args(plan["config"]),
            "iteration": 0,
            "checkpoint_version": 3.1,
            "num_floating_point_operations_so_far": 0,
        },
        checkpoint_id=destination,
    )
    if dist.is_initialized():
        dist.barrier()
    plan.update(
        {
            "output": str(output),
            "conversion_world_size": world_size,
            "checkpoint_format": "fsdp_dtensor",
            "model_only": True,
            "iteration": 0,
            "rank_local_tensor_bytes": local_bytes,
            "upstream_payload_verified": upstream is not None,
        }
    )
    if rank == 0:
        # DCP completion precedes the provenance record and public tracker.
        (output / "minimax_h3_conversion.json").write_text(
            json.dumps(plan, indent=2, sort_keys=True) + "\n"
        )
        (output / "latest_checkpointed_iteration.txt").write_text("0\n")
        json.dump(
            {
                "output": str(output),
                "parameters": len(state),
                "numel": plan["parameter_count"],
                "upstream_payload_verified": upstream is not None,
            },
            sys.stdout,
        )
        sys.stdout.write("\n")
        sys.stdout.flush()
    if dist.is_initialized():
        dist.barrier()
    return plan


def main():
    """Validate or convert an H3 checkpoint and emit a JSON report on stdout."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", required=True, help="Diffusers H3 transformer component directory"
    )
    parser.add_argument("--output", help="New native checkpoint root; existing paths are rejected")
    parser.add_argument(
        "--upstream", help="Optional official FL2VA transformer; verify every source value"
    )
    parser.add_argument(
        "--validate-only", action="store_true", help="Inspect headers and a native meta model only"
    )
    args = parser.parse_args()
    if args.validate_only:
        plan = build_h3_plan(args.source, args.upstream)
        plan["native_validation"] = validate_native_model(plan)
        json.dump(plan, sys.stdout, indent=2, sort_keys=True)
        sys.stdout.write("\n")
        sys.stdout.flush()
        return
    if args.output is None:
        parser.error("--output is required for conversion")
    import torch
    import torch.distributed as dist

    torch.set_num_threads(1)
    initialized_here = False
    if "RANK" in os.environ and not dist.is_initialized():
        dist.init_process_group("gloo")
        initialized_here = True
    try:
        convert_h3_checkpoint(args.source, args.output, args.upstream)
    finally:
        if initialized_here:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
