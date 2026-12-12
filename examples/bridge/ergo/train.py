# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Train Ergo on deterministic, single-document batches with Megatron FSDP v2."""

import argparse
import hashlib
import json
import math
import os
import platform
import random
import time
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from transformers import AutoConfig

from megatron.bridge import AutoBridge
from megatron.core import parallel_state, tensor_parallel
from megatron.core.distributed.fsdp.mcore_adapter_v2 import FullyShardedDataParallelV2
from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental.module import FsdpModule
from megatron.core.enums import ModelType
from megatron.core.models.hybrid.hybrid_model import HybridModel
from megatron.core.num_microbatches_calculator import get_num_microbatches
from megatron.core.rerun_state_machine import RerunDataIterator
from megatron.core.utils import unwrap_model
from megatron.training.argument_utils import (
    gpt_data_config_from_args,
    pretrain_cfg_container_from_args,
)
from megatron.training.arguments import parse_and_validate_args
from megatron.training.callbacks import Callback
from megatron.training.global_vars import get_train_state, set_run_config
from megatron.training.losses import build_loss_func
from megatron.training.training import pretrain
from pretrain_hybrid import forward_step


def options(parser):
    parser.add_argument("--ergo-stage", required=True, choices=("tiny", "sizing", "full"))
    parser.add_argument("--ergo-config", required=True, type=Path, help="Metadata-only config.json")
    parser.add_argument("--ergo-results", required=True, type=Path)
    parser.add_argument("--ergo-release", type=Path, help="Authenticated complete final release")
    parser.add_argument(
        "--ergo-export-source",
        type=Path,
        help="Original HF metadata and tokenizer for resumed export",
    )
    parser.add_argument("--ergo-resume", action="store_true")
    parser.add_argument(
        "--ergo-remove-replayed-checkpoint",
        action="store_true",
        help="Remove this full job's temporary native checkpoint after verifying step 2 on all ranks",
    )
    return parser


def build_config():
    probe = options(argparse.ArgumentParser(add_help=False, allow_abbrev=False))
    recipe, _ = probe.parse_known_args()
    if (recipe.ergo_stage == "full" and not recipe.ergo_resume) != bool(recipe.ergo_release):
        raise ValueError("--ergo-release is required exclusively for the initial full run")
    if (recipe.ergo_stage == "full" and recipe.ergo_resume) != bool(recipe.ergo_export_source):
        raise ValueError("--ergo-export-source is required exclusively for the resumed full run")
    fields = json.loads(recipe.ergo_config.read_text())
    metadata_source = recipe.ergo_release or recipe.ergo_export_source
    if metadata_source and fields != json.loads((metadata_source / "config.json").read_text()):
        raise ValueError("The mounted release differs from the validated configuration")
    if recipe.ergo_stage != "full":
        fields["num_hidden_layers"] = (
            4  # First dense block, routed MoE, local and global attention.
        )
    if recipe.ergo_stage == "tiny":
        fields.update(
            hidden_size=256,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=64,
            num_experts=8,
            num_experts_per_tok=2,
            first_dense_intermediate_size=512,
            intermediate_size=256,
            moe_intermediate_size=256,
            shared_intermediate_size=256,
            vocab_size=1024,
        )
    source = AutoConfig.for_model(fields.pop("model_type"), **fields)
    model = AutoBridge.from_hf_config(source).get_model_config()
    tf = model.transformer

    def add_args(parser):
        options(parser)
        parser.set_defaults(
            hybrid_layer_pattern=model.hybrid_layer_pattern,
            is_hybrid_model=True,
            hidden_size=tf.hidden_size,
            num_attention_heads=tf.num_attention_heads,
            num_query_groups=tf.num_query_groups,
            group_query_attention=True,
            kv_channels=tf.kv_channels,
            num_experts=tf.num_moe_experts,
            moe_ffn_hidden_size=tf.moe_ffn_hidden_size,
            ffn_hidden_size=tf.ffn_hidden_size,
            moe_grouped_gemm=True,
            bf16=True,
            tokenizer_type="NullTokenizer",
            vocab_size=model.vocab_size,
            mock_data=True,
            create_attention_mask_in_dataloader=False,
            dataloader_type="external",
            seq_length=131072,
            max_position_embeddings=source.max_position_embeddings,
            micro_batch_size=1,
            train_iters=2,
            max_steps=2,
            eval_iters=0,
            log_interval=1,
            log_throughput=True,
            lr=1e-5,
            min_lr=1e-5,
            lr_decay_style="constant",
            use_megatron_fsdp=True,
            megatron_fsdp_version=2,
            megatron_fsdp_main_grads_dtype="fp32",
            gradient_accumulation_fusion=False,
            data_parallel_sharding_strategy="optim_grads_params",
            ckpt_format="fsdp_dtensor",
            strict_fsdp_dtensor_load=True,
            save_interval=1,
            init_model_with_meta_device=True,
            calculate_per_token_loss=True,
            deterministic_mode=True,
            cp_comm_type=["all_gather"],
            recompute_granularity="full",
            recompute_method="uniform",
            recompute_num_layers=2,
        )
        return parser

    args = parse_and_validate_args(extra_args_provider=add_args)
    if args.ergo_remove_replayed_checkpoint and (
        not args.ergo_export_source
        or not args.load
        or Path(args.load).absolute() != args.ergo_results.absolute().parent / "checkpoint"
    ):
        raise ValueError("Checkpoint removal requires a full replay from this run's checkpoint")
    if args.hybrid_layer_pattern != model.hybrid_layer_pattern or args.num_layers != tf.num_layers:
        raise ValueError("Hybrid layer pattern or physical depth disagrees with the Ergo release")
    world = int(os.environ["WORLD_SIZE"])
    if (
        args.tensor_model_parallel_size != 1
        or args.pipeline_model_parallel_size != 1
        or args.context_parallel_size < 2
        or args.expert_model_parallel_size < 2
        or args.micro_batch_size != 1
        or args.global_batch_size != world // args.context_parallel_size
        or args.seq_length != 131072
        or args.ckpt_format != "fsdp_dtensor"
        or not args.use_megatron_fsdp
        or args.megatron_fsdp_version != 2
        or args.data_parallel_sharding_strategy != "optim_grads_params"
    ):
        raise ValueError(
            "Expected full sharding, CP+EP, TP=PP=1 and one 131072-token document per replica"
        )
    tf.context_parallel_size = args.context_parallel_size
    if args.cp_comm_type != ["all_gather"]:
        raise ValueError("The validation recipe uses all_gather CP for sliding-window attention")
    tf.cp_comm_type = "all_gather"
    tf.expert_model_parallel_size = args.expert_model_parallel_size
    tf.expert_tensor_parallel_size = 1
    tf.max_seq_length_per_sample = args.seq_length
    tf.init_model_with_meta_device = True
    tf.gradient_accumulation_fusion = False
    tf.calculate_per_token_loss = True
    tf.bf16 = True
    tf.params_dtype = torch.bfloat16
    tf.moe_grouped_gemm = True
    tf.moe_token_dispatcher_type = "alltoall"
    tf.moe_shared_expert_overlap = False
    if (args.recompute_granularity, args.recompute_method, args.recompute_num_layers) != (
        "full",
        "uniform",
        2,
    ):
        raise ValueError("Checkpoint one source block (two physical Hybrid layers) at a time")
    tf.recompute_granularity = args.recompute_granularity
    tf.recompute_method = args.recompute_method
    tf.recompute_num_layers = args.recompute_num_layers
    tf.attention_dropout = tf.hidden_dropout = 0.0
    tf.deterministic_mode = True
    tf.cross_entropy_loss_fusion = False
    args.padded_vocab_size = model.vocab_size
    cfg = pretrain_cfg_container_from_args(args, model, data_cfg=gpt_data_config_from_args(args))
    cfg.tokenizer.padded_vocab_size = model.vocab_size
    set_run_config(cfg)
    return cfg, args


def document(sample, length, vocab):
    """Each CP partner reconstructs the same global document without padding or EODs."""
    tokens = torch.randint(
        3, vocab - 1, (1, length + 1), generator=torch.Generator().manual_seed(4109 + sample)
    )
    return {
        "tokens": tokens[:, :-1].contiguous(),
        "labels": tokens[:, 1:].contiguous(),
        "position_ids": torch.arange(length).unsqueeze(0),
        "loss_mask": torch.ones(1, length),
    }


def local_digest(tensors):
    """Hash named local checkpoint views without gathering any full parameter."""
    digest = hashlib.sha256()
    count = 0
    for name, value in sorted(tensors):
        if not isinstance(value, torch.Tensor) or name.endswith("_extra_state"):
            continue
        if hasattr(value, "to_local"):
            value = value.to_local()
        flat = value.detach().reshape(-1)
        digest.update(f"{name}/{value.dtype}/{tuple(value.shape)}\n".encode())
        # Bound the CPU staging buffer, even for full-width embeddings.
        for chunk in flat.split(1024 * 1024):
            digest.update(memoryview(chunk.contiguous().view(torch.uint8).cpu().numpy()))
        count += flat.numel()
    if not count:
        raise RuntimeError("FSDP supplied no local checkpoint state")
    return digest.hexdigest()


def optimizer_digest(optimizer):
    """Hash both Adam moment tensors for each locally owned parameter."""
    shards = optimizer.sharded_state_dict({})["state"]
    for name, moments in shards.items():
        if "exp_avg" not in moments or "exp_avg_sq" not in moments:
            raise RuntimeError(f"Adam moments are incomplete for {name}")
    return local_digest(
        (f"{name}/{key}", moments[key])
        for name, moments in shards.items()
        for key in ("exp_avg", "exp_avg_sq")
    )


def rng_digest():
    """Fingerprint the five RNG sources carried by Megatron's checkpoint."""
    streams = {
        name: tensor_parallel.convert_cuda_rng_state(state, to_graphable=False)
        for name, state in tensor_parallel.get_cuda_rng_tracker().get_states().items()
    }
    streams.update(cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state())
    algo, keys, position, has_gauss, cached_gaussian = np.random.get_state()
    digest = hashlib.sha256(local_digest(streams.items()).encode())
    digest.update(keys.tobytes())
    digest.update(
        json.dumps([algo, position, has_gauss, cached_gaussian, random.getstate()]).encode()
    )
    return digest.hexdigest()


class Evidence(Callback):
    def __init__(self, args, cfg):
        self.args, self.cfg = args, cfg

    def on_data_init_start(self, context):
        expected = int(self.args.ergo_resume)
        if context.train_state.iteration != expected:
            raise RuntimeError(
                f"Expected initial iteration {expected}, got {context.train_state.iteration}"
            )
        (wrapped,) = context.model
        if not isinstance(wrapped, FullyShardedDataParallelV2):
            raise TypeError(f"Expected Megatron FSDP v2, got {type(wrapped)}")
        core = unwrap_model(wrapped)
        if type(core) is not HybridModel:
            raise TypeError(f"Expected native Core HybridModel, got {type(core)}")
        layers = core.decoder.physical_layers()
        pattern = "".join(core.decoder.layer_type_list)
        if pattern != self.args.hybrid_layer_pattern or len(layers) != len(pattern):
            raise ValueError(
                f"The actual split decoder disagrees with the requested pattern: {pattern}"
            )
        experts = [
            layer.mlp.experts
            for layer, symbol in zip(layers, pattern, strict=True)
            if symbol == "E"
        ]
        if not all(isinstance(unit, FsdpModule) for unit in (*layers, *experts)):
            raise RuntimeError(
                "MFSDP v2 must shard every physical Hybrid layer and every routed expert bank"
            )
        self.topology = {
            "model_class": f"{type(core).__module__}.{type(core).__qualname__}",
            "hybrid_layer_pattern": pattern,
            "sharded_hybrid_layers": len(layers),
            "sharded_expert_banks": len(experts),
            "recompute_group_layers": core.config.recompute_num_layers,
        }
        names = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
        if (
            platform.machine() != "aarch64"
            or len(names) != 4
            or any("GB200" not in name for name in names)
        ):
            raise RuntimeError(
                f"Expected a four-GB200 ARM64 node, got {platform.machine()} and {names}"
            )
        if self.args.ergo_release:
            bridge = AutoBridge.from_hf_pretrained(self.args.ergo_release)
            bridge.load_hf_weights(context.model)

    def on_train_step_start(self, context):
        self.iteration = context.train_state.iteration + 1
        self.sample = (
            context.train_state.consumed_train_samples + parallel_state.get_data_parallel_rank()
        )
        self.batch_sha256 = None
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        self.initial_bytes = torch.cuda.memory_allocated()
        self.start = time.monotonic()
        if self.iteration == 2:
            # The extra update is compared in memory. Suppress the second full
            # checkpoint on every worker after the common ancestor is durable.
            self.cfg.checkpoint.save = None
            # Compare the checkpoint that the control process just wrote with what
            # the freshly started worker restored, before any further computation.
            self.before = local_digest(context.model[0].state_dict_for_save_checkpoint().items())
            self.moments = optimizer_digest(context.optimizer)
            self.rng = rng_digest()
            self.counters = {k: v.item() for k, v in context.train_state.state_dict().items()}
            self.schedule = context.scheduler.state_dict()

    def record(self, batch):
        if self.batch_sha256 is not None:
            raise RuntimeError("Expected one document per replica and optimizer update")
        ids = batch["tokens"]
        if ids.shape != (1, self.args.seq_length) or int(batch["loss_mask"].sum()) != ids.numel():
            raise RuntimeError("Incomplete long-context document or loss mask")
        digest = hashlib.sha256(ids.numpy().tobytes())
        digest.update(batch["labels"].numpy().tobytes())
        self.batch_sha256 = digest.hexdigest()
        return batch

    def on_train_step_end(self, context):
        torch.cuda.synchronize()
        loss = float(context.loss_dict["lm loss"].item())
        grad = float(context.grad_norm)
        if context.skipped_iter or not math.isfinite(loss) or not math.isfinite(grad) or grad <= 0:
            raise RuntimeError(
                f"Invalid optimizer step {self.iteration}: {loss=}, {grad=}, skipped={context.skipped_iter}"
            )
        if self.batch_sha256 is None:
            raise RuntimeError("No long-context document consumed")
        result = {
            **self.topology,
            "step": self.iteration,
            "rank": dist.get_rank(),
            "loss": loss,
            "grad_norm": grad,
            "sample": self.sample,
            "sequence_length": self.args.seq_length,
            "input_sha256": self.batch_sha256,
            "seconds": time.monotonic() - self.start,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
            "initial_allocated_bytes": self.initial_bytes,
            "end_allocated_bytes": torch.cuda.memory_allocated(),
            "gpu_bytes": torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory,
            "cp": parallel_state.get_context_parallel_world_size(),
            "ep": parallel_state.get_expert_model_parallel_world_size(),
            "world_size": dist.get_world_size(),
            "stage": self.args.ergo_stage,
        }
        if self.iteration == 2:
            result["before_sha256"] = self.before
            result["adam_moments_sha256"] = self.moments
            result["rng_sha256"] = self.rng
            result["train_state"] = self.counters
            result["lr_schedule"] = self.schedule
            result["after_sha256"] = local_digest(
                context.model[0].state_dict_for_save_checkpoint().items()
            )
            result["updated_adam_sha256"] = optimizer_digest(context.optimizer)
        path = self.args.ergo_results / f"step-{self.iteration}-rank-{dist.get_rank()}.json"
        with path.open("x") as output:
            json.dump(result, output, sort_keys=True)

    def on_train_end(self, context):
        if not self.args.ergo_export_source:
            return
        from examples.bridge.ergo.compare import prepare_full_export

        run = self.args.ergo_results.parent
        export = run / "hf-export"
        # All metrics must be closed before rank zero compares the full set. Propagate
        # any failure to every worker before entering the collective HF save.
        dist.barrier()
        error = [None]
        if dist.get_rank() == 0:
            try:
                cleanup_job = (
                    os.environ["SLURM_JOB_ID"]
                    if self.args.ergo_remove_replayed_checkpoint
                    else None
                )
                prepare_full_export(
                    run,
                    self.args.ergo_export_source,
                    dist.get_world_size(),
                    cleanup_job_id=cleanup_job,
                )
            except Exception as exc:
                # Every rank must leave the same broadcast, including on a filesystem error.
                error[0] = f"{type(exc).__name__}: {exc}"
        dist.broadcast_object_list(error, src=0)
        if error[0] is not None:
            raise RuntimeError(f"Full-model export preflight failed: {error[0]}")
        bridge = AutoBridge.from_hf_pretrained(self.args.ergo_export_source)
        bridge.save_hf_pretrained(context.model, export, strict=True, distributed_save=True)
        dist.barrier()


def main():
    cfg, args = build_config()
    evidence = Evidence(args, cfg)

    def batches(_iteration, _previous):
        start = get_train_state().consumed_train_samples + parallel_state.get_data_parallel_rank()
        stride = parallel_state.get_data_parallel_world_size()
        return RerunDataIterator(
            evidence.record(document(start + n * stride, args.seq_length, cfg.model.vocab_size))
            for n in range(get_num_microbatches())
        )

    pretrain(
        cfg,
        None,
        ModelType.encoder_or_decoder,
        partial(forward_step, loss_func=build_loss_func(cfg)),
        next_train_iterator=batches,
        callbacks=[evidence],
    )
    parallel_state.destroy_model_parallel()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
