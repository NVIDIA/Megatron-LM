# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Run full-checkpoint Qwen4-Exp vision-language SFT with Megatron FSDP v2."""

import argparse
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist

from megatron.bridge import AutoBridge
from megatron.bridge.models.hf_pretrained.safe_config_loader import safe_load_config_with_retry
from megatron.core import parallel_state
from megatron.core.enums import ModelType
from megatron.core.num_microbatches_calculator import get_num_microbatches
from megatron.core.rerun_state_machine import RerunDataIterator
from megatron.training.argument_utils import pretrain_cfg_container_from_args
from megatron.training.arguments import parse_and_validate_args
from megatron.training.callbacks import Callback
from megatron.training.forward_steps.vlm_step import forward_step as vlm_forward_step
from megatron.training.global_vars import get_train_state, set_run_config
from megatron.training.training import pretrain, update_seqlen_stats_from_cu_seqlens

from .cp_config import Qwen4ExpContextParallelVLModelConfig
from .data import ChatPacks, load_processor


def _source_options(parser):
    parser.add_argument("--hf-model", default="Qwen/Qwen3.8-Flash-Next")
    parser.add_argument("--hf-revision")
    parser.add_argument("--hf-trust-remote-code", action="store_true")
    return parser


def _set_sft_schedule_horizon(args):
    # The shipped train launcher stops at step 3 and resumes for step 4.
    # Derive both phases' optimizer schedules from the complete run.
    if args.max_steps is None and args.lr_decay_iters is None:
        args.max_steps = max(4, args.train_iters)


def build_run(*, prepare=False):
    # Resolve the release first. The legacy checkpoint reader needs architecture
    # fields on the registered CLI namespace, even with a native model builder.
    probe = _source_options(argparse.ArgumentParser(add_help=False, allow_abbrev=False))
    source, _ = probe.parse_known_args()
    source_kwargs = dict(revision=source.hf_revision, trust_remote_code=source.hf_trust_remote_code)
    if prepare:
        bridge = AutoBridge.from_hf_pretrained(source.hf_model, text_only=False, **source_kwargs)
    else:
        # On resume the training weights live in DCP. Open only the release
        # config and processor so the HF weight shards need not be mounted.
        bridge = AutoBridge.from_hf_config(
            safe_load_config_with_retry(source.hf_model, **source_kwargs)
        )
        bridge.hf_model_revision = source.hf_revision
    release = bridge.get_model_config()

    def options(parser):
        _source_options(parser)
        parser.add_argument("--chat-jsonl", type=Path, required=not prepare)
        parser.set_defaults(
            num_layers=release.num_layers,
            num_attention_heads=release.num_attention_heads,
            hidden_size=release.hidden_size,
            kv_channels=release.kv_channels,
            num_query_groups=release.num_query_groups,
            group_query_attention=True,
            num_experts=release.num_moe_experts,
            moe_grouped_gemm=True,
            moe_ffn_hidden_size=release.moe_ffn_hidden_size,
            swiglu=True,
            seq_length=131072,
            max_position_embeddings=release.seq_length,
            is_hybrid_model=True,
            bf16=True,
            calculate_per_token_loss=True,
            context_parallel_size=8,
            expert_model_parallel_size=8,
            micro_batch_size=1,
            train_iters=3,
            lr=1.0e-5,
            min_lr=1.0e-5,
            lr_decay_style="constant",
            use_megatron_fsdp=True,
            megatron_fsdp_version=2,
            data_parallel_sharding_strategy="optim_grads_params",
            ckpt_format="fsdp_dtensor",
            megatron_fsdp_main_grads_dtype="fp32",
            gradient_accumulation_fusion=False,
            dataloader_type="external",
            save_interval=3,
            eval_iters=0,
            log_interval=1,
            log_throughput=True,
            tokenizer_type="NullTokenizer",
            vocab_size=release.vocab_size,
            distributed_backend="nccl",
        )
        return parser

    args = parse_and_validate_args(extra_args_provider=options)
    if not prepare:
        _set_sft_schedule_horizon(args)
    if (
        args.micro_batch_size != 1
        or args.tensor_model_parallel_size != 1
        or args.pipeline_model_parallel_size != 1
    ):
        raise ValueError("This recipe requires one packed row per microbatch and TP=PP=1")
    if (
        args.ckpt_format != "fsdp_dtensor"
        or not args.use_megatron_fsdp
        or args.megatron_fsdp_version != 2
    ):
        raise ValueError("This recipe requires fsdp_dtensor and Megatron FSDP v2")
    model = Qwen4ExpContextParallelVLModelConfig.from_release(
        release,
        context_parallel_size=args.context_parallel_size,
        expert_model_parallel_size=args.expert_model_parallel_size,
        seq_length=args.seq_length,
    )
    args.hybrid_layer_pattern = model.hybrid_layer_pattern
    args.padded_vocab_size = model.vocab_size
    cfg = pretrain_cfg_container_from_args(args, model)
    cfg.tokenizer.padded_vocab_size = model.vocab_size
    set_run_config(cfg)
    return bridge, cfg, args


def forward_step(data_iterator, model, return_schedule_plan=False):
    batch = next(data_iterator)
    update_seqlen_stats_from_cu_seqlens(batch["cu_seqlens_q"].cuda(non_blocking=True))
    return vlm_forward_step(iter((batch,)), model, return_schedule_plan)


class StepMetrics(Callback):
    """Report global real/supervised token throughput and maximum per-rank HBM."""

    def on_train_start(self, context):
        from .qsa import QSACoreAttention

        self.qsa = [
            m for chunk in context.model for m in chunk.modules() if isinstance(m, QSACoreAttention)
        ]

    def on_train_step_start(self, context):
        self.real_tokens = self.targets = self.max_document = 0
        self.sparse_before = [m.sparse_forward_count for m in self.qsa]
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        self.started = time.perf_counter()

    def record(self, batch):
        # The iterator holds CPU tensors. Replay reuses the recorded batch.
        self.real_tokens += int(batch["cu_seqlens_q"][-1])
        self.targets += int(batch["loss_mask"].sum())
        self.max_document = max(self.max_document, int(batch["cu_seqlens_q"].diff().max()))
        return batch

    def on_train_step_end(self, context):
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - self.started
        counts = torch.tensor([self.real_tokens, self.targets], dtype=torch.long, device="cuda")
        dist.all_reduce(counts, group=parallel_state.get_data_parallel_group())
        maxima = torch.tensor(
            [
                elapsed,
                torch.cuda.max_memory_allocated(),
                torch.cuda.max_memory_reserved(),
                self.max_document,
            ],
            dtype=torch.float64,
            device="cuda",
        )
        dist.all_reduce(maxima, op=dist.ReduceOp.MAX)
        # PP=1: every rank executes the complete layer stack. MIN across
        # ranks certifies sparse execution on every participating worker.
        sparse = sum(m.sparse_forward_count > n for m, n in zip(self.qsa, self.sparse_before))
        layers = torch.tensor(sparse, device="cuda")
        dist.all_reduce(layers, op=dist.ReduceOp.MIN)
        if dist.get_rank() == 0:
            seconds, allocated, reserved, longest = maxima.tolist()
            tokens, targets = counts.tolist()
            print(
                f"Qwen SFT step {context.train_state.iteration + 1}: real_tokens={tokens} "
                f"supervised_tokens={targets} max_real_document={int(longest)} sparse_layers_min={int(layers)} "
                f"real_tokens_per_second={tokens / seconds:.2f} "
                f"real_tokens_per_second_per_gpu={tokens / seconds / dist.get_world_size():.2f} "
                f"peak_allocated_GiB={allocated / 2**30:.2f} peak_reserved_GiB={reserved / 2**30:.2f}",
                flush=True,
            )


def require_cuda_or_help(*, prepare=False):
    if "-h" in sys.argv[1:] or "--help" in sys.argv[1:]:
        parser = _source_options(
            argparse.ArgumentParser(
                description="Prepare released Qwen4-Exp weights" if prepare else __doc__,
                epilog="Training also accepts Megatron optimizer, logging and checkpoint arguments.",
            )
        )
        parser.add_argument("--save", required=True, help="Output checkpoint directory")
        parser.add_argument("--context-parallel-size", type=int, default=8)
        parser.add_argument("--expert-model-parallel-size", type=int, default=8)
        parser.add_argument("--seq-length", type=int, default=131072)
        if not prepare:
            parser.add_argument("--pretrained-checkpoint", required=True)
            parser.add_argument("--chat-jsonl", required=True)
            parser.add_argument("--load", help="Training-state directory to resume")
            parser.add_argument("--train-iters", type=int, default=3)
        parser.print_help()
        raise SystemExit(0)
    if not torch.cuda.is_available():
        raise RuntimeError(
            "This recipe needs CUDA devices on each torchrun worker. Use the data module to prepare CPU fixtures."
        )


def main():
    require_cuda_or_help()
    _, cfg, args = build_run()
    if not args.save or not args.pretrained_checkpoint:
        raise ValueError("Provide --save and --pretrained-checkpoint to train from the release")
    if Path(args.pretrained_checkpoint).resolve() == Path(args.save).resolve():
        raise ValueError(
            "Keep prepared release weights and SFT training checkpoints in separate directories"
        )
    if not (Path(args.pretrained_checkpoint) / "latest_checkpointed_iteration.txt").is_file():
        raise ValueError("Prepared release checkpoint is missing its tracker")
    if not args.load:
        args.load = cfg.checkpoint.load = args.save
    processor = load_processor(
        args.hf_model, revision=args.hf_revision, trust_remote_code=args.hf_trust_remote_code
    )
    data = ChatPacks(args.chat_jsonl, processor, args.seq_length, args.context_parallel_size)

    metrics = StepMetrics()

    def next_iterator(iteration, current_iterator):
        # Megatron restores consumed_train_samples on resume. CP partners use
        # identical records; successive DP workers consume different packs.
        start = get_train_state().consumed_train_samples
        rank = parallel_state.get_data_parallel_rank()
        stride = parallel_state.get_data_parallel_world_size()
        return RerunDataIterator(
            (metrics.record(data[start + rank + i * stride]) for i in range(get_num_microbatches()))
        )

    pretrain(
        cfg,
        None,
        ModelType.encoder_or_decoder,
        forward_step,
        build_tokenizer=False,
        next_train_iterator=next_iterator,
        callbacks=[metrics],
    )


if __name__ == "__main__":
    main()
