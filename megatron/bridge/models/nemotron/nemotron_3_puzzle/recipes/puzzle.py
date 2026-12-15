# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""BF16 pretraining for Nemotron Labs 3 Puzzle 75B-A9B on 16 GB200 GPUs."""

import torch

from megatron.bridge import AutoBridge
from megatron.bridge.models.common.recipes.common import _pretrain_common
from megatron.bridge.models.nemotron.nemotron_3_puzzle.puzzle_hf_pretrained import (
    puzzle_75b_a9b_config,
)
from megatron.core.transformer.enums import AttnBackend
from megatron.training.config import PretrainConfigContainer


def nemotron_3_puzzle_pretrain_16gpu_gb200_bf16_config() -> PretrainConfigContainer:
    """Train from scratch with EP16 in one NVLink domain and a fresh local architecture."""
    cfg = _pretrain_common()
    cfg.model = AutoBridge.from_hf_config(puzzle_75b_a9b_config()).get_model_config()
    cfg.model.seq_length = 2048
    transformer = cfg.model.transformer
    transformer.pipeline_dtype = torch.bfloat16
    transformer.expert_model_parallel_size = 16
    transformer.expert_tensor_parallel_size = 1
    transformer.moe_token_dispatcher_type = "flex"
    transformer.moe_flex_dispatcher_backend = "hybridep"
    transformer.moe_flex_dispatcher_num_sms = 16
    transformer.use_fused_weighted_squared_relu = True
    transformer.attention_backend = AttnBackend.fused
    transformer.cross_entropy_fusion_impl = "native"
    transformer.recompute_granularity = "full"
    transformer.recompute_method = "uniform"
    transformer.recompute_num_layers = 1

    cfg.train.train_iters = 20
    cfg.train.micro_batch_size = 1
    cfg.train.global_batch_size = 32
    cfg.optimizer.lr = 1.6e-3
    cfg.optimizer.min_lr = 1.6e-5
    cfg.optimizer.use_precision_aware_optimizer = True
    cfg.optimizer.log_num_zeros_in_grad = True
    cfg.scheduler.lr_decay_iters = 39735
    cfg.scheduler.lr_warmup_iters = 333
    cfg.ddp.grad_reduce_in_fp32 = False
    cfg.ddp.check_for_large_grads = True
    cfg.ddp.average_in_collective = False
    cfg.rng.te_rng_tracker = True

    cfg.data.dataset.sequence_length = cfg.model.seq_length
    cfg.data.dataset.split = "949,50,1"
    cfg.data.dataloader.num_workers = 8
    cfg.tokenizer.tokenizer_type = "GPT2BPETokenizer"
    cfg.tokenizer.padded_vocab_size = cfg.model.vocab_size
    cfg.checkpoint.save_interval = 10
    cfg.checkpoint.ckpt_assume_constant_structure = True
    cfg.checkpoint.dist_ckpt_strictness = "log_all"
    cfg.logger.log_interval = 1
    cfg.logger.log_memory_to_tensorboard = True
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    return cfg
