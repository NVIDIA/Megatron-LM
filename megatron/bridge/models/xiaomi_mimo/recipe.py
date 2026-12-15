# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Early, unoptimized BSHD pretraining from a converted xiaomi-mimo text checkpoint.

Set XIAOMI_MIMO_HF_PATH to its HF config directory, XIAOMI_MIMO_CHECKPOINT to the converted
Megatron checkpoint and XIAOMI_MIMO_RUN_DIR to an output directory before launching.
This eight-GPU recipe uses synthetic text for basic training verification.
Replace data and tokenizer together for a real pretraining workload.
"""

import os
from pathlib import Path

import torch

from megatron.bridge import AutoBridge
from megatron.bridge.models.common.recipes.common import _pretrain_common
from megatron.training.config import PretrainConfigContainer


def pretrain_config() -> PretrainConfigContainer:
    """Return an early, unoptimized TP2/PP2/CP2/EP2 recipe."""
    source, checkpoint, output = (
        os.environ[key]
        for key in ("XIAOMI_MIMO_HF_PATH", "XIAOMI_MIMO_CHECKPOINT", "XIAOMI_MIMO_RUN_DIR")
    )
    cfg = _pretrain_common()
    cfg.model = AutoBridge.from_hf_pretrained(
        source, trust_remote_code=True, text_only=True
    ).get_model_config()
    t = cfg.model.transformer
    t.tensor_model_parallel_size = t.pipeline_model_parallel_size = 2
    t.context_parallel_size = t.expert_model_parallel_size = 2
    t.expert_tensor_parallel_size = 1
    t.sequence_parallel = True
    t.params_dtype = torch.bfloat16
    t.bf16 = True
    t.pipeline_dtype = torch.bfloat16
    cfg.model.seq_length = 256
    cfg.train.train_iters = 5
    cfg.train.global_batch_size = 8
    cfg.train.micro_batch_size = 1
    cfg.optimizer.params_dtype = torch.bfloat16
    cfg.optimizer.lr = 1e-5
    cfg.optimizer.min_lr = 1e-5
    cfg.optimizer.overlap_param_gather = False
    cfg.scheduler.lr_warmup_iters = 0
    cfg.scheduler.lr_decay_iters = 5
    cfg.ddp.overlap_grad_reduce = False
    cfg.ddp.data_parallel_sharding_strategy = "no_shard"
    cfg.data.dataset.sequence_length = 256
    cfg.data.dataloader.num_workers = 0
    cfg.tokenizer.tokenizer_type = "NullTokenizer"
    cfg.tokenizer.vocab_size = cfg.model.vocab_size
    cfg.checkpoint.load = None
    cfg.checkpoint.pretrained_checkpoint = checkpoint
    cfg.checkpoint.save = str(Path(output) / "checkpoints")
    cfg.checkpoint.save_interval = 5
    cfg.validation.eval_iters = 0
    cfg.validation.eval_interval = 100
    cfg.logger.log_interval = 1
    cfg.logger.tensorboard_dir = str(Path(output) / "tensorboard")
    return cfg
