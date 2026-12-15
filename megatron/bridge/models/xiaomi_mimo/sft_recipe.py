# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Early, unoptimized 128k THD text SFT with native checkpoint resume.

Required environment: XIAOMI_MIMO_HF_PATH (staged HF source), XIAOMI_MIMO_SFT_DATA (prepared
JSONL), XIAOMI_MIMO_TOKENIZER_PATH, XIAOMI_MIMO_TOKENIZER_METADATA, and XIAOMI_MIMO_RUN_DIR.
XIAOMI_MIMO_RESUME selects an existing native training checkpoint. All large inputs,
outputs and temporary storage belong on the training cluster.
"""

import os
from pathlib import Path

import torch

from megatron.bridge import AutoBridge
from megatron.bridge.models.common.recipes.common import _pretrain_common
from megatron.core.transformer.module import mark_keep_in_fp32
from megatron.training.config import PretrainConfigContainer
from megatron.training.datasets.sft_dataset import SFTDatasetConfig


def sft_config() -> PretrainConfigContainer:
    """Build a TP1/PP4/CP8/EP16 recipe for 64 GPUs; performance is unqualified."""
    source = os.environ["XIAOMI_MIMO_HF_PATH"]
    output = Path(os.environ["XIAOMI_MIMO_RUN_DIR"])
    resume = os.environ.get("XIAOMI_MIMO_RESUME")
    bridge = AutoBridge.from_hf_pretrained(
        source, trust_remote_code=True, text_only=True, local_files_only=True
    )
    cfg = _pretrain_common()
    cfg.model = bridge.get_model_config()
    t = cfg.model.transformer
    t.tensor_model_parallel_size = 1
    t.pipeline_model_parallel_size = 4
    t.context_parallel_size = 8
    t.expert_model_parallel_size = 16
    t.expert_tensor_parallel_size = 1
    t.sequence_parallel = False
    t.calculate_per_token_loss = True
    t.params_dtype = t.pipeline_dtype = torch.bfloat16
    t.bf16, t.fp16 = True, False
    t.recompute_granularity = "full"
    t.recompute_method = "uniform"
    t.recompute_num_layers = 1
    cfg.model.seq_length = 131072

    def prepare_model(models):
        # Preserve imported correction biases through the native BF16 wrapper.
        # The source freezes attention sinks; the builder already preserves them.
        for model in models:
            for module in model.modules():
                bias = getattr(module, "expert_bias", None)
                if bias is not None:
                    mark_keep_in_fp32(bias)
        if not resume:
            bridge.load_hf_weights(models)
        return models

    cfg.model.pre_wrap_hooks.append(prepare_model)
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    cfg.train.train_iters = 1000
    cfg.train.global_batch_size = 8
    cfg.train.micro_batch_size = 1
    cfg.optimizer.params_dtype = torch.bfloat16
    cfg.optimizer.lr = 1e-5
    cfg.optimizer.min_lr = 1e-6
    cfg.optimizer.overlap_param_gather = False
    cfg.scheduler.lr_warmup_iters = 20
    cfg.scheduler.lr_decay_iters = 1000
    cfg.ddp.overlap_grad_reduce = False
    cfg.ddp.average_in_collective = False
    cfg.ddp.data_parallel_sharding_strategy = "no_shard"
    cfg.data.dataset = SFTDatasetConfig(
        random_seed=1234,
        sequence_length=131072,
        blend=([os.environ["XIAOMI_MIMO_SFT_DATA"]], None),
        split="1,0,0",
        reset_attention_mask=False,
        reset_position_ids=False,
        eod_mask_loss=False,
        create_attention_mask=False,
        num_dataset_builder_threads=1,
    )
    cfg.data.dataloader.num_workers = 0
    cfg.tokenizer.tokenizer_type = "SFTTokenizer"
    # Preserve checkpoint rows, including source padding beyond tokenizer IDs.
    cfg.tokenizer.padded_vocab_size = cfg.model.vocab_size
    cfg.tokenizer.sft_tokenizer_prompt_format = "default"
    cfg.tokenizer.tokenizer_model = os.environ["XIAOMI_MIMO_TOKENIZER_PATH"]
    cfg.tokenizer.metadata_path = os.environ["XIAOMI_MIMO_TOKENIZER_METADATA"]
    cfg.checkpoint.load = resume
    cfg.checkpoint.exit_on_missing_checkpoint = bool(resume)
    cfg.checkpoint.pretrained_checkpoint = None
    cfg.checkpoint.finetune = False
    cfg.checkpoint.load_optim = cfg.checkpoint.load_rng = True
    cfg.checkpoint.save_optim = cfg.checkpoint.save_rng = True
    cfg.checkpoint.save = str(output / "checkpoints")
    cfg.checkpoint.save_interval = 100
    cfg.validation.eval_iters = 0
    cfg.validation.eval_interval = 1000
    cfg.logger.log_interval = 1
    cfg.logger.tensorboard_dir = str(output / "tensorboard")
    return cfg
