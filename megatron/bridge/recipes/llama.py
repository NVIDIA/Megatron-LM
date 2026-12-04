# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Llama 3 pretraining using MLM config types and MLM's training loop.

The architecture and training settings follow Bridge's Llama 3 8B BF16 recipe
(eea53e431a8b0b4e9c4f47a76784c6f3200c9a1f). No Bridge package is required.
This recipe keeps Llama 3's 128256-token architecture vocabulary. Mock data and
a NullTokenizer support from-scratch training without downloading weights.
Constructing the recipe reads the gated Hugging Face model config, so access
to meta-llama/Meta-Llama-3-8B (or its cached config) is required.

Replace cfg.data and cfg.tokenizer together to train on tokenized real data.
"""

import torch

from megatron.bridge import AutoBridge
from megatron.bridge.recipes.common import _pretrain_common
from megatron.core.datasets.gpt_dataset import MockGPTDataset
from megatron.training.config import PretrainConfigContainer


def llama3_8b_pretrain_config() -> PretrainConfigContainer:
    """Return the Llama 3 8B mock pretraining recipe as native MLM configuration."""
    cfg = _pretrain_common()
    cfg.model = AutoBridge.from_hf_pretrained("meta-llama/Meta-Llama-3-8B").get_model_config()
    transformer = cfg.model.transformer
    transformer.bf16 = True
    transformer.params_dtype = torch.bfloat16
    transformer.tensor_model_parallel_size = 2
    transformer.sequence_parallel = True
    transformer.max_seq_length_per_sample = 8192
    transformer.cross_entropy_loss_fusion = True
    transformer.cross_entropy_fusion_impl = "te"
    # Preserve this recipe's kernel and precision choices rather than Bridge defaults.
    transformer.apply_rope_fusion = False
    transformer.attention_softmax_in_fp32 = True
    transformer.bias_activation_fusion = False
    transformer.bias_dropout_fusion = False
    transformer.deallocate_pipeline_outputs = False
    transformer.gradient_accumulation_fusion = False
    transformer.masked_softmax_fusion = False
    transformer.persist_layer_norm = False
    cfg.train.train_iters = 1168251
    cfg.train.global_batch_size = 512
    cfg.train.micro_batch_size = 1
    cfg.validation.eval_interval = 2000
    cfg.optimizer.weight_decay = 0.033
    cfg.optimizer.params_dtype = torch.bfloat16
    cfg.scheduler.lr_warmup_iters = 2000
    cfg.scheduler.lr_wsd_decay_style = "exponential"
    cfg.scheduler.override_opt_param_scheduler = False
    cfg.ddp.use_distributed_optimizer = True
    cfg.ddp.overlap_param_gather = True
    cfg.data.dataset.sequence_length = 8192
    cfg.data.dataset_type = MockGPTDataset
    cfg.data.dataloader.num_workers = 8
    cfg.data.dataloader.dataloader_type = None
    cfg.tokenizer.tokenizer_type = "NullTokenizer"
    cfg.tokenizer.vocab_size = 128256
    cfg.logger.log_throughput = True
    # Keep this recipe's existing opt-in logging/checkpoint paths, not the common defaults.
    cfg.logger.tensorboard_dir = None
    cfg.logger.log_timers_to_tensorboard = False
    cfg.checkpoint.save = None
    cfg.checkpoint.load = None
    return cfg
