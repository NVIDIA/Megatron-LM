# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Llama 3 pretraining using MLM config types and MLM's training loop.

The architecture and training settings follow Bridge's Llama 3 8B BF16 recipe
(eea53e431a8b0b4e9c4f47a76784c6f3200c9a1f). No Bridge package is required.
This recipe keeps Llama 3's 128256-token architecture vocabulary. Mock data and
a NullTokenizer support from-scratch training without downloading weights.

Replace cfg.data and cfg.tokenizer together to train on tokenized real data.
"""

import torch
import torch.nn.functional as F

from megatron.bridge.models.transformer_config import TransformerConfig
from megatron.bridge.recipes.common import _pretrain_common
from megatron.core.datasets.gpt_dataset import MockGPTDataset
from megatron.training.config import PretrainConfigContainer
from megatron.training.models.gpt import GPTModelConfig


def llama3_8b_pretrain_config() -> PretrainConfigContainer:
    """Return the Llama 3 8B mock pretraining recipe as native MLM configuration."""
    transformer = TransformerConfig(
        num_layers=32,
        hidden_size=4096,
        ffn_hidden_size=14336,
        num_attention_heads=32,
        num_query_groups=8,
        normalization="RMSNorm",
        layernorm_epsilon=1e-5,
        activation_func=F.silu,
        gated_linear_unit=True,
        add_bias_linear=False,
        attention_dropout=0.0,
        hidden_dropout=0.0,
        bf16=True,
        params_dtype=torch.bfloat16,
        tensor_model_parallel_size=2,
        sequence_parallel=True,
        max_seq_length_per_sample=8192,
        cross_entropy_loss_fusion=True,
        cross_entropy_fusion_impl="te",
    )
    cfg = _pretrain_common()
    cfg.model = GPTModelConfig(
        transformer=transformer,
        vocab_size=128256,
        seq_length=8192,
        position_embedding_type="rope",
        rotary_base=500000,
        share_embeddings_and_output_weights=False,
    )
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
