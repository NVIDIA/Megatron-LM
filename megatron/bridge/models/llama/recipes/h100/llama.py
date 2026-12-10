# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Llama 3 pretraining using MLM config types and MLM's training loop.

The settings follow Bridge's llama3_8b_pretrain_2gpu_h100_bf16_config at
d08b4895d3ddf091b1dd05a52a910c62b8283eb2, adapted to native MLM config ownership.
No separate Bridge package is required. This is a from-scratch mock training
preset with TP=1, CP=2 and a 32000-token NullTokenizer, not the pretrained
Llama checkpoint's vocabulary. Model weights are not downloaded.
Constructing the recipe reads the gated Hugging Face model config, so access
to meta-llama/Meta-Llama-3-8B (or its cached config) is required.

Replace cfg.data and cfg.tokenizer together to train on tokenized real data.
"""

import torch

from megatron.bridge import AutoBridge
from megatron.bridge.models.common.recipes.common import _pretrain_common
from megatron.training.config import PretrainConfigContainer


def llama3_8b_pretrain_config() -> PretrainConfigContainer:
    """Return the Llama 3 8B mock pretraining recipe as native MLM configuration."""
    cfg = _pretrain_common()
    cfg.model = AutoBridge.from_hf_pretrained("meta-llama/Meta-Llama-3-8B").get_model_config()
    # Match Bridge's tokenizer-owned vocabulary policy for from-scratch pretraining.
    # MLM binds the padded tokenizer size during startup when model.vocab_size is unset.
    cfg.model.vocab_size = None
    transformer = cfg.model.transformer
    # Use the shared bf16_mixed preset here once #10043 is available.
    transformer.bf16 = True
    transformer.params_dtype = torch.bfloat16
    transformer.tensor_model_parallel_size = 1
    transformer.context_parallel_size = 2
    transformer.sequence_parallel = False
    transformer.max_seq_length_per_sample = 8192
    transformer.cross_entropy_loss_fusion = True
    transformer.cross_entropy_fusion_impl = "te"
    transformer.attention_backend = None
    transformer.recompute_modules = None
    transformer.offload_modules = None
    cfg.train.train_iters = 1168251
    cfg.train.global_batch_size = 512
    cfg.train.micro_batch_size = 1
    cfg.validation.eval_interval = 2000
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    cfg.optimizer.params_dtype = torch.bfloat16
    cfg.scheduler.lr_warmup_iters = 2000
    cfg.ddp.data_parallel_sharding_strategy = "no_shard"
    cfg.data.dataset.sequence_length = 8192
    cfg.data.dataloader.num_workers = 8
    cfg.tokenizer.tokenizer_type = "NullTokenizer"
    cfg.tokenizer.vocab_size = 32000
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    return cfg
