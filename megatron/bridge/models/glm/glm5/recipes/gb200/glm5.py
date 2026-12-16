# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""GLM-5 and GLM-5.2 GB200 pretraining using MLM config types and MLM's training loop.

Each recipe follows the Megatron Bridge recipe of the same name at
d88be3081f5cc3ddeb3e7c62bb28cd758641a79f (``recipes/glm/gb200/glm5.py``), adapted to
native MLM config ownership. No separate Bridge package is required. These are bounded
from-scratch mock pretraining presets with the fused cuDNN DSA kernels. Model weights are not
downloaded: constructing a recipe reads the Hugging Face config of zai-org/GLM-5 or
zai-org/GLM-5.2 at the revision Bridge pins (or its cached copy). The GLM tokenizer loads at
startup from the repository's main branch, since MLM's TokenizerConfig has no revision field.

Launch with MLM's examples/bridge/recipes/run_recipe.py as shown in
megatron.bridge.models.glm.glm5.recipes.h100.glm5, with MODULE set to this module and --nnodes and
--nproc-per-node giving the GPU count in the recipe name.

Replace cfg.data and cfg.tokenizer together to train on tokenized real data.

Native configs carry no process environment. Bridge launches every recipe here with the
variables below; export them before launching.

    NCCL_GRAPH_REGISTER=0 NCCL_NVLS_ENABLE=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    TORCH_NCCL_AVOID_RECORD_STREAMS=1 TORCH_NCCL_HIGH_PRIORITY=1
"""

import torch

from megatron.bridge import AutoBridge
from megatron.bridge.models.common.recipes.common import _pretrain_common
from megatron.bridge.models.glm.glm5.glm5_config import glm_hybrid_pattern, split_glm_pattern
from megatron.training.config import PretrainConfigContainer


def glm52_pretrain_192gpu_gb200_bf16_config() -> PretrainConfigContainer:
    """Return the GLM-5.2 bounded pretraining recipe for 192 GB200 GPUs (TP1, PP6, EP32)."""
    cfg = _pretrain_common()
    cfg.model = AutoBridge.from_hf_pretrained(
        "zai-org/GLM-5.2", revision="4d67f66cc64d3219133b767c253b2ad1425c6c88"
    ).get_model_config()
    # Match Bridge's tokenizer-owned vocabulary policy for from-scratch pretraining.
    # MLM binds the padded tokenizer size during startup when model.vocab_size is unset.
    cfg.model.vocab_size = None
    cfg.model.seq_length = 4096
    # The last stage also hosts the MTP layer and both loss heads, and 16 decoder layers there
    # leave no room for NCCL buffers when training resumes with loaded optimizer state. Every
    # stage after the first starts on a layer that computes its own DSA top-k indices.
    cfg.model.hybrid_layer_pattern = split_glm_pattern(
        cfg.model.hybrid_layer_pattern, [14, 16, 12, 12, 12, 12]
    )
    transformer = cfg.model.transformer
    transformer.pipeline_dtype = torch.bfloat16
    transformer.pipeline_model_parallel_size = 6
    transformer.expert_model_parallel_size = 32
    transformer.expert_tensor_parallel_size = 1
    transformer.dsa_kernel_backend = "cudnn"
    transformer.mtp_num_layers = 1
    transformer.calculate_per_token_loss = True
    transformer.cross_entropy_loss_fusion = False
    transformer.moe_token_dispatcher_type = "alltoall"
    transformer.moe_flex_dispatcher_backend = None
    transformer.moe_shared_expert_overlap = False
    transformer.persist_layer_norm = True
    transformer.bias_activation_fusion = True
    transformer.recompute_granularity = "full"
    transformer.recompute_method = "uniform"
    transformer.recompute_num_layers = 1
    cfg.train.train_iters = 100
    cfg.train.global_batch_size = 1024
    cfg.train.micro_batch_size = 1
    cfg.train.manual_gc_interval = 10
    cfg.validation.eval_interval = 0
    cfg.validation.eval_iters = 0
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    cfg.optimizer.params_dtype = torch.bfloat16
    cfg.optimizer.use_precision_aware_optimizer = True
    cfg.optimizer.overlap_param_gather = False
    cfg.scheduler.lr_warmup_iters = 40
    # Bridge fixes the decay horizon when it builds the recipe, so overriding train_iters keeps it.
    cfg.scheduler.lr_decay_iters = 100
    cfg.ddp.grad_reduce_in_fp32 = False
    cfg.ddp.overlap_grad_reduce = False
    cfg.ddp.average_in_collective = False
    cfg.data.dataloader.num_workers = 8
    cfg.logger.log_interval = 1
    cfg.tokenizer.tokenizer_model = "zai-org/GLM-5.2"
    cfg.checkpoint.save_interval = 50
    cfg.checkpoint.load = None
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    return cfg


def glm5_pretrain_192gpu_gb200_bf16_config() -> PretrainConfigContainer:
    """Return the GLM-5 bounded pretraining recipe for 192 GB200 GPUs (TP1, PP6, EP32)."""
    cfg = _pretrain_common()
    cfg.model = AutoBridge.from_hf_pretrained(
        "zai-org/GLM-5", revision="4e6698ba8e85059d749020e3c4d2123719f23926"
    ).get_model_config()
    # Match Bridge's tokenizer-owned vocabulary policy for from-scratch pretraining.
    # MLM binds the padded tokenizer size during startup when model.vocab_size is unset.
    cfg.model.vocab_size = None
    cfg.model.seq_length = 4096
    # The last stage also hosts the MTP layer and both loss heads, and 16 decoder layers there
    # leave no room for NCCL buffers when training resumes with loaded optimizer state.
    cfg.model.hybrid_layer_pattern = split_glm_pattern(
        cfg.model.hybrid_layer_pattern, [14, 16, 12, 12, 12, 12]
    )
    transformer = cfg.model.transformer
    transformer.pipeline_dtype = torch.bfloat16
    transformer.pipeline_model_parallel_size = 6
    transformer.expert_model_parallel_size = 32
    transformer.expert_tensor_parallel_size = 1
    transformer.dsa_kernel_backend = "cudnn"
    transformer.mtp_num_layers = 1
    transformer.calculate_per_token_loss = True
    transformer.cross_entropy_loss_fusion = False
    transformer.moe_token_dispatcher_type = "alltoall"
    transformer.moe_flex_dispatcher_backend = None
    transformer.moe_shared_expert_overlap = False
    transformer.persist_layer_norm = True
    transformer.bias_activation_fusion = True
    transformer.recompute_granularity = "full"
    transformer.recompute_method = "uniform"
    transformer.recompute_num_layers = 1
    cfg.train.train_iters = 100
    cfg.train.global_batch_size = 1024
    cfg.train.micro_batch_size = 1
    cfg.train.manual_gc_interval = 10
    cfg.validation.eval_interval = 0
    cfg.validation.eval_iters = 0
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    cfg.optimizer.params_dtype = torch.bfloat16
    cfg.optimizer.use_precision_aware_optimizer = True
    cfg.optimizer.overlap_param_gather = False
    cfg.scheduler.lr_warmup_iters = 40
    # Bridge fixes the decay horizon when it builds the recipe, so overriding train_iters keeps it.
    cfg.scheduler.lr_decay_iters = 100
    cfg.ddp.grad_reduce_in_fp32 = False
    cfg.ddp.overlap_grad_reduce = False
    cfg.ddp.average_in_collective = False
    cfg.data.dataloader.num_workers = 8
    cfg.logger.log_interval = 1
    cfg.tokenizer.tokenizer_model = "zai-org/GLM-5"
    cfg.checkpoint.save_interval = 50
    cfg.checkpoint.load = None
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    return cfg


def glm52_proxy_pretrain_16gpu_gb200_bf16_config() -> PretrainConfigContainer:
    """Return the GLM-5.2 eight-layer proxy pretraining recipe for 16 GB200 GPUs (TP1, PP2, EP8).

    The proxy keeps GLM-5.2's layer widths, its 256-expert top-8 routing, DSA index sharing and
    the MTP layer, but only the first 8 of its 78 decoder layers: 3 dense and 5 MoE. DSA computes
    top-k indices in layers 0, 1, 2 and 6, and layers 3 to 5 and 7 reuse them, as in the full
    model. Warm-start it through ``checkpoint.pretrained_checkpoint`` from the same cut of the
    pinned checkpoint: decoder layers 0 to 7, the MTP layer renumbered as layer 8, the embedding
    and the output head, with ``num_hidden_layers`` set to 8. Every kept layer then sees the
    hidden states it was trained on. For that warm start the proxy keeps the checkpoint's
    154,880-row vocabulary instead of taking it from the tokenizer.
    """
    cfg = _pretrain_common()
    cfg.model = AutoBridge.from_hf_pretrained(
        "zai-org/GLM-5.2", revision="4d67f66cc64d3219133b767c253b2ad1425c6c88"
    ).get_model_config()
    cfg.model.seq_length = 4096
    # The second stage starts on layer 6, which computes its own DSA top-k indices, and also
    # hosts the MTP layer and both loss heads.
    cfg.model.hybrid_layer_pattern = split_glm_pattern(
        glm_hybrid_pattern(num_layers=8, first_k_dense_replace=3), [6, 2]
    )
    transformer = cfg.model.transformer
    transformer.pipeline_dtype = torch.bfloat16
    transformer.pipeline_model_parallel_size = 2
    transformer.expert_model_parallel_size = 8
    transformer.expert_tensor_parallel_size = 1
    transformer.dsa_kernel_backend = "cudnn"
    transformer.mtp_num_layers = 1
    transformer.calculate_per_token_loss = True
    transformer.cross_entropy_loss_fusion = False
    transformer.moe_token_dispatcher_type = "alltoall"
    transformer.moe_flex_dispatcher_backend = None
    transformer.moe_shared_expert_overlap = False
    transformer.persist_layer_norm = True
    transformer.bias_activation_fusion = True
    transformer.recompute_granularity = "full"
    transformer.recompute_method = "uniform"
    transformer.recompute_num_layers = 1
    cfg.train.train_iters = 100
    cfg.train.global_batch_size = 128
    cfg.train.micro_batch_size = 1
    cfg.train.manual_gc_interval = 10
    cfg.validation.eval_interval = 0
    cfg.validation.eval_iters = 0
    # The warm start's output head first adapts to layer-7 hidden states: a 3e-4 peak drives the
    # loss above 30 within 10 steps, while 3e-5 settles after a short rise during warmup.
    cfg.optimizer.lr = 3e-5
    cfg.optimizer.min_lr = 3e-6
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    cfg.optimizer.params_dtype = torch.bfloat16
    cfg.optimizer.use_precision_aware_optimizer = True
    cfg.optimizer.overlap_param_gather = False
    cfg.scheduler.lr_warmup_iters = 10
    # Bridge fixes the decay horizon when it builds the recipe, so overriding train_iters keeps it.
    cfg.scheduler.lr_decay_iters = 100
    cfg.ddp.grad_reduce_in_fp32 = False
    cfg.ddp.overlap_grad_reduce = False
    cfg.ddp.average_in_collective = False
    cfg.data.dataloader.num_workers = 8
    cfg.logger.log_interval = 1
    cfg.tokenizer.tokenizer_model = "zai-org/GLM-5.2"
    # A convergence check: one save of the 62B-parameter proxy with its optimizer state would
    # write about 0.9 TB.
    cfg.checkpoint.save = None
    cfg.checkpoint.load = None
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    return cfg


__all__ = [
    "glm5_pretrain_192gpu_gb200_bf16_config",
    "glm52_pretrain_192gpu_gb200_bf16_config",
    "glm52_proxy_pretrain_16gpu_gb200_bf16_config",
]
