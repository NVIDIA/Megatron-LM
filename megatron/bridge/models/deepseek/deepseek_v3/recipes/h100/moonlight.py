# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Moonlight-16B-A3B pretraining using MLM config types and MLM's training loop.

The settings follow Bridge's Moonlight-16B H100 BF16 pretraining recipes of the same names at
7ba8133b3ea091f6a528d9b5c5d84b7315a7fa9d, adapted to native MLM config ownership.
No separate Bridge package is required. Moonlight uses the DeepSeek-V3 architecture without
a query LoRA. These are from-scratch mock training presets with a NullTokenizer over the
model's 163840-token vocabulary, as in Bridge. Model weights are not downloaded.
Constructing a recipe reads the Hugging Face model config of moonshotai/Moonlight-16B-A3B
at revision 476b36a473d4467f94469414bef6cee75c9c8172 (or its cached copy).

Launch with MLM's recipe runner, for example:

    MODULE=megatron.bridge.models.deepseek.deepseek_v3.recipes.h100.moonlight
    python -m torch.distributed.run --nproc-per-node=8 examples/bridge/recipes/run_recipe.py \\
        --recipe $MODULE:moonlight_16b_pretrain_8gpu_h100_bf16_config

Replace cfg.data and cfg.tokenizer together to train on tokenized real data.

Native configs carry no process environment. Bridge launches every recipe here with the
variables below; export them before launching. The 16-GPU recipes need more, listed in their
docstrings.

    NCCL_GRAPH_REGISTER=0 NCCL_NVLS_ENABLE=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    TORCH_NCCL_AVOID_RECORD_STREAMS=1 TORCH_NCCL_HIGH_PRIORITY=1
"""

import torch

from megatron.bridge import AutoBridge
from megatron.bridge.models.common.recipes.common import _pretrain_common
from megatron.training.config import PretrainConfigContainer


def moonlight_16b_pretrain_8gpu_h100_bf16_config() -> PretrainConfigContainer:
    """Return the Moonlight-16B-A3B mock pretraining recipe for 8 H100 GPUs (TP2, EP8)."""
    cfg = _pretrain_common()
    cfg.model = AutoBridge.from_hf_pretrained(
        "moonshotai/Moonlight-16B-A3B", revision="476b36a473d4467f94469414bef6cee75c9c8172"
    ).get_model_config()
    cfg.model.seq_length = 4096
    transformer = cfg.model.transformer
    transformer.pipeline_dtype = torch.bfloat16
    transformer.tensor_model_parallel_size = 2
    transformer.sequence_parallel = True
    transformer.expert_model_parallel_size = 8
    transformer.expert_tensor_parallel_size = 1
    transformer.recompute_granularity = "selective"
    cfg.train.train_iters = 500_000
    cfg.train.global_batch_size = 2048
    cfg.train.micro_batch_size = 1
    cfg.train.manual_gc_interval = 5
    cfg.validation.eval_interval = 2000
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    cfg.optimizer.params_dtype = torch.bfloat16
    cfg.optimizer.use_precision_aware_optimizer = True
    cfg.optimizer.main_grads_dtype = torch.bfloat16
    cfg.optimizer.exp_avg_dtype = torch.bfloat16
    cfg.optimizer.exp_avg_sq_dtype = torch.bfloat16
    cfg.scheduler.lr_warmup_iters = 2000
    # Bridge fixes the decay horizon when it builds the recipe, so overriding train_iters keeps it.
    cfg.scheduler.lr_decay_iters = 500_000
    cfg.ddp.grad_reduce_in_fp32 = False
    # Bridge's communication-overlap setup applies this bucket size at runtime when DP > 1.
    cfg.ddp.bucket_size = 128 * 1024 * 1024
    cfg.ddp.data_parallel_sharding_strategy = "no_shard"
    cfg.data.dataset.split = "99990,8,2"
    cfg.data.dataloader.num_workers = 8
    cfg.tokenizer.tokenizer_type = "NullTokenizer"
    cfg.tokenizer.vocab_size = cfg.model.vocab_size
    cfg.checkpoint.save_interval = 2000
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    return cfg


def moonlight_16b_pretrain_16gpu_h100_bf16_config() -> PretrainConfigContainer:
    """Return the bounded 100-step Moonlight-16B-A3B recipe for 16 H100 GPUs (TP1, EP8).

    GBS 1024 at MBS 2 with HybridEP flex dispatch and expert-parallel overlap. Each
    expert-parallel group stays inside one 8-GPU NVLink domain, so the two expert-data replicas
    dispatch no tokens across nodes.

    Besides the module's launch environment, Bridge also exports
    CUDA_DEVICE_MAX_CONNECTIONS=32 (expert-parallel overlap needs more than one),
    NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN=8, NUM_OF_TOKENS_PER_CHUNK_COMBINE_API=128,
    NVLINK_DOMAIN_SIZE=8, NVTE_FWD_LAYERNORM_SM_MARGIN=20, NVTE_BWD_LAYERNORM_SM_MARGIN=20
    and USE_MNNVL=0.
    """
    cfg = moonlight_16b_pretrain_8gpu_h100_bf16_config()
    transformer = cfg.model.transformer
    transformer.tensor_model_parallel_size = 1
    transformer.sequence_parallel = False
    transformer.recompute_granularity = None
    transformer.moe_router_fusion = True
    transformer.moe_token_dispatcher_type = "flex"
    transformer.moe_flex_dispatcher_backend = "hybridep"
    transformer.moe_flex_dispatcher_num_sms = 32
    transformer.moe_shared_expert_overlap = False
    transformer.high_priority_a2a_comm_stream = True
    transformer.overlap_moe_expert_parallel_comm = True
    transformer.delay_wgrad_compute = True
    # DDP must know too: it then reduces the delayed weight gradients from backward_dw().
    cfg.ddp.delay_wgrad_compute = True
    cfg.train.train_iters = 100
    cfg.train.global_batch_size = 1024
    cfg.train.micro_batch_size = 2
    cfg.scheduler.lr_warmup_iters = 40
    cfg.scheduler.lr_decay_iters = 100
    cfg.checkpoint.save_interval = 50
    cfg.checkpoint.load = None
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    return cfg


def moonlight_16b_pretrain_16gpu_h100_bf16_deterministic_config() -> PretrainConfigContainer:
    """Return the 16-GPU Moonlight-16B-A3B recipe with the settings bit-exact runs need.

    When ``deterministic_mode`` is set, MLM itself exports the deterministic NCCL, cuBLAS and
    Transformer Engine defaults (``megatron.training.determinism``) before the first kernel runs.
    """
    cfg = moonlight_16b_pretrain_16gpu_h100_bf16_config()
    transformer = cfg.model.transformer
    transformer.deterministic_mode = True
    transformer.cross_entropy_loss_fusion = False
    # Only the MoE aux-loss fusion is non-deterministic; fused TopK routing stays on.
    transformer.moe_router_aux_loss_fusion = False
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    return cfg


__all__ = [
    "moonlight_16b_pretrain_8gpu_h100_bf16_config",
    "moonlight_16b_pretrain_16gpu_h100_bf16_config",
    "moonlight_16b_pretrain_16gpu_h100_bf16_deterministic_config",
]
