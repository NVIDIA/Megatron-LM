# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""DeepSeek-V3 (671B) pretraining using MLM config types and MLM's training loop.

The settings follow Bridge's deepseek_v3_pretrain_1024gpu_h100_bf16_config and
deepseek_v3_pretrain_256gpu_h100_bf16_32nodes_config at
7ba8133b3ea091f6a528d9b5c5d84b7315a7fa9d, adapted to native MLM config ownership.
No separate Bridge package is required. These are from-scratch mock training presets
with a 32000-token NullTokenizer, not the pretrained checkpoint's vocabulary. Model
weights are not downloaded. Constructing a recipe reads the Hugging Face model config of
deepseek-ai/DeepSeek-V3 (or its cached copy).

Launch with MLM's recipe runner on each of the 128 nodes, for example:

    MODULE=megatron.bridge.models.deepseek.deepseek_v3.recipes.h100.deepseek_v3
    python -m torch.distributed.run --nnodes=128 --nproc-per-node=8 --node-rank=<rank> \\
        --master-addr=<first node> --master-port=<port> examples/bridge/recipes/run_recipe.py \\
        --recipe $MODULE:deepseek_v3_pretrain_1024gpu_h100_bf16_config

Replace cfg.data and cfg.tokenizer together to train on tokenized real data.

Native configs carry no process environment. Bridge launches these recipes with the
variables below; export them before launching. The last three describe HybridEP's 8-GPU
NVLink domains on H100.

    NCCL_GRAPH_REGISTER=0 NCCL_NVLS_ENABLE=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    TORCH_NCCL_AVOID_RECORD_STREAMS=1 TORCH_NCCL_HIGH_PRIORITY=1
    NVTE_FWD_LAYERNORM_SM_MARGIN=20 NVTE_BWD_LAYERNORM_SM_MARGIN=20
    NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN=8 NVLINK_DOMAIN_SIZE=8 USE_MNNVL=0
"""

import torch

from megatron.bridge import AutoBridge
from megatron.bridge.models.common.recipes.common import _pretrain_common
from megatron.training.config import PretrainConfigContainer


def deepseek_v3_pretrain_1024gpu_h100_bf16_config() -> PretrainConfigContainer:
    """Return the DeepSeek-V3 mock pretraining recipe for 1024 H100 GPUs (TP2, PP16, EP64)."""
    cfg = _pretrain_common()
    cfg.model = AutoBridge.from_hf_pretrained("deepseek-ai/DeepSeek-V3").get_model_config()
    # Match Bridge's tokenizer-owned vocabulary policy for from-scratch pretraining.
    # MLM binds the padded tokenizer size during startup when model.vocab_size is unset.
    cfg.model.vocab_size = None
    cfg.model.seq_length = 4096
    transformer = cfg.model.transformer
    transformer.init_method_std = 0.006
    transformer.pipeline_dtype = torch.bfloat16
    transformer.tensor_model_parallel_size = 2
    transformer.sequence_parallel = True
    transformer.pipeline_model_parallel_size = 16
    # The first stage adds the embedding to 4 decoder layers, 14 stages hold 4 decoder layers
    # each, and the last stage holds the 61st decoder layer, MTP and the loss.
    transformer.pipeline_model_parallel_layout = (
        [["embedding"] + ["decoder"] * 4]
        + [["decoder"] * 4 for _ in range(14)]
        + [["decoder", "mtp", "loss"]]
    )
    transformer.expert_model_parallel_size = 64
    transformer.expert_tensor_parallel_size = 1
    transformer.moe_token_dispatcher_type = "flex"
    transformer.moe_flex_dispatcher_backend = "hybridep"
    transformer.moe_flex_dispatcher_num_sms = 16
    transformer.moe_shared_expert_overlap = False
    cfg.train.train_iters = 1_000_000
    cfg.train.global_batch_size = 4096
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
    cfg.ddp.grad_reduce_in_fp32 = False
    # Bridge's communication-overlap setup applies this bucket size at runtime when DP > 1.
    cfg.ddp.bucket_size = 128 * 1024 * 1024
    cfg.ddp.data_parallel_sharding_strategy = "no_shard"
    cfg.data.dataloader.num_workers = 8
    cfg.tokenizer.tokenizer_type = "NullTokenizer"
    cfg.tokenizer.vocab_size = 32000
    cfg.checkpoint.save_interval = 2000
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    return cfg


def deepseek_v3_pretrain_256gpu_h100_bf16_32nodes_config() -> PretrainConfigContainer:
    """Return the DeepSeek-V3 mock pretraining recipe for 256 H100 GPUs (TP2, PP8, EP32).

    Full activation recompute lets the model fit on 32 nodes.
    """
    cfg = _pretrain_common()
    cfg.model = AutoBridge.from_hf_pretrained("deepseek-ai/DeepSeek-V3").get_model_config()
    # Match Bridge's tokenizer-owned vocabulary policy for from-scratch pretraining.
    # MLM binds the padded tokenizer size during startup when model.vocab_size is unset.
    cfg.model.vocab_size = None
    cfg.model.seq_length = 4096
    transformer = cfg.model.transformer
    transformer.init_method_std = 0.006
    transformer.pipeline_dtype = torch.bfloat16
    transformer.tensor_model_parallel_size = 2
    transformer.sequence_parallel = True
    transformer.pipeline_model_parallel_size = 8
    # The first stage adds the embedding to 8 decoder layers, 6 stages hold 8 decoder layers
    # each, and the last stage holds the last 5 decoder layers, MTP and the loss.
    transformer.pipeline_model_parallel_layout = (
        [["embedding"] + ["decoder"] * 8]
        + [["decoder"] * 8 for _ in range(6)]
        + [["decoder"] * 5 + ["mtp", "loss"]]
    )
    transformer.expert_model_parallel_size = 32
    transformer.expert_tensor_parallel_size = 1
    transformer.moe_token_dispatcher_type = "flex"
    transformer.moe_flex_dispatcher_backend = "hybridep"
    transformer.moe_flex_dispatcher_num_sms = 16
    transformer.moe_shared_expert_overlap = False
    transformer.recompute_granularity = "full"
    transformer.recompute_method = "uniform"
    transformer.recompute_num_layers = 1
    cfg.train.train_iters = 1_000_000
    cfg.train.global_batch_size = 4096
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
    cfg.ddp.grad_reduce_in_fp32 = False
    # Bridge's communication-overlap setup applies this bucket size at runtime when DP > 1.
    cfg.ddp.bucket_size = 128 * 1024 * 1024
    cfg.ddp.data_parallel_sharding_strategy = "no_shard"
    cfg.data.dataloader.num_workers = 8
    cfg.tokenizer.tokenizer_type = "NullTokenizer"
    cfg.tokenizer.vocab_size = 32000
    cfg.checkpoint.save_interval = 2000
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    return cfg


__all__ = [
    "deepseek_v3_pretrain_1024gpu_h100_bf16_config",
    "deepseek_v3_pretrain_256gpu_h100_bf16_32nodes_config",
]
