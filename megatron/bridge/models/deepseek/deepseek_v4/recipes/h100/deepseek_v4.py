# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""DeepSeek-V4-Flash 32-GPU pretraining using MLM config types and MLM's training loop.

Each recipe follows the Megatron Bridge recipe of the same name at
965cea7700bcbdd59f488dcb53f78a223ff41631 (``recipes/deepseek/h100/deepseek_v4.py``),
adapted to native MLM config ownership. No separate Bridge package is required. These are
from-scratch mock training presets. Model weights are not downloaded: constructing a recipe
reads the Hugging Face config of deepseek-ai/DeepSeek-V4-Flash (or its cached copy).

As in Bridge, these are the hardware-agnostic DeepSeek-V4-Flash recipes (Bridge calls the BF16
one its Blackwell baseline), and they enable fused mHC only when built on a Blackwell GPU. The
MXFP8 (``fp8mx``) recipe needs Blackwell GPUs.

Launch with MLM's examples/bridge/recipes/run_recipe.py. On each of the 4 nodes, for example:

    MODULE=megatron.bridge.models.deepseek.deepseek_v4.recipes.h100.deepseek_v4
    python -m torch.distributed.run --nnodes=4 --nproc-per-node=8 --node-rank=<rank> \\
        --master-addr=<first node> --master-port=<port> \\
        examples/bridge/recipes/run_recipe.py \\
        --recipe $MODULE:deepseek_v4_flash_pretrain_32gpu_h100_bf16_config

Replace cfg.data and cfg.tokenizer together to train on tokenized real data.

Native configs carry no process environment. Bridge launches these recipes with the variables
below; export them before launching.

    NCCL_GRAPH_REGISTER=0 NCCL_NVLS_ENABLE=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    TORCH_NCCL_AVOID_RECORD_STREAMS=1 TORCH_NCCL_HIGH_PRIORITY=1

Bridge also turns on Megatron Core's experimental flag, which MLM's native configs do not
expose. For these recipes it only selects a Triton kernel for MoE router padding in the
all-to-all MXFP8 recipe, which pads the routing map the same way as the default path.
"""

import torch

from megatron.bridge import AutoBridge
from megatron.bridge.models.common.recipes.common import _pretrain_common
from megatron.bridge.models.deepseek.deepseek_v4.deepseek_v4_bridge import (
    deepseek_v4_supports_blackwell_fused_kernels,
    set_deepseek_v4_pipeline_model_parallel_layout,
)
from megatron.core.quantization.quant_config import RecipeConfig
from megatron.training.config import PretrainConfigContainer
from megatron.training.config.comm_overlap import CommOverlapConfig
from megatron.training.config.mixed_precision import bf16_with_mxfp8_mixed


def deepseek_v4_flash_pretrain_32gpu_h100_bf16_config() -> PretrainConfigContainer:
    """Return the DeepSeek-V4-Flash BF16 pretraining recipe for 32 GPUs (TP1, PP4, EP8)."""
    use_fused_mhc = deepseek_v4_supports_blackwell_fused_kernels()
    cfg = _pretrain_common()
    cfg.model = AutoBridge.from_hf_pretrained("deepseek-ai/DeepSeek-V4-Flash").get_model_config()
    transformer = cfg.model.transformer
    transformer.pipeline_dtype = torch.bfloat16
    transformer.pipeline_model_parallel_size = 4
    transformer.expert_model_parallel_size = 8
    transformer.expert_tensor_parallel_size = 1
    # Splits the attention/MoE block pairs over the pipeline stages in both the layout and the
    # hybrid layer pattern. Call it again after changing the pipeline sizes.
    set_deepseek_v4_pipeline_model_parallel_layout(cfg.model)
    transformer.attention_backend = None
    transformer.dsa_kernel_backend = "none"
    transformer.use_fused_mhc = use_fused_mhc
    # Fused mHC only supports eps outside the sqrt.
    transformer.mhc_norm_eps_inside_sqrt = not use_fused_mhc
    transformer.dsa_indexer_loss_coeff = 0.0
    transformer.moe_token_dispatcher_type = "alltoall"
    transformer.recompute_granularity = "selective"
    transformer.recompute_modules = ["moe_act", "mhc"]
    transformer.offload_modules = None
    cfg.train.train_iters = 1_000_000
    cfg.train.global_batch_size = 128
    cfg.train.micro_batch_size = 1
    cfg.train.manual_gc_interval = 5
    cfg.validation.eval_interval = 2000
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    cfg.optimizer.params_dtype = torch.bfloat16
    cfg.data.dataloader.num_workers = 8
    cfg.tokenizer.tokenizer_type = "NullTokenizer"
    cfg.tokenizer.vocab_size = cfg.model.vocab_size
    cfg.checkpoint.save_interval = 2000
    cfg.comm_overlap = CommOverlapConfig(tp_comm_overlap=False)
    cfg.comm_overlap.delay_wgrad_compute = False
    cfg.comm_overlap.overlap_moe_expert_parallel_comm = False
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    return cfg


def deepseek_v4_flash_pretrain_32gpu_h100_fp8mx_config() -> PretrainConfigContainer:
    """Return the DeepSeek-V4-Flash Adam + MXFP8 pretraining recipe for 32 GPUs (TP1, PP4, EP8)."""
    cfg = deepseek_v4_flash_pretrain_32gpu_h100_bf16_config()
    cfg.model.transformer.moe_router_padding_for_quantization = True
    # MXFP8 for every Transformer Engine linear in training, BF16 in validation and evaluation.
    cfg.model.transformer.quant_recipe = RecipeConfig.from_config_dict(
        {
            "configs": {
                "mxfp8_evaluate_bf16": {
                    "transformer_engine_config_type": "TEQuantizationParams",
                    "training_recipe": {"fp8_quantization_recipe": "mxfp8"},
                    "evaluation_recipe": {},
                }
            },
            "matchers": {
                "all_te_linears": {
                    "config": "mxfp8_evaluate_bf16",
                    "type": "glob",
                    "pattern": "*",
                    "enabled": True,
                }
            },
        }
    )
    cfg.optimizer.lr = 2.7e-4
    cfg.optimizer.min_lr = 2.7e-5
    cfg.optimizer.weight_decay = 0.1
    cfg.optimizer.adam_eps = 1e-20
    cfg.optimizer.use_precision_aware_optimizer = True
    cfg.optimizer.exp_avg_dtype = torch.bfloat16
    cfg.optimizer.exp_avg_sq_dtype = torch.bfloat16
    cfg.scheduler.lr_warmup_iters = 2000
    # Bridge fixes the decay horizon when it builds the recipe, so overriding train_iters keeps it.
    cfg.scheduler.lr_decay_iters = 1_000_000
    cfg.mixed_precision = bf16_with_mxfp8_mixed()
    cfg.mixed_precision.fp8_param_gather = False
    cfg.mixed_precision.reuse_grad_buf_for_mxfp8_param_ag = False
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    return cfg


def deepseek_v4_flash_pretrain_32gpu_h100_bf16_muon_config() -> PretrainConfigContainer:
    """Return the DeepSeek-V4-Flash BF16 Muon pretraining recipe for 32 GPUs (TP1, PP4, EP8).

    Muon runs without the distributed optimizer, as in Bridge.
    """
    cfg = deepseek_v4_flash_pretrain_32gpu_h100_bf16_config()
    cfg.optimizer.optimizer = "muon"
    cfg.optimizer.lr = 2.7e-4
    cfg.optimizer.min_lr = 2.7e-5
    cfg.optimizer.weight_decay = 0.1
    cfg.optimizer.adam_eps = 1e-20
    cfg.optimizer.use_distributed_optimizer = False
    cfg.optimizer.overlap_param_gather = False
    cfg.optimizer.muon_nesterov = True
    cfg.optimizer.muon_scale_mode = "unit_rms_norm"
    cfg.optimizer.muon_fp32_matmul_prec = "highest"
    cfg.optimizer.muon_tp_mode = "blockwise"
    cfg.optimizer.muon_extra_scale_factor = 0.2
    cfg.scheduler.lr_warmup_iters = 2000
    # Bridge fixes the decay horizon when it builds the recipe, so overriding train_iters keeps it.
    cfg.scheduler.lr_decay_iters = 1_000_000
    cfg.ddp.data_parallel_sharding_strategy = "no_shard"
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    return cfg


__all__ = [
    "deepseek_v4_flash_pretrain_32gpu_h100_bf16_config",
    "deepseek_v4_flash_pretrain_32gpu_h100_bf16_muon_config",
    "deepseek_v4_flash_pretrain_32gpu_h100_fp8mx_config",
]
