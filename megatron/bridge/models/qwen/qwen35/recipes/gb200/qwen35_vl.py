# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Qwen3.5-VL recipes for GB200 using MLM config types and MLM's training loop.

The settings follow Megatron Bridge's GB200 Qwen3.5-VL recipes of the same names at
c935cf1354b6b5e953b5fddc2d031e6237374be6. Each one starts from the H100 recipe that Bridge's
starts from (``megatron.bridge.models.qwen.qwen35.recipes.h100.qwen35_vl``) and changes only the
execution layout and run settings. Launch them as described there.
"""

from megatron.bridge.models.qwen.qwen35.recipes.h100.qwen35_vl import (
    qwen35_vl_27b_pretrain_16gpu_h100_bf16_mock_config,
    qwen35_vl_35b_a3b_peft_4gpu_h100_bf16_config,
    qwen35_vl_35b_a3b_sft_16gpu_h100_bf16_config,
)
from megatron.training.config import PretrainConfigContainer
from megatron.training.config.mixed_precision import bf16_mixed


def qwen35_vl_27b_pretrain_16gpu_gb200_bf16_mock_config() -> PretrainConfigContainer:
    """Return Qwen3.5-VL 27B language-and-projector pretraining for 16 GB200 GPUs.

    Keeps the H100 recipe's objective and trainable parameters on the measured GB200 layout:
    TP2 (memory headroom for cold Gated DeltaNet autotuning), PP1 (no pipeline bubbles) and
    MBS 2 without recompute; MBS 4 runs out of memory in the first language forward.
    Deterministic mode stays opt-in: it replaces the fused Gated DeltaNet kernels with a
    torch-native reference path. Bridge launches it with, in addition to the common variables,
    CUDA_DEVICE_MAX_CONNECTIONS=32, NVLINK_DOMAIN_SIZE=72, USE_MNNVL=1,
    NVTE_BWD_LAYERNORM_SM_MARGIN=20, NVTE_FWD_LAYERNORM_SM_MARGIN=20,
    NVTE_NORM_BWD_USE_CUDNN=1 and NVTE_NORM_FWD_USE_CUDNN=1.
    """
    cfg = qwen35_vl_27b_pretrain_16gpu_h100_bf16_mock_config()
    transformer = cfg.model.transformer
    transformer.tensor_model_parallel_size = 2
    transformer.pipeline_model_parallel_size = 1
    transformer.calculate_per_token_loss = True
    cfg.validation.eval_interval = 0
    cfg.validation.eval_iters = 0
    cfg.ddp.average_in_collective = False
    # Bridge's communication-overlap setup uses 128M-element gradient buckets when DP > 1.
    cfg.ddp.bucket_size = 128 * 1024 * 1024
    cfg.checkpoint.load = None
    cfg.checkpoint.save = None
    cfg.logger.log_interval = 1
    cfg.logger.log_throughput = True
    cfg.logger.tensorboard_dir = None
    cfg.dist.distributed_timeout_minutes = 30
    cfg.mixed_precision = bf16_mixed()
    cfg.mixed_precision.grad_reduce_in_fp32 = False
    return cfg


def qwen35_vl_35b_a3b_sft_8gpu_gb200_bf16_functional_config() -> PretrainConfigContainer:
    """Return Qwen3.5/Qwen3.6-VL 35B-A3B full SFT on CORD-v2 for bounded runs on eight GB200 GPUs.

    EP8 with the NCCL EP dispatcher, no recompute and no CUDA graphs, MBS 1: learned routing can
    concentrate enough tokens on one rank for MBS 2 to run out of memory in the
    full-vocabulary cross entropy. Real VLM batches compile several multimodal shapes, so cached
    blocks are released after every optimizer step. No validation and no checkpoints.

    Bridge launches it with, in addition to the common variables, CUDA_DEVICE_MAX_CONNECTIONS=32,
    NCCL_EP_HT_EM_PULL_PUSH=1, NVTE_BWD_LAYERNORM_SM_MARGIN=20, NVTE_FWD_LAYERNORM_SM_MARGIN=20,
    NVTE_NORM_BWD_USE_CUDNN=1 and NVTE_NORM_FWD_USE_CUDNN=1. NCCL EP also maps its buffers into
    every GPU a rank can see; Bridge makes only each rank's own GPU visible (launch each rank
    with one visible GPU and set dist.external_gpu_device_mapping=true to do the same).
    """
    cfg = qwen35_vl_35b_a3b_sft_16gpu_h100_bf16_config()
    transformer = cfg.model.transformer
    transformer.pipeline_model_parallel_size = 1
    transformer.num_layers_in_first_pipeline_stage = None
    transformer.num_layers_in_last_pipeline_stage = None
    transformer.moe_flex_dispatcher_backend = "ncclep"
    # Device-side expert token counts: the legacy grouped MLP syncs them to the host every layer,
    # which NCCL EP's faster dispatch exposes as a CPU stall.
    transformer.moe_use_grouped_tensor = True
    transformer.moe_flex_dispatcher_num_sms = 32
    transformer.moe_permute_fusion_into_hybridep = False
    transformer.high_priority_a2a_comm_stream = True
    transformer.recompute_granularity = None
    transformer.recompute_method = None
    transformer.recompute_num_layers = None
    cfg.rng.te_rng_tracker = False
    cfg.train.empty_unused_memory_level = 2
    cfg.validation.eval_interval = 0
    cfg.validation.eval_iters = 0
    cfg.ddp.check_for_large_grads = True
    cfg.data.dataset.do_validation = False
    cfg.data.dataset.pad_to_max_length = True
    cfg.checkpoint.load = None
    cfg.checkpoint.save = None
    cfg.logger.log_interval = 1
    cfg.logger.log_throughput = True
    cfg.logger.tensorboard_dir = None
    cfg.dist.distributed_timeout_minutes = 30
    cfg.mixed_precision.grad_reduce_in_fp32 = False
    return cfg


def qwen35_vl_35b_a3b_peft_8gpu_gb200_bf16_functional_config() -> PretrainConfigContainer:
    """Return Qwen3.5/Qwen3.6-VL 35B-A3B LoRA on CORD-v2 for bounded runs on eight GB200 GPUs.

    The four-GPU H100 LoRA recipe on the full-SFT functional recipe's layout: EP8 with the NCCL
    EP dispatcher, no recompute and no CUDA graphs, MBS 1, cached blocks released after every
    optimizer step, no validation and no adapter checkpoints.

    Bridge launches it with, in addition to the common variables, CUDA_DEVICE_MAX_CONNECTIONS=32,
    NCCL_EP_HT_EM_PULL_PUSH=1, NVTE_BWD_LAYERNORM_SM_MARGIN=20, NVTE_FWD_LAYERNORM_SM_MARGIN=20,
    NVTE_NORM_BWD_USE_CUDNN=1 and NVTE_NORM_FWD_USE_CUDNN=1. NCCL EP also maps its buffers into
    every GPU a rank can see; Bridge makes only each rank's own GPU visible (launch each rank
    with one visible GPU and set dist.external_gpu_device_mapping=true to do the same).
    """
    cfg = qwen35_vl_35b_a3b_peft_4gpu_h100_bf16_config()
    transformer = cfg.model.transformer
    transformer.tensor_model_parallel_size = 1
    transformer.expert_model_parallel_size = 8
    transformer.moe_token_dispatcher_type = "flex"
    transformer.moe_flex_dispatcher_backend = "ncclep"
    # Device-side expert token counts: the legacy grouped MLP syncs them to the host every layer,
    # which NCCL EP's faster dispatch exposes as a CPU stall.
    transformer.moe_use_grouped_tensor = True
    transformer.moe_flex_dispatcher_num_sms = 32
    transformer.high_priority_a2a_comm_stream = True
    transformer.recompute_granularity = None
    transformer.recompute_method = None
    transformer.recompute_num_layers = None
    cfg.train.empty_unused_memory_level = 2
    cfg.validation.eval_interval = 0
    cfg.validation.eval_iters = 0
    cfg.ddp.check_for_large_grads = True
    # Bridge's communication-overlap setup uses 128M-element gradient buckets when DP > 1.
    cfg.ddp.bucket_size = 128 * 1024 * 1024
    cfg.data.dataset.do_validation = False
    cfg.data.dataset.pad_to_max_length = True
    cfg.checkpoint.load = None
    cfg.checkpoint.save = None
    cfg.logger.log_interval = 1
    cfg.logger.log_throughput = True
    cfg.logger.tensorboard_dir = None
    cfg.dist.distributed_timeout_minutes = 30
    cfg.mixed_precision = bf16_mixed()
    cfg.mixed_precision.grad_reduce_in_fp32 = False
    return cfg


__all__ = [
    "qwen35_vl_27b_pretrain_16gpu_gb200_bf16_mock_config",
    "qwen35_vl_35b_a3b_sft_8gpu_gb200_bf16_functional_config",
    "qwen35_vl_35b_a3b_peft_8gpu_gb200_bf16_functional_config",
]
