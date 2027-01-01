# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Qwen3.5-VL recipes for GB200 using MLM config types and MLM's training loop.

The settings follow Megatron Bridge's GB200 Qwen3.5-VL recipes of the same names at
c935cf1354b6b5e953b5fddc2d031e6237374be6. See
``megatron.bridge.models.qwen.qwen35.recipes.h100.qwen35_vl`` for launch instructions.
"""

from megatron.bridge import AutoBridge
from megatron.bridge.data.builders.mock_vlm_sft import MockVLMSFTDatasetConfig
from megatron.bridge.models.common.recipes.common import _pretrain_common
from megatron.bridge.models.qwen.qwen35.recipes.h100.qwen35_vl import (
    qwen35_vl_35b_a3b_peft_4gpu_h100_bf16_config,
)
from megatron.training.config import PretrainConfigContainer
from megatron.training.config.mixed_precision import bf16_mixed


def qwen35_vl_27b_pretrain_16gpu_gb200_bf16_mock_config() -> PretrainConfigContainer:
    """Return Qwen3.5-VL 27B language-and-projector pretraining for 16 GB200 GPUs.

    The vision tower stays frozen. TP2 leaves memory for cold Gated DeltaNet autotuning.
    With PP1, MBS 2 fits without recompute. MBS 4 runs out of memory in the first language
    forward pass.

    Deterministic mode replaces the fused Gated DeltaNet kernels with a torch-native reference
    path. Bridge launches this recipe with the common variables and
    CUDA_DEVICE_MAX_CONNECTIONS=32, NVLINK_DOMAIN_SIZE=72, USE_MNNVL=1,
    NVTE_BWD_LAYERNORM_SM_MARGIN=20, NVTE_FWD_LAYERNORM_SM_MARGIN=20,
    NVTE_NORM_BWD_USE_CUDNN=1 and NVTE_NORM_FWD_USE_CUDNN=1.
    """
    cfg = _pretrain_common()
    hf_path = "Qwen/Qwen3.5-27B"
    cfg.model = AutoBridge.from_hf_pretrained(hf_path).get_model_config()
    # Match Bridge's tokenizer-owned vocabulary. MLM binds the padded tokenizer size at startup.
    cfg.model.vocab_size = None
    cfg.model.seq_length = 4096
    cfg.model.freeze_vision_model = True
    transformer = cfg.model.transformer
    transformer.tensor_model_parallel_size = 2
    transformer.pipeline_model_parallel_size = 1
    transformer.gdn_pre_gated_delta_rule_fusion = True
    transformer.cross_entropy_fusion_impl = "te"
    transformer.calculate_per_token_loss = True
    cfg.validation.eval_interval = 0
    cfg.validation.eval_iters = 0
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    cfg.optimizer.overlap_param_gather = False
    cfg.scheduler.lr_decay_iters = 300000
    cfg.scheduler.lr_wsd_decay_iters = 300000
    cfg.ddp.overlap_grad_reduce = False
    cfg.ddp.average_in_collective = False
    # Bridge's communication-overlap setup uses 128M-element gradient buckets when DP > 1.
    cfg.ddp.bucket_size = 128 * 1024 * 1024
    cfg.data.dataset = MockVLMSFTDatasetConfig(
        seq_length=4096, hf_processor_path=hf_path, pad_to_max_length=True
    )
    cfg.data.dataloader.num_workers = 1
    cfg.data.dataloader.persistent_workers = False
    cfg.tokenizer.tokenizer_model = hf_path
    cfg.checkpoint.load = None
    cfg.checkpoint.save = None
    cfg.logger.log_interval = 1
    cfg.logger.log_throughput = True
    cfg.logger.tensorboard_dir = None
    cfg.dist.distributed_timeout_minutes = 30
    cfg.mixed_precision = bf16_mixed()
    cfg.mixed_precision.grad_reduce_in_fp32 = False
    cfg.forward_step = "megatron.training.forward_steps.vlm_step:forward_step"
    return cfg


def qwen35_vl_35b_a3b_peft_8gpu_gb200_bf16_functional_config() -> PretrainConfigContainer:
    """Return Qwen3.5/Qwen3.6-VL 35B-A3B LoRA on CORD-v2 for bounded runs on eight GB200 GPUs.

    This uses the four-GPU H100 LoRA recipe with EP8, the NCCL EP dispatcher, MBS 1 and
    no recompute or CUDA graphs. It releases cached blocks after each optimizer step and
    skips validation and adapter checkpoints.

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
    "qwen35_vl_35b_a3b_peft_8gpu_gb200_bf16_functional_config",
]
