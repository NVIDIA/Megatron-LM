# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Qwen3.5/Qwen3.6-VL full pretraining for GB300 using MLM config types and MLM's training loop.

The settings follow Megatron Bridge's GB300 Qwen3.5-VL recipes of the same names at
c935cf1354b6b5e953b5fddc2d031e6237374be6. Every tower trains, on mock VLM data by default;
maintained launchers may select a real dataset without changing the execution policy. Launch
them as described in ``megatron.bridge.models.qwen.qwen35.recipes.h100.qwen35_vl``.

NCCL EP maps its buffers into every GPU a rank can see. Bridge makes only each rank's own GPU
visible; launch each rank with one visible GPU and set dist.external_gpu_device_mapping=true to
do the same.
"""

import torch

from megatron.bridge import AutoBridge
from megatron.bridge.data.builders.mock_vlm_sft import MockVLMSFTDatasetConfig
from megatron.bridge.models.common.recipes.common import _pretrain_common
from megatron.training.config import PretrainConfigContainer
from megatron.training.config.mixed_precision import bf16_mixed, bf16_with_mxfp8_mixed

_VLM_STEP = "megatron.training.forward_steps.vlm_step:forward_step"


def qwen35_vl_397b_a17b_pretrain_config() -> PretrainConfigContainer:
    """Return full pretraining for Qwen3.5/Qwen3.6-VL 397B-A17B on 64 GB300 GPUs.

    EP32 with the NCCL EP dispatcher (EP32 measured 43% faster than EP64; EP16 runs out of
    memory), scoped language CUDA graphs paired per Hybrid block, vision CUDA graphs padded to
    1029 patches (measured at MBS 1 over 30,720 DataComp samples), selective recompute of core
    attention and the GDN output norm, MBS 1, GBS 1024. The CuTe DSL fused grouped MLP rejects
    moe_act recompute.

    Bridge launches it with, in addition to the common variables, CUDA_DEVICE_MAX_CONNECTIONS=32,
    NCCL_EP_HT_EM_PULL_PUSH=1, NVTE_BWD_LAYERNORM_SM_MARGIN=20 and
    NVTE_FWD_LAYERNORM_SM_MARGIN=20.
    """
    cfg = _pretrain_common()
    hf_path = "Qwen/Qwen3.5-397B-A17B"
    cfg.model = AutoBridge.from_hf_pretrained(hf_path).get_model_config()
    cfg.model.seq_length = 4096
    cfg.model.vision_cuda_graph_impl = "transformer_engine"
    cfg.model.vision_cuda_graph_scope = ["attn", "mlp"]
    # A patch count per microbatch, measured for this batch shape; do not derive it.
    cfg.model.max_vision_cuda_graph_seq_length = 1029
    transformer = cfg.model.transformer
    transformer.calculate_per_token_loss = True
    transformer.expert_model_parallel_size = 32
    transformer.gdn_pre_gated_delta_rule_fusion = True
    transformer.moe_token_dispatcher_type = "flex"
    transformer.moe_flex_dispatcher_backend = "ncclep"
    # Device-side expert token counts: the legacy grouped MLP syncs them to the host every layer,
    # which NCCL EP's faster dispatch exposes as a CPU stall.
    transformer.moe_use_grouped_tensor = True
    transformer.moe_permute_fusion_into_hybridep = True
    transformer.moe_router_fusion = True
    transformer.batch_p2p_sync = False
    transformer.cuda_graph_impl = "transformer_engine"
    transformer.cuda_graph_modules = ["attn", "moe_router", "moe_preprocess"]
    # One graph per HF block instead of one per Hybrid position, plus graphs for the MTP layers.
    transformer.cuda_graph_pair_hybrid_layers = True
    transformer.recompute_granularity = "selective"
    transformer.recompute_modules = ["core_attn", "gdn_norm_out"]
    transformer.cross_entropy_fusion_impl = "te"
    cfg.train.global_batch_size = 1024
    cfg.train.micro_batch_size = 1
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    cfg.optimizer.overlap_param_gather = False
    cfg.optimizer.use_precision_aware_optimizer = True
    cfg.optimizer.exp_avg_dtype = torch.bfloat16
    cfg.optimizer.exp_avg_sq_dtype = torch.bfloat16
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
    cfg.mixed_precision = bf16_mixed()
    cfg.mixed_precision.grad_reduce_in_fp32 = False
    cfg.forward_step = _VLM_STEP
    return cfg


def qwen35_vl_35b_a3b_pretrain_16gpu_gb300_bf16_config() -> PretrainConfigContainer:
    """Return full pretraining for Qwen3.5/Qwen3.6-VL 35B-A3B on 16 GB300 GPUs.

    EP4 with the NCCL EP dispatcher (EP4 > EP8 > EP16 on real DataComp), scoped language CUDA
    graphs paired per Hybrid block, vision CUDA graphs padded to 3712 patches (measured at MBS 4
    over 30,720 DataComp samples; re-measure it for any other batch shape), selective recompute
    of core attention and the GDN output norm, MBS 4, GBS 2048.

    Bridge launches it with, in addition to the common variables, CUDA_DEVICE_MAX_CONNECTIONS=32,
    NCCL_EP_HT_EM_PULL_PUSH=1, NVTE_BWD_LAYERNORM_SM_MARGIN=0 and
    NVTE_FWD_LAYERNORM_SM_MARGIN=0.
    """
    cfg = _pretrain_common()
    hf_path = "Qwen/Qwen3.5-35B-A3B"
    cfg.model = AutoBridge.from_hf_pretrained(hf_path).get_model_config()
    cfg.model.seq_length = 4096
    cfg.model.vision_cuda_graph_impl = "transformer_engine"
    cfg.model.vision_cuda_graph_scope = ["attn", "mlp"]
    # A patch count per microbatch, measured for this batch shape; do not derive it.
    cfg.model.max_vision_cuda_graph_seq_length = 3712
    transformer = cfg.model.transformer
    transformer.expert_model_parallel_size = 4
    transformer.gdn_pre_gated_delta_rule_fusion = True
    transformer.moe_token_dispatcher_type = "flex"
    transformer.moe_flex_dispatcher_backend = "ncclep"
    # Device-side expert token counts: the legacy grouped MLP syncs them to the host every layer,
    # which NCCL EP's faster dispatch exposes as a CPU stall.
    transformer.moe_use_grouped_tensor = True
    transformer.moe_permute_fusion_into_hybridep = True
    transformer.moe_router_fusion = True
    transformer.batch_p2p_sync = False
    transformer.cuda_graph_impl = "transformer_engine"
    transformer.cuda_graph_modules = ["attn", "moe_router", "moe_preprocess"]
    # One graph per HF block instead of one per Hybrid position, plus graphs for the MTP layers.
    transformer.cuda_graph_pair_hybrid_layers = True
    transformer.recompute_granularity = "selective"
    transformer.recompute_modules = ["core_attn", "gdn_norm_out"]
    transformer.cross_entropy_fusion_impl = "te"
    cfg.train.global_batch_size = 2048
    cfg.train.micro_batch_size = 4
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    cfg.optimizer.overlap_param_gather = False
    cfg.optimizer.use_precision_aware_optimizer = True
    cfg.optimizer.exp_avg_dtype = torch.bfloat16
    cfg.optimizer.exp_avg_sq_dtype = torch.bfloat16
    cfg.scheduler.lr_decay_iters = 300000
    cfg.scheduler.lr_wsd_decay_iters = 300000
    cfg.ddp.overlap_grad_reduce = False
    # Bridge's communication-overlap setup uses 128M-element gradient buckets when DP > 1.
    cfg.ddp.bucket_size = 128 * 1024 * 1024
    cfg.data.dataset = MockVLMSFTDatasetConfig(
        seq_length=4096, hf_processor_path=hf_path, pad_to_max_length=True
    )
    cfg.data.dataloader.num_workers = 1
    cfg.data.dataloader.persistent_workers = False
    cfg.tokenizer.tokenizer_model = hf_path
    cfg.mixed_precision = bf16_mixed()
    cfg.mixed_precision.grad_reduce_in_fp32 = False
    cfg.forward_step = _VLM_STEP
    return cfg


def qwen35_vl_35b_a3b_pretrain_8gpu_gb300_fp8mx_library_config() -> PretrainConfigContainer:
    """Return MXFP8 full pretraining for Qwen3.5/Qwen3.6-VL 35B-A3B on eight GB300 GPUs.

    The 16-GPU recipe's layout, CUDA graphs, recompute and batch shape (MBS 4, GBS 2048) with
    MXFP8, Transformer Engine's CuTe DSL fused grouped MLP, cuDNN Gated DeltaNet and the HybridEP
    settings it was tuned with; data parallelism is 8 (expert data parallelism 2). The vision
    CUDA graph cap was measured with an image budget of 200,704 pixels at MBS 4; keep both, or
    re-measure it. Named ``_library`` because Bridge's mock-data benchmark recipe owns the plain
    name.

    Transformer Engine reads NVTE_CUTEDSL_FUSED_GROUPED_MLP once, when it is imported; without it
    the grouped GEMM silently runs unfused. Export it, with CUDA_DEVICE_MAX_CONNECTIONS=32,
    NCCL_EP_HT_EM_PULL_PUSH=1, NVTE_BWD_LAYERNORM_SM_MARGIN=0, NVTE_FWD_LAYERNORM_SM_MARGIN=0,
    NVTE_NORM_BWD_USE_CUDNN=1 and NVTE_NORM_FWD_USE_CUDNN=1 and the common variables, before
    launching.
    """
    cfg = qwen35_vl_35b_a3b_pretrain_16gpu_gb300_bf16_config()
    transformer = cfg.model.transformer
    # The CuTe DSL fused grouped MLP needs the op fuser and the 32-wide GLU interleave too.
    transformer.use_transformer_engine_op_fuser = True
    transformer.moe_mlp_glu_interleave_size = 32
    transformer.moe_flex_dispatcher_num_sms = 32
    # HybridEP's fused permute needs equal dispatch, combine and preprocessing chunk sizes.
    transformer.moe_permute_fusion_into_hybridep = False
    transformer.moe_hybridep_num_sms_preprocessing = 16
    transformer.overlap_dispatch_backward_with_experts_wgrad = True
    transformer.gdn_kernel_backend = "transformer_engine"
    cfg.mixed_precision = bf16_with_mxfp8_mixed()
    cfg.mixed_precision.grad_reduce_in_fp32 = False
    return cfg


__all__ = [
    "qwen35_vl_35b_a3b_pretrain_8gpu_gb300_fp8mx_library_config",
    "qwen35_vl_35b_a3b_pretrain_16gpu_gb300_bf16_config",
    "qwen35_vl_397b_a17b_pretrain_config",
]
