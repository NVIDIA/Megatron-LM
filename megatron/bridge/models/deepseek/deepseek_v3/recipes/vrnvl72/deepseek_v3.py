# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Settings from NVIDIA-NeMo/Megatron-Bridge, Apache-2.0.
# https://github.com/NVIDIA-NeMo/Megatron-Bridge/tree/0ccde23a411049f90314d24d2ebb05a0b1cb753c/src/megatron/bridge/perf_recipes/deepseek

"""DeepSeek-V3 pretraining on 256 VRNVL72 GPUs."""

from megatron.bridge.models.deepseek.deepseek_v3.recipes.gb300 import deepseek_v3 as gb300
from megatron.training.config import PretrainConfigContainer


def deepseek_v3_pretrain_256gpu_vrnvl72_bf16_config(
    *, benchmark_mode: bool = False
) -> PretrainConfigContainer:
    """Use the GB300 BF16 topology with the VRNVL72 launch environment."""
    return gb300.deepseek_v3_pretrain_256gpu_gb300_bf16_config(benchmark_mode=benchmark_mode)


def deepseek_v3_pretrain_256gpu_vrnvl72_fp8mx_config(
    *, benchmark_mode: bool = False
) -> PretrainConfigContainer:
    """Use Rubin MLA fusions, BF16 routing and MXFP8 backward combine."""
    cfg = gb300.deepseek_v3_pretrain_256gpu_gb300_fp8mx_config(benchmark_mode=benchmark_mode)
    transformer = cfg.model.transformer
    transformer.moe_flex_dispatcher_num_sms = 64
    transformer.moe_combine_bwd_dtype = "mxfp8"
    transformer.moe_router_dtype = None  # Route in the input dtype (BF16).
    transformer.moe_router_padding_for_quantization = True
    transformer.fused_residual_rmsnorm = True
    transformer.mla_down_proj_fusion = True
    transformer.use_fused_mla_kv_rope_quant = True
    transformer.use_grouped_gemm_for_shared_expert = True
    transformer.moe_shared_expert_glu_interleave_size = 32
    transformer.cuda_graph_warmup_steps = 2
    cfg.optimizer.optimizer_cuda_graph = True
    cfg.dist.use_gloo_process_groups = False
    cfg.data.dataloader.prefetch_factor = 32
    if benchmark_mode:
        cfg.train.manual_gc_interval = 500
        cfg.train.manual_gc_eval = False
        cfg.train.check_optimizer_step_success = False
    return cfg


def deepseek_v3_pretrain_256gpu_vrnvl72_nvfp4_config(
    *, benchmark_mode: bool = False
) -> PretrainConfigContainer:
    """Use the GB300 NVFP4 topology with the VRNVL72 launch environment."""
    return gb300.deepseek_v3_pretrain_256gpu_gb300_nvfp4_config(benchmark_mode=benchmark_mode)
