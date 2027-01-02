# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Settings from NVIDIA-NeMo/Megatron-Bridge, Apache-2.0.
# https://github.com/NVIDIA-NeMo/Megatron-Bridge/tree/0ccde23a411049f90314d24d2ebb05a0b1cb753c/src/megatron/bridge/perf_recipes/deepseek

"""DeepSeek-V3 pretraining on 256 GB300 GPUs."""

from megatron.bridge.models.deepseek.deepseek_v3.recipes.common import _nvl72_pretrain
from megatron.training.config import PretrainConfigContainer
from megatron.training.config.mixed_precision import (
    bf16_mixed,
    bf16_with_mxfp8_mixed,
    bf16_with_nvfp4_mixed,
)


def deepseek_v3_pretrain_256gpu_gb300_bf16_config(
    *, benchmark_mode: bool = False
) -> PretrainConfigContainer:
    """Use BF16 with selective expert activation recomputation."""
    return _nvl72_pretrain(
        benchmark_mode=benchmark_mode,
        precision=bf16_mixed(),
        pp=4,
        ep=64,
        recompute_modules=["moe_act"],
    )


def deepseek_v3_pretrain_256gpu_gb300_fp8mx_config(
    *, benchmark_mode: bool = False
) -> PretrainConfigContainer:
    """Use MXFP8 for attention and the output projection on PP2, VP8 and EP32."""
    precision = bf16_with_mxfp8_mixed()
    precision.fp8_dot_product_attention = True
    return _nvl72_pretrain(
        benchmark_mode=benchmark_mode, precision=precision, pp=2, ep=32, recompute_modules=[]
    )


def deepseek_v3_pretrain_256gpu_gb300_nvfp4_config(
    *, benchmark_mode: bool = False
) -> PretrainConfigContainer:
    """Use NVFP4 with the final stage dedicated to MTP and loss."""
    cfg = _nvl72_pretrain(
        benchmark_mode=benchmark_mode,
        precision=bf16_with_nvfp4_mixed(),
        pp=2,
        ep=32,
        recompute_modules=[],
    )
    cfg.model.transformer.pipeline_model_parallel_layout = "Et*5|(t*4|)*14mL"
    return cfg


def deepseek_v3_pretrain_256gpu_gb300_fp8mx_large_scale_config(
    *, benchmark_mode: bool = False
) -> PretrainConfigContainer:
    """Model large-scale MXFP8 training with four microbatches per rank."""
    precision = bf16_with_mxfp8_mixed()
    precision.fp8_dot_product_attention = True
    cfg = _nvl72_pretrain(
        benchmark_mode=benchmark_mode, precision=precision, pp=4, ep=64, recompute_modules=[]
    )
    cfg.train.global_batch_size = 256
    return cfg
