# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Settings from NVIDIA-NeMo/Megatron-Bridge, Apache-2.0.
# https://github.com/NVIDIA-NeMo/Megatron-Bridge/tree/0ccde23a411049f90314d24d2ebb05a0b1cb753c/src/megatron/bridge/perf_recipes/deepseek

"""DeepSeek-V3 pretraining on 256 GB200 GPUs with PP4, VP4 and EP64."""

from megatron.bridge.models.deepseek.deepseek_v3.recipes.common import _nvl72_pretrain
from megatron.training.config import PretrainConfigContainer
from megatron.training.config.mixed_precision import (
    bf16_mixed,
    bf16_with_mxfp8_mixed,
    bf16_with_nvfp4_mixed,
)


def deepseek_v3_pretrain_256gpu_gb200_bf16_config(
    *, benchmark_mode: bool = False
) -> PretrainConfigContainer:
    """Use BF16 with Transformer Engine attention and router graphs."""
    return _nvl72_pretrain(
        benchmark_mode=benchmark_mode,
        precision=bf16_mixed(),
        pp=4,
        ep=64,
        recompute_modules=["mla_up_proj"],
    )


def deepseek_v3_pretrain_256gpu_gb200_fp8mx_config(
    *, benchmark_mode: bool = False
) -> PretrainConfigContainer:
    """Use MXFP8 with BF16 attention and MLA up-projection recomputation."""
    return _nvl72_pretrain(
        benchmark_mode=benchmark_mode,
        precision=bf16_with_mxfp8_mixed(),
        pp=4,
        ep=64,
        recompute_modules=["mla_up_proj"],
    )


def deepseek_v3_pretrain_256gpu_gb200_nvfp4_config(
    *, benchmark_mode: bool = False
) -> PretrainConfigContainer:
    """Use NVFP4 with MXFP8 attention and a captured optimizer step."""
    cfg = _nvl72_pretrain(
        benchmark_mode=benchmark_mode,
        precision=bf16_with_nvfp4_mixed(),
        pp=4,
        ep=64,
        recompute_modules=["mla_up_proj", "mlp"],
    )
    cfg.model.transformer.cuda_graph_use_single_mempool = True
    cfg.model.transformer.moe_paged_stash_buffer_size_factor_cuda = 1.1
    cfg.optimizer.optimizer_cuda_graph = True
    cfg.optimizer.store_param_remainders = False
    return cfg


def deepseek_v3_pretrain_256gpu_gb200_fp8mx_large_scale_config(
    *, benchmark_mode: bool = False
) -> PretrainConfigContainer:
    """Model large-scale MXFP8 training with four microbatches per rank."""
    cfg = deepseek_v3_pretrain_256gpu_gb200_fp8mx_config(benchmark_mode=benchmark_mode)
    cfg.train.global_batch_size = 256
    return cfg
