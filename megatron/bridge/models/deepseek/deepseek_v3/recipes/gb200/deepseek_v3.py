# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Adapted from NVIDIA-NeMo/Megatron-Bridge, Apache-2.0.
# Source: https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/0ccde23a411049f90314d24d2ebb05a0b1cb753c/src/megatron/bridge/perf_recipes/deepseek/gb200/deepseek_v3.py

"""DeepSeek-V3 (671B) pretraining on 256 GB200 GPUs with MLM config types and training loop.

Each recipe carries the parallelism, precision and kernel settings of the Megatron Bridge
performance recipe of the same name at 0ccde23a411049f90314d24d2ebb05a0b1cb753c
(``perf_recipes/deepseek/gb200/deepseek_v3.py``), adapted to native MLM config ownership.
All of them run PP4 x VPP4 with EP64. See the GB300 module (../gb300/deepseek_v3.py) for the
two modes of a recipe, what constructing one reads, and how to launch it.
"""

from megatron.bridge.models.common.recipes.common import with_launch_env
from megatron.bridge.models.deepseek.deepseek_v3.recipes.common import (
    CUDNN_NORM_ENV,
    DEEPSEEK_V3_ENV,
    FULL_ITERATION_ENV,
    FUSED_GROUPED_MLP_ENV,
    NVFP4_ENV,
    _deepseek_v3_common,
    _expert_comm_overlap,
    _full_iteration_cuda_graph,
    _fused_grouped_mlp,
    _paged_stash,
)
from megatron.training.config import PretrainConfigContainer
from megatron.training.config.mixed_precision import (
    MixedPrecisionConfig,
    bf16_mixed,
    bf16_with_mxfp8_mixed,
    bf16_with_nvfp4_mixed,
)

_GB200_ENV = {
    **DEEPSEEK_V3_ENV,
    **CUDNN_NORM_ENV,
    "NVTE_ALLOW_NONDETERMINISTIC_ALGO": 0,
    # GPUDirect RDMA on Grace: NCCL 2.25 reads the first name, NCCL 2.26 the second.
    "NCCL_NET_GDR_LEVEL": "PHB",
    "NCCL_NET_GDR_C2C": 1,
}
_FP8MX_ENV = {
    **_GB200_ENV,
    **FULL_ITERATION_ENV,
    **FUSED_GROUPED_MLP_ENV,
    "CUDNNFE_CLUSTER_OVERLAP_MARGIN": 8,
    "TORCH_NCCL_AVOID_RECORD_STREAMS": 0,
}


def _deepseek_v3_gb200_common(
    mixed_precision: MixedPrecisionConfig, benchmark_mode: bool
) -> PretrainConfigContainer:
    """Return the layout every GB200 recipe shares: PP4 x VPP4, EP64."""
    cfg = _deepseek_v3_common(mixed_precision, benchmark_mode)
    transformer = cfg.model.transformer
    transformer.pipeline_model_parallel_size = 4
    transformer.virtual_pipeline_model_parallel_size = 4
    transformer.expert_model_parallel_size = 64
    transformer.recompute_modules = ["mla_up_proj"]
    return cfg


# Capturing per-layer graphs with PP > 1 makes PyTorch print a C++ deprecation warning thousands
# of times per rank; the flood can stall ranks past the NCCL timeout.
@with_launch_env({**_GB200_ENV, "TORCH_CPP_LOG_LEVEL": "ERROR"})
def deepseek_v3_pretrain_256gpu_gb200_bf16_config(
    benchmark_mode: bool = False,
) -> PretrainConfigContainer:
    """Return the DeepSeek-V3 BF16 recipe for 256 GB200 GPUs."""
    cfg = _deepseek_v3_gb200_common(bf16_mixed(), benchmark_mode)
    cfg.model.transformer.cuda_graph_impl = "transformer_engine"
    cfg.model.transformer.cuda_graph_modules = ["attn", "moe_router", "moe_preprocess"]
    return cfg


@with_launch_env(_FP8MX_ENV)
def deepseek_v3_pretrain_256gpu_gb200_fp8mx_config(
    benchmark_mode: bool = False,
) -> PretrainConfigContainer:
    """Return the DeepSeek-V3 MXFP8 recipe for 256 GB200 GPUs."""
    cfg = _deepseek_v3_gb200_common(bf16_with_mxfp8_mixed(), benchmark_mode)
    cfg.model.transformer.fp8_output_proj = True
    _full_iteration_cuda_graph(cfg)
    _paged_stash(cfg)
    _expert_comm_overlap(cfg)
    _fused_grouped_mlp(cfg)
    return cfg


@with_launch_env(_FP8MX_ENV)
def deepseek_v3_pretrain_256gpu_gb200_fp8mx_large_scale_config(
    benchmark_mode: bool = False,
) -> PretrainConfigContainer:
    """Return the MXFP8 proxy of a larger run for 256 GB200 GPUs (GBS 256)."""
    cfg = deepseek_v3_pretrain_256gpu_gb200_fp8mx_config(benchmark_mode)
    cfg.train.global_batch_size = 256
    return cfg


@with_launch_env({**_GB200_ENV, **FULL_ITERATION_ENV, **FUSED_GROUPED_MLP_ENV, **NVFP4_ENV})
def deepseek_v3_pretrain_256gpu_gb200_nvfp4_config(
    benchmark_mode: bool = False,
) -> PretrainConfigContainer:
    """Return the DeepSeek-V3 NVFP4 recipe for 256 GB200 GPUs.

    The optimizer step is captured in a CUDA graph too.
    """
    cfg = _deepseek_v3_gb200_common(bf16_with_nvfp4_mixed(), benchmark_mode)
    cfg.mixed_precision.fp8_dot_product_attention = True
    transformer = cfg.model.transformer
    transformer.recompute_modules = ["mla_up_proj", "mlp"]
    transformer.mla_down_proj_fusion = True
    _full_iteration_cuda_graph(cfg)
    _paged_stash(cfg)
    transformer.moe_paged_stash_buffer_size_factor_cuda = 1.1
    _expert_comm_overlap(cfg)
    _fused_grouped_mlp(cfg)
    cfg.optimizer.optimizer_cuda_graph = True
    cfg.optimizer.store_param_remainders = False
    return cfg


__all__ = [
    "deepseek_v3_pretrain_256gpu_gb200_bf16_config",
    "deepseek_v3_pretrain_256gpu_gb200_fp8mx_config",
    "deepseek_v3_pretrain_256gpu_gb200_fp8mx_large_scale_config",
    "deepseek_v3_pretrain_256gpu_gb200_nvfp4_config",
]
