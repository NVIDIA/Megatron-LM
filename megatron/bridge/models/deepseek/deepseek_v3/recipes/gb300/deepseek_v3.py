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
# Source: https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/0ccde23a411049f90314d24d2ebb05a0b1cb753c/src/megatron/bridge/perf_recipes/deepseek/gb300/deepseek_v3.py

"""DeepSeek-V3 (671B) pretraining on 256 GB300 GPUs with MLM config types and training loop.

Each recipe carries the parallelism, precision and kernel settings of the Megatron Bridge
performance recipe of the same name at 0ccde23a411049f90314d24d2ebb05a0b1cb753c
(``perf_recipes/deepseek/gb300/deepseek_v3.py``), adapted to native MLM config ownership.
Without arguments a recipe keeps the training settings of the 1024-GPU H100 recipe: a
from-scratch run on mock data with a 32000-token NullTokenizer. Replace cfg.data and
cfg.tokenizer together to train on tokenized real data. With benchmark_mode=True it becomes
the 50-step throughput measurement that Bridge ran (see _benchmark_common).

Model weights are not downloaded. Constructing a recipe reads the Hugging Face model config
of deepseek-ai/DeepSeek-V3 (or its cached copy).

Every recipe dispatches MoE tokens with NCCL EP and expects one visible GPU per rank.
examples/bridge/recipes/run_script.py arranges that and exports each recipe's launch_env;
examples/bridge/recipes/setup_experiment.py submits it to Slurm:

    python examples/bridge/recipes/setup_experiment.py --account <account> \\
        --partition <partition> --container-image <image> \\
        --model deepseek_v3 --system gb300 --dtype fp8mx --num-gpus 256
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
    bf16_mixed,
    bf16_with_mxfp8_mixed,
    bf16_with_nvfp4_mixed,
)

_FP8MX_ENV = {
    **DEEPSEEK_V3_ENV,
    **FULL_ITERATION_ENV,
    **FUSED_GROUPED_MLP_ENV,
    **CUDNN_NORM_ENV,
    "CUDNNFE_CLUSTER_OVERLAP_MARGIN": 8,
    "TORCH_NCCL_AVOID_RECORD_STREAMS": 0,
}


@with_launch_env(
    {
        **DEEPSEEK_V3_ENV,
        **CUDNN_NORM_ENV,
        # Capturing per-layer graphs with PP > 1 makes PyTorch print a C++ deprecation warning
        # thousands of times per rank; the flood can stall ranks past the NCCL timeout.
        "TORCH_CPP_LOG_LEVEL": "ERROR",
    }
)
def deepseek_v3_pretrain_256gpu_gb300_bf16_config(
    benchmark_mode: bool = False,
) -> PretrainConfigContainer:
    """Return the DeepSeek-V3 BF16 recipe for 256 GB300 GPUs (PP4, VPP4, EP64)."""
    cfg = _deepseek_v3_common(bf16_mixed(), benchmark_mode)
    transformer = cfg.model.transformer
    transformer.pipeline_model_parallel_size = 4
    transformer.virtual_pipeline_model_parallel_size = 4
    transformer.expert_model_parallel_size = 64
    transformer.recompute_modules = ["moe_act"]
    transformer.cuda_graph_impl = "transformer_engine"
    transformer.cuda_graph_modules = ["attn", "moe_router", "moe_preprocess"]
    return cfg


@with_launch_env(_FP8MX_ENV)
def deepseek_v3_pretrain_256gpu_gb300_fp8mx_config(
    benchmark_mode: bool = False,
) -> PretrainConfigContainer:
    """Return the DeepSeek-V3 MXFP8 recipe for 256 GB300 GPUs (PP2, VPP8, EP32)."""
    cfg = _deepseek_v3_common(bf16_with_mxfp8_mixed(), benchmark_mode)
    cfg.mixed_precision.fp8_dot_product_attention = True
    transformer = cfg.model.transformer
    transformer.pipeline_model_parallel_size = 2
    transformer.virtual_pipeline_model_parallel_size = 8
    transformer.expert_model_parallel_size = 32
    transformer.recompute_modules = []
    transformer.fp8_output_proj = True
    _full_iteration_cuda_graph(cfg)
    _paged_stash(cfg)
    _expert_comm_overlap(cfg)
    _fused_grouped_mlp(cfg)
    return cfg


@with_launch_env(_FP8MX_ENV)
def deepseek_v3_pretrain_256gpu_gb300_fp8mx_large_scale_config(
    benchmark_mode: bool = False,
) -> PretrainConfigContainer:
    """Return the MXFP8 proxy of a larger run for 256 GB300 GPUs (PP4, VPP4, EP64, GBS 256)."""
    cfg = deepseek_v3_pretrain_256gpu_gb300_fp8mx_config(benchmark_mode)
    cfg.model.transformer.pipeline_model_parallel_size = 4
    cfg.model.transformer.virtual_pipeline_model_parallel_size = 4
    cfg.model.transformer.expert_model_parallel_size = 64
    cfg.train.global_batch_size = 256
    return cfg


@with_launch_env(
    {
        **DEEPSEEK_V3_ENV,
        **FULL_ITERATION_ENV,
        **FUSED_GROUPED_MLP_ENV,
        **CUDNN_NORM_ENV,
        **NVFP4_ENV,
    }
)
def deepseek_v3_pretrain_256gpu_gb300_nvfp4_config(
    benchmark_mode: bool = False,
) -> PretrainConfigContainer:
    """Return the DeepSeek-V3 NVFP4 recipe for 256 GB300 GPUs (PP2, VPP8, EP32)."""
    cfg = _deepseek_v3_common(bf16_with_nvfp4_mixed(), benchmark_mode)
    cfg.mixed_precision.fp8_dot_product_attention = True
    transformer = cfg.model.transformer
    transformer.pipeline_model_parallel_size = 2
    transformer.virtual_pipeline_model_parallel_size = 8
    # The first stage takes the 61st decoder layer's place; the last holds only MTP and loss.
    transformer.pipeline_model_parallel_layout = "Et*5|(t*4|)*14mL"
    transformer.expert_model_parallel_size = 32
    transformer.recompute_modules = []
    transformer.mla_down_proj_fusion = True
    _full_iteration_cuda_graph(cfg)
    _paged_stash(cfg)
    _expert_comm_overlap(cfg)
    _fused_grouped_mlp(cfg)
    return cfg


__all__ = [
    "deepseek_v3_pretrain_256gpu_gb300_bf16_config",
    "deepseek_v3_pretrain_256gpu_gb300_fp8mx_config",
    "deepseek_v3_pretrain_256gpu_gb300_fp8mx_large_scale_config",
    "deepseek_v3_pretrain_256gpu_gb300_nvfp4_config",
]
