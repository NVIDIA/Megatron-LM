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
# Source: https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/0ccde23a411049f90314d24d2ebb05a0b1cb753c/src/megatron/bridge/perf_recipes/deepseek/vrnvl72/deepseek_v3.py

"""DeepSeek-V3 (671B) pretraining on 256 VRNVL72 GPUs with MLM config types and training loop.

Each recipe carries the parallelism, precision and kernel settings of the Megatron Bridge
performance recipe of the same name at 0ccde23a411049f90314d24d2ebb05a0b1cb753c
(``perf_recipes/deepseek/vrnvl72/deepseek_v3.py``), adapted to native MLM config ownership.
The BF16 and NVFP4 recipes are the GB300 configs with another launch environment. See the
GB300 module (../gb300/deepseek_v3.py) for the two modes of a recipe, what constructing one
reads, and how to launch it.
"""

from megatron.bridge.models.common.recipes.common import with_launch_env
from megatron.bridge.models.deepseek.deepseek_v3.recipes.common import (
    CUDNN_NORM_ENV,
    DEEPSEEK_V3_ENV,
    FULL_ITERATION_ENV,
    FUSED_GROUPED_MLP_ENV,
    NVFP4_ENV,
)
from megatron.bridge.models.deepseek.deepseek_v3.recipes.gb300.deepseek_v3 import (
    deepseek_v3_pretrain_256gpu_gb300_bf16_config,
    deepseek_v3_pretrain_256gpu_gb300_fp8mx_config,
    deepseek_v3_pretrain_256gpu_gb300_nvfp4_config,
)
from megatron.training.config import PretrainConfigContainer


@with_launch_env({**DEEPSEEK_V3_ENV, "NVTE_ALLOW_NONDETERMINISTIC_ALGO": 0})
def deepseek_v3_pretrain_256gpu_vrnvl72_bf16_config(
    benchmark_mode: bool = False,
) -> PretrainConfigContainer:
    """Return the DeepSeek-V3 BF16 recipe for 256 VRNVL72 GPUs (PP4, VPP4, EP64)."""
    return deepseek_v3_pretrain_256gpu_gb300_bf16_config(benchmark_mode)


@with_launch_env(
    {
        **DEEPSEEK_V3_ENV,
        **FULL_ITERATION_ENV,
        **FUSED_GROUPED_MLP_ENV,
        **CUDNN_NORM_ENV,
        "CUDNNFE_CLUSTER_OVERLAP_MARGIN": 8,
        # Per-group NCCL communicators, not a split of the world communicator for each group.
        "TORCH_DIST_USE_NCCL2": 0,
        # NCCL EP's SMs per phase and its fused dispatch preparation, as MLPerf sets them.
        "NCCL_EP_COMBINE_SMS": 24,
        "NCCL_EP_DISPATCH_SMS": 32,
        "NCCL_EP_HT_UNFUSED_SYNC": 1,
        "NCCL_EP_PREPROCESS_NUM_SMS": 80,
        "NCCL_EP_PROLOG_EPILOG_SMS": 148,
        "NCCL_EP_SHUFFLE_SMS": 128,
        "NVTE_EP_FUSED_PREPARE_DISPATCH": 1,
        # MLPerf reserves no SMs for the LayerNorm kernels.
        "NVTE_BWD_LAYERNORM_SM_MARGIN": 0,
        "NVTE_FWD_LAYERNORM_SM_MARGIN": 0,
        "NVTE_EXT_MARGIN_SM": 16,
        # cuDNN LayerNorm quantizes its own output to MXFP8.
        "NVTE_CUDNN_MXFP8_NORM_OUTPUT_IN_INPUT_DTYPE": 1,
        "NVTE_MXFP8_PER_TILE_SWIZZLE": 1,
        "NVTE_ALLOW_NONDETERMINISTIC_ALGO": 1,
    }
)
def deepseek_v3_pretrain_256gpu_vrnvl72_fp8mx_config(
    benchmark_mode: bool = False,
) -> PretrainConfigContainer:
    """Return the DeepSeek-V3 MXFP8 recipe for 256 VRNVL72 GPUs (PP2, VPP8, EP32).

    The GB300 MXFP8 recipe with the execution settings of the MLPerf DeepSeek-V3 benchmark on
    Rubin: MXFP8 gradients on the wire in backward combine, a router that runs in the model's
    dtype, more fusions, and an optimizer step captured in a CUDA graph. Its runtime settings
    (process groups, garbage collection, the optimizer-step check, prefetching) hold in both
    modes.
    """
    cfg = deepseek_v3_pretrain_256gpu_gb300_fp8mx_config(benchmark_mode)
    transformer = cfg.model.transformer
    transformer.moe_flex_dispatcher_num_sms = 64
    transformer.moe_combine_bwd_dtype = "mxfp8"
    # None runs the router in the dtype of its input, BF16 here.
    transformer.moe_router_dtype = None
    transformer.moe_router_padding_for_quantization = True
    transformer.fused_residual_rmsnorm = True
    transformer.mla_down_proj_fusion = True
    transformer.use_fused_mla_kv_rope_quant = True
    # The shared expert takes the same grouped SwiGLU path as the routed experts.
    transformer.use_grouped_gemm_for_shared_expert = True
    transformer.moe_shared_expert_glu_interleave_size = 32
    transformer.cuda_graph_warmup_steps = 2
    cfg.optimizer.optimizer_cuda_graph = True
    cfg.dist.use_gloo_process_groups = False
    cfg.train.manual_gc_interval = 500
    cfg.train.manual_gc_eval = False
    cfg.train.check_optimizer_step_success = False
    # A captured iteration replays only once all of its microbatches are loaded. PyTorch's
    # default of 2 batches per worker leaves most of a step to load on demand.
    cfg.data.dataloader.prefetch_factor = 32
    return cfg


@with_launch_env(
    {
        **DEEPSEEK_V3_ENV,
        **FULL_ITERATION_ENV,
        **FUSED_GROUPED_MLP_ENV,
        **NVFP4_ENV,
        "NVTE_ALLOW_NONDETERMINISTIC_ALGO": 1,
    }
)
def deepseek_v3_pretrain_256gpu_vrnvl72_nvfp4_config(
    benchmark_mode: bool = False,
) -> PretrainConfigContainer:
    """Return the DeepSeek-V3 NVFP4 recipe for 256 VRNVL72 GPUs (PP2, VPP8, EP32)."""
    return deepseek_v3_pretrain_256gpu_gb300_nvfp4_config(benchmark_mode)


__all__ = [
    "deepseek_v3_pretrain_256gpu_vrnvl72_bf16_config",
    "deepseek_v3_pretrain_256gpu_vrnvl72_fp8mx_config",
    "deepseek_v3_pretrain_256gpu_vrnvl72_nvfp4_config",
]
