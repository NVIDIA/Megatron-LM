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

# Adapted from NVIDIA-NeMo/Megatron-Bridge, Apache-2.0. Sources:
# https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/0ccde23a411049f90314d24d2ebb05a0b1cb753c/src/megatron/bridge/perf_recipes/deepseek/common.py
# (shared model settings and the full-iteration CUDA graph helpers),
# https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/0ccde23a411049f90314d24d2ebb05a0b1cb753c/src/megatron/bridge/perf_recipes/_common.py
# (NCCL EP dispatcher; RoPE fusion, gradient reduction precision and
# garbage-collection interval of _benchmark_common) and
# https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/0ccde23a411049f90314d24d2ebb05a0b1cb753c/src/megatron/bridge/perf_recipes/deepseek/gb300/deepseek_v3.py
# (pipeline layout and launch environment values).

"""Settings shared by the DeepSeek-V3 256-GPU recipes for GB200, GB300 and VRNVL72."""

import torch

from megatron.bridge import AutoBridge
from megatron.bridge.models.common.recipes.common import _benchmark_common, _pretrain_common
from megatron.training.config import PretrainConfigContainer
from megatron.training.config.comm_overlap import CommOverlapConfig
from megatron.training.config.mixed_precision import MixedPrecisionConfig

# Process environment of every recipe built on _deepseek_v3_common.
DEEPSEEK_V3_ENV = {
    "CUDA_DEVICE_MAX_CONNECTIONS": 32,
    "NCCL_GRAPH_REGISTER": 0,
    "NCCL_NVLS_ENABLE": 0,
    # NCCL EP's pull/push dispatch mode.
    "NCCL_EP_HT_EM_PULL_PUSH": 1,
    "NVTE_BWD_LAYERNORM_SM_MARGIN": 20,
    "NVTE_FWD_LAYERNORM_SM_MARGIN": 20,
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    "TORCH_NCCL_AVOID_RECORD_STREAMS": 1,
    "TORCH_NCCL_HIGH_PRIORITY": 1,
}
# The launch environment that goes with _full_iteration_cuda_graph.
FULL_ITERATION_ENV = {
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True,graph_capture_record_stream_reuse:True"
}
# The launch environment that goes with _fused_grouped_mlp. Transformer Engine reads it once,
# when it is imported.
FUSED_GROUPED_MLP_ENV = {"NVTE_CUTEDSL_FUSED_GROUPED_MLP": 1}
# The launch environment of the NVFP4 recipes: attention runs in MXFP8.
NVFP4_ENV = {
    "NVTE_DPA_FP8_FORMAT": "E4M3",
    "NVTE_DPA_FP8_RECIPE": "MXFP8BlockScaling",
    "NVTE_USE_FAST_MATH": 1,
}
CUDNN_NORM_ENV = {"NVTE_NORM_BWD_USE_CUDNN": 1, "NVTE_NORM_FWD_USE_CUDNN": 1}


def _deepseek_v3_common(
    mixed_precision: MixedPrecisionConfig, benchmark_mode: bool
) -> PretrainConfigContainer:
    """Return DeepSeek-V3 (671B) with what the 256-GPU NCCL EP recipes share.

    The training settings are those of the 1024-GPU H100 recipe (h100/deepseek_v3.py); the
    dispatcher, fusions and 16-stage pipeline layout are tuned for throughput and stay on in
    both modes, as does whatever a recipe sets after this call. benchmark_mode=True then
    applies _benchmark_common and keeps the checkpoint's vocabulary size, so the embedding and
    output layers keep their real shape.
    """
    cfg = _pretrain_common()
    cfg.model = AutoBridge.from_hf_pretrained("deepseek-ai/DeepSeek-V3").get_model_config()
    cfg.model.seq_length = 4096
    transformer = cfg.model.transformer
    transformer.init_method_std = 0.006
    # 16 virtual stages (PP4 x VPP4 or PP2 x VPP8): the embedding with 4 decoder layers, 14
    # stages of 4 decoder layers, then the 61st decoder layer with MTP and the loss.
    transformer.pipeline_model_parallel_layout = "Et*4|(t*4|)*14tmL"
    transformer.expert_tensor_parallel_size = 1
    transformer.moe_token_dispatcher_type = "flex"
    transformer.moe_flex_dispatcher_backend = "ncclep"
    transformer.moe_flex_dispatcher_num_sms = 32
    transformer.moe_shared_expert_overlap = False
    # Keeps the expert token counts on the device. The legacy grouped MLP reads them back to
    # the host in every layer.
    transformer.moe_use_grouped_tensor = True
    transformer.moe_router_fusion = True
    transformer.apply_rope_fusion = True
    transformer.recompute_granularity = "selective"
    cfg.mixed_precision = mixed_precision
    cfg.mixed_precision.grad_reduce_in_fp32 = False
    cfg.comm_overlap = CommOverlapConfig(
        tp_comm_overlap=False,
        overlap_grad_reduce=True,
        overlap_moe_expert_parallel_comm=False,
        delay_wgrad_compute=False,
    )
    cfg.train.train_iters = 1_000_000
    cfg.train.global_batch_size = 4096
    cfg.train.micro_batch_size = 1
    # Bridge's benchmark collects garbage every 100 iterations, so never within its 50 steps.
    cfg.train.manual_gc_interval = 100 if benchmark_mode else 5
    cfg.validation.eval_interval = 2000
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    cfg.optimizer.use_precision_aware_optimizer = True
    cfg.optimizer.main_grads_dtype = torch.bfloat16
    cfg.optimizer.exp_avg_dtype = torch.bfloat16
    cfg.optimizer.exp_avg_sq_dtype = torch.bfloat16
    cfg.scheduler.lr_warmup_iters = 2000
    cfg.ddp.data_parallel_sharding_strategy = "no_shard"
    cfg.data.dataloader.num_workers = 8
    cfg.tokenizer.tokenizer_type = "NullTokenizer"
    cfg.tokenizer.vocab_size = 32000
    cfg.checkpoint.save_interval = 2000
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    if benchmark_mode:
        _benchmark_common(cfg)
    else:
        # Training takes its vocabulary from the tokenizer: MLM binds the padded tokenizer size
        # during startup when model.vocab_size is unset.
        cfg.model.vocab_size = None
    return cfg


def _full_iteration_cuda_graph(cfg: PretrainConfigContainer) -> None:
    """Capture each training iteration in one CUDA graph."""
    cfg.model.transformer.cuda_graph_impl = "full_iteration"
    cfg.model.transformer.cuda_graph_modules = []


def _paged_stash(cfg: PretrainConfigContainer) -> None:
    """Give expert dispatch the static shapes a captured iteration needs.

    Each expert rank receives into a fixed token budget, and the expert activations kept for
    backward go to paged buffers. A step that exceeds the budget is run again without it, so no
    token is dropped.
    """
    transformer = cfg.model.transformer
    transformer.moe_expert_rank_capacity_factor = 1.5
    transformer.moe_paged_stash = True
    transformer.moe_paged_stash_buffer_size_factor_cuda = 1.2
    transformer.moe_paged_stash_buffer_size_factor_cpu = 1.0


def _expert_comm_overlap(cfg: PretrainConfigContainer) -> None:
    """Overlap expert dispatch and combine with compute (combined 1F1B schedule)."""
    cfg.comm_overlap.overlap_moe_expert_parallel_comm = True
    cfg.comm_overlap.delay_wgrad_compute = True
    cfg.model.transformer.high_priority_a2a_comm_stream = True


def _fused_grouped_mlp(cfg: PretrainConfigContainer) -> None:
    """Run the routed experts through Transformer Engine's fused grouped MLP."""
    cfg.model.transformer.use_transformer_engine_op_fuser = True
    cfg.model.transformer.moe_mlp_glu_interleave_size = 32
