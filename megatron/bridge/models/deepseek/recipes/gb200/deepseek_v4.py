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

# Adapted from NVIDIA-NeMo/Megatron-Bridge, Apache-2.0. Source:
# https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/f9cf4d7c053d4bbdaa112a7daa8e41c6bf440fe9/src/megatron/bridge/recipes/deepseek/gb200/deepseek_v4.py

"""DeepSeek-V4-Flash GB200 pretraining recipes using MLM config types and MLM's training loop.

Each recipe follows Bridge's GB200 DeepSeek-V4 recipe of the same name at
f9cf4d7c053d4bbdaa112a7daa8e41c6bf440fe9, adapted to native MLM config ownership.
No separate Bridge package is required. Constructing a recipe reads only the
Hugging Face config of deepseek-ai/DeepSeek-V4-Flash (or its cached copy); no
weights are downloaded. The 64-GPU recipes are from-scratch mock training presets
with a NullTokenizer sized to the model's 129,280-row vocabulary. The proxy recipes
read DeepSeek-V4 tokens through the checkpoint's Hugging Face tokenizer, because
hash routing looks experts up by token ID.

Replace cfg.data and cfg.tokenizer together to train on tokenized real data. To
change the pipeline layout, write a recipe that sets the parallel sizes and then
calls set_deepseek_v4_pipeline_model_parallel_layout; a command-line override of
the pipeline sizes does not re-segment the layer pattern.

Run a recipe with MLM's examples/bridge/recipes/run_recipe.py, launched with
torch.distributed.run on the recipe's GPU count:

    --recipe megatron.bridge.models.deepseek.recipes.gb200.deepseek_v4:<recipe name>

Native configs carry no process environment. Bridge launches these recipes
with the variables below; export them before launching.

All recipes:

    NCCL_GRAPH_REGISTER=0 NCCL_NVLS_ENABLE=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    TORCH_NCCL_AVOID_RECORD_STREAMS=1 TORCH_NCCL_HIGH_PRIORITY=1

The BF16 and MXFP8 64-GPU recipes, which offload activations:

    NVTE_CPU_OFFLOAD_V1=1

The MXFP8 library recipes:

    CUDA_DEVICE_MAX_CONNECTIONS=32 NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN=16
    NUM_OF_TOKENS_PER_CHUNK_COMBINE_API=128 NVLINK_DOMAIN_SIZE=72 USE_MNNVL=1
    NVTE_CPU_OFFLOAD_V1=0 NVTE_FWD_LAYERNORM_SM_MARGIN=20 NVTE_BWD_LAYERNORM_SM_MARGIN=20
    NVTE_NORM_FWD_USE_CUDNN=1 NVTE_NORM_BWD_USE_CUDNN=1 NVTE_ALLOW_NONDETERMINISTIC_ALGO=0
    NVTE_CUTEDSL_FUSED_GROUPED_MLP=1

The proxy recipes: the library list with NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN=8,
and without NVTE_CPU_OFFLOAD_V1 and NVTE_CUTEDSL_FUSED_GROUPED_MLP.

For the deterministic recipes, MLM's runtime sets NCCL_ALGO=Ring,
NCCL_EP_HT_EM_AG_SCAN_MODE=1, NVTE_ALLOW_NONDETERMINISTIC_ALGO=0 and
CUBLAS_WORKSPACE_CONFIG=:4096:8 when deterministic_mode is on.

Set checkpoint.save_optim=False when using HybridEP.
"""

import os

import torch

from megatron.bridge import AutoBridge
from megatron.bridge.models.common.recipes.common import _pretrain_common
from megatron.bridge.models.common.recipes.optimizer_utils import (
    distributed_fused_adam_with_cosine_annealing,
)
from megatron.bridge.models.deepseek.deepseek_v4.deepseek_v4_bridge import (
    deepseek_v4_supports_blackwell_fused_kernels,
    set_deepseek_v4_pipeline_model_parallel_layout,
)
from megatron.core.quantization.quant_config import RecipeConfig
from megatron.core.transformer.enums import AttnBackend
from megatron.training.config import PretrainConfigContainer
from megatron.training.config.comm_overlap import CommOverlapConfig
from megatron.training.config.mixed_precision import bf16_mixed, bf16_with_mxfp8_mixed
from megatron.training.utils.cuda_graph import set_cuda_graph_modules

DEEPSEEK_V4_FLASH_HF_PATH = "deepseek-ai/DeepSeek-V4-Flash"

_LLM_STEP = "megatron.training.forward_steps.llm_step:forward_step"

# The vocabulary size of DeepSeek-V4-Flash's Hugging Face config, which its hash-routing
# tables and embeddings use.
_DEEPSEEK_V4_FLASH_VOCAB_SIZE = 129280


def _deepseek_v4_mxfp8_quant_recipe() -> RecipeConfig:
    """Use MXFP8 for training and BF16 for DSv4 validation/evaluation paths."""
    return RecipeConfig.from_config_dict(
        {
            "configs": {
                "mxfp8_evaluate_bf16": {
                    "transformer_engine_config_type": "TEQuantizationParams",
                    "training_recipe": {"fp8_quantization_recipe": "mxfp8"},
                    "evaluation_recipe": {},
                }
            },
            "matchers": {
                "all_te_linears": {
                    "config": "mxfp8_evaluate_bf16",
                    "type": "glob",
                    "pattern": "*",
                    "enabled": True,
                }
            },
        }
    )


def _deepseek_v4_flash_model_config():
    """Convert DeepSeek-V4-Flash's Hugging Face config; no weights are downloaded."""
    return AutoBridge.from_hf_pretrained(
        DEEPSEEK_V4_FLASH_HF_PATH, trust_remote_code=True
    ).get_model_config()


def _set_flash_parallelism(cfg: PretrainConfigContainer, pp: int, vpp: int | None, ep: int) -> None:
    """Set TP1/CP1 with the given PP, VPP and EP, then re-segment the hybrid layer pattern."""
    cfg.model.tensor_model_parallel_size = 1
    cfg.model.pipeline_model_parallel_size = pp
    cfg.model.virtual_pipeline_model_parallel_size = vpp
    cfg.model.context_parallel_size = 1
    cfg.model.expert_model_parallel_size = ep
    cfg.model.expert_tensor_parallel_size = 1
    cfg.model.sequence_parallel = False
    cfg.model.account_for_embedding_in_pipeline_split = False
    cfg.model.account_for_loss_in_pipeline_split = False
    cfg.model.num_layers_in_first_pipeline_stage = None
    cfg.model.num_layers_in_last_pipeline_stage = None
    set_deepseek_v4_pipeline_model_parallel_layout(cfg.model)


def _set_flash_train_settings(cfg: PretrainConfigContainer) -> None:
    """Batch, schedule, data, logging and checkpoint settings shared by every recipe."""
    cfg.model.seq_length = 4096
    cfg.data.dataset.sequence_length = 4096
    cfg.data.dataloader.num_workers = 8
    cfg.data.dataloader.dataloader_type = "single"
    cfg.train.train_iters = 1_000_000
    cfg.train.global_batch_size = 256
    cfg.train.micro_batch_size = 1
    cfg.train.manual_gc = True
    cfg.train.manual_gc_interval = 5
    cfg.train.manual_gc_eval = True
    cfg.validation.eval_interval = 2000
    cfg.validation.eval_iters = 32
    cfg.logger.log_interval = 10
    cfg.checkpoint.save_interval = 2000
    cfg.checkpoint.async_save = False
    cfg.comm_overlap = CommOverlapConfig(
        tp_comm_overlap=False,
        overlap_grad_reduce=True,
        delay_wgrad_compute=False,
        overlap_moe_expert_parallel_comm=False,
    )
    cfg.forward_step = _LLM_STEP


def _set_flash_kernels(cfg: PretrainConfigContainer) -> None:
    """Attention, DSA indexer and mHC kernels. Fused mHC follows the build host's GPU."""
    use_fused_mhc = deepseek_v4_supports_blackwell_fused_kernels()
    cfg.model.transformer_impl = "transformer_engine"
    cfg.model.attention_backend = AttnBackend.auto
    cfg.model.dsa_kernel_backend = "cudnn"
    cfg.model.apply_rope_fusion = True
    cfg.model.use_fused_mhc = use_fused_mhc
    cfg.model.mhc_norm_eps_inside_sqrt = (
        not use_fused_mhc
    )  # fused mHC only supports eps outside the sqrt
    cfg.model.dsa_indexer_loss_coeff = 0.01
    cfg.model.dsa_indexer_use_sparse_loss = True
    cfg.model.cross_entropy_loss_fusion = True
    cfg.model.cross_entropy_fusion_impl = "te"


def _use_library_adam(cfg: PretrainConfigContainer) -> None:
    """Use Bridge's precision-aware DSv4 Adam: warm-up 2000, peak LR 2.7e-4, weight decay 0.1."""
    optimizer, scheduler = distributed_fused_adam_with_cosine_annealing(
        lr_warmup_iters=2000,
        lr_decay_iters=1_000_000,
        max_lr=2.7e-4,
        min_lr=2.7e-5,
        weight_decay=0.1,
        clip_grad=1.0,
    )
    optimizer.use_precision_aware_optimizer = True
    optimizer.main_grads_dtype = torch.float32
    optimizer.main_params_dtype = torch.float32
    optimizer.exp_avg_dtype = torch.bfloat16
    optimizer.exp_avg_sq_dtype = torch.bfloat16
    optimizer.adam_beta1 = 0.9
    optimizer.adam_beta2 = 0.95
    optimizer.adam_eps = 1e-20
    # Optimizer policy is authoritative; container finalization derives the DDP copy.
    optimizer.overlap_param_gather = True
    cfg.optimizer = optimizer
    cfg.scheduler = scheduler


def deepseek_v4_flash_pretrain_64gpu_gb200_bf16_config() -> PretrainConfigContainer:
    """DeepSeek-V4-Flash BF16 pre-training on 64-GPU GB200 (PP=8, EP=8).

    The core 64-GPU topology completed 1k-step convergence runs in Bridge with fused
    DSA indexer and loss, HybridEP, grouped GEMM, permute fusion, and selective
    recompute.
    """
    cfg = _pretrain_common()
    cfg.model = _deepseek_v4_flash_model_config()
    _set_flash_parallelism(cfg, pp=8, vpp=None, ep=8)
    _set_flash_kernels(cfg)

    cfg.model.moe_token_dispatcher_type = "flex"
    cfg.model.moe_flex_dispatcher_backend = "hybridep"
    cfg.model.moe_flex_dispatcher_num_sms = 16
    cfg.model.moe_grouped_gemm = True
    cfg.model.moe_permute_fusion = True
    cfg.model.moe_router_fusion = True
    cfg.model.moe_aux_loss_coeff = 0.0
    cfg.model.moe_router_force_load_balancing = False
    cfg.model.moe_pad_experts_for_cuda_graph_inference = True

    cfg.model.recompute_granularity = "selective"
    # MCore does not support mHC recompute together with activation offloading.
    cfg.model.recompute_modules = ["moe_act", "mla_up_proj"]
    cfg.model.recompute_method = None
    cfg.model.recompute_num_layers = None
    cfg.model.fine_grained_activation_offloading = True
    cfg.model.offload_modules = ["core_attn", "attn_proj"]
    cfg.model.fine_grained_offloading_max_inflight_offloads = 2
    cfg.model.cuda_graph_impl = "none"
    cfg.model.cuda_graph_warmup_steps = 3

    cfg.mixed_precision = bf16_mixed()
    cfg.tokenizer.tokenizer_type = "NullTokenizer"
    cfg.tokenizer.vocab_size = _DEEPSEEK_V4_FLASH_VOCAB_SIZE
    _set_flash_train_settings(cfg)
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    return cfg


def deepseek_v4_flash_pretrain_64gpu_gb200_fp8mx_config() -> PretrainConfigContainer:
    """DeepSeek-V4-Flash MXFP8 pre-training on 64-GPU GB200 (PP=8, EP=8)."""
    cfg = deepseek_v4_flash_pretrain_64gpu_gb200_bf16_config()

    # Keep cuDNN attention enabled when indexer training is disabled.
    cfg.model.dsa_indexer_loss_coeff = 0.0
    cfg.model.dsa_indexer_use_sparse_loss = False
    cfg.model.recompute_modules = ["moe_act", "mla_up_proj"]
    _use_library_adam(cfg)

    cfg.ddp.overlap_grad_reduce = True
    cfg.ddp.grad_reduce_in_fp32 = True
    cfg.ddp.average_in_collective = True
    cfg.ddp.data_parallel_sharding_strategy = "optim_grads_params"
    cfg.mixed_precision = bf16_with_mxfp8_mixed()
    cfg.mixed_precision.fp8_param_gather = False
    cfg.mixed_precision.reuse_grad_buf_for_mxfp8_param_ag = False
    cfg.model.moe_router_padding_for_quantization = True
    cfg.model.quant_recipe = _deepseek_v4_mxfp8_quant_recipe()
    return cfg


def deepseek_v4_flash_pretrain_64gpu_gb200_fp8mx_library_config() -> PretrainConfigContainer:
    """Return the scalable real-training DeepSeek V4 Flash GB200 config.

    This 64-GPU variant uses PP4/VPP4, EP16, and selective recompute without
    activation offload. Expert capacity, paged stash, CUDA graphs, and forced
    load balancing remain disabled to preserve natural-routing training semantics.
    """
    cfg = deepseek_v4_flash_pretrain_64gpu_gb200_fp8mx_config()
    _set_flash_parallelism(cfg, pp=4, vpp=4, ep=16)

    cfg.model.moe_token_dispatcher_type = "flex"
    cfg.model.moe_flex_dispatcher_backend = "hybridep"
    cfg.model.moe_shared_expert_overlap = False
    cfg.model.moe_flex_dispatcher_num_sms = 32
    cfg.model.moe_hybridep_num_sms_preprocessing = 108
    cfg.model.moe_mlp_glu_interleave_size = 32
    cfg.model.use_transformer_engine_op_fuser = True
    cfg.model.recompute_modules = ["mhc", "mla_up_proj"]
    cfg.model.fine_grained_activation_offloading = False
    cfg.model.offload_modules = None
    cfg.model.fine_grained_offloading_max_inflight_offloads = None
    cfg.model.moe_pad_experts_for_cuda_graph_inference = False
    cfg.model.cuda_graph_impl = "none"
    set_cuda_graph_modules(cfg.model.transformer, [])
    cfg.rng.te_rng_tracker = False
    cfg.mixed_precision.fp8_param_gather = True
    cfg.mixed_precision.reuse_grad_buf_for_mxfp8_param_ag = True
    cfg.ddp.average_in_collective = False
    return cfg


def deepseek_v4_flash_proxy_pretrain_8gpu_gb200_bf16_config() -> PretrainConfigContainer:
    """DeepSeek-V4-Flash six-layer proxy, BF16 pre-training on 8-GPU GB200 (EP=8).

    The proxy keeps DeepSeek-V4-Flash's first six blocks and its MTP layer at full width:
    two sliding-window, two CSA (with the DSA indexer) and two HCA attention layers,
    mHC hyper-connections, and 256-expert top-6 MoE whose first three layers are
    hash-routed. The recipe keeps the 64-GPU library recipe's optimizer, batch,
    natural-routing and HybridEP execution settings on one pipeline stage, in BF16
    with the 64-GPU BF16 recipe's DSA indexer loss.
    """
    cfg = _pretrain_common()
    cfg.model = _deepseek_v4_flash_model_config()

    # Blocks 0-5 (sliding, sliding, CSA, HCA, CSA, HCA) and the MTP depth. The compression ratios
    # list each hybrid layer: six attention/MoE pairs, then the MTP depth's sliding-window
    # attention and MoE layers.
    cfg.model.hybrid_layer_pattern = "WEWECEHECEHE"
    cfg.model.num_layers = 12
    cfg.model.csa_compress_ratios = [0, 0, 0, 0, 4, 0, 128, 0, 4, 0, 128, 0, 0, 0]
    cfg.model.moe_num_hash_layers = 3
    cfg.model.mtp_num_layers = 1
    _set_flash_parallelism(cfg, pp=1, vpp=None, ep=8)
    _set_flash_kernels(cfg)

    cfg.model.moe_token_dispatcher_type = "flex"
    cfg.model.moe_flex_dispatcher_backend = "hybridep"
    cfg.model.moe_flex_dispatcher_num_sms = 32
    cfg.model.moe_hybridep_num_sms_preprocessing = 108
    cfg.model.moe_shared_expert_overlap = False
    cfg.model.moe_grouped_gemm = True
    cfg.model.moe_permute_fusion = True
    cfg.model.moe_router_fusion = True
    cfg.model.moe_aux_loss_coeff = 0.0
    cfg.model.moe_router_force_load_balancing = False
    cfg.model.moe_pad_experts_for_cuda_graph_inference = False

    cfg.model.recompute_granularity = "selective"
    cfg.model.recompute_modules = ["mhc", "mla_up_proj"]
    cfg.model.recompute_method = None
    cfg.model.recompute_num_layers = None
    cfg.model.fine_grained_activation_offloading = False
    cfg.model.offload_modules = None
    cfg.model.fine_grained_offloading_max_inflight_offloads = None
    cfg.model.cuda_graph_impl = "none"
    set_cuda_graph_modules(cfg.model.transformer, [])
    cfg.rng.te_rng_tracker = False

    # Hash routing looks experts up by token ID, so the proxy reads DeepSeek-V4 tokens and keeps
    # the model's 129,280-row vocabulary, which the imported embeddings and routing tables use.
    cfg.tokenizer.tokenizer_type = "HuggingFaceTokenizer"
    cfg.tokenizer.tokenizer_model = DEEPSEEK_V4_FLASH_HF_PATH

    cfg.mixed_precision = bf16_mixed()
    _set_flash_train_settings(cfg)
    _use_library_adam(cfg)
    cfg.ddp.overlap_grad_reduce = True
    cfg.ddp.grad_reduce_in_fp32 = True
    cfg.ddp.average_in_collective = False
    cfg.ddp.data_parallel_sharding_strategy = "optim_grads_params"
    return cfg


def _apply_deepseek_v4_determinism_overrides(
    cfg: PretrainConfigContainer, *, keep_param_gather_overlap: bool = False
) -> None:
    """Apply Bridge's determinism overrides and pin mHC to the fused cuTile backend.

    The overrides turn off fused cross-entropy, the MoE aux-loss fusion and
    tensor-parallel communication overlap, whose kernels or NCCL collectives are
    not deterministic. Fused TopK routing stays on.

    The mHC implementation is pinned here instead of being derived from the GPU of the
    host that builds the config. The cuTile backend has a kernel for every mHC operation,
    including the fused projection, RMS norm and compute_h. The Triton backend runs that
    operation with ``torch.compile``-generated code, which changed ``h_post`` by one ULP
    in some GB300 runs. It also keeps an FP32 copy of the residual stream for backward,
    and with PP=8 that ran pipeline stage 0 out of memory on GB200. Fused mHC puts the
    norm epsilon outside the square root.

    The parameter all-gather of the distributed optimizer runs synchronously unless
    ``keep_param_gather_overlap`` is set. The comm-overlap value is set explicitly, because
    left unset it derives True at data-parallel sizes above one and would override the
    optimizer's value.
    """
    cfg.model.deterministic_mode = True
    cfg.model.cross_entropy_loss_fusion = False
    cfg.model.moe_router_aux_loss_fusion = False
    cfg.model.tp_comm_overlap = False
    cfg.comm_overlap.tp_comm_overlap = False
    cfg.optimizer.overlap_param_gather = keep_param_gather_overlap
    cfg.comm_overlap.overlap_param_gather = keep_param_gather_overlap
    cfg.model.use_fused_mhc = True
    cfg.model.mhc_norm_eps_inside_sqrt = False  # fused mHC only supports eps outside the sqrt
    cfg.model.mhc_fused_backend = "cutile"


def deepseek_v4_flash_pretrain_64gpu_gb200_bf16_deterministic_config() -> PretrainConfigContainer:
    """Return a deterministic DeepSeek-V4-Flash BF16 pretrain config for 64 GB200 GPUs (PP=8, EP=8).

    Wraps :func:`deepseek_v4_flash_pretrain_64gpu_gb200_bf16_config` with Bridge's determinism
    overrides and fused cuTile mHC. All other settings stay the base recipe's.

    Requirements:

    - An SM10x GPU (GB200 or GB300). Under deterministic mode the CSA layers use cuDNN's
      deterministic sparse-attention backward, which needs SM10x and nvidia-cudnn-frontend >= 1.29.
    - Transformer Engine >= 2.20. Earlier versions have a write race in the fused MoE permute
      backward (router-probability gradient), and this recipe keeps permute fusion on.
    - The ``cuda-tile`` package, for the cuTile mHC kernels.

    Two runs match bit for bit on the same rack layout. Each GB200 or GB300 NVL72 rack is
    one NVLink domain, and NCCL ring sums that span racks add in an order that follows the
    rack layout. Runs on different allocations can match only when both conditions hold:

    - Each data-parallel gradient reduce-scatter group sits inside one rack. In this recipe a
      group is 8 ranks on 2 consecutive nodes, so launch with a Slurm ``--segment`` that is a
      multiple of 2.
    - The squared gradient norm, all-reduced over all 64 ranks, is summed in a fixed rank
      order. Megatron-Core does not do this yet, so the norm, and with it the
      gradient-clipping factor, can change by one ULP between rack layouts.
    """
    cfg = deepseek_v4_flash_pretrain_64gpu_gb200_bf16_config()
    _apply_deepseek_v4_determinism_overrides(cfg)
    return cfg


def deepseek_v4_flash_pretrain_64gpu_gb200_bf16_ep4_deterministic_config() -> (
    PretrainConfigContainer
):
    """Return the deterministic DeepSeek-V4-Flash BF16 64-GPU config with EP=4 (PP=8).

    Same as :func:`deepseek_v4_flash_pretrain_64gpu_gb200_bf16_deterministic_config`, except that
    each expert-parallel group spans one node (EP=4) and the experts are data-parallel over two
    groups. The requirements and the rack-layout conditions are the same, with ``--segment`` a
    multiple of 2.
    """
    cfg = deepseek_v4_flash_pretrain_64gpu_gb200_bf16_deterministic_config()
    cfg.model.expert_model_parallel_size = 4
    return cfg


def deepseek_v4_flash_pretrain_64gpu_gb200_bf16_vpp_deterministic_config() -> (
    PretrainConfigContainer
):
    """Return the deterministic DeepSeek-V4-Flash BF16 64-GPU config with an interleaved pipeline.

    Same as :func:`deepseek_v4_flash_pretrain_64gpu_gb200_bf16_deterministic_config`, except that
    it uses PP=4 with four virtual stages per rank (VPP=4) and EP=16. Each EP group spans four
    nodes, so they must share one NVLink domain for HybridEP. The requirements are the same.
    Each data-parallel gradient group is 16 ranks on 4 nodes, so launch with a Slurm
    ``--segment`` that is a multiple of 4.
    """
    cfg = deepseek_v4_flash_pretrain_64gpu_gb200_bf16_deterministic_config()
    _set_flash_parallelism(cfg, pp=4, vpp=4, ep=16)
    return cfg


def deepseek_v4_flash_pretrain_64gpu_gb200_fp8mx_deterministic_config() -> PretrainConfigContainer:
    """Return a deterministic DeepSeek-V4-Flash MXFP8 config for 64 GB200 GPUs (PP=8, EP=8).

    Wraps :func:`deepseek_v4_flash_pretrain_64gpu_gb200_fp8mx_config` with the same determinism
    overrides and cuTile mHC as
    :func:`deepseek_v4_flash_pretrain_64gpu_gb200_bf16_deterministic_config`. All other settings
    stay the base recipe's. The requirements and the rack-layout conditions are the same, with
    ``--segment`` a multiple of 2.
    """
    cfg = deepseek_v4_flash_pretrain_64gpu_gb200_fp8mx_config()
    _apply_deepseek_v4_determinism_overrides(cfg)
    return cfg


def deepseek_v4_flash_pretrain_64gpu_gb200_fp8mx_library_deterministic_config() -> (
    PretrainConfigContainer
):
    """Return the deterministic MXFP8 library DeepSeek-V4-Flash config for 64 GB200 GPUs.

    Wraps :func:`deepseek_v4_flash_pretrain_64gpu_gb200_fp8mx_library_config` (PP=4, VPP=4, EP=16,
    FP8 parameter all-gather staged in gradient buffers) with the same determinism overrides and
    cuTile mHC as :func:`deepseek_v4_flash_pretrain_64gpu_gb200_bf16_deterministic_config`. The
    parameter all-gather stays overlapped: mHC waits for it. All other settings stay the base
    recipe's.

    Requirements, in addition to those of the BF16 recipe:

    - ``NVTE_CUTEDSL_FUSED_GROUPED_MLP=1``, exported before Transformer Engine is imported. It
      selects the CuTe-DSL grouped MLP, whose router-probability gradient Megatron-Core
      accumulates deterministically. Building this recipe raises without it.

    Each data-parallel gradient group is 16 ranks on 4 nodes, so launch with a Slurm
    ``--segment`` that is a multiple of 4.
    """
    if os.environ.get("NVTE_CUTEDSL_FUSED_GROUPED_MLP") != "1":
        raise RuntimeError(
            "deepseek_v4_flash_pretrain_64gpu_gb200_fp8mx_library_deterministic_config needs "
            "NVTE_CUTEDSL_FUSED_GROUPED_MLP=1 exported before launch; without it Transformer "
            "Engine selects a grouped-MLP path whose determinism is not established."
        )
    cfg = deepseek_v4_flash_pretrain_64gpu_gb200_fp8mx_library_config()
    _apply_deepseek_v4_determinism_overrides(cfg, keep_param_gather_overlap=True)
    return cfg


def deepseek_v4_flash_proxy_pretrain_8gpu_gb200_bf16_deterministic_config() -> (
    PretrainConfigContainer
):
    """Return a deterministic DeepSeek-V4-Flash six-layer BF16 proxy config for 8 GB200 GPUs.

    Wraps :func:`deepseek_v4_flash_proxy_pretrain_8gpu_gb200_bf16_config` with the same
    determinism overrides and cuTile mHC as
    :func:`deepseek_v4_flash_pretrain_64gpu_gb200_bf16_deterministic_config`. All other settings
    stay the base recipe's. The base recipe turns fused mHC on only when the host that builds
    the config has an SM10x GPU.

    The proxy runs every DeepSeek-V4 layer type (sliding-window, CSA with the DSA indexer, HCA,
    mHC, hash-routed MoE and MTP) on two nodes, so it is the cheap check for the 64-GPU
    deterministic recipes. Launch it with a Slurm ``--segment`` of 2, so both nodes share one
    rack.

    Requirements:

    - An SM10x GPU (GB200 or GB300). Under deterministic mode the CSA layers use cuDNN's
      deterministic sparse-attention backward, which needs SM10x and nvidia-cudnn-frontend >= 1.29.
    - Transformer Engine >= 2.20. Earlier versions have a write race in the fused MoE permute
      backward (router-probability gradient), and this recipe keeps permute fusion on.
    - The ``cuda-tile`` package, for the cuTile mHC kernels.
    """
    cfg = deepseek_v4_flash_proxy_pretrain_8gpu_gb200_bf16_config()
    _apply_deepseek_v4_determinism_overrides(cfg)
    return cfg
