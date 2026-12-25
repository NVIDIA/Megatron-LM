# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""DeepSeek-V4-Flash GB200 pretraining using MLM config types and MLM's training loop.

Each recipe follows the Megatron Bridge recipe of the same name at
965cea7700bcbdd59f488dcb53f78a223ff41631 (``recipes/deepseek/gb200/deepseek_v4.py``),
adapted to native MLM config ownership. No separate Bridge package is required. These are
from-scratch mock training presets. Model weights are not downloaded: constructing a recipe
reads the Hugging Face config of deepseek-ai/DeepSeek-V4-Flash (or its cached copy). The proxy
recipe also loads the DeepSeek-V4-Flash tokenizer at startup.

As in Bridge, the recipes enable fused mHC only when built on a Blackwell GPU. The MXFP8
(``fp8mx``) recipes need Blackwell GPUs.

Launch with MLM's examples/bridge/recipes/run_recipe.py. On each of the 16 nodes, for example:

    MODULE=megatron.bridge.models.deepseek.deepseek_v4.recipes.gb200.deepseek_v4
    python -m torch.distributed.run --nnodes=16 --nproc-per-node=4 --node-rank=<rank> \\
        --master-addr=<first node> --master-port=<port> \\
        examples/bridge/recipes/run_recipe.py \\
        --recipe $MODULE:deepseek_v4_flash_pretrain_64gpu_gb200_bf16_config

The 8-GPU proxy recipe runs on two such nodes (--nnodes=2).

Replace cfg.data and cfg.tokenizer together to train on tokenized real data.

Native configs carry no process environment. Bridge launches every recipe here with the
variables below; export them before launching. Recipes that need more list them in their
docstrings.

    NCCL_GRAPH_REGISTER=0 NCCL_NVLS_ENABLE=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    TORCH_NCCL_AVOID_RECORD_STREAMS=1 TORCH_NCCL_HIGH_PRIORITY=1

Bridge's experimental deepseek_v4_flash_pretrain_64gpu_gb200_bf16_fsdp_config is not ported:
it combines activation offloading with mHC full-iteration CUDA graphs, which Megatron Core
rejects (NotImplementedError) since NVIDIA/Megatron-LM#7337.

The ``*_deterministic_config`` recipes follow Bridge's deterministic recipes of the same name
at NVIDIA-NeMo/Megatron-Bridge f9cf4d7c053d4bbdaa112a7daa8e41c6bf440fe9. Each one wraps a base
recipe in this module. For them, MLM's runtime fills in NCCL_ALGO=Ring,
NCCL_EP_HT_EM_AG_SCAN_MODE=1, NVTE_ALLOW_NONDETERMINISTIC_ALGO=0 and
CUBLAS_WORKSPACE_CONFIG=:4096:8 when they are unset.
"""

import torch

from megatron.bridge import AutoBridge
from megatron.bridge.models.common.recipes.common import _pretrain_common
from megatron.bridge.models.deepseek.deepseek_v4.deepseek_v4_bridge import (
    deepseek_v4_supports_blackwell_fused_kernels,
    set_deepseek_v4_pipeline_model_parallel_layout,
)
from megatron.core.quantization.quant_config import RecipeConfig
from megatron.core.transformer.enums import AttnBackend
from megatron.training.config import PretrainConfigContainer
from megatron.training.config.comm_overlap import CommOverlapConfig
from megatron.training.config.mixed_precision import bf16_with_mxfp8_mixed


def deepseek_v4_flash_pretrain_64gpu_gb200_bf16_config() -> PretrainConfigContainer:
    """Return the DeepSeek-V4-Flash BF16 pretraining recipe for 64 GB200 GPUs (TP1, PP8, EP8).

    Bridge ran this topology for 1k-step convergence runs with the fused DSA indexer and loss,
    HybridEP, grouped GEMM, permute fusion and selective recompute. Set
    checkpoint.save_optim=False when using HybridEP.

    Besides the module's launch environment, Bridge also exports NVTE_CPU_OFFLOAD_V1=1 for the
    activation offloading.
    """
    use_fused_mhc = deepseek_v4_supports_blackwell_fused_kernels()
    cfg = _pretrain_common()
    cfg.model = AutoBridge.from_hf_pretrained("deepseek-ai/DeepSeek-V4-Flash").get_model_config()
    transformer = cfg.model.transformer
    transformer.pipeline_dtype = torch.bfloat16
    transformer.pipeline_model_parallel_size = 8
    transformer.expert_model_parallel_size = 8
    transformer.expert_tensor_parallel_size = 1
    # Splits the attention/MoE block pairs over the pipeline stages in both the layout and the
    # hybrid layer pattern. Call it again after changing the pipeline sizes.
    set_deepseek_v4_pipeline_model_parallel_layout(cfg.model)
    transformer.attention_backend = AttnBackend.auto
    transformer.dsa_kernel_backend = "cudnn"
    transformer.use_fused_mhc = use_fused_mhc
    # Fused mHC only supports eps outside the sqrt.
    transformer.mhc_norm_eps_inside_sqrt = not use_fused_mhc
    transformer.dsa_indexer_loss_coeff = 0.01
    transformer.dsa_indexer_use_sparse_loss = True
    transformer.moe_router_fusion = True
    transformer.moe_pad_experts_for_cuda_graph_inference = True
    transformer.recompute_granularity = "selective"
    # Megatron Core does not support mHC recompute together with activation offloading.
    transformer.recompute_modules = ["moe_act", "mla_up_proj"]
    transformer.fine_grained_activation_offloading = True
    transformer.offload_modules = ["core_attn", "attn_proj"]
    transformer.fine_grained_offloading_max_inflight_offloads = 2
    cfg.train.train_iters = 1_000_000
    cfg.train.global_batch_size = 256
    cfg.train.micro_batch_size = 1
    cfg.train.manual_gc_interval = 5
    cfg.validation.eval_interval = 2000
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    cfg.optimizer.params_dtype = torch.bfloat16
    cfg.data.dataloader.num_workers = 8
    cfg.tokenizer.tokenizer_type = "NullTokenizer"
    cfg.tokenizer.vocab_size = cfg.model.vocab_size
    cfg.checkpoint.save_interval = 2000
    cfg.comm_overlap = CommOverlapConfig(tp_comm_overlap=False)
    cfg.comm_overlap.overlap_grad_reduce = True
    cfg.comm_overlap.delay_wgrad_compute = False
    cfg.comm_overlap.overlap_moe_expert_parallel_comm = False
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    return cfg


def deepseek_v4_flash_pretrain_64gpu_gb200_fp8mx_config() -> PretrainConfigContainer:
    """Return the DeepSeek-V4-Flash Adam + MXFP8 recipe for 64 GB200 GPUs (TP1, PP8, EP8).

    Set checkpoint.save_optim=False when using HybridEP. Launch environment as for
    :func:`deepseek_v4_flash_pretrain_64gpu_gb200_bf16_config`.
    """
    cfg = deepseek_v4_flash_pretrain_64gpu_gb200_bf16_config()
    transformer = cfg.model.transformer
    # Keep cuDNN attention enabled when indexer training is disabled.
    transformer.dsa_indexer_loss_coeff = 0.0
    transformer.dsa_indexer_use_sparse_loss = False
    transformer.moe_router_padding_for_quantization = True
    # MXFP8 for every Transformer Engine linear in training, BF16 in validation and evaluation.
    transformer.quant_recipe = RecipeConfig.from_config_dict(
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
    cfg.optimizer.lr = 2.7e-4
    cfg.optimizer.min_lr = 2.7e-5
    cfg.optimizer.weight_decay = 0.1
    cfg.optimizer.adam_eps = 1e-20
    cfg.optimizer.use_precision_aware_optimizer = True
    cfg.optimizer.exp_avg_dtype = torch.bfloat16
    cfg.optimizer.exp_avg_sq_dtype = torch.bfloat16
    cfg.scheduler.lr_warmup_iters = 2000
    # Bridge fixes the decay horizon when it builds the recipe, so overriding train_iters keeps it.
    cfg.scheduler.lr_decay_iters = 1_000_000
    cfg.mixed_precision = bf16_with_mxfp8_mixed()
    cfg.mixed_precision.fp8_param_gather = False
    cfg.mixed_precision.reuse_grad_buf_for_mxfp8_param_ag = False
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    return cfg


def deepseek_v4_flash_pretrain_64gpu_gb200_fp8mx_library_config() -> PretrainConfigContainer:
    """Return the scalable DeepSeek-V4-Flash MXFP8 recipe for 64 GB200 GPUs (TP1, PP4, VPP4, EP16).

    Recompute the MLA up-projection and the whole MoE block to fit the expert MLP backward on
    64 GB200 GPUs without activation offload. Expert capacity, paged stash, CUDA graphs and
    forced load balancing stay off to keep natural-routing training semantics.

    Besides the module's launch environment, Bridge also exports CUDA_DEVICE_MAX_CONNECTIONS=32,
    NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN=16, NUM_OF_TOKENS_PER_CHUNK_COMBINE_API=128,
    NVLINK_DOMAIN_SIZE=72, USE_MNNVL=1, NVTE_CPU_OFFLOAD_V1=0, NVTE_FWD_LAYERNORM_SM_MARGIN=20,
    NVTE_BWD_LAYERNORM_SM_MARGIN=20, NVTE_NORM_FWD_USE_CUDNN=1, NVTE_NORM_BWD_USE_CUDNN=1,
    NVTE_ALLOW_NONDETERMINISTIC_ALGO=0 and NVTE_CUTEDSL_FUSED_GROUPED_MLP=1.
    """
    cfg = deepseek_v4_flash_pretrain_64gpu_gb200_fp8mx_config()
    transformer = cfg.model.transformer
    transformer.pipeline_model_parallel_size = 4
    transformer.virtual_pipeline_model_parallel_size = 4
    transformer.expert_model_parallel_size = 16
    set_deepseek_v4_pipeline_model_parallel_layout(cfg.model)
    transformer.moe_shared_expert_overlap = False
    transformer.moe_flex_dispatcher_num_sms = 32
    transformer.moe_mlp_glu_interleave_size = 32
    transformer.use_transformer_engine_op_fuser = True
    transformer.recompute_modules = ["mla_up_proj", "moe"]
    transformer.fine_grained_activation_offloading = False
    transformer.offload_modules = None
    transformer.fine_grained_offloading_max_inflight_offloads = None
    transformer.moe_pad_experts_for_cuda_graph_inference = False
    transformer.cuda_graph_modules = []
    cfg.ddp.average_in_collective = False
    cfg.mixed_precision.fp8_param_gather = True
    cfg.mixed_precision.reuse_grad_buf_for_mxfp8_param_ag = True
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    return cfg


def deepseek_v4_flash_pretrain_64gpu_gb200_bf16_muon_config() -> PretrainConfigContainer:
    """Return the DeepSeek-V4-Flash BF16 Muon pretraining recipe for 64 GB200 GPUs (TP1, PP8, EP8).

    Muon runs without the distributed optimizer, as in Bridge. Launch environment as for
    :func:`deepseek_v4_flash_pretrain_64gpu_gb200_bf16_config`.
    """
    cfg = deepseek_v4_flash_pretrain_64gpu_gb200_bf16_config()
    cfg.optimizer.optimizer = "muon"
    cfg.optimizer.lr = 2.7e-4
    cfg.optimizer.min_lr = 2.7e-5
    cfg.optimizer.weight_decay = 0.1
    cfg.optimizer.adam_eps = 1e-20
    cfg.optimizer.use_distributed_optimizer = False
    cfg.optimizer.overlap_param_gather = False
    cfg.optimizer.muon_nesterov = True
    cfg.optimizer.muon_scale_mode = "unit_rms_norm"
    cfg.optimizer.muon_fp32_matmul_prec = "highest"
    cfg.optimizer.muon_tp_mode = "blockwise"
    cfg.optimizer.muon_extra_scale_factor = 0.2
    cfg.scheduler.lr_warmup_iters = 2000
    # Bridge fixes the decay horizon when it builds the recipe, so overriding train_iters keeps it.
    cfg.scheduler.lr_decay_iters = 1_000_000
    cfg.ddp.data_parallel_sharding_strategy = "no_shard"
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    return cfg


def deepseek_v4_flash_proxy_pretrain_8gpu_gb200_bf16_config() -> PretrainConfigContainer:
    """Return the six-layer DeepSeek-V4-Flash proxy BF16 pretraining recipe for 8 GB200 GPUs (EP8).

    The proxy keeps DeepSeek-V4-Flash's first six blocks and its MTP layer at full width: two
    sliding-window, two CSA (with the DSA indexer) and two HCA attention layers, mHC
    hyper-connections, and 256-expert top-6 MoE whose first three layers are hash-routed. It keeps
    the 64-GPU library recipe's optimizer, batch, natural-routing and HybridEP settings on one
    pipeline stage, in BF16 with the 64-GPU BF16 recipe's DSA indexer loss. Set
    checkpoint.save_optim=False when using HybridEP.

    Besides the module's launch environment, Bridge also exports CUDA_DEVICE_MAX_CONNECTIONS=32,
    NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN=8, NUM_OF_TOKENS_PER_CHUNK_COMBINE_API=128,
    NVLINK_DOMAIN_SIZE=72, USE_MNNVL=1, NVTE_FWD_LAYERNORM_SM_MARGIN=20,
    NVTE_BWD_LAYERNORM_SM_MARGIN=20, NVTE_NORM_FWD_USE_CUDNN=1, NVTE_NORM_BWD_USE_CUDNN=1 and
    NVTE_ALLOW_NONDETERMINISTIC_ALGO=0.
    """
    use_fused_mhc = deepseek_v4_supports_blackwell_fused_kernels()
    cfg = _pretrain_common()
    cfg.model = AutoBridge.from_hf_pretrained("deepseek-ai/DeepSeek-V4-Flash").get_model_config()
    # Blocks 0-5 (sliding, sliding, CSA, HCA, CSA, HCA) and the MTP depth. The compression ratios
    # list each hybrid layer: six attention/MoE pairs, then the MTP depth's sliding-window attention
    # and MoE layers.
    cfg.model.hybrid_layer_pattern = "WEWECEHECEHE"
    transformer = cfg.model.transformer
    transformer.num_layers = 12
    transformer.csa_compress_ratios = [0, 0, 0, 0, 4, 0, 128, 0, 4, 0, 128, 0, 0, 0]
    transformer.pipeline_dtype = torch.bfloat16
    transformer.expert_model_parallel_size = 8
    transformer.expert_tensor_parallel_size = 1
    transformer.attention_backend = AttnBackend.auto
    transformer.dsa_kernel_backend = "cudnn"
    transformer.use_fused_mhc = use_fused_mhc
    # Fused mHC only supports eps outside the sqrt.
    transformer.mhc_norm_eps_inside_sqrt = not use_fused_mhc
    transformer.dsa_indexer_loss_coeff = 0.01
    transformer.dsa_indexer_use_sparse_loss = True
    transformer.moe_flex_dispatcher_num_sms = 32
    transformer.moe_shared_expert_overlap = False
    transformer.moe_router_fusion = True
    transformer.recompute_granularity = "selective"
    transformer.recompute_modules = ["mhc", "mla_up_proj"]
    transformer.offload_modules = None
    transformer.cuda_graph_modules = []
    cfg.train.train_iters = 1_000_000
    cfg.train.global_batch_size = 256
    cfg.train.micro_batch_size = 1
    cfg.train.manual_gc_interval = 5
    cfg.validation.eval_interval = 2000
    cfg.optimizer.lr = 2.7e-4
    cfg.optimizer.min_lr = 2.7e-5
    cfg.optimizer.adam_eps = 1e-20
    cfg.optimizer.params_dtype = torch.bfloat16
    cfg.optimizer.use_precision_aware_optimizer = True
    cfg.optimizer.exp_avg_dtype = torch.bfloat16
    cfg.optimizer.exp_avg_sq_dtype = torch.bfloat16
    cfg.scheduler.lr_warmup_iters = 2000
    # Bridge fixes the decay horizon when it builds the recipe, so overriding train_iters keeps it.
    cfg.scheduler.lr_decay_iters = 1_000_000
    cfg.ddp.average_in_collective = False
    cfg.data.dataloader.num_workers = 8
    # Hash routing looks experts up by token ID, so the proxy reads DeepSeek-V4 tokens and keeps
    # the model's 129,280-row vocabulary, which the imported embeddings and routing tables use.
    cfg.tokenizer.tokenizer_model = "deepseek-ai/DeepSeek-V4-Flash"
    cfg.checkpoint.save_interval = 2000
    cfg.comm_overlap = CommOverlapConfig(tp_comm_overlap=False)
    cfg.comm_overlap.overlap_grad_reduce = True
    cfg.comm_overlap.delay_wgrad_compute = False
    cfg.comm_overlap.overlap_moe_expert_parallel_comm = False
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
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
    transformer = cfg.model.transformer
    transformer.deterministic_mode = True
    transformer.cross_entropy_loss_fusion = False
    transformer.moe_router_aux_loss_fusion = False
    transformer.tp_comm_overlap = False
    cfg.comm_overlap.tp_comm_overlap = False
    cfg.optimizer.overlap_param_gather = keep_param_gather_overlap
    cfg.comm_overlap.overlap_param_gather = keep_param_gather_overlap
    transformer.use_fused_mhc = True
    transformer.mhc_norm_eps_inside_sqrt = False  # Fused mHC only supports eps outside the sqrt.
    transformer.mhc_fused_backend = "cutile"


def deepseek_v4_flash_pretrain_64gpu_gb200_bf16_deterministic_config() -> PretrainConfigContainer:
    """Return a deterministic DeepSeek-V4-Flash BF16 pretrain config for 64 GB200 GPUs (PP8, EP8).

    Wraps :func:`deepseek_v4_flash_pretrain_64gpu_gb200_bf16_config` with Bridge's determinism
    overrides and fused cuTile mHC. All other settings stay the base recipe's.

    Requirements:

    - An SM10x GPU (GB200 or GB300). Under deterministic mode the CSA layers use cuDNN's
      deterministic sparse-attention backward, which needs SM10x and nvidia-cudnn-frontend >= 1.29.
    - Transformer Engine >= 2.20. Earlier versions have a write race in the fused MoE permute
      backward (router-probability gradient), and this recipe keeps permute fusion on.
    - The ``cuda-tile`` package, for the cuTile mHC kernels.
    - ``NVTE_CPU_OFFLOAD_V1=1`` exported before launch, for the base recipe's activation
      offloading. MLM's runtime does not fill it in, and with Transformer Engine >= 2.10
      validation rejects the config without it.

    Two runs match bit for bit on the same rack layout. Each GB200 or GB300 NVL72 rack is
    one NVLink domain, and NCCL ring sums that span racks add in an order that follows the
    rack layout. Runs on different allocations can match only when both conditions hold:

    - Each data-parallel gradient reduce-scatter group sits inside one rack. In this recipe a
      group is 8 ranks on 2 consecutive nodes, so launch with a Slurm ``--segment`` that is a
      multiple of 2.
    - The squared gradient norm, all-reduced over all 64 ranks, is summed in a fixed rank
      order. Megatron Core does not do this yet, so the norm, and with it the
      gradient-clipping factor, can change by one ULP between rack layouts.
    """
    cfg = deepseek_v4_flash_pretrain_64gpu_gb200_bf16_config()
    _apply_deepseek_v4_determinism_overrides(cfg)
    return cfg


def deepseek_v4_flash_pretrain_64gpu_gb200_bf16_ep4_deterministic_config() -> (
    PretrainConfigContainer
):
    """Return the deterministic DeepSeek-V4-Flash BF16 64-GPU config with EP4 (PP8).

    Same as :func:`deepseek_v4_flash_pretrain_64gpu_gb200_bf16_deterministic_config`, except that
    each expert-parallel group spans one node (EP4) and the experts are data-parallel over two
    groups. The requirements and the rack-layout conditions are the same, with ``--segment`` a
    multiple of 2.
    """
    cfg = deepseek_v4_flash_pretrain_64gpu_gb200_bf16_deterministic_config()
    cfg.model.transformer.expert_model_parallel_size = 4
    return cfg


def deepseek_v4_flash_pretrain_64gpu_gb200_bf16_vpp_deterministic_config() -> (
    PretrainConfigContainer
):
    """Return the deterministic DeepSeek-V4-Flash BF16 64-GPU config with an interleaved pipeline.

    Same as :func:`deepseek_v4_flash_pretrain_64gpu_gb200_bf16_deterministic_config`, except that
    it uses PP4 with four virtual stages per rank (VPP4) and EP16. Each EP group spans four
    nodes, so they must share one NVLink domain for HybridEP. The requirements are the same.
    Each data-parallel gradient group is 16 ranks on 4 nodes, so launch with a Slurm
    ``--segment`` that is a multiple of 4.
    """
    cfg = deepseek_v4_flash_pretrain_64gpu_gb200_bf16_deterministic_config()
    transformer = cfg.model.transformer
    transformer.pipeline_model_parallel_size = 4
    transformer.virtual_pipeline_model_parallel_size = 4
    transformer.expert_model_parallel_size = 16
    set_deepseek_v4_pipeline_model_parallel_layout(cfg.model)
    return cfg


def deepseek_v4_flash_pretrain_64gpu_gb200_fp8mx_deterministic_config() -> PretrainConfigContainer:
    """Return a deterministic DeepSeek-V4-Flash MXFP8 config for 64 GB200 GPUs (PP8, EP8).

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

    Wraps :func:`deepseek_v4_flash_pretrain_64gpu_gb200_fp8mx_library_config` (PP4, VPP4, EP16,
    FP8 parameter all-gather staged in gradient buffers) with the same determinism overrides and
    cuTile mHC as :func:`deepseek_v4_flash_pretrain_64gpu_gb200_bf16_deterministic_config`. The
    parameter all-gather stays overlapped. All other settings stay the base recipe's.

    Under deterministic mode, Megatron Core applies the router probabilities after FC2 of the
    Transformer Engine operation-fuser grouped MLP, so their gradient is not accumulated with
    atomic adds (NVIDIA/Megatron-LM#7769). The numerics therefore differ from the
    non-deterministic recipe.

    Each data-parallel gradient group is 16 ranks on 4 nodes, so launch with a Slurm
    ``--segment`` that is a multiple of 4.
    """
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
    stay the base recipe's.

    The proxy runs every DeepSeek-V4 layer type (sliding-window, CSA with the DSA indexer, HCA,
    mHC, hash-routed MoE and MTP) on two nodes, so it is the cheap check for
    :func:`deepseek_v4_flash_pretrain_64gpu_gb200_bf16_deterministic_config`. It runs BF16 on one
    pipeline stage, so it does not cover the MXFP8, interleaved-pipeline or library paths.
    Launch it with a Slurm ``--segment`` of 2, so both nodes share one rack. The requirements
    are those of :func:`deepseek_v4_flash_pretrain_64gpu_gb200_bf16_deterministic_config`,
    except ``NVTE_CPU_OFFLOAD_V1``: the proxy does not offload activations.
    """
    cfg = deepseek_v4_flash_proxy_pretrain_8gpu_gb200_bf16_config()
    _apply_deepseek_v4_determinism_overrides(cfg)
    return cfg


__all__ = [
    "deepseek_v4_flash_pretrain_64gpu_gb200_bf16_config",
    "deepseek_v4_flash_pretrain_64gpu_gb200_bf16_deterministic_config",
    "deepseek_v4_flash_pretrain_64gpu_gb200_bf16_ep4_deterministic_config",
    "deepseek_v4_flash_pretrain_64gpu_gb200_bf16_muon_config",
    "deepseek_v4_flash_pretrain_64gpu_gb200_bf16_vpp_deterministic_config",
    "deepseek_v4_flash_pretrain_64gpu_gb200_fp8mx_config",
    "deepseek_v4_flash_pretrain_64gpu_gb200_fp8mx_deterministic_config",
    "deepseek_v4_flash_pretrain_64gpu_gb200_fp8mx_library_config",
    "deepseek_v4_flash_pretrain_64gpu_gb200_fp8mx_library_deterministic_config",
    "deepseek_v4_flash_proxy_pretrain_8gpu_gb200_bf16_config",
    "deepseek_v4_flash_proxy_pretrain_8gpu_gb200_bf16_deterministic_config",
]
