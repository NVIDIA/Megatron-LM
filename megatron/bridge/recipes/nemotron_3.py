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
# https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/98c436ee3a9a484643e40cc6814dcd1e531073ef/src/megatron/bridge/recipes/nemotronh/h100/nemotron_3_nano_4b.py
# https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/98c436ee3a9a484643e40cc6814dcd1e531073ef/src/megatron/bridge/recipes/nemotronh/h100/nemotron_3_nano.py
# https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/98c436ee3a9a484643e40cc6814dcd1e531073ef/src/megatron/bridge/recipes/nemotronh/h100/nemotron_3_super.py
# https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/98c436ee3a9a484643e40cc6814dcd1e531073ef/src/megatron/bridge/recipes/nemotronh/h100/nemotron_3_ultra.py
# https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/98c436ee3a9a484643e40cc6814dcd1e531073ef/src/megatron/bridge/recipes/nemotronh/gb200/nemotron_3_nano.py
# https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/98c436ee3a9a484643e40cc6814dcd1e531073ef/src/megatron/bridge/recipes/nemotronh/gb200/nemotron_3_super.py
# https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/98c436ee3a9a484643e40cc6814dcd1e531073ef/src/megatron/bridge/recipes/nemotronh/gb200/nemotron_3_ultra.py

"""Nemotron-3 and Nemotron-3.5 pretraining recipes using MLM config types and MLM's training loop.

Each recipe follows the Megatron Bridge recipe of the same name at
98c436ee3a9a484643e40cc6814dcd1e531073ef (``recipes/nemotronh/h100`` and ``gb200``;
unchanged on Bridge main through 7ba8133b3), adapted to native MLM config
ownership. No separate Bridge package is required. Bridge's
``nemotron_3_5_lightning_pretrain_8k*`` GB200 recipes are named
``nemotron_3_5_lightning_pretrain_8gpu_gb200_bf16_8k*`` here so that their names
carry their hardware, and Bridge's private 64-GPU H100 Super recipe (public there
as ``nemotron_3_super_pretrain_config``) is public here.

As in Bridge, each model comes from its Hugging Face config through
``AutoBridge.get_model_config()``: constructing a recipe reads that config, not
the model weights. Nemotron 3.5 Lightning is built, like Bridge's, from the
Nemotron 3 Nano config with two multi-token prediction depths added.

MLM's scripts/run_recipe.py does not yet select the text forward step for these
configs by default, so name it explicitly:

    RECIPE=megatron.bridge.recipes.nemotron_3:nemotron_3_nano_4b_pretrain_8gpu_h100_bf16_config
    python -m torch.distributed.run --nproc-per-node=8 scripts/run_recipe.py --recipe $RECIPE \\
        --forward-step megatron.training.forward_steps.llm_step:forward_step

The recipes keep Bridge's Hugging Face tokenizers, which load at startup from each
repository's main branch (MLM's TokenizerConfig has no revision field). Where a
recipe leaves the model's vocabulary size unset, the tokenizer sets it. Mock data
is the default; set cfg.data.dataset.blend to train on tokenized data.

Native configs carry no process environment. Bridge launches every recipe here
with the variables below; export them before launching. Recipes that need more
list them in their docstrings.

    NCCL_GRAPH_REGISTER=0 NCCL_NVLS_ENABLE=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    TORCH_NCCL_AVOID_RECORD_STREAMS=1 TORCH_NCCL_HIGH_PRIORITY=1
"""

import torch

from megatron.bridge import AutoBridge
from megatron.bridge.recipes.common import _pretrain_common
from megatron.core.transformer.enums import AttnBackend
from megatron.training.config import PretrainConfigContainer

_NEMOTRON_3_NANO_4B_HF_MODEL_ID = "nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16"
_NEMOTRON_3_NANO_4B_HF_MODEL_REVISION = "dfaf35de3e30f1867dd8dbc38a7fc9fb52d3914f"
_NEMOTRON_3_NANO_HF_MODEL_ID = "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16"
_NEMOTRON_3_5_LIGHTNING_HF_MODEL_ID = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"
_NEMOTRON_3_5_LIGHTNING_HF_MODEL_REVISION = "b3caaabed0263651a17dc1f2d4ce97e794f76c44"
_NEMOTRON_3_SUPER_HF_MODEL_ID = "nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16"
_NEMOTRON_3_ULTRA_HF_MODEL_ID = "nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16"


def nemotron_3_nano_4b_pretrain_8gpu_h100_bf16_config() -> PretrainConfigContainer:
    """Return the bounded random-init pretraining config for eight H100 GPUs.

    Recommended parallelism is TP=1, PP=1, CP=1, DP=8. The recipe is random
    initialization by default; loading the released HF checkpoint is not part of
    this recipe's verification contract.
    """
    cfg = _pretrain_common()
    cfg.model = AutoBridge.from_hf_pretrained(
        _NEMOTRON_3_NANO_4B_HF_MODEL_ID, revision=_NEMOTRON_3_NANO_4B_HF_MODEL_REVISION
    ).get_model_config()
    cfg.model.seq_length = 4096
    transformer = cfg.model.transformer
    # The model is dense, but Transformers' NemotronHConfig fills in MoE defaults that the
    # conversion carries over. Keep Megatron Core's MoE defaults, as Bridge's recipe does.
    transformer.num_moe_experts = None
    transformer.moe_ffn_hidden_size = None
    transformer.moe_shared_expert_intermediate_size = None
    transformer.moe_router_topk_scaling_factor = None
    transformer.moe_router_num_groups = None
    transformer.moe_router_group_topk = None
    transformer.moe_router_score_function = "softmax"
    transformer.moe_router_enable_expert_bias = False
    transformer.moe_router_load_balancing_type = "aux_loss"
    transformer.moe_aux_loss_coeff = 0.0
    transformer.moe_router_dtype = None
    transformer.moe_permute_fusion = False
    transformer.moe_shared_expert_overlap = False
    transformer.pipeline_dtype = torch.bfloat16
    transformer.attention_backend = None
    cfg.train.train_iters = 100
    cfg.train.global_batch_size = 1024
    cfg.train.micro_batch_size = 1
    cfg.train.manual_gc = False
    cfg.train.manual_gc_interval = 0
    cfg.validation.eval_interval = 0
    cfg.validation.eval_iters = 0
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    cfg.optimizer.use_precision_aware_optimizer = True
    cfg.scheduler.lr_warmup_iters = 40
    cfg.scheduler.lr_decay_iters = 100
    cfg.ddp.grad_reduce_in_fp32 = False
    cfg.tokenizer.tokenizer_model = _NEMOTRON_3_NANO_4B_HF_MODEL_ID
    cfg.logger.log_interval = 1
    cfg.logger.log_throughput = True
    cfg.checkpoint.save_interval = 50
    cfg.checkpoint.load = None
    cfg.checkpoint.dist_ckpt_strictness = "log_all"
    return cfg


def nemotron_3_nano_pretrain_8gpu_h100_bf16_config() -> PretrainConfigContainer:
    """Return a pre-training config for Nemotron 3 Nano (30B-A3B MoE).

    This is a MoE (Mixture of Experts) model with the following default parallelism:
    - TP=1, PP=1, ETP=1, EP=8, SP=False
    - HybridEP enabled for MoE token dispatch

    Run it on 16 H100 GPUs (expert data parallelism 2), as Bridge verifies it. On
    eight GPUs each expert's FP32 optimizer state sits on a single rank, and the
    first optimizer step runs out of memory.

    Besides the module's launch environment, Bridge also exports
    CUDA_DEVICE_MAX_CONNECTIONS=32, NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN=8,
    NUM_OF_TOKENS_PER_CHUNK_COMBINE_API=128, NVLINK_DOMAIN_SIZE=8, USE_MNNVL=0,
    NVTE_FWD_LAYERNORM_SM_MARGIN=20, NVTE_BWD_LAYERNORM_SM_MARGIN=20,
    NVTE_NORM_FWD_USE_CUDNN=1 and NVTE_NORM_BWD_USE_CUDNN=1.

    Returns:
        PretrainConfigContainer: Pre-training configuration for Nemotron 3 Nano.
    """
    cfg = _pretrain_common()
    cfg.model = AutoBridge.from_hf_pretrained(_NEMOTRON_3_NANO_HF_MODEL_ID).get_model_config()
    # As in Bridge, the tokenizer sets the vocabulary size.
    cfg.model.vocab_size = None
    cfg.model.seq_length = 8192
    transformer = cfg.model.transformer
    transformer.pipeline_dtype = torch.bfloat16
    transformer.expert_tensor_parallel_size = 1
    transformer.expert_model_parallel_size = 8
    transformer.moe_token_dispatcher_type = "flex"
    transformer.moe_flex_dispatcher_backend = "hybridep"
    transformer.moe_flex_dispatcher_num_sms = 16
    transformer.moe_shared_expert_overlap = False
    transformer.use_fused_weighted_squared_relu = True
    transformer.init_method_std = 0.0173
    transformer.attention_backend = AttnBackend.fused
    transformer.cuda_graph_impl = "transformer_engine"
    transformer.cuda_graph_modules = ["attn", "mamba"]
    transformer.recompute_granularity = "selective"
    transformer.recompute_modules = ["moe", "layernorm"]
    cfg.train.train_iters = 39735
    cfg.train.global_batch_size = 1024
    cfg.train.micro_batch_size = 1
    cfg.optimizer.lr = 1.6e-3
    cfg.optimizer.min_lr = 1.6e-5
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    cfg.scheduler.lr_warmup_iters = 333
    cfg.ddp.grad_reduce_in_fp32 = False
    cfg.ddp.check_for_large_grads = True
    cfg.ddp.bucket_size = 128 * 1024 * 1024
    cfg.data.dataset.sequence_length = 8192
    cfg.data.dataset.mmap_bin_files = False
    cfg.data.dataloader.num_workers = 8
    cfg.tokenizer.tokenizer_model = _NEMOTRON_3_NANO_HF_MODEL_ID
    cfg.checkpoint.save_interval = 200
    cfg.checkpoint.ckpt_assume_constant_structure = True
    cfg.checkpoint.dist_ckpt_strictness = "log_all"
    return cfg


def nemotron_3_5_lightning_pretrain_config() -> PretrainConfigContainer:
    """Return the Nemotron 3.5 Lightning BF16 pretraining config for eight H100 GPUs.

    Nemotron 3.5 Lightning is Nemotron 3 Nano with two multi-token prediction
    depths that share one attention + MoE layer. Parallelism: TP=1, CP=2, EP=8.
    Like the Nano recipe, it needs 16 H100 GPUs, and the launch environment is
    the Nano recipe's.
    """
    cfg = nemotron_3_nano_pretrain_8gpu_h100_bf16_config()
    transformer = cfg.model.transformer
    # Split the 8K sequence across two ranks so each MTP head materializes only half of its
    # vocabulary-loss workspace on an 80-GiB H100. P2P keeps the fused-attention path for this
    # model's grouped-query layout.
    transformer.context_parallel_size = 2
    transformer.cp_comm_type = "p2p"
    transformer.recompute_modules = ["moe", "layernorm", "core_attn"]
    transformer.cuda_graph_modules = ["mamba"]
    transformer.mtp_num_layers = 2
    transformer.mtp_hybrid_override_pattern = "*E"
    transformer.mtp_use_repeated_layer = True
    transformer.mtp_loss_scaling_factor = 0.3
    cfg.model.extra_checkpoint_metadata.update(
        hf_model_id=_NEMOTRON_3_5_LIGHTNING_HF_MODEL_ID,
        hf_model_revision=_NEMOTRON_3_5_LIGHTNING_HF_MODEL_REVISION,
    )
    cfg.train.global_batch_size = 512
    cfg.tokenizer.tokenizer_model = _NEMOTRON_3_5_LIGHTNING_HF_MODEL_ID
    return cfg


def nemotron_3_nano_pretrain_8gpu_gb200_bf16_config() -> PretrainConfigContainer:
    """Return the Nemotron 3 Nano BF16 pretraining config for eight GB200 GPUs.

    The recipe retains the established optimizer, scheduler, routing, and BF16
    contracts. It applies the validated GB200 TP1/EP8 NCCL EP topology and
    uses a 4,096-token sequence length for the paired NeMo-CI convergence
    workload.

    Besides the module's launch environment, Bridge also exports
    CUDA_DEVICE_MAX_CONNECTIONS=32, NCCL_EP_HT_EM_PULL_PUSH=1 (NCCL EP
    high-throughput expert-major mode: pull dispatch, push combine),
    NVTE_FWD_LAYERNORM_SM_MARGIN=20, NVTE_BWD_LAYERNORM_SM_MARGIN=20,
    NVTE_NORM_FWD_USE_CUDNN=1 and NVTE_NORM_BWD_USE_CUDNN=1. For NCCL EP, Bridge
    also narrows CUDA_VISIBLE_DEVICES to each rank's own GPU and sets
    dist.external_gpu_device_mapping, which saves host time on every step; a
    launcher that does the same should set that field too.

    Returns:
        GB200 BF16 pretraining configuration.
    """
    cfg = _pretrain_common()
    cfg.model = AutoBridge.from_hf_pretrained(_NEMOTRON_3_NANO_HF_MODEL_ID).get_model_config()
    # As in Bridge, the tokenizer sets the vocabulary size.
    cfg.model.vocab_size = None
    cfg.model.seq_length = 4096
    transformer = cfg.model.transformer
    transformer.pipeline_dtype = torch.bfloat16
    transformer.expert_tensor_parallel_size = 1
    transformer.expert_model_parallel_size = 8
    transformer.moe_token_dispatcher_type = "flex"
    transformer.moe_flex_dispatcher_backend = "ncclep"
    transformer.moe_flex_dispatcher_num_sms = 16
    transformer.moe_shared_expert_overlap = False
    transformer.moe_use_grouped_tensor = True
    transformer.use_fused_weighted_squared_relu = True
    transformer.init_method_std = 0.0173
    transformer.attention_backend = AttnBackend.fused
    transformer.cuda_graph_impl = "transformer_engine"
    transformer.cuda_graph_modules = ["attn", "mamba", "moe_router", "moe_preprocess"]
    cfg.train.train_iters = 39735
    cfg.train.global_batch_size = 512
    cfg.optimizer.lr = 1.6e-3
    cfg.optimizer.min_lr = 1.6e-5
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    cfg.scheduler.lr_warmup_iters = 333
    cfg.ddp.grad_reduce_in_fp32 = False
    cfg.ddp.check_for_large_grads = True
    cfg.ddp.bucket_size = 128 * 1024 * 1024
    cfg.data.dataset.mmap_bin_files = False
    cfg.data.dataloader.num_workers = 8
    cfg.tokenizer.tokenizer_model = _NEMOTRON_3_NANO_HF_MODEL_ID
    cfg.checkpoint.save_interval = 200
    cfg.checkpoint.ckpt_assume_constant_structure = True
    cfg.checkpoint.dist_ckpt_strictness = "log_all"
    return cfg


def nemotron_3_nano_pretrain_8gpu_gb200_bf16_deterministic_config() -> PretrainConfigContainer:
    """Return a deterministic Nemotron 3 Nano BF16 pretraining config for eight GB200 GPUs.

    Applies Bridge's determinism overrides to
    :func:`nemotron_3_nano_pretrain_8gpu_gb200_bf16_config`. MLM sets NCCL_ALGO,
    CUBLAS_WORKSPACE_CONFIG, NVTE_ALLOW_NONDETERMINISTIC_ALGO and
    NCCL_EP_HT_EM_AG_SCAN_MODE itself when deterministic mode is on, and enables
    torch's deterministic algorithms, which the Mamba and causal-conv1d kernels
    follow. Bridge also exports MAMBA_DETERMINISTIC=1 and
    CAUSAL_CONV1D_DETERMINISTIC=1, plus the base recipe's launch environment.
    """
    cfg = nemotron_3_nano_pretrain_8gpu_gb200_bf16_config()
    transformer = cfg.model.transformer
    transformer.deterministic_mode = True
    transformer.cross_entropy_loss_fusion = False
    # Only the MoE aux-loss fusion is non-deterministic; fused TopK routing stays on.
    transformer.moe_router_aux_loss_fusion = False
    return cfg


def nemotron_3_5_lightning_pretrain_8gpu_gb200_bf16_8k_config() -> PretrainConfigContainer:
    """Return the Nemotron 3.5 Lightning BF16 8K pretraining config for eight GB200 GPUs.

    Bridge names this recipe ``nemotron_3_5_lightning_pretrain_8k_config``.
    It keeps the H100 convergence contract and changes only GB200 execution
    settings. Bridge exports the H100 recipe's environment with
    NVLINK_DOMAIN_SIZE=72 and USE_MNNVL=1.
    """
    cfg = nemotron_3_5_lightning_pretrain_config()
    transformer = cfg.model.transformer
    transformer.context_parallel_size = 1
    transformer.cp_comm_type = None
    transformer.cross_entropy_fusion_impl = "te"
    transformer.cuda_graph_impl = "none"
    transformer.cuda_graph_modules = []
    transformer.recompute_granularity = None
    transformer.recompute_modules = None
    cfg.train.micro_batch_size = 2
    cfg.ddp.average_in_collective = False
    cfg.rng.te_rng_tracker = True
    cfg.checkpoint.save_interval = 50
    return cfg


def nemotron_3_5_lightning_pretrain_8gpu_gb200_bf16_8k_deterministic_config() -> (
    PretrainConfigContainer
):
    """Return a deterministic Nemotron 3.5 Lightning BF16 8K pretraining config for GB200.

    Bridge names this recipe ``nemotron_3_5_lightning_pretrain_8k_deterministic_config``.
    Applies Bridge's determinism overrides to
    :func:`nemotron_3_5_lightning_pretrain_8gpu_gb200_bf16_8k_config`; see
    :func:`nemotron_3_nano_pretrain_8gpu_gb200_bf16_deterministic_config` for the
    determinism environment.
    """
    cfg = nemotron_3_5_lightning_pretrain_8gpu_gb200_bf16_8k_config()
    transformer = cfg.model.transformer
    transformer.deterministic_mode = True
    transformer.cross_entropy_loss_fusion = False
    # Only the MoE aux-loss fusion is non-deterministic; fused TopK routing stays on.
    transformer.moe_router_aux_loss_fusion = False
    return cfg


def nemotron_3_5_lightning_pretrain_8gpu_gb200_bf16_8k_fsdp_config() -> PretrainConfigContainer:
    """Return the Nemotron 3.5 Lightning BF16 8K Megatron FSDP config for GB200.

    Bridge names this recipe ``nemotron_3_5_lightning_pretrain_8k_fsdp_config``.
    """
    cfg = nemotron_3_5_lightning_pretrain_8gpu_gb200_bf16_8k_config()
    cfg.ddp.use_megatron_fsdp = True
    cfg.ddp.megatron_fsdp_main_grads_dtype = torch.float32
    cfg.ddp.megatron_fsdp_grad_comm_dtype = torch.bfloat16
    cfg.checkpoint.load = None
    cfg.checkpoint.ckpt_format = "fsdp_dtensor"
    return cfg


def nemotron_3_super_pretrain_16gpu_h100_bf16_config() -> PretrainConfigContainer:
    """Return a pre-training config for Nemotron 3 Super (120B-A12B LatentMoE).

    This is a Latent MoE model with Multi-Token Prediction (MTP). Default parallelism:
    - TP=8, PP=1, EP=16, SP=True

    Besides the module's launch environment, Bridge also exports
    NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN=8, NVLINK_DOMAIN_SIZE=8 and USE_MNNVL=0.

    Returns:
        PretrainConfigContainer: Pre-training configuration for Nemotron 3 Super.
    """
    cfg = _pretrain_common()
    cfg.model = AutoBridge.from_hf_pretrained(_NEMOTRON_3_SUPER_HF_MODEL_ID).get_model_config()
    cfg.model.seq_length = 8192
    transformer = cfg.model.transformer
    transformer.tensor_model_parallel_size = 8
    transformer.sequence_parallel = True
    transformer.pipeline_dtype = torch.bfloat16
    transformer.expert_tensor_parallel_size = 1
    transformer.expert_model_parallel_size = 16
    transformer.moe_flex_dispatcher_backend = "hybridep"
    transformer.use_fused_weighted_squared_relu = True
    transformer.init_method_std = 0.014
    transformer.apply_rope_fusion = False
    transformer.attention_backend = AttnBackend.fused
    transformer.cross_entropy_fusion_impl = "te"
    transformer.calculate_per_token_loss = True
    # The Hugging Face config has one shared MTP block; it runs for two prediction depths.
    transformer.mtp_num_layers = 2
    transformer.cuda_graph_impl = "transformer_engine"
    transformer.cuda_graph_modules = ["attn", "mamba", "moe_router", "moe_preprocess"]
    cfg.train.train_iters = 100
    cfg.train.global_batch_size = 1024
    cfg.train.micro_batch_size = 1
    cfg.train.manual_gc = False
    cfg.train.manual_gc_interval = 0
    cfg.validation.eval_interval = 1000
    cfg.optimizer.lr = 4.5e-4
    cfg.optimizer.min_lr = 4.5e-6
    cfg.optimizer.use_precision_aware_optimizer = True
    cfg.optimizer.main_params_dtype = torch.float16
    cfg.optimizer.exp_avg_dtype = torch.bfloat16
    cfg.optimizer.exp_avg_sq_dtype = torch.bfloat16
    cfg.optimizer.overlap_param_gather = False
    cfg.scheduler.lr_warmup_iters = 40
    cfg.scheduler.lr_decay_iters = 100
    cfg.scheduler.lr_decay_style = "WSD"
    cfg.ddp.grad_reduce_in_fp32 = False
    cfg.ddp.overlap_grad_reduce = False
    cfg.ddp.average_in_collective = False
    cfg.data.dataset.sequence_length = 8192
    cfg.data.dataset.mmap_bin_files = False
    cfg.data.dataloader.num_workers = 1
    # Bridge's default Super tokenizer: the shared Nemotron 3 tokenizer of the Nano repository.
    cfg.tokenizer.tokenizer_model = _NEMOTRON_3_NANO_HF_MODEL_ID
    cfg.checkpoint.save_interval = 200
    cfg.checkpoint.async_save = True
    # Asynchronous saves need the persistent checkpoint worker.
    cfg.checkpoint.use_persistent_ckpt_worker = True
    cfg.checkpoint.ckpt_assume_constant_structure = True
    cfg.checkpoint.dist_ckpt_strictness = "log_all"
    return cfg


def nemotron_3_super_pretrain_64gpu_h100_bf16_config() -> PretrainConfigContainer:
    """Return the convergence-oriented Nemotron 3 Super config for 64 H100 GPUs.

    Bridge exposes this configuration as ``nemotron_3_super_pretrain_config``.
    Its execution layout (TP1/PP2/EP32) matches the canonical H100 performance
    recipe while it retains natural routing, runtime checks, and checkpointing
    for real-data training evidence.

    Besides the module's launch environment, Bridge also exports
    CUDA_DEVICE_MAX_CONNECTIONS=32, NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN=8,
    NUM_OF_TOKENS_PER_CHUNK_COMBINE_API=64, NVLINK_DOMAIN_SIZE=8, USE_MNNVL=0,
    NVTE_FWD_LAYERNORM_SM_MARGIN=20 and NVTE_BWD_LAYERNORM_SM_MARGIN=20.

    Returns:
        BF16 pretraining configuration for 64 H100 GPUs.
    """
    cfg = nemotron_3_super_pretrain_16gpu_h100_bf16_config()
    cfg.model.seq_length = 4096
    transformer = cfg.model.transformer
    transformer.tensor_model_parallel_size = 1
    transformer.sequence_parallel = False
    transformer.pipeline_model_parallel_size = 2
    transformer.expert_model_parallel_size = 32
    transformer.moe_token_dispatcher_type = "flex"
    transformer.moe_flex_dispatcher_num_sms = 32
    # At this shape, 1.1x capacity gives each expert 10% headroom over the balanced load.
    transformer.moe_expert_capacity_factor = 1.1
    transformer.moe_pad_expert_input_to_capacity = True
    transformer.apply_rope_fusion = True
    transformer.cuda_graph_impl = "none"
    transformer.cuda_graph_modules = []
    transformer.recompute_granularity = "selective"
    # Fixed-capacity dispatch keeps MoE replay collectives shape-stable while full MoE
    # recompute provides the measured H100 activation headroom.
    transformer.recompute_modules = ["layernorm", "moe_act", "moe", "core_attn"]
    cfg.train.global_batch_size = 1280
    cfg.optimizer.main_grads_dtype = torch.bfloat16
    cfg.data.dataset.sequence_length = 4096
    cfg.dist.distributed_timeout_minutes = 15
    return cfg


def nemotron_3_super_pretrain_64gpu_gb200_bf16_config() -> PretrainConfigContainer:
    """Return the Nemotron 3 Super BF16 pretraining config for 64 GB200 GPUs.

    This is the convergence-oriented counterpart of the canonical 64-GPU
    performance recipe. It uses the same GB200 parallel layout, NCCL EP
    dispatcher and CUDA graph scopes while retaining natural expert routing,
    runtime validation, and checkpointing.

    Besides the module's launch environment, Bridge also exports
    CUDA_DEVICE_MAX_CONNECTIONS=32, NCCL_EP_HT_EM_PULL_PUSH=1 (NCCL EP
    high-throughput expert-major mode: pull dispatch, push combine),
    NVTE_FWD_LAYERNORM_SM_MARGIN=20 and NVTE_BWD_LAYERNORM_SM_MARGIN=20. As for
    :func:`nemotron_3_nano_pretrain_8gpu_gb200_bf16_config`, Bridge also gives
    each NCCL EP rank only its own GPU.

    Returns:
        GB200 BF16 pretraining configuration.
    """
    cfg = _pretrain_common()
    cfg.model = AutoBridge.from_hf_pretrained(_NEMOTRON_3_SUPER_HF_MODEL_ID).get_model_config()
    cfg.model.seq_length = 8192
    transformer = cfg.model.transformer
    transformer.tensor_model_parallel_size = 2
    transformer.sequence_parallel = True
    transformer.pipeline_dtype = torch.bfloat16
    transformer.expert_tensor_parallel_size = 1
    transformer.expert_model_parallel_size = 64
    transformer.moe_token_dispatcher_type = "flex"
    transformer.moe_flex_dispatcher_backend = "ncclep"
    transformer.moe_flex_dispatcher_num_sms = 32
    transformer.moe_use_grouped_tensor = True
    transformer.use_fused_weighted_squared_relu = True
    transformer.init_method_std = 0.014
    transformer.attention_backend = AttnBackend.fused
    transformer.cross_entropy_fusion_impl = "te"
    transformer.calculate_per_token_loss = True
    # The Hugging Face config has one shared MTP block; it runs for two prediction depths.
    transformer.mtp_num_layers = 2
    transformer.cuda_graph_impl = "transformer_engine"
    transformer.cuda_graph_modules = ["attn", "mamba", "moe_router", "moe_preprocess"]
    cfg.train.train_iters = 39735
    cfg.train.global_batch_size = 512
    cfg.train.micro_batch_size = 1
    cfg.train.manual_gc = False
    cfg.train.manual_gc_interval = 0
    cfg.validation.eval_interval = 1000
    cfg.optimizer.lr = 4.5e-4
    cfg.optimizer.min_lr = 4.5e-6
    cfg.scheduler.lr_warmup_iters = 333
    cfg.scheduler.lr_decay_style = "WSD"
    cfg.ddp.grad_reduce_in_fp32 = False
    cfg.ddp.average_in_collective = False
    cfg.data.dataset.sequence_length = 8192
    cfg.data.dataset.mmap_bin_files = False
    cfg.data.dataloader.num_workers = 1
    # Bridge's default Super tokenizer: the shared Nemotron 3 tokenizer of the Nano repository.
    cfg.tokenizer.tokenizer_model = _NEMOTRON_3_NANO_HF_MODEL_ID
    cfg.checkpoint.save_interval = 200
    cfg.checkpoint.async_save = True
    # Asynchronous saves need the persistent checkpoint worker.
    cfg.checkpoint.use_persistent_ckpt_worker = True
    cfg.checkpoint.ckpt_assume_constant_structure = True
    cfg.checkpoint.dist_ckpt_strictness = "log_all"
    return cfg


def nemotron_3_ultra_pretrain_24gpu_h100_bf16_config() -> PretrainConfigContainer:
    """Return a pre-training config for Nemotron 3 Ultra on 24 H100 GPUs (TP1/PP3/EP8).

    Besides the module's launch environment, Bridge also exports
    NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN=8, NVLINK_DOMAIN_SIZE=8 and USE_MNNVL=0.

    Returns:
        Pre-training configuration for Nemotron 3 Ultra.
    """
    cfg = _pretrain_common()
    cfg.model = AutoBridge.from_hf_pretrained(_NEMOTRON_3_ULTRA_HF_MODEL_ID).get_model_config()
    cfg.model.seq_length = 8192
    transformer = cfg.model.transformer
    transformer.pipeline_model_parallel_size = 3
    transformer.sequence_parallel = True
    transformer.pipeline_dtype = torch.bfloat16
    transformer.expert_tensor_parallel_size = 1
    transformer.expert_model_parallel_size = 8
    transformer.moe_token_dispatcher_type = "flex"
    transformer.moe_flex_dispatcher_backend = "hybridep"
    transformer.use_fused_weighted_squared_relu = True
    transformer.init_method_std = 0.014
    transformer.apply_rope_fusion = False
    transformer.attention_backend = AttnBackend.fused
    transformer.cross_entropy_fusion_impl = "te"
    transformer.calculate_per_token_loss = True
    # The Hugging Face config has one shared MTP block; it runs for two prediction depths.
    transformer.mtp_num_layers = 2
    cfg.train.train_iters = 39735
    cfg.train.global_batch_size = 3072
    cfg.train.micro_batch_size = 1
    cfg.train.manual_gc = False
    cfg.train.manual_gc_interval = 0
    cfg.validation.eval_interval = 1000
    cfg.optimizer.lr = 2.5e-4
    cfg.optimizer.min_lr = 2.5e-4
    cfg.scheduler.lr_warmup_iters = 0
    cfg.scheduler.lr_decay_style = "constant"
    cfg.ddp.average_in_collective = False
    cfg.data.dataset.sequence_length = 8192
    cfg.data.dataset.mmap_bin_files = False
    cfg.data.dataloader.num_workers = 1
    cfg.tokenizer.tokenizer_model = _NEMOTRON_3_ULTRA_HF_MODEL_ID
    cfg.rng.te_rng_tracker = True
    cfg.checkpoint.save_interval = 200
    cfg.checkpoint.async_save = True
    # Asynchronous saves need the persistent checkpoint worker.
    cfg.checkpoint.use_persistent_ckpt_worker = True
    cfg.checkpoint.async_write_results_mp_mode = "spawn"
    cfg.checkpoint.ckpt_assume_constant_structure = True
    cfg.checkpoint.dist_ckpt_strictness = "log_all"
    return cfg


def nemotron_3_ultra_pretrain_256gpu_h100_bf16_fsdp_config() -> PretrainConfigContainer:
    """Return a convergence-safe Nemotron 3 Ultra pretrain config for 256 H100 GPUs.

    The execution policy adopts the memory-feasible TP4/PP1/EP64 Megatron-FSDP
    shape derived from the performance configuration. It intentionally keeps
    BF16 compute, natural expert routing, numerical checks, and the library
    recipe's training objective.

    Besides the module's launch environment, Bridge also exports
    CUDA_DEVICE_MAX_CONNECTIONS=8, NCCL_BUFFSIZE=262144,
    NVTE_FWD_LAYERNORM_SM_MARGIN=20 and NVTE_BWD_LAYERNORM_SM_MARGIN=20.

    Returns:
        H100 BF16 Megatron-FSDP pretraining configuration.
    """
    cfg = nemotron_3_ultra_pretrain_24gpu_h100_bf16_config()
    cfg.model.mamba_chunk_size = 256
    transformer = cfg.model.transformer
    transformer.tensor_model_parallel_size = 4
    transformer.pipeline_model_parallel_size = 1
    transformer.expert_model_parallel_size = 64
    # Stateful DeepEP/HybridEP dispatch cannot be replayed by the full-layer activation
    # checkpoint used to fit Ultra on H100; use the stateless all-to-all dispatcher.
    transformer.moe_token_dispatcher_type = "alltoall"
    transformer.moe_flex_dispatcher_backend = None
    transformer.moe_router_fusion = True
    transformer.apply_rope_fusion = True
    transformer.cross_entropy_fusion_impl = "native"
    transformer.recompute_granularity = "full"
    transformer.recompute_method = "block"
    # Recompute every model layer: the 64-layer performance setting leaves too little
    # headroom for naturally routed real-data batches on 80-GB H100s.
    transformer.recompute_num_layers = 108
    transformer.mlp_chunks_for_training = 64
    transformer.init_model_with_meta_device = True
    cfg.train.global_batch_size = 512
    cfg.train.manual_gc = True
    cfg.train.manual_gc_interval = 100
    cfg.optimizer.use_precision_aware_optimizer = True
    cfg.optimizer.exp_avg_dtype = torch.bfloat16
    cfg.optimizer.exp_avg_sq_dtype = torch.bfloat16
    cfg.ddp.use_megatron_fsdp = True
    cfg.ddp.check_for_large_grads = True
    cfg.ddp.megatron_fsdp_enable_fine_grained_param_gather = True
    cfg.ddp.megatron_fsdp_grad_comm_dtype = torch.float32
    cfg.ddp.megatron_fsdp_main_grads_dtype = torch.float32
    cfg.ddp.megatron_fsdp_use_decoupled_grad = True
    cfg.ddp.suggested_communication_unit_size = 1
    cfg.dist.distributed_timeout_minutes = 30
    cfg.dist.high_priority_stream_groups = ["ep"]
    cfg.logger.log_interval = 1
    cfg.logger.log_throughput = True
    cfg.checkpoint.ckpt_format = "fsdp_dtensor"
    return cfg


def nemotron_3_ultra_pretrain_256gpu_gb200_bf16_ep16_config() -> PretrainConfigContainer:
    """Return a verified Nemotron 3 Ultra BF16 pretrain config for 256 GB200 GPUs.

    The recipe uses TP4/PP4/EP16 natural-routing NCCL EP dispatch with targeted
    expert activation offload and selective attention/layernorm recompute. It
    retains numerical checks and the library recipe's optimizer, scheduler, and
    training objective.

    Besides the module's launch environment, Bridge also exports
    CUDA_DEVICE_MAX_CONNECTIONS=32, NCCL_EP_HT_EM_PULL_PUSH=1 (NCCL EP
    high-throughput expert-major mode: pull dispatch, push combine),
    NVTE_FWD_LAYERNORM_SM_MARGIN=20, NVTE_BWD_LAYERNORM_SM_MARGIN=20, and the
    NVTE_CPU_OFFLOAD_V1=1 and NVTE_CUTEDSL_FUSED_GROUPED_MLP=1 that the
    ``fused_group_mlp`` activation offload needs. As for
    :func:`nemotron_3_nano_pretrain_8gpu_gb200_bf16_config`, Bridge also gives
    each NCCL EP rank only its own GPU.

    Returns:
        GB200 BF16 distributed-optimizer pretraining configuration.
    """
    cfg = nemotron_3_ultra_pretrain_24gpu_h100_bf16_config()
    transformer = cfg.model.transformer
    # TP4/PP4/EP16 fits naturally routed real-data batches while keeping each NCCL EP group
    # inside one NVLink domain.
    transformer.tensor_model_parallel_size = 4
    transformer.pipeline_model_parallel_size = 4
    transformer.expert_model_parallel_size = 16
    transformer.moe_flex_dispatcher_backend = "ncclep"
    transformer.moe_flex_dispatcher_num_sms = 32
    transformer.moe_hybridep_pad_uneven_dispatch_inputs = True
    transformer.moe_router_fusion = True
    transformer.use_transformer_engine_op_fuser = True
    transformer.apply_rope_fusion = True
    transformer.cross_entropy_fusion_impl = "native"
    transformer.fine_grained_activation_offloading = True
    transformer.min_offloaded_tensor_size = 350_000_000
    transformer.offload_modules = ["fused_group_mlp"]
    transformer.fine_grained_offloading_max_inflight_offloads = 1
    # Flash Attention recomputes its largest intermediates. Layernorm recompute adds enough
    # headroom for natural-routing expert hotspots; weighted-SReLU cannot use Transformer
    # Engine's BF16 moe_act recompute.
    transformer.recompute_granularity = "selective"
    transformer.recompute_modules = ["core_attn", "layernorm"]
    cfg.train.global_batch_size = 256
    cfg.train.manual_gc = True
    cfg.train.manual_gc_interval = 100
    cfg.optimizer.use_precision_aware_optimizer = True
    cfg.ddp.check_for_large_grads = True
    cfg.ddp.num_buckets = 48
    cfg.dist.distributed_timeout_minutes = 30
    cfg.dist.high_priority_stream_groups = ["ep"]
    cfg.logger.log_interval = 1
    cfg.logger.log_throughput = True
    return cfg


def nemotron_3_ultra_pretrain_256gpu_gb200_bf16_ep16_deterministic_config() -> (
    PretrainConfigContainer
):
    """Return a deterministic Nemotron 3 Ultra BF16 pretrain config for 256 GB200 GPUs.

    Applies Bridge's determinism overrides to
    :func:`nemotron_3_ultra_pretrain_256gpu_gb200_bf16_ep16_config`; see
    :func:`nemotron_3_nano_pretrain_8gpu_gb200_bf16_deterministic_config` for the
    determinism environment.
    """
    cfg = nemotron_3_ultra_pretrain_256gpu_gb200_bf16_ep16_config()
    transformer = cfg.model.transformer
    transformer.deterministic_mode = True
    transformer.cross_entropy_loss_fusion = False
    # Only the MoE aux-loss fusion is non-deterministic; fused TopK routing stays on.
    transformer.moe_router_aux_loss_fusion = False
    return cfg
