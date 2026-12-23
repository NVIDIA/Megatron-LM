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
# https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/98c436ee3a9a484643e40cc6814dcd1e531073ef/src/megatron/bridge/recipes/nemotronh/h100/nemotron_3_ultra.py
# https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/98c436ee3a9a484643e40cc6814dcd1e531073ef/src/megatron/bridge/recipes/nemotronh/gb200/nemotron_3_nano.py
# https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/98c436ee3a9a484643e40cc6814dcd1e531073ef/src/megatron/bridge/recipes/nemotronh/gb200/nemotron_3_super.py
# https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/98c436ee3a9a484643e40cc6814dcd1e531073ef/src/megatron/bridge/recipes/nemotronh/gb200/nemotron_3_ultra.py
# (pretraining) and
# https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/c935cf1354b6b5e953b5fddc2d031e6237374be6/src/megatron/bridge/recipes/nemotronh/gb200/nemotron_3_nano.py
# https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/c935cf1354b6b5e953b5fddc2d031e6237374be6/src/megatron/bridge/recipes/nemotronh/gb200/nemotron_3_super.py
# https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/c935cf1354b6b5e953b5fddc2d031e6237374be6/src/megatron/bridge/recipes/nemotronh/h100/nemotron_3_nano.py
# (SFT and PEFT).

"""Nemotron-3 and Nemotron-3.5 GB200 pretraining, SFT and LoRA recipes for MLM's training loop.

Each pretraining recipe follows the Megatron Bridge recipe of the same name at
98c436ee3a9a484643e40cc6814dcd1e531073ef (``recipes/nemotronh/gb200``; unchanged on
Bridge main through 7ba8133b3), adapted to native MLM config ownership. No separate
Bridge package is required. Bridge's ``nemotron_3_5_lightning_pretrain_8k*`` recipes
are named ``nemotron_3_5_lightning_pretrain_8gpu_gb200_bf16_8k*`` here so that their
names carry their hardware. As in Bridge, they build on the H100 Lightning recipe in
``megatron.bridge.models.nemotron.nemotron_3.recipes.h100.nemotron_3``.

The Lightning SFT recipes follow Bridge at c935cf1354b6b5e953b5fddc2d031e6237374be6.
They pack OpenMathInstruct-2 or SQuAD offline into fixed-width rows with the checkpoint's
tokenizer. Set cfg.checkpoint.pretrained_checkpoint to a Megatron checkpoint of the model
to fine-tune it. Otherwise training starts from random weights.

``nemotron_3_super_peft_16gpu_gb200_bf16_config`` follows Bridge's GB200 PEFT recipe of
the same name at that commit: LoRA (cfg.model.peft) with the H100 LoRA recipes'
adapters. Like them, it requires cfg.checkpoint.pretrained_checkpoint, the frozen base.

Bridge's Megatron FSDP recipe ``nemotron_3_5_lightning_pretrain_8k_fsdp_config`` is not
ported: Megatron FSDP needs fsdp_dtensor checkpoints, which MLM's config-only
pretrain() does not accept yet.

As in Bridge, each model comes from its Hugging Face config through
``AutoBridge.get_model_config()``: constructing a recipe reads that config, not
the model weights. Nemotron 3.5 Lightning is built, like Bridge's, from the
Nemotron 3 Nano config with two multi-token prediction depths added.

Launch a recipe from the repository root with MLM's recipe runner:

    MODULE=megatron.bridge.models.nemotron.nemotron_3.recipes.gb200.nemotron_3
    python -m torch.distributed.run --nproc-per-node=8 examples/bridge/recipes/run_recipe.py \\
        --recipe $MODULE:nemotron_3_nano_pretrain_8gpu_gb200_bf16_config

The recipes keep Bridge's Hugging Face tokenizers, which load at startup from each
repository's main branch (MLM's TokenizerConfig has no revision field). Where a
recipe leaves the model's vocabulary size unset, the tokenizer sets it. The
pretraining recipes default to mock data; set cfg.data.dataset.blend to train on
tokenized data.

Native configs carry no process environment. Bridge launches every recipe here
with the variables below; export them before launching. Recipes that need more
list them in their docstrings.

    NCCL_GRAPH_REGISTER=0 NCCL_NVLS_ENABLE=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    TORCH_NCCL_AVOID_RECORD_STREAMS=1 TORCH_NCCL_HIGH_PRIORITY=1
"""

import torch

from megatron.bridge import AutoBridge
from megatron.bridge.models.common.recipes.common import _pretrain_common, _sft_common
from megatron.bridge.models.nemotron.nemotron_3.recipes.h100.nemotron_3 import (
    _NEMOTRON_3_5_LIGHTNING_HF_MODEL_ID,
    _NEMOTRON_3_5_LIGHTNING_HF_MODEL_REVISION,
    nemotron_3_5_lightning_pretrain_config,
)
from megatron.core.transformer.enums import AttnBackend
from megatron.training.config import PretrainConfigContainer
from megatron.training.config.mixed_precision import bf16_mixed
from megatron.training.peft import LoRAConfig

_OPENMATHINSTRUCT2_REVISION = "469216e3f46f4dacf476b382e192485ea51a143e"
_NEMOTRON_3_NANO_HF_MODEL_ID = "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16"
_NEMOTRON_3_SUPER_HF_MODEL_ID = "nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16"
_NEMOTRON_3_ULTRA_HF_MODEL_ID = "nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16"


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
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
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
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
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
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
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
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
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
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    return cfg


def nemotron_3_ultra_pretrain_256gpu_gb200_bf16_ep16_deterministic_config() -> (
    PretrainConfigContainer
):
    """Return a deterministic Nemotron 3 Ultra BF16 pretrain config for 256 GB200 GPUs.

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
    each NCCL EP rank only its own GPU. See
    :func:`nemotron_3_nano_pretrain_8gpu_gb200_bf16_deterministic_config` for the
    determinism environment.

    Returns:
        Deterministic GB200 BF16 distributed-optimizer pretraining configuration.
    """
    cfg = _pretrain_common()
    cfg.model = AutoBridge.from_hf_pretrained(_NEMOTRON_3_ULTRA_HF_MODEL_ID).get_model_config()
    cfg.model.seq_length = 8192
    transformer = cfg.model.transformer
    # TP4/PP4/EP16 fits naturally routed real-data batches while keeping each NCCL EP group
    # inside one NVLink domain.
    transformer.tensor_model_parallel_size = 4
    transformer.pipeline_model_parallel_size = 4
    transformer.sequence_parallel = True
    transformer.pipeline_dtype = torch.bfloat16
    transformer.expert_tensor_parallel_size = 1
    transformer.expert_model_parallel_size = 16
    transformer.moe_token_dispatcher_type = "flex"
    transformer.moe_flex_dispatcher_backend = "ncclep"
    transformer.moe_flex_dispatcher_num_sms = 32
    transformer.moe_hybridep_pad_uneven_dispatch_inputs = True
    transformer.moe_router_fusion = True
    transformer.use_fused_weighted_squared_relu = True
    transformer.use_transformer_engine_op_fuser = True
    transformer.init_method_std = 0.014
    transformer.attention_backend = AttnBackend.fused
    transformer.calculate_per_token_loss = True
    # The Hugging Face config has one shared MTP block; it runs for two prediction depths.
    transformer.mtp_num_layers = 2
    transformer.fine_grained_activation_offloading = True
    transformer.min_offloaded_tensor_size = 350_000_000
    transformer.offload_modules = ["fused_group_mlp"]
    transformer.fine_grained_offloading_max_inflight_offloads = 1
    # Flash Attention recomputes its largest intermediates. Layernorm recompute adds enough
    # headroom for natural-routing expert hotspots; weighted-SReLU cannot use Transformer
    # Engine's BF16 moe_act recompute.
    transformer.recompute_granularity = "selective"
    transformer.recompute_modules = ["core_attn", "layernorm"]
    cfg.train.train_iters = 39735
    cfg.train.global_batch_size = 256
    cfg.train.micro_batch_size = 1
    cfg.validation.eval_interval = 1000
    cfg.optimizer.lr = 2.5e-4
    cfg.optimizer.min_lr = 2.5e-4
    cfg.optimizer.use_precision_aware_optimizer = True
    cfg.scheduler.lr_warmup_iters = 0
    cfg.scheduler.lr_decay_style = "constant"
    cfg.ddp.average_in_collective = False
    cfg.ddp.check_for_large_grads = True
    cfg.ddp.num_buckets = 48
    cfg.dist.distributed_timeout_minutes = 30
    cfg.dist.high_priority_stream_groups = ["ep"]
    cfg.data.dataset.sequence_length = 8192
    cfg.data.dataset.mmap_bin_files = False
    cfg.data.dataloader.num_workers = 1
    cfg.tokenizer.tokenizer_model = _NEMOTRON_3_ULTRA_HF_MODEL_ID
    cfg.rng.te_rng_tracker = True
    cfg.logger.log_interval = 1
    cfg.logger.log_throughput = True
    cfg.checkpoint.save_interval = 200
    cfg.checkpoint.async_save = True
    # Asynchronous saves need the persistent checkpoint worker.
    cfg.checkpoint.use_persistent_ckpt_worker = True
    cfg.checkpoint.async_write_results_mp_mode = "spawn"
    cfg.checkpoint.ckpt_assume_constant_structure = True
    cfg.checkpoint.dist_ckpt_strictness = "log_all"
    transformer.deterministic_mode = True
    transformer.cross_entropy_loss_fusion = False
    # Only the MoE aux-loss fusion is non-deterministic; fused TopK routing stays on.
    transformer.moe_router_aux_loss_fusion = False
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    return cfg


def _lightning_sft_common() -> PretrainConfigContainer:
    """Build the shared EP8 Lightning config with two prediction depths on one MTP layer."""
    cfg = _sft_common()
    cfg.model = AutoBridge.from_hf_pretrained(_NEMOTRON_3_NANO_HF_MODEL_ID).get_model_config()
    transformer = cfg.model.transformer
    transformer.pipeline_dtype = torch.bfloat16
    transformer.expert_tensor_parallel_size = 1
    transformer.expert_model_parallel_size = 8
    transformer.moe_token_dispatcher_type = "flex"
    transformer.moe_shared_expert_overlap = False
    transformer.moe_router_fusion = False
    transformer.moe_permute_fusion = True
    transformer.moe_grouped_gemm = True
    transformer.use_fused_weighted_squared_relu = True
    transformer.init_method_std = 0.0173
    transformer.apply_rope_fusion = False
    transformer.attention_backend = AttnBackend.fused
    transformer.calculate_per_token_loss = True
    transformer.cross_entropy_fusion_impl = "native"
    transformer.offload_modules = None
    transformer.mtp_num_layers = 2
    transformer.mtp_hybrid_override_pattern = "*E"
    transformer.mtp_use_repeated_layer = True
    transformer.mtp_loss_scaling_factor = 0.3
    cfg.model.extra_checkpoint_metadata.update(
        hf_model_id=_NEMOTRON_3_5_LIGHTNING_HF_MODEL_ID,
        hf_model_revision=_NEMOTRON_3_5_LIGHTNING_HF_MODEL_REVISION,
    )
    cfg.tokenizer.tokenizer_model = _NEMOTRON_3_5_LIGHTNING_HF_MODEL_ID
    cfg.optimizer.adam_beta2 = 0.95
    cfg.optimizer.weight_decay = 0.1
    cfg.ddp.overlap_grad_reduce = True
    cfg.logger.log_timers_to_tensorboard = False
    cfg.checkpoint.ckpt_assume_constant_structure = True
    cfg.checkpoint.dist_ckpt_strictness = "log_all"
    cfg.rng.seed = 1234
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    return cfg


def nemotron_3_5_lightning_sft_8gpu_gb200_bf16_openmathinstruct2_packed_tp1_config() -> (
    PretrainConfigContainer
):
    """Return the TP1 4K packed OpenMathInstruct-2 full-SFT config for Nemotron 3.5 Lightning.

    Bridge names this recipe ``nemotron_3_5_lightning_sft_openmathinstruct2_packed_tp1_config``.
    It runs TP=1, EP=8 on eight GB200 GPUs with NCCL EP token dispatch and no
    activation recompute.

    Besides the module's launch environment, Bridge also exports
    CUDA_DEVICE_MAX_CONNECTIONS=32, NCCL_EP_HT_EM_PULL_PUSH=1 (NCCL EP high-throughput
    expert-major mode: pull dispatch, push combine), NVTE_FWD_LAYERNORM_SM_MARGIN=20,
    NVTE_BWD_LAYERNORM_SM_MARGIN=20, NVTE_NORM_FWD_USE_CUDNN=1 and
    NVTE_NORM_BWD_USE_CUDNN=1. As for :func:`nemotron_3_nano_pretrain_8gpu_gb200_bf16_config`,
    Bridge also gives each NCCL EP rank only its own GPU.
    """
    cfg = _lightning_sft_common()
    cfg.model.seq_length = 4096
    transformer = cfg.model.transformer
    transformer.cross_entropy_loss_fusion = True
    transformer.tensor_model_parallel_size = 1
    transformer.sequence_parallel = False
    transformer.moe_flex_dispatcher_backend = "ncclep"
    transformer.moe_flex_dispatcher_num_sms = 32
    transformer.moe_use_grouped_tensor = True
    transformer.recompute_granularity = None
    transformer.recompute_modules = None
    # The preset applies at finalize and owns the DDP gradient-reduction dtype.
    cfg.mixed_precision = bf16_mixed()
    cfg.mixed_precision.grad_reduce_in_fp32 = False
    cfg.train.train_iters = 100
    cfg.train.manual_gc = True
    cfg.train.manual_gc_interval = 100
    cfg.train.empty_unused_memory_level = 0
    cfg.validation.eval_interval = 0
    cfg.validation.eval_iters = 0
    cfg.optimizer.overlap_param_gather = True
    cfg.scheduler.lr_warmup_iters = 10
    cfg.scheduler.lr_decay_iters = 100
    cfg.ddp.average_in_collective = False
    cfg.ddp.check_for_large_grads = True
    dataset = cfg.data.dataset
    dataset.seq_length = 4096
    dataset.hf_dataset.dataset_name = "openmathinstruct2"
    dataset.hf_dataset.load_kwargs = {"revision": _OPENMATHINSTRUCT2_REVISION}
    dataset.hf_validation_proportion = 0.05
    dataset.offline_packing_specs.packed_sequence_size = 4096
    dataset.offline_packing_specs.pad_seq_to_mult = 2
    dataset.offline_packing_specs.tokenizer_model_name = _NEMOTRON_3_5_LIGHTNING_HF_MODEL_ID
    cfg.data.dataloader.num_workers = 2
    cfg.logger.log_interval = 1
    cfg.logger.log_throughput = True
    cfg.logger.tensorboard_dir = None
    cfg.checkpoint.load = None
    cfg.checkpoint.save_interval = 100
    cfg.checkpoint.save_optim = False
    cfg.checkpoint.save_rng = False
    cfg.dist.distributed_timeout_minutes = 120
    return cfg


def nemotron_3_5_lightning_sft_8gpu_gb200_bf16_32k_config() -> PretrainConfigContainer:
    """Return the Nemotron 3.5 Lightning 32K packed full-SFT config for eight GB200 GPUs.

    Bridge names this recipe ``nemotron_3_5_lightning_sft_32k_config``. Recommended
    parallelism is TP=1, PP=1, CP=2, EP=8 with HybridEP, DP=4.
    """
    cfg = _lightning_sft_common()
    cfg.model.seq_length = 32768
    transformer = cfg.model.transformer
    transformer.context_parallel_size = 2
    transformer.cp_comm_type = "a2a"
    transformer.moe_flex_dispatcher_backend = "hybridep"
    transformer.moe_flex_dispatcher_num_sms = 16
    # Packed (THD) rows give expert-parallel ranks uneven token counts; Bridge pads HybridEP's
    # dispatch inputs for eager packed recipes.
    transformer.moe_hybridep_pad_uneven_dispatch_inputs = True
    # CP SFT needs per-token loss accounting: a CP rank can receive no supervised labels.
    transformer.cross_entropy_loss_fusion = False
    transformer.recompute_granularity = "selective"
    transformer.recompute_modules = ["moe", "layernorm", "core_attn", "mlp"]
    cfg.mixed_precision = "bf16_mixed"
    cfg.validation.eval_interval = 500
    cfg.optimizer.overlap_param_gather = False
    cfg.ddp.average_in_collective = False
    cfg.data.dataset.seq_length = 32768
    cfg.data.dataset.offline_packing_specs.packed_sequence_size = 32768
    # Offline packs align each sequence to 2 * CP.
    cfg.data.dataset.offline_packing_specs.pad_seq_to_mult = 4
    cfg.logger.log_interval = 10
    cfg.checkpoint.save_interval = 200
    return cfg


def nemotron_3_5_lightning_sft_8gpu_gb200_bf16_32k_deterministic_config() -> (
    PretrainConfigContainer
):
    """Return a deterministic Nemotron 3.5 Lightning 32K packed full-SFT config for GB200.

    Bridge names this recipe ``nemotron_3_5_lightning_sft_32k_deterministic_config``.
    Applies Bridge's determinism overrides to
    :func:`nemotron_3_5_lightning_sft_8gpu_gb200_bf16_32k_config`; see
    :func:`nemotron_3_nano_pretrain_8gpu_gb200_bf16_deterministic_config` for the
    determinism environment.
    """
    cfg = nemotron_3_5_lightning_sft_8gpu_gb200_bf16_32k_config()
    transformer = cfg.model.transformer
    transformer.deterministic_mode = True
    transformer.cross_entropy_loss_fusion = False
    # Only the MoE aux-loss fusion is non-deterministic; fused TopK routing stays on.
    transformer.moe_router_aux_loss_fusion = False
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    return cfg


def nemotron_3_super_peft_16gpu_gb200_bf16_config() -> PretrainConfigContainer:
    """Return the BF16 LoRA config for Nemotron 3 Super on 16 GB200 GPUs in one NVL72 domain.

    Uses TP=8 with sequence parallelism, EP=16 and multi-node NVLink HybridEP, FP32
    optimizer state and gradient reduction, synchronous saves, and numerical checks. It
    keeps the H100 LoRA recipes' adapters, objective and learning-rate policy. All
    expert-parallel ranks must sit in one NVLink domain.

    Bridge's recipe also sets checkpoint.exit_on_missing_checkpoint, which its LoRA setup
    never reads: it resumes adapters only when a checkpoint exists. MLM's LoRA setup would
    exit on the first launch, before any adapter checkpoint exists, so the setting stays
    off here.

    Besides the module's launch environment, Bridge also exports
    NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN=16, NVLINK_DOMAIN_SIZE=72 and USE_MNNVL=1.
    """
    cfg = _sft_common()
    cfg.model = AutoBridge.from_hf_pretrained(_NEMOTRON_3_SUPER_HF_MODEL_ID).get_model_config()
    cfg.model.seq_length = 2048
    transformer = cfg.model.transformer
    transformer.tensor_model_parallel_size = 8
    transformer.sequence_parallel = True
    transformer.pipeline_dtype = torch.bfloat16
    transformer.expert_tensor_parallel_size = 1
    transformer.expert_model_parallel_size = 16
    transformer.moe_token_dispatcher_type = "flex"
    transformer.moe_flex_dispatcher_backend = "hybridep"
    # Packed (THD) rows give expert-parallel ranks uneven token counts; Bridge pads HybridEP's
    # dispatch inputs for eager packed recipes.
    transformer.moe_hybridep_pad_uneven_dispatch_inputs = True
    transformer.moe_shared_expert_overlap = False
    transformer.use_fused_weighted_squared_relu = True
    transformer.init_method_std = 0.014
    transformer.apply_rope_fusion = False
    transformer.attention_backend = AttnBackend.fused
    transformer.calculate_per_token_loss = True
    # Packed SFT masks are incompatible with Mamba CUDA graph capture.
    transformer.cuda_graph_impl = "none"
    transformer.cuda_graph_modules = []
    # The Hugging Face config has one shared MTP block; it runs for two prediction depths.
    transformer.mtp_num_layers = 2
    cfg.model.peft = LoRAConfig(
        target_modules=[
            "linear_qkv",
            "linear_proj",
            "linear_fc1",
            "linear_fc2",
            "in_proj",
            "out_proj",
        ]
    )
    cfg.mixed_precision = "bf16_mixed"
    cfg.train.global_batch_size = 16
    cfg.optimizer.lr = 1e-4
    cfg.optimizer.adam_beta2 = 0.95
    cfg.optimizer.weight_decay = 0.1
    cfg.ddp.check_for_large_grads = True
    # Bridge's default Super tokenizer: the shared Nemotron 3 tokenizer of the Nano repository.
    cfg.tokenizer.tokenizer_model = _NEMOTRON_3_NANO_HF_MODEL_ID
    cfg.rng.seed = 1234
    cfg.rng.te_rng_tracker = True
    cfg.logger.log_interval = 10
    cfg.checkpoint.save_interval = 200
    cfg.checkpoint.ckpt_assume_constant_structure = True
    cfg.checkpoint.dist_ckpt_strictness = "log_all"
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    return cfg
