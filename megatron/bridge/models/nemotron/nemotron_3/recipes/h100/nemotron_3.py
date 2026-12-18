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
# (pretraining) and
# https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/c935cf1354b6b5e953b5fddc2d031e6237374be6/src/megatron/bridge/recipes/nemotronh/h100/nemotron_3_nano_4b.py
# https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/c935cf1354b6b5e953b5fddc2d031e6237374be6/src/megatron/bridge/recipes/nemotronh/h100/nemotron_3_nano.py
# https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/c935cf1354b6b5e953b5fddc2d031e6237374be6/src/megatron/bridge/recipes/nemotronh/h100/nemotron_3_super.py
# https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/c935cf1354b6b5e953b5fddc2d031e6237374be6/src/megatron/bridge/recipes/nemotronh/h100/nemotron_3_ultra.py
# (SFT and PEFT).

"""Nemotron-3 and Nemotron-3.5 H100 pretraining, SFT and LoRA recipes for MLM's training loop.

Each pretraining recipe follows the Megatron Bridge recipe of the same name at
98c436ee3a9a484643e40cc6814dcd1e531073ef (``recipes/nemotronh/h100``; unchanged on
Bridge main through 7ba8133b3), adapted to native MLM config ownership. No separate
Bridge package is required. Bridge's private 64-GPU H100 Super recipe (public there
as ``nemotron_3_super_pretrain_config``) is public here. The GB200 recipes are in
``megatron.bridge.models.nemotron.nemotron_3.recipes.gb200.nemotron_3``.

The ``*_sft_*`` recipes follow Bridge's H100 SFT recipes of the same name at
c935cf1354b6b5e953b5fddc2d031e6237374be6, adapted the same way: full fine-tuning on
data that _sft_common() packs offline into fixed-width rows, SQuAD or (for the
``*_openmathinstruct2_packed_*`` recipes) OpenMathInstruct-2, with the checkpoint's own
tokenizer and vocabulary. Training reads the tokenizer and the dataset from the Hugging
Face Hub (or their caches). Set cfg.checkpoint.pretrained_checkpoint to a Megatron
checkpoint of the same model to fine-tune it; without one, training starts from random
weights.

The ``*_peft_*`` recipes follow Bridge's H100 PEFT recipes of the same name at
c935cf1354b6b5e953b5fddc2d031e6237374be6: LoRA (cfg.model.peft) on the same packed
data. They require cfg.checkpoint.pretrained_checkpoint, a Megatron checkpoint of the
model, which training loads and freezes before it attaches the adapters; their own
checkpoints hold the adapters and the training state. Bridge's ``peft_scheme`` argument
is not ported: native PEFT trains LoRA adapters only.

Bridge's Megatron FSDP recipe ``nemotron_3_ultra_pretrain_256gpu_h100_bf16_fsdp_config``
and its ``nemotron_3_ultra_pretrain_24gpu_h100_bf16_config`` are not ported. Megatron FSDP
needs fsdp_dtensor checkpoints, which MLM's config-only pretrain() does not accept
yet, and the 24-GPU layout puts about 21.5B routed-expert parameters on each rank,
more than an 80-GB H100 holds.

As in Bridge, each model comes from its Hugging Face config through
``AutoBridge.get_model_config()``: constructing a recipe reads that config, not
the model weights. Nemotron 3.5 Lightning is built, like Bridge's, from the
Nemotron 3 Nano config with two multi-token prediction depths added.

Launch a recipe from the repository root with MLM's recipe runner:

    MODULE=megatron.bridge.models.nemotron.nemotron_3.recipes.h100.nemotron_3
    python -m torch.distributed.run --nproc-per-node=8 examples/bridge/recipes/run_recipe.py \\
        --recipe $MODULE:nemotron_3_nano_4b_pretrain_8gpu_h100_bf16_config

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
from megatron.core.transformer.enums import AttnBackend
from megatron.training.config import PretrainConfigContainer
from megatron.training.config.comm_overlap import CommOverlapConfig
from megatron.training.config.mixed_precision import bf16_mixed
from megatron.training.peft import LoRAConfig

_NEMOTRON_3_NANO_4B_HF_MODEL_ID = "nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16"
_NEMOTRON_3_NANO_4B_HF_MODEL_REVISION = "dfaf35de3e30f1867dd8dbc38a7fc9fb52d3914f"
_NEMOTRON_3_NANO_HF_MODEL_ID = "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16"
_NEMOTRON_3_5_LIGHTNING_HF_MODEL_ID = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"
_NEMOTRON_3_5_LIGHTNING_HF_MODEL_REVISION = "b3caaabed0263651a17dc1f2d4ce97e794f76c44"
_NEMOTRON_3_SUPER_HF_MODEL_ID = "nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16"
_NEMOTRON_3_ULTRA_HF_MODEL_ID = "nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16"
_OPENMATHINSTRUCT2_REVISION = "469216e3f46f4dacf476b382e192485ea51a143e"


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
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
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
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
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
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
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
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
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
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    return cfg


def nemotron_3_nano_4b_sft_8gpu_h100_bf16_config() -> PretrainConfigContainer:
    """Return the 2K packed full-SFT config for Nemotron 3 Nano 4B on eight H100 GPUs.

    Recommended parallelism is TP=1, PP=1, CP=1, DP=8.
    """
    cfg = _sft_common()
    cfg.model = AutoBridge.from_hf_pretrained(
        _NEMOTRON_3_NANO_4B_HF_MODEL_ID, revision=_NEMOTRON_3_NANO_4B_HF_MODEL_REVISION
    ).get_model_config()
    cfg.model.seq_length = 2048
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
    transformer.moe_grouped_gemm = False
    transformer.moe_permute_fusion = False
    transformer.moe_shared_expert_overlap = False
    transformer.moe_token_dispatcher_type = "allgather"
    transformer.pipeline_dtype = torch.bfloat16
    transformer.attention_backend = None
    transformer.offload_modules = None
    cfg.mixed_precision = "bf16_mixed"
    cfg.train.train_iters = 100
    cfg.train.global_batch_size = 32
    cfg.validation.eval_interval = 0
    cfg.validation.eval_iters = 0
    cfg.optimizer.adam_beta2 = 0.95
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    cfg.scheduler.lr_warmup_iters = 10
    cfg.scheduler.lr_decay_iters = 100
    cfg.data.dataset.seed = 1234
    cfg.tokenizer.tokenizer_model = _NEMOTRON_3_NANO_4B_HF_MODEL_ID
    cfg.logger.log_throughput = True
    cfg.checkpoint.load = None
    cfg.checkpoint.dist_ckpt_strictness = "log_all"
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    return cfg


def nemotron_3_nano_4b_sft_8gpu_h100_bf16_32k_config() -> PretrainConfigContainer:
    """Return the 32K packed full-SFT config for Nemotron 3 Nano 4B on eight H100 GPUs.

    Parallelism is TP=2 with sequence parallelism, PP=1, CP=2, DP=2. Bridge's TP=1 layout runs out
    of memory on 80 GB H100 GPUs, in both frameworks.
    """
    cfg = nemotron_3_nano_4b_sft_8gpu_h100_bf16_config()
    cfg.model.seq_length = 32768
    transformer = cfg.model.transformer
    transformer.tensor_model_parallel_size = 2
    transformer.sequence_parallel = True
    transformer.context_parallel_size = 2
    transformer.cp_comm_type = "a2a"
    # CP SFT needs per-token loss accounting: a CP rank can receive no supervised labels.
    transformer.cross_entropy_loss_fusion = False
    transformer.calculate_per_token_loss = True
    cfg.train.global_batch_size = 8
    cfg.ddp.average_in_collective = False
    cfg.data.dataset.seq_length = 32768
    cfg.data.dataset.offline_packing_specs.packed_sequence_size = 32768
    # Offline packs align each sequence to lcm(2 * CP, CP * TP) for context and sequence parallelism.
    cfg.data.dataset.offline_packing_specs.pad_seq_to_mult = 4
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    return cfg


def nemotron_3_nano_sft_8gpu_h100_bf16_config() -> PretrainConfigContainer:
    """Return a full SFT config for Nemotron 3 Nano (30B-A3B MoE).

    Default parallelism: TP=1, PP=1, EP=8, SP=False, with DeepEP token dispatch.
    """
    cfg = _sft_common()
    cfg.model = AutoBridge.from_hf_pretrained(_NEMOTRON_3_NANO_HF_MODEL_ID).get_model_config()
    cfg.model.seq_length = 2048
    transformer = cfg.model.transformer
    transformer.pipeline_dtype = torch.bfloat16
    transformer.expert_tensor_parallel_size = 1
    transformer.expert_model_parallel_size = 8
    transformer.moe_token_dispatcher_type = "flex"
    transformer.moe_flex_dispatcher_backend = "deepep"
    # Bridge's deprecated moe_hybridep_num_sms=16, which Megatron Core routes to this field.
    transformer.moe_flex_dispatcher_num_sms = 16
    transformer.moe_shared_expert_overlap = False
    transformer.moe_router_fusion = False
    transformer.moe_permute_fusion = True
    transformer.moe_grouped_gemm = True
    transformer.use_fused_weighted_squared_relu = True
    transformer.init_method_std = 0.0173
    transformer.apply_rope_fusion = False
    transformer.attention_backend = AttnBackend.fused
    transformer.calculate_per_token_loss = True
    transformer.cross_entropy_loss_fusion = True
    transformer.cross_entropy_fusion_impl = "native"
    transformer.offload_modules = None
    cfg.mixed_precision = "bf16_mixed"
    cfg.validation.eval_interval = 500
    cfg.optimizer.adam_beta2 = 0.95
    cfg.optimizer.weight_decay = 0.1
    cfg.optimizer.overlap_param_gather = True
    cfg.ddp.overlap_grad_reduce = True
    cfg.tokenizer.tokenizer_model = _NEMOTRON_3_NANO_HF_MODEL_ID
    cfg.logger.log_interval = 10
    cfg.logger.log_timers_to_tensorboard = False
    cfg.checkpoint.save_interval = 200
    cfg.checkpoint.ckpt_assume_constant_structure = True
    cfg.checkpoint.dist_ckpt_strictness = "log_all"
    cfg.rng.seed = 1234
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    return cfg


def nemotron_3_5_lightning_sft_config() -> PretrainConfigContainer:
    """Return a full SFT config for Nemotron 3.5 Lightning.

    Nemotron 3.5 Lightning is Nemotron 3 Nano with two multi-token prediction depths
    that share one attention + MoE layer. The layout is the Nano SFT recipe's.
    """
    cfg = nemotron_3_nano_sft_8gpu_h100_bf16_config()
    transformer = cfg.model.transformer
    transformer.mtp_num_layers = 2
    transformer.mtp_hybrid_override_pattern = "*E"
    transformer.mtp_use_repeated_layer = True
    transformer.mtp_loss_scaling_factor = 0.3
    cfg.model.extra_checkpoint_metadata.update(
        hf_model_id=_NEMOTRON_3_5_LIGHTNING_HF_MODEL_ID,
        hf_model_revision=_NEMOTRON_3_5_LIGHTNING_HF_MODEL_REVISION,
    )
    cfg.tokenizer.tokenizer_model = _NEMOTRON_3_5_LIGHTNING_HF_MODEL_ID
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    return cfg


def nemotron_3_5_lightning_sft_openmathinstruct2_packed_config() -> PretrainConfigContainer:
    """Return the 4K packed OpenMathInstruct-2 full-SFT config for Nemotron 3.5 Lightning.

    Parallelism: TP=2 with sequence parallelism, EP=8, and selective recompute.
    """
    cfg = nemotron_3_5_lightning_sft_config()
    cfg.model.seq_length = 4096
    transformer = cfg.model.transformer
    transformer.tensor_model_parallel_size = 2
    transformer.sequence_parallel = True
    transformer.recompute_granularity = "selective"
    transformer.recompute_modules = ["moe", "layernorm", "core_attn", "mlp"]
    # The preset applies at finalize and owns the DDP gradient-reduction dtype.
    cfg.mixed_precision = bf16_mixed()
    cfg.mixed_precision.grad_reduce_in_fp32 = False
    cfg.train.train_iters = 100
    cfg.train.manual_gc = True
    cfg.train.manual_gc_interval = 100
    cfg.train.empty_unused_memory_level = 2
    cfg.validation.eval_interval = 0
    cfg.validation.eval_iters = 0
    cfg.optimizer.overlap_param_gather = False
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
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    return cfg


def nemotron_3_super_sft_16gpu_h100_bf16_config() -> PretrainConfigContainer:
    """Return a full SFT config for Nemotron 3 Super (120B-A12B LatentMoE).

    Default parallelism: TP=8, PP=1, EP=16, SP=True.

    Besides the module's launch environment, Bridge also exports
    NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN=8, NVLINK_DOMAIN_SIZE=8 and USE_MNNVL=0.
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
    transformer.moe_flex_dispatcher_backend = "hybridep"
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
    # The preset applies at finalize and owns the DDP gradient-reduction dtype.
    cfg.mixed_precision = bf16_mixed()
    cfg.mixed_precision.grad_reduce_in_fp32 = False
    cfg.train.train_iters = 100
    cfg.train.global_batch_size = 32
    cfg.optimizer.adam_beta2 = 0.95
    cfg.optimizer.weight_decay = 0.1
    cfg.optimizer.use_precision_aware_optimizer = True
    cfg.optimizer.main_params_dtype = torch.float16
    cfg.optimizer.exp_avg_dtype = torch.bfloat16
    cfg.optimizer.exp_avg_sq_dtype = torch.bfloat16
    # Bridge's default Super tokenizer: the shared Nemotron 3 tokenizer of the Nano repository.
    cfg.tokenizer.tokenizer_model = _NEMOTRON_3_NANO_HF_MODEL_ID
    cfg.rng.seed = 1234
    cfg.rng.te_rng_tracker = True
    cfg.logger.log_interval = 10
    cfg.checkpoint.save_interval = 200
    cfg.checkpoint.async_save = True
    # Asynchronous saves need the persistent checkpoint worker.
    cfg.checkpoint.use_persistent_ckpt_worker = True
    cfg.checkpoint.ckpt_assume_constant_structure = True
    cfg.checkpoint.dist_ckpt_strictness = "log_all"
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    return cfg


def nemotron_3_super_sft_16gpu_h100_bf16_32k_config() -> PretrainConfigContainer:
    """Return the 32K full-SFT config for Nemotron 3 Super on 16 H100 GPUs.

    Long-context SFT uses a PP8/CP2 layout: TP=1, PP=8, CP=2, EP=2. As in Bridge, the
    32K sequence length applies to the model, while SQuAD is packed into the base
    recipe's 2048-token rows.

    Besides the module's launch environment, Bridge also exports
    CUDA_DEVICE_MAX_CONNECTIONS=1, NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN=8,
    NVLINK_DOMAIN_SIZE=8 and USE_MNNVL=0.
    """
    cfg = nemotron_3_super_sft_16gpu_h100_bf16_config()
    cfg.model.seq_length = 32768
    transformer = cfg.model.transformer
    transformer.tensor_model_parallel_size = 1
    transformer.sequence_parallel = False
    transformer.pipeline_model_parallel_size = 8
    # The last stage also owns the output projection and loss: it keeps four decoder
    # layers, and each earlier stage takes 12.
    transformer.num_layers_in_last_pipeline_stage = 4
    transformer.context_parallel_size = 2
    transformer.cp_comm_type = "a2a"
    transformer.expert_model_parallel_size = 2
    # CP SFT needs per-token loss accounting: a CP rank can receive no supervised labels.
    transformer.cross_entropy_loss_fusion = False
    cfg.train.global_batch_size = 2
    cfg.comm_overlap = CommOverlapConfig(tp_comm_overlap=False, batch_p2p_comm=False)
    cfg.ddp.average_in_collective = False
    # The first step compiles and autotunes Triton kernels stage by stage through the
    # eight-stage pipeline, so stage 0 can wait past the 10-minute default timeout.
    cfg.dist.distributed_timeout_minutes = 30
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    return cfg


def nemotron_3_ultra_sft_384gpu_h100_bf16_openmathinstruct2_packed_config() -> (
    PretrainConfigContainer
):
    """Return a packed OpenMathInstruct-2 full-SFT config for Nemotron 3 Ultra on 384 H100 GPUs.

    The layout is Bridge's H100 full-SFT starting point: 48 nodes at TP=2 (with
    sequence parallelism), PP=12 and EP=16, with selective activation recompute.

    Besides the module's launch environment, Bridge also exports
    CUDA_DEVICE_MAX_CONNECTIONS=1, NVTE_NORM_FWD_USE_CUDNN=1, NVTE_NORM_BWD_USE_CUDNN=1,
    NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN=8, NVLINK_DOMAIN_SIZE=8 and USE_MNNVL=0.
    Export TORCHINDUCTOR_COMPILE_THREADS=1 before Python starts as well: on Python 3.12
    before 3.12.8, Inductor's forked compile workers can deadlock in this recipe's long
    first step.
    """
    cfg = _sft_common()
    cfg.model = AutoBridge.from_hf_pretrained(_NEMOTRON_3_ULTRA_HF_MODEL_ID).get_model_config()
    cfg.model.seq_length = 4096
    # Decoder layers per pipeline stage, as in Bridge: 9 on each of stages 0-7, then 10, 10,
    # 11 and 5. The last stage also holds the output layer and the two-depth MTP block.
    cfg.model.hybrid_layer_pattern = (
        "MEMEMEM*E|MEMEM*EME|MEMEM*EME|MEMEM*EME|MEM*EMEME|MEM*EMEME|MEM*EMEME|M*EMEMEME|"
        "M*EMEMEMEM|*EMEMEM*EM|EMEMEM*EMEM|EMEME"
    )
    transformer = cfg.model.transformer
    transformer.tensor_model_parallel_size = 2
    transformer.pipeline_model_parallel_size = 12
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
    transformer.recompute_granularity = "selective"
    transformer.recompute_modules = ["moe", "core_attn", "moe_act"]
    cfg.mixed_precision = "bf16_mixed"
    cfg.validation.eval_interval = 50
    cfg.optimizer.min_lr = 5e-7
    cfg.optimizer.weight_decay = 0.1
    cfg.optimizer.overlap_param_gather = True
    cfg.scheduler.lr_warmup_iters = 250
    cfg.scheduler.lr_decay_iters = 1000
    cfg.ddp.overlap_grad_reduce = True
    # The first step pays one-time startup costs (HybridEP setup, kernel compilation) stage
    # by stage through the twelve-stage pipeline, past the 10-minute default timeout.
    cfg.dist.distributed_timeout_minutes = 90
    dataset = cfg.data.dataset
    dataset.seq_length = 4096
    dataset.hf_dataset.dataset_name = "openmathinstruct2"
    dataset.hf_validation_proportion = 0.05
    dataset.offline_packing_specs.packed_sequence_size = 4096
    dataset.offline_packing_specs.tokenizer_model_name = (
        "nvidia--NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16"
    )
    cfg.data.dataloader.num_workers = 2
    cfg.tokenizer.tokenizer_model = _NEMOTRON_3_ULTRA_HF_MODEL_ID
    cfg.rng.te_rng_tracker = True
    cfg.checkpoint.save_interval = 250
    cfg.checkpoint.async_save = True
    # Asynchronous saves need the persistent checkpoint worker.
    cfg.checkpoint.use_persistent_ckpt_worker = True
    cfg.checkpoint.async_write_results_mp_mode = "spawn"
    cfg.checkpoint.ckpt_assume_constant_structure = True
    cfg.checkpoint.dist_ckpt_strictness = "log_all"
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    return cfg


def nemotron_3_nano_4b_peft_8gpu_h100_bf16_config() -> PretrainConfigContainer:
    """Return the 2K packed attention-LoRA config for Nemotron 3 Nano 4B on eight H100 GPUs.

    Recommended parallelism is TP=1, PP=1, CP=1, DP=8. Rank-8 adapters train on the
    attention projections of the frozen base set in cfg.checkpoint.pretrained_checkpoint.
    """
    cfg = _sft_common()
    cfg.model = AutoBridge.from_hf_pretrained(
        _NEMOTRON_3_NANO_4B_HF_MODEL_ID, revision=_NEMOTRON_3_NANO_4B_HF_MODEL_REVISION
    ).get_model_config()
    cfg.model.seq_length = 2048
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
    transformer.moe_grouped_gemm = False
    transformer.moe_permute_fusion = False
    transformer.moe_shared_expert_overlap = False
    transformer.moe_token_dispatcher_type = "allgather"
    transformer.pipeline_dtype = torch.bfloat16
    transformer.attention_backend = None
    transformer.offload_modules = None
    cfg.model.peft = LoRAConfig(target_modules=["linear_qkv", "linear_proj"], dim=8, alpha=16)
    cfg.mixed_precision = "bf16_mixed"
    cfg.train.train_iters = 100
    cfg.train.global_batch_size = 32
    cfg.validation.eval_interval = 0
    cfg.validation.eval_iters = 0
    cfg.optimizer.lr = 1e-4
    cfg.optimizer.adam_beta2 = 0.95
    cfg.optimizer.weight_decay = 0.033  # Bridge's effective constant scheduler weight decay.
    cfg.scheduler.lr_warmup_iters = 10
    cfg.scheduler.lr_decay_iters = 100
    cfg.data.dataset.seed = 1234
    # Bridge's LoRA recipe aligns each packed sequence to 4 tokens (its SFT recipe to 1).
    cfg.data.dataset.offline_packing_specs.pad_seq_to_mult = 4
    cfg.tokenizer.tokenizer_model = _NEMOTRON_3_NANO_4B_HF_MODEL_ID
    cfg.logger.log_throughput = True
    cfg.checkpoint.load = None
    cfg.checkpoint.dist_ckpt_strictness = "log_all"
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    return cfg


def nemotron_3_nano_peft_8gpu_h100_bf16_config() -> PretrainConfigContainer:
    """Return a LoRA config for Nemotron 3 Nano (30B-A3B MoE).

    Default parallelism: TP=1, PP=1, EP=8, SP=False, with DeepEP token dispatch. Adapters
    train on the attention, Mamba and MoE projections; the routed experts of a layer share
    one adapter per projection on each expert-parallel rank, and the shared expert has its
    own.
    """
    cfg = _sft_common()
    cfg.model = AutoBridge.from_hf_pretrained(_NEMOTRON_3_NANO_HF_MODEL_ID).get_model_config()
    cfg.model.seq_length = 2048
    transformer = cfg.model.transformer
    transformer.pipeline_dtype = torch.bfloat16
    transformer.expert_tensor_parallel_size = 1
    transformer.expert_model_parallel_size = 8
    transformer.moe_token_dispatcher_type = "flex"
    transformer.moe_flex_dispatcher_backend = "deepep"
    # Bridge's deprecated moe_hybridep_num_sms=16, which Megatron Core routes to this field.
    transformer.moe_flex_dispatcher_num_sms = 16
    transformer.moe_shared_expert_overlap = False
    transformer.moe_router_fusion = False
    transformer.moe_permute_fusion = True
    transformer.moe_grouped_gemm = True
    transformer.use_fused_weighted_squared_relu = True
    transformer.init_method_std = 0.0173
    transformer.apply_rope_fusion = False
    transformer.attention_backend = AttnBackend.fused
    transformer.calculate_per_token_loss = True
    transformer.cross_entropy_loss_fusion = True
    transformer.cross_entropy_fusion_impl = "native"
    transformer.offload_modules = None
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
    cfg.validation.eval_interval = 500
    cfg.optimizer.lr = 1e-4
    cfg.optimizer.adam_beta2 = 0.95
    cfg.optimizer.weight_decay = 0.1
    cfg.optimizer.overlap_param_gather = True
    cfg.ddp.overlap_grad_reduce = True
    cfg.tokenizer.tokenizer_model = _NEMOTRON_3_NANO_HF_MODEL_ID
    cfg.logger.log_interval = 10
    cfg.logger.log_timers_to_tensorboard = False
    cfg.checkpoint.save_interval = 200
    cfg.checkpoint.ckpt_assume_constant_structure = True
    cfg.checkpoint.dist_ckpt_strictness = "log_all"
    cfg.rng.seed = 1234
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    return cfg


def nemotron_3_5_lightning_peft_config() -> PretrainConfigContainer:
    """Return a LoRA config for Nemotron 3.5 Lightning.

    Nemotron 3.5 Lightning is Nemotron 3 Nano with two multi-token prediction depths
    that share one attention + MoE layer, which gets adapters too. The layout and the
    adapters are the Nano LoRA recipe's.
    """
    cfg = nemotron_3_nano_peft_8gpu_h100_bf16_config()
    transformer = cfg.model.transformer
    transformer.mtp_num_layers = 2
    transformer.mtp_hybrid_override_pattern = "*E"
    transformer.mtp_use_repeated_layer = True
    transformer.mtp_loss_scaling_factor = 0.3
    cfg.model.extra_checkpoint_metadata.update(
        hf_model_id=_NEMOTRON_3_5_LIGHTNING_HF_MODEL_ID,
        hf_model_revision=_NEMOTRON_3_5_LIGHTNING_HF_MODEL_REVISION,
    )
    cfg.tokenizer.tokenizer_model = _NEMOTRON_3_5_LIGHTNING_HF_MODEL_ID
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    return cfg


def nemotron_3_super_peft_1gpu_h100_bf16_config() -> PretrainConfigContainer:
    """Return a LoRA config for Nemotron 3 Super (120B-A12B LatentMoE) at TP=1, EP=1.

    Default parallelism: TP=1, PP=1, EP=1, as in Bridge. The frozen BF16 base alone
    needs about 240 GB, so it does not fit one H100; the 16-GPU recipe below is the H100
    layout. Adapters train on the attention, Mamba and MoE projections, including the
    shared multi-token prediction layer.

    Besides the module's launch environment, Bridge also exports
    NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN=1, NVLINK_DOMAIN_SIZE=8 and USE_MNNVL=0.
    """
    cfg = _sft_common()
    cfg.model = AutoBridge.from_hf_pretrained(_NEMOTRON_3_SUPER_HF_MODEL_ID).get_model_config()
    cfg.model.seq_length = 2048
    transformer = cfg.model.transformer
    # Bridge also asks for sequence parallelism, which its finalize turns off at TP=1.
    transformer.pipeline_dtype = torch.bfloat16
    transformer.expert_tensor_parallel_size = 1
    transformer.expert_model_parallel_size = 1
    transformer.moe_flex_dispatcher_backend = "hybridep"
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
    cfg.optimizer.lr = 1e-4
    cfg.optimizer.adam_beta2 = 0.95
    cfg.optimizer.weight_decay = 0.1
    cfg.optimizer.overlap_param_gather = True
    cfg.ddp.overlap_grad_reduce = True
    # Bridge's default Super tokenizer: the shared Nemotron 3 tokenizer of the Nano repository.
    cfg.tokenizer.tokenizer_model = _NEMOTRON_3_NANO_HF_MODEL_ID
    cfg.rng.seed = 1234
    cfg.rng.te_rng_tracker = True
    cfg.logger.log_interval = 10
    cfg.checkpoint.save_interval = 200
    cfg.checkpoint.async_save = True
    # Asynchronous saves need the persistent checkpoint worker.
    cfg.checkpoint.use_persistent_ckpt_worker = True
    cfg.checkpoint.ckpt_assume_constant_structure = True
    cfg.checkpoint.dist_ckpt_strictness = "log_all"
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    return cfg


def nemotron_3_super_peft_16gpu_h100_bf16_config() -> PretrainConfigContainer:
    """Return the 16-H100 BF16 LoRA config for Nemotron 3 Super.

    Default parallelism: TP=8 with sequence parallelism, PP=1, EP=16. The adapters are the
    1-GPU recipe's.

    Besides the module's launch environment, Bridge also exports
    NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN=8, NVLINK_DOMAIN_SIZE=8 and USE_MNNVL=0.
    """
    cfg = nemotron_3_super_peft_1gpu_h100_bf16_config()
    transformer = cfg.model.transformer
    transformer.tensor_model_parallel_size = 8
    transformer.sequence_parallel = True
    transformer.expert_model_parallel_size = 16
    cfg.train.global_batch_size = 16
    # Keep checkpoint saves ordered after all data-parallel collectives.
    cfg.optimizer.overlap_param_gather = False
    cfg.ddp.overlap_grad_reduce = False
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    return cfg


def nemotron_3_ultra_peft_32gpu_h100_bf16_openmathinstruct2_packed_config() -> (
    PretrainConfigContainer
):
    """Return a packed OpenMathInstruct-2 LoRA config for Nemotron 3 Ultra on 32 H100 GPUs.

    Parallelism: TP=2 with sequence parallelism, PP=4, EP=8, with selective activation
    recompute. Adapters train on the attention, Mamba and MoE projections.

    Besides the module's launch environment, Bridge also exports
    NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN=8, NVLINK_DOMAIN_SIZE=8 and USE_MNNVL=0.
    """
    cfg = _sft_common()
    cfg.model = AutoBridge.from_hf_pretrained(_NEMOTRON_3_ULTRA_HF_MODEL_ID).get_model_config()
    cfg.model.seq_length = 4096
    # Bridge's even split of the 108 decoder layers over four pipeline stages, written out:
    # 27 layers per stage. The last stage also holds the output layer and the MTP block.
    cfg.model.hybrid_layer_pattern = (
        "MEMEMEM*EMEMEM*EMEMEMEM*EME|MEMEM*EMEMEM*EMEMEMEM*EMEME|"
        "MEM*EMEMEM*EMEMEMEM*EMEMEME|M*EMEMEM*EMEMEMEM*EMEMEMEME"
    )
    transformer = cfg.model.transformer
    transformer.tensor_model_parallel_size = 2
    transformer.pipeline_model_parallel_size = 4
    transformer.sequence_parallel = True
    transformer.pipeline_dtype = torch.bfloat16
    transformer.expert_tensor_parallel_size = 1
    transformer.expert_model_parallel_size = 8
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
    transformer.recompute_granularity = "selective"
    transformer.recompute_modules = [
        "moe",
        "layernorm",
        "core_attn",
        "moe_act",
        "mlp",
        "shared_experts",
    ]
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
    cfg.validation.eval_interval = 50
    cfg.optimizer.lr = 1e-4
    cfg.optimizer.min_lr = 1e-5
    cfg.optimizer.weight_decay = 0.1
    cfg.optimizer.overlap_param_gather = True
    cfg.scheduler.lr_warmup_iters = 250
    cfg.scheduler.lr_decay_iters = 1000
    cfg.ddp.overlap_grad_reduce = True
    # The first step compiles kernels stage by stage through the pipeline: about 9.5 minutes
    # on 32 H100s with empty caches, with stage 0 waiting about 6 of them for its first
    # backward.
    cfg.dist.distributed_timeout_minutes = 90
    dataset = cfg.data.dataset
    dataset.seq_length = 4096
    dataset.hf_dataset.dataset_name = "openmathinstruct2"
    dataset.hf_validation_proportion = 0.05
    dataset.offline_packing_specs.packed_sequence_size = 4096
    dataset.offline_packing_specs.tokenizer_model_name = (
        "nvidia--NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16"
    )
    cfg.data.dataloader.num_workers = 2
    cfg.tokenizer.tokenizer_model = _NEMOTRON_3_ULTRA_HF_MODEL_ID
    cfg.rng.te_rng_tracker = True
    cfg.checkpoint.save_interval = 250
    cfg.checkpoint.async_save = True
    # Asynchronous saves need the persistent checkpoint worker.
    cfg.checkpoint.use_persistent_ckpt_worker = True
    cfg.checkpoint.ckpt_assume_constant_structure = True
    cfg.checkpoint.dist_ckpt_strictness = "log_all"
    cfg.forward_step = "megatron.training.forward_steps.llm_step:forward_step"
    return cfg
