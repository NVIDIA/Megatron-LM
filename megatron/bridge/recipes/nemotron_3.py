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

Each recipe follows the Megatron Bridge recipe of the same name at commit
98c436ee3a9a484643e40cc6814dcd1e531073ef (``recipes/nemotronh/h100`` and ``gb200``).
Bridge's ``nemotron_3_5_lightning_pretrain_8k*`` GB200 recipes are named
``nemotron_3_5_lightning_pretrain_8gpu_gb200_bf16_8k*`` here so that their names
carry their hardware, and Bridge's private 64-GPU H100 Super recipe (public there
as ``nemotron_3_super_pretrain_config``) is public here.

Architectures are written out as ``Nemotron3Bridge`` converts the Hugging Face
checkpoints named in each recipe, so building a recipe downloads nothing. Hybrid
layer patterns use MLM's unified format: the decoder pattern, then one
``/<pattern>`` per multi-token prediction (MTP) depth.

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

from megatron.bridge.models.hybrid.hybrid_builder import configure_mamba_chunk_size
from megatron.bridge.models.transformer_config import TransformerConfig
from megatron.bridge.recipes.common import _pretrain_common
from megatron.core.activations import squared_relu
from megatron.core.models.hybrid.hybrid_layer_specs import hybrid_stack_spec
from megatron.core.transformer.enums import AttnBackend
from megatron.training.config import PretrainConfigContainer
from megatron.training.models.hybrid import HybridModelConfig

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
    transformer = TransformerConfig(
        num_layers=42,
        hidden_size=3136,
        ffn_hidden_size=12544,
        num_attention_heads=40,
        num_query_groups=8,
        kv_channels=128,
        normalization="RMSNorm",
        layernorm_epsilon=1e-5,
        activation_func=squared_relu,
        add_bias_linear=False,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        attention_softmax_in_fp32=False,
        is_hybrid_model=True,
        mamba_num_heads=96,
        mamba_head_dim=80,
        mamba_num_groups=8,
        mamba_state_dim=128,
        init_method_std=0.02,
        bf16=True,
        params_dtype=torch.bfloat16,
        pipeline_dtype=torch.bfloat16,
        # FP8 stays off. Like Bridge's value, "tensorwise" keeps the FP32 main params and grads in
        # the distributed optimizer rather than in TE's FusedAdam.
        fp8_recipe="tensorwise",
        deallocate_pipeline_outputs=True,
        apply_rope_fusion=True,
        masked_softmax_fusion=True,
        persist_layer_norm=True,
        bias_dropout_fusion=True,
        gradient_accumulation_fusion=True,
        cross_entropy_loss_fusion=True,
    )
    cfg = _pretrain_common()
    cfg.model = HybridModelConfig(
        transformer=transformer,
        vocab_size=131072,
        seq_length=4096,
        hybrid_layer_pattern="M-M-M-MM-M-M*-M-M*-M-M-M*-M-M-MM*-MMM-M-M-",
        # The Mamba scan chunk; HybridModelConfig has no field for it.
        hybrid_stack_spec=configure_mamba_chunk_size(hybrid_stack_spec, 256),
        extra_checkpoint_metadata={
            "hf_model_id": _NEMOTRON_3_NANO_4B_HF_MODEL_ID,
            "hf_model_revision": _NEMOTRON_3_NANO_4B_HF_MODEL_REVISION,
        },
    )
    cfg.train.train_iters = 100
    cfg.train.global_batch_size = 1024
    cfg.train.micro_batch_size = 1
    cfg.train.manual_gc = False
    cfg.train.manual_gc_interval = 0
    cfg.validation.eval_interval = 0
    cfg.validation.eval_iters = 0
    # Bridge applies its scheduler's constant 0.033 every step; MLM's follows the optimizer.
    cfg.optimizer.weight_decay = 0.033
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
    transformer = TransformerConfig(
        num_layers=52,
        hidden_size=2688,
        ffn_hidden_size=1856,
        num_attention_heads=32,
        num_query_groups=2,
        kv_channels=128,
        normalization="RMSNorm",
        layernorm_epsilon=1e-5,
        activation_func=squared_relu,
        add_bias_linear=False,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        attention_softmax_in_fp32=False,
        is_hybrid_model=True,
        mamba_num_heads=64,
        mamba_head_dim=64,
        mamba_num_groups=8,
        mamba_state_dim=128,
        num_moe_experts=128,
        moe_ffn_hidden_size=1856,
        moe_shared_expert_intermediate_size=3712,
        moe_router_topk=6,
        moe_router_num_groups=1,
        moe_router_group_topk=1,
        moe_router_topk_scaling_factor=2.5,
        moe_router_score_function="sigmoid",
        moe_router_enable_expert_bias=True,
        moe_router_dtype="fp32",
        moe_router_load_balancing_type="seq_aux_loss",
        moe_aux_loss_coeff=1e-4,
        init_method_std=0.0173,
        bf16=True,
        params_dtype=torch.bfloat16,
        pipeline_dtype=torch.bfloat16,
        deallocate_pipeline_outputs=True,
        expert_model_parallel_size=8,
        expert_tensor_parallel_size=1,
        moe_token_dispatcher_type="flex",
        moe_flex_dispatcher_backend="hybridep",
        moe_flex_dispatcher_num_sms=16,
        moe_permute_fusion=True,
        use_fused_weighted_squared_relu=True,
        attention_backend=AttnBackend.fused,
        apply_rope_fusion=True,
        masked_softmax_fusion=True,
        persist_layer_norm=True,
        bias_dropout_fusion=True,
        gradient_accumulation_fusion=True,
        cross_entropy_loss_fusion=True,
        cuda_graph_impl="transformer_engine",
        cuda_graph_modules=["attn", "mamba"],
        recompute_granularity="selective",
        recompute_modules=["moe", "layernorm"],
    )
    cfg = _pretrain_common()
    cfg.model = HybridModelConfig(
        transformer=transformer,
        hybrid_layer_pattern="MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME",
        extra_checkpoint_metadata={"hf_model_id": _NEMOTRON_3_NANO_HF_MODEL_ID},
    )
    cfg.train.train_iters = 39735
    cfg.train.global_batch_size = 1024
    cfg.train.micro_batch_size = 1
    cfg.optimizer.lr = 1.6e-3
    cfg.optimizer.min_lr = 1.6e-5
    # Bridge applies its scheduler's constant 0.033 every step; MLM's follows the optimizer.
    cfg.optimizer.weight_decay = 0.033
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
    transformer = TransformerConfig(
        num_layers=52,
        hidden_size=2688,
        ffn_hidden_size=1856,
        num_attention_heads=32,
        num_query_groups=2,
        kv_channels=128,
        normalization="RMSNorm",
        layernorm_epsilon=1e-5,
        activation_func=squared_relu,
        add_bias_linear=False,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        attention_softmax_in_fp32=False,
        is_hybrid_model=True,
        mamba_num_heads=64,
        mamba_head_dim=64,
        mamba_num_groups=8,
        mamba_state_dim=128,
        num_moe_experts=128,
        moe_ffn_hidden_size=1856,
        moe_shared_expert_intermediate_size=3712,
        moe_router_topk=6,
        moe_router_num_groups=1,
        moe_router_group_topk=1,
        moe_router_topk_scaling_factor=2.5,
        moe_router_score_function="sigmoid",
        moe_router_enable_expert_bias=True,
        moe_router_dtype="fp32",
        moe_router_load_balancing_type="seq_aux_loss",
        moe_aux_loss_coeff=1e-4,
        init_method_std=0.0173,
        mtp_num_layers=2,
        mtp_use_repeated_layer=True,
        mtp_loss_scaling_factor=0.3,
        bf16=True,
        params_dtype=torch.bfloat16,
        pipeline_dtype=torch.bfloat16,
        deallocate_pipeline_outputs=True,
        context_parallel_size=2,
        cp_comm_type="p2p",
        expert_model_parallel_size=8,
        expert_tensor_parallel_size=1,
        moe_token_dispatcher_type="flex",
        moe_flex_dispatcher_backend="hybridep",
        moe_flex_dispatcher_num_sms=16,
        moe_permute_fusion=True,
        use_fused_weighted_squared_relu=True,
        attention_backend=AttnBackend.fused,
        apply_rope_fusion=True,
        masked_softmax_fusion=True,
        persist_layer_norm=True,
        bias_dropout_fusion=True,
        gradient_accumulation_fusion=True,
        cross_entropy_loss_fusion=True,
        cuda_graph_impl="transformer_engine",
        cuda_graph_modules=["mamba"],
        recompute_granularity="selective",
        recompute_modules=["moe", "layernorm", "core_attn"],
    )
    cfg = _pretrain_common()
    cfg.model = HybridModelConfig(
        transformer=transformer,
        # The decoder pattern, then two depths of the shared "*E" MTP block.
        hybrid_layer_pattern="MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME/*E/*E",
        extra_checkpoint_metadata={
            "hf_model_id": _NEMOTRON_3_5_LIGHTNING_HF_MODEL_ID,
            "hf_model_revision": _NEMOTRON_3_5_LIGHTNING_HF_MODEL_REVISION,
        },
    )
    cfg.train.train_iters = 39735
    cfg.train.global_batch_size = 512
    cfg.train.micro_batch_size = 1
    cfg.optimizer.lr = 1.6e-3
    cfg.optimizer.min_lr = 1.6e-5
    # Bridge applies its scheduler's constant 0.033 every step; MLM's follows the optimizer.
    cfg.optimizer.weight_decay = 0.033
    cfg.scheduler.lr_warmup_iters = 333
    cfg.ddp.grad_reduce_in_fp32 = False
    cfg.ddp.check_for_large_grads = True
    cfg.ddp.bucket_size = 128 * 1024 * 1024
    cfg.data.dataset.sequence_length = 8192
    cfg.data.dataset.mmap_bin_files = False
    cfg.data.dataloader.num_workers = 8
    cfg.tokenizer.tokenizer_model = _NEMOTRON_3_5_LIGHTNING_HF_MODEL_ID
    cfg.checkpoint.save_interval = 200
    cfg.checkpoint.ckpt_assume_constant_structure = True
    cfg.checkpoint.dist_ckpt_strictness = "log_all"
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
    transformer = TransformerConfig(
        num_layers=52,
        hidden_size=2688,
        ffn_hidden_size=1856,
        num_attention_heads=32,
        num_query_groups=2,
        kv_channels=128,
        normalization="RMSNorm",
        layernorm_epsilon=1e-5,
        activation_func=squared_relu,
        add_bias_linear=False,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        attention_softmax_in_fp32=False,
        is_hybrid_model=True,
        mamba_num_heads=64,
        mamba_head_dim=64,
        mamba_num_groups=8,
        mamba_state_dim=128,
        num_moe_experts=128,
        moe_ffn_hidden_size=1856,
        moe_shared_expert_intermediate_size=3712,
        moe_router_topk=6,
        moe_router_num_groups=1,
        moe_router_group_topk=1,
        moe_router_topk_scaling_factor=2.5,
        moe_router_score_function="sigmoid",
        moe_router_enable_expert_bias=True,
        moe_router_dtype="fp32",
        moe_router_load_balancing_type="seq_aux_loss",
        moe_aux_loss_coeff=1e-4,
        init_method_std=0.0173,
        bf16=True,
        params_dtype=torch.bfloat16,
        pipeline_dtype=torch.bfloat16,
        deallocate_pipeline_outputs=True,
        expert_model_parallel_size=8,
        expert_tensor_parallel_size=1,
        moe_token_dispatcher_type="flex",
        moe_flex_dispatcher_backend="ncclep",
        moe_flex_dispatcher_num_sms=16,
        moe_use_grouped_tensor=True,
        moe_permute_fusion=True,
        use_fused_weighted_squared_relu=True,
        attention_backend=AttnBackend.fused,
        apply_rope_fusion=True,
        masked_softmax_fusion=True,
        persist_layer_norm=True,
        bias_dropout_fusion=True,
        gradient_accumulation_fusion=True,
        cross_entropy_loss_fusion=True,
        cuda_graph_impl="transformer_engine",
        cuda_graph_modules=["attn", "mamba", "moe_router", "moe_preprocess"],
    )
    cfg = _pretrain_common()
    cfg.model = HybridModelConfig(
        transformer=transformer,
        seq_length=4096,
        hybrid_layer_pattern="MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME",
        extra_checkpoint_metadata={"hf_model_id": _NEMOTRON_3_NANO_HF_MODEL_ID},
    )
    cfg.train.train_iters = 39735
    cfg.train.global_batch_size = 512
    cfg.optimizer.lr = 1.6e-3
    cfg.optimizer.min_lr = 1.6e-5
    # Bridge applies its scheduler's constant 0.033 every step; MLM's follows the optimizer.
    cfg.optimizer.weight_decay = 0.033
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
    cfg.model.transformer.deterministic_mode = True
    cfg.model.transformer.cross_entropy_loss_fusion = False
    # Only the MoE aux-loss fusion is non-deterministic; fused TopK routing stays on.
    cfg.model.transformer.moe_router_aux_loss_fusion = False
    return cfg


def nemotron_3_5_lightning_pretrain_8gpu_gb200_bf16_8k_config() -> PretrainConfigContainer:
    """Return the Nemotron 3.5 Lightning BF16 8K pretraining config for eight GB200 GPUs.

    Bridge names this recipe ``nemotron_3_5_lightning_pretrain_8k_config``.
    It keeps the H100 convergence contract and changes only GB200 execution
    settings. Bridge exports the H100 recipe's environment with
    NVLINK_DOMAIN_SIZE=72 and USE_MNNVL=1.
    """
    transformer = TransformerConfig(
        num_layers=52,
        hidden_size=2688,
        ffn_hidden_size=1856,
        num_attention_heads=32,
        num_query_groups=2,
        kv_channels=128,
        normalization="RMSNorm",
        layernorm_epsilon=1e-5,
        activation_func=squared_relu,
        add_bias_linear=False,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        attention_softmax_in_fp32=False,
        is_hybrid_model=True,
        mamba_num_heads=64,
        mamba_head_dim=64,
        mamba_num_groups=8,
        mamba_state_dim=128,
        num_moe_experts=128,
        moe_ffn_hidden_size=1856,
        moe_shared_expert_intermediate_size=3712,
        moe_router_topk=6,
        moe_router_num_groups=1,
        moe_router_group_topk=1,
        moe_router_topk_scaling_factor=2.5,
        moe_router_score_function="sigmoid",
        moe_router_enable_expert_bias=True,
        moe_router_dtype="fp32",
        moe_router_load_balancing_type="seq_aux_loss",
        moe_aux_loss_coeff=1e-4,
        init_method_std=0.0173,
        mtp_num_layers=2,
        mtp_use_repeated_layer=True,
        mtp_loss_scaling_factor=0.3,
        bf16=True,
        params_dtype=torch.bfloat16,
        pipeline_dtype=torch.bfloat16,
        deallocate_pipeline_outputs=True,
        expert_model_parallel_size=8,
        expert_tensor_parallel_size=1,
        moe_token_dispatcher_type="flex",
        moe_flex_dispatcher_backend="hybridep",
        moe_flex_dispatcher_num_sms=16,
        moe_permute_fusion=True,
        use_fused_weighted_squared_relu=True,
        attention_backend=AttnBackend.fused,
        apply_rope_fusion=True,
        masked_softmax_fusion=True,
        persist_layer_norm=True,
        bias_dropout_fusion=True,
        gradient_accumulation_fusion=True,
        cross_entropy_loss_fusion=True,
        cross_entropy_fusion_impl="te",
    )
    cfg = _pretrain_common()
    cfg.model = HybridModelConfig(
        transformer=transformer,
        # The decoder pattern, then two depths of the shared "*E" MTP block.
        hybrid_layer_pattern="MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME/*E/*E",
        extra_checkpoint_metadata={
            "hf_model_id": _NEMOTRON_3_5_LIGHTNING_HF_MODEL_ID,
            "hf_model_revision": _NEMOTRON_3_5_LIGHTNING_HF_MODEL_REVISION,
        },
    )
    cfg.train.train_iters = 39735
    cfg.train.global_batch_size = 512
    cfg.optimizer.lr = 1.6e-3
    cfg.optimizer.min_lr = 1.6e-5
    # Bridge applies its scheduler's constant 0.033 every step; MLM's follows the optimizer.
    cfg.optimizer.weight_decay = 0.033
    cfg.scheduler.lr_warmup_iters = 333
    cfg.ddp.grad_reduce_in_fp32 = False
    cfg.ddp.check_for_large_grads = True
    cfg.ddp.bucket_size = 128 * 1024 * 1024
    cfg.ddp.average_in_collective = False
    cfg.data.dataset.sequence_length = 8192
    cfg.data.dataset.mmap_bin_files = False
    cfg.data.dataloader.num_workers = 8
    cfg.tokenizer.tokenizer_model = _NEMOTRON_3_5_LIGHTNING_HF_MODEL_ID
    cfg.rng.te_rng_tracker = True
    cfg.checkpoint.save_interval = 50
    cfg.checkpoint.ckpt_assume_constant_structure = True
    cfg.checkpoint.dist_ckpt_strictness = "log_all"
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
    cfg.model.transformer.deterministic_mode = True
    cfg.model.transformer.cross_entropy_loss_fusion = False
    # Only the MoE aux-loss fusion is non-deterministic; fused TopK routing stays on.
    cfg.model.transformer.moe_router_aux_loss_fusion = False
    return cfg


def nemotron_3_5_lightning_pretrain_8gpu_gb200_bf16_8k_fsdp_config() -> PretrainConfigContainer:
    """Return the Nemotron 3.5 Lightning BF16 8K Megatron FSDP config for GB200.

    Bridge names this recipe ``nemotron_3_5_lightning_pretrain_8k_fsdp_config``.
    """
    cfg = nemotron_3_5_lightning_pretrain_8gpu_gb200_bf16_8k_config()
    cfg.ddp.use_megatron_fsdp = True
    cfg.ddp.data_parallel_sharding_strategy = "optim_grads_params"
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
    transformer = TransformerConfig(
        num_layers=88,
        hidden_size=4096,
        ffn_hidden_size=2688,
        num_attention_heads=32,
        num_query_groups=2,
        kv_channels=128,
        normalization="RMSNorm",
        layernorm_epsilon=1e-5,
        activation_func=squared_relu,
        add_bias_linear=False,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        attention_softmax_in_fp32=False,
        is_hybrid_model=True,
        mamba_num_heads=128,
        mamba_head_dim=64,
        mamba_num_groups=8,
        mamba_state_dim=128,
        num_moe_experts=512,
        moe_ffn_hidden_size=2688,
        moe_shared_expert_intermediate_size=5376,
        moe_latent_size=1024,
        moe_router_topk=22,
        moe_router_num_groups=1,
        moe_router_group_topk=1,
        moe_router_topk_scaling_factor=5.0,
        moe_router_score_function="sigmoid",
        moe_router_enable_expert_bias=True,
        moe_router_dtype="fp32",
        moe_router_load_balancing_type="seq_aux_loss",
        moe_aux_loss_coeff=1e-4,
        init_method_std=0.014,
        mtp_num_layers=2,
        mtp_use_repeated_layer=True,
        mtp_loss_scaling_factor=0.3,
        calculate_per_token_loss=True,
        bf16=True,
        params_dtype=torch.bfloat16,
        pipeline_dtype=torch.bfloat16,
        tensor_model_parallel_size=8,
        sequence_parallel=True,
        deallocate_pipeline_outputs=True,
        expert_model_parallel_size=16,
        expert_tensor_parallel_size=1,
        moe_flex_dispatcher_backend="hybridep",
        moe_permute_fusion=True,
        use_fused_weighted_squared_relu=True,
        attention_backend=AttnBackend.fused,
        masked_softmax_fusion=True,
        persist_layer_norm=True,
        bias_dropout_fusion=True,
        gradient_accumulation_fusion=True,
        cross_entropy_loss_fusion=True,
        cross_entropy_fusion_impl="te",
        cuda_graph_impl="transformer_engine",
        cuda_graph_modules=["attn", "mamba", "moe_router", "moe_preprocess"],
    )
    cfg = _pretrain_common()
    cfg.model = HybridModelConfig(
        transformer=transformer,
        vocab_size=131072,
        # The decoder pattern, then two depths of the shared "*E" MTP block.
        hybrid_layer_pattern=(
            "MEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEMEM*EMEMEMEMEM*EMEMEMEMEM*EMEMEMEMEM*EMEMEMEM*"
            "EMEMEMEME/*E/*E"
        ),
        extra_checkpoint_metadata={"hf_model_id": _NEMOTRON_3_SUPER_HF_MODEL_ID},
    )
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
    transformer = TransformerConfig(
        num_layers=88,
        hidden_size=4096,
        ffn_hidden_size=2688,
        num_attention_heads=32,
        num_query_groups=2,
        kv_channels=128,
        normalization="RMSNorm",
        layernorm_epsilon=1e-5,
        activation_func=squared_relu,
        add_bias_linear=False,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        attention_softmax_in_fp32=False,
        is_hybrid_model=True,
        mamba_num_heads=128,
        mamba_head_dim=64,
        mamba_num_groups=8,
        mamba_state_dim=128,
        num_moe_experts=512,
        moe_ffn_hidden_size=2688,
        moe_shared_expert_intermediate_size=5376,
        moe_latent_size=1024,
        moe_router_topk=22,
        moe_router_num_groups=1,
        moe_router_group_topk=1,
        moe_router_topk_scaling_factor=5.0,
        moe_router_score_function="sigmoid",
        moe_router_enable_expert_bias=True,
        moe_router_dtype="fp32",
        moe_router_load_balancing_type="seq_aux_loss",
        moe_aux_loss_coeff=1e-4,
        init_method_std=0.014,
        mtp_num_layers=2,
        mtp_use_repeated_layer=True,
        mtp_loss_scaling_factor=0.3,
        calculate_per_token_loss=True,
        bf16=True,
        params_dtype=torch.bfloat16,
        pipeline_dtype=torch.bfloat16,
        pipeline_model_parallel_size=2,
        deallocate_pipeline_outputs=True,
        expert_model_parallel_size=32,
        expert_tensor_parallel_size=1,
        moe_token_dispatcher_type="flex",
        moe_flex_dispatcher_backend="hybridep",
        moe_flex_dispatcher_num_sms=32,
        # Fixed 1.1x expert capacity, padded: tokens beyond it are dropped.
        moe_expert_capacity_factor=1.1,
        moe_pad_expert_input_to_capacity=True,
        moe_permute_fusion=True,
        use_fused_weighted_squared_relu=True,
        attention_backend=AttnBackend.fused,
        apply_rope_fusion=True,
        masked_softmax_fusion=True,
        persist_layer_norm=True,
        bias_dropout_fusion=True,
        gradient_accumulation_fusion=True,
        cross_entropy_loss_fusion=True,
        cross_entropy_fusion_impl="te",
        recompute_granularity="selective",
        recompute_modules=["layernorm", "moe_act", "moe", "core_attn"],
    )
    cfg = _pretrain_common()
    cfg.model = HybridModelConfig(
        transformer=transformer,
        vocab_size=131072,
        seq_length=4096,
        # The decoder pattern, then two depths of the shared "*E" MTP block.
        hybrid_layer_pattern=(
            "MEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEMEM*EMEMEMEMEM*EMEMEMEMEM*EMEMEMEMEM*EMEMEMEM*"
            "EMEMEMEME/*E/*E"
        ),
        extra_checkpoint_metadata={"hf_model_id": _NEMOTRON_3_SUPER_HF_MODEL_ID},
    )
    cfg.train.train_iters = 100
    cfg.train.global_batch_size = 1280
    cfg.train.micro_batch_size = 1
    cfg.train.manual_gc = False
    cfg.train.manual_gc_interval = 0
    cfg.validation.eval_interval = 1000
    cfg.optimizer.lr = 4.5e-4
    cfg.optimizer.min_lr = 4.5e-6
    cfg.optimizer.use_precision_aware_optimizer = True
    cfg.optimizer.main_grads_dtype = torch.bfloat16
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
    cfg.data.dataset.mmap_bin_files = False
    cfg.data.dataloader.num_workers = 1
    # Bridge's default Super tokenizer: the shared Nemotron 3 tokenizer of the Nano repository.
    cfg.tokenizer.tokenizer_model = _NEMOTRON_3_NANO_HF_MODEL_ID
    cfg.dist.distributed_timeout_minutes = 15
    cfg.checkpoint.save_interval = 200
    cfg.checkpoint.async_save = True
    # Asynchronous saves need the persistent checkpoint worker.
    cfg.checkpoint.use_persistent_ckpt_worker = True
    cfg.checkpoint.ckpt_assume_constant_structure = True
    cfg.checkpoint.dist_ckpt_strictness = "log_all"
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
    transformer = TransformerConfig(
        num_layers=88,
        hidden_size=4096,
        ffn_hidden_size=2688,
        num_attention_heads=32,
        num_query_groups=2,
        kv_channels=128,
        normalization="RMSNorm",
        layernorm_epsilon=1e-5,
        activation_func=squared_relu,
        add_bias_linear=False,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        attention_softmax_in_fp32=False,
        is_hybrid_model=True,
        mamba_num_heads=128,
        mamba_head_dim=64,
        mamba_num_groups=8,
        mamba_state_dim=128,
        num_moe_experts=512,
        moe_ffn_hidden_size=2688,
        moe_shared_expert_intermediate_size=5376,
        moe_latent_size=1024,
        moe_router_topk=22,
        moe_router_num_groups=1,
        moe_router_group_topk=1,
        moe_router_topk_scaling_factor=5.0,
        moe_router_score_function="sigmoid",
        moe_router_enable_expert_bias=True,
        moe_router_dtype="fp32",
        moe_router_load_balancing_type="seq_aux_loss",
        moe_aux_loss_coeff=1e-4,
        init_method_std=0.014,
        mtp_num_layers=2,
        mtp_use_repeated_layer=True,
        mtp_loss_scaling_factor=0.3,
        calculate_per_token_loss=True,
        bf16=True,
        params_dtype=torch.bfloat16,
        pipeline_dtype=torch.bfloat16,
        tensor_model_parallel_size=2,
        sequence_parallel=True,
        deallocate_pipeline_outputs=True,
        expert_model_parallel_size=64,
        expert_tensor_parallel_size=1,
        moe_token_dispatcher_type="flex",
        moe_flex_dispatcher_backend="ncclep",
        moe_flex_dispatcher_num_sms=32,
        moe_use_grouped_tensor=True,
        moe_permute_fusion=True,
        use_fused_weighted_squared_relu=True,
        attention_backend=AttnBackend.fused,
        apply_rope_fusion=True,
        masked_softmax_fusion=True,
        persist_layer_norm=True,
        bias_dropout_fusion=True,
        gradient_accumulation_fusion=True,
        cross_entropy_loss_fusion=True,
        cross_entropy_fusion_impl="te",
        cuda_graph_impl="transformer_engine",
        cuda_graph_modules=["attn", "mamba", "moe_router", "moe_preprocess"],
    )
    cfg = _pretrain_common()
    cfg.model = HybridModelConfig(
        transformer=transformer,
        vocab_size=131072,
        # The decoder pattern, then two depths of the shared "*E" MTP block.
        hybrid_layer_pattern=(
            "MEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEMEM*EMEMEMEMEM*EMEMEMEMEM*EMEMEMEMEM*EMEMEMEM*"
            "EMEMEMEME/*E/*E"
        ),
        extra_checkpoint_metadata={"hf_model_id": _NEMOTRON_3_SUPER_HF_MODEL_ID},
    )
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
    transformer = TransformerConfig(
        num_layers=108,
        hidden_size=8192,
        ffn_hidden_size=5120,
        num_attention_heads=64,
        num_query_groups=2,
        kv_channels=128,
        normalization="RMSNorm",
        layernorm_epsilon=1e-5,
        activation_func=squared_relu,
        add_bias_linear=False,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        attention_softmax_in_fp32=False,
        is_hybrid_model=True,
        mamba_num_heads=256,
        mamba_head_dim=64,
        mamba_num_groups=8,
        mamba_state_dim=128,
        num_moe_experts=512,
        moe_ffn_hidden_size=5120,
        moe_shared_expert_intermediate_size=10240,
        moe_latent_size=2048,
        moe_router_topk=22,
        moe_router_num_groups=1,
        moe_router_group_topk=1,
        moe_router_topk_scaling_factor=5.0,
        moe_router_score_function="sigmoid",
        moe_router_enable_expert_bias=True,
        moe_router_dtype="fp32",
        moe_router_load_balancing_type="seq_aux_loss",
        moe_aux_loss_coeff=1e-4,
        init_method_std=0.014,
        mtp_num_layers=2,
        mtp_use_repeated_layer=True,
        mtp_loss_scaling_factor=0.3,
        calculate_per_token_loss=True,
        bf16=True,
        params_dtype=torch.bfloat16,
        pipeline_dtype=torch.bfloat16,
        sequence_parallel=True,
        pipeline_model_parallel_size=3,
        deallocate_pipeline_outputs=True,
        expert_model_parallel_size=8,
        expert_tensor_parallel_size=1,
        moe_token_dispatcher_type="flex",
        moe_flex_dispatcher_backend="hybridep",
        moe_permute_fusion=True,
        use_fused_weighted_squared_relu=True,
        attention_backend=AttnBackend.fused,
        masked_softmax_fusion=True,
        persist_layer_norm=True,
        bias_dropout_fusion=True,
        gradient_accumulation_fusion=True,
        cross_entropy_loss_fusion=True,
        cross_entropy_fusion_impl="te",
    )
    cfg = _pretrain_common()
    cfg.model = HybridModelConfig(
        transformer=transformer,
        vocab_size=131072,
        # The decoder pattern, then two depths of the shared "*E" MTP block.
        hybrid_layer_pattern=(
            "MEMEMEM*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEMEMEM*EMEMEMEM*"
            "EMEMEM*EMEMEMEM*EMEMEMEME/*E/*E"
        ),
        extra_checkpoint_metadata={"hf_model_id": _NEMOTRON_3_ULTRA_HF_MODEL_ID},
    )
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
    transformer = TransformerConfig(
        num_layers=108,
        hidden_size=8192,
        ffn_hidden_size=5120,
        num_attention_heads=64,
        num_query_groups=2,
        kv_channels=128,
        normalization="RMSNorm",
        layernorm_epsilon=1e-5,
        activation_func=squared_relu,
        add_bias_linear=False,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        attention_softmax_in_fp32=False,
        is_hybrid_model=True,
        mamba_num_heads=256,
        mamba_head_dim=64,
        mamba_num_groups=8,
        mamba_state_dim=128,
        num_moe_experts=512,
        moe_ffn_hidden_size=5120,
        moe_shared_expert_intermediate_size=10240,
        moe_latent_size=2048,
        moe_router_topk=22,
        moe_router_num_groups=1,
        moe_router_group_topk=1,
        moe_router_topk_scaling_factor=5.0,
        moe_router_score_function="sigmoid",
        moe_router_enable_expert_bias=True,
        moe_router_dtype="fp32",
        moe_router_load_balancing_type="seq_aux_loss",
        moe_aux_loss_coeff=1e-4,
        init_method_std=0.014,
        mtp_num_layers=2,
        mtp_use_repeated_layer=True,
        mtp_loss_scaling_factor=0.3,
        calculate_per_token_loss=True,
        bf16=True,
        params_dtype=torch.bfloat16,
        pipeline_dtype=torch.bfloat16,
        # FP8 stays off. Like Bridge's value, "tensorwise" keeps the FP32 main params and grads in
        # the distributed optimizer rather than in TE's FusedAdam.
        fp8_recipe="tensorwise",
        tensor_model_parallel_size=4,
        sequence_parallel=True,
        deallocate_pipeline_outputs=True,
        expert_model_parallel_size=64,
        expert_tensor_parallel_size=1,
        moe_flex_dispatcher_backend=None,
        moe_permute_fusion=True,
        moe_router_fusion=True,
        use_fused_weighted_squared_relu=True,
        attention_backend=AttnBackend.fused,
        apply_rope_fusion=True,
        masked_softmax_fusion=True,
        persist_layer_norm=True,
        bias_dropout_fusion=True,
        gradient_accumulation_fusion=True,
        cross_entropy_loss_fusion=True,
        recompute_granularity="full",
        recompute_method="block",
        recompute_num_layers=108,
        mlp_chunks_for_training=64,
        init_model_with_meta_device=True,
    )
    cfg = _pretrain_common()
    cfg.model = HybridModelConfig(
        transformer=transformer,
        vocab_size=131072,
        # The decoder pattern, then two depths of the shared "*E" MTP block.
        hybrid_layer_pattern=(
            "MEMEMEM*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEMEMEM*EMEMEMEM*"
            "EMEMEM*EMEMEMEM*EMEMEMEME/*E/*E"
        ),
        # The Mamba scan chunk; HybridModelConfig has no field for it.
        hybrid_stack_spec=configure_mamba_chunk_size(hybrid_stack_spec, 256),
        extra_checkpoint_metadata={"hf_model_id": _NEMOTRON_3_ULTRA_HF_MODEL_ID},
    )
    cfg.train.train_iters = 39735
    cfg.train.global_batch_size = 512
    cfg.train.micro_batch_size = 1
    cfg.validation.eval_interval = 1000
    cfg.optimizer.lr = 2.5e-4
    cfg.optimizer.min_lr = 2.5e-4
    cfg.optimizer.use_precision_aware_optimizer = True
    cfg.optimizer.exp_avg_dtype = torch.bfloat16
    cfg.optimizer.exp_avg_sq_dtype = torch.bfloat16
    cfg.scheduler.lr_warmup_iters = 0
    cfg.scheduler.lr_decay_style = "constant"
    cfg.ddp.check_for_large_grads = True
    cfg.ddp.average_in_collective = False
    cfg.ddp.use_megatron_fsdp = True
    cfg.ddp.data_parallel_sharding_strategy = "optim_grads_params"
    cfg.ddp.suggested_communication_unit_size = 1
    cfg.ddp.megatron_fsdp_main_grads_dtype = torch.float32
    cfg.ddp.megatron_fsdp_grad_comm_dtype = torch.float32
    cfg.ddp.megatron_fsdp_use_decoupled_grad = True
    cfg.ddp.megatron_fsdp_enable_fine_grained_param_gather = True
    cfg.data.dataset.sequence_length = 8192
    cfg.data.dataset.mmap_bin_files = False
    cfg.data.dataloader.num_workers = 1
    cfg.tokenizer.tokenizer_model = _NEMOTRON_3_ULTRA_HF_MODEL_ID
    cfg.rng.te_rng_tracker = True
    cfg.dist.distributed_timeout_minutes = 30
    cfg.dist.high_priority_stream_groups = ["ep"]
    cfg.logger.log_interval = 1
    cfg.logger.log_throughput = True
    cfg.checkpoint.save_interval = 200
    cfg.checkpoint.async_save = True
    # Asynchronous saves need the persistent checkpoint worker.
    cfg.checkpoint.use_persistent_ckpt_worker = True
    cfg.checkpoint.ckpt_format = "fsdp_dtensor"
    cfg.checkpoint.async_write_results_mp_mode = "spawn"
    cfg.checkpoint.ckpt_assume_constant_structure = True
    cfg.checkpoint.dist_ckpt_strictness = "log_all"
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
    transformer = TransformerConfig(
        num_layers=108,
        hidden_size=8192,
        ffn_hidden_size=5120,
        num_attention_heads=64,
        num_query_groups=2,
        kv_channels=128,
        normalization="RMSNorm",
        layernorm_epsilon=1e-5,
        activation_func=squared_relu,
        add_bias_linear=False,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        attention_softmax_in_fp32=False,
        is_hybrid_model=True,
        mamba_num_heads=256,
        mamba_head_dim=64,
        mamba_num_groups=8,
        mamba_state_dim=128,
        num_moe_experts=512,
        moe_ffn_hidden_size=5120,
        moe_shared_expert_intermediate_size=10240,
        moe_latent_size=2048,
        moe_router_topk=22,
        moe_router_num_groups=1,
        moe_router_group_topk=1,
        moe_router_topk_scaling_factor=5.0,
        moe_router_score_function="sigmoid",
        moe_router_enable_expert_bias=True,
        moe_router_dtype="fp32",
        moe_router_load_balancing_type="seq_aux_loss",
        moe_aux_loss_coeff=1e-4,
        init_method_std=0.014,
        mtp_num_layers=2,
        mtp_use_repeated_layer=True,
        mtp_loss_scaling_factor=0.3,
        calculate_per_token_loss=True,
        bf16=True,
        params_dtype=torch.bfloat16,
        pipeline_dtype=torch.bfloat16,
        # FP8 stays off. Like Bridge's value, "tensorwise" keeps the FP32 main params and grads in
        # the distributed optimizer rather than in TE's FusedAdam.
        fp8_recipe="tensorwise",
        tensor_model_parallel_size=4,
        sequence_parallel=True,
        pipeline_model_parallel_size=4,
        deallocate_pipeline_outputs=True,
        expert_model_parallel_size=16,
        expert_tensor_parallel_size=1,
        moe_token_dispatcher_type="flex",
        moe_flex_dispatcher_backend="ncclep",
        moe_flex_dispatcher_num_sms=32,
        moe_hybridep_pad_uneven_dispatch_inputs=True,
        moe_permute_fusion=True,
        moe_router_fusion=True,
        use_fused_weighted_squared_relu=True,
        attention_backend=AttnBackend.fused,
        apply_rope_fusion=True,
        masked_softmax_fusion=True,
        persist_layer_norm=True,
        bias_dropout_fusion=True,
        gradient_accumulation_fusion=True,
        cross_entropy_loss_fusion=True,
        use_transformer_engine_op_fuser=True,
        recompute_granularity="selective",
        recompute_modules=["core_attn", "layernorm"],
        fine_grained_activation_offloading=True,
        offload_modules=["fused_group_mlp"],
        min_offloaded_tensor_size=350_000_000,
        fine_grained_offloading_max_inflight_offloads=1,
    )
    cfg = _pretrain_common()
    cfg.model = HybridModelConfig(
        transformer=transformer,
        vocab_size=131072,
        # The decoder pattern, then two depths of the shared "*E" MTP block.
        hybrid_layer_pattern=(
            "MEMEMEM*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEMEMEM*EMEMEMEM*"
            "EMEMEM*EMEMEMEM*EMEMEMEME/*E/*E"
        ),
        extra_checkpoint_metadata={"hf_model_id": _NEMOTRON_3_ULTRA_HF_MODEL_ID},
    )
    cfg.train.train_iters = 39735
    cfg.train.global_batch_size = 256
    cfg.train.micro_batch_size = 1
    cfg.validation.eval_interval = 1000
    cfg.optimizer.lr = 2.5e-4
    cfg.optimizer.min_lr = 2.5e-4
    cfg.optimizer.use_precision_aware_optimizer = True
    cfg.scheduler.lr_warmup_iters = 0
    cfg.scheduler.lr_decay_style = "constant"
    cfg.ddp.check_for_large_grads = True
    cfg.ddp.num_buckets = 48
    cfg.ddp.average_in_collective = False
    cfg.data.dataset.sequence_length = 8192
    cfg.data.dataset.mmap_bin_files = False
    cfg.data.dataloader.num_workers = 1
    cfg.tokenizer.tokenizer_model = _NEMOTRON_3_ULTRA_HF_MODEL_ID
    cfg.rng.te_rng_tracker = True
    cfg.dist.distributed_timeout_minutes = 30
    cfg.dist.high_priority_stream_groups = ["ep"]
    cfg.logger.log_interval = 1
    cfg.logger.log_throughput = True
    cfg.checkpoint.save_interval = 200
    cfg.checkpoint.async_save = True
    # Asynchronous saves need the persistent checkpoint worker.
    cfg.checkpoint.use_persistent_ckpt_worker = True
    cfg.checkpoint.async_write_results_mp_mode = "spawn"
    cfg.checkpoint.ckpt_assume_constant_structure = True
    cfg.checkpoint.dist_ckpt_strictness = "log_all"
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
    cfg.model.transformer.deterministic_mode = True
    cfg.model.transformer.cross_entropy_loss_fusion = False
    # Only the MoE aux-loss fusion is non-deterministic; fused TopK routing stays on.
    cfg.model.transformer.moe_router_aux_loss_fusion = False
    return cfg
