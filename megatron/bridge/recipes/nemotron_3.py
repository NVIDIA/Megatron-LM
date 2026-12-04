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

Each recipe follows the Megatron Bridge recipe of the same name. Bridge's
``nemotron_3_5_lightning_pretrain_8k*`` GB200 recipes are renamed
``nemotron_3_5_lightning_pretrain_8gpu_gb200_bf16_8k*`` so that their names
carry their hardware, and Bridge's private 64-GPU H100 Super recipe (public
there as ``nemotron_3_super_pretrain_config``) is public here.

Architectures are written out as ``Nemotron3Bridge`` converts the Hugging Face
checkpoints named in each recipe, so building a recipe downloads nothing. Hybrid
layer patterns use MLM's unified format: the decoder pattern, then one
``/<pattern>`` per multi-token prediction (MTP) depth.

The recipes keep Bridge's Hugging Face tokenizers, which load at startup. MLM's
TokenizerConfig has no revision field, so they load from each repository's main
branch. Mock data is the default; set cfg.data.dataset.blend to train on
tokenized data.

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


# =============================================================================
# Nemotron 3 Nano 4B
# =============================================================================


def nemotron_3_nano_4b_pretrain_8gpu_h100_bf16_config() -> PretrainConfigContainer:
    """Return the bounded random-init pretraining config for eight H100 GPUs.

    Recommended parallelism is TP=1, PP=1, CP=1, DP=8. The recipe is random
    initialization by default; loading the released HF checkpoint is not part of
    this recipe's verification contract.
    """
    cfg = _pretrain_common()

    # Model config: dense Nemotron 3 Nano 4B as Nemotron3Bridge converts
    # nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16 (revision dfaf35de3e30f1867dd8dbc38a7fc9fb52d3914f).
    cfg.model = HybridModelConfig(
        transformer=TransformerConfig(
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
            init_method_std=0.02,
            is_hybrid_model=True,
            # Mamba
            mamba_num_heads=96,
            mamba_head_dim=80,
            mamba_num_groups=8,
            mamba_state_dim=128,
            # Fusions
            masked_softmax_fusion=True,
            persist_layer_norm=True,
            bias_dropout_fusion=True,
            gradient_accumulation_fusion=True,
            deallocate_pipeline_outputs=True,
            apply_rope_fusion=True,
        ),
        vocab_size=131072,
        should_pad_vocab=False,
        seq_length=4096,
        hybrid_layer_pattern="M-M-M-MM-M-M*-M-M*-M-M-M*-M-M-MM*-MMM-M-M-",
        position_embedding_type="none",
        share_embeddings_and_output_weights=False,
        extra_checkpoint_metadata={
            "hf_model_id": _NEMOTRON_3_NANO_4B_HF_MODEL_ID,
            "hf_model_revision": _NEMOTRON_3_NANO_4B_HF_MODEL_REVISION,
        },
    )
    # Mamba scans in the checkpoint's 256-token chunks. HybridModelConfig has no chunk-size
    # field, so the stack spec carries it.
    cfg.model.hybrid_stack_spec = configure_mamba_chunk_size(hybrid_stack_spec, 256)
    cfg.model.use_mamba_mem_eff_path = True
    cfg.model.transformer_impl = "transformer_engine"
    cfg.model.attention_backend = AttnBackend.auto
    cfg.model.cross_entropy_loss_fusion = True
    cfg.model.cross_entropy_fusion_impl = "native"
    cfg.model.tensor_model_parallel_size = 1
    cfg.model.pipeline_model_parallel_size = 1
    cfg.model.pipeline_dtype = torch.bfloat16
    cfg.model.virtual_pipeline_model_parallel_size = None
    cfg.model.context_parallel_size = 1
    cfg.model.sequence_parallel = False
    # The model is dense; these MoE settings are unused and match Bridge's.
    cfg.model.moe_grouped_gemm = False
    cfg.model.moe_token_dispatcher_type = "allgather"

    # Tokenizer: the model-native tokenizer (use_fast is MLM's default)
    cfg.tokenizer.tokenizer_type = "HuggingFaceTokenizer"
    cfg.tokenizer.tokenizer_model = _NEMOTRON_3_NANO_4B_HF_MODEL_ID

    # BF16 execution and memory policy
    cfg.model.pipeline_model_parallel_layout = None
    cfg.model.cuda_graph_impl = "none"
    cfg.model.cuda_graph_modules = []
    cfg.model.cuda_graph_warmup_steps = 3
    cfg.model.recompute_granularity = None
    cfg.model.recompute_modules = None
    cfg.model.fine_grained_activation_offloading = False
    cfg.model.offload_modules = None
    cfg.train.manual_gc = False
    cfg.train.manual_gc_interval = 0
    cfg.logger.log_interval = 1
    cfg.logger.log_throughput = True

    # Dataset config - mock data by default
    cfg.data.dataset.sequence_length = 4096
    cfg.data.dataset.random_seed = 1234
    cfg.data.dataset.num_dataset_builder_threads = 1

    # Training config
    cfg.train.train_iters = 100
    cfg.train.global_batch_size = 1024
    cfg.train.micro_batch_size = 1
    cfg.rng.seed = 1234
    cfg.validation.eval_interval = 0
    cfg.validation.eval_iters = 0

    # Optimizer and scheduler: the bounded model-card convergence cohort contract.
    cfg.optimizer.lr = 3.0e-4
    cfg.optimizer.min_lr = 3.0e-5
    cfg.optimizer.adam_beta1 = 0.9
    cfg.optimizer.adam_beta2 = 0.95
    cfg.optimizer.adam_eps = 1.0e-8
    # The scheduler applies this constant weight decay every step (Bridge's scheduler value).
    cfg.optimizer.weight_decay = 0.033
    cfg.optimizer.clip_grad = 1.0
    cfg.scheduler.lr_warmup_iters = 40
    cfg.scheduler.lr_decay_iters = 100
    cfg.scheduler.lr_warmup_init = 0.0
    cfg.scheduler.weight_decay_incr_style = "constant"
    cfg.scheduler.lr_decay_style = "cosine"

    # Mixed precision - BF16 parameters and pipeline communication, BF16 gradient reduction.
    # Native configs keep precision on the model; the optimizer copies it during finalization.
    cfg.model.bf16 = True
    cfg.model.params_dtype = torch.bfloat16
    cfg.ddp.grad_reduce_in_fp32 = False

    # Optimizer precision: precision-aware optimizer with FP32 state
    cfg.optimizer.use_precision_aware_optimizer = True
    cfg.optimizer.main_grads_dtype = torch.float32
    cfg.optimizer.main_params_dtype = torch.float32
    cfg.optimizer.exp_avg_dtype = torch.float32
    cfg.optimizer.exp_avg_sq_dtype = torch.float32

    # Checkpoint config
    cfg.checkpoint.save_interval = 50
    cfg.checkpoint.load = None
    cfg.checkpoint.dist_ckpt_strictness = "log_all"

    # DDP config. The distributed optimizer and parameter-gather overlap are optimizer
    # settings; finalization copies them to DDP.
    cfg.optimizer.use_distributed_optimizer = True
    cfg.optimizer.overlap_param_gather = True
    cfg.ddp.overlap_grad_reduce = True
    cfg.ddp.check_for_nan_in_grad = True

    return cfg


# =============================================================================
# Nemotron 3 Nano (30B-A3B) and Nemotron 3.5 Lightning
# =============================================================================


def nemotron_3_nano_pretrain_8gpu_h100_bf16_config() -> PretrainConfigContainer:
    """Return a pre-training config for Nemotron 3 Nano (30B-A3B MoE).

    This is a MoE (Mixture of Experts) model with the following default parallelism:
    - TP=1, PP=1, ETP=1, EP=8, SP=False
    - HybridEP enabled for MoE token dispatch

    Besides the module's launch environment, Bridge also exports
    CUDA_DEVICE_MAX_CONNECTIONS=32, NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN=8,
    NUM_OF_TOKENS_PER_CHUNK_COMBINE_API=128, NVLINK_DOMAIN_SIZE=8, USE_MNNVL=0,
    NVTE_FWD_LAYERNORM_SM_MARGIN=20, NVTE_BWD_LAYERNORM_SM_MARGIN=20,
    NVTE_NORM_FWD_USE_CUDNN=1 and NVTE_NORM_BWD_USE_CUDNN=1.

    Returns:
        PretrainConfigContainer: Pre-training configuration for Nemotron 3 Nano.
    """
    cfg = _pretrain_common()

    # Model config: Nemotron 3 Nano 30B-A3B as Nemotron3Bridge converts
    # nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16
    # (revision bf77c3174f68ad409e1c2aa60daeb46e32d1c606).
    cfg.model = HybridModelConfig(
        transformer=TransformerConfig(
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
            # Mamba
            mamba_num_heads=64,
            mamba_head_dim=64,
            mamba_num_groups=8,
            mamba_state_dim=128,
            # Mixture of experts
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
            # Fusions
            masked_softmax_fusion=True,
            persist_layer_norm=True,
            bias_dropout_fusion=True,
            gradient_accumulation_fusion=True,
            deallocate_pipeline_outputs=True,
            apply_rope_fusion=True,
        ),
        # Pretraining may use a tokenizer other than the HF checkpoint tokenizer.
        # Defer the model vocabulary size to the runtime tokenizer.
        vocab_size=None,
        seq_length=8192,
        hybrid_layer_pattern="MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME",
        position_embedding_type="none",
        share_embeddings_and_output_weights=False,
        extra_checkpoint_metadata={"hf_model_id": _NEMOTRON_3_NANO_HF_MODEL_ID},
    )
    cfg.model.tensor_model_parallel_size = 1
    cfg.model.pipeline_model_parallel_size = 1
    cfg.model.pipeline_dtype = torch.bfloat16
    cfg.model.virtual_pipeline_model_parallel_size = None
    cfg.model.context_parallel_size = 1
    cfg.model.sequence_parallel = False
    cfg.model.expert_tensor_parallel_size = 1
    cfg.model.expert_model_parallel_size = 8

    # Tokenizer (--tokenizer-model)
    cfg.tokenizer.tokenizer_model = _NEMOTRON_3_NANO_HF_MODEL_ID

    # Dataset config - mock data by default. To train on tokenized data, set the blend to
    # paths and optional weights, e.g. (["path/to/data1", "path/to/data2"], [0.2, 0.8]).
    cfg.data.dataset.sequence_length = 8192
    cfg.data.dataset.blend = None
    cfg.data.dataset.mmap_bin_files = False
    cfg.data.dataloader.num_workers = 8

    # Parallelism Settings (MoE-specific)
    cfg.model.pipeline_model_parallel_layout = None

    # MoE Token Dispatcher Settings
    cfg.model.moe_token_dispatcher_type = "flex"
    cfg.model.moe_flex_dispatcher_backend = "hybridep"
    # Bridge sets the deprecated moe_hybridep_num_sms, which MCore routes to this field.
    cfg.model.moe_flex_dispatcher_num_sms = 16

    # Training Configuration
    cfg.train.train_iters = 39735
    cfg.train.global_batch_size = 1024
    cfg.train.micro_batch_size = 1
    cfg.train.manual_gc = True
    cfg.train.manual_gc_interval = 100

    # Transformer Engine (TE)
    cfg.model.transformer_impl = "transformer_engine"

    # CUDA Graph
    cfg.model.cuda_graph_impl = "transformer_engine"
    cfg.model.cuda_graph_modules = ["attn", "mamba"]
    cfg.model.cuda_graph_warmup_steps = 3
    # The RNG config owns the TE RNG tracker; finalization copies it to the model.
    cfg.rng.te_rng_tracker = True

    # Kernel Selections
    cfg.model.attention_backend = AttnBackend.fused
    cfg.model.moe_router_fusion = False
    cfg.model.moe_permute_fusion = True
    cfg.model.moe_grouped_gemm = True
    cfg.model.cross_entropy_loss_fusion = True
    cfg.model.cross_entropy_fusion_impl = "native"

    # Memory Saving (recompute & offloading)
    cfg.model.recompute_granularity = "selective"
    cfg.model.recompute_modules = ["moe", "layernorm"]
    cfg.model.recompute_method = None
    cfg.model.recompute_num_layers = None
    cfg.model.fine_grained_activation_offloading = False
    cfg.model.offload_modules = None

    # Mixed precision - BF16 parameters and pipeline communication, BF16 gradient reduction.
    # Native configs keep precision on the model; the optimizer copies it during finalization.
    cfg.model.bf16 = True
    cfg.model.params_dtype = torch.bfloat16
    cfg.model.moe_router_padding_for_fp8 = False
    cfg.ddp.grad_reduce_in_fp32 = False

    # Optimizer Precision Settings
    # Match the measured BF16 performance recipe. The 16-GPU convergence
    # workload provides DP=2, so distributed optimizer state remains sharded
    # while retaining full FP32 optimizer precision.
    cfg.optimizer.use_precision_aware_optimizer = False
    cfg.optimizer.main_grads_dtype = torch.float32
    cfg.optimizer.main_params_dtype = torch.float32
    cfg.optimizer.exp_avg_dtype = torch.float32
    cfg.optimizer.exp_avg_sq_dtype = torch.float32

    # Optimizer hyperparameters
    cfg.optimizer.lr = 1.6e-3
    # The scheduler applies this constant weight decay every step (Bridge's scheduler value).
    cfg.optimizer.weight_decay = 0.033
    cfg.optimizer.min_lr = 1.6e-5
    cfg.scheduler.lr_warmup_iters = 333

    # Communication Overlap. TP communication overlap needs TP > 1, so it stays off.
    cfg.model.tp_comm_overlap = False
    cfg.model.delay_wgrad_compute = False
    cfg.model.overlap_moe_expert_parallel_comm = False
    cfg.model.moe_shared_expert_overlap = False

    # Checkpoint Configuration
    cfg.checkpoint.save_interval = 200
    cfg.checkpoint.async_save = False
    cfg.checkpoint.ckpt_assume_constant_structure = True
    cfg.checkpoint.dist_ckpt_strictness = "log_all"

    # DDP Configuration. The distributed optimizer and parameter-gather overlap are
    # optimizer settings; finalization copies them to DDP.
    cfg.optimizer.use_distributed_optimizer = True
    cfg.optimizer.overlap_param_gather = True
    cfg.ddp.overlap_grad_reduce = True
    cfg.ddp.check_for_nan_in_grad = True
    cfg.ddp.check_for_large_grads = True
    cfg.ddp.bucket_size = 128 * 1024 * 1024
    cfg.rerun_state_machine.check_for_nan_in_loss = True

    # MoE Force Load Balancing
    cfg.model.moe_router_force_load_balancing = False

    cfg.model.init_method_std = 0.0173
    cfg.model.apply_rope_fusion = True
    cfg.model.use_fused_weighted_squared_relu = True

    return cfg


def nemotron_3_5_lightning_pretrain_config() -> PretrainConfigContainer:
    """Return the Nemotron 3.5 Lightning BF16 pretraining config for eight H100 GPUs.

    Nemotron 3.5 Lightning is Nemotron 3 Nano with two multi-token prediction
    depths that share one attention + MoE layer. Parallelism: TP=1, CP=2, EP=8.
    The launch environment is the Nano recipe's.
    """
    cfg = nemotron_3_nano_pretrain_8gpu_h100_bf16_config()
    cfg.train.global_batch_size = 512
    # Split the 8K sequence across two ranks so each MTP head materializes only
    # half of its vocabulary-loss workspace on an 80-GiB H100. P2P retains the
    # fused-attention path for this model's grouped-query layout.
    cfg.model.context_parallel_size = 2
    cfg.model.cp_comm_type = "p2p"
    cfg.model.recompute_modules = ["moe", "layernorm", "core_attn"]
    cfg.model.cuda_graph_modules = ["mamba"]
    # MTP: two depths of the shared "*E" block, appended to the decoder pattern.
    cfg.model.hybrid_layer_pattern = "MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME/*E/*E"
    cfg.model.mtp_num_layers = 2
    cfg.model.mtp_use_repeated_layer = True
    cfg.model.mtp_loss_scaling_factor = 0.3
    cfg.model.extra_checkpoint_metadata = {
        "hf_model_id": _NEMOTRON_3_5_LIGHTNING_HF_MODEL_ID,
        "hf_model_revision": _NEMOTRON_3_5_LIGHTNING_HF_MODEL_REVISION,
    }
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

    # Model config: Nemotron 3 Nano 30B-A3B as Nemotron3Bridge converts
    # nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16
    # (revision bf77c3174f68ad409e1c2aa60daeb46e32d1c606).
    cfg.model = HybridModelConfig(
        transformer=TransformerConfig(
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
            # Mamba
            mamba_num_heads=64,
            mamba_head_dim=64,
            mamba_num_groups=8,
            mamba_state_dim=128,
            # Mixture of experts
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
            # Fusions
            masked_softmax_fusion=True,
            persist_layer_norm=True,
            bias_dropout_fusion=True,
            gradient_accumulation_fusion=True,
            deallocate_pipeline_outputs=True,
            apply_rope_fusion=True,
        ),
        # Pretraining may use a tokenizer other than the HF checkpoint tokenizer.
        # Defer the model vocabulary size to the runtime tokenizer.
        vocab_size=None,
        seq_length=4096,
        hybrid_layer_pattern="MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME",
        position_embedding_type="none",
        share_embeddings_and_output_weights=False,
        extra_checkpoint_metadata={"hf_model_id": _NEMOTRON_3_NANO_HF_MODEL_ID},
    )
    cfg.tokenizer.tokenizer_model = _NEMOTRON_3_NANO_HF_MODEL_ID

    cfg.data.dataset.sequence_length = 4096
    cfg.data.dataset.blend = None
    cfg.data.dataset.mmap_bin_files = False
    cfg.data.dataloader.num_workers = 8

    cfg.model.tensor_model_parallel_size = 1
    cfg.model.pipeline_model_parallel_size = 1
    cfg.model.pipeline_model_parallel_layout = None
    cfg.model.pipeline_dtype = torch.bfloat16
    cfg.model.virtual_pipeline_model_parallel_size = None
    cfg.model.context_parallel_size = 1
    cfg.model.sequence_parallel = False
    cfg.model.expert_tensor_parallel_size = 1
    cfg.model.expert_model_parallel_size = 8

    cfg.model.moe_token_dispatcher_type = "flex"
    cfg.model.moe_flex_dispatcher_backend = "ncclep"
    # Device-side expert token counts: the legacy grouped MLP syncs them to the host every layer,
    # which NCCL EP's faster dispatch exposes as a CPU stall.
    cfg.model.moe_use_grouped_tensor = True
    # Bridge sets the deprecated moe_hybridep_num_sms, which MCore routes to this field.
    cfg.model.moe_flex_dispatcher_num_sms = 16
    cfg.model.moe_shared_expert_overlap = False
    cfg.model.moe_router_force_load_balancing = False

    cfg.train.train_iters = 39735
    cfg.train.global_batch_size = 512
    cfg.train.micro_batch_size = 2
    cfg.train.manual_gc = True
    cfg.train.manual_gc_interval = 100

    cfg.model.transformer_impl = "transformer_engine"

    # Match the validated GB200 performance recipe's TE-scoped graph set.
    cfg.model.cuda_graph_impl = "transformer_engine"
    cfg.model.cuda_graph_modules = ["attn", "mamba", "moe_router", "moe_preprocess"]
    cfg.model.cuda_graph_warmup_steps = 3
    # The RNG config owns the TE RNG tracker; finalization copies it to the model.
    cfg.rng.te_rng_tracker = True

    cfg.model.attention_backend = AttnBackend.fused
    cfg.model.moe_router_fusion = False
    cfg.model.moe_permute_fusion = True
    cfg.model.moe_grouped_gemm = True
    cfg.model.cross_entropy_loss_fusion = True
    cfg.model.apply_rope_fusion = True
    cfg.model.cross_entropy_fusion_impl = "native"
    cfg.model.recompute_granularity = None
    cfg.model.recompute_modules = None
    cfg.model.fine_grained_activation_offloading = False
    cfg.model.offload_modules = None
    cfg.model.moe_router_padding_for_fp8 = False

    cfg.optimizer.use_precision_aware_optimizer = False
    cfg.optimizer.main_grads_dtype = torch.float32
    cfg.optimizer.main_params_dtype = torch.float32
    cfg.optimizer.exp_avg_dtype = torch.float32
    cfg.optimizer.exp_avg_sq_dtype = torch.float32
    cfg.optimizer.lr = 1.6e-3
    # The scheduler applies this constant weight decay every step (Bridge's scheduler value).
    cfg.optimizer.weight_decay = 0.033
    cfg.optimizer.min_lr = 1.6e-5
    cfg.scheduler.lr_warmup_iters = 333

    # Keep BF16 compute while reducing gradients in BF16 instead of FP32.
    cfg.model.bf16 = True
    cfg.model.params_dtype = torch.bfloat16
    cfg.ddp.grad_reduce_in_fp32 = False

    # TP communication overlap needs TP > 1, so it stays off.
    cfg.model.tp_comm_overlap = False
    cfg.model.delay_wgrad_compute = False
    cfg.model.overlap_moe_expert_parallel_comm = False

    cfg.checkpoint.save_interval = 200
    cfg.checkpoint.async_save = False
    cfg.checkpoint.ckpt_assume_constant_structure = True
    cfg.checkpoint.dist_ckpt_strictness = "log_all"

    cfg.optimizer.use_distributed_optimizer = True
    cfg.optimizer.overlap_param_gather = True
    cfg.ddp.overlap_grad_reduce = True
    cfg.ddp.check_for_nan_in_grad = True
    cfg.ddp.check_for_large_grads = True
    cfg.ddp.bucket_size = 128 * 1024 * 1024
    cfg.rerun_state_machine.check_for_nan_in_loss = True

    cfg.model.init_method_std = 0.0173
    cfg.model.use_fused_weighted_squared_relu = True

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
    cfg.model.deterministic_mode = True
    cfg.model.cross_entropy_loss_fusion = False
    # Only the MoE aux-loss fusion is non-deterministic; fused TopK routing stays on.
    cfg.model.moe_router_aux_loss_fusion = False
    cfg.model.tp_comm_overlap = False
    return cfg


def nemotron_3_5_lightning_pretrain_8gpu_gb200_bf16_8k_config() -> PretrainConfigContainer:
    """Return the Nemotron 3.5 Lightning BF16 8K pretraining config for eight GB200 GPUs.

    Bridge names this recipe ``nemotron_3_5_lightning_pretrain_8k_config``.
    It keeps the H100 convergence contract and changes only GB200 execution
    settings. Bridge exports the H100 recipe's environment with
    NVLINK_DOMAIN_SIZE=72 and USE_MNNVL=1.
    """
    cfg = nemotron_3_5_lightning_pretrain_config()

    # Keep the H100 convergence contract intact and change only GB200
    # execution/performance settings.
    cfg.train.micro_batch_size = 2
    cfg.model.context_parallel_size = 1
    cfg.model.cp_comm_type = None
    cfg.model.cross_entropy_fusion_impl = "te"
    cfg.model.cuda_graph_impl = "none"
    cfg.model.cuda_graph_modules = []
    cfg.model.recompute_granularity = None
    cfg.model.recompute_modules = None
    cfg.model.recompute_method = None
    cfg.model.recompute_num_layers = None
    cfg.ddp.average_in_collective = False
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
    cfg.model.deterministic_mode = True
    cfg.model.cross_entropy_loss_fusion = False
    # Only the MoE aux-loss fusion is non-deterministic; fused TopK routing stays on.
    cfg.model.moe_router_aux_loss_fusion = False
    cfg.model.tp_comm_overlap = False
    return cfg


def nemotron_3_5_lightning_pretrain_8gpu_gb200_bf16_8k_fsdp_config() -> PretrainConfigContainer:
    """Return the Nemotron 3.5 Lightning BF16 8K Megatron FSDP config for GB200.

    Bridge names this recipe ``nemotron_3_5_lightning_pretrain_8k_fsdp_config``.
    """
    cfg = nemotron_3_5_lightning_pretrain_8gpu_gb200_bf16_8k_config()

    # Megatron FSDP module hooks are incompatible with Transformer Engine CUDA
    # graph capture. Keep all convergence settings inherited from the BF16
    # reference recipe and change only FSDP and its required execution knobs.
    cfg.model.cuda_graph_impl = "none"
    cfg.model.cuda_graph_modules = []

    cfg.ddp.use_megatron_fsdp = True
    cfg.ddp.num_distributed_optimizer_instances = 1
    cfg.ddp.data_parallel_sharding_strategy = "optim_grads_params"
    cfg.ddp.outer_dp_sharding_strategy = "no_shard"
    cfg.ddp.average_in_collective = False
    cfg.ddp.megatron_fsdp_main_params_dtype = torch.float32
    cfg.ddp.megatron_fsdp_main_grads_dtype = torch.float32
    cfg.ddp.megatron_fsdp_grad_comm_dtype = torch.bfloat16

    cfg.checkpoint.load = None
    cfg.checkpoint.ckpt_format = "fsdp_dtensor"
    return cfg


# =============================================================================
# Nemotron 3 Super (120B-A12B)
# =============================================================================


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

    # Model config: Nemotron 3 Super 120B-A12B as Nemotron3Bridge converts
    # nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16
    # (revision 2dc98e2afe4face0e4ce40972a915c45368bd34a).
    cfg.model = HybridModelConfig(
        transformer=TransformerConfig(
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
            # Mamba
            mamba_num_heads=128,
            mamba_head_dim=64,
            mamba_num_groups=8,
            mamba_state_dim=128,
            # Latent mixture of experts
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
            moe_permute_fusion=True,
            # Fusions
            masked_softmax_fusion=True,
            persist_layer_norm=True,
            bias_dropout_fusion=True,
            gradient_accumulation_fusion=True,
            deallocate_pipeline_outputs=True,
            apply_rope_fusion=True,
        ),
        vocab_size=131072,
        seq_length=8192,
        # Two MTP depths of the checkpoint's shared "*E" block (see MTP Settings below).
        hybrid_layer_pattern=(
            "MEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEMEM*EMEMEMEMEM*"
            "EMEMEMEMEM*EMEMEMEMEM*EMEMEMEM*EMEMEMEME/*E/*E"
        ),
        position_embedding_type="none",
        share_embeddings_and_output_weights=False,
        extra_checkpoint_metadata={"hf_model_id": _NEMOTRON_3_SUPER_HF_MODEL_ID},
    )
    # Bridge's default Super tokenizer is the shared Nemotron 3 tokenizer of the Nano repository.
    cfg.tokenizer.tokenizer_model = _NEMOTRON_3_NANO_HF_MODEL_ID

    # Parallelism Settings
    cfg.model.tensor_model_parallel_size = 8
    cfg.model.pipeline_model_parallel_size = 1
    cfg.model.pipeline_dtype = torch.bfloat16
    cfg.model.virtual_pipeline_model_parallel_size = None
    cfg.model.context_parallel_size = 1
    cfg.model.sequence_parallel = True
    cfg.model.expert_tensor_parallel_size = 1
    cfg.model.expert_model_parallel_size = 16
    cfg.model.pipeline_model_parallel_layout = None

    # Dataset Configuration
    cfg.data.dataset.sequence_length = 8192
    cfg.data.dataset.blend = None
    cfg.data.dataset.mmap_bin_files = False
    cfg.data.dataloader.num_workers = 1

    # MoE Token Dispatcher Settings
    cfg.model.moe_token_dispatcher_type = "alltoall"
    cfg.model.moe_shared_expert_overlap = False
    cfg.model.moe_flex_dispatcher_backend = "hybridep"

    # Training Configuration. Bounded 100-step cohort schedule, matching the
    # other H100 verification recipes (GBS 1024 / MBS 1 / 100 steps).
    cfg.train.train_iters = 100
    cfg.train.global_batch_size = 1024
    cfg.train.micro_batch_size = 1
    cfg.train.manual_gc = False
    cfg.train.manual_gc_interval = 0

    # Validation
    cfg.validation.eval_interval = 1000

    # Transformer Engine (TE)
    cfg.model.transformer_impl = "transformer_engine"

    # CUDA Graph (TE impl + partial scopes: ~40% throughput gain over disabled)
    cfg.model.cuda_graph_impl = "transformer_engine"
    cfg.model.cuda_graph_modules = ["attn", "mamba", "moe_router", "moe_preprocess"]
    cfg.model.cuda_graph_warmup_steps = 3

    # Kernel Selections
    cfg.model.attention_backend = AttnBackend.fused
    cfg.model.cross_entropy_loss_fusion = True
    cfg.model.cross_entropy_fusion_impl = "te"
    # The RNG config owns the TE RNG tracker; finalization copies it to the model.
    cfg.rng.te_rng_tracker = True

    # MTP Settings (HF config has num_nextn_predict_layers=1 for the shared block;
    # mtp_num_layers=2 controls forward-pass repetitions with mtp_use_repeated_layer)
    cfg.model.mtp_num_layers = 2
    cfg.model.calculate_per_token_loss = True
    cfg.model.mtp_loss_scaling_factor = 0.3
    cfg.model.mtp_use_repeated_layer = True

    # Mixed Precision. Gradients reduce in BF16 to bound the gradient buffer.
    cfg.model.bf16 = True
    cfg.model.params_dtype = torch.bfloat16
    cfg.ddp.grad_reduce_in_fp32 = False

    # Optimizer hyperparameters
    cfg.optimizer.lr = 4.5e-4
    cfg.optimizer.min_lr = 4.5e-6
    cfg.optimizer.weight_decay = 0.1
    cfg.optimizer.adam_beta1 = 0.9
    cfg.optimizer.adam_beta2 = 0.95
    cfg.optimizer.adam_eps = 1e-8
    cfg.scheduler.lr_warmup_iters = 40
    cfg.scheduler.lr_decay_iters = 100
    cfg.scheduler.lr_decay_style = "WSD"

    # Checkpoint Configuration
    cfg.checkpoint.save_interval = 200
    cfg.checkpoint.ckpt_assume_constant_structure = True
    cfg.checkpoint.dist_ckpt_strictness = "log_all"
    cfg.checkpoint.async_save = True
    # Asynchronous saves run in the persistent checkpoint worker (Bridge's default).
    cfg.checkpoint.use_persistent_ckpt_worker = True

    # DDP Configuration. Overlap stays off so full-model checkpoint saves are
    # ordered after all DDP collectives.
    cfg.optimizer.use_distributed_optimizer = True
    cfg.optimizer.overlap_param_gather = False
    cfg.ddp.overlap_grad_reduce = False
    cfg.ddp.check_for_nan_in_grad = True
    cfg.ddp.average_in_collective = False

    # Reduced-memory optimizer state.
    cfg.optimizer.use_precision_aware_optimizer = True
    cfg.optimizer.main_params_dtype = torch.float16
    cfg.optimizer.exp_avg_dtype = torch.bfloat16
    cfg.optimizer.exp_avg_sq_dtype = torch.bfloat16

    cfg.model.init_method_std = 0.014
    cfg.model.apply_rope_fusion = False
    cfg.model.gradient_accumulation_fusion = True
    cfg.model.use_fused_weighted_squared_relu = True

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

    # The measured H100 layout avoids TP communication while using PP to fit
    # the dense layers and EP to shard the experts across all 64 GPUs.
    cfg.model.tensor_model_parallel_size = 1
    cfg.model.pipeline_model_parallel_size = 2
    cfg.model.pipeline_dtype = torch.bfloat16
    cfg.model.context_parallel_size = 1
    cfg.model.virtual_pipeline_model_parallel_size = None
    cfg.model.pipeline_model_parallel_layout = None
    cfg.model.sequence_parallel = False
    cfg.model.expert_tensor_parallel_size = 1
    cfg.model.expert_model_parallel_size = 32
    cfg.model.overlap_p2p_comm = False
    cfg.model.batch_p2p_comm = True

    cfg.model.seq_length = 4096
    cfg.data.dataset.sequence_length = 4096
    # Match the canonical GPT-OSS 120B H100 benchmark shape. DP=1 for
    # TP1/PP2/EP32, so this yields 1,280 microbatches per optimizer step.
    cfg.train.global_batch_size = 1280
    cfg.train.micro_batch_size = 1

    cfg.model.moe_token_dispatcher_type = "flex"
    cfg.model.moe_flex_dispatcher_backend = "hybridep"
    cfg.model.moe_flex_dispatcher_num_sms = 32
    # Keep HybridEP inputs static without its per-layer metadata all-reduce.
    # At this shape, 1.10x capacity gives each expert 10% headroom over the
    # 5,632-token mean. The fixed expert padding keeps downstream collective
    # shapes consistent under natural routing without over-sizing activations.
    cfg.model.moe_hybridep_pad_uneven_dispatch_inputs = False
    cfg.model.moe_expert_capacity_factor = 1.10
    cfg.model.moe_pad_expert_input_to_capacity = True
    cfg.model.moe_shared_expert_overlap = False
    # Forced routing changes the training objective and remains benchmark-only.
    cfg.model.moe_router_force_load_balancing = False

    cfg.model.cuda_graph_impl = "none"
    cfg.model.cuda_graph_modules = []
    cfg.model.apply_rope_fusion = True
    # The RNG config owns the TE RNG tracker; finalization copies it to the model.
    cfg.rng.te_rng_tracker = False
    cfg.model.recompute_granularity = "selective"
    # Fixed-capacity dispatch keeps MoE replay collectives shape-stable while
    # full MoE recompute provides the measured H100 activation headroom.
    cfg.model.recompute_modules = ["layernorm", "moe_act", "moe", "core_attn"]

    cfg.optimizer.use_precision_aware_optimizer = True
    cfg.optimizer.main_grads_dtype = torch.bfloat16
    cfg.optimizer.main_params_dtype = torch.float16
    cfg.optimizer.exp_avg_dtype = torch.bfloat16
    cfg.optimizer.exp_avg_sq_dtype = torch.bfloat16
    cfg.optimizer.optimizer_cpu_offload = False
    cfg.optimizer.optimizer_offload_fraction = 0.0
    cfg.optimizer.overlap_cpu_optimizer_d2h_h2d = False

    cfg.model.bf16 = True
    cfg.model.params_dtype = torch.bfloat16
    cfg.ddp.grad_reduce_in_fp32 = False

    # Keep DDP collectives ordered with PP and expert communication.
    cfg.optimizer.overlap_param_gather = False
    cfg.ddp.overlap_grad_reduce = False
    cfg.ddp.average_in_collective = False
    # Retain enough watchdog headroom for first-step bring-up of the 120B model.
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

    # Model config: Nemotron 3 Super 120B-A12B as Nemotron3Bridge converts
    # nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16
    # (revision 2dc98e2afe4face0e4ce40972a915c45368bd34a).
    cfg.model = HybridModelConfig(
        transformer=TransformerConfig(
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
            # Mamba
            mamba_num_heads=128,
            mamba_head_dim=64,
            mamba_num_groups=8,
            mamba_state_dim=128,
            # Latent mixture of experts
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
            moe_permute_fusion=True,
            # Fusions
            masked_softmax_fusion=True,
            persist_layer_norm=True,
            bias_dropout_fusion=True,
            gradient_accumulation_fusion=True,
            deallocate_pipeline_outputs=True,
            apply_rope_fusion=True,
        ),
        vocab_size=131072,
        seq_length=8192,
        # Two MTP depths of the checkpoint's shared "*E" block.
        hybrid_layer_pattern=(
            "MEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEMEM*EMEMEMEMEM*"
            "EMEMEMEMEM*EMEMEMEMEM*EMEMEMEM*EMEMEMEME/*E/*E"
        ),
        position_embedding_type="none",
        share_embeddings_and_output_weights=False,
        extra_checkpoint_metadata={"hf_model_id": _NEMOTRON_3_SUPER_HF_MODEL_ID},
    )
    # Bridge's default Super tokenizer is the shared Nemotron 3 tokenizer of the Nano repository.
    cfg.tokenizer.tokenizer_model = _NEMOTRON_3_NANO_HF_MODEL_ID

    # Model parallelism, kernels, routing, and MTP.
    cfg.model.tensor_model_parallel_size = 2
    cfg.model.pipeline_model_parallel_size = 1
    cfg.model.pipeline_dtype = torch.bfloat16
    cfg.model.virtual_pipeline_model_parallel_size = None
    cfg.model.context_parallel_size = 1
    cfg.model.sequence_parallel = True
    cfg.model.expert_tensor_parallel_size = 1
    cfg.model.expert_model_parallel_size = 64
    cfg.model.pipeline_model_parallel_layout = None
    cfg.model.moe_token_dispatcher_type = "flex"
    cfg.model.moe_shared_expert_overlap = False
    cfg.model.moe_flex_dispatcher_backend = "ncclep"
    # Device-side expert token counts: the legacy grouped MLP syncs them to the host every layer,
    # which NCCL EP's faster dispatch exposes as a CPU stall.
    cfg.model.moe_use_grouped_tensor = True
    cfg.model.transformer_impl = "transformer_engine"
    cfg.model.cuda_graph_impl = "transformer_engine"
    cfg.model.cuda_graph_warmup_steps = 3
    cfg.model.attention_backend = AttnBackend.fused
    cfg.model.cross_entropy_loss_fusion = True
    cfg.model.cross_entropy_fusion_impl = "te"
    # The RNG config owns the TE RNG tracker; finalization copies it to the model.
    cfg.rng.te_rng_tracker = True
    # Reuse the source's shared MTP block for two prediction depths.
    cfg.model.mtp_num_layers = 2
    cfg.model.calculate_per_token_loss = True
    cfg.model.mtp_loss_scaling_factor = 0.3
    cfg.model.mtp_use_repeated_layer = True
    cfg.model.init_method_std = 0.014
    cfg.model.apply_rope_fusion = True
    cfg.model.gradient_accumulation_fusion = True
    cfg.model.use_fused_weighted_squared_relu = True
    cfg.model.moe_router_force_load_balancing = False
    cfg.model.moe_flex_dispatcher_num_sms = 32
    cfg.model.cuda_graph_modules = ["attn", "mamba", "moe_router", "moe_preprocess"]
    cfg.model.recompute_granularity = None

    # Dataset.
    cfg.data.dataset.sequence_length = 8192
    cfg.data.dataset.blend = None
    cfg.data.dataset.mmap_bin_files = False
    cfg.data.dataloader.num_workers = 1

    # Training schedule and batch size.
    cfg.train.train_iters = 39735
    cfg.train.global_batch_size = 512
    cfg.train.micro_batch_size = 1
    cfg.train.manual_gc = False
    cfg.train.manual_gc_interval = 0

    # Validation.
    cfg.validation.eval_interval = 1000

    # Optimizer state and hyperparameters.
    cfg.optimizer.lr = 0.00045
    cfg.optimizer.min_lr = 4.5e-06
    cfg.optimizer.weight_decay = 0.1
    cfg.optimizer.adam_beta1 = 0.9
    cfg.optimizer.adam_beta2 = 0.95
    cfg.optimizer.adam_eps = 1e-08
    cfg.optimizer.use_precision_aware_optimizer = False
    cfg.optimizer.main_params_dtype = torch.float32
    cfg.optimizer.exp_avg_dtype = torch.float32
    cfg.optimizer.exp_avg_sq_dtype = torch.float32
    cfg.optimizer.optimizer_cpu_offload = False
    cfg.optimizer.optimizer_offload_fraction = 0.0

    # Learning-rate and weight-decay schedule.
    cfg.scheduler.lr_warmup_iters = 333
    cfg.scheduler.lr_decay_iters = None
    cfg.scheduler.lr_decay_style = "WSD"

    # Precision policy.
    cfg.model.bf16 = True
    cfg.model.params_dtype = torch.bfloat16
    cfg.ddp.grad_reduce_in_fp32 = False

    # Checkpoint policy.
    cfg.checkpoint.save_interval = 200
    cfg.checkpoint.ckpt_assume_constant_structure = True
    cfg.checkpoint.dist_ckpt_strictness = "log_all"
    cfg.checkpoint.async_save = True
    # Asynchronous saves run in the persistent checkpoint worker (Bridge's default).
    cfg.checkpoint.use_persistent_ckpt_worker = True

    # Gradient reduction and communication.
    cfg.optimizer.use_distributed_optimizer = True
    cfg.optimizer.overlap_param_gather = True
    cfg.ddp.overlap_grad_reduce = True
    cfg.ddp.check_for_nan_in_grad = True
    cfg.ddp.average_in_collective = False

    return cfg


# =============================================================================
# Nemotron 3 Ultra (550B-A55B)
# =============================================================================


def nemotron_3_ultra_pretrain_24gpu_h100_bf16_config() -> PretrainConfigContainer:
    """Return a pre-training config for Nemotron 3 Ultra on 24 H100 GPUs (TP1/PP3/EP8).

    Besides the module's launch environment, Bridge also exports
    NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN=8, NVLINK_DOMAIN_SIZE=8 and USE_MNNVL=0.

    Returns:
        Pre-training configuration for Nemotron 3 Ultra.
    """
    cfg = _pretrain_common()

    # Model config: Nemotron 3 Ultra 550B-A55B as Nemotron3Bridge converts
    # nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16
    # (revision 77df655d5e9f8362164ed14dd8b48f8bce657498).
    cfg.model = HybridModelConfig(
        transformer=TransformerConfig(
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
            # Mamba
            mamba_num_heads=256,
            mamba_head_dim=64,
            mamba_num_groups=8,
            mamba_state_dim=128,
            # Latent mixture of experts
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
            moe_permute_fusion=True,
            # Fusions
            masked_softmax_fusion=True,
            persist_layer_norm=True,
            bias_dropout_fusion=True,
            gradient_accumulation_fusion=True,
            deallocate_pipeline_outputs=True,
            apply_rope_fusion=True,
        ),
        vocab_size=131072,
        seq_length=8192,
        # Two MTP depths of the checkpoint's shared "*E" block.
        hybrid_layer_pattern=(
            "MEMEMEM*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEMEMEM*EMEMEMEM*"
            "EMEMEM*EMEMEMEM*EMEMEMEME/*E/*E"
        ),
        position_embedding_type="none",
        share_embeddings_and_output_weights=False,
        extra_checkpoint_metadata={"hf_model_id": _NEMOTRON_3_ULTRA_HF_MODEL_ID},
    )
    cfg.model.tensor_model_parallel_size = 1
    cfg.model.pipeline_model_parallel_size = 3
    cfg.model.pipeline_dtype = torch.bfloat16
    cfg.model.virtual_pipeline_model_parallel_size = None
    cfg.model.context_parallel_size = 1
    cfg.model.sequence_parallel = True
    cfg.model.expert_tensor_parallel_size = 1
    cfg.model.expert_model_parallel_size = 8
    cfg.model.pipeline_model_parallel_layout = None
    cfg.model.apply_rope_fusion = False
    cfg.model.attention_backend = AttnBackend.fused
    cfg.model.gradient_accumulation_fusion = True
    cfg.model.init_method_std = 0.014
    cfg.model.use_fused_weighted_squared_relu = True
    cfg.model.calculate_per_token_loss = True
    cfg.model.moe_token_dispatcher_type = "flex"
    cfg.model.moe_shared_expert_overlap = False
    cfg.model.moe_flex_dispatcher_backend = "hybridep"
    cfg.model.cuda_graph_impl = "none"
    cfg.model.cuda_graph_modules = []
    cfg.model.mtp_num_layers = 2
    cfg.model.mtp_loss_scaling_factor = 0.3
    cfg.model.mtp_use_repeated_layer = True
    # The RNG config owns the TE RNG tracker; finalization copies it to the model.
    cfg.rng.te_rng_tracker = True

    cfg.tokenizer.tokenizer_model = _NEMOTRON_3_ULTRA_HF_MODEL_ID
    cfg.data.dataset.sequence_length = 8192
    cfg.data.dataset.blend = None
    cfg.data.dataset.mmap_bin_files = False
    cfg.data.dataloader.num_workers = 1

    cfg.train.train_iters = 39735
    cfg.train.global_batch_size = 3072
    cfg.train.micro_batch_size = 1
    cfg.train.manual_gc = False
    cfg.train.manual_gc_interval = 0
    cfg.validation.eval_interval = 1000

    cfg.model.transformer_impl = "transformer_engine"
    cfg.model.cross_entropy_loss_fusion = True
    cfg.model.cross_entropy_fusion_impl = "te"
    # BF16 mixed precision with FP32 gradient reduction.
    cfg.model.bf16 = True
    cfg.model.params_dtype = torch.bfloat16
    cfg.ddp.grad_reduce_in_fp32 = True

    cfg.optimizer.lr = 2.5e-4
    cfg.optimizer.min_lr = 2.5e-4
    cfg.optimizer.weight_decay = 0.1
    cfg.optimizer.adam_beta1 = 0.9
    cfg.optimizer.adam_beta2 = 0.95
    cfg.optimizer.adam_eps = 1e-8
    cfg.scheduler.lr_warmup_iters = 0
    cfg.scheduler.lr_decay_style = "constant"

    cfg.checkpoint.save_interval = 200
    cfg.checkpoint.ckpt_assume_constant_structure = True
    cfg.checkpoint.dist_ckpt_strictness = "log_all"
    cfg.checkpoint.async_save = True
    # Asynchronous saves run in the persistent checkpoint worker (Bridge's default).
    cfg.checkpoint.use_persistent_ckpt_worker = True
    cfg.checkpoint.async_write_results_mp_mode = "spawn"

    cfg.optimizer.use_distributed_optimizer = True
    cfg.optimizer.overlap_param_gather = True
    cfg.ddp.overlap_grad_reduce = True
    cfg.ddp.check_for_nan_in_grad = True
    cfg.ddp.average_in_collective = False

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

    # Large-scale execution settings without benchmark-only policy.
    cfg.ddp.grad_reduce_in_fp32 = True

    # Keep the performance recipe's supported kernels and memory-management
    # settings, but retain the library recipe's optimizer, scheduler,
    # checkpointing, natural routing, and numerical validation contracts.
    cfg.model.apply_rope_fusion = True
    cfg.model.cross_entropy_fusion_impl = "native"
    cfg.model.moe_grouped_gemm = True
    cfg.model.moe_permute_fusion = True
    cfg.model.moe_router_fusion = True
    cfg.model.moe_shared_expert_overlap = False
    cfg.model.moe_router_force_load_balancing = False
    cfg.model.moe_router_padding_for_quantization = False
    cfg.model.cuda_graph_impl = "none"
    cfg.model.cuda_graph_modules = []

    cfg.train.micro_batch_size = 1
    cfg.train.manual_gc = True
    cfg.train.manual_gc_interval = 100
    cfg.dist.high_priority_stream_groups = ["ep"]
    cfg.dist.distributed_timeout_minutes = 30

    cfg.ddp.check_for_nan_in_grad = True
    cfg.ddp.check_for_large_grads = True
    cfg.rerun_state_machine.check_for_nan_in_loss = True
    cfg.logger.log_interval = 1
    cfg.logger.log_throughput = True

    # TP4/PP1/EP64 Megatron-FSDP layout.
    cfg.model.tensor_model_parallel_size = 4
    cfg.model.pipeline_model_parallel_size = 1
    cfg.model.pipeline_dtype = torch.bfloat16
    cfg.model.virtual_pipeline_model_parallel_size = None
    cfg.model.context_parallel_size = 1
    cfg.model.sequence_parallel = True
    cfg.model.expert_tensor_parallel_size = 1
    cfg.model.expert_model_parallel_size = 64
    cfg.model.pipeline_model_parallel_layout = None
    cfg.model.seq_length = 8192
    cfg.data.dataset.sequence_length = 8192
    cfg.train.global_batch_size = 512

    # Stateful DeepEP/HybridEP dispatch cannot be replayed by the full-layer
    # activation checkpoint used to fit Ultra on H100. Use the supported
    # stateless all-to-all dispatcher for this hardware profile.
    cfg.model.moe_token_dispatcher_type = "alltoall"
    cfg.model.moe_flex_dispatcher_backend = None
    cfg.model.use_transformer_engine_op_fuser = False
    cfg.model.recompute_granularity = "full"
    cfg.model.recompute_method = "block"
    # Recompute every model layer: the 64-layer performance setting leaves too
    # little headroom for naturally routed real-data batches on 80-GB H100s.
    cfg.model.recompute_num_layers = 108
    cfg.model.recompute_modules = None
    cfg.model.mlp_chunks_for_training = 64
    # HybridModelConfig has no Mamba chunk-size field, so the stack spec carries it.
    cfg.model.hybrid_stack_spec = configure_mamba_chunk_size(hybrid_stack_spec, 256)

    cfg.ddp.use_megatron_fsdp = True
    cfg.ddp.data_parallel_sharding_strategy = "optim_grads_params"
    cfg.ddp.keep_fp8_transpose_cache = False
    cfg.optimizer.reuse_grad_buf_for_mxfp8_param_ag = False
    cfg.ddp.megatron_fsdp_enable_fine_grained_param_gather = True
    cfg.optimizer.overlap_param_gather = True
    cfg.ddp.average_in_collective = False
    cfg.model.init_model_with_meta_device = True

    # Use one distributed-optimizer instance so this memory-feasible profile
    # uses pure FSDP rather than an outer HSDP group.
    cfg.ddp.num_distributed_optimizer_instances = 1
    cfg.ddp.outer_dp_sharding_strategy = "no_shard"
    cfg.ddp.megatron_fsdp_grad_comm_dtype = torch.float32
    cfg.ddp.megatron_fsdp_main_params_dtype = torch.float32
    cfg.ddp.megatron_fsdp_main_grads_dtype = torch.float32
    cfg.ddp.megatron_fsdp_use_decoupled_grad = True
    cfg.ddp.suggested_communication_unit_size = 1

    cfg.optimizer.use_precision_aware_optimizer = True
    cfg.optimizer.main_params_dtype = torch.float32
    cfg.optimizer.main_grads_dtype = torch.float32
    cfg.optimizer.exp_avg_dtype = torch.bfloat16
    cfg.optimizer.exp_avg_sq_dtype = torch.bfloat16
    cfg.model.gradient_accumulation_fusion = True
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

    # Large-scale execution settings without benchmark-only policy.
    cfg.ddp.grad_reduce_in_fp32 = True

    # Keep the performance recipe's supported kernels and memory-management
    # settings, but retain the library recipe's optimizer, scheduler,
    # checkpointing, natural routing, and numerical validation contracts.
    cfg.model.apply_rope_fusion = True
    cfg.model.cross_entropy_fusion_impl = "native"
    cfg.model.moe_grouped_gemm = True
    cfg.model.moe_permute_fusion = True
    cfg.model.moe_router_fusion = True
    cfg.model.moe_shared_expert_overlap = False
    cfg.model.moe_router_force_load_balancing = False
    cfg.model.moe_router_padding_for_quantization = False
    cfg.model.cuda_graph_impl = "none"
    cfg.model.cuda_graph_modules = []

    cfg.train.micro_batch_size = 1
    cfg.train.manual_gc = True
    cfg.train.manual_gc_interval = 100
    cfg.dist.high_priority_stream_groups = ["ep"]
    cfg.dist.distributed_timeout_minutes = 30

    cfg.ddp.check_for_nan_in_grad = True
    cfg.ddp.check_for_large_grads = True
    cfg.rerun_state_machine.check_for_nan_in_loss = True
    cfg.logger.log_interval = 1
    cfg.logger.log_throughput = True

    # TP4/PP4/EP16 fits naturally routed real-data batches while keeping each
    # expert-parallel group inside one NVLink domain.
    cfg.model.tensor_model_parallel_size = 4
    cfg.model.pipeline_model_parallel_size = 4
    cfg.model.pipeline_dtype = torch.bfloat16
    cfg.model.virtual_pipeline_model_parallel_size = None
    cfg.model.context_parallel_size = 1
    cfg.model.sequence_parallel = True
    cfg.model.expert_tensor_parallel_size = 1
    cfg.model.expert_model_parallel_size = 16
    cfg.model.pipeline_model_parallel_layout = None
    cfg.model.seq_length = 8192
    cfg.data.dataset.sequence_length = 8192
    cfg.train.global_batch_size = 256

    cfg.model.moe_token_dispatcher_type = "flex"
    cfg.model.moe_flex_dispatcher_backend = "ncclep"
    cfg.model.moe_hybridep_pad_uneven_dispatch_inputs = True
    cfg.model.moe_flex_dispatcher_num_sms = 32
    cfg.model.use_transformer_engine_op_fuser = True
    cfg.model.fine_grained_activation_offloading = True
    cfg.model.min_offloaded_tensor_size = 350_000_000
    cfg.model.offload_modules = ["fused_group_mlp"]
    cfg.model.fine_grained_offloading_max_inflight_offloads = 1
    # Flash Attention recomputes its largest intermediates. Layernorm
    # recompute adds enough headroom for natural-routing expert hotspots;
    # weighted-SReLU cannot use Transformer Engine's BF16 moe_act recompute.
    cfg.model.recompute_granularity = "selective"
    cfg.model.recompute_method = None
    cfg.model.recompute_num_layers = None
    cfg.model.recompute_modules = ["core_attn", "layernorm"]

    cfg.ddp.use_megatron_fsdp = False
    cfg.optimizer.use_distributed_optimizer = True
    cfg.ddp.num_distributed_optimizer_instances = 1
    cfg.ddp.num_buckets = 48
    cfg.ddp.average_in_collective = False
    cfg.optimizer.use_precision_aware_optimizer = True
    cfg.optimizer.overlap_param_gather = True
    cfg.checkpoint.ckpt_format = "torch_dist"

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
    cfg.model.deterministic_mode = True
    cfg.model.cross_entropy_loss_fusion = False
    # Only the MoE aux-loss fusion is non-deterministic; fused TopK routing stays on.
    cfg.model.moe_router_aux_loss_fusion = False
    cfg.model.tp_comm_overlap = False
    return cfg
