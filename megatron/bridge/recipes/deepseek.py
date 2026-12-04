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
# https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/98c436ee3a9a484643e40cc6814dcd1e531073ef/src/megatron/bridge/recipes/deepseek/h100/deepseek_v3.py

"""DeepSeek-V3 (671B) pretraining recipes using MLM config types and MLM's training loop.

Each recipe follows the Megatron Bridge H100 recipe of the same name. The model
architecture is written out as ``DeepSeekV3Bridge`` converts
deepseek-ai/DeepSeek-V3, so building a recipe downloads nothing, and recipe
checkpoints use the same layer spec as converted checkpoints.

Mock data and a NullTokenizer with DeepSeek-V3's 129280-token vocabulary support
from-scratch training. Replace cfg.data and cfg.tokenizer together to train on
tokenized real data.

Native configs carry no process environment. Bridge launches these recipes with
the variables below; export them before launching. The last three describe
HybridEP's 8-GPU NVLink domains on H100.

    NCCL_GRAPH_REGISTER=0 NCCL_NVLS_ENABLE=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    TORCH_NCCL_AVOID_RECORD_STREAMS=1 TORCH_NCCL_HIGH_PRIORITY=1
    NVTE_FWD_LAYERNORM_SM_MARGIN=20 NVTE_BWD_LAYERNORM_SM_MARGIN=20
    NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN=8 NVLINK_DOMAIN_SIZE=8 USE_MNNVL=0
"""

from functools import partial

import torch
import torch.nn.functional as F

from megatron.bridge.models.deepseek.attention import get_deepseek_decoder_block_spec
from megatron.bridge.models.transformer_config import MLATransformerConfig
from megatron.bridge.recipes.common import _pretrain_common
from megatron.core.transformer.enums import AttnBackend
from megatron.training.config import PretrainConfigContainer
from megatron.training.models.gpt import GPTModelConfig


def deepseek_v3_pretrain_1024gpu_h100_bf16_config() -> PretrainConfigContainer:
    """Return a pre-training config for DeepSeek-V3 (671B).

    Recommended parallelism: TP=2, PP=16, EP=64.
    """
    cfg = _pretrain_common()

    # Model config: DeepSeek-V3 as DeepSeekV3Bridge converts deepseek-ai/DeepSeek-V3
    # (revision e815299b0bcbac849fa540c768ef21845365c9eb).
    cfg.model = GPTModelConfig(
        transformer=MLATransformerConfig(
            num_layers=61,
            hidden_size=7168,
            ffn_hidden_size=18432,
            num_attention_heads=128,
            num_query_groups=128,
            kv_channels=64,
            normalization="RMSNorm",
            layernorm_epsilon=1e-6,
            activation_func=F.silu,
            gated_linear_unit=True,
            add_bias_linear=False,
            hidden_dropout=0.0,
            attention_dropout=0.0,
            attention_softmax_in_fp32=False,
            qk_layernorm=True,
            # Multi-latent attention
            q_lora_rank=1536,
            kv_lora_rank=512,
            qk_head_dim=128,
            qk_pos_emb_head_dim=64,
            v_head_dim=128,
            # YaRN rotary embedding, applied inside MLA attention
            rope_type="yarn",
            original_max_position_embeddings=4096,
            beta_fast=32,
            beta_slow=1,
            mscale=1.0,
            mscale_all_dim=1.0,
            # Mixture of experts: the first 3 layers are dense
            num_moe_experts=256,
            moe_ffn_hidden_size=2048,
            moe_shared_expert_intermediate_size=2048,
            moe_layer_freq=[0] * 3 + [1] * 58,
            moe_router_topk=8,
            moe_router_num_groups=8,
            moe_router_group_topk=4,
            moe_router_topk_scaling_factor=2.5,
            moe_router_score_function="sigmoid",
            moe_router_pre_softmax=True,
            moe_router_enable_expert_bias=True,
            moe_router_dtype="fp32",
            moe_router_load_balancing_type="seq_aux_loss",
            moe_aux_loss_coeff=0.0001,
            # Fusions
            gradient_accumulation_fusion=True,
            bias_activation_fusion=True,
            bias_dropout_fusion=True,
            masked_softmax_fusion=True,
            persist_layer_norm=True,
            apply_rope_fusion=False,
        ),
        transformer_layer_spec=partial(
            get_deepseek_decoder_block_spec, use_transformer_engine=True
        ),
        vocab_size=129280,
        make_vocab_size_divisible_by=1280,
        position_embedding_type="rope",
        rope_scaling_factor=1.0,
        share_embeddings_and_output_weights=False,
    )

    # Tokenizer - uses NullTokenizer by default (no HF tokenizer download needed)
    cfg.tokenizer.tokenizer_type = "NullTokenizer"
    cfg.tokenizer.tokenizer_model = None
    cfg.tokenizer.vocab_size = 129280

    # Dataset config - mock data by default. To train on tokenized data, set the blend to
    # paths and optional weights, e.g. (["path/to/data1", "path/to/data2"], [0.2, 0.8]).
    cfg.data.dataset.blend = None
    cfg.data.dataset.sequence_length = 4096
    cfg.data.dataloader.num_workers = 8

    # Parallelism settings (MoE-specific: includes expert_model_parallel_size)
    cfg.model.tensor_model_parallel_size = 2
    cfg.model.pipeline_model_parallel_size = 16
    # The first stage adds the embedding to 4 decoder layers, 14 stages hold 4 decoder layers
    # each, and the last stage holds the 61st decoder layer, MTP and the loss.
    cfg.model.pipeline_model_parallel_layout = (
        [["embedding"] + ["decoder"] * 4]
        + [["decoder"] * 4 for _ in range(14)]
        + [["decoder", "mtp", "loss"]]
    )
    cfg.model.pipeline_dtype = torch.bfloat16  # Required for PP > 1
    cfg.model.virtual_pipeline_model_parallel_size = None
    cfg.model.context_parallel_size = 1
    cfg.model.expert_model_parallel_size = 64  # MoE-specific: Expert parallelism
    cfg.model.expert_tensor_parallel_size = 1  # MoE-specific: Expert tensor parallelism
    cfg.model.sequence_parallel = True
    cfg.model.seq_length = 4096

    # MTP (Multi-Token Prediction) configuration
    cfg.model.mtp_num_layers = 1  # Set to None to disable MTP
    cfg.model.mtp_loss_scaling_factor = 0.1

    # Model-specific settings
    cfg.model.init_method_std = 0.006
    cfg.model.rotary_base = 10000.0
    cfg.model.rotary_scaling_factor = 40

    # Pipeline split settings (asymmetric stages handled by layout)
    cfg.model.account_for_embedding_in_pipeline_split = False
    cfg.model.account_for_loss_in_pipeline_split = False
    cfg.model.num_layers_in_first_pipeline_stage = None
    cfg.model.num_layers_in_last_pipeline_stage = None

    # MoE Token Dispatcher settings: flex dispatch with the HybridEP backend
    cfg.model.moe_token_dispatcher_type = "flex"
    cfg.model.moe_flex_dispatcher_backend = "hybridep"  # Options: deepep, hybridep
    cfg.model.moe_hybridep_num_sms = 16  # Number of SMs for hybridep backend

    # Training config (DIFFERENT from _pretrain_common)
    cfg.train.train_iters = 1_000_000
    cfg.train.global_batch_size = 4096
    cfg.train.micro_batch_size = 1
    cfg.validation.eval_interval = 2000
    cfg.train.manual_gc = True
    cfg.train.manual_gc_interval = 5  # Different from default 100
    cfg.train.manual_gc_eval = True

    # Scheduler config (DIFFERENT from _pretrain_common: lr_warmup_iters=2000 vs 500)
    cfg.scheduler.lr_warmup_iters = 2000

    # TE (Transformer Engine)
    cfg.model.transformer_impl = "transformer_engine"

    # CUDA Graph
    cfg.model.cuda_graph_impl = "none"
    cfg.model.cuda_graph_warmup_steps = 3

    # Kernel selections (includes MoE-specific kernels)
    cfg.model.attention_backend = AttnBackend.auto
    cfg.model.moe_router_fusion = False  # MoE-specific: Fuse router computation
    cfg.model.moe_permute_fusion = True  # MoE-specific: Fuse permute operations
    cfg.model.moe_grouped_gemm = True  # MoE-specific: Use grouped GEMM for experts
    cfg.model.cross_entropy_loss_fusion = True
    cfg.model.cross_entropy_fusion_impl = "te"

    # Memory saving (recompute & offloading) - no recompute by default.
    # Setting granularity="selective" with modules=None would make Megatron Core
    # fill recompute_modules with ["core_attn"], a recompute across all layers.
    cfg.model.recompute_granularity = None
    cfg.model.recompute_modules = None
    cfg.model.recompute_method = None
    cfg.model.recompute_num_layers = None
    cfg.model.fine_grained_activation_offloading = False
    cfg.model.offload_modules = []

    # Mixed precision - BF16 parameters and pipeline communication, BF16 gradient reduction.
    # Native configs keep precision on the model; the optimizer copies it during finalization.
    cfg.model.bf16 = True
    cfg.model.params_dtype = torch.bfloat16
    cfg.model.moe_router_padding_for_fp8 = False  # Pad router for FP8 alignment
    # FP8 stays off, but the optimizer copies the recipe name: for any name but "delayed",
    # Megatron Core, not Transformer Engine's Adam, keeps the FP32 main params and gradients,
    # as Bridge (whose default this name is) does.
    cfg.model.fp8_recipe = "tensorwise"

    # Optimizer settings - DeepSeek V3 uses precision-aware optimizer with bf16 moments
    cfg.optimizer.use_precision_aware_optimizer = True
    cfg.optimizer.main_params_dtype = torch.float32
    cfg.optimizer.main_grads_dtype = torch.bfloat16  # Different from default float32
    cfg.optimizer.exp_avg_dtype = torch.bfloat16  # Different from default float32
    cfg.optimizer.exp_avg_sq_dtype = torch.bfloat16  # Different from default float32
    # The scheduler applies this constant weight decay every step (Bridge's scheduler value).
    cfg.optimizer.weight_decay = 0.033

    # Communication overlap
    cfg.model.tp_comm_overlap = False
    cfg.model.delay_wgrad_compute = False
    cfg.model.overlap_moe_expert_parallel_comm = False
    cfg.model.moe_shared_expert_overlap = False  # Flex dispatch does not overlap shared experts

    # Checkpoint config (DIFFERENT from _pretrain_common: save_interval=2000 vs 500)
    cfg.checkpoint.save_interval = 2000
    cfg.checkpoint.async_save = False
    # cfg.checkpoint.save and cfg.checkpoint.load are set in _pretrain_common. To override:
    # cfg.checkpoint.save = "path/to/save"
    # cfg.checkpoint.load = "path/to/load"

    # DDP config (DIFFERENT: grad_reduce_in_fp32=False). The distributed optimizer and
    # parameter-gather overlap are optimizer settings; finalization copies them to DDP.
    cfg.optimizer.use_distributed_optimizer = True
    cfg.optimizer.overlap_param_gather = True
    cfg.ddp.overlap_grad_reduce = True
    cfg.ddp.check_for_nan_in_grad = True
    cfg.ddp.use_megatron_fsdp = False
    cfg.ddp.grad_reduce_in_fp32 = False  # Different from default True
    cfg.ddp.data_parallel_sharding_strategy = "no_shard"
    cfg.ddp.bucket_size = 128 * 1024 * 1024

    # MoE Force Load Balancing
    cfg.model.moe_router_force_load_balancing = False

    return cfg


def deepseek_v3_pretrain_256gpu_h100_bf16_32nodes_config() -> PretrainConfigContainer:
    """Return a pre-training config for DeepSeek-V3 (671B) with minimal nodes (32).

    Recommended parallelism: TP=2, PP=8, EP=32.
    Uses full recompute for memory efficiency.
    """
    cfg = _pretrain_common()

    # Model config: DeepSeek-V3 as DeepSeekV3Bridge converts deepseek-ai/DeepSeek-V3
    # (revision e815299b0bcbac849fa540c768ef21845365c9eb).
    cfg.model = GPTModelConfig(
        transformer=MLATransformerConfig(
            num_layers=61,
            hidden_size=7168,
            ffn_hidden_size=18432,
            num_attention_heads=128,
            num_query_groups=128,
            kv_channels=64,
            normalization="RMSNorm",
            layernorm_epsilon=1e-6,
            activation_func=F.silu,
            gated_linear_unit=True,
            add_bias_linear=False,
            hidden_dropout=0.0,
            attention_dropout=0.0,
            attention_softmax_in_fp32=False,
            qk_layernorm=True,
            # Multi-latent attention
            q_lora_rank=1536,
            kv_lora_rank=512,
            qk_head_dim=128,
            qk_pos_emb_head_dim=64,
            v_head_dim=128,
            # YaRN rotary embedding, applied inside MLA attention
            rope_type="yarn",
            original_max_position_embeddings=4096,
            beta_fast=32,
            beta_slow=1,
            mscale=1.0,
            mscale_all_dim=1.0,
            # Mixture of experts: the first 3 layers are dense
            num_moe_experts=256,
            moe_ffn_hidden_size=2048,
            moe_shared_expert_intermediate_size=2048,
            moe_layer_freq=[0] * 3 + [1] * 58,
            moe_router_topk=8,
            moe_router_num_groups=8,
            moe_router_group_topk=4,
            moe_router_topk_scaling_factor=2.5,
            moe_router_score_function="sigmoid",
            moe_router_pre_softmax=True,
            moe_router_enable_expert_bias=True,
            moe_router_dtype="fp32",
            moe_router_load_balancing_type="seq_aux_loss",
            moe_aux_loss_coeff=0.0001,
            # Fusions
            gradient_accumulation_fusion=True,
            bias_activation_fusion=True,
            bias_dropout_fusion=True,
            masked_softmax_fusion=True,
            persist_layer_norm=True,
            apply_rope_fusion=False,
        ),
        transformer_layer_spec=partial(
            get_deepseek_decoder_block_spec, use_transformer_engine=True
        ),
        vocab_size=129280,
        make_vocab_size_divisible_by=1280,
        position_embedding_type="rope",
        rope_scaling_factor=1.0,
        share_embeddings_and_output_weights=False,
    )

    # Tokenizer - uses NullTokenizer by default (no HF tokenizer download needed)
    cfg.tokenizer.tokenizer_type = "NullTokenizer"
    cfg.tokenizer.tokenizer_model = None
    cfg.tokenizer.vocab_size = 129280

    # Dataset config - mock data by default. To train on tokenized data, set the blend to
    # paths and optional weights, e.g. (["path/to/data1", "path/to/data2"], [0.2, 0.8]).
    cfg.data.dataset.blend = None
    cfg.data.dataset.sequence_length = 4096
    cfg.data.dataloader.num_workers = 8

    # Parallelism settings (32 nodes configuration)
    cfg.model.tensor_model_parallel_size = 2
    cfg.model.pipeline_model_parallel_size = 8
    # The first stage adds the embedding to 8 decoder layers, 6 stages hold 8 decoder layers
    # each, and the last stage holds the last 5 decoder layers, MTP and the loss.
    cfg.model.pipeline_model_parallel_layout = (
        [["embedding"] + ["decoder"] * 8]
        + [["decoder"] * 8 for _ in range(6)]
        + [["decoder"] * 5 + ["mtp", "loss"]]
    )
    cfg.model.pipeline_dtype = torch.bfloat16
    cfg.model.virtual_pipeline_model_parallel_size = None
    cfg.model.context_parallel_size = 1
    cfg.model.expert_model_parallel_size = 32  # Reduced for 32 nodes
    cfg.model.expert_tensor_parallel_size = 1
    cfg.model.sequence_parallel = True
    cfg.model.seq_length = 4096

    # MTP (Multi-Token Prediction) configuration
    cfg.model.mtp_num_layers = 1
    cfg.model.mtp_loss_scaling_factor = 0.1

    # Model-specific settings
    cfg.model.init_method_std = 0.006
    cfg.model.rotary_base = 10000.0
    cfg.model.rotary_scaling_factor = 40

    # Pipeline split settings
    cfg.model.account_for_embedding_in_pipeline_split = False
    cfg.model.account_for_loss_in_pipeline_split = False
    cfg.model.num_layers_in_first_pipeline_stage = None
    cfg.model.num_layers_in_last_pipeline_stage = None

    # MoE Token Dispatcher settings: flex dispatch with the HybridEP backend
    cfg.model.moe_token_dispatcher_type = "flex"
    cfg.model.moe_flex_dispatcher_backend = "hybridep"  # Options: deepep, hybridep
    cfg.model.moe_hybridep_num_sms = 16

    # Training config
    cfg.train.train_iters = 1_000_000
    cfg.train.global_batch_size = 4096
    cfg.train.micro_batch_size = 1
    cfg.validation.eval_interval = 2000
    cfg.train.manual_gc = True
    cfg.train.manual_gc_interval = 5
    cfg.train.manual_gc_eval = True

    # Scheduler config
    cfg.scheduler.lr_warmup_iters = 2000

    # TE (Transformer Engine)
    cfg.model.transformer_impl = "transformer_engine"

    # CUDA Graph
    cfg.model.cuda_graph_impl = "none"
    cfg.model.cuda_graph_warmup_steps = 3

    # Kernel selections
    cfg.model.attention_backend = AttnBackend.auto
    cfg.model.moe_router_fusion = False
    cfg.model.moe_permute_fusion = True
    cfg.model.moe_grouped_gemm = True
    cfg.model.cross_entropy_loss_fusion = True
    cfg.model.cross_entropy_fusion_impl = "te"

    # Memory saving - FULL recompute for 32 nodes (memory efficiency)
    cfg.model.recompute_granularity = "full"
    cfg.model.recompute_method = "uniform"
    cfg.model.recompute_num_layers = 1
    cfg.model.recompute_modules = None
    cfg.model.fine_grained_activation_offloading = False
    cfg.model.offload_modules = []

    # Mixed precision - BF16 parameters and pipeline communication, BF16 gradient reduction.
    # Native configs keep precision on the model; the optimizer copies it during finalization.
    cfg.model.bf16 = True
    cfg.model.params_dtype = torch.bfloat16
    cfg.model.moe_router_padding_for_fp8 = False
    # FP8 stays off, but the optimizer copies the recipe name: for any name but "delayed",
    # Megatron Core, not Transformer Engine's Adam, keeps the FP32 main params and gradients,
    # as Bridge (whose default this name is) does.
    cfg.model.fp8_recipe = "tensorwise"

    # Optimizer settings - precision-aware optimizer with bf16 moments
    cfg.optimizer.use_precision_aware_optimizer = True
    cfg.optimizer.main_params_dtype = torch.float32
    cfg.optimizer.main_grads_dtype = torch.bfloat16
    cfg.optimizer.exp_avg_dtype = torch.bfloat16
    cfg.optimizer.exp_avg_sq_dtype = torch.bfloat16
    # The scheduler applies this constant weight decay every step (Bridge's scheduler value).
    cfg.optimizer.weight_decay = 0.033

    # Communication overlap
    cfg.model.tp_comm_overlap = False
    cfg.model.delay_wgrad_compute = False
    cfg.model.overlap_moe_expert_parallel_comm = False
    cfg.model.moe_shared_expert_overlap = False  # Flex dispatch does not overlap shared experts

    # Checkpoint config
    cfg.checkpoint.save_interval = 2000
    cfg.checkpoint.async_save = False

    # DDP config. The distributed optimizer and parameter-gather overlap are optimizer
    # settings; finalization copies them to DDP.
    cfg.optimizer.use_distributed_optimizer = True
    cfg.optimizer.overlap_param_gather = True
    cfg.ddp.overlap_grad_reduce = True
    cfg.ddp.check_for_nan_in_grad = True
    cfg.ddp.use_megatron_fsdp = False
    cfg.ddp.grad_reduce_in_fp32 = False
    cfg.ddp.data_parallel_sharding_strategy = "no_shard"
    cfg.ddp.bucket_size = 128 * 1024 * 1024

    # MoE Force Load Balancing
    cfg.model.moe_router_force_load_balancing = False

    return cfg


__all__ = [
    "deepseek_v3_pretrain_1024gpu_h100_bf16_config",
    "deepseek_v3_pretrain_256gpu_h100_bf16_32nodes_config",
]
