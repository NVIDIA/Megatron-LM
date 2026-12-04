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
# https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/98c436ee3a9a484643e40cc6814dcd1e531073ef/src/megatron/bridge/recipes/gpt_oss/h100/gpt_oss.py

"""GPT-OSS pretraining recipes using MLM config types and MLM's training loop.

Each recipe follows the Megatron Bridge H100 recipe of the same name. The
architecture is written out as ``GPTOSSBridge`` converts openai/gpt-oss-20b and
openai/gpt-oss-120b, so building a recipe downloads nothing: grouped-query
attention with learnable softmax sinks, a 128-token sliding window on every
other layer, YaRN RoPE, and four routed experts per token with a clamped GLU.

Mock data and a NullTokenizer with GPT-OSS's 201088-token vocabulary support
from-scratch training. Replace cfg.data and cfg.tokenizer together to train on
tokenized real data.

Native configs carry no process environment. Bridge launches every recipe here
with the variables below; export them before launching.

    NCCL_GRAPH_REGISTER=0 NCCL_NVLS_ENABLE=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    TORCH_NCCL_AVOID_RECORD_STREAMS=1 TORCH_NCCL_HIGH_PRIORITY=1
"""

import torch

from megatron.bridge.models.transformer_config import TransformerConfig
from megatron.bridge.recipes.common import _pretrain_common
from megatron.core.fusions.fused_bias_geglu import quick_gelu
from megatron.core.transformer.enums import AttnBackend
from megatron.training.config import PretrainConfigContainer
from megatron.training.models.gpt import GPTModelConfig


def gpt_oss_20b_pretrain_16gpu_h100_bf16_config() -> PretrainConfigContainer:
    """Return a pre-training config for GPT-OSS 20B variant.

    Recommended parallelism: TP=2, PP=4, EP=4
    """
    cfg = _pretrain_common()

    # Model config: GPT-OSS 20B as GPTOSSBridge converts openai/gpt-oss-20b
    # (revision 6cee5e81ee83917806bbde320786a8fb61efebee).
    cfg.model = GPTModelConfig(
        transformer=TransformerConfig(
            num_layers=24,
            hidden_size=2880,
            ffn_hidden_size=2880,
            num_attention_heads=64,
            num_query_groups=8,
            kv_channels=64,
            normalization="RMSNorm",
            layernorm_epsilon=1e-5,
            init_method_std=0.02,
            add_bias_linear=True,
            add_qkv_bias=True,
            hidden_dropout=0.0,
            attention_dropout=0.0,
            attention_softmax_in_fp32=False,
            # Attention sinks, and a 128-token sliding window on every other layer
            softmax_type="learnable",
            window_size=(127, 0),
            window_attn_skip_freq=2,
            # YaRN RoPE of the released checkpoints
            yarn_rotary_scaling_factor=32.0,
            yarn_original_max_position_embeddings=4096,
            yarn_beta_fast=32.0,
            yarn_beta_slow=1.0,
            yarn_correction_range_round_to_int=False,
            # Gated quick-GELU experts with clamped inputs (Hugging Face swiglu_limit 7.0)
            gated_linear_unit=True,
            activation_func=quick_gelu,
            activation_func_clamp_value=7.0,
            glu_linear_offset=1.0,
            # Mixture of experts: every layer routes each token to 4 of 32 experts
            num_moe_experts=32,
            moe_ffn_hidden_size=2880,
            moe_router_topk=4,
            moe_router_pre_softmax=False,
            moe_router_load_balancing_type="none",
            # Hugging Face router_aux_loss_coef; unused without a load-balancing loss
            moe_aux_loss_coeff=0.9,
            # Fusions
            gradient_accumulation_fusion=True,
            bias_activation_fusion=True,
            bias_dropout_fusion=False,
            masked_softmax_fusion=True,
        ),
        vocab_size=201088,
        position_embedding_type="yarn",
        rotary_base=150000,
        share_embeddings_and_output_weights=False,
    )

    # Tokenizer - uses NullTokenizer with model vocab_size
    cfg.tokenizer.tokenizer_type = "NullTokenizer"
    cfg.tokenizer.tokenizer_model = None
    cfg.tokenizer.vocab_size = cfg.model.vocab_size

    # Dataset config - mock data by default. To train on tokenized data, set the blend to
    # paths and optional weights, e.g. (["path/to/data1", "path/to/data2"], [0.2, 0.8]).
    cfg.data.dataset.blend = None
    cfg.data.dataset.sequence_length = 4096
    cfg.data.dataloader.num_workers = 8

    # Parallelism settings
    cfg.model.tensor_model_parallel_size = 2
    cfg.model.pipeline_model_parallel_size = 4
    cfg.model.pipeline_model_parallel_layout = None
    cfg.model.pipeline_dtype = torch.bfloat16
    cfg.model.virtual_pipeline_model_parallel_size = None
    cfg.model.context_parallel_size = 1
    cfg.model.expert_model_parallel_size = 4
    cfg.model.expert_tensor_parallel_size = 1
    cfg.model.sequence_parallel = True
    cfg.model.seq_length = 4096

    # When CP>1 is used (e.g. via CLI override), a2a is required for TE attention backends with
    # learnable softmax.
    cfg.model.cp_comm_type = "a2a"

    # Pipeline split settings
    cfg.model.account_for_embedding_in_pipeline_split = False
    cfg.model.account_for_loss_in_pipeline_split = False
    # Free each stage's sent activations, as Bridge's GPT provider and MLM's CLI training do.
    cfg.model.deallocate_pipeline_outputs = True

    # When CP>1 (e.g. via CLI override), per-token loss avoids issues on CP ranks; harmless
    # when CP=1.
    cfg.model.calculate_per_token_loss = True

    # MoE Token Dispatcher settings
    cfg.model.moe_token_dispatcher_type = "alltoall"
    cfg.model.moe_flex_dispatcher_backend = (
        "deepep"  # Used only with moe_token_dispatcher_type="flex"
    )
    cfg.model.moe_flex_dispatcher_num_sms = 16

    # Training config
    cfg.train.train_iters = 1000000
    cfg.train.global_batch_size = 512
    cfg.train.micro_batch_size = 1
    cfg.validation.eval_interval = 2000
    cfg.train.manual_gc = True
    cfg.train.manual_gc_interval = 100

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
    cfg.model.cross_entropy_fusion_impl = "native"

    # Memory saving (recompute & offloading)
    cfg.model.recompute_granularity = None
    cfg.model.recompute_modules = None
    cfg.model.fine_grained_activation_offloading = False
    cfg.model.offload_modules = None

    # Mixed precision - BF16 parameters and pipeline communication, FP32 gradient reduction.
    # Native configs keep precision on the model; the optimizer copies it during finalization.
    cfg.model.bf16 = True
    cfg.model.params_dtype = torch.bfloat16
    cfg.model.moe_router_padding_for_quantization = False  # Pad router for FP8 alignment

    # Optimizer precision settings
    cfg.optimizer.use_precision_aware_optimizer = False
    cfg.optimizer.main_grads_dtype = torch.float32
    cfg.optimizer.main_params_dtype = torch.float32
    cfg.optimizer.exp_avg_dtype = torch.float32
    cfg.optimizer.exp_avg_sq_dtype = torch.float32
    # The scheduler applies this constant weight decay every step (Bridge's scheduler value).
    cfg.optimizer.weight_decay = 0.033

    # Communication overlap
    cfg.model.tp_comm_overlap = False
    cfg.model.delay_wgrad_compute = False
    cfg.model.overlap_moe_expert_parallel_comm = False
    cfg.model.moe_shared_expert_overlap = False  # GPT-OSS default

    # Checkpoint config
    # cfg.checkpoint.save = "path/to/save"
    # cfg.checkpoint.load = "path/to/load"

    # DDP config. The distributed optimizer and parameter-gather overlap are optimizer
    # settings; finalization copies them to DDP.
    cfg.optimizer.use_distributed_optimizer = True
    cfg.optimizer.overlap_param_gather = True
    cfg.ddp.overlap_grad_reduce = True
    cfg.ddp.check_for_nan_in_grad = True
    cfg.ddp.use_megatron_fsdp = False
    cfg.ddp.grad_reduce_in_fp32 = True
    cfg.ddp.average_in_collective = False  # Must be False when calculate_per_token_loss=True
    cfg.ddp.data_parallel_sharding_strategy = "no_shard"

    # MoE Force Load Balancing
    cfg.model.moe_router_force_load_balancing = False

    return cfg


def gpt_oss_120b_pretrain_64gpu_h100_bf16_config() -> PretrainConfigContainer:
    """Return a pre-training config for GPT-OSS 120B variant.

    Recommended parallelism: TP=2, PP=4, EP=16
    """
    cfg = _pretrain_common()

    # Model config: GPT-OSS 120B as GPTOSSBridge converts openai/gpt-oss-120b
    # (revision b5c939de8f754692c1647ca79fbf85e8c1e70f8a).
    cfg.model = GPTModelConfig(
        transformer=TransformerConfig(
            num_layers=36,
            hidden_size=2880,
            ffn_hidden_size=2880,
            num_attention_heads=64,
            num_query_groups=8,
            kv_channels=64,
            normalization="RMSNorm",
            layernorm_epsilon=1e-5,
            init_method_std=0.02,
            add_bias_linear=True,
            add_qkv_bias=True,
            hidden_dropout=0.0,
            attention_dropout=0.0,
            attention_softmax_in_fp32=False,
            # Attention sinks, and a 128-token sliding window on every other layer
            softmax_type="learnable",
            window_size=(127, 0),
            window_attn_skip_freq=2,
            # YaRN RoPE of the released checkpoints
            yarn_rotary_scaling_factor=32.0,
            yarn_original_max_position_embeddings=4096,
            yarn_beta_fast=32.0,
            yarn_beta_slow=1.0,
            yarn_correction_range_round_to_int=False,
            # Gated quick-GELU experts with clamped inputs (Hugging Face swiglu_limit 7.0)
            gated_linear_unit=True,
            activation_func=quick_gelu,
            activation_func_clamp_value=7.0,
            glu_linear_offset=1.0,
            # Mixture of experts: every layer routes each token to 4 of 128 experts
            num_moe_experts=128,
            moe_ffn_hidden_size=2880,
            moe_router_topk=4,
            moe_router_pre_softmax=False,
            moe_router_load_balancing_type="none",
            # Hugging Face router_aux_loss_coef; unused without a load-balancing loss
            moe_aux_loss_coeff=0.9,
            # Fusions
            gradient_accumulation_fusion=True,
            bias_activation_fusion=True,
            bias_dropout_fusion=False,
            masked_softmax_fusion=True,
        ),
        vocab_size=201088,
        position_embedding_type="yarn",
        rotary_base=150000,
        share_embeddings_and_output_weights=False,
    )

    # Tokenizer - uses NullTokenizer with model vocab_size
    cfg.tokenizer.tokenizer_type = "NullTokenizer"
    cfg.tokenizer.tokenizer_model = None
    cfg.tokenizer.vocab_size = cfg.model.vocab_size

    # Dataset config - mock data by default. To train on tokenized data, set the blend to
    # paths and optional weights, e.g. (["path/to/data1", "path/to/data2"], [0.2, 0.8]).
    cfg.data.dataset.blend = None
    cfg.data.dataset.sequence_length = 4096
    cfg.data.dataloader.num_workers = 8

    # Parallelism settings (MoE-specific)
    cfg.model.tensor_model_parallel_size = 2
    cfg.model.pipeline_model_parallel_size = 4
    cfg.model.pipeline_model_parallel_layout = None
    cfg.model.pipeline_dtype = torch.bfloat16
    cfg.model.virtual_pipeline_model_parallel_size = None
    cfg.model.context_parallel_size = 1
    cfg.model.expert_model_parallel_size = 16  # Larger EP for 120B
    cfg.model.expert_tensor_parallel_size = 1
    cfg.model.sequence_parallel = True
    cfg.model.seq_length = 4096

    # When CP>1 is used (e.g. via CLI override), a2a is required for TE attention backends with
    # learnable softmax.
    cfg.model.cp_comm_type = "a2a"

    # Pipeline split settings
    cfg.model.account_for_embedding_in_pipeline_split = False
    cfg.model.account_for_loss_in_pipeline_split = False
    # Free each stage's sent activations, as Bridge's GPT provider and MLM's CLI training do.
    cfg.model.deallocate_pipeline_outputs = True
    # When CP>1 (e.g. via CLI override), per-token loss avoids issues on CP ranks; harmless
    # when CP=1.
    cfg.model.calculate_per_token_loss = True

    # MoE Token Dispatcher settings
    cfg.model.moe_token_dispatcher_type = "alltoall"
    cfg.model.moe_flex_dispatcher_backend = (
        "deepep"  # Used only with moe_token_dispatcher_type="flex"
    )
    cfg.model.moe_flex_dispatcher_num_sms = 16

    # Training config
    cfg.train.train_iters = 1000000
    cfg.train.global_batch_size = 512
    cfg.train.micro_batch_size = 1
    cfg.validation.eval_interval = 2000
    cfg.train.manual_gc = True
    cfg.train.manual_gc_interval = 100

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
    cfg.model.cross_entropy_fusion_impl = "native"  # GPT-OSS uses native

    # Memory saving
    cfg.model.recompute_granularity = None
    cfg.model.recompute_modules = None
    cfg.model.fine_grained_activation_offloading = False
    cfg.model.offload_modules = None

    # Mixed precision - BF16 parameters and pipeline communication, FP32 gradient reduction.
    # Native configs keep precision on the model; the optimizer copies it during finalization.
    cfg.model.bf16 = True
    cfg.model.params_dtype = torch.bfloat16
    cfg.model.moe_router_padding_for_quantization = False

    # Optimizer precision settings
    cfg.optimizer.use_precision_aware_optimizer = False
    cfg.optimizer.main_grads_dtype = torch.float32
    cfg.optimizer.main_params_dtype = torch.float32
    cfg.optimizer.exp_avg_dtype = torch.float32
    cfg.optimizer.exp_avg_sq_dtype = torch.float32
    # The scheduler applies this constant weight decay every step (Bridge's scheduler value).
    cfg.optimizer.weight_decay = 0.033

    # Communication overlap
    cfg.model.tp_comm_overlap = False
    cfg.model.delay_wgrad_compute = False
    cfg.model.overlap_moe_expert_parallel_comm = False
    cfg.model.moe_shared_expert_overlap = False

    # DDP config. The distributed optimizer and parameter-gather overlap are optimizer
    # settings; finalization copies them to DDP.
    cfg.optimizer.use_distributed_optimizer = True
    cfg.optimizer.overlap_param_gather = True
    cfg.ddp.overlap_grad_reduce = True
    cfg.ddp.check_for_nan_in_grad = True
    cfg.ddp.use_megatron_fsdp = False
    cfg.ddp.grad_reduce_in_fp32 = True
    cfg.ddp.average_in_collective = False  # Must be False when calculate_per_token_loss=True
    cfg.ddp.data_parallel_sharding_strategy = "no_shard"

    # MoE Force Load Balancing
    cfg.model.moe_router_force_load_balancing = False

    return cfg


def gpt_oss_20b_pretrain_16gpu_h100_fp8cs_config() -> PretrainConfigContainer:
    """Return a pre-training config for GPT-OSS 20B with Hopper FP8 current scaling."""
    cfg = gpt_oss_20b_pretrain_16gpu_h100_bf16_config()

    # Mixed precision - BF16 with FP8 per-tensor current scaling, as Bridge's
    # "bf16_with_fp8_current_scaling_mixed": the first and last layers stay in BF16, and
    # parameters are gathered in FP8 (finalization copies ddp.fp8_param_gather to the model).
    cfg.model.fp8 = "hybrid"
    cfg.model.fp8_recipe = "tensorwise"
    cfg.model.first_last_layers_bf16 = True
    cfg.model.num_layers_at_start_in_bf16 = 1
    cfg.model.num_layers_at_end_in_bf16 = 1
    cfg.ddp.fp8_param_gather = True
    cfg.model.moe_router_padding_for_quantization = True

    return cfg
