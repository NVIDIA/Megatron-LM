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

Each recipe follows the Bridge H100 GPT-OSS recipe of the same name
(98c436ee3a9a484643e40cc6814dcd1e531073ef). No Bridge package is required. The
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
from megatron.training.config import PretrainConfigContainer
from megatron.training.models.gpt import GPTModelConfig


def gpt_oss_20b_pretrain_16gpu_h100_bf16_config() -> PretrainConfigContainer:
    """Return a pre-training config for GPT-OSS 20B variant.

    Recommended parallelism: TP=2, PP=4, EP=4
    """
    # GPT-OSS 20B as GPTOSSBridge converts openai/gpt-oss-20b
    # (revision 6cee5e81ee83917806bbde320786a8fb61efebee).
    transformer = TransformerConfig(
        num_layers=24,
        hidden_size=2880,
        ffn_hidden_size=2880,
        num_attention_heads=64,
        num_query_groups=8,
        kv_channels=64,
        normalization="RMSNorm",
        layernorm_epsilon=1e-5,
        add_bias_linear=True,
        add_qkv_bias=True,
        attention_dropout=0.0,
        hidden_dropout=0.0,
        softmax_type="learnable",
        window_size=(127, 0),
        window_attn_skip_freq=2,
        yarn_rotary_scaling_factor=32.0,
        yarn_original_max_position_embeddings=4096,
        yarn_beta_fast=32.0,
        yarn_beta_slow=1.0,
        yarn_correction_range_round_to_int=False,
        # Gated quick-GELU experts with clamped inputs (Hugging Face swiglu_limit 7.0).
        activation_func=quick_gelu,
        gated_linear_unit=True,
        activation_func_clamp_value=7.0,
        glu_linear_offset=1.0,
        num_moe_experts=32,
        moe_ffn_hidden_size=2880,
        moe_router_topk=4,
        moe_router_load_balancing_type="none",
        # Hugging Face router_aux_loss_coef; unused without a load-balancing loss.
        moe_aux_loss_coeff=0.9,
        bf16=True,
        params_dtype=torch.bfloat16,
        pipeline_dtype=torch.bfloat16,
        tensor_model_parallel_size=2,
        pipeline_model_parallel_size=4,
        expert_model_parallel_size=4,
        expert_tensor_parallel_size=1,
        sequence_parallel=True,
        # Free each stage's sent activations, as Bridge's GPT provider and MLM's CLI training do.
        deallocate_pipeline_outputs=True,
        # Keep context-parallel overrides working: per-token loss across CP ranks, and all-to-all
        # CP communication, which TE attention needs with learnable softmax.
        calculate_per_token_loss=True,
        cp_comm_type="a2a",
        attention_softmax_in_fp32=False,
        gradient_accumulation_fusion=True,
        bias_activation_fusion=True,
        masked_softmax_fusion=True,
        cross_entropy_loss_fusion=True,
        moe_permute_fusion=True,
        moe_flex_dispatcher_num_sms=16,
    )
    cfg = _pretrain_common()
    cfg.model = GPTModelConfig(
        transformer=transformer,
        vocab_size=201088,
        seq_length=4096,
        position_embedding_type="yarn",
        rotary_base=150000,
        share_embeddings_and_output_weights=False,
    )
    cfg.train.train_iters = 1000000
    cfg.train.global_batch_size = 512
    cfg.train.micro_batch_size = 1
    cfg.validation.eval_interval = 2000
    # Bridge's scheduler applies this constant weight decay every step.
    cfg.optimizer.weight_decay = 0.033
    cfg.scheduler.lr_warmup_iters = 2000
    # Must be False with calculate_per_token_loss.
    cfg.ddp.average_in_collective = False
    cfg.data.dataset.sequence_length = 4096
    cfg.data.dataloader.num_workers = 8
    cfg.tokenizer.tokenizer_type = "NullTokenizer"
    cfg.tokenizer.vocab_size = 201088
    return cfg


def gpt_oss_120b_pretrain_64gpu_h100_bf16_config() -> PretrainConfigContainer:
    """Return a pre-training config for GPT-OSS 120B variant.

    Recommended parallelism: TP=2, PP=4, EP=16
    """
    # GPT-OSS 120B as GPTOSSBridge converts openai/gpt-oss-120b
    # (revision b5c939de8f754692c1647ca79fbf85e8c1e70f8a).
    transformer = TransformerConfig(
        num_layers=36,
        hidden_size=2880,
        ffn_hidden_size=2880,
        num_attention_heads=64,
        num_query_groups=8,
        kv_channels=64,
        normalization="RMSNorm",
        layernorm_epsilon=1e-5,
        add_bias_linear=True,
        add_qkv_bias=True,
        attention_dropout=0.0,
        hidden_dropout=0.0,
        softmax_type="learnable",
        window_size=(127, 0),
        window_attn_skip_freq=2,
        yarn_rotary_scaling_factor=32.0,
        yarn_original_max_position_embeddings=4096,
        yarn_beta_fast=32.0,
        yarn_beta_slow=1.0,
        yarn_correction_range_round_to_int=False,
        # Gated quick-GELU experts with clamped inputs (Hugging Face swiglu_limit 7.0).
        activation_func=quick_gelu,
        gated_linear_unit=True,
        activation_func_clamp_value=7.0,
        glu_linear_offset=1.0,
        num_moe_experts=128,
        moe_ffn_hidden_size=2880,
        moe_router_topk=4,
        moe_router_load_balancing_type="none",
        # Hugging Face router_aux_loss_coef; unused without a load-balancing loss.
        moe_aux_loss_coeff=0.9,
        bf16=True,
        params_dtype=torch.bfloat16,
        pipeline_dtype=torch.bfloat16,
        tensor_model_parallel_size=2,
        pipeline_model_parallel_size=4,
        expert_model_parallel_size=16,
        expert_tensor_parallel_size=1,
        sequence_parallel=True,
        # Free each stage's sent activations, as Bridge's GPT provider and MLM's CLI training do.
        deallocate_pipeline_outputs=True,
        # Keep context-parallel overrides working: per-token loss across CP ranks, and all-to-all
        # CP communication, which TE attention needs with learnable softmax.
        calculate_per_token_loss=True,
        cp_comm_type="a2a",
        attention_softmax_in_fp32=False,
        gradient_accumulation_fusion=True,
        bias_activation_fusion=True,
        masked_softmax_fusion=True,
        cross_entropy_loss_fusion=True,
        moe_permute_fusion=True,
        moe_flex_dispatcher_num_sms=16,
    )
    cfg = _pretrain_common()
    cfg.model = GPTModelConfig(
        transformer=transformer,
        vocab_size=201088,
        seq_length=4096,
        position_embedding_type="yarn",
        rotary_base=150000,
        share_embeddings_and_output_weights=False,
    )
    cfg.train.train_iters = 1000000
    cfg.train.global_batch_size = 512
    cfg.train.micro_batch_size = 1
    cfg.validation.eval_interval = 2000
    # Bridge's scheduler applies this constant weight decay every step.
    cfg.optimizer.weight_decay = 0.033
    cfg.scheduler.lr_warmup_iters = 2000
    # Must be False with calculate_per_token_loss.
    cfg.ddp.average_in_collective = False
    cfg.data.dataset.sequence_length = 4096
    cfg.data.dataloader.num_workers = 8
    cfg.tokenizer.tokenizer_type = "NullTokenizer"
    cfg.tokenizer.vocab_size = 201088
    return cfg


def gpt_oss_20b_pretrain_16gpu_h100_fp8cs_config() -> PretrainConfigContainer:
    """Return a pre-training config for GPT-OSS 20B with Hopper FP8 current scaling."""
    cfg = gpt_oss_20b_pretrain_16gpu_h100_bf16_config()
    # Bridge's bf16_with_fp8_current_scaling_mixed: FP8 per-tensor current scaling with the first
    # and last layers in BF16, and parameters gathered in FP8.
    cfg.model.fp8 = "hybrid"
    cfg.model.fp8_recipe = "tensorwise"
    cfg.model.first_last_layers_bf16 = True
    cfg.model.moe_router_padding_for_quantization = True
    cfg.ddp.fp8_param_gather = True
    return cfg
