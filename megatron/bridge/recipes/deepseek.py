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

"""DeepSeek-V3 (671B) pretraining using MLM config types and MLM's training loop.

The architecture and training settings follow Bridge's DeepSeek-V3 H100 BF16 recipes of the
same names (98c436ee3a9a484643e40cc6814dcd1e531073ef). No Bridge package is required. The
architecture is written out as ``DeepSeekV3Bridge`` converts deepseek-ai/DeepSeek-V3
(revision e815299b0bcbac849fa540c768ef21845365c9eb), and recipe checkpoints use the
conversion bridge's layer spec. These recipes keep DeepSeek-V3's 129280-token architecture
vocabulary. Mock data and a NullTokenizer support from-scratch training without downloading
weights.

Replace cfg.data and cfg.tokenizer together to train on tokenized real data.

Native configs carry no process environment. Bridge launches these recipes with the
variables below; export them before launching. The last three describe HybridEP's 8-GPU
NVLink domains on H100.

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
from megatron.training.config import PretrainConfigContainer
from megatron.training.models.gpt import GPTModelConfig


def deepseek_v3_pretrain_1024gpu_h100_bf16_config() -> PretrainConfigContainer:
    """Return the DeepSeek-V3 mock pretraining recipe for 1024 H100 GPUs (TP2, PP16, EP64)."""
    transformer = MLATransformerConfig(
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
        attention_dropout=0.0,
        hidden_dropout=0.0,
        attention_softmax_in_fp32=False,
        qk_layernorm=True,
        init_method_std=0.006,
        q_lora_rank=1536,
        kv_lora_rank=512,
        qk_head_dim=128,
        qk_pos_emb_head_dim=64,
        v_head_dim=128,
        rope_type="yarn",
        rotary_base=10000,
        rotary_scaling_factor=40,
        original_max_position_embeddings=4096,
        beta_fast=32,
        beta_slow=1,
        mscale=1.0,
        mscale_all_dim=1.0,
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
        mtp_num_layers=1,
        bf16=True,
        params_dtype=torch.bfloat16,
        pipeline_dtype=torch.bfloat16,
        # Bridge's recipe name, with FP8 off. The optimizer copies it, and for any name but
        # "delayed" Megatron Core, not Transformer Engine's Adam, keeps the FP32 main params and
        # gradients, as in Bridge.
        fp8_recipe="tensorwise",
        tensor_model_parallel_size=2,
        sequence_parallel=True,
        pipeline_model_parallel_size=16,
        # The first stage adds the embedding to 4 decoder layers, 14 stages hold 4 decoder
        # layers each, and the last stage holds the 61st decoder layer, MTP and the loss.
        pipeline_model_parallel_layout=(
            [["embedding"] + ["decoder"] * 4]
            + [["decoder"] * 4 for _ in range(14)]
            + [["decoder", "mtp", "loss"]]
        ),
        expert_model_parallel_size=64,
        expert_tensor_parallel_size=1,
        moe_token_dispatcher_type="flex",
        moe_flex_dispatcher_backend="hybridep",
        moe_flex_dispatcher_num_sms=16,
        moe_permute_fusion=True,
        gradient_accumulation_fusion=True,
        bias_activation_fusion=True,
        bias_dropout_fusion=True,
        masked_softmax_fusion=True,
        persist_layer_norm=True,
        cross_entropy_loss_fusion=True,
        cross_entropy_fusion_impl="te",
    )
    cfg = _pretrain_common()
    cfg.model = GPTModelConfig(
        transformer=transformer,
        transformer_layer_spec=partial(
            get_deepseek_decoder_block_spec, use_transformer_engine=True
        ),
        vocab_size=129280,
        make_vocab_size_divisible_by=1280,
        seq_length=4096,
        position_embedding_type="rope",
        rope_scaling_factor=1.0,
        share_embeddings_and_output_weights=False,
    )
    cfg.train.train_iters = 1_000_000
    cfg.train.global_batch_size = 4096
    cfg.train.micro_batch_size = 1
    cfg.train.manual_gc_interval = 5
    cfg.validation.eval_interval = 2000
    cfg.optimizer.weight_decay = 0.033
    cfg.optimizer.params_dtype = torch.bfloat16
    cfg.optimizer.use_precision_aware_optimizer = True
    cfg.optimizer.main_grads_dtype = torch.bfloat16
    cfg.optimizer.exp_avg_dtype = torch.bfloat16
    cfg.optimizer.exp_avg_sq_dtype = torch.bfloat16
    cfg.scheduler.lr_warmup_iters = 2000
    cfg.ddp.use_distributed_optimizer = True
    cfg.ddp.overlap_param_gather = True
    cfg.ddp.grad_reduce_in_fp32 = False
    # Bridge's communication-overlap setup applies this bucket size at runtime when DP > 1.
    cfg.ddp.bucket_size = 128 * 1024 * 1024
    cfg.data.dataloader.num_workers = 8
    cfg.tokenizer.tokenizer_type = "NullTokenizer"
    cfg.tokenizer.vocab_size = 129280
    cfg.checkpoint.save_interval = 2000
    return cfg


def deepseek_v3_pretrain_256gpu_h100_bf16_32nodes_config() -> PretrainConfigContainer:
    """Return the DeepSeek-V3 mock pretraining recipe for 256 H100 GPUs (TP2, PP8, EP32).

    Full activation recompute lets the model fit on 32 nodes.
    """
    transformer = MLATransformerConfig(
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
        attention_dropout=0.0,
        hidden_dropout=0.0,
        attention_softmax_in_fp32=False,
        qk_layernorm=True,
        init_method_std=0.006,
        q_lora_rank=1536,
        kv_lora_rank=512,
        qk_head_dim=128,
        qk_pos_emb_head_dim=64,
        v_head_dim=128,
        rope_type="yarn",
        rotary_base=10000,
        rotary_scaling_factor=40,
        original_max_position_embeddings=4096,
        beta_fast=32,
        beta_slow=1,
        mscale=1.0,
        mscale_all_dim=1.0,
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
        mtp_num_layers=1,
        bf16=True,
        params_dtype=torch.bfloat16,
        pipeline_dtype=torch.bfloat16,
        # Bridge's recipe name, with FP8 off. The optimizer copies it, and for any name but
        # "delayed" Megatron Core, not Transformer Engine's Adam, keeps the FP32 main params and
        # gradients, as in Bridge.
        fp8_recipe="tensorwise",
        tensor_model_parallel_size=2,
        sequence_parallel=True,
        pipeline_model_parallel_size=8,
        # The first stage adds the embedding to 8 decoder layers, 6 stages hold 8 decoder
        # layers each, and the last stage holds the last 5 decoder layers, MTP and the loss.
        pipeline_model_parallel_layout=(
            [["embedding"] + ["decoder"] * 8]
            + [["decoder"] * 8 for _ in range(6)]
            + [["decoder"] * 5 + ["mtp", "loss"]]
        ),
        expert_model_parallel_size=32,
        expert_tensor_parallel_size=1,
        moe_token_dispatcher_type="flex",
        moe_flex_dispatcher_backend="hybridep",
        moe_flex_dispatcher_num_sms=16,
        recompute_granularity="full",
        recompute_method="uniform",
        recompute_num_layers=1,
        moe_permute_fusion=True,
        gradient_accumulation_fusion=True,
        bias_activation_fusion=True,
        bias_dropout_fusion=True,
        masked_softmax_fusion=True,
        persist_layer_norm=True,
        cross_entropy_loss_fusion=True,
        cross_entropy_fusion_impl="te",
    )
    cfg = _pretrain_common()
    cfg.model = GPTModelConfig(
        transformer=transformer,
        transformer_layer_spec=partial(
            get_deepseek_decoder_block_spec, use_transformer_engine=True
        ),
        vocab_size=129280,
        make_vocab_size_divisible_by=1280,
        seq_length=4096,
        position_embedding_type="rope",
        rope_scaling_factor=1.0,
        share_embeddings_and_output_weights=False,
    )
    cfg.train.train_iters = 1_000_000
    cfg.train.global_batch_size = 4096
    cfg.train.micro_batch_size = 1
    cfg.train.manual_gc_interval = 5
    cfg.validation.eval_interval = 2000
    cfg.optimizer.weight_decay = 0.033
    cfg.optimizer.params_dtype = torch.bfloat16
    cfg.optimizer.use_precision_aware_optimizer = True
    cfg.optimizer.main_grads_dtype = torch.bfloat16
    cfg.optimizer.exp_avg_dtype = torch.bfloat16
    cfg.optimizer.exp_avg_sq_dtype = torch.bfloat16
    cfg.scheduler.lr_warmup_iters = 2000
    cfg.ddp.use_distributed_optimizer = True
    cfg.ddp.overlap_param_gather = True
    cfg.ddp.grad_reduce_in_fp32 = False
    # Bridge's communication-overlap setup applies this bucket size at runtime when DP > 1.
    cfg.ddp.bucket_size = 128 * 1024 * 1024
    cfg.data.dataloader.num_workers = 8
    cfg.tokenizer.tokenizer_type = "NullTokenizer"
    cfg.tokenizer.vocab_size = 129280
    cfg.checkpoint.save_interval = 2000
    return cfg


__all__ = [
    "deepseek_v3_pretrain_1024gpu_h100_bf16_config",
    "deepseek_v3_pretrain_256gpu_h100_bf16_32nodes_config",
]
