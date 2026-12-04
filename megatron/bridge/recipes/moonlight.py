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
# https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/98c436ee3a9a484643e40cc6814dcd1e531073ef/src/megatron/bridge/recipes/moonlight/h100/moonlight_16b.py

"""Moonlight-16B-A3B pretraining using MLM config types and MLM's training loop.

The architecture and training settings follow Bridge's Moonlight-16B H100 BF16 pretraining
recipes of the same names (98c436ee3a9a484643e40cc6814dcd1e531073ef). No Bridge package is
required. Moonlight uses the DeepSeek-V3 architecture without a query LoRA. It is written out
as ``DeepSeekV3Bridge`` converts moonshotai/Moonlight-16B-A3B (revision
476b36a473d4467f94469414bef6cee75c9c8172), and recipe checkpoints use the conversion bridge's
layer spec, which has no query norm, as in the Hugging Face model. These recipes keep
Moonlight's 163840-token vocabulary. Mock data and a NullTokenizer support from-scratch
training without downloading weights.

Replace cfg.data and cfg.tokenizer together to train on tokenized real data.

Native configs carry no process environment. Bridge launches every recipe here with the
variables below; export them before launching. The 16-GPU recipes need more, listed in their
docstrings.

    NCCL_GRAPH_REGISTER=0 NCCL_NVLS_ENABLE=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    TORCH_NCCL_AVOID_RECORD_STREAMS=1 TORCH_NCCL_HIGH_PRIORITY=1
"""

from functools import partial

import torch
import torch.nn.functional as F

from megatron.bridge.models.deepseek.attention import get_deepseek_decoder_block_spec
from megatron.bridge.models.transformer_config import MLATransformerConfig
from megatron.bridge.recipes.common import _pretrain_common
from megatron.training.config import PretrainConfigContainer
from megatron.training.models.gpt import GPTModelConfig


def moonlight_16b_pretrain_8gpu_h100_bf16_config() -> PretrainConfigContainer:
    """Return the Moonlight-16B-A3B mock pretraining recipe for 8 H100 GPUs (TP2, EP8)."""
    transformer = MLATransformerConfig(
        num_layers=27,
        hidden_size=2048,
        ffn_hidden_size=11264,
        num_attention_heads=16,
        num_query_groups=16,
        kv_channels=64,
        normalization="RMSNorm",
        layernorm_epsilon=1e-5,
        activation_func=F.silu,
        gated_linear_unit=True,
        add_bias_linear=False,
        attention_dropout=0.0,
        hidden_dropout=0.0,
        attention_softmax_in_fp32=False,
        qk_layernorm=True,
        q_lora_rank=None,
        kv_lora_rank=512,
        qk_head_dim=128,
        qk_pos_emb_head_dim=64,
        v_head_dim=128,
        # Plain RoPE, applied inside MLA attention as YaRN with a scaling factor of 1.
        rope_type="yarn",
        rotary_base=50000.0,
        rotary_scaling_factor=1.0,
        original_max_position_embeddings=4096,
        beta_fast=32,
        beta_slow=1,
        mscale=1.0,
        mscale_all_dim=1.0,
        num_moe_experts=64,
        moe_ffn_hidden_size=1408,
        moe_shared_expert_intermediate_size=2816,
        moe_layer_freq=[0] * 1 + [1] * 26,
        moe_router_topk=6,
        moe_router_num_groups=1,
        moe_router_group_topk=1,
        moe_router_topk_scaling_factor=2.446,
        moe_router_score_function="sigmoid",
        moe_router_pre_softmax=True,
        moe_router_enable_expert_bias=True,
        moe_router_dtype="fp32",
        moe_router_load_balancing_type="seq_aux_loss",
        moe_aux_loss_coeff=0.001,
        bf16=True,
        params_dtype=torch.bfloat16,
        pipeline_dtype=torch.bfloat16,
        # Bridge's recipe name, with FP8 off. The optimizer copies it, and for any name but
        # "delayed" Megatron Core, not Transformer Engine's Adam, keeps the FP32 main params and
        # gradients, as in Bridge.
        fp8_recipe="tensorwise",
        tensor_model_parallel_size=2,
        sequence_parallel=True,
        expert_model_parallel_size=8,
        expert_tensor_parallel_size=1,
        moe_shared_expert_overlap=True,
        recompute_granularity="selective",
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
        vocab_size=163840,
        make_vocab_size_divisible_by=1280,
        seq_length=4096,
        position_embedding_type="rope",
        # GPTModelConfig also declares rotary_base and copies its value into the MLA config,
        # whose value attention reads, so it must carry the model's value as well.
        rotary_base=50000.0,
        rope_scaling_factor=1.0,
        share_embeddings_and_output_weights=False,
    )
    cfg.train.train_iters = 500_000
    cfg.train.global_batch_size = 2048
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
    # Bridge fixes the decay horizon when it builds the recipe, so overriding train_iters keeps it.
    cfg.scheduler.lr_decay_iters = 500_000
    cfg.ddp.use_distributed_optimizer = True
    cfg.ddp.overlap_param_gather = True
    cfg.ddp.grad_reduce_in_fp32 = False
    # Bridge's communication-overlap setup applies this bucket size at runtime when DP > 1.
    cfg.ddp.bucket_size = 128 * 1024 * 1024
    cfg.data.dataset.split = "99990,8,2"
    cfg.data.dataloader.num_workers = 8
    cfg.tokenizer.tokenizer_type = "NullTokenizer"
    cfg.tokenizer.vocab_size = 163840
    cfg.checkpoint.save_interval = 2000
    return cfg


def moonlight_16b_pretrain_16gpu_h100_bf16_config() -> PretrainConfigContainer:
    """Return the bounded 100-step Moonlight-16B-A3B recipe for 16 H100 GPUs (TP1, EP8).

    GBS 1024 at MBS 2 with HybridEP flex dispatch and expert-parallel overlap. Each
    expert-parallel group stays inside one 8-GPU NVLink domain, so the two expert-data replicas
    dispatch no tokens across nodes.

    Besides the module's launch environment, Bridge also exports
    CUDA_DEVICE_MAX_CONNECTIONS=32 (expert-parallel overlap needs more than one),
    NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN=8, NUM_OF_TOKENS_PER_CHUNK_COMBINE_API=128,
    NVLINK_DOMAIN_SIZE=8, NVTE_FWD_LAYERNORM_SM_MARGIN=20, NVTE_BWD_LAYERNORM_SM_MARGIN=20
    and USE_MNNVL=0.
    """
    cfg = moonlight_16b_pretrain_8gpu_h100_bf16_config()
    cfg.model.tensor_model_parallel_size = 1
    cfg.model.sequence_parallel = False
    cfg.model.recompute_granularity = None
    cfg.model.moe_router_fusion = True
    cfg.model.moe_token_dispatcher_type = "flex"
    cfg.model.moe_flex_dispatcher_backend = "hybridep"
    cfg.model.moe_flex_dispatcher_num_sms = 32
    cfg.model.moe_shared_expert_overlap = False
    cfg.model.high_priority_a2a_comm_stream = True
    cfg.model.overlap_moe_expert_parallel_comm = True
    cfg.model.delay_wgrad_compute = True
    # DDP must know too: it then reduces the delayed weight gradients from backward_dw().
    cfg.ddp.delay_wgrad_compute = True
    cfg.train.train_iters = 100
    cfg.train.global_batch_size = 1024
    cfg.train.micro_batch_size = 2
    cfg.scheduler.lr_warmup_iters = 40
    cfg.scheduler.lr_decay_iters = 100
    cfg.checkpoint.save_interval = 50
    cfg.checkpoint.load = None
    return cfg


def moonlight_16b_pretrain_16gpu_h100_bf16_deterministic_config() -> PretrainConfigContainer:
    """Return the 16-GPU Moonlight-16B-A3B recipe with the settings bit-exact runs need.

    When ``deterministic_mode`` is set, MLM itself exports the deterministic NCCL, cuBLAS and
    Transformer Engine defaults (``megatron.training.determinism``) before the first kernel runs.
    """
    cfg = moonlight_16b_pretrain_16gpu_h100_bf16_config()
    cfg.model.deterministic_mode = True
    cfg.model.cross_entropy_loss_fusion = False
    # Only the MoE aux-loss fusion is non-deterministic; fused TopK routing stays on.
    cfg.model.moe_router_aux_loss_fusion = False
    return cfg


__all__ = [
    "moonlight_16b_pretrain_8gpu_h100_bf16_config",
    "moonlight_16b_pretrain_16gpu_h100_bf16_config",
    "moonlight_16b_pretrain_16gpu_h100_bf16_deterministic_config",
]
