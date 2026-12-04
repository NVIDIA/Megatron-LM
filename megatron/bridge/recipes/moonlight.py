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

"""Moonlight-16B-A3B pretraining recipes using MLM config types and MLM's training loop.

Each recipe follows the Megatron Bridge H100 recipe of the same name. Moonlight
uses the DeepSeek-V3 architecture without a query LoRA. Its architecture is
written out as ``DeepSeekV3Bridge`` converts moonshotai/Moonlight-16B-A3B, so
building a recipe downloads nothing, and recipe checkpoints use the same layer
spec as converted checkpoints: there is no query norm, as in the Hugging Face
model.

Mock data and a NullTokenizer with Moonlight's 163840-token vocabulary support
from-scratch training. Replace cfg.data and cfg.tokenizer together to train on
tokenized real data.

Native configs carry no process environment. Bridge launches every recipe here
with the variables below; export them before launching. The 16-GPU recipes need
more, listed in their docstrings.

    NCCL_GRAPH_REGISTER=0 NCCL_NVLS_ENABLE=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    TORCH_NCCL_AVOID_RECORD_STREAMS=1 TORCH_NCCL_HIGH_PRIORITY=1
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


def moonlight_16b_pretrain_8gpu_h100_bf16_config() -> PretrainConfigContainer:
    """Return a pre-training config for Moonlight-16B.

    Recommended parallelism: TP=2, PP=1, EP=8
    Uses precision-aware optimizer with bf16 gradients/moments.
    """
    cfg = _pretrain_common()

    # Model config: Moonlight as DeepSeekV3Bridge converts moonshotai/Moonlight-16B-A3B
    # (revision 476b36a473d4467f94469414bef6cee75c9c8172).
    cfg.model = GPTModelConfig(
        transformer=MLATransformerConfig(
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
            hidden_dropout=0.0,
            attention_dropout=0.0,
            attention_softmax_in_fp32=False,
            qk_layernorm=True,
            # Multi-latent attention without a query LoRA
            q_lora_rank=None,
            kv_lora_rank=512,
            qk_head_dim=128,
            qk_pos_emb_head_dim=64,
            v_head_dim=128,
            # Plain RoPE, applied inside MLA attention as YaRN with a scaling factor of 1
            rope_type="yarn",
            rotary_base=50000.0,
            rotary_scaling_factor=1.0,
            original_max_position_embeddings=4096,
            beta_fast=32,
            beta_slow=1,
            mscale=1.0,
            mscale_all_dim=1.0,
            # Mixture of experts: the first layer is dense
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
        vocab_size=163840,
        make_vocab_size_divisible_by=1280,
        position_embedding_type="rope",
        rope_scaling_factor=1.0,
        share_embeddings_and_output_weights=False,
        # GPTModelConfig also declares rotary_base and copies its value into the MLA config,
        # whose value attention reads, so it must carry the model's value as well.
        rotary_base=50000.0,
    )

    # Tokenizer - uses NullTokenizer with model vocab_size
    cfg.tokenizer.tokenizer_type = "NullTokenizer"
    cfg.tokenizer.tokenizer_model = None
    cfg.tokenizer.vocab_size = cfg.model.vocab_size

    # Dataset config - mock data by default. To train on tokenized data, set the blend to
    # paths and optional weights, e.g. (["path/to/data1", "path/to/data2"], [0.2, 0.8]).
    cfg.data.dataset.blend = None
    cfg.data.dataset.sequence_length = 4096
    cfg.data.dataset.split = "99990,8,2"
    cfg.data.dataloader.num_workers = 8

    # Parallelism settings (MoE-specific: includes expert_model_parallel_size)
    cfg.model.tensor_model_parallel_size = 2
    cfg.model.pipeline_model_parallel_size = 1
    cfg.model.pipeline_model_parallel_layout = None
    cfg.model.pipeline_dtype = torch.bfloat16
    cfg.model.virtual_pipeline_model_parallel_size = None
    cfg.model.context_parallel_size = 1
    cfg.model.expert_model_parallel_size = 8
    cfg.model.expert_tensor_parallel_size = 1
    cfg.model.sequence_parallel = True
    cfg.model.seq_length = 4096

    # MoE Token Dispatcher settings
    cfg.model.moe_token_dispatcher_type = "alltoall"
    cfg.model.moe_flex_dispatcher_backend = (
        "deepep"  # Used only with moe_token_dispatcher_type="flex"
    )
    cfg.model.moe_hybridep_num_sms = 16

    # Training config
    cfg.train.train_iters = 500_000
    cfg.train.global_batch_size = 2048
    cfg.train.micro_batch_size = 1
    cfg.validation.eval_interval = 2000
    cfg.train.manual_gc = True
    cfg.train.manual_gc_interval = 5
    cfg.train.manual_gc_eval = True

    # Scheduler config
    cfg.scheduler.lr_warmup_iters = 2000
    cfg.scheduler.lr_decay_iters = cfg.train.train_iters

    # Optimizer settings - precision-aware optimizer with bf16 moments
    cfg.optimizer.use_precision_aware_optimizer = True
    cfg.optimizer.main_params_dtype = torch.float32
    cfg.optimizer.main_grads_dtype = torch.bfloat16
    cfg.optimizer.exp_avg_dtype = torch.bfloat16
    cfg.optimizer.exp_avg_sq_dtype = torch.bfloat16
    # The scheduler applies this constant weight decay every step (Bridge's scheduler value).
    cfg.optimizer.weight_decay = 0.033

    # TE (Transformer Engine)
    cfg.model.transformer_impl = "transformer_engine"

    # CUDA Graph
    cfg.model.cuda_graph_impl = "none"
    cfg.model.cuda_graph_warmup_steps = 3

    # Kernel selections (includes MoE-specific kernels)
    cfg.model.attention_backend = AttnBackend.auto
    cfg.model.moe_router_fusion = False
    cfg.model.moe_permute_fusion = True
    cfg.model.moe_grouped_gemm = True
    cfg.model.cross_entropy_loss_fusion = True
    cfg.model.cross_entropy_fusion_impl = "te"

    # Memory saving (recompute & offloading). Selective recompute with modules=None
    # recomputes core attention (Megatron Core's default module list).
    cfg.model.recompute_granularity = "selective"
    cfg.model.recompute_modules = None
    cfg.model.recompute_method = None
    cfg.model.recompute_num_layers = None
    cfg.model.fine_grained_activation_offloading = False
    cfg.model.offload_modules = None

    # Mixed precision - BF16 parameters and pipeline communication, BF16 gradient reduction.
    # Native configs keep precision on the model; the optimizer copies it during finalization.
    cfg.model.bf16 = True
    cfg.model.params_dtype = torch.bfloat16
    cfg.model.moe_router_padding_for_fp8 = False
    # FP8 stays off, but the optimizer copies the recipe name: for any name but "delayed",
    # Megatron Core, not Transformer Engine's Adam, keeps the FP32 main params and gradients,
    # as Bridge (whose default this name is) does.
    cfg.model.fp8_recipe = "tensorwise"

    # Communication overlap
    cfg.model.tp_comm_overlap = False
    cfg.model.delay_wgrad_compute = False
    cfg.model.overlap_moe_expert_parallel_comm = False
    cfg.model.moe_shared_expert_overlap = True

    # Checkpoint config
    cfg.checkpoint.save_interval = 2000
    cfg.checkpoint.async_save = False
    # cfg.checkpoint.save = "path/to/save"
    # cfg.checkpoint.load = "path/to/load"

    # DDP config (DIFFERENT: grad_reduce_in_fp32=False). The distributed optimizer and
    # parameter-gather overlap are optimizer settings; finalization copies them to DDP.
    cfg.optimizer.use_distributed_optimizer = True
    cfg.optimizer.overlap_param_gather = True
    cfg.ddp.overlap_grad_reduce = True
    cfg.ddp.check_for_nan_in_grad = True
    cfg.ddp.use_megatron_fsdp = False
    cfg.ddp.grad_reduce_in_fp32 = False
    cfg.ddp.average_in_collective = True
    cfg.ddp.data_parallel_sharding_strategy = "no_shard"
    cfg.ddp.bucket_size = 128 * 1024 * 1024

    # MoE Force Load Balancing
    cfg.model.moe_router_force_load_balancing = False

    return cfg


def moonlight_16b_pretrain_16gpu_h100_bf16_config() -> PretrainConfigContainer:
    """Return the bounded-convergence pre-training config for Moonlight-16B.

    Recommended parallelism: TP=1, PP=1, CP=1, EP=8 on 16 H100 GPUs.
    The 100-step schedule uses GBS/MBS 1024/2 with 32-way gradient
    accumulation, two expert-data replicas, precision-aware bf16 optimizer
    state, and Moonlight's model-native routing configuration.

    Besides the module's launch environment, Bridge also exports
    CUDA_DEVICE_MAX_CONNECTIONS=32 (expert-parallel overlap needs more than one),
    NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN=8, NUM_OF_TOKENS_PER_CHUNK_COMBINE_API=128,
    NVLINK_DOMAIN_SIZE=8, NVTE_FWD_LAYERNORM_SM_MARGIN=20, NVTE_BWD_LAYERNORM_SM_MARGIN=20
    and USE_MNNVL=0.

    Returns:
        PretrainConfigContainer with the Moonlight-16B pre-training contract.
    """
    cfg = moonlight_16b_pretrain_8gpu_h100_bf16_config()

    cfg.model.tensor_model_parallel_size = 1
    cfg.model.pipeline_model_parallel_size = 1
    cfg.model.pipeline_model_parallel_layout = None
    cfg.model.virtual_pipeline_model_parallel_size = None
    cfg.model.context_parallel_size = 1
    # Keep each expert-parallel group inside one 8-GPU NVLink domain. The
    # resulting two expert-data replicas avoid cross-node token dispatch.
    cfg.model.expert_model_parallel_size = 8
    cfg.model.expert_tensor_parallel_size = 1
    cfg.model.sequence_parallel = False

    # The 16-GPU topology fits without activation recompute at MBS2. Matching
    # the DeepSeek V3 precision-aware optimizer state reduces accumulation and
    # optimizer overhead while keeping fp32 main parameters.
    cfg.model.recompute_granularity = None
    cfg.model.recompute_modules = None
    cfg.model.recompute_method = None
    cfg.model.recompute_num_layers = None
    cfg.model.moe_router_fusion = True
    cfg.model.moe_token_dispatcher_type = "flex"
    cfg.model.moe_flex_dispatcher_backend = "hybridep"
    cfg.model.moe_deepep_num_sms = None
    cfg.model.moe_hybridep_num_sms = None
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
    cfg.data.dataset.random_seed = 1234
    cfg.rng.seed = 1234
    cfg.scheduler.lr_warmup_iters = 40
    cfg.scheduler.lr_decay_iters = cfg.train.train_iters
    cfg.scheduler.lr_warmup_init = 0.0
    cfg.checkpoint.save_interval = 50
    cfg.checkpoint.load = None

    cfg.optimizer.adam_beta1 = 0.9
    cfg.optimizer.adam_beta2 = 0.95
    cfg.optimizer.adam_eps = 1e-8
    # The scheduler applies this constant weight decay every step (Bridge's scheduler value).
    cfg.optimizer.weight_decay = 0.033
    cfg.optimizer.lr = 3e-4
    cfg.optimizer.min_lr = 3e-5
    cfg.optimizer.clip_grad = 1.0
    cfg.optimizer.use_distributed_optimizer = True
    cfg.optimizer.use_precision_aware_optimizer = True
    cfg.optimizer.main_params_dtype = torch.float32
    cfg.optimizer.main_grads_dtype = torch.bfloat16
    cfg.optimizer.exp_avg_dtype = torch.bfloat16
    cfg.optimizer.exp_avg_sq_dtype = torch.bfloat16

    cfg.scheduler.start_weight_decay = 0.033
    cfg.scheduler.end_weight_decay = 0.033
    cfg.scheduler.weight_decay_incr_style = "constant"
    cfg.scheduler.lr_decay_style = "cosine"

    # Mixed precision - BF16 parameters and pipeline communication, BF16 gradient reduction.
    cfg.model.bf16 = True
    cfg.model.params_dtype = torch.bfloat16
    cfg.model.pipeline_dtype = torch.bfloat16
    cfg.ddp.grad_reduce_in_fp32 = False

    return cfg


def moonlight_16b_pretrain_16gpu_h100_bf16_deterministic_config() -> PretrainConfigContainer:
    """Return a deterministic bounded-convergence pre-training config for Moonlight-16B.

    Wraps :func:`moonlight_16b_pretrain_16gpu_h100_bf16_config` with the settings
    bit-exact reproducibility needs. When ``deterministic_mode`` is set, MLM itself
    exports the deterministic NCCL, cuBLAS and Transformer Engine defaults
    (``megatron.training.determinism``) before the first kernel runs.
    """
    cfg = moonlight_16b_pretrain_16gpu_h100_bf16_config()

    cfg.model.deterministic_mode = True
    cfg.model.cross_entropy_loss_fusion = False
    # Only the MoE aux-loss fusion is non-deterministic; fused TopK routing stays on.
    cfg.model.moe_router_aux_loss_fusion = False
    cfg.model.tp_comm_overlap = False
    return cfg


__all__ = [
    "moonlight_16b_pretrain_8gpu_h100_bf16_config",
    "moonlight_16b_pretrain_16gpu_h100_bf16_config",
    "moonlight_16b_pretrain_16gpu_h100_bf16_deterministic_config",
]
