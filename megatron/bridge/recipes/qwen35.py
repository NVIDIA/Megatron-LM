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
# https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/98c436ee3a9a484643e40cc6814dcd1e531073ef/src/megatron/bridge/recipes/qwen/gb200/qwen35.py

"""Qwen3.5 text pretraining recipes using MLM config types and MLM's training loop.

Each recipe follows the Megatron Bridge GB200 recipe of the same name. The
architecture is written out as ``Qwen35Bridge`` and ``Qwen35MoEBridge`` convert
the pinned Qwen3.5 base checkpoints, so building a recipe downloads nothing, and
recipe checkpoints use the conversion's Hybrid layer spec.

Each Hugging Face block is a mixer position (``G`` Gated DeltaNet, ``*`` gated
attention) followed by its feed-forward position (``-`` dense MLP, ``E`` MoE), so
layer counts and patterns count two positions per block. Every fourth block uses
full attention. The pattern after ``/`` is the multi-token prediction (MTP) layer.

Mock data and a NullTokenizer with Qwen3.5's 248320-token vocabulary support
from-scratch training. Replace cfg.data and cfg.tokenizer together to train on
tokenized real data.
"""

import torch
import torch.nn.functional as F

from megatron.bridge.models.qwen.modeling_qwen35.hybrid import qwen35_hybrid_stack_spec
from megatron.bridge.models.transformer_config import TransformerConfig
from megatron.bridge.recipes.common import _pretrain_common
from megatron.training.config import PretrainConfigContainer
from megatron.training.models.hybrid import HybridModelConfig


def qwen35_text_9b_pretrain_8gpu_gb200_bf16_config() -> PretrainConfigContainer:
    """Return a text-only Qwen3.5-9B pretraining config for eight GB200 GPUs."""
    cfg = _pretrain_common()

    # Model config: Qwen3.5-9B as Qwen35Bridge converts the text model of
    # Qwen/Qwen3.5-9B-Base (revision 68c46c4b3498877f3ef123c856ecfde50c39f404).
    hybrid_layer_pattern = "G-G-G-*-" * 8
    cfg.model = HybridModelConfig(
        transformer=TransformerConfig(
            num_layers=64,
            hidden_size=4096,
            ffn_hidden_size=12288,
            num_attention_heads=16,
            num_query_groups=4,
            kv_channels=256,
            normalization="RMSNorm",
            layernorm_epsilon=1e-6,
            layernorm_zero_centered_gamma=True,
            activation_func=F.silu,
            gated_linear_unit=True,
            add_bias_linear=False,
            add_qkv_bias=False,
            hidden_dropout=0.0,
            attention_dropout=0.0,
            attention_softmax_in_fp32=False,
            # Gated attention with per-head Q/K norms
            qk_layernorm=True,
            attention_output_gate=True,
            # Gated DeltaNet mixers
            is_hybrid_model=True,
            experimental_attention_variant="gdn",
            linear_attention_freq=[int(symbol == "G") for symbol in hybrid_layer_pattern],
            moe_layer_freq=[int(symbol == "E") for symbol in hybrid_layer_pattern],
            linear_conv_kernel_dim=4,
            linear_key_head_dim=128,
            linear_value_head_dim=128,
            linear_num_key_heads=16,
            linear_num_value_heads=32,
            # Multi-token prediction
            mtp_num_layers=1,
            mtp_loss_scaling_factor=0.1,
            # Fusions and checkpoint layout
            gradient_accumulation_fusion=True,
            masked_softmax_fusion=True,
            deallocate_pipeline_outputs=True,
            hetereogenous_dist_checkpoint=True,
            autocast_dtype=torch.bfloat16,
        ),
        hybrid_layer_pattern=hybrid_layer_pattern + "/*-",
        hybrid_stack_spec=qwen35_hybrid_stack_spec(),
        vocab_size=248320,
        position_embedding_type="rope",
        rotary_base=10000000,
        rotary_percent=0.25,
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

    # Follow the Llama 3 8B GB200 topology: keep model parallelism at one and
    # use all eight GPUs for data parallelism.
    cfg.model.tensor_model_parallel_size = 1
    cfg.model.pipeline_model_parallel_size = 1
    cfg.model.pipeline_model_parallel_layout = None
    cfg.model.pipeline_dtype = torch.bfloat16
    cfg.model.virtual_pipeline_model_parallel_size = None
    cfg.model.context_parallel_size = 1
    cfg.model.expert_model_parallel_size = 1
    cfg.model.expert_tensor_parallel_size = 1
    cfg.model.sequence_parallel = False
    cfg.model.seq_length = 4096
    cfg.model.init_method_std = 0.02
    cfg.train.global_batch_size = 128
    cfg.train.micro_batch_size = 2

    cfg.model.transformer_impl = "transformer_engine"
    cfg.model.bias_activation_fusion = True
    cfg.model.cross_entropy_loss_fusion = True
    cfg.model.cross_entropy_fusion_impl = "native"
    cfg.model.apply_rope_fusion = True

    cfg.model.recompute_granularity = None
    cfg.model.recompute_method = None
    cfg.model.recompute_num_layers = None
    cfg.model.recompute_modules = None
    cfg.model.fine_grained_activation_offloading = False
    cfg.model.offload_modules = None

    # Capture the dense attention and MLP modules. Keep cross entropy on the
    # native fused path validated by the 64-GPU GB200 performance run.
    cfg.model.cuda_graph_impl = "transformer_engine"
    cfg.model.cuda_graph_modules = ["attn", "mlp"]
    cfg.model.cuda_graph_warmup_steps = 3
    cfg.model.use_te_rng_tracker = True
    cfg.rng.te_rng_tracker = True

    cfg.optimizer.use_precision_aware_optimizer = False
    cfg.optimizer.main_grads_dtype = torch.float32
    cfg.optimizer.main_params_dtype = torch.float32
    cfg.optimizer.exp_avg_dtype = torch.float32
    cfg.optimizer.exp_avg_sq_dtype = torch.float32
    # The scheduler applies this constant weight decay every step (Bridge's scheduler value).
    cfg.optimizer.weight_decay = 0.033

    # Mixed precision - BF16 parameters and pipeline communication, BF16 gradient reduction.
    # Native configs keep precision on the model; the optimizer copies it during finalization.
    cfg.model.bf16 = True
    cfg.model.params_dtype = torch.bfloat16

    # DDP config. The distributed optimizer and parameter-gather overlap are optimizer
    # settings; finalization copies them to DDP.
    cfg.optimizer.use_distributed_optimizer = True
    cfg.optimizer.overlap_param_gather = True
    cfg.ddp.overlap_grad_reduce = True
    cfg.ddp.grad_reduce_in_fp32 = False
    cfg.ddp.check_for_nan_in_grad = False
    cfg.ddp.use_megatron_fsdp = False
    # Bridge's communication-overlap setup uses 128M-element gradient buckets when DP > 1.
    cfg.ddp.bucket_size = 128 * 1024 * 1024
    cfg.rerun_state_machine.check_for_nan_in_loss = False

    # Communication overlap
    cfg.model.tp_comm_overlap = False
    return cfg


def qwen35_text_9b_pretrain_8gpu_gb200_bf16_deterministic_config() -> PretrainConfigContainer:
    """Return a deterministic text-only Qwen3.5-9B pretraining config for eight GB200 GPUs.

    Wraps :func:`qwen35_text_9b_pretrain_8gpu_gb200_bf16_config` with the settings
    bit-exact reproducibility needs. When ``deterministic_mode`` is set, MLM itself
    exports the deterministic NCCL, cuBLAS and Transformer Engine defaults
    (``megatron.training.determinism``) before the first kernel runs.
    """
    cfg = qwen35_text_9b_pretrain_8gpu_gb200_bf16_config()

    cfg.model.deterministic_mode = True
    cfg.model.cross_entropy_loss_fusion = False
    # Only the MoE aux-loss fusion is non-deterministic; fused TopK routing stays on.
    cfg.model.moe_router_aux_loss_fusion = False
    cfg.model.tp_comm_overlap = False
    # Megatron Core rejects deterministic_mode with Gated DeltaNet unless the torch backend is used.
    cfg.model.gdn_kernel_backend = "torch"
    cfg.model.gdn_pre_gated_delta_rule_fusion = False
    # MBS 2 OOMs with the torch GDN backend.
    cfg.train.micro_batch_size = 1
    return cfg


def qwen35_text_35b_a3b_pretrain_8gpu_gb200_bf16_config() -> PretrainConfigContainer:
    """Return a text-only Qwen3.5-35B-A3B pretraining config for eight GB200 GPUs.

    Native configs carry no process environment. Bridge launches this recipe with
    NCCL_EP_HT_EM_PULL_PUSH=1, NCCL EP's high-throughput expert-major mode (pull
    dispatch, push combine); export it before launching. NCCL EP also maps its
    buffers into every GPU a rank can see, which adds per-step overhead on Grace
    Blackwell nodes: Bridge makes only each rank's own GPU visible. To do the same,
    launch each rank with one visible GPU and set ``dist.external_gpu_device_mapping=true``.
    """
    cfg = _pretrain_common()

    # Model config: Qwen3.5-35B-A3B as Qwen35MoEBridge converts the text model of
    # Qwen/Qwen3.5-35B-A3B-Base (revision 0f0813072d2358973511097385626f21fcb6d422).
    hybrid_layer_pattern = "GEGEGE*E" * 10
    cfg.model = HybridModelConfig(
        transformer=TransformerConfig(
            num_layers=80,
            hidden_size=2048,
            num_attention_heads=16,
            num_query_groups=2,
            kv_channels=256,
            normalization="RMSNorm",
            layernorm_epsilon=1e-6,
            layernorm_zero_centered_gamma=True,
            activation_func=F.silu,
            gated_linear_unit=True,
            add_bias_linear=False,
            add_qkv_bias=False,
            hidden_dropout=0.0,
            attention_dropout=0.0,
            attention_softmax_in_fp32=False,
            # Gated attention with per-head Q/K norms
            qk_layernorm=True,
            attention_output_gate=True,
            # Gated DeltaNet mixers
            is_hybrid_model=True,
            experimental_attention_variant="gdn",
            linear_attention_freq=[int(symbol == "G") for symbol in hybrid_layer_pattern],
            moe_layer_freq=[int(symbol == "E") for symbol in hybrid_layer_pattern],
            linear_conv_kernel_dim=4,
            linear_key_head_dim=128,
            linear_value_head_dim=128,
            linear_num_key_heads=16,
            linear_num_value_heads=32,
            # Mixture of experts with a gated shared expert in every feed-forward position
            num_moe_experts=256,
            moe_ffn_hidden_size=512,
            moe_shared_expert_intermediate_size=512,
            moe_shared_expert_gate=True,
            moe_router_topk=8,
            moe_router_pre_softmax=False,
            moe_router_load_balancing_type="global_aux_loss",
            moe_aux_loss_coeff=1e-3,
            # Multi-token prediction
            mtp_num_layers=1,
            mtp_loss_scaling_factor=0.1,
            # Fusions and checkpoint layout
            gradient_accumulation_fusion=True,
            masked_softmax_fusion=True,
            deallocate_pipeline_outputs=True,
            hetereogenous_dist_checkpoint=True,
            autocast_dtype=torch.bfloat16,
        ),
        hybrid_layer_pattern=hybrid_layer_pattern + "/*E",
        hybrid_stack_spec=qwen35_hybrid_stack_spec(),
        vocab_size=248320,
        position_embedding_type="rope",
        rotary_base=10000000,
        rotary_percent=0.25,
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

    # Match the Qwen3.5-VL GB200 topology while training only the text model.
    cfg.model.tensor_model_parallel_size = 1
    cfg.model.pipeline_model_parallel_size = 1
    cfg.model.pipeline_model_parallel_layout = None
    cfg.model.pipeline_dtype = torch.bfloat16
    cfg.model.virtual_pipeline_model_parallel_size = None
    cfg.model.context_parallel_size = 1
    cfg.model.expert_model_parallel_size = 8
    cfg.model.expert_tensor_parallel_size = 1
    cfg.model.sequence_parallel = False
    cfg.model.seq_length = 4096
    cfg.model.init_method_std = 0.02
    cfg.train.global_batch_size = 512
    # MBS4 is suitable for force-balanced throughput benchmarking, but OOMs
    # with learned routing. MBS1 was validated with real RP2 data on GB200.
    cfg.train.micro_batch_size = 1

    cfg.model.transformer_impl = "transformer_engine"
    cfg.model.bias_activation_fusion = True
    cfg.model.moe_router_fusion = True
    cfg.model.moe_permute_fusion = True
    cfg.model.moe_grouped_gemm = True
    cfg.model.cross_entropy_loss_fusion = True
    # Keep the library-safe native implementation instead of the performance
    # harness's TE cross-entropy path, which currently warns about stability.
    cfg.model.cross_entropy_fusion_impl = "native"
    cfg.model.apply_rope_fusion = True

    cfg.model.recompute_granularity = None
    cfg.model.recompute_method = None
    cfg.model.recompute_num_layers = None
    cfg.model.recompute_modules = None
    cfg.model.fine_grained_activation_offloading = False
    cfg.model.offload_modules = None

    # Fixed-length text batches can use the scopes that the VLM recipe must
    # disable for variable-length multimodal inputs.
    cfg.model.cuda_graph_impl = "transformer_engine"
    cfg.model.cuda_graph_modules = ["attn", "moe_router", "moe_preprocess"]
    cfg.model.cuda_graph_warmup_steps = 3
    cfg.model.use_te_rng_tracker = True
    cfg.rng.te_rng_tracker = True

    cfg.model.moe_token_dispatcher_type = "flex"
    cfg.model.moe_flex_dispatcher_backend = "ncclep"
    # Device-side expert token counts: the legacy grouped MLP syncs them to the host every layer,
    # which NCCL EP's faster dispatch exposes as a CPU stall.
    cfg.model.moe_use_grouped_tensor = True
    # Core's dispatcher SM count for every flex backend (Bridge also clears the deprecated
    # HybridEP-only alias).
    cfg.model.moe_flex_dispatcher_num_sms = 32
    cfg.model.moe_router_dtype = "fp32"
    cfg.model.moe_shared_expert_overlap = False
    cfg.model.moe_router_force_load_balancing = False
    cfg.model.moe_router_padding_for_quantization = False

    cfg.optimizer.use_precision_aware_optimizer = False
    cfg.optimizer.main_grads_dtype = torch.float32
    cfg.optimizer.main_params_dtype = torch.float32
    cfg.optimizer.exp_avg_dtype = torch.float32
    cfg.optimizer.exp_avg_sq_dtype = torch.float32
    cfg.optimizer.overlap_param_gather_with_optimizer_step = False
    # The scheduler applies this constant weight decay every step (Bridge's scheduler value).
    cfg.optimizer.weight_decay = 0.033

    # Mixed precision - BF16 parameters and pipeline communication, FP32 gradient reduction.
    # Native configs keep precision on the model; the optimizer copies it during finalization.
    cfg.model.bf16 = True
    cfg.model.params_dtype = torch.bfloat16

    # DDP config. The distributed optimizer and parameter-gather overlap are optimizer
    # settings; finalization copies them to DDP.
    cfg.optimizer.use_distributed_optimizer = True
    cfg.optimizer.overlap_param_gather = False
    cfg.ddp.overlap_grad_reduce = False
    cfg.ddp.grad_reduce_in_fp32 = True
    cfg.ddp.check_for_nan_in_grad = True
    cfg.ddp.use_megatron_fsdp = False
    # Bridge's communication-overlap setup uses 128M-element gradient buckets when DP > 1.
    cfg.ddp.bucket_size = 128 * 1024 * 1024

    # Communication overlap. Bridge requests TP communication overlap, which needs TP > 1,
    # so it stays off at TP1.
    cfg.model.tp_comm_overlap = False
    return cfg


__all__ = [
    "qwen35_text_9b_pretrain_8gpu_gb200_bf16_config",
    "qwen35_text_9b_pretrain_8gpu_gb200_bf16_deterministic_config",
    "qwen35_text_35b_a3b_pretrain_8gpu_gb200_bf16_config",
]
