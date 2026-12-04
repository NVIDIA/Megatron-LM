# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Qwen3.5 text pretraining using MLM config types and MLM's training loop.

The architecture and training settings follow Bridge's Qwen3.5 GB200 text
recipes of the same names (98c436ee3a9a484643e40cc6814dcd1e531073ef). No Bridge
package is required. The architecture is written out as Bridge's conversion
builds it from Qwen/Qwen3.5-9B-Base and Qwen/Qwen3.5-35B-A3B-Base, with the
conversion's Hybrid layer spec, so no Hugging Face download is needed.

Each Hugging Face block is a mixer position (G: Gated DeltaNet, *: gated
attention) followed by its feed-forward position (-: dense MLP, E: MoE), so
layer counts and patterns count two positions per block. Every fourth block uses
full attention. The pattern after / is the multi-token prediction (MTP) layer.

These recipes keep Qwen3.5's 248320-token architecture vocabulary. Mock data and
a NullTokenizer support from-scratch training without downloading weights.

Replace cfg.data and cfg.tokenizer together to train on tokenized real data.
"""

import torch
import torch.nn.functional as F

from megatron.bridge.models.qwen.modeling_qwen35.hybrid import qwen35_hybrid_stack_spec
from megatron.bridge.models.transformer_config import TransformerConfig
from megatron.bridge.recipes.common import _pretrain_common
from megatron.training.config import PretrainConfigContainer
from megatron.training.models.hybrid import HybridModelConfig


def qwen35_text_9b_pretrain_8gpu_gb200_bf16_config() -> PretrainConfigContainer:
    """Return the Qwen3.5-9B text pretraining recipe for eight GB200 GPUs."""
    hybrid_layer_pattern = "G-G-G-*-" * 8
    transformer = TransformerConfig(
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
        attention_dropout=0.0,
        hidden_dropout=0.0,
        attention_softmax_in_fp32=False,
        qk_layernorm=True,
        attention_output_gate=True,
        is_hybrid_model=True,
        experimental_attention_variant="gdn",
        linear_attention_freq=[int(symbol == "G") for symbol in hybrid_layer_pattern],
        moe_layer_freq=[int(symbol == "E") for symbol in hybrid_layer_pattern],
        linear_conv_kernel_dim=4,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_num_key_heads=16,
        linear_num_value_heads=32,
        mtp_num_layers=1,
        mtp_loss_scaling_factor=0.1,
        hetereogenous_dist_checkpoint=True,
        bf16=True,
        params_dtype=torch.bfloat16,
        pipeline_dtype=torch.bfloat16,
        deallocate_pipeline_outputs=True,
        gradient_accumulation_fusion=True,
        bias_activation_fusion=True,
        masked_softmax_fusion=True,
        apply_rope_fusion=True,
        cross_entropy_loss_fusion=True,
        cuda_graph_impl="transformer_engine",
        cuda_graph_modules=["attn", "mlp"],
    )
    cfg = _pretrain_common()
    cfg.model = HybridModelConfig(
        transformer=transformer,
        hybrid_layer_pattern=hybrid_layer_pattern + "/*-",
        hybrid_stack_spec=qwen35_hybrid_stack_spec(),
        vocab_size=248320,
        seq_length=4096,
        position_embedding_type="rope",
        rotary_base=10000000,
        rotary_percent=0.25,
        share_embeddings_and_output_weights=False,
    )
    cfg.train.global_batch_size = 128
    # Bridge's effective weight decay: its scheduler applies this value at every step.
    cfg.optimizer.weight_decay = 0.033
    cfg.ddp.grad_reduce_in_fp32 = False
    cfg.ddp.check_for_nan_in_grad = False
    # Bridge's communication-overlap setup uses 128M-element gradient buckets when DP > 1.
    cfg.ddp.bucket_size = 128 * 1024 * 1024
    cfg.data.dataloader.num_workers = 8
    cfg.tokenizer.tokenizer_type = "NullTokenizer"
    cfg.tokenizer.vocab_size = 248320
    cfg.rerun_state_machine.check_for_nan_in_loss = False
    return cfg


def qwen35_text_9b_pretrain_8gpu_gb200_bf16_deterministic_config() -> PretrainConfigContainer:
    """Return the deterministic Qwen3.5-9B text pretraining recipe for eight GB200 GPUs.

    With deterministic_mode set, MLM exports the deterministic NCCL, cuBLAS and
    Transformer Engine defaults itself (megatron.training.determinism).
    """
    cfg = qwen35_text_9b_pretrain_8gpu_gb200_bf16_config()
    cfg.model.transformer.deterministic_mode = True
    cfg.model.transformer.cross_entropy_loss_fusion = False
    cfg.model.transformer.moe_router_aux_loss_fusion = False
    # Megatron Core accepts deterministic Gated DeltaNet only with the torch backend.
    cfg.model.transformer.gdn_kernel_backend = "torch"
    # MBS 2 runs out of memory with the torch Gated DeltaNet backend.
    cfg.train.micro_batch_size = 1
    return cfg


def qwen35_text_35b_a3b_pretrain_8gpu_gb200_bf16_config() -> PretrainConfigContainer:
    """Return the Qwen3.5-35B-A3B text pretraining recipe for eight GB200 GPUs.

    Bridge launches this recipe with NCCL_EP_HT_EM_PULL_PUSH=1 (NCCL EP's
    high-throughput expert-major mode); export it before launching. NCCL EP also
    maps its buffers into every GPU a rank can see, which adds per-step overhead on
    Grace Blackwell nodes, so Bridge makes only each rank's own GPU visible. To do
    the same, launch each rank with one visible GPU and set
    dist.external_gpu_device_mapping=true.
    """
    hybrid_layer_pattern = "GEGEGE*E" * 10
    transformer = TransformerConfig(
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
        attention_dropout=0.0,
        hidden_dropout=0.0,
        attention_softmax_in_fp32=False,
        qk_layernorm=True,
        attention_output_gate=True,
        is_hybrid_model=True,
        experimental_attention_variant="gdn",
        linear_attention_freq=[int(symbol == "G") for symbol in hybrid_layer_pattern],
        moe_layer_freq=[int(symbol == "E") for symbol in hybrid_layer_pattern],
        linear_conv_kernel_dim=4,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_num_key_heads=16,
        linear_num_value_heads=32,
        num_moe_experts=256,
        moe_ffn_hidden_size=512,
        moe_shared_expert_intermediate_size=512,
        moe_shared_expert_gate=True,
        moe_router_topk=8,
        moe_router_load_balancing_type="global_aux_loss",
        moe_aux_loss_coeff=1e-3,
        moe_router_dtype="fp32",
        mtp_num_layers=1,
        mtp_loss_scaling_factor=0.1,
        hetereogenous_dist_checkpoint=True,
        bf16=True,
        params_dtype=torch.bfloat16,
        pipeline_dtype=torch.bfloat16,
        expert_model_parallel_size=8,
        deallocate_pipeline_outputs=True,
        gradient_accumulation_fusion=True,
        bias_activation_fusion=True,
        masked_softmax_fusion=True,
        apply_rope_fusion=True,
        cross_entropy_loss_fusion=True,
        moe_router_fusion=True,
        moe_permute_fusion=True,
        moe_token_dispatcher_type="flex",
        moe_flex_dispatcher_backend="ncclep",
        moe_flex_dispatcher_num_sms=32,
        # Device-side expert token counts: the legacy grouped MLP syncs them to the host
        # every layer, which NCCL EP's faster dispatch exposes as a CPU stall.
        moe_use_grouped_tensor=True,
        cuda_graph_impl="transformer_engine",
        cuda_graph_modules=["attn", "moe_router", "moe_preprocess"],
    )
    cfg = _pretrain_common()
    cfg.model = HybridModelConfig(
        transformer=transformer,
        hybrid_layer_pattern=hybrid_layer_pattern + "/*E",
        hybrid_stack_spec=qwen35_hybrid_stack_spec(),
        vocab_size=248320,
        seq_length=4096,
        position_embedding_type="rope",
        rotary_base=10000000,
        rotary_percent=0.25,
        share_embeddings_and_output_weights=False,
    )
    cfg.train.global_batch_size = 512
    # MBS 4 suits force-balanced throughput benchmarks but runs out of memory with learned routing.
    cfg.train.micro_batch_size = 1
    # Bridge's effective weight decay: its scheduler applies this value at every step.
    cfg.optimizer.weight_decay = 0.033
    cfg.optimizer.overlap_param_gather = False
    cfg.ddp.overlap_grad_reduce = False
    # Bridge's communication-overlap setup uses 128M-element gradient buckets when DP > 1.
    cfg.ddp.bucket_size = 128 * 1024 * 1024
    cfg.data.dataloader.num_workers = 8
    cfg.tokenizer.tokenizer_type = "NullTokenizer"
    cfg.tokenizer.vocab_size = 248320
    return cfg


__all__ = [
    "qwen35_text_9b_pretrain_8gpu_gb200_bf16_config",
    "qwen35_text_9b_pretrain_8gpu_gb200_bf16_deterministic_config",
    "qwen35_text_35b_a3b_pretrain_8gpu_gb200_bf16_config",
]
