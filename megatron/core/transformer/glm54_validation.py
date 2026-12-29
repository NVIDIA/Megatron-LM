# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Precision contract for the released BF16 text checkpoint."""


def validate_accuracy(config):
    """Check that the BF16 reference uses the released text configuration."""
    expected = {
        "loop_schedule": "standard",
        "tensor_model_parallel_size": 1,
        "context_parallel_size": 1,
        "pipeline_model_parallel_size": 1,
        "bf16": True,
        "normalization": "RMSNorm",
        "layernorm_epsilon": 1e-5,
        "attention_latent_norm_epsilon": 1e-5,
        "qk_layernorm": True,
        "dsa_indexer_k_norm_epsilon": 1e-6,
        "dsa_indexer_k_norm_fp32": True,
        "dsa_indexer_rope_interleaved": True,
        "dsa_indexer_rotate_activation": True,
        "dsa_indexer_precision": "bf16",
        "dsa_indexer_weights_proj_output_dtype": "fp32",
        "dsa_indexer_topk_freq": 4,
        "dsa_indexer_skip_topk_offset": 3,
        "dsa_indexer_topk": 2048,
        "dsa_indexer_n_heads": 32,
        "dsa_indexer_head_dim": 128,
        "rotary_base": 8000000,
        "layernorm_zero_centered_gamma": False,
        "dsa_indexer_kpool": 1,
        "dsa_kernel_backend": "none",
        "dsa_indexer_scoring_relu": True,
        "loop_reuse_sparse_kv": True,
        "loop_sparse_kv_window_size": 128,
        "moe_router_dtype": "fp32",
        "moe_router_score_function": "sigmoid",
        "moe_router_topk": 8,
        "moe_router_topk_scaling_factor": 2.5,
        "moe_router_enable_expert_bias": True,
        "attention_dropout": 0.0,
        "hidden_dropout": 0.0,
    }
    conflicts = [key for key, value in expected.items() if getattr(config, key, None) != value]
    for key in (
        "fp8",
        "fp4",
        "dsa_indexer_weights_proj_use_quantization",
        "dsa_indexer_hf_scoring",
        "dsa_indexer_qk_proj_use_quantization",
        "loop_direct_query_rope",
        "loop_sparse_mask_optimization",
        "moe_router_force_load_balancing",
        "moe_router_fusion",
        "moe_megakernel_backend",
        "mtp_num_layers",
        "loop_recompute",
        "recompute_granularity",
        "moe_expert_capacity_factor",
        "moe_num_hash_layers",
    ):
        if getattr(config, key, None):
            conflicts.append(key)
    if config.moe_router_force_biased is not None:
        conflicts.append("moe_router_force_biased")
    if config.dsa_indexer_scorer_backend is not None:
        conflicts.append("dsa_indexer_scorer_backend")
    if config.moe_router_load_balancing_type not in ("none", ["none"]):
        conflicts.append("moe_router_load_balancing_type")
    if (config.dsa_indexer_loss_coeff or 0) > 0 and not config.dsa_indexer_use_sparse_loss:
        conflicts.append("dsa_indexer_use_sparse_loss")
    if conflicts:
        raise ValueError("Incompatible GLM-5.4 reference settings: " + ", ".join(conflicts))
