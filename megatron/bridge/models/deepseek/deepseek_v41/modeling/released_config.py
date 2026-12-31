# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""The released DeepSeek-V4.1 config and its translation to Megatron config fields.

Transformers has no ``deepseek_v41`` model type, so this module registers a minimal config class
for it; without one ``AutoConfig`` cannot read the checkpoint's ``config.json``. The released
language-model settings live in a ``text_config`` section, which stays a plain dict.

Released layer IDs count blocks. The Megatron model has two hybrid layers per block (attention
at ``2 * i``, MoE at ``2 * i + 1``) and its config counts those physical layers, so every layer
ID doubles on the way in and halves on the way out.
"""

from typing import Any

import torch
import torch.nn.functional as F
from transformers import PretrainedConfig
from transformers.models.auto.configuration_auto import CONFIG_MAPPING

from megatron.bridge.models.deepseek.deepseek_v41.modeling import engram_hash

MODEL_TYPE = "deepseek_v41"
ARCHITECTURE = "DeepseekV41ForCausalLM"


class DeepseekV41Config(PretrainedConfig):
    """Container of the released ``config.json``; every field is kept as stored."""

    model_type = MODEL_TYPE


def register_deepseek_v41_config() -> None:
    """Teach ``AutoConfig`` the ``deepseek_v41`` model type, unless Transformers knows it."""
    if MODEL_TYPE not in CONFIG_MAPPING:
        CONFIG_MAPPING.register(MODEL_TYPE, DeepseekV41Config)


def get_field(config: Any, name: str, default: Any = None) -> Any:
    """Read a field of a config object or of a plain mapping."""
    if isinstance(config, dict):
        return config.get(name, default)
    return getattr(config, name, default)


def get_text_config(hf_config: Any) -> Any:
    """The language-model section of a DeepSeek-V4.1 config, or the config itself if flat."""
    text_config = get_field(hf_config, "text_config")
    return hf_config if text_config is None else text_config


def transformer_fields(text_config: Any) -> dict[str, Any]:
    """Megatron transformer-config fields of the released language-model settings.

    Args:
        text_config: The ``text_config`` section of the released config, as an object or dict.

    Returns:
        Field values of ``DeepSeekV41TransformerConfig``, with layer lists in physical layers.
    """

    def get(name: str, default: Any = None) -> Any:
        return get_field(text_config, name, default)

    depth = int(get("num_hidden_layers"))
    # The release appends the ratios of its DSpark layers after the backbone's.
    ratios = [int(ratio) for ratio in get("compress_ratios")][:depth]
    if len(ratios) != depth:
        raise ValueError("compress_ratios must hold one entry per hidden layer.")
    rope = get("rope_scaling") or {}
    candidate_source = get("candidate_source_layer_id")
    engram_blocks = [int(block) for block in get("engram_layer_ids") or []]
    moe_hidden_size = int(get("moe_intermediate_size"))
    swiglu_limit = float(get("swiglu_limit", 0.0) or 0.0)

    return dict(
        num_layers=2 * depth,
        hidden_size=int(get("hidden_size")),
        num_attention_heads=int(get("num_attention_heads")),
        ffn_hidden_size=moe_hidden_size,
        layernorm_epsilon=float(get("rms_norm_eps")),
        normalization="RMSNorm",
        init_method_std=float(get("initializer_range", 0.02)),
        attention_dropout=0.0,
        hidden_dropout=0.0,
        add_bias_linear=False,
        add_qkv_bias=False,
        gated_linear_unit=True,
        activation_func=F.silu,
        activation_func_clamp_value=swiglu_limit or None,
        params_dtype=torch.bfloat16,
        bf16=True,
        autocast_dtype=torch.bfloat16,
        # --- multi-latent attention ---
        q_lora_rank=int(get("q_lora_rank")),
        v_head_dim=int(get("head_dim")),
        qk_pos_emb_head_dim=int(get("qk_rope_head_dim")),
        output_projection_groups=int(get("o_groups")),
        output_projection_lora_rank=int(get("o_lora_rank")),
        attention_rotary_base=float(get("rope_theta")),
        csa_compress_rotary_base=float(get("compress_rope_theta")),
        rotary_scaling_factor=float(rope.get("factor", 16)),
        original_max_position_embeddings=int(rope.get("original_max_position_embeddings", 65536)),
        beta_fast=float(rope.get("beta_fast", 32)),
        beta_slow=float(rope.get("beta_slow", 1)),
        # --- CSA2 ---
        csa_window_size=int(get("sliding_window")),
        csa_compress_ratios=[value for ratio in ratios for value in (ratio, 0)],
        csa2_kv_source_layers=[2 * int(block) for block in get("kv_source_layer_ids") or []],
        csa2_index_source_layers=[2 * int(block) for block in get("index_source_layer_ids") or []],
        csa2_candidate_source_layer=(
            2 * int(candidate_source)
            if candidate_source is not None and int(candidate_source) >= 0
            else None
        ),
        csa2_candidate_topk_blocks=int(get("candidate_topk_blocks", 2048)),
        csa2_candidate_block_size=int(get("candidate_block_size", 8)),
        dsa_indexer_n_heads=int(get("index_n_heads")),
        dsa_indexer_head_dim=int(get("index_head_dim")),
        dsa_indexer_topk=int(get("index_topk")),
        # --- hyper connections: the Bridge-local layers own the residual streams ---
        enable_mhc_connections=False,
        mhc_num_residual_streams=int(get("hc_mult")),
        mhc_sinkhorn_iterations=int(get("hc_sinkhorn_iters")),
        mhc_epsilon=float(get("hc_eps", 1e-6)),
        # --- MoE: learned routing everywhere, selection bias, post-top-k normalization ---
        num_moe_experts=int(get("n_routed_experts")),
        moe_router_topk=int(get("num_experts_per_tok")),
        moe_ffn_hidden_size=moe_hidden_size,
        moe_shared_expert_intermediate_size=moe_hidden_size * int(get("n_shared_experts", 1)),
        moe_router_score_function=get("scoring_func"),
        moe_router_topk_scaling_factor=float(get("routed_scaling_factor")),
        moe_router_pre_softmax=False,
        moe_router_dtype="fp32",
        moe_router_enable_expert_bias=True,
        # Keep the released selection biases as they are.
        moe_router_bias_update_rate=0.0,
        moe_router_load_balancing_type="none",
        moe_aux_loss_coeff=0.0,
        moe_num_hash_layers=0,
        moe_grouped_gemm=True,
        moe_token_dispatcher_type="alltoall",
        moe_layer_freq=1,
        mtp_num_layers=None,
        # --- Engram ---
        engram_layers=[2 * block for block in engram_blocks] or None,
        engram_table_vocab_size=get("engram_vocab_size"),
        engram_max_ngram_size=int(get("engram_max_ngram_size", 4)),
        engram_n_heads=int(get("engram_n_heads", 8)),
        engram_head_dim=int(get("engram_head_dim", 256)),
        engram_pad_token_id=get("engram_pad_token_id"),
        engram_compressed_vocab_size=get("engram_compressed_vocab_size"),
    )


def released_text_config(config: Any) -> dict[str, Any]:
    """The released ``text_config`` fields that a Megatron model config determines.

    Args:
        config: An object with the fields of ``DeepSeekV41TransformerConfig`` plus
            ``vocab_size`` and ``seq_length``, such as ``DeepSeekV41ModelConfig``.
    """
    candidate_source = config.csa2_candidate_source_layer
    text = {
        "model_type": "deepseek_v41_text",
        "vocab_size": config.vocab_size,
        "hidden_size": config.hidden_size,
        "moe_intermediate_size": config.moe_ffn_hidden_size,
        "num_hidden_layers": config.num_layers // 2,
        "num_attention_heads": config.num_attention_heads,
        "num_key_value_heads": 1,
        "head_dim": config.v_head_dim,
        "qk_rope_head_dim": config.qk_pos_emb_head_dim,
        "q_lora_rank": config.q_lora_rank,
        "o_lora_rank": config.output_projection_lora_rank,
        "o_groups": config.output_projection_groups,
        "hidden_act": "silu",
        "swiglu_limit": config.activation_func_clamp_value or 0.0,
        "rms_norm_eps": config.layernorm_epsilon,
        "tie_word_embeddings": False,
        "max_position_embeddings": config.seq_length,
        "rope_theta": config.attention_rotary_base,
        "compress_rope_theta": config.csa_compress_rotary_base,
        "rope_scaling": {
            "rope_type": "yarn",
            "factor": config.rotary_scaling_factor,
            "beta_fast": config.beta_fast,
            "beta_slow": config.beta_slow,
            "original_max_position_embeddings": config.original_max_position_embeddings,
        },
        "n_routed_experts": config.num_moe_experts,
        "n_shared_experts": config.moe_shared_expert_intermediate_size
        // config.moe_ffn_hidden_size,
        "num_experts_per_tok": config.moe_router_topk,
        "scoring_func": config.moe_router_score_function,
        "routed_scaling_factor": config.moe_router_topk_scaling_factor,
        "sliding_window": config.csa_window_size,
        "compress_ratios": list(config.csa_compress_ratios)[::2],
        "kv_source_layer_ids": [layer // 2 for layer in config.csa2_kv_source_layers or []],
        "index_source_layer_ids": [layer // 2 for layer in config.csa2_index_source_layers or []],
        "index_n_heads": config.dsa_indexer_n_heads,
        "index_head_dim": config.dsa_indexer_head_dim,
        "index_topk": config.dsa_indexer_topk,
        "candidate_source_layer_id": -1 if candidate_source is None else candidate_source // 2,
        "candidate_topk_blocks": config.csa2_candidate_topk_blocks,
        "candidate_block_size": config.csa2_candidate_block_size,
        "hc_mult": config.mhc_num_residual_streams,
        "hc_sinkhorn_iters": config.mhc_sinkhorn_iterations,
        "hc_eps": config.mhc_epsilon,
        # The text model builds no DSpark draft layers.
        "num_nextn_predict_layers": 0,
    }
    engram_layers = list(config.engram_layers or [])
    if engram_layers:
        table_sizes = engram_hash.engram_table_sizes(
            len(engram_layers),
            config.engram_max_ngram_size,
            config.engram_n_heads,
            config.engram_table_vocab_size,
        )
        text |= {
            "engram_layer_ids": [layer // 2 for layer in engram_layers],
            "engram_num_embeddings": [sum(map(sum, layer)) for layer in table_sizes],
            "engram_max_ngram_size": config.engram_max_ngram_size,
            "engram_vocab_size": config.engram_table_vocab_size,
            "engram_n_heads": config.engram_n_heads,
            "engram_head_dim": config.engram_head_dim,
            "engram_pad_token_id": config.engram_pad_token_id,
            "engram_compressed_vocab_size": config.engram_compressed_vocab_size,
        }
    return text
