# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Translation of the released DeepSeek-V4.1 config to Megatron config fields. CPU only."""

import json
from types import SimpleNamespace

import pytest
import torch
from transformers import AutoConfig

from megatron.bridge.models.deepseek.deepseek_v41.modeling import released_config

# The text_config of deepseek-ai/DeepSeek-V4.1-Flash, revision 314113f8.
RELEASED_TEXT_CONFIG = {
    "model_type": "deepseek_v41_text",
    "vocab_size": 129280,
    "hidden_size": 5120,
    "moe_intermediate_size": 2304,
    "num_hidden_layers": 40,
    "num_attention_heads": 64,
    "num_key_value_heads": 1,
    "head_dim": 512,
    "qk_rope_head_dim": 64,
    "q_lora_rank": 1280,
    "o_lora_rank": 1024,
    "o_groups": 8,
    "hidden_act": "silu",
    "swiglu_limit": 10.0,
    "rms_norm_eps": 1e-20,
    "attention_bias": False,
    "attention_dropout": 0.0,
    "initializer_range": 0.02,
    "use_cache": True,
    "tie_word_embeddings": False,
    "max_position_embeddings": 1048576,
    "rope_theta": 10000,
    "rope_scaling": {
        "rope_type": "yarn",
        "factor": 16,
        "beta_fast": 32,
        "beta_slow": 1,
        "original_max_position_embeddings": 65536,
    },
    "n_routed_experts": 384,
    "n_shared_experts": 1,
    "num_experts_per_tok": 6,
    "scoring_func": "sqrtsoftplus",
    "topk_method": "noaux_tc",
    "norm_topk_prob": True,
    "routed_scaling_factor": 1.5,
    "sliding_window": 128,
    "compress_ratios": [0, 0] + [2] * 18 + [1] * 20 + [0, 0, 0],
    "compress_rope_theta": 160000,
    "kv_source_layer_ids": [2, 8, 14, 20],
    "index_source_layer_ids": [2, 8, 14, 20, 24, 28, 32, 36],
    "index_n_heads": 32,
    "index_head_dim": 128,
    "index_topk": 512,
    "candidate_source_layer_id": 20,
    "candidate_topk_blocks": 2048,
    "candidate_block_size": 8,
    "hc_mult": 4,
    "hc_sinkhorn_iters": 20,
    "hc_eps": 1e-06,
    "engram_layer_ids": [1, 14],
    "engram_num_embeddings": [384006168, 384016682],
    "engram_max_ngram_size": 4,
    "engram_vocab_size": 16000000,
    "engram_n_heads": 8,
    "engram_head_dim": 256,
    "engram_pad_token_id": 2,
    "engram_compressed_vocab_size": 99092,
    "num_nextn_predict_layers": 3,
    "dspark_block_size": 5,
}


def test_autoconfig_reads_the_released_model_type(tmp_path):
    released_config.register_deepseek_v41_config()
    released_config.register_deepseek_v41_config()  # Registering twice is harmless.
    config = {
        "architectures": ["DeepseekV41ForCausalLM"],
        "model_type": "deepseek_v41",
        "quantization_config": {"quant_method": "fp8", "weight_block_size": [32, 32]},
        "text_config": RELEASED_TEXT_CONFIG,
        "vision_config": {"num_hidden_layers": 32},
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    loaded = AutoConfig.from_pretrained(tmp_path)
    assert loaded.model_type == "deepseek_v41"
    assert loaded.architectures == [released_config.ARCHITECTURE]
    text = released_config.get_text_config(loaded)
    assert released_config.get_field(text, "kv_source_layer_ids") == [2, 8, 14, 20]
    assert released_config.get_field(text, "missing", "default") == "default"
    # A flat config is its own language-model section.
    assert released_config.get_text_config(RELEASED_TEXT_CONFIG) is RELEASED_TEXT_CONFIG


def test_layer_ids_double_into_physical_layers():
    fields = released_config.transformer_fields(RELEASED_TEXT_CONFIG)
    assert fields["num_layers"] == 80
    ratios = fields["csa_compress_ratios"]
    assert len(ratios) == 80 and not any(ratios[1::2])
    assert ratios[::2] == [0, 0] + [2] * 18 + [1] * 20
    assert fields["csa2_kv_source_layers"] == [4, 16, 28, 40]
    assert fields["csa2_index_source_layers"] == [4, 16, 28, 40, 48, 56, 64, 72]
    assert fields["csa2_candidate_source_layer"] == 40
    assert fields["engram_layers"] == [2, 28]


def test_architecture_fields_follow_the_release():
    fields = released_config.transformer_fields(RELEASED_TEXT_CONFIG)
    expected = dict(
        hidden_size=5120,
        num_attention_heads=64,
        layernorm_epsilon=1e-20,
        q_lora_rank=1280,
        v_head_dim=512,
        qk_pos_emb_head_dim=64,
        output_projection_groups=8,
        output_projection_lora_rank=1024,
        attention_rotary_base=10000.0,
        csa_compress_rotary_base=160000.0,
        rotary_scaling_factor=16.0,
        original_max_position_embeddings=65536,
        csa_window_size=128,
        csa2_candidate_topk_blocks=2048,
        csa2_candidate_block_size=8,
        dsa_indexer_n_heads=32,
        dsa_indexer_head_dim=128,
        dsa_indexer_topk=512,
        enable_mhc_connections=False,
        mhc_num_residual_streams=4,
        mhc_sinkhorn_iterations=20,
        mhc_epsilon=1e-6,
        num_moe_experts=384,
        moe_router_topk=6,
        moe_ffn_hidden_size=2304,
        moe_shared_expert_intermediate_size=2304,
        moe_router_score_function="sqrtsoftplus",
        moe_router_topk_scaling_factor=1.5,
        moe_router_enable_expert_bias=True,
        moe_num_hash_layers=0,
        activation_func_clamp_value=10.0,
        gated_linear_unit=True,
        params_dtype=torch.bfloat16,
        engram_table_vocab_size=16000000,
        engram_max_ngram_size=4,
        engram_n_heads=8,
        engram_head_dim=256,
        engram_pad_token_id=2,
        engram_compressed_vocab_size=99092,
        mtp_num_layers=None,
    )
    assert {name: fields[name] for name in expected} == expected
    assert fields["activation_func"] is torch.nn.functional.silu


def test_optional_sections_can_be_absent():
    text = dict(RELEASED_TEXT_CONFIG, candidate_source_layer_id=-1, swiglu_limit=0.0)
    for name in list(text):
        if name.startswith("engram_"):
            del text[name]
    fields = released_config.transformer_fields(text)
    assert fields["csa2_candidate_source_layer"] is None
    assert fields["activation_func_clamp_value"] is None
    assert fields["engram_layers"] is None

    with pytest.raises(ValueError, match="compress_ratios"):
        released_config.transformer_fields(dict(text, compress_ratios=[0, 2]))


def test_released_text_config_inverts_the_translation():
    fields = released_config.transformer_fields(RELEASED_TEXT_CONFIG)
    model_config = SimpleNamespace(**fields, vocab_size=129280, seq_length=1048576)
    rebuilt = released_config.released_text_config(model_config)

    # The text model builds no DSpark layers, whose ratios the release appends.
    assert rebuilt.pop("num_nextn_predict_layers") == 0
    assert rebuilt.pop("compress_ratios") == RELEASED_TEXT_CONFIG["compress_ratios"][:40]
    # The table row counts are recomputed from the hash layout.
    assert rebuilt["engram_num_embeddings"] == [384006168, 384016682]
    assert rebuilt == {name: RELEASED_TEXT_CONFIG[name] for name in rebuilt}
