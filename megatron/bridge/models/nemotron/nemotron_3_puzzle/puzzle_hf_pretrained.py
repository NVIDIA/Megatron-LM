# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Offline Hugging Face metadata for the Nemotron Labs 3 Puzzle 75B-A9B release.

Architecture source:
https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-3-Puzzle-75B-A9B-BF16/blob/7cd7fa01bab578cb4e8bde6ebba5e869afa1752d/config.json
"""

from transformers import AutoConfig, PretrainedConfig
from transformers.models.auto.configuration_auto import CONFIG_MAPPING


class NemotronHPuzzleConfig(PretrainedConfig):
    """Read the release's per-block settings without importing checkpoint code."""

    model_type = "nemotron_h_puzzle"


if NemotronHPuzzleConfig.model_type not in CONFIG_MAPPING:
    AutoConfig.register(NemotronHPuzzleConfig.model_type, NemotronHPuzzleConfig)


def puzzle_75b_a9b_config() -> NemotronHPuzzleConfig:
    """Return a fresh local config for training from scratch, with no Hub access."""

    def mamba():
        return {"block_type": "mamba"}

    def attention():
        return {"block_type": "attention"}

    def moe(width: int, topk: int):
        return {"block_type": "moe", "moe_intermediate_size": width, "num_experts_per_tok": topk}

    blocks = [
        mamba(),  # Decoder layers 0-8.
        moe(1280, 4),
        mamba(),
        moe(1280, 8),
        mamba(),
        moe(1280, 10),
        mamba(),
        attention(),
        moe(1280, 8),
        mamba(),  # 9-17.
        moe(1280, 8),
        mamba(),
        moe(1280, 8),
        mamba(),
        moe(1280, 12),
        mamba(),
        attention(),
        moe(1280, 8),
        mamba(),  # 18-26.
        moe(1280, 10),
        mamba(),
        moe(1280, 8),
        mamba(),
        moe(2688, 12),
        mamba(),
        attention(),
        moe(1536, 14),
        mamba(),  # 27-37.
        moe(2688, 12),
        mamba(),
        moe(1536, 12),
        mamba(),
        moe(1536, 12),
        mamba(),
        moe(2688, 12),
        mamba(),
        attention(),
        moe(2688, 12),
        mamba(),  # 38-48.
        moe(2688, 12),
        mamba(),
        moe(1536, 10),
        mamba(),
        moe(2688, 12),
        mamba(),
        moe(2688, 12),
        mamba(),
        attention(),
        moe(1792, 12),
        mamba(),  # 49-59.
        moe(1792, 14),
        mamba(),
        moe(1280, 10),
        mamba(),
        moe(1280, 10),
        mamba(),
        moe(1280, 12),
        mamba(),
        attention(),
        moe(1280, 8),
        mamba(),  # 60-70.
        moe(1280, 12),
        mamba(),
        moe(1280, 10),
        mamba(),
        moe(1280, 8),
        mamba(),
        moe(1280, 8),
        mamba(),
        attention(),
        moe(1280, 10),
        mamba(),  # 71-79.
        moe(1280, 10),
        mamba(),
        moe(1280, 10),
        mamba(),
        moe(1280, 12),
        mamba(),
        attention(),
        moe(1280, 12),
        mamba(),  # 80-87.
        moe(1280, 14),
        mamba(),
        moe(1280, 16),
        mamba(),
        moe(1792, 18),
        mamba(),
        moe(2048, 18),
    ]
    return NemotronHPuzzleConfig(
        architectures=["NemotronHPuzzleForCausalLM"],
        block_configs=blocks,
        mtp_block_configs=[attention(), moe(2688, 22)],
        mtp_layers_block_type=["attention", "moe"],
        num_nextn_predict_layers=1,
        vocab_size=131072,
        hidden_size=4096,
        intermediate_size=21504,
        num_attention_heads=32,
        num_key_value_heads=2,
        head_dim=128,
        mamba_num_heads=128,
        mamba_head_dim=64,
        ssm_state_size=96,
        n_groups=8,
        max_position_embeddings=262144,
        layer_norm_epsilon=1e-5,
        tie_word_embeddings=False,
        use_bias=False,
        attention_bias=False,
        initializer_range=0.02,
        attention_dropout=0.0,
        hidden_dropout=0.0,
        n_routed_experts=512,
        routed_scaling_factor=5.0,
        n_group=1,
        topk_group=1,
        moe_latent_size=1024,
        moe_shared_expert_intermediate_size=5376,
        dtype="bfloat16",
    )
