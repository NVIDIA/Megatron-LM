# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Expand Puzzle block descriptors into first-class HybridModel layers."""

from megatron.bridge.models.nemotron.nemotron_3_puzzle.puzzle_config import (
    Nemotron3PuzzleModelConfig,
)
from megatron.core.models.hybrid import HybridLayerEntry, MTPSplit
from megatron.core.ssm.mamba_layer_config import MambaLayerConfig
from megatron.core.transformer.attention_layer_config import AttentionLayerConfig
from megatron.core.transformer.moe.moe_layer_config import MoELayerConfig
from megatron.core.transformer.transformer_config import TransformerConfig


def build_puzzle_layer_config_list(config: Nemotron3PuzzleModelConfig) -> list[HybridLayerEntry]:
    """Inherit finalized runtime settings separately for each decoder and MTP layer."""
    layer_types = {
        "mamba": MambaLayerConfig,
        "attention": AttentionLayerConfig,
        "moe": MoELayerConfig,
    }

    def layer(block: dict) -> TransformerConfig:
        result = layer_types[block["block_type"]].from_config(config.transformer)
        if isinstance(result, MoELayerConfig):
            result.moe_ffn_hidden_size = block["moe_intermediate_size"]
            result.moe_router_topk = block["num_experts_per_tok"]
        return result

    return [*map(layer, config.block_configs), MTPSplit, *map(layer, config.mtp_block_configs)]
