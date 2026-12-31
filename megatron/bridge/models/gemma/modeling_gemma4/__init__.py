# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Gemma 4 text modeling: Dense and MoE layer specs, attention, rotary embeddings and helpers."""

# Megatron Bridge checkpoints name the MoE layer spec in run_config.yaml by this package path:
# megatron.bridge.models.gemma.modeling_gemma4.gemma4_block_spec.
from megatron.bridge.models.gemma.modeling_gemma4.model import gemma4_block_spec

__all__ = ["gemma4_block_spec"]
