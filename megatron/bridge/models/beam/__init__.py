# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/98c67c6336235e790d7cd3c5b48b58f8b57baf32/src/megatron/bridge/models/beam/__init__.py
# Source license: Apache-2.0.
from megatron.bridge.models.beam.beam_bridge import BeamBridge
from megatron.bridge.models.beam.beam_builder import BeamModelBuilder
from megatron.bridge.models.beam.beam_config import BeamModelConfig, BeamTransformerConfig
from megatron.bridge.models.beam.beam_mappings import BeamQKVGateMapping
from megatron.bridge.models.beam.modeling_beam.model import (
    AttentionOutputGateBias,
    BeamMLPLayer,
    BeamMoETransformerLayer,
    BeamOutputLayer,
    BeamSelfAttention,
    BeamTopKRouter,
    BeamTransformerLayer,
    beam_hybrid_stack_spec,
    beam_logit_softcapping,
)

__all__ = [
    "AttentionOutputGateBias",
    "BeamOutputLayer",
    "BeamBridge",
    "BeamMLPLayer",
    "BeamModelBuilder",
    "BeamModelConfig",
    "BeamMoETransformerLayer",
    "BeamQKVGateMapping",
    "BeamSelfAttention",
    "BeamTopKRouter",
    "BeamTransformerConfig",
    "BeamTransformerLayer",
    "beam_hybrid_stack_spec",
    "beam_logit_softcapping",
]
