# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/98c67c6336235e790d7cd3c5b48b58f8b57baf32/src/megatron/bridge/models/minicpmo/minicpmo_config.py
# Source license: Apache-2.0.
"""Builder configuration for MiniCPM-o's understanding stage."""

from dataclasses import dataclass, field
from typing import Any, ClassVar

from megatron.bridge.models.common.gpt.model_config import BridgeGPTModelConfig


@dataclass(kw_only=True)
class MiniCPMOModelConfig(BridgeGPTModelConfig):
    """Qwen3 language config plus the original MiniCPM-o perception config.

    Remote checkpoint code must be explicitly trusted before model construction.
    Encoder and projector freezing are independent of language-model training.
    """

    builder: ClassVar[str] = "megatron.bridge.models.minicpmo.minicpmo_builder.MiniCPMOModelBuilder"

    minicpmo_config: dict[str, Any] = field(default_factory=dict)
    """The checkpoint's Hugging Face config for the understanding stage (TTS and streaming input
    off). The builder creates the perception modules from it, and export writes it back."""

    trust_remote_code: bool = False
    """Whether model construction may run the checkpoint's own code, which defines the vision and
    audio modules. AutoBridge sets it from its own ``trust_remote_code``, also when it loads a
    converted checkpoint."""

    freeze_language_model: bool = False
    """Freeze the Qwen3 language decoder, including its embedding and output layer."""

    freeze_vision_model: bool = True
    """Freeze the vision encoder (``vpm``)."""

    freeze_audio_model: bool = True
    """Freeze the Whisper audio encoder (``apm``)."""

    freeze_vision_projection: bool = True
    """Freeze the resampler that projects vision features to the language model (``resampler``)."""

    freeze_audio_projection: bool = True
    """Freeze the audio features' projection to the language model (``audio_projection_layer``)."""
