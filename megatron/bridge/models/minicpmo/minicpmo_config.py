# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/98c67c6336235e790d7cd3c5b48b58f8b57baf32/src/megatron/bridge/models/minicpmo/minicpmo_config.py
# Source license: Apache-2.0.
"""Builder configuration for MiniCPM-o's understanding stage."""

from dataclasses import dataclass, field
from typing import Any, ClassVar

from megatron.bridge.models.common.gpt.model_config import BridgeGPTModelConfig
from megatron.training.config.utils import serialize_value
from megatron.training.models import FreezeConfig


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

    freeze: FreezeConfig | None = field(
        default_factory=lambda: FreezeConfig(target_modules=["perception"])
    )
    """Keep both encoders and their projections frozen during language training."""

    @staticmethod
    def upgrade_cfg_dict(config: dict[str, Any]) -> dict[str, Any]:
        """Translate MiniCPM-o's previously enabled perception flags in saved recipes."""
        fields = {
            "freeze_vision_model": "perception.vpm",
            "freeze_vision_projection": "perception.resampler",
            "freeze_audio_model": "perception.apm",
            "freeze_audio_projection": "perception.audio_projection_layer",
        }
        if fields.keys().isdisjoint(config):
            return BridgeGPTModelConfig.upgrade_cfg_dict(config)
        if "freeze" in config:
            raise ValueError("Do not combine model.freeze with legacy MiniCPM-o freeze flags")
        upgraded = dict(config)
        targets = [path for key, path in fields.items() if upgraded.pop(key, True)]
        if upgraded.pop("freeze_language_model", False):
            targets.append("language_model")
        if targets == list(fields.values()):
            targets = ["perception"]

        upgraded["freeze"] = (
            serialize_value(FreezeConfig(target_modules=targets)) if targets else None
        )
        return upgraded
