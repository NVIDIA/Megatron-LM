# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/c9451327102e19cffb8f7702425160e37e78c9d5/src/megatron/bridge/models/nemotron_omni/nemotron_omni_config.py
# Source license: Apache-2.0.

"""Builder-backed model config for Nemotron-3 Nano and Super Omni.

The language decoder, the RADIO vision encoder and the vision projector use the
Nemotron 3.5 Super VL settings. This config adds the optional Parakeet sound
encoder and its projector, which ``NemotronOmniModelBuilder`` attaches to the
Super VL model.
"""

from dataclasses import dataclass
from typing import Any, ClassVar

from megatron.bridge.models.nemotron.nemotron_3_5_super_vl.super_vl_config import (
    Nemotron35SuperVLModelConfig,
)


def _validate_sound_settings(settings: Any) -> None:
    """Validate the sound settings that the checkpoint configuration must supply.

    Args:
        settings: Nemotron Omni model config.

    Raises:
        ValueError: If a sound-enabled configuration lacks a positive sound token ID or a sound
            encoder config.
    """
    if settings.has_sound and settings.sound_context_token_id <= 0:
        raise ValueError(
            "Sound-enabled Nemotron Omni requires a positive sound_context_token_id from the checkpoint "
            f"configuration; got {settings.sound_context_token_id}."
        )
    if settings.has_sound and settings.sound_config is None:
        raise ValueError(
            "Sound-enabled Nemotron Omni requires sound_config from the checkpoint configuration."
        )


@dataclass(kw_only=True)
class NemotronOmniModelConfig(Nemotron35SuperVLModelConfig):
    """Builder config for the expanded-sequence Nemotron-3 Nano and Super Omni models.

    The media fields other than sound are those of ``Nemotron35SuperVLModelConfig``.
    """

    builder: ClassVar[str] = (
        "megatron.bridge.models.nemotron.nemotron_omni.nemotron_omni_builder.NemotronOmniModelBuilder"
    )

    has_sound: bool = False
    """Whether the checkpoint has a sound encoder; disabling it omits the encoder and its projector."""

    sound_model_type: str = "parakeet"
    """Model type of the checkpoint's sound encoder config."""

    sound_hidden_size: int = 1024
    """Width of the sound encoder's output features, which is the sound projector's input size."""

    sound_projection_hidden_size: int = 4096
    """Hidden size of the sound projector's MLP."""

    sound_context_token_id: int = 0
    """Token ID that each projected sound feature replaces."""

    sound_config: dict[str, Any] | None = None
    """The checkpoint's Parakeet encoder config, from which the sound encoder is built."""

    freeze_sound_encoder: bool = False
    """Freeze the sound encoder's parameters."""

    freeze_sound_projection: bool = False
    """Freeze the sound projector's parameters."""

    def validate(self) -> None:
        """Check the media, sound and hybrid settings without changing the config."""
        super().validate()
        _validate_sound_settings(self)


__all__ = ["NemotronOmniModelConfig"]
