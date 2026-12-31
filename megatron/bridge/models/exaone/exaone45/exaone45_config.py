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

# Adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/98c67c6336235e790d7cd3c5b48b58f8b57baf32/src/megatron/bridge/models/exaone/exaone45/exaone45_config.py
# Source license: Apache-2.0.

"""Builder-backed model config for EXAONE 4.5 vision-language models.

The language half is the EXAONE 4.0 Post-LN decoder with hybrid sliding-window attention and an
optional MTP layer, configured with the same fields as a ``BridgeGPTModelConfig``. The
vision-language settings live on the outer config; ``Exaone45ModelBuilder`` combines the decoder
with the EXAONE 4.5 vision encoder.
"""

from dataclasses import dataclass
from typing import Any, ClassVar, Literal

from megatron.bridge.models.common.gpt.model_config import BridgeGPTModelConfig


@dataclass(kw_only=True)
class Exaone45ModelConfig(BridgeGPTModelConfig):
    """Builder config for EXAONE 4.5 vision-language models.

    ``vision_config`` holds the Hugging Face vision config. ``language_max_sequence_length`` is the
    Hugging Face text config's ``max_position_embeddings``.
    """

    builder: ClassVar[str] = (
        "megatron.bridge.models.exaone.exaone45.exaone45_builder.Exaone45ModelBuilder"
    )

    position_embedding_type: Literal["learned_absolute", "rope", "mrope", "yarn", "none"] = "rope"
    scatter_embedding_sequence_parallel: bool = False

    vision_config: Any = None
    """Hugging Face ``Exaone4_5_VisionConfig``."""

    image_token_id: int = 67
    video_token_id: int = 68
    vision_token_id: int = 67
    vision_start_token_id: int = 73
    vision_end_token_id: int = 74
    bos_token_id: int = 1
    eos_token_id: int = 53
    spatial_merge_size: int = 2

    language_max_sequence_length: int = 131072
    """Language model ``max_position_embeddings`` from the Hugging Face text config."""

    freeze_language_model: bool = False
    freeze_vision_model: bool = False
    freeze_vision_projection: bool = False
    freeze_mtp_model: bool = False

    def as_dict(self) -> dict[str, Any]:
        """Serialize the config, leaving the Hugging Face vision config as a config object.

        Transformers configs are dataclasses, which the base serializer would write field by field.
        The YAML writer stores Hugging Face configs through their ``to_dict()`` and ``from_dict()``
        instead.
        """
        vision_config = self.vision_config
        self.vision_config = None
        try:
            data = super().as_dict()
        finally:
            self.vision_config = vision_config
        data["vision_config"] = vision_config
        return data

    def finalize(self) -> None:
        """Reject context parallelism, then finalize the GPT config.

        The language decoder uses Megatron Core's local ``DotProductAttention``, which implements no
        context parallelism.

        Raises:
            ValueError: If ``context_parallel_size`` is above 1 or dynamic context parallelism is set.
        """
        transformer = self.transformer
        if transformer.context_parallel_size > 1 or transformer.dynamic_context_parallel:
            raise ValueError(
                "EXAONE 4.5's language model uses local DotProductAttention, which does not support "
                "context parallelism; set context_parallel_size=1 and dynamic_context_parallel=False."
            )
        super().finalize()


__all__ = ["Exaone45ModelConfig"]
