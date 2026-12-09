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

# Adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/98c436ee3a9a484643e40cc6814dcd1e531073ef/src/megatron/bridge/models/diffusion_gemma/diffusion_gemma_provider.py
# Source license: Apache-2.0.

"""Builder-backed model config for DiffusionGemma block-diffusion checkpoints.

Megatron Bridge builds DiffusionGemma only through ``DiffusionGemmaModelProvider``, which extends
the Gemma 4 vision-language MoE provider. This config is the builder-backed counterpart: the
Gemma 4 vision-language MoE config plus the DiffusionGemma fields that the model, its builder and
the bridge read. The provider's diffusion training-objective settings (``diffusion_*``) belong to
Megatron Bridge's training step and are not part of this config.
"""

from dataclasses import dataclass
from typing import ClassVar

from megatron.bridge.models.common.transformer_config import TransformerConfig
from megatron.bridge.models.gemma.gemma_vl.gemma4_vl_config import (
    Gemma4VLModelConfig,
    Gemma4VLTransformerConfig,
)


def validate_diffusion_gemma_recompute(config: TransformerConfig) -> None:
    """Reject activation recompute that replays core attention in the backward pass.

    The decoder attends to the encoder's keys and values through core-attention hooks that
    ``DiffusionGemmaModel`` installs only for the decoder's forward pass. Full recompute and
    selective ``core_attn`` recompute replay core attention in the backward pass, after those hooks
    are removed, so the replay attends to the canvas alone and the gradients are wrong. Full
    recompute also runs each layer's forward under ``torch.no_grad()``, so the encoder keys and
    values the model captures for the decoder carry no autograd history.

    Args:
        config: The transformer config to check.

    Raises:
        ValueError: If the config enables full recompute or selective ``core_attn`` recompute.
    """
    # Megatron Core recomputes core_attn when selective recompute names no modules.
    recompute_modules = (
        ["core_attn"] if config.recompute_modules is None else config.recompute_modules
    )
    if config.recompute_granularity == "full":
        mode = "recompute_granularity='full'"
    elif config.recompute_granularity == "selective" and "core_attn" in recompute_modules:
        mode = "selective core_attn recompute"
    else:
        return
    raise ValueError(
        f"DiffusionGemma does not support {mode}: the backward pass would replay core attention "
        "without the encoder keys and values the decoder attends to. Use selective recompute "
        "without core_attn, or no recompute."
    )


@dataclass
class DiffusionGemmaTransformerConfig(Gemma4VLTransformerConfig):
    """Gemma 4 vision-language MoE decoder fields plus DiffusionGemma's image attention."""

    global_image_bidirectional_attention: bool = True
    """Let the tokens of an image attend to each other in global layers too, not only in sliding
    ones. The DiffusionGemma encoder attends to images this way."""

    def finalize(self) -> None:
        """Reject recompute that replays core attention, then run the Gemma 4 validation."""
        validate_diffusion_gemma_recompute(self)
        super().finalize()


@dataclass(kw_only=True)
class DiffusionGemmaModelConfig(Gemma4VLModelConfig):
    """Builder config for DiffusionGemma block-diffusion checkpoints (26B-A4B).

    The language model is the Gemma 4 MoE text stack that the encoder and the decoder share. The
    Hugging Face checkpoint stores it once under ``model.decoder``.
    """

    builder: ClassVar[str] = (
        "megatron.bridge.models.gemma.diffusion_gemma.diffusion_gemma_builder.DiffusionGemmaModelBuilder"
    )
    transformer_config_class: ClassVar[type[TransformerConfig]] = DiffusionGemmaTransformerConfig

    canvas_length: int = 256
    """Tokens in each block the decoder denoises; exported to the Hugging Face config."""

    freeze_self_conditioning: bool = False
    """Freeze the decoder's self-conditioning block."""


__all__ = ["DiffusionGemmaModelConfig", "DiffusionGemmaTransformerConfig"]
