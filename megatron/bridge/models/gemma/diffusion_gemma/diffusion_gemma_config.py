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
the bridge read, plus the block-diffusion training objective's settings (``diffusion_*``), which
``diffusion_gemma_step.forward_step`` reads. The objective settings are not exported to Hugging Face.
"""

from dataclasses import dataclass
from typing import ClassVar

from megatron.bridge.models.common.transformer_config import TransformerConfig
from megatron.bridge.models.gemma.gemma_vl.gemma4_vl_config import (
    Gemma4VLModelConfig,
    Gemma4VLTransformerConfig,
)


@dataclass
class DiffusionGemmaTransformerConfig(Gemma4VLTransformerConfig):
    """Gemma 4 vision-language MoE decoder fields plus DiffusionGemma's image attention."""

    global_image_bidirectional_attention: bool = True
    """Let the tokens of an image attend to each other in global layers too, not only in sliding
    ones. The DiffusionGemma encoder attends to images this way."""

    final_logit_softcapping_in_fp32: bool = True
    """Softcap float32 logits, as Hugging Face DiffusionGemma does."""

    per_layer_type_attention_mask: bool = True
    """Core attention reads a ``[B, 2, S, S]`` mask as one complete mask per layer type (sliding,
    then full), applied as given. ``DiffusionGemmaModel.forward()`` passes one."""

    def finalize(self) -> None:
        """Reject what the single-pass forward does not implement, then validate."""
        if self.pipeline_model_parallel_size > 1 or self.context_parallel_size > 1:
            raise ValueError(
                "DiffusionGemma supports neither pipeline nor context parallelism: its forward "
                "runs the whole layer stack over one [prompt | canvas] sequence."
            )
        balancing = self.moe_router_load_balancing_type
        balancing = balancing if isinstance(balancing, list) else [balancing]
        coupled = sorted({"sinkhorn", "quantile_balancing"}.intersection(balancing))
        if self.moe_expert_capacity_factor is not None or coupled:
            setting = (
                f"moe_router_load_balancing_type={coupled}"
                if coupled
                else "moe_expert_capacity_factor (token dropping)"
            )
            raise ValueError(
                f"DiffusionGemma does not support {setting}: its forward routes the prompt, the "
                "clean targets and the noisy canvas through each MoE layer together, so each "
                "token's experts must not depend on the other tokens, or the targets would change "
                "the noisy canvas's outputs."
            )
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

    diffusion_loss_variant: str = "base-sft"
    """Denoising objective: base-sft, reweighted-ce, loo-ce or reweighted-loo-ce (see loss.py)."""

    diffusion_noise_min: float = 1e-3
    diffusion_noise_max: float = 1.0 - 1e-3
    """Range of the per-example diffusion time t; each target token is replaced with probability t."""

    diffusion_weight_clip: float | None = None
    """Upper bound on the reweighted variants' time weight, which grows as 1 / (1 - t)."""

    diffusion_self_conditioning_prob: float = 0.0
    """Probability that an example is denoised with self-conditioning: its gradient pass reads the
    canvas logits of a detached first pass. As in DiffusionGemma's reference SFT, each example draws
    its own coin, and the first pass runs whenever the probability is positive, so every rank runs
    the same forwards."""

    diffusion_self_conditioning_shared_draw: bool = False
    """Draw one coin per microbatch, shared by every rank that runs the forward's collectives
    together, and skip the first pass when it says no. Each example keeps the configured probability
    and the skipped passes save their cost, but the examples of a microbatch (with one microbatch per
    rank, a whole step) share the outcome, which adds step-to-step gradient variance."""

    diffusion_decoder_loss_weight: float = 1.0
    diffusion_encoder_loss_weight: float = 1.0
    """Weights of the denoising loss and of the encoder's next-token loss on the clean target."""


__all__ = ["DiffusionGemmaModelConfig", "DiffusionGemmaTransformerConfig"]
