# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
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

"""Qwen3-Omni understanding stage with a Hybrid language stack."""

from copy import deepcopy

from megatron.bridge.models.qwen.qwen3.modeling.attention import Qwen3VLSelfAttention
from megatron.bridge.models.qwen.qwen3.modeling.transformer_config import get_vision_model_config
from megatron.bridge.models.qwen.qwen3.modeling.utils import PatchMergerSubmodules
from megatron.bridge.models.qwen.qwen3.modeling.vision_model import Qwen3VLVisionModel
from megatron.core.extensions.transformer_engine import (
    TEColumnParallelLinear,
    TENorm,
    TERowParallelLinear,
)
from megatron.core.models.vision.vit_layer_specs import get_vit_layer_with_transformer_engine_spec

from .media import VisualFeatures, merge_media
from .thinker import ThinkerLanguageModel


def _vision_config(hf_config, decoder):
    # TE attention backend flags are shared by all models in the process.
    vision = get_vision_model_config(hf_config, megatron_config=decoder)
    vision.params_dtype = decoder.params_dtype
    vision.bf16 = decoder.bf16
    vision.fp16 = decoder.fp16
    vision.perform_initialization = decoder.perform_initialization
    vision.attention_backend = decoder.attention_backend
    vision.flash_attention_version = decoder.flash_attention_version
    return vision


class Qwen3OmniThinker(ThinkerLanguageModel):
    """Merge visual and audio features before the language model processes the stream."""

    def __init__(self, *args, thinker_config, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # Import only when building a multimodal model. The weight registry itself
        # is usable without loading any Transformers model implementation.
        from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import (
            Qwen3OmniMoeAudioEncoder,
        )

        config = deepcopy(thinker_config)
        self.image_id = config.image_token_id
        self.video_id = config.video_token_id
        self.audio_id = config.audio_token_id
        vision = _vision_config(config.vision_config, self.config)
        layers = get_vit_layer_with_transformer_engine_spec()
        layers.submodules.self_attention.module = Qwen3VLSelfAttention
        merger = PatchMergerSubmodules(
            patch_norm=TENorm, linear_fc1=TEColumnParallelLinear, linear_fc2=TERowParallelLinear
        )
        self.vision_model = Qwen3VLVisionModel(
            vision, layers, merger, pg_collection=self.pg_collection
        )
        self.audio_tower = Qwen3OmniMoeAudioEncoder._from_config(config.audio_config)
        self.vision_model.to(dtype=self.config.params_dtype)
        self.audio_tower.to(dtype=self.config.params_dtype)

    def _vision(self, pixels, grid):
        if (pixels is None) != (grid is None):
            raise ValueError("Expected both visual patches and their temporal/spatial grid")
        if pixels is None:
            return None
        pooled, deepstack = self.vision_model(pixels.to(self.config.params_dtype), grid_thw=grid)
        return VisualFeatures(pooled, tuple(deepstack))

    def _audio(self, features, mask):
        if (features is None) != (mask is None):
            raise ValueError("Expected both audio features and their frame mask")
        if features is None:
            return None
        frames = features.transpose(1, 2)
        if frames.ndim != 3 or mask.shape != frames.shape[:2]:
            raise ValueError("Expected audio features [batch, mel, time] and mask [batch, time]")
        valid = mask.bool()
        packed = frames[valid].T.to(self.audio_tower.dtype)
        return self.audio_tower(
            packed, feature_lens=valid.sum(-1), return_dict=True
        ).last_hidden_state

    def compose(
        self,
        input_ids,
        *,
        pixel_values=None,
        image_grid_thw=None,
        pixel_values_videos=None,
        video_grid_thw=None,
        input_features=None,
        feature_attention_mask=None,
    ):
        """Produce the full stream and batch-major ordered sparse DeepStack rows."""
        return merge_media(
            input_ids,
            self.embedding.word_embeddings(input_ids),
            image_id=self.image_id,
            video_id=self.video_id,
            audio_id=self.audio_id,
            image=self._vision(pixel_values, image_grid_thw),
            video=self._vision(pixel_values_videos, video_grid_thw),
            audio=self._audio(input_features, feature_attention_mask),
        )

    def forward(
        self,
        input_ids,
        position_ids,
        attention_mask=None,
        *,
        decoder_input=None,
        visual_pos_masks=None,
        deepstack_visual_embeds=None,
        pixel_values=None,
        image_grid_thw=None,
        pixel_values_videos=None,
        video_grid_thw=None,
        input_features=None,
        feature_attention_mask=None,
        output_processor=None,
        output_processor_context=None,
        **kwargs,
    ):
        """Accept raw or composed inputs and return logits or the processor's result.

        Pass the per-rank targets as output_processor_context. The processor receives
        Core's hidden states and output projection. It owns the loss mask and token shift.
        """
        raw = (
            pixel_values,
            image_grid_thw,
            pixel_values_videos,
            video_grid_thw,
            input_features,
            feature_attention_mask,
        )
        if decoder_input is None:
            if visual_pos_masks is not None or deepstack_visual_embeds is not None:
                raise ValueError("Precomputed visual features require decoder_input")
            if self.config.context_parallel_size > 1:
                raise ValueError(
                    "Compose the full input before partitioning it for context parallelism"
                )
            embeddings, visual_pos_masks, deepstack_visual_embeds = self.compose(
                input_ids,
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
                pixel_values_videos=pixel_values_videos,
                video_grid_thw=video_grid_thw,
                input_features=input_features,
                feature_attention_mask=feature_attention_mask,
            )
            decoder_input = embeddings.transpose(0, 1).contiguous()
        elif any(x is not None for x in raw):
            raise ValueError("Cannot mix raw media and decoder_input")
        return super().forward(
            input_ids,
            position_ids,
            attention_mask,
            decoder_input=decoder_input,
            visual_pos_masks=visual_pos_masks,
            deepstack_visual_embeds=deepstack_visual_embeds,
            output_processor=output_processor,
            output_processor_context=output_processor_context,
            **kwargs,
        )
