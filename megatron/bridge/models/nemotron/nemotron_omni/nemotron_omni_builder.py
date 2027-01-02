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

# Adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/c9451327102e19cffb8f7702425160e37e78c9d5/src/megatron/bridge/models/nemotron_omni/nemotron_omni_builder.py
# Source license: Apache-2.0.

"""Nemotron Omni builder: the Super VL model plus the Parakeet sound encoder and its projector."""

import copy
from types import SimpleNamespace
from typing import Any

from megatron.bridge.models.nemotron.nemotron_3_5_super_vl.modeling.modeling_super_vl import (
    Nemotron35SuperVLModel,
)
from megatron.bridge.models.nemotron.nemotron_3_5_super_vl.super_vl_builder import (
    Nemotron35SuperVLModelBuilder,
    _get_transformer_engine_projection_submodules,
)
from megatron.bridge.models.nemotron.nemotron_omni.nemotron_omni_config import (
    NemotronOmniModelConfig,
)
from megatron.core.models.vision.multimodal_projector import MultimodalProjector
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer.transformer_config import TransformerConfig


def _make_sound_projection_config(
    settings: Any, language_cfg: TransformerConfig
) -> TransformerConfig:
    """Build the sound projection config (mirrors the vision projection config).

    Args:
        settings: Nemotron Omni model config carrying the projector width.
        language_cfg: Finalized language transformer config; it is not modified.

    Returns:
        The sound projection config.
    """
    sound_proj_cfg = copy.deepcopy(language_cfg)
    sound_proj_cfg.sequence_parallel = False
    sound_proj_cfg.context_parallel_size = 1
    sound_proj_cfg.tp_comm_overlap = False
    sound_proj_cfg.recompute_granularity = None
    sound_proj_cfg.recompute_method = None
    sound_proj_cfg.recompute_num_layers = None
    sound_proj_cfg.ffn_hidden_size = settings.sound_projection_hidden_size
    sound_proj_cfg.bias_activation_fusion = False
    sound_proj_cfg.pipeline_model_parallel_size = 1
    return sound_proj_cfg


def _make_sound_encoder(settings: Any):
    """Build the Parakeet sound encoder from the ``sound_config`` dict.

    Args:
        settings: Nemotron Omni model config carrying the sound settings.

    Returns:
        The ``BridgeSoundEncoder``.
    """
    # Transformers' Parakeet modules are imported only when a sound encoder is built.
    from megatron.bridge.models.nemotron.nemotron_omni.modeling.sound_encoder import (
        BridgeSoundEncoder,
    )

    sc = settings.sound_config
    config = SimpleNamespace(
        hidden_size=sc["hidden_size"],
        num_hidden_layers=sc["num_hidden_layers"],
        num_attention_heads=sc["num_attention_heads"],
        intermediate_size=sc["intermediate_size"],
        num_mel_bins=sc["num_mel_bins"],
        subsampling_factor=sc["subsampling_factor"],
        conv_kernel_size=sc.get("conv_kernel_size", 9),
        use_bias=sc.get("convolution_bias", False),
        sound_model_type=settings.sound_model_type,
        sound_pad_to_clip_duration=False,
        sound_batch_split=1,
    )
    return BridgeSoundEncoder(config)


class NemotronOmniModelBuilder(Nemotron35SuperVLModelBuilder):
    """Combine the Super VL model with the optional Parakeet sound encoder and its projector."""

    def build_model(
        self,
        pg_collection: ProcessGroupCollection,
        pre_process: bool | None = None,
        post_process: bool | None = None,
        vp_stage: int | None = None,
    ) -> Nemotron35SuperVLModel:
        """Build one Nemotron Omni pipeline stage.

        Args:
            pg_collection: Process groups used for distributed construction.
            pre_process: Whether this stage owns the embeddings.
            post_process: Whether this stage owns the language-model output layer.
            vp_stage: Optional virtual pipeline stage index.

        Returns:
            A Nemotron Omni model stage. The media encoders and projectors live on the first
            pipeline stage.

        Raises:
            TypeError: If the builder was given another model config.
        """
        model_config = self._model_config
        if not isinstance(model_config, NemotronOmniModelConfig):
            raise TypeError(f"Expected NemotronOmniModelConfig, got {type(model_config).__name__}.")

        # Derive the projector config from the language config before the model is built.
        sound_projection_config = (
            _make_sound_projection_config(model_config, model_config.transformer)
            if model_config.has_sound
            else None
        )
        model = super().build_model(
            pg_collection, pre_process=pre_process, post_process=post_process, vp_stage=vp_stage
        )
        model.sound_token_index = model_config.sound_context_token_id
        if model_config.has_sound and model.add_encoder:
            # The model registers the sound modules after the language model, the vision
            # encoder and the vision projector, as when they are passed to its constructor.
            model.sound_model = _make_sound_encoder(model_config)
            model.sound_projection = MultimodalProjector(
                config=sound_projection_config,
                submodules=_get_transformer_engine_projection_submodules(),
                projector_type="mlp",
                input_size=model_config.sound_hidden_size,
                tp_group=pg_collection.tp,
            )
            # Conversion builds without Float16Module, and the HF sound encoder starts in FP32.
            model.sound_model.to(dtype=model_config.params_dtype)

        if model_config.freeze_sound_encoder or model_config.freeze_sound_projection:
            model.freeze(
                freeze_sound_model=model_config.freeze_sound_encoder,
                freeze_sound_projection=model_config.freeze_sound_projection,
            )
        return model


__all__ = ["NemotronOmniModelBuilder"]
