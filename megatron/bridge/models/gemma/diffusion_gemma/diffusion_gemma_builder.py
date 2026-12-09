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
# (DiffusionGemmaModelProvider.provide).
# Source license: Apache-2.0.

"""Model builder for DiffusionGemma block-diffusion checkpoints.

Megatron Bridge builds DiffusionGemma only through ``DiffusionGemmaModelProvider.provide()``.
``DiffusionGemmaModelBuilder`` constructs the same ``DiffusionGemmaModel`` from a
``DiffusionGemmaModelConfig``: the Gemma 4 vision-language model (the Hugging Face vision encoder,
then the Gemma 4 MoE language model from the text builder) plus the decoder's self-conditioning
block.
"""

from functools import partial

from megatron.bridge.models.gemma.diffusion_gemma.diffusion_gemma_config import (
    DiffusionGemmaModelConfig,
)
from megatron.bridge.models.gemma.diffusion_gemma.modeling_diffusion_gemma.model import (
    DiffusionGemmaModel,
)
from megatron.bridge.models.gemma.gemma4_builder import Gemma4ModelBuilder
from megatron.core.pipeline_parallel.utils import (
    is_pp_first_stage,
    is_pp_last_stage,
    is_vp_first_stage,
    is_vp_last_stage,
)
from megatron.core.process_groups_config import ProcessGroupCollection


class DiffusionGemmaModelBuilder(Gemma4ModelBuilder):
    """Combine the Gemma 4 MoE language model, the vision encoder and DiffusionGemma's modules."""

    def build_model(
        self,
        pg_collection: ProcessGroupCollection,
        pre_process: bool | None = None,
        post_process: bool | None = None,
        vp_stage: int | None = None,
    ) -> DiffusionGemmaModel:
        """Build one DiffusionGemma pipeline stage.

        Args:
            pg_collection: Process groups used for distributed construction.
            pre_process: Whether this stage owns the embeddings, the vision encoder and the
                self-conditioning block; defaults to the first pipeline stage.
            post_process: Whether this stage owns the language-model output layer; defaults to the
                last pipeline stage.
            vp_stage: Virtual pipeline stage.

        Returns:
            A DiffusionGemma model stage.

        Raises:
            TypeError: If the builder was given another model config.
            ValueError: If the config has an audio encoder, or ``vision_config`` or ``text_config``
                is unset.
        """
        model_config = self._model_config
        if not isinstance(model_config, DiffusionGemmaModelConfig):
            raise TypeError(
                f"Expected DiffusionGemmaModelConfig, got {type(model_config).__name__}."
            )
        if model_config.audio_config is not None:
            raise ValueError("DiffusionGemma does not support audio inputs")
        if model_config.vision_config is None or model_config.text_config is None:
            raise ValueError(
                "DiffusionGemma vision_config and text_config must be configured before model "
                "construction."
            )

        vp_size = model_config.virtual_pipeline_model_parallel_size
        if pre_process is None:
            pre_process = is_vp_first_stage(
                vp_stage=vp_stage, vp_size=vp_size
            ) and is_pp_first_stage(pg_collection.pp)
        if post_process is None:
            post_process = is_vp_last_stage(
                vp_stage=vp_stage, vp_size=vp_size
            ) and is_pp_last_stage(pg_collection.pp)

        model = DiffusionGemmaModel(
            model_config.transformer,
            pre_process=pre_process,
            post_process=post_process,
            vp_stage=vp_stage,
            build_language_model=partial(super().build_model, pg_collection),
            pg_collection=pg_collection,
        )
        if any(
            (
                model_config.freeze_language_model,
                model_config.freeze_vision_model,
                model_config.freeze_vision_projection,
                model_config.freeze_self_conditioning,
            )
        ):
            model.freeze(
                freeze_language_model=model_config.freeze_language_model,
                freeze_vision_model=model_config.freeze_vision_model,
                freeze_vision_projection=model_config.freeze_vision_projection,
                freeze_self_conditioning=model_config.freeze_self_conditioning,
            )
        return model


__all__ = ["DiffusionGemmaModelBuilder"]
