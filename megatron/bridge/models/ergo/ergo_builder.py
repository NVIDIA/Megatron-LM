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

"""Ergo ``HybridModel`` builder: FP64 interleaved RoPE and an FP32 embedding."""

from megatron.bridge.models.common.hybrid.hybrid_builder import BridgeHybridModelBuilder
from megatron.bridge.models.ergo.ergo_config import ErgoModelConfig
from megatron.bridge.models.ergo.modeling.rope import ErgoRotaryEmbedding
from megatron.core.models.hybrid.hybrid_model import HybridModel
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer.module import mark_keep_in_fp32


class ErgoModelBuilder(BridgeHybridModelBuilder):
    """Build ``HybridModel`` stages for Ergo.

    Each stage gets :class:`ErgoRotaryEmbedding` (FP64 angles, interleaved) and an FP32 word
    embedding, as in transformers' ``ErgoModel``.
    """

    def __init__(self, model_config: ErgoModelConfig) -> None:
        if not isinstance(model_config, ErgoModelConfig):
            raise TypeError(f"Expected ErgoModelConfig, got {type(model_config).__name__}.")
        super().__init__(model_config)

    def build_model(
        self,
        pg_collection: ProcessGroupCollection,
        pre_process: bool | None = None,
        post_process: bool | None = None,
        vp_stage: int | None = None,
    ) -> HybridModel:
        """Build one pipeline stage of the Ergo decoder (no virtual pipeline stages)."""
        if vp_stage is not None:
            raise ValueError("Ergo does not support virtual pipeline stages.")
        config = self._model_config
        transformer = config.transformer
        model = super().build_model(pg_collection, pre_process, post_process, vp_stage)

        # FIXME: HybridModel ignores rotary_interleaved; once fixed, swap only for the FP64 angles.
        if getattr(model, "rotary_pos_emb", None) is not None:
            model.rotary_pos_emb = ErgoRotaryEmbedding(
                kv_channels=transformer.kv_channels,
                rotary_percent=config.rotary_percent,
                rotary_interleaved=True,
                rotary_base=config.rotary_base,
                use_cpu_initialization=transformer.use_cpu_initialization,
                cp_group=model.pg_collection.cp,
            )

        if model.pre_process:
            weight = model.embedding.word_embeddings.weight
            weight.data = weight.data.float()
            mark_keep_in_fp32(weight)
        return model


__all__ = ["ErgoModelBuilder"]
