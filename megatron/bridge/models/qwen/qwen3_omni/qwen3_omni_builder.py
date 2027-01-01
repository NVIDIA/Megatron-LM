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

"""Qwen3-Omni Thinker construction."""

from megatron.bridge.models.common.hybrid.hybrid_builder import BridgeHybridModelBuilder
from megatron.bridge.models.qwen.qwen35.modeling.hybrid_model import qwen35_vl_hybrid_stack_spec
from megatron.bridge.models.qwen.qwen35.modeling.model_config import prepare_qwen35_pipeline_config
from megatron.core.process_groups_config import ProcessGroupCollection

from .modeling.model import Qwen3OmniThinker
from .modeling.thinker import ThinkerMoELayer


class Qwen3OmniBuilder(BridgeHybridModelBuilder):
    """Build the complete single-stage Thinker before loading weights."""

    def build_model(
        self,
        pg_collection: ProcessGroupCollection,
        pre_process=None,
        post_process=None,
        vp_stage=None,
    ) -> Qwen3OmniThinker:
        """Build the single-stage Thinker with a shared multimodal rotation path."""
        cfg = prepare_qwen35_pipeline_config(self._model_config)
        if cfg.pipeline_model_parallel_size != 1 or vp_stage is not None:
            raise NotImplementedError("DeepStack pipeline handoff is not implemented")
        spec = qwen35_vl_hybrid_stack_spec()
        spec.submodules.moe_layer.module = ThinkerMoELayer
        model = Qwen3OmniThinker(
            cfg.transformer,
            spec,
            cfg.vocab_size,
            cfg.seq_length,
            thinker_config=cfg.thinker_config,
            rotary_percent=cfg.rotary_percent,
            rotary_base=cfg.rotary_base,
            hybrid_layer_pattern=cfg.hybrid_layer_pattern,
            pg_collection=pg_collection,
            pre_process=True if pre_process is None else pre_process,
            post_process=True if post_process is None else post_process,
            parallel_output=cfg.parallel_output,
            # Merge all modalities before scattering across the TP group.
            scatter_embedding_sequence_parallel=False,
        )

        # THD positions already follow the CP layout of the local decoder input.
        # With CP=1 the rotary embedding has no partitioning to do.
        model.rotary_pos_emb.is_thd_format = True
        return model
