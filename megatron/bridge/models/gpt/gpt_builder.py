# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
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

# Adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/98c67c6336235e790d7cd3c5b48b58f8b57baf32/src/megatron/bridge/models/gpt/gpt_builder.py
# Source license: Apache-2.0.

"""GPT builder shared by the Bridge families that build on Megatron Core's GPTModel."""

import copy
import inspect

from megatron.core.extensions.transformer_engine import TEDotProductAttention
from megatron.core.models.gpt import GPTModel
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer import ModuleSpec
from megatron.core.transformer.dot_product_attention import (
    DotProductAttention as MCoreDotProductAttention,
)
from megatron.core.transformer.enums import AttnBackend
from megatron.core.transformer.transformer_block import TransformerBlockSubmodules
from megatron.training.models.gpt import GPTModelBuilder as MCoreGPTModelBuilder
from megatron.training.models.gpt import default_layer_spec as mcore_default_layer_spec


class GPTModelBuilder(MCoreGPTModelBuilder):
    """GPT builder that applies ``attention_backend=local`` to decoder block specs too.

    Megatron-LM's builder swaps Transformer Engine core attention for local attention only when
    the layer spec is a single ``ModuleSpec``. This builder also swaps it in every layer of a
    ``TransformerBlockSubmodules`` spec, which the MoE and per-layer specs produce.
    """

    def build_model(
        self,
        pg_collection: ProcessGroupCollection,
        pre_process: bool | None = None,
        post_process: bool | None = None,
        vp_stage: int | None = None,
    ) -> GPTModel:
        """Build a GPT stage, using local core attention in block specs when requested."""
        model_config = self._model_config
        if model_config.attention_backend != AttnBackend.local:
            return super().build_model(pg_collection, pre_process, post_process, vp_stage)

        configured_spec = model_config.transformer_layer_spec
        model_config.transformer_layer_spec = self._local_attention_block_spec(vp_stage)
        try:
            return super().build_model(pg_collection, pre_process, post_process, vp_stage)
        finally:
            model_config.transformer_layer_spec = configured_spec

    def _local_attention_block_spec(
        self, vp_stage: int | None
    ) -> ModuleSpec | TransformerBlockSubmodules:
        """Resolve the layer spec once, replacing TE core attention with local attention in a block spec."""
        model_config = self._model_config
        spec = model_config.transformer_layer_spec
        if spec is None:
            spec = mcore_default_layer_spec(model_config, vp_stage)
        elif not isinstance(spec, ModuleSpec) and callable(spec):
            if "vp_stage" in inspect.signature(spec).parameters:
                spec = spec(model_config, vp_stage=vp_stage)
            else:
                spec = spec(model_config)
        if not isinstance(spec, TransformerBlockSubmodules):
            return spec

        spec = copy.deepcopy(spec)
        for layer_spec in spec.layer_specs:
            self_attention = getattr(layer_spec.submodules, "self_attention", None)
            attention_submodules = getattr(self_attention, "submodules", None)
            if getattr(attention_submodules, "core_attention", None) is TEDotProductAttention:
                attention_submodules.core_attention = MCoreDotProductAttention
        return spec


__all__ = ["GPTModelBuilder"]
