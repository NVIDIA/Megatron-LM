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

# Adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/98c67c6336235e790d7cd3c5b48b58f8b57baf32/src/megatron/bridge/models/gemma/modules.py
# and https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/98c67c6336235e790d7cd3c5b48b58f8b57baf32/src/megatron/bridge/models/gemma/gemma3_provider.py
# (Gemma3LanguageModelEmbedding, renamed Gemma4LanguageModelEmbedding here, and
# _is_local_attn_layer).
# Source license: Apache-2.0.

"""Modules shared by the Gemma 4 language and vision-language models."""

from torch import Tensor

from megatron.core.models.common.embeddings.language_model_embedding import LanguageModelEmbedding


def extend_instance(obj, mixin):
    """Apply mixins to a class instance after creation"""
    base_cls = obj.__class__
    base_cls_name = obj.__class__.__name__
    obj.__class__ = type(
        base_cls_name, (mixin, base_cls), {}
    )  # mixin needs to go first for our forward() logic to work


class Gemma4LanguageModelEmbedding(LanguageModelEmbedding):
    """Gemma 4 language token embedding.

    Scales the token embeddings by sqrt(hidden_size).
    """

    def forward(self, input_ids: Tensor, position_ids: Tensor, tokentype_ids: int = None) -> Tensor:
        """Calculate the embeddings and scale them by sqrt(hidden_size)."""
        embeddings = super().forward(input_ids, position_ids, tokentype_ids)
        embeddings = embeddings * (self.config.hidden_size**0.5)
        return embeddings


def _is_local_attn_layer(layer_number: int, layer_pattern: tuple[int, int] | list[str]) -> bool:
    if layer_pattern and isinstance(layer_pattern[0], str):
        return layer_pattern[layer_number - 1] == "sliding_attention"
    local_layer_count = int(layer_pattern[0])
    pattern_size = local_layer_count + int(layer_pattern[1])
    return (layer_number - 1) % pattern_size < local_layer_count
