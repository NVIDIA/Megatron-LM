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

# Adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/98c67c6336235e790d7cd3c5b48b58f8b57baf32/src/megatron/bridge/models/exaone/exaone45/exaone45_provider.py
# Source license: Apache-2.0.

"""EXAONE 4.5 language-model layer and MTP block specifications."""

from typing import TYPE_CHECKING

from megatron.bridge.models.exaone.exaone4.exaone4_layer_spec import exaone4_layer_spec
from megatron.core.transformer.multi_token_prediction import MultiTokenPredictionBlockSubmodules
from megatron.core.transformer.spec_utils import ModuleSpec
from megatron.core.transformer.transformer_block import TransformerBlockSubmodules
from megatron.core.transformer.transformer_config import TransformerConfig

if TYPE_CHECKING:
    from megatron.bridge.models.exaone.exaone45.exaone45_config import Exaone45ModelConfig


def exaone_45_transformer_layer_spec(
    config: "Exaone45ModelConfig | TransformerConfig",
) -> ModuleSpec:
    """Create an EXAONE 4.5 layer spec backed by the EXAONE Post-LN layer pattern."""
    return exaone4_layer_spec(config)


def exaone_45_mtp_block_spec(
    config: TransformerConfig, vp_stage: int | None = None, pp_rank: int | None = None
) -> MultiTokenPredictionBlockSubmodules | None:
    """Create an MTP block spec that preserves the EXAONE transformer layer.

    ``config`` is the language transformer config: a builder config's nested ``transformer``.
    ``pp_rank`` is this stage's rank in the model's pipeline group, which places the MTP layer.
    """
    if not config.mtp_num_layers:
        return None

    from megatron.core.models.gpt.gpt_layer_specs import get_gpt_mtp_block_spec

    layer_spec = exaone_45_transformer_layer_spec(config)
    block_spec = TransformerBlockSubmodules(layer_specs=[layer_spec])
    return get_gpt_mtp_block_spec(
        config, block_spec, use_transformer_engine=True, vp_stage=vp_stage, pp_rank=pp_rank
    )


__all__ = ["exaone_45_mtp_block_spec", "exaone_45_transformer_layer_spec"]
