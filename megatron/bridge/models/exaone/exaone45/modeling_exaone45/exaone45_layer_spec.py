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
# and https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/98c67c6336235e790d7cd3c5b48b58f8b57baf32/src/megatron/bridge/models/exaone/exaone4/exaone4_provider.py
# Source license: Apache-2.0.

"""EXAONE 4.5 language-model layer and MTP block specifications.

EXAONE 4.5's language model is EXAONE 4.0's pure Post-LayerNorm decoder:
    h = x + Attn(x)            # no pre-norm before attention
    h = PostAttnNorm(h)         # RMSNorm after residual add
    o = h + MLP(h)              # no pre-norm before MLP
    o = PostFFNNorm(o)          # RMSNorm after residual add

This requires a custom layer spec because the standard Megatron GPT spec
assumes Pre-LN (fusing layernorm into the column-parallel linear via
TELayerNormColumnParallelLinear). EXAONE instead needs:
- Plain column-parallel linears for QKV and FC1 (no fused pre-norm)
- Row-parallel linears with post-layernorm for output projection and FC2

The Post-LN implementation reuses the TERowParallelLinearLayerNorm pattern
established by the shared post-normalization layer.
"""

from typing import TYPE_CHECKING

from megatron.bridge.models.common.te_layers import TERowParallelLinearLayerNorm
from megatron.core.extensions.transformer_engine import TEColumnParallelLinear
from megatron.core.fusions.fused_bias_dropout import get_bias_dropout_add
from megatron.core.transformer import TransformerLayer, TransformerLayerSubmodules
from megatron.core.transformer.attention import SelfAttention, SelfAttentionSubmodules
from megatron.core.transformer.dot_product_attention import DotProductAttention
from megatron.core.transformer.enums import AttnMaskType
from megatron.core.transformer.mlp import MLP, MLPSubmodules
from megatron.core.transformer.multi_token_prediction import MultiTokenPredictionBlockSubmodules
from megatron.core.transformer.spec_utils import ModuleSpec
from megatron.core.transformer.transformer_block import TransformerBlockSubmodules
from megatron.core.transformer.transformer_config import TransformerConfig

if TYPE_CHECKING:
    from megatron.bridge.models.exaone.exaone45.exaone45_config import Exaone45ModelConfig


def exaone_45_transformer_layer_spec(
    config: "Exaone45ModelConfig | TransformerConfig",  # noqa: ARG001
) -> ModuleSpec:
    """EXAONE 4.5 language-model layer specification with pure Post-LayerNorm.

    Key differences from standard GPT layer spec:
    - linear_qkv: TEColumnParallelLinear (no fused pre-norm, since no input_layernorm)
    - linear_proj: TERowParallelLinearLayerNorm (post-attention norm)
    - linear_fc1: TEColumnParallelLinear (no fused pre-norm, since no pre_feedforward_layernorm)
    - linear_fc2: TERowParallelLinearLayerNorm (post-feedforward norm)
    - QK layernorm is handled by qk_layernorm=True in TransformerConfig

    Args:
        config: Unused; the layer-wise local and global attention comes from the config's
            ``window_attn_skip_freq`` and ``no_rope_freq``.

    Returns:
        ModuleSpec for an EXAONE 4.5 decoder (and MTP) layer
    """
    return ModuleSpec(
        module=TransformerLayer,
        submodules=TransformerLayerSubmodules(
            self_attention=ModuleSpec(
                module=SelfAttention,
                params={"attn_mask_type": AttnMaskType.causal},
                submodules=SelfAttentionSubmodules(
                    linear_qkv=TEColumnParallelLinear,  # No Pre-LN (pure Post-LN arch)
                    core_attention=DotProductAttention,  # Explicit attention class
                    linear_proj=TERowParallelLinearLayerNorm,  # Post-attention RMSNorm
                ),
            ),
            self_attn_bda=get_bias_dropout_add,
            mlp=ModuleSpec(
                module=MLP,
                submodules=MLPSubmodules(
                    linear_fc1=TEColumnParallelLinear,  # No Pre-LN (pure Post-LN arch)
                    linear_fc2=TERowParallelLinearLayerNorm,  # Post-feedforward RMSNorm
                ),
            ),
            mlp_bda=get_bias_dropout_add,
        ),
    )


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
