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

# Adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/98c67c6336235e790d7cd3c5b48b58f8b57baf32/src/megatron/bridge/models/exaone/exaone_moe/exaone_moe_provider.py
# Source license: Apache-2.0.

"""K-EXAONE decoder and MTP layer specifications.

K-EXAONE builds Megatron Core's GPT layer specs with ``ExaoneMoeDecoderLayer``, which applies each
layer's attention window, RoPE use and SwiGLU clamp from the model's per-layer schedules. The MTP
layer is a dense layer with its own window and RoPE settings.
"""

from copy import copy

from megatron.core.models.gpt.gpt_layer_specs import (
    get_gpt_decoder_block_spec,
    get_gpt_decoder_layer_specs,
)
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer.transformer_block import TransformerBlockSubmodules
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.transformer.transformer_layer import (
    TransformerLayer,
    TransformerLayerSubmodules,
    get_transformer_layer_offset,
)
from megatron.core.utils import get_pg_rank
from megatron.training.models.gpt import GPTModelConfig


def _layer_specific_config(
    config: TransformerConfig, *, layer_idx: int, is_mtp_layer: bool
) -> TransformerConfig:
    """Return a shallow config copy with EXAONE's per-layer settings applied."""
    layer_config = copy(config)

    if is_mtp_layer:
        sliding_windows = getattr(config, "mtp_sliding_windows", None) or []
        layer_types = getattr(config, "mtp_layer_types", None) or []
        swiglu_limits = []
    else:
        sliding_windows = getattr(config, "sliding_windows", None) or []
        layer_types = getattr(config, "layer_types", None) or []
        swiglu_limits = getattr(config, "swiglu_limits", None) or []

    if 0 <= layer_idx < len(sliding_windows):
        sliding_window = int(sliding_windows[layer_idx])
        layer_config.window_size = (sliding_window - 1, 0) if sliding_window > 0 else None
        # ``window_size`` already describes this exact layer, so no additional
        # global skip pattern should be applied by MCore.
        layer_config.window_attn_skip_freq = None
    elif 0 <= layer_idx < len(layer_types) and layer_types[layer_idx] == "full_attention":
        layer_config.window_size = None
        layer_config.window_attn_skip_freq = None

    if 0 <= layer_idx < len(swiglu_limits):
        swiglu_limit = float(swiglu_limits[layer_idx])
        layer_config.activation_func_clamp_value = swiglu_limit if swiglu_limit > 0.0 else None

    if is_mtp_layer and 0 <= layer_idx < len(layer_types):
        # MCore numbers each MTP decoder layer from one, independently of the
        # main decoder. Give its attention module an MTP-specific RoPE pattern
        # with the length required by TransformerConfig validation.
        no_rope = int(layer_types[layer_idx] != "sliding_attention")
        layer_config.no_rope_freq = [no_rope] * config.num_layers

    return layer_config


class ExaoneMoeDecoderLayer(TransformerLayer):
    """Transformer layer that applies EXAONE's per-layer window and SwiGLU settings."""

    def __init__(
        self,
        config: TransformerConfig,
        submodules: TransformerLayerSubmodules,
        layer_number: int = 1,
        hidden_dropout: float | None = None,
        pg_collection: ProcessGroupCollection | None = None,
        vp_stage: int | None = None,
        is_mtp_layer: bool = False,
        add_layer_offset: bool = True,
        pp_layer_offset: int | None = None,
        name: str | None = None,
    ) -> None:
        if is_mtp_layer:
            layer_idx = layer_number - 1
        elif add_layer_offset:
            if pg_collection is None:
                pg_collection = ProcessGroupCollection.use_mpu_process_groups()
            layer_idx = (
                layer_number
                + get_transformer_layer_offset(config, vp_stage, get_pg_rank(pg_collection.pp))
                - 1
            )
        else:
            layer_idx = layer_number - 1

        layer_config = _layer_specific_config(
            config, layer_idx=layer_idx, is_mtp_layer=is_mtp_layer
        )
        super().__init__(
            config=layer_config,
            submodules=submodules,
            layer_number=layer_number,
            hidden_dropout=hidden_dropout,
            pg_collection=pg_collection,
            vp_stage=vp_stage,
            is_mtp_layer=is_mtp_layer,
            add_layer_offset=add_layer_offset,
            pp_layer_offset=pp_layer_offset,
            name=name,
        )


def _transformer_config(config: GPTModelConfig | TransformerConfig) -> TransformerConfig:
    """Return the transformer config of a builder model config, or the config itself."""
    return config.transformer if isinstance(config, GPTModelConfig) else config


def build_exaone_moe_layer_spec(
    config: GPTModelConfig | TransformerConfig,
    vp_stage: int | None = None,
    pp_rank: int | None = None,
) -> TransformerBlockSubmodules:
    """Build the K-EXAONE decoder block spec for one pipeline stage.

    The GPT model builder inspects this callable's parameters and forwards ``vp_stage`` only when
    it is declared. Without it, interleaved pipeline parallelism would call MCore's layer-offset
    helper without a virtual stage, which asserts.

    Args:
        config: A builder model config, whose nested transformer config describes the layers, or
            that transformer config itself.
        vp_stage: Virtual pipeline stage, forwarded unchanged.
        pp_rank: Pipeline rank, forwarded unchanged.

    Returns:
        The decoder block spec with ``ExaoneMoeDecoderLayer`` for every layer of the stage.
    """
    transformer_config = _transformer_config(config)
    block_submodules = get_gpt_decoder_block_spec(
        transformer_config,
        use_transformer_engine=transformer_config.transformer_impl == "transformer_engine",
        vp_stage=vp_stage,
        pp_rank=pp_rank,
    )
    for layer_spec in block_submodules.layer_specs:
        layer_spec.module = ExaoneMoeDecoderLayer
    return block_submodules


def build_exaone_moe_mtp_layer_spec(
    config: GPTModelConfig | TransformerConfig,
) -> TransformerBlockSubmodules:
    """Build K-EXAONE's dense MTP layer spec, wrapped in a one-layer block spec.

    The GPT model builder uses this spec as the model config's ``mtp_layer_spec``, so the MTP layer
    is dense on every pipeline stage that holds it, including a stage without decoder layers.
    ``get_gpt_mtp_block_spec`` accepts a bare layer spec only when its module is
    ``TransformerLayer`` itself; the one-layer block spec keeps ``ExaoneMoeDecoderLayer``.

    Args:
        config: A builder model config, whose nested transformer config describes the layers, or
            that transformer config itself. It is not modified.

    Returns:
        A block spec whose only layer spec is the dense MTP layer.
    """
    transformer_config = _transformer_config(config)
    dense_config = copy(transformer_config)
    dense_config.moe_layer_freq = [0] * transformer_config.num_layers
    dense_config.num_moe_experts = None
    dense_config.moe_grouped_gemm = False
    dense_layer_spec = get_gpt_decoder_layer_specs(
        dense_config,
        use_transformer_engine=transformer_config.transformer_impl == "transformer_engine",
    )[-1]
    dense_layer_spec.module = ExaoneMoeDecoderLayer
    return TransformerBlockSubmodules(layer_specs=[dense_layer_spec])


__all__ = [
    "ExaoneMoeDecoderLayer",
    "build_exaone_moe_layer_spec",
    "build_exaone_moe_mtp_layer_spec",
]
