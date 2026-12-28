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

# Adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/98c67c6336235e790d7cd3c5b48b58f8b57baf32/src/megatron/bridge/models/minimax_m3/minimax_m3_bridge.py
# Source license: Apache-2.0.

"""MiniMax-M3's decoder block spec and its FP32 router."""

from dataclasses import replace
from functools import partial

import torch

from megatron.core.extensions.transformer_engine import TEDotProductAttention
from megatron.core.models.gpt.gpt_layer_specs import get_gpt_decoder_block_spec
from megatron.core.transformer.dot_product_attention import DotProductAttention
from megatron.core.transformer.enums import AttnBackend
from megatron.core.transformer.module import mark_keep_in_fp32
from megatron.core.transformer.moe.moe_layer import MoELayer
from megatron.core.transformer.moe.router import TopKRouter
from megatron.core.transformer.transformer_block import TransformerBlockSubmodules
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.training.models.gpt import GPTModelConfig


class MiniMaxM3TopKRouter(TopKRouter):
    """MiniMax-M3 router that computes its projection in the weight dtype."""

    def gating(self, input: torch.Tensor) -> torch.Tensor:
        """Match HF by widening router inputs to the FP32 router weight dtype."""
        return super().gating(input.to(dtype=self.weight.dtype))


def minimax_m3_block_spec(
    config: TransformerConfig | GPTModelConfig,
    use_transformer_engine: bool | None = None,
    normalization: str | None = None,
    qk_l2_norm: bool | None = False,
    vp_stage: int | None = None,
    pp_rank: int | None = None,
    **kwargs: object,
) -> TransformerBlockSubmodules:
    """Build a GPT block spec that uses MiniMax-M3's FP32 router projection.

    A builder passes its model config; the spec is then built from the nested transformer config.
    Without ``use_transformer_engine``, the backend is the one the transformer config selects, as
    in Megatron Core's default GPT spec. With ``attention_backend`` local, every layer's
    Transformer Engine core attention becomes Megatron Core's local one: Megatron-LM's GPT builder
    makes that swap only in a single layer spec, not in a block spec.
    """
    if isinstance(config, GPTModelConfig):
        config = config.transformer
    if use_transformer_engine is None:
        use_transformer_engine = config.transformer_impl == "transformer_engine"
    block_spec = get_gpt_decoder_block_spec(
        config,
        use_transformer_engine=use_transformer_engine,
        normalization=normalization,
        qk_l2_norm=qk_l2_norm,
        vp_stage=vp_stage,
        pp_rank=pp_rank,
        **kwargs,
    )

    local_core_attention = config.attention_backend in (AttnBackend.local, "local")
    for layer_spec in block_spec.layer_specs:
        if local_core_attention:
            attention_submodules = layer_spec.submodules.self_attention.submodules
            if attention_submodules.core_attention is TEDotProductAttention:
                attention_submodules.core_attention = DotProductAttention

        mlp_spec = layer_spec.submodules.mlp
        if (
            isinstance(mlp_spec, partial)
            and isinstance(mlp_spec.func, type)
            and issubclass(mlp_spec.func, MoELayer)
        ):
            mlp_kwargs = dict(mlp_spec.keywords or {})
            mlp_submodules = mlp_kwargs["submodules"]
            if mlp_submodules.router is not TopKRouter:
                continue
            mlp_kwargs["submodules"] = replace(mlp_submodules, router=MiniMaxM3TopKRouter)
            layer_spec.submodules.mlp = partial(mlp_spec.func, *mlp_spec.args, **mlp_kwargs)

    return block_spec


def _promote_router_weights_to_float32(model: list[torch.nn.Module]) -> list[torch.nn.Module]:
    """Keep MiniMax-M3 router parameters in FP32 for every load path.

    Megatron initializes router parameters in ``params_dtype`` even when
    ``moe_router_dtype="fp32"``. Promoting them immediately after construction
    prevents truncation when loading either HF weights or a native Megatron
    checkpoint. The router weights and expert biases are also marked so that
    Megatron Core's ``Float16Module`` leaves them in FP32.
    """
    for model_chunk in model:
        for module in model_chunk.modules():
            if isinstance(module, TopKRouter) and module.weight.dtype != torch.float32:
                module.weight.data = module.weight.data.float()
            if isinstance(module, TopKRouter):
                module._keep_in_float32_parameter_names = ("weight",)
                mark_keep_in_fp32(module.weight)
                expert_bias = getattr(module, "expert_bias", None)
                if expert_bias is not None:
                    mark_keep_in_fp32(expert_bias)
    return model


__all__ = ["MiniMaxM3TopKRouter", "minimax_m3_block_spec"]
