# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Apertus MLP using Core projections and the model's learned xIELU activation."""

from megatron.bridge.models.apertus.modeling.xielu import XIELU, xielu
from megatron.core.transformer.mlp import MLP, MLPSubmodules
from megatron.core.transformer.transformer_config import TransformerConfig


class ApertusMLP(MLP):
    """Retain Core MLP execution and checkpointing with Apertus activation state."""

    def __init__(self, config: TransformerConfig, submodules: MLPSubmodules, **kwargs) -> None:
        if (
            config.activation_func is not xielu
            or config.use_te_activation_func
            or config.bias_activation_fusion
            or config.gated_linear_unit
        ):
            raise ValueError(
                "ApertusMLP requires non-gated xIELU without TE or bias-activation fusion."
            )
        super().__init__(config=config, submodules=submodules, **kwargs)
        self.activation_func = XIELU(config=config)
