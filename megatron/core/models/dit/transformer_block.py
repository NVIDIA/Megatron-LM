# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Shared layer construction and activation recomputation for packed DiT stacks."""

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from megatron.core.transformer.spec_utils import build_module

from .config import validate_dit_activation_config


class DiTTransformerBlock(nn.ModuleList):
    """An ordered DiT stack retaining numeric child names in checkpoint paths.

    Inheriting ModuleList keeps existing paths such as transformer_blocks.0
    and token_refiner.refiner_blocks.0, without adding a layers prefix.
    Layer specifications own attention, residual and modulation semantics.
    """

    def __init__(self, config, num_layers, layer_spec, pg_collection=None) -> None:
        validate_dit_activation_config(config)
        super().__init__(
            [
                build_module(
                    layer_spec, config=config, pg_collection=pg_collection, layer_number=i + 1
                )
                for i in range(num_layers)
            ]
        )
        self.config = config
        self.recompute = config.recompute_granularity == "full"

    def __getitem__(self, index):
        """Preserve ModuleList slicing without reconstructing a configured stack."""
        if isinstance(index, slice):
            return nn.ModuleList(list(self)[index])
        return super().__getitem__(index)

    def forward(self, hidden, *layer_inputs):
        """Run each layer, optionally checkpointing its complete forward call."""
        for layer in self:
            if self.recompute and torch.is_grad_enabled():
                # Re-enter __call__ so FSDP hooks execute during backward replay.
                hidden = checkpoint(layer, hidden, *layer_inputs, use_reentrant=False)
            else:
                hidden = layer(hidden, *layer_inputs)
        return hidden
