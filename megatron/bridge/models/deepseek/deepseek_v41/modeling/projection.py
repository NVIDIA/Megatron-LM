# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Bias-free projections of the DeepSeek-V4.1 layers, in PyTorch or Transformer Engine.

A model that trains in FP8 builds the projections that the DeepSeek-V4.1 recipe quantizes as
Transformer Engine linears: inside Megatron's FP8 context they quantize their weight and their
input. Every other projection is an ``nn.Linear``, which that context leaves alone. The two keep
the same parameter name (``weight``), so checkpoints do not depend on the precision.

Importing the module needs PyTorch only: Megatron Core is loaded when a quantized projection is
built.
"""

from collections.abc import Callable
from typing import Any

import torch
from torch import Tensor, nn


def linear(
    in_features: int,
    out_features: int,
    init_method: Callable[[Tensor], Any] | None,
    config: Any = None,
) -> nn.Module:
    """Build a bias-free projection; apply it with :func:`project`.

    Args:
        in_features: Input width.
        out_features: Output width.
        init_method: Initializer of the weight; None keeps the default initialization.
        config: Megatron transformer config of a projection that FP8 training quantizes, or
            None for one that stays in the model's dtype.
    """
    if config is not None and getattr(config, "fp8", None):
        from megatron.core.extensions.transformer_engine import TELinear
        from megatron.core.fp8_utils import get_fp8_align_size

        layer = TELinear(
            in_features,
            out_features,
            parallel_mode="duplicated",
            config=config,
            init_method=config.init_method,
            bias=False,
            skip_bias_add=False,
            skip_weight_param_allocation=False,
        )
        # The FP8 GEMM takes whole blocks of rows.
        layer.row_alignment = get_fp8_align_size(config.fp8_recipe)
        return layer
    layer = nn.Linear(in_features, out_features, bias=False)
    if init_method is not None:
        init_method(layer.weight)
    return layer


def project(layer: nn.Module, x: Tensor) -> Tensor:
    """Apply a projection built by :func:`linear` to ``[..., in_features]``."""
    if isinstance(layer, nn.Linear):
        return layer(x)
    rows = x.reshape(-1, x.size(-1))
    padding = -rows.size(0) % layer.row_alignment
    if padding:
        rows = torch.cat([rows, rows.new_zeros(padding, rows.size(-1))])
    output, _ = layer(rows)
    if padding:
        output = output[: rows.size(0) - padding]
    return output.reshape(*x.shape[:-1], -1)
