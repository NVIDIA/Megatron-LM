# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Qwen4-Exp language and vision-language model components.

Megatron Bridge keeps the model configs and builders in this package, and its model config
names ``megatron.bridge.models.qwen.qwen4_exp.modeling.Qwen4ExpModelBuilder`` as its builder,
so the ``run_config.yaml`` of a checkpoint it saves does too. The configs and builders live in
``qwen4_exp_config`` and ``qwen4_exp_builder`` here; this package re-exports them under Megatron
Bridge's names so those checkpoints still load.
"""

from megatron.bridge.models.qwen.qwen4_exp.modeling.model import Qwen4ExpHybridModel
from megatron.bridge.models.qwen.qwen4_exp.qwen4_exp_config import (
    Qwen4ExpModelConfig,
    Qwen4ExpTransformerConfig,
)

__all__ = [
    "Qwen4ExpHybridModel",
    "Qwen4ExpModelBuilder",
    "Qwen4ExpModelConfig",
    "Qwen4ExpTransformerConfig",
]


def __getattr__(name: str) -> type:
    """Import the builder on first access; the builder module imports this package."""
    if name == "Qwen4ExpModelBuilder":
        from megatron.bridge.models.qwen.qwen4_exp.qwen4_exp_builder import Qwen4ExpModelBuilder

        return Qwen4ExpModelBuilder
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
