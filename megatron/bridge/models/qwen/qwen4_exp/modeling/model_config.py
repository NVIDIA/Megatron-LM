# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Megatron Bridge's import path of the Qwen4-Exp language model configs.

Megatron Bridge defines ``Qwen4ExpModelConfig`` and ``Qwen4ExpTransformerConfig`` in this module,
so the ``run_config.yaml`` of a checkpoint it saves names them here. They live in
``megatron.bridge.models.qwen.qwen4_exp.qwen4_exp_config``.
"""

from megatron.bridge.models.qwen.qwen4_exp.qwen4_exp_config import (
    Qwen4ExpModelConfig,
    Qwen4ExpTransformerConfig,
)

__all__ = ["Qwen4ExpModelConfig", "Qwen4ExpTransformerConfig"]
