# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/98c67c6336235e790d7cd3c5b48b58f8b57baf32/src/megatron/bridge/models/minicpmo/__init__.py
# Source license: Apache-2.0.
"""MiniCPM-o 4.5 understanding-stage Bridge registration."""

from megatron.bridge.models.minicpmo.minicpmo_bridge import MiniCPMOBridge
from megatron.bridge.models.minicpmo.minicpmo_config import MiniCPMOModelConfig

__all__ = ["MiniCPMOBridge", "MiniCPMOModelConfig"]
