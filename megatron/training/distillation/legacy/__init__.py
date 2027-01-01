# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Legacy (V1/V2 tar) offline logits distillation reader, saver, and utilities."""

from .cached_logits_loss import CachedLogitsKDLoss, LossFuncCallable
from .logits_saver import LogitsSaverHooks

__all__ = [
    "CachedLogitsKDLoss",
    "LogitsSaverHooks",
    "LossFuncCallable",
]
