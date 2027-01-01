# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Fused wide-residual shortcut boundaries with call-local autograd state."""

from .api import PendingWideResidualWrites, fused_seam
from .residual_replay import ReplayInterval, bf16_replay_hooks, install_columns

__all__ = [
    "PendingWideResidualWrites",
    "ReplayInterval",
    "bf16_replay_hooks",
    "fused_seam",
    "install_columns",
]
