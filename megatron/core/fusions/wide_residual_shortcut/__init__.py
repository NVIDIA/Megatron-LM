# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Fused wide-residual shortcut boundaries with call-local autograd state."""

from .api import PendingWideResidualWrites, fused_seam
from .residual_replay import ReplayInterval, install_columns

__all__ = ["PendingWideResidualWrites", "ReplayInterval", "fused_seam", "install_columns"]
