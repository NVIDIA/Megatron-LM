# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Hashed n-gram memory modules for Megatron Core."""

from .config import EngramConfig
from .engram import Engram, EngramLookupResult
from .variants import ENGRAM_VARIANTS, EngramVariant, resolve_variant

__all__ = [
    "ENGRAM_VARIANTS",
    "Engram",
    "EngramConfig",
    "EngramLookupResult",
    "EngramVariant",
    "resolve_variant",
]
