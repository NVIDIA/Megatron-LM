# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Deprecated import path; use ``megatron.core.ops.attention.dsa.dsa_gqa_flashinfer``."""

from megatron.core.ops._compat import deprecated_module

__getattr__, __dir__ = deprecated_module(
    __name__, "megatron.core.ops.attention.dsa.dsa_gqa_flashinfer", removal_version="0.24"
)
