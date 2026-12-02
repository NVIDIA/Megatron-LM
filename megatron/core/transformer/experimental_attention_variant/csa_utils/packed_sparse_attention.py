# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Deprecated import path.

Use ``megatron.core.ops.attention.csa.kernels.packed_sparse_attention``.
"""

from megatron.core.ops._compat import deprecated_module

__getattr__, __dir__ = deprecated_module(
    __name__,
    "megatron.core.ops.attention.csa.kernels.packed_sparse_attention",
    removal_version="0.24",
)
