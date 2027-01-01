# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Deprecated import path.

Use ``megatron.core.ops.ssm.mamba2.kernels.batch_invariant_decode_rows``.
"""

from megatron.core.ops._compat import deprecated_module

__getattr__, __dir__ = deprecated_module(
    __name__,
    "megatron.core.ops.ssm.mamba2.kernels.batch_invariant_decode_rows",
    removal_version="0.24",
)
