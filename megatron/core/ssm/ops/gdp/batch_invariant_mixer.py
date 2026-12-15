# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Deprecated import path; use ``megatron.core.ops.ssm.gdp.kernels.batch_invariant_mixer``."""

from megatron.core.ops._compat import deprecated_module

__getattr__, __dir__ = deprecated_module(
    __name__, "megatron.core.ops.ssm.gdp.kernels.batch_invariant_mixer", removal_version="0.24"
)
