# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Deprecated import path; use ``megatron.core.ops.ssm.common.inference``.

The historical names resolve from the modules that define them.
"""

from megatron.core.ops._compat import deprecated_module

__getattr__, __dir__ = deprecated_module(
    __name__,
    "megatron.core.ops.ssm.common.inference",
    exports={
        "SSMChunking": "megatron.core.inference.config",
        "ssm_chunking": "megatron.core.inference.config",
        "SSMDynamicInferenceMixin": "megatron.core.ops.ssm.common.inference",
    },
    removal_version="0.24",
)
