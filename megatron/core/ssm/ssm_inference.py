# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Deprecated import path; use ``megatron.core.ops.ssm.common.inference``."""

from megatron.core.ops._compat import deprecated_module

# This module also exposed the stack-level chunking query used by inference setup.
_MIXIN = "megatron.core.ops.ssm.common.inference"
_CONFIG = "megatron.core.inference.config"

__getattr__, __dir__ = deprecated_module(
    __name__,
    _MIXIN,
    exports={
        "annotations": _MIXIN,
        "List": _CONFIG,
        "NamedTuple": _CONFIG,
        "Optional": _MIXIN,
        "Sequence": _CONFIG,
        "Tuple": _MIXIN,
        "torch": _MIXIN,
        "DynamicInferenceContext": _MIXIN,
        "tensor_get_slice_after": _MIXIN,
        "tensor_merge": _MIXIN,
        "is_batch_invariant_mode_enabled": _MIXIN,
        "is_using_quantization_scales": _MIXIN,
        "SSMChunking": _CONFIG,
        "ssm_chunking": _CONFIG,
        "SSMDynamicInferenceMixin": _MIXIN,
    },
    removal_version="0.24",
)
