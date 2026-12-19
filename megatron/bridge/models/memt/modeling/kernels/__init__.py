# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Recurrence kernels (PyTorch reference and Triton WY scan) for MemT-1.0-Pro."""

from megatron.bridge.models.memt.modeling.kernels.reference import (
    gdn2_chunk_states_reference,
    gdn2_sequential_step,
    gdn2_wy_transition,
    l2_normalize,
    memt_memory_scan_reference,
    prepare_stable_gdn2_qk,
)
from megatron.bridge.models.memt.modeling.kernels.triton_scan import (
    HAVE_TRITON,
    gdn2_chunk_states_triton,
    memt_memory_scan_triton,
    triton_available,
)

__all__ = [
    "HAVE_TRITON",
    "gdn2_chunk_states_reference",
    "gdn2_chunk_states_triton",
    "gdn2_sequential_step",
    "gdn2_wy_transition",
    "l2_normalize",
    "memt_memory_scan_reference",
    "memt_memory_scan_triton",
    "prepare_stable_gdn2_qk",
    "triton_available",
]
