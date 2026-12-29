# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Small TE API adapters shared by the parallel and quantization modules."""


def get_te_dtype():
    """Use TE's Python enum, falling back to the pybind enum on TE before 2.17."""
    try:
        from transformer_engine.pytorch import DType
    except ImportError:
        from transformer_engine_torch import DType
    return DType
