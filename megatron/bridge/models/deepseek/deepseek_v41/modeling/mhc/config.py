# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Bridge model settings for single-pass mHC."""

from dataclasses import dataclass
from typing import Literal

from megatron.core.transformer.transformer_config import TransformerConfig


@dataclass
class SinglePassMHCConfig(TransformerConfig):
    """Model-local execution choices for DeepSeek V4.1 residual streams."""

    mhc_single_pass_grad_add: Literal["off", "exact", "fp32"] = "exact"
    """Accumulate residual gradients with autograd, in autograd order, or in FP32."""

    mhc_single_pass_cutile_proj_rms: bool = False
    """Allow cuTile for the projection alone when the backend and input support it."""

    mhc_single_pass_precompute_next_aggregate: bool = False
    """Spend activation memory to compute the following sublayer's aggregate early."""
