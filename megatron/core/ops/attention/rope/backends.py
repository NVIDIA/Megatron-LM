# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Construction-time selection for paired self-attention RoPE."""

from collections.abc import Callable
from functools import partial

from torch import Tensor

from megatron.core.ops._backends import require
from megatron.core.ops.attention.rope.liger_rope import apply_paired_rope


def select_paired_rope(
    use_liger: bool,
) -> Callable[[Tensor, Tensor, Tensor, float], tuple[Tensor, Tensor]] | None:
    """Leave Megatron's existing rotary paths alone unless the paired kernel is selected."""
    if not use_liger:
        return None
    library = require(
        "liger_kernel.ops.rope",
        "LigerStridedRopeFunction.apply",
        dist="liger-kernel",
        min_version="0.8.7",
        needed_by="Liger paired RoPE",
    )
    return partial(apply_paired_rope, library.LigerStridedRopeFunction.apply)
