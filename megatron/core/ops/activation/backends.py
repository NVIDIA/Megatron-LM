# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Construction-time selection for unweighted, fused SwiGLU."""

from collections.abc import Callable

from torch import Tensor

from megatron.core.ops._backends import require


def select_dense_swiglu(impl: str) -> Callable[[Tensor, Tensor | None], Tensor] | None:
    """Return an external activation or None to retain Megatron's native fusion policy."""
    if impl == "native":
        return None
    if impl == "liger":
        library = require(
            "liger_kernel.megatron",
            "LigerMegatronSwiGLU",
            dist="liger-kernel",
            min_version="0.8.5",
            needed_by="Liger dense SwiGLU",
        )
        return library.LigerMegatronSwiGLU(in_place=False)
    raise ValueError(f"Unknown SwiGLU backend: {impl!r}")
