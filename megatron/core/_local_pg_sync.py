# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Shared helpers for rank-local process-group synchronization."""

import os
from typing import Optional

import torch.distributed as dist


def can_use_local_sync(use_local_synchronization: bool, backend: Optional[str] = None) -> bool:
    """Return True when rank-local process-group creation is requested and safe."""
    if not use_local_synchronization or int(os.environ.get("TORCH_DIST_INIT_BARRIER", "0")) == 1:
        return False
    from megatron.core.utils import is_torch_min_version

    # Older releases derive local names from the number of registered groups.
    # Even globally ordered subgroups can leave different membership counts.
    if not is_torch_min_version("2.14.0"):
        return False
    if dist.is_initialized():
        if str(backend or dist.get_backend()).lower() == "mpi":
            return False
        # An eager WORLD can split all disjoint groups in one ncclCommSplit. c10d
        # hashes rank lists to 31-bit colors, so unrelated groups can collide.
        # Let c10d serialize the splits and handle non-members in global order.
        if getattr(dist.group.WORLD, "bound_device_id", None) is not None:
            return False
    return True
