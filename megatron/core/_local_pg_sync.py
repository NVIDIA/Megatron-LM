# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Shared helpers for rank-local process-group synchronization."""

import inspect
import os
from typing import Optional

import torch.distributed as dist


def can_use_local_sync(use_local_synchronization: bool, backend: Optional[str] = None) -> bool:
    """Return True when rank-local process-group creation is requested and safe."""
    if not use_local_synchronization or int(os.environ.get("TORCH_DIST_INIT_BARRIER", "0")) == 1:
        return False
    from megatron.core.utils import is_torch_min_version

    if not is_torch_min_version("2.4.0"):
        return False
    # Older c10d hashes len(pg_names), which diverges after asymmetric membership.
    # Unknown naming schemes are unsafe too: never guess how to compensate for skips.
    if not local_sync_advances_group_count():
        return False
    if dist.is_initialized():
        if str(backend or dist.get_backend()).lower() == "mpi":
            return False
        # An eager WORLD can split all disjoint groups in one ncclCommSplit. c10d
        # hashes rank lists to 31-bit colors, so unrelated groups can collide.
        # Let c10d serialize the splits and handle non-members in global order.
        if getattr(dist.group.WORLD, "bound_device_id", None) is not None:
            return False
    try:
        params = inspect.signature(dist.new_group).parameters
        return "use_local_synchronization" in params or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
        )
    except (TypeError, ValueError):
        return False


def local_sync_advances_group_count() -> bool:
    """Return True if PyTorch salts local-sync hashed group names with ``_world.group_count``.

    PyTorch >= 2.14 hashes ``(ranks, _world.group_count)`` in ``_hash_ranks_to_str`` and
    increments ``_world.group_count`` only on member ranks that reach ``_process_group_name``.
    Advancing the counter on non-member skips keeps subsequent cross-rank group names aligned.
    """
    c10d = getattr(dist, "distributed_c10d", None)
    world = getattr(c10d, "_world", None)
    if world is None or not hasattr(world, "group_count"):
        return False
    hash_fn = getattr(c10d, "_hash_ranks_to_str", None)
    code = getattr(hash_fn, "__code__", None)
    return code is not None and "group_count" in getattr(code, "co_names", ())


def advance_local_group_count(count: int = 1) -> None:
    """Account for skipped member calls on the counter-based local path."""
    dist.distributed_c10d._world.group_count += count
