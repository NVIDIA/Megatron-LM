# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Shared helpers for rank-local process-group synchronization."""

import inspect
import os
from typing import Optional

import torch.distributed as dist


def can_use_local_sync(use_local_synchronization: bool) -> bool:
    """Return True when rank-local process-group creation is requested and safe."""
    if not use_local_synchronization or os.environ.get("TORCH_DIST_INIT_BARRIER", "0") == "1":
        return False
    from megatron.core.utils import is_torch_min_version

    if not is_torch_min_version("2.4.0"):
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


def perform_nocolor_split_if_needed(count: int, backend: Optional[str] = None) -> None:
    """Execute matching no-color splits on eager split-capable default PGs for skipped groups."""
    if count <= 0 or not dist.is_initialized():
        return
    if backend is not None and str(backend).lower() in ("gloo", "mpi", "ucc"):
        return
    c10d = getattr(dist, "distributed_c10d", None)
    get_split_source = getattr(c10d, "_get_split_source", None)
    use_torchcomms = getattr(c10d, "_use_torchcomms_enabled", None)
    default_pg = getattr(getattr(c10d, "_world", None), "default_pg", None)
    if default_pg is None or get_split_source is None:
        return
    if use_torchcomms is not None and use_torchcomms():
        return
    bound_device = getattr(default_pg, "bound_device_id", None)
    if bound_device is None:
        return
    if len(inspect.signature(get_split_source).parameters) >= 2:
        split_from = get_split_source(default_pg, backend or dist.get_backend(default_pg))
    else:
        split_from = get_split_source(default_pg)
    if split_from is None or not hasattr(split_from, "perform_nocolor_split"):
        return
    for _ in range(count):
        split_from.perform_nocolor_split(bound_device)


def advance_local_group_count(count: int = 1, backend: Optional[str] = None) -> None:
    """Keep ``_world.group_count`` and eager split state aligned on non-member local-sync skips."""
    if count <= 0:
        return
    if local_sync_advances_group_count():
        dist.distributed_c10d._world.group_count += count
    perform_nocolor_split_if_needed(count, backend=backend)
