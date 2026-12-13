# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Opt-in host-side cache for Transformer Engine THD A2A context-parallel reorder indices.

Transformer Engine's ``reorder_seq_chunks_after_a2a_before_attn_thd`` and
``reorder_seq_chunks_before_a2a_after_attn_thd`` construct gather indices by slicing
0-D CUDA tensors out of ``cu_seqlens`` inside Python loops, triggering one host sync
per segment per layer. Because the gather permutation depends only on ``cu_seqlens``
values and ``cp_size``, caching it per distinct ``cu_seqlens`` tensor reduces host
synchronizations from thousands per step to one per microbatch while keeping the
``index_select`` output bit-identical.
"""

from __future__ import annotations

import collections
import importlib
from typing import Any

import torch
from torch import Tensor

_MAX_ENTRIES = 32
_CACHE: collections.OrderedDict[tuple[Any, ...], dict[str, Any]] = collections.OrderedDict()
_ORIG_FUNCS: dict[str, Any] = {}
_STATS = {"calls": 0, "host_syncs": 0}


def _chunk_ids_before_attn(cp_size: int) -> list[int]:
    ids = [0] * (2 * cp_size)
    for rank in range(cp_size):
        ids[rank] = 2 * rank
        ids[rank + cp_size] = 2 * cp_size - 2 * rank - 1
    return ids


def compute_thd_reorder_indices_before_attn(
    cu_seqlens_values: list[int], cp_size: int
) -> list[int]:
    """Compute gather indices mirroring TE ``reorder_seq_chunks_after_a2a_before_attn_thd``."""
    total_per_rank = cu_seqlens_values[-1] // cp_size
    cu = [v // cp_size for v in cu_seqlens_values]
    ids = _chunk_ids_before_attn(cp_size)
    out: list[int] = []
    for start, end in zip(cu[:-1], cu[1:]):
        mid = (start + end) // 2
        for loc, chunk_id in enumerate(ids):
            offset = total_per_rank * (chunk_id // 2)
            if loc < cp_size:
                out.extend(range(start + offset, mid + offset))
            else:
                out.extend(range(mid + offset, end + offset))
    return out


def compute_thd_reorder_indices_after_attn(cu_seqlens_values: list[int], cp_size: int) -> list[int]:
    """Compute gather indices mirroring TE ``reorder_seq_chunks_before_a2a_after_attn_thd``."""
    total_chunks = 2 * cp_size
    slice_sizes = [
        (b - a) // total_chunks for a, b in zip(cu_seqlens_values[:-1], cu_seqlens_values[1:])
    ]
    out: list[int] = []
    for cp_rank in range(cp_size):
        for slice_size, seq_start in zip(slice_sizes, cu_seqlens_values[:-1]):
            out.extend(
                range(seq_start + cp_rank * slice_size, seq_start + (cp_rank + 1) * slice_size)
            )
            out.extend(
                range(
                    seq_start + (total_chunks - cp_rank - 1) * slice_size,
                    seq_start + (total_chunks - cp_rank) * slice_size,
                )
            )
    return out


def _get_cache_entry(cu_seqlens: Tensor) -> dict[str, Any]:
    key = (
        cu_seqlens.data_ptr(),
        cu_seqlens.numel(),
        str(cu_seqlens.device),
        cu_seqlens.dtype,
        cu_seqlens._version,
    )
    entry = _CACHE.get(key)
    if entry is not None:
        _CACHE.move_to_end(key)
        return entry
    values = [int(v) for v in cu_seqlens.tolist()]
    _STATS["host_syncs"] += 1
    entry = {"ref": cu_seqlens, "values": values, "idx": {}}
    _CACHE[key] = entry
    while len(_CACHE) > _MAX_ENTRIES:
        _CACHE.popitem(last=False)
    return entry


def _get_index_tensor(cu_seqlens: Tensor, cp_size: int, kind: str) -> Tensor:
    entry = _get_cache_entry(cu_seqlens)
    key = (kind, cp_size)
    idx = entry["idx"].get(key)
    if idx is None:
        values = entry["values"]
        host_idx = (
            compute_thd_reorder_indices_before_attn(values, cp_size)
            if kind == "before"
            else compute_thd_reorder_indices_after_attn(values, cp_size)
        )
        cpu_tensor = torch.tensor(host_idx, dtype=torch.int64)
        if cu_seqlens.device.type == "cuda":
            idx = cpu_tensor.pin_memory().to(cu_seqlens.device, non_blocking=True)
        else:
            idx = cpu_tensor
        entry["idx"][key] = idx
    return idx


def reorder_seq_chunks_after_a2a_before_attn_thd_cached(
    x: Tensor, cu_seqlens: Tensor, seq_chunk_ids: Any, cp_size: int, seq_dim: int = 0
) -> Tensor:
    """Drop-in cached replacement for TE ``reorder_seq_chunks_after_a2a_before_attn_thd``."""
    _STATS["calls"] += 1
    idx = _get_index_tensor(cu_seqlens, int(cp_size), "before")
    return x.index_select(seq_dim, idx)


def reorder_seq_chunks_before_a2a_after_attn_thd_cached(
    x: Tensor, cu_seqlens: Tensor, cp_size: int, seq_dim: int = 0
) -> Tensor:
    """Drop-in cached replacement for TE ``reorder_seq_chunks_before_a2a_after_attn_thd``."""
    _STATS["calls"] += 1
    idx = _get_index_tensor(cu_seqlens, int(cp_size), "after")
    return x.index_select(seq_dim, idx)


_TE_CP_MODULE = "transformer_engine.pytorch.attention.dot_product_attention.context_parallel"


def enable_thd_cp_reorder_cache() -> bool:
    """Install the cached THD A2A reorder helpers into Transformer Engine if available."""
    if _ORIG_FUNCS:
        return True
    try:
        te_cp = importlib.import_module(_TE_CP_MODULE)
    except ImportError:
        return False

    if not hasattr(te_cp, "reorder_seq_chunks_after_a2a_before_attn_thd") or not hasattr(
        te_cp, "reorder_seq_chunks_before_a2a_after_attn_thd"
    ):
        return False

    _ORIG_FUNCS["before"] = getattr(te_cp, "reorder_seq_chunks_after_a2a_before_attn_thd")
    _ORIG_FUNCS["after"] = getattr(te_cp, "reorder_seq_chunks_before_a2a_after_attn_thd")
    setattr(
        te_cp,
        "reorder_seq_chunks_after_a2a_before_attn_thd",
        reorder_seq_chunks_after_a2a_before_attn_thd_cached,
    )
    setattr(
        te_cp,
        "reorder_seq_chunks_before_a2a_after_attn_thd",
        reorder_seq_chunks_before_a2a_after_attn_thd_cached,
    )
    return True


def disable_thd_cp_reorder_cache() -> None:
    """Restore Transformer Engine's original THD A2A reorder functions and clear the cache."""
    if _ORIG_FUNCS:
        te_cp = importlib.import_module(_TE_CP_MODULE)
        setattr(te_cp, "reorder_seq_chunks_after_a2a_before_attn_thd", _ORIG_FUNCS.pop("before"))
        setattr(te_cp, "reorder_seq_chunks_before_a2a_after_attn_thd", _ORIG_FUNCS.pop("after"))
    _CACHE.clear()
    _STATS["calls"] = 0
    _STATS["host_syncs"] = 0


def get_thd_cp_reorder_cache_stats() -> dict[str, int]:
    """Return a snapshot of call and host-sync counters for diagnostics and testing."""
    return dict(_STATS)
