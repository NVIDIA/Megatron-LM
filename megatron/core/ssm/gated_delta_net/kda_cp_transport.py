# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""P0 Cross-Recompute CP Bridge (PP-Safe FIFO Deque) & P1 3-Regime Adaptive CP Transport for KDA.

1. **P0 — `DistributedCPRecomputeBridge` (Per-Layer FIFO `collections.deque`)**:
   Under `--recompute-modules gdn` (or `--recompute-granularity full`) with Context
   Parallelism (`CP > 1`), caches ONLY the detached incoming rank-boundary state
   (e.g., 6 MiB at H=96, D=128), optional interior transition matrix `M_buf`, and
   3-token Conv1D halo (~0.22 MiB) from Forward #1 -> Forward #2 replay.
   Using a per-layer FIFO `deque` guarantees exact microbatch alignment under
   `PP > 1` 1F1B pipelines where multiple microbatches are simultaneously in flight.

2. **P1 — 3-Regime Document-Span Adaptive CP Transport**:
   Classifies host `cu_seqlens` across CP ranks in < 5 us into three exact regimes
   exploiting KDA's affine state map (`X_out = X_in @ M + U`, `G_in = G_out @ M^T + B`):
   - **Regime 0 (`max_span == 1`, rank-aligned cuts)**: 0 summary kernels, 0 CP comms.
   - **Regime 1 (`max_span == 2`, depth-1 adjacent spans)**: 0 `KDA_SUMMARY` /
     `KDA_SUMMARY_BWD` kernels, 0 `all_gather`; single simultaneous neighbor P2P
     overlapped with interior complete documents.
   - **Regime 2 (`max_span >= 3`, multi-rank ultra-long docs)**: computes and retains
     the KxK transition matrix `M_buf` solely on strictly interior shards
     (`r_start < r < r_end`) and reuses it directly in backward.
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Optional, Sequence, Tuple

import torch
import torch.distributed as dist


@dataclass(frozen=True)
class RankDocPlan:
    rank: int
    cp_size: int
    shard_start: int
    shard_end: int
    local_cu_seqlens: Tuple[int, ...]
    global_doc_ids: Tuple[int, ...]
    has_leading: bool
    leading_global_doc: int
    leading_end_local: int
    has_trailing: bool
    trailing_global_doc: int
    trailing_start_local: int
    is_strictly_interior: bool
    regime: int
    max_doc_span_ranks: int


@dataclass(frozen=True)
class GlobalCPPlan:
    cp_size: int
    shard_len: int
    regime: int
    max_doc_span_ranks: int
    rank_plans: Tuple[RankDocPlan, ...]
    cross_rank_docs: Tuple[Tuple[int, int, int], ...]


def classify_cp_document_spans(
    global_cu_seqlens: Sequence[int] | torch.Tensor,
    cp_size: int,
) -> GlobalCPPlan:
    """Classify a packed THD microbatch's `global_cu_seqlens` across `cp_size` equal shards."""
    if isinstance(global_cu_seqlens, torch.Tensor):
        cu = [int(x) for x in global_cu_seqlens.detach().cpu().tolist()]
    else:
        cu = [int(x) for x in global_cu_seqlens]

    if cp_size < 1:
        raise ValueError(f"cp_size must be >= 1, got {cp_size}")
    total_tokens = cu[-1]
    if total_tokens % cp_size != 0:
        raise ValueError(
            f"total_tokens ({total_tokens}) must be divisible by cp_size ({cp_size})"
        )
    shard_len = total_tokens // cp_size
    num_docs = len(cu) - 1

    max_span = 1
    cross_docs: List[Tuple[int, int, int]] = []
    for d in range(num_docs):
        s, e = cu[d], cu[d + 1]
        if e <= s:
            continue
        r0 = s // shard_len
        r1 = (e - 1) // shard_len
        span = r1 - r0 + 1
        if span > max_span:
            max_span = span
        if span >= 2:
            cross_docs.append((d, r0, r1))

    if max_span <= 1:
        regime = 0
    elif max_span == 2:
        regime = 1
    else:
        regime = 2

    rank_plans: List[RankDocPlan] = []
    for r in range(cp_size):
        rs = r * shard_len
        re = (r + 1) * shard_len
        local_cu = [0]
        g_ids: List[int] = []
        has_leading = False
        leading_doc = -1
        leading_end = 0
        has_trailing = False
        trailing_doc = -1
        trailing_start = shard_len
        is_interior = False

        for d in range(num_docs):
            ds, de = cu[d], cu[d + 1]
            if de <= rs or ds >= re:
                continue
            ls = max(ds, rs) - rs
            le = min(de, re) - rs
            if le <= ls:
                continue
            local_cu.append(le)
            g_ids.append(d)
            if ds < rs:
                has_leading = True
                leading_doc = d
                leading_end = le
            if de > re:
                has_trailing = True
                trailing_doc = d
                trailing_start = ls
            if ds < rs and de > re:
                is_interior = True

        rank_plans.append(
            RankDocPlan(
                rank=r,
                cp_size=cp_size,
                shard_start=rs,
                shard_end=re,
                local_cu_seqlens=tuple(local_cu),
                global_doc_ids=tuple(g_ids),
                has_leading=has_leading,
                leading_global_doc=leading_doc,
                leading_end_local=leading_end,
                has_trailing=has_trailing,
                trailing_global_doc=trailing_doc,
                trailing_start_local=trailing_start,
                is_strictly_interior=is_interior,
                regime=regime,
                max_doc_span_ranks=max_span,
            )
        )

    return GlobalCPPlan(
        cp_size=cp_size,
        shard_len=shard_len,
        regime=regime,
        max_doc_span_ranks=max_span,
        rank_plans=tuple(rank_plans),
        cross_rank_docs=tuple(cross_docs),
    )


class DistributedCPRecomputeBridge:
    """Per-layer FIFO deque caching detached CP boundary state + conv halo across recompute.

    Safe under both `PP=1` and `PP > 1` 1F1B pipeline schedules where multiple microbatches
    complete Forward #1 before the earliest microbatch enters Forward #2 (backward replay).
    """

    def __init__(self) -> None:
        self._state_cache: Dict[
            int,
            Deque[
                Tuple[
                    Optional[torch.Tensor],
                    Optional[torch.Tensor],
                    Optional[Dict[int, torch.Tensor]],
                ]
            ],
        ] = defaultdict(deque)
        self._halo_cache: Dict[int, Deque[Optional[torch.Tensor]]] = defaultdict(deque)

    def stash_state(
        self,
        layer_id: int,
        s_in: Optional[torch.Tensor],
        m_local: Optional[torch.Tensor] = None,
        m_all: Optional[Dict[int, torch.Tensor]] = None,
    ) -> None:
        self._state_cache[layer_id].append(
            (
                s_in.detach() if s_in is not None else None,
                m_local.detach() if m_local is not None else None,
                {k: v.detach() for k, v in m_all.items()} if m_all is not None else None,
            )
        )

    def pop_state(self, layer_id: int):
        q = self._state_cache.get(layer_id)
        if q:
            return q.popleft()
        return None

    def stash_halo(self, layer_id: int, halo: Optional[torch.Tensor]) -> None:
        self._halo_cache[layer_id].append(halo.detach() if halo is not None else None)

    def pop_halo(self, layer_id: int) -> Tuple[bool, Optional[torch.Tensor]]:
        q = self._halo_cache.get(layer_id)
        if q:
            return True, q.popleft()
        return False, None

    def clear(self) -> None:
        self._state_cache.clear()
        self._halo_cache.clear()


def _global_rank(cp_group, group_rank: int) -> int:
    return group_rank if cp_group is None else dist.get_global_rank(cp_group, group_rank)


def regime1_neighbor_fwd_p2p(
    rp: RankDocPlan,
    cp_group,
    u_out: Optional[torch.Tensor],
    num_heads: int,
    v_dim: int,
    k_dim: int,
    device: torch.device,
) -> Optional[torch.Tensor]:
    """Simultaneous depth-1 neighbor P2P forward state handoff (Regime 1, zero summaries)."""
    ops = []
    s_in = None
    if rp.has_trailing:
        assert u_out is not None
        peer_dst = _global_rank(cp_group, rp.rank + 1)
        ops.append(dist.P2POp(dist.isend, u_out.contiguous(), peer_dst, group=cp_group))
    if rp.has_leading:
        peer_src = _global_rank(cp_group, rp.rank - 1)
        s_in = torch.empty((num_heads, v_dim, k_dim), dtype=torch.float32, device=device)
        ops.append(dist.P2POp(dist.irecv, s_in, peer_src, group=cp_group))
    if ops:
        for req in dist.batch_isend_irecv(ops):
            req.wait()
    return s_in


def regime1_neighbor_bwd_p2p(
    rp: RankDocPlan,
    cp_group,
    ds_in: Optional[torch.Tensor],
    num_heads: int,
    v_dim: int,
    k_dim: int,
    device: torch.device,
) -> Optional[torch.Tensor]:
    """Simultaneous depth-1 neighbor P2P reverse gradient handoff (Regime 1, zero summaries)."""
    ops = []
    ds_out = None
    if rp.has_leading:
        assert ds_in is not None
        peer_dst = _global_rank(cp_group, rp.rank - 1)
        ops.append(dist.P2POp(dist.isend, ds_in.contiguous(), peer_dst, group=cp_group))
    if rp.has_trailing:
        peer_src = _global_rank(cp_group, rp.rank + 1)
        ds_out = torch.empty((num_heads, v_dim, k_dim), dtype=torch.float32, device=device)
        ops.append(dist.P2POp(dist.irecv, ds_out, peer_src, group=cp_group))
    if ops:
        for req in dist.batch_isend_irecv(ops):
            req.wait()
    return ds_out
