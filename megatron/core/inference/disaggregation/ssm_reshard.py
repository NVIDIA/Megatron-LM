# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Heterogeneous TP/PP reshard of SSM boundary-snapshot state between
prefill and decode shard layouts (the SSM analog of attention KV resharding).

A Mamba2 snapshot's conv state packs three channel bands, [x | B | C], on one
axis: x is head-sharded (d_inner) and B/C are group-sharded (ngroups * d_state).
A Gated DeltaProduct layer with H Householder reflections packs
[V0 .. V(H-1) | K0 .. K(H-1) | Q] the same way (V head-sharded, K/Q
group-sharded, each section TP-sharded on its own); Mamba2 is the H = 1 case.
The recurrent state is head-sharded. ``plan_ssm_reshard`` emits one transfer per
(src rank, dst rank, global layer, band) whose layer and channel ranges
overlap; both sides compute the same plan from the same layout lists, so the
send and receive orders match.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass, replace
from typing import List, Tuple

from megatron.core.inference.disaggregation.utils import intersect

# Channel bands of a Mamba2 (num_householder == 1) layer's conv state, in the
# order the conv state concatenates them on its channel axis. The recurrent
# band is the head axis of its own tensor.
_CONV_BANDS = ("x", "B", "C")
_RECURRENT_BAND = "recurrent"


@dataclass(frozen=True)
class SSMStateDims:
    """The model's global (unsharded) SSM structural dimensions.

    Carried as one unit so there is a single source and the dims cannot drift
    apart. The producer should read them from the model config rather than
    deriving them from tensor shapes. TP shards nheads/ngroups; the rest are
    unsharded.
    """

    nheads: int
    headdim: int
    d_state: int
    ngroups: int
    d_conv: int
    # Householder reflections per Gated DeltaProduct layer; 1 for Mamba2.
    num_householder: int = 1


@dataclass(frozen=True)
class SSMShardLayout:
    """One rank's SSM-state ownership: which global layers and TP rank,
    plus the model's structural dims. Per-rank local sizes follow by dividing
    by tp_size."""

    global_rank: int
    tp_size: int
    tp_rank: int
    layer_start: int  # global SSM-layer index of this rank's first layer
    num_layers: int  # SSM layers held locally (this PP stage)
    dims: SSMStateDims

    def __post_init__(self) -> None:
        # Wire reconstruction (SSMShardLayout(**dict)) hands dims as a plain
        # dict; coerce it back to SSMStateDims.
        if isinstance(self.dims, dict):
            object.__setattr__(self, "dims", SSMStateDims(**self.dims))
        # TP shards heads and groups; both must divide evenly or the local
        # band widths are wrong.
        if self.dims.nheads % self.tp_size != 0:
            raise ValueError(f"nheads={self.dims.nheads} not divisible by tp_size={self.tp_size}")
        if self.dims.ngroups % self.tp_size != 0:
            raise ValueError(f"ngroups={self.dims.ngroups} not divisible by tp_size={self.tp_size}")
        if self.dims.num_householder < 1:
            raise ValueError(f"num_householder={self.dims.num_householder} must be >= 1")

    @property
    def d_inner(self) -> int:
        """Global inner dimension (nheads * headdim)."""
        return self.dims.nheads * self.dims.headdim

    @property
    def nheads_local(self) -> int:
        """SSM heads held by this TP rank."""
        return self.dims.nheads // self.tp_size

    @property
    def d_inner_local(self) -> int:
        """Local inner dimension for this TP rank."""
        return self.d_inner // self.tp_size

    @property
    def ngroups_local(self) -> int:
        """B/C groups held by this TP rank."""
        return self.dims.ngroups // self.tp_size

    @property
    def conv_bands(self) -> Tuple[str, ...]:
        """Conv channel bands in channel-axis order: x/B/C, or V*/K*/Q for H > 1."""
        h = self.dims.num_householder
        if h == 1:
            return _CONV_BANDS
        return (*(f"V{i}" for i in range(h)), *(f"K{i}" for i in range(h)), "Q")

    @property
    def conv_dim_local(self) -> int:
        """Total local conv channel width (H value bands + H key bands + 1 query band)."""
        h = self.dims.num_householder
        return h * self.d_inner_local + (h + 1) * self.ngroups_local * self.dims.d_state

    def shard_key(self) -> Tuple[int, int]:
        """The SSM shard this rank holds: (tp_rank, layer_start). Ranks
        sharing a key hold identical state (e.g. EP/DP replicas)."""
        return (self.tp_rank, self.layer_start)

    def layer_range(self) -> Tuple[int, int]:
        """Global SSM-layer range [lo, hi) owned by this rank."""
        return (self.layer_start, self.layer_start + self.num_layers)

    def band(self, name: str) -> Tuple[int, int, int]:
        """Return (global_total, local_size, local_offset) for a band.

        local_offset is the band's start on the local conv channel axis; for
        the "recurrent" (head) band it is the start on the local head axis
        (always 0, heads are the whole tensor).
        """
        h = self.dims.num_householder
        g = self.dims.ngroups * self.dims.d_state
        g_local = self.ngroups_local * self.dims.d_state
        if name == _RECURRENT_BAND:
            return self.dims.nheads, self.nheads_local, 0
        if name not in self.conv_bands:
            raise KeyError(name)
        # Mamba2's x/B/C are the H == 1 value/key/query bands.
        kind, index = {"x": ("V", 0), "B": ("K", 0), "C": ("Q", 0)}.get(
            name, (name[0], int(name[1:]) if len(name) > 1 else 0)
        )
        if kind == "V":
            return self.d_inner, self.d_inner_local, index * self.d_inner_local
        if kind == "K":
            return g, g_local, h * self.d_inner_local + index * g_local
        return g, g_local, h * self.d_inner_local + h * g_local


@dataclass(frozen=True)
class SSMReshardTransfer:
    """One sub-block move of the snapshot reshard.

    band is "x"/"B"/"C" (conv channel axis) or "recurrent" (head axis).
    src_layer/dst_layer are local layer indices on each side; *_lo/*_hi are
    the local channel or head slice bounds.
    """

    src_rank: int
    dst_rank: int
    band: str
    global_layer: int
    src_layer: int
    dst_layer: int
    src_lo: int
    src_hi: int
    dst_lo: int
    dst_hi: int

    @property
    def is_conv(self) -> bool:
        """True if this transfer targets the conv state; False for recurrent."""
        return self.band != _RECURRENT_BAND


def plan_ssm_reshard(
    src_layouts: List[SSMShardLayout], dst_layouts: List[SSMShardLayout]
) -> List[SSMReshardTransfer]:
    """Plan the conv/recurrent sub-block moves from the prefill (src) layouts to
    the decode (dst) layouts: one transfer per (src rank, dst rank, global
    layer, band) where both the layer ranges and the channel ranges overlap.

    Ranks sharing (tp_rank, layer_start) hold identical SSM state (e.g.
    EP/DP replicas), so each shard is sourced from exactly one of them, the
    smallest global_rank. Deterministic given the layout lists, so both sides
    enumerate the same transfers in the same order.
    """
    bands = {layout.conv_bands for layout in (*src_layouts, *dst_layouts)}
    if len(bands) > 1:
        raise ValueError(f"source and destination SSM conv layouts differ: {sorted(bands)}")
    rep_rank: dict = {}
    for s in src_layouts:
        key = s.shard_key()
        if key not in rep_rank or s.global_rank < rep_rank[key]:
            rep_rank[key] = s.global_rank
    source_ranks = set(rep_rank.values())

    out: List[SSMReshardTransfer] = []
    for s in src_layouts:
        if s.global_rank not in source_ranks:
            continue
        s_lr = s.layer_range()
        for d in dst_layouts:
            layer_ov = intersect(s_lr, d.layer_range())
            if layer_ov is None:
                continue
            for band in (*s.conv_bands, _RECURRENT_BAND):
                _, s_size, s_off = s.band(band)
                _, d_size, d_off = d.band(band)
                s_glo = (s.tp_rank * s_size, s.tp_rank * s_size + s_size)
                d_glo = (d.tp_rank * d_size, d.tp_rank * d_size + d_size)
                chan_ov = intersect(s_glo, d_glo)
                if chan_ov is None:
                    continue
                lo, hi = chan_ov
                for g in range(layer_ov[0], layer_ov[1]):
                    out.append(
                        SSMReshardTransfer(
                            src_rank=s.global_rank,
                            dst_rank=d.global_rank,
                            band=band,
                            global_layer=g,
                            src_layer=g - s.layer_start,
                            dst_layer=g - d.layer_start,
                            src_lo=s_off + (lo - s_glo[0]),
                            src_hi=s_off + (hi - s_glo[0]),
                            dst_lo=d_off + (lo - d_glo[0]),
                            dst_hi=d_off + (hi - d_glo[0]),
                        )
                    )
    return out


def coalesce_ssm_transfers(transfers: List[SSMReshardTransfer]) -> List[SSMReshardTransfer]:
    """Merge transfers that continue each other on both sides into one range.

    Two transfers merge when they move the same state kind of the same layer
    between the same ranks and the second starts where the first ends on both
    the source and the destination channel (or head) axis. When the prefill and
    decode TP layouts match, every band of a layer merges, so each layer's
    state moves as one contiguous range per slot. The result is ordered by
    (src rank, dst rank, state kind, layer, source offset), so both sides of a
    two-sided transport derive the same sequence.
    """
    ordered = sorted(
        transfers,
        key=lambda t: (t.src_rank, t.dst_rank, not t.is_conv, t.src_layer, t.dst_layer, t.src_lo),
    )
    out: List[SSMReshardTransfer] = []
    for t in ordered:
        prev = out[-1] if out else None
        if (
            prev is not None
            and (prev.src_rank, prev.dst_rank, prev.is_conv, prev.src_layer, prev.dst_layer)
            == (t.src_rank, t.dst_rank, t.is_conv, t.src_layer, t.dst_layer)
            and prev.src_hi == t.src_lo
            and prev.dst_hi == t.dst_lo
        ):
            out[-1] = replace(prev, band=f"{prev.band}+{t.band}", src_hi=t.src_hi, dst_hi=t.dst_hi)
        else:
            out.append(t)
    return out


@functools.lru_cache(maxsize=256)
def coalesced_ssm_plan(
    src_layouts: Tuple[SSMShardLayout, ...], dst_layouts: Tuple[SSMShardLayout, ...]
) -> Tuple[SSMReshardTransfer, ...]:
    """``coalesce_ssm_transfers(plan_ssm_reshard(...))``, cached.

    Shard layouts do not change while an engine runs, so every handoff between
    the same instances reuses one plan instead of rebuilding it per request.
    """
    return tuple(coalesce_ssm_transfers(plan_ssm_reshard(list(src_layouts), list(dst_layouts))))
