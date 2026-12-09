# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Hetero TP/PP reshard of SSM conv/recurrent state (pure, CPU).

Builds a known global SSM state, shards it to a source (tp,pp) the exact way
MambaMixer does ([x|B|C] conv bands + head-sharded recurrent state, layers
split by PP), runs ``plan_ssm_reshard`` to a different destination (tp,pp), and asserts every
destination rank ends up byte-identical to a direct shard of the global state.
This validates the band/layer index math against the real sharding model
without a hybrid checkpoint (the residual gap is a real-model functional run).
"""

import pytest
import torch

from megatron.core.inference.disaggregation.ssm_reshard import (
    SSMShardLayout,
    SSMStateDims,
    coalesce_ssm_transfers,
    plan_ssm_reshard,
)


def apply_conv_transfer(t, src_conv, dst_conv):
    """Copy a conv sub-block in-memory (no transfer); conv is
    ``(num_layers, conv_dim_local, d_conv)`` -- the band slices the channel axis."""
    dst_conv[t.dst_layer, t.dst_lo : t.dst_hi, :] = src_conv[t.src_layer, t.src_lo : t.src_hi, :]


def apply_recurrent_transfer(t, src_recurrent, dst_recurrent):
    """Copy a recurrent-state sub-block in-memory; recurrent state is
    ``(num_layers, nheads_local, headdim, d_state)`` -- the band slices heads."""
    dst_recurrent[t.dst_layer, t.dst_lo : t.dst_hi, :, :] = src_recurrent[
        t.src_layer, t.src_lo : t.src_hi, :, :
    ]


# Global model dims (chosen divisible by the tp values under test).
NHEADS, HEADDIM, DSTATE, NGROUPS, DCONV = 8, 4, 2, 2, 3
M = 4  # global SSM layers
D_INNER = NHEADS * HEADDIM  # 32
G = NGROUPS * DSTATE  # 4  (B and C band global size)
CONV_DIM = D_INNER + 2 * G  # 40


def _global_state():
    """Distinct value per (layer, channel, ...) so any mis-slice is caught."""
    conv = torch.arange(M * CONV_DIM * DCONV, dtype=torch.float32).reshape(M, CONV_DIM, DCONV)
    recurrent = (
        torch.arange(M * NHEADS * HEADDIM * DSTATE, dtype=torch.float32).reshape(
            M, NHEADS, HEADDIM, DSTATE
        )
        + 10_000.0
    )
    return conv, recurrent


def _layouts(tp, pp):
    """One SSMShardLayout per rank for a (tp, pp) instance; rank = p*tp + r.
    PP splits the M layers evenly (contiguous per stage)."""
    per = M // pp
    out = {}
    for p in range(pp):
        for r in range(tp):
            rank = p * tp + r
            out[rank] = SSMShardLayout(
                global_rank=rank,
                tp_size=tp,
                tp_rank=r,
                layer_start=p * per,
                num_layers=per,
                dims=SSMStateDims(
                    nheads=NHEADS, headdim=HEADDIM, d_state=DSTATE, ngroups=NGROUPS, d_conv=DCONV
                ),
            )
    return out


def _shard(conv_g, recurrent_g, lay: SSMShardLayout):
    """Shard the global state to one rank exactly as MambaMixer does."""
    s, e = lay.layer_range()
    r, tp = lay.tp_rank, lay.tp_size
    di_l = D_INNER // tp
    g_l = (NGROUPS // tp) * DSTATE
    x = conv_g[s:e, 0:D_INNER][:, r * di_l : (r + 1) * di_l]
    b = conv_g[s:e, D_INNER : D_INNER + G][:, r * g_l : (r + 1) * g_l]
    c = conv_g[s:e, D_INNER + G : D_INNER + 2 * G][:, r * g_l : (r + 1) * g_l]
    conv_l = torch.cat([x, b, c], dim=1).contiguous()
    nh_l = NHEADS // tp
    recurrent_l = recurrent_g[s:e, r * nh_l : (r + 1) * nh_l, :, :].contiguous()
    return conv_l, recurrent_l


@pytest.mark.parametrize(
    "src,dst",
    [
        ((2, 1), (1, 1)),  # TP2 -> TP1 (band merge)
        ((1, 1), (2, 1)),  # TP1 -> TP2 (band split)
        ((1, 2), (1, 1)),  # PP2 -> PP1 (layer merge)
        ((1, 1), (1, 2)),  # PP1 -> PP2 (layer split)
        ((2, 2), (1, 1)),  # both axes hetero
        ((2, 1), (2, 1)),  # identity
    ],
)
@pytest.mark.parametrize("coalesce", [False, True])
def test_ssm_reshard_reconstructs_destination(src, dst, coalesce):
    conv_g, recurrent_g = _global_state()
    src_lay, dst_lay = _layouts(*src), _layouts(*dst)

    # Source per-rank tensors (as a prefill instance would hold them).
    src_t = {rk: _shard(conv_g, recurrent_g, lay) for rk, lay in src_lay.items()}
    # Destination buffers, zero-filled at each rank's local shape.
    dst_t = {}
    for rk, lay in dst_lay.items():
        dst_t[rk] = (
            torch.zeros(lay.num_layers, lay.conv_dim_local, DCONV),
            torch.zeros(lay.num_layers, lay.nheads_local, HEADDIM, DSTATE),
        )

    plan = plan_ssm_reshard(list(src_lay.values()), list(dst_lay.values()))
    if coalesce:
        plan = coalesce_ssm_transfers(plan)
    for t in plan:
        if t.is_conv:
            apply_conv_transfer(t, src_t[t.src_rank][0], dst_t[t.dst_rank][0])
        else:
            apply_recurrent_transfer(t, src_t[t.src_rank][1], dst_t[t.dst_rank][1])

    # Every destination rank must match a direct shard of the global state.
    for rk, lay in dst_lay.items():
        want_conv, want_recurrent = _shard(conv_g, recurrent_g, lay)
        assert torch.equal(dst_t[rk][0], want_conv), f"conv mismatch at rank {rk} ({src}->{dst})"
        assert torch.equal(
            dst_t[rk][1], want_recurrent
        ), f"recurrent mismatch at rank {rk} ({src}->{dst})"


def test_ssm_rejects_indivisible_groups():
    """ngroups < tp_size would truncate the B/C bands to zero width; reject it
    up front instead of silently dropping state."""
    with pytest.raises(ValueError):
        SSMShardLayout(
            global_rank=0,
            tp_size=4,
            tp_rank=0,
            layer_start=0,
            num_layers=1,
            dims=SSMStateDims(nheads=8, headdim=HEADDIM, d_state=DSTATE, ngroups=2, d_conv=DCONV),
        )


def test_ssm_dedupes_replica_sources():
    """Two source ranks holding the same SSM shard (same tp_rank+layer_start,
    e.g. EP/DP replicas) are deduped: the shard is sourced from exactly one of
    them (smallest global_rank), so no duplicate sends."""

    def _lay(gr):
        return SSMShardLayout(
            global_rank=gr,
            tp_size=1,
            tp_rank=0,
            layer_start=0,
            num_layers=M,
            dims=SSMStateDims(
                nheads=NHEADS, headdim=HEADDIM, d_state=DSTATE, ngroups=NGROUPS, d_conv=DCONV
            ),
        )

    plan = plan_ssm_reshard([_lay(0), _lay(1)], [_lay(2)])
    assert {t.src_rank for t in plan} == {0}  # only the smallest-rank replica sources


def test_layout_wire_roundtrip():
    """Layouts cross the coordinator as plain dicts (asdict) and are rebuilt
    via SSMShardLayout(**dict); the nested dims dict must coerce back to
    SSMStateDims."""
    import dataclasses

    lay = SSMShardLayout(
        global_rank=1,
        tp_size=2,
        tp_rank=1,
        layer_start=0,
        num_layers=M,
        dims=SSMStateDims(
            nheads=NHEADS, headdim=HEADDIM, d_state=DSTATE, ngroups=NGROUPS, d_conv=DCONV
        ),
    )
    rebuilt = SSMShardLayout(**dataclasses.asdict(lay))
    assert rebuilt == lay
    assert rebuilt.conv_dim_local == lay.conv_dim_local


# Gated DeltaProduct: H Householder reflections pack the conv channels as
# [V0 .. V(H-1) | K0 .. K(H-1) | Q], each section TP-sharded on its own
# (gated_delta_product._get_conv_checkpoint_split_layout).
H = 3
GDP_CONV_DIM = H * D_INNER + (H + 1) * G


def _gdp_layouts(tp, pp, num_householder=H):
    per = M // pp
    dims = SSMStateDims(
        nheads=NHEADS,
        headdim=HEADDIM,
        d_state=DSTATE,
        ngroups=NGROUPS,
        d_conv=DCONV,
        num_householder=num_householder,
    )
    layouts = {}
    for p in range(pp):
        for r in range(tp):
            rank = p * tp + r
            layouts[rank] = SSMShardLayout(
                global_rank=rank,
                tp_size=tp,
                tp_rank=r,
                layer_start=p * per,
                num_layers=per,
                dims=dims,
            )
    return layouts


def _gdp_shard(conv_g, lay: SSMShardLayout):
    """Shard a global GDP conv state the way the GDP mixer packs its local channels."""
    s, e = lay.layer_range()
    r, tp = lay.tp_rank, lay.tp_size
    di_l, g_l = D_INNER // tp, G // tp
    sections, offset = [], 0
    for width, local in [(D_INNER, di_l)] * H + [(G, g_l)] * (H + 1):
        sections.append(conv_g[s:e, offset + r * local : offset + (r + 1) * local])
        offset += width
    return torch.cat(sections, dim=1).contiguous()


@pytest.mark.parametrize("src,dst", [((1, 1), (1, 1)), ((2, 1), (1, 1)), ((1, 1), (2, 2))])
@pytest.mark.parametrize("coalesce", [False, True])
def test_gdp_conv_reshard_reconstructs_destination(src, dst, coalesce):
    conv_g = torch.arange(M * GDP_CONV_DIM * DCONV, dtype=torch.float32).reshape(
        M, GDP_CONV_DIM, DCONV
    )
    src_lay, dst_lay = _gdp_layouts(*src), _gdp_layouts(*dst)
    for lay in (*src_lay.values(), *dst_lay.values()):
        assert lay.conv_dim_local == GDP_CONV_DIM // lay.tp_size
    src_t = {rk: _gdp_shard(conv_g, lay) for rk, lay in src_lay.items()}
    dst_t = {
        rk: torch.zeros(lay.num_layers, lay.conv_dim_local, DCONV) for rk, lay in dst_lay.items()
    }
    plan = plan_ssm_reshard(list(src_lay.values()), list(dst_lay.values()))
    if coalesce:
        plan = coalesce_ssm_transfers(plan)
    for t in plan:
        if t.is_conv:
            apply_conv_transfer(t, src_t[t.src_rank], dst_t[t.dst_rank])
    for rk, lay in dst_lay.items():
        assert torch.equal(dst_t[rk], _gdp_shard(conv_g, lay)), f"rank {rk} ({src}->{dst})"


def test_mamba2_layout_is_the_single_householder_case():
    mamba2 = _layouts(1, 1)[0]
    assert mamba2.conv_bands == ("x", "B", "C")
    assert mamba2.conv_dim_local == CONV_DIM
    assert [mamba2.band(b) for b in mamba2.conv_bands] == [
        (D_INNER, D_INNER, 0),
        (G, G, D_INNER),
        (G, G, D_INNER + G),
    ]


def test_ssm_reshard_rejects_mismatched_householder_counts():
    with pytest.raises(ValueError, match="conv layouts differ"):
        plan_ssm_reshard(list(_gdp_layouts(1, 1).values()), list(_layouts(1, 1).values()))


@pytest.mark.parametrize("layouts", [_layouts, _gdp_layouts], ids=["mamba2", "gdp"])
@pytest.mark.parametrize("src,dst", [((1, 1), (1, 1)), ((2, 2), (2, 2)), ((2, 1), (1, 2))])
def test_coalesced_ssm_plan_is_one_range_per_layer_when_layouts_match(layouts, src, dst):
    src_lay, dst_lay = layouts(*src), layouts(*dst)
    plan = plan_ssm_reshard(list(src_lay.values()), list(dst_lay.values()))
    merged = coalesce_ssm_transfers(plan)
    # Coalescing moves the same elements with no more ranges.
    for is_conv in (True, False):
        moved = lambda ts: sorted(
            (t.dst_rank, t.dst_layer, i)
            for t in ts
            if t.is_conv == is_conv
            for i in range(t.dst_lo, t.dst_hi)
        )
        assert moved(merged) == moved(plan)
    assert len(merged) <= len(plan)
    # No range crosses a layer slot on either side.
    for t in merged:
        s, d = src_lay[t.src_rank], dst_lay[t.dst_rank]
        width = (lambda lay: lay.conv_dim_local) if t.is_conv else (lambda lay: lay.nheads_local)
        assert 0 <= t.src_lo < t.src_hi <= width(s) and 0 <= t.dst_lo < t.dst_hi <= width(d)
        assert 0 <= t.src_layer < s.num_layers and 0 <= t.dst_layer < d.num_layers
    if src == dst:
        # Matched layouts: one whole-slot conv range and one recurrent range per layer.
        for rank, lay in dst_lay.items():
            mine = [t for t in merged if t.dst_rank == rank]
            assert sorted((t.dst_layer, t.is_conv) for t in mine) == sorted(
                (layer, is_conv) for layer in range(lay.num_layers) for is_conv in (True, False)
            )
            for t in mine:
                full = lay.conv_dim_local if t.is_conv else lay.nheads_local
                assert (t.src_lo, t.src_hi, t.dst_lo, t.dst_hi) == (0, full, 0, full)
    # Deterministic: both sides of a two-sided transport derive the same order.
    assert coalesce_ssm_transfers(list(reversed(plan))) == merged
