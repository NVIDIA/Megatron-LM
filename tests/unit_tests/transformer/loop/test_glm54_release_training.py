# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Tests for retained decoder visits and their communication lifetimes."""

import weakref
from types import SimpleNamespace

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.tensor_parallel import generalized_tensor_parallelism as gtp
from megatron.core.tensor_parallel.gtp_visits import VisitSchedule, active_schedule
from megatron.core.transformer.experimental_attention_variant import dsa_kv_prefetch as kv
from megatron.core.transformer.experimental_attention_variant.dsa import (
    get_dsa_index_sharing_payload,
    get_dsa_mtp_sharing_payload,
    split_mtp_forward_params,
)
from megatron.core.transformer.experimental_attention_variant.dsa_layout import (
    PACKED_CP_LAYOUT_MEMO_ATTR,
)
from megatron.core.transformer.loop.hybrid_stack import LoopResidualGate
from megatron.core.transformer.loop.live_recompute import dp_ranges, is_live, live_range, requested


def test_split_mtp_static_geometry_does_not_keep_activations():
    slot = PackedSeqParams(qkv_format="thd")
    slot.cp_partition_route = object()
    geometry = {"zigzag": slot, "contiguous": None}
    parent = get_dsa_index_sharing_payload(slot, None, None)
    parent.topk_by_layer[12] = torch.tensor([4, 3])
    live, layouts = split_mtp_forward_params(slot, geometry)
    assert live is layouts["zigzag"] and live is not slot
    assert layouts["contiguous"] is None and geometry["zigzag"] is slot
    assert live.cp_partition_route is slot.cp_partition_route
    sentinel = object()
    getattr(live, PACKED_CP_LAYOUT_MEMO_ATTR)["route"] = sentinel
    shared = get_dsa_mtp_sharing_payload(live, None, None, create=True)
    shared.latent_kv_by_layer[79] = torch.ones(8)
    old = weakref.ref(shared.latent_kv_by_layer[79])
    state = get_dsa_index_sharing_payload(live, None, None)
    assert state.topk_by_layer[12] is parent.topk_by_layer[12]
    state.topk_by_layer[79] = torch.tensor([1, 2])
    assert 79 not in parent.topk_by_layer
    second, _ = split_mtp_forward_params(slot, None)
    assert getattr(second, PACKED_CP_LAYOUT_MEMO_ATTR)["route"] is sentinel
    assert get_dsa_mtp_sharing_payload(second, None, None) is None
    assert get_dsa_mtp_sharing_payload(slot, None, None) is None
    del live, layouts, shared, state
    assert old() is None


def test_split_mtp_checkpoint_reads_its_own_forward():
    slot = PackedSeqParams(qkv_format="thd")

    def run(x, selected):
        params, _ = split_mtp_forward_params(slot, None)
        payload = get_dsa_mtp_sharing_payload(params, None, None, create=True)
        payload.topk_by_layer[79] = torch.tensor(selected)

        def checkpointed(y):
            current = get_dsa_mtp_sharing_payload(params, None, None)
            return y.index_select(0, current.topk_by_layer[79]).square().sum()

        return checkpoint(checkpointed, x, use_reentrant=True)

    x = torch.arange(1.0, 6.0, requires_grad=True)
    a = run(x, [1, 3])
    b = run(x, [2, 4])
    b.backward()
    torch.testing.assert_close(x.grad, torch.tensor([0.0, 0.0, 6.0, 0.0, 10.0]))
    a.backward()
    torch.testing.assert_close(x.grad, torch.tensor([0.0, 4.0, 6.0, 8.0, 10.0]))


def test_released_gate_and_gradient():
    cfg = SimpleNamespace(
        hidden_size=6, params_dtype=torch.float64, glm54_release_gate=True, loop_iterations=2
    )
    gate = LoopResidualGate(cfg, device="cpu")
    assert set(gate.state_dict()) == {"proj.weight", "proj.bias"}
    with torch.no_grad():
        gate.proj.weight.copy_(torch.arange(6).double().reshape(1, 6) / 13)
        gate.proj.bias.fill_(-0.033447265625)
    x = torch.linspace(-0.5, 1, 18, dtype=torch.float64).reshape(3, 1, 6).requires_grad_()
    y = (x.detach() * 2.5).requires_grad_()
    params = x, y, gate.proj.weight, gate.proj.bias
    beta = torch.nn.functional.linear(torch.nn.functional.rms_norm(x, (6,)), *params[2:]).sigmoid()
    ref = x + beta * (y - x)
    actual = gate(x, y)
    torch.testing.assert_close(actual, ref, rtol=0, atol=0)
    for a, b in zip(
        torch.autograd.grad(actual.sum(), params), torch.autograd.grad(ref.sum(), params)
    ):
        torch.testing.assert_close(a, b)


def test_per_visit_checkpoint_and_cleanup():
    cfg = SimpleNamespace(
        loop_dp_live_tail_blocks=(0, 0, 16, 0),
        loop_ring_live_recompute_modules=["layernorm", "mla_up_proj"],
    )
    assert list(dp_ranges(cfg, 1, 52, 108)) == [(52, 108, True)]
    assert list(dp_ranges(cfg, 2, 52, 108)) == [(52, 76, True), (76, 108, False)]
    with pytest.raises(RuntimeError, match="nonempty"):
        with live_range(cfg, 16):
            assert is_live() and requested("layernorm") and requested("mla_up_proj")
            with live_range(cfg, 1):
                pytest.fail("nested range should fail")
    assert not is_live() and not requested("layernorm")
    with pytest.raises(ValueError):
        list(dp_ranges(cfg, 2, 52, 82))


@pytest.mark.parametrize("mode", ["sync", "prefetch"])
def test_local_kv_matches_reverse_visits_and_does_not_alias(mode, monkeypatch):
    # CP2 simulation. Do not populate the output until wait(), which verifies
    # that the caller does not consume rank-major storage before completion.
    group = SimpleNamespace(size=lambda: 2, rank=lambda: 0)
    cfg = SimpleNamespace(
        loop_kv_rebuild_mode=mode, context_parallel_size=2, max_seqlen_per_dp_cp_rank=4
    )
    history = []

    def gather(dst, src, **kw):
        assert kw == {"group": group, "async_op": True}
        value = int(src[0, 0, 0, 0])
        history.append(("issue", value))

        def wait():
            history.append(("wait", value))
            dst.copy_(torch.cat([src, src + 10], dim=0))

        return SimpleNamespace(wait=wait)

    monkeypatch.setattr(torch.distributed, "all_gather_into_tensor", gather)
    keys = []
    index = torch.tensor([0, 1, 4, 5, 6, 7, 2, 3])
    for mb in (0, 1):
        stack = []
        with live_range(cfg, 3):
            for j in range(3):
                x = torch.full((4, 1, 1, 8), 3 * mb + j, dtype=torch.bfloat16, requires_grad=True)
                tail = x.detach()[: j + 1].clone() + 20
                token = kv.make_kv_rebuild(x, tail, index, group, label="r2")
                ref = torch.cat([torch.cat([x.detach(), x.detach() + 10])[index], tail]).view(-1, 8)
                stack.append((token, ref))
        keys.append(stack)
    for mb in (1, 0):
        restored = []
        for j, (token, ref) in enumerate(reversed(keys[mb])):
            item = token.rebuild_flat()
            assert not item.requires_grad
            if j < 2 and mode == "prefetch":
                assert history[-1] == ("issue", mb * 3 + 1 - j)
            restored.append((item, ref))
        for actual, ref in restored:
            torch.testing.assert_close(actual, ref, atol=0, rtol=0)
        with pytest.raises(RuntimeError, match="repeated"):
            keys[mb][0][0].rebuild_flat()
    assert history == [(op, i) for i in reversed(range(6)) for op in ("issue", "wait")]


def test_shard_lifetime_and_versions():
    group = SimpleNamespace(size=lambda: 2, rank=lambda: 0)
    cfg = SimpleNamespace(
        loop_kv_rebuild_mode="prefetch", context_parallel_size=2, max_seqlen_per_dp_cp_rank=4
    )
    all_rows = torch.zeros(8, 1, 1, 8, dtype=torch.bfloat16)
    order = torch.arange(8)
    with pytest.raises(RuntimeError, match="aliases"):
        with live_range(cfg, 1):
            kv.make_kv_rebuild(all_rows[:4], None, order, group, label="r1")
    local = all_rows[:4].clone()
    with live_range(cfg, 1):
        handle = kv.make_kv_rebuild(local, None, order, group, label="r1")
    local.add_(1)
    with pytest.raises(RuntimeError, match="changed"):
        handle.rebuild_flat()
    assert not is_live()


def test_dense_visit_order_certification_and_shared_parameter(monkeypatch):
    group = object()

    def weight(i):
        return SimpleNamespace(
            group=group,
            chain_id=1,
            _debug_name=f"layer.{i}",
            _unsharded_shape_padded=(4, 4),
            dtype=torch.bfloat16,
            _need_weight_prefetch=True,
            _need_weight_prefetch_bwd=True,
            is_cuda=False,
            _ag_ticket_fwd=i,
            _version=1,
            _prefetch_available=lambda: False,
            _verify_gathers=lambda: True,
        )

    a, b, c = (weight(i) for i in range(3))
    cache = SimpleNamespace(_slots=[SimpleNamespace(key=i, buf=None) for i in range(3)])
    monkeypatch.setattr(gtp, "GTP_CONFIG", SimpleNamespace(weight_prefetch=True))
    plan = VisitSchedule()

    def run(order):
        targets = []
        with plan.update(1):
            plan.begin_microbatch()
            for w in order:
                plan.enter(w, "fwd")
                plan.consumed(w, "fwd")
                targets.append(plan.target(w, "fwd", None, cache))
            plan.end_microbatch()
        return targets

    assert run([a, b, a, c]) == [None] * 4
    with pytest.raises(RuntimeError, match="rank disagreement"):
        plan.certify("different")
    plan.certify(plan.signature)
    assert run([a, b, a, c]) == [b, a, c, None]
    with pytest.raises(RuntimeError, match="unexpected"):
        run([a, c, a, b])
    assert active_schedule() is None
