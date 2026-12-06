# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""The DSA K/V offload runtime (``kv_offload.dsa_kv_offload.DSAKVOffload``) and its context-level
manager (``kv_offload.context.DSAKVOffloadManager``).

The kernels and the host memory are tested directly in ``test_dsa_kv_offload_kernels.py``; this
file covers what the runtime adds on top of them, with the same pool rig and all-HBM reference:
the offload's own memory layout and decode wiring, hot slots that follow the active requests,
staging plans, suspend/resume, side streams and telemetry, plus admission and configuration.
"""

import types

import numpy as np
import pytest
import torch

from megatron.core.transformer.experimental_attention_variant import dsa_gqa_flashinfer as fi
from tests.unit_tests.inference.kv_offload.test_dsa_kv_offload_kernels import (
    BLOCK,
    DIM,
    TOPK,
    PoolRig,
    lengths_of,
)

pytestmark = [
    pytest.mark.launch_on_gb200,
    pytest.mark.skipif(
        not torch.cuda.is_available()
        or torch.cuda.get_device_capability() not in ((10, 0), (10, 3)),
        reason="trtllm-gen token-sparse decode needs SM100/SM103",
    ),
    pytest.mark.skipif(not fi.HAVE_FLASHINFER_DSA, reason="FlashInfer DSA kernels missing"),
]


class Rig(PoolRig):
    """A ``DSAKVOffload`` over the pool rig's requests (``off``)."""

    def __init__(
        self,
        layers=2,
        requests=4,
        context=4096,
        rows_per_request=3,
        hot_rows=None,
        hot_slots=None,
        max_misses=None,
        stage_blocks=64,
        seed=0,
        side_stream_sms=0,
    ):
        from megatron.core.inference.contexts.attention_context.dsa_flashinfer_plan import (
            page_table_columns,
        )
        from megatron.core.inference.kv_offload.dsa_kv_offload import (
            DSAKVOffload,
            align_pool_blocks,
        )

        self._setup(layers, requests, context, rows_per_request, seed)
        blocks = align_pool_blocks(self.need_blocks + 64, layers, BLOCK, DIM * 2)
        assert blocks >= self.need_blocks
        self.off = self.state = DSAKVOffload(
            num_layers=layers,
            num_blocks=blocks,
            block_size=BLOCK,
            head_dim=DIM,
            dtype=torch.bfloat16,
            hot_slots=requests if hot_slots is None else hot_slots,
            hot_rows=hot_rows or [4 * TOPK] * layers,
            index_topk=TOPK,
            decode_tokens=rows_per_request,
            max_context=context,
            stage_blocks=stage_blocks,
            max_requests=requests,
            max_decode_rows=requests * rows_per_request,
            page_table_columns=page_table_columns(self.max_blocks, BLOCK, context, TOPK),
            max_kv_blocks=self.max_blocks,
            max_misses=max_misses,
            gather_sms=8,
            side_stream_sms=side_stream_sms,
        )
        self._fill()
        self.set_active(list(range(requests)))

    def set_active(self, request_ids):
        """A step with these active requests (block-table row i = request_ids[i])."""
        self.off.update_hot_slots(request_ids, self.B)
        self.off.transfer_hot_slots(non_blocking=False)

    def plan_and_gather(self, layer, topk, plan):
        return self.off.plan_and_gather(layer, topk, plan)

    def slot_of_request(self):
        return self.off._slot_of_request


def test_offload_decode_bit_exact():
    """The runtime's own layout and wiring (warmup, slot assignment, plan_and_gather, layer
    views) give the all-HBM outputs, cold and then warm."""
    rig = Rig()
    plan = rig.plan(lengths_of(rig, [4000, 3000, 2500, 4096]))
    topk = rig.select(plan)
    for _ in range(2):
        for layer in range(rig.L):
            ref, got = rig.step(layer, plan, topk)
            assert torch.equal(rig.live(ref, plan), rig.live(got, plan))
            assert not rig.check_invariants(layer)
    union, hits, misses, overflow = rig.layer_stats(0)
    assert hits > 0 and misses > 0 and overflow == 0


def test_paused_requests_give_back_their_hot_slots():
    """A request that is not active in a step (paused) loses its slot; when it is active again it
    takes a cold slot, and its outputs stay exact."""
    rig = Rig(hot_slots=3)
    rig.set_active([0, 1, 2])
    plan = rig.plan(lengths_of(rig, [4000, 3000, 2000]) + [[]])
    topk = rig.select(plan)
    rig.step(0, plan, topk)
    slot1 = rig.off._slot_of_request[1]
    rig.set_active([0, 2])  # request 1 paused
    assert 1 not in rig.off._slot_of_request and rig.off.requests_with_hot_slots == 2
    rig.set_active([0, 3, 2])  # request 3 takes the freed slot, rows reset
    assert rig.off._slot_of_request[3] == slot1
    assert (rig.off.tags[0][slot1] == -1).all() and (rig.off.map[0, slot1] == -1).all()
    rig.set_active([0, 1, 2])  # request 1 resumes: request 3 is gone, request 1 is cold
    assert rig.off._slot_of_request[1] == slot1
    ref, got = rig.step(0, plan, topk)
    assert torch.equal(rig.live(ref, plan), rig.live(got, plan))
    assert not rig.check_invariants(0)
    rig.off.use_hot_slots(False)
    assert (rig.off.hot_slot_rows == -1).all()
    rig.off.use_hot_slots(True)
    assert rig.off.hot_slot_rows[1] == slot1


def _stage_plan(rig, kv, prefill):
    rig.off.update_stage(kv, np.asarray(prefill), rig.B)
    rig.off.transfer_stage(rig.block_table, non_blocking=False)


def test_staging_plan_stages_what_fits():
    """``update_stage`` stages prefill requests in order while they fit (here only the first);
    ``staged_page_table`` maps them into the HBM staging area and the rest to the pool, and
    ``stage_union`` copies exactly the staging rows the unions reference (every other staging row
    keeps its old contents), each equal to its pool row."""
    stage_blocks = 20
    rig = Rig(stage_blocks=stage_blocks)
    kv = [3000, 10, 4096, 700]
    prefill = [0, 2, 3]
    _stage_plan(rig, kv, prefill)
    off, mb = rig.off, rig.off.memory_buffer
    staged_slot0 = 2 * off.pool_rows + off.stage_offset
    for layer in range(rig.L):
        pages = off.staged_page_table(layer, rig.page_table)
        key_rows, value_rows = off.key_value_rows(layer)
        base = layer * off.num_blocks * BLOCK
        off.stage_key_rows.fill_(7.0)
        off.stage_value_rows.fill_(7.0)
        # Unions: per request, a random half of its positions (as slots of the core page table).
        unions, sizes, picked = [], [], {}
        for b in prefill:
            pos = torch.randperm(kv[b], generator=rig.g, device="cuda")[: max(1, kv[b] // 2)]
            picked[b] = pos
            slots = pages[b, pos // 64].long() * 64 + pos % 64
            unions.append(slots.to(torch.int32))
            sizes.append(slots.numel())
        cols = -(-max(sizes) // 128) * 128
        u = torch.zeros(len(unions), cols, dtype=torch.int32, device="cuda")
        for i, s in enumerate(unions):
            u[i, : s.numel()] = s
        before = int(off.staged_rows.item())
        off.stage_union(layer, u, torch.tensor(sizes, dtype=torch.int32, device="cuda"))
        torch.cuda.synchronize()
        copied = int(off.staged_rows.item()) - before
        expected = 0
        for b in prefill:
            pos = picked[b]
            slot = pages[b, pos // 64].long() * 64 + pos % 64
            pool_slot = rig.block_table[b, pos // BLOCK].long() * BLOCK + pos % BLOCK
            assert torch.equal(key_rows[slot], mb[0, layer].reshape(-1, 1, 1, DIM)[pool_slot])
            assert torch.equal(value_rows[slot], mb[1, layer].reshape(-1, 1, 1, DIM)[pool_slot])
            in_stage = bool((slot + base >= staged_slot0).all())
            assert in_stage == (b == 0), (b, in_stage)
            expected += pos.numel() if in_stage else 0
        assert copied == expected
        untouched = (off.stage_key_rows == 7.0).all(dim=-1).flatten().sum().item()
        assert untouched == off.stage_key_rows.size(0) - expected
    assert off.unstaged_requests_total == 2


@pytest.mark.parametrize("release_host", [False, True], ids=["keep_host", "release_host"])
def test_suspend_releases_memory_and_keeps_addresses(release_host):
    """Suspend gives back the hot/staging HBM (and the host pool when asked); resume maps fresh
    memory at the same addresses, hot rows start cold, and decode stays exact."""
    rig = Rig()
    off = rig.off
    plan = rig.plan(lengths_of(rig, [4000, 3000, 2000, 1000]))
    topk = rig.select(plan)
    rig.step(0, plan, topk)
    pool = off.memory_buffer.clone()
    ptrs = (off.memory_buffer.data_ptr(), off.key_rows[0].data_ptr())
    free0, _ = torch.cuda.mem_get_info()
    off.suspend(release_host=release_host)
    free1, _ = torch.cuda.mem_get_info()
    assert free1 - free0 >= off.hbm_bytes
    assert off.host_mapped == (not release_host)
    off.resume()
    off.transfer_hot_slots(non_blocking=False)
    assert (off.tags[0] == -1).all() and (off.map == -1).all()
    assert (off.memory_buffer.data_ptr(), off.key_rows[0].data_ptr()) == ptrs
    if release_host:
        off.memory_buffer.copy_(pool)  # recompute mode: the requests are re-prefilled
    assert torch.equal(off.memory_buffer, pool)
    ref, got = rig.step(0, plan, topk)
    assert torch.equal(rig.live(ref, plan), rig.live(got, plan))


@pytest.mark.parametrize("side_stream_sms", [16, -1], ids=["green_context", "priority_stream"])
def test_side_stream_eager_and_graph(side_stream_sms):
    """Plan + gather on a side stream (a 16-SM green context, or a high-priority stream) are
    bit-exact eagerly and when captured in a CUDA graph with the attention."""
    rig = Rig(side_stream_sms=side_stream_sms, seed=5)
    base = [4000, 3500, 3000, 2600]
    plan = rig.plan(lengths_of(rig, base))
    topk = rig.select(plan)
    ref, got = rig.step(0, plan, topk)
    assert torch.equal(rig.live(ref, plan), rig.live(got, plan))
    q = rig.queries(plan.decode_rows)
    out = torch.empty_like(q)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        rig.offloaded(1, q, topk, plan, out)
    prev = topk
    for _ in range(3):
        prev = rig.select(plan, prev)
        topk.copy_(prev)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(rig.live(rig.reference(1, q, topk, plan), plan), rig.live(out, plan))
        assert not rig.check_invariants(1)


def test_telemetry_counts():
    rig = Rig()
    plan = rig.plan(lengths_of(rig, [4000, 3000, 2000, 1000]))
    topk = rig.select(plan)
    rig.step(0, plan, topk)
    s = rig.off.stats_dict()
    assert s["union_rows"] == s["hits"] + s["misses"] > 0
    assert s["gathered_bytes"] == s["misses"] * 2 * DIM * 2
    # Engine telemetry reads the device counters asynchronously, one read behind.
    rig.off.metrics()
    torch.cuda.synchronize()
    m = rig.off.metrics()
    assert m["kv_offload_hit_rate"] == 0.0
    assert m["kv_offload_gathered_gb"] == s["gathered_bytes"] / 1e9 > 0


def test_admission_reserves_final_lengths():
    """Requests are admitted while every resident request can reach its final length."""
    from megatron.core.inference.config import InferenceConfig
    from megatron.core.inference.kv_offload.context import DSAKVOffloadManager

    cfg = InferenceConfig(dsa_kv_offload=True, dsa_backend="flashinfer", max_requests=8)
    mgr = DSAKVOffloadManager(
        cfg,
        num_layers=2,
        block_size=BLOCK,
        head_dim=DIM,
        dtype_bytes=2,
        index_topk=TOPK,
        num_speculative_tokens=2,
        lookahead=6,
        max_requests=8,
        max_tokens=8192,
        max_kv_blocks=64,
    )
    mgr.pool_blocks = 41  # 40 usable

    def req(rid, prompt, out):
        return types.SimpleNamespace(
            request_id=rid,
            prompt_tokens=[0] * prompt,
            sampling_params=types.SimpleNamespace(num_tokens_to_generate=out),
        )

    a, b, c = req(1, 4000, 1000), req(2, 4000, 1000), req(3, 9000, 1000)
    assert mgr.admits(a)
    mgr.on_add(a)  # ceil(5006 / 256) = 20 blocks
    assert mgr.admits(b)
    mgr.on_add(b)
    assert not mgr.admits(c) and mgr.admission_waits == 1
    assert mgr.admits(a)  # already resident (a later chunk)
    mgr.on_release([1])
    assert not mgr.admits(c)  # 20 + 40 (capped at the pool) > 40
    mgr.on_release([2])
    assert mgr.admits(c)  # alone it always fits


def test_config_rejects_unsupported_combinations():
    from megatron.core.inference.config import InferenceConfig

    with pytest.raises(ValueError, match="flashinfer"):
        InferenceConfig(dsa_kv_offload=True, dsa_backend="triton")
    with pytest.raises(ValueError, match="host_gb"):
        InferenceConfig(dsa_kv_offload=True, dsa_backend="flashinfer", dsa_kv_offload_host_gb=-1)
    with pytest.raises(ValueError, match="unified_memory_level"):
        InferenceConfig(dsa_kv_offload=True, dsa_backend="flashinfer", unified_memory_level=1)
    with pytest.raises(ValueError, match="disaggregated"):
        InferenceConfig(dsa_kv_offload=True, dsa_backend="flashinfer", disaggregation_role="decode")


def test_disaggregated_transfer_is_rejected():
    """Disaggregation serves DSA models with MTP, but not with the offload, at every entry point."""
    from megatron.core.inference.config import InferenceConfig
    from megatron.core.inference.disaggregation.inference_state_handoff import (
        InferenceStateHandoffMixin,
    )
    from megatron.core.inference.kv_offload.context import DSAKVOffloadManager

    # Native disaggregation sets the role after the config is built (engine_factory): the
    # context's validation catches it.
    config = InferenceConfig(dsa_kv_offload=True, dsa_backend="flashinfer", max_requests=8)
    config.disaggregation_role = "decode"
    with pytest.raises(ValueError, match="disaggregated"):
        DSAKVOffloadManager.validate(
            config, dsa_backend="flashinfer", cache_dsa_indexer_keys=True, cache_mla_latent=False
        )

    engine = InferenceStateHandoffMixin.__new__(InferenceStateHandoffMixin)
    engine.context = types.SimpleNamespace(
        kv_offload=object(), cache_dsa_indexer_keys=True, num_speculative_tokens=2
    )
    for role in ("prefill", "decode"):
        with pytest.raises(NotImplementedError, match="offload"):
            engine.setup_kv_transfer(role)


def test_hot_buffers_below_the_union_bound_are_rejected():
    with pytest.raises(ValueError, match="top-k"):
        Rig(hot_rows=[2 * TOPK, 4 * TOPK])
