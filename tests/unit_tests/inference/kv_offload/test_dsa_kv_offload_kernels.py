# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""DSA K/V offload kernels (``kv_offload.dsa_kv_offload_kernels``) and host memory
(``kv_offload.host_memory``), called directly, against the all-HBM attention path.

``KernelRig`` lays out an offload's memory as the engine will: one VA range holding the K and V
pools in host memory on the GPU's NUMA node and, behind them in HBM, per-layer hot rows and a
prefill staging area, so that a hot or staging row has the same slot id in its layer's K and V
views. Every decode check runs trtllm-gen token-sparse attention twice on the same queries and
selections: once as the FlashInfer DSA backend does without the offload (``_token_core``:
FlashInfer's own slot translation, every row read from the pool) and once over the ``plan``
kernel's slot table after the ``copy_rows`` gather into the hot rows, and requires bit-identical
outputs. Hot-buffer invariants are checked independently of the reference: every resident row
equals its pool row, the position map and the tags agree, no position is resident twice, and
every slot the attention reads is in range.
"""

import math
import types

import pytest
import torch

from megatron.core.inference.contexts.attention_context.dsa_flashinfer_plan import (
    fill_page_table,
    page_table_columns,
)
from megatron.core.inference.kv_offload import dsa_kv_offload_kernels as kernels
from megatron.core.inference.kv_offload import host_memory
from megatron.core.transformer.experimental_attention_variant import dsa_gqa_flashinfer as fi

pytestmark = [
    pytest.mark.launch_on_gb200,
    pytest.mark.skipif(
        not torch.cuda.is_available()
        or torch.cuda.get_device_capability() not in ((10, 0), (10, 3)),
        reason="trtllm-gen token-sparse decode needs SM100/SM103",
    ),
    pytest.mark.skipif(not fi.HAVE_FLASHINFER_DSA, reason="FlashInfer DSA kernels missing"),
]

BLOCK, DIM, HEADS, TOPK = 256, 256, 16, 512
SCALE = 1.0 / math.sqrt(DIM)
ROW_BYTES = DIM * 2  # BF16, one KV head
_CHUNK = 1 << 30
_HOST_NUMA, _DEVICE = 3, 1  # CU_MEM_LOCATION_TYPE_HOST_NUMA, CU_MEM_LOCATION_TYPE_DEVICE


def _core():
    return fi._persistent(torch.cuda.current_device(), HEADS, 4096)[:2]


def attend(query, slot_tables, lengths, key_rows, value_rows, out):
    """trtllm-gen token-sparse attention (page size 1) over explicit ``[rows, 2, K]`` slot tables
    of the row views, with the FlashInfer DSA backend's decode-core arguments."""
    core_ws, counters = _core()
    fi.trtllm_batch_decode_with_kv_cache(
        query,
        (key_rows, value_rows),
        core_ws,
        slot_tables,
        lengths,
        TOPK,
        bmm1_scale=SCALE,
        bmm2_scale=1.0,
        out=out,
        backend="trtllm-gen",
        uses_shared_paged_kv_idx=False,
        multi_ctas_kv_counter_buffer=counters,
        sparse_top_k=TOPK,
    )
    return out


class PoolRig:
    """``requests`` requests of up to ``context`` tokens with a random paged layout over a
    ``layers``-layer K/V pool, plus decode-path plans, top-k selections, queries and the all-HBM
    reference. Subclasses build the pool and the hot-buffer state (``state``, which provides
    ``memory_buffer``, ``tags``, ``map``, ``hot_base``, ``hot_rows``, ``slot_tables``, ``stats``
    and ``key_value_rows``) and implement ``plan_and_gather`` and ``slot_of_request``."""

    state = None

    def _setup(self, layers, requests, context, rows_per_request, seed):
        self.g = torch.Generator(device="cuda").manual_seed(seed)
        self.L, self.B, self.R = layers, requests, rows_per_request
        self.max_blocks = context // BLOCK
        self.context = context
        self.need_blocks = requests * self.max_blocks + 1

    def _fill(self):
        mb = self.state.memory_buffer
        mb.copy_(torch.randn(mb.shape, generator=self.g, device="cuda").to(mb.dtype))
        perm = torch.randperm(self.B * self.max_blocks, generator=self.g, device="cuda")
        self.block_table = perm.view(self.B, self.max_blocks).to(torch.int32).contiguous()
        self.page_table = torch.zeros(
            self.B,
            page_table_columns(self.max_blocks, BLOCK, self.context, TOPK),
            dtype=torch.int32,
            device="cuda",
        )
        fill_page_table(self.block_table, BLOCK, self.page_table)

    def plan(self, lengths):
        """Decode-path plan: request b adds rows with key counts ``lengths[b]`` (a list; empty
        for a request without rows), padded to B * R rows."""
        req, lens = [], []
        for b, ls in enumerate(lengths):
            req += [b] * len(ls)
            lens += list(ls)
        pad = self.B * self.R - len(req)
        req += [0] * pad
        lens += [0] * pad
        as_t = lambda x: torch.tensor(x, dtype=torch.int32, device="cuda")
        return types.SimpleNamespace(
            decode_rows=len(req),
            decode_requests=as_t(req),
            decode_lengths=as_t(lens),
            page_table=self.page_table,
        )

    def select(self, plan, previous=None, keep=0.5):
        """Each live row's top-k: distinct positions below its key count, descending, -1 last;
        ``keep`` of them drawn from ``previous`` (the last step's selection) where possible."""
        rows = plan.decode_rows
        out = torch.full((rows, TOPK), -1, dtype=torch.int32, device="cuda")
        for r in range(rows):
            n = int(plan.decode_lengths[r])
            if n == 0:
                continue
            k = min(TOPK, n)
            pool = torch.randperm(n, generator=self.g, device="cuda")[:k]
            if previous is not None:
                old = previous[r][(previous[r] >= 0) & (previous[r] < n)]
                take = old[: int(keep * k)]
                rest = pool[~torch.isin(pool, take)][: k - take.numel()]
                pool = torch.cat((take, rest))
            out[r, :k] = pool.sort(descending=True).values.to(torch.int32)
        return out

    def queries(self, rows):
        return torch.randn(rows, HEADS, DIM, generator=self.g, device="cuda").to(torch.bfloat16)

    def reference(self, layer, q, topk, plan):
        """The all-HBM path: FlashInfer's slot translation, every row read from the pool."""
        out = torch.empty_like(q)
        mb = self.state.memory_buffer
        fi._token_core(
            q,
            topk,
            plan.decode_requests,
            plan.page_table,
            mb[0, layer].reshape(-1, 1, 1, DIM),
            mb[1, layer].reshape(-1, 1, 1, DIM),
            out,
            index_topk=TOPK,
            scale=SCALE,
            core=_core(),
        )
        return out

    def offloaded(self, layer, q, topk, plan, out=None):
        out = torch.empty_like(q) if out is None else out
        slots, lengths = self.plan_and_gather(layer, topk, plan)
        key_rows, value_rows = self.state.key_value_rows(layer)
        return attend(q, slots, lengths, key_rows, value_rows, out)

    def live(self, out, plan):
        """Output rows that have keys (padding rows are left to the caller)."""
        return out[plan.decode_lengths > 0]

    def check_invariants(self, layer):
        st, bad = self.state, []
        tags, mp = st.tags[layer], st.map[layer]
        mb = st.memory_buffer
        C = tags.size(1)
        key_rows, value_rows = st.key_value_rows(layer)
        for b, slot in self.slot_of_request().items():
            t = tags[slot]
            held = (t >= 0).nonzero().flatten()
            if held.numel():
                if not torch.equal(mp[slot, t[held].long()].long(), held):
                    bad.append(f"layer {layer} request {b}: map[tag[s]] != s")
                if torch.unique(t[held]).numel() != held.numel():
                    bad.append(f"layer {layer} request {b}: duplicate tags")
                pos = t[held].long()
                pool = self.block_table[b, pos // BLOCK].long() * BLOCK + pos % BLOCK
                hot = st.hot_base[layer] + slot * C + held
                for rows, kv in ((key_rows, 0), (value_rows, 1)):
                    if not torch.equal(rows[hot], mb[kv, layer].reshape(-1, 1, 1, DIM)[pool]):
                        bad.append(f"layer {layer} request {b} kv {kv}: hot row != pool row")
            if int((mp[slot] >= 0).sum()) != held.numel():
                bad.append(f"layer {layer} request {b}: map entries != tags")
        st_tables = st.slot_tables
        if ((st_tables < -1) | (st_tables >= key_rows.size(0))).any():
            bad.append("slot out of range")
        return bad

    def step(self, layer, plan, topk, q=None):
        q = self.queries(plan.decode_rows) if q is None else q
        ref = self.reference(layer, q, topk, plan)
        got = self.offloaded(layer, q, topk, plan)
        torch.cuda.synchronize()
        return ref, got

    def layer_stats(self, layer):
        """Cumulative (union rows, hits, misses, overflow) of ``layer``."""
        return self.state.stats[layer].tolist()

    def plan_and_gather(self, layer, topk, plan):
        raise NotImplementedError

    def slot_of_request(self):
        raise NotImplementedError


class KernelRig(PoolRig):
    """The offload's memory and hot-buffer state built from ``host_memory`` and driven by the
    kernels directly. Request b of the block table holds hot slot b while ``hot_slots`` lasts."""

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
    ):
        self._setup(layers, requests, context, rows_per_request, seed)
        self.state = self
        dev = torch.cuda.current_device()
        i32 = dict(dtype=torch.int32, device="cuda")
        self.numa = host_memory.host_numa_id(dev)
        granule = host_memory.granularity(self.numa, dev)
        # Each layer's K (or V) pool is a whole number of mapping granules.
        step = granule // math.gcd(granule, layers * BLOCK * ROW_BYTES)
        self.num_blocks = -(-self.need_blocks // step) * step
        nb = self.num_blocks * BLOCK
        P = layers * nb  # pool rows of K (or V)
        self.hot_rows = hot_rows or [4 * TOPK] * layers
        self.hot_slots = requests if hot_slots is None else hot_slots
        offsets, offset = [], 0
        for c in self.hot_rows:
            offsets.append(offset)
            offset += self.hot_slots * c
        self.stage_blocks = stage_blocks
        stage_rows = stage_blocks * BLOCK
        self.pool_bytes = P * ROW_BYTES
        self.extra_bytes = -(-(offset + stage_rows) * ROW_BYTES // granule) * granule
        E = self.extra_bytes // ROW_BYTES
        # [K pool | V pool | K hot + staging | gap | V hot + staging]: from a layer's K and V
        # bases, the hot and staging rows sit at the same offsets.
        total = 3 * self.pool_bytes + self.extra_bytes
        self.range = host_memory.reserve(total, granule, dev)
        self.range.map("host", 0, 2 * self.pool_bytes, True, self.numa, _CHUNK)
        self._map_hbm()
        flat = host_memory.byte_view(self.range.base, total, dev).view(torch.bfloat16)
        rows = flat.view(-1, 1, 1, DIM)
        self.memory_buffer = flat[: 2 * P * DIM].view(2, layers, self.num_blocks, BLOCK, 1, DIM)
        self.key_rows = [rows[l * nb : 2 * P + E] for l in range(layers)]
        self.value_rows = [rows[P + l * nb : 3 * P + E] for l in range(layers)]
        self.hot_base = [2 * P + offsets[l] - l * nb for l in range(layers)]
        self.stage_slot0 = [2 * P + offset - l * nb for l in range(layers)]
        self.stage_key_rows = rows[2 * P + offset : 2 * P + offset + stage_rows]
        self.stage_value_rows = rows[3 * P + offset : 3 * P + offset + stage_rows]

        # Hot-buffer state, per layer.
        self.tags = [torch.full((self.hot_slots, c), -1, **i32) for c in self.hot_rows]
        self.last_use = [torch.full((self.hot_slots, c), -1, **i32) for c in self.hot_rows]
        self.map = torch.full(
            (layers, self.hot_slots, context), -1, dtype=torch.int16, device="cuda"
        )
        self.steps = torch.zeros(layers, **i32)
        self.miss_count = torch.zeros(layers, **i32)
        rows_max = requests * rows_per_request
        self.miss_src = torch.zeros(rows_max * TOPK, **i32)
        self.miss_dst = torch.zeros(rows_max * TOPK, **i32)
        self.slot_tables = torch.full((rows_max, 2, TOPK), -1, **i32)
        self.lengths = torch.zeros(rows_max, **i32)
        self.victims = torch.zeros(requests, kernels._pow2(max(self.hot_rows)), **i32)
        self.bits = torch.zeros(self.hot_slots, -(-context // 32), **i32)
        self.prefix = torch.zeros_like(self.bits)
        self.stats = torch.zeros(layers, 4, dtype=torch.int64, device="cuda")
        self.max_misses = rows_per_request * TOPK if max_misses is None else max_misses
        self.hot_slot = torch.full((requests,), -1, **i32)
        self.hot_slot[: min(requests, self.hot_slots)] = torch.arange(
            min(requests, self.hot_slots), **i32
        )
        # Prefill staging.
        self.stamps = torch.zeros(max(stage_rows, 1), **i32)
        self.stage_counter = torch.zeros(1, **i32)
        self.staged_rows = torch.zeros(1, dtype=torch.int64, device="cuda")
        self._fill()

    def _map_hbm(self):
        dev = torch.cuda.current_device()
        self.range.map("hot_k", 2 * self.pool_bytes, self.extra_bytes, False, dev, _CHUNK)
        self.range.map("hot_v", 3 * self.pool_bytes, self.extra_bytes, False, dev, _CHUNK)

    def __del__(self):
        try:
            if getattr(self, "range", None) is not None and self.range.base:
                torch.cuda.synchronize()
                self.range.release()
        except Exception:  # pylint: disable=broad-except
            pass

    def key_value_rows(self, layer):
        return self.key_rows[layer], self.value_rows[layer]

    def slot_of_request(self):
        return {b: int(s) for b, s in enumerate(self.hot_slot.tolist()) if s >= 0}

    def plan_and_gather(self, layer, topk, plan):
        kernels.bump(self.steps[layer : layer + 1], self.miss_count[layer : layer + 1])
        kernels.plan(
            topk,
            plan.decode_requests,
            plan.decode_lengths,
            self.hot_slot,
            plan.page_table,
            self.tags[layer],
            self.last_use[layer],
            self.map[layer],
            self.steps[layer : layer + 1],
            self.miss_src,
            self.miss_dst,
            self.miss_count[layer : layer + 1],
            self.slot_tables,
            self.lengths,
            self.stats[layer],
            self.victims,
            self.bits,
            self.prefix,
            nreq=plan.page_table.size(0),
            rows_per_request=self.R,
            max_misses=self.max_misses,
            hot_base=self.hot_base[layer],
        )
        kernels.copy_rows(
            self.key_rows[layer],
            self.value_rows[layer],
            self.miss_src,
            self.miss_dst,
            self.miss_count[layer : layer + 1],
            8,
        )
        return self.slot_tables[: plan.decode_rows], self.lengths[: plan.decode_rows]

    def plan_stage(self, kv, prefill):
        """Stage the prefill requests' blocks in order while they fit the staging area; returns
        the staged requests and the union core's page table builder (staged requests' pages
        point into the staging area, the others' into the pool)."""
        req, blk, used, staged = [], [], 0, []
        table = torch.zeros(self.B, self.max_blocks, dtype=torch.int32)
        for b in prefill:
            n = -(-kv[b] // BLOCK)
            if used + n > self.stage_blocks:
                break
            req += [b] * n
            blk += list(range(n))
            table[b, :n] = torch.arange(used, used + n)
            staged.append(b)
            used += n
        cap = max(self.stage_blocks, 1)
        as_t = lambda x: torch.tensor(x + [0] * (cap - len(x)), dtype=torch.int32, device="cuda")
        self.stage_req, self.stage_blk = as_t(req), as_t(blk)
        self.stage_count = torch.tensor([len(req)], dtype=torch.int32, device="cuda")
        stage_pages = torch.zeros_like(self.page_table)
        fill_page_table(table.cuda(), BLOCK, stage_pages)
        is_staged = torch.zeros(self.B, 1, dtype=torch.bool, device="cuda")
        is_staged[staged] = True

        def pages(layer):
            page0 = self.stage_slot0[layer] // 64
            return torch.where(is_staged, stage_pages + page0, self.page_table)

        return staged, pages

    def stage(self, layer, unions=None, sizes=None):
        """Copy into the staging area the rows ``unions`` reference, or (no unions) the staged
        requests' whole histories."""
        if unions is not None:
            kernels.bump(self.stage_counter)
            kernels.mark_union(
                unions, sizes, self.stamps, self.stage_counter, self.stage_slot0[layer]
            )
        kernels.stage_rows(
            self.key_rows[layer],
            self.value_rows[layer],
            self.stage_key_rows,
            self.stage_value_rows,
            self.stamps,
            self.stage_counter,
            self.block_table,
            self.stage_req,
            self.stage_blk,
            self.stage_count,
            self.staged_rows,
            BLOCK,
            8,
            unions is not None,
        )


def lengths_of(rig, base, rows=None):
    """Key counts of each request's ``rows`` decode-path rows ending at ``base[b]``."""
    rows = rig.R if rows is None else rows
    return [[n - rows + 1 + j for j in range(rows)] for n in base]


def test_cold_then_warm_bit_exact():
    rig = KernelRig()
    plan = rig.plan(lengths_of(rig, [4000, 3000, 2500, 4096]))
    topk = rig.select(plan)
    for layer in range(rig.L):
        ref, got = rig.step(layer, plan, topk)
        assert torch.equal(rig.live(ref, plan), rig.live(got, plan))
        union, hits, misses, overflow = rig.layer_stats(layer)
        assert hits == 0 and misses == union and overflow == 0 and union > TOPK
        assert not rig.check_invariants(layer)
    # Same selections again: every row is a hit except positions at or past each request's first
    # row, which a forward rewrites (they are invalidated and gathered again).
    before = rig.layer_stats(0)
    ref, got = rig.step(0, plan, topk)
    assert torch.equal(rig.live(ref, plan), rig.live(got, plan))
    after = rig.layer_stats(0)
    rewritten = 0
    for b in range(rig.B):
        rows = (plan.decode_requests == b) & (plan.decode_lengths > 0)
        frontier = int(plan.decode_lengths[rows].min()) - 1
        rewritten += int(torch.unique(topk[rows][topk[rows] >= frontier]).numel())
    assert after[2] - before[2] == rewritten < rig.B * rig.R + 1
    assert after[1] - before[1] == after[0] - before[0] - rewritten


def test_identical_rows_dedup():
    rig = KernelRig()
    plan = rig.plan([[4000, 4000, 4000]] + [[]] * (rig.B - 1))
    one = rig.select(plan)
    one[1] = one[0]
    one[2] = one[0]
    ref, got = rig.step(0, plan, one)
    assert torch.equal(rig.live(ref, plan), rig.live(got, plan))
    assert rig.layer_stats(0)[0] == TOPK


def test_eviction_over_many_steps():
    """The union over time far exceeds the hot buffer; LRU evicts and stays exact."""
    rig = KernelRig(hot_rows=[3 * TOPK, 4 * TOPK])
    base = [4000, 3500, 3000, 2600]
    topk = None
    for step in range(10):
        plan = rig.plan(lengths_of(rig, [n + step * 3 for n in base]))
        topk = rig.select(plan, topk, keep=0.5)
        for layer in range(rig.L):
            ref, got = rig.step(layer, plan, topk)
            assert torch.equal(rig.live(ref, plan), rig.live(got, plan)), (step, layer)
            assert not rig.check_invariants(layer), rig.check_invariants(layer)
    union, hits, misses, _ = rig.layer_stats(0)
    assert hits > 0 and misses > 3 * TOPK * rig.B


def test_overflow_reads_pool_directly():
    rig = KernelRig(max_misses=128)
    plan = rig.plan(lengths_of(rig, [4000, 3900, 3800, 3700]))
    topk = rig.select(plan)
    ref, got = rig.step(0, plan, topk)
    assert torch.equal(rig.live(ref, plan), rig.live(got, plan))
    union, hits, misses, overflow = rig.layer_stats(0)
    assert overflow == misses - 128 * rig.B
    assert not rig.check_invariants(0)


def test_padding_short_rows_and_slotless_requests():
    """Requests shorter than top-k (one key, partial pages), a request without rows, a padding
    request, and a request without a hot slot (it reads the pool) in one padded plan."""
    rig = KernelRig(hot_slots=3)  # requests 0, 1, 2 hold the three slots; request 3 has none
    assert rig.hot_slot[3] == -1
    plan = rig.plan([[1, 2, 3], [], [300, 301, 302], [65, 66, 67]])
    topk = rig.select(plan)
    ref, got = rig.step(0, plan, topk)
    assert torch.equal(rig.live(ref, plan), rig.live(got, plan))
    padding = plan.decode_lengths == 0
    assert (rig.lengths[: plan.decode_rows][padding] == 0).all()
    assert (rig.slot_tables[: plan.decode_rows][padding] == -1).all()
    assert not rig.check_invariants(0)


def test_rewritten_positions_are_invalidated():
    """MTP rejection: positions at or past a forward's first row are rewritten in the pool before
    the next forward; hot copies of them must not be served."""
    rig = KernelRig()
    base = [4000, 3000, 2000, 1000]
    plan = rig.plan(lengths_of(rig, base))
    topk = rig.select(plan)
    # Every row also selects the request's last R positions, so they become hot.
    for r in range(plan.decode_rows):
        n = int(plan.decode_lengths[r])
        if n == 0:
            continue
        b = int(plan.decode_requests[r])
        last = torch.arange(base[b] - rig.R, n, device="cuda", dtype=torch.int32)
        others = topk[r][(topk[r] >= 0) & ~torch.isin(topk[r], last)][: TOPK - last.numel()]
        row = torch.cat((last, others)).sort(descending=True).values
        topk[r] = -1
        topk[r, : row.numel()] = row
    rig.step(0, plan, topk)
    for b in range(rig.B):
        assert rig.map[0, b, base[b] - 1] >= 0
    # Rewrite those positions in the pool (the rejected drafts' replacements).
    mb = rig.memory_buffer
    for b, n in enumerate(base):
        for p in range(n - rig.R, n):
            blk = int(rig.block_table[b, p // BLOCK])
            mb[:, 0, blk, p % BLOCK] = torch.randn(2, 1, DIM, device="cuda").to(mb.dtype)
    ref, got = rig.step(0, plan, topk)
    assert torch.equal(rig.live(ref, plan), rig.live(got, plan))
    assert not rig.check_invariants(0)


def test_cuda_graph_replay_matches_eager():
    eager, graphed = KernelRig(seed=3), KernelRig(seed=3)
    base = [4000, 3500, 3000, 2600]
    plans = [eager.plan(lengths_of(eager, [n + s for n in base])) for s in range(6)]
    sels, prev = [], None
    for p in plans:
        prev = eager.select(p, prev)
        sels.append(prev)
    qs = [eager.queries(plans[0].decode_rows) for _ in plans]
    outs_eager = [eager.offloaded(1, q, t, p) for p, t, q in zip(plans, sels, qs)]
    # Graph: static inputs, captured once, replayed per step.
    s_plan = graphed.plan(lengths_of(graphed, base))
    s_topk, s_q = sels[0].clone(), qs[0].clone()
    s_out = torch.empty_like(qs[0])
    # Warm up (JIT, kernel loads) without touching hot state: no hot slots -> pool reads.
    slots = graphed.hot_slot.clone()
    graphed.hot_slot.fill_(-1)
    graphed.offloaded(1, s_q, s_topk, s_plan, s_out)
    graphed.hot_slot.copy_(slots)
    graphed.steps.zero_()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        graphed.offloaded(1, s_q, s_topk, s_plan, s_out)
    # Capture does not run: reset the state the capture-time launch would have touched.
    graphed.steps.zero_()
    outs = []
    for p, t, q in zip(plans, sels, qs):
        s_plan.decode_lengths.copy_(p.decode_lengths)
        s_plan.decode_requests.copy_(p.decode_requests)
        s_topk.copy_(t)
        s_q.copy_(q)
        graph.replay()
        outs.append(s_out.clone())
    torch.cuda.synchronize()
    for a, b in zip(outs_eager, outs):
        assert torch.equal(a, b)
    for name in ("tags", "last_use"):
        assert torch.equal(getattr(eager, name)[1], getattr(graphed, name)[1])
    assert torch.equal(eager.map[1], graphed.map[1])


def test_negative_control_detects_a_corrupt_hot_row():
    rig = KernelRig()
    plan = rig.plan(lengths_of(rig, [4000, 3000, 2000, 1000]))
    topk = rig.select(plan)
    rig.step(0, plan, topk)
    s = int((rig.tags[0][0] >= 0).nonzero()[0])
    rig.key_rows[0][rig.hot_base[0] + s] += 1  # request 0 holds hot slot 0
    assert rig.check_invariants(0)
    ref, got = rig.step(0, plan, topk)
    assert not torch.equal(rig.live(ref, plan), rig.live(got, plan))


@pytest.mark.parametrize("stage_blocks", [64, 20], ids=["all_staged", "overflow"])
def test_prefill_staging_copies_exactly_the_union_rows(stage_blocks):
    """The union core's page table maps staged requests into the HBM staging area and the rest
    to the pool; ``mark_union`` + ``stage_rows`` copy exactly the staging rows the unions
    reference (every other staging row keeps its old contents), and each referenced row equals
    its pool row."""
    rig = KernelRig(stage_blocks=stage_blocks)
    kv = [3000, 10, 4096, 700]
    prefill = [0, 2, 3]
    staged, pages_of = rig.plan_stage(kv, prefill)
    assert staged == ([0, 2, 3] if stage_blocks == 64 else [0])
    mb = rig.memory_buffer
    for layer in range(rig.L):
        pages = pages_of(layer)
        key_rows, value_rows = rig.key_value_rows(layer)
        rig.stage_key_rows.fill_(7.0)
        rig.stage_value_rows.fill_(7.0)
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
        before = int(rig.staged_rows.item())
        rig.stage(layer, u, torch.tensor(sizes, dtype=torch.int32, device="cuda"))
        torch.cuda.synchronize()
        copied = int(rig.staged_rows.item()) - before
        expected = 0
        for b in prefill:
            pos = picked[b]
            slot = pages[b, pos // 64].long() * 64 + pos % 64
            pool_slot = rig.block_table[b, pos // BLOCK].long() * BLOCK + pos % BLOCK
            assert torch.equal(key_rows[slot], mb[0, layer].reshape(-1, 1, 1, DIM)[pool_slot])
            assert torch.equal(value_rows[slot], mb[1, layer].reshape(-1, 1, 1, DIM)[pool_slot])
            in_stage = bool((slot >= rig.stage_slot0[layer]).all())
            assert in_stage == (b in staged), (b, in_stage)
            expected += pos.numel() if in_stage else 0
        assert copied == expected
        untouched = (rig.stage_key_rows == 7.0).all(dim=-1).flatten().sum().item()
        assert untouched == rig.stage_key_rows.size(0) - expected


def test_full_history_staging():
    rig = KernelRig()
    kv = [3000, 10, 4096, 700]
    _, pages_of = rig.plan_stage(kv, [0, 2, 3])
    rig.stage(1)
    pages = pages_of(1)
    mb = rig.memory_buffer
    key_rows, value_rows = rig.key_value_rows(1)
    for b in (0, 2, 3):
        pos = torch.arange(kv[b], device="cuda")
        slot = pages[b, pos // 64].long() * 64 + pos % 64
        pool_slot = rig.block_table[b, pos // BLOCK].long() * BLOCK + pos % BLOCK
        assert torch.equal(key_rows[slot], mb[0, 1].reshape(-1, 1, 1, DIM)[pool_slot])
        assert torch.equal(value_rows[slot], mb[1, 1].reshape(-1, 1, 1, DIM)[pool_slot])


def test_pool_is_host_memory_on_the_gpus_numa_node():
    """K and V pools are HOST_NUMA allocations on the GPU's own node; hot rows are HBM."""
    rig = KernelRig()
    for kv in (0, 1):
        ptr = rig.memory_buffer[kv, -1, -1].data_ptr()
        assert host_memory.pointer_location(ptr) == (_HOST_NUMA, rig.numa)
    for rows in rig.key_value_rows(1):
        hot = rows[rig.hot_base[1]]
        assert host_memory.pointer_location(hot.data_ptr()) == (
            _DEVICE,
            torch.cuda.current_device(),
        )


def test_unmap_and_remap_keep_addresses():
    """Unmapping the HBM pieces gives their memory back and keeps the VA reserved: mapping them
    again puts fresh memory at the same addresses, the host pool is untouched, and decode stays
    exact from cold hot rows."""
    rig = KernelRig()
    plan = rig.plan(lengths_of(rig, [4000, 3000, 2000, 1000]))
    topk = rig.select(plan)
    rig.step(0, plan, topk)
    pool = rig.memory_buffer.clone()
    torch.cuda.synchronize()
    free0, _ = torch.cuda.mem_get_info()
    rig.range.unmap("hot_k")
    rig.range.unmap("hot_v")
    free1, _ = torch.cuda.mem_get_info()
    assert free1 - free0 >= 2 * rig.extra_bytes
    assert rig.range.mapped_bytes(host=False) == 0
    assert rig.range.mapped_bytes(host=True) == 2 * rig.pool_bytes
    rig._map_hbm()
    for layer in range(rig.L):
        rig.tags[layer].fill_(-1)
        rig.last_use[layer].fill_(-1)
    rig.map.fill_(-1)
    assert torch.equal(rig.memory_buffer, pool)
    ref, got = rig.step(0, plan, topk)
    assert torch.equal(rig.live(ref, plan), rig.live(got, plan))
    assert not rig.check_invariants(0)


def test_host_pool_probe_fails_early():
    numa = host_memory.host_numa_id(torch.cuda.current_device())
    avail = host_memory.available_host_bytes(numa)
    assert avail is not None and avail > 0
    with pytest.raises(host_memory.HostMemoryError, match="host-gb"):
        host_memory.check_host_bytes(avail * 2, numa, 1)
    assert 0 < host_memory.default_host_bytes(numa, 4) < avail
