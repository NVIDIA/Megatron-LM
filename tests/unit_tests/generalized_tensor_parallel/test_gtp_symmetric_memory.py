# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Unit tests for the GTP symmetric-memory (NVLS) path.

Test groups
-----------
- TestRegisteredLIFOPool    - LIFO recycling, keying, tagging, capture guard (single process)
- TestWgradSendBufferSplit  - get_wgrad_tensor / _prepare_wgrad_reduce_scatter_inputs routing:
                              symm scratch is a logical view of a registered padded LIFO
                              parent sent whole (zero-copy, padded or not) with ownership
                              transferred into the caller's RS-input list; the copy fallback
                              covers foreign wgrads
- TestSymmBackwardNumerics  - symm-flagged backward produces the same main_grad as plain GTP
- TestRealPoolRegistration  - register_gtp_symm_pool + gtp_symm_pool_ctx + a
                              collective on pool memory, incl. per-collective scoping and
                              union-on-rereg; skips where NCCL window
                              registration is unsupported. Proves ncclCommWindowRegister
                              accepts the VMM allocator's current-device-only memory
- TestVmmAllocatorModule / TestSymmPoolBackend
                            - the VMM allocator extension (build caching, pool
                              alloc/recycle, granularity) and pool-backend wiring
- TestRegisterCollectives / TestNeedsNcclMemStamp
                            - collective validation and the registration fact GTP derives its
                              AG routing from (single process)
- TestMoveWeightToSymmPool / TestConvertedQuantizedWeightMove / TestRegisterExternalPool /
  TestExternalPoolRoundTrip / TestAgAllocRouting
                            - the AG side: weight placement into the group pool, external
                              (DDP) pool registration, and weight-cache buffer routing

The buffer-routing tests monkeypatch ``uses_gtp_symm_pool`` in BOTH consuming
namespaces
(the gtp module's binding for routing decisions AND gtp_symmetric_memory's own for the LIFO's
branch), so LIFO allocations genuinely flow through ``gtp_symm_pool_ctx`` into the group's
pool — just without the (collective, environment-dependent) window registration,
which TestRealPoolRegistration covers for real.

Multi-GPU tests skip when ``torch.distributed.get_world_size()`` != 4.
"""

import logging
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from megatron.core.full_cuda_graph import FullCudaGraphWrapper
from megatron.core.tensor_parallel.gtp_api import HAVE_GTP

if not HAVE_GTP:
    pytest.skip("GTP requires TransformerEngine >= 2.19", allow_module_level=True)

import megatron.core.tensor_parallel.generalized_tensor_parallelism as gtp_module
import megatron.core.tensor_parallel.gtp_symmetric_memory as gtp_symm
from megatron.core.tensor_parallel.generalized_tensor_parallelism import GTP_CONFIG, GTPShardedParam
from megatron.core.tensor_parallel.gtp_symmetric_memory import (
    RegisteredLIFOPool,
    deregister_and_clear_gtp_symm_pools,
    gtp_symm_pool_ctx,
    register_gtp_symm_pool,
    symmetric_wgrad_pool,
    uses_gtp_symm_pool,
)
from tests.unit_tests.generalized_tensor_parallel.gtp_test_utils import (
    _make_gtp_linear,
    _requires_multi_gpu,
    _requires_mxfp8,
    _run_distributed,
    _torchrun_dist_init,
    reset_fp8_state,
    reset_gtp_globals,
)


class _StubGroup:
    """Minimal stand-in for a dist process group (never used for real comms)."""

    def __init__(self, name="stub_gtp_symm_group", size=2, rank=0):
        self.group_name = name
        self._size = size
        self._rank = rank

    def size(self):
        return self._size

    def rank(self):
        return self._rank


def _in_pool(t, group):
    """Whether ``t``'s storage lies in ``group``'s GTP pool."""
    pool = gtp_symm._pools.get(group.group_name)
    return pool is not None and any(
        seg["address"] <= t.data_ptr() < seg["address"] + seg["total_size"]
        for seg in pool.snapshot()
    )


_CONFIG_FIELDS = (
    "reduce_scatter_with_fp32_accumulation",
    "pad_for_alignment",
    "check_param_states",
    "calculate_per_token_loss",
)


@pytest.fixture(autouse=True)
def _restore_gtp_config():
    """Snapshot/restore the GTP_CONFIG fields these tests mutate."""
    saved = {f: getattr(GTP_CONFIG, f) for f in _CONFIG_FIELDS}
    yield
    for f, v in saved.items():
        setattr(GTP_CONFIG, f, v)


# ---------------------------------------------------------------------------
# RegisteredLIFOPool (single process)
# ---------------------------------------------------------------------------


class TestTeardownContract:
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA pool test")
    def test_teardown_clears_own_state_but_not_foreign_allocations(self):
        group = _StubGroup(name="teardown_contract_group")
        # A buffer owned by another subsystem (ring-slot style), allocated in the pool.
        with gtp_symm.gtp_symm_pool_ctx(group):
            foreign = torch.full((8,), 7.0, device="cuda")
        assert group.group_name in gtp_symm._pools
        # A LIFO-owned buffer sitting in the free list.
        buf = symmetric_wgrad_pool.alloc((4,), torch.bfloat16, "cuda", group)
        symmetric_wgrad_pool.free(buf)
        del buf

        deregister_and_clear_gtp_symm_pools()

        # Own state is gone: registries empty, free lists dropped.
        assert not gtp_symm._pools and not gtp_symm._registered
        assert not symmetric_wgrad_pool._free
        # Foreign allocations survive teardown untouched.
        torch.cuda.synchronize()
        assert torch.equal(foreign, torch.full((8,), 7.0, device="cuda"))


class TestRegisterVersionGuard:
    def test_register_rejects_old_torch(self, monkeypatch):
        monkeypatch.setattr(gtp_symm, "is_torch_min_version", lambda v: False)
        with pytest.raises(RuntimeError, match="PyTorch >= 2.9"):
            gtp_symm.register_gtp_symm_pool(_StubGroup(size=2))


def _vmm_pool_or_skip():
    import shutil

    import megatron.core.allocator.vmm_symm_allocator as vmm_alloc

    # Preflight only: skip where the extension cannot possibly build, but let a real
    # build failure FAIL the test (a broad skip would turn compiler regressions green).
    if shutil.which("nvcc") is None:
        pytest.skip("nvcc unavailable; cannot build the VMM allocator extension")
    return vmm_alloc.create_vmm_mem_pool()


class TestVmmAllocatorModule:
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA allocator test")
    def test_build_is_cached(self):
        import megatron.core.allocator.vmm_symm_allocator as vmm_alloc

        _vmm_pool_or_skip()
        first = vmm_alloc._allocator
        _vmm_pool_or_skip()
        assert first is not None and vmm_alloc._allocator is first

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA allocator test")
    def test_pool_alloc_write_read_recycle(self):
        pool = _vmm_pool_or_skip()
        with torch.cuda.use_mem_pool(pool):
            t = torch.full((1024,), 3.0, device="cuda")
        segments_after_alloc = pool.snapshot()
        assert segments_after_alloc, "pool has no segments after an allocation"
        # The hook's contract: segment base and size are granularity-multiples
        # (recommended VMM granularity is at least 2 MiB on supported GPUs).
        granularity = 2 * 1024 * 1024
        assert segments_after_alloc[0]["address"] % granularity == 0
        assert segments_after_alloc[0]["total_size"] % granularity == 0
        assert torch.equal(t.cpu(), torch.full((1024,), 3.0))
        segments = len(pool.snapshot())
        del t
        # Same-size realloc must recycle the cached segment, not map a new slab.
        with torch.cuda.use_mem_pool(pool):
            t2 = torch.empty(1024, device="cuda")
        assert len(pool.snapshot()) == segments
        del t2
        torch.cuda.synchronize()


class TestSymmPoolBackend:
    def test_pools_are_vmm_backed(self, monkeypatch):
        calls = []
        monkeypatch.setattr(gtp_symm.vmm_symm_allocator, "init", lambda: calls.append("init"))
        monkeypatch.setattr(
            gtp_symm.vmm_symm_allocator,
            "create_vmm_mem_pool",
            lambda: calls.append("pool") or object(),
        )
        try:
            gtp_symm._get_gtp_symm_pool(_StubGroup(name="backend_default_group"))
            assert calls == ["init", "pool"]
        finally:
            gtp_symm._pools.pop("backend_default_group", None)

    def test_falls_back_to_nccl_when_vmm_unavailable(self, monkeypatch):
        calls = []

        def _boom():
            raise RuntimeError("extension failed to build")

        nccl_allocator = gtp_symm.vmm_symm_allocator.nccl_allocator
        monkeypatch.setattr(gtp_symm.vmm_symm_allocator, "init", _boom)
        monkeypatch.setattr(nccl_allocator, "init", lambda: calls.append("nccl_init"))
        monkeypatch.setattr(
            nccl_allocator,
            "create_nccl_mem_pool",
            lambda symmetric: calls.append("nccl_pool") or object(),
        )
        try:
            gtp_symm._get_gtp_symm_pool(_StubGroup(name="fallback_group"))
            assert calls == ["nccl_init", "nccl_pool"]
        finally:
            gtp_symm._pools.pop("fallback_group", None)


@pytest.mark.parametrize("symmetric", [False, True], ids=["plain", "symmetric"])
def test_wgrad_pool_fences_cross_stream_reuse(monkeypatch, symmetric):
    """Recycling scratch must not let the next writer clobber an outstanding reader."""
    monkeypatch.setattr(gtp_module, "_wgrad_buf_pool", {})
    pool, group = RegisteredLIFOPool(), _StubGroup()

    def alloc():
        if symmetric:
            return pool.alloc((1024,), torch.bfloat16, "cuda", group)
        return gtp_module._wgrad_pool_get((1024,), torch.bfloat16, "cuda")

    buf = alloc()
    buf.fill_(1)
    observed = torch.empty_like(buf)
    reader = torch.cuda.Stream()
    reader.wait_stream(torch.cuda.current_stream())
    ready = torch.cuda.Event()
    with torch.cuda.stream(reader):
        torch.cuda._sleep(50_000_000)
        observed.copy_(buf)
        ready.record()
    if symmetric:
        pool.free(buf, ready_event=ready)
    else:
        gtp_module._wgrad_pool_put(buf, ready_event=ready)
    reused = alloc()
    assert reused.data_ptr() == buf.data_ptr()
    reused.fill_(17)
    torch.cuda.synchronize()
    torch.testing.assert_close(observed, torch.ones_like(observed))
    torch.testing.assert_close(reused, torch.full_like(reused, 17))


class TestRegisterCollectives:
    def test_rejects_empty_and_unknown_collectives(self):
        with pytest.raises(ValueError, match="non-empty subset"):
            gtp_symm.register_gtp_symm_pool(_StubGroup(size=2), collectives=())
        with pytest.raises(ValueError, match="non-empty subset"):
            gtp_symm.register_gtp_symm_pool(_StubGroup(size=2), collectives=("foo",))

    def test_collective_query_reflects_registration(self):
        group = _StubGroup(name="mode_query_group")
        # Fake a live rs-only registration; the query must scope by collective.
        gtp_symm._registered[group.group_name] = (group, frozenset({"rs"}))
        try:
            assert gtp_symm.uses_gtp_symm_pool(group, collective="rs")
            assert not gtp_symm.uses_gtp_symm_pool(group, collective="ag")
        finally:
            del gtp_symm._registered[group.group_name]


class TestNeedsNcclMemStamp:
    @pytest.mark.parametrize("ag_registered", [False, True])
    def test_stamp_follows_ag_registration(self, ag_registered):
        group = _StubGroup(name="stamp_group")
        saved = gtp_module.uses_gtp_symm_pool
        gtp_module.uses_gtp_symm_pool = (
            lambda g, collective: ag_registered and g is group and collective == "ag"
        )
        shard = GTPShardedParam(torch.zeros(4, 4))
        try:
            gtp_module._gtp_attach_attrs(shard, group)
            assert shard.needs_nccl_mem is ag_registered
        finally:
            gtp_module.uses_gtp_symm_pool = saved
            # Remove by identity: list.remove would run tensor == against other params.
            gtp_module._GTP_PARAMS[:] = [p for p in gtp_module._GTP_PARAMS if p is not shard]


class TestMoveWeightToSymmPool:
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA pool test")
    def test_moves_only_unplaced_cuda_weights_of_ag_groups(self, monkeypatch):
        ag_group, rs_group = _StubGroup(name="move_ag_group"), _StubGroup(name="move_rs_group")
        monkeypatch.setattr(
            gtp_module,
            "uses_gtp_symm_pool",
            lambda g, collective: g is ag_group and collective == "ag",
        )
        move = gtp_module._move_weight_to_symm_pool
        try:
            # Unplaced CUDA weight of an ag group: moved with values intact, then flagged.
            w = GTPShardedParam(torch.randn(8, 4, device="cuda", dtype=torch.bfloat16))
            before = w.detach().clone()
            move(w, ag_group)
            assert _in_pool(w, ag_group) and w.is_in_symm_pool
            assert torch.equal(w.detach(), before)
            # Already placed (by this move, or by an external owner's pool): left alone.
            ptr = w.data_ptr()
            move(w, ag_group)
            assert w.data_ptr() == ptr
            placed = GTPShardedParam(torch.randn(8, 4, device="cuda"))
            placed.is_in_symm_pool = True
            ptr = placed.data_ptr()
            move(placed, ag_group)
            assert placed.data_ptr() == ptr
            # No ag registration, or still on CPU: left alone and unflagged.
            rs_only = GTPShardedParam(torch.randn(8, 4, device="cuda"))
            move(rs_only, rs_group)
            assert rs_group.group_name not in gtp_symm._pools
            cpu = GTPShardedParam(torch.randn(8, 4))
            move(cpu, ag_group)
            assert not cpu.is_cuda
            assert not getattr(rs_only, "is_in_symm_pool", False)
            assert not getattr(cpu, "is_in_symm_pool", False)
            del w, before, placed, rs_only
            torch.cuda.synchronize()
        finally:
            deregister_and_clear_gtp_symm_pools()


class TestRegisterExternalPool:
    @pytest.fixture
    def calls(self, monkeypatch):
        """Record (de)registrations instead of calling NCCL; registering on group "fail" raises."""
        calls = []

        def register(pool, group):
            calls.append(("reg", pool, group.group_name))
            if group.group_name == "fail":
                raise RuntimeError("window registration failed")

        monkeypatch.setattr(gtp_symm.dist, "all_reduce", lambda *args, **kwargs: None)
        monkeypatch.setattr(gtp_symm.vmm_symm_allocator, "register_mem_pool", register)
        monkeypatch.setattr(
            gtp_symm.vmm_symm_allocator,
            "deregister_mem_pool",
            lambda pool, group: calls.append(("dereg", pool, group.group_name)),
        )
        return calls

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="warmup tensor needs CUDA")
    def test_registers_once_per_pool_and_group(self, calls):
        pool_a, pool_b = object(), object()
        g = _StubGroup(name="g")
        try:
            gtp_symm.register_external_pool(pool_a, g)
            gtp_symm.register_external_pool(pool_a, g)
            gtp_symm.register_external_pool(pool_b, g)
        finally:
            deregister_and_clear_gtp_symm_pools()
        assert calls == [
            ("reg", pool_a, "g"),
            ("reg", pool_b, "g"),
            ("dereg", pool_a, "g"),
            ("dereg", pool_b, "g"),
        ]
        assert not gtp_symm._registered_ext_pools

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="warmup tensor needs CUDA")
    def test_failed_registration_is_rolled_back(self, calls):
        pool, group_a, group_fail = object(), _StubGroup(name="a"), _StubGroup(name="fail")
        try:
            gtp_symm.register_external_pool(pool, group_a)
            with pytest.raises(RuntimeError, match="window registration failed"):
                gtp_symm.register_external_pool(pool, group_fail)
            # Only the failed pair is undone and left unrecorded; the good pair stays registered.
            assert calls == [("reg", pool, "a"), ("reg", pool, "fail"), ("dereg", pool, "fail")]
            assert list(gtp_symm._registered_ext_pools) == [(pool, "a")]
        finally:
            deregister_and_clear_gtp_symm_pools()
        assert calls[-1] == ("dereg", pool, "a")
        assert not gtp_symm._registered_ext_pools

    def test_param_hook_registers_on_its_group(self, monkeypatch):
        seen = []
        monkeypatch.setattr(
            gtp_module, "register_external_pool", lambda pool, group: seen.append((pool, group))
        )
        pool, g = object(), _StubGroup()
        param = SimpleNamespace(group=g)
        GTPShardedParam.register_ub_pool(param, pool)
        assert seen == [(pool, g)]
        assert param.is_in_symm_pool


class TestRegisteredLIFOPool:
    def test_alloc_returns_tagged_view(self):
        pool = RegisteredLIFOPool()
        group = _StubGroup()
        buf = pool.alloc((8, 4), torch.bfloat16, "cuda", group)
        assert tuple(buf.shape) == (8, 4)
        assert buf.dtype == torch.bfloat16
        assert getattr(buf, "_gtp_symm_group", None) is group

    def test_free_then_alloc_recycles_lifo(self):
        pool = RegisteredLIFOPool()
        group = _StubGroup()
        a = pool.alloc((8, 4), torch.bfloat16, "cuda", group)
        b = pool.alloc((8, 4), torch.bfloat16, "cuda", group)
        a_ptr, b_ptr = a.data_ptr(), b.data_ptr()
        assert a_ptr != b_ptr
        pool.free(a)
        pool.free(b)
        # LIFO: last freed comes back first; storage identity is preserved.
        assert pool.alloc((8, 4), torch.bfloat16, "cuda", group).data_ptr() == b_ptr
        assert pool.alloc((8, 4), torch.bfloat16, "cuda", group).data_ptr() == a_ptr
        # A 1-D key serves any shape with that numel.
        pool.free(a)
        c = pool.alloc((4, 8), torch.bfloat16, "cuda", group)
        assert c.data_ptr() == a_ptr and tuple(c.shape) == (4, 8)

    def test_keying_isolates_dtype_numel_group(self):
        pool = RegisteredLIFOPool()
        g1, g2 = _StubGroup("g1"), _StubGroup("g2")
        a = pool.alloc((8,), torch.bfloat16, "cuda", g1)
        pool.free(a)
        assert pool.alloc((8,), torch.float32, "cuda", g1).data_ptr() != a.data_ptr()
        assert pool.alloc((16,), torch.bfloat16, "cuda", g1).data_ptr() != a.data_ptr()
        assert pool.alloc((8,), torch.bfloat16, "cuda", g2).data_ptr() != a.data_ptr()
        assert pool.alloc((8,), torch.bfloat16, "cuda", g1).data_ptr() == a.data_ptr()

    def test_free_untagged_is_noop(self):
        pool = RegisteredLIFOPool()
        pool.free(torch.empty(8, device="cuda"))
        assert not pool._free  # nothing entered the free lists

    def test_has_free_reports_whether_alloc_would_grow_the_pool(self):
        # has_free is what lets a caller tell "recycling a buffer" from "raising the
        # high-water mark", so it must answer per bucket, not per pool.
        pool = RegisteredLIFOPool()
        group = _StubGroup()
        assert not pool.has_free((8, 4), torch.bfloat16, group)  # empty bucket
        buf = pool.alloc((8, 4), torch.bfloat16, "cuda", group)
        assert not pool.has_free((8, 4), torch.bfloat16, group)  # checked out, not free
        pool.free(buf)
        assert pool.has_free((8, 4), torch.bfloat16, group)  # back on the free list

    def test_has_free_keys_on_numel_dtype_and_group(self):
        # Same keying as alloc: a free buffer must not be claimed to serve a different
        # bucket, or the caller would skip the wait and then allocate anyway.
        pool = RegisteredLIFOPool()
        g1, g2 = _StubGroup("g1"), _StubGroup("g2")
        pool.free(pool.alloc((8,), torch.bfloat16, "cuda", g1))
        assert pool.has_free((8,), torch.bfloat16, g1)
        assert pool.has_free((4, 2), torch.bfloat16, g1)  # 1-D key: same numel
        assert not pool.has_free((8,), torch.float32, g1)  # different dtype
        assert not pool.has_free((16,), torch.bfloat16, g1)  # different numel
        assert not pool.has_free((8,), torch.bfloat16, g2)  # different group

    def test_capture_guard_raises_on_empty_bucket(self, monkeypatch):
        pool = RegisteredLIFOPool()
        group = _StubGroup()
        warm = pool.alloc((8,), torch.bfloat16, "cuda", group)
        pool.free(warm)
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
        # Pop from the warmed bucket is capture-safe...
        got = pool.alloc((8,), torch.bfloat16, "cuda", group)
        assert got.data_ptr() == warm.data_ptr()
        # ...but a fresh allocation during capture must fail loudly.
        with pytest.raises(RuntimeError, match="during CUDA-graph capture"):
            pool.alloc((8,), torch.bfloat16, "cuda", group)


# ---------------------------------------------------------------------------
# get_wgrad_tensor / _prepare_wgrad_reduce_scatter_inputs routing (world 4)
# ---------------------------------------------------------------------------


def _worker_sync_plain_recycle(rank, world_size, port):
    torch.manual_seed(0)
    dtype = torch.bfloat16
    group = dist.new_group(list(range(world_size)))
    layer = _make_gtp_linear(64, 128, group, dtype)
    w = layer.weight
    w.main_grad = torch.zeros(w.shape, dtype=dtype, device="cuda")

    # Unregistered group: get_wgrad_tensor hands out plain pool scratch (the native
    # zero-copy path with the ub flags off).
    scratch = w.get_wgrad_tensor()
    assert getattr(scratch, "_from_gtp_wgrad_pool", False)
    ptr = scratch.data_ptr()
    scratch.normal_()

    # Plain unpadded branch: sent as-is, released as itself.
    send_bufs, release_bufs = w._prepare_wgrad_reduce_scatter_inputs([scratch])
    assert send_bufs[0] is scratch and release_bufs[0] is scratch

    # Plain padded branch: a padded copy is sent, the original is released.
    padded_layer = _make_gtp_linear(64, 100, group, dtype)
    wp = padded_layer.weight
    wp.main_grad = torch.zeros(wp.shape, dtype=dtype, device="cuda")
    p_scratch = wp.get_wgrad_tensor()
    send_bufs, release_bufs = wp._prepare_wgrad_reduce_scatter_inputs([p_scratch])
    assert send_bufs[0] is not p_scratch
    assert tuple(send_bufs[0].shape) == tuple(wp._unsharded_shape_padded)
    assert release_bufs[0] is p_scratch
    gtp_module._wgrad_pool_put(p_scratch)

    # Chain head -> synchronous reduce-scatter; the release path must return the
    # scratch to the plain pool (regression test for the sync-path dual release).
    w.wgrad_reduce_scatter(scratch)
    torch.cuda.synchronize()
    again = gtp_module._wgrad_pool_get(tuple(w._unsharded_shape), dtype, "cuda")
    assert again.data_ptr() == ptr, "sync RS did not recycle the plain wgrad scratch"
    gtp_module._wgrad_pool_put(again)


def _worker_wgrad_split(rank, world_size, port):
    torch.manual_seed(0)
    dtype = torch.bfloat16
    group = dist.new_group(list(range(world_size)))
    # pad_for_alignment=16, world 4 -> alignment 64: out=128 -> pad 0; out=100 -> pad 28.
    aligned = _make_gtp_linear(64, 128, group, dtype)
    padded = _make_gtp_linear(64, 100, group, dtype)
    wa, wp = aligned.weight, padded.weight
    assert wa.pad_length == 0 and wp.pad_length > 0
    for w in (wa, wp):
        w.main_grad = torch.zeros(w.shape, dtype=dtype, device="cuda")

    saved_pred = gtp_module.uses_gtp_symm_pool
    saved_symm_pred = gtp_symm.uses_gtp_symm_pool
    # Patch BOTH consuming namespaces: gtp_module's binding drives the routing decisions;
    # gtp_symm's own drives RegisteredLIFOPool.alloc's pool-vs-plain branch, so LIFO
    # allocations genuinely land in the group's ncclMemAlloc pool.
    gtp_module.uses_gtp_symm_pool = lambda g, collective: g is group
    gtp_symm.uses_gtp_symm_pool = lambda g, collective: g is group
    try:
        # Unpadded symm weight: the GEMM scratch is a view of a registered LIFO parent.
        assert group.group_name not in gtp_symm._pools
        t = wa.get_wgrad_tensor()
        parent = wa._wgrad_symm_slot
        assert parent is not None
        assert getattr(parent, "_gtp_symm_group", None) is group
        assert t.data_ptr() == parent.data_ptr()
        assert tuple(t.shape) == tuple(wa._unsharded_shape)
        # Positive proof the allocation routed through gtp_symm_pool_ctx: the group's
        # pool was created by this alloc.
        assert group.group_name in gtp_symm._pools
        # _prepare sends the parent whole, consuming the slot — zero-copy (alias hit) —
        # and returns it in both lists (ownership transfer); the input list is untouched.
        bufs = [t]
        send_bufs, release_bufs = wa._prepare_wgrad_reduce_scatter_inputs(bufs)
        assert send_bufs[0] is parent
        assert release_bufs[0] is parent
        assert bufs[0] is t
        assert wa._wgrad_symm_slot is None

        # Release (the RS-input path) recycles it through the registered LIFO.
        ptr = parent.data_ptr()
        wa._wgrad_input_bufs = release_bufs
        wa._release_wgrad_scratch()
        assert wa._wgrad_input_bufs is None
        t2 = symmetric_wgrad_pool.alloc(
            tuple(wa._unsharded_shape_padded), dtype, parent.device, group
        )
        assert t2.data_ptr() == ptr
        symmetric_wgrad_pool.free(t2)

        # Padded symm weight: same mechanism — logical view of a padded parent whose
        # tail was zeroed at alloc; sent whole with no copy.
        g = wp.get_wgrad_tensor()
        pparent = wp._wgrad_symm_slot
        assert pparent is not None
        assert g.data_ptr() == pparent.data_ptr()
        assert tuple(g.shape) == tuple(wp._unsharded_shape)
        assert tuple(pparent.shape) == tuple(wp._unsharded_shape_padded)
        g.normal_()
        n = wp._unsharded_shape[0]
        assert torch.count_nonzero(pparent[n:]) == 0
        pbufs = [g]
        send_bufs, release_bufs = wp._prepare_wgrad_reduce_scatter_inputs(pbufs)
        assert send_bufs[0] is pparent
        assert release_bufs[0] is pparent
        assert pbufs[0] is g
        assert torch.equal(pparent[:n], g)
        assert torch.count_nonzero(pparent[n:]) == 0
        symmetric_wgrad_pool.free(pparent)

        # Foreign (untagged) wgrad with no recorded parent: the copy fallback covers it
        # (e.g. fuse_wgrad_accumulation off, where get_wgrad_tensor is never asked).
        assert wa._wgrad_symm_slot is None
        f = torch.randn(tuple(wa._unsharded_shape), dtype=dtype, device="cuda")
        fbufs = [f]
        send_bufs, release_bufs = wa._prepare_wgrad_reduce_scatter_inputs(fbufs)
        assert send_bufs[0] is not f
        assert release_bufs[0] is send_bufs[0]  # the allocated parent is what gets freed
        assert fbufs[0] is f
        assert getattr(send_bufs[0], "_gtp_symm_group", None) is group
        assert torch.equal(send_bufs[0][: wa._unsharded_shape[0]], f)
        symmetric_wgrad_pool.free(send_bufs[0])

        # Calling get_wgrad_tensor again before _prepare consumed the slot is an
        # invariant violation (recycled storage would alias two live views).
        t = wa.get_wgrad_tensor()
        with pytest.raises(RuntimeError, match="before the previous"):
            wa.get_wgrad_tensor()
        symmetric_wgrad_pool.free(wa._wgrad_symm_slot)
        wa._wgrad_symm_slot = None

        # A registered pool takes precedence over fp32-accum: the symm send still wins.
        GTP_CONFIG.reduce_scatter_with_fp32_accumulation = True
        t = wa.get_wgrad_tensor()
        assert wa._wgrad_symm_slot is not None
        symmetric_wgrad_pool.free(wa._wgrad_symm_slot)
        wa._wgrad_symm_slot = None
    finally:
        gtp_module.uses_gtp_symm_pool = saved_pred
        gtp_symm.uses_gtp_symm_pool = saved_symm_pred
        GTP_CONFIG.reduce_scatter_with_fp32_accumulation = False
        # Drop the LIFO buffers and the (unregistered) pools created via gtp_symm_pool_ctx.
        deregister_and_clear_gtp_symm_pools()


class TestSyncPlainScratchRecycle:
    def test_sync_rs_returns_plain_scratch_to_pool(self):
        _requires_multi_gpu(4)
        _run_distributed(_worker_sync_plain_recycle, 4)


class TestWgradSendBufferSplit:
    def test_send_buffer_routing(self):
        _requires_multi_gpu(4)
        _run_distributed(_worker_wgrad_split, 4)


# ---------------------------------------------------------------------------
# Backward numerics: symm buffers must not change the reduced gradient (world 4)
# ---------------------------------------------------------------------------


def _worker_symm_backward_numerics(rank, world_size, port):
    dtype = torch.bfloat16
    group = dist.new_group(list(range(world_size)))
    inp = torch.randn(16, 64, dtype=dtype, device="cuda")
    gout = torch.randn(16, 128, dtype=dtype, device="cuda")
    dist.broadcast(inp, src=0)
    dist.broadcast(gout, src=0)

    saved_pred = gtp_module.uses_gtp_symm_pool
    saved_symm_pred = gtp_symm.uses_gtp_symm_pool
    grads = {}
    try:
        for symm in (False, True):
            # Fresh chain state per phase so both layers are standalone chain heads
            # (sync RS) instead of linking into one chain with a dangling async RS.
            gtp_module.reset_gtp_state()
            torch.manual_seed(0)
            layer = _make_gtp_linear(64, 128, group, dtype)
            w = layer.weight
            w.main_grad = torch.zeros(w.shape, dtype=dtype, device="cuda")
            pred = (lambda g, collective: g is group) if symm else saved_pred
            gtp_module.uses_gtp_symm_pool = pred
            gtp_symm.uses_gtp_symm_pool = pred if symm else saved_symm_pred
            x = inp.clone().requires_grad_(True)
            out = layer(x, is_first_microbatch=True)
            out.backward(gout)
            grads[symm] = w.main_grad.clone()
    finally:
        gtp_module.uses_gtp_symm_pool = saved_pred
        gtp_symm.uses_gtp_symm_pool = saved_symm_pred
        deregister_and_clear_gtp_symm_pools()

    # Same inputs, same weights, same collective — the send buffer's provenance must
    # not change the reduced gradient.
    torch.testing.assert_close(grads[True], grads[False], atol=0.0, rtol=0.0)


class TestSymmBackwardNumerics:
    def test_main_grad_matches_plain_gtp(self):
        _requires_multi_gpu(4)
        _run_distributed(_worker_symm_backward_numerics, 4)


# ---------------------------------------------------------------------------
# Reduce-scatter twin: the cascade on its own communicator folds on the RS stream (world 4)
# ---------------------------------------------------------------------------


def _worker_rs_twin_cascade(rank, world_size, port):
    dtype = torch.bfloat16
    group = dist.new_group(list(range(world_size)))
    twin = dist.new_group(list(range(world_size)))
    inp = torch.randn(16, 64, dtype=dtype, device="cuda")
    gout = torch.randn(16, 64, dtype=dtype, device="cuda")
    dist.broadcast(inp, src=0)
    dist.broadcast(gout, src=0)

    saved_pred = gtp_module.uses_gtp_symm_pool
    saved_symm_pred = gtp_symm.uses_gtp_symm_pool
    pred = lambda g, collective: g is group or g is twin  # noqa: E731
    grads = {}
    try:
        gtp_module.uses_gtp_symm_pool = pred
        gtp_symm.uses_gtp_symm_pool = pred
        for use_twin in (False, True):
            gtp_module.reset_gtp_state()
            gtp_module._GTP_RS_GROUPS.clear()
            if use_twin:
                gtp_module.register_gtp_rs_group(group, twin)
            torch.manual_seed(0)
            # Two chained layers: backward reduce-scatters l1 async (a cascade member) and
            # l0 sync (the chain head), whose drain completes l1's fold.
            l0 = _make_gtp_linear(64, 64, group, dtype)
            l1 = _make_gtp_linear(64, 64, group, dtype)
            for w in (l0.weight, l1.weight):
                w.main_grad = torch.zeros(w.shape, dtype=dtype, device="cuda")
            x = inp.clone().requires_grad_(True)
            l1(l0(x, is_first_microbatch=True), is_first_microbatch=True).backward(gout)
            w1 = l1.weight
            assert w1.prev_w is l0.weight
            assert w1._rs_fold_done is None and w1._wgrad_rs_handle is None
            assert (getattr(w1, "_gtp_main_grad_ready_event", None) is not None) == use_twin
            assert (w1._rs_comm_group() is twin) == use_twin
            torch.cuda.synchronize()
            grads[use_twin] = [l0.weight.main_grad.clone(), w1.main_grad.clone()]
    finally:
        gtp_module.uses_gtp_symm_pool = saved_pred
        gtp_symm.uses_gtp_symm_pool = saved_symm_pred
        gtp_module._GTP_RS_GROUPS.clear()
        deregister_and_clear_gtp_symm_pools()

    # Same arithmetic on another communicator and stream: bitwise the same main_grads.
    for twin_grad, plain_grad in zip(grads[True], grads[False]):
        torch.testing.assert_close(twin_grad, plain_grad, atol=0.0, rtol=0.0)


def _worker_create_rs_group(rank, world_size, port):
    pairs = [dist.new_group([0, 1]), dist.new_group([2, 3])]
    group = pairs[rank // 2]
    twin = gtp_module.create_gtp_rs_group(group)
    assert twin is not group
    assert dist.get_process_group_ranks(twin) == dist.get_process_group_ranks(group)
    probe = torch.ones(1, device="cuda")
    dist.all_reduce(probe, group=twin)
    assert probe.item() == 2.0
    assert gtp_module.create_gtp_rs_group(None) is None


class TestRsTwinCascade:
    def test_twin_cascade_main_grad_matches_plain(self):
        _requires_multi_gpu(4)
        _run_distributed(_worker_rs_twin_cascade, 4)

    def test_create_rs_group_mirrors_each_group(self):
        _requires_multi_gpu(4)
        _run_distributed(_worker_create_rs_group, 4)


# ---------------------------------------------------------------------------
# Real pool registration + collective on pool memory (world 4)
# ---------------------------------------------------------------------------


def _worker_real_pool_registration(rank, world_size, port):
    group = dist.new_group(list(range(world_size)))
    try:
        register_gtp_symm_pool(group)
    except Exception as e:  # NCCL window registration unsupported in this environment
        pytest.skip(f"NCCL symmetric registration unavailable: {e}")
    try:
        # Idempotent re-register must not raise or re-issue the warmup.
        register_gtp_symm_pool(group)
        # Default registration covers both collectives.
        assert uses_gtp_symm_pool(group, collective="ag")
        assert uses_gtp_symm_pool(group, collective="rs")
        # Partial registration scopes by collective; re-registering unions them.
        group2 = dist.new_group(list(range(world_size)))
        register_gtp_symm_pool(group2, collectives=("rs",))
        assert uses_gtp_symm_pool(group2, collective="rs")
        assert not uses_gtp_symm_pool(group2, collective="ag")
        register_gtp_symm_pool(group2, collectives=("ag",))
        assert uses_gtp_symm_pool(group2, collective="ag")
        assert uses_gtp_symm_pool(group2, collective="rs")
        with gtp_symm_pool_ctx(group):
            src = torch.full((4,), float(rank), device="cuda")
            out = torch.empty(4 * world_size, device="cuda")
        dist.all_gather_into_tensor(out, src, group=group)
        expected = torch.repeat_interleave(
            torch.arange(world_size, device="cuda", dtype=torch.float32), 4
        )
        assert torch.equal(out, expected)
        # Pool tensors must be gone before the pools are deregistered and dropped
        # (mirrors production teardown, which clears the LIFO first): a pool torn
        # down with live allocations later frees blocks into a dead pool and a
        # subsequent NCCL op hits deregistered memory (intermittent IMA).
        del src, out
        torch.cuda.synchronize()
    finally:
        # Mandatory: leftover windows abort the ProcessGroupNCCL destructor at teardown.
        deregister_and_clear_gtp_symm_pools()
    assert not any(uses_gtp_symm_pool(group, c) for c in ("ag", "rs"))


class TestRealPoolRegistration:
    def test_repeated_wgrad_reuses_one_buffer_in_full_iteration_capture(self, monkeypatch):
        """MTP-style repeated backwards must not need extra registered storage at capture."""
        _requires_multi_gpu(4)
        monkeypatch.setattr("megatron.core.full_cuda_graph.get_all_rng_states", lambda: {})
        monkeypatch.setattr(GTP_CONFIG, "async_reduction", True)
        monkeypatch.setattr(GTP_CONFIG, "calculate_per_token_loss", False)
        monkeypatch.setattr(gtp_module, "_FULL_ITERATION", True)
        _run_distributed(_worker_repeated_wgrad_full_iteration, 4)

    def test_full_iteration_reuses_registered_scratch_after_warmup(self, monkeypatch):
        """Warmup fences retire, captured RS-to-overwrite dependencies survive replay, and the
        fence a capture leaves on the slot never reaches an eager wait (graph reset) or query
        (the next capture's reset)."""
        _requires_multi_gpu(4)
        monkeypatch.setattr("megatron.core.full_cuda_graph.get_all_rng_states", lambda: {})
        _run_distributed(_worker_full_iteration_registered_scratch, 4)

    def test_register_alloc_collective_deregister(self):
        """The VMM round trip: it proves ncclCommWindowRegister accepts
        current-device-only mapped VMM memory."""
        _requires_multi_gpu(4)
        _run_distributed(_worker_real_pool_registration, 4)


def _worker_repeated_wgrad_full_iteration(rank, world_size, port):
    group = dist.new_group(list(range(world_size)))
    register_gtp_symm_pool(group)
    layer = _make_gtp_linear(64, 128, group)
    gtp_module.classify_gtp_chains(layer)
    weight = layer.weight
    weight.prev_w = object()  # Keep each reduction asynchronous until the next use.
    weight.main_grad = torch.zeros(weight.shape, dtype=torch.float32, device="cuda")
    source = torch.full(weight._unsharded_shape, float(rank), device="cuda")
    pointers = []

    def forward_backward_func(**_):
        weight.main_grad.zero_()
        for _ in range(3):
            buffer = weight.get_wgrad_tensor()
            pointers.append(buffer.data_ptr())
            buffer.copy_(source)
            weight.wgrad_reduce_scatter(buffer)
        weight._wait_reduce_scatter(finalize_grad=True)
        # Like training's gradient finalization, join the whole RS stream,
        # including the main_grad addition after the send-buffer reuse event.
        torch.cuda.current_stream().wait_stream(weight._cached_rs_stream)
        return [{"loss": weight.main_grad}]

    wrapper = FullCudaGraphWrapper(forward_backward_func, cuda_graph_warmup_steps=1)
    wrapper.reset_cuda_graph()
    kwargs = dict(
        model=[torch.nn.Identity()],
        data_iterator=None,
        num_microbatches=1,
        seq_length=1,
        forward_only=False,
    )
    try:
        wrapper(**kwargs)
        wrapper(**kwargs)
        assert len(set(pointers)) == 1
        for step in range(10):
            source.fill_(rank + step)
            result = wrapper(**kwargs)
            torch.cuda.synchronize()
            expected = 3 * (step + (world_size - 1) / 2)
            torch.testing.assert_close(
                result[0]["loss"], torch.full_like(weight.main_grad, expected), atol=0, rtol=0
            )
        assert len(pointers) == 6, "Replay must not call the Python buffer allocator"
    finally:
        torch.cuda.synchronize()
        wrapper.reset_cuda_graph()
        deregister_and_clear_gtp_symm_pools()
        dist.destroy_process_group(group)


def _worker_full_iteration_registered_scratch(rank, world_size, port):
    """One registered send buffer through warmup, capture, replays, a graph reset with an eager
    iteration and a recapture, then a forward-only validation capture. The slot a capture frees
    keeps a fence recorded inside the graph: an eager wait on it fails with cudaErrorInvalidValue,
    so reset_cuda_graph must drop it before eager iterations, and the next capture's reset must
    drop it without querying it."""
    group = dist.new_group(list(range(world_size)))
    register_gtp_symm_pool(group)
    count = 262144
    source = torch.full((count * world_size,), float(rank), device="cuda")
    output = torch.empty(count, device="cuda")
    rs_stream = torch.cuda.Stream()
    events = []  # keep every fence alive, as rs_event is in production
    pointers = []

    def forward_backward_func(forward_only=False, **_):
        if forward_only:
            # Validation mirrors production: forward only, no wgrad, no pool traffic.
            output.copy_(source[:count])
            return [{"loss": output}]
        buf = symmetric_wgrad_pool.alloc(source.shape, source.dtype, source.device, group)
        pointers.append(buf.data_ptr())
        buf.copy_(source)
        rs_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(rs_stream):
            torch.cuda._sleep(500000)
            dist.reduce_scatter_tensor(output, buf, group=group, async_op=True).wait()
            ready = torch.cuda.Event()
            ready.record()
        events.append(ready)
        symmetric_wgrad_pool.free(buf, ready_event=ready)
        reused = symmetric_wgrad_pool.alloc(source.shape, source.dtype, source.device, group)
        # This overwrite must remain behind the captured reduce-scatter reading the same buffer.
        reused.zero_()
        symmetric_wgrad_pool.free(reused, ready_event=ready)
        return [{"loss": output}]

    wrapper = FullCudaGraphWrapper(forward_backward_func, cuda_graph_warmup_steps=1)
    wrapper.reset_cuda_graph()
    common = dict(model=[torch.nn.Identity()], data_iterator=None, num_microbatches=1, seq_length=1)

    def run(value, forward_only=False):
        source.fill_(rank + value)
        result = wrapper(forward_only=forward_only, **common)
        torch.cuda.synchronize()
        if forward_only:
            expected = float(rank + value)
        else:
            expected = world_size * value + world_size * (world_size - 1) / 2
        torch.testing.assert_close(
            result[0]["loss"], torch.full_like(output, expected), atol=0, rtol=0
        )

    try:
        run(0)  # eager warmup
        run(1)  # capture + replay
        assert len(set(pointers)) == 1, "Capture must preserve the warmed registered address"
        for step in range(2, 12):
            run(step)
        assert len(pointers) == 2, "Replay must not call the Python buffer allocator"
        wrapper.reset_cuda_graph()  # back to eager; the slot still carries the captured fence
        run(12)  # eager alloc: fails without the drop in reset_cuda_graph
        run(13)  # recapture
        run(14)  # replay
        run(15, forward_only=True)  # eager validation warmup, no pool traffic
        run(16, forward_only=True)  # validation capture: its reset sees captured fences
        run(17, forward_only=True)  # replay
        run(18)  # the training graph is still valid
        assert len(pointers) == 4 and len(set(pointers)) == 1, pointers
    finally:
        torch.cuda.synchronize()
        wrapper.reset_cuda_graph()
        deregister_and_clear_gtp_symm_pools()
        dist.destroy_process_group(group)


# ---------------------------------------------------------------------------
# External (DDP param-buffer) pool registration round trip (world 4)
# ---------------------------------------------------------------------------


def _worker_external_pool_round_trip(rank, world_size, port):
    group = dist.new_group(list(range(world_size)))
    pool = _vmm_pool_or_skip()
    with torch.cuda.use_mem_pool(pool):
        param_data = torch.zeros(4 * world_size, device="cuda")
    try:
        gtp_symm.register_external_pool(pool, group)
    except RuntimeError as e:  # NCCL window registration unsupported in this environment
        pytest.skip(f"NCCL symmetric registration unavailable: {e}")
    try:
        gtp_symm.register_external_pool(pool, group)
        assert len(gtp_symm._registered_ext_pools) == 1
        # A collective whose input lives in the registered pool must round-trip.
        src = param_data[:4]
        src.fill_(float(rank))
        out = torch.empty(4 * world_size, device="cuda")
        dist.all_gather_into_tensor(out, src, group=group)
        expected = torch.repeat_interleave(
            torch.arange(world_size, device="cuda", dtype=torch.float32), 4
        )
        assert torch.equal(out, expected)
    finally:
        # Mandatory: leftover windows abort the ProcessGroupNCCL destructor at teardown.
        deregister_and_clear_gtp_symm_pools()
    assert not gtp_symm._registered_ext_pools


class TestExternalPoolRoundTrip:
    def test_register_collective_deregister(self):
        _requires_multi_gpu(4)
        _run_distributed(_worker_external_pool_round_trip, 4)


# ---------------------------------------------------------------------------
# AG allocation routing: weight-cache buffers (world 4)
# ---------------------------------------------------------------------------


def _worker_ag_alloc_routing(rank, world_size, port):
    dtype = torch.bfloat16
    group = dist.new_group(list(range(world_size)))
    saved_pred = gtp_module.uses_gtp_symm_pool
    saved_symm_pred = gtp_symm.uses_gtp_symm_pool
    # ag-only registration: AG buffers route into the pool, RS consumers stay plain.
    pred = lambda g, collective: g is group and collective == "ag"
    gtp_module.uses_gtp_symm_pool = pred
    gtp_symm.uses_gtp_symm_pool = pred
    try:
        gtp_module.reset_gtp_state()
        torch.manual_seed(0)
        layer = _make_gtp_linear(64, 128, group, dtype)
        w = layer.weight
        gtp_module.classify_gtp_remat_chains(layer)
        w.main_grad = torch.zeros(w.shape, dtype=dtype, device="cuda")
        w._debug_name = "ag_routing_weight"

        # The cache routes AG outputs into the pool and RS outputs out of it.
        cache = gtp_module.get_global_GTP_cache()
        ag_buf = cache._allocate_buffer(w, dtype, reduce_scatter=False, fwd=True)
        rs_buf = cache._allocate_buffer(w, dtype, reduce_scatter=True, fwd=False)
        assert _in_pool(ag_buf, group)
        assert not _in_pool(rs_buf, group)

        # RS consumers see no "rs" registration: wgrad scratch stays on the plain pool.
        t = w.get_wgrad_tensor()
        assert getattr(t, "_from_gtp_wgrad_pool", False)
        assert w._wgrad_symm_slot is None
        gtp_module._wgrad_pool_put(t)

        del ag_buf, rs_buf
        torch.cuda.synchronize()
    finally:
        gtp_module.uses_gtp_symm_pool = saved_pred
        gtp_symm.uses_gtp_symm_pool = saved_symm_pred
        deregister_and_clear_gtp_symm_pools()


class TestConvertedQuantizedWeightMove:
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA pool test")
    @pytest.mark.parametrize(
        "recipe_name,buffers",
        [
            ("MXFP8BlockScaling", ("_rowwise_data", "_rowwise_scale_inv", "_columnwise_data")),
            # Per-tensor FP8 stores _data/_transpose instead of rowwise/columnwise buffers.
            ("Float8CurrentScaling", ("_data", "_transpose")),
        ],
    )
    def test_converted_fp8_weight_moves_whole(self, monkeypatch, recipe_name, buffers):
        """The post-wrap move also handles a weight already converted to a GTP FP8 param."""
        import transformer_engine.pytorch as te
        from transformer_engine.common import recipe

        if recipe_name == "MXFP8BlockScaling":
            _requires_mxfp8()
        elif not te.is_fp8_available():
            pytest.skip("FP8 not available")
        group = _StubGroup(name=f"converted_fp8_move_group_{recipe_name}")
        with te.fp8_model_init(enabled=True, recipe=getattr(recipe, recipe_name)()):
            layer = te.Linear(64, 64, bias=False, params_dtype=torch.bfloat16, device="cuda")
        # Not registered at attach time, so the weight is converted but not pooled.
        gtp_module.attach_gtp_to_presharded_module(layer, group, 0)
        w = layer.weight
        assert not getattr(w, "is_in_symm_pool", False)
        before = gtp_module.dequantize_gtp_native_fp8(w).clone()
        monkeypatch.setattr(gtp_module, "uses_gtp_symm_pool", lambda g, collective: g is group)
        try:
            gtp_module._move_weight_to_symm_pool(w, group)
            assert w.is_in_symm_pool
            for name in buffers:
                t = getattr(w, name)
                assert t is None or _in_pool(t, group)
            assert torch.equal(gtp_module.dequantize_gtp_native_fp8(w), before)
            del w, layer, before
            torch.cuda.synchronize()
        finally:
            gtp_module._GTP_PARAMS[:] = [
                p for p in gtp_module._GTP_PARAMS if getattr(p, "group", None) is not group
            ]
            deregister_and_clear_gtp_symm_pools()


class TestAgAllocRouting:
    def test_cache_routing(self):
        _requires_multi_gpu(4)
        _run_distributed(_worker_ag_alloc_routing, 4)


# ---------------------------------------------------------------------------
# AG-input placement lifecycle: CPU init and frozen weights under real DDP (world 4)
# ---------------------------------------------------------------------------


def _gtp_remat_world():
    """Re-init model parallel with GTP_remat=2 and fake an ``ag`` registration on its group."""
    from megatron.core import parallel_state as ps

    ps.destroy_model_parallel()
    ps.initialize_model_parallel(
        tensor_model_parallel_size=1, pipeline_model_parallel_size=1, gtp_remat_size=2
    )
    group = ps.get_gtp_weight_remat_group()
    pred = lambda g, collective: g is group and collective == "ag"
    saved = (gtp_module.uses_gtp_symm_pool, gtp_symm.uses_gtp_symm_pool)
    gtp_module.uses_gtp_symm_pool = pred
    gtp_symm.uses_gtp_symm_pool = pred
    gtp_module.reset_gtp_state()
    GTP_CONFIG.pad_for_alignment = 0
    return group, saved


def _restore_world(saved):
    from megatron.core import parallel_state as ps

    gtp_module.uses_gtp_symm_pool, gtp_symm.uses_gtp_symm_pool = saved
    torch.cuda.synchronize()
    deregister_and_clear_gtp_symm_pools()
    ps.destroy_model_parallel()
    ps.initialize_model_parallel()


def _worker_cpu_init_placement(rank, world_size, port):
    import transformer_engine.pytorch as te

    group, saved = _gtp_remat_world()
    try:
        model = torch.nn.Module()
        # CPU-initialized slice-path and pre-sharded BF16 weights, built with ag registered.
        model.sliced = te.Linear(16, 32, bias=False, params_dtype=torch.bfloat16, device="cpu")
        gtp_module.wrap_module_params_gtp(model.sliced, ["weight"], group)
        model.presharded = te.Linear(16, 16, bias=False, params_dtype=torch.bfloat16, device="cpu")
        gtp_module.attach_gtp_to_presharded_module(model.presharded, group, 0)
        weights = (model.sliced.weight, model.presharded.weight)
        values = [w.detach().clone() for w in weights]
        assert not any(getattr(w, "is_in_symm_pool", False) for w in weights)

        model.cuda()
        gtp_module.move_gtp_weights_to_symm_pool(model)
        for w, value in zip(weights, values):
            assert torch.equal(w.detach().cpu(), value)
            assert w.is_in_symm_pool and _in_pool(w, group)
        del model, weights
    finally:
        _restore_world(saved)


def _worker_frozen_placement_under_ddp(rank, world_size, port):
    import transformer_engine.pytorch as te

    from megatron.core.distributed import DistributedDataParallel, DistributedDataParallelConfig
    from megatron.core.transformer.transformer_config import TransformerConfig

    group, saved = _gtp_remat_world()
    saved_register = gtp_module.register_external_pool
    hooks = []
    gtp_module.register_external_pool = lambda pool, g: hooks.append((pool, g))
    try:
        model = torch.nn.Module()
        model.trainable = te.Linear(16, 32, bias=False, params_dtype=torch.bfloat16, device="cuda")
        model.frozen = te.Linear(16, 32, bias=False, params_dtype=torch.bfloat16, device="cuda")
        for layer in (model.trainable, model.frozen):
            gtp_module.wrap_module_params_gtp(layer, ["weight"], group)
        trainable, frozen = model.trainable.weight, model.frozen.weight
        frozen.requires_grad_(False)
        frozen_value = frozen.detach().clone()

        ddp = DistributedDataParallel(
            TransformerConfig(num_attention_heads=1, num_layers=1, hidden_size=4),
            DistributedDataParallelConfig(use_distributed_optimizer=True, bucket_size=None),
            model,
        )
        buffers = ddp.buffers + ddp.expert_parallel_buffers
        (buffer,) = [b for b in buffers if any(p is trainable for p in b.params)]
        assert not any(p is frozen for b in buffers for p in b.params)
        # DDP re-homed the trainable weight into param_data and handed it the pool.
        start = buffer.param_data.data_ptr()
        end = start + buffer.param_data.numel() * buffer.param_data.element_size()
        assert start <= trainable.data_ptr() < end
        assert hooks == [(buffer.param_nccl_mem_pool, group)] and trainable.is_in_symm_pool

        ptr = trainable.data_ptr()
        gtp_module.move_gtp_weights_to_symm_pool(ddp)
        assert trainable.data_ptr() == ptr
        assert frozen.is_in_symm_pool and _in_pool(frozen, group)
        assert torch.equal(frozen.detach(), frozen_value)
        del ddp, model, trainable, frozen, buffers, buffer
    finally:
        gtp_module.register_external_pool = saved_register
        _restore_world(saved)


class TestAgInputPlacementLifecycle:
    def test_cpu_initialized_weights_pooled_after_cuda(self):
        _requires_multi_gpu(4)
        _run_distributed(_worker_cpu_init_placement, 4)

    def test_frozen_weight_pooled_trainable_left_in_ddp(self):
        _requires_multi_gpu(4)
        _run_distributed(_worker_frozen_placement_under_ddp, 4)
