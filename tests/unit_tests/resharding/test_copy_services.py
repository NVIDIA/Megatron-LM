# Copyright (c) 2024, NVIDIA CORPORATION. All rights reserved.

"""Unit tests for shared copy_services utilities.

Covers:
- ``match_local_ops_by_task_id``: pairing semantics and every error branch.
- ``CopyService.close()`` default no-op contract.
- Explicit opt-in for multiple runs per plan.
- NCCL communicator initialization on ranks with no local operations.
"""

import os
import sys
import types
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist

from megatron.core.resharding.copy_services.base import (
    CopyService,
    RecvOp,
    SendOp,
    match_local_ops_by_task_id,
)
from megatron.core.resharding.copy_services.gloo_copy_service import GlooCopyService
from megatron.core.resharding.copy_services.nccl_copy_service import NCCLCopyService
from megatron.core.resharding.copy_services.nixl_copy_service import NixlCopyService
from megatron.core.resharding.copy_services.nvshmem_copy_service import NVSHMEMCopyService
from tests.unit_tests.determinism.utils import get_cycles_per_ms
from tests.unit_tests.test_utilities import Utils


def _t():
    return torch.zeros(4)


class TestMatchLocalOps:
    """match_local_ops_by_task_id pairs by task_id and rejects malformed inputs."""

    def test_single_pair(self):
        sends = [SendOp(task_id=1, tensor=_t(), dest_rank=0)]
        recvs = [RecvOp(task_id=1, tensor=_t(), src_rank=0)]
        pairs = match_local_ops_by_task_id(sends, recvs, "Test", rank=0)
        assert len(pairs) == 1
        send_op, recv_op = pairs[0]
        assert send_op is sends[0]
        assert recv_op is recvs[0]

    def test_pairs_match_across_order(self):
        """Order of sends vs recvs doesn't matter; pairing is by task_id."""
        sends = [
            SendOp(task_id=1, tensor=_t(), dest_rank=0),
            SendOp(task_id=2, tensor=_t(), dest_rank=0),
        ]
        recvs = [
            RecvOp(task_id=2, tensor=_t(), src_rank=0),
            RecvOp(task_id=1, tensor=_t(), src_rank=0),
        ]
        pairs = match_local_ops_by_task_id(sends, recvs, "Test", rank=0)
        pair_ids = {(s.task_id, r.task_id) for s, r in pairs}
        assert pair_ids == {(1, 1), (2, 2)}

    def test_empty_lists(self):
        pairs = match_local_ops_by_task_id([], [], "Test", rank=0)
        assert pairs == []

    def test_none_send_task_id_raises(self):
        sends = [SendOp(task_id=None, tensor=_t(), dest_rank=0)]
        recvs = [RecvOp(task_id=1, tensor=_t(), src_rank=0)]
        with pytest.raises(RuntimeError, match="requires a task_id"):
            match_local_ops_by_task_id(sends, recvs, "TestBackend", rank=0)

    def test_none_recv_task_id_raises(self):
        sends = [SendOp(task_id=1, tensor=_t(), dest_rank=0)]
        recvs = [RecvOp(task_id=None, tensor=_t(), src_rank=0)]
        with pytest.raises(RuntimeError, match="requires a task_id"):
            match_local_ops_by_task_id(sends, recvs, "TestBackend", rank=0)

    def test_more_sends_than_recvs_raises(self):
        sends = [
            SendOp(task_id=1, tensor=_t(), dest_rank=0),
            SendOp(task_id=2, tensor=_t(), dest_rank=0),
        ]
        recvs = [RecvOp(task_id=1, tensor=_t(), src_rank=0)]
        with pytest.raises(RuntimeError, match="unmatched local ops"):
            match_local_ops_by_task_id(sends, recvs, "TestBackend", rank=7)

    def test_more_recvs_than_sends_raises(self):
        sends = [SendOp(task_id=1, tensor=_t(), dest_rank=0)]
        recvs = [
            RecvOp(task_id=1, tensor=_t(), src_rank=0),
            RecvOp(task_id=2, tensor=_t(), src_rank=0),
        ]
        with pytest.raises(RuntimeError, match="unmatched local ops"):
            match_local_ops_by_task_id(sends, recvs, "TestBackend", rank=7)

    def test_duplicate_send_task_ids_raises(self):
        """Duplicate task_ids in sends collapse the dict — triggers count-mismatch raise."""
        sends = [
            SendOp(task_id=1, tensor=_t(), dest_rank=0),
            SendOp(task_id=1, tensor=_t(), dest_rank=0),  # duplicate
        ]
        recvs = [
            RecvOp(task_id=1, tensor=_t(), src_rank=0),
            RecvOp(task_id=2, tensor=_t(), src_rank=0),
        ]
        with pytest.raises(RuntimeError, match="unmatched local ops"):
            match_local_ops_by_task_id(sends, recvs, "TestBackend", rank=7)

    def test_duplicate_recv_task_ids_raises(self):
        sends = [
            SendOp(task_id=1, tensor=_t(), dest_rank=0),
            SendOp(task_id=2, tensor=_t(), dest_rank=0),
        ]
        recvs = [
            RecvOp(task_id=1, tensor=_t(), src_rank=0),
            RecvOp(task_id=1, tensor=_t(), src_rank=0),  # duplicate
        ]
        with pytest.raises(RuntimeError, match="unmatched local ops"):
            match_local_ops_by_task_id(sends, recvs, "TestBackend", rank=7)

    def test_mismatched_task_ids_raises(self):
        """Equal counts but task_ids don't overlap — should raise missing-send."""
        sends = [SendOp(task_id=1, tensor=_t(), dest_rank=0)]
        recvs = [RecvOp(task_id=99, tensor=_t(), src_rank=0)]
        with pytest.raises(RuntimeError, match="missing local send"):
            match_local_ops_by_task_id(sends, recvs, "TestBackend", rank=0)

    def test_error_message_includes_backend_and_rank(self):
        sends = [SendOp(task_id=None, tensor=_t(), dest_rank=0)]
        recvs = [RecvOp(task_id=1, tensor=_t(), src_rank=0)]
        with pytest.raises(RuntimeError) as exc_info:
            match_local_ops_by_task_id(sends, recvs, "TestBackend", rank=0)
        assert "TestBackend" in str(exc_info.value)


class TestCopyServiceClose:
    """CopyService.close() default is a no-op; subclasses may override."""

    def test_default_close_is_noop_and_returns_none(self):
        class _Stub(CopyService):
            def __init__(self):  # bypass dist requirement
                pass

            def submit_send(self, *args, **kwargs):
                pass

            def submit_recv(self, *args, **kwargs):
                pass

            def run(self):
                pass

        svc = _Stub()
        result = svc.close()
        assert result is None

    def test_subclass_can_override_close(self):
        class _ClosingService(CopyService):
            def __init__(self):
                self.closed = False

            def submit_send(self, *args, **kwargs):
                pass

            def submit_recv(self, *args, **kwargs):
                pass

            def run(self):
                pass

            def close(self):
                self.closed = True

        svc = _ClosingService()
        assert svc.closed is False
        svc.close()
        assert svc.closed is True


def test_nixl_service_skips_redundant_process_group_barrier():
    """NIXL's ready/data protocol provides its own peer completion."""
    assert NixlCopyService.requires_process_group_barrier is False


@pytest.mark.parametrize("service_cls", [NCCLCopyService, GlooCopyService])
def test_local_copy_waits_for_current_stream(service_cls):
    """A local copy must observe writes already queued on the caller's stream."""
    Utils.initialize_distributed()
    service = service_cls()
    source = torch.zeros(1, device="cuda")
    destination = torch.zeros_like(source)
    torch.cuda.synchronize()

    producer_gate = torch.cuda.Event()
    release_stream = torch.cuda.Stream()
    with torch.cuda.stream(release_stream):
        torch.cuda._sleep(int(50 * get_cycles_per_ms()))
        producer_gate.record()

    torch.cuda.current_stream().wait_event(producer_gate)
    source.fill_(1)

    service.submit_send(source, dist.get_rank(), task_id=0)
    service.submit_recv(destination, dist.get_rank(), task_id=0)
    service.run()

    torch.cuda.synchronize()

    torch.testing.assert_close(destination, torch.ones_like(destination))


@pytest.mark.parametrize(
    ("service_cls", "run_method"),
    [(NixlCopyService, "_do_local_copies"), (NVSHMEMCopyService, "run")],
    ids=("nixl", "nvshmem"),
)
def test_optional_backend_local_copy_waits_for_current_stream(service_cls, run_method):
    service = object.__new__(service_cls)
    service.rank = 0
    source = torch.zeros(1, device="cuda")
    destination = torch.zeros_like(source)
    torch.cuda.synchronize()

    producer_gate = torch.cuda.Event()
    release_stream = torch.cuda.Stream()
    with torch.cuda.stream(release_stream):
        torch.cuda._sleep(int(50 * get_cycles_per_ms()))
        producer_gate.record()

    torch.cuda.current_stream().wait_event(producer_gate)
    source.fill_(1)

    service.send_ops = [SendOp(task_id=0, tensor=source, dest_rank=0)]
    service.recv_ops = [RecvOp(task_id=0, tensor=destination, src_rank=0)]
    service._local_send_ops = {0: source}
    service._local_recv_ops = {0: destination}
    service._copy_stream = service._local_copy_stream = torch.cuda.Stream()
    service._initialized = True
    service._remote = Mock()

    getattr(service, run_method)()

    torch.cuda.synchronize()
    torch.testing.assert_close(destination, torch.ones_like(destination))


def test_multiple_runs_per_plan_require_explicit_backend_support():
    """Third-party services stay model-wide unless they accept the stream contract."""
    assert CopyService.supports_multiple_runs_per_plan is False
    assert GlooCopyService.supports_multiple_runs_per_plan is True
    assert NCCLCopyService.supports_multiple_runs_per_plan is True
    assert NVSHMEMCopyService.supports_multiple_runs_per_plan is True
    assert NixlCopyService.supports_multiple_runs_per_plan is False


def test_nccl_service_reuses_connected_group_with_idle_ranks():
    """Refit can reuse a warm group while some ranks never submit P2P work."""
    Utils.initialize_distributed()
    world_size = dist.get_world_size()
    if world_size < 3:
        pytest.skip("Requires two transfer ranks and at least one idle rank")
    rank = dist.get_rank()
    group = dist.new_group(backend="nccl")
    try:
        token = torch.ones(1, device="cuda", dtype=torch.int32)
        dist.all_reduce(token, group=group)
        assert token.item() == world_size

        for publication in range(2):
            service = NCCLCopyService(group=group)
            try:
                service.run()
                source = torch.full((4,), publication + 1, device="cuda")
                destination = torch.zeros_like(source)
                if rank == 0:
                    service.submit_send(source, 1, task_id=0)
                elif rank == 1:
                    service.submit_recv(destination, 0, task_id=0)
                service.run()
                torch.cuda.synchronize()
                if rank == 1:
                    torch.testing.assert_close(destination, source, rtol=0, atol=0)
            finally:
                service.close()
        dist.barrier(group=group)
    finally:
        dist.destroy_process_group(group)


def _windowing_fixture(monkeypatch, *, rank=0, world=2):
    """NCCL service with fakes for the process group, streams, and batch_isend_irecv."""
    device = torch.device("cuda", rank)

    class Group:
        def rank(self):
            return rank

        def size(self):
            return world

    class Stream:
        def wait_stream(self, _stream):
            pass

    class Work:
        def wait(self):
            pass

    calls: list[int] = []

    def fake_batch_isend_irecv(ops):
        calls.append(len(ops))
        return [Work()]

    stream = Stream()
    monkeypatch.setattr(torch.cuda, "current_device", lambda: device.index)
    monkeypatch.setattr(torch.cuda, "Stream", lambda: stream)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: stream)
    import torch.distributed as dist

    monkeypatch.setattr(dist, "batch_isend_irecv", fake_batch_isend_irecv)
    monkeypatch.setattr(dist, "P2POp", lambda op, tensor, peer, group=None: (op, peer))
    service = NCCLCopyService(group=Group())
    service._nccl_connected = True
    return service, calls


class _Plan:
    def __init__(self, total_tasks, num_batches=1):
        self.total_tasks = total_tasks
        self.num_batches = num_batches


class TestNCCLTaskWindows:
    """A huge single-batch submission is issued in global task-id windows."""

    def test_large_single_batch_plan_is_windowed(self, monkeypatch):
        service, calls = _windowing_fixture(monkeypatch)
        monkeypatch.setattr(NCCLCopyService, "TASK_WINDOW", 256)
        service.set_plan(_Plan(total_tasks=600, num_batches=1))
        # This rank owns only the odd task ids: windows are still keyed by the
        # global id, so the peer (owning the even ids) lands in the same windows.
        for task_id in range(1, 600, 2):
            service.submit_send(_t(), dest_rank=1, task_id=task_id)
        service.run()
        assert calls == [128, 128, 44]
        assert not service.send_ops and not service.recv_ops

    def test_small_plan_uses_one_group(self, monkeypatch):
        service, calls = _windowing_fixture(monkeypatch)
        monkeypatch.setattr(NCCLCopyService, "TASK_WINDOW", 256)
        service.set_plan(_Plan(total_tasks=200, num_batches=1))
        for task_id in range(200):
            service.submit_recv(_t(), src_rank=1, task_id=task_id)
        service.run()
        assert calls == [200]

    def test_planner_batches_are_trusted(self, monkeypatch):
        """Multi-batch plans already bound each run(); no extra windowing."""
        service, calls = _windowing_fixture(monkeypatch)
        monkeypatch.setattr(NCCLCopyService, "TASK_WINDOW", 4)
        service.set_plan(_Plan(total_tasks=600, num_batches=20))
        for task_id in range(30):
            service.submit_send(_t(), dest_rank=1, task_id=task_id)
        service.run()
        assert calls == [30]

    def test_missing_task_ids_fall_back_to_one_group(self, monkeypatch):
        service, calls = _windowing_fixture(monkeypatch)
        monkeypatch.setattr(NCCLCopyService, "TASK_WINDOW", 4)
        service.set_plan(_Plan(total_tasks=600, num_batches=1))
        for _ in range(10):
            service.submit_send(_t(), dest_rank=1, task_id=None)
        service.run()
        assert calls == [10]

    def test_windowing_can_be_disabled(self, monkeypatch):
        service, calls = _windowing_fixture(monkeypatch)
        monkeypatch.setattr(NCCLCopyService, "TASK_WINDOW", 0)
        service.set_plan(_Plan(total_tasks=600, num_batches=1))
        for task_id in range(600):
            service.submit_send(_t(), dest_rank=1, task_id=task_id)
        service.run()
        assert calls == [600]


class _WriteAgent:
    """NIXL agent stub for a source rank: each WRITE handle reports scripted states."""

    def __init__(self, states):
        self.states = {peer: list(seq) for peer, seq in states.items()}
        self.released = []
        self._ready = {peer: [b"R0"] for peer in states}

    def register_memory(self, tensors):
        return "registration"

    def get_xfer_descs(self, descs, mem_type=None):
        return descs

    def initialize_xfer(self, op, local, remote, peer, notif_msg):
        assert op == "WRITE" and notif_msg == b"D0"
        return peer  # the handle names its destination agent

    def transfer(self, handle):
        return "PROC"

    def check_xfer_state(self, handle):
        assert handle not in self.released, "a released WRITE was checked again"
        seq = self.states[handle]
        return seq.pop(0) if len(seq) > 1 else seq[0]

    def release_xfer_handle(self, handle):
        self.released.append(handle)

    def get_new_notifs(self):
        ready, self._ready = self._ready, {}
        return ready

    def send_notif(self, peer, msg):
        raise AssertionError("a pure source sends no ready notification")


def _nixl_source_service(agent, write_timeout_s):
    """Rank 0 of a handshaken 3-rank group that WRITEs one tensor to ranks 1 and 2."""
    service = object.__new__(NixlCopyService)
    service.rank, service.world_size = 0, 3
    service.agent = agent
    service.write_timeout_s = write_timeout_s
    service.send_ops = [
        SendOp(task_id=dst, tensor=torch.ones(4, device="cuda"), dest_rank=dst) for dst in (1, 2)
    ]
    service.recv_ops = []
    service._copy_stream = torch.cuda.Stream()
    service._remote_agent_names = {1: "peer1", 2: "peer2"}
    service._gathered = {dst: (f"peer{dst}", b"", {dst: (0, 16, 0)}) for dst in (1, 2)}
    service._recv_descs = {}
    service._reg = {}
    service._seq = 0
    service._future_notifs = {}
    return service


def test_nixl_refit_write_error_releases_every_handle():
    """An errored WRITE is raised only after every WRITE has settled and been released."""
    agent = _WriteAgent({"peer1": ["ERR"], "peer2": ["PROC", "PROC", "DONE"]})
    service = _nixl_source_service(agent, write_timeout_s=60.0)

    with pytest.raises(RuntimeError, match="WRITE to dst 1"):
        service.run()
    assert sorted(agent.released) == ["peer1", "peer2"]


def test_nixl_refit_release_failure_raises_after_every_write_settles():
    """A WRITE whose handle cannot be released fails the refit, but only after every other
    WRITE has settled and been released: a leaked NIXL handle is not silently tolerated."""

    class _FailingReleaseAgent(_WriteAgent):
        def release_xfer_handle(self, handle):
            super().release_xfer_handle(handle)
            if handle == "peer1":
                raise RuntimeError("release boom")

    agent = _FailingReleaseAgent({"peer1": ["DONE"], "peer2": ["PROC", "PROC", "DONE"]})
    service = _nixl_source_service(agent, write_timeout_s=60.0)

    with pytest.raises(
        RuntimeError, match=r"WRITE to dst 1: release_xfer_handle failed: release boom"
    ):
        service.run()
    assert sorted(agent.released) == ["peer1", "peer2"]


def test_nixl_refit_stuck_write_times_out():
    """A WRITE that never reaches a terminal state raises instead of hanging the refit."""
    agent = _WriteAgent({"peer1": ["DONE"], "peer2": ["PROC"]})
    service = _nixl_source_service(agent, write_timeout_s=0.2)

    with pytest.raises(TimeoutError, match=r"timed out after 0\.2s.*WRITE to dst 2"):
        service.run()
    # The settled WRITE is released; the one still in flight may still access its buffers.
    assert agent.released == ["peer1"]


def test_nixl_refit_rejects_ucx_tls_without_cuda_transport(monkeypatch):
    """A host-only UCX_TLS pin fails refit setup instead of being rewritten in place:
    UCX_TLS is read once per process and shared with every other NIXL user."""
    monkeypatch.setenv("UCX_TLS", "tcp")
    group = Mock()
    group.rank.return_value, group.size.return_value = 0, 1

    with pytest.raises(RuntimeError, match=r"NIXL refit: UCX_TLS='tcp'.*add cuda_copy,cuda_ipc"):
        NixlCopyService(group=group)
    assert os.environ["UCX_TLS"] == "tcp"


def test_nixl_refit_rejects_ucx_before_1_22(monkeypatch):
    """Refit's agent runs NIXL's progress thread (the nixl_agent_config default), so it
    refuses a UCX whose worker arming crashes that thread."""
    from megatron.core.distributed import nixl_transfers

    api = types.ModuleType("nixl._api")
    api.nixl_agent = lambda name, config: object()
    api.nixl_agent_config = lambda **kwargs: kwargs
    package = types.ModuleType("nixl")
    package._api = api
    monkeypatch.setitem(sys.modules, "nixl", package)
    monkeypatch.setitem(sys.modules, "nixl._api", api)
    monkeypatch.delenv("UCX_TLS", raising=False)
    monkeypatch.setattr(
        nixl_transfers, "loaded_ucx_versions", lambda: [("/lib/libucp.so.0", (1, 21, 0))]
    )
    group = Mock()
    group.rank.return_value, group.size.return_value = 0, 1

    with pytest.raises(RuntimeError, match=r"^NIXL refit: NIXL loaded UCX 1\.21\.0.*#11499"):
        NixlCopyService(group=group)
