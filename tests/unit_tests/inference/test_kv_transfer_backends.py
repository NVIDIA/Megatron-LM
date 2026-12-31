# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

from types import SimpleNamespace

import pytest
import torch

from megatron.core.inference.disaggregation.ssm_reshard import SSMShardLayout, SSMStateDims
from megatron.core.inference.disaggregation.transfer_backends import base


class _FakeCudaBuffer:
    is_cuda = True


@pytest.mark.parametrize(
    ("package_name", "distribution_name"), [("nixl_cu12", "nixl-cu12"), ("nixl_cu13", "nixl-cu13")]
)
def test_nixl_detects_active_cuda_distribution(monkeypatch, package_name, distribution_name):
    from megatron.core.inference.disaggregation.transfer_backends import nixl as nixl_mod

    monkeypatch.setattr(
        nixl_mod.importlib_metadata,
        "packages_distributions",
        lambda: {"nixl": ["nixl"], package_name: [distribution_name]},
    )

    assert nixl_mod._detect_nixl_variant(f"{package_name}._api") == package_name


@pytest.mark.parametrize(
    ("configured_tls", "fix"),
    [
        ("tcp", "add cuda_copy,cuda_ipc (UCX_TLS=tcp,cuda_copy,cuda_ipc)"),
        ("^cuda", "remove cuda from the UCX_TLS exclusion list"),
        ("^cuda_copy,cuda_ipc,gdr_copy", "remove cuda_copy,cuda_ipc,gdr_copy from"),
    ],
)
def test_nixl_rejects_ucx_config_without_cuda_transport(monkeypatch, configured_tls, fix):
    from megatron.core.inference.disaggregation.transfer_backends import nixl as nixl_mod

    monkeypatch.setenv("UCX_TLS", configured_tls)

    with pytest.raises(RuntimeError, match="does not enable a CUDA transport") as error:
        nixl_mod._validate_ucx_transport_config(_FakeCudaBuffer())
    assert fix in str(error.value) and "or unset UCX_TLS" in str(error.value)


@pytest.mark.parametrize("configured_tls", [None, "all", "rc,cuda_copy", "^tcp"])
def test_nixl_accepts_ucx_config_with_cuda_transport(monkeypatch, configured_tls):
    from megatron.core.inference.disaggregation.transfer_backends import nixl as nixl_mod

    monkeypatch.delenv("UCX_MEMTYPE_CACHE", raising=False)
    if configured_tls is None:
        monkeypatch.delenv("UCX_TLS", raising=False)
    else:
        monkeypatch.setenv("UCX_TLS", configured_tls)

    nixl_mod._validate_ucx_transport_config(_FakeCudaBuffer())

    assert nixl_mod.os.environ["UCX_MEMTYPE_CACHE"] == "n"


def test_nixl_rejects_cuda_major_variant_mismatch(monkeypatch):
    from megatron.core.inference.disaggregation.transfer_backends import nixl as nixl_mod

    monkeypatch.setattr(nixl_mod, "_NIXL_VARIANT", "nixl_cu12")
    monkeypatch.setattr(nixl_mod.torch.version, "cuda", "13.2")

    with pytest.raises(RuntimeError, match="NIXL selected nixl_cu12"):
        nixl_mod._validate_nixl_cuda_support(object(), _FakeCudaBuffer())


def test_nixl_rejects_ucx_without_vram_support(monkeypatch):
    from megatron.core.inference.disaggregation.transfer_backends import nixl as nixl_mod

    class FakeAgent:
        def get_backend_mem_types(self, backend):
            assert backend == "UCX"
            return ["DRAM"]

    monkeypatch.setattr(nixl_mod, "_NIXL_VARIANT", "nixl_cu13")
    monkeypatch.setattr(nixl_mod.torch.version, "cuda", "13.2")

    with pytest.raises(RuntimeError, match="does not report CUDA/VRAM"):
        nixl_mod._validate_nixl_cuda_support(FakeAgent(), _FakeCudaBuffer())


def test_nixl_accepts_matching_variant_with_vram_support(monkeypatch):
    from megatron.core.inference.disaggregation.transfer_backends import nixl as nixl_mod

    class FakeAgent:
        def get_backend_mem_types(self, backend):
            assert backend == "UCX"
            return ["DRAM", "VRAM"]

    monkeypatch.setattr(nixl_mod, "_NIXL_VARIANT", "nixl_cu13")
    monkeypatch.setattr(nixl_mod.torch.version, "cuda", "13.2")

    nixl_mod._validate_nixl_cuda_support(FakeAgent(), _FakeCudaBuffer())


@pytest.mark.parametrize("version", [(1, 21, 0), (1, 21, 1), (1, 18, 0)])
def test_nixl_rejects_ucx_before_1_22(version):
    from megatron.core.extensions import nixl_transfers

    with pytest.raises(RuntimeError) as excinfo:
        nixl_transfers.validate_ucx_version_for_progress_thread(
            "NIXL test", [("/lib/libucp.so.0", version)]
        )
    message = str(excinfo.value)
    assert message.startswith("NIXL test: NIXL loaded UCX ")
    assert "/lib/libucp.so.0" in message
    assert "openucx/ucx commit 03e896d6c, #11499" in message
    assert "nixl-cu13>=1.4.1" in message


@pytest.mark.parametrize(
    "versions", [[("/lib/libucp.so.0", (1, 22, 0))], [("/lib/libucp.so.0", (2, 0, 0))], []]
)
def test_nixl_accepts_ucx_1_22_or_unknown(versions):
    from megatron.core.extensions import nixl_transfers

    nixl_transfers.validate_ucx_version_for_progress_thread("NIXL test", versions)


def test_nixl_reads_loaded_ucx_versions():
    from megatron.core.extensions import nixl_transfers

    for path, version in nixl_transfers.loaded_ucx_versions():
        assert "libucp" in path
        assert len(version) == 3 and version[0] >= 1


def test_nixl_agent_context_rejects_ucx_before_1_22(monkeypatch):
    from megatron.core.extensions import nixl_transfers
    from megatron.core.inference.disaggregation.transfer_backends import nixl as nixl_mod

    monkeypatch.setattr(nixl_mod, "nixl_agent", lambda name, config: object())
    monkeypatch.setattr(nixl_mod, "nixl_agent_config", lambda **kwargs: kwargs)
    monkeypatch.setattr(
        nixl_transfers, "loaded_ucx_versions", lambda: [("/lib/libucp.so.0", (1, 21, 0))]
    )

    with pytest.raises(
        RuntimeError, match=r"^NIXL disaggregated inference: NIXL loaded UCX 1\.21\.0"
    ):
        nixl_mod._NixlAgentContext("decode")


def test_nixl_start_failure_exposes_pollable_cleanup():
    from megatron.core.inference.disaggregation.transfer_backends import nixl as nixl_mod

    class FakeAgent:
        def get_xfer_descs(self, values, mem_type):
            return values

        def initialize_xfer(self, *_args):
            return object()

        def transfer(self, _xfer):
            raise RuntimeError("failed")

    backend = object.__new__(nixl_mod.NixlTransferBackend)
    backend._agent = FakeAgent()
    backend._ensure_peer_registered = lambda _meta: "peer"
    backend._bytes_per_slice = 16
    backend._outer_stride_bytes = 64
    backend._buf_ptr = 1024
    backend._device_id = 0

    with pytest.raises(base.TransferStartError) as error:
        backend._begin_transfer(
            {"base_addr": 2048, "device_id": 0, "bytes_per_slice": 16, "outer_stride_bytes": 64},
            [1],
            [2],
            0,
            0,
            1,
        )

    assert len(error.value.cleanup_handles) == 1
    assert not error.value.storage_safe


def test_backend_registry_selects_by_explicit_name():
    assert base.construct_kv_transfer_backend_class("nixl").name == "nixl"

    try:
        base.construct_kv_transfer_backend_class("unsupported")
    except ValueError as exc:
        assert "expected 'nixl'" in str(exc)
    else:
        raise AssertionError("unsupported backend should raise")


def test_ssm_geometry_uses_conv_and_recurrent_state_names():
    layout = SSMShardLayout(
        global_rank=0,
        tp_size=1,
        tp_rank=0,
        layer_start=0,
        num_layers=1,
        dims=SSMStateDims(nheads=2, headdim=4, d_state=5, ngroups=1, d_conv=3),
    )
    memory_buffer = torch.zeros(1, 3, 2, 4, 5)
    geometry = base.compute_buffer_geometry(
        memory_buffer,
        expected_num_blocks=3,
        backend_name="test",
        heads_per_partition=2,
        ssm_layout=layout,
        ssm_state_kind="recurrent",
    )

    metadata = base.export_geometry_meta(geometry, layout)
    assert metadata["ssm_layout"]["dims"]["nheads"] == 2
    assert "mamba_layout" not in metadata

    with pytest.raises(ValueError, match="'conv' or 'recurrent'"):
        base.compute_buffer_geometry(
            memory_buffer,
            expected_num_blocks=3,
            backend_name="test",
            heads_per_partition=2,
            ssm_layout=layout,
            ssm_state_kind="ssm",
        )


def test_kv_geometry_exports_layout_when_tp_replicates_kv_heads():
    """TP4 over 2 KV heads: each rank caches one replicated head. The layout
    must still be exported so every rank advertises the same KV geometry."""
    from megatron.core.inference.disaggregation.coordinator_runtime import (
        _instance_transfer_signature,
    )

    num_layers, num_heads, tp_size, head_dim, tokens, blocks = 2, 2, 4, 4, 3, 5
    metas = []
    for tp_rank in range(tp_size):
        geometry = base.compute_buffer_geometry(
            torch.zeros(2, num_layers, blocks, tokens, 1, head_dim),
            expected_num_blocks=blocks,
            backend_name="test",
            tp_size=tp_size,
            tp_rank=tp_rank,
            num_kv_heads_global=num_heads,
            heads_per_partition=1,
            head_dim=head_dim,
            tokens_per_block=tokens,
            global_rank=tp_rank,
            pp_size=1,
            pp_rank=0,
            num_layers_global=num_layers,
            layer_start=0,
            layer_end=num_layers,
        )
        assert geometry.layout.head_range() == (tp_rank // 2, tp_rank // 2 + 1)
        metas.append(base.export_geometry_meta(geometry))

    _instance_transfer_signature(metas)


def test_ssm_geometry_uses_explicit_live_slot_axis():
    layout = SSMShardLayout(
        global_rank=0,
        tp_size=1,
        tp_rank=0,
        layer_start=0,
        num_layers=3,
        dims=SSMStateDims(nheads=2, headdim=4, d_state=5, ngroups=1, d_conv=3),
    )
    geometry = base.compute_buffer_geometry(
        torch.zeros(3, 3, 2, 4, 5),
        expected_num_blocks=3,
        backend_name="test",
        heads_per_partition=2,
        ssm_layout=layout,
        ssm_state_kind="recurrent",
    )

    assert geometry.blocks_axis == 1


def test_nixl_direct_backend_exports_metadata_with_fake_agent(monkeypatch):
    from megatron.core.inference.disaggregation.transfer_backends import nixl as nixl_mod

    class FakeAgentConfig:
        def __init__(self, *, enable_prog_thread):
            self.enable_prog_thread = enable_prog_thread

    class FakeAgent:
        def __init__(self, name, config):
            self.name = name
            self.config = config

        def get_agent_metadata(self):
            return b"agent-meta"

        def register_memory(self, tensor):
            return ("reg", tuple(tensor.shape))

    monkeypatch.setattr(nixl_mod, "_HAVE_NIXL", True)
    monkeypatch.setattr(nixl_mod, "nixl_agent", FakeAgent)
    monkeypatch.setattr(nixl_mod, "nixl_agent_config", FakeAgentConfig)

    backend = nixl_mod.NixlTransferBackend(
        "prefill", torch.zeros(2, 3, 5, dtype=torch.float32), expected_num_blocks=3
    )
    metadata = backend.export_meta()

    assert metadata["agent_name"] == "prefill"
    assert metadata["bytes_per_slice"] == 20
    assert metadata["num_outer"] == 2
    assert metadata["num_blocks"] == 3
    assert metadata["blocks_axis"] == 1
    assert backend._agent.config.enable_prog_thread is True


def test_nixl_registered_buffers_share_agent_and_peer_cache(monkeypatch):
    from megatron.core.inference.disaggregation.transfer_backends import nixl as nixl_mod

    agents = []

    class FakeAgent:
        def __init__(self, name, config):
            self.registrations = []
            self.deregistrations = []
            agents.append(self)

        def get_agent_metadata(self):
            return f"registrations={len(self.registrations)}".encode()

        def register_memory(self, tensor):
            self.registrations.append(tensor)
            return ("reg", len(self.registrations))

        def deregister_memory(self, registration):
            self.deregistrations.append(registration)

    monkeypatch.setattr(nixl_mod, "_HAVE_NIXL", True)
    monkeypatch.setattr(nixl_mod, "nixl_agent", FakeAgent)
    monkeypatch.setattr(nixl_mod, "nixl_agent_config", lambda **_: object())

    backend = nixl_mod.NixlTransferBackend(
        "prefill", torch.zeros(2, 3, 5, dtype=torch.float32), expected_num_blocks=3
    )
    sibling = backend.new_registered_buffer(
        agent_name="prefill-mamba-conv",
        memory_buffer=torch.zeros(2, 4, 5, dtype=torch.float32),
        expected_num_blocks=4,
    )

    assert len(agents) == 1
    assert sibling._agent is backend._agent
    assert sibling._known_peers is backend._known_peers
    assert sibling.export_meta()["agent_name"] == "prefill"
    assert backend.export_meta()["agent_metadata_b64"] == "cmVnaXN0cmF0aW9ucz0y"

    agent = backend._agent
    agent_context = backend._agent_context
    assert agent_context.ref_count == 2

    backend.close()
    assert agent_context.ref_count == 1
    assert agent_context.agent is agent
    assert sibling._agent is agent

    sibling.close()
    assert agent_context.ref_count == 0
    assert agent_context.agent is None
    assert agent.deregistrations == [("reg", 1), ("reg", 2)]


def test_nixl_rejects_registration_after_metadata_export(monkeypatch):
    """A peer loads an agent's metadata once, so it must cover every registered buffer."""
    from megatron.core.inference.disaggregation.transfer_backends import nixl as nixl_mod

    class FakeAgent:
        def __init__(self, name, config):
            self.registrations = []

        def get_agent_metadata(self):
            return f"registrations={len(self.registrations)}".encode()

        def register_memory(self, tensor):
            self.registrations.append(tensor)
            return len(self.registrations)

    monkeypatch.setattr(nixl_mod, "_HAVE_NIXL", True)
    monkeypatch.setattr(nixl_mod, "nixl_agent", FakeAgent)
    monkeypatch.setattr(nixl_mod, "nixl_agent_config", lambda **_: object())

    kv = nixl_mod.NixlTransferBackend(
        "prefill", torch.zeros(2, 3, 5, dtype=torch.float32), expected_num_blocks=3
    )
    kv.export_meta()

    with pytest.raises(RuntimeError, match="already exported its metadata"):
        kv.new_registered_buffer(
            agent_name="prefill-dsa",
            memory_buffer=torch.zeros(1, 3, 5, dtype=torch.float32),
            expected_num_blocks=3,
        )
    assert len(kv._agent.registrations) == 1
    assert kv._agent_context.ref_count == 1


def test_nixl_begin_pull_blocks_uses_remote_metadata_with_fake_agent(monkeypatch):
    from megatron.core.inference.disaggregation.transfer_backends import nixl as nixl_mod

    class FakeAgent:
        def __init__(self, name, config):
            self.name = name
            self.transferred = False

        def get_agent_metadata(self):
            return b"local"

        def register_memory(self, tensor):
            return ("reg", tuple(tensor.shape))

        def add_remote_agent(self, metadata):
            assert metadata == b"remote"
            return "peer"

        def get_xfer_descs(self, tuples, mem_type):
            assert mem_type == "VRAM"
            return tuples

        def initialize_xfer(self, op, local_desc, remote_desc, peer_id):
            assert op == "READ"
            assert peer_id == "peer"
            return (local_desc, remote_desc)

        def transfer(self, xfer):
            self.transferred = True

        def check_xfer_state(self, xfer):
            assert self.transferred
            return "DONE"

        def release_xfer_handle(self, xfer):
            pass

    monkeypatch.setattr(nixl_mod, "_HAVE_NIXL", True)
    monkeypatch.setattr(nixl_mod, "nixl_agent", FakeAgent)
    monkeypatch.setattr(nixl_mod, "nixl_agent_config", lambda **_: object())

    backend = nixl_mod.NixlTransferBackend(
        "decode", torch.zeros(2, 3, 5, dtype=torch.float32), expected_num_blocks=3
    )
    peer_meta = {
        "agent_name": "prefill",
        "agent_metadata_b64": "cmVtb3Rl",
        "base_addr": 1234,
        "bytes_per_slice": 20,
        "num_outer": 2,
        "outer_stride_bytes": 60,
        "num_blocks": 3,
        "device_id": 0,
        "blocks_axis": 1,
    }
    backend.begin_pull_blocks(peer_meta, [1], [2]).wait()

    assert backend._agent.transferred is True


def test_nixl_pull_coalesces_consecutive_blocks_per_outer_slice(monkeypatch):
    """Consecutive (src, dst) block runs become one descriptor per outer slice."""
    from megatron.core.inference.disaggregation.transfer_backends import nixl as nixl_mod

    class FakeAgent:
        def __init__(self, name, config):
            self.xfers = []

        def get_agent_metadata(self):
            return b"local"

        def register_memory(self, tensor):
            return ("reg", tuple(tensor.shape))

        def add_remote_agent(self, metadata):
            return "peer"

        def get_xfer_descs(self, tuples, mem_type):
            return list(tuples)

        def initialize_xfer(self, op, local_desc, remote_desc, peer_id):
            self.xfers.append((local_desc, remote_desc))
            return len(self.xfers)

        def transfer(self, xfer):
            pass

        def check_xfer_state(self, xfer):
            return "DONE"

        def release_xfer_handle(self, xfer):
            pass

    monkeypatch.setattr(nixl_mod, "_HAVE_NIXL", True)
    monkeypatch.setattr(nixl_mod, "nixl_agent", FakeAgent)
    monkeypatch.setattr(nixl_mod, "nixl_agent_config", lambda **_: object())

    # [outer=2, blocks=12, slice=5 floats]: 20-byte slices, 240-byte outer stride.
    buffer = torch.zeros(2, 12, 5, dtype=torch.float32)
    backend = nixl_mod.NixlTransferBackend("decode", buffer, expected_num_blocks=12)
    peer_base = 1 << 20
    peer_meta = {
        "agent_name": "prefill",
        "agent_metadata_b64": "cmVtb3Rl",
        "base_addr": peer_base,
        "bytes_per_slice": 20,
        "num_outer": 2,
        "outer_stride_bytes": 240,
        "num_blocks": 12,
        "device_id": 0,
        "blocks_axis": 1,
    }
    # Runs: 3,4,5 -> 7,8,9 (3 blocks); 9 -> 2; 10 -> 4 (src consecutive, dst not).
    backend.begin_pull_blocks(peer_meta, [3, 4, 5, 9, 10], [7, 8, 9, 2, 4]).wait()

    ((local, remote),) = backend._agent.xfers
    local_base = buffer.data_ptr()
    expected_runs = [(3, 7, 3), (9, 2, 1), (10, 4, 1)]
    expected_remote = [
        (peer_base + o * 240 + s * 20, n * 20, 0) for s, _, n in expected_runs for o in range(2)
    ]
    expected_local = [
        (local_base + o * 240 + d * 20, n * 20, backend._device_id)
        for _, d, n in expected_runs
        for o in range(2)
    ]
    assert remote == expected_remote
    assert local == expected_local


def test_nixl_begin_pull_blocks_returns_pollable_handle(monkeypatch):
    from megatron.core.inference.disaggregation.transfer_backends import nixl as nixl_mod

    class FakeAgent:
        def __init__(self, name, config):
            self.name = name
            self.transfers = 0
            self.polls = 0

        def get_agent_metadata(self):
            return b"local"

        def register_memory(self, tensor):
            return ("reg", tuple(tensor.shape))

        def add_remote_agent(self, metadata):
            assert metadata == b"remote"
            return "peer"

        def get_xfer_descs(self, tuples, mem_type):
            assert mem_type == "VRAM"
            return tuples

        def initialize_xfer(self, op, local_desc, remote_desc, peer_id):
            assert op == "READ"
            assert peer_id == "peer"
            return {"local": local_desc, "remote": remote_desc}

        def transfer(self, xfer):
            self.transfers += 1

        def check_xfer_state(self, xfer):
            self.polls += 1
            return "DONE" if self.polls >= 2 else "PENDING"

        def release_xfer_handle(self, xfer):
            pass

    monkeypatch.setattr(nixl_mod, "_HAVE_NIXL", True)
    monkeypatch.setattr(nixl_mod, "nixl_agent", FakeAgent)
    monkeypatch.setattr(nixl_mod, "nixl_agent_config", lambda **_: object())

    backend = nixl_mod.NixlTransferBackend(
        "decode", torch.zeros(2, 3, 5, dtype=torch.float32), expected_num_blocks=3
    )
    peer_meta = {
        "agent_name": "prefill",
        "agent_metadata_b64": "cmVtb3Rl",
        "base_addr": 1234,
        "bytes_per_slice": 20,
        "num_outer": 2,
        "outer_stride_bytes": 60,
        "num_blocks": 3,
        "device_id": 0,
        "blocks_axis": 1,
    }

    handle = backend.begin_pull_blocks(peer_meta, [1], [2])

    assert backend._agent.transfers == 1
    assert backend._agent.polls == 0
    assert handle.poll() is False
    assert handle.poll() is True


@pytest.mark.parametrize("fail_index", [None, 0, 2], ids=["all-done", "first-err", "last-err"])
def test_nixl_handle_polls_only_in_flight_transfers_and_releases_settled_ones(fail_index):
    """Each poll checks transfers in order up to the first one in flight, releases
    every settled transfer exactly once, and reports errors after all settle."""
    from megatron.core.inference.disaggregation.transfer_backends import nixl as nixl_mod

    # Transfer i stays in flight for i + 1 checks, then settles.
    class Agent:
        def __init__(self):
            self.checks = [0, 0, 0]
            self.released = []

        def check_xfer_state(self, xfer):
            assert xfer not in self.released, "a released transfer was checked again"
            self.checks[xfer] += 1
            if self.checks[xfer] <= xfer + 1:
                return "PROC"
            return "ERR" if xfer == fail_index else "DONE"

        def release_xfer_handle(self, xfer):
            self.released.append(xfer)

    agent = Agent()
    handle = nixl_mod.NixlPullHandle(
        agent=agent,
        xfers=[0, 1, 2],
        contexts=["a", "b", "c"],
        submitted_at=0,
        timeout_s=float("inf"),
    )
    results = []
    error = None
    while error is None and not (results and results[-1]):
        try:
            results.append(handle.poll())
        except RuntimeError as exc:
            error = exc
    # Seven polls, but each transfer is checked only while it is the first in flight
    # (checking all three on every poll would take 21 checks).
    assert len(results) + (error is not None) == 7
    assert agent.released == [0, 1, 2]
    assert agent.checks == [2, 3, 4]
    assert handle.done and handle.storage_safe
    assert handle.xfers == [0, 1, 2]
    if fail_index is None:
        assert error is None and results[-1] is True
        assert handle.poll() is True
    else:
        assert "abc"[fail_index] in str(error)
        with pytest.raises(RuntimeError):
            handle.poll()
    assert agent.checks == [2, 3, 4]


@pytest.mark.parametrize("fail_release", [0, 1, 2], ids=["first", "middle", "last"])
def test_nixl_handle_reports_release_failure_after_releasing_the_rest(fail_release):
    """A failed release_xfer_handle is not swallowed: it is reported like a transfer
    failure once every transfer has settled, every other handle is still released
    exactly once, no handle is checked or released again, and later polls re-raise."""
    from megatron.core.inference.disaggregation.transfer_backends import nixl as nixl_mod

    class Agent:
        def __init__(self):
            self.checked = []
            self.released = []

        def check_xfer_state(self, xfer):
            assert xfer not in self.released, "a released transfer was checked again"
            self.checked.append(xfer)
            return "DONE"

        def release_xfer_handle(self, xfer):
            self.released.append(xfer)
            if xfer == fail_release:
                raise RuntimeError("release boom")

    agent = Agent()
    handle = nixl_mod.NixlPullHandle(
        agent=agent,
        xfers=[0, 1, 2],
        contexts=["a", "b", "c"],
        submitted_at=0,
        timeout_s=float("inf"),
    )
    failed = "abc"[fail_release]
    with pytest.raises(RuntimeError, match=f"{failed}: release_xfer_handle failed: release boom"):
        handle.poll()
    assert agent.released == [0, 1, 2]
    assert agent.checked == [0, 1, 2]
    assert handle.settled == 3 and handle.done
    for _ in range(2):
        with pytest.raises(RuntimeError, match="release_xfer_handle failed"):
            handle.poll()
    assert agent.released == [0, 1, 2]
    assert agent.checked == [0, 1, 2]


def test_contiguous_block_runs_returns_named_runs():
    from megatron.core.inference.disaggregation.transfer_backends import nixl as nixl_mod

    runs = nixl_mod._contiguous_block_runs([4, 5, 6, 9, 10, 2], [0, 1, 2, 3, 4, 8])

    assert runs == [
        nixl_mod.BlockRun(src_start=4, dst_start=0, count=3),
        nixl_mod.BlockRun(src_start=9, dst_start=3, count=2),
        nixl_mod.BlockRun(src_start=2, dst_start=8, count=1),
    ]
    assert nixl_mod._contiguous_block_runs([], []) == []


def test_nixl_pull_skips_a_pipeline_stage_without_kv_layers(monkeypatch):
    """Stage 1 of the hybrid pattern `*|-` holds no KV-cache layer but keeps one placeholder
    plane, so its metadata pairs `num_outer=2` with an empty layer range. A PP=1 decode reads
    only stage 0's layer, and a decode stage without KV-cache layers reads nothing."""
    from megatron.core.inference.disaggregation.transfer_backends import nixl as nixl_mod

    class FakeAgent:
        def __init__(self, name, config):
            self.name = name
            self.read_peers = []

        def get_agent_metadata(self):
            return self.name.encode()

        def register_memory(self, tensor):
            return ("reg", tuple(tensor.shape))

        def add_remote_agent(self, metadata):
            return metadata.decode()

        def get_xfer_descs(self, tuples, mem_type):
            return tuples

        def initialize_xfer(self, op, local_desc, remote_desc, peer_id):
            assert op == "READ"
            self.read_peers.append(peer_id)
            return (local_desc, remote_desc)

        def transfer(self, xfer):
            pass

        def check_xfer_state(self, xfer):
            return "DONE"

        def release_xfer_handle(self, xfer):
            pass

    monkeypatch.setattr(nixl_mod, "_HAVE_NIXL", True)
    monkeypatch.setattr(nixl_mod, "nixl_agent", FakeAgent)
    monkeypatch.setattr(nixl_mod, "nixl_agent_config", lambda **_: object())

    def backend(name, global_rank, pp_size, pp_rank, layer_start, layer_end):
        # One plane of [K/V, plane, blocks, tokens, heads, head dim]; a placeholder on a stage
        # whose layer range is empty.
        return nixl_mod.NixlTransferBackend(
            name,
            torch.zeros(2, 1, 3, 4, 1, 2),
            expected_num_blocks=3,
            tp_size=1,
            tp_rank=0,
            num_kv_heads_global=1,
            heads_per_partition=1,
            head_dim=2,
            tokens_per_block=4,
            global_rank=global_rank,
            pp_size=pp_size,
            pp_rank=pp_rank,
            num_layers_global=1,
            layer_start=layer_start,
            layer_end=layer_end,
        )

    prefill_stages = [backend("prefill-0", 0, 2, 0, 0, 1), backend("prefill-1", 1, 2, 1, 1, 1)]
    peer_meta = {
        "pp_metas": [
            {"tp_metas": [stage.export_meta()], "block_ids": [1]} for stage in prefill_stages
        ]
    }

    decode = backend("decode", 2, 1, 0, 0, 1)
    decode.begin_pull_blocks(peer_meta, [1], [2]).wait()
    assert decode._agent.read_peers == ["prefill-0"]

    decode_stage_without_kv_layers = backend("decode-1", 3, 2, 1, 1, 1)
    handle = decode_stage_without_kv_layers.begin_pull_blocks(peer_meta, [1], [2])
    handle.wait()
    assert handle.poll() is True
    assert decode_stage_without_kv_layers._agent.read_peers == []


def _install_copying_nixl_agent(monkeypatch, nixl_mod):
    """Fake NIXL agent whose READ copies host memory, so pulls move real bytes."""
    import ctypes

    class CopyingAgent:
        requests = []

        def __init__(self, name, config):
            self.name = name

        def get_agent_metadata(self):
            return self.name.encode()

        def register_memory(self, tensor):
            return ("reg", tensor.data_ptr())

        def deregister_memory(self, registration):
            pass

        def add_remote_agent(self, metadata):
            return metadata.decode()

        def get_xfer_descs(self, tuples, mem_type):
            return list(tuples)

        def initialize_xfer(self, op, local_desc, remote_desc, peer_id):
            assert op == "READ" and len(local_desc) == len(remote_desc)
            CopyingAgent.requests.append((local_desc, remote_desc))
            return len(CopyingAgent.requests) - 1

        def transfer(self, xfer):
            local_desc, remote_desc = CopyingAgent.requests[xfer]
            for (dst, dst_len, _), (src, src_len, _) in zip(local_desc, remote_desc):
                assert dst_len == src_len
                ctypes.memmove(dst, src, dst_len)

        def check_xfer_state(self, xfer):
            return "DONE"

        def release_xfer_handle(self, xfer):
            pass

    monkeypatch.setattr(nixl_mod, "_HAVE_NIXL", True)
    monkeypatch.setattr(nixl_mod, "nixl_agent", CopyingAgent)
    monkeypatch.setattr(nixl_mod, "nixl_agent_config", lambda **_: object())
    return CopyingAgent


@pytest.mark.parametrize(
    "src_tp,dst_tp,num_householder",
    [(1, 1, 3), (2, 2, 3), (2, 1, 3), (1, 2, 1)],
    ids=["gdp-tp1", "gdp-tp2-matched", "gdp-tp2-to-tp1", "mamba2-tp1-to-tp2"],
)
def test_nixl_ssm_pull_is_bit_exact_with_one_request_per_peer(
    monkeypatch, src_tp, dst_tp, num_householder
):
    """SSM pulls copy each layer slot exactly, touch no other slot, and post one
    NIXL request per source peer; matched layouts use one descriptor per layer."""
    from megatron.core.inference.disaggregation.transfer_backends import nixl as nixl_mod

    agent_cls = _install_copying_nixl_agent(monkeypatch, nixl_mod)
    dims = SSMStateDims(
        nheads=4, headdim=2, d_state=3, ngroups=2, d_conv=4, num_householder=num_householder
    )
    layers, slots, src_slot, dst_slot, sentinel = 3, 5, 3, 1, -7.0

    def layout(tp, rank, global_rank):
        return SSMShardLayout(global_rank, tp, rank, 0, layers, dims)

    def shape(lay, kind):
        if kind == "conv":
            return (layers, slots, lay.conv_dim_local, dims.d_conv)
        return (layers, slots, lay.nheads_local, dims.headdim, dims.d_state)

    def backend(name, lay, kind, buffer):
        return nixl_mod.NixlTransferBackend(
            name,
            buffer,
            expected_num_blocks=slots,
            heads_per_partition=buffer.shape[2],
            head_dim=buffer[0, 0, 0].numel(),
            tokens_per_block=1,
            ssm_layout=lay,
            ssm_state_kind=kind,
        )

    # Canonical global state of one request, unique per element.
    conv_g = torch.arange(layers * layout(1, 0, 0).conv_dim_local * dims.d_conv).float()
    conv_g = conv_g.reshape(layers, -1, dims.d_conv) + 1000
    rec_g = torch.arange(layers * dims.nheads * dims.headdim * dims.d_state).float() + 50_000
    rec_g = rec_g.reshape(layers, dims.nheads, dims.headdim, dims.d_state)

    def shard(lay, kind):
        if kind == "recurrent":
            n = lay.nheads_local
            return rec_g[:, lay.tp_rank * n : (lay.tp_rank + 1) * n]
        full = layout(1, 0, 0)
        parts = []
        for band in lay.conv_bands:
            _, size, _ = lay.band(band)
            _, _, offset = full.band(band)
            lo = offset + lay.tp_rank * size
            parts.append(conv_g[:, lo : lo + size])
        return torch.cat(parts, dim=1)

    for kind in ("conv", "recurrent"):
        agent_cls.requests.clear()
        metas, keep = [], []
        for r in range(src_tp):
            lay = layout(src_tp, r, r)
            buf = torch.full(shape(lay, kind), sentinel)
            buf[:, src_slot] = shard(lay, kind)
            keep.append(buf)
            src = backend(f"prefill{r}", lay, kind, buf)
            metas.append({**src.export_meta(), "block_ids": [src_slot]})
        for r in range(dst_tp):
            lay = layout(dst_tp, r, 100 + r)
            dst_buf = torch.full(shape(lay, kind), sentinel)
            dst = backend(f"decode{r}", lay, kind, dst_buf)
            before = len(agent_cls.requests)
            dst.begin_pull_blocks({"tp_metas": metas}, [], [dst_slot]).wait()
            requests = agent_cls.requests[before:]

            expected = torch.full_like(dst_buf, sentinel)
            expected[:, dst_slot] = shard(lay, kind)
            assert torch.equal(dst_buf, expected), (kind, r)
            # One request per source peer that overlaps this rank's channels.
            assert len(requests) <= src_tp
            slot_bytes = dst_buf[0, 0].numel() * dst_buf.element_size()
            base, stride = dst_buf.data_ptr(), dst_buf.stride(0) * dst_buf.element_size()
            for local_desc, _ in requests:
                for addr, nbytes, _ in local_desc:
                    layer, offset = divmod(addr - base, stride)
                    # Every descriptor lies inside the destination slot of one layer.
                    assert 0 <= layer < layers
                    assert dst_slot * slot_bytes <= offset
                    assert offset + nbytes <= (dst_slot + 1) * slot_bytes
            if src_tp == dst_tp:
                ((local_desc, _),) = requests
                assert [n for _, n, _ in local_desc] == [slot_bytes] * layers


def _kv_backend(nixl_mod, name, buffer, tp_size, tp_rank, global_rank, **kwargs):
    """One rank's NIXL backend over a [K/V, layers, blocks, tokens, heads, dim] KV buffer."""
    _, layers, blocks, tokens, heads, head_dim = buffer.shape
    return nixl_mod.NixlTransferBackend(
        name,
        buffer,
        expected_num_blocks=blocks,
        tp_size=tp_size,
        tp_rank=tp_rank,
        num_kv_heads_global=heads * tp_size,
        heads_per_partition=heads,
        head_dim=head_dim,
        tokens_per_block=tokens,
        global_rank=global_rank,
        pp_size=1,
        pp_rank=0,
        num_layers_global=layers,
        layer_start=0,
        layer_end=layers,
        **kwargs,
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(
    "src_tp,dst_tp,staging_bytes,expect_staged",
    [(1, 2, 1 << 20, True), (2, 1, 1 << 20, True), (1, 2, 0, False), (1, 2, 64, False)],
    ids=["tp1-to-tp2", "tp2-to-tp1", "staging-off", "staging-too-small"],
)
def test_nixl_kv_head_reshard_is_bit_exact(
    monkeypatch, dtype, src_tp, dst_tp, staging_bytes, expect_staged
):
    """A pull between different KV head splits copies exactly the destination's heads of
    the mapped blocks. Staged pulls post one descriptor per layer and source block run;
    without room in staging they fall back to one descriptor per token."""
    from megatron.core.inference.disaggregation.transfer_backends import nixl as nixl_mod

    agent = _install_copying_nixl_agent(monkeypatch, nixl_mod)
    layers, blocks, tokens, head_dim, num_heads = 2, 6, 4, 3, 2
    torch.manual_seed(0)
    prefill_buffers = [
        torch.randn(2, layers, blocks, tokens, num_heads // src_tp, head_dim).to(dtype)
        for _ in range(src_tp)
    ]
    prefill = [
        _kv_backend(nixl_mod, f"prefill-{r}", buf, src_tp, r, r)
        for r, buf in enumerate(prefill_buffers)
    ]
    full_source = torch.cat(prefill_buffers, dim=4)

    src_blocks, dst_blocks = [1, 2, 4], [5, 0, 1]
    peer_meta = {
        "pp_metas": [{"tp_metas": [p.export_meta() for p in prefill], "block_ids": src_blocks}]
    }
    for r in range(dst_tp):
        buffer = torch.zeros(2, layers, blocks, tokens, num_heads // dst_tp, head_dim, dtype=dtype)
        decode = _kv_backend(
            nixl_mod,
            f"decode-{r}",
            buffer,
            dst_tp,
            r,
            src_tp + r,
            reshard_staging_bytes=staging_bytes,
        )
        agent.requests.clear()
        handle = decode.begin_pull_blocks(peer_meta, src_blocks, dst_blocks)
        handle.wait()

        heads = slice(r * num_heads // dst_tp, (r + 1) * num_heads // dst_tp)
        expected = torch.zeros_like(buffer)
        for s, d in zip(src_blocks, dst_blocks):
            expected[:, :, d] = full_source[:, :, s, :, heads]
        assert torch.equal(buffer, expected)

        # One request per K/V plane and source rank; [1, 2] and [4] are two source runs.
        descriptors = [len(local) for local, _ in agent.requests]
        per_plane = layers * (2 if expect_staged else len(src_blocks) * tokens)
        assert descriptors == [per_plane] * len(descriptors)
        assert len(descriptors) == 2 * max(1, src_tp // dst_tp)
        decode.close()


def test_nixl_kv_reshard_staging_reuses_space_from_settled_pulls(monkeypatch):
    """A staging pool that fits one pull serves a second pull once the first has settled."""
    from megatron.core.inference.disaggregation.transfer_backends import nixl as nixl_mod

    agent = _install_copying_nixl_agent(monkeypatch, nixl_mod)
    layers, blocks, tokens, head_dim = 1, 4, 2, 2
    source = torch.randn(2, layers, blocks, tokens, 2, head_dim)
    prefill = _kv_backend(nixl_mod, "prefill", source, 1, 0, 0)
    prefill_meta = prefill.export_meta()

    def peer_meta(src_block):
        return {"pp_metas": [{"tp_metas": [prefill_meta], "block_ids": [src_block]}]}

    # One K/V plane of one source block: 1 layer x 1 block x (2 tokens x 2 heads x 2 dims x 4 B).
    plane_bytes = layers * tokens * 2 * head_dim * 4
    buffer = torch.zeros(2, layers, blocks, tokens, 1, head_dim)
    decode = _kv_backend(
        nixl_mod, "decode", buffer, 2, 1, 1, reshard_staging_bytes=2 * max(plane_bytes, 256)
    )

    first = decode.begin_pull_blocks(peer_meta(0), [0], [3])
    second = decode.begin_pull_blocks(peer_meta(2), [2], [1])
    first.wait()
    second.wait()

    assert [len(local) for local, _ in agent.requests] == [layers] * 4
    assert torch.equal(buffer[:, :, 3], source[:, :, 0, :, 1:2])
    assert torch.equal(buffer[:, :, 1], source[:, :, 2, :, 1:2])
    # Copies retire their regions; the pool takes them back on its next reclaim, leaking none.
    decode._staging._reclaim(wait=True)
    assert decode._staging._free == [[0, decode._staging.capacity]]


def _staged_reshard_pair(monkeypatch, staging_bytes=1 << 20, **agent_overrides):
    """Prefill TP1 (2 heads) and decode TP2 rank 1 (head 1), so every pull is staged.

    ``agent_overrides`` replaces methods of the copying fake agent to inject faults.
    """
    from megatron.core.inference.disaggregation.transfer_backends import nixl as nixl_mod

    agent_cls = _install_copying_nixl_agent(monkeypatch, nixl_mod)
    if agent_overrides:
        agent_cls = type("FaultyAgent", (agent_cls,), agent_overrides)
        monkeypatch.setattr(nixl_mod, "nixl_agent", agent_cls)
    layers, blocks, tokens, head_dim = 1, 4, 2, 2
    source = torch.randn(2, layers, blocks, tokens, 2, head_dim)
    prefill = _kv_backend(nixl_mod, "prefill", source, 1, 0, 0)
    prefill_meta = prefill.export_meta()
    buffer = torch.zeros(2, layers, blocks, tokens, 1, head_dim)
    decode = _kv_backend(nixl_mod, "decode", buffer, 2, 1, 1, reshard_staging_bytes=staging_bytes)

    def peer_meta(*src_blocks):
        return {"pp_metas": [{"tp_metas": [prefill_meta], "block_ids": list(src_blocks)}]}

    # The fake agent's READ copies from the source's address, so the source (and the
    # backend that owns it) must outlive the pulls rather than die with this helper.
    return SimpleNamespace(
        nixl=nixl_mod,
        agent=agent_cls,
        decode=decode,
        buffer=buffer,
        peer_meta=peer_meta,
        prefill=prefill,
        source=source,
    )


class _FakeCopyEvent:
    """Stands in for the CUDA event that marks a queued staged copy done."""

    def __init__(self):
        self.synchronized = False

    def synchronize(self):
        self.synchronized = True


def _track_copy_events(monkeypatch, nixl_mod):
    """Give each copy-gated ``retire`` a fake event, so host-only tests can see who waits."""
    events = []
    real_retire = nixl_mod._ReshardStaging.retire

    def retire(self, offset, nbytes, after_copy):
        real_retire(self, offset, nbytes, after_copy)
        if not after_copy:
            return None
        events.append(_FakeCopyEvent())
        return events[-1]

    monkeypatch.setattr(nixl_mod._ReshardStaging, "retire", retire)
    return events


def _staging_is_whole(decode):
    staging = decode._staging
    staging._reclaim(wait=True)
    return staging._free == [[0, staging.capacity]]


def test_nixl_staged_scatter_failure_fails_pull_once_and_frees_staging(monkeypatch):
    """A scatter that raises fails the pull; a later poll neither reruns a scatter nor
    returns a region twice, so the pool comes back exactly whole."""
    env = _staged_reshard_pair(monkeypatch)
    run = env.nixl._StagedScatter.run
    calls = []

    def flaky_run(scatter):
        calls.append(scatter)
        if len(calls) == 2:
            # An empty head range cannot be copied into the destination's one head.
            scatter.src = scatter.src[:, :, :, :0]
        run(scatter)

    monkeypatch.setattr(env.nixl._StagedScatter, "run", flaky_run)
    handle = env.decode.begin_pull_blocks(env.peer_meta(0), [0], [3])
    assert len(handle.scatters) == 2  # one per K/V plane
    with pytest.raises(RuntimeError, match="staged scatter"):
        handle.wait()
    with pytest.raises(RuntimeError, match="staged scatter"):
        handle.poll()
    assert len(calls) == 2
    assert handle.storage_safe
    assert _staging_is_whole(env.decode)


def test_nixl_staged_scatter_failure_waits_for_copies_already_queued(monkeypatch):
    """The caller frees a failed pull's destination blocks, so the copies the earlier
    scatters queued into them must have run by the time the pull reports failure."""
    env = _staged_reshard_pair(monkeypatch)
    events = _track_copy_events(monkeypatch, env.nixl)
    run = env.nixl._StagedScatter.run
    calls = []

    def flaky_run(scatter):
        calls.append(scatter)
        if len(calls) == 2:
            scatter.src = scatter.src[:, :, :, :0]
        run(scatter)

    monkeypatch.setattr(env.nixl._StagedScatter, "run", flaky_run)
    handle = env.decode.begin_pull_blocks(env.peer_meta(0), [0], [3])
    with pytest.raises(RuntimeError, match="staged scatter"):
        handle.poll()
    assert len(events) == 2  # the scatter that ran, and the one that raised
    assert all(event.synchronized for event in events)
    assert handle.storage_safe


def test_nixl_staged_pull_wait_runs_copies_but_poll_does_not_block(monkeypatch):
    """A settled pull's copies are stream-ordered, and ``storage_safe`` doubles as the
    source-free signal, so ``poll`` must not wait for them. ``wait`` is what the cancel
    path calls before freeing the destination, so it does."""
    env = _staged_reshard_pair(monkeypatch)
    events = _track_copy_events(monkeypatch, env.nixl)
    handle = env.decode.begin_pull_blocks(env.peer_meta(0), [0], [3])
    assert handle.poll() is True
    assert handle.storage_safe
    assert len(events) == 2  # one copy per K/V plane
    assert not any(event.synchronized for event in events)
    handle.wait()
    assert all(event.synchronized for event in events)
    assert handle.copy_events == []


def test_nixl_staged_pull_with_failed_transfer_leaves_cache_untouched(monkeypatch):
    """A transfer that reports ERR discards its staged rows instead of copying them."""
    env = _staged_reshard_pair(monkeypatch, check_xfer_state=lambda self, xfer: "ERR")
    handle = env.decode.begin_pull_blocks(env.peer_meta(0, 2), [0, 2], [3, 1])
    with pytest.raises(RuntimeError, match="NIXL transfer failed"):
        handle.wait()
    assert torch.count_nonzero(env.buffer) == 0
    assert _staging_is_whole(env.decode)


def test_nixl_staged_pull_start_failure_frees_staging_once_transfer_settles(monkeypatch):
    """When posting a READ fails, the transport may still write the staged region, so it
    stays reserved until the cleanup handle proves the transfer settled."""

    def failing_transfer(self, xfer):
        raise RuntimeError("post failed")

    env = _staged_reshard_pair(monkeypatch, transfer=failing_transfer)
    with pytest.raises(base.TransferStartError) as info:
        env.decode.begin_pull_blocks(env.peer_meta(0), [0], [3])
    exc = info.value
    assert not exc.storage_safe
    assert not _staging_is_whole(env.decode)
    for cleanup in exc.cleanup_handles:
        cleanup.wait()
    assert exc.storage_safe
    assert _staging_is_whole(env.decode)
    assert torch.count_nonzero(env.buffer) == 0


def test_nixl_staged_pull_frees_staging_when_peer_registration_fails(monkeypatch):
    """A failure between reserving staging and posting the READ returns the region."""

    def failing_add_remote_agent(self, metadata):
        raise RuntimeError("bad peer metadata")

    env = _staged_reshard_pair(monkeypatch, add_remote_agent=failing_add_remote_agent)
    with pytest.raises(RuntimeError, match="bad peer metadata"):
        env.decode.begin_pull_blocks(env.peer_meta(0), [0], [3])
    assert _staging_is_whole(env.decode)


def test_nixl_staging_prunes_settled_pulls_behind_a_stuck_one(monkeypatch):
    """A pull stuck in flight must not keep every later settled pull tracked."""
    stuck_xfers = {0, 1}  # the first pull's K and V transfers
    env = _staged_reshard_pair(
        monkeypatch, check_xfer_state=lambda self, xfer: "PROC" if xfer in stuck_xfers else "DONE"
    )
    stuck = env.decode.begin_pull_blocks(env.peer_meta(0), [0], [0])
    for _ in range(5):
        env.decode.begin_pull_blocks(env.peer_meta(1), [1], [1]).wait()
    assert not stuck.poll()
    assert env.decode._staging._pulls[0] is stuck
    assert len(env.decode._staging._pulls) == 2


def test_nixl_staged_reshard_rejects_out_of_range_heads(monkeypatch):
    """A head range past the peer's heads is an error, not a silently clamped copy."""
    env = _staged_reshard_pair(monkeypatch)
    meta = env.peer_meta(0)["pp_metas"][0]["tp_metas"][0]
    with pytest.raises(ValueError, match="out of bounds"):
        env.decode._begin_staged_reshard(meta, [0], [0], 0, 0, 1, 1, 0, 2)
    assert env.decode._staging is None


def test_reshard_staging_coalesces_regions_returned_out_of_order():
    """Returned regions merge with both neighbours whatever order they come back in."""
    from megatron.core.inference.disaggregation.transfer_backends import nixl as nixl_mod

    agent = SimpleNamespace(register_memory=lambda tensor: "reg")
    staging = nixl_mod._ReshardStaging(agent, torch.device("cpu"), 4 * 256)
    offsets = [staging.allocate(200) for _ in range(4)]
    assert offsets == [0, 256, 512, 768]
    assert staging.allocate(1) is None
    for i, expected_free in [
        (2, [[512, 256]]),
        (0, [[0, 256], [512, 256]]),
        (3, [[0, 256], [512, 512]]),
        (1, [[0, 1024]]),
    ]:
        staging.retire(offsets[i], 200, after_copy=False)
        staging._reclaim(wait=False)
        assert staging._free == expected_free
