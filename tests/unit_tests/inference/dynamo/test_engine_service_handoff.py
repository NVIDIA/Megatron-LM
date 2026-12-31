# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""The Dynamo engine service hands off KV state through the same NIXL path as native
disaggregation: the shared handoff setup, the NIXL transfer backend, NixlTransfers
settling, and the FABRIC transfer-buffer pool.

These tests import only the engine service and the Dynamo engine class, which do not
depend on the ``dynamo`` package, so they run without it.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from megatron.core.extensions import nixl_transfers
from megatron.core.inference.config import KVCacheManagementMode
from megatron.core.inference.disaggregation import transfer_memory
from megatron.core.inference.disaggregation.inference_state_handoff import (
    InferenceStateHandoffMixin,
)
from megatron.core.inference.disaggregation.transfer_backends import nixl as nixl_mod
from megatron.inference.integrations.dynamo import engine_service
from megatron.inference.integrations.dynamo.dynamic_engine import DynamoDynamicInferenceEngine


class _StopServing(Exception):
    pass


class _FakeNixlAgent:
    """NIXL agent stub: every READ settles on its second check."""

    def __init__(self, name, config):
        self.name = name
        self.config = config
        self.registered = []
        self.posted = []
        self.checks = {}
        self.released = []

    def get_agent_metadata(self):
        return b"local"

    def register_memory(self, tensor):
        self.registered.append(tensor)
        return ("reg", tuple(tensor.shape))

    def add_remote_agent(self, metadata):
        assert metadata == b"remote"
        return "peer"

    def get_xfer_descs(self, tuples, mem_type):
        assert mem_type == "VRAM"
        return tuple(tuples)

    def initialize_xfer(self, op, local_desc, remote_desc, peer_id):
        assert (op, peer_id) == ("READ", "peer")
        return len(self.posted)

    def transfer(self, xfer):
        self.posted.append(xfer)
        return "PROC"

    def check_xfer_state(self, xfer):
        assert xfer not in self.released, "a released transfer was checked again"
        self.checks[xfer] = self.checks.get(xfer, 0) + 1
        return "DONE" if self.checks[xfer] >= 2 else "PROC"

    def release_xfer_handle(self, xfer):
        self.released.append(xfer)


def _dynamo_engine():
    """A Dynamo engine with a dense, unpipelined NIXL context (CPU buffers, no model)."""
    engine = object.__new__(DynamoDynamicInferenceEngine)
    engine._initialize_disaggregation_state()
    engine.context = SimpleNamespace(
        config=SimpleNamespace(
            kv_transport_backend="nixl",
            kv_reshard_staging_bytes=1 << 30,
            cuda_graph_all_prefills=False,
        ),
        kv_cache_management_mode=KVCacheManagementMode.PERSIST,
        moe_enable_routing_replay=False,
        cache_dsa_indexer_keys=False,
        kv_block_allocator=SimpleNamespace(
            enable_prefix_caching=True, enable_handoff_pinning=False, pool_size=3
        ),
        # [K/V, layers, blocks, tokens, heads, head dim]
        memory_buffer=torch.zeros(2, 1, 3, 4, 1, 2),
        is_hybrid_model=False,
        num_attention_layers=1,
        num_mamba_layers=0,
        num_attention_heads_per_partition=1,
        hidden_size_per_attention_head=2,
        block_size_tokens=4,
    )
    model_config = SimpleNamespace(num_query_groups=1, num_attention_heads=1)
    engine.controller = SimpleNamespace(
        inference_wrapped_model=SimpleNamespace(model=SimpleNamespace(config=model_config))
    )
    engine.pg_collection = SimpleNamespace(tp="tp", pp="pp", mp=None, dp="dp", expt_dp="dp")
    engine.cuda_graph_all_prefills = True
    engine.set_progress_callback = lambda callback: None

    async def stop_listening(**kwargs):
        raise _StopServing

    engine.start_listening_to_data_parallel_coordinator = stop_listening
    return engine


def test_dynamo_engine_inherits_the_native_handoff_setup():
    """Dynamo adds only scheduling telemetry; transfer setup and import are the shared ones."""
    assert issubclass(DynamoDynamicInferenceEngine, InferenceStateHandoffMixin)
    for name in ("setup_kv_transfer", "add_request_with_kv_handoff"):
        assert getattr(DynamoDynamicInferenceEngine, name) is getattr(
            InferenceStateHandoffMixin, name
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("role", ["prefill", "decode"])
async def test_engine_service_handoff_uses_nixl_backend_and_transfers(monkeypatch, role):
    """The engine service builds the NIXL backend through the shared setup, and a pull
    through it is settled and released by NixlTransfers."""
    monkeypatch.setattr(nixl_mod, "_HAVE_NIXL", True)
    monkeypatch.setattr(nixl_mod, "nixl_agent", _FakeNixlAgent)
    monkeypatch.setattr(nixl_mod, "nixl_agent_config", lambda **kwargs: kwargs)
    monkeypatch.setattr(
        nixl_transfers, "loaded_ucx_versions", lambda: [("/lib/libucp.so.0", (1, 23, 0))]
    )
    engine = _dynamo_engine()
    args = SimpleNamespace(
        role=role,
        disagg_kv_transport_backend="nixl",
        expert_model_parallel_size=1,
        dynamo_parent_event_address="ipc://unused",
        coordinator_port=0,
    )

    def build_engine(*, engine_class, disaggregation_role):
        assert engine_class is DynamoDynamicInferenceEngine
        assert disaggregation_role == role
        return engine

    handoff_module = "megatron.core.inference.disaggregation.inference_state_handoff"
    monkeypatch.setattr(engine_service, "get_args", lambda: args)
    monkeypatch.setattr(engine_service, "get_dynamic_inference_engine", build_engine)
    monkeypatch.setattr(engine_service, "get_pg_size", lambda group: 1)
    monkeypatch.setattr(engine_service, "EngineEventReporter", mock.MagicMock())
    with (
        mock.patch(f"{handoff_module}.get_pg_size", return_value=1),
        mock.patch(f"{handoff_module}.get_pg_rank", return_value=0),
        pytest.raises(_StopServing),
    ):
        await engine_service._serve()

    backend = engine._kv_transfer_agent
    assert isinstance(backend, nixl_mod.NixlTransferBackend)
    assert engine._require_handoff_claim is True
    assert backend._agent.config == {"enable_prog_thread": True}
    assert backend._agent.registered == [engine.context.memory_buffer]
    assert engine.context.kv_block_allocator.enable_handoff_pinning == (role == "prefill")

    peer_meta = dict(backend.export_meta(), agent_name="peer", agent_metadata_b64="cmVtb3Rl")
    handle = backend.begin_pull_blocks(peer_meta, [0, 1, 2], [2, 0, 1])
    assert isinstance(handle, nixl_transfers.NixlTransfers)
    handle.wait(poll_interval_s=0)
    agent = backend._agent
    assert agent.posted and sorted(agent.released) == sorted(agent.posted)


@pytest.mark.parametrize("fabric_memory", [None, True, False])
@pytest.mark.parametrize("role", ["prefill", "decode"])
def test_dynamo_roles_allocate_transfer_buffers_in_the_fabric_pool(
    monkeypatch, role, fabric_memory
):
    """The Dynamo service passes its role into the inference config, so its NIXL transfer
    buffers come from the same FABRIC pool (kv_transfer_fabric_memory) as native workers."""
    calls = []

    def create_fabric_mem_pool(*, required):
        calls.append(required)
        return None if required is False else "fabric-pool"

    monkeypatch.setattr(
        transfer_memory.fabric_memory, "create_fabric_mem_pool", create_fabric_mem_pool
    )

    pool = transfer_memory.create_transfer_mem_pool(fabric_memory, role, "nixl")

    assert calls == [fabric_memory]
    assert pool == (None if fabric_memory is False else "fabric-pool")
    # An aggregated Dynamo worker has no role and keeps the default allocator.
    assert transfer_memory.create_transfer_mem_pool(fabric_memory, None, "nixl") is None
