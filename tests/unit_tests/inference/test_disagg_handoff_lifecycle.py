# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Cache ownership and capacity tests for disaggregated state handoff."""

import asyncio
import base64
from collections import deque
from functools import partial
from types import SimpleNamespace
from unittest import mock

import msgpack
import numpy as np
import pytest
import torch
import torch.distributed as dist
import zmq

from megatron.core import parallel_state
from megatron.core.inference.config import KVCacheManagementMode, PrefixCachingEvictionPolicy
from megatron.core.inference.contexts.dynamic_context import DynamicInferenceContext
from megatron.core.inference.contexts.kv_block_allocator import KVBlockAllocator
from megatron.core.inference.contexts.prefix_cache_block_state import PrefixCacheBlockState
from megatron.core.inference.contexts.prefix_cache_registry import PrefixCacheRegistry
from megatron.core.inference.disaggregation.decode_admission import (
    additional_decode_blocks,
    admit_prefilled_decode,
    can_admit_prefilled_decode,
)
from megatron.core.inference.disaggregation.engine import (
    DisaggDynamicInferenceEngine,
    StateHandoffDynamicInferenceEngine,
)
from megatron.core.inference.disaggregation.handoff_completion_tracker import (
    HandoffCompletionTracker,
)
from megatron.core.inference.disaggregation.inference_state_handoff import (
    InferenceStateHandoffMixin,
)
from megatron.core.inference.disaggregation.kv_reshard import KVShardLayout, plan_kv_reshard
from megatron.core.inference.disaggregation.pending_handoff_imports import (
    DeferredKvHandoff,
    PendingKvImport,
    PendingSSMImport,
)
from megatron.core.inference.disaggregation.transfer_backends.base import (
    TransferStartError,
    compute_buffer_geometry,
    export_geometry_meta,
)
from megatron.core.inference.engines.dynamic_engine import (
    DynamicInferenceEngine,
    EngineState,
    RequestEntry,
)
from megatron.core.inference.inference_request import (
    DynamicInferenceRequest,
    DynamicInferenceRequestRecord,
    FinishedRequestRecord,
    RequestPayloadStageResult,
    Status,
    compute_block_hashes_batched,
)
from megatron.core.inference.sampling_params import SamplingParams
from tests.unit_tests.test_utilities import Utils


class _PendingHandle:
    storage_safe = False

    def poll(self):
        return False

    def wait(self):
        return None


class _TransferAgent:
    def __init__(self):
        self.calls = []
        self.is_push = False

    def begin_pull_blocks(self, peer_meta, src_block_ids, dst_block_ids):
        self.calls.append((peer_meta, list(src_block_ids), list(dst_block_ids)))
        return _PendingHandle()

    def prepare_pull_blocks(self, peer_meta, src_block_ids, dst_block_ids):
        self.calls.append((peer_meta, list(src_block_ids), list(dst_block_ids)))
        return (peer_meta, list(src_block_ids), list(dst_block_ids))

    def start_prepared(self, _plans):
        return _PendingHandle()


class _KvAllocator:
    """Fake of the KV allocator's handoff surface over the extracted state objects."""

    enable_prefix_caching = True

    def __init__(self, registry):
        self.next_block = 10
        self.capacity_available = True
        self.releases = []
        self.registered_parent_hashes = []
        # Production reads ref counts through `pc_state` and cached hashes through the
        # context's shared registry; keep the fake's views on those same objects.
        self.pc_state = SimpleNamespace(block_ref_counts=torch.zeros(256, dtype=torch.int32))
        self.registry = registry
        self.block_generation = torch.zeros(256, dtype=torch.int64)

    def is_memory_available(self, _count, potential_matched_count=0):
        assert potential_matched_count >= 0
        return self.capacity_available

    def allocate_memory_blocks(self, count):
        blocks = torch.arange(self.next_block, self.next_block + count, dtype=torch.int32)
        self.next_block += count
        self.pc_state.block_ref_counts[blocks] = 1
        return blocks

    def release_memory_blocks(self, blocks):
        assert torch.all(self.pc_state.block_ref_counts[blocks] > 0)
        self.pc_state.block_ref_counts[blocks] -= 1
        self.releases.append(blocks.tolist())

    def retain_memory_blocks(self, block_ids):
        if block_ids:
            self.pc_state.block_ref_counts[torch.tensor(block_ids, dtype=torch.int64)] += 1

    def register_kv_block_hashes(self, block_ids, block_hashes, parent_hashes=None):
        self.registry.kv_hash_to_block_id.update(zip(block_hashes, block_ids))
        self.registered_parent_hashes.extend(parent_hashes or [])
        return list(block_ids)

    def update_timestamps(self, block_ids):
        return None


class _MambaMetadata:
    def __init__(self, available):
        self.mamba_state_free_slot_count = available
        self.next_slot = 20
        self.freed = []

    def allocate_slot(self):
        if self.mamba_state_free_slot_count == 0:
            return None
        slot = self.next_slot
        self.next_slot += 1
        self.mamba_state_free_slot_count -= 1
        return slot

    def free_slot(self, slot):
        self.freed.append(slot)
        self.mamba_state_free_slot_count += 1


class _SchedulerHarness:
    def schedule_waiting_requests(self):
        if not self.waiting_request_ids:
            return
        request_id = self.waiting_request_ids[0]
        block_ids = torch.tensor(self.blocks_to_bind[request_id], dtype=torch.int32)
        self.context.kv_block_allocator.pc_state.block_ref_counts[block_ids] += 1
        if request_id in self.partial_admissions:
            self.get_request(request_id).finished_chunk_token_count += 4
        else:
            self.waiting_request_ids.popleft()


class _HandoffHarness(InferenceStateHandoffMixin, _SchedulerHarness):
    def __init__(self, loop, *, hybrid=False, available=0, extra_eos_token_id_set=()):
        self._loop = loop
        # Ids a model declares beyond the request's own termination_id, e.g. nanov3p5's
        # generation_config `[2, 11]`. Empty is the single-eos case.
        self._extra_eos_token_id_set = frozenset(extra_eos_token_id_set)
        self._initialize_disaggregation_state()
        registry = PrefixCacheRegistry()
        self.context = SimpleNamespace(
            block_size_tokens=4,
            num_speculative_tokens=0,
            num_prefill_requests=0,
            chunked_prefill_request_id=-1,
            total_request_count=0,
            max_requests=8,
            active_token_count=0,
            max_tokens=8,
            is_hybrid_model=hybrid,
            kv_block_allocator=_KvAllocator(registry),
            prefix_cache_registry=registry,
            mamba_slot_allocator=None,
            mamba_metadata=_MambaMetadata(available) if hybrid else None,
            memory_buffer=torch.full((2, 1, 256, 4, 1, 1), 7.0),
            cache_mla_latent=False,
            _pending_kv_pages=[],
            _kv_page_ids_cpu=torch.empty(256, dtype=torch.int64),
            _kv_page_ids_gpu=torch.empty(256, dtype=torch.int64),
        )
        for method in ("_queue_kv_page_zeroing", "_zero_pending_kv_pages"):
            setattr(
                self.context,
                method,
                partial(getattr(DynamicInferenceContext, method), self.context),
            )
        self._kv_transfer_agent = _TransferAgent()
        if hybrid:
            self._ssm_transfer_agents = {"conv": _TransferAgent(), "recurrent": _TransferAgent()}
        self.pg_collection = SimpleNamespace(tp=None, pp=None, mp=None)
        self.waiting_request_ids = deque()
        self.requests = {}
        self.blocks_to_bind = {}
        self.precomputed_hashes = {}
        self.partial_admissions = set()
        self.track_generated_token_events = False
        self.use_coordinator = False
        self.is_mp_coordinator = False
        self._generation_epoch = None

    async def _notify_cond_for_new_request(self):
        return None

    def _notify_request_error(self, request_id, error, *, source_safe=False):
        return None

    def _notify_request_aborted(self, request_id, *, source_safe):
        return None

    def add_request(
        self,
        request_id,
        prompt,
        sampling_params,
        precomputed_block_hashes=None,
        offload_params=None,
    ):
        request = DynamicInferenceRequest(
            request_id=request_id,
            prompt_tokens=torch.tensor(prompt),
            sampling_params=sampling_params,
            precomputed_block_hashes=precomputed_block_hashes or [],
            offload_params=offload_params,
        )
        request.add_event_add_engine()
        self.requests[request_id] = request
        self.precomputed_hashes[request_id] = precomputed_block_hashes
        self.waiting_request_ids.append(request_id)
        return self._loop.create_future()

    def get_request(self, request_id):
        return self.requests[request_id]

    _accept_prefilled_token = DynamicInferenceEngine._accept_prefilled_token
    _complete_without_forward = DynamicInferenceEngine._complete_without_forward

    def _terminating_token_ids(self, request):
        termination_id = request.sampling_params.termination_id
        explicit = frozenset(request.sampling_params.stop_token_ids or ())
        if termination_id is None or termination_id < 0:
            return explicit
        return self._extra_eos_token_id_set | {termination_id} | explicit

    def _check_stop_words_for_request_post_append(self, request):
        for stop_word_ids in request.stop_word_ids or []:
            if request.generated_tokens[-len(stop_word_ids) :] == stop_word_ids:
                if not request.sampling_params.detokenize_stop_sequence:
                    request.generated_tokens = request.generated_tokens[: -len(stop_word_ids)]
                return True, 0, 0
        return False, 0, 0


def _meta(request_id):
    return {
        "request_id": request_id,
        "resume_tokens": [99],
        "ssm": {"conv": {"request_id": request_id}, "recurrent": {"request_id": request_id}},
    }


def _drain_loop(loop):
    loop.run_until_complete(asyncio.sleep(0))


def _pending_import(engine, request_id, block_id, block_hash):
    return PendingKvImport(
        request_id=request_id,
        prompt=[1, 2, 3, 4],
        sampling_params=SamplingParams(num_tokens_to_generate=2),
        local_blocks=[block_id],
        hashes=[block_hash],
        cached_prefix_block_count=0,
        handle=None,
        future=engine._loop.create_future(),
        resume_tokens=[99],
    )


def _completion_tracker(world_size=2):
    tracker = object.__new__(HandoffCompletionTracker)
    tracker.rank = 0
    tracker.world_size = world_size
    tracker.is_coordinator = True
    tracker._reports = {}
    tracker._failure_notified = set()
    tracker._socket = None
    return tracker


@pytest.fixture
def handoff_loop():
    loop = asyncio.new_event_loop()
    yield loop
    loop.close()


def test_prefilled_decode_admission_uses_exact_ssm_state_without_prompt_tokens():
    metadata_types = DynamicInferenceRequest.get_metadata_types()
    context = SimpleNamespace(
        block_size_tokens=4,
        num_speculative_tokens=2,
        num_prefill_requests=0,
        chunked_prefill_request_id=-1,
        total_request_count=0,
        max_requests=2,
        active_token_count=0,
        max_tokens=8,
        is_hybrid_model=True,
        request_metadata_types=metadata_types,
        request_metadata={label: torch.empty(2, dtype=dtype) for label, dtype in metadata_types},
        request_to_kv_block_ids=torch.full((2, 4), -1, dtype=torch.int32),
        request_ids=torch.full((2,), -1, dtype=torch.int64),
        request_kv_length_offsets=torch.zeros(2, dtype=torch.int32),
        request_query_lengths=torch.zeros(2, dtype=torch.int32),
        request_output_lengths=torch.zeros(2, dtype=torch.int32),
        request_in_prefill_status_tensor=torch.ones(2, dtype=torch.int32),
        request_kv_block_counts=torch.zeros(2, dtype=torch.int32),
        mtp_metadata=SimpleNamespace(reset_request_rows=mock.Mock()),
        request_last_kv_block_id=torch.full((2,), -1, dtype=torch.int32),
        request_last_kv_block_offset=torch.zeros(2, dtype=torch.int32),
        token_to_input_ids=torch.zeros(8, dtype=torch.int64),
        token_to_pos_ids=torch.zeros(8, dtype=torch.int64),
        token_to_request_idx=torch.zeros(8, dtype=torch.int32),
        token_to_position_in_request=torch.zeros(8, dtype=torch.int64),
        token_to_local_position_within_kv_block=torch.zeros(8, dtype=torch.int32),
        token_to_block_idx=torch.full((8,), -1, dtype=torch.int32),
    )
    context.mamba_metadata = SimpleNamespace(
        request_to_mamba_state_idx=torch.full((2,), -1, dtype=torch.int32)
    )
    request = DynamicInferenceRequest(
        request_id=7,
        prompt_tokens=torch.arange(3),
        sampling_params=SamplingParams(num_tokens_to_generate=8, termination_id=99),
    )

    context.chunked_prefill_request_id = 9
    assert not can_admit_prefilled_decode(context, 3)
    context.chunked_prefill_request_id = -1
    assert additional_decode_blocks(3, 3, 4) == 1
    admit_prefilled_decode(context, request, [10], [11], [40, 41, 42], 10)

    assert context.total_request_count == 1
    assert context.num_prefill_requests == 0
    assert context.active_token_count == 3
    assert context.request_kv_length_offsets[0].item() == 3
    assert context.request_query_lengths[0].item() == 3
    assert context.request_to_kv_block_ids[0, :2].tolist() == [10, 11]
    assert context.token_to_input_ids[:3].tolist() == [40, 41, 42]
    assert context.token_to_pos_ids[:3].tolist() == [3, 4, 5]
    assert context.token_to_block_idx[:3].tolist() == [10, 11, 11]
    assert context.mamba_metadata.request_to_mamba_state_idx[0].item() == 10
    assert request.remaining_prompt_length == 0
    context.mtp_metadata.reset_request_rows.assert_called_once_with(0)


def test_completed_exact_ssm_handoff_enters_decode_without_waiting_queue(handoff_loop):
    engine = _HandoffHarness(handoff_loop, hybrid=True)
    engine.context.num_speculative_tokens = 0
    engine.use_coordinator = False
    engine.is_mp_coordinator = False
    request_future = handoff_loop.create_future()
    request = DynamicInferenceRequest(
        request_id=7,
        prompt_tokens=torch.arange(4),
        sampling_params=SamplingParams(num_tokens_to_generate=3, termination_id=99),
    )
    request.add_event_add_engine()

    def add_request(
        request_id, prompt, sampling_params, precomputed_block_hashes=None, offload_params=None
    ):
        assert request_id == request.request_id
        engine.requests[request_id] = request
        engine.waiting_request_ids.append(request_id)
        return request_future

    engine.add_request = add_request
    pending = PendingKvImport(
        request_id=7,
        prompt=[0, 1, 2, 3],
        sampling_params=request.sampling_params,
        local_blocks=[10],
        continuation_blocks=[11],
        hashes=[101],
        cached_prefix_block_count=0,
        handle=None,
        future=handoff_loop.create_future(),
        ssm=PendingSSMImport(handles=[], live_slot=20),
        resume_tokens=[55],
    )

    admission = (
        "megatron.core.inference.disaggregation.inference_state_handoff.admit_prefilled_decode"
    )
    with mock.patch(admission) as admit:
        engine._finalize_kv_handoff_import(pending)

    assert request.generated_tokens == [55]
    assert request.num_cached_tokens == 4
    assert list(engine.waiting_request_ids) == []
    assert pending.local_blocks == []
    assert pending.continuation_blocks == []
    admit.assert_called_once_with(engine.context, request, [10], [11], [55], ssm_state_idx=20)
    assert pending.ssm is None


@pytest.mark.parametrize(
    "engine_cls", [DisaggDynamicInferenceEngine, StateHandoffDynamicInferenceEngine]
)
@pytest.mark.parametrize("role", ["prefill", "decode"])
def test_setup_applies_role_specific_pinning_and_graph_gating(engine_cls, role):
    class _Backend:
        names = []

        def __init__(self, **kwargs):
            self.names.append(kwargs["agent_name"])

        def export_meta(self):
            return {"transport": "test"}

    engine = object.__new__(engine_cls)
    engine._initialize_disaggregation_state()
    engine.cuda_graph_all_prefills = True
    allocator = SimpleNamespace(
        enable_prefix_caching=True, enable_handoff_pinning=False, pool_size=8
    )
    engine.context = SimpleNamespace(
        config=SimpleNamespace(kv_transport_backend="nccl", cuda_graph_all_prefills=True),
        use_cuda_graphs_for_non_decode_steps=True,
        cuda_graph_batch_dimensions_list=[object()],
        kv_cache_management_mode=KVCacheManagementMode.PERSIST,
        moe_enable_routing_replay=False,
        cache_dsa_indexer_keys=False,
        kv_block_allocator=allocator,
        memory_buffer=torch.empty(2, 1, 8, 4, 1, 1),
        is_hybrid_model=False,
        num_attention_layers=1,
        num_attention_heads_per_partition=1,
        hidden_size_per_attention_head=1,
        block_size_tokens=4,
        num_mamba_layers=0,
    )
    model_config = SimpleNamespace(num_query_groups=1, num_attention_heads=1)
    engine.controller = SimpleNamespace(
        inference_wrapped_model=SimpleNamespace(model=SimpleNamespace(config=model_config))
    )
    engine.pg_collection = SimpleNamespace(tp=None, pp=None, mp=None)

    backend_factory = (
        "megatron.core.inference.disaggregation.inference_state_handoff."
        "construct_kv_transfer_backend_class"
    )
    pg_size = "megatron.core.inference.disaggregation.inference_state_handoff.get_pg_size"
    pg_rank = "megatron.core.inference.disaggregation.inference_state_handoff.get_pg_rank"
    with (
        mock.patch(backend_factory, return_value=_Backend) as backend_factory_mock,
        mock.patch(pg_size, return_value=1),
        mock.patch(pg_rank, return_value=0),
    ):
        engine.setup_kv_transfer(role)
        assert allocator.enable_handoff_pinning == (role == "prefill")
        assert engine.cuda_graph_all_prefills == (role == "prefill")
        assert engine._cg_admission_gating_active() == (role == "prefill")
        assert engine.context.config.cuda_graph_all_prefills
        assert engine.context.use_cuda_graphs_for_non_decode_steps
        assert len(engine.context.cuda_graph_batch_dimensions_list) == 1
        engine.setup_kv_transfer(role)

    backend_factory_mock.assert_called_with("nccl")
    assert _Backend.names[-2] != _Backend.names[-1]


# Two heads with headdim 4, d_state 5 and one group. Mamba2 stores recurrent state as
# [heads, headdim, d_state] and conv channels [x | B | C]; Gated DeltaProduct stores
# [heads, d_state, headdim] and packs H value and H key bands plus the query band.
@pytest.mark.parametrize(
    "gdp_num_householder, recurrent_shape, conv_width, planner_householder",
    [(0, (2, 4, 5), 18, 1), (1, (2, 5, 4), 18, 1), (3, (2, 5, 4), 44, 3)],
    ids=["mamba2", "gdp-h1", "gdp-h3"],
)
def test_handoff_roles_use_live_ssm_buffers_and_decode_rejects_durable_cache(
    gdp_num_householder, recurrent_shape, conv_width, planner_householder
):
    class _Backend:
        instances = []

        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.instances.append(self)

        def export_meta(self):
            return {"transport": "test"}

        def new_registered_buffer(self, **kwargs):
            return type(self)(**kwargs)

    engine = object.__new__(InferenceStateHandoffMixin)
    engine._initialize_disaggregation_state()
    engine.context = SimpleNamespace(
        config=SimpleNamespace(kv_transport_backend="nixl", cuda_graph_all_prefills=False),
        kv_cache_management_mode=KVCacheManagementMode.PERSIST,
        moe_enable_routing_replay=False,
        cache_dsa_indexer_keys=False,
        kv_block_allocator=SimpleNamespace(
            enable_prefix_caching=True, enable_handoff_pinning=False, pool_size=8
        ),
        memory_buffer=torch.empty(2, 1, 8, 4, 1, 1),
        is_hybrid_model=True,
        num_attention_layers=1,
        num_mamba_layers=1,
        num_attention_heads_per_partition=1,
        hidden_size_per_attention_head=1,
        block_size_tokens=4,
        mamba_slot_allocator=object(),
        gdp_num_householder=gdp_num_householder,
    )
    model_config = SimpleNamespace(
        num_query_groups=1, num_attention_heads=1, mamba_num_heads=2, mamba_num_groups=1
    )

    def assert_ssm_layouts():
        # Assert the dimensions explicitly: for H = 1 the conv width alone cannot tell a
        # swapped headdim/d_state apart.
        for backend in _Backend.instances[1:]:
            dims = backend.kwargs["ssm_layout"].dims
            assert (dims.nheads, dims.headdim, dims.d_state) == (2, 4, 5)
            assert dims.num_householder == planner_householder
            assert backend.kwargs["ssm_layout"].conv_dim_local == conv_width

    engine.controller = SimpleNamespace(
        inference_wrapped_model=SimpleNamespace(model=SimpleNamespace(config=model_config))
    )
    engine.pg_collection = SimpleNamespace(tp=None, pp=None, mp=None)

    backend_factory = (
        "megatron.core.inference.disaggregation.inference_state_handoff."
        "construct_kv_transfer_backend_class"
    )
    pg_size = "megatron.core.inference.disaggregation.inference_state_handoff.get_pg_size"
    pg_rank = "megatron.core.inference.disaggregation.inference_state_handoff.get_pg_rank"
    with (
        mock.patch(backend_factory, return_value=_Backend),
        mock.patch(pg_size, return_value=1),
        mock.patch(pg_rank, return_value=0),
    ):
        with pytest.raises(RuntimeError, match="directly into live SSM state"):
            engine.setup_kv_transfer("decode")

        _Backend.instances.clear()
        engine.context.mamba_slot_allocator = None
        engine.context.max_requests = 8
        engine.context.mamba_conv_states = torch.empty(1, 9, conv_width, 3)
        engine.context.mamba_ssm_states = torch.empty(1, 9, *recurrent_shape)
        engine.setup_kv_transfer("decode")

    assert _Backend.instances[1].kwargs["memory_buffer"] is engine.context.mamba_conv_states
    assert _Backend.instances[2].kwargs["memory_buffer"] is engine.context.mamba_ssm_states
    assert [backend.kwargs["expected_num_blocks"] for backend in _Backend.instances[1:]] == [9, 9]
    assert_ssm_layouts()

    _Backend.instances.clear()
    engine.context.mamba_slot_allocator = object()
    with (
        mock.patch(backend_factory, return_value=_Backend),
        mock.patch(pg_size, return_value=1),
        mock.patch(pg_rank, return_value=0),
    ):
        engine.setup_kv_transfer("prefill")

    assert _Backend.instances[1].kwargs["memory_buffer"] is engine.context.mamba_conv_states
    assert _Backend.instances[2].kwargs["memory_buffer"] is engine.context.mamba_ssm_states
    assert [backend.kwargs["expected_num_blocks"] for backend in _Backend.instances[1:]] == [9, 9]
    assert_ssm_layouts()


def test_setup_exports_nixl_metadata_covering_every_registered_buffer(monkeypatch):
    """The KV, DSA index-key and SSM buffers share one NIXL agent. A peer loads that agent
    once, from whichever descriptor it reads first, so every descriptor must carry the
    agent metadata of all four registrations."""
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

    engine = object.__new__(InferenceStateHandoffMixin)
    engine._initialize_disaggregation_state()
    engine.context = SimpleNamespace(
        config=SimpleNamespace(kv_transport_backend="nixl", cuda_graph_all_prefills=False),
        kv_cache_management_mode=KVCacheManagementMode.PERSIST,
        moe_enable_routing_replay=False,
        cache_dsa_indexer_keys=True,
        # [L, blocks, tokens, index-key dim]
        dsa_memory_buffer=torch.zeros(1, 8, 4, 3),
        num_speculative_tokens=0,
        kv_block_allocator=SimpleNamespace(
            enable_prefix_caching=True, enable_handoff_pinning=False, pool_size=8
        ),
        memory_buffer=torch.zeros(2, 1, 8, 4, 1, 1),
        is_hybrid_model=True,
        num_attention_layers=1,
        num_mamba_layers=1,
        num_attention_heads_per_partition=1,
        hidden_size_per_attention_head=1,
        block_size_tokens=4,
        max_requests=8,
        mamba_slot_allocator=object(),
        mamba_conv_states=torch.zeros(1, 9, 18, 3),
        mamba_ssm_states=torch.zeros(1, 9, 2, 4, 5),
    )
    model_config = SimpleNamespace(
        num_query_groups=1, num_attention_heads=1, mamba_num_heads=2, mamba_num_groups=1
    )
    engine.controller = SimpleNamespace(
        inference_wrapped_model=SimpleNamespace(model=SimpleNamespace(config=model_config))
    )
    engine.pg_collection = SimpleNamespace(tp=None, pp=None, mp=None)

    handoff_module = "megatron.core.inference.disaggregation.inference_state_handoff"
    with (
        mock.patch(f"{handoff_module}.get_pg_size", return_value=1),
        mock.patch(f"{handoff_module}.get_pg_rank", return_value=0),
    ):
        engine.setup_kv_transfer("prefill")

    kv_meta = engine._pp_kv_peer_metas[0]
    descriptors = [kv_meta, kv_meta["dsa"], *engine._pp_ssm_peer_metas[0].values()]
    assert len(descriptors) == 4
    assert {meta["agent_name"] for meta in descriptors} == {kv_meta["agent_name"]}
    assert {base64.b64decode(meta["agent_metadata_b64"]) for meta in descriptors} == {
        b"registrations=4"
    }


def test_setup_counts_no_kv_layer_for_a_stage_with_only_a_placeholder_plane():
    """Stage 1 of the hybrid pattern `*|-` holds no KV-cache layer but keeps one placeholder
    plane. It must advertise one global KV layer and an empty local range, so a PP=1 peer, which
    also counts one layer, plans a transfer from stage 0 only."""

    class _Backend:
        def __init__(self, *, agent_name, **kwargs):
            self.geometry = compute_buffer_geometry(backend_name="test", **kwargs)

        def export_meta(self):
            return export_geometry_meta(self.geometry)

    engine = object.__new__(InferenceStateHandoffMixin)
    engine._initialize_disaggregation_state()
    engine.context = SimpleNamespace(
        config=SimpleNamespace(kv_transport_backend="nccl", cuda_graph_all_prefills=False),
        kv_cache_management_mode=KVCacheManagementMode.PERSIST,
        moe_enable_routing_replay=False,
        cache_dsa_indexer_keys=False,
        kv_block_allocator=SimpleNamespace(
            enable_prefix_caching=True, enable_handoff_pinning=False, pool_size=8
        ),
        # [K/V, placeholder plane, blocks, tokens, heads, head dim]
        memory_buffer=torch.empty(2, 1, 8, 4, 1, 1),
        is_hybrid_model=False,
        num_attention_layers=0,
        num_mamba_layers=0,
        num_attention_heads_per_partition=1,
        hidden_size_per_attention_head=1,
        block_size_tokens=4,
    )
    model_config = SimpleNamespace(num_query_groups=1, num_attention_heads=1)
    engine.controller = SimpleNamespace(
        inference_wrapped_model=SimpleNamespace(model=SimpleNamespace(config=model_config))
    )
    engine.pg_collection = SimpleNamespace(tp="tp", pp="pp", mp=None)

    # (KV layers, SSM layers) of stages 0 and 1, as their contexts report them.
    stage_layer_counts = [(1, 0), (0, 0)]

    def all_gather_object(output, obj, group=None):
        # The first gather exchanges layer counts, the second the stages' transfer metadata.
        if isinstance(obj, tuple):
            assert obj == stage_layer_counts[1]
            output[:] = stage_layer_counts
        else:
            output[:] = [obj] * len(output)

    handoff_module = "megatron.core.inference.disaggregation.inference_state_handoff"
    with (
        mock.patch(f"{handoff_module}.construct_kv_transfer_backend_class", return_value=_Backend),
        mock.patch(f"{handoff_module}.get_pg_size", side_effect=lambda g: 2 if g == "pp" else 1),
        mock.patch(f"{handoff_module}.get_pg_rank", side_effect=lambda g: 1 if g == "pp" else 0),
        mock.patch("torch.distributed.is_initialized", return_value=True),
        mock.patch("torch.distributed.get_rank", return_value=1),
        mock.patch("torch.distributed.all_gather_object", side_effect=all_gather_object),
    ):
        engine.setup_kv_transfer("prefill")

    stage_1 = engine._kv_transfer_agent.geometry.layout
    assert stage_1.num_layers == 1
    assert stage_1.layer_range() == (1, 1)

    stage_0 = KVShardLayout(1, 1, 1, 0, 2, 0, 0, layer_start=0, num_local_layers=1)
    decode = KVShardLayout(1, 1, 1, 0, 1, 0, 2)
    plan = plan_kv_reshard([stage_0, stage_1], [decode])
    assert [(t.src_rank, t.global_layer_lo, t.global_layer_hi) for t in plan] == [(0, 0, 1)]


def test_handoff_salt_is_used_for_lookup_and_retained_after_import(handoff_loop):
    engine = _HandoffHarness(handoff_loop)
    prompt = [1, 2, 3, 4]
    stale_hashes = compute_block_hashes_batched(torch.tensor(prompt), 4)
    engine.context.kv_block_allocator.registry.kv_hash_to_block_id[stale_hashes[0]] = 4
    engine.add_request_with_kv_handoff(
        7,
        prompt,
        SamplingParams(num_tokens_to_generate=3),
        {"resume_tokens": [99], "block_hash_salt": [[0, "weights-v2"]]},
        [100],
    )
    pending = engine._pending_kv_imports[0]
    assert pending.hashes == compute_block_hashes_batched(
        torch.tensor(prompt), 4, cache_salt={0: "weights-v2"}
    )
    assert pending.cached_prefix_block_count == 0
    # Other evicted requests may still be waiting when an import completes.
    engine.waiting_request_ids.append(8)
    with mock.patch(
        "megatron.core.inference.disaggregation.inference_state_handoff.admit_prefilled_decode"
    ):
        engine._finalize_kv_handoff_import(pending)
    request = engine.get_request(7)
    assert request.block_hash_salt == {0: "weights-v2"}
    assert list(engine.waiting_request_ids) == [8]
    request.block_size_tokens = 4
    request.enable_prefix_caching = True
    request.generated_tokens.extend([98, 97, 96])
    record = DynamicInferenceRequestRecord.from_request(request)
    record.checkpoint()
    assert record[-1].block_hash_salt == {0: "weights-v2"}
    assert record[-1].precomputed_block_hashes == compute_block_hashes_batched(
        torch.tensor([*prompt, 99, 98, 97, 96]), 4, cache_salt={0: "weights-v2"}
    )
    _drain_loop(handoff_loop)


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("already_finalized", [False, True])
@pytest.mark.parametrize("decode_epoch, budget", [(3, 3), (4, 3), (4, 1)])
def test_handoff_records_rl_metadata_only_on_final_decode(
    handoff_loop, native, already_finalized, decode_epoch, budget
):
    cls = DisaggDynamicInferenceEngine if native else StateHandoffDynamicInferenceEngine
    prefill = object.__new__(cls)
    prefill._initialize_disaggregation_state()
    prefill._disagg_config = object() if native else None
    prefill._kv_transfer_role = "prefill"
    prefill.local_metadata_ledger_enabled = True
    prefill.local_metadata_ledger = {}
    prefill.payload_stager = mock.Mock()
    prefill.socket_for_receiving_requests = mock.Mock()
    prefill.finished_request_count = 0
    prefill.context = mock.Mock()
    prefill._staging_tasks = set()
    prefill._staging_tasks_peak = 0
    source = DynamicInferenceRequest(
        request_id=7,
        uid="chatcmpl-source",
        prompt_tokens=torch.tensor([1, 2, 3, 4]),
        sampling_params=SamplingParams(num_tokens_to_generate=0, do_kv_handoff=True),
        offload_params={"destination": "training-store"},
        policy_epoch=[(0, 2)],
        kv_cache_epoch=[(0, 2)],
    )
    source.add_event_evict()
    record = DynamicInferenceRequestRecord.from_request(source)
    record.checkpoint()
    record[-1].policy_epoch.append((2, 3))
    record[-1].kv_cache_epoch = [(0, 3)]
    record[-1].status = Status.COMPLETED
    record[-1].disaggregated_params = {
        "request_id": 7,
        "block_ids": [100],
        "kv_meta": {"resume_tokens": [99]},
    }
    entry = RequestEntry(record=record, future=handoff_loop.create_future())
    finalized = prefill._finalize_request(entry) if already_finalized else None
    with mock.patch.object(record, "merge", wraps=record.merge) as merge:
        if already_finalized:
            completed = prefill._complete_request(entry, finalized)
            assert completed is finalized
            merge.assert_not_called()
        else:
            completed = prefill._complete_request(entry)
            merge.assert_called_once_with()
    assert entry.future.result() is completed

    async def send_and_drain():
        prefill._send_requests_to_coordinator([completed])
        await prefill._drain_staging_tasks()

    handoff_loop.run_until_complete(send_and_drain())
    assert prefill.local_metadata_ledger == {}
    # A handoff is never staged as a completion: the stager sees it only as a handoff.
    prefill.payload_stager.stage.assert_called_once()
    assert prefill.payload_stager.stage.call_args.kwargs["handoff"] is True
    wire = msgpack.unpackb(
        prefill.socket_for_receiving_requests.send_multipart.call_args.args[0][1]
    )
    kv_meta = wire["disaggregated_params"]["kv_meta"]

    decode = _HandoffHarness(handoff_loop)
    decode._generation_epoch = decode_epoch
    decode._complete_without_forward = mock.Mock()
    decode.add_request_with_kv_handoff(
        70,
        [1, 2, 3, 4],
        SamplingParams(num_tokens_to_generate=budget),
        kv_meta,
        [100],
        offload_params=completed.offload_params,
    )
    with mock.patch(
        "megatron.core.inference.disaggregation.inference_state_handoff.admit_prefilled_decode"
    ):
        decode._finalize_kv_handoff_import(decode._pending_kv_imports[0])
    request = decode.get_request(70)
    boundary = [(4, decode_epoch)] if budget > 1 and decode_epoch != 3 else []
    assert request.uid == source.uid
    assert request.policy_epoch == [(0, 2), (2, 3)] + boundary
    assert request.kv_cache_epoch == [(0, 3)] + boundary
    assert FinishedRequestRecord.from_request(request).num_evictions == 1
    assert request.generated_tokens == [99]
    assert source.policy_epoch == [(0, 2)]  # Restoring did not mutate the source record.

    if budget > 1:
        # A later decode eviction must retain policy history and both eviction
        # events, while replacing the KV epoch on recomputation as usual.
        request.add_event_evict()
        decoded_record = DynamicInferenceRequestRecord.from_request(request)
        decoded_record.checkpoint()
        assert decoded_record[-1].kv_cache_epoch is None
        decoded_record[-1].kv_cache_epoch = [(0, decode_epoch)]
        request = decoded_record.merge()
        assert request.policy_epoch == [(0, 2), (2, 3)] + boundary

    # Final completion owns one ledger entry and one complete staged payload.
    sink = object.__new__(cls)
    sink._initialize_disaggregation_state()
    sink.local_metadata_ledger_enabled = True
    sink.local_metadata_ledger = {}
    sink.payload_stager = mock.Mock()
    sink.payload_stager.stage.return_value = RequestPayloadStageResult()
    sink.socket_for_receiving_requests = mock.Mock()
    sink._staging_tasks = set()
    request.status = Status.COMPLETED

    async def send_and_drain():
        # Staging runs as a task on the engine loop; wait for it as shutdown would.
        sink._send_requests_to_coordinator([request])
        await sink._drain_staging_tasks()

    handoff_loop.run_until_complete(send_and_drain())
    sink.payload_stager.stage.assert_called_once()
    stage = sink.payload_stager.stage.call_args
    assert stage.args[0] == source.uid
    assert stage.args[1].prompt_tokens.tolist() == [1, 2, 3, 4]
    assert stage.args[1].generated_token_ids == [99]
    assert stage.kwargs["offload_params"] == source.offload_params
    assert list(sink.local_metadata_ledger) == [source.uid]
    assert stage.kwargs["finished_metadata"] is sink.local_metadata_ledger[source.uid]
    assert stage.kwargs["finished_metadata"].num_evictions == (2 if budget > 1 else 1)
    _drain_loop(handoff_loop)


def test_capacity_miss_defers_before_any_transfer(handoff_loop):
    engine = _HandoffHarness(handoff_loop, hybrid=True, available=0)
    future = engine.add_request_with_kv_handoff(
        7, [1, 2, 3, 4, 5], SamplingParams(num_tokens_to_generate=2), _meta(7), [100, 101]
    )

    assert not future.done()
    assert engine.pending_kv_import_count == 1
    assert [item.request_id for item in engine._deferred_kv_handoffs] == [7]
    assert not engine._pending_kv_imports
    assert not engine._kv_transfer_agent.calls
    assert not engine._ssm_transfer_agents["conv"].calls
    assert engine.context.kv_block_allocator.releases == []

    engine.context.mamba_metadata.mamba_state_free_slot_count = 1
    assert engine._poll_pending_kv_imports() == 0
    _drain_loop(handoff_loop)

    assert not engine._deferred_kv_handoffs
    assert len(engine._pending_kv_imports) == 1
    assert len(engine._kv_transfer_agent.calls) == 1
    assert len(engine._ssm_transfer_agents["conv"].calls) == 1
    assert len(engine._ssm_transfer_agents["recurrent"].calls) == 1
    assert engine._pending_kv_imports[0].ssm.live_slot == 20
    assert engine.context.mamba_metadata.mamba_state_free_slot_count == 0


@pytest.mark.parametrize("queued", [False, True])
@pytest.mark.parametrize("log_probs", [["invalid"], []])
def test_invalid_handoff_metadata_does_not_reserve_or_queue(handoff_loop, queued, log_probs):
    engine = _HandoffHarness(handoff_loop)
    params = SamplingParams(
        num_tokens_to_generate=2, return_log_probs=True, skip_prompt_log_probs=True
    )
    meta = {"resume_tokens": [99], "resume_log_probs": [-0.25]}
    if queued:
        with mock.patch.object(engine, "_handoff_capacity_available", return_value=False):
            engine.add_request_with_kv_handoff(6, [5, 6, 7, 8], params, meta, [100])
    with pytest.raises(ValueError):
        engine.add_request_with_kv_handoff(
            7, [1, 2, 3, 4], params, {**meta, "resume_log_probs": log_probs}, [100]
        )
    assert not engine._pending_handoff_hash_owners
    assert [h.request_id for h in engine._deferred_kv_handoffs] == ([6] if queued else [])
    engine._drain_deferred_kv_handoffs()
    engine.add_request_with_kv_handoff(8, [1, 2, 3, 4], params, meta, [100])
    assert not engine._deferred_kv_handoffs
    assert engine._pending_kv_imports[-1].request_id == 8
    _drain_loop(handoff_loop)


def test_failed_handoff_allocation_releases_hash_reservation(handoff_loop):
    engine = _HandoffHarness(handoff_loop)
    params = SamplingParams(num_tokens_to_generate=2)
    allocator = engine.context.kv_block_allocator
    with mock.patch.object(allocator, "allocate_memory_blocks", side_effect=RuntimeError("OOM")):
        with pytest.raises(RuntimeError, match="OOM"):
            engine.add_request_with_kv_handoff(
                7, [1, 2, 3, 4], params, {"resume_tokens": [99]}, [100]
            )
    assert not engine._pending_handoff_hash_owners
    engine.add_request_with_kv_handoff(8, [1, 2, 3, 4], params, {"resume_tokens": [99]}, [100])
    assert engine._pending_kv_imports[-1].request_id == 8
    _drain_loop(handoff_loop)


@pytest.mark.parametrize("chunked", [False, True])
def test_eviction_recovery_waits_for_imported_prefix(handoff_loop, chunked):
    engine = _HandoffHarness(handoff_loop)
    context = engine.context
    context.enable_prefix_caching = True
    context.batch_invariant_mode = False
    context.prefix_cache_lru_clock = 0
    allocator = KVBlockAllocator(
        context,
        pool_size=16,
        paused_limit=0,
        pc_state=PrefixCacheBlockState(16, PrefixCachingEvictionPolicy.REF_ZERO),
        prefix_cache_registry=context.prefix_cache_registry,
    )
    context.kv_block_allocator = allocator
    engine.add_request_with_kv_handoff(
        7, [1, 2, 3, 4], SamplingParams(num_tokens_to_generate=3), {"resume_tokens": [99]}, [100]
    )
    pending = engine._pending_kv_imports[0]
    block_hash = pending.hashes[0]
    imported_block = pending.local_blocks[0]
    engine.add_request(
        8,
        [1, 2, 3, 4],
        SamplingParams(num_tokens_to_generate=3),
        precomputed_block_hashes=pending.hashes,
    )
    request = engine.get_request(8)
    request.add_event_evict()
    request.remaining_prompt_tokens = request.prompt_tokens.clone()
    engine._prefix_coordination_waits = 0
    engine._can_schedule_non_chunked_prefill = mock.Mock(return_value=True)
    engine._can_schedule_chunked_prefill = mock.Mock(return_value=True)
    engine._chunked_prefill_token_budget = mock.Mock(return_value=context.max_tokens)
    engine._cg_admission_gating_active = mock.Mock(return_value=False)
    context._compute_prefix_match = mock.Mock(return_value=SimpleNamespace(prefix_skip_tokens=0))
    context.check_availability = mock.Mock(return_value=(True, True, True))
    context.add_request = mock.Mock(
        side_effect=lambda _: allocator.retain_memory_blocks(
            [allocator.registry.kv_hash_to_block_id[block_hash]]
        )
    )
    schedule = (
        DynamicInferenceEngine.schedule_chunked_prefill
        if chunked
        else DynamicInferenceEngine.schedule_non_chunked_prefill
    )
    schedule(engine)
    context.add_request.assert_not_called()
    assert list(engine.waiting_request_ids) == [8]
    assert engine._pending_handoff_hash_owners[block_hash] == 7

    with mock.patch(
        "megatron.core.inference.disaggregation.inference_state_handoff.admit_prefilled_decode"
    ):
        engine._finalize_kv_handoff_import(pending)
    schedule(engine)
    context.add_request.assert_called_once_with(request)
    assert not engine.waiting_request_ids
    assert int(allocator.pc_state.block_ref_counts[imported_block]) == 2
    allocator.release_memory_blocks(torch.tensor([imported_block], dtype=torch.int32))
    assert allocator.registry.kv_hash_to_block_id[block_hash] == imported_block
    assert int(allocator.pc_state.block_ref_counts[imported_block]) == 1


@pytest.mark.parametrize("prefills, chunked_id", [(1, -1), (0, 8)])
def test_import_waits_for_recovery_prefill(handoff_loop, prefills, chunked_id):
    engine = _HandoffHarness(handoff_loop)
    engine.context.num_prefill_requests = prefills
    engine.context.chunked_prefill_request_id = chunked_id
    engine.add_request_with_kv_handoff(
        7, [1, 2, 3, 4], SamplingParams(num_tokens_to_generate=3), {"resume_tokens": [99]}, [100]
    )
    assert not engine._pending_kv_imports
    assert not engine._pending_handoff_hash_owners
    assert not engine._kv_transfer_agent.calls
    engine.context.num_prefill_requests = 0
    engine.context.chunked_prefill_request_id = -1
    assert engine._drain_deferred_kv_handoffs() == 1
    assert engine._pending_kv_imports[0].request_id == 7


def test_matching_inflight_prefix_waits_for_hash_owner(handoff_loop):
    engine = _HandoffHarness(handoff_loop)
    params = SamplingParams(num_tokens_to_generate=2)
    meta = {"resume_tokens": [99]}

    engine.add_request_with_kv_handoff(7, [1, 2, 3, 4], params, meta, [100])
    next_block = engine.context.kv_block_allocator.next_block
    second = engine.add_request_with_kv_handoff(8, [1, 2, 3, 4], params, meta, [200])

    assert not second.done()
    assert [handoff.request_id for handoff in engine._deferred_kv_handoffs] == [8]
    assert engine.context.kv_block_allocator.next_block == next_block
    _drain_loop(handoff_loop)


def test_cancelled_import_releases_only_after_transfer_completion(handoff_loop):
    engine = _HandoffHarness(handoff_loop)
    engine._notify_request_aborted = mock.Mock()
    future = engine.add_request_with_kv_handoff(
        7, [1, 2, 3, 4], SamplingParams(num_tokens_to_generate=2), {"resume_tokens": [99]}, [100]
    )
    pending = engine._pending_kv_imports[0]

    assert engine.abort_kv_handoff(7)
    assert not future.done()

    engine._handoff_completion_notifications[7] = (False, True)
    engine._admit_pending_kv_imports()

    assert future.cancelled()
    assert not engine._pending_kv_imports
    engine._notify_request_aborted.assert_called_once_with(7, source_safe=True)
    _drain_loop(handoff_loop)


def test_releasing_pending_hybrid_import_returns_live_slot(handoff_loop):
    engine = _HandoffHarness(handoff_loop, hybrid=True, available=1)
    engine.add_request_with_kv_handoff(
        7, [1, 2, 3, 4], SamplingParams(num_tokens_to_generate=2), _meta(7), [100]
    )
    _drain_loop(handoff_loop)

    pending = engine._pending_kv_imports[0]
    engine._release_pending_kv_import(pending)

    assert pending.ssm is None
    assert engine.context.mamba_metadata.freed == [20]
    assert engine.context.mamba_metadata.mamba_state_free_slot_count == 1


def test_reset_cancels_capacity_queued_handoffs(handoff_loop):
    engine = _HandoffHarness(handoff_loop)
    future = engine.add_request_with_kv_handoff(
        3,
        [3] * 4,
        SamplingParams(num_tokens_to_generate=2),
        {"request_id": 3, "resume_tokens": [99]},
        [103],
    )

    engine._reset_pending_kv_imports()

    assert future.cancelled()
    assert engine.pending_kv_import_count == 0
    _drain_loop(handoff_loop)


def test_reset_waits_for_pending_prefill_pushes(handoff_loop):
    engine = _HandoffHarness(handoff_loop)
    handle = mock.Mock()
    engine._pending_kv_pushes = [(7, [handle])]

    engine._reset_pending_kv_imports()

    handle.wait.assert_called_once_with()
    assert not engine._pending_kv_pushes


def test_reset_applies_release_deferred_by_prefill_push(handoff_loop):
    engine = _HandoffHarness(handoff_loop)
    handle = mock.Mock()
    block_id = int(engine.context.kv_block_allocator.allocate_memory_blocks(1)[0])
    engine._pinned_handoff_blocks[7] = [block_id]
    engine._pending_kv_pushes = [(7, [handle])]
    engine.release_handoff_blocks(7)

    engine._reset_pending_kv_imports()

    assert not engine._pending_kv_pushes
    assert not engine._deferred_handoff_releases
    assert not engine._pinned_handoff_blocks
    assert engine.context.kv_block_allocator.releases == [[block_id]]


def test_reset_rejects_an_active_prefill_push(handoff_loop):
    engine = _HandoffHarness(handoff_loop)
    handle = mock.Mock()
    handle.storage_safe = False
    handle.wait.side_effect = TimeoutError
    engine._pending_kv_pushes = [(7, [handle])]

    with pytest.raises(RuntimeError, match="may still access cache storage"):
        engine._reset_pending_kv_imports()

    assert engine._pending_kv_pushes == [(7, [handle])]


def test_reset_rejects_pinned_prefill_blocks(handoff_loop):
    engine = _HandoffHarness(handoff_loop)
    engine._pinned_handoff_blocks[7] = [10]

    with pytest.raises(RuntimeError, match="handoff state remains pinned"):
        engine._reset_pending_kv_imports()

    assert engine._pinned_handoff_blocks == {7: [10]}


def test_release_handoff_returns_detached_prefill_ssm_slot(handoff_loop):
    engine = _HandoffHarness(handoff_loop, hybrid=True)
    engine._pinned_handoff_ssm_slots[7] = 3

    engine.release_handoff_blocks(7)

    assert engine.context.mamba_metadata.freed == [3]
    assert engine._pinned_handoff_ssm_slots == {}


def test_reset_does_not_release_unsafe_import_destinations(handoff_loop):
    engine = _HandoffHarness(handoff_loop)
    block_id = int(engine.context.kv_block_allocator.allocate_memory_blocks(1)[0])
    pending = _pending_import(engine, 4, block_id, 104)
    pending.destinations_safe = False
    engine._pending_kv_imports.append(pending)

    with pytest.raises(RuntimeError, match="may still access cache storage"):
        engine._reset_pending_kv_imports()

    assert engine.context.kv_block_allocator.releases == []
    assert list(engine._pending_kv_imports) == [pending]


def test_poll_does_not_release_untracked_transfer_destinations(handoff_loop):
    engine = _HandoffHarness(handoff_loop)
    block_id = int(engine.context.kv_block_allocator.allocate_memory_blocks(1)[0])
    pending = _pending_import(engine, 4, block_id, 104)
    pending.destinations_safe = False
    engine._quarantined_kv_imports.append(pending)

    engine._poll_quarantined_kv_imports()

    assert engine.context.kv_block_allocator.releases == []
    assert engine._quarantined_kv_imports == [pending]


def test_quarantined_import_survives_backend_poll_error(handoff_loop, caplog):
    engine = _HandoffHarness(handoff_loop)
    block_id = int(engine.context.kv_block_allocator.allocate_memory_blocks(1)[0])
    pending = _pending_import(engine, 4, block_id, 104)
    pending.handle = mock.Mock(storage_safe=False)
    pending.handle.poll.side_effect = ValueError("backend poll failed")
    engine._quarantined_kv_imports.append(pending)

    engine._poll_quarantined_kv_imports()

    assert engine.context.kv_block_allocator.releases == []
    assert engine._quarantined_kv_imports == [pending]
    assert "Polling quarantined KV import failed" in caplog.text


@pytest.mark.parametrize("failed_handle_index", [0, 1], ids=["kv-failed", "ssm-failed"])
def test_quarantined_import_polls_all_handles_after_failure(handoff_loop, failed_handle_index):
    from megatron.core.inference.disaggregation.transfer_backends.nixl import NixlPullHandle

    engine = _HandoffHarness(handoff_loop, hybrid=True, available=1)
    block_id = int(engine.context.kv_block_allocator.allocate_memory_blocks(1)[0])
    pending = _pending_import(engine, 4, block_id, 104)
    handles = []
    for index in range(3):
        agent = mock.Mock()
        agent.check_xfer_state.side_effect = (
            ["ERR"] if index == failed_handle_index else ["PROC", "DONE"]
        )
        handles.append(
            NixlPullHandle(
                agent=agent,
                xfers=[index],
                contexts=[f"transfer-{index}"],
                submitted_at=0,
                timeout_s=float("inf"),
            )
        )
    pending.handle = handles[0]
    slot = engine.context.mamba_metadata.allocate_slot()
    pending.ssm = PendingSSMImport(handles=handles[1:], live_slot=slot)
    engine._quarantined_kv_imports.append(pending)

    with mock.patch.object(engine, "_notify_kv_read_done") as read_done:
        engine._poll_quarantined_kv_imports()
        assert engine.context.kv_block_allocator.releases == []
        assert engine.context.mamba_metadata.freed == []
        read_done.assert_not_called()

        engine._poll_quarantined_kv_imports()
        assert all(handle.storage_safe for handle in handles)
        assert engine.context.kv_block_allocator.releases == [[block_id]]
        assert engine.context.mamba_metadata.freed == [slot]
        assert not engine._quarantined_kv_imports
        read_done.assert_called_once_with(4)

        engine._poll_quarantined_kv_imports()
        assert engine.context.kv_block_allocator.releases == [[block_id]]
        read_done.assert_called_once_with(4)


def test_quarantined_import_releases_after_start_cleanup_completes(handoff_loop):
    engine = _HandoffHarness(handoff_loop)
    block_id = int(engine.context.kv_block_allocator.allocate_memory_blocks(1)[0])
    pending = _pending_import(engine, 4, block_id, 104)
    cleanup = mock.Mock(storage_safe=False)

    def complete():
        cleanup.storage_safe = True
        return True

    cleanup.poll.side_effect = complete
    pending.local_error = TransferStartError(
        "start failed", storage_safe=False, cleanup_handles=[cleanup]
    )
    pending.destinations_safe = False
    engine._quarantined_kv_imports.append(pending)

    engine._poll_quarantined_kv_imports()

    assert engine.context.kv_block_allocator.releases == [[block_id]]
    assert not engine._quarantined_kv_imports


def test_prefill_handoff_pins_protect_blocks_and_restore_capacity(handoff_loop):
    engine = _HandoffHarness(handoff_loop)
    engine.context.prefix_cache_lru_clock = 0
    allocator = KVBlockAllocator(
        engine.context,
        pool_size=7,
        paused_limit=0,
        pc_state=PrefixCacheBlockState(7, PrefixCachingEvictionPolicy.LRU),
        prefix_cache_registry=engine.context.prefix_cache_registry,
    )
    engine.context.kv_block_allocator = allocator
    baseline_capacity = allocator.get_allocatable_count()

    blocks = allocator.allocate_memory_blocks(4).tolist()
    first_handoff = blocks[:2]
    second_handoff = blocks[2:]
    registered_blocks = [first_handoff[0], second_handoff[0]]
    partial_tail_blocks = [first_handoff[1], second_handoff[1]]
    allocator.register_kv_block_hashes(registered_blocks, [101, 201], [0, 0])

    for request_id, request_blocks in ((11, first_handoff), (12, second_handoff)):
        allocator.retain_memory_blocks(request_blocks)
        allocator.release_memory_blocks(torch.tensor(request_blocks, dtype=torch.int32))
        engine._pinned_handoff_blocks[request_id] = request_blocks

    assert allocator.pc_state.block_ref_counts[blocks].tolist() == [1, 1, 1, 1]
    assert int(allocator.get_evictable_block_count()) == 0
    assert allocator.get_allocatable_count() == baseline_capacity - 4
    assert allocator.evict_lru_blocks(1) is False
    assert allocator.allocate_memory_blocks(3) is None

    engine.release_handoff_blocks(11)
    assert allocator.get_allocatable_count() == baseline_capacity - 2
    assert allocator.pc_state.block_ref_counts[first_handoff].tolist() == [0, 0]
    assert allocator.pc_state.block_hashes[first_handoff[0]].item() == 101
    assert first_handoff[1] in allocator.block_bag[: allocator.pool_avail].tolist()

    engine.release_handoff_blocks(11)
    engine.release_handoff_blocks(999)
    assert allocator.get_allocatable_count() == baseline_capacity - 2

    engine.release_handoff_blocks(12)
    assert allocator.get_allocatable_count() == baseline_capacity
    assert allocator.pc_state.block_ref_counts[blocks].tolist() == [0, 0, 0, 0]
    assert allocator.pc_state.block_hashes[registered_blocks].tolist() == [101, 201]
    free_blocks = allocator.block_bag[: allocator.pool_avail].tolist()
    assert all(block in free_blocks for block in partial_tail_blocks)


def test_peer_failure_quarantines_an_unfinished_local_transfer(handoff_loop):
    engine = _HandoffHarness(handoff_loop)
    engine._notify_kv_read_done = mock.Mock()
    engine._notify_request_aborted = mock.Mock()
    block_id = int(engine.context.kv_block_allocator.allocate_memory_blocks(1)[0])
    pending = _pending_import(engine, 4, block_id, 104)
    pending.handle = _PendingHandle()
    assert engine._reserve_handoff_hashes(4, [104])
    engine._pending_kv_imports.append(pending)
    engine._record_handoff_completion_notification(4, failed=True, source_safe=False)

    with (
        mock.patch(
            "megatron.core.inference.disaggregation.inference_state_handoff.logging.error"
        ) as log_error,
        mock.patch(
            "megatron.core.inference.disaggregation.inference_state_handoff.logging.exception"
        ) as log_exception,
    ):
        engine._poll_pending_kv_imports()
        engine._admit_pending_kv_imports()

    assert isinstance(pending.future.exception(), RuntimeError)
    assert engine.context.kv_block_allocator.releases == []
    assert not engine._pending_kv_imports
    assert engine._quarantined_kv_imports == [pending]
    assert 104 not in engine._pending_prefill_block_hashes()
    assert engine._reserve_handoff_hashes(5, [104])
    log_error.assert_called_once_with(
        "Quarantining request %d cache storage after an incomplete handoff", 4
    )
    log_exception.assert_called_once_with("DISAGG_DECODE_PULL_FAILED request_id=%d", 4)

    pending.handle.storage_safe = True
    engine._poll_pending_kv_imports()

    assert engine.context.kv_block_allocator.releases
    assert not engine._quarantined_kv_imports
    assert engine._pending_handoff_hash_owners[104] == 5
    engine._notify_kv_read_done.assert_called_once_with(4)
    engine._notify_request_aborted.assert_called_once_with(4, source_safe=True)


def test_completed_handoff_releases_source_while_decode_is_full(handoff_loop):
    engine = _HandoffHarness(handoff_loop)
    engine._notify_kv_read_done = mock.Mock()
    block_id = int(engine.context.kv_block_allocator.allocate_memory_blocks(1)[0])
    pending = _pending_import(engine, 4, block_id, 104)
    pending.terminal_state_reported = True
    engine._pending_kv_imports.append(pending)
    engine._record_handoff_completion_notification(4, failed=False, source_safe=True)
    engine.context.total_request_count = engine.context.max_requests

    engine._notify_kv_read_done.assert_called_once_with(4)

    with mock.patch.object(engine, "_finalize_kv_handoff_import") as finalize:
        engine._poll_pending_kv_imports()
        engine._admit_pending_kv_imports()

        finalize.assert_not_called()
        assert list(engine._pending_kv_imports) == [pending]
        assert engine._handoff_completion_notifications == {4: (False, True)}

        engine.context.total_request_count = 0
        engine._admit_pending_kv_imports()
        _drain_loop(handoff_loop)

    finalize.assert_called_once_with(pending)
    engine._notify_kv_read_done.assert_called_once_with(4)
    assert not engine._pending_kv_imports
    assert not engine._handoff_completion_notifications


def test_transfer_polling_defers_batch_mutation_to_scheduling(handoff_loop):
    engine = _HandoffHarness(handoff_loop)
    engine._kv_transfer_role = "decode"
    block_id = int(engine.context.kv_block_allocator.allocate_memory_blocks(1)[0])
    pending = _pending_import(engine, 4, block_id, 104)
    pending.terminal_state_reported = True
    engine._pending_kv_imports.append(pending)
    engine._record_handoff_completion_notification(4, failed=False, source_safe=True)

    with mock.patch.object(engine, "_finalize_kv_handoff_import") as finalize:
        assert engine._poll_pending_kv_imports() == 1
        finalize.assert_not_called()

        engine.schedule_waiting_requests()
        _drain_loop(handoff_loop)

    finalize.assert_called_once_with(pending)


@pytest.mark.parametrize("num_speculative_tokens", [0, 2], ids=["no-mtp", "mtp-2"])
@pytest.mark.parametrize(
    "num_tokens_to_generate, termination_id, stop_word_ids, detokenize_stop_sequence, "
    "extra_eos_token_id_set, stop_token_ids, expected_tokens, expected_reason",
    [
        (0, -1, None, False, (), None, [], "length"),
        (1, -1, None, False, (), None, [55], "length"),
        (3, 55, None, False, (), None, [55], "stop"),
        (3, -1, [[55]], False, (), None, [], "stop"),
        (3, -1, [[55]], True, (), None, [55], "stop"),
        # Declared by the model's generation_config but not the request's
        # termination_id: the imported prefill's token 55 must still stop here
        # rather than resuming decode past it.
        (3, 2, None, False, (2, 55), None, [55], "stop"),
        (1, -1, None, False, (), [55], [55], "stop"),
    ],
    ids=[
        "sequence-limit",
        "generation-limit",
        "termination-token",
        "stripped-stop-word",
        "retained-stop-word",
        "declared-eos",
        "stop-at-budget",
    ],
)
def test_handoff_finishes_without_an_extra_decode_step(
    handoff_loop,
    num_tokens_to_generate,
    termination_id,
    stop_word_ids,
    detokenize_stop_sequence,
    extra_eos_token_id_set,
    stop_token_ids,
    expected_tokens,
    expected_reason,
    num_speculative_tokens,
):
    engine = _HandoffHarness(handoff_loop, extra_eos_token_id_set=extra_eos_token_id_set)
    engine.context.num_speculative_tokens = num_speculative_tokens
    blocks = engine.context.kv_block_allocator.allocate_memory_blocks(2).tolist()
    request_future = handoff_loop.create_future()
    request = DynamicInferenceRequest(
        request_id=7,
        prompt_tokens=torch.arange(4),
        sampling_params=SamplingParams(
            num_tokens_to_generate=num_tokens_to_generate,
            termination_id=termination_id,
            stop_token_ids=stop_token_ids,
            detokenize_stop_sequence=detokenize_stop_sequence,
        ),
    )
    request.add_event_add_engine()
    request.stop_word_ids = stop_word_ids
    engine.stop_word_being_finished_ids = set()
    engine.finished_request_count = 0
    engine.context.remove_vlm_request_data = lambda request_id: None
    engine._set_finish_reason = DynamicInferenceEngine._set_finish_reason.__get__(engine)
    engine._finalize_request = DynamicInferenceEngine._finalize_request.__get__(engine)
    engine._complete_request = DynamicInferenceEngine._complete_request.__get__(engine)

    def complete_request(request_id):
        engine.requests[request_id] = RequestEntry(
            record=DynamicInferenceRequestRecord.from_request(request), future=request_future
        )
        DynamicInferenceEngine._complete_without_forward(engine, request_id)

    def add_request(
        request_id, _prompt, _sampling_params, precomputed_block_hashes=None, offload_params=None
    ):
        engine.requests[request_id] = request
        engine.waiting_request_ids.append(request_id)
        return request_future

    engine.add_request = add_request
    pending = PendingKvImport(
        request_id=7,
        prompt=[0, 1, 2, 3],
        sampling_params=request.sampling_params,
        local_blocks=[blocks[0]],
        continuation_blocks=[blocks[1]],
        hashes=[101],
        cached_prefix_block_count=0,
        handle=None,
        future=handoff_loop.create_future(),
        # The sampled token followed by the prefill engine's MTP proposals.
        resume_tokens=[55, 56, 57][: num_speculative_tokens + 1],
    )

    with (
        mock.patch(
            "megatron.core.inference.disaggregation.inference_state_handoff."
            "admit_prefilled_decode"
        ) as admit,
        mock.patch.object(
            engine, "_complete_without_forward", side_effect=complete_request
        ) as complete,
    ):
        engine._finalize_kv_handoff_import(pending)

    admit.assert_not_called()
    complete.assert_called_once_with(7)
    assert request.generated_tokens == expected_tokens
    # Only a token that survives stop-word trimming counts as an accepted step.
    expected_steps = [1] if num_speculative_tokens > 0 and expected_tokens else []
    assert request.acceptance_step_lengths == expected_steps
    if num_speculative_tokens > 0:
        assert sum(request.acceptance_step_lengths) == len(request.generated_tokens)
    assert request_future.result().finish_reason == expected_reason
    assert request.sampling_params.num_tokens_to_generate == num_tokens_to_generate
    assert engine.context.kv_block_allocator.pc_state.block_ref_counts[blocks].tolist() == [0, 0]
    assert pending.local_blocks == []
    assert pending.continuation_blocks == []


@pytest.mark.parametrize("use_coordinator", [False, True])
def test_immediate_handoff_completion_resolves_request_future(handoff_loop, use_coordinator):
    # The real class, so the mixin's completion resolves through the engine's reply path.
    engine = object.__new__(StateHandoffDynamicInferenceEngine)
    engine._initialize_disaggregation_state()
    engine.stop_word_being_finished_ids = set()
    engine.controller = SimpleNamespace(
        terminating_token_ids=lambda _, stop_token_ids=None: frozenset(stop_token_ids or ())
    )
    request = DynamicInferenceRequest(
        request_id=7,
        prompt_tokens=torch.arange(4),
        sampling_params=SamplingParams(num_tokens_to_generate=1),
        generated_tokens=[55],
    )
    request.add_event_add_engine()
    record = DynamicInferenceRequestRecord.from_request(request)
    request_future = handoff_loop.create_future()
    engine.requests = {7: RequestEntry(record=record, future=request_future)}
    engine.finished_request_count = 0
    engine.use_coordinator = use_coordinator
    engine.is_mp_coordinator = use_coordinator
    engine.local_metadata_ledger_enabled = False
    engine.payload_stager = None
    engine.socket_for_receiving_requests = mock.Mock()
    engine._partial_emit_lengths = {7: 1}
    engine.context = mock.Mock()
    tokenizer = SimpleNamespace(eod=None, detokenize=mock.Mock(return_value="answer"))

    engine._complete_without_forward(7)

    assert request.status == Status.COMPLETED
    assert request.generated_length == 1
    finished_request = request_future.result()
    assert isinstance(finished_request, DynamicInferenceRequest)
    assert finished_request.generated_text is None
    assert finished_request.finish_reason == "length"
    assert finished_request.finalize_text(tokenizer).generated_text == "answer"
    assert engine.finished_request_count == 1
    assert 7 not in engine.requests
    # No step follows this completion, so the coordinator reply leaves now.
    assert engine.socket_for_receiving_requests.send_multipart.call_count == int(use_coordinator)
    assert (7 not in engine._partial_emit_lengths) == use_coordinator


def test_handoff_completion_waits_for_all_ranks_but_failure_is_immediate():
    tracker = _completion_tracker()
    tracker._record(7, rank=0, failed=False, source_safe=True)
    assert tracker.drain_completed() == []

    tracker._record(7, rank=1, failed=False, source_safe=True)
    assert tracker.drain_completed() == [(7, False, True)]

    tracker._record(8, rank=1, failed=True, source_safe=False)
    assert tracker.drain_completed() == [(8, True, False)]
    tracker._record(8, rank=0, failed=False, source_safe=True)
    assert tracker.drain_completed() == []
    tracker._record(8, rank=1, failed=True, source_safe=True)
    assert tracker.drain_completed() == [(8, True, True)]
    assert 8 not in tracker._reports


@pytest.mark.parametrize("late_failed", [False, True])
def test_cancel_waits_for_staggered_mp_reports(handoff_loop, late_failed):
    """ABORT keeps transfer ownership until every MP rank reports safe storage."""
    Utils.initialize_model_parallel(tensor_model_parallel_size=2)
    group = parallel_state.get_model_parallel_group()
    context = zmq.Context()
    tracker = HandoffCompletionTracker(context, group)
    try:
        engine = _HandoffHarness(handoff_loop)
        engine._handoff_completion_tracker = tracker
        allocator = engine.context.kv_block_allocator
        block = int(allocator.allocate_memory_blocks(1)[0])
        pending = _pending_import(engine, 7, block, 107)
        pending.handle = mock.Mock(
            poll=mock.Mock(return_value=tracker.is_coordinator), storage_safe=tracker.is_coordinator
        )
        engine._pending_kv_imports.append(pending)
        engine._report_completed_kv_imports()
        assert engine._drain_handoff_completion_notifications() == []
        if tracker.is_coordinator:
            assert tracker._reports == {7: {0: (False, True)}}
        dist.barrier(group=group)
        assert engine.abort_kv_handoff(7)
        assert engine.abort_kv_handoff(7)
        assert pending.cancel_requested and not pending.future.done()
        assert list(engine._pending_kv_imports) == [pending]
        assert allocator.pc_state.block_ref_counts[block] == 1
        assert engine._admit_pending_kv_imports() == 0
        assert not allocator.releases
        dist.barrier(group=group)
        if not tracker.is_coordinator:
            pending.handle.poll.return_value = True
            pending.handle.storage_safe = True
            if late_failed:
                pending.local_error = RuntimeError("late transfer failure")
            engine._report_completed_kv_imports()
        else:
            assert tracker._socket.poll(5000)
        decisions = [engine._drain_handoff_completion_notifications()]
        dist.broadcast_object_list(
            decisions, src=dist.get_process_group_ranks(group)[0], group=group
        )
        assert decisions[0] == [(7, late_failed, True)]
        for request_id, failed, source_safe in decisions[0]:
            engine._record_handoff_completion_notification(request_id, failed, source_safe)
        assert engine._admit_pending_kv_imports() == 0
        if late_failed:
            assert isinstance(pending.future.exception(), RuntimeError)
        else:
            assert pending.future.cancelled()
        assert not tracker._reports and not tracker._failure_notified
        assert not engine._pending_kv_imports and not engine._quarantined_kv_imports
        assert not engine._handoff_completion_notifications
        assert not engine.requests and not engine.waiting_request_ids
        assert allocator.pc_state.block_ref_counts[block] == 0
        assert allocator.releases == [[block]]
        assert engine._drain_handoff_completion_notifications() == []
    finally:
        for socket in tracker.sockets:
            socket.close(linger=0)
        context.term()
        Utils.destroy_model_parallel()


def test_handoff_metadata_batches_completed_requests_across_pipeline(monkeypatch):
    engine = object.__new__(InferenceStateHandoffMixin)
    engine._initialize_disaggregation_state()
    pp_group = object()
    engine.pg_collection = SimpleNamespace(tp=None, pp=pp_group, mp=pp_group)
    engine.context = SimpleNamespace(
        block_size_tokens=4, num_speculative_tokens=0, memory_buffer=torch.empty(1)
    )
    engine._kv_peer_metas = {"global_rank": 0}
    engine._pp_kv_peer_metas = [{"global_rank": 0}, {"global_rank": 1}]
    engine._pp_ssm_peer_metas = [{}, {}]
    requests = [
        SimpleNamespace(
            request_id=7,
            prompt_tokens=torch.arange(8),
            block_hash_salt={0: "weights-v2"},
            sampling_params=SamplingParams(
                do_kv_handoff=True, return_log_probs=True, skip_prompt_log_probs=True
            ),
            disaggregated_params=None,
        ),
        SimpleNamespace(
            request_id=8,
            prompt_tokens=torch.arange(12),
            block_hash_salt=None,
            sampling_params=SamplingParams(do_kv_handoff=True),
            disaggregated_params=None,
        ),
    ]
    local_blocks = [[10, 11], [12, 13, 14]]
    pg_size = "megatron.core.inference.disaggregation.inference_state_handoff.get_pg_size"
    with (
        mock.patch(pg_size, return_value=2),
        mock.patch(
            "torch.distributed.all_gather_into_tensor",
            side_effect=AssertionError("handoff metadata must not run a collective"),
        ),
    ):
        prepared = engine._prepare_handoff_metadata_batch(
            [(request, blocks, None) for request, blocks in zip(requests, local_blocks)],
            {7: [71], 8: [81]},
            {7: [-0.1], 8: [-0.2]},
        )
        for request in requests:
            engine._capture_handoff_meta(request, prepared[request.request_id])

    assert requests[0].disaggregated_params == {
        "request_id": 7,
        "block_ids": [10, 11],
        "kv_meta": {
            "resume_tokens": [71],
            "block_hash_salt": [(0, "weights-v2")],
            "resume_log_probs": [-0.1],
            "pp_metas": [
                {"tp_metas": {"global_rank": 0}, "block_ids": [10, 11]},
                {"tp_metas": {"global_rank": 1}, "block_ids": [10, 11]},
            ],
        },
    }
    assert msgpack.unpackb(
        msgpack.packb(requests[0].disaggregated_params, use_bin_type=True), raw=False
    )["kv_meta"]["block_hash_salt"] == [[0, "weights-v2"]]
    assert "resume_log_probs" not in requests[1].disaggregated_params["kv_meta"]
    assert requests[1].disaggregated_params["kv_meta"]["pp_metas"][1]["block_ids"] == [12, 13, 14]


def test_handoff_metadata_error_releases_all_finished_state():
    engine = object.__new__(InferenceStateHandoffMixin)
    engine._initialize_disaggregation_state()
    engine.pg_collection = SimpleNamespace(tp=None, pp=None, mp=None)
    engine.context = SimpleNamespace(block_size_tokens=4, num_speculative_tokens=0)
    engine._kv_peer_metas = None
    engine._release_pinned_handoff_blocks = mock.Mock()
    engine._release_pinned_handoff_ssm_slot = mock.Mock()
    regular = SimpleNamespace(
        request_id=7,
        prompt_tokens=[1, 2, 3, 4],
        sampling_params=SamplingParams(do_kv_handoff=False),
    )
    handoff = SimpleNamespace(
        request_id=8, prompt_tokens=[1, 2, 3, 4], sampling_params=SamplingParams(do_kv_handoff=True)
    )

    with (
        mock.patch(
            "megatron.core.inference.disaggregation.inference_state_handoff.get_pg_size",
            return_value=1,
        ),
        pytest.raises(RuntimeError, match="transfer setup"),
    ):
        engine._prepare_handoff_metadata_batch(
            [(regular, [10], 3), (handoff, [11], 4)],
            decode_tokens_by_request={},
            decode_log_probs_by_request={},
        )

    assert engine._release_pinned_handoff_blocks.call_args_list == [
        mock.call([10]),
        mock.call([11]),
    ]
    assert engine._release_pinned_handoff_ssm_slot.call_args_list == [mock.call(3), mock.call(4)]


def test_hybrid_handoff_keeps_partial_block_for_exact_decode_resume():
    engine = object.__new__(InferenceStateHandoffMixin)
    engine._initialize_disaggregation_state()
    engine.pg_collection = SimpleNamespace(tp=None, pp=None, mp=None)
    engine.context = SimpleNamespace(block_size_tokens=4, num_speculative_tokens=0)
    engine._kv_peer_metas = {"global_rank": 0}
    engine._pp_ssm_peer_metas = [{"conv": {"global_rank": 0}, "recurrent": {"global_rank": 0}}]
    engine._ssm_transfer_agents = {"conv": mock.Mock(), "recurrent": mock.Mock()}
    engine._release_pinned_handoff_blocks = mock.Mock()
    request = SimpleNamespace(
        request_id=7,
        prompt_tokens=torch.arange(10),
        block_hash_salt=None,
        sampling_params=SamplingParams(do_kv_handoff=True),
        disaggregated_params=None,
    )

    with mock.patch(
        "megatron.core.inference.disaggregation.inference_state_handoff.get_pg_size", return_value=1
    ):
        prepared = engine._prepare_handoff_metadata_batch(
            [(request, [10, 11, 12], 9)], {7: [99]}, {}
        )
        engine._capture_handoff_meta(request, prepared[7])

    assert request.disaggregated_params["block_ids"] == [10, 11, 12]
    assert request.disaggregated_params["kv_meta"]["resume_tokens"] == [99]
    assert engine._pinned_handoff_ssm_slots == {7: 9}
    engine._release_pinned_handoff_blocks.assert_not_called()


def test_handoff_metadata_survives_request_serialization():
    metadata = {"request_id": 7, "block_ids": [10, 11], "kv_meta": {"transport": "nixl"}}
    request = DynamicInferenceRequest(
        request_id=7,
        prompt_tokens=torch.arange(8),
        sampling_params=SamplingParams(num_tokens_to_generate=0),
        disaggregated_params=metadata,
    )

    restored = DynamicInferenceRequest.deserialize(request.serialize())

    assert restored.disaggregated_params == metadata


def test_nixl_handoff_reuses_decode_cached_prefix(handoff_loop):
    engine = _HandoffHarness(handoff_loop)
    prompt = [1] * 12
    hashes = compute_block_hashes_batched(torch.tensor(prompt), engine.context.block_size_tokens)
    cached = engine.context.kv_block_allocator.allocate_memory_blocks(2)
    engine.context.kv_block_allocator.release_memory_blocks(cached)
    engine.context.kv_block_allocator.registry.kv_hash_to_block_id.update(
        zip(hashes[:2], cached.tolist())
    )

    kv_meta = {"request_id": 5, "resume_tokens": [99], "resume_log_probs": [-0.25]}
    engine.add_request_with_kv_handoff(
        5,
        prompt,
        SamplingParams(num_tokens_to_generate=2, return_log_probs=True, skip_prompt_log_probs=True),
        kv_meta,
        [100, 101, 102],
        offload_params={"destination": "payload-store"},
    )
    _drain_loop(handoff_loop)

    pending = engine._pending_kv_imports[0]
    assert engine._kv_transfer_agent.calls == [(kv_meta, [102], [12])]
    assert pending.local_blocks == [10, 11, 12]
    assert pending.cached_prefix_block_count == 2
    # The continuation pages are zeroed by the publish ahead of the next forward.
    engine.context._zero_pending_kv_pages()
    values = engine.context.memory_buffer[1, :, pending.continuation_blocks]
    assert pending.continuation_blocks == [13] and torch.count_nonzero(values) == 0
    assert torch.count_nonzero(engine.context.memory_buffer != 7) == values.numel()
    with mock.patch(
        "megatron.core.inference.disaggregation.inference_state_handoff.admit_prefilled_decode"
    ) as admit:
        engine._finalize_kv_handoff_import(pending)
    assert engine.precomputed_hashes[5] == hashes
    assert engine.context.kv_block_allocator.registered_parent_hashes == [hashes[1]]
    assert engine.get_request(5).generated_tokens == [99]
    assert engine.get_request(5).generated_log_probs == [-0.25]
    assert engine.get_request(5).offload_params == {"destination": "payload-store"}
    assert 5 not in engine.waiting_request_ids
    admit.assert_called_once_with(
        engine.context, engine.get_request(5), [10, 11, 12], [13], [99], ssm_state_idx=None
    )


def test_released_continuation_block_keeps_a_later_imports_kv(handoff_loop):
    """Zeroing queued for an aborted import's block must not reach the next owner's import.

    Nothing publishes on an idle decode engine, so A's continuation block is still queued for
    zeroing when A is aborted. The allocator hands it back to B as B's last imported block,
    and the publish ahead of B's first decode must keep the KV the transfer wrote there.
    """
    engine = _HandoffHarness(handoff_loop)
    engine.context.prefix_cache_lru_clock = 0
    allocator = KVBlockAllocator(
        engine.context,
        pool_size=16,
        paused_limit=0,
        pc_state=PrefixCacheBlockState(16, PrefixCachingEvictionPolicy.REF_ZERO),
        prefix_cache_registry=engine.context.prefix_cache_registry,
    )
    engine.context.kv_block_allocator = allocator
    engine._notify_request_aborted = mock.Mock()
    params = SamplingParams(num_tokens_to_generate=2)

    # A's prompt fills its block, so its first decode token needs a continuation block.
    engine.add_request_with_kv_handoff(7, [1, 2, 3, 4], params, {"resume_tokens": [99]}, [100])
    (continuation_block,) = engine._pending_kv_imports[0].continuation_blocks
    assert engine.abort_kv_handoff(7)
    engine._handoff_completion_notifications[7] = (False, True)
    engine._admit_pending_kv_imports()
    assert not engine._pending_kv_imports and allocator.get_total_used() == 0

    # B's partial last block holds its first decode token, so B only imports.
    engine.add_request_with_kv_handoff(
        8, [5, 6, 7, 8, 9, 10, 11], params, {"resume_tokens": [99]}, [200, 201]
    )
    pending = engine._pending_kv_imports[0]
    assert pending.continuation_blocks == [] and pending.local_blocks[-1] == continuation_block
    for block in pending.local_blocks:  # the transfer writes B's prompt KV
        engine.context.memory_buffer[:, :, block] = 3.0

    engine.context._zero_pending_kv_pages()

    assert torch.all(engine.context.memory_buffer[:, :, pending.local_blocks] == 3.0)
    _drain_loop(handoff_loop)


def test_decode_handoff_defers_until_kv_capacity_is_available(handoff_loop):
    engine = _HandoffHarness(handoff_loop)
    engine.context.kv_block_allocator.capacity_available = False

    kv_meta = {"request_id": 8, "resume_tokens": [99]}
    future = engine.add_request_with_kv_handoff(
        8,
        [1] * 8,
        SamplingParams(num_tokens_to_generate=2),
        kv_meta,
        [100, 101],
        offload_params={"destination": "payload-store"},
    )

    assert engine.pending_kv_import_count == 1
    assert len(engine._deferred_kv_handoffs) == 1
    assert not engine._pending_kv_imports
    assert not engine._kv_transfer_agent.calls
    assert not future.done()

    engine.context.kv_block_allocator.capacity_available = True
    engine._poll_pending_kv_imports()
    _drain_loop(handoff_loop)

    assert not engine._deferred_kv_handoffs
    assert len(engine._pending_kv_imports) == 1
    assert engine._pending_kv_imports[0].offload_params == {"destination": "payload-store"}
    assert engine._kv_transfer_agent.calls == [(kv_meta, [100, 101], [10, 11])]


def test_handoff_submission_failure_is_reported_to_model_parallel_coordinator(handoff_loop):
    engine = _HandoffHarness(handoff_loop)
    engine._kv_transfer_agent.is_push = True
    engine._kv_transfer_agent.prepare_pull_blocks = mock.Mock(
        side_effect=RuntimeError("local handoff submission failed")
    )
    engine._notify_request_error = mock.Mock()
    engine._handoff_completion_tracker = mock.Mock(world_size=2)
    future = handoff_loop.create_future()
    handoff = DeferredKvHandoff(
        request_id=8,
        prompt=[1] * 8,
        sampling_params=SamplingParams(num_tokens_to_generate=2),
        kv_meta={"request_id": 8, "resume_tokens": [99]},
        resume_tokens=[99],
        resume_log_probs=[],
        src_block_ids=[100, 101],
        hashes=compute_block_hashes_batched(torch.tensor([1] * 8), 4),
        num_blocks=2,
        future=future,
    )

    assert engine._try_start_kv_handoff_import(handoff)
    _drain_loop(handoff_loop)
    engine._poll_pending_kv_imports()
    engine._handoff_completion_tracker.report.assert_called_once_with(8, True, True)

    engine._record_handoff_completion_notification(8, failed=True, source_safe=True)
    with mock.patch(
        "megatron.core.inference.disaggregation.inference_state_handoff.logging.exception"
    ) as log_exception:
        engine._admit_pending_kv_imports()

    assert isinstance(future.exception(), RuntimeError)
    assert engine.context.kv_block_allocator.releases == [[10, 11, 12]]
    assert not engine._pending_kv_imports
    engine._notify_request_error.assert_called_once()
    assert engine._notify_request_error.call_args.kwargs == {"source_safe": True}
    log_exception.assert_called_once_with("DISAGG_DECODE_PULL_FAILED request_id=%d", 8)


def test_unsafe_nccl_receive_failure_is_fatal(handoff_loop):
    engine = _HandoffHarness(handoff_loop)
    engine._kv_transfer_agent.is_push = True
    pending = _pending_import(engine, 8, 10, 101)
    pending.local_error = TransferStartError("receive failed", storage_safe=False)
    pending.destinations_safe = False
    pending.terminal_state_reported = True
    engine._pending_kv_imports.append(pending)
    engine._handoff_completion_notifications[8] = (True, False)

    with pytest.raises(RuntimeError, match="NCCL handoff failed"):
        engine._admit_pending_kv_imports()
    assert isinstance(pending.future.exception(), TransferStartError)


def test_nixl_handoff_trims_pipeline_stage_block_lists(handoff_loop):
    engine = _HandoffHarness(handoff_loop)
    prompt = [2] * 12
    hashes = compute_block_hashes_batched(torch.tensor(prompt), engine.context.block_size_tokens)
    cached = engine.context.kv_block_allocator.allocate_memory_blocks(1)
    engine.context.kv_block_allocator.release_memory_blocks(cached)
    engine.context.kv_block_allocator.registry.kv_hash_to_block_id[hashes[0]] = int(cached[0])
    kv_meta = {
        "resume_tokens": [99],
        "pp_metas": [
            {"tp_metas": {"rank": 0}, "block_ids": [100, 101, 102]},
            {"tp_metas": {"rank": 1}, "block_ids": [200, 201, 202]},
        ],
    }

    engine.add_request_with_kv_handoff(
        6, prompt, SamplingParams(num_tokens_to_generate=2), kv_meta, [100, 101, 102]
    )
    _drain_loop(handoff_loop)

    submitted_meta, src_blocks, dst_blocks = engine._kv_transfer_agent.calls[0]
    assert src_blocks == [101, 102]
    assert dst_blocks == [11, 12]
    assert [stage["block_ids"] for stage in submitted_meta["pp_metas"]] == [[101, 102], [201, 202]]


def test_nixl_handoff_trims_per_rank_block_lists(handoff_loop):
    engine = _HandoffHarness(handoff_loop)
    prompt = [2] * 8
    hashes = compute_block_hashes_batched(torch.tensor(prompt), engine.context.block_size_tokens)
    cached = engine.context.kv_block_allocator.allocate_memory_blocks(1)
    engine.context.kv_block_allocator.release_memory_blocks(cached)
    engine.context.kv_block_allocator.registry.kv_hash_to_block_id[hashes[0]] = int(cached[0])
    kv_meta = {
        "resume_tokens": [99],
        "tp_metas": [{"rank": 0, "block_ids": [100, 101]}, {"rank": 1, "block_ids": [200, 201]}],
    }

    engine.add_request_with_kv_handoff(
        6, prompt, SamplingParams(num_tokens_to_generate=2), kv_meta, [100, 101]
    )
    _drain_loop(handoff_loop)

    submitted_meta, src_blocks, dst_blocks = engine._kv_transfer_agent.calls[0]
    assert src_blocks == [101]
    assert dst_blocks == [11]
    assert [meta["block_ids"] for meta in submitted_meta["tp_metas"]] == [[101], [201]]


def test_nccl_handoff_reuses_decode_cached_prefix(handoff_loop):
    engine = _HandoffHarness(handoff_loop)
    engine._kv_transfer_agent.is_push = True
    events = []
    original_prepare_pull = engine._kv_transfer_agent.prepare_pull_blocks
    original_start_prepared = engine._kv_transfer_agent.start_prepared

    def prepare_pull(*args):
        events.append("prepare")
        return original_prepare_pull(*args)

    def start_prepared(*args):
        events.append("receive")
        return original_start_prepared(*args)

    engine._kv_transfer_agent.prepare_pull_blocks = prepare_pull
    engine._kv_transfer_agent.start_prepared = start_prepared
    engine._notify_kv_transfer_ready = lambda *_: events.append("ready")
    prompt = [3] * 8
    hashes = compute_block_hashes_batched(torch.tensor(prompt), engine.context.block_size_tokens)
    engine.context.kv_block_allocator.registry.kv_hash_to_block_id[hashes[0]] = 4

    kv_meta = {"request_id": 9, "resume_tokens": [99]}
    engine.add_request_with_kv_handoff(
        9, prompt, SamplingParams(num_tokens_to_generate=2), kv_meta, [100, 101]
    )
    _drain_loop(handoff_loop)

    assert engine._kv_transfer_agent.calls == [(kv_meta, [101], [10])]
    assert events == ["prepare", "ready", "receive"]


@pytest.mark.parametrize("is_push", [False, True], ids=["pull", "push"])
@pytest.mark.parametrize("hybrid", [False, True])
def test_fully_cached_handoff_skips_kv_but_imports_ssm(handoff_loop, is_push, hybrid):
    engine = _HandoffHarness(handoff_loop, hybrid=hybrid, available=1)
    engine._kv_transfer_agent.is_push = is_push
    engine._notify_kv_transfer_ready = mock.Mock()
    prompt = [4] * 8
    hashes = compute_block_hashes_batched(torch.tensor(prompt), engine.context.block_size_tokens)
    engine.context.kv_block_allocator.registry.kv_hash_to_block_id.update(zip(hashes, [4, 5]))

    meta = {
        "request_id": 10,
        "resume_tokens": [99],
        "pp_metas": [
            {"tp_metas": {"rank": 0}, "block_ids": [100, 101]},
            {"tp_metas": {"rank": 1}, "block_ids": [200, 201]},
        ],
    }
    if hybrid:
        meta["ssm"] = {"conv": {"request_id": 10}, "recurrent": {"request_id": 10}}
    engine.add_request_with_kv_handoff(
        10, prompt, SamplingParams(num_tokens_to_generate=2), meta, [100, 101]
    )
    _drain_loop(handoff_loop)

    pending = engine._pending_kv_imports[0]
    assert pending.local_blocks == [4, 5]
    assert (pending.handle is not None) == (hybrid and is_push)
    assert not engine._kv_transfer_agent.calls
    if hybrid:
        assert pending.ssm.live_slot == 20
        for kind, agent in engine._ssm_transfer_agents.items():
            assert agent.calls == [(meta["ssm"][kind], [], [20])]
    if hybrid and is_push:
        engine._notify_kv_transfer_ready.assert_called_once_with(10, 2)
    else:
        engine._notify_kv_transfer_ready.assert_not_called()


def _dsa_meta(agent, dtype="bf16"):
    return {
        "agent": agent,
        "index_key_dtype": dtype,
        "head_dim": 128,
        "tokens_per_block": 4,
        "element_size": 2,
    }


def test_dsa_push_sends_index_keys_after_kv_for_uncached_blocks():
    engine = object.__new__(InferenceStateHandoffMixin)
    engine._initialize_disaggregation_state()
    engine._kv_transfer_agent = mock.Mock()
    engine._dsa_transfer_agent = mock.Mock()
    engine._dsa_local_meta = _dsa_meta("prefill-dsa")
    engine._pinned_handoff_blocks[7] = [20, 21, 22]
    decode_metas = [
        {"agent": "decode-kv-0", "dsa": _dsa_meta("decode-dsa-0")},
        {"agent": "decode-kv-1", "dsa": _dsa_meta("decode-dsa-1")},
    ]
    kv_plan, dsa_plan = object(), object()
    engine._kv_transfer_agent.prepare_push_blocks.return_value = kv_plan
    engine._dsa_transfer_agent.prepare_push_blocks.return_value = dsa_plan

    engine.push_handoff_kv(7, decode_metas, cached_prefix_blocks=1)

    engine._kv_transfer_agent.prepare_push_blocks.assert_called_once_with(
        {"tp_metas": decode_metas}, [21, 22]
    )
    engine._dsa_transfer_agent.prepare_push_blocks.assert_called_once_with(
        {"tp_metas": [_dsa_meta("decode-dsa-0"), _dsa_meta("decode-dsa-1")]}, [21, 22]
    )
    # The decode posts its receives in the same order inside one NCCL batch.
    engine._kv_transfer_agent.start_prepared.assert_called_once_with([kv_plan, dsa_plan])


@pytest.mark.parametrize("is_push", [False, True], ids=["pull", "push"])
@pytest.mark.parametrize("dtype", ["bf16"])
def test_dsa_handoff_imports_index_keys_for_uncached_blocks(handoff_loop, is_push, dtype):
    engine = _HandoffHarness(handoff_loop)
    engine._kv_transfer_agent.is_push = is_push
    engine._dsa_transfer_agent = _TransferAgent()
    engine._dsa_local_meta = _dsa_meta("decode-dsa", dtype)
    engine._notify_kv_transfer_ready = mock.Mock()
    prompt = [5] * 12
    hashes = compute_block_hashes_batched(torch.tensor(prompt), engine.context.block_size_tokens)
    # The cached prefix block already holds its index keys; only the suffix is imported.
    engine.context.kv_block_allocator.registry.kv_hash_to_block_id[hashes[0]] = 4

    stage = lambda rank: {"agent": f"kv-{rank}", "dsa": _dsa_meta(f"dsa-{rank}", dtype)}
    meta = {
        "request_id": 11,
        "resume_tokens": [99],
        "pp_metas": [
            {"tp_metas": [stage(0), stage(1)], "block_ids": [100, 101, 102]},
            {"tp_metas": [stage(2), stage(3)], "block_ids": [200, 201, 202]},
        ],
    }
    engine.add_request_with_kv_handoff(
        11, prompt, SamplingParams(num_tokens_to_generate=2), meta, [100, 101, 102]
    )
    _drain_loop(handoff_loop)

    pending = engine._pending_kv_imports[0]
    assert pending.local_blocks == [4, 10, 11]
    assert pending.local_error is None
    ((kv_meta, kv_src, kv_dst),) = engine._kv_transfer_agent.calls
    ((dsa_meta, dsa_src, dsa_dst),) = engine._dsa_transfer_agent.calls
    assert (dsa_src, dsa_dst) == (kv_src, kv_dst) == ([101, 102], [10, 11])
    assert [entry["block_ids"] for entry in dsa_meta["pp_metas"]] == [[101, 102], [201, 202]]
    assert [[rank["agent"] for rank in entry["tp_metas"]] for entry in dsa_meta["pp_metas"]] == [
        ["dsa-0", "dsa-1"],
        ["dsa-2", "dsa-3"],
    ]
    assert kv_meta["pp_metas"][0]["tp_metas"][0]["agent"] == "kv-0"
    if is_push:
        assert pending.dsa_handle is None  # Batched into the KV receive.
        engine._notify_kv_transfer_ready.assert_called_once_with(11, 1)
    else:
        assert pending.dsa_handle is not None
        assert pending.dsa_handle in engine._pending_transfer_handles(pending)


def test_dsa_handoff_rejects_mismatched_index_key_cache(handoff_loop):
    engine = _HandoffHarness(handoff_loop)
    engine._dsa_transfer_agent = _TransferAgent()
    engine._dsa_local_meta = dict(_dsa_meta("decode-dsa"), head_dim=64)
    meta = {"request_id": 12, "resume_tokens": [99], "dsa": _dsa_meta("prefill-dsa")}
    with pytest.raises(ValueError, match="head_dim: peer=128 local=64"):
        engine.add_request_with_kv_handoff(
            12, [6] * 8, SamplingParams(num_tokens_to_generate=2), meta, [100, 101]
        )
    assert not engine._pending_kv_imports and not engine._pending_handoff_hash_owners
    assert not engine._kv_transfer_agent.calls and not engine._dsa_transfer_agent.calls


@pytest.mark.parametrize("layout", ["flat", "tp", "pp"])
@pytest.mark.parametrize(
    "decode_has_dsa",
    [False, True],
    ids=["dsa-prefill-to-plain-decode", "plain-prefill-to-dsa-decode"],
)
def test_dsa_mismatch_is_rejected_before_transfer_ready(handoff_loop, layout, decode_has_dsa):
    """A decode whose DSA transfer setup does not match the handoff must reject it before it
    reserves anything or sends KV_TRANSFER_READY. Otherwise the prefill fails its push after
    the decode posted its receives, and the decode blocks in the NCCL rendezvous."""
    engine = _HandoffHarness(handoff_loop)
    engine._kv_transfer_agent.is_push = True
    engine._notify_kv_transfer_ready = mock.Mock()
    if decode_has_dsa:
        engine._dsa_transfer_agent = _TransferAgent()
        engine._dsa_local_meta = _dsa_meta("decode-dsa")

    def rank(r, dsa):
        return {"agent": f"kv-{r}", **({"dsa": _dsa_meta(f"dsa-{r}")} if dsa else {})}

    def handoff_meta(dsa):
        meta = {
            "flat": rank(0, dsa),
            "tp": {"tp_metas": [rank(0, dsa), rank(1, dsa)]},
            "pp": {
                "pp_metas": [
                    {"tp_metas": [rank(0, dsa)], "block_ids": [100, 101]},
                    {"tp_metas": [rank(1, dsa)], "block_ids": [200, 201]},
                ]
            },
        }[layout]
        return {**meta, "resume_tokens": [99]}

    error = (
        "DSA decode received a handoff without DSA index-key metadata"
        if decode_has_dsa
        else "Non-DSA decode received DSA index-key metadata from a DSA prefill"
    )
    params = SamplingParams(num_tokens_to_generate=2)
    with pytest.raises(RuntimeError, match=error):
        engine.add_request_with_kv_handoff(
            12, [6] * 8, params, handoff_meta(not decode_has_dsa), [100, 101]
        )
    engine._notify_kv_transfer_ready.assert_not_called()
    assert not engine._kv_transfer_agent.calls
    assert not engine._pending_kv_imports and not engine._deferred_kv_handoffs
    assert not engine._pending_handoff_hash_owners
    assert engine.context.kv_block_allocator.next_block == 10

    # Nothing was reserved, so a matching handoff is admitted as usual.
    engine.add_request_with_kv_handoff(
        13, [6] * 8, params, handoff_meta(decode_has_dsa), [100, 101]
    )
    _drain_loop(handoff_loop)
    assert engine._pending_kv_imports[0].local_error is None
    engine._notify_kv_transfer_ready.assert_called_once_with(13, 0)


def test_decode_role_rejects_prompt_scheduling(handoff_loop):
    engine = _HandoffHarness(handoff_loop)
    engine._kv_transfer_role = "decode"
    engine.add_request(3, [1, 2, 3], SamplingParams())

    with pytest.raises(RuntimeError, match="cannot schedule prompt prefill"):
        engine.schedule_waiting_requests()

    # Eviction recovery reuses the base scheduler, including partial re-prefill.
    engine.get_request(3).add_event_evict()
    engine.blocks_to_bind[3] = [10]
    engine.partial_admissions.add(3)
    engine.schedule_waiting_requests()
    assert list(engine.waiting_request_ids) == [3]
    engine.partial_admissions.clear()
    engine.schedule_waiting_requests()
    assert not engine.waiting_request_ids


@pytest.mark.parametrize(
    "mode, routing_replay, dsa, error",
    [
        (
            KVCacheManagementMode.OFFLOAD,
            False,
            False,
            "requires kv_cache_management_mode='persist'",
        ),
        (
            KVCacheManagementMode.RECOMPUTE,
            False,
            False,
            "requires kv_cache_management_mode='persist'",
        ),
        (
            KVCacheManagementMode.PERSIST,
            True,
            False,
            "supports MoE routing replay only with pipeline_model_parallel_size=1",
        ),
        (KVCacheManagementMode.PERSIST, False, True, "does not support DSA models with MTP"),
    ],
)
@pytest.mark.parametrize("role", ["prefill", "decode"])
def test_transfer_rejects_unsupported_cache_state(mode, routing_replay, dsa, error, role):
    engine = object.__new__(InferenceStateHandoffMixin)
    engine._initialize_disaggregation_state()
    # Routing replay is rejected only with pipeline parallelism (two stages here).
    engine.pg_collection = SimpleNamespace(pp=SimpleNamespace(size=lambda: 2))
    engine.context = SimpleNamespace(
        config=SimpleNamespace(cuda_graph_all_prefills=False),
        is_hybrid_model=False,
        kv_cache_management_mode=mode,
        moe_enable_routing_replay=routing_replay,
        cache_dsa_indexer_keys=dsa,
        num_speculative_tokens=1 if dsa else 0,  # DSA itself is supported; DSA + MTP is not.
    )
    with (
        mock.patch.object(dist, "is_initialized", return_value=True),
        pytest.raises(ValueError, match=error),
    ):
        engine.setup_kv_transfer(role)
    assert engine._kv_transfer_agent is None
    assert engine._kv_transfer_role is None


def _mtp_import_harness(handoff_loop):
    engine = _HandoffHarness(handoff_loop)
    context = engine.context
    context.enable_prefix_caching = True
    context.batch_invariant_mode = False
    context.prefix_cache_lru_clock = 0
    context.enable_mtp_kv_cache = True
    context.kv_block_allocator = KVBlockAllocator(
        context,
        pool_size=32,
        paused_limit=0,
        pc_state=PrefixCacheBlockState(32, PrefixCachingEvictionPolicy.LRU),
        prefix_cache_registry=context.prefix_cache_registry,
    )
    return engine


def _import_and_finalize(engine, handoff_loop, request_id, prompt, src_blocks):
    engine.add_request_with_kv_handoff(
        request_id,
        prompt,
        SamplingParams(num_tokens_to_generate=2),
        {"request_id": request_id, "resume_tokens": [99]},
        src_blocks,
    )
    _drain_loop(handoff_loop)
    pending = engine._pending_kv_imports.pop()
    assert pending.local_error is None
    # Finalizing hands the blocks to the admitted request; keep the import's view of them.
    imported = SimpleNamespace(
        cached_prefix_block_count=pending.cached_prefix_block_count,
        shared_block_count=getattr(pending, "shared_block_count", None),
        local_blocks=list(pending.local_blocks),
        hashes=list(pending.hashes),
    )
    with mock.patch(
        "megatron.core.inference.disaggregation.inference_state_handoff.admit_prefilled_decode"
    ):
        engine._finalize_kv_handoff_import(pending)
    return imported


def test_mtp_handoff_reuses_cached_blocks_only_with_matching_draft_slot(handoff_loop):
    """With the MTP KV cache a block's final draft slot pairs its last token with the token after
    the block. The decode reuses a cached block for an import only while that token matches, as
    local prefix matching does; a declined block's imported copy and its suffix stay private."""
    engine = _mtp_import_harness(handoff_loop)
    allocator = engine.context.kv_block_allocator
    next_token = allocator.pc_state.block_mtp_next_token
    registry = engine.context.prefix_cache_registry.kv_hash_to_block_id
    # Block size 4: two full blocks and a partial one.
    first = _import_and_finalize(engine, handoff_loop, 7, list(range(1, 10)), [100, 101, 102])
    assert first.cached_prefix_block_count == 0
    blocks = first.local_blocks
    # Imported blocks record their draft slot's token, as a local prefill does.
    assert next_token[blocks[0]] == 5 and next_token[blocks[1]] == 9
    # Nothing was declined (no limit): every hashed block is registered.
    assert first.shared_block_count is None
    assert [registry[h] for h in first.hashes] == blocks[:2]

    # Same two full blocks, then another token: block 1's draft slot does not match.
    calls = len(engine._kv_transfer_agent.calls)
    second = _import_and_finalize(engine, handoff_loop, 8, [*range(1, 9), 42], [200, 201, 202])
    assert second.cached_prefix_block_count == 1 and second.local_blocks[0] == blocks[0]
    assert second.shared_block_count == 1
    ((_, src, dst),) = engine._kv_transfer_agent.calls[calls:]
    assert src == [201, 202] and dst == second.local_blocks[1:]
    # Only the shared prefix is registered to this import's blocks.
    assert [registry.get(h) for h in second.hashes] == [blocks[0], blocks[1]]
    assert second.local_blocks[1] not in registry.values()
    # The private copy does not replace the producer's block, and later chunks stay private.
    assert registry[second.hashes[1]] == blocks[1]
    assert next_token[second.local_blocks[1]] == -1
    assert engine.get_request(8).mtp_private_suffix_start == 1
    assert not engine._pending_handoff_hash_owners

    # A prompt that continues like the producer's reuses both blocks.
    calls = len(engine._kv_transfer_agent.calls)
    third = _import_and_finalize(engine, handoff_loop, 9, list(range(1, 11)), [300, 301, 302])
    assert third.cached_prefix_block_count == 2 and third.local_blocks[:2] == blocks[:2]
    ((_, src, _),) = engine._kv_transfer_agent.calls[calls:]
    assert src == [302]
    assert engine.get_request(9).mtp_private_suffix_start is None

    # A prompt ending on block 1's boundary has no token after it: block 1 is declined.
    fourth = _import_and_finalize(engine, handoff_loop, 10, list(range(1, 9)), [400, 401])
    assert fourth.cached_prefix_block_count == 1 and fourth.shared_block_count == 1
    assert engine.get_request(10).mtp_private_suffix_start == 1


def test_mtp_handoff_keeps_blocks_after_a_declined_block_private(handoff_loop):
    """Blocks after a declined one are imported but not published: their hash chain runs through
    a block this request does not share, and a later import of the same prompt must not take them
    without the declined block either."""
    engine = _mtp_import_harness(handoff_loop)
    registry = engine.context.prefix_cache_registry.kv_hash_to_block_id
    next_token = engine.context.kv_block_allocator.pc_state.block_mtp_next_token
    first = _import_and_finalize(engine, handoff_loop, 7, list(range(1, 10)), [100, 101, 102])
    # Block 1's draft slot differs (42 vs 9); blocks 2 and 3 are full and new.
    tokens = [*range(1, 9), 42, 43, 44, 45, 46, 47, 48, 49, 50]
    calls = len(engine._kv_transfer_agent.calls)
    second = _import_and_finalize(engine, handoff_loop, 8, tokens, [200, 201, 202, 203, 204])
    assert second.cached_prefix_block_count == 1 and second.shared_block_count == 1
    ((_, src, dst),) = engine._kv_transfer_agent.calls[calls:]
    assert src == [201, 202, 203, 204] and dst == second.local_blocks[1:]
    assert registry[second.hashes[1]] == first.local_blocks[1]
    for index in (2, 3):
        assert second.hashes[index] not in registry
        assert next_token[second.local_blocks[index]] == -1
    assert engine.get_request(8).mtp_private_suffix_start == 1
    assert not engine._pending_handoff_hash_owners

    # The same prompt again: the producer's block 1 is still declined, and nothing after it was
    # published, so every block from 1 on is imported again.
    calls = len(engine._kv_transfer_agent.calls)
    third = _import_and_finalize(engine, handoff_loop, 9, tokens, [300, 301, 302, 303, 304])
    assert third.cached_prefix_block_count == 1
    ((_, src, _),) = engine._kv_transfer_agent.calls[calls:]
    assert src == [301, 302, 303, 304]


def test_imported_mtp_blocks_are_reusable_by_local_prefix_matching(handoff_loop):
    """Imported blocks record the token their draft slot pairs with, so the local prefix match
    (`_mtp_trim_prefix_match`) keeps them for a request that continues the same way and declines
    them for one that does not, exactly as for blocks a local prefill registered."""
    engine = _mtp_import_harness(handoff_loop)
    allocator = engine.context.kv_block_allocator
    first = _import_and_finalize(engine, handoff_loop, 7, list(range(1, 10)), [100, 101, 102])
    local = SimpleNamespace(
        enable_mtp_kv_cache=True,
        block_size_tokens=4,
        kv_block_allocator=allocator,
        mtp_metadata=SimpleNamespace(chunk_boundary_req_id=-1),
    )

    def local_match(prompt):
        request = SimpleNamespace(
            request_id=20,
            prompt_tokens=torch.tensor(prompt),
            mtp_private_suffix_start=None,
            num_matched_prefix_blocks=0,
        )
        kept, declined, _ = DynamicInferenceContext._mtp_trim_prefix_match(
            local, request, first.local_blocks[:2], 0
        )
        return kept, declined

    assert local_match(list(range(1, 12))) == (first.local_blocks[:2], 0)
    assert local_match([*range(1, 9), 42, 43]) == (first.local_blocks[:1], 1)


def test_handoff_without_mtp_kv_cache_reuses_every_cached_block(handoff_loop):
    """Without the MTP KV cache blocks carry no draft slot: every cached block is reused."""
    engine = _mtp_import_harness(handoff_loop)
    engine.context.enable_mtp_kv_cache = False
    first = _import_and_finalize(engine, handoff_loop, 7, list(range(1, 10)), [100, 101, 102])
    assert first.shared_block_count is None
    registry = engine.context.prefix_cache_registry.kv_hash_to_block_id
    assert [registry[h] for h in first.hashes] == first.local_blocks[:2]
    second = _import_and_finalize(engine, handoff_loop, 8, [*range(1, 9), 42], [200, 201, 202])
    assert second.cached_prefix_block_count == 2 and second.shared_block_count is None
    assert second.local_blocks[:2] == first.local_blocks[:2]
    assert engine.get_request(8).mtp_private_suffix_start is None
    third = _import_and_finalize(engine, handoff_loop, 9, list(range(1, 9)), [300, 301])
    assert third.cached_prefix_block_count == 2


def test_push_handoff_uses_final_pinned_blocks_ssm_slot():
    engine = object.__new__(InferenceStateHandoffMixin)
    engine._initialize_disaggregation_state()
    engine._kv_transfer_agent = mock.Mock()
    engine._ssm_transfer_agents = {"conv": mock.Mock(), "recurrent": mock.Mock()}
    engine._pinned_handoff_blocks[7] = [20, 21]
    engine._pinned_handoff_ssm_slots[7] = 3
    decode_metas = [
        {"ssm": {"conv": {"agent": "decode-conv"}, "recurrent": {"agent": "decode-ssm"}}}
    ]
    kv_plan, conv_plan, recurrent_plan = object(), object(), object()
    engine._kv_transfer_agent.prepare_push_blocks.return_value = kv_plan
    engine._ssm_transfer_agents["conv"].prepare_push_blocks.return_value = conv_plan
    engine._ssm_transfer_agents["recurrent"].prepare_push_blocks.return_value = recurrent_plan

    engine.push_handoff_kv(7, decode_metas)

    engine._kv_transfer_agent.prepare_push_blocks.assert_called_once_with(
        {"tp_metas": decode_metas}, [20, 21]
    )
    engine._ssm_transfer_agents["conv"].prepare_push_blocks.assert_called_once_with(
        {"tp_metas": [{"agent": "decode-conv"}]}, [3]
    )
    engine._ssm_transfer_agents["recurrent"].prepare_push_blocks.assert_called_once_with(
        {"tp_metas": [{"agent": "decode-ssm"}]}, [3]
    )
    engine._kv_transfer_agent.start_prepared.assert_called_once_with(
        [kv_plan, conv_plan, recurrent_plan]
    )


def test_push_start_failure_preserves_source_pin():
    engine = object.__new__(InferenceStateHandoffMixin)
    engine._initialize_disaggregation_state()
    engine._kv_transfer_agent = mock.Mock()
    engine._ssm_transfer_agents = {}
    engine._pinned_handoff_blocks[7] = [20]
    plan = object()
    engine._kv_transfer_agent.prepare_push_blocks.return_value = plan
    error = TransferStartError("post failed", storage_safe=False)
    engine._kv_transfer_agent.start_prepared.side_effect = error

    with pytest.raises(TransferStartError, match="post failed"):
        engine.push_handoff_kv(7, [])

    assert engine._pinned_handoff_blocks[7] == [20]


def test_push_handoff_rejects_ssm_state_without_kv_blocks():
    engine = object.__new__(InferenceStateHandoffMixin)
    engine._initialize_disaggregation_state()
    engine._kv_transfer_agent = mock.Mock()
    engine._ssm_transfer_agents = {"conv": mock.Mock(), "recurrent": mock.Mock()}
    engine._pinned_handoff_ssm_slots[7] = 3

    with pytest.raises(RuntimeError, match="detached SSM state but no pinned KV blocks"):
        engine.push_handoff_kv(7, [])

    engine._kv_transfer_agent.prepare_push_blocks.assert_not_called()
    engine._ssm_transfer_agents["conv"].prepare_push_blocks.assert_not_called()
    engine._ssm_transfer_agents["recurrent"].prepare_push_blocks.assert_not_called()


def test_push_handoff_validates_ssm_metadata_before_posting_sends():
    engine = object.__new__(InferenceStateHandoffMixin)
    engine._initialize_disaggregation_state()
    engine._kv_transfer_agent = mock.Mock()
    engine._ssm_transfer_agents = {"conv": mock.Mock(), "recurrent": mock.Mock()}
    engine._pinned_handoff_blocks[7] = [20]
    engine._pinned_handoff_ssm_slots[7] = 3

    with pytest.raises(RuntimeError, match="recurrent SSM transfer state"):
        engine.push_handoff_kv(7, [{"ssm": {"conv": {"agent": "decode"}}}])

    engine._kv_transfer_agent.prepare_push_blocks.assert_not_called()
    engine._ssm_transfer_agents["conv"].prepare_push_blocks.assert_not_called()


def test_hybrid_handoff_uses_mirrored_slots_without_request_collectives():
    engine = object.__new__(InferenceStateHandoffMixin)
    engine._initialize_disaggregation_state()
    tp_group = object()
    pp_group = object()
    engine.pg_collection = SimpleNamespace(tp=tp_group, pp=pp_group, mp=object())
    engine._kv_peer_metas = [{"rank": "s0t0"}, {"rank": "s0t1"}]
    engine._pp_kv_peer_metas = [engine._kv_peer_metas, [{"rank": "s1t0"}, {"rank": "s1t1"}]]
    engine._ssm_transfer_agents = {"conv": mock.Mock(), "recurrent": mock.Mock()}

    def stage_ssm_metas(stage):
        return {
            state: [{"rank": f"s{stage}t{tp}"} for tp in range(2)]
            for state in ("conv", "recurrent")
        }

    engine._pp_ssm_peer_metas = [stage_ssm_metas(0), stage_ssm_metas(1)]
    engine.context = SimpleNamespace(
        block_size_tokens=4, num_speculative_tokens=0, memory_buffer=torch.empty(1)
    )
    requests = [
        SimpleNamespace(
            request_id=2,
            prompt_tokens=[0] * 16,
            block_hash_salt=None,
            sampling_params=SamplingParams(do_kv_handoff=True),
            disaggregated_params=None,
        ),
        SimpleNamespace(
            request_id=3,
            prompt_tokens=[0] * 12,
            block_hash_salt=None,
            sampling_params=SamplingParams(do_kv_handoff=True),
            disaggregated_params=None,
        ),
    ]
    local_blocks = [[10, 11, 12, 13], [14, 15, 16]]
    live_slots = [103, 112]

    pg_size = "megatron.core.inference.disaggregation.inference_state_handoff.get_pg_size"
    with (
        mock.patch(pg_size, return_value=2),
        mock.patch(
            "torch.distributed.all_gather_into_tensor",
            side_effect=AssertionError("handoff metadata must not run a collective"),
        ),
    ):
        prepared = engine._prepare_handoff_metadata_batch(
            [
                (request, blocks, slot)
                for request, blocks, slot in zip(requests, local_blocks, live_slots)
            ],
            {2: [90], 3: [91]},
            {},
        )
        for request in requests:
            engine._capture_handoff_meta(request, prepared[request.request_id])

    assert engine._pinned_handoff_ssm_slots == {2: 103, 3: 112}
    first_ssm = requests[0].disaggregated_params["kv_meta"]["ssm"]
    assert [
        [tp_meta["block_ids"] for tp_meta in stage["tp_metas"]]
        for stage in first_ssm["conv"]["pp_metas"]
    ] == [[[103], [103]], [[103], [103]]]
    assert (
        requests[0].disaggregated_params["kv_meta"]
        is not requests[1].disaggregated_params["kv_meta"]
    )
    assert all("ssm" not in meta for meta in engine._kv_peer_metas)


class _CoordinatorLoopPrefillEngine(DisaggDynamicInferenceEngine):
    """Prefill engine shell that drives the real coordinator loop on scripted work."""

    def __init__(self, *, ep_world_size, peer_work, iterations, dummy_forward) -> None:
        self._initialize_disaggregation_state()
        self._kv_transfer_role = "prefill"
        self.state = EngineState.RUNNING
        self.rank = 0
        self.tp_ep_world_size = ep_world_size
        self.ep_consensus_interval = 20
        self._ep_consensus_loop_counter = 0
        self._last_ep_consensus = (0, False)
        self.use_synchronous_zmq_collectives = False
        self.waiting_request_ids = deque([7])
        self.context = SimpleNamespace(
            step_count=0, prefix_cache_lru_clock=0, get_active_request_count=lambda: 0
        )
        self.controller = SimpleNamespace(dummy_forward=dummy_forward)
        self.step_start_event = mock.Mock()
        self.step_end_event = mock.Mock()
        self.step_calls = 0
        self.all_reduce_inputs = []
        self._peer_work = peer_work
        self._iterations_left = iterations
        if ep_world_size > 1:
            self.expert_parallel_zmq_communicator = SimpleNamespace(
                all_reduce_max=self._all_reduce_max
            )

    async def _all_reduce_max(self, local_work, consensus, async_op):
        self.all_reduce_inputs.append(local_work)
        return max(local_work, self._peer_work), consensus

    def schedule_requests(self):
        self._iterations_left -= 1
        if self._iterations_left < 0:
            self.state = EngineState.STOPPING
        return 0

    async def async_step(self, *, verbose=False):
        # The prompt finishes prefill in one step and leaves the batch; its detached
        # recurrent-state slot stays pinned until decode releases the handoff.
        self.step_calls += 1
        self.waiting_request_ids.clear()
        await asyncio.sleep(0)

    async def shutdown(self):
        return None


def _run_coordinator_loop(engine, loop):
    run = DynamicInferenceEngine.run_engine_with_coordinator.__wrapped__
    loop.run_until_complete(asyncio.wait_for(run(engine, loop=loop), timeout=30))


def test_idle_prefill_without_expert_parallelism_skips_dummy_forward(handoff_loop):
    """A drained EP=1 engine must not act on a cached EP consensus.

    Pending handoffs may hold every request-owned recurrent-state slot, and EP=1 reserves no
    dummy slot, so a dummy forward here fails to allocate a slot and kills the engine.
    """
    dummy_forward = mock.Mock(
        side_effect=AssertionError(
            "No free recurrent-state slots for 1 expert-parallel dummy request(s)"
        )
    )
    engine = _CoordinatorLoopPrefillEngine(
        ep_world_size=1, peer_work=0, iterations=4, dummy_forward=dummy_forward
    )

    _run_coordinator_loop(engine, handoff_loop)

    assert engine.step_calls == 1
    dummy_forward.assert_not_called()
    assert engine.context.step_count == 0
    assert engine._last_ep_consensus == (0, False)


def test_idle_expert_parallel_rank_keeps_amortized_consensus_dummy_forward(handoff_loop):
    """EP>1 ranks still reuse consensus within the interval and join busy peers."""
    dummy_forward = mock.Mock()
    engine = _CoordinatorLoopPrefillEngine(
        ep_world_size=2, peer_work=1, iterations=4, dummy_forward=dummy_forward
    )

    _run_coordinator_loop(engine, handoff_loop)

    assert engine.all_reduce_inputs == [1]
    assert engine.step_calls == 1
    assert dummy_forward.call_count == 3
    assert engine.context.step_count == 3


def _routing_prefill(cls, *, stager):
    engine = object.__new__(cls)
    engine._initialize_disaggregation_state()
    engine._disagg_config = object() if cls is DisaggDynamicInferenceEngine else None
    engine._kv_transfer_role = "prefill"
    engine.context = SimpleNamespace(moe_enable_routing_replay=True)
    engine.local_metadata_ledger_enabled = False
    engine.payload_stager = stager
    engine.socket_for_receiving_requests = mock.Mock()
    engine._staging_tasks = set()
    engine._staging_tasks_peak = 0
    return engine


def _routed_handoff(routing):
    request = DynamicInferenceRequest(
        request_id=7,
        uid="chatcmpl-source",
        prompt_tokens=torch.tensor([1, 2, 3, 4, 5, 6]),
        sampling_params=SamplingParams(num_tokens_to_generate=0, do_kv_handoff=True),
        offload_params={"call": "gym-1"},
        policy_epoch=[(0, 2)],
        routing_indices=routing,
    )
    request.status = Status.COMPLETED
    request.disaggregated_params = {"request_id": 7, "block_ids": [100, 101], "kv_meta": {}}
    return request


@pytest.mark.parametrize(
    "engine_cls", [DisaggDynamicInferenceEngine, StateHandoffDynamicInferenceEngine]
)
def test_prefill_stages_prompt_routing_as_a_handoff_and_keeps_it_out_of_the_reply(
    handoff_loop, engine_cls
):
    routing = np.arange(6 * 3 * 2, dtype=np.int32).reshape(6, 3, 2)
    stager = mock.Mock()
    prefill = _routing_prefill(engine_cls, stager=stager)

    async def send_and_drain():
        prefill._send_requests_to_coordinator([_routed_handoff(routing)])
        await prefill._drain_staging_tasks()

    handoff_loop.run_until_complete(send_and_drain())
    stager.stage.assert_called_once()
    (uid, payload), kwargs = stager.stage.call_args
    assert uid == "chatcmpl-source"
    assert kwargs["handoff"] is True
    assert kwargs["offload_params"] == {"call": "gym-1"}
    assert kwargs["finished_metadata"].policy_epoch == [(0, 2)]
    assert payload.routing_token_offset == 0
    np.testing.assert_array_equal(payload.routing_indices, routing)
    # The handoff reply the decode side receives carries no routing.
    frames = prefill.socket_for_receiving_requests.send_multipart.call_args.args[0]
    reply = msgpack.unpackb(frames[1], raw=False)
    assert reply.get("routing_indices") is None


def test_failed_routing_staging_does_not_block_the_handoff(handoff_loop):
    stager = mock.Mock()
    stager.stage.side_effect = RuntimeError("store down")
    prefill = _routing_prefill(StateHandoffDynamicInferenceEngine, stager=stager)

    async def send_and_drain():
        prefill._send_requests_to_coordinator([_routed_handoff(np.zeros((6, 3, 2), np.int32))])
        await prefill._drain_staging_tasks()

    handoff_loop.run_until_complete(send_and_drain())
    stager.stage.assert_called_once()
    prefill.socket_for_receiving_requests.send_multipart.assert_called_once()


@pytest.mark.parametrize("budget", [1, 3])
def test_decode_import_routes_from_the_prompt_end(handoff_loop, budget):
    decode = _HandoffHarness(handoff_loop)
    decode.context.moe_enable_routing_replay = True
    decode.context.moe_routing_metadata = SimpleNamespace(moe_router_topk=2)
    decode._complete_without_forward = mock.Mock()
    decode.add_request_with_kv_handoff(
        70,
        [1, 2, 3, 4, 5, 6],
        SamplingParams(num_tokens_to_generate=budget),
        {"request_id": 70, "resume_tokens": [99]},
        [100, 101],
    )
    with (
        mock.patch(
            "megatron.core.inference.disaggregation.inference_state_handoff."
            "admit_prefilled_decode"
        ),
        mock.patch(
            "megatron.core.inference.disaggregation.inference_state_handoff."
            "RouterReplay.get_instances",
            return_value=[object()] * 3,
        ),
    ):
        decode._finalize_kv_handoff_import(decode._pending_kv_imports[0])
    request = decode.get_request(70)
    assert request.routing_token_offset == 6
    if budget == 1:
        # The transferred token finishes the request: no forward step routes a token here.
        decode._complete_without_forward.assert_called_once_with(70)
        assert request.routing_indices.shape == (0, 3, 2)
        assert request.routing_token_range() == (6, 6)
    else:
        assert request.routing_indices is None  # Reconstructed from blocks at completion.
    _drain_loop(handoff_loop)
