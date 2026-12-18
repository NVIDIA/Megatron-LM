# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Tests for per-thread inference state."""

import threading

import pytest
import torch

from megatron.core import parallel_state
from megatron.core.inference.symmetric_memory import SymmetricMemoryManager
from megatron.core.inference.thread_state import (
    ThreadScopedMeta,
    get_thread_state,
    reset_thread_state,
    set_thread_state,
    thread_state_scope,
)
from megatron.core.inference.utils import InferenceMode
from megatron.core.tensor_parallel import random
from megatron.core.transformer.cuda_graphs import (
    CudaGraphManager,
    _CudagraphGlobalRecord,
    delete_cuda_graphs,
)
from megatron.core.transformer.moe.token_dispatcher_inference import (
    InferenceAllGatherDispatcherBase,
    NVLSAllGatherVDispatcher,
)


class _Base(metaclass=ThreadScopedMeta):
    value = 1
    shared = "shared"
    registry: dict = {}
    _thread_scoped = ("value", "registry")


class _Derived(_Base):
    own = None
    _thread_scoped = ("own",)


def test_thread_states_keep_their_own_values():
    with thread_state_scope("decode"):
        assert _Base.value == 1 and _Base.registry == {}
        _Base.value = 2
        _Base.registry["k"] = "decode"
        _Derived.own = "decode"
    with thread_state_scope("prefill"):
        assert _Base.value == 1 and _Base.registry == {} and _Derived.own is None
        _Base.value = 3
    # The default (no state) is the class attribute itself, untouched by any state.
    assert get_thread_state() is None
    assert _Base.value == 1 and _Base.registry == {} and _Derived.own is None
    assert "value" in vars(_Base) and vars(_Base)["value"] == 1
    with thread_state_scope("decode"):
        # The subclass reads its base's value for the current state.
        assert _Derived.value == 2 and _Base.registry == {"k": "decode"}
        del _Base.value
        assert _Base.value == 1
        # Attributes that are not thread-scoped stay shared.
        assert _Base.shared == "shared"


def test_thread_states_never_share_container_members():
    """Checks that thread states never share a container's members.

    (regression: a shallow-copied WeakSet shared its storage, so graph runners captured in one
    state showed up in all.)"""

    class Member:
        pass

    members = [Member(), Member()]
    with thread_state_scope("decode"):
        _CudagraphGlobalRecord.captured_runners.add(members[0])
    with thread_state_scope("prefill"):
        assert members[0] not in _CudagraphGlobalRecord.captured_runners
        _CudagraphGlobalRecord.captured_runners.add(members[1])
    with thread_state_scope("decode"):
        assert set(_CudagraphGlobalRecord.captured_runners) == {members[0]}
        _CudagraphGlobalRecord.captured_runners.clear()
    with thread_state_scope("prefill"):
        _CudagraphGlobalRecord.captured_runners.clear()
    assert not set(_CudagraphGlobalRecord.captured_runners) & set(members)


def test_thread_states_do_not_start_from_the_process_wide_state():
    """Checks that a thread state starts from empty containers, not the process-wide contents.

    (regression: the prefill thread started with decode's buffers and hit an illegal memory
    access.)"""

    class Registry(metaclass=ThreadScopedMeta):
        buffers: dict = {}
        _thread_scoped = ("buffers",)

    Registry.buffers["ep_rsv"] = "process-wide"
    with thread_state_scope("prefill"):
        assert Registry.buffers == {}
    assert Registry.buffers == {"ep_rsv": "process-wide"}


def test_reset_thread_state_starts_over():
    with thread_state_scope("prefill"):
        _Base.value = 9
        _Base.registry["k"] = "prefill"
    reset_thread_state("prefill")
    with thread_state_scope("prefill"):
        assert _Base.value == 1 and _Base.registry == {}


def test_thread_state_is_per_thread():
    seen = {}

    def worker():
        set_thread_state("prefill")
        _Base.value = 7
        seen["worker"] = _Base.value

    with thread_state_scope("decode"):
        thread = threading.Thread(target=worker)
        thread.start()
        thread.join()
        assert get_thread_state() == "decode"
        assert _Base.value != 7
    assert seen["worker"] == 7 and _Base.value == 1


def test_attribute_assignment_without_a_thread_state_is_unchanged(monkeypatch):
    # Tools that patch class attributes keep working without a thread state.
    monkeypatch.setattr(_Base, "value", 5)
    assert _Base.value == 5
    with thread_state_scope("decode"):
        assert _Base.value == 1


def test_inference_singletons_are_thread_scoped():
    sentinel = object()
    with thread_state_scope("prefill"):
        SymmetricMemoryManager._buffers["ep_agv_h"] = sentinel
        NVLSAllGatherVDispatcher._per_rank_worst_case_token_count = 8192
        InferenceAllGatherDispatcherBase._host_valid_tokens_estimate = 11
        CudaGraphManager.global_mempool = ("prefill", 0)
        _CudagraphGlobalRecord.cudagraph_inference_record.append(sentinel)
    with thread_state_scope("decode"):
        assert "ep_agv_h" not in SymmetricMemoryManager._buffers
        assert NVLSAllGatherVDispatcher._per_rank_worst_case_token_count == 2048
        assert InferenceAllGatherDispatcherBase._host_valid_tokens_estimate is None
        assert CudaGraphManager.global_mempool is None
        assert _CudagraphGlobalRecord.cudagraph_inference_record == []
    assert sentinel not in _CudagraphGlobalRecord.cudagraph_inference_record
    assert SymmetricMemoryManager._buffers.get("ep_agv_h") is not sentinel
    with thread_state_scope("prefill"):
        assert SymmetricMemoryManager._buffers["ep_agv_h"] is sentinel
        SymmetricMemoryManager.destroy()
        NVLSAllGatherVDispatcher._per_rank_worst_case_token_count = 2048
        InferenceAllGatherDispatcherBase._host_valid_tokens_estimate = None
        CudaGraphManager.global_mempool = None
        _CudagraphGlobalRecord.cudagraph_inference_record = []


def test_global_memory_buffer_is_thread_scoped(monkeypatch):
    default = parallel_state.GlobalMemoryBuffer()
    monkeypatch.setattr(parallel_state, "_GLOBAL_MEMORY_BUFFER", default)
    assert parallel_state.get_global_memory_buffer() is default
    with thread_state_scope("decode"):
        decode = parallel_state.get_global_memory_buffer()
        assert decode is not default and parallel_state.get_global_memory_buffer() is decode
    with thread_state_scope("prefill"):
        assert parallel_state.get_global_memory_buffer() not in (default, decode)
    # Resetting a state drops its buffer.
    reset_thread_state("decode")
    with thread_state_scope("decode"):
        assert parallel_state.get_global_memory_buffer() is not decode
    reset_thread_state("decode")
    reset_thread_state("prefill")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")
def test_rng_tracker_forks_cross_between_threads():
    """A thread with a state can enter and leave a fork while the thread without a state
    is inside one, as co-resident prefill and decode forwards do. Before, the two threads
    shared one tracker, and the thread that left last raised."""
    saved = random._CUDA_RNG_STATE_TRACKER, random._CUDA_RNG_STATE_TRACKER_INITIALIZED
    random.initialize_rng_tracker(inference_rng_tracker=False, force_reset=True)
    tracker = random.get_cuda_rng_tracker()
    tracker.add(random._MODEL_PARALLEL_RNG_TRACKER_NAME, 123)
    prefill_in, decode_in, prefill_out = threading.Event(), threading.Event(), threading.Event()
    errors = []

    def prefill():
        try:
            with thread_state_scope("prefill"), random.get_cuda_rng_tracker().fork():
                prefill_in.set()
                decode_in.wait(10)
        except Exception as error:
            errors.append(error)
        prefill_out.set()

    def decode():
        try:
            prefill_in.wait(10)
            with random.get_cuda_rng_tracker().fork():
                decode_in.set()
                prefill_out.wait(10)
        except Exception as error:
            errors.append(error)

    try:
        threads = [threading.Thread(target=prefill), threading.Thread(target=decode)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert not errors, errors
        assert tracker._current_state_name == "default-rng"
    finally:
        reset_thread_state("prefill")
        random._CUDA_RNG_STATE_TRACKER, random._CUDA_RNG_STATE_TRACKER_INITIALIZED = saved


def test_delete_cuda_graphs_in_a_thread_state_keeps_process_wide_graphs():
    """A thread state deletes only its own inference graphs. The training graphs and the
    other process-wide records stay."""
    training_record = ("training-runner", "fwd")
    validation_record = ("validation-runner", "fwd")
    _CudagraphGlobalRecord.cudagraph_val_record = [validation_record]
    _CudagraphGlobalRecord.cudagraph_record = [training_record]
    _CudagraphGlobalRecord.cudagraph_created = True
    try:
        with thread_state_scope("prefill"):
            _CudagraphGlobalRecord.cudagraph_inference_record = []
            delete_cuda_graphs()
            assert _CudagraphGlobalRecord.cudagraph_inference_record == []
        assert _CudagraphGlobalRecord.cudagraph_record == [training_record]
        assert _CudagraphGlobalRecord.cudagraph_val_record == [validation_record]
        assert _CudagraphGlobalRecord.cudagraph_created
    finally:
        _CudagraphGlobalRecord.cudagraph_record = []
        _CudagraphGlobalRecord.cudagraph_val_record = []
        _CudagraphGlobalRecord.cudagraph_created = False
        reset_thread_state("prefill")


def test_bounded_mxfp8_rows_setting_is_thread_scoped():
    """Each co-resident thread sets bounded MXFP8 rows for its own steps."""
    with thread_state_scope("decode"):
        InferenceMode.set_bounded_mxfp8_rows(True)
        with thread_state_scope("prefill"):
            InferenceMode.set_bounded_mxfp8_rows(False)
        assert InferenceMode.use_bounded_mxfp8_rows()
    assert not InferenceMode.use_bounded_mxfp8_rows()
    reset_thread_state("decode")
    reset_thread_state("prefill")
