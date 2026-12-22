# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Tests for a co-resident engine built through `megatron.core` alone, as an RL framework
would build it.

They compare outputs with a native engine and cover eviction under KV pressure, a weight
refit across suspend/resume, rebuilds on one model, a prefill-thread failure, and shutdown.
The GPU tests skip unless CUDA_MODULE_LOADING=EAGER is set (see `check_cuda_env`)."""

import asyncio
import gc
import os
import queue
import subprocess
import sys
import threading
import types
import weakref
from collections import deque
from contextlib import nullcontext

import pytest
import torch
import torch.distributed as dist

from megatron.core.inference.batch_dimensions_utils import (
    CUDAGraphBatchDimensionBuilder,
    InferenceBatchDimensions,
)
from megatron.core.inference.config import CoresidentConfig, InferenceConfig, KVCacheManagementMode
from megatron.core.inference.contexts.dynamic_context import BlockOverflowError
from megatron.core.inference.coresident import expert_sharing
from megatron.core.inference.coresident.engine import CoresidentDynamicInferenceEngine
from megatron.core.inference.coresident.expert_sharing import check_shareable
from megatron.core.inference.coresident.green_context import (
    green_contexts_supported,
    release_partitions,
    sm_partitions,
    whole_device_partition,
)
from megatron.core.inference.coresident.messages import Round, RoundResult, RoundStarted
from megatron.core.inference.coresident.prefill_executor import PrefillExecutor, _prefill_only_graphs
from megatron.core.inference.coresident.prefill_worker import (
    PREFILL_THREAD_STATE,
    check_cuda_env,
    check_supported,
    coresident_configs,
)
from megatron.core.inference.engine_factory import build_dynamic_inference_engine
from megatron.core.inference.engines.dynamic.loop import EngineState
from megatron.core.inference.engines.dynamic.requests import _weight_scoped_salt
from megatron.core.inference.inference_request import DynamicInferenceRequest, Status
from megatron.core.inference.sampling_params import SamplingParams
from megatron.core.inference.symmetric_memory import SymmetricMemoryManager
from megatron.core.inference.thread_state import thread_state_scope
from megatron.core.models.gpt.gpt_layer_specs import (
    get_gpt_layer_with_inference_spec,
    get_gpt_mtp_block_spec,
)
from megatron.core.models.gpt.gpt_model import GPTModel
from megatron.core.models.hybrid.hybrid_model import HybridModel
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.cuda_graphs import (
    CudaGraphManager,
    delete_cuda_graphs,
    forget_cuda_graphs,
)
from megatron.core.transformer.moe.shared_experts import SharedExpertMLP
from megatron.core.transformer.transformer_config import TransformerConfig
from tests.unit_tests.inference.engines.ssm_test_helpers import (
    hybrid_mixer_kwargs,
    hybrid_stack_spec_for,
    ssm_state_config,
)
from tests.unit_tests.test_utilities import Utils

VOCAB = 128
MAX_SEQ_LEN = 2048


def _model(model_type, mtp=False):
    common = dict(
        mtp_num_layers=1 if mtp else None,
        mtp_use_repeated_layer=mtp,
        params_dtype=torch.bfloat16,
        pipeline_dtype=torch.bfloat16,
        num_attention_heads=4,
        use_cpu_initialization=True,
        cuda_graph_impl="local",
        inference_rng_tracker=True,
        transformer_impl="inference_optimized",
        normalization="RMSNorm",
        add_bias_linear=False,
        bf16=True,
    )
    pgs = ProcessGroupCollection.use_mpu_process_groups()
    if model_type == "transformer":
        config = TransformerConfig(num_layers=2, hidden_size=64, **common)
        spec = get_gpt_layer_with_inference_spec()
        model = GPTModel(
            config=config,
            transformer_layer_spec=spec,
            position_embedding_type="none" if mtp else "learned_absolute",
            mtp_block_spec=(
                get_gpt_mtp_block_spec(config, spec, use_transformer_engine=False) if mtp else None
            ),
            vocab_size=VOCAB,
            max_sequence_length=MAX_SEQ_LEN,
            pg_collection=pgs,
        )
    else:
        config = TransformerConfig(
            num_layers=3,
            hidden_size=256,
            is_hybrid_model=True,
            **hybrid_mixer_kwargs("mamba"),
            **common,
        )
        model = HybridModel(
            config=config,
            hybrid_stack_spec=hybrid_stack_spec_for("mamba", inference_optimized=True),
            vocab_size=VOCAB,
            max_sequence_length=MAX_SEQ_LEN,
            hybrid_layer_pattern="M*-/*" if mtp else "M*-",
            pg_collection=pgs,
        )
    model = model.cuda()
    for param in model.parameters():
        param.data = param.data.to(torch.bfloat16)
    return model.eval()


def _engine(
    model, model_type, kv_mode=KVCacheManagementMode.PERSIST, buffer_size_gb=0.2, **options
):
    """Builds a co-resident engine on `model`, or a native one when `coresident=None`."""
    config = InferenceConfig(
        max_requests=4,
        max_tokens=512,
        buffer_size_gb=buffer_size_gb,
        block_size_tokens=256,
        max_sequence_length=MAX_SEQ_LEN,
        num_cuda_graphs=4,
        use_cuda_graphs_for_non_decode_steps=True,
        enable_prefix_caching=True,
        kv_cache_management_mode=kv_mode,
    )
    config.coresident = CoresidentConfig()
    for name, value in options.items():
        setattr(config, name, value)
    if model_type == "hybrid":
        config.mamba_inference_state_config = ssm_state_config(model)
        config.prefix_caching_mamba_gb = 0.1
    tokenizer = types.SimpleNamespace(vocab_size=VOCAB, detokenize=lambda tokens: "")
    return build_dynamic_inference_engine(model=model, tokenizer=tokenizer, inference_config=config)


def _native(model, model_type, kv_mode):
    """Builds a native engine with the same settings.

    It chunks long prompts, as the co-resident engine does."""
    return _engine(model, model_type, kv_mode, coresident=None, enable_chunked_prefill=True)


def _generate(engine, prompts, tokens, first_id=0):
    params = SamplingParams(
        num_tokens_to_generate=tokens,
        termination_id=-1,
        top_k=1,
        return_log_probs=True,
        skip_prompt_log_probs=True,
    )
    futures = [engine.add_request(first_id + i, prompt, params) for i, prompt in enumerate(prompts)]
    while not all(future.done() for future in futures):
        engine.step_modern()
    results = [future.result() for future in futures]
    assert all(r.status == Status.COMPLETED for r in results)
    assert all(len(r.generated_tokens) == tokens for r in results)
    return results


def _assert_same_outputs(results, reference):
    """Checks that co-resident results match a native engine's on the same weights.

    The first token's log-prob must be close. At most one request's greedy tokens may differ,
    to allow for near-ties. Wrong KV pages or state slots would change far more."""
    for result, expected in zip(results, reference, strict=True):
        assert result.generated_log_probs[0] == pytest.approx(
            expected.generated_log_probs[0], abs=0.05
        )
    matching = sum(r.generated_tokens == e.generated_tokens for r, e in zip(results, reference))
    assert matching >= len(reference) - 1


def _shutdown(engine, model_for_native=None):
    asyncio.run(engine.shutdown())
    for state in (None, PREFILL_THREAD_STATE):
        with thread_state_scope(state):
            delete_cuda_graphs()
    if model_for_native is not None:
        # Unlike a co-resident engine, a native engine built next on this model keeps the
        # earlier engine's graph runners, so drop them here.
        forget_cuda_graphs(model_for_native)


def _process_groups(module):
    """Returns the process groups held by `module`'s submodules, directly or in a collection."""
    groups = set()
    for submodule in module.modules():
        for value in vars(submodule).values():
            if isinstance(value, ProcessGroupCollection):
                values = [getattr(value, name, None) for name in value.__dataclass_fields__]
            else:
                values = [value]
            groups.update(v for v in values if isinstance(v, dist.ProcessGroup))
    return groups


def _prefill_running():
    return any(thread.name == "prefill" for thread in threading.enumerate())


def _check_decode_stream(engine):
    """Records whether each forward runs on the engine's own stream.

    (regression: decode lost its stream and deadlocked next to prefill.)"""
    on_stream = []
    forward = engine.async_forward

    async def checked_forward(*args, **kwargs):
        on_stream.append(torch.cuda.current_stream() == engine._stream)
        return await forward(*args, **kwargs)

    engine.async_forward = checked_forward
    return on_stream


@pytest.fixture
def coresident_env():
    if not green_contexts_supported() or torch.cuda.get_device_capability()[0] < 9:
        pytest.skip("requires green contexts")
    try:
        check_cuda_env()
    except RuntimeError as error:
        pytest.skip(str(error))
    Utils.initialize_model_parallel(1, 1)
    model_parallel_cuda_manual_seed(123, inference_rng_tracker=True, force_reset_rng=True)
    yield
    for state in (None, PREFILL_THREAD_STATE):
        with thread_state_scope(state):
            delete_cuda_graphs()
    Utils.destroy_model_parallel()


def _refit(model, rebind=False):
    """Changes the weights so the next tokens differ.

    With `rebind`, the output layer gets a new tensor instead of an in-place change, as some
    refits do."""
    if rebind:
        weight = model.output_layer.weight
        model.output_layer.weight = torch.nn.Parameter(-weight.detach(), requires_grad=False)
    else:
        model.output_layer.weight.neg_()
    layer_weight = next(
        p for name, p in model.named_parameters() if name.startswith("decoder.") and p.dim() == 2
    )
    layer_weight.mul_(1.5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")
@pytest.mark.parametrize("backend,k", [("torch", 0), ("flashinfer", 2)])
@torch.inference_mode()
def test_coresident_sampling_streams_across_rebuild(coresident_env, backend, k):
    """Prefill and decode use distinct random streams, even after a worker rebuild."""
    if backend == "flashinfer":
        pytest.importorskip("flashinfer")
    engine = _engine(
        _model("transformer", mtp=bool(k)),
        "transformer",
        KVCacheManagementMode.RECOMPUTE,
        sampling_backend=backend,
        num_speculative_tokens=k,
    )
    try:
        decode = engine.controller.sampling_rng
        advanced = None
        for epoch in range(2):
            controller = engine._worker.executor.controller
            assert controller._sampling_backend == backend
            prefill = controller.sampling_rng
            assert prefill.initial_seed() != decode.initial_seed()
            initial = prefill.get_state()
            before_decode = decode.get_state()
            if advanced is not None:
                assert torch.equal(advanced, initial)
            params = SamplingParams(
                num_tokens_to_generate=7,
                termination_id=-1,
                temperature=1.0,
                top_k=0,
                top_p=1.0,
                return_log_probs=True,
                skip_prompt_log_probs=True,
            )
            future = engine.add_request(epoch, [1, 2, 3], params)
            while not future.done():
                engine.step_modern()
            result = future.result()
            assert result.status == Status.COMPLETED
            assert len(result.generated_tokens) == len(result.generated_log_probs) == 7
            advanced = prefill.get_state()
            assert not torch.equal(initial, advanced)
            assert not torch.equal(before_decode, decode.get_state())
            del controller
            if epoch == 0:
                engine.suspend()
                assert engine._worker.executor is None
                engine.resume()
    finally:
        _shutdown(engine)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")
@pytest.mark.parametrize("model_type", ["transformer", "hybrid"])
@pytest.mark.parametrize(
    "kv_mode", [KVCacheManagementMode.PERSIST, KVCacheManagementMode.RECOMPUTE]
)
@torch.inference_mode()
def test_coresident_engine_matches_native_across_refit_and_rebuilds(
    model_type, kv_mode, coresident_env
):
    """Checks that native and co-resident engines built in turn on one model give the same
    outputs, before and after a refit across suspend/resume."""
    model = _model(model_type)
    # Prompts longer than a prefill step run in chunks. Repeated prefixes hit the prefix cache.
    prompts = [torch.randint(1, VOCAB, (n,)).tolist() for n in (5, 40, 300, 700, 9, 280)]
    prompts.append(prompts[3][:600])

    # Some modules hold CUDA events and streams, which cannot be copied. The prefill copy
    # must get its own.
    layer = model.decoder.layers[0]
    layer.sync_event, layer.side_stream = torch.cuda.Event(), torch.cuda.Stream(priority=-1)
    # Build native first, so the co-resident engine copies a model that holds another
    # engine's graphs.
    native = _native(model, model_type, kv_mode)
    reference = _generate(native, prompts, tokens=6)
    _shutdown(native)

    engine = _engine(model, model_type, kv_mode)
    prefill_model = engine._worker.model
    # The prefill copy shares the engine's weights but has its own process groups
    # (regression: copying a ProcessGroupCollection returned the same object).
    assert {id(p) for p in prefill_model.parameters()} == {id(p) for p in model.parameters()}
    assert not _process_groups(prefill_model) & _process_groups(model)
    # Each SM level has its own set of prefill graphs, because a graph runs on the SMs it
    # was captured on. The whole-GPU level uses the default set.
    graph_sets = {
        key[1]
        for module in prefill_model.modules()
        if isinstance(module, CudaGraphManager)
        for key in module.custom_cudagraphs_lookup_table
        if isinstance(key, tuple)
    }
    levels = engine._worker.executor.sm_levels
    assert len(levels) > 1
    assert graph_sets == {level.sm_count for level in levels[:-1]}
    copied = prefill_model.decoder.layers[0]
    assert isinstance(copied.sync_event, torch.cuda.Event)
    assert copied.sync_event is not layer.sync_event
    assert copied.side_stream != layer.side_stream and copied.side_stream.priority == -1
    on_stream = _check_decode_stream(engine)
    first = _generate(engine, prompts, tokens=6)
    _assert_same_outputs(first, reference)

    # Refit while suspended. In RECOMPUTE mode the refit rebinds the output layer, so the
    # worker must rebuild its copy. While suspended, the thread runs on the default stream.
    engine.suspend()
    assert not _prefill_running()
    assert torch.cuda.current_stream() == torch.cuda.default_stream()
    if kv_mode == KVCacheManagementMode.PERSIST and model_type == "transformer":
        # Replacing storage under a captured forward would leave decode on stale weights.
        weight = next(p for p in layer.parameters() if p.dim() == 2)
        previous = weight.data
        weight.data = previous.clone()
        try:
            with pytest.raises(RuntimeError, match="Refit captured parameters in place"):
                engine.resume()
        finally:
            weight.data = previous
        assert engine.state == EngineState.SUSPENDED
    _refit(model, rebind=kv_mode == KVCacheManagementMode.RECOMPUTE)
    if model_type == "hybrid":
        # Refit refreshes the decode model only. The prefill graphs must see
        # the updated derived weights even when no parameters were rebound.
        mixer = model.decoder.layers[0].mixer
        mixer.A_log.add_(0.5)
        mixer.refresh_cache()
        prefill_cache = copied.mixer._inference_cache
        assert prefill_cache.A_neg_exp is mixer._inference_cache.A_neg_exp
        torch.testing.assert_close(prefill_cache.A_neg_exp, -mixer.A_log.float().exp())
    engine.resume()
    assert engine._worker.model.output_layer.weight is model.output_layer.weight
    second = _generate(engine, prompts, tokens=6, first_id=len(prompts))
    assert on_stream and all(on_stream)
    assert [r.generated_tokens for r in second] != [r.generated_tokens for r in first]
    _shutdown(engine, model)
    assert not _prefill_running()

    native = _native(model, model_type, kv_mode)
    _assert_same_outputs(second, _generate(native, prompts, tokens=6))
    _shutdown(native)
    # A second co-resident engine on the same model.
    engine = _engine(model, model_type, kv_mode)
    _assert_same_outputs(_generate(engine, prompts, tokens=6), second)
    _shutdown(engine)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")
@torch.inference_mode()
def test_coresident_engine_evicts_and_reprefills(coresident_env):
    """Checks that under KV pressure the engine evicts running decodes, and the prefill
    worker recomputes them so they still finish."""
    model = _model("transformer")
    # Room for the prompts, not for every request's generated tokens at once.
    engine = _engine(model, "transformer", buffer_size_gb=0.0011)
    prompts = [torch.randint(1, VOCAB, (300,)).tolist() for _ in range(4)]
    _generate(engine, prompts, tokens=500)
    assert engine.evicted_request_count > 0
    _shutdown(engine)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")
@torch.inference_mode()
def test_full_prompt_pages_leave_room_for_decode(coresident_env):
    """Two full-page prompts must not consume the last page needed to start decode."""
    engine = _engine(_model("transformer"), "transformer")
    allocator = engine.context.kv_block_allocator
    held = allocator.allocate_memory_blocks(allocator.pool_avail - 2)
    try:
        params = SamplingParams(num_tokens_to_generate=2, termination_id=-1, top_k=1)
        size = engine.context.block_size_tokens
        futures = [
            engine.add_request(i, torch.randint(1, VOCAB, (size,)).tolist(), params)
            for i in range(2)
        ]
        for _ in range(20):
            if all(future.done() for future in futures):
                break
            engine.step_modern()
        assert all(future.done() for future in futures), (
            len(engine._prefilled),
            allocator.get_allocatable_count(),
            engine.context.total_request_count,
        )
        for future in futures:
            assert future.result().status == Status.COMPLETED
            assert len(future.result().generated_tokens) == 2
    finally:
        allocator.release_memory_blocks(held)
        _shutdown(engine)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")
@torch.inference_mode()
def test_coresident_engine_survives_a_worker_failure(coresident_env):
    """Checks that a failing prefill thread raises in the engine's step.

    Suspend still completes. It frees the failed wave's pages and requeues its prompts, and
    resume serves them."""
    model = _model("transformer")
    engine = _engine(model, "transformer")
    allocatable = engine.context.kv_block_allocator.get_allocatable_count()
    executor = engine._worker.executor

    def fail(prompts):
        raise MemoryError("injected")

    executor._prefill = fail
    params = SamplingParams(num_tokens_to_generate=4, termination_id=-1, top_k=1)
    prompts = [torch.randint(1, VOCAB, (n,)).tolist() for n in (40, 300)]
    futures = [engine.add_request(i, prompt, params) for i, prompt in enumerate(prompts)]
    with pytest.raises(RuntimeError, match="prefill thread failed"):
        for _ in range(1000):
            engine.step_modern()
    with pytest.raises(RuntimeError, match="prefill thread failed"):
        engine.suspend()
    assert engine.state == EngineState.SUSPENDED
    assert not _prefill_running()
    assert engine.pending_kv_import_count == 0
    # Re-added on resume, as a native engine's waiting requests are.
    assert list(engine.resume_request_ids) == [0, 1]
    assert engine.context.kv_block_allocator.get_allocatable_count() == allocatable
    assert torch.cuda.current_stream() == torch.cuda.default_stream()

    del executor._prefill
    engine.resume()
    while not all(future.done() for future in futures):
        engine.step_modern()
    assert all(len(future.result().generated_tokens) == 4 for future in futures)
    _shutdown(engine)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")
@torch.inference_mode()
def test_shutdown_after_planning_failure(coresident_env, monkeypatch):
    """A failed plan consumes the previous reply without starting another round."""
    engine = _engine(_model("transformer"), "transformer")

    def fail_planning():
        raise RuntimeError("injected wave planning failure")

    def unexpected_wait():
        pytest.fail("No prefill round is outstanding")

    monkeypatch.setattr(engine, "_start_wave", fail_planning)
    try:
        with pytest.raises(RuntimeError, match="injected wave planning failure"):
            _generate(engine, [[1, 2, 3]], tokens=2)
        # Fail promptly if shutdown would block on an empty answer queue.
        monkeypatch.setattr(engine, "_finish_round", unexpected_wait)
    finally:
        _shutdown(engine)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")
@torch.inference_mode()
def test_coresident_engine_holds_its_thread(coresident_env):
    """Checks that a serving engine owns its thread state's decoupled-barrier setting.

    Building another engine in that state fails while it serves, also from another thread
    without a state, since those share the setting. Suspend and shutdown give back the
    setting the state had before. (Before, any later build cleared it, and shutdown turned
    it off for every engine.)"""
    model = _model("transformer")
    SymmetricMemoryManager.set_decoupled_barriers(False)
    engine = _engine(model, "transformer")
    assert SymmetricMemoryManager.decoupled_barriers()
    with pytest.raises(ValueError, match="co-resident engine holds this thread state"):
        _native(model, "transformer", KVCacheManagementMode.PERSIST)
    errors = []

    def build_elsewhere():
        try:
            _native(model, "transformer", KVCacheManagementMode.PERSIST)
        except ValueError as error:
            errors.append(error)

    other = threading.Thread(target=build_elsewhere)
    other.start()
    other.join()
    assert errors and "holds this thread state" in str(errors[0])
    assert SymmetricMemoryManager.decoupled_barriers()
    engine.suspend()
    assert not SymmetricMemoryManager.decoupled_barriers()
    engine.resume()
    assert SymmetricMemoryManager.decoupled_barriers()
    _shutdown(engine)
    assert not SymmetricMemoryManager.decoupled_barriers()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")
@torch.inference_mode()
def test_coresident_shutdown_frees_the_prefill_copy(coresident_env):
    """Checks that shutdown drops the worker's model copy and hands its green contexts back,
    once, even if called twice. (Before, the copy lived as long as the engine object, and a
    second shutdown handed the engine's green context back again.)"""
    model = _model("transformer")
    engine = _engine(model, "transformer")
    prefill_model = weakref.ref(engine._worker.model)
    _shutdown(engine)
    _shutdown(engine)
    gc.collect()
    assert prefill_model() is None
    assert engine._worker.levels == []
    first, second = whole_device_partition(), whole_device_partition()
    assert first is not second
    release_partitions([first, second])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")
def test_shared_expert_stream_per_partition(coresident_env, monkeypatch):
    """A single host thread captures decode and multiple prefill partitions."""
    ordinary = torch.cuda.Stream()
    monkeypatch.setattr(SharedExpertMLP, "stream", ordinary)
    partitions = [whole_device_partition(), *sm_partitions([8, 16])]
    try:
        sides = []
        for partition in partitions:
            with torch.cuda.stream(partition.stream):
                side = SharedExpertMLP.inference_stream()
                assert side != partition.stream and side != ordinary
                assert side not in sides
                sides.append(side)
        for partition, side in zip(partitions, sides):
            with torch.cuda.stream(partition.stream):
                assert SharedExpertMLP.inference_stream() is side
        assert SharedExpertMLP.inference_stream() is ordinary
    finally:
        release_partitions(partitions)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")
@torch.inference_mode()
def test_coresident_engine_records_first_token_before_decode(coresident_env):
    """Checks that a prompt's first token is recorded as soon as its prefill ends.

    The request may join the decode batch in a later step. A suspend in between must not
    sample its first token again."""
    model = _model("transformer")
    engine = _engine(model, "transformer")
    # Keep prefilled prompts out of the decode batch for now.
    engine.schedule_waiting_requests = lambda: None
    params = SamplingParams(num_tokens_to_generate=4, termination_id=-1, top_k=1)
    engine.controller.tokenizer.tokenize = lambda text: list(text.encode())
    engine.controller.tokenizer.bos = 0
    prompts = ["a" * 40, torch.randint(1, VOCAB, (300,)).tolist()]
    futures = [engine.add_request(i, prompt, params) for i, prompt in enumerate(prompts)]
    for i, expected in enumerate([list(prompts[0].encode()), prompts[1]]):
        tokens = engine.get_request(i).prompt_tokens
        assert tokens.device.type == "cpu"
        assert tokens.tolist() == expected
    for _ in range(1000):
        if len(engine._prefilled) == len(prompts):
            break
        engine.step_modern()
    assert len(engine._prefilled) == len(prompts)
    first_tokens = [list(engine.get_request(i).generated_tokens) for i in range(len(prompts))]
    assert all(len(tokens) == 1 for tokens in first_tokens)
    assert all(engine.get_request(i).ttft is not None for i in range(len(prompts)))

    engine.suspend()
    # Each prompt now ends with its first token, so the token is kept, not sampled again.
    for i, tokens in enumerate(first_tokens):
        request = engine.get_request(i)
        assert request.prompt_tokens[-1].item() == tokens[0]
        assert request.sampling_params.num_tokens_to_generate == 3
    del engine.schedule_waiting_requests
    engine.resume()
    while not all(future.done() for future in futures):
        engine.step_modern()
    for future, tokens in zip(futures, first_tokens):
        assert future.result().generated_tokens[:1] == tokens
        assert len(future.result().generated_tokens) == 4
    _shutdown(engine)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")
@torch.inference_mode()
def test_coresident_engine_ends_prompt_aborted_before_decode(coresident_env):
    """Checks that a prompt aborted after its first token ends without a decode step."""
    model = _model("transformer")
    engine = _engine(model, "transformer")
    engine.schedule_waiting_requests = lambda: None
    params = SamplingParams(num_tokens_to_generate=4, termination_id=-1, top_k=1)
    future = engine.add_request(0, torch.randint(1, VOCAB, (40,)).tolist(), params)
    for _ in range(1000):
        if engine._prefilled:
            break
        engine.step_modern()
    assert engine._prefilled
    # Abort as the coordinator does.
    request = engine.get_request(0)
    request.sampling_params.num_tokens_to_generate = len(request.generated_tokens)
    del engine.schedule_waiting_requests
    engine.schedule_waiting_requests()
    assert future.done()
    assert len(future.result().generated_tokens) == 1
    assert engine.context.total_request_count == 0
    _shutdown(engine)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")
@torch.inference_mode()
def test_coresident_engine_constructed_suspended(coresident_env):
    """Checks that an engine built suspended leaves the thread on the default stream and
    starts prefill on its first resume.

    RL trainers build it this way before their first step."""
    model = _model("transformer")
    engine = _engine(model, "transformer", start_suspended=True)
    assert torch.cuda.current_stream() == torch.cuda.default_stream()
    assert not _prefill_running()
    engine.resume()
    _generate(engine, [torch.randint(1, VOCAB, (50,)).tolist()], tokens=3)
    _shutdown(engine)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")
@torch.inference_mode()
def test_retry_after_prefill_startup_failure(coresident_env, monkeypatch):
    """A failed executor build returns the thread to its caller and allows a fresh resume."""
    engine = _engine(_model("transformer"), "transformer", start_suspended=True)

    build = type(engine._worker)._build_executor

    def fail(self, context):
        # Fail after graph capture but before the worker publishes its executor.
        build(self, context)
        raise MemoryError("executor build failed")

    previous_barriers = SymmetricMemoryManager.decoupled_barriers()
    with monkeypatch.context() as patch:
        patch.setattr(type(engine._worker), "_build_executor", fail)
        with pytest.raises(MemoryError, match="executor build failed"):
            engine.resume()
    assert engine._rounds is None
    for module in engine._worker.model.modules():
        if isinstance(module, CudaGraphManager):
            assert not module.cudagraph_runners
            assert not module.custom_cudagraphs_lookup_table
    assert engine.state == EngineState.SUSPENDED
    assert torch.cuda.current_stream() == torch.cuda.default_stream()
    assert SymmetricMemoryManager.decoupled_barriers() == previous_barriers
    engine.resume()
    _generate(engine, [torch.randint(1, VOCAB, (50,)).tolist()], tokens=3)
    _shutdown(engine)
    engine_ref = weakref.ref(engine)
    del engine
    gc.collect()
    assert engine_ref() is None
    assert not _prefill_running()
    assert torch.cuda.current_stream() == torch.cuda.default_stream()


@pytest.mark.parametrize("failure", ["prefill", "decode"])
def test_a_failing_rank_fails_the_server(failure):
    """Checks that an error on one rank, in prefill or in the engine step, is logged with its
    traceback and makes the server exit.

    (regression: the error never surfaced, and the other ranks waited forever.)"""
    if torch.cuda.device_count() < 2:
        pytest.skip("requires 2 GPUs")
    if not green_contexts_supported() or torch.cuda.get_device_capability()[0] < 9:
        pytest.skip("requires green contexts")
    try:
        check_cuda_env()
    except RuntimeError as error:
        pytest.skip(str(error))
    server = os.path.join(os.path.dirname(__file__), "test_coresident_engine_ep.py")
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), *[os.pardir] * 4))
    command = [sys.executable, "-m", "torch.distributed.run", "--standalone"]
    command += ["--nproc-per-node=2", server, failure]
    environment = {**os.environ, "PYTHONPATH": root}
    environment.pop("WORLD_SIZE", None)
    result = subprocess.run(
        command, capture_output=True, text=True, timeout=600, env=environment, cwd=root
    )
    output = result.stdout + result.stderr
    assert result.returncode != 0, output[-4000:]
    assert f"RuntimeError: injected {failure} failure" in output, output[-4000:]
    assert "Traceback" in output


@pytest.mark.parametrize("failed_chunk", [None, 4, 9])
def test_abandoned_chunk_does_not_inherit_cached_prefix_across_refit(failed_chunk):
    def prompt(request_id, epoch):
        return DynamicInferenceRequest(
            request_id=request_id,
            prompt_tokens=torch.arange(17, dtype=torch.int64, device="cpu"),
            sampling_params=SamplingParams(num_tokens_to_generate=4),
            block_size_tokens=4,
            enable_prefix_caching=True,
            block_hash_salt=_weight_scoped_salt(epoch, None),
        )

    # The first chunk hit an old block and computed the second. Suspend
    # between waves. No token was sampled and no page remains pinned.
    req = prompt(1, 0)
    previous_hashes = req.precomputed_block_hashes.copy()
    req.finished_chunk_token_count = 8
    req.remaining_prompt_tokens = req.prompt_tokens[8:]
    req.num_matched_prefix_blocks = 1
    req.num_cached_tokens = 4
    released = []
    engine = types.SimpleNamespace(
        context=types.SimpleNamespace(
            chunked_prefill_request_id=-1,
            release_prefill_resources=lambda blocks, slot: released.append((blocks, slot)),
        ),
        requests={1: types.SimpleNamespace(record=[req])},
        _chunked={1: ([10, 11], None)},
        _offloaded=deque([1]),
        _prefilled=deque(),
        _wave=[],
        waiting_request_ids=deque(),
        _weight_epoch=0,
    )
    engine._release_chunked = CoresidentDynamicInferenceEngine._release_chunked.__get__(engine)
    engine.get_request = CoresidentDynamicInferenceEngine.get_request.__get__(engine)
    new_blocks = []
    if failed_chunk is not None:
        # A failed state copy on an intermediate or final continuation leaves
        # both chunks to clean up. The old pages must still have one owner.
        def fail_commit():
            raise RuntimeError("injected cache failure")

        plan = types.SimpleNamespace(chunk_length=failed_chunk, mamba_idx=None)
        engine._wave = [types.SimpleNamespace(request_id=engine._offloaded.popleft(), plan=plan)]
        new_blocks = [12] if failed_chunk == 4 else [12, 13, 14]
        engine.context.register_prefill_plan = lambda req, plan: [10, 11, *new_blocks]
        engine.context.release_prefill_plan = lambda plan: released.append((new_blocks, None))
        engine.context.mamba_slot_allocator = types.SimpleNamespace(commit_states=fail_commit)
        result = types.SimpleNamespace(decode_inputs=[[42]], scores=None, commit=())
        with pytest.raises(RuntimeError, match="injected cache failure"):
            CoresidentDynamicInferenceEngine._collect(engine, result)
    CoresidentDynamicInferenceEngine._requeue_unprefilled(engine)
    freed = [block for blocks, _ in released for block in blocks]
    assert sorted(freed) == [10, 11, *new_blocks]
    assert list(engine.waiting_request_ids) == [1]
    assert req.remaining_prompt_tokens is req.prompt_tokens
    engine._weight_epoch += 1
    CoresidentDynamicInferenceEngine._resalt_unprefilled_requests(engine)
    assert req.precomputed_block_hashes != previous_hashes
    assert req.precomputed_block_hashes == prompt(2, 1).precomputed_block_hashes
    assert req.num_cached_tokens == req.num_matched_prefix_blocks == 0


@pytest.mark.parametrize("outputs,limit", [(1, 253), (2, 252), (3, 251)])
def test_prefill_must_fit_mtp_lookahead(outputs, limit):
    context = types.SimpleNamespace(
        enable_mtp_kv_cache=True,
        num_speculative_tokens=2,
        _decode_kv_lookahead_tokens=4,
        block_size_tokens=256,
        kv_block_allocator=types.SimpleNamespace(pool_size=2),  # one usable, one dummy
    )
    engine = types.SimpleNamespace(context=context)
    request = types.SimpleNamespace(
        request_id=1,
        prompt_tokens=[1] * limit,
        sampling_params=SamplingParams(num_tokens_to_generate=outputs),
    )
    check = CoresidentDynamicInferenceEngine._unsupported_request_error
    assert check(engine, request) is None
    request.prompt_tokens.append(1)
    assert isinstance(check(engine, request), BlockOverflowError)
    context.enable_mtp_kv_cache = False
    assert check(engine, request) is None


@pytest.mark.parametrize("drafts", [0, 2])
def test_prefill_worker_omits_only_unused_decode_slots(drafts):
    dummy = InferenceBatchDimensions(4 * (drafts + 1), 0, 4)
    mixed = InferenceBatchDimensions(512, 4, 12)
    full = InferenceBatchDimensions(512, 16, 0)
    unaligned = InferenceBatchDimensions(256, 2, 14)
    # Without decode slots, one of the four synthetic prompts would fill its context.
    at_limit = InferenceBatchDimensions(1024, 4, 12)
    original = [at_limit, full, mixed, unaligned, dummy]
    graphs = _prefill_only_graphs(original, 4, 256, drafts)
    compact = InferenceBatchDimensions(512, 4, 0)
    assert graphs == [at_limit, full, compact, unaligned, dummy]
    assert mixed.decode_req_count == 12
    assert _prefill_only_graphs(original + [compact], 4, 256, drafts) == graphs

    def match(table, prompts):
        return CUDAGraphBatchDimensionBuilder.match_graph_config(
            InferenceBatchDimensions(512, prompts, 0),
            table,
            match_ep_token_counts=False,
            num_speculative_tokens=drafts,
        )

    for prompts in (1, 4):
        assert match(original, prompts) == mixed
        assert match(graphs, prompts) == compact
    assert match(graphs, 5) == match(original, 5) == full


def test_worker_chunking_applies_to_both_contexts():
    config = InferenceConfig(max_requests=4, max_tokens=512, enable_chunked_prefill=False)
    decode, prefill = coresident_configs(config)
    assert decode.enable_chunked_prefill and prefill.enable_chunked_prefill
    assert not config.enable_chunked_prefill


def test_prefill_vote_clears_peer_work_between_rounds(monkeypatch):
    """An empty round after a remote prefill must not replay the previous vote."""
    rounds, answers = queue.SimpleQueue(), queue.SimpleQueue()
    rounds.put(Round([], 0, 0))
    rounds.put(Round([], 1, 0))
    rounds.put(None)
    votes = []

    def reduce(flags, op, group):
        assert op == dist.ReduceOp.MAX and flags.device.type == "cpu"
        votes.append(flags.tolist())
        if len(votes) == 1:
            # The peer has prompts and requests the whole GPU. Local decode
            # still limits the joint forward to the smaller partition.
            flags.copy_(torch.tensor([1, 1, 0, 73]))

    monkeypatch.setattr(dist, "all_reduce", reduce)
    monkeypatch.setattr(torch.cuda, "stream", nullcontext)
    executor = types.SimpleNamespace(
        lockstep_group=object(),
        sm_levels=[types.SimpleNamespace(sm_count=48), types.SimpleNamespace(stream=None)],
        controller=types.SimpleNamespace(dummy_forward=lambda: None),
        context=types.SimpleNamespace(),
        _reset_rows=lambda step: step(),
        _wait_for_forward=lambda: None,
    )
    PrefillExecutor.run(executor, rounds, answers, None)
    assert votes == [[0, 1, 0, 0], [0, 1, -1, 0], [0, 0, -1, 0]]
    assert answers.get_nowait() == RoundResult()
    assert answers.get_nowait() == RoundStarted(0)
    assert answers.get_nowait().tokens == 73
    assert answers.get_nowait() == RoundResult()
    assert answers.empty()


def test_decode_only_rank_limits_a_peers_prefill():
    """An empty local wave must still protect decode from a peer's full-device forward."""
    sent = []
    levels = [types.SimpleNamespace(sm_count=n) for n in (48, 96, 152)]
    worker = types.SimpleNamespace(
        executor=types.SimpleNamespace(sm_levels=levels),
        start=lambda *_: (types.SimpleNamespace(put=sent.append), None),
    )
    engine = types.SimpleNamespace(
        _ready=types.SimpleNamespace(record=lambda: None),
        _worker=worker,
        _prefill_levels=None,
        context=types.SimpleNamespace(total_request_count=1),
        waiting_request_ids=[],
        _wave=[],
        _prefilled=deque(),
        _offloaded=deque(),
        state=EngineState.RUNNING,
        _finish_round=lambda: None,
        _start_wave=lambda: 0,
    )
    CoresidentDynamicInferenceEngine._start_prefill(engine)
    for count in (1, 0, 2):
        engine.context.total_request_count = count
        engine._round_done = True
        CoresidentDynamicInferenceEngine._exchange_prefill(engine, evicted=0)
    assert [r.level for r in sent] == [0, 2, 0]
    assert all(not r.prompts and not r.tokens for r in sent)
    assert sent[0] is sent[2]

    # A first token is ready, but admission to the next decode step is still pending.
    engine.context.total_request_count = 0
    engine._finish_round = lambda: engine._prefilled.append(1)
    engine._round_done = True
    CoresidentDynamicInferenceEngine._exchange_prefill(engine, evicted=0)
    assert sent[-1] is engine._decode_only_round

    # Protect that step even when this rank has its own next wave.
    engine._finish_round = lambda: None
    engine._wave = [object()]
    engine._start_wave = lambda: 128
    engine._round_done = True
    CoresidentDynamicInferenceEngine._exchange_prefill(engine, evicted=0)
    assert sent[-1].level < engine._empty_round.level
    assert sent[-1].tokens == 128


def test_rejects_unsupported_configurations():
    pgs = types.SimpleNamespace(**{name: _Group(1) for name in ("tp", "ep", "pp", "expt_tp")})
    supported = types.SimpleNamespace(
        batch_invariant_mode=False,
        cuda_graph_impl="local",
        batch_invariant_tp_shards=None,
        moe_ep_invariant_combine=False,
        transformer_impl="inference_optimized",
        inference_disable_triton_nvls_kernels=False,
        inference_moe_token_dispatcher_type="nvls",
        moe_shared_expert_overlap=False,
        num_moe_experts=8,
        moe_enable_routing_replay=False,
    )
    config = InferenceConfig(enable_prefix_caching=True)
    check_supported(supported, config, pgs)
    speculative = InferenceConfig(enable_prefix_caching=True, num_speculative_tokens=2)
    check_supported(supported, speculative, pgs)
    parallel = types.SimpleNamespace(**{**vars(pgs), "ep": _Group(2)})
    with pytest.raises(ValueError, match="local CUDA graphs"):
        check_supported(supported, speculative, parallel)
    speculative.num_cuda_graphs = 4
    check_supported(supported, speculative, parallel)
    with pytest.raises(ValueError, match="transformer_impl='inference_optimized'"):
        check_supported(
            types.SimpleNamespace(**{**vars(supported), "transformer_impl": "local"}), config, pgs
        )
    overlapped = types.SimpleNamespace(**{**vars(supported), "moe_shared_expert_overlap": True})
    check_supported(overlapped, speculative, parallel)
    for change in (
        dict(batch_invariant_mode=True),
        dict(batch_invariant_tp_shards=2),
        dict(moe_ep_invariant_combine=True),
    ):
        with pytest.raises(ValueError, match="invariant"):
            check_supported(types.SimpleNamespace(**{**vars(supported), **change}), config, pgs)
    with pytest.raises(ValueError, match="prefix caching"):
        check_supported(supported, InferenceConfig(enable_prefix_caching=False), pgs)
    for name in ("pp", "expt_tp"):
        with pytest.raises(ValueError, match="parallelism of 1"):
            parallel = types.SimpleNamespace(**{**vars(pgs), name: _Group(2)})
            check_supported(supported, config, parallel)
    # With tensor or expert parallelism every collective must run in symmetric memory.
    for name in ("ep", "tp"):
        parallel = types.SimpleNamespace(**{**vars(pgs), name: _Group(2)})
        check_supported(supported, config, parallel)
        with pytest.raises(ValueError, match="symmetric-memory collectives"):
            disabled = {**vars(supported), "inference_disable_triton_nvls_kernels": True}
            check_supported(types.SimpleNamespace(**disabled), config, parallel)
    # MoE models use the NVLS token dispatcher at every parallelism.
    with pytest.raises(ValueError, match="NVLS MoE token dispatcher"):
        nccl = {**vars(supported), "inference_moe_token_dispatcher_type": "nccl"}
        check_supported(types.SimpleNamespace(**nccl), config, pgs)
    tensor_parallel = types.SimpleNamespace(**{**vars(pgs), "tp": _Group(2)})
    # A dense model has no token dispatcher.
    dense = dict(num_moe_experts=None, inference_moe_token_dispatcher_type="nccl")
    check_supported(types.SimpleNamespace(**{**vars(supported), **dense}), config, tensor_parallel)
    with pytest.raises(ValueError, match="routing replay"):
        check_supported(
            types.SimpleNamespace(**{**vars(supported), "moe_enable_routing_replay": True}),
            config,
            tensor_parallel,
        )

    # Groups wider than 32 ranks are allowed. Green contexts already need PyTorch 2.12,
    # whose symmetric-memory barrier reaches every rank.
    for name in ("ep", "tp"):
        check_supported(supported, config, types.SimpleNamespace(**{**vars(pgs), name: _Group(64)}))
    # Prefill may run at an expert-parallel size that divides decode's.
    decode_ep4 = types.SimpleNamespace(**{**vars(pgs), "ep": _Group(4)})
    for size in (1, 2, 4):
        check_supported(supported, config, decode_ep4, size)
    for size, message in ((8, "between 1 and"), (0, "between 1 and"), (3, "must divide")):
        with pytest.raises(ValueError, match=message):
            check_supported(supported, config, decode_ep4, size)
    with pytest.raises(ValueError, match="MoE model"):
        dense_model = types.SimpleNamespace(**{**vars(supported), "num_moe_experts": None})
        check_supported(dense_model, config, decode_ep4, 2)
    # Only BF16 expert weights can be shared.
    for formats in (dict(_uses_mxfp8_weights=True), dict(_nvfp4_weights=object())):
        module = types.SimpleNamespace(
            **{"_uses_mxfp8_weights": False, "_nvfp4_weights": None, **formats}
        )
        with pytest.raises(ValueError, match="not built yet"):
            check_shareable(module)


def test_expert_sharing_checks_every_layer_before_sharing(monkeypatch):
    """Checks that an unsupported expert layer is rejected before any layer is changed.

    (regression: the check ran layer by layer, so earlier layers were already changed.)"""

    def layer(**formats):
        attributes = dict(
            build_inference_weights=lambda: None,
            _uses_mxfp8_weights=False,
            _nvfp4_weights=None,
            _EXPERT_WEIGHT_GROUPS=(("linear_fc1", "_fc1_weight"),),
            _fc1_weight=torch.zeros(2, 4, 4),
        )
        return types.SimpleNamespace(**{**attributes, **formats})

    supported, unsupported = layer(), layer(_uses_mxfp8_weights=True)
    stack = supported._fc1_weight
    monkeypatch.setattr(expert_sharing, "_grouped_experts", lambda model: [supported, unsupported])
    with pytest.raises(ValueError, match="not built yet"):
        expert_sharing.share_experts(model=None, block=_Group(2))
    assert supported._fc1_weight is stack


def test_widen_experts_rejects_experts_that_were_not_shared():
    """Checks that `widen_experts` raises on a MoE layer whose experts were not shared.

    (regression: this was a bare assert, which `python -O` removes.)"""
    from megatron.core.transformer.moe.moe_layer import MoELayer

    layer = MoELayer.__new__(MoELayer)
    torch.nn.Module.__init__(layer)
    layer.config = types.SimpleNamespace(num_moe_experts=8)
    layer.experts = types.SimpleNamespace(num_local_experts=2)
    model = torch.nn.Module()
    model.add_module("moe", layer)
    pg_collection = types.SimpleNamespace(ep=None)
    with pytest.raises(ValueError, match="grouped inference experts"):
        expert_sharing.widen_experts(model, [], pg_collection)


class _Group:
    def __init__(self, size):
        self._size = size

    def size(self):
        return self._size


def test_rejects_multimodal_models():
    wrapper = types.SimpleNamespace(supports_image=True, supports_video=False, supports_audio=False)
    controller = types.SimpleNamespace(inference_wrapped_model=wrapper)
    released = []
    worker = types.SimpleNamespace(close=lambda: released.append(True))
    with pytest.raises(ValueError, match="text-only"):
        CoresidentDynamicInferenceEngine(controller, context=None, prefill_worker=worker)
    assert released == [True]


@pytest.mark.parametrize("model_type", ["transformer", "hybrid"])
def test_coresident_speculation(coresident_env, model_type):
    model = _model(model_type, mtp=True)
    # The 1024-token prompt fills two 512-token waves. Its final MTP commit
    # needs the carried hidden state even when there are no padding rows.
    lengths = (1024, 255, 256, 513, 17)
    prompts = [torch.randint(1, VOCAB, (n,)).tolist() for n in lengths]
    native = _native(model, model_type, KVCacheManagementMode.PERSIST)
    reference = _generate(native, prompts, tokens=7)
    _shutdown(native, model)
    engine = _engine(
        model,
        model_type,
        num_speculative_tokens=2,
        mtp_layer_type_list=["*"] if model_type == "hybrid" else None,
    )
    try:
        assert engine.context.enable_mtp_kv_cache
        for batch in range(2):
            results = _generate(engine, prompts, tokens=7, first_id=batch * len(prompts))
            assert [r.generated_tokens for r in results] == [r.generated_tokens for r in reference]
            for r in results:
                assert len(r.generated_log_probs) == 7
                assert r.acceptance_step_lengths[0] == 1
                assert sum(r.acceptance_step_lengths) == len(r.generated_tokens)
            assert torch.all(engine._spec_tokens_proposed_per_pos > 0)
    finally:
        _shutdown(engine)
