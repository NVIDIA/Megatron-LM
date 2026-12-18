# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Tests for co-resident engines in an expert- and tensor-parallel group, served by the
coordinator.

The serving tests serve requests, pause, suspend, resume and stop, and check that no NCCL
collective runs while serving. One of them uses the training RNG tracker. The sharing test
runs prefill at a smaller expert-parallel size that shares decode's experts, through a
refit.

Run with torchrun on 2 or more GPUs. The tests skip unless CUDA_MODULE_LOADING=EAGER is set
(see `check_cuda_env`).
"""

import asyncio
import contextlib
import sys
import threading
from unittest import mock

import pytest
import torch
import torch.distributed as dist
import zmq

from megatron.core.activations import squared_relu
from megatron.core.inference.config import (
    CoresidentConfig,
    CudaGraphSizingDistribution,
    InferenceConfig,
)
from megatron.core.inference.coresident.engine import (
    CoresidentDynamicInferenceEngine,
    serving_engine,
)
from megatron.core.inference.coresident.green_context import green_contexts_supported
from megatron.core.inference.coresident.prefill_worker import PREFILL_THREAD_STATE, check_cuda_env
from megatron.core.inference.engine_factory import build_dynamic_inference_engine
from megatron.core.inference.engines.async_zmq_communicator import AsyncZMQCommunicator
from megatron.core.inference.engines.dynamic.loop import EngineState
from megatron.core.inference.inference_client import InferenceClient
from megatron.core.inference.inference_request import Status
from megatron.core.inference.sampling_params import SamplingParams
from megatron.core.inference.symmetric_memory import SymmetricMemoryManager
from megatron.core.inference.thread_state import thread_state_scope
from megatron.core.models.gpt.gpt_layer_specs import (
    get_gpt_layer_with_inference_spec,
    get_gpt_mtp_block_spec,
)
from megatron.core.models.gpt.gpt_model import GPTModel
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel import mappings
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.cuda_graphs import delete_cuda_graphs, forget_cuda_graphs
from megatron.core.transformer.moe.experts import InferenceGroupedMLP
from megatron.core.transformer.moe.token_dispatcher_inference import NVLSAllGatherVDispatcher
from megatron.core.transformer.transformer_config import TransformerConfig
from tests.unit_tests.inference.test_data_parallel_inference_coordinator import DummyTokenizer
from tests.unit_tests.test_utilities import Utils

# A large vocabulary makes the logits all-gather bigger than a decode step's activations,
# so the symmetric buffer must be sized for the logits too.
VOCAB = 65536
MAX_SEQ_LEN = 2048


def _model(tp, num_experts=4, inference_rng_tracker=True, mtp=False, overlap=False):
    # Every EP rank needs a whole number of experts, including on eight-GPU CI.
    num_experts = -(-num_experts // Utils.world_size) * Utils.world_size
    # A training run with local CUDA graphs, such as Megatron-RL's, uses the training tracker
    # with graph-safe RNG states.
    model_parallel_cuda_manual_seed(
        123,
        inference_rng_tracker=inference_rng_tracker,
        use_cudagraphable_rng=not inference_rng_tracker,
        force_reset_rng=True,
    )
    config = TransformerConfig(
        num_layers=2,
        mtp_num_layers=1 if mtp else None,
        mtp_use_repeated_layer=mtp,
        hidden_size=128,
        num_attention_heads=4,
        # Fewer query groups than tensor-parallel ranks, so attention gathers its projection.
        num_query_groups=1,
        num_moe_experts=num_experts,
        moe_ffn_hidden_size=128,
        moe_shared_expert_intermediate_size=128,
        moe_shared_expert_overlap=overlap,
        moe_router_topk=2,
        moe_grouped_gemm=True,
        moe_router_dtype="fp32",
        tensor_model_parallel_size=tp,
        sequence_parallel=tp > 1,
        expert_model_parallel_size=Utils.world_size,
        expert_tensor_parallel_size=1,
        transformer_impl="inference_optimized",
        inference_moe_token_dispatcher_type="nvls",
        inference_grouped_gemm_backend="torch",
        activation_func=squared_relu,
        normalization="RMSNorm",
        add_bias_linear=False,
        params_dtype=torch.bfloat16,
        pipeline_dtype=torch.bfloat16,
        bf16=True,
        use_cpu_initialization=True,
        cuda_graph_impl="local",
        inference_rng_tracker=inference_rng_tracker,
    )
    spec = get_gpt_layer_with_inference_spec(num_experts=num_experts)
    model = GPTModel(
        config=config,
        transformer_layer_spec=spec,
        position_embedding_type="none" if mtp else "learned_absolute",
        mtp_block_spec=(
            get_gpt_mtp_block_spec(config, spec, use_transformer_engine=False) if mtp else None
        ),
        vocab_size=VOCAB,
        max_sequence_length=MAX_SEQ_LEN,
        pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
    )
    return model.cuda().eval()


def _engine(model, native=False, prefill_ep=None):
    """Builds a co-resident engine on `model` with prefill at expert-parallel size
    `prefill_ep`, or a native engine when `native` is set.

    The native engine pads and chunks prompts the way co-resident prefill does. Padding
    changes the last bits of the output when tensor parallelism is above 1."""
    config = InferenceConfig(
        num_speculative_tokens=2 if model.config.mtp_num_layers else 0,
        max_requests=8,
        max_tokens=512,
        buffer_size_gb=0.2,
        block_size_tokens=256,
        max_sequence_length=MAX_SEQ_LEN,
        num_cuda_graphs=16 if native else 4,
        cuda_graph_sizing_distribution=(
            CudaGraphSizingDistribution.LINEAR if native else CudaGraphSizingDistribution.HYBRID
        ),
        use_cuda_graphs_for_non_decode_steps=True,
        enable_prefix_caching=True,
        coresident=None if native else CoresidentConfig(prefill_expert_parallel_size=prefill_ep),
        enable_chunked_prefill=native,
        # Tests run without binding ranks to GPU-local CPUs.
        require_gpu_local_cpu_affinity=False,
    )
    # The coordinator process gets a copy of the tokenizer.
    tokenizer = DummyTokenizer(vocab_size=VOCAB)
    return build_dynamic_inference_engine(model=model, tokenizer=tokenizer, inference_config=config)


async def _serve(client, prompts):
    params = SamplingParams(
        num_tokens_to_generate=8,
        termination_id=-1,
        top_k=1,
        return_log_probs=True,
        skip_prompt_log_probs=True,
    )
    futures = [client.add_request(prompt=prompt, sampling_params=params) for prompt in prompts]
    results = await asyncio.wait_for(asyncio.gather(*futures), timeout=120)
    assert all(result["status"] == Status.COMPLETED.name for result in results)
    return results


@contextlib.contextmanager
def _count_nccl_collectives(counts, serving):
    """Counts collectives that either thread issues on non-gloo groups while `serving` is set.

    Collectives captured into a CUDA graph count at any time, since the graph replays them
    every step."""

    def counting(name, real):
        def wrapped(*args, **kwargs):
            group = kwargs.get("group") or next(
                (a for a in args if isinstance(a, dist.ProcessGroup)), None
            )
            if dist.get_backend(group) != "gloo" and (
                serving.is_set() or torch.cuda.is_current_stream_capturing()
            ):
                counts[name] = counts.get(name, 0) + 1
            return real(*args, **kwargs)

        return wrapped

    targets = [
        (dist, n)
        for n in (
            "all_reduce",
            "all_gather_into_tensor",
            "all_gather",
            "reduce_scatter_tensor",
            "all_to_all_single",
            "broadcast",
        )
    ]
    targets += [(mappings, "dist_all_gather_func"), (mappings, "dist_reduce_scatter_func")]
    with contextlib.ExitStack() as stack:
        for owner, name in targets:
            stack.enter_context(
                mock.patch.object(owner, name, counting(name, getattr(owner, name)))
            )
        yield


@pytest.fixture(params=[1, 2], ids=["tp1", "tp2"])
def expert_parallel_env(request):
    tp = request.param
    if Utils.world_size < 2 or Utils.world_size % tp:
        pytest.skip("requires 2 or more GPUs (torchrun), divisible by the TP size")
    if not green_contexts_supported() or torch.cuda.get_device_capability()[0] < 9:
        pytest.skip("requires green contexts")
    try:
        check_cuda_env()
    except RuntimeError as error:
        pytest.skip(str(error))
    Utils.initialize_model_parallel(
        tp, 1, expert_model_parallel_size=Utils.world_size, expert_tensor_parallel_size=1
    )
    yield tp
    delete_cuda_graphs()
    NVLSAllGatherVDispatcher._delete_buffers()
    SymmetricMemoryManager.destroy()
    Utils.destroy_model_parallel()


async def _run(engine, drive):
    """Serves `engine` under a coordinator while `drive(client, communicator)` runs on every
    rank and stops it.

    `client` is None except on rank 0. Returns `drive`'s result."""
    context = zmq.Context()
    communicator = AsyncZMQCommunicator(context, process_group=None)
    client = None
    try:
        address = await engine.start_listening_to_data_parallel_coordinator()
        await asyncio.wait_for(communicator.all_reduce_max(1), timeout=60)
        if torch.distributed.get_rank() == 0:
            client = InferenceClient(address)
            client.start()
        result = await drive(client, communicator)
        await asyncio.wait_for(engine.engine_loop_task, timeout=120)
        assert engine.state == EngineState.STOPPED
        return result
    finally:
        if client is not None:
            client.stop()
        communicator.close()
        context.term()


async def _stop(engine, client):
    client.pause_engines()
    await asyncio.wait_for(engine.wait_until(EngineState.PAUSED), timeout=60)
    client.stop_engines()


async def _serve_one_by_one(client, prompts):
    """Serves each prompt alone, so every engine computes the same batches."""
    return [(await _serve(client, [prompt]))[0] for prompt in prompts]


def _serve_and_stop(engine, prompts):
    """Returns a `_run` drive that serves `prompts` one by one, then stops."""

    async def drive(client, communicator):
        if client is None:
            return None
        results = await _serve_one_by_one(client, prompts)
        await _stop(engine, client)
        return results

    return drive


def _prompts():
    # Prompts of different lengths, some longer than a prefill wave. The ranks' waves then
    # differ, and idle ranks join their peers' rounds with dummy forwards.
    return [torch.randint(1, VOCAB, (n,)).tolist() for n in (5, 700, 40, 300, 9, 1200, 64, 280)]


@pytest.mark.internal
def test_coresident_expert_parallel_serving(expert_parallel_env):
    asyncio.run(_serve_expert_parallel(expert_parallel_env))


@pytest.mark.internal
def test_coresident_serving_with_the_training_rng_tracker(expert_parallel_env):
    """Checks serving with the training RNG tracker, which Megatron-RL uses.

    At TP>1 every forward forks the tracker, and the two threads' forwards overlap. (Before,
    both threads shared one tracker, and the one that left its fork last raised.)"""
    if expert_parallel_env == 1:
        pytest.skip("forwards fork the RNG tracker only with sequence parallelism (TP>1)")
    asyncio.run(_serve_expert_parallel(expert_parallel_env, inference_rng_tracker=False))


@pytest.mark.internal
def test_coresident_mtp_serving(expert_parallel_env):
    asyncio.run(_serve_expert_parallel(expert_parallel_env, mtp=True))


@pytest.mark.internal
@pytest.mark.parametrize("mtp", [False, True])
def test_coresident_shared_expert_overlap(expert_parallel_env, mtp):
    asyncio.run(_serve_expert_parallel(expert_parallel_env, mtp=mtp, overlap=True))


async def _serve_expert_parallel(tp, inference_rng_tracker=True, mtp=False, overlap=False):
    model = _model(tp, inference_rng_tracker=inference_rng_tracker, mtp=mtp, overlap=overlap)
    nccl_calls = {}
    serving = threading.Event()
    with _count_nccl_collectives(nccl_calls, serving):
        engine = _engine(model)
        assert isinstance(engine, CoresidentDynamicInferenceEngine)
        # Both threads' collectives run in symmetric memory with decoupled barriers.
        assert SymmetricMemoryManager.decoupled_barriers()

        async def drive(client, communicator):
            serving.set()
            if client is None:
                return
            prompts = _prompts()
            await _serve(client, prompts)
            client.pause_engines()
            await asyncio.wait_for(engine.wait_until(EngineState.PAUSED), timeout=60)
            client.suspend_engines()
            await asyncio.wait_for(engine.wait_until(EngineState.SUSPENDED), timeout=60)
            # While suspended, the engine loop keeps scheduling, but the thread stays free:
            # default stream, normal barriers, no engine holding the thread state.
            await asyncio.sleep(0.05)
            assert serving_engine() is None
            assert not SymmetricMemoryManager.decoupled_barriers()
            assert torch.cuda.current_stream() == torch.cuda.default_stream()
            client.resume_engines()
            await asyncio.wait_for(engine.wait_until(EngineState.RESUMED), timeout=120)
            client.unpause_engines()
            await asyncio.wait_for(engine.wait_until(EngineState.RUNNING), timeout=60)
            # The same prompts again, now hitting the prefix cache.
            await _serve(client, prompts)
            serving.clear()
            await _stop(engine, client)

        await _run(engine, drive)
        serving.clear()
    # An NCCL collective could spin on SMs the other thread needs (see `check_supported`).
    assert not nccl_calls, nccl_calls


def _assert_same_outputs(results, reference):
    """Checks that results match a native engine's on the same weights.

    Each prompt's first token and its log-prob must match. Wrong expert weights change about
    half of the first tokens."""
    for result, expected in zip(results, reference, strict=True):
        assert result["generated_tokens"][0] == expected["generated_tokens"][0]
        assert result["generated_log_probs"][0] == pytest.approx(
            expected["generated_log_probs"][0], abs=0.01
        )


def _grouped_experts(model):
    return [m for m in model.modules() if isinstance(m, InferenceGroupedMLP)]


def _assert_experts_shared(model, prefill_model, shared=True):
    """Checks that each prefill expert stack holds the current experts of the decode ranks
    it covers.

    With `shared`, each decode stack and per-expert weight is a view into the prefill stacks.
    Otherwise, as after shutdown, decode holds its own stacks."""
    prefill_ep = prefill_model.decoder.layers[0].mlp.ep_group
    replicas = Utils.world_size // prefill_ep.size()
    for decode, prefill in zip(
        _grouped_experts(model), _grouped_experts(prefill_model), strict=True
    ):
        assert prefill.num_local_experts == replicas * decode.num_local_experts
        for linear_name, stack_name in decode._EXPERT_WEIGHT_GROUPS:
            mine, superset = getattr(decode, stack_name), getattr(prefill, stack_name)
            count = mine.shape[0]
            rows = superset.narrow(0, torch.distributed.get_rank() % replicas * count, count)
            assert (mine.data_ptr() == rows.data_ptr()) == shared and mine.shape == rows.shape
            for i in range(count):
                weight = getattr(getattr(decode, linear_name), f"weight{i}")
                assert weight.data_ptr() == mine[i].data_ptr()
            every = mine.new_empty((Utils.world_size * count, *mine.shape[1:]))
            torch.distributed.all_gather_into_tensor(every, mine)
            held = every.narrow(0, prefill_ep.rank() * len(superset), len(superset))
            assert torch.equal(superset, held)


def _refit_experts(model):
    """Changes every rank's decode experts in place, as a refit does."""
    with torch.no_grad():
        for module in _grouped_experts(model):
            for i in range(module.num_local_experts):
                getattr(module.linear_fc1, f"weight{i}").mul_(-1.5)


def _release_graphs(model):
    """Frees an engine's graphs on `model` before the next engine on it captures."""
    for state in (None, PREFILL_THREAD_STATE):
        with thread_state_scope(state):
            delete_cuda_graphs()
    forget_cuda_graphs(model)


@pytest.mark.internal
def test_coresident_prefill_expert_parallel_shares_experts(expert_parallel_env):
    """Checks that prefill at half the decode expert-parallel size uses decode's experts,
    stored once.

    Outputs match a native engine's before and after a refit while suspended."""
    asyncio.run(_serve_prefill_expert_parallel(expert_parallel_env))


async def _serve_prefill_expert_parallel(tp):
    model = _model(tp, num_experts=8)
    prompts = [torch.randint(1, VOCAB, (n,)).tolist() for n in (5, 40, 9, 300, 120, 700)]
    native = _engine(model, native=True)
    reference = await _run(native, _serve_and_stop(native, prompts))
    _release_graphs(model)

    prefill_ep = Utils.world_size // 2
    engine = _engine(model, prefill_ep=prefill_ep)
    prefill_model = engine._worker.model
    assert prefill_model.decoder.layers[0].mlp.ep_group.size() == prefill_ep
    _assert_experts_shared(model, prefill_model)

    async def serve_refit_serve(client, communicator):
        first = second = None
        if client is not None:
            first = await _serve_one_by_one(client, prompts)
            client.pause_engines()
            await asyncio.wait_for(engine.wait_until(EngineState.PAUSED), timeout=60)
            client.suspend_engines()
        await asyncio.wait_for(engine.wait_until(EngineState.SUSPENDED), timeout=60)
        # Shared expert stacks must be refit in place, because decode's CUDA graphs point at
        # them. Rebinding one raises.
        decode_experts = _grouped_experts(model)[0]
        stack = decode_experts._fc1_weight
        if dist.get_rank() == 0:
            decode_experts._fc1_weight = stack.clone()
        with pytest.raises(RuntimeError, match="refit them in place"):
            engine._worker.refit()
        decode_experts._fc1_weight = stack
        _refit_experts(model)
        # Every rank refits before any rank resumes.
        await asyncio.wait_for(communicator.all_reduce_max(1), timeout=60)
        if client is not None:
            client.resume_engines()
            await asyncio.wait_for(engine.wait_until(EngineState.RESUMED), timeout=120)
            client.unpause_engines()
            await asyncio.wait_for(engine.wait_until(EngineState.RUNNING), timeout=60)
            second = await _serve_one_by_one(client, prompts)
            await _stop(engine, client)
        return first, second

    first, second = await _run(engine, serve_refit_serve)
    # Resume gathered the refit experts from the peer ranks. Shutdown gave decode its own
    # experts back.
    _assert_experts_shared(model, prefill_model, shared=False)
    _release_graphs(model)

    native = _engine(model, native=True)
    after = await _run(native, _serve_and_stop(native, prompts))
    if torch.distributed.get_rank() == 0:
        _assert_same_outputs(first, reference)
        _assert_same_outputs(second, after)
        assert [r["generated_tokens"] for r in second] != [r["generated_tokens"] for r in first]


def _serve_while_rank_1_fails(failure):
    """Serves under the coordinator (TP2, EP2) while rank 1 fails in prefill or in the
    engine step.

    Rank 1 is not its group's model-parallel coordinator. `test_a_failing_rank_fails_the_server`
    in test_coresident_engine.py runs this as a script with torchrun."""
    Utils.initialize_model_parallel(
        2, 1, expert_model_parallel_size=2, expert_tensor_parallel_size=1
    )
    engine = _engine(_model(2))

    def fail(*args):
        raise RuntimeError(f"injected {failure} failure")

    if dist.get_rank() == 1:
        if failure == "prefill":
            engine._worker.executor._prefill = fail
        else:
            engine._collect = fail

    async def serve():
        communicator = AsyncZMQCommunicator(zmq.Context(), process_group=None)
        address = await engine.start_listening_to_data_parallel_coordinator()
        await asyncio.wait_for(communicator.all_reduce_max(1), timeout=60)
        if dist.get_rank() == 0:
            client = InferenceClient(address)
            client.start()
            await _serve(client, [torch.randint(1, VOCAB, (n,)).tolist() for n in (5, 700, 40)])
        await engine.engine_loop_task

    asyncio.run(serve())


if __name__ == "__main__":
    _serve_while_rank_1_fails(sys.argv[1])
