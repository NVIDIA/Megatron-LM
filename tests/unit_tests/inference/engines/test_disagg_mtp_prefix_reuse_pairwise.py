# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Disaggregated decode reuses cached prompt blocks under the MTP draft rule.

With the MTP KV cache, the MTP head's draft KV lives in an extra layer plane of the KV cache, and a
block's final draft slot pairs the block's last token with the token after the block, which the
block hash does not cover. The decode engine may take a cached block for an imported prompt only
while that following token matches the prompt's (the rule local prefix matching follows);
otherwise it imports the prefill's copy and keeps it, and every block after it, private.

Prefill on one model group, hand off, decode on another, on a dense (attention + MLP) model with a
repeated MTP attention head. Prompts share a cached prefix with an earlier prompt: one
continuing like the earlier prompt (it reuses the blocks an earlier import published), one ending
exactly on a block boundary, one whose boundary draft slot differs (followed by more blocks), and
the diverging prompt again. Every imported or reused prompt page, the MTP draft plane included,
equals the prefill's bytes; tokens, log-probs, tokens per step and every draft forward's MTP
logits equal aggregated serving bit for bit. BF16 and MCore MXFP8 (inference-optimized layers,
MXFP8 weight storage), TP1 and TP2 with sequence parallelism, eager and CUDA graphs.
"""

import asyncio
import gc
import time
import types
from contextlib import contextmanager
from dataclasses import dataclass

import pytest
import torch
import torch.distributed as dist
import zmq
from transformer_engine.pytorch.fp8 import check_mxfp8_support

from megatron.core import parallel_state
from megatron.core.fp8_utils import get_fp8_context
from megatron.core.inference import utils as inference_utils
from megatron.core.inference.config import InferenceConfig
from megatron.core.inference.contexts import DynamicInferenceContext
from megatron.core.inference.disaggregation.engine import StateHandoffDynamicInferenceEngine
from megatron.core.inference.model_inference_wrappers.gpt.gpt_inference_wrapper import (
    GPTInferenceWrapper,
)
from megatron.core.inference.quantization.mxfp8_tensor import MXFP8Tensor
from megatron.core.inference.quantization.utils import quantize_model_to_mxfp8
from megatron.core.inference.symmetric_memory import SymmetricMemoryManager
from megatron.core.inference.text_generation_controllers.text_generation_controller import (
    TextGenerationController,
)
from megatron.core.models.hybrid.hybrid_layer_specs import hybrid_inference_stack_spec
from megatron.core.models.hybrid.hybrid_model import HybridModel
from megatron.core.tensor_parallel import inference_layers
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.cuda_graphs import delete_cuda_graphs
from megatron.core.transformer.enums import InferenceCudaGraphScope
from megatron.core.transformer.moe.token_dispatcher_inference import NVLSAllGatherVDispatcher
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.tuning import set_deterministic_mode
from tests.unit_tests.inference.engines.disagg_test_utils import (
    _enqueue_decode_handoff,
    admit_import,
    assert_released,
    decode_peer_meta,
    push_handoff,
    run_to_completion,
    sampling,
)
from tests.unit_tests.test_utilities import Utils

VOCAB_SIZE, BLOCK, GENERATE, MTP_DEPTH = 1024, 256, 8, 2
SHARED = 2 * BLOCK
# Prompt lengths, in serving order. 107 extends 101 (both blocks reusable, as published by 101's
# import). 105 ends on block 1's boundary (no token to match its draft slot with). 103 shares two
# full blocks with 101 but continues differently, so the decode may take block 0 from its cache but
# not block 1 (its draft slot pairs with another token); blocks 2 and 3 follow the declined block.
# 109 repeats 103, whose blocks from 1 on stayed private. 107 comes before 103: a prefill-side
# request that declines a cached leaf replaces it with its own copy (see
# `_mtp_try_replace_declined_block`), and a later prefill of 101's continuation would then
# recompute block 1 with other GEMM shapes, so its bytes could no longer be compared exactly.
PROMPTS = {101: 600, 107: 700, 105: SHARED, 103: 900, 109: 900, 111: 37}
# Blocks the decode takes from its own prefix cache for each request.
CACHED_BLOCKS = {101: 0, 107: 2, 105: 1, 103: 1, 109: 1, 111: 0}

pytestmark = [
    pytest.mark.launch_on_gb200,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="Needs CUDA"),
    pytest.mark.skipif(Utils.world_size < 2, reason="Needs a prefill and a decode rank"),
]


@dataclass(frozen=True)
class Case:
    """``tp`` > 1 runs prefill and decode each on ``tp`` ranks with sequence parallelism.
    ``drafts``: ``rejected`` leaves the random heads; ``accepted`` makes the main and MTP logits
    favor token 0, so every draft is accepted and the commit pass rewrites the draft plane."""

    tp: int = 1
    mxfp8: bool = False
    cuda_graphs: bool = False
    drafts: str = "rejected"


# Decide hardware support at collection so every rank skips the same rows: MXFP8 needs SM100+.
MXFP8 = check_mxfp8_support()


def _param(case, name):
    """A case; MXFP8 cases skip where the device does not support MXFP8, BF16 cases run anywhere."""
    marks = [pytest.mark.skipif(not MXFP8[0], reason=MXFP8[1])] if case.mxfp8 else []
    return pytest.param(case, id=name, marks=marks)


CASES = [
    *(
        _param(Case(mxfp8=mx, drafts=d), f"{'mxfp8' if mx else 'bf16'}-tp1-{d}")
        for mx in (False, True)
        for d in ("rejected", "accepted")
    ),
    _param(Case(cuda_graphs=True), "bf16-tp1-cuda_graphs"),
    _param(Case(mxfp8=True, cuda_graphs=True), "mxfp8-tp1-cuda_graphs"),
    *(_param(Case(tp=2, mxfp8=mx), f"{'mxfp8' if mx else 'bf16'}-tp2-sp") for mx in (False, True)),
    _param(Case(tp=2, cuda_graphs=True), "bf16-tp2-sp-cuda_graphs"),
]


def _config(case):
    extra = dict(fp8="e4m3", fp8_recipe="mxfp8", fp8_param=True) if case.mxfp8 else {}
    return TransformerConfig(
        num_layers=4,
        hidden_size=512,
        ffn_hidden_size=1024,
        num_attention_heads=16,
        num_query_groups=4,
        kv_channels=64,
        params_dtype=torch.bfloat16,
        pipeline_dtype=torch.bfloat16,
        bf16=True,
        normalization="RMSNorm",
        add_bias_linear=False,
        attention_dropout=0.0,
        hidden_dropout=0.0,
        is_hybrid_model=True,
        use_cpu_initialization=True,
        tensor_model_parallel_size=case.tp,
        sequence_parallel=case.tp > 1,
        inference_rng_tracker=True,
        transformer_impl="inference_optimized",
        cuda_graph_impl="local" if case.cuda_graphs else "none",
        inference_cuda_graph_scope=(
            InferenceCudaGraphScope.block if case.cuda_graphs else InferenceCudaGraphScope.none
        ),
        mtp_num_layers=1,
        mtp_use_repeated_layer=True,
        **extra,
    )


def _model(config, weights=None):
    """The first call broadcasts data-parallel rank 0's weights and returns them; later calls
    load them (CUDA graphs bind to the first context a model serves, so each engine gets one)."""
    with get_fp8_context(config, is_init=True):
        model = HybridModel(
            config=config,
            hybrid_stack_spec=hybrid_inference_stack_spec,
            vocab_size=VOCAB_SIZE,
            max_sequence_length=2048,
            hybrid_layer_pattern="*-*-/*-",
            # The repeated MTP head's draft KV cache takes no positional embedding.
            position_embedding_type="none",
        ).cuda()
    for param in model.parameters():
        param.data = param.data.to(torch.bfloat16)
    if weights is None:
        dp_group = parallel_state.get_data_parallel_group()
        src = dist.get_process_group_ranks(dp_group)[0]
        for param in model.parameters():
            dist.broadcast(param.data, src=src, group=dp_group)
        weights = {
            name: value.clone()
            for name, value in model.state_dict().items()
            if not name.endswith("_extra_state")
        }
    else:
        missing, unexpected = model.load_state_dict(weights, strict=False)
        assert not unexpected and all(name.endswith("_extra_state") for name in missing)
    if config.fp8_param:
        quantize_model_to_mxfp8(model, backend="triton")
        stored = [
            f"{name}.{attribute}"
            for name, module in model.named_modules()
            for attribute, value in vars(module).items()
            if isinstance(value, MXFP8Tensor)
        ]
        # Weight-storage probe: every GEMM weight, the MTP head's included, is MCore MXFP8.
        for gemm, layers in (
            ("linear_qkv", (0, 2)),
            ("linear_proj", (0, 2)),
            ("linear_fc1", (1, 3)),
        ):
            for layer in layers:
                assert any(f"decoder.layers.{layer}." in w and gemm in w for w in stored), (
                    gemm,
                    layer,
                    stored,
                )
        for gemm in ("linear_qkv", "linear_proj", "linear_fc1", "linear_fc2"):
            assert any(w.startswith("mtp.") and gemm in w for w in stored), (gemm, stored)
    return model.eval(), weights


def _count_mxfp8_gemms(monkeypatch):
    calls = {"mcore_mxfp8": 0}
    original = inference_layers.mm_mxfp8

    def counted(*args, **kwargs):
        calls["mcore_mxfp8"] += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(inference_layers, "mm_mxfp8", counted)
    return calls


def _record_mtp_logits(controller, drafts):
    """Record the MTP head's logits of the served request (row 0) for every draft forward, and
    with ``accepted`` favor token 0 in the main and MTP logits. Returns the recording and a
    function restoring the model's own forwards."""
    unwrapped = controller._unwrapped_model
    model = controller.inference_wrapped_model.model
    forward, mtp_step = model.forward, unwrapped.compute_mtp_single_step
    holds_token_zero = parallel_state.get_tensor_model_parallel_rank() == 0
    recorded = []
    in_dummy_forward = []
    dummy_forward = controller._run_dummy_serial_mtp_forward

    def recorded_dummy_forward(*args, **kwargs):
        # Dummy MTP forwards (on padding rows) are not the served request's.
        in_dummy_forward.append(True)
        try:
            return dummy_forward(*args, **kwargs)
        finally:
            in_dummy_forward.pop()

    def favor(logits):
        if drafts == "accepted" and (logits.size(-1) == VOCAB_SIZE or holds_token_zero):
            logits[..., 0] += 100.0
        return logits

    def biased_forward(*args, **kwargs):
        logits = forward(*args, **kwargs)
        return favor(logits) if logits is not None else logits

    def recorded_mtp_step(*args, **kwargs):
        hidden_states, logits = mtp_step(*args, **kwargs)
        if logits is not None:
            if not in_dummy_forward:
                recorded.append(logits[:1].detach().clone())
            favor(logits)
        return hidden_states, logits

    controller._run_dummy_serial_mtp_forward = recorded_dummy_forward
    model.forward = biased_forward
    unwrapped.compute_mtp_single_step = recorded_mtp_step

    def restore():
        model.forward = forward
        unwrapped.compute_mtp_single_step = mtp_step
        controller._run_dummy_serial_mtp_forward = dummy_forward

    return recorded, restore


def _release_inference_buffers():
    delete_cuda_graphs()
    NVLSAllGatherVDispatcher._delete_buffers()
    SymmetricMemoryManager.destroy()
    inference_utils.moe_layer_cache = None
    inference_utils._moe_metadata_sync_initialized = False


@contextmanager
def _engine(config, case, weights, role=None):
    model, _ = _model(config, weights)
    context = DynamicInferenceContext(
        model_config=config,
        inference_config=InferenceConfig(
            max_sequence_length=2048,
            max_requests=4,
            max_tokens=2048,
            block_size_tokens=BLOCK,
            buffer_size_gb=0.3,
            unified_memory_level=0,
            num_cuda_graphs=4 if case.cuda_graphs else None,
            cuda_graph_max_tokens=256,
            materialize_only_last_token_logits=False,
            enable_prefix_caching=True,
            kv_transport_backend="nccl",
            disaggregation_role=role,
            num_speculative_tokens=MTP_DEPTH,
        ),
    )
    assert context.enable_mtp_kv_cache
    controller = TextGenerationController(
        inference_wrapped_model=GPTInferenceWrapper(model, context),
        tokenizer=types.SimpleNamespace(
            vocab_size=VOCAB_SIZE, detokenize=lambda tokens, **kwargs: str(tokens[0])
        ),
    )
    recorded, restore = _record_mtp_logits(controller, case.drafts)
    delete_cuda_graphs()
    engine = StateHandoffDynamicInferenceEngine(controller, context)
    engine.recorded_mtp_logits = recorded
    if role is not None:
        engine.setup_kv_transfer(role)
        if role == "decode" and case.tp > 1:
            engine.zmq_context = zmq.Context()
            engine.zmq_sockets = []
            engine._setup_handoff_completion_tracking(hostname="127.0.0.1")
    try:
        yield engine
    finally:
        close = getattr(engine._kv_transfer_agent, "close", None)
        if close is not None:
            close()
        for socket in getattr(engine, "zmq_sockets", []):
            socket.close(linger=0)
        if getattr(engine, "zmq_context", None) is not None:
            engine.zmq_context.term()
        restore()
        delete_cuda_graphs()
        del engine, controller, context, model
        gc.collect()
        torch.cuda.empty_cache()


def _params(count=GENERATE, **changes):
    return sampling(count, return_log_probs=True, skip_prompt_log_probs=True, **changes)


def _result(request):
    return (
        list(request.generated_tokens),
        list(request.generated_log_probs),
        list(request.acceptance_step_lengths),
    )


def _serve_aggregated(config, case, weights, prompts):
    results, logits = {}, {}
    with _engine(config, case, weights) as engine:
        for request_id, tokens in prompts.items():
            start = len(engine.recorded_mtp_logits)
            request = run_to_completion(engine, engine.add_request(request_id, tokens, _params()))
            results[request_id] = _result(request)
            logits[request_id] = engine.recorded_mtp_logits[start:]
    return results, logits


def _snapshot_source(engine, request, request_id):
    """The handoff metadata and the prefill's KV pages (every layer plane) for ``request_id``."""
    metadata = request.disaggregated_params
    blocks = metadata["block_ids"]
    context = engine.context
    assert engine._pinned_handoff_blocks[request_id] == blocks
    assert (context.kv_block_allocator.pc_state.block_ref_counts[blocks] > 0).all()
    return metadata, {"kv": context.memory_buffer[:, :, blocks].detach().cpu().clone()}


def _is_source(tp):
    return (dist.get_rank() // tp) % 2 == 0


def _exchange_with_peer(value, group, tp):
    """Prefill model groups pair with the next group of ``tp`` ranks: same TP rank."""
    values = [None] * dist.get_world_size()
    dist.all_gather_object(values, value, group=group)
    return values, values[dist.get_rank() ^ tp]


def _mismatched_prompt_pages(engine, pending, source, prompt_length):
    """(layer plane, prompt block, token offsets) whose bytes differ from the prefill's. Only
    tokens of the prompt are compared, never the allocator tail of the last block."""
    mismatches = []
    for index, block in enumerate(pending.local_blocks):
        count = min(BLOCK, prompt_length - index * BLOCK)
        actual = engine.context.memory_buffer[:, :, block, :count].cpu().contiguous()
        expected = source["kv"][:, :, index, :count].contiguous()
        # Bytes, so NaN in memory no layer writes compares equal. [kv, layer, token, head, dim].
        differs = actual.view(torch.uint8) != expected.view(torch.uint8)
        for layer, tokens in enumerate(differs.flatten(3).any(-1).any(0)):
            offsets = tokens.nonzero().flatten().tolist()
            if offsets:
                mismatches.append((layer, index, offsets))
    return mismatches


def _admit(engine, request_id, tp):
    if tp == 1:
        admit_import(engine)
        return
    engine._report_completed_kv_imports()
    tracker = engine._handoff_completion_tracker
    dist.barrier(group=engine.pg_collection.mp)
    notifications = []
    if tracker.is_coordinator:
        deadline = time.monotonic() + 10
        while (not notifications or tracker._reports) and time.monotonic() < deadline:
            notifications.extend(tracker.drain_completed())
        assert notifications == [(request_id, False, True)], notifications
    payload = [notifications]
    src = dist.get_process_group_ranks(engine.pg_collection.mp)[0]
    dist.broadcast_object_list(payload, src=src, group=engine.pg_collection.mp)
    for notified_id, failed, source_safe in payload[0]:
        engine._record_handoff_completion_notification(notified_id, failed, source_safe)
    assert engine._admit_pending_kv_imports() == 1
    engine._loop.run_until_complete(asyncio.sleep(0))
    assert not engine._pending_kv_imports and not engine.waiting_request_ids


@pytest.fixture
def world(request):
    case = request.node.callspec.params["case"]
    if Utils.world_size % (2 * case.tp):
        pytest.skip(f"{Utils.world_size} ranks do not split into TP{case.tp} prefill + decode")
    Utils.initialize_model_parallel(case.tp, 1)
    control = dist.new_group(backend="gloo")
    yield control
    dist.destroy_process_group(control)
    _release_inference_buffers()
    Utils.destroy_model_parallel()


@pytest.mark.parametrize("case", CASES)
@torch.inference_mode()
def test_disaggregated_mtp_prefix_reuse_matches_aggregated(monkeypatch, case, world):
    control, tp = world, case.tp
    set_deterministic_mode(True)
    try:
        model_parallel_cuda_manual_seed(
            123, inference_rng_tracker=True, use_cudagraphable_rng=False, force_reset_rng=True
        )
        torch.manual_seed(123)
        config = _config(case)
        _, weights = _model(config)
        gemms = _count_mxfp8_gemms(monkeypatch) if case.mxfp8 else None

        generator = torch.Generator().manual_seed(11)
        draw = lambda n: torch.randint(VOCAB_SIZE, (n,), generator=generator).tolist()
        first = draw(PROMPTS[101])
        diverging = first[:SHARED] + draw(PROMPTS[103] - SHARED)
        prompts = {
            101: first,
            107: first + draw(PROMPTS[107] - len(first)),
            105: first[:SHARED],
            103: diverging,
            109: diverging,
            111: draw(PROMPTS[111]),
        }
        assert diverging[SHARED] != first[SHARED]
        label = f"{case}"

        expected, expected_logits = _serve_aggregated(config, case, weights, prompts)
        repeat, repeat_logits = _serve_aggregated(config, case, weights, prompts)
        assert repeat == expected, f"{label}: aggregated serving is not reproducible"
        for request_id in prompts:
            assert len(repeat_logits[request_id]) == len(expected_logits[request_id])
            assert all(map(torch.equal, repeat_logits[request_id], expected_logits[request_id]))
        if case.drafts == "accepted":
            steps = [s for result in expected.values() for s in result[2][1:]]
            assert max(steps) == MTP_DEPTH + 1, steps

        source = _is_source(tp)
        with _engine(config, case, weights, "prefill" if source else "decode") as engine:
            slot = engine.context.mtp_kv_layer_slot
            assert slot == engine.context.memory_buffer.size(1) - 1
            for request_id, tokens in prompts.items():
                metadata = state = None
                if source:
                    request = run_to_completion(
                        engine,
                        engine.add_request(request_id, tokens, _params(1, do_kv_handoff=True)),
                    )
                    metadata, state = _snapshot_source(engine, request, request_id)
                    assert len(metadata["kv_meta"]["resume_tokens"]) == MTP_DEPTH + 1
                    # The prompt's MTP draft plane holds real KV.
                    plane = state["kv"][:, slot].flatten(1, 2)[:, : len(tokens) - 1]
                    assert torch.isfinite(plane).all() and plane.count_nonzero() > 0
                _, peer = _exchange_with_peer((metadata, state) if source else None, control, tp)
                pending = future = None
                if not source:
                    metadata, state = peer
                    future = _enqueue_decode_handoff(
                        engine, metadata, tokens, _params(), request_id
                    )
                    (pending,) = engine._pending_kv_imports
                metas, _ = _exchange_with_peer(
                    None if source else decode_peer_meta(engine, pending), control, tp
                )
                if source:
                    group = (dist.get_rank() // tp) ^ 1
                    push_handoff(engine, request_id, [metas[group * tp + i] for i in range(tp)])
                    for _, handles in engine._pending_kv_pushes:
                        for handle in handles:
                            handle.wait()
                else:
                    for handle in engine._pending_transfer_handles(pending):
                        handle.wait()
                        assert handle.poll()
                dist.barrier(group=control)
                if source:
                    assert engine._poll_pending_kv_pushes() == 1
                    engine.release_handoff_blocks(request_id)
                else:
                    cached = pending.cached_prefix_block_count
                    mismatches = _mismatched_prompt_pages(engine, pending, state, len(tokens))
                    start = len(engine.recorded_mtp_logits)
                    _admit(engine, request_id, tp)
                    actual = _result(run_to_completion(engine, future))
                    decode_logits = engine.recorded_mtp_logits[start:]
                    # The prefill step ran the first draft forwards; the decode runs the rest.
                    reference = expected_logits[request_id][MTP_DEPTH:]
                    logit_deltas = [
                        float((a.float() - b.float()).abs().max())
                        for a, b in zip(decode_logits, reference)
                    ]
                    print(
                        f"DISAGG_MTP_PREFIX {label} request={request_id} cached_blocks={cached} "
                        f"expected_cached={CACHED_BLOCKS[request_id]} "
                        f"page_mismatches(layer,block,tokens)={mismatches} mtp_plane={slot} "
                        f"draft_forwards={len(decode_logits)}/{len(reference)} "
                        f"max_mtp_logit_delta={max(logit_deltas, default=0.0):.3e} "
                        f"steps={actual[2]} expected_steps={expected[request_id][2]}",
                        flush=True,
                    )
                    # Every reused or imported prompt page, the MTP draft plane included,
                    # equals the prefill's bytes.
                    assert not mismatches, mismatches
                    assert cached == CACHED_BLOCKS[request_id]
                    # Tokens, log-probs and tokens per step; every draft forward's MTP logits.
                    assert actual == expected[request_id]
                    assert len(decode_logits) == len(reference)
                    assert all(map(torch.equal, decode_logits, reference))
                dist.barrier(group=control)
            assert_released(engine)
        if gemms is not None:
            print(f"MXFP8 GEMM calls: {gemms}", flush=True)
            assert gemms["mcore_mxfp8"] > 0
    finally:
        set_deterministic_mode(None)
