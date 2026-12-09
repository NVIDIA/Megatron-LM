# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Disaggregated DSA-over-GQA serving matches aggregated serving.

Even ranks prefill and hand off; odd ranks import the KV and DSA index-key pages and decode. The
imported caches must equal the prefill's bytes. A second request shares the first two blocks, so
the decode takes them from its prefix cache and imports only the suffix. A third fits in part of
one block and is shorter than the top-k.

Sparse decode attention sums the selected keys in the order the top-k kernel returns them, which
varies between runs, so aggregated serving is itself not bit-reproducible. Only the FlashInfer
backend in batch-invariant mode sorts the selection; there disaggregated serving must match
aggregated serving exactly. Elsewhere the outputs must agree within the run-to-run noise of
aggregated serving, which the test measures and reports. A different greedy token is allowed only
where the reference has a near tie, and only if it is one of the tied tokens; the rest of the
generation is then checked against an aggregated reference continued from that token.
"""

import types
from contextlib import contextmanager

import pytest
import torch
import torch.distributed as dist

from megatron.core.inference.config import InferenceConfig
from megatron.core.inference.contexts import DynamicInferenceContext
from megatron.core.inference.disaggregation.engine import StateHandoffDynamicInferenceEngine
from megatron.core.inference.disaggregation.transfer_backends.nixl import _HAVE_NIXL
from megatron.core.inference.model_inference_wrappers.gpt.gpt_inference_wrapper import (
    GPTInferenceWrapper,
)
from megatron.core.inference.text_generation_controllers.text_generation_controller import (
    TextGenerationController,
)
from megatron.core.models.hybrid.hybrid_model import HybridModel
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.cuda_graphs import delete_cuda_graphs
from megatron.core.transformer.custom_layers import batch_invariant_kernels as bik
from megatron.core.transformer.enums import AttnBackend
from megatron.core.transformer.experimental_attention_variant import dsa_gqa_flashinfer
from megatron.core.transformer.experimental_attention_variant.dsa_layer_specs import dsa_stack_spec
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.tuning import set_deterministic_mode
from tests.unit_tests.inference.engines.disagg_test_utils import (
    FLASH_ATTENTION_VERSION,
    admit_import,
    assert_import_equal,
    assert_released,
    complete_transfer,
    exchange,
    run_to_completion,
    sampling,
    snapshot_source,
)
from tests.unit_tests.test_utilities import Utils

VOCAB_SIZE, BLOCK, TOPK, GENERATE = 1024, 256, 512, 8
# Longer than the top-k, ending in a partial block; the second prompt shares two full blocks.
FIRST, SECOND = 600, 700
SHARED = 2 * BLOCK
# Part of one block, shorter than the top-k.
SHORT = 37
# Largest log-prob difference allowed outside batch-invariant mode. Aggregated serving differs
# from itself (repeat run, other GPU) by up to ~4.4e-3 (BF16, Triton and FlashInfer); the budget
# is ~5x that.
LOGPROB_BUDGET = {"bf16": 2e-2}
# Top log-probs the aggregated reference records per step: the candidates for a near tie.
TOP_N = 4

pytestmark = pytest.mark.launch_on_gb200
requires_dsa_pair = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() not in ((10, 0), (10, 3))
    or Utils.world_size < 2,
    reason="Dynamic DSA-over-GQA inference requires SM100/SM103 and a prefill and a decode rank",
)


def _config(batch_invariant=False):
    config = TransformerConfig(
        num_layers=4,
        hidden_size=512,
        ffn_hidden_size=1024,
        num_attention_heads=16,
        num_query_groups=1,
        kv_channels=128,
        params_dtype=torch.bfloat16,
        pipeline_dtype=torch.bfloat16,
        bf16=True,
        normalization="RMSNorm",
        add_bias_linear=False,
        attention_dropout=0.0,
        hidden_dropout=0.0,
        is_hybrid_model=True,
        use_cpu_initialization=True,
        inference_rng_tracker=True,
        experimental_attention_variant="dsa",
        dsa_indexer_mode="simplified",
        dsa_indexer_n_heads=1,
        dsa_indexer_head_dim=128,
        dsa_indexer_topk=TOPK,
        dsa_indexer_loss_coeff=0.1,
        batch_invariant_mode=batch_invariant,
        # Batch-invariant mode pins the dense attention kernel to FlashAttention 3/4.
        **(
            dict(
                attention_backend=AttnBackend.flash, flash_attention_version=FLASH_ATTENTION_VERSION
            )
            if batch_invariant
            else {}
        ),
    )
    config.rope_type = "rope"
    config.rotary_base = 10000
    config.rotary_percent = 1.0
    return config


def _model(config):
    model = HybridModel(
        config=config,
        hybrid_stack_spec=dsa_stack_spec,
        vocab_size=VOCAB_SIZE,
        max_sequence_length=2048,
        hybrid_layer_pattern="*-*-",
        position_embedding_type="rope",
        rotary_base=10000,
        rotary_percent=1.0,
    ).cuda()
    for param in model.parameters():
        param.data = param.data.to(torch.bfloat16)
        dist.broadcast(param.data, src=0)  # Identical weights on every rank.
    return model.eval()


@contextmanager
def _engine(model, config, dsa_backend, index_key_dtype, role=None, transport="nccl"):
    context = DynamicInferenceContext(
        model_config=config,
        inference_config=InferenceConfig(
            max_sequence_length=2048,
            max_requests=4,
            max_tokens=2048,
            block_size_tokens=BLOCK,
            buffer_size_gb=0.2,
            unified_memory_level=0,
            materialize_only_last_token_logits=False,
            use_flashinfer_fused_rope=False,
            enable_prefix_caching=True,
            kv_transport_backend=transport,
            disaggregation_role=role,
            dsa_backend=dsa_backend,
        ),
    )
    controller = TextGenerationController(
        inference_wrapped_model=GPTInferenceWrapper(model, context),
        tokenizer=types.SimpleNamespace(
            vocab_size=VOCAB_SIZE, detokenize=lambda tokens, **kwargs: str(tokens[0])
        ),
    )
    delete_cuda_graphs()
    engine = StateHandoffDynamicInferenceEngine(controller, context)
    if role is not None:
        engine.setup_kv_transfer(role)
    try:
        yield engine
    finally:
        for socket in getattr(engine, "zmq_sockets", []):
            socket.close(linger=0)
        delete_cuda_graphs()


def _params(count=GENERATE, top_n=0, **changes):
    # Handoffs do not carry top-n log-probs; only the aggregated reference records them.
    return sampling(
        count, return_log_probs=True, skip_prompt_log_probs=True, top_n_logprobs=top_n, **changes
    )


def _result(request):
    tops = request.generated_top_n_logprobs or []
    return (
        list(request.generated_tokens),
        list(request.generated_log_probs),
        # The stub tokenizer detokenizes a token to its id.
        [{int(token): value for token, value in top.items()} for top in tops],
    )


def _serve_aggregated(model, config, prompts, dsa_backend, index_key_dtype, count=GENERATE):
    with _engine(model, config, dsa_backend, index_key_dtype) as engine:
        return {
            request_id: _result(
                run_to_completion(
                    engine, engine.add_request(request_id, tokens, _params(count, top_n=TOP_N))
                )
            )
            for request_id, tokens in prompts.items()
        }


def _divergence(actual, reference, budget):
    """Max log-prob delta up to the first step whose token differs, and that step (or None).

    A different token is allowed only at a near tie: it must be one of the reference's top-n
    tokens within ``2 * budget`` of the reference's best log-prob. Its log-prob is then compared
    with the reference's log-prob for that same token.
    """
    assert len(actual[0]) == len(reference[0]), (actual[0], reference[0])
    deltas = [0.0]
    for step, (token, expected) in enumerate(zip(actual[0], reference[0])):
        if token == expected:
            deltas.append(abs(actual[1][step] - reference[1][step]))
            continue
        top = reference[2][step]
        best = max(top.values())
        tied = sorted(candidate for candidate, value in top.items() if best - value < 2 * budget)
        assert token in tied, (
            f"step {step}: token {token} vs {expected}; the reference's near-tied tokens are "
            f"{tied} (top-{len(top)} log-probs {top})"
        )
        deltas.append(abs(actual[1][step] - top[token]))
        return max(deltas), step
    return max(deltas), None


def _compare(actual, reference, budget, reanchor):
    """Check a whole generation with ``_divergence``; return the max log-prob delta and flips.

    After an allowed flip at step k the reference's later tokens follow another history, so
    ``reanchor(tokens[: k + 1])`` regenerates the reference for the remaining steps by aggregated
    serving from the prompt plus the actual tokens so far. The rest of the actual generation is
    checked against it under the same rules.
    """
    tokens, log_probs = actual[0], actual[1]
    worst, flips, start = 0.0, [], 0
    while True:
        delta, flip = _divergence((tokens[start:], log_probs[start:]), reference, budget)
        worst = max(worst, delta)
        if flip is None:
            return worst, flips
        flips.append(start + flip)
        start += flip + 1
        if start == len(tokens):
            return worst, flips
        reference = reanchor(tokens[:start])


def _reference(tokens, tops):
    """A greedy reference (tokens, their log-probs, top-n per step) from top-n dicts."""
    return tokens, [top[token] for token, top in zip(tokens, tops)], tops


CLEAR, TIE = {5: -0.1, 6: -3.0}, {5: -1.0, 6: -1.01}


def test_divergence_rejects_a_token_outside_the_reference_near_tie():
    budget = LOGPROB_BUDGET["bf16"]
    unrelated = ([9] * GENERATE, [-100.0] * GENERATE)
    with pytest.raises(AssertionError, match=r"step 0: token 9 vs 5; .* \[5, 6\]"):
        _divergence(unrelated, _reference([5] * GENERATE, [TIE] * GENERATE), budget)
    # Without a near tie even a top-n token may not replace the reference's.
    with pytest.raises(AssertionError, match=r"step 1: token 6 vs 5; .* \[5\]"):
        _divergence(([5, 6], [-0.1, -3.0]), _reference([5, 5], [CLEAR, CLEAR]), budget)


@pytest.mark.parametrize("continuation, passes", [(7, True), (8, False)])
def test_tie_flip_is_checked_against_a_reanchored_reference(continuation, passes):
    budget = LOGPROB_BUDGET["bf16"]
    reference = _reference([5, 5, 5], [CLEAR, TIE, CLEAR])
    # The actual run takes the tied alternative 6 at step 1, then continues with `continuation`.
    actual = ([5, 6, continuation], [-0.1, -1.0, -0.5])
    histories = []

    def reanchor(history):
        histories.append(history)
        return _reference([7], [{7: -0.49, 8: -2.0}])

    assert _divergence(actual, reference, budget) == (pytest.approx(0.01), 1)
    if passes:
        assert _compare(actual, reference, budget, reanchor) == (pytest.approx(0.01), [1])
    else:
        with pytest.raises(AssertionError, match=r"step 0: token 8 vs 7"):
            _compare(actual, reference, budget, reanchor)
    assert histories == [[5, 6]]


@contextmanager
def _batch_invariant(enabled):
    """Batch-invariant kernels; a hybrid model also needs deterministic kernel selection."""
    if not enabled:
        yield
        return
    set_deterministic_mode(True)
    bik.enable_batch_invariant_mode(backend="te_native", collective="ordered")
    try:
        yield
    finally:
        bik.disable_batch_invariant_mode()
        set_deterministic_mode(None)


@pytest.fixture
def transport_world():
    Utils.initialize_model_parallel(1, 1)
    assert dist.get_world_size() % 2 == 0
    control = dist.new_group(backend="gloo")
    yield control
    dist.destroy_process_group(control)
    Utils.destroy_model_parallel()


@requires_dsa_pair
@pytest.mark.skipif(not _HAVE_NIXL, reason="NIXL is not installed")
def test_disaggregated_dsa_over_nixl_matches_aggregated(transport_world):
    """One NIXL agent registers the KV and index-key caches; decode pulls both."""
    test_disaggregated_dsa_matches_aggregated(
        transport_world, "flashinfer", "bf16", batch_invariant=True, transport="nixl"
    )


@requires_dsa_pair
@pytest.mark.parametrize(
    "dsa_backend, index_key_dtype, batch_invariant",
    [
        pytest.param("flashinfer", "bf16", True, id="flashinfer-bf16-batch_invariant"),
        pytest.param("flashinfer", "bf16", False, id="flashinfer-bf16"),
        pytest.param("triton", "bf16", False, id="triton-bf16"),
    ],
)
@torch.inference_mode()
def test_disaggregated_dsa_matches_aggregated(
    transport_world, dsa_backend, index_key_dtype, batch_invariant, transport="nccl"
):
    pytest.importorskip("cutlass.cute")
    if dsa_backend == "triton":
        from triton.experimental.gluon.language.nvidia.hopper import tma

        if not hasattr(tma, "async_load"):
            pytest.skip("The Triton DSA kernels need Gluon's tma.async_load")
    if dsa_backend == "flashinfer" and not dsa_gqa_flashinfer.HAVE_FLASHINFER_DSA:
        pytest.skip("FlashInfer's DSA kernels are not installed")

    with _batch_invariant(batch_invariant):
        model_parallel_cuda_manual_seed(
            123, inference_rng_tracker=True, use_cudagraphable_rng=False, force_reset_rng=True
        )
        torch.manual_seed(123)
        config = _config(batch_invariant)
        model = _model(config)
        generator = torch.Generator().manual_seed(11)
        first = torch.randint(VOCAB_SIZE, (FIRST,), generator=generator).tolist()
        second = (
            first[:SHARED]
            + torch.randint(VOCAB_SIZE, (SECOND - SHARED,), generator=generator).tolist()
        )
        short = torch.randint(VOCAB_SIZE, (SHORT,), generator=generator).tolist()
        prompts = {101: first, 103: second, 105: short}
        budget = LOGPROB_BUDGET[index_key_dtype]
        label = f"{dsa_backend}/{index_key_dtype}/batch_invariant={batch_invariant}"

        # Aggregated noise floor: two runs here, and the peer rank's run.
        expected = _serve_aggregated(model, config, prompts, dsa_backend, index_key_dtype)
        repeat = _serve_aggregated(model, config, prompts, dsa_backend, index_key_dtype)
        peer = exchange(expected, transport_world)
        for request_id in prompts:
            for name, other in (("repeat", repeat), ("peer", peer)):
                delta, flipped = _divergence(other[request_id], expected[request_id], budget)
                print(
                    f"DSA_AGG_FLOOR {label} request={request_id} vs={name} "
                    f"max_logprob_delta={delta:.3e} first_flip={flipped}",
                    flush=True,
                )
        if batch_invariant:
            assert repeat == expected and peer == expected

        source = dist.get_rank() % 2 == 0
        role = "prefill" if source else "decode"
        actuals = {}
        with _engine(model, config, dsa_backend, index_key_dtype, role, transport) as engine:
            assert engine._dsa_local_meta["index_key_dtype"] == index_key_dtype
            for request_id, tokens in prompts.items():
                metadata = state = None
                if source:
                    request = run_to_completion(
                        engine,
                        engine.add_request(request_id, tokens, _params(1, do_kv_handoff=True)),
                    )
                    metadata, state = snapshot_source(engine, request, request_id)
                transferred = exchange((metadata, state) if source else None, transport_world)
                if not source:
                    metadata, state = transferred
                pending, future = complete_transfer(
                    engine, metadata, tokens, _params(), transport_world, request_id
                )
                if source:
                    engine._poll_pending_kv_pushes()
                    engine.release_handoff_blocks(request_id)
                else:
                    assert pending.cached_prefix_block_count == (2 if request_id == 103 else 0)
                    # The imported KV and index-key pages equal the prefill's bytes.
                    assert_import_equal(engine, pending, state, len(tokens))
                    admit_import(engine)
                    actual = _result(run_to_completion(engine, future))
                    if batch_invariant:
                        # Tokens and log-probs; handoffs carry no top-n log-probs.
                        assert actual[:2] == expected[request_id][:2]
                    actuals[request_id] = actual
                dist.barrier(group=transport_world)
            assert_released(engine)

        # After the disaggregated engine closes: re-anchoring a reference serves aggregated.
        failure = None
        try:
            for request_id, actual in actuals.items():
                tokens = prompts[request_id]
                delta, flips = _compare(
                    actual,
                    expected[request_id],
                    budget,
                    lambda history: _serve_aggregated(
                        model,
                        config,
                        {request_id: tokens + history},
                        dsa_backend,
                        index_key_dtype,
                        GENERATE - len(history),
                    )[request_id],
                )
                print(
                    f"DSA_DISAGG {label} request={request_id} tokens={actual[0]} "
                    f"expected={expected[request_id][0]} max_logprob_delta={delta:.3e} "
                    f"flips={flips}",
                    flush=True,
                )
                assert delta < budget, f"request {request_id}: log-prob delta {delta:.3e}"
        except AssertionError as error:
            failure = f"rank {dist.get_rank()}: {error}"
        failures = [failure, exchange(failure, transport_world)]
        assert failures == [None, None], failures
