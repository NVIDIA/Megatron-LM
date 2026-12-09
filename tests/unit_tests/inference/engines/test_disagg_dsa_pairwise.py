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

With MTP speculative decoding (one repeated DSA attention layer with the MTP KV cache) the handoff
also carries the MTP layer's draft KV and index keys over the prompt; decode after the handoff
matches aggregated serving bit for bit in deterministic and batch-invariant modes, in BF16 and
MCore MXFP8, at TP1 and at TP2 with sequence parallelism, with drafts rejected, accepted, or both.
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

from megatron.core import parallel_state
from megatron.core.fp8_utils import get_fp8_context
from megatron.core.inference.config import InferenceConfig
from megatron.core.inference.contexts import DynamicInferenceContext
from megatron.core.inference.disaggregation.engine import StateHandoffDynamicInferenceEngine
from megatron.core.inference.disaggregation.transfer_backends.nixl import _HAVE_NIXL
from megatron.core.inference.model_inference_wrappers.gpt.gpt_inference_wrapper import (
    GPTInferenceWrapper,
)
from megatron.core.inference.quantization.mxfp8_tensor import MXFP8Tensor
from megatron.core.inference.quantization.utils import quantize_model_to_mxfp8
from megatron.core.inference.text_generation_controllers.text_generation_controller import (
    TextGenerationController,
)
from megatron.core.models.hybrid.hybrid_model import HybridModel
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.cuda_graphs import delete_cuda_graphs
from megatron.core.transformer.custom_layers import batch_invariant_kernels as bik
from megatron.core.transformer.enums import AttnBackend, InferenceCudaGraphScope
from megatron.core.transformer.experimental_attention_variant import dsa_gqa_flashinfer
from megatron.core.transformer.experimental_attention_variant.dsa_layer_specs import (
    dsa_inference_stack_spec,
    dsa_stack_spec,
)
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.tuning import set_deterministic_mode
from tests.unit_tests.inference.engines.disagg_test_utils import (
    FLASH_ATTENTION_VERSION,
    _enqueue_decode_handoff,
    admit_import,
    assert_import_equal,
    assert_released,
    complete_transfer,
    decode_peer_meta,
    exchange,
    push_handoff,
    run_to_completion,
    sampling,
    snapshot_source,
)
from tests.unit_tests.test_utilities import Utils
from tests.unit_tests.transformer.experimental_attention_variant.test_dsa_gqa_tensor_parallel import (
    _count_gemms,
    _release_inference_buffers,
)

VOCAB_SIZE, BLOCK, TOPK, GENERATE = 1024, 256, 512, 8
# Longer than the top-k, ending in a partial block; the second prompt shares two full blocks.
FIRST, SECOND = 600, 700
SHARED = 2 * BLOCK
# Part of one block, shorter than the top-k.
SHORT = 37
# Largest log-prob difference allowed outside batch-invariant mode. Aggregated serving differs
# from itself (repeat run, other GPU) by up to ~4.4e-3 (BF16, Triton and FlashInfer); the budget
# is ~5x that. NVFP4 ties more often at the top-k boundary, so it gets a wider budget.
LOGPROB_BUDGET = {"bf16": 2e-2, "nvfp4": 5e-2}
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
            dsa_indexer_key_dtype=index_key_dtype,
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
        pytest.param("flashinfer", "nvfp4", False, id="flashinfer-nvfp4"),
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
    if index_key_dtype == "nvfp4" and not dsa_gqa_flashinfer.HAVE_FLASHINFER_DSA_NVFP4:
        pytest.skip("FlashInfer's NVFP4 indexer kernels are not installed")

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


# --- DSA + MTP speculative decoding ------------------------------------------------------------
#
# The MTP head is one repeated DSA attention layer with the MTP KV cache: its draft KV and index
# keys live in an extra layer plane of both caches, which the handoff carries with the prompt's
# blocks. Prompts cover a partial last page longer than the top-k, a cached prefix whose last
# block's draft slot pairs with another token (decode must decline it, as local prefix matching
# does), a cached prefix the decode may reuse whole, a short prompt inside one page, and prompts
# ending one token before and on a page boundary (the draft lookahead then crosses into a
# continuation block the decode allocates).
MTP_DEPTH = 2
MTP_PROMPTS = {101: 600, 103: 700, 105: 37, 107: 2 * BLOCK - 1, 109: 2 * BLOCK, 111: 650}
# Blocks the decode takes from its own prefix cache for each request.
MTP_CACHED_BLOCKS = {101: 0, 103: 1, 105: 0, 107: 0, 109: 0, 111: 2}


@dataclass(frozen=True)
class MtpCase:
    """One disaggregated DSA + MTP configuration.

    ``tp`` > 1 runs prefill and decode each on ``tp`` ranks with sequence parallelism (TP = ETP,
    inference-optimized layers, NVLS collectives). ``batch_invariant`` uses batch-invariant
    kernels; otherwise deterministic mode, where a run with the same shapes is bit-reproducible.
    ``drafts``: ``rejected`` leaves the random heads (drafts are rejected), ``accepted`` makes the
    main and MTP logits favor token 0 (every draft accepted, the commit forward refreshes them),
    ``mixed`` makes the main model favor the token ``position % 2`` and the MTP head token 0, so
    verification steps alternate between accepting one draft and none.
    """

    tp: int = 1
    mxfp8: bool = False
    batch_invariant: bool = False
    cuda_graphs: bool = False
    drafts: str = "rejected"
    # NVFP4 index keys support neither deterministic nor batch-invariant mode: outputs are then
    # compared within LOGPROB_BUDGET["nvfp4"]; the transferred pages still bit for bit.
    index_key_dtype: str = "bf16"

    @property
    def exact(self) -> bool:
        """Whether disaggregated serving must match aggregated serving bit for bit."""
        return self.index_key_dtype == "bf16"


def _mtp_config(case: MtpCase):
    optimized = not case.batch_invariant
    extra = dict(transformer_impl="inference_optimized") if optimized else {}
    if case.batch_invariant:
        extra.update(
            attention_backend=AttnBackend.flash, flash_attention_version=FLASH_ATTENTION_VERSION
        )
    if case.mxfp8:
        # MCore MXFP8 GEMMs with MXFP8 parameter storage (--fp8-param-gather).
        extra.update(fp8="e4m3", fp8_recipe="mxfp8", fp8_param=True)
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
        tensor_model_parallel_size=case.tp,
        sequence_parallel=case.tp > 1,
        inference_rng_tracker=True,
        cuda_graph_impl="local" if case.cuda_graphs else "none",
        inference_cuda_graph_scope=(
            InferenceCudaGraphScope.block if case.cuda_graphs else InferenceCudaGraphScope.none
        ),
        experimental_attention_variant="dsa",
        dsa_indexer_mode="simplified",
        dsa_indexer_n_heads=1,
        dsa_indexer_head_dim=128,
        dsa_indexer_topk=TOPK,
        dsa_indexer_loss_coeff=0.1,
        batch_invariant_mode=case.batch_invariant,
        mtp_num_layers=1,
        mtp_use_repeated_layer=True,
        **extra,
    )
    config.rope_type = "rope"
    config.rotary_base = 10000
    config.rotary_percent = 1.0
    return config


def _mtp_model(config, weights=None):
    """A fresh model (CUDA graphs bind to the first context a model serves). The first call
    broadcasts data-parallel rank 0's weights and returns them; later calls load them."""
    optimized = config.transformer_impl == "inference_optimized"
    with get_fp8_context(config, is_init=True):
        model = HybridModel(
            config=config,
            hybrid_stack_spec=dsa_inference_stack_spec if optimized else dsa_stack_spec,
            vocab_size=VOCAB_SIZE,
            max_sequence_length=2048,
            hybrid_layer_pattern="*-*-/*-",
            # The MTP draft KV cache takes no positional embedding; the indexer keeps its RoPE.
            position_embedding_type="none",
            rotary_base=10000,
            rotary_percent=1.0,
        ).cuda()
    for param in model.parameters():
        param.data = param.data.to(torch.bfloat16)
    if weights is None:
        # Identical weights on every replica: broadcast each TP shard from data-parallel rank 0.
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
        # Weight-storage probe: every GEMM weight, the MTP layer's included, is MCore MXFP8.
        for gemm, layers in (
            ("linear_qkv", (0, 2)),
            ("linear_proj", (0, 2)),
            ("linear_fc1", (1, 3)),
        ):
            for layer in layers:
                assert any(f"decoder.layers.{layer}." in w and gemm in w for w in stored), (
                    gemm,
                    layer,
                )
        for gemm in ("linear_qkv", "linear_proj", "linear_fc1", "linear_fc2"):
            assert any(w.startswith("mtp.") and gemm in w for w in stored), (gemm, stored)
    return model.eval(), weights


def _bias_drafts(controller, drafts):
    """Bias the main and MTP logits (see MtpCase) and record the MTP head's raw logits of the
    served request (row 0) for every draft forward, before the bias. Returns the recording and a
    function restoring the model's own forwards."""
    unwrapped = controller._unwrapped_model
    model = controller.inference_wrapped_model.model
    forward, mtp_step = model.forward, unwrapped.compute_mtp_single_step
    holds_low_tokens = parallel_state.get_tensor_model_parallel_rank() == 0
    recorded = []
    # Dummy MTP forwards (the async-scheduling primer's, on padding rows) are not recorded.
    in_dummy_forward = []
    dummy_forward = controller._run_dummy_serial_mtp_forward

    def recorded_dummy_forward(*args, **kwargs):
        in_dummy_forward.append(True)
        try:
            return dummy_forward(*args, **kwargs)
        finally:
            in_dummy_forward.pop()

    controller._run_dummy_serial_mtp_forward = recorded_dummy_forward

    def favor_main(logits, position_ids):
        if drafts == "accepted":
            logits[..., 0] += 100.0
        elif drafts == "mixed":
            rows = logits.view(-1, logits.size(-1))
            positions = position_ids.reshape(-1)
            assert rows.size(0) == positions.numel(), (logits.shape, position_ids.shape)
            # Row i predicts the token at position i + 1, which is favored as (i + 1) % 2.
            rows[torch.arange(rows.size(0), device=rows.device), (positions + 1) % 2] += 100.0
        return logits

    def biased_forward(*args, **kwargs):
        logits = forward(*args, **kwargs)
        if logits is not None and drafts != "rejected":
            position_ids = kwargs.get("position_ids", args[1] if len(args) > 1 else None)
            favor_main(logits, position_ids)
        return logits

    def biased_mtp_step(*args, **kwargs):
        hidden_states, logits = mtp_step(*args, **kwargs)
        if logits is not None:
            if not in_dummy_forward:
                recorded.append(logits[:1].detach().clone())
            if drafts != "rejected" and (logits.size(-1) == VOCAB_SIZE or holds_low_tokens):
                logits[..., 0] += 100.0
        return hidden_states, logits

    model.forward = biased_forward
    unwrapped.compute_mtp_single_step = biased_mtp_step

    def restore():
        model.forward = forward
        unwrapped.compute_mtp_single_step = mtp_step

    return recorded, restore


@contextmanager
def _mtp_engine(config, case, weights, role=None):
    model, _ = _mtp_model(config, weights)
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
            use_flashinfer_fused_rope=False,
            enable_prefix_caching=True,
            kv_transport_backend="nccl",
            disaggregation_role=role,
            dsa_backend="flashinfer",
            dsa_indexer_key_dtype=case.index_key_dtype,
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
    recorded, restore_logits = _bias_drafts(controller, case.drafts)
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
        for agent in (engine._kv_transfer_agent, engine._dsa_transfer_agent):
            close = getattr(agent, "close", None)
            if close is not None:
                close()
        for socket in getattr(engine, "zmq_sockets", []):
            socket.close(linger=0)
        if getattr(engine, "zmq_context", None) is not None:
            engine.zmq_context.term()
        restore_logits()
        delete_cuda_graphs()
        del engine, controller, context, model
        gc.collect()
        torch.cuda.empty_cache()


def _mtp_result(request):
    """Tokens, log-probs and tokens per step; then the top-n log-probs (aggregated only)."""
    tops = request.generated_top_n_logprobs or []
    return (
        list(request.generated_tokens),
        list(request.generated_log_probs),
        list(request.acceptance_step_lengths),
        [{int(token): value for token, value in top.items()} for top in tops],
    )


def _serve_mtp_aggregated(config, case, weights, prompts, count=GENERATE):
    results, logits = {}, {}
    with _mtp_engine(config, case, weights) as engine:
        for request_id, tokens in prompts.items():
            start = len(engine.recorded_mtp_logits)
            request = run_to_completion(
                engine, engine.add_request(request_id, tokens, _params(count, top_n=TOP_N))
            )
            results[request_id] = _mtp_result(request)
            logits[request_id] = engine.recorded_mtp_logits[start:]
    return results, logits


def _peer_rank(tp):
    """Prefill model groups pair with the next group of ``tp`` ranks: same TP rank."""
    return dist.get_rank() ^ tp


def _is_source(tp):
    return (dist.get_rank() // tp) % 2 == 0


def _exchange_with_peer(value, group, tp):
    values = [None] * dist.get_world_size()
    dist.all_gather_object(values, value, group=group)
    return values, values[_peer_rank(tp)]


def _poison_unread_pages(engine, pending, prompt_length):
    """NaN into what the decode must write before it reads: index keys and keys of every plane
    (the MTP draft plane included) past the prompt, in the last prompt block and in the
    continuation blocks. Values stay as allocated (masked value tails are zero-initialized)."""
    context = engine.context
    index_keys = context.dsa_memory_buffer
    # NVFP4 index keys are packed 64-key pages of bytes: poison whole pages past the prompt with
    # 0xFF (NaN FP8 scales).
    tokens_per_row = BLOCK // index_keys.size(2)
    poison = float("nan") if index_keys.is_floating_point() else 0xFF
    offset = prompt_length % BLOCK
    if offset:
        last = pending.local_blocks[-1]
        index_keys[:, last, -(-offset // tokens_per_row) :] = poison
        context.memory_buffer[0, :, last, offset:] = float("nan")
    for block in pending.continuation_blocks:
        index_keys[:, block] = poison
        context.memory_buffer[0, :, block] = float("nan")


def _admit_model_group(engine, request_id, tp):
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


MTP_CASES = [
    *(
        pytest.param(MtpCase(batch_invariant=True, drafts=d), id=f"bf16-tp1-batch_invariant-{d}")
        for d in ("rejected", "mixed", "accepted")
    ),
    *(
        pytest.param(MtpCase(mxfp8=mx, drafts=d), id=f"{'mxfp8' if mx else 'bf16'}-tp1-{d}")
        for mx in (False, True)
        for d in ("rejected", "mixed", "accepted")
    ),
    pytest.param(MtpCase(cuda_graphs=True, drafts="mixed"), id="bf16-tp1-cuda_graphs-mixed"),
    pytest.param(
        MtpCase(mxfp8=True, cuda_graphs=True, drafts="accepted"),
        id="mxfp8-tp1-cuda_graphs-accepted",
    ),
    *(
        pytest.param(
            MtpCase(tp=2, mxfp8=mx, drafts=d), id=f"{'mxfp8' if mx else 'bf16'}-tp2-sp-{d}"
        )
        for mx in (False, True)
        for d in ("rejected", "mixed", "accepted")
    ),
    pytest.param(
        MtpCase(tp=2, cuda_graphs=True, drafts="mixed"), id="bf16-tp2-sp-cuda_graphs-mixed"
    ),
    # NVFP4 index keys, incl. the MTP draft plane's, across the handoff.
    *(
        pytest.param(MtpCase(index_key_dtype="nvfp4", drafts=d), id=f"nvfp4-keys-tp1-{d}")
        for d in ("rejected", "accepted")
    ),
    pytest.param(
        MtpCase(tp=2, index_key_dtype="nvfp4", drafts="mixed"), id="nvfp4-keys-tp2-sp-mixed"
    ),
]


@pytest.fixture
def mtp_world(request):
    case = request.node.callspec.params["case"]
    if Utils.world_size % (2 * case.tp):
        pytest.skip(f"{Utils.world_size} ranks do not split into TP{case.tp} prefill + decode")
    Utils.initialize_model_parallel(case.tp, 1)
    control = dist.new_group(backend="gloo")
    yield control
    dist.destroy_process_group(control)
    _release_inference_buffers()
    Utils.destroy_model_parallel()


@requires_dsa_pair
@pytest.mark.parametrize("case", MTP_CASES)
@torch.inference_mode()
def test_disaggregated_dsa_mtp_matches_aggregated(monkeypatch, case, mtp_world):
    """Prefill on one model group, hand off, decode on another: tokens, log-probs, the accepted
    drafts per step and every draft forward's MTP logits equal aggregated serving bit for bit.
    The imported KV and index-key pages, the MTP draft plane's included, equal the prefill's; a
    cached block whose draft slot pairs with another token is not reused; pages the decode must
    write before reading (past the prompt) are NaN and never reach an output."""
    pytest.importorskip("cutlass.cute")
    if not dsa_gqa_flashinfer.HAVE_FLASHINFER_DSA:
        pytest.skip("FlashInfer's DSA kernels are not installed")
    control, tp = mtp_world, case.tp
    if case.index_key_dtype == "nvfp4" and not dsa_gqa_flashinfer.HAVE_FLASHINFER_DSA_NVFP4:
        pytest.skip("FlashInfer's NVFP4 indexer kernels are not installed")
    with (
        _batch_invariant(case.batch_invariant),
        _deterministic(case.exact and not case.batch_invariant),
    ):
        model_parallel_cuda_manual_seed(
            123, inference_rng_tracker=True, use_cudagraphable_rng=False, force_reset_rng=True
        )
        torch.manual_seed(123)
        config = _mtp_config(case)
        model, weights = _mtp_model(config)
        del model
        gemms = _count_gemms(monkeypatch) if case.mxfp8 else None

        generator = torch.Generator().manual_seed(11)
        draw = lambda n: torch.randint(VOCAB_SIZE, (n,), generator=generator).tolist()
        first = draw(MTP_PROMPTS[101])
        prompts = {
            101: first,
            103: first[:SHARED] + draw(MTP_PROMPTS[103] - SHARED),
            105: draw(MTP_PROMPTS[105]),
            107: draw(MTP_PROMPTS[107]),
            109: draw(MTP_PROMPTS[109]),
            111: first + draw(MTP_PROMPTS[111] - len(first)),
        }
        assert prompts[103][SHARED] != first[SHARED]
        label = f"{case}"

        page_minimums = []
        if not case.cuda_graphs:
            # Every sparse-attention call (main, MTP draft and commit forwards; aggregated,
            # prefill and decode): no negative page reaches FlashInfer, padding and unused blocks
            # take the dummy block's. Recorded without a sync; checked after each serve.
            attend = dsa_gqa_flashinfer.flashinfer_sparse_attention

            def checked_attention(*args, **kwargs):
                page_minimums.append(kwargs["plan"].page_table.min())
                return attend(*args, **kwargs)

            monkeypatch.setattr(
                dsa_gqa_flashinfer, "flashinfer_sparse_attention", checked_attention
            )

        def assert_no_negative_page():
            if not case.cuda_graphs:
                assert page_minimums and min(int(m) for m in page_minimums) >= 0
                page_minimums.clear()

        expected, expected_logits = _serve_mtp_aggregated(config, case, weights, prompts)
        assert_no_negative_page()
        repeat, repeat_logits = _serve_mtp_aggregated(config, case, weights, prompts)
        assert_no_negative_page()
        budget = LOGPROB_BUDGET[case.index_key_dtype]
        if case.exact:
            assert repeat == expected, f"{label}: aggregated serving is not reproducible"
            for request_id in prompts:
                assert len(repeat_logits[request_id]) == len(expected_logits[request_id])
                assert all(map(torch.equal, repeat_logits[request_id], expected_logits[request_id]))
        else:
            for request_id in prompts:
                delta, flipped = _divergence(
                    _without_steps(repeat[request_id]), _without_steps(expected[request_id]), budget
                )
                print(
                    f"DSA_MTP_AGG_FLOOR {label} request={request_id} max_logprob_delta={delta:.3e} "
                    f"first_flip={flipped}",
                    flush=True,
                )
        steps = [s for result in expected.values() for s in result[2][1:]]
        print(f"DSA_MTP_AGG {label} accepted-per-step {sorted(set(steps))}", flush=True)
        if case.drafts == "accepted":
            assert max(steps) == MTP_DEPTH + 1
        elif case.drafts == "mixed":
            assert {1, 2} <= set(steps) and max(steps) <= 2

        source = _is_source(tp)
        role = "prefill" if source else "decode"
        actuals = {}
        with _mtp_engine(config, case, weights, role) as engine:
            context = engine.context
            slot = context.mtp_kv_layer_slot
            assert slot == context.num_attention_layers - 1
            assert context.dsa_memory_buffer.size(0) == context.memory_buffer.size(1) == slot + 1
            dummy = context.kv_block_allocator.dummy_block_idx
            for request_id, tokens in prompts.items():
                metadata = state = None
                draft_calls = 0
                if source:
                    start = len(engine.recorded_mtp_logits)
                    request = run_to_completion(
                        engine,
                        engine.add_request(request_id, tokens, _params(1, do_kv_handoff=True)),
                    )
                    prefill_logits = engine.recorded_mtp_logits[start:]
                    draft_calls = len(prefill_logits)
                    # The prefill step's draft forwards are the aggregated run's first ones.
                    reference = expected_logits[request_id]
                    print(
                        f"DSA_MTP_PREFILL {label} request={request_id} draft_calls={draft_calls} "
                        f"shapes={[tuple(t.shape) for t in prefill_logits]}",
                        flush=True,
                    )
                    if case.exact:
                        assert all(
                            map(torch.equal, prefill_logits[:MTP_DEPTH], reference[:MTP_DEPTH])
                        )
                    metadata, state = snapshot_source(engine, request, request_id)
                    assert_no_negative_page()
                    assert len(metadata["kv_meta"]["resume_tokens"]) == MTP_DEPTH + 1
                    kv_meta = metadata["kv_meta"]
                    for rank_meta in kv_meta.get("tp_metas", [kv_meta]):
                        assert rank_meta["num_layers_global"] == slot + 1
                        assert rank_meta["dsa"]["num_layers_global"] == slot + 1
                    assert dummy not in metadata["block_ids"] and min(metadata["block_ids"]) >= 0
                    # The prompt's MTP draft plane holds real KV and index keys.
                    plane = state["kv"][:, slot].flatten(1, 2)[:, : len(tokens) - 1]
                    assert torch.isfinite(plane).all() and plane.count_nonzero() > 0
                    index_plane = state["dsa"][slot]
                    if index_plane.is_floating_point():
                        index_plane = index_plane.flatten(0, 1)[: len(tokens) - 1]
                        assert torch.isfinite(index_plane).all()
                    assert index_plane.count_nonzero() > 0
                _, peer = _exchange_with_peer(
                    (metadata, state, draft_calls) if source else None, control, tp
                )
                pending = future = None
                if not source:
                    metadata, state, draft_calls = peer
                    future = _enqueue_decode_handoff(
                        engine, metadata, tokens, _params(), request_id
                    )
                    (pending,) = engine._pending_kv_imports
                    assert pending.cached_prefix_block_count == MTP_CACHED_BLOCKS[request_id]
                    owned = pending.local_blocks + pending.continuation_blocks
                    assert min(owned) >= 0 and dummy not in owned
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
                    # Every plane of the imported (and locally cached) prompt pages, the MTP
                    # draft plane included, equals the prefill's bytes.
                    assert_import_equal(engine, pending, state, len(tokens))
                    _poison_unread_pages(engine, pending, len(tokens))
                    start = len(engine.recorded_mtp_logits)
                    _admit_model_group(engine, request_id, tp)
                    actual = _mtp_result(run_to_completion(engine, future))
                    decode_logits = engine.recorded_mtp_logits[start:]
                    print(
                        f"DSA_MTP_DISAGG {label} request={request_id} "
                        f"cached_blocks={pending.cached_prefix_block_count} tokens={actual[0]} "
                        f"steps={actual[2]} expected_steps={expected[request_id][2]}",
                        flush=True,
                    )
                    if case.exact:
                        # Tokens, log-probs and tokens per step (handoffs carry no top-n).
                        assert actual[:3] == expected[request_id][:3]
                        # The prefill step ran the first draft forwards; the decode the rest.
                        reference = expected_logits[request_id]
                        assert len(decode_logits) == len(reference) - MTP_DEPTH, draft_calls
                        assert all(map(torch.equal, decode_logits, reference[MTP_DEPTH:]))
                    else:
                        actuals[request_id] = actual
                    assert all(torch.isfinite(logits).all() for logits in decode_logits)
                    assert_no_negative_page()
                dist.barrier(group=control)
            assert_released(engine)

        # After the disaggregated engine closes: a decode model group re-anchors a reference by
        # aggregated serving on its own ranks, which hold identical results and so stay in step.
        failure = None
        try:
            for request_id, actual in actuals.items():
                tokens = prompts[request_id]
                delta, flips = _compare(
                    _without_steps(actual),
                    _without_steps(expected[request_id]),
                    budget,
                    lambda history: _without_steps(
                        _serve_mtp_aggregated(
                            config,
                            case,
                            weights,
                            {request_id: tokens + history},
                            GENERATE - len(history),
                        )[0][request_id]
                    ),
                )
                print(
                    f"DSA_MTP_DISAGG_DELTA {label} request={request_id} "
                    f"max_logprob_delta={delta:.3e} flips={flips}",
                    flush=True,
                )
                assert delta < budget, f"request {request_id}: log-prob delta {delta:.3e}"
        except AssertionError as error:
            failure = f"rank {dist.get_rank()}: {error}"
        failures, _ = _exchange_with_peer(failure, control, tp)
        assert failures == [None] * len(failures), failures
        if gemms is not None:
            print(f"MXFP8 GEMM calls: {gemms}", flush=True)
            assert gemms["mcore_mxfp8"] > 0 and gemms["te_quantized"] == 0


def _without_steps(result):
    """(tokens, log-probs, top-n log-probs) of an MTP result, as `_divergence` takes them."""
    return result[0], result[1], result[3]


@contextmanager
def _deterministic(enabled):
    if not enabled:
        yield
        return
    set_deterministic_mode(True)
    try:
        yield
    finally:
        set_deterministic_mode(None)
