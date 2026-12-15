# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Unit tests for the controller half of the MTP KV cache (`MTPControllerMixin`).

Two things are covered:

  * `_mtp_fused_forward_varlen` -- the per-step fused forward that refreshes every COMMITTED
    position's draft KV from the MAIN model hidden states, so committed KV never carries a stale
    chained-draft-hidden value, and runs draft depth 0 in the same forward: each drafting
    request's last row is its draft-0 row (its last main hidden with the newly sampled token).
    It packs one varlen roll-by-one forward covering both decode requests (their accepted-draft
    positions) and prefill requests (their chunk positions). `_mtp_fused_forward_fixed` is its
    fixed-shape (CUDA-graphed) layout on decode-only steps.
  * `_compute_serial_mtp_and_sample` -- the draft loop that consumes it: which requests draft,
    which CUDA-graph key is replayed, and whether every causal read has valid KV.

Both are pure tensor assembly around one model call, so they are driven against a fake context
and a fake model that record what they were handed. The assertions target the arithmetic that
is easy to get wrong and expensive to debug on real hardware: the per-request write START
positions and append COUNTS, which differ between a fresh prompt, a continuation chunk, and a
prefix-cache hit.
"""

from types import MethodType, SimpleNamespace
from unittest import mock

import pytest
import torch

from megatron.core.inference.contexts.dynamic_context import DynamicInferenceContext
from megatron.core.inference.contexts.mtp_context_mixin import MTPContextMixin
from megatron.core.inference.contexts.mtp_metadata import MTPMetadata
from megatron.core.inference.text_generation_controllers.mtp_controller_mixin import (
    MTPControllerMixin,
    build_mtp_commit_row_indices,
    moe_runs_before_attention,
)
from megatron.core.inference.text_generation_controllers.text_generation_controller import (
    TextGenerationController,
)
from megatron.core.transformer.attention import SelfAttention
from megatron.core.transformer.enums import InferenceCudaGraphScope
from megatron.core.transformer.moe.moe_layer import MoELayer
from megatron.core.transformer.moe.token_dispatcher_inference import NVLSAllGatherVDispatcher

DEVICE = "cuda"
HIDDEN_SIZE = 8
MAX_REQUESTS = 8
MAX_KV_BLOCK_COUNT = 4
VOCAB_SIZE = 16


def _make_context(
    num_decode_requests: int = 0,
    prefill_query_lengths=(),
    prefill_kv_offsets=(),
    request_ids=None,
    chunked_prefill_request_id: int = -1,
    paused_request_count: int = 0,
    num_speculative_tokens: int = 2,
    max_tokens: int = 64,
):
    """A fake `DynamicInferenceContext` exposing only what `_mtp_fused_forward_varlen` reads.

    `_mtp_setup_prefill_step` records its kwargs instead of touching GPU metadata; the real
    bookkeeping it performs is covered separately in
    `tests/unit_tests/inference/contexts/test_dynamic_context_mtp_kv_cache.py`.
    """
    num_prefill = len(prefill_query_lengths)
    num_active = num_decode_requests + num_prefill
    total = paused_request_count + num_active

    # Per-request CPU state, in full max_requests-sized buffers so the active-slice indexing in
    # the implementation is exercised rather than bypassed.
    request_query_lengths = torch.zeros(MAX_REQUESTS, dtype=torch.int32)
    request_kv_length_offsets = torch.zeros(MAX_REQUESTS, dtype=torch.int32)
    ids = torch.full((MAX_REQUESTS,), -1, dtype=torch.int32)
    if request_ids is None:
        request_ids = list(range(100, 100 + num_active))
    for i in range(num_active):
        ids[paused_request_count + i] = request_ids[i]
    for i, (q, off) in enumerate(zip(prefill_query_lengths, prefill_kv_offsets)):
        row = paused_request_count + num_decode_requests + i
        request_query_lengths[row] = q
        request_kv_length_offsets[row] = off

    # Distinct block ids per request so a mis-sliced block table shows up as wrong values.
    request_to_kv_block_ids = torch.full((MAX_REQUESTS, MAX_KV_BLOCK_COUNT), -1, dtype=torch.int32)
    for r in range(MAX_REQUESTS):
        request_to_kv_block_ids[r] = torch.arange(
            r * MAX_KV_BLOCK_COUNT, (r + 1) * MAX_KV_BLOCK_COUNT, dtype=torch.int32
        )

    gpu_view = SimpleNamespace(
        # Non-trivial token ids so a roll-by-one off-by-one is visible in the assertions.
        token_to_input_ids=torch.arange(1000, 1000 + max_tokens, dtype=torch.int64, device=DEVICE),
        mha_block_table=torch.zeros(
            (MAX_REQUESTS, MAX_KV_BLOCK_COUNT), dtype=torch.int32, device=DEVICE
        ),
        # The step's GPU bookkeeping, which the EP dummy MTP forwards must leave intact.
        _buf=torch.zeros(64, dtype=torch.uint8, device=DEVICE),
        real_token_count=torch.zeros(1, dtype=torch.int32, device=DEVICE),
    )

    context = SimpleNamespace(
        # Execution state the MTP phase parks and restores. Present so the REAL
        # `_mtp_forward_phase` can be bound below rather than stubbed: it also performs the
        # end-of-phase cleanups (`end_forward`, releasing the hidden states) that these tests
        # assert on, and a no-op scope would drop them silently.
        active_attn_metadata=None,
        graph_attn_metadata={
            "mha_metadata": SimpleNamespace(state_data={}, _max_seqlen_q=0, _max_seqlen_k=0)
        },
        non_graph_attn_metadata={
            "mha_metadata": SimpleNamespace(state_data={}, _max_seqlen_q=0, _max_seqlen_k=0)
        },
        active_token_count=0,
        padded_active_token_count=0,
        _using_cuda_graph_this_step=False,
        enable_mtp_kv_cache=True,
        paused_request_count=paused_request_count,
        total_request_count=total,
        num_prefill_requests=num_prefill,
        max_tokens=max_tokens,
        max_requests=MAX_REQUESTS,
        chunked_prefill_request_id=chunked_prefill_request_id,
        num_speculative_tokens=num_speculative_tokens,
        request_query_lengths=request_query_lengths,
        request_kv_length_offsets=request_kv_length_offsets,
        request_ids=ids,
        request_to_kv_block_ids=request_to_kv_block_ids,
        gpu_view=gpu_view,
        _nvls_dispatcher=None,
        inference_cuda_graph_scope=InferenceCudaGraphScope.none,
        mtp_decoder_hidden_states=None,
        setup_prefill_calls=[],
        finalize_prefill_calls=0,
    )

    context._mtp_forward_phase = MethodType(MTPContextMixin._mtp_forward_phase, context)
    # The real lookup, so a chunked id with no active row behaves as it does in the engine.
    context.get_index_of_chunked_prefill_request = MethodType(
        DynamicInferenceContext.get_index_of_chunked_prefill_request, context
    )

    def _setup_prefill_step(**kwargs):
        context.setup_prefill_calls.append(kwargs)

    context._mtp_setup_prefill_step = _setup_prefill_step
    # Records draft-depth setups; their GPU writes are covered in
    # tests/unit_tests/inference/contexts/test_dynamic_context_mtp_kv_cache.py.
    context._mtp_setup_decode_step = mock.Mock()
    context.using_cuda_graph_this_step = lambda: False

    # A REAL MTPMetadata, so the chunk-boundary carry's id+position gating is exercised rather
    # than stubbed. Its GPU bookkeeping is covered separately in
    # tests/unit_tests/inference/contexts/test_dynamic_context_mtp_kv_cache.py.
    context.mtp_metadata = MTPMetadata(
        enabled=True,
        max_requests=MAX_REQUESTS,
        max_kv_block_count=MAX_KV_BLOCK_COUNT,
        block_size_tokens=8,
        dummy_block_idx=-1,
        block_table_dtype=torch.int32,
        hidden_size=HIDDEN_SIZE,
        hidden_dtype=torch.float32,
    )
    context.mtp_metadata.allocate(device=torch.device(DEVICE))

    # The fused forward finalises by calling `end_forward` directly; count it so the tests can
    # still assert that it ran exactly once per issued forward.
    _end_forward = context.mtp_metadata.end_forward

    def _counting_end_forward():
        context.finalize_prefill_calls += 1
        _end_forward()

    context.mtp_metadata.end_forward = _counting_end_forward
    return context


def _seed_carry(context, req_id: int, position: int, fill: float = 99.0):
    """Seed the chunk-boundary carry exactly as a prior chunk's fused forward would have."""
    context.mtp_metadata.carry_chunk_boundary(
        hidden=_hidden(1, fill=fill), req_id=req_id, position=position
    )


def _make_model():
    """A fake unwrapped model recording every MTP-layer call.

    `all_forwards` is the EP-relevant log: one entry per forward that drives the MTP layer's
    MoE all-to-all, tagged by which path issued it. Real and idle ranks must produce the same
    number of entries, in the same graph/eager mode, or the collective mismatches.
    """
    calls = []
    all_forwards = []

    def forward_single_position(**kwargs):
        calls.append(kwargs)
        all_forwards.append(("mtp_layer", kwargs))
        return None

    model = SimpleNamespace(
        mtp=SimpleNamespace(
            layers=[SimpleNamespace(forward_single_position=forward_single_position)],
            mtp_use_repeated_layer=True,
            modules=lambda: [],
        ),
        embedding=object(),
        mtp_layer_calls=calls,
        all_forwards=all_forwards,
        fused_calls=[],
    )
    model.compute_mtp_single_step = lambda **kwargs: _record_fused_forward(model, kwargs)
    return model


def _record_fused_forward(model, kwargs):
    """Record a fused commit + draft-0 call: `compute_mtp_single_step` with `draft_rows`.

    The fused forward shares the draft step's entry point, so the fakes log it apart from the
    draft steps, as `model.fused_calls` / "mtp_fused" (and in `model.mtp_layer_calls`, the log
    of MTP-layer forwards over packed rows). It returns the draft rows' hidden states and zero
    logits, as the real forward returns one row per request slot.
    """
    call = dict(
        hidden_states=kwargs["hidden_states"],
        next_token_ids=kwargs["next_token_ids"],
        position_ids=kwargs["position_ids"],
        eager=kwargs.get("eager", False),
        cache_key=kwargs.get("cache_key"),
        mtp_inference_context=kwargs.get("mtp_inference_context"),
        draft_rows=kwargs["draft_rows"].clone(),
    )
    model.fused_calls.append(call)
    model.mtp_layer_calls.append(call)
    model.all_forwards.append(("mtp_fused", call))
    hidden = kwargs["hidden_states"]
    rows = kwargs["draft_rows"].clamp(max=hidden.shape[0] - 1)
    logits = torch.zeros((rows.numel(), 1, VOCAB_SIZE), device=DEVICE)
    return hidden.index_select(0, rows), logits


def _make_controller(context, model, sp_enabled: bool = False, tp_size: int = 1):
    controller = TextGenerationController.__new__(TextGenerationController)
    controller.num_speculative_tokens = context.num_speculative_tokens
    controller.num_mtp_depths = context.num_speculative_tokens
    controller.vocab_size = VOCAB_SIZE
    controller.model_config = SimpleNamespace(
        params_dtype=torch.float32,
        hidden_size=HIDDEN_SIZE,
        expert_model_parallel_size=1,
        moe_pad_experts_for_cuda_graph_inference=False,
    )
    controller.inference_wrapped_model = SimpleNamespace(
        inference_context=context, tp_group=None, model=model
    )
    controller._unwrapped_model = model
    controller._language_model = model
    controller._sp_enabled = sp_enabled
    controller._tp_size = tp_size
    controller._is_last_pp_stage = True
    controller.model_is_pipeline_parallel = False
    controller._mtp_resolved_padded_count = None
    controller._accepted_token_counts_per_request = torch.zeros(
        MAX_REQUESTS, dtype=torch.int64, device=DEVICE
    )
    # Newly sampled base tokens 500, 501, ...: the draft-0 rows' input tokens.
    controller._sampled_tokens_cuda = torch.arange(
        500, 500 + MAX_REQUESTS, dtype=torch.int64, device=DEVICE
    )
    controller._last_accepted_seq_indices_buf = torch.zeros(
        MAX_REQUESTS, dtype=torch.int64, device=DEVICE
    )
    controller._mtp_commit_row_indices_buf = build_mtp_commit_row_indices(
        MAX_REQUESTS, controller.num_speculative_tokens, DEVICE
    )
    controller._alloc_mtp_commit_graph_inputs(MAX_REQUESTS)
    return controller


def _hidden(num_tokens: int, fill=None):
    """Packed hidden states shaped [tokens, 1, H]; each row carries its own index as its value."""
    if fill is not None:
        return torch.full((num_tokens, 1, HIDDEN_SIZE), float(fill), device=DEVICE)
    return (
        torch.arange(num_tokens, dtype=torch.float32, device=DEVICE)
        .view(-1, 1, 1)
        .expand(-1, 1, HIDDEN_SIZE)
        .contiguous()
    )


def _row_ids(hidden_states):
    """Recover the per-row index encoded by `_hidden` (identifies which hidden was packed)."""
    return hidden_states[:, 0, 0].cpu().tolist()


def _fused_varlen(
    controller,
    context,
    model,
    hidden,
    num_decode_requests,
    active_request_count,
    base_position,
    token_row_indices=None,
    last_accepted=None,
):
    """Run `_mtp_fused_forward_varlen` the way the step does and return its (hidden, logits).

    Each request's last accepted row defaults to where verification puts it: decode request r's
    row `r * stride + a_r` (through the async row map, if any) and a prefill request's last
    chunk row. A mid-prompt chunked request (the last active row) does not draft.
    """
    stride = controller.num_speculative_tokens + 1
    if last_accepted is None:
        accepted = controller._accepted_token_counts_per_request[:num_decode_requests].cpu()
        rows = [r * stride + int(accepted[r]) for r in range(num_decode_requests)]
        if token_row_indices is not None:
            rows = [int(token_row_indices[row]) for row in rows]
        active_slice = slice(context.paused_request_count, context.total_request_count)
        q_list = context.request_query_lengths[active_slice][
            num_decode_requests:active_request_count
        ].tolist()
        end = num_decode_requests * stride
        for q in q_list:
            end += q
            rows.append(end - 1)
        last_accepted = rows
    controller._last_accepted_seq_indices = torch.tensor(
        last_accepted, dtype=torch.int64, device=DEVICE
    )
    chunked_row = context.get_index_of_chunked_prefill_request(safe=True)
    num_draft_requests = active_request_count - int(chunked_row >= context.paused_request_count)
    padded_count = active_request_count
    if controller._sp_enabled:
        tp = controller._tp_size
        padded_count = (active_request_count + tp - 1) // tp * tp
    return controller._mtp_fused_forward_varlen(
        context,
        model,
        hidden,
        num_decode_requests=num_decode_requests,
        active_request_count=active_request_count,
        padded_count=padded_count,
        base_position=base_position,
        num_draft_requests=num_draft_requests,
        token_row_indices=token_row_indices,
    )


class TestMtpCommitPassDecode:
    """Decode requests: refresh the accepted drafts' positions, then write the draft-0 row."""

    def test_refreshes_accepted_draft_positions(self):
        """Request r rewrites its a_r accepted positions starting at `base - 1 - a_r`, then
        writes its draft-0 row at `base - 1` from its last accepted hidden and sampled token."""
        context = _make_context(num_decode_requests=2)
        model = _make_model()
        controller = _make_controller(context, model)
        controller._accepted_token_counts_per_request[:2] = torch.tensor(
            [2, 1], device=DEVICE, dtype=torch.int64
        )
        base_position = torch.tensor([10, 7], device=DEVICE)
        stride = context.num_speculative_tokens + 1  # 3 forwarded tokens per decode request

        hidden, logits = _fused_varlen(
            controller, context, model, _hidden(2 * stride), 2, 2, base_position
        )

        call = context.setup_prefill_calls[-1]
        assert call["append_counts"].cpu().tolist() == [3, 2]
        # The run starts at base - 1 - a_r and ends with the draft-0 row at base - 1.
        assert call["request_start_positions"].cpu().tolist() == [7, 5]
        assert call["draft_rows"].cpu().tolist() == [False, False, True, False, True]

        # Hiddens are the main hiddens for the accepted forwarded tokens: request 0 contributes
        # rows 0,1 of its stride-3 slot and its last accepted row 2; request 1 contributes row 0
        # of its slot (index 3) and its last accepted row 4.
        forward = model.mtp_layer_calls[-1]
        assert _row_ids(forward["hidden_states"]) == [0, 1, 2, 3, 4]
        # Tokens are rolled by one: entry at position p consumes t_{p+1}; the draft-0 rows take
        # the newly sampled tokens.
        token_ids = forward["next_token_ids"].view(-1).cpu().tolist()
        assert token_ids == [1001, 1002, 500, 1004, 501]
        # The returned depth-0 outputs are each request's draft-0 row.
        assert forward["draft_rows"].cpu().tolist() == [2, 4]
        assert _row_ids(hidden) == [2, 4] and logits.shape == (2, 1, VOCAB_SIZE)
        assert context.finalize_prefill_calls == 1

    def test_async_compaction_reads_each_request_from_its_own_forward_rows(self):
        """After async compaction, rows come from the pending forward through the row map.

        The pending forward ran requests A, B and C in rows 0-2, 3-5 and 6-8. A finished, and
        compaction moved C into A's slot, so the batch is now (C, B) while the hidden states and
        input tokens keep the forward's order. C must commit rows 6 and 7, not A's rows 0 and 1,
        and draft from its last accepted row 8.
        """
        context = _make_context(num_decode_requests=2)
        model = _make_model()
        controller = _make_controller(context, model)
        controller._accepted_token_counts_per_request[:2] = torch.tensor(
            [2, 1], device=DEVICE, dtype=torch.int64
        )
        token_row_indices = torch.tensor([6, 7, 8, 3, 4, 5], device=DEVICE)

        _fused_varlen(
            controller,
            context,
            model,
            _hidden(9),
            2,
            2,
            torch.tensor([30, 7], device=DEVICE),
            token_row_indices=token_row_indices,
        )

        call = context.setup_prefill_calls[-1]
        assert call["append_counts"].cpu().tolist() == [3, 2]
        assert call["request_start_positions"].cpu().tolist() == [27, 5]
        forward = model.mtp_layer_calls[-1]
        assert _row_ids(forward["hidden_states"]) == [6, 7, 8, 3, 4]
        assert forward["next_token_ids"].view(-1).cpu().tolist() == [1007, 1008, 500, 1004, 501]

    def test_request_with_no_accepted_drafts_writes_only_its_draft_row(self):
        """A rejected-everything request contributes its draft-0 row alone, at `base - 1`."""
        context = _make_context(num_decode_requests=2)
        model = _make_model()
        controller = _make_controller(context, model)
        controller._accepted_token_counts_per_request[:2] = torch.tensor(
            [0, 2], device=DEVICE, dtype=torch.int64
        )

        _fused_varlen(
            controller, context, model, _hidden(2 * 3), 2, 2, torch.tensor([9, 12], device=DEVICE)
        )

        call = context.setup_prefill_calls[-1]
        assert call["append_counts"].cpu().tolist() == [1, 3]
        assert call["request_start_positions"].cpu().tolist() == [8, 9]
        # Request 0's last accepted row (0), then request 1's rows 3 and 4 and its row 5.
        assert _row_ids(model.mtp_layer_calls[-1]["hidden_states"]) == [0, 3, 4, 5]
        assert model.mtp_layer_calls[-1]["next_token_ids"].view(-1).cpu().tolist() == [
            500,
            1004,
            1005,
            501,
        ]

    def test_all_rejected_still_runs_one_forward_of_draft_rows(self):
        """All drafts rejected and no prefill: the forward still writes each draft-0 row."""
        context = _make_context(num_decode_requests=2)
        model = _make_model()
        controller = _make_controller(context, model)
        controller._accepted_token_counts_per_request[:2] = 0
        controller._mtp_dummy_prefill_forward = mock.Mock()

        _fused_varlen(
            controller, context, model, _hidden(2 * 3), 2, 2, torch.tensor([9, 12], device=DEVICE)
        )

        controller._mtp_dummy_prefill_forward.assert_not_called()
        call = context.setup_prefill_calls[-1]
        assert call["append_counts"].cpu().tolist() == [1, 1]
        assert call["request_start_positions"].cpu().tolist() == [8, 11]
        assert _row_ids(model.mtp_layer_calls[-1]["hidden_states"]) == [0, 3]
        assert context.finalize_prefill_calls == 1

    def test_returns_nothing_when_no_request_has_a_row(self):
        """Only a one-token mid-prompt chunk: no row to write, so the caller's dummy forward
        keeps the EP forward count."""
        context = _make_context(
            prefill_query_lengths=(1,),
            prefill_kv_offsets=(0,),
            request_ids=[42],
            chunked_prefill_request_id=42,
        )
        model = _make_model()
        controller = _make_controller(context, model)
        controller._mtp_dummy_prefill_forward = mock.Mock()

        out = _fused_varlen(
            controller, context, model, _hidden(1), 0, 1, torch.tensor([1], device=DEVICE)
        )

        assert out == (None, None)
        controller._mtp_dummy_prefill_forward.assert_called_once()
        assert model.fused_calls == []
        assert context.setup_prefill_calls == []


class TestMtpCommitPassPrefill:
    """Prefill requests: seed the chunk's positions, with the chunk/prefix-cache distinction."""

    def test_fresh_prompt_seeds_every_position_ending_with_the_draft_row(self):
        """`off == 0`: seed positions 0..q-2, and the draft-0 row writes q-1."""
        context = _make_context(prefill_query_lengths=(5,), prefill_kv_offsets=(0,))
        model = _make_model()
        controller = _make_controller(context, model)

        _fused_varlen(
            controller, context, model, _hidden(5), 0, 1, torch.tensor([5], device=DEVICE)
        )

        call = context.setup_prefill_calls[-1]
        assert call["append_counts"].cpu().tolist() == [5]
        assert call["request_start_positions"].cpu().tolist() == [0]
        assert call["draft_rows"].cpu().tolist() == [False] * 4 + [True]
        forward = model.mtp_layer_calls[-1]
        assert _row_ids(forward["hidden_states"]) == [0, 1, 2, 3, 4]
        assert forward["next_token_ids"].view(-1).cpu().tolist() == [1001, 1002, 1003, 1004, 500]
        assert forward["draft_rows"].cpu().tolist() == [4]

    def test_continuation_chunk_seeds_the_straddling_position(self):
        """Own prior chunk: the boundary position `off-1` is seeded from the carried hidden."""
        context = _make_context(
            prefill_query_lengths=(3,), prefill_kv_offsets=(8,), request_ids=[42]
        )
        model = _make_model()
        controller = _make_controller(context, model)
        # The previous chunk of THIS request left its last hidden behind, at the position
        # its seam will ask for (off - 1 == 7).
        _seed_carry(context, req_id=42, position=7)

        _fused_varlen(
            controller, context, model, _hidden(3), 0, 1, torch.tensor([11], device=DEVICE)
        )

        call = context.setup_prefill_calls[-1]
        # count == q + 1 and start == off-1: the straddling entry, the body, the draft-0 row.
        assert call["append_counts"].cpu().tolist() == [4]
        assert call["request_start_positions"].cpu().tolist() == [7]
        forward = model.mtp_layer_calls[-1]
        # The carried hidden leads, then this chunk's roll-by-one hiddens, then its last row.
        assert _row_ids(forward["hidden_states"]) == [99.0, 0, 1, 2]
        # The boundary entry consumes this chunk's FIRST token t_off.
        assert forward["next_token_ids"].view(-1).cpu().tolist() == [1000, 1001, 1002, 500]

    def test_prefix_cache_hit_starts_at_off_with_no_seam(self):
        """`off > 0` with no own prior chunk: no carry matches, so the run starts at `off`.

        On a prefix-cache hit the skipped prefix was computed by a DIFFERENT request whose
        activations are gone, so no seam is written -- and none is needed. Every inherited entry
        is already correct for this request, INCLUDING off-1: `_compute_prefix_match` declines to
        inherit the last matched block, so t_off is the first token of that given-up block, still
        inside the hash-matched prefix and therefore identical for every sibling. The one entry
        that genuinely diverges sits at the end of the block this request now owns, where the
        body rows below write it from this request's own hidden.
        """
        context = _make_context(
            prefill_query_lengths=(3,), prefill_kv_offsets=(8,), request_ids=[42]
        )
        model = _make_model()
        controller = _make_controller(context, model)
        assert not context.mtp_metadata.chunk_boundary_valid  # no own prior chunk

        _fused_varlen(
            controller, context, model, _hidden(3), 0, 1, torch.tensor([11], device=DEVICE)
        )

        call = context.setup_prefill_calls[-1]
        assert call["append_counts"].cpu().tolist() == [3]
        assert call["request_start_positions"].cpu().tolist() == [
            8
        ], "the prefix-cache hit wrote a seam into an inherited block"
        forward = model.mtp_layer_calls[-1]
        assert _row_ids(forward["hidden_states"]) == [0, 1, 2]
        assert forward["next_token_ids"].view(-1).cpu().tolist() == [1001, 1002, 500]

    def test_boundary_hidden_from_another_request_is_not_reused(self):
        """A carried hidden only applies to the request that produced it."""
        context = _make_context(
            prefill_query_lengths=(3,), prefill_kv_offsets=(8,), request_ids=[42]
        )
        model = _make_model()
        controller = _make_controller(context, model)
        # A stale boundary left by a DIFFERENT request.
        _seed_carry(context, req_id=7, position=7)

        _fused_varlen(
            controller, context, model, _hidden(3), 0, 1, torch.tensor([11], device=DEVICE)
        )

        call = context.setup_prefill_calls[-1]
        assert call["append_counts"].cpu().tolist() == [3]
        assert call["request_start_positions"].cpu().tolist() == [8]
        # The other request's hidden must not appear in the packed batch.
        assert 99.0 not in _row_ids(model.mtp_layer_calls[-1]["hidden_states"])

    def test_a_carry_at_the_wrong_position_raises(self):
        """A carry only applies at the position it recorded, and a mismatch is a bug.

        `_compute_prefix_match` takes no prefix skip for a carry-holding continuation chunk (it
        may still inherit matched blocks contiguous with its inherited run; a match after a gap
        is declined), so its seam lands exactly at the carried position. Reaching the fused
        forward with a mismatch means that back-off stopped holding, and skipping the seam would
        leave a committed position unwritten -- a silent acceptance regression.
        """
        context = _make_context(
            prefill_query_lengths=(3,), prefill_kv_offsets=(8,), request_ids=[42]
        )
        model = _make_model()
        controller = _make_controller(context, model)
        # Same request id, but recorded at position 3 while this chunk's seam is at off - 1 == 7.
        _seed_carry(context, req_id=42, position=3)

        with pytest.raises(AssertionError, match="sits at position 3"):
            _fused_varlen(
                controller, context, model, _hidden(3), 0, 1, torch.tensor([11], device=DEVICE)
            )

    def test_in_flight_chunk_carries_its_last_hidden_forward(self):
        """The chunked request's final hidden is kept for the next chunk's boundary entry, and
        the mid-prompt request writes no draft-0 row."""
        context = _make_context(
            prefill_query_lengths=(4,),
            prefill_kv_offsets=(0,),
            request_ids=[42],
            chunked_prefill_request_id=42,
        )
        model = _make_model()
        controller = _make_controller(context, model)

        _fused_varlen(
            controller, context, model, _hidden(4), 0, 1, torch.tensor([4], device=DEVICE)
        )

        call = context.setup_prefill_calls[-1]
        assert call["append_counts"].cpu().tolist() == [3]
        assert not call["draft_rows"].any()
        meta = context.mtp_metadata
        assert meta.chunk_boundary_valid
        assert meta.chunk_boundary_req_id == 42
        assert meta.chunk_boundary_hidden.shape == (1, 1, HIDDEN_SIZE)
        # off=0, q=4 -> this chunk's last prompt position is 3, the next chunk's seam position.
        assert meta.chunk_boundary_position == 3
        # The LAST hidden of this chunk (row 3) is the one carried.
        assert _row_ids(meta.chunk_boundary_hidden) == [3]

    def test_boundary_hidden_is_cleared_when_no_chunk_is_in_flight(self):
        """A finished chunk must not leave a boundary a later request could match.

        The carry belongs to request 7, which is not in this step's batch -- the case where no
        one consumes it. Request 42 seeds a fresh prompt alongside, so the step still runs a
        real fused forward. The carry for a request that IS present is covered by the
        continuation scenarios, which consume it at its recorded seam before this same clear.
        """
        context = _make_context(
            prefill_query_lengths=(4,),
            prefill_kv_offsets=(0,),
            request_ids=[42],
            chunked_prefill_request_id=-1,
        )
        model = _make_model()
        controller = _make_controller(context, model)
        _seed_carry(context, req_id=7, position=3)

        _fused_varlen(
            controller, context, model, _hidden(4), 0, 1, torch.tensor([4], device=DEVICE)
        )

        assert not context.mtp_metadata.chunk_boundary_valid
        assert context.mtp_metadata.chunk_boundary_req_id == -1

    def test_carried_hidden_is_detached_from_the_step_that_produced_it(self):
        """The carry must be a private copy: the next step's hidden buffer is reused/freed."""
        context = _make_context(
            prefill_query_lengths=(4,),
            prefill_kv_offsets=(0,),
            request_ids=[42],
            chunked_prefill_request_id=42,
        )
        model = _make_model()
        controller = _make_controller(context, model)
        gathered = _hidden(4)

        _fused_varlen(controller, context, model, gathered, 0, 1, torch.tensor([4], device=DEVICE))
        carried_before = _row_ids(context.mtp_metadata.chunk_boundary_hidden)
        gathered.fill_(-1.0)  # simulate the buffer being overwritten next step

        assert _row_ids(context.mtp_metadata.chunk_boundary_hidden) == carried_before


class TestMtpCommitPassMixedBatch:
    """Decode and prefill requests packed into one varlen forward, decode-first."""

    def test_decode_and_prefill_are_packed_decode_first(self):
        context = _make_context(
            num_decode_requests=1, prefill_query_lengths=(4,), prefill_kv_offsets=(0,)
        )
        model = _make_model()
        controller = _make_controller(context, model)
        controller._accepted_token_counts_per_request[:1] = 2
        stride = context.num_speculative_tokens + 1

        _fused_varlen(
            controller,
            context,
            model,
            _hidden(stride + 4),
            1,
            2,
            torch.tensor([10, 4], device=DEVICE),
        )

        call = context.setup_prefill_calls[-1]
        assert call["append_counts"].cpu().tolist() == [3, 4]
        assert call["request_start_positions"].cpu().tolist() == [7, 0]
        # Decode rows (slot 0: hiddens 0,1 and draft row 2) precede prefill rows (offset by
        # decode_len=3: body 3,4,5 and draft row 6).
        forward = model.mtp_layer_calls[-1]
        assert _row_ids(forward["hidden_states"]) == [0, 1, 2, 3, 4, 5, 6]
        assert forward["next_token_ids"].view(-1).cpu().tolist() == [
            1001,
            1002,
            500,
            1004,
            1005,
            1006,
            501,
        ]
        assert forward["draft_rows"].cpu().tolist() == [2, 6]
        # The block table covers every active request, in active-slice order.
        assert call["block_table_prefill"].shape[0] == 2
        assert call["padded_request_count"] == 2

    def test_draft_rows_of_several_prefills_stay_inside_their_runs(self):
        """Each prefill request's draft-0 row directly follows its own body rows."""
        context = _make_context(prefill_query_lengths=(2, 3), prefill_kv_offsets=(0, 5))
        model = _make_model()
        controller = _make_controller(context, model)

        _fused_varlen(
            controller, context, model, _hidden(5), 0, 2, torch.tensor([2, 8], device=DEVICE)
        )

        call = context.setup_prefill_calls[-1]
        assert call["append_counts"].cpu().tolist() == [2, 3]
        assert call["request_start_positions"].cpu().tolist() == [0, 5]
        assert call["draft_rows"].cpu().tolist() == [False, True, False, False, True]
        forward = model.mtp_layer_calls[-1]
        assert _row_ids(forward["hidden_states"]) == [0, 1, 2, 3, 4]
        assert forward["next_token_ids"].view(-1).cpu().tolist() == [1001, 500, 1003, 1004, 501]
        assert forward["draft_rows"].cpu().tolist() == [1, 4]

    def test_only_draft_rows_attend_over_a_requests_history(self):
        """Refresh rows read their own run; the draft-0 row reads every key up to it.

        Decode request 0 (a=2, start 7) and a continuation chunk (start 7 with the seam) are
        split into a refresh segment and a one-row draft segment. A first chunk (start 0) needs
        no split, and a mid-prompt chunk reads just its own run.
        """
        context = _make_context(
            num_decode_requests=1,
            prefill_query_lengths=(3, 4),
            prefill_kv_offsets=(8, 0),
            request_ids=[100, 42, 43],
            chunked_prefill_request_id=43,
        )
        model = _make_model()
        controller = _make_controller(context, model)
        controller._accepted_token_counts_per_request[:1] = 2
        _seed_carry(context, req_id=42, position=7)

        _fused_varlen(
            controller,
            context,
            model,
            _hidden(3 + 3 + 4),
            1,
            3,
            torch.tensor([10, 11, 4], device=DEVICE),
        )

        call = context.setup_prefill_calls[-1]
        assert call["append_counts"].cpu().tolist() == [3, 4, 3]
        assert call["request_start_positions"].cpu().tolist() == [7, 7, 0]
        seg_q, seg_kv, seg_req = call["attention_segments"]
        assert seg_q == [2, 1, 3, 1, 3]
        assert seg_kv == [2, 10, 3, 11, 3]
        assert seg_req == [0, 0, 1, 1, 2]

    def test_splits_stop_at_the_request_slots(self):
        """With no spare request slot, the runs stay whole: every row attends over the history."""
        segments = MTPControllerMixin._mtp_varlen_attention_segments(
            SimpleNamespace(max_requests=2),
            torch.tensor([3, 2]),
            torch.tensor([7, 5]),
            [True, True],
            False,
        )
        assert segments == ([3, 2], [10, 7], [0, 1])
        # One spare slot: the costliest run is split.
        segments = MTPControllerMixin._mtp_varlen_attention_segments(
            SimpleNamespace(max_requests=3),
            torch.tensor([3, 2]),
            torch.tensor([7, 50]),
            [True, True],
            False,
        )
        assert segments == ([3, 1, 1], [10, 1, 52], [0, 1, 1])

    def test_block_table_is_taken_from_the_active_slice(self):
        """Paused requests occupy leading rows; the fused forward must skip them."""
        context = _make_context(
            num_decode_requests=1,
            prefill_query_lengths=(3,),
            prefill_kv_offsets=(0,),
            paused_request_count=2,
        )
        model = _make_model()
        controller = _make_controller(context, model)
        controller._accepted_token_counts_per_request[:1] = 1

        _fused_varlen(
            controller, context, model, _hidden(3 + 3), 1, 2, torch.tensor([8, 3], device=DEVICE)
        )

        block_table = context.setup_prefill_calls[-1]["block_table_prefill"]
        # Rows 2 and 3 of request_to_kv_block_ids, not rows 0 and 1.
        assert block_table[:, 0].cpu().tolist() == [2 * MAX_KV_BLOCK_COUNT, 3 * MAX_KV_BLOCK_COUNT]

    def test_nvls_dispatcher_is_told_the_unpadded_token_count(self):
        context = _make_context(prefill_query_lengths=(5,), prefill_kv_offsets=(0,))
        context._nvls_dispatcher = object()
        model = _make_model()
        controller = _make_controller(context, model)

        with mock.patch(
            "megatron.core.inference.text_generation_controllers.mtp_controller_mixin."
            "NVLSAllGatherVDispatcher"
        ) as nvls:
            _fused_varlen(
                controller, context, model, _hidden(5), 0, 1, torch.tensor([5], device=DEVICE)
            )

        # Four body rows and the draft-0 row.
        nvls.modify_real_token_count_for_mtp.assert_called_once_with(5)

    def test_rows_past_max_tokens_are_rejected(self):
        """A final continuation chunk adds a row (seam + draft-0); the chunked-prefill budget
        keeps that within `max_tokens`, and the forward asserts it."""
        context = _make_context(
            prefill_query_lengths=(4,), prefill_kv_offsets=(8,), request_ids=[42], max_tokens=4
        )
        model = _make_model()
        controller = _make_controller(context, model)
        _seed_carry(context, req_id=42, position=7)

        with pytest.raises(AssertionError, match="more than max_tokens"):
            _fused_varlen(
                controller, context, model, _hidden(4), 0, 1, torch.tensor([12], device=DEVICE)
            )


class TestMtpCommitPassSequenceParallel:
    """Under SP the packed batch is padded to a TP multiple and scattered."""

    def test_pads_token_count_to_a_tp_multiple(self):
        context = _make_context(prefill_query_lengths=(3,), prefill_kv_offsets=(0,))
        model = _make_model()
        controller = _make_controller(context, model, sp_enabled=True, tp_size=4)

        with mock.patch(
            "megatron.core.inference.text_generation_controllers.mtp_controller_mixin."
            "scatter_to_sequence_parallel_region",
            side_effect=lambda t, group=None: t,
        ) as scatter:
            _fused_varlen(
                controller, context, model, _hidden(3), 0, 1, torch.tensor([3], device=DEVICE)
            )

        call = context.setup_prefill_calls[-1]
        # 3 real tokens rounded up to the next multiple of 4.
        assert call["padded_token_count"] == 4
        # The write map still describes only the 3 real appends.
        assert call["append_counts"].cpu().tolist() == [3]
        scatter.assert_called_once()
        forward = model.mtp_layer_calls[-1]
        assert forward["hidden_states"].shape[0] == 4
        assert forward["next_token_ids"].shape[-1] == 4
        # Padding slots are zero-filled so the embedding never sees an out-of-range id.
        assert forward["next_token_ids"].view(-1).cpu().tolist() == [1001, 1002, 500, 0]
        assert forward["position_ids"].view(-1).cpu().tolist() == [0, 0, 0, 0]
        # One draft row per (TP-padded) request slot.
        assert forward["draft_rows"].cpu().tolist() == [2, 0, 0, 0]

    def test_no_padding_when_already_aligned(self):
        context = _make_context(prefill_query_lengths=(4,), prefill_kv_offsets=(0,))
        model = _make_model()
        controller = _make_controller(context, model, sp_enabled=True, tp_size=4)

        with mock.patch(
            "megatron.core.inference.text_generation_controllers.mtp_controller_mixin."
            "scatter_to_sequence_parallel_region",
            side_effect=lambda t, group=None: t,
        ):
            _fused_varlen(
                controller, context, model, _hidden(4), 0, 1, torch.tensor([4], device=DEVICE)
            )

        # 4 real appends is already a TP multiple, so nothing is padded away.
        assert context.setup_prefill_calls[-1]["padded_token_count"] == 4
        assert context.setup_prefill_calls[-1]["append_counts"].cpu().tolist() == [4]
        forward = model.mtp_layer_calls[-1]
        assert forward["next_token_ids"].view(-1).cpu().tolist() == [1001, 1002, 1003, 500]


class TestMtpDummyPrefillForward:
    """The EP-balance dummy that idle ranks run in place of a real commit pass."""

    def test_runs_through_the_context_on_the_dummy_block(self):
        """The dummy attends through the inference context, staged only on the dummy block."""
        context = _make_context(num_decode_requests=2)
        model = _make_model()
        controller = _make_controller(context, model)

        controller._mtp_dummy_prefill_forward(context, model)

        call = model.mtp_layer_calls[-1]
        assert call["inference_context"] is context
        metadata = context.mtp_metadata
        # Staged on the dummy block, never on the context's live requests' block tables.
        assert metadata.block_table[:1].eq(metadata.dummy_block_idx).all()
        assert metadata.offsets[:1].cpu().tolist() == [0]
        assert metadata.graphed is False
        context._mtp_setup_decode_step.assert_called_once()
        # It leaves MTP-forward mode, like the real commit forward.
        assert context.finalize_prefill_calls == 1
        assert metadata.forward_active is False
        assert call["hidden_states"].shape == (1, 1, HIDDEN_SIZE)
        assert call["next_token_ids"].shape == (1, 1)
        assert torch.count_nonzero(call["next_token_ids"]) == 0

    def test_sequence_parallel_dummy_is_tp_sized(self):
        """The dummy's MoE all-to-all footprint must match the real path's."""
        context = _make_context()
        model = _make_model()
        controller = _make_controller(context, model, sp_enabled=True, tp_size=4)

        with mock.patch(
            "megatron.core.inference.text_generation_controllers.mtp_controller_mixin."
            "scatter_to_sequence_parallel_region",
            side_effect=lambda t, group=None: t,
        ):
            controller._mtp_dummy_prefill_forward(context, model)

        call = model.mtp_layer_calls[-1]
        assert call["hidden_states"].shape == (4, 1, HIDDEN_SIZE)
        assert call["next_token_ids"].shape == (1, 4)


def _make_draft_loop_controller(
    context, num_mtp_depths=2, active_request_count=2, graphed=False, mtp_kv_cache_on=True
):
    """A controller wired for `_compute_serial_mtp_and_sample`, recording MTP step calls."""
    model = _make_model()
    steps = []

    def compute_mtp_single_step(**kwargs):
        if kwargs.get("draft_rows") is not None:
            return _record_fused_forward(model, kwargs)
        steps.append(kwargs)
        model.all_forwards.append(("mtp_step", kwargs))
        hidden = kwargs["hidden_states"]
        n = hidden.shape[0] if hidden is not None else active_request_count
        logits = torch.zeros((n, 1, VOCAB_SIZE), device=DEVICE)
        return hidden, logits

    model.compute_mtp_single_step = compute_mtp_single_step
    model.mtp_step_calls = steps

    controller = _make_controller(context, model)
    controller.num_mtp_depths = num_mtp_depths
    controller._mtp_resolved_padded_count = active_request_count if graphed else None
    controller._sampled_tokens_cuda = torch.zeros(MAX_REQUESTS, dtype=torch.int64, device=DEVICE)
    controller._sampled_mtp_tokens_cuda = torch.zeros(
        (num_mtp_depths, MAX_REQUESTS), dtype=torch.int64, device=DEVICE
    )
    controller._mtp_token_ids_buf = torch.zeros((1, MAX_REQUESTS), dtype=torch.int64, device=DEVICE)
    controller._mtp_position_ids_buf = torch.zeros(
        (1, MAX_REQUESTS), dtype=torch.int64, device=DEVICE
    )
    controller._last_accepted_seq_indices = torch.arange(active_request_count, device=DEVICE)
    controller._sample_from_logits_2d = lambda logits_2d: torch.zeros(
        logits_2d.shape[0], dtype=torch.int64, device=DEVICE
    )

    def fused_varlen(*args, padded_count, **kwargs):
        # The varlen fused forward is covered above; this stand-in returns its outputs' shapes.
        model.all_forwards.append(("mtp_fused", dict(kwargs, padded_count=padded_count)))
        hidden = torch.zeros((padded_count, 1, HIDDEN_SIZE), device=DEVICE)
        return hidden, torch.zeros((padded_count, 1, VOCAB_SIZE), device=DEVICE)

    controller._mtp_fused_forward_varlen = mock.Mock(side_effect=fused_varlen)
    controller._mtp_dummy_prefill_forward = mock.Mock()

    context.enable_mtp_kv_cache = mtp_kv_cache_on
    context.mtp_decoder_hidden_states = _hidden(active_request_count)
    context._mtp_begin_decode = mock.Mock()
    context._mtp_setup_decode_step = mock.Mock()
    context.mtp_metadata.advance_decode_step = mock.Mock()
    context.mtp_metadata.end_forward = mock.Mock()
    return controller, model, context


class TestGraphedCommitPass:
    """Routing and input layout of the fixed-shape (CUDA-graphed) fused commit + draft-0 forward."""

    NUM_DECODE = 3
    PADDED = 4
    NUM_SPEC = 2
    ACCEPTED = (2, 0, 1)

    def _setup(self, prefill_req_count=0, num_mtp_depths=NUM_SPEC):
        context = _make_context(
            num_decode_requests=self.NUM_DECODE, num_speculative_tokens=self.NUM_SPEC
        )
        controller, model, context = _make_draft_loop_controller(
            context,
            num_mtp_depths=num_mtp_depths,
            active_request_count=self.NUM_DECODE,
            graphed=True,
        )
        controller._mtp_resolved_padded_count = self.PADDED
        controller.model_config.cuda_graph_impl = "local"
        context.padded_batch_dimensions = SimpleNamespace(prefill_req_count=prefill_req_count)
        # Main-forward rows for PADDED requests of (1 + NUM_SPEC) tokens; row i holds value i.
        context.mtp_decoder_hidden_states = _hidden(self.PADDED * (self.NUM_SPEC + 1))
        context._mtp_setup_commit_graphed = mock.Mock()
        controller._accepted_token_counts_per_request[: self.NUM_DECODE] = torch.tensor(
            self.ACCEPTED, device=DEVICE
        )
        # Verification's last accepted row of request r: r * (S + 1) + a_r.
        stride = self.NUM_SPEC + 1
        controller._last_accepted_seq_indices_buf[: self.NUM_DECODE] = torch.tensor(
            [r * stride + a for r, a in enumerate(self.ACCEPTED)], device=DEVICE
        )
        controller._sampled_tokens_cuda = torch.arange(
            500, 500 + MAX_REQUESTS, dtype=torch.int64, device=DEVICE
        )
        return controller, model, context

    def _run(self, controller):
        base_position = torch.tensor([10, 20, 30], dtype=torch.int64, device=DEVICE)
        controller._compute_serial_mtp_and_sample(base_position=base_position)
        return base_position

    def _expected(self, row_map=None, last_accepted=None):
        """The fixed layout's inputs: slot j < a_r reads main row r*(S+1)+j and the input token
        one row later, slot a_r reads the last accepted row and the sampled token, and later
        slots read their own rows; padding requests' rows are zeroed."""
        stride = self.NUM_SPEC + 1
        num_rows = self.PADDED * stride
        row_map = row_map or list(range(num_rows))
        last = len(row_map) - 1
        hidden, tokens = [], []
        for r in range(self.PADDED):
            for j in range(stride):
                if r >= self.NUM_DECODE:
                    hidden.append(0)
                    tokens.append(0)
                elif j == self.ACCEPTED[r]:
                    hidden.append(last_accepted[r] if last_accepted else row_map[r * stride + j])
                    tokens.append(500 + r)
                else:
                    hidden.append(row_map[min(r * stride + j, last)])
                    tokens.append(1000 + row_map[min(r * stride + j + 1, last)])
        return (
            torch.tensor(hidden, dtype=torch.float32, device=DEVICE),
            torch.tensor(tokens, dtype=torch.int64, device=DEVICE),
        )

    def test_decode_only_graphed_step_replays_the_fused_graph(self):
        controller, model, context = self._setup()
        base_position = self._run(controller)

        controller._mtp_fused_forward_varlen.assert_not_called()
        controller._mtp_dummy_prefill_forward.assert_not_called()
        assert len(model.fused_calls) == 1
        call = model.fused_calls[0]
        assert call["cache_key"] == ("mtp_commit_d0", self.PADDED)
        assert call["eager"] is False
        assert call["mtp_inference_context"] is context

        expected_hidden, expected_tokens = self._expected()
        assert torch.equal(call["hidden_states"][:, 0, 0], expected_hidden)
        assert torch.equal(call["next_token_ids"][0], expected_tokens)
        # Each request's draft-0 row is its slot a_r; padding requests point at their slot 0.
        assert call["draft_rows"].cpu().tolist() == [0 + 2, 3 + 0, 6 + 1, 9]

        args, kwargs = context._mtp_setup_commit_graphed.call_args
        assert args == (self.NUM_DECODE, self.PADDED)
        assert kwargs["accepted_counts"] is controller._accepted_token_counts_per_request
        assert kwargs["base_positions"] is base_position
        # Depth 0 ran inside the fused forward; the draft loop continues at depth 1.
        assert len(model.mtp_step_calls) == self.NUM_SPEC - 1

    def test_fused_inputs_are_slices_of_the_shared_graph_buffers(self):
        """The gather writes straight into the static inputs every fused graph shares."""
        controller, model, context = self._setup()
        self._run(controller)
        call = model.fused_calls[0]
        rows = self.PADDED * (self.NUM_SPEC + 1)
        for name, buffer, numel in (
            ("hidden_states", controller._mtp_commit_hidden_buf, rows * HIDDEN_SIZE),
            ("next_token_ids", controller._mtp_commit_token_ids_buf, rows),
            ("position_ids", controller._mtp_commit_position_ids_buf, rows),
        ):
            tensor = call[name]
            assert tensor.data_ptr() == buffer.data_ptr(), name
            assert tensor.numel() == numel
        assert not call["position_ids"].any()
        # `draft_rows` is recorded as a clone; the shared buffer holds the same rows.
        assert torch.equal(controller._mtp_commit_draft_rows_buf[: self.PADDED], call["draft_rows"])

    def test_sequence_parallel_rank_gathers_its_own_shard(self):
        """Under SP each rank's fused graph reads its shard of the rows: rank 1 of 2 takes the
        second half, whose real rows come first and whose padding rows are zeroed."""
        controller, model, context = self._setup()
        controller._sp_enabled, controller._tp_size = True, 2
        controller._alloc_mtp_commit_graph_inputs(MAX_REQUESTS)
        patches = _identity_sp_patches()
        rank = mock.patch(
            "megatron.core.inference.text_generation_controllers.mtp_controller_mixin."
            "get_pg_rank",
            return_value=1,
        )
        with patches[0], patches[1], rank:
            self._run(controller)

        call = model.fused_calls[0]
        expected_hidden, expected_tokens = self._expected()
        half = expected_hidden.numel() // 2
        assert torch.equal(call["hidden_states"][:, 0, 0], expected_hidden[half:])
        # Token ids are not sharded.
        assert torch.equal(call["next_token_ids"][0], expected_tokens)

    def test_async_compaction_reads_each_request_from_its_own_forward_rows(self):
        """The fixed-shape forward reads the pending forward's rows through the row map.

        The pending forward ran requests A, B, C and D in rows 0-2, 3-5, 6-8 and 9-11. A
        finished, and compaction moved D into A's slot, so the batch is now (D, B, C) while the
        hidden states and input tokens keep the forward's order. D must commit rows 9 and 10,
        not A's rows 0 and 1, and draft from its last accepted row (verification's, 11).
        """
        controller, model, context = self._setup()
        token_row_indices = torch.tensor([9, 10, 11, 3, 4, 5, 6, 7, 8], device=DEVICE)
        last_accepted = [11, 3, 7]
        controller._last_accepted_seq_indices_buf[:3] = torch.tensor(last_accepted, device=DEVICE)
        base_position = torch.tensor([10, 20, 30], dtype=torch.int64, device=DEVICE)
        controller._compute_serial_mtp_and_sample(
            base_position=base_position, token_row_indices=token_row_indices
        )

        controller._mtp_fused_forward_varlen.assert_not_called()
        assert len(model.fused_calls) == 1
        call = model.fused_calls[0]
        expected_hidden, expected_tokens = self._expected(
            row_map=token_row_indices.cpu().tolist(), last_accepted=last_accepted
        )
        assert torch.equal(call["hidden_states"][:, 0, 0], expected_hidden)
        assert torch.equal(call["next_token_ids"][0], expected_tokens)

    def _eager_commit_on_shared_metadata(
        self, shared_context, req_id, query_len, kv_offset, chunked
    ):
        """Run the varlen fused forward for one prefill chunk of `req_id`, sharing the MTP
        metadata (and so the chunk-boundary carry) with `shared_context`. Returns its context
        and model."""
        chunk_context = _make_context(
            prefill_query_lengths=(query_len,),
            prefill_kv_offsets=(kv_offset,),
            request_ids=[req_id],
            chunked_prefill_request_id=req_id if chunked else -1,
            num_speculative_tokens=self.NUM_SPEC,
        )
        chunk_context.mtp_metadata = shared_context.mtp_metadata
        model = _make_model()
        _fused_varlen(
            _make_controller(chunk_context, model),
            chunk_context,
            model,
            _hidden(query_len),
            0,
            1,
            torch.tensor([kv_offset + query_len], device=DEVICE),
        )
        return chunk_context, model

    def test_hidden_chunk_keeps_its_boundary_across_a_graphed_decode_step(self):
        """A graphed decode-only step must not drop an in-flight chunk's boundary carry.

        The scheduler can hold the chunked request out of a step (it stays in flight, with no
        active row) while decode requests run, so the step is graphed and decode-only. When the
        chunk resumes, its seam position `off - 1` must still be written from the carried hidden.
        """
        controller, model, context = self._setup()
        chunked_id = 42
        # First chunk: positions 0..3, carrying its last hidden (row 3) for seam position 3.
        self._eager_commit_on_shared_metadata(context, chunked_id, 4, 0, chunked=True)
        assert context.mtp_metadata.chunk_boundary_req_id == chunked_id

        # The chunk is hidden for one graphed decode-only step.
        context.chunked_prefill_request_id = chunked_id
        self._run(controller)
        controller._mtp_fused_forward_varlen.assert_not_called()
        assert len(model.fused_calls) == 1

        # The final chunk resumes at off=4 and writes the seam entry at position 3 first.
        resumed, resumed_model = self._eager_commit_on_shared_metadata(
            context, chunked_id, 3, 4, chunked=False
        )
        call = resumed.setup_prefill_calls[-1]
        assert call["append_counts"].cpu().tolist() == [4]
        assert call["request_start_positions"].cpu().tolist() == [3]
        # The first chunk's last hidden (its row 3) leads, then this chunk's rows 0 and 1, then
        # its draft-0 row 2.
        assert _row_ids(resumed_model.mtp_layer_calls[-1]["hidden_states"]) == [3, 0, 1, 2]
        assert not context.mtp_metadata.chunk_boundary_valid

    def test_graphed_decode_step_clears_a_stale_boundary_when_no_chunk_is_in_flight(self):
        controller, model, context = self._setup()
        _seed_carry(context, req_id=7, position=3)
        self._run(controller)
        assert len(model.fused_calls) == 1
        assert not context.mtp_metadata.chunk_boundary_valid
        assert context.mtp_metadata.chunk_boundary_req_id == -1

    def test_mixed_step_takes_the_varlen_layout(self):
        controller, model, context = self._setup(prefill_req_count=1)
        self._run(controller)
        controller._mtp_fused_forward_varlen.assert_called_once()
        assert model.fused_calls == []

    def test_fewer_draft_depths_than_speculative_tokens_takes_the_varlen_layout(self):
        controller, model, context = self._setup(num_mtp_depths=1)
        self._run(controller)
        controller._mtp_fused_forward_varlen.assert_called_once()
        assert model.fused_calls == []

    def test_graphed_and_eager_fixed_layouts_issue_the_same_inputs(self):
        """`graphed=False` runs the same fixed layout eagerly, for graph-vs-eager comparisons."""
        controller, model, context = self._setup()
        context._mtp_forward_phase = MethodType(MTPContextMixin._mtp_forward_phase, context)
        for graphed in (True, False):
            controller._mtp_fused_forward_fixed(
                context,
                model,
                context.mtp_decoder_hidden_states,
                active_request_count=self.NUM_DECODE,
                padded_count=self.PADDED,
                base_position=torch.tensor([10, 20, 30], device=DEVICE),
                graphed=graphed,
            )
        graphed_call, eager_call = model.fused_calls
        assert graphed_call["cache_key"] == ("mtp_commit_d0", self.PADDED)
        assert eager_call["cache_key"] is None and eager_call["eager"] is True
        for name in ("hidden_states", "next_token_ids", "draft_rows"):
            assert torch.equal(graphed_call[name], eager_call[name]), name


def _bare_module(cls):
    """An instance of the module class `cls` with only `torch.nn.Module` state, for type walks."""
    module = cls.__new__(cls)
    torch.nn.Module.__init__(module)
    return module


def _fake_nvls_dispatcher(tp_size=4, ep_size=1, runs_metadata_sync=False):
    dispatcher = mock.MagicMock(spec=NVLSAllGatherVDispatcher)
    dispatcher.tp_size, dispatcher.ep_size = tp_size, ep_size
    dispatcher._runs_metadata_sync = runs_metadata_sync
    return dispatcher


class TestGraphedCommitMoeBookkeeping:
    """What the MTP phase tells the MoE layers about its own rows."""

    NUM_SPEC = 3

    def _setup(self, num_decode, padded, accepted, main_token_count):
        context = _make_context(
            num_decode_requests=num_decode, num_speculative_tokens=self.NUM_SPEC
        )
        controller, model, context = _make_draft_loop_controller(
            context, num_mtp_depths=self.NUM_SPEC, active_request_count=num_decode, graphed=True
        )
        controller._mtp_resolved_padded_count = padded
        controller.model_config.cuda_graph_impl = "local"
        context.padded_batch_dimensions = SimpleNamespace(prefill_req_count=0)
        context.mtp_decoder_hidden_states = _hidden(padded * (self.NUM_SPEC + 1))
        context.padded_active_token_count = main_token_count
        context._mtp_setup_commit_graphed = mock.Mock()
        controller._accepted_token_counts_per_request[:num_decode] = torch.tensor(
            accepted, device=DEVICE
        )
        # The main forward published its own token count.
        context.gpu_view.real_token_count.fill_(main_token_count)
        seen = []
        record = model.compute_mtp_single_step

        def compute_mtp_single_step(**kwargs):
            metadata = NVLSAllGatherVDispatcher._step_metadata
            seen.append(
                dict(
                    commit=kwargs.get("draft_rows") is not None,
                    rows=kwargs["hidden_states"].shape[0],
                    real_token_count=context.gpu_view.real_token_count.item(),
                    step_metadata=metadata.tolist() if metadata is not None else None,
                )
            )
            return record(**kwargs)

        model.compute_mtp_single_step = compute_mtp_single_step
        return controller, model, context, seen

    def test_real_token_count_is_the_fused_rows_without_nvls(self):
        """One request, three draft slots, padded to two requests: the main forward left the
        count at 8 (two requests of base + 3 drafts); the fused forward has 4 real rows, so its
        first padding row (row 4) must count as padding for the FP8/FP4 zeroing."""
        controller, model, context, seen = self._setup(1, 2, (3,), main_token_count=8)
        assert context._nvls_dispatcher is None
        controller._mtp_fused_forward_fixed(
            context,
            model,
            _hidden(2 * (self.NUM_SPEC + 1)),
            active_request_count=1,
            padded_count=2,
            base_position=torch.full((1,), 40, dtype=torch.int64, device=DEVICE),
        )
        assert [s["real_token_count"] for s in seen] == [4]

    def test_nvls_metadata_covers_the_fused_rows_and_the_draft_loop(self):
        """SP with TP=ETP=4, one request accepting all three drafts, padded to four request
        slots: the main forward had four rows per rank, the fused forward has 16 rows, four per
        rank. One refresh before it sizes the all-gather-v for its rows, and the draft loop runs
        within the same metadata."""
        controller, model, context, seen = self._setup(1, 4, (3,), main_token_count=4)
        controller._sp_enabled, controller._tp_size = True, 4
        context._nvls_dispatcher = object()
        dispatcher = _fake_nvls_dispatcher(tp_size=4)
        model.mtp.modules = lambda: [SimpleNamespace(_inference_token_dispatcher=dispatcher)]
        # The main forward's metadata: one row on each of four ranks.
        step_metadata = torch.tensor([4, 0, 1], dtype=torch.int32, device=DEVICE)

        def update_metadata(local_tokens):
            # What the fused NVLS update computes with four equal ranks, from rank 0.
            step_metadata.copy_(torch.tensor([4 * local_tokens, 0, local_tokens]))

        dispatcher.update_metadata.side_effect = update_metadata
        sp = (
            mock.patch(
                "megatron.core.inference.text_generation_controllers.mtp_controller_mixin."
                "scatter_to_sequence_parallel_region",
                side_effect=lambda t, group=None: t[: t.shape[0] // 4],
            ),
            mock.patch(
                "megatron.core.inference.text_generation_controllers.mtp_controller_mixin."
                "gather_from_sequence_parallel_region",
                side_effect=lambda t, group=None: t,
            ),
        )
        nvls = mock.patch.multiple(
            NVLSAllGatherVDispatcher,
            _step_metadata=step_metadata,
            _real_token_count_tensor=context.gpu_view.real_token_count,
        )
        with sp[0], sp[1], nvls:
            controller._compute_serial_mtp_and_sample(
                base_position=torch.full((1,), 40, dtype=torch.int64, device=DEVICE)
            )

        dispatcher.update_metadata.assert_called_once_with(4)
        assert seen[0] == dict(commit=True, rows=4, real_token_count=4, step_metadata=[16, 0, 4])
        draft = seen[1:]
        assert [s["commit"] for s in draft] == [False] * (self.NUM_SPEC - 1)
        # Every forward's rows fit the per-rank limit it runs with.
        assert all(s["rows"] <= s["step_metadata"][2] for s in seen)

    @pytest.mark.parametrize(
        "tp_size, runs_metadata_sync, found",
        [(4, False, True), (1, False, False), (4, True, False)],
        ids=["base-model-syncs", "single-rank-dispatch", "mtp-moe-syncs-itself"],
    )
    def test_refresh_only_when_the_mtp_moe_would_reuse_stale_metadata(
        self, tp_size, runs_metadata_sync, found
    ):
        context = _make_context(num_decode_requests=1)
        context._nvls_dispatcher = object()
        model = _make_model()
        dispatcher = _fake_nvls_dispatcher(tp_size, runs_metadata_sync=runs_metadata_sync)
        model.mtp.modules = lambda: [
            SimpleNamespace(),
            SimpleNamespace(_inference_token_dispatcher=dispatcher),
        ]
        controller = _make_controller(context, model)
        got = controller._mtp_nvls_metadata_dispatcher(context, model)
        assert (got is dispatcher) if found else (got is None)

    @pytest.mark.parametrize(
        "sp_enabled, tp_size, max_rows, slot, expected",
        [
            (True, 2, 8, 2048, 4),
            (True, 2, 7, 2048, 4),
            (True, 4, 12, 2048, 3),
            (True, 4, 13, 2048, 4),
            (True, 4, 0, 2048, 1),
            (True, 4, 30, 5, 5),
            (False, 4, 13, 2048, 13),
        ],
        ids=[
            "sp-tp2-divisible",
            "sp-tp2-remainder",
            "sp-tp4-divisible",
            "sp-tp4-remainder",
            "at-least-one-row",
            "at-most-the-slot",
            "no-sp-no-split",
        ],
    )
    def test_refresh_bound_is_the_per_rank_share_of_max_rows(
        self, sp_enabled, tp_size, max_rows, slot, expected
    ):
        """Under SP each rank holds ceil(max_rows / TP) of the scattered rows; the bound is
        clamped to one row (a dummy commit) and to the dispatcher's per-rank buffer slot."""
        context = _make_context(num_decode_requests=1)
        model = _make_model()
        controller = _make_controller(context, model, sp_enabled=sp_enabled, tp_size=tp_size)
        dispatcher = _fake_nvls_dispatcher(tp_size)
        controller._mtp_nvls_metadata_dispatcher = lambda *_: dispatcher
        with mock.patch.object(NVLSAllGatherVDispatcher, "_per_rank_worst_case_token_count", slot):
            controller._mtp_refresh_nvls_metadata(context, model, max_rows)
        dispatcher.update_metadata.assert_called_once_with(expected)

    @pytest.mark.parametrize(
        "path, rows_bound",
        [
            # max(padded_count * (NUM_SPEC + 1), main forward tokens) on the real ranks.
            ("graphed", 8),
            ("eager", 6),
            ("eager-all-rejected", 6),
            # A 20-token prompt chunk: the packed forward's 20 rows exceed padded_count * (k+1);
            # a step with prefill requests leaves one row for a final chunk's seam.
            ("eager-prefill", 21),
            # padded_count * (NUM_SPEC + 1) on an idle rank.
            ("dummy", 4),
            ("dummy-graphed", 8),
        ],
    )
    def test_one_refresh_per_rank_covers_every_mtp_forward(self, path, rows_bound):
        """The refresh is a tp_ep collective: every rank, idle EP ranks included, makes exactly
        one per step, before its fused forward, and its bound covers that forward and every
        draft-loop forward after it."""
        dispatcher = _fake_nvls_dispatcher()
        if path == "graphed":
            controller, model, context, _ = self._setup(2, 2, (3, 0), main_token_count=8)
        elif path.startswith("eager"):
            controller, model, context, _ = _build_step(
                num_decode_requests=0 if path == "eager-prefill" else 2,
                prefill=((20, 0, 7),) if path == "eager-prefill" else (),
                accepted=(0, 0) if path == "eager-all-rejected" else (2, 1),
            )
        else:
            context = _make_context(num_decode_requests=0, num_speculative_tokens=self.NUM_SPEC)
            controller, model, context = _make_draft_loop_controller(
                context, num_mtp_depths=self.NUM_SPEC, active_request_count=0
            )
            controller._mtp_fused_forward_varlen = (
                MTPControllerMixin._mtp_fused_forward_varlen.__get__(controller)
            )
            controller._mtp_dummy_prefill_forward = (
                MTPControllerMixin._mtp_dummy_prefill_forward.__get__(controller)
            )
            controller.model_config.expert_model_parallel_size = 2
            if path == "dummy-graphed":
                controller._mtp_resolved_padded_count = 2
                controller.model_config.cuda_graph_impl = "local"
                context.padded_batch_dimensions = SimpleNamespace(prefill_req_count=0)
                context._mtp_setup_commit_graphed = mock.Mock()
            context.mtp_metadata.begin_decode_for_capture = mock.Mock()
        context._nvls_dispatcher = object()
        model.mtp.modules = lambda: [SimpleNamespace(_inference_token_dispatcher=dispatcher)]
        dispatcher.update_metadata.side_effect = lambda _: model.all_forwards.append(("update",))
        nvls = mock.patch.multiple(
            NVLSAllGatherVDispatcher,
            _step_metadata=torch.zeros(3, dtype=torch.int32, device=DEVICE),
            _real_token_count_tensor=context.gpu_view.real_token_count,
        )
        with nvls:
            if path.startswith("dummy"):
                controller._run_dummy_serial_mtp_forward()
            else:
                active = context.total_request_count - context.paused_request_count
                controller._compute_serial_mtp_and_sample(
                    base_position=torch.tensor([10, 12][:active], device=DEVICE)
                )
        dispatcher.update_metadata.assert_called_once_with(rows_bound)
        kinds = [f[0] for f in model.all_forwards]
        assert kinds[0] == "update" and kinds.count("update") == 1
        assert kinds[1] in ("mtp_fused", "mtp_layer")
        assert kinds[2:] == ["mtp_step"] * (controller.num_mtp_depths - 1)
        assert all(f[1]["hidden_states"].shape[0] <= rows_bound for f in model.all_forwards[1:])


class TestTokenDroppingMoeBeforeMtpAttention:
    """Rejected slots of the fixed-shape fused forward must not compete for expert capacity."""

    def test_moe_before_attention_is_detected_in_execution_order(self):
        attention, moe = _bare_module(SelfAttention), _bare_module(MoELayer)
        transformer_layer = torch.nn.Sequential(attention, moe)
        assert not moe_runs_before_attention(transformer_layer)
        later_attention = _bare_module(SelfAttention)
        hybrid = torch.nn.Sequential(transformer_layer, torch.nn.Sequential(later_attention))
        assert moe_runs_before_attention(hybrid)

    @pytest.mark.parametrize(
        "change, raises",
        [
            ({}, True),
            (dict(moe_first=False), False),
            (dict(moe_expert_capacity_factor=None), False),
            # num_experts / topk admits every token.
            (dict(moe_expert_capacity_factor=4.0), False),
            (dict(transformer_impl="inference_optimized"), False),
            # Graphed steps then run with factor num_experts / topk.
            (dict(moe_pad_experts_for_cuda_graph_inference=True), False),
            # Only the fixed-shape fused forward (CUDA-graphed inference) is affected.
            (dict(cuda_graph_impl="none"), False),
            # No MTP KV cache: no fused forward at all.
            (dict(enable_mtp_kv_cache=False), False),
        ],
        ids=[
            "drops-before-attention",
            "moe-after-attention",
            "dropless",
            "no-drop-capacity",
            "inference-router",
            "cuda-graph-decode-padding",
            "no-cuda-graphs",
            "no-mtp-kv-cache",
        ],
    )
    def test_inference_setup_rejects_only_dropping_moe_ahead_of_mtp_attention(self, change, raises):
        context = _make_context(num_decode_requests=0, num_speculative_tokens=3)
        context.max_requests, context.max_tokens = MAX_REQUESTS, 64
        context.enable_mtp_kv_cache = change.get("enable_mtp_kv_cache", True)
        model = _make_model()
        layers = [_bare_module(MoELayer), _bare_module(SelfAttention)]
        model.mtp.modules = lambda: layers if change.get("moe_first", True) else layers[::-1]
        controller = _make_controller(context, model)
        controller.model_config.__dict__.update(
            cuda_graph_impl="local",
            moe_expert_capacity_factor=1.0,
            num_moe_experts=8,
            moe_router_topk=2,
            transformer_impl="transformer_engine",
            moe_pad_experts_for_cuda_graph_inference=False,
        )
        controller.model_config.__dict__.update(
            (k, v) for k, v in change.items() if k not in ("moe_first", "enable_mtp_kv_cache")
        )
        if raises:
            with pytest.raises(ValueError, match="token-dropping MoE"):
                controller._init_mtp_sampling_tensors()
        else:
            controller._init_mtp_sampling_tensors()


class TestSerialMtpDraftLoop:
    """The draft loop's KV-cache-specific behaviour."""

    def test_runs_one_forward_per_draft_depth(self):
        """Only the D forwards that produce sampled draft tokens are needed: depth 0 inside the
        fused forward, then one draft-loop forward per later depth."""
        context = _make_context(num_decode_requests=2)
        controller, model, context = _make_draft_loop_controller(context, num_mtp_depths=2)

        controller._compute_serial_mtp_and_sample(
            base_position=torch.tensor([10, 12], device=DEVICE)
        )

        controller._mtp_fused_forward_varlen.assert_called_once()
        assert len(model.mtp_step_calls) == 1
        assert [tag for tag, _ in model.all_forwards] == ["mtp_fused", "mtp_step"]
        # Every later depth stages its own KV write, and the write position advances once per
        # depth, depth 0 included.
        assert context._mtp_setup_decode_step.call_count == 1
        assert context.mtp_metadata.advance_decode_step.call_count == 2
        context.mtp_metadata.end_forward.assert_called_once()

    def test_begins_decode_at_base_position_minus_one(self):
        """Depth 0 writes the roll-by-one entry for main position `base - 1`."""
        context = _make_context(num_decode_requests=2)
        controller, _, context = _make_draft_loop_controller(context, num_mtp_depths=2)

        controller._compute_serial_mtp_and_sample(
            base_position=torch.tensor([10, 12], device=DEVICE)
        )

        args, kwargs = context._mtp_begin_decode.call_args
        assert args[2].cpu().tolist() == [9, 11]
        assert kwargs["graphed"] is False

    def test_chunked_prefill_request_is_excluded_from_drafting(self):
        """A mid-prompt request must not draft; it becomes a padding row in the write map."""
        context = _make_context(
            num_decode_requests=1,
            prefill_query_lengths=(4,),
            prefill_kv_offsets=(0,),
            chunked_prefill_request_id=101,
        )
        controller, _, context = _make_draft_loop_controller(
            context, num_mtp_depths=2, active_request_count=2
        )

        controller._compute_serial_mtp_and_sample(
            base_position=torch.tensor([10, 4], device=DEVICE)
        )

        args, _ = context._mtp_begin_decode.call_args
        assert args[0] == 1, "the in-flight chunked request was allowed to draft"
        # The graph size and forward count are unchanged, so EP parity is preserved.
        assert args[1] == 2

    def test_excluded_chunked_row_logits_never_reach_sampling(self):
        """Dropping the row from the draft count is only half of it: its logits are NaN.

        Being dropped makes the mid-prompt request a padding row for the draft attention, and
        `write_mha_metadata` gives every slot past the draft count kv_length 0 and a -1 block
        table. Attention over an empty KV range returns NaN, so that row's logits come back NaN.
        Trailing SP / CUDA-graph padding is harmless because `mtp_logits[:active_request_count]`
        removes it, but the excluded chunked row is the LAST ACTIVE row -- inside that slice --
        so it survives and reaches `torch.multinomial`, which asserts device-side on a
        non-finite probability tensor.

        The tests around this one assert only the count handed to `_mtp_begin_decode`. The fake
        model returns all-zero logits, so no unit test here can observe what that count means for
        the dropped row; this one models the NaN explicitly.
        """
        real_logit = 3.0
        context = _make_context(
            num_decode_requests=1,
            prefill_query_lengths=(4,),
            prefill_kv_offsets=(0,),
            chunked_prefill_request_id=101,
        )
        controller, model, context = _make_draft_loop_controller(
            context, num_mtp_depths=2, active_request_count=2
        )
        # Row 0 is the decode request and drafts; row 1 is the excluded chunked request.
        num_drafting = 1

        def nan_padding_step(**kwargs):
            """Stand in for the real draft attention: padding rows attend over nothing."""
            model.mtp_step_calls.append(kwargs)
            hidden = kwargs["hidden_states"]
            logits = torch.full((hidden.shape[0], 1, VOCAB_SIZE), real_logit, device=DEVICE)
            logits[num_drafting:] = float("nan")
            return hidden, logits

        model.compute_mtp_single_step = nan_padding_step

        def nan_padding_fused(*args, padded_count, **kwargs):
            """The fused forward returns the excluded row's last body row, which is not finite
            either once its logits come from a row with no keys."""
            logits = torch.full((padded_count, 1, VOCAB_SIZE), real_logit, device=DEVICE)
            logits[num_drafting:] = float("nan")
            return torch.zeros((padded_count, 1, HIDDEN_SIZE), device=DEVICE), logits

        controller._mtp_fused_forward_varlen.side_effect = nan_padding_fused

        sampled = []

        def record_sampled_logits(logits_2d):
            sampled.append(logits_2d.clone())
            return torch.zeros(logits_2d.shape[0], dtype=torch.int64, device=DEVICE)

        controller._sample_from_logits_2d = record_sampled_logits

        controller._compute_serial_mtp_and_sample(
            base_position=torch.tensor([10, 4], device=DEVICE)
        )

        assert len(sampled) == 2, "expected one sampling call per draft depth"
        for depth, logits in enumerate(sampled):
            assert torch.isfinite(logits).all(), (
                f"depth {depth}: the excluded chunked row's NaN logits reached sampling, where "
                "torch.multinomial asserts device-side on a non-finite probability tensor"
            )
            assert torch.equal(
                logits[:num_drafting],
                torch.full((num_drafting, VOCAB_SIZE), real_logit, device=DEVICE),
            ), f"depth {depth}: masking the dropped row overwrote a drafting request's logits"

    def test_hidden_chunked_request_does_not_cost_a_real_request_its_drafts(self):
        """A chunked id with no active row must not shrink the draft count.

        Under memory pressure the next chunk is not admitted and the chunked request stays
        hidden for a step while active decodes proceed (see the `chunked_prefill_rows.numel()
        == 0` case in `_dynamic_step_sample_logits_and_verify_tokens`). Decrementing on the id
        alone would turn the last active row -- a real decode request -- into a padding row:
        zero kv_length, dummy block, and drafts sampled from a garbage attention output.
        """
        context = _make_context(
            num_decode_requests=2,
            request_ids=[100, 101],
            # In flight, but not among this step's rows.
            chunked_prefill_request_id=999,
        )
        controller, _, context = _make_draft_loop_controller(
            context, num_mtp_depths=2, active_request_count=2
        )

        controller._compute_serial_mtp_and_sample(
            base_position=torch.tensor([10, 12], device=DEVICE)
        )

        args, _ = context._mtp_begin_decode.call_args
        assert (
            args[0] == 2
        ), "a chunked request with no active row stole a draft row from a live decode request"

    def test_all_requests_draft_when_no_chunk_is_in_flight(self):
        context = _make_context(num_decode_requests=2, chunked_prefill_request_id=-1)
        controller, _, context = _make_draft_loop_controller(
            context, num_mtp_depths=2, active_request_count=2
        )

        controller._compute_serial_mtp_and_sample(
            base_position=torch.tensor([10, 12], device=DEVICE)
        )

        args, _ = context._mtp_begin_decode.call_args
        assert args[0] == 2

    @pytest.mark.parametrize("repeated_head", [True, False], ids=["repeated", "per-depth"])
    def test_cache_free_graph_keys_when_the_kv_cache_is_off(self, repeated_head):
        context = _make_context(num_decode_requests=2)
        controller, model, context = _make_draft_loop_controller(
            context, num_mtp_depths=2, graphed=True, mtp_kv_cache_on=False
        )
        model.mtp.mtp_use_repeated_layer = repeated_head
        context.using_cuda_graph_this_step = lambda: True

        controller._compute_serial_mtp_and_sample(
            base_position=torch.tensor([10, 12], device=DEVICE)
        )

        assert len(model.mtp_step_calls) == 2
        for depth, call in enumerate(model.mtp_step_calls):
            assert call["cache_key"] == ("mtp", 2, None if repeated_head else depth)
            assert call["eager"] is False
            # The kwarg must be ABSENT, not None: the cache-free ("mtp", ...) graph is captured
            # without it and replay requires the exact captured kwarg set, so an explicit
            # `mtp_inference_context=None` fails with "argument mismatch: Unexpected kwargs".
            assert "mtp_inference_context" not in call
        context._mtp_begin_decode.assert_not_called()
        # `end_forward` is NOT part of this assertion: the phase scope calls it unconditionally
        # on exit, and it is a no-op here because a disabled `MTPMetadata` never leaves
        # `MTPForwardMode.NONE`. What matters is that no draft KV bookkeeping was entered.
        assert context.mtp_metadata.forward_active is False

    def test_draft_forwards_receive_the_inference_context_when_enabled(self):
        """Without the context the MTP attention runs cache-free and appends nothing."""
        context = _make_context(num_decode_requests=2)
        controller, model, context = _make_draft_loop_controller(context, num_mtp_depths=2)

        controller._compute_serial_mtp_and_sample(
            base_position=torch.tensor([10, 12], device=DEVICE)
        )

        for call in model.mtp_step_calls:
            assert call["mtp_inference_context"] is context

    def test_positions_advance_one_per_depth(self):
        """Each sampled token advances the input position once."""
        context = _make_context(num_decode_requests=2)
        controller, model, context = _make_draft_loop_controller(context, num_mtp_depths=2)
        base_position = torch.tensor([10, 12], device=DEVICE)

        seen = []
        original = model.compute_mtp_single_step

        def recording(**kwargs):
            seen.append(kwargs["position_ids"][0, :2].clone().cpu().tolist())
            return original(**kwargs)

        model.compute_mtp_single_step = recording

        controller._compute_serial_mtp_and_sample(base_position=base_position)

        # Depth 0 ran in the fused forward; depth 1 reads base + 1.
        assert seen == [[11, 13]]

    def test_legacy_scheduling_derives_base_position_from_post_rewind_cpu_state(self):
        """With no `base_position` the loop reads the ADJUSTED offsets, not the GPU snapshot."""
        context = _make_context(num_decode_requests=2)
        controller, _, context = _make_draft_loop_controller(context, num_mtp_depths=2)
        # Post-rewind CPU state: next position = adjusted offset + processed tokens.
        context.request_kv_length_offsets[:2] = torch.tensor([6, 9], dtype=torch.int32)
        context.request_query_lengths[:2] = torch.tensor([3, 2], dtype=torch.int32)

        controller._compute_serial_mtp_and_sample(base_position=None)

        args, _ = context._mtp_begin_decode.call_args
        assert args[2].cpu().tolist() == [8, 10]  # (6+3)-1 and (9+2)-1
        assert args[2].dtype == torch.int64, "CUDA graph capture expects int64 positions"


class TestMtpCudaGraphs:
    """Graph-key selection and hidden-buffer ownership in the controller."""

    @pytest.mark.parametrize("padded_count", [2, 4, 8])
    def test_kv_graph_keys_use_the_resolved_batch_size(self, padded_count):
        """Use the EP-resolved bucket, including when it exceeds the live request count.

        These are controller key-selection checks; engine tests exercise actual capture/replay.
        """
        context = _make_context(num_decode_requests=2)
        controller, model, context = _make_draft_loop_controller(
            context, num_mtp_depths=2, active_request_count=2, graphed=True
        )
        controller._mtp_resolved_padded_count = padded_count
        context.using_cuda_graph_this_step = lambda: True

        controller._compute_serial_mtp_and_sample(
            base_position=torch.tensor([10, 12], device=DEVICE)
        )

        assert context._mtp_begin_decode.call_args.args[:2] == (2, padded_count)
        assert context._mtp_begin_decode.call_args.kwargs["graphed"] is True
        assert len(model.mtp_step_calls) == 1
        for call in model.mtp_step_calls:
            assert call["cache_key"] == ("mtp_kv", padded_count, None)
            assert call["eager"] is False
            assert call["mtp_inference_context"] is context

    def test_graphed_decision_mirrors_the_main_step_not_the_live_flag(self):
        """`_mtp_resolved_padded_count` is the EP-synced signal; the live flag is clobbered.

        The varlen fused forward runs eager and leaves `using_cuda_graph_this_step()` False. The
        draft loop must still enter graphed mode, because the real context's
        `_mtp_setup_decode_step` restores the flag from the `graphed` argument before each depth
        forward.
        """
        context = _make_context(num_decode_requests=2)
        controller, _, context = _make_draft_loop_controller(
            context, num_mtp_depths=2, active_request_count=2, graphed=True
        )
        # What the varlen fused forward leaves behind on the real ranks.
        context.using_cuda_graph_this_step = lambda: False

        controller._compute_serial_mtp_and_sample(
            base_position=torch.tensor([10, 12], device=DEVICE)
        )

        assert context._mtp_begin_decode.call_args.kwargs["graphed"] is True

    def test_eager_main_step_never_replays_a_graph(self):
        """An eager main step must keep the whole draft loop eager."""
        context = _make_context(num_decode_requests=2)
        controller, model, context = _make_draft_loop_controller(
            context, num_mtp_depths=2, active_request_count=2, graphed=False
        )
        context.using_cuda_graph_this_step = lambda: False

        controller._compute_serial_mtp_and_sample(
            base_position=torch.tensor([10, 12], device=DEVICE)
        )

        assert context._mtp_begin_decode.call_args.kwargs["graphed"] is False
        for call in model.mtp_step_calls:
            assert call["cache_key"] is None
            assert call["eager"] is True

    def test_dummy_rank_replays_kv_aware_keys_on_the_dummy_block(self):
        """An idle rank replays its peers' KV-aware graphs, staged on the dummy block."""
        context = _make_context(num_decode_requests=2)
        controller, model, context = _make_draft_loop_controller(
            context, num_mtp_depths=2, active_request_count=2, graphed=True
        )
        controller.model_config.expert_model_parallel_size = 2
        # The step's own forward runs after this and reads the bookkeeping the dummy overwrites.
        context.gpu_view._buf.fill_(7)
        step_mha = context.non_graph_attn_metadata["mha_metadata"]
        step_mha._max_seqlen_q = 64

        def clobber():
            context.gpu_view._buf.fill_(0)
            step_mha._max_seqlen_q = 1

        context._mtp_setup_decode_step.side_effect = clobber

        controller._run_dummy_serial_mtp_forward()

        assert context.gpu_view._buf.eq(7).all()
        assert step_mha._max_seqlen_q == 64
        # The fused forward's dummy, then depth 1.
        assert len(model.mtp_step_calls) == 1
        for call in model.mtp_step_calls:
            assert call["cache_key"] == ("mtp_kv", 2, None)
            assert call["eager"] is False
            assert call["mtp_inference_context"] is context
        metadata = context.mtp_metadata
        assert metadata.block_table[:2].eq(metadata.dummy_block_idx).all()
        assert metadata.graphed is True
        assert context._mtp_setup_decode_step.call_count == 1
        assert metadata.advance_decode_step.call_count == 2
        controller._mtp_dummy_prefill_forward.assert_called_once()
        context._mtp_begin_decode.assert_not_called()

    def test_dummy_rank_replays_cache_free_keys_when_the_kv_cache_is_off(self):
        """Without the MTP KV cache neither rank passes the context."""
        context = _make_context(num_decode_requests=2)
        controller, model, context = _make_draft_loop_controller(
            context, num_mtp_depths=2, active_request_count=2, graphed=True, mtp_kv_cache_on=False
        )
        controller.model_config.expert_model_parallel_size = 2

        controller._run_dummy_serial_mtp_forward()

        assert len(model.mtp_step_calls) == 2
        for call in model.mtp_step_calls:
            assert call["cache_key"] == ("mtp", 2, None)
            assert "mtp_inference_context" not in call
        controller._mtp_dummy_prefill_forward.assert_not_called()
        context._mtp_setup_decode_step.assert_not_called()

    def test_block_scope_slices_the_persistent_hidden_buffer(self):
        """Block-scope graphs write a max_tokens-sized buffer; only this step's prefix is valid."""
        context = _make_context(num_decode_requests=2)
        controller, _, context = _make_draft_loop_controller(
            context, num_mtp_depths=2, active_request_count=2
        )
        context.inference_cuda_graph_scope = InferenceCudaGraphScope.block
        context.padded_active_token_count = 3
        # An oversized persistent buffer whose tail holds stale values from a previous step.
        context.mtp_decoder_hidden_states = _hidden(16)
        original_hidden = context.mtp_decoder_hidden_states

        controller._compute_serial_mtp_and_sample(
            base_position=torch.tensor([10, 12], device=DEVICE)
        )

        passed_hidden = controller._mtp_fused_forward_varlen.call_args.args[2]
        assert passed_hidden.shape[0] == 3, "the stale tail of the graph buffer was not sliced off"
        assert _row_ids(passed_hidden) == [0, 1, 2]
        assert context.mtp_decoder_hidden_states is original_hidden

    def test_non_block_scope_releases_the_hidden_states(self):
        """In eager/layer scope the attribute holds a live tensor that should be freed."""
        context = _make_context(num_decode_requests=2)
        controller, _, context = _make_draft_loop_controller(
            context, num_mtp_depths=2, active_request_count=2
        )
        context.inference_cuda_graph_scope = InferenceCudaGraphScope.layer

        controller._compute_serial_mtp_and_sample(
            base_position=torch.tensor([10, 12], device=DEVICE)
        )

        assert context.mtp_decoder_hidden_states is None


# ---------------------------------------------------------------------------
# Expert-parallel parity and combination stress tests
# ---------------------------------------------------------------------------


def _build_step(
    num_decode_requests=0,
    prefill=(),
    accepted=(),
    chunked_prefill_request_id=-1,
    paused_request_count=0,
    num_mtp_depths=2,
    num_speculative_tokens=2,
    graphed=False,
    sp_enabled=False,
    tp_size=1,
    kv_cache_on=True,
    carried_boundary_req_id=None,
    cuda_graph_scope=InferenceCudaGraphScope.none,
):
    """Wire a controller + context for a FULL real step: fused forward and draft loop, unstubbed.

    Unlike `_make_draft_loop_controller` this leaves `_mtp_fused_forward_varlen` and
    `_mtp_dummy_prefill_forward` real, so `model.all_forwards` is the true per-step MoE forward
    log that the idle EP rank has to match.
    """
    prefill_query_lengths = tuple(q for q, _, _ in prefill)
    prefill_kv_offsets = tuple(off for _, off, _ in prefill)
    request_ids = [100 + i for i in range(num_decode_requests)] + [rid for _, _, rid in prefill]

    context = _make_context(
        num_decode_requests=num_decode_requests,
        prefill_query_lengths=prefill_query_lengths,
        prefill_kv_offsets=prefill_kv_offsets,
        request_ids=request_ids,
        chunked_prefill_request_id=chunked_prefill_request_id,
        paused_request_count=paused_request_count,
        num_speculative_tokens=num_speculative_tokens,
    )
    context.enable_mtp_kv_cache = kv_cache_on
    context.inference_cuda_graph_scope = cuda_graph_scope

    model = _make_model()
    steps = []

    def compute_mtp_single_step(**kwargs):
        if kwargs.get("draft_rows") is not None:
            return _record_fused_forward(model, kwargs)
        steps.append(kwargs)
        model.all_forwards.append(("mtp_step", kwargs))
        hidden = kwargs["hidden_states"]
        n = hidden.shape[0] if hidden is not None else 1
        return hidden, torch.zeros((n, 1, VOCAB_SIZE), device=DEVICE)

    model.compute_mtp_single_step = compute_mtp_single_step
    model.mtp_step_calls = steps

    controller = _make_controller(context, model, sp_enabled=sp_enabled, tp_size=tp_size)
    controller.num_mtp_depths = num_mtp_depths
    active = num_decode_requests + len(prefill)
    padded = active
    if sp_enabled:
        padded = ((active + tp_size - 1) // tp_size) * tp_size
    controller._mtp_resolved_padded_count = padded if graphed else None
    controller._sampled_mtp_tokens_cuda = torch.zeros(
        (num_mtp_depths, MAX_REQUESTS), dtype=torch.int64, device=DEVICE
    )
    controller._mtp_token_ids_buf = torch.zeros((1, MAX_REQUESTS), dtype=torch.int64, device=DEVICE)
    controller._mtp_position_ids_buf = torch.zeros(
        (1, MAX_REQUESTS), dtype=torch.int64, device=DEVICE
    )
    controller._sample_from_logits_2d = lambda logits_2d: torch.zeros(
        logits_2d.shape[0], dtype=torch.int64, device=DEVICE
    )
    if accepted:
        controller._accepted_token_counts_per_request[: len(accepted)] = torch.tensor(
            accepted, dtype=torch.int64, device=DEVICE
        )
    if carried_boundary_req_id is not None:
        # Seed at the position the carrying request's next chunk will ask for: its seam is
        # `off - 1`, and prefill entries are (q, off, request_id).
        carried_off = next(off for _, off, rid in prefill if rid == carried_boundary_req_id)
        _seed_carry(context, req_id=carried_boundary_req_id, position=carried_off - 1)

    # Packed main hiddens: decode slots first, then each prefill chunk.
    stride = num_speculative_tokens + 1
    total_tokens = num_decode_requests * stride + sum(prefill_query_lengths)
    context.mtp_decoder_hidden_states = _hidden(max(total_tokens, active))
    context.padded_active_token_count = max(total_tokens, active)
    controller._last_accepted_seq_indices = torch.arange(active, device=DEVICE)

    # The real context's `_mtp_setup_decode_step` routes to graph or non-graph metadata and
    # RESTORES the live graph flag (which the eager fused forward clobbered to False). Emulate
    # that here so the depth loop's `eager=`/`cache_key=` decisions are exercised faithfully.
    state = {"graphed": False, "positions": [], "scratch": False, "scratch_setups": 0}

    def begin_decode(active_count, padded_count, start_positions, graphed=False):
        state["scratch"] = False
        state["graphed"] = graphed
        state["begin"] = (active_count, padded_count, start_positions.clone())
        state["offsets"] = start_positions.clone()
        context._using_cuda_graph_this_step = graphed

    def begin_decode_for_capture(padded_count, graphed=True):
        # The EP placeholder's staging: every row on the dummy block at position 0.
        state["scratch"] = True
        state["graphed"] = graphed
        state["offsets"] = torch.zeros(padded_count, dtype=torch.int64, device=DEVICE)
        context._using_cuda_graph_this_step = graphed

    def setup_decode_step():
        context._using_cuda_graph_this_step = state["graphed"]
        if state["scratch"]:
            state["scratch_setups"] += 1
        else:
            state["positions"].append(state["offsets"].cpu().tolist())

    def advance_decode_step():
        state["offsets"] = state["offsets"] + 1

    # Match the main forward's graph decision, from which production derives
    # `_mtp_resolved_padded_count`. Cache-free drafting reuses this flag directly;
    # only KV-aware drafting updates it through `setup_decode_step`.
    context._using_cuda_graph_this_step = graphed
    context.using_cuda_graph_this_step = lambda: context._using_cuda_graph_this_step
    context._mtp_begin_decode = mock.Mock(side_effect=begin_decode)
    context._mtp_setup_decode_step = mock.Mock(side_effect=setup_decode_step)
    context.mtp_metadata.begin_decode_for_capture = mock.Mock(side_effect=begin_decode_for_capture)
    context.mtp_metadata.advance_decode_step = mock.Mock(side_effect=advance_decode_step)
    context.mtp_metadata.end_forward = mock.Mock()
    # The fused forward drives real prefill metadata; keep recording it.
    return controller, model, context, state


class TestSerialMtpCacheReadBounds:
    @pytest.mark.parametrize("depth,accepted", [(d, a) for d in (1, 2, 3) for a in range(d + 1)])
    @pytest.mark.parametrize("graphed", [False, True])
    def test_omitted_append_is_overwritten_before_any_causal_read(self, depth, accepted, graphed):
        """Compare a populated final slot with an unwritten one for every acceptance count.

        Run the real fused-forward packing and draft loop against an attention oracle that
        writes each row's KV before reading its causal prefix, row by row as in-batch causal
        attention does. A NaN in any unwritten slot makes a premature read observable. Graph
        mode exercises the same position setup through replay keys.
        """
        previous_start = 7
        omitted_position = previous_start + depth

        def run(omitted_value):
            controller, model, context, state = _build_step(
                num_decode_requests=1,
                accepted=(accepted,),
                num_mtp_depths=depth,
                num_speculative_tokens=depth,
                graphed=graphed,
            )
            controller._last_accepted_seq_indices = torch.tensor([accepted], device=DEVICE)
            controller._sample_from_logits_2d = lambda logits: logits.argmax(dim=-1)
            cache = torch.full((32,), float("nan"), device=DEVICE)
            # The preceding D draft forwards populated up to, but not including, this slot.
            cache[:omitted_position] = torch.arange(omitted_position, device=DEVICE) + 1
            cache[omitted_position] = omitted_value
            logits_seen = []
            writes = []

            def attend(position, hidden, token):
                cache[position] = hidden.flatten()[0] + token
                writes.append(position)
                prefix = cache[: position + 1]
                assert torch.isfinite(prefix).all(), "read KV that no forward has written"
                return prefix.mean()

            def outputs(value, like):
                hidden = torch.ones_like(like) * value
                distance = torch.arange(VOCAB_SIZE, device=DEVICE) - (value % VOCAB_SIZE)
                logits = -distance.square().view(1, 1, -1)
                logits_seen.append(logits.clone())
                return hidden, logits

            def fused_forward(**kwargs):
                # One request: its accepted drafts' rows, then its draft-0 row, whose output
                # is depth 0's.
                metadata = context.setup_prefill_calls[-1]
                start = int(metadata["request_start_positions"][0])
                count = int(metadata["append_counts"][0])
                for i in range(count):
                    value = attend(
                        start + i, kwargs["hidden_states"][i], kwargs["next_token_ids"][0, i]
                    )
                return outputs(value, kwargs["hidden_states"][:1])

            def draft_forward(**kwargs):
                if kwargs.get("draft_rows") is not None:
                    return fused_forward(**kwargs)
                position = int(state["offsets"][0])
                value = attend(position, kwargs["hidden_states"][0], kwargs["next_token_ids"][0, 0])
                return outputs(value, kwargs["hidden_states"])

            model.compute_mtp_single_step = draft_forward
            # Main verification starts one position beyond the previous depth-0 write.
            base_position = torch.tensor([previous_start + accepted + 2], device=DEVICE)
            controller._compute_serial_mtp_and_sample(base_position=base_position)
            assert omitted_position in writes
            return torch.cat(logits_seen), controller._sampled_mtp_tokens_cuda[:, :1].clone()

        with_append = run(12345.0)
        without_append = run(float("nan"))
        for expected, actual in zip(with_append, without_append):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def _identity_sp_patches():
    """Patch the SP collectives to identities so shapes/paddings stay observable."""
    return (
        mock.patch(
            "megatron.core.inference.text_generation_controllers.mtp_controller_mixin."
            "scatter_to_sequence_parallel_region",
            side_effect=lambda t, group=None: t,
        ),
        mock.patch(
            "megatron.core.inference.text_generation_controllers.mtp_controller_mixin."
            "gather_from_sequence_parallel_region",
            side_effect=lambda t, group=None: t,
        ),
    )


class TestExpertParallelForwardParity:
    """Idle EP ranks must issue the same MoE forwards as real ranks, or the all-to-all hangs."""

    @staticmethod
    def _dummy_rank_forwards(num_mtp_depths, graphed, kv_cache_on, sp_enabled=False, tp_size=1):
        """Run the idle-rank path in isolation and return its forward log."""
        context = _make_context(num_decode_requests=0)
        context.enable_mtp_kv_cache = kv_cache_on
        model = _make_model()
        steps = []

        def compute_mtp_single_step(**kwargs):
            if kwargs.get("draft_rows") is not None:
                return _record_fused_forward(model, kwargs)
            steps.append(kwargs)
            model.all_forwards.append(("mtp_step", kwargs))
            hidden = kwargs["hidden_states"]
            n = hidden.shape[0] if hidden is not None else 1
            return hidden, torch.zeros((n, 1, VOCAB_SIZE), device=DEVICE)

        model.compute_mtp_single_step = compute_mtp_single_step
        model.mtp_step_calls = steps

        controller = _make_controller(context, model, sp_enabled=sp_enabled, tp_size=tp_size)
        controller.num_mtp_depths = num_mtp_depths
        controller.model_config.expert_model_parallel_size = 2
        controller._mtp_resolved_padded_count = (tp_size if sp_enabled else 2) if graphed else None

        patches = _identity_sp_patches()
        with patches[0], patches[1]:
            controller._run_dummy_serial_mtp_forward()
        return model.all_forwards

    @pytest.mark.parametrize("num_mtp_depths", [1, 2, 3])
    @pytest.mark.parametrize("graphed", [False, True])
    @pytest.mark.parametrize("kv_cache_on", [False, True])
    def test_real_and_dummy_ranks_match_forward_count_and_graph_mode(
        self, num_mtp_depths, graphed, kv_cache_on
    ):
        """Real and idle ranks must match both forward count and eager/graph mode."""
        controller, model, context, _ = _build_step(
            num_decode_requests=2,
            accepted=(2, 1),
            num_mtp_depths=num_mtp_depths,
            graphed=graphed,
            kv_cache_on=kv_cache_on,
        )
        controller._compute_serial_mtp_and_sample(
            base_position=torch.tensor([10, 12], device=DEVICE)
        )
        real_forwards = list(model.all_forwards)

        dummy_forwards = self._dummy_rank_forwards(num_mtp_depths, graphed, kv_cache_on)

        # With the MTP KV cache, depth 0 is the fused forward: D forwards either way.
        expected = num_mtp_depths
        assert len(real_forwards) == expected
        assert len(dummy_forwards) == len(real_forwards), (
            f"EP mismatch: real rank issued {len(real_forwards)} MTP forwards, "
            f"idle rank issued {len(dummy_forwards)}"
        )
        real_modes = [kw["eager"] for tag, kw in real_forwards if tag == "mtp_step"]
        dummy_modes = [kw["eager"] for tag, kw in dummy_forwards if tag == "mtp_step"]
        real_depth_modes = [not graphed] * (num_mtp_depths - (1 if kv_cache_on else 0))
        assert real_modes == real_depth_modes
        assert dummy_modes == real_modes

    def test_all_rejected_step_still_runs_the_fused_forward(self):
        """All drafts rejected: every request still writes its draft-0 row, so the real rank
        runs the fused forward (no dummy slot) and the count still matches the idle rank's."""
        controller, model, context, _ = _build_step(
            num_decode_requests=2, accepted=(0, 0), num_mtp_depths=2
        )

        controller._compute_serial_mtp_and_sample(
            base_position=torch.tensor([10, 12], device=DEVICE)
        )

        assert [tag for tag, _ in model.all_forwards] == ["mtp_fused", "mtp_step"]
        context.mtp_metadata.begin_decode_for_capture.assert_not_called()
        dummy = self._dummy_rank_forwards(2, graphed=False, kv_cache_on=True)
        assert len(dummy) == len(model.all_forwards)

    def test_dummy_rank_matches_a_real_rank_with_no_row_to_write(self):
        """Only a one-token mid-prompt chunk: the real rank runs the EP-balance dummy slot in
        place of the fused forward, so the count still matches."""
        controller, model, context, _ = _build_step(
            prefill=((1, 0, 200),), chunked_prefill_request_id=200, num_mtp_depths=2
        )

        controller._compute_serial_mtp_and_sample(base_position=torch.tensor([1], device=DEVICE))

        assert [tag for tag, _ in model.all_forwards] == ["mtp_layer", "mtp_step"]
        assert model.all_forwards[0][1]["inference_context"] is context
        context.mtp_metadata.begin_decode_for_capture.assert_called_once_with(1, graphed=False)
        dummy = self._dummy_rank_forwards(2, graphed=False, kv_cache_on=True)
        assert len(dummy) == len(model.all_forwards)

    def test_fused_slot_is_issued_exactly_once_per_step(self):
        """Real or dummy, there is exactly one fused forward -- never zero, never two."""
        cases = (((2, 1), ()), ((0, 0), ()), ((0, 0), ((4, 0, 200),)))
        for accepted, prefill in cases:
            controller, model, context, _ = _build_step(
                num_decode_requests=2, prefill=prefill, accepted=accepted, num_mtp_depths=2
            )
            base = torch.tensor([10, 12, 4][: 2 + len(prefill)], device=DEVICE)

            controller._compute_serial_mtp_and_sample(base_position=base)

            slots = [tag for tag, _ in model.all_forwards if tag in ("mtp_fused", "mtp_layer")]
            assert len(slots) == 1, f"accepted={accepted} prefill={prefill} -> {len(slots)} slots"

    @pytest.mark.parametrize("num_mtp_depths", [2, 3])
    def test_sequence_parallel_ranks_stay_matched(self, num_mtp_depths):
        """Under SP both paths pad to the same TP-aligned width."""
        controller, model, context, _ = _build_step(
            num_decode_requests=2,
            accepted=(2, 1),
            num_mtp_depths=num_mtp_depths,
            graphed=True,
            sp_enabled=True,
            tp_size=4,
        )
        patches = _identity_sp_patches()
        with patches[0], patches[1]:
            controller._compute_serial_mtp_and_sample(
                base_position=torch.tensor([10, 12], device=DEVICE)
            )

        dummy = self._dummy_rank_forwards(
            num_mtp_depths, graphed=True, kv_cache_on=True, sp_enabled=True, tp_size=4
        )
        assert len(dummy) == len(model.all_forwards)
        real_widths = {
            kw["next_token_ids"].shape[-1] for tag, kw in model.all_forwards if tag == "mtp_step"
        }
        dummy_widths = {kw["next_token_ids"].shape[-1] for tag, kw in dummy if tag == "mtp_step"}
        assert real_widths == dummy_widths == {4}

    def test_nvls_routing_mask_is_repointed_for_the_request_shaped_forwards(self):
        """MTP forwards are request-count shaped; the mask must follow, else padding rows route."""
        controller, model, context, _ = _build_step(
            num_decode_requests=1, prefill=((5, 0, 200),), accepted=(2,), num_mtp_depths=2
        )
        context._nvls_dispatcher = object()

        with mock.patch(
            "megatron.core.inference.text_generation_controllers.mtp_controller_mixin."
            "NVLSAllGatherVDispatcher"
        ) as nvls:
            controller._compute_serial_mtp_and_sample(
                base_position=torch.tensor([10, 5], device=DEVICE)
            )

        counts = [call.args[0] for call in nvls.modify_real_token_count_for_mtp.call_args_list]
        # First the fused forward's packed token total (2 accepted + 1 draft row, 4 prompt + 1
        # draft row), then the draft loop's request count.
        assert counts == [8, 2]


class TestMtpKvCacheCombinations:
    """Stress the optimizations together: prefix caching, chunked prefill, CUDA graphs, SP, EP.

    Each scenario asserts the invariants that must hold in EVERY combination rather than
    scenario-specific values, so new combinations can be added cheaply.
    """

    SCENARIOS = {
        # name: kwargs for _build_step, plus the base positions to drive it with.
        "decode_only_eager": dict(num_decode_requests=2, accepted=(2, 1), base=[10, 12]),
        "decode_only_graphed": dict(
            num_decode_requests=2, accepted=(2, 1), graphed=True, base=[10, 12]
        ),
        "fresh_prefill_only": dict(prefill=((5, 0, 200),), base=[5]),
        "prefix_cache_hit_only": dict(prefill=((3, 8, 200),), base=[11]),
        "continuation_chunk_only": dict(
            prefill=((3, 8, 200),), carried_boundary_req_id=200, base=[11]
        ),
        "mixed_decode_and_fresh_prefill": dict(
            num_decode_requests=1, prefill=((4, 0, 200),), accepted=(2,), base=[10, 4]
        ),
        "mixed_decode_and_prefix_hit": dict(
            num_decode_requests=1, prefill=((3, 8, 200),), accepted=(1,), base=[10, 11]
        ),
        "chunked_prefill_in_flight": dict(
            num_decode_requests=1,
            prefill=((4, 0, 200),),
            accepted=(2,),
            chunked_prefill_request_id=200,
            base=[10, 4],
        ),
        "chunked_continuation_with_decode_graphed": dict(
            num_decode_requests=1,
            prefill=((3, 8, 200),),
            accepted=(2,),
            chunked_prefill_request_id=200,
            carried_boundary_req_id=200,
            graphed=True,
            base=[10, 11],
        ),
        "prefix_hit_plus_chunked_plus_paused": dict(
            num_decode_requests=1,
            prefill=((3, 8, 200),),
            accepted=(1,),
            chunked_prefill_request_id=200,
            paused_request_count=2,
            base=[10, 11],
        ),
        "sp_graphed_mixed": dict(
            num_decode_requests=1,
            prefill=((4, 0, 200),),
            accepted=(2,),
            graphed=True,
            sp_enabled=True,
            tp_size=4,
            base=[10, 4],
        ),
        "block_scope_graphed_decode": dict(
            num_decode_requests=2,
            accepted=(2, 1),
            graphed=True,
            cuda_graph_scope=InferenceCudaGraphScope.block,
            base=[10, 12],
        ),
        "all_rejected_with_prefix_hit": dict(
            num_decode_requests=2, prefill=((3, 8, 200),), accepted=(0, 0), base=[10, 12, 11]
        ),
        "depth_one_chunked_graphed": dict(
            num_decode_requests=1,
            prefill=((4, 0, 200),),
            accepted=(1,),
            chunked_prefill_request_id=200,
            graphed=True,
            num_mtp_depths=1,
            base=[10, 4],
        ),
    }

    @pytest.mark.parametrize("scenario_name", sorted(SCENARIOS))
    def test_invariants_hold(self, scenario_name):
        kwargs = dict(self.SCENARIOS[scenario_name])
        base = kwargs.pop("base")
        num_mtp_depths = kwargs.pop("num_mtp_depths", 2)
        sp_enabled = kwargs.get("sp_enabled", False)
        tp_size = kwargs.get("tp_size", 1)
        graphed = kwargs.get("graphed", False)

        controller, model, context, state = _build_step(num_mtp_depths=num_mtp_depths, **kwargs)
        base_position = torch.tensor(base, device=DEVICE)
        active = kwargs.get("num_decode_requests", 0) + len(kwargs.get("prefill", ()))

        patches = _identity_sp_patches()
        with patches[0], patches[1]:
            controller._compute_serial_mtp_and_sample(base_position=base_position)

        # 1. EP: exactly one fused slot (depth 0 included) and D - 1 depth forwards.
        slots = [tag for tag, _ in model.all_forwards if tag in ("mtp_fused", "mtp_layer")]
        steps = [kw for tag, kw in model.all_forwards if tag == "mtp_step"]
        assert len(slots) == 1
        assert len(steps) == num_mtp_depths - 1

        # 2. CUDA graphs: every draft uses the resolved KV-aware key, or stays eager.
        padded = controller._mtp_resolved_padded_count or active
        if sp_enabled:
            padded = ((active + tp_size - 1) // tp_size) * tp_size
        keys = [kw["cache_key"] for kw in steps]
        if graphed:
            assert keys == [("mtp_kv", padded, None)] * (num_mtp_depths - 1)
            assert all(kw["eager"] is False for kw in steps)
        else:
            assert all(k is None for k in keys)
            assert all(kw["eager"] is True for kw in steps)

        # 3. Draft writes: one setup per later depth, one advance per depth (depth 0 inside the
        # fused forward), positions strictly +1 per depth. A step with no row to write runs the
        # EP placeholder, which stages one scratch depth instead.
        placeholder_ran = not context.setup_prefill_calls
        assert state["scratch_setups"] == int(placeholder_ran)
        assert context._mtp_setup_decode_step.call_count == num_mtp_depths - 1 + int(
            placeholder_ran
        )
        assert context.mtp_metadata.advance_decode_step.call_count == num_mtp_depths
        # One `end_forward` closes each MTP forward phase: the draft loop always, plus the
        # fused slot (one `_mtp_setup_prefill_step` per forward, or the placeholder).
        assert context.mtp_metadata.end_forward.call_count == 1 + len(
            context.setup_prefill_calls
        ) + int(placeholder_ran)
        positions = state["positions"]
        # Depth 0 wrote `base - 1` in the fused forward; depth 1 reads from `base`.
        if positions:
            assert positions[0] == base_position.cpu().tolist()
        for earlier, later in zip(positions, positions[1:]):
            assert [b - a for a, b in zip(earlier, later)] == [1] * len(earlier)

        # 4. Drafting excludes a mid-prompt chunked request but keeps the graph size.
        begin_active, begin_padded, _ = state["begin"]
        expected_drafters = active - (
            1 if kwargs.get("chunked_prefill_request_id", -1) != -1 else 0
        )
        assert begin_active == expected_drafters
        assert begin_padded == padded

        # 5. The fused forward never emits a negative start or count, and every drafting
        # request's last row is its draft-0 row at `base - 1`.
        for call in context.setup_prefill_calls:
            assert (call["append_counts"] >= 0).all()
            if call["request_start_positions"] is not None:
                assert (call["request_start_positions"] >= 0).all()
            ends = call["request_start_positions"] + call["append_counts"]
            assert ends[:expected_drafters].cpu().tolist() == base[:expected_drafters]
            assert int(call["draft_rows"].sum()) == expected_drafters

        # 6. A boundary hidden is carried only while a chunk is genuinely in flight.
        if kwargs.get("chunked_prefill_request_id", -1) == -1:
            assert not context.mtp_metadata.chunk_boundary_valid
            assert context.mtp_metadata.chunk_boundary_req_id == -1

        dummy = TestExpertParallelForwardParity._dummy_rank_forwards(
            num_mtp_depths,
            graphed=graphed,
            kv_cache_on=True,
            sp_enabled=sp_enabled,
            tp_size=tp_size,
        )
        assert len(dummy) == len(model.all_forwards), (
            f"{scenario_name}: real rank issued {len(model.all_forwards)} MTP forwards, "
            f"idle rank issued {len(dummy)}"
        )


class TestMoeDispatchSpansRanks:
    """Idle-rank dummy forwards are gated on the dispatch (tp_ep) group, not on EP alone."""

    @staticmethod
    def _controller(ep_size, etp_size, group=None):
        context = SimpleNamespace(expert_tensor_and_model_parallel_group=group)
        return SimpleNamespace(
            inference_wrapped_model=SimpleNamespace(inference_context=context),
            model_config=SimpleNamespace(
                expert_model_parallel_size=ep_size, expert_tensor_parallel_size=etp_size
            ),
        )

    @pytest.mark.parametrize(
        "ep_size, etp_size, expected",
        [(1, 1, False), (2, 1, True), (1, 4, True), (2, 2, True)],
        ids=["no-moe-parallelism", "ep-only", "etp-only", "ep-and-etp"],
    )
    def test_falls_back_to_config_without_a_group(self, ep_size, etp_size, expected):
        controller = self._controller(ep_size, etp_size)
        assert MTPControllerMixin._moe_dispatch_spans_ranks(controller) is expected

    @pytest.mark.parametrize("group_size, expected", [(1, False), (4, True)])
    def test_uses_the_tp_ep_group_size_when_available(self, group_size, expected):
        # The group decides even when the config alone would say otherwise.
        controller = self._controller(ep_size=1, etp_size=1, group=object())
        with mock.patch(
            "megatron.core.inference.text_generation_controllers.mtp_controller_mixin.get_pg_size",
            return_value=group_size,
        ):
            assert MTPControllerMixin._moe_dispatch_spans_ranks(controller) is expected

    @pytest.mark.parametrize("kv_cache_on", [False, True])
    def test_idle_rank_runs_dummy_forwards_under_expert_tp_only(self, kv_cache_on):
        """EP == 1, ETP > 1: the idle rank must still issue its dummy MTP forwards."""
        context = _make_context(num_decode_requests=0)
        context.enable_mtp_kv_cache = kv_cache_on
        model = _make_model()

        def compute_mtp_single_step(**kwargs):
            if kwargs.get("draft_rows") is not None:
                return _record_fused_forward(model, kwargs)
            model.all_forwards.append(("mtp_step", kwargs))
            hidden = kwargs["hidden_states"]
            n = hidden.shape[0] if hidden is not None else 1
            return hidden, torch.zeros((n, 1, VOCAB_SIZE), device=DEVICE)

        model.compute_mtp_single_step = compute_mtp_single_step
        controller = _make_controller(context, model)
        controller.num_mtp_depths = 2
        controller.model_config.expert_model_parallel_size = 1
        controller.model_config.expert_tensor_parallel_size = 4
        controller._mtp_resolved_padded_count = None
        context.expert_tensor_and_model_parallel_group = None

        patches = _identity_sp_patches()
        with patches[0], patches[1]:
            controller._run_dummy_serial_mtp_forward()

        # D forwards with or without the MTP KV cache (depth 0 is then the fused forward).
        assert len(model.all_forwards) == 2

    @pytest.mark.parametrize("sp_enabled, tp_size", [(False, 1), (True, 2)])
    def test_eager_pp_stages_agree_on_the_logits_broadcast_shape(self, sp_enabled, tp_size):
        """EP == 1, ETP > 1, PP > 1, eager: every stage joins the PP broadcast at one shape.

        Non-final stages hold no MTP layer, so they never build the dummy tensors, but they
        still receive the last stage's per-depth logits broadcast.
        """
        num_mtp_depths = 2
        shapes = {}
        for is_last_stage in (True, False):
            context = _make_context(num_decode_requests=0)
            context.enable_mtp_kv_cache = False
            model = _make_model()

            def compute_mtp_single_step(**kwargs):
                if kwargs.get("draft_rows") is not None:
                    return _record_fused_forward(model, kwargs)
                hidden = kwargs["hidden_states"]
                return hidden, torch.zeros((hidden.shape[0], 1, VOCAB_SIZE), device=DEVICE)

            model.compute_mtp_single_step = compute_mtp_single_step
            controller = _make_controller(context, model, sp_enabled=sp_enabled, tp_size=tp_size)
            controller.num_mtp_depths = num_mtp_depths
            controller.model_config.expert_model_parallel_size = 1
            controller.model_config.expert_tensor_parallel_size = 4
            context.expert_tensor_and_model_parallel_group = None
            controller._mtp_resolved_padded_count = None
            controller._is_last_pp_stage = is_last_stage
            controller.model_is_pipeline_parallel = True
            controller.pp_group = None
            controller._logits_dtype = torch.float32

            broadcast = mock.Mock(side_effect=lambda size, **kwargs: kwargs["tensor"])
            patches = _identity_sp_patches()
            with (
                patches[0],
                patches[1],
                mock.patch(
                    "megatron.core.inference.text_generation_controllers.mtp_controller_mixin."
                    "broadcast_from_last_pipeline_stage",
                    broadcast,
                ),
            ):
                controller._run_dummy_serial_mtp_forward()

            assert broadcast.call_count == num_mtp_depths
            shapes[is_last_stage] = [call.args[0] for call in broadcast.call_args_list]
            if not is_last_stage:
                assert all(call.kwargs["tensor"] is None for call in broadcast.call_args_list)

        expected = [[tp_size if sp_enabled else 1, VOCAB_SIZE]] * num_mtp_depths
        assert shapes[True] == shapes[False] == expected


@pytest.mark.parametrize("num_spec", [1, 3])
def test_commit_row_indices_are_a_prefix_view_of_the_preallocated_rows(num_spec):
    """`_mtp_commit_row_indices` slices one buffer built for every request slot.

    Request r's slot j (of num_spec + 1) reads main-forward row r * (num_spec + 1) + j, so the
    rows of the first `padded_count` requests are a prefix, returned as a view rather than a
    fresh allocation.
    """
    slots = num_spec + 1
    built = build_mtp_commit_row_indices(4, num_spec, DEVICE)
    assert built.tolist() == [r * slots + j for r in range(4) for j in range(slots)]
    context = _make_context(num_decode_requests=1, num_speculative_tokens=num_spec)
    controller = _make_controller(context, _make_model())
    for padded_count in (1, 2, MAX_REQUESTS):
        rows = controller._mtp_commit_row_indices(padded_count)
        expected = [r * slots + j for r in range(padded_count) for j in range(slots)]
        assert rows.tolist() == expected
        assert rows.data_ptr() == controller._mtp_commit_row_indices_buf.data_ptr()
    with pytest.raises(AssertionError):
        controller._mtp_commit_row_indices(MAX_REQUESTS + 1)
