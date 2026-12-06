# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Bit-exact replay of DSA-over-GQA inference through FlashInfer's DSA kernels.

Covers the NVFP4 index-key and query quantize-and-write, and full decode, prefill and mixed
steps of ``flashinfer_sparse_attention`` (indexer scoring, selection, exact top-k, and sparse
attention), with the plan built on the host. Steps replay bit-exactly only with
``deterministic=True`` (deterministic or batch-invariant mode), where every row takes an exact
top-k with ties broken toward smaller positions: gvr_2 and the threshold select may admit
different keys among scores tied at the cutoff from run to run. With ``batch_invariant=True`` a
decode row's output is also the same bits at any batch size. NVFP4 index keys are rejected in
deterministic mode.
"""

from types import SimpleNamespace

import pytest
import torch

from megatron.core.transformer.experimental_attention_variant import dsa_gqa_flashinfer
from tests.unit_tests.determinism.kernels.harness import assert_replays_bit_exact, seeded

pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU"),
    pytest.mark.launch_on_gb200,
]

HEADS, HEAD_DIM, INDEX_DIM, TOPK, PAGE = 16, 256, 128, 512, 256


def _require_flashinfer_dsa(index_key_dtype="bf16"):
    device = torch.device("cuda", torch.cuda.current_device())
    if not (
        dsa_gqa_flashinfer.HAVE_FLASHINFER_DSA
        and dsa_gqa_flashinfer.flashinfer_dsa_supported(device, TOPK, INDEX_DIM, PAGE, HEADS)
    ):
        pytest.skip("FlashInfer's DSA kernels are not installed or not supported here")
    if index_key_dtype == "nvfp4" and not dsa_gqa_flashinfer.HAVE_FLASHINFER_DSA_NVFP4:
        pytest.skip("FlashInfer's NVFP4 indexer kernels are not installed")
    return device


def test_nvfp4_index_key_write_replays():
    """Quantizing a large step of keys (padding tokens included) into the NVFP4 cache, and its
    queries into NVFP4 rows, is bit-exact under contention."""
    device = _require_flashinfer_dsa("nvfp4")
    seeded()
    blocks, tokens = 512, 65536
    keys = torch.randn(tokens, INDEX_DIM, device=device, dtype=torch.bfloat16) * 4
    query = torch.randn(tokens, INDEX_DIM, device=device, dtype=torch.bfloat16)
    slot = torch.randperm(blocks * PAGE, device=device)[:tokens]
    block_idx, positions = slot // PAGE, slot % PAGE
    block_idx[::5] = -1

    def write(keys, query):
        cache = torch.zeros(
            dsa_gqa_flashinfer.nvfp4_index_cache_shape(blocks, PAGE),
            device=device,
            dtype=torch.uint8,
        )
        packed, scales = dsa_gqa_flashinfer.write_nvfp4_index_keys(
            keys, query, cache, block_idx, positions
        )
        return cache, packed, scales

    assert_replays_bit_exact(
        write,
        dict(keys=keys, query=query),
        backward=False,
        contention=True,
        what="FlashInfer NVFP4 index-key write",
    )


def _plan(
    device,
    query_lengths,
    kv_lengths,
    padded_rows,
    padded_requests,
    decode_only,
    bound,
    decode_tokens=1,
):
    """A step plan on ``device`` and a random block table of ``bound // PAGE`` blocks per
    request."""
    max_pages = bound // PAGE
    table = torch.randperm(padded_requests * max_pages, device=device, dtype=torch.int32)
    arrays = dsa_gqa_flashinfer.build_step_plan(
        query_lengths,
        kv_lengths,
        padded_rows=padded_rows,
        padded_requests=padded_requests,
        decode_only=decode_only,
        heads=HEADS,
        decode_tokens=decode_tokens,
    )
    sizes = dsa_gqa_flashinfer.plan_sizes(
        padded_rows, padded_requests, decode_only, decode_tokens=decode_tokens
    )
    page_table = torch.zeros(
        padded_requests,
        dsa_gqa_flashinfer.page_table_columns(max_pages, PAGE, bound, TOPK),
        device=device,
        dtype=torch.int32,
    )
    dsa_gqa_flashinfer.fill_page_table(table.view(padded_requests, -1), PAGE, page_table)
    return dsa_gqa_flashinfer.StepPlan(
        decode_rows=sizes["decode_rows"],
        num_tiles=sizes["tiles"],
        max_context=bound,
        page_table=page_table,
        group=dsa_gqa_flashinfer.union_group(HEADS),
        union_keys=bound,
        **{name: torch.from_numpy(v).to(device) for name, v in arrays.items()},
    )


@pytest.mark.parametrize("decode_tokens", [1, 3], ids=["decode", "speculative-decode"])
def test_flashinfer_sparse_attention_replays(decode_tokens):
    """A mixed step replays bit-exactly, including speculative-decoding steps whose decode
    requests add 1 + k rows, each a decode-path row with its own causal key count."""
    device = _require_flashinfer_dsa()
    seeded()
    padded_rows, padded_requests, bound = 384, 4, 6144
    d = decode_tokens
    plan = _plan(
        device, [d, d, 300, 37], [700, 6000, 3000, 37], 384, 4, False, bound, decode_tokens=d
    )
    num_pages = padded_requests * (bound // PAGE)
    keys = torch.randn(num_pages, PAGE, 1, HEAD_DIM, device=device, dtype=torch.bfloat16)
    values = torch.randn_like(keys)
    index_keys = torch.randn(num_pages, PAGE, INDEX_DIM, device=device, dtype=torch.bfloat16)
    query = torch.randn(padded_rows, HEADS, HEAD_DIM, device=device, dtype=torch.bfloat16)
    index_query = torch.randn(padded_rows, INDEX_DIM, device=device, dtype=torch.bfloat16)

    def attend(query, index_query, keys, values, index_keys):
        return dsa_gqa_flashinfer.flashinfer_sparse_attention(
            query=query,
            key_cache=keys,
            value_cache=values,
            index_query=index_query,
            index_key_cache=index_keys,
            plan=plan,
            index_topk=TOPK,
            softmax_scale=HEAD_DIM**-0.5,
            deterministic=True,
        )

    assert_replays_bit_exact(
        attend,
        dict(query=query, index_query=index_query, keys=keys, values=values, index_keys=index_keys),
        backward=False,
        what="FlashInfer DSA sparse attention",
    )


@pytest.mark.parametrize("decode_tokens", [1, 3], ids=["decode", "speculative-decode"])
def test_flashinfer_sparse_attention_with_kv_offload_replays(decode_tokens):
    """The same mixed step with the K/V pool in host memory (``offload``: prefill rows read
    their union-core rows from the HBM staging area, decode rows from the hot buffers) replays
    bit-exactly from the same hot-buffer state and equals the step without the offload."""
    from megatron.core.inference.kv_offload.dsa_kv_offload import DSAKVOffload

    device = _require_flashinfer_dsa()
    seeded()
    padded_rows, padded_requests, bound = 384, 4, 6144
    d = decode_tokens
    plan = _plan(
        device, [d, d, 300, 37], [700, 6000, 3000, 37], 384, 4, False, bound, decode_tokens=d
    )
    pages = bound // PAGE
    num_pages = padded_requests * pages
    off = DSAKVOffload(
        num_layers=1,
        num_blocks=num_pages,
        block_size=PAGE,
        head_dim=HEAD_DIM,
        dtype=torch.bfloat16,
        hot_slots=padded_requests,
        hot_rows=[4 * TOPK],
        index_topk=TOPK,
        decode_tokens=d,
        max_context=bound,
        stage_blocks=2 * pages,
        max_requests=padded_requests,
        max_decode_rows=padded_requests * d,
        page_table_columns=plan.page_table.size(1),
        max_kv_blocks=pages,
    )
    try:
        keys, values = off.memory_buffer[0, 0], off.memory_buffer[1, 0]
        keys.copy_(torch.randn_like(keys))
        values.copy_(torch.randn_like(values))
        index_keys = torch.randn(num_pages, PAGE, INDEX_DIM, device=device, dtype=torch.bfloat16)
        query = torch.randn(padded_rows, HEADS, HEAD_DIM, device=device, dtype=torch.bfloat16)
        index_query = torch.randn(padded_rows, INDEX_DIM, device=device, dtype=torch.bfloat16)
        # The block table behind the plan's 64-key page table (four pages per block).
        table = (
            plan.page_table[:, : pages * (PAGE // 64) : PAGE // 64] // (PAGE // 64)
        ).contiguous()
        off.update_stage([700, 6000, 3000, 37], [2, 3], padded_requests)
        off.transfer_stage(table, non_blocking=False)

        def attend(query, index_query, index_keys, offload):
            if offload is not None:
                off.reset()
                off.update_hot_slots(range(padded_requests), padded_requests)
                off.transfer_hot_slots(non_blocking=False)
                off.steps.zero_()
            return dsa_gqa_flashinfer.flashinfer_sparse_attention(
                query=query,
                key_cache=keys,
                value_cache=values,
                index_query=index_query,
                index_key_cache=index_keys,
                plan=plan,
                index_topk=TOPK,
                softmax_scale=HEAD_DIM**-0.5,
                deterministic=True,
                offload=offload,
            )

        inputs = dict(query=query, index_query=index_query, index_keys=index_keys)
        assert torch.equal(attend(offload=off, **inputs), attend(offload=None, **inputs))
        assert_replays_bit_exact(
            lambda **kw: attend(offload=off, **kw),
            inputs,
            backward=False,
            what="FlashInfer DSA sparse attention with the K/V offload",
        )
    finally:
        off.close()


@pytest.mark.parametrize(
    "query_lengths,kv_lengths,padded_rows,padded_requests,decode_only,decode_tokens",
    [
        ([1, 1, 1], [700, 6000, 1], 4, 4, True, 1),
        ([300, 45], [300, 900], 384, 4, False, 1),
        ([1, 1, 300, 37], [2600, 9, 3000, 37], 384, 4, False, 1),
        ([3, 3, 3], [700, 6000, 3], 12, 4, True, 3),
    ],
    ids=["decode", "prefill", "mixed", "speculative-decode"],
)
def test_flashinfer_deterministic_mode_replays_tied_scores(
    query_lengths, kv_lengths, padded_rows, padded_requests, decode_only, decode_tokens, monkeypatch
):
    """In deterministic mode, with batch invariance off, the layer's entry point selects keys
    deterministically and replays bit-exactly, eager and as a CUDA graph.

    The indexer keys take four distinct values, so most rows' top-k cutoff splits a class of
    equal scores. The prefill score buffer is split into windows.
    """
    from megatron.core.tuning import policy as tuning_policy

    device = _require_flashinfer_dsa()
    monkeypatch.setattr(tuning_policy, "_deterministic_override", True)
    seeded()
    bound = 6144
    # About 100 score rows per window, so prefill windows split requests.
    monkeypatch.setattr(dsa_gqa_flashinfer, "SCORE_BUFFER_BYTES", 100 * bound * 4)
    plan = _plan(
        device,
        query_lengths,
        kv_lengths,
        padded_rows,
        padded_requests,
        decode_only,
        bound,
        decode_tokens=decode_tokens,
    )
    num_pages = padded_requests * (bound // PAGE)
    keys = torch.randn(num_pages, PAGE, 1, HEAD_DIM, device=device, dtype=torch.bfloat16)
    values = torch.randn_like(keys)
    distinct = torch.randn(4, INDEX_DIM, device=device, dtype=torch.bfloat16)
    index_keys = distinct[torch.randint(0, 4, (num_pages, PAGE), device=device)]
    query = torch.randn(padded_rows, 1, HEADS, HEAD_DIM, device=device, dtype=torch.bfloat16)
    index_query = torch.randn(padded_rows, 1, 1, INDEX_DIM, device=device, dtype=torch.bfloat16)
    context = SimpleNamespace(
        num_speculative_tokens=0,
        batch_invariant_mode=False,
        dsa_metadata=SimpleNamespace(plan=lambda: plan),
    )

    def attend():
        return dsa_gqa_flashinfer.dynamic_sparse_attention(
            query=query,
            key_cache=keys,
            value_cache=values,
            index_query=index_query,
            index_key_cache=index_keys,
            inference_context=context,
            index_topk=TOPK,
            softmax_scale=HEAD_DIM**-0.5,
        )

    eager, _ = assert_replays_bit_exact(
        attend, (), replays=5, backward=False, contention=True, what="FlashInfer DSA eager"
    )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        attend()  # Compile outside capture, as engine warmup does.
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = attend()

    def replay():
        graph.replay()
        return captured

    graphed, _ = assert_replays_bit_exact(
        replay, (), replays=5, backward=False, what="FlashInfer DSA graph"
    )
    assert torch.equal(graphed["out"], eager["out"])


def test_flashinfer_batch_invariant_decode_row_is_bitwise_identical_across_batches():
    """With batch_invariant=True a decode row's output does not depend on the batch around it:
    the same request decoded alone, among 399 others (more rows than the padding minimum), and
    beside a prefill gives the same bits (trtllm-gen would otherwise split its keys over a
    batch-dependent number of CTAs)."""
    device = torch.device("cuda", torch.cuda.current_device())
    _require_flashinfer_dsa(device)
    seeded()
    bound, requests = 4096, 400
    assert requests > dsa_gqa_flashinfer._invariant_core_rows(device)
    max_pages = bound // PAGE
    num_pages = requests * max_pages
    keys = torch.randn(num_pages, PAGE, 1, HEAD_DIM, device=device, dtype=torch.bfloat16)
    values = torch.randn_like(keys)
    index_keys = torch.randn(num_pages, PAGE, INDEX_DIM, device=device, dtype=torch.bfloat16)
    table = torch.randperm(num_pages, device=device, dtype=torch.int32).view(requests, -1)
    query = torch.randn(requests + 300, HEADS, HEAD_DIM, device=device, dtype=torch.bfloat16)
    index_query = torch.randn(requests + 300, INDEX_DIM, device=device, dtype=torch.bfloat16)
    lengths = [3000] + [int(n) for n in torch.randint(1, bound, (requests - 1,))]

    def decode_row(query_lengths, kv_lengths, padded_rows, decode_only):
        padded_requests = len(query_lengths)
        arrays = dsa_gqa_flashinfer.build_step_plan(
            query_lengths,
            kv_lengths,
            padded_rows=padded_rows,
            padded_requests=padded_requests,
            decode_only=decode_only,
            heads=HEADS,
        )
        sizes = dsa_gqa_flashinfer.plan_sizes(padded_rows, padded_requests, decode_only)
        page_table = torch.zeros(
            padded_requests,
            dsa_gqa_flashinfer.page_table_columns(max_pages, PAGE, bound, TOPK),
            device=device,
            dtype=torch.int32,
        )
        dsa_gqa_flashinfer.fill_page_table(table[:padded_requests], PAGE, page_table)
        plan = dsa_gqa_flashinfer.StepPlan(
            decode_rows=sizes["decode_rows"],
            num_tiles=sizes["tiles"],
            max_context=bound,
            page_table=page_table,
            group=dsa_gqa_flashinfer.union_group(HEADS),
            union_keys=bound,
            **{name: torch.from_numpy(v).to(device) for name, v in arrays.items()},
        )
        return dsa_gqa_flashinfer.flashinfer_sparse_attention(
            query=query[:padded_rows],
            key_cache=keys,
            value_cache=values,
            index_query=index_query[:padded_rows],
            index_key_cache=index_keys,
            plan=plan,
            index_topk=TOPK,
            softmax_scale=HEAD_DIM**-0.5,
            batch_invariant=True,
        )[0]

    alone = decode_row([1], lengths[:1], 1, True)
    among_many = decode_row([1] * requests, lengths, requests, True)
    beside_prefill = decode_row([1, 300], [lengths[0], 3000], 384, False)
    assert torch.equal(alone.view(torch.int16), among_many.view(torch.int16))
    assert torch.equal(alone.view(torch.int16), beside_prefill.view(torch.int16))
