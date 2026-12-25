# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""DSA-over-GQA dynamic-batching inference through FlashInfer's DSA kernels."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from megatron.core.inference.config import InferenceConfig
from megatron.core.inference.contexts import DynamicInferenceContext
from megatron.core.inference.contexts.attention_context.dsa_flashinfer_metadata import (
    FlashInferDSAMetadata,
)
from megatron.core.inference.contexts.attention_context.dsa_metadata import DSAMetadata
from megatron.core.inference.inference_request import DynamicInferenceRequest
from megatron.core.inference.sampling_params import SamplingParams
from megatron.core.transformer.experimental_attention_variant import dsa_gqa_flashinfer
from megatron.core.transformer.transformer_config import TransformerConfig
from tests.unit_tests.test_utilities import Utils

HIDDEN_SIZE = 1024
NUM_HEADS = 16
HEAD_DIM = 256
INDEX_DIM = 128
TOPK = 512


def _config(**overrides) -> TransformerConfig:
    kwargs = dict(
        num_layers=1,
        hidden_size=HIDDEN_SIZE,
        num_attention_heads=NUM_HEADS,
        num_query_groups=1,
        kv_channels=HEAD_DIM,
        params_dtype=torch.bfloat16,
        bf16=True,
        normalization="RMSNorm",
        add_bias_linear=False,
        attention_dropout=0.0,
        hidden_dropout=0.0,
        experimental_attention_variant="dsa",
        dsa_indexer_mode="simplified",
        dsa_kernel_backend="reference",
        dsa_indexer_n_heads=1,
        dsa_indexer_head_dim=INDEX_DIM,
        dsa_indexer_topk=TOPK,
        dsa_indexer_loss_coeff=0.1,
    )
    kwargs.update(overrides)
    return TransformerConfig(**kwargs)


def _flashinfer_supported(topk=TOPK):
    device = torch.device("cuda", torch.cuda.current_device())
    return dsa_gqa_flashinfer.HAVE_FLASHINFER_DSA and dsa_gqa_flashinfer.flashinfer_dsa_supported(
        device, topk, INDEX_DIM, 256, NUM_HEADS
    )


# FlashInfer's DSA kernels need SM100/SM103, so these tests run in the GB200 lane.
pytestmark = pytest.mark.launch_on_gb200

requires_flashinfer_dsa = pytest.mark.skipif(
    not torch.cuda.is_available() or not _flashinfer_supported(),
    reason="FlashInfer's DSA kernels are not installed or not supported on this device",
)


@pytest.fixture(scope="module", autouse=True)
def initialize_distributed():
    Utils.initialize_distributed()


def _rows_of(query_lengths, kv_lengths):
    """Each step row's request and causal key count."""
    requests, lengths = [], []
    for request, (q_len, kv_len) in enumerate(zip(query_lengths, kv_lengths)):
        requests += [request] * q_len
        lengths += list(range(kv_len - q_len + 1, kv_len + 1))
    return requests, lengths


def _reference_rows(
    query, index_query, keys, values, index_keys, table, requests, lengths, topk=TOPK
):
    """Exact float64 top-k selection of each row's causal keys, ties broken toward smaller
    positions, then attention over them."""
    page_size, head_dim = keys.size(1), keys.size(-1)
    out = torch.zeros(query.shape, dtype=torch.float32, device=query.device)
    for row, (request, length) in enumerate(zip(requests, lengths)):
        positions = torch.arange(length, device=query.device)
        pages = table[request, positions // page_size].long()
        slots = positions % page_size
        scores = index_keys[pages, slots].double() @ index_query[row].double()
        selected = scores.sort(descending=True, stable=True).indices[: min(topk, length)]
        k = keys[pages[selected], slots[selected], 0].float()
        v = values[pages[selected], slots[selected], 0].float()
        probs = (query[row].float() @ k.T * head_dim**-0.5).softmax(-1)
        out[row] = probs @ v
    return out


@requires_flashinfer_dsa
@pytest.mark.parametrize(
    "decode_only, padded_prefill, decode_tokens",
    [
        (True, None, 1),
        (False, None, 1),
        (False, 2, 1),
        pytest.param(False, "many", 1, id="many-prefills"),
        # Speculative-decoding verify steps: decode requests add 1 + 2 draft rows.
        pytest.param(True, None, 3, id="speculative-decode-only"),
        pytest.param(False, None, 3, id="speculative-mixed"),
    ],
)
def test_flashinfer_replays_in_cuda_graph(decode_only, padded_prefill, decode_tokens):
    """A captured layer, replayed for new batches of one padded size (new keys, queries, tables
    and lengths, plan buffers refilled in place), matches an exact PyTorch reference, and
    padding rows stay zero. With speculative decoding each decode request's rows take the decode
    path with their own causal key counts."""
    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(71)
    page_size, bound = 256, 9216
    d = decode_tokens
    if decode_only:
        padded_requests = 4
        padded_rows = padded_requests * d
        batches = [([d] * 3, [700, 9000, 2600]), ([d] * 4, [9000, 513, 4000, d])]
    elif d > 1:
        padded_rows, padded_requests = 640, 4
        batches = [([d, d, 300, 37], [700, 9000, 3000, 37]), ([d, 520], [8000, 9000])]
    elif padded_prefill == "many":
        # Hundreds of short prefills: their tiles hold over 65,535 rows, more than one sample
        # top-k launch takes, while the compacted per-row kernels see only the 640 rows.
        padded_prefill, bound = None, 2048
        padded_rows, padded_requests = 640, 520
        batches = [([2] * 320, [600] * 160 + [2048] * 160), ([1, 1] + [3] * 200, [900] * 202)]
    else:
        padded_rows, padded_requests = 640, 4
        batches = [([1, 1, 300, 37], [700, 9000, 3000, 37]), ([1, 520], [8000, 9000])]
    max_pages = bound // page_size
    num_pages = padded_requests * max_pages
    keys = torch.randn(num_pages, page_size, 1, HEAD_DIM, device=device, dtype=torch.bfloat16)
    values = torch.randn_like(keys)
    index_keys = torch.randn(num_pages, page_size, INDEX_DIM, device=device, dtype=torch.bfloat16)
    table = torch.zeros(padded_requests, max_pages, device=device, dtype=torch.int32)
    query = torch.zeros(padded_rows, NUM_HEADS, HEAD_DIM, device=device, dtype=torch.bfloat16)
    index_query = torch.zeros(padded_rows, INDEX_DIM, device=device, dtype=torch.bfloat16)
    sizes = dsa_gqa_flashinfer.plan_sizes(
        padded_rows, padded_requests, decode_only, padded_prefill, d
    )
    empty = dsa_gqa_flashinfer.build_step_plan(
        [1],
        [1],
        padded_rows=padded_rows,
        padded_requests=padded_requests,
        decode_only=decode_only,
        heads=NUM_HEADS,
        padded_prefill_requests=padded_prefill,
        decode_tokens=d,
    )
    buffers = {
        name: torch.zeros(len(v), device=device, dtype=torch.int32) for name, v in empty.items()
    }
    page_table = torch.zeros(
        padded_requests,
        dsa_gqa_flashinfer.page_table_columns(max_pages, page_size, bound, TOPK),
        device=device,
        dtype=torch.int32,
    )
    plan = dsa_gqa_flashinfer.StepPlan(
        decode_rows=sizes["decode_rows"],
        num_tiles=sizes["tiles"],
        max_context=bound,
        page_table=page_table,
        group=dsa_gqa_flashinfer.union_group(NUM_HEADS),
        **buffers,
    )

    def fill(query_lengths, kv_lengths):
        arrays = dsa_gqa_flashinfer.build_step_plan(
            query_lengths,
            kv_lengths,
            padded_rows=padded_rows,
            padded_requests=padded_requests,
            decode_only=decode_only,
            heads=NUM_HEADS,
            padded_prefill_requests=padded_prefill,
            decode_tokens=d,
        )
        for name, values_np in arrays.items():
            buffers[name].copy_(torch.from_numpy(values_np))
        real = sum(query_lengths)
        query.zero_()
        index_query.zero_()
        query[:real] = torch.randn(real, NUM_HEADS, HEAD_DIM, device=device, dtype=torch.bfloat16)
        index_query[:real] = torch.randn(real, INDEX_DIM, device=device, dtype=torch.bfloat16)
        keys.copy_(torch.randn_like(keys))
        index_keys.copy_(torch.randn_like(index_keys))
        table.copy_(torch.randperm(num_pages, device=device).view(padded_requests, max_pages))
        dsa_gqa_flashinfer.fill_page_table(table, page_size, page_table)
        return real

    def attend():
        return dsa_gqa_flashinfer.flashinfer_sparse_attention(
            query=query,
            key_cache=keys,
            value_cache=values,
            index_query=index_query,
            index_key_cache=index_keys,
            plan=plan,
            index_topk=TOPK,
            softmax_scale=HEAD_DIM**-0.5,
        )

    fill(*batches[0])
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        attend()  # Compile outside capture, as engine warmup does.
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        graph_output = attend()

    for query_lengths, kv_lengths in batches:
        real = fill(query_lengths, kv_lengths)
        graph.replay()
        requests, lengths = _rows_of(query_lengths, kv_lengths)
        expected = _reference_rows(
            query[:real], index_query[:real], keys, values, index_keys, table, requests, lengths
        )
        torch.testing.assert_close(graph_output[:real].float(), expected, atol=2e-2, rtol=2e-2)
        assert torch.count_nonzero(graph_output[real:]) == 0


def _poison_allocator(device):
    """Leave NaN in the caching allocator's free small and large blocks, so that output or
    scratch rows a kernel leaves unwritten read as NaN (best effort: new allocations reuse them).
    """
    torch.cuda.empty_cache()
    small = [torch.full((1 << 18,), float("nan"), device=device) for _ in range(64)]  # 1 MiB
    large = torch.full((1 << 28,), float("nan"), device=device)  # 1 GiB
    del small, large


# Padded steps: (query lengths, KV lengths, padded rows, padded requests, decode-only).
PADDING_CASES = {
    # Five padding rows and requests; a request with exactly one page and one with one key.
    "decode-step-padding": ([1, 1, 1], [700, 64, 1], 8, 8, True),
    **{
        f"decode-{p}-of-4-requests-padded": (
            [1] * (4 - p),
            [700, 9000, 65, 129][: 4 - p],
            4,
            4,
            True,
        )
        for p in range(4)
    },
    # 1, 2 or 3 of 4 requests padded in a mixed step; [1, 200, 1] holds a one-token prefill,
    # and [1] alone takes the decode path with every prefill tile empty.
    **{
        f"mixed-{p}-of-4-requests-padded": (
            [1, 200, 1, 5][: 4 - p],
            [700, 3000, 500, 77][: 4 - p],
            384,
            4,
            False,
        )
        for p in range(4)
    },
    "decode-short-request-in-large-graph": ([1], [65], 64, 64, True),
    "mixed-short-request-in-large-graph": ([1, 3], [300, 3], 1024, 16, False),
    # 129 rows end in a one-row tile; 2001 keys end in a partial page and a partial key tile.
    "mixed-partial-last-tile-and-page": ([1, 129], [9000, 2001], 384, 4, False),
    # No decode request: the decode rows' lengths are all zero and their rows are prefill rows.
    "prefill-only": ([300, 37], [300, 37], 384, 4, False),
}


@requires_flashinfer_dsa
@pytest.mark.parametrize("case", list(PADDING_CASES))
def test_padding_rows_are_zero_and_unwritten_cache_is_never_read(case):
    """Padding rows come out exactly zero and live rows match the exact reference, with NaN in
    every cache slot past a request's keys, in padding requests' pages and unused page-table
    entries, in the padding rows' queries, and in the allocator's free memory."""
    query_lengths, kv_lengths, padded_rows, padded_requests, decode_only = PADDING_CASES[case]
    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(len(case))
    page_size, bound = 256, 9216
    max_pages = bound // page_size
    # Each request (padding ones too) owns max_pages blocks; the last block is the dummy block.
    num_pages = padded_requests * max_pages + 1
    dummy = num_pages - 1
    keys = torch.full(
        (num_pages, page_size, 1, HEAD_DIM), float("nan"), device=device, dtype=torch.bfloat16
    )
    values = torch.full_like(keys, float("nan"))
    index_keys = torch.full(
        (num_pages, page_size, INDEX_DIM), float("nan"), device=device, dtype=torch.bfloat16
    )
    table = torch.randperm(num_pages - 1, device=device, dtype=torch.int32)
    table = table.view(padded_requests, max_pages)
    for request, kv_len in enumerate(kv_lengths):
        used = -(-kv_len // page_size)
        table[request, used:] = dummy  # Unused entries: -1 in the block table, then dummy.
        flat = table[request, :used, None] * page_size + torch.arange(page_size, device=device)
        slots = flat.flatten()[:kv_len].long()
        keys.view(-1, 1, HEAD_DIM)[slots] = torch.randn_like(keys.view(-1, 1, HEAD_DIM)[slots])
        values.view(-1, 1, HEAD_DIM)[slots] = torch.randn_like(keys.view(-1, 1, HEAD_DIM)[slots])
        index_keys.view(-1, INDEX_DIM)[slots] = torch.randn_like(
            index_keys.view(-1, INDEX_DIM)[slots]
        )
    real = sum(query_lengths)
    query = torch.full(
        (padded_rows, NUM_HEADS, HEAD_DIM), float("nan"), device=device, dtype=torch.bfloat16
    )
    index_query = torch.full(
        (padded_rows, INDEX_DIM), float("nan"), device=device, dtype=torch.bfloat16
    )
    query[:real] = torch.randn(real, NUM_HEADS, HEAD_DIM, device=device, dtype=torch.bfloat16)
    index_query[:real] = torch.randn(real, INDEX_DIM, device=device, dtype=torch.bfloat16)
    arrays = dsa_gqa_flashinfer.build_step_plan(
        query_lengths,
        kv_lengths,
        padded_rows=padded_rows,
        padded_requests=padded_requests,
        decode_only=decode_only,
        heads=NUM_HEADS,
    )
    sizes = dsa_gqa_flashinfer.plan_sizes(padded_rows, padded_requests, decode_only)
    per = page_size // dsa_gqa_flashinfer.FI_PAGE
    # Page-table columns past the block table's read the dummy block's (NaN) first page.
    page_table = torch.full(
        (padded_requests, dsa_gqa_flashinfer.page_table_columns(max_pages, page_size, bound, TOPK)),
        dummy * per,
        device=device,
        dtype=torch.int32,
    )
    dsa_gqa_flashinfer.fill_page_table(table, page_size, page_table)
    plan = dsa_gqa_flashinfer.StepPlan(
        decode_rows=sizes["decode_rows"],
        num_tiles=sizes["tiles"],
        max_context=bound,
        page_table=page_table,
        group=dsa_gqa_flashinfer.union_group(NUM_HEADS),
        **{name: torch.from_numpy(v).to(device) for name, v in arrays.items()},
    )

    _poison_allocator(device)
    output = dsa_gqa_flashinfer.flashinfer_sparse_attention(
        query=query,
        key_cache=keys,
        value_cache=values,
        index_query=index_query,
        index_key_cache=index_keys,
        plan=plan,
        index_topk=TOPK,
        softmax_scale=HEAD_DIM**-0.5,
    )
    assert output.shape[0] == padded_rows
    assert torch.isfinite(output).all(), "NaN from an unwritten slot or padding reached the output"
    assert torch.count_nonzero(output[real:]) == 0
    requests, lengths = _rows_of(query_lengths, kv_lengths)
    expected = _reference_rows(
        query[:real], index_query[:real], keys, values, index_keys, table, requests, lengths
    )
    torch.testing.assert_close(output[:real].float(), expected, atol=2e-2, rtol=2e-2)


# Dynamic inference context and attention layer.


def _inference_config(**overrides) -> InferenceConfig:
    kwargs = dict(
        max_sequence_length=2048,
        max_requests=4,
        max_tokens=4096,
        block_size_tokens=64,
        buffer_size_gb=1,
        num_cuda_graphs=None,
        unified_memory_level=0,
    )
    kwargs.update(overrides)
    return InferenceConfig(**kwargs)


def test_speculative_decoding_needs_the_flashinfer_backend():
    """The triton backend decodes one token per request, so a context with speculative decoding
    is rejected when built; the flashinfer backend plans 1 + k rows per decode request."""
    Utils.initialize_model_parallel(1, 1)
    try:
        with pytest.raises(NotImplementedError, match="dsa_backend='flashinfer'"):
            DynamicInferenceContext(
                model_config=_config(),
                inference_config=_inference_config(block_size_tokens=256, num_speculative_tokens=2),
            )
        if _flashinfer_supported():
            context = DynamicInferenceContext(
                model_config=_config(),
                inference_config=_inference_config(
                    dsa_backend="flashinfer", block_size_tokens=256, num_speculative_tokens=2
                ),
            )
            assert context.dsa_metadata.decode_tokens == 3
    finally:
        Utils.destroy_model_parallel()


@requires_flashinfer_dsa
def test_mtp_forwards_stage_their_dsa_plan():
    """MTP draft and graphed-commit forwards stage a decode-path plan on the GPU (one row per
    request, then num_speculative_tokens causal rows per request), and their index keys go to
    the MTP draft plane."""
    Utils.initialize_model_parallel(1, 1)
    try:
        context = DynamicInferenceContext(
            model_config=_config(mtp_num_layers=1, mtp_use_repeated_layer=True),
            inference_config=_inference_config(
                dsa_backend="flashinfer", block_size_tokens=256, num_speculative_tokens=2
            ),
        )
        assert context.enable_mtp_kv_cache
        assert context.dsa_memory_buffer.size(0) == context.num_attention_layers == 2
        padded = 4
        context.mtp_metadata.begin_decode_for_capture(padded, graphed=False)
        context._mtp_setup_decode_step()
        plan = context.dsa_metadata.plan()
        assert plan.decode_rows == padded and plan.num_tiles == 0
        assert plan.decode_lengths.tolist() == [1] * padded
        assert plan.decode_requests.tolist() == list(range(padded))

        # The draft forward's index keys land on the MTP plane only.
        context.dsa_memory_buffer.zero_()
        key = torch.randn(padded, INDEX_DIM, device="cuda", dtype=torch.bfloat16)
        context.append_dsa_key_cache(1, key)
        main_plane, mtp_plane = context.layer_map[0], context.mtp_kv_layer_slot
        assert torch.count_nonzero(context.dsa_memory_buffer[mtp_plane]) > 0
        assert torch.count_nonzero(context.dsa_memory_buffer[main_plane]) == 0
        assert context.dsa_key_cache(1)[0].data_ptr() == (
            context.dsa_memory_buffer[mtp_plane].data_ptr()
        )
        context.mtp_metadata.end_forward()
        assert context.dsa_key_cache(1)[0].data_ptr() == (
            context.dsa_memory_buffer[main_plane].data_ptr()
        )

        context._mtp_setup_commit_graphed(padded, padded)
        plan = context.dsa_metadata.plan()
        kv = context.gpu_view.mha_kv_seq_lengths[:padded].tolist()
        assert plan.decode_rows == padded * 2
        assert plan.decode_requests.tolist() == [r for r in range(padded) for _ in range(2)]
        assert plan.decode_lengths.tolist() == [
            max(0, length - 2 + 1 + j) for length in kv for j in range(2)
        ]
        context.mtp_metadata.end_forward()
    finally:
        Utils.destroy_model_parallel()


@requires_flashinfer_dsa
@pytest.mark.parametrize("real_requests", [3, 1], ids=["3-of-4-requests", "1-of-4-requests"])
def test_flashinfer_gpu_staged_decode_rows(real_requests):
    """A plan staged on the GPU (MTP draft and graphed-commit forwards) attends like the exact
    reference, and snapshot/restore puts the previous plan back. Its page table has no negative
    page: unused (-1) blocks of live requests and every block of a padding request map to the
    dummy block's pages, which are NaN here and never read."""
    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(5)
    page_size, bound, max_requests = 256, 4096, 4
    max_pages = bound // page_size
    num_pages = max_requests * max_pages + 1
    dummy = num_pages - 1
    metadata = FlashInferDSAMetadata(
        max_requests=max_requests,
        max_tokens=64,
        max_kv_blocks=max_pages,
        block_size_tokens=page_size,
        max_sequence_length=bound,
        query_heads=NUM_HEADS,
        index_topk=TOPK,
        decode_tokens=3,
    )
    keys = torch.randn(num_pages, page_size, 1, HEAD_DIM, device=device, dtype=torch.bfloat16)
    values = torch.randn_like(keys)
    index_keys = torch.randn(num_pages, page_size, INDEX_DIM, device=device, dtype=torch.bfloat16)
    for cache in (keys, values, index_keys):
        cache[dummy] = float("nan")
    table = torch.randperm(dummy, device=device, dtype=torch.int32).view(max_requests, -1)
    main_table = table.clone()
    # A graphed commit pass: 2 rows per real request over 4 padded slots. Blocks past a request's
    # keys and every block of a padding request are -1, as the MTP metadata writes them.
    kv_lengths = [900, 4000, 2][:real_requests]
    for request, kv_len in enumerate(kv_lengths):
        table[request, -(-kv_len // page_size) :] = -1
    table[real_requests:] = -1
    requests, lengths = _rows_of([2] * real_requests, kv_lengths)
    rows, padded_rows = 2 * real_requests, 2 * max_requests
    query = torch.zeros(padded_rows, NUM_HEADS, HEAD_DIM, device=device, dtype=torch.bfloat16)
    index_query = torch.zeros(padded_rows, INDEX_DIM, device=device, dtype=torch.bfloat16)
    query[:rows] = torch.randn(rows, NUM_HEADS, HEAD_DIM, device=device, dtype=torch.bfloat16)
    index_query[:rows] = torch.randn(rows, INDEX_DIM, device=device, dtype=torch.bfloat16)

    metadata.update([1], [7], padded_tokens=4, padded_requests=4, decode_only=True)
    metadata.transfer(main_table, non_blocking=False)
    main_pages = metadata.plan().page_table.clone()
    saved = metadata.snapshot()
    metadata.stage_decode_rows(
        row_requests=torch.tensor(requests, device=device),
        row_lengths=torch.tensor(lengths, device=device, dtype=torch.int32),
        padded_rows=padded_rows,
        padded_requests=max_requests,
        block_table=table,
        dummy_block=dummy,
    )
    plan = metadata.plan()
    assert plan.decode_rows == padded_rows and plan.num_tiles == 0
    per = page_size // dsa_gqa_flashinfer.FI_PAGE
    expected_pages = torch.where(table >= 0, table, dummy).long()[:, :, None] * per
    expected_pages = (expected_pages + torch.arange(per, device=device)).flatten(1)
    pages = plan.page_table[:, : expected_pages.size(1)]
    assert int(plan.page_table.min()) >= 0
    assert torch.equal(pages.long(), expected_pages)
    assert (pages[real_requests:] // per == dummy).all()
    output = dsa_gqa_flashinfer.flashinfer_sparse_attention(
        query=query,
        key_cache=keys,
        value_cache=values,
        index_query=index_query,
        index_key_cache=index_keys,
        plan=plan,
        index_topk=TOPK,
        softmax_scale=HEAD_DIM**-0.5,
    )
    assert torch.isfinite(output).all()
    expected = _reference_rows(
        query[:rows], index_query[:rows], keys, values, index_keys, table, requests, lengths
    )
    torch.testing.assert_close(output[:rows].float(), expected, atol=2e-2, rtol=2e-2)
    assert torch.count_nonzero(output[rows:]) == 0

    metadata.restore(saved)
    plan = metadata.plan()
    assert plan.decode_rows == 4 and plan.decode_lengths.tolist() == [7, 0, 0, 0]
    assert torch.equal(plan.page_table, main_pages)


@requires_flashinfer_dsa
def test_page_table_maps_unused_blocks_to_the_dummy_block():
    """A block table with -1 for unused blocks and padding requests (the eager MTP commit pass's)
    fills a page table without negative pages when given the dummy block: live blocks keep their
    pages, -1 blocks take the dummy block's. The step's own block table needs no mapping."""
    page_size, max_pages, max_requests = 256, 4, 4
    dummy = max_requests * max_pages
    metadata = FlashInferDSAMetadata(
        max_requests=max_requests,
        max_tokens=64,
        max_kv_blocks=max_pages,
        block_size_tokens=page_size,
        max_sequence_length=max_pages * page_size,
        query_heads=NUM_HEADS,
        index_topk=TOPK,
        decode_tokens=3,
    )
    table = torch.arange(dummy, device="cuda", dtype=torch.int32).view(max_requests, max_pages)
    table[0, 2:] = -1  # Unused blocks of a live request.
    table[2:] = -1  # Padding requests.
    metadata.update([3, 2], [600, 300], padded_tokens=8, padded_requests=4, decode_only=False)
    per = page_size // dsa_gqa_flashinfer.FI_PAGE
    expected = torch.where(table >= 0, table, dummy).long()[:, :, None] * per
    expected = (expected + torch.arange(per, device="cuda")).flatten(1)

    metadata.transfer(table, non_blocking=False, dummy_block=dummy)
    pages = metadata.plan().page_table[:max_requests, : expected.size(1)]
    assert int(pages.min()) >= 0
    assert torch.equal(pages.long(), expected)

    # Without the dummy block the table's own entries are used as they are.
    full = torch.arange(dummy, device="cuda", dtype=torch.int32).view(max_requests, max_pages)
    metadata.transfer(full, non_blocking=False)
    pages = metadata.plan().page_table[:max_requests, : expected.size(1)]
    assert torch.equal(pages.long() // per, full.long().repeat_interleave(per, dim=1))


@requires_flashinfer_dsa
def test_context_builds_the_step_plan_of_its_backend():
    """The flashinfer backend pages indexer keys like the triton one, with its own step plan."""
    Utils.initialize_model_parallel(1, 1)
    try:
        triton = DynamicInferenceContext(
            model_config=_config(), inference_config=_inference_config(block_size_tokens=256)
        )
        context = DynamicInferenceContext(
            model_config=_config(), inference_config=_inference_config(dsa_backend="flashinfer")
        )
        assert isinstance(triton.dsa_metadata, DSAMetadata)
        assert isinstance(context.dsa_metadata, FlashInferDSAMetadata)
        assert context.dsa_memory_buffer.shape == (
            1,
            context.kv_block_allocator.pool_size,
            context.block_size_tokens,
            INDEX_DIM,
        )
    finally:
        Utils.destroy_model_parallel()


@requires_flashinfer_dsa
def test_context_page_table_maps_unused_and_padding_blocks_to_the_dummy_block():
    """After a step's transfer, FlashInfer's page table has no negative page: a live request's
    unused (-1) block-table entries and every padding request read the dummy block's pages, and
    live blocks keep their own."""
    Utils.initialize_model_parallel(1, 1)
    try:
        context = DynamicInferenceContext(
            model_config=_config(),
            inference_config=_inference_config(
                dsa_backend="flashinfer", block_size_tokens=256, max_requests=8
            ),
        )
        # One token, partial blocks, and exactly four full blocks; five requests pad to eight.
        for request_id, length in enumerate([1, 300, 600, 37, 1024]):
            context.add_request(
                DynamicInferenceRequest(
                    request_id=request_id,
                    prompt_tokens=torch.arange(length, device="cpu") % 100,
                    sampling_params=SamplingParams(num_tokens_to_generate=4, termination_id=-1),
                )
            )
        context.initialize_attention_state()
        context.transfer_bookkeeping_to_gpu()
        pages = context.dsa_metadata.plan().page_table
        real, padded = context.total_request_count, pages.size(0)
        assert real == 5 and padded > real
        per = context.block_size_tokens // dsa_gqa_flashinfer.FI_PAGE
        blocks = context.request_to_kv_block_ids[:real].to(pages.device).long()
        dummy = context.kv_block_allocator.dummy_block_idx
        assert int(pages.min()) >= 0
        assert bool((blocks < 0).any()), "no unused block-table entry to check"
        expected = torch.where(blocks >= 0, blocks, dummy)[:, :, None] * per
        expected = (expected + torch.arange(per, device=pages.device)).flatten(1)
        assert torch.equal(pages[:real, : expected.size(1)].long(), expected)
        dummy_pages = torch.arange(dummy * per, (dummy + 1) * per, device=pages.device)
        assert torch.isin(pages[real:, : expected.size(1)], dummy_pages).all()
    finally:
        Utils.destroy_model_parallel()


@requires_flashinfer_dsa
def test_flashinfer_mixed_step_replays_bit_exactly_when_deterministic():
    """With deterministic=True (deterministic or batch-invariant mode) a mixed decode +
    prefill step replays bit-exactly."""
    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(1234)
    page_size, bound = 256, 6144
    query_lengths, kv_lengths = [1, 1, 300, 37], [700, 6000, 3000, 37]
    padded_rows, padded_requests = 384, 4
    max_pages = bound // page_size
    num_pages = padded_requests * max_pages
    keys = torch.randn(num_pages, page_size, 1, HEAD_DIM, device=device, dtype=torch.bfloat16)
    values = torch.randn_like(keys)
    index_keys = torch.randn(num_pages, page_size, INDEX_DIM, device=device, dtype=torch.bfloat16)
    table = torch.randperm(num_pages, device=device, dtype=torch.int32).view(padded_requests, -1)
    query = torch.randn(padded_rows, NUM_HEADS, HEAD_DIM, device=device, dtype=torch.bfloat16)
    index_query = torch.randn(padded_rows, INDEX_DIM, device=device, dtype=torch.bfloat16)
    arrays = dsa_gqa_flashinfer.build_step_plan(
        query_lengths,
        kv_lengths,
        padded_rows=padded_rows,
        padded_requests=padded_requests,
        decode_only=False,
        heads=NUM_HEADS,
    )
    sizes = dsa_gqa_flashinfer.plan_sizes(padded_rows, padded_requests, False)
    page_table = torch.zeros(
        padded_requests,
        dsa_gqa_flashinfer.page_table_columns(max_pages, page_size, bound, TOPK),
        device=device,
        dtype=torch.int32,
    )
    dsa_gqa_flashinfer.fill_page_table(table, page_size, page_table)
    plan = dsa_gqa_flashinfer.StepPlan(
        decode_rows=sizes["decode_rows"],
        num_tiles=sizes["tiles"],
        max_context=bound,
        page_table=page_table,
        group=dsa_gqa_flashinfer.union_group(NUM_HEADS),
        **{name: torch.from_numpy(v).to(device) for name, v in arrays.items()},
    )

    def attend():
        return dsa_gqa_flashinfer.flashinfer_sparse_attention(
            query=query.clone(),
            key_cache=keys.clone(),
            value_cache=values.clone(),
            index_query=index_query.clone(),
            index_key_cache=index_keys.clone(),
            plan=plan,
            index_topk=TOPK,
            softmax_scale=HEAD_DIM**-0.5,
            deterministic=True,
        )

    reference = attend()
    for _ in range(5):
        assert torch.equal(attend().view(torch.int16), reference.view(torch.int16))


@pytest.mark.parametrize(
    "installed, runs", [("4.0.0b33", False), ("4.0.0b34", True), ("4.0.0", True), (None, True)]
)
def test_union_core_needs_a_recent_fa4(installed, runs, monkeypatch):
    """FA4 before 4.0.0b34 rejects the union core's mask_mod at head dim 256, so the backend
    reports it as missing (an FA4 without distribution metadata is assumed recent)."""
    import importlib.metadata

    def version(name):
        assert name == "flash-attn-4"
        if installed is None:
            raise importlib.metadata.PackageNotFoundError(name)
        return installed

    monkeypatch.setattr(importlib.metadata, "version", version)
    assert dsa_gqa_flashinfer._fa4_runs_union_core() is runs
    monkeypatch.setattr(dsa_gqa_flashinfer, "HAVE_FLASHINFER_DSA_KERNELS", True)
    monkeypatch.setattr(dsa_gqa_flashinfer, "HAVE_FA4_UNION_CORE", runs)
    if runs:
        dsa_gqa_flashinfer.require_flashinfer_dsa()
    else:
        with pytest.raises(ImportError, match="4.0.0b34"):
            dsa_gqa_flashinfer.require_flashinfer_dsa()


@pytest.mark.parametrize(
    "deterministic_algorithms, batch_invariant", [(False, False), (True, False), (False, True)]
)
def test_layer_entry_selects_deterministically_in_deterministic_mode(
    deterministic_algorithms, batch_invariant, monkeypatch
):
    """``dynamic_sparse_attention`` asks for deterministic selection when torch's deterministic
    algorithms are on, and for batch-invariant attention (which implies deterministic selection)
    in batch-invariant mode."""
    from megatron.core.tuning import policy as tuning_policy

    monkeypatch.setattr(tuning_policy, "_deterministic_override", None)
    calls = []

    def record(**kwargs):
        calls.append((kwargs["deterministic"], kwargs["batch_invariant"]))
        return kwargs["query"].new_zeros(kwargs["query"].shape[0], NUM_HEADS, HEAD_DIM)

    monkeypatch.setattr(dsa_gqa_flashinfer, "flashinfer_sparse_attention", record)
    monkeypatch.setattr(dsa_gqa_flashinfer, "flashinfer_dsa_supported", lambda *args: True)
    context = SimpleNamespace(
        num_speculative_tokens=0,
        batch_invariant_mode=batch_invariant,
        dsa_metadata=SimpleNamespace(plan=lambda: None),
    )
    previous = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(deterministic_algorithms)
    try:
        dsa_gqa_flashinfer.dynamic_sparse_attention(
            query=torch.zeros(3, 1, NUM_HEADS, HEAD_DIM),
            key_cache=torch.zeros(2, 256, 1, HEAD_DIM),
            value_cache=torch.zeros(2, 256, 1, HEAD_DIM),
            index_query=torch.zeros(3, 1, 1, INDEX_DIM),
            index_key_cache=torch.zeros(2, 256, INDEX_DIM),
            inference_context=context,
            index_topk=TOPK,
            softmax_scale=HEAD_DIM**-0.5,
        )
    finally:
        torch.use_deterministic_algorithms(previous)
    assert calls == [(deterministic_algorithms, batch_invariant)]


@requires_flashinfer_dsa
@pytest.mark.parametrize(
    "query_lengths, kv_lengths, padded_rows, decode_only",
    [
        ([1, 1, 1, 1], [700, 9000, 2600, 1], 4, True),
        ([1, 1, 300, 37], [700, 9000, 3000, 37], 384, False),
    ],
    ids=["decode", "mixed"],
)
def test_deterministic_selection_breaks_ties_toward_smaller_positions(
    query_lengths, kv_lengths, padded_rows, decode_only, monkeypatch
):
    """With deterministic=True every row attends to its exact top-k with ties at the cutoff
    broken toward smaller positions, matching the exact reference, when the indexer keys take
    four distinct values so that the cutoff splits a class of equal scores (and the prefill
    score buffer is split into windows)."""
    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(97)
    page_size, bound, padded_requests = 256, 9216, 4
    monkeypatch.setattr(dsa_gqa_flashinfer, "SCORE_BUFFER_BYTES", 100 * bound * 4)
    max_pages = bound // page_size
    num_pages = padded_requests * max_pages
    keys = torch.randn(num_pages, page_size, 1, HEAD_DIM, device=device, dtype=torch.bfloat16)
    values = torch.randn_like(keys)
    distinct = torch.randn(4, INDEX_DIM, device=device, dtype=torch.bfloat16)
    index_keys = distinct[torch.randint(0, 4, (num_pages, page_size), device=device)]
    table = torch.randperm(num_pages, device=device, dtype=torch.int32).view(padded_requests, -1)
    real = sum(query_lengths)
    query = torch.zeros(padded_rows, NUM_HEADS, HEAD_DIM, device=device, dtype=torch.bfloat16)
    index_query = torch.zeros(padded_rows, INDEX_DIM, device=device, dtype=torch.bfloat16)
    query[:real] = torch.randn(real, NUM_HEADS, HEAD_DIM, device=device, dtype=torch.bfloat16)
    index_query[:real] = torch.randn(real, INDEX_DIM, device=device, dtype=torch.bfloat16)
    arrays = dsa_gqa_flashinfer.build_step_plan(
        query_lengths,
        kv_lengths,
        padded_rows=padded_rows,
        padded_requests=padded_requests,
        decode_only=decode_only,
        heads=NUM_HEADS,
    )
    sizes = dsa_gqa_flashinfer.plan_sizes(padded_rows, padded_requests, decode_only)
    page_table = torch.zeros(
        padded_requests,
        dsa_gqa_flashinfer.page_table_columns(max_pages, page_size, bound, TOPK),
        device=device,
        dtype=torch.int32,
    )
    dsa_gqa_flashinfer.fill_page_table(table, page_size, page_table)
    plan = dsa_gqa_flashinfer.StepPlan(
        decode_rows=sizes["decode_rows"],
        num_tiles=sizes["tiles"],
        max_context=bound,
        page_table=page_table,
        group=dsa_gqa_flashinfer.union_group(NUM_HEADS),
        **{name: torch.from_numpy(v).to(device) for name, v in arrays.items()},
    )
    output = dsa_gqa_flashinfer.flashinfer_sparse_attention(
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
    requests, lengths = _rows_of(query_lengths, kv_lengths)
    expected = _reference_rows(
        query[:real], index_query[:real], keys, values, index_keys, table, requests, lengths
    )
    torch.testing.assert_close(output[:real].float(), expected, atol=2e-2, rtol=2e-2)
    assert torch.count_nonzero(output[real:]) == 0


# Review follow-ups: buffer reuse, bounded candidate memory, the union core's key limit, dtypes.


def _random_step(
    query_lengths,
    kv_lengths,
    padded_rows,
    padded_requests,
    *,
    decode_only=False,
    bound=6144,
    heads=NUM_HEADS,
    topk=TOPK,
    group=None,
    shared_pages=False,
    seed=0,
):
    """A step's plan and random caches and queries (zero padding rows). With ``shared_pages``
    every request reads the same ``bound`` keys, so many requests stay cheap."""
    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(seed)
    page_size = 256
    max_pages = bound // page_size
    num_pages = max_pages if shared_pages else padded_requests * max_pages
    keys = torch.randn(num_pages, page_size, 1, HEAD_DIM, device=device, dtype=torch.bfloat16)
    values = torch.randn_like(keys)
    index_keys = torch.randn(num_pages, page_size, INDEX_DIM, device=device, dtype=torch.bfloat16)
    if shared_pages:
        table = torch.randperm(num_pages, device=device, dtype=torch.int32)
        table = table.expand(padded_requests, -1).contiguous()
    else:
        table = torch.randperm(num_pages, device=device, dtype=torch.int32)
        table = table.view(padded_requests, -1)
    real = sum(query_lengths)
    query = torch.zeros(padded_rows, heads, HEAD_DIM, device=device, dtype=torch.bfloat16)
    index_query = torch.zeros(padded_rows, INDEX_DIM, device=device, dtype=torch.bfloat16)
    query[:real] = torch.randn(real, heads, HEAD_DIM, device=device, dtype=torch.bfloat16)
    index_query[:real] = torch.randn(real, INDEX_DIM, device=device, dtype=torch.bfloat16)
    group = dsa_gqa_flashinfer.union_group(heads) if group is None else group
    arrays = dsa_gqa_flashinfer.build_step_plan(
        query_lengths,
        kv_lengths,
        padded_rows=padded_rows,
        padded_requests=padded_requests,
        decode_only=decode_only,
        heads=heads,
        group=group,
    )
    sizes = dsa_gqa_flashinfer.plan_sizes(padded_rows, padded_requests, decode_only)
    page_table = torch.zeros(
        padded_requests,
        dsa_gqa_flashinfer.page_table_columns(max_pages, page_size, bound, topk),
        device=device,
        dtype=torch.int32,
    )
    dsa_gqa_flashinfer.fill_page_table(table, page_size, page_table)
    plan = dsa_gqa_flashinfer.StepPlan(
        decode_rows=sizes["decode_rows"],
        num_tiles=sizes["tiles"],
        max_context=bound,
        page_table=page_table,
        group=group,
        **{name: torch.from_numpy(v).to(device) for name, v in arrays.items()},
    )
    return SimpleNamespace(
        plan=plan,
        query=query,
        index_query=index_query,
        keys=keys,
        values=values,
        index_keys=index_keys,
        table=table,
        real=real,
        topk=topk,
        rows=_rows_of(query_lengths, kv_lengths),
    )


def _attend(step, **kwargs):
    return dsa_gqa_flashinfer.flashinfer_sparse_attention(
        query=step.query,
        key_cache=step.keys,
        value_cache=step.values,
        index_query=step.index_query,
        index_key_cache=step.index_keys,
        plan=step.plan,
        index_topk=step.topk,
        softmax_scale=HEAD_DIM**-0.5,
        **kwargs,
    )


def _assert_matches_reference(step, output):
    requests, lengths = step.rows
    real = step.real
    expected = _reference_rows(
        step.query[:real],
        step.index_query[:real],
        step.keys,
        step.values,
        step.index_keys,
        step.table,
        requests,
        lengths,
        topk=step.topk,
    )
    torch.testing.assert_close(output[:real].float(), expected, atol=2e-2, rtol=2e-2)
    assert torch.count_nonzero(output[real:]) == 0


@requires_flashinfer_dsa
def test_decode_and_prefill_share_one_set_of_persistent_buffers(monkeypatch):
    """A mixed step's decode attention uses the trtllm-gen workspace and split-KV counters looked
    up for the step (not the prefill select's counters), so the per-device buffer cache keeps a
    single entry (no second 128 MiB workspace)."""
    step = _random_step([1, 1, 300, 37], [700, 6000, 3000, 37], 384, 4)
    token_core, cores = dsa_gqa_flashinfer._token_core, []

    def recording_token_core(*args, core, **kwargs):
        cores.append(core)
        return token_core(*args, core=core, **kwargs)

    monkeypatch.setattr(dsa_gqa_flashinfer, "_token_core", recording_token_core)
    dsa_gqa_flashinfer._persistent.cache_clear()
    try:
        _assert_matches_reference(step, _attend(step))
        assert dsa_gqa_flashinfer._persistent.cache_info().currsize == 1
        workspace, counters = dsa_gqa_flashinfer._persistent(
            step.query.device.index, NUM_HEADS, 4096
        )[:2]
        assert len(cores) == 1 and cores[0][0] is workspace and cores[0][1] is counters
    finally:
        dsa_gqa_flashinfer._persistent.cache_clear()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_context_beyond_every_union_group_is_rejected_at_creation():
    """A context longer than FlashInfer's union_key_limit of every group size is rejected when
    the metadata is built, not at its first long prefill."""
    limits = {128: 524288, 64: 1048576, 32: 1179648, 16: 1310720, 8: 1310720, 4: 1441792}
    limits.update({2: 1441792, 1: 1441792})
    with pytest.raises(ValueError, match="No union-core group covers 1500000 keys"):
        FlashInferDSAMetadata(
            max_requests=4,
            max_tokens=256,
            max_kv_blocks=1_500_000 // 256 + 1,
            block_size_tokens=256,
            max_sequence_length=1_500_000,
            query_heads=1,
            index_topk=2048,
            union_key_limits=limits,
        )


requires_flashinfer_dsa_2048 = pytest.mark.skipif(
    not torch.cuda.is_available() or not _flashinfer_supported(2048),
    reason="FlashInfer's DSA kernels are not installed or not supported on this device",
)


def _million_token_metadata(heads=1, topk=2048):
    device = torch.device("cuda", torch.cuda.current_device())
    context_len = 1 << 20
    return FlashInferDSAMetadata(
        max_requests=4,
        max_tokens=2048,
        max_kv_blocks=context_len // 256,
        block_size_tokens=256,
        max_sequence_length=context_len,
        query_heads=heads,
        index_topk=topk,
        union_key_limits=dsa_gqa_flashinfer.union_key_limits(device, heads, topk),
    )


@requires_flashinfer_dsa_2048
def test_million_token_context_serves_short_and_long_prefills():
    """A context configured for 1M tokens with one local query head and top-k 2048 builds, with
    the largest union-core group whose FlashInfer union_key_limit covers 1M keys; a two-token
    prompt runs in that group over the configured key bound and matches the exact reference
    (the first prefill used to raise)."""
    metadata = _million_token_metadata()
    context_len, topk, limits = 1 << 20, 2048, metadata.union_key_limits
    metadata.update([2, 37], [2, 3000], padded_tokens=256, padded_requests=4, decode_only=False)
    group = metadata.plan().group
    assert limits[group] >= context_len and metadata.plan().max_context == context_len
    assert group < 128 or limits[128] >= context_len
    step = _random_step(
        [2, 37],
        [2, 3000],
        256,
        4,
        bound=context_len,
        heads=1,
        topk=topk,
        group=group,
        shared_pages=True,
    )
    _assert_matches_reference(step, _attend(step))


def _compiled_kernel_count():
    """FlashInfer CuTe-DSL kernels and FA4 forward kernels compiled (or loaded from a disk
    cache) by this process."""
    from flash_attn.cute.interface import _flash_attn_fwd
    from flashinfer.cute_dsl import launch

    return launch.compiled.cache_info().misses + len(_flash_attn_fwd.compile_cache.cache)


@requires_flashinfer_dsa_2048
@pytest.mark.parametrize("heads", [1, 16])
def test_eager_steps_compile_nothing_after_warm_up_and_keep_their_bits(heads):
    """After ``warm_up_union_core`` (what the context runs at creation), eager steps whose
    longest request sweeps 16K .. 1M keys (across every size at which FlashInfer's union kernel
    used to recompile when it was sized for the step's longest request) and a step with more
    than 256 union-core groups compile no new FlashInfer or FA4 kernel. A request's output is
    bitwise the same whatever longer request shares the step: the union-core group is fixed for
    the context (with one head, a step with a request past 524,288 keys used to switch from
    128-row to 64-row groups)."""
    metadata = _million_token_metadata(heads)
    context_len, topk = 1 << 20, 2048
    probe = _random_step(
        [2048], [5000], 2048, 1, bound=context_len, heads=heads, topk=topk, shared_pages=True
    )
    dsa_gqa_flashinfer.warm_up_union_core(metadata, probe.keys, probe.values, index_topk=topk)

    def eager(query_lengths, kv_lengths, padded_rows, query, index_query):
        """The step as dynamic_context plans it when eager, on ``probe``'s caches."""
        step = SimpleNamespace(**vars(probe))
        step.query, step.index_query = query, index_query
        metadata.update(
            query_lengths,
            kv_lengths,
            padded_tokens=padded_rows,
            padded_requests=len(query_lengths),
            decode_only=False,
        )
        table = step.table[:1].expand(len(query_lengths), -1).contiguous()
        metadata.transfer(table, non_blocking=False)
        step.plan = metadata.plan()
        assert (step.plan.group, step.plan.max_context) == (metadata.group, context_len)
        # Deterministic selection, so that only the union core could change a row's bits.
        return _attend(step, deterministic=True)

    def padded(*parts, rows):
        """``parts`` stacked, then zero padding rows up to ``rows``."""
        pad = parts[0].new_zeros(rows - sum(p.size(0) for p in parts), *parts[0].shape[1:])
        return torch.cat((*parts, pad))

    query, index_query = probe.query[:300], probe.index_query[:300]
    # The first step also compiles the rest of the prefill path.
    alone = eager([300], [5000], 384, padded(query, rows=384), padded(index_query, rows=384))
    alone = alone[:300].clone()
    compiled = _compiled_kernel_count()
    # More than 256 union-core groups with 16 heads (8-row groups).
    eager([2048], [5000], 2048, probe.query, probe.index_query)
    if heads == 16:
        assert metadata.plan().batch_starts.numel() - 1 > (
            dsa_gqa_flashinfer.FA4_BATCH_LOOKUP_THRESHOLD
        )
    edges = [(1 << b) + d for b in range(14, 21) for d in (-1, 0, 1) if (1 << b) + d <= context_len]
    for longest in edges:
        output = eager(
            [300, 300],
            [5000, longest],
            684,
            padded(query, query * 0.5, rows=684),
            padded(index_query, index_query, rows=684),
        )
        # Request 0's rows keep their bits next to a request of any length.
        assert torch.equal(output[:300].view(torch.int16), alone.view(torch.int16)), longest
    assert _compiled_kernel_count() == compiled


@requires_flashinfer_dsa
def test_eager_and_graphed_steps_use_the_same_union_core():
    """The context plans eager and CUDA-graphed steps with the same union-core group and key
    bound (the configured context), so a request's prefill rows do not depend on whether its
    step ran as a graph."""
    from megatron.core.transformer.enums import InferenceCudaGraphScope

    Utils.initialize_model_parallel(1, 1)
    try:
        context = DynamicInferenceContext(
            model_config=_config(
                cuda_graph_impl="local", inference_cuda_graph_scope=InferenceCudaGraphScope.block
            ),
            inference_config=_inference_config(
                dsa_backend="flashinfer",
                block_size_tokens=256,
                # A step can hold a whole prompt, as required without chunked prefill.
                max_sequence_length=8192,
                max_tokens=8192,
                num_cuda_graphs=4,
                cuda_graph_max_tokens=256,
            ),
        )
        plans = {}
        for request_id, length in enumerate([100, 3000]):  # in a graph bucket, then eager
            context.reset()
            context.add_request(
                DynamicInferenceRequest(
                    request_id=request_id,
                    prompt_tokens=torch.arange(length, device="cpu") % 100,
                    sampling_params=SamplingParams(num_tokens_to_generate=4, termination_id=-1),
                )
            )
            context.initialize_attention_state()
            plan = context.dsa_metadata.plan()
            plans[context.using_cuda_graph_this_step()] = (plan.group, plan.max_context)
        assert plans == {
            True: (context.dsa_metadata.group, 8192),
            False: (context.dsa_metadata.group, 8192),
        }
    finally:
        Utils.destroy_model_parallel()


@requires_flashinfer_dsa
@pytest.mark.parametrize("deterministic", [False, True], ids=["default", "deterministic"])
def test_score_buffers_are_float32_under_a_bfloat16_default_dtype(deterministic):
    """Score buffers and sampled thresholds are FP32 whatever torch's default dtype: a mixed step
    under a BF16 default matches the exact reference (and, when deterministic, the FP32-default
    output bit for bit)."""
    step = _random_step([1, 1, 300, 37], [700, 6000, 3000, 37], 384, 4)
    reference = _attend(step, deterministic=deterministic)
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        output = _attend(step, deterministic=deterministic)
    finally:
        torch.set_default_dtype(previous)
    _assert_matches_reference(step, output)
    if deterministic:
        assert torch.equal(output.view(torch.int16), reference.view(torch.int16))
