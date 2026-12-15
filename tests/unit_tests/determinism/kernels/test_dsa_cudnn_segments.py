# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Forward replay and CUDA Graph coverage for BSHD zigzag indexer scoring."""

import pytest
import torch

from megatron.core.transformer.experimental_attention_variant import dsa_cudnn_kernels
from tests.unit_tests.determinism.kernels.harness import assert_replays_bit_exact


@pytest.mark.parametrize("batch_size", [1, 2])
@pytest.mark.parametrize("cp_rank", [0, 1])
def test_bshd_cp_segments_replay_and_capture(monkeypatch, batch_size, cp_rank):
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    pytest.importorskip("cudnn")
    dsa_cudnn_kernels._ensure_dsa_namespace()
    torch.manual_seed(9059)
    q = torch.randn(batch_size, 512, 32, 128, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(batch_size, 1024, 128, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(batch_size, 512, 32, device="cuda", dtype=torch.bfloat16)
    starts = torch.zeros(512, device="cuda", dtype=torch.int64)
    rows = torch.arange(1, 257, device="cuda")
    ends = torch.cat((rows + 256 * cp_rank, rows + 256 * (3 - cp_rank)))
    # Each 256-row segment has multiple chunks and a partial final chunk.
    monkeypatch.setattr(dsa_cudnn_kernels, "_indexer_score_chunk_rows", lambda *_: 192)

    def run(q, k, w):
        indices, lengths, scores = dsa_cudnn_kernels._indexer_topk_bshd(
            q,
            k,
            w,
            topk=64,
            varlen_starts=starts,
            varlen_ends=ends,
            return_scores=False,
            return_topk_scores=True,
            packed_cp_size=2,
            local_packed_cp_rank=cp_rank,
            nonpacked_cp_zigzag=True,
        )
        # Radix top-k slot order is unspecified. Compare scores aligned by key.
        indices, scores = dsa_cudnn_kernels._sort_valid_topk_indices_and_scores_by_index(
            indices, scores, lengths, k.size(1)
        )
        return indices, lengths, scores

    original_forward = dsa_cudnn_kernels._indexer_forward_bshd_bottom_right

    chunks = []

    def allocating_forward(q, k, w, *, ratio, out=None):
        chunks.append(q.size(1))
        return original_forward(q, k, w, ratio=ratio)

    with monkeypatch.context() as patch:
        patch.setattr(dsa_cudnn_kernels, "_indexer_forward_bshd_bottom_right", allocating_forward)
        allocating_result = run(q, k, w)
    assert chunks == [192, 64, 192, 64]
    reusable_result = run(q, k, w)
    for actual, reference in zip(reusable_result, allocating_result):
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)

    indices, lengths, scores = reusable_result
    torch.testing.assert_close(
        lengths.reshape(batch_size, -1), ends.clamp(max=64).expand(batch_size, -1).to(lengths.dtype)
    )
    indices = indices.reshape(batch_size, 512, 64).long()
    scores = scores.reshape_as(indices)
    valid = torch.arange(64, device="cuda") < lengths.reshape(batch_size, 512, 1)
    assert ((indices >= 0) & (indices < ends[None, :, None]))[valid].all()
    assert (indices[..., 1:] > indices[..., :-1])[valid[..., 1:]].all()

    # Check both the score formula and selection against dense FP64 scoring.
    # Allow a different key only within the score tolerance of the top-k cutoff.
    ref = torch.zeros(batch_size, 512, 1024, device="cuda", dtype=torch.float64)
    k_transposed = k.double().transpose(1, 2)
    for head in range(q.size(2)):
        dots = q[:, :, head].double() @ k_transposed
        ref += dots.relu() * w[:, :, head, None].double()
    ref.masked_fill_(torch.arange(1024, device="cuda") >= ends[:, None], -torch.inf)
    selected_ref = ref.gather(-1, indices.masked_fill(~valid, 0))
    torch.testing.assert_close(scores[valid].double(), selected_ref[valid], rtol=1e-5, atol=1e-4)
    cutoff = ref.topk(64, dim=-1).values[..., -1:]
    assert (
        (selected_ref >= cutoff - (1e-4 + 1e-5 * cutoff.abs().nan_to_num(posinf=0))) | ~valid
    ).all()

    assert_replays_bit_exact(
        run,
        (q, k, w),
        backward=False,
        replays=3,
        contention=True,
        what="cuDNN BSHD zigzag segment indexer",
    )
    # Compile/cache kernels on a side stream before capture.
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            expected = run(q, k, w)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = run(q, k, w)
    for _ in range(3):
        graph.replay()
        torch.cuda.synchronize()
        for actual, reference in zip(captured, expected):
            torch.testing.assert_close(actual, reference, rtol=0, atol=0)

    w.mul_(1.125)
    expected = run(q, k, w)
    graph.replay()
    torch.cuda.synchronize()
    for actual, reference in zip(captured, expected):
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)
