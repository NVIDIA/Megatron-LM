# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Bit-exact replay of the DeepSeek-V4.1 sparse attention in plain PyTorch.

``deepseek_v41/modeling/ops.py`` gathers the key/value rows that every query attends to. Its
backward adds the gradients of all reads of a row in FP32 with ``index_add_``. Shapes follow
the released model: 512-wide rows, a sliding window of 128 positions and 4096 queries. The
selected slots point into a short table, so every row is read by many queries.
"""

import contextlib

import pytest
import torch

from megatron.bridge.models.deepseek.deepseek_v41.modeling import ops
from tests.unit_tests.determinism.kernels.harness import (
    CONTENTION_TOKENS,
    assert_replays_bit_exact,
    seeded,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

HEADS, DIM, WINDOW, SELECTED, COMPRESSED = 8, 512, 128, 32, 256


@contextlib.contextmanager
def _deterministic_mode():
    """``torch.use_deterministic_algorithms(True)`` as ``--deterministic-mode`` sets it."""
    enabled = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(enabled, warn_only=warn_only)


def test_sparse_attention_replay():
    """The attention output and the gradients of the queries and of the gathered rows."""
    seeded()
    tokens = CONTENTION_TOKENS
    query = torch.randn(1, tokens, HEADS, DIM, device="cuda", dtype=torch.bfloat16)
    kv = torch.randn(1, tokens + COMPRESSED, DIM, device="cuda", dtype=torch.bfloat16)
    sink = torch.randn(HEADS, device="cuda")
    window = ops.window_indices(tokens, WINDOW, torch.device("cuda")).unsqueeze(0)
    selected = tokens + torch.randint(0, COMPRESSED, (1, tokens, SELECTED), device="cuda")
    indices = torch.cat([window, selected], dim=-1)

    with _deterministic_mode():
        _, grads = assert_replays_bit_exact(
            lambda query, kv: ops.sparse_attention(query, kv, sink, indices, DIM**-0.5),
            {"query": query.requires_grad_(), "kv": kv.requires_grad_()},
            grad_outputs={
                "out": torch.randn(tokens, HEADS, DIM, device="cuda", dtype=torch.bfloat16).view(
                    1, tokens, HEADS, DIM
                )
            },
            contention=True,
            what="DeepSeek-V4.1 sparse attention rows",
        )
    assert set(grads) == {"in.query", "in.kv"}


def test_indexer_score_and_teacher_replay():
    """Candidate scores and compressed teacher probabilities across repeated calls."""
    pytest.importorskip("triton")
    from megatron.bridge.models.deepseek.deepseek_v41.modeling import indexer_kernels

    seeded()
    rows = 128
    query = torch.randn(rows, HEADS, DIM, dtype=torch.bfloat16, device="cuda")
    keys = torch.randn(rows, DIM, dtype=query.dtype, device="cuda")
    lse = torch.randn(rows, HEADS, device="cuda") + 50
    ids = torch.arange(rows, device="cuda").repeat(1, rows, 1)
    weights = torch.randn(1, rows, 32, dtype=query.dtype, device="cuda")
    lengths = torch.full((1, rows, 1), rows, device="cuda")
    assert_replays_bit_exact(
        lambda q, k: indexer_kernels.selected_teacher(q, k, lse, ids, DIM**-0.5),
        (query, keys),
        backward=False,
        what="V4.1 compressed teacher",
    )
    assert_replays_bit_exact(
        lambda q, k: indexer_kernels.score_blocks(q, k, weights, None, None, ids, lengths, 1),
        (query.view(1, rows, 32, 128), keys[:, :128].contiguous().unsqueeze(0)),
        backward=False,
        what="V4.1 candidate scores",
    )
