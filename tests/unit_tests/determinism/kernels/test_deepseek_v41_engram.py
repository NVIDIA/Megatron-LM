# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Bit-exact replay of the DeepSeek-V4.1 Engram table lookups.

``deepseek_v41/modeling/engram.py`` reads hash-table rows with ``F.embedding`` on a single
expert-parallel rank, and with ``index_select`` on the rank that owns the rows of a sharded
table. Both backward passes add the gradients of repeated rows into the table. In fixed-size
messages a rank asks an owner for a row once, and its backward adds the gradients of all its
requests for that row in FP32 with ``index_add_``. Shapes follow the released model: 256-wide
rows, one table per (n-gram order, hash head) pair, and the lookups of 4096 tokens. The tables
are small here, so most rows repeat many times.
"""

import contextlib

import pytest
import torch

from megatron.bridge.models.deepseek.deepseek_v41.modeling import engram, ops
from tests.unit_tests.determinism.kernels.harness import (
    CONTENTION_TOKENS,
    assert_replays_bit_exact,
    seeded,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

TABLE_SIZES, DIM = (1009, 1013, 1019, 1021, 1031, 1033), 256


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


def _tables() -> tuple[engram.V41EngramEmbedding, dict[str, torch.Tensor]]:
    embedding = engram.V41EngramEmbedding(TABLE_SIZES, DIM, device=torch.device("cuda"))
    weights = {
        f"tables.{index}.weight": torch.randn(
            size, DIM, device="cuda", dtype=torch.bfloat16, requires_grad=True
        )
        for index, size in enumerate(TABLE_SIZES)
    }
    return embedding, weights


def test_engram_table_lookup_replay():
    """Looked-up rows and the table gradients, with every row read about four times."""
    seeded()
    embedding, weights = _tables()
    rows = torch.stack(
        [torch.randint(0, size, (CONTENTION_TOKENS,), device="cuda") for size in TABLE_SIZES],
        dim=-1,
    )

    with _deterministic_mode():
        _, grads = assert_replays_bit_exact(
            lambda **tables: torch.func.functional_call(embedding, tables, (rows,)),
            weights,
            grad_outputs={
                "out": torch.randn(
                    CONTENTION_TOKENS, len(TABLE_SIZES), DIM, device="cuda", dtype=torch.bfloat16
                )
            },
            contention=True,
            what="DeepSeek-V4.1 Engram table lookup",
        )
    assert set(grads) == {f"in.{name}" for name in weights}


def test_packed_engram_rows_restart_at_document_boundaries():
    """Adjacent packed documents use the same rows as two independent lookups."""
    seeded()
    tokens = torch.randint(0, 512, (2, CONTENTION_TOKENS // 2), device="cuda")
    multipliers = tokens.new_tensor([101, 103, 107, 109])
    primes = tokens.new_tensor(TABLE_SIZES).view(3, 2)
    positions = torch.arange(tokens.size(1), device="cuda").repeat(1, 2)

    def packed(ids):
        return ops.ngram_hash_rows(
            ids.flatten(0, 1).unsqueeze(0), multipliers, primes, 0, positions_in_document=positions
        )

    expected = ops.ngram_hash_rows(tokens, multipliers, primes, 0)
    assert torch.equal(packed(tokens).view_as(expected), expected)
    assert_replays_bit_exact(packed, (tokens,), backward=False, what="V4.1 packed Engram rows")


def test_engram_shard_serving_replay():
    """Rows an owning rank serves to its peers, and the gradients they send back."""
    seeded()
    embedding, weights = _tables()
    tables = torch.randint(0, len(TABLE_SIZES), (6 * CONTENTION_TOKENS,), device="cuda")
    sizes = torch.tensor(TABLE_SIZES, device="cuda")
    rows = (torch.rand(tables.shape, device="cuda") * sizes[tables]).long()
    requests = (tables << 40) | rows

    with _deterministic_mode():
        _, grads = assert_replays_bit_exact(
            lambda **tables: _serve(embedding, tables, requests),
            weights,
            grad_outputs={
                "out": torch.randn(requests.numel(), DIM, device="cuda", dtype=torch.bfloat16)
            },
            contention=True,
            what="DeepSeek-V4.1 Engram shard serving",
        )
    assert set(grads) == {f"in.{name}" for name in weights}


def test_engram_fixed_size_message_rows_replay():
    """Rows picked out of the returned blocks, each slot read by about four requests."""
    seeded()
    slots = len(TABLE_SIZES) * 1024
    returned = torch.randn(slots, DIM, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    picks = torch.randint(0, slots, (CONTENTION_TOKENS, len(TABLE_SIZES)), device="cuda")

    with _deterministic_mode():
        _, grads = assert_replays_bit_exact(
            lambda returned: engram._PickRows.apply(returned, picks),
            {"returned": returned},
            grad_outputs={
                "out": torch.randn(
                    CONTENTION_TOKENS, len(TABLE_SIZES), DIM, device="cuda", dtype=torch.bfloat16
                )
            },
            contention=True,
            what="DeepSeek-V4.1 Engram rows of fixed-size messages",
        )
    assert set(grads) == {"in.returned"}


def _serve(
    embedding: engram.V41EngramEmbedding, tables: dict[str, torch.Tensor], requests: torch.Tensor
) -> torch.Tensor:
    """``embedding.serve_rows`` reading the given weights, so they are the replayed inputs."""

    class _Served(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embedding = embedding

        def forward(self, requests: torch.Tensor) -> torch.Tensor:
            return self.embedding.serve_rows(requests)

    weights = {f"embedding.{name}": weight for name, weight in tables.items()}
    return torch.func.functional_call(_Served(), weights, (requests,))
