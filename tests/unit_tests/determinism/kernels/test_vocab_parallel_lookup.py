# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""The inference vocab-parallel embedding lookup (`vocab_parallel_lookup`): the rows the
masked `F.embedding` path of `VocabParallelEmbedding` produces, bit for bit, and bit-exact
replays."""

import pytest
import torch
import torch.nn.functional as F

from megatron.core.tensor_parallel.vocab_parallel_lookup import HAVE_TRITON, vocab_parallel_lookup
from tests.unit_tests.determinism.kernels.harness import assert_replays_bit_exact, seeded

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and HAVE_TRITON), reason="needs a GPU and Triton"
)


def _masked_embedding(ids, weight, start, end):
    # `VocabParallelEmbedding._masked_lookup` under tensor parallelism.
    mask = (ids < start) | (ids >= end)
    masked = ids.clone() - start
    masked[mask] = 0
    out = F.embedding(masked, weight)
    out[mask, :] = 0.0
    return out


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("shape", [(1, 1), (1, 48), (3, 17), (1, 4100)])
@pytest.mark.parametrize("hidden", [64, 5632, 3000])
def test_matches_masked_embedding(dtype, shape, hidden):
    seeded()
    vocab, start = 1000, 2000
    weight = torch.randn(vocab, hidden, device="cuda").to(dtype)
    weight[::7, ::5] = -0.0
    weight[3, 0] = float("nan")
    ids = torch.randint(0, 3 * vocab + start, shape, device="cuda")
    ids.view(-1)[0] = start + 3
    expected = _masked_embedding(ids, weight, start, start + vocab)
    out = vocab_parallel_lookup(ids, weight, start, start + vocab)
    assert out.shape == expected.shape and out.dtype == expected.dtype
    assert torch.equal(
        out.view(torch.int16 if dtype == torch.bfloat16 else torch.int32),
        expected.view(torch.int16 if dtype == torch.bfloat16 else torch.int32),
    )


def test_replays_bit_exact():
    seeded()
    weight = torch.randn(4096, 5632, device="cuda").to(torch.bfloat16)
    ids = torch.randint(0, 4 * 4096, (1, 2048), device="cuda")
    assert_replays_bit_exact(
        lambda ids: vocab_parallel_lookup(ids, weight, 4096, 8192),
        (ids,),
        replays=10,
        backward=False,
        contention=True,
        what="vocab_parallel_lookup",
    )
