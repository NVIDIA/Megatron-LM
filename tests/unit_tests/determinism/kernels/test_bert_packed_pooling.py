# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Bit-exact replay of BERT's packed (THD) mean pooling.

With ``return_embeddings`` and packed input, ``BertModel`` averages the interior tokens of
every sequence with an FP32 ``index_add_`` over the packed token buffer. Every token of a
sequence adds into the same output row, so on CUDA the order of the adds follows kernel
scheduling unless ``torch.use_deterministic_algorithms(True)`` selects PyTorch's
deterministic implementation, as ``--deterministic-mode`` does. The per-sequence token
counts go through a second ``index_add_`` that sums 0/1 values, which is exact in any order.
"""

from itertools import accumulate

import pytest
import torch

from megatron.core.models.bert.bert_model import BertModel
from megatron.core.packed_seq_params import PackedSeqParams
from tests.unit_tests.determinism.kernels.harness import (
    CONTENTION_TOKENS,
    assert_replays_bit_exact,
    deterministic_algorithms,
    seeded,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

HIDDEN = 1024
# Logical sequence lengths: sequences too short to have interior tokens next to ones that put
# more than a thousand adds on a single output row.
SEQUENCE_LENGTHS = (3, 2, 1, 517, 1024, 255, 64, 1200, 9, 700)
# Every sequence is padded to a multiple of ALIGNMENT, and the buffer keeps trailing padding
# after the last sequence.
ALIGNMENT = 8


def _packed_seq_params():
    """Packed metadata for SEQUENCE_LENGTHS and the buffer offset of every sequence."""
    padded_lengths = [-(-length // ALIGNMENT) * ALIGNMENT for length in SEQUENCE_LENGTHS]
    assert sum(padded_lengths) < CONTENTION_TOKENS
    cu_seqlens = torch.tensor(
        list(accumulate(SEQUENCE_LENGTHS, initial=0)), dtype=torch.int32, device="cuda"
    )
    cu_seqlens_padded = torch.tensor(
        list(accumulate(padded_lengths, initial=0)), dtype=torch.int32, device="cuda"
    )
    packed_seq_params = PackedSeqParams(
        qkv_format="thd",
        cu_seqlens_q=cu_seqlens,
        cu_seqlens_kv=cu_seqlens,
        cu_seqlens_q_padded=cu_seqlens_padded,
        cu_seqlens_kv_padded=cu_seqlens_padded,
        max_seqlen_q=max(padded_lengths),
        max_seqlen_kv=max(padded_lengths),
    )
    return packed_seq_params, cu_seqlens_padded[:-1].tolist()


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=("fp32", "bf16"))
def test_packed_mean_pooling_replay(dtype):
    """Pooled embeddings and the hidden-state gradient under deterministic algorithms."""
    seeded()
    packed_seq_params, starts = _packed_seq_params()
    hidden_states = torch.randn(
        CONTENTION_TOKENS, 1, HIDDEN, device="cuda", dtype=dtype, requires_grad=True
    )
    # The pooling reads no module state, only the static boundary helpers, so an
    # uninitialised instance stands in for a model and no process groups are needed.
    model = BertModel.__new__(BertModel)

    with deterministic_algorithms(True):
        outputs, grads = assert_replays_bit_exact(
            lambda hidden: model._packed_mean_pooled_embeddings(hidden, packed_seq_params),
            (hidden_states,),
            grad_outputs={"out": torch.randn(len(SEQUENCE_LENGTHS), HIDDEN, device="cuda")},
            contention=True,
            what=f"BERT packed mean pooling[{dtype}]",
        )

    # The replayed result is the mean over each sequence's interior tokens: the first and
    # last token, the alignment padding and the trailing padding are excluded.
    interior = torch.zeros(CONTENTION_TOKENS, dtype=torch.bool, device="cuda")
    expected = torch.zeros(len(SEQUENCE_LENGTHS), HIDDEN, device="cuda")
    for row, (start, length) in enumerate(zip(starts, SEQUENCE_LENGTHS)):
        if length > 2:
            interior[start + 1 : start + length - 1] = True
            expected[row] = (
                hidden_states.detach()[start + 1 : start + length - 1, 0].float().mean(dim=0)
            )
    torch.testing.assert_close(outputs["out"], expected, rtol=1e-4, atol=1e-5)
    # Only interior tokens receive a gradient.
    assert set(grads) == {"in[0]"}
    assert torch.equal(grads["in[0]"][:, 0].abs().sum(dim=-1) > 0, interior)
