# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

import math

import numpy
import pytest

from megatron.core.datasets.utils import compile_helpers


@pytest.fixture(scope="module")
def helpers():
    compile_helpers()
    from megatron.core.datasets import helpers

    return helpers


@pytest.mark.parametrize(
    "sequence_length, num_full_samples, extra_tokens",
    [
        # 20000 * 4096 + 2 tokens: the trailing partial sample is lost when the token count
        # (above 2^24) is rounded down through a float.
        (4096, 20000, 2),
        # 44741 * 3000 + 1 tokens: rounding up through a float adds a sample past the end.
        (3000, 44741, 1),
        # Small counts are exact either way.
        (128, 10, 5),
    ],
)
def test_build_sample_idx_keeps_partial_sequence_count_exact(
    helpers, sequence_length, num_full_samples, extra_tokens
):
    """With drop_last_partial_sequence=False the sample count is the exact ceiling of the
    available tokens over the sequence length, whatever the token count."""
    add_extra_token_to_sequence = 1
    sizes = numpy.full(num_full_samples, sequence_length, dtype=numpy.int32)
    sizes[-1] += extra_tokens
    document_index = numpy.arange(num_full_samples, dtype=numpy.int32)
    num_tokens = int(sizes.sum())

    sample_index = helpers.build_sample_idx(
        sizes, document_index, sequence_length, 1, num_tokens, False, add_extra_token_to_sequence
    )

    expected = math.ceil((num_tokens - add_extra_token_to_sequence) / sequence_length)
    assert sample_index.shape[0] - 1 == expected
    # Every sample starts strictly after the previous one: no empty trailing sample.
    starts = [tuple(row) for row in sample_index.tolist()]
    assert len(set(starts)) == len(starts)
