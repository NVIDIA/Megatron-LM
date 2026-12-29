# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

from types import SimpleNamespace

import numpy
import pytest

from megatron.core.datasets.t5_dataset import T5MaskedWordPieceDataset


@pytest.mark.parametrize(
    "use_longer_ngrams, expected_positions, expected_next_random",
    [
        (False, [3, 6, 10, 11, 12, 13, 14, 27, 28, 29, 37, 38], 363024),
        (True, [6, 7, 8, 10, 11, 12, 13, 14, 27, 28, 29, 30], 8953),
    ],
)
def test_masked_lm_predictions_random_stream(
    use_longer_ngrams, expected_positions, expected_next_random
):
    """The masked positions for a seed, and the random state left behind, must not change."""
    inv_vocab = {i: ("##piece" if i % 3 == 0 else "word") for i in range(100)}
    config = SimpleNamespace(
        tokenizer=SimpleNamespace(cls=1, sep=2, mask=3, inv_vocab=inv_vocab),
        masking_probability=0.3,
        masking_max_ngram=3,
        masking_do_full_word=True,
        masking_do_permutation=False,
        masking_use_longer_ngrams=use_longer_ngrams,
        masking_use_geometric_distribution=False,
    )
    dataset = SimpleNamespace(config=config, _get_token_mask=lambda state: config.tokenizer.mask)
    random_state = numpy.random.RandomState(1234)

    _, masked_positions, _, _, _ = T5MaskedWordPieceDataset._create_masked_lm_predictions(
        dataset, list(range(4, 44)), 40, random_state
    )

    assert masked_positions == expected_positions
    assert random_state.randint(1000000) == expected_next_random
