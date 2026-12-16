# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

from types import SimpleNamespace

import numpy

from megatron.core.datasets.masked_dataset import MaskedWordPieceDataset


class _DeterministicMaskedDataset(MaskedWordPieceDataset):
    def __getitem__(self, idx):
        raise NotImplementedError

    def _get_token_mask(self, numpy_random_state):
        return None


def _masked_lm_predictions(tokens, seed):
    vocab = {i: f"token_{i}" for i in range(40)}
    dataset = object.__new__(_DeterministicMaskedDataset)
    dataset.config = SimpleNamespace(
        tokenizer=SimpleNamespace(cls=tokens[0], sep=tokens[-1], mask=3, inv_vocab=vocab),
        masking_probability=0.2,
        masking_max_ngram=3,
        masking_do_full_word=False,
        masking_do_permutation=True,
        masking_use_longer_ngrams=False,
        masking_use_geometric_distribution=False,
    )
    return dataset._create_masked_lm_predictions(
        tokens, len(tokens), numpy.random.RandomState(seed)
    )


def test_permutation_uses_the_provided_random_state():
    tokens = [1, *range(10, 20), 2]

    numpy.random.seed(0)
    first = _masked_lm_predictions(tokens, 123)

    numpy.random.seed(1)
    second = _masked_lm_predictions(tokens, 123)

    assert first == second
