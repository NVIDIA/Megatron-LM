# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

from types import SimpleNamespace

import numpy

from megatron.core.datasets.bert_dataset import BERTMaskedWordPieceDataset


def test_padded_tokens_have_zero_padding_mask_and_token_types():
    vocab = {0: "[PAD]", 1: "[CLS]", 2: "[SEP]", 3: "[MASK]", 4: "a", 5: "b", 6: "c"}
    tokenizer = SimpleNamespace(cls=1, sep=2, mask=3, pad=7, inv_vocab=vocab, vocab_size=len(vocab))
    config = SimpleNamespace(
        random_seed=123,
        sequence_length=8,
        classification_head=False,
        tokenizer=tokenizer,
        masking_probability=0.0,
        masking_max_ngram=3,
        masking_use_longer_ngrams=False,
        masking_do_full_word=False,
        masking_use_geometric_distribution=False,
        masking_do_permutation=False,
    )
    dataset = object.__new__(BERTMaskedWordPieceDataset)
    dataset.config = config
    dataset._pad_token_id = tokenizer.pad
    dataset.sample_index = numpy.array([[0, 1, 5]])
    dataset.dataset = [[4, 5, 6]]
    dataset.token_lookup = sorted(vocab)

    sample = dataset[0]

    assert sample["text"].tolist() == [1, 4, 5, 6, 2, 0, 0, 0]
    assert sample["padding_mask"].tolist() == [1, 1, 1, 1, 1, 0, 0, 0]
    assert sample["types"].tolist() == [0, 0, 0, 0, 0, 0, 0, 0]
