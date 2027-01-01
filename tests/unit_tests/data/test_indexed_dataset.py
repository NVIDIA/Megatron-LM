# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import numpy
import torch

from megatron.core.datasets.indexed_dataset import (
    IndexedDataset,
    IndexedDatasetBuilder,
    _IndexWriter,
    get_bin_path,
    get_idx_path,
)


def test_sequence_pointers():
    writer = _IndexWriter("unused", numpy.int32)
    cases = (
        ([], []),
        ([1, 2, 3], [0, 4, 12]),
        (
            numpy.array([(1 << 31) - 100, 123, 1], dtype=numpy.int32),
            [0, 8_589_934_192, 8_589_934_684],
        ),
    )

    for sequence_lengths, expected in cases:
        numpy.testing.assert_array_equal(
            writer._sequence_pointers(sequence_lengths), numpy.array(expected, dtype=numpy.int64)
        )


def test_add_index(tmp_path):
    documents = [[1, 2, 3], [4], [5, 6], [7, 8, 9, 10]]

    def build(name, docs):
        prefix = str(tmp_path / name)
        builder = IndexedDatasetBuilder(get_bin_path(prefix), dtype=numpy.int32)
        for doc in docs:
            builder.add_document(torch.tensor(doc), [len(doc)])
        builder.finalize(get_idx_path(prefix))
        return prefix

    parts = [build("part0", documents[:2]), build("part1", documents[2:])]
    merged = str(tmp_path / "merged")
    builder = IndexedDatasetBuilder(get_bin_path(merged), dtype=numpy.int32)
    for part in parts:
        builder.add_index(part)
    builder.finalize(get_idx_path(merged))

    dataset = IndexedDataset(merged)
    assert [dataset[i].tolist() for i in range(len(dataset))] == documents
    assert dataset.document_indices.tolist() == [0, 1, 2, 3, 4]
