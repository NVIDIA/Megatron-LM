# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import numpy
import pytest

from megatron.core.datasets.indexed_dataset import IndexedDataset, _IndexWriter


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


@pytest.mark.parametrize("mmap", [True, False])
def test_get_sequence_bounds(tmp_path, mmap):
    prefix = str(tmp_path / "data")
    numpy.arange(9, dtype=numpy.int32).tofile(prefix + ".bin")
    with _IndexWriter(prefix + ".idx", numpy.int32) as writer:
        writer.write([3, 3, 3], None, [0, 1, 2, 3])
    dataset = IndexedDataset(prefix, mmap=mmap)

    numpy.testing.assert_array_equal(dataset.get(1, offset=numpy.int32(1)), [4, 5])
    numpy.testing.assert_array_equal(dataset.get(1, offset=1, length=2), [4, 5])
    assert dataset.get(1, offset=3).size == 0
    for offset, length in [(-1, 1), (4, None), (1, -1), (2, 2)]:
        with pytest.raises(ValueError, match="sequence 1"):
            dataset.get(1, offset=offset, length=length)
