# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import numpy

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


def test_large_slice_offsets(tmp_path, monkeypatch):
    """Slice boundaries can exceed int32 even when each sequence length fits."""
    prefix = str(tmp_path / "large")
    lengths = [7, 1 << 30, 1 << 30, 3]
    with _IndexWriter(prefix + ".idx", numpy.uint16) as writer:
        writer.write(lengths, None, [0, len(lengths)])
    (tmp_path / "large.bin").touch()
    dataset = IndexedDataset(prefix, mmap=False)

    def read(dtype, count, offset):
        # Simulate the large read without allocating a multi-gigabyte array.
        assert offset == lengths[0] * numpy.dtype(dtype).itemsize
        assert count == sum(lengths[1:])
        return numpy.broadcast_to(numpy.zeros(1, dtype=dtype), (count,))

    monkeypatch.setattr(dataset.bin_reader, "read", read)
    assert [len(sequence) for sequence in dataset[1:]] == lengths[1:]
