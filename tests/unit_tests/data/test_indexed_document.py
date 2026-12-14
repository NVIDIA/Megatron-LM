# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import numpy as np
import pytest
import torch

from megatron.core.datasets.indexed_dataset import IndexedDataset, IndexedDatasetBuilder


@pytest.mark.parametrize(
    "lengths,modes", [([1], None), ([3], None), ([-1, 3], None), ([1, 1], [1])]
)
def test_invalid_document_does_not_shift_next_document(tmp_path, lengths, modes):
    prefix = str(tmp_path / "records")
    writer = IndexedDatasetBuilder(prefix + ".bin", multimodal=True)
    with pytest.raises(ValueError):
        writer.add_document(torch.tensor([1, 2]), lengths, modes)
    writer.add_document(torch.tensor([3, 4]), [2], [7])
    writer.finalize(prefix + ".idx")
    dataset = IndexedDataset(prefix, multimodal=True)
    assert len(dataset) == 1
    tokens, mode = dataset[0]
    np.testing.assert_array_equal(tokens, [3, 4])
    assert mode == 7


def test_invalid_batched_modes_rejected_before_first_chunk(tmp_path):
    ak = pytest.importorskip("awkward")
    writer = IndexedDatasetBuilder(str(tmp_path / "records.bin"), multimodal=True)
    try:
        with pytest.raises(ValueError, match="mode"):
            writer.add_documents(ak.Array([[1], [2]]), modes=[1], chunk_size=1)
        assert writer.data_file.tell() == 0
    finally:
        writer.data_file.close()
