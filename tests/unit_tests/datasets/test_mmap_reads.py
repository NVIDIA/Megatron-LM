# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""CPU checks for mapped token ownership and index values, without CUDA setup."""

import importlib.util
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

MODULE = Path(__file__).resolve().parents[3] / 'megatron/core/datasets/mmap_reads.py'
SPEC = importlib.util.spec_from_file_location('mmap_reads', MODULE)
reads = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(reads)


class MappedReadTests(unittest.TestCase):
    def test_disabled_path_preserves_native_array(self):
        source = np.arange(10, dtype=np.int64)
        with patch.dict(os.environ, MEGATRON_GIL_FREE_MMAP_READS='0'):
            self.assertIs(reads.wrap_index(source), source)
            self.assertIs(reads.read_mapped_tokens(source), source)

    def test_mapped_tokens_copy_values_without_aliasing(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'tokens.bin'
            np.arange(100, dtype=np.int32).tofile(path)
            mapped = np.memmap(path, mode='r', dtype=np.int32)
            with patch.dict(os.environ, MEGATRON_GIL_FREE_MMAP_READS='1'):
                output = reads.read_mapped_tokens(mapped[7:29])
            np.testing.assert_array_equal(output, np.arange(7, 29, dtype=np.int32))
            self.assertFalse(np.shares_memory(output, mapped))
            output[0] = -1
            self.assertEqual(mapped[7], 7)
            self.assertEqual(output.dtype, mapped.dtype)

    def test_scalar_row_negative_and_slice_indices_match_numpy(self):
        with patch.dict(os.environ, MEGATRON_GIL_FREE_MMAP_READS='1'):
            for shape in ((12,), (4, 3)):
                original = np.arange(12, dtype=np.int64).reshape(shape)
                wrapped = reads.wrap_index(original)
                for index in (0, -1, np.int64(1), slice(1, 3)):
                    np.testing.assert_array_equal(wrapped[index], original[index])
                for index in (shape[0], -shape[0] - 1):
                    with self.assertRaises(IndexError):
                        wrapped[index]

    def test_empty_and_unsafe_arrays(self):
        output = reads.copy_without_gil(np.empty(0, dtype=np.int32))
        self.assertEqual(output.size, 0)
        for array in (np.array([object()], dtype=object), np.arange(10)[::2]):
            with self.assertRaises(AssertionError):
                reads.copy_without_gil(array)


if __name__ == '__main__':
    unittest.main()
