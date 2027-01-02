# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""CPU regression tests for BlendedDataset exhaustive float-weight handling."""

import numpy
import pytest
import torch

from megatron.core.datasets.blended_dataset import BlendedDataset
from megatron.core.datasets.blended_megatron_dataset_config import BlendedMegatronDatasetConfig
from megatron.core.datasets.utils import Split, compile_helpers


def _ensure_helpers():
    """Import or compile C++ dataset helpers."""
    try:
        from megatron.core.datasets import helpers
    except ImportError:
        compile_helpers()
        from megatron.core.datasets import helpers
    return helpers


@pytest.fixture
def non_distributed(monkeypatch: pytest.MonkeyPatch) -> None:
    """Simulate a non-distributed environment even under an initialized process group."""
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)


def _spy_build_exhaustive_blending_indices(monkeypatch: pytest.MonkeyPatch):
    """Wrap helpers.build_exhaustive_blending_indices to record calls."""
    helpers = _ensure_helpers()
    orig_build = helpers.build_exhaustive_blending_indices
    calls = []

    def _wrapped(*args, **kwargs):
        calls.append((args, kwargs))
        return orig_build(*args, **kwargs)

    monkeypatch.setattr(helpers, "build_exhaustive_blending_indices", _wrapped)
    return calls


class _DummyMegatronDataset(torch.utils.data.Dataset):
    """Minimal MegatronDataset-compatible stub for deterministic CPU blend tests."""

    def __init__(self, size: int, index_split: Split = Split.train) -> None:
        self._size = size
        self.index_split = index_split
        self.unique_identifiers = {"class": type(self).__name__, "size": size}

    def __len__(self) -> int:
        return self._size

    def __getitem__(self, idx: int):
        return {"sample_id": int(idx)}


def test_exhaustive_blend_with_float_weights(tmp_path, non_distributed, monkeypatch):
    """BlendedDataset(size=None) accepts whole-number float weights for exhaustive blending."""
    calls = _spy_build_exhaustive_blending_indices(monkeypatch)
    datasets = [_DummyMegatronDataset(10), _DummyMegatronDataset(10)]
    config = BlendedMegatronDatasetConfig(
        random_seed=42, sequence_length=16, path_to_cache=str(tmp_path)
    )

    blended = BlendedDataset(datasets, [2.0, 3.0], None, config)
    assert len(calls) == 1
    assert len(blended) == 5
    assert isinstance(len(blended), int)
    numpy.testing.assert_array_equal(
        numpy.unique(blended.dataset_index, return_counts=True)[0],
        numpy.array([0, 1], dtype=numpy.int16),
    )
    numpy.testing.assert_array_equal(
        numpy.unique(blended.dataset_index, return_counts=True)[1],
        numpy.array([2, 3], dtype=numpy.int64),
    )
    items = [blended[i] for i in range(len(blended))]
    assert sum(1 for item in items if item["dataset_id"] == 0) == 2
    assert sum(1 for item in items if item["dataset_id"] == 1) == 3

    # Reloading from cache with the same float weights skips rebuilding and reproduces the blend.
    reloaded = BlendedDataset(datasets, [2.0, 3.0], None, config)
    assert len(calls) == 1
    assert len(reloaded) == 5
    numpy.testing.assert_array_equal(reloaded.dataset_index, blended.dataset_index)
    numpy.testing.assert_array_equal(reloaded.dataset_sample_index, blended.dataset_sample_index)


def test_exhaustive_blend_defer_npy_index_mmap_len_returns_int(tmp_path, non_distributed):
    """BlendedDataset.__len__ under defer_npy_index_mmap returns int for float and int weights."""
    _ensure_helpers()
    datasets = [_DummyMegatronDataset(10), _DummyMegatronDataset(10)]
    defer_config = BlendedMegatronDatasetConfig(
        random_seed=42, sequence_length=16, path_to_cache=str(tmp_path), defer_npy_index_mmap=True
    )

    for weights in ([2, 3], [2.0, 3.0]):
        deferred = BlendedDataset(datasets, weights, None, defer_config)
        assert deferred.dataset_index is None
        assert deferred.dataset_sample_index is None
        assert isinstance(len(deferred), int)
        assert len(deferred) == 5


def test_exhaustive_blend_defer_npy_index_mmap_large_float_weights_exact_len(
    tmp_path, non_distributed
):
    """Deferred __len__ sums float weights as ints without float64 rounding loss."""
    _ensure_helpers()
    datasets = [_DummyMegatronDataset(1), _DummyMegatronDataset(1)]
    defer_config = BlendedMegatronDatasetConfig(
        random_seed=42, sequence_length=16, path_to_cache=str(tmp_path), defer_npy_index_mmap=True
    )

    weights = [float(2**53), 1.0]
    deferred = BlendedDataset(datasets, weights, None, defer_config)
    assert deferred.dataset_index is None
    assert deferred.dataset_sample_index is None
    assert isinstance(len(deferred), int)
    assert len(deferred) == 2**53 + 1
    assert deferred.weights == weights


def test_exhaustive_blend_defer_npy_index_mmap_matches_eager_for_float_weights(
    tmp_path, non_distributed
):
    """Deferred mmap loading matches eager exhaustive blending for float weights."""
    _ensure_helpers()
    datasets = [_DummyMegatronDataset(10), _DummyMegatronDataset(10)]
    build_config = BlendedMegatronDatasetConfig(
        random_seed=42, sequence_length=16, path_to_cache=str(tmp_path)
    )
    defer_config = BlendedMegatronDatasetConfig(
        random_seed=42, sequence_length=16, path_to_cache=str(tmp_path), defer_npy_index_mmap=True
    )

    eager = BlendedDataset(datasets, [2.0, 3.0], None, build_config)
    deferred = BlendedDataset(datasets, [2.0, 3.0], None, defer_config)
    assert len(deferred) == len(eager) == 5
    for idx in range(len(deferred)):
        assert deferred[idx] == eager[idx]
    assert deferred.dataset_index is not None
    assert deferred.dataset_sample_index is not None


def test_exhaustive_blend_rejects_non_integer_float_weights(tmp_path, non_distributed):
    """Whole-number validation still rejects fractional float weights when size is None."""
    _ensure_helpers()
    datasets = [_DummyMegatronDataset(10), _DummyMegatronDataset(10)]
    config = BlendedMegatronDatasetConfig(
        random_seed=42, sequence_length=16, path_to_cache=str(tmp_path)
    )

    with pytest.raises(AssertionError):
        BlendedDataset(datasets, [2.5, 3.5], None, config)


def test_weighted_blend_with_explicit_size_and_defer_mmap(tmp_path, non_distributed):
    """Explicit-size weighted blends work consistently with and without defer_npy_index_mmap."""
    _ensure_helpers()
    datasets = [_DummyMegatronDataset(20), _DummyMegatronDataset(20)]
    build_config = BlendedMegatronDatasetConfig(
        random_seed=42, sequence_length=16, path_to_cache=str(tmp_path)
    )
    defer_config = BlendedMegatronDatasetConfig(
        random_seed=42, sequence_length=16, path_to_cache=str(tmp_path), defer_npy_index_mmap=True
    )

    eager = BlendedDataset(datasets, [1, 3], 10, build_config)
    deferred = BlendedDataset(datasets, [1, 3], 10, defer_config)
    assert isinstance(len(deferred), int)
    assert len(eager) == len(deferred) == 10
    for idx in range(10):
        assert deferred[idx] == eager[idx]
