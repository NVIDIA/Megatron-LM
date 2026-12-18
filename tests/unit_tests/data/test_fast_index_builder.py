# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

from unittest import mock

import numpy
import pytest

from megatron.core.datasets.blended_megatron_dataset_config import BlendedMegatronDatasetConfig
from megatron.core.datasets.gpt_dataset import _build_document_index, _build_shuffle_index
from megatron.core.datasets.utils import is_cache_builder_rank


def _ref_build_document_index(documents, num_epochs, rng, separate_final_epoch):
    if not separate_final_epoch or num_epochs == 1:
        doc_idx = numpy.mgrid[0:num_epochs, 0 : len(documents)][1]
        doc_idx[:] = documents
        doc_idx = doc_idx.reshape(-1).astype(numpy.int32)
        rng.shuffle(doc_idx)
        return doc_idx
    first = _ref_build_document_index(documents, num_epochs - 1, rng, False)
    last = _ref_build_document_index(documents, 1, rng, False)
    return numpy.concatenate((first, last))


def _ref_build_shuffle_index(num_samples, total_size, rng):
    dtype_ = numpy.uint32
    if total_size >= (numpy.iinfo(numpy.uint32).max - 1):
        dtype_ = numpy.int64
    first = numpy.arange(0, num_samples, 1, dtype=dtype_)
    rng.shuffle(first)
    if num_samples == total_size:
        return first
    last = numpy.arange(num_samples, total_size, 1, dtype=dtype_)
    rng.shuffle(last)
    return numpy.concatenate((first, last))


@pytest.mark.parametrize("seed", [0, 42, 1234, 2**31 - 1])
@pytest.mark.parametrize("num_epochs,separate_final", [(1, False), (3, False), (4, True)])
def test_fast_document_and_shuffle_index_bitwise_equal(seed, num_epochs, separate_final):
    documents = numpy.arange(100, 100 + 257, dtype=numpy.int32)

    rng_ref = numpy.random.RandomState(seed)
    rng_fast = numpy.random.RandomState(seed)

    ref_doc = _ref_build_document_index(documents, num_epochs, rng_ref, separate_final)
    fast_doc = _build_document_index(documents, num_epochs, rng_fast, separate_final)

    assert fast_doc.dtype == numpy.int32
    assert numpy.array_equal(fast_doc, ref_doc)

    # Ensure RNG state continuity into _build_shuffle_index is bit-exact
    total_samples = 500
    num_samples = 380 if separate_final else total_samples
    ref_shuf = _ref_build_shuffle_index(num_samples, total_samples, rng_ref)
    fast_shuf = _build_shuffle_index(num_samples, total_samples, rng_fast)

    assert fast_shuf.dtype == ref_shuf.dtype
    assert numpy.array_equal(fast_shuf, ref_shuf)
    # Subsequent draws from both RandomState objects must still match
    assert numpy.array_equal(rng_fast.randint(0, 10**6, size=32), rng_ref.randint(0, 10**6, size=32))


def test_node_local_cache_config_validation():
    with pytest.raises(AssertionError, match="node_local_cache"):
        BlendedMegatronDatasetConfig(
            random_seed=1234, sequence_length=16, node_local_cache=True
        ).validate()
    cfg = BlendedMegatronDatasetConfig(
        random_seed=1234,
        sequence_length=16,
        path_to_cache="/dev/shm/npy_index",
        node_local_cache=True,
    )
    cfg.validate_without_tokenizer()


def test_is_cache_builder_rank(monkeypatch):
    with mock.patch("torch.distributed.is_initialized", return_value=True), mock.patch(
        "torch.distributed.get_rank", return_value=4
    ):
        assert is_cache_builder_rank(node_local_cache=False) is False
        monkeypatch.setenv("LOCAL_RANK", "0")
        assert is_cache_builder_rank(node_local_cache=True) is True
        monkeypatch.setenv("LOCAL_RANK", "1")
        assert is_cache_builder_rank(node_local_cache=True) is False
