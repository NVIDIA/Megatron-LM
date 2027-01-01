# Copyright (c) 2024, NVIDIA CORPORATION. All rights reserved.


# Implicit imports for backwards compatibility
# Explicit imports for readability
import numpy

from megatron.core.datasets.helpers_cpp import *
from megatron.core.datasets.helpers_cpp import build_sample_idx_int32, build_sample_idx_int64

try:
    from megatron.core.datasets.helpers_cpp import build_document_idx as _build_document_idx_cpp
    from megatron.core.datasets.helpers_cpp import (
        build_shuffle_idx_int64 as _build_shuffle_idx_int64_cpp,
    )
    from megatron.core.datasets.helpers_cpp import (
        build_shuffle_idx_uint32 as _build_shuffle_idx_uint32_cpp,
    )
except ImportError:
    _build_document_idx_cpp = None
    _build_shuffle_idx_uint32_cpp = None
    _build_shuffle_idx_int64_cpp = None


def build_document_idx(
    documents: numpy.ndarray,
    num_epochs: int,
    numpy_random_state: numpy.random.RandomState,
    separate_final_epoch: bool,
) -> numpy.ndarray:
    """Build and shuffle the 1-D int32 document index using C++ MT19937 (bitwise-equal to NumPy)."""
    if _build_document_idx_cpp is not None:
        state_name, mt_key, pos, has_gauss, cached_gaussian = numpy_random_state.get_state()
        if state_name == "MT19937":
            mt_key_copy = numpy.array(mt_key, dtype=numpy.uint32, copy=True)
            doc_idx, new_pos = _build_document_idx_cpp(
                numpy.ascontiguousarray(documents, dtype=numpy.int32),
                int(num_epochs),
                bool(separate_final_epoch),
                mt_key_copy,
                int(pos),
            )
            numpy_random_state.set_state(
                (state_name, mt_key_copy, int(new_pos), has_gauss, cached_gaussian)
            )
            return doc_idx

    docs_i32 = numpy.asarray(documents, dtype=numpy.int32)
    if not separate_final_epoch or num_epochs == 1:
        document_index = numpy.tile(docs_i32, num_epochs)
        numpy_random_state.shuffle(document_index)
        return document_index
    doc_idx_first = numpy.tile(docs_i32, num_epochs - 1)
    numpy_random_state.shuffle(doc_idx_first)
    doc_idx_last = docs_i32.copy()
    numpy_random_state.shuffle(doc_idx_last)
    return numpy.concatenate((doc_idx_first, doc_idx_last))


def build_shuffle_idx(
    num_samples: int, total_size: int, numpy_random_state: numpy.random.RandomState
) -> numpy.ndarray:
    """Build and shuffle the 1-D sample shuffle index using C++ MT19937 (bitwise-equal to NumPy)."""
    use_int64 = total_size >= (numpy.iinfo(numpy.uint32).max - 1)
    cpp_fn = _build_shuffle_idx_int64_cpp if use_int64 else _build_shuffle_idx_uint32_cpp
    if cpp_fn is not None:
        state_name, mt_key, pos, has_gauss, cached_gaussian = numpy_random_state.get_state()
        if state_name == "MT19937":
            mt_key_copy = numpy.array(mt_key, dtype=numpy.uint32, copy=True)
            shuffle_idx, new_pos = cpp_fn(int(num_samples), int(total_size), mt_key_copy, int(pos))
            numpy_random_state.set_state(
                (state_name, mt_key_copy, int(new_pos), has_gauss, cached_gaussian)
            )
            return shuffle_idx

    dtype_ = numpy.int64 if use_int64 else numpy.uint32
    shuffle_idx_first = numpy.arange(start=0, stop=num_samples, step=1, dtype=dtype_)
    numpy_random_state.shuffle(shuffle_idx_first)
    if num_samples == total_size:
        return shuffle_idx_first
    shuffle_idx_last = numpy.arange(start=num_samples, stop=total_size, step=1, dtype=dtype_)
    numpy_random_state.shuffle(shuffle_idx_last)
    return numpy.concatenate((shuffle_idx_first, shuffle_idx_last))


def build_sample_idx(
    sizes: numpy.ndarray,
    document_indices: numpy.ndarray,
    sequence_length: int,
    num_epochs: int,
    tokens_per_epoch: int,
    drop_last_partial_sequence: bool = True,
    add_extra_token_to_sequence: bool = True,
):
    """Build the 2-D sample index using the properly typed templated C++ function from helpers.cpp

    Args:
        sizes (numpy.ndarray): The 1-D array of document lengths

        document_indices (numpy.ndarray): The 1-D array of document indices

        sequence_length (int): The sequence length

        num_epochs (int): The number of epochs

        tokens_per_epoch (int): The number of tokens per epoch

        drop_last_partial_sequence (bool): Whether to omit the last partial sequence in the sample
            index should it exist. Defaults to True.

        add_extra_token_to_sequence (bool): Whether to build samples with sequence length
            `sequence_length + 1`. Defaults to True.

    Returns:
        numpy.ndarray: The 2-D sample index
    """

    sample_idx_max = max(document_indices.shape[0], sizes.max())
    if sample_idx_max <= numpy.iinfo(numpy.int32).max:
        sample_idx = build_sample_idx_int32(
            sizes,
            document_indices,
            sequence_length,
            num_epochs,
            tokens_per_epoch,
            drop_last_partial_sequence,
            1 if add_extra_token_to_sequence else 0,
        )
        assert sample_idx.min() >= 0 and sample_idx.max() <= sample_idx_max
    else:
        sample_idx = build_sample_idx_int64(
            sizes,
            document_indices,
            sequence_length,
            num_epochs,
            tokens_per_epoch,
            drop_last_partial_sequence,
            1 if add_extra_token_to_sequence else 0,
        )
    return sample_idx
