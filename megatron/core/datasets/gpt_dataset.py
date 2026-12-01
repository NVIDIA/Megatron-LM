# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import logging
import os
import time
from dataclasses import dataclass
from math import ceil
from typing import Any, Dict, List, Optional, Tuple

import numpy
import torch

from megatron.core.datasets.blended_megatron_dataset_config import BlendedMegatronDatasetConfig
from megatron.core.datasets.indexed_dataset import IndexedDataset
from megatron.core.datasets.megatron_dataset import MegatronDataset
from megatron.core.datasets.object_storage_utils import ObjectStorageConfig, is_object_storage_path
from megatron.core.datasets.sbhd_packing import (
    PackedRows,
    fast_packer_available,
    pack_rows_fast,
    row_capacity,
)
from megatron.core.datasets.utils import Split
from megatron.core.safe_globals import safe_numpy_load
from megatron.core.tokenizers import MegatronTokenizerBase
from megatron.core.utils import log_single_rank

logger = logging.getLogger(__name__)


@dataclass
class GPTDatasetConfig(BlendedMegatronDatasetConfig):
    """Configuration object for Megatron Core GPT datasets"""

    reset_position_ids: Optional[bool] = None
    """Option to reset the position IDs in the dataset at an interval"""

    reset_attention_mask: Optional[bool] = None
    """Option to reset the attention mask from the dataset"""

    eod_mask_loss: Optional[bool] = None
    """Option to enable the EOD mask loss"""

    create_attention_mask: bool = True
    """Option to enable the attention masks generation. Can be disabled if attention kernel
       generates masks by itself.
    """

    drop_last_partial_validation_sequence: bool = True
    """Option to drop the last partial validation sequence"""

    add_extra_token_to_sequence: bool = True
    """Option to draw sequences with one extra token to ensure the sample input tokens and sample
       output tokens are both of the desired sequence length
    """

    object_storage_cache_path: Optional[str] = None
    """Path for caching indices for s3 or msc dataloading."""

    data_parallel_size: int = 1
    """Option to enable data parallelism"""

    sequence_parallel_size: int = 0
    """Option to indicate the sequence parallelism size when using TP
    Set to 0 if sequence parallel is not enabled regardless of TP size.
    """

    dynamic_context_parallel: bool = False
    """Option to enable dynamic context parallelism. When setting this to True,
    each sample should be divisible by the data parallel size * context parallel size * 2.
    If sequence parallel is enabled, it should be divisible by the
    data parallel size * context parallel size * sequence parallel size * 2.
    """

    sequences_per_dataset: Optional[Dict[str, int]] = None
    """If provided, the sequence and document counts for each dataset. 
       Check --per-dataset-sequences-path
    """

    context_parallel_size: Optional[int] = None
    """The size of the context parallel group. Needed for padding in packed sequences."""

    inter_document_masking: bool = False
    """When True, return cu_seqlens marking document boundaries within each sample so
    that attention is restricted to individual documents."""
    sft_mock_dataset_config_json: Optional[str] = None
    """JSON string (or path to a JSON file) configuring the mock SFT dataset's
    sequence-length distribution. Two modes:

      * ``{"mode": "file", "path": "/path/to/seqlens.csv"}`` -- read the
        per-sample sequence lengths from a CSV file.
      * ``{"mode": "distribution", "type": "lognormal", "min_seq_len": 1024,
        "max_seq_len": 8192, "mean_seq_len": 4096, "lognormal_sigma": 1.1}``
        -- draw lengths from a clipped lognormal distribution.

    Consumed by ``MockSFTLowLevelDataset`` in
    ``megatron/training/datasets/sft_dataset.py``, which documents the fields.
    """

    varlen_mock_dataset_config_json: Optional[str] = None
    """Mock-dataset config (same JSON schema as ``sft_mock_dataset_config_json``)
    used by the ``--use-varlen-dataset`` path; kept separate so the varlen path
    does not implicitly inherit SFT-specific knobs."""

    packed_document_padding_multiple: int = 1
    """Additional physical alignment for each packed SFT/varlen document before scheduling."""

    varlen_sbhd_validation: bool = False
    """When True, :class:`VarlenDataset.__getitem__` emits SBHD samples padded
    to ``sequence_length`` (no ``cu_seqlens`` / ``original_seq_len`` /
    ``padded_seq_len``), bypassing the packed-sequence path. Used to obtain a
    SBHD reference run that mirrors the THD path's tokenization but skips all
    packing — useful for THD numerical-correctness validation.

    NOTE: this is a debugging/verification knob, not a training feature.
    TODO: drop this field once a functional test covers THD-vs-SBHD numerical
    parity in CI."""

    sbhd_document_packing: bool = False
    """Pack whole documents into each SBHD row of ``sequence_length`` tokens instead of cutting
    windows over the concatenated document stream (``megatron/core/datasets/sbhd_packing.py``):
    a document that fits is never split across rows; a document longer than a row is cut into
    row-length windows as without packing. Rows carry a row-tail ``padding_mask`` (True on
    padding tokens) and a loss mask that excludes the labels in the padding; attention over a
    row stays plain causal (no per-document isolation). Rows are counted as samples, so the
    epochs are counted in rows. Not combinable with ``inter_document_masking``,
    ``defer_npy_index_mmap``, context parallelism or ``dynamic_context_parallel``."""

    sbhd_packing_open_rows: int = 64
    """The first-fit window of open rows of the SBHD document packer (1 = next fit)."""

    def validate(self) -> None:
        """Check a complete config: ``validate_without_tokenizer()``, then the tokenizer and what
        follows from it. Assertions only, idempotent.

        What ``__post_init__`` asserted before: a config can be constructed before its tokenizer
        exists and completed later, so run this once it is complete
        (``BlendedMegatronDatasetBuilder`` runs it before building). ``token_dtype_code`` follows
        from the tokenizer.
        """
        super().validate()

        assert (
            self.tokenizer is not None
        ), "tokenizer must be bound before the config is validated or the datasets are built."

        if self.sequences_per_dataset is not None:
            assert (
                self.token_dtype_code is not None
            ), "Tokenizer vocab size is not set, deactivate --per-dataset-sequences-path or \
            fix the tokenizer."

    def validate_without_tokenizer(self) -> None:
        """The checks that need no tokenizer: the base class's, the three masking / loss booleans,
        and the SBHD / dynamic-CP exclusion.
        ``validate()`` runs them first; a caller that checks a config before its tokenizer exists
        runs this alone."""
        super().validate_without_tokenizer()

        assert self.reset_position_ids is not None, "reset_position_ids must be defined."
        assert self.reset_attention_mask is not None, "reset_attention_mask must be defined."
        assert self.eod_mask_loss is not None, "eod_mask_loss must be defined."

        if self.packed_document_padding_multiple < 1:
            raise ValueError("packed_document_padding_multiple must be positive")

        if self.varlen_sbhd_validation:
            assert not self.dynamic_context_parallel, (
                "--varlen-sbhd-validation is incompatible with "
                "--dynamic-context-parallel (SBHD mode is not packed)."
            )

        if self.sbhd_document_packing:
            if self.sbhd_packing_open_rows < 1:
                raise ValueError(
                    f"sbhd_packing_open_rows must be >= 1, got {self.sbhd_packing_open_rows}"
                )
            for name, conflict in (
                ("inter_document_masking (per-document isolation)", self.inter_document_masking),
                (
                    "defer_npy_index_mmap (the packed length needs the packed row index)",
                    self.defer_npy_index_mmap,
                ),
                (
                    "context_parallel_size > 1 (THD only where cp > 1)",
                    (self.context_parallel_size or 1) > 1,
                ),
                ("dynamic_context_parallel", self.dynamic_context_parallel),
            ):
                if conflict:
                    raise ValueError(f"sbhd_document_packing is incompatible with {name}")

    @property
    def token_dtype_code(self) -> Optional[int]:
        """The dtype code for the token ids, 4 for int32 and 8 for uint16, from the tokenizer's
        vocabulary size; None without a tokenizer or a vocabulary size."""
        vocab_size = None if self.tokenizer is None else self.tokenizer.vocab_size
        if vocab_size is None:
            return None
        return 4 if vocab_size > numpy.iinfo(numpy.uint16).max + 1 else 8


class GPTDataset(MegatronDataset):
    """The base GPT dataset

    Args:
        indexed_dataset (IndexedDataset): The IndexedDataset around which to build the GPTDataset

        dataset_path (Optional[str]): The real path on disk to the dataset, for bookkeeping

        indexed_indices (numpy.ndarray): The set of the documents indices to expose

        num_samples (Optional[int]): The number of samples to draw from the indexed dataset. When
            None, build as many samples as correspond to one epoch.

        index_split (Split): The indexed_indices Split

        config (GPTDatasetConfig): The config
    """

    def __init__(
        self,
        indexed_dataset: IndexedDataset,
        dataset_path: Optional[str],
        indexed_indices: numpy.ndarray,
        num_samples: Optional[int],
        index_split: Split,
        config: GPTDatasetConfig,
    ) -> None:
        super().__init__(
            indexed_dataset, dataset_path, indexed_indices, num_samples, index_split, config
        )
        self.masks_and_position_ids_are_cacheable = not any(
            [
                self.config.reset_position_ids,
                self.config.reset_attention_mask,
                self.config.eod_mask_loss,
            ]
        )
        self.masks_and_position_ids_are_cached = False
        self.cached_attention_mask = None
        self.cached_loss_mask = None
        self.cached_position_ids = None

        self.document_index, self.sample_index, self.shuffle_index = (
            self._build_document_sample_shuffle_indices()
        )

    @staticmethod
    def numel_low_level_dataset(low_level_dataset: IndexedDataset) -> int:
        """Abstract method implementation

        For GPT, the underlying IndexedDataset should be split by sequence, as opposed to, say,
        BERT, which should be split by document

        Args:
            low_level_dataset (IndexedDataset): The underlying IndexedDataset

        Returns:
            int: The number of unique elements in the underlying IndexedDataset
        """
        return low_level_dataset.sequence_lengths.shape[0]

    @staticmethod
    def build_low_level_dataset(dataset_path: str, config: GPTDatasetConfig) -> IndexedDataset:
        """Abstract method implementation

        Args:
            dataset_path (str): The real path prefix to the IndexedDataset .bin and .idx files

            config (GPTDatasetConfig): The config

        Returns:
            IndexedDataset: The underlying IndexedDataset
        """
        if is_object_storage_path(dataset_path):
            assert config.object_storage_cache_path is not None
            return IndexedDataset(
                dataset_path,
                multimodal=False,
                mmap=config.mmap_bin_files,
                object_storage_config=ObjectStorageConfig(
                    path_to_idx_cache=config.object_storage_cache_path
                ),
            )
        sequences_per_dataset = None
        if config.sequences_per_dataset:
            sequences_per_dataset = config.sequences_per_dataset[dataset_path]
        return IndexedDataset(
            dataset_path,
            multimodal=False,
            mmap=config.mmap_bin_files,
            fast_cache_load=config.fast_cache_load,
            sequences_per_dataset=sequences_per_dataset,
            dtype_code=config.token_dtype_code,
        )

    def _extra_unique_identifiers(self) -> Dict[str, Any]:
        """The packing keys, only with SBHD document packing (every unpacked description and
        cache hash is unchanged)."""
        if not self.config.sbhd_document_packing:
            return {}
        return {
            "sbhd_document_packing": True,
            "sbhd_packing_open_rows": self.config.sbhd_packing_open_rows,
        }

    @property
    def packed_rows(self) -> Optional[PackedRows]:
        """The packed row index (``sbhd_document_packing``), or None."""
        return self.sample_index if self.config.sbhd_document_packing else None

    def packed_row_pieces(self, idx: int) -> List[Tuple[int, int, int]]:
        """The ``(document, offset, length)`` pieces of dataset row ``idx`` (after the
        shuffle); packing only (tests and debugging)."""
        if not self.config.sbhd_document_packing:
            raise ValueError("packed_row_pieces needs sbhd_document_packing")
        row = self.sample_index.row(int(self.shuffle_index[idx]))
        return [tuple(int(value) for value in piece) for piece in row]

    def __len__(self) -> int:
        """Abstract method implementation

        Returns:
            int: The length of the dataset
        """
        if self.config.sbhd_document_packing:
            return self.sample_index.num_rows
        if self.config.defer_npy_index_mmap:
            # NOTE(asolergi-nv): We need the number of samples of every GPTDataset to build/hit the BlendedDataset cache # pylint: disable=C0301
            # NOTE(asolergi-nv): Uses logic from megatron/core/datasets/helpers.cpp::build_sample_idx to compute the number of samples # pylint: disable=C0301
            num_tokens_per_epoch = self._get_num_tokens_per_epoch()
            num_epochs = self._get_num_epochs(num_tokens_per_epoch)

            drop_last_partial_sequence = True
            if self.index_split == Split.valid:
                drop_last_partial_sequence = self.config.drop_last_partial_validation_sequence

            if drop_last_partial_sequence:
                return (
                    num_epochs * num_tokens_per_epoch - self.config.add_extra_token_to_sequence
                ) // self.config.sequence_length
            else:
                return ceil(
                    float(
                        num_epochs * num_tokens_per_epoch - self.config.add_extra_token_to_sequence
                    )
                    / self.config.sequence_length
                )
        return self.sample_index.shape[0] - 1

    def __getitem__(self, idx: Optional[int]) -> Dict[str, torch.Tensor]:
        """Abstract method implementation

        Args:
            idx (Optional[int]): The index into the dataset

        Returns:
            Dict[str, torch.Tensor]: The sample information wrapped in a dictionary

        With ``sbhd_document_packing`` the sample is one packed row of ``content`` tokens
        followed by row-tail padding, and the dictionary also holds ``padding_mask`` (``[S]``
        bool, True at positions ``>= content``); the loss mask is also 0 from ``content - 1``
        on (the labels in the padding). The batch-padding sample (``idx`` None) is row 0 with
        a zero loss mask and row 0's padding mask (its tokens are real-looking and do enter
        routing statistics and the exit criterion; no Megatron sampler emits None).
        """
        if idx is None:
            # Batch padding sequence so the index does not matter
            text, _, document_lengths = self._query_document_sample_shuffle_indices(0)
        else:
            text, _, document_lengths = self._query_document_sample_shuffle_indices(idx)

        text = torch.from_numpy(text).long()
        if self.config.add_extra_token_to_sequence:
            tokens = text[:-1].contiguous()
            labels = text[1:].contiguous()
        else:
            tokens = text
            labels = torch.roll(text, shifts=-1, dims=0)
            labels[-1] = self._pad_token_id

        if (
            not self.masks_and_position_ids_are_cacheable
            or not self.masks_and_position_ids_are_cached
        ):
            attention_mask, loss_mask, position_ids = _get_ltor_masks_and_position_ids(
                tokens,
                self.config.tokenizer.eod,
                self.config.reset_position_ids,
                self.config.reset_attention_mask,
                self.config.eod_mask_loss,
                self.config.create_attention_mask,
            )
            if self.masks_and_position_ids_are_cacheable:
                self.cached_attention_mask = attention_mask
                # Cache a copy: loss_mask is masked in place below, so caching the
                # tensor itself would bake this sample's padding into every
                # subsequent sample served by this dataset.
                self.cached_loss_mask = loss_mask.clone()
                self.cached_position_ids = position_ids
                self.masks_and_position_ids_are_cached = True
        else:
            attention_mask = self.cached_attention_mask
            loss_mask = self.cached_loss_mask.clone()
            position_ids = self.cached_position_ids

        # For padded sequences, mask the loss
        loss_mask[labels == self._pad_token_id] = 0.0

        # For padded sequences, ensure the embedding layer can map the token ID
        tokens[tokens == self._pad_token_id] = 0
        labels[labels == self._pad_token_id] = 0

        # Batch padding sequence so we mask the loss
        if idx is None:
            loss_mask = torch.zeros_like(loss_mask)

        padding_mask = None
        if self.config.sbhd_document_packing:
            # Row-tail padding: token i is padding from the row's content on; label i is
            # text[i + 1], padding from content - 1 on (in both label conventions).
            content = int(sum(document_lengths))
            loss_mask[max(content - 1, 0) :] = 0.0
            padding_mask = torch.arange(self.config.sequence_length) >= content

        if self.config.inter_document_masking:
            # document_lengths come from _query_document_sample_shuffle_indices
            # which fetches sequence_length + add_extra_token_to_sequence tokens
            # total. The extra token is appended to the last document part (used
            # to produce the shifted labels), so subtract it before computing
            # cu_seqlens which should index into the sequence_length-sized tokens
            # tensor.
            if self.config.add_extra_token_to_sequence:
                document_lengths[-1] -= 1
                if document_lengths[-1] == 0:
                    document_lengths.pop()
            # If the sample was padded (e.g., the last validation sample),
            # fold the padding into the last document so cu_seqlens[-1]
            # equals sequence_length.
            shortfall = self.config.sequence_length - sum(document_lengths)
            if shortfall > 0:
                if document_lengths:
                    document_lengths[-1] += shortfall
                else:
                    document_lengths.append(shortfall)
            cu_seqlens = torch.tensor(numpy.cumsum([0] + document_lengths), dtype=torch.int32)

            max_seqlen = (cu_seqlens[1:] - cu_seqlens[:-1]).max()

            # Reset position IDs per document.
            position_ids = position_ids.clone()
            for i in range(1, cu_seqlens.numel()):
                start = cu_seqlens[i - 1].item()
                end = cu_seqlens[i].item()
                position_ids[start:end] = torch.arange(end - start, dtype=torch.long)

            # Pad cu_seqlens to a fixed length so that default_collate can
            # stack samples with different numbers of documents. Trailing
            # entries are filled with sequence_length; the merge helper
            # strips them later.
            padded_cu_seqlens = torch.full(
                (self.config.sequence_length + 1,), self.config.sequence_length, dtype=torch.int32
            )
            padded_cu_seqlens[: cu_seqlens.numel()] = cu_seqlens

            result = {
                "tokens": tokens,
                "labels": labels,
                "loss_mask": loss_mask,
                "position_ids": position_ids,
                "cu_seqlens": padded_cu_seqlens,
                "max_seqlen": max_seqlen,
            }
        elif self.config.create_attention_mask:
            result = {
                "tokens": tokens,
                "labels": labels,
                "attention_mask": attention_mask,
                "loss_mask": loss_mask,
                "position_ids": position_ids,
            }
        else:
            result = {
                "tokens": tokens,
                "labels": labels,
                "loss_mask": loss_mask,
                "position_ids": position_ids,
            }

        if padding_mask is not None:
            result["padding_mask"] = padding_mask

        return result

    def _query_document_sample_shuffle_indices(
        self, idx: int
    ) -> Tuple[numpy.ndarray, numpy.ndarray, list]:
        """Get the text (token ids) and document ids for a given index

        Args:
            idx (int): The index into the dataset

        Returns:
            Tuple[numpy.ndarray, numpy.ndarray, list]: The text ids, document ids,
                and per-document token counts (before any padding).
        """
        if self.shuffle_index is None:
            # NOTE(asolergi-nv): Lazy memmap the indexes
            self.shuffle_index = safe_numpy_load(
                self.path_to_shuffle_index, allow_pickle=True, mmap_mode='r'
            )
            self.sample_index = safe_numpy_load(
                self.path_to_sample_index, allow_pickle=True, mmap_mode='r'
            )
            self.document_index = safe_numpy_load(
                self.path_to_document_index, allow_pickle=True, mmap_mode='r'
            )

        # Do the shuffle mapping
        idx = self.shuffle_index[idx]

        if self.config.sbhd_document_packing:
            return self._query_packed_row(int(idx))

        # Get the beginning and end documents and offsets
        doc_index_beg, doc_index_beg_offset = self.sample_index[idx]
        doc_index_end, doc_index_end_offset = self.sample_index[idx + 1]

        document_ids = []
        sample_parts = []

        # Sample spans a single document
        if doc_index_beg == doc_index_end:
            # Add the document id
            document_ids.append(self.document_index[doc_index_beg])

            # Add the entire sample
            sample_parts.append(
                self.dataset.get(
                    self.document_index[doc_index_beg],
                    offset=int(doc_index_beg_offset),
                    length=doc_index_end_offset
                    - doc_index_beg_offset
                    + self.config.add_extra_token_to_sequence,
                )
            )

        # Sample spans multiple documents
        else:
            for i in range(doc_index_beg, doc_index_end + 1):
                # Add the document id
                document_ids.append(self.document_index[i])

                # Add the sample part
                offset = 0 if i > doc_index_beg else doc_index_beg_offset
                length = (
                    None
                    if i < doc_index_end
                    else doc_index_end_offset + self.config.add_extra_token_to_sequence
                )
                sample_parts.append(
                    self.dataset.get(self.document_index[i], offset=int(offset), length=length)
                )
        assert len(document_ids) == len(
            sample_parts
        ), f"len(document_ids) ({len(document_ids)}) != len(sample_parts) ({len(sample_parts)})"

        length = sum(map(len, sample_parts))

        document_lengths = [len(p) for p in sample_parts]

        # Pad the sample if necessary
        if length < (self.config.sequence_length + self.config.add_extra_token_to_sequence):
            sample_parts.append(
                [self._pad_token_id]
                * (self.config.sequence_length + self.config.add_extra_token_to_sequence - length)
            )

        return (
            numpy.concatenate(sample_parts, dtype=numpy.int64),
            numpy.array(document_ids, dtype=numpy.int64),
            document_lengths,
        )

    def _query_packed_row(self, row: int) -> Tuple[numpy.ndarray, numpy.ndarray, list]:
        """The text of packed row ``row`` (its pieces concatenated, then padded to the row
        capacity), its document ids and the token count of every piece."""
        pieces = self.sample_index.row(row)
        sample_parts = [
            self.dataset.get(int(document), offset=int(offset), length=int(length))
            for document, offset, length in pieces
        ]
        document_lengths = [len(part) for part in sample_parts]
        capacity = row_capacity(
            self.config.sequence_length, self.config.add_extra_token_to_sequence
        )
        content = sum(document_lengths)
        assert 0 < content <= capacity, f"packed row {row} holds {content} tokens"
        if content < capacity:
            sample_parts.append([self._pad_token_id] * (capacity - content))
        return (
            numpy.concatenate(sample_parts, dtype=numpy.int64),
            numpy.array(pieces[:, 0], dtype=numpy.int64),
            document_lengths,
        )

    def _build_document_sample_shuffle_indices(
        self,
    ) -> Tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]:
        """Build the document index, the sample index, and the shuffle index

        The document index:
            -- 1-D
            -- An ordered array of document ids

        The sample index:
            -- 2-D
            -- The document indices and offsets which mark the start of every sample

        The shuffle index:
            -- 1-D
            -- A random permutation of index range of the sample index

        Returns:
            Tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]: The document index, the sample
            index, and the shuffle index

        With ``sbhd_document_packing`` the sample index is the packed row index
        (``PackedRows``; ``_build_packed_indices``).
        """
        if self.config.sbhd_document_packing:
            return self._build_packed_indices()
        if self.config.defer_npy_index_mmap:
            # NOTE(asolergi-nv): Direct path to lazy memmap the indexes
            base = f"{self.unique_description_hash}-{type(self).__name__}-{self.index_split.name}"
            get_path_to = lambda affix: os.path.join(self.config.path_to_cache, f"{base}-{affix}")
            self.path_to_document_index = get_path_to("document_index.npy")
            self.path_to_sample_index = get_path_to("sample_index.npy")
            self.path_to_shuffle_index = get_path_to("shuffle_index.npy")
            return None, None, None

        path_to_cache = self.config.path_to_cache
        if path_to_cache is None and not self.config.mock:
            path_to_cache = os.path.join(
                self.dataset.path_prefix, "cache", f"{type(self).__name__}_indices"
            )

        if path_to_cache:
            base = f"{self.unique_description_hash}-{type(self).__name__}-{self.index_split.name}"
            get_path_to = lambda affix: os.path.join(path_to_cache, f"{base}-{affix}")
            path_to_description = get_path_to("description.txt")
            path_to_document_index = get_path_to("document_index.npy")
            path_to_sample_index = get_path_to("sample_index.npy")
            path_to_shuffle_index = get_path_to("shuffle_index.npy")
            cache_hit = (
                True
                if self.config.fast_cache_load
                else all(
                    map(
                        os.path.isfile,
                        [
                            path_to_description,
                            path_to_document_index,
                            path_to_sample_index,
                            path_to_shuffle_index,
                        ],
                    )
                )
            )
        else:
            cache_hit = False

        if not path_to_cache or (
            not cache_hit
            and (not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0)
        ):
            log_single_rank(
                logger,
                logging.INFO,
                f"Build and save the {type(self).__name__} {self.index_split.name} indices",
            )
            t_beg = time.time()

            sequence_length = self.config.sequence_length
            num_tokens_per_epoch = self._get_num_tokens_per_epoch()
            num_epochs = self._get_num_epochs(num_tokens_per_epoch)

            if num_epochs == 1:
                separate_final_epoch = False
            else:
                # Get the number of samples for the last epoch
                num_samples_sans_final_epoch = (
                    (num_epochs - 1) * num_tokens_per_epoch
                    - self.config.add_extra_token_to_sequence
                ) // sequence_length
                num_samples_from_final_epoch = self.num_samples - num_samples_sans_final_epoch
                num_samples_per_epoch = (
                    num_tokens_per_epoch - self.config.add_extra_token_to_sequence
                ) // sequence_length

                # num_samples_from_final_epoch should be non-negative
                assert num_samples_from_final_epoch >= 0

                # num_samples_from_final_epoch should not exceed max value
                assert num_samples_from_final_epoch <= num_samples_per_epoch + 1

                # Separate the final epoch if it falls below the threshold
                threshold = 0.80
                separate_final_epoch = num_samples_from_final_epoch < int(
                    threshold * num_samples_per_epoch
                )

                log_single_rank(
                    logger,
                    logging.DEBUG,
                    f"> num_samples_from_final_epoch: {num_samples_from_final_epoch}",
                )
                log_single_rank(logger, logging.DEBUG, f"> threshold: {threshold}")
                log_single_rank(
                    logger, logging.DEBUG, f"> num_samples_per_epoch: {num_samples_per_epoch}"
                )

            log_single_rank(
                logger, logging.DEBUG, f"> separate_final_epoch: {separate_final_epoch}"
            )

            numpy_random_state = numpy.random.RandomState(self.config.random_seed)

            # Build the document index
            document_index = _build_document_index(
                self.indices, num_epochs, numpy_random_state, separate_final_epoch
            )

            # Build the sample index
            from megatron.core.datasets import helpers

            if self.index_split == Split.valid:
                drop_last_partial_sequence = self.config.drop_last_partial_validation_sequence
            else:
                drop_last_partial_sequence = True

            assert document_index.dtype == numpy.int32
            assert self.dataset.sequence_lengths.dtype == numpy.int32
            if len(document_index) * 2 > len(self.dataset.sequence_lengths):
                # If "access density" of sequence_lengths is high, force load the mmap-ed array
                # into memory by making a copy.
                #
                # System performance benefits come from two aspects:
                #   1. We sequentially pre-load the whole file, most of which we expect to read
                #   2. The GIL is held when entering the c++ program, improving the speed of which
                #      improves parallelism
                sequence_lengths_for_cpp = self.dataset.sequence_lengths.copy()
            else:
                sequence_lengths_for_cpp = self.dataset.sequence_lengths
            sample_index = helpers.build_sample_idx(
                sequence_lengths_for_cpp,
                document_index,
                sequence_length,
                num_epochs,
                num_tokens_per_epoch,
                drop_last_partial_sequence,
                self.config.add_extra_token_to_sequence,
            )

            # Build the shuffle index
            if separate_final_epoch:
                shuffle_index = _build_shuffle_index(
                    num_samples_sans_final_epoch, sample_index.shape[0] - 1, numpy_random_state
                )
            else:
                shuffle_index = _build_shuffle_index(
                    sample_index.shape[0] - 1, sample_index.shape[0] - 1, numpy_random_state
                )

            if path_to_cache:
                os.makedirs(path_to_cache, exist_ok=True)
                # Write the description
                with open(path_to_description, "wt") as writer:
                    writer.write(self.unique_description)
                numpy.save(path_to_document_index, document_index, allow_pickle=True)
                numpy.save(path_to_sample_index, sample_index, allow_pickle=True)
                numpy.save(path_to_shuffle_index, shuffle_index, allow_pickle=True)
            else:
                log_single_rank(
                    logger,
                    logging.WARNING,
                    f"Unable to save {type(self).__name__} indexes because path_to_cache is None",
                )

            t_end = time.time()
            log_single_rank(logger, logging.DEBUG, f"\t> time elapsed: {t_end - t_beg:4f} seconds")

            log_single_rank(
                logger, logging.INFO, f"> total number of samples: {sample_index.shape[0] - 1}"
            )
            log_single_rank(logger, logging.INFO, f"> total number of epochs: {num_epochs}")

            return document_index, sample_index, shuffle_index

        log_single_rank(
            logger, logging.INFO, f"Load the {type(self).__name__} {self.index_split.name} indices"
        )

        log_single_rank(
            logger,
            logging.INFO,
            f"\tLoad the document index from {os.path.basename(path_to_document_index)}",
        )
        t_beg = time.time()
        document_index = safe_numpy_load(path_to_document_index, allow_pickle=True, mmap_mode="r")
        t_end = time.time()
        log_single_rank(logger, logging.DEBUG, f"\t> time elapsed: {t_end - t_beg:4f} seconds")

        log_single_rank(
            logger,
            logging.INFO,
            f"\tLoad the sample index from {os.path.basename(path_to_sample_index)}",
        )
        t_beg = time.time()
        sample_index = safe_numpy_load(path_to_sample_index, allow_pickle=True, mmap_mode="r")
        t_end = time.time()
        log_single_rank(logger, logging.DEBUG, f"\t> time elapsed: {t_end - t_beg:4f} seconds")

        log_single_rank(
            logger,
            logging.INFO,
            f"\tLoad the shuffle index from {os.path.basename(path_to_shuffle_index)}",
        )
        t_beg = time.time()
        shuffle_index = safe_numpy_load(path_to_shuffle_index, allow_pickle=True, mmap_mode="r")
        t_end = time.time()
        log_single_rank(logger, logging.DEBUG, f"\t> time elapsed: {t_end - t_beg:4f} seconds")

        log_single_rank(
            logger, logging.INFO, f"> total number of samples: {sample_index.shape[0] - 1}"
        )

        return document_index, sample_index, shuffle_index

    def _build_packed_indices(self) -> Tuple[numpy.ndarray, PackedRows, numpy.ndarray]:
        """Build (or load) the document index, the packed row index and the shuffle index of
        SBHD document packing.

        Epochs are counted in rows: each epoch is a fresh document permutation (one
        ``RandomState(random_seed)`` for the whole build) packed on its own, and epochs are
        added until their rows reach ``num_samples`` (one epoch when it is None). With more
        than one epoch, the last epoch is kept out of the global row shuffle when the rows it
        must contribute are below 80 % of its rows (the threshold of the unpacked path).
        Cached as ``document_index``, ``packed_row_offsets``, ``packed_pieces`` and
        ``shuffle_index`` (``.npy``) under the dataset's unique description, which carries the
        packing keys.

        Returns:
            Tuple[numpy.ndarray, PackedRows, numpy.ndarray]: The document index (all epochs),
            the packed rows and the shuffle index
        """
        path_to_cache = self.config.path_to_cache
        if path_to_cache is None and not self.config.mock:
            path_to_cache = os.path.join(
                self.dataset.path_prefix, "cache", f"{type(self).__name__}_indices"
            )

        paths = {}
        if path_to_cache:
            base = f"{self.unique_description_hash}-{type(self).__name__}-{self.index_split.name}"
            for name in (
                "description.txt",
                "document_index.npy",
                "packed_row_offsets.npy",
                "packed_pieces.npy",
                "shuffle_index.npy",
            ):
                paths[name] = os.path.join(path_to_cache, f"{base}-{name}")
            cache_hit = self.config.fast_cache_load or all(map(os.path.isfile, paths.values()))
        else:
            cache_hit = False

        if not path_to_cache or (
            not cache_hit
            and (not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0)
        ):
            log_single_rank(
                logger,
                logging.INFO,
                f"Build and save the {type(self).__name__} {self.index_split.name} packed "
                f"SBHD row indices",
            )
            t_beg = time.time()
            numpy_random_state = numpy.random.RandomState(self.config.random_seed)
            document_indices, parts = [], []
            num_rows = 0
            while True:
                document_index = _build_document_index(
                    self.indices, 1, numpy_random_state, separate_final_epoch=False
                )
                packed = pack_rows_fast(
                    document_index,
                    self.dataset.sequence_lengths,
                    sequence_length=self.config.sequence_length,
                    add_extra_token=self.config.add_extra_token_to_sequence,
                    open_rows=self.config.sbhd_packing_open_rows,
                )
                if packed.num_rows == 0:
                    raise ValueError(
                        f"{type(self).__name__} {self.index_split.name}: SBHD document "
                        f"packing found no tokens to pack"
                    )
                document_indices.append(document_index)
                parts.append(packed)
                num_rows += packed.num_rows
                if self.num_samples is None or num_rows >= self.num_samples:
                    break

            num_rows_first = num_rows
            if len(parts) > 1:
                rows_before_final = num_rows - parts[-1].num_rows
                rows_from_final = self.num_samples - rows_before_final
                # Separate the final epoch if it falls below the threshold (as unpacked).
                threshold = 0.80
                if rows_from_final < int(threshold * parts[-1].num_rows):
                    num_rows_first = rows_before_final
            packed = PackedRows.concatenate(parts, num_rows_first=num_rows_first)
            document_index = numpy.concatenate(document_indices)
            shuffle_index = _build_shuffle_index(num_rows_first, num_rows, numpy_random_state)

            if path_to_cache:
                os.makedirs(path_to_cache, exist_ok=True)
                with open(paths["description.txt"], "wt") as writer:
                    writer.write(self.unique_description)
                numpy.save(paths["document_index.npy"], document_index, allow_pickle=True)
                numpy.save(paths["packed_row_offsets.npy"], packed.row_offsets, allow_pickle=True)
                numpy.save(paths["packed_pieces.npy"], packed.pieces, allow_pickle=True)
                numpy.save(paths["shuffle_index.npy"], shuffle_index, allow_pickle=True)
            else:
                log_single_rank(
                    logger,
                    logging.WARNING,
                    f"Unable to save {type(self).__name__} indexes because path_to_cache is None",
                )

            capacity = row_capacity(
                self.config.sequence_length, self.config.add_extra_token_to_sequence
            )
            fill = float(packed.pieces[:, 2].sum()) / max(num_rows * capacity, 1)
            packer = "C++" if fast_packer_available() else "Python"
            log_single_rank(
                logger,
                logging.INFO,
                f"> packed {num_rows} rows ({num_rows_first} in the global shuffle) from "
                f"{len(parts)} epoch(s) with the {packer} packer in "
                f"{time.time() - t_beg:4f} seconds, fill {fill:.4f}",
            )
            return document_index, packed, shuffle_index

        log_single_rank(
            logger,
            logging.INFO,
            f"Load the {type(self).__name__} {self.index_split.name} packed SBHD row indices",
        )
        loaded = {
            name: safe_numpy_load(path, allow_pickle=True, mmap_mode="r")
            for name, path in paths.items()
            if name.endswith(".npy")
        }
        packed = PackedRows(
            row_offsets=loaded["packed_row_offsets.npy"],
            pieces=loaded["packed_pieces.npy"],
            num_rows_first=-1,  # not cached: only the build uses it (for the shuffle)
        )
        log_single_rank(logger, logging.INFO, f"> total number of rows: {packed.num_rows}")
        return loaded["document_index.npy"], packed, loaded["shuffle_index.npy"]

    def _get_num_tokens_per_epoch(self) -> int:
        """Calculate the number of tokens in a single epoch

        Returns:
            int: The number of tokens in a single epoch
        """
        return int(numpy.sum(self.dataset.sequence_lengths[self.indices]))

    def _get_num_epochs(self, num_tokens_per_epoch: int) -> int:
        """Calculate the number of epochs

        Args:
            num_tokens_per_epoch (int): The number of tokens in a single epoch

        Returns:
            int: The number of epochs
        """
        num_epochs = 1
        num_tokens = num_tokens_per_epoch
        if self.num_samples is None:
            return num_epochs
        else:
            num_tokens_requested = (
                self.num_samples * self.config.sequence_length
            ) + self.config.add_extra_token_to_sequence
            while num_tokens < num_tokens_requested:
                num_epochs += 1
                num_tokens += num_tokens_per_epoch
        return num_epochs


def _build_document_index(
    documents: numpy.ndarray,
    num_epochs: int,
    numpy_random_state: numpy.random.RandomState,
    separate_final_epoch: bool,
) -> numpy.ndarray:
    """Build an array with length = num epochs * num documents

    Args:
        documents (numpy.ndarray): the subset of exposed document indices

        num_epochs (int): The number of epochs

        numpy_random_state (numpy.random.RandomState): The NumPy random state

        separate_final_epoch (bool): Whether to exclude the last epoch from the global shuffle

    Returns:
        numpy.ndarray: The document index
    """

    if not separate_final_epoch or num_epochs == 1:
        document_index = numpy.mgrid[0:num_epochs, 0 : len(documents)][1]
        document_index[:] = documents
        document_index = document_index.reshape(-1)
        document_index = document_index.astype(numpy.int32)
        numpy_random_state.shuffle(document_index)
        return document_index

    doc_idx_first = _build_document_index(documents, num_epochs - 1, numpy_random_state, False)
    doc_idx_last = _build_document_index(documents, 1, numpy_random_state, False)
    return numpy.concatenate((doc_idx_first, doc_idx_last))


def _build_shuffle_index(
    num_samples: int, total_size: int, numpy_random_state: numpy.random.RandomState
) -> numpy.ndarray:
    """Build the range [0, size) and shuffle

    Args:
        num_samples (int): The size of the first shuffle range [0, num_samples)

        total_size (int): The size of the entire index. If larger than 'num_samples', it defines
            the second shuffle range [num_samples, total_size)

        numpy_random_state (numpy.random.RandomState): The NumPy random state

    Returns:
        numpy.ndarray: The shuffle index
    """

    dtype_ = numpy.uint32
    if total_size >= (numpy.iinfo(numpy.uint32).max - 1):
        dtype_ = numpy.int64

    shuffle_idx_first = numpy.arange(start=0, stop=num_samples, step=1, dtype=dtype_)
    numpy_random_state.shuffle(shuffle_idx_first)
    if num_samples == total_size:
        return shuffle_idx_first

    shuffle_idx_last = numpy.arange(start=num_samples, stop=total_size, step=1, dtype=dtype_)
    numpy_random_state.shuffle(shuffle_idx_last)

    return numpy.concatenate((shuffle_idx_first, shuffle_idx_last))


def _get_ltor_masks_and_position_ids(
    data: torch.Tensor,
    eod_token: int,
    reset_position_ids: bool,
    reset_attention_mask: bool,
    eod_mask_loss: bool,
    create_attention_mask: bool,
):
    """Build masks and position id for left to right model.

    Args:
        data (torch.Tensor): The data tenor that holds the tokens from the dataset

        eod_token (int): ID of the token to that is considered the EOD

        reset_position_ids (bool): Switch to reset the document position ID's

        reset_attention_mask (bool): Switch to reset the attention mask

        eod_mask_loss (bool): Switch to enable the EOD mask loss

        create_attention_mask (bool): Switch to enable the attention masks generation. Can be
            disabled if attention kernel generates masks by itself.

    Returns:
        torch.Tensor: Attention mask needed to be used for Attention

        torch.Tensor: The mask used for loss value during training

        torch.Tensor: The position ID's of the token
    """
    seq_length = data.numel()

    if create_attention_mask:
        attention_mask = torch.tril(
            torch.ones((seq_length, seq_length), device=data.device)
        ).unsqueeze(0)
    else:
        attention_mask = None

    # Loss mask.
    loss_mask = torch.ones(seq_length, dtype=torch.float, device=data.device)
    if eod_mask_loss:
        loss_mask[data == eod_token] = 0.0

    # Position ids.
    position_ids = torch.arange(seq_length, dtype=torch.long, device=data.device)
    # We need to clone as the ids will be modifed based on batch index.
    if reset_position_ids:
        position_ids = position_ids.clone()

    if reset_position_ids or reset_attention_mask:
        # Find indices where EOD token is.
        eod_index = position_ids[data == eod_token]
        # Detach indices from positions if going to modify positions.
        if reset_position_ids:
            eod_index = eod_index.clone()

        # Loop through EOD indices:
        prev_index = 0
        for j in range(eod_index.numel()):
            i = eod_index[j]
            # Mask attention loss.
            if reset_attention_mask and attention_mask is not None:
                attention_mask[0, (i + 1) :, : (i + 1)] = 0
            # Reset positions.
            if reset_position_ids:
                position_ids[(i + 1) :] -= i + 1 - prev_index
                prev_index = i + 1

    if attention_mask is not None:
        # Convert attention mask to binary:
        attention_mask = attention_mask < 0.5

    return attention_mask, loss_mask, position_ids


class MockGPTLowLevelDataset:
    """The mock GPT low level dataset

    This class is meant to generate tokenized data in the classic "Megatron-LM" GPT style. Notably,
    we add the end of document token to each element indexed in __getitem__

    Args:
        tokenizer (MegatronTokenizerBase): The tokenizer the special token information of which
        we use to augment the mock data.
    """

    seed: int = 0
    """The hard-coded random seed to use to set the NumPy RNG"""

    size: int = 100000
    """The hard-coded number of samples to generate"""

    max_sequence_length: int = 4096
    """The hard-coded max sequence length of the random generated sequences"""

    def __init__(self, tokenizer: MegatronTokenizerBase) -> None:
        self.vocab_size = tokenizer.vocab_size
        self.eod_token = tokenizer.eod
        rng = numpy.random.default_rng(seed=self.seed)
        self.sequence_lengths = rng.integers(
            low=1, high=self.max_sequence_length, size=self.size, dtype=numpy.int32
        )

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, idx: int) -> numpy.number:
        length = self.sequence_lengths[idx]
        sample = numpy.int64(
            numpy.concatenate([(numpy.arange(length - 1) + 1) % self.vocab_size, [self.eod_token]])
        )
        return sample

    def get(self, idx: int, offset: int = 0, length: Optional[int] = None) -> numpy.ndarray:
        """This function is an abstraction over __getitem__ with support for slicing

        Args:
            idx (int): The index into the dataset

            offset (int): The integer token offset in the sequence

            length (Optional[int]): The number of tokens to grab from the sequence

        Returns:
            numpy.ndarray: The sequence tokens at the index
        """
        if length is None:
            length = self.sequence_lengths[idx] - offset
        return self[idx][offset : offset + length]


class MockGPTDataset(GPTDataset):
    """The mock GPT dataset

    Args:
        dataset (MockGPTLowLevelDataset): The MockGPTLowLevelDataset around which to build
            the MockGPTDataset

        dataset_path (Optional[str]): This argument is of no consequence for the MockGPTDataset

        indices (numpy.ndarray): The set of the dataset indices to expose

        num_samples (int): The number of samples to draw from the dataset

        index_split (Split): The indices Split

        config (GPTDatasetConfig): The config
    """

    def __init__(
        self,
        dataset: MockGPTLowLevelDataset,
        dataset_path: Optional[str],
        indices: numpy.ndarray,
        num_samples: int,
        index_split: Split,
        config: GPTDatasetConfig,
    ) -> None:
        assert config.mock

        super().__init__(
            dataset,  # type: ignore[arg-type]
            dataset_path,
            indices,
            num_samples,
            index_split,
            config,
        )

    @staticmethod
    def numel_low_level_dataset(low_level_dataset: MockGPTLowLevelDataset) -> int:
        """Abstract method implementation

        Args:
            low_level_dataset (MockGPTLowLevelDataset): The underlying MockGPTLowLevelDataset

        Returns:
            int: The number of unique elements in the underlying MockGPTLowLevelDataset
        """
        return len(low_level_dataset)

    @staticmethod
    def build_low_level_dataset(  # type: ignore[override]
        dataset_path: Optional[str], config: GPTDatasetConfig
    ) -> MockGPTLowLevelDataset:
        """Abstract method implementation

        Args:
            dataset_path (Optional[str]): This argument is of no consequence for the
                MockGPTLowLevelDataset

            config (GPTDatasetConfig): The config

        Returns:
            MockGPTLowLevelDataset: The underlying MockGPTLowLevelDataset
        """
        return MockGPTLowLevelDataset(config.tokenizer)
