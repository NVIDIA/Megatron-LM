# Ported from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/c0d0e9aed1c15cbcf44d53eca6ba6c5d0dec2a0c/src/megatron/bridge/data/builders/mock_gpt_sft.py
# Source license: Apache-2.0.
# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Serializable config and runtime builder for synthetic variable-length text SFT samples.

The samples exercise global-batch packing and dynamic context parallelism without a dataset or tokenizer. Each sample
is random token IDs whose length is drawn from buckets defined by the context-parallel capacity it needs. With the
default three buckets: at most ``seq_length // 4`` tokens (fits one rank of a CP4 group), at most ``seq_length // 2``
(CP2), or up to ``seq_length`` (CP4); four buckets start at ``seq_length // 8`` for a CP8 group. Lengths are uniform
within each bucket, and only the final ``completion_fraction`` of each sample is supervised.

Lengths are drawn in blocks of ``LENGTH_BLOCK_SIZE`` samples, each with the exact bucket split and its own seed, so a
sample's length and tokens depend only on its index, not on how many samples a run requests.

With ``enable_offline_packing``, the samples are first packed offline into rows of at most
``offline_packing_specs.packed_sequence_size`` tokens, and each dataset item is one row that yields its samples, so the
global batch counts packed rows as in offline packed SFT. Rows are packed first-fit decreasing over consecutive chunks of
``OFFLINE_PACKING_CHUNK_SIZE`` samples, so they too do not depend on how many rows a run requests.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import torch

from megatron.bridge.data.base import DatasetBuildContext, SFTDatasetConfig, with_native_sft_collators
from megatron.bridge.data.packing.algorithms import first_fit_decreasing
from megatron.bridge.data.packing.config import PackedSequenceSpecs
from megatron.bridge.data.packing.global_batch import (
    build_unpacked_sequence_sample,
    fold_alignment_padding,
)

_SPLITS = ("train", "validation", "test")
LENGTH_BLOCK_SIZE = 1024
"""Samples per independently seeded block of drawn lengths."""
OFFLINE_PACKING_CHUNK_SIZE = 4 * LENGTH_BLOCK_SIZE
"""Samples packed together into offline rows; a multiple of ``LENGTH_BLOCK_SIZE``."""


@dataclass(kw_only=True)
class MockGPTSFTDatasetConfig(SFTDatasetConfig):
    """Synthetic variable-length text SFT samples for global-batch packing.

    Args:
        seq_length: Maximum training length of one sample, in tokens after the next-token shift.
        vocab_size: Token IDs are drawn from ``[1, vocab_size)``.
        length_bucket_fractions: Fractions of samples whose length needs at most CP1, CP2, CP4, ... capacity of a
            ``seq_length`` budget split over ``2 ** (n - 1)`` ranks, for ``n`` fractions: each bucket's upper bound
            is twice the previous one's, and the last one's is ``seq_length``. Three fractions give the
            ``seq_length // 4`` and ``seq_length // 2`` boundaries of a CP4 group.
        completion_fraction: Share of each sample's final tokens that is supervised.
        random_seed: Seed for lengths and token IDs; each split derives its own stream.
        enable_global_batch_packing: Must be ``True``; samples are yielded unpacked for the global-batch scheduler.
        global_batch_packing_pad_to_multiple_of: Per-sequence CP alignment, set by ``ConfigContainer.validate``.
        fold_alignment_padding: Report alignment padding as part of each sequence, as for
            :class:`~megatron.bridge.data.builders.GPTSFTDatasetConfig`.
        enable_offline_packing: Pack the samples offline into rows before training; each dataset item is one row
            and the global batch counts rows.
        offline_packing_specs: Row settings for ``enable_offline_packing``. Only ``packed_sequence_size`` (the row
            capacity, at least ``seq_length``) and ``pad_seq_to_mult`` (alignment of each sample's length when
            packing) apply.
    """

    seq_length: int
    vocab_size: int
    length_bucket_fractions: tuple[float, ...] = (0.5, 0.3, 0.2)
    completion_fraction: float = 0.2
    random_seed: int = 1234
    enable_global_batch_packing: bool = True
    global_batch_packing_pad_to_multiple_of: int = 1
    fold_alignment_padding: bool = False
    enable_offline_packing: bool = False
    offline_packing_specs: PackedSequenceSpecs | None = None

    @property
    def yields_unpacked_samples(self) -> bool:
        """Whether the built datasets yield the per-sample dicts global-batch packing consumes."""
        return self.enable_global_batch_packing

    def validate(self) -> None:
        """Validate synthetic data settings."""
        fractions = tuple(self.length_bucket_fractions)
        if not fractions or self.seq_length < 2 ** (len(fractions) - 1):
            raise ValueError(
                "seq_length must hold at least one token per rank of the largest length bucket's group."
            )
        if self.vocab_size < 2:
            raise ValueError("vocab_size must be at least 2.")
        if any(not math.isfinite(value) or value < 0 for value in fractions) or not math.isclose(
            sum(fractions), 1.0, abs_tol=1e-8
        ):
            raise ValueError("length_bucket_fractions must be non-negative values summing to 1.")
        if not 0 < self.completion_fraction <= 1:
            raise ValueError("completion_fraction must be in (0, 1].")
        if not self.enable_global_batch_packing:
            raise ValueError(
                "MockGPTSFTDatasetConfig only yields unpacked samples; keep enable_global_batch_packing."
            )
        if self.global_batch_packing_pad_to_multiple_of < 1:
            raise ValueError("global_batch_packing_pad_to_multiple_of must be at least 1.")
        if self.enable_offline_packing != (self.offline_packing_specs is not None):
            raise ValueError(
                "Set offline_packing_specs exactly when enable_offline_packing is True."
            )
        specs = self.offline_packing_specs
        if specs is not None:
            specs.validate()
            if specs.packed_sequence_size < self.seq_length:
                raise ValueError(
                    "offline_packing_specs.packed_sequence_size must be at least seq_length."
                )
            if specs.pad_cu_seqlens:
                raise ValueError(
                    "offline_packing_specs.pad_cu_seqlens is not supported with global-batch packing."
                )

    def finalize(self) -> None:
        """Validate the dataset after recipe overrides."""
        self.validate()


def length_bucket_bounds(seq_length: int, num_buckets: int = 3) -> list[tuple[int, int]]:
    """Return the inclusive length range of each bucket: CP1, CP2, CP4, ... capacity of ``seq_length``.

    The last bucket ends at ``seq_length`` and each earlier one at half the next one's end.
    """
    ends = [seq_length >> (num_buckets - 1 - bucket) for bucket in range(num_buckets)]
    return [(1 if bucket == 0 else ends[bucket - 1] + 1, end) for bucket, end in enumerate(ends)]


def length_bucket_counts(num_samples: int, fractions: Sequence[float]) -> list[int]:
    """Split ``num_samples`` over the buckets with largest remainders, so the total is exact."""
    raw = [num_samples * value for value in fractions]
    counts = [math.floor(value) for value in raw]
    for bucket in sorted(range(len(raw)), key=lambda i: (-(raw[i] - counts[i]), i))[
        : num_samples - sum(counts)
    ]:
        counts[bucket] += 1
    return counts


def _length_block(config: MockGPTSFTDatasetConfig, split: str, block: int) -> np.ndarray:
    """Return the lengths of samples ``[block * LENGTH_BLOCK_SIZE, (block + 1) * LENGTH_BLOCK_SIZE)`` of ``split``."""
    # The trailing 0 keeps these streams apart from the per-sample token streams seeded with (seed, split, index).
    rng = np.random.default_rng((config.random_seed, _SPLITS.index(split), block, 0))
    counts = length_bucket_counts(LENGTH_BLOCK_SIZE, config.length_bucket_fractions)
    lengths = np.concatenate(
        [
            rng.integers(low, high + 1, size=count)
            for (low, high), count in zip(
                length_bucket_bounds(config.seq_length, len(counts)), counts
            )
        ]
    ).astype(np.int64)
    rng.shuffle(lengths)
    return lengths


def mock_sft_sequence_lengths(
    config: MockGPTSFTDatasetConfig, num_samples: int, split: str = "train"
) -> np.ndarray:
    """Return the deterministic training length of every sample of ``split``, in dataset order.

    Each block of ``LENGTH_BLOCK_SIZE`` samples holds the exact bucket split, interleaved, so the first ``n`` lengths
    are the same whatever ``num_samples`` is.

    Raises:
        ValueError: If ``split`` is unknown or ``num_samples`` is negative.
    """
    if split not in _SPLITS:
        raise ValueError(f"split must be one of {_SPLITS}.")
    if num_samples < 0:
        raise ValueError("num_samples must be non-negative.")
    blocks = [
        _length_block(config, split, block)
        for block in range(math.ceil(num_samples / LENGTH_BLOCK_SIZE))
    ]
    return np.concatenate(blocks)[:num_samples] if blocks else np.zeros(0, dtype=np.int64)


def mock_sft_packed_rows(
    config: MockGPTSFTDatasetConfig, num_rows: int, split: str = "train"
) -> tuple[np.ndarray, list[list[int]]]:
    """Pack mock samples offline into ``num_rows`` rows.

    Packs consecutive chunks of ``OFFLINE_PACKING_CHUNK_SIZE`` samples first-fit decreasing, on lengths aligned to
    ``offline_packing_specs.pad_seq_to_mult``, shuffles each chunk's rows with its own seed, and appends chunks until
    there are ``num_rows`` rows. The first ``n`` rows are the same whatever ``num_rows`` is.

    Returns:
        The lengths of the samples drawn and, per row, the indices of its samples into them.

    Raises:
        ValueError: If offline packing is not enabled or ``num_rows`` is negative.
    """
    specs = config.offline_packing_specs
    if not config.enable_offline_packing or specs is None:
        raise ValueError(
            "mock_sft_packed_rows needs enable_offline_packing and offline_packing_specs."
        )
    if num_rows < 0:
        raise ValueError("num_rows must be non-negative.")
    align = specs.pad_seq_to_mult or 1
    blocks_per_chunk = OFFLINE_PACKING_CHUNK_SIZE // LENGTH_BLOCK_SIZE
    length_blocks: list[np.ndarray] = []
    rows: list[list[int]] = []
    chunk = 0
    while len(rows) < num_rows:
        first_block = chunk * blocks_per_chunk
        length_blocks.extend(
            _length_block(config, split, block)
            for block in range(first_block, first_block + blocks_per_chunk)
        )
        chunk_lengths = np.concatenate(length_blocks[first_block:])
        start = first_block * LENGTH_BLOCK_SIZE
        aligned = [math.ceil(int(length) / align) * align for length in chunk_lengths]
        chunk_rows = first_fit_decreasing(
            list(range(start, start + len(chunk_lengths))),
            specs.packed_sequence_size,
            item_lengths=aligned,
        )
        order = np.random.default_rng(
            (config.random_seed, _SPLITS.index(split), chunk, 1)
        ).permutation(len(chunk_rows))
        rows.extend(sorted(chunk_rows[index]) for index in order)
        chunk += 1
    lengths = np.concatenate(length_blocks) if length_blocks else np.zeros(0, dtype=np.int64)
    return lengths, rows[:num_rows]


class MockGPTSFTDataset(torch.utils.data.Dataset):
    """Random-token SFT samples of fixed per-index length, collated as unpacked global-batch packing samples.

    With offline packing, ``num_samples`` counts packed rows and each item is the samples of one row.
    """

    def __init__(self, config: MockGPTSFTDatasetConfig, num_samples: int, split: str) -> None:
        self.config = config
        self.split = split
        if config.enable_offline_packing:
            self.lengths, self.rows = mock_sft_packed_rows(config, num_samples, split)
        else:
            self.lengths = mock_sft_sequence_lengths(config, num_samples, split)
            self.rows = None

    def __len__(self) -> int:
        """Return the number of samples, or of packed rows with offline packing."""
        return len(self.lengths) if self.rows is None else len(self.rows)

    def _input_ids(self, index: int) -> torch.Tensor:
        """Return ``length + 1`` token IDs for sample ``index``; the same index always yields the same tokens."""
        length = int(self.lengths[index])
        rng = np.random.default_rng(
            (self.config.random_seed, _SPLITS.index(self.split), int(index))
        )
        return torch.from_numpy(rng.integers(1, self.config.vocab_size, size=length + 1))

    def __getitem__(self, index: int) -> dict[str, Any]:
        """Return the token IDs of sample ``index``, or of every sample in packed row ``index``."""
        if self.rows is None:
            return {"input_ids": self._input_ids(index)}
        return {"packed_input_ids": [self._input_ids(sample) for sample in self.rows[index]]}

    def collate_fn(self, batch: list[dict[str, Any]]) -> list[dict[str, torch.Tensor]]:
        """Shift once, supervise the completion, and pad each sequence to the CP alignment multiple.

        Packed rows contribute one sample per sequence they hold.
        """
        sequences = []
        for item in batch:
            sequences.extend(
                item["packed_input_ids"] if "packed_input_ids" in item else [item["input_ids"]]
            )
        samples = []
        for sequence in sequences:
            input_ids = torch.as_tensor(sequence, dtype=torch.long)
            tokens, labels = input_ids[:-1], input_ids[1:]
            loss_mask = torch.zeros(tokens.numel(), dtype=torch.float32)
            supervised = max(1, round(tokens.numel() * self.config.completion_fraction))
            loss_mask[-supervised:] = 1.0
            sample = build_unpacked_sequence_sample(
                tokens,
                labels,
                loss_mask,
                pad_to_multiple_of=self.config.global_batch_packing_pad_to_multiple_of,
                pad_token_id=0,
            )
            if self.config.fold_alignment_padding:
                fold_alignment_padding(sample)
            samples.append(sample)
        return samples


class MockGPTSFTDatasetBuilder:
    """Build synthetic variable-length SFT splits from declarative settings."""

    def __init__(self, config: MockGPTSFTDatasetConfig) -> None:
        config.validate()
        self.config = config

    def build(
        self, context: DatasetBuildContext
    ) -> tuple[MockGPTSFTDataset | None, MockGPTSFTDataset | None, MockGPTSFTDataset | None]:
        """Build the train, validation, and test splits requested by the schedule."""
        sizes = (context.train_samples, context.valid_samples, context.test_samples)
        return tuple(
            MockGPTSFTDataset(self.config, size, split) if size and size > 0 else None
            for size, split in zip(sizes, _SPLITS)
        )


def mock_gpt_sft_train_valid_test_datasets_provider(
    train_val_test_num_samples: list[int],
    dataset_config: MockGPTSFTDatasetConfig,
    tokenizer: Any | None = None,
    pg_collection: Any | None = None,
    *,
    native_context: DatasetBuildContext | None = None,
) -> tuple[MockGPTSFTDataset | None, MockGPTSFTDataset | None, MockGPTSFTDataset | None]:
    """Build synthetic SFT splits through the canonical runtime builder; no tokenizer is used."""
    context = native_context or DatasetBuildContext(
        train_samples=train_val_test_num_samples[0],
        valid_samples=train_val_test_num_samples[1],
        test_samples=train_val_test_num_samples[2],
        tokenizer=tokenizer,
        pg_collection=pg_collection,
    )
    if native_context is not None:
        dataset_config.check_native_packing()
    datasets = MockGPTSFTDatasetBuilder(dataset_config).build(context)
    if native_context is not None:
        return with_native_sft_collators(datasets, dataset_config)
    return datasets
