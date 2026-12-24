# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
# Adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/0ccde23a411049f90314d24d2ebb05a0b1cb753c/src/megatron/bridge/models/deepseek/deepseek_v4_data.py

"""Seeded DeepSeek-V4 benchmark documents for the native THD packing scheduler."""

from dataclasses import dataclass

import torch
from torch.utils.data import Dataset

from megatron.training.datasets.base import (
    DATASET_PROVIDERS,
    CustomDatasetConfig,
    DatasetBuildContext,
)


@dataclass(kw_only=True)
class FixedTHDMockDatasetConfig(CustomDatasetConfig):
    """Generate one synthetic document per pack, with one masked position at the end."""

    length: int
    vocab_size: int
    seed: int

    required_micro_batch_size = 1
    yields_unpacked_samples = True

    @property
    def sequence_length(self) -> int:
        """Return the physical length of one pack."""
        return self.length

    def validate(self) -> None:
        """Check that next-token prediction has a valid target."""
        if self.length < 2 or self.vocab_size < 2:
            raise ValueError("Fixed THD data needs a length and vocabulary size of at least two")


@dataclass(kw_only=True)
class _Documents(Dataset):
    config: FixedTHDMockDatasetConfig
    count: int
    seed: int
    eod: int

    def __len__(self) -> int:
        return self.count

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        if not 0 <= index < self.count:
            raise IndexError(index)
        length = self.config.length
        generator = torch.Generator().manual_seed(self.seed + index)
        stream = torch.randint(self.config.vocab_size, (length + 1,), generator=generator)
        stream[-2:] = self.eod
        tokens, labels = stream[:-1].clone(), stream[1:].clone()
        positions = torch.arange(length)
        mask = torch.ones(length, dtype=torch.float32)
        tokens[-1] = labels[-1] = positions[-1] = mask[-1] = 0

        # M-LM creates the cumulative lengths and CP padding mask from these two lengths.
        return {
            "tokens": tokens,
            "labels": labels,
            "position_ids": positions,
            "loss_mask": mask,
            "original_seq_len": torch.tensor([length - 1], dtype=torch.int32),
            "padded_seq_len": torch.tensor([length], dtype=torch.int32),
        }


def _build_documents(
    counts: list[int | None],
    config: FixedTHDMockDatasetConfig,
    *,
    native_context: DatasetBuildContext,
) -> tuple[Dataset | None, ...]:
    if native_context.tokenizer is None:
        raise ValueError("Fixed THD data requires a tokenizer")
    eod = native_context.tokenizer.eod
    if not 0 <= eod < config.vocab_size:
        raise ValueError("Tokenizer EOD is outside the model vocabulary")
    return tuple(
        (
            _Documents(
                config=config, count=count, seed=config.seed + split * 1_000_000_000, eod=eod
            )
            if count
            else None
        )
        for split, count in enumerate(counts)
    )


DATASET_PROVIDERS[FixedTHDMockDatasetConfig] = _build_documents
