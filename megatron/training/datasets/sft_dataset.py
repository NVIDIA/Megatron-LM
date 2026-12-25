# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.

import atexit
import csv
import math
from collections import Counter
from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Optional, Union

import numpy as np
import torch

from megatron.core.datasets.gpt_dataset import GPTDatasetConfig
from megatron.core.datasets.megatron_dataset import LowLevelDataset, MegatronDataset
from megatron.core.datasets.utils import Split
from megatron.training.datasets.utils import get_dataset_input_length, load_json_arg

IGNORE_INDEX = -100


@dataclass
class SFTDatasetConfig(GPTDatasetConfig):
    """SFT dataset settings and physical pack width."""

    packed_sequence_length: Optional[int] = None
    """Physical output width, including alignment padding. The training container derives this
    from the model execution bound, falling back to ``sequence_length`` when unset.
    Both real and mock SFT retain their existing pack-level truncation behavior."""

    sft_loss_log_mode: Literal["token-weighted", "microbatch"] = "token-weighted"
    """Report loss over all trainable tokens or average valid per-microbatch losses.
    This does not change gradient normalization."""

    def validate_without_tokenizer(self) -> None:
        """Validate SFT settings without requiring a tokenizer."""
        super().validate_without_tokenizer()
        if self.sft_loss_log_mode not in ("token-weighted", "microbatch"):
            raise ValueError("sft_loss_log_mode must be 'token-weighted' or 'microbatch'")


class SFTLowLevelDataset:
    """The low-level dataset loading jsonl data for SFT

    Args:
        dataset_path (str): The path to jsonl data
            Each line of the jsonl must have key "messages" (List[Dict]),
            which is a sequence of system/user/assistant messages.
            Must be in the following format:
            [
                {"role": "system", "content": "something"},
                {"role": "user", "content": "something1"},
                {"role": "assistant", "content": "something2"},
            ]
            A jsonl line can contain multiple conversations packed together into on list. Each
            conversation starts with the system role, and conversations can have multiple turns
            of the user and assistant roles.
    """

    def __init__(self, dataset_path: str) -> None:
        try:
            from datasets import load_dataset
        except ImportError:
            raise ImportError(
                "SFTDataset currently requires datasets library to be installed"
            )
        self.dataset = load_dataset("json", data_files=dataset_path, split="all")

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, idx: int) -> list:
        return self.dataset[idx]["messages"]


class SFTDataset(MegatronDataset):
    """The dataset used during SFT"""

    def __init__(
        self,
        dataset: LowLevelDataset,
        dataset_path: Optional[str],
        indices: np.ndarray,
        num_samples: Optional[int],
        index_split: Split,
        config: GPTDatasetConfig,
    ) -> None:
        super().__init__(dataset, dataset_path, indices, num_samples, index_split, config)
        # Pre-calculate padding divisor to avoid redundant computation in get_item
        self.padding_divisor = self._calculate_padding_divisor()

    @staticmethod
    def numel_low_level_dataset(low_level_dataset: LowLevelDataset) -> int:
        return len(low_level_dataset)

    @staticmethod
    def build_low_level_dataset(dataset_path: str, config: SFTDatasetConfig) -> LowLevelDataset:
        return SFTLowLevelDataset(dataset_path)

    def __len__(self) -> int:
        return self.num_samples

    def _split_conversations(self, merged_conversations):
        split_conversations = []
        current = []
        for msg in merged_conversations:
            # Whenever we see a new system message, start a new conversation
            if msg["role"] == "system":
                if current:  # If previously accumulating a conversation, then store it
                    split_conversations.append(current)
                current = [msg]  # Then start the new conversation
            else:
                current.append(msg) # Continue accumulating the current conversation
        if current:  # Store any remaining conversation
            split_conversations.append(current)
        return split_conversations

    def _calculate_padding_divisor(self) -> int:
        """
            Calculate the divisor used for sequence padding.
            tp_pad = tp_size * 2 if tp_size > 1 else 1
            cp_pad = cp_size * 2 if cp_size > 1 else 1
            cp_pad = cp_pad * dp_size if dynamic_cp else cp_pad
            divisor = cp_pad * tp_pad
        """
        if self.config.dynamic_context_parallel:
            # Dynamic CP: consider both CP and DP
            cp_pad = self.config.data_parallel_size * self.config.context_parallel_size * 2
        else:
            # Standard CP: only consider CP
            cp_pad = self.config.context_parallel_size * 2 if self.config.context_parallel_size > 1 else 1
        tp_pad = self.config.sequence_parallel_size if self.config.sequence_parallel_size > 0 else 1
        divisor = cp_pad * tp_pad
        # TODO(tailaim): do we need to pad for FP8 execution?
        # divisor = ((divisor + 15) // 16) * 16
        return divisor

    def __getitem__(self, idx: int) -> Dict[str, Any]:

        tokenizer = self.config.tokenizer
        pack_length = get_dataset_input_length(self.config)

        merged_conversations = self.dataset[int(self.indices[idx % len(self.indices)])]
        split_conversations = self._split_conversations(merged_conversations)

        def extend_with_padding(tokens, targets, positions, is_pad, pad_len):
            tokens.extend([pad] * pad_len)
            targets.extend([pad] * pad_len)
            positions.extend(range(positions[-1]+1, positions[-1]+1+pad_len))
            is_pad.extend([True] * pad_len)

        pack_tokens = []
        pack_targets = []
        pack_positions = []
        # Padding is masked by position: the pad id can also be a real token id, e.g. EOS
        # when the tokenizer has no pad token.
        pack_is_pad = []
        cu_seqlens = [0]
        real_tokens = squared_lengths = 0
        eod = tokenizer.eod
        pad = tokenizer.pad
        # TODO(duncan): Track number of convs dropped and/or truncated and amount of end-padding
        for conversation in split_conversations:

            tokens, targets = tokenizer.tokenize_conversation(
                conversation, return_target=True, add_generation_prompt=False
            )

            tokens_list = tokens.tolist()
            targets_list = targets.tolist()

            # Only input positions that survive pack-level truncation contribute FLOPs.
            length = min(len(tokens_list), pack_length - len(pack_tokens))
            real_tokens += length
            squared_lengths += length**2
            pack_tokens.extend(tokens_list)
            pack_targets.extend(targets_list)
            pack_is_pad.extend([False] * len(tokens_list))

            assert not self.config.reset_position_ids
            pack_positions.extend(range(len(tokens_list)))

            pad_granularity = self.padding_divisor
            mod_token_count = len(pack_tokens) % pad_granularity
            if mod_token_count != 0:
                pad_len = pad_granularity - mod_token_count
                extend_with_padding(pack_tokens, pack_targets, pack_positions, pack_is_pad, pad_len)

            # TODO(duncan): Consider also padding to multiple of number of tokens here. This might
            # be needed for efficiency (and potentially set via command-line argument).

            cu_seqlens.append(len(pack_tokens))

            # Handle any necessary truncation
            if len(pack_tokens) >= pack_length + 1:  # +1 here to account for later alignment
                # Truncate on the right
                max_body = pack_length
                pack_tokens = pack_tokens[:max_body]
                pack_targets = pack_targets[:max_body]
                pack_is_pad = pack_is_pad[:max_body]
                pack_tokens.append(pad)
                pack_targets.append(pad)
                pack_is_pad.append(True)
                pack_positions = pack_positions[:pack_length+1]
                # Note len({pack_tokens, pack_targets, pack_positions}) should be pack_length + 1
                cu_seqlens[-1] = len(pack_tokens) - 1
                break

        # Handle any necessary padding
        if len(pack_tokens) < pack_length + 1:  # +1 here to account for later alignment
            pad_len = pack_length + 1 - len(pack_tokens)
            extend_with_padding(pack_tokens, pack_targets, pack_positions, pack_is_pad, pad_len)
            # Note len({pack_tokens, pack_targets, pack_positions}) should be pack_length + 1
            cu_seqlens[-1] = len(pack_tokens) - 1

        assert len(pack_tokens) == pack_length + 1
        assert len(pack_targets) == pack_length + 1
        assert len(pack_positions) == pack_length + 1
        assert len(pack_is_pad) == pack_length + 1

        # Align and convert to tensors
        input_ids    = torch.tensor(pack_tokens[:-1],  dtype=torch.int64)
        labels       = torch.tensor(pack_targets[1:], dtype=torch.int64)
        position_ids = torch.tensor(pack_positions[:-1], dtype=torch.int64)

        # Loss mask.
        loss_mask = torch.ones(pack_length, dtype=torch.float32)
        loss_mask[torch.tensor(pack_is_pad[1:])] = 0.0  # Mask paddings by position
        loss_mask[labels == IGNORE_INDEX] = 0.0  # mask prompts

        # TODO(duncan): Optionally create an attention mask
        assert not self.config.create_attention_mask and not self.config.reset_attention_mask
        # attention_mask = None

        assert len(cu_seqlens) >= 2
        cu_seqlens = torch.tensor(cu_seqlens, dtype=torch.int32)
        # Calculating max_seqlen here, rather than incrementally above, because of possible
        # effects of truncation and padding
        adjacent_diffs = cu_seqlens[1:] - cu_seqlens[:-1]
        max_seqlen = adjacent_diffs.max()  # max_seqlen is a 0-D tensor

        # Pad cu_seqlens to a fixed length so that default_collate can
        # stack samples with different numbers of documents.  Trailing
        # entries are filled with pack_length; the merge helper strips
        # them later.
        padded_cu_seqlens = torch.full(
            (pack_length + 1,), pack_length, dtype=torch.int32,
        )
        padded_cu_seqlens[:cu_seqlens.numel()] = cu_seqlens

        return {
            'tokens': input_ids,
            'labels': labels,
            # 'attention_mask': attention_mask,  # PyTorch collate cannot handle NoneType
            'loss_mask': loss_mask,
            'position_ids': position_ids,
            'cu_seqlens': padded_cu_seqlens,
            "packed_seqlen_stats": torch.tensor([real_tokens, squared_lengths], dtype=torch.int64),
            'max_seqlen': max_seqlen,
        }


class MockSFTLowLevelDataset:
    """The low-level mock dataset for SFT

    Args:
        mode (str): Either 'file' or 'distribution'.
        **kwargs: Additional arguments depending on mode.
            For mode='file': path (str) - path to a CSV file with sequence lengths.
            For mode='distribution': type (str), min_seq_len (int), max_seq_len (int),
                mean_seq_len (int), and distribution-specific params (e.g. lognormal_sigma).
    """

    seed: int = 0
    """The hard-coded random seed to use to set the NumPy RNG"""

    size: int = 1000000
    """The hard-coded number of sequence to generate"""

    def __init__(self, mode: str, **kwargs) -> None:
        np.random.seed(self.seed)

        if mode == "file":
            # One sequence length per CSV line; non-numeric cells (e.g. a
            # header row) are skipped. Stdlib csv keeps pandas out of the
            # package's import-time dependencies.
            lengths = []
            with open(kwargs["path"], newline="") as f:
                for row in csv.reader(f):
                    for cell in row:
                        cell = cell.strip()
                        if not cell:
                            continue
                        try:
                            lengths.append(int(float(cell)))
                        except ValueError:
                            continue
            self.sequence_lengths = np.array(lengths)
            self.size = len(self.sequence_lengths)
        elif mode == "distribution":
            min_seq_len = kwargs["min_seq_len"]
            max_seq_len = kwargs["max_seq_len"]
            mean_seq_len = kwargs["mean_seq_len"]
            if kwargs["type"] == "lognormal":
                lognormal_sigma = kwargs["lognormal_sigma"]
                self.sequence_lengths = self.generate_lognormal_samples(
                    self.size, mean_seq_len, lognormal_sigma, min_seq_len, max_seq_len
                )
            else:
                raise ValueError(f"Unsupported distribution type {kwargs['type']}")
        else:
            raise ValueError(f"Unsupported mode '{mode}', must be 'file' or 'distribution'")

    def generate_lognormal_samples(self, size, mean, sigma, min_seq_len, max_seq_len):
        mu = np.log(mean) - sigma**2 / 2
        samples = np.random.lognormal(mu, sigma, size)
        samples = np.clip(samples, min_seq_len, max_seq_len)
        return samples.astype(int)

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, idx: int) -> List[np.ndarray]:
        # the length of sample is 'length', but only length-1 elements are generated here,
        # because an eod token will be appended at the end later in SFTDataset

        length = self.sequence_lengths[idx % self.size]
        sample = np.arange(1, length, dtype=np.int64)
        return sample


class MockSFTDataset(SFTDataset):
    """The mock dataset used during SFT"""

    def __init__(
        self,
        dataset: LowLevelDataset,
        dataset_path: Optional[str],
        indices: np.ndarray,
        num_samples: Optional[int],
        index_split: Split,
        config: GPTDatasetConfig,
    ) -> None:
        super().__init__(dataset, dataset_path, indices, num_samples, index_split, config)

    @staticmethod
    def build_low_level_dataset(dataset_path: str, config: SFTDatasetConfig) -> LowLevelDataset:
        if config.sft_mock_dataset_config_json is None:
            mock_config = {
                "mode": "distribution",
                "type": "lognormal",
                "min_seq_len": config.sequence_length // 2,
                "max_seq_len": config.sequence_length,
                "mean_seq_len": config.sequence_length // 4 * 3,
                "lognormal_sigma": 1.1,
            }
        else:
            mock_config = load_json_arg(config.sft_mock_dataset_config_json)
        return MockSFTLowLevelDataset(**mock_config)

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Dict[str, Any]:

        tokenizer = self.config.tokenizer
        pack_length = get_dataset_input_length(self.config)
        eod = tokenizer.eod
        pad = tokenizer.pad

        tokens = self.dataset[int(self.indices[idx % len(self.indices)])]

        def extend_with_padding(tokens, targets, positions, is_pad, pad_len):
            tokens.extend([pad] * pad_len)
            targets.extend([pad] * pad_len)
            positions.extend(range(positions[-1] + 1, positions[-1] + 1 + pad_len))
            is_pad.extend([True] * pad_len)

        # Convert tokens to list and add EOD
        tokens_list = tokens.tolist()
        if tokens_list[-1] != eod:
            tokens_list.append(eod)
        targets_list = list(tokens_list)

        pack_tokens = list(tokens_list)
        pack_targets = list(targets_list)
        pack_positions = list(range(len(tokens_list)))
        pack_is_pad = [False] * len(tokens_list)  # Padding is masked by position
        cu_seqlens = [0]

        # Pad to padding_divisor alignment
        if self.padding_divisor > 1:
            mod_token_count = len(pack_tokens) % self.padding_divisor
            if mod_token_count != 0:
                pad_len = self.padding_divisor - mod_token_count
                extend_with_padding(pack_tokens, pack_targets, pack_positions, pack_is_pad, pad_len)

        # Record padded boundary after padding
        cu_seqlens.append(len(pack_tokens))

        # Handle any necessary truncation
        if len(pack_tokens) >= pack_length + 1:  # +1 here to account for later alignment
            max_body = pack_length - 1
            pack_tokens = pack_tokens[:max_body]
            pack_targets = pack_targets[:max_body]
            pack_is_pad = pack_is_pad[:max_body]
            pack_tokens.extend([eod, pad])
            pack_targets.extend([eod, pad])
            pack_is_pad.extend([False, True])
            pack_positions = pack_positions[:pack_length + 1]
            cu_seqlens[-1] = len(pack_tokens) - 1
            # The final input position is an explicit EOD, even if alignment caused truncation.
            real_length = min(len(tokens_list), max_body) + 1
        else:
            real_length = len(tokens_list)

        # Handle any necessary padding
        if len(pack_tokens) < pack_length + 1:  # +1 here to account for later alignment
            pad_len = pack_length + 1 - len(pack_tokens)
            extend_with_padding(pack_tokens, pack_targets, pack_positions, pack_is_pad, pad_len)
            cu_seqlens[-1] = len(pack_tokens) - 1

        assert len(pack_tokens) == pack_length + 1
        assert len(pack_targets) == pack_length + 1
        assert len(pack_positions) == pack_length + 1
        assert len(pack_is_pad) == pack_length + 1

        # Align and convert to tensors
        input_ids = torch.tensor(pack_tokens[:-1], dtype=torch.int64)
        labels = torch.tensor(pack_targets[1:], dtype=torch.int64)
        position_ids = torch.tensor(pack_positions[:-1], dtype=torch.int64)

        # Loss mask
        loss_mask = torch.ones(pack_length, dtype=torch.float32)
        loss_mask[torch.tensor(pack_is_pad[1:])] = 0.0
        loss_mask[labels == IGNORE_INDEX] = 0.0

        assert len(cu_seqlens) >= 2
        cu_seqlens = torch.tensor(cu_seqlens, dtype=torch.int32)
        # Calculating max_seqlen here because of possible effects of truncation and padding
        adjacent_diffs = cu_seqlens[1:] - cu_seqlens[:-1]
        max_seqlen = adjacent_diffs.max()  # max_seqlen is a 0-D tensor

        return {
            'tokens': input_ids,
            'labels': labels,
            'loss_mask': loss_mask,
            'position_ids': position_ids,
            'cu_seqlens': cu_seqlens,
            "packed_seqlen_stats": torch.tensor([real_length, real_length**2], dtype=torch.int64),
            'max_seqlen': max_seqlen,
        }
