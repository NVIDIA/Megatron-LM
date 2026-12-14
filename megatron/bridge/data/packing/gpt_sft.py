# Ported from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/c0d0e9aed1c15cbcf44d53eca6ba6c5d0dec2a0c/src/megatron/bridge/data/packing/gpt_sft.py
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

"""Runtime dataset for legacy NumPy GPT SFT packed artifacts."""

import json
import logging
from pathlib import Path

import numpy as np
import torch

from megatron.bridge.data.datasets.gpt_sft import GPTSFTDataset
from megatron.bridge.data.packing.global_batch import (
    build_unpacked_sequence_sample,
    fold_alignment_padding,
)
from megatron.bridge.utils.safe_pickle import safe_load_npy
from megatron.core.msc_utils import MultiStorageClientFeature
from megatron.core.tokenizers.base_tokenizer import MegatronTokenizerBase as MegatronTokenizer

logger = logging.getLogger(__name__)


def _safe_load_packed_npy(file_path: str | Path) -> np.ndarray:
    """Load a packed NumPy artifact with the restricted object unpickler."""
    if MultiStorageClientFeature.is_enabled():
        msc = MultiStorageClientFeature.import_package()
        with msc.open(str(file_path), "rb") as input_file:
            data = input_file.read()
    else:
        with open(file_path, "rb") as input_file:
            data = input_file.read()
    return safe_load_npy(data)


class GPTSFTPackedDataset(GPTSFTDataset):
    """ """

    def __init__(
        self,
        file_path: str,
        tokenizer: MegatronTokenizer,
        return_cu_seqlen: bool = True,
        pad_cu_seqlens: bool = False,
        pad_seq_to_mult: int = 1,
        pack_metadata_file_path: str | None = None,
        **kwargs,
    ):
        """
        file_path: See `file_path` in the parent class.
        tokenizer: See `tokenizer` in the parent class.
        return_cu_seqlen: Whether to return `cu_seqlen` to pass to the model. Having `cu_seqlen` in the model input
                enables THD attention kernel, which is the correct format for training with packed sequence to prevent
                cross-sequence attention. This flag should be True unless you have a specific use case.
        pad_seq_to_mult: The multiple used for padding sequences during packing. When > 1, both logical and
                physically padded cumulative sequence offsets are returned for THD CP.
        pack_metadata_file_path: Path to the metadata JSON file used to stabilize cu_seqlens shapes.
        """
        np.random.seed(kwargs.get("seed", 1234))
        super().__init__(file_path, tokenizer, **kwargs)
        assert self.virtual_tokens == 0, "P-Tuning with packed sequence is not supported."
        self.return_cu_seqlen = return_cu_seqlen
        self._pad_seq_to_mult = 1 if pad_seq_to_mult is None else pad_seq_to_mult

        self.pad_cu_seqlens = pad_cu_seqlens
        if self.pad_cu_seqlens:
            assert (
                pack_metadata_file_path is not None
            ), "a metadata json file is required when pad_cu_seqlens is enabled"
            assert (
                self.pad_to_max_length is True
            ), "'pad_to_max_length=True' is required when pad_cu_seqlens is enabled"

        self.pack_metadata = None
        if pack_metadata_file_path is not None:
            if MultiStorageClientFeature.is_enabled():
                msc = MultiStorageClientFeature.import_package()
                with msc.open(str(pack_metadata_file_path), "r") as f:
                    self.pack_metadata = json.load(f)
            else:
                with open(pack_metadata_file_path) as f:
                    self.pack_metadata = json.load(f)

    def __getitem__(self, idx):
        is_padding = idx < 0
        if self.samples_mapping is not None:
            # assert idx < len(self.samples_mapping)
            idx = self.samples_mapping[idx]

        input_ids = self.indexed_dataset[idx]["input_ids"]
        seq_boundaries = self.indexed_dataset[idx]["seq_start_id"] + [len(input_ids)]
        loss_mask = self.indexed_dataset[idx]["loss_mask"]
        if is_padding or idx < 0:
            loss_mask = [0] * len(loss_mask)
        return {
            "input_ids": input_ids,
            "seq_boundaries": seq_boundaries,
            "loss_mask": loss_mask,
            "seq_lengths": self.indexed_dataset[idx].get("seq_lengths"),
            "is_padding": is_padding or idx < 0,
        }

    def _load_dataset(self):
        try:
            self.indexed_dataset = _safe_load_packed_npy(self.file_path)
        except Exception as e:
            logger.error(
                f"Failed to load packed dataset. The dataset should be a `.npy` file. "
                f"Please check if the packed dataset was prepared correctly. The original error was:\n {e}"
            )
            exit(1)

    def _build_samples_mapping(self):
        if self.max_num_samples is not None:
            # custom samples mapping logic, following the format for unpacked sft dataset
            # Note: this is epoch-level shuffling, i.e. sampling without replacement until end of epoch, then repeat.
            # Unpacked dataset shuffles by sampling with replacement indefinitely.
            dataset_len = len(self.indexed_dataset)
            max_num_epochs = np.ceil(self.max_num_samples / dataset_len)
            indices = np.arange(dataset_len)[None, :].repeat(max_num_epochs, axis=0)
            [np.random.shuffle(x) for x in indices]
            self.samples_mapping = indices.reshape(-1)[: self.max_num_samples]
        else:
            self.samples_mapping = None

    def _build_loss_mask(self, processed_example):
        seq_boundaries = processed_example["seq_boundaries"]
        if processed_example.get("is_padding", False):
            return np.zeros(
                sum(end - start - 1 for start, end in zip(seq_boundaries[:-1], seq_boundaries[1:]))
            )
        if self.answer_only_loss:
            return np.concatenate(
                [
                    processed_example["loss_mask"][seq_boundaries[i] : seq_boundaries[i + 1] - 1]
                    for i in range(len(seq_boundaries) - 1)
                ]
            )
        masks = []
        for index, (start, end) in enumerate(zip(seq_boundaries[:-1], seq_boundaries[1:])):
            labels = np.asarray(processed_example["input_ids"][start + 1 : end])
            stored_mask = np.asarray(processed_example["loss_mask"][start : end - 1])
            # EOS can also be BOS or occur inside text. Only trailing alignment
            # targets are padding. The stored mask is already label-aligned;
            # using inputs here would supervise an inserted EOS when add_eos=False.
            length = self._sequence_length(processed_example, index, labels, stored_mask)
            mask = np.ones(len(labels), dtype=np.float32)
            mask[length:] = 0
            masks.append(mask)
        return np.concatenate(masks)

    def _maybe_cast_to_list(self, x):
        return [item.tolist() if isinstance(item, np.ndarray) else item for item in x]

    def _sequence_length(self, item, index, tokens, loss_mask):
        """Read unpadded input/target length independently of the supervision mask."""
        lengths = item.get("seq_lengths")
        if lengths is None:
            # Backward compatibility: old artifacts cannot distinguish a real
            # unsupervised terminal EOS from alignment padding. Preserve their fallback.
            return self._logical_sequence_length(tokens, loss_mask)
        if len(lengths) != len(item["seq_boundaries"]) - 1:
            raise ValueError("seq_lengths must contain one length per packed sequence.")
        length = lengths[index]
        if not isinstance(length, (int, np.integer)) or not 0 <= length <= len(tokens):
            raise ValueError("Each seq_lengths entry must fit its physical runtime segment.")
        return int(length)

    def _logical_sequence_length(self, tokens: np.ndarray, loss_mask: np.ndarray) -> int:
        """Return the length of one packed sequence without its alignment padding.

        Offline packing with ``pad_seq_to_mult > 1`` stores each sequence padded with zero-loss EOS tokens. A
        supervised terminal EOS is part of the sequence and is kept.
        """
        length = len(tokens)
        if self._pad_seq_to_mult > 1:
            while (
                length > 0
                and tokens[length - 1] == self.tokenizer.eos_id
                and not loss_mask[length - 1]
            ):
                length -= 1
        return length

    def _collate_unpacked_sequences(self, batch: list[dict]) -> list[dict[str, torch.Tensor]]:
        """Split packed rows back into one unpacked scheduler sample per sequence.

        For global-batch packing, Megatron-Core's sequence-packing scheduler re-bins the sequences of the whole
        global batch, and under dynamic context parallelism picks a CP group for each bin. Offline packing then only
        decides which sequences share a step: the global batch counts packed rows. Each sequence keeps its own
        next-token labels and loss mask, and is padded to the global-batch alignment multiple instead of the offline
        ``pad_seq_to_mult``.
        """
        if not batch:
            raise ValueError("GPT SFT collation requires at least one sample.")
        samples = []
        for item in batch:
            boundaries = item["seq_boundaries"]
            input_ids = np.asarray(item["input_ids"])
            loss_mask = np.asarray(self._build_loss_mask(item), dtype=np.float32)
            offset = 0
            for index, (start, end) in enumerate(zip(boundaries[:-1], boundaries[1:])):
                tokens = input_ids[start : end - 1]
                labels = input_ids[start + 1 : end]
                sequence_mask = loss_mask[offset : offset + len(tokens)]
                offset += len(tokens)
                length = self._sequence_length(item, index, tokens, sequence_mask)
                if length == 0:
                    continue
                sample = build_unpacked_sequence_sample(
                    tokens[:length],
                    labels[:length],
                    sequence_mask[:length],
                    pad_to_multiple_of=self.global_batch_packing_pad_to_multiple_of,
                    pad_token_id=self.tokenizer.eos_id,
                )
                if self.fold_alignment_padding:
                    fold_alignment_padding(sample)
                samples.append(sample)
        if not samples:
            raise ValueError("Packed rows contain no sequence with at least one input token.")
        return samples

    def collate_fn(self, batch):
        """
        Collates a list of packed sequence samples into a batch for the model.

        This method is specifically designed for `GPTSFTPackedDataset`. It takes a list
        of packed sequence items (as returned by `__getitem__`) and prepares a batch
        of tensors. This includes handling `cu_seqlens` which are crucial for the
        efficient processing of packed sequences with kernels like THD attention.

        Args:
            batch (List[dict]): A list of packed sequence samples.

        Returns:
            dict: A dictionary of batched tensors, including 'tokens', 'labels',
                  'loss_mask', 'position_ids', and the MCore/TE packed-sequence
                  fields if `return_cu_seqlen` is True. With global-batch packing, a list of one
                  unpacked sample per packed sequence instead.
        """
        if self.enable_global_batch_packing:
            return self._collate_unpacked_sequences(batch)
        input_ids = [
            np.concatenate(
                [
                    item["input_ids"][item["seq_boundaries"][i] : item["seq_boundaries"][i + 1] - 1]
                    for i in range(len(item["seq_boundaries"]) - 1)
                ]
            )
            for item in batch
        ]
        labels = [
            np.concatenate(
                [
                    item["input_ids"][item["seq_boundaries"][i] + 1 : item["seq_boundaries"][i + 1]]
                    for i in range(len(item["seq_boundaries"]) - 1)
                ]
            )
            for item in batch
        ]

        loss_mask = [self._build_loss_mask(item) for item in batch]

        token_count = [item.shape[0] for item in input_ids]

        if self.pad_to_max_length:
            max_length = self.max_seq_length
        else:
            # pad to the nearest multiple of 16 for FP8 training
            # for many datasets in practice, all packed sequence lengths are very close to the
            # target length (2048, 4096, 8192), so there is very minimal padding
            max_length = max(len(length) for length in input_ids)
            max_length = min(
                self.max_seq_length, self._ceil_to_nearest(max_length, self.pad_seq_length_to_mult)
            )
        assert max_length <= self.max_seq_length

        position_ids: list[list[int]] = []
        # TE naming: cu_seqlens contains logical offsets, while cu_seqlens_padded
        # contains physical offsets including per-sequence alignment padding.
        cu_seqlens: list[list[int]] = []
        cu_seqlens_padded: list[list[int]] | None = [] if self._pad_seq_to_mult > 1 else None
        padding_masks: list[list[bool]] = []
        for row_idx, item in enumerate(batch):
            position_ids.append([])
            cu_seqlens.append([0])
            if cu_seqlens_padded is not None:
                cu_seqlens_padded.append([0])
            seqlens = np.array(item["seq_boundaries"][1:]) - np.array(item["seq_boundaries"][:-1])
            for length in seqlens:
                # length minus 1 because input_ids is truncated by 1 for labels
                position_ids[-1].extend(list(range(length - 1)))
                if cu_seqlens_padded is not None:
                    cu_seqlens_padded[-1].append(cu_seqlens_padded[-1][-1] + length - 1)
                else:
                    cu_seqlens[-1].append(cu_seqlens[-1][-1] + length - 1)

            # the last seq needs to be the max seq len because rope and attn kernels expect no padding
            if cu_seqlens_padded is not None:
                assert cu_seqlens_padded[-1][-1] <= max_length
                if cu_seqlens_padded[-1][-1] != max_length:
                    cu_seqlens_padded[-1].append(max_length)
                for i in range(len(item["seq_boundaries"]) - 1):
                    current_seq = item["input_ids"][
                        item["seq_boundaries"][i] : item["seq_boundaries"][i + 1] - 1
                    ]

                    # Alignment padding uses zero-loss EOS tokens. A supervised terminal EOS is part of
                    # the logical sequence and must not be mistaken for a physical alignment gap.
                    current_seq_arr = np.array(current_seq)
                    current_loss_mask = np.array(
                        item["loss_mask"][
                            item["seq_boundaries"][i] : item["seq_boundaries"][i + 1] - 1
                        ]
                    )
                    logical_seqlen = self._sequence_length(
                        item, i, current_seq_arr, current_loss_mask
                    )
                    cu_seqlens[-1].append(cu_seqlens[-1][-1] + logical_seqlen)

                # if extra paddings are added in the packed sequence, they can't be counted as
                # actual tokens for training
                if len(cu_seqlens_padded[-1]) > len(cu_seqlens[-1]):
                    cu_seqlens[-1].append(cu_seqlens[-1][-1])

                # The packed token tensor follows the physical offsets. Mark the
                # tail between each logical sequence and its physical boundary so
                # MCore's MoE router can exclude those alignment-only tokens.
                padding_mask = [False] * max_length
                for logical_start, logical_end, padded_start, padded_end in zip(
                    cu_seqlens[-1][:-1],
                    cu_seqlens[-1][1:],
                    cu_seqlens_padded[-1][:-1],
                    cu_seqlens_padded[-1][1:],
                ):
                    padding_start = padded_start + logical_end - logical_start
                    assert padding_start <= padded_end
                    padding_mask[padding_start:padded_end] = [True] * (padded_end - padding_start)
            else:
                assert cu_seqlens[-1][-1] <= max_length
                # Prepadded data may leave padding at the end of the packed sequence.
                if cu_seqlens[-1][-1] != max_length:
                    cu_seqlens[-1].append(max_length)
                padding_mask = [False] * len(input_ids[row_idx]) + [True] * (
                    max_length - len(input_ids[row_idx])
                )
            padding_masks.append(padding_mask)

            if self.pad_cu_seqlens:
                # Pad both boundary representations to the same static shape with zero-length
                # sequences. TE expects corresponding logical and physical boundary arrays.
                max_samples_per_bin = max(p["max_samples_per_bin"] for p in self.pack_metadata)
                # plus 2 since cu_seqlens additionally contains 0 and may append max_length
                if cu_seqlens_padded is not None:
                    pad_num = max_samples_per_bin - len(cu_seqlens_padded[-1]) + 2
                    cu_seqlens_padded[-1].extend([max_length] * pad_num)
                    cu_seqlens[-1].extend([cu_seqlens[-1][-1]] * pad_num)
                else:
                    pad_num = max_samples_per_bin - len(cu_seqlens[-1]) + 2
                    cu_seqlens[-1].extend([max_length] * pad_num)

        assert len(input_ids[0]) == len(
            position_ids[0]
        ), "Dataset problem: input_ids and position_ids lengths don't match"

        input_ids = self._collate_item(
            input_ids, max_length=max_length, pad_id=self.tokenizer.eos_id
        )
        labels = self._collate_item(labels, max_length=max_length, pad_id=self.tokenizer.eos_id)
        loss_mask = self._collate_item(loss_mask, max_length=max_length, pad_id=0)
        position_ids = self._collate_item(position_ids, max_length=max_length, pad_id=0)

        tokens = torch.LongTensor(input_ids)
        loss_mask = torch.LongTensor(loss_mask)

        processed_batch = {
            "tokens": tokens,
            "labels": torch.LongTensor(labels),
            "loss_mask": loss_mask,
            "position_ids": torch.LongTensor(position_ids),
            "token_count": token_count,
            "pad_between_seqs": cu_seqlens_padded is not None
            and any(logical != padded for logical, padded in zip(cu_seqlens, cu_seqlens_padded)),
        }
        # Keep the key present for every offline-packed batch so mask handling
        # never depends on local padding contents. For fixed-width packing, this
        # also keeps the input structure stable for full-iteration CUDA graphs.
        processed_batch["padding_mask"] = torch.BoolTensor(padding_masks)

        if self.return_cu_seqlen:
            # Extend the boundary arrays with zero-length sequences so ragged
            # rows within a microbatch form tensors while
            # retaining the direct MCore/TE cumulative-offset contract.
            boundary_batches = [cu_seqlens]
            if cu_seqlens_padded is not None:
                boundary_batches.append(cu_seqlens_padded)
            max_num_boundaries = max(
                len(boundaries) for rows in boundary_batches for boundaries in rows
            )
            for rows in boundary_batches:
                for boundaries in rows:
                    boundaries.extend([boundaries[-1]] * (max_num_boundaries - len(boundaries)))

            seqlens = torch.IntTensor(
                cu_seqlens_padded if cu_seqlens_padded is not None else cu_seqlens
            )
            seqlens = seqlens[:, 1:] - seqlens[:, :-1]
            max_seqlen, _ = seqlens.max(dim=1, keepdim=True)

            if self.pad_cu_seqlens:
                # If padding, use the global max seqlen, so that 'pad_cu_seqlens' is the same
                # across all batches. This is maintly used compatiblity with megatron's implementation
                # of cudagraphs, which uses the same cudagraphs over all batches.
                dataset_max_seqlen = max(p["dataset_max_seqlen"] for p in self.pack_metadata)
                min_pack_seq_len = min(p["min_packed_seqlen"] for p in self.pack_metadata)
                padding_gap = max_length - min_pack_seq_len

                # Use the larger of the two values to avoid NaN issues with attention kernel
                safe_max_seqlen = max(dataset_max_seqlen, padding_gap)
                max_seqlen = torch.IntTensor([safe_max_seqlen] * len(cu_seqlens))
            else:
                max_seqlen, _ = seqlens.max(dim=1, keepdim=True)

            cu_seqlens_batch = {
                "attention_mask": None,  # no attention mask is needed for packed seq
                "cu_seqlens_q": torch.IntTensor(cu_seqlens),
                "max_seqlen_q": max_seqlen,
                "max_seqlen_kv": max_seqlen,
            }
            cu_seqlens_batch["cu_seqlens_kv"] = cu_seqlens_batch["cu_seqlens_q"]

            if cu_seqlens_padded is not None:
                cu_seqlens_batch["cu_seqlens_q_padded"] = torch.IntTensor(cu_seqlens_padded)
                cu_seqlens_batch["cu_seqlens_kv_padded"] = cu_seqlens_batch["cu_seqlens_q_padded"]

            processed_batch.update(cu_seqlens_batch)
        else:
            attention_mask = [self._create_attention_mask(max_length) for _ in batch]
            processed_batch.update({"attention_mask": torch.stack(attention_mask)})

        return processed_batch
