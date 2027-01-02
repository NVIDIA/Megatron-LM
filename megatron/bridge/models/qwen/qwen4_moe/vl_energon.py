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

"""Qwen4 image SFT with Energon's online sequence packing."""

from dataclasses import dataclass
from typing import Any

import torch

from megatron.bridge.data.conversation_processing import (
    build_shifted_labels_and_loss_mask,
    normalize_energon_vlm_sample,
)
from megatron.bridge.data.datasets.utils import IGNORE_INDEX
from megatron.bridge.data.energon.task_encoder_utils import ChatMLSample
from megatron.bridge.data.packing.algorithms import first_fit_decreasing
from megatron.bridge.models.qwen.qwen35.qwen35_vl_collate import (
    QwenVLPreparedSequence,
    build_qwen_vl_packed_batch,
)
from megatron.energon import SkipSample, TaskEncoder, stateless


@dataclass
class _ImageSample:
    """One conversation before packing, or a group in its final THD order."""

    __key__: str
    __restore_key__: tuple
    sequences: list[QwenVLPreparedSequence]


def _split_reasoning(turn: dict) -> None:
    """Move the leading think block of a Nemotron Image answer into Qwen4's reasoning field."""
    if turn["role"] != "assistant" or "reasoning_content" in turn:
        return
    text = turn.get("content")
    if isinstance(text, list) and len(text) == 1 and isinstance(text[0], dict):
        text = text[0].get("text")
    if isinstance(text, str) and text.startswith("<think>"):
        reasoning, end, answer = text.removeprefix("<think>").partition("</think>")
        if end:
            turn["reasoning_content"] = reasoning.strip()
            turn["content"] = answer.lstrip()


class Qwen4VLTaskEncoder(TaskEncoder[ChatMLSample, _ImageSample, dict, dict]):
    """Render and process images once, then pack by the expanded token lengths."""

    def __init__(
        self, chat_encoder: Any, image_processor: Any, image_token_id: int, seq_length: int
    ):
        self.chat_encoder = chat_encoder
        self.image_processor = image_processor
        self.image_token_id = image_token_id
        self.seq_length = seq_length

    @stateless
    def encode_sample(self, sample: ChatMLSample) -> _ImageSample:
        """Build next-token labels within one conversation before packing."""
        example = normalize_energon_vlm_sample(sample)
        if not example.images or example.videos or example.audio is not None:
            raise ValueError("Qwen4 image SFT expects images without audio or video.")
        for turn in example.conversation:
            _split_reasoning(turn)
        tokens, targets = self.chat_encoder.render_tokens_and_labels(
            example.conversation, example.tools, add_generation_prompt=False
        )
        visual = self.image_processor(images=example.images, return_tensors="pt")
        grid = visual["image_grid_thw"]
        ids = torch.tensor(tokens, dtype=torch.long)
        image_mask = ids == self.image_token_id
        if image_mask.sum() != len(grid):
            raise ValueError(f"{sample.__key__}: image placeholders and image grids disagree.")
        # Each original image placeholder represents one token per merged patch group.
        repeats = torch.ones_like(ids)
        repeats[image_mask] = grid.prod(dim=1).long() // self.image_processor.merge_size**2
        size = int(repeats.sum())
        if size > self.seq_length:
            raise SkipSample(f"{sample.__key__}: {size} tokens exceed the {self.seq_length} cap.")
        ids = ids.repeat_interleave(repeats)
        trainable = torch.tensor(targets).ne(IGNORE_INDEX) & ~image_mask
        labels, loss_mask = build_shifted_labels_and_loss_mask(
            ids, trainable.repeat_interleave(repeats)
        )
        if not loss_mask.any():
            raise SkipSample(f"{sample.__key__}: no supervised tokens after shifting labels.")
        sequence = QwenVLPreparedSequence(
            row={
                "input_ids": ids,
                "position_ids": torch.arange(size),
                "labels": labels,
                "loss_mask": loss_mask,
            },
            visual_values={"pixel_values": visual["pixel_values"], "image_grid_thw": grid},
        )
        return _ImageSample(sample.__key__, sample.__restore_key__, [sequence])

    @stateless
    def select_samples_to_pack(self, samples: list[_ImageSample]) -> list[list[_ImageSample]]:
        """Pack complete conversations from a worker's current buffer."""
        lengths = [sample.sequences[0].sequence_length for sample in samples]
        return first_fit_decreasing(samples, self.seq_length, item_lengths=lengths)

    @stateless
    def pack_selected_samples(self, samples: list[_ImageSample]) -> _ImageSample:
        """Preserve the order of the tokens, images and grids selected by the packer."""
        return _ImageSample(
            ",".join(sample.__key__ for sample in samples),
            (),
            [sample.sequences[0] for sample in samples],
        )

    @stateless
    def batch(self, samples: list[_ImageSample]) -> dict:
        """Emit a single variable-width THD row for the native VLM forward step."""
        (pack,) = samples
        batch = build_qwen_vl_packed_batch(
            pack.sequences, sequence_length=self.seq_length, pad_to_multiple_of=1
        )
        batch["__key__"] = pack.__key__
        batch["__restore_key__"] = pack.__restore_key__
        return batch
