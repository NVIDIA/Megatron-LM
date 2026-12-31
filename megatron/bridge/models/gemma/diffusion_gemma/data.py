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

# Adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/80fc68fa221d39099dcd4359751eceabe3778f68/src/megatron/bridge/models/diffusion_gemma/data.py
# Source license: Apache-2.0.

"""DiffusionGemma SFT datasets for MLM's training loop.

MLM's data loader collates with PyTorch's default collate, so each dataset item is already in the
step's batch layout (see ``diffusion_gemma_step``): the prompt left-padded to a multiple of
``pad_to_multiple_of`` and the canvas right-padded to ``canvas_length``. Items of different prompt
widths do not stack, so training uses one example per microbatch (``micro_batch_size=1``).
"""

import json
from copy import deepcopy
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset

from megatron.core.datasets.utils import Split


def _as_long(value: Any) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        return value.long().flatten()
    return torch.tensor(value, dtype=torch.long)


def pad_example(
    example: dict[str, Any], *, pad_token_id: int, canvas_length: int, pad_to_multiple_of: int = 1
) -> dict[str, torch.Tensor]:
    """Lay out one prompt/canvas example in the step's batch layout, without the batch dimension.

    ``input_ids`` is the encoder prompt (including image placeholder tokens) and ``canvas_ids`` the
    EOS-terminated target, at most ``canvas_length`` tokens. The prompt is left-padded to a multiple
    of ``pad_to_multiple_of``; the canvas is right-padded to ``canvas_length``.
    """
    if pad_to_multiple_of < 1:
        raise ValueError("pad_to_multiple_of must be positive")
    prompt = _as_long(example["input_ids"])
    canvas = _as_long(example["canvas_ids"])
    if not 0 < len(canvas) <= canvas_length:
        raise ValueError(f"Each canvas must contain 1..{canvas_length} tokens")
    width = len(prompt) + (-len(prompt)) % pad_to_multiple_of
    input_ids = torch.full((width,), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((width,), dtype=torch.long)
    mm_token_type_ids = torch.zeros((width,), dtype=torch.long)
    input_ids[width - len(prompt) :] = prompt
    attention_mask[width - len(prompt) :] = 1
    if example.get("mm_token_type_ids") is not None:
        mm_token_type_ids[width - len(prompt) :] = _as_long(example["mm_token_type_ids"])
    canvas_ids = torch.full((canvas_length,), pad_token_id, dtype=torch.long)
    canvas_mask = torch.zeros((canvas_length,), dtype=torch.float32)
    canvas_ids[: len(canvas)] = canvas
    canvas_mask[: len(canvas)] = 1
    result = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "position_ids": torch.arange(width),
        "mm_token_type_ids": mm_token_type_ids,
        "canvas_ids": canvas_ids,
        "canvas_mask": canvas_mask,
    }
    if example.get("pixel_values") is not None:
        pixel_values = torch.as_tensor(example["pixel_values"])
        positions = torch.as_tensor(example["image_position_ids"])
        result["pixel_values"] = pixel_values.reshape(-1, *pixel_values.shape[-2:])
        result["image_position_ids"] = positions.reshape(-1, *positions.shape[-2:]).long()
    return result


class MockDiffusionGemmaDataset(Dataset):
    """Synthetic, deterministic DiffusionGemma SFT examples for smoke tests."""

    def __init__(
        self, config: "DiffusionGemmaDataConfig", size: int, offset: int, split: Split = Split.train
    ) -> None:
        self.config = config
        self.size = size
        self.offset = offset
        # MLM's loader reads the split to pick the evaluation micro batch size.
        self.split = split

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        cfg = self.config
        generator = torch.Generator().manual_seed(cfg.seed + self.offset + int(index))
        low, high = cfg.token_range
        text = torch.randint(low, high, (cfg.prompt_length,), generator=generator)
        prompt = [cfg.bos_token_id, *text[: cfg.prompt_length // 2].tolist()]
        example: dict[str, Any] = {}
        if cfg.image_patches_per_side:
            side = cfg.image_patches_per_side
            if side % cfg.pooling_kernel_size:
                raise ValueError("image_patches_per_side must be divisible by pooling_kernel_size")
            soft_tokens = (side // cfg.pooling_kernel_size) ** 2
            prompt += [cfg.boi_token_id, *([cfg.image_token_id] * soft_tokens), cfg.eoi_token_id]
            patch_dim = 3 * cfg.patch_size * cfg.patch_size
            example["pixel_values"] = (
                torch.rand((1, side * side, patch_dim), generator=generator) * 2 - 1
            )
            grid_x, grid_y = torch.meshgrid(torch.arange(side), torch.arange(side), indexing="xy")
            example["image_position_ids"] = torch.stack((grid_x, grid_y), dim=-1).reshape(1, -1, 2)
        prompt += text[cfg.prompt_length // 2 :].tolist()
        prompt_tensor = torch.tensor(prompt, dtype=torch.long)
        example["input_ids"] = prompt_tensor
        if cfg.image_token_id is None:
            example["mm_token_type_ids"] = torch.zeros_like(prompt_tensor)
        else:
            example["mm_token_type_ids"] = (prompt_tensor == cfg.image_token_id).long()
        # A tiny fixed vocabulary of answer "programs" makes overfitting measurable.
        answer_id = int(index) % cfg.num_distinct_answers
        answer_generator = torch.Generator().manual_seed(cfg.seed + 7_919 * answer_id)
        answer = torch.randint(low, high, (cfg.completion_length - 1,), generator=answer_generator)
        example["canvas_ids"] = torch.cat((answer, torch.tensor([cfg.eos_token_id])))
        return pad_example(
            example,
            pad_token_id=cfg.pad_token_id,
            canvas_length=cfg.canvas_length,
            pad_to_multiple_of=cfg.pad_to_multiple_of,
        )


class DiffusionGemmaJSONLDataset(Dataset):
    """Message/image prompts and completions from a JSONL split file.

    Rows are ``{"messages": [...], "completion": "..."}``. Image items contain local ``image`` paths
    relative to the JSONL file. Each completion is split into fixed-length canvases; earlier *clean*
    blocks are appended to the encoder context, and the current and later blocks never enter it.

    Like MLM's GPT datasets, a split shorter than the ``num_samples`` training asks of it repeats
    its blocks up to that many samples, in a new shuffle on each pass over them, so MLM's samplers
    always get a full global microbatch.
    """

    def __init__(
        self,
        path: str,
        *,
        processor: Any,
        config: "DiffusionGemmaDataConfig",
        split: Split = Split.train,
        num_samples: int | None = None,
    ) -> None:
        self.path = Path(path)
        self.processor = processor
        self.config = config
        # MLM's loader reads the split to pick the evaluation micro batch size.
        self.split = split
        self.num_samples = num_samples
        self._pass_orders: dict[int, list[int]] = {}
        self.rows: list[dict[str, Any]] = []
        self.targets: list[torch.Tensor] = []
        self.blocks: list[tuple[int, int]] = []
        eos = processor.tokenizer.eos_token_id
        if eos is None:
            raise ValueError("DiffusionGemma completion tokenizer must have an EOS token")
        with self.path.open() as stream:
            for line_number, line in enumerate(stream, start=1):
                if not line.strip():
                    continue
                row = json.loads(line)
                if not isinstance(row.get("messages"), list) or not isinstance(
                    row.get("completion"), str
                ):
                    raise ValueError(
                        f"{self.path}:{line_number}: expected messages list and completion string"
                    )
                if any(message.get("role") == "assistant" for message in row["messages"][-1:]):
                    raise ValueError("The prompt must end before the assistant completion")
                ids = processor.tokenizer.encode(row["completion"], add_special_tokens=False)
                if not ids or ids[-1] != eos:
                    ids.append(eos)
                row_index = len(self.rows)
                self.rows.append(row)
                self.targets.append(torch.tensor(ids, dtype=torch.long))
                self.blocks.extend(
                    (row_index, offset) for offset in range(0, len(ids), config.canvas_length)
                )
        if not self.blocks:
            raise ValueError(f"No training examples in {self.path}")

    def __len__(self) -> int:
        """Return the number of target blocks (not JSONL rows), or ``num_samples`` if larger."""
        return max(len(self.blocks), self.num_samples or 0)

    def _block(self, index: int) -> tuple[int, int]:
        """The (row, offset) block of sample ``index``.

        A repeated split is a sequence of passes over its blocks, each in its own seeded order. The
        index modulo the block count would instead give every data-parallel rank the same block
        whenever a rank's sampler bucket holds a multiple of the block count.
        """
        count = len(self.blocks)
        if len(self) == count:
            return self.blocks[index]
        pass_index, position = divmod(index, count)
        order = self._pass_orders.get(pass_index)
        if order is None:
            if len(self._pass_orders) >= 64:
                self._pass_orders.clear()
            generator = torch.Generator().manual_seed(self.config.seed * 1_000_003 + pass_index)
            order = torch.randperm(count, generator=generator).tolist()
            self._pass_orders[pass_index] = order
        return self.blocks[order[position]]

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        """Process one CPU example that sees only its earlier target blocks."""
        from PIL import Image

        row_index, offset = self._block(int(index))
        messages = deepcopy(self.rows[row_index]["messages"])
        for message in messages:
            content = message.get("content")
            if not isinstance(content, list):
                continue
            for item in content:
                if item.get("type") == "image":
                    image_path = item.get("image")
                    if not isinstance(image_path, str) or "://" in image_path:
                        raise ValueError(
                            "Dataset image payloads must be local file paths, not remote URLs"
                        )
                    path = Path(image_path)
                    if not path.is_absolute():
                        path = self.path.parent / path
                    with Image.open(path) as image:
                        item["image"] = image.convert("RGB")
        processed = dict(
            self.processor.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=False,
                return_dict=True,
                return_tensors="pt",
            )
        )
        prompt = _as_long(processed["input_ids"])
        prior = self.targets[row_index][:offset]
        prompt = torch.cat((prompt, prior))
        if prompt.numel() > self.config.max_encoder_length:
            raise ValueError(
                f"Encoder context has {prompt.numel()} tokens, exceeding max_encoder_length="
                f"{self.config.max_encoder_length}. Filter or bucket the dataset; targets are never "
                "silently truncated."
            )
        mm = processed.get("mm_token_type_ids", torch.zeros_like(processed["input_ids"]))
        example = {
            "input_ids": prompt,
            "mm_token_type_ids": torch.cat((_as_long(mm), torch.zeros_like(prior))),
            "canvas_ids": self.targets[row_index][offset : offset + self.config.canvas_length],
        }
        for key in ("pixel_values", "image_position_ids"):
            if processed.get(key) is not None:
                example[key] = processed[key]
        return pad_example(
            example,
            pad_token_id=self.processor.tokenizer.pad_token_id,
            canvas_length=self.config.canvas_length,
            pad_to_multiple_of=self.config.pad_to_multiple_of,
        )


@dataclass(kw_only=True)
class DiffusionGemmaDataConfig:
    """DiffusionGemma SFT data: JSONL split files, or synthetic examples without ``train_path``."""

    train_path: str | None = None
    """JSONL file of training rows; without it, training uses synthetic examples."""

    validation_path: str | None = None
    """JSONL file of validation rows, distinct from the training file."""

    test_path: str | None = None
    """JSONL file of test rows, distinct from the training and validation files."""

    hf_processor_path: str | None = None
    """Hugging Face processor whose chat template and tokenizer encode the JSONL rows."""

    canvas_length: int = 256
    """Target tokens per denoised block; each completion is split into blocks of this length."""

    max_encoder_length: int = 8192
    """Longest encoder context (prompt plus earlier clean blocks) a JSONL example may have; longer
    examples raise instead of being truncated."""

    pad_to_multiple_of: int = 8
    """Keeps the attention length a multiple of 8, which TE's fused masked softmax needs; otherwise
    the unfused attention falls back to a slower fp32 softmax."""

    # Synthetic examples.
    prompt_length: int = 32
    """Random text tokens in each synthetic prompt, after its BOS token."""

    completion_length: int = 64
    """Tokens in each synthetic target, including its EOS token; at most ``canvas_length``."""

    num_distinct_answers: int = 4
    """Distinct synthetic targets, cycled over the examples so that overfitting is measurable."""

    token_range: tuple[int, int] = (1_000, 20_000)
    """Half-open range of token ids the synthetic prompts and targets draw from."""

    pad_token_id: int = 0
    """Token id that pads synthetic prompts and canvases."""

    eos_token_id: int = 1
    """Token id that ends each synthetic target."""

    bos_token_id: int = 2
    """Token id that starts each synthetic prompt."""

    image_token_id: int | None = None
    """Placeholder token id of the synthetic image's soft tokens; required with images."""

    boi_token_id: int | None = None
    """Token id that opens the synthetic image; required with images."""

    eoi_token_id: int | None = None
    """Token id that closes the synthetic image; required with images."""

    image_patches_per_side: int = 0
    """Patches along each side of the synthetic image; 0 gives text-only examples."""

    patch_size: int = 16
    """Pixels along each side of a synthetic image patch."""

    pooling_kernel_size: int = 3
    """Patches pooled into one soft token along each side; divides ``image_patches_per_side``."""

    seed: int = 1234
    """Seed of the synthetic examples and of the order in which a repeated JSONL split is reshuffled
    on each pass."""

    def validate(self) -> None:
        """Check lengths, and that real data names a processor and distinct split files."""
        if min(self.canvas_length, self.max_encoder_length, self.pad_to_multiple_of) <= 0:
            raise ValueError("DiffusionGemma canvas, context and padding lengths must be positive")
        if self.canvas_length % self.pad_to_multiple_of:
            raise ValueError("canvas_length must be divisible by pad_to_multiple_of")
        if self.train_path is None:
            if self.validation_path is not None or self.test_path is not None:
                raise ValueError("validation_path and test_path require train_path")
            if not 1 <= self.completion_length <= self.canvas_length:
                raise ValueError("completion_length must be in [1, canvas_length]")
            if self.image_patches_per_side and None in (
                self.image_token_id,
                self.boi_token_id,
                self.eoi_token_id,
            ):
                raise ValueError("image token ids are required for synthetic image examples")
            return
        if self.hf_processor_path is None:
            raise ValueError("JSONL data needs hf_processor_path for the chat template")
        paths = [
            Path(path).resolve()
            for path in (self.train_path, self.validation_path, self.test_path)
            if path
        ]
        if len(set(paths)) != len(paths):
            raise ValueError("Train, validation, and test must use distinct split files")

    def max_sequence_length(self) -> int:
        """Longest joint sequence a microbatch can need: the padded encoder segment plus the clean
        and noisy canvases."""
        if self.train_path is None:
            encoder = 1 + self.prompt_length  # BOS + text
            if self.image_patches_per_side:
                encoder += 2 + (self.image_patches_per_side // self.pooling_kernel_size) ** 2
        else:
            encoder = self.max_encoder_length
        encoder += (-encoder) % self.pad_to_multiple_of
        return encoder + 2 * self.canvas_length

    def build(self, train_val_test_num_samples) -> tuple[Dataset, Dataset | None, Dataset | None]:
        """Build the train, validation and test datasets."""
        self.validate()
        # The validation count is None under full validation, which reads the whole split.
        train_samples, valid_samples, test_samples = train_val_test_num_samples
        if self.train_path is None:
            return (
                MockDiffusionGemmaDataset(self, max(int(train_samples or 0), 1), offset=0),
                MockDiffusionGemmaDataset(
                    self, max(int(valid_samples or 0), 1), offset=10_000_000, split=Split.valid
                ),
                None,
            )
        from transformers import AutoProcessor

        processor = AutoProcessor.from_pretrained(self.hf_processor_path)

        def build_split(path, split, num_samples):
            if path is None:
                return None
            return DiffusionGemmaJSONLDataset(
                path, processor=processor, config=self, split=split, num_samples=num_samples
            )

        return (
            build_split(self.train_path, Split.train, train_samples),
            build_split(self.validation_path, Split.valid, valid_samples),
            build_split(self.test_path, Split.test, test_samples),
        )


def _provider(data_config: DiffusionGemmaDataConfig, train_val_test_num_samples, vp_stage=None):
    return data_config.build(train_val_test_num_samples)


def diffusion_gemma_datasets_provider(data_config: DiffusionGemmaDataConfig):
    """Return MLM's dataset provider for ``data_config``, built on every rank.

    Every tensor and expert parallel rank runs the step on its own batch, so no rank broadcasts.
    """
    provider = partial(_provider, data_config)
    provider.is_distributed = True
    return provider


__all__ = [
    "DiffusionGemmaDataConfig",
    "DiffusionGemmaJSONLDataset",
    "MockDiffusionGemmaDataset",
    "diffusion_gemma_datasets_provider",
    "pad_example",
]
