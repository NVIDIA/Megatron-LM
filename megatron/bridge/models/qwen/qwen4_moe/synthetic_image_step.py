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

"""Forward step that puts one synthetic image into every text sample.

MLM's native pretraining entrypoint builds text datasets only. A recipe that selects
this step still trains the image + text model through that entrypoint: every microbatch
of the text dataset has a fixed span overwritten with an image block, gets the pixels of
a synthetic image, and goes through the shared vision-language step. The vision tower,
the merge of image features into the text embeddings and the multimodal positions then
take part in the forward and backward pass.

The images are synthetic and unrelated to the text, and the loss covers text targets
only. This shows that image + text training runs; it teaches the model nothing about
images. Train on real images with a loader that yields ``visual_inputs`` and
``megatron.training.forward_steps.vlm_step:forward_step``.
"""

from collections.abc import Callable, Iterator, Mapping
from typing import Any

import torch

from megatron.bridge.models.qwen.qwen4_moe.validation.image_text import synthetic_pixel_values
from megatron.training.forward_steps import vlm_step
from megatron.training.global_vars import get_run_config

IMAGE_SIZE = (448, 448)
"""Height and width of every synthetic image, in pixels."""

IMAGE_OFFSET = 16
"""Number of text tokens that stay in front of the image block."""


def add_synthetic_images(sample: Mapping[str, Any], model_config: Any) -> dict[str, Any]:
    """Return a copy of a text microbatch with one image block per sequence.

    The block (vision start, image tokens, vision end) replaces the tokens from
    ``IMAGE_OFFSET`` on, so the sequence length is unchanged. Labels follow the tokens,
    and ``loss_mask`` is cleared wherever the target lies in the block. Each sequence
    gets its own image, seeded by the sum of its text token IDs.

    Args:
        sample: Collated text microbatch with ``tokens``, ``labels`` and ``loss_mask``
            of shape ``[batch, sequence]``.
        model_config: Image + text model config with ``vision_config`` and the vision
            token IDs.

    Returns:
        The microbatch with ``visual_inputs`` (``pixel_values``, ``image_grid_thw``).
    """
    text = sample["tokens"]
    vision = model_config.vision_config
    reserved = [
        model_config.image_token_id,
        model_config.video_token_id,
        model_config.vision_start_token_id,
        model_config.vision_end_token_id,
    ]
    if torch.isin(text, torch.tensor(reserved, device=text.device)).any():
        raise ValueError("The text samples must not already contain vision tokens")

    images = [synthetic_pixel_values(vision, IMAGE_SIZE, int(row.sum())) for row in text]
    grid = images[0][1]
    image_tokens = grid[1] * grid[2] // vision["spatial_merge_size"] ** 2
    block = torch.tensor(
        [model_config.vision_start_token_id]
        + [model_config.image_token_id] * image_tokens
        + [model_config.vision_end_token_id],
        dtype=text.dtype,
        device=text.device,
    )
    end = IMAGE_OFFSET + block.numel()
    if text.ndim != 2 or text.shape[1] <= end:
        raise ValueError(
            f"Sequences of {text.shape[-1]} tokens cannot hold {IMAGE_OFFSET} text tokens, "
            f"a {block.numel()}-token image block and a text target after it"
        )

    tokens, labels, loss_mask = text.clone(), sample["labels"].clone(), sample["loss_mask"].clone()
    tokens[:, IMAGE_OFFSET:end] = block
    # Label j is token j + 1.
    labels[:, IMAGE_OFFSET - 1 : end - 1] = block
    loss_mask[:, IMAGE_OFFSET - 1 : end - 1] = 0
    return {
        **sample,
        "tokens": tokens,
        "labels": labels,
        "loss_mask": loss_mask,
        "visual_inputs": {
            "pixel_values": torch.cat([rows for rows, _ in images]),
            "image_grid_thw": torch.tensor([grid] * len(images)),
        },
    }


class _WithSyntheticImages:
    """The next text microbatch of ``samples`` with synthetic images, on every ``next()``.

    MLM's training loop hands the step an object that supports ``next()`` only.
    """

    def __init__(self, samples: Iterator, model_config: Any) -> None:
        self.samples = samples
        self.model_config = model_config

    def __next__(self) -> dict[str, Any]:
        return add_synthetic_images(next(self.samples), self.model_config)


def forward_step(
    data_iterator: Iterator | None, model: torch.nn.Module, return_schedule_plan: bool = False
) -> tuple[Any, Callable]:
    """Run the shared vision-language step on a text microbatch that gains synthetic images.

    Args:
        data_iterator: Iterator over collated text microbatches on this rank.
        model: The image + text model.
        return_schedule_plan: Passed through to the vision-language step.

    Returns:
        The model output and the masked next-token loss callback of the vision-language step.
    """
    samples = data_iterator
    if samples is not None:
        samples = _WithSyntheticImages(data_iterator, get_run_config().model)
    return vlm_step.forward_step(samples, model, return_schedule_plan)
