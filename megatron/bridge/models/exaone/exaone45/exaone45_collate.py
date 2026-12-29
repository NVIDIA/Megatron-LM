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

"""EXAONE 4.5 multimodal SFT collator, registered for ``Exaone4_5_Processor``."""

from collections.abc import Mapping, Sequence
from typing import Any

import torch

from megatron.bridge.data.collators.sequence import prepare_sequence_batch
from megatron.bridge.data.collators.sequence_padding import use_processor_right_padding
from megatron.bridge.data.collators.visual import THW_GRID_VISUAL_KEYS
from megatron.bridge.data.conversation_processing import (
    AssistantMaskBoundaryConfig,
    apply_assistant_labels_to_batch,
    assistant_mask_boundary_config_from_markers,
    chat_template_kwargs_from_example,
    ensure_position_ids,
    get_processor_tokenizer,
    pop_generic_visual_inputs,
    resolve_chat_template_kwargs,
    tokenize_text_without_special_tokens,
)
from megatron.bridge.data.datasets.utils import IGNORE_INDEX
from megatron.bridge.data.token_utils import extract_skipped_token_ids

EXAONE45_ASSISTANT_START = "<|assistant|>\n"
EXAONE45_TURN_END = "<|endofturn|>\n"
EXAONE45_OTHER_ROLE_STARTS = {"system": "<|system|>\n", "user": "<|user|>\n", "tool": "<|tool|>\n"}
EXAONE45_EMPTY_THINK = "<think>\n\n</think>\n\n"
# EXAONE 4.5's Qwen2-VL image processor emits one token per 28x28-pixel block and allows up to
# 4096 tokens per image. SFT keeps the checkpoint's minimum but caps images at 1280 tokens, so a
# high-resolution image (a CORD-v2 receipt reaches about 4080 tokens) leaves room for the
# conversation in the recipes' 4096-token sequences.
EXAONE45_MIN_PIXELS = 4 * 28 * 28
EXAONE45_MAX_PIXELS = 1280 * 28 * 28

_TEXT_ONLY_ROLES = ("assistant", "system")
_IMAGE_SOURCE_KEYS = ("image", "url", "path", "base64")
_VIDEO_SOURCE_KEYS = ("video", "url", "path")


def _normalize_exaone45_example(example: dict[str, Any]) -> dict[str, Any]:
    """Join assistant and system text parts into the strings EXAONE 4.5's chat template expects.

    The template calls ``strip()`` on assistant content and writes a leading system message
    verbatim, so a list of text parts would fail to render or render as its Python repr. The input
    example is left unchanged.
    """
    conversation = example.get("conversation")
    if not isinstance(conversation, list):
        return example

    normalized_conversation = []
    for turn in conversation:
        content = turn.get("content") if isinstance(turn, Mapping) else None
        if isinstance(content, list) and turn.get("role") in _TEXT_ONLY_ROLES:
            if not all(
                isinstance(part, Mapping)
                and part.get("type") == "text"
                and isinstance(part.get("text"), str)
                for part in content
            ):
                raise ValueError(
                    f"EXAONE 4.5 {turn['role']} turns support only text content parts."
                )
            turn = {**turn, "content": "".join(part["text"] for part in content)}
        normalized_conversation.append(turn)
    return {**example, "conversation": normalized_conversation}


def _media_source(part: Mapping[str, Any], keys: Sequence[str]) -> Any:
    for key in keys:
        if part.get(key) is not None:
            return part[key]
    raise ValueError(f"EXAONE 4.5 {part['type']} parts must set one of: {', '.join(keys)}.")


def _exaone45_media(conversation: Sequence[Mapping[str, Any]]) -> tuple[list[Any], list[Any]]:
    """Return a conversation's image and video sources in the order the template renders them."""
    images: list[Any] = []
    videos: list[Any] = []
    for turn in conversation:
        content = turn.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if not isinstance(part, Mapping):
                continue
            if part.get("type") == "image":
                images.append(_media_source(part, _IMAGE_SOURCE_KEYS))
            elif part.get("type") == "video":
                videos.append(_media_source(part, _VIDEO_SOURCE_KEYS))
    return images, videos


def _exaone45_assistant_mask_boundary_config(processor: Any) -> AssistantMaskBoundaryConfig:
    """Build EXAONE 4.5 role boundaries that exclude the empty thinking block from the loss.

    The chat template opens each assistant turn with ``<think>\\n\\n</think>\\n\\n`` when the turn
    carries no reasoning, which is also how the non-thinking generation prompt ends. Training on
    that block would teach the model to close its reasoning immediately in thinking mode. A
    non-empty reasoning block stays supervised.
    """
    tokenizer = get_processor_tokenizer(processor)
    empty_think_tokens = tokenize_text_without_special_tokens(tokenizer, EXAONE45_EMPTY_THINK)
    return assistant_mask_boundary_config_from_markers(
        processor,
        assistant_start=EXAONE45_ASSISTANT_START,
        assistant_end=EXAONE45_TURN_END,
        assistant_end_fallbacks=("<|endofturn|>",),
        role_start_markers=EXAONE45_OTHER_ROLE_STARTS,
        trim_leading_token_sequences=(empty_think_tokens,) if empty_think_tokens else (),
    )


def _reject_truncation_through_media(
    input_ids: torch.Tensor, sequence_length: int | None, media_token_ids: Sequence[int]
) -> None:
    """Raise if truncating rows to ``sequence_length`` would drop image or video placeholders.

    Truncation keeps every image's and video's visual tensors, and the model fills each
    placeholder with one visual feature, so a cut through a media span would leave more features
    than placeholders. A cut that drops only text is allowed.
    """
    if sequence_length is None or sequence_length < 1 or input_ids.size(1) <= sequence_length:
        return
    media_ids = torch.tensor(media_token_ids, dtype=input_ids.dtype, device=input_ids.device)
    cut_media = torch.isin(input_ids[:, sequence_length:], media_ids).any(dim=1)
    rows = torch.nonzero(cut_media, as_tuple=False).flatten().tolist()
    if rows:
        raise ValueError(
            f"Truncating to sequence_length={sequence_length} would cut EXAONE 4.5 image/video "
            f"tokens in rows {rows} while keeping their visual data. Increase sequence_length or "
            "filter overlength samples."
        )


def exaone45_collate_fn(
    examples: list[dict[str, Any]],
    processor: Any,
    *,
    visual_keys: object = None,
    min_pixels: int = EXAONE45_MIN_PIXELS,
    max_pixels: int = EXAONE45_MAX_PIXELS,
    sequence_length: int | None = None,
    pad_to_max_length: bool = False,
    pad_to_multiple_of: int = 128,
    enable_in_batch_packing: bool = False,
    in_batch_packing_pad_to_multiple_of: int = 1,
) -> dict[str, Any]:
    """Collate EXAONE 4.5 conversations and their THW-grid image and video tensors.

    Args:
        examples: Rows with a ``conversation`` in the Hugging Face multimodal chat format. Image
            and video parts hold their source under ``image``/``video``, ``url``, or ``path``.
        processor: The EXAONE 4.5 Hugging Face processor.
        visual_keys: Ignored; accepted because Energon's ``HFTaskEncoder`` always passes it. The
            batch always carries the image and video tensors and THW grids the model reads.
        min_pixels: Minimum image resolution in pixels.
        max_pixels: Maximum image resolution in pixels. Videos keep the processor's configured
            resolution.
        sequence_length: Optional maximum sequence length; longer rows are truncated. A cut through
            an image or video placeholder span raises ``ValueError``.
        pad_to_max_length: On non-packed batches, pad every row to ``sequence_length``.
        pad_to_multiple_of: Non-packed padding multiple.
        enable_in_batch_packing: Pack the microbatch into one MCore THD row.
        in_batch_packing_pad_to_multiple_of: Per-sequence length multiple used when packing.

    Returns:
        A batch with ``input_ids``, ``attention_mask``, ``position_ids``, shifted ``labels`` and
        ``loss_mask`` that cover only assistant turns, and ``visual_inputs`` holding the processor's
        visual tensors.
    """
    del visual_keys
    examples = [_normalize_exaone45_example(example) for example in examples]
    skipped_tokens = extract_skipped_token_ids(processor)
    boundary_config = _exaone45_assistant_mask_boundary_config(processor)

    texts = []
    images: list[Any] = []
    videos: list[Any] = []
    for example in examples:
        texts.append(
            processor.apply_chat_template(
                example["conversation"],
                tokenize=False,
                **resolve_chat_template_kwargs(
                    processor, chat_template_kwargs_from_example(example)
                ),
            )
        )
        example_images, example_videos = _exaone45_media(example["conversation"])
        images.extend(example_images)
        videos.extend(example_videos)

    # The processor fills image and video placeholders in order across the batch, so flat media
    # lists suffice.
    processor_kwargs: dict[str, Any] = {"text": texts, "padding": True, "return_tensors": "pt"}
    if images:
        processor_kwargs["images"] = images
        processor_kwargs["images_kwargs"] = {
            "size": {"shortest_edge": min_pixels, "longest_edge": max_pixels}
        }
    if videos:
        processor_kwargs["videos"] = videos
    with use_processor_right_padding(processor):
        batch = dict(processor(**processor_kwargs))

    ensure_position_ids(batch)
    apply_assistant_labels_to_batch(
        batch, examples, processor, skipped_tokens, boundary_config=boundary_config
    )
    visual_inputs = pop_generic_visual_inputs(batch, THW_GRID_VISUAL_KEYS)
    pad_token_id = getattr(get_processor_tokenizer(processor), "pad_token_id", None)
    if not enable_in_batch_packing:
        # Packing already rejects rows longer than sequence_length.
        _reject_truncation_through_media(
            batch["input_ids"],
            sequence_length,
            (processor.image_token_id, processor.video_token_id),
        )
    prepare_sequence_batch(
        batch,
        sequence_length=sequence_length,
        pad_to_max_length=pad_to_max_length,
        pad_to_multiple_of=pad_to_multiple_of,
        enable_in_batch_packing=enable_in_batch_packing,
        in_batch_packing_pad_to_multiple_of=in_batch_packing_pad_to_multiple_of,
        pad_token_id=0 if pad_token_id is None else int(pad_token_id),
        ignore_index=IGNORE_INDEX,
    )
    batch["visual_inputs"] = visual_inputs
    return batch


__all__ = ["exaone45_collate_fn"]
