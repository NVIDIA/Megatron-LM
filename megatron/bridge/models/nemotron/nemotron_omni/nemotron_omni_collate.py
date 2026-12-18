# Ported from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/c935cf1354b6b5e953b5fddc2d031e6237374be6/src/megatron/bridge/models/nemotron_omni/data/collate_fn.py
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

"""Collator for the Nemotron Omni processor that Nemotron-3 Nano Omni checkpoints ship.

The direct Hugging Face SFT dataset selects ``nemotron_omni_vlm_collate_fn`` through
``megatron.bridge.data.collators.registry`` by processor type. It builds the processor-expanded
sequence that the Nemotron Omni model consumes: one image placeholder per projected feature,
dynamic-resolution image patches with their sizes, and assistant-only loss masks.

Differences from Megatron Bridge's collator:

- Bridge's deprecated LLaVA collapse/expand contract is not ported; Megatron-LM has only the
  expanded-sequence model.
- Decoding video files or URLs is not ported; temporal video collation takes decoded frames.
- ``nemotron_omni_vlm_collate_fn`` hands the model inputs to MLM's VLM step in
  ``visual_inputs``.
- A ``sequence_length`` cut that would remove media placeholders raises ``ValueError``. Bridge
  returns the batch with all its media, which the model's media merge then rejects.
"""

from __future__ import annotations

import copy
import tempfile
from collections.abc import Mapping, Sequence
from typing import Any, Literal

import numpy as np
import torch
from transformers.video_utils import VideoMetadata

from megatron.bridge.data.collators.sequence import prepare_sequence_batch
from megatron.bridge.data.collators.sequence_padding import use_processor_right_padding
from megatron.bridge.data.conversation_processing import (
    AssistantMaskBoundaryConfig,
    assistant_mask_boundary_config_from_markers,
    build_assistant_loss_mask,
    chat_template_kwargs_from_example,
)
from megatron.bridge.data.datasets.utils import IGNORE_INDEX
from megatron.bridge.data.token_utils import extract_skipped_token_ids
from megatron.bridge.data.visual_inputs import GenericVisualInputs
from megatron.bridge.models.nemotron.nemotron_omni.nemotron_omni_utils import (
    COMPACT_IMAGE_PLACEHOLDER,
    patchify_temporal_frame,
    processor_patchify_temporal_frames,
    temporal_model_frames,
    temporal_tubelet_feature_counts,
    temporal_video_frame_labels,
)

CHATML_ASSISTANT_START = "<|im_start|>assistant\n"
CHATML_ASSISTANT_END = "<|im_end|>\n"
CHATML_OTHER_ROLE_STARTS = {
    role: f"<|im_start|>{role}\n" for role in ("system", "developer", "user", "tool")
}
VISION_FRAME_SIZE = 512
PIXEL_SHUFFLE_FACTOR = 2
_NEMOTRON_OMNI_VISUAL_KEYS = ("pixel_values",)
_RESERVED_MEDIA_TEXT = {"<image>": "image", "<so_embedding>": "sound"}


def _build_padded_assistant_loss_masks(
    examples: Sequence[Mapping[str, Any]],
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    processor: Any,
    skipped_tokens: torch.Tensor,
    *,
    boundary_config: AssistantMaskBoundaryConfig,
) -> torch.Tensor:
    """Build assistant loss masks without treating batch padding as message boundaries."""
    if input_ids.dim() != 2 or attention_mask.shape != input_ids.shape:
        raise ValueError(
            "Nemotron Omni assistant masking expects matching 2D input_ids and attention_mask."
        )

    loss_masks = []
    for example, token_row, attention_row in zip(examples, input_ids, attention_mask, strict=True):
        active_positions = attention_row.to(dtype=torch.bool)
        active_mask = build_assistant_loss_mask(
            example,
            token_row[active_positions],
            processor,
            skipped_tokens,
            boundary_config=boundary_config,
        ).to(dtype=torch.int)
        padded_mask = torch.zeros_like(token_row, dtype=torch.int)
        padded_mask[active_positions] = active_mask
        loss_masks.append(padded_mask)
    return torch.stack(loss_masks)


def _validate_nemotron_omni_visual_keys(visual_keys: object = None) -> None:
    """Validate the model-owned visual input contract retained for API compatibility."""
    if visual_keys is None:
        return
    if isinstance(visual_keys, str):
        requested_keys = (visual_keys,)
    else:
        try:
            requested_keys = tuple(visual_keys)
        except TypeError as error:
            raise ValueError(
                "Nemotron Omni visual_keys must contain only 'pixel_values'."
            ) from error
    if requested_keys != _NEMOTRON_OMNI_VISUAL_KEYS:
        raise ValueError(
            "Nemotron Omni owns its visual input contract; visual_keys must be exactly "
            "('pixel_values',)."
        )


def _validate_reserved_media_text(examples: Sequence[Mapping[str, Any]]) -> None:
    """Reject raw text that collides with processor-owned media placeholders."""
    for row_index, example in enumerate(examples):
        for turn in example["conversation"]:
            content = turn.get("content")
            if isinstance(content, str):
                text_parts = (content,)
            elif isinstance(content, list):
                text_parts = tuple(
                    str(item.get("text", ""))
                    for item in content
                    if isinstance(item, Mapping) and item.get("type") == "text"
                ) + tuple(item for item in content if isinstance(item, str))
            else:
                continue
            for text_part in text_parts:
                for placeholder, modality in _RESERVED_MEDIA_TEXT.items():
                    if placeholder in text_part:
                        raise ValueError(
                            f"Nemotron Omni row {row_index} contains reserved {modality} "
                            "placeholder "
                            f"{placeholder!r} as text; provide media through structured content "
                            "instead."
                        )


def _pad_text_rows(
    rows: Sequence[torch.Tensor], *, pad_token_id: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Right-pad unbatched token rows without deriving padding from token values."""
    if not rows:
        raise ValueError("Nemotron Omni collation requires at least one example.")
    max_length = max(int(row.numel()) for row in rows)
    input_ids = torch.full((len(rows), max_length), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((len(rows), max_length), dtype=torch.long)
    for row_index, row in enumerate(rows):
        row = row.to(dtype=torch.long).flatten()
        input_ids[row_index, : row.numel()] = row
        attention_mask[row_index, : row.numel()] = 1
    return input_ids, attention_mask


def _pil_images(payload: Any) -> list[Any]:
    """Normalize one image/frame payload to a flat list of PIL images."""
    if payload is None:
        return []
    if isinstance(payload, torch.Tensor):
        from PIL import Image

        if payload.dim() == 4:
            return [Image.fromarray(_tensor_image_to_uint8(image)) for image in payload]
        if payload.dim() == 3:
            return [Image.fromarray(_tensor_image_to_uint8(payload))]
        raise ValueError(
            f"Image tensors must have shape [C,H,W] or [N,C,H,W], got {tuple(payload.shape)}."
        )
    if isinstance(payload, (list, tuple)):
        result: list[Any] = []
        for item in payload:
            result.extend(_pil_images(item))
        return result
    return [payload]


def _tensor_image_to_uint8(image: torch.Tensor) -> np.ndarray:
    """Convert one CHW image tensor in either [0, 1] or [0, 255] range to uint8."""
    array = image.detach().cpu().permute(1, 2, 0).numpy().astype(np.float32)
    if array.size and array.min() >= 0 and array.max() <= 1:
        array *= 255
    return array.clip(0, 255).astype(np.uint8)


def _decode_video_path(
    path: str, *, video_fps: float, video_nframes: int
) -> tuple[list[Any], VideoMetadata]:
    # Megatron Bridge decodes video files and URLs with decord and its URL fetcher, which are not
    # ported. Megatron-LM's direct Hugging Face dataset never enables temporal video collation.
    del video_fps, video_nframes
    raise NotImplementedError(
        f"Decoding video files or URLs ({path!r}) is not supported; pass decoded frames instead."
    )


def _video_frames(
    payload: Any, *, video_fps: float, video_nframes: int
) -> tuple[list[Any], VideoMetadata]:
    """Decode raw/path video payloads or flatten already-decoded frame payloads."""
    if isinstance(payload, (bytes, bytearray)):
        with tempfile.NamedTemporaryFile(suffix=".mp4") as temporary_video:
            temporary_video.write(payload)
            temporary_video.flush()
            return _decode_video_path(
                temporary_video.name, video_fps=video_fps, video_nframes=video_nframes
            )
    if isinstance(payload, str):
        return _decode_video_path(payload, video_fps=video_fps, video_nframes=video_nframes)
    frames = _pil_images(payload)
    source_fps = video_fps if video_fps > 0 else None
    return frames, VideoMetadata(
        total_num_frames=len(frames),
        fps=source_fps,
        duration=(len(frames) / source_fps) if source_fps else None,
        frames_indices=list(range(len(frames))),
    )


def _patchify_frame(frame: Any, *, height: int, width: int, patch_dim: int) -> torch.Tensor:
    """Apply the public normalization kernel on MCore's square temporal canvas.

    The public HF processor preserves video aspect ratio, but pinned MCore's
    temporal path currently stacks tubelets and pixel-shuffles them as a common
    square grid. Until MCore supports ragged non-square tubelets, Bridge keeps
    the required 512-square compatibility canvas while matching HF's
    antialiased bicubic interpolation and RADIO normalization.
    """
    _pixel_shuffled_token_count(height=height, width=width, patch_dim=patch_dim)
    return patchify_temporal_frame(frame, height=height, width=width, patch_dim=patch_dim)


def _pixel_shuffled_token_count(*, height: int, width: int, patch_dim: int) -> int:
    """Return RADIO tokens after the model's fixed 2x2 spatial pixel shuffle."""
    if patch_dim < 1 or height % patch_dim or width % patch_dim:
        raise ValueError(f"Image {height}x{width} is not divisible by patch_dim={patch_dim}.")
    patch_rows, patch_cols = height // patch_dim, width // patch_dim
    if patch_rows % PIXEL_SHUFFLE_FACTOR or patch_cols % PIXEL_SHUFFLE_FACTOR:
        raise ValueError(
            f"Image {height}x{width} produces a {patch_rows}x{patch_cols} patch grid, which is not "
            "divisible "
            f"by the {PIXEL_SHUFFLE_FACTOR}x{PIXEL_SHUFFLE_FACTOR} vision pixel shuffle."
        )
    return (patch_rows // PIXEL_SHUFFLE_FACTOR) * (patch_cols // PIXEL_SHUFFLE_FACTOR)


def _join_content_parts(parts: Sequence[str]) -> str:
    """Separate structured parts without duplicating source-owned newlines."""
    rendered: list[str] = []
    for index, part in enumerate(parts):
        # Energon preserves the newline after a literal <image>/<video> marker
        # in its text part. Keep that separator (and intentional blank lines).
        if index and not parts[index - 1].endswith("\n") and not part.startswith("\n"):
            rendered.append("\n")
        rendered.append(part)
    return "".join(rendered)


def _render_text_conversation(example: Mapping[str, Any]) -> tuple[list[dict[str, Any]], list[Any]]:
    """Replace structured image parts with literal placeholders in source order."""
    conversation: list[dict[str, Any]] = []
    images: list[Any] = []
    for turn in example["conversation"]:
        turn_copy = copy.deepcopy(turn)
        content = turn_copy.get("content")
        if isinstance(content, list):
            text_parts: list[str] = []
            for item in content:
                if isinstance(item, Mapping) and item.get("type") == "image":
                    image = item.get("image", item.get("path"))
                    if image is None:
                        raise ValueError(
                            "Nemotron Omni image content must provide 'image' or 'path'."
                        )
                    text_parts.append("<image>")
                    images.extend(_pil_images(image))
                elif isinstance(item, Mapping) and item.get("type") == "text":
                    text_parts.append(str(item.get("text", "")))
                elif isinstance(item, str):
                    text_parts.append(item)
            turn_copy["content"] = _join_content_parts(text_parts)
        elif content is not None and not isinstance(content, str):
            turn_copy["content"] = str(content)
        conversation.append(turn_copy)
    return conversation, images


def _prepare_temporal_rows(
    examples: Sequence[Mapping[str, Any]],
    processor: Any,
    *,
    temporal_patch_size: int,
    video_fps: float,
    video_nframes: int,
    patch_dim: int,
    temporal_video_resize_mode: Literal["fixed_512", "processor"],
) -> tuple[dict[str, Any], list[dict[str, Any]], torch.Tensor, list[int]]:
    """Build row-local temporal prompts and one packed all-frame vision tensor."""
    if temporal_patch_size < 1:
        raise ValueError("temporal_patch_size must be at least 1.")
    if temporal_video_resize_mode not in ("fixed_512", "processor"):
        raise ValueError(
            "temporal_video_resize_mode must be either 'fixed_512' or 'processor', "
            f"got {temporal_video_resize_mode!r}."
        )
    frame_height = frame_width = VISION_FRAME_SIZE
    token_rows: list[torch.Tensor] = []
    mask_examples: list[dict[str, Any]] = []
    all_patches: list[torch.Tensor] = []
    all_sizes: list[list[int]] = []
    all_num_frames: list[int] = []
    placeholder_counts: list[int] = []

    for example in examples:
        conversation: list[dict[str, Any]] = []
        row_placeholder_count = 0
        for turn in example["conversation"]:
            turn_copy = copy.deepcopy(turn)
            content = turn_copy.get("content")
            if isinstance(content, list):
                text_parts: list[str] = []
                for item in content:
                    if isinstance(item, Mapping) and item.get("type") == "image":
                        image = item.get("image", item.get("path"))
                        images = _pil_images(image)
                        if len(images) != 1:
                            raise ValueError(
                                "Each Nemotron Omni image content part must resolve to exactly one "
                                "image."
                            )
                        image = images[0]
                        text_parts.append(COMPACT_IMAGE_PLACEHOLDER)
                        all_patches.append(
                            _patchify_frame(
                                image, height=frame_height, width=frame_width, patch_dim=patch_dim
                            )
                        )
                        all_sizes.append([frame_height, frame_width])
                        all_num_frames.append(1)
                        row_placeholder_count += 1
                    elif isinstance(item, Mapping) and item.get("type") == "video":
                        payload = item.get("video", item.get("path"))
                        frames, video_metadata = _video_frames(
                            payload, video_fps=video_fps, video_nframes=video_nframes
                        )
                        if not frames:
                            raise ValueError(
                                "Nemotron Omni temporal video content decoded to zero frames."
                            )
                        video_lines: list[str] = []
                        frame_labels = temporal_video_frame_labels(
                            len(frames),
                            temporal_patch_size=temporal_patch_size,
                            source_fps=video_metadata.fps,
                            frame_indices=video_metadata.frames_indices,
                        )
                        for label in frame_labels:
                            video_lines.append(label + COMPACT_IMAGE_PLACEHOLDER)
                            row_placeholder_count += 1
                        text_parts.append("\n".join(video_lines))
                        model_frames = temporal_model_frames(frames, temporal_patch_size)
                        if temporal_video_resize_mode == "processor":
                            packed_frames, frame_sizes = processor_patchify_temporal_frames(
                                model_frames,
                                image_processor=processor.image_processor,
                                patch_dim=patch_dim,
                            )
                            all_patches.append(packed_frames.squeeze(0))
                            all_sizes.extend(frame_sizes.tolist())
                        else:
                            all_patches.extend(
                                _patchify_frame(
                                    frame,
                                    height=frame_height,
                                    width=frame_width,
                                    patch_dim=patch_dim,
                                )
                                for frame in model_frames
                            )
                            all_sizes.extend([[frame_height, frame_width]] * len(model_frames))
                        all_num_frames.append(len(model_frames))
                    elif isinstance(item, Mapping) and item.get("type") == "text":
                        text_parts.append(str(item.get("text", "")))
                    elif isinstance(item, str):
                        text_parts.append(item)
                turn_copy["content"] = _join_content_parts(text_parts)
            elif content is not None and not isinstance(content, str):
                turn_copy["content"] = str(content)
            conversation.append(turn_copy)

        prompt = processor.tokenizer.apply_chat_template(
            conversation,
            tokenize=False,
            add_generation_prompt=False,
            **chat_template_kwargs_from_example(example),
        )
        audio_token = getattr(processor.tokenizer, "audio_token", "<so_embedding>")
        prompt = prompt.replace("<|audio_1|>", audio_token)
        with use_processor_right_padding(processor):
            output = processor.tokenizer(
                [prompt], padding=False, truncation=False, return_tensors=None
            )
        token_rows.append(torch.as_tensor(output["input_ids"][0], dtype=torch.long))
        mask_example = dict(example)
        mask_example["conversation"] = conversation
        mask_examples.append(mask_example)
        placeholder_counts.append(row_placeholder_count)

    pad_token_id = processor.tokenizer.pad_token_id
    if pad_token_id is None:
        pad_token_id = processor.tokenizer.eos_token_id or 0
    input_ids, attention_mask = _pad_text_rows(token_rows, pad_token_id=int(pad_token_id))
    num_image_tiles = torch.tensor(
        [1 for count in placeholder_counts for _ in range(count)], dtype=torch.int
    )
    batch: dict[str, Any] = {"input_ids": input_ids, "attention_mask": attention_mask}
    if all_patches:
        batch["visual_inputs"] = GenericVisualInputs(
            pixel_values=torch.cat(all_patches, dim=0).unsqueeze(0).to(torch.bfloat16).contiguous()
        )
        batch["imgs_sizes"] = torch.tensor(all_sizes, dtype=torch.long)
        batch["num_frames"] = torch.tensor(all_num_frames, dtype=torch.long)
        batch["num_image_tiles"] = num_image_tiles
    else:
        batch["visual_inputs"] = None
    return (batch, mask_examples, num_image_tiles.to(dtype=torch.long), placeholder_counts)


def _prepare_standard_rows(
    examples: Sequence[Mapping[str, Any]], processor: Any
) -> tuple[dict[str, Any], list[dict[str, Any]], torch.Tensor | None, list[int]]:
    """Use the HF processor for text/images while preserving row ownership."""
    text_conversations: list[list[dict[str, Any]]] = []
    images_per_example: list[list[Any]] = []
    mask_examples: list[dict[str, Any]] = []
    for example in examples:
        conversation, images = _render_text_conversation(example)
        text_conversations.append(conversation)
        images_per_example.append(images)
        mask_example = dict(example)
        mask_example["conversation"] = conversation
        mask_examples.append(mask_example)

    prompts = [
        processor.tokenizer.apply_chat_template(
            conversation,
            tokenize=False,
            add_generation_prompt=False,
            **chat_template_kwargs_from_example(example),
        )
        for example, conversation in zip(examples, text_conversations, strict=True)
    ]
    audio_token = getattr(processor.tokenizer, "audio_token", "<so_embedding>")
    prompts = [prompt.replace("<|audio_1|>", audio_token) for prompt in prompts]
    all_images = [image for images in images_per_example for image in images]

    if not all_images:
        with use_processor_right_padding(processor):
            batch = processor.tokenizer(
                prompts,
                padding=processor.tokenizer.pad_token is not None,
                truncation=False,
                return_tensors="pt",
            )
        batch = dict(batch)
        batch.setdefault("attention_mask", torch.ones_like(batch["input_ids"], dtype=torch.long))
        return batch, mask_examples, None, [0] * len(examples)

    with use_processor_right_padding(processor):
        per_example = [
            processor(
                text=[prompt],
                images=images or None,
                padding=False,
                truncation=False,
                return_tensors=None,
            )
            for prompt, images in zip(prompts, images_per_example, strict=True)
        ]
    token_rows = [
        torch.as_tensor(output["input_ids"][0], dtype=torch.long) for output in per_example
    ]
    pad_token_id = processor.tokenizer.pad_token_id
    if pad_token_id is None:
        pad_token_id = processor.tokenizer.eos_token_id or 0
    input_ids, attention_mask = _pad_text_rows(token_rows, pad_token_id=int(pad_token_id))
    pixel_values: list[torch.Tensor] = []
    for output in per_example:
        values = output.get("pixel_values")
        if isinstance(values, list):
            pixel_values.extend(torch.as_tensor(value) for value in values)
        elif torch.is_tensor(values) and values.dim() == 4:
            pixel_values.extend(values.unbind(0))
        elif torch.is_tensor(values) and values.dim() == 3:
            pixel_values.append(values)
    batch = {"input_ids": input_ids, "attention_mask": attention_mask, "pixel_values": pixel_values}
    num_tiles = torch.ones(len(pixel_values), dtype=torch.long)
    return batch, mask_examples, num_tiles, [len(images) for images in images_per_example]


def _audio_waveform(
    example: Mapping[str, Any], *, target_sampling_rate: int = 16000
) -> np.ndarray | None:
    from megatron.bridge.models.nemotron.nemotron_omni.nemotron_omni_utils import load_audio

    if example.get("audio_path") is not None:
        return load_audio(str(example["audio_path"]), target_sr=target_sampling_rate)
    audio = example.get("audio")
    if audio is None:
        return None
    sampling_rate = target_sampling_rate
    if isinstance(audio, Mapping):
        sampling_rate = int(audio.get("sampling_rate", target_sampling_rate))
        audio = audio.get("array")
    elif isinstance(audio, tuple) and len(audio) == 2:
        audio, sampling_rate = audio
    if isinstance(audio, torch.Tensor):
        audio = audio.detach().cpu().numpy()
    waveform = np.asarray(audio, dtype=np.float32)
    if waveform.ndim > 1:
        waveform = waveform.mean(axis=-1)
    if sampling_rate != target_sampling_rate:
        import librosa

        waveform = librosa.resample(waveform, orig_sr=sampling_rate, target_sr=target_sampling_rate)
    return waveform.astype(np.float32)


def _add_audio_inputs(
    batch: dict[str, Any],
    examples: Sequence[Mapping[str, Any]],
    processor: Any,
    *,
    max_audio_duration: float,
    num_mel_bins: int,
) -> list[list[int]]:
    """Extract audio features and align each row's sound placeholder count."""
    from megatron.bridge.models.nemotron.nemotron_omni.nemotron_omni_utils import (
        compute_mel_features_with_length,
    )

    waveforms = [_audio_waveform(example) for example in examples]
    if not any(waveform is not None for waveform in waveforms):
        return [[] for _ in examples]
    if not all(waveform is not None for waveform in waveforms):
        raise ValueError(
            "Nemotron Omni collation does not support mixing audio and no-audio samples."
        )

    mel_features: list[torch.Tensor] = []
    valid_lengths: list[int] = []
    token_counts: list[int] = []
    for example, waveform in zip(examples, waveforms, strict=True):
        assert waveform is not None
        duration = float(example.get("max_audio_duration", max_audio_duration))
        waveform = waveform[: int(duration * 16000)]
        mel, valid_length = compute_mel_features_with_length(
            waveform, sampling_rate=16000, num_mel_bins=num_mel_bins
        )
        mel_features.append(mel)
        valid_lengths.append(valid_length)
        token_length = valid_length
        for _ in range(3):
            token_length = (token_length + 1) // 2
        token_counts.append(max(1, token_length))

    sound_token_id = processor.tokenizer.convert_tokens_to_ids("<so_embedding>")
    sound_start_id = processor.tokenizer.convert_tokens_to_ids("<so_start>")
    sound_end_id = processor.tokenizer.convert_tokens_to_ids("<so_end>")
    image_end_id = processor.tokenizer.convert_tokens_to_ids("</img>")
    rows: list[torch.Tensor] = []
    for row_index, token_count in enumerate(token_counts):
        row_length = int(batch["attention_mask"][row_index].sum().item())
        row = batch["input_ids"][row_index, :row_length]
        sound_positions = torch.where(row == sound_token_id)[0]
        if sound_positions.numel() > 0:
            if sound_positions.numel() > 1 and not bool(
                torch.all(sound_positions[1:] == sound_positions[:-1] + 1)
            ):
                raise ValueError(
                    "Nemotron Omni supports one contiguous audio placeholder block per sample; "
                    f"row {row_index} contains disjoint <so_embedding> runs."
                )
            first_position = int(sound_positions[0].item())
            last_position = int(sound_positions[-1].item()) + 1
            has_start = first_position > 0 and int(row[first_position - 1].item()) == sound_start_id
            has_end = last_position < row.numel() and int(row[last_position].item()) == sound_end_id
            if has_start != has_end:
                raise ValueError(
                    "Nemotron Omni audio placeholders must have both <so_start> and <so_end> "
                    "delimiters or neither."
                )
            replacement = torch.tensor(
                (
                    ([sound_token_id] * token_count)
                    if has_start
                    else [sound_start_id, *([sound_token_id] * token_count), sound_end_id]
                ),
                dtype=row.dtype,
                device=row.device,
            )
            row = torch.cat((row[:first_position], replacement, row[last_position:]))
        else:
            image_end_positions = torch.where(row == image_end_id)[0]
            insertion = (
                int(image_end_positions[-1].item()) + 1
                if image_end_positions.numel()
                else min(1, row.numel())
            )
            sound_block = torch.tensor(
                [sound_start_id, *([sound_token_id] * token_count), sound_end_id],
                dtype=row.dtype,
                device=row.device,
            )
            row = torch.cat((row[:insertion], sound_block, row[insertion:]))
        rows.append(row)

    pad_token_id = processor.tokenizer.pad_token_id
    if pad_token_id is None:
        pad_token_id = processor.tokenizer.eos_token_id or 0
    batch["input_ids"], batch["attention_mask"] = _pad_text_rows(
        rows, pad_token_id=int(pad_token_id)
    )
    max_mel_length = max(int(mel.shape[0]) for mel in mel_features)
    sound_clips = torch.zeros(len(mel_features), max_mel_length, num_mel_bins)
    for row_index, mel in enumerate(mel_features):
        sound_clips[row_index, : mel.shape[0]] = mel
    batch["sound_clips"] = sound_clips
    batch["sound_length"] = torch.tensor(valid_lengths, dtype=torch.long)
    return [[token_count] for token_count in token_counts]


def _adjust_image_placeholders(
    batch: dict[str, Any], loss_mask: torch.Tensor, processor: Any, num_tiles: torch.Tensor | None
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    from megatron.bridge.models.nemotron.nemotron_omni.nemotron_omni_utils import (
        adjust_image_tokens,
    )

    image_start_id = processor.tokenizer.convert_tokens_to_ids("<img>")
    image_end_id = processor.tokenizer.convert_tokens_to_ids("</img>")
    attention_mask = batch.get("attention_mask")
    if attention_mask is None:
        attention_mask = torch.ones_like(batch["input_ids"], dtype=torch.long)
    aligned = {
        "input_ids": batch["input_ids"],
        "loss_mask": loss_mask,
        "attention_mask": attention_mask,
    }
    if not bool((batch["input_ids"] == image_start_id).any()):
        return aligned, loss_mask
    if num_tiles is None:
        raise ValueError(
            "Image-bearing Nemotron Omni batches require one tile count per image placeholder."
        )
    pad_token_id = processor.tokenizer.pad_token_id
    if pad_token_id is None:
        pad_token_id = processor.tokenizer.eos_token_id or 0
    adjusted = adjust_image_tokens(
        aligned,
        num_tiles,
        image_start_id,
        image_end_id,
        padding_values={"input_ids": int(pad_token_id), "loss_mask": 0, "attention_mask": 0},
    )
    return adjusted, adjusted["loss_mask"]


def _owned_media_positions(
    token_row: torch.Tensor,
    *,
    start_token_id: int,
    end_token_id: int,
    placeholder_token_id: int,
    expected_token_counts: Sequence[int],
    modality: str,
) -> torch.Tensor:
    """Validate processor-owned media groups and return their placeholder positions."""
    owned_positions = torch.zeros_like(token_row, dtype=torch.bool)
    actual_token_counts: list[int] = []
    inside_group = False
    current_token_count = 0
    for position, token_id_tensor in enumerate(token_row):
        token_id = int(token_id_tensor.item())
        if token_id == start_token_id:
            if inside_group:
                raise ValueError(f"Nemotron Omni {modality} delimiters must be non-nested.")
            inside_group = True
            current_token_count = 0
        elif token_id == end_token_id:
            if not inside_group:
                raise ValueError(f"Nemotron Omni {modality} delimiters must be balanced.")
            actual_token_counts.append(current_token_count)
            inside_group = False
        elif token_id == placeholder_token_id:
            if not inside_group:
                raise ValueError(
                    f"Nemotron Omni reserved {modality} placeholder occurs outside a structured "
                    "media span."
                )
            owned_positions[position] = True
            current_token_count += 1
    if inside_group:
        raise ValueError(f"Nemotron Omni {modality} delimiters must be balanced.")

    expected = [int(count) for count in expected_token_counts]
    if actual_token_counts != expected:
        raise ValueError(
            f"Nemotron Omni {modality} placeholders do not match structured media: "
            f"expected per-item token counts {expected}, got {actual_token_counts}."
        )
    return owned_positions


def _split_media_token_counts(
    token_counts: torch.Tensor | Sequence[int], groups_per_row: Sequence[int], *, modality: str
) -> list[list[int]]:
    """Split flattened per-media token counts back into their structured rows."""
    flattened = torch.as_tensor(token_counts, dtype=torch.long).flatten().tolist()
    if sum(groups_per_row) != len(flattened):
        raise ValueError(
            f"Nemotron Omni {modality} metadata has {len(flattened)} items for "
            f"{sum(groups_per_row)} structured media spans."
        )
    rows: list[list[int]] = []
    offset = 0
    for group_count in groups_per_row:
        rows.append(flattened[offset : offset + group_count])
        offset += group_count
    return rows


def _build_media_token_validity_mask(
    batch: Mapping[str, Any],
    processor: Any,
    *,
    image_token_counts: Sequence[Sequence[int]],
    sound_token_counts: Sequence[Sequence[int]],
) -> torch.Tensor:
    """Validate reserved placeholders and mark processor-owned media anchors."""
    input_ids = batch["input_ids"]
    attention_mask = batch.get("attention_mask")
    if not isinstance(input_ids, torch.Tensor) or input_ids.dim() != 2:
        raise ValueError("Nemotron Omni media ownership expects 2D input_ids.")
    if attention_mask is not None and (
        not isinstance(attention_mask, torch.Tensor) or attention_mask.shape != input_ids.shape
    ):
        raise ValueError(
            "Nemotron Omni media ownership requires attention_mask to match input_ids."
        )

    if len(image_token_counts) != input_ids.size(0) or len(sound_token_counts) != input_ids.size(0):
        raise ValueError("Nemotron Omni media ownership requires one metadata entry per input row.")

    validity_mask = torch.zeros_like(input_ids, dtype=torch.bool)
    active_mask = (
        attention_mask.to(dtype=torch.bool)
        if attention_mask is not None
        else torch.ones_like(validity_mask)
    )
    modalities = {
        "image": (
            processor.tokenizer.convert_tokens_to_ids("<img>"),
            processor.tokenizer.convert_tokens_to_ids("</img>"),
            processor.tokenizer.convert_tokens_to_ids("<image>"),
            image_token_counts,
        ),
        "sound": (
            processor.tokenizer.convert_tokens_to_ids("<so_start>"),
            processor.tokenizer.convert_tokens_to_ids("<so_end>"),
            processor.tokenizer.convert_tokens_to_ids("<so_embedding>"),
            sound_token_counts,
        ),
    }
    for row_index, (token_row, row_active_mask) in enumerate(
        zip(input_ids, active_mask, strict=True)
    ):
        active_positions = torch.where(row_active_mask)[0]
        active_tokens = token_row[active_positions]
        for modality, (
            start_token_id,
            end_token_id,
            placeholder_token_id,
            expected_counts,
        ) in modalities.items():
            owned_active_positions = _owned_media_positions(
                active_tokens,
                start_token_id=start_token_id,
                end_token_id=end_token_id,
                placeholder_token_id=placeholder_token_id,
                expected_token_counts=expected_counts[row_index],
                modality=modality,
            )
            validity_mask[row_index, active_positions[owned_active_positions]] = True
    return validity_mask


def _reject_truncated_media_tokens(
    batch: Mapping[str, Any], processor: Any, *, sequence_length: int | None
) -> None:
    """Reject a ``sequence_length`` cut that would drop media tokens but keep their media.

    Truncation shortens only the token-aligned tensors. The image patches, video tubelets and
    sound clips stay whole, so the model's media merge would find fewer placeholders than
    projected features.
    """
    input_ids = batch["input_ids"]
    # Only a valid sequence_length below the batch width truncates; the shared padding helper
    # rejects invalid values.
    if sequence_length is None or not 0 < sequence_length < input_ids.size(1):
        return
    # The model merges media at its image and sound placeholders where the validity mask is set.
    media_token_ids = torch.tensor(
        [
            processor.tokenizer.convert_tokens_to_ids("<image>"),
            processor.tokenizer.convert_tokens_to_ids("<so_embedding>"),
        ],
        dtype=input_ids.dtype,
        device=input_ids.device,
    )
    media_tokens = torch.isin(input_ids, media_token_ids) & batch["media_token_validity_mask"]
    rows = torch.nonzero(media_tokens[:, sequence_length:].any(dim=1)).flatten().tolist()
    if rows:
        raise ValueError(
            f"Truncating to sequence_length={sequence_length} would cut Nemotron Omni media tokens "
            f"in rows {rows} while keeping their media data. Increase sequence_length or filter "
            "overlength samples."
        )


def _pack_dynamic_images(batch: dict[str, Any], *, patch_dim: int) -> None:
    pixel_values = batch.pop("pixel_values", None)
    if not pixel_values:
        batch["visual_inputs"] = None
        return
    images = [torch.as_tensor(image).to(torch.bfloat16) for image in pixel_values]
    patches: list[torch.Tensor] = []
    sizes: list[list[int]] = []
    tile_counts: list[int] = []
    for image in images:
        if image.dim() != 3:
            raise ValueError(f"Expected one [3,H,W] image, got {tuple(image.shape)}.")
        channels, height, width = image.shape
        token_count = _pixel_shuffled_token_count(height=height, width=width, patch_dim=patch_dim)
        patch_rows, patch_cols = height // patch_dim, width // patch_dim
        patches.append(
            image.reshape(channels, patch_rows, patch_dim, patch_cols, patch_dim)
            .permute(1, 3, 0, 2, 4)
            .reshape(patch_rows * patch_cols, channels * patch_dim * patch_dim)
            .contiguous()
        )
        sizes.append([height, width])
        tile_counts.append(token_count)
    batch["visual_inputs"] = GenericVisualInputs(
        pixel_values=torch.cat(patches).unsqueeze(0).contiguous()
    )
    batch["imgs_sizes"] = torch.tensor(sizes, dtype=torch.long)
    batch["num_frames"] = torch.ones(len(images), dtype=torch.long)
    batch["num_image_tiles"] = torch.tensor(tile_counts, dtype=torch.int)


def nemotron_omni_collate_fn(
    examples: list[Mapping[str, Any]],
    processor: Any,
    start_of_response_token: Any = None,
    *,
    visual_keys: object = None,
    min_pixels: int | None = None,
    max_pixels: int | None = None,
    enable_in_batch_packing: bool = False,
    sequence_length: int | None = None,
    pad_to_max_length: bool = False,
    pad_to_multiple_of: int = 128,
    in_batch_packing_pad_to_multiple_of: int = 1,
    max_audio_duration: float = 30.0,
    num_mel_bins: int = 128,
    temporal_patch_size: int = 2,
    video_fps: float = 1.0,
    video_nframes: int = 8,
    use_temporal_video_embedder: bool = False,
    patch_dim: int = 16,
    temporal_video_resize_mode: Literal["fixed_512", "processor"] = "fixed_512",
) -> dict[str, Any]:
    """Build one model-ready Omni batch from either HF or Energon examples.

    The canonical :class:`NemotronOmniModel` consumes the processor-expanded
    token sequence, with one image placeholder for every projected feature.
    ``temporal_video_resize_mode="processor"`` uses the image processor's
    aspect-preserving video grid and derives each tubelet's placeholder count
    from its returned size metadata. Direct collator calls retain the
    ``"fixed_512"`` default. Video frame labels use source-frame timestamps and
    do not add an implicit prose prefix.
    """
    _validate_nemotron_omni_visual_keys(visual_keys)
    del start_of_response_token, min_pixels, max_pixels
    if not examples:
        raise ValueError("Nemotron Omni collation requires at least one example.")
    _validate_reserved_media_text(examples)
    if hasattr(processor.image_processor, "max_num_tiles"):
        raise ValueError(
            "Nemotron Omni requires its dynamic-resolution image processor; "
            "legacy fixed-tile processors are not supported."
        )
    if (
        getattr(processor.tokenizer, "pad_token", None) is None
        and getattr(processor.tokenizer, "eos_token", None) is not None
    ):
        processor.tokenizer.pad_token = processor.tokenizer.eos_token

    if use_temporal_video_embedder:
        batch, mask_examples, num_tiles, image_groups_per_row = _prepare_temporal_rows(
            examples,
            processor,
            temporal_patch_size=temporal_patch_size,
            video_fps=video_fps,
            video_nframes=video_nframes,
            patch_dim=patch_dim,
            temporal_video_resize_mode=temporal_video_resize_mode,
        )
        use_per_image_token_counts = False
    else:
        video_parts = [
            item
            for example in examples
            for turn in example["conversation"]
            if isinstance(turn.get("content"), list)
            for item in turn["content"]
            if isinstance(item, Mapping) and item.get("type") == "video"
        ]
        if video_parts:
            raise ValueError(
                "Nemotron Omni video collation requires use_temporal_video_embedder=True."
            )
        else:
            batch, mask_examples, num_tiles, image_groups_per_row = _prepare_standard_rows(
                examples, processor
            )
            use_per_image_token_counts = num_tiles is not None

    sound_token_counts = _add_audio_inputs(
        batch, examples, processor, max_audio_duration=max_audio_duration, num_mel_bins=num_mel_bins
    )

    skipped_tokens = extract_skipped_token_ids(processor)
    boundary_config = assistant_mask_boundary_config_from_markers(
        processor,
        assistant_start=CHATML_ASSISTANT_START,
        assistant_end=CHATML_ASSISTANT_END,
        assistant_end_fallbacks=("<|im_end|>",),
        role_start_markers=CHATML_OTHER_ROLE_STARTS,
    )
    loss_mask = _build_padded_assistant_loss_masks(
        mask_examples,
        batch["input_ids"],
        batch["attention_mask"],
        processor,
        skipped_tokens,
        boundary_config=boundary_config,
    )
    image_token_counts = torch.empty(0, dtype=torch.long)
    if use_temporal_video_embedder and num_tiles is not None and num_tiles.numel() > 0:
        replacement_counts = temporal_tubelet_feature_counts(
            batch["imgs_sizes"],
            batch["num_frames"],
            temporal_patch_size=temporal_patch_size,
            patch_dim=patch_dim,
        )
        if replacement_counts.numel() != num_tiles.numel():
            raise ValueError(
                "Temporal vision metadata produced "
                f"{replacement_counts.numel()} feature counts for {num_tiles.numel()} compact "
                "placeholders."
            )
        adjusted, loss_mask = _adjust_image_placeholders(
            batch, loss_mask, processor, replacement_counts
        )
        batch["input_ids"] = adjusted["input_ids"]
        batch["attention_mask"] = adjusted["attention_mask"]
        image_token_counts = replacement_counts

    if use_per_image_token_counts:
        _pack_dynamic_images(batch, patch_dim=patch_dim)
        image_token_counts = batch["num_image_tiles"]
    elif "visual_inputs" not in batch:
        pixel_values = batch.pop("pixel_values", None)
        batch["visual_inputs"] = (
            GenericVisualInputs(pixel_values=pixel_values.to(torch.bfloat16))
            if pixel_values is not None
            else None
        )

    batch["media_token_validity_mask"] = _build_media_token_validity_mask(
        batch,
        processor,
        image_token_counts=_split_media_token_counts(
            image_token_counts, image_groups_per_row, modality="image"
        ),
        sound_token_counts=sound_token_counts,
    )

    batch_size, sequence_width = batch["input_ids"].shape
    batch["position_ids"] = (
        torch.arange(sequence_width, dtype=torch.long).unsqueeze(0).expand(batch_size, -1)
    )
    labels = batch["input_ids"].clone()[:, 1:]
    labels = torch.cat((labels, torch.full_like(labels[:, :1], IGNORE_INDEX)), dim=1)
    labels[torch.isin(labels, skipped_tokens)] = IGNORE_INDEX
    shifted_loss_mask = torch.cat(
        (
            loss_mask.to(dtype=torch.float32)[:, 1:],
            torch.zeros_like(loss_mask[:, :1], dtype=torch.float32),
        ),
        dim=1,
    )
    batch["labels"] = labels.masked_fill(shifted_loss_mask == 0, IGNORE_INDEX)
    batch["loss_mask"] = shifted_loss_mask

    pad_token_id = processor.tokenizer.pad_token_id
    if pad_token_id is None:
        pad_token_id = processor.tokenizer.eos_token_id or 0
    if enable_in_batch_packing:
        # The canonical model receives one placeholder per projected media
        # feature, so media insertion is length preserving. Build the final
        # THD token stream here; the model only applies rank-local CP
        # indices after replacing placeholders with media embeddings.
        prepare_sequence_batch(
            batch,
            sequence_length=sequence_length,
            enable_in_batch_packing=True,
            in_batch_packing_pad_to_multiple_of=in_batch_packing_pad_to_multiple_of,
            pad_token_id=int(pad_token_id),
            ignore_index=IGNORE_INDEX,
            sequence_tensor_pad_values={"media_token_validity_mask": False},
            emit_packed_padding_mask=True,
        )
        # Do not synthesize PackedSeqParams.tokens_per_sample: canonical
        # packing is compact and rows may have different physical lengths.
        # Exact per-row seq_aux_loss restoration requires the planned
        # MCore boundary-aware unflattening support.
    else:
        _reject_truncated_media_tokens(batch, processor, sequence_length=sequence_length)
        prepare_sequence_batch(
            batch,
            sequence_length=sequence_length,
            pad_to_max_length=pad_to_max_length,
            pad_to_multiple_of=pad_to_multiple_of,
            enable_in_batch_packing=enable_in_batch_packing,
            in_batch_packing_pad_to_multiple_of=in_batch_packing_pad_to_multiple_of,
            pad_token_id=int(pad_token_id),
            ignore_index=IGNORE_INDEX,
            sequence_tensor_pad_values={"media_token_validity_mask": False},
        )
    return batch


# Model inputs that Bridge's Nemotron Omni step reads from the batch; MLM's VLM step forwards
# inputs other than the token tensors only from ``visual_inputs``.
_VLM_STEP_MODEL_INPUTS = (
    "imgs_sizes",
    "num_frames",
    "media_token_validity_mask",
    "sound_clips",
    "sound_length",
)


def nemotron_omni_vlm_collate_fn(*args, **kwargs) -> dict[str, Any]:
    """Collate processor-expanded inputs for the Nemotron Omni model under MLM's VLM step.

    Runs :func:`nemotron_omni_collate_fn`, then moves the image sizes, frame counts,
    media-token validity mask and sound features into ``visual_inputs``, next to the pixel
    values, so the VLM step passes them to the model as keyword arguments.
    """
    batch = nemotron_omni_collate_fn(*args, **kwargs)
    visual_inputs = batch.get("visual_inputs")
    model_inputs = visual_inputs.as_model_kwargs() if visual_inputs is not None else {}
    for key in _VLM_STEP_MODEL_INPUTS:
        value = batch.pop(key, None)
        if value is not None:
            model_inputs[key] = value
    batch["visual_inputs"] = model_inputs or None
    return batch
