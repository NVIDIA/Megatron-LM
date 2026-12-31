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

"""The EXAONE 4.5 collator and its registration for the EXAONE 4.5 processor."""

import json

import numpy as np
import pytest
import torch
from PIL import Image
from tokenizers import Tokenizer, pre_tokenizers
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast
from transformers.models.exaone4_5 import Exaone4_5_Processor
from transformers.models.qwen2_vl import Qwen2VLImageProcessor
from transformers.models.qwen2_vl.video_processing_qwen2_vl import Qwen2VLVideoProcessor

from megatron.bridge.data import DatasetBuildContext
from megatron.bridge.data.builders import MockVLMSFTDatasetBuilder, MockVLMSFTDatasetConfig
from megatron.bridge.data.builders import mock_vlm_sft as mock_vlm_sft_builder
from megatron.bridge.data.collators.registry import always_use_model_collate, resolve_model_collate
from megatron.bridge.data.conversation_processing import build_assistant_loss_mask
from megatron.bridge.data.datasets.utils import IGNORE_INDEX
from megatron.bridge.models.exaone.exaone45.exaone45_collate import (
    _exaone45_assistant_mask_boundary_config,
    _normalize_exaone45_example,
    exaone45_collate_fn,
)
from megatron.bridge.models.exaone.exaone45.modeling.utils import reorganize_inputs

_SPECIAL_TOKENS = [
    "<|system|>",
    "<|user|>",
    "<|assistant|>",
    "<|tool|>",
    "<|endofturn|>",
    "<think>",
    "</think>",
    "<vision>",
    "</vision>",
    "<|image_pad|>",
    "<|video_pad|>",
]
_WORDS = [
    "Describe",
    "this",
    "image",
    ".",
    "A",
    "cat",
    "Be",
    "brief",
    "Look",
    "closely",
    "It",
    "is",
    "a",
]
# A minimal template with EXAONE 4.5's turn layout: role markers ending in a newline, an empty thinking block before
# assistant content without reasoning, and media placeholders inside <vision> tags.
_CHAT_TEMPLATE = (
    "{%- for message in messages -%}"
    "{{- '<|' + message.role + '|>\\n' -}}"
    "{%- if message.role == 'assistant' -%}"
    "{%- if message.reasoning_content -%}{{- '<think>\\n' + message.reasoning_content + '\\n</think>\\n\\n' -}}"
    "{%- else -%}{{- '<think>\\n\\n</think>\\n\\n' -}}{%- endif -%}"
    "{{- message.content.strip() -}}"
    "{%- elif message.content is string -%}{{- message.content -}}"
    "{%- else -%}{%- for part in message.content -%}"
    "{%- if part.type == 'image' -%}{{- '<vision><|image_pad|></vision>\\n' -}}"
    "{%- elif part.type == 'video' -%}{{- '<vision><|video_pad|></vision>\\n' -}}"
    "{%- else -%}{{- part.text -}}{%- endif -%}"
    "{%- endfor -%}{%- endif -%}"
    "{{- '<|endofturn|>\\n' -}}"
    "{%- endfor -%}"
)


@pytest.fixture
def processor():
    vocab = {
        token: index
        for index, token in enumerate(["[PAD]", "[UNK]", *_SPECIAL_TOKENS, "\n\n", "\n", *_WORDS])
    }
    backend = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="[UNK]",
        pad_token="[PAD]",
        eos_token="<|endofturn|>",
        additional_special_tokens=_SPECIAL_TOKENS,
        padding_side="left",
    )
    tokenizer.add_tokens(["\n\n", "\n"])
    return Exaone4_5_Processor(
        image_processor=Qwen2VLImageProcessor(),
        tokenizer=tokenizer,
        video_processor=Qwen2VLVideoProcessor(
            size={"shortest_edge": 56 * 56, "longest_edge": 112 * 112}
        ),
        chat_template=_CHAT_TEMPLATE,
    )


def _image(size: int) -> Image.Image:
    return Image.fromarray(np.zeros((size, size, 3), dtype=np.uint8))


def _image_row(image: Image.Image, answer: str) -> dict:
    return {
        "conversation": [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": "Describe this image."},
                ],
            },
            {"role": "assistant", "content": [{"type": "text", "text": answer}]},
        ]
    }


def _text_row(answer: str) -> dict:
    return {
        "conversation": [
            {"role": "system", "content": [{"type": "text", "text": "Be brief."}]},
            {"role": "user", "content": "Describe this image."},
            {"role": "assistant", "content": answer},
        ]
    }


def _two_turn_row(second_media: dict) -> dict:
    return {
        "conversation": [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": _image(56)},
                    {"type": "text", "text": "Describe"},
                ],
            },
            {"role": "assistant", "content": "A cat."},
            {"role": "user", "content": [second_media, {"type": "text", "text": "Describe"}]},
            {"role": "assistant", "content": "It is a cat."},
        ]
    }


def _ids(processor, text: str) -> list[int]:
    return processor.tokenizer.encode(text, add_special_tokens=False)


def _supervised_ids(batch: dict, row: int) -> list[int]:
    return batch["labels"][row][batch["loss_mask"][row].bool()].tolist()


def test_exaone45_processor_resolves_family_collator():
    assert resolve_model_collate("Exaone4_5_Processor") is exaone45_collate_fn
    assert not always_use_model_collate("Exaone4_5_Processor")


def test_exaone45_collate_supervises_assistant_answers_and_right_pads_rows(processor):
    examples = [_image_row(_image(112), "A cat."), _text_row("It is a cat.")]

    batch = exaone45_collate_fn(examples, processor, sequence_length=128, pad_to_multiple_of=64)

    assert _supervised_ids(batch, 0) == _ids(processor, "A cat.<|endofturn|>\n")
    assert _supervised_ids(batch, 1) == _ids(processor, "It is a cat.<|endofturn|>\n")
    image_tokens = batch["input_ids"][0] == processor.image_token_id
    assert int(image_tokens.sum()) == 16
    assert not batch["loss_mask"][0][image_tokens].any()
    # The system message's text parts render as text, not as the list's repr.
    system_turn = _ids(processor, "<|system|>\nBe brief.<|endofturn|>\n")
    assert batch["input_ids"][1][: len(system_turn)].tolist() == system_turn

    assert batch["input_ids"].shape == (2, 64)
    lengths = batch["attention_mask"].sum(dim=1).tolist()
    assert lengths[0] > lengths[1]
    assert (batch["input_ids"][1, lengths[1] :] == processor.tokenizer.pad_token_id).all()
    assert (batch["labels"][1, lengths[1] - 1 :] == IGNORE_INDEX).all()
    assert not batch["loss_mask"][1, lengths[1] - 1 :].any()
    assert processor.tokenizer.padding_side == "left"

    visual_inputs = batch["visual_inputs"]
    assert visual_inputs.image_grid_thw.tolist() == [[1, 8, 8]]
    assert visual_inputs.pixel_values.shape == (64, 1176)
    assert visual_inputs.pixel_values_videos is None
    assert "pixel_values" not in batch and "image_grid_thw" not in batch


def test_exaone45_collate_caps_image_resolution_but_not_video_resolution(processor):
    video = np.zeros((2, 112, 112, 3), dtype=np.uint8)
    examples = [
        _image_row(_image(112), "A cat."),
        {
            "conversation": [
                {
                    "role": "user",
                    "content": [
                        {"type": "video", "video": video},
                        {"type": "text", "text": "Describe"},
                    ],
                },
                {"role": "assistant", "content": "A cat."},
            ]
        },
    ]

    batch = exaone45_collate_fn(examples, processor, max_pixels=56 * 56)

    visual_inputs = batch["visual_inputs"]
    assert visual_inputs.image_grid_thw.tolist() == [[1, 4, 4]]
    assert visual_inputs.video_grid_thw.tolist() == [[1, 8, 8]]
    assert int((batch["input_ids"][0] == processor.image_token_id).sum()) == 4
    assert int((batch["input_ids"][1] == processor.video_token_id).sum()) == 16
    assert _supervised_ids(batch, 0) == _ids(processor, "A cat.<|endofturn|>\n")
    assert _supervised_ids(batch, 1) == _ids(processor, "A cat.<|endofturn|>\n")


@pytest.mark.parametrize("video_first", [False, True], ids=["image_first", "video_first"])
def test_exaone45_mixed_batch_with_a_multi_patch_video_reorganizes_in_token_order(
    processor, video_first
):
    video_row = {
        "conversation": [
            {
                "role": "user",
                "content": [
                    {"type": "video", "video": np.zeros((4, 112, 112, 3), dtype=np.uint8)},
                    {"type": "text", "text": "Describe"},
                ],
            },
            {"role": "assistant", "content": "A cat."},
        ]
    }
    examples = [_image_row(_image(112), "A cat."), video_row]
    if video_first:
        examples.reverse()

    batch = exaone45_collate_fn(examples, processor)

    visual_inputs = batch["visual_inputs"]
    # Four frames make two temporal patches, which EXAONE 4.5's processor writes as one span.
    assert visual_inputs.video_grid_thw.tolist() == [[2, 8, 8]]
    video_tokens = batch["input_ids"] == processor.video_token_id
    positions = torch.nonzero(video_tokens[0 if video_first else 1]).flatten().tolist()
    assert positions == list(range(positions[0], positions[0] + 32))

    vision_values, vision_grid_thw, vision_mask = reorganize_inputs(
        input_ids=batch["input_ids"],
        pixel_values=visual_inputs.pixel_values,
        pixel_values_videos=visual_inputs.pixel_values_videos,
        image_grid_thw=visual_inputs.image_grid_thw,
        video_grid_thw=visual_inputs.video_grid_thw,
        image_token_id=processor.image_token_id,
        video_token_id=processor.video_token_id,
    )

    media = [
        (visual_inputs.pixel_values, [1, 8, 8]),
        (visual_inputs.pixel_values_videos, [2, 8, 8]),
    ]
    if video_first:
        media.reverse()
    assert vision_grid_thw.tolist() == [thw for _, thw in media]
    assert torch.equal(vision_values, torch.cat([values for values, _ in media]))
    assert torch.equal(vision_mask, (batch["input_ids"] == processor.image_token_id) | video_tokens)
    assert int(vision_mask.sum()) * 4 == vision_values.shape[0]


@pytest.mark.parametrize(
    "second_media",
    [
        {"type": "image", "image": _image(112)},
        {"type": "video", "video": np.zeros((2, 112, 112, 3), dtype=np.uint8)},
    ],
    ids=["image", "video"],
)
def test_exaone45_collate_rejects_truncation_through_a_media_span(processor, second_media):
    examples = [_text_row("It is a cat."), _two_turn_row(second_media)]
    full = exaone45_collate_fn(examples, processor)
    media_tokens = (full["input_ids"][1] == processor.image_token_id) | (
        full["input_ids"][1] == processor.video_token_id
    )
    # Keep every placeholder of the second media item but its last one. The first answer stays
    # supervised, so only the media check can reject the cut.
    cut = int(torch.nonzero(media_tokens).flatten()[-1])

    with pytest.raises(
        ValueError,
        match=rf"sequence_length={cut} would cut EXAONE 4\.5 image/video tokens in rows \[1\]",
    ):
        exaone45_collate_fn(examples, processor, sequence_length=cut)


def test_exaone45_collate_truncates_text_after_the_last_media_span(processor):
    examples = [_text_row("It is a cat."), _two_turn_row({"type": "image", "image": _image(112)})]
    full = exaone45_collate_fn(examples, processor)
    cut = full["input_ids"].shape[1] - 2

    truncated = exaone45_collate_fn(examples, processor, sequence_length=cut)

    for key in ("input_ids", "labels", "loss_mask", "attention_mask"):
        assert torch.equal(truncated[key], full[key][:, :cut])
    assert _supervised_ids(truncated, 1) == _ids(
        processor, "A cat.<|endofturn|>\nIt is a cat.<|endofturn|>"
    )
    assert truncated["visual_inputs"].image_grid_thw.tolist() == [[1, 4, 4], [1, 8, 8]]
    assert torch.equal(truncated["visual_inputs"].pixel_values, full["visual_inputs"].pixel_values)
    assert int((truncated["input_ids"] == processor.image_token_id).sum()) == 4 + 16


@pytest.mark.parametrize(
    ("rendered", "supervised"),
    [
        (
            "<|user|>\nDescribe<|endofturn|>\n<|assistant|>\n<think>\n\n</think>\n\nA cat.<|endofturn|>\n",
            "A cat.<|endofturn|>\n",
        ),
        (
            "<|user|>\nDescribe<|endofturn|>\n<|assistant|>\n<think>\nLook closely\n</think>\n\nA cat.<|endofturn|>\n",
            "<think>\nLook closely\n</think>\n\nA cat.<|endofturn|>\n",
        ),
        (
            "<|system|>\nBe brief.<|endofturn|>\n<|user|>\nDescribe<|endofturn|>\n"
            "<|assistant|>\n<think>\n\n</think>\n\nA cat.<|endofturn|>\n<|user|>\nDescribe<|endofturn|>\n"
            "<|assistant|>\n<think>\n\n</think>\n\nIt is.<|endofturn|>\n",
            "A cat.<|endofturn|>\nIt is.<|endofturn|>\n",
        ),
    ],
)
def test_exaone45_assistant_mask_excludes_only_the_empty_thinking_block(
    processor, rendered, supervised
):
    input_ids = torch.tensor(_ids(processor, rendered))

    mask = build_assistant_loss_mask(
        {"conversation": []},
        input_ids,
        processor,
        torch.empty(0, dtype=torch.long),
        boundary_config=_exaone45_assistant_mask_boundary_config(processor),
    )

    assert input_ids[mask.bool()].tolist() == _ids(processor, supervised)


def test_exaone45_normalization_joins_text_parts_without_mutating_the_example():
    assistant_content = [{"type": "text", "text": "A "}, {"type": "text", "text": "cat."}]
    user_content = [{"type": "image", "image": "cat.png"}, {"type": "text", "text": "Describe"}]
    example = {
        "conversation": [
            {"role": "system", "content": [{"type": "text", "text": "Be brief."}]},
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": assistant_content},
        ],
        "id": 7,
    }

    normalized = _normalize_exaone45_example(example)

    assert [turn["content"] for turn in normalized["conversation"]] == [
        "Be brief.",
        user_content,
        "A cat.",
    ]
    assert normalized["id"] == 7
    assert example["conversation"][2]["content"] is assistant_content


def test_exaone45_collate_rejects_media_in_assistant_turns(processor):
    example = {
        "conversation": [
            {"role": "user", "content": "Describe"},
            {"role": "assistant", "content": [{"type": "image", "image": _image(56)}]},
        ]
    }

    with pytest.raises(ValueError, match="assistant turns support only text"):
        exaone45_collate_fn([example], processor)


def test_exaone45_collate_packs_rows_with_their_visual_inputs(processor):
    examples = [_image_row(_image(112), "A cat."), _text_row("It is a cat.")]
    padded = exaone45_collate_fn(examples, processor)
    lengths = padded["attention_mask"].sum(dim=1).tolist()

    packed = exaone45_collate_fn(
        examples,
        processor,
        sequence_length=128,
        enable_in_batch_packing=True,
        in_batch_packing_pad_to_multiple_of=8,
    )

    padded_lengths = [-(-length // 8) * 8 for length in lengths]
    assert packed["cu_seqlens_q"].tolist() == [0, lengths[0], lengths[0] + lengths[1]]
    assert packed["cu_seqlens_q_padded"].tolist() == [0, padded_lengths[0], sum(padded_lengths)]
    assert packed["input_ids"].shape == (1, sum(padded_lengths))
    second_start = padded_lengths[0]
    assert torch.equal(packed["input_ids"][0, : lengths[0]], padded["input_ids"][0, : lengths[0]])
    assert torch.equal(
        packed["input_ids"][0, second_start : second_start + lengths[1]],
        padded["input_ids"][1, : lengths[1]],
    )
    assert _supervised_ids(packed, 0) == _ids(
        processor, "A cat.<|endofturn|>\nIt is a cat.<|endofturn|>\n"
    )
    assert packed["visual_inputs"].image_grid_thw.tolist() == [[1, 8, 8]]


def test_mock_vlm_dataset_collates_with_exaone45_processor(processor, monkeypatch):
    monkeypatch.setattr(
        mock_vlm_sft_builder.AutoProcessor, "from_pretrained", lambda *args, **kwargs: processor
    )
    config = MockVLMSFTDatasetConfig(
        seq_length=256, hf_processor_path="org/model", image_size=(56, 56), num_base_examples=2
    )

    train, _, _ = MockVLMSFTDatasetBuilder(config).build(
        DatasetBuildContext(train_samples=2, valid_samples=0, test_samples=0)
    )
    examples = [train[0], train[1]]
    batch = train.collate_fn(examples)

    for row, example in enumerate(examples):
        response = example["conversation"][1]["content"][0]["text"]
        assert _supervised_ids(batch, row) == _ids(processor, f"{response}<|endofturn|>\n")
        assert int((batch["input_ids"][row] == processor.image_token_id).sum()) == 4
    assert batch["visual_inputs"].image_grid_thw.tolist() == [[1, 4, 4], [1, 4, 4]]


def test_energon_hf_task_encoder_collates_exaone45_image_conversations(processor):
    pytest.importorskip("megatron.energon")
    from megatron.bridge.data.energon.hf_task_encoder import HFTaskEncoder
    from megatron.bridge.data.energon.metadata import sample_metadata_kwargs
    from megatron.bridge.data.energon.task_encoder_utils import ChatMLSample

    # The encoder resolves the registered collator and passes its default visual_keys,
    # ("pixel_values",), which must not drop the THW grids the model reads.
    encoder = HFTaskEncoder(processor=processor, seq_length=128)
    sample = ChatMLSample(
        **sample_metadata_kwargs(key="cat", restore_key=(), subflavors={}),
        imgs=[torch.zeros(3, 56, 56)],
        conversation=json.dumps(
            [
                {"role": "user", "content": "<image>Describe this image."},
                {"role": "assistant", "content": "A cat."},
            ]
        ),
    )

    batch = encoder.batch([encoder.encode_sample(sample)])

    assert batch.labels[0][batch.loss_mask[0].bool()].tolist() == _ids(
        processor, "A cat.<|endofturn|>\n"
    )
    assert int((batch.input_ids[0] == processor.image_token_id).sum()) == 4
    assert batch.visual_inputs.image_grid_thw.tolist() == [[1, 4, 4]]
    assert batch.visual_inputs.pixel_values.shape == (16, 1176)
