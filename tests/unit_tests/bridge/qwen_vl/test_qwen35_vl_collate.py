# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""The Qwen3.5-VL collator and its registration for the Qwen3-VL processor."""

import pytest
import torch

import megatron.bridge.models.qwen.qwen35.qwen35_vl_collate as qwen_vl_collate
from megatron.bridge.data.collators.registry import always_use_model_collate, resolve_model_collate
from megatron.bridge.data.datasets.direct_sft import DirectSFTDataset
from megatron.bridge.data.visual_inputs import GenericVisualInputs


class Qwen3VLProcessor:
    """Stand-in for the Hugging Face processor that Qwen3.5-VL checkpoints ship."""

    chat_template = "{% generation %}{{ messages }}{% endgeneration %}"

    class _Tok:
        pad_token_id = 0
        pad_token = "<pad>"
        added_tokens_decoder = {}
        chat_template = "{% generation %}{{ messages }}{% endgeneration %}"

        def encode(self, text, add_special_tokens=False):
            return self(text, add_special_tokens=add_special_tokens)["input_ids"]

        def __call__(self, text, add_special_tokens=False):
            mapping = {
                "<|im_start|>assistant\n": [102],
                "<|im_end|>": [103],
                "<|im_end|>\n": [103, 104],
            }
            if text in mapping:
                return {"input_ids": mapping[text]}
            # Other role markers tokenize to their own id, so content never collides with a role
            # boundary in the assistant-mask safety check.
            if isinstance(text, str) and text.startswith("<|im_start|>"):
                return {"input_ids": [199]}
            return {"input_ids": [1]}

    def __init__(self):
        self.tokenizer = self._Tok()
        self.processor_kwargs = []

    def apply_chat_template(self, conversation, tokenize=False, **kwargs):
        if tokenize and kwargs.get("return_assistant_tokens_mask"):
            return {"input_ids": [1, 2, 3], "assistant_masks": [0, 0, 0]}
        return "dummy"

    def __call__(
        self, text=None, images=None, videos=None, padding=True, return_tensors="pt", **kwargs
    ):
        self.processor_kwargs.append(kwargs)
        out = {"input_ids": torch.tensor([[1, 2, 3]])}
        if images is not None:
            count = len(images)
            out["pixel_values"] = torch.randn(1, count, 3, 4, 4)
            out["image_grid_thw"] = torch.tensor([[[1, 2, 2]] * count])
        return out


EXAMPLES = [{"conversation": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]}]


def test_qwen3_vl_processor_selects_the_qwen_collator():
    assert resolve_model_collate("Qwen3VLProcessor") is qwen_vl_collate.qwen2_5_collate_fn
    assert not always_use_model_collate("Qwen3VLProcessor")
    # The direct Hugging Face and mock VLM SFT datasets pick it by the processor's class name.
    dataset = DirectSFTDataset(
        base_examples=EXAMPLES, target_length=1, processor=Qwen3VLProcessor()
    )
    assert dataset.collate_fn.args[0] is qwen_vl_collate.qwen2_5_collate_fn


def test_collate_handles_text_only_rows(monkeypatch):
    monkeypatch.setattr(qwen_vl_collate, "HAVE_QWEN_VL_UTILS", True)
    monkeypatch.setattr(
        qwen_vl_collate, "process_vision_info", lambda conv, **kwargs: (None, None), raising=False
    )
    batch = qwen_vl_collate.qwen2_5_collate_fn(EXAMPLES * 2, Qwen3VLProcessor())
    assert {"input_ids", "labels", "loss_mask"} <= set(batch)
    assert isinstance(batch["visual_inputs"], GenericVisualInputs)


def test_collate_passes_qwen_pixel_bounds_to_the_processor(monkeypatch):
    monkeypatch.setattr(qwen_vl_collate, "HAVE_QWEN_VL_UTILS", True)
    monkeypatch.setattr(
        qwen_vl_collate,
        "process_vision_info",
        lambda conv, **kwargs: ([object()], None),
        raising=False,
    )
    processor = Qwen3VLProcessor()
    batch = qwen_vl_collate.qwen2_5_collate_fn(EXAMPLES, processor)
    assert processor.processor_kwargs[-1]["min_pixels"] == qwen_vl_collate.QWEN_VL_MIN_PIXELS
    assert processor.processor_kwargs[-1]["max_pixels"] == qwen_vl_collate.QWEN_VL_MAX_PIXELS
    # Image-only batches get no video arguments.
    assert not {"video_metadata", "do_sample_frames"} & set(processor.processor_kwargs[-1])
    # The image's 1 x 2 x 2 patch grid reaches the model through visual_inputs.
    assert batch["visual_inputs"].image_grid_thw.reshape(-1, 3).tolist() == [[1, 2, 2]]
    assert "image_grid_thw" not in batch and "pixel_values" not in batch


def test_collate_pads_rows_to_the_sequence_length(monkeypatch):
    monkeypatch.setattr(qwen_vl_collate, "HAVE_QWEN_VL_UTILS", True)
    monkeypatch.setattr(
        qwen_vl_collate, "process_vision_info", lambda conv, **kwargs: (None, None), raising=False
    )
    batch = qwen_vl_collate.qwen2_5_collate_fn(
        EXAMPLES, Qwen3VLProcessor(), sequence_length=8, pad_to_max_length=True
    )
    assert batch["input_ids"].shape == batch["labels"].shape == batch["loss_mask"].shape == (1, 8)
    assert batch["loss_mask"][:, 3:].sum() == 0


IMAGE_TOKEN_ID = 7
VIDEO_TOKEN_ID = 8
# Media spans: <|vision_start|>, 196 placeholders (a 1 x 28 x 28 patch grid after the 2 x 2
# merge), <|vision_end|>.
MEDIA_GRID = [1, 28, 28]
MEDIA_TOKENS = 196
USER, ASSISTANT, TURN_END = [199], [102], [103, 104]


def _rendered(*pieces):
    """Join (token ids, supervised) pieces into rendered ids and their assistant mask."""
    ids, mask = [], []
    for tokens, supervised in pieces:
        ids += tokens
        mask += [int(supervised)] * len(tokens)
    return ids, mask


def _media(placeholder_id):
    return [9] + [placeholder_id] * MEDIA_TOKENS + [10]


def _multi_turn(placeholder_id):
    """An answer, then a user turn whose media fills tokens 48-243, then a second answer."""
    return _rendered(
        (USER + [1] * 20 + TURN_END, False),
        (ASSISTANT, False),
        ([5] * 10, True),
        (TURN_END, False),
        (USER + [1] * 10 + _media(placeholder_id) + [1] * 5 + TURN_END, False),
        (ASSISTANT, False),
        ([6] * 10, True),
        (TURN_END, False),
    )


# Text only, answered before token 128 and followed by a long question: 216 tokens.
TEXT_ONLY = _rendered(
    (USER + [1] * 20 + TURN_END, False),
    (ASSISTANT, False),
    ([5] * 10, True),
    (TURN_END, False),
    (USER + [1] * 150 + TURN_END, False),
    (ASSISTANT, False),
    ([6] * 25, True),
    (TURN_END, False),
)


class TemplatedQwen3VLProcessor(Qwen3VLProcessor):
    """Stand-in that renders each conversation to fixed token ids.

    ``rendered`` maps a conversation's first text to its ids and the assistant mask that the chat
    template's generation blocks return. Every image or video gets ``MEDIA_GRID``.
    """

    image_token_id = IMAGE_TOKEN_ID
    video_token_id = VIDEO_TOKEN_ID

    def __init__(self, rendered):
        super().__init__()
        self.rendered = rendered

    def apply_chat_template(self, conversation, tokenize=False, **kwargs):
        key = conversation[0]["content"][0]["text"]
        if tokenize and kwargs.get("return_assistant_tokens_mask"):
            ids, mask = self.rendered[key]
            return {"input_ids": ids, "assistant_masks": mask}
        return key

    def __call__(
        self, text=None, images=None, videos=None, padding=True, return_tensors="pt", **kwargs
    ):
        self.processor_kwargs.append(kwargs)
        rows = [self.rendered[key][0] for key in text]
        width = max(len(row) for row in rows)
        out = {"input_ids": torch.tensor([row + [0] * (width - len(row)) for row in rows])}
        for media, grid_key in ((images, "image_grid_thw"), (videos, "video_grid_thw")):
            if media is not None:
                out[grid_key] = torch.tensor([MEDIA_GRID] * sum(map(len, media)))
        return out


def _fake_process_vision_info(conversation, return_video_metadata=False, **kwargs):
    """qwen_vl_utils stand-in: one image per image part, a 2-frame clip per video part."""
    parts = [part for turn in conversation for part in turn["content"]]
    images = [object() for part in parts if part["type"] == "image"]
    clip = torch.zeros(2, 3, 32, 32)
    metadata = {"fps": 2.0, "frames_indices": [0, 1], "total_num_frames": 2}
    videos = [
        (clip, metadata) if return_video_metadata else clip
        for part in parts
        if part["type"] == "video"
    ]
    return images or None, videos or None


def _conversation(key, media_type=None):
    media = [{"type": media_type, media_type: f"receipt.{media_type}"}] if media_type else []
    return {
        "conversation": [
            {"role": "user", "content": [{"type": "text", "text": key}]},
            {"role": "assistant", "content": [{"type": "text", "text": "an answer"}]},
            {"role": "user", "content": [*media, {"type": "text", "text": "what is this?"}]},
            {"role": "assistant", "content": [{"type": "text", "text": "a receipt"}]},
        ]
    }


def test_image_rows_do_not_need_video_metadata_support(monkeypatch):
    # qwen-vl-utils releases before 0.0.14 have no return_video_metadata; image-only rows must
    # still collate with them.
    def process_vision_info(conversation, **kwargs):
        if kwargs:
            raise TypeError(f"unexpected keyword arguments {sorted(kwargs)}")
        return _fake_process_vision_info(conversation)

    monkeypatch.setattr(qwen_vl_collate, "HAVE_QWEN_VL_UTILS", True)
    monkeypatch.setattr(qwen_vl_collate, "process_vision_info", process_vision_info, raising=False)
    images, videos, metadata = qwen_vl_collate._qwen_vision_inputs(
        _conversation("q", "image")["conversation"]
    )
    assert len(images) == 1 and videos == [] and metadata == []


@pytest.mark.parametrize(
    "media_type,placeholder_id", [("image", IMAGE_TOKEN_ID), ("video", VIDEO_TOKEN_ID)]
)
def test_collate_rejects_truncation_that_cuts_a_later_image_or_video(
    media_type, placeholder_id, monkeypatch
):
    monkeypatch.setattr(qwen_vl_collate, "HAVE_QWEN_VL_UTILS", True)
    monkeypatch.setattr(
        qwen_vl_collate, "process_vision_info", _fake_process_vision_info, raising=False
    )
    processor = TemplatedQwen3VLProcessor(
        {"text only": TEXT_ONLY, "multi-turn": _multi_turn(placeholder_id)}
    )
    examples = [_conversation("text only"), _conversation("multi-turn", media_type)]
    # The earlier answer survives a cut at 128 tokens, so every row keeps supervised tokens, but
    # the cut leaves 80 of the 196 placeholders that the media's grid needs.
    with pytest.raises(ValueError, match=r"image/video tokens in rows \[1\] while keeping"):
        qwen_vl_collate.qwen2_5_collate_fn(examples, processor, sequence_length=128)


def test_collate_truncates_text_after_the_last_image_as_before(monkeypatch):
    monkeypatch.setattr(qwen_vl_collate, "HAVE_QWEN_VL_UTILS", True)
    monkeypatch.setattr(
        qwen_vl_collate, "process_vision_info", _fake_process_vision_info, raising=False
    )
    processor = TemplatedQwen3VLProcessor({"multi-turn": _multi_turn(IMAGE_TOKEN_ID)})
    examples = [_conversation("multi-turn", "image")]
    full = qwen_vl_collate.qwen2_5_collate_fn(examples, processor)
    # 265 tokens; a cut at 256 drops only the second answer's tail.
    batch = qwen_vl_collate.qwen2_5_collate_fn(examples, processor, sequence_length=256)
    assert full["input_ids"].shape == (1, 265) and batch["input_ids"].shape == (1, 256)
    for key in ("input_ids", "labels", "loss_mask", "position_ids"):
        assert torch.equal(batch[key], full[key][:, :256]), key
    assert (batch["input_ids"] == IMAGE_TOKEN_ID).sum() == MEDIA_TOKENS
    assert batch["visual_inputs"].image_grid_thw.tolist() == [MEDIA_GRID]


@pytest.mark.parametrize("enable_in_batch_packing", [False, True])
def test_collate_keeps_the_frames_and_timestamps_of_a_pre_sampled_video(
    enable_in_batch_packing, monkeypatch
):
    pytest.importorskip("torchvision")
    from transformers import Qwen3VLVideoProcessor

    # qwen_vl_utils hands over 16 frames it sampled at 2 fps, with their source frame indices.
    frames = torch.randint(0, 256, (16, 3, 64, 64)).float()
    source = {"fps": 2.0, "frames_indices": list(range(16)), "total_num_frames": 16}

    def process_vision_info(conversation, return_video_metadata=False, **kwargs):
        return None, [(frames, source) if return_video_metadata else frames]

    class VideoQwen3VLProcessor(Qwen3VLProcessor):
        """Stand-in that preprocesses videos with the real Qwen3-VL video processor."""

        video_processor = Qwen3VLVideoProcessor()

        def __call__(
            self, text=None, images=None, videos=None, padding=True, return_tensors="pt", **kwargs
        ):
            video_kwargs = {
                key: kwargs.pop(key)
                for key in ("video_metadata", "do_sample_frames")
                if key in kwargs
            }
            self.processor_kwargs.append(kwargs)
            out = self.video_processor(
                videos=videos, return_metadata=True, return_tensors="pt", **video_kwargs
            )
            # The processor stamps each video's frames from this metadata.
            self.video_metadata = out.pop("video_metadata")
            return {"input_ids": torch.tensor([[1, 2, 3]]), **out}

    monkeypatch.setattr(qwen_vl_collate, "HAVE_QWEN_VL_UTILS", True)
    monkeypatch.setattr(qwen_vl_collate, "process_vision_info", process_vision_info, raising=False)
    processor = VideoQwen3VLProcessor()
    batch = qwen_vl_collate.qwen2_5_collate_fn(
        [_conversation("a video", "video")],
        processor,
        sequence_length=8,
        enable_in_batch_packing=enable_in_batch_packing,
    )
    # All 16 frames reach the model: 8 temporal patches of 2 frames.
    assert batch["visual_inputs"].video_grid_thw[:, 0].tolist() == [8]
    [metadata] = processor.video_metadata
    assert metadata.fps == 2.0 and list(metadata.frames_indices) == list(range(16))
    # The last temporal patch (frames 14 and 15) is stamped 7.25 seconds.
    assert metadata.timestamps[-2:] == [7.0, 7.5]
    assert sum(metadata.timestamps[-2:]) / 2 == 7.25
