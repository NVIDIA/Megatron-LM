# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""The Nemotron Omni collator, its media helpers and its registration for the Omni processor.

Most tests are Megatron Bridge c935cf135's Nemotron Omni collator and helper tests
(tests/unit_tests/data/collators/test_model_collators.py and
tests/unit_tests/models/nemotron_omni/test_nemotron_omni_utils.py). The tests of Bridge's LLaVA
collapse/expand contract, which is not ported, are left out.
"""

import inspect
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import megatron.bridge.models.nemotron.nemotron_omni.nemotron_omni_collate as nemotron_omni_collate
import megatron.bridge.models.nemotron.nemotron_omni.nemotron_omni_utils as omni_utils
from megatron.bridge.data.collators.registry import always_use_model_collate, resolve_model_collate
from megatron.bridge.data.datasets.utils import IGNORE_INDEX
from megatron.bridge.data.visual_inputs import GenericVisualInputs
from megatron.bridge.models.nemotron.nemotron_3_5_super_vl.modeling.modeling_super_vl import (
    Nemotron35SuperVLModel,
)
from megatron.bridge.models.nemotron.nemotron_omni.nemotron_omni_utils import (
    adjust_image_tokens,
    compute_mel_features_with_length,
    processor_patchify_temporal_frames,
    temporal_model_frames,
    temporal_tubelet_feature_counts,
    valid_audio_feature_lengths,
)
from megatron.training.forward_steps import vlm_step

collate = SimpleNamespace(
    nemotron_omni_collate_fn=nemotron_omni_collate.nemotron_omni_collate_fn,
    nemotron_omni_vlm_collate_fn=nemotron_omni_collate.nemotron_omni_vlm_collate_fn,
)


# ---------------------------------------------------------------------------
# Registration (Megatron-LM)
# ---------------------------------------------------------------------------


def test_omni_processor_always_uses_the_vlm_step_collator():
    assert always_use_model_collate("NemotronH_Nano_Omni_Reasoning_V3Processor")
    assert (
        resolve_model_collate("NemotronH_Nano_Omni_Reasoning_V3Processor")
        is collate.nemotron_omni_vlm_collate_fn
    )


# ---------------------------------------------------------------------------
# Bridge: Nemotron Omni collate — audio and video paths
# ---------------------------------------------------------------------------

NEMO_SO_TOKEN_ID = 90


NEMO_VIDEO_TOKEN_ID = 91


NEMO_IMAGE_TOKEN_ID = 92


NEMO_IMG_START_TOKEN_ID = 93


NEMO_IMG_END_TOKEN_ID = 94


NEMO_SO_START_TOKEN_ID = 95


NEMO_SO_END_TOKEN_ID = 96


class _NemotronOmniTokenizer:
    pad_token_id = 0
    eos_token_id = 2
    pad_token = "<pad>"
    eos_token = "<eos>"
    audio_token = "<so_embedding>"
    added_tokens_decoder = {}

    def __init__(self, tokenized_rows: list[list[int]] | None = None):
        self.tokenized_rows = tokenized_rows or [[5, NEMO_SO_TOKEN_ID, 6, 7]]
        self.tokenized_texts = []

    def apply_chat_template(
        self, conversation, tokenize=False, add_generation_prompt=False, **kwargs
    ):
        return "user <|audio_1|> assistant"

    def __call__(self, texts, padding=True, truncation=True, return_tensors="pt", **kwargs):
        if isinstance(texts, str):
            marker_tokens = {
                "<|im_start|>assistant\n": [101],
                "<|im_end|>": [102],
                "<|im_end|>\n": [102, 103],
            }
            if texts in marker_tokens:
                return {"input_ids": marker_tokens[texts]}
            if texts.startswith("<|im_start|>"):
                return {"input_ids": [199]}
            return {"input_ids": [1]}
        self.tokenized_texts = list(texts)
        max_len = max(len(row) for row in self.tokenized_rows)
        out = torch.full((len(self.tokenized_rows), max_len), self.pad_token_id, dtype=torch.long)
        for i, row in enumerate(self.tokenized_rows):
            out[i, : len(row)] = torch.tensor(row, dtype=torch.long)
        attention_mask = torch.zeros_like(out)
        for i, row in enumerate(self.tokenized_rows):
            attention_mask[i, : len(row)] = 1
        return {"input_ids": out, "attention_mask": attention_mask}

    def convert_tokens_to_ids(self, token):
        mapping = {
            "<so_embedding>": NEMO_SO_TOKEN_ID,
            "<video>": NEMO_VIDEO_TOKEN_ID,
            "<image>": NEMO_IMAGE_TOKEN_ID,
            "<img>": NEMO_IMG_START_TOKEN_ID,
            "</img>": NEMO_IMG_END_TOKEN_ID,
            "<so_start>": NEMO_SO_START_TOKEN_ID,
            "<so_end>": NEMO_SO_END_TOKEN_ID,
        }
        return mapping[token]


class _NemotronOmniProcessor:
    def __init__(self, tokenized_rows: list[list[int]] | None = None):
        self.tokenizer = _NemotronOmniTokenizer(tokenized_rows)
        self.image_processor = type("DynamicImageProcessor", (), {"max_num_patches": 64})()
        self.calls = []

    def apply_chat_template(self, conversations, tokenize=False, **kwargs):
        self.calls.append(("apply_chat_template", conversations, kwargs))
        return "video prompt"

    def __call__(self, **kwargs):
        self.calls.append(("processor", kwargs))
        if "videos" in kwargs:
            return {
                "input_ids": torch.tensor([[1, NEMO_VIDEO_TOKEN_ID, 7, 8]], dtype=torch.long),
                "pixel_values_videos": torch.ones(1, 3, 16, 16),
            }
        input_ids = torch.tensor(self.tokenizer.tokenized_rows, dtype=torch.long)
        output = {
            "input_ids": input_ids,
            "attention_mask": (input_ids != self.tokenizer.pad_token_id).to(dtype=torch.long),
        }
        if kwargs.get("images") is not None:
            num_patches = [1] * len(kwargs["images"])
            output["num_patches"] = torch.tensor(num_patches, dtype=torch.long)
            output["pixel_values"] = torch.ones(sum(num_patches), 3, 32, 32)
        return output


def _zero_assistant_loss_mask(
    example, input_ids, processor, skipped_tokens, **kwargs
):  # noqa: ARG001 - test helper signature
    return torch.zeros(int(input_ids.shape[0]), dtype=torch.float32)


def test_nemotron_omni_collate_keeps_chatml_turn_end_token():
    proc = _NemotronOmniProcessor(
        tokenized_rows=[
            [
                100,
                NEMO_IMG_START_TOKEN_ID,
                NEMO_IMAGE_TOKEN_ID,
                NEMO_IMG_END_TOKEN_ID,
                10,
                102,
                103,
                101,
                21,
                22,
                102,
                103,
            ]
        ]
    )
    proc.tokenizer.added_tokens_decoder = {102: "<|im_end|>"}
    examples = [
        {
            "conversation": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": "receipt"},
                        {"type": "text", "text": "question"},
                    ],
                },
                {"role": "assistant", "content": "answer"},
            ]
        }
    ]

    batch = collate.nemotron_omni_collate_fn(examples, proc)

    assert batch["loss_mask"][0, -5:].tolist() == [1.0, 1.0, 1.0, 1.0, 0.0]
    assert batch["labels"][0, -5:].tolist() == [21, 22, 102, 103, -100]


def test_nemotron_omni_collate_ignores_end_token_padding_when_building_loss_masks():
    proc = _NemotronOmniProcessor(
        tokenized_rows=[
            [199, 10, 102, 103, 101, 21, 22, 102, 103],
            [199, 11, 102, 103, 101, 31, 32, 33, 34, 35, 102, 103],
        ]
    )
    proc.tokenizer.pad_token_id = 102
    examples = [
        {
            "conversation": [
                {"role": "user", "content": "short question"},
                {"role": "assistant", "content": "short answer"},
            ]
        },
        {
            "conversation": [
                {"role": "user", "content": "long question"},
                {"role": "assistant", "content": "longer answer"},
            ]
        },
    ]

    batch = collate.nemotron_omni_collate_fn(examples, proc, pad_to_multiple_of=1)

    assert batch["attention_mask"][0].tolist() == [1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0]
    assert torch.all(batch["loss_mask"][0, 9:] == 0)
    assert batch["loss_mask"][0].sum() > 0
    assert batch["loss_mask"][1].sum() > 0


def test_nemotron_omni_collate_rejects_unsupported_visual_keys():
    proc = _NemotronOmniProcessor(tokenized_rows=[[5, 6]])

    with pytest.raises(ValueError, match=r"visual_keys must be exactly \('pixel_values',\)"):
        collate.nemotron_omni_collate_fn(
            [{"conversation": [{"role": "user", "content": "text"}]}],
            proc,
            visual_keys=("pixel_values", "image_sizes"),
        )


def test_nemotron_omni_collator_rejects_literal_reserved_sound_tokens(monkeypatch):
    monkeypatch.setattr(
        nemotron_omni_collate, "build_assistant_loss_mask", _zero_assistant_loss_mask
    )
    proc = _NemotronOmniProcessor(tokenized_rows=[[5, NEMO_SO_TOKEN_ID, 6]])
    examples = [{"conversation": [{"role": "user", "content": "literal <so_embedding> token"}]}]

    with pytest.raises(ValueError, match="reserved sound placeholder '<so_embedding>' as text"):
        collate.nemotron_omni_collate_fn(examples, proc)


def test_nemotron_omni_collate_pads_physical_audio_independently_from_valid_lengths(monkeypatch):
    import megatron.bridge.models.nemotron.nemotron_omni.nemotron_omni_utils as omni_utils

    def _features(waveform, sampling_rate=16000, num_mel_bins=4):
        del sampling_rate
        physical_length, valid_length = (9, 8) if len(waveform) == 3 else (17, 16)
        return torch.ones(physical_length, num_mel_bins), valid_length

    monkeypatch.setattr(
        nemotron_omni_collate, "build_assistant_loss_mask", _zero_assistant_loss_mask
    )
    monkeypatch.setattr(omni_utils, "compute_mel_features_with_length", _features)
    proc = _NemotronOmniProcessor(
        tokenized_rows=[[5, NEMO_SO_TOKEN_ID, 6], [7, NEMO_SO_TOKEN_ID, 8]]
    )
    examples = [
        {
            "conversation": [{"role": "user", "content": "short"}],
            "audio": ([0.0, 0.1, -0.1], 16000),
        },
        {
            "conversation": [{"role": "user", "content": "long"}],
            "audio": ([0.0, 0.1, -0.1, 0.2], 16000),
        },
    ]

    batch = collate.nemotron_omni_collate_fn(examples, proc, num_mel_bins=4)

    assert batch["input_ids"].tolist() == [
        [5, NEMO_SO_START_TOKEN_ID, NEMO_SO_TOKEN_ID, NEMO_SO_END_TOKEN_ID, 6, 0],
        [7, NEMO_SO_START_TOKEN_ID, NEMO_SO_TOKEN_ID, NEMO_SO_TOKEN_ID, NEMO_SO_END_TOKEN_ID, 8],
    ]
    assert batch["sound_clips"].shape == (2, 17, 4)
    assert torch.all(batch["sound_clips"][0, 9:] == 0)
    assert batch["sound_length"].tolist() == [8, 16]


def test_nemotron_omni_collate_does_not_duplicate_existing_audio_framing(monkeypatch):
    import megatron.bridge.models.nemotron.nemotron_omni.nemotron_omni_utils as omni_utils

    monkeypatch.setattr(
        nemotron_omni_collate, "build_assistant_loss_mask", _zero_assistant_loss_mask
    )
    monkeypatch.setattr(
        omni_utils,
        "compute_mel_features_with_length",
        lambda waveform, sampling_rate=16000, num_mel_bins=128: (torch.ones(9, num_mel_bins), 8),
    )
    proc = _NemotronOmniProcessor(
        tokenized_rows=[[5, NEMO_SO_START_TOKEN_ID, NEMO_SO_TOKEN_ID, NEMO_SO_END_TOKEN_ID, 6, 7]]
    )
    examples = [
        {
            "conversation": [{"role": "user", "content": "framed audio"}],
            "audio": ([0.0, 0.1, -0.1], 16000),
        }
    ]

    batch = collate.nemotron_omni_collate_fn(examples, proc)

    assert batch["input_ids"].tolist() == [
        [5, NEMO_SO_START_TOKEN_ID, NEMO_SO_TOKEN_ID, NEMO_SO_END_TOKEN_ID, 6, 7]
    ]


@pytest.mark.parametrize(
    "tokenized_row",
    (
        [5, NEMO_SO_START_TOKEN_ID, NEMO_SO_TOKEN_ID, 6, 7],
        [5, NEMO_SO_TOKEN_ID, NEMO_SO_END_TOKEN_ID, 6, 7],
    ),
)
def test_nemotron_omni_collate_rejects_partially_framed_audio_placeholder(
    monkeypatch, tokenized_row
):
    import megatron.bridge.models.nemotron.nemotron_omni.nemotron_omni_utils as omni_utils

    monkeypatch.setattr(
        nemotron_omni_collate, "build_assistant_loss_mask", _zero_assistant_loss_mask
    )
    monkeypatch.setattr(
        omni_utils,
        "compute_mel_features_with_length",
        lambda waveform, sampling_rate=16000, num_mel_bins=128: (torch.ones(9, num_mel_bins), 8),
    )
    proc = _NemotronOmniProcessor(tokenized_rows=[tokenized_row])
    examples = [
        {
            "conversation": [{"role": "user", "content": "malformed audio"}],
            "audio": ([0.0, 0.1, -0.1], 16000),
        }
    ]

    with pytest.raises(ValueError, match="must have both <so_start> and <so_end>"):
        collate.nemotron_omni_collate_fn(examples, proc)


def test_nemotron_omni_collate_rejects_disjoint_audio_placeholder_runs(monkeypatch):
    import megatron.bridge.models.nemotron.nemotron_omni.nemotron_omni_utils as omni_utils

    monkeypatch.setattr(
        nemotron_omni_collate, "build_assistant_loss_mask", _zero_assistant_loss_mask
    )
    monkeypatch.setattr(
        omni_utils,
        "compute_mel_features_with_length",
        lambda waveform, sampling_rate=16000, num_mel_bins=128: (torch.ones(9, num_mel_bins), 8),
    )
    proc = _NemotronOmniProcessor(tokenized_rows=[[5, NEMO_SO_TOKEN_ID, 6, NEMO_SO_TOKEN_ID, 7]])
    examples = [
        {
            "conversation": [{"role": "user", "content": "two audio placeholders"}],
            "audio": ([0.0, 0.1, -0.1], 16000),
        }
    ]

    with pytest.raises(ValueError, match="one contiguous audio placeholder block"):
        collate.nemotron_omni_collate_fn(examples, proc)


def test_nemotron_omni_collate_rejects_mixed_audio_and_no_audio_samples():
    proc = _NemotronOmniProcessor(tokenized_rows=[[5, NEMO_SO_TOKEN_ID, 6], [7, 8, 9]])
    examples = [
        {"conversation": [{"role": "user", "content": "audio"}], "audio": ([0.0, 0.1], 16000)},
        {"conversation": [{"role": "user", "content": "text"}]},
    ]

    with pytest.raises(ValueError, match="does not support mixing audio and no-audio samples"):
        collate.nemotron_omni_collate_fn(examples, proc)


def test_nemotron_omni_collate_loads_audio_path_when_no_placeholder_exists(monkeypatch):
    import megatron.bridge.models.nemotron.nemotron_omni.nemotron_omni_utils as omni_utils

    loaded_paths = []
    monkeypatch.setattr(
        nemotron_omni_collate, "build_assistant_loss_mask", _zero_assistant_loss_mask
    )
    monkeypatch.setattr(
        omni_utils,
        "load_audio",
        lambda path, target_sr=16000: loaded_paths.append((path, target_sr)) or [0.0, 0.1],
    )
    monkeypatch.setattr(
        omni_utils,
        "compute_mel_features_with_length",
        lambda waveform, sampling_rate=16000, num_mel_bins=128: (torch.ones(1, num_mel_bins), 1),
    )

    proc = _NemotronOmniProcessor(tokenized_rows=[[5, 6, 7]])
    examples = [
        {
            "conversation": [
                {"role": "user", "content": "What is spoken?"},
                {"role": "assistant", "content": "hello"},
            ],
            "audio_path": "/tmp/audio.wav",
            "max_audio_duration": 1.0,
        }
    ]

    batch = collate.nemotron_omni_collate_fn(examples, proc)

    assert loaded_paths == [("/tmp/audio.wav", 16000)]
    assert batch["input_ids"].tolist() == [
        [5, NEMO_SO_START_TOKEN_ID, NEMO_SO_TOKEN_ID, NEMO_SO_END_TOKEN_ID, 6, 7]
    ]
    assert batch["sound_clips"].shape == (1, 1, 128)
    assert batch["sound_length"].tolist() == [1]


def test_nemotron_omni_video_collate_requires_temporal_embedder():
    proc = _NemotronOmniProcessor()
    examples = [
        {
            "conversation": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Watch this."},
                        {"type": "video", "path": "/tmp/video.mp4"},
                    ],
                },
                {"role": "assistant", "content": [{"type": "text", "text": "an event"}]},
            ]
        }
    ]

    with pytest.raises(ValueError, match="requires use_temporal_video_embedder=True"):
        collate.nemotron_omni_collate_fn(examples, proc)


@pytest.mark.parametrize("use_temporal_video_embedder", [False, True])
def test_nemotron_omni_collate_rejects_legacy_fixed_tile_processor(use_temporal_video_embedder):
    proc = _NemotronOmniProcessor(tokenized_rows=[[5, 6]])
    proc.image_processor = type("LegacyImageProcessor", (), {"max_num_tiles": 4})()

    with pytest.raises(ValueError, match="dynamic-resolution image processor"):
        collate.nemotron_omni_collate_fn(
            [{"conversation": [{"role": "user", "content": "text"}]}],
            proc,
            use_temporal_video_embedder=use_temporal_video_embedder,
        )


def _heterogeneous_nemotron_examples():
    return [
        {
            "conversation": [
                {"role": "user", "content": [{"type": "text", "text": "text only"}]},
                {"role": "assistant", "content": "row zero answer"},
            ]
        },
        {
            "conversation": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": "image-1"},
                        {"type": "text", "text": "one image"},
                    ],
                },
                {"role": "assistant", "content": "row one answer"},
            ]
        },
        {
            "conversation": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": "image-2"},
                        {"type": "image", "image": "image-3"},
                        {"type": "text", "text": "two images"},
                    ],
                },
                {"role": "assistant", "content": "row two answer"},
            ]
        },
    ]


def _sentinel_assistant_loss_mask(
    example, input_ids, processor, skipped_tokens, **kwargs
):  # noqa: ARG001
    return torch.isin(input_ids, torch.tensor([11, 21, 31], device=input_ids.device)).to(
        dtype=torch.float32
    )


class _DynamicNemotronOmniProcessor:
    def __init__(self):
        self.tokenizer = _NemotronOmniTokenizer()
        self.image_processor = type("DynamicImageProcessor", (), {"max_num_patches": 64})()
        self.calls = []
        self.rows = [
            [10, 11, 2],
            [20, 93, 92, 94, 21, 2],
            [30, 93, 92, 92, 94, 32, 93, 92, 92, 94, 31, 2],
        ]

    def __call__(self, **kwargs):
        row_index = len(self.calls)
        self.calls.append(kwargs)
        assert kwargs["return_tensors"] is None
        output = {"input_ids": [self.rows[row_index]]}
        if kwargs.get("images") is not None:
            if row_index == 1:
                output["pixel_values"] = torch.ones(1, 3, 32, 32)
            else:
                output["pixel_values"] = [torch.ones(3, 32, 64), torch.ones(3, 64, 32)]
        return output


class _ExpandingDynamicNemotronOmniProcessor:
    def __init__(self):
        self.tokenizer = _NemotronOmniTokenizer()
        self.image_processor = type("DynamicImageProcessor", (), {})()

    def __call__(self, **kwargs):
        assert kwargs["return_tensors"] is None
        return {
            "input_ids": [
                [
                    20,
                    NEMO_IMG_START_TOKEN_ID,
                    *([NEMO_IMAGE_TOKEN_ID] * 4),
                    NEMO_IMG_END_TOKEN_ID,
                    21,
                ]
            ],
            "pixel_values": [torch.ones(3, 64, 64)],
        }


def test_nemotron_omni_dynamic_collate_handles_mixed_shapes_within_one_sample(monkeypatch):
    processor = _DynamicNemotronOmniProcessor()
    monkeypatch.setattr(
        nemotron_omni_collate, "build_assistant_loss_mask", _sentinel_assistant_loss_mask
    )

    batch = collate.nemotron_omni_collate_fn(_heterogeneous_nemotron_examples(), processor)

    assert batch["input_ids"].shape[0] == 3
    assert [(row == NEMO_IMAGE_TOKEN_ID).sum().item() for row in batch["input_ids"]] == [0, 1, 4]
    assert [(row == NEMO_IMG_START_TOKEN_ID).sum().item() for row in batch["input_ids"]] == [
        0,
        1,
        2,
    ]
    assert [(row == NEMO_IMG_END_TOKEN_ID).sum().item() for row in batch["input_ids"]] == [0, 1, 2]
    assert batch["imgs_sizes"].tolist() == [[32, 32], [32, 64], [64, 32]]
    assert batch["num_image_tiles"].tolist() == [1, 2, 2]
    assert batch["visual_inputs"].pixel_values.shape == (1, 20, 768)
    assert batch["attention_mask"].shape == batch["input_ids"].shape
    assert batch["labels"].shape == batch["input_ids"].shape
    assert batch["loss_mask"].shape == batch["input_ids"].shape
    assert batch["media_token_validity_mask"].shape == batch["input_ids"].shape
    assert torch.equal(
        batch["media_token_validity_mask"],
        (batch["input_ids"] == NEMO_IMAGE_TOKEN_ID) & batch["attention_mask"].bool(),
    )
    assert torch.all(batch["loss_mask"][batch["attention_mask"] == 0] == 0)
    assert torch.all(batch["labels"][batch["attention_mask"] == 0] == IGNORE_INDEX)


def test_nemotron_omni_collator_rejects_literal_reserved_image_tokens(monkeypatch):
    processor = _ExpandingDynamicNemotronOmniProcessor()
    monkeypatch.setattr(
        nemotron_omni_collate, "build_assistant_loss_mask", _sentinel_assistant_loss_mask
    )
    example = _heterogeneous_nemotron_examples()[1]
    example["conversation"][0]["content"].append({"type": "text", "text": "literal <image>"})
    with pytest.raises(ValueError, match="reserved image placeholder '<image>' as text"):
        collate.nemotron_omni_collate_fn([example], processor, pad_to_multiple_of=1)


def test_nemotron_omni_expanded_collate_emits_one_placeholder_per_temporal_feature(monkeypatch):
    processor = _NemotronOmniProcessor()
    input_ids = torch.tensor(
        [[10, NEMO_IMG_START_TOKEN_ID, NEMO_IMAGE_TOKEN_ID, NEMO_IMG_END_TOKEN_ID, 11]]
    )
    prepared = {
        "input_ids": input_ids,
        "attention_mask": torch.ones_like(input_ids),
        "visual_inputs": GenericVisualInputs(pixel_values=torch.ones(1, 1, 768)),
        "imgs_sizes": torch.tensor([[512, 512], [512, 512]]),
        "num_frames": torch.tensor([2]),
    }
    examples = [{"conversation": [{"role": "user", "content": "one tubelet"}]}]
    monkeypatch.setattr(
        nemotron_omni_collate,
        "_prepare_temporal_rows",
        lambda *args, **kwargs: (prepared, examples, torch.ones(1, dtype=torch.long), [1]),
    )
    monkeypatch.setattr(
        nemotron_omni_collate, "build_assistant_loss_mask", _zero_assistant_loss_mask
    )

    batch = collate.nemotron_omni_collate_fn(
        examples, processor, use_temporal_video_embedder=True, patch_dim=16, pad_to_multiple_of=1
    )

    assert int((batch["input_ids"] == NEMO_IMAGE_TOKEN_ID).sum().item()) == 256
    assert int(batch["attention_mask"].sum().item()) == 260


# ---------------------------------------------------------------------------
# Megatron-LM: audio placeholders, VLM-step inputs, video files, truncation
# ---------------------------------------------------------------------------


def test_nemotron_omni_collate_uses_mask_length_for_audio_placeholders(monkeypatch):
    monkeypatch.setattr(
        nemotron_omni_collate, "build_assistant_loss_mask", _zero_assistant_loss_mask
    )
    monkeypatch.setattr(
        omni_utils,
        "compute_mel_features_with_length",
        lambda waveform, sampling_rate=16000, num_mel_bins=128: (torch.ones(9, num_mel_bins), 8),
    )

    proc = _NemotronOmniProcessor(tokenized_rows=[[5, NEMO_SO_TOKEN_ID, 6, 7]])
    examples = [
        {
            "conversation": [
                {"role": "user", "content": "<|audio_1|> What is spoken?"},
                {"role": "assistant", "content": "hello"},
            ],
            "audio": ([0.0, 0.1, -0.1], 16000),
        }
    ]

    batch = collate.nemotron_omni_collate_fn(examples, proc)

    assert "<so_embedding>" in proc.tokenizer.tokenized_texts[0]
    assert batch["input_ids"].tolist() == [
        [5, NEMO_SO_START_TOKEN_ID, NEMO_SO_TOKEN_ID, NEMO_SO_END_TOKEN_ID, 6, 7]
    ]
    assert batch["sound_clips"].shape == (1, 9, 128)
    assert batch["sound_length"].tolist() == [8]
    assert batch["visual_inputs"] is None
    assert batch["media_token_validity_mask"].tolist() == [
        [False, False, True, False, False, False]
    ]


def test_vlm_collate_hands_image_inputs_to_the_vlm_step(monkeypatch):
    monkeypatch.setattr(
        nemotron_omni_collate, "build_assistant_loss_mask", _sentinel_assistant_loss_mask
    )
    examples = _heterogeneous_nemotron_examples()
    expected = collate.nemotron_omni_collate_fn(
        examples, _DynamicNemotronOmniProcessor(), pad_to_multiple_of=1
    )

    batch = collate.nemotron_omni_vlm_collate_fn(
        examples, _DynamicNemotronOmniProcessor(), pad_to_multiple_of=1
    )

    visual = batch["visual_inputs"]
    assert sorted(visual) == [
        "imgs_sizes",
        "media_token_validity_mask",
        "num_frames",
        "pixel_values",
    ]
    assert torch.equal(visual["pixel_values"], expected["visual_inputs"].pixel_values)
    for key in ("imgs_sizes", "num_frames", "media_token_validity_mask"):
        assert key not in batch
        assert torch.equal(visual[key], expected[key])
    for key in (
        "input_ids",
        "labels",
        "loss_mask",
        "position_ids",
        "attention_mask",
        "num_image_tiles",
    ):
        assert torch.equal(batch[key], expected[key])


def test_vlm_collate_hands_sound_inputs_to_the_vlm_step(monkeypatch):
    monkeypatch.setattr(
        nemotron_omni_collate, "build_assistant_loss_mask", _zero_assistant_loss_mask
    )
    monkeypatch.setattr(
        omni_utils,
        "compute_mel_features_with_length",
        lambda waveform, sampling_rate=16000, num_mel_bins=128: (torch.ones(9, num_mel_bins), 8),
    )
    examples = [
        {
            "conversation": [
                {"role": "user", "content": "<|audio_1|> What is spoken?"},
                {"role": "assistant", "content": "hello"},
            ],
            "audio": ([0.0, 0.1, -0.1], 16000),
        }
    ]

    batch = collate.nemotron_omni_vlm_collate_fn(
        examples, _NemotronOmniProcessor(tokenized_rows=[[5, NEMO_SO_TOKEN_ID, 6, 7]])
    )

    visual = batch["visual_inputs"]
    assert sorted(visual) == ["media_token_validity_mask", "sound_clips", "sound_length"]
    assert visual["sound_clips"].shape == (1, 9, 128)
    assert visual["sound_length"].tolist() == [8]


def test_vlm_step_passes_the_collated_inputs_to_the_omni_model_by_name():
    # The VLM step forwards ``visual_inputs`` entries the model's forward accepts. Name each one,
    # rather than relying on the forward's ``**kwargs``, which drops unknown names.
    parameters = inspect.signature(Nemotron35SuperVLModel.forward).parameters
    for key in ("pixel_values", *nemotron_omni_collate._VLM_STEP_MODEL_INPUTS):
        assert key in parameters, key
    model = SimpleNamespace(forward=Nemotron35SuperVLModel.forward)
    visual = {
        key: torch.zeros(1)
        for key in ("pixel_values", *nemotron_omni_collate._VLM_STEP_MODEL_INPUTS)
    }
    assert vlm_step._filter_visual_kwargs(model, visual).keys() == visual.keys()


def test_decoding_video_files_is_not_ported():
    with pytest.raises(NotImplementedError, match="pass decoded frames"):
        nemotron_omni_collate._video_frames(b"mp4 bytes", video_fps=1.0, video_nframes=8)
    with pytest.raises(NotImplementedError, match="pass decoded frames"):
        nemotron_omni_collate._video_frames("clip.mp4", video_fps=1.0, video_nframes=8)


def test_adjust_image_tokens_sets_each_image_span_and_right_pads_rows():
    adjusted = adjust_image_tokens(
        {
            "input_ids": torch.tensor([[1, 7, 5, 8, 2], [3, 7, 5, 8, 0]]),
            "attention_mask": torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 1, 0]]),
        },
        torch.tensor([3, 1]),
        7,
        8,
        padding_values={"input_ids": 0, "attention_mask": 0},
    )

    assert adjusted["input_ids"].tolist() == [[1, 7, 5, 5, 5, 8, 2], [3, 7, 5, 8, 0, 0, 0]]
    assert adjusted["attention_mask"].tolist() == [[1, 1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 0, 0, 0]]


# A text question and answer, then a question about an image whose placeholder is token 11.
_TEXT_EXCHANGE_THEN_IMAGE_QUESTION = [
    *(199, 10, 102, 103, 101, 21, 22, 102, 103),
    *(199, NEMO_IMG_START_TOKEN_ID, NEMO_IMAGE_TOKEN_ID, NEMO_IMG_END_TOKEN_ID),
    *(11, 102, 103, 101, 31, 32, 102, 103),
]


def _collate_text_exchange_then_image_question(sequence_length):
    processor = _NemotronOmniProcessor(tokenized_rows=[_TEXT_EXCHANGE_THEN_IMAGE_QUESTION])
    processor.tokenizer.added_tokens_decoder = {102: "<|im_end|>"}
    examples = [
        {
            "conversation": [
                {"role": "user", "content": "first question"},
                {"role": "assistant", "content": "first answer"},
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": "receipt"},
                        {"type": "text", "text": "second question"},
                    ],
                },
                {"role": "assistant", "content": "second answer"},
            ]
        }
    ]
    return collate.nemotron_omni_collate_fn(examples, processor, sequence_length=sequence_length)


@pytest.mark.parametrize("sequence_length", [10, 11])
def test_nemotron_omni_collate_rejects_truncation_that_cuts_a_later_image(sequence_length):
    # The first answer stays supervised, so only the media check rejects these cuts. 10 cuts the
    # whole image span, 11 only its placeholder.
    with pytest.raises(ValueError, match=r"would cut Nemotron Omni media tokens in rows \[0\]"):
        _collate_text_exchange_then_image_question(sequence_length)


def test_nemotron_omni_collate_truncates_text_after_all_media():
    batch = _collate_text_exchange_then_image_question(13)

    assert batch["input_ids"].tolist() == [_TEXT_EXCHANGE_THEN_IMAGE_QUESTION[:13]]
    assert batch["labels"][0, 4:8].tolist() == [21, 22, 102, 103]
    # The model's media merge finds the image's placeholder for its one projected feature.
    merged = Nemotron35SuperVLModel._merge_projected_media(
        torch.zeros(13, 1, 4),
        batch["input_ids"],
        torch.ones(int(batch["num_image_tiles"].sum()), 4),
        NEMO_IMAGE_TOKEN_ID,
        batch["media_token_validity_mask"],
    )
    assert merged[11, 0].tolist() == [1.0, 1.0, 1.0, 1.0]


def test_nemotron_omni_collate_rejects_truncation_that_cuts_audio_placeholders(monkeypatch):
    monkeypatch.setattr(
        nemotron_omni_collate, "build_assistant_loss_mask", _zero_assistant_loss_mask
    )
    monkeypatch.setattr(
        omni_utils,
        "compute_mel_features_with_length",
        lambda waveform, sampling_rate=16000, num_mel_bins=128: (torch.ones(9, num_mel_bins), 8),
    )
    examples = [
        {
            "conversation": [{"role": "user", "content": "<|audio_1|> What is spoken?"}],
            "audio": ([0.0, 0.1, -0.1], 16000),
        }
    ]
    processor = _NemotronOmniProcessor(tokenized_rows=[[5, NEMO_SO_TOKEN_ID, 6, 7]])

    # The collated row is [5, <so_start>, <so_embedding>, <so_end>, 6, 7].
    with pytest.raises(ValueError, match=r"would cut Nemotron Omni media tokens in rows \[0\]"):
        collate.nemotron_omni_collate_fn(examples, processor, sequence_length=2)


# ---------------------------------------------------------------------------
# Bridge: media helpers
# ---------------------------------------------------------------------------


def test_compute_mel_features_preserves_physical_rows_and_mask_length(monkeypatch):
    extractor_kwargs = {}

    class _Extractor:
        def __call__(self, waveform, **kwargs):
            del waveform
            extractor_kwargs.update(kwargs)
            return {
                "input_features": torch.ones(1, 9, 4),
                "attention_mask": torch.tensor([[1, 1, 1, 1, 1, 1, 1, 1, 0]]),
            }

    monkeypatch.setattr(
        omni_utils, "_parakeet_feature_extractor", lambda num_mel_bins, sampling_rate: _Extractor()
    )

    mel, valid_length = compute_mel_features_with_length([0.0] * 1280, num_mel_bins=4)

    assert mel.shape == (9, 4)
    assert valid_length == 8
    assert extractor_kwargs["return_attention_mask"] is True


@pytest.mark.parametrize(
    ("attention_mask", "match"),
    [
        (torch.tensor([[1, 0, 1]]), "contiguous valid prefix"),
        (torch.tensor([[0, 0, 0]]), "at least one valid frame"),
        (torch.tensor([[1.0, 0.5, 0.0]]), "binary values"),
    ],
)
def test_valid_audio_feature_lengths_rejects_invalid_masks(attention_mask, match):
    with pytest.raises(ValueError, match=match):
        valid_audio_feature_lengths(attention_mask, num_frames=3)


def test_real_parakeet_extractor_marks_centered_stft_boundary_frame_invalid():
    mel, valid_length = compute_mel_features_with_length(np.zeros(1280, dtype=np.float32))

    assert mel.shape == (9, 128)
    assert valid_length == 8


def test_temporal_model_frames_duplicates_single_frame_for_temporal_embedder():
    frame = object()

    assert temporal_model_frames([frame], 2) == [frame, frame]


def test_temporal_model_frames_preserves_odd_trailing_group_for_mcore_padding():
    frames = [object(), object(), object()]

    assert temporal_model_frames(frames, 2) == frames


def test_temporal_model_frames_preserves_zero_and_non_temporal_inputs():
    frame = object()

    assert temporal_model_frames([], 2) == []
    assert temporal_model_frames([frame], 1) == [frame]


def test_temporal_model_frames_rejects_invalid_patch_size():
    with pytest.raises(ValueError, match="must be greater than 0"):
        temporal_model_frames([object()], 0)


def test_processor_patchify_temporal_frames_preserves_processor_pixels_and_sizes():
    class _VideoImageProcessor:
        _is_video_mode = False

        def __call__(self, *, images, return_tensors):
            assert self._is_video_mode is True
            assert len(images) == 2
            assert return_tensors is None
            return {
                "pixel_values": torch.arange(2 * 3 * 32 * 64, dtype=torch.float32).reshape(
                    2, 3, 32, 64
                ),
                "imgs_sizes": [(32, 64), (32, 64)],
                "num_tokens": [2, 2],
            }

    image_processor = _VideoImageProcessor()

    patches, imgs_sizes = processor_patchify_temporal_frames(
        [object(), object()], image_processor=image_processor, patch_dim=16
    )

    assert patches.shape == (1, 16, 768)
    assert imgs_sizes.tolist() == [[32, 64], [32, 64]]
    assert image_processor._is_video_mode is False
    first_patch = patches[0, 0].reshape(3, 16, 16)
    expected = torch.arange(3 * 32 * 64, dtype=torch.float32).reshape(3, 32, 64)[:, :16, :16]
    assert torch.equal(first_patch, expected)


def test_temporal_tubelet_feature_counts_uses_each_post_resize_grid():
    counts = temporal_tubelet_feature_counts(
        torch.tensor([[384, 672], [384, 672], [352, 704], [352, 704]]),
        torch.tensor([2, 2]),
        temporal_patch_size=2,
        patch_dim=16,
    )

    assert counts.tolist() == [252, 242]


def test_temporal_tubelet_feature_counts_preserves_incomplete_final_group():
    counts = temporal_tubelet_feature_counts(
        torch.tensor([[384, 672], [384, 672], [384, 672]]),
        torch.tensor([3]),
        temporal_patch_size=2,
        patch_dim=16,
    )

    assert counts.tolist() == [252, 252]


def test_temporal_tubelet_feature_counts_rejects_mixed_grids_within_tubelet():
    with pytest.raises(ValueError, match="inconsistent frame sizes"):
        temporal_tubelet_feature_counts(
            torch.tensor([[384, 672], [352, 704]]),
            torch.tensor([2]),
            temporal_patch_size=2,
            patch_dim=16,
        )
