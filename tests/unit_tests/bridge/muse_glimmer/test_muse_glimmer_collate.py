# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""The Muse collator and its registration for the Muse Glimmer and Muse Spark Open processors.

The collator tests are Megatron Bridge's (c935cf1354b6b5e953b5fddc2d031e6237374be6,
tests/unit_tests/models/muse_glimmer/test_collate.py and
tests/unit_tests/models/muse_spark_open/test_muse_spark_open_collate.py) with MLM's module paths.
"""

import pytest
import torch

from megatron.bridge.data.collators.registry import always_use_model_collate, resolve_model_collate
from megatron.bridge.data.datasets.direct_sft import DirectSFTDataset
from megatron.bridge.data.energon.hf_task_encoder import HFTaskEncoder
from megatron.bridge.models.muse.muse_glimmer.muse_glimmer_collate import muse_glimmer_collate_fn

pytestmark = pytest.mark.unit

_LOSS_MASK = (
    "megatron.bridge.models.muse.muse_glimmer.muse_glimmer_collate.build_assistant_loss_mask"
)


class _Tokenizer:
    pad_token_id = 0
    padding_side = "left"
    all_special_ids = []

    def __call__(self, text, **kwargs):
        del kwargs
        return {"input_ids": [ord(char) for char in text]}


class _MuseGlimmerProcessor:
    def __init__(self) -> None:
        self.tokenizer = _Tokenizer()

    def apply_chat_template(self, conversations, **kwargs):
        assert kwargs["tokenize"] is True
        assert kwargs["padding"] in {True, False}
        assert self.tokenizer.padding_side == "right"
        batch_size = len(conversations)
        length = 4 if kwargs["padding"] else 3 + len(conversations[0])
        return {
            "input_ids": torch.arange(11, 11 + length).unsqueeze(0).expand(batch_size, -1).clone(),
            "attention_mask": torch.ones(batch_size, length, dtype=torch.long),
            "pixel_values": torch.arange(24, dtype=torch.float32).reshape(2, 12),
            "image_grid_thw": torch.tensor([[1, 2, 4]]),
        }


@pytest.mark.parametrize("processor_type", ["MuseGlimmerProcessor", "MuseSparkProcessor"])
def test_muse_processors_resolve_the_family_collator(processor_type):
    assert resolve_model_collate(processor_type) is muse_glimmer_collate_fn
    assert not always_use_model_collate(processor_type)


@pytest.mark.parametrize("processor_type", ["MuseGlimmerProcessor", "MuseSparkProcessor"])
def test_direct_sft_dataset_selects_the_collator_by_processor_class(processor_type):
    # The direct Hugging Face and mock VLM SFT datasets pick it by the processor's class name.
    processor = type(processor_type, (_MuseGlimmerProcessor,), {})()
    examples = [{"conversation": [{"role": "user", "content": "image"}]}]
    dataset = DirectSFTDataset(base_examples=examples, target_length=1, processor=processor)
    assert dataset.collate_fn.args[0] is muse_glimmer_collate_fn


def test_muse_glimmer_collator_builds_shifted_labels_and_visual_inputs(monkeypatch):
    monkeypatch.setattr(_LOSS_MASK, lambda *args, **kwargs: torch.tensor([0.0, 0.0, 1.0, 1.0]))
    processor = _MuseGlimmerProcessor()
    batch = muse_glimmer_collate_fn(
        [
            {
                "conversation": [
                    {"role": "user", "content": "image"},
                    {"role": "assistant", "content": "ok"},
                ]
            }
        ],
        processor,
        pad_to_multiple_of=1,
    )

    assert processor.tokenizer.padding_side == "left"
    assert torch.equal(batch["labels"], torch.tensor([[-100, 13, 14, -100]]))
    assert torch.equal(batch["loss_mask"], torch.tensor([[0.0, 1.0, 1.0, 0.0]]))
    assert torch.equal(
        batch["visual_inputs"].pixel_values, torch.arange(24, dtype=torch.float32).reshape(2, 12)
    )
    assert torch.equal(batch["visual_inputs"].image_grid_thw, torch.tensor([[1, 2, 4]]))
    assert "pixel_values" not in batch


def test_muse_glimmer_collator_packs_sequences_and_concatenates_visual_inputs(monkeypatch):
    monkeypatch.setattr(
        _LOSS_MASK,
        lambda _example, input_ids, *_args, **_kwargs: torch.cat(
            [torch.zeros(1), torch.ones(input_ids.numel() - 1)]
        ),
    )
    processor = _MuseGlimmerProcessor()
    examples = [
        {"conversation": [{"role": "user", "content": "image"}]},
        {
            "conversation": [
                {"role": "user", "content": "image"},
                {"role": "assistant", "content": "ok"},
            ]
        },
    ]

    batch = muse_glimmer_collate_fn(
        examples,
        processor,
        sequence_length=16,
        enable_in_batch_packing=True,
        in_batch_packing_pad_to_multiple_of=4,
    )

    assert processor.tokenizer.padding_side == "left"
    assert batch["input_ids"].shape == (1, 12)
    assert torch.equal(batch["cu_seqlens_q"], torch.tensor([0, 4, 9], dtype=torch.int32))
    assert torch.equal(batch["cu_seqlens_q_padded"], torch.tensor([0, 4, 12], dtype=torch.int32))
    assert batch["visual_inputs"].pixel_values.shape == (4, 12)
    assert torch.equal(batch["visual_inputs"].image_grid_thw, torch.tensor([[1, 2, 4], [1, 2, 4]]))


def test_muse_glimmer_collator_runs_under_the_energon_task_encoder(monkeypatch):
    monkeypatch.setattr(_LOSS_MASK, lambda *args, **kwargs: torch.tensor([0.0, 0.0, 1.0, 1.0]))
    examples = [
        {
            "conversation": [
                {"role": "user", "content": "image"},
                {"role": "assistant", "content": "ok"},
            ]
        }
    ]
    encoder = HFTaskEncoder(
        processor=_MuseGlimmerProcessor(),
        collate_fn=muse_glimmer_collate_fn,
        seq_length=16,
        pad_to_multiple_of=1,
        min_pixels=1024,
        max_pixels=4096,
    )

    batch = encoder.collate_fn(examples)

    expected = muse_glimmer_collate_fn(
        examples, _MuseGlimmerProcessor(), sequence_length=16, pad_to_multiple_of=1
    )
    assert batch.keys() == expected.keys()
    for key in ("input_ids", "labels", "loss_mask", "attention_mask", "position_ids"):
        assert torch.equal(batch[key], expected[key])
    assert torch.equal(batch["visual_inputs"].pixel_values, expected["visual_inputs"].pixel_values)
    assert torch.equal(
        batch["visual_inputs"].image_grid_thw, expected["visual_inputs"].image_grid_thw
    )
