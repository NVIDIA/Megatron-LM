# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""The Gemma 4 collator and its registration for the Gemma 4 processor.

Ported from Megatron Bridge's collator tests at c935cf1354b6b5e953b5fddc2d031e6237374be6
(tests/unit_tests/data/collators/test_model_collators.py): the Gemma 4 tests and the tests of the
Ministral 3 collator it wraps.
"""

import pytest
import torch

import megatron.bridge.models.gemma.gemma_vl.gemma4_vl_collate as gemma4_vl_collate
from megatron.bridge.data.collators.registry import always_use_model_collate, resolve_model_collate


def test_model_collate_registry_rejects_unknown_processor():
    with pytest.raises(ValueError, match="No VLM collate function"):
        resolve_model_collate("UnknownProcessor")


def test_gemma4_processor_does_not_force_its_collator():
    assert not always_use_model_collate("Gemma4Processor")


def test_gemma4_processor_registered_in_collate_fns():
    """Gemma4Processor must resolve to its model-owned collator."""
    assert resolve_model_collate("Gemma4Processor") is gemma4_vl_collate.gemma4_vl_collate_fn


def test_gemma4_vl_collate_fn_declares_gemma4_boundaries(monkeypatch):
    """Gemma4 wraps Ministral3 collation with explicit Gemma4 assistant boundaries."""
    captured = {}

    def _fake_ministral3_collate_fn(
        examples, processor, *, assistant_mask_boundary_config=None, **kwargs
    ):
        captured["examples"] = examples
        captured["processor"] = processor
        captured["boundary_config"] = assistant_mask_boundary_config
        captured["kwargs"] = kwargs
        return {"input_ids": torch.tensor([[1]])}

    class _Processor:
        class _Tok:
            def __call__(self, text, add_special_tokens=False):
                mapping = {"<|turn>model\n": [202], "<turn|>": [203]}
                return {"input_ids": mapping[text]}

        tokenizer = _Tok()

    examples = [{"conversation": []}]
    processor = _Processor()
    monkeypatch.setattr(gemma4_vl_collate, "ministral3_collate_fn", _fake_ministral3_collate_fn)

    batch = gemma4_vl_collate.gemma4_vl_collate_fn(
        examples,
        processor,
        sequence_length=256,
        pad_to_max_length=True,
        pad_to_multiple_of=32,
        enable_in_batch_packing=True,
        in_batch_packing_pad_to_multiple_of=8,
    )

    assert batch["input_ids"].tolist() == [[1]]
    assert captured["examples"] == examples
    assert captured["processor"] is processor
    assert captured["boundary_config"].role_start_tokens == {"assistant": [202]}
    assert captured["boundary_config"].role_end_tokens == {"assistant": [203]}
    assert captured["kwargs"]["sequence_length"] == 256
    assert captured["kwargs"]["pad_to_max_length"] is True
    assert captured["kwargs"]["pad_to_multiple_of"] == 32
    assert captured["kwargs"]["enable_in_batch_packing"] is True
    assert captured["kwargs"]["in_batch_packing_pad_to_multiple_of"] == 8


class _Ministral3InstructionProcessor:
    """Minimal Ministral3 processor stub without HF generation mask support."""

    chat_template = "{{ messages }}"

    class _Tok:
        pad_token_id = 0
        pad_token = "<pad>"
        eos_token = "</s>"
        added_tokens_decoder = {}
        chat_template = "{{ messages }}"

        def encode(self, text, add_special_tokens=False):
            return self(text, add_special_tokens=add_special_tokens)["input_ids"]

        def __call__(self, text, add_special_tokens=False, **kwargs):
            mapping = {"[/INST]": [30], "</s>": [2]}
            return {"input_ids": mapping.get(text, [99])}

    def __init__(self):
        self.tokenizer = self._Tok()
        self.padding_values = []

    def apply_chat_template(self, conversations, tokenize=False, **kwargs):
        if not tokenize:
            return "<s>[INST]question[/INST]answer</s>"
        if kwargs.get("return_tensors") == "pt":
            self.padding_values.append(kwargs["padding"])
        return {"input_ids": torch.tensor([[1, 11, 30, 31, 2]], dtype=torch.long)}


def test_ministral3_collate_uses_declared_instruction_boundaries_without_generation_template():
    """Ministral3 templates lack HF generation blocks, so the collator must declare boundaries."""
    examples = [
        {
            "conversation": [
                {"role": "user", "content": [{"type": "text", "text": "question"}]},
                {"role": "assistant", "content": [{"type": "text", "text": "answer"}]},
            ]
        }
    ]

    batch = gemma4_vl_collate.ministral3_collate_fn(examples, _Ministral3InstructionProcessor())

    assert batch["loss_mask"].tolist() == [[0.0, 0.0, 1.0, 1.0, 0.0]]
    assert batch["labels"].tolist() == [[-100, -100, 31, 2, -100]]


def test_ministral3_packed_collate_processes_unpadded_rows_directly():
    processor = _Ministral3InstructionProcessor()
    examples = [
        {
            "conversation": [
                {"role": "user", "content": [{"type": "text", "text": text}]},
                {"role": "assistant", "content": [{"type": "text", "text": "answer"}]},
            ]
        }
        for text in ("first", "second")
    ]

    batch = gemma4_vl_collate.ministral3_collate_fn(
        examples,
        processor,
        sequence_length=8,
        enable_in_batch_packing=True,
        in_batch_packing_pad_to_multiple_of=4,
    )

    assert processor.padding_values == [False, False]
    assert batch["input_ids"].shape == (1, 16)
    assert batch["cu_seqlens_q"].tolist() == [0, 5, 10]


def test_ministral3_nonpacked_collate_supervises_each_rows_last_real_token(monkeypatch):
    class _MixedLengthProcessor(_Ministral3InstructionProcessor):
        def apply_chat_template(self, conversations, tokenize=False, **kwargs):
            if not tokenize:
                return "rendered"
            return {
                "input_ids": torch.tensor([[1, 11, 30, 31, 2], [1, 30, 2, 0, 0]]),
                "attention_mask": torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 0, 0]]),
            }

    monkeypatch.setattr(
        gemma4_vl_collate,
        "extract_skipped_token_ids",
        lambda processor: torch.empty(0, dtype=torch.long),
    )
    monkeypatch.setattr(gemma4_vl_collate, "_has_generation_chat_template", lambda processor: True)
    monkeypatch.setattr(
        gemma4_vl_collate, "infer_assistant_mask_boundary_config", lambda processor: None
    )
    monkeypatch.setattr(
        gemma4_vl_collate,
        "build_assistant_loss_mask",
        lambda example, input_ids, *args, **kwargs: torch.zeros_like(
            input_ids, dtype=torch.float32
        ),
    )
    examples = [{"conversation": [{"role": "user", "content": text}]} for text in ("long", "short")]

    batch = gemma4_vl_collate.ministral3_collate_fn(examples, _MixedLengthProcessor())

    assert batch["loss_mask"].tolist() == [[0.0, 0.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 0.0, 0.0]]
    assert batch["labels"][1].tolist() == [-100, 2, -100, -100, -100]


class _Gemma4MmTokenTypeProcessor(_Ministral3InstructionProcessor):
    def apply_chat_template(self, conversations, tokenize=False, **kwargs):
        result = super().apply_chat_template(conversations, tokenize=tokenize, **kwargs)
        if isinstance(result, dict):
            batch_size = len(conversations)
            result["input_ids"] = result["input_ids"].expand(batch_size, -1).clone()
            result["mm_token_type_ids"] = (
                torch.tensor([[0, 1, 1, 0, 0]], dtype=torch.long).expand(batch_size, -1).clone()
            )
        return result


def _mm_token_type_examples():
    return [
        {
            "conversation": [
                {"role": "user", "content": [{"type": "text", "text": text}]},
                {"role": "assistant", "content": [{"type": "text", "text": "answer"}]},
            ]
        }
        for text in ("first", "second")
    ]


def test_ministral3_collate_pads_mm_token_type_ids_with_sequence():
    batch = gemma4_vl_collate.ministral3_collate_fn(
        _mm_token_type_examples(),
        _Gemma4MmTokenTypeProcessor(),
        sequence_length=8,
        pad_to_multiple_of=8,
    )

    mm_token_type_ids = batch["visual_inputs"].mm_token_type_ids
    assert "mm_token_type_ids" not in batch
    assert mm_token_type_ids.shape == batch["input_ids"].shape == (2, 8)
    assert mm_token_type_ids.tolist() == [[0, 1, 1, 0, 0, 0, 0, 0]] * 2


def test_ministral3_packed_collate_packs_mm_token_type_ids_with_sequence():
    batch = gemma4_vl_collate.ministral3_collate_fn(
        _mm_token_type_examples(),
        _Gemma4MmTokenTypeProcessor(),
        sequence_length=8,
        enable_in_batch_packing=True,
        in_batch_packing_pad_to_multiple_of=4,
    )

    mm_token_type_ids = batch["visual_inputs"].mm_token_type_ids
    assert "mm_token_type_ids" not in batch
    assert mm_token_type_ids.shape == batch["input_ids"].shape == (1, 16)
    assert mm_token_type_ids.tolist() == [[0, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0]]


class _Gemma4ProcessorBase:
    """Minimal Gemma4Processor stub for ministral3_collate_fn tests."""

    chat_template = "{% generation %}{{ messages }}{% endgeneration %}"

    class _Tok:
        pad_token_id = 0
        pad_token = "<pad>"
        added_tokens_decoder = {}
        eos_token = "<eos>"
        chat_template = "{% generation %}{{ messages }}{% endgeneration %}"

        def __call__(self, text, add_special_tokens=True, **kwargs):
            # Return minimal tokenized output: each word → one token id
            ids = list(range(1, len(text.split()) + 1))
            return {"input_ids": ids if ids else [1]}

    def __init__(self, include_position_ids=True):
        self.tokenizer = self._Tok()
        self._include_position_ids = include_position_ids

    def apply_chat_template(self, conversations, tokenize=False, **kwargs):
        if not tokenize:
            return "dummy text"
        seq_len = 8
        batch_size = len(conversations)
        if kwargs.get("return_assistant_tokens_mask"):
            return {"input_ids": [1] * seq_len, "assistant_masks": [0, 0, 0, 1, 1, 1, 1, 0]}
        result = {
            "input_ids": torch.ones(batch_size, seq_len, dtype=torch.long),
            "pixel_values": torch.randn(batch_size, 3, 224, 224),
        }
        if self._include_position_ids:
            result["image_position_ids"] = torch.zeros(batch_size, 196, 2, dtype=torch.long)
        return result


def test_ministral3_collate_wraps_image_position_ids_in_visual_inputs():
    """image_position_ids returned by processor ends up inside GenericVisualInputs."""
    proc = _Gemma4ProcessorBase(include_position_ids=True)
    examples = [
        {
            "conversation": [
                {
                    "role": "user",
                    "content": [{"type": "image"}, {"type": "text", "text": "describe"}],
                },
                {"role": "assistant", "content": [{"type": "text", "text": "ok"}]},
            ]
        }
    ]
    batch = gemma4_vl_collate.ministral3_collate_fn(examples, proc)

    assert "visual_inputs" in batch
    vi = batch["visual_inputs"]
    assert vi is not None
    assert hasattr(vi, "image_position_ids")
    assert vi.image_position_ids is not None


def test_ministral3_collate_no_image_position_ids_excluded():
    """When processor returns no image_position_ids, the field stays None in visual_inputs."""
    proc = _Gemma4ProcessorBase(include_position_ids=False)
    examples = [
        {
            "conversation": [
                {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "hi"}]},
                {"role": "assistant", "content": [{"type": "text", "text": "ok"}]},
            ]
        }
    ]
    batch = gemma4_vl_collate.ministral3_collate_fn(examples, proc)

    assert "visual_inputs" in batch
    vi = batch["visual_inputs"]
    assert vi is not None
    assert vi.image_position_ids is None
