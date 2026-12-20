# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""The Gemma 4 collator and its registration for the Gemma 4 processor.

Ported from Megatron Bridge's collator tests at c935cf1354b6b5e953b5fddc2d031e6237374be6
(tests/unit_tests/data/collators/test_model_collators.py): the Gemma 4 tests and the tests of the
Ministral 3 collator it wraps.
"""

import re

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


def test_ministral3_nonpacked_collate_keeps_each_rows_role_aware_mask(monkeypatch):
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
        lambda example, input_ids, *args, **kwargs: (input_ids == 31).to(torch.float32),
    )
    examples = [{"conversation": [{"role": "user", "content": text}]} for text in ("long", "short")]

    batch = gemma4_vl_collate.ministral3_collate_fn(examples, _MixedLengthProcessor())

    # Each row's last real token (</s>) stays out of the loss unless the role-aware mask has it.
    assert batch["loss_mask"].tolist() == [[0.0, 0.0, 1.0, 0.0, 0.0], [0.0] * 5]
    assert batch["labels"].tolist() == [[-100, -100, 31, -100, -100], [-100] * 5]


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


# Token ids of the Gemma 4 chat double below. Like Gemma 4's template, it renders each turn as
# ``<|turn>role\n ... <turn|>\n`` and expands each image into ``<|image> <|image|>*N <image|>``.
_EOS, _BOS, _TURN_START, _TURN_END, _NL, _USER, _MODEL, _BOI, _EOI, _IMAGE = range(1, 11)
_GEMMA4_SPECIAL_TOKENS = {
    "<pad>": 0,
    "<eos>": _EOS,
    "<bos>": _BOS,
    "<|turn>": _TURN_START,
    "<turn|>": _TURN_END,
    "\n": _NL,
    "user": _USER,
    "model": _MODEL,
    "<|image>": _BOI,
    "<image|>": _EOI,
    "<|image|>": _IMAGE,
}
_GEMMA4_WORDS = {
    word: 100 + index
    for index, word in enumerate("what is this a red square and one blue circle hi hello".split())
}
_GEMMA4_PIECE = re.compile(
    r"<\|turn>|<turn\|>|<\|image\|>|<\|image>|<image\|>|<eos>|<bos>|<pad>|\n|[^\s<]+"
)


class _Gemma4ChatProcessor:
    """Gemma 4 processor double with turn markers, image soft tokens, and processor truncation."""

    chat_template = "{{ '<|turn>' + role + '\\n' + content + '<turn|>\\n' }}"
    image_token_id = _IMAGE
    image_soft_tokens = 4

    class _Tok:
        pad_token_id = 0
        pad_token = "<pad>"
        eos_token = "<eos>"
        eos_token_id = _EOS
        added_tokens_decoder = {}
        padding_side = "left"
        truncation_side = "right"

        def __init__(self, model_max_length):
            self.model_max_length = model_max_length

        def encode(self, text, add_special_tokens=False):
            return [
                _GEMMA4_SPECIAL_TOKENS.get(piece, _GEMMA4_WORDS.get(piece, 99))
                for piece in _GEMMA4_PIECE.findall(text)
            ]

        def __call__(self, text, add_special_tokens=False, **kwargs):
            return {"input_ids": self.encode(text)}

    def __init__(self, model_max_length=1_000_000, final_newline=True):
        self.tokenizer = self._Tok(model_max_length)
        self.final_newline = final_newline

    def _render(self, conversation):
        ids = [_BOS]
        for message in conversation:
            ids += [_TURN_START, _MODEL if message["role"] == "assistant" else _USER, _NL]
            for item in message["content"]:
                if item["type"] == "image":
                    ids += [_BOI, *[_IMAGE] * self.image_soft_tokens, _EOI]
                else:
                    ids += self.tokenizer.encode(item["text"])
            ids += [_TURN_END, _NL]
        return ids if self.final_newline else ids[:-1]

    def apply_chat_template(
        self, conversations, tokenize=False, padding=False, truncation=False, **kwargs
    ):
        if not tokenize:
            raise NotImplementedError("The Gemma 4 chat double only renders token ids.")
        batch = [conversations] if isinstance(conversations[0], dict) else conversations
        rows = [self._render(conversation) for conversation in batch]
        if truncation:
            rows = [row[: self.tokenizer.model_max_length] for row in rows]
        if kwargs.get("return_tensors") != "pt":
            return {"input_ids": rows}
        width = max(len(row) for row in rows) if padding else len(rows[0])
        pad_left = self.tokenizer.padding_side == "left"
        input_ids, attention_mask = [], []
        for row in rows:
            pad = [0] * (width - len(row))
            input_ids.append(pad + row if pad_left else row + pad)
            mask = [1] * len(row)
            attention_mask.append(pad + mask if pad_left else mask + pad)
        result = {
            "input_ids": torch.tensor(input_ids),
            "attention_mask": torch.tensor(attention_mask),
        }
        result["mm_token_type_ids"] = (result["input_ids"] == _IMAGE).long()
        num_images = sum(
            item["type"] == "image"
            for conversation in batch
            for message in conversation
            for item in message["content"]
        )
        if num_images:
            result["pixel_values"] = torch.ones(num_images, self.image_soft_tokens, 3)
            result["image_position_ids"] = torch.zeros(
                num_images, self.image_soft_tokens, 2, dtype=torch.long
            )
        return result


def _turn(role, *items):
    return {
        "role": role,
        "content": [
            {"type": "image"} if item is None else {"type": "text", "text": item} for item in items
        ],
    }


# 45 tokens: image soft tokens at 5-8 and 27-30; the first answer's targets sit at label positions
# 17-20 ("a red square <turn|>"), the user's second question ends at 34 and its <turn|>\n at 35-36.
_TWO_IMAGE_CHAT = {
    "conversation": [
        _turn("user", None, "what is this"),
        _turn("assistant", "a red square"),
        _turn("user", None, "and this one"),
        _turn("assistant", "a blue circle"),
    ]
}
# 13 tokens, no image.
_SHORT_CHAT = {"conversation": [_turn("user", "hi"), _turn("assistant", "hello")]}
# 31 tokens: the first answer of _TWO_IMAGE_CHAT at label positions 17-20, then a text-only
# user turn whose <turn|> sits at 29.
_USER_LAST_CHAT = {
    "conversation": [
        _turn("user", None, "what is this"),
        _turn("assistant", "a red square"),
        _turn("user", "and this one"),
    ]
}


def _supervised_positions(batch):
    return [row.nonzero().flatten().tolist() for row in batch["loss_mask"]]


def _assert_labels_follow_loss_mask(batch):
    labels, loss_mask, input_ids = batch["labels"], batch["loss_mask"], batch["input_ids"]
    next_tokens = torch.cat([input_ids[:, 1:], torch.full_like(input_ids[:, :1], -100)], dim=1)
    assert torch.equal(labels, next_tokens.masked_fill(loss_mask == 0, -100))


def test_gemma4_truncation_that_cuts_an_image_is_rejected():
    processor = _Gemma4ChatProcessor()
    examples = [_TWO_IMAGE_CHAT, _SHORT_CHAT]

    with pytest.raises(
        ValueError,
        match=r"Truncating to sequence_length=29 would cut Gemma 4 image tokens in rows \[0\] while "
        r"keeping their image data\. Increase sequence_length or filter overlength samples\.",
    ):
        gemma4_vl_collate.gemma4_vl_collate_fn(examples, processor, sequence_length=29)

    # In-batch packing never truncates: it rejects the overlength row.
    with pytest.raises(ValueError, match="exceeds configured sequence_length 29"):
        gemma4_vl_collate.gemma4_vl_collate_fn(
            examples, processor, sequence_length=29, enable_in_batch_packing=True
        )


def test_gemma4_truncation_after_the_last_image_keeps_tokens_and_images_aligned():
    batch = gemma4_vl_collate.gemma4_vl_collate_fn(
        [_TWO_IMAGE_CHAT], _Gemma4ChatProcessor(), sequence_length=40
    )

    visual_inputs = batch["visual_inputs"]
    for key in ("input_ids", "labels", "loss_mask", "position_ids", "attention_mask"):
        assert batch[key].shape == (1, 40), key
    assert visual_inputs.mm_token_type_ids.shape == (1, 40)
    assert visual_inputs.pixel_values.shape[0] == 2
    assert int((batch["input_ids"] == _IMAGE).sum()) == 2 * _Gemma4ChatProcessor.image_soft_tokens
    # Position 39 keeps its target, the first token of the cut second answer.
    assert _supervised_positions(batch) == [[17, 18, 19, 20, 39]]


@pytest.mark.parametrize("enable_in_batch_packing", [False, True])
@pytest.mark.parametrize(
    "model_max_length",
    [34, 37],
    ids=["inside_the_later_user_turn", "after_the_later_user_turn_end"],
)
def test_gemma4_processor_truncation_never_supervises_user_tokens(
    model_max_length, enable_in_batch_packing
):
    batch = gemma4_vl_collate.gemma4_vl_collate_fn(
        [_TWO_IMAGE_CHAT, _SHORT_CHAT],
        _Gemma4ChatProcessor(model_max_length=model_max_length),
        enable_in_batch_packing=enable_in_batch_packing,
    )

    # Only the surviving first answer is trained in the truncated row.
    first_answer = [17, 18, 19, 20]
    short_answer = [9, 10]
    if enable_in_batch_packing:
        expected = [first_answer + [model_max_length + position for position in short_answer]]
    else:
        expected = [first_answer, short_answer]
    assert _supervised_positions(batch) == expected
    _assert_labels_follow_loss_mask(batch)


@pytest.mark.parametrize("enable_in_batch_packing", [False, True])
def test_gemma4_chat_supervises_only_assistant_answers_and_their_turn_ends(enable_in_batch_packing):
    """Each answer's targets end at its <turn|>.

    Before, the last-token override also trained the "\n" after a conversation's final <turn|>
    (positions 43 and 11 here); no other target changed.
    """
    batch = gemma4_vl_collate.gemma4_vl_collate_fn(
        [_TWO_IMAGE_CHAT, _SHORT_CHAT],
        _Gemma4ChatProcessor(),
        enable_in_batch_packing=enable_in_batch_packing,
    )

    expected = [[17, 18, 19, 20, 39, 40, 41, 42], [9, 10]]
    if enable_in_batch_packing:
        expected = [expected[0] + [45 + position for position in expected[1]]]
    assert _supervised_positions(batch) == expected
    _assert_labels_follow_loss_mask(batch)


@pytest.mark.parametrize("enable_in_batch_packing", [False, True])
@pytest.mark.parametrize("final_newline", [True, False], ids=["turn_end_newline", "turn_end"])
def test_gemma4_final_user_turn_stays_unsupervised(final_newline, enable_in_batch_packing):
    batch = gemma4_vl_collate.gemma4_vl_collate_fn(
        [_USER_LAST_CHAT],
        _Gemma4ChatProcessor(final_newline=final_newline),
        enable_in_batch_packing=enable_in_batch_packing,
    )

    # The answer and its <turn|>; the closing user turn, including its <turn|>, is not trained.
    assert _supervised_positions(batch) == [[17, 18, 19, 20]]
    _assert_labels_follow_loss_mask(batch)
