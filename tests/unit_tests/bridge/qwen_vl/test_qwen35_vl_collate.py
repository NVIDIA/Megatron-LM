# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""The Qwen3.5-VL collator and its registration for the Qwen3-VL processor."""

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
        qwen_vl_collate, "process_vision_info", lambda conv: (None, None), raising=False
    )
    batch = qwen_vl_collate.qwen2_5_collate_fn(EXAMPLES * 2, Qwen3VLProcessor())
    assert {"input_ids", "labels", "loss_mask"} <= set(batch)
    assert isinstance(batch["visual_inputs"], GenericVisualInputs)


def test_collate_passes_qwen_pixel_bounds_to_the_processor(monkeypatch):
    monkeypatch.setattr(qwen_vl_collate, "HAVE_QWEN_VL_UTILS", True)
    monkeypatch.setattr(
        qwen_vl_collate, "process_vision_info", lambda conv: ([object()], None), raising=False
    )
    processor = Qwen3VLProcessor()
    batch = qwen_vl_collate.qwen2_5_collate_fn(EXAMPLES, processor)
    assert processor.processor_kwargs[-1]["min_pixels"] == qwen_vl_collate.QWEN_VL_MIN_PIXELS
    assert processor.processor_kwargs[-1]["max_pixels"] == qwen_vl_collate.QWEN_VL_MAX_PIXELS
    # The image's 1 x 2 x 2 patch grid reaches the model through visual_inputs.
    assert batch["visual_inputs"].image_grid_thw.reshape(-1, 3).tolist() == [[1, 2, 2]]
    assert "image_grid_thw" not in batch and "pixel_values" not in batch


def test_collate_pads_rows_to_the_sequence_length(monkeypatch):
    monkeypatch.setattr(qwen_vl_collate, "HAVE_QWEN_VL_UTILS", True)
    monkeypatch.setattr(
        qwen_vl_collate, "process_vision_info", lambda conv: (None, None), raising=False
    )
    batch = qwen_vl_collate.qwen2_5_collate_fn(
        EXAMPLES, Qwen3VLProcessor(), sequence_length=8, pad_to_max_length=True
    )
    assert batch["input_ids"].shape == batch["labels"].shape == batch["loss_mask"].shape == (1, 8)
    assert batch["loss_mask"][:, 3:].sum() == 0
