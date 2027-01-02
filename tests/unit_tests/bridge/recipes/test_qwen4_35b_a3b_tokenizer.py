# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Qwen4 chat supervision through the release encoder and SFT dataset."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from huggingface_hub import snapshot_download
from huggingface_hub.errors import LocalEntryNotFoundError

from megatron.bridge.models.qwen.qwen4_moe.recipes.common import REVISION
from megatron.bridge.models.qwen.qwen4_moe.recipes.gb300.qwen4_35b_a3b import (
    _TOKENIZER_FILES,
    Qwen4ChatSFTTokenizer,
)
from megatron.core.datasets.utils import Split
from megatron.training.datasets.sft_dataset import IGNORE_INDEX, SFTDataset, SFTDatasetConfig


def test_qwen4_assistant_targets_after_sft_shift():
    """Supervise reasoning, the tool call and the final answer, including both turn ends."""
    try:
        path = snapshot_download(
            "Qwen/Qwen4-35B-A3B",
            revision=REVISION,
            allow_patterns=list(_TOKENIZER_FILES),
            local_files_only=True,
        )
    except LocalEntryNotFoundError:
        pytest.skip(f"Qwen4-35B-A3B tokenizer at {REVISION} is not cached")
    if not all((Path(path) / name).is_file() for name in _TOKENIZER_FILES):
        pytest.skip("The cached Qwen4-35B-A3B snapshot lacks tokenizer files")
    tokenizer = Qwen4ChatSFTTokenizer(
        path, {"library": "sft", "chat_options": {"reasoning_effort": "off"}}
    )
    tool = {"name": "weather", "description": "Read the forecast."}
    call = {"id": "c1", "function": {"name": "weather", "arguments": {"city": "Oslo"}}}
    conversation = [
        {"role": "system", "content": "Be concise.", "tools": json.dumps([tool])},
        {"role": "user", "content": "Weather in Oslo?"},
        {
            "role": "assistant",
            "reasoning_content": "Check first.",
            "tool_calls": json.dumps([call]),
        },
        {"role": "tool", "tool_call_id": "c1", "content": "sun=true"},
        {"role": "assistant", "content": "Sunny."},
    ]
    config = SFTDatasetConfig(
        random_seed=1,
        sequence_length=512,
        tokenizer=tokenizer,
        context_parallel_size=16,
        reset_position_ids=False,
        reset_attention_mask=False,
        create_attention_mask=False,
        eod_mask_loss=False,
    )
    sample = SFTDataset([conversation], None, np.array([0]), 1, Split.train, config)[0]
    tokens = sample["tokens"].tolist()
    text = tokenizer.detokenize(tokens)
    for prompt in ("Be concise.", "Read the forecast.", "Weather in Oslo?", "sun=true"):
        assert prompt in text

    # The role and opening think tag are prefilled. With reasoning off, an empty
    # think block in the final turn also prefills the closing tag.
    (think,) = tokenizer.tokenize("<think>")
    first, second = [i for i, token in enumerate(tokens) if token == think]
    assert tokens[second + 1] == tokenizer.tokenize("</think>")[0]
    expected_call = (
        "Check first.</think><tool_call>\n<function=weather>\n"
        "<parameter=city>\nOslo\n</parameter>\n</function>\n</tool_call><|im_end|>"
    )
    labels = torch.full_like(sample["labels"], IGNORE_INDEX)
    labels[tokens.index(tokenizer.pad) - 1 :] = tokenizer.pad
    mask = torch.zeros_like(sample["loss_mask"])
    for start, expected in ((first, expected_call), (second + 1, "Sunny.<|im_end|>")):
        end = tokens.index(tokenizer.eod, start)
        targets = tokens[start + 1 : end + 1]
        assert tokenizer.detokenize(targets) == expected
        labels[start:end] = torch.tensor(targets)
        mask[start:end] = 1
    assert torch.equal(sample["labels"], labels)
    assert torch.equal(sample["loss_mask"], mask)
