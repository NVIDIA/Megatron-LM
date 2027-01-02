# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""The synthetic-image step turns a text microbatch into a valid image + text one."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from megatron.bridge.models.qwen.qwen4_moe import synthetic_image_step
from megatron.bridge.models.qwen.qwen4_moe.synthetic_image_step import add_synthetic_images

# config.json of Qwen/Qwen4-35B-A3B at c93e56b8: patch 16, temporal patch 2, 2 x 2 merge.
RELEASE_CONFIG = (
    Path(__file__).parents[1] / "recipes" / "fixtures" / "qwen4_35b_a3b_c93e56b8_config.json"
)
START, END, IMAGE = 248053, 248054, 248056
# A 448 x 448 image is 28 x 28 patches and, after the merge, 14 x 14 image tokens.
PATCHES, IMAGE_TOKENS = 28 * 28, 14 * 14
# The block follows 16 text tokens.
FIRST, LAST = 16, 16 + IMAGE_TOKENS + 1


@pytest.fixture
def model_config():
    release = json.loads(RELEASE_CONFIG.read_text())
    return SimpleNamespace(
        vision_config=release["vision_config"],
        **{name: value for name, value in release.items() if name.endswith("_token_id")},
    )


def _text(batch=2, length=256):
    text = torch.arange(batch * (length + 1)).view(batch, length + 1) + 1
    return {
        "tokens": text[:, :-1],
        "labels": text[:, 1:],
        "loss_mask": torch.ones(batch, length),
        "position_ids": torch.arange(length).expand(batch, -1),
    }


def test_each_sequence_gets_an_image_block_its_pixels_and_no_loss_on_the_block(model_config):
    text = _text()
    sample = add_synthetic_images(text, model_config)
    tokens, labels = sample["tokens"], sample["labels"]

    assert tokens.shape == text["tokens"].shape
    assert (tokens[:, FIRST] == START).all() and (tokens[:, LAST] == END).all()
    assert (tokens[:, FIRST + 1 : LAST] == IMAGE).all()
    outside = torch.ones(tokens.shape[1], dtype=torch.bool)
    outside[FIRST : LAST + 1] = False
    assert torch.equal(tokens[:, outside], text["tokens"][:, outside])
    # Labels are still the next token, and only text targets are supervised.
    assert torch.equal(labels[:, :-1], tokens[:, 1:])
    in_block = torch.isin(labels, torch.tensor([START, END, IMAGE]))
    assert torch.equal(sample["loss_mask"] == 0, in_block)
    assert in_block.sum() == text["tokens"].shape[0] * (IMAGE_TOKENS + 2)

    visual = sample["visual_inputs"]
    assert visual["image_grid_thw"].tolist() == [[1, 28, 28]] * 2
    pixels = visual["pixel_values"]
    # One row per patch: 3 channels x 2 frames x 16 x 16 pixels.
    assert pixels.shape == (2 * PATCHES, 3 * 2 * 16 * 16)
    assert not torch.equal(pixels[:PATCHES], pixels[PATCHES:])
    # The caller's microbatch is left alone.
    assert not torch.isin(text["tokens"], torch.tensor([START, END, IMAGE])).any()
    assert text["loss_mask"].all()


def test_text_that_cannot_take_the_block_is_rejected(model_config):
    with pytest.raises(ValueError, match="cannot hold 16 text tokens, a 198-token image block"):
        add_synthetic_images(_text(length=LAST + 1), model_config)
    text = _text()
    text["tokens"][0, 100] = IMAGE
    with pytest.raises(ValueError, match="already contain vision tokens"):
        add_synthetic_images(text, model_config)


def test_forward_step_reads_the_training_loop_iterator_with_next_only(model_config, monkeypatch):
    class NextOnly:
        """Like MLM's RerunDataIterator: ``next()`` works, iteration does not."""

        def __next__(self):
            return _text()

    received = []
    monkeypatch.setattr(
        synthetic_image_step.vlm_step,
        "forward_step",
        lambda samples, model, return_schedule_plan: received.append(next(samples)),
    )
    monkeypatch.setattr(
        synthetic_image_step, "get_run_config", lambda: SimpleNamespace(model=model_config)
    )
    synthetic_image_step.forward_step(NextOnly(), model=None)
    assert received[0]["visual_inputs"]["image_grid_thw"].tolist() == [[1, 28, 28]] * 2
