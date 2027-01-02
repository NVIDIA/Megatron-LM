# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Image alignment, supervision and native online packing for Qwen4-MoE."""

import json
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch
from transformers.models.auto.configuration_auto import CONFIG_MAPPING

from megatron.bridge.models.qwen.qwen4_moe.recipes.gb300.qwen4_35b_a3b_vl import (
    Qwen4VLTaskEncoderConfig,
    qwen4_35b_a3b_vl_thd_sft_frozen_ngram_16gpu_gb300_bf16_config,
)
from megatron.training.config import PretrainConfigContainer, container

pytest.importorskip("megatron.energon")

from megatron.bridge.data.energon.metadata import sample_metadata_kwargs
from megatron.bridge.data.energon.task_encoder_utils import ChatMLSample
from megatron.bridge.models.qwen.qwen4_moe.vl_energon import Qwen4VLTaskEncoder
from megatron.energon import SkipSample

IMAGE = 248056


def _sample(key, width):
    conversation = [
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Color?"}]},
        {"role": "assistant", "content": [{"type": "text", "text": "<think>look</think>\nred"}]},
    ]
    return ChatMLSample(
        **sample_metadata_kwargs(key=key, restore_key=(key,)),
        imgs=[torch.ones(3, 2, width)],
        conversation=json.dumps(conversation),
    )


def _visual(*, images, return_tensors):
    assert return_tensors == "pt"
    width = images[0].width
    return {
        "image_grid_thw": torch.tensor([[1, 2, width]]),
        "pixel_values": torch.full((width * 2, 1), float(width)),
    }


@pytest.fixture
def encoder():
    chat = Mock()
    chat.render_tokens_and_labels.return_value = (
        [1, IMAGE, 2, 3, 4, 5],
        [-100, -100, -100, -100, 4, 5],
    )
    processor = Mock(merge_size=2, side_effect=_visual)
    return Qwen4VLTaskEncoder(chat, processor, image_token_id=IMAGE, seq_length=14)


def test_online_packing_preserves_image_order_and_per_conversation_targets(encoder):
    small = encoder.encode_sample(_sample("small", 2))
    large = encoder.encode_sample(_sample("large", 6))
    other = encoder.encode_sample(_sample("other", 4))
    turns = encoder.chat_encoder.render_tokens_and_labels.call_args.args[0]
    assert turns[1] == {"role": "assistant", "content": "red", "reasoning_content": "look"}
    # After merging, the three lengths are 6, 8 and 7. FFD fits 8 + 6 in one pack.
    groups = encoder.select_samples_to_pack([small, large, other])
    assert [[s.__key__ for s in group] for group in groups] == [["large", "small"], ["other"]]
    batch = encoder.batch([encoder.pack_selected_samples(groups[0])])
    assert batch["cu_seqlens_q"].tolist() == [0, 8, 14]
    assert batch["max_seqlen_q"].item() == 8
    assert batch["position_ids"][0].tolist() == list(range(8)) + list(range(6))
    assert batch["input_ids"][0].tolist() == [
        1,
        IMAGE,
        IMAGE,
        IMAGE,
        2,
        3,
        4,
        5,
        1,
        IMAGE,
        2,
        3,
        4,
        5,
    ]
    assert batch["labels"][0].tolist() == [-100] * 5 + [4, 5] + [-100] * 4 + [4, 5, -100]
    assert torch.equal(batch["loss_mask"], batch["labels"].ne(-100).float())
    visual = batch["visual_inputs"]
    assert visual.image_grid_thw.tolist() == [[1, 2, 6], [1, 2, 2]]
    assert visual.pixel_values.flatten().tolist() == [6] * 12 + [2] * 4
    assert encoder.image_processor.call_count == 3


def test_skip_unsupervised_conversation(encoder):
    encoder.chat_encoder.render_tokens_and_labels.return_value = ([1, IMAGE, 2], [-100] * 3)
    with pytest.raises(SkipSample, match="no supervised tokens"):
        encoder.encode_sample(_sample("no-targets", 2))


def test_no_truncated_or_unmatched_image_groups(encoder):
    with pytest.raises(SkipSample):
        encoder.encode_sample(_sample("oversize", 20))
    encoder.chat_encoder.render_tokens_and_labels.return_value = ([1, 2], [-100, 2])
    with pytest.raises(ValueError, match="image placeholders"):
        encoder.encode_sample(_sample("missing", 2))


@pytest.mark.skipif("qwen4_moe" not in CONFIG_MAPPING, reason="Qwen4 config not installed")
def test_vl_recipe_uses_energon_and_restores_without_loading_tokenizer(monkeypatch, tmp_path):
    release = (
        Path(__file__).parents[1] / "recipes" / "fixtures" / "qwen4_35b_a3b_c93e56b8_config.json"
    )
    (tmp_path / "config.json").write_text(release.read_text())
    monkeypatch.setenv("QWEN4_VL_DATA", str(tmp_path))
    monkeypatch.setattr(container, "safe_get_world_size", lambda: 16)
    cfg = qwen4_35b_a3b_vl_thd_sft_frozen_ngram_16gpu_gb300_bf16_config(hf_path=str(tmp_path))
    cfg.validate()
    restored = PretrainConfigContainer.from_dict(cfg.to_dict())
    restored.finalize()
    assert restored.forward_step == "megatron.training.forward_steps.vlm_step:forward_step"
    assert restored.model.image_token_id == IMAGE
    assert restored.model.transformer.context_parallel_size == 1
    assert restored.data.dataloader.dataloader_type == "external"
    assert restored.train.micro_batch_size == 1
    dataset = restored.data.dataset
    assert isinstance(dataset.task_encoder, Qwen4VLTaskEncoderConfig)
    assert dataset.packing_buffer_size > 1 and not dataset.enable_in_batch_packing
    dataset.trust_remote_code = False
    with pytest.raises(ValueError, match="trust_remote_code"):
        dataset.finalize()
