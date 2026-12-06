# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

from unittest.mock import Mock

import pytest
import torch

from megatron.bridge.data.base import DatasetBuildContext
from megatron.bridge.data.builders.mock_vlm_sft import (
    MockVLMSFTDatasetBuilder,
    MockVLMSFTDatasetConfig,
)
from megatron.training.config import DataloaderConfig


def _collate(examples, processor, *, sequence_length, **kwargs):
    assert sequence_length == 16
    assert processor is not None
    return {"input_ids": torch.arange(len(examples) * 4).reshape(len(examples), 4)}


def test_mock_vlm_accepts_explicit_collator_without_model_registration(monkeypatch):
    monkeypatch.setattr(
        "megatron.bridge.data.builders.mock_vlm_sft.AutoProcessor.from_pretrained",
        Mock(return_value=object()),
    )
    config = MockVLMSFTDatasetConfig(
        seq_length=16,
        hf_processor_path="local-processor",
        trust_remote_code=False,
        image_size=(4, 4),
        num_base_examples=2,
    )
    train, valid, test = MockVLMSFTDatasetBuilder(config, collate_impl=_collate).build(
        DatasetBuildContext(3, 0, 0)
    )
    assert (len(train), valid, test) == (3, None, None)
    assert train[0]["conversation"][0]["content"][0]["image"].size == (4, 4)
    assert train.collate_fn([train[0]])["input_ids"].tolist() == [[0, 1, 2, 3]]


def test_energon_builder_accepts_explicit_collator_without_model_registration(monkeypatch):
    pytest.importorskip("megatron.energon")
    from megatron.bridge.data.builders.energon import (
        EnergonDatasetBuilder,
        EnergonDatasetConfig,
        HFEnergonTaskEncoderConfig,
    )
    from megatron.bridge.data.energon.base_energon_datamodule import EnergonMultiModalDataModule

    monkeypatch.setattr(
        "megatron.bridge.data.builders.energon.AutoProcessor.from_pretrained",
        Mock(return_value=object()),
    )
    # Keep the real builder and task encoder; only replace WebDataset storage access.
    monkeypatch.setattr(
        EnergonMultiModalDataModule,
        "train_dataloader",
        lambda self: self.task_encoder.collate_fn([{"conversation": []}]),
    )
    config = EnergonDatasetConfig(
        path="local-dataset",
        seq_length=16,
        task_encoder=HFEnergonTaskEncoderConfig(
            hf_processor_path="local-processor", trust_remote_code=False
        ),
    )
    train, valid, test = EnergonDatasetBuilder(config, collate_fn=_collate).build(
        DatasetBuildContext(1, 0, 0, dataloader=DataloaderConfig(num_workers=0), micro_batch_size=1)
    )
    assert (valid, test) == (None, None)
    assert train["input_ids"].tolist() == [[0, 1, 2, 3]]
