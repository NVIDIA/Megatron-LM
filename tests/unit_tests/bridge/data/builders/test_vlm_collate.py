# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

import io
import json
import tarfile
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from megatron.bridge.data.base import DatasetBuildContext
from megatron.bridge.data.builders.mock_vlm_sft import (
    MockVLMSFTDatasetBuilder,
    MockVLMSFTDatasetConfig,
)
from megatron.training.config import DataConfig, DataloaderConfig


def _collate(examples, processor, *, sequence_length, **kwargs):
    assert sequence_length == 16
    assert processor is not None
    tokens = torch.arange(len(examples) * 4).reshape(len(examples), 4)
    return {
        "input_ids": tokens,
        "labels": tokens + 1,
        "loss_mask": torch.ones_like(tokens, dtype=torch.float32),
        "position_ids": torch.arange(4).expand_as(tokens),
    }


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


def test_energon_builder_accepts_explicit_collator_without_model_registration(
    tmp_path, monkeypatch
):
    pytest.importorskip("megatron.energon")
    from megatron.bridge.data.builders.energon import (
        EnergonDatasetBuilder,
        EnergonDatasetConfig,
        HFEnergonTaskEncoderConfig,
    )
    from megatron.bridge.data.energon import prepare_webdataset

    monkeypatch.setattr(
        "megatron.bridge.data.builders.energon.AutoProcessor.from_pretrained",
        Mock(return_value=object()),
    )
    # Exercise real tar decoding, task encoding and batching without an HF download.
    with tarfile.open(tmp_path / "train.tar", "w") as archive:
        for index in range(2):
            payload = json.dumps([{"role": "user", "content": f"Example {index}"}]).encode()
            info = tarfile.TarInfo(f"{index}.conversation.json")
            info.size = len(payload)
            archive.addfile(info, io.BytesIO(payload))
    prepare_webdataset(tmp_path, {"train": "train.*"}, num_workers=1)
    (tmp_path / ".nv-meta" / "dataset.yaml").write_text(
        "__module__: megatron.bridge.data.energon.task_encoder_utils\n"
        "__class__: ChatMLWebdataset\n"
        "field_map:\n  conversation: conversation.json\n",
        encoding="utf-8",
    )
    config = EnergonDatasetConfig(
        path=str(tmp_path),
        seq_length=16,
        task_encoder=HFEnergonTaskEncoderConfig(
            hf_processor_path="local-processor", trust_remote_code=False
        ),
    )
    train, valid, test = EnergonDatasetBuilder(config, collate_fn=_collate).build(
        DatasetBuildContext(1, 0, 0, dataloader=DataloaderConfig(num_workers=0), micro_batch_size=1)
    )
    assert (valid, test) == (None, None)
    batch = next(iter(train))
    assert batch["input_ids"].tolist() == [[0, 1, 2, 3]]
    assert batch["labels"].tolist() == [[1, 2, 3, 4]]
    assert batch["loss_mask"].sum().item() == 4

    # The native provider must not discard an external loader on non-GPT loader ranks.
    from megatron.bridge.data.energon.hf_task_encoder import HFTaskEncoder
    from megatron.core.process_groups_config import ProcessGroupCollection
    from megatron.training.datasets.providers import build_gpt_datasets

    monkeypatch.setattr(
        config.task_encoder,
        "build_task_encoder",
        lambda dataset: HFTaskEncoder(processor=object(), seq_length=16, collate_fn=_collate),
    )
    data = DataConfig(
        dataset=config, dataloader=DataloaderConfig(dataloader_type="external", num_workers=0)
    )
    data.validate()
    data.finalize()
    data.bind_tokenizer(object())
    monkeypatch.setattr(
        "megatron.training.global_vars.get_run_config",
        lambda: SimpleNamespace(train=SimpleNamespace(micro_batch_size=1)),
    )
    monkeypatch.setattr(ProcessGroupCollection, "use_mpu_process_groups", lambda: None)
    external, valid, test = build_gpt_datasets(
        [1, 0, 0], data_config=data, built_on_rank=lambda **kwargs: False
    )
    assert (valid, test) == (None, None)
    assert next(iter(external))["input_ids"].tolist() == [[0, 1, 2, 3]]
    with pytest.raises(ValueError, match="full-validation"):
        EnergonDatasetBuilder(config, collate_fn=_collate).build(
            DatasetBuildContext(
                1, None, 0, dataloader=DataloaderConfig(num_workers=0), micro_batch_size=1
            )
        )

    # Packing reads the native run batch size, never a duplicate dataset field.
    from megatron.bridge.data.builders.energon import EnergonTaskEncoderConfig

    class PackingEncoderConfig(EnergonTaskEncoderConfig):
        supports_native_packing = True

    config.task_encoder = PackingEncoderConfig()
    config.packing_buffer_size = 4
    config.validate()
    with pytest.raises(ValueError, match="requires micro_batch_size=1"):
        EnergonDatasetBuilder(config).build(
            DatasetBuildContext(
                1, 0, 0, dataloader=DataloaderConfig(num_workers=0), micro_batch_size=2
            )
        )
