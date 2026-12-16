# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

import gzip
import io
import json
import pickle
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


@pytest.mark.parametrize("suffix", ["pyd", "pickle", "pkl", "pickle.gz"])
def test_energon_decoder_rejects_pickle_reducers(suffix, capsys):
    from webdataset import autodecode

    from megatron.bridge.utils.safe_pickle import safe_webdataset_basic_handler

    class Payload:
        def __reduce__(self):
            return print, ("UNSAFE DECODER CALLED",)

    payload = pickle.dumps(Payload())
    if suffix.endswith(".gz"):
        payload = gzip.compress(payload)
    decoder = autodecode.Decoder([], post=[safe_webdataset_basic_handler])
    decoding_error = getattr(autodecode, "DecodingError", pickle.UnpicklingError)
    with pytest.raises((decoding_error, pickle.UnpicklingError)) as error:
        decoder({"__key__": "sample", suffix: payload})
    cause = (
        error.value if isinstance(error.value, pickle.UnpicklingError) else error.value.__cause__
    )
    assert isinstance(cause, pickle.UnpicklingError)
    assert "UNSAFE DECODER CALLED" not in capsys.readouterr().out
    assert decoder({"json": b'{"answer": 1}'})["json"] == {"answer": 1}
    assert decoder({"pickle": pickle.dumps([1, "ok"])})["pickle"] == [1, "ok"]


@pytest.mark.parametrize("version", [1, 2])
def test_energon_metadataset_aliases_reject_functions(tmp_path, version, monkeypatch):
    # These aliases are imported by Energon before Bridge installs its guards.
    from megatron.bridge.data.energon import base_energon_datamodule
    from megatron.energon.epathlib import EPath
    from megatron.energon.metadataset.loader import load_config as aliased_load_config
    from megatron.energon.metadataset.loader import load_dataset
    from megatron.energon.metadataset.metadataset import Metadataset

    calls = []
    import os

    monkeypatch.setattr(os, "getlogin", lambda: calls.append(True))
    payload = {"__module__": "os", "__function__": "getlogin"}
    with pytest.raises(ValueError, match="serialized Python functions"):
        aliased_load_config(payload, default_type=Metadataset)
    child = tmp_path / "child.yaml"
    child.write_text("__module__: os\n__function__: getlogin\n")
    with pytest.raises(ValueError, match="serialized Python functions"):
        aliased_load_config(EPath(str(child)), default_type=Metadataset)
    root = tmp_path / "root.yaml"
    if version == 1:
        root.write_text("splits:\n  train:\n    datasets:\n      - path: child.yaml\n")
    else:
        root.write_text(
            "__module__: megatron.energon.metadataset.metadataset_v2\n"
            "__class__: MetadatasetV2\nsplits:\n  train:\n    path: child.yaml\n"
        )
    with pytest.raises(ValueError, match="serialized Python functions"):
        load_dataset(str(root))
    assert not calls
    public_name = "Metadataset" if version == 1 else "MetadatasetV2"
    empty = aliased_load_config(
        {"__module__": "megatron.energon", "__class__": public_name, "splits": {}},
        default_type=Metadataset,
        default_kwargs={"path": EPath(str(root))},
    )
    empty.post_initialize()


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
        DatasetBuildContext(3, None, 0)
    )
    assert (len(train), len(valid), test) == (3, config.num_base_examples, None)
    assert train[0]["conversation"][0]["content"][0]["image"].size == (4, 4)
    assert train.collate_fn([train[0]])["input_ids"].tolist() == [[0, 1, 2, 3]]


def test_energon_builder_accepts_explicit_collator_without_model_registration(
    tmp_path, monkeypatch, capsys
):
    pytest.importorskip("megatron.energon")
    from megatron.bridge.data.builders.energon import (
        EnergonDatasetBuilder,
        EnergonDatasetConfig,
        HFEnergonTaskEncoderConfig,
    )

    # The builder loads this module before creating factories; do the same for
    # the direct stock-factory checks below, independently of test execution order.
    from megatron.bridge.data.energon import base_energon_datamodule, prepare_webdataset

    # Each distributed test rank reads its own two-sample dataset. Without a process group
    # collection, Energon otherwise shards it over the whole world and leaves ranks empty.
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)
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
    from PIL import Image
    from webdataset import autodecode

    from megatron.bridge.data.energon.task_encoder_utils import ChatMLSample, ChatMLWebdataset
    from megatron.energon import WorkerConfig
    from megatron.energon.epathlib import EPath
    from megatron.energon.flavors.webdataset import DefaultDecoderWebdatasetFactory

    class StockFactory(DefaultDecoderWebdatasetFactory):
        __sample_type__ = ChatMLSample

    class Payload:
        def __reduce__(self):
            return print, ("UNSAFE FACTORY DECODER",)

    encoded_image = io.BytesIO()
    Image.new("RGB", (4, 4)).save(encoded_image, format="JPEG")
    for factory_type in (ChatMLWebdataset, StockFactory):
        factory = factory_type(
            EPath(str(tmp_path)),
            split_part="train",
            training=True,
            worker_config=WorkerConfig(rank=0, world_size=1, num_workers=0),
            field_map={"conversation": "conversation.json"},
        )
        decoded = factory._decoder({"conversation.json": b'[]', "jpg": encoded_image.getvalue()})
        assert decoded["conversation.json"] == []
        assert decoded["jpg"].shape == (3, 4, 4)
        decoding_error = getattr(autodecode, "DecodingError", pickle.UnpicklingError)
        with pytest.raises((decoding_error, pickle.UnpicklingError)) as error:
            factory._decoder({"pickle.gz": gzip.compress(pickle.dumps(Payload()))})
        cause = (
            error.value
            if isinstance(error.value, pickle.UnpicklingError)
            else error.value.__cause__
        )
        assert isinstance(cause, pickle.UnpicklingError)
        assert "UNSAFE FACTORY DECODER" not in capsys.readouterr().out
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
    from megatron.training.datasets import providers
    from megatron.training.datasets.base import get_dataset_provider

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
    monkeypatch.setattr("megatron.training.global_vars.get_tokenizer", object)
    monkeypatch.setattr(
        "megatron.training.global_vars.get_run_config",
        lambda: SimpleNamespace(train=SimpleNamespace(micro_batch_size=1)),
    )
    monkeypatch.setattr(ProcessGroupCollection, "use_mpu_process_groups", lambda: None)
    external, valid, test = providers.call_dataset_provider(
        [1, 0, 0],
        provider=get_dataset_provider(config),
        data_config=data,
        built_on_rank=lambda **kwargs: False,
    )
    assert (valid, test) == (None, None)
    assert next(iter(external))["input_ids"].tolist() == [[0, 1, 2, 3]]
    # VLM consumers receive a batch by broadcast on the other TP ranks.
    from megatron.training.forward_steps.vlm_step import forward_step

    provider = providers.bind_recipe_dataset_provider(
        get_dataset_provider(config), type(config), data, forward_step
    )
    monkeypatch.setattr(providers.mpu, "get_tensor_model_parallel_rank", lambda: 1)
    assert provider([1, 0, 0]) == (None, None, None)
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
