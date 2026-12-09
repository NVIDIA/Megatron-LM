# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Direct-HF dataset epochs through the native provider and loader."""

from collections import Counter
from types import SimpleNamespace

import pytest
from datasets import Dataset  # type: ignore[import-untyped]

from megatron.bridge.data.builders.direct_hf_sft import DirectHFSFTDatasetConfig
from megatron.bridge.data.sft_processing import PromptCompletionSFTPreprocessingConfig
from megatron.bridge.data.sources.hf import HFDatasetSourceConfig
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.training.config import DataConfig, DataloaderConfig
from megatron.training.datasets import data_samplers
from megatron.training.datasets.providers import build_gpt_datasets


def _collate_ids(rows):
    return {"ids": [row["prompt"] for row in rows]}


def _rows(loader):
    return [row for batch in loader for row in batch["ids"]]


@pytest.fixture
def direct_hf_data(tmp_path, monkeypatch, run_config):
    path = tmp_path / "rows.parquet"
    Dataset.from_dict({"prompt": list("ABCD"), "completion": ["answer"] * 4}).to_parquet(str(path))
    source = HFDatasetSourceConfig(
        path_or_dataset="parquet", split="train", load_kwargs={"data_files": str(path)}
    )
    data = DataConfig(
        dataset=DirectHFSFTDatasetConfig(
            seq_length=16,
            source=source,
            validation_source=source,
            test_source=source,
            preprocessing=PromptCompletionSFTPreprocessingConfig(),
        ),
        dataloader=DataloaderConfig(dataloader_type="cyclic", num_workers=0, pin_memory=False),
    )
    data.bind_tokenizer(SimpleNamespace(pad_token_id=0))
    run_config.data = data
    run_config.train.micro_batch_size = 1
    run_config.validation.eval_micro_batch_size = 1
    monkeypatch.setattr(ProcessGroupCollection, "use_mpu_process_groups", lambda: None)
    monkeypatch.setattr(data_samplers.mpu, "get_data_parallel_rank", lambda: 0)
    monkeypatch.setattr(data_samplers.mpu, "get_data_parallel_world_size", lambda: 1)

    def build(counts, *, built=True):
        datasets = build_gpt_datasets(
            counts, data_config=data, built_on_rank=lambda **kwargs: built
        )
        for dataset in datasets:
            if dataset is not None:
                dataset.collate_fn = _collate_ids
        return datasets

    return data, build


@pytest.mark.parametrize("kind", [None, "single", "cyclic"])
@pytest.mark.parametrize("train_samples", [2, 8])
def test_direct_hf_lengths_follow_native_loader(direct_hf_data, kind, train_samples):
    data, build = direct_hf_data
    data.dataloader.dataloader_type = kind
    counts = [train_samples, 6, 2]
    datasets = build(counts)
    for dataset, requested in zip(datasets, counts):
        loader = data_samplers.build_pretraining_data_loader(dataset, 0)
        if kind == "cyclic":
            assert len(dataset) == 4
            assert Counter(_rows(loader)) == Counter("ABCD")
        else:
            assert len(dataset) == requested
            assert _rows(loader) == (list("ABCD") * 2)[:requested]


@pytest.mark.parametrize("data_sharding", [False, True])
@pytest.mark.parametrize("lazy", [False, True])
def test_direct_hf_cyclic_dp_epochs_and_resume(direct_hf_data, monkeypatch, data_sharding, lazy):
    data, build = direct_hf_data
    data.dataset.lazy_examples = lazy
    data.dataloader.data_sharding = data_sharding
    train, _, _ = build([8, 0, 0])
    monkeypatch.setattr(data_samplers.mpu, "get_data_parallel_world_size", lambda: 2)
    epochs = []
    for rank in (0, 1):
        monkeypatch.setattr(data_samplers.mpu, "get_data_parallel_rank", lambda: rank)
        loader = data_samplers.build_pretraining_data_loader(train, 0)
        first = _rows(loader)
        second = _rows(loader)
        assert len(first) == len(second) == 2
        assert loader.batch_sampler.epoch == 1
        resumed = data_samplers.build_pretraining_data_loader(train, 2)
        assert _rows(resumed) + _rows(resumed) == first[1:] + second
        boundary = data_samplers.build_pretraining_data_loader(train, 4)
        assert _rows(boundary) == second
        epochs.append((first, second))
    for epoch in (0, 1):
        assert set(epochs[0][epoch]).isdisjoint(epochs[1][epoch])
        assert Counter(epochs[0][epoch] + epochs[1][epoch]) == Counter("ABCD")


@pytest.mark.parametrize("kind", ["single", "cyclic"])
def test_direct_hf_full_validation_and_disabled_splits(direct_hf_data, run_config, kind):
    data, build = direct_hf_data
    data.dataloader.dataloader_type = kind
    run_config.validation.full_validation = True
    train, valid, test = build([8, None, 0])
    assert len(train) == (4 if kind == "cyclic" else 8)
    assert len(valid) == 4 and test is None
    loader = data_samplers.build_pretraining_data_loader(valid, 0)
    assert isinstance(loader.batch_sampler, data_samplers.MegatronFullValidationSampler)
    assert _rows(loader) == list("ABCD")
    assert build([0, 0, 0]) == (None, None, None)
    data.dataset.do_validation = data.dataset.do_test = False
    assert build([0, None, None]) == (None, None, None)
    assert build([8, 0, 0], built=False) == (None, None, None)


def test_direct_hf_epoch_counts_prepared_blend_entries(direct_hf_data):
    data, build = direct_hf_data
    data.dataset.source = [data.dataset.source, data.dataset.source]
    data.dataset.source_weights = [1.0, 0.5]
    train, _, _ = build([20, 0, 0])
    assert len(train) == 6  # Four rows plus two intentional blend repetitions.
    rows = _rows(data_samplers.build_pretraining_data_loader(train, 0))
    assert len(rows) == 6 and set(rows) == set("ABCD")
