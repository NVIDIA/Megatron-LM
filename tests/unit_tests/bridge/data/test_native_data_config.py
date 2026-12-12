# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Bridge datasets with native recipe, validation, and dataloader configuration."""

import subprocess
import sys
from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from megatron.bridge.data.builders.gpt_sft import GPTSFTDatasetConfig, build_gpt_sft_split
from megatron.bridge.data.builders.mock_gpt_sft import MockGPTSFTDatasetConfig
from megatron.bridge.data.packing.parquet import write_packed_parquet
from megatron.core.datasets.utils import Split
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer import TransformerConfig
from megatron.training.config import (
    DataConfig,
    DataloaderConfig,
    PretrainConfigContainer,
    TokenizerConfig,
)
from megatron.training.datasets import data_samplers
from megatron.training.datasets.providers import build_gpt_datasets
from megatron.training.datasets.utils import get_training_data_sequence_length
from megatron.training.models import GPTModelConfig
from megatron.training.recipes.sft import _sft_common


def test_dataset_import_does_not_load_conversion_models():
    # Use a fresh interpreter: other tests may already have registered models.
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import importlib.abc
import sys

class BlockConversionModels(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "megatron.bridge.models":
            raise RuntimeError("conversion models requested")

class BlockOptionalDatasets(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "datasets":
            raise ModuleNotFoundError("No module named 'datasets'")

optional_datasets = BlockOptionalDatasets()
sys.meta_path.insert(0, optional_datasets)
sys.meta_path.insert(0, BlockConversionModels())
from megatron.training.recipes.sft import _sft_common
sys.meta_path.remove(optional_datasets)
from megatron.bridge.data import EnergonDatasetConfig

assert "megatron.bridge.models" not in sys.modules
try:
    from megatron.bridge import AutoBridge
except RuntimeError as error:
    assert str(error) == "conversion models requested"
else:
    raise AssertionError("AutoBridge must still load conversion models")
""",
        ],
        check=True,
        capture_output=True,
        text=True,
    )


def test_sft_recipe_edits_validate_without_mutation_and_roundtrip():
    cfg = _sft_common()
    cfg.model = GPTModelConfig(
        transformer=TransformerConfig(num_layers=2, hidden_size=32, num_attention_heads=4),
        vocab_size=128,
        seq_length=256,
    )
    cfg.tokenizer = TokenizerConfig(tokenizer_type="NullTokenizer", vocab_size=128)
    cfg.data.dataset.seq_length = 64
    cfg.data.dataset.offline_packing_specs.packed_sequence_size = 128
    cfg.data.dataloader.num_workers = 0
    cfg.data.dataloader.persistent_workers = True
    before = deepcopy(cfg.to_dict())
    cfg.validate()
    assert cfg.to_dict() == before

    restored = PretrainConfigContainer.from_dict(before)
    restored.finalize()
    assert isinstance(restored.data.dataset, GPTSFTDatasetConfig)
    assert type(restored.data.dataloader) is DataloaderConfig
    assert restored.data.dataset.sequence_length == 64
    assert get_training_data_sequence_length(restored) == 128
    assert restored.model.transformer.max_seq_length_per_sample == 128
    assert not restored.data.dataloader.persistent_workers
    # No loader settings leak into the saved dataset section, or tokenizer into either.
    saved = restored.to_dict()["data"]
    assert "num_workers" not in saved["dataset"]
    assert "tokenizer" not in saved["dataset"]
    restored.finalize()
    assert restored.to_dict()["data"] == saved


@pytest.mark.parametrize("packing", ["enable_in_batch_packing", "enable_global_batch_packing"])
def test_global_batch_loader_is_rejected_before_building_packed_data(packing):
    data = DataConfig(
        dataset=GPTSFTDatasetConfig(seq_length=32, dataset_root="/data", **{packing: True}),
        dataloader=DataloaderConfig(dataloader_type="batch"),
    )
    data.dataset.validate()  # Source/packing settings alone are valid.
    with pytest.raises(ValueError, match="dataloader_type"):
        data.validate()
    data.dataloader.dataloader_type = "single"
    before = deepcopy(data.to_cfg_dict())
    data.validate()
    assert data.to_cfg_dict() == before


def test_native_provider_builds_custom_dataset_without_indexed_gpt_builder(monkeypatch):
    data = DataConfig(dataset=MockGPTSFTDatasetConfig(seq_length=16, vocab_size=128))
    data.validate()
    data.finalize()
    data.bind_tokenizer(object())
    monkeypatch.setattr(ProcessGroupCollection, "use_mpu_process_groups", lambda: None)
    train, valid, test = build_gpt_datasets(
        [8, 0, 0], data_config=data, built_on_rank=lambda **kwargs: True
    )
    assert len(train) == 8
    assert valid is None and test is None
    assert train.index_split == Split.train
    assert train.split == "train"
    assert len(train[0]["input_ids"]) <= 17


def test_packed_sft_native_microbatch_loader_resumes_exactly(tmp_path, monkeypatch):
    # Two documents per packed row; each row has distinct token IDs.
    path = tmp_path / "train.idx.parquet"
    rows = [
        {
            "input_ids": list(range(i * 20 + 1, i * 20 + 11)),
            "loss_mask": [1] * 10,
            "seq_start_id": [0, 5],
        }
        for i in range(12)
    ]
    write_packed_parquet(rows, path)
    dataset = build_gpt_sft_split(
        path,
        tokenizer=SimpleNamespace(eos_id=0, eod=0, pad_id=0),
        seq_length=16,
        memmap_workers=1,
        seed=5678,
        packed_sequence_size=16,
        pad_seq_to_mult=1,
        dataset_kwargs={"pad_to_max_length": True},
    )
    dataset.split = Split.train
    cfg = _sft_common()
    cfg.model = SimpleNamespace(
        transformer=SimpleNamespace(dynamic_context_parallel=False, sequence_packing_scheduler=None)
    )
    cfg.train.global_batch_size = 4
    cfg.data.dataloader.num_workers = 0
    cfg.data.dataloader.prefetch_factor = (
        3  # Worker-only kwargs must not reach a zero-worker loader.
    )
    cfg.data.dataloader.multiprocessing_context = "spawn"
    monkeypatch.setattr(data_samplers, "get_run_config", lambda: cfg)
    monkeypatch.setattr(data_samplers.mpu, "get_data_parallel_world_size", lambda: 2)
    saved_rng = torch.get_rng_state()
    first_rows = []
    for rank in (0, 1):
        monkeypatch.setattr(data_samplers.mpu, "get_data_parallel_rank", lambda: rank)
        loader = data_samplers.build_pretraining_data_loader(dataset, 0)
        iterator = iter(loader)
        # Two microbatches per DP rank consume one four-sample training batch.
        microbatches = [next(iterator), next(iterator)]
        first_rows.extend(micro["tokens"][0, 0].item() for micro in microbatches)
        assert all(micro["tokens"].shape == (1, 16) for micro in microbatches)
        assert all("cu_seqlens_q" in micro for micro in microbatches)
        assert all(micro["loss_mask"].dtype == torch.float32 for micro in microbatches)
        assert all(
            torch.equal(micro["cu_seqlens"], micro["cu_seqlens_q"]) for micro in microbatches
        )
        rest = list(iterator) + list(loader)  # Include the next epoch.
        resumed = data_samplers.build_pretraining_data_loader(dataset, 4)
        replay = list(resumed) + list(resumed)
        assert len(rest) == len(replay)
        for expected, actual in zip(rest, replay):
            for key in ("tokens", "labels", "loss_mask", "cu_seqlens_q"):
                assert torch.equal(expected[key], actual[key]), key
    assert len(set(first_rows)) == 4  # The DP shards do not overlap.
    assert torch.equal(torch.get_rng_state(), saved_rng)

    # Global packing must run the SFT collator before the Core scheduler sees samples.
    dataset.enable_global_batch_packing = True
    cfg.data.dataset.enable_global_batch_packing = True
    cfg.model.transformer.sequence_packing_scheduler = "dp_balanced"
    samples = next(iter(data_samplers.build_pretraining_data_loader(dataset, 0)))
    assert len(samples) == 2  # The two documents in the first physical packed row.
    for sample in samples:
        assert sample["tokens"].ndim == 1
        assert sample["tokens"].shape == sample["labels"].shape == sample["loss_mask"].shape
        assert sample["original_seq_len"] == 4
        assert torch.equal(sample["labels"], sample["tokens"] + 1)


def test_offline_packing_rejects_unpacked_test_split():
    cfg = _sft_common()
    cfg.data.dataset = GPTSFTDatasetConfig(
        seq_length=cfg.data.dataset.seq_length,
        dataset_root="/data",
        enable_offline_packing=True,
        offline_packing_specs=cfg.data.dataset.offline_packing_specs,
        do_test=True,
    )
    with pytest.raises(ValueError, match="do_test=False"):
        cfg.data.dataset.validate()


def test_explicit_packed_alignment_is_not_rewritten(tmp_path):
    path = tmp_path / "train.parquet"
    write_packed_parquet(
        [{"input_ids": [1, 2, 3, 4, 5], "loss_mask": [1] * 5, "seq_start_id": [0]}], path
    )
    cfg = _sft_common()
    cfg.model = GPTModelConfig(
        transformer=TransformerConfig(
            num_layers=2, hidden_size=32, num_attention_heads=4, context_parallel_size=2
        ),
        vocab_size=128,
        seq_length=2048,
    )
    cfg.tokenizer = TokenizerConfig(tokenizer_type="NullTokenizer", vocab_size=128)
    specs = cfg.data.dataset.offline_packing_specs
    specs.packed_train_data_path = str(path)
    specs.pad_seq_to_mult = 1
    with pytest.raises(ValueError, match="Explicit packed artifacts"):
        cfg.validate()
    assert specs.pad_seq_to_mult == 1
