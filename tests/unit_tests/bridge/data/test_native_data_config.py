# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Bridge datasets with native recipe, validation, and dataloader configuration."""

import json
import subprocess
import sys
import weakref
from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from megatron.bridge.data.base import DatasetBuildContext
from megatron.bridge.data.builders.gpt_sft import GPTSFTDatasetConfig
from megatron.bridge.data.builders.mock_gpt_sft import MockGPTSFTDatasetConfig
from megatron.bridge.data.iterator_utils import make_data_iterator_list
from megatron.bridge.data.packing.parquet import write_packed_parquet
from megatron.bridge.data.utils import DATASET_PROVIDERS, get_dataset_provider
from megatron.bridge.models.common.recipes.common import _sft_common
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
from megatron.training.datasets.providers import bind_recipe_dataset_provider, call_dataset_provider
from megatron.training.datasets.utils import get_training_data_sequence_length
from megatron.training.models import GPTModelConfig


def test_virtual_pipeline_iterators_release_consumed_batches():
    class Batch:
        pass

    references = []

    def source():
        for _ in range(1280):
            batch = Batch()
            references.append(weakref.ref(batch))
            yield batch

    views = make_data_iterator_list([None] * 3, source())
    for block in range(10):
        leader = (block + 1) % 3
        batches = [next(views[leader]) for _ in range(128)]
        for index, view in enumerate(views):
            assert iter(view) is view
            if index != leader:
                for batch in batches:
                    assert next(view) is batch
        del batches, batch
    assert len(references) == 1280
    # tee may retain a small internal block, but not the consumed training history.
    assert all(reference() is None for reference in references[:-128])
    for view in views:
        with pytest.raises(StopIteration):
            next(view)


@pytest.mark.parametrize(
    "module",
    [
        "megatron.bridge.conversion.model_bridge",
        "megatron.bridge.conversion.auto_bridge",
        "megatron.bridge.hf_pretrained.causal_lm",
        "megatron.bridge.hf_pretrained.safe_config_loader",
        "megatron.bridge.models",
    ],
)
def test_conversion_registration_import_order(module):
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import importlib; "
            f"importlib.import_module({module!r}); "
            "from megatron.bridge import AutoBridge; "
            "from megatron.bridge.models import AutoBridge as ModelsAutoBridge; "
            "from megatron.bridge.conversion.model_bridge import get_model_bridge; "
            "assert AutoBridge is ModelsAutoBridge; "
            "assert type(get_model_bridge('LlamaForCausalLM')).__name__ == 'LlamaBridge'",
        ],
        check=True,
        timeout=120,
    )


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

sys.meta_path.insert(0, BlockConversionModels())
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


@pytest.mark.parametrize("context_parallel_size", [1, 2])
@pytest.mark.parametrize("train_mbs,eval_mbs", [(1, None), (2, None), (1, 2)])
def test_sft_recipe_edits_validate_without_mutation_and_roundtrip(
    context_parallel_size, train_mbs, eval_mbs
):
    cfg = _sft_common()
    cfg.model = GPTModelConfig(
        transformer=TransformerConfig(
            num_layers=2,
            hidden_size=32,
            num_attention_heads=4,
            context_parallel_size=context_parallel_size,
        ),
        vocab_size=128,
        seq_length=256,
    )
    cfg.tokenizer = TokenizerConfig(tokenizer_type="NullTokenizer", vocab_size=128)
    cfg.data.dataset.seq_length = 64
    cfg.data.dataset.offline_packing_specs.packed_sequence_size = 128
    cfg.data.dataset.offline_packing_specs.pad_seq_to_mult = 3
    cfg.data.dataset.in_batch_packing_pad_to_multiple_of = 3
    cfg.data.dataset.global_batch_packing_pad_to_multiple_of = 3
    cfg.data.dataloader.num_workers = 0
    cfg.data.dataloader.persistent_workers = True
    cfg.train.micro_batch_size = train_mbs
    cfg.validation.eval_micro_batch_size = eval_mbs
    before = deepcopy(cfg.to_dict())
    if train_mbs != 1 or eval_mbs not in (None, 1):
        with pytest.raises(ValueError, match="micro_batch_size=1"):
            cfg.validate()
        assert cfg.to_dict() == before
        return
    if context_parallel_size > 1:
        with pytest.raises(ValueError, match="calculate_per_token_loss=True"):
            cfg.validate()
        cfg.model.transformer.calculate_per_token_loss = True
        cfg.ddp.average_in_collective = True
        with pytest.raises(ValueError, match="average_in_collective=False"):
            cfg.validate()
        cfg.ddp.average_in_collective = False
        before = deepcopy(cfg.to_dict())
    cfg.validate()
    assert cfg.to_dict() == before

    restored = PretrainConfigContainer.from_dict(before)
    restored.finalize()
    assert isinstance(restored.data.dataset, GPTSFTDatasetConfig)
    assert type(restored.data.dataloader) is DataloaderConfig
    assert restored.data.dataset.sequence_length == 64
    alignment = 3 if context_parallel_size == 1 else 12
    assert restored.data.dataset.offline_packing_specs.pad_seq_to_mult == alignment
    assert restored.data.dataset.in_batch_packing_pad_to_multiple_of == alignment
    assert restored.data.dataset.global_batch_packing_pad_to_multiple_of == alignment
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
    if packing == "enable_in_batch_packing":
        with pytest.raises(ValueError, match="does not support in-batch packing"):
            data.validate()
        return
    before = deepcopy(data.to_cfg_dict())
    data.validate()
    assert data.to_cfg_dict() == before


@pytest.mark.parametrize("pp", [1, 2])
def test_fixed_sft_rows_match_execution_width(pp):
    cfg = _sft_common()
    cfg.model = GPTModelConfig(
        transformer=TransformerConfig(
            num_layers=2,
            hidden_size=32,
            num_attention_heads=4,
            pipeline_model_parallel_size=pp,
            pipeline_dtype=torch.float32,
            max_seq_length_per_sample=128,
        ),
        vocab_size=128,
        seq_length=256,
    )
    cfg.data.dataset = GPTSFTDatasetConfig(seq_length=64, dataset_root="/unused")
    with pytest.raises(ValueError, match="Fixed-shape native datasets"):
        cfg._validate_data_section()
    cfg.model.transformer.max_seq_length_per_sample = 64
    cfg._validate_data_section()
    cfg.model.transformer.max_seq_length_per_sample = 128
    cfg.model.transformer.variable_seq_lengths = True
    cfg._validate_data_section()


def test_native_provider_builds_custom_dataset_without_indexed_gpt_builder(monkeypatch):
    data = DataConfig(dataset=MockGPTSFTDatasetConfig(seq_length=16, vocab_size=128))
    data.validate()
    data.finalize()
    monkeypatch.setattr("megatron.training.global_vars.get_tokenizer", object)
    monkeypatch.setattr(ProcessGroupCollection, "use_mpu_process_groups", lambda: None)
    train, valid, test = call_dataset_provider(
        [8, 0, 0],
        data_config=data,
        built_on_rank=lambda **kwargs: True,
        provider=get_dataset_provider(data.dataset),
    )
    assert len(train) == 8
    assert valid is None and test is None
    assert train.index_split == Split.train
    assert train.split == "train"
    assert len(train[0]["input_ids"]) <= 17


def test_recipe_passes_registered_provider_and_honors_replacement(monkeypatch, run_config):
    from unittest.mock import patch

    from megatron.bridge.data.builders.gpt_sft import gpt_sft_train_valid_test_datasets_provider
    from megatron.training import api, global_vars
    from megatron.training.datasets import providers

    config = GPTSFTDatasetConfig(dataset_root="/unused", seq_length=16)
    run_config.data = DataConfig(dataset=config)
    run_config.model.transformer.max_seq_length_per_sample = 16
    run_config.train.micro_batch_size = 1
    monkeypatch.setattr(global_vars, "_GLOBAL_RUN_CONFIG", None)
    monkeypatch.setattr(
        "megatron.training.datasets.providers.is_dataset_built_on_rank", lambda **_: True
    )
    monkeypatch.setattr(global_vars, "get_tokenizer", object)
    monkeypatch.setattr(ProcessGroupCollection, "use_mpu_process_groups", lambda: None)

    class Replacement(MockGPTSFTDatasetConfig):
        pass

    class RecipeVariant(Replacement):
        pass

    expected = SimpleNamespace()

    def replacement_provider(counts, dataset, *, native_context):
        assert counts == [8, 0, 0]
        assert isinstance(dataset, Replacement)
        return expected, None, None

    monkeypatch.setitem(DATASET_PROVIDERS, Replacement, replacement_provider)

    def pretrain_loop(cfg, provider, _model_type, forward_step, **kwargs):
        assert provider is gpt_sft_train_valid_test_datasets_provider
        cfg.data.dataset = RecipeVariant(seq_length=16, vocab_size=128)
        with patch.object(providers, "get_dataset_provider", wraps=get_dataset_provider) as lookup:
            build = bind_recipe_dataset_provider(provider, type(config), cfg.data, forward_step)
            for stage in (0, 1):
                train, _, _ = build([8, 0, 0], vp_stage=stage)
                assert train is expected
                assert train.index_split == Split.train
            lookup.assert_called_once_with(cfg.data.dataset)

    monkeypatch.setattr(api, "pretrain_loop", pretrain_loop)
    api.pretrain(run_config, lambda *args: None)


def test_packed_sft_native_microbatch_loader_resumes_exactly(tmp_path, monkeypatch):
    from megatron.bridge.data.packing.config import PackedSequenceSpecs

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
    cfg = _sft_common()
    cfg.data.dataset = GPTSFTDatasetConfig(
        dataset_root=str(tmp_path),
        seq_length=16,
        seed=5678,
        enable_offline_packing=True,
        offline_packing_specs=PackedSequenceSpecs(
            packed_sequence_size=16, packed_train_data_path=str(path), pad_seq_to_mult=1
        ),
        do_validation=False,
        do_test=False,
    )
    context = DatasetBuildContext(
        len(rows), 0, 0, tokenizer=SimpleNamespace(eos_id=0, eod=0, pad_id=0)
    )
    dataset, _, _ = get_dataset_provider(cfg.data.dataset)(
        context.sample_counts, cfg.data.dataset, native_context=context
    )
    dataset.split = Split.train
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
            num_layers=2,
            hidden_size=32,
            num_attention_heads=4,
            context_parallel_size=2,
            calculate_per_token_loss=True,
        ),
        vocab_size=128,
        seq_length=2048,
    )
    cfg.tokenizer = TokenizerConfig(tokenizer_type="NullTokenizer", vocab_size=128)
    specs = cfg.data.dataset.offline_packing_specs
    specs.packed_train_data_path = str(path)
    specs.pad_seq_to_mult = 1
    cfg.data.dataset.finalize_alignment(4)
    assert specs.pad_seq_to_mult == 1
    with pytest.raises(ValueError, match="Explicit packed artifacts"):
        cfg.validate()
    assert specs.pad_seq_to_mult == 1


@pytest.mark.parametrize("kind", ["single", "cyclic"])
def test_jsonl_sample_counts_and_resume(tmp_path, monkeypatch, run_config, kind):
    rows = [{"input": "ab", "output": "cd"}, {"input": "ef", "output": "gh"}]
    for name in ("training", "validation", "test"):
        (tmp_path / f"{name}.jsonl").write_text("\n".join(map(json.dumps, rows)) + "\n")
    tokenizer = SimpleNamespace(
        eos_id=0, eod=0, pad_id=0, tokenize=lambda text: [ord(c) for c in text]
    )
    config = GPTSFTDatasetConfig(dataset_root=str(tmp_path), seq_length=16, memmap_workers=1)
    # Each rank's fixture directory needs its own indexes before distributed loading.
    from megatron.bridge.data.datasets.utils import build_index_files

    build_index_files(
        [str(tmp_path / f"{name}.jsonl") for name in ("training", "validation", "test")],
        newline_int=10,
        workers=1,
    )
    loader_config = DataloaderConfig(dataloader_type=kind, num_workers=0)
    from megatron.training import api, global_vars

    run_config.data = DataConfig(dataset=config, dataloader=loader_config)
    run_config.model.transformer.max_seq_length_per_sample = 16
    run_config.train.micro_batch_size = 1
    monkeypatch.setattr(global_vars, "_GLOBAL_RUN_CONFIG", None)
    monkeypatch.setattr(
        "megatron.training.datasets.providers.is_dataset_built_on_rank", lambda **kwargs: True
    )
    callbacks = []
    monkeypatch.setattr(
        api,
        "pretrain_loop",
        lambda cfg, provider, *a, **kw: callbacks.append(
            bind_recipe_dataset_provider(provider, type(config), cfg.data, a[1])
        ),
    )
    api.pretrain(run_config, lambda *args: None)
    (provider,) = callbacks
    assert provider.is_distributed
    # The loop supplies sample counts and runtime services only after recipe selection.
    monkeypatch.setattr(global_vars, "get_tokenizer", lambda: tokenizer)
    monkeypatch.setattr(ProcessGroupCollection, "use_mpu_process_groups", lambda: None)
    train, valid, test = provider(iter([8, 6, 4]), vp_stage=0)
    assert [len(ds) for ds in (train, valid, test)] == (
        [8, 6, 4] if kind == "single" else [2, 2, 2]
    )
    if kind == "single":
        from megatron.bridge.data.datasets.utils import _OnlineSampleMapping

        def row_order(mapping):
            return [mapping[i][0] for i in range(len(mapping))]

        expected = _OnlineSampleMapping(len(rows), len(train), seed=config.seed)
        assert row_order(train.samples_mapping) == row_order(expected)
        config.seed += 1
        other_train, _, _ = provider([8, 0, 0])
        assert row_order(other_train.samples_mapping) != row_order(train.samples_mapping)
    cfg = _sft_common()
    cfg.data = DataConfig(dataset=config, dataloader=loader_config)
    cfg.train.micro_batch_size = 1
    monkeypatch.setattr(data_samplers, "get_run_config", lambda: cfg)
    monkeypatch.setattr(data_samplers.mpu, "get_data_parallel_rank", lambda: 0)
    monkeypatch.setattr(data_samplers.mpu, "get_data_parallel_world_size", lambda: 1)
    resumed = list(data_samplers.build_pretraining_data_loader(train, 4))
    assert len(resumed) == (4 if kind == "single" else 2)
    assert all(batch["tokens"].shape == (1, 16) for batch in resumed)
    context = DatasetBuildContext(0, None, 0, tokenizer=tokenizer, dataloader=loader_config)
    _, full_valid, disabled = get_dataset_provider(config)(
        context.sample_counts, config, native_context=context
    )
    assert len(full_valid) == 2 and disabled is None


@pytest.mark.parametrize("packed", [False, True])
def test_short_native_batches_broadcast_and_flatten(tmp_path, packed):
    from datasets import Dataset

    from megatron.bridge.data.builders.direct_hf_sft import DirectHFSFTDatasetConfig
    from megatron.bridge.data.packing.config import PackedSequenceSpecs
    from megatron.bridge.data.sources.hf import HFDatasetSourceConfig
    from megatron.core.utils import flatten_batch_for_packed_sequences, get_batch_on_this_tp_rank
    from tests.unit_tests.bridge.data.collators.test_sft import _TextChatTokenizer
    from tests.unit_tests.test_utilities import Utils

    Utils.initialize_distributed()
    if torch.distributed.get_world_size() < 2:
        pytest.skip("Requires at least two ranks for fixed-shape TP transport")
    # Use one world group as TP, without changing the test suite's MPU fixture.
    group = torch.distributed.group.WORLD
    rank = torch.distributed.get_rank()
    width, mbs = 64, 2
    if packed:
        path = tmp_path / "train.idx.parquet"
        write_packed_parquet(
            [{"input_ids": [1, 2, 3, 4, 5], "loss_mask": [1] * 5, "seq_start_id": [0]}], path
        )
        config = GPTSFTDatasetConfig(
            dataset_root=str(tmp_path),
            seq_length=width,
            enable_offline_packing=True,
            offline_packing_specs=PackedSequenceSpecs(
                packed_sequence_size=width, packed_train_data_path=str(path), pad_seq_to_mult=None
            ),
            do_validation=False,
            do_test=False,
        )
        tokenizer = SimpleNamespace(eos_id=0, eod=0, pad_id=0)
        from dataclasses import replace

        evaluation_config = replace(
            config,
            do_validation=True,
            offline_packing_specs=replace(
                config.offline_packing_specs,
                packed_train_data_path=None,
                packed_val_data_path=str(path),
            ),
        )
        context = DatasetBuildContext(0, None, 0, tokenizer=tokenizer)
        disabled, validation, _ = get_dataset_provider(evaluation_config)(
            context.sample_counts, evaluation_config, native_context=context
        )
        assert disabled is None and len(validation) == 1
    else:
        path = tmp_path / "chat.parquet"
        Dataset.from_dict(
            {"conversation": [[{"role": "assistant", "content": "hello"}]]}
        ).to_parquet(str(path))
        config = DirectHFSFTDatasetConfig(
            seq_length=width,
            source=HFDatasetSourceConfig(
                path_or_dataset="parquet", split="train", load_kwargs={"data_files": str(path)}
            ),
            do_validation=False,
            do_test=False,
        )
        tokenizer = _TextChatTokenizer()
    context = DatasetBuildContext(2, 0, 0, tokenizer=tokenizer)
    dataset, _, _ = get_dataset_provider(config)(
        context.sample_counts, config, native_context=context
    )
    batch = dataset.collate_fn([dataset[0], dataset[1]])
    assert batch["tokens"].shape == (mbs, width)
    keys = (
        "tokens",
        "labels",
        "loss_mask",
        "position_ids",
        "attention_mask",
        "cu_seqlens",
        "cu_seqlens_padded",
        "max_seqlen",
    )
    transmitted = (
        {key: batch[key].cuda() if batch.get(key) is not None else None for key in keys}
        if rank == 0
        else {}
    )
    transmitted = get_batch_on_this_tp_rank(
        transmitted,
        broadcast_src_rank=0,
        broadcast_group=group,
        has_cu_seqlens=packed,
        dynamic_cp=False,
        create_attention_mask_in_dataloader=False,
        cp_size=1,
        tp_rank=rank,
        micro_batch_size=mbs,
        seq_length=width,
        mtp_on_this_rank=False,
        pipeline_model_parallel_size=1,
        is_pipeline_first_stage=True,
        is_pipeline_last_stage=True,
    )
    assert torch.equal(transmitted["tokens"].cpu(), batch["tokens"])
    assert transmitted["attention_mask"] is None
    flattened = flatten_batch_for_packed_sequences(transmitted)
    assert flattened["tokens"].shape == ((1, mbs * width) if packed else (mbs, width))
    if packed:
        assert flattened["cu_seqlens"][0, -1].item() == mbs * width


_LLM_STEP_BATCH_KEYS = (
    "tokens",
    "labels",
    "loss_mask",
    "position_ids",
    "cu_seqlens",
    "cu_seqlens_padded",
    "max_seqlen",
    "padding_mask",
)
_ATTENTION_PARAM_FIELDS = (
    "qkv_format",
    "cu_seqlens_q",
    "cu_seqlens_kv",
    "cu_seqlens_q_padded",
    "cu_seqlens_kv_padded",
    "max_seqlen_q",
    "max_seqlen_kv",
    "pad_between_seqs",
)


def _llm_step_tp_rank(rank, world_size, store_path, source_path, pack_path, result_queue):
    """One rank of a gloo group running llm_step.get_batch at TP2 with SP, PP1 and CP1."""
    import datetime
    import io
    import traceback
    from pathlib import Path
    from unittest.mock import patch

    import torch.distributed as dist

    from megatron.bridge.data.packing.config import PackedSequenceSpecs
    from megatron.core.optimizer import OptimizerConfig
    from megatron.training import global_vars
    from megatron.training.config import (
        CheckpointConfig,
        LoggerConfig,
        SchedulerConfig,
        TrainingConfig,
    )
    from megatron.training.forward_steps import llm_step

    try:
        dist.init_process_group(
            backend="gloo",
            store=dist.FileStore(store_path, world_size),
            rank=rank,
            world_size=world_size,
            timeout=datetime.timedelta(seconds=60),
        )
        source = torch.load(source_path, weights_only=True)
        width = source["tokens"].shape[1]
        # Every rank creates every single-rank group, in the same order.
        single_rank_groups = [dist.new_group([other]) for other in range(world_size)]
        own_group = single_rank_groups[rank]
        groups = ProcessGroupCollection(
            tp=dist.group.WORLD, pp=own_group, cp=own_group, tp_cp=dist.group.WORLD
        )
        dataset = GPTSFTDatasetConfig(
            dataset_root=str(Path(pack_path).parent),
            seq_length=width,
            enable_offline_packing=True,
            offline_packing_specs=PackedSequenceSpecs(
                packed_sequence_size=width, packed_train_data_path=pack_path, pad_seq_to_mult=2
            ),
            do_validation=False,
            do_test=False,
        )
        global_vars.set_run_config(
            PretrainConfigContainer(
                train=TrainingConfig(micro_batch_size=1),
                model=GPTModelConfig(
                    transformer=TransformerConfig(
                        num_layers=2,
                        hidden_size=32,
                        num_attention_heads=4,
                        tensor_model_parallel_size=world_size,
                        sequence_parallel=True,
                    ),
                    seq_length=width,
                    vocab_size=128,
                ),
                optimizer=OptimizerConfig(),
                scheduler=SchedulerConfig(),
                logger=LoggerConfig(),
                checkpoint=CheckpointConfig(),
                data=DataConfig(dataset=dataset),
            )
        )
        # TP rank 0 moves the loader batch with .cuda(); keep every tensor on CPU for gloo.
        with patch("torch.cuda.current_device", return_value="cpu"):
            with patch.object(torch.Tensor, "cuda", lambda tensor, *args, **kwargs: tensor):
                cp_batch = llm_step.get_batch(
                    iter([dict(source)]) if rank == 0 else None, pg_collection=groups, vp_stage=None
                )
        batch, params = cp_batch.get_batch(), cp_batch.get_packed_seq_params()
        result = {key: batch.get(key) for key in _LLM_STEP_BATCH_KEYS}
        for field in _ATTENTION_PARAM_FIELDS:
            result[f"params.{field}"] = getattr(params, field)
        buffer = io.BytesIO()
        torch.save(result, buffer)
        result_queue.put(("ok", rank, buffer.getvalue()))
    except Exception:  # pragma: no cover - reported to the parent
        result_queue.put(("err", rank, traceback.format_exc()))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def test_llm_step_gives_every_tp_rank_the_same_padded_pack(tmp_path):
    """Every TP rank must get the same batch and attention metadata from llm_step.get_batch.

    With pad_seq_to_mult > 1 a pack has padding between its sequences, so its logical and
    physical boundaries differ. This runs llm_step at TP2 with sequence parallelism and CP1.
    """
    import io
    import queue

    import torch.multiprocessing as mp

    from megatron.bridge.data.packing.config import PackedSequenceSpecs

    # Two sequences packed with pad_seq_to_mult=2: 8 input positions of which 7 are real
    # (one zero-loss EOS pads it), then 4 real positions; the row is padded to width 16.
    width = 16
    path = tmp_path / "train.idx.parquet"
    write_packed_parquet(
        [
            {
                "input_ids": [11, 12, 13, 14, 15, 16, 17, 18, 0, 21, 22, 23, 24, 25],
                "loss_mask": [1] * 7 + [0, 0] + [1] * 4 + [0],
                "seq_start_id": [0, 9],
                "seq_lengths": [7, 4],
            }
        ],
        path,
    )
    config = GPTSFTDatasetConfig(
        dataset_root=str(tmp_path),
        seq_length=width,
        enable_offline_packing=True,
        offline_packing_specs=PackedSequenceSpecs(
            packed_sequence_size=width, packed_train_data_path=str(path), pad_seq_to_mult=2
        ),
        do_validation=False,
        do_test=False,
    )
    tokenizer = SimpleNamespace(eos_id=0, eod=0, pad_id=0)
    context = DatasetBuildContext(1, 0, 0, tokenizer=tokenizer)
    dataset, _, _ = get_dataset_provider(config)(
        context.sample_counts, config, native_context=context
    )
    collated = dataset.collate_fn([dataset[0]])
    assert collated["cu_seqlens"].tolist() == [[0, 7, 11, 11]]
    assert collated["cu_seqlens_padded"].tolist() == [[0, 8, 12, 16]]
    source_path = tmp_path / "batch.pt"
    torch.save({key: collated[key] for key in _LLM_STEP_BATCH_KEYS}, source_path)

    # Build the pack here: building it inside the spawned ranks can hang.
    world_size = 2
    ctx = mp.get_context("spawn")
    result_queue = ctx.Queue()
    procs = [
        ctx.Process(
            target=_llm_step_tp_rank,
            args=(
                rank,
                world_size,
                str(tmp_path / "store"),
                str(source_path),
                str(path),
                result_queue,
            ),
        )
        for rank in range(world_size)
    ]
    for proc in procs:
        proc.start()
    by_rank = {}
    try:
        for _ in procs:
            status, rank, payload = result_queue.get(timeout=300)
            assert status == "ok", f"rank {rank} failed:\n{payload}"
            by_rank[rank] = torch.load(io.BytesIO(payload), weights_only=True)
    except queue.Empty:
        pytest.fail("llm_step ranks did not report within 300 s")
    finally:
        for proc in procs:
            proc.join(timeout=60)
            if proc.is_alive():
                proc.terminate()

    # Which boundaries attention uses at CP1 is up to llm_step; every TP rank must use the same.
    for key, value in by_rank[0].items():
        other = by_rank[1][key]
        if isinstance(value, torch.Tensor) and isinstance(other, torch.Tensor):
            assert torch.equal(other, value), (key, value, other)
        else:
            assert other == value, (key, value, other)
    assert by_rank[1]["cu_seqlens_padded"].tolist() == [[0, 8, 12, 16]]
    assert by_rank[1]["params.cu_seqlens_q_padded"].tolist() == [0, 8, 12, 16]


@pytest.mark.parametrize("extension", ["npy", "idx.parquet"])
def test_supplied_offline_pack_loads_without_metadata(tmp_path, extension):
    """Supplied packs need no packing metadata unless pad_cu_seqlens reads it."""
    import numpy as np

    from megatron.bridge.data.packing.config import PackedSequenceSpecs

    row = {"input_ids": [1, 2, 3, 4, 5], "loss_mask": [1] * 5, "seq_start_id": [0]}
    path = tmp_path / f"train.{extension}"
    if extension == "npy":
        np.save(path, [row])
    else:
        write_packed_parquet([row], path)
    config = GPTSFTDatasetConfig(
        dataset_root=str(tmp_path),
        seq_length=16,
        enable_offline_packing=True,
        offline_packing_specs=PackedSequenceSpecs(
            packed_sequence_size=16, packed_train_data_path=str(path), pad_seq_to_mult=None
        ),
        do_validation=False,
        do_test=False,
    )
    assert config.offline_packing_specs.packed_metadata_path is None
    tokenizer = SimpleNamespace(eos_id=0, eod=0, pad_id=0)
    context = DatasetBuildContext(1, 0, 0, tokenizer=tokenizer)
    train, _, _ = get_dataset_provider(config)(
        context.sample_counts, config, native_context=context
    )
    batch = train.collate_fn([train[0]])
    assert batch["tokens"].tolist() == [[1, 2, 3, 4] + [0] * 12]
    assert batch["labels"][0, :4].tolist() == [2, 3, 4, 5]


def test_hf_rewrite_invalidates_external_jsonl_indexes(tmp_path, monkeypatch):
    from megatron.bridge.data.builders import gpt_sft
    from megatron.bridge.data.datasets.utils import _JSONLMemMapDataset, build_index_files
    from megatron.bridge.data.sources.hf import HFDatasetSourceConfig

    index_dir = str(tmp_path / "external-index")
    config = GPTSFTDatasetConfig(
        seq_length=16,
        hf_dataset=HFDatasetSourceConfig(path_or_dataset="json", split="train"),
        hf_output_root=str(tmp_path),
        hf_rewrite=True,
        do_validation=False,
        do_test=False,
        dataset_kwargs={"index_mapping_dir": index_dir},
    )
    rows = [{"input": "one", "output": "two"}, {"input": "three", "output": "four"}]
    monkeypatch.setattr(gpt_sft, "_load_hf_examples", lambda *args: rows)
    path = str(tmp_path / "training.jsonl")
    for replacement in (
        rows,
        [{"input": "longer input" * i, "output": str(i)} for i in range(1, 4)],
    ):
        rows = replacement
        gpt_sft.materialize_hf_dataset(config, tmp_path)
        build_index_files([path], newline_int=10, workers=1, index_mapping_dir=index_dir)
        dataset = _JSONLMemMapDataset([path], workers=1, index_mapping_dir=index_dir)
        assert len(dataset) == len(rows)
        assert [dataset[index] for index in range(len(dataset))] == rows
        del dataset


@pytest.mark.parametrize("external", [False, True])
def test_hf_rewrite_invalidates_global_sample_maps(tmp_path, monkeypatch, external):
    from megatron.bridge.data.builders import gpt_sft
    from megatron.bridge.data.sft_processing import PromptCompletionSFTPreprocessingConfig
    from megatron.bridge.data.sources.hf import HFDatasetSourceConfig
    from megatron.core.datasets.utils import compile_helpers

    if torch.distributed.is_initialized():
        if torch.distributed.get_rank() == 0:
            compile_helpers()
        torch.distributed.barrier()
    else:
        compile_helpers()

    # Each distributed test rank has its own source directory and cache.
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)
    monkeypatch.setattr(gpt_sft, "get_rank_safe", lambda: 0)
    index_dir = tmp_path / "indexes" if external else tmp_path
    index_dir.mkdir(exist_ok=True)
    sentinel = (
        index_dir / "other_dataset.jsonl_other_dataset.jsonl_indexmap_6mns_14msl_0.00ssp_1234s.npy"
    )
    sentinel.write_bytes(b"another split")
    config = GPTSFTDatasetConfig(
        seq_length=16,
        hf_dataset=HFDatasetSourceConfig(path_or_dataset="json", split="train"),
        preprocessing=PromptCompletionSFTPreprocessingConfig(
            prompt_column="input", completion_column="output", separator=" "
        ),
        hf_output_root=str(tmp_path),
        hf_rewrite=True,
        do_validation=False,
        do_test=False,
        memmap_workers=1,
        dataset_kwargs={
            "global_sample_mapping": True,
            "index_mapping_dir": str(index_dir) if external else None,
        },
    )
    tokenizer = SimpleNamespace(
        eos_id=0, eod=0, pad_id=0, tokenize=lambda text: [ord(c) for c in text]
    )
    rows = [{"input": str(i), "output": "answer"} for i in range(3)]
    monkeypatch.setattr(gpt_sft, "_load_hf_examples", lambda *args: rows)
    context = DatasetBuildContext(
        6, 0, 0, tokenizer=tokenizer, dataloader=DataloaderConfig(dataloader_type="single")
    )
    first, _, _ = get_dataset_provider(config)(
        context.sample_counts, config, native_context=context
    )
    assert set(first.samples_mapping[:, 0]) == {0, 1, 2}
    del first
    rows = rows[:1]
    second, _, _ = get_dataset_provider(config)(
        context.sample_counts, config, native_context=context
    )
    assert len(second) == 6
    assert set(second.samples_mapping[:, 0]) == {0}
    assert all(second[index]["input_ids"] for index in range(6))
    assert sentinel.read_bytes() == b"another split"
