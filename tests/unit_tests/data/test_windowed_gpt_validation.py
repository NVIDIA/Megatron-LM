# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

from dataclasses import replace

import numpy
import pytest
import torch

from megatron.core.datasets.blended_megatron_dataset_builder import BlendedMegatronDatasetBuilder
from megatron.core.datasets.gpt_dataset import GPTDataset, GPTDatasetConfig
from megatron.core.datasets.indexed_dataset import IndexedDataset, IndexedDatasetBuilder
from megatron.core.datasets.utils import Split
from megatron.core.tokenizers import MegatronTokenizer
from megatron.training.datasets import data_samplers


@pytest.fixture(scope="module")
def tokenizer():
    return MegatronTokenizer.from_pretrained(metadata_path={"library": "null-text"}, vocab_size=128)


@pytest.fixture
def config(tokenizer):
    return GPTDatasetConfig(
        tokenizer=tokenizer,
        random_seed=1234,
        sequence_length=7,
        windowed_validation=True,
        reset_position_ids=False,
        reset_attention_mask=False,
        eod_mask_loss=False,
    )


def write_documents(prefix, documents):
    builder = IndexedDatasetBuilder(prefix + ".bin", dtype=numpy.uint16)
    for document in documents:
        builder.add_document(torch.tensor(document, dtype=torch.long), [len(document)])
    builder.finalize(prefix + ".idx")


@pytest.fixture
def make_dataset(tmp_path, config):
    def build(documents, num_samples=None, split=Split.valid, **overrides):
        prefix = str(tmp_path / "data")
        write_documents(prefix, documents)
        cfg = replace(config, blend=([prefix], None), split="1,1,1", path_to_cache="", **overrides)
        cfg.validate()
        indices = numpy.arange(len(documents), dtype=numpy.int32)
        return GPTDataset(IndexedDataset(prefix), prefix, indices, num_samples, split, cfg)

    return build


def scored_labels(sample):
    return sample["labels"][sample["loss_mask"].bool()].tolist()


def with_options(dataset, **options):
    return GPTDataset(
        dataset.dataset,
        dataset.dataset_path,
        dataset.indices,
        dataset.num_samples,
        dataset.index_split,
        replace(dataset.config, **options),
    )


@pytest.mark.parametrize("add_extra_token", [True, False])
def test_default_overlap_context_and_tail(make_dataset, add_extra_token):
    # Seven raw tokens per window, three retained as context in the next window.
    dataset = make_dataset([range(10, 24)], add_extra_token_to_sequence=add_extra_token)
    assert len(dataset) == 3
    for index, (first_input, targets, mask) in enumerate(
        [
            (10, [11, 12, 13, 14, 15, 16], [1, 1, 1, 1, 1, 1, 0]),
            (14, [17, 18, 19, 20], [0, 0, 1, 1, 1, 1, 0]),
            (18, [21, 22, 23], [0, 0, 1, 1, 1, 0, 0]),
        ]
    ):
        row = dataset[index]
        for field in ("tokens", "labels", "loss_mask", "position_ids"):
            assert row[field].shape == (7,)
        assert row["attention_mask"].shape == (1, 7, 7)
        assert row["tokens"][:6].tolist() == list(range(first_input, first_input + 6))
        assert row["loss_mask"].tolist() == mask
        assert scored_labels(row) == targets


@pytest.mark.parametrize("overlap", [0, 1, 3, 6])
def test_complete_validation_scores_each_document_target_once(make_dataset, overlap):
    docs = [range(10, 24), [], [38], [40, 41], range(50, 57), range(70, 78)]
    dataset = make_dataset(docs, validation_window_overlap=overlap)
    all_targets = []
    for index in reversed(range(len(dataset))):
        row = dataset[index]
        targets = scored_labels(row)
        assert targets
        document = next(doc for doc in docs if targets[0] in doc)
        if targets[0] != document[1]:
            first_input = row["tokens"][0].item()
            assert document.index(targets[0]) - document.index(first_input) == max(1, overlap)
        assert all(t in document for t in row["tokens"].tolist() if t)
        assert all(t in document for t in targets)
        all_targets.extend(targets)
    assert sorted(all_targets) == sorted(target for doc in docs for target in doc[1:])
    assert not dataset[None]["loss_mask"].any()


def test_fixed_sample_count_can_span_epochs(make_dataset):
    dataset = make_dataset([range(10, 18)], num_samples=5)
    assert len(dataset) == 5
    assert [scored_labels(dataset[i]) for i in range(5)] == [
        [11, 12, 13, 14, 15, 16],
        [17],
        [11, 12, 13, 14, 15, 16],
        [17],
        [11, 12, 13, 14, 15, 16],
    ]


def test_overlap_preserves_eod_loss_mask(make_dataset, tokenizer):
    doc = [10, 11, 12, 13, 14, 15, tokenizer.eod, 17, 18]
    dataset = make_dataset([doc], eod_mask_loss=True)
    assert scored_labels(dataset[0]) == [11, 12, 13, 14, 15, tokenizer.eod]
    assert scored_labels(dataset[1]) == [18]


@pytest.mark.parametrize("split", [Split.train, Split.test])
def test_other_splits_preserve_packed_rows_and_cache_keys(make_dataset, split):
    docs = [range(10, 38), range(40, 54)]
    packed = make_dataset(docs, split=split, windowed_validation=False)
    windowed = with_options(packed, windowed_validation=True, validation_window_overlap=4)
    assert windowed.unique_description_hash == packed.unique_description_hash
    assert len(windowed) == len(packed)
    for i in range(len(packed)):
        reference = packed[i]
        sample = windowed[i]
        assert sample.keys() == reference.keys()
        for field in sample:
            torch.testing.assert_close(sample[field], reference[field])


def test_windowed_validation_cache_keys_include_overlap(make_dataset):
    docs = [range(10, 38)]
    packed = make_dataset(docs, windowed_validation=False)
    default = with_options(packed, windowed_validation=True)
    override = with_options(default, validation_window_overlap=1)
    assert len({ds.unique_description_hash for ds in (packed, default, override)}) == 3


@pytest.mark.parametrize("num_samples", [None, 1])
def test_validation_builder_fast_cache_load(tmp_path, config, num_samples):
    prefix = str(tmp_path / "valid")
    write_documents(prefix, [range(10, 18)])
    cfg = replace(
        config,
        blend_per_split=[None, ([prefix], None), None],
        path_to_cache=str(tmp_path / "cache"),
    )
    for fast_load in (False, True):
        cfg = replace(cfg, fast_cache_load=fast_load, defer_npy_index_mmap=fast_load)
        train, valid, test = BlendedMegatronDatasetBuilder(
            GPTDataset, [0, num_samples, 0], lambda: True, cfg
        ).build()
        assert train is None and test is None
        expected = [[11, 12, 13, 14, 15, 16], [17]]
        assert [scored_labels(valid[i]) for i in range(len(valid))] == expected[:num_samples]


def test_full_validation_finishes_the_blend_on_all_ranks(tmp_path, config, run_config, monkeypatch):
    # 19 windows need two 16-sample steps, with only three real windows in the last step.
    documents = [[1], range(10, 53), range(60, 99)]
    prefixes = [str(tmp_path / name) for name in ("empty", "first", "second")]
    for prefix, document in zip(prefixes, documents):
        write_documents(prefix, [document])
    cfg = replace(config, blend_per_split=[None, (prefixes, None), None], full_validation=True)
    _, valid, _ = BlendedMegatronDatasetBuilder(GPTDataset, [0, None, 0], lambda: True, cfg).build()
    assert len(valid) == 19
    run_config.data.dataset = cfg
    run_config.data.dataloader.num_workers = 0
    run_config.data.dataloader.pin_memory = False
    run_config.validation.full_validation = True
    run_config.validation.eval_micro_batch_size = 2
    run_config.validation.eval_global_batch_size = 16
    monkeypatch.setattr(data_samplers.mpu, "get_data_parallel_world_size", lambda: 4)

    visited_indices = []
    ranks_with_only_padding_in_final_step = []
    targets = []
    for rank in range(4):
        monkeypatch.setattr(data_samplers.mpu, "get_data_parallel_rank", lambda: rank)
        loader = data_samplers.build_pretraining_data_loader(valid, consumed_samples=0)
        assert loader.batch_sampler.num_global_batches == 2
        batches = list(loader)
        assert len(loader) == len(batches) == 4  # Two microbatches on each rank, in each step.
        if all(not batch["loss_mask"].any() for batch in batches[2:]):
            ranks_with_only_padding_in_final_step.append(rank)
        for indices, batch in zip(loader.batch_sampler, batches, strict=True):
            assert batch["labels"].shape == (2, 7)
            for idx, mask, labels in zip(indices, batch["loss_mask"], batch["labels"], strict=True):
                visited_indices.append(idx)
                if idx is None:
                    assert not mask.any()
                else:
                    targets.extend(labels[mask.bool()].tolist())
    assert ranks_with_only_padding_in_final_step
    assert visited_indices.count(None) == 13
    assert sorted(i for i in visited_indices if i is not None) == list(range(len(valid)))
    assert sorted(targets) == sorted(token for doc in documents for token in doc[1:])


def test_default_full_validation_sampler_keeps_rank_local_lengths():
    for rank, expected in enumerate(([[0], [4]], [[1]], [[2]], [[3]])):
        sampler = data_samplers.MegatronFullValidationSampler(5, rank, 4)
        assert len(sampler) == len(expected)
        assert list(sampler) == expected


@pytest.mark.parametrize("sources", [1, 2])
def test_full_validation_requires_at_least_one_target(tmp_path, config, sources):
    prefixes = [str(tmp_path / str(i)) for i in range(sources)]
    for prefix in prefixes:
        write_documents(prefix, [[1], [2]])
    cfg = replace(config, blend_per_split=[None, (prefixes, None), None], full_validation=True)
    with pytest.raises(ValueError, match="at least two tokens"):
        _, valid, _ = BlendedMegatronDatasetBuilder(
            GPTDataset, [0, None, 0], lambda: True, cfg
        ).build()
        data_samplers.build_pretraining_data_loader(valid, consumed_samples=0)


@pytest.mark.parametrize(
    "options",
    [
        {"sequence_length": 1},
        {"validation_window_overlap": -1},
        {"validation_window_overlap": 7},
        {"windowed_validation": False, "validation_window_overlap": 0},
    ],
)
def test_invalid_window_configuration(make_dataset, options):
    with pytest.raises(AssertionError, match="(?i)window"):
        make_dataset([range(10, 20)], **options)


@pytest.mark.parametrize("per_split", [True, False])
def test_bounded_natural_blend_repeats_full_passes(tmp_path, config, per_split):
    prefixes = [str(tmp_path / name) for name in ("first", "second")]
    documents = [range(10, 24), range(50, 59)]
    for prefix, document in zip(prefixes, documents, strict=True):
        write_documents(prefix, [document])
    blend = (prefixes, None)
    options = (
        {"blend_per_split": [None, blend, None]}
        if per_split
        else {"blend": blend, "split": "0,1,0"}
    )
    cfg = replace(config, path_to_cache=str(tmp_path / "cache"), **options)

    def build(size):
        return BlendedMegatronDatasetBuilder(GPTDataset, [0, size, 0], lambda: True, cfg).build()[1]

    full = build(None)
    one_pass = [scored_labels(full[i]) for i in range(len(full))]
    assert sorted(t for row in one_pass for t in row) == [t for doc in documents for t in doc[1:]]
    budget = 2 * len(full) + 1
    for defer in (False, True):
        cfg = replace(cfg, defer_npy_index_mmap=defer, fast_cache_load=per_split and defer)
        bounded = build(budget)
        assert len(bounded) == budget
        assert [scored_labels(bounded[i]) for i in range(budget)] == one_pass * 2 + one_pass[:1]
        assert scored_labels(bounded[-1]) == one_pass[0]
        with pytest.raises(IndexError):
            bounded[budget]
