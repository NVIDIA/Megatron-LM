# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""CPU regression tests for MaskedWordPieceDataset single-epoch sample index building."""

import numpy
import pytest
import torch

from megatron.core.datasets.bert_dataset import (
    BERTMaskedWordPieceDataset,
    BERTMaskedWordPieceDatasetConfig,
)
from megatron.core.datasets.blended_dataset import BlendedDataset
from megatron.core.datasets.blended_megatron_dataset_builder import BlendedMegatronDatasetBuilder
from megatron.core.datasets.indexed_dataset import IndexedDatasetBuilder
from megatron.core.datasets.masked_dataset import MaskedWordPieceDataset
from megatron.core.datasets.t5_dataset import (
    T5MaskedWordPieceDataset,
    T5MaskedWordPieceDatasetConfig,
)
from megatron.core.datasets.utils import Split, compile_helpers


class _DummyWordPieceTokenizer:
    """Minimal WordPiece tokenizer stub for CPU dataset tests."""

    vocab_size = 128
    cls = 1
    sep = 2
    mask = 3
    bos = 4
    eos = 5
    eod = 5
    pad = 0
    unique_identifiers = "dummy-wordpiece-tokenizer"

    def __init__(self) -> None:
        self.special_tokens_dict = {"pad_token": self.pad, "eos_token": self.eos}
        self.additional_special_tokens_ids = list(range(100, 120))
        self.inv_vocab = {idx: f"tok{idx}" for idx in range(self.vocab_size)}
        for idx in range(60, 90):
            self.inv_vocab[idx] = f"##sub{idx}"
        self.inv_vocab[self.pad] = "[PAD]"
        self.inv_vocab[self.cls] = "[CLS]"
        self.inv_vocab[self.sep] = "[SEP]"
        self.inv_vocab[self.mask] = "[MASK]"
        self.inv_vocab[self.bos] = "[BOS]"
        self.inv_vocab[self.eos] = "[EOS]"


@pytest.fixture
def non_distributed(monkeypatch: pytest.MonkeyPatch) -> None:
    """Simulate a non-distributed environment even under an initialized process group."""
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)


def _build_wordpiece_indexed_dataset(prefix: str, num_docs: int = 4, sents_per_doc: int = 3) -> str:
    """Build a small WordPiece-like IndexedDataset on disk."""
    builder = IndexedDatasetBuilder(prefix + ".bin", dtype=numpy.int32)
    for doc_idx in range(num_docs):
        for sent_idx in range(sents_per_doc):
            base = 10 + doc_idx * 5 + sent_idx
            tokens = torch.tensor([base, base + 1, base + 2, base + 3, 60, 61], dtype=torch.int32)
            builder.add_item(tokens)
        builder.end_document()
    builder.finalize(prefix + ".idx")
    return prefix


def _make_bert_config(cache_dir: str, tokenizer: _DummyWordPieceTokenizer, **overrides):
    """Create a BERTMaskedWordPieceDatasetConfig for CPU tests."""
    kwargs = dict(
        random_seed=42,
        sequence_length=64,
        split="100,0,0",
        path_to_cache=cache_dir,
        tokenizer=tokenizer,
        masking_probability=0.15,
        short_sequence_probability=0.0,
        masking_max_ngram=3,
        masking_do_full_word=True,
        masking_do_permutation=False,
        masking_use_longer_ngrams=False,
        masking_use_geometric_distribution=False,
        classification_head=True,
    )
    kwargs.update(overrides)
    return BERTMaskedWordPieceDatasetConfig(**kwargs)


def _make_t5_config(cache_dir: str, tokenizer: _DummyWordPieceTokenizer, **overrides):
    """Create a T5MaskedWordPieceDatasetConfig for CPU tests."""
    kwargs = dict(
        random_seed=42,
        sequence_length=64,
        sequence_length_decoder=32,
        split="100,0,0",
        path_to_cache=cache_dir,
        tokenizer=tokenizer,
        masking_probability=0.15,
        short_sequence_probability=0.0,
        masking_max_ngram=3,
        masking_do_full_word=True,
        masking_do_permutation=False,
        masking_use_longer_ngrams=False,
        masking_use_geometric_distribution=False,
    )
    kwargs.update(overrides)
    return T5MaskedWordPieceDatasetConfig(**kwargs)


def _ensure_helpers():
    """Import or compile C++ dataset helpers."""
    try:
        from megatron.core.datasets import helpers
    except ImportError:
        compile_helpers()
        from megatron.core.datasets import helpers
    return helpers


def _spy_build_mapping(monkeypatch: pytest.MonkeyPatch):
    """Wrap helpers.build_mapping to record calls."""
    helpers = _ensure_helpers()
    orig_build_mapping = helpers.build_mapping
    calls = []

    def _wrapped(*args, **kwargs):
        calls.append((args, kwargs))
        return orig_build_mapping(*args, **kwargs)

    monkeypatch.setattr(helpers, "build_mapping", _wrapped)
    return calls


@pytest.mark.parametrize("dataset_kind", ["bert", "t5"])
def test_masked_dataset_single_epoch_num_samples_none(
    tmp_path, non_distributed, monkeypatch, dataset_kind
):
    """MaskedWordPieceDataset(num_samples=None) builds one epoch and hits cache on reload."""
    calls = _spy_build_mapping(monkeypatch)
    tokenizer = _DummyWordPieceTokenizer()
    prefix = _build_wordpiece_indexed_dataset(str(tmp_path / f"{dataset_kind}_data"))
    cache_dir = str(tmp_path / f"{dataset_kind}_cache")
    indices = numpy.arange(4, dtype=numpy.int32)

    if dataset_kind == "bert":
        config = _make_bert_config(cache_dir, tokenizer)
        dataset_cls = BERTMaskedWordPieceDataset
    else:
        config = _make_t5_config(cache_dir, tokenizer)
        dataset_cls = T5MaskedWordPieceDataset

    low_level = dataset_cls.build_low_level_dataset(prefix, config)
    dataset = dataset_cls(low_level, prefix, indices, None, Split.valid, config)

    assert len(calls) == 1
    # 4 documents x 3 sentences of 6 tokens each (max seq len 64 -> 1 sample/doc).
    assert len(dataset) == 4

    first_pass = [dataset[i] for i in range(len(dataset))]
    second_pass = [dataset[i] for i in range(len(dataset))]
    for sample_a, sample_b in zip(first_pass, second_pass):
        assert set(sample_a.keys()) == set(sample_b.keys())
        for key in sample_a:
            numpy.testing.assert_array_equal(sample_a[key], sample_b[key])

    # Reloading with num_samples=None hits the cache without calling build_mapping again.
    reloaded = dataset_cls(
        dataset_cls.build_low_level_dataset(prefix, config),
        prefix,
        indices,
        None,
        Split.valid,
        config,
    )
    assert len(calls) == 1
    assert len(reloaded) == len(dataset)
    numpy.testing.assert_array_equal(reloaded.sample_index, dataset.sample_index)


@pytest.mark.parametrize("dataset_kind", ["bert", "t5"])
def test_masked_dataset_explicit_num_samples_and_cache_isolation(
    tmp_path, non_distributed, monkeypatch, dataset_kind
):
    """Explicit num_samples (8 and 0) and None use distinct cache keys on the same split."""
    calls = _spy_build_mapping(monkeypatch)
    tokenizer = _DummyWordPieceTokenizer()
    prefix = _build_wordpiece_indexed_dataset(str(tmp_path / f"{dataset_kind}_explicit"))
    cache_dir = str(tmp_path / f"{dataset_kind}_explicit_cache")
    indices = numpy.arange(4, dtype=numpy.int32)

    if dataset_kind == "bert":
        config = _make_bert_config(cache_dir, tokenizer)
        dataset_cls = BERTMaskedWordPieceDataset
    else:
        config = _make_t5_config(cache_dir, tokenizer)
        dataset_cls = T5MaskedWordPieceDataset

    ds_multi = dataset_cls(
        dataset_cls.build_low_level_dataset(prefix, config), prefix, indices, 8, Split.train, config
    )
    assert len(ds_multi) == 8
    assert len(calls) == 1

    ds_empty = dataset_cls(
        dataset_cls.build_low_level_dataset(prefix, config), prefix, indices, 0, Split.train, config
    )
    assert len(ds_empty) == 0
    assert len(calls) == 2

    ds_full = dataset_cls(
        dataset_cls.build_low_level_dataset(prefix, config),
        prefix,
        indices,
        None,
        Split.train,
        config,
    )
    assert len(ds_full) == 4
    assert len(calls) == 3
    assert ds_full.unique_description_hash != ds_multi.unique_description_hash
    assert ds_full.unique_description_hash != ds_empty.unique_description_hash

    ds_full_reloaded = dataset_cls(
        dataset_cls.build_low_level_dataset(prefix, config),
        prefix,
        indices,
        None,
        Split.train,
        config,
    )
    assert len(calls) == 3
    assert len(ds_full_reloaded) == 4
    numpy.testing.assert_array_equal(ds_full_reloaded.sample_index, ds_full.sample_index)

    ds_empty_reloaded = dataset_cls(
        dataset_cls.build_low_level_dataset(prefix, config), prefix, indices, 0, Split.train, config
    )
    assert len(calls) == 3
    assert len(ds_empty_reloaded) == 0
    assert ds_full_reloaded.unique_description_hash != ds_empty_reloaded.unique_description_hash


@pytest.mark.parametrize("dataset_kind", ["bert", "t5"])
def test_blended_builder_full_validation_single_epoch_masked_dataset(
    tmp_path, non_distributed, dataset_kind
):
    """BlendedMegatronDatasetBuilder full_validation and exhaustive builds work for BERT and T5."""
    _ensure_helpers()
    tokenizer = _DummyWordPieceTokenizer()
    prefixes = [
        _build_wordpiece_indexed_dataset(str(tmp_path / f"{dataset_kind}_val_{i}"))
        for i in range(2)
    ]
    cache_dir = str(tmp_path / f"{dataset_kind}_builder_cache")

    if dataset_kind == "bert":
        config = _make_bert_config(
            cache_dir,
            tokenizer,
            split=None,
            blend_per_split=[None, (prefixes, None), None],
            multiple_validation_sets=True,
            full_validation=True,
        )
        dataset_cls = BERTMaskedWordPieceDataset
    else:
        config = _make_t5_config(
            cache_dir,
            tokenizer,
            split=None,
            blend_per_split=[None, (prefixes, None), None],
            multiple_validation_sets=True,
            full_validation=True,
        )
        dataset_cls = T5MaskedWordPieceDataset

    _, valid_datasets, _ = BlendedMegatronDatasetBuilder(
        dataset_cls, [None, None, None], lambda: True, config
    ).build()

    assert isinstance(valid_datasets, list) and len(valid_datasets) == 2
    for ds in valid_datasets:
        assert isinstance(ds, dataset_cls)
        assert len(ds) == 4
        _ = ds[0]

    # Exhaustive multi-dataset single-epoch blend (weights=None, size=None).
    blend_config = (
        _make_bert_config(
            str(tmp_path / f"{dataset_kind}_blend_cache"),
            tokenizer,
            split=None,
            blend_per_split=[(prefixes, None), None, None],
        )
        if dataset_kind == "bert"
        else _make_t5_config(
            str(tmp_path / f"{dataset_kind}_blend_cache"),
            tokenizer,
            split=None,
            blend_per_split=[(prefixes, None), None, None],
        )
    )
    train_blended, _, _ = BlendedMegatronDatasetBuilder(
        dataset_cls, [None, None, None], lambda: True, blend_config
    ).build()
    assert isinstance(train_blended, BlendedDataset)
    assert len(train_blended) == 8
    for idx in range(len(train_blended)):
        assert "dataset_id" in train_blended[idx]


def test_masked_dataset_single_epoch_under_distributed_rank0(tmp_path, monkeypatch):
    """Under initialized rank-0 torch.distributed, num_samples=None succeeds in build_mapping."""
    calls = _spy_build_mapping(monkeypatch)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda *args, **kwargs: 0)

    tokenizer = _DummyWordPieceTokenizer()
    prefix = _build_wordpiece_indexed_dataset(str(tmp_path / "dist_data"))
    indices = numpy.arange(4, dtype=numpy.int32)

    bert_cfg = _make_bert_config(str(tmp_path / "dist_bert_cache"), tokenizer)
    bert_ds = BERTMaskedWordPieceDataset(
        BERTMaskedWordPieceDataset.build_low_level_dataset(prefix, bert_cfg),
        prefix,
        indices,
        None,
        Split.valid,
        bert_cfg,
    )
    assert isinstance(bert_ds, MaskedWordPieceDataset)
    assert len(bert_ds) == 4

    t5_cfg = _make_t5_config(str(tmp_path / "dist_t5_cache"), tokenizer)
    t5_ds = T5MaskedWordPieceDataset(
        T5MaskedWordPieceDataset.build_low_level_dataset(prefix, t5_cfg),
        prefix,
        indices,
        None,
        Split.valid,
        t5_cfg,
    )
    assert isinstance(t5_ds, MaskedWordPieceDataset)
    assert len(t5_ds) == 4
    assert len(calls) == 2
