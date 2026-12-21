# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import multiprocessing as mp
import os
import traceback
from unittest import mock

import numpy
import pytest
import torch.distributed as dist

from megatron.core.datasets.bert_dataset import (
    BERTMaskedWordPieceDataset,
    BERTMaskedWordPieceDatasetConfig,
)
from megatron.core.datasets.blended_megatron_dataset_builder import BlendedMegatronDatasetBuilder
from megatron.core.datasets.blended_megatron_dataset_config import BlendedMegatronDatasetConfig
from megatron.core.datasets.gpt_dataset import (
    GPTDataset,
    GPTDatasetConfig,
    _build_document_index,
    _build_shuffle_index,
)
from megatron.core.datasets.indexed_dataset import IndexedDatasetBuilder
from megatron.core.datasets.utils import (
    cache_builder_rank_context,
    compile_helpers,
    is_cache_builder_rank,
)


class _DummyTokenizer:
    """Minimal picklable tokenizer for GPT and BERT dataset cache tests."""

    def __init__(self, vocab_size: int = 128):
        self.vocab_size = vocab_size
        self.pad = 0
        self.eod = 1
        self.eos = 1
        self.cls = 2
        self.sep = 3
        self.mask = 4
        self.inv_vocab = {i: f"tok_{i}" for i in range(vocab_size)}
        self.vocab = {v: k for k, v in self.inv_vocab.items()}
        self.unique_identifiers = {"class": "_DummyTokenizer", "vocab_size": vocab_size}


def _ensure_helpers_compiled() -> None:
    if dist.is_available() and dist.is_initialized():
        if dist.get_rank() == 0:
            compile_helpers()
        dist.barrier()
    else:
        compile_helpers()


def _run_on_primary_rank(fn) -> None:
    if dist.is_available() and dist.is_initialized():
        try:
            if dist.get_rank() == 0:
                fn()
        finally:
            dist.barrier()
    else:
        fn()


def _create_indexed_dataset(prefix: str, num_docs: int = 24, sentences_per_doc: int = 2) -> None:
    builder = IndexedDatasetBuilder(prefix + ".bin", dtype=numpy.int32)
    for doc_id in range(num_docs):
        lengths = []
        tokens = []
        for s_idx in range(sentences_per_doc):
            sent = [10 + (doc_id * 7 + s_idx * 3 + i) % 80 for i in range(8)]
            tokens.extend(sent)
            lengths.append(len(sent))
        builder.add_document(tokens, lengths)
    builder.finalize(prefix + ".idx")


def _gpt_node_local_cache_worker(
    rank, world_size, store_path, data_prefix, cache_dirs, local_ranks, consumer_ranks, queue
):
    try:
        os.environ.pop("SLURM_NODEID", None)
        os.environ.pop("GROUP_RANK", None)
        os.environ["LOCAL_RANK"] = str(local_ranks[rank])
        store = dist.FileStore(store_path, world_size)
        dist.init_process_group(backend="gloo", store=store, rank=rank, world_size=world_size)

        cfg = GPTDatasetConfig(
            random_seed=1234,
            sequence_length=16,
            blend=([data_prefix], None),
            split="80,20,0",
            path_to_cache=cache_dirs[rank],
            node_local_cache=True,
            reset_position_ids=False,
            reset_attention_mask=False,
            eod_mask_loss=False,
            tokenizer=_DummyTokenizer(),
        )
        datasets = BlendedMegatronDatasetBuilder(
            GPTDataset, [16, 4, 0], lambda: rank in consumer_ranks, cfg
        ).build()
        train_ds = datasets[0]
        if rank in consumer_ranks:
            assert train_ds is not None and len(train_ds) >= 16
            doc_idx = numpy.array(train_ds.document_index)
            queue.put(("ok", rank, (len(train_ds), doc_idx.tolist())))
        else:
            assert train_ds is None
            queue.put(("ok", rank, None))
    except Exception:
        queue.put(("err", rank, traceback.format_exc()))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def _bert_node_local_cache_worker(rank, world_size, store_path, data_prefix, cache_dirs, queue):
    try:
        os.environ.pop("SLURM_NODEID", None)
        os.environ.pop("GROUP_RANK", None)
        os.environ["LOCAL_RANK"] = "0"
        store = dist.FileStore(store_path, world_size)
        dist.init_process_group(backend="gloo", store=store, rank=rank, world_size=world_size)

        cfg = BERTMaskedWordPieceDatasetConfig(
            random_seed=1234,
            sequence_length=16,
            blend=([data_prefix], None),
            split="80,20,0",
            path_to_cache=cache_dirs[rank],
            node_local_cache=True,
            tokenizer=_DummyTokenizer(),
            masking_probability=0.15,
            short_sequence_probability=0.1,
            masking_max_ngram=3,
            masking_do_full_word=True,
            masking_do_permutation=False,
            masking_use_longer_ngrams=False,
            masking_use_geometric_distribution=False,
            classification_head=False,
        )
        datasets = BlendedMegatronDatasetBuilder(
            BERTMaskedWordPieceDataset, [16, 4, 0], lambda: True, cfg
        ).build()
        train_ds = datasets[0]
        assert train_ds is not None and len(train_ds) >= 16
        sample_idx = numpy.array(train_ds.sample_index)
        queue.put(("ok", rank, (len(train_ds), sample_idx.tolist())))
    except Exception:
        queue.put(("err", rank, traceback.format_exc()))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def _ref_build_document_index(documents, num_epochs, rng, separate_final_epoch):
    if not separate_final_epoch or num_epochs == 1:
        doc_idx = numpy.mgrid[0:num_epochs, 0 : len(documents)][1]
        doc_idx[:] = documents
        doc_idx = doc_idx.reshape(-1).astype(numpy.int32)
        rng.shuffle(doc_idx)
        return doc_idx
    first = _ref_build_document_index(documents, num_epochs - 1, rng, False)
    last = _ref_build_document_index(documents, 1, rng, False)
    return numpy.concatenate((first, last))


def _ref_build_shuffle_index(num_samples, total_size, rng):
    dtype_ = numpy.uint32
    if total_size >= (numpy.iinfo(numpy.uint32).max - 1):
        dtype_ = numpy.int64
    first = numpy.arange(0, num_samples, 1, dtype=dtype_)
    rng.shuffle(first)
    if num_samples == total_size:
        return first
    last = numpy.arange(num_samples, total_size, 1, dtype=dtype_)
    rng.shuffle(last)
    return numpy.concatenate((first, last))


@pytest.mark.parametrize("seed", [0, 42, 1234, 2**31 - 1])
@pytest.mark.parametrize("num_epochs,separate_final", [(1, False), (3, False), (4, True)])
def test_fast_document_and_shuffle_index_bitwise_equal(seed, num_epochs, separate_final):
    documents = numpy.arange(100, 100 + 257, dtype=numpy.int32)

    rng_ref = numpy.random.RandomState(seed)
    rng_fast = numpy.random.RandomState(seed)

    ref_doc = _ref_build_document_index(documents, num_epochs, rng_ref, separate_final)
    fast_doc = _build_document_index(documents, num_epochs, rng_fast, separate_final)

    assert fast_doc.dtype == numpy.int32
    assert numpy.array_equal(fast_doc, ref_doc)

    # Ensure RNG state continuity into _build_shuffle_index is bit-exact
    total_samples = 500
    num_samples = 380 if separate_final else total_samples
    ref_shuf = _ref_build_shuffle_index(num_samples, total_samples, rng_ref)
    fast_shuf = _build_shuffle_index(num_samples, total_samples, rng_fast)

    assert fast_shuf.dtype == ref_shuf.dtype
    assert numpy.array_equal(fast_shuf, ref_shuf)
    # Subsequent draws from both RandomState objects must still match
    assert numpy.array_equal(
        rng_fast.randint(0, 10**6, size=32), rng_ref.randint(0, 10**6, size=32)
    )


def test_node_local_cache_config_validation():
    with pytest.raises(AssertionError, match="node_local_cache"):
        BlendedMegatronDatasetConfig(
            random_seed=1234, sequence_length=16, node_local_cache=True
        ).validate()
    cfg = BlendedMegatronDatasetConfig(
        random_seed=1234,
        sequence_length=16,
        path_to_cache="/dev/shm/npy_index",
        node_local_cache=True,
    )
    cfg.validate_without_tokenizer()


def test_is_cache_builder_rank(monkeypatch):
    with (
        mock.patch("torch.distributed.is_initialized", return_value=True),
        mock.patch("torch.distributed.get_rank", return_value=4),
    ):
        assert is_cache_builder_rank(node_local_cache=False) is False
        monkeypatch.setenv("LOCAL_RANK", "0")
        assert is_cache_builder_rank(node_local_cache=True) is True
        monkeypatch.setenv("LOCAL_RANK", "1")
        assert is_cache_builder_rank(node_local_cache=True) is False
        with cache_builder_rank_context(True):
            assert is_cache_builder_rank(node_local_cache=True) is True
            assert is_cache_builder_rank(node_local_cache=False) is False
        assert is_cache_builder_rank(node_local_cache=True) is False


@pytest.mark.parametrize(
    "node_assignments,local_ranks,consumer_ranks",
    [
        # Node 0: rank 0 (local 0, consumer), rank 1 (local 1, non-consumer)
        # Node 1: rank 2 (local 0, non-consumer), rank 3 (local 1, consumer)
        ([0, 0, 1, 1], [0, 1, 0, 1], {0, 3}),
        # Node 0: rank 0 (local 0, consumer)
        # Node 1: rank 1 (local 0, non-consumer), rank 2 & 3 (local 1 & 2, consumers)
        ([0, 1, 1, 1], [0, 0, 1, 2], {0, 2, 3}),
    ],
)
def test_node_local_cache_when_local_rank_0_not_consumer(
    tmp_path, node_assignments, local_ranks, consumer_ranks
):
    _ensure_helpers_compiled()

    def _run():
        data_prefix = str(tmp_path / "gpt_data")
        _create_indexed_dataset(data_prefix)

        node_dirs = [str(tmp_path / "cache_node0"), str(tmp_path / "cache_node1")]
        cache_dirs = [node_dirs[n] for n in node_assignments]
        store_path = str(tmp_path / "gloo_gpt.store")
        world_size = len(node_assignments)

        ctx = mp.get_context("spawn")
        queue = ctx.Queue()
        procs = [
            ctx.Process(
                target=_gpt_node_local_cache_worker,
                args=(
                    rank,
                    world_size,
                    store_path,
                    data_prefix,
                    cache_dirs,
                    local_ranks,
                    consumer_ranks,
                    queue,
                ),
            )
            for rank in range(world_size)
        ]
        for proc in procs:
            proc.start()

        results = {}
        for _ in procs:
            status, rank, payload = queue.get(timeout=120)
            assert status == "ok", f"rank {rank} failed:\n{payload}"
            results[rank] = payload
        for proc in procs:
            proc.join(timeout=60)
            assert proc.exitcode == 0

        for node_dir in node_dirs:
            files = os.listdir(node_dir)
            assert any(f.endswith("document_index.npy") for f in files)
            assert any(f.endswith("sample_index.npy") for f in files)
            assert any(f.endswith("shuffle_index.npy") for f in files)

        ref_result = results[min(consumer_ranks)]
        for rank in range(world_size):
            if rank in consumer_ranks:
                assert results[rank] == ref_result
            else:
                assert results[rank] is None

    _run_on_primary_rank(_run)


def test_node_local_cache_masked_bert_two_nodes(tmp_path):
    _ensure_helpers_compiled()

    def _run():
        data_prefix = str(tmp_path / "bert_data")
        _create_indexed_dataset(data_prefix, num_docs=24, sentences_per_doc=3)

        cache_dirs = [str(tmp_path / "bert_node0"), str(tmp_path / "bert_node1")]
        store_path = str(tmp_path / "gloo_bert.store")
        world_size = 2

        ctx = mp.get_context("spawn")
        queue = ctx.Queue()
        procs = [
            ctx.Process(
                target=_bert_node_local_cache_worker,
                args=(rank, world_size, store_path, data_prefix, cache_dirs, queue),
            )
            for rank in range(world_size)
        ]
        for proc in procs:
            proc.start()

        results = {}
        for _ in procs:
            status, rank, payload = queue.get(timeout=120)
            assert status == "ok", f"rank {rank} failed:\n{payload}"
            results[rank] = payload
        for proc in procs:
            proc.join(timeout=60)
            assert proc.exitcode == 0

        for node_dir in cache_dirs:
            files = os.listdir(node_dir)
            assert any(f.endswith("sample_index.npy") for f in files)
            assert any(f.endswith("description.txt") for f in files)

        assert results[0] == results[1]

    _run_on_primary_rank(_run)
