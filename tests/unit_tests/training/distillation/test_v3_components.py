# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Unit tests for offline KD V3 components and Wave 1 P0/P1 regression fixes."""

import os
import sys
import threading
import warnings
from collections import OrderedDict
from types import ModuleType, SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from megatron.core import parallel_state as mpu
from megatron.training import checkpointing, global_vars
from megatron.training.config.offline_distillation_config import (
    LogitsLoadConfig,
    LogitsSaveConfig,
    OfflineDistillationConfig,
)
from megatron.training.datasets import providers as dataset_providers
from megatron.training.distillation import (
    corpus_runtime,
    logits_saver,
    v3_options,
    v3_runtime,
    v3_saver,
    v3_storage,
)
from megatron.training.distillation.format import arrow, blend, corpus
from megatron.training.distillation.format.contract import FORMAT_VERSION
from megatron.training.distillation.format.index_cache import BoundedIndexCache
from megatron.training.distillation.v3_datasets import _ValidationConfig, build_validation_datasets
from megatron.training.distillation.v3_options import _RunOptions, runtime_options
from megatron.training.distillation.v3_replay import ReplayReader
from megatron.training.distillation.v3_saver import TRACKER, PairedLogitsSaver
from megatron.training.distillation.v3_storage import Storage
from megatron.training.state import TrainState


@pytest.fixture(autouse=True)
def _reset_v3_runtime():
    """Ensure every test starts and ends with clean V3 runtime state."""
    v3_runtime.reset_runtime()
    yield
    v3_runtime.reset_runtime()


def _minimal_replay_metadata(gbs: int = 4) -> dict:
    return {
        "format_version": FORMAT_VERSION,
        "contract": {
            "tokenizer": {"sha256": "abc123"},
            "attention_mode": "causal",
            "prefix_stable": True,
            "features": [],
            "first_iteration": 0,
            "global_batch_size": gbs,
        },
        "recorded": {},
        "provenance": {},
    }


def _make_saver(tmp_path, *, pending_writes=None, manager=None) -> PairedLogitsSaver:
    """Create a lightweight PairedLogitsSaver without spawning subprocesses or needing MPU."""
    saver = PairedLogitsSaver.__new__(PairedLogitsSaver)
    saver.save_dir = str(tmp_path)
    saver.tp_rank = 0
    saver.cp_rank = 0
    saver.dp_rank = 0
    saver.dp_size = 1
    saver._pending_writes = OrderedDict(pending_writes or {})
    saver._meta_bytes = b"{}"
    saver._results = {}
    saver._result_manager = manager
    saver._failure_event = threading.Event()
    saver._last_flush = None
    saver._hook_handles = []
    saver._loss_overrides = []
    return saver


def _write_corpus_source(root_dir: str, name: str, num_samples: int = 4) -> None:
    """Write a minimal valid corpus source with one published chunk."""
    tokens = torch.arange(num_samples * 2, dtype=torch.int64)
    inputs = {
        "sample_offsets": torch.arange(0, (num_samples + 1) * 2, 2, dtype=torch.int64),
        "tokens": tokens,
        "labels": tokens,
        "position_ids": torch.tensor([0, 1] * num_samples, dtype=torch.int64),
        "loss_mask": torch.ones(num_samples * 2, dtype=torch.bool),
        "segment_lengths": torch.full((num_samples,), 2, dtype=torch.int64),
        "segment_counts": torch.ones(num_samples, dtype=torch.int64),
    }
    values = torch.full((num_samples * 2, 1), -0.5, dtype=torch.float16)
    indices = torch.zeros((num_samples * 2, 1), dtype=torch.int64)
    tail = torch.full((num_samples * 2,), -0.933, dtype=torch.float32)
    batch = arrow.samples_batch(inputs, values, indices, tail, vocab_size=32)

    meta = {
        "format_version": FORMAT_VERSION,
        "contract": {
            "tokenizer": {"sha256": "tok-hash"},
            "attention_mode": "causal",
            "prefix_stable": True,
            "features": [],
            "num_samples": num_samples,
        },
        "recorded": {"teacher": "t@10"},
        "provenance": {},
    }
    data, part_index = arrow.write_file([batch], meta)
    storage = Storage(os.path.join(root_dir, name))
    chunk_dir = v3_storage.flush_dir(v3_storage.CHUNK, 0, 1)
    part_file = v3_storage.part_name(0)
    storage.write(f"{chunk_dir}/{part_file}", data)
    schemas, parts = arrow.share_schemas([{"path": part_file, **part_index}])
    chunk = {
        "chunk_version": corpus.CHUNK_VERSION,
        "producer": {"name": "megatron", "start_iteration": 0, "end_iteration": 1},
        "settings": meta,
        "schemas": schemas,
        "parts": parts,
    }
    corpus.publish_chunk(storage, chunk_dir, chunk)


# ---------------------------------------------------------------------------
# 1. BoundedIndexCache
# ---------------------------------------------------------------------------


def test_bounded_index_cache_hit_miss_and_lru_eviction():
    """Hits refresh recency; misses beyond max_entries evict the least-recently-used key."""
    cache = BoundedIndexCache(max_entries=2)
    loads = []

    def load(key):
        loads.append(key)
        return f"val-{key}"

    assert cache.get_or_load("a", lambda: load("a")) == "val-a"
    assert cache.get_or_load("b", lambda: load("b")) == "val-b"
    assert loads == ["a", "b"]

    # Touch "a" so "b" becomes the LRU entry.
    assert cache.get_or_load("a", lambda: load("a")) == "val-a"
    assert loads == ["a", "b"]

    # Inserting "c" evicts "b", keeping "a" and "c".
    assert cache.get_or_load("c", lambda: load("c")) == "val-c"
    assert cache.get_or_load("a", lambda: load("a")) == "val-a"
    assert loads == ["a", "b", "c"]

    # "b" was evicted and must be reloaded.
    assert cache.get_or_load("b", lambda: load("b")) == "val-b"
    assert loads == ["a", "b", "c", "b"]


def test_bounded_index_cache_concurrent_single_flight(monkeypatch):
    """Concurrent requests for the same key invoke the loader exactly once."""
    cache = BoundedIndexCache(max_entries=4)
    entered = threading.Event()
    waiter_joined = threading.Event()
    release = threading.Event()
    calls = 0

    def loader():
        nonlocal calls
        calls += 1
        entered.set()
        assert release.wait(timeout=5.0)
        return "shared-index"

    results = {}

    def run_owner():
        results["owner"] = cache.get_or_load("k", loader)

    def run_waiter():
        results["waiter"] = cache.get_or_load("k", loader)

    t1 = threading.Thread(target=run_owner)
    t1.start()
    assert entered.wait(timeout=5.0)

    # Intercept the in-flight Future.result so we deterministically know t2 joined it.
    pending = cache._loading["k"]
    orig_result = pending.result

    def traced_result(*args, **kwargs):
        waiter_joined.set()
        return orig_result(*args, **kwargs)

    monkeypatch.setattr(pending, "result", traced_result)

    t2 = threading.Thread(target=run_waiter)
    t2.start()
    assert waiter_joined.wait(timeout=5.0)

    release.set()
    t1.join(timeout=5.0)
    t2.join(timeout=5.0)

    assert calls == 1
    assert results == {"owner": "shared-index", "waiter": "shared-index"}


def test_bounded_index_cache_exception_not_cached():
    """Failed loads are not cached, allowing subsequent calls to retry and succeed."""
    cache = BoundedIndexCache(max_entries=2)
    attempts = 0

    def flaky_loader():
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("transient read error")
        return "recovered"

    with pytest.raises(RuntimeError, match="transient read error"):
        cache.get_or_load("k", flaky_loader)

    assert cache.get_or_load("k", flaky_loader) == "recovered"
    assert cache.get_or_load("k", flaky_loader) == "recovered"
    assert attempts == 2


def test_bounded_index_cache_pinning_and_unpinning():
    """Pinned entries survive capacity eviction; unpinning allows them to be evicted."""
    cache = BoundedIndexCache(max_entries=2)
    loads = []

    def load(key):
        loads.append(key)
        return f"val-{key}"

    cache.get_or_load("a", lambda: load("a"))
    cache.get_or_load("b", lambda: load("b"))
    cache.set_pinned(["a"])

    # Even though "a" is LRU, pinning forces "b" to be evicted instead.
    cache.get_or_load("c", lambda: load("c"))
    assert loads == ["a", "b", "c"]
    assert "a" in cache._entries and "c" in cache._entries and "b" not in cache._entries

    # Unpinning "a" allows it to be evicted on the next insertion.
    cache.set_pinned([])
    cache.get_or_load("d", lambda: load("d"))
    assert "a" not in cache._entries
    assert cache.get_or_load("a", lambda: load("a")) == "val-a"
    assert loads == ["a", "b", "c", "d", "a"]

    with pytest.raises(ValueError, match="exceed index cache capacity"):
        cache.set_pinned(["a", "b", "c"])


def test_bounded_index_cache_clear_generation_invalidation():
    """An in-flight load started before clear() does not populate stale data afterward."""
    cache = BoundedIndexCache(max_entries=4)
    entered = threading.Event()
    release = threading.Event()
    holder = {}

    def stale_loader():
        entered.set()
        assert release.wait(timeout=5.0)
        return "stale"

    t = threading.Thread(
        target=lambda: holder.__setitem__("val", cache.get_or_load("k", stale_loader))
    )
    t.start()
    assert entered.wait(timeout=5.0)

    cache.clear()
    release.set()
    t.join(timeout=5.0)

    assert holder["val"] == "stale"
    assert cache.get_or_load("k", lambda: "fresh") == "fresh"


# ---------------------------------------------------------------------------
# 2. v3_options (runtime_options / _RunOptions)
# ---------------------------------------------------------------------------


def test_v3_options_routing_across_state_config_and_args(monkeypatch):
    """_RunOptions routes reads and writes cleanly across TrainState, config sections, and args."""
    args = SimpleNamespace(
        iteration=999,
        consumed_train_samples=999,
        train_iters=999,
        logits_save_corpus_samples=12,
        logits_save_inputs=True,
    )

    # Uninitialized run config falls back directly to the legacy args namespace.
    monkeypatch.setattr(global_vars, "is_run_config_initialized", lambda: False)
    assert runtime_options(args) is args

    state = TrainState(iteration=7, consumed_train_samples=56, consumed_valid_samples=8)
    transformer_cfg = SimpleNamespace(num_layers=4, linear_cp_layout="zigzag")
    dataloader_cfg = SimpleNamespace(dataloader_type="single")
    dataset_cfg = SimpleNamespace(split="100,0,0")
    cfg = SimpleNamespace(
        model=SimpleNamespace(seq_length=256, transformer=transformer_cfg),
        tokenizer=SimpleNamespace(padded_vocab_size=512),
        train=SimpleNamespace(train_iters=100, global_batch_size=8),
        validation=SimpleNamespace(eval_iters=5),
        checkpoint=SimpleNamespace(save="/ckpt"),
        rng=SimpleNamespace(seed=42),
        data=SimpleNamespace(dataloader=dataloader_cfg, dataset=dataset_cfg),
    )

    monkeypatch.setattr(global_vars, "is_run_config_initialized", lambda: True)
    monkeypatch.setattr(global_vars, "get_run_config", lambda: cfg)
    monkeypatch.setattr(global_vars, "get_train_state", lambda: state)

    opts = runtime_options(args)
    assert isinstance(opts, _RunOptions)
    # Passing an existing _RunOptions returns it without double-wrapping.
    assert runtime_options(opts) is opts

    # Reads prefer TrainState and run config over stale legacy args values.
    assert opts.iteration == 7
    assert opts.consumed_train_samples == 56
    assert opts.consumed_valid_samples == 8
    assert opts.seq_length == 256
    assert opts.padded_vocab_size == 512
    assert opts.train_iters == 100
    assert opts.eval_iters == 5
    assert opts.save == "/ckpt"
    assert opts.seed == 42
    assert opts.num_layers == 4
    assert opts.transformer_config is transformer_cfg
    assert opts.dataloader_type == "single"
    assert opts.split == "100,0,0"
    assert opts.logits_save_corpus_samples == 12

    # Writes mutate the owning object, never leaking into the wrong owner.
    opts.consumed_train_samples = 64
    opts.train_iters = 200
    opts.seq_length = 512
    opts.logits_save_corpus_samples = 24
    assert state.consumed_train_samples == 64
    assert args.consumed_train_samples == 999
    assert cfg.train.train_iters == 200
    assert args.train_iters == 999
    assert cfg.model.seq_length == 512
    assert args.logits_save_corpus_samples == 24

    # Accessing TrainState counters when TrainState is None raises RuntimeError.
    no_state_opts = _RunOptions(args, cfg, None)
    with pytest.raises(RuntimeError, match="requires TrainState"):
        _ = no_state_opts.iteration


# ---------------------------------------------------------------------------
# 3. v3_datasets (build_validation_datasets / _ValidationConfig)
# ---------------------------------------------------------------------------


def test_build_validation_datasets_skips_when_eval_disabled_and_errors_without_data(monkeypatch):
    """Returns (None, None, None) when eval_iters==0 and errors if eval enabled without data."""
    dataset = SimpleNamespace(mock=False, blend=None, blend_per_split=None)
    data_cfg = SimpleNamespace(
        dataset=dataset,
        builder_inputs=lambda: (None, dataset, None),
    )
    cfg = SimpleNamespace(
        validation=SimpleNamespace(eval_iters=0, full_validation=False),
        data=data_cfg,
    )
    monkeypatch.setattr(global_vars, "get_run_config", lambda: cfg)

    assert build_validation_datasets([10, 4, 2], vp_stage=None, built_on_rank=lambda: True) == (
        None,
        None,
        None,
    )

    cfg.validation.eval_iters = 5
    with pytest.raises(ValueError, match="explicit validation dataset or --mock-data"):
        build_validation_datasets([10, 4, 2], vp_stage=None, built_on_rank=lambda: True)


def test_build_validation_datasets_suppresses_train_split_with_validation_config(monkeypatch):
    """Wraps dataset in _ValidationConfig and passes zero train samples to build_gpt_datasets."""
    source_dataset = SimpleNamespace(
        mock=False,
        blend=None,
        blend_per_split=(["train.bin"], ["valid.bin"], ["test.bin"]),
        split_matrix=[(0.0, 0.8), (0.8, 0.9), (0.9, 1.0)],
        sequence_length=128,
    )
    data_cfg = SimpleNamespace(
        dataset=source_dataset,
        builder_inputs=lambda: (None, source_dataset, None),
    )
    cfg = SimpleNamespace(
        validation=SimpleNamespace(eval_iters=3, full_validation=False),
        data=data_cfg,
    )
    monkeypatch.setattr(global_vars, "get_run_config", lambda: cfg)

    captured = {}

    def fake_build_gpt_datasets(sample_counts, vp_stage, *, data_config, built_on_rank):
        captured["sample_counts"] = sample_counts
        captured["vp_stage"] = vp_stage
        captured["data_config"] = data_config
        captured["built_on_rank"] = built_on_rank
        return None, "valid_ds", "test_ds"

    monkeypatch.setattr(dataset_providers, "build_gpt_datasets", fake_build_gpt_datasets)

    def built_fn():
        return True

    result = build_validation_datasets(
        [100, 20, 10], vp_stage=1, built_on_rank=built_fn, hybrid=True
    )

    assert result == (None, "valid_ds", "test_ds")
    assert captured["sample_counts"] == [0, 20, 10]
    assert captured["vp_stage"] == 1
    assert captured["built_on_rank"] is built_fn
    assert v3_runtime._HYBRID_LAYOUT is True

    wrapped = captured["data_config"].dataset
    assert isinstance(wrapped, _ValidationConfig)
    assert wrapped.split_matrix == [None, (0.8, 0.9), (0.9, 1.0)]
    assert wrapped.blend_per_split == [None, ["valid.bin"], ["test.bin"]]
    assert wrapped.sequence_length == 128
    # Original config remains untouched.
    assert cfg.data.dataset is source_dataset
    assert source_dataset.split_matrix[0] == (0.0, 0.8)


# ---------------------------------------------------------------------------
# 4a. PairedLogitsSaver.finish() deadlock prevention, tracker guard & close()
# ---------------------------------------------------------------------------


def test_paired_logits_saver_finish_runs_finalize_collective_on_write_error(tmp_path, monkeypatch):
    """When _write_batched_tar raises in finish(), finalize() and gather_object still execute."""
    shutdown_calls = 0

    class _FakeManager:
        def shutdown(self):
            nonlocal shutdown_calls
            shutdown_calls += 1

    saver = _make_saver(
        tmp_path,
        pending_writes={(0, 8): {"start": 0, "end": 8, "batch": None}},
        manager=_FakeManager(),
    )
    args = SimpleNamespace(
        consumed_train_samples=8,
        global_batch_size=8,
        micro_batch_size=4,
        freeze_all_layers=True,
        save=str(tmp_path),
    )
    monkeypatch.setattr(v3_saver, "get_args", lambda: args)

    def failing_write(*_args, **_kwargs):
        raise OSError("simulated upload failure")

    monkeypatch.setattr(saver, "_write_batched_tar", failing_write)

    collective_calls = []
    sentinel_group = object()
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_rank", lambda *a, **kw: 0)
    monkeypatch.setattr(dist, "get_world_size", lambda *a, **kw: 1)
    monkeypatch.setattr(dist, "get_process_group_ranks", lambda g: [0])
    monkeypatch.setattr(
        mpu, "get_tensor_and_data_parallel_group", lambda with_context_parallel=True: sentinel_group
    )

    def fake_gather(obj, object_gather_list=None, dst=0, group=None):
        collective_calls.append(("gather_object", group))
        if object_gather_list is not None:
            object_gather_list[0] = obj

    def fake_broadcast(object_list, src=0, group=None):
        collective_calls.append(("broadcast_object_list", group))

    monkeypatch.setattr(dist, "gather_object", fake_gather)
    monkeypatch.setattr(dist, "broadcast_object_list", fake_broadcast)

    with pytest.raises(RuntimeError, match="Offline KD v3 upload failed") as exc_info:
        saver.finish()

    assert isinstance(exc_info.value.__cause__, OSError)
    assert ("gather_object", sentinel_group) in collective_calls
    assert ("broadcast_object_list", sentinel_group) in collective_calls
    assert saver._failure_event.is_set()
    assert not (tmp_path / TRACKER).exists()
    assert shutdown_calls == 1


def test_paired_logits_saver_finish_does_not_overwrite_tracker_without_pending_writes(
    tmp_path, monkeypatch
):
    """finish() with no pending writes (task is None) leaves TRACKER untouched."""
    tracker = tmp_path / TRACKER
    tracker.write_text("5")

    saver = _make_saver(tmp_path, pending_writes={})
    args = SimpleNamespace(
        consumed_train_samples=80,
        global_batch_size=8,
        micro_batch_size=4,
        freeze_all_layers=True,
        save=str(tmp_path),
    )
    monkeypatch.setattr(v3_saver, "get_args", lambda: args)
    monkeypatch.setattr(dist, "is_initialized", lambda: False)

    saver.finish()
    assert tracker.read_text() == "5"


def test_paired_logits_saver_close_is_idempotent_and_shuts_down_manager(tmp_path):
    """close() shuts down _result_manager once and can be called repeatedly safely."""
    shutdown_calls = 0

    class _FakeManager:
        def shutdown(self):
            nonlocal shutdown_calls
            shutdown_calls += 1

    saver = _make_saver(tmp_path, manager=_FakeManager())
    saver._results = {"k": "v"}

    saver.close()
    saver.close()

    assert shutdown_calls == 1
    assert saver._result_manager is None
    assert saver._results is None


# ---------------------------------------------------------------------------
# 4b. corpus_runtime.build_corpus_dump_datasets() & agree_corpus_epoch()
# ---------------------------------------------------------------------------


def test_build_corpus_dump_datasets_non_building_rank_returns_none_tuple(monkeypatch):
    """Non-building pipeline stages (provider returns None) return (None, None, None) cleanly."""
    monkeypatch.setattr(global_vars, "is_run_config_initialized", lambda: False)
    args = SimpleNamespace(global_batch_size=8)

    result = corpus_runtime.build_corpus_dump_datasets(args, lambda _counts: (None, None, None))
    assert result == (None, None, None)


def test_agree_corpus_epoch_zero_raises_and_positive_syncs_raw_args(monkeypatch):
    """agree_corpus_epoch raises on <=0 count and syncs both options and raw args.train_iters."""
    raw_args = SimpleNamespace(
        train_iters=999999,
        logits_save_corpus_samples=0,
        logits_save_corpus_source="wiki",
    )
    cfg = SimpleNamespace(
        model=SimpleNamespace(seq_length=128, transformer=SimpleNamespace()),
        tokenizer=SimpleNamespace(padded_vocab_size=256),
        train=SimpleNamespace(train_iters=999999, global_batch_size=8),
        validation=SimpleNamespace(),
        checkpoint=SimpleNamespace(),
        rng=SimpleNamespace(),
        data=SimpleNamespace(dataloader=SimpleNamespace(), dataset=None),
    )
    monkeypatch.setattr(global_vars, "is_run_config_initialized", lambda: True)
    monkeypatch.setattr(global_vars, "get_run_config", lambda: cfg)
    monkeypatch.setattr(global_vars, "get_train_state", lambda: TrainState())
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_rank", lambda *a, **kw: 0)

    reduced = {"value": 0}

    def fake_all_reduce(tensor, op=None):
        tensor.fill_(reduced["value"])

    monkeypatch.setattr(dist, "all_reduce", fake_all_reduce)

    with pytest.raises(ValueError, match="no samples"):
        corpus_runtime.agree_corpus_epoch(raw_args)

    reduced["value"] = 20
    corpus_runtime.agree_corpus_epoch(raw_args)
    assert cfg.train.train_iters == 3
    assert raw_args.train_iters == 3
    assert raw_args.logits_save_corpus_samples == 20


# ---------------------------------------------------------------------------
# 4c. checkpointing.check_checkpoint_args() & save_checkpoint()
# ---------------------------------------------------------------------------


def _minimal_ckpt_cfg(seq_length: int = 128, async_save: bool = False, save_dir: str = "/ckpt"):
    return SimpleNamespace(
        checkpoint=SimpleNamespace(
            save=save_dir,
            ckpt_format="torch_dist",
            verify_integrity=False,
            async_save=async_save,
            save_optim=False,
            non_persistent_ckpt_type=None,
            ckpt_assume_constant_structure=False,
            async_ckpt_use_cpu_shm=False,
            dist_ckpt_workers=1,
            fully_parallel_save=False,
            ckpt_load_validate_sharding_integrity=False,
            save_retain_interval=None,
            save_tokenizer_assets=False,
        ),
        model=SimpleNamespace(
            seq_length=seq_length,
            transformer=SimpleNamespace(
                num_layers=2,
                hidden_size=64,
                num_attention_heads=4,
                gdp_num_householder=3,
                wide_residual=None,
            ),
        ),
        tokenizer=SimpleNamespace(vocab_file=None),
        rng=SimpleNamespace(data_parallel_random_init=False),
        train=SimpleNamespace(freeze_all_layers=False),
        logger=SimpleNamespace(log_progress=False),
    )


def test_check_checkpoint_args_missing_shuffle_defaults_none_and_rejects_load_inputs_switch(
    monkeypatch,
):
    """Missing logits_load_shuffle_shards defaults to None; toggling logits_load_inputs fails."""
    cfg = _minimal_ckpt_cfg(seq_length=128)
    monkeypatch.setattr(checkpointing, "get_run_config", lambda: cfg)
    monkeypatch.setattr(checkpointing, "get_checkpoint_version", lambda: 3.0)

    # Checkpoint lacks logits_load_shuffle_shards completely.
    ckpt_args = SimpleNamespace(
        num_layers=2,
        hidden_size=64,
        num_attention_heads=4,
        seq_length=128,
        logits_load_inputs=True,
    )
    args = SimpleNamespace(
        logits_load_inputs=True,
        logits_load_shuffle_shards=None,
        add_position_embedding=True,
    )
    monkeypatch.setattr(checkpointing, "get_args", lambda: args)
    checkpointing.check_checkpoint_args(ckpt_args)

    # Switching logits_load_inputs from True (checkpoint) to False (current args) must raise.
    args.logits_load_inputs = False
    with pytest.raises(AssertionError, match="logits_load_inputs"):
        checkpointing.check_checkpoint_args(ckpt_args)


def test_save_checkpoint_non_last_pp_stage_moves_finalize_fns_to_async_logits_request(
    tmp_path, monkeypatch
):
    """On non-last PP stages (logits_saver is None), finalize_fns move onto async_logits_request."""

    class _FakeAsyncRequest:
        def __init__(self, async_fn, async_fn_args, finalize_fns):
            self.async_fn = async_fn
            self.async_fn_args = async_fn_args
            self.finalize_fns = list(finalize_fns)

        def add_finalize_fn(self, fn):
            self.finalize_fns.append(fn)

    try:
        from nvidia_resiliency_ext.checkpointing.async_ckpt.core import AsyncRequest
    except ImportError:
        AsyncRequest = _FakeAsyncRequest
        fake_core = ModuleType("nvidia_resiliency_ext.checkpointing.async_ckpt.core")
        fake_core.AsyncRequest = AsyncRequest
        for mod_name in (
            "nvidia_resiliency_ext",
            "nvidia_resiliency_ext.checkpointing",
            "nvidia_resiliency_ext.checkpointing.async_ckpt",
        ):
            monkeypatch.setitem(sys.modules, mod_name, ModuleType(mod_name))
        monkeypatch.setitem(
            sys.modules, "nvidia_resiliency_ext.checkpointing.async_ckpt.core", fake_core
        )

    cfg = _minimal_ckpt_cfg(async_save=True, save_dir=str(tmp_path))
    args = SimpleNamespace(logits_save_inputs=True, dataloader_save=None)
    monkeypatch.setattr(checkpointing, "get_run_config", lambda: cfg)
    monkeypatch.setattr(checkpointing, "get_args", lambda: args)
    monkeypatch.setattr(checkpointing, "get_train_state", lambda: None)
    monkeypatch.setattr(checkpointing, "is_empty_async_queue", lambda: True)
    monkeypatch.setattr(checkpointing, "on_save_checkpoint_start", lambda *_a, **_kw: None)
    monkeypatch.setattr(checkpointing, "on_save_checkpoint_success", lambda *_a, **_kw: None)
    monkeypatch.setattr(checkpointing.ft_integration, "on_checkpointing_start", lambda: None)
    monkeypatch.setattr(
        checkpointing.ft_integration, "on_checkpointing_end", lambda **_kw: None
    )
    monkeypatch.setattr(checkpointing, "unwrap_model", lambda m: m)
    monkeypatch.setattr(checkpointing, "get_rng_state", lambda *_a, **_kw: {})
    monkeypatch.setattr(
        checkpointing,
        "get_rerun_state_machine",
        lambda: SimpleNamespace(state_dict=lambda **_kw: {}),
    )
    monkeypatch.setattr(checkpointing, "_build_sharded_state_dict_metadata", lambda **_kw: {})
    monkeypatch.setattr(checkpointing, "generate_state_dict", lambda *_a, **_kw: {})
    monkeypatch.setattr(checkpointing, "validate_glu_checkpoint_backend", lambda *_a, **_kw: None)
    monkeypatch.setattr(checkpointing, "prepare_glu_checkpoint_for_save", lambda sd, _cfg: sd)
    monkeypatch.setattr(checkpointing, "maybe_save_dataloader_state", lambda *_a, **_kw: None)
    monkeypatch.setattr(checkpointing, "has_nvidia_modelopt", False)
    monkeypatch.setattr(dist, "is_initialized", lambda: False)
    monkeypatch.setattr(mpu, "get_tensor_model_parallel_group", lambda: None)
    monkeypatch.setattr(mpu, "get_pipeline_model_parallel_group", lambda: None)
    monkeypatch.setattr(mpu, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(mpu, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(mpu, "get_pipeline_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(mpu, "get_pipeline_model_parallel_world_size", lambda: 2)
    monkeypatch.setattr(mpu, "get_gtp_weight_remat_rank", lambda: 0)
    monkeypatch.setattr(mpu, "get_gtp_weight_remat_world_size", lambda: 1)

    # Simulate non-last PP stage: no active logits saver.
    monkeypatch.setattr(logits_saver, "_ACTIVE_LOGITS_SAVER", None)

    def initial_cb():
        return None

    save_req = AsyncRequest(async_fn=None, async_fn_args=(), finalize_fns=[initial_cb])
    monkeypatch.setattr(checkpointing.dist_checkpointing, "save", lambda *_a, **_kw: save_req)

    scheduled = []
    monkeypatch.setattr(checkpointing, "schedule_async_save", lambda req: scheduled.append(req))

    checkpointing.save_checkpoint(
        iteration=1,
        model=[object()],
        optimizer=None,
        opt_param_scheduler=None,
        num_floating_point_operations_so_far=0,
        checkpointing_context={"save_strategy": object()},
    )

    assert len(scheduled) == 2
    async_save_req, async_logits_req = scheduled
    assert async_save_req is save_req
    assert async_save_req.finalize_fns == []
    assert async_logits_req.async_fn is None
    assert async_logits_req.async_fn_args == ()
    # initial_cb + iter_finalize_fn + onelogger_finalize_fn moved to the logits request.
    assert initial_cb in async_logits_req.finalize_fns
    assert len(async_logits_req.finalize_fns) >= 3


# ---------------------------------------------------------------------------
# 4d. v3_runtime VPP (vp_stage), eval-batch guard, native config & reset_runtime()
# ---------------------------------------------------------------------------


def test_v3_runtime_build_replay_loader_vpp_stages(tmp_path, monkeypatch):
    """build_replay_loader decodes targets only on last vp_stage and returns None on middle."""
    monkeypatch.setattr(global_vars, "is_run_config_initialized", lambda: False)
    monkeypatch.setattr(mpu, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(mpu, "get_context_parallel_rank", lambda: 0)
    monkeypatch.setattr(mpu, "get_data_parallel_rank", lambda: 0)
    monkeypatch.setattr(mpu, "get_data_parallel_world_size", lambda: 1)
    monkeypatch.setattr(
        mpu,
        "is_pipeline_first_stage",
        lambda ignore_virtual=True, vp_stage=None: vp_stage == 0,
    )
    monkeypatch.setattr(
        mpu,
        "is_pipeline_last_stage",
        lambda ignore_virtual=True, vp_stage=None: vp_stage == 2,
    )
    monkeypatch.setattr(v3_runtime, "tokenizer_vocab_size", lambda: 32)
    monkeypatch.setattr(
        v3_runtime,
        "_PLAN",
        {
            "metadata": _minimal_replay_metadata(gbs=4),
            "groups": [],
            "passes": 1,
            "readers": [],
        },
    )

    args = SimpleNamespace(
        sft=False,
        dataloader_inter_document_masking=False,
        context_parallel_size=1,
        tensor_model_parallel_size=1,
        sequence_parallel=False,
        logits_load_decode_threads=1,
        logits_load_msc_prefetch_depth=1,
        logits_load_directory=str(tmp_path),
        logits_load_shuffle_shards=None,
        micro_batch_size=2,
        seq_length=16,
        rampup_batch_size=None,
    )

    first_loader = v3_runtime.build_replay_loader(args, consumed=0, vp_stage=0)
    middle_loader = v3_runtime.build_replay_loader(args, consumed=0, vp_stage=1)
    last_loader = v3_runtime.build_replay_loader(args, consumed=0, vp_stage=2)

    assert middle_loader is None
    assert first_loader is not None
    assert last_loader is not None
    assert v3_runtime._ITERATORS[0].reader.targets is False
    assert v3_runtime._ITERATORS[1].reader.targets is True


def test_v3_runtime_stage_targets_non_last_vpp_does_not_clobber_staged(monkeypatch):
    """stage_targets(vp_stage=0) on a non-last virtual stage leaves _STAGED_TARGETS intact."""
    monkeypatch.setattr(
        mpu,
        "is_pipeline_last_stage",
        lambda ignore_virtual=True, vp_stage=None: vp_stage == 1,
    )
    monkeypatch.setattr(v3_runtime, "broadcast_targets", lambda pending, vp_stage=None: pending)

    sentinel = {"values": torch.zeros(1), "sample_ids": [0]}
    v3_runtime._PENDING_TARGETS = sentinel
    v3_runtime.stage_targets(vp_stage=1)
    assert v3_runtime._STAGED_TARGETS is sentinel
    assert v3_runtime._PENDING_TARGETS is None

    # Non-last virtual stage must not overwrite _STAGED_TARGETS or touch _PENDING_TARGETS.
    other = {"values": torch.ones(1), "sample_ids": [1]}
    v3_runtime._PENDING_TARGETS = other
    v3_runtime.stage_targets(vp_stage=0)
    assert v3_runtime._STAGED_TARGETS is sentinel
    assert v3_runtime._PENDING_TARGETS is other


def test_v3_runtime_on_tp0_batch_guards_eval_batches(monkeypatch):
    """on_tp0_batch captures only inside begin_attempt()/commit_attempt(), skipping eval batches."""
    captured = []

    class _FakeSaver:
        def begin_attempt(self):
            pass

        def commit_attempt(self):
            pass

        def capture(self, batch, *, hybrid=False):
            captured.append((batch, hybrid))

    monkeypatch.setattr(logits_saver, "_ACTIVE_LOGITS_SAVER", _FakeSaver())
    monkeypatch.setattr(
        v3_options,
        "get_args",
        lambda: SimpleNamespace(logits_save_inputs=True, logits_load_inputs=False),
    )
    monkeypatch.setattr(mpu, "is_pipeline_last_stage", lambda *a, **kw: True)

    # Outside attempt (e.g. eval batch): must not capture.
    v3_runtime.on_tp0_batch({"tokens": [1]})
    assert captured == []

    # Inside active attempt: must capture.
    v3_runtime.begin_attempt()
    v3_runtime.on_tp0_batch({"tokens": [2]}, hybrid=True)
    assert captured == [({"tokens": [2]}, True)]

    # After commit_attempt: must not capture subsequent eval batches.
    v3_runtime.commit_attempt()
    v3_runtime.on_tp0_batch({"tokens": [3]})
    assert captured == [({"tokens": [2]}, True)]


def test_v3_runtime_native_config_helpers_with_args_none(monkeypatch):
    """is_v3_saving/loading/corpus_dump recognize cfg.offline_distillation even when args=None."""
    save_cfg = SimpleNamespace(
        offline_distillation=OfflineDistillationConfig(
            teacher_save=LogitsSaveConfig(directory="/d", inputs=True)
        )
    )
    corpus_cfg = SimpleNamespace(
        offline_distillation=OfflineDistillationConfig(
            teacher_save=LogitsSaveConfig(directory="/d", corpus_source="wiki")
        )
    )
    load_cfg = SimpleNamespace(
        offline_distillation=OfflineDistillationConfig(
            student_load=LogitsLoadConfig(directory="/d", inputs=True)
        )
    )
    blend_cfg = SimpleNamespace(
        offline_distillation=OfflineDistillationConfig(
            student_load=LogitsLoadConfig(directory="/d", corpus_blend="/b.json")
        )
    )
    v2_save_cfg = SimpleNamespace(
        offline_distillation=OfflineDistillationConfig(
            teacher_save=LogitsSaveConfig(directory="/d", inputs=False)
        )
    )

    assert v3_runtime.is_v3_saving(None, cfg=save_cfg) is True
    assert v3_runtime.is_v3_loading(None, cfg=save_cfg) is False
    assert v3_runtime.is_v3_corpus_dump(None, cfg=save_cfg) is False

    assert v3_runtime.is_v3_saving(None, cfg=corpus_cfg) is True
    assert v3_runtime.is_v3_corpus_dump(None, cfg=corpus_cfg) is True
    assert v3_runtime.is_v3_loading(None, cfg=corpus_cfg) is False

    assert v3_runtime.is_v3_loading(None, cfg=load_cfg) is True
    assert v3_runtime.is_v3_saving(None, cfg=load_cfg) is False
    assert v3_runtime.is_v3_loading(None, cfg=blend_cfg) is True

    assert v3_runtime.is_v3_saving(None, cfg=v2_save_cfg) is False

    # Also resolves via global run config when both args and cfg are omitted.
    monkeypatch.setattr(global_vars, "is_run_config_initialized", lambda: True)
    monkeypatch.setattr(global_vars, "get_run_config", lambda: corpus_cfg)
    assert v3_runtime.is_v3_saving(None) is True
    assert v3_runtime.is_v3_corpus_dump(None) is True
    assert v3_runtime.is_v3_loading(None) is False


def test_v3_runtime_reset_runtime_closes_active_saver():
    """reset_runtime() invokes saver.close() on the active saver and clears it."""
    closed = []

    class _FakeSaver:
        def close(self):
            closed.append(True)

    logits_saver._ACTIVE_LOGITS_SAVER = _FakeSaver()
    v3_runtime.reset_runtime()

    assert closed == [True]
    assert logits_saver._ACTIVE_LOGITS_SAVER is None


# ---------------------------------------------------------------------------
# 4e. v3_storage.Storage
# ---------------------------------------------------------------------------


def test_storage_root_normalization_and_relative_list_paths(tmp_path, monkeypatch):
    """Storage normalizes trailing/double slashes and ./ prefix, preserving relative dirs."""
    cache_dir = tmp_path / "cache"
    g1 = cache_dir / "replay-000000000000-000000000001"
    g2 = cache_dir / "replay-000000000001-000000000002"
    g1.mkdir(parents=True)
    g2.mkdir(parents=True)
    (g1 / "index.json").write_text("{}")
    (g2 / "index.json").write_text("{}")

    expected = [
        "replay-000000000000-000000000001/index.json",
        "replay-000000000001-000000000002/index.json",
    ]
    # Trailing slashes and redundant double slashes.
    assert Storage(f"{cache_dir}///").list("replay-*/index.json") == expected
    assert Storage(str(cache_dir).replace("/", "//")).list("replay-*/index.json") == expected

    # Relative ./ prefix.
    monkeypatch.chdir(tmp_path)
    assert Storage("./cache/").list("replay-*/index.json") == expected

    # Remote msc:// root normalization and relative listing.
    from megatron.core.msc_utils import MultiStorageClientFeature

    fake_backend = SimpleNamespace(
        glob=lambda _pat: [
            "msc://bucket/a//b/replay-000000000000-000000000001/index.json",
            "msc://bucket/a/b/replay-000000000001-000000000002/index.json",
        ]
    )
    monkeypatch.setattr(MultiStorageClientFeature, "import_package", lambda: fake_backend)
    remote = Storage("msc://bucket//a///b///")
    assert remote.root == "msc://bucket/a/b"
    assert remote.list("replay-*/index.json") == expected


def test_storage_remote_list_rejects_path_outside_root(monkeypatch):
    """Remote list() raises ValueError when backend returns a path outside root prefix."""
    from megatron.core.msc_utils import MultiStorageClientFeature

    fake_backend = SimpleNamespace(
        glob=lambda _pat: ["msc://other-bucket/replay-000000000000-000000000001/index.json"]
    )
    monkeypatch.setattr(MultiStorageClientFeature, "import_package", lambda: fake_backend)

    remote = Storage("msc://bucket/prefix")
    with pytest.raises(ValueError, match="does not match storage root"):
        remote.list("replay-*/index.json")


def test_storage_local_write_cleans_up_tmp_file_on_failure(tmp_path, monkeypatch):
    """Local write() removes its staged .tmp file when writing or renaming fails."""
    storage = Storage(str(tmp_path))

    def fail_replace(_src, _dst):
        raise OSError("simulated rename failure")

    monkeypatch.setattr(os, "replace", fail_replace)

    with pytest.raises(OSError, match="simulated rename failure"):
        storage.write("sub/object.bin", b"payload")

    sub_dir = tmp_path / "sub"
    assert list(sub_dir.glob("*.tmp")) == []
    assert not (sub_dir / "object.bin").exists()


# ---------------------------------------------------------------------------
# 4f. format/blend.py
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("raw_weight", ["true", "NaN", "Infinity"])
def test_blend_load_config_rejects_bool_nan_inf_weights(tmp_path, raw_weight):
    """load_config() rejects boolean, NaN, and Inf source weights."""
    cfg_path = tmp_path / "blend.json"
    cfg_path.write_text(f'{{"corpus": "/data/corpus", "sources": {{"a": {raw_weight}}}}}')

    with pytest.raises(ValueError, match="positive numbers"):
        blend.load_config(str(cfg_path))


def test_blend_plan_handles_zero_target_source_without_divide_by_zero(tmp_path):
    """A source whose tiny weight rounds to 0 samples plans cleanly with no error or warning."""
    _write_corpus_source(str(tmp_path), "a_major", num_samples=4)
    _write_corpus_source(str(tmp_path), "z_tiny", num_samples=4)

    config = {
        "corpus": str(tmp_path),
        "sources": {"a_major": 1.0, "z_tiny": 1e-12},
        "seed": 7,
        "lanes": 2,
    }
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        manifest = blend.plan(config, budget=4)

    by_name = {s["name"]: s for s in manifest["sources"]}
    assert by_name["z_tiny"]["samples"] == 0
    assert by_name["z_tiny"]["supervised"] == 0.0
    assert by_name["z_tiny"]["passes"] == 0
    assert by_name["z_tiny"]["share"] == 0.0
    assert by_name["a_major"]["samples"] == 4
    assert by_name["a_major"]["share"] == 1.0
    assert manifest["lanes"] * manifest["lane_samples"] == 4


# ---------------------------------------------------------------------------
# 4g. v3_replay.ReplayReader
# ---------------------------------------------------------------------------


def test_replay_reader_concurrent_extend_and_samples_thread_safe(tmp_path, monkeypatch):
    """Concurrent extend() and samples() never hit IndexError or torn ends/group_starts state."""
    gbs = 4
    reader = ReplayReader(
        Storage(str(tmp_path)),
        _minimal_replay_metadata(gbs=gbs),
        groups=[(0, gbs)],
        targets=False,
        decode_threads=1,
        prefetch_depth=1,
    )
    try:
        # In-memory block stub returning valid 4-row inputs so samples() & slice_sample() run.
        block_inputs = {
            "sample_offsets": torch.arange(0, (gbs + 1) * 2, 2, dtype=torch.int64),
            "tokens": torch.arange(gbs * 2, dtype=torch.int64),
            "labels": torch.arange(gbs * 2, dtype=torch.int64),
            "position_ids": torch.tensor([0, 1] * gbs, dtype=torch.int64),
            "loss_mask": torch.ones(gbs * 2, dtype=torch.float32),
            "segment_offsets": torch.arange(0, gbs + 1, dtype=torch.int64),
            "segment_lengths": torch.full((gbs,), 2, dtype=torch.int64),
        }

        class _FakeLane:
            def block(self, _key):
                return block_inputs, None

        monkeypatch.setattr(
            reader,
            "_group",
            lambda _span: {"parts": [{"first_rows": [0]}], "writer_mbs": 2},
        )
        monkeypatch.setattr(reader, "_lane", lambda _w, _g, _b: _FakeLane())

        num_groups = 200
        start_barrier = threading.Barrier(2)
        errors = []
        writer_done = threading.Event()

        def writer():
            try:
                start_barrier.wait(timeout=5.0)
                for idx in range(1, num_groups):
                    reader.extend([(idx * gbs, (idx + 1) * gbs)])
            except BaseException as exc:
                errors.append(exc)
            finally:
                writer_done.set()

        def consumer():
            try:
                start_barrier.wait(timeout=5.0)
                while True:
                    avail = reader.total_samples
                    pos = avail - 1
                    got = reader.samples([pos], avail)
                    assert len(got) == 1
                    assert got[0]["sample_id"] == pos
                    if writer_done.is_set() and (avail == num_groups * gbs or errors):
                        break
            except BaseException as exc:
                errors.append(exc)

        t_writer = threading.Thread(target=writer)
        t_reader = threading.Thread(target=consumer)
        t_writer.start()
        t_reader.start()
        t_writer.join(timeout=10.0)
        t_reader.join(timeout=10.0)

        assert not errors, f"Concurrent extend/samples failed: {errors}"
        assert reader.total_samples == num_groups * gbs
    finally:
        reader.close()
