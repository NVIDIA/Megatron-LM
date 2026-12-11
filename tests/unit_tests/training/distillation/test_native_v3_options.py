# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Exercise V3's native configuration view without a registered CLI namespace."""

from dataclasses import asdict
from types import SimpleNamespace

import pytest

import megatron.training as training
from megatron.core.datasets.gpt_dataset import GPTDatasetConfig
from megatron.training import global_vars
from megatron.training.config import (
    DataConfig,
    DataloaderConfig,
    LogitsLoadConfig,
    LogitsSaveConfig,
    OfflineDistillationConfig,
)
from megatron.training.distillation import v3_options, v3_runtime
from megatron.training.state import TrainState


@pytest.fixture
def native_options(monkeypatch):
    """Use real data/KD dataclasses and the actual args-free option resolution."""
    cfg = SimpleNamespace(
        model=SimpleNamespace(
            seq_length=1024, transformer=SimpleNamespace(max_seq_length_per_sample=64)
        ),
        tokenizer=SimpleNamespace(padded_vocab_size=128),
        train=SimpleNamespace(global_batch_size=8),
        validation=SimpleNamespace(eval_iters=0),
        checkpoint=SimpleNamespace(save="/progress"),
        rng=SimpleNamespace(seed=1234),
        data=DataConfig(
            dataset=GPTDatasetConfig(
                sequence_length=32,
                random_seed=1234,
                reset_position_ids=False,
                reset_attention_mask=False,
                eod_mask_loss=False,
            ),
            dataloader=DataloaderConfig(),
        ),
        offline_distillation=None,
    )
    state = TrainState()
    monkeypatch.setattr(training, "get_args", lambda: None)
    monkeypatch.setattr(global_vars, "is_run_config_initialized", lambda: True)
    monkeypatch.setattr(global_vars, "get_run_config", lambda: cfg)
    monkeypatch.setattr(global_vars, "get_train_state", lambda: state)
    monkeypatch.setattr(v3_runtime, "_PLAN", None)
    return cfg, state


def test_native_flags_read_the_live_kd_config_without_registering_args(native_options):
    cfg, _ = native_options
    load = LogitsLoadConfig(directory="/cache", shuffle_shards=0, decode_threads=2)
    cfg.offline_distillation = OfflineDistillationConfig(student_load=load)
    options = v3_options.get_args()
    assert options.native and training.get_args() is None
    assert options.logits_load_inputs and not options.logits_save_inputs
    assert options.logits_load_directory == "/cache"
    assert options.logits_load_shuffle_shards == 0
    assert options.logits_load_decode_threads == 2
    load.directory, load.decode_threads = "/replacement", 3
    assert options.logits_load_directory == "/replacement"
    assert options.logits_load_decode_threads == 3
    load.corpus_blend = "/blend.json"
    assert options.logits_load_inputs and options.logits_load_corpus_blend == "/blend.json"
    # A legacy format reads its targets beside the ordinary dataset.
    load.format, load.corpus_blend = 2, None
    assert options.logits_load_format == 2 and not options.logits_load_inputs


def test_native_corpus_paths_are_derived_once_without_rewriting_the_recipe(native_options):
    cfg, _ = native_options
    save = LogitsSaveConfig(directory="/dump", corpus_source="web")
    cfg.offline_distillation = OfflineDistillationConfig(teacher_save=save)
    before = asdict(save)
    native = v3_options.get_args()
    for _ in range(2):
        assert native.logits_save_inputs and not native.logits_load_inputs
        assert native.logits_save_corpus_root == "/dump"
        assert native.logits_save_directory == "/dump/web"
    assert asdict(save) == before
    # CLI validation has already joined the path before constructing the run config.
    save.directory = "/dump/web"
    legacy = v3_options.runtime_options(
        SimpleNamespace(logits_save_directory="/dump/web", logits_save_corpus_root="/dump")
    )
    assert not legacy.native
    assert legacy.logits_save_directory == "/dump/web"
    assert legacy.logits_save_corpus_root == "/dump"


def test_shared_memory_budget_routes_from_native_recipe(native_options):
    cfg, _ = native_options
    save = LogitsSaveConfig(directory="/dump", shared_memory_gb=3.5)
    cfg.offline_distillation = OfflineDistillationConfig(teacher_save=save)
    options = v3_options.get_args()
    assert options.logits_save_shared_memory_gb == 3.5
    save.shared_memory_gb = 6.0
    assert options.logits_save_shared_memory_gb == 6.0


@pytest.mark.parametrize("budget", [0.0, -1.0, float("inf"), float("nan")])
def test_shared_memory_budget_rejects_invalid_limits(budget):
    with pytest.raises(ValueError, match="shared_memory_gb"):
        LogitsSaveConfig(directory="/dump", shared_memory_gb=budget).validate()


def test_native_cursor_and_plan_identity_belong_to_train_state(native_options):
    cfg, state = native_options
    cfg.offline_distillation = OfflineDistillationConfig(
        student_load=LogitsLoadConfig(directory="/cache")
    )
    options = v3_options.get_args()
    options.consumed_train_samples = 80
    options.logits_load_replay_end = 128
    options.logits_load_corpus_manifest_hash = "plan identity"
    options.logits_save_corpus_samples = 1000
    assert state.consumed_train_samples == 80
    assert state.offline_kd_replay_end == 128
    assert state.offline_kd_corpus_manifest_hash == "plan identity"
    assert state.offline_kd_corpus_samples == 1000
    state.offline_kd_replay_end = 256
    assert options.logits_load_replay_end == 256
    assert not hasattr(cfg.offline_distillation.student_load, "logits_load_replay_end")
    assert training.get_args() is None


@pytest.mark.parametrize(
    "mode,packed,explicit_mask",
    [
        ("causal", False, False),
        ("causal_eod_reset", False, True),
        ("isolated_segments", True, False),
    ],
)
def test_native_replay_uses_execution_width_and_saved_attention(
    native_options, monkeypatch, mode, packed, explicit_mask
):
    cfg, _ = native_options
    cfg.offline_distillation = OfflineDistillationConfig(
        student_load=LogitsLoadConfig(directory="/cache")
    )
    options = v3_options.get_args()
    assert options.seq_length == 64  # Dataset width is 32; positional capacity is 1024.
    with pytest.raises(RuntimeError, match="Initialize V3 replay"):
        _ = options.sft
    monkeypatch.setattr(v3_runtime, "_PLAN", {"metadata": {"contract": {"attention_mode": mode}}})
    assert options.sft is packed
    assert options.reset_attention_mask is explicit_mask
    assert options.dataloader_inter_document_masking is False
    assert v3_runtime.replay_batch_options() == {
        "seq_length": 64,
        "has_cu_seqlens": packed,
        "create_attention_mask_in_dataloader": explicit_mask,
        "use_per_sequence_balancing": False,
    }


def test_native_teacher_width_comes_from_its_data(native_options):
    cfg, _ = native_options
    cfg.offline_distillation = OfflineDistillationConfig(
        teacher_save=LogitsSaveConfig(directory="/cache")
    )
    assert v3_options.get_args().seq_length == 32


def test_replay_layout_state_is_cleared_for_an_in_process_restart(native_options, monkeypatch):
    cfg, state = native_options
    cfg.offline_distillation = OfflineDistillationConfig(
        student_load=LogitsLoadConfig(directory="/cache")
    )
    closed = []
    monkeypatch.setattr(
        v3_runtime, "_PLAN", {"readers": [SimpleNamespace(close=lambda: closed.append("reader"))]}
    )
    monkeypatch.setattr(
        v3_runtime, "_ITERATORS", [SimpleNamespace(close=lambda: closed.append("iterator"))]
    )
    monkeypatch.setattr(v3_runtime, "_PENDING_TARGETS", {"pending": True})
    monkeypatch.setattr(v3_runtime, "_STAGED_TARGETS", {"staged": True})
    monkeypatch.setattr(v3_runtime, "_HYBRID_LAYOUT", False)
    state.offline_kd_replay_end = 128
    v3_runtime.use_hybrid_layout()
    assert v3_runtime._HYBRID_LAYOUT
    v3_runtime.reset_runtime()
    assert closed == ["iterator", "reader"]
    assert v3_runtime._PLAN is None and not v3_runtime._HYBRID_LAYOUT
    assert v3_runtime._ITERATORS == []
    assert v3_runtime._PENDING_TARGETS is None and v3_runtime._STAGED_TARGETS is None
    # Restart cleanup releases IO state; checkpoint restoration owns the pinned schedule.
    assert state.offline_kd_replay_end == 128
    with pytest.raises(RuntimeError, match="Initialize V3 replay"):
        v3_runtime.replay_batch_options()
