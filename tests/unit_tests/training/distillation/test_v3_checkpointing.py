# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""V3 checkpoint identity and runtime schedule state work without CLI arguments."""

from types import SimpleNamespace

import pytest

from megatron.training import checkpointing
from megatron.training.config import LogitsLoadConfig, OfflineDistillationConfig
from megatron.training.state import TrainState


def test_replay_plan_round_trips_with_tensor_only_train_state():
    original = TrainState(
        iteration=7,
        offline_kd_replay_end=128,
        offline_kd_corpus_manifest_hash="0123456789abcdef" * 4,
        offline_kd_corpus_samples=999,
    )
    restored = TrainState()
    restored.load_state_dict(original.state_dict())
    assert restored.iteration == 7
    assert restored.offline_kd_replay_end == 128
    assert restored.offline_kd_corpus_manifest_hash == original.offline_kd_corpus_manifest_hash
    assert restored.offline_kd_corpus_samples == 0
    assert "offline_kd_corpus_samples" not in original.state_dict()


@pytest.mark.parametrize("legacy", [False, True])
def test_train_state_without_a_replay_plan_clears_previous_values(legacy):
    saved = TrainState().state_dict()
    if legacy:
        del saved["offline_kd_replay_end"], saved["offline_kd_corpus_manifest_hash"]
    restored = TrainState(offline_kd_replay_end=128, offline_kd_corpus_manifest_hash="stale")
    restored.load_state_dict(saved)
    assert restored.offline_kd_replay_end is None
    assert restored.offline_kd_corpus_manifest_hash is None


@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize("reset", [False, True])
def test_restore_replay_plan_supports_native_legacy_and_finetune(legacy, reset):
    current = TrainState(offline_kd_replay_end=1, offline_kd_corpus_manifest_hash="previous")
    saved_state = (
        TrainState()
        if legacy
        else TrainState(offline_kd_replay_end=128, offline_kd_corpus_manifest_hash="saved")
    )
    saved_args = SimpleNamespace(
        logits_load_replay_end=128 if legacy else 999,
        logits_load_corpus_manifest_hash="saved" if legacy else "stale args",
    )
    checkpointing._restore_offline_kd_plan(current, saved_state, saved_args, reset=reset)
    assert current.offline_kd_replay_end == (None if reset else 128)
    assert current.offline_kd_corpus_manifest_hash == (None if reset else "saved")


@pytest.mark.parametrize("legacy", [False, True])
def test_native_replay_checks_schedule_but_accepts_replacement_directories(monkeypatch, legacy):
    transformer = SimpleNamespace(
        num_layers=2,
        hidden_size=8,
        num_attention_heads=2,
        gdp_num_householder=3,
        wide_residual=None,
        max_seq_length_per_sample=64,
    )
    load = LogitsLoadConfig(directory="/replacement", shuffle_shards=0)
    cfg = SimpleNamespace(
        model=SimpleNamespace(transformer=transformer, seq_length=128),
        checkpoint=SimpleNamespace(ckpt_format="torch_dist"),
        tokenizer=SimpleNamespace(vocab_file=None),
        rng=SimpleNamespace(data_parallel_random_init=False),
        offline_distillation=OfflineDistillationConfig(student_load=load),
    )
    saved_load = {"directory": "/original", "format": 3, "shuffle_shards": 0}
    saved_transformer = dict(vars(transformer))
    saved = {
        "model": {"seq_length": 128, "transformer": saved_transformer},
        "offline_distillation": {"student_load": saved_load},
    }
    saved_args = None
    if legacy:
        del saved["offline_distillation"]
        del saved_transformer["max_seq_length_per_sample"]
        saved_args = SimpleNamespace(
            logits_load_inputs=True, logits_load_shuffle_shards=0, seq_length=64
        )
    monkeypatch.setattr(checkpointing, "get_args", lambda: None)
    monkeypatch.setattr(checkpointing, "get_run_config", lambda: cfg)
    monkeypatch.setattr(checkpointing, "get_checkpoint_version", lambda: 3.0)
    checkpointing.check_checkpoint_args(saved_args, checkpoint_config=saved)
    load.shuffle_shards = 7
    with pytest.raises(AssertionError, match="logits_load_shuffle_shards"):
        checkpointing.check_checkpoint_args(saved_args, checkpoint_config=saved)
    load.shuffle_shards = 0
    cfg.model.transformer.max_seq_length_per_sample = 32
    with pytest.raises(AssertionError, match="max_seq_length_per_sample"):
        checkpointing.check_checkpoint_args(saved_args, checkpoint_config=saved)
    cfg.model.transformer.max_seq_length_per_sample = 64
    cfg.model.seq_length = 64
    with pytest.raises(AssertionError, match="seq_length"):
        checkpointing.check_checkpoint_args(saved_args, checkpoint_config=saved)
    checkpointing.check_checkpoint_args(
        saved_args, checkpoint_config=saved, check_training_state=False
    )


@pytest.mark.parametrize(
    "saved_load,should_pass",
    [
        ({"directory": "/orig", "format": 3, "shuffle_shards": 0}, True),
        ({"directory": "/orig", "inputs": True, "shuffle_shards": 0}, True),
        ({"corpus_blend": ["/orig"], "shuffle_shards": 0}, True),
        ({"directory": "/orig", "format": 2, "shuffle_shards": 0}, False),
        ({"directory": "/orig", "inputs": False, "shuffle_shards": 0}, False),
    ],
)
def test_check_checkpoint_args_accepts_pre_format_field_v3_checkpoints(
    monkeypatch, saved_load, should_pass
):
    transformer = SimpleNamespace(
        num_layers=2,
        hidden_size=8,
        num_attention_heads=2,
        gdp_num_householder=3,
        wide_residual=None,
        max_seq_length_per_sample=64,
    )
    cfg = SimpleNamespace(
        model=SimpleNamespace(transformer=transformer, seq_length=128),
        checkpoint=SimpleNamespace(ckpt_format="torch_dist"),
        tokenizer=SimpleNamespace(vocab_file=None),
        rng=SimpleNamespace(data_parallel_random_init=False),
        offline_distillation=OfflineDistillationConfig(
            student_load=LogitsLoadConfig(directory="/replacement", shuffle_shards=0)
        ),
    )
    saved = {
        "model": {"seq_length": 128, "transformer": dict(vars(transformer))},
        "offline_distillation": {"student_load": saved_load},
    }
    monkeypatch.setattr(checkpointing, "get_args", lambda: None)
    monkeypatch.setattr(checkpointing, "get_run_config", lambda: cfg)
    monkeypatch.setattr(checkpointing, "get_checkpoint_version", lambda: 3.0)
    if should_pass:
        checkpointing.check_checkpoint_args(None, checkpoint_config=saved)
    else:
        with pytest.raises(AssertionError, match="logits_load_inputs"):
            checkpointing.check_checkpoint_args(None, checkpoint_config=saved)
