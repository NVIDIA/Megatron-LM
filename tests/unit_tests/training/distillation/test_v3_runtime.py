# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Unit tests for offline KD v3 runtime validation, checkpoint checks, broadcast, and dump ranges."""

import types

import pytest
import torch
import torch.distributed as dist

import megatron.core.parallel_state as mpu
import megatron.training.checkpointing as checkpointing
from megatron.training.distillation import runtime as v3_runtime
from megatron.training.distillation import saver as logits_saver
from megatron.training.distillation import storage as v3_storage
from megatron.training.distillation.format import contract as codec
from tests.unit_tests.training.distillation.v3_test_helpers import (
    Storage,
    dump_args,
    flush_path,
    part_path,
    runtime_environment_context,
    teacher_cache,
    teacher_saver,
    write_cache,
)


@pytest.fixture
def runtime_environment(monkeypatch):
    with runtime_environment_context(monkeypatch) as args:
        yield args


def test_dump_layout_binding_obeys_explicit_virtual_stage_and_tp_owner(monkeypatch):
    monkeypatch.setattr(
        mpu, "is_pipeline_last_stage", lambda **kw: kw["vp_stage"] == 2 and not kw["ignore_virtual"]
    )
    owner = [0]
    monkeypatch.setattr(mpu, "get_tensor_model_parallel_rank", lambda: owner[0])
    calls = []
    saver = types.SimpleNamespace(
        bind_producer_layout=lambda batch, **kwargs: calls.append((batch, kwargs))
    )
    monkeypatch.setattr(logits_saver, "get_logits_saver", lambda: saver)
    batch, groups = object(), object()
    v3_runtime.bind_dump_layout(batch, pg_collection=groups, vp_stage=0)
    owner[0] = 1
    v3_runtime.bind_dump_layout(batch, pg_collection=groups, vp_stage=2)
    assert not calls
    owner[0] = 0
    v3_runtime.bind_dump_layout(batch, pg_collection=groups, vp_stage=2)
    assert calls == [(batch, {"pg_collection": groups})]


@pytest.mark.parametrize(
    "mode,change,message",
    [
        # Dump option validation
        ("dump", {"iterations_to_skip": [5]}, "iterations-to-skip"),
        ("dump", {"allow_ambiguous_pad_tokens": True}, "ambiguous-pad"),
        ("dump", {"save_interval": None}, "save-interval"),
        ("dump", {"exit_interval": 3}, "exit-interval to be a multiple"),
        ("dump", {"override_ckpt_iteration": 3}, "override-ckpt-iteration to be a multiple"),
        ("dump", {"hidden_dropout": 0.1}, "deterministically; disable --hidden-dropout"),
        ("dump", {"attention_dropout": 0.1}, "--attention-dropout"),
        ("dump", {"moe_input_jitter_eps": 0.01}, "--moe-input-jitter-eps"),
        ("dump", {"moe_expert_capacity_factor": 1.0}, "--moe-expert-capacity-factor"),
        ("dump", {"moe_token_dropping": True}, "--moe-token-dropping"),
        ("dump", {"dynamic_context_parallel": True}, "dynamic CP"),
        # Replay & cross-mode validation
        ("replay", {"logits_load_ignore_errors": True}, "ignore-errors"),
        ("none", {"logits_load_shuffle_shards": 0}, "requires a V3 cache"),
        ("none", {"logits_load_shuffle_shards": 7}, "requires a V3 cache"),
    ],
)
def test_validate_options_rejects_unsafe_options(runtime_environment, mode, change, message):
    args = runtime_environment
    if mode == "dump":
        dump_args(args)
        args.exit_interval = 4
        args.override_ckpt_iteration = 4
        v3_runtime.validate_options(args)
    elif mode == "replay":
        args.logits_load_directory = "/test/dump"
        v3_runtime.validate_options(args)
    else:
        args.logits_load_inputs = False
    for key, value in change.items():
        setattr(args, key, value)
    with pytest.raises(ValueError, match=message):
        v3_runtime.validate_options(args)


def test_mtp_students_and_mtp_or_full_recompute_teachers_are_accepted(runtime_environment):
    args = runtime_environment
    args.logits_load_directory, args.mtp_num_layers = "/test/dump", 1
    v3_runtime.validate_options(args)
    dump_args(args)
    args.logits_load_directory = None
    args.exit_interval = args.override_ckpt_iteration = 4
    args.mtp_num_layers, args.recompute_granularity = 1, "full"
    v3_runtime.validate_options(args)


def test_mixed_cp_layouts_are_accepted(runtime_environment):
    """Targets follow the linear (boundary) layout, so layouts may differ under CP."""
    args = runtime_environment
    dump_args(args)
    args.exit_interval = args.override_ckpt_iteration = 4
    args.context_parallel_size = 2
    args.linear_cp_layout, args.attention_cp_layout = "zigzag", "contiguous"
    v3_runtime.validate_options(args)


def test_unfrozen_teacher_may_use_dropout(runtime_environment):
    # An unfrozen teacher's dump is a record of its training run, dropout included.
    args = runtime_environment
    dump_args(args)
    args.freeze_all_layers = False
    args.hidden_dropout = args.attention_dropout = 0.1
    v3_runtime.validate_options(args)


@pytest.mark.parametrize(
    "fp8,fp4,expected",
    [
        (None, None, "bf16"),
        ("e4m3", None, "bf16+fp8:e4m3/delayed"),
        (None, "e2m1", "bf16+fp4:e2m1/nvfp4"),
    ],
)
def test_teacher_identity_and_precision_are_recorded(
    tmp_path, runtime_environment, fp8, fp4, expected
):
    args = runtime_environment
    args.fp8, args.fp8_recipe, args.fp4, args.fp4_recipe = fp8, "delayed", fp4, "nvfp4"
    args.load = str(tmp_path)
    (tmp_path / "latest_checkpointed_iteration.txt").write_text("2000\n")
    metadata = v3_runtime._dump_settings(teacher_saver(tmp_path))
    assert metadata["provenance"]["teacher_precision"] == expected
    assert metadata["recorded"]["teacher"] == f"{tmp_path}@2000"
    assert metadata["recorded"]["train_samples"] == args.train_iters * args.global_batch_size


@pytest.mark.parametrize("create_attention_mask", [False, True])
def test_teacher_and_student_use_effective_attention_mode(
    tmp_path, runtime_environment, create_attention_mask
):
    args = runtime_environment
    args.reset_attention_mask = True
    args.create_attention_mask_in_dataloader = create_attention_mask
    metadata = v3_runtime._dump_settings(teacher_saver(tmp_path))
    metadata["contract"]["first_iteration"] = 0
    expected = "causal_eod_reset" if create_attention_mask else "causal"
    contract = metadata["contract"]
    assert contract["attention_mode"] == expected
    assert contract["prefix_stable"] is True
    assert set(contract) == {*codec.REQUIRED_KEYS, *codec.REPLAY_KEYS}
    assert set(metadata["recorded"]) == set(codec.RECORDED_KEYS)
    assert metadata["provenance"]["producer"] == "megatron"
    v3_runtime._check_student_compatibility(args, metadata)
    args.create_attention_mask_in_dataloader = not create_attention_mask
    with pytest.raises(ValueError, match="attention_mode"):
        v3_runtime._check_student_compatibility(args, metadata)


@pytest.mark.parametrize(
    "start,exit_interval,expected",
    [
        (0, None, (0, 128)),
        (4, 4, (4, 8)),
        (6, 4, (6, 8)),
        (124, 8, (124, 128)),
        (4, None, (4, 128)),
    ],
)
def test_dump_range_starts_at_the_restored_iteration(
    runtime_environment, start, exit_interval, expected
):
    args = runtime_environment
    args.consumed_train_samples = start * args.global_batch_size  # Override, else tracker.
    args.exit_interval = exit_interval
    assert v3_runtime.dump_range(args) == expected


def test_discard_range_only_touches_its_own_range(tmp_path):
    storage, _ = write_cache(tmp_path, iterations=6)
    (tmp_path / flush_path(2, 4)).unlink()  # An interrupted flush: parts but no index.
    staged = part_path(0, 2, 4) + ".0123456789abcdef0123456789abcdef.tmp"
    (tmp_path / staged).write_bytes(b"x")
    kind = v3_storage.REPLAY
    objects = v3_storage.flush_objects(storage, kind)
    assert v3_storage.object_spans(objects, kind) == [(0, 2), (2, 4), (4, 6)]
    assert v3_storage.published_spans(objects, kind) == [(0, 2), (4, 6)]
    removed = []
    remove = storage.remove
    storage.remove = lambda name: removed.append(name) or remove(name)
    assert v3_storage.discard_range(storage, kind, objects, 2, 4) == [(2, 4)]
    assert sorted(removed) == sorted([part_path(0, 2, 4), staged, part_path(1, 2, 4)])
    assert not (tmp_path / v3_storage.flush_dir(kind, 2, 4)).exists()
    # Another job's range (iterations 4-6) and an earlier one are untouched.
    assert v3_storage.flush_objects(storage, kind) == sorted(
        [path for path in objects if not path.startswith(v3_storage.flush_dir(kind, 2, 4))]
    )
    # Indexes go first, so an interrupted cleanup leaves only unpublished parts.
    removed.clear()
    objects = v3_storage.flush_objects(storage, kind)
    assert v3_storage.discard_range(storage, kind, objects, 0, 6) == [(0, 2), (4, 6)]
    assert [path.endswith("/" + v3_storage.INDEX) for path in removed] == [True] * 2 + [False] * 4
    assert not list(tmp_path.iterdir())


def test_teacher_rewrites_its_range_like_a_checkpoint_resume(tmp_path, runtime_environment, capsys):
    args = runtime_environment
    dump_args(args)
    args.logits_save_directory = str(tmp_path)
    args.exit_interval = 4
    saver = teacher_saver(tmp_path)
    metadata = v3_runtime.initialize_dump_metadata(saver)  # Empty cache.
    assert metadata["contract"]["first_iteration"] == 0
    assert metadata["contract"]["global_batch_size"] == 8
    teacher_cache(tmp_path, args, iterations=8)  # Flushes of iterations 0-2, ..., 6-8.
    (tmp_path / flush_path(6, 8)).unlink()  # An interrupted flush.
    storage = Storage(str(tmp_path))

    def spans():
        return v3_storage.object_spans(
            v3_storage.flush_objects(storage, v3_storage.REPLAY), v3_storage.REPLAY
        )

    # Restart at iteration 4 (to iteration 8): everything written there is rewritten,
    # including complete flushes, while earlier ranges are kept.
    args.consumed_train_samples = 4 * 8
    v3_runtime.initialize_dump_metadata(saver)
    assert "replacing 2 existing flushes (iterations 4-8)" in capsys.readouterr().out
    assert not (tmp_path / v3_storage.flush_dir(v3_storage.REPLAY, 4, 6)).exists()
    assert not (tmp_path / v3_storage.flush_dir(v3_storage.REPLAY, 6, 8)).exists()
    assert spans() == [(0, 2), (2, 4)]
    # Another job's range (from iteration 8 on) is never touched.
    teacher_cache(tmp_path, args, start=8, iterations=10)
    v3_runtime.initialize_dump_metadata(saver)
    assert spans() == [(0, 2), (2, 4), (8, 10)]
    # A start inside a published flush would leave half of it stale.
    args.consumed_train_samples = 3 * 8
    with pytest.raises(RuntimeError, match="only partly rewritten"):
        v3_runtime.initialize_dump_metadata(saver)
    # Writer layout belongs to each group and may change for a later job.
    args.consumed_train_samples = 4 * 8
    args.micro_batch_size = 1
    v3_runtime.initialize_dump_metadata(saver)
    args.consumed_train_samples, args.exit_interval = 0, None
    v3_runtime.initialize_dump_metadata(saver)
    assert spans() == []


def test_unfrozen_teacher_recovers_first_iteration(tmp_path, runtime_environment):
    args = runtime_environment
    dump_args(args)
    args.logits_save_directory = str(tmp_path)
    args.freeze_all_layers = False
    args.consumed_train_samples = 16
    saver = teacher_saver(tmp_path)
    assert v3_runtime.initialize_dump_metadata(saver)["contract"]["first_iteration"] == 2
    teacher_cache(tmp_path, args, first_iteration=2, start=2, iterations=4)
    args.load = "resumed-training-checkpoint"
    args.consumed_train_samples = 32
    metadata = v3_runtime.initialize_dump_metadata(saver)
    assert metadata["contract"]["first_iteration"] == 2
    assert metadata["recorded"]["teacher"] == "resumed-training-checkpoint"


@pytest.mark.parametrize(
    "option", ["logits_load_inputs", "logits_load_shuffle_shards", "seq_length"]
)
def test_standard_checkpoint_arg_checks_reject_replay_option_changes(
    runtime_environment, monkeypatch, option
):
    args = runtime_environment
    args.num_layers, args.hidden_size, args.num_attention_heads = 2, 8, 2
    args.add_position_embedding = True
    args.phase_transition_iterations = None
    section = types.SimpleNamespace
    config = section(
        checkpoint=section(ckpt_format="torch_dist"),
        model=section(
            seq_length=args.seq_length,
            transformer=section(
                num_layers=args.num_layers,
                hidden_size=args.hidden_size,
                num_attention_heads=args.num_attention_heads,
                gdp_num_householder=3,
                wide_residual=None,
            ),
        ),
        tokenizer=section(vocab_file=None),
        rng=section(data_parallel_random_init=False),
    )
    monkeypatch.setattr(checkpointing, "get_args", lambda: args)
    monkeypatch.setattr(checkpointing, "get_run_config", lambda: config)
    monkeypatch.setattr(checkpointing, "get_checkpoint_version", lambda: 3.0)
    saved = types.SimpleNamespace(**vars(args))
    checkpointing.check_checkpoint_args(saved)
    value = getattr(saved, option)
    setattr(saved, option, not value if isinstance(value, bool) else value + 1)
    with pytest.raises(AssertionError, match=option):
        checkpointing.check_checkpoint_args(saved)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_tp_target_broadcast_preserves_shape_dtype_and_virtual_stage(
    runtime_environment, monkeypatch, dtype
):
    stage = [False]
    monkeypatch.setattr(
        mpu,
        "is_pipeline_last_stage",
        lambda **kw: stage[0] and kw["vp_stage"] == 2 and not kw["ignore_virtual"],
    )
    group = object()
    monkeypatch.setattr(mpu, "get_tensor_model_parallel_group", lambda: group)
    monkeypatch.setattr(mpu, "get_tensor_model_parallel_src_rank", lambda: 7)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: "cpu")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    pinned = []

    def pin(tensor):
        pinned.append(tensor)
        return tensor

    monkeypatch.setattr(torch.Tensor, "pin_memory", pin)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    header, tensors = [], []
    receive = [False]

    def broadcast_object(result, src, group):
        assert src == 7
        if receive[0]:
            result[:] = header
        else:
            header[:] = result

    def broadcast(tensor, src, group):
        assert src == 7
        if receive[0]:
            tensor.copy_(tensors.pop(0))
        else:
            tensors.append(tensor.clone())

    monkeypatch.setattr(dist, "broadcast_object_list", broadcast_object)
    monkeypatch.setattr(dist, "broadcast", broadcast)
    source = {
        "values": torch.randn(4, 2, 3).to(dtype),
        "indices": torch.arange(24).reshape(4, 2, 3),
        "tail": -torch.rand(4, 2),
        "sample_ids": [2, 3],
    }
    assert v3_runtime.broadcast_targets(source, vp_stage=2) is None
    assert not header and not tensors
    stage[0] = True
    sent = v3_runtime.broadcast_targets(source, vp_stage=2)
    receive[0] = True
    received = v3_runtime.broadcast_targets(None, vp_stage=2)
    assert torch.equal(sent["values"], received["values"])
    assert received["values"].dtype == dtype
    assert torch.equal(sent["indices"], received["indices"])
    assert received["indices"].dtype == torch.int64
    assert torch.equal(sent["tail"], received["tail"])
    assert received["tail"].dtype == torch.float32
    assert received["sample_ids"] == [2, 3]
    assert len(pinned) == 3


def test_on_tp0_batch_forwards_capture_and_attempt_lifecycle(runtime_environment, monkeypatch):
    args = runtime_environment
    dump_args(args)
    events = []
    fake_saver = types.SimpleNamespace(
        begin_attempt=lambda: events.append("begin"),
        commit_attempt=lambda: events.append("commit"),
        capture=lambda batch, hybrid=False: events.append(("capture", batch, hybrid)),
    )
    monkeypatch.setattr(logits_saver, "_ACTIVE_LOGITS_SAVER", fake_saver)
    batch = {"tokens": torch.zeros(1, 8, dtype=torch.long)}
    v3_runtime.begin_attempt()
    v3_runtime.on_tp0_batch(batch, hybrid=True)
    v3_runtime.commit_attempt()
    assert events == ["begin", ("capture", batch, True), "commit"]
