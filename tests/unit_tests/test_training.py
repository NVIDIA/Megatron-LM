# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import importlib
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from unittest import mock
from unittest.mock import Mock, patch

import pytest
import torch

from megatron.core.process_groups_config import MultiModuleProcessGroupCollection
from megatron.core.tokenizers.utils.build_tokenizer import vocab_size_with_padding
from megatron.training import training
from megatron.training import training as training_module
from megatron.training.checkpointing import maybe_save_dataloader_state, save_grads
from megatron.training.config import (
    CheckpointConfig,
    StragglerDetectionConfig,
    TrainingConfig,
    ValidationConfig,
)
from megatron.training.global_vars import (
    _set_train_state,
    destroy_global_vars,
    get_train_state,
    set_args,
)
from megatron.training.models.deepseek_v4 import normalize_dsv4_hybrid_csa_compress_ratios
from megatron.training.state import TrainState
from megatron.training.training import (
    _add_model_freeze_pre_wrap_hook,
    _consume_embedding_min_norm_metrics,
    _freeze_all_model_chunks,
    _get_indexer_logging_layer_counts,
    _get_optimizer_param_scheduler_increment,
    _pop_samples_seen,
    _should_compute_params_norm,
    build_train_valid_test_data_iterators,
)
from tests.unit_tests.dist_checkpointing import TempNamedDir
from tests.unit_tests.test_utilities import Utils


@pytest.mark.parametrize(
    "overrides,phase,iteration,expected",
    [
        ({}, None, 0, (80, 48, 16)),
        ({"eval_global_batch_size": 4}, None, 0, (80, 24, 8)),
        ({"full_validation": True}, None, 0, (80, None, 16)),
        ({"skip_train": True}, None, 0, (80, 16, 16)),
        ({"start_eval_at_iter": 5}, None, 0, (80, 32, 16)),
        ({}, [5], 6, (40, 48, 16)),
    ],
)
def test_sample_counts_without_model_or_runtime(monkeypatch, overrides, phase, iteration, expected):
    train = TrainingConfig(
        train_iters=10, train_samples=80, global_batch_size=8, phase_transition_iterations=phase
    )
    validation = ValidationConfig(eval_iters=2, eval_interval=5, **overrides)
    for name in ("get_args", "get_run_config", "get_train_state"):
        monkeypatch.setattr(training, name, Mock(side_effect=AssertionError("runtime access")))
    assert (
        training.calculate_train_valid_test_num_samples(train, validation, iteration=iteration)
        == expected
    )
    assert train.train_iters == 10
    assert validation.eval_global_batch_size == overrides.get("eval_global_batch_size")


def mock_train_valid_test_datasets_provider(train_val_test_num_samples):
    return iter([1]), iter([2]), iter([3])


@pytest.mark.parametrize(
    "state,phases,expected_train",
    [
        (None, None, 80),
        (SimpleNamespace(iteration=0), None, 80),
        (SimpleNamespace(iteration=6), [5], 40),
    ],
)
def test_sample_counts_before_training_state(
    monkeypatch, run_config, state, phases, expected_train
):
    run_config.train.train_iters = 10
    run_config.train.train_samples = 80
    run_config.train.global_batch_size = 8
    run_config.train.phase_transition_iterations = phases
    run_config.validation.eval_iters = 2
    run_config.validation.eval_interval = 5
    monkeypatch.setattr(training, "get_args", Mock(side_effect=AssertionError("CLI args read")))
    monkeypatch.setattr(training, "get_train_state", lambda: state)
    assert training.get_train_valid_test_num_samples() == (expected_train, 48, 16)


@pytest.mark.parametrize("enabled", [None, False, True])
@pytest.mark.parametrize("iteration", [2, 3])
def test_straggler_reporting_uses_config_and_logger_cadence(
    monkeypatch, run_config, enabled, iteration
):
    # Deliberately no straggler args: the native config owns detector policy.
    monkeypatch.setattr(training, "get_args", lambda: SimpleNamespace(adlr_autoresume=False))
    detector = Mock()
    monkeypatch.setattr(training, "stimer", detector)
    run_config.straggler = (
        None if enabled is None else StragglerDetectionConfig(log_straggler=enabled)
    )
    run_config.logger.log_interval = 3
    flops = training.post_training_step_callbacks(None, None, None, iteration, None, 123.0)
    if enabled and iteration == 3:
        detector.report.assert_called_once_with(123.0, 3)
        assert flops == 0.0
    else:
        detector.report.assert_not_called()
        assert flops == 123.0


@pytest.mark.parametrize(
    "module_name",
    ["pretrain_gpt", "pretrain_hybrid", "megatron.elastification.pretrain_hybrid_flex", "train_rl"],
)
@pytest.mark.parametrize("nan_check,spiky_check", [(False, False), (True, False), (False, True)])
@pytest.mark.parametrize("loss_factor", [None, 3.0])
def test_entrypoint_loss_checks_read_rerun_config(
    monkeypatch, run_config, module_name, nan_check, spiky_check, loss_factor
):
    with patch("logging.basicConfig"):
        entrypoint = importlib.import_module(module_name)
    if module_name in ("pretrain_gpt", "pretrain_hybrid"):
        # GPT and Hybrid inject a configured callback; the shared module owns its checks.
        from megatron.training import losses as loss_owner
    else:
        loss_owner = entrypoint
        # Unmigrated application inputs only; there are no rerun fields in args.
        monkeypatch.setattr(
            entrypoint, "get_args", lambda: SimpleNamespace(logits_load_dir=None, loss_alpha=1)
        )
        if hasattr(entrypoint, "has_nvidia_modelopt"):
            monkeypatch.setattr(entrypoint, "has_nvidia_modelopt", False)
    machine = Mock()
    monkeypatch.setattr(loss_owner, "get_rerun_state_machine", lambda: machine)
    run_config.rerun_state_machine.check_for_nan_in_loss = nan_check
    run_config.rerun_state_machine.check_for_spiky_loss = spiky_check
    if loss_factor is not None:
        run_config.rerun_state_machine.spiky_loss_factor = loss_factor
    values = torch.ones(2, device="cuda")
    if module_name in ("pretrain_gpt", "pretrain_hybrid"):
        result = entrypoint.build_loss_func(run_config)(values, values)
        expected_nan_checks = 2
    elif module_name == "train_rl":
        result = entrypoint.loss_func(values, values, values, values, values, values, 1, values)
        expected_nan_checks = 1
    else:
        output = (values, (None, {})) if module_name.endswith("_flex") else values
        result = entrypoint.loss_func(values, output)
        expected_nan_checks = 2
    assert result[0].item() == 2
    assert machine.validate_result.call_count == expected_nan_checks * nan_check + spiky_check
    for call in machine.validate_result.call_args_list:
        assert call.kwargs["tolerance"] == 0
        assert call.kwargs["fatal"] == (call.kwargs["message"] != "Spiky loss")
        if call.kwargs["message"] == "Spiky loss":
            threshold = (
                0.2 if module_name == "train_rl" else (10.0 if loss_factor is None else loss_factor)
            )
            assert call.kwargs["rejection_func"].keywords["threshold"] == threshold


class _LenDataloader:
    """Fake dataloader with __len__ (required by the full_validation path)
    and __iter__ (consumed via cyclic_iter)."""

    def __init__(self, data):
        self._data = list(data)

    def __len__(self):
        return len(self._data)

    def __iter__(self):
        return iter(self._data)


def mock_multi_valid_full_datasets_provider(train_val_test_num_samples):
    return (iter([1]), [_LenDataloader([2, 2]), _LenDataloader([20, 20, 20])], iter([3]))


class _StatefulLoader:
    """Fake restorable external loader: yields its cursor, then advances it."""

    def __init__(self, cursor=0):
        self.cursor = cursor

    def __iter__(self):
        return self

    def __next__(self):
        self.cursor += 1
        return self.cursor

    def save_state(self):
        return {"cursor": self.cursor}

    def restore_state(self, state):
        self.cursor = state["cursor"]


def create_test_args():
    # Set dummy values for the args.
    args = SimpleNamespace()
    args.iteration = 0
    args.train_samples = 1
    args.train_iters = 1
    args.eval_interval = 1
    args.eval_iters = 1
    args.global_batch_size = 1
    args.consumed_train_samples = 1
    args.consumed_valid_samples = 1
    args.dataloader_type = "external"
    args.skip_train = False
    args.start_eval_at_iter = None
    args.full_validation = False
    args.multiple_validation_sets = False
    args.phase_transition_iterations = None

    return args


def test_freeze_hook_appended_to_model_config_without_kd():
    model_config = Mock(pre_wrap_hooks=[])
    _add_model_freeze_pre_wrap_hook(
        model_config, freeze_all_layers=True, freeze_base_model_for_mtp=False
    )
    assert model_config.pre_wrap_hooks == [_freeze_all_model_chunks]


def test_indexer_logging_counts_only_active_legacy_ratios():
    """Unused ratio-tail entries must not dilute the reported indexer loss."""
    args = SimpleNamespace(
        num_layers=2,
        mtp_num_layers=1,
        mtp_use_repeated_layer=False,
        hybrid_layer_pattern=None,
        csa_compress_ratios=[4, 0, 4, 4],
        csa_dense_mode=False,
    )

    model_config = SimpleNamespace(transformer=args, hybrid_layer_pattern=args.hybrid_layer_pattern)
    assert _get_indexer_logging_layer_counts(model_config) == (3, 2)


def test_no_optimizer_does_not_require_training_wrapper_config(monkeypatch):
    monkeypatch.setattr(training, "get_run_config", lambda: SimpleNamespace())
    assert not training.should_disable_forward_pre_hook(SimpleNamespace(), None)


@pytest.mark.parametrize(
    "skip_train, rl_step, rl_skip_optimizer, wrapped",
    [
        (False, True, False, True),
        (True, True, False, False),
        (False, True, True, False),
        (False, False, True, True),  # The RL section is inert without the RL step.
    ],
)
@pytest.mark.parametrize("fsdp2", [False, True])
@pytest.mark.parametrize("megatron_fsdp", [False, True])
def test_native_builder_uses_dist_and_ddp_configs(
    monkeypatch, run_config, fsdp2, megatron_fsdp, skip_train, rl_step, rl_skip_optimizer, wrapped
):
    args = SimpleNamespace(
        skip_train=False,
        freeze_all_layers=False,
        freeze_base_model_for_mtp=False,
        use_torch_fsdp2=not fsdp2,
        use_megatron_fsdp=not megatron_fsdp,
    )
    run_config.ddp = (
        training.TorchFullyShardedDataParallelConfig(use_megatron_fsdp=megatron_fsdp)
        if fsdp2
        else training.DistributedDataParallelConfig(use_megatron_fsdp=megatron_fsdp)
    )
    # --skip-train, and under the RL step --rl-skip-optimizer, build neither the optimizer nor
    # its wrapper; --no-load-optim is checkpoint policy only.
    run_config.validation.skip_train = skip_train
    run_config.checkpoint.load_optim = False
    run_config.rl.perform_rl_step, run_config.rl.rl_rollout_only = rl_step, True
    run_config.rl.rl_skip_optimizer = rl_skip_optimizer
    builder = Mock()
    from megatron.training.models import GPTModelConfig

    run_config.model = GPTModelConfig(
        transformer=run_config.model.transformer, seq_length=16, vocab_size=128
    )
    monkeypatch.setattr(run_config.model, "get_builder_cls", lambda: Mock(return_value=builder))
    monkeypatch.setattr(training, "get_args", lambda: args)
    monkeypatch.setattr(training, "get_timers", Mock())
    monkeypatch.setattr(training, "get_one_logger", lambda: None)
    monkeypatch.setattr(training, "has_nvidia_modelopt", False)
    monkeypatch.setattr(training, "is_gtp_remat_active", lambda args: False)
    monkeypatch.setattr(training, "_add_model_freeze_pre_wrap_hook", Mock())
    monkeypatch.setattr("megatron.training.utils.start_memory_history_recording", Mock())
    # A passed training container must not be replaced by the global container.
    monkeypatch.setattr(training, "get_run_config", Mock(side_effect=AssertionError("global read")))

    class ReachedBuilder(Exception):
        pass

    builder.build_distributed_models.side_effect = ReachedBuilder
    with pytest.raises(ReachedBuilder):
        training.setup_model_and_optimizer(Mock(), cfg_container=run_config)
    kwargs = builder.build_distributed_models.call_args.kwargs
    assert kwargs["ddp_config"] is run_config.ddp
    assert kwargs["use_torch_fsdp2"] is fsdp2
    # Forward both flags unchanged, including the pair rejected by the builder.
    assert kwargs["use_megatron_fsdp"] is megatron_fsdp
    assert kwargs["wrap_with_ddp"] is wrapped


@pytest.mark.parametrize("optimizer", [None, "optimizer"])
@pytest.mark.parametrize("layer_wise", [False, True])
def test_should_disable_forward_pre_hook_needs_a_live_optimizer(optimizer, layer_wise, run_config):
    """The pre-hooks belong to the distributed optimizer's overlapped param-gather, so the loop
    toggles them only when an optimizer was built (not under --skip-train or
    --rl-rollout-only --rl-skip-optimizer)."""
    args = SimpleNamespace(use_megatron_fsdp=True)  # The registered config owns this flag.
    run_config.optimizer.use_distributed_optimizer = not layer_wise
    run_config.optimizer.use_layer_wise_distributed_optimizer = layer_wise
    run_config.optimizer.overlap_param_gather = True
    assert training.should_disable_forward_pre_hook(args, optimizer) is (optimizer is not None)
    run_config.optimizer.overlap_param_gather = False
    assert not training.should_disable_forward_pre_hook(args, optimizer)
    run_config.optimizer.overlap_param_gather = True
    run_config.ddp.use_megatron_fsdp = True
    args.use_megatron_fsdp = False
    assert not training.should_disable_forward_pre_hook(args, optimizer)


def test_indexer_logging_counts_hybrid_mtp_depths_and_dense_mode():
    """Hybrid MTP repeats each inner-pattern indexer once per unshared prediction depth."""
    args = SimpleNamespace(
        num_layers=2,
        mtp_num_layers=2,
        mtp_use_repeated_layer=False,
        hybrid_layer_pattern="DD/DDD/DDD",
        csa_compress_ratios=[4, 0, 4, 0, 4, 4],
        csa_dense_mode=False,
    )

    model_config = SimpleNamespace(transformer=args, hybrid_layer_pattern=args.hybrid_layer_pattern)
    assert _get_indexer_logging_layer_counts(model_config) == (5, 5)

    args.mtp_use_repeated_layer = True
    assert _get_indexer_logging_layer_counts(model_config) == (5, 3)

    args.csa_dense_mode = True
    assert _get_indexer_logging_layer_counts(model_config) == (5, 0)


def test_indexer_logging_uses_normalized_hybrid_layer_positions():
    """C layers in the main and repeated MTP patterns keep their positional denominator."""
    args = SimpleNamespace(
        experimental_attention_variant="dsv4_hybrid",
        num_layers=3,
        mtp_num_layers=2,
        mtp_use_repeated_layer=False,
        hybrid_layer_pattern="W-C/H-C/H-C",
        csa_compress_ratios=None,
        csa_dense_mode=False,
    )
    config_kwargs = {}

    normalize_dsv4_hybrid_csa_compress_ratios(args, config_kwargs, args.hybrid_layer_pattern)

    expected_ratios = [0, 0, 4, 128, 0, 4, 128, 0, 4]
    assert args.csa_compress_ratios == expected_ratios
    assert config_kwargs["csa_compress_ratios"] == expected_ratios
    model_config = SimpleNamespace(transformer=args, hybrid_layer_pattern=args.hybrid_layer_pattern)
    assert _get_indexer_logging_layer_counts(model_config) == (6, 3)


class TestTraining:
    @pytest.fixture(autouse=True)
    def training_config(self, run_config):
        run_config.train = TrainingConfig(train_samples=1, train_iters=1, global_batch_size=1)
        run_config.validation = ValidationConfig(
            eval_interval=1, eval_iters=1, eval_global_batch_size=1
        )
        # These providers return iterators, so use the external loader.
        run_config.data.dataloader.dataloader_type = "external"

    def setup_method(self, method):
        Utils.initialize_model_parallel(1, 1)
        args = create_test_args()
        set_args(args)
        _set_train_state()

    @pytest.mark.parametrize("ckpt_format", ["torch", "torch_dist"])
    @pytest.mark.parametrize("verify_integrity", [False, True])
    def test_checkpoint_conversion_preserves_supported_integrity_settings(
        self, monkeypatch, run_config, ckpt_format, verify_integrity
    ):
        """Verify the source before clearing integrity checks for unsupported outputs."""
        run_config.validation.skip_train = True
        run_config.checkpoint = CheckpointConfig(
            load="source-checkpoints",
            ckpt_format="torch_dist",
            ckpt_convert_format=ckpt_format,
            ckpt_convert_save="converted-checkpoints",
            verify_integrity=verify_integrity,
        )
        # The namespace carries no checkpoint settings: the section owns them.
        args = SimpleNamespace(logits_save_dir=None, logits_load_dir=None, moe_use_upcycling=False)

        def load_checkpoint(ctx):
            # The source checkpoint is loaded under the run's own policy.
            assert not hasattr(ctx, "checkpoint")
            return 123, 456

        def save_checkpoint(*unused_args, **kwargs):
            # The target format and directory are passed to this save only.
            assert "checkpoint" not in kwargs
            assert kwargs["ckpt_format"] == ckpt_format
            assert kwargs["save"] == str(Path("converted-checkpoints") / ckpt_format)
            assert kwargs["verify_integrity"] is (verify_integrity and ckpt_format == "torch_dist")
            # Neither the registered section nor the namespace is written.
            assert run_config.checkpoint.ckpt_format == "torch_dist"
            assert run_config.checkpoint.verify_integrity is verify_integrity
            assert not hasattr(args, "ckpt_format") and not hasattr(args, "save")

        load = Mock(side_effect=load_checkpoint)
        save = Mock(side_effect=save_checkpoint)
        monkeypatch.setattr(training, "get_args", lambda: args)
        monkeypatch.setattr(training, "get_timers", Mock())
        monkeypatch.setattr(training, "get_one_logger", lambda: None)
        monkeypatch.setattr(training, "has_nvidia_modelopt", False)
        monkeypatch.setattr(training, "get_model", Mock(return_value=[torch.nn.Linear(1, 1)]))
        monkeypatch.setattr(training, "get_num_microbatches", lambda: 1)
        monkeypatch.setattr(training, "get_current_global_batch_size", lambda: 1)
        monkeypatch.setattr(training, "update_num_microbatches", Mock())
        monkeypatch.setattr(training, "get_checkpoint_manager", lambda: SimpleNamespace(load=load))
        monkeypatch.setattr(training, "save_checkpoint", save)

        with pytest.raises(SystemExit):
            training.setup_model_and_optimizer(None, lambda: None, cfg_container=run_config)
        load.assert_called_once()
        save.assert_called_once()

    @pytest.mark.parametrize("build_train", [True, False])
    def test_build_train_valid_test_data_iterators(self, run_config, build_train):
        """A caller-managed training iterator (build_train_dataloader=False) skips only the
        training loader; validation and test loaders and the data flags are still built."""
        train_iter, valid_iter, test_iter = build_train_valid_test_data_iterators(
            mock_train_valid_test_datasets_provider, build_train_dataloader=build_train
        )
        if build_train:
            assert next(train_iter) == 1
        else:
            assert train_iter is None
        assert (next(valid_iter), next(test_iter)) == (2, 3)
        train_state = get_train_state()
        flags = (train_state.do_train, train_state.do_valid, train_state.do_test)
        assert flags == (True, True, True)

    def test_build_train_valid_test_data_iterators_resume_without_eval_interval(self, run_config):
        """Resuming without eval_interval should not count any consumed validation samples."""
        run_config.train.train_samples = None
        run_config.validation.eval_interval = None
        train_state = get_train_state()
        train_state.iteration = 10
        train_state.consumed_train_samples = 0
        train_state.consumed_valid_samples = 0

        build_train_valid_test_data_iterators(mock_train_valid_test_datasets_provider)

        assert train_state.consumed_train_samples == 10
        assert train_state.consumed_valid_samples == 0

    def _configure_dataloader_resume(self, run_config, tmp_path, iteration, strict=False):
        """Save a loader cursor of 100 at iteration 5, and resume at `iteration`."""
        # pytest gives every rank its own tmp_path, but only data rank 0 creates the state
        # directory (as on a shared filesystem). Use rank 0's path everywhere so the other
        # ranks' saves do not fail and desynchronize the collectives that follow.
        shared_dir = [str(tmp_path)]
        torch.distributed.broadcast_object_list(shared_dir, src=0)
        state_dir = shared_dir[0]
        maybe_save_dataloader_state(
            SimpleNamespace(iterable=_StatefulLoader(cursor=100)), 5, state_dir
        )
        dataloader_cfg = run_config.data.dataloader
        dataloader_cfg.dataloader_save = state_dir
        dataloader_cfg.strict_dataloader_state_load = strict
        get_train_state().iteration = iteration
        # Sample-based runs (train_samples set) cannot backfill consumed samples from the
        # iteration, so mark them as already recorded, as a real checkpoint would.
        get_train_state().consumed_train_samples = iteration * run_config.train.global_batch_size

    @staticmethod
    def _stateful_provider(num_samples):
        return _StatefulLoader(), iter([2]), iter([3])

    def test_build_iterators_restores_dataloader_state_at_model_iteration(
        self, run_config, tmp_path
    ):
        """The saved cursor at a nonzero model iteration decides the first sample."""
        run_config.data.dataloader.dataloader_type = 'external'
        self._configure_dataloader_resume(run_config, tmp_path, iteration=5)
        train_iter, _, _ = build_train_valid_test_data_iterators(self._stateful_provider)
        assert next(train_iter) == 101

    def test_build_iterators_restores_with_the_groups_given(self, run_config, tmp_path):
        """The pp and data-distribution groups used on save are the ones used to restore."""
        run_config.data.dataloader.dataloader_type = 'external'
        self._configure_dataloader_resume(run_config, tmp_path, iteration=5)
        pp_group, dp_group = object(), object()
        with patch.object(training, "maybe_load_dataloader_state") as restore:
            build_train_valid_test_data_iterators(
                self._stateful_provider, pp_group=pp_group, dp_group=dp_group
            )
        restore.assert_called_once()
        assert restore.call_args.args[1] == 5
        assert restore.call_args.kwargs["pp_group"] is pp_group
        assert restore.call_args.kwargs["dp_group"] is dp_group

    def test_dataloader_state_groups_follow_the_save_groups(self):
        """Restore groups come from the model's collection: pp, and dp x gtp_remat (not dp)."""
        pgc = SimpleNamespace(pp=object(), dp=object(), dp_gtp_remat=object())
        assert training._dataloader_state_groups([SimpleNamespace(pg_collection=pgc)]) == {
            "pp_group": pgc.pp,
            "dp_group": pgc.dp_gtp_remat,
        }
        assert training._dataloader_state_groups([torch.nn.Linear(1, 1)]) == {}

    def test_build_iterators_wrong_iteration_does_not_restore(self, run_config, tmp_path):
        """State saved for another iteration is not picked up (iteration is forwarded)."""
        run_config.data.dataloader.dataloader_type = 'external'
        self._configure_dataloader_resume(run_config, tmp_path, iteration=6)
        train_iter, _, _ = build_train_valid_test_data_iterators(self._stateful_provider)
        assert next(train_iter) == 1

    def test_build_iterators_strict_after_length_probe(self, run_config, tmp_path):
        """A separate length probe is side-effect free and does not mask strict errors."""
        run_config.data.dataloader.dataloader_type = 'external'
        self._configure_dataloader_resume(run_config, tmp_path, iteration=6, strict=True)
        probe_train, _, _ = self._stateful_provider([1, 1, 1])
        assert probe_train.cursor == 0
        with pytest.raises(FileNotFoundError):
            build_train_valid_test_data_iterators(self._stateful_provider)

    def test_build_iterators_strict_ordinary_load_at_iteration_zero_raises(
        self, run_config, tmp_path
    ):
        """An ordinary --load resolving to iteration 0 (e.g. no model checkpoint) still requires
        dataloader state in strict mode."""
        run_config.data.dataloader.dataloader_type = 'external'
        run_config.checkpoint.load = "/checkpoints/model"
        self._configure_dataloader_resume(run_config, tmp_path, iteration=0, strict=True)
        with pytest.raises(FileNotFoundError):
            build_train_valid_test_data_iterators(self._stateful_provider)

    def test_build_iterators_fresh_run_without_load_starts_fresh(self, run_config, tmp_path):
        """With no --load, a strict run with an empty dataloader dir starts from the first sample."""
        run_config.data.dataloader.dataloader_type = 'external'
        run_config.checkpoint.load = None
        self._configure_dataloader_resume(run_config, tmp_path, iteration=0, strict=True)
        train_iter, _, _ = build_train_valid_test_data_iterators(self._stateful_provider)
        assert next(train_iter) == 1

    @pytest.mark.parametrize("initial_load", ["finetune", "pretrained"])
    def test_build_iterators_initial_load_starts_fresh(self, run_config, tmp_path, initial_load):
        """An initial finetune or pretrained load at iteration 0 restores no state, even strict."""
        run_config.data.dataloader.dataloader_type = 'external'
        self._configure_dataloader_resume(run_config, tmp_path, iteration=0, strict=True)
        if initial_load == "finetune":
            get_train_state().effective_finetune = True
        else:
            run_config.checkpoint.pretrained_checkpoint = "/checkpoints/initial"
        train_iter, _, _ = build_train_valid_test_data_iterators(self._stateful_provider)
        assert next(train_iter) == 1

    def test_params_norm_is_computed_only_when_it_can_be_logged(self, run_config):
        args = SimpleNamespace(
            log_params_norm=True, log_interval=20, tensorboard_dir=None, tensorboard_log_interval=1
        )
        run_config.logger = args

        assert _should_compute_params_norm(args, iteration=1, is_first_iteration=True)
        assert _should_compute_params_norm(args, iteration=20, is_first_iteration=False)
        assert not _should_compute_params_norm(args, iteration=19, is_first_iteration=False)

        args.tensorboard_dir = "/tmp/tensorboard"
        args.tensorboard_log_interval = 5
        assert _should_compute_params_norm(args, iteration=5, is_first_iteration=False)

        args.log_params_norm = False
        assert not _should_compute_params_norm(args, iteration=20, is_first_iteration=False)

    def test_embedding_min_norm_metrics_combine_model_shards(self, monkeypatch):
        local_stats = torch.tensor([2.0, 4.0, 0.5, 1.0], dtype=torch.float64, device='cuda')
        remote_stats = torch.tensor([2.0, 6.0, 1.75, 2.0], dtype=torch.float64, device='cuda')
        mimo_optimizer = SimpleNamespace(
            chained_optimizers=[
                SimpleNamespace(),
                SimpleNamespace(_consume_embedding_min_norm_stats=lambda: local_stats),
            ]
        )

        def fake_all_reduce(stats, op):
            assert op == torch.distributed.ReduceOp.SUM
            stats.add_(remote_stats)

        monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
        monkeypatch.setattr(torch.distributed, "all_reduce", fake_all_reduce)

        assert _consume_embedding_min_norm_metrics(mimo_optimizer) == {
            'embedding-min-norm/row-events-rescaled': 4.0,
            'embedding-min-norm/fraction-rescaled': 0.4,
            'embedding-min-norm/projection-delta-rms': 0.75,
            'embedding-min-norm/zero-row-events': 3.0,
        }

    def test_build_train_valid_test_data_iterators_multi_full_validation(self, run_config):
        # The provider yields iterators: the external loader type, now read from the section.
        run_config.data.dataloader.dataloader_type = 'external'
        """multiple_validation_sets + full_validation builds a list of iterators
        (one per validation set) and sets cfg.validation.eval_iters to the per-loader
        lengths MAX-reduced across DP ranks."""
        args = create_test_args()
        run_config.validation.multiple_validation_sets = True
        run_config.validation.full_validation = True
        set_args(args)
        _, valid_iters, _ = build_train_valid_test_data_iterators(
            mock_multi_valid_full_datasets_provider
        )
        assert isinstance(valid_iters, list)
        assert len(valid_iters) == 2
        assert next(valid_iters[0]) == 2
        assert next(valid_iters[1]) == 20
        # data_parallel_size=1, so MAX across DP ranks equals the local lengths
        assert run_config.validation.eval_iters == [2, 3]

    def test_closed_formula_vocab_size_with_padding(self):
        def old_round_impl(after, multiple):
            while (after % multiple) != 0:
                after += 1
            return after

        args = SimpleNamespace()
        args.rank = 0
        args.tensor_model_parallel_size = 1

        for vocab in range(1, 600000, 1000):
            for mult in [1, 17, 32, 64, 128]:
                args.make_vocab_size_divisible_by = mult
                assert old_round_impl(vocab, mult) == vocab_size_with_padding(
                    vocab, args.make_vocab_size_divisible_by, args.tensor_model_parallel_size, False
                ), (vocab, mult)

        for vocab in range(1, 10_000, 500):
            for mult in range(1, 1024 + 1):
                args.make_vocab_size_divisible_by = mult
                assert old_round_impl(vocab, mult) == vocab_size_with_padding(
                    vocab, args.make_vocab_size_divisible_by, args.tensor_model_parallel_size, False
                ), (vocab, mult)

    def teardown_method(self, method):
        Utils.destroy_model_parallel()
        destroy_global_vars()


def test_training_log_resets_first_iteration_when_log_interval_is_one(monkeypatch, run_config):
    """The second per-step log must not include the first step's loss."""
    args = SimpleNamespace(
        consumed_train_samples=0,
        data_parallel_size=1,
        decoder_seq_length=None,
        dsa_indexer_loss_coeff=None,
        gtp_weight_remat_size=1,
        log_energy=False,
        log_interval=1,
        log_memory_interval=None,
        log_throughput=False,
        log_timers_to_tensorboard=False,
        micro_batch_size=1,
        mtp_num_layers=None,
        num_experts=None,
        perform_rl_step=False,
        profile_ranks=[],
        record_memory_history=False,
        rl_profile=False,
        rl_use_sequence_packing=False,
        seq_length=1,
        skipped_train_samples=0,
        timing_log_level=0,
        train_iters=2,
        train_samples=None,
        world_size=1,
    )
    run_config.logger = args
    run_config.train = TrainingConfig(micro_batch_size=1, global_batch_size=1, train_iters=2)
    timers = mock.MagicMock()
    timers.return_value.elapsed.return_value = 1.0
    log_lines = []

    monkeypatch.setattr(training_module, "get_args", lambda: args)
    train_state = TrainState()
    monkeypatch.setattr(training_module, "get_train_state", lambda: train_state)
    monkeypatch.setattr(training_module, "get_timers", lambda: timers)
    monkeypatch.setattr(training_module, "get_tensorboard_writer", lambda: None)
    monkeypatch.setattr(training_module, "get_wandb_writer", lambda: None)
    monkeypatch.setattr(training_module, "get_one_logger", lambda: None)
    monkeypatch.setattr(training_module, "get_energy_monitor", lambda: None)
    monkeypatch.setattr(training_module, "get_num_microbatches", lambda: 1)
    monkeypatch.setattr(
        training_module,
        "reduce_max_stat_across_model_parallel_group",
        lambda value, group=None: value,
    )
    monkeypatch.setattr(training_module, "num_floating_point_operations", lambda *a, **k: 0.0)
    monkeypatch.setattr(training_module.one_logger_utils, "track_app_tag", lambda *a, **k: None)
    monkeypatch.setattr(training_module.one_logger_utils, "track_e2e_metrics", lambda *a, **k: None)
    monkeypatch.setattr(training_module, "print_rank_last", log_lines.append)

    # training_log creates its accumulator tensors on CUDA. Keep this logging-only
    # regression host-runnable by redirecting those tiny tensors to the CPU.
    make_tensor = torch.tensor

    def make_cpu_tensor(*tensor_args, **tensor_kwargs):
        tensor_kwargs.pop("device", None)
        return make_tensor(*tensor_args, **tensor_kwargs)

    monkeypatch.setattr(training_module.torch, "tensor", make_cpu_tensor)

    total_loss_dict = {}
    common_kwargs = dict(
        learning_rate=1.0e-4,
        loss_scale=1.0,
        report_memory_flag=False,
        skipped_iter=0,
        grad_norm=None,
        params_norm=None,
        num_zeros_in_grad=None,
        max_attention_logit=None,
    )
    training_module.training_log(
        {"alignment loss": make_tensor([2.0])},
        total_loss_dict,
        iteration=1,
        is_first_iteration=True,
        **common_kwargs,
    )

    assert total_loss_dict["alignment loss"].item() == 0.0
    assert total_loss_dict["advanced iterations"] == 0
    assert total_loss_dict["skipped iterations"] == 0
    assert total_loss_dict["nan iterations"] == 0

    training_module.training_log(
        {"alignment loss": make_tensor([6.0])},
        total_loss_dict,
        iteration=2,
        is_first_iteration=False,
        **common_kwargs,
    )

    assert " alignment loss: 6.000000E+00 |" in log_lines[-1]
    assert " alignment loss: 4.000000E+00 |" not in log_lines[-1]


def test_training_log_uses_nominal_microbatches_and_dynamic_cp_parent(monkeypatch, run_config):
    """DSA metrics use the stable parent and actual indexer-execution divisor."""
    parent_dp_cp_group = object()
    pp_group = object()
    dp_group = object()
    encoder_pg_collection = SimpleNamespace(mp=None, pp=object(), dp=object(), dp_cp=object())
    language_pg_collection = SimpleNamespace(
        mp=object(), pp=pp_group, dp=dp_group, dp_cp=parent_dp_cp_group
    )
    schedule_pg_collection = MultiModuleProcessGroupCollection(
        module_pgs={"language": language_pg_collection}, language_model_module_name="language"
    )
    recorded = []
    args = SimpleNamespace(
        calculate_per_token_loss=False,
        consumed_train_samples=0,
        context_parallel_size=4,
        csa_compress_ratios=None,
        csa_dense_mode=False,
        cuda_graph_impl="none",
        data_parallel_size=2,
        dsa_indexer_loss_coeff=0.1,
        dsa_indexer_skip_topk_offset=1,
        dsa_indexer_topk_freq=4,
        dynamic_context_parallel=True,
        freeze_all_layers=False,
        gtp_weight_remat_size=1,
        hybrid_layer_pattern=None,
        log_interval=100,
        micro_batch_size=1,
        mtp_num_layers=None,
        mtp_use_repeated_layer=False,
        num_experts=None,
        num_layers=8,
        perform_rl_step=False,
        seq_length=4096,
        skipped_train_samples=0,
        timing_log_level=0,
        world_size=8,
    )
    run_config.logger = args
    run_config.train = TrainingConfig(micro_batch_size=args.micro_batch_size)
    # training_log sizes the batch from the model grid; use the test's launch size.
    from megatron.training.config import container as config_container

    monkeypatch.setattr(config_container, "safe_get_world_size", lambda: args.world_size)

    monkeypatch.setattr(training_module, "get_args", lambda: args)
    train_state = TrainState()
    monkeypatch.setattr(training_module, "get_train_state", lambda: train_state)
    monkeypatch.setattr(training_module, "get_timers", mock.MagicMock)
    monkeypatch.setattr(training_module, "get_tensorboard_writer", lambda: None)
    monkeypatch.setattr(training_module, "get_wandb_writer", lambda: None)
    monkeypatch.setattr(training_module, "get_one_logger", lambda: None)
    monkeypatch.setattr(training_module, "get_energy_monitor", lambda: None)
    monkeypatch.setattr(training_module, "get_num_microbatches", lambda: 7)
    monkeypatch.setattr(
        training_module,
        "reduce_max_stat_across_model_parallel_group",
        lambda value, group=None: value,
    )
    monkeypatch.setattr(training_module.one_logger_utils, "track_app_tag", lambda *a: None)
    monkeypatch.setattr(
        training_module.DSAIndexerLossLoggingHelper,
        "track_indexer_metrics",
        lambda **kwargs: recorded.append(kwargs),
    )
    monkeypatch.setattr(
        training_module.MTPLossLoggingHelper, "track_mtp_metrics", lambda *args, **kwargs: None
    )

    def run_training_log(schedule=schedule_pg_collection):
        # training_log reads model settings from cfg.model, so mirror the args there.
        transformer = run_config.model.transformer
        for name in (
            "context_parallel_size",
            "csa_compress_ratios",
            "csa_dense_mode",
            "cuda_graph_impl",
            "dsa_indexer_loss_coeff",
            "dsa_indexer_skip_topk_offset",
            "dsa_indexer_topk_freq",
            "dynamic_context_parallel",
            "gtp_weight_remat_size",
            "mtp_num_layers",
            "mtp_use_repeated_layer",
            "num_layers",
        ):
            setattr(transformer, name, getattr(args, name))
        run_config.model.hybrid_layer_pattern = getattr(args, "hybrid_layer_pattern", None)
        training_module.training_log(
            {},
            {},
            learning_rate=1.0e-4,
            iteration=1,
            loss_scale=1.0,
            report_memory_flag=False,
            skipped_iter=0,
            grad_norm=None,
            params_norm=None,
            num_zeros_in_grad=None,
            max_attention_logit=None,
            pg_collection=encoder_pg_collection,
            schedule_pg_collection=schedule,
        )

    run_training_log()

    assert len(recorded) == 1
    assert recorded[0]["loss_scale"] == 1 / 7
    assert recorded[0]["dynamic_cp_parent_group"] is parent_dp_cp_group
    assert recorded[0]["pp_group"] is pp_group
    assert recorded[0]["dp_group"] is dp_group
    assert recorded[0]["configured_cp_size"] == 4
    assert recorded[0]["num_layers"] == 8
    assert recorded[0]["num_indexer_layers"] == 2
    assert recorded[0]["preserve_groups"] is False

    for cuda_graph_impl in ("local", "transformer_engine", "full_iteration"):
        recorded.clear()
        args.cuda_graph_impl = cuda_graph_impl
        run_training_log()
        assert recorded[0]["preserve_groups"] is True
    args.cuda_graph_impl = "none"

    standard_mtp_cases = (
        # Independent MTP layers use logical layer numbers N+1..N+D.
        (False, 23),
        # Repeated MTP executes the one physical layer N+1 once per depth.
        (True, 28),
    )
    for use_repeated_layer, indexers in standard_mtp_cases:
        recorded.clear()
        args.num_layers = 78
        args.mtp_num_layers = 7
        args.mtp_use_repeated_layer = use_repeated_layer
        args.dsa_indexer_skip_topk_offset = 3
        args.dsa_indexer_topk_freq = 4
        run_training_log()
        assert recorded[0]["num_layers"] == 85
        assert recorded[0]["num_indexer_layers"] == indexers

    standard_csa_mtp_cases = (
        # Independent MTP executes its three configured ratios: 4, 128, 0.
        (False, 3),
        # Repeated MTP executes the first MTP ratio (4) at every depth.
        (True, 5),
    )
    for use_repeated_layer, indexers in standard_csa_mtp_cases:
        recorded.clear()
        args.num_layers = 4
        args.mtp_num_layers = 3
        args.mtp_use_repeated_layer = use_repeated_layer
        args.csa_compress_ratios = [0, 4, 128, 4, 4, 128, 0]
        run_training_log()
        assert recorded[0]["num_layers"] == 7
        assert recorded[0]["num_indexer_layers"] == indexers

    hybrid_cases = (
        # Non-DSA symbols do not contribute to the divisor.
        ("MD-", 3, None, None, 0, 1, 3, 1),
        # Pipeline separators do not consume a global layer number.
        ("D|D", 2, None, None, 1, 2, 2, 1),
        # Every MTP depth reuses inner layer numbers N+1..N+K and executes its own loss.
        ("D---/DD/DD/DD", 4, 3, None, 1, 4, 7, 4),
        # DSv4 compression ratios take precedence over legacy hybrid D symbols.
        ("CDD", 3, None, [4], 0, 1, 3, 1),
    )
    for pattern, num_layers, mtp_layers, ratios, offset, freq, tracked, indexers in hybrid_cases:
        recorded.clear()
        args.hybrid_layer_pattern = pattern
        args.num_layers = num_layers
        args.mtp_num_layers = mtp_layers
        args.mtp_use_repeated_layer = False
        args.csa_compress_ratios = ratios
        args.dsa_indexer_skip_topk_offset = offset
        args.dsa_indexer_topk_freq = freq
        run_training_log()
        assert recorded[0]["num_layers"] == tracked
        assert recorded[0]["num_indexer_layers"] == indexers

    recorded.clear()
    encoder_only_schedule = MultiModuleProcessGroupCollection(
        module_pgs={"encoder": encoder_pg_collection}, language_model_module_name=None
    )
    run_training_log(encoder_only_schedule)
    assert recorded == []


class TestGetModelBucketSizingPgCollection:
    """The DDP-bucket-sizing path in get_model must read world size / rank from the
    explicitly passed pg_collection (pg_collection.dp_cp / pg_collection.pp) rather
    than the mpu globals. With an explicit pg_collection the mpu globals must not be
    consulted at all."""

    def test_bucket_sizing_uses_explicit_pg_collection(self, monkeypatch):
        import megatron.training.training as training

        # Sentinel groups whose size()/rank() identify which group was read.
        class _Group:
            def __init__(self, size, rank):
                self._size = size
                self._rank = rank

            def size(self):
                return self._size

            def rank(self):
                return self._rank

        pg_collection = SimpleNamespace(dp_cp=_Group(size=7, rank=0), pp=_Group(size=4, rank=3))

        # The mpu globals replaced on the bucket-sizing path must never be called
        # when an explicit pg_collection is supplied.
        def _boom(*args, **kwargs):
            raise AssertionError("mpu global consulted on explicit pg_collection path")

        monkeypatch.setattr(training.mpu, "get_data_parallel_world_size", _boom)
        monkeypatch.setattr(training.mpu, "get_pipeline_model_parallel_rank", _boom)

        # get_pg_size/get_pg_rank return 1/0 unless torch.distributed is initialized,
        # so make them read directly off the sentinel groups for this host-only test.
        monkeypatch.setattr(training, "get_pg_size", lambda group: group.size())
        monkeypatch.setattr(training, "get_pg_rank", lambda group: group.rank())

        # Mirror the exact bucket-sizing expressions from get_model.
        bucket_size = max(40000000, 1000000 * training.get_pg_size(pg_collection.dp_cp))
        pp_rank = training.get_pg_rank(pg_collection.pp)

        # dp_cp size 7 -> 7_000_000 < 40_000_000, so the floor wins (default behavior).
        assert bucket_size == 40000000
        # pp rank is driven by pg_collection.pp, not the mpu global.
        assert pp_rank == 3


class TestPackedSampleAccounting:
    @pytest.fixture
    def sample_schedule_state(self, monkeypatch):
        from megatron.core import num_microbatches_calculator
        from megatron.training import global_vars

        # Isolate the two globals while exercising the real calculator and args APIs.
        monkeypatch.setattr(global_vars, "_GLOBAL_ARGS", None)
        monkeypatch.setattr(
            num_microbatches_calculator, "_GLOBAL_NUM_MICROBATCHES_CALCULATOR", None
        )
        set_args(SimpleNamespace(seq_length=1))

    @pytest.mark.parametrize("schedule,expected_iters", [(None, 4), ("0:8 32:16", 6)])
    def test_sample_horizon_uses_config(self, sample_schedule_state, schedule, expected_iters):
        from megatron.core import num_microbatches_calculator as calculator
        from megatron.training.config import container

        train = TrainingConfig(
            micro_batch_size=2,
            global_batch_size=16,
            train_samples=64,
            step_batch_size_schedule=schedule,
        )
        calculator.init_num_microbatches_calculator(
            rank=0,
            global_batch_size=16,
            micro_batch_size=2,
            data_parallel_size=1,
            step_batch_size_schedule=schedule,
        )
        container.update_train_iters(train)
        assert train.train_iters == expected_iters
        assert calculator.get_current_global_batch_size() == (8 if schedule else 16)

    @pytest.mark.parametrize("args", [None, SimpleNamespace()])
    def test_sample_schedule_uses_explicit_sequence_length(self, sample_schedule_state, args):
        from megatron.training.config import container

        set_args(args)
        train = TrainingConfig(
            micro_batch_size=2,
            global_batch_size=16,
            train_samples=32,
            step_batch_size_schedule="0:8 32:16",
        )

        container.update_train_iters(train, seq_length=4)
        assert train.train_iters == 3

    def test_sample_schedule_counts_iterations_before_calculator_init(self, sample_schedule_state):
        """65 samples on 0:8 32:16 is 7 iterations, and startup can still init afterwards."""
        from megatron.core.num_microbatches_calculator import init_num_microbatches_calculator
        from megatron.training.config import container

        train = TrainingConfig(
            micro_batch_size=2,
            global_batch_size=16,
            train_samples=65,
            step_batch_size_schedule="0:8 32:16",
        )
        container.update_train_iters(train)
        # 4 * 8 + 3 * 16 = 80. The short remainder is still counted.
        assert train.train_iters == 7
        init_num_microbatches_calculator(
            rank=0, global_batch_size=16, micro_batch_size=2, data_parallel_size=1
        )

    def test_sample_schedule_count_leaves_an_existing_calculator(self, sample_schedule_state):
        """The iteration count follows the training schedule, not the runtime calculator."""
        from megatron.core.num_microbatches_calculator import (
            get_current_global_batch_size,
            init_num_microbatches_calculator,
            update_num_microbatches,
        )
        from megatron.training.config import container

        init_num_microbatches_calculator(
            rank=-1,
            micro_batch_size=1,
            data_parallel_size=1,
            global_batch_size=32,
            step_batch_size_schedule="0:8 100:32",
        )
        update_num_microbatches(100, consistency_check=False)
        assert get_current_global_batch_size() == 32
        train = TrainingConfig(
            micro_batch_size=2,
            global_batch_size=16,
            train_samples=65,
            step_batch_size_schedule="0:8 32:16",
        )
        container.update_train_iters(train)
        # 4 * 8 + 3 * 16 = 80. The runtime calculator stays on its own schedule.
        assert train.train_iters == 7
        assert get_current_global_batch_size() == 32

    def test_sample_schedule_counts_token_thresholds_from_seq_length(self, sample_schedule_state):
        """Token thresholds use the supplied length: 32 tokens at length 4 is 8 samples."""
        from megatron.training.config import container

        set_args(SimpleNamespace(seq_length=4))
        train = TrainingConfig(
            micro_batch_size=2,
            global_batch_size=16,
            train_samples=32,
            step_batch_size_schedule="0:8 32:16",
        )
        container.update_train_iters(train, seq_length=4)
        # Threshold 32 tokens is 8 samples, then batches of 16: 8 + 16 + 16.
        assert train.train_iters == 3

    def test_scheduler_steps_follow_sample_schedule_before_calculator_init(
        self, run_config, sample_schedule_state
    ):
        run_config.model.transformer.max_seq_length_per_sample = 1
        run_config.train = TrainingConfig(
            micro_batch_size=2,
            global_batch_size=16,
            train_samples=65,
            step_batch_size_schedule="0:8 32:16",
        )
        run_config._resolve_scheduler_step_fields()
        assert run_config.train.train_iters == 7
        assert run_config.scheduler.lr_decay_steps == 65
        assert run_config.scheduler.wd_incr_steps == 65

    @pytest.mark.parametrize(
        "total_cp,num_sequence_shards,weight_shards,samples",
        [(1, 1, 4, 8), (4, 2, 2, 2), (2, 2, 4, 4)],
    )
    def test_static_cp_sample_count_and_scheduler(
        self, monkeypatch, run_config, total_cp, num_sequence_shards, weight_shards, samples
    ):
        """Sequence shards count each sample once for progress and sample-based LR schedules."""
        import megatron.training.training as training
        from megatron.core.transformer import TransformerConfig

        args = SimpleNamespace(
            gtp_remat_num_sequence_shards=num_sequence_shards,
            world_size=8,
            tensor_model_parallel_size=1,
            pipeline_model_parallel_size=1,
            context_parallel_size=total_cp,
            gtp_weight_remat_size=weight_shards,
            data_parallel_size=2,
            micro_batch_size=2,
            train_iters=None,
            train_samples=10_000,
        )
        monkeypatch.setattr("megatron.training.config.container.safe_get_world_size", lambda: 8)
        run_config.model.transformer = TransformerConfig(
            num_layers=2,
            hidden_size=32,
            num_attention_heads=4,
            context_parallel_size=total_cp,
            tensor_parallel_num_weight_shards=weight_shards,
            tensor_parallel_num_sequence_shards=num_sequence_shards,
        )
        run_config.train = TrainingConfig(micro_batch_size=2, train_samples=10_000)
        monkeypatch.setattr(training, "get_num_microbatches", lambda: 3)
        monkeypatch.setattr(training, "is_pp_last_stage", lambda group: True)
        monkeypatch.setattr(training, "get_pg_size", lambda group: 1)

        count = training._get_samples_seen_in_iteration([{}] * 3, args, SimpleNamespace(pp=None))

        assert count == 3 * 2 * samples
        assert _get_optimizer_param_scheduler_increment(args, count) == 3 * 2 * samples

    def test_pop_samples_seen_sums_and_removes_metadata(self):
        losses = [
            {"lm loss": torch.tensor(1.0), "_samples_seen": torch.tensor(3.0)},
            {"lm loss": torch.tensor(2.0), "_samples_seen": torch.tensor(5.0)},
        ]

        assert _pop_samples_seen(losses).item() == 8
        assert all("_samples_seen" not in loss for loss in losses)

    def test_pop_samples_seen_requires_every_microbatch(self):
        losses = [
            {"lm loss": torch.tensor(1.0), "_samples_seen": torch.tensor(3.0)},
            {"lm loss": torch.tensor(2.0)},
        ]

        with pytest.raises(ValueError, match="every microbatch"):
            _pop_samples_seen(losses)

    def test_iteration_schedule_uses_running_batch_size(self, monkeypatch, run_config):
        args = SimpleNamespace(train_iters=100, train_samples=None)
        run_config.train = TrainingConfig(train_iters=100)
        monkeypatch.setattr(
            "megatron.training.training.get_current_running_global_batch_size", lambda: 256
        )

        assert _get_optimizer_param_scheduler_increment(args, 3342) == 256

    def test_sample_schedule_uses_samples_seen(self, run_config):
        args = SimpleNamespace(train_iters=39, train_samples=10_000)
        run_config.train = TrainingConfig(train_iters=39, train_samples=10_000)

        assert _get_optimizer_param_scheduler_increment(args, 3342) == 3342


class TestStepBatchSizeScheduleIterationHorizon:
    """Iteration-based LR and weight decay phases end on the configured iterations when a
    step batch size schedule changes the number of samples per iteration."""

    TRAIN_ITERS = 100
    MAX_LR = 1e-3
    MIN_LR = 1e-4
    END_WD = 0.1

    def _build_scheduler(self, monkeypatch, run_config, schedule, data_parallel_size, **lr_args):
        from megatron.core import num_microbatches_calculator as calculator
        from megatron.training import global_vars
        from megatron.training.config.container import PretrainConfigContainer
        from megatron.training.config.training_config import SchedulerConfig

        # The schedule uses 8 samples per iteration for the first 400 samples (50 iterations),
        # then 16. Without --global-batch-size, validate_args sets it to mbs * dp size.
        global_batch_size = 8 if schedule is None else data_parallel_size
        run_config.train = TrainingConfig(
            micro_batch_size=1,
            global_batch_size=global_batch_size,
            train_iters=self.TRAIN_ITERS,
            step_batch_size_schedule=schedule,
        )
        run_config.optimizer.lr = self.MAX_LR
        run_config.optimizer.min_lr = self.MIN_LR
        monkeypatch.setattr(run_config, "get_batch_parallel_size", lambda: data_parallel_size)
        args = SimpleNamespace(
            lr_warmup_init=0.0,
            lr_decay_style="cosine",
            lr_wsd_decay_style="linear",
            lr_decay_iters=None,
            lr_wsd_decay_iters=None,
            lr_warmup_fraction=None,
            lr_warmup_iters=0,
            start_weight_decay=0.0,
            end_weight_decay=self.END_WD,
            weight_decay_incr_style="linear",
            use_checkpoint_opt_param_scheduler=False,
            override_opt_param_scheduler=False,
        )
        vars(args).update(lr_args)
        monkeypatch.setattr(global_vars, "_GLOBAL_ARGS", args)
        run_config.scheduler = SchedulerConfig()
        for key, value in vars(args).items():
            if hasattr(run_config.scheduler, key):
                setattr(run_config.scheduler, key, value)
        # Startup order: finalize() resolves the horizons, then the runtime services create
        # the global calculator.
        monkeypatch.setattr(calculator, "_GLOBAL_NUM_MICROBATCHES_CALCULATOR", None)
        PretrainConfigContainer._resolve_scheduler_step_fields(run_config)
        assert calculator._GLOBAL_NUM_MICROBATCHES_CALCULATOR is None
        calculator.init_num_microbatches_calculator(
            rank=0,
            global_batch_size=global_batch_size,
            micro_batch_size=1,
            data_parallel_size=data_parallel_size,
            step_batch_size_schedule=schedule,
        )
        optimizer = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=0.0)
        scheduler = training.get_optimizer_param_scheduler(optimizer)
        return args, optimizer, scheduler

    @staticmethod
    def _first_iteration(values, predicate, start=1):
        """1-based iteration of the first value at or after ``start`` matching ``predicate``."""
        return next((i for i, v in enumerate(values, 1) if i >= start and predicate(v)), None)

    @pytest.mark.parametrize("data_parallel_size", [1, 2])
    @pytest.mark.parametrize("schedule", [None, "0:8 400:16"], ids=["constant", "schedule"])
    @pytest.mark.parametrize(
        "lr_args,warmup_end,anneal_start,decay_end",
        [
            ({"lr_warmup_iters": 10}, 10, None, 100),
            ({"lr_warmup_fraction": 0.1, "lr_decay_iters": 80}, 8, None, 80),
            (
                {"lr_warmup_iters": 10, "lr_decay_style": "WSD", "lr_wsd_decay_iters": 20},
                10,
                81,
                100,
            ),
        ],
        ids=["cosine", "warmup_fraction", "wsd"],
    )
    def test_phases_end_on_configured_iterations(
        self,
        monkeypatch,
        run_config,
        data_parallel_size,
        schedule,
        lr_args,
        warmup_end,
        anneal_start,
        decay_end,
    ):
        from megatron.core import num_microbatches_calculator as calculator

        args, optimizer, scheduler = self._build_scheduler(
            monkeypatch, run_config, schedule, data_parallel_size, **lr_args
        )

        # Step the scheduler the way train_step does.
        lrs, wds = [], []
        consumed_samples = 0
        for _ in range(self.TRAIN_ITERS):
            calculator.update_num_microbatches(consumed_samples, consistency_check=True)
            scheduler.step(increment=_get_optimizer_param_scheduler_increment(args, None))
            consumed_samples += calculator.get_current_global_batch_size()
            lrs.append(optimizer.param_groups[0]["lr"])
            wds.append(optimizer.param_groups[0]["weight_decay"])

        first = self._first_iteration
        after_warmup = warmup_end + 1
        assert first(lrs, lambda lr: lr == pytest.approx(self.MAX_LR)) == warmup_end
        if anneal_start is not None:
            anneal_at = first(lrs, lambda lr: lr != pytest.approx(self.MAX_LR), start=after_warmup)
            assert anneal_at == anneal_start
        min_lr_at = first(lrs, lambda lr: lr == pytest.approx(self.MIN_LR), start=after_warmup)
        assert min_lr_at == decay_end
        assert first(wds, lambda wd: wd == pytest.approx(self.END_WD)) == self.TRAIN_ITERS

    @pytest.mark.parametrize(
        "schedule,expected",
        [(None, 50.5 * 8), ("0:8 400:16", 400 + 0.5 * 16)],
        ids=["constant", "schedule"],
    )
    def test_fractional_warmup_iterations(self, monkeypatch, run_config, schedule, expected):
        # 0.5 * 101 = 50.5 warmup iterations. Under the schedule the half iteration uses the
        # batch of iteration 51, the first one at 16 samples.
        _, _, scheduler = self._build_scheduler(
            monkeypatch,
            run_config,
            schedule,
            data_parallel_size=1,
            lr_warmup_fraction=0.5,
            lr_decay_iters=101,
        )

        assert scheduler.lr_warmup_steps == pytest.approx(expected)

    @pytest.mark.parametrize("data_parallel_size", [1, 2])
    @pytest.mark.parametrize(
        "lr_args",
        [
            {"lr_warmup_iters": 10},
            {"lr_warmup_fraction": 0.125, "lr_decay_iters": 80},
            {"lr_decay_style": "WSD", "lr_wsd_decay_iters": 20},
            {"lr_decay_style": "WSD", "lr_wsd_decay_iters": 150},
        ],
        ids=["warmup_iters", "warmup_fraction", "wsd", "wsd_longer_than_decay"],
    )
    def test_one_entry_schedule_matches_constant_batch(
        self, monkeypatch, run_config, data_parallel_size, lr_args
    ):
        horizons = []
        for schedule in (None, "0:8"):
            _, _, scheduler = self._build_scheduler(
                monkeypatch, run_config, schedule, data_parallel_size, **lr_args
            )
            horizons.append(
                (
                    scheduler.lr_warmup_steps,
                    scheduler.lr_decay_steps,
                    scheduler.wsd_decay_steps,
                    scheduler.wd_incr_steps,
                )
            )

        assert horizons[1] == horizons[0]

    @pytest.mark.parametrize("sft", [False, True], ids=["sample_thresholds", "sft_tokens"])
    def test_finalize_resolves_horizons_before_calculator_exists(
        self, monkeypatch, run_config, sft
    ):
        from megatron.core import num_microbatches_calculator as calculator
        from megatron.training.config import DataConfig
        from megatron.training.datasets.sft_dataset import MockSFTDataset, SFTDatasetConfig

        schedule = "0:8 400:16"
        if sft:
            # finalize() sets the pack width to max_seq_length_per_sample (32), so the
            # 12800-token threshold is 400 samples. The 16-token sequence_length would give 800.
            schedule = "0:8 12800:16"
            run_config.model.seq_length = 64
            run_config.model.transformer.max_seq_length_per_sample = 32
            run_config.data = DataConfig(
                dataset=SFTDatasetConfig(
                    random_seed=1234,
                    sequence_length=16,
                    reset_position_ids=False,
                    reset_attention_mask=False,
                    eod_mask_loss=False,
                ),
                dataset_type=MockSFTDataset,
            )
        run_config.train.micro_batch_size = 1
        run_config.train.train_iters = self.TRAIN_ITERS
        run_config.train.step_batch_size_schedule = schedule
        run_config.scheduler.lr_warmup_iters = 10
        # initialize_megatron finalizes the config before the runtime services create the
        # global calculator.
        monkeypatch.setattr(calculator, "_GLOBAL_NUM_MICROBATCHES_CALCULATOR", None)

        run_config.finalize()

        # 50 iterations at 8 samples, then 50 at 16.
        assert run_config.scheduler.lr_warmup_steps == 10 * 8
        assert run_config.scheduler.lr_decay_steps == 50 * 8 + 50 * 16
        assert run_config.scheduler.wd_incr_steps == 50 * 8 + 50 * 16
        assert calculator._GLOBAL_NUM_MICROBATCHES_CALCULATOR is None

    def test_max_steps_horizon_uses_scheduled_batches(self, run_config):
        # scheduler.max_steps sets the LR, WSD and weight decay horizon to 120 iterations.
        # Iterations 51 to 120 run at 16 samples under the schedule.
        run_config.train.micro_batch_size = 1
        run_config.train.train_iters = self.TRAIN_ITERS
        run_config.train.step_batch_size_schedule = "0:8 400:16"
        run_config.scheduler.max_steps = 120
        run_config.scheduler.lr_decay_style = "WSD"

        run_config._resolve_scheduler_step_fields()

        horizon_samples = 50 * 8 + 70 * 16
        assert run_config.scheduler.lr_decay_steps == horizon_samples
        assert run_config.scheduler.wsd_decay_steps == horizon_samples
        assert run_config.scheduler.wd_incr_steps == horizon_samples


class TestSaveGrads:
    """Tests for the save_grads function."""

    def setup_method(self, method):
        Utils.initialize_model_parallel(1, 1)

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    def test_save_grads(self, tmp_path_dist_ckpt):
        """Test that save_grads creates the correct directory structure and saves
        state_dict correctly.

        With TP=1, PP=1 on 8 GPUs, we have 8 DP ranks. Only the rank with
        expert_data_parallel_rank==0 should save. All ranks verify the result.
        """
        save_dir = str(tmp_path_dist_ckpt / "test_save_grads")

        with TempNamedDir(save_dir, sync=True) as save_dir:
            # Create a mock state_dict with gradients (use deterministic values for reproducibility).
            state_dict = defaultdict(dict)
            state_dict["model_chunk0"]["layer.weight"] = torch.arange(16).reshape(4, 4).float()
            state_dict["model_chunk0"]["layer.bias"] = torch.arange(4).float()

            iteration = 100
            grad_label = "wgrads"

            # All ranks call save_grads, but only expert_data_parallel_rank==0 actually saves.
            save_grads(save_dir, dict(state_dict), iteration, grad_label)

            # Synchronize before checking results since only rank 0 saves.
            torch.distributed.barrier()

            # All ranks verify the file was created by rank 0.
            expected_dir = Path(save_dir) / grad_label / f"iter_{iteration:07d}"
            assert expected_dir.exists(), f"Expected directory {expected_dir} to exist"

            expected_file = expected_dir / "mp_rank_00.pth"
            assert expected_file.exists(), f"Expected file {expected_file} to exist"

            # Verify saved content.
            loaded = torch.load(expected_file)
            assert "model_chunk0" in loaded
            assert "layer.weight" in loaded["model_chunk0"]
            assert "layer.bias" in loaded["model_chunk0"]
            assert torch.equal(
                loaded["model_chunk0"]["layer.weight"], state_dict["model_chunk0"]["layer.weight"]
            )
            assert torch.equal(
                loaded["model_chunk0"]["layer.bias"], state_dict["model_chunk0"]["layer.bias"]
            )
