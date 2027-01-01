# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Optional tracking SDKs are mocked; no account or network access is required."""

import sys
from argparse import ArgumentParser, Namespace
from dataclasses import asdict
from itertools import product
from threading import Thread
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from megatron.core.timers import Timers
from megatron.rl import callbacks as rl_callbacks
from megatron.rl import rl_utils
from megatron.rl.callbacks import RLLoggingCallback
from megatron.training import arguments, global_vars, training
from megatron.training.argument_utils import _default_config_from_args
from megatron.training.config import LoggerConfig, RLConfig
from megatron.training.logging.experiment_writer import ExperimentWriter
from megatron.training.state import TrainState


@pytest.fixture
def tracking_sdks(monkeypatch):
    mlflow = Mock()
    mlflow.active_run.return_value = None
    client = mlflow.tracking.MlflowClient.return_value
    client.create_run.return_value.info.run_id = "run-id"
    client.get_run.return_value.data.params = {}
    mlflow.entities.Param.side_effect = lambda key, value: SimpleNamespace(key=key, value=value)
    mlflow.entities.Metric.side_effect = lambda key, value, timestamp, step: SimpleNamespace(
        key=key, value=value, timestamp=timestamp, step=step
    )
    comet = Mock()
    monkeypatch.setitem(sys.modules, "mlflow", mlflow)
    monkeypatch.setitem(sys.modules, "comet_ml", comet)
    monkeypatch.setitem(sys.modules, "wandb", Mock())
    return mlflow, comet


def logger_config(tmp_path=None, *, wandb=True, mlflow=True, comet=True, **overrides):
    """A LoggerConfig enabling the chosen backends; keyword overrides replace any field."""
    values = {
        "wandb_exp_name": "run",
        "mlflow_run_name": "run",
        "comet_experiment_name": "run",
        "wandb_project": "project" if wandb else None,
        "mlflow_experiment": "experiment" if mlflow else None,
        "comet_project": "project" if comet else None,
    }
    if tmp_path is not None:
        values["wandb_save_dir"] = str(tmp_path)
    return LoggerConfig(**{**values, **overrides})


def mlflow_client(tracking_sdks):
    return tracking_sdks[0].tracking.MlflowClient.return_value


def comet_experiment(tracking_sdks):
    return tracking_sdks[1].Experiment.return_value


def mlflow_params(client):
    return {
        p.key: p.value
        for call in client.log_batch.call_args_list
        for p in call.kwargs.get("params", [])
    }


@pytest.fixture
def initialize_logging(monkeypatch, run_config, tracking_sdks):
    """Exercise container validation/finalization and the real logger enablement check."""
    monkeypatch.setattr(global_vars, "_GLOBAL_EXPERIMENT_WRITER", None)
    monkeypatch.setattr(global_vars, "safe_get_world_size", lambda: 1)
    # The writer is created only on rank == world_size - 1; pin the rank so the test also
    # passes on non-zero ranks of the 8-process unit-test launch.
    monkeypatch.setattr(global_vars, "safe_get_rank", lambda: 0)
    run_config.train.micro_batch_size = 1

    def initialize(cli_args=()):
        parser = ArgumentParser()
        arguments._add_logging_args(parser)
        run_config.logger = _default_config_from_args(LoggerConfig, parser.parse_args(cli_args))
        run_config.finalize()
        global_vars._set_experiment_writer(Namespace(rank=0))
        return global_vars.get_experiment_writer()

    yield initialize
    global_vars.finish_experiment_logging()


@pytest.mark.parametrize(
    "variable",
    [
        "MLFLOW_EXPERIMENT_NAME",
        "MLFLOW_EXPERIMENT_ID",
        "MLFLOW_RUN_NAME",
        "WANDB_PROJECT",
        "WANDB_NAME",
        "WANDB_ENTITY",
        "WANDB_RUN_ID",
        "WANDB_DIR",
        "WANDB_RESUME",
    ],
)
def test_environment_alone_never_enables_a_backend(monkeypatch, initialize_logging, variable):
    # Shell profiles commonly export these; they must not start tracking on their own.
    monkeypatch.setenv(variable, "1" if variable == "MLFLOW_EXPERIMENT_ID" else "ambient")
    assert initialize_logging() is None


@pytest.mark.parametrize(
    "cli_args,expected_run,select",
    [
        pytest.param(
            ["--mlflow-experiment", "explicit-experiment"],
            "launcher-run",
            "name",
            id="env-run-name",
        ),
        pytest.param(
            ["--mlflow-experiment-id", "42", "--mlflow-run-name", "explicit-run"],
            "explicit-run",
            "id",
            id="explicit-run-name",
        ),
    ],
)
def test_mlflow_selection_and_run_name_precedence(
    monkeypatch, initialize_logging, tracking_sdks, cli_args, expected_run, select
):
    # Experiment selectors from the environment are ignored; the run name is a default.
    monkeypatch.setenv("MLFLOW_EXPERIMENT_NAME", "ignored-name")
    monkeypatch.setenv("MLFLOW_EXPERIMENT_ID", "ignored-id")
    monkeypatch.setenv("MLFLOW_RUN_NAME", "launcher-run")

    initialize_logging(cli_args)

    mlflow, _ = tracking_sdks
    if select == "name":
        mlflow.set_experiment.assert_called_once_with("explicit-experiment")
    else:
        mlflow.set_experiment.assert_called_once_with(experiment_id="42")
    assert mlflow_client(tracking_sdks).create_run.call_args.kwargs["run_name"] == expected_run


@pytest.mark.parametrize(
    "matching_name", [True, False], ids=["same-experiment", "different-experiments"]
)
def test_mlflow_name_and_id_must_agree(initialize_logging, tracking_sdks, matching_name):
    mlflow, _ = tracking_sdks
    client = mlflow.tracking.MlflowClient.return_value
    client.get_experiment.return_value = SimpleNamespace(
        experiment_id="42", name="requested-experiment" if matching_name else "another-experiment"
    )
    args = [
        "--mlflow-experiment",
        "requested-experiment",
        "--mlflow-experiment-id",
        "42",
        "--mlflow-run-name",
        "run",
    ]

    if matching_name:
        initialize_logging(args)
        mlflow.set_experiment.assert_called_once_with(experiment_id="42")
        client.create_run.assert_called_once()
    else:
        with pytest.raises(ValueError, match="name and ID must select the same experiment"):
            initialize_logging(args)
        mlflow.set_experiment.assert_not_called()
        client.create_run.assert_not_called()


def test_logger_validation_reads_environment_without_changing_the_recipe(monkeypatch):
    logger_config = LoggerConfig(mlflow_experiment="recipe-experiment")
    original = asdict(logger_config)
    monkeypatch.setenv("MLFLOW_RUN_NAME", "launcher-run")

    logger_config.validate()
    logger_config.validate()
    assert asdict(logger_config) == original

    assert logger_config.resolved().mlflow_run_name == "launcher-run"
    assert asdict(logger_config) == original
    # The environment is re-read on every use and never pinned into the config.
    monkeypatch.setenv("MLFLOW_RUN_NAME", "later-environment")
    assert logger_config.resolved().mlflow_run_name == "later-environment"
    assert logger_config.mlflow_run_name is None


def test_saved_config_records_environment_values_without_pinning_them(monkeypatch, run_config):
    run_config.logger = logger_config(wandb_entity=None, wandb_run_id=None)
    monkeypatch.setenv("WANDB_ENTITY", "post-training")
    monkeypatch.delenv("WANDB_RUN_ID", raising=False)

    saved = run_config.to_dict(provenance=True)

    assert saved["provenance"]["logger"]["wandb_entity"] == "post-training"
    assert "wandb_run_id" not in saved["provenance"]["logger"]
    # The recipe's own section is untouched, and logging still sees no provenance key.
    assert saved["logger"]["wandb_entity"] is None
    assert "provenance" not in run_config.to_dict()


def test_wandb_environment_fills_only_secondary_settings(
    monkeypatch, initialize_logging, run_config, tmp_path
):
    monkeypatch.setenv("WANDB_PROJECT", "ignored-project")
    monkeypatch.setenv("WANDB_NAME", "ignored-name")
    monkeypatch.setenv("WANDB_ENTITY", "launcher-team")
    monkeypatch.setenv("WANDB_RUN_ID", "existing-run-id")
    monkeypatch.setenv("WANDB_DIR", str(tmp_path / "environment"))
    monkeypatch.setenv("WANDB_RESUME", "must")
    run_config.checkpoint.save = str(tmp_path / "checkpoints")

    writer = initialize_logging(["--wandb-project", "project", "--wandb-exp-name", "run"])

    kwargs = writer.wandb.init.call_args.kwargs
    assert kwargs["project"] == "project"  # WANDB_PROJECT neither enables nor names the project.
    assert kwargs["name"] == "run"  # WANDB_NAME does not define the run.
    assert kwargs["entity"] == "launcher-team"
    assert kwargs["id"] == "existing-run-id"  # Not an ID derived from the display name.
    assert kwargs["dir"] == str(tmp_path / "environment")  # Not checkpoint.save / wandb.
    assert kwargs["resume"] == "must"
    assert kwargs["config"]["logger"]["wandb_entity"] == "launcher-team"


def test_mlflow_metrics_are_chunked_and_flushed(run_config, tracking_sdks):
    run_config.logger = LoggerConfig(mlflow_experiment="experiment", mlflow_run_name="run")
    mlflow, _ = tracking_sdks
    client = mlflow.tracking.MlflowClient.return_value
    writer = ExperimentWriter(run_config)
    writer.log({f"metric{i}": float(i) for i in range(2500)}, 3)
    # The first log_batch call uploads config params at construction; only count metric batches.
    metric_calls = [c for c in client.log_batch.call_args_list if "metrics" in c.kwargs]
    assert [len(c.kwargs["metrics"]) for c in metric_calls] == [1000, 1000, 500]
    assert all(c.kwargs["synchronous"] is False for c in metric_calls)
    writer.finish()
    mlflow.flush_async_logging.assert_called_once_with()


@pytest.mark.parametrize("enabled", [True, False])
def test_system_metrics_follow_the_logger_setting(run_config, tracking_sdks, monkeypatch, enabled):
    monitor_module = Mock()
    monkeypatch.setitem(sys.modules, "mlflow.system_metrics", Mock())
    monkeypatch.setitem(sys.modules, "mlflow.system_metrics.system_metrics_monitor", monitor_module)
    run_config.logger = logger_config(wandb=False, log_system_metrics=enabled)
    writer = ExperimentWriter(run_config)
    assert tracking_sdks[1].Experiment.call_args.kwargs["log_env_gpu"] is enabled
    monitor = monitor_module.SystemMetricsMonitor.return_value
    if enabled:
        monitor_module.SystemMetricsMonitor.assert_called_once_with("run-id", resume_logging=False)
        monitor.start.assert_called_once_with()
    writer.finish()
    if enabled:
        monitor.finish.assert_called_once_with()
    else:
        monitor_module.SystemMetricsMonitor.assert_not_called()


@pytest.mark.parametrize(
    "scenario, expected_resume", [("resume", True), ("attach", True), ("monitored", None)]
)
def test_mlflow_system_sampler_follows_run_state(
    run_config, tracking_sdks, monkeypatch, scenario, expected_resume
):
    mlflow, _ = tracking_sdks
    monitor_module = Mock()
    monkeypatch.setitem(sys.modules, "mlflow.system_metrics", Mock())
    monkeypatch.setitem(sys.modules, "mlflow.system_metrics.system_metrics_monitor", monitor_module)
    run_config.logger = logger_config(
        wandb=False,
        comet=False,
        log_system_metrics=True,
        mlflow_run_id="run-id" if scenario == "resume" else None,
    )
    if scenario != "resume":
        mlflow.active_run.return_value = SimpleNamespace(info=SimpleNamespace(run_id="run-id"))
    mlflow.tracking.fluent.run_id_to_system_metrics_monitor = (
        {"run-id": Mock()} if scenario == "monitored" else {}
    )
    writer = ExperimentWriter(run_config)
    writer.finish()
    if expected_resume is None:
        monitor_module.SystemMetricsMonitor.assert_not_called()
    else:
        monitor_module.SystemMetricsMonitor.assert_called_once_with(
            "run-id", resume_logging=expected_resume
        )


def test_wandb_requires_an_experiment_name(monkeypatch, run_config):
    monkeypatch.setenv("WANDB_NAME", "ignored-environment-name")
    logger_config = LoggerConfig(wandb_project="project")
    with pytest.raises(ValueError, match="wandb_exp_name"):
        logger_config.validate()
    run_config.logger = logger_config
    with pytest.raises(ValueError, match="experiment name"):
        ExperimentWriter(run_config)
    LoggerConfig(wandb_project="project", wandb_exp_name="run").validate()


def test_explicit_wandb_settings_override_environment(monkeypatch, initialize_logging, tmp_path):
    for variable in ("WANDB_ENTITY", "WANDB_RUN_ID", "WANDB_DIR"):
        monkeypatch.setenv(variable, "ignored-environment")
    monkeypatch.setenv("WANDB_RESUME", "must")

    writer = initialize_logging(
        [
            "--wandb-project",
            "explicit-project",
            "--wandb-exp-name",
            "explicit-run",
            "--wandb-entity",
            "explicit-team",
            "--wandb-run-id",
            "explicit-id",
            "--wandb-save-dir",
            str(tmp_path),
            "--wandb-resume",
            "allow",
        ]
    )

    kwargs = writer.wandb.init.call_args.kwargs
    assert kwargs["project"] == "explicit-project"
    assert kwargs["name"] == "explicit-run"
    assert kwargs["entity"] == "explicit-team"
    assert kwargs["id"] == "explicit-id"
    assert kwargs["dir"] == str(tmp_path)
    assert kwargs["resume"] == "allow"


def test_no_config_or_environment_leaves_all_experiment_backends_disabled(
    initialize_logging, tracking_sdks
):
    assert initialize_logging() is None

    mlflow, comet = tracking_sdks
    sys.modules["wandb"].init.assert_not_called()
    mlflow.tracking.MlflowClient.assert_not_called()
    comet.Experiment.assert_not_called()


@pytest.fixture
def experiment_writer(run_config, tracking_sdks, tmp_path):
    run_config.logger = logger_config(
        tmp_path,
        mlflow_tracking_uri="https://tracking.example",
        mlflow_tags={"team": "training"},
        comet_workspace="workspace",
        comet_tags=["training"],
    )
    writer = ExperimentWriter(run_config)
    yield writer
    writer.finish()


def test_cli_config_initializes_backends(monkeypatch, run_config, tracking_sdks):
    parser = ArgumentParser()
    arguments._add_logging_args(parser)
    args = parser.parse_args(
        [
            "--mlflow-experiment",
            "experiment",
            "--mlflow-run-name",
            "run",
            "--mlflow-tags",
            '{"team": "training"}',
            "--comet-project",
            "project",
            "--comet-experiment-name",
            "run",
            "--comet-tags",
            "training",
            "sft",
        ]
    )
    run_config.logger = _default_config_from_args(LoggerConfig, args)
    run_config.logger.validate()
    mlflow, comet = tracking_sdks
    writer = ExperimentWriter(run_config)
    try:
        mlflow.set_experiment.assert_called_once_with("experiment")
        assert mlflow.tracking.MlflowClient.return_value.create_run.call_args.kwargs["tags"] == {
            "team": "training"
        }
        comet.Experiment.return_value.add_tags.assert_called_once_with(["training", "sft"])
        writer.checkpoint_saved("/checkpoint", 7)
        mlflow.tracking.MlflowClient.return_value.log_artifacts.assert_not_called()
    finally:
        writer.finish()


@pytest.mark.parametrize(
    "wandb_enabled,mlflow_enabled,comet_enabled", list(product([False, True], repeat=3))
)
@pytest.mark.parametrize("rank", [0, 1])
def test_runtime_service_is_optional_and_last_rank_only(
    monkeypatch,
    run_config,
    tracking_sdks,
    tmp_path,
    wandb_enabled,
    mlflow_enabled,
    comet_enabled,
    rank,
):
    run_config.logger = logger_config(
        tmp_path, wandb=wandb_enabled, mlflow=mlflow_enabled, comet=comet_enabled
    )
    wandb = sys.modules["wandb"]
    monkeypatch.setitem(sys.modules, "wandb", wandb)
    monkeypatch.setattr(global_vars, "_GLOBAL_EXPERIMENT_WRITER", None)
    monkeypatch.setattr(global_vars, "safe_get_world_size", lambda: 2)
    monkeypatch.setattr(global_vars, "safe_get_rank", lambda: rank)
    try:
        global_vars._set_experiment_writer(Namespace(rank=rank))
        assert wandb.init.call_count == int(wandb_enabled and rank == 1)
        assert tracking_sdks[0].tracking.MlflowClient.call_count == int(
            mlflow_enabled and rank == 1
        )
        assert tracking_sdks[1].Experiment.call_count == int(comet_enabled and rank == 1)
        assert (global_vars.get_experiment_writer() is not None) == (
            (wandb_enabled or mlflow_enabled or comet_enabled) and rank == 1
        )
    finally:
        global_vars.finish_experiment_logging()


@pytest.mark.parametrize("backend", ["wandb", "mlflow", "comet_ml"])
def test_enabled_backend_requires_sdk(monkeypatch, run_config, backend):
    run_config.logger = logger_config(
        wandb=backend == "wandb", mlflow=backend == "mlflow", comet=backend == "comet_ml"
    )
    monkeypatch.setitem(sys.modules, backend, None)
    with pytest.raises(ImportError, match="pip install"):
        ExperimentWriter(run_config)


@pytest.mark.parametrize("explicit_id", [None, "original-run-id"])
@pytest.mark.parametrize("directory", ["configured", "checkpoint", "unset"])
def test_wandb_initialization_preserves_run_identity(
    run_config, tracking_sdks, tmp_path, explicit_id, directory
):
    run_config.logger = LoggerConfig(
        wandb_project="project",
        wandb_exp_name="runs/trial:one",
        wandb_run_id=explicit_id,
        wandb_save_dir=str(tmp_path / "configured") if directory == "configured" else None,
    )
    run_config.checkpoint.save = str(tmp_path) if directory == "checkpoint" else None
    writer = ExperimentWriter(run_config)
    try:
        kwargs = writer.wandb.init.call_args.kwargs
        assert kwargs["id"] == (explicit_id or "runs-trial-one")
        assert kwargs["name"] == "runs/trial:one"
        assert kwargs["resume"] == "allow"
        assert (
            kwargs["dir"]
            == {
                "configured": str(tmp_path / "configured"),
                "checkpoint": str(tmp_path / "wandb"),
                "unset": None,
            }[directory]
        )
    finally:
        writer.finish()


@pytest.mark.parametrize("failed_backend", ["mlflow", "comet"])
def test_initialization_failure_closes_started_backends(
    run_config, tracking_sdks, tmp_path, failed_backend
):
    run_config.logger = logger_config(tmp_path, mlflow_run_name=None)
    mlflow, comet = tracking_sdks
    failing_call = mlflow.set_experiment if failed_backend == "mlflow" else comet.Experiment
    error = RuntimeError("backend initialization failed")
    failing_call.side_effect = error
    with pytest.raises(RuntimeError) as raised:
        ExperimentWriter(run_config)
    assert raised.value is error
    sys.modules["wandb"].finish.assert_called_once_with(exit_code=1)
    client = mlflow.tracking.MlflowClient.return_value
    if failed_backend == "comet":
        client.set_terminated.assert_called_once_with("run-id", status="FAILED")
    else:
        client.set_terminated.assert_not_called()
        comet.Experiment.assert_not_called()


def test_backends_log_structured_config(monkeypatch, run_config, tracking_sdks, tmp_path):
    class BrokenText:
        def __str__(self):
            raise TypeError("cannot stringify")

    run_config.logger = logger_config(tmp_path, mlflow_run_name=None)
    monkeypatch.setattr(
        run_config,
        "to_dict",
        lambda: {
            "model": {"dtype": torch.bfloat16, "options": BrokenText(), "layers": {0: 32}},
            "logger": {"mlflow_tracking_uri": "private-uri", "log_interval": 17},
            "services": [{"api_key": "private-key", "enabled": True}],
        },
    )
    writer = ExperimentWriter(run_config)
    try:
        expected = {
            "model": {"dtype": "torch.bfloat16", "options": "<BrokenText>", "layers": {"0": 32}},
            "logger": {
                "log_interval": 17,
                **{
                    name: getattr(run_config.logger.resolved(), name)
                    for name in run_config.logger._environment_defaults()
                },
            },
            "services": [{"enabled": True}],
        }
        assert writer.wandb.init.call_args.kwargs["config"] == expected
        comet_experiment(tracking_sdks).log_parameters.assert_called_once_with(expected)
        env_default_params = {
            f"logger.{name}" for name in run_config.logger._environment_defaults()
        }
        params = {
            key: value
            for key, value in mlflow_params(writer.mlflow).items()
            if key not in env_default_params
        }
        assert params == {
            "model.dtype": "torch.bfloat16",
            "model.options": "<BrokenText>",
            "model.layers.0": "32",
            "logger.log_interval": "17",
            "services": "[{'enabled': True}]",
        }
    finally:
        writer.finish()


def test_scalar_fanout_and_timer_interface(experiment_writer, tracking_sdks, monkeypatch):
    mlflow, comet = tracking_sdks
    metrics = {"loss[layer=0]": torch.tensor(1.5)}
    experiment_writer.log(metrics, step=7)
    experiment_writer.wandb.log.assert_called_once_with(metrics, 7)
    assert_mlflow_metric(mlflow, "loss_layer_0_", 1.5, 7)
    comet.Experiment.return_value.log_metrics.assert_called_once_with(
        {"loss[layer=0]": 1.5}, step=7
    )
    timers = Timers(0, "minmax")
    monkeypatch.setattr(timers, "_get_global_min_max_time", lambda *a: {"forward": (1.0, 2.0)})
    timers.write(["forward"], experiment_writer, iteration=8)
    assert_mlflow_metric(mlflow, "forward-time", 2.0, 8)
    comet.Experiment.return_value.log_metrics.assert_called_with({"forward-time": 2.0}, step=8)


@pytest.mark.parametrize(
    "wandb_enabled,mlflow_enabled,comet_enabled", list(product([False, True], repeat=3))
)
@pytest.mark.parametrize("mode", ["training", "evaluation", "standalone_evaluation", "inference"])
def test_scalar_logging_with_independent_backend_selection(
    run_config, tracking_sdks, tmp_path, wandb_enabled, mlflow_enabled, comet_enabled, mode
):
    run_config.logger = logger_config(
        tmp_path, wandb=wandb_enabled, mlflow=mlflow_enabled, comet=comet_enabled
    )
    wandb = sys.modules["wandb"]
    client = mlflow_client(tracking_sdks)
    comet = comet_experiment(tracking_sdks)
    writer = ExperimentWriter(run_config)
    try:
        client.log_batch.reset_mock()
        metrics = {"loss[layer=0]": torch.tensor(1.5)}
        expected = {"loss[layer=0]": 1.5}
        if mode == "inference":
            metrics["inference/inference_step"] = 7
            expected["inference/inference_step"] = 7.0
            emit = lambda: writer.log_inference(metrics)
        elif mode == "standalone_evaluation":
            expected = {"eval_only/loss[layer=0]": 1.5, "eval_checkpoint_iter": 7.0}
            emit = lambda: writer.log_evaluation(metrics, 7, standalone=True)
        elif mode == "evaluation":
            emit = lambda: writer.log_evaluation(metrics, 7)
        else:
            emit = lambda: writer.log(metrics, 7)

        emit()
        # Closing the writer must suppress all subsequent scalar delivery.
        writer.finish()
        emit()
        if wandb_enabled and mode == "inference":
            # Inference has its own W&B run, so its step cannot disturb the training run.
            wandb.log.assert_not_called()
            inference_run = wandb.init.return_value
            # The inference counter is a custom metric and can restart between trials.
            inference_run.log.assert_called_once_with(expected)
            assert all(type(v) is float for v in inference_run.log.call_args.args[0].values())
        elif wandb_enabled:
            if mode == "standalone_evaluation":
                wandb.log.assert_called_once_with(expected, commit=True)
            else:
                wandb.log.assert_called_once_with(expected, 7)
            assert all(type(value) is float for value in wandb.log.call_args.args[0].values())
        else:
            wandb.log.assert_not_called()
        if mlflow_enabled:
            client.log_batch.assert_called_once()
            batch = client.log_batch.call_args
            assert batch.args == ("run-id",)
            assert batch.kwargs["synchronous"] is False
            assert {(m.key, m.value, m.step) for m in batch.kwargs["metrics"]} == {
                (name.replace("[", "_").replace("=", "_").replace("]", "_"), value, 7)
                for name, value in expected.items()
            }
        else:
            client.log_batch.assert_not_called()
        if comet_enabled:
            comet.log_metrics.assert_called_once_with(expected, step=7)
        else:
            comet.log_metrics.assert_not_called()
        assert isinstance(metrics["loss[layer=0]"], torch.Tensor)
    finally:
        writer.finish()


def test_checkpoint_reporting_and_idempotent_shutdown(experiment_writer, tracking_sdks, tmp_path):
    mlflow, comet = tracking_sdks
    experiment_writer.checkpoint_saved(str(tmp_path), 7)
    mlflow.tracking.MlflowClient.return_value.set_tag.assert_any_call(
        "run-id", "last_saved_checkpoint", str(tmp_path)
    )
    mlflow.tracking.MlflowClient.return_value.set_tag.assert_any_call(
        "run-id", "last_saved_iteration", 7
    )
    experiment_writer.wandb.config.update.assert_called_once_with(
        {"last_saved_checkpoint": str(tmp_path), "last_saved_iteration": 7}, allow_val_change=True
    )
    comet.Experiment.return_value.log_other.assert_any_call("last_saved_iteration", 7)
    experiment_writer.checkpoint_loaded("msc://store/checkpoint", "msc://store")
    mlflow.tracking.MlflowClient.return_value.set_tag.assert_any_call(
        "run-id", "last_loaded_checkpoint", "msc://store/checkpoint"
    )
    mlflow.tracking.MlflowClient.return_value.set_tag.side_effect = RuntimeError(
        "tracking service unavailable"
    )
    # A reporting failure must not interrupt checkpoint finalization or other backends.
    experiment_writer.checkpoint_saved(str(tmp_path), 8)
    comet.Experiment.return_value.log_other.assert_any_call("last_saved_iteration", 8)
    mlflow.tracking.MlflowClient.return_value.log_artifacts.assert_not_called()
    experiment_writer.finish("KILLED")
    experiment_writer.finish()
    mlflow.tracking.MlflowClient.return_value.set_terminated.assert_called_once_with(
        "run-id", status="KILLED"
    )
    experiment_writer.wandb.finish.assert_called_once_with(exit_code=1)
    comet.Experiment.return_value.end.assert_called_once()


@pytest.mark.parametrize("wandb_enabled", [False, True])
def test_media_uses_shared_writer_without_sending_objects_as_scalars(
    run_config, tracking_sdks, tmp_path, wandb_enabled
):
    run_config.logger = logger_config(tmp_path, wandb=wandb_enabled, mlflow_run_name=None)
    wandb = sys.modules["wandb"]
    writer = ExperimentWriter(run_config)
    client = mlflow_client(tracking_sdks)
    client.log_batch.reset_mock()
    try:
        assert writer.supports_media == wandb_enabled
        table = writer.table(columns=["reward"], data=[[1.0], [2.0]])
        histogram = writer.histogram(table, "reward", "Rewards")
        writer.log_media({"table": table, "histogram": histogram}, step=7)
        writer.finish()
        assert not writer.supports_media
        assert writer.table(columns=["reward"], data=[]) is None
        assert writer.histogram(table, "reward", "Rewards") is None
        writer.log_media({"table": table}, step=8)
        if wandb_enabled:
            wandb.Table.assert_called_once_with(columns=["reward"], data=[[1.0], [2.0]])
            wandb.plot.histogram.assert_called_once_with(table, "reward", "Rewards")
            wandb.log.assert_called_once_with({"table": table, "histogram": histogram}, step=7)
        else:
            assert table is None and histogram is None
            wandb.Table.assert_not_called()
            wandb.plot.histogram.assert_not_called()
            wandb.log.assert_not_called()
        client.log_batch.assert_not_called()
        comet_experiment(tracking_sdks).log_metrics.assert_not_called()
    finally:
        writer.finish()


@pytest.mark.parametrize("external_run", [False, True])
def test_mlflow_resume_keeps_original_parameters(run_config, tracking_sdks, external_run):
    mlflow, _ = tracking_sdks
    run_config.logger = LoggerConfig(
        mlflow_experiment="experiment", mlflow_run_name="run", mlflow_run_id="run-id"
    )
    mlflow.tracking.MlflowClient.return_value.get_run.return_value.data.params = {
        "logger.mlflow_run_name": "original"
    }
    if external_run:
        mlflow.active_run.return_value = SimpleNamespace(info=SimpleNamespace(run_id="run-id"))
    writer = ExperimentWriter(run_config)
    writer.finish()
    client = mlflow.tracking.MlflowClient.return_value
    params = mlflow_params(client)
    assert "logger.mlflow_run_name" not in params
    assert "logger.mlflow_tracking_uri" not in params
    assert client.update_run.call_count == int(not external_run)
    assert client.set_terminated.call_count == int(not external_run)


def test_uncaught_exception_marks_runs_failed(monkeypatch, run_config, tracking_sdks):
    previous = Mock()
    monkeypatch.setattr(sys, "excepthook", previous)
    run_config.logger = LoggerConfig(comet_project="project", comet_experiment_name="run")
    writer = ExperimentWriter(run_config)
    error = RuntimeError("training failed")
    sys.excepthook(type(error), error, None)
    assert sys.excepthook is previous
    previous.assert_called_once_with(type(error), error, None)
    comet_experiment(tracking_sdks).log_other.assert_called_with("training_status", "FAILED")
    comet_experiment(tracking_sdks).end.assert_called_once()
    writer.finish()


def test_exit_hook_marks_other_backends_killed_but_leaves_wandb_to_itself(
    monkeypatch, run_config, tracking_sdks, tmp_path
):
    registered, unregistered = [], []
    monkeypatch.setattr("atexit.register", lambda func, *a, **k: registered.append(func))
    monkeypatch.setattr("atexit.unregister", lambda func: unregistered.append(func))
    run_config.logger = LoggerConfig(
        wandb_project="project",
        wandb_exp_name="run",
        wandb_save_dir=str(tmp_path),
        comet_project="project",
        comet_experiment_name="run",
    )
    writer = ExperimentWriter(run_config)
    assert len(registered) == 1

    registered[0]()

    # W&B's own exit handler runs after ours, so the run must not be closed (or failed) here.
    sys.modules["wandb"].finish.assert_not_called()
    comet = comet_experiment(tracking_sdks)
    comet.log_other.assert_called_with("training_status", "KILLED")
    comet.end.assert_called_once()
    assert unregistered == registered
    writer.finish()
    sys.modules["wandb"].finish.assert_not_called()


def test_get_wandb_writer_is_deprecated_but_still_importable(monkeypatch):
    from megatron.training import get_wandb_writer

    assert get_wandb_writer is global_vars.get_wandb_writer
    wandb = object()
    for writer, expected in (
        (SimpleNamespace(wandb=wandb), wandb),
        (SimpleNamespace(wandb=None), None),
        (None, None),
    ):
        monkeypatch.setattr(global_vars, "_GLOBAL_EXPERIMENT_WRITER", writer, raising=False)
        with pytest.warns(DeprecationWarning, match="get_experiment_writer"):
            assert get_wandb_writer() is expected


def test_config_parameters_accept_mapping_keys(run_config, tracking_sdks, monkeypatch):
    run_config.logger = LoggerConfig(mlflow_experiment="experiment", mlflow_run_name="run")
    monkeypatch.setattr(
        run_config,
        "to_dict",
        lambda: {"layers": {0: {"pattern[*]": "value"}}, "api_key": "not-a-real-secret"},
    )
    writer = ExperimentWriter(run_config)
    try:
        params = mlflow_client(tracking_sdks).log_batch.call_args.kwargs["params"]
        assert [(p.key, p.value) for p in params] == [("layers.0.pattern___", "value")]
    finally:
        writer.finish()


@pytest.fixture
def training_log_env(monkeypatch, run_config, experiment_writer):
    parser = ArgumentParser()
    arguments.add_megatron_arguments(parser)
    args = parser.parse_args(["--micro-batch-size", "1"])
    args.data_parallel_size = args.world_size = args.gtp_weight_remat_size = 1
    args.dsa_indexer_loss_coeff = None
    run_config.logger.log_interval = 100
    run_config.logger.tensorboard_log_interval = 1
    run_config.train.micro_batch_size = 1
    run_config.validation.eval_iters = 1
    monkeypatch.setattr(training, "get_args", lambda: args)
    train_state = TrainState(do_train=True)
    monkeypatch.setattr(training, "get_train_state", lambda: train_state)
    monkeypatch.setattr(training, "get_timers", Mock())
    monkeypatch.setattr(training, "get_experiment_writer", lambda: experiment_writer)
    monkeypatch.setattr(training, "get_num_microbatches", lambda: 1)
    monkeypatch.setattr(training, "one_logger_utils", Mock())
    monkeypatch.setattr(training, "reduce_max_stat_across_model_parallel_group", lambda x, **kw: x)
    monkeypatch.setattr(training, "is_last_rank", lambda: True)
    for getter in ("get_one_logger", "get_energy_monitor", "get_telemetry"):
        monkeypatch.setattr(training, getter, lambda: None)
    return train_state


@pytest.mark.parametrize("tensorboard_enabled", [False, True])
@pytest.mark.parametrize("write_to_tensorboard", [False, True])
@pytest.mark.parametrize(
    "do_train,skip_train,validation_name",
    [(True, False, None), (True, True, "heldout"), (False, False, None)],
)
def test_training_and_evaluation_log_without_tensorboard(
    monkeypatch,
    run_config,
    experiment_writer,
    tracking_sdks,
    training_log_env,
    tensorboard_enabled,
    write_to_tensorboard,
    do_train,
    skip_train,
    validation_name,
):
    tensorboard_writer = Mock() if tensorboard_enabled else None
    monkeypatch.setattr(training, "get_tensorboard_writer", lambda: tensorboard_writer)
    training.training_log(
        {"lm loss": torch.tensor(1.5)}, {}, 0.01, 99, 1.0, False, 0, None, None, None, None
    )
    mlflow, comet = tracking_sdks
    assert_mlflow_metric(mlflow, "lm loss", 1.5, 99)
    comet.Experiment.return_value.log_metrics.assert_any_call({"learning-rate": 0.01}, step=99)
    monkeypatch.setattr(
        training, "evaluate", lambda *a, **kw: ({"lm loss": torch.tensor(2.0)}, None, False)
    )
    if tensorboard_writer is not None:
        tensorboard_writer.add_scalar.assert_any_call("lm loss", torch.tensor(1.5), 99)
        tensorboard_writer.reset_mock()
    experiment_writer.wandb.log.assert_any_call({"lm loss": torch.tensor(1.5)}, 99)
    experiment_writer.wandb.log.reset_mock()
    training_log_env.do_train = do_train
    run_config.validation.skip_train = skip_train
    if validation_name:
        run_config.validation.multiple_validation_sets = True
        run_config.validation.validation_set_names = [validation_name]
        run_config.validation.eval_iters = [1]
    training.evaluate_and_print_results(
        "test",
        None,
        [None] if validation_name else None,
        [],
        7,
        None,
        None,
        write_to_tensorboard=write_to_tensorboard,
    )
    metric = "lm loss validation" + (f"-{validation_name}" if validation_name else "")
    if skip_train or not do_train:
        metric = f"eval_only/{metric}"
        values = {"eval_checkpoint_iter": 7, metric: 2.0}
        experiment_writer.wandb.log.assert_called_once_with(values, commit=True)
    else:
        values = {metric: 2.0}
        experiment_writer.wandb.log.assert_called_once_with(values, 7)
    if tensorboard_writer is not None:
        assert bool(tensorboard_writer.add_scalar.call_count) == write_to_tensorboard
    assert_mlflow_metric(mlflow, metric, 2.0, 7)
    comet.Experiment.return_value.log_metrics.assert_any_call(values, step=7)


@pytest.mark.parametrize("tensorboard_enabled", [False, True])
@pytest.mark.parametrize("packing", [False, True])
def test_rl_collection_metrics_without_tensorboard(
    monkeypatch,
    run_config,
    experiment_writer,
    tracking_sdks,
    training_log_env,
    tensorboard_enabled,
    packing,
):
    tensorboard_writer = Mock() if tensorboard_enabled else None
    for module in (training, rl_callbacks):
        monkeypatch.setattr(module, "get_tensorboard_writer", lambda: tensorboard_writer)
        monkeypatch.setattr(module, "get_experiment_writer", lambda: experiment_writer)
        monkeypatch.setattr(module, "get_train_state", lambda: training_log_env)
    monkeypatch.setattr(
        rl_utils, "get_rl_runtime_state", lambda: SimpleNamespace(consumed_train_bins=7)
    )
    monkeypatch.setattr(
        "megatron.rl.sequence_packing_utils.mpu.get_data_parallel_world_size", lambda: 4
    )
    monkeypatch.setattr("megatron.rl.sequence_packing_utils.get_num_microbatches", lambda: 3)
    run_config.logger.tensorboard_log_interval = 3
    callback = RLLoggingCallback(
        RLConfig(
            grpo_prompts_per_step=4,
            grpo_group_size=3,
            grpo_iterations=2,
            rl_use_sequence_packing=packing,
        ),
        micro_batch_size=2,
        global_batch_size=6,
        save_dir=None,
    )
    for iteration in (8, 9):
        training_log_env.iteration = iteration
        training.training_log(
            {},
            {},
            0.01,
            iteration,
            1.0,
            False,
            0,
            None,
            None,
            None,
            None,
            callback_manager=[callback],
        )
        if iteration == 8:
            experiment_writer.wandb.log.assert_not_called()
            comet_experiment(tracking_sdks).log_metrics.assert_not_called()
            if tensorboard_writer is not None:
                tensorboard_writer.add_scalar.assert_not_called()

    expected = {"grpo_collection_iteration": 2}
    if packing:
        expected.update({"consumed-bins": 7, "bin-batch-size": 24})
    for key, value in expected.items():
        wandb_values = [c for c in experiment_writer.wandb.log.call_args_list if key in c.args[0]]
        assert len(wandb_values) == 1
        assert wandb_values[0].args[0][key] == value
        assert wandb_values[0].args[1] == 9
        comet_values = [
            c
            for c in comet_experiment(tracking_sdks).log_metrics.call_args_list
            if key in c.args[0]
        ]
        assert len(comet_values) == 1
        assert comet_values[0].args[0][key] == value
        assert comet_values[0].kwargs["step"] == 9
        metrics = [
            (m.value, m.step)
            for c in mlflow_client(tracking_sdks).log_batch.call_args_list
            for m in c.kwargs.get("metrics", [])
            if m.key == key
        ]
        assert metrics == [(value, 9)]
        if tensorboard_writer is not None:
            scalars = [
                c.args for c in tensorboard_writer.add_scalar.call_args_list if c.args[0] == key
            ]
            assert scalars == [(key, value, 9)]


def assert_mlflow_metric(mlflow, key, value, step):
    metrics = [
        (m.key, m.value, m.step)
        for batch in mlflow.tracking.MlflowClient.return_value.log_batch.call_args_list
        for m in batch.kwargs.get("metrics", [])
    ]
    assert (key, value, step) in metrics


def test_finish_from_another_thread_uses_owned_run(experiment_writer, tracking_sdks):
    thread = Thread(target=experiment_writer.finish, args=("FAILED",))
    thread.start()
    thread.join(timeout=5)
    assert not thread.is_alive()
    mlflow_client(tracking_sdks).set_terminated.assert_called_once_with("run-id", status="FAILED")
    experiment_writer.wandb.finish.assert_called_once_with(exit_code=1)
    # No fluent active-run stack is created on the training thread.
    tracking_sdks[0].start_run.assert_not_called()


@pytest.mark.parametrize(
    "error,status",
    [
        (SystemExit(1), "FAILED"),
        (SystemExit("missing checkpoint"), "FAILED"),
        (SystemExit(0), "KILLED"),
        (KeyboardInterrupt(), "KILLED"),
        (RuntimeError("training failed"), "FAILED"),
    ],
)
@pytest.mark.parametrize("failure_stage", ["validation", "initialization"])
def test_training_boundary_records_failed_attempt(
    monkeypatch, experiment_writer, tracking_sdks, error, status, failure_stage
):
    monkeypatch.setattr(global_vars, "_GLOBAL_EXPERIMENT_WRITER", experiment_writer)
    cfg = Mock()
    initialize = Mock(side_effect=error)
    monkeypatch.setattr(training, "initialize_megatron", initialize)
    monkeypatch.setattr(training.ft_integration, "setup", Mock())
    if failure_stage == "validation":
        cfg.validate.side_effect = error

    with pytest.raises(type(error)) as raised:
        training.pretrain(cfg, None, None, None)
    assert raised.value is error
    assert initialize.call_count == int(failure_stage == "initialization")
    mlflow_client(tracking_sdks).set_terminated.assert_called_once_with("run-id", status=status)
    comet_experiment(tracking_sdks).log_other.assert_called_with("training_status", status)
    experiment_writer.wandb.finish.assert_called_once_with(exit_code=1)


def test_mutable_metadata_reaches_all_backends(experiment_writer, tracking_sdks):
    experiment_writer.log_metadata({"slurm_job_name": "resumed-job"})
    experiment_writer.wandb.config.update.assert_called_once_with(
        {"slurm_job_name": "resumed-job"}, allow_val_change=True
    )
    mlflow_client(tracking_sdks).set_tag.assert_any_call("run-id", "slurm_job_name", "resumed-job")
    comet_experiment(tracking_sdks).log_other.assert_called_with("slurm_job_name", "resumed-job")


@pytest.mark.parametrize("standalone", [False, True])
def test_evaluation_steps_reach_all_backends(experiment_writer, tracking_sdks, standalone):
    experiment_writer.log_evaluation({"reward": 1.5}, 7, standalone=standalone)
    key = "eval_only/reward" if standalone else "reward"
    assert_mlflow_metric(tracking_sdks[0], key, 1.5, 7)
    values = {key: 1.5}
    if standalone:
        values["eval_checkpoint_iter"] = 7
        experiment_writer.wandb.define_metric.assert_called_once_with(
            "eval_only/*", step_metric="eval_checkpoint_iter"
        )
        experiment_writer.wandb.log.assert_called_once_with(values, commit=True)
    else:
        experiment_writer.wandb.log.assert_called_once_with(values, 7)
    comet_experiment(tracking_sdks).log_metrics.assert_called_once_with(values, step=7)


def test_inference_axis_and_resume_reach_all_backends(experiment_writer, tracking_sdks):
    experiment_writer.wandb.Api.return_value.run.return_value.scan_history.return_value = [
        {"inference/inference_step": 9},
        {"inference/inference_step": 3},
    ]
    mlflow_client(tracking_sdks).get_metric_history.return_value = [
        SimpleNamespace(value=12),
        SimpleNamespace(value=4),
    ]
    assert experiment_writer.start_inference_logging() == 12
    metrics = {"inference/inference_step": 13, "inference/active_request_count": 2}
    experiment_writer.log_inference(metrics)
    experiment_writer.wandb.init.return_value.log.assert_called_once_with(
        {name: float(value) for name, value in metrics.items()}
    )
    experiment_writer.wandb.log.assert_not_called()
    assert_mlflow_metric(tracking_sdks[0], "inference/active_request_count", 2, 13)
    comet_experiment(tracking_sdks).log_metrics.assert_called_once_with(metrics, step=13)


def test_inference_and_training_log_to_separate_wandb_runs(experiment_writer):
    """Inference steps must not advance the training run, or W&B drops training metrics."""
    wandb = experiment_writer.wandb
    wandb.init.reset_mock()
    experiment_writer.log_inference({"inference/inference_step": 40, "inference/latency": 1.0})
    experiment_writer.log({"loss": 2.0}, step=3)  # Lower than the inference step.

    assert wandb.init.call_count == 1  # One extra run, created on first use.
    kwargs = wandb.init.call_args.kwargs
    assert kwargs["id"] == "run-inference"
    assert kwargs["name"] == "run-inference"
    assert kwargs["group"] == "run"
    assert kwargs["reinit"] == "create_new"
    wandb.log.assert_called_once_with({"loss": 2.0}, 3)  # Never committed out of order.
    wandb.init.return_value.log.assert_called_once_with(
        {"inference/inference_step": 40.0, "inference/latency": 1.0}
    )

    experiment_writer.finish()
    assert wandb.init.return_value.finish.call_count == 1
    wandb.finish.assert_called_once_with(exit_code=0)


def test_inference_wandb_steps_survive_engine_resets(experiment_writer):
    """--inference-repeat-n restarts the engine's step count; W&B must not see steps go back."""
    run = experiment_writer.wandb.init.return_value
    for step in (1, 2, 1, 2):  # Two consecutive trials, each counting from one.
        experiment_writer.log_inference(
            {"inference/inference_step": step, "inference/latency": 1.0}
        )

    run.define_metric.assert_called_once_with("inference/*", step_metric="inference/inference_step")
    assert run.log.call_count == 4
    assert all("step" not in call.kwargs for call in run.log.call_args_list)


def test_failed_inference_run_never_falls_back_to_the_training_run(experiment_writer):
    wandb = experiment_writer.wandb
    wandb.init.side_effect = RuntimeError("old wandb has no reinit='create_new'")
    experiment_writer.log_inference({"inference/inference_step": 1, "inference/latency": 1.0})
    experiment_writer.log_inference({"inference/inference_step": 2, "inference/latency": 1.0})

    wandb.log.assert_not_called()
    assert wandb.init.call_count == 2  # The writer's own init, then one failed attempt only.


def test_keyboard_interrupt_in_one_backend_does_not_skip_the_others(
    experiment_writer, tracking_sdks
):
    experiment_writer.wandb.finish.side_effect = KeyboardInterrupt
    experiment_writer.finish("FAILED")

    mlflow_client(tracking_sdks).set_terminated.assert_called_once_with("run-id", status="FAILED")
    comet_experiment(tracking_sdks).end.assert_called_once_with()


def test_stuck_wandb_finish_is_abandoned_after_a_timeout(
    monkeypatch, experiment_writer, tracking_sdks
):
    from threading import Event

    from megatron.training.logging import experiment_writer as writer_module

    release = Event()
    experiment_writer.wandb.finish.side_effect = lambda **_: release.wait(10)
    monkeypatch.setattr(writer_module, "_WANDB_FINISH_TIMEOUT_S", 0.05)
    try:
        experiment_writer.finish()
    finally:
        release.set()

    mlflow_client(tracking_sdks).set_terminated.assert_called_once_with("run-id", status="FINISHED")
