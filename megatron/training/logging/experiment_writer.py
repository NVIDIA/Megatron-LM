# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Optional experiment backends for the training loop's scalar writer interface.

Implements Bridge's MLflow/Comet behavior against MLM's runtime services.
Reference: NVIDIA-NeMo/Megatron-Bridge, revision
6bfaf4b007fe0db2b3b2267815fa402b0eb9ffd1, src/megatron/bridge/training/state.py
and utils/{mlflow,comet}_utils.py (Apache-2.0). Independently implemented here.
"""

import atexit
import functools
import logging
import os
import re
import sys
import time
from threading import Lock, Thread
from typing import Any

from megatron.training.config.container import serialize_config_for_logging

logger = logging.getLogger(__name__)

# MLflow's server-side limit on metrics per log_batch call.
_MLFLOW_MAX_METRICS_PER_BATCH = 1000

# wandb.finish() waits for the final upload with no timeout of its own, so it runs in a
# thread that is abandoned after this long. W&B's own exit handler still gets a chance.
_WANDB_FINISH_TIMEOUT_S = 60.0

# Default W&B target of _log_scalars: the training run (as opposed to a run, or None).
_TRAINING_RUN = object()


def _guarded(description: str, action) -> None:
    """Run one shutdown step, never letting its failure (or Ctrl+C) skip the later steps.

    ``except Exception`` would miss KeyboardInterrupt, and a user waiting on a stuck
    upload is exactly who presses Ctrl+C; the remaining backends still need closing.
    """
    try:
        action()
    except (Exception, KeyboardInterrupt):
        logger.warning("Failed to %s", description, exc_info=True)


def _flatten_config(config: dict, prefix: str = "") -> dict:
    """Flatten serialized config into bounded MLflow parameter strings."""
    result = {}
    for key, value in config.items():
        key = str(key)
        name = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            result.update(_flatten_config(value, name))
        else:
            # Tracking parameters are a summary; the checkpoint retains the full config.
            result[name] = str(value)[:500]
    return result


class ExperimentWriter:
    """Third-party experiment writer for W&B, Comet, and MLflow.

    Only the reporting rank constructs this object. Scalar helpers use ``log``
    to report metrics to every enabled backend at the supplied step.
    SDK objects are runtime services, never part of a serialized config.
    """

    def __init__(self, cfg) -> None:
        self.wandb = None
        self.mlflow = None
        self._mlflow_module = None
        self.comet = None
        self._owns_mlflow_run = False
        # Only a run created here has no earlier system-metric samples to continue.
        self._mlflow_run_is_new = False
        self._mlflow_system_monitor = None
        self._mlflow_run_id = None
        self._finish_lock = Lock()
        self._closed = False
        self._previous_excepthook = None
        self._failure_hook = None
        self._atexit_finish = None
        # RL runs inference and training in one process; see _inference_wandb_run().
        self._wandb_inference_run = None
        self._wandb_inference_unavailable = False
        self._wandb_run_settings = None
        # Environment defaults are resolved here, on a copy, instead of being stored in cfg.
        logger_cfg = cfg.logger.resolved()
        config = serialize_config_for_logging(cfg)
        if isinstance(config.get("logger"), dict):
            config["logger"].update(
                {name: getattr(logger_cfg, name) for name in cfg.logger._environment_defaults()}
            )
        try:
            if logger_cfg.wandb_project:
                if not logger_cfg.wandb_exp_name:
                    raise ValueError("Please specify the wandb experiment name!")
                try:
                    import wandb
                except ImportError as exc:
                    raise ImportError("W&B logging requires 'pip install wandb'.") from exc
                save_dir = logger_cfg.wandb_save_dir
                if not save_dir and cfg.checkpoint.save:
                    save_dir = os.path.join(cfg.checkpoint.save, "wandb")
                if save_dir:
                    os.makedirs(save_dir, exist_ok=True)
                # Preserve stable run IDs across restarts, replacing URL delimiters
                # in derived IDs while keeping the displayed experiment name intact.
                run_id = logger_cfg.wandb_run_id or (
                    re.sub(r"[/\\#?%:]", "-", logger_cfg.wandb_exp_name)
                    if logger_cfg.wandb_exp_name
                    else None
                )
                wandb.init(
                    dir=save_dir,
                    id=run_id,
                    name=logger_cfg.wandb_exp_name,
                    project=logger_cfg.wandb_project,
                    entity=logger_cfg.wandb_entity,
                    config=config,
                    resume=logger_cfg.wandb_resume or "allow",
                )
                self.wandb = wandb
                self._wandb_run_settings = {
                    "dir": save_dir,
                    "project": logger_cfg.wandb_project,
                    "entity": logger_cfg.wandb_entity,
                    "resume": logger_cfg.wandb_resume or "allow",
                    "config": config,
                    "id": run_id,
                    "name": logger_cfg.wandb_exp_name,
                }
            if logger_cfg.mlflow_experiment or logger_cfg.mlflow_experiment_id:
                params = _flatten_config(config)
                try:
                    import mlflow
                except ImportError as exc:
                    raise ImportError("MLflow logging requires 'pip install mlflow'.") from exc
                # Address every operation by run ID. Fluent active runs are thread-local,
                # but in-process restart finalization can run on a different thread.
                if logger_cfg.mlflow_tracking_uri:
                    mlflow.set_tracking_uri(logger_cfg.mlflow_tracking_uri)
                self._mlflow_module = mlflow
                self.mlflow = mlflow.tracking.MlflowClient()
                self._mlflow_entities = mlflow.entities
                active_run = mlflow.active_run()
                run_id = logger_cfg.mlflow_run_id or os.environ.get("MLFLOW_RUN_ID")
                if active_run is not None:
                    if run_id and active_run.info.run_id != run_id:
                        raise ValueError("The active MLflow run differs from logger.mlflow_run_id.")
                    self._mlflow_run_id = active_run.info.run_id
                elif run_id:
                    self.mlflow.update_run(run_id, status="RUNNING")
                    self._mlflow_run_id = run_id
                    self._owns_mlflow_run = True
                else:
                    if logger_cfg.mlflow_experiment_id:
                        experiment = self.mlflow.get_experiment(logger_cfg.mlflow_experiment_id)
                        if (
                            logger_cfg.mlflow_experiment is not None
                            and experiment.name != logger_cfg.mlflow_experiment
                        ):
                            raise ValueError(
                                "MLflow experiment name and ID must select the same experiment: "
                                f"{logger_cfg.mlflow_experiment!r} != {experiment.name!r} "
                                f"(ID {logger_cfg.mlflow_experiment_id})."
                            )
                        experiment = mlflow.set_experiment(
                            experiment_id=logger_cfg.mlflow_experiment_id
                        )
                    else:
                        experiment = mlflow.set_experiment(logger_cfg.mlflow_experiment)
                    tags = dict(logger_cfg.mlflow_tags or {})
                    if logger_cfg.mlflow_description:
                        tags["mlflow.note.content"] = logger_cfg.mlflow_description
                    run = self.mlflow.create_run(
                        experiment.experiment_id, tags=tags, run_name=logger_cfg.mlflow_run_name
                    )
                    self._mlflow_run_id = run.info.run_id
                    self._owns_mlflow_run = True
                    self._mlflow_run_is_new = True
                if self._owns_mlflow_run and logger_cfg.mlflow_description:
                    self.mlflow.set_tag(
                        self._mlflow_run_id, "mlflow.note.content", logger_cfg.mlflow_description
                    )
                for name, value in (logger_cfg.mlflow_tags or {}).items():
                    self.mlflow.set_tag(self._mlflow_run_id, name, value)
                # Parameters are immutable across resumes. Keep original values and
                # record only newly introduced keys when attaching to an existing run.
                existing_params = self.mlflow.get_run(self._mlflow_run_id).data.params
                items = [
                    mlflow.entities.Param(name, value)
                    for key, value in params.items()
                    if (name := re.sub(r"[^\w. /:\-]", "_", key)[:250]) not in existing_params
                ]
                for start in range(0, len(items), 100):
                    self.mlflow.log_batch(
                        self._mlflow_run_id, params=items[start : start + 100], synchronous=True
                    )
                if logger_cfg.log_system_metrics:
                    self._start_mlflow_system_metrics()
            if logger_cfg.comet_project:
                try:
                    import comet_ml
                except ImportError as exc:
                    raise ImportError("Comet logging requires 'pip install comet-ml'.") from exc
                self.comet = comet_ml.Experiment(
                    project_name=logger_cfg.comet_project,
                    workspace=logger_cfg.comet_workspace,
                    auto_metric_logging=False,
                    auto_param_logging=False,
                    log_env_details=logger_cfg.log_system_metrics,
                    log_env_gpu=logger_cfg.log_system_metrics,
                    log_env_cpu=logger_cfg.log_system_metrics,
                    log_env_host=logger_cfg.log_system_metrics,
                    log_env_disk=logger_cfg.log_system_metrics,
                    log_env_network=logger_cfg.log_system_metrics,
                )
                self.comet.set_name(logger_cfg.comet_experiment_name)
                if logger_cfg.comet_tags:
                    self.comet.add_tags(logger_cfg.comet_tags)
                self.comet.log_parameters(config)
        except BaseException:
            self.finish("FAILED")
            raise

        previous = sys.excepthook

        def on_exception(exc_type, exc_value, traceback):
            # Print the traceback first so console capture records why the run crashed.
            try:
                previous(exc_type, exc_value, traceback)
            finally:
                self.finish("FAILED")

        self._previous_excepthook = previous
        self._failure_hook = on_exception
        sys.excepthook = on_exception
        # Only the training lifecycle can confirm successful completion. atexit runs
        # handlers last-in-first-out, so this runs before W&B's own exit handler.
        # Leave the W&B run to that handler so it is not marked failed here.
        self._atexit_finish = functools.partial(self.finish, "KILLED", close_wandb=False)
        atexit.register(self._atexit_finish)

    @property
    def backends(self) -> list[str]:
        """Names of the enabled backends, e.g. ``['wandb', 'comet']``; empty if none."""
        return [
            name
            for name in ("wandb", "mlflow", "comet")
            if getattr(self, name, None) is not None
        ]

    def log(self, metrics: dict[str, Any], step: int) -> None:
        """Log scalars to every enabled backend at the supplied training step."""
        self._log_scalars(metrics, step)

    def _log_scalars(
        self,
        metrics: dict[str, Any],
        step: int,
        *,
        independent_step: bool = False,
        wandb_run=_TRAINING_RUN,
    ) -> None:
        """Dispatch scalars, adapting independent axes to each backend's step API.

        ``wandb_run`` redirects the W&B copy to a run of its own (see
        ``_inference_wandb_run``) instead of the training run; ``None`` sends nothing to W&B.
        """
        if self._closed:
            return
        scalars = {name: float(value) for name, value in metrics.items()}
        if wandb_run is not _TRAINING_RUN:
            if wandb_run is not None:
                # No explicit step: the engine's step counter restarts when the engine is
                # reset (--inference-repeat-n), and W&B drops explicit steps that go back.
                # The inference step travels in the metrics as the custom x-axis.
                wandb_run.log(scalars)
        elif self.wandb is not None:
            if independent_step:
                # Custom axes carry their step in the metrics. Keep W&B's internal
                # sequence monotonic when older-checkpoint eval runs.
                self.wandb.log(scalars, commit=True)
            else:
                self.wandb.log(scalars, step)
        if self.mlflow is not None:
            # MLflow rejects characters used by some model-specific metric names.
            sanitized = {
                re.sub(r"[^\w. /:\-]", "_", name): value for name, value in scalars.items()
            }
            timestamp = int(time.time() * 1000)
            entities = [
                self._mlflow_entities.Metric(name, value, timestamp, step)
                for name, value in sanitized.items()
            ]
            # MLflow rejects batches of more than 1000 metrics.
            for start in range(0, len(entities), _MLFLOW_MAX_METRICS_PER_BATCH):
                self.mlflow.log_batch(
                    self._mlflow_run_id,
                    metrics=entities[start : start + _MLFLOW_MAX_METRICS_PER_BATCH],
                    # Per-step metrics must not block training on a tracking-server round
                    # trip. finish() flushes the queued batches when the writer closes.
                    synchronous=False,
                )
        if self.comet is not None:
            self.comet.log_metrics(scalars, step=step)

    @property
    def supports_media(self) -> bool:
        """Whether tables and plots can be logged (currently supported by W&B)."""
        return not self._closed and self.wandb is not None

    def table(self, *, columns: list[str], data: list) -> Any:
        """Build a table for media logging, or return None when unsupported."""
        if self.supports_media:
            return self.wandb.Table(columns=columns, data=data)
        return None

    def histogram(self, table: Any, column: str, title: str) -> Any:
        """Build a histogram for media logging, or return None when unsupported."""
        if self.supports_media and table is not None:
            return self.wandb.plot.histogram(table, column, title)
        return None

    def log_media(self, metrics: dict[str, Any], step: int) -> None:
        """Log tables and plots to W&B; other backends currently receive scalars only."""
        if self.supports_media and metrics:
            self.wandb.log(metrics, step=step)

    def _inference_wandb_run(self):
        """Return the W&B run that receives inference metrics, creating it on first use.

        W&B steps are per run and must never decrease. In RL, inference and training log
        from one process: inference has its own step counter, and an uncommitted or
        stepless ``wandb.log`` advances the training run's step, after which W&B drops the
        training metrics logged at lower steps. Inference therefore gets a second run in
        the same group, whose step is the inference step.
        """
        if self.wandb is None or self._wandb_inference_unavailable:
            return None
        if self._wandb_inference_run is None:
            settings = self._wandb_run_settings
            try:
                self._wandb_inference_run = self.wandb.init(
                    dir=settings["dir"],
                    id=f"{settings['id']}-inference",
                    name=f"{settings['name']}-inference",
                    group=settings["name"],
                    job_type="inference",
                    project=settings["project"],
                    entity=settings["entity"],
                    config=settings["config"],
                    resume=settings["resume"],
                    # Keep the training run as wandb.run; requires a recent wandb.
                    reinit="create_new",
                )
                _guarded(
                    "define W&B inference step axis",
                    lambda: self._wandb_inference_run.define_metric(
                        "inference/*", step_metric="inference/inference_step"
                    ),
                )
            except Exception:
                self._wandb_inference_unavailable = True
                logger.warning(
                    "Could not start a separate W&B run for inference metrics; they will not "
                    "be sent to W&B.",
                    exc_info=True,
                )
        return self._wandb_inference_run

    def start_inference_logging(self) -> int:
        """Return the last recorded inference step on resume (0 for a new run)."""
        offset = 0
        run = self._inference_wandb_run()
        if run is not None:
            try:
                history = self.wandb.Api().run(f"{run.entity}/{run.project}/{run.id}")
                for row in history.scan_history(keys=["inference/inference_step"]):
                    value = row.get("inference/inference_step")
                    if isinstance(value, (int, float)):
                        offset = max(offset, int(value))
            except Exception:
                # A brand-new run may not be queryable yet; start counting from zero.
                logger.warning("Could not read the W&B inference step history.", exc_info=True)
        if self.mlflow is not None:
            for metric in self.mlflow.get_metric_history(
                self._mlflow_run_id, "inference/inference_step"
            ):
                offset = max(offset, int(metric.value))
        return offset

    def log_inference(self, metrics: dict[str, Any]) -> None:
        """Use an independent inference step without advancing the training axis."""
        if self._closed:
            return
        step = int(metrics["inference/inference_step"])
        self._log_scalars(
            metrics,
            step,
            independent_step=True,
            wandb_run=self._inference_wandb_run(),
        )

    def log_evaluation(self, metrics: dict[str, Any], iteration: int, standalone=False) -> None:
        """Log evaluation scalars, including evaluations of older checkpoints."""
        if not standalone:
            self.log(metrics, iteration)
            return
        if self._closed:
            return
        values = {
            "eval_checkpoint_iter": iteration,
            **{f"eval_only/{k}": v for k, v in metrics.items()},
        }
        if self.wandb is not None:
            self.wandb.define_metric("eval_only/*", step_metric="eval_checkpoint_iter")
        self._log_scalars(values, iteration, independent_step=True)

    def log_metadata(self, values: dict[str, Any]) -> None:
        """Record mutable run metadata, including the job name after a restart."""
        if self._closed:
            return
        if self.wandb is not None:
            self.wandb.config.update(values, allow_val_change=True)
        if self.mlflow is not None:
            for name, value in values.items():
                self.mlflow.set_tag(self._mlflow_run_id, name, value)
        if self.comet is not None:
            for name, value in values.items():
                self.comet.log_other(name, value)

    def checkpoint_saved(self, path: str, iteration: int) -> None:
        """Report a durable global checkpoint; called only after save finalization."""
        if self._closed:
            return
        path = str(path)
        if self.wandb is not None:
            try:
                self.wandb.config.update(
                    {"last_saved_checkpoint": path, "last_saved_iteration": iteration},
                    allow_val_change=True,
                )
            except Exception:
                logger.warning("Failed to record checkpoint in W&B", exc_info=True)
        if self.mlflow is not None:
            try:
                self.mlflow.set_tag(self._mlflow_run_id, "last_saved_checkpoint", path)
                self.mlflow.set_tag(self._mlflow_run_id, "last_saved_iteration", iteration)
            except Exception:
                logger.warning("Failed to record checkpoint in MLflow", exc_info=True)
        if self.comet is not None:
            try:
                self.comet.log_other("last_saved_checkpoint", path)
                self.comet.log_other("last_saved_iteration", iteration)
            except Exception:
                logger.warning("Failed to record checkpoint in Comet", exc_info=True)

    def checkpoint_loaded(self, path: str, load_dir: str) -> None:
        """Record the checkpoint selected by the loader, without fetching artifacts."""
        if self._closed:
            return
        tags = {"last_loaded_checkpoint": str(path), "checkpoint_base_dir": str(load_dir)}
        if self.wandb is not None:
            try:
                self.wandb.config.update(tags, allow_val_change=True)
            except Exception:
                logger.warning("Failed to record loaded checkpoint in W&B", exc_info=True)
        if self.mlflow is not None:
            try:
                for name, value in tags.items():
                    self.mlflow.set_tag(self._mlflow_run_id, name, value)
            except Exception:
                logger.warning("Failed to record loaded checkpoint in MLflow", exc_info=True)
        if self.comet is not None:
            try:
                for name, value in tags.items():
                    self.comet.log_other(name, value)
            except Exception:
                logger.warning("Failed to record loaded checkpoint in Comet", exc_info=True)

    def _start_mlflow_system_metrics(self) -> None:
        """Start MLflow's system-metrics sampler for the run.

        MLflow attaches the sampler only inside ``mlflow.start_run``; runs created or resumed
        through ``MlflowClient`` (as here, so every call is addressed by run ID) get none,
        so start it explicitly. It is a best-effort extra and must not fail training.
        """
        try:
            from mlflow.system_metrics.system_metrics_monitor import SystemMetricsMonitor

            # A run attached from mlflow.start_run(log_system_metrics=True) already has a
            # sampler; a second one would duplicate the samples. That sampler is not ours
            # to stop either.
            monitors = getattr(
                getattr(self._mlflow_module.tracking, "fluent", None),
                "run_id_to_system_metrics_monitor",
                None,
            )
            if isinstance(monitors, dict) and self._mlflow_run_id in monitors:
                return
            monitor = SystemMetricsMonitor(
                self._mlflow_run_id, resume_logging=not self._mlflow_run_is_new
            )
            monitor.start()
            self._mlflow_system_monitor = monitor
        except Exception:
            logger.warning(
                "MLflow system metrics are unavailable (needs a recent mlflow and psutil).",
                exc_info=True,
            )

    def finish(self, status: str = "FINISHED", close_wandb: bool = True) -> None:
        """Close owned runs once; leave externally managed MLflow runs open.

        With ``close_wandb=False`` the W&B run is left to W&B's own exit handling.
        """
        with self._finish_lock:
            if self._closed:
                return
            self._closed = True
        if self._failure_hook is not None and sys.excepthook is self._failure_hook:
            sys.excepthook = self._previous_excepthook
        if self._atexit_finish is not None:
            atexit.unregister(self._atexit_finish)
        if self.wandb is not None and close_wandb:
            self._finish_wandb(0 if status == "FINISHED" else 1)
        if self._mlflow_system_monitor is not None:
            _guarded("stop MLflow system metrics", self._mlflow_system_monitor.finish)
        if self.mlflow is not None:
            # Queued metric batches are otherwise lost if the process exits first, including
            # for externally managed runs, whose termination is not ours to perform.
            _guarded("flush queued MLflow metrics", self._mlflow_module.flush_async_logging)
        if self._owns_mlflow_run:
            _guarded(
                "finish MLflow run",
                lambda: self.mlflow.set_terminated(self._mlflow_run_id, status=status),
            )
        if self.comet is not None:
            _guarded(
                "record Comet run status",
                lambda: self.comet.log_other("training_status", status),
            )
            _guarded("finish Comet experiment", self.comet.end)

    def _finish_wandb_runs(self, exit_code: int) -> None:
        if self._wandb_inference_run is not None:
            _guarded(
                "finish W&B inference run",
                lambda: self._wandb_inference_run.finish(exit_code=exit_code),
            )
        self.wandb.finish(exit_code=exit_code)

    def _finish_wandb(self, exit_code: int) -> None:
        """Close the W&B run without blocking shutdown indefinitely."""
        thread = Thread(
            target=_guarded,
            args=("finish W&B runs", lambda: self._finish_wandb_runs(exit_code)),
            name="wandb-finish",
            daemon=True,
        )
        thread.start()
        try:
            thread.join(_WANDB_FINISH_TIMEOUT_S)
        except KeyboardInterrupt:
            logger.warning("Interrupted while finishing the W&B run; abandoning it.")
            return
        if thread.is_alive():
            logger.warning(
                "W&B run did not finish within %.0fs; abandoning it.", _WANDB_FINISH_TIMEOUT_S
            )
