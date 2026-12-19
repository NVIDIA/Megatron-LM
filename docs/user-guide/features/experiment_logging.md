# Experiment logging

MLflow and Comet are optional experiment backends alongside W&B and TensorBoard.
Only the last global rank creates an experiment and reports metrics, following
W&B's convention. W&B, Comet, and MLflow share one experiment writer and do not
require TensorBoard to be enabled. TensorBoard uses its own writer.
Install the selected SDK (`pip install mlflow` or `pip install comet-ml`) in the
training environment. Disabled backends do not import their SDKs.

## Configuration

CLI example (append to your normal training command):

```bash
--mlflow-experiment pretraining --mlflow-run-name run-1 \
--mlflow-tracking-uri https://your-tracking-server \
--mlflow-tags '{"team": "training"}' \
--comet-project pretraining --comet-experiment-name run-1 \
--comet-workspace your-workspace --comet-tags pretraining experiment
```

The equivalent recipe sets fields on `cfg.logger` (`LoggerConfig`):

```python
cfg.logger.mlflow_experiment = "pretraining"
cfg.logger.mlflow_run_name = "run-1"
cfg.logger.mlflow_tags = {"team": "training"}
cfg.logger.comet_project = "pretraining"
cfg.logger.comet_experiment_name = "run-1"
```

Use the SDK's environment variables for authentication, for example
`COMET_API_KEY` or MLflow's tracking credentials. Do not put secrets in config.
The tracking URI itself is omitted from logged parameters; the serialized run
config still contains it, so do not embed credentials in the URI.

### Environment defaults and precedence

Environment variables never enable a backend or name a run. `WANDB_PROJECT` is
often exported from a shell profile, and `WANDB_NAME` has only ever set W&B's
display name, so each backend is enabled only by an explicit CLI or recipe setting:

| Backend | Enabled by | Also required |
|---|---|---|
| W&B | `wandb_project` / `--wandb-project` | `wandb_exp_name` / `--wandb-exp-name` |
| MLflow | `mlflow_experiment` or `mlflow_experiment_id` / `--mlflow-experiment`, `--mlflow-experiment-id` | `mlflow_run_name` / `--mlflow-run-name` (or `MLFLOW_RUN_NAME`) |
| Comet | `comet_project` / `--comet-project` | `comet_experiment_name` / `--comet-experiment-name` |

`WANDB_PROJECT`, `WANDB_NAME`, `MLFLOW_EXPERIMENT_NAME` and `MLFLOW_EXPERIMENT_ID`
are ignored.

Once a backend is enabled, these variables fill in settings that were left unset:

| Environment variable | Logger config / CLI option |
|---|---|
| `MLFLOW_RUN_NAME` | `mlflow_run_name` / `--mlflow-run-name` |
| `WANDB_ENTITY` | `wandb_entity` / `--wandb-entity` |
| `WANDB_RUN_ID` | `wandb_run_id` / `--wandb-run-id` |
| `WANDB_DIR` | `wandb_save_dir` / `--wandb-save-dir` |
| `WANDB_RESUME` | `wandb_resume` / `--wandb-resume` |

Explicit CLI or recipe settings take precedence over environment defaults.
Environment defaults take precedence over generated defaults. Only unset (`None`)
config fields inherit environment values; empty environment values are ignored.
For example, `WANDB_ENTITY=launcher --wandb-entity=recipe` selects `recipe`.

MLflow experiment name and ID are two ways to select the same group of runs.
When both are set, they must identify the same existing experiment. A mismatch
raises an error before creating a run; neither silently wins. A name alone may
create a new experiment; an ID must already exist. A run name is still required,
from explicit config or `MLFLOW_RUN_NAME`. As before, resuming a run or attaching
to an active run uses that run's existing experiment rather than selecting a new one.

For W&B, an environment run ID wins over the ID otherwise derived from the run
name, and `WANDB_DIR` wins over the checkpoint-directory fallback. Resume policy
defaults to `allow` unless config or `WANDB_RESUME` selects `allow`, `must`, `never`,
or `auto`. `WANDB_RUN_ID` identifies one run, **not** an MLflow-style experiment group.

Environment defaults are applied to a copy of the logger config when it is validated
and when the writers start. They are never written back into `cfg.logger`, so a stray
variable cannot be pinned into a saved or reused config. The values that were used are
included in the config logged to each backend, and checkpoints record them under a
top-level `provenance.logger` key in `run_config.yaml` (and in the embedded run config of
local checkpoints), so you can tell where a run was logged even if the launcher set only
environment variables. `provenance` is informational: loading ignores it. With no explicit project or
experiment selection in config, the backend stays disabled. SDK-managed credentials
and connection settings, including `WANDB_API_KEY`, `WANDB_BASE_URL`, `WANDB_MODE`,
and `MLFLOW_TRACKING_URI`, retain their SDK behavior; an explicit
`mlflow_tracking_uri` overrides its environment default.

Comet follows the same rule: `comet_project` and `comet_experiment_name` must be set
in the CLI or recipe. SDK environment defaults such as `COMET_API_KEY` and
`COMET_WORKSPACE` still apply; explicit workspace config wins.

## Metrics and checkpoints

All three experiment backends receive the same training/evaluation scalar metrics,
including loss, learning rate, gradient norm, throughput and timer metrics.
Existing logging intervals and metric-selection flags apply, including
`--tensorboard-log-interval` and `--log-timers-to-tensorboard`. The latter also
controls experiment-backend timers despite its historical name. MLflow metric
names replace unsupported characters with `_`; W&B/Comet names stay unchanged.
Training tensor-metric observers, RL scalar metrics, and inference metrics also
use these backends. The existing `--inference-wandb-logging` flag enables
inference reporting to any configured experiment backend. In W&B, inference
metrics go to a second run in the same group (`<run name>-inference`, stepped by
`inference/inference_step`), because W&B steps are per run and never decrease: in RL,
where inference and training log from one process, sharing a run would make W&B drop
training metrics. This needs a W&B version that supports `reinit="create_new"`; if the
second run cannot start, inference metrics are skipped for W&B rather than sent to the
training run. MLflow and Comet keep a single run. Basic W&B training
and evaluation scalars now log without TensorBoard, including when evaluation
sets `write_to_tensorboard=False`; TensorBoard output remains unchanged.
Standalone evaluation (`--skip-train` or no training data) logs `eval_only/*`
against `eval_checkpoint_iter`, so evaluating an older checkpoint does not send
an out-of-order training step to W&B. In-training evaluation keeps its existing
metric names and training-step axis.
Custom callbacks use `get_experiment_writer()`, which returns the shared writer
even when only W&B is configured. It provides `log(metrics, step)` and
`log_metadata(values)`; normal shutdown closes all enabled backends together.
Use `on_experiment_log` for callback metrics at `--tensorboard-log-interval`.
It runs on the rank owning the experiment writer regardless of TensorBoard;
`on_tensorboard_log` remains restricted to ranks owning a TensorBoard writer.
Tables and plots use its `table`, `histogram`, and `log_media` methods and currently
require W&B. Check `supports_media` before preparing media. The separate
`get_wandb_writer()` accessor is deprecated and emits a `DeprecationWarning`; it returns the
W&B module when W&B is enabled and `None` otherwise. Migrate existing callbacks to the
shared writer.

Direct dynamic-engine callers supply an `InferenceMetricsWriter` through
`InferenceConfig.metrics_writer`. This interface provides
`start_inference_logging()` and `log_inference(metrics)`. The shared
`ExperimentWriter` implements it for all three backends, including W&B.

All backends log the structured `cfg.to_dict()` configuration rather than the
legacy command-line args namespace. W&B and Comet receive nested JSON-compatible
config; MLflow receives flattened parameter strings (values capped at 500
characters). TensorBoard records the config as JSON under its `config` text tag.
Non-JSON values are converted to text and credential fields are omitted. Legacy
args-only fields and the separate kitchen-file contents snapshot are not logged.
Full config remains in the checkpoint's `run_config.yaml`. Runtime SDK objects
are never stored in the config or checkpoint.

After a persistent checkpoint finishes, all three backends record its path and
iteration. Checkpoint files are not uploaded to experiment backends. Reporting
adds no distributed barrier; metadata SDK calls still run during finalization.
All three backends record the checkpoint path selected on successful load.
Reporting failures warn without invalidating a successfully saved checkpoint.

## Resume and shutdown

Use `--mlflow-run-id` to resume an existing run; MLflow's `MLFLOW_RUN_ID`
environment variable is also supported. Names alone do not identify a run to
resume. Existing MLflow parameters are retained because the SDK treats them as
immutable; metrics continue using the restored training iteration. An already
active MLflow run is reused and left open for its owner to close. Internally owned
MLflow runs use explicit run IDs, so cleanup from a restart thread closes the
correct run without leaving a thread-local active run behind. As in Bridge,
Comet creates a new experiment for each invocation; restoring a checkpoint does
not reattach to an earlier Comet experiment.

Owned runs finish after pending asynchronous checkpoints complete. Early training
exit marks them killed (failed for a nonzero exit code), and uncaught Python
exceptions mark them failed. Explicit nonzero exits during initialization or
checkpoint loading also mark them failed. If shutdown bypasses the training
lifecycle, the process-exit fallback records an interrupted run, never a
successful completion. W&B represents unsuccessful endings through a nonzero
exit code. Abrupt termination such as SIGKILL cannot flush an SDK.
