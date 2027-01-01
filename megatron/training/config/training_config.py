# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import json
import os
import signal
from dataclasses import dataclass, field, replace
from typing import List, Literal, Optional


@dataclass(kw_only=True)
class TrainingConfig:
    """Configuration settings related to the training loop."""

    check_optimizer_step_success: bool = True
    """Synchronize optimizer-step success across model-parallel ranks before advancing the scheduler.
    Disabling this uses each rank's local result and requires consistent results across ranks.
    """

    skip_sync_grad_norm_across_mp: bool = False
    """Skip the reporting-only MAX reduction of gradient norm across model-parallel ranks.
    This does not change gradient clipping or the optimizer's own norm calculation.
    """

    vision_pretraining_type: Literal["classify", "inpaint", "dino"] | None = None
    """Vision pretraining objective, or None when vision pretraining is disabled."""

    freeze_all_layers: bool = False
    """Freeze model parameters and run forward-only, for example when saving teacher logits."""

    micro_batch_size: int | None = None
    """Batch size per model instance (local batch size). Global batch size is local batch size times
    data parallel size times number of micro batches."""

    global_batch_size: int | None = None
    """Training batch size. If set, it should be a multiple of micro-batch-size times
    data-parallel-size. If this value is None, then use micro-batch-size * data-parallel-size
    as the global batch size. This choice will result in 1 for number of micro-batches."""

    rampup_batch_size: list[int] | None = field(default=None, metadata={"argparse_meta": {"nargs": 3}})
    """Batch size ramp up with the following values: <start batch size>, <batch size increment>,
    <ramp-up samples>
    For example:
        rampup-batch-size = [16, 8, 300000]
        global-batch-size 1024
    will start with global batch size 16 and over (1024 - 16) / 8 = 126 intervals will increase
    the batch size linearly to 1024. In each interval we will use approximately
    300000 / 126 = 2380 samples.
    Deprecated. Use step_batch_size_schedule instead.
    """

    step_batch_size_schedule: str | None = None
    """Step-wise batch size schedule in format "THRESHOLD:BS THRESHOLD:BS ...".
    Thresholds support suffixes: K (1e3), M (1e6), B (1e9), T (1e12).
    If sequence length is provided, thresholds are interpreted as tokens; otherwise as samples.
    Example:
        step_batch_size_schedule = "0:768 250B:1536 500B:3072 750B:6144"
    Cannot be used together with decrease_batch_size_if_needed.
    """

    decrease_batch_size_if_needed: bool = False
    """If set, decrease batch size if microbatch_size * dp_size does not 
    divide batch_size. Old batch_size will be restored if training is re-started 
    with dp_size that divides batch_size // microbatch_size. Not supported with
    step-batch-size-schedule."""

    empty_unused_memory_level: Literal[0, 1, 2] = 0
    """Call torch.cuda.empty_cache() each iteration (training and eval), to reduce fragmentation.
    0=off, 1=moderate, 2=aggressive.
    """

    check_weight_hash_across_dp_replicas_interval: int | None = None
    """Interval to check weight hashes are same across DP replicas. If not specified, weight hashes not checked."""

    gpu_sniff_test_interval: int | None = None
    """Interval (in iterations) to run GPU performance sniff tests (GEMMs, all-to-all, send/recv).
    Flags any rank whose throughput differs from the mean by more than one standard deviation.
    If not specified, sniff tests are not run."""

    train_sync_interval: int | None = None
    """Training CPU-GPU synchronization interval, to ensure that CPU is not running too far ahead of GPU."""

    train_iters: int | None = None
    """Total number of iterations to train over all training runs.
    Note that either train_iters or train_samples should be provided.
    """

    train_samples: int | None = None
    """Total number of samples to train over all training runs.
    Note that either train_iters or train_samples should be provided."""

    phase_transition_iterations: list[int] | None = field(
        default=None, metadata={"argparse_meta": {"type": str, "nargs": None}}
    )
    """Iterations where training phases end. Requires fixed global batch size across phases.
    The CLI accepts a comma-separated list and resolves it to sorted iteration numbers.
    """

    exit_interval: int | None = None
    """Exit the program after the iteration is divisible by this value."""

    exit_duration_in_mins: int | None = None
    """Exit the program after this many minutes."""

    exit_signal_handler: bool = False
    """Dynamically save the checkpoint and shutdown the training if SIGTERM is received"""

    exit_signal: signal.Signals = signal.SIGTERM
    """Signal for the signal handler to detect."""

    exit_signal_handler_for_dataloader: bool = False
    """Use signal handler for dataloader workers"""

    exit_signal_handler_for_training: bool = False
    """Shutdown the training when SIGINT or SIGTERM received to avoid unclear traceback"""

    manual_gc: bool = False
    """Disable the threshold-based default garbage collector and trigger the garbage collection
    manually. Manual garbage collection helps to align the timing of the collection across ranks
    which mitigates the impact of CPU-associated jitters. When the manual gc is enabled, garbage
    collection is performed only at the start and the end of the validation routine by default."""

    manual_gc_interval: int = 0
    """Training step interval to trigger manual garbage collection. Values > 0 will trigger garbage
    collections between training steps.
    """

    manual_gc_eval: bool = True
    """When using manual garbage collection, this controls garbage collection at the start and the
    end of each evaluation run.
    """

    iterations_to_skip: list[int] = field(default_factory=list)
    """List of 1-indexed iterations to skip during training, empty by default."""


@dataclass(kw_only=True)
class ValidationConfig:
    """Configuration settings related to validation during or after model training."""

    eval_iters: int | list[int | None] | None = field(
        default=100, metadata={"argparse_meta": {"type": int}}
    )
    """Number of iterations to run for evaluation. Used for both validation and test. If not set,
    evaluation will not run. Full/multiple validation resolves this to per-dataset counts."""

    eval_interval: int | None = None
    """Interval between running evaluation on validation set. If not set, evaluation will not run
    during training.
    """

    start_eval_at_iter: int | None = None
    """If set, evaluation will only start after this iteration number. Useful for skipping
    evaluation during early training iterations when the model is not yet meaningful.
    If not set, evaluation starts from the first eval_interval.
    """

    eval_global_batch_size: int | None = None
    """Global batch size to use during evaluation. If not set, defaults to global_batch_size.
    Must be divisible by (eval_micro_batch_size * data_parallel_size).
    """

    eval_micro_batch_size: int | None = None
    """Micro batch size to use during evaluation. If not set, defaults to micro_batch_size.
    Changing this affects per-device memory usage during eval and the number of microbatches per
    eval step.
    """

    eval_empty_cuda_cache: bool = False
    """Call torch.cuda.empty_cache() before and after each validation. Validation can route tokens
    very unevenly across experts, so its allocations do not fit the training-shaped cache and can
    grow reserved memory to the device limit; NCCL then fails to allocate collective buffers for
    the checkpoint save that follows, since it allocates from the driver directly. Releasing the
    cache on both sides returns that memory to the driver, at the cost of re-mapping training's
    cache afterwards.
    """

    skip_train: bool = False
    """If set, bypass the training loop, perform evaluation for validation/test, and exit."""

    full_validation: bool = False
    """If set, each time validation occurs it uses the full validation dataset(s). This currently only works for GPT datasets!"""

    multiple_validation_sets: bool = False
    """If set, multiple datasets listed in the validation split are evaluated independently with a
       separate loss for each dataset in the list. This argument requires that no weights are
       included in the list.
    """

    validation_set_names: Optional[List[str]] = None
    """Optional list of names for multiple validation sets. When provided with
       --multiple-validation-sets, these names are used instead of numeric indices
       (e.g. 'validation-wiki' instead of 'validation-0'). The number of names must
       match the number of validation datasets.
    """


@dataclass(kw_only=True)
class SchedulerConfig:
    """Configuration settings for the learning rate scheduler and weight decay."""

    max_steps: int | None = None
    """Full iteration horizon for LR and weight decay when train_iters shortens a run.
    Overrides lr_decay_iters without changing train_iters; unavailable with train_samples.
    """

    # ---------------- Learning rate config. ----------------
    lr_decay_style: Literal["constant", "linear", "cosine", "inverse-square-root", "WSD"] = "linear"
    """Learning rate decay function."""

    lr_wsd_decay_style: Literal["exponential", "linear", "cosine", "minus_sqrt"] = "exponential"
    """Decay style for the annealing phase of WSD"""

    lr_decay_iters: int | None = None
    """number of iterations to decay learning rate over, If None defaults to train iters"""

    lr_decay_samples: int | None = None
    """number of samples to decay learning rate over, If None defaults to train samples"""

    lr_wsd_decay_iters: int | None = None
    """number of iterations for the annealing phase in the wsd schedule"""

    lr_wsd_decay_samples: int | None = None
    """number of samples for the annealing phase in the wsd schedule"""

    lr_warmup_fraction: float | None = None
    """fraction of lr-warmup-(iters/samples) to use for warmup (as a float)"""

    lr_warmup_iters: int = 0
    """number of iterations to linearly warmup learning rate over."""

    lr_warmup_samples: int = 0
    """number of samples to linearly warmup learning rate over."""

    step_lr_rescale_schedule: str | None = None
    """Step-wise LR multipliers in ``SAMPLES:MULTIPLIER`` format.

    Entries may be comma- or whitespace-separated. The first threshold must be zero and all
    subsequent thresholds must be strictly increasing. Thresholds use the same sample clock as
    ``lr_warmup_samples`` and ``lr_decay_samples``. When unset, LR rescaling is disabled.
    Example: ``0:0.5,1000:1.0``.
    """

    step_lr_rescale_warmup_samples: int = 0
    """Number of samples used to linearly transition between step LR multipliers.

    This applies to every transition after the initial schedule entry. The initial LR warmup is
    still controlled by ``lr_warmup_samples``. A value of zero preserves instantaneous step
    transitions.
    """

    lr_warmup_init: float = 0.0
    """Initial value for learning rate warmup. The scheduler starts warmup from this value."""

    lr_decay_steps: int | None = field(init=False, default=None)
    """number of samples to decay learning rate over. Calculated at runtime from 
    lr_decay_iters or lr_decay_samples.
    """

    lr_warmup_steps: int | None = field(init=False, default=None)
    """number of samples to warmup learning rate over. Calculated at runtime from
    lr_warmup_fraction, lr_warmup_iters, or lr_warmup_samples.
    """

    override_opt_param_scheduler: bool = field(default=False, metadata={"argparse_meta": {"arg_names": ["--override-opt_param-scheduler", "--override-opt-param-scheduler"]}})
    """Reset the values of the scheduler (learning rate, warmup iterations, minimum learning rate,
    maximum number of iterations, and decay style) from input arguments and ignore values from
    checkpoints. Note that all the above values will be reset."""

    use_checkpoint_opt_param_scheduler: bool = field(default=False, metadata={"argparse_meta": {"arg_names": ["--use-checkpoint-opt_param-scheduler", "--use-checkpoint-opt-param-scheduler"]}})
    """Use checkpoint to set the values of the scheduler (learning rate, warmup iterations,
    minimum learning rate, maximum number of iterations, and decay style) from checkpoint
    and ignore input arguments."""

    # ---------------- Regularization config. ----------------

    start_weight_decay: float | None = None
    """Initial weight decay coefficient for L2 regularization."""

    end_weight_decay: float | None = None
    """End of run weight decay coefficient for L2 regularization."""

    weight_decay_incr_style: Literal["constant", "linear", "cosine"] = "constant"
    """Weight decay increment function."""

    wd_incr_steps: int | None = field(init=False, default=None)
    """Number of samples to increment weight decay over. Calculated at runtime."""

    wsd_decay_steps: int | None = field(init=False, default=None)
    """Number of samples to decay WSD weight decay. Calculated at runtime."""

    def validate_run(
        self,
        *,
        train_iters: int | None,
        train_samples: int | None,
        skip_train: bool,
        weight_decay: float | None,
    ) -> None:
        """Check this section against the rest of the run it belongs to."""
        if self.max_steps is not None:
            if self.max_steps <= 0:
                raise ValueError("scheduler.max_steps must be positive")
            if train_samples is not None:
                raise ValueError("scheduler.max_steps requires iteration-based training")
            if train_iters is not None and self.max_steps < train_iters:
                raise ValueError("scheduler.max_steps must be at least train_iters")
        if train_iters and not skip_train:
            # If we use iteration-based training, make sure the
            # sample-based options are off.
            assert train_samples is None, \
                'expected iteration-based training'
            assert self.lr_decay_samples is None, \
                'expected iteration-based learning rate decay'
            assert self.lr_warmup_samples == 0, \
                'expected iteration-based learning rate warmup'
            if self.lr_warmup_fraction is not None:
                assert self.lr_warmup_iters == 0, \
                    'can only specify one of lr-warmup-fraction and lr-warmup-iters'

        # Sample-based training.
        if train_samples and not skip_train:
            # If we use sample-based training, make sure the
            # iteration-based options are off.
            assert train_iters is None, \
                'expected sample-based training'
            assert self.lr_decay_iters is None, \
                'expected sample-based learning rate decay'
            assert self.lr_warmup_iters == 0, \
                'expected sample-based learning rate warmup'
            if self.lr_warmup_fraction is not None:
                assert self.lr_warmup_samples == 0, \
                    'can only specify one of lr-warmup-fraction ' \
                    'and lr-warmup-samples'

        if self.weight_decay_incr_style == "constant":
            for w in (self.start_weight_decay, self.end_weight_decay):
                assert w is None or w == weight_decay
        else:
            assert self.start_weight_decay is not None
            assert self.end_weight_decay is not None

    def finalize_scheduler_config(self, weight_decay: float | None) -> None:
        """Finalize the scheduler configuration after validation and before training starts."""
        if self.weight_decay_incr_style == "constant":
            self.start_weight_decay = weight_decay
            self.end_weight_decay = weight_decay


@dataclass(kw_only=True)
class LoggerConfig:
    """Configuration settings for TensorBoard, W&B, MLflow and Comet logging."""

    dump_param_to_param_group_map: str | None = None
    """Optional checkpoint path for dumping the parameter-to-optimizer-group mapping."""

    log_interval: int = 100
    """Report loss and timing interval."""

    tensor_metrics: list[str] = field(default_factory=list)
    """Tensor metric specifications in `NAME:INTERVAL` form, such as
    `layer-param-l2:10`. Multiple specifications may be supplied after one
    `--tensor-metrics` flag.
    """

    log_params_norm: bool = False
    """If set, calculate and log parameters norm."""

    log_throughput: bool = False
    """If set, calculate and log throughput per GPU."""

    log_throughput_to_tensorboard: bool = False
    """Enable throughput logging to tensorboard."""

    throughput_window_size: int = 100
    """Number of batches to use for a rolling average of throughput."""

    log_progress: bool = False
    """If set, log progress (in terms of number of processed tokens and number of floating-point operations)
    to progress.txt file in checkpoint directory.
    """

    timing_log_level: Literal[0, 1, 2] = 0
    """Granularity level to measure and report timing.
    0: report only iteration time and make sure timing does not introduce extra overhead.
    1: report timing for operations that are executed very limited times (basically once) during each iteration
        (such as gradient all-reduce)
    2: report timing for operations that migh be executed numerous times during each iteration.
    Note that setting the level to 1 or 2 might cause increase in iteration time.
    """

    timing_log_option: Literal["max", "minmax", "all"] = "minmax"
    """Options for logging timing:
    max: report the max timing across all ranks
    minmax: report min and max timings across all ranks
    all: report timings of all ranks.
    """

    tensorboard_dir: str | None = None
    """Write TensorBoard logs to this directory."""

    tensorboard_log_interval: int = 1
    """Report to tensorboard interval."""

    tensorboard_queue_size: int = 1000
    """Size of the tensorboard queue for pending events and summaries
    before one of the 'add' calls forces a flush to disk.
    """

    log_timers_to_tensorboard: bool = False
    """If set, write timers to tensorboard."""

    log_loss_scale_to_tensorboard: bool = True
    """Disable loss-scale logging to tensorboard."""

    log_validation_ppl_to_tensorboard: bool = False
    """If set, write validation perplexity to tensorboard."""

    log_memory_to_tensorboard: bool = False
    """Enable memory logging to tensorboard."""

    memory_keys: dict[str, str] | None = None
    """Names of memory statistics to log from `torch.cuda.memory_stats()`"""

    log_memory_interval: int | None = None
    """Report memory interval."""

    log_device_memory_used: bool = False
    """Log device memory used (as reported by nvidia-smi)."""

    log_l2_norm_grad_to_tensorboard: bool = False
    """Enable gradients logging to tensorboard."""

    log_runtime_to_tensorboard: bool = False
    """Enable runtime metrics logging to tensorboard."""

    runtime_time_unit: str = "hours"
    """Time unit to use for time logging. """

    log_world_size_to_tensorboard: bool = False
    """Enable world size logging to tensorboard."""

    wandb_project: str | None = None
    """W&B project name. Setting it enables W&B; unset disables W&B (WANDB_PROJECT is ignored)."""

    wandb_exp_name: str | None = None
    """W&B run name; also derives the run id. Required with wandb_project (WANDB_NAME is ignored)."""

    wandb_save_dir: str | None = None
    """Path to save the wandb results locally."""

    wandb_entity: str | None = None
    """The wandb entity name. It is useful when there are multiple sub-projects in a project."""

    wandb_run_id: str | None = None
    """The wandb run id, which is what a relaunch resumes. Falls back to WANDB_RUN_ID,
    then the experiment name with any character wandb rejects in a run id replaced by '-'.
    Set it explicitly when two runs would otherwise derive the same id, or to resume a
    run whose experiment name has since changed."""

    wandb_resume: Literal["allow", "must", "never", "auto"] | None = None
    """W&B resume policy. Falls back to WANDB_RESUME, then allow."""

    mlflow_experiment: str | None = None
    """MLflow experiment name. Setting it (or mlflow_experiment_id) enables MLflow; MLFLOW_EXPERIMENT_NAME is ignored."""

    mlflow_experiment_id: str | None = None
    """Existing experiment ID. Setting it (or mlflow_experiment) enables MLflow;
    MLFLOW_EXPERIMENT_ID is ignored."""

    mlflow_run_name: str | None = None
    """Display name for the MLflow run. Falls back to MLFLOW_RUN_NAME once MLflow is enabled."""

    mlflow_tracking_uri: str | None = None
    """MLflow tracking URI. Unset uses the SDK's environment/configuration."""

    mlflow_run_id: str | None = None
    """Existing MLflow run ID to resume; otherwise start a new run."""

    mlflow_tags: dict[str, str] | None = field(
        default=None, metadata={"argparse_meta": {"type": json.loads}}
    )
    """MLflow run tags; pass a JSON object on the CLI."""

    mlflow_description: str | None = None
    """Description for a new MLflow run."""

    comet_project: str | None = None
    """Comet project name. Unset disables Comet logging; use COMET_API_KEY for credentials."""

    comet_experiment_name: str | None = None
    """Display name for the Comet experiment."""

    comet_workspace: str | None = None
    """Comet workspace. Unset uses the SDK's environment/configuration."""

    comet_tags: list[str] | None = None
    """Tags added to the Comet experiment."""

    log_system_metrics: bool = True
    """Log hardware metrics (GPU, CPU, memory, disk, network) to MLflow and Comet, as W&B
    already does on its own. MLflow additionally needs ``psutil`` (and ``pynvml`` for GPUs)."""

    logging_level: int | None = None
    """Set default logging level"""

    filter_warnings: bool = True
    """Filter out warning messages"""

    modules_to_filter: list[str] | None = None
    """List of modules to filter out from the logs"""

    set_level_for_all_loggers: bool = False
    """Set the logging level for all loggers. If False, only level for NeMo loggers will be set."""

    log_energy: bool = False
    """If set, log energy consumption (in Joules)."""

    save_config_filepath: str | None = None
    """If set, save the task configuration (ConfigContainer) to this file."""

    moe_routing_trace_path: str | None = None
    """Directory for MoE router decision traces (JSONL).  When set, a RouterTracer is initialized
    at training start and hooks are registered on all TopKRouter modules.
    Traces are written in the same format as inference traces so the analysis scripts under
    tools/moe_routing work on both."""

    moe_routing_trace_max_training_iters: int | None = None
    """Maximum number of training iterations to trace.  Tracing stops
    automatically after this many calls to advance_step().  Defaults
    to tracing all iterations when moe_routing_trace_path is set.
    (Inference uses --moe-routing-trace-max-inference-steps instead.)"""

    moe_routing_trace_capture_logits: bool = False
    """Capture pre-topk routing logits for each router call."""

    moe_routing_trace_capture_hidden_states: bool = False
    """Capture input hidden-state tensors for each router call."""

    moe_routing_trace_dump_weights: bool = False
    """Save router weight tensors to a .pt sidecar file."""

    enable_one_logger: bool = field(
        default=True,
        metadata={"argparse_meta": {"arg_names": ["--no-one-logger"]}},
    )
    """Enable/disable using one_logger to track E2E metrics.
    Note that one_logger is an internal tool and not available externally.
    For installation, please go to
    https://confluence.nvidia.com/display/MLWFO/Package+Repositories for more details.
    """

    one_logger_project: str = "megatron-lm"
    """The one-logger project name. Ignored if --no-one-logger is set."""

    one_logger_run_name: str | None = None
    """The one-logger run name displayed. Ignored if --no-one-logger is set."""

    one_logger_async: bool = False
    """Run one-logger asynchronously."""

    app_tag_run_name: str | None = None
    """Application run name shared across training jobs."""

    app_tag_run_version: str = "0.0.0"
    """Application version associated with performance metrics."""

    otel_enabled: bool = False
    """Enable OpenTelemetry telemetry (traces and metrics).
    See MEGATRON_OTEL_ENABLED env var for the env-var equivalent.
    """

    otel_service_name: str | None = None
    """Override OTEL_SERVICE_NAME for this training run."""

    otel_span_groups: str | None = None
    """Comma-separated span-group spec controlling which OTel instrumentation boundaries are active.
    Accepts preset keywords ("default", "per_step", "full", "all") or individual group names
    ("job", "checkpoint", "evaluate", "model_init", "load_checkpoint", "step",
    "forward_backward", "optimizer", "microbatch"), or a mix.
    Defaults to "default" (coarse job/checkpoint/evaluate spans only).
    Equivalent to MEGATRON_OTEL_SPAN_GROUPS env var.
    """

    def _environment_defaults(self) -> dict[str, str | None]:
        """Read effective settings without changing the recipe or importing tracking SDKs.

        Environment variables never enable a backend or choose what a run is called: W&B
        needs an explicit ``wandb_project`` and ``wandb_exp_name``, MLflow an explicit
        ``mlflow_experiment`` or ``mlflow_experiment_id``, and Comet a ``comet_project``.
        (``WANDB_PROJECT`` often lives in a shell profile, and ``WANDB_NAME`` used to set only
        W&B's display name.) Once a backend is enabled, the variables below only fill in
        secondary settings that were left unset.
        """
        wandb_enabled = bool(self.wandb_project)
        mlflow_enabled = bool(self.mlflow_experiment or self.mlflow_experiment_id)
        candidates = []
        if wandb_enabled:
            candidates += [
                ("wandb_entity", "WANDB_ENTITY"),
                ("wandb_run_id", "WANDB_RUN_ID"),
                ("wandb_save_dir", "WANDB_DIR"),
                ("wandb_resume", "WANDB_RESUME"),
            ]
        if mlflow_enabled:
            candidates.append(("mlflow_run_name", "MLFLOW_RUN_NAME"))
        settings = {}
        for name, variable in candidates:
            value = getattr(self, name)
            settings[name] = value if value is not None else os.environ.get(variable) or None
        return settings

    def resolved(self) -> "LoggerConfig":
        """Return a copy with environment defaults applied, leaving this config unchanged.

        Environment variables are never written back into the config: explicitly set
        values always win over the environment, so copying a stray variable into the
        config would pin it for every later use of that config (saved, reloaded or reused).
        """
        return replace(self, **self._environment_defaults())

    def validate_shortcut_fusion_metrics(self) -> None:
        """A fused layer defers its residual write until the next read."""
        residual_metrics = {"layer-residual-accumulator-l2", "layer-residual-contribution-l2"}
        requested = {spec.strip().rpartition(":")[0] for spec in self.tensor_metrics}
        if unsupported := requested & residual_metrics:
            raise ValueError(
                "--moe-shortcut-wide-residual-norm-fusion does not support the tensor metrics "
                f"{sorted(unsupported)}: a fused layer's output is its unwritten input residual."
            )

    def validate(self) -> None:
        """Check logging requirements shared by CLI and native configurations."""
        settings = self.resolved()
        mlflow_enabled = self.mlflow_experiment or self.mlflow_experiment_id
        if self.log_memory_interval is not None:
            assert self.log_memory_interval % self.log_interval == 0
        if settings.wandb_resume not in (None, "allow", "must", "never", "auto"):
            raise ValueError(
                "logger.wandb_resume / WANDB_RESUME must be allow, must, never, or auto."
            )
        if self.wandb_project and not self.wandb_exp_name:
            raise ValueError("Set logger.wandb_exp_name when enabling W&B logging.")
        if mlflow_enabled and not settings.mlflow_run_name:
            raise ValueError("Set logger.mlflow_run_name when enabling MLflow logging.")
        if self.comet_project and not self.comet_experiment_name:
            raise ValueError("Set logger.comet_experiment_name when enabling Comet logging.")
        if self.mlflow_run_id and not mlflow_enabled:
            raise ValueError(
                "Set logger.mlflow_experiment or mlflow_experiment_id when resuming an MLflow run."
            )
        if self.mlflow_tags is not None and (
            not isinstance(self.mlflow_tags, dict)
            or any(
                not isinstance(k, str) or not isinstance(v, str)
                for k, v in self.mlflow_tags.items()
            )
        ):
            raise ValueError("logger.mlflow_tags must be a mapping of strings to strings.")


@dataclass(kw_only=True)
class CheckpointConfig:
    """Configuration settings for model checkpointing (saving and loading)."""

    save: str | None = None
    """Output directory to save checkpoints to."""

    save_interval: int | None = field(default=None, metadata={"argparse_meta": {"arg_names": ["--save-interval", "--persistent-save-interval"]}})
    """Number of iterations between persistent checkpoint saves."""

    save_params_interval: int | None = None
    """Number of iterations between param.name->param.data mapping saves."""

    save_activations_interval: int | None = None
    """Number of iterations between act.name->act.data mapping saves."""

    save_tokens_per_expert_interval: int | None = None
    """Number of iterations between tokens-per-expert routing metadata saves."""

    save_wgrads_interval: int | None = None
    """Number of iterations between wgrad (main_grad) saves."""

    save_dgrads_interval: int | None = None
    """Number of iterations between dgrad saves."""

    save_retain_interval: int | None = None
    """Number of iterations between retained checkpoints
    (other checkpoints except the last checkpoint are automatically deleted).
    """

    most_recent_k: int | None = -1
    """Number of latest checkpoint to be saved."""

    save_optim: bool = True
    """Whether to save the optimizer state with every checkpoint."""

    save_rng: bool = True
    """Whether to save the RNG state with every checkpoint."""

    load: str | None = None
    """Directory containing a model checkpoint."""

    load_optim: bool = True
    """Whether to load the optimizer state when loading a checkpoint."""

    load_main_params_from_ckpt: bool = False
    """Load main parameters from checkpoint. When loading a model from a checkpoint without loading
    the optimizer, the model parameters are updated but for fp16 optimizer with main parameters,
    the main parameters need to also be updated.
    """

    load_rng: bool = True
    """Whether to load the RNG state when loading a checkpoint."""

    non_persistent_save_interval: int | None = None
    """Number of iterations between non-persistent saves."""

    non_persistent_ckpt_type: Literal["global", "local", "in_memory"] | None = None
    """Type of non-persistent model checkpoints.
    "global" - Saved as a standard checkpoint (e.g., on Lustre) with old checkpoints being removed.
    "local" - [TBD] Each rank saves a portion of the checkpoint locally (e.g., on SSD/ramdisk).
    "in_memory" - [TBD] A special kind of local checkpoint that avoids serialization.
    None - No non-persistent checkpointing (default option)."""

    non_persistent_global_ckpt_dir: str | None = None
    """Directory containing global non-persistent model checkpoints."""

    non_persistent_local_ckpt_dir: str | None = None
    """Directory containing local non-persistent model checkpoints."""

    non_persistent_local_ckpt_algo: Literal["fully_parallel", "atomic"] = "fully_parallel"
    """Algorithm for local non-persistent checkpointing."""

    finetune: bool = False
    """Load model for finetuning. Do not load optimizer or rng state from checkpoint and set iteration to 0.
    Assumed when loading a release checkpoint."""

    pretrained_checkpoint: str | None = None
    """Directory containing a pretrained model checkpoint for finetuning."""

    ckpt_step: int | None = None
    """Checkpoint step to load model from."""

    use_checkpoint_args: bool = False
    """Override model-related command-line arguments with arguments from checkpoint"""

    use_mp_args_from_checkpoint_args: bool = False
    """Copy model parallelism command-line arguments from checkpoint"""

    use_tokenizer_model_from_checkpoint_args: bool = True
    """If set, do not use tokenizer model path from checkpoint"""

    exit_on_missing_checkpoint: bool = False
    """If 'load' is set, but checkpoint is not found (e.g., path typo), then exit instead of random initialization."""

    ckpt_format: Literal["torch", "torch_dist", "torch_dcp", "fsdp_dtensor"] = "torch_dist"
    """ Checkpoint format to use. torch is the format used by torch.save/load.
    torch_dist is a megatron built-in distributed checkpointing format.
    torch_dcp is the torch.distributed.checkpoint format.
    fsdp_dtensor is a torch DCP native, Megatron FSDP training-specific checkpoint format.
    """

    auto_detect_ckpt_format: bool = False
    """Determine if the checkpoint format is in legacy or distributed format. If False,
    expects distributed checkpoint iff args.ckpt_format != "torch". Might slow down 
    loading a bit (double rank0 ckpt load).
    """

    ckpt_convert_format: Literal["torch", "torch_dist"] | None = None
    """Checkpoint format for conversion."""

    ckpt_convert_save: str | None = None
    """Save directory for converted checkpoint."""

    ckpt_convert_update_legacy_dist_opt_format: bool = False
    """When loading a checkpoint, update the legacy format for the distributed optimizer,
    which previously used a merged param/grad buffer and a different bucket mapping.
    The legacy format was deprecated on Feb 13, 2024.
    """

    fully_parallel_save: bool = field(default=True, metadata={"argparse_meta": {"arg_names": ["--no-ckpt-fully-parallel-save"], "dest": "ckpt_fully_parallel_save"}})
    """Disable applying full save parallelization across DP for distributed checkpoints.
    Depending on ckpt format might decrease the number of files in the checkpoint.
    Makes DistributedOptimizer checkpoint non-reshardable."""

    async_save: bool = False
    """Save checkpoints asynchronously. Distributed formats only (torch_dist, torch_dcp,
    fsdp_dtensor; a legacy torch save cannot be asynchronous), and requires
    ``use_persistent_ckpt_worker``."""

    async_strategy: Literal["nvrx"] = "nvrx"
    """Which async save strategy to use. Deprecated and will be removed."""

    use_persistent_ckpt_worker: bool = False
    """Use a persistent background worker for async checkpoint saves: a dedicated worker
    thread/process that outlives each save. Required when ``async_save`` is set (an asynchronous
    distributed save is rejected without it)."""

    async_write_results_mp_mode: Literal["fork", "spawn", "forkserver"] = "fork"
    """Multiprocessing start method of the async checkpoint write-results queue. Only applies
    when using the persistent ckpt worker (``use_persistent_ckpt_worker``)."""

    async_ckpt_cpu_priority: int = 10
    """CPU nice value target (0-19, higher = lower priority) for the async checkpoint writer process.
    If it exceeds 19, it will be set to 19. If the current nice value is greater than the target, it will be left unchanged.
    Only applies when using persistent ckpt worker."""

    async_ckpt_io_priority: Optional[int] = 3
    """I/O scheduling class (0-3, 3=idle) for the async checkpoint writer process."""

    async_ckpt_use_cpu_shm: bool = False
    """Copy GPU tensors to CPU shared-memory in the training process before handing off to
    the async checkpoint worker. Avoids CUDA IPC / NVLink fabric handles in the worker
    subprocess. Useful on MNNVL systems where fabric resources are exhausted.
    Only applies with the nvrx async strategy."""

    fully_parallel_load: bool = field(default=False, metadata={"argparse_meta": {"arg_names": ["--ckpt-fully-parallel-load"], "dest": "ckpt_fully_parallel_load"}})
    """Apply full load parallelization across DP for distributed checkpoints."""

    ckpt_fully_parallel_load_exchange_algo: Literal["broadcast", "gather_rounds", "gather_object"] = "broadcast"
    """Algorithm for fully parallel load of distributed checkpoints.
    "broadcast"(default): Broadcast the checkpoint from rank 0 to all other ranks.
    "gather_rounds": Gather the checkpoint from all ranks in rounds.
    "gather_object": Gather the checkpoint from all ranks in a single operation.
    """

    ckpt_fully_parallel_load_per_rank_objects: bool = False
    """Load ShardedObjects per-rank during fully parallel load of distributed checkpoints.
    When True, every rank reads all of its own ShardedObjects (RNG states,
    TE `_extra_state`, ...) directly from storage, which removes the WORLD-wide
    `all_gather_object` that otherwise exchanges them. Objects are
    content-addressable by `unique_key`, so the loaded values are identical.
    When False (default), the legacy gather-based object exchange is used."""

    ckpt_fully_parallel_save_process_group: Literal["dp", "ep_dp"] = "dp"
    """Process group for fully parallel save of distributed checkpoints.
    "dp"(default): Data parallel process group.
    "ep_dp": Expert data parallel process group.
    """

    ckpt_fully_parallel_load_process_group: Literal["dp", "ep_dp"] = "dp"
    """Process group for fully parallel load of distributed checkpoints.
    "dp"(default): Data parallel process group.
    "ep_dp": Expert data parallel process group.
    """

    ckpt_assume_constant_structure: bool = False
    """Assume the checkpoint structure is constant across saves to enable optimizations."""

    ckpt_pg_tensors_cache_path: Optional[str] = None
    """Directory of the parallelization-group distribution cache for fully parallel
    save/load of distributed checkpoints. When set, the expensive
    ``all_gather_object`` in ``determine_main_replica_uniform_distribution`` is
    replaced by a single per-group file read (the load and save distributions are
    loaded from this directory). Only safe when the config and world size match the
    run that created the cache (see ``--ckpt-pg-tensors-cache-create``); no
    existence/validity checks are performed, for the lowest possible latency.
    Default (None) preserves the original collective-based behaviour."""

    ckpt_pg_tensors_cache_create: bool = False
    """Create (rather than read) the parallelization-group distribution cache at
    ``--ckpt-pg-tensors-cache-path``. Set this for a single run with a matching
    config/world size: the collective runs as usual but both the save and load
    distributions are derived from that single gather and written to disk, one
    file per parallelization group. Subsequent runs set only
    ``--ckpt-pg-tensors-cache-path`` (leave this False) to skip the collective.
    Default: False."""

    ckpt_load_validate_sharding_integrity: bool = True
    """Whether to validate sharding access integrity when loading *and saving* a distributed
    checkpoint. When True (default), each tensor shard is checked to be accessed exactly once as
    main replica by some rank. Disabling skips this validation; on save this also skips the
    world-wide determine_global_metadata all_gather_object (otherwise run on the first save of a
    job)."""

    strict_fsdp_dtensor_load: bool = True
    """Whether to enforce strict loading for FSDP DTensor checkpoints. When False, allows partial loading."""

    dist_ckpt_strictness: Literal[
        "assume_ok_unexpected",
        "log_unexpected",
        "log_all",
        "raise_unexpected",
        "raise_all",
        "return_unexpected",
        "return_all",
        "ignore_all",
    ] = "assume_ok_unexpected"
    """Determine handling of key mismatch during checkpoint load. Check StrictHandling docs for flags meaning.
    NOTE: This flag controls only distributed checkpoint load from storage, not loading state dict into the model.
    For fsdp_dtensor checkpoints it covers model weights a partial load cannot supply, and
    assume_ok_unexpected raises like raise_unexpected there because a partial load never raises
    on its own. Use ignore_all to opt out."""

    dist_ckpt_save_pre_mcore_014: bool = False
    """Revert checkpointing simplifications introduced in Megatron-Core v0.14.
    This option affects only checkpoint saving format and will be removed soon
    (checkpoint load format is determined based on checkpoint metadata)."""

    dist_ckpt_optim_fully_reshardable: bool = False
    """Make optimizer distributed checkpoint fully reshardable (TP/PP/EP/DP) as opposed to plain DP reshardability."""

    distrib_optim_fully_reshardable_mem_efficient: bool = False
    """During distributed optimizer checkpoint save and load tries to use as little memory as possible
    by using Gloo (instead of NCCL) and only one rank for saving. Turn on only if experiencing host or device memory
    issues. Has affect only with `dist_ckpt_optim_fully_reshardable` flag."""

    save_tokenizer_assets: bool = True
    """Save tokenizer files to checkpoint directory. When enabled, saves all tokenizer artifacts
    (vocab files, special tokens, tokenizer config) to make checkpoints self-contained and portable.
    Set to False for performance-sensitive scenarios where tokenizer files are not needed."""

    replication: bool = False
    """If set, replication of local checkpoints is enabled. Needs to be enabled on all ranks."""

    replication_jump: int | None = None
    """Specifies `J`, the spacing between ranks storing replicas of a given rank's data. Replicas
    for rank `n` may be on ranks `n+J`, `n+2J`, ..., or `n-J`, `n-2J`, etc. This flag has an
    effect only if --replication is used. and must be consistent across all ranks."""

    replication_factor: int = 2
    """Number of machines storing the replica of a given rank's data."""

    verify_integrity: bool = False
    """Whether to hash checkpointing files during save and validate their integrity during load."""

    stream_ckpt_dequant: bool = False
    """Inference-only load path for models with quantized params (--fp8-param-gather or
    --fp4-param-gather). The distributed checkpoint load quantizes each destination param in place
    from a per-tensor high-precision scratch, instead of dequantizing the entire state dict to high
    precision before the load starts, which allocates a full high-precision replica of the model
    and can OOM on large models. The loaded state dict then holds the quantized params themselves,
    so it is weights-only: it requires --no-load-optim, refuses --finetune,
    --load-main-params-from-ckpt and any optimizer. Supports the tensorwise, mxfp8, blockwise and
    nvfp4 recipes (not delayed scaling) and, with --ckpt-fully-parallel-load, only the broadcast
    exchange algorithm. Pass it explicitly on the inference command line."""

    dist_ckpt_workers: int = 1
    """Number of workers for distributed checkpointing. Only used for async save; a synchronous
    torch_dist save always uses 1. If set to 1, the checkpointing is performed in a single
    process. For torch_dist the number of checkpoint files is
    ``saving ranks * dist_ckpt_workers``."""

    override_ckpt_iteration: int | None = None
    """Override the iteration stored in the loaded checkpoint. Also resets
    consumed_train_samples accordingly so the data loader replays samples from that
    iteration onward."""

    ckpt_drop_redundant_extra_state: bool = False
    """Drop TE `_extra_state` artifacts that carry no irreplaceable state (no FP8, or
    block/current FP8 scaling) from the distributed checkpoint, keeping them local instead
    of writing them. Only delayed-scaling `_extra_state` (amax history + scale) is ever
    needed and it is always persisted regardless of this flag. By default (flag off) all
    `_extra_state` are persisted, preserving the previous behavior. Older checkpoints load
    unchanged either way."""

    save_rng_state_per_dp_rank: bool = False
    """Save distinct RNG states for data-parallel ranks whose runtime RNG streams can diverge."""
    custom_manager_class: str | None = None
    """Fully qualified class name for a custom CheckpointManager implementation.
    When set, checkpoint operations will instantiate and delegate to this class instead of the default
    checkpoint manager. The custom class must implement the `CheckpointManager` protocol
    defined in `megatron.training.checkpoint_manager`.
    Example: ``'mypackage.checkpoint.MyCheckpointManager'``
    """

    @property
    def use_dist_ckpt(self) -> bool:
        """Whether ``ckpt_format`` names a distributed checkpoint (everything but ``torch``).

        Derived, never stored: ``update_use_dist_ckpt`` keeps the legacy ``args`` copy for the
        readers that still take their checkpoint settings from the argument namespace.
        """
        return self.ckpt_format != "torch"

    def validate(self) -> None:
        """Checks that need no other section. Raises only; it neither mutates nor warns.

        Run by ``ConfigContainerBase.validate()`` for the training and the inference container
        (every CLI entry point validates the container it builds before any service starts).
        Megatron-Bridge's subclass runs it from its own ``finalize()``, after its Bridge-only
        checks: this is the one set of checkpoint rules.
        """
        from megatron.training.utils import has_nvrx_checkpointing_async_support

        assert self.async_strategy in ["nvrx"], \
            f"async_strategy {self.async_strategy} is not supported. Available strategies: nvrx."

        if self.custom_manager_class is not None:
            from megatron.training.config.instantiate_utils import target_allowlist

            assert target_allowlist.is_allowed(self.custom_manager_class), (
                f"checkpoint.custom_manager_class {self.custom_manager_class!r} is not permitted by "
                "the _target_ allowlist. Register its package with "
                "megatron.training.config.target_allowlist.add_prefix('<package>.') first."
            )
        assert self.async_write_results_mp_mode in ["fork", "spawn", "forkserver"], (
            f"async_write_results_mp_mode {self.async_write_results_mp_mode!r} is not supported. "
            "Available modes: fork, spawn, forkserver."
        )

        # An asynchronous distributed save needs the persistent checkpoint worker (a legacy torch
        # save cannot be asynchronous at all: save_checkpoint rejects it). Megatron-Bridge makes
        # the same requirement; Megatron-LM used to warn and fall back to a synchronous save.
        if self.use_dist_ckpt and self.async_save:
            assert self.use_persistent_ckpt_worker, (
                "--async-save requires --use-persistent-ckpt-worker: an asynchronous distributed "
                "save needs the persistent checkpoint worker."
            )
            if self.ckpt_format in ["torch_dcp", "fsdp_dtensor"]:
                assert has_nvrx_checkpointing_async_support(), (
                    "A compatible nvidia-resiliency-ext installation is required to enable "
                    "async save with async_strategy='nvrx'."
                )

        if self.verify_integrity:
            assert self.ckpt_format == "torch_dist", \
                f"`verify_integrity` is only supported with torch_dist checkpoint format."

        if self.ckpt_convert_format is not None:
            assert self.ckpt_convert_save is not None
            assert self.load is not None

        assert self.non_persistent_ckpt_type in ['global', 'local', None], \
            'Currently only global and local checkpoints are supported'
        if self.non_persistent_ckpt_type == 'local':
            try:
                from nvidia_resiliency_ext.checkpointing.local.ckpt_managers.local_manager import (
                    LocalCheckpointManager,
                )
            except ModuleNotFoundError as e:
                raise RuntimeError('nvidia_resiliency_ext is required for local checkpointing') from e
            assert self.non_persistent_local_ckpt_dir is not None, \
                "Tried to use local checkpointing without specifying --local-ckpt-dir!"

        # A save directory without a periodic interval (None or 0) saves at the end of training and
        # on the exit paths only; the same rule for both frameworks (Megatron-Bridge's loops read
        # it this way, Megatron-LM used to require an interval).
        if self.save_interval is not None:
            assert self.save_interval >= 0, \
                "save_interval must be non-negative (None or 0 disables the periodic saves)"
        if self.save_retain_interval is not None:
            assert self.save_interval, "save_retain_interval requires a positive save_interval"
            assert self.save_retain_interval > 0, "save_retain_interval must be positive"
            assert self.save_retain_interval % self.save_interval == 0, \
                "save_retain_interval must be divisible by save_interval"
            assert self.most_recent_k in (None, -1), \
                "save_retain_interval and most_recent_k cannot be enabled together"

        # The PG-distribution cache stores one file per parallelization group, keyed by that
        # group's ordered global ranks, and each file holds both the save and the load
        # distribution derived from one gather over that group. A single create run (even one
        # that only loads) therefore covers later saves only when save and load use the same
        # group; otherwise a read run finds no cache file for the other side's group.
        if self.ckpt_pg_tensors_cache_path is not None:
            assert (
                self.ckpt_fully_parallel_save_process_group
                == self.ckpt_fully_parallel_load_process_group
            ), (
                "--ckpt-pg-tensors-cache-path requires --ckpt-fully-parallel-save-process-group and "
                "--ckpt-fully-parallel-load-process-group to be identical, but got "
                f"save='{self.ckpt_fully_parallel_save_process_group}' and "
                f"load='{self.ckpt_fully_parallel_load_process_group}'. The cache is keyed by the "
                "parallelization group, so with mixed groups a run that creates the cache for one "
                "side leaves the other side without a cache file."
            )

        if self.load_main_params_from_ckpt:
            assert not self.load_optim, (
                'load_main_params_from_ckpt must be used with load_optim=False '
                '(--load-main-params-from-ckpt with --no-load-optim).'
            )

        if self.stream_ckpt_dequant:
            # Inference-only load path: the loaded state dict holds the re-quantized params
            # themselves, so nothing that consumes the loaded values in high precision (optimizer
            # main params) may run. `load_checkpoint` additionally refuses any optimizer. The
            # precision-recipe rule stays in validate_args until the recipe is config-owned.
            assert not self.load_optim and not self.finetune, (
                '--stream-ckpt-dequant is an inference-only load path: it requires --no-load-optim '
                'and cannot be used with --finetune.'
            )
            assert not self.load_main_params_from_ckpt, (
                '--stream-ckpt-dequant cannot be used with --load-main-params-from-ckpt: the main '
                'params would be initialized from the re-quantized params instead of the '
                'high-precision checkpoint values.'
            )
            assert (
                not self.fully_parallel_load
                or self.ckpt_fully_parallel_load_exchange_algo == 'broadcast'
            ), (
                '--stream-ckpt-dequant supports --ckpt-fully-parallel-load only with '
                '--ckpt-fully-parallel-load-exchange-algo broadcast.'
            )

        if self.override_ckpt_iteration is not None:
            assert not self.finetune, \
                "Cannot override checkpoint iteration together with finetune flag."

        if self.replication_jump and not self.replication:
            raise AssertionError(
                "--replication-jump was specified without --replication; pass --replication or "
                "drop the jump (Megatron-LM used to ignore it)."
            )
        if self.replication:
            assert self.replication_jump is not None, \
                "--replication requires the value of --replication-jump!"
            assert self.non_persistent_ckpt_type == "local", (
                "--replication requires args.non_persistent_ckpt_type == 'local', but got: "
                f"{self.non_persistent_ckpt_type}"
            )


@dataclass(kw_only=True)
class TokenizerConfig:
    """Configuration settings for the tokenizers."""

    vocab_size: int = None
    """Size of vocab before EOD or padding."""

    padded_vocab_size: int = None
    """Vocabulary size of the model (padded to be divisible by tensor model parallel size). 
    If not provided, it will be automatically calculated from vocab-size."""

    pad_vocab_size: bool = True
    """Whether to pad vocab size of the model automatically if padded_vocab_size is not provided."""

    vocab_file: str = None
    """Path to the vocab file."""

    merge_file: str = None
    """Path to the BPE merge file."""

    vocab_extra_ids: int = 0
    """Number of additional vocabulary tokens. They are used for span masking in the T5 model."""

    tokenizer_type: Literal[
        "BertWordPieceLowerCase",
        "BertWordPieceCase",
        "GPT2BPETokenizer",
        "SentencePieceTokenizer",
        "GPTSentencePieceTokenizer",
        "HuggingFaceTokenizer",
        "Llama2Tokenizer",
        "TikTokenizer",
        "NullTokenizer",
        "SFTTokenizer",
        ] = field(
                default=None,
                metadata={
                    "argparse_meta": {
                        "choices": [
                            "BertWordPieceLowerCase",
                            "BertWordPieceCase",
                            "GPT2BPETokenizer",
                            "SentencePieceTokenizer",
                            "GPTSentencePieceTokenizer",
                            "HuggingFaceTokenizer",
                            "Llama2Tokenizer",
                            "TikTokenizer",
                            "MultimodalTokenizer",
                            "NullTokenizer",
                            "NullMultimodalTokenizer",
                            "SFTTokenizer",
                        ]
                    }
                }
            )
    """What type of tokenizer to use."""

    tokenizer_model: str = None
    """Path to the tokenizer model."""

    metadata_path: str | None = field(default=None, metadata={"argparse_meta": {"arg_names": ["--tokenizer-metadata"]}})
    """Path to the tokenizer metadata file in json format."""

    special_tokens: Optional[list[str]] = field(default=None, metadata={"argparse_meta": {"arg_names": ["--tokenizer-special-tokens"]}})
    """List of special tokens. For TikTokenizer needs to have 
    ["<unk>", "<s>", "</s>", "<mask>", "<pad>", "<cls>", "<sep>"]"""

    tiktoken_pattern: Literal[
        "v1",
        "v2",
    ] = None
    """Which tiktoken pattern to use. Options: [v1, v2]"""

    tiktoken_num_special_tokens: int = 1000
    """Number of special tokens in tiktoken tokenizer."""

    tokenizer_sentencepiece_legacy: bool = False
    """SentencePiece tokenizer wrapper legacy behavior. Allows special tokens usage."""

    tokenizer_sentencepiece_ignore_extra_whitespaces: bool = True
    """Whether to ignore extra whitespaces in the input text while encoding."""

    tokenizer_hf_no_use_fast: bool = False
    """Whether to use fast HuggingFace tokenizer."""

    tokenizer_hf_no_include_special_tokens: bool = False
    """Converting text to ids will not include special for HuggingFace tokenizer."""

    trust_remote_code: bool = False
    """Whether or not to allow PreTrainedTokenizer to execute remote code."""

    null_tokenizer_eod_id: int = None
    """EOD token id for NullTokenizer. Defaults to `vocab_size - 1`."""

    null_tokenizer_pad_id: int = -1
    """Pad token id for NullTokenizer. Defaults to -1 (no pad token). 
    Set to a value outside the dataset to avoid masking real tokens."""

    chat_template: Optional[str] = None
    """Custom chat template in jinja format for conversation formatting."""

    use_gigatoken: Optional[bool] = False
    """Whether to use faster implementation of tokenizers (gigatoken)"""

    sft_tokenizer_prompt_format: str = "nemotron-h-aligned"
    """SFT prompt format."""

    trust_remote_class: bool = False
    """Whether or not to allow MegatronTokenizer to execute remote class code."""


@dataclass(kw_only=True)
class MultiModalTokenizerConfig(TokenizerConfig):
    """Extended tokenizer config with additional settings for multimodal-model tokenizers."""

    tokenizer_type: Literal[
        "MultimodalTokenizer",
        "NullMultimodalTokenizer",
    ] = None
    """What type of tokenizer to use."""

    tokenizer_prompt_format: Literal["mistral", "llama3", "chatml", "nvlm-yi-34b", "qwen2p0", "qwen2p5", "llama3p1", "nemotron5", "nemotron5-aligned", "llama_nemotron_8b", "nemotron6-moe"] | None = None
    """Prompt format to use with the tokenizer."""

    image_tag_type: Literal["nvlm", "internvl", ""] | None = None
    """Surround image tokens with tags."""

    force_system_message: bool = False
    """Force a specific system message."""

    tokenizer_keep_history_thinking: bool = False
    """Preserve thinking traces in conversation history."""
