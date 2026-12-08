# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Checkpoint settings are owned by CheckpointConfig; the CLI and the containers agree on them."""

from argparse import Namespace
from dataclasses import asdict, fields, replace
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from megatron.core.distributed import TorchFullyShardedDataParallelConfig
from megatron.rl.config import add_rl_args, rollout_inference_container_from_args
from megatron.training import async_utils, global_vars, training
from megatron.training.argument_utils import (
    _default_config_from_args,
    checkpoint_config_from_args,
    inference_cfg_container_from_args,
    pretrain_cfg_container_from_args,
    project_checkpoint_policy,
)
from megatron.training.arguments import parse_args, validate_args
from megatron.training.config import (
    AlgorithmConfigContainer,
    CheckpointConfig,
    InferenceConfigContainer,
    InferenceSetupConfig,
    RLConfig,
    RootConfigContainer,
)
from megatron.training.utils import common_utils

MODEL_ARGV = (
    "--num-layers 2 --hidden-size 128 --num-attention-heads 8 --micro-batch-size 1 "
    "--global-batch-size 8 --seq-length 32 --max-position-embeddings 32"
).split()

CLI_CASE = (
    "--save /ckpt/out --save-interval 10 --save-retain-interval 20 --load /ckpt/in "
    "--no-save-optim --no-load-rng --no-ckpt-fully-parallel-save --ckpt-fully-parallel-load "
    "--dist-ckpt-workers 4 --override-ckpt-iteration 7 --ckpt-drop-redundant-extra-state "
    "--async-save --use-persistent-ckpt-worker --dist-ckpt-strictness log_all"
).split()


def _parsed(*extra):
    with patch("sys.argv", ["test_checkpoint_ownership.py", *MODEL_ARGV, *extra]):
        return parse_args()


def _validated(*extra, defaults=None):
    return validate_args(_parsed(*extra), defaults or {})


def _inference_container(**checkpoint_kwargs):
    return InferenceConfigContainer(
        model=None,
        checkpoint=CheckpointConfig(**checkpoint_kwargs),
        inference=InferenceSetupConfig(),
    )


def _rl_root(training, **rl):
    """An RL run's root container around `training`."""
    return RootConfigContainer(
        training=training,
        inference=_inference_container(),
        algorithm=AlgorithmConfigContainer(rl=RLConfig(perform_rl_step=True, **rl)),
    )


def test_cli_and_native_settings_match_without_aliasing():
    args = _validated(*CLI_CASE)
    config = checkpoint_config_from_args(args)
    native = CheckpointConfig(
        save="/ckpt/out",
        save_interval=10,
        save_retain_interval=20,
        load="/ckpt/in",
        save_optim=False,
        load_rng=False,
        fully_parallel_save=False,
        fully_parallel_load=True,
        dist_ckpt_workers=4,
        override_ckpt_iteration=7,
        ckpt_drop_redundant_extra_state=True,
        async_save=True,
        use_persistent_ckpt_worker=True,
        dist_ckpt_strictness="log_all",
    )
    assert asdict(config) == asdict(native)
    assert config.use_dist_ckpt is True
    # The section is a snapshot: later edits to args must not leak into it.
    args.save = "/elsewhere"
    args.no_save_optim = False
    assert config.save == "/ckpt/out" and config.save_optim is False


def test_the_deprecated_flags_are_inert_and_not_fields():
    args = _validated("--use-dist-ckpt", "--dist-ckpt-format", "x", "--ckpt-fully-parallel-save")
    config = checkpoint_config_from_args(args)
    assert config == CheckpointConfig()
    for name in ("use_dist_ckpt_deprecated", "dist_ckpt_format_deprecated"):
        assert name not in asdict(config)


@pytest.mark.parametrize("argv", [(), tuple(CLI_CASE)])
def test_projection_is_the_inverse_of_the_factory(argv):
    args = _validated(*argv)
    before = dict(vars(args))
    config = checkpoint_config_from_args(args)
    # A validated namespace projects its own section onto itself.
    assert vars(project_checkpoint_policy(args, config)) == before
    other = replace(
        config,
        save="/other",
        save_optim=False,
        load_rng=False,
        fully_parallel_save=False,
        fully_parallel_load=True,
        ckpt_format="torch",
        dist_ckpt_workers=9,
    )
    projected = project_checkpoint_policy(args, other)
    assert checkpoint_config_from_args(projected) == other
    assert projected.no_save_optim is True and projected.no_load_rng is True
    assert projected.ckpt_fully_parallel_save is False and projected.use_dist_ckpt is False
    # The live namespace is never written.
    assert dict(vars(args)) == before


def test_a_sparse_namespace_keeps_the_field_defaults():
    config = checkpoint_config_from_args(Namespace(save="/s", save_interval=3))
    assert config == CheckpointConfig(save="/s", save_interval=3)
    aliased = checkpoint_config_from_args(
        Namespace(save_optim=True, no_save_optim=True, ckpt_fully_parallel_save=False)
    )
    assert aliased.save_optim is False and aliased.fully_parallel_save is False


@pytest.mark.parametrize(
    "name, alias",
    [
        ("save_optim", "no_save_optim"),
        ("save_rng", "no_save_rng"),
        ("load_optim", "no_load_optim"),
        ("load_rng", "no_load_rng"),
        ("fully_parallel_save", "ckpt_fully_parallel_save"),
        ("fully_parallel_load", "ckpt_fully_parallel_load"),
    ],
)
@pytest.mark.parametrize("spelling", ["canonical", "alias", "both", "none"])
@pytest.mark.parametrize("value", [True, False])
def test_projection_round_trips_every_spelling_of_the_aliased_fields(name, alias, spelling, value):
    """The persisted arguments reconstruct the effective policy whatever spelling the namespace
    uses for an aliased field (a namespace built in Python carries the canonical name, a parsed
    one the CLI alias, a sparse one neither), and the live namespace is never written."""
    negative = alias.startswith("no_")
    attrs = {}
    if spelling in ("canonical", "both"):
        attrs[name] = not value  # The namespace starts against the policy.
    if spelling in ("alias", "both"):
        attrs[alias] = value if negative else not value
    args = Namespace(**attrs)
    before = dict(vars(args))
    effective = replace(checkpoint_config_from_args(args), **{name: value})
    projected = project_checkpoint_policy(args, effective)
    assert getattr(checkpoint_config_from_args(projected), name) is value
    assert checkpoint_config_from_args(projected) == effective
    assert dict(vars(args)) == before
    if spelling == "canonical":
        assert not hasattr(projected, alias)  # No second spelling is introduced.


@pytest.mark.parametrize(
    "argv, match",
    [
        (["--ckpt-convert-format", "torch"], None),
        (["--ckpt-convert-format", "torch", "--ckpt-convert-save", "/c"], None),
        (["--save-interval", "-1"], "save_interval must be non-negative"),
        (["--save-retain-interval", "20"], "requires a positive save_interval"),
        (
            ["--save", "/s", "--save-interval", "10", "--save-retain-interval", "15"],
            "divisible by save_interval",
        ),
        (
            ["--non-persistent-ckpt-type", "local", "--non-persistent-save-interval", "5"],
            "without specifying --local-ckpt-dir",
        ),
        (["--load-main-params-from-ckpt"], "must be used with load_optim=False"),
        (["--stream-ckpt-dequant", "--no-load-optim", "--finetune"], "inference-only load path"),
        (
            ["--stream-ckpt-dequant", "--no-load-optim", "--load-main-params-from-ckpt"],
            "cannot be used with --load-main-params-from-ckpt",
        ),
        (
            [
                "--stream-ckpt-dequant",
                "--no-load-optim",
                "--ckpt-fully-parallel-load",
                "--ckpt-fully-parallel-load-exchange-algo",
                "gather_rounds",
            ],
            "only with",
        ),
        (["--override-ckpt-iteration", "3", "--finetune"], "Cannot override checkpoint iteration"),
        (["--replication"], "requires the value of --replication-jump"),
        (["--replication", "--replication-jump", "2"], "non_persistent_ckpt_type == 'local'"),
        (["--replication-jump", "2"], "without --replication"),
        (["--async-save"], "requires --use-persistent-ckpt-worker"),
        (
            [
                "--ckpt-pg-tensors-cache-path",
                "/cache",
                "--ckpt-fully-parallel-load-process-group",
                "ep_dp",
            ],
            "requires --ckpt-fully-parallel-save-process-group",
        ),
        (["--verify-integrity", "--ckpt-format", "torch"], "only supported with torch_dist"),
    ],
)
def test_the_section_rejects_what_validate_args_rejected(argv, match):
    """The checkpoint rules validate_args used to assert belong to CheckpointConfig.validate():
    validate_args accepts these inputs, the section and the container a CLI run builds reject
    them with the legacy messages (every entry point validates its container before any service
    starts)."""
    args = _validated(*argv)
    with pytest.raises(AssertionError, match=match):
        checkpoint_config_from_args(args).validate()
    with pytest.raises(AssertionError, match=match):
        inference_cfg_container_from_args(args, build_model_config=False).validate()


def test_validation_accepts_what_validate_args_accepted():
    # A save directory without a periodic interval (unset or 0) is accepted: it saves at the end
    # of training and on the exit paths only, as Megatron-Bridge reads it.
    for argv in (
        [],
        CLI_CASE,
        ["--async-save", "--use-persistent-ckpt-worker"],
        ["--async-save", "--ckpt-format", "torch"],  # rejected by save_checkpoint, not here
        ["--replication-jump", "0"],  # a zero jump is not a jump
        ["--save", "/s"],
        ["--save", "/s", "--save-interval", "0"],
    ):
        args = _validated(*argv)
        checkpoint_config_from_args(args).validate()
        inference_cfg_container_from_args(args, build_model_config=False).validate()


def test_inference_defaults_apply_before_the_checkpoint_checks():
    defaults = {"no_load_optim": True, "no_load_rng": True}
    args = _validated("--stream-ckpt-dequant", "--load", "/ckpt", defaults=defaults)
    assert args.no_load_optim is True
    cfg = inference_cfg_container_from_args(args, build_model_config=False)
    cfg.validate()
    assert cfg.checkpoint.load_optim is False and cfg.checkpoint.stream_ckpt_dequant is True
    without_defaults = _validated("--stream-ckpt-dequant", "--load", "/ckpt")
    with pytest.raises(AssertionError, match="requires --no-load-optim"):
        inference_cfg_container_from_args(without_defaults, build_model_config=False).validate()


@pytest.mark.parametrize("supported", [False, True])
def test_an_async_save_needs_the_worker_before_the_format_capability(monkeypatch, supported):
    from megatron.training import utils

    monkeypatch.setattr(utils, "has_nvrx_checkpointing_async_support", lambda: supported)
    # The worker requirement is reported first, whatever the capability; with the worker, the
    # torch_dcp / fsdp_dtensor formats need the NVRx capability.
    with pytest.raises(AssertionError, match="requires --use-persistent-ckpt-worker"):
        CheckpointConfig(async_save=True, ckpt_format="torch_dcp").validate()
    config = CheckpointConfig(
        async_save=True, ckpt_format="torch_dcp", use_persistent_ckpt_worker=True
    )
    if supported:
        config.validate()
    else:
        with pytest.raises(AssertionError, match="nvidia-resiliency-ext"):
            config.validate()


def test_construction_runs_no_checks():
    """A section constructs with any values; the checks run in validate()."""
    config = CheckpointConfig(save="/ckpt", save_interval=-1)
    with pytest.raises(AssertionError):
        config.validate()
    config = CheckpointConfig(verify_integrity=True, ckpt_format="torch", async_strategy="other")
    with pytest.raises(AssertionError, match="async_strategy"):
        config.validate()


@pytest.mark.parametrize(
    "setup, match",
    [
        (
            dict(ddp=TorchFullyShardedDataParallelConfig(), checkpoint=dict(ckpt_format="torch")),
            "--use-torch-fsdp2 requires",
        ),
        (dict(checkpoint=dict(ckpt_format="torch_dcp")), "only tested with FSDP"),
        (dict(ddp=dict(use_megatron_fsdp=True)), "Megatron-FSDP requires"),
        (dict(checkpoint=dict(ckpt_format="fsdp_dtensor")), "only tested with Megatron FSDP"),
        (
            dict(
                dist=dict(use_gloo_process_groups=False),
                optimizer=dict(use_distributed_optimizer=True),
                checkpoint=dict(ckpt_format="torch"),
            ),
            None,
        ),
        (
            dict(
                optimizer=dict(overlap_param_gather=True),
                checkpoint=dict(save="/s", save_interval=1, save_params_interval=1),
            ),
            None,
        ),
    ],
)
def test_training_container_checks_the_format_against_its_other_sections(run_config, setup, match):
    for section, values in setup.items():
        if isinstance(values, dict):
            for name, value in values.items():
                setattr(getattr(run_config, section), name, value)
        else:
            setattr(run_config, section, values)
    with pytest.raises(AssertionError, match=match):
        run_config.validate()


@pytest.mark.parametrize("optimizer", ["adam", "sgd", "muon", "dist_muon"])
def test_legacy_checkpoint_gloo_requirement_follows_optimizer_kind(run_config, optimizer):
    run_config.optimizer.optimizer = optimizer
    run_config.optimizer.use_distributed_optimizer = True
    run_config.dist.use_gloo_process_groups = False
    run_config.checkpoint.ckpt_format = "torch"

    if optimizer in ("adam", "sgd"):
        with pytest.raises(AssertionError):
            run_config.validate()
    else:
        # The gloo rule lets the future layer-wise path through; the optimizer section then
        # rejects the legacy torch format, which does not save the layer-wise state.
        with pytest.raises(ValueError, match="--ckpt-format torch does not save"):
            run_config.validate()
        # Validation does not resolve the layer-wise path in place.
        assert run_config.optimizer.optimizer == optimizer
        assert run_config.optimizer.use_distributed_optimizer is True
        assert run_config.optimizer.use_layer_wise_distributed_optimizer is False


@pytest.mark.parametrize(
    "optimizer, convert_format, save_optim, skip_train, rejected",
    [
        ("muon", "torch", True, False, True),
        ("dist_muon", "torch", True, False, True),
        # The sharded format saves the layer-wise state.
        ("muon", "torch_dist", True, False, False),
        # A model-only conversion, or one that builds no optimizer, saves no optimizer state.
        ("muon", "torch", False, False, False),
        ("muon", "torch", True, True, False),
        # The standard DistributedOptimizer keeps its legacy parameter-state save.
        ("adam", "torch", True, False, False),
    ],
)
def test_torch_conversion_rejects_saving_layer_wise_optimizer_state(
    run_config, optimizer, convert_format, save_optim, skip_train, rejected
):
    run_config.optimizer.optimizer = optimizer
    run_config.optimizer.use_distributed_optimizer = True
    run_config.checkpoint = CheckpointConfig(
        load="/ckpt",
        ckpt_convert_format=convert_format,
        ckpt_convert_save="/converted",
        save_optim=save_optim,
    )
    run_config.validation.skip_train = skip_train

    if rejected:
        with pytest.raises(ValueError, match="--ckpt-convert-format torch does not save"):
            run_config.validate()
    else:
        run_config.validate()


def test_inference_container_does_not_require_training_wrappers():
    # Inference has no DDP wrapper; its checkpoint format selects the load backend.
    for ckpt_format in ("torch", "torch_dist", "torch_dcp", "fsdp_dtensor"):
        _inference_container(ckpt_format=ckpt_format).validate()


@pytest.fixture
def warnings_log(monkeypatch):
    from megatron.training import utils

    log = []
    monkeypatch.setattr(utils, "warn_rank_0", lambda message, rank=None: log.append(message))
    return log


def _conversion():
    return dict(ckpt_convert_format="torch", ckpt_convert_save="/converted", load="/ckpt")


@pytest.mark.parametrize("inference", [False, True])
def test_finalize_derives_the_conversion_exit_flag_once(
    monkeypatch, run_config, warnings_log, inference
):
    """The one derivation left on the section (a conversion run exits on a missing checkpoint)
    runs at finalize on both containers; the training container adds the skip_train rule."""
    if inference:
        cfg = _inference_container(**_conversion())
    else:
        cfg = run_config
        cfg.checkpoint = CheckpointConfig(**_conversion())
        cfg.validation.skip_train = True
        cfg.train.micro_batch_size = 1
        monkeypatch.setattr(global_vars, "_GLOBAL_ARGS", Namespace(batch_parallel_size=1))
    cfg.validate()
    assert cfg.checkpoint.exit_on_missing_checkpoint is False and warnings_log == []
    cfg.finalize()
    checkpoint = cfg.checkpoint
    assert checkpoint.exit_on_missing_checkpoint is True
    assert checkpoint.load_optim is inference
    assert len(warnings_log) == (0 if inference else 1)
    # Already derived: a second finalize changes nothing and repeats no warning.
    cfg.finalize()
    assert len(warnings_log) == (0 if inference else 1)


@pytest.mark.parametrize("skip", ["skip_train", "rl_skip_optimizer"])
def test_the_invalid_combinations_are_errors_not_flips(monkeypatch, run_config, warnings_log, skip):
    """What validate_args used to warn about and rewrite is rejected by validate() (as
    Megatron-Bridge does): an asynchronous distributed save without the persistent worker, a
    replication jump without replication. The legacy conditions still bound the rules."""
    with pytest.raises(AssertionError, match="requires --use-persistent-ckpt-worker"):
        _inference_container(async_save=True, ckpt_format="torch_dist").validate()
    with pytest.raises(AssertionError, match="without --replication"):
        _inference_container(replication_jump=3).validate()
    # The worker rule applies to distributed formats only: a legacy torch async save is rejected
    # later, by save_checkpoint, as before.
    legacy_torch = _inference_container(async_save=True, ckpt_format="torch")
    legacy_torch.validate()
    legacy_torch.finalize()
    assert legacy_torch.checkpoint.async_save is True
    # A zero jump is not "a jump".
    zero_jump = _inference_container(replication_jump=0)
    zero_jump.validate()
    zero_jump.finalize()
    assert zero_jump.checkpoint.replication_jump == 0
    # A run that builds no optimizer has no optimizer state to load: --skip-train (under an RL
    # step too) and --rl-skip-optimizer disable the load, once. The training container derives it
    # for skip_train; the RL section's skip is the root container's to derive.
    run_config.validation.skip_train = skip == "skip_train"
    root = _rl_root(run_config, rl_skip_optimizer=skip == "rl_skip_optimizer")
    run_config.train.micro_batch_size = 1
    monkeypatch.setattr(global_vars, "_GLOBAL_ARGS", Namespace(batch_parallel_size=1))
    monkeypatch.setattr(type(root), "_validate_rl", lambda *a, **k: None)
    root.finalize()
    assert run_config.checkpoint.load_optim is False
    assert warnings_log == ['enabling --no-load-optim: the run builds no optimizer.']


@pytest.mark.parametrize("cli", [False, True], ids=["native", "cli"])
def test_a_run_without_an_optimizer_accepts_the_streaming_load(run_config, warnings_log, cli):
    """--stream-ckpt-dequant requires load_optim off; it is left unset here. A rollout-only run is
    rejected while it builds its optimizer and accepted under --rl-skip-optimizer: the root
    container tells the training container's validation that the run builds no optimizer, and
    its finalize() derives the load policy. validate_args does not parse the RL flags, so a CLI
    run and a native root take the same path."""

    def run(**skips):
        rl = dict(perform_rl_step=True, rl_rollout_only=True, **skips)
        if cli:
            flags = ["--" + name.replace("_", "-") for name in rl]
            argv = ["--stream-ckpt-dequant", "--train-iters", "10", *flags]
            with patch("sys.argv", ["test_checkpoint_ownership.py", *MODEL_ARGV, *argv]):
                args = validate_args(parse_args(extra_args_provider=add_rl_args), {})
            training = pretrain_cfg_container_from_args(args)
            return RootConfigContainer(
                training=training,
                inference=rollout_inference_container_from_args(args, training),
                algorithm=AlgorithmConfigContainer(rl=_default_config_from_args(RLConfig, args)),
            )
        run_config.checkpoint = CheckpointConfig(stream_ckpt_dequant=True)
        run_config.train.micro_batch_size, run_config.train.train_iters = 1, 10
        return _rl_root(run_config, **{k: v for k, v in rl.items() if k != "perform_rl_step"})

    with pytest.raises(AssertionError, match="requires --no-load-optim"):
        run(rl_skip_trainer_logprobs=True).validate()
    root = run(rl_skip_optimizer=True, rl_skip_trainer_logprobs=True)
    checkpoint = root.training.checkpoint
    before = asdict(checkpoint)
    root.validate()
    assert asdict(checkpoint) == before and checkpoint.load_optim is True
    # The training container on its own does not know of the RL section's skip.
    with pytest.raises(AssertionError, match="requires --no-load-optim"):
        root.training.validate()
    root.finalize()
    root.finalize()
    assert checkpoint.load_optim is False
    assert len(warnings_log) == 1


def test_set_global_variables_finalizes_an_inference_container(monkeypatch):
    args = _validated()
    cfg = inference_cfg_container_from_args(args, build_model_config=False)
    for name, value in _conversion().items():
        setattr(cfg.checkpoint, name, value)
    assert cfg.checkpoint.exit_on_missing_checkpoint is False
    for name in ("_GLOBAL_ARGS", "_GLOBAL_ROOT_CONFIG_CONTAINER"):
        monkeypatch.setattr(global_vars, name, None)
    services = Mock()
    monkeypatch.setattr(global_vars, "initialize_runtime_services", services)
    monkeypatch.setattr(global_vars, "_set_train_state", Mock())
    with patch("megatron.training.utils.warn_rank_0"):
        global_vars.set_global_variables(args, cfg)
    assert cfg._finalized
    assert cfg.checkpoint.exit_on_missing_checkpoint is True
    services.assert_called_once_with(args, build_tokenizer=True, training=False)


# ---- consumers read the owner, with the namespace stripped and with the namespace disagreeing ----

CHECKPOINT_NAMES = tuple(f.name for f in fields(CheckpointConfig)) + (
    "no_save_optim",
    "no_save_rng",
    "no_load_optim",
    "no_load_rng",
    "ckpt_fully_parallel_save",
    "ckpt_fully_parallel_load",
    "use_dist_ckpt",
)


def _args_without_checkpoint(args):
    """The parsed namespace with every checkpoint-owned name removed."""
    for name in CHECKPOINT_NAMES:
        if hasattr(args, name):
            delattr(args, name)
    return args


def _args_contradicting(args, checkpoint):
    """The parsed namespace with every checkpoint-owned name set against the section."""
    for item in fields(CheckpointConfig):
        value = getattr(checkpoint, item.name)
        if isinstance(value, bool):
            setattr(args, item.name, not value)
        elif isinstance(value, str) or value is None:
            setattr(args, item.name, "/contradiction")
        elif isinstance(value, int):
            setattr(args, item.name, value + 7)
    for name in ("save_optim", "save_rng", "load_optim", "load_rng"):
        setattr(args, f"no_{name}", getattr(checkpoint, name))
    args.ckpt_fully_parallel_save = not checkpoint.fully_parallel_save
    args.ckpt_fully_parallel_load = not checkpoint.fully_parallel_load
    args.use_dist_ckpt = not checkpoint.use_dist_ckpt
    return args


@pytest.mark.parametrize("namespace", ["stripped", "contradicting"])
@pytest.mark.parametrize("async_save", [False, True])
def test_async_finalization_follows_the_section(monkeypatch, run_config, namespace, async_save):
    run_config.checkpoint.async_save = async_save
    args = _validated()
    args = (
        _args_without_checkpoint(args)
        if namespace == "stripped"
        else _args_contradicting(args, run_config.checkpoint)
    )
    monkeypatch.setattr(async_utils, "get_args", lambda: args, raising=False)
    queue = Mock()
    monkeypatch.setattr(async_utils, "_async_calls_queue", queue)
    monkeypatch.setattr(async_utils, "_tag_current_span_call_idx", Mock())
    monkeypatch.setattr(async_utils, "is_empty_async_queue", lambda: True)
    async_utils.maybe_finalize_async_save(blocking=False)
    assert queue.maybe_finalize_async_calls.called is async_save


@pytest.mark.parametrize("persistent", [False, True])
def test_lazy_async_queue_follows_the_section(monkeypatch, run_config, persistent):
    """The lazy queue used to read use_persistent_ckpt_worker through a getattr with a False
    default, which a stripped namespace alone would not catch; the namespace disagrees instead."""
    core = pytest.importorskip("nvidia_resiliency_ext.checkpointing.async_ckpt.core")
    run_config.checkpoint.use_persistent_ckpt_worker = persistent
    args = _validated()
    args.use_persistent_ckpt_worker = not persistent
    monkeypatch.setattr(async_utils, "get_args", lambda: args, raising=False)
    monkeypatch.setattr(async_utils, "_async_calls_queue", None)
    queue_cls = Mock()
    monkeypatch.setattr(core, "AsyncCallsQueue", queue_cls)
    async_utils._get_async_calls_queue()
    queue_cls.assert_called_once_with(persistent=persistent)


@pytest.mark.parametrize("section_saves", [False, True])
def test_autoresume_saves_only_when_the_section_has_a_save_directory(
    monkeypatch, run_config, section_saves
):
    run_config.checkpoint.save = "/section/save" if section_saves else None
    args = _validated()
    args.save = None if section_saves else "/namespace/save"
    monkeypatch.setattr(global_vars, "_GLOBAL_ARGS", args)
    autoresume = SimpleNamespace(termination_requested=lambda: True, request_resume=Mock())
    monkeypatch.setattr(common_utils, "get_adlr_autoresume", lambda: autoresume)
    monkeypatch.setattr(
        common_utils,
        "get_train_state",
        lambda: SimpleNamespace(num_floating_point_operations_so_far=456),
    )
    monkeypatch.setattr(common_utils.torch.distributed, "barrier", Mock())
    monkeypatch.setattr(common_utils.torch.distributed, "get_rank", lambda: 0)
    save = Mock()
    monkeypatch.setattr("megatron.training.checkpointing.save_checkpoint", save)
    with pytest.raises(SystemExit):
        common_utils.check_adlr_autoresume_termination(3, [], None, None)
    assert save.called is section_saves
    if section_saves:
        # The save gets the run's FLOP count, which save_checkpoint requires.
        assert save.call_args.args == (3, [], None, None, 456)


def test_fault_tolerance_sees_the_finalized_checkpoint_policy(monkeypatch, run_config):
    """pretrain() finalizes the container before fault tolerance captures the checkpoint policy
    (save directory, async mode): the setup sees the derived values, here the conversion run's
    exit flag."""
    run_config.checkpoint = CheckpointConfig(save="/ckpt/out", **_conversion())
    run_config.train.micro_batch_size = 1
    monkeypatch.setattr(global_vars, "_GLOBAL_ARGS", Namespace(batch_parallel_size=1))
    seen = []

    class StopAtFaultTolerance(Exception):
        pass

    def setup(config, *, checkpoint_dir, async_save):
        assert config is run_config.fault_tolerance
        assert checkpoint_dir == run_config.checkpoint.save
        assert async_save == run_config.checkpoint.async_save
        seen.append(global_vars.get_run_config().checkpoint.exit_on_missing_checkpoint)
        raise StopAtFaultTolerance  # Before initialize_megatron.

    monkeypatch.setattr(training.ft_integration, "setup", setup)
    with patch("megatron.training.utils.warn_rank_0"), pytest.raises(StopAtFaultTolerance):
        training.pretrain(run_config, None, None, None)
    assert seen == [True] and run_config._finalized


# ---- the cross-section rules reach every CLI entry point ----


@pytest.mark.parametrize(
    "argv, defaults, match",
    [
        (["--ckpt-format", "fsdp_dtensor"], None, "only tested with Megatron FSDP"),
        # The inference entry points build a container without ddp or optimizer sections; the
        # CLI check does not depend on which container the entry point builds.
        (
            ["--ckpt-format", "fsdp_dtensor"],
            {"no_load_rng": True, "no_load_optim": True},
            "only tested with Megatron FSDP",
        ),
        (["--ckpt-format", "torch_dcp"], None, "only tested with FSDP"),
    ],
)
def test_validate_args_keeps_the_cross_section_checks_for_every_entry_point(argv, defaults, match):
    with pytest.raises(AssertionError, match=match):
        _validated(*argv, defaults=defaults)


def test_the_cli_gloo_check_sees_the_rewritten_distributed_optimizer(monkeypatch):
    """validate_args turns the distributed optimizer on for Megatron-FSDP v1 before it checks the
    gloo-less optimizer rules, as on main; a check placed earlier would miss the rewrite."""
    monkeypatch.delenv("CUDA_DEVICE_MAX_CONNECTIONS", raising=False)
    argv = [
        "--use-megatron-fsdp",
        "--ckpt-format",
        "fsdp_dtensor",
        "--disable-gloo-process-groups",
        "--dist-ckpt-optim-fully-reshardable",
        "--distrib-optim-fully-reshardable-mem-efficient",
    ]
    with pytest.raises(AssertionError, match="fully-reshardable-mem-efficient requires Gloo"):
        _validated(*argv)


# ---- MSC is process-wide: the CLI applies it at parse time, a script through the same helper ----


@pytest.fixture
def msc_installed(monkeypatch):
    """A stand-in for the multistorageclient package; the flag starts and ends disabled."""
    from megatron.core import msc_utils

    monkeypatch.setattr(msc_utils, "msc", object())
    monkeypatch.setattr(msc_utils.MultiStorageClientFeature, "_enabled", False)
    return msc_utils.MultiStorageClientFeature


@pytest.mark.parametrize(
    "argv, enabled",
    [([], False), (["--enable-msc"], True), (["--enable-msc", "--disable-msc"], False)],
)
def test_the_cli_applies_the_msc_policy_it_parses(msc_installed, argv, enabled):
    """``--enable-msc`` turns the process-wide flag on at parse time; the deprecated
    ``--disable-msc`` still wins. The checkpoint section carries no MSC setting."""
    with patch("megatron.training.arguments.warn_rank_0"):
        args = _validated(*argv)
    assert args.enable_msc is enabled
    assert msc_installed.is_enabled() is enabled
    assert not hasattr(checkpoint_config_from_args(args), "enable_msc")


def test_a_script_keeps_msc_through_fault_tolerance_setup(monkeypatch, msc_installed, run_config):
    """A script that enables MSC itself (through the helper, before any path is read) keeps it on
    through pretrain()'s fault-tolerance setup, which uses explicit config inputs instead of
    re-parsing the command line (that used to re-apply the parser's default and switch MSC off);
    the helper turns it off again for a run without MSC, silently."""
    from megatron.training import ft_integration
    from megatron.training.utils import setup_multi_storage_client

    args = _validated()  # the entry point's arguments: no --enable-msc, no --enable-ft-package
    assert msc_installed.is_enabled() is False  # parse_args applied the CLI's value: off
    monkeypatch.setattr(global_vars, "_GLOBAL_ARGS", args)
    with patch("megatron.training.utils.common_utils.warn_rank_0") as warn:
        setup_multi_storage_client(True)
        setup_multi_storage_client(True)
    warn.assert_called_once()
    assert msc_installed.is_enabled() is True
    ft_integration.setup(
        run_config.fault_tolerance,
        checkpoint_dir=run_config.checkpoint.save,
        async_save=run_config.checkpoint.async_save,
    )
    assert msc_installed.is_enabled() is True
    with patch("megatron.training.utils.common_utils.warn_rank_0") as warn:
        setup_multi_storage_client(False)
    warn.assert_not_called()
    assert msc_installed.is_enabled() is False


def test_msc_requested_without_the_package_fails_early(monkeypatch):
    from megatron.core import msc_utils
    from megatron.training.utils import setup_multi_storage_client

    monkeypatch.setattr(msc_utils, "msc", None)
    monkeypatch.setattr(msc_utils.MultiStorageClientFeature, "_enabled", False)
    with pytest.raises(RuntimeError, match="multistorageclient package is not installed"):
        setup_multi_storage_client(True)
    assert msc_utils.MultiStorageClientFeature._enabled is False  # left as it was found
    setup_multi_storage_client(False)
    assert msc_utils.MultiStorageClientFeature.is_enabled() is False
