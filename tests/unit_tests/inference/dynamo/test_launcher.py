# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import torch

pytest.importorskip("dynamo")

from megatron.core.inference.disaggregation.engine import StateHandoffDynamicInferenceEngine
from megatron.core.inference.engines.dynamic_engine import EngineState
from megatron.inference.integrations.dynamo import engine_service
from megatron.inference.integrations.dynamo.args import parse_args
from megatron.inference.integrations.dynamo.dynamic_engine import DynamoDynamicInferenceEngine
from megatron.inference.integrations.dynamo.llm_engine import MegatronLLMEngine


def _argv():
    return [
        "--role",
        "aggregated",
        "--model",
        "model-meta",
        "--nproc-per-node",
        "2",
        "--",
        "--load",
        "/checkpoints/model",
        "--tensor-model-parallel-size",
        "2",
    ]


def _external_argv():
    return [
        "--role",
        "aggregated",
        "--model",
        "model-meta",
        "--engine-launch-mode",
        "external",
        "--parent-event-host",
        "node-0",
        "--parent-event-port",
        "5556",
        "--",
        "--load",
        "/checkpoints/model path",
    ]


def test_parse_args_splits_dynamo_and_megatron_arguments():
    config = parse_args(_argv())
    assert config.component == "backend"
    assert config.endpoint_types == "chat,completions"
    assert config.nproc_per_node == 2
    assert config.megatron_root == str(Path(engine_service.__file__).resolve().parents[4])
    assert config.megatron_argv == [
        "--load",
        "/checkpoints/model",
        "--tensor-model-parallel-size",
        "2",
    ]


@pytest.mark.parametrize(
    "external,missing", [(False, "--nproc-per-node"), (True, "--parent-event-port")]
)
def test_launch_requires_process_count_or_fixed_event_port(external, missing):
    argv = _external_argv() if external else _argv()
    index = argv.index(missing)
    del argv[index : index + 2]
    with pytest.raises(SystemExit):
        parse_args(argv)


def test_external_launch_accepts_deployment_managed_engine():
    config = parse_args(_external_argv())

    assert config.engine_launch_mode == "external"
    assert config.nproc_per_node is None
    assert config.parent_event_host == "node-0"
    assert config.parent_event_port == 5556


def test_streaming_interval_defaults_to_every_token_and_must_be_positive():
    assert parse_args(_argv()).streaming_interval == 1

    argv = _argv()
    split = argv.index("--")
    argv[split:split] = ["--streaming-interval", "32"]
    assert parse_args(argv).streaming_interval == 32

    argv[split + 1] = "0"
    with pytest.raises(SystemExit):
        parse_args(argv)


def test_disaggregated_role_requires_coordinator_address():
    argv = _argv()
    argv[1] = "prefill"
    with pytest.raises(SystemExit):
        parse_args(argv)


def test_external_decode_has_unique_attempt_owners_without_storage():
    argv = _external_argv()
    argv[1] = "decode"
    split = argv.index("--")
    argv[split:split] = ["--coordinator-host", "node-0"]
    config = parse_args(argv)
    assert MegatronLLMEngine(config)._handoff_owner != MegatronLLMEngine(config)._handoff_owner
    split = argv.index("--")
    argv[split:split] = ["--handoff-owner", "attempt-1"]
    config = parse_args(argv)
    assert MegatronLLMEngine(config)._handoff_owner == "attempt-1"


def test_owned_engine_command_targets_megatron_only_service():
    config = parse_args(_argv())
    engine = MegatronLLMEngine(config)
    command = engine._engine_command("tcp://127.0.0.1:5556")

    assert command[1:4] == ["-m", "torch.distributed.run", "--standalone"]
    assert "--nproc-per-node=2" in command
    assert "megatron.inference.integrations.dynamo.engine_service" in command
    assert command[command.index("--dynamo-parent-event-address") + 1] == ("tcp://127.0.0.1:5556")
    assert "dynamo.megatron" not in command
    assert command[-4:] == ["--load", "/checkpoints/model", "--tensor-model-parallel-size", "2"]


def test_engine_service_initializes_config_before_megatron(monkeypatch):
    args, config = SimpleNamespace(return_log_probs=False, skip_prompt_log_probs=False), object()

    def snapshot_config(*args_, **kwargs):
        assert args.return_log_probs
        assert args.skip_prompt_log_probs
        return config

    build_config = MagicMock(side_effect=snapshot_config)
    set_config = MagicMock()
    monkeypatch.setattr(engine_service, "parse_and_validate_args", lambda **kwargs: args)
    monkeypatch.setattr(engine_service, "inference_cfg_container_from_args", build_config)
    monkeypatch.setattr(engine_service, "set_run_config", set_config)

    def initialize():
        build_config.assert_called_once_with(args)
        set_config.assert_called_once_with(config)
        raise RuntimeError("initialization reached")

    monkeypatch.setattr(engine_service, "initialize_megatron", initialize)
    with pytest.raises(RuntimeError, match="initialization reached"):
        engine_service.main()


def _engine_service_mxfp8_argv():
    """Engine-service argv for MCore MXFP8 inference (no distributed optimizer)."""
    return [
        "engine_service",
        "--dynamo-parent-event-address",
        "tcp://127.0.0.1:5556",
        "--num-layers",
        "2",
        "--hidden-size",
        "128",
        "--num-attention-heads",
        "8",
        "--micro-batch-size",
        "1",
        "--seq-length",
        "32",
        "--max-position-embeddings",
        "32",
        "--bf16",
        "--normalization",
        "RMSNorm",
        "--disable-bias-linear",
        "--transformer-impl",
        "inference_optimized",
        "--fp8-format",
        "e4m3",
        "--fp8-recipe",
        "mxfp8",
        "--fp8-param-gather",
    ]


def test_engine_service_accepts_mxfp8_param_gather_inference_args(monkeypatch):
    """--fp8-param-gather (MCore MXFP8 inference) needs no distributed optimizer in inference mode."""
    from megatron.training import arguments, global_vars

    argv = _engine_service_mxfp8_argv()
    observed = {}

    def initialize():
        observed["args"] = global_vars.get_args()
        observed["grad_enabled"] = torch.is_grad_enabled()
        raise RuntimeError("initialization reached")

    monkeypatch.setattr("sys.argv", argv)
    # The FlashInfer version gate for MXFP8 inference layers is not under test here.
    monkeypatch.setattr(arguments, "is_flashinfer_min_version", lambda version: True)
    monkeypatch.setattr(engine_service, "inference_cfg_container_from_args", MagicMock())
    monkeypatch.setattr(engine_service, "set_run_config", MagicMock())
    monkeypatch.setattr(engine_service, "initialize_megatron", initialize)
    global_vars.unset_global_variables()
    try:
        with pytest.raises(RuntimeError, match="initialization reached"):
            engine_service.main()
    finally:
        global_vars.unset_global_variables()

    args = observed["args"]
    assert args.fp8 == "e4m3" and args.fp8_recipe == "mxfp8"
    assert args.fp8_param_gather
    assert not args.use_distributed_optimizer
    assert args.transformer_impl == "inference_optimized"
    assert not observed["grad_enabled"]
    assert torch.is_grad_enabled()


def test_engine_service_startup_builds_runtime_services_once(monkeypatch):
    """main() runs the real config, runtime-service and initialize_megatron startup path."""
    from megatron.core import tuning
    from megatron.training import arguments, global_vars, initialize

    argv = _engine_service_mxfp8_argv() + [
        "--tokenizer-type",
        "NullTokenizer",
        "--vocab-size",
        "128",
    ]
    distributed = MagicMock()
    observed = {}

    async def serve():
        observed["grad_enabled"] = torch.is_grad_enabled()
        observed["tokenizer"] = global_vars.get_tokenizer()

    monkeypatch.setattr("sys.argv", argv)
    # The FlashInfer version gate for MXFP8 inference layers is not under test here.
    monkeypatch.setattr(arguments, "is_flashinfer_min_version", lambda version: True)
    # Only process-wide setup is stubbed: distributed groups, RNG seeding, logging, Triton tuning.
    monkeypatch.setattr(initialize, "_initialize_distributed", distributed)
    monkeypatch.setattr(initialize, "_set_random_seed", MagicMock())
    monkeypatch.setattr(initialize, "setup_logging", MagicMock())
    monkeypatch.setattr(initialize, "set_default_log_ranks", MagicMock())
    monkeypatch.setattr(tuning, "install", MagicMock())
    monkeypatch.setattr(engine_service, "_serve", serve)
    monkeypatch.setattr(engine_service, "dist", SimpleNamespace(is_initialized=lambda: False))
    global_vars.unset_global_variables()
    try:
        engine_service.main()
        assert global_vars.get_run_config()._finalized
    finally:
        global_vars.unset_global_variables()

    distributed.assert_called_once()
    assert observed["tokenizer"] is not None
    assert not observed["grad_enabled"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "role,backend",
    [
        ("aggregated", "nccl"),
        ("prefill", "nccl"),
        ("decode", "nccl"),
        ("prefill", "nixl"),
        ("decode", "nixl"),
    ],
)
async def test_engine_service_validates_handoff_before_construction(monkeypatch, role, backend):
    args = SimpleNamespace(role=role, disagg_kv_transport_backend=backend)

    def build_engine(*, engine_class, disaggregation_role):
        assert engine_class is not None
        # The role reaches the config before the context sizes role-specific buffers.
        assert disaggregation_role == (None if role == "aggregated" else role)
        raise RuntimeError("configuration observed")

    monkeypatch.setattr(engine_service, "get_args", lambda: args)
    monkeypatch.setattr(engine_service, "get_dynamic_inference_engine", build_engine)

    if role != "aggregated" and backend == "nccl":
        with pytest.raises(ValueError, match="require --disagg-kv-transport-backend nixl"):
            await engine_service._serve()
    else:
        with pytest.raises(RuntimeError, match="configuration observed"):
            await engine_service._serve()


@pytest.mark.asyncio
@pytest.mark.parametrize("local_model", [False, True])
async def test_from_args_resolves_only_registration_metadata(tmp_path, monkeypatch, local_model):
    launch = AsyncMock(side_effect=AssertionError("from_args must not start a process"))
    monkeypatch.setattr("asyncio.create_subprocess_exec", launch)
    fetch_model = AsyncMock(return_value="/cache/model-meta")
    monkeypatch.setattr(
        "megatron.inference.integrations.dynamo.llm_engine.fetch_model", fetch_model
    )
    argv = _argv()
    if local_model:
        argv[argv.index("model-meta")] = str(tmp_path)
    argv[argv.index("--nproc-per-node") : argv.index("--nproc-per-node")] = [
        "--endpoint-types",
        "completions",
    ]

    engine, worker = await MegatronLLMEngine.from_args(argv)

    expected_model = str(tmp_path.resolve()) if local_model else "/cache/model-meta"
    assert engine._process is None
    assert engine.client is None
    assert worker.component == "backend"
    assert worker.model_name == expected_model
    assert worker.endpoint_types == "completions"
    assert engine.registration_model == expected_model
    launch.assert_not_awaited()
    if local_model:
        fetch_model.assert_not_awaited()
    else:
        fetch_model.assert_awaited_once_with("model-meta", ignore_weights=True)


@pytest.mark.asyncio
async def test_readiness_reports_early_child_failure():
    engine = MegatronLLMEngine(parse_args(_argv()))
    engine._process = SimpleNamespace(returncode=17)
    with pytest.raises(RuntimeError, match="exited before readiness.*17"):
        await engine._wait_for_readiness()


@pytest.mark.asyncio
async def test_external_readiness_does_not_require_child_process():
    engine = MegatronLLMEngine(parse_args(_external_argv()))
    expected = {"coordinator_address": "tcp://127.0.0.1:5000"}

    async def report_ready():
        await asyncio.sleep(0)
        engine._on_engine_event("ready", expected)

    task = asyncio.create_task(report_ready())
    assert await engine._wait_for_readiness() == expected
    await task


def test_progress_requires_successful_running_engine_scheduling():
    engine = object.__new__(DynamoDynamicInferenceEngine)
    engine.rank = 0
    engine.state = EngineState.RUNNING
    engine._last_progress_time = 0.0
    report = MagicMock()
    engine.set_progress_callback(report)
    with patch.object(StateHandoffDynamicInferenceEngine, "schedule_requests", return_value=3):
        assert engine.schedule_requests() == 3
        report.assert_called_once()
        engine.state = EngineState.PAUSED
        engine.schedule_requests()
        report.assert_called_once()
    engine.state = EngineState.RUNNING
    with patch.object(
        StateHandoffDynamicInferenceEngine, "schedule_requests", side_effect=RuntimeError("stalled")
    ):
        with pytest.raises(RuntimeError, match="stalled"):
            engine.schedule_requests()
    report.assert_called_once()
