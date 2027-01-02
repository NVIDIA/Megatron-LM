# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""run_script.py selects a recipe, prepares each rank's process, and launches training."""

import os
import sys
from pathlib import Path
from unittest import mock

import pytest
import torch

from examples.bridge.recipes import run_script
from megatron.bridge.models.deepseek.deepseek_v3.recipes.gb300 import deepseek_v3 as v3_gb300
from megatron.bridge.models.deepseek.deepseek_v4.recipes.gb300 import deepseek_v4 as v4_gb300

V3 = ["--model", "deepseek_v3", "--system", "GB300", "--dtype", "FP8-MX", "--num-gpus", "256"]
V4_PRO = [
    "--model",
    "deepseek_v4_pro",
    "--system",
    "gb300",
    "--dtype",
    "fp8mx",
    "--num-gpus",
    "256",
]
H100 = "megatron.bridge.models.deepseek.deepseek_v3.recipes.h100.deepseek_v3"


@pytest.fixture(autouse=True)
def no_process_group(monkeypatch):
    """Hide the process group the test session shares: launch sizes come from the environment."""
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)


def _build(argv):
    return run_script._build_config(run_script.build_parser().parse_intermixed_args(argv))


def test_flags_select_the_recipe_and_overrides_apply_last(monkeypatch):
    modes = []
    for name in ("fp8mx", "fp8mx_large_scale"):
        name = f"deepseek_v3_pretrain_256gpu_gb300_{name}_config"

        def recipe(benchmark_mode=False, name=name, factory=getattr(v3_gb300, name)):
            modes.append((name, benchmark_mode))
            return factory(benchmark_mode)

        recipe.launch_env = {"FROM": name}
        monkeypatch.setattr(v3_gb300, name, recipe)

    flags = "--tp 2 --pp 3 --cp 5 --ep 7 --etp 11 --vp 13 --mbs 17 --gbs 19".split()
    # An override may sit among the flags; it is still applied after all of them.
    cfg, launch_env = _build(["train.global_batch_size=1024", *V3, *flags])
    assert launch_env == {"FROM": "deepseek_v3_pretrain_256gpu_gb300_fp8mx_config"}
    model = cfg.model.transformer
    assert (
        model.tensor_model_parallel_size,
        model.pipeline_model_parallel_size,
        model.context_parallel_size,
        model.expert_model_parallel_size,
        model.expert_tensor_parallel_size,
        model.virtual_pipeline_model_parallel_size,
        cfg.train.micro_batch_size,
        cfg.train.global_batch_size,
    ) == (2, 3, 5, 7, 11, 13, 17, 1024)
    assert model.sequence_parallel  # --tp above 1 brings sequence parallelism with it.
    variant = [*V3, "--variant", "large_scale", "--no-benchmark-mode", "--tp", "2", "--gbs", "512"]
    cfg, _ = _build([*variant, "model.transformer.sequence_parallel=false"])
    assert not cfg.model.transformer.sequence_parallel
    assert cfg.train.global_batch_size == 512
    # The large-scale recipe then builds on the first one.
    assert modes[:2] == [
        ("deepseek_v3_pretrain_256gpu_gb300_fp8mx_config", True),  # Benchmark is the default.
        ("deepseek_v3_pretrain_256gpu_gb300_fp8mx_large_scale_config", False),
    ]


def test_unknown_recipe_names_the_closest_ones():
    with pytest.raises(ValueError, match="deepseek_v3_pretrain_256gpu_gb300_fp8mx_config"):
        _build([*V3[:-1], "128"])


def test_recipe_without_benchmark_mode_only_trains():
    path = f"{H100}:deepseek_v3_pretrain_1024gpu_h100_bf16_config"
    with pytest.raises(ValueError, match="--no-benchmark-mode"):
        _build(["--recipe", path])
    # This recipe runs TP2 with sequence parallelism, which --tp 1 turns off.
    cfg, launch_env = _build(["--recipe", path, "--no-benchmark-mode", "--tp", "1"])
    assert launch_env == {}
    assert not cfg.model.transformer.sequence_parallel


def test_profiler_needs_a_directory_for_its_traces():
    profiler = [*V3, "profiling.use_pytorch_profiler=true"]
    with pytest.raises(ValueError, match="logger.tensorboard_dir"):
        _build(profiler)  # Benchmark mode has no TensorBoard directory to write beside.
    _build([*profiler, "logger.tensorboard_dir=/logs/tb"])


@pytest.mark.parametrize(
    "argv,recipe,gpus",
    [
        # NCCL EP: the rank keeps only its own GPU, which is then device 0.
        pytest.param(V3, v3_gb300.deepseek_v3_pretrain_256gpu_gb300_fp8mx_config, "2", id="ncclep"),
        # The MoK megakernel dispatches itself: every GPU stays visible.
        pytest.param(
            V4_PRO, v4_gb300.deepseek_v4_pro_pretrain_256gpu_gb300_fp8mx_config, "0,1,2,3", id="mok"
        ),
    ],
)
def test_rank_exports_launch_env_then_restarts_once(argv, recipe, gpus, monkeypatch):
    launched, restarts = [], []
    monkeypatch.setattr("megatron.training.api.pretrain", lambda cfg, step: launched.append(cfg))

    def restart(executable, command):
        restarts.append(command)
        raise SystemExit

    monkeypatch.setattr(os, "execv", restart)
    slurm = {
        "SLURM_NTASKS": "256",
        "SLURM_PROCID": "6",
        "SLURM_LOCALID": "2",
        "SLURM_JOB_NODELIST": "node[01-64]",
        "SLURM_JOB_ID": "4321",
        "CUDA_VISIBLE_DEVICES": "0,1,2,3",
        "NCCL_NVLS_ENABLE": "1",  # Set by the user: the recipe's 0 must not replace it.
    }
    with mock.patch.dict(os.environ, slurm, clear=True):
        with pytest.raises(SystemExit):
            run_script.main(argv)
        assert not launched
        script = str(Path(run_script.__file__).resolve())
        assert restarts == [[sys.executable, "-u", script, *argv]]
        expected = {**recipe.launch_env, "NCCL_NVLS_ENABLE": "1", "CUDA_VISIBLE_DEVICES": gpus}
        assert {name: os.environ[name] for name in expected} == expected

        run_script.main(argv)  # The restarted process.
        assert len(restarts) == 1
        (cfg,) = launched
        assert cfg.dist.local_rank == 2
        assert cfg.dist.external_gpu_device_mapping is (gpus == "2")


def test_launch_size_must_be_the_recipes(monkeypatch):
    monkeypatch.setattr("megatron.training.api.pretrain", lambda cfg, step: pytest.fail("trained"))
    with mock.patch.dict(os.environ, {"WORLD_SIZE": "128", "RANK": "0"}, clear=True):
        with pytest.raises(ValueError, match="256 was launched with 128 ranks"):
            run_script.main(V3)


@pytest.mark.parametrize("rank", ["0", "1"])
def test_rank_0_prints_the_launch_environment_in_effect(rank, monkeypatch, capsys):
    monkeypatch.setattr("megatron.training.api.pretrain", lambda cfg, step: None)
    monkeypatch.setattr(os, "execv", lambda *args: None)
    environment = {"WORLD_SIZE": "256", "RANK": rank, "NCCL_NVLS_ENABLE": "1"}  # Set by the user.
    with mock.patch.dict(os.environ, environment, clear=True):
        run_script.main(V3)
    assert ("'NCCL_NVLS_ENABLE': '1'" in capsys.readouterr().out) == (rank == "0")


@pytest.mark.parametrize("rank", [0, 1])
def test_dry_run_validates_without_touching_the_process(rank, launch_size, monkeypatch, capsys):
    launch_size(256)
    monkeypatch.delenv("SLURM_NTASKS", raising=False)  # Not a Slurm task, wherever pytest runs.
    monkeypatch.setenv("NCCL_NVLS_ENABLE", "1")
    monkeypatch.setattr("megatron.core._rank_utils.safe_get_rank", lambda: rank)
    monkeypatch.setattr(os, "execv", lambda *args: pytest.fail("restarted"))
    before = dict(os.environ)
    run_script.main(["train.train_iters=20", *V3, "logger.log_interval=5", "--dry-run"])
    assert dict(os.environ) == before
    printed = capsys.readouterr().out
    assert ("'NCCL_NVLS_ENABLE': '1'" in printed) == (rank == 0)  # The value in effect.
    assert ("'train_iters': 20" in printed) == (rank == 0)
