# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Exercise the Bridge Slurm launcher without importing the training stack or submitting."""

import os
import shlex
from unittest.mock import Mock

import pytest

from examples.bridge.recipes import recipe_selector, run_script, setup_experiment

_LAUNCH = shlex.split(
    "--account test --partition batch --container-image train.sqsh "
    "--model deepseek_v3 --gpu gb300 --dtype fp8mx --num-gpus 256 --dry-run"
)


def test_slurm_allocation_and_worker_arguments(monkeypatch):
    run = pytest.importorskip("nemo_run")
    submit = Mock()
    monkeypatch.setattr(run, "run", submit)
    overrides = [
        "model.transformer.recompute_modules=[mla_up_proj, moe_act]",
        "checkpoint.save=/shared/a run's $path",
    ]
    setup_experiment.main(
        [
            *_LAUNCH,
            "--variant",
            "large_scale",
            "--mount",
            "/datasets:/data",
            "--segment",
            "16",
            "--benchmark-mode",
            "--env",
            "NCCL_DEBUG=INFO",
            *overrides,
        ]
    )

    submit.assert_called_once()
    assert submit.call_args.kwargs["dryrun"]
    executor = submit.call_args.kwargs["executor"]
    assert executor.nodes * executor.gpus_per_node == 256
    assert executor.ntasks_per_node == 1
    assert executor.segment == 16
    assert "/datasets:/data" in executor.container_mounts
    command = shlex.split(submit.call_args.args[0].inline)
    assert f"--nnodes={executor.nodes}" in command
    assert f"--nproc-per-node={executor.gpus_per_node}" in command
    assert "--node-rank=${SLURM_NODEID:?}" in command
    recipe_index = command.index("--recipe") + 1
    assert command[recipe_index].endswith(
        ":deepseek_v3_pretrain_256gpu_gb300_fp8mx_large_scale_config"
    )
    assert command[recipe_index + 1 :] == [
        "--benchmark-mode",
        "--env",
        "NCCL_DEBUG=INFO",
        *overrides,
    ]


def test_training_worker_does_not_receive_slurm_arguments():
    args = setup_experiment._parse_args([*_LAUNCH, "optimizer.lr=0.0001"])
    command = shlex.split(setup_experiment._worker_script(args))
    assert command[command.index("--recipe") + 2 :] == ["optimizer.lr=0.0001"]


@pytest.mark.parametrize("invalid", [["--gpus-per-node", "3"], ["--env", "BAD"], ["train.typo"]])
def test_invalid_launch_fails_before_submission(invalid):
    with pytest.raises(SystemExit, match="2"):
        setup_experiment.main([*_LAUNCH, *invalid])


def test_selector_distinguishes_proxy_and_rejects_missing_targets():
    base = setup_experiment._parse_args(_LAUNCH)
    proxy = setup_experiment._parse_args([*_LAUNCH, "--variant", "large_scale"])
    assert proxy.recipe != base.recipe
    assert recipe_selector.worker_settings(proxy.recipe) == recipe_selector.worker_settings(
        base.recipe
    )
    with pytest.raises(SystemExit, match="2"):
        setup_experiment._parse_args([*_LAUNCH, "--variant", "missing"])


def test_worker_applies_environment_before_loading_the_recipe(monkeypatch):
    args = setup_experiment._parse_args(_LAUNCH)
    settings = recipe_selector.worker_settings(args.recipe)
    monkeypatch.setattr(
        os,
        "environ",
        {
            "LOCAL_RANK": "1",
            "CUDA_VISIBLE_DEVICES": "GPU-b,GPU-a",
            "NCCL_GRAPH_REGISTER": "inherited",
            "NVTE_FWD_LAYERNORM_SM_MARGIN": "inherited",
        },
    )
    assert run_script._prepare_environment(settings, ["NVTE_FWD_LAYERNORM_SM_MARGIN=5"], [])
    assert os.environ["NCCL_GRAPH_REGISTER"] == "inherited"
    assert os.environ["NVTE_FWD_LAYERNORM_SM_MARGIN"] == "5"
    assert os.environ["TORCH_NCCL_HIGH_PRIORITY"] == "1"
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "GPU-a"


def test_worker_leaves_devices_visible_for_other_dispatchers(monkeypatch):
    args = setup_experiment._parse_args(_LAUNCH)
    settings = recipe_selector.worker_settings(args.recipe)
    monkeypatch.setattr(os, "environ", {"LOCAL_RANK": "1", "CUDA_VISIBLE_DEVICES": "2,3"})
    assert not run_script._prepare_environment(
        settings, [], ["model.transformer.moe_flex_dispatcher_backend=hybridep"]
    )
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "2,3"
