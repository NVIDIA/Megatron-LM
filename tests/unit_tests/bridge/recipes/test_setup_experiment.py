# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""setup_experiment.py sizes a Slurm job for a recipe and forwards the rest to run_script.py."""

import shlex
from types import SimpleNamespace

import pytest

pytest.importorskip("nemo_run")

from examples.bridge.recipes import setup_experiment  # noqa: E402

SLURM = ["--account", "acct", "--partition", "batch", "--container-image", "image.sqsh"]


class _Experiment:
    def __init__(self, title, **options):
        self.title, self.added, self.calls = title, [], []

    def __enter__(self):
        return self

    def __exit__(self, *error):
        return False

    def add(self, task, executor, name):
        self.added.append((task, executor, name))

    def dryrun(self):
        self.calls.append("dryrun")

    def run(self, **options):
        self.calls.append(options)


@pytest.fixture
def submit(monkeypatch):
    """Run the launcher against a recording NeMo Run; return the experiment it built."""
    experiments = []

    def experiment(title, **options):
        experiments.append(_Experiment(title, **options))
        return experiments[-1]

    fake = SimpleNamespace(
        SlurmExecutor=lambda **fields: SimpleNamespace(**fields),
        LocalTunnel=lambda **fields: SimpleNamespace(**fields),
        Packager=SimpleNamespace,
        Script=lambda **fields: SimpleNamespace(**fields),
        Experiment=experiment,
    )
    monkeypatch.setattr(setup_experiment, "run", fake)

    def run(argv):
        setup_experiment.main([*SLURM, *argv])
        return experiments[-1]

    run.experiments = experiments
    return run


@pytest.mark.parametrize(
    "system,num_gpus,nodes,tasks,segment",
    [
        ("gb300", 256, 64, 4, 16),  # Racks of 18 nodes: the largest block dividing 64 is 16.
        ("gb200", 64, 16, 4, 16),
        ("h100", 256, 32, 8, None),
    ],
)
def test_job_holds_the_recipe_with_one_task_per_gpu(
    submit, system, num_gpus, nodes, tasks, segment
):
    recipe = ["--model", "m", "--system", system, "--dtype", "bf16", "--num-gpus", str(num_gpus)]
    # Overrides may sit among run_script.py's flags, and the launcher's flags among both.
    job = ["train.train_iters=20", *recipe, "--ep", "32"]
    job += ["model.transformer.recompute_modules=[moe_act, mla_up_proj]"]
    experiment = submit([*job[:4], "--mount", "/data", *job[4:]])
    ((task, executor, name),) = experiment.added
    assert name == experiment.title == f"m_pretrain_{num_gpus}gpu_{system}_bf16"
    assert (executor.nodes, executor.ntasks_per_node) == (nodes, tasks)
    assert executor.additional_parameters.get("segment") == segment
    assert executor.container_mounts == ["/data:/data"]
    # Each rank runs run_script.py with exactly the arguments the launcher does not own.
    command = shlex.split(task.inline.splitlines()[-1])
    assert command[:2] == ["exec", "python"] and command[2].endswith("recipes/run_script.py")
    assert command[3:] == job
    assert experiment.calls == [{"detach": True, "tail_logs": False}]


def test_user_environment_srun_arguments_and_setup_lines_reach_the_job(submit, monkeypatch):
    monkeypatch.setenv("NCCL_NVLS_ENABLE", "1")
    recipe = ["--model", "m", "--system", "gb300", "--dtype", "bf16", "--num-gpus", "8"]
    options = [
        "--env",
        "NCCL_NVLS_ENABLE",
        "--srun-arg=--mpi=none",
        "--setup-line",
        "module load x",
    ]
    executor = submit([*recipe, *options]).added[0][1]
    # Slurm forwards the variable by name; its value is not written into the job's files.
    names = ["NCCL_NVLS_ENABLE", "PYTHONPATH", "PYTHONUNBUFFERED"]
    assert executor.additional_parameters["export"].split(",") == executor.container_env == names
    assert executor.env_vars == {}
    assert executor.srun_args == ["--mpi=none"]  # Replaces the default srun arguments.
    assert executor.setup_lines == "module load x"


def test_recipe_name_is_looked_up_in_the_submitting_checkout(submit, caplog):
    known = ["--model", "deepseek_v3", "--system", "gb300", "--dtype", "fp8mx", "--num-gpus", "256"]
    submit(known)
    assert "Not in this checkout" not in caplog.text
    submit([*known[:-1], "128"])  # Submitted all the same: the job's checkout may differ.
    assert "deepseek_v3_pretrain_256gpu_gb300_fp8mx_config" in caplog.text
    assert len(submit.experiments) == 2


def test_submission_dry_run_submits_nothing(submit):
    recipe = ["--model", "m", "--system", "gb300", "--dtype", "bf16", "--num-gpus", "8"]
    experiment = submit([*recipe, "--submission-dry-run", "--additional-slurm-params", "segment=1"])
    assert experiment.calls == ["dryrun"]
    assert experiment.added[0][1].additional_parameters["segment"] == "1"  # The user's value wins.


@pytest.mark.parametrize(
    "argv,error",
    [
        (["--model", "m", "--system", "gb300", "--dtype", "bf16", "--num-gpus", "250"], ValueError),
        (["--recipe", "module:m_config", "--system", "gb300"], ValueError),  # No size to allocate.
        (["--recipe", "module:m_config", "--num-gpus", "8"], ValueError),  # No node size.
        (["--model", "m", "--system", "gb300", "--num-gpus", "8"], ValueError),  # No recipe.
        (
            ["--recipe", "m_config", "--system", "gb300", "--num-gpus", "8"],
            ValueError,
        ),  # No module.
        (["--recipe", "module:m_config", "--num-gpus", "8", "--bogus"], SystemExit),
    ],
)
def test_unusable_arguments_fail_before_submission(submit, argv, error):
    with pytest.raises(error):
        submit(argv)
    assert not submit.experiments
