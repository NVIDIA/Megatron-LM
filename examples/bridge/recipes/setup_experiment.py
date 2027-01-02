# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Adapted from NVIDIA-NeMo/Megatron-Bridge, Apache-2.0. Sources:
# https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/0ccde23a411049f90314d24d2ebb05a0b1cb753c/scripts/training/setup_experiment.py
# (argument forwarding, submission, dry run and --wait),
# https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/0ccde23a411049f90314d24d2ebb05a0b1cb753c/scripts/performance/utils/executors.py
# (whole-node Slurm settings, srun arguments and --segment) and
# https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/0ccde23a411049f90314d24d2ebb05a0b1cb753c/scripts/performance/argument_parser.py
# (GPUs per node for each system).

"""Submit run_script.py to Slurm with NeMo Run, on whole nodes with one task per GPU.

Arguments that this launcher does not define go to run_script.py unchanged: the recipe arguments,
--no-benchmark-mode, --dry-run and KEY=VALUE overrides. The submitting node needs only NeMo
Run; the recipe is built and checked in the job, and only its name is looked up here. The job
runs the Megatron-LM checkout at /opt/Megatron-LM in the container image, or the one that
--mount puts there.
"""

import argparse
import logging
import os
import shlex
import sys
from pathlib import Path

RECIPE_DIR = Path(__file__).resolve().parent
for _path in (str(RECIPE_DIR), str(RECIPE_DIR.parent / "common")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import nemo_run as run  # noqa: E402
import run_script  # noqa: E402
from container_runtime import (  # noqa: E402
    add_container_runtime_args,
    apply_container_runtime,
    run_from_container_repo_root,
    validate_container_runtime,
)
from nemo_run.config import get_nemorun_home  # noqa: E402
from slurm_parameters import add_slurm_parameter_args  # noqa: E402
from slurm_wait import MIN_POLL_INTERVAL, slurm_poll_interval, wait_for_slurm_job  # noqa: E402

logger = logging.getLogger(__name__)

CONTAINER_REPO_ROOT = "/opt/Megatron-LM"
GPUS_PER_NODE = {"h100": 8, "h200": 8, "b200": 8, "b300": 8, "gb200": 4, "gb300": 4, "vrnvl72": 4}
# Four-GPU nodes stand 18 to an NVLink rack.
RACK_NODES = 18
PYXIS_SRUN_ARGS = ["--no-container-mount-home", "--container-writable"]


def build_parser() -> argparse.ArgumentParser:
    """Return the parser for the launcher's own arguments."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        allow_abbrev=False,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Run run_script.py --help for the arguments it takes.",
    )
    parser.add_argument("--account", default=os.environ.get("SLURM_ACCOUNT"), help="Slurm account")
    parser.add_argument(
        "--partition", default=os.environ.get("SLURM_PARTITION"), help="Slurm partition"
    )
    parser.add_argument(
        "--container-image",
        default=os.environ.get("CONTAINER_IMAGE"),
        help="Container image; defaults to CONTAINER_IMAGE",
    )
    parser.add_argument("--time", default="00:30:00", help="Time limit (default: 00:30:00)")
    parser.add_argument(
        "--gpus-per-node", type=int, help="GPUs, and so tasks, per node; --system sets the default"
    )
    parser.add_argument(
        "--mount", action="append", default=[], help="HOST or HOST:CONTAINER; may be repeated"
    )
    parser.add_argument(
        "--env",
        action="append",
        default=[],
        metavar="NAME",
        help="Variable to pass from this shell into the job; may be repeated",
    )
    parser.add_argument(
        "--srun-arg",
        action="append",
        dest="srun_args",
        metavar="ARG",
        help="srun argument as --srun-arg=--flag; any use replaces the defaults "
        f"--mpi=pmix {' '.join(PYXIS_SRUN_ARGS)}",
    )
    parser.add_argument(
        "--setup-line",
        action="append",
        default=[],
        metavar="COMMAND",
        help="Shell line the batch script runs before srun; may be repeated",
    )
    parser.add_argument(
        "--experiment-name", help="NeMo Run experiment name; defaults to the recipe"
    )
    parser.add_argument(
        "--submission-dry-run", action="store_true", help="Show the job without submitting it"
    )
    parser.add_argument("--wait", action="store_true", help="Wait for the job to finish")
    parser.add_argument(
        "--poll-interval",
        type=slurm_poll_interval,
        default=MIN_POLL_INTERVAL,
        help="Seconds between Slurm status checks with --wait (minimum/default: 60)",
    )
    add_container_runtime_args(parser)
    add_slurm_parameter_args(parser)
    return parser


def _allocation(args: argparse.Namespace, job: argparse.Namespace) -> tuple[int, int]:
    """Return the node count and GPUs per node that hold the recipe's GPUs."""
    system = (job.system or "").lower()
    gpus_per_node = args.gpus_per_node or GPUS_PER_NODE.get(system)
    if not job.num_gpus or not gpus_per_node:
        raise ValueError("Sizing the job needs --num-gpus and a known --system or --gpus-per-node")
    nodes, partial = divmod(job.num_gpus, gpus_per_node)
    if partial:
        raise ValueError(f"--num-gpus {job.num_gpus} does not fill nodes of {gpus_per_node} GPUs")
    return nodes, gpus_per_node


def _segment(nodes: int) -> int:
    """Return the largest block of nodes, at most one rack, that divides the allocation."""
    return next(size for size in range(min(nodes, RACK_NODES), 0, -1) if nodes % size == 0)


def _mounts(values: list[str]) -> list[str]:
    mounts = [value if ":" in value else f"{value}:{value}" for value in values]
    if any(not part for mount in mounts for part in mount.split(":", 1)):
        raise ValueError("--mount expects HOST or HOST:CONTAINER")
    return list(dict.fromkeys(mounts))


def _env_names(values: list[str]) -> list[str]:
    unset = [name for name in values if name not in os.environ]
    if unset:
        raise ValueError(f"--env takes names of variables set in this shell; unset: {unset}")
    return list(dict.fromkeys(values))


def _executor(
    args: argparse.Namespace, nodes: int, gpus_per_node: int, mounts: list[str], env: list[str]
) -> run.SlurmExecutor:
    # NeMo Run's batch script sets PYTHONUNBUFFERED; the names let it and the rest reach ranks.
    container_env = list(dict.fromkeys([*env, "PYTHONPATH", "PYTHONUNBUFFERED"]))
    sbatch = {"segment": _segment(nodes)} if gpus_per_node == 4 else {}
    executor = run.SlurmExecutor(
        poll_estimated_start_time=False,
        account=args.account,
        partition=args.partition,
        nodes=nodes,
        ntasks_per_node=gpus_per_node,
        mem="0",
        exclusive=True,
        time=args.time,
        tunnel=run.LocalTunnel(job_dir=os.path.join(get_nemorun_home(), "experiments")),
        packager=run.Packager(),
        container_image=args.container_image,
        container_mounts=mounts,
        container_env=container_env,
        additional_parameters={
            **sbatch,
            **args.additional_slurm_params,
            "export": ",".join(container_env),
        },
        srun_args=args.srun_args,
        setup_lines="\n".join(args.setup_line) or None,
    )
    # Slurm passes the named variables on; NeMo Run would write their values to disk.
    executor.env_vars = {}
    return executor


def main(argv: list[str] | None = None) -> None:
    """Size the allocation for the selected recipe and submit it."""
    args, job_argv = build_parser().parse_known_args(argv)
    # Rejects what neither parser knows.
    job = run_script.build_parser().parse_intermixed_args(job_argv)
    recipe = run_script.recipe_name(job)
    name = args.experiment_name or recipe.removesuffix("_config")
    if not args.account or not args.partition or not args.container_image:
        raise ValueError("Slurm needs --account, --partition and --container-image")
    if not job.recipe:
        try:
            run_script._find_recipe(recipe, job.system.lower())
        except ValueError as error:
            # The job's checkout decides; a mistyped name would cost it the queue wait.
            logger.warning("Not in this checkout (the job's may differ): %s", error)
    nodes, gpus_per_node = _allocation(args, job)
    if args.srun_args is None:
        pyxis = args.container_runtime == "pyxis"
        args.srun_args = ["--mpi=pmix", *(PYXIS_SRUN_ARGS if pyxis else [])]
    validate_container_runtime(args)
    mounts, env = _mounts(args.mount), _env_names(args.env)
    executor = _executor(args, nodes, gpus_per_node, mounts, env)
    task = run.Script(
        path=f"{CONTAINER_REPO_ROOT}/examples/bridge/recipes/run_script.py",
        entrypoint="python",
        env={"PYTHONPATH": f"{CONTAINER_REPO_ROOT}:$PYTHONPATH"},
        args=[shlex.quote(argument) for argument in job_argv],
    )
    logger.info("%s: %d nodes x %d GPUs", name, nodes, gpus_per_node)
    logger.info("Each rank runs: %s", shlex.join(["python", task.path, *job_argv]))
    task = apply_container_runtime(args, executor=executor, task=task, mounts=mounts, env_names=env)
    if args.container_runtime == "pyxis":
        task = run_from_container_repo_root(task)
    with run.Experiment(name, skip_status_at_exit=True) as experiment:
        experiment.add(task, executor=executor, name=name)
        if args.submission_dry_run:
            experiment.dryrun()
            return
        experiment.run(detach=True, tail_logs=False)
        if args.wait:
            wait_for_slurm_job(experiment, poll_interval=args.poll_interval)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
