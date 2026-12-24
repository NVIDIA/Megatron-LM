# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Submit a Bridge recipe from a Slurm login node with NeMo Run.

The checkout and NeMo Run log directory must be visible to all nodes. The image
provides the training dependencies. Pass non-secret overrides as trailing KEY=VALUE
arguments and supply credentials through the scheduler environment.
"""

import argparse
import re
import shlex
from pathlib import Path

if __package__:
    from .recipe_selector import add_recipe_args, resolve_recipe
else:
    from recipe_selector import add_recipe_args, resolve_recipe


_CHECKOUT = Path(__file__).resolve().parents[3]
_CONTAINER_ROOT = "/opt/megatron-lm"


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    add_recipe_args(parser)
    parser.add_argument(
        "--benchmark-mode", action="store_true", help="Use synthetic benchmark defaults"
    )
    parser.add_argument(
        "--env",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Override a non-secret recipe environment variable (repeatable)",
    )
    parser.add_argument("--account", required=True)
    parser.add_argument("--partition", required=True)
    parser.add_argument("--time", default="00:30:00", help="Slurm time limit")
    parser.add_argument(
        "--segment",
        type=int,
        help="Nodes per Slurm segment where supported (e.g. 16 for 64 GPUs on NVL72)",
    )
    parser.add_argument("--name", help="Experiment name (defaults to the recipe function)")
    parser.add_argument("--log-dir", type=Path, help="Shared NeMo Run home (default NEMORUN_HOME)")
    parser.add_argument("--container-image", required=True)
    parser.add_argument(
        "--mount",
        action="append",
        default=[],
        metavar="HOST:CONTAINER",
        help="Additional container mount (repeatable)",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Render the Slurm script without submitting"
    )
    parser.add_argument("overrides", nargs="*", metavar="KEY=VALUE")
    args = parser.parse_args(argv)
    try:
        args.recipe, total, args.gpus_per_node = resolve_recipe(args)
    except ValueError as exc:
        parser.error(str(exc))
    if total <= 0 or args.gpus_per_node <= 0 or total % args.gpus_per_node:
        parser.error("GPU counts must be positive and the allocation must use whole nodes")
    args.nodes = total // args.gpus_per_node
    if args.segment is not None and args.segment <= 0:
        parser.error("--segment must be a positive node count")
    args.name = args.name or args.recipe.split(":")[-1]
    if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", args.name):
        parser.error("Use letters, digits, underscores, dots or hyphens for the experiment name")
    if any(not re.match(r"[a-zA-Z_][a-zA-Z0-9_]*=", entry) for entry in args.env):
        parser.error("--env expects KEY=VALUE")
    if any("=" not in item or item.startswith("=") for item in args.overrides):
        parser.error("Recipe overrides must be KEY=VALUE")
    return args


def _worker_script(args: argparse.Namespace) -> str:
    worker = [f"{_CONTAINER_ROOT}/examples/bridge/recipes/run_script.py", "--recipe", args.recipe]
    if args.benchmark_mode:
        worker.append("--benchmark-mode")
    for entry in args.env:
        worker.extend(["--env", entry])
    # Expand SLURM_NODEID inside each srun task and quote user arguments exactly once.
    return (
        "exec python -m torch.distributed.run "
        f"--nnodes={args.nodes} --nproc-per-node={args.gpus_per_node} "
        '--node-rank="${SLURM_NODEID:?}" --master-addr="${MASTER_ADDR:?}" '
        '--master-port="${MASTER_PORT:-29500}" ' + shlex.join([*worker, *args.overrides])
    )


def main(argv: list[str] | None = None) -> None:
    """Render or submit a single Slurm job without importing training packages."""
    args = _parse_args(argv)
    import nemo_run as run
    from nemo_run.config import set_nemorun_home

    if args.log_dir:
        set_nemorun_home(str(args.log_dir.expanduser().resolve()))
    executor = run.SlurmExecutor(
        account=args.account,
        partition=args.partition,
        time=args.time,
        nodes=args.nodes,
        segment=args.segment,
        ntasks_per_node=1,
        gpus_per_node=args.gpus_per_node,
        exclusive=True,
        mem="0",
        packager=run.Packager(),
        container_image=args.container_image,
        container_mounts=[f"{_CHECKOUT}:{_CONTAINER_ROOT}", *args.mount],
        env_vars={"MASTER_ADDR": "$head_node"},
        container_env=["MASTER_ADDR"],
        srun_args=["--no-container-mount-home", "--container-writable"],
    )
    task = run.Script(inline=_worker_script(args))
    run.run(task, executor=executor, name=args.name, dryrun=args.dry_run, detach=True)


if __name__ == "__main__":
    main()
