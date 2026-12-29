# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Render or launch one torchrun worker for a GLM-5.4 text throughput benchmark.

Example on each of 64 nodes with four visible GPUs per node, from the repository root:

    torchrun --nnodes=64 --nproc-per-node=4 --node-rank=$NODE_RANK \
        --master-addr=$MASTER_ADDR --master-port=$MASTER_PORT \
        examples/moe_recipes/glm5_4_loop/release/run.py pp1 1m epco --r2-live 16

Inspect any worker locally with --dry-run. No GPU or distributed setup is required to render it.
"""

import argparse
import os
import shlex
import shutil
import sys
from pathlib import Path

if __package__:
    from . import recipe
else:
    import recipe

REPO = Path(__file__).resolve().parents[4]
ENV = {
    "CUDA_DEVICE_MAX_CONNECTIONS": "8",
    "CUDA_GRAPHS_USE_NODE_PRIORITY": "1",
    "NCCL_GRAPH_REGISTER": "0",
    "NCCL_NVLS_ENABLE": "0",
    "NVTE_ALLOW_NONDETERMINISTIC_ALGO": "1",
    "NVTE_CPU_OFFLOAD_V1": "1",
    "NVTE_CUTEDSL_FUSED_GROUPED_MLP": "1",
    "NVTE_ENABLE_CUTEDSL_BACKEND": "1",
    "NVTE_FUSED_ATTN": "1",
    "NVTE_MOE_OVERLAP": "1",
    "NVTE_NORM_BWD_USE_CUDNN": "1",
    "NVTE_NORM_FWD_USE_CUDNN": "1",
    "TORCH_NCCL_AVOID_RECORD_STREAMS": "0",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True,graph_capture_record_stream_reuse:True",
}
NSYS_FLAGS = (
    "--sample=none",
    "--cpuctxsw=none",
    "--trace=cuda,nvtx",
    "--capture-range=cudaProfilerApi",
    "--capture-range-end=stop",
    "--cuda-graph-trace=node",
)


def parser() -> argparse.ArgumentParser:
    """Expose measured schedules independently from the choice of expert backend."""
    cli = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False,
    )
    cli.add_argument(
        "schedule", choices=["pp1", "pp4", "pp7"], help="Independent replicas or ring pipeline"
    )
    cli.add_argument("sequence", choices=recipe.CONTEXTS)
    cli.add_argument("backend", choices=["mok", "epco"])
    cli.add_argument(
        "--gbs",
        type=int,
        choices=(8, 16, 32),
        help="Override the 1M global batch. Keep MBS1 and CP64, with 8 by default.",
    )
    cli.add_argument(
        "--gtp", type=int, help="Dense weight and sequence sharding. PP4 defaults to 1"
    )
    cli.add_argument(
        "--layout",
        choices=[*recipe.CODA, "even"],
        help="PP4 Balance or Margin, or PP7 even core with a 6+1 draft split",
    )
    cli.add_argument(
        "--live",
        help="PP4 1M live blocks per visit. Presets "
        + ", ".join(recipe.LIVE)
        + " or a 4x4 matrix such as "
        + recipe.LIVE["12"],
    )
    cli.add_argument(
        "--selective",
        action="store_true",
        help="Recompute LayerNorm and MLA up-projection in live PP4 or PP7 blocks",
    )
    cli.add_argument(
        "--kv-prefetch",
        action="store_true",
        help="Rebuild KV from local shards for PP4 backward. Implies --selective",
    )
    cli.add_argument(
        "--macrobatch-size",
        type=int,
        choices=(16384, 131072),
        help="PP4 1M MoK macrobatch. Defaults to 16384",
    )
    cli.add_argument(
        "--r2-live",
        type=int,
        default=0,
        help="PP1 1M EPCO R2 blocks with MoE offload and KV prefetch. 16 and 17 completed 32 steps",
    )
    cli.add_argument(
        "--reserved-sms",
        type=int,
        choices=(0, 8, 16, 32),
        help="Explicit EPCO SM reservation for PP1 at 1M",
    )
    cli.add_argument(
        "--profile",
        action="store_true",
        help="Append one separate Nsight Systems update after the 32 timing updates",
    )
    cli.add_argument(
        "--profile-ranks",
        nargs="+",
        type=int,
        help="Global ranks to capture, overriding the schedule defaults",
    )
    cli.add_argument(
        "--run-dir", type=Path, help="Output root, defaults to GLM_RUN_DIR or ./glm54_output"
    )
    cli.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the worker command without creating files or starting training",
    )
    cli.add_argument(
        "--rank", type=int, help="Global rank to render with --dry-run (default RANK or 0)"
    )
    cli.add_argument("--local-rank", "--local_rank", type=int, help=argparse.SUPPRESS)
    cli.add_argument("--wandb-project", help="W&B destination project")
    cli.add_argument("--wandb-entity", help="W&B destination entity")
    cli.add_argument(
        "--wandb-exp-name", help="Unique name and run ID shared by all ranks of one arm"
    )
    return cli


def _rank(opts: argparse.Namespace, env: dict[str, str]) -> int:
    if opts.rank is not None and not opts.dry_run:
        raise ValueError("--rank only selects a worker for --dry-run. Use torchrun to launch.")
    rank = opts.rank if opts.rank is not None else int(env.get("RANK", "0"))
    size = recipe.world_size(opts.schedule)
    if rank not in range(size):
        raise ValueError(f"RANK must be a global rank in [0,{size - 1}]")
    if opts.dry_run:
        return rank
    required = ("RANK", "LOCAL_RANK", "WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT")
    missing = [k for k in required if not env.get(k)]
    if missing:
        raise ValueError("Launch with torchrun. Missing " + ", ".join(missing))
    if int(env["WORLD_SIZE"]) != size:
        raise ValueError(f"This benchmark requires {size} global ranks")
    if int(env.get("LOCAL_WORLD_SIZE", "4")) != 4 or int(env["LOCAL_RANK"]) != rank % 4:
        raise ValueError("Place four consecutive ranks per node with LOCAL_RANK = RANK % 4")
    if opts.local_rank is not None and opts.local_rank != int(env["LOCAL_RANK"]):
        raise ValueError("Conflicting local rank from command line and LOCAL_RANK")
    if not 1 <= int(env["MASTER_PORT"]) <= 65535:
        raise ValueError("Invalid MASTER_PORT")
    return rank


def _output_root(opts: argparse.Namespace, env: dict[str, str]) -> Path:
    return (opts.run_dir or Path(env.get("GLM_RUN_DIR", "glm54_output"))).expanduser().resolve()


def worker(
    opts: argparse.Namespace, env: dict[str, str]
) -> tuple[list[str], dict[str, str], list[str]]:
    """Resolve one worker and only the environment differences from its parent launcher."""
    rank = _rank(opts, env)
    settings = recipe.resolve(opts)
    out = _output_root(opts, env)
    cache = out / "cache" / f"rank{rank}"
    exports = dict(ENV)
    exports.update(
        OMP_NUM_THREADS=env.get("OMP_NUM_THREADS", "1"),
        LOCAL_WORLD_SIZE="4",
        PYTHONPATH=os.pathsep.join(filter(None, [str(REPO), env.get("PYTHONPATH")])),
        DG_JIT_CACHE_DIR=env.get("DG_JIT_CACHE_DIR", str(out / "deepgemm")),
        TRITON_CACHE_DIR=str(cache / "triton"),
        CUTE_DSL_CACHE_DIR=str(cache / "cute"),
        TORCHINDUCTOR_CACHE_DIR=str(cache / "inductor"),
    )
    unset = ["PYTORCH_ALLOC_CONF"]
    if opts.schedule in ("pp4", "pp7"):
        exports["NCCL_BUFFSIZE"] = "1048576"
    else:
        unset.append("NCCL_BUFFSIZE")

    settings["tensorboard_dir"] = str(out / "tensorboard")
    identity = (opts.wandb_project, opts.wandb_entity, opts.wandb_exp_name)
    if any(value is not None for value in identity):
        if (
            not all(identity)
            or not all(c.isascii() and (c.isalnum() or c in "-_.") for c in opts.wandb_exp_name)
            or opts.wandb_exp_name in (".", "..")
        ):
            raise ValueError("Provide a W&B entity, project and unique path-safe experiment name")
        mode = env.get("WANDB_MODE", "offline")
        if mode not in ("online", "offline"):
            raise ValueError("W&B requires WANDB_MODE=online or offline")
        folder = str(out / "wandb")
        settings.update(
            wandb_project=opts.wandb_project,
            wandb_entity=opts.wandb_entity,
            wandb_exp_name=opts.wandb_exp_name,
            wandb_run_id=opts.wandb_exp_name,
            wandb_save_dir=folder,
        )
        exports.update(
            WANDB_MODE=mode,
            WANDB_DIR=folder,
            WANDB_RUN_ID=opts.wandb_exp_name,
            WANDB_PROJECT=opts.wandb_project,
            WANDB_ENTITY=opts.wandb_entity,
            WANDB_CONSOLE="off",
            WANDB_DISABLE_CODE="true",
            WANDB_DISABLE_GIT="true",
        )
    # Reuse the existing YAML-to-CLI encoder for list-valued and switch arguments.
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    from examples.moe_recipes.glm5_2.run import _arguments

    command = [sys.executable, "pretrain_hybrid.py", *_arguments(settings)]
    if opts.profile and rank in settings["profile_ranks"]:
        prefix = out / "nsys" / f"rank{rank}"
        command = ["nsys", "profile", *NSYS_FLAGS, f"--output={prefix}", *command]
    if env.get("GLM52_BINDPCIE"):
        command.insert(0, env["GLM52_BINDPCIE"])
    return command, exports, unset


def main() -> None:
    """Run under torchrun or an equivalent rank environment."""
    cli = parser()
    opts = cli.parse_args()
    try:
        command, exports, unset = worker(opts, os.environ)
    except ValueError as exc:
        cli.error(str(exc))
    if opts.dry_run:
        assignments = [f"{key}={value}" for key, value in exports.items()]
        unsets = [item for key in unset for item in ("-u", key)]
        print(
            f"cd {shlex.quote(str(REPO))} && "
            + shlex.join(["env", *unsets, *assignments, *command])
        )
        return

    if opts.profile and "nsys" in command[:2] and not shutil.which("nsys"):
        cli.error("Install Nsight Systems on every profiling node for --profile")
    env = os.environ.copy()
    for key in unset:
        env.pop(key, None)
    env.update(exports)
    for key in (
        "TRITON_CACHE_DIR",
        "CUTE_DSL_CACHE_DIR",
        "TORCHINDUCTOR_CACHE_DIR",
        "DG_JIT_CACHE_DIR",
    ):
        Path(exports[key]).mkdir(parents=True, exist_ok=True)
    if opts.profile:
        (_output_root(opts, env) / "nsys").mkdir(parents=True, exist_ok=True)
    os.chdir(REPO)
    os.execvpe(command[0], command, env)


if __name__ == "__main__":
    main()
