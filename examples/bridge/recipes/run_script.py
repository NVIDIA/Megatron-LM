# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Run a registered recipe under torch.distributed.run with its process environment."""

import argparse
import os
import re
import sys
from pathlib import Path

if __package__:
    from . import recipe_selector, run_recipe
else:
    import recipe_selector
    import run_recipe


def _bind_device() -> None:
    """Limit NCCL EP buffer mappings to the GPU assigned to this worker."""
    rank = int(os.environ["LOCAL_RANK"])
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(rank)
        return
    devices = visible.split(",")
    if len(devices) == 1:
        return
    if not 0 <= rank < len(devices):
        raise ValueError(f"LOCAL_RANK={rank} outside CUDA_VISIBLE_DEVICES={visible}")
    os.environ["CUDA_VISIBLE_DEVICES"] = devices[rank]


def _prepare_environment(
    settings: recipe_selector.LaunchSettings, env: list[str], overrides: list[str]
) -> bool:
    """Install defaults before importing torch. Explicit flags take precedence."""
    for name, value in settings.env.items():
        os.environ.setdefault(name, value)
    for assignment in env:
        name, sep, value = assignment.partition("=")
        if not sep or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
            raise ValueError(f"Expected --env KEY=VALUE, got {assignment!r}")
        os.environ[name] = value

    # Only NCCL EP benefits from narrowing device visibility. Honor dispatcher overrides.
    if "LOCAL_RANK" not in os.environ:
        return False
    fields = dict(item.split("=", 1) for item in overrides if "=" in item)
    backend = fields.get("model.transformer.moe_flex_dispatcher_backend")
    bind = settings.one_gpu_per_rank if backend is None else backend == "ncclep"
    if (
        not bind
        or fields.get("model.transformer.moe_token_dispatcher_type", "flex") != "flex"
        or fields.get("model.transformer.moe_megakernel_backend", "null") != "null"
    ):
        return False
    _bind_device()
    return True


def main(argv: list[str] | None = None) -> None:
    """Bootstrap the worker and delegate to the native recipe runner."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--recipe", required=True, help="Registered module:function")
    parser.add_argument("--benchmark-mode", action="store_true")
    parser.add_argument("--env", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument(
        "--dry-run", action="store_true", help="Validate on the worker without training"
    )
    parser.add_argument("overrides", nargs="*", metavar="KEY=VALUE")
    args = parser.parse_args(argv)

    try:
        settings = recipe_selector.worker_settings(args.recipe)
    except ValueError as exc:
        parser.error(str(exc))
    if args.dry_run:
        count = re.search(r"_(\d+)gpu_", args.recipe)
        if count:
            os.environ.setdefault("WORLD_SIZE", count[1])
    bound = _prepare_environment(settings, args.env, args.overrides)
    root = str(Path(__file__).resolve().parents[3])
    if root not in sys.path:
        sys.path.insert(0, root)
    if settings.enable_experimental:
        from megatron.core.config import set_experimental_flag

        set_experimental_flag(True)
    config = run_recipe._load_callable(args.recipe)(benchmark_mode=args.benchmark_mode)
    if bound:
        config.dist.external_gpu_device_mapping = True
    run_recipe.run_config(config, args.overrides, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
