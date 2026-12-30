# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Run the in-tree ERNIE 5.5 training recipes with Megatron's native training loop."""

import argparse
import json
import os
from pathlib import Path


def main(argv=None, *, callbacks=None):
    """Resolve a recipe and overrides, optionally validating without starting training."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", required=True)
    parser.add_argument("--mode", choices=("pretrain", "sft", "finetune"))
    parser.add_argument("--step_func", choices=("ernie55_step",), default="ernie55_step")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_intermixed_args(argv)

    output = None
    overrides = []
    for entry in args.overrides:
        name, sep, value = entry.partition("=")
        if not sep:
            parser.error(f"Expected KEY=VALUE, got {entry!r}")
        name = name.lstrip("+")
        if name.startswith("env_vars."):
            os.environ[name.split(".", 1)[1]] = (
                json.loads(value) if value.startswith('"') else value
            )
        elif name == "logger.save_config_filepath":
            output = Path(value.strip('"'))
        else:
            overrides.append(entry)
    os.environ.setdefault("CUDA_DEVICE_MAX_CONNECTIONS", "1")

    from megatron.bridge.models.ernie import recipes
    from megatron.bridge.models.ernie.training import apply_overrides, pretrain

    if args.recipe not in recipes.__all__ or not args.recipe.endswith("_config"):
        parser.error(f"Unknown ERNIE 5.5 recipe {args.recipe!r}")
    if args.mode and (args.mode == "pretrain") != args.recipe.startswith("ernie55_pretrain_"):
        parser.error(f"Recipe {args.recipe} does not support {args.mode}")
    cfg = getattr(recipes, args.recipe)()
    apply_overrides(cfg, overrides)
    if args.dry_run:
        cfg.validate()
    if output is not None and int(os.environ.get("RANK", 0)) == 0:
        output.parent.mkdir(parents=True, exist_ok=True)
        cfg.to_yaml(str(output))
    if args.dry_run:
        if output is None:
            cfg.print_yaml()
        return
    pretrain(cfg, callbacks=callbacks)


if __name__ == "__main__":
    main()
