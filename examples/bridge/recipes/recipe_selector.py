# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Select native recipes without importing Megatron, CUDA or model packages."""

import argparse
import tomllib
from dataclasses import dataclass
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[3]
_GPUS_PER_NODE = {"gb200": 4, "gb300": 4, "vrnvl72": 4}


@dataclass(frozen=True)
class LaunchSettings:
    """Settings needed before constructing the training config."""

    env: dict[str, str]
    one_gpu_per_rank: bool = False
    enable_experimental: bool = False


def _read_settings(path: Path) -> dict[str, LaunchSettings]:
    with path.open("rb") as source:
        spec = tomllib.load(source)
    package = ".".join(path.parent.relative_to(_ROOT).parts)
    catalog = {}
    for device, factories in spec["recipes"].items():
        module = f"{package}.{device}.{path.parent.parent.name}"
        for name, groups in factories.items():
            env = dict(spec["env"]["common"])
            for group in groups:
                env.update(spec["env"][group])
            catalog[f"{module}:{name}"] = LaunchSettings(
                env={k: str(v) for k, v in env.items()}, **spec.get("runtime", {})
            )
    return catalog


def recipe_catalog() -> dict[str, LaunchSettings]:
    """Collect model-owned launch settings on the login node."""
    catalog = {}
    for path in (_ROOT / "megatron/bridge/models").rglob("recipes/launch.toml"):
        catalog.update(_read_settings(path))
    return catalog


def worker_settings(reference: str) -> LaunchSettings:
    """Read only the selected model's manifest on each worker."""
    module = reference.partition(":")[0].split(".")
    if module[:3] == ["megatron", "bridge", "models"] and all(p.isidentifier() for p in module):
        path = _ROOT.joinpath(*module[:-2], "launch.toml")
        if path.is_file():
            settings = _read_settings(path).get(reference)
            if settings is not None:
                return settings
    raise ValueError(f"Unknown recipe {reference!r}")


def add_recipe_args(parser: argparse.ArgumentParser) -> None:
    """Add workload selectors shared by the supported pretraining recipes."""
    parser.add_argument("--model", required=True, type=str.lower)
    parser.add_argument("--gpu", required=True, type=str.lower, choices=_GPUS_PER_NODE)
    parser.add_argument("--num-gpus", required=True, type=int)
    parser.add_argument("--gpus-per-node", type=int)
    parser.add_argument("--dtype", required=True, help="BF16, FP8-MX or NVFP4")
    parser.add_argument("--variant", help="Optional recipe suffix, e.g. large_scale")


def resolve_recipe(args: argparse.Namespace) -> tuple[str, int, int]:
    """Resolve one exact factory and the requested Slurm allocation."""
    dtype = args.dtype.lower().replace("-", "").replace("_", "")
    suffix = f"_{args.variant}" if args.variant else ""
    name = f"{args.model}_pretrain_{args.num_gpus}gpu_{args.gpu}_{dtype}{suffix}_config"
    matches = [ref for ref in recipe_catalog() if ref.endswith(f":{name}")]
    if len(matches) != 1:
        raise ValueError(f"Expected one registered recipe for {name}, found {len(matches)}")
    per_node = args.gpus_per_node if args.gpus_per_node is not None else _GPUS_PER_NODE[args.gpu]
    return matches[0], args.num_gpus, per_node
