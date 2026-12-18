# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Adapted from https://github.com/jingqiny-99/Megatron-Bridge/blob/80890a212a6e7ed76d42721323967a1c22e3cfcd/examples/models/ernie55/256k-cp16/run_256k.py
# Source license: Apache-2.0.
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

"""Use a Bridge override YAML with the public ERNIE 256K benchmark.

On each node with the environment from README-256k.md:
    torchrun <distributed arguments> run_256k.py before.yaml
For a config-only check in the training container:
    python run_256k.py before.yaml --dry-run logger.save_config_filepath=/tmp/before.resolved.yaml
Pass trailing KEY=VALUE arguments for Bridge training overrides. Set process environment
options in the shell before invoking the launcher.
"""

import json
import os
import sys
from collections.abc import Iterator
from pathlib import Path

from omegaconf import OmegaConf


def _dotlist(mapping: dict[str, object], prefix: str = "") -> Iterator[str]:
    for key, value in mapping.items():
        name = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            yield from _dotlist(value, name)
        else:
            # Environment defaults can introduce keys absent from the base preset.
            hydra_op = "++" if name.startswith("env_vars.") else ""
            yield f"{hydra_op}{name}={json.dumps(value)}"


def main() -> None:
    """Run the public benchmark with the selected override file."""
    if len(sys.argv) < 2:
        raise SystemExit("Usage: run_256k.py FILE.yaml [--dry-run] [KEY=VALUE ...]")
    config = OmegaConf.to_container(OmegaConf.load(sys.argv[1]), resolve=True)
    if not isinstance(config, dict):
        raise SystemExit("Expected a mapping of Bridge configuration fields in the YAML.")
    examples = Path(__file__).resolve().parents[1]
    if not os.environ.get("ERNIE55_HF_PATH"):
        raise SystemExit("Set ERNIE55_HF_PATH to the prepared 256K architecture directory.")
    extra = sys.argv[2:]
    if "--dry-run" in extra:
        script = examples / "run_recipe.py"
        args = [
            "--recipe",
            "ernie55_pretrain_256k_64gpu_gb300_bf16_config",
            "--mode",
            "pretrain",
            "--step_func",
            "ernie55_step",
        ]
    else:
        if not os.environ.get("ERNIE55_CUDA_HEAD_LIBRARY"):
            raise SystemExit("Set ERNIE55_CUDA_HEAD_LIBRARY to the built SM103 head library.")
        script = examples / "benchmark_256k.py"
        args = ["train"]
    env = os.environ.copy()
    for key, value in config.get("env_vars", {}).items():
        config["env_vars"][key] = env.setdefault(key, str(value))
    os.execve(sys.executable, [sys.executable, str(script), *args, *_dotlist(config), *extra], env)


if __name__ == "__main__":
    main()
