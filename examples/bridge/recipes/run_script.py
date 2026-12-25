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
# https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/0ccde23a411049f90314d24d2ebb05a0b1cb753c/scripts/performance/bootstrap.py
# (launch environment, one GPU per rank for NCCL EP, re-exec),
# https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/0ccde23a411049f90314d24d2ebb05a0b1cb753c/scripts/performance/utils/overrides.py
# (device mapping when one GPU is visible, sequence parallelism with --tp) and
# https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/0ccde23a411049f90314d24d2ebb05a0b1cb753c/scripts/performance/utils/utils.py
# (recipe naming scheme and the search for *_config factories).

"""Run a native MLM recipe as one rank of a launch, in benchmark mode unless told otherwise.

Name the recipe with --model --system --dtype --num-gpus and optionally --task and
--variant. They spell the factory <model>_<task>_<N>gpu_<system>_<dtype>[_<variant>]_config,
looked up under megatron/bridge/models/**/recipes/<system>/. --recipe module:function names a
factory directly. --tp, --pp, --cp, --ep, --etp, --vp, --mbs and --gbs set one config field
each, and --tp also turns sequence parallelism on above 1 and off otherwise. Dotted KEY=VALUE
overrides set any other field and are applied last.

Runs under torch.distributed.run, or under srun with one task per rank as
examples/bridge/recipes/setup_experiment.py submits it. Each rank first exports the recipe's
launch_env, keeping variables that are already set, and a recipe that names NCCL EP as its
dispatcher backend leaves the rank only its own GPU visible. Libraries read these settings
when they are imported, so the rank then restarts itself once. Python recipes must be trusted
code.
"""

import argparse
import difflib
import inspect
import os
import re
import sys
from pathlib import Path
from pprint import pformat
from typing import TYPE_CHECKING

RECIPE_DIR = Path(__file__).resolve().parent
REPO_ROOT = RECIPE_DIR.parents[2]
# Direct script execution must also find the source-checkout package and run_recipe.
for _path in (str(REPO_ROOT), str(RECIPE_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from run_recipe import _load_callable, _resolve_forward_step  # noqa: E402

if TYPE_CHECKING:
    from megatron.training.config import PretrainConfigContainer

# Flag -> the config field it sets.
FLAG_FIELDS = {
    "tp": "model.transformer.tensor_model_parallel_size",
    "pp": "model.transformer.pipeline_model_parallel_size",
    "cp": "model.transformer.context_parallel_size",
    "ep": "model.transformer.expert_model_parallel_size",
    "etp": "model.transformer.expert_tensor_parallel_size",
    "vp": "model.transformer.virtual_pipeline_model_parallel_size",
    "mbs": "train.micro_batch_size",
    "gbs": "train.global_batch_size",
}
# Set once the process environment is in place, so a rank restarts at most once.
_RESTARTED = "MEGATRON_RUN_SCRIPT_RESTARTED"


def build_parser() -> argparse.ArgumentParser:
    """Return the parser for one rank's arguments; it needs only the standard library."""
    parser = argparse.ArgumentParser(
        prog="run_script.py",  # Also when setup_experiment.py parses a job's arguments.
        description=__doc__,
        allow_abbrev=False,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    recipe = parser.add_argument_group("recipe")
    recipe.add_argument("--recipe", help="Config factory as module:function")
    recipe.add_argument("--model", help="Model name, for example deepseek_v3")
    recipe.add_argument("--task", default="pretrain", help="Task (default: pretrain)")
    recipe.add_argument("--system", help="System the recipe is written for, for example gb300")
    recipe.add_argument("--dtype", help="Precision, for example bf16, fp8mx or nvfp4")
    recipe.add_argument("--num-gpus", type=int, help="GPUs the recipe is written for")
    recipe.add_argument("--variant", help="Recipe name suffix, for example large_scale")
    recipe.add_argument(
        "--benchmark-mode",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Build the recipe as a short throughput measurement, not a training run",
    )
    fields = parser.add_argument_group("config fields")
    for flag, field in FLAG_FIELDS.items():
        fields.add_argument(f"--{flag}", type=int, metavar="N", help=field)
    parser.add_argument(
        "--dry-run", action="store_true", help="Validate and display config without runtime setup"
    )
    parser.add_argument("overrides", nargs="*", metavar="KEY=VALUE")
    return parser


def recipe_name(args: argparse.Namespace) -> str:
    """Return the name of the factory that the arguments select."""
    if args.recipe:
        module, _, name = args.recipe.partition(":")
        if not module or not name:
            raise ValueError(f"--recipe expects module:function, got {args.recipe!r}")
        return name
    missing = [
        f"--{name.replace('_', '-')}"
        for name in ("model", "system", "dtype", "num_gpus")
        if getattr(args, name) is None
    ]
    if missing:
        raise ValueError(f"Name a recipe with --recipe, or add {', '.join(missing)}")
    # Accept spellings such as FP8-MX and pre-train; recipe names write fp8mx and pretrain.
    parts = [
        args.model,
        args.task.lower().replace("-", ""),
        f"{args.num_gpus}gpu",
        args.system.lower(),
        re.sub("[-_]", "", args.dtype.lower()),
    ]
    name = "_".join(parts + ([args.variant] if args.variant else [])) + "_config"
    if not re.fullmatch(r"\w+", name):
        raise ValueError(f"Not a recipe name: {name!r}")
    return name


def _find_recipe(name: str, system: str) -> str:
    """Return module:function of the factory ``name`` among the recipes of ``system``."""
    modules = sorted((REPO_ROOT / "megatron/bridge/models").glob(f"**/recipes/{system}/*.py"))
    known = []
    for module in modules:
        factories = re.findall(r"^def ([a-z]\w*_config)\(", module.read_text(), re.MULTILINE)
        if name in factories:
            dotted = ".".join(module.relative_to(REPO_ROOT).with_suffix("").parts)
            return f"{dotted}:{name}"
        known += factories
    closest = difflib.get_close_matches(name, known, n=5, cutoff=0.0)
    raise ValueError(
        f"No recipe {name} under megatron/bridge/models/**/recipes/{system}/. "
        f"Closest there: {', '.join(closest) or 'none'}"
    )


def _build_config(args: argparse.Namespace) -> "tuple[PretrainConfigContainer, dict[str, str]]":
    """Build the selected recipe's config with overrides applied, and return its launch_env."""
    from megatron.training.config import PretrainConfigContainer
    from megatron.training.config.utils import apply_config_overrides

    path = args.recipe or _find_recipe(recipe_name(args), args.system.lower())
    recipe = _load_callable(path)
    if "benchmark_mode" in inspect.signature(recipe).parameters:
        config = recipe(benchmark_mode=args.benchmark_mode)
    elif args.benchmark_mode:
        raise ValueError(f"{path} has no benchmark mode; pass --no-benchmark-mode to train")
    else:
        config = recipe()
    if not isinstance(config, PretrainConfigContainer):
        raise TypeError("Recipe must return an MLM PretrainConfigContainer")
    flags = [
        f"{field}={getattr(args, flag)}"
        for flag, field in FLAG_FIELDS.items()
        if getattr(args, flag) is not None
    ]
    if args.tp is not None:
        flags.append(f"model.transformer.sequence_parallel={str(args.tp > 1).lower()}")
    apply_config_overrides(config, flags + args.overrides)
    if config.profiling.use_pytorch_profiler and config.logger.tensorboard_dir is None:
        raise ValueError(
            "The PyTorch profiler writes its traces beside logger.tensorboard_dir, which is "
            "unset (benchmark mode unsets it); pass logger.tensorboard_dir=<dir>"
        )
    return config, dict(getattr(recipe, "launch_env", {}))


def _visible_gpus() -> list[str]:
    return [gpu for gpu in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if gpu]


def _prepare_process(config: "PretrainConfigContainer", launch_env: dict[str, str]) -> bool:
    """Set this rank's process environment for the recipe; return whether anything changed."""
    before = dict(os.environ)
    for name, value in launch_env.items():
        os.environ.setdefault(name, value)
    model = config.model.transformer
    local_rank = os.environ.get("LOCAL_RANK")
    if (
        local_rank is not None
        and model.moe_flex_dispatcher_backend == "ncclep"
        and model.moe_megakernel_backend is None  # A megakernel does its own dispatch.
    ):
        # NCCL EP maps its buffers into every GPU the process can see, and each mapped GPU
        # slows every munmap of the process (about 11 us on Grace+Blackwell nodes, by Megatron
        # Bridge's measurement). Leave the rank only its own GPU.
        gpus = _visible_gpus()
        if not gpus:
            os.environ["CUDA_VISIBLE_DEVICES"] = local_rank
        elif int(local_rank) < len(gpus):
            os.environ["CUDA_VISIBLE_DEVICES"] = gpus[int(local_rank)]
    return dict(os.environ) != before


def main(argv: list[str] | None = None) -> None:
    """Build the selected recipe, set up the rank's process, and validate or launch training."""
    argv = sys.argv[1:] if argv is None else list(argv)
    args = build_parser().parse_intermixed_args(argv)

    import torch

    from megatron.bridge.utils.slurm import configure_slurm_distributed_env
    from megatron.core._rank_utils import safe_get_rank, safe_get_world_size
    from megatron.core.parallel_state import destroy_model_parallel
    from megatron.training.api import pretrain

    configure_slurm_distributed_env()  # The recipe's config reads LOCAL_RANK when it is built.
    config, launch_env = _build_config(args)
    forward_step = _resolve_forward_step(config.forward_step)
    # The values in effect: a variable that is already set keeps its value.
    effective = {name: os.environ.get(name, value) for name, value in launch_env.items()}
    if args.dry_run:
        config.validate()
        if safe_get_rank() == 0:
            sys.stdout.write(f"Launch environment:\n{pformat(effective)}\n")
            sys.stdout.write(f"Recipe config (not finalized):\n{pformat(config.to_dict())}\n")
        return
    if args.num_gpus not in (None, safe_get_world_size()):
        raise ValueError(
            f"--num-gpus {args.num_gpus} was launched with {safe_get_world_size()} ranks"
        )
    if _RESTARTED not in os.environ:
        changed = _prepare_process(config, launch_env)
        if safe_get_rank() == 0:
            sys.stdout.write(f"Launch environment:\n{pformat(effective)}\n")
        if changed:
            os.environ[_RESTARTED] = "1"
            sys.stdout.flush()
            # Unbuffered, as torch.distributed.run starts its workers.
            os.execv(sys.executable, [sys.executable, "-u", str(Path(__file__).resolve()), *argv])
    if len(_visible_gpus()) == 1:
        config.dist.external_gpu_device_mapping = True  # The only visible GPU is device 0.
    pretrain(config, forward_step)
    # On failure, let the launcher report the exception and terminate peer ranks.
    # Collective teardown in a finally block can hang before the traceback is printed.
    if torch.distributed.is_initialized():
        # Release model-parallel resources while their groups exist. NCCL EP borrows a
        # communicator that must be released first, or the process hangs at exit.
        destroy_model_parallel()
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
