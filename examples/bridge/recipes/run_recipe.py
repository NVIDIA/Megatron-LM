# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Launch a native MLM recipe under torch.distributed.run.

Select a zero-argument Python config factory with --recipe module:function. It returns
the training container, or the run's root container when the run has algorithm sections.
Trailing dotted KEY=VALUE overrides update existing config fields of what the recipe
returns (a root's start at its member: training.train.train_iters=100). Dataset
selection belongs to the recipe's cfg.data; this runner does not synchronize
sequence lengths or finalize configs. Python recipes must be trusted code.
"""

import argparse
import dataclasses
import importlib
import sys
from collections.abc import Callable
from pathlib import Path
from pprint import pformat


def _default_forward_step(model_config: object) -> str:
    """Name the forward step for a model config when --forward-step is not given.

    GPT and Hybrid configs, including the converter subclasses that AutoBridge's
    get_model_config() returns, train with the text step. Vision-language configs
    subclass the same types, so the type alone cannot tell them apart; they declare
    vision-encoder fields, which text configs do not, and get the VLM step, as does
    any other model config.
    """
    from megatron.training.models.gpt import GPTModelConfig
    from megatron.training.models.hybrid import HybridModelConfig

    # Match a whole word of the field name, so that a field such as ``source_revision`` does not.
    declares_vision = dataclasses.is_dataclass(model_config) and any(
        "vision" in field.name.split("_") for field in dataclasses.fields(model_config)
    )
    if isinstance(model_config, (GPTModelConfig, HybridModelConfig)) and not declares_vision:
        return "megatron.training.forward_steps.llm_step:forward_step"
    return "megatron.training.forward_steps.vlm_step:forward_step"


def _load_callable(path: str) -> Callable:
    """Load trusted Python selected explicitly on the command line, not a YAML target."""
    module, separator, name = path.partition(":")
    if not separator or not module or not name:
        raise ValueError(f"Expected module:function, got {path!r}")
    function = getattr(importlib.import_module(module), name)
    if not callable(function):
        raise TypeError(f"{path!r} is not callable")
    return function


def main(argv: list[str] | None = None) -> None:
    """Load an MLM recipe, apply overrides, and validate or launch training."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--recipe", required=True, help="Config factory as module:function")
    parser.add_argument(
        "--forward-step", help="MLM forward step as module:function; defaults based on model config"
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Validate and display config without runtime setup"
    )
    parser.add_argument("overrides", nargs="*", metavar="KEY=VALUE")
    options = parser.parse_args(argv)

    # Direct script execution must also find the source-checkout package.
    root = str(Path(__file__).resolve().parents[3])
    if root not in sys.path:
        sys.path.insert(0, root)

    import torch

    from megatron.core._rank_utils import safe_get_rank
    from megatron.core.parallel_state import destroy_model_parallel
    from megatron.training.api import pretrain
    from megatron.training.config import PretrainConfigContainer, RootConfigContainer
    from megatron.training.config.utils import apply_config_overrides

    config = _load_callable(options.recipe)()
    if not isinstance(config, (PretrainConfigContainer, RootConfigContainer)):
        raise TypeError("Recipe must return an MLM PretrainConfigContainer or RootConfigContainer")
    apply_config_overrides(config, options.overrides)
    training = RootConfigContainer.wrap(config).training
    if training is None:
        raise TypeError("Recipe must describe a training run")
    forward_step = _load_callable(options.forward_step or _default_forward_step(training.model))
    if options.dry_run:
        config.validate()
        if safe_get_rank() == 0:
            sys.stdout.write(f"Recipe config (not finalized):\n{pformat(config.to_dict())}\n")
        return
    pretrain(config, forward_step)
    # On failure, let torchrun report the exception and terminate peer ranks.
    # Collective teardown in a finally block can hang before the traceback is printed.
    if torch.distributed.is_initialized():
        # Release model-parallel resources while their groups exist. NCCL EP borrows a
        # communicator that must be released first, or the process hangs at exit.
        destroy_model_parallel()
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
