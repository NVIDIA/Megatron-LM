# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Launch a native MLM recipe under torch.distributed.run.

Select a zero-argument Python config factory with --recipe module:function.
Trailing dotted KEY=VALUE overrides update existing config fields. Dataset
selection belongs to the recipe's cfg.data; this runner does not synchronize
sequence lengths or finalize configs. Training uses the forward step that the
recipe names in cfg.forward_step, unless --forward-step names another. Python
recipes must be trusted code.
"""

import argparse
import importlib
import sys
from collections.abc import Callable
from pathlib import Path
from pprint import pformat


def _load_callable(path: str) -> Callable:
    """Load trusted Python selected explicitly on the command line, not a YAML target."""
    module, separator, name = path.partition(":")
    if not separator or not module or not name:
        raise ValueError(f"Expected module:function, got {path!r}")
    function = getattr(importlib.import_module(module), name)
    if not callable(function):
        raise TypeError(f"{path!r} is not callable")
    return function


def _resolve_forward_step(reference: str | None) -> Callable:
    """Load cfg.forward_step through the config target allowlist.

    Overrides and saved configs can set the field too, so unlike --forward-step it loads only
    allowlisted targets, which include megatron.training. by default.
    """
    from megatron.training.config.instantiate_utils import _resolve_target

    if reference is None:
        raise ValueError(
            "No forward step: set cfg.forward_step in the recipe (or override "
            "forward_step=module:function), or pass --forward-step module:function"
        )
    parts = reference.split(":") if isinstance(reference, str) else []
    if len(parts) != 2 or not all(parts):
        raise ValueError(f"cfg.forward_step must be a module:function reference, got {reference!r}")
    return _resolve_target(".".join(parts), full_key="forward_step")


def main(argv: list[str] | None = None) -> None:
    """Load an MLM recipe, apply overrides, and validate or launch training."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--recipe", required=True, help="Config factory as module:function")
    parser.add_argument(
        "--forward-step", help="MLM forward step as module:function; defaults to cfg.forward_step"
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Validate and display config without runtime setup"
    )
    parser.add_argument("overrides", nargs="*", metavar="KEY=VALUE")
    options = parser.parse_args(argv)

    # Direct script execution must also find the source-checkout package.
    root = str(Path(__file__).resolve().parents[1])
    if root not in sys.path:
        sys.path.insert(0, root)

    import torch

    from megatron.core._rank_utils import safe_get_rank
    from megatron.training.api import pretrain
    from megatron.training.config import PretrainConfigContainer
    from megatron.training.config.utils import apply_config_overrides

    config = _load_callable(options.recipe)()
    if not isinstance(config, PretrainConfigContainer):
        raise TypeError("Recipe must return an MLM PretrainConfigContainer")
    apply_config_overrides(config, options.overrides)
    if options.forward_step is None:
        forward_step = _resolve_forward_step(config.forward_step)
    else:
        # A step named on the command line is trusted code, like the recipe. Record it, so
        # the config that a dry run prints and a checkpoint saves names the step that runs.
        forward_step = _load_callable(options.forward_step)
        config.forward_step = options.forward_step
    if options.dry_run:
        config.validate()
        if safe_get_rank() == 0:
            sys.stdout.write(f"Recipe config (not finalized):\n{pformat(config.to_dict())}\n")
        return
    pretrain(config, forward_step)
    # On failure, let torchrun report the exception and terminate peer ranks.
    # Collective teardown in a finally block can hang before the traceback is printed.
    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
