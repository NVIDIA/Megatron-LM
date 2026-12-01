# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Which Gated DeltaNet kernel backends deterministic mode accepts.

Kept free of torch imports at module level so ``TransformerConfig`` can validate at construction
time and the GDN module can validate again at build time (``deterministic_mode`` may be set after
``__post_init__``, as Megatron-Bridge's determinism overrides do).

The ``transformer_engine`` backend runs cuDNN's Gated DeltaNet kernels. Their autotune pick moved
bits before nvidia-cudnn-frontend 1.33.0. The backend is therefore accepted when that version or a
newer one is installed; the install is checked at build time only, because configs are routinely
constructed on hosts without the package.
"""

import functools
import importlib.metadata
from typing import Optional

from packaging.version import Version

DETERMINISTIC_GDN_BACKENDS = frozenset({"torch", "transformer_engine"})
"""Backends whose kernels replay bit-exactly: the torch reference and TE over cuDNN."""

MIN_CUDNN_FRONTEND_VERSION = Version("1.33.0")
"""First nvidia-cudnn-frontend release with deterministic GDN autotune."""


@functools.lru_cache(maxsize=None)
def installed_cudnn_frontend_version() -> Optional[Version]:
    """Return the installed nvidia-cudnn-frontend version, or None. Cached: one lookup per process."""
    try:
        return Version(importlib.metadata.version("nvidia-cudnn-frontend"))
    except importlib.metadata.PackageNotFoundError:
        return None


def check_deterministic_gdn_backend(config, *, check_installed: bool = False) -> None:
    """Raise when ``config`` pairs ``deterministic_mode`` with a GDN kernel that may not replay.

    Args:
        config: A ``TransformerConfig`` (or a stand-in with ``deterministic_mode`` and
            ``gdn_kernel_backend``).
        check_installed: Also require the installed nvidia-cudnn-frontend to be new enough. Set
            at module build time, where the runtime environment is at hand.
    """
    if not config.deterministic_mode:
        return
    backend = config.gdn_kernel_backend
    if backend not in DETERMINISTIC_GDN_BACKENDS:
        accepted = ", ".join(repr(name) for name in sorted(DETERMINISTIC_GDN_BACKENDS))
        raise ValueError(
            f"deterministic_mode=True requires gdn_kernel_backend in {{{accepted}}} for "
            f"Gated DeltaNet; got {backend!r}, whose kernel is not deterministic."
        )
    if backend != "transformer_engine" or not check_installed:
        return

    installed = installed_cudnn_frontend_version()
    if installed is None or installed < MIN_CUDNN_FRONTEND_VERSION:
        found = "not installed" if installed is None else f"{installed} is installed"
        raise ValueError(
            "deterministic_mode=True with gdn_kernel_backend='transformer_engine' requires "
            f"nvidia-cudnn-frontend {MIN_CUDNN_FRONTEND_VERSION} or newer, whose GDN autotune is "
            f"deterministic; {found}. Upgrade it, or use gdn_kernel_backend='torch'."
        )
