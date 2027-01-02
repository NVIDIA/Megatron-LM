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

TE_GDN_KEY_HEAD_DIM_MULTIPLE = 64
"""Key head dim multiple that every cuDNN GDN engine needs from nvidia-cudnn-frontend 1.34 on."""

TE_GDN_KEY_HEAD_DIM_MULTIPLE_VERSION = Version("1.34.0.dev0")
"""First nvidia-cudnn-frontend version whose GDN engines all decline other key head dims.

The cuTile guard came in NVIDIA/cudnn-frontend#2927, during the 1.34 dev cycle. ``dev0`` treats
every 1.34 pre-release as having it, so container dev builds are covered too.
"""


@functools.lru_cache(maxsize=None)
def installed_cudnn_frontend_version() -> Optional[Version]:
    """Return the installed nvidia-cudnn-frontend version, or None. Looked up once per process."""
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


def te_gdn_requires_key_head_dim_multiple() -> bool:
    """Return True when the installed cuDNN GDN engines all need a key head dim multiple of 64."""
    installed = installed_cudnn_frontend_version()
    return installed is not None and installed >= TE_GDN_KEY_HEAD_DIM_MULTIPLE_VERSION


def check_te_gdn_head_dims(key_head_dim: int) -> None:
    """Raise when no cuDNN GDN engine in the installed frontend can run ``key_head_dim``.

    From nvidia-cudnn-frontend 1.34 on, the cuTile GDN engine declines a key head dim that is not
    a multiple of 64, and it was the only engine that took one. Without this check, the TE backend
    fails at the first forward with ``cudnnGraphNotSupportedError: no engine``. The check covers
    only that one condition. Other dims that no engine serves on a given GPU still fail there.
    """
    if key_head_dim % TE_GDN_KEY_HEAD_DIM_MULTIPLE == 0:
        return
    if not te_gdn_requires_key_head_dim_multiple():
        return
    raise ValueError(
        "gdn_kernel_backend='transformer_engine' runs cuDNN Gated DeltaNet, which in "
        f"nvidia-cudnn-frontend {installed_cudnn_frontend_version()} needs linear_key_head_dim "
        f"to be a multiple of {TE_GDN_KEY_HEAD_DIM_MULTIPLE}; got {key_head_dim}. "
        "Use gdn_kernel_backend='torch', or 'fla' when deterministic_mode is off."
    )
