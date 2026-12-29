# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Hugging Face model conversion and dataset support hosted by Megatron-LM."""

from megatron.training.config.instantiate_utils import target_allowlist

# These configs are local package code, just like megatron.training/models.
target_allowlist.add_prefix("megatron.bridge.")

__all__ = ["AutoBridge"]


def __getattr__(name: str):
    """Load conversion models only when their public entrypoint is requested."""
    if name == "AutoBridge":
        from megatron.bridge.models import AutoBridge

        globals()[name] = AutoBridge
        return AutoBridge
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
