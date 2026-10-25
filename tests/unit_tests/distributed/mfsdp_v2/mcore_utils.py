# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Shared cleanup helpers for MFSDP v2 MCore tests."""

from tests.unit_tests.test_utilities import Utils


def destroy_model_parallel():
    """Reset model-parallel state; distributed_setup owns process-group teardown."""
    Utils.destroy_model_parallel()
