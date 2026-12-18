# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Fixtures shared by the ERNIE 5.5 tests."""

import pytest

from tests.unit_tests.test_utilities import clear_nvte_env_vars


@pytest.fixture(autouse=True)
def default_attention_backend_environment():
    """Undo the root conftest's ``NVTE_FLASH_ATTN=0``/``NVTE_FUSED_ATTN=0`` for every ERNIE 5.5 test.

    These tests build their configs and process groups themselves instead of through
    ``Utils.initialize_model_parallel``, which clears the variables for Megatron-Core's own tests; with them
    set, Megatron-Core rejects the default ``attention_backend="auto"``.
    """
    clear_nvte_env_vars()
