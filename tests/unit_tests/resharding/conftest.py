# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import pytest

from megatron.core.tuning import AutotunePolicy, install
from megatron.core.tuning.policy import DEFAULT_MODULES
from tests.unit_tests.test_utilities import frozen_heap


@pytest.fixture(scope="package", autouse=True)
def pinned_triton_autotune():
    """Pin each autotuned Triton kernel to one config, as deterministic runs do.

    In the default mode every fresh process compiles and times every candidate config of each
    autotuned kernel at its first shape, which dominated the model-swap tests of hybrid models
    (FLA's gated delta rule and mamba_ssm's kernels among them). The timed winner depends on the
    machine, so no test can rely on it.
    """
    install(AutotunePolicy(mode="pinned", modules=DEFAULT_MODULES + ("fla",)))
    yield
    install()


@pytest.fixture(scope="package", autouse=True)
def frozen_import_heap():
    """Garbage collections in these tests skip what the process imported (frozen_heap)."""
    with frozen_heap():
        yield
