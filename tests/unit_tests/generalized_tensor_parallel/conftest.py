# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Apply the shared GTP fixtures to every module in this directory.

The GTP bucket runs every module in one process, so a module that forgets to import these
would leak GTP and FP8 state into the next one.
"""

from tests.unit_tests.generalized_tensor_parallel.gtp_test_utils import (  # noqa: F401
    _torchrun_dist_init,
    reset_fp8_state,
    reset_gtp_globals,
)
