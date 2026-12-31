# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import logging

import pytest

from megatron.core.dist_checkpointing.utils import debug_time


def test_debug_time_propagates_exceptions_below_threshold():
    logger = logging.getLogger("test_debug_time")
    with pytest.raises(RuntimeError, match="boom"):
        with debug_time("work", logger=logger, threshold=60.0):
            raise RuntimeError("boom")
