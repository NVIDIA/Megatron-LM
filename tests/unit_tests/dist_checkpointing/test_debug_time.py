# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import logging
from unittest.mock import Mock

import pytest

from megatron.core.dist_checkpointing.utils import debug_time


@pytest.mark.parametrize("threshold, should_log", [(float("inf"), False), (0, True)])
def test_timing_threshold_does_not_suppress_checkpoint_errors(threshold, should_log):
    logger = Mock()
    error = RuntimeError("checkpoint write failed")
    with pytest.raises(RuntimeError) as exc:
        with debug_time("write", logger, threshold=threshold):
            raise error
    assert exc.value is error
    if should_log:
        logger.log.assert_called_once()
        assert logger.log.call_args.args[0] == logging.WARNING
    else:
        logger.log.assert_not_called()
