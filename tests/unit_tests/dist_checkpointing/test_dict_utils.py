# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

import numpy as np
import pytest

from megatron.core.dist_checkpointing.dict_utils import diff


def test_diff_equal_numpy_scalars():
    state = {"optimizer": {"step": np.array(17)}}
    assert diff(state, {"optimizer": {"step": np.array(17)}}) == ([], [], [])


@pytest.mark.parametrize("other", [np.array(18), np.array([17])])
def test_diff_numpy_scalar_mismatch(other):
    left = {"optimizer": {"step": np.array(17)}}
    right = {"optimizer": {"step": other}}
    for first, second in ((left, right), (right, left)):
        only_left, only_right, mismatch = diff(first, second)
        assert not only_left and not only_right
        assert mismatch == [(("optimizer", "step"), np.ndarray, np.ndarray)]
