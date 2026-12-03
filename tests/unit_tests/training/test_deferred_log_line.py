# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""training_log's loss sums leave the device in one copy and print with the values .item() gives."""

import pytest
import torch

from megatron.training.training import _DeferredLogLine, _zero_loss_sum

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


def test_deferred_line_prints_item_values_one_log_point_later():
    line = _DeferredLogLine()
    printed = []
    first = [
        torch.tensor([1.0 / 3.0], device='cuda'),
        torch.tensor([2.5], device='cuda').bfloat16(),
    ]
    expected_first = [t.item() for t in first]
    line.defer(first, printed.append)
    assert printed == []
    # The next log point prints the previous line first, then holds its own.
    second = [torch.tensor([7.0], device='cuda')]
    line.defer(second, printed.append)
    assert printed == [expected_first]
    # Overwriting a sum after deferring it does not change the deferred values.
    second[0].fill_(-1.0)
    line.flush()
    assert printed == [expected_first, [7.0]]
    line.flush()
    assert len(printed) == 2


def test_deferred_line_without_losses():
    line = _DeferredLogLine()
    printed = []
    line.defer([], printed.append)
    line.flush()
    assert printed == [[]]


def test_zero_loss_sum():
    total = _zero_loss_sum()
    assert total.device.type == 'cuda' and total.dtype == torch.float and total.shape == (1,)
    assert total.item() == 0.0
