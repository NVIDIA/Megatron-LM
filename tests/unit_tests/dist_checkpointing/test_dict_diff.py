# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import pytest
import torch

from megatron.core.dist_checkpointing.dict_utils import diff


def test_common_state_tensor_shapes_must_match():
    _, _, mismatch = diff({"scale": torch.ones(2, 1)}, {"scale": torch.ones(2)})
    assert len(mismatch) == 1
    assert mismatch[0][0] == ("scale",)
    assert mismatch[0][-2:] == (torch.Size([2, 1]), torch.Size([2]))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CPU and CUDA")
def test_common_state_tensor_diff_across_devices():
    cpu = torch.tensor([1, 2])
    gpu = cpu.cuda()
    assert diff(cpu, gpu) == ([], [], [])
    gpu[1] = 3
    _, _, mismatch = diff(cpu, gpu)
    assert mismatch[0][-1] == [[1]]
