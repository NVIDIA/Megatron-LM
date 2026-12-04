# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

from types import SimpleNamespace

import torch

from megatron.core.inference.moe.sm107_megamoe import _logical_scales


def test_megamoe_uses_logical_scale_bytes_for_each_expert():
    # Two distinct experts and both row and column tiles expose a transposed
    # tile or a scale tensor accidentally broadcast across experts.
    logical = torch.randint(0, 255, (2, 256, 8), dtype=torch.uint8)
    swizzled = logical.reshape(2, 2, 4, 32, 2, 4).permute(0, 1, 4, 3, 2, 5).contiguous()
    packed = swizzled.view(torch.int32).reshape(2, 256, 2)
    weights = SimpleNamespace(scale=packed, logical_rows=256, logical_cols=256)
    assert torch.equal(_logical_scales(weights).view(torch.uint8), logical)
