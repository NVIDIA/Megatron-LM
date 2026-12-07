# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Grouped normalization parity across model layouts in one compiler process."""

import unittest

import torch
from torch.nn import functional as F

from megatron.core.models.dit.grouped_layers import GroupedRMSNorm
from tests.unit_tests.models.dit.test_minimax_h3_te import assert_similarity


@unittest.skipUnless(torch.cuda.is_available(), "Compiled normalization requires CUDA")
class TestGroupedRMSNorm(unittest.TestCase):
    def test_model_layouts_share_arithmetic_without_cache_collisions(self):
        # Main-model mHC, pre-attention/MLP, Q/K, and final video/audio norms
        # exercise dtype, rank, scale gathering, QKV strides, view-base guards,
        # and both sides of Inductor's large-row scheduling threshold.
        cases = []
        for groups in (3, 1):
            cases.extend(
                [
                    (9259, 768, None, torch.bfloat16, torch.float32, groups, False),
                    (9259, 192, None, torch.bfloat16, torch.bfloat16, groups, False),
                    (9259, 192, None, torch.bfloat16, torch.bfloat16, groups, True),
                    (9259, 64, 3, torch.bfloat16, torch.float32, groups, False),
                ]
            )
        cases.extend(
            [
                (8960, 768, None, torch.float32, torch.float32, 1, False),
                (32, 768, None, torch.float32, torch.float32, 1, False),
                # Cover FP32 3D head-norm inputs alongside BF16 layouts.
                (4097, 128, 8, torch.float32, torch.float32, 3, False),
                (4097, 128, 8, torch.float32, torch.float32, 1, False),
            ]
        )
        torch.manual_seed(198)
        for repeat in range(2):
            for rows, dim, heads, dtype, out_dtype, groups, nested_base in cases:
                with self.subTest(
                    repeat=repeat,
                    rows=rows,
                    dim=dim,
                    heads=heads,
                    dtype=dtype,
                    groups=groups,
                    nested_base=nested_base,
                ):
                    if heads is None:
                        shape = (rows, 1, dim) if nested_base else (rows, dim)
                        hidden = torch.randn(shape, device="cuda", dtype=dtype).view(rows, dim)
                    else:
                        # Select Q from a fused QKV allocation without making it contiguous.
                        hidden = torch.randn(rows, 3 * heads, dim, device="cuda", dtype=dtype)[
                            :, :heads
                        ]
                    hidden.requires_grad_()
                    reference = hidden.detach().clone().requires_grad_()
                    norm = GroupedRMSNorm(dim, groups, out_dtype=out_dtype).cuda()
                    with torch.no_grad():
                        norm.weight.normal_(std=0.05)
                    reference_weight = norm.weight.detach().clone().requires_grad_()
                    tags = torch.arange(rows, device="cuda") % groups if groups > 1 else None
                    actual = norm(hidden, tags)

                    weights = (1 + reference_weight).view(groups, dim)
                    scale = weights[0] if groups == 1 else weights[tags]
                    if heads is not None and groups > 1:
                        scale = scale.unsqueeze(1)
                    expected = (F.rms_norm(reference.float(), (dim,), eps=norm.eps) * scale).to(
                        out_dtype
                    )
                    assert_similarity(self, actual, expected, "grouped RMSNorm output")
                    gradient = torch.randn_like(actual)
                    actual.backward(gradient)
                    expected.backward(gradient)
                    assert_similarity(self, hidden.grad, reference.grad, "input gradient")
                    assert_similarity(
                        self, norm.weight.grad, reference_weight.grad, "scale gradient"
                    )


if __name__ == "__main__":
    unittest.main()
