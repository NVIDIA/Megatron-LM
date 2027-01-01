# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import pytest
import torch

from megatron.core.models.vision.vit_model import QwenPatchMerger


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("grids", [((24, 24),), ((16, 16), (24, 24), (32, 32))])
def test_packed_qwen_patch_merger(dtype, grids):
    hidden_size, merge_size = 1152, 2
    lengths = [height * width for height, width in grids]
    generator = torch.Generator(device="cuda").manual_seed(21)
    merger = QwenPatchMerger(hidden_size, merge_size, out_hidden_size=32).to(
        device="cuda", dtype=dtype
    )
    with torch.no_grad():
        for parameter in merger.patch_norm.parameters():
            parameter.normal_(generator=generator)
    x = torch.randn(
        1, sum(lengths), hidden_size, device="cuda", dtype=dtype, generator=generator
    ).requires_grad_()

    packed = merger.packed_encoder_tokens(x)
    per_grid = torch.cat(
        [
            merger.encoder_tokens(chunk, height, width)
            for chunk, (height, width) in zip(x.split(lengths, dim=1), grids)
        ],
        dim=1,
    )
    torch.testing.assert_close(packed, per_grid)

    upstream = torch.empty_like(packed).normal_(generator=generator)
    params = tuple(merger.patch_norm.parameters())
    dx, dweight, dbias = torch.autograd.grad(packed, (x, *params), upstream)
    (per_grid_dx,) = torch.autograd.grad(per_grid, x, upstream)
    torch.testing.assert_close(dx, per_grid_dx)

    # Use a high-precision reference for the affine gradients because running
    # one LayerNorm per grid rounds each partial gradient before accumulation.
    x_ref, weight_ref, bias_ref = (
        tensor.detach().double().requires_grad_() for tensor in (x, *params)
    )
    reference = torch.nn.functional.layer_norm(
        x_ref, (hidden_size,), weight_ref, bias_ref, eps=merger.patch_norm.eps
    )
    reference_grads = torch.autograd.grad(
        reference, (weight_ref, bias_ref), upstream.reshape_as(reference).double()
    )
    tolerance = 4e-3 if dtype == torch.bfloat16 else 2e-6
    for actual, expected in zip((dweight, dbias), reference_grads):
        relative_error = (actual.double() - expected).norm() / expected.norm()
        assert relative_error.item() < tolerance
