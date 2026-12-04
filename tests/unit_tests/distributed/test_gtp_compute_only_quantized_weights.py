# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The startup report of GTP weights that a per-module recipe quantizes at compute time only.

The storage-format predicates are mocked, so this needs neither a GPU nor Transformer Engine.
"""

from types import SimpleNamespace
from unittest import mock

import torch

from megatron.core.distributed import DistributedDataParallel

_PGB = 'megatron.core.distributed.param_and_grad_buffer'


class _Linear(torch.nn.Module):
    """A layer with one weight and, optionally, a per-module quantization recipe."""

    def __init__(self, *, recipe=None, gtp=True):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(4, 4, dtype=torch.bfloat16))
        self.weight.is_gtp_weight_remat = gtp
        if recipe is not None:
            self.te_quant_params = SimpleNamespace(
                training_recipe=SimpleNamespace(
                    fp8_quantization_recipe=recipe, fp4_quantization_recipe=None
                )
            )


def test_gtp_weights_quantized_only_at_compute_are_reported():
    """Only a GTP weight left in high precision by a quantized per-module recipe qualifies."""
    model = torch.nn.Module()
    model.bf16_stored = _Linear(recipe="mxfp8")
    model.mxfp8_stored = _Linear(recipe="mxfp8")
    model.bf16_recipe = _Linear(recipe=None)
    model.bf16_recipe.te_quant_params = SimpleNamespace(
        training_recipe=SimpleNamespace(fp8_quantization_recipe=None, fp4_quantization_recipe=None)
    )
    model.no_recipe = _Linear()
    model.not_gtp = _Linear(recipe="mxfp8", gtp=False)
    stored_quantized = model.mxfp8_stored.weight

    with (
        mock.patch(
            f'{_PGB}._param_uses_quantized_storage', side_effect=lambda p: p is stored_quantized
        ),
        mock.patch(
            'megatron.core.distributed.distributed_data_parallel._param_uses_quantized_storage',
            side_effect=lambda p: p is stored_quantized,
        ),
    ):
        names = DistributedDataParallel._gtp_weights_quantized_only_at_compute(model)

    assert names == ["bf16_stored.weight"]
