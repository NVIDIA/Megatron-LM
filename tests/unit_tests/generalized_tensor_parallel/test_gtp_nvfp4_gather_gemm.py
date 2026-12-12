# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Numerical check of the all-gathered native-NVFP4 GTP weight.

The weight all-gather byte-concatenates the shards' compact scales, so the gathered tensor must
be marked as holding compact scales. Marked as GEMM-swizzled instead, its scales are misread and
the GEMM output is wrong (NaN in training on TransformerEngine >= #3817).

Needs NVFP4 (Blackwell) and a world size of 4; skips otherwise.
"""

import pytest
import torch
import torch.distributed as dist

from megatron.core.tensor_parallel.gtp_api import HAVE_GTP

if not HAVE_GTP:
    pytest.skip("GTP requires TransformerEngine >= 2.19", allow_module_level=True)

import transformer_engine.pytorch as te
from transformer_engine.common.recipe import NVFP4BlockScaling

import megatron.core.tensor_parallel.generalized_tensor_parallelism as gtp
from tests.unit_tests.generalized_tensor_parallel.gtp_test_utils import (
    _requires_nvfp4,
    _run_distributed,
    _torchrun_dist_init,
    reset_fp8_state,
    reset_gtp_globals,
)

# Shard rows and input width are multiples of the 16-element NVFP4 tile, as GTP pads them.
_SHARD_ROWS, _IN_FEATURES, _TOKENS = 64, 128, 32


def _make_nvfp4_shard_linear(rank, gtp_remat_group):
    """Build this rank's pre-sharded native-NVFP4 linear and attach GTP to its weight."""
    torch.manual_seed(1234 + rank)
    with te.fp8_model_init(enabled=True, recipe=NVFP4BlockScaling()):
        layer = te.Linear(
            _IN_FEATURES, _SHARD_ROWS, bias=False, params_dtype=torch.bfloat16, device="cuda"
        )
    # Requantize the shards with one per-tensor scale, as a single weight split across the group
    # would have, so the gathered tensor's one scale fits every shard.
    quantizer = layer.weight._quantizer
    quantizer.with_amax_reduction = True
    quantizer.amax_reduction_group = gtp_remat_group
    with torch.no_grad():
        layer.weight.copy_(torch.randn_like(layer.weight, dtype=torch.bfloat16) * 0.05)
    quantizer.with_amax_reduction = False
    quantizer.amax_reduction_group = None
    layer.gtp_remat_size = gtp_remat_group.size()
    gtp.attach_gtp_to_presharded_module(layer, gtp_remat_group, pad_length=0)
    return layer


def _worker_gathered_weight_and_gemm(rank, world_size, port):
    gtp_remat_group = dist.new_group(list(range(world_size)))
    layer = _make_nvfp4_shard_linear(rank, gtp_remat_group)
    weight = layer.weight

    # Independent reference: every rank's stored shard values, stacked in rank order.
    shard = weight.dequantize(dtype=torch.float32)
    shards = [torch.empty_like(shard) for _ in range(world_size)]
    dist.all_gather(shards, shard, group=gtp_remat_group)
    full_weight = torch.cat(shards)

    gathered, _ = weight._all_gather_weight(async_op=False, fwd=True)
    torch.cuda.synchronize()
    # Compact scales gathered as compact give back every shard's values exactly; scales misread
    # as GEMM-swizzled do not.
    assert torch.equal(gathered.dequantize(dtype=torch.float32), full_weight)

    torch.manual_seed(99)
    x = torch.randn(_TOKENS, _IN_FEATURES, device="cuda", dtype=torch.bfloat16)
    with torch.no_grad(), te.fp8_autocast(enabled=True, fp8_recipe=NVFP4BlockScaling()):
        out = layer(x)
        out_again = layer(x)
    torch.cuda.synchronize()
    assert out.shape == (_TOKENS, world_size * _SHARD_ROWS)
    assert torch.isfinite(out).all()
    # The GEMM also quantizes the input to NVFP4, so compare loosely against FP32; misread
    # scales give errors of order one or NaN.
    reference = x.float() @ full_weight.t()
    relative_error = (out.float() - reference).norm() / reference.norm()
    assert relative_error < 0.25, f"relative error {relative_error.item():.3f}"
    # Identical inputs replay bit-exactly.
    assert torch.equal(out, out_again)


@pytest.mark.launch_on_gb200
def test_gathered_nvfp4_weight_matches_shards_and_gemm_reference():
    """The gathered weight holds the shards' values and gives the expected GEMM result."""
    _requires_nvfp4()
    _run_distributed(_worker_gathered_weight_and_gemm, 4)
