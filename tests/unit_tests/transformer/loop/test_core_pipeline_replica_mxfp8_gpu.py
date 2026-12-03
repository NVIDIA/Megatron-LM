# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Publish both MXFP8 expert GEMM directions and MoK scales through an NCCL graph."""

import json
import os

import pytest
import torch
import torch.distributed as dist
from torch import nn

from megatron.core import parallel_state
from megatron.core.fp8_utils import copy_tensor_to_quantized_param, get_grouped_quantized_members
from megatron.core.transformer.loop.core_replica import CorePipelineReplica
from megatron.core.transformer.moe.megakernel.mok.weights import _native_single_grouped_weight_view
from tests.unit_tests.test_utilities import Utils


def _grouped_experts():
    from transformer_engine.common.recipe import MXFP8BlockScaling
    from transformer_engine.pytorch import GroupedLinear, quantized_model_init

    with quantized_model_init(enabled=True, recipe=MXFP8BlockScaling()):
        # Four local experts, matching the production 256-expert / EP64 shard.
        # FC1 contains the packed gate and up projections.
        return nn.ModuleList([
            GroupedLinear(4, k, m, bias=False, params_dtype=torch.bfloat16, device='cuda',
                          single_grouped_weight=True)
            for m, k in ((512, 512), (512, 256))
        ])


def _packed_storage(param):
    # Independent of CorePipelineReplica's traversal: inspect native packed TE
    # data and both E8M0 scale directions from each actual grouped member.
    values = {'row_data': param.rowwise_data, 'column_data': param.columnwise_data}
    for i, member in enumerate(get_grouped_quantized_members(param, create_if_missing=True)):
        values[f'row_scale_{i}'] = member._rowwise_scale_inv
        values[f'column_scale_{i}'] = member._columnwise_scale_inv
    return values


def _mok_views(p, cached=None):
    return _native_single_grouped_weight_view(
        p, num_experts=4, rows=p.shape[1], columns=p.shape[2], use_mxfp8=True, cached_view=cached,
    )


@torch.no_grad()
def _run_pair(stage, group):
    actual, oracle = _grouped_experts(), _grouped_experts()
    replica = CorePipelineReplica(actual, group)
    graph = torch.cuda.CUDAGraph()
    cached = [None, None]
    info = {}
    for version in range(3):
        rng = torch.Generator(device='cuda').manual_seed(11008 + version)
        for module, ref in zip(actual, oracle):
            p = module.weight
            values = torch.randn(p.shape, device=p.device, dtype=torch.bfloat16, generator=rng)
            values.mul_(2 ** (version * 3))
            copy_tensor_to_quantized_param(ref.weight, values)
            if stage == 1:
                copy_tensor_to_quantized_param(p, values)
            else:
                for field in _packed_storage(p).values():
                    field.view(torch.uint8).fill_(0x55)
        if version == 0:
            # Eager priming instantiates communication and grad staging.
            replica.begin_step()
            replica.wait_weights()
        else:
            if version == 1:
                dist.barrier(group=replica.groups[0])
                torch.cuda.synchronize()
                with torch.cuda.graph(graph):
                    replica.begin_step()
                    replica.wait_weights()
            graph.replay()
        for i, (module, ref) in enumerate(zip(actual, oracle)):
            p = module.weight
            packed, expected = _packed_storage(p), _packed_storage(ref.weight)
            for name, tensor in packed.items():
                assert torch.equal(tensor.view(torch.uint8), expected[name].view(torch.uint8)), (
                    f'FC{i+1} {name} differs at optimizer version {version}'
                )
            # The MoK views cache row/column payload addresses and separately
            # swizzle E8M0 scales each update. Verify what the kernel consumes.
            current = _mok_views(p, cached[i])
            reference = _mok_views(ref.weight)
            for name, got, want in zip(('row', 'row_swizzle', 'column', 'column_swizzle'),
                                       current[:4], reference[:4]):
                assert torch.equal(got.view(torch.uint8), want.view(torch.uint8)), (
                    f'FC{i+1} MoK {name} differs at optimizer version {version}'
                )
            if cached[i] is not None:
                assert all(a.data_ptr() == b.data_ptr() for a, b in zip(current[:4], cached[i][:4]))
            cached[i] = current
            info[f'FC{i+1}'] = {
                'shape': list(p.shape),
                'bytes': sum(v.numel() * v.element_size() for v in packed.values()),
                'payload_dtype': str(current[0].dtype),
                'scale_dtype': str(current[1].dtype),
            }
    if stage == 2:
        print('PP2 validated MXFP8 expert publications (eager + 2 graph replays):',
              json.dumps(info), flush=True)


@pytest.mark.skipif(os.environ.get('WORLD_SIZE') != '4' or not torch.cuda.is_available(),
                    reason='requires four CUDA ranks')
def test_mxfp8_mok_expert_payload_and_scales_across_updates():
    Utils.initialize_model_parallel(pipeline_model_parallel_size=4)
    try:
        stage = parallel_state.get_pipeline_model_parallel_rank()
        if stage in (1, 2):
            _run_pair(stage, parallel_state.get_pipeline_model_parallel_group())
        dist.barrier()
    finally:
        Utils.destroy_model_parallel()
