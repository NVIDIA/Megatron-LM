# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Publish both MXFP8 expert GEMM directions and MoK scales through an NCCL graph."""

import json
import os
import traceback
from contextlib import contextmanager
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
from torch import nn

from megatron.core import parallel_state
from megatron.core.fp8_utils import (
    copy_back_gathered_bf16_into_fp8_param,
    copy_tensor_to_quantized_param,
    get_grouped_quantized_members,
)
from megatron.core.transformer.loop.core_replica import CorePipelineReplica
from megatron.core.transformer.moe.megakernel.mok.weights import (
    _native_single_grouped_weight_view,
    _native_split_weight_view,
    _parameter_storage_attr,
)
from tests.unit_tests.test_utilities import Utils


@contextmanager
def _checked(control, phase):
    """Publish a local failure before its peer enters another GPU collective."""
    error = None
    try:
        yield
    except Exception:
        error = f"rank={dist.get_rank()} phase={phase}\n{traceback.format_exc()}"
        print(error, flush=True)
    results = [None] * dist.get_world_size(control)
    dist.all_gather_object(results, error, group=control)
    failures = [v for v in results if v is not None]
    if failures:
        raise RuntimeError("\n".join(failures))


@torch.enable_grad()
def _grouped_experts(single_grouped):
    from transformer_engine.common.recipe import MXFP8BlockScaling
    from transformer_engine.pytorch import GroupedLinear, quantized_model_init

    with quantized_model_init(enabled=True, recipe=MXFP8BlockScaling()):
        # Four local experts, matching the production 256-expert / EP64 shard.
        # FC1 contains the packed gate and up projections.
        return nn.ModuleList(
            [
                GroupedLinear(
                    4,
                    k,
                    m,
                    bias=False,
                    params_dtype=torch.bfloat16,
                    device='cuda',
                    single_grouped_weight=single_grouped,
                )
                for m, k in ((512, 512), (512, 256))
            ]
        )


def _parameters(module):
    return tuple(module.parameters(recurse=False))


def _packed_storage(module):
    params = _parameters(module)
    if len(params) != 1:
        return {
            f'{name}_{i}': _parameter_storage_attr(p, name)
            for i, p in enumerate(params)
            for name in (
                'rowwise_data',
                'columnwise_data',
                '_rowwise_scale_inv',
                '_columnwise_scale_inv',
            )
        }
    param = params[0]
    # Independent of CorePipelineReplica's traversal: inspect native packed TE
    # data and both E8M0 scale directions from each actual grouped member.
    values = {'row_data': param.rowwise_data, 'column_data': param.columnwise_data}
    for i, member in enumerate(get_grouped_quantized_members(param, create_if_missing=True)):
        values[f'row_scale_{i}'] = member._rowwise_scale_inv
        values[f'column_scale_{i}'] = member._columnwise_scale_inv
    return values


def _mok_views(module, cached=None):
    params = _parameters(module)
    rows, cols = params[0].shape[-2:]
    if len(params) == 1:
        view = _native_single_grouped_weight_view(
            params[0], num_experts=4, rows=rows, columns=cols, use_mxfp8=True, cached_view=cached
        )
        return view, view[:4]
    view = _native_split_weight_view(
        params, rows=rows, columns=cols, use_mxfp8=True, cached_view=cached
    )
    return view, (
        view.data,
        view.scale,
        view.transposed_data,
        view.transposed_scale,
        *view.scale_tensors,
        *view.transposed_scale_tensors,
    )


@torch.no_grad()
def _run_pair(stage, group, single_grouped, control):
    with _checked(control, "TE weight construction with training gradient mode"):
        actual, oracle = _grouped_experts(single_grouped), _grouped_experts(single_grouped)
        for module in (*actual, *oracle):
            for field, tensor in _packed_storage(module).items():
                if not isinstance(tensor, torch.Tensor):
                    raise ValueError(f"Missing MXFP8 {field} in {type(module).__name__}")
    with _checked(control, "replica construction"):
        replica = CorePipelineReplica(actual, group)
    graph = torch.cuda.CUDAGraph() if single_grouped else None
    copy_model_weight = (
        copy_tensor_to_quantized_param if single_grouped else copy_back_gathered_bf16_into_fp8_param
    )
    cached = [None, None]
    last_pointers = [None, None]
    info = {}
    for version in range(3):
        rng = torch.Generator(device='cuda').manual_seed(11008 + version)
        with _checked(control, f"version {version} before publish"):
            for module, ref in zip(actual, oracle):
                for p, ref_p in zip(_parameters(module), _parameters(ref)):
                    values = torch.randn(
                        p.shape, device=p.device, dtype=torch.bfloat16, generator=rng
                    )
                    values.mul_(2 ** (version * 3))
                    copy_model_weight(ref_p, values)
                    if stage == 1:
                        copy_model_weight(p, values)
                if stage == 2:
                    for field in _packed_storage(module).values():
                        field.view(torch.uint8).fill_(0x55)
        if not single_grouped or version == 0:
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
        with _checked(control, f"version {version} validate"):
            for i, (module, ref) in enumerate(zip(actual, oracle)):
                p = _parameters(module)[0]
                packed, expected = _packed_storage(module), _packed_storage(ref)
                for name, tensor in packed.items():
                    assert torch.equal(
                        tensor.view(torch.uint8), expected[name].view(torch.uint8)
                    ), f'FC{i+1} {name} differs at optimizer version {version}'
                # The MoK views cache row/column payload addresses and separately
                # swizzle E8M0 scales each update. Verify what the kernel consumes.
                view, current = _mok_views(module, cached[i])
                _, reference = _mok_views(ref)
                for index, (got, want) in enumerate(zip(current, reference)):
                    assert torch.equal(
                        got.view(torch.uint8), want.view(torch.uint8)
                    ), f'FC{i+1} MoK view {index} differs at optimizer version {version}'
                pointers = tuple(t.data_ptr() for t in current)
                if last_pointers[i] is not None:
                    assert pointers == last_pointers[i]
                last_pointers[i] = pointers
                cached[i] = view
                info[f'FC{i+1}'] = {
                    'expert_shard_shape': [4, *list(p.shape[-2:])],
                    'bytes': sum(v.numel() * v.element_size() for v in packed.values()),
                    'payload_dtype': str(current[0].dtype),
                    'scale_dtype': str(current[1].dtype),
                }
    if stage == 2:
        print(
            'PP2 validated three MXFP8 expert publications:',
            json.dumps({'single_grouped': single_grouped, **info}),
            flush=True,
        )


@pytest.mark.skipif(
    os.environ.get('WORLD_SIZE') != '4' or not torch.cuda.is_available(),
    reason='requires four CUDA ranks',
)
@pytest.mark.parametrize('single_grouped', [False, True], ids=['split-experts', 'single-grouped'])
def test_mxfp8_mok_expert_payload_and_scales_across_updates(single_grouped):
    Utils.initialize_model_parallel(pipeline_model_parallel_size=4)
    stage = parallel_state.get_pipeline_model_parallel_rank()
    group = parallel_state.get_pipeline_model_parallel_group()
    world_control = dist.new_group(backend='gloo', timeout=timedelta(seconds=90))
    pair_control = dist.new_group(
        [dist.get_global_rank(group, i) for i in (1, 2)],
        backend='gloo',
        timeout=timedelta(seconds=60),
    )
    with _checked(world_control, "MXFP8 owner/replica parity"):
        if stage in (1, 2):
            _run_pair(stage, group, single_grouped, pair_control)
    # Only after every rank has confirmed success: teardown itself synchronizes
    # CUDA and enters a world NCCL barrier.
    if stage in (1, 2):
        dist.destroy_process_group(pair_control)
    dist.destroy_process_group(world_control)
    Utils.destroy_model_parallel()
