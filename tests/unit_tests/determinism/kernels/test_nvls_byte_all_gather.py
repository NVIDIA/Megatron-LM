# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Byte-exact NVLS weight gathers and MFSDP MXFP8/Adam training parity.

Run the worker in fresh processes because PyTorch's CUDA and NCCL symmetric
memory allocators cannot coexist after either backend has allocated storage.
The normal unit suite uses NCCL symmetric memory. The worker can also be run
directly with ``python -m torch.distributed.run --standalone --nproc-per-node=4
-m tests.unit_tests.determinism.kernels.test_nvls_byte_all_gather --worker``.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.distributed as dist

from megatron.core.ops.collectives.nvls_byte_all_gather import NVLSByteAllGather, _row_width


@pytest.mark.parametrize(
    'ranges,total,capacity,expected',
    [
        (((0, 16), (16, 24)), 40, 64, 8),
        (((24, 16), (0, 24)), 40, 64, 8),
        (((0, 0), (0, 40)), 40, 64, 8),
        (((0, 0), (0, 0)), 0, 64, 2048),
        (((0, 16), (24, 16)), 40, 64, None),
        (((0, 24), (16, 24)), 40, 64, None),
        (((0, 16), (16, 24)), 40, 32, None),
        (((0, 17), (17, 23)), 40, 64, None),
    ],
)
def test_byte_range_partition(ranges, total, capacity, expected):
    """Permuted/empty ranges work; holes, overlaps, misalignment and overflow do not."""
    assert _row_width(ranges, total, capacity) == expected


def _changing_payloads(transport, group, device):
    rank, size = dist.get_rank(group), dist.get_world_size(group)
    # Group order differs from byte order, and group-rank zero contributes no bytes.
    sizes = [256 * peer for peer in range(size)]
    offsets = [sum(sizes[peer + 1 :]) for peer in range(size)]
    ranges = tuple(zip(offsets, sizes))
    total = sum(sizes)
    streams = [torch.cuda.Stream(device), torch.cuda.Stream(device)]
    checks = []
    for iteration in range(24):
        with torch.cuda.stream(streams[iteration % 2]):
            source = (torch.arange(sizes[rank], device=device) + 47 * rank + iteration).to(
                torch.uint8
            )
            destination = torch.full((total,), 0xAA, device=device, dtype=torch.uint8)
            assert transport.try_all_gather(source, destination, ranges, group)
            reference = torch.empty_like(destination)
            for peer, (offset, count) in enumerate(ranges):
                reference[offset : offset + count] = (
                    torch.arange(count, device=device) + 47 * peer + iteration
                ).to(torch.uint8)
            checks.append(destination.eq(reference).all())
    # Do not synchronize between gathers: the reuse barrier and cross-stream
    # producer event must protect every previous destination copy.
    torch.cuda.synchronize(device)
    assert all(check.item() for check in checks)
    source = torch.zeros(sizes[rank], device=device, dtype=torch.uint8)
    destination = torch.full((total,), 0xAA, device=device, dtype=torch.uint8)
    bad_ranges = tuple((offset, count + 1) for offset, count in ranges)
    assert not transport.try_all_gather(source, destination, bad_ranges, group)
    assert destination.eq(0xAA).all().item()
    assert transport.try_all_gather(source[:0], destination[:0], ((0, 0),) * size, group)
    assert not transport.try_all_gather(source.float(), destination.float(), ranges, group)


def _quantized_planes(transport, device, size):
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import Replicate

    from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental.placement import (
        BlockAtomic,
        ShardLayout,
    )
    from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental.quantized_dbuffer import (
        QuantizedDBuffer,
    )

    mesh = init_device_mesh('cuda', (size,))
    for shard_layout in [ShardLayout.PADDED, ShardLayout.UNPADDED]:
        source = QuantizedDBuffer.empty(
            mesh, (BlockAtomic(32),), [(32 * (size + 1), 128)], device, shard_layout=shard_layout
        )
        for index, plane in enumerate(source.planes):
            # Exercise arbitrary bytes, including non-finite FP8/scale encodings.
            plane.local_buffer.copy_(
                (
                    torch.arange(plane.local_buffer.numel(), device=device)
                    + 31 * index
                    + dist.get_rank()
                ).to(torch.uint8)
            )
        reference = source.redistribute((Replicate(),))
        actual = source.redistribute((Replicate(),), all_gather_transport=transport)
        for left, right in zip(reference.planes, actual.planes):
            assert torch.equal(left.local_buffer, right.local_buffer)
        for rowwise, columnwise in [(True, False), (False, True)]:
            for plane in actual.planes:
                plane.local_buffer.fill_(0xAA)
            source.redistribute(
                (Replicate(),),
                out=actual,
                rowwise=rowwise,
                columnwise=columnwise,
                all_gather_transport=transport,
            )
            selected = actual.planes_for(rowwise=rowwise, columnwise=columnwise)
            expected = reference.planes_for(rowwise=rowwise, columnwise=columnwise)
            for left, right in zip(expected, selected):
                assert torch.equal(left.local_buffer, right.local_buffer)


def _training(device, size, enabled):
    import transformer_engine.pytorch as te
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import Shard
    from transformer_engine.common.recipe import MXFP8BlockScaling
    from transformer_engine.pytorch.optimizers import FusedAdam

    from megatron.core.distributed.fsdp.src.megatron_fsdp import MixedPrecisionPolicy
    from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental import (
        FsdpContext,
        Placements,
        RuntimePolicy,
        fully_shard,
        fully_shard_context,
        fully_shard_optimizer,
    )
    from tests.unit_tests.distributed.mfsdp_v2.training_utils import train_model

    recipe = MXFP8BlockScaling()
    torch.manual_seed(2026)
    with te.quantized_model_init(recipe=recipe, preserve_high_precision_init_val=True):
        model = torch.nn.Sequential(
            te.Linear(128, 128, device=device, params_dtype=torch.bfloat16),
            torch.nn.GELU(),
            te.Linear(128, 128, device=device, params_dtype=torch.bfloat16),
        )
    context = FsdpContext(device, RuntimePolicy(nvls_all_gather_scratch_mb=2 if enabled else 0))
    mesh = init_device_mesh('cuda', (size,))
    placements = Placements(
        dp_axes=[0], parameter=[Shard(0)], gradient=[Shard(0)], optimizer=[Shard(0)]
    )
    with fully_shard_context(context):
        for layer in [model[0], model[2], model]:
            fully_shard(
                layer,
                mesh=mesh,
                placements=placements,
                mixed_precision_policy=MixedPrecisionPolicy(main_params_dtype=torch.float32),
            )
    optimizer = FusedAdam(model.parameters(), lr=0.01)
    fully_shard_optimizer(optimizer)
    batches = [
        (
            torch.randn(32, 128, device=device, dtype=torch.bfloat16),
            torch.randn(32, 128, device=device, dtype=torch.bfloat16),
        )
        for _ in range(2)
    ]
    with te.autocast(recipe=recipe):
        losses = train_model(model, optimizer, batches, fsdp_context=context, num_steps=3)
    state = [torch.stack(losses)]
    for layer in [model[0], model[2]]:
        for group in layer.parameter_groups:
            state.extend(
                [group.main_weight.local_buffer.clone(), group.main_grad.local_buffer.clone()]
            )
    if enabled:
        assert context.all_gather_transport._pools, 'MXFP8 weight gathers never used NVLS'
    return state


def _worker():
    torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
    dist.init_process_group('nccl')
    device = torch.device('cuda', torch.cuda.current_device())
    transport = NVLSByteAllGather(device, 2)
    _changing_payloads(transport, dist.group.WORLD, device)
    # A nonzero-global-rank subgroup verifies group-rank metadata. Both disjoint
    # groups are constructed by all ranks in the same order.
    size = dist.get_world_size()
    if size >= 4:
        even = dist.new_group(list(range(0, size, 2)))
        odd = dist.new_group(list(range(1, size, 2)))
        _changing_payloads(transport, odd if dist.get_rank() % 2 else even, device)
    _quantized_planes(transport, device, size)
    control = _training(device, size, False)
    candidate = _training(device, size, True)
    for left, right in zip(control, candidate):
        assert torch.equal(left, right), 'NVLS changed loss, FP32 gradients or Adam weights'
    torch.cuda.synchronize(device)
    print(
        f'NVLS byte gather: rank {dist.get_rank()} passed bytes, reuse, subgroups, MXFP8 and Adam',
        flush=True,
    )
    dist.barrier()
    dist.destroy_process_group()


@pytest.mark.launch_on_gb200
def test_nvls_byte_gather_replay():
    """Replay all byte planes and actual MXFP8 training against NCCL in fresh processes."""
    from tests.unit_tests.test_utilities import Utils

    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 10:
        pytest.skip('MXFP8/NVLS training replay requires Blackwell NVLink GPUs')
    gpus = torch.cuda.device_count()
    if gpus < 2 or gpus & (gpus - 1):
        pytest.skip("NVLS replay needs a power-of-two NVLink group of at least two GPUs")
    Utils.initialize_distributed()
    cpu_group = dist.new_group(backend='gloo')
    result = [None]
    if dist.get_rank() == 0:
        env = dict(os.environ)
        for key in [
            'RANK',
            'LOCAL_RANK',
            'WORLD_SIZE',
            'LOCAL_WORLD_SIZE',
            'MASTER_ADDR',
            'MASTER_PORT',
            'TORCHELASTIC_USE_AGENT_STORE',
        ]:
            env.pop(key, None)
        command = [
            sys.executable,
            '-m',
            'torch.distributed.run',
            '--standalone',
            f'--nproc-per-node={torch.cuda.device_count()}',
            '-m',
            __spec__.name,
            '--worker',
        ]
        result[0] = subprocess.run(
            command, cwd=Path(__file__).resolve().parents[4], env=env, timeout=480
        ).returncode
    dist.broadcast_object_list(result, src=0, group=cpu_group)
    dist.destroy_process_group(cpu_group)
    assert result[0] == 0


if __name__ == '__main__':
    _worker()
