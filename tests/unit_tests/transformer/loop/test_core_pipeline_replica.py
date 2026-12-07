# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Gloo checks for an owner and a read-only core replica across optimizer steps."""

import copy
import importlib.util
from pathlib import Path
from datetime import timedelta

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn

# Run on CPU-only developer hosts; importing megatron.core eagerly loads Triton.
_path = Path(__file__).resolve().parents[4] / 'megatron/core/transformer/loop/core_replica.py'
_spec = importlib.util.spec_from_file_location('core_replica', _path)
_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)
CorePipelineReplica = _module.CorePipelineReplica


class _Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.expert = nn.Linear(3, 3, bias=False, dtype=torch.float64)
        self.selector = nn.Linear(3, 3, bias=False, dtype=torch.float64)
        self.expert.weight.allreduce = False
        self.register_buffer('expert_bias', torch.zeros(2))
        self.register_buffer('local_tokens_per_expert', torch.zeros(2))

    def forward(self, x, second):
        return self.expert(x) if second else self.expert(x) + self.selector(x)


def _local_loss(blocks, x, second):
    for block in blocks:
        x = block(x, second)
    return x.sum()


def _rank_worker(rank, rendezvous):
    dist.init_process_group('gloo', init_method=rendezvous, rank=rank, world_size=3,
                            timeout=timedelta(seconds=45))
    try:
        if rank not in (1, 2):
            dist.barrier()
            return
        torch.manual_seed(171)
        reference = nn.ModuleList([_Block() for _ in range(2)])
        blocks = copy.deepcopy(reference)
        for layer in blocks:
            layer.expert.weight.allreduce = False
        if rank == 2:
            for p in blocks.parameters():
                p.data.fill_(17.)
        runtime = CorePipelineReplica(blocks, dist.group.WORLD)
        owned = [p for p in blocks.parameters() if not getattr(p, 'loop_core_replica', False)]
        assert bool(owned) == (rank == 1)
        optimizer = torch.optim.SGD(owned, lr=0.01, momentum=0.9) if owned else None
        serial_optimizer = torch.optim.SGD(reference.parameters(), lr=0.01, momentum=0.9)

        for update in range(3):
            serial_optimizer.zero_grad()
            if optimizer:
                optimizer.zero_grad()
            runtime.begin_step()
            runtime.wait_weights()
            for p, ref in zip(blocks.parameters(), reference.parameters()):
                torch.testing.assert_close(p, ref, rtol=1e-12, atol=1e-12)
            for block in blocks:
                block.local_tokens_per_expert.fill_(rank)
            for mb in range(2):
                x = torch.arange(6, dtype=torch.float64).view(2, 3) + mb + update
                for phase in (1, 2):
                    _local_loss(reference, x / (phase + 4), phase == 2).backward()
                loss = _local_loss(blocks, x / (rank + 4), rank == 2)
                if mb == 1:
                    runtime.begin_final_backward()
                loss.backward()
                if mb == 1:
                    if rank == 2:
                        assert runtime.next_batch == runtime.expert_batches == len(blocks)
                    runtime.end_final_backward()
            runtime.finish_gradients()
            if optimizer:
                for p, ref in zip(blocks.parameters(), reference.parameters()):
                    torch.testing.assert_close(p.grad, ref.grad, rtol=1e-12, atol=1e-12)
                assert (blocks[0].local_tokens_per_expert == 3.).all()
                optimizer.step()
            serial_optimizer.step()
        dist.barrier()
    finally:
        dist.destroy_process_group()


def test_shared_core_gradient_and_single_optimizer_owner(tmp_path):
    mp.spawn(_rank_worker, args=((tmp_path / 'group').as_uri(),), nprocs=3)
