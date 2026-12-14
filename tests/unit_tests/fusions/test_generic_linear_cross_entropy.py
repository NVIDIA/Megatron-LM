# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.

"""The plain-PyTorch linear cross entropy against torch's own, alone and over a TP group.

Alone: pytest. Over a TP group (TP, then TP with sequence parallelism):
    torchrun --nproc-per-node 2 tests/unit_tests/fusions/test_generic_linear_cross_entropy.py
"""

import os

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F

from megatron.core.fusions.fused_linear_cross_entropy import LinearCrossEntropy
from megatron.core.fusions.linear_cross_entropy import generic

TOKENS, DIM, VOCAB, IGNORE = 96, 32, 400, -100


def _problem(device, dtype):
    generator = torch.Generator().manual_seed(0)
    hidden = torch.randn(TOKENS, DIM, generator=generator).to(device, dtype)
    weight = (torch.randn(VOCAB, DIM, generator=generator) / DIM**0.5).to(device, dtype)
    labels = torch.randint(0, VOCAB, (TOKENS,), generator=generator).to(device)
    labels[::7] = IGNORE
    token_weights = torch.rand(TOKENS, generator=generator).to(device)
    return hidden, weight, labels, token_weights


def _reference(hidden, weight, labels, token_weights, reduction):
    hidden, weight = hidden.clone().requires_grad_(), weight.clone().requires_grad_()
    logits = (hidden @ weight.t()).float()
    loss = F.cross_entropy(logits, labels, reduction=reduction, ignore_index=IGNORE)
    (loss * token_weights).sum().backward() if reduction == "none" else loss.backward()
    return loss.detach(), hidden.grad, weight.grad


def _fused(
    hidden, weight, labels, token_weights, reduction, tp_group=None, sequence_parallel=False
):
    hidden, weight = hidden.clone().requires_grad_(), weight.clone().requires_grad_()
    loss = LinearCrossEntropy.apply(
        hidden, weight, labels, tp_group, reduction, IGNORE, sequence_parallel
    )
    (loss * token_weights).sum().backward() if reduction == "none" else loss.backward()
    return loss.detach(), hidden.grad, weight.grad


def _close(a, b, dtype):
    tolerance = 1e-4 if dtype == torch.float32 else 3e-2
    assert torch.allclose(a.float(), b.float(), rtol=tolerance, atol=tolerance), (a - b).abs().max()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires a GPU")
@pytest.mark.skipif(
    torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 10,
    reason="Blackwell runs its own kernels",
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("reduction", ["none", "sum", "mean"])
@pytest.mark.parametrize("tile_elements", [1 << 28, 10 * VOCAB])
def test_matches_torch_on_one_gpu(dtype, reduction, tile_elements, monkeypatch):
    monkeypatch.setattr(generic, "_TILE_ELEMENTS", tile_elements)
    problem = _problem("cuda", dtype)
    for ours, theirs in zip(_fused(*problem, reduction), _reference(*problem, reduction)):
        _close(ours, theirs, dtype)


def _check_over_tp_group():
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl")
    group = dist.group.WORLD
    shard, local_tokens = VOCAB // world, TOKENS // world
    generic._TILE_ELEMENTS = 10 * shard
    for dtype in (torch.float32, torch.bfloat16):
        hidden, weight, labels, token_weights = _problem("cuda", dtype)
        weight_shard = weight[rank * shard : (rank + 1) * shard].contiguous()
        for reduction in ("none", "sum", "mean"):
            loss, d_hidden, d_weight = _reference(hidden, weight, labels, token_weights, reduction)
            # TP: every rank holds the whole hidden, and gets the whole hidden's gradient
            ours = _fused(hidden, weight_shard, labels, token_weights, reduction, group)
            for a, b in zip(ours, (loss, d_hidden, d_weight[rank * shard : (rank + 1) * shard])):
                _close(a, b, dtype)
            # TP with sequence parallelism: every rank holds its slice of the hidden
            tokens = slice(rank * local_tokens, (rank + 1) * local_tokens)
            ours = _fused(
                hidden[tokens].contiguous(),
                weight_shard,
                labels,
                token_weights,
                reduction,
                group,
                True,
            )
            for a, b in zip(
                ours, (loss, d_hidden[tokens], d_weight[rank * shard : (rank + 1) * shard])
            ):
                _close(a, b, dtype)
    print(f"rank {rank}: TP and SP match torch", flush=True)


if __name__ == "__main__":
    _check_over_tp_group()
