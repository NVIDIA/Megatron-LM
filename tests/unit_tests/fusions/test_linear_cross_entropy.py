# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.

"""The fused linear cross entropy against torch's own, on one GPU and over a TP group."""

import pytest
import torch
import torch.nn.functional as F

from megatron.core.fusions.fused_linear_cross_entropy import linear_cross_entropy
from megatron.core.fusions.linear_cross_entropy import generic
from tests.unit_tests.test_utilities import Utils

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

TOKENS, DIM, VOCAB, IGNORE = 96, 32, 400, -100
REDUCTIONS = ["none", "sum", "mean"]
DTYPES = pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])


def _problem(dtype):
    generator = torch.Generator().manual_seed(0)
    hidden = torch.randn(TOKENS, DIM, generator=generator).to("cuda", dtype)
    weight = (torch.randn(VOCAB, DIM, generator=generator) / DIM**0.5).to("cuda", dtype)
    labels = torch.randint(0, VOCAB, (TOKENS,), generator=generator).cuda()
    labels[::7] = IGNORE
    token_weights = torch.rand(TOKENS, generator=generator).cuda()
    return hidden, weight, labels, token_weights


def _backward(loss, token_weights, reduction):
    (loss * token_weights).sum().backward() if reduction == "none" else loss.backward()


def _reference(hidden, weight, labels, token_weights, reduction):
    hidden, weight = hidden.clone().requires_grad_(), weight.clone().requires_grad_()
    logits = (hidden @ weight.t()).float()
    loss = F.cross_entropy(logits, labels, reduction=reduction, ignore_index=IGNORE)
    _backward(loss, token_weights, reduction)
    return loss.detach(), hidden.grad, weight.grad


def _fused(
    hidden, weight, labels, token_weights, reduction, tp_group=None, sequence_parallel=False
):
    hidden, weight = hidden.clone().requires_grad_(), weight.clone().requires_grad_()
    loss = linear_cross_entropy(
        hidden, weight, labels, tp_group, reduction, IGNORE, sequence_parallel
    )
    _backward(loss, token_weights, reduction)
    return loss.detach(), hidden.grad, weight.grad


def _close(ours, theirs, dtype):
    tolerance = 1e-4 if dtype == torch.float32 else 3e-2
    for a, b in zip(ours, theirs):
        assert torch.allclose(a.float(), b.float(), rtol=tolerance, atol=tolerance), (
            (a.float() - b.float()).abs().max()
        )


@pytest.fixture(scope="module", params=[2, 4], ids=["tp2", "tp4"])
def tp_group(request):
    size = request.param
    if Utils.world_size < size or Utils.world_size % size:
        pytest.skip(f"needs a world size divisible by TP={size}")
    with Utils.interleaved_group(size) as group:
        yield group


@DTYPES
@pytest.mark.parametrize("reduction", REDUCTIONS)
@pytest.mark.parametrize("tile_elements", [1 << 28, 10 * VOCAB], ids=["one_tile", "tiles"])
def test_matches_torch_on_one_gpu(dtype, reduction, tile_elements, monkeypatch):
    Utils.initialize_distributed()
    monkeypatch.setattr(generic, "_TILE_ELEMENTS", tile_elements)
    problem = _problem(dtype)
    _close(_fused(*problem, reduction), _reference(*problem, reduction), dtype)


@DTYPES
@pytest.mark.parametrize("reduction", REDUCTIONS)
@pytest.mark.parametrize("sequence_parallel", [False, True], ids=["tp", "sp"])
def test_matches_torch_over_tp_group(tp_group, dtype, reduction, sequence_parallel, monkeypatch):
    rank, size = tp_group.rank(), tp_group.size()
    shard, local_tokens = VOCAB // size, TOKENS // size
    monkeypatch.setattr(generic, "_TILE_ELEMENTS", 10 * shard)
    hidden, weight, labels, token_weights = _problem(dtype)
    loss, d_hidden, d_weight = _reference(hidden, weight, labels, token_weights, reduction)
    vocab = slice(rank * shard, (rank + 1) * shard)
    # Without sequence parallelism every rank holds every token, and gets every token's gradient;
    # with it, each rank holds and gets its own slice of the tokens.
    tokens = (
        slice(rank * local_tokens, (rank + 1) * local_tokens) if sequence_parallel else slice(None)
    )
    ours = _fused(
        hidden[tokens].contiguous(),
        weight[vocab].contiguous(),
        labels,
        token_weights,
        reduction,
        tp_group,
        sequence_parallel,
    )
    _close(ours, (loss, d_hidden[tokens], d_weight[vocab]), dtype)
