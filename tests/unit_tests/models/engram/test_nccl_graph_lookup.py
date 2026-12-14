# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Replay changing Engram requests through standard NCCL and compare with unsharded tables."""

from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F

from megatron.core.models.engram.config import EngramConfig
from megatron.core.models.engram.distributed_embedding import EPShardedMultiTableEmbedding
from megatron.core.models.engram.engram import Engram
from megatron.core.models.engram.symmetric_lookup import select_engram_lookup
from megatron.core.models.engram.variants import ENGRAM_VARIANTS
from tests.unit_tests.models.engram._test_utils import (
    make_module_config,
    make_pg_collection,
    write_tokenizer_map,
)
from tests.unit_tests.test_utilities import Utils


@pytest.mark.internal
@pytest.mark.launch_on_gb200
def test_nccl_graph_lookup_replays_new_rows_and_optimizer_updates():
    """Change owners, multiplicities and upstream gradients across parameter updates."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA Graph replay requires CUDA")
    Utils.initialize_distributed()
    group = dist.group.WORLD
    if dist.get_world_size(group) < 2:
        pytest.skip("Launch one process per GPU with torchrun")
    rank = dist.get_rank(group)
    device = torch.device("cuda", torch.cuda.current_device())
    config = SimpleNamespace(
        use_cpu_initialization=False,
        params_dtype=torch.float32,
        perform_initialization=False,
        sequence_parallel=False,
        deterministic_mode=True,
        communication_backend="nccl",
        cuda_graph_lookup=True,
    )
    sizes, width = (17, 2), 4
    embedding = EPShardedMultiTableEmbedding(
        config, sizes, width, lambda tensor: None, ep_group=group
    )
    lookup = select_engram_lookup(config, group)(embedding)
    weights = tuple(table.weight for table in embedding.tables)
    full = [
        torch.arange(size * width, device=device, dtype=torch.float32)
        .reshape(size, width)
        .div(4)
        .requires_grad_()
        for size in sizes
    ]
    with torch.no_grad():
        for table, source in zip(embedding.tables, full):
            table.weight.copy_(source[table.row_start : table.row_end])
    # Unequal local capacities and a table with empty owners on four ranks.
    ids = torch.zeros((4 + rank, 2), device=device, dtype=torch.long)
    residual = torch.ones((*ids.shape, width), device=device, requires_grad=True)

    def iteration():
        output = lookup(ids)
        grads = torch.autograd.grad((output * residual).sum(), (residual, *weights))
        return output, grads

    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        iteration()
        iteration()
    torch.cuda.current_stream().wait_stream(side)
    with pytest.raises(ValueError, match="fixed input shape"):
        lookup(ids[:-1] if rank == 0 else ids)
    dist.barrier(group)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output, actual_grads = iteration()

    position = torch.arange(ids.shape[0], device=device)
    for step in range(3):
        with torch.no_grad():
            # All ranks request row zero, then switch owners and change duplicate multiplicities.
            ids[:, 0] = (position * (step + 1) + rank * 5) % sizes[0] if step else 0
            ids[:, 1] = (position + step + rank) % sizes[1] if step else 0
            residual.copy_((position[:, None, None] + step + rank + 1).expand_as(residual))
        graph.replay()
        reference = torch.stack(
            [F.embedding(ids[:, i], weight) for i, weight in enumerate(full)], 1
        )
        grads = torch.autograd.grad((reference * residual).sum(), (residual, *full))
        assert torch.equal(output, reference)
        assert torch.equal(actual_grads[0], grads[0])
        for table, actual, grad, source in zip(embedding.tables, actual_grads[1:], grads[1:], full):
            dist.all_reduce(grad, group=group)
            expected = grad[table.row_start : table.row_end]
            assert torch.equal(actual, expected)
            with torch.no_grad():
                table.weight.add_(actual, alpha=-0.125)
                source.add_(grad, alpha=-0.125)
                assert torch.equal(table.weight, source[table.row_start : table.row_end])


@pytest.mark.internal
@pytest.mark.launch_on_gb200
@pytest.mark.parametrize("variant", ENGRAM_VARIANTS)
def test_full_module_graph_matches_eager_through_fusion(tmp_path, variant):
    """Capture each installed variant and compare hidden-state and parameter gradients."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA Graph replay requires CUDA")
    Utils.initialize_distributed()
    torch.manual_seed(17)
    groups = make_pg_collection(ep=dist.group.WORLD)
    options = dict(
        global_vocab_sizes=(17, 19),
        layer_ids=(1,),
        max_ngram_order=3,
        num_hash_heads=2,
        memory_dim=8,
        kernel_size=4,
        hash_seed=0,
        boundary_token_id=0,
        variant=variant,
        communication_backend="nccl",
    )
    if variant == "qwen":
        options.update(global_vocab_sizes=(17, 17), unigram_vocab_size=32, tokenizer_map_path="")
    else:
        options["tokenizer_map_path"] = str(write_tokenizer_map(tmp_path / "map.json"))

    def make_module(graph):
        return Engram(
            make_module_config(dtype=torch.float32, deterministic_mode=True),
            EngramConfig(**options, cuda_graph_lookup=graph),
            1,
            groups,
        ).cuda()

    eager, captured = make_module(False), make_module(True)
    with torch.no_grad():
        if getattr(eager, "short_conv", None) is not None:
            eager.short_conv.weight.normal_(std=0.03)
    captured.load_state_dict(eager.state_dict())
    ids = torch.zeros((2, 12), device="cuda", dtype=torch.long)
    hidden = torch.randn(12, 2, 8, device="cuda", requires_grad=True)
    upstream = torch.randn_like(hidden)

    def forward_backward(model):
        output = model(hidden, ids)
        return output, torch.autograd.grad(output, (hidden, *model.parameters()), upstream)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        forward_backward(captured)
        forward_backward(captured)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output, gradients = forward_backward(captured)
    for step in (0, 1, 2):
        with torch.no_grad():
            ids.random_(0, 2 + 10 * step)
            hidden.normal_()
            upstream.normal_()
        graph.replay()
        expected, expected_grads = forward_backward(eager)
        torch.testing.assert_close(output, expected, rtol=1e-5, atol=1e-6)
        for actual, reference in zip(gradients, expected_grads):
            torch.testing.assert_close(actual, reference, rtol=2e-5, atol=2e-6)
