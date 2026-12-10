# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Train a standalone Engram residual and compare EP row owners with a full-batch reference."""

import os
from pathlib import Path

import torch
import torch.distributed as dist
from torch import Tensor

from megatron.core.models.engram import Engram, EngramConfig
from megatron.core.models.engram.distributed_embedding import EPShardedEmbeddingTable
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer.transformer_config import TransformerConfig


def check_requests(tables: list[EPShardedEmbeddingTable], hashes: Tensor) -> None:
    """Require distinct requests on each rank and repeated requests to remote owners."""
    gathered = [torch.empty_like(hashes) for _ in range(dist.get_world_size())]
    dist.all_gather(gathered, hashes)
    assert torch.stack(gathered).flatten(1).unique(dim=0).size(0) == len(gathered)
    for rows, table in zip(hashes.unbind(dim=-1), tables, strict=True):
        remote = rows[(rows < table.row_start) | (rows >= table.row_end)]
        assert remote.unique().numel() < remote.numel(), "expected repeated remote row IDs"


def run(device: torch.device) -> None:
    world = dist.get_world_size()
    rank = dist.get_rank()
    if not 2 <= world <= 16:
        raise ValueError("Engram EP needs 2 to 16 ranks for this 16-token test fixture.")

    torch.manual_seed(17)
    host = TransformerConfig(
        num_layers=1,
        hidden_size=8,
        num_attention_heads=1,
        params_dtype=torch.float64,
        use_cpu_initialization=True,
    )
    memory = EngramConfig(
        global_vocab_sizes=(17, 19),
        layer_ids=(1,),
        max_ngram_order=3,
        num_hash_heads=1,
        memory_dim=4,
        kernel_size=3,
        hash_seed=0,
        boundary_token_id=0,
        tokenizer_map_path=str(Path(__file__).with_name("tokenizer_map.json")),
    )
    reference = Engram(host, memory, 1, ProcessGroupCollection()).to(device)
    sharded = Engram(host, memory, 1, ProcessGroupCollection(ep=dist.group.WORLD)).to(device)
    tables: list[EPShardedEmbeddingTable] = []
    for table in sharded.embedding.tables:
        assert isinstance(table, EPShardedEmbeddingTable)
        tables.append(table)
    owned_rows = {t.weight: slice(t.row_start, t.row_end) for t in tables}
    full_weights = dict(reference.named_parameters())
    with torch.no_grad():
        reference.short_conv.weight.normal_(std=0.03)
        for name, weight in sharded.named_parameters():
            weight.copy_(full_weights[name][owned_rows.get(weight, slice(None))])

    # Each owner processes one rank's tokens. The reference sees their concatenated batch.
    ids = (torch.arange(32, device=device) + torch.arange(world, device=device)[:, None]) % 16
    full_hidden = torch.randn(32, world, 8, dtype=torch.float64, device=device, requires_grad=True)
    local = slice(rank, rank + 1)
    hidden = full_hidden[:, local].detach().contiguous().requires_grad_()
    requested: list[Tensor] = []
    with sharded.embedding.register_forward_pre_hook(lambda _, args: requested.append(args[0])):
        actual = hidden + sharded(hidden, ids[local])
    check_requests(tables, requested[0])
    expected = full_hidden + reference(full_hidden, ids)
    torch.testing.assert_close(actual, expected[:, local])

    actual.square().sum().backward()
    expected.square().sum().backward()
    assert full_hidden.grad is not None and hidden.grad is not None
    torch.testing.assert_close(hidden.grad, full_hidden.grad[:, local])
    for name, weight in sharded.named_parameters():
        full_grad = full_weights[name].grad
        assert weight.grad is not None and full_grad is not None, name
        if weight not in owned_rows:
            # Dense weights are replicated. EP backward has already summed table gradients.
            dist.all_reduce(weight.grad)
        torch.testing.assert_close(weight.grad, full_grad[owned_rows.get(weight, slice(None))])

    before = {weight: weight.detach().clone() for weight in owned_rows}
    torch.optim.SGD(sharded.parameters(), lr=0.1).step()
    torch.optim.SGD(reference.parameters(), lr=0.1).step()
    assert any(not torch.equal(weight, old) for weight, old in before.items())
    for name, weight in sharded.named_parameters():
        torch.testing.assert_close(weight, full_weights[name][owned_rows.get(weight, slice(None))])


if __name__ == "__main__":
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)
    try:
        run(device)
        if dist.get_rank() == 0:
            print(f"Engram EP forward, backward and SGD passed on {dist.get_world_size()} ranks")
    finally:
        dist.destroy_process_group()
