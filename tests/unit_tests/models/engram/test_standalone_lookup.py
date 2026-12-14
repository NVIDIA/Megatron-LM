# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Verify early lookup on the baseline module without model-family or host adapters."""

import pytest
import torch

from megatron.core.models.engram import Engram, EngramConfig, EngramLookupResult

from ._test_utils import make_module_config, make_pg_collection, write_tokenizer_map


@pytest.mark.parametrize("streams", [1, 4])
@pytest.mark.parametrize("add", [True, False])
def test_standalone_early_lookup_matches_direct_forward_and_all_gradients(tmp_path, streams, add):
    torch.manual_seed(8703)
    artifact = write_tokenizer_map(tmp_path / "map.json")
    config = EngramConfig(
        global_vocab_sizes=(17, 19),
        layer_ids=(1,),
        max_ngram_order=3,
        num_hash_heads=2,
        memory_dim=8,
        kernel_size=4,
        hash_seed=0,
        boundary_token_id=0,
        tokenizer_map_path=str(artifact),
    )
    model = Engram(make_module_config(num_streams=streams), config, 1, make_pg_collection())
    with torch.no_grad():
        model.short_conv.weight.normal_(std=0.02)
    tokens = torch.tensor([[1, 3, 4, 1, 3, 4, 5, 11, 9, 4, 4, 4]])
    hidden = torch.randn(tokens.shape[1], 1, 8 * streams, dtype=torch.float64)
    grad_out = torch.randn_like(hidden)
    inputs = [hidden.clone().requires_grad_() for _ in range(2)]

    direct = model(inputs[0], tokens, add_to_hidden_states=add)
    direct_grads = torch.autograd.grad(direct, [inputs[0], *model.parameters()], grad_out)
    early = model.lookup(tokens)
    assert isinstance(early, EngramLookupResult)
    assert early.valid is None and early.cu_seqlens is None and early.memory.requires_grad
    split = model(inputs[1], add_to_hidden_states=add, lookup=early)
    split_grads = torch.autograd.grad(split, [inputs[1], *model.parameters()], grad_out)
    assert torch.equal(direct, split)
    assert all(torch.equal(a, b) for a, b in zip(direct_grads, split_grads))

    with pytest.raises(ValueError, match="lookup result does not match"):
        model(inputs[1][:-1], lookup=early)
