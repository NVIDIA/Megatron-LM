# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Shared prefixes in megatron/rl: the packer on the sequences of one prompt, and the launch
check. The bins of the packer train through a model in the rl_packer rows of
tests/unit_tests/shared_prefix/test_shared_prefix_model.py."""

import pytest
import torch

from megatron.core.shared_prefix import find_shared_prefixes, get_shared_prefix_plan
from megatron.core.transformer import TransformerConfig
from megatron.rl.training_setup import check_share_prefixes_model
from tests.unit_tests.shared_prefix.shared_prefix_test_utils import (
    Row,
    build_model,
    model_parallel,
    rl_pack,
    rl_trajectories,
    skip_unless_runnable,
)


def test_packer_keeps_the_sequences_of_a_prompt_together():
    """The sequences of a prompt share it in one bin. A token that equals the pad token stays a
    token of its sequence, because the packer gets the lengths before padding."""
    # A prompt of 8 tokens with completions of 4, 2, 1 and 1 tokens. Ordered by length alone, the
    # 11 tokens of a second prompt of 8 would end the bin of 22 rows in front of the dependents.
    sequences = ((0, 4, None), (0, 2, None), (0, 1, None), (0, 1, None), (1, 3, None))
    trajs, masks, lengths = rl_trajectories(dict(prompts=(8, 8), sequences=sequences))
    # The first prompt ends in the pad token. The one generated token of two sequences is it too.
    trajs[:4, 7] = 0
    trajs[2:4, 8] = 0
    _, _, _, info, params = rl_pack(trajs, masks, lengths, 1, 22)

    # A dependent stores the last prompt token and its completion. The caller keeps its lengths.
    assert info.seq_prefix == {1: (0, 7), 2: (0, 7), 3: (0, 7)}
    assert info.seq_lengths == [12, 3, 2, 2, 11] and lengths == [12, 10, 9, 9, 11]
    get_shared_prefix_plan(params[0])
    # Two prompts that differ in their last token share nothing. Without a prompt length every
    # row has the empty prefix of the first row.
    tokens = torch.tensor([[5, 6], [5, 7]])
    assert find_shared_prefixes(tokens, torch.tensor([2, 2]), 1) == ([0, 1], [1, 1])
    assert find_shared_prefixes(tokens, torch.tensor([0, 0]), 1) == ([0, 0], [0, 0])


OPTION = "--rl-sequence-packing-share-prefixes"
BOTH_LOSSES = ["aux_loss", "global_aux_loss"]
HELD_DROPOUT = "shared-prefix batches do not support attention dropout of the core attention module"


@pytest.mark.parametrize(
    "balancing, coefficients, graphs, modules, reason",
    [
        # Of three built chunks, the last two hold a dropout that only their core attention modules
        # show. The error gives the reason of megatron/core once, then the one of megatron/rl.
        ("global_aux_loss", 1e-2, None, None, "global_aux_loss"),
        # The coefficient of global_aux_loss is found by its name: the first coefficient is 0.
        # Without local graphs no layer is built with a graph of its router.
        (BOTH_LOSSES, [0.0, 1e-2], "none", ["moe_router"], "global_aux_loss"),
        # With one load-balancing type the command line gives a string and a float. Local graphs
        # of the attention layers are accepted.
        ("global_aux_loss", 1e-2, "local", ["attn"], "global_aux_loss"),
        # Local graphs with the router among their modules. global_aux_loss has coefficient 0.
        (BOTH_LOSSES, [1e-2, 0.0], "local", ["moe_router"], "CUDA graphs of the MoE router"),
    ],
    ids=["asks_the_model", "global_aux_loss_list", "global_aux_loss_string", "router_graph"],
)
def test_share_prefixes_launch_check(balancing, coefficients, graphs, modules, reason):
    """The launch check of megatron/rl refuses the model, and its whole message is the option
    and the reasons of the row."""
    moe = dict(moe_router_load_balancing_type=balancing, moe_aux_loss_coeff=coefficients)
    # A load-balancing loss and a router graph need an MoE layer. The all-to-all dispatcher is
    # set by name. At expert TP x EP of 1, as here, it is also the default of an MoE model.
    # Above 1 the default is flex with NCCL-EP.
    moe.update(num_moe_experts=8, moe_token_dispatcher_type="alltoall")
    message = f"{OPTION} does not support {reason}."
    if graphs is None:
        row = Row(pattern="*E", config=moe)
        skip_unless_runnable(row)
        with model_parallel(row):
            plain, *held = [build_model(row) for _ in range(3)]
            for chunk in held:
                chunk.decoder.layers[0].self_attention.core_attention.attention_dropout = 0.1
            with pytest.raises(ValueError) as refusal:
                check_share_prefixes_model(plain.config, [plain, *held])
        message = f"{OPTION}: {HELD_DROPOUT}. {message}"
    else:
        moe.update(cuda_graph_impl=graphs, cuda_graph_modules=modules)
        config = TransformerConfig(num_layers=2, hidden_size=64, num_attention_heads=4, **moe)
        with pytest.raises(ValueError) as refusal:
            check_share_prefixes_model(config, [])
    assert str(refusal.value) == message
