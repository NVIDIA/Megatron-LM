# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The reference does not use the packer's mapping to select a target."""

from types import SimpleNamespace

import pytest
import torch

from megatron.rl.qwen3_prefix import attention_params, plan_rollouts
from megatron.rl.sequence_packing_utils import RolloutLayout


def _group(rank=0, size=1):
    return SimpleNamespace(rank=lambda: rank, size=lambda: size)


@pytest.mark.parametrize("size", [1, 2, 4])
@pytest.mark.parametrize("share", [False, True])
def test_packed_scores_and_adjoint(size, share):
    tokens = torch.tensor([[1, 2, 3, 4, 5, 0, 0, 1, 2, 3, 6, 0]])
    positions = torch.tensor([[0, 1, 2, 3, 4, 0, 0, 0, 1, 2, 3, 0]])
    generated = torch.tensor([[0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 1, 0]])
    layout = RolloutLayout((0, 7), (5, 4), generated)
    source = torch.randn(7, 7, generator=torch.Generator().manual_seed(52), requires_grad=True)
    reference = source.detach().clone().requires_grad_()
    contributions = []
    for rank in range(size):
        plan, local, edges = plan_rollouts(
            tokens, positions, layout, _group(rank, size), share=share
        )
        assert plan.shared_length == (3 if share else 0)
        contributions.append(edges.logprobs(source[local], _group()))
    actual = sum(contributions)
    expected = torch.zeros_like(actual)
    for start, stop in ((0, 5), (7, 11)):
        inputs = tokens[0, start : stop - 1]
        labels = tokens[0, start + 1 : stop]
        expected[0, start : stop - 1] = (
            reference[inputs].log_softmax(-1).gather(1, labels[:, None])[:, 0]
        )
    torch.testing.assert_close(actual, expected)
    # The shared row must contribute to both labels, with different advantages.
    weights = torch.linspace(-2, 1, steps=actual.numel()) * generated[:, 1:]
    (actual * weights).sum().backward()
    (expected * weights).sum().backward()
    torch.testing.assert_close(source.grad, reference.grad)


def test_empty_bin_stays_connected():
    tokens = torch.zeros(1, 16, dtype=torch.long)
    layout = RolloutLayout((), (), torch.zeros_like(tokens))
    for rank in range(4):
        _, local, edges = plan_rollouts(tokens, tokens, layout, _group(rank, 4))
        logits = torch.randn(*local.shape, 8, requires_grad=True)
        result = edges.logprobs(logits, _group())
        assert result.shape == (1, 15) and not result.any()
        result.sum().backward()
        assert logits.grad is not None and not logits.grad.any()


@pytest.mark.parametrize(
    "starts, lengths, invalid",
    [((0, 3), (4, 2), 5), ((0,), (3,), 3), ((0,), (6,), 0), ((0,), (7,), 1)],
)
def test_reject_malformed_bin(starts, lengths, invalid):
    tokens = torch.arange(6)[None]
    mask = torch.zeros_like(tokens)
    mask[0, invalid] = 1
    with pytest.raises(ValueError):
        plan_rollouts(tokens, tokens, RolloutLayout(starts, lengths, mask), _group())


@pytest.mark.parametrize("lengths", [(0, 0), (5, 0), (0, 5)])
def test_zero_length_rows_have_no_predictions(lengths):
    ids = torch.arange(5)[None]
    mask = torch.zeros_like(ids)
    if sum(lengths):
        mask[0, -1] = 1
    starts = (0, lengths[0])
    layout = RolloutLayout(starts, lengths, mask)
    _, _, edges = plan_rollouts(ids, ids, layout, _group())
    assert edges.destinations.tolist() == (list(range(4)) if sum(lengths) else [])


def test_grouped_attention_matches_separate_replies():
    # The last two runs form one SDPA batch. Neither may see a sibling.
    ids = torch.tensor([[0, 1, 2, 3, 4, 0, 1, 2, 5, 6, 0, 1, 2, 7, 8]])
    positions = torch.arange(5).repeat(3)[None]
    layout = RolloutLayout((0, 5, 10), (5, 5, 5), positions >= 3)
    plan, _, _ = plan_rollouts(ids, positions, layout, _group())
    params = attention_params(plan, _group(), ids.device)
    generator = torch.Generator().manual_seed(17)
    q, k, v = [torch.randn(9, n, 8, generator=generator, requires_grad=True) for n in (4, 2, 2)]
    rows = ids.view(3, 5)
    actual = params.attend(q, k, v)[rows]
    # Explicit GQA, ordinary square causal attention and independent label weights.
    keys, values = [x[rows].repeat_interleave(2, dim=2) for x in (k, v)]
    scores = torch.einsum("bqhd,bkhd->bhqk", q[rows], keys) / 8**0.5
    scores = scores.masked_fill(torch.ones(5, 5, dtype=torch.bool).triu(1), -torch.inf)
    expected = torch.einsum("bhqk,bkhd->bqhd", scores.softmax(-1), values)
    torch.testing.assert_close(actual, expected)
    weights = torch.randn(expected.shape, generator=generator)
    gradients = [torch.autograd.grad(out, (q, k, v), weights) for out in (actual, expected)]
    torch.testing.assert_close(*gradients)
    assert not torch.autograd.grad(params.attend(q, k, v)[-1].sum(), v)[0][3:7].any()


def test_reuse_requires_the_same_rope_positions():
    ids = torch.tensor([[1, 2, 3, 1, 2, 4, 1, 2, 5]])
    positions = torch.tensor([[0, 1, 2, 0, 2, 3, 0, 1, 2]])
    layout = RolloutLayout((0, 3, 6), (3, 3, 3), ids >= 3)
    plan, _, _ = plan_rollouts(ids, positions, layout, _group())
    assert plan.logical_to_physical.tolist() == [0, 1, 2, 0, 3, 4, 0, 1, 5]


def test_rank_receives_each_remote_ancestor_once():
    # Two ranks own the four prompt rows. The other two own two replies each.
    ids = torch.tensor([[1, 2, 3, 4, i] for i in range(5, 9)]).reshape(1, -1)
    positions = torch.arange(5).repeat(4)[None]
    layout = RolloutLayout((0, 5, 10, 15), (5,) * 4, positions == 4)
    plan, _, _ = plan_rollouts(ids, positions, layout, _group(0, 4))
    ranks = [attention_params(plan, _group(i, 4), ids.device) for i in range(4)]
    for i, params in enumerate(ranks):
        assert params.sends == [peer.receives[i] for peer in ranks]
    assert ranks[3].receives == [2, 2, 0, 0]
    assert ranks[3].path_indices.tolist() == [2, 3, 4, 5, 0, 2, 3, 4, 5, 1]
