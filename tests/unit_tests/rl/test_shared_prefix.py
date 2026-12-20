# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The reference does not use the packer's mapping to select a target."""

from types import SimpleNamespace

import pytest
import torch

from megatron.rl.shared_prefix import RolloutLayout, _validate_shared_layers, plan_rollouts


class _Partition:
    def __init__(self, rank, size):
        self._rank = rank
        self._size = size

    def size(self):
        return self._size

    def rank(self):
        return self._rank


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
            tokens, positions, layout, _Partition(rank, size), share=share
        )
        assert plan.shared_length == (3 if share else 0)
        contributions.append(edges.logprobs(source[local], _Partition(0, 1)))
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
        _, local, edges = plan_rollouts(tokens, tokens, layout, _Partition(rank, 4))
        logits = torch.randn(*local.shape, 8, requires_grad=True)
        result = edges.logprobs(logits, _Partition(0, 1))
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
        plan_rollouts(tokens, tokens, RolloutLayout(starts, lengths, mask), _Partition(0, 1))


@pytest.mark.parametrize("lengths", [(0, 0), (5, 0), (0, 5)])
def test_zero_length_rows_have_no_predictions(lengths):
    ids = torch.arange(5)[None]
    mask = torch.zeros_like(ids)
    if sum(lengths):
        mask[0, -1] = 1
    starts = (0, lengths[0])
    layout = RolloutLayout(starts, lengths, mask)
    _, _, edges = plan_rollouts(ids, ids, layout, _Partition(0, 1))
    assert edges.destinations.tolist() == (list(range(4)) if sum(lengths) else [])


def test_reject_other_sequence_mixers():
    from megatron.core.transformer.experimental_attention_variant.dsv4_layer_config import (
        CSALayerConfig,
    )

    csa = object.__new__(CSALayerConfig)
    _validate_shared_layers(SimpleNamespace(layer_config_list=[csa]))
    for layers in ([], [csa, object()], [object(), csa]):
        with pytest.raises(ValueError, match="DSv4-only"):
            _validate_shared_layers(SimpleNamespace(layer_config_list=layers))


def test_reject_overlap_before_data_dependent_compression():
    from megatron.rl.shared_prefix import shared_prefix_logprobs

    # Reject the combination even on ranks whose bins contain complete groups.
    ddp = SimpleNamespace(ddp_config=SimpleNamespace(overlap_grad_reduce=True), module=object())
    with pytest.raises(ValueError, match="overlap_grad_reduce"):
        shared_prefix_logprobs(ddp, None, None, None, None, None)
