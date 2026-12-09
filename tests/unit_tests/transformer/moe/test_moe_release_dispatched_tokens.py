# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""MoELayer.routed_experts_compute frees the tokens a dispatcher received once
dispatch_postprocess has copied them into the experts' input, before the experts run."""

from types import SimpleNamespace

import pytest
import torch

from megatron.core.transformer.moe.moe_layer import MoELayer

TOKENS, HIDDEN = 6, 4
# A permutation that repeats tokens, as a top-k routing does.
ORDER = torch.tensor([3, 0, 5, 3, 1, 4, 2, 0])


class _Dispatcher:
    """dispatch_postprocess permutes the received tokens, or returns them as they are, as the
    alltoall dispatcher does with one local expert."""

    def __init__(self, permute: bool):
        self.permute = permute

    def dispatch_postprocess(self, hidden_states, probs):
        if self.permute:
            return hidden_states.index_select(0, ORDER), None, probs.index_select(0, ORDER)
        return hidden_states, None, probs

    def get_expert_zero_copy_buffers(self):
        return None, None

    def combine_preprocess(self, expert_output):
        return expert_output


class _ScalingDispatcher(_Dispatcher):
    """dispatch_postprocess scales the received tokens by a learnable factor: the backward pass
    of the product reads them."""

    def __init__(self):
        super().__init__(permute=True)
        self.scale = torch.nn.Parameter(torch.tensor(1.5))

    def dispatch_postprocess(self, hidden_states, probs):
        tokens, tokens_per_expert, permuted_probs = super().dispatch_postprocess(
            hidden_states * self.scale, probs
        )
        return tokens, tokens_per_expert, permuted_probs


class _Experts(torch.nn.Module):
    """Scales its input; records how many elements the received tokens held when it ran."""

    def __init__(self, received: torch.Tensor):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.linspace(0.5, 2.0, HIDDEN))
        self.received = received
        self.received_numel = None

    def forward(self, tokens, tokens_per_expert, probs):
        self.received_numel = self.received.numel()
        return tokens * self.weight * probs.unsqueeze(-1), None


def _layer(permute: bool, received: torch.Tensor):
    return SimpleNamespace(
        config=SimpleNamespace(overlap_dispatch_backward_with_experts_wgrad=False),
        token_dispatcher=_Dispatcher(permute),
        experts=_Experts(received),
    )


def _inputs():
    generator = torch.Generator().manual_seed(0)
    source = torch.randn(TOKENS, HIDDEN, generator=generator, requires_grad=True)
    probs = torch.rand(TOKENS, generator=generator, requires_grad=True)
    return source, probs


def _reference(permute: bool):
    """Output and gradients of the same computation with no tensor released."""
    source, probs = _inputs()
    weight = torch.linspace(0.5, 2.0, HIDDEN).requires_grad_()
    order = ORDER if permute else torch.arange(TOKENS)
    output = source[order] * weight * probs[order].unsqueeze(-1)
    output.sum().backward()
    return output.detach(), source.grad, probs.grad, weight.grad


@pytest.mark.parametrize("permute", [True, False])
def test_received_tokens_freed_only_when_copied(permute):
    source, probs = _inputs()
    # The received tokens: a non-leaf tensor that owns its storage, as a dispatch returns them.
    received = source * 1.0
    layer = _layer(permute, received)

    output, _ = MoELayer.routed_experts_compute(layer, received, probs)

    if permute:
        assert layer.experts.received_numel == 1, "freed before the experts run"
    else:
        assert layer.experts.received_numel == TOKENS * HIDDEN, "the experts' input itself"
    output.sum().backward()
    ref_output, ref_source_grad, ref_probs_grad, ref_weight_grad = _reference(permute)
    torch.testing.assert_close(output, ref_output, rtol=0, atol=0)
    torch.testing.assert_close(source.grad, ref_source_grad, rtol=0, atol=0)
    torch.testing.assert_close(probs.grad, ref_probs_grad, rtol=0, atol=0)
    torch.testing.assert_close(layer.experts.weight.grad, ref_weight_grad, rtol=0, atol=0)


def test_received_tokens_kept_when_not_owned():
    source, probs = _inputs()
    # A view of a larger buffer: replacing its data would free nothing.
    buffer = torch.cat([source * 1.0, torch.zeros(2, HIDDEN)])
    received = buffer[:TOKENS]
    layer = _layer(True, received)

    output, _ = MoELayer.routed_experts_compute(layer, received, probs)

    assert layer.experts.received_numel == TOKENS * HIDDEN
    output.sum().backward()
    torch.testing.assert_close(source.grad, _reference(True)[1], rtol=0, atol=0)


def test_received_tokens_kept_when_leaf_requires_grad():
    source, probs = _inputs()
    # A leaf that requires grad, as a schedule node's detached input: autograd accumulates its
    # gradient into the tensor itself.
    received = source.detach().requires_grad_()
    layer = _layer(True, received)

    output, _ = MoELayer.routed_experts_compute(layer, received, probs)

    assert layer.experts.received_numel == TOKENS * HIDDEN
    output.sum().backward()
    torch.testing.assert_close(received.grad, _reference(True)[1], rtol=0, atol=0)


def test_received_tokens_freed_without_grad():
    # The first forward pass of a recomputed layer runs without grad.
    source, probs = _inputs()
    with torch.no_grad():
        received = source * 1.0
        layer = _layer(True, received)
        output, _ = MoELayer.routed_experts_compute(layer, received, probs)

    assert layer.experts.received_numel == 1
    torch.testing.assert_close(output, _reference(True)[0], rtol=0, atol=0)


def test_backward_that_reads_the_received_tokens_raises():
    # Without the version bump the product's backward pass would read the placeholder and give
    # the scale a wrong gradient without any error.
    source, probs = _inputs()
    received = source * 1.0
    layer = _layer(True, received)
    layer.token_dispatcher = _ScalingDispatcher()

    output, _ = MoELayer.routed_experts_compute(layer, received, probs)

    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        output.sum().backward()
