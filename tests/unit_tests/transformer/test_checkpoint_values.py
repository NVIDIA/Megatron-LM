# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Replay state must belong to one checkpoint, even with outstanding microbatches."""

from types import SimpleNamespace

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from megatron.core.activation_policy.recompute import recompute


@pytest.fixture
def make_block(monkeypatch):
    """Use PyTorch's reentrant checkpoint to exercise replay without a TP group."""

    def cpu_checkpoint(function, config, group, *args, **kwargs):
        return checkpoint(function, *args, use_reentrant=True)

    monkeypatch.setattr(recompute, "precision_aware_checkpoint", cpu_checkpoint)

    def build(method, *layers, count=1):
        config = SimpleNamespace(
            fp8=False,
            fp4=False,
            enable_mhc_connections=False,
            distribute_saved_activations=False,
            recompute_method=method,
            recompute_num_layers=count,
        )
        return SimpleNamespace(
            config=config,
            layers=layers,
            num_layers_per_pipeline_rank=len(layers),
            pg_collection=SimpleNamespace(tp=None),
        )

    return build


@pytest.mark.parametrize("method", ["block", "uniform"])
def test_checkpoint_values_follow_their_microbatch(make_block, method: str) -> None:
    """Replay an older microbatch after a newer one has run on the same layer."""

    class ScaleLayer:
        accepts_checkpoint_values = True

        def __call__(self, x, *, checkpoint_values, **kwargs):
            if not torch.is_grad_enabled():
                assert not checkpoint_values
                checkpoint_values["scale"] = x.detach().clone()
            return x * checkpoint_values["scale"]

    block = make_block(method, ScaleLayer())
    inputs = [torch.tensor([v], requires_grad=True) for v in (2.0, 3.0)]
    outputs = [recompute.checkpointed_forward(block, x) for x in inputs]
    for output in reversed(outputs):
        output.backward()
    for x, output in zip(inputs, outputs):
        torch.testing.assert_close(output, x.square())
        torch.testing.assert_close(x.grad, x.detach())


@pytest.mark.parametrize("method, count", [("uniform", 2), ("block", 0)])
def test_no_cache_for_grouped_or_uncheckpointed_layers(make_block, method: str, count: int) -> None:
    """Only a singleton checkpoint can assign values to an unambiguous replay."""

    class Layer:
        accepts_checkpoint_values = True

        def __call__(self, x, **kwargs):
            assert "checkpoint_values" not in kwargs
            return x + 1

    block = make_block(method, Layer(), Layer(), count=count)
    x = torch.zeros(1, requires_grad=True)
    out = recompute.checkpointed_forward(block, x)
    assert isinstance(out, torch.Tensor)
    out.backward()
    assert out.item() == 2
    assert x.grad.item() == 1
