# Copyright (c) 2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Check Qwen4 local expert replay independently of the selected TE GEMM kernel."""

from types import SimpleNamespace

import pytest
import torch

from megatron.bridge.models.qwen.qwen4_exp.modeling.recompute_experts import (
    Qwen4ExpRecomputedExperts,
)
from megatron.core import tensor_parallel
from megatron.core.activation_policy.recompute.checkpointing import is_activation_recomputing

pytestmark = pytest.mark.unit


class _TwoExperts(Qwen4ExpRecomputedExperts):
    """Run the real grouped expert forward with a CPU stand-in for the fused GEMMs."""

    def __init__(self) -> None:
        torch.nn.Module.__init__(self)
        self.config = SimpleNamespace(fp8=None, fp4=None)
        self.tp_group = None
        self._with_fused_impl = True
        self.weight = torch.nn.Parameter(torch.tensor([2.0, 3.0]))
        self.replayed = False

    def _fused_forward(self, x, splits, probs, output_buffer=None, grad_input_buffer=None):
        self.replayed |= is_activation_recomputing()
        return x * self.weight.repeat_interleave(splits) * probs


@pytest.mark.parametrize("training,frozen_input", [(True, False), (False, False), (True, True)])
def test_local_expert_replay_preserves_gradients(monkeypatch, training, frozen_input):
    # Keep the real reentrant checkpoint on CPU without touching CUDA RNG state.
    monkeypatch.setattr(tensor_parallel.random, "_get_all_rng_states", lambda: ())
    monkeypatch.setattr(tensor_parallel.random, "_set_all_rng_states", lambda: None)
    experts = _TwoExperts().train(training)
    x = torch.tensor([1.0, 2.0, 4.0], requires_grad=not frozen_input)
    probs = torch.tensor([0.25, 0.5, 0.75], requires_grad=not frozen_input)

    output, bias = experts(x, torch.tensor([2, 1]), probs)
    assert bias is None
    torch.testing.assert_close(output, torch.tensor([0.5, 2.0, 9.0]))
    output.sum().backward()

    assert experts.replayed == (training and not frozen_input)
    torch.testing.assert_close(experts.weight.grad, torch.tensor([1.25, 3.0]))
    if not frozen_input:
        torch.testing.assert_close(x.grad, torch.tensor([0.5, 1.0, 2.25]))
        torch.testing.assert_close(probs.grad, torch.tensor([2.0, 4.0, 12.0]))


@pytest.mark.parametrize("buffer", ["output_buffer", "grad_input_buffer"])
def test_local_expert_replay_rejects_reused_buffers(buffer):
    experts = _TwoExperts()
    x = torch.ones(3, requires_grad=True)
    with pytest.raises(ValueError, match="zero-copy"):
        experts(x, torch.tensor([2, 1]), torch.ones(3), **{buffer: torch.empty_like(x)})
