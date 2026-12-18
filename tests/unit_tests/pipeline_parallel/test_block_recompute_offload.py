# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Check pipelined offload group ownership with a real reentrant checkpoint."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import torch

from megatron.core.activation_policy.offload import fine_grained_activation_offload as offload
from megatron.core.activation_policy.recompute import checkpointing
from megatron.core.activation_policy.recompute.recompute import checkpointed_forward
from megatron.core.extensions import transformer_engine as te


def test_block_recompute_keeps_offload_groups_on_the_forward_chunk(monkeypatch):
    """Simulate PP2 stage zero (F0, F1, B0, B1), including the post-warmup iteration."""
    # Only the CUDA resources are simulated. Run the real group callbacks and backward.
    for attr in ("Stream", "Event", "current_stream"):
        monkeypatch.setattr(torch.cuda, attr, Mock())
    # A CUDA-enabled process would otherwise pass the mock stream to the CUDA runtime.
    monkeypatch.setattr(torch.cuda, "stream", nullcontext)
    rng = SimpleNamespace(
        _get_all_rng_states=lambda: (), _fork_rng=nullcontext, _set_all_rng_states=lambda: None
    )
    monkeypatch.setattr(checkpointing, "_tp_random", lambda: rng)
    monkeypatch.setattr(te, "cpu_offload", SimpleNamespace(CPUOffloadEnabled=False), raising=False)
    monkeypatch.setattr(offload, "print_offload_summary_table", Mock())
    monkeypatch.setattr(offload.PipelineOffloadManager, "OFFLOAD_MGR", None)
    manager = offload.PipelineOffloadManager.get_instance()
    interface = offload.FineGrainedActivationOffloadingInterface

    class Layer(torch.nn.Module):
        def __init__(self, name):
            super().__init__()
            self.name = name
            self.calls = []

        def forward(self, x, **kwargs):
            self.calls.append(torch.is_grad_enabled())
            scope = interface(True, x, self.name)
            with scope as x:
                y = x.square()
            return scope.group_offload(y)

    block = SimpleNamespace(
        layers=[Layer("recomputed"), Layer("offloaded")],
        num_layers_per_pipeline_rank=2,
        pg_collection=SimpleNamespace(tp=None),
        config=SimpleNamespace(
            recompute_method="block",
            recompute_num_layers=1,
            enable_mhc_connections=False,
            distribute_saved_activations=False,
            fine_grained_activation_offloading=True,
            fp8=None,
            fp4=None,
        ),
    )
    for _ in range(2):
        pending = []
        for value in (2.0, 3.0):
            interface.init_chunk_handler(0, None, None, 1, 0, 1.0)
            x = torch.tensor([value], requires_grad=True)
            y = checkpointed_forward(block, x, None, None, None, None, None, None, False)
            pending.append((x, y))
        for x, y in pending:
            y.sum().backward()
            torch.testing.assert_close(x.grad, 4 * x.detach().pow(3))
        assert [[g._name for g in c.offload_groups] for c in manager._cached_chunks_forward] == [
            ["offloaded"],
            ["offloaded"],
        ]
        interface.reset()
    assert block.layers[0].calls == [False, False, True, True] * 2
    assert block.layers[1].calls == [True] * 4
