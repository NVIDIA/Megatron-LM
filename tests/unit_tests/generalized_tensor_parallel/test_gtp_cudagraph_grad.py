# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Regression test for the GTP + CUDA-graph capture-step grad-norm bug.

Bug: create_cudagraphs() runs after finalize_model_grads, so main_grad already holds the finalized
(reduced + per-token-scaled) grads. create_fwd_graph then runs an eager warmup backward (graph
capture only records ops, it doesn't run them), and that eager backward executes GTP's wgrad
main_grad.add_ -- including the add of a reduce-scatter still in flight from another module,
which the capture's first reduce-scatter finalizes -- clobbering the finalized grads and spiking
the step's grad norm.

Fix: create_fwd_graph snapshots the grads its warmup touches via ``_backup_grads_before_capture``
and restores them after. This test exercises that helper pair directly: the module's own params
and every weight with an in-flight reduce-scatter must survive a simulated warmup clobber.
"""

from collections import defaultdict

import pytest
import torch

from megatron.core.tensor_parallel.gtp_api import HAVE_GTP
from megatron.core.transformer.cuda_graphs import (
    _backup_grads_before_capture,
    _restore_grads_after_capture,
)

if not HAVE_GTP:
    pytest.skip("GTP requires TE with hook registry", allow_module_level=True)

import megatron.core.tensor_parallel.generalized_tensor_parallelism as gtp  # noqa: E402


def _gtp_param(value: float, numel: int = 8) -> torch.nn.Parameter:
    """A param with a finalized (reduced + scaled) main_grad, flagged as a GTP weight."""
    p = torch.nn.Parameter(torch.zeros(numel, device="cuda"))
    p.is_gtp_weight_remat = True
    p.main_grad = torch.full((numel,), value, device="cuda")
    p._weights = [p]
    return p


@pytest.fixture
def inflight(monkeypatch):
    """The chains' queues of in-flight reduce-scatters, emptied for the test."""
    queues = defaultdict(list)
    monkeypatch.setattr(gtp, "_INFLIGHT_WGRAD_RS", queues)
    monkeypatch.setattr(gtp, "_INFLIGHT_WGRAD_RS_AT_FENCE", [])
    return queues


class _Mod(torch.nn.Module):
    def __init__(self, weight: torch.nn.Parameter):
        super().__init__()
        self.weight = weight


class _StubRunner:
    """The ``base_module`` and ``gtp_remat`` attrs that ``_backup_grads_before_capture`` reads."""

    def __init__(self, base_module: torch.nn.Module, gtp_remat: bool = True):
        self.base_module = base_module
        self.gtp_remat = gtp_remat


class TestGTPCaptureGradSnapshot:
    def test_preserves_own_and_inflight_reduce_scatter_grads(self, inflight):
        """Snapshot/restore must keep both the module's own grad and the grad of a weight whose
        reduce-scatter is in flight (in another module) intact across a capture that clobbers
        them."""
        own = _gtp_param(0.0125)
        cross = _gtp_param(0.02)  # lives in a different module/graph
        inflight["chain"].append(cross)
        runner = _StubRunner(_Mod(own))

        backup = _backup_grads_before_capture(runner)
        own.main_grad.add_(410.0)  # simulate the capture-time main_grad.add_ clobber
        cross.main_grad.add_(99.0)
        _restore_grads_after_capture(backup)

        torch.testing.assert_close(own.main_grad, torch.full((8,), 0.0125, device="cuda"))
        torch.testing.assert_close(cross.main_grad, torch.full((8,), 0.02, device="cuda"))

    def test_inflight_routed_expert_shards(self, inflight):
        """A routed-expert reduce-scatter is queued by its leader; every shard is protected."""
        own = _gtp_param(0.0125)
        shard0, shard1 = _gtp_param(0.03), _gtp_param(0.04)
        routed = torch.nn.Parameter(torch.zeros(8, device="cuda"))  # leader wrapper (no own grad)
        routed._weights = [shard0, shard1]
        inflight["experts"].append(routed)
        runner = _StubRunner(_Mod(own))

        backup = _backup_grads_before_capture(runner)
        shard0.main_grad.add_(50.0)
        shard1.main_grad.add_(60.0)
        _restore_grads_after_capture(backup)

        torch.testing.assert_close(shard0.main_grad, torch.full((8,), 0.03, device="cuda"))
        torch.testing.assert_close(shard1.main_grad, torch.full((8,), 0.04, device="cuda"))

    def test_non_gtp_backs_up_own_params_only(self, inflight):
        """Non-GTP runner: own params are snapshotted, but in-flight GTP reduce-scatters are
        skipped (the bwd capture doesn't touch main_grad on the non-GTP path)."""
        own = _gtp_param(0.0125)
        cross = _gtp_param(0.02)
        inflight["chain"].append(cross)
        backup = _backup_grads_before_capture(_StubRunner(_Mod(own), gtp_remat=False))
        assert id(own) in backup
        assert id(cross) not in backup
