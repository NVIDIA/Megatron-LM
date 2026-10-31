# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Real public-class default dispatch regression; no optimizer kernels executed."""

from collections import OrderedDict

import pytest

import megatron.core.optimizer.emerging_optimizers as muon


def bare_optimizer(cls):
    """Skip __init__ but keep what torch's step-profiling wrapper reads.

    torch wraps a class's ``step`` once a real instance of it has been constructed, which an
    earlier test in the same process may have done.
    """
    optimizer = object.__new__(cls)
    optimizer.expert_ns_batch_size = 1
    optimizer._optimizer_step_pre_hooks = OrderedDict()
    optimizer._optimizer_step_post_hooks = OrderedDict()
    return optimizer


@pytest.mark.skipif(not muon.HAVE_EMERGING_OPTIMIZERS, reason="requires emerging_optimizers")
def test_default_step_preserves_real_adaptive_mro(monkeypatch):
    calls = []
    adaptive_marker, native_marker = object(), object()

    def adaptive_step(self, closure=None):
        calls.append(("adaptive", self, closure))
        return adaptive_marker

    def native_step(self, closure=None):
        calls.append(("native", self, closure))
        return native_marker

    monkeypatch.setattr(muon.AdaptiveMuon, "step", adaptive_step)
    monkeypatch.setattr(muon.OrthogonalizedOptimizer, "step", native_step)
    adaptive = bare_optimizer(muon.TensorParallelAdaptiveMuon)
    closure = lambda: None
    # Public actual class retains its original AdaptiveMuon entry.
    assert adaptive.step(closure) is adaptive_marker
    # The new TPM method must cooperate with the SAME actual C3 MRO.
    assert muon.TensorParallelMuon.step(adaptive, closure) is adaptive_marker
    native = bare_optimizer(muon.TensorParallelMuon)
    assert native.step(closure) is native_marker
    assert [row[0] for row in calls] == ["adaptive", "adaptive", "native"]
    assert all(row[2] is closure for row in calls)
