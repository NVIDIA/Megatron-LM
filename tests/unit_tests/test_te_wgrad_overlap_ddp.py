# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""TE Linear wgrads on a side stream (``te_wgrad_overlap``) in DDP training.

The side-stream wgrad accumulates into ``main_grad``, a view of DDP's gradient buffer, which with
MXFP8 parameters (``--reuse-grad-buf-for-mxfp8-param-ag``) is also the transport buffer of the
parameter all-gather, and whose buckets are reduced as their gradients become ready
(``--overlap-grad-reduce``). The Muon trajectories of the MXFP8 parameter-gather tests (LayerWise
optimizer, overlapped parameter gather and gradient reduce) must therefore be bit-identical with
the row-parallel TE projections (attention output and fc2) opted in and not, eagerly and
replayed from one CUDA graph over forward, backward and the gradient sync (the structure of
``--cuda-graph-impl full_iteration``). Run with ``torchrun --nproc_per_node 4``.
"""

import gc
import importlib

import pytest
import torch

from megatron.core.extensions import te_wgrad_overlap
from megatron.core.extensions.transformer_engine import TERowParallelLinear
from megatron.core.utils import is_te_min_version
from tests.unit_tests import test_muon_fp8_param_gather as muon_tests
from tests.unit_tests.a2a_overlap.utils import deterministic_mode
from tests.unit_tests.test_fp8_param_gather_policy import require_fp8_recipe

# The module, not its test class: a Test* name in this namespace would be collected again here.
_assert_same_trajectory = muon_tests._assert_same_trajectory
_trajectory_run = muon_tests._trajectory_run

pytestmark = pytest.mark.launch_on_gb200


def _trajectory(harness, overlap, graphed):
    """One Muon trajectory; ``overlap`` opts in every TERowParallelLinear of the model."""
    mp = pytest.MonkeyPatch()
    linear_module = importlib.import_module(te_wgrad_overlap._TE_LINEAR_MODULE)
    # Records TE's function, so that undo() removes the wrapper enable() installs.
    mp.setattr(linear_module, "general_gemm", linear_module.general_gemm)
    side_calls = []
    general_gemm = linear_module.general_gemm

    def spy(A, B, *args, **kwargs):
        side = te_wgrad_overlap._SIDE_STREAMS.get(torch.cuda.current_device())
        if side is not None and torch.cuda.current_stream() == side:
            side_calls.append(kwargs.get("layout"))
        return general_gemm(A, B, *args, **kwargs)

    mp.setattr(linear_module, "general_gemm", spy)
    try:
        _, model, optimizer = harness._build(True, "mxfp8", True, 0, 1)
        opted_in = 0
        if overlap:
            for module in model[0].modules():
                if isinstance(module, TERowParallelLinear):
                    assert te_wgrad_overlap.enable(module)
                    opted_in += 1
            assert opted_in > 0
        result = _trajectory_run(harness, model, optimizer, graphed)
        del model, optimizer
    finally:
        mp.undo()
        gc.collect()
        torch.cuda.empty_cache()
    assert te_wgrad_overlap._current_scope() is None
    if overlap:
        assert side_calls and set(side_calls) == {"NT"}
    else:
        assert not side_calls
    return result


@pytest.mark.skipif(not muon_tests.fp8_available, reason=muon_tests.reason_for_no_fp8)
@pytest.mark.skipif(not is_te_min_version("2.3.0.dev0"), reason="TE 2.3.0.dev0 is required")
class TestWgradOverlapInDDPTraining:
    def setup_method(self, method):
        self.harness = muon_tests.TestMuonFP8ParamGather()
        self.harness.setup_method(method)
        # The compact LayerWise layout, as --no-use-layer-wise-param-layout selects.
        self.harness.use_param_layout = False

    def teardown_method(self, method):
        self.harness.teardown_method(method)

    def _require_world(self):
        if torch.distributed.get_world_size() < 2:
            pytest.skip("parameter all-gathers need data-parallel size >= 2")
        require_fp8_recipe("mxfp8")

    def test_eager_bitwise(self):
        self._require_world()
        with deterministic_mode():
            off = _trajectory(self.harness, overlap=False, graphed=False)
            on = _trajectory(self.harness, overlap=True, graphed=False)
        _assert_same_trajectory(on, off, "wgrad overlap")

    def test_cuda_graph_bitwise(self):
        """Steps from the capture step on replay one graph of forward, backward and the
        gradient sync; the optimizer step runs eagerly in between."""
        self._require_world()
        create_args = self.harness._create_args

        def create_args_without_host_checks(*args, **kwargs):
            # The NaN check of the gradient buckets syncs with the host, which a capture rejects.
            run_args = create_args(*args, **kwargs)
            run_args.check_for_nan_in_loss_and_grad = False
            return run_args

        self.harness._create_args = create_args_without_host_checks
        with deterministic_mode():
            eager = _trajectory(self.harness, overlap=False, graphed=False)
            off = _trajectory(self.harness, overlap=False, graphed=True)
            on = _trajectory(self.harness, overlap=True, graphed=True)
        _assert_same_trajectory(on, off, "graphed wgrad overlap")
        _assert_same_trajectory(off, eager, "graphed vs eager")
