# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""ChainedOptimizer.step is grad preparation followed by the clip and update."""

import pytest
import torch

from megatron.core.optimizer.optimizer import ChainedOptimizer
from tests.unit_tests.optimizer.test_num_zeros_in_grads import _model_and_optimizer
from tests.unit_tests.test_utilities import Utils


class TestPreparedGradsStep:
    def setup_method(self, method):
        Utils.initialize_model_parallel()

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    def _run(self, split: bool, clip_grad: float):
        torch.manual_seed(0)
        model, optimizer = _model_and_optimizer(
            fp32_param=True, bucket_size=2000, clip_grad=clip_grad
        )
        results = []
        for step in range(3):
            torch.manual_seed(step + 1)
            model.zero_grad_buffer()
            optimizer.zero_grad()
            x = torch.randn(8, 64, dtype=torch.bfloat16, device="cuda")
            model(x).float().sum().backward()
            model.finish_grad_sync()
            if split:
                found_inf_flag, grad_norm = optimizer.prepare_grads_for_step()
                assert not found_inf_flag
                result = optimizer.step_with_prepared_grads(found_inf_flag, grad_norm)
            else:
                result = optimizer.step()
            results.append(tuple(float(r) for r in result))
        return results, [p.detach().float().clone() for p in model.parameters()]

    @pytest.mark.parametrize("clip_grad", [0.0, 1e-3])
    def test_split_step_matches_step(self, clip_grad):
        ref_results, ref_params = self._run(split=False, clip_grad=clip_grad)
        results, params = self._run(split=True, clip_grad=clip_grad)
        assert results == ref_results
        for p, r in zip(params, ref_params):
            assert torch.equal(p, r)


def test_prepared_grads_with_found_inf_skip_the_update(monkeypatch):
    chunk = torch.nn.Module()
    chunk.pending_grad_scaling = torch.tensor(0.5)
    optimizer = ChainedOptimizer.__new__(ChainedOptimizer)
    optimizer.chained_optimizers = []
    optimizer.model_chunks = [chunk]
    monkeypatch.setattr(optimizer, "prepare_grads", lambda: True)

    assert optimizer.prepare_grads_for_step() == (True, None)
    assert optimizer.step_with_prepared_grads(True, None) == (False, None, None)
    assert chunk.pending_grad_scaling is None
