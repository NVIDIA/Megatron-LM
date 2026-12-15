# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Adapted from NVIDIA-NeMo/nv-mistralai-megatron, revision e32d639c20, tests/unit_tests/fusions/test_owned_gradient_cast_full_head.py.
# Source: https://github.com/NVIDIA-NeMo/nv-mistralai-megatron/commit/e32d639c20
# License: BSD-3-Clause (repository LICENSE).

"""Use the exact Small MBS6 head shape to check values and removed allocation."""

import pytest
import torch

from megatron.core import parallel_state
from megatron.core.ops.loss.owned_gradient_cast import private_cast_statistics
from megatron.core.ops.loss.tiled_cross_entropy import triton_cross_entropy
from megatron.core.tensor_parallel.layers import LinearWithGradAccumulationAndAsyncCommunication
from tests.unit_tests.test_utilities import Utils


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_small_mbs6_full_head_gradients_and_peak(monkeypatch):
    if torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory < 120 * 2**30:
        pytest.skip("Full MBS6 vocabulary-head validation requires a GPU with at least 120 GiB")
    Utils.initialize_model_parallel(tensor_model_parallel_size=1)
    try:
        torch.manual_seed(382)
        source = torch.randn(8192, 6, 2048, device='cuda', dtype=torch.bfloat16)
        weights = torch.randn(262272, 2048, device='cuda', dtype=torch.bfloat16) * 0.02
        labels = torch.randint(262272, (8192, 6), device='cuda')
        scale = torch.rand(8192, 6, device='cuda')
        group = parallel_state.get_tensor_model_parallel_group()

        def evaluate(enabled):
            monkeypatch.setenv('MEGATRON_OWNED_LOGIT_GRAD_CAST', str(int(enabled)))
            x, w = source.clone().requires_grad_(), weights.clone().requires_grad_()
            torch.cuda.synchronize()
            baseline = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            logits = LinearWithGradAccumulationAndAsyncCommunication.apply(
                x, w, None, False, False, False, None, 0, group, 1, torch.float32
            )
            loss = triton_cross_entropy(logits, labels, group, inplace_backward=True)
            gradients = torch.autograd.grad((loss * scale).sum(), (x, w))
            torch.cuda.synchronize()
            return loss.detach(), gradients, torch.cuda.max_memory_allocated() - baseline

        expected_loss, expected, baseline_peak = evaluate(False)
        count = private_cast_statistics()['casts']
        loss, actual, candidate_peak = evaluate(True)
        assert torch.equal(loss, expected_loss)
        assert all(torch.equal(value, reference) for value, reference in zip(actual, expected))
        assert private_cast_statistics()['casts'] == count + 1, private_cast_statistics()
        assert private_cast_statistics()['pending_storages'] == 0
        assert baseline_peak - candidate_peak > 22 * 2**30, (baseline_peak, candidate_peak)
    finally:
        Utils.destroy_model_parallel()
