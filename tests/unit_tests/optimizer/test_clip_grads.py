# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import torch

from megatron.core import parallel_state
from megatron.core.optimizer.clip_grads import _count_zeros_in_grads, count_zeros_fp32
from megatron.core.optimizer.optimizer_config import OptimizerConfig
from tests.unit_tests.test_utilities import Utils


def test_grad_norm_skip_threshold_config():
    """Test that grad_norm_skip_threshold config has correct default."""
    config = OptimizerConfig()
    assert config.grad_norm_skip_threshold == float('inf')


class TestCountZerosFp32GtpPadding:
    """count_zeros_fp32 must exclude GTP alignment-padding rows: they are structural zeros
    (never written by the wgrad GEMM, see generalized_tensor_parallelism), not real zero
    gradients, so counting them inflates GTP's num_zeros relative to 3D. The distributed
    optimizer stamps the per-shard pad-element count onto `.gtp_pad_zeros`
    (tensor_parallel.gtp_local_pad_zero_count) for count_zeros_fp32 to subtract."""

    def setup_method(self):
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=1, pipeline_model_parallel_size=1
        )

    def teardown_method(self):
        Utils.destroy_model_parallel()

    def _make_param(self, grad, gtp_pad_zeros=0):
        param = torch.nn.Parameter(torch.zeros_like(grad))
        param.grad = grad
        if gtp_pad_zeros:
            param.gtp_pad_zeros = gtp_pad_zeros
        return param

    def test_padding_elements_excluded_from_zero_count(self):
        grad = torch.zeros(8, 4, device='cuda')
        grad[0, 0] = 1.0
        # Last 3 rows (12 elements) are structural GTP padding, not real zero gradient.
        param = self._make_param(grad, gtp_pad_zeros=12)

        num_zeros = count_zeros_fp32(
            [param], grad_stats_parallel_group=parallel_state.get_model_parallel_group()
        )

        assert num_zeros == grad.numel() - 1 - 12

    def test_no_gtp_pad_zeros_attribute_counts_all_zeros(self):
        """Non-GTP params (no .gtp_pad_zeros stamped) are unaffected by the correction."""
        grad = torch.zeros(8, 4, device='cuda')
        grad[0, 0] = 1.0
        param = self._make_param(grad)

        num_zeros = count_zeros_fp32(
            [param], grad_stats_parallel_group=parallel_state.get_model_parallel_group()
        )

        assert num_zeros == grad.numel() - 1

    def test_handles_negative_zero_nan_and_non_contiguous_grads(self):
        base = torch.tensor(
            [[0.0, -0.0, float("nan"), float("inf")], [1.0, 0.0, -1.0, float("-inf")]],
            device="cuda",
            dtype=torch.float32,
        )
        # Non-contiguous transposed view + contiguous bf16 slice.
        p_nc = torch.nn.Parameter(torch.zeros_like(base.t()))
        p_nc.grad = base.t()
        bf16_grad = torch.tensor([0.0, -0.0, 2.0, 0.0], device="cuda", dtype=torch.bfloat16)
        p_bf16 = torch.nn.Parameter(torch.zeros_like(bf16_grad))
        p_bf16.grad = bf16_grad

        num_zeros = count_zeros_fp32(
            [p_nc, p_bf16], grad_stats_parallel_group=parallel_state.get_model_parallel_group()
        )
        # base has 3 zeros (0.0, -0.0, 0.0); bf16_grad has 3 zeros (0.0, -0.0, 0.0).
        assert num_zeros == 6

    def test_coalesced_contiguous_storage_views(self):
        backing = torch.zeros(128, device="cuda", dtype=torch.float32)
        backing[[0, 17, 64, 99, 127]] = 1.0
        views = (backing[:40], backing[40:100], backing[100:128])
        params = [self._make_param(v) for v in views]

        num_zeros = count_zeros_fp32(
            params, grad_stats_parallel_group=parallel_state.get_model_parallel_group()
        )
        assert num_zeros == 128 - 5

    def test_batched_disjoint_tensors_under_cuda_graph_capture(self):
        """Disjoint FP32/BF16 grads count accurately under CUDA graph capture and replay."""
        params = []
        expected = 0
        for idx in range(70):
            dtype = torch.float32 if idx % 3 != 0 else torch.bfloat16
            size = 513 + (idx % 7) * 1024
            g = torch.ones(size, device="cuda", dtype=dtype)
            g[:: (idx % 5) + 2] = 0.0
            if idx % 4 == 0:
                g[0] = -0.0
            p = torch.nn.Parameter(torch.empty_like(g))
            p.grad = g
            params.append(p)
            expected += g.numel() - torch.count_nonzero(g).item()

        group = parallel_state.get_model_parallel_group()
        eager = count_zeros_fp32(params, grad_stats_parallel_group=group)
        assert eager == expected

        grads = [p.grad for p in params]
        captured = torch.zeros(1, dtype=torch.int64, device="cuda")
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured.zero_()
            _count_zeros_in_grads(grads, captured)
        graph.replay()
        assert captured.item() == expected

        params[0].grad.fill_(1.0)
        expected_after = sum(p.grad.numel() - torch.count_nonzero(p.grad).item() for p in params)
        assert expected_after != expected
        graph.replay()
        assert captured.item() == expected_after

    def test_count_zeros_dispatches_by_dtype_when_te_impl_present(self, monkeypatch):
        """When a TE multi_tensor_count_zeros impl is present, contiguous CUDA fp32/bf16/fp16
        grads are grouped by dtype and dispatched via multi_tensor_applier while non-contiguous
        or unsupported-dtype grads fall back cleanly."""
        from megatron.core.optimizer import clip_grads as clip_grads_mod

        seen_groups = []

        def fake_te_count_zeros(chunk_size, noop_flag, tensor_lists):
            group = tensor_lists[0]
            assert len({t.dtype for t in group}) == 1
            assert all(t.is_cuda and t.is_contiguous() for t in group)
            seen_groups.append((group[0].dtype, len(group)))
            out = torch.zeros(1, dtype=torch.int64, device=noop_flag.device)
            for t in group:
                out += torch.sum(t == 0)
            return out

        monkeypatch.setattr(clip_grads_mod, "multi_tensor_count_zeros_impl", fake_te_count_zeros)
        monkeypatch.setattr(torch.distributed, "all_reduce", lambda tensor, **_: None)

        g_fp32 = torch.tensor([0.0, -0.0, 1.0, 0.0], device="cuda", dtype=torch.float32)
        g_bf16 = torch.tensor([0.0, 2.0, -0.0], device="cuda", dtype=torch.bfloat16)
        g_nc = torch.tensor([[0.0, 1.0], [2.0, 0.0]], device="cuda", dtype=torch.float32).t()
        g_fp64 = torch.tensor([0.0, 1.0], device="cuda", dtype=torch.float64)
        params = []
        for g in (g_fp32, g_bf16, g_nc, g_fp64):
            p = torch.nn.Parameter(torch.empty_like(g))
            p.grad = g
            params.append(p)

        got = count_zeros_fp32(
            params, grad_stats_parallel_group=parallel_state.get_model_parallel_group()
        )
        assert got == 8
        assert set(seen_groups) == {(torch.float32, 1), (torch.bfloat16, 1)}
