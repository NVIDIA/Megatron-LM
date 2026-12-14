# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Unit tests for the TRT-LLM routed MoE path (BF16 and MXFP8 experts) and the EP token-sum
consensus."""

import pytest
import torch

from megatron.core.inference.batch_dimensions_utils import InferenceBatchDimensions
from megatron.core.inference.moe import trtllm_bf16


def _reference(hidden, routing, probs, fc1, fc2, local_offset, clamp=None):
    """fp32 squared-ReLU MoE over the local experts; non-local / -1 ids contribute nothing."""
    out = torch.zeros(hidden.shape[0], fc2.shape[1], device=hidden.device)
    for e in range(fc1.shape[0]):
        tok, slot = (routing == e + local_offset).nonzero(as_tuple=True)
        if tok.numel():
            h = torch.relu(hidden[tok].float() @ fc1[e].float().t())
            if clamp is not None:
                h = clamp * torch.tanh(h / clamp)
            h = h.square()
            y = h.bfloat16().float() @ fc2[e].float().t()
            out.index_add_(0, tok, y * probs[tok, slot][:, None])
    return out


@pytest.mark.internal
@pytest.mark.skipif(
    not trtllm_bf16.HAVE_FLASHINFER_TRTLLM_BF16, reason="needs FlashInfer trtllm_bf16_routed_moe"
)
class TestTrtllmBf16RoutedMoe:

    # Ultra-like expert shape (scaled down) and a non-128 intermediate to exercise padding.
    @pytest.mark.parametrize("hidden,inter", [(1024, 1280), (512, 320)])
    @pytest.mark.parametrize("out_dtype", [torch.bfloat16, torch.float32])
    @pytest.mark.parametrize("valid,rows", [(1, 8), (37, 64), (64, 64)])
    def test_bounded_rows_match_reference(self, hidden, inter, out_dtype, valid, rows):
        from flashinfer.fused_moe.core import ActivationType

        torch.manual_seed(valid)
        num_experts, local, offset, topk, buffer_rows = 64, 8, 16, 6, 256
        if inter == 320 and valid == rows:
            num_experts, local, offset, topk = 7, 7, 0, 7
        fc1 = (torch.randn(local, inter, hidden, device="cuda") * hidden**-0.5).bfloat16()
        fc2 = (torch.randn(local, hidden, inter, device="cuda") * inter**-0.5).bfloat16()
        w1, w2, padded = trtllm_bf16.build_trtllm_weights(fc1, fc2, gated=False)

        # Worst-case buffers holding stale garbage, as after an earlier larger step.
        h = (torch.randn(buffer_rows, hidden, device="cuda") * 0.5).bfloat16()
        r = torch.randint(0, num_experts, (buffer_rows, topk), device="cuda")
        p = torch.rand(buffer_rows, topk, device="cuda")
        r[:valid] = torch.rand(valid, num_experts, device="cuda").topk(topk, dim=1).indices
        p[:valid] = p[:valid] / p[:valid].sum(1, keepdim=True)
        # Rows in [valid, rows) keep stale expert ids; pack_routing's real-token-count mask
        # routes them to -1 (on the server this happens per rank, before the dispatch).
        out = torch.full((buffer_rows, hidden), 7.0, device="cuda", dtype=out_dtype)
        valid_t = torch.tensor([valid], dtype=torch.int32, device="cuda")

        # Exercise both BF16 activations in the existing shape matrix.
        clamp = 0.25 if inter == 320 else None
        activation = ActivationType.ClampedRelu2 if clamp is not None else ActivationType.Relu2
        limit = torch.full((local,), clamp, device="cuda") if clamp is not None else None
        with torch.inference_mode():
            packed = trtllm_bf16.pack_routing(r, p, valid_t)
            trtllm_bf16.trtllm_routed_moe_forward(
                h, packed, w1, w2,
                num_experts=num_experts, local_expert_offset=offset, intermediate_size=padded,
                activation_type=activation.value, clamp_limit=limit, rows=rows, out=out, valid_tokens=valid_t,
            )
            finalized = trtllm_bf16.trtllm_routed_moe_forward(
                h, packed, w1, w2,
                num_experts=num_experts, local_expert_offset=offset, intermediate_size=padded,
                activation_type=activation.value, clamp_limit=limit, rows=rows,
            )
        torch.cuda.synchronize()
        ref = _reference(h[:valid], r[:valid], p[:valid], fc1, fc2, offset, clamp)
        scale = ref.norm().clamp_min(1e-6)
        assert (out[:valid].float() - ref).norm() / scale < 2e-2
        assert (finalized[:valid].float() - ref).norm() / scale < 2e-2
        # Rows past the valid prefix are never written.
        assert torch.all(out[valid:] == 7.0)

    def test_bf16_rollout_refit_replays(self):
        from flashinfer.fused_moe.core import ActivationType

        from megatron.core.resharding import execute_reshard_plan
        from megatron.core.resharding.utils import ReshardPlan, TransferOp
        from tests.unit_tests.resharding.test_execution import MockCopyService

        device = "cuda"
        experts, hidden, inter = 8, 512, 320
        src, dst = torch.nn.Module(), torch.nn.Module()
        for name, shape in (("fc1", (inter, hidden)), ("fc2", (hidden, inter))):
            for model in (src, dst):
                params = torch.nn.ParameterList(
                    torch.nn.Parameter(torch.empty(shape, device=device, dtype=torch.bfloat16))
                    for _ in range(experts)
                )
                setattr(model, name, params)
        weights = trtllm_bf16.Bf16RolloutWeights(dst.fc1, dst.fc2, gated=False)
        for params, packed in ((dst.fc1, weights.w1), (dst.fc2, weights.w2)):
            assert all(p.data_ptr() == slot.data_ptr() for p, slot in zip(params, packed))

        def ops(send):
            return [
                TransferOp(
                    param_name=name,
                    is_send=send,
                    peer_rank=0,
                    task_id=i,
                    my_slice=(slice(None),) * 2,
                    peer_slice=(slice(None),) * 2,
                )
                for i, (name, _) in enumerate(src.named_parameters())
            ]

        plan = ReshardPlan(ops(True), ops(False))
        x = torch.randn(8, hidden, device=device, dtype=torch.bfloat16)
        routes = torch.arange(experts, device=device)[:, None]
        probs = torch.ones_like(routes, dtype=torch.float32)
        packed_routes = trtllm_bf16.pack_routing(routes, probs, None)
        clamp = torch.ones(experts, device=device)

        def forward():
            return trtllm_bf16.trtllm_routed_moe_forward(
                x,
                packed_routes,
                weights.w1,
                weights.w2,
                num_experts=experts,
                local_expert_offset=0,
                intermediate_size=weights.padded,
                activation_type=ActivationType.ClampedRelu2.value,
                clamp_limit=clamp,
                rows=len(x),
            )

        graph = None
        with torch.no_grad():
            for seed in (1, 2, 1):
                torch.manual_seed(seed)
                for param in src.parameters():
                    param.normal_(std=0.03)
                execute_reshard_plan(plan, src, dst, MockCopyService())
                weights.set_packed(True)
                if graph is None:
                    forward()
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        out = forward()
                graph.replay()
                ref = _reference(
                    x,
                    routes,
                    probs,
                    torch.stack(list(src.fc1)),
                    torch.stack(list(src.fc2)),
                    0,
                    clamp=1.0,
                )
                assert (out.float() - ref).norm() / ref.norm() < 2e-2
                weights.set_packed(False)
                for got, expected in zip(dst.parameters(), src.parameters()):
                    assert torch.equal(got, expected)

    @pytest.mark.parametrize("out_dtype", [torch.bfloat16, torch.float32])
    @pytest.mark.parametrize("valid,rows", [(1, 8), (37, 64), (64, 64)])
    def test_mxfp8_matches_routed_mxfp8_and_reference(self, out_dtype, valid, rows):
        """MXFP8 experts through the shared path (pack_routing, trtllm_finalize into `out`) match
        the FlashInfer routed MXFP8 path on the same weights, and an fp32 reference loosely."""
        from flashinfer.fused_moe.core import ActivationType

        from megatron.core.inference.moe.flashinfer_mxfp8 import (
            HAVE_FLASHINFER_ROUTED_MXFP8,
            flashinfer_routed_mxfp8_moe,
        )
        from megatron.core.inference.quantization.mxfp8_tensor import MXFP8Tensor

        if not HAVE_FLASHINFER_ROUTED_MXFP8 or torch.cuda.get_device_capability()[0] < 10:
            pytest.skip("routed MXFP8 needs Blackwell and FlashInfer >= 0.6.4")

        def stacked(weight):
            q = [MXFP8Tensor.from_bf16(e, backend="triton") for e in weight]
            return MXFP8Tensor(
                data=torch.stack([e.data for e in q]).contiguous(),
                scale=torch.stack([e.scale for e in q]).contiguous(),
                backend="triton",
                dtype=torch.bfloat16,
            )

        torch.manual_seed(valid)
        num_experts, local, offset, topk, hidden, inter, buffer_rows = 64, 8, 16, 6, 1024, 1280, 256
        fc1 = (torch.randn(local, inter, hidden, device="cuda") * hidden**-0.5).bfloat16()
        fc2 = (torch.randn(local, hidden, inter, device="cuda") * inter**-0.5).bfloat16()
        w1, w2, padded = trtllm_bf16.build_trtllm_weights(stacked(fc1), stacked(fc2), gated=False)

        h = (torch.randn(buffer_rows, hidden, device="cuda") * 0.5).bfloat16()
        r = torch.randint(0, num_experts, (buffer_rows, topk), device="cuda")
        p = torch.rand(buffer_rows, topk, device="cuda")
        r[:valid] = torch.rand(valid, num_experts, device="cuda").topk(topk, dim=1).indices
        p[:valid] = p[:valid] / p[:valid].sum(1, keepdim=True)
        out = torch.full((buffer_rows, hidden), 7.0, device="cuda", dtype=out_dtype)
        valid_t = torch.tensor([valid], dtype=torch.int32, device="cuda")
        relu2 = ActivationType.Relu2.value

        with torch.inference_mode():
            packed = trtllm_bf16.pack_routing(r, p, valid_t)
            trtllm_bf16.trtllm_routed_moe_forward(
                h, packed, w1, w2,
                num_experts=num_experts, local_expert_offset=offset, intermediate_size=padded,
                activation_type=relu2, rows=rows, out=out, valid_tokens=valid_t,
            )
            routed = flashinfer_routed_mxfp8_moe(
                h[:valid], r[:valid], p[:valid], w1, w2,
                num_experts=num_experts, local_expert_offset=offset, activation_type=relu2,
            )
        torch.cuda.synchronize()
        got = out[:valid].float()
        ref = _reference(h[:valid], r[:valid], p[:valid], fc1, fc2, offset)
        scale = ref.norm().clamp_min(1e-6)
        # Same kernel and quantization; only the finalize differs (fp32 vs the kernel's bf16 sum).
        assert (got - routed.float()).norm() / scale < 2e-2
        # MXFP8 weights and activations against the BF16-weight fp32 reference.
        assert (got - ref).norm() / scale < 1e-1
        assert torch.all(out[valid:] == 7.0)


@pytest.mark.internal
class TestPackRouting:

    # (rows, topk, real token count, SP row offset): real count is in the global pre-SP frame.
    @pytest.mark.parametrize(
        "rows,topk,real,offset",
        [(1, 22, 1, 0), (64, 22, 37, 0), (300, 6, 300, 0), (5, 8, None, 0), (16, 22, 40, 32)],
    )
    def test_matches_torch(self, rows, topk, real, offset):
        torch.manual_seed(rows)
        ids = torch.randint(-1, 512, (rows, topk), device="cuda")
        probs = torch.rand(rows, topk, device="cuda")
        real_t = None if real is None else torch.tensor([real], dtype=torch.int32, device="cuda")
        ref = (ids.to(torch.int32) << 16) | (
            probs.to(torch.bfloat16).view(torch.int16).to(torch.int32) & 0xFFFF
        )
        if real is not None:
            ref[max(0, real - offset):] = -1 << 16
        got = trtllm_bf16.pack_routing(ids, probs, real_t, row_offset=offset)
        assert torch.equal(got, ref)


class _FakeGroup:
    def __init__(self, size):
        self._size = size

    def size(self):
        return self._size


class _FakeZmq:
    """Reduces the local values with fixed peer values, like the EP leader would."""

    def __init__(self, peers):
        self.peers = peers  # list of (no_graph, eager_tokens)

    def sync_all_reduce_max_and_sum(self, max_vals, sum_vals):
        rows = [(*max_vals, *sum_vals)] + self.peers
        return (max(r[0] for r in rows),), (sum(r[1] for r in rows),)


class TestEpMoeRowBoundConsensus:

    @pytest.fixture(autouse=True)
    def _group_size(self, monkeypatch):
        # get_pg_size returns 1 without an initialized process group.
        from megatron.core.inference import batch_dimensions_utils

        monkeypatch.setattr(batch_dimensions_utils, "get_pg_size", lambda g: g.size())

    def test_graphs_everywhere(self):
        zmq = _FakeZmq([(0, 256), (0, 64)])
        state = InferenceBatchDimensions.sync_ep_moe_row_bound(
            True, 64, ep_group=_FakeGroup(3), ep_zmq_communicator=zmq
        )
        assert state == (False, 64 + 256 + 64)

    def test_any_rank_without_graph(self):
        zmq = _FakeZmq([(1, 4096), (0, 64)])
        state = InferenceBatchDimensions.sync_ep_moe_row_bound(
            True, 64, ep_group=_FakeGroup(3), ep_zmq_communicator=zmq
        )
        assert state == (True, 4096 + 128)

    def test_ep1_is_local(self):
        state = InferenceBatchDimensions.sync_ep_moe_row_bound(False, 64, ep_group=_FakeGroup(1))
        assert state == (True, 64)
