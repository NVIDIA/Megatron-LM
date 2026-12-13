# Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.

import copy
import random

import pytest
import torch

from megatron.core import config
from megatron.core.fusions.fused_indices_converter import fused_indices_to_multihot
from megatron.core.ops.moe.route_adapter import routing_map_to_indices
from tests.unit_tests.transformer.moe.megakernel_test_utils import drop_padding_routes


class PytorchIndicesToMultihot:
    def __init__(self, num_instances):
        self.num_instances = num_instances

    def _indices_to_multihot(self, indices, probs):
        batch_size = indices.shape[0]
        multihot_routing_map = torch.zeros(
            (batch_size, self.num_instances), dtype=torch.long, device=indices.device
        )
        multihot_probs = torch.zeros(
            (batch_size, self.num_instances), dtype=torch.float, device=indices.device
        )
        mask = indices != -1
        valid_indices = indices[mask]
        row_indices = torch.arange(batch_size, device=indices.device).repeat_interleave(
            mask.sum(dim=1)
        )
        multihot_routing_map[row_indices, valid_indices] = 1
        multihot_probs[row_indices, valid_indices] = probs[mask]
        return multihot_routing_map.bool(), multihot_probs


class TestIndicesToMultihot:

    def setup_method(self, method):
        # enable experimental feature
        if config.ENABLE_EXPERIMENTAL is False:
            config.ENABLE_EXPERIMENTAL = True

    def teardown_method(self, method):
        # disable experimental feature
        if config.ENABLE_EXPERIMENTAL is True:
            config.ENABLE_EXPERIMENTAL = False

    @pytest.mark.experimental
    @pytest.mark.parametrize("num_of_token", [3, 5, 8, 128, 512])
    @pytest.mark.parametrize("topk", [2, 4, 6, 7, 8])
    @pytest.mark.parametrize("num_of_local_experts", [4, 7, 8, 12, 20, 30, 31, 32])
    def test_indices_to_multihot(self, num_of_token, topk, num_of_local_experts):
        # construct the indices and probs_indices
        indices = torch.full((num_of_token, topk), -1, dtype=torch.int32, device='cuda')
        probs_indices = torch.full((num_of_token, topk), 0, dtype=torch.float32, device='cuda')
        # Fill the indices with random values
        # There are 2 non-ordinary values in each row
        for i in range(num_of_token):
            positions = random.sample(range(indices.shape[1]), 2)
            values = random.sample(range(num_of_local_experts), 2)
            indices[i, positions[0]] = values[0]
            indices[i, positions[1]] = values[1]
        mask = indices != -1
        probs_indices[mask] = torch.rand(mask.sum(), device=indices.device)
        probs_indices.requires_grad = True

        indices_pytorch = copy.deepcopy(indices)
        probs_indices_pytorch = copy.deepcopy(probs_indices)

        # test forward
        multihot_indices, probs_in_multihot = fused_indices_to_multihot(
            indices, probs_indices, num_of_local_experts
        )
        pytorch_class = PytorchIndicesToMultihot(num_of_local_experts)
        multihot_indices_pytorch, probs_in_multihot_pytorch = pytorch_class._indices_to_multihot(
            indices_pytorch, probs_indices_pytorch
        )
        assert torch.allclose(multihot_indices, multihot_indices_pytorch)
        assert torch.allclose(probs_in_multihot, probs_in_multihot_pytorch)

        # test backward
        loss = (probs_in_multihot @ torch.transpose(probs_in_multihot, 0, 1)).sum() / 2
        loss.backward()
        loss_pytorch = (
            probs_in_multihot_pytorch @ torch.transpose(probs_in_multihot_pytorch, 0, 1)
        ).sum() / 2
        loss_pytorch.backward()
        assert torch.allclose(probs_indices.grad, probs_indices_pytorch.grad)

    @pytest.mark.experimental
    @pytest.mark.parametrize("layout", ["sliced", "transposed", "expanded"])
    def test_non_contiguous_inputs_and_grad_output(self, layout):
        num_tokens, topk, num_local_experts = 16, 4, 8
        if layout == "sliced":
            base_idx = torch.full((num_tokens, 16), -1, dtype=torch.int32, device="cuda")
            base_idx[:, 0] = 0
            base_idx[:, 1] = 3
            base_idx[:, 2] = 6
            base_idx[:, 4:] = 5  # Sentinel data outside the slice must not be read.
            indices = base_idx[:, :topk]
            base_probs = torch.rand((num_tokens, 16), dtype=torch.float32, device="cuda")
            probs_parent = base_probs.clone().requires_grad_(True)
            probs = probs_parent[:, :topk]
        elif layout == "transposed":
            idx_t = torch.full((topk, num_tokens), -1, dtype=torch.int32, device="cuda")
            idx_t[0, :] = 1
            idx_t[2, :] = 5
            indices = idx_t.t()
            probs_t = torch.rand((topk, num_tokens), dtype=torch.float32, device="cuda")
            probs_parent = probs_t.clone().requires_grad_(True)
            probs = probs_parent.t()
        else:
            row_idx = torch.tensor([[0, 2, -1, 7]], dtype=torch.int32, device="cuda")
            indices = row_idx.expand(num_tokens, topk)
            row_probs = torch.tensor(
                [[0.4, 0.6, 0.0, 0.25]], dtype=torch.float32, device="cuda", requires_grad=True
            )
            probs_parent = row_probs
            probs = row_probs.expand(num_tokens, topk)

        assert not indices.is_contiguous()
        assert not probs.is_contiguous()

        ref_indices = indices.contiguous()
        ref_probs = probs.detach().contiguous().requires_grad_(True)
        multihot, probs_mh = fused_indices_to_multihot(indices, probs, num_local_experts)
        ref_multihot, ref_probs_mh = PytorchIndicesToMultihot(
            num_local_experts
        )._indices_to_multihot(ref_indices, ref_probs)
        torch.testing.assert_close(multihot, ref_multihot, rtol=0, atol=0)
        torch.testing.assert_close(probs_mh, ref_probs_mh, rtol=0, atol=0)

        # Also exercise non-contiguous grad_probs_in_multihot in backward.
        grad_base = torch.randn((num_tokens, num_local_experts * 2), device="cuda")
        grad_out = grad_base[:, ::2]
        assert not grad_out.is_contiguous()
        probs_mh.backward(grad_out)
        ref_probs_mh.backward(grad_out.contiguous())
        if layout == "sliced":
            torch.testing.assert_close(probs_parent.grad[:, :topk], ref_probs.grad, rtol=0, atol=0)
            assert not probs_parent.grad[:, topk:].any()
        elif layout == "transposed":
            torch.testing.assert_close(probs_parent.grad.t(), ref_probs.grad, rtol=0, atol=0)
        else:
            torch.testing.assert_close(
                probs_parent.grad, ref_probs.grad.sum(dim=0, keepdim=True), rtol=1e-5, atol=1e-5
            )

    @pytest.mark.experimental
    def test_out_of_range_indices_ignored_safely(self):
        num_local_experts = 8
        indices = torch.tensor(
            [[-1000, -2, 0, 8], [1, 999, -1, 7]], dtype=torch.int32, device="cuda"
        )
        probs = torch.tensor(
            [[0.5, 0.25, 0.75, 0.9], [0.2, 0.8, 0.1, 0.6]],
            dtype=torch.float32,
            device="cuda",
            requires_grad=True,
        )
        multihot, probs_mh = fused_indices_to_multihot(indices, probs, num_local_experts)
        expected_mh = torch.zeros((2, num_local_experts), dtype=torch.bool, device="cuda")
        expected_mh[0, 0] = True
        expected_mh[1, 1] = True
        expected_mh[1, 7] = True
        expected_probs = torch.zeros((2, num_local_experts), dtype=torch.float32, device="cuda")
        expected_probs[0, 0] = 0.75
        expected_probs[1, 1] = 0.2
        expected_probs[1, 7] = 0.6
        torch.testing.assert_close(multihot, expected_mh, rtol=0, atol=0)
        torch.testing.assert_close(probs_mh, expected_probs, rtol=0, atol=0)

        probs_mh.sum().backward()
        expected_grad = torch.tensor(
            [[0.0, 0.0, 1.0, 0.0], [1.0, 0.0, 0.0, 1.0]], dtype=torch.float32, device="cuda"
        )
        torch.testing.assert_close(probs.grad, expected_grad, rtol=0, atol=0)

    @pytest.mark.experimental
    @pytest.mark.parametrize(
        ("num_tokens", "topk", "num_local_experts"), [(0, 4, 8), (4, 0, 8), (4, 2, 0)]
    )
    def test_empty_shapes_forward_and_backward(self, num_tokens, topk, num_local_experts):
        indices = torch.full((num_tokens, topk), -1, dtype=torch.int32, device="cuda")
        probs = torch.zeros(
            (num_tokens, topk), dtype=torch.float32, device="cuda", requires_grad=True
        )
        multihot, probs_mh = fused_indices_to_multihot(indices, probs, num_local_experts)
        assert multihot.shape == (num_tokens, num_local_experts)
        assert probs_mh.shape == (num_tokens, num_local_experts)
        assert not multihot.any()
        assert not probs_mh.any()
        probs_mh.sum().backward()
        assert probs.grad.shape == (num_tokens, topk)
        assert not probs.grad.any()

    @pytest.mark.experimental
    def test_non_default_cuda_device_preserved(self):
        if torch.cuda.device_count() < 2:
            pytest.skip("Requires at least 2 CUDA devices")
        target_device = torch.device("cuda:1")
        indices = torch.tensor([[0, 2], [1, -1]], dtype=torch.int32, device=target_device)
        probs = torch.tensor(
            [[0.3, 0.7], [0.5, 0.0]], dtype=torch.float32, device=target_device, requires_grad=True
        )
        with torch.cuda.device(0):
            multihot, probs_mh = fused_indices_to_multihot(indices, probs, 4)
            assert multihot.device == target_device
            assert probs_mh.device == target_device
            probs_mh.sum().backward()
        assert probs.grad.device == target_device
        expected_grad = torch.tensor(
            [[1.0, 1.0], [1.0, 0.0]], dtype=torch.float32, device=target_device
        )
        torch.testing.assert_close(probs.grad, expected_grad, rtol=0, atol=0)


class TestRoutingMapToIndices:

    @pytest.mark.experimental
    @pytest.mark.parametrize(
        ("num_tokens", "num_experts", "topk"), [(1, 7, 3), (17, 8, 4), (33, 31, 6), (4096, 384, 6)]
    )
    def test_routing_map_to_indices(self, num_tokens, num_experts, topk):
        generator = torch.Generator(device="cpu").manual_seed(1234)
        routing_map_cpu = torch.zeros((num_tokens, num_experts), dtype=torch.bool)
        expected_indices_cpu = torch.full((num_tokens, topk), -1, dtype=torch.int32)
        for token_idx in range(num_tokens):
            num_routes = token_idx % (topk + 1)
            selected = torch.randperm(num_experts, generator=generator)[:num_routes]
            selected = selected.sort().values
            routing_map_cpu[token_idx, selected] = True
            expected_indices_cpu[token_idx, :num_routes] = selected

        routing_map = routing_map_cpu.cuda()
        expected_indices = expected_indices_cpu.cuda()
        probs = torch.rand(
            (num_tokens, num_experts), device="cuda", dtype=torch.float32, requires_grad=True
        )
        probs_reference = probs.detach().clone().requires_grad_(True)

        weights, indices = routing_map_to_indices(probs, routing_map, topk)

        gather_indices = expected_indices.clamp_min(0).to(torch.int64)
        expected_weights = torch.gather(probs_reference, dim=1, index=gather_indices)
        expected_weights = expected_weights.masked_fill(expected_indices < 0, 0.0)

        torch.testing.assert_close(indices, expected_indices, rtol=0, atol=0)
        torch.testing.assert_close(weights, expected_weights, rtol=0, atol=0)

        grad = torch.randn_like(weights)
        (weights * grad).sum().backward()
        (expected_weights * grad).sum().backward()
        torch.testing.assert_close(probs.grad, probs_reference.grad, rtol=0, atol=0)

    @pytest.mark.experimental
    @pytest.mark.parametrize(
        ("seq_length", "batch_size", "num_experts", "topk", "mask_layout"),
        [
            (4096, 1, 64, 10, "bool"),
            (512, 4, 256, 8, "bool"),
            (37, 3, 31, 6, "int"),
            (64, 2, 8, 2, "strided"),
        ],
    )
    def test_padding_mask_matches_drop_padding_routes(
        self, seq_length, batch_size, num_experts, topk, mask_layout
    ):
        generator = torch.Generator(device="cuda").manual_seed(1234)
        num_tokens = seq_length * batch_size
        scores = torch.rand((num_tokens, num_experts), device="cuda", generator=generator)
        routing_map = torch.zeros_like(scores, dtype=torch.bool)
        routing_map.scatter_(1, scores.topk(topk, dim=1).indices, True)
        routing_map[::3] &= scores[::3] > 0.5  # Some tokens keep fewer than topk routes.
        probs = torch.rand(
            (num_tokens, num_experts), device="cuda", generator=generator, requires_grad=True
        )
        probs_reference = probs.detach().clone().requires_grad_(True)
        padding_mask = (
            torch.rand((batch_size, seq_length), device="cuda", generator=generator) < 0.6
        )
        mask_argument = {
            "bool": padding_mask,
            "int": padding_mask.int(),
            "strided": padding_mask.t().contiguous().t(),
        }[mask_layout]

        weights, indices = routing_map_to_indices(probs, routing_map, topk, mask_argument)
        expected_weights, expected_indices = routing_map_to_indices(
            *drop_padding_routes(probs_reference, routing_map, padding_mask), topk
        )

        torch.testing.assert_close(indices, expected_indices, rtol=0, atol=0)
        torch.testing.assert_close(weights, expected_weights, rtol=0, atol=0)
        # Tokens flatten sequence-first: token s * batch_size + b is padding[b, s].
        padding_rows = padding_mask.t().reshape(-1)
        assert padding_rows.any() and (~padding_rows).any()
        assert (indices[padding_rows] == -1).all() and (weights[padding_rows] == 0).all()
        grad = torch.randn_like(weights)
        torch.autograd.backward(weights, grad)
        torch.autograd.backward(expected_weights, grad)
        torch.testing.assert_close(probs.grad, probs_reference.grad, rtol=0, atol=0)

    @pytest.mark.experimental
    def test_padding_mask_must_cover_every_token(self):
        probs = torch.rand((12, 8), device="cuda")
        routing_map = probs > 0.5
        with pytest.raises(ValueError, match="one entry per token"):
            routing_map_to_indices(probs, routing_map, 2, torch.zeros((2, 5), dtype=torch.bool))

    @pytest.mark.experimental
    def test_backward_does_not_materialize_the_indices_gradient(self):
        num_tokens, num_experts, topk = 256, 16, 4
        probs = torch.rand((num_tokens, num_experts), device="cuda", requires_grad=True)
        routing_map = torch.zeros((num_tokens, num_experts), dtype=torch.bool, device="cuda")
        routing_map[:, :topk] = True
        weights, _ = routing_map_to_indices(probs, routing_map, topk)
        grad = torch.randn_like(weights)

        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profiler:
            torch.autograd.backward(weights, grad)

        # The integer indices output has no gradient, so autograd creates no zeros for it.
        names = {event.name for event in profiler.events()}
        assert not names & {"aten::zeros", "aten::zeros_like"}, sorted(names)
        torch.testing.assert_close(probs.grad[:, :topk], grad, rtol=0, atol=0)
        assert not probs.grad[:, topk:].any()
