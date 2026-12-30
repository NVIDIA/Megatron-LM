# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Replay ERNIE 5.5 routed activations, per-expert reductions, and batched Muon."""

from types import SimpleNamespace

import pytest
import torch

from megatron.bridge.models.ernie.modeling_ernie55.expert_load import ExpertLoadRecorder
from megatron.bridge.models.ernie.modeling_ernie55.fused_situ_prob import fused_situ_glu_prob
from megatron.bridge.models.ernie.modeling_ernie55.moe import ernie55_topk_routing
from megatron.bridge.models.ernie.modeling_ernie55.muon import Ernie55BatchedMuon
from megatron.bridge.models.ernie.modeling_ernie55.router_bias_counts import (
    _update_bf16_bias,
    contiguous_owner_histogram,
)
from megatron.core.optimizer.emerging_optimizers import HAVE_EMERGING_OPTIMIZERS
from tests.unit_tests.determinism.kernels.harness import (
    CONTENTION_TOKENS,
    assert_replays_bit_exact,
    bytes_equal,
    deterministic_algorithms,
    seeded,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


@pytest.mark.parametrize("linear_beta", [None, 25.0])
def test_fused_situ_glu_prob_replay(linear_beta):
    """Replay the per-token probability gradient, which sums across the expert width."""
    seeded()
    width = 2048
    x = torch.randn(CONTENTION_TOKENS, 2 * width, device="cuda", dtype=torch.bfloat16)
    probs = torch.rand(CONTENTION_TOKENS, 1, device="cuda")
    _, grads = assert_replays_bit_exact(
        lambda x, p: fused_situ_glu_prob(x, p, 4.0, linear_beta),
        (x.requires_grad_(), probs.requires_grad_()),
        grad_outputs={"out": torch.randn_like(x[:, :width])},
        contention=True,
        what=f"ERNIE routed SiTU-GLU linear_beta={linear_beta}",
    )
    assert grads["in[0]"].shape == x.shape
    assert grads["in[1]"].shape == probs.shape


def test_contiguous_owner_histogram_replay():
    """Unmasked rows contend for six expert counters on a single CP owner."""
    rows = torch.arange(CONTENTION_TOKENS, device="cuda")
    indices = torch.stack((rows % 3, rows % 3 + 3), dim=1)
    padding = rows % 7 == 0
    group = SimpleNamespace(size=lambda: 4, rank=lambda: 2)
    packed = SimpleNamespace(qkv_format="thd", cp_partition_mode="contiguous")
    outputs, _ = assert_replays_bit_exact(
        lambda i, mask: contiguous_owner_histogram(i, mask, packed, group, 8),
        (indices, padding),
        backward=False,
        contention=True,
        what="ERNIE contiguous CP router counts",
    )
    counts = outputs["out"]
    assert counts.sum() == counts[2].sum() == 2 * (~padding).sum()


def test_router_preselected_scale_gradient_replay():
    """A preselected hot expert receives contributions from every local token."""
    seeded()
    scores = torch.rand(CONTENTION_TOKENS, 32, device="cuda").requires_grad_()
    scale = torch.rand(32, device="cuda").requires_grad_()
    bias = torch.zeros_like(scale)
    indices = torch.arange(CONTENTION_TOKENS, device="cuda") % 31 + 1
    selected = torch.stack((torch.zeros_like(indices), indices), dim=1)
    outputs, grads = assert_replays_bit_exact(
        lambda x, s: ernie55_topk_routing(x, bias, s, topk=2, normalize=True, top_indices=selected),
        (scores, scale),
        grad_outputs={"out[0]": torch.randn_like(scores)},
        contention=True,
        what="ERNIE preselected expert scale gradient",
    )
    assert outputs["out[1]"][:, 0].all()
    assert grads["in[1]"][0] != 0


def test_expert_load_replay(tmp_path):
    """Check the recorded counts on the dispatcher-free MoK path under side-stream load."""
    seeded()
    mask = torch.arange(CONTENTION_TOKENS, device="cuda") % 5 == 0
    scores = torch.rand(CONTENTION_TOKENS, 64, device="cuda")
    bias = torch.zeros(64, device="cuda")
    scale = torch.ones_like(bias)

    def route(x, padding_mask):
        return ernie55_topk_routing(x, bias, scale, topk=8, normalize=True)

    def measure(x):
        layer = SimpleNamespace(router=SimpleNamespace(routing=route), ep_group=None, training=True)
        recorder = ExpertLoadRecorder(str(tmp_path), window=(0, 1))
        recorder.attach(layer)
        recorder.begin_microbatch(0)
        _, routes = layer.router.routing(x, padding_mask=mask)
        [record] = recorder.records()
        assert record["received"] is None
        return routes, torch.tensor(record["routed"], device=x.device)

    outputs, _ = assert_replays_bit_exact(
        measure, (scores,), backward=False, contention=True, what="ERNIE MoK routing counts"
    )
    assert torch.equal(outputs["out[1]"], outputs["out[0]"][~mask].sum(0))


@pytest.mark.skipif(not HAVE_EMERGING_OPTIMIZERS, reason="requires emerging-optimizers")
def test_batched_muon_replay():
    """Compare both weights and accumulated momentum after two batched Newton-Schulz steps."""
    seeded()

    def step(weights, gradients):
        params = [torch.nn.Parameter(w) for w in weights.unbind(0)]
        optimizer = Ernie55BatchedMuon(
            params, ns_batch_size=4, tp_mode="blockwise", fp32_matmul_prec="highest"
        )
        for grads in gradients.unbind(0):
            for param, grad in zip(params, grads.unbind(0), strict=True):
                param.grad = grad
            optimizer.step()
        return torch.stack(params), torch.stack(
            [optimizer.state[p]["momentum_buffer"] for p in params]
        )

    weights = torch.randn(5, 64, 128, device="cuda")
    grads = torch.randn(2, *weights.shape, device="cuda")
    outputs, _ = assert_replays_bit_exact(
        step, (weights, grads), backward=False, contention=True, what="ERNIE batched Muon"
    )
    assert (outputs["out[0]"] != weights).any()
    assert outputs["out[1]"].isfinite().all()


@pytest.mark.internal
def test_bf16_bias_preserves_rounded_ties():
    """Multiplying counts by the expert count would break the last tie in row two."""
    from tests.unit_tests.test_utilities import Utils

    counts = torch.tensor(
        [[1024, 1023, 1027], [1004, 1056, 1032]], device="cuda", dtype=torch.bfloat16
    )
    bias = torch.tensor([[3.0, 2.0, 1.0], [1.0, 2.0, 3.0]], device="cuda")
    config = SimpleNamespace(moe_router_bias_update_rate=0.0001)
    rate = torch.tensor(config.moe_router_bias_update_rate, dtype=torch.bfloat16).item()
    expected = bias + bias.new_tensor([[0.0, 0.0, 0.0], [rate, -rate, 0.0]])
    with Utils.interleaved_group(min(2, Utils.world_size)) as group, deterministic_algorithms(True):
        for _ in range(3):
            updated = bias.clone()
            routers = [
                SimpleNamespace(tp_dp_cp_group=group, config=config, expert_bias=row)
                for row in updated
            ]
            _update_bf16_bias(routers, counts.clone())
            assert bytes_equal(updated, expected)
