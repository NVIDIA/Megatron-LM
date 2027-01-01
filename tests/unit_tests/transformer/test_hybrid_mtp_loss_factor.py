# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from megatron.core.transformer.multi_token_prediction import (
    MTPLossAutoScaler,
    MTPLossLoggingHelper,
    process_mtp_loss,
)
from megatron.core.transformer.transformer_config import TransformerConfig


@pytest.mark.parametrize("early_backward", [False, True])
def test_microbatch_mtp_factor_matches_response_token_reference(monkeypatch, early_backward):
    """Compare independently normalized response-token objectives after gradient accumulation."""
    monkeypatch.setattr(MTPLossAutoScaler, "main_loss_backward_scale", torch.tensor(1.0))
    metrics = []
    monkeypatch.setattr(
        MTPLossLoggingHelper,
        "save_metrics_to_tracker",
        lambda loss, correct, total, *args, **kwargs: metrics.append(
            (loss.detach().item(), correct.item(), total.item(), kwargs["num_tokens"].item())
        ),
    )
    config = TransformerConfig(
        num_layers=1,
        hidden_size=2,
        num_attention_heads=1,
        use_cpu_initialization=True,
        mtp_num_layers=1,
        mtp_loss_scaling_factor=1.0,
        mtp_normalize_loss_by_main_tokens=True,
        calculate_per_token_loss=True,
        mtp_loss_early_backward=early_backward,
    )
    labels = torch.tensor([[0, 1, 2, 1, 0]])
    masks = [
        torch.tensor([[0.0, 1.0, 1.0, 1.0, 1.0]]),
        torch.tensor([[0.0, 1.0, 1.0, 1.0, 0.0]]),
        torch.zeros((1, 5)),
    ]
    routed_counts = [12, 6, 0]
    response_counts = [4, 3, 0]
    routed_total = sum(routed_counts)
    weights = torch.arange(6, dtype=torch.float64).reshape(3, 2) / 7
    initial = torch.arange(20, dtype=torch.float64).reshape(10, 1, 2) / 11

    def production(factors):
        metrics.clear()
        weight = weights.clone().requires_grad_()
        hidden_gradients = []
        for index, (mask, factor) in enumerate(zip(masks, factors)):
            hidden = (initial + index).requires_grad_()
            out = process_mtp_loss(
                hidden_states=hidden,
                labels=labels,
                loss_mask=mask,
                output_layer=lambda value, **_: (F.linear(value, weight), None),
                output_weight=weight,
                is_training=True,
                metric_avg_group=object(),
                compute_language_model_loss=lambda targets, logits: F.cross_entropy(
                    logits[:, 0], targets[0], reduction="none"
                ).unsqueeze(0),
                config=config,
                **factor,
            )
            torch.testing.assert_close(out, hidden[:5])
            out.sum().backward()
            hidden_gradients.append(hidden.grad / routed_total)
        return weight.grad / routed_total, hidden_gradients, tuple(metrics)

    # Compute cross entropy on valid shifted positions only, without calling MTP rolling,
    # masking, normalization or backward-injection code.
    ref_weight = weights.clone().requires_grad_()
    ref_hidden_gradients = []
    for index, (mask, routed, response) in enumerate(zip(masks, routed_counts, response_counts)):
        hidden = (initial + index).requires_grad_()
        valid = mask[0, 1:].bool()
        loss = hidden[:5].sum() / routed_total
        if response:
            logits = F.linear(hidden[5:9, 0][valid], ref_weight)
            target = labels[0, 1:][valid]
            loss = loss + F.cross_entropy(logits, target, reduction="sum") / (
                response * (routed_total / routed)
            )
        loss.backward()
        ref_hidden_gradients.append(hidden.grad)

    actual_weight, actual_hidden_gradients, scaled_metrics = production(
        [
            {"mtp_loss_normalization_factor": routed / response if response else 0.0}
            for routed, response in zip(routed_counts, response_counts)
        ]
    )
    torch.testing.assert_close(actual_weight, ref_weight.grad)
    for actual, expected in zip(actual_hidden_gradients, ref_hidden_gradients):
        torch.testing.assert_close(actual, expected)
    assert torch.count_nonzero(actual_hidden_gradients[-1][5:]) == 0

    default_weight, default_hidden, default_metrics = production([{}] * 3)
    assert scaled_metrics == default_metrics
    unit_weight, unit_hidden, unit_metrics = production(
        [{"mtp_loss_normalization_factor": 1.0}] * 3
    )
    assert unit_metrics == default_metrics
    torch.testing.assert_close(default_weight, unit_weight, rtol=0, atol=0)
    for index, (omitted, unit) in enumerate(zip(default_hidden, unit_hidden)):
        torch.testing.assert_close(omitted, unit, rtol=0, atol=0)
        torch.testing.assert_close(omitted[:5], actual_hidden_gradients[index][:5], rtol=0, atol=0)
    assert not torch.allclose(default_weight, ref_weight.grad)


def test_microbatch_factor_rejects_full_iteration_cuda_graph_before_capturing():
    config = SimpleNamespace(cuda_graph_impl="full_iteration")
    with pytest.raises(ValueError, match="not supported with full-iteration CUDA graphs"):
        process_mtp_loss(
            hidden_states=None,
            labels=None,
            loss_mask=None,
            output_layer=None,
            output_weight=None,
            is_training=True,
            compute_language_model_loss=None,
            config=config,
            mtp_loss_normalization_factor=2.0,
        )
