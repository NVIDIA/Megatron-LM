# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

from types import SimpleNamespace

import pytest
import torch

from megatron.core.transformer.moe.moe_logging import get_moe_metrics_tracker
from megatron.core.transformer.moe.moe_utils import MoEAuxLossAutoScaler
from megatron.core.transformer.moe.router import TopKRouter
from megatron.core.transformer.transformer_config import TransformerConfig


class _FakeGroup:
    def __init__(self, world_size: int):
        self._world_size = world_size

    def size(self) -> int:
        return self._world_size


def _make_router(
    *,
    calculate_per_token_loss: bool,
    tp_size: int,
    cp_size: int,
    dp_size: int,
    device: torch.device,
) -> TopKRouter:
    config = TransformerConfig(
        num_layers=1,
        hidden_size=8,
        moe_ffn_hidden_size=32,
        num_attention_heads=2,
        num_moe_experts=4,
        moe_router_topk=2,
        moe_router_load_balancing_type='global_aux_loss',
        moe_aux_loss_coeff=0.1,
        moe_router_dtype='fp64',
        moe_router_fusion=False,
        moe_router_aux_loss_fusion=False,
        calculate_per_token_loss=calculate_per_token_loss,
        use_cpu_initialization=True,
        params_dtype=torch.float64,
        add_bias_linear=False,
    )
    pg_collection = SimpleNamespace(
        tp=_FakeGroup(tp_size),
        expt_tp=_FakeGroup(1),
        cp=_FakeGroup(cp_size),
        tp_cp=_FakeGroup(tp_size * cp_size),
        tp_dp_cp=_FakeGroup(tp_size * cp_size * dp_size),
    )
    router = TopKRouter(config=config, pg_collection=pg_collection).to(device)
    router.set_layer_number(1)
    return router


@pytest.mark.internal
@pytest.mark.single_rank
@pytest.mark.parametrize('calculate_per_token_loss', [False, True])
@pytest.mark.parametrize('with_uneven_padding', [False, True])
def test_global_aux_loss_dp_gradient_and_metric_parity(
    monkeypatch, calculate_per_token_loss, with_uneven_padding
):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type == 'cpu':
        monkeypatch.setattr(torch.cuda, 'current_device', lambda: device)

    torch.manual_seed(7)
    dp_size, cp_size, tp_size, seq_per_rank = 3, 2, 2, 4
    num_ranks = dp_size * cp_size * tp_size

    oracle_router = _make_router(
        calculate_per_token_loss=False, tp_size=1, cp_size=1, dp_size=1, device=device
    )
    hidden = torch.randn(
        dp_size,
        cp_size,
        tp_size,
        seq_per_rank,
        1,
        oracle_router.config.hidden_size,
        dtype=torch.float64,
        device=device,
    )
    pad_mask = torch.zeros(
        dp_size, cp_size, tp_size, seq_per_rank, 1, dtype=torch.bool, device=device
    )
    if with_uneven_padding:
        for d in range(dp_size):
            for c in range(cp_size):
                for t in range(tp_size):
                    n_pad = (d + c + t) % (seq_per_rank - 1)
                    if n_pad > 0:
                        pad_mask[d, c, t, -n_pad:, 0] = True

    monkeypatch.setattr(
        'megatron.core.transformer.moe.moe_utils.reduce_from_tensor_model_parallel_region',
        lambda tensor, _group: tensor,
    )
    MoEAuxLossAutoScaler.set_loss_scale(torch.tensor(1.0, dtype=torch.float64, device=device))
    recorded_oracle = []
    monkeypatch.setattr(
        get_moe_metrics_tracker(),
        'record',
        lambda name, val, *_args, **_kwargs: recorded_oracle.append((name, val.detach().clone())),
    )
    oracle_router.weight.grad = None
    flat_hidden = hidden.reshape(num_ranks * seq_per_rank, 1, -1)
    flat_mask = pad_mask.reshape(num_ranks * seq_per_rank, 1) if with_uneven_padding else None
    scores_oracle, rmap_oracle = oracle_router.routing(
        oracle_router.gating(flat_hidden), padding_mask=flat_mask
    )
    scores_oracle.backward(torch.zeros_like(scores_oracle))
    oracle_grad = oracle_router.weight.grad.clone()
    assert len(recorded_oracle) == 1
    oracle_metric = recorded_oracle[0][1]

    valid_flat_rmap = rmap_oracle.to(dtype=torch.float64)
    if with_uneven_padding:
        valid_flat_rmap = valid_flat_rmap * (~flat_mask.reshape(-1, 1))
    global_tokens_per_expert = valid_flat_rmap.sum(dim=0)
    total_valid_tokens = (
        torch.tensor(int((~pad_mask).sum().item()), dtype=torch.int64, device=device)
        if with_uneven_padding
        else num_ranks * seq_per_rank
    )

    def fake_token_counts(routing_map, reduce_group, topk=None, with_padding_mask=False):
        del reduce_group
        local_tpe = routing_map.sum(dim=0)
        local_tokens = local_tpe.sum() // topk if with_padding_mask else routing_map.shape[0]
        return global_tokens_per_expert.clone(), local_tokens, total_valid_tokens

    monkeypatch.setattr(
        'megatron.core.transformer.moe.router.get_tokens_per_expert_and_token_count',
        fake_token_counts,
    )

    # Non-per-token mode uses loss_scale = cp_size / num_microbatches in schedules.py.
    loss_scale = 1.0 if calculate_per_token_loss else float(cp_size)
    MoEAuxLossAutoScaler.set_loss_scale(
        torch.tensor(loss_scale, dtype=torch.float64, device=device)
    )

    accumulated_grad = torch.zeros_like(oracle_grad)
    recorded_dist = []
    monkeypatch.setattr(
        get_moe_metrics_tracker(),
        'record',
        lambda name, val, *_args, **_kwargs: recorded_dist.append(val.detach().clone()),
    )

    for d in range(dp_size):
        for c in range(cp_size):
            for t in range(tp_size):
                rank_router = _make_router(
                    calculate_per_token_loss=calculate_per_token_loss,
                    tp_size=tp_size,
                    cp_size=cp_size,
                    dp_size=dp_size,
                    device=device,
                )
                with torch.no_grad():
                    rank_router.weight.copy_(oracle_router.weight)
                rank_router.weight.grad = None
                rank_pm = pad_mask[d, c, t] if with_uneven_padding else None
                scores_r, _ = rank_router.routing(
                    rank_router.gating(hidden[d, c, t]), padding_mask=rank_pm
                )
                scores_r.backward(torch.zeros_like(scores_r))
                assert rank_router.weight.grad is not None
                denom = (
                    float(total_valid_tokens)
                    if calculate_per_token_loss
                    else float(dp_size * cp_size)
                )
                accumulated_grad += rank_router.weight.grad / denom

    dist_metric_sum = torch.stack(recorded_dist).sum()
    torch.testing.assert_close(dist_metric_sum, oracle_metric, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(accumulated_grad, oracle_grad, rtol=1e-5, atol=1e-7)
