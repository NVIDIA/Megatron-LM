# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""CPU regression tests for MTP objective logging across dynamic microbatches."""

from types import SimpleNamespace

import pytest
import torch

from megatron.core.distributed import finalize_model_grads
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer import multi_token_prediction as mtp
from megatron.core.transformer.multi_token_prediction import MTPLossLoggingHelper
from megatron.core.transformer.transformer_config import TransformerConfig

pytestmark = pytest.mark.launch_on_gb200


@pytest.fixture(autouse=True)
def tracker(monkeypatch):
    monkeypatch.setattr(MTPLossLoggingHelper, "tracker", {})
    return MTPLossLoggingHelper.tracker


def save(loss, tokens, group=None):
    MTPLossLoggingHelper.save_metrics_to_tracker(
        torch.tensor(float(loss)),
        torch.tensor(1.0 if tokens else 0.0),
        torch.tensor(float(tokens or 0)),
        0,
        1,
        avg_group=group,
        num_tokens=torch.tensor(float(tokens)) if tokens is not None else None,
    )


def test_global_token_weighted_loss_and_acceptance(monkeypatch, tracker):
    group = object()
    save(2, 1, group)
    save(36, 9, group)
    save(0, 0, group)
    # Gradient finalization supplies 20 main tokens. The remote loss numerator
    # is 42, so the objective is (2 + 36 + 42) / 20 despite 16 MTP targets.
    MTPLossLoggingHelper.scale_per_token_losses(torch.tensor(1 / 20))
    remote = iter([42.0 / 20, 3.0, 6.0])

    def reduce(value, group=None, op=None):
        assert group is expected_group
        assert op == torch.distributed.ReduceOp.SUM
        value.add_(next(remote))

    expected_group = group
    monkeypatch.setattr(torch.distributed, "all_reduce", reduce)
    losses = {}
    MTPLossLoggingHelper.track_mtp_metrics(1 / 3, 1, None, total_loss_dict=losses)
    torch.testing.assert_close(losses["mtp_1 loss"], torch.tensor(4.0))
    torch.testing.assert_close(tracker["cumulative_correct_values"], torch.tensor([5.0]))
    torch.testing.assert_close(tracker["cumulative_total_values"], torch.tensor([16.0]))
    for key in ("loss_values", "correct_values", "total_values"):
        assert tracker[key].count_nonzero() == 0


def test_empty_tokens_and_next_logging_window(tracker):
    save(0, 0)
    MTPLossLoggingHelper.scale_per_token_losses(torch.tensor(1.0))
    losses = {}
    MTPLossLoggingHelper.track_mtp_metrics(0.25, 1, None, total_loss_dict=losses)
    assert losses["mtp_1 loss"].item() == 0
    save(18, 3)
    MTPLossLoggingHelper.scale_per_token_losses(torch.tensor(1 / 3))
    MTPLossLoggingHelper.track_mtp_metrics(0.5, 2, None, total_loss_dict=losses)
    assert losses["mtp_1 loss"].item() == 6
    assert tracker["cumulative_total_values"].item() == 3


def test_legacy_normalized_loss_still_uses_microbatch_scale(monkeypatch):
    group = object()
    save(2, None, group)
    save(4, None, group)
    operations = []

    def reduce(value, group=None, op=None):
        operations.append(op)

    monkeypatch.setattr(torch.distributed, "all_reduce", reduce)
    losses = {}
    MTPLossLoggingHelper.track_mtp_metrics(0.5, 1, None, total_loss_dict=losses)
    assert losses["mtp_1 loss"].item() == 3
    assert operations == [
        torch.distributed.ReduceOp.AVG,
        torch.distributed.ReduceOp.SUM,
        torch.distributed.ReduceOp.SUM,
    ]


def test_rejects_mixed_normalization_modes():
    save(2, 1)
    with pytest.raises(ValueError, match="Cannot mix"):
        save(2, None)


@pytest.mark.parametrize("first_per_token", [False, True])
@pytest.mark.parametrize("cleanup", ["clean", "log"])
def test_fresh_window_can_change_calculate_per_token_loss(tracker, first_per_token, cleanup):
    save(4, 2 if first_per_token else None)
    if cleanup == "clean":
        MTPLossLoggingHelper.clean_metrics_in_tracker()
    else:
        MTPLossLoggingHelper.track_mtp_metrics(0.5, 1, None)
    save(18, None if first_per_token else 3)
    MTPLossLoggingHelper.scale_per_token_losses(torch.tensor(1 / 3))
    losses = {}
    MTPLossLoggingHelper.track_mtp_metrics(0.5, 2, None, total_loss_dict=losses)
    assert tracker["per_token"] is not first_per_token
    assert losses["mtp_1 loss"].item() == (9 if first_per_token else 6)


def test_reset_discards_tracker_mode_and_storage(tracker):
    save(4, 2)
    MTPLossLoggingHelper.reset_metrics_tracker()
    assert MTPLossLoggingHelper.tracker == {}
    assert MTPLossLoggingHelper.tracker is not tracker
    save(6, None)
    assert MTPLossLoggingHelper.tracker["per_token"] is False


@pytest.mark.parametrize(
    "mode,expected_ce,expected_kd",
    [
        ("legacy", 2.0, (9.0 + 1.0 / 3) / 3),
        ("ratio", 16.0 / 8, (18.0 + 4.0 / 3) / 8),
        ("main", 10.0 / 8, 10.0 / 8),
    ],
)
@pytest.mark.parametrize("ce_weight,kd_weight", [(1.0, 0.0), (0.0, 1.0), (0.25, 0.75)])
def test_objective_normalization_from_head_to_logger(
    monkeypatch, mode, expected_ce, expected_kd, ce_weight, kd_weight
):
    config = TransformerConfig(
        num_layers=2,
        hidden_size=1,
        num_attention_heads=1,
        mtp_num_layers=1,
        mtp_loss_scaling_factor=0.3,
        mtp_ce_loss_weight=ce_weight,
        mtp_kl_loss_weight=kd_weight,
        calculate_per_token_loss=mode != "legacy",
        mtp_normalize_loss_by_main_tokens=mode == "main",
    )
    # Controlled component sums are CE=(4,6,0) and KD=(9,1,0).
    # Use unequal microbatch counts and an entirely empty contribution.
    monkeypatch.setattr(mtp, "vocab_parallel_log_normalizer", lambda logits, *args: logits)
    monkeypatch.setattr(
        mtp, "vocab_parallel_kl_div", lambda logits, *args, **kwargs: logits[..., 1]
    )
    for count, ce, kd in ((2, 4.0, 9.0), (4, 2.0, 1.0 / 3), (0, 0.0, 0.0)):
        head = torch.tensor([ce, kd]).expand(4, 1, 2)
        mtp.process_mtp_loss(
            hidden_states=torch.cat((torch.zeros_like(head), head)),
            labels=torch.zeros(1, 4, dtype=torch.long),
            loss_mask=(torch.arange(4).view(1, 4) < count).float(),
            output_layer=lambda hidden, **kwargs: (hidden, None),
            output_weight=None,
            is_training=True,
            compute_language_model_loss=lambda labels, logits: logits[..., 0].transpose(0, 1),
            config=config,
            metric_avg_group=object(),
        )

    # Run the real finalizer. Mock only distributed transport for a single-rank test.
    # The main callback contributes 8 tokens, while the MTP input masks sum to 6.
    group = SimpleNamespace(size=lambda: 1)
    pg_collection = ProcessGroupCollection(
        tp=group, pp=group, dp_cp=group, embd=group, pos_embd=group
    )
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_process_group_ranks", lambda group: [0])
    monkeypatch.setattr(torch.distributed, "broadcast", lambda *args, **kwargs: None)
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda *args, **kwargs: None)
    grad = torch.tensor(16.0)
    model = SimpleNamespace(
        config=config,
        modules=lambda: [],
        finish_grad_sync=lambda **kwargs: None,
        scale_gradients=grad.mul_,
    )
    finalize_model_grads([model], torch.tensor(8) if mode != "legacy" else None, pg_collection)
    assert grad.item() == (16 if mode == "legacy" else 2)

    metrics = {}
    MTPLossLoggingHelper.track_mtp_metrics(1 / 3, 1, None, total_loss_dict=metrics)
    expected = {"mtp_1 loss": ce_weight * expected_ce + kd_weight * expected_kd}
    if ce_weight:
        expected["mtp_1 ce_loss"] = expected_ce
    if kd_weight:
        expected["mtp_1 kd_logit_loss"] = expected_kd
    assert metrics == pytest.approx(expected)
