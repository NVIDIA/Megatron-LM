# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

from functools import partial
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from megatron.core.distributed import DistributedDataParallel, DistributedDataParallelConfig
from megatron.core.distributed.finalize_model_grads import finalize_model_grads
from megatron.core.pipeline_parallel.schedules import forward_step_calc_loss
from megatron.core.transformer import TransformerConfig
from megatron.rl.sequence_packing_utils import create_empty_bins
from tests.unit_tests.test_utilities import Utils


@pytest.fixture
def rl_loss(monkeypatch):
    with patch("logging.basicConfig"):
        import train_rl

    config = SimpleNamespace(
        rerun_state_machine=SimpleNamespace(check_for_nan_in_loss=False, check_for_spiky_loss=False)
    )
    monkeypatch.setattr(train_rl, "get_run_config", lambda: config)
    monkeypatch.setattr(train_rl, "get_rerun_state_machine", MagicMock)
    return train_rl.loss_func


def _loss_callback(rl_loss, mask):
    zeros = torch.zeros_like(mask)
    return partial(rl_loss, mask, zeros, zeros, zeros, zeros, zeros, int(mask.any()))


def _empty_masks(count):
    tokens = torch.zeros((1, 4), device="cuda", dtype=torch.long)
    return create_empty_bins(count, 4, tokens, tokens, tokens.float(), SimpleNamespace(pad=0))[2]


@pytest.mark.parametrize(
    "empty_bins, has_valid_tokens", [(0, True), (1, True), (3, True), (1, False)]
)
def test_padding_bins_do_not_change_per_token_gradient(rl_loss, empty_bins, has_valid_tokens):
    """Packing pads DP ranks with empty bins; only real tokens normalize their gradients."""
    Utils.initialize_model_parallel()
    try:
        config = TransformerConfig(
            num_layers=1, hidden_size=4, num_attention_heads=1, calculate_per_token_loss=True
        )
        linear = torch.nn.Linear(1, 1, bias=False, device="cuda")
        linear.config = config
        with torch.no_grad():
            linear.weight.fill_(1.0)
        model = DistributedDataParallel(config, DistributedDataParallelConfig(), linear)
        model.zero_grad_buffer()
        valid_mask = torch.tensor([[1.0, 1.0, 0.0, 0.0]], device="cuda")
        masks = [valid_mask] if has_valid_tokens else []
        if empty_bins:
            masks.extend(_empty_masks(empty_bins).split(1))
        reports = []
        num_tokens = torch.zeros((), device="cuda", dtype=torch.int)
        for mask in masks:
            output = model(torch.tensor([[2.0], [4.0], [6.0], [8.0]], device="cuda"))
            loss, tokens = forward_step_calc_loss(
                model,
                output,
                _loss_callback(rl_loss, mask),
                config,
                None,
                False,
                len(masks),
                reports,
                cp_group_size=1,
                is_last_stage=True,
            )
            loss.backward()
            num_tokens += tokens
        finalize_model_grads([model], num_tokens)

        # The two real tokens have derivatives 2 and 4, regardless of packing padding.
        expected_gradient = 3.0 if has_valid_tokens else 0.0
        torch.testing.assert_close(
            linear.weight.main_grad, torch.full_like(linear.weight, expected_gradient)
        )
        assert num_tokens.item() == 2 * int(has_valid_tokens) * torch.distributed.get_world_size()
        for report in reports[int(has_valid_tokens) :]:
            for name, value in report.items():
                if name != "_samples_seen":
                    torch.testing.assert_close(value, torch.zeros_like(value))
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.parametrize("calculate_per_token_loss", [False, True])
def test_empty_bin_keeps_zero_count_and_finite_loss(rl_loss, calculate_per_token_loss):
    """The schedule guards its division without inventing a trainable token."""
    torch.cuda.set_device(Utils.local_rank % torch.cuda.device_count())
    mask = _empty_masks(1)
    output = torch.ones_like(mask, requires_grad=True)
    config = TransformerConfig(
        num_layers=1,
        hidden_size=4,
        num_attention_heads=1,
        calculate_per_token_loss=calculate_per_token_loss,
    )
    loss, tokens = forward_step_calc_loss(
        None,
        output,
        _loss_callback(rl_loss, mask),
        config,
        None,
        False,
        1,
        [],
        cp_group_size=1,
        is_last_stage=True,
    )
    loss.backward()
    assert tokens.item() == 0
    assert loss.item() == 0
    torch.testing.assert_close(output.grad, torch.zeros_like(output))


@pytest.mark.parametrize("has_valid_tokens", [False, True])
def test_reporting_ignores_empty_bins(has_valid_tokens):
    """Reduce real counts globally, including when only one DP rank has valid tokens."""
    from megatron.training.training import _reduce_microbatch_losses

    Utils.initialize_model_parallel()
    try:
        reports = [{"lm loss": torch.zeros(2, device="cuda")}]
        if has_valid_tokens and torch.distributed.get_rank() == 0:
            reports.append({"lm loss": torch.tensor([6.0, 2.0], device="cuda")})
        result = _reduce_microbatch_losses(
            reports, is_sft=False, sft_loss_log_mode="token", group=torch.distributed.group.WORLD
        )
        assert result["lm loss"].item() == (3.0 if has_valid_tokens else 0.0)
    finally:
        Utils.destroy_model_parallel()
