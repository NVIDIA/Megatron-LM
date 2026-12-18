# Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.

"""get_megatron_optimizer dispatches a MimoModel to get_mimo_optimizer."""

from unittest import mock

import pytest
import torch

from megatron.core.models.mimo.model.base import MimoModel
from megatron.core.optimizer import OptimizerConfig, get_megatron_optimizer
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.training.training import setup_model_and_optimizer


def test_get_megatron_optimizer_dispatches_mimo_model():
    # __new__ gives an isinstance-true MimoModel without running its heavy __init__.
    fake_mimo = MimoModel.__new__(MimoModel)
    config = OptimizerConfig(optimizer="adam")
    sentinel = object()
    with mock.patch(
        "megatron.core.models.mimo.optimizer.get_mimo_optimizer", return_value=sentinel
    ) as get_mimo:
        result = get_megatron_optimizer(config, [fake_mimo])
    get_mimo.assert_called_once_with(fake_mimo, config)
    assert result is sentinel


class _OptimizerFactoryCalled(Exception):
    """Stop setup immediately after capturing the optimizer-factory arguments."""


@pytest.mark.parametrize(
    ("optimizer_name", "radius", "use_builder"),
    [("muon_h", None, True), ("muon_ht", 2.5, False), ("adam", 2.5, True), ("sgd", None, False)],
)
def test_setup_selects_hyperball_initializer_and_groups_only_for_constrained_muon(
    run_config, optimizer_name, radius, use_builder
):
    """Both construction paths use the optimizer's radius and epsilon without model settings."""
    config = run_config.optimizer
    config.optimizer = optimizer_name
    config.muon_h_radius = radius
    config.muon_h_eps = 0.125
    process_groups = ProcessGroupCollection()
    model = [torch.nn.Linear(4, 3, bias=False, device="cpu")]
    builder = mock.Mock()
    builder.build_distributed_models.return_value = model

    with (
        mock.patch("megatron.training.training.get_args", return_value=None),
        mock.patch("megatron.training.training.get_timers"),
        mock.patch("megatron.training.training.get_one_logger", return_value=None),
        mock.patch("megatron.training.training.is_gtp_remat_active", return_value=False),
        mock.patch("megatron.training.training.get_model", return_value=model) as get_model,
        mock.patch("megatron.training.utils.start_memory_history_recording"),
        mock.patch.object(run_config.model, "get_builder_cls", return_value=lambda cfg: builder),
        mock.patch("megatron.training.training.unwrap_model", return_value=model),
        mock.patch(
            "megatron.training.training.get_megatron_optimizer", side_effect=_OptimizerFactoryCalled
        ) as optimizer_factory,
        pytest.raises(_OptimizerFactoryCalled),
    ):
        setup_model_and_optimizer(
            None,
            model_provider_func=None if use_builder else object(),
            cfg_container=run_config,
            pg_collection=process_groups,
        )

    build = builder.build_distributed_models if use_builder else get_model
    initializer = build.call_args.kwargs.get("model_initializer")
    assert optimizer_factory.call_args.args[0] is config
    if optimizer_name in ("adam", "sgd"):
        assert "model_initializer" not in build.call_args.kwargs
        assert optimizer_factory.call_args.kwargs["pg_collection"] is None
        return

    assert optimizer_factory.call_args.kwargs["pg_collection"] is process_groups
    weight = model[0].weight
    if radius is None:
        torch.manual_seed(123)
        expected = torch.empty_like(weight).normal_(std=4**-0.5)
        torch.manual_seed(123)
        initializer(model, process_groups)
        torch.testing.assert_close(weight, expected, rtol=0, atol=0)
    else:
        with torch.no_grad():
            weight.fill_(1.0)
        initializer(model, process_groups)
        torch.testing.assert_close(weight.norm(), torch.tensor(radius))
        with torch.no_grad():
            weight.fill_(0.01)
        with pytest.raises(ValueError, match="finite, non-zero norm"):
            initializer(model, process_groups)
