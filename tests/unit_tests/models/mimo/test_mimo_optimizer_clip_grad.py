# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Unit tests for gradient-clipping decoupled_grad flag in MimoOptimizer.step."""

from unittest.mock import MagicMock

import pytest
import torch

import megatron.core.models.mimo.optimizer as mimo_opt_mod
from megatron.core.models.mimo.optimizer import MimoOptimizer, ModuleOptimizerInfo
from megatron.core.optimizer.optimizer_config import OptimizerConfig


class _StubInnerOptimizer:
    """Minimal inner optimizer exposing config, parameters, and step hooks."""

    def __init__(self, config: OptimizerConfig, params):
        self.config = config
        self._params = list(params)

    def get_parameters(self):
        return self._params

    def prepare_grads(self) -> bool:
        return False

    def get_grad_norm(self) -> float:
        return 2.0

    def step_with_ready_grads(self) -> bool:
        return True

    def count_zeros(self) -> int:
        return 0


@pytest.mark.parametrize(
    ("use_precision_aware", "fp8_recipe", "main_params_dtype", "expected_decoupled"),
    [
        (False, None, torch.float32, False),
        (True, None, torch.float32, True),
        (True, "delayed", torch.float32, True),
        (True, "tensorwise", torch.float32, False),
        (True, "tensorwise", torch.bfloat16, True),
    ],
)
def test_mimo_optimizer_step_uses_no_fp8_or_ds_fp8_decoupled_grad_flag(
    monkeypatch,
    use_precision_aware: bool,
    fp8_recipe,
    main_params_dtype: torch.dtype,
    expected_decoupled: bool,
):
    """MimoOptimizer.step must pass use_precision_aware_optimizer_no_fp8_or_ds_fp8 to clip_grad."""
    cfg = OptimizerConfig(
        clip_grad=1.0,
        log_num_zeros_in_grad=False,
        use_precision_aware_optimizer=use_precision_aware,
        fp8_recipe=fp8_recipe,
        main_params_dtype=main_params_dtype,
    )
    assert cfg.use_precision_aware_optimizer_no_fp8_or_ds_fp8 is expected_decoupled

    param = torch.nn.Parameter(torch.ones(4, dtype=torch.float32))
    inner = _StubInnerOptimizer(cfg, [param])
    opt = MimoOptimizer(
        module_infos={
            "language": ModuleOptimizerInfo(
                optimizer=inner, grid=None, pg_collection=None, is_active=True
            )
        },
        config=cfg,
    )

    monkeypatch.setattr(mimo_opt_mod.torch.distributed, "all_reduce", lambda *a, **k: None)
    monkeypatch.setattr(
        mimo_opt_mod.torch,
        "tensor",
        lambda data, dtype=None, device=None: torch.as_tensor(data, dtype=dtype),
    )
    clip_mock = MagicMock()
    monkeypatch.setattr(mimo_opt_mod, "clip_grad_by_total_norm_fp32", clip_mock)

    success, grad_norm, num_zeros = opt.step()

    assert success is True
    assert grad_norm == pytest.approx(2.0)
    assert num_zeros is None
    clip_mock.assert_called_once()
    kwargs = clip_mock.call_args.kwargs
    assert kwargs["use_decoupled_grad"] is expected_decoupled
    assert kwargs["max_norm"] == 1.0
    assert kwargs["total_norm"] == pytest.approx(2.0)
