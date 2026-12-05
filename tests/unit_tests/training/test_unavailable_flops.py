# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Missing performance estimates must not prevent logging or checkpoint resume."""

import math
from collections import defaultdict
from contextlib import nullcontext
from unittest.mock import Mock

import pytest
import torch

from megatron.core.transformer.module import MegatronModule
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.training import one_logger_utils, training
from megatron.training.state import TrainState
from tests.unit_tests.test_utilities import make_hybrid_flops_test_chunk


@pytest.mark.parametrize("flops", [123.5, float("nan")], ids=["fractional", "unavailable"])
def test_flops_state_survives_checkpoint_resume(flops, tmp_path):
    state = TrainState(iteration=2, num_floating_point_operations_so_far=flops)
    path = tmp_path / "train_state.pt"
    torch.save(state.state_dict(), path)
    restored = TrainState()
    restored.load_state_dict(torch.load(path, weights_only=True))
    assert restored.iteration == 2
    if math.isnan(flops):
        assert math.isnan(restored.num_floating_point_operations_so_far)
    else:
        assert restored.num_floating_point_operations_so_far == flops


def test_checkpoint_comparison_accepts_unavailable_flops(run_config):
    # NaN is not equal to itself; compare the status without changing saved data.
    key = "num_floating_point_operations_so_far"
    original = {key: float("nan")}
    comparison = training.preprocess_common_state_dict(original)
    assert comparison[key] is None
    assert math.isnan(original[key])
    assert comparison == training.preprocess_common_state_dict({key: float("nan")})
    assert comparison != training.preprocess_common_state_dict({key: 0.0})
    assert training.preprocess_common_state_dict({key: 123.5}) == {key: 123.5}


@pytest.mark.parametrize("log_throughput", [False, True])
def test_logging_without_flops_continues(monkeypatch, run_config, log_throughput):
    run_config.logger.log_interval = 1
    run_config.logger.log_throughput = log_throughput
    run_config.logger.log_timers_to_tensorboard = True
    run_config.train.micro_batch_size = 1
    run_config.train.train_iters = 2
    writer = Mock()
    timers = Mock()
    timers.return_value.elapsed.return_value = 1.0
    one_logger = Mock()
    messages = []
    monkeypatch.setattr(training, "get_train_state", lambda: TrainState())
    monkeypatch.setattr(training, "get_timers", lambda: timers)
    monkeypatch.setattr(training, "get_tensorboard_writer", lambda: writer)
    monkeypatch.setattr(training, "get_num_microbatches", lambda: 1)
    monkeypatch.setattr(training, "one_logger_utils", one_logger)
    monkeypatch.setattr(training, "print_rank_last", messages.append)
    monkeypatch.setattr(training, "reduce_max_stat_across_model_parallel_group", lambda x, **kw: x)
    for getter in ("get_wandb_writer", "get_one_logger", "get_energy_monitor", "get_telemetry"):
        monkeypatch.setattr(training, getter, lambda: None)
    # Supplying NaN must not trigger another estimator call (None means not computed).
    monkeypatch.setattr(training, "num_floating_point_operations", Mock(side_effect=AssertionError))
    training.training_log(
        {},
        {},
        0.01,
        1,
        1.0,
        False,
        0,
        None,
        None,
        None,
        None,
        num_floating_point_operations_in_batch=float("nan"),
    )
    assert messages and "iteration" in messages[0]
    assert "TFLOP/s" not in messages[0]
    assert all(call.args[0] != "throughput" for call in writer.add_scalar.call_args_list)
    assert one_logger.track_e2e_metrics.call_args.args[0] is False


def test_checkpoint_metrics_omit_unavailable_flops(monkeypatch):
    logger = Mock()
    logger.get_context_manager.return_value = nullcontext()
    values = dict(
        iteration=2,
        train_duration=1.0,
        eval_duration=0.0,
        eval_iterations=0,
        total_flops=float("nan"),
        flops_so_far=float("nan"),
        consumed_train_samples=2,
        world_size=1,
        seq_length=8,
    )
    store = {"get_e2e_base_metrics": lambda: values, "save_checkpoint_count": 0}
    logger.store_get.side_effect = store.__getitem__
    logger.store_set.side_effect = store.__setitem__
    monkeypatch.setattr(one_logger_utils, "get_one_logger", lambda: logger)
    metrics = one_logger_utils.on_save_checkpoint_start(async_save=False)
    assert metrics["train_iterations_productive_end"] == 2
    assert "train_tflop_productive_end" not in metrics


@pytest.mark.parametrize("flops", [123.5, float("nan")], ids=["available", "unavailable"])
def test_e2e_metrics_keep_timing_when_flops_are_unavailable(monkeypatch, flops):
    logger = Mock()
    logger.get_context_manager.return_value = nullcontext()
    values = dict(
        iteration=2,
        train_duration=1.0,
        eval_duration=0.0,
        eval_iterations=0,
        total_flops=flops,
        flops_so_far=flops,
        consumed_train_samples=2,
        world_size=1,
        seq_length=8,
    )
    store = defaultdict(float, get_e2e_base_metrics=lambda: values)
    logger.store_get.side_effect = store.__getitem__
    logger.store_set.side_effect = store.__setitem__
    logger.store_has_key.side_effect = store.__contains__
    monkeypatch.setattr(one_logger_utils, "get_one_logger", lambda: logger)
    one_logger_utils.track_e2e_metrics(log_throughput=True, throughput=flops)
    metrics = logger.log_metrics.call_args.args[0]
    assert metrics["train_iterations"] == 2
    assert metrics["train_iterations_time_msecs_avg"] == 500
    assert ("train_tflop" in metrics) is math.isfinite(flops)
    assert all(math.isfinite(value) for value in metrics.values() if isinstance(value, float))


def test_missing_estimator_returns_unavailable():
    config = TransformerConfig(num_layers=1, hidden_size=16, num_attention_heads=2)
    model = make_hybrid_flops_test_chunk(config, [MegatronModule(config)], post_process=False)
    with pytest.warns(RuntimeWarning, match="FLOPs are unavailable"):
        result = training._hybrid_model_flops(
            [model], None, total_real_tokens_in_batch=7, seqlen_squared_sum_in_batch=49
        )
    assert math.isnan(result)


@pytest.mark.parametrize("error", [RuntimeError("broken layer"), ValueError("invalid shape")])
def test_real_estimator_errors_still_raise(error):
    model = Mock()
    model.estimate_flops.side_effect = error
    with pytest.raises(type(error), match=str(error)):
        training._hybrid_model_flops([model], None)
