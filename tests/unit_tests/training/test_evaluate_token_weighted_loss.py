# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Exercise evaluate's global token reduction without a GPU or distributed backend."""

from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from megatron.core.rerun_state_machine import RerunDataIterator, RerunMode
from megatron.training import training as training_mod
from megatron.training.recurrence import recurrence_forward_kwargs
from megatron.training.state import TrainState


@pytest.mark.parametrize("sft", [False, True])
@pytest.mark.parametrize("scheduled", [False, True])
@pytest.mark.parametrize("empty", [False, True])
def test_evaluate_weights_valid_tokens_across_batches_ranks_and_iterations(
    sft, scheduled, empty, run_config, monkeypatch
):
    monkeypatch.setattr("megatron.training.config.container.safe_get_world_size", lambda: 2)
    run_config.validation.eval_global_batch_size = 4
    run_config.validation.eval_micro_batch_size = 1
    run_config.validation.eval_iters = 2
    args = SimpleNamespace(
        modelopt_enabled=True,
        eval_global_batch_size=4,
        eval_micro_batch_size=1,
        data_parallel_size=2,
        gtp_weight_remat_size=1,
        cuda_graph_impl="none",
        moe_expert_rank_capacity_factor=None,
        seq_length=8,
        decoder_seq_length=None,
        eval_iters=2,
        empty_unused_memory_level=0,
        consumed_valid_samples=0,
        exit_duration_in_mins=None,
        sft=sft,
    )
    config = SimpleNamespace(sequence_packing_scheduler="default_dynamic_cp" if scheduled else None)
    groups = SimpleNamespace(pp=object(), dp_cp=object(), dp_cp_gtp_remat=object())
    train_state = TrainState()
    # Local token counts differ between microbatches and evaluation iterations.
    local = [[(2, 1), (36, 9)], [(8, 2), (0, 0)]]
    if scheduled:
        local = [local[0] + [(0, 0)], local[1][:1]]
    counts = [len(step) for step in local]
    losses = [
        [
            {"lm loss": torch.tensor([0.0, 0.0] if empty else pair, dtype=torch.float32)}
            for pair in step
        ]
        for step in local
    ]
    remote = iter([torch.tensor([0.0, 0.0] if empty else pair) for pair in [(42, 6), (12, 2)]])
    tensor = torch.tensor

    def cpu_tensor(*args, **kwargs):
        kwargs["device"] = "cpu"
        return tensor(*args, **kwargs)

    def reduce(value, group=None):
        assert group is groups.dp_cp_gtp_remat
        value.add_(next(remote))

    forward_backward = mock.Mock(side_effect=losses)
    model = mock.Mock()

    def distillation(model, *, seq_length, micro_batch_size, decoder_seq_length):
        assert seq_length == run_config.model.transformer.max_seq_length_per_sample
        assert micro_batch_size == 1
        assert decoder_seq_length is None
        return None

    with (
        mock.patch.object(training_mod, "get_args", return_value=args),
        mock.patch.object(training_mod, "get_train_state", return_value=train_state),
        mock.patch.object(training_mod, "get_timers", return_value=mock.MagicMock()),
        mock.patch.object(training_mod, "get_rerun_state_machine", return_value=mock.Mock()),
        mock.patch.object(training_mod, "get_forward_backward_func", return_value=forward_backward),
        mock.patch.object(training_mod, "get_attr_wrapped_model", return_value=groups),
        mock.patch.object(training_mod, "is_pp_last_stage", return_value=True),
        mock.patch.object(training_mod, "has_nvidia_modelopt", True),
        mock.patch.object(training_mod, "is_distillation_model", return_value=True, create=True),
        mock.patch.object(
            training_mod, "get_tensor_shapes_adjust_fn_for_distillation", distillation, create=True
        ),
        mock.patch.object(training_mod, "ft_integration"),
        mock.patch.object(training_mod, "_otel_managed_span", return_value=mock.MagicMock()),
        mock.patch.object(
            training_mod,
            "wrap_data_iterator",
            side_effect=[(iter([]), count, 0, 0) for count in counts],
        ),
        mock.patch.object(torch, "tensor", side_effect=cpu_tensor),
        mock.patch.object(torch.distributed, "all_reduce", side_effect=reduce) as all_reduce,
    ):
        result, _, exited = training_mod.evaluate(
            lambda *a, **kw: None, iter([]), [model], None, config
        )

    # (2 + 36 + 8 + 42 + 12) / (1 + 9 + 2 + 6 + 2) == 5, not mean of means.
    torch.testing.assert_close(result["lm loss"], tensor(0.0 if empty else 5.0))
    assert all_reduce.call_count == 2
    assert [call.kwargs["num_microbatches"] for call in forward_backward.call_args_list] == counts
    assert train_state.consumed_valid_samples == 8
    assert not exited
    model.eval.assert_called_once()
    model.train.assert_called_once()


@pytest.mark.parametrize("scheduled", [False, True])
def test_evaluate_loop_sweep_replays_batches_and_counts_samples_once(
    monkeypatch, run_config, scheduled
):
    run_config.validation.eval_n_loops = [1, 4]
    run_config.validation.eval_iters = 2
    run_config.validation.eval_global_batch_size = 2
    run_config.validation.eval_micro_batch_size = 1
    policy = SimpleNamespace(
        transformer=run_config.model.transformer,
        hybrid_layer_pattern=":*-:",
        n_loops_distribution="1:1,3:1",
        resample_loops_per_microbatch=True,
        inference_n_loops=2,
    )
    run_config.model = policy
    monkeypatch.setattr("megatron.training.config.container.safe_get_world_size", lambda: 1)
    groups = SimpleNamespace(pp=object(), dp_cp=object())
    train_state = TrainState()
    config = SimpleNamespace(sequence_packing_scheduler="dp_balanced" if scheduled else None)
    model = torch.nn.Module()
    batches = [{"sample": sample} for sample in (2, 4, 6, 8, 10)]
    data_iterator = RerunDataIterator(iter(batches))
    rerun_state_machine = mock.Mock()
    rerun_state_machine.get_mode.return_value = RerunMode.DISABLED
    traces = []
    tensor = torch.tensor

    def pack_batch(iterator, config, count, **kwargs):
        samples = [next(iterator) for _ in range(count)]
        return RerunDataIterator(iter(samples)), count, 0, 0

    def forward_step(iterator, model):
        depth = recurrence_forward_kwargs(policy, training=model.training)["n_loops"]
        sample = next(iterator).pop("sample")  # Stock batch preparation mutates dicts, too.
        traces.append((depth, sample))
        return {"lm loss": tensor([sample * depth, 1.0])}

    def forward_backward(forward_step_func, data_iterator, model, num_microbatches, **kwargs):
        return [forward_step_func(data_iterator, model[0]) for _ in range(num_microbatches)]

    def cpu_tensor(*args, **kwargs):
        kwargs["device"] = "cpu"
        return tensor(*args, **kwargs)

    with (
        mock.patch.object(training_mod, "get_args", return_value=SimpleNamespace()),
        mock.patch.object(training_mod, "get_train_state", return_value=train_state),
        mock.patch.object(training_mod, "get_timers", return_value=mock.MagicMock()),
        mock.patch.object(
            training_mod, "get_rerun_state_machine", return_value=rerun_state_machine
        ),
        mock.patch(
            "megatron.core.rerun_state_machine.get_rerun_state_machine",
            return_value=rerun_state_machine,
        ),
        mock.patch.object(training_mod, "get_forward_backward_func", return_value=forward_backward),
        mock.patch.object(training_mod, "get_attr_wrapped_model", return_value=groups),
        mock.patch.object(training_mod, "is_pp_last_stage", return_value=True),
        mock.patch.object(training_mod, "has_nvidia_modelopt", False),
        mock.patch.object(training_mod, "ft_integration"),
        mock.patch.object(training_mod, "_otel_managed_span", return_value=mock.MagicMock()),
        mock.patch.object(training_mod, "wrap_data_iterator", side_effect=pack_batch) as pack,
        mock.patch.object(torch, "tensor", side_effect=cpu_tensor),
        mock.patch.object(torch.distributed, "all_reduce"),
    ):
        losses, _, exited = training_mod.evaluate(
            forward_step, data_iterator, [model], None, config
        )

    assert not exited
    assert traces == [(1, 2), (1, 4), (4, 2), (4, 4), (1, 6), (1, 8), (4, 6), (4, 8)]
    assert losses == {"lm loss [loops=1]": tensor(5.0), "lm loss [loops=4]": tensor(20.0)}
    assert train_state.consumed_valid_samples == 4
    assert next(data_iterator) == {"sample": 10}
    assert pack.call_count == (2 if scheduled else 0)
    assert model.training
    assert recurrence_forward_kwargs(policy, training=False) == {"n_loops": 2}
