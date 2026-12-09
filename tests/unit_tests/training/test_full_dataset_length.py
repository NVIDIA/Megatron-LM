# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from megatron.core import parallel_state
from megatron.training import training
from megatron.training.training import _reduce_sum_across_data_parallel_group
from megatron.training.utils import reduce_max_stat_across_model_parallel_group
from tests.unit_tests.test_utilities import Utils


def test_cp_deduplicated_dataloader_length_reaches_every_rank():
    Utils.initialize_model_parallel(tensor_model_parallel_size=2, context_parallel_size=2)

    # Match the CP-deduplicated multimodal loader: TP=0/CP=0 owns one
    # data-parallel shard length, and every other model-parallel rank has None.
    shard_length = (
        10.0
        if parallel_state.get_tensor_model_parallel_rank() == 0
        and parallel_state.get_context_parallel_rank() == 0
        else None
    )
    total_length = _reduce_sum_across_data_parallel_group(shard_length, with_context_parallel=True)
    total_length = reduce_max_stat_across_model_parallel_group(total_length)

    expected_length = 10.0 * parallel_state.get_data_parallel_world_size()
    assert total_length == expected_length

    Utils.destroy_model_parallel()


@pytest.mark.parametrize("iteration", [None, 0, 100])
@pytest.mark.parametrize("owns_data", [False, True])
def test_length_probe_preserves_iteration_and_skips_restore(
    monkeypatch, iteration, owns_data, run_config
):
    args = SimpleNamespace(
        train_iters=None, train_samples=None, deduplicate_dataloader_across_context_parallel=True
    )
    if iteration is not None:
        args.iteration = iteration
    before = vars(args).copy()
    iterator = SimpleNamespace(_dataloader=range(42)) if owns_data else None
    provider = Mock(return_value=(iterator, None, None), supports_train_full_dataset=True)
    reduce_sum = Mock(return_value=84 if owns_data else None)
    reduce_max = Mock(return_value=84)
    monkeypatch.setattr(training, "_reduce_sum_across_data_parallel_group", reduce_sum)
    monkeypatch.setattr(training, "reduce_max_stat_across_model_parallel_group", reduce_max)

    assert training._get_train_full_dataset_sample_count(args, provider) == 84
    assert vars(args) == before
    provider.assert_called_once_with(None, restore_dataloader_state=False)
    reduce_sum.assert_called_once_with(42 if owns_data else None, with_context_parallel=True)
    reduce_max.assert_called_once_with(84 if owns_data else None)


@pytest.mark.parametrize("field", ["train_iters", "train_samples"])
def test_length_probe_rejects_explicit_horizon(field, run_config):
    args = SimpleNamespace(train_iters=None, train_samples=None)
    setattr(run_config.train, field, 10)
    provider = Mock(supports_train_full_dataset=True)
    with pytest.raises(ValueError, match="cannot be combined"):
        training._get_train_full_dataset_sample_count(args, provider)
    provider.assert_not_called()


def test_length_probe_rejects_provider_without_opt_in(run_config):
    provider = Mock(supports_train_full_dataset=False)
    with pytest.raises(ValueError, match="supports_train_full_dataset"):
        training._get_train_full_dataset_sample_count(SimpleNamespace(), provider)
    provider.assert_not_called()


@pytest.mark.parametrize("owns_data", [True, False])
def test_windowed_full_validation_steps_reach_empty_pipeline_stages(owns_data, monkeypatch):
    # Each virtual stage holds one iterator per validation set. A non-reader has no local counts.
    first = SimpleNamespace(num_eval_iters=2) if owns_data else None
    second = SimpleNamespace(num_eval_iters=5) if owns_data else None
    stages = [None, [first, second] if owns_data else None]
    tensor = torch.tensor

    def reduce_counts(counts, op):
        assert op == torch.distributed.ReduceOp.MAX
        if counts.numel() == 1:
            assert counts.item() == (2 if owns_data else 0)
            counts.fill_(2)
            return
        assert counts.tolist() == ([2, 5] if owns_data else [0, 0])
        counts.copy_(tensor([2, 5]))

    monkeypatch.setattr(
        torch, "tensor", lambda values, **kw: tensor(values, **{**kw, "device": "cpu"})
    )
    monkeypatch.setattr(torch.distributed, "all_reduce", reduce_counts)
    iterators, steps = training._get_windowed_validation_iterators(
        stages, multiple_validation_sets=True, virtual_pipeline=True
    )
    assert iterators == [[None, first], [None, second]]
    assert steps == [2, 5]


def test_full_windowed_pass_preserves_test_iteration_budget(run_config, monkeypatch):
    run_config.validation.full_validation = True
    run_config.validation.eval_iters = 5
    run_config.data.dataset = SimpleNamespace(windowed_validation=True)

    # Four microbatches correspond to two complete global evaluation steps.
    class ValidationLoader(list):
        batch_sampler = SimpleNamespace(num_global_batches=2)

    validation_loader = ValidationLoader(range(4))
    monkeypatch.setattr(
        training,
        "build_train_valid_test_data_loaders",
        lambda *args, **kwargs: (None, [validation_loader], [0]),
    )
    _, validation_iterator, test_iterator = training.build_train_valid_test_data_iterators(None)
    evaluate = Mock(return_value=({}, None, False))
    monkeypatch.setattr(training, "evaluate", evaluate)
    monkeypatch.setattr(training, "get_train_state", Mock())
    monkeypatch.setattr(training, "get_wandb_writer", lambda: None)
    tensor = torch.tensor
    monkeypatch.setattr(
        torch, "tensor", lambda values, **kw: tensor(values, **{**kw, "device": "cpu"})
    )
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda *args, **kwargs: None)

    for iterator, is_test in [(validation_iterator, False), (test_iterator, True)]:
        training.evaluate_and_print_results(
            "end", None, iterator, [], 1, None, None, write_to_tensorboard=False, is_test=is_test
        )
    assert [call.args[1] for call in evaluate.call_args_list] == [
        validation_iterator,
        test_iterator,
    ]
    assert [call.kwargs["eval_iters"] for call in evaluate.call_args_list] == [2, 5]
    assert run_config.validation.eval_iters == 5
