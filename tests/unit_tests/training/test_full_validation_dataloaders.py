# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Validation iterator construction with datasets owned only by TP rank zero."""

import pytest
import torch

from megatron.core import parallel_state
from megatron.core.datasets.utils import Split
from megatron.training import global_vars
from megatron.training.training import build_train_valid_test_data_iterators
from tests.unit_tests.test_utilities import Utils


@pytest.mark.parametrize("tp_size", [1, 2])
@pytest.mark.parametrize(
    "full_validation,multiple_validation_sets", [(False, False), (True, False), (True, True)]
)
def test_validation_iterators_on_dataset_and_non_dataset_tp_ranks(
    run_config, monkeypatch, tp_size, full_validation, multiple_validation_sets
):
    """All ranks can build iterators; only data owners compute full-validation lengths."""
    Utils.initialize_model_parallel(tp_size, 1)
    try:
        monkeypatch.setattr(global_vars, "_GLOBAL_TRAIN_STATE", None)
        global_vars._set_train_state()
        source = parallel_state.get_tensor_model_parallel_rank() == 0
        dp_size = parallel_state.get_data_parallel_world_size()
        dp_rank = parallel_state.get_data_parallel_rank()
        run_config.model.transformer.tensor_model_parallel_size = tp_size
        run_config.train.train_iters = 1
        run_config.train.train_samples = 4 * dp_size
        run_config.train.global_batch_size = dp_size
        run_config.train.micro_batch_size = 1
        run_config.validation.eval_iters = 2
        run_config.validation.eval_interval = 1
        run_config.validation.eval_global_batch_size = dp_size
        run_config.validation.eval_micro_batch_size = 1
        run_config.validation.full_validation = full_validation
        run_config.validation.multiple_validation_sets = multiple_validation_sets
        run_config.data.dataloader.dataloader_type = "single"
        run_config.data.dataloader.num_workers = 0
        run_config.data.dataloader.pin_memory = False

        def dataset(size, split):
            result = torch.utils.data.TensorDataset(torch.arange(size))
            result.split = split
            return result

        def provider(_):
            if not source:
                return None, ([None, None] if multiple_validation_sets else None), None
            # Unequal DP lengths exercise the MAX reduction, not just its single-rank case.
            valid = dataset(3 * dp_size + 1, Split.valid)
            if multiple_validation_sets:
                valid = [valid, dataset(5 * dp_size + 1, Split.valid)]
            return dataset(4 * dp_size, Split.train), valid, dataset(4 * dp_size, Split.test)

        provider.is_distributed = True
        train_iterator, valid_iterator, test_iterator = build_train_valid_test_data_iterators(
            provider
        )
        state = global_vars.get_train_state()
        assert (state.do_train, state.do_valid, state.do_test) == (True, True, True)

        if source:
            assert next(train_iterator)[0].item() == dp_rank
            assert next(test_iterator)[0].item() == dp_rank
            iterators = valid_iterator if multiple_validation_sets else [valid_iterator]
            assert [next(iterator)[0].item() for iterator in iterators] == [dp_rank] * len(
                iterators
            )
            expected = [4, 6] if multiple_validation_sets else (4 if full_validation else 2)
            assert run_config.validation.eval_iters == expected
        else:
            assert train_iterator is None
            assert test_iterator is None
            if multiple_validation_sets:
                assert valid_iterator == [None, None]
                assert run_config.validation.eval_iters == [None, None]
            else:
                assert valid_iterator is None
                # The evaluator later broadcasts the data owner's count to these ranks.
                assert run_config.validation.eval_iters == 2
    finally:
        Utils.destroy_model_parallel()
