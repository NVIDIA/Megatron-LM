# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""The training loop's statistics, stage checks and reductions use its process-group collection.

Every test builds a collection whose layout differs from the global grid (TP=PP=CP=1, DP=world)
and makes each read of the global parallel state raise, so a global read either fails the test
or selects ranks that change the result.
"""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest
import torch

from megatron.core import parallel_state
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.training import training
from megatron.training.config import ValidationConfig
from megatron.training.state import TrainState
from tests.unit_tests.test_utilities import Utils

_needs_4_ranks = pytest.mark.skipif(
    Utils.world_size < 4 or Utils.world_size % 4 != 0,
    reason="Requires a world size that is a multiple of 4",
)

_ACCESSOR_SUFFIXES = ("_group", "_groups", "_gloo", "_rank", "_ranks", "_world_size")


def _forbid_global_reads(monkeypatch, *modules):
    """Make every read of the global parallel state raise, also through names imported by name."""

    def _raise(*args, **kwargs):
        raise AssertionError("read the global parallel state")

    names = [
        name
        for name in dir(parallel_state)
        if name.startswith("get_") and name.endswith(_ACCESSOR_SUFFIXES)
    ]
    names += ["is_pipeline_first_stage", "is_pipeline_last_stage", "model_parallel_is_initialized"]
    for module in (parallel_state, *modules):
        for name in names:
            if hasattr(module, name):
                monkeypatch.setattr(module, name, _raise)
    monkeypatch.setattr(ProcessGroupCollection, "use_mpu_process_groups", classmethod(_raise))


# The groups of the running test, which the default_grid fixture destroys.
_created_groups = []


def _subgroup(rank_lists):
    """This rank's group from a partition of the world; every rank creates every group."""
    group, _ = torch.distributed.new_subgroups_by_enumeration(rank_lists)
    _created_groups.append(group)
    return group


def _pairs():
    """Neighboring ranks: [[0, 1], [2, 3], ...]."""
    return [[rank, rank + 1] for rank in range(0, Utils.world_size, 2)]


def _strided_pairs():
    """Ranks two apart within each block of four: [[0, 2], [1, 3], [4, 6], [5, 7], ...]."""
    return [
        [start + offset, start + offset + 2]
        for start in range(0, Utils.world_size, 4)
        for offset in (0, 1)
    ]


def _singletons():
    return [[rank] for rank in range(Utils.world_size)]


class _RunOnce:
    """A rerun state machine that runs the forward/backward body once."""

    def __init__(self):
        self._ran = False

    def should_run_forward_backward(self, data_iterator):
        run, self._ran = not self._ran, True
        return run


class TestTrainingLoopPgCollection:

    @pytest.fixture(autouse=True)
    def default_grid(self):
        # Set up before, and torn down after, the monkeypatched accessors.
        Utils.initialize_model_parallel()
        yield
        # Every rank finishes its collectives before any communicator goes away.
        torch.cuda.synchronize()
        torch.distributed.barrier()
        while _created_groups:
            torch.distributed.destroy_process_group(_created_groups.pop())
        Utils.destroy_model_parallel()

    @_needs_4_ranks
    def test_samples_seen_sum_over_the_collection_sample_group(self, monkeypatch, run_config):
        pg_collection = ProcessGroupCollection(
            pp=_subgroup(_singletons()), dp_gtp_remat=_subgroup(_pairs())
        )
        _forbid_global_reads(monkeypatch, training)

        losses_reduced = [{"_samples_seen": torch.tensor(3, device="cuda")}]
        samples_seen = training._get_samples_seen_in_iteration(
            losses_reduced, SimpleNamespace(), pg_collection
        )

        # Summed over the two ranks of the collection's group, not over the global DP group.
        assert samples_seen == 6

    def test_samples_seen_require_the_sample_group(self, monkeypatch, run_config):
        pg_collection = ProcessGroupCollection(pp=None)
        _forbid_global_reads(monkeypatch, training)

        losses_reduced = [{"_samples_seen": torch.tensor(3, device="cuda")}]
        with pytest.raises(ValueError, match="dp_gtp_remat"):
            training._get_samples_seen_in_iteration(
                losses_reduced, SimpleNamespace(), pg_collection
            )

    @_needs_4_ranks
    def test_data_parallel_world_size_follows_the_collection(self, monkeypatch):
        group = _subgroup(_pairs())
        _forbid_global_reads(monkeypatch, training)

        # The model settings of the run config; the sequence-shard count is derived there.
        transformer = SimpleNamespace(gtp_weight_remat_size=2, gtp_remat_num_sequence_shards=1)
        cfg = SimpleNamespace(model=SimpleNamespace(transformer=transformer))
        assert (
            training._get_data_parallel_world_size(ProcessGroupCollection(dp_gtp_remat=group), cfg)
            == 2
        )
        # Without the sample group, the weight replicas times the GTP weight-remat size.
        assert training._get_data_parallel_world_size(ProcessGroupCollection(dp=group), cfg) == 4
        transformer.gtp_remat_num_sequence_shards = 2
        with pytest.raises(ValueError, match="dp_gtp_remat"):
            training._get_data_parallel_world_size(ProcessGroupCollection(dp=group), cfg)

    @_needs_4_ranks
    @pytest.mark.parametrize("deduplicate_across_cp", [False, True])
    def test_full_dataset_length_reduces_over_the_collection(
        self, monkeypatch, run_config, deduplicate_across_cp
    ):
        sample_group, cp_sample_group = _subgroup(_pairs()), _subgroup(_strided_pairs())
        pg_collection = ProcessGroupCollection(
            dp_gtp_remat=sample_group, dp_cp_gtp_remat=cp_sample_group, mp=_subgroup(_singletons())
        )
        rank = torch.distributed.get_rank()
        provider = Mock(
            return_value=(SimpleNamespace(_dataloader=range(rank + 1)), None, None),
            supports_train_full_dataset=True,
        )
        args = SimpleNamespace(deduplicate_dataloader_across_context_parallel=deduplicate_across_cp)
        _forbid_global_reads(monkeypatch, training)

        sample_count = training._get_train_full_dataset_sample_count(
            args, provider, pg_collection=pg_collection
        )

        # A dataloader deduplicated across context parallelism is summed over those ranks too.
        summed_group = cp_sample_group if deduplicate_across_cp else sample_group
        assert sample_count == sum(
            peer + 1 for peer in torch.distributed.get_process_group_ranks(summed_group)
        )

    @_needs_4_ranks
    def test_full_validation_lengths_come_from_the_collection(self, monkeypatch, run_config):
        pg_collection = ProcessGroupCollection(tp=_subgroup(_pairs()))
        run_config.validation = ValidationConfig(
            eval_iters=[3, 4], full_validation=True, multiple_validation_sets=True
        )
        evaluated = []

        def evaluate(*args, eval_iters, **kwargs):
            evaluated.append(eval_iters)
            return {}, None, False

        sent = []
        broadcast = torch.distributed.broadcast

        def record_and_broadcast(tensor, *args, **kwargs):
            sent.append(tensor.tolist())
            return broadcast(tensor, *args, **kwargs)

        monkeypatch.setattr(training, "evaluate", evaluate)
        monkeypatch.setattr(training, "get_args", SimpleNamespace)
        monkeypatch.setattr(training, "get_train_state", TrainState)
        monkeypatch.setattr(training, "get_wandb_writer", lambda: None)
        monkeypatch.setattr(torch.distributed, "broadcast", record_and_broadcast)
        _forbid_global_reads(monkeypatch, training)

        training.evaluate_and_print_results(
            "prefix",
            None,
            [None, None],
            [SimpleNamespace(pg_collection=pg_collection)],
            0,
            None,
            None,
            write_to_tensorboard=False,
        )

        # World rank 0 broadcasts its lengths, so the result alone does not show which ranks
        # filled them in: only tensor-parallel rank 0 of the collection does.
        assert sent == [[3, 4] if pg_collection.tp.rank() == 0 else [0, 0]]
        assert evaluated == [3, 4]
        assert run_config.validation.eval_iters == [3, 4]

    def test_model_collection_precedes_the_run_collection(self, monkeypatch):
        model_pg_collection, run_pg_collection = ProcessGroupCollection(), ProcessGroupCollection()
        _forbid_global_reads(monkeypatch, training)

        assert (
            training._get_model_pg_collection(
                SimpleNamespace(pg_collection=model_pg_collection), run_pg_collection
            )
            is model_pg_collection
        )
        # A model without a collection runs on the run's single-grid collection.
        assert (
            training._get_model_pg_collection(
                SimpleNamespace(pg_collection=None), run_pg_collection
            )
            is run_pg_collection
        )

    def test_train_step_observes_tensor_metrics_on_the_run_collection(
        self, monkeypatch, run_config
    ):
        # The model carries no collection, so every read in train_step uses the run's.
        pg_collection = ProcessGroupCollection(mp=object(), pp=object(), dp_cp=object())
        model = [SimpleNamespace(force_all_reduce=False, zero_grad_buffer=lambda: None)]
        optimizer = SimpleNamespace(zero_grad=lambda: None, step=lambda: (True, 1.0, 0))
        args = SimpleNamespace(
            save_params_interval=None,
            save_activations_interval=None,
            save_tokens_per_expert_interval=None,
            save_wgrads_interval=None,
            save_dgrads_interval=None,
            seq_length=8,
            decoder_seq_length=None,
            vision_pretraining=False,
            qk_clip=False,
        )
        observed, counted = [], []

        class _Observer:
            def observe_forward_backward(self, pg_collection, **kwargs):
                observed.append(pg_collection)
                return nullcontext()

            def __call__(self, pg_collection, **kwargs):
                observed.append(pg_collection)

        class _RunOnceThroughOptimizer(_RunOnce):
            def should_checkpoint_and_exit(self):
                return False, False, 0

        monkeypatch.setattr(training, "get_args", lambda: args)
        monkeypatch.setattr(training, "get_timers", lambda: MagicMock())
        monkeypatch.setattr(training, "get_num_microbatches", lambda: 1)
        monkeypatch.setattr(training, "get_rerun_state_machine", _RunOnceThroughOptimizer)
        monkeypatch.setattr(training, "has_nvidia_modelopt", False)
        monkeypatch.setattr(training, "is_pp_last_stage", lambda group: False)
        monkeypatch.setattr(
            training,
            "_get_samples_seen_in_iteration",
            lambda losses_reduced, args, pg_collection: counted.append(pg_collection) or 1,
        )
        monkeypatch.setattr(
            training, "logical_and_across_model_parallel_group", lambda value, group: value
        )
        monkeypatch.setattr(
            training, "reduce_max_stat_across_model_parallel_group", lambda value, group: value
        )
        _forbid_global_reads(monkeypatch, training)

        training.train_step(
            forward_step_func=None,
            data_iterator=iter([]),
            model=model,
            optimizer=optimizer,
            opt_param_scheduler=MagicMock(),
            config=SimpleNamespace(barrier_with_L1_time=False, log_max_attention_logit=False),
            forward_backward_func=lambda **kwargs: [],
            iteration=0,
            pg_collection=pg_collection,
            tensor_metric_observer=_Observer(),
        )

        assert observed == [pg_collection, pg_collection]
        assert counted == [pg_collection]


def test_sample_sum_requires_the_collection_sample_group(monkeypatch):
    _forbid_global_reads(monkeypatch, training)

    with pytest.raises(ValueError, match="dp_gtp_remat"):
        training._reduce_sum_across_data_parallel_group(1.0, pg_collection=ProcessGroupCollection())


@pytest.mark.parametrize("num_microbatches", [None, 0])
def test_setup_rejects_a_batch_too_small_for_its_ranks(monkeypatch, run_config, num_microbatches):
    args = SimpleNamespace(logits_save_dir=None, logits_load_dir=None, moe_use_upcycling=False)
    run_config.validation.skip_train = True
    run_config.train.micro_batch_size = 1
    monkeypatch.setattr(training, "get_args", lambda: args)
    monkeypatch.setattr(training, "get_timers", Mock())
    monkeypatch.setattr(training, "get_one_logger", lambda: None)
    monkeypatch.setattr(training, "get_train_state", TrainState)
    monkeypatch.setattr(training, "has_nvidia_modelopt", False)
    monkeypatch.setattr(training, "is_gtp_remat_active", lambda args: False)
    monkeypatch.setattr(training, "get_model", Mock(return_value=[SimpleNamespace()]))
    monkeypatch.setattr(training, "report_memory", lambda *args, **kwargs: None)
    monkeypatch.setattr(training, "get_num_microbatches", lambda: num_microbatches)
    monkeypatch.setattr(training, "get_current_global_batch_size", lambda: 1)
    # The check sizes its message from the run config, not from the global grid.
    _forbid_global_reads(monkeypatch, training)

    with pytest.raises(ValueError, match="too small for"):
        training.setup_model_and_optimizer(
            None, lambda: None, cfg_container=run_config, pg_collection=ProcessGroupCollection()
        )
