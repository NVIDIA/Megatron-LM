# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""The training loop hands its process-group collection to the Megatron Core entry points.

A group that the training loop reads from the global grid instead of the collection is invisible
when the collection holds the global groups themselves. These tests therefore give the
collection distinct communicators over the same ranks, or a layout that differs from the global
grid, so that a global read changes which group is used.
"""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from megatron.core import parallel_state
from megatron.core.distributed import DistributedDataParallel, DistributedDataParallelConfig
from megatron.core.enums import ModelType
from megatron.core.pipeline_parallel.schedules import (
    forward_backward_no_pipelining,
    forward_backward_pipelining_with_interleaving,
    forward_backward_pipelining_without_interleaving,
)
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer import TransformerConfig
from megatron.core.transformer.module import MegatronModule
from megatron.training import global_vars, training
from megatron.training.arguments import parse_args
from megatron.training.models.dist_utils import _ddp_wrap
from tests.unit_tests.dist_checkpointing.utils import init_basic_mock_args
from tests.unit_tests.test_utilities import Utils

pytestmark = pytest.mark.skipif(
    Utils.world_size < 4 or Utils.world_size % 2 != 0, reason="Requires an even world of 4+ ranks"
)


class _TinyModel(MegatronModule):
    def __init__(self, config) -> None:
        super().__init__(config)
        self.linear = torch.nn.Linear(16, 16)


def _config():
    return TransformerConfig(num_layers=1, hidden_size=16, num_attention_heads=1, bf16=True)


# Groups the tests create outside parallel_state; teardown_method destroys them.
_test_groups = []


def _same_ranks(group):
    """A new communicator over the ranks of ``group``, destroyed when the test ends."""
    new_group = torch.distributed.new_group(ranks=torch.distributed.get_process_group_ranks(group))
    _test_groups.append(new_group)
    return new_group


class _OptimizerBuilt(Exception):
    """Stops setup_model_and_optimizer once it has built the optimizer."""


class TestTrainingPgCollection:

    def teardown_method(self, method):
        if _test_groups:
            # Every rank finishes its collectives before any communicator goes away.
            torch.cuda.synchronize()
            torch.distributed.barrier()
            while _test_groups:
                torch.distributed.destroy_process_group(_test_groups.pop())
        Utils.destroy_model_parallel()

    def test_setup_builds_the_optimizer_on_the_collection(self, monkeypatch, run_config):
        Utils.initialize_model_parallel()
        pg_collection = ProcessGroupCollection.use_mpu_process_groups()
        config = TransformerConfig(num_layers=1, hidden_size=16, num_attention_heads=1)
        model = DistributedDataParallel(
            config,
            DistributedDataParallelConfig(),
            _TinyModel(config).cuda(),
            pg_collection=pg_collection,
        )
        get_model = Mock(return_value=[model])
        # Stops setup_model_and_optimizer at the optimizer build.
        get_megatron_optimizer = Mock(side_effect=_OptimizerBuilt)
        monkeypatch.setattr(
            training,
            "get_args",
            lambda: SimpleNamespace(
                logits_save_dir=None, logits_load_dir=None, dump_param_to_param_group_map=None
            ),
        )
        monkeypatch.setattr(training, "get_timers", Mock())
        monkeypatch.setattr(training, "get_one_logger", lambda: None)
        monkeypatch.setattr(training, "has_nvidia_modelopt", False)
        monkeypatch.setattr(training, "is_gtp_remat_active", lambda args: False)
        monkeypatch.setattr(training, "get_model", get_model)
        monkeypatch.setattr(training, "get_megatron_optimizer", get_megatron_optimizer)

        with pytest.raises(_OptimizerBuilt):
            training.setup_model_and_optimizer(
                ModelType.encoder_or_decoder,
                Mock(),
                cfg_container=run_config,
                pg_collection=pg_collection,
            )

        # The model and the optimizer get the same collection; the optimizer takes its Gloo
        # groups from it (test_optimizer.py covers that part).
        assert get_model.call_args.kwargs["pg_collection"] is pg_collection
        assert get_megatron_optimizer.call_args.kwargs["pg_collection"] is pg_collection

    @pytest.mark.usefixtures("run_config")
    def test_get_model_wraps_ddp_with_the_given_collection(self, monkeypatch):
        Utils.initialize_model_parallel()
        args = init_basic_mock_args(parse_args(ignore_unknown_args=True), tp=1, pp=1, bf16=True)
        monkeypatch.setattr(global_vars, "_GLOBAL_ARGS", args)
        pg_collection = ProcessGroupCollection.use_mpu_process_groups()
        pg_collection.dp = _same_ranks(pg_collection.dp)
        pg_collection.dp_cp = _same_ranks(pg_collection.dp_cp)

        def model_provider(pre_process, post_process, config, pg_collection):
            return _TinyModel(config)

        model = training.get_model(model_provider, config=_config(), pg_collection=pg_collection)

        assert model[0].dp_group is pg_collection.dp
        assert model[0].dp_cp_group is pg_collection.dp_cp
        assert model[0].intra_dp_cp_group is pg_collection.dp_cp

    @pytest.mark.skipif(not training.HAVE_FSDP2, reason="Requires Torch FSDP2")
    @pytest.mark.parametrize("has_gtp_remat_fields", [True, False])
    def test_torch_fsdp2_shards_over_the_collection_dp_cp_group(self, has_gtp_remat_fields):
        Utils.initialize_model_parallel()
        dp_cp_group = _same_ranks(
            parallel_state.get_data_parallel_group(with_context_parallel=True)
        )
        if has_gtp_remat_fields:
            pg_collection = ProcessGroupCollection.use_mpu_process_groups()
            pg_collection.dp_cp_gtp_remat = dp_cp_group
        else:
            pg_collection = ProcessGroupCollection(dp_cp=dp_cp_group)
        ddp_config = DistributedDataParallelConfig()

        # get_model's wrapper and the model builders' wrapper.
        wrapped = training.wrap_model_chunks_with_ddp(
            [_TinyModel(_config()).cuda()],
            _config(),
            ddp_config,
            DP=training.torch_FSDP,
            pg_collection=pg_collection,
        )
        built = _ddp_wrap(
            [_TinyModel(_config()).cuda()],
            data_parallel_random_init=False,
            ddp_config=ddp_config,
            overlap_param_gather_with_optimizer_step=False,
            use_torch_fsdp2=True,
            pg_collection=pg_collection,
        )

        assert wrapped[0].process_group is dp_cp_group
        assert built[0].process_group is dp_cp_group

    def test_schedule_follows_the_collection_pipeline_group(self):
        # The global grid has no pipeline parallelism; the collection has two stages.
        Utils.initialize_model_parallel()
        pp_group, _ = torch.distributed.new_subgroups_by_enumeration(
            [[rank, rank + 1] for rank in range(0, Utils.world_size, 2)]
        )
        _test_groups.append(pp_group)
        pg_collection = ProcessGroupCollection(pp=pp_group)

        def schedule(vp_size):
            config = SimpleNamespace(virtual_pipeline_model_parallel_size=vp_size)
            return training._get_forward_backward_func(pg_collection, config)

        assert schedule(None) is forward_backward_pipelining_without_interleaving
        assert schedule(2) is forward_backward_pipelining_with_interleaving
        # Without a collection the global grid decides.
        assert training._get_forward_backward_func(None, None) is forward_backward_no_pipelining
