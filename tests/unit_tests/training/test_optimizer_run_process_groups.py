# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""setup_model_and_optimizer on a process-group grid that parallel_state does not describe.

The run's collection splits the 8 ranks into two independent replicas: dense data parallelism
over 4 ranks, and expert parameters with EP=2 and expert data parallelism over 2 ranks.
parallel_state is never initialized, so any fallback to the global groups fails.
"""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn

from megatron.core.distributed import DistributedDataParallel, DistributedDataParallelConfig
from megatron.core.hyper_comm_grid import HyperCommGrid
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer.module import MegatronModule
from tests.unit_tests.test_utilities import Utils

pytestmark = pytest.mark.skipif(torch.cuda.device_count() < 8, reason="Requires 8 GPUs")


class _DenseAndExpertModel(MegatronModule):
    def __init__(self, config, pg_collection) -> None:
        super().__init__(config=config)
        self.pg_collection = pg_collection
        self.dense = nn.Linear(16, 16, bias=False)
        self.expert = nn.Linear(16, 16, bias=False)
        self.expert.weight.allreduce = False

    def forward(self, x):
        return self.expert(self.dense(x)).sum()


def _build_run_groups():
    grid = HyperCommGrid(
        [1, 1, 1, 2, 2, 2], ["tp", "cp", "pp", "ep", "edp", "replica"], backend="nccl"
    )
    dp = grid.create_pg(["ep", "edp"])
    expt_dp = grid.create_pg("edp")
    tp = grid.create_pg("tp")
    pp = grid.create_pg("pp")
    pg_collection = ProcessGroupCollection(
        tp=tp,
        cp=grid.create_pg("cp"),
        pp=pp,
        mp=grid.create_pg(["tp", "pp"]),
        ep=grid.create_pg("ep"),
        tp_ep_pp=grid.create_pg(["tp", "ep", "pp"]),
        dp=dp,
        dp_cp=dp,
        intra_dist_opt=dp,
        expt_dp=expt_dp,
    )
    return grid, pg_collection


def _owned_elements(optimizer):
    return sum(p.numel() for group in optimizer.optimizer.param_groups for p in group["params"])


def _local_grads(weights, x):
    dense, expert = (w.detach().clone().requires_grad_() for w in weights)
    (x @ dense.t() @ expert.t()).sum().backward()
    return dense.grad, expert.grad


def _same_on(group, tensor):
    gathered = [torch.empty_like(tensor) for _ in range(dist.get_world_size(group))]
    dist.all_gather(gathered, tensor, group=group)
    return all(torch.equal(gathered[0], t) for t in gathered[1:])


class TestOptimizerOnRunProcessGroups:
    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    def test_setup_and_step_use_only_run_groups(self, monkeypatch, run_config):
        from megatron.training import training

        Utils.initialize_distributed()  # torch.distributed only, no parallel_state
        grid, pg_collection = _build_run_groups()
        dp, expt_dp = pg_collection.dp, pg_collection.expt_dp

        run_config.ddp = DistributedDataParallelConfig(use_distributed_optimizer=True)
        run_config.optimizer.use_distributed_optimizer = True
        run_config.optimizer.lr = 0.1
        run_config.dist.use_gloo_process_groups = False
        args = SimpleNamespace(moe_use_upcycling=False, dump_param_to_param_group_map=None)
        monkeypatch.setattr(training, "get_args", lambda: args)
        monkeypatch.setattr(training, "get_timers", Mock())
        monkeypatch.setattr(training, "get_one_logger", lambda: None)
        monkeypatch.setattr(training, "get_train_state", Mock())
        monkeypatch.setattr(training, "get_optimizer_param_scheduler", Mock())
        monkeypatch.setattr(training, "has_nvidia_modelopt", False)
        monkeypatch.setattr(training, "get_num_microbatches", lambda: 1)
        monkeypatch.setattr(training, "get_current_global_batch_size", lambda: 1)

        torch.manual_seed(0)
        model, optimizer, _ = training.setup_model_and_optimizer(
            None,
            lambda config, pg_collection, **kwargs: _DenseAndExpertModel(config, pg_collection),
            cfg_container=run_config,
            pg_collection=pg_collection,
        )

        chunk = model[0]
        assert isinstance(chunk, DistributedDataParallel)
        dense_optimizer, expert_optimizer = optimizer.chained_optimizers
        assert dense_optimizer.data_parallel_group is dp
        assert expert_optimizer.data_parallel_group is expt_dp
        assert chunk.buffers[0].data_parallel_group is dp
        assert chunk.expert_parallel_buffers[0].data_parallel_group is expt_dp

        # Each element is owned by exactly one rank of its sharding group.
        for opt, group in ((dense_optimizer, dp), (expert_optimizer, expt_dp)):
            owned = torch.tensor([_owned_elements(opt)], device="cuda")
            dist.all_reduce(owned, group=group)
            assert owned.item() == 16 * 16

        # A distinct batch on every rank: gradients must be reduced within the run's groups only.
        unwrapped = chunk.module
        initial = [p.detach().clone() for p in (unwrapped.dense.weight, unwrapped.expert.weight)]
        x = torch.full((2, 16), float(dist.get_rank() + 1), device="cuda")
        chunk.zero_grad_buffer()
        optimizer.zero_grad()
        chunk(x).backward()
        chunk.finish_grad_sync()

        # DDP scales both dense and expert gradients by 1/|dp| and sums them over their own group.
        # Each rank's shard must hold that sum; an unreduced shard keeps only its local gradient.
        weights = (unwrapped.dense.weight, unwrapped.expert.weight)
        for weight, opt, group, local in zip(
            weights, (dense_optimizer, expert_optimizer), (dp, expt_dp), _local_grads(initial, x)
        ):
            dist.all_reduce(local, group=group)
            expected = local / dp.size()
            if weight in opt.model_param_gbuf_map:
                owned = opt._get_model_param_range_map(weight)["param"]
                torch.testing.assert_close(
                    weight.main_grad.view(-1)[owned.start : owned.end],
                    expected.view(-1)[owned.start : owned.end],
                )

        update_successful, _, _ = optimizer.step()
        assert update_successful

        dense_weight = unwrapped.dense.weight.detach()
        expert_weight = unwrapped.expert.weight.detach()
        assert not torch.equal(dense_weight, initial[0])
        assert _same_on(dp, dense_weight)
        assert _same_on(expt_dp, expert_weight)
        # The two replicas and the two expert-parallel ranks saw different data.
        assert not _same_on(None, dense_weight)
        assert not _same_on(pg_collection.ep, expert_weight)
        grid.destroy()
