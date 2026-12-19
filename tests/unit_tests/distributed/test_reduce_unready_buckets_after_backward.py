# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

import logging
from types import SimpleNamespace

import pytest
import torch

from megatron.core.distributed import DistributedDataParallelConfig
from megatron.core.distributed.param_and_grad_buffer import (
    _ParamAndGradBucketGroup,
    link_grad_sync_order,
)


class _Handle:
    def wait(self):
        pass


class _Rank:
    """The bucket groups of one rank's model: six parameters registered in order, in three bucket
    groups of two, listed as DistributedDataParallel lists them (last parameters first). Records
    the order in which their reductions start, and whether the hooks or finish_grad_sync start
    them."""

    def __init__(self, reduce_unready, groups=((4, 5), (2, 3), (0, 1))):
        self.params = [torch.nn.Parameter(torch.zeros(1)) for _ in range(6)]
        config = DistributedDataParallelConfig(
            overlap_grad_reduce=True, reduce_unready_buckets_after_backward=reduce_unready
        )
        self.started = []
        self.phase = None
        self.groups = []
        for bucket_id, indices in enumerate(groups):
            group = object.__new__(_ParamAndGradBucketGroup)
            group.ddp_config = config
            group.params = {self.params[i] for i in indices}
            bucket = SimpleNamespace(bucket_id=bucket_id, params_with_extra_main_grads=[])
            group.buckets = [bucket]
            group.param_to_bucket = {param: bucket for param in group.params}
            group.golden_per_param_grad_ready_counts = {}
            group.per_param_grad_ready_counts = {}
            group.is_first_batch = True
            group.is_last_microbatch = True
            group.grad_reduce_started = False
            group.grad_reduce_finished = False
            group.grad_reduce_handle = None
            group.param_gather_dispatched = False
            group.previous_grad_sync_bucket_group = None
            group.next_grad_sync_bucket_group = None
            group.reduce_after_backward_logged = False
            group.start_grad_sync = self._start(group)
            self.groups.append(group)
        if reduce_unready:
            link_grad_sync_order(self.groups, self.params)
        self.group_of = {param: group for group in self.groups for param in group.params}

    def _start(self, group):
        def start_grad_sync(force_all_reduce=False):
            group.grad_reduce_started = True
            group.grad_reduce_handle = _Handle()
            self.started.append((group.buckets[0].bucket_id, self.phase))

        return start_grad_sync

    def step(self, hook_order):
        """One step whose last microbatch runs the gradient hooks of `hook_order`, by index."""
        self.started = []
        for group in self.groups:
            group.reset()
        self.phase = "hooks"
        for i in hook_order:
            self.group_of[self.params[i]].register_grad_ready(self.params[i])
        self.phase = "finish"
        for group in self.groups:
            group.finish_grad_sync()
        return self.started


ALL = [5, 4, 3, 2, 1, 0]


def test_every_rank_starts_the_bucket_groups_in_one_order(caplog):
    full, partial = _Rank(reduce_unready=True), _Rank(reduce_unready=True)
    full.step(ALL)
    partial.step(ALL)

    # Parameter 3 gets no gradient on the second rank: its bucket group, and the one after it
    # whose hooks are done, start after the backward pass.
    with caplog.at_level(logging.WARNING):
        assert full.step(ALL) == [(0, "hooks"), (1, "hooks"), (2, "hooks")]
        assert partial.step([5, 4, 2, 1, 0]) == [(0, "hooks"), (1, "finish"), (2, "finish")]
        assert partial.step([5, 4, 2, 1, 0]) == [(0, "hooks"), (1, "finish"), (2, "finish")]
    logged = [record.getMessage() for record in caplog.records]
    assert len(logged) == 2
    assert "buckets [1]" in logged[0] and "buckets [2]" in logged[1]

    assert partial.step(ALL) == [(0, "hooks"), (1, "hooks"), (2, "hooks")]


def test_without_the_option_a_bucket_its_hooks_did_not_start_raises():
    rank = _Rank(reduce_unready=False)
    rank.step(ALL)
    with pytest.raises(RuntimeError, match="reduce_unready_buckets_after_backward"):
        rank.step([5, 4, 2, 1, 0])


def test_a_bucket_group_whose_hooks_finish_first_waits_for_its_predecessor():
    rank = _Rank(reduce_unready=True)
    rank.step(ALL)
    # The hooks of the second bucket group run before those of the first: it starts right after
    # the first one, still from the hooks.
    assert rank.step([3, 2, 5, 4, 1, 0]) == [(0, "hooks"), (1, "hooks"), (2, "hooks")]
    assert rank.step([3, 2, 1, 0, 5]) == [(0, "finish"), (1, "finish"), (2, "finish")]


def test_a_parameter_without_gradient_in_the_first_step(caplog):
    with pytest.raises(RuntimeError, match="1 of the 2 parameters"):
        rank = _Rank(reduce_unready=False)
        rank.step([5, 4, 3, 2, 0])
        rank.step(ALL)

    rank = _Rank(reduce_unready=True)
    assert rank.step([5, 4, 3, 2, 0]) == [(0, "finish"), (1, "finish"), (2, "finish")]
    # Parameter 1 has no count yet, so its bucket group starts after the backward pass, and the
    # next step records its count.
    assert rank.step(ALL) == [(0, "hooks"), (1, "hooks"), (2, "finish")]
    assert rank.step(ALL) == [(0, "hooks"), (1, "hooks"), (2, "hooks")]
    golden = rank.groups[2].golden_per_param_grad_ready_counts
    assert golden == {rank.params[0]: 1, rank.params[1]: 1}


@pytest.mark.parametrize("reduce_unready", [False, True])
def test_a_hook_running_more_often_than_its_count_raises(reduce_unready):
    rank = _Rank(reduce_unready=reduce_unready)
    rank.step(ALL)
    with pytest.raises(RuntimeError, match="ran 2 times"):
        rank.step([5, 5, 4, 3, 2, 1, 0])


def test_the_order_follows_the_first_registered_parameter_of_each_group():
    # Dense and expert bucket groups of one instance interleave by registration.
    rank = _Rank(reduce_unready=True, groups=((1, 5), (3, 4), (0, 2)))
    first, second, third = rank.groups
    assert (second.previous_grad_sync_bucket_group, second.next_grad_sync_bucket_group) == (
        None,
        first,
    )
    assert (first.previous_grad_sync_bucket_group, first.next_grad_sync_bucket_group) == (
        second,
        third,
    )
    assert (third.previous_grad_sync_bucket_group, third.next_grad_sync_bucket_group) == (
        first,
        None,
    )
