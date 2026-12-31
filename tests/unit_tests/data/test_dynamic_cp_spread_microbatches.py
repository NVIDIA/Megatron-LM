# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Dynamic CP spreads the samples of a nearly empty last microbatch."""

from megatron.core.datasets.data_schedule import DefaultDynamicCPScheduler


def _scheduler(ranks, capacity=16):
    return DefaultDynamicCPScheduler(capacity, 1, ranks, None)


def _samples_per_rank(microbatches):
    return [[len(sample_ids) for sample_ids in ranks] for ranks in microbatches]


def test_last_microbatches_share_their_samples():
    # 4 ranks with 16 tokens each. Filling one microbatch after another leaves 4 of the
    # 20 samples for the last one: a quarter of what the ranks can hold.
    samples = [(sample_id, 4) for sample_id in range(20)]
    scheduler = _scheduler(4)
    packed = scheduler._pack_microbatches(samples, 4, scheduler.cp_group_sizes)
    assert _samples_per_rank(packed) == [[4] * 4, [1] * 4]
    microbatches = scheduler.get_groups_and_subsamples(samples)
    assert _samples_per_rank(microbatches) == [[3] * 4, [2] * 4]
    assert sorted(i for ranks in microbatches for ids in ranks for i in ids) == list(range(20))


def test_last_microbatch_over_half_full_is_left_alone():
    # 12 of 28 samples are left for the last microbatch: three quarters of the capacity.
    samples = [(sample_id, 4) for sample_id in range(28)]
    microbatches = _scheduler(4).get_groups_and_subsamples(samples)
    assert _samples_per_rank(microbatches) == [[4] * 4, [3] * 4]


def test_single_microbatch_is_left_alone():
    samples = [(sample_id, 4) for sample_id in range(4)]
    microbatches = _scheduler(4).get_groups_and_subsamples(samples)
    assert _samples_per_rank(microbatches) == [[1] * 4]


def test_long_samples_keep_their_cp_groups_when_the_tail_is_spread():
    # Sample 0 needs 2 ranks. Spreading the short samples must not split or drop it.
    samples = [(0, 30)] + [(sample_id, 4) for sample_id in range(1, 15)]
    microbatches = _scheduler(4).get_groups_and_subsamples(samples)
    assert sorted({i for ranks in microbatches for ids in ranks for i in ids}) == list(range(15))
    holders = [sum(0 in ids for ids in ranks) for ranks in microbatches]
    assert sorted(holders, reverse=True)[0] == 2 and sum(holders) == 2
    lengths = dict(samples)
    for ranks in microbatches:
        for ids in ranks:
            cp_size = sum(ids[0] in other for other in ranks)
            assert sum(lengths[i] for i in ids) <= 16 * cp_size
