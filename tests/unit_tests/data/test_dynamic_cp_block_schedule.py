# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Dynamic CP scheduling by blocks of the DPxCP domain."""

import random
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from megatron.core.context_parallel.groups import get_dynamic_context_parallel_layout
from megatron.core.datasets.data_schedule import (
    DefaultDynamicCPScheduler,
    get_batch_on_this_rank_for_sequence_packing,
    wrap_data_iterator,
)
from megatron.core.datasets.data_schedule_utils import get_packed_sequence_length
from megatron.core.process_groups_config import ProcessGroupCollection
from tests.unit_tests.test_utilities import Utils


def _scheduler(ranks, block, capacity=16, **kwargs):
    return DefaultDynamicCPScheduler(
        capacity,
        1,
        ranks,
        None,
        block_size=block,
        block_group=SimpleNamespace(size=lambda: block),
        **kwargs,
    )


@pytest.mark.parametrize(
    "total,min_size,max_size,block,expected",
    [
        (16, 1, None, None, ([1, 2, 4, 8, 16], 16)),
        (16, 2, None, 4, ([2, 4], 4)),
        (16, 2, 4, 4, ([2, 4], 4)),
        (16, 1, 8, None, ([1, 2, 4, 8], 16)),
        (12, 1, None, 4, ([1, 2, 4], 4)),
        (16, 1, None, 3, "dynamic_context_parallel_block_size=3 is not a valid group size"),
        (12, 1, 8, None, "max_dynamic_context_parallel_size=8 is not a valid group size"),
        (16, 1, 4, 8, "to equal max_dynamic_context_parallel_size"),
        (16, 1, 8, 4, "to equal max_dynamic_context_parallel_size"),
        (16, 4, None, 2, "Dynamic CP requires min_dynamic_context_parallel_size"),
    ],
)
def test_runtime_cp_sizes_and_block_size(total, min_size, max_size, block, expected):
    if isinstance(expected, str):
        with pytest.raises(ValueError, match=expected):
            get_dynamic_context_parallel_layout(total, min_size, max_size, block)
    else:
        assert get_dynamic_context_parallel_layout(total, min_size, max_size, block) == expected


def test_block_packs_its_own_samples_in_cp_groups_inside_the_block():
    # A block of 4 ranks with 16 tokens each. Sample 0 needs all 4 ranks; the others fit one.
    scheduler = _scheduler(8, 4)
    microbatches = scheduler.schedule_block([(0, 60), (1, 16), (2, 16), (3, 8), (4, 8)])
    assert microbatches[0] == [[0]] * 4
    assert {i for ranks in microbatches[1:] for ids in ranks for i in ids} == {1, 2, 3, 4}
    assert scheduler.get_rank_microbatches(microbatches, 0, len(microbatches))[1][0] == 4


def test_sample_longer_than_a_block_is_rejected():
    # 2 ranks of 16 tokens hold 32; a CP group cannot reach into the next block.
    scheduler = _scheduler(8, 2)
    with pytest.raises(ValueError, match="does not fit a scheduling block"):
        scheduler.schedule_block([(0, 33), (1, 4)])
    assert scheduler.schedule_block([(0, 32)]) == [[[0], [0]]]


def test_block_out_of_samples_runs_filler_microbatches():
    # A block that loaded nothing still runs the microbatches the other blocks need.
    scheduler = _scheduler(4, 2)
    assert scheduler.schedule_block([]) == []
    assert scheduler.get_rank_microbatches([], 1, 2) == ([[-1], [-1]], [1, 1])


def test_block_spreads_its_last_microbatch_over_the_schedule():
    # A block of 2 ranks packs its four samples into one microbatch. The schedule has
    # two, so the block runs two samples in each instead of a filler in the second.
    scheduler = _scheduler(4, 2)
    lengths = {sample_id: 4 for sample_id in range(4)}
    own_microbatches = scheduler._pack_microbatches(list(lengths.items()), 2, (1, 2))
    assert [[len(sample_ids) for sample_ids in ranks] for ranks in own_microbatches] == [[2, 2]]
    spread = scheduler._spread_microbatches(own_microbatches, lengths, 2, (1, 2), 2)
    assert [[len(sample_ids) for sample_ids in ranks] for ranks in spread] == [[1, 1], [1, 1]]
    assert sorted(i for ranks in spread for ids in ranks for i in ids) == [0, 1, 2, 3]
    sample_ids, cp_sizes = scheduler.get_rank_microbatches(spread, 0, 2)
    assert cp_sizes == [1, 1] and [-1] not in sample_ids

    # One sample cannot be shared: the second microbatch stays a filler.
    own_microbatches = scheduler._pack_microbatches([(0, 4)], 2, (1, 2))
    spread = scheduler._spread_microbatches(own_microbatches, {0: 4}, 2, (1, 2), 2)
    assert spread == own_microbatches
    assert scheduler.get_rank_microbatches(spread, 0, 2) == ([[0], [-1]], [2, 1])


def test_block_schedule_gives_every_sample_one_aligned_cp_group_within_capacity():
    ranks, block, capacity = 32, 8, 64
    generator = random.Random(0)
    # Two samples need all 8 ranks of their block; no CP group may exceed the block.
    lengths = [500, 400] + [generator.randrange(8, 300) for _ in range(94)]
    scheduler = _scheduler(ranks, block, capacity, cp_group_sizes=(1, 2, 4, 8), pad_sequences=True)
    # Sample i was loaded in block i % 4.
    schedules = [
        scheduler.schedule_block(
            [(i, length) for i, length in enumerate(lengths) if i % 4 == index]
        )
        for index in range(ranks // block)
    ]
    count = max(len(schedule) for schedule in schedules)
    per_rank = [
        scheduler.get_rank_microbatches(schedules[rank // block], rank % block, count)
        for rank in range(ranks)
    ]

    seen = []
    for index in range(count):
        rank = 0
        while rank < ranks:
            sample_ids, cp_size = per_rank[rank][0][index], per_rank[rank][1][index]
            # A CP group is an aligned run of ranks that agree on its samples and size.
            assert rank % cp_size == 0
            for member in range(rank, rank + cp_size):
                assert per_rank[member][0][index] == sample_ids
                assert per_rank[member][1][index] == cp_size
            if sample_ids != [-1]:
                # Every sample runs in the block that loaded it.
                assert {sample_id % 4 for sample_id in sample_ids} == {rank // block}
                seen.extend(sample_ids)
                tokens = sum(
                    get_packed_sequence_length(lengths[sample_id], cp_size, True)
                    for sample_id in sample_ids
                )
                assert tokens <= cp_size * capacity
            rank += cp_size
    assert sorted(seen) == list(range(len(lengths)))
    assert max(cp_size for _, cp_sizes in per_rank for cp_size in cp_sizes) == 8


@pytest.mark.parametrize(
    "gtp_remat_size,sparse,cp_size",
    [(1, False, 1), (2, False, 1), (2, True, 1), (1, False, 2), (2, True, 2)],
)
def test_block_schedule_delivers_every_token_once(gtp_remat_size, sparse, cp_size):
    """Schedule by blocks of 2 ranks, reroute inside the block, and slice for CP on real groups.

    The sparse batch is two samples on rank 0: some block has no sample of its own to run.
    With a static CP size of 2, both ranks of a pair load the same samples.
    """
    Utils.initialize_distributed()
    world = dist.get_world_size()
    if world < 4 or world % 4:
        pytest.skip("Requires a world size divisible by 4")
    Utils.initialize_model_parallel(
        gtp_remat_size=gtp_remat_size,
        context_parallel_size=cp_size,
        dynamic_context_parallel=True,
        dynamic_context_parallel_block_size=2,
        create_gloo_process_groups=False,
    )
    try:
        pg = ProcessGroupCollection.use_mpu_process_groups()
        domain = pg.dp_cp_gtp_remat or pg.dp_cp
        rank = domain.rank()
        assert set(pg.dynamic_cp) == {1, 2}
        config = SimpleNamespace(
            sequence_packing_scheduler='default_dynamic_cp',
            min_dynamic_context_parallel_size=1,
            dynamic_context_parallel_block_size=2,
            max_seqlen_per_dp_cp_rank=32,
            virtual_pipeline_model_parallel_size=None,
            pipeline_model_parallel_layout=None,
            mtp_num_layers=None,
            sequence_parallel=False,
        )

        def lengths(owner):
            # Rank 0 loads one sample that needs both ranks of its block.
            if sparse:
                return [56, 8] if owner == 0 else []
            return [56 if owner == 0 and i == 0 else 8 * (1 + (owner + i) % 4) for i in range(3)]

        samples = []
        owner = rank // cp_size
        for i, length in enumerate(lengths(owner)):
            value = 100 * (owner + 1) + i
            samples.append(
                {
                    'tokens': torch.full((length,), value, dtype=torch.int64, device='cuda'),
                    'labels': torch.full((length,), value, dtype=torch.int64, device='cuda'),
                    'loss_mask': torch.ones(length, device='cuda'),
                    'position_ids': torch.arange(length, device='cuda'),
                    'original_seq_len': torch.tensor([length], device='cuda'),
                    'padded_seq_len': torch.tensor([length], device='cuda'),
                }
            )
        iterator, count, _, _ = wrap_data_iterator(iter([samples]), config, 1, pg_collection=pg)

        # Per rank: supervised tokens, their labels summed, input tokens summed, and
        # microbatches without a supervised token.
        totals = torch.zeros(4, dtype=torch.float64, device='cuda')
        largest_cp = torch.zeros(1, dtype=torch.int32, device='cuda')
        for _ in range(count):
            tokens, labels, loss_mask, _, _, packed_seq_params, _ = (
                get_batch_on_this_rank_for_sequence_packing(
                    iterator, dynamic_cp=True, pg_collection=pg, config=config
                )
            )
            assert tokens.shape[1] <= 32
            totals += torch.stack(
                (
                    loss_mask.sum().double(),
                    (labels * loss_mask).sum().double(),
                    tokens.sum().double(),
                    (loss_mask.sum() == 0).double(),
                )
            )
            largest_cp.fill_(max(int(largest_cp), packed_seq_params.local_cp_size))
        dist.all_reduce(totals, group=domain)
        dist.all_reduce(largest_cp, op=dist.ReduceOp.MAX, group=domain)

        expected_tokens = expected_sum = 0
        for owner in range(domain.size() // cp_size):
            for i, length in enumerate(lengths(owner)):
                expected_tokens += length
                expected_sum += length * (100 * (owner + 1) + i)
        assert totals[:3].tolist() == [expected_tokens, expected_sum, expected_sum]
        if sparse:
            assert totals[3].item() > 0
        assert largest_cp.item() == 2
    finally:
        Utils.destroy_model_parallel()
