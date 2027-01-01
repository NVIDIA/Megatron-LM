# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""
Tests for Megatron-FSDP parameter grouping by chunk size factor.

A bucket is padded to a multiple of data_parallel_world_size * chunk_size_factor so that every
DP-Shard slice of it holds a whole number of parameter rows. Parameters whose row sizes cannot
share one factor therefore have to be split into separate groups: folding them into a single
group means the factor, and with it the padding, grows to their least common multiple.

These tests exercise _get_parameter_groups directly and need neither CUDA nor a process group.
"""

import torch

from megatron.core.distributed.distributed_data_parallel_config import DistributedDataParallelConfig
from megatron.core.distributed.fsdp.src.megatron_fsdp.param_and_grad_buffer import (
    BucketingPolicy,
    _get_parameter_groups,
    build_data_parallel_buffer_index,
)

# Row size, i.e. Linear.in_features, is what becomes a group's chunk size factor. These three are
# DeepSeek-V3's dense projection widths, and they are pairwise incompatible: 18432 = 2^11 * 3^2,
# 16384 = 2^14 and 7168 = 2^10 * 7, so their least common multiple is 1032192, 56x the largest of
# them. At 512-way data parallelism that factor pads a single bucket by up to 528M elements.
DSV3_ROW_SIZES = (18432, 16384, 7168)
LCM_OF_DSV3_ROW_SIZES = 1032192

# Enough rows that no parameter is smaller than a candidate factor, since a parameter with fewer
# elements than the factor is packed into padding gaps as a fragment rather than splitting a group.
# Real DeepSeek-V3 weights clear that bar by a wide margin; 24 rows is the smallest multiple of
# four that clears it for all three row sizes above.
NUM_ROWS = 24


def build_module(row_sizes) -> torch.nn.Module:
    """Build a module holding one weight per requested row size."""
    return torch.nn.Sequential(
        *[torch.nn.Linear(row_size, NUM_ROWS, bias=False) for row_size in row_sizes]
    )


def group_parameters(module: torch.nn.Module):
    """Group a module's parameters with bucket splitting by size disabled."""
    policy = BucketingPolicy(
        suggested_bucket_size=None,
        fsdp_unit_modules=[],
        data_parallel_sharding_strategy="optim_grads_params",
    )
    bucket_groups, _, _ = _get_parameter_groups(module, policy, meta_device_init_fp8_params={})
    return bucket_groups


class TestChunkSizeFactorGrouping:
    """Grouping must keep each factor at a real row size instead of widening it to the LCM."""

    def test_factor_never_exceeds_largest_row_size(self):
        """
        No group may carry a factor larger than the widest row it holds.

        Widening a group's factor to the LCM of incompatible row sizes inflates it without
        bound, and because padding is a multiple of the factor the wasted memory grows with it.
        """
        groups = group_parameters(build_module(DSV3_ROW_SIZES))

        factors = sorted(group.chunk_size_factor for group in groups)
        assert max(factors) <= max(DSV3_ROW_SIZES), (
            f"chunk size factors {factors} exceed the largest row size {max(DSV3_ROW_SIZES)}, so "
            f"the factor was widened toward the row sizes' common multiple {LCM_OF_DSV3_ROW_SIZES}"
        )
        assert set(factors).issubset(
            set(DSV3_ROW_SIZES)
        ), f"every factor should be one of the row sizes {DSV3_ROW_SIZES}, got {factors}"

    def test_incompatible_row_sizes_are_split(self):
        """Pairwise incompatible row sizes each get their own group."""
        groups = group_parameters(build_module(DSV3_ROW_SIZES))

        assert len(groups) == len(DSV3_ROW_SIZES)
        assert sorted(group.chunk_size_factor for group in groups) == sorted(DSV3_ROW_SIZES)

    def test_every_member_is_compatible_with_its_group_factor(self):
        """
        A group's factor must divide evenly into every member it holds.

        This is the property the padding relies on: each DP-Shard slice of the bucket has to
        contain whole rows. Widening the factor after admitting parameters breaks it, because
        those parameters were only ever checked against the narrower factor.
        """
        groups = group_parameters(build_module(DSV3_ROW_SIZES))

        for group in groups:
            factor = group.chunk_size_factor
            for param in group.params:
                row_size = param.shape[1:].numel()
                assert (
                    factor % row_size == 0
                ), f"factor {factor} is not a multiple of row size {row_size}"
                assert (
                    param.numel() % factor == 0 or param.numel() < factor
                ), f"parameter of {param.numel()} elements does not tile factor {factor}"

    def test_no_parameter_is_dropped_or_duplicated(self):
        """
        Deferring a parameter to a later group must neither lose nor duplicate it.

        Splitting reprocesses the deferred parameters on the next pass, so a mistake there is
        silent: the parameter would simply never receive a buffer.
        """
        module = build_module(DSV3_ROW_SIZES)
        groups = group_parameters(module)

        grouped = [param for group in groups for param in group.params]
        expected = list(module.parameters())
        assert len(grouped) == len(expected)
        assert {id(param) for param in grouped} == {id(param) for param in expected}

    def test_compatible_row_sizes_stay_in_one_group(self):
        """
        Rows that already share a factor must not be split apart.

        Splitting is only worth its extra collectives when the alternative is an inflated
        factor, so a narrower row size that divides the wider one belongs in the same group.
        """
        # 16384 is a multiple of 4096, and both parameters tile a factor of 16384.
        groups = group_parameters(build_module((16384, 4096)))

        assert len(groups) == 1
        assert groups[0].chunk_size_factor == 16384
        assert len(groups[0].params) == 2


class TestFragmentPackingOrder:
    """Fragments must be sorted largest-first before greedy gap filling."""

    def test_fragments_sorted_largest_first_fill_gaps_without_spill(self):
        """
        Larger fragments should be placed into padding gaps before smaller ones.

        With chunk_size_factor=16 and regular items of sizes 20 (gap=12) and 30 (gap=2),
        sorting fragments [2, 12] largest-first places 12 into the 12-element gap and 2 into
        the 2-element gap, packing all items into 64 elements instead of spilling to 96.
        """
        elements = [torch.Size([20]), torch.Size([30]), torch.Size([2]), torch.Size([12])]
        ddp_config = DistributedDataParallelConfig(
            data_parallel_sharding_strategy="optim_grads_params"
        )
        item_index_map, bucket_index, _ = build_data_parallel_buffer_index(
            elements=elements,
            data_parallel_rank=0,
            data_parallel_world_size=2,
            is_data_distributed=True,
            ddp_config=ddp_config,
            bucket_id=0,
            chunk_size_factor=16,
        )

        assert bucket_index.size == 64
        assert item_index_map[0].global_data_index == 0
        assert item_index_map[3].global_data_index == 20
        assert item_index_map[1].global_data_index == 32
        assert item_index_map[2].global_data_index == 62

    def test_fragment_packing_preserves_non_overlapping_items(self):
        """Sorting fragments packs multiple gaps tightly with non-overlapping bounds."""
        # Remainders 9 and 10 sum to 19 > 16, so regular items 25 (gap=7) and 26 (gap=6)
        # do not pair. Sorted fragments [4, 4, 3, 2] fill 4+3=7 and 4+2=6 with zero spill
        # (bucket size 64 vs 96 when unsorted).
        elements = [
            torch.Size([25]),
            torch.Size([26]),
            torch.Size([2]),
            torch.Size([3]),
            torch.Size([4]),
            torch.Size([4]),
        ]
        ddp_config = DistributedDataParallelConfig(
            data_parallel_sharding_strategy="optim_grads_params"
        )
        item_index_map, bucket_index, _ = build_data_parallel_buffer_index(
            elements=elements,
            data_parallel_rank=0,
            data_parallel_world_size=2,
            is_data_distributed=True,
            ddp_config=ddp_config,
            bucket_id=0,
            chunk_size_factor=16,
        )

        assert len(item_index_map) == len(elements)
        assert bucket_index.size == 64
        assert item_index_map[4].global_data_index == 25  # first 4-elem fragment in 7-elem gap
        assert item_index_map[3].global_data_index == 29  # 3-elem fragment fills remainder of gap 1
        assert item_index_map[5].global_data_index == 58  # second 4-elem fragment in 6-elem gap
        assert item_index_map[2].global_data_index == 62  # 2-elem fragment fills remainder of gap 2

        intervals = sorted(
            (idx.global_data_index, idx.global_data_index + idx.size)
            for idx in item_index_map.values()
        )
        for (_, prev_end), (next_start, next_end) in zip(intervals, intervals[1:]):
            assert prev_end <= next_start
            assert next_end <= bucket_index.size


class _InnerUnit(torch.nn.Module):
    def __init__(self, dim: int = 16):
        super().__init__()
        self.proj = torch.nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply inner projection."""
        return self.proj(x)


class _MiddleUnit(torch.nn.Module):
    def __init__(self, dim: int = 16):
        super().__init__()
        self.inner = _InnerUnit(dim)
        self.proj = torch.nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply inner unit followed by projection."""
        return self.proj(self.inner(x))


class _OuterUnit(torch.nn.Module):
    def __init__(self, dim: int = 16):
        super().__init__()
        self.inner = _InnerUnit(dim)
        self.proj = torch.nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply inner unit followed by outer projection."""
        return self.proj(self.inner(x))


class _NestedUnitsModel(torch.nn.Module):
    def __init__(self, dim: int = 16):
        super().__init__()
        self.block0 = _OuterUnit(dim)
        self.block1 = _OuterUnit(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run two nested outer units sequentially."""
        return self.block1(self.block0(x))


class _ThreeLevelUnitsModel(torch.nn.Module):
    def __init__(self, dim: int = 16):
        super().__init__()
        self.nested = _MiddleUnit(dim)
        self.standalone = _InnerUnit(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run nested unit followed by standalone inner unit."""
        return self.standalone(self.nested(x))


class TestNestedFSDPUnitModules:
    """Nested FSDP unit submodules must be skipped instead of creating duplicate units."""

    def test_nested_fsdp_unit_modules_are_deduplicated(self):
        """Inner FSDP units inside an outer FSDP unit must not allocate phantom unit IDs."""
        model = _NestedUnitsModel()
        policy = BucketingPolicy(
            suggested_bucket_size=None,
            fsdp_unit_modules=[_OuterUnit, _InnerUnit],
            data_parallel_sharding_strategy="optim_grads_params",
        )
        groups, _, _ = _get_parameter_groups(model, policy, meta_device_init_fp8_params={})

        unit_ids = [g.fsdp_unit_id for g in groups]
        assert unit_ids == [0, 1], f"expected contiguous FSDP unit IDs [0, 1], got {unit_ids}"

        expected_block0 = {id(p) for p in model.block0.parameters()}
        expected_block1 = {id(p) for p in model.block1.parameters()}
        assert {id(p) for p in groups[0].params} == expected_block0
        assert {id(p) for p in groups[1].params} == expected_block1

    def test_standalone_sibling_unit_still_registered_alongside_nested_unit(self):
        """A standalone instance of a nested unit class must still receive its own FSDP unit ID."""
        model = _ThreeLevelUnitsModel()
        policy = BucketingPolicy(
            suggested_bucket_size=None,
            fsdp_unit_modules=[_MiddleUnit, _InnerUnit],
            data_parallel_sharding_strategy="optim_grads_params",
        )
        groups, _, _ = _get_parameter_groups(model, policy, meta_device_init_fp8_params={})

        unit_ids = [g.fsdp_unit_id for g in groups]
        assert unit_ids == [0, 1], f"expected contiguous FSDP unit IDs [0, 1], got {unit_ids}"
        assert {id(p) for p in groups[0].params} == {id(p) for p in model.nested.parameters()}
        assert {id(p) for p in groups[1].params} == {id(p) for p in model.standalone.parameters()}
