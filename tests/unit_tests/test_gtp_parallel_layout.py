# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Tests for GTP weight and token layouts."""

import itertools
from fractions import Fraction
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from megatron.core.datasets.data_schedule import DpBalancedScheduler
from megatron.core.model_parallel_config import ModelParallelConfig
from megatron.core.tensor_parallel.gtp_parallel_layout import (
    GTPParallelLayout,
    get_batch_parallel_size,
    resolve_tensor_parallel_sequence_shards,
)


def _by_rank(groups):
    return {rank: group for group in groups for rank in group}


class TestGTPParallelLayout:
    def test_target_nvlink_placement(self):
        for tp in (1, 2):
            _, num_sequence_shards = resolve_tensor_parallel_sequence_shards(
                tp, 64, 64 // tp, tp > 1
            )
            layout = GTPParallelLayout(128, tp, 1, 2, 64 // tp, num_sequence_shards)
            assert layout.batch_parallel_size == 1
            assert layout.dp == 1
            assert layout.num_weight_replicas == 2
            for group in layout.weights.get_ranks("tp-gtp_remat"):
                assert len(group) == 64
                assert len({rank // 64 for rank in group}) == 1
            assert all(len(g) == 128 // tp for g in layout.data.get_ranks("cp"))

    def test_complete_orthogonal_contribution_domains(self):
        # GTP sequence and sample partitions can both vary independently of CP.
        for tp, pp, cp, num_sequence_shards, extra_data, dp in itertools.product(
            (1, 2), (1, 2), (1, 2, 3), (1, 2, 4), (1, 2, 3), (1, 2)
        ):
            weight = num_sequence_shards * extra_data
            world = tp * pp * cp * weight * dp
            layout = GTPParallelLayout(
                world, tp, pp, cp, weight, num_sequence_shards, rank_offset=7
            )
            weights = _by_rank(layout.weights.get_ranks("gtp_remat"))
            replicas = _by_rank(layout.weights.get_ranks("dp"))
            contexts = _by_rank(layout.data.get_ranks("cp"))
            samples = _by_rank(layout.data.get_ranks("gtp_remat-dp"))
            tokens = _by_rank(layout.data.get_ranks("cp-gtp_remat-dp"))
            for rank in range(7, 7 + world):
                assert set(weights[rank]) & set(replicas[rank]) == {rank}
                assert set(contexts[rank]) & set(samples[rank]) == {rank}
                assert len(contexts[rank]) == cp * num_sequence_shards
                assert len(weights[rank]) == weight
                contributions = [peer for r in replicas[rank] for peer in weights[r]]
                assert len(contributions) == len(set(contributions))
                assert set(contributions) == set(tokens[rank])
                # Replica peers own the same shard; CP peers process the same sequence.
                assert len({weights[r].index(r) for r in replicas[rank]}) == 1
                assert len({samples[r].index(r) for r in contexts[rank]}) == 1

    def test_cp_extension_preserves_weight_and_optimizer_ownership(self):
        for tp in (1, 2):
            layouts = [
                GTPParallelLayout(256, tp, 1, cp, 64 // tp, num_sequence_shards)
                for cp in (1, 2, 4)
                for num_sequence_shards in (2, 8, 32)
            ]
            for layout in layouts[1:]:
                for group in ("gtp_remat", "dp", "tp-gtp_remat-pp"):
                    assert layouts[0].weights.get_ranks(group) == layout.weights.get_ranks(group)

    def test_gradient_reductions_count_each_contribution_once(self):
        for cp, num_sequence_shards, weight in ((2, 4, 4), (2, 2, 4), (3, 1, 4), (1, 1, 4)):
            world = cp * weight * 2
            layout = GTPParallelLayout(world, 1, 1, cp, weight, num_sequence_shards)
            weights = _by_rank(layout.weights.get_ranks("gtp_remat"))
            replicas = _by_rank(layout.weights.get_ranks("dp"))
            # Rank-distinct values detect accidentally reduced unrelated shards.
            gradients = [
                [Fraction((r + 1) * (s + 3), 7) for s in range(weight)] for r in range(world)
            ]
            for per_token in (False, True):
                w_div = 1 if per_token else weight
                r_div = 1 if per_token else layout.num_weight_replicas
                token_div = sum(range(1, world + 1)) if per_token else 1
                for rank in range(world):
                    shard = weights[rank].index(rank)
                    matrix_grad = (
                        sum(
                            sum(gradients[p][shard] for p in weights[r]) / w_div
                            for r in replicas[rank]
                        )
                        / r_div
                        / token_div
                    )
                    # Norm/bias: DDP across replicas followed by GTP all-reduce.
                    replicated_grad = (
                        sum(
                            sum(gradients[p][0] for p in replicas[r]) / r_div for r in weights[rank]
                        )
                        / w_div
                        / token_div
                    )
                    divisor = token_div if per_token else world
                    assert matrix_grad == sum(g[shard] for g in gradients) / divisor
                    assert replicated_grad == sum(g[0] for g in gradients) / divisor

    def test_sample_accounting(self):
        legacy = SimpleNamespace(data_parallel_size=2, gtp_weight_remat_size=4)
        assert get_batch_parallel_size(legacy) == 8
        overlap = SimpleNamespace(
            data_parallel_size=1, gtp_weight_remat_size=32, gtp_remat_num_sequence_shards=32
        )
        assert get_batch_parallel_size(overlap) == 1
        overlap.batch_parallel_size = 3
        assert get_batch_parallel_size(overlap) == 3

    @pytest.mark.parametrize(
        "tp,sp,shards,num_sequence_shards",
        [(1, False, 64, 64), (2, True, 64, 32), (2, True, 16, 8)],
    )
    def test_sequence_shards_include_sp(self, tp, sp, shards, num_sequence_shards):
        config = ModelParallelConfig(
            tensor_model_parallel_size=tp,
            sequence_parallel=sp,
            tensor_parallel_num_weight_shards=64,
            tensor_parallel_num_sequence_shards=shards,
            context_parallel_size=2 * num_sequence_shards,
        )
        assert config.gtp_remat_num_sequence_shards == num_sequence_shards
        layout = GTPParallelLayout(128, tp, 1, 2, 64 // tp, num_sequence_shards)
        assert layout.dp == 1
        assert layout.batch_parallel_size == (64 // tp) // num_sequence_shards

    @pytest.mark.parametrize(
        "cp,num_sequence_shards,weight,consecutive",
        [
            (1, 4, 8, True),  # no configured CP on top of the shards
            (2, 8, 8, True),  # configured CP on shards that span the whole weight group
            (2, 4, 8, False),  # batch shards sit between the shard and the configured CP rank
        ],
    )
    def test_packed_buffer_ranks_are_consecutive(
        self, cp, num_sequence_shards, weight, consecutive
    ):
        """DpBalancedScheduler gives packed buffer ``j // cp_size`` to data-group rank ``j``."""
        layout = GTPParallelLayout(2 * cp * weight, 1, 1, cp, weight, num_sequence_shards)
        cp_group_of = _by_rank(layout.data.get_ranks("cp"))
        cp_size = cp * num_sequence_shards
        blocks_are_cp_groups = all(
            cp_group_of[group[start]] == group[start : start + cp_size]
            for group in layout.data.get_ranks("dp-cp-gtp_remat")
            for start in range(0, len(group), cp_size)
        )
        assert blocks_are_cp_groups is consecutive

    @pytest.mark.parametrize(
        "tp,configured_cp,total_sequence_shards", [(1, 1, 4), (1, 2, 8), (2, 2, 8)]
    )
    def test_dp_balanced_sample_assignments(self, tp, configured_cp, total_sequence_shards):
        # With TP2 + SP, eight total sequence shards use four ranks inside GTP-remat.
        config = ModelParallelConfig(
            tensor_model_parallel_size=tp,
            sequence_parallel=tp > 1,
            tensor_parallel_num_weight_shards=8,
            tensor_parallel_num_sequence_shards=total_sequence_shards,
            context_parallel_size=configured_cp * (total_sequence_shards // tp),
            sequence_packing_scheduler="dp_balanced",
            max_seqlen_per_dp_cp_rank=16,
        )
        layout = GTPParallelLayout(
            2 * configured_cp * 8,
            tp,
            1,
            configured_cp,
            config.gtp_weight_remat_size,
            config.gtp_remat_num_sequence_shards,
        )
        scheduler = DpBalancedScheduler(
            config.max_seqlen_per_dp_cp_rank,
            config.context_parallel_size,
            layout.batch_parallel_size,
            None,
        )
        # Pack two samples per independent CP group in each of two microbatches.
        sample_count = 4 * layout.batch_parallel_size
        samples = list(enumerate([8 * config.context_parallel_size] * sample_count))
        batches = scheduler.get_groups_and_subsamples(samples)
        assert len(batches) == 2

        for ranks in layout.data.get_ranks("dp-cp-gtp_remat"):
            seen = []
            for batch in batches:
                assigned = dict(zip(ranks, batch, strict=True))
                for peers in layout.data.get_ranks("cp"):
                    if peers[0] in assigned:
                        sample_ids = assigned[peers[0]]
                        assert all(assigned[rank] == sample_ids for rank in peers)
                        seen.extend(sample_ids)
            assert sorted(seen) == list(range(sample_count))

    def test_packing_scheduler_needs_consecutive_cp_ranks(self):
        common = dict(
            tensor_model_parallel_size=1,
            tensor_parallel_num_weight_shards=8,
            max_seqlen_per_dp_cp_rank=4096,
            sequence_packing_scheduler="dp_balanced",
        )
        # Shards are the whole CP group, with and without batch shards left.
        ModelParallelConfig(
            context_parallel_size=8, tensor_parallel_num_sequence_shards=8, **common
        )
        ModelParallelConfig(
            context_parallel_size=4, tensor_parallel_num_sequence_shards=4, **common
        )
        # Configured CP on shards that span the whole weight group.
        ModelParallelConfig(
            context_parallel_size=16, tensor_parallel_num_sequence_shards=8, **common
        )
        # Configured CP with batch shards left in the weight group.
        with pytest.raises(ValueError, match="batch shards remain"):
            ModelParallelConfig(
                context_parallel_size=8, tensor_parallel_num_sequence_shards=4, **common
            )
        # Dynamic CP selects its own scheduler, which regroups the ranks per microbatch.
        with pytest.raises(ValueError, match="only the dp_balanced"):
            ModelParallelConfig(
                context_parallel_size=8,
                tensor_parallel_num_sequence_shards=8,
                dynamic_context_parallel=True,
                **{**common, "sequence_packing_scheduler": None},
            )

    @pytest.mark.parametrize("tp,sp", [(1, False), (2, False), (2, True)])
    def test_default_has_one_gtp_sequence_shard(self, tp, sp):
        shards, num_sequence_shards = resolve_tensor_parallel_sequence_shards(tp, None, 4, sp)
        assert shards == (tp if sp else 1)
        assert num_sequence_shards == 1
        config = ModelParallelConfig(
            tensor_model_parallel_size=tp,
            sequence_parallel=sp,
            tensor_parallel_num_weight_shards=4 * tp,
            context_parallel_size=2,
        )
        assert config.gtp_remat_num_sequence_shards == 1
        assert config.context_parallel_size == 2

    def test_rank_view_local_and_iter_ranks_match_full_enumeration(self):
        data_tokens = (
            "tp",
            "pp",
            "cp",
            "gtp_remat",
            "dp",
            "ep",
            "dp-cp",
            "gtp_remat-dp",
            "gtp_remat-dp-cp",
            "tp-cp",
            "tp-dp-cp",
            "tp-gtp_remat-dp",
            "tp-gtp_remat-dp-cp",
        )
        weight_tokens = ("tp", "pp", "gtp_remat", "dp", "tp-gtp_remat-pp")
        for tp, pp, cp, num_sequence_shards, extra_data, dp in (
            (1, 1, 2, 2, 1, 2),
            (2, 2, 2, 2, 2, 2),
            (2, 1, 3, 4, 2, 1),
        ):
            weight = num_sequence_shards * extra_data
            world = tp * pp * cp * weight * dp
            offset = 7
            layout = GTPParallelLayout(
                world, tp, pp, cp, weight, num_sequence_shards, rank_offset=offset
            )
            for view, tokens in ((layout.data, data_tokens), (layout.weights, weight_tokens)):
                for token in tokens:
                    full_groups = view.get_ranks(token)
                    assert view._iter_ranks(token, local_rank=None) == full_groups
                    expected_by_rank = _by_rank(full_groups)
                    with patch.object(
                        GTPParallelLayout,
                        "_groups",
                        side_effect=AssertionError("_groups called during local rank lookup"),
                    ):
                        for rank in range(offset, offset + world):
                            local_group = view.get_local_ranks(token, rank)
                            assert local_group == expected_by_rank[rank]
                            assert view._iter_ranks(token, local_rank=rank) == [local_group]
                        for out_of_window in (0, offset - 1, offset + world):
                            assert view.get_local_ranks(token, out_of_window) == []
                            assert view._iter_ranks(token, local_rank=out_of_window) == []
