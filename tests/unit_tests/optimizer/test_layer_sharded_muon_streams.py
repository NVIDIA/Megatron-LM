# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Regression tests for LayerShardedMuon._param_group_streams communicator overlap (#10532)."""

import pytest
import torch
import torch.distributed as dist

from megatron.core.optimizer.layer_sharded_muon import LayerShardedMuon
from tests.unit_tests.test_utilities import Utils


def _make_stub_optimizer(num_groups, default_gtp, default_tp, group_pgs=None):
    """Build a minimal LayerShardedMuon without requiring emerging-optimizers."""
    opt = object.__new__(LayerShardedMuon)
    opt.concurrent_groups = True
    opt.param_groups = [{"params": []} for _ in range(num_groups)]
    opt.gtp_remat_group = default_gtp
    opt.tp_group = default_tp
    opt._group_process_groups = dict(group_pgs or {})
    opt._group_streams = None
    opt._warned_shared_domain = False
    return opt


class TestLayerShardedMuonParamGroupStreams:
    def setup_method(self, method):
        Utils.initialize_distributed()
        if torch.cuda.is_available():
            torch.cuda.set_device(dist.get_rank() % torch.cuda.device_count())

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    @pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA streams require CUDA')
    def test_shared_single_axis_process_group_serializes_streams(self):
        """Groups sharing ANY non-trivial communicator must serialize to avoid NCCL interleaving."""
        world_size = dist.get_world_size()
        if world_size < 4 or world_size % 4:
            pytest.skip('Requires groups of 4 ranks for distinct 2-rank subgroups')

        # Build three distinct rank pairings within each block of four ranks.
        # On 4+ ranks, every rank creates all subgroups in the same order.
        tp_groups = [dist.new_group([2 * i, 2 * i + 1]) for i in range(world_size // 2)]
        gtp_groups = [
            dist.new_group([4 * b + c, 4 * b + c + 2])
            for b in range(world_size // 4)
            for c in range(2)
        ]
        # Disjoint communicator (e.g. expert gtp_remat over a different rank pairing).
        egtp_groups = [
            dist.new_group([4 * b + c, 4 * b + (3 - c)])
            for b in range(world_size // 4)
            for c in range(2)
        ]

        rank = dist.get_rank()
        tp_group = tp_groups[rank // 2]
        gtp_group = gtp_groups[(rank // 4) * 2 + (rank % 2)]
        egtp_group = egtp_groups[(rank // 4) * 2 + min(rank % 4, 3 - (rank % 4))]

        try:
            # 1. Shared TP axis with distinct GTP_remat groups: MUST serialize.
            opt_shared_tp = _make_stub_optimizer(
                2,
                default_gtp=gtp_group,
                default_tp=tp_group,
                group_pgs={0: (gtp_group, tp_group), 1: (egtp_group, tp_group)},
            )
            assert opt_shared_tp._param_group_streams() is None

            # 2. Shared TP axis where one group has gtp_remat=None: MUST serialize.
            opt_shared_tp_none = _make_stub_optimizer(
                2,
                default_gtp=gtp_group,
                default_tp=tp_group,
                group_pgs={0: (None, tp_group), 1: (gtp_group, tp_group)},
            )
            assert opt_shared_tp_none._param_group_streams() is None

            # 3. Shared GTP_remat axis where one group has tp=None: MUST serialize.
            opt_shared_gtp = _make_stub_optimizer(
                2,
                default_gtp=gtp_group,
                default_tp=tp_group,
                group_pgs={0: (gtp_group, tp_group), 1: (gtp_group, None)},
            )
            assert opt_shared_gtp._param_group_streams() is None

            # 4. Cross-axis shared communicator: MUST serialize.
            opt_cross_axis = _make_stub_optimizer(
                2,
                default_gtp=gtp_group,
                default_tp=tp_group,
                group_pgs={0: (tp_group, None), 1: (None, tp_group)},
            )
            assert opt_cross_axis._param_group_streams() is None

            # 5. Identical (gtp_remat, tp) pair: MUST serialize.
            opt_same_pair = _make_stub_optimizer(
                2,
                default_gtp=gtp_group,
                default_tp=tp_group,
                group_pgs={0: (gtp_group, tp_group), 1: (gtp_group, tp_group)},
            )
            assert opt_same_pair._param_group_streams() is None

            # 6. Pairwise disjoint non-trivial communicators: MUST allow concurrent streams.
            opt_disjoint = _make_stub_optimizer(
                2,
                default_gtp=gtp_group,
                default_tp=tp_group,
                group_pgs={0: (gtp_group, tp_group), 1: (egtp_group, None)},
            )
            streams = opt_disjoint._param_group_streams()
            assert streams is not None and len(streams) == 2
            assert all(isinstance(s, torch.cuda.Stream) for s in streams)
            assert streams[0] is not streams[1]

            # 7. One communicating group + one trivial (None, None) group: MUST allow concurrency.
            opt_with_trivial = _make_stub_optimizer(
                2,
                default_gtp=gtp_group,
                default_tp=tp_group,
                group_pgs={0: (gtp_group, tp_group), 1: (None, None)},
            )
            streams_trivial = opt_with_trivial._param_group_streams()
            assert streams_trivial is not None and len(streams_trivial) == 2
        finally:
            for g in tp_groups + gtp_groups + egtp_groups:
                if g != dist.GroupMember.NON_GROUP_MEMBER:
                    dist.destroy_process_group(g)
