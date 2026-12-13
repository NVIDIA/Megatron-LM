# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Regression tests for dist_checkpointing exchange_utils fixes (#10531)."""

from datetime import timedelta

import pytest
import torch
import torch.distributed as dist

from megatron.core.dist_checkpointing.core import CheckpointingException
from megatron.core.dist_checkpointing.exchange_utils import (
    ShardDistribution,
    exchange_loaded_tensors_broadcast,
    exchange_loaded_tensors_broadcast_quantized,
    exchange_loaded_tensors_gather_rounds,
)
from megatron.core.dist_checkpointing.mapping import ShardedTensor
from tests.unit_tests.test_utilities import Utils

try:
    import transformer_engine.pytorch  # noqa: F401
    import transformer_engine_torch as tex
    from transformer_engine.pytorch.tensor.float8_tensor import Float8CurrentScalingQuantizer

    HAVE_TE_CURRENT_SCALING = True
except ImportError:
    HAVE_TE_CURRENT_SCALING = False


def _make_fp8_tensor(shape=(16, 16), seed=0):
    torch.manual_seed(seed)
    quantizer = Float8CurrentScalingQuantizer(tex.DType.kFloat8E4M3, device='cuda')
    return quantizer(torch.randn(*shape, dtype=torch.bfloat16, device='cuda'))


def _make_single_shard_distribution(shard, src_rank, needed_ranks):
    shard_id = (shard.key, shard.global_offset, None)
    metadata = {shard_id: shard.without_data()}
    distribution = ShardDistribution(
        main_rank_for_shard={shard_id: src_rank},
        shards_in_this_group={shard_id},
        shard_to_metadata=metadata,
        all_ranks_for_shard={shard_id: list(needed_ranks)},
    )
    return shard_id, distribution


class TestExchangeUtilsRegressions:
    def setup_method(self, method):
        Utils.initialize_distributed()

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    def test_gather_rounds_preserves_cpu_device_without_dtype_coercion(self):
        """gather_rounds must record orig_device as torch.device (not the Tensor object)."""
        if Utils.world_size < 2:
            pytest.skip('Requires at least 2 ranks')
        group = dist.group.WORLD
        rank = dist.get_rank(group)

        cpu_src = torch.arange(32, dtype=torch.float32, device='cpu').view(4, 8)
        shard = ShardedTensor.from_rank_offsets('cpu_weight', cpu_src)
        shard_id, distribution = _make_single_shard_distribution(
            shard, src_rank=0, needed_ranks=[0, 1]
        )

        loaded = {shard_id: cpu_src} if rank == 0 else {}
        unloaded = {}
        if rank == 1:
            unloaded[shard_id] = ShardedTensor.from_rank_offsets(
                'cpu_weight', torch.empty_like(cpu_src, device='cpu')
            )

        tensor_targets_passed_to_to = []

        class _RecordToArgs(torch.overrides.TorchFunctionMode):
            def __torch_function__(self, func, types, args=(), kwargs=None):
                kwargs = kwargs or {}
                if func is torch.Tensor.to and len(args) >= 2 and isinstance(args[1], torch.Tensor):
                    tensor_targets_passed_to_to.append(args[1])
                return func(*args, **kwargs)

        with _RecordToArgs():
            exchanged = exchange_loaded_tensors_gather_rounds(loaded, unloaded, distribution, group)

        assert (
            not tensor_targets_passed_to_to
        ), 'gather_rounds passed a Tensor object instead of torch.device to Tensor.to()'
        if rank in (0, 1):
            assert shard_id in exchanged
            assert exchanged[shard_id].device.type == 'cpu'
            assert exchanged[shard_id].dtype == torch.float32
            assert torch.equal(exchanged[shard_id], cpu_src)
        else:
            assert shard_id not in exchanged

    @pytest.mark.skipif(
        not HAVE_TE_CURRENT_SCALING or not torch.cuda.is_available(),
        reason='Requires Transformer Engine Float8CurrentScalingQuantizer on CUDA',
    )
    @pytest.mark.parametrize('algo', ['gather_rounds', 'broadcast'])
    def test_fp8_exchange_does_not_leak_unneeded_shards_on_non_needing_ranks(self, algo):
        """Non-needing ranks must not retain dequantized FP8 shards in all_loaded_tensors."""
        if Utils.world_size < 3:
            pytest.skip('Requires at least 3 ranks to have a non-needing rank')
        group = dist.group.WORLD
        rank = dist.get_rank(group)

        fp8_src = _make_fp8_tensor((16, 16), seed=42)
        expected_bf16 = fp8_src.dequantize()
        shard = ShardedTensor.from_rank_offsets('fp8_w', fp8_src)
        shard_id = (shard.key, shard.global_offset, None)
        # Keep FP8 metadata with FP8 data on non-needing rank to exercise the FP8 branch.
        unneeded_meta = ShardedTensor.from_rank_offsets('fp8_w', _make_fp8_tensor((16, 16), seed=1))
        distribution = ShardDistribution(
            main_rank_for_shard={shard_id: 0},
            shards_in_this_group={shard_id},
            shard_to_metadata={shard_id: unneeded_meta},
            all_ranks_for_shard={shard_id: [0, 1]},
        )

        loaded = {shard_id: fp8_src} if rank == 0 else {}
        unloaded = {}
        if rank == 1:
            unloaded[shard_id] = ShardedTensor.from_rank_offsets(
                'fp8_w', _make_fp8_tensor((16, 16), seed=2)
            )

        exchange_fn = (
            exchange_loaded_tensors_gather_rounds
            if algo == 'gather_rounds'
            else exchange_loaded_tensors_broadcast
        )
        exchanged = exchange_fn(loaded, unloaded, distribution, group)

        if rank in (0, 1):
            assert shard_id in exchanged
            assert torch.equal(exchanged[shard_id], expected_bf16)
        else:
            assert shard_id not in exchanged, (
                f'Rank {rank} did not need {shard_id} but {algo} leaked it into '
                f'all_loaded_tensors'
            )

    @pytest.mark.skipif(
        not HAVE_TE_CURRENT_SCALING or not torch.cuda.is_available(),
        reason='Requires Transformer Engine Float8CurrentScalingQuantizer on CUDA',
    )
    def test_broadcast_quantized_runs_under_no_grad_and_matches_bitwise(self):
        """Quantized broadcast must pack under no_grad even when grad mode is enabled."""
        if Utils.world_size < 2:
            pytest.skip('Requires at least 2 ranks')
        group = dist.group.WORLD
        rank = dist.get_rank(group)

        fp8_src = _make_fp8_tensor((32, 32), seed=7)
        fp8_src.requires_grad_(True)
        expected = fp8_src.dequantize().detach().clone()
        shard = ShardedTensor.from_rank_offsets('q_w', fp8_src)
        shard_id, distribution = _make_single_shard_distribution(
            shard, src_rank=0, needed_ranks=[0, 1]
        )

        loaded = {shard_id: fp8_src} if rank == 0 else {}
        unloaded = {}
        if rank == 1:
            dst = _make_fp8_tensor((32, 32), seed=99)
            dst.requires_grad_(True)
            unloaded[shard_id] = ShardedTensor.from_rank_offsets('q_w', dst)

        grad_enabled_during_broadcast = []
        orig_broadcast = dist.broadcast

        def _spy_broadcast(*args, **kwargs):
            grad_enabled_during_broadcast.append(torch.is_grad_enabled())
            return orig_broadcast(*args, **kwargs)

        with torch.enable_grad():
            dist.broadcast = _spy_broadcast
            try:
                exchanged = exchange_loaded_tensors_broadcast_quantized(
                    loaded, unloaded, distribution, group
                )
            finally:
                dist.broadcast = orig_broadcast

        assert grad_enabled_during_broadcast and not any(grad_enabled_during_broadcast)

        if rank == 1:
            assert shard_id in exchanged
            assert exchanged[shard_id].grad_fn is None
            assert torch.equal(exchanged[shard_id].dequantize(), expected)
        elif rank == 0:
            assert shard_id in exchanged
        else:
            assert shard_id not in exchanged

    @pytest.mark.skipif(
        not HAVE_TE_CURRENT_SCALING or not torch.cuda.is_available(),
        reason='Requires Transformer Engine Float8CurrentScalingQuantizer on CUDA',
    )
    @pytest.mark.parametrize('bad_kind', ['non_quantized', 'wrong_size', 'none_data'])
    def test_broadcast_quantized_mismatch_raises_in_lockstep_without_deadlock(self, bad_kind):
        """A receiver mismatch must raise CheckpointingException on ALL ranks before broadcast."""
        if Utils.world_size < 2:
            pytest.skip('Requires at least 2 ranks')
        # Use a short-timeout subgroup so an asymmetric deadlock fails promptly rather than hanging.
        subgroup = dist.new_group(
            ranks=list(range(Utils.world_size)), timeout=timedelta(seconds=10)
        )
        try:
            rank = dist.get_rank(subgroup)
            fp8_src = _make_fp8_tensor((32, 32), seed=11)
            shard = ShardedTensor.from_rank_offsets('bad_q_w', fp8_src)
            shard_id, distribution = _make_single_shard_distribution(
                shard, src_rank=0, needed_ranks=[0, 1]
            )

            loaded = {shard_id: fp8_src} if rank == 0 else {}
            unloaded = {}
            if rank == 1:
                if bad_kind == 'non_quantized':
                    bad_sh = ShardedTensor.from_rank_offsets(
                        'bad_q_w', torch.empty(32, 32, dtype=torch.bfloat16, device='cuda')
                    )
                elif bad_kind == 'wrong_size':
                    bad_sh = ShardedTensor.from_rank_offsets(
                        'bad_q_w', _make_fp8_tensor((16, 16), seed=13)
                    )
                else:
                    bad_sh = ShardedTensor.from_rank_offsets(
                        'bad_q_w', torch.empty(32, 32, dtype=torch.bfloat16, device='cuda')
                    ).without_data()
                unloaded[shard_id] = bad_sh

            with pytest.raises(CheckpointingException, match='does not have the same quantized'):
                exchange_loaded_tensors_broadcast_quantized(
                    loaded, unloaded, distribution, subgroup
                )
        finally:
            dist.destroy_process_group(subgroup)
