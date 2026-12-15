# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Gate local NS replay against the original TP-aware computation and updates."""

import pytest
import torch

import megatron.core.optimizer.emerging_optimizers as muon
from megatron.core.optimizer.muon_ns_cuda_graph import MuonNewtonSchulzCudaGraphs
from megatron.core.process_groups_config import ProcessGroupCollection
from tests.unit_tests.test_utilities import Utils

pytestmark = pytest.mark.skipif(
    not muon.HAVE_EMERGING_OPTIMIZERS, reason='emerging_optimizers is required'
)


@pytest.mark.parametrize('nesterov', [False, True])
@pytest.mark.parametrize('tp_size,mode', [(1, 'duplicated'), (2, 'duplicated'), (1, 'distributed')])
@pytest.mark.parametrize('shape,pd', [((1856, 672), 0), ((672, 1856), 1), ((4096, 2688), 0)])
def test_graphs_preserve_updates_and_state(tp_size, mode, shape, pd, nesterov):
    Utils.initialize_model_parallel(tensor_model_parallel_size=tp_size)
    try:
        pg = ProcessGroupCollection.use_mpu_process_groups()
        torch.manual_seed(2109)
        value = torch.randn(shape, device='cuda') * 0.0173
        actual, expected = [torch.nn.Parameter(value.clone()) for _ in range(2)]
        for p in (actual, expected):
            p.tensor_model_parallel = True
            p.partition_dim = pd
            p.partition_stride = 1
            p.expert_tp = False
        kwargs = dict(
            lr=2.16e-4,
            momentum=0.9,
            nesterov=nesterov,
            weight_decay=0.1,
            num_ns_steps=16,
            coefficient_type='polar_express',
            scale_mode='spectral',
            extra_scale_factor=0.2,
            fp32_matmul_prec='medium',
            tp_mode=mode,
            pg_collection=pg,
        )
        fast = muon.TensorParallelMuon([actual], ns_cuda_graphs=True, **kwargs)
        old = muon.TensorParallelMuon([expected], **kwargs)

        def reference(
            grad, tp_group, partition_dim=None, tp_mode_this_group=mode, scale_shape=None
        ):
            size = list(grad.shape[-2:])
            if partition_dim is not None:
                size[partition_dim] *= tp_group.size()
            if scale_shape is not None:
                size = scale_shape
            result = muon.newton_schulz_tp(
                grad,
                steps=16,
                coefficient_type='polar_express',
                tp_group=tp_group,
                partition_dim=partition_dim,
                tp_mode=tp_mode_this_group,
            )
            return result * muon.get_muon_scale_factor(*size, mode='spectral') * 0.2

        old.scaled_orthogonalize_fn = reference
        for _ in range(3):
            grad = torch.randn_like(value) * 0.01
            actual.grad, expected.grad = grad.clone(), grad.clone()
            rng = torch.cuda.get_rng_state().clone()
            fast.step()
            old.step()
            assert torch.equal(rng, torch.cuda.get_rng_state())
            assert torch.equal(actual, expected)
            assert torch.equal(actual.grad, grad)
            assert torch.equal(expected.grad, grad)
            for key, state in fast.state[actual].items():
                other = old.state[expected][key]
                if isinstance(state, torch.Tensor):
                    assert torch.equal(state, other), key
                else:
                    assert state == other, key
        assert bool(fast._ns_cuda_graph_replay.cache) == (tp_size == 1 and mode == 'duplicated')
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.parametrize('shape', [(256, 2688), (2688, 5376), (2, 128, 256)])
def test_replay_output_ownership_and_cache_bound(shape):
    Utils.initialize_model_parallel(tensor_model_parallel_size=1)
    previous = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision('medium')
        pg = ProcessGroupCollection.use_mpu_process_groups()
        replay = MuonNewtonSchulzCudaGraphs(muon.newton_schulz_tp, max_graphs=1)
        kwargs = dict(
            steps=16,
            coefficient_type='polar_express',
            tp_group=pg.tp,
            partition_dim=None,
            tp_mode='duplicated',
        )
        first = torch.randn(shape, device='cuda')
        expected = muon.newton_schulz_tp(first, **kwargs)
        rng = torch.cuda.get_rng_state().clone()
        out = replay(first, **kwargs)
        assert torch.equal(out, expected)
        assert torch.equal(rng, torch.cuda.get_rng_state())
        second = torch.randn_like(first)
        assert torch.equal(replay(second, **kwargs), muon.newton_schulz_tp(second, **kwargs))
        assert torch.equal(out, expected)
        fallback = torch.randn((37, 49), device='cuda')
        assert torch.equal(replay(fallback, **kwargs), muon.newton_schulz_tp(fallback, **kwargs))
        assert len(replay.cache) == 1
    finally:
        torch.set_float32_matmul_precision(previous)
        Utils.destroy_model_parallel()
