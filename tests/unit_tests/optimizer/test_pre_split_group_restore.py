# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""A legacy group's optimizer state must not erase the new DSA indexer split."""

import copy
import os
from io import BytesIO
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

import megatron.core.optimizer.distrib_optimizer as distrib_optimizer
from megatron.core.optimizer.optimizer import FP32Optimizer
from megatron.core.optimizer.optimizer_config import OptimizerConfig


def _adam(params, *, split, legacy_flag=None, different_lr=False):
    groups = []
    for family in range(2):
        lr = 0.0075 if family and different_lr else 0.03
        settings = dict(
            max_lr=lr,
            min_lr=0.0,
            lr=lr,
            lr_mult=1.0,
            wd_mult=1.0 if different_lr else float(family),
            is_expert_parallel=False,
            is_decoupled_lr=False,
            weight_decay=0.01 * (family + 1),
        )
        if split:
            for indexer in (False, True):
                groups.append(
                    dict(
                        settings, params=[params[2 * family + int(indexer)]], is_dsa_indexer=indexer
                    )
                )
        else:
            group = dict(settings, params=params[2 * family : 2 * family + 2])
            if legacy_flag is not None:
                group['is_dsa_indexer'] = legacy_flag
            groups.append(group)
    return torch.optim.Adam(groups)


def _wrapper(optimizer, distributed):
    # These tests exercise checkpoint methods with real, already allocated Adam state;
    # constructing CUDA gradient buffers is independent of the group-metadata restore.
    cls = distrib_optimizer.DistributedOptimizer if distributed else FP32Optimizer
    wrapper = object.__new__(cls)
    wrapper.optimizer = optimizer
    wrapper.is_stub_optimizer = False
    wrapper.config = OptimizerConfig(lr=0.03, dsa_indexer_clip_grad=0.25)
    wrapper.ddp_config = SimpleNamespace(use_megatron_fsdp=False)
    wrapper.grad_scaler = None
    return wrapper


def _checkpoint(wrapper):
    stream = BytesIO()
    torch.save(wrapper.state_dict(), stream)
    stream.seek(0)
    return torch.load(stream, weights_only=True)


def _resume(original, original_params, checkpoint, distributed, different_lr):
    params = [torch.nn.Parameter(param.detach().clone()) for param in original_params]
    for index, param in enumerate(params):
        param.pre_split_param_index = index
    optimizer = _adam(params, split=True, different_lr=different_lr)
    if distributed:
        # DistOpt restores tensor shards separately from common group metadata. Start
        # with those tensors allocated, as in test_distrib_optimizer_torch_step.py.
        for param, source in zip(params, original_params):
            optimizer.state[param] = copy.deepcopy(original.state[source])
    wrapper = _wrapper(optimizer, distributed)
    wrapper.load_state_dict(copy.deepcopy(checkpoint))
    return wrapper, params


def _legacy_checkpoint(distributed, legacy_flag, different_lr, device='cpu'):
    params = [
        torch.nn.Parameter(torch.tensor([0.5 + i, -0.25 - i], device=device)) for i in range(4)
    ]
    optimizer = _adam(params, split=False, legacy_flag=legacy_flag, different_lr=different_lr)
    for iteration in range(3):
        for index, param in enumerate(params):
            param.grad = torch.full_like(param, 0.1 * (index + 1) + 0.01 * iteration)
        optimizer.step()
    return optimizer, params, _checkpoint(_wrapper(optimizer, distributed))


@pytest.mark.parametrize('distributed', [False, True])
@pytest.mark.parametrize('legacy_flag', [None, False])
@pytest.mark.parametrize('different_lr', [False, True])
def test_pre_split_restore_and_second_resume(monkeypatch, distributed, legacy_flag, different_lr):
    """Both halves retain their identity, original moments, and saved hyperparameters."""
    monkeypatch.setattr(distrib_optimizer, 'HAVE_APEX_OR_TE', False)
    original, original_params, checkpoint = _legacy_checkpoint(
        distributed, legacy_flag, different_lr
    )
    for _ in range(2):
        wrapper, params = _resume(original, original_params, checkpoint, distributed, different_lr)
        assert [group['is_dsa_indexer'] for group in wrapper.param_groups] == [
            False,
            True,
            False,
            True,
        ]
        indexer, backbone = wrapper.get_dsa_split_parameters()
        assert [id(param) for param in indexer] == [id(params[1]), id(params[3])]
        assert [id(param) for param in backbone] == [id(params[0]), id(params[2])]
        for index, (param, source) in enumerate(zip(params, original_params)):
            for key in ('step', 'exp_avg', 'exp_avg_sq'):
                torch.testing.assert_close(
                    wrapper.optimizer.state[param][key], original.state[source][key], rtol=0, atol=0
                )
            group = wrapper.param_groups[index]
            assert group['lr'] == (0.0075 if index >= 2 and different_lr else 0.03)
            assert group['weight_decay'] == (0.01 if index < 2 else 0.02)
        original, original_params = wrapper.optimizer, params
        checkpoint = _checkpoint(wrapper)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='gradient norm reduction requires CUDA')
@pytest.mark.parametrize('distributed', [False, True])
def test_pre_split_restore_preserves_separate_clipping(monkeypatch, tmp_path, distributed):
    """The resumed update clips each split correctly and replays bit for bit."""
    monkeypatch.setattr(distrib_optimizer, 'HAVE_APEX_OR_TE', False)
    torch.cuda.set_device(int(os.environ.get('LOCAL_RANK', '0')) % torch.cuda.device_count())
    owns_group = not dist.is_initialized()
    if owns_group:
        dist.init_process_group(
            'nccl', init_method=f'file://{tmp_path / "rendezvous"}', rank=0, world_size=1
        )
    group = dist.new_group([dist.get_rank()], use_local_synchronization=True)
    try:
        original, original_params, checkpoint = _legacy_checkpoint(
            distributed, None, True, device='cuda'
        )
        # Allocate independent restorations before the reference optimizer advances.
        replays = [
            _resume(original, original_params, checkpoint, distributed, True) for _ in range(3)
        ]
        for index, reference in enumerate(original_params):
            reference.grad = torch.tensor([60.0, 80.0] if index % 2 else [3.0, 4.0], device='cuda')
        torch.nn.utils.clip_grad_norm_(original_params[::2], 1.0)
        torch.nn.utils.clip_grad_norm_(original_params[1::2], 0.25)
        original.step()
        first_replay = None
        for wrapper, params in replays:
            wrapper.grad_stats_parallel_group = group
            wrapper.tp_group = wrapper.expert_tp_group = group
            wrapper.gtp_group = wrapper.expert_gtp_group = group
            for index, param in enumerate(params):
                param.grad = torch.tensor([60.0, 80.0] if index % 2 else [3.0, 4.0], device='cuda')
            wrapper.clip_grad_norm_separate_dsa_indexer(1.0)
            wrapper.optimizer.step()
            replay = {}
            for index, (param, reference) in enumerate(zip(params, original_params)):
                torch.testing.assert_close(param.grad, reference.grad)
                torch.testing.assert_close(param, reference)
                replay[f'param.{index}'] = param.detach().clone()
                replay[f'grad.{index}'] = param.grad.clone()
                for key in ('step', 'exp_avg', 'exp_avg_sq'):
                    state = wrapper.optimizer.state[param][key]
                    torch.testing.assert_close(state, original.state[reference][key])
                    replay[f'{key}.{index}'] = state.clone()
            if first_replay is None:
                first_replay = replay
            else:
                for name, tensor in replay.items():
                    # Byte views also distinguish signed zeros and NaN payloads.
                    expected = first_replay[name]
                    assert tensor.shape == expected.shape and tensor.dtype == expected.dtype
                    assert torch.equal(
                        tensor.reshape(-1).view(torch.uint8), expected.reshape(-1).view(torch.uint8)
                    ), f'{name} differs between independent checkpoint replays'
    finally:
        dist.destroy_process_group(group)
        if owns_group:
            dist.destroy_process_group()
