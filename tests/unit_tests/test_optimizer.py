# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import io
import os
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import SGD, Adam

# FP8 recipe will be used to test precision-aware-optimizer.
from transformer_engine.pytorch.fp8 import fp8_autocast

from megatron.core.dist_checkpointing.mapping import ShardedTensor
from megatron.core.distributed import DistributedDataParallel, DistributedDataParallelConfig
from megatron.core.models.gpt.gpt_layer_specs import (
    get_gpt_layer_with_transformer_engine_spec,
    get_gpt_layer_with_transformer_engine_submodules,
)
from megatron.core.optimizer import (
    HAVE_EMERGING_OPTIMIZERS,
    ChainedOptimizer,
    OptimizerConfig,
    ParamKey,
    ParamPredicate,
    _get_megatron_emerging_optimizer,
    _get_megatron_optimizer_based_on_param_groups,
    _get_param_groups,
    check_config_overrides_consistency,
    get_megatron_optimizer,
    get_standard_config_overrides,
)
from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer
from megatron.core.optimizer.grad_scaler import DynamicGradScaler
from megatron.core.optimizer.optimizer import (
    Float16OptimizerWithFloat16Params,
    MegatronOptimizer,
    copy_optimizer_param_metadata,
    get_param_group_identifier_tuple,
)
from megatron.core.optimizer_param_scheduler import ParamGroupOverride
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer import TransformerConfig
from megatron.core.transformer.enums import AttnMaskType
from megatron.core.transformer.multi_latent_attention import (
    FusedMLASelfAttention,
    MLASelfAttentionSubmodules,
)
from megatron.core.transformer.spec_utils import build_module
from megatron.core.transformer.transformer_config import MLATransformerConfig
from megatron.core.utils import is_te_min_version, is_torch_min_version
from tests.unit_tests.test_utilities import Utils
from tests.unit_tests.test_utils import _init_distributed

try:
    # Check if FP8 block scaling is available.
    from transformer_engine.pytorch.fp8 import check_fp8_block_scaling_support

    fp8_block_scaling_available, reason_for_no_fp8_block_scaling = check_fp8_block_scaling_support()
    from transformer_engine.common.recipe import DelayedScaling, Float8BlockScaling, Format
except:
    fp8_block_scaling_available = False
    reason_for_no_fp8_block_scaling = "FP8 block scaled GEMM requires Hopper and CUDA >= 12.9."
    try:
        from transformer_engine.common.recipe import DelayedScaling
    except:
        delayed_scaling_available = False


class Net(nn.Module):
    def __init__(self, add_layernorm=False):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 6, 5)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(6, 16, 5)
        self.fc1 = nn.Linear(16 * 5 * 5, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, 10)
        if add_layernorm:
            self.q_layernorm = nn.LayerNorm(10, bias=False)
            self.k_layernorm = nn.LayerNorm(10, bias=False)
            self.layernorm = nn.LayerNorm(10, bias=False)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = torch.flatten(x, 1)  # flatten all dimensions except batch
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x


class WideResidualRetentionOptimizerNet(nn.Module):
    """Small parameter set covering retention and ordinary weight-decay routing."""

    def __init__(self):
        super().__init__()
        self.retention = nn.Parameter(torch.ones(128))
        self.retention.is_wide_residual_retention_parameter = True
        self.ordinary_vector = nn.Parameter(torch.ones(6))
        self.ordinary_matrix = nn.Parameter(torch.ones(6, 6))


def test_copy_optimizer_param_metadata_preserves_allreduce():
    source = torch.empty(1)
    destination = torch.empty_like(source)
    source.allreduce = False

    copy_optimizer_param_metadata(destination, source)

    assert destination.allreduce is False


def test_get_param_groups_scopes_alignment_to_explicit_process_group(mocker):
    """Disjoint module domains must not import each other's optimizer-group keys."""
    module_group = object()
    foreign_key = ((('lr_mult', 2.0),), False)
    get_world_size = mocker.patch("torch.distributed.get_world_size")
    all_gather_object = mocker.patch("torch.distributed.all_gather_object")

    def world_size(*, group=None):
        return 1 if group is module_group else 2

    def gather(output, local_report, *, group=None):
        output[0] = local_report  # Parameter-group keys and the norm check state (none here).
        if group is None:
            output[1] = ([foreign_key], None)

    get_world_size.side_effect = world_size
    all_gather_object.side_effect = gather
    net = Net()
    config = OptimizerConfig(optimizer='adam', lr=0.01)

    module_groups = _get_param_groups([net], config, {}, process_group=module_group)

    assert len(module_groups) == 1
    assert module_groups[0]['params'] == list(net.parameters())
    get_world_size.assert_called_once_with(group=module_group)
    assert all_gather_object.call_count == 1
    assert all_gather_object.call_args.kwargs == {'group': module_group}

    get_world_size.reset_mock()
    all_gather_object.reset_mock()
    world_groups = _get_param_groups([net], config, {})

    assert len(world_groups) == 2
    assert any(not group['params'] and group['lr_mult'] == 2.0 for group in world_groups)
    get_world_size.assert_called_once_with(group=None)
    assert all_gather_object.call_args.kwargs == {'group': None}


@patch('torch.distributed.get_world_size', return_value=1)
@patch(
    'torch.distributed.all_gather_object',
    lambda output_list, obj, **_: output_list.__setitem__(0, obj),
)
def test_get_param_groups_no_overrides(mock_get_world_size):
    net = Net()
    # NOTE: to get no overrides, supply an empty dictionary rather than None.
    param_groups = _get_param_groups([net], OptimizerConfig(optimizer='adam', lr=0.01), {})
    assert len(param_groups) == 1
    pg0 = param_groups[0]
    assert pg0.keys() == {
        'params',
        'is_expert_parallel',
        'default_config',
        'wd_mult',
        'lr_mult',
        'is_decoupled_lr',
        'is_dsa_indexer',
        'max_lr',
        'min_lr',
    }
    assert pg0['params'] == list(net.parameters())
    assert pg0['is_expert_parallel'] == False
    assert pg0['default_config'] == True
    assert pg0['wd_mult'] == 1.0
    assert pg0['lr_mult'] == 1.0
    assert pg0['is_decoupled_lr'] == False
    assert pg0['is_dsa_indexer'] == False
    assert pg0['max_lr'] == 0.01  # from the optimizer config default for lr
    assert pg0['min_lr'] is None  # from the optimizer config default.


@patch('torch.distributed.get_world_size', return_value=1)
@patch(
    'torch.distributed.all_gather_object',
    lambda output_list, obj, **_: output_list.__setitem__(0, obj),
)
def test_get_param_groups_separates_only_exact_dsa_indexer_submodules(mock_get_world_size):
    class ModelWithIndexer(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = nn.Linear(4, 4)
            self.block = nn.Module()
            self.block.indexer = nn.Linear(4, 3)
            self.indexer_aux = nn.Linear(4, 2)
            self.not_an_indexer = nn.Linear(4, 2)

    model = ModelWithIndexer()
    groups = _get_param_groups(
        [model], OptimizerConfig(optimizer='adam', lr=0.01), config_overrides={}
    )
    assert len(groups) == 2

    names_by_id = {id(param): name for name, param in model.named_parameters()}
    indexer_names = {
        names_by_id[id(param)]
        for group in groups
        if group['is_dsa_indexer']
        for param in group['params']
    }
    non_indexer_names = {
        names_by_id[id(param)]
        for group in groups
        if not group['is_dsa_indexer']
        for param in group['params']
    }

    assert indexer_names == {'block.indexer.weight', 'block.indexer.bias'}
    assert 'indexer_aux.weight' in non_indexer_names
    assert 'not_an_indexer.weight' in non_indexer_names


@patch('torch.distributed.get_world_size', return_value=1)
@patch(
    'torch.distributed.all_gather_object',
    lambda output_list, obj, **_: output_list.__setitem__(0, obj),
)
def test_get_param_groups_excludes_frozen_dsa_indexer(mock_get_world_size):
    class ModelWithIndexer(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = nn.Linear(4, 4)
            self.indexer = nn.Linear(4, 3)

    model = ModelWithIndexer()
    for param in model.indexer.parameters():
        param.requires_grad_(False)

    groups = _get_param_groups(
        [model], OptimizerConfig(optimizer='adam', lr=0.01), config_overrides={}
    )

    assert all(not group['is_dsa_indexer'] for group in groups)
    grouped_params = {param for group in groups for param in group['params']}
    assert grouped_params == set(model.backbone.parameters())


@patch('torch.distributed.get_world_size', return_value=1)
@patch(
    'torch.distributed.all_gather_object',
    lambda output_list, obj, **_: output_list.__setitem__(0, obj),
)
def test_dsa_indexer_flag_is_preserved_across_weight_decay_groups(mock_get_world_size):
    class ModelWithIndexer(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = nn.Linear(4, 4)
            self.indexer = nn.Sequential(nn.Linear(4, 3), nn.LayerNorm(3))

    model = ModelWithIndexer()
    config = OptimizerConfig(optimizer='adam', lr=0.01)
    groups = _get_param_groups([model], config, get_standard_config_overrides(config))
    indexer_groups = [group for group in groups if group['is_dsa_indexer']]

    assert {group['wd_mult'] for group in indexer_groups} == {0.0, 1.0}
    indexer_params = {param for group in indexer_groups for param in group['params']}
    assert indexer_params == {
        param for name, param in model.named_parameters() if name.startswith('indexer.')
    }


def test_separate_dsa_clipping_uses_independent_norms_and_thresholds(monkeypatch):
    import megatron.core.optimizer.optimizer as optimizer_module

    main_param = torch.nn.Parameter(torch.ones(2))
    indexer_param = torch.nn.Parameter(torch.ones(3))
    calls = []
    monkeypatch.setattr(
        optimizer_module,
        'clip_grad_by_total_norm_fp32',
        lambda params, max_norm, total_norm, use_decoupled_grad: calls.append(
            (list(params), max_norm, total_norm, use_decoupled_grad)
        ),
    )
    optimizer = type(
        '_OptimizerHarness',
        (),
        {
            'get_dsa_split_parameters': lambda self: ([indexer_param], [main_param]),
            'get_dsa_split_grad_norms': lambda self: (4.0, 2.0),
            'config': type(
                '_Config',
                (),
                {
                    'dsa_indexer_clip_grad': 0.5,
                    'use_precision_aware_optimizer_no_fp8_or_ds_fp8': False,
                    'use_precision_aware_optimizer': False,
                },
            )(),
            '_last_dsa_split_grad_norms': None,
            # The real helper, so the harness exercises the same decision production makes.
            '_uses_decoupled_grad': MegatronOptimizer._uses_decoupled_grad,
        },
    )()

    combined_norm = MegatronOptimizer.clip_grad_norm_separate_dsa_indexer(optimizer, clip_grad=1.0)

    assert combined_norm == pytest.approx((4.0**2 + 2.0**2) ** 0.5)
    assert optimizer._last_dsa_split_grad_norms == (4.0, 2.0)
    assert len(calls) == 2
    assert calls[0][0][0] is main_param
    assert calls[0][1:] == (1.0, 2.0, False)
    assert calls[1][0][0] is indexer_param
    assert calls[1][1:] == (0.5, 4.0, False)


def test_separate_dsa_clipping_reads_decoupled_grad_under_mfsdp_v1(monkeypatch):
    """The split clip must ask the parameters, not the config, where the gradient lives.

    Megatron-FSDP v1 with a precision-aware optimizer keeps gradients in `.decoupled_grad`
    while `use_precision_aware_optimizer_no_fp8_or_ds_fp8` is False. Deciding from that flag
    alone passed use_decoupled_grad=False, and clip_grad_by_total_norm_fp32 skips any parameter
    whose chosen attribute is absent -- so clipping silently did nothing.
    """
    import megatron.core.optimizer.optimizer as optimizer_module

    main_param = torch.nn.Parameter(torch.ones(2))
    indexer_param = torch.nn.Parameter(torch.ones(3))
    for param in (main_param, indexer_param):
        param.__fsdp_param__ = True

    calls = []
    monkeypatch.setattr(
        optimizer_module,
        'clip_grad_by_total_norm_fp32',
        lambda params, max_norm, total_norm, use_decoupled_grad: calls.append(
            (list(params), max_norm, total_norm, use_decoupled_grad)
        ),
    )
    optimizer = type(
        '_OptimizerHarness',
        (),
        {
            'get_dsa_split_parameters': lambda self: ([indexer_param], [main_param]),
            'get_dsa_split_grad_norms': lambda self: (4.0, 2.0),
            'config': type(
                '_Config',
                (),
                {
                    'dsa_indexer_clip_grad': 0.5,
                    'use_precision_aware_optimizer_no_fp8_or_ds_fp8': False,
                    'use_precision_aware_optimizer': True,
                },
            )(),
            '_last_dsa_split_grad_norms': None,
            '_uses_decoupled_grad': MegatronOptimizer._uses_decoupled_grad,
        },
    )()

    MegatronOptimizer.clip_grad_norm_separate_dsa_indexer(optimizer, clip_grad=1.0)

    assert len(calls) == 2
    assert calls[0][3] is True, "non-indexer group must read .decoupled_grad under MFSDP v1"
    assert calls[1][3] is True, "indexer group must read .decoupled_grad under MFSDP v1"


def test_dsa_split_parameters_follow_param_group_metadata():
    main_param = torch.nn.Parameter(torch.ones(2))
    indexer_weight = torch.nn.Parameter(torch.ones(3))
    indexer_bias = torch.nn.Parameter(torch.ones(1))
    harness = type(
        '_OptimizerHarness',
        (),
        {
            'optimizer': type(
                '_TorchOptimizer',
                (),
                {
                    'param_groups': [
                        {'params': [main_param], 'is_dsa_indexer': False},
                        {'params': [indexer_weight], 'is_dsa_indexer': True, 'wd_mult': 1.0},
                        {'params': [indexer_bias], 'is_dsa_indexer': True, 'wd_mult': 0.0},
                    ]
                },
            )()
        },
    )()

    indexer_params, non_indexer_params = MegatronOptimizer.get_dsa_split_parameters(harness)
    assert indexer_params == [indexer_weight, indexer_bias]
    assert non_indexer_params == [main_param]


def test_global_clipping_path_records_preclip_dsa_split_norms_for_logging():
    harness = type(
        '_OptimizerHarness',
        (),
        {
            'optimizer': type(
                '_TorchOptimizer', (), {'param_groups': [{'params': [], 'is_dsa_indexer': True}]}
            )(),
            'get_dsa_split_grad_norms': lambda self: (3.0, 4.0),
            '_last_dsa_split_grad_norms': None,
        },
    )()

    MegatronOptimizer._maybe_store_dsa_split_grad_norms(harness)
    assert harness._last_dsa_split_grad_norms == (3.0, 4.0)


def test_old_optimizer_param_group_metadata_defaults_to_non_indexer():
    old_group = {
        'wd_mult': 1.0,
        'lr_mult': 1.0,
        'is_expert_parallel': False,
        'is_decoupled_lr': False,
    }
    new_non_indexer_group = {**old_group, 'is_dsa_indexer': False}
    new_indexer_group = {**old_group, 'is_dsa_indexer': True}

    assert get_param_group_identifier_tuple(old_group) == get_param_group_identifier_tuple(
        new_non_indexer_group
    )
    assert get_param_group_identifier_tuple(old_group) != get_param_group_identifier_tuple(
        new_indexer_group
    )


@patch('torch.distributed.get_world_size', return_value=1)
@patch(
    'torch.distributed.all_gather_object',
    lambda output_list, obj, **_: output_list.__setitem__(0, obj),
)
def test_get_param_groups_default_overrides(mock_get_world_size):
    """Test that the default overrides are applied to the parameter groups."""
    net = Net()
    opt_config = OptimizerConfig(optimizer='adam', lr=0.01)
    config_overrides = get_standard_config_overrides(opt_config)
    check_config_overrides_consistency(opt_config, config_overrides)
    param_groups = _get_param_groups([net], opt_config, config_overrides)
    assert len(param_groups) == 2
    pg0, pg1 = param_groups
    wd_mults = {pg0['wd_mult'], pg1['wd_mult']}
    assert wd_mults == {1.0, 0.0}


@pytest.mark.parametrize("apply_wd_to_qk_layernorm", [False, True])
def test_standard_overrides_apply_weight_decay_to_wide_residual_retention(
    monkeypatch, apply_wd_to_qk_layernorm
):
    """Retention logits inherit ordinary WD despite being represented as 1-D parameters."""
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda *args, **kwargs: 1)
    monkeypatch.setattr(
        torch.distributed,
        "all_gather_object",
        lambda output, value, **kwargs: output.__setitem__(0, value),
    )
    net = WideResidualRetentionOptimizerNet()
    config = OptimizerConfig(
        optimizer='adam',
        lr=0.01,
        weight_decay=0.1,
        apply_wd_to_qk_layernorm=apply_wd_to_qk_layernorm,
    )
    overrides = get_standard_config_overrides(config)
    check_config_overrides_consistency(config, overrides)
    param_groups = _get_param_groups([net], config, overrides)

    def group_for(parameter):
        matches = [
            group for group in param_groups if any(param is parameter for param in group['params'])
        ]
        assert len(matches) == 1
        return matches[0]

    retention_group = group_for(net.retention)
    vector_group = group_for(net.ordinary_vector)
    matrix_group = group_for(net.ordinary_matrix)
    assert retention_group['wd_mult'] == 1.0
    assert vector_group['wd_mult'] == 0.0
    assert matrix_group['wd_mult'] == 1.0
    assert config.weight_decay * retention_group['wd_mult'] == pytest.approx(0.1)
    assert config.weight_decay * vector_group['wd_mult'] == 0.0


@patch('torch.distributed.get_world_size', return_value=1)
@patch(
    'torch.distributed.all_gather_object',
    lambda output_list, obj, **_: output_list.__setitem__(0, obj),
)
def test_get_param_groups_with_overrides(mock_get_world_size):
    net = Net()
    config_overrides = {
        ParamKey(
            name="*.bias",
            predicate=ParamPredicate(name="param_len_1", fn=lambda param: len(param.shape) == 1),
        ): ParamGroupOverride(wd_mult=0.0)
    }
    opt_config = OptimizerConfig(optimizer='adam', lr=0.01)
    check_config_overrides_consistency(opt_config, config_overrides)
    param_groups = _get_param_groups([net], opt_config, config_overrides)
    assert len(param_groups) == 2
    p_set = set(net.parameters())

    assert p_set == set(param_groups[0]['params']) | set(param_groups[1]['params'])
    assert len(p_set) == len(param_groups[0]['params']) + len(param_groups[1]['params'])
    assert param_groups[0]['wd_mult'] == 0.0 or param_groups[1]['wd_mult'] == 0.0
    assert param_groups[0]['wd_mult'] == 1.0 or param_groups[1]['wd_mult'] == 1.0
    assert len(param_groups[0]['params']) > 0 and len(param_groups[1]['params']) > 0


@patch('torch.distributed.get_world_size', return_value=1)
@patch(
    'torch.distributed.all_gather_object',
    lambda output_list, obj, **_: output_list.__setitem__(0, obj),
)
def test_get_param_groups_multiple_matches(mock_get_world_size):
    net = Net()

    param_groups = _get_param_groups(
        [net],
        OptimizerConfig(optimizer='adam', lr=0.01),
        {
            ParamKey(name="*.bias"): ParamGroupOverride(min_lr=1e-4, wd_mult=0.0),
            ParamKey(
                predicate=ParamPredicate(name="param_len_1", fn=lambda param: len(param.shape) == 1)
            ): ParamGroupOverride(wd_mult=0.0, min_lr=1e-4),
        },
    )
    config_overrides = {
        ParamKey(
            name="*.bias",
            predicate=ParamPredicate(name="param_len_1", fn=lambda param: len(param.shape) == 1),
        ): ParamGroupOverride(min_lr=1e-4, wd_mult=0.0)
    }
    opt_config = OptimizerConfig(optimizer='adam', lr=0.01)
    check_config_overrides_consistency(opt_config, config_overrides)
    param_groups2 = _get_param_groups([net], opt_config, config_overrides)
    assert len(param_groups) == 2
    assert param_groups == param_groups2


@patch('torch.distributed.get_world_size', return_value=1)
@patch(
    'torch.distributed.all_gather_object',
    lambda output_list, obj, **_: output_list.__setitem__(0, obj),
)
def test_get_param_groups_overlapping_matches(mock_get_world_size):
    """In this test, we see if we can have two matches that create three param groups."""
    net = Net()
    # We expect that all convolution parameters will have wd_mult=0.0
    #  However the conv1 related parameters will additionally have a different LR schedule.
    #  this should create three param groups (no match, conv1 (both wd_mult=0.0 and LR schedule), conv2 (only wd_mult=0.0))
    config_overrides = {
        ParamKey(name="*conv*"): ParamGroupOverride(wd_mult=0.0),
        ParamKey(name="*conv1*"): ParamGroupOverride(min_lr=10, max_lr=20),
    }
    opt_config = OptimizerConfig(optimizer='adam', lr=0.01)
    check_config_overrides_consistency(opt_config, config_overrides)
    param_groups = _get_param_groups([net], opt_config, config_overrides)
    assert len(param_groups) == 3
    p_set = set(net.parameters())
    assert p_set == set(param_groups[0]['params']) | set(param_groups[1]['params']) | set(
        param_groups[2]['params']
    )
    assert len(p_set) == len(param_groups[0]['params']) + len(param_groups[1]['params']) + len(
        param_groups[2]['params']
    )
    assert (
        param_groups[0]['wd_mult'] == 1.0
    ), "We expect the first param group to be the None one, which should have wd_mult=1.0"
    assert (
        param_groups[1]['wd_mult'] == 0.0
    ), "We expect the second param group to be the conv1 one, which should have wd_mult=0.0"
    assert (
        param_groups[2]['wd_mult'] == 0.0
    ), "We expect the third param group to be the conv2 one, which should have wd_mult=0.0"
    assert param_groups[1]['min_lr'] == 10
    assert param_groups[1]['max_lr'] == 20
    assert param_groups[2]['min_lr'] is None
    assert param_groups[2]['max_lr'] == 0.01


@patch('torch.distributed.get_world_size', return_value=1)
@patch(
    'torch.distributed.all_gather_object',
    lambda output_list, obj, **_: output_list.__setitem__(0, obj),
)
def test_get_param_groups_with_standard_config_overrides(apply_wd_to_qk_layernorm: bool):
    """In this test, we see if the standard config overrides are applied correctly."""

    # Initialize the model with layernorm
    net = Net()

    config = OptimizerConfig(optimizer='adam', lr=0.01)
    config_overrides = get_standard_config_overrides(config=config)
    param_groups = _get_param_groups([net], config, config_overrides)

    assert len(param_groups) == 2
    p_set = set(net.parameters())

    assert p_set == set(param_groups[0]['params']) | set(param_groups[1]['params'])
    assert len(p_set) == len(param_groups[0]['params']) + len(param_groups[1]['params'])
    assert param_groups[0]['wd_mult'] == 0.0 or param_groups[1]['wd_mult'] == 0.0
    assert param_groups[0]['wd_mult'] == 1.0 or param_groups[1]['wd_mult'] == 1.0
    assert len(param_groups[0]['params']) > 0 and len(param_groups[1]['params']) > 0

    # Both param groups should have 5 parameters.
    # Param group A (wd_mult=1.0): conv1.weight, conv2.weight, fc1.weight, fc2.weight, fc3.weight
    # Param group B (wd_mult=0.0): conv1.bias, conv2.bias, fc1.bias, fc2.bias, fc3.bias
    assert len(param_groups[0]['params']) == 5, (
        f"Expected 5 parameters in the first param group, "
        f"but got {len(param_groups[0]['params'])}"
    )
    assert len(param_groups[1]['params']) == 5, (
        f"Expected 5 parameters in the second param group, "
        f"but got {len(param_groups[1]['params'])}"
    )


@patch('torch.distributed.get_world_size', return_value=1)
@patch(
    'torch.distributed.all_gather_object',
    lambda output_list, obj, **_: output_list.__setitem__(0, obj),
)
def test_get_param_groups_appling_wd_to_qk_layernorm(apply_wd_to_qk_layernorm: bool):
    """In this test, we see if the `apply_wd_to_qk_layernorm` config is applied correctly."""

    # Initialize the model with layernorm
    net = Net(add_layernorm=True)

    config = OptimizerConfig(
        optimizer='adam', lr=0.01, apply_wd_to_qk_layernorm=apply_wd_to_qk_layernorm
    )
    config_overrides = get_standard_config_overrides(config=config)
    param_groups = _get_param_groups([net], config, config_overrides)

    assert len(param_groups) == 2
    p_set = set(net.parameters())

    assert p_set == set(param_groups[0]['params']) | set(param_groups[1]['params'])
    assert len(p_set) == len(param_groups[0]['params']) + len(param_groups[1]['params'])
    assert param_groups[0]['wd_mult'] == 1.0
    assert param_groups[1]['wd_mult'] == 0.0

    # There are two param groups, having 7, and 6 parameters respectively.
    # Param group A (wd_mult=1.0): conv1.weight, conv2.weight, fc1.weight, fc2.weight, fc3.weight,
    #    q_layernorm.weight, k_layernorm.weight
    # Param group B (wd_mult=0.0): conv1.bias, conv2.bias, fc1.bias, fc2.bias, fc3.bias,
    #    layernorm.weight
    assert len(param_groups[0]['params']) == 7, (
        f"Expected 5 parameters in the first param group, "
        f"but got {len(param_groups[0]['params'])}"
    )
    assert len(param_groups[1]['params']) == 6, (
        f"Expected 6 parameters in the second param group, "
        f"but got {len(param_groups[1]['params'])}"
    )


def test_chained_optimizer():
    net = Net()
    optimizer_1 = Adam(list(net.parameters())[:2], lr=0.01)
    optimizer_2 = SGD(list(net.parameters())[2:], lr=0.1, momentum=0.9)
    chained_optimizer = ChainedOptimizer([optimizer_1, optimizer_2])

    # Test the chained optimizer's param groups is a reference of the underlying optimizers' param groups
    assert optimizer_1.param_groups[0]["lr"] == 0.01
    chained_optimizer.param_groups[0]["lr"] = 0.02
    assert optimizer_1.param_groups[0]["lr"] == 0.02

    # Test the chained optimizer's state is a reference of the underlying optimizers' state
    # 1. run step on optimizers, make sure there is state
    assert len(chained_optimizer.state) == 0
    input = torch.randn(1, 3, 32, 32)
    output = net(input)
    output.sum().backward()
    optimizer_1.step()
    optimizer_2.step()
    assert len(chained_optimizer.state) != 0

    # 2. check the state is a reference
    assert not list(optimizer_1.state.values())[0]["exp_avg"].is_cuda
    assert not list(optimizer_2.state.values())[0]["momentum_buffer"].is_cuda

    def to_cuda(d):
        for k, v in d.items():
            if isinstance(v, torch.Tensor):
                d[k] = v.to("cuda")
            elif isinstance(v, dict):
                to_cuda(v)
        return d

    for k, v in chained_optimizer.state.items():
        chained_optimizer.state[k] = to_cuda(v)

    assert list(optimizer_1.state.values())[0]["exp_avg"].is_cuda
    assert list(optimizer_2.state.values())[0]["momentum_buffer"].is_cuda


def test_chained_optimizer_get_parameters():
    """Test ChainedOptimizer.get_parameters() aggregates params from all sub-optimizers.

    Regression test: without the get_parameters() override, ChainedOptimizer would
    access self.optimizer which asserts only one optimizer exists, failing with VPP/MoE.
    """

    class MockOptimizer:
        """Mock that mimics MegatronOptimizer's get_parameters() interface."""

        def __init__(self, params):
            self.params = list(params)
            self.param_groups = [{"params": self.params}]

        def get_parameters(self):
            return self.params

    net = Net()
    all_params = list(net.parameters())

    # Test empty
    assert ChainedOptimizer([]).get_parameters() == []

    # Test single optimizer
    opt1 = MockOptimizer(all_params[:3])
    assert ChainedOptimizer([opt1]).get_parameters() == opt1.params

    # Test multiple optimizers (the case that previously failed)
    opt2 = MockOptimizer(all_params[3:6])
    opt3 = MockOptimizer(all_params[6:])
    chained = ChainedOptimizer([opt1, opt2, opt3])
    result = chained.get_parameters()

    assert len(result) == len(all_params)
    assert result == opt1.params + opt2.params + opt3.params


def test_chained_optimizer_reports_unsuccessful_when_grad_norm_skipped():
    """Test ChainedOptimizer reports skipped large-gradient updates as unsuccessful."""
    from megatron.core import parallel_state

    class MockOptimizer:
        """Mock that mimics the ChainedOptimizer step interface."""

        def __init__(self, param, config):
            self.config = config
            self.param = param
            self.param_groups = [{"params": [param]}]
            self.step_called = False
            self.is_stub_optimizer = False

        def prepare_grads(self):
            return False

        def get_grad_norm(self):
            return 2.0

        def get_parameters(self):
            return [self.param]

        def get_grad_stats_parallel_group(self):
            return parallel_state.get_model_parallel_group()

        def has_grad_norm_group(self, grad_norm_group):
            return False

        def get_grads_for_grad_norm(self, grad_norm_group=None):
            return []

        def step_with_ready_grads(self):
            self.step_called = True
            return True

    Utils.initialize_model_parallel()
    try:
        config = OptimizerConfig(clip_grad=0.0, grad_norm_skip_threshold=1.0)
        param = torch.nn.Parameter(torch.ones(2, 2, device='cuda'))
        param.grad = torch.ones_like(param)
        optimizer = MockOptimizer(param, config)
        chained_optimizer = ChainedOptimizer([optimizer])

        update_successful, grad_norm, num_zeros_in_grad = chained_optimizer.step()

        assert update_successful is False
        assert grad_norm == 2.0
        assert num_zeros_in_grad is None
        assert optimizer.step_called is False
        torch.testing.assert_close(param.grad, torch.ones_like(param.grad))
    finally:
        Utils.destroy_model_parallel()


def test_chained_optimizer_does_not_skip_update_for_large_mtp_grads():
    """MTP grad magnitude does not influence the grad-norm skip check.

    The skip threshold is evaluated against the main gradient norm only.
    Even when MTP grads produce a norm far above the skip threshold, the
    update proceeds as long as the main norm is within bounds.
    """
    from megatron.core import parallel_state

    class MockOptimizer:
        """Mock that exposes real MTP grads for group-norm computation."""

        def __init__(self, main_param, mtp_param, config):
            self.config = config
            self.main_param = main_param
            self.mtp_param = mtp_param
            self.param_groups = [{"params": [main_param, mtp_param]}]
            self.step_called = False
            self.is_stub_optimizer = False

        def prepare_grads(self):
            return False

        def get_grad_norm(self):
            # Main grad norm safely below grad_norm_skip_threshold.
            return 0.5

        def get_parameters(self):
            return [self.main_param, self.mtp_param]

        def get_grad_stats_parallel_group(self):
            return parallel_state.get_model_parallel_group()

        def has_grad_norm_group(self, grad_norm_group):
            return True

        def get_grads_for_grad_norm(self, grad_norm_group=None):
            return [self.mtp_param.grad]

        def step_with_ready_grads(self):
            self.step_called = True
            return True

    Utils.initialize_model_parallel()
    try:
        skip_threshold = 1.0
        config = OptimizerConfig(clip_grad=1.0, grad_norm_skip_threshold=skip_threshold)
        main_param = torch.nn.Parameter(torch.ones(2, 2, device='cuda'))
        main_param.grad = torch.full_like(main_param, 0.25)
        mtp_param = torch.nn.Parameter(torch.ones(2, 2, device='cuda'))
        mtp_param.grad_norm_group = 'mtp'
        # MTP grad norm (~20) is far above skip_threshold (1.0).
        mtp_param.grad = torch.full_like(mtp_param, 10.0)

        optimizer = MockOptimizer(main_param, mtp_param, config)
        chained_optimizer = ChainedOptimizer([optimizer])

        update_successful, grad_norm, num_zeros_in_grad = chained_optimizer.step()

        # MTP group norm was computed and exceeds the skip threshold ...
        mtp_group_norm = chained_optimizer.grad_norms_by_group.get('mtp', 0.0)
        assert mtp_group_norm > skip_threshold
        # ... yet the update was not skipped, because skip uses the main norm only.
        assert update_successful is True
        assert optimizer.step_called is True
    finally:
        Utils.destroy_model_parallel()


def test_mtp_grad_separation():
    """Test that grad-norm helpers separate gradients based on grad_norm_group."""
    from megatron.core.optimizer.optimizer import MegatronOptimizer

    class MockOptimizer:
        """Minimal mock of MegatronOptimizer for testing grad filtering."""

        _filter_grads_for_norm = MegatronOptimizer._filter_grads_for_norm
        get_grads_for_grad_norm = MegatronOptimizer.get_grads_for_grad_norm

        def __init__(self, params):
            self.params = list(params)
            self.config = OptimizerConfig(optimizer='adam', lr=0.01)

        def get_parameters(self):
            return self.params

    Utils.initialize_model_parallel()
    try:
        # Create params: 2 main + 2 MTP
        main_params = [torch.nn.Parameter(torch.randn(4, 4).cuda()) for _ in range(2)]
        mtp_params = [torch.nn.Parameter(torch.randn(4, 4).cuda()) for _ in range(2)]
        for p in mtp_params:
            p.grad_norm_group = 'mtp'

        # Assign gradients
        all_params = main_params + mtp_params
        for p in all_params:
            p.grad = torch.randn_like(p)

        mock_opt = MockOptimizer(all_params)

        main_grads = mock_opt.get_grads_for_grad_norm()
        mtp_grads = mock_opt.get_grads_for_grad_norm('mtp')

        assert len(main_grads) == 2
        assert len(mtp_grads) == 2

        # Verify the grads match the expected params
        for grad, param in zip(main_grads, main_params):
            assert torch.equal(grad, param.grad)
        for grad, param in zip(mtp_grads, mtp_params):
            assert torch.equal(grad, param.grad)
    finally:
        Utils.destroy_model_parallel()


def test_mtp_grad_separation_no_mtp_params():
    """Test that without a registered separate grad-norm group, all grads go to main."""
    from megatron.core.optimizer.optimizer import MegatronOptimizer

    class MockOptimizer:
        _filter_grads_for_norm = MegatronOptimizer._filter_grads_for_norm
        get_grads_for_grad_norm = MegatronOptimizer.get_grads_for_grad_norm

        def __init__(self, params):
            self.params = list(params)
            self.config = OptimizerConfig(optimizer='adam', lr=0.01)

        def get_parameters(self):
            return self.params

    Utils.initialize_model_parallel()
    try:
        params = [torch.nn.Parameter(torch.randn(4, 4).cuda()) for _ in range(3)]
        for p in params:
            p.grad = torch.randn_like(p)

        mock_opt = MockOptimizer(params)

        main_grads = mock_opt.get_grads_for_grad_norm()
        mtp_grads = mock_opt.get_grads_for_grad_norm('mtp')

        assert len(main_grads) == 3
        assert len(mtp_grads) == 0
    finally:
        Utils.destroy_model_parallel()


def test_unregistered_grad_norm_group_raises():
    """Unknown grad-norm groups fail fast instead of silently joining the main norm."""
    from megatron.core.optimizer.optimizer import MegatronOptimizer

    class MockOptimizer:
        _filter_grads_for_norm = MegatronOptimizer._filter_grads_for_norm
        get_grads_for_grad_norm = MegatronOptimizer.get_grads_for_grad_norm

        def __init__(self, params):
            self.params = list(params)
            self.config = OptimizerConfig(optimizer='adam', lr=0.01)

        def get_parameters(self):
            return self.params

    param = torch.nn.Parameter(torch.randn(4, 4).cuda())
    param.grad_norm_group = 'unregistered'
    param.grad = torch.randn_like(param)

    with pytest.raises(ValueError, match="Unknown grad_norm_group"):
        MockOptimizer([param]).get_grads_for_grad_norm()


def test_has_grad_norm_group():
    """has_grad_norm_group reflects whether any param is in the requested group."""
    from megatron.core.optimizer.optimizer import MegatronOptimizer

    class MockOptimizer:
        has_grad_norm_group = MegatronOptimizer.has_grad_norm_group
        get_grad_stats_parallel_group = MegatronOptimizer.get_grad_stats_parallel_group

        def __init__(self, params):
            self.params = list(params)
            self.config = OptimizerConfig(optimizer='adam', lr=0.01)

        def get_parameters(self):
            return self.params

    Utils.initialize_model_parallel()
    try:
        plain = [torch.nn.Parameter(torch.randn(4, 4).cuda()) for _ in range(2)]
        assert MockOptimizer(plain).has_grad_norm_group('mtp') is False

        tagged = torch.nn.Parameter(torch.randn(4, 4).cuda())
        tagged.grad_norm_group = 'mtp'
        assert MockOptimizer(plain + [tagged]).has_grad_norm_group('mtp') is True

    finally:
        Utils.destroy_model_parallel()


def test_mtp_grad_clipping_uses_separate_norms():
    """clip_grad_norm clips MTP params by their own norm, independently of main params."""
    from megatron.core.optimizer.optimizer import MegatronOptimizer

    class MockOptimizer:
        _filter_grads_for_norm = MegatronOptimizer._filter_grads_for_norm
        get_grads_for_grad_norm = MegatronOptimizer.get_grads_for_grad_norm
        get_grad_norm = MegatronOptimizer.get_grad_norm
        get_grad_stats_parallel_group = MegatronOptimizer.get_grad_stats_parallel_group
        has_grad_norm_group = MegatronOptimizer.has_grad_norm_group
        _compute_grad_norms_by_group = MegatronOptimizer._compute_grad_norms_by_group
        _uses_decoupled_grad = MegatronOptimizer._uses_decoupled_grad
        clip_grad_norm = MegatronOptimizer.clip_grad_norm

        def __init__(self, params):
            self.params = list(params)
            self.config = OptimizerConfig(optimizer='adam', lr=0.01)

        def get_parameters(self):
            return self.params

    Utils.initialize_model_parallel()
    try:
        clip = 1.0
        # Main param: large grad (norm >> clip) -> should be scaled down.
        main_param = torch.nn.Parameter(torch.randn(4, 4).cuda())
        main_param.grad = torch.full((4, 4), 10.0, device='cuda')
        main_norm_before = main_param.grad.norm().item()
        # MTP param: tiny grad (norm < clip) -> below threshold, should be untouched.
        mtp_param = torch.nn.Parameter(torch.randn(4, 4).cuda())
        mtp_param.grad_norm_group = 'mtp'
        mtp_param.grad = torch.full((4, 4), 1e-3, device='cuda')
        mtp_grad_before = mtp_param.grad.clone()

        opt = MockOptimizer([main_param, mtp_param])
        returned_norm = opt.clip_grad_norm(clip)

        # Returned norm excludes MTP and reflects only the main params.
        torch.testing.assert_close(float(returned_norm), main_norm_before, rtol=1e-4, atol=1e-4)
        # Main grads were clipped down toward the threshold.
        assert main_param.grad.norm().item() < main_norm_before
        # MTP grads, below the clip threshold, are clipped independently and left unchanged.
        torch.testing.assert_close(mtp_param.grad, mtp_grad_before)
        assert 'mtp' in opt.grad_norms_by_group
    finally:
        Utils.destroy_model_parallel()


def test_precision_aware_fused_adam():
    try:
        from transformer_engine.pytorch.optimizers import FusedAdam
    except ImportError:
        # Older versions of TE don't have FusedAdam.
        return

    import inspect

    adam_args = inspect.signature(FusedAdam).parameters
    arg_names = ["master_weight_dtype", "exp_avg_dtype", "exp_avg_sq_dtype", "use_decoupled_grad"]
    for name in arg_names:
        if name not in adam_args:
            # Skip the test if TE doesn't support precision aware FusedAdam.
            return

    tensor = torch.rand(278011, dtype=torch.bfloat16).cuda()
    params_1 = [torch.nn.Parameter(tensor.float())]  # FP32 reference
    params_2 = [torch.nn.Parameter(tensor.clone())]  # BF16

    options = {"lr": 1, "betas": (0.1, 0.25), "eps": 1e-08, "weight_decay": 0, "amsgrad": False}

    optimizer_1 = FusedAdam(params_1, **options)
    optimizer_2 = FusedAdam(params_2, master_weights=True, use_decoupled_grad=True, **options)

    for _ in range(1000):
        for p_1, p_2 in zip(params_1, params_2):
            p_1.grad = torch.rand_like(p_1)
            p_2.decoupled_grad = p_1.grad.clone()

        optimizer_1.step()
        optimizer_2.step()

        master_params = [optimizer_2.get_unscaled_state(p, "master_param") for p in params_2]
        for p_1, p_2 in zip(params_1, master_params):
            bytes_1 = p_1.data.view(torch.uint8)
            bytes_2 = p_2.data.view(torch.uint8)
            # Make sure bit-wise matched
            assert torch.all(bytes_1 == bytes_2)

        for p_1, p_2 in zip(params_1, params_2):
            bytes_1 = p_1.data.bfloat16().view(torch.uint8)
            bytes_2 = p_2.data.view(torch.uint8)
            # Make sure bit-wise matched
            assert torch.all(bytes_1 == bytes_2)


@pytest.mark.skipif(
    not is_te_min_version("1.13.0"), reason="TE 1.13.0 is required for precision aware optimizer"
)
@pytest.mark.parametrize("precision", ['bf16', 'fp8'])
@pytest.mark.parametrize("main_params_dtype", [torch.float32, torch.float16])
@pytest.mark.parametrize("main_grads_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(
    # use the same dtype for exp_avg and exp_avg_sq to reduce the number of tests
    "moment_dtype",
    [torch.float32, torch.float16, torch.bfloat16, torch.uint8],
)
@pytest.mark.skip(reason="inconsistent ci test runs resulting in NCCL errors")
def test_precision_aware_optimizer(
    precision: str,
    main_params_dtype: torch.dtype,
    main_grads_dtype: torch.dtype,
    moment_dtype: torch.dtype,
):
    # Skip because bf16 optimizer states are not supported before TE 2.3.0
    if (moment_dtype == torch.bfloat16) and not is_te_min_version("2.3.0"):
        pytest.skip("bfloat16 for moment_dtype requires TE >= 2.3.0")

    if precision == 'fp8':
        if not fp8_block_scaling_available:
            fp8_recipe = "delayed"
            fp8_recipe_settings = DelayedScaling()
        else:
            fp8_recipe = "blockwise"
            fp8_recipe_settings = Float8BlockScaling(fp8_format=Format.E4M3)
    else:
        fp8_recipe = None
        fp8_recipe_settings = None

    world = int(os.getenv('WORLD_SIZE', '1'))
    rank = int(os.getenv('RANK', '0'))

    # Setup: distributed, model, mock_args.
    _init_distributed(world, rank)
    Utils.initialize_model_parallel()

    # First create baseline model with float32 optimizer states
    baseline_model = torch.nn.Linear(100, 100, bias=False, dtype=torch.bfloat16, device='cuda')
    baseline_model.requires_grad_(True)
    baseline_model.weight.data.fill_(1.0)
    baseline_ddp_config = DistributedDataParallelConfig(use_distributed_optimizer=True)
    baseline_model = DistributedDataParallel(
        TransformerConfig(num_attention_heads=1, num_layers=1), baseline_ddp_config, baseline_model
    )
    baseline_optimizer_config = OptimizerConfig(
        optimizer='adam',
        lr=0.01,
        bf16=True,
        use_distributed_optimizer=True,
        use_precision_aware_optimizer=False,
        main_params_dtype=torch.float32,
        main_grads_dtype=torch.float32,
        exp_avg_dtype=torch.float32,
        exp_avg_sq_dtype=torch.float32,
    )
    baseline_optim = get_megatron_optimizer(baseline_optimizer_config, [baseline_model])

    # Create test model with specified dtypes for optimizer states
    test_model = torch.nn.Linear(100, 100, bias=False, dtype=torch.bfloat16, device='cuda')
    test_model.requires_grad_(True)
    test_model.weight.data.fill_(1.0)
    ddp_config = DistributedDataParallelConfig(use_distributed_optimizer=True)
    test_model = DistributedDataParallel(
        TransformerConfig(num_attention_heads=1, num_layers=1), ddp_config, test_model
    )
    test_optimizer_config = OptimizerConfig(
        optimizer='adam',
        lr=0.01,
        bf16=True,
        fp8_recipe=fp8_recipe,
        use_distributed_optimizer=True,
        use_precision_aware_optimizer=True,
        main_params_dtype=main_params_dtype,
        main_grads_dtype=main_grads_dtype,
        exp_avg_dtype=moment_dtype,
        exp_avg_sq_dtype=moment_dtype,
    )
    test_optim = get_megatron_optimizer(test_optimizer_config, [test_model])

    # Use same input for both models
    input = torch.randn(8, 100, dtype=torch.bfloat16, device='cuda')

    # Run model
    def run_model(model, input, optim, fp8_recipe, fp8_recipe_settings):
        if not fp8_recipe:
            output = model(input)
        else:
            with fp8_autocast(enabled=True, fp8_recipe=fp8_recipe_settings):
                output = model(input)
        loss = output.sum()
        loss.backward()
        optim.step()
        return loss.item(), optim.get_grad_norm()

    # Run baseline model and test model
    baseline_loss, baseline_grad_norm = run_model(
        baseline_model, input, baseline_optim, fp8_recipe, fp8_recipe_settings
    )
    test_loss, test_grad_norm = run_model(
        test_model, input, test_optim, fp8_recipe, fp8_recipe_settings
    )

    rtol, atol = 1.6e-2, 1e-5

    # Compare grad norms - allow small difference due to precision
    torch.testing.assert_close(test_grad_norm, baseline_grad_norm, atol=atol, rtol=rtol)

    # Compare losses - allow small difference due to precision
    torch.testing.assert_close(test_loss, baseline_loss, atol=atol, rtol=rtol)

    # Save and reload state dict for the test model
    state_dict = test_optim.state_dict()
    test_optim.load_state_dict(state_dict)


@pytest.mark.parametrize("use_precision_aware", [True, False])
def test_distrib_optimizer_save_load_with_non_tensor_state(use_precision_aware):
    """Test that save/load of distributed optimizer handles non-tensor state entries.

    Optimizers may store non-tensor entries (e.g. `found_inf: bool`) in the per-parameter
    state dict. The distrib_optimizer's _get_main_param_and_optimizer_states and
    _set_main_param_and_optimizer_states must skip these to avoid crashes when calling
    tensor operations (.copy_(), get_unscaled_state, set_scaled_state) on non-tensors.

    Tests both the precision-aware path (TE FusedAdam with scaled states) and the
    non-precision-aware path (standard optimizer with .copy_()).
    """
    if use_precision_aware:
        try:
            from transformer_engine.pytorch.optimizers import FusedAdam
        except ImportError:
            pytest.skip("TE FusedAdam not available")

        import inspect

        adam_args = inspect.signature(FusedAdam).parameters
        arg_names = [
            "master_weight_dtype",
            "exp_avg_dtype",
            "exp_avg_sq_dtype",
            "use_decoupled_grad",
        ]
        for name in arg_names:
            if name not in adam_args:
                pytest.skip("TE FusedAdam does not support precision-aware args")

    world = int(os.getenv('WORLD_SIZE', '1'))
    rank = int(os.getenv('RANK', '0'))

    _init_distributed(world, rank)
    Utils.initialize_model_parallel()

    model = torch.nn.Linear(100, 100, bias=False, dtype=torch.bfloat16, device='cuda')
    model.requires_grad_(True)
    model.weight.data.fill_(1.0)
    ddp_config = DistributedDataParallelConfig(use_distributed_optimizer=True)
    model = DistributedDataParallel(
        TransformerConfig(num_attention_heads=1, num_layers=1), ddp_config, model
    )

    optimizer_config = OptimizerConfig(
        optimizer='adam',
        lr=0.01,
        bf16=True,
        use_distributed_optimizer=True,
        use_precision_aware_optimizer=use_precision_aware,
        main_params_dtype=torch.float32,
        main_grads_dtype=torch.float32,
        exp_avg_dtype=torch.float32,
        exp_avg_sq_dtype=torch.float32,
    )
    optim = get_megatron_optimizer(optimizer_config, [model])

    # Run a training step to populate optimizer state
    input_data = torch.randn(8, 100, dtype=torch.bfloat16, device='cuda')
    output = model(input_data)
    loss = output.sum()
    loss.backward()
    optim.step()

    # Access the underlying distrib_optimizer
    distrib_optim = optim.chained_optimizers[0]
    if use_precision_aware:
        assert distrib_optim.config.use_precision_aware_optimizer_no_fp8_or_ds_fp8

    # Inject non-tensor entries into optimizer state (simulates found_inf, etc.)
    inner_optimizer = distrib_optim.optimizer
    for param in inner_optimizer.state:
        inner_optimizer.state[param]['found_inf'] = False
        inner_optimizer.state[param]['non_tensor_int'] = 42

    # Test 1: _get_main_param_and_optimizer_states should skip non-tensor entries
    for gbuf_range_maps in distrib_optim.gbuf_ranges:
        for gbuf_range_map_for_all_buckets in gbuf_range_maps.values():
            for gbuf_range_map in gbuf_range_map_for_all_buckets:
                for model_param in gbuf_range_map["param_map"]:
                    tensors = distrib_optim._get_main_param_and_optimizer_states(model_param)
                    for k, v in tensors.items():
                        assert isinstance(
                            v, torch.Tensor
                        ), f"Non-tensor value for key '{k}': {type(v)}"

    # Test 2: Full save/load roundtrip via dp_reshardable path
    saved_state = distrib_optim.get_parameter_state_dp_reshardable()

    # Verify saved state doesn't contain non-tensor entries (except metadata keys)
    metadata_keys = {"per_bucket_numel", "per_bucket_numel_unpadded"}
    for key, value in saved_state.items():
        if key in metadata_keys:
            continue
        for dtype, buckets_state in value.items():
            for bucket_state in buckets_state:
                for param_dict in bucket_state:
                    for k, v in param_dict.items():
                        if k in ('gbuf_local_start', 'gbuf_local_end', 'padding'):
                            continue
                        assert isinstance(
                            v, torch.Tensor
                        ), f"Non-tensor in saved state key '{k}': {type(v)}"

    # Test 3: load_parameter_state_from_dp_reshardable should not crash
    # Add 'padding' key required by the load path (normally added by fully_reshardable save)
    for key, value in saved_state.items():
        if key in metadata_keys:
            continue
        for dtype, buckets_state in value.items():
            for bucket_state in buckets_state:
                for param_dict in bucket_state:
                    param_dict['padding'] = False
    distrib_optim.load_parameter_state_from_dp_reshardable(saved_state)

    # Test 4: Inject non-tensor entries directly into the saved state and verify load handles them
    for key, value in saved_state.items():
        if key in metadata_keys:
            continue
        for dtype, buckets_state in value.items():
            for bucket_state in buckets_state:
                for param_dict in bucket_state:
                    param_dict['found_inf'] = False
                    param_dict['step_count'] = 42

    # This should not crash - non-tensor entries should be skipped
    distrib_optim.load_parameter_state_from_dp_reshardable(saved_state)


@pytest.mark.parametrize("use_distributed_optimizer", [False, True])
@pytest.mark.parametrize("precision", ['bf16', 'fp32'])
def test_optim_sharded_state_dict(use_distributed_optimizer: bool, precision: str):
    world = int(os.getenv('WORLD_SIZE', '1'))
    rank = int(os.getenv('RANK', '0'))

    # Setup: distributed, model, mock_args.
    _init_distributed(world, rank)
    Utils.initialize_model_parallel()
    model = torch.nn.Linear(100, 100, bias=False, dtype=torch.bfloat16, device='cuda')
    model.requires_grad_(True)
    model.weight.data.fill_(1.0)
    ddp_config = DistributedDataParallelConfig(use_distributed_optimizer=use_distributed_optimizer)
    model = DistributedDataParallel(
        TransformerConfig(num_attention_heads=1, num_layers=1), ddp_config, model
    )
    for param in model.parameters():
        assert param.requires_grad

    if precision == 'bf16':
        optimizer_config = OptimizerConfig(
            optimizer='adam', bf16=True, use_distributed_optimizer=use_distributed_optimizer
        )
    elif precision == 'fp32':
        optimizer_config = OptimizerConfig(
            optimizer='adam',
            bf16=False,
            fp16=False,
            use_distributed_optimizer=use_distributed_optimizer,
        )
    optim = get_megatron_optimizer(optimizer_config, [model])

    model_sharded_state_dict = model.sharded_state_dict()
    metadata = {'distrib_optim_sharding_type': 'fully_reshardable'}
    if precision == 'bf16' or use_distributed_optimizer:
        sharded_state_dict = optim.sharded_state_dict(
            model_sharded_state_dict, metadata=metadata, is_loading=True
        )
    else:
        sharded_state_dict = optim.sharded_state_dict(model_sharded_state_dict)

    if 'optimizer' in sharded_state_dict and 'state' in sharded_state_dict['optimizer']:
        assert (
            'common_step' not in sharded_state_dict['optimizer']['state']
            or sharded_state_dict['optimizer']['state']['common_step'] is not None
        ), "Found 'optimizer.state.common_step=None' in sharded state dict."


def test_optimizer_reload_model_params():
    world = int(os.getenv('WORLD_SIZE', '1'))
    rank = int(os.getenv('RANK', '0'))
    _init_distributed(world, rank)
    Utils.initialize_model_parallel()

    model = Net().bfloat16().cuda()
    # Initial values of model params are 1.
    for param in model.parameters():
        param.data.fill_(1.0)
    ddp_config = DistributedDataParallelConfig(use_distributed_optimizer=True)
    model = DistributedDataParallel(
        TransformerConfig(num_attention_heads=1, num_layers=1), ddp_config, model
    )
    optimizer_config = OptimizerConfig(optimizer='adam', bf16=True, use_distributed_optimizer=True)
    optim = get_megatron_optimizer(optimizer_config, [model])

    # Set all model params to 2.
    for param in model.parameters():
        param.data.fill_(2.0)

    # Although model params are 2 now, but we haven't called reload_model_params() yet, so
    # main_params should be 1.
    for group in optim.param_groups:
        for main_param in group['params']:
            assert main_param.dtype == torch.float32
            torch.testing.assert_close(
                main_param, torch.empty_like(main_param).fill_(1.0), atol=0, rtol=0
            )

    # Copy model params to main_params, so main_params should be 2 now.
    optim.reload_model_params()
    for group in optim.param_groups:
        for main_param in group['params']:
            assert main_param.dtype == torch.float32
            torch.testing.assert_close(
                main_param, torch.empty_like(main_param).fill_(2.0), atol=0, rtol=0
            )

    # Create a new state_dict with all params set to 3.
    state_dict = model.state_dict()
    new_state_dict = {}
    for name, param in state_dict.items():
        new_state_dict[name] = torch.empty_like(param).fill_(3.0)

    # Initialize main_params with the new state_dict, so main_params should be 3 now, but model
    # params should still be 2.
    optim.reload_model_params(new_state_dict)
    for param in model.parameters():
        torch.testing.assert_close(param, torch.empty_like(param).fill_(2.0), atol=0, rtol=0)
    for group in optim.param_groups:
        for main_param in group['params']:
            assert main_param.dtype == torch.float32
            torch.testing.assert_close(
                main_param, torch.empty_like(main_param).fill_(3.0), atol=0, rtol=0
            )


def test_distributed_optimizer_synthesizes_fused_qkv_down_weight_for_state_dict_matching():
    if not is_te_min_version("1.10.0"):
        pytest.skip("Requires TE >= 1.10.0")

    Utils.initialize_model_parallel(1, 1)
    model_parallel_cuda_manual_seed(123)
    try:
        transformer_config = MLATransformerConfig(
            num_layers=2,
            hidden_size=12,
            num_attention_heads=4,
            use_cpu_initialization=True,
            q_lora_rank=32,
            kv_lora_rank=32,
            qk_head_dim=128,
            v_head_dim=128,
            qk_pos_emb_head_dim=64,
            rope_type="rope",
            rotary_base=10000,
            original_max_position_embeddings=32,
        )
        submodules = get_gpt_layer_with_transformer_engine_submodules(
            multi_latent_attention=True, mla_down_proj_fusion=True
        ).self_attention.submodules
        assert isinstance(submodules, MLASelfAttentionSubmodules)
        fused_mla = FusedMLASelfAttention(
            transformer_config,
            submodules,
            layer_number=1,
            attn_mask_type=AttnMaskType.causal,
            pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
        )

        model = nn.Module()
        model.decoder = nn.Module()
        model.decoder.layers = nn.ModuleList([nn.Module()])
        model.decoder.layers[0].self_attention = fused_mla

        prefix = "module.decoder.layers.0.self_attention."
        sharded_state_dict = fused_mla.sharded_state_dict(prefix=prefix)
        q_key = next(k for k in sharded_state_dict if k.endswith("linear_q_down_proj.weight"))
        kv_key = next(k for k in sharded_state_dict if k.endswith("linear_kv_down_proj.weight"))
        fused_key = f"{prefix}{next(k for k in fused_mla.state_dict() if k.endswith('linear_qkv_down_proj.weight'))}"
        q_weight = sharded_state_dict[q_key].data
        kv_weight = sharded_state_dict[kv_key].data
        state_dict = {q_key: q_weight, kv_key: kv_weight}

        DistributedOptimizer._synthesize_state_dict_params_for_model(state_dict, model)

        assert fused_key in state_dict
        assert q_key not in state_dict
        assert kv_key not in state_dict
        torch.testing.assert_close(state_dict[fused_key], torch.cat([q_weight, kv_weight], dim=0))
    finally:
        Utils.destroy_model_parallel()


def test_distributed_optimizer_reload_main_params_from_fused_mla_canonical_state_dict():
    """Fused-LN MLA keeps the input LayerNorm params on linear_qkv_down_proj at runtime while the
    checkpoint keeps them fused on linear_qkv_down_proj.layer_norm_*; reloading main
    params through a DDP-wrapped model must still match every parameter."""
    if not is_te_min_version("1.10.0"):
        pytest.skip("Requires TE >= 1.10.0")

    Utils.initialize_model_parallel(1, 1)
    model_parallel_cuda_manual_seed(123)
    try:
        transformer_config = MLATransformerConfig(
            num_layers=1,
            hidden_size=12,
            num_attention_heads=4,
            use_cpu_initialization=True,
            bf16=True,
            q_lora_rank=32,
            kv_lora_rank=32,
            qk_head_dim=128,
            v_head_dim=128,
            qk_pos_emb_head_dim=64,
            rope_type="rope",
            rotary_base=10000,
            original_max_position_embeddings=32,
            mla_down_proj_fusion=True,
        )
        layer_spec = get_gpt_layer_with_transformer_engine_spec(
            multi_latent_attention=True, mla_down_proj_fusion=True
        )
        layer = build_module(layer_spec, config=transformer_config, layer_number=1)
        if not layer.submodules_config.sharded_state_dict_keys_map:
            pytest.skip("Backend does not fuse the input LayerNorm into the MLA down-projection")
        runtime_names = [name for name, _ in layer.named_parameters()]
        assert any("linear_qkv_down_proj.layer_norm_" in name for name in runtime_names)

        model = nn.Module()
        model.decoder = nn.Module()
        model.decoder.layers = nn.ModuleList([layer])
        model = model.bfloat16().cuda()
        ddp_config = DistributedDataParallelConfig(use_distributed_optimizer=True)
        model = DistributedDataParallel(transformer_config, ddp_config, model)
        optimizer_config = OptimizerConfig(
            optimizer='adam', bf16=True, use_distributed_optimizer=True
        )
        optim = get_megatron_optimizer(optimizer_config, [model])

        # Checkpoint-style state dict: canonical keys from sharded_state_dict, all values 3.
        sharded_state_dict = layer.sharded_state_dict(prefix="decoder.layers.0.")
        state_dict = {
            key: torch.full_like(sh_ten.data, 3.0)
            for key, sh_ten in sharded_state_dict.items()
            if isinstance(sh_ten, ShardedTensor)
        }
        assert any(
            key.startswith("decoder.layers.0.self_attention.linear_qkv_down_proj.layer_norm_")
            for key in state_dict
        )

        optim.reload_model_params(state_dict)

        for group in optim.param_groups:
            for main_param in group['params']:
                assert main_param.dtype == torch.float32
                torch.testing.assert_close(
                    main_param, torch.full_like(main_param, 3.0), atol=0, rtol=0
                )
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.skipif(
    not is_torch_min_version("2.4.0"),
    reason="torch.distributed.init_device_mesh requires torch >= 2.4.0",
)
@pytest.mark.parametrize(
    "world_size, tp_size, cp_size, dp_size",
    [
        (1, 1, 1, 1),  # Single GPU, no parallelism
        (2, 1, 2, 1),  # 2 GPUs, 1 TP, 2 CP
        (2, 2, 1, 1),  # 2 GPUs, 2 TP, 1 CP
        (8, 8, 1, 1),  # 8 GPUs, 8 TP, 1 CP
        (8, 2, 4, 1),  # 8 GPUs, 2 TP, 4 CP
        (8, 4, 2, 1),  # 8 GPUs, 4 TP, 2 CP
        (8, 1, 1, 8),  # 8 GPUs, 1 TP, 1 CP, 8 DP
        (8, 2, 1, 4),  # 8 GPUs, 2 TP, 1 CP, 4 DP
        (8, 2, 2, 2),  # 8 GPUs, 2 TP, 2 CP, 2 DP
    ],
)
def test_get_megatron_optimizer_with_custom_process_groups(world_size, tp_size, cp_size, dp_size):
    """
    Test that get_megatron_optimizer works correctly with custom process groups
    provided via pg_collection parameters.
    """
    # Process-group world size, not visible device count, determines whether
    # the requested TP/CP/DP mesh can be constructed. A single pytest process
    # may legitimately see every GPU on the node.
    actual_world_size = (
        torch.distributed.get_world_size()
        if torch.distributed.is_initialized()
        else Utils.world_size
    )
    if actual_world_size != world_size:
        pytest.skip(f"Test requires world_size={world_size}, but got {actual_world_size}")

    # Initialize model parallel with default settings first
    Utils.initialize_model_parallel(
        tensor_model_parallel_size=tp_size, context_parallel_size=cp_size
    )

    # Create device mesh for custom process groups
    device_mesh = torch.distributed.init_device_mesh(
        "cuda", (1, dp_size, 1, cp_size, tp_size), mesh_dim_names=("pp", "dp", "ep", "cp", "tp")
    )

    # Create custom process groups from device mesh
    dp_group = device_mesh.get_group(mesh_dim="dp")
    cp_group = device_mesh.get_group(mesh_dim="cp")
    tp_group = device_mesh.get_group(mesh_dim="tp")
    pp_group = device_mesh.get_group(mesh_dim="pp")

    # Create dp_cp group
    dp_cp_mesh = device_mesh["dp", "cp"]
    dp_cp_group = dp_cp_mesh._flatten().get_group()

    # Create model parallel group (tp + pp)
    mp_mesh = device_mesh["pp", "tp"]
    mp_group = mp_mesh._flatten().get_group()

    # Create intra_dist_opt group
    # It has the same ranks as dp_cp group when num_distributed_optimizer_instances is not > 1
    intra_dist_opt_mesh = device_mesh["dp", "cp"]
    intra_dist_opt_group = intra_dist_opt_mesh._flatten().get_group()

    # Create process group configurations
    pg_collection = ProcessGroupCollection()
    pg_collection.dp = dp_group
    pg_collection.dp_cp = dp_cp_group
    pg_collection.intra_dist_opt = intra_dist_opt_group
    pg_collection.expt_dp = None  # Not using expert parallelism in this test

    pg_collection.tp = tp_group
    pg_collection.cp = cp_group
    pg_collection.pp = pp_group
    pg_collection.mp = mp_group
    pg_collection.tp_ep_pp = None  # Not using expert parallelism in this test

    # Create a simple model for testing
    model = torch.nn.Linear(100, 100, bias=False, device='cuda')
    model.requires_grad_(True)
    model.weight.data.fill_(1.0)
    ddp_config = DistributedDataParallelConfig(use_distributed_optimizer=True)
    model = DistributedDataParallel(
        TransformerConfig(num_attention_heads=1, num_layers=1), ddp_config, model
    )
    for param in model.parameters():
        assert param.requires_grad
    model_chunks = [model]

    # Create optimizer config
    optimizer_config = OptimizerConfig(
        optimizer='adam',
        lr=0.001,
        weight_decay=0.01,
        adam_beta1=0.9,
        adam_beta2=0.999,
        adam_eps=1e-8,
    )

    # Test 1: Create optimizer with custom process groups
    optimizer = get_megatron_optimizer(
        config=optimizer_config,
        model_chunks=model_chunks,
        use_gloo_process_groups=False,  # Required when using custom process groups
        pg_collection=pg_collection,
    )

    # Verify optimizer was created successfully
    assert optimizer is not None, "Optimizer should not be None"
    assert hasattr(optimizer, 'param_groups'), "Optimizer should have param_groups"
    assert len(optimizer.param_groups) > 0, "Optimizer should have at least one parameter group"

    # Test 2: Verify optimizer can perform forward and backward pass
    input_tensor = torch.randn(32, 100, device='cuda', requires_grad=True)
    output = model(input_tensor)
    loss = output.sum()
    loss.backward()

    # Test 3: Optimizer step should work
    optimizer.zero_grad()
    output = model(input_tensor)
    loss = output.sum()
    loss.backward()

    # Store original parameters
    original_weight = model.module.weight.data.clone()
    original_bias = model.module.bias.data.clone() if model.module.bias is not None else None

    # Perform optimizer step
    optimizer.step()

    # Verify parameters were updated
    assert not torch.equal(
        model.module.weight.data, original_weight
    ), "Weight should be updated after optimizer step"
    if model.module.bias is not None:
        assert not torch.equal(
            model.module.bias.data, original_bias
        ), "Bias should be updated after optimizer step"

    # Test 4: Compare with default process groups optimizer (if world_size allows)
    if world_size == 1:  # Only test on single GPU to avoid complex setup
        # Create optimizer with default process groups
        default_optimizer = get_megatron_optimizer(
            config=optimizer_config, model_chunks=model_chunks
        )

        # Both optimizers should have the same structure
        assert len(optimizer.param_groups) == len(
            default_optimizer.param_groups
        ), "Custom and default optimizers should have same number of parameter groups"


def test_get_megatron_optimizer_custom_process_groups_validation():
    """
    Test validation logic for custom process groups in get_megatron_optimizer.
    """
    Utils.initialize_model_parallel(tensor_model_parallel_size=1)

    # Create a simple model
    model = torch.nn.Linear(100, 100, bias=False, device='cuda')
    model.requires_grad_(True)
    model.weight.data.fill_(1.0)
    ddp_config = DistributedDataParallelConfig(use_distributed_optimizer=True)
    model = DistributedDataParallel(
        TransformerConfig(num_attention_heads=1, num_layers=1), ddp_config, model
    )
    for param in model.parameters():
        assert param.requires_grad
    model_chunks = [model]
    optimizer_config = OptimizerConfig(optimizer='adam', lr=0.001)

    # Test 2: Missing dp process group in pg_collection
    pg_collection_no_dp = ProcessGroupCollection()

    with pytest.raises(ValueError, match="dp process group is required"):
        get_megatron_optimizer(
            config=optimizer_config, model_chunks=model_chunks, pg_collection=pg_collection_no_dp
        )

    # Test 3: Missing expt_dp attribute in pg_collection
    pg_collection_no_expt_dp = ProcessGroupCollection()
    pg_collection_no_expt_dp.dp = torch.distributed.new_group()
    # Missing required 'expt_dp' attribute

    with pytest.raises(ValueError, match="expt_dp process group is required"):
        get_megatron_optimizer(
            config=optimizer_config,
            model_chunks=model_chunks,
            pg_collection=pg_collection_no_expt_dp,
        )

    # Test 4: Missing intra_dist_opt and mp attribute in pg_collection
    pg_collection_complete = ProcessGroupCollection()
    pg_collection_complete.dp = torch.distributed.new_group()
    pg_collection_complete.expt_dp = None  # Explicitly set to None as allowed

    # Missing required 'intra_dist_opt' attribute
    with pytest.raises(ValueError, match="intra_dist_opt process group is required"):
        get_megatron_optimizer(
            config=optimizer_config, model_chunks=model_chunks, pg_collection=pg_collection_complete
        )

    pg_collection_complete.intra_dist_opt = None  # Explicitly set to None as allowed
    # Missing required 'mp' attribute
    with pytest.raises(ValueError, match="mp process group is required"):
        get_megatron_optimizer(
            config=optimizer_config, model_chunks=model_chunks, pg_collection=pg_collection_complete
        )

    # Test 5: Missing tp_ep_pp attribute in pg_collection
    pg_collection_complete.mp = None  # Explicitly set to None as allowed

    with pytest.raises(ValueError, match="tp_ep_pp process group is required"):
        get_megatron_optimizer(
            config=optimizer_config, model_chunks=model_chunks, pg_collection=pg_collection_complete
        )

    # Test 6: Enabling Gloo requires the collection to supply its Gloo groups.
    pg_collection_complete.mp = None  # Explicitly set to None as allowed
    pg_collection_complete.tp_ep_pp = None  # Explicitly set to None as allowed

    with pytest.raises(ValueError, match="use_gloo_process_groups=True requires"):
        ProcessGroupCollection.setup_process_groups_for_optimizer(
            pg_collection_complete, model_chunks, use_gloo_process_groups=True
        )
    groups = ProcessGroupCollection.setup_process_groups_for_optimizer(
        pg_collection_complete, model_chunks, use_gloo_process_groups=False
    )
    assert groups['intra_dp_cp_group_gloo'] is None
    assert groups['intra_expt_dp_group_gloo'] is None

    # This collection has no expert data-parallel group (expt_dp is None), so the dense Gloo
    # group is enough, and it is passed straight through.
    gloo_dp = torch.distributed.new_group(backend="gloo")
    pg_collection_complete.intra_dp_cp_gloo = gloo_dp
    groups = ProcessGroupCollection.setup_process_groups_for_optimizer(
        pg_collection_complete, model_chunks, use_gloo_process_groups=True
    )
    assert groups['intra_dp_cp_group_gloo'] is gloo_dp
    assert groups['intra_expt_dp_group_gloo'] is None


@pytest.mark.parametrize('num_distributed_optimizer_instances', [1, 2])
def test_optimizer_gloo_groups_must_mirror_sharding_groups(num_distributed_optimizer_instances):
    """Each Gloo group must hold the ranks of the group the distributed optimizer shards over."""
    if torch.distributed.get_world_size() < 2 * num_distributed_optimizer_instances:
        pytest.skip("Needs an optimizer-instance data-parallel group larger than one rank")
    Utils.initialize_model_parallel(
        num_distributed_optimizer_instances=num_distributed_optimizer_instances
    )
    pg_collection = ProcessGroupCollection.use_mpu_process_groups()
    ddp_config = SimpleNamespace(
        use_distributed_optimizer=True,
        num_distributed_optimizer_instances=num_distributed_optimizer_instances,
    )
    model_chunks = [SimpleNamespace(ddp_config=ddp_config)]

    # The groups built by parallel_state mirror each other (intra_dp_cp / intra_expt_dp with
    # more than one optimizer instance, dp_cp / expt_dp otherwise).
    groups = ProcessGroupCollection.setup_process_groups_for_optimizer(
        pg_collection, model_chunks, use_gloo_process_groups=True
    )
    assert groups['intra_dp_cp_group_gloo'] is pg_collection.intra_dp_cp_gloo
    assert groups['intra_expt_dp_group_gloo'] is pg_collection.intra_expt_dp_gloo

    single_rank_gloo_group, _ = torch.distributed.new_subgroups(group_size=1, backend="gloo")
    for gloo_group_name in ('intra_dp_cp_gloo', 'intra_expt_dp_gloo'):
        mirrored_gloo_group = getattr(pg_collection, gloo_group_name)
        setattr(pg_collection, gloo_group_name, single_rank_gloo_group)
        with pytest.raises(ValueError, match=f"pg_collection.{gloo_group_name} has ranks"):
            ProcessGroupCollection.setup_process_groups_for_optimizer(
                pg_collection, model_chunks, use_gloo_process_groups=True
            )
        setattr(pg_collection, gloo_group_name, mirrored_gloo_group)


def test_optimizer_gloo_group_must_mirror_a_replaced_dp_cp_group():
    """Replacing dp_cp but keeping parallel_state's Gloo mirror raises instead of gathering
    checkpoint state over other ranks."""
    world_size = torch.distributed.get_world_size()
    if world_size < 4:
        pytest.skip("Needs two data-parallel groups of at least two ranks")
    Utils.initialize_model_parallel(tensor_model_parallel_size=2)
    pg_collection = ProcessGroupCollection.use_mpu_process_groups()
    model_chunks = [
        SimpleNamespace(
            ddp_config=SimpleNamespace(
                use_distributed_optimizer=True, num_distributed_optimizer_instances=1
            )
        )
    ]

    # With TP=2, data-parallel peers are two ranks apart. A caller-built group of the same size
    # over adjacent ranks has the size of dp_cp but different members.
    data_parallel_size = world_size // 2
    adjacent_ranks_group, _ = torch.distributed.new_subgroups_by_enumeration(
        [
            list(range(start, start + data_parallel_size))
            for start in range(0, world_size, data_parallel_size)
        ]
    )
    adjacent_ranks = torch.distributed.get_process_group_ranks(adjacent_ranks_group)
    assert adjacent_ranks != torch.distributed.get_process_group_ranks(pg_collection.dp_cp)
    pg_collection.dp_cp = adjacent_ranks_group

    with pytest.raises(ValueError, match="pg_collection.intra_dp_cp_gloo has ranks"):
        ProcessGroupCollection.setup_process_groups_for_optimizer(
            pg_collection, model_chunks, use_gloo_process_groups=True
        )


def test_optimizer_gloo_group_cannot_mirror_a_missing_dp_cp_group():
    """A None data-parallel group is rejected instead of being compared as WORLD."""
    Utils.initialize_model_parallel()
    pg_collection = ProcessGroupCollection.use_mpu_process_groups()
    model_chunks = [
        SimpleNamespace(
            ddp_config=SimpleNamespace(
                use_distributed_optimizer=True, num_distributed_optimizer_instances=1
            )
        )
    ]
    # Here the Gloo mirror spans every rank, and torch resolves a None group to WORLD, so the
    # rank comparison alone would accept it.
    pg_collection.dp_cp = None

    with pytest.raises(ValueError, match="pg_collection.intra_dp_cp_gloo mirrors, but it is None"):
        ProcessGroupCollection.setup_process_groups_for_optimizer(
            pg_collection, model_chunks, use_gloo_process_groups=True
        )


class DenseAndExpertLinear(nn.Module):
    """One dense and one expert-parallel weight, as the optimizer factory sees an MoE layer."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.dense = nn.Linear(16, 16, bias=False, device='cuda')
        self.experts = nn.Linear(16, 16, bias=False, device='cuda')
        self.experts.weight.allreduce = False


@pytest.mark.parametrize('use_gloo', [False, True])
def test_get_megatron_optimizer_with_gloo_collection(use_gloo):
    """The dense and expert distributed optimizers take their Gloo groups from the collection."""
    Utils.initialize_model_parallel()
    pg_collection = ProcessGroupCollection.use_mpu_process_groups()
    # Fresh Gloo groups over every rank, which are the dp_cp and expt_dp ranks here. They are
    # distinct from the parallel_state Gloo groups, so only reading the collection passes.
    pg_collection.intra_dp_cp_gloo = torch.distributed.new_group(backend="gloo")
    pg_collection.intra_expt_dp_gloo = torch.distributed.new_group(backend="gloo")
    config = TransformerConfig(num_attention_heads=1, num_layers=1)
    model = DistributedDataParallel(
        config,
        DistributedDataParallelConfig(use_distributed_optimizer=True),
        DenseAndExpertLinear(config),
        pg_collection=pg_collection,
    )
    optimizer_config = OptimizerConfig(optimizer='adam', lr=0.001, use_distributed_optimizer=True)

    optimizer = get_megatron_optimizer(
        optimizer_config, [model], pg_collection=pg_collection, use_gloo_process_groups=use_gloo
    )

    dense_optimizer, expert_optimizer = optimizer.chained_optimizers
    assert isinstance(dense_optimizer, DistributedOptimizer)
    assert isinstance(expert_optimizer, DistributedOptimizer)
    assert dense_optimizer.data_parallel_group_gloo is (
        pg_collection.intra_dp_cp_gloo if use_gloo else None
    )
    assert expert_optimizer.data_parallel_group_gloo is (
        pg_collection.intra_expt_dp_gloo if use_gloo else None
    )


def test_get_megatron_optimizer_requires_gloo_groups_when_enabled():
    """Requesting Gloo in a job built without Gloo groups is an error, not a silent downgrade."""
    Utils.initialize_model_parallel(create_gloo_process_groups=False)
    pg_collection = ProcessGroupCollection.use_mpu_process_groups()
    assert pg_collection.intra_dp_cp_gloo is None
    assert pg_collection.intra_expt_dp_gloo is None
    model = DistributedDataParallel(
        TransformerConfig(num_attention_heads=1, num_layers=1),
        DistributedDataParallelConfig(use_distributed_optimizer=True),
        nn.Linear(16, 16, bias=False, device='cuda'),
        pg_collection=pg_collection,
    )
    optimizer_config = OptimizerConfig(optimizer='adam', lr=0.001, use_distributed_optimizer=True)

    with pytest.raises(
        ValueError, match="use_gloo_process_groups=True requires pg_collection.intra_dp_cp_gloo"
    ):
        get_megatron_optimizer(
            optimizer_config, [model], pg_collection=pg_collection, use_gloo_process_groups=True
        )


@pytest.mark.parametrize('with_experts', [False, True])
def test_expert_gloo_group_required_only_with_expert_parameters(with_experts):
    """A collection may omit the expert Gloo group when no parameter would use it."""
    Utils.initialize_model_parallel()
    pg_collection = ProcessGroupCollection.use_mpu_process_groups()
    # expt_dp stays set, as in any collection built from a full grid; only its Gloo mirror is
    # missing.
    pg_collection.intra_expt_dp_gloo = None
    config = TransformerConfig(num_attention_heads=1, num_layers=1)
    module = (
        DenseAndExpertLinear(config)
        if with_experts
        else nn.Linear(16, 16, bias=False, device='cuda')
    )
    model = DistributedDataParallel(
        config,
        DistributedDataParallelConfig(use_distributed_optimizer=True),
        module,
        pg_collection=pg_collection,
    )
    optimizer_config = OptimizerConfig(optimizer='adam', lr=0.001, use_distributed_optimizer=True)

    if with_experts:
        with pytest.raises(
            ValueError, match="requires pg_collection.intra_expt_dp_gloo for the expert parameters"
        ):
            get_megatron_optimizer(
                optimizer_config, [model], pg_collection=pg_collection, use_gloo_process_groups=True
            )
        return

    optimizer = get_megatron_optimizer(
        optimizer_config, [model], pg_collection=pg_collection, use_gloo_process_groups=True
    )
    (dense_optimizer,) = optimizer.chained_optimizers
    assert dense_optimizer.data_parallel_group_gloo is pg_collection.intra_dp_cp_gloo


@pytest.mark.skipif(not HAVE_EMERGING_OPTIMIZERS, reason="emerging_optimizers is not installed")
def test_emerging_optimizer_expert_grad_norm_covers_egtp_remat_shards():
    """Every EGTP_remat peer reports the norm over all expert-weight shards."""
    if torch.distributed.get_world_size() % 4 != 0:
        pytest.skip("Needs a world size divisible by expert_model_parallel_size x egtp_remat (4)")
    Utils.initialize_model_parallel(expert_model_parallel_size=2, expert_gtp_remat_size=2)
    pg_collection = ProcessGroupCollection.use_mpu_process_groups()
    model = DenseAndExpertLinear(TransformerConfig(num_attention_heads=1, num_layers=1))
    # EGTP_remat shards each expert weight, so every peer owns distinct gradient values.
    model.experts.weight.is_gtp_weight_remat = True
    optimizer = get_megatron_optimizer(
        OptimizerConfig(optimizer='muon', lr=0.01, muon_tp_mode='duplicated'),
        [model],
        pg_collection=pg_collection,
    )

    # Dense gradients are replicated. Each (EP rank, EGTP_remat rank) pair holds its own expert
    # shard, filled here with that shard's 1-based index.
    num_egtp_remat_ranks = pg_collection.expt_gtp_remat.size()
    num_expert_shards = pg_collection.ep.size() * num_egtp_remat_ranks
    expert_shard_index = (
        pg_collection.ep.rank() * num_egtp_remat_ranks + pg_collection.expt_gtp_remat.rank()
    )
    model.dense.weight.grad = torch.ones_like(model.dense.weight)
    model.experts.weight.grad = torch.full_like(model.experts.weight, expert_shard_index + 1.0)
    expected_grad_norm = (
        model.dense.weight.numel()
        + model.experts.weight.numel() * sum(i**2 for i in range(1, num_expert_shards + 1))
    ) ** 0.5

    # The chained norm stays on the device for optimizer-step CUDA graph capture.
    assert float(optimizer.get_grad_norm()) == pytest.approx(expected_grad_norm, rel=1e-6)


def _chain_member(param_groups):
    """A MegatronOptimizer whose ``param_groups`` come from the given raw groups.

    ``MegatronOptimizer.param_groups`` just forwards to ``self.optimizer.param_groups``,
    so a namespace is enough and no real torch optimizer (or CUDA) is needed.
    """
    member = object.__new__(DistributedOptimizer)
    member.is_stub_optimizer = False
    member.optimizer = SimpleNamespace(param_groups=param_groups)
    return member


def _chain(*members):
    chain = object.__new__(ChainedOptimizer)
    chain.chained_optimizers = list(members)
    return chain


def test_synchronize_steps_with_nested_chained_optimizer():
    """``_synchronize_steps`` must tolerate a member that is itself a ChainedOptimizer.

    ``LayerWiseDistributedOptimizer`` subclasses ChainedOptimizer and holds more than one
    inner optimizer whenever the model mixes optimizers, muon plus AdamW for instance, so
    it presents to an outer chain as a nested ChainedOptimizer. Reaching through
    ``.optimizer`` asserts on those; going through ``param_groups`` does not.
    """
    param = torch.nn.Parameter(torch.zeros(2))
    dense = _chain_member([{'params': [param], 'step': 3}])
    expert = _chain_member([{'params': [param], 'step': 3}])
    # TE FusedAdam does not accumulate 'step' for empty param groups, which is the
    # case _synchronize_steps exists to paper over; it must stay untouched.
    empty = _chain_member([{'params': [], 'step': 99}])
    nested = _chain(expert, empty)
    outer = _chain(dense, nested)

    # The bug this guards: the nested chain has >1 inner optimizer, so the
    # ``.optimizer`` shortcut the old implementation used is not available.
    with pytest.raises(AssertionError, match="more than one optimizer"):
        nested.optimizer

    step = outer._synchronize_steps()

    assert step == 3
    assert dense.param_groups[0]['step'] == 3
    assert expert.param_groups[0]['step'] == 3
    assert empty.param_groups[0]['step'] == 99


def test_synchronize_steps_aligns_lagging_group():
    """A group missing 'step' is left alone; populated groups converge on the one value."""
    param = torch.nn.Parameter(torch.zeros(2))
    dense = _chain_member([{'params': [param], 'step': 7}])
    expert = _chain_member([{'params': [param]}])  # no 'step' yet
    outer = _chain(dense, _chain(expert))

    assert outer._synchronize_steps() == 7
    assert dense.param_groups[0]['step'] == 7
    assert 'step' not in expert.param_groups[0]


class _RecordingGradScaler:
    """Minimal grad scaler stub recording every ``found_inf`` update signal."""

    def __init__(self) -> None:
        self.updates: list[bool] = []

    def update(self, found_inf: bool) -> None:
        self.updates.append(found_inf)


class _StubMixedPrecisionOptimizer(Float16OptimizerWithFloat16Params):
    """Minimal MixedPrecisionOptimizer exercising real ``prepare_grads`` without CUDA."""

    def __init__(self, grad_scaler, found_inf: bool = False) -> None:
        self.config = SimpleNamespace(timers=None, barrier_with_L1_time=False)
        self.grad_scaler = grad_scaler
        self.is_stub_optimizer = True
        self.next_found_inf = found_inf

    def _unscale_main_grads_and_check_for_nan(self) -> bool:
        return self.next_found_inf


def test_chained_optimizer_prepare_grads_updates_scalers_in_lockstep():
    """All chained grad scalers receive the aggregated overflow signal on every step.

    ``ChainedOptimizer.scale_loss`` reads only ``chained_optimizers[0].get_loss_scale()``.
    If each sub-optimizer updates its own scaler on its local ``found_inf`` flag, a
    one-sided overflow (e.g. only MoE expert gradients overflowing) desynchronizes the
    scalers and corrupts gradient unscaling on subsequent steps.
    """
    dense_scaler = _RecordingGradScaler()
    expert_scaler = _RecordingGradScaler()
    dense = _StubMixedPrecisionOptimizer(dense_scaler)
    expert = _StubMixedPrecisionOptimizer(expert_scaler)
    chained = _chain(dense, expert)

    # One-sided overflow in the second sub-optimizer (e.g. experts only).
    dense.next_found_inf = False
    expert.next_found_inf = True
    assert chained.prepare_grads() is True
    assert dense_scaler.updates == [True]
    assert expert_scaler.updates == [True]

    # One-sided overflow in the first sub-optimizer (e.g. dense only).
    dense.next_found_inf = True
    expert.next_found_inf = False
    assert chained.prepare_grads() is True
    assert dense_scaler.updates == [True, True]
    assert expert_scaler.updates == [True, True]

    # Finite step across all sub-optimizers.
    dense.next_found_inf = False
    expert.next_found_inf = False
    assert chained.prepare_grads() is False
    assert dense_scaler.updates == [True, True, False]
    assert expert_scaler.updates == [True, True, False]


def test_chained_optimizer_prepare_grads_nested_shared_and_mixed_children():
    """Nested chains, shared scalers, and custom sub-optimizers stay consistent."""

    class _CustomOptimizer:
        """Sub-optimizer implementing the legacy 0-arg ``prepare_grads`` signature."""

        def __init__(self, found_inf: bool = False) -> None:
            self.next_found_inf = found_inf

        def prepare_grads(self) -> bool:
            return self.next_found_inf

    # Empty chain is a no-op returning False.
    assert _chain().prepare_grads() is False

    # Nested ChainedOptimizer: overflow in a nested leaf propagates to the outer sibling.
    outer_scaler = _RecordingGradScaler()
    inner_scaler_a = _RecordingGradScaler()
    inner_scaler_b = _RecordingGradScaler()
    outer_opt = _StubMixedPrecisionOptimizer(outer_scaler, found_inf=False)
    inner_opt_a = _StubMixedPrecisionOptimizer(inner_scaler_a, found_inf=False)
    inner_opt_b = _StubMixedPrecisionOptimizer(inner_scaler_b, found_inf=True)
    nested = _chain(outer_opt, _chain(inner_opt_a, inner_opt_b))

    assert nested.prepare_grads() is True
    assert outer_scaler.updates == [True]
    assert inner_scaler_a.updates == [True]
    assert inner_scaler_b.updates == [True]

    # Reverse direction: overflow in the outer sibling propagates into the nested chain.
    outer_opt.next_found_inf = True
    inner_opt_b.next_found_inf = False
    assert nested.prepare_grads() is True
    assert outer_scaler.updates == [True, True]
    assert inner_scaler_a.updates == [True, True]
    assert inner_scaler_b.updates == [True, True]

    # Shared scaler is updated once per step, not once per sub-optimizer; a sub-optimizer
    # without a scaler or without the ``update_grad_scaler`` parameter still contributes.
    shared_scaler = _RecordingGradScaler()
    shared_a = _StubMixedPrecisionOptimizer(shared_scaler, found_inf=False)
    shared_b = _StubMixedPrecisionOptimizer(shared_scaler, found_inf=False)
    unscaled = _StubMixedPrecisionOptimizer(None, found_inf=False)
    custom = _CustomOptimizer(found_inf=True)
    mixed = _chain(shared_a, shared_b, unscaled, custom)

    assert mixed.prepare_grads() is True
    assert shared_scaler.updates == [True]

    custom.next_found_inf = False
    assert mixed.prepare_grads() is False
    assert shared_scaler.updates == [True, False]


def test_chained_optimizer_fp16_dynamic_grad_scalers_stay_in_lockstep():
    """Real FP16 sub-optimizers keep their DynamicGradScalers aligned across steps."""
    Utils.initialize_model_parallel()
    try:
        config = OptimizerConfig(optimizer="sgd", lr=0.1, fp16=True, clip_grad=0.0)
        dense_param = torch.nn.Parameter(torch.ones(4, dtype=torch.float16, device="cuda"))
        expert_param = torch.nn.Parameter(torch.ones(4, dtype=torch.float16, device="cuda"))

        def make_scaler() -> DynamicGradScaler:
            return DynamicGradScaler(
                initial_scale=16.0,
                min_scale=1.0,
                growth_factor=2.0,
                backoff_factor=0.5,
                growth_interval=2,
                hysteresis=1,
            )

        dense_opt = Float16OptimizerWithFloat16Params(
            SGD([dense_param], lr=0.1), config, make_scaler(), lambda *args, **kwargs: None
        )
        expert_opt = Float16OptimizerWithFloat16Params(
            SGD([expert_param], lr=0.1), config, make_scaler(), lambda *args, **kwargs: None
        )
        chained = ChainedOptimizer([dense_opt, expert_opt])

        # Step 1: only expert gradients overflow while dense gradients remain finite.
        loss_scale = chained.get_loss_scale()
        dense_param.grad = torch.ones_like(dense_param) * loss_scale.half()
        expert_param.grad = torch.full_like(expert_param, float("inf"))

        update_successful, grad_norm, num_zeros = chained.step()
        assert update_successful is False
        assert grad_norm is None
        assert num_zeros is None
        assert dense_opt.grad_scaler.scale.item() == 8.0
        assert expert_opt.grad_scaler.scale.item() == 8.0
        assert chained.get_loss_scale().item() == 8.0
        torch.testing.assert_close(dense_param.data, torch.ones_like(dense_param))
        torch.testing.assert_close(expert_param.data, torch.ones_like(expert_param))

        # Step 2: both receive finite gradients scaled by chained.get_loss_scale() (8.0).
        # Because both scalers backed off to 8.0, both unscale identically to 1.0.
        chained.zero_grad()
        loss_scale = chained.get_loss_scale()
        dense_param.grad = torch.ones_like(dense_param) * loss_scale.half()
        expert_param.grad = torch.ones_like(expert_param) * loss_scale.half()

        update_successful, _, _ = chained.step()
        assert update_successful is True
        expected = torch.full((4,), 0.9, dtype=torch.float16, device="cuda")
        torch.testing.assert_close(dense_param.data, expected)
        torch.testing.assert_close(expert_param.data, expected)
        assert dense_opt.grad_scaler.scale.item() == 8.0
        assert expert_opt.grad_scaler.scale.item() == 8.0

        # Step 3: reverse one-sided overflow (dense only) backs off both scalers to 4.0.
        chained.zero_grad()
        loss_scale = chained.get_loss_scale()
        dense_param.grad = torch.full_like(dense_param, float("inf"))
        expert_param.grad = torch.ones_like(expert_param) * loss_scale.half()

        update_successful, grad_norm, num_zeros = chained.step()
        assert update_successful is False
        assert grad_norm is None
        assert num_zeros is None
        assert dense_opt.grad_scaler.scale.item() == 4.0
        assert expert_opt.grad_scaler.scale.item() == 4.0
        assert chained.get_loss_scale().item() == 4.0

        # Steps 4 & 5: two consecutive finite steps trigger growth_interval=2 on both scalers.
        for _ in range(2):
            chained.zero_grad()
            loss_scale = chained.get_loss_scale()
            dense_param.grad = torch.ones_like(dense_param) * loss_scale.half()
            expert_param.grad = torch.ones_like(expert_param) * loss_scale.half()
            update_successful, _, _ = chained.step()
            assert update_successful is True

        torch.testing.assert_close(dense_param.data, expert_param.data, atol=0, rtol=0)
        assert dense_opt.grad_scaler.scale.item() == 8.0
        assert expert_opt.grad_scaler.scale.item() == 8.0
        assert chained.get_loss_scale().item() == 8.0
    finally:
        Utils.destroy_model_parallel()


def _decay_layer_params(fp32_decay):
    """Two GDP-like layers plus one native FP32 parameter, in optimizer order."""
    decay_dtype = torch.float32 if fp32_decay else torch.bfloat16
    params = {}
    for layer in range(2):
        params[f'{layer}.weight'] = (8, 8), torch.bfloat16
        params[f'{layer}.A_log'] = (4,), decay_dtype
        params[f'{layer}.dt_bias'] = (4,), decay_dtype
        params[f'{layer}.norm'] = (4,), torch.bfloat16
    params['scale'] = (3,), torch.float32
    return {
        name: torch.nn.Parameter(torch.zeros(shape, dtype=dtype, device='cuda'))
        for name, (shape, dtype) in params.items()
    }


def _float16_optimizer(params):
    return Float16OptimizerWithFloat16Params(
        Adam(list(params.values()), lr=0.01),
        OptimizerConfig(optimizer='adam', bf16=True),
        None,
        lambda optimizer, config=None: None,
    )


def test_float16_optimizer_restores_main_params_saved_before_fp32_marking():
    """A torch-format checkpoint from before ``mark_keep_in_fp32`` resumes per parameter.

    Saved main params are one list per group, ordered by the float16 params of the
    saving run. Once ``A_log`` and ``dt_bias`` stay in FP32, their saved entries must
    land on those parameters and not shift onto the next float16 parameters.
    """
    torch.manual_seed(0)
    old_params = _decay_layer_params(fp32_decay=False)
    old_optimizer = _float16_optimizer(old_params)
    main_params = {}
    for name, param in old_params.items():
        main_param = getattr(param, 'main_param', param)
        main_param.data.copy_(torch.randn_like(main_param, dtype=torch.float32))
        param.data.copy_(main_param.data)
        main_params[name] = main_param.detach().clone()
        state = old_optimizer.optimizer.state[main_param]
        state['step'] = torch.tensor(1.0)
        state['exp_avg'] = torch.randn_like(main_param)
        state['exp_avg_sq'] = torch.rand_like(main_param)
    old_states = {
        name: {key: value.clone() for key, value in old_optimizer.optimizer.state[main].items()}
        for name, main in (
            (name, getattr(param, 'main_param', param)) for name, param in old_params.items()
        )
    }
    buffer = io.BytesIO()
    torch.save(old_optimizer.state_dict(), buffer)

    new_params = _decay_layer_params(fp32_decay=True)
    # Training loads the model weights before the optimizer state.
    for name, param in new_params.items():
        param.data.copy_(old_params[name].data)
    new_optimizer = _float16_optimizer(new_params)
    buffer.seek(0)
    new_optimizer.load_state_dict(torch.load(buffer, weights_only=False))

    for name, param in new_params.items():
        main_param = getattr(param, 'main_param', param)
        torch.testing.assert_close(main_param, main_params[name], atol=0, rtol=0)
        for key, value in new_optimizer.optimizer.state[main_param].items():
            torch.testing.assert_close(value, old_states[name][key], atol=0, rtol=0)


def test_float16_optimizer_rejects_unmatchable_main_params():
    """Saved main params that match no parameter raise instead of shifting silently."""
    old_params = _decay_layer_params(fp32_decay=False)
    state_dict = _float16_optimizer(old_params).state_dict()
    state_dict['fp32_from_fp16_params'][0].insert(0, torch.ones(5, device='cuda'))

    new_optimizer = _float16_optimizer(_decay_layer_params(fp32_decay=True))
    with pytest.raises(RuntimeError, match="Cannot match the 9 saved main params"):
        new_optimizer.load_state_dict(state_dict)


def test_param_group_optimizer_requires_resolved_collection(mocker):
    """The helpers below get_megatron_optimizer never resolve process groups themselves, and
    reject a missing collection before wrapping the optimizer."""
    distributed_optimizer = mocker.patch('megatron.core.optimizer.DistributedOptimizer')
    param = torch.nn.Parameter(torch.zeros(2, device='cuda'))
    with pytest.raises(ValueError, match='pg_collection must be resolved'):
        _get_megatron_optimizer_based_on_param_groups(
            OptimizerConfig(optimizer='sgd', lr=0.1, use_distributed_optimizer=True),
            model_chunks=[nn.Linear(2, 2)],
            param_groups=[{'params': [param]}],
        )
    distributed_optimizer.assert_not_called()


@pytest.mark.skipif(not HAVE_EMERGING_OPTIMIZERS, reason="emerging_optimizers is not installed")
def test_emerging_optimizer_requires_resolved_collection():
    with pytest.raises(ValueError, match='pg_collection must be resolved'):
        _get_megatron_emerging_optimizer(
            OptimizerConfig(optimizer='muon', lr=0.01), [nn.Linear(2, 2)]
        )
