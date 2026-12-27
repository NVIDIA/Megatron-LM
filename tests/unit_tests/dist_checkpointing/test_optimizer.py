# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import dataclasses
import gc
import logging
import re
import threading
import weakref
from contextlib import nullcontext
from copy import deepcopy
from functools import partial
from types import SimpleNamespace
from unittest import mock
from unittest.mock import patch

import pytest
import torch
from torch.optim import Adam

from megatron.core import parallel_state
from megatron.core.dist_checkpointing import (
    LocalNonpersistentObject,
    ShardedObject,
    ShardedTensor,
    load,
    load_common_state_dict,
    load_content_metadata,
    load_plain_tensors,
    load_tensors_metadata,
    save,
)
from megatron.core.dist_checkpointing.dict_utils import diff, nested_values
from megatron.core.dist_checkpointing.mapping import (
    DeferredUnscaledTensor,
    ShardedTensorFactory,
    get_checkpoint_parameter_id,
    set_checkpoint_parameter_id,
)
from megatron.core.dist_checkpointing.optimizer import (
    get_param_id_to_sharded_param_map,
    make_sharded_optimizer_tensor,
    optim_state_to_sharding_state,
)
from megatron.core.dist_checkpointing.strategies.torch import TorchDistSaveShardedStrategy
from megatron.core.dist_checkpointing.tensor_aware_state_dict import MCoreTensorAwareStateDict
from megatron.core.dist_checkpointing.utils import add_prefix_for_sharding, extract_sharded_tensors
from megatron.core.dist_checkpointing.validation import StrictHandling
from megatron.core.distributed import DistributedDataParallel, DistributedDataParallelConfig
from megatron.core.models.gpt.gpt_layer_specs import get_gpt_decoder_block_spec
from megatron.core.models.gpt.gpt_layer_specs import (
    get_gpt_layer_with_transformer_engine_spec as gpt_te_spec,
)
from megatron.core.models.gpt.gpt_model import GPTModel
from megatron.core.optimizer import (
    HAVE_EMERGING_OPTIMIZERS,
    ChainedOptimizer,
    OptimizerConfig,
    get_megatron_optimizer,
)
from megatron.core.optimizer.cpu_offloading import HybridDeviceOptimizer
from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer, get_legacy_grad_dtypes
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel import model_parallel_cuda_manual_seed
from megatron.core.transformer import MLATransformerConfig, TransformerConfig
from megatron.core.transformer.mlp import apply_swiglu_sharded_factory
from megatron.core.utils import is_te_min_version, is_torch_min_version
from megatron.training.arguments import parse_args
from megatron.training.checkpointing import load_checkpoint, save_checkpoint
from tests.unit_tests.dist_checkpointing import (
    TempNamedDir,
    init_basic_mock_args,
    init_checkpointing_mock_args,
    initialize_gpt_model,
    setup_model_and_optimizer,
    setup_moe_model_and_optimizer,
)
from tests.unit_tests.dist_checkpointing.utils import initialize_quantized_gpt_model
from tests.unit_tests.test_utilities import Utils, sync_checkpoint_config


def _quantized_param_storage_support(precision, recipe):
    """(available, reason) for keeping GEMM weights in `precision`/`recipe` storage here."""
    try:
        from transformer_engine.pytorch import fp8 as te_fp8
    except ImportError:
        return False, 'Transformer Engine is not installed'
    if precision == 'fp8':
        available, reason = te_fp8.check_fp8_support()
        if available and recipe == 'mxfp8':
            check_mxfp8_support = getattr(te_fp8, 'check_mxfp8_support', None)
            if check_mxfp8_support is None:
                return False, 'Transformer Engine without MXFP8 support'
            available, reason = check_mxfp8_support()
        return available, reason
    check_nvfp4_support = getattr(te_fp8, 'check_nvfp4_support', None)
    if check_nvfp4_support is None or not is_te_min_version("2.7.0.dev0"):
        return False, 'NVFP4 requires Transformer Engine >= 2.7.0.dev0'
    return check_nvfp4_support()


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv1d(8, 16, 3)
        self.proj = torch.nn.Linear(8, 5)
        self.config = TransformerConfig(
            hidden_size=8, num_attention_heads=1, num_layers=1, bf16=True
        )

    def sharded_state_dict(self):
        sharded_state_dict = self.state_dict(keep_vars=True)
        # conv
        sharded_state_dict['conv.weight'] = ShardedTensor.from_rank_offsets(
            'conv.weight',
            sharded_state_dict['conv.weight'],
            (
                1,
                parallel_state.get_tensor_model_parallel_rank(),
                parallel_state.get_tensor_model_parallel_world_size(),
            ),
        )
        # bias is non-sharded
        sharded_state_dict['conv.bias'] = ShardedTensor.from_rank_offsets(
            'conv.bias', sharded_state_dict['conv.bias']
        )

        # proj
        sharded_state_dict['proj.weight'] = ShardedTensor.from_rank_offsets(
            'proj.weight', sharded_state_dict['proj.weight'], (0, Utils.rank, Utils.world_size)
        )
        sharded_state_dict['proj.bias'] = ShardedTensor.from_rank_offsets(
            'proj.bias', sharded_state_dict['proj.bias'], (0, Utils.rank, Utils.world_size)
        )
        return sharded_state_dict


class Fp32MarkedModel(torch.nn.Module):
    """BF16 model with one parameter kept in FP32 (like the mHC / CSA params)."""

    def __init__(self):
        super().__init__()
        from megatron.core.transformer.module import mark_keep_in_fp32

        self.pre = torch.nn.Linear(8, 8, bias=False)
        self.gate = torch.nn.Parameter(torch.zeros(24))
        self.post = torch.nn.Linear(8, 8, bias=False)
        mark_keep_in_fp32(self.gate)
        self.config = TransformerConfig(
            hidden_size=8, num_attention_heads=1, num_layers=1, bf16=True
        )

    def sharded_state_dict(self):
        return {
            key: ShardedTensor.from_rank_offsets(key, value)
            for key, value in self.state_dict(keep_vars=True).items()
        }


class MixedDtypeNet(torch.nn.Module):
    """Module whose single optimizer param group mixes bf16 and fp32 params.

    Like ``Fp32MarkedModel`` above, mirrors hyper-connections under bf16
    training (megatron/core/transformer/hyper_connection.py): most weights are
    converted to bf16 while parameters marked with ``mark_keep_in_fp32`` stay
    fp32, so the params of one optimizer group live in different-dtype grad
    buffers. ``Fp32MarkedModel`` is sized for the non-distributed
    ``Float16OptimizerWithFloat16Params`` pairing test; this model is sized
    for ``DistributedOptimizer`` shard-map tests instead:

    The fp32 param sits BETWEEN the two bf16 params in ``named_parameters()``
    order, so no matter which direction DDP walks the params when grouping
    them into per-dtype buffers (it walks in reverse), the gbuf-iteration
    group order interleaves the dtypes — [bf16, fp32, bf16]-ish — while
    ``_build_model_and_main_param_groups()`` installs the group as
    [fp32 shard, bf16 main params...]. A trailing (or leading) fp32 param
    can coincidentally match the installed order and mask the bug; the
    middle position cannot.

    Every parameter has a distinct numel, and each parameter's numel is a
    multiple of lcm(dp, 128) for dp up to 8, so on every DP rank up to world
    size 8 each rank owns a piece of every param and a lookup at the wrong
    group order can never return a tensor of matching size.
    """

    def __init__(self):
        super().__init__()
        from megatron.core.transformer.module import mark_keep_in_fp32

        # 8192 elements; bf16 after conversion.
        self.linear1 = torch.nn.Linear(128, 64, bias=False)
        # 512 elements; stays fp32. Kept 2-D so the standard weight-decay
        # overrides leave it in the same param group as the linear weights.
        # Deliberately declared BETWEEN the bf16 linears — see class docstring.
        self.alpha = mark_keep_in_fp32(torch.nn.Parameter(torch.ones(16, 32)))
        # 2048 elements; bf16 after conversion.
        self.linear2 = torch.nn.Linear(64, 32, bias=False)

    def forward(self, x):
        y = self.linear2(self.linear1(x))
        return y.float() * self.alpha.mean()


def iter_state_dict_keys(value, path=()):
    """Iterate over keys from nested checkpoint mappings, including wrapped object data."""
    if isinstance(value, ShardedObject):
        yield from iter_state_dict_keys(value.data, path + ('<sharded_object_data>',))
    elif isinstance(value, LocalNonpersistentObject):
        yield from iter_state_dict_keys(value.unwrap(), path + ('<local_nonpersistent>',))
    elif isinstance(value, dict):
        for key, item in value.items():
            yield path, key
            yield from iter_state_dict_keys(item, path + (key,))
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            yield from iter_state_dict_keys(item, path + (index,))


class NativeFp32Model(torch.nn.Module):
    """Parameters for an interleaved trainable/frozen BF16 and FP32 group."""

    def __init__(self):
        super().__init__()
        self.pre = torch.nn.Linear(8, 8, bias=False)
        self.frozen = torch.nn.Linear(8, 8, bias=False)
        self.frozen.weight.requires_grad_(False)
        self.gate = torch.nn.Parameter(torch.zeros(24, dtype=torch.float32))
        self.post = torch.nn.Linear(8, 8, bias=False)
        self.config = TransformerConfig(
            hidden_size=8, num_attention_heads=1, num_layers=1, bf16=True
        )

    def sharded_state_dict(self):
        return {
            key: ShardedTensor.from_rank_offsets(key, value)
            for key, value in self.state_dict(keep_vars=True).items()
        }


class SwigluFactoryModel(torch.nn.Module):
    def __init__(self, pp_separate_model: bool = False):
        super().__init__()
        self.linear = torch.nn.Linear(
            5, 64 // parallel_state.get_tensor_model_parallel_world_size(), bias=False
        )
        self.config = TransformerConfig(
            hidden_size=8, num_attention_heads=1, num_layers=1, bf16=True
        )
        self.pp_separate_model = pp_separate_model

    def sharded_state_dict(self):
        pp_rank = parallel_state.get_pipeline_model_parallel_rank()
        if self.pp_separate_model:
            pp_replica_id = 0
        else:
            pp_replica_id = pp_rank
        sharded_state_dict = self.state_dict(keep_vars=True)
        sharded_state_dict['linear.weight'] = ShardedTensor.from_rank_offsets(
            'linear.weight',
            sharded_state_dict['linear.weight'],
            (
                (
                    0,
                    parallel_state.get_tensor_model_parallel_rank(),
                    parallel_state.get_tensor_model_parallel_world_size(),
                )
            ),
            replica_id=(
                (
                    pp_replica_id,
                    0,
                    parallel_state.get_data_parallel_rank(with_context_parallel=True),
                )
            ),
        )
        sharded_state_dict['linear.weight'] = apply_swiglu_sharded_factory(
            sharded_state_dict['linear.weight'], ()
        )
        if self.pp_separate_model:
            add_prefix_for_sharding(sharded_state_dict, f'pp_rank_{pp_rank}.')
        return sharded_state_dict


class PPAgnosticModel(torch.nn.Module):
    """Like SwigluFactoryModel, but the linear weight is TP-replicated (no sharded axis)."""

    def __init__(self, pp_separate_model: bool = False):
        super().__init__()
        self.linear = torch.nn.Linear(5, 64, bias=False)
        self.config = TransformerConfig(
            hidden_size=8, num_attention_heads=1, num_layers=1, bf16=True
        )
        self.pp_separate_model = pp_separate_model

    def sharded_state_dict(self):
        pp_rank = parallel_state.get_pipeline_model_parallel_rank()
        if self.pp_separate_model:
            pp_replica_id = 0
        else:
            pp_replica_id = pp_rank
        sharded_state_dict = self.state_dict(keep_vars=True)
        sharded_state_dict['linear.weight'] = ShardedTensor.from_rank_offsets(
            'linear.weight',
            sharded_state_dict['linear.weight'],
            replica_id=(
                (
                    pp_replica_id,
                    parallel_state.get_tensor_model_parallel_rank(),
                    parallel_state.get_data_parallel_rank(with_context_parallel=True),
                )
            ),
        )
        if self.pp_separate_model:
            add_prefix_for_sharding(sharded_state_dict, f'pp_rank_{pp_rank}.')
        return sharded_state_dict


class MultiBucketModel(torch.nn.Module):
    """Model with enough separate params for the grad buffer to split into several buckets.

    Param sizes are deliberately not multiples of the bucket-end divisor, so every bucket
    but the last picks up nonzero DP-divisibility padding. That padding is what the
    reshardable-checkpoint index math has to compensate for: `param_index_map` offsets
    include it, the coalesced world tensors do not.
    """

    def __init__(self, num_layers: int = 6):
        super().__init__()
        self.layers = torch.nn.ModuleList(
            torch.nn.Linear(70, 130, bias=True) for _ in range(num_layers)
        )
        self.config = TransformerConfig(
            hidden_size=8, num_attention_heads=1, num_layers=1, bf16=True
        )

    def sharded_state_dict(self):
        # The model is replicated rather than sharded; every rank holds the same tensor,
        # which keeps this test focused on bucket index math instead of TP/PP resharding.
        sharded_state_dict = self.state_dict(keep_vars=True)
        for key, tensor in sharded_state_dict.items():
            sharded_state_dict[key] = ShardedTensor.from_rank_offsets(
                key,
                tensor,
                replica_id=(
                    parallel_state.get_pipeline_model_parallel_rank(),
                    parallel_state.get_tensor_model_parallel_rank(),
                    parallel_state.get_data_parallel_rank(with_context_parallel=True),
                ),
            )
        return sharded_state_dict


class Model1dFlattenTensor(torch.nn.Module):
    """This model is used to test whether a 1d flatten tensor can be correctly
    transformed into torch dist-ckpt form
    """

    def __init__(self):
        super().__init__()
        self.config = TransformerConfig(
            hidden_size=128, num_attention_heads=1, num_layers=1, bf16=True
        )
        weight_size_per_rank = (
            self.config.hidden_size // parallel_state.get_tensor_model_parallel_world_size()
        )
        self.weight_1d = torch.nn.Parameter(torch.randn(weight_size_per_rank))

    def sharded_state_dict(self):
        sharded_state_dict = self.state_dict(keep_vars=True)
        sharded_state_dict['weight_1d'] = ShardedTensor.from_rank_offsets(
            'weight_1d',
            sharded_state_dict['weight_1d'],
            (
                (
                    0,
                    parallel_state.get_tensor_model_parallel_rank(),
                    parallel_state.get_tensor_model_parallel_world_size(),
                )
            ),
            replica_id=(
                (
                    parallel_state.get_pipeline_model_parallel_rank(),
                    0,
                    parallel_state.get_data_parallel_rank(with_context_parallel=True),
                )
            ),
        )
        return sharded_state_dict


def get_param_state_dp_zero(optimizer):
    if isinstance(optimizer, ChainedOptimizer):
        assert len(optimizer.chained_optimizers) == 1
        optim_param_state_A = optimizer.chained_optimizers[0].get_parameter_state_dp_zero(
            use_gloo_comm=False
        )
    else:
        optim_param_state_A = optimizer.get_parameter_state_dp_zero(use_gloo_comm=False)
    return optim_param_state_A


def step_hybrid_device_optimizer(optimizer, num_steps):
    hybrid_optimizer = optimizer.optimizer
    assert isinstance(hybrid_optimizer, HybridDeviceOptimizer)
    for _ in range(num_steps):
        for group in hybrid_optimizer.param_groups:
            for param in group['params']:
                param.grad = torch.ones_like(param)
        hybrid_optimizer.step()
        hybrid_optimizer.zero_grad()


class TestOptimizer:
    def setup_method(self, method):
        pass

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    def test_optimizer_params(self, tmp_path_dist_ckpt):
        Utils.initialize_model_parallel(1, 1)
        model = Model()
        # Force optimizer state initialization
        for p in model.parameters():
            p.grad = torch.ones_like(p.data)
        optim = Adam(model.parameters())
        optim.step()

        model_state_dict = model.sharded_state_dict()
        param_map = get_param_id_to_sharded_param_map(
            model_state_dict, optim.param_groups[0]['params']
        )
        optim_state_dict = optim.state_dict()
        optim_state_to_sharding_state(optim_state_dict, param_map, exclude_keys=('step',))

        optim_sharded_tensors = nested_values(extract_sharded_tensors(optim_state_dict)[0])
        optim_sharded_keys = {sh_ten.key for sh_ten in optim_sharded_tensors}
        assert len(optim_sharded_keys) == 2 * len(model_state_dict)
        assert optim_sharded_keys == set(
            [
                f'optimizer.state.{state_key}.{layer_name}'
                for state_key in ['exp_avg', 'exp_avg_sq']
                for layer_name in model_state_dict
            ]
        )

    def test_float16_optimizer_with_fp32_marked_params(self):
        """Params kept in FP32 (mark_keep_in_fp32) land in fp32_from_fp32_groups, so
        the optimizer state ids must not be assumed to enumerate float16 params only."""
        from megatron.core.optimizer import OptimizerConfig
        from megatron.core.optimizer.optimizer import Float16OptimizerWithFloat16Params
        from megatron.core.transformer.module import convert_module_to_dtype_except_fp32_marked

        Utils.initialize_model_parallel(1, 1)
        model = Fp32MarkedModel().cuda()
        convert_module_to_dtype_except_fp32_marked(model, torch.bfloat16)
        assert model.pre.weight.dtype == torch.bfloat16
        assert model.gate.dtype == torch.float32

        # Force optimizer state initialization
        for p in model.parameters():
            p.grad = torch.zeros_like(p)
        inner_optim = Adam(model.parameters())
        inner_optim.step()

        optim = Float16OptimizerWithFloat16Params(
            inner_optim,
            OptimizerConfig(optimizer='adam', lr=1e-4, bf16=True),
            None,
            lambda opt, cfg: None,
        )
        sharded_state_dict = optim.sharded_state_dict(model.sharded_state_dict())

        # FP32 main copies pair with the bf16 params only, in order.
        fp32_params = sharded_state_dict['fp32_from_fp16_params'][0]
        assert [(sh_ten.key, tuple(sh_ten.data.shape)) for sh_ten in fp32_params] == [
            ('optimizer.state.fp32_param.pre.weight', (8, 8)),
            ('optimizer.state.fp32_param.post.weight', (8, 8)),
        ]

        # Per-param state maps every param, including the FP32-kept one,
        # to the right model key and shape.
        state = sharded_state_dict['optimizer']['state']
        # parameters() yields the root module's own params first, then submodules.
        expected = {0: ('gate', (24,)), 1: ('pre.weight', (8, 8)), 2: ('post.weight', (8, 8))}
        for param_id, (model_key, shape) in expected.items():
            for state_key in ('exp_avg', 'exp_avg_sq'):
                sh_ten = state[param_id][state_key]
                assert sh_ten.key == f'optimizer.state.{state_key}.{model_key}', sh_ten.key
                assert tuple(sh_ten.data.shape) == shape, (param_id, sh_ten.key, sh_ten.data.shape)


class TestMixedDtypeParamGroups:
    def setup_method(self, method):
        pass

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    @pytest.mark.skipif(
        not is_torch_min_version("2.6a0"), reason="dp_reshardable requires PyTorch 2.6a0 or later"
    )
    def test_distrib_optimizer_mixed_dtype_param_group_dp_reshardable(self, tmp_path_dist_ckpt):
        """Mixed fp32/bf16 param group: dp_reshardable save/load round-trip.

        Regression test for two bugs surfaced by param groups that mix fp32 and
        float16 model params (e.g. hyper-connections params marked keep_in_fp32
        under bf16 training):

        1. ``_build_model_and_main_param_groups()`` installs each optimizer
           group's params as [*fp32 shards, *fp32-from-float16 shards], which
           reorders the group relative to the gbuf-iteration order recorded in
           ``model_param_group_index_map``. Unless the map is rebuilt to match
           the installed order, ``_get_main_param_and_optimizer_states()``
           fetches the wrong param's shard and checkpoint save with
           ``metadata={'distrib_optim_sharding_type': 'dp_reshardable'}`` crashes
           on a shape assertion in ``sharded_param_state_dp_reshardable()``.

        2. For fp32 model params the optimizer group entry is an
           autograd-tracked view of the model param (built without detach()), so
           the load path's in-place copy in
           ``_set_main_param_and_optimizer_states()`` must run under no_grad or
           ``load_parameter_state_from_dp_reshardable()`` raises "a view of a
           leaf Variable that requires grad is being used in an in-place
           operation".
        """
        from megatron.core.transformer.module import convert_module_to_dtype_except_fp32_marked

        Utils.initialize_model_parallel()

        model = MixedDtypeNet().cuda()
        # Same conversion path as Float16Module: everything becomes bf16
        # except params marked with mark_keep_in_fp32.
        convert_module_to_dtype_except_fp32_marked(model, torch.bfloat16)
        assert model.linear1.weight.dtype == torch.bfloat16
        assert model.linear2.weight.dtype == torch.bfloat16
        assert model.alpha.dtype == torch.float32

        ddp_config = DistributedDataParallelConfig(use_distributed_optimizer=True)
        model = DistributedDataParallel(
            TransformerConfig(num_attention_heads=1, num_layers=1), ddp_config, model
        )
        optimizer_config = OptimizerConfig(
            optimizer='adam', lr=0.01, bf16=True, use_distributed_optimizer=True
        )
        optim = get_megatron_optimizer(optimizer_config, [model])
        distrib_optim = optim.chained_optimizers[0]

        # Sanity check of the repro precondition: at least one param group on
        # this rank must mix fp32 and bf16 model params.
        assert any(
            fp32_params and float16_params
            for fp32_params, float16_params in zip(
                distrib_optim.model_fp32_groups, distrib_optim.model_float16_groups
            )
        ), "setup error: expected a param group mixing fp32 and bf16 model params"

        # The map must point at the very shard that was installed for each
        # model param, not merely at a shard of the right size.
        for model_param, (
            group_index,
            group_order,
        ) in distrib_optim.model_param_group_index_map.items():
            shard = distrib_optim.optimizer.param_groups[group_index]["params"][group_order]
            local_range = distrib_optim._get_model_param_range_map(model_param)["gbuf_local"]
            assert shard.numel() == local_range.size, (
                f"optimizer group ({group_index}, {group_order}) holds a shard of numel "
                f"{shard.numel()}, but the {tuple(model_param.shape)} {model_param.dtype} "
                f"model param owns a local gbuf range of numel {local_range.size}"
            )
            if model_param.dtype == torch.float32:
                # fp32 shards are views into the model param itself.
                assert (
                    shard.untyped_storage().data_ptr() == model_param.untyped_storage().data_ptr()
                ), "fp32 group entry is not a view of the mapped model param"
            else:
                # float16/bf16 shards are the allocated fp32 main-param copies.
                assert (
                    shard is model_param.main_param
                ), "float16 group entry is not the mapped model param's main_param"

        # One step so the Adam state (exp_avg, exp_avg_sq) exists in the saved
        # parameter state.
        inputs = torch.randn(8, 128, dtype=torch.bfloat16, device='cuda')
        loss = model(inputs).sum()
        loss.backward()
        optim.step()

        metadata = {'distrib_optim_sharding_type': 'dp_reshardable'}

        # The customer-visible save crash path: dp_reshardable checkpoint save
        # asserts every saved tensor matches its local gbuf range.
        sharded_state_dict = optim.sharded_state_dict(model.sharded_state_dict(), metadata=metadata)
        assert 'param_state' in sharded_state_dict

        # Snapshot the state the checkpoint should preserve. Skip 'step': it
        # round-trips as a LocalNonpersistentObject pointing at the live
        # tensor, so it cannot be perturbed-and-restored.
        saved_states = {}
        for model_param in distrib_optim.model_param_group_index_map:
            tensors = distrib_optim._get_main_param_and_optimizer_states(model_param)
            saved_states[model_param] = {
                key: tensor.detach().clone() for key, tensor in tensors.items() if key != 'step'
            }

        with TempNamedDir(
            tmp_path_dist_ckpt / 'test_mixed_dtype_param_group_dp_reshardable', sync=True
        ) as ckpt_dir:
            save(sharded_state_dict, ckpt_dir)

            # Perturb the live main params and optimizer state. The fp32 model
            # param's main param is an autograd-tracked view of the model
            # param itself, so these writes must run under no_grad — the same
            # property the optimizer load path has to respect.
            with torch.no_grad():
                for model_param, saved in saved_states.items():
                    live = distrib_optim._get_main_param_and_optimizer_states(model_param)
                    for key in saved:
                        live[key].fill_(123.0)
                        assert not torch.equal(live[key], saved[key])

            # The customer-visible load crash path: resume from the
            # dp_reshardable checkpoint. Without the no_grad guard in
            # _set_main_param_and_optimizer_states(), load_state_dict() raises
            # a leaf-view in-place RuntimeError on the fp32 main-param view.
            load_sharded_state_dict = optim.sharded_state_dict(
                model.sharded_state_dict(), is_loading=True, metadata=metadata
            )
            loaded_state_dict = load(load_sharded_state_dict, ckpt_dir)
            optim.load_state_dict(loaded_state_dict)

            for model_param, saved in saved_states.items():
                restored = distrib_optim._get_main_param_and_optimizer_states(model_param)
                for key, saved_tensor in saved.items():
                    assert torch.equal(restored[key], saved_tensor), (
                        f"optimizer state '{key}' of the {tuple(model_param.shape)} "
                        f"{model_param.dtype} model param was not restored from the checkpoint"
                    )

    def test_float16_optimizer_with_native_fp32_and_frozen_params(self):
        """Native FP32 and frozen param ids must not shift BF16 checkpoint state."""
        from megatron.core.optimizer import OptimizerConfig
        from megatron.core.optimizer.optimizer import Float16OptimizerWithFloat16Params
        from megatron.core.transformer.module import (
            convert_module_to_dtype_except_fp32_marked,
            mark_keep_in_fp32,
        )

        Utils.initialize_model_parallel(1, 1)
        model = NativeFp32Model().cuda()
        model.gate = mark_keep_in_fp32(model.gate)
        convert_module_to_dtype_except_fp32_marked(model, torch.bfloat16)
        assert model.pre.weight.dtype == torch.bfloat16
        assert model.frozen.weight.dtype == torch.bfloat16
        assert not model.frozen.weight.requires_grad
        assert model.gate.dtype == torch.float32
        assert model.post.weight.dtype == torch.bfloat16

        # Use an explicit trainable BF16/frozen BF16/FP32/trainable BF16 order.
        # Module.parameters() would yield the root gate before child parameters.
        ordered_params = [model.pre.weight, model.frozen.weight, model.gate, model.post.weight]
        for param in ordered_params:
            if param.requires_grad:
                param.grad = torch.zeros_like(param)
        inner_optim = Adam(ordered_params)
        inner_optim.step()

        optim = Float16OptimizerWithFloat16Params(
            inner_optim,
            OptimizerConfig(optimizer='adam', lr=1e-4, bf16=True),
            None,
            lambda opt, cfg: None,
        )
        sharded_state_dict = optim.sharded_state_dict(model.sharded_state_dict())

        # FP32 main copies pair with the BF16 params only, in optimizer order.
        fp32_params = sharded_state_dict['fp32_from_fp16_params'][0]
        assert [(sharded.key, tuple(sharded.data.shape)) for sharded in fp32_params] == [
            ('optimizer.state.fp32_param.pre.weight', (8, 8)),
            ('optimizer.state.fp32_param.post.weight', (8, 8)),
        ]

        # The frozen parameter has neither optimizer state nor an fp32 main copy.
        state = sharded_state_dict['optimizer']['state']
        assert 1 not in state

        # Per-param state maps every trainable param, including native FP32, to the right key.
        expected = {0: ('pre.weight', (8, 8)), 2: ('gate', (24,)), 3: ('post.weight', (8, 8))}
        for param_id, (model_key, shape) in expected.items():
            for state_key in ('exp_avg', 'exp_avg_sq'):
                sharded = state[param_id][state_key]
                assert sharded.key == f'optimizer.state.{state_key}.{model_key}', sharded.key
                assert tuple(sharded.data.shape) == shape, (
                    param_id,
                    sharded.key,
                    sharded.data.shape,
                )


def initialize_pp_agnostic_model(pre_process=True, post_process=True, seed=0, **config_kwargs):
    torch.manual_seed(seed)
    model_parallel_cuda_manual_seed(seed)

    return PPAgnosticModel(False)


def initialize_pp_agnostic_gpt_model(pre_process=True, post_process=True, seed=0, **config_kwargs):
    return initialize_gpt_model(False, False, seed=seed, **config_kwargs)


def initialize_multi_bucket_model(pre_process=True, post_process=True, seed=0, **config_kwargs):
    torch.manual_seed(seed)
    model_parallel_cuda_manual_seed(seed)

    return MultiBucketModel()


def initialize_small_model(pre_process=True, post_process=True, seed=0, **config_kwargs):
    torch.manual_seed(seed)
    model_parallel_cuda_manual_seed(seed)

    return SwigluFactoryModel()


def initialize_1d_flatten_tensor_model(
    pre_process=True, post_process=True, seed=0, **config_kwargs
):
    # This model is used to test whether a 1d flatten tensor can be correctly
    # transformed into torch dist-ckpt form
    torch.manual_seed(seed)
    model_parallel_cuda_manual_seed(seed)

    return Model1dFlattenTensor()


def initialize_real_model(
    seed,
    pre_process,
    post_process,
    vp_stage=None,
    is_moe=False,
    is_mla=False,
    virtual_pipeline_model_parallel_size=None,
    **config_kwargs,
):
    # These kwargs are passed through training.get_model for model construction,
    # but are not part of TransformerConfig; strip them before building config.
    config_kwargs.pop("pg_collection", None)
    config_kwargs.pop("config", None)

    torch.manual_seed(seed)
    model_parallel_cuda_manual_seed(seed)

    default_config_kwargs = dict(
        num_layers=6,
        hidden_size=16,
        num_attention_heads=8,
        use_cpu_initialization=True,
        pipeline_dtype=torch.bfloat16,
        bf16=True,
        virtual_pipeline_model_parallel_size=virtual_pipeline_model_parallel_size,
    )
    if is_moe:
        default_config_kwargs["moe_ffn_hidden_size"] = 128
        default_config_kwargs["num_moe_experts"] = 4
        default_config_kwargs["add_bias_linear"] = False
        # Pop unused fields
        config_kwargs.pop("use_sp")
        config_kwargs.pop("use_te")
        config_kwargs.pop("use_grouped_mlp")
        config_kwargs.pop("use_glu")
    if is_mla:
        default_config_kwargs["multi_latent_attention"] = True
        default_config_kwargs["q_lora_rank"] = 96
        default_config_kwargs["kv_lora_rank"] = 512
        default_config_kwargs["qk_head_dim"] = 64
        default_config_kwargs["qk_pos_emb_head_dim"] = 32
        default_config_kwargs["v_head_dim"] = 64
    default_config_kwargs.update(**config_kwargs)
    config_cls = MLATransformerConfig if is_mla else TransformerConfig
    transformer_config = config_cls(**default_config_kwargs)

    if is_moe:
        layer_spec = get_gpt_decoder_block_spec(
            transformer_config, use_transformer_engine=True, vp_stage=vp_stage
        )
    else:
        layer_spec = gpt_te_spec(multi_latent_attention=is_mla)
    this_model = GPTModel(
        config=transformer_config,
        transformer_layer_spec=layer_spec,
        vocab_size=128,
        max_sequence_length=4,
        pre_process=pre_process,
        post_process=post_process,
        vp_stage=vp_stage,
        pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
    )

    return this_model


def load_checkpoint_no_arg_checks(*args, **kwargs):
    with mock.patch('megatron.training.checkpointing.check_checkpoint_args'):
        return load_checkpoint(*args, restore_training_state=True, **kwargs)


class TestDistributedOptimizer:
    def setup_method(self, method):
        pass

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    @pytest.mark.skipif(
        not is_torch_min_version("2.6a0"), reason="dp_reshardable requires PyTorch 2.6a0 or later"
    )
    def test_hdo_dp_reshardable_preserves_step(self, tmp_path_dist_ckpt):
        """HDO restores its canonical step without copying the local template value."""
        tp_pp = (4, 1)
        optimizer_config_kwargs = {
            'optimizer_cpu_offload': True,
            'optimizer_offload_fraction': 1.0,
            'overlap_cpu_optimizer_d2h_h2d': False,
            'lr': 1.0e-4,
        }
        metadata = {'distrib_optim_sharding_type': 'dp_reshardable'}

        Utils.initialize_model_parallel(*tp_pp, order='tp-pp-dp')
        with TempNamedDir(
            tmp_path_dist_ckpt / 'test_hdo_dp_reshardable_preserves_step', sync=True
        ) as ckpt_dir:
            model_a, optimizer_a = setup_model_and_optimizer(
                seed=2,
                tp=tp_pp[0],
                pp=tp_pp[1],
                initialize_optimizer_state=False,
                use_precision_aware_optimizer=True,
                optimizer_config_kwargs=optimizer_config_kwargs,
            )
            step_hybrid_device_optimizer(optimizer_a, num_steps=3)

            model_sharded_state = model_a[0].sharded_state_dict()
            optimizer_sharded_state = optimizer_a.sharded_state_dict(
                model_sharded_state, metadata=metadata
            )
            save(optimizer_sharded_state, ckpt_dir)

            model_b, optimizer_b = setup_model_and_optimizer(
                seed=3,
                tp=tp_pp[0],
                pp=tp_pp[1],
                initialize_optimizer_state=False,
                use_precision_aware_optimizer=True,
                optimizer_config_kwargs=optimizer_config_kwargs,
            )
            step_hybrid_device_optimizer(optimizer_b, num_steps=1)

            model_sharded_state = model_b[0].sharded_state_dict()
            load_template = optimizer_b.sharded_state_dict(
                model_sharded_state, metadata=metadata, is_loading=True
            )
            loaded_state = load(load_template, ckpt_dir)
            loaded_group_steps = {
                group['step'] for group in loaded_state['optimizer']['param_groups']
            }
            assert loaded_group_steps == {3}
            optimizer_b.load_state_dict(loaded_state)

            loaded_steps = {state['step'].item() for state in optimizer_b.optimizer.state.values()}
            assert loaded_steps == {3}

    @pytest.mark.parametrize(
        ("source_offload", "destination_offload"), [(False, True), (True, False)]
    )
    @pytest.mark.parametrize(
        "use_precision_aware_optimizer",
        [
            False,
            pytest.param(
                True,
                marks=pytest.mark.skipif(
                    not is_te_min_version("2.1.0.dev0"),
                    reason="Precision-aware FusedAdam requires TE 2.1.0.dev0",
                ),
            ),
        ],
    )
    def test_chunked_offload_distributed_checkpoint_compatibility(
        self, tmp_path_dist_ckpt, source_offload, destination_offload, use_precision_aware_optimizer
    ):
        """Offloaded and legacy Adam DistOpt checkpoints load in both directions."""

        Utils.initialize_model_parallel(1, 1)
        with (
            TempNamedDir(tmp_path_dist_ckpt / 'chunked_offload_A', sync=True) as ckpt_dir_A,
            TempNamedDir(tmp_path_dist_ckpt / 'chunked_offload_B', sync=True) as ckpt_dir_B,
        ):
            metadata = {'distrib_optim_sharding_type': 'dp_reshardable'}
            model_A, optimizer_A = setup_model_and_optimizer(
                seed=2,
                tp=1,
                pp=1,
                chunked_optimizer_state_offload=source_offload,
                optimizer_state_offload_chunk_size_mb=1,
                use_precision_aware_optimizer=use_precision_aware_optimizer,
            )
            model_sharded_sd_A = model_A[0].sharded_state_dict()
            save(optimizer_A.sharded_state_dict(model_sharded_sd_A, metadata=metadata), ckpt_dir_A)

            dist_optimizer_A = optimizer_A.chained_optimizers[0]
            source_states = {}
            for model_param in dist_optimizer_A.model_param_group_index_map:
                tensors = dist_optimizer_A._get_main_param_and_optimizer_states(model_param)
                source_states[dist_optimizer_A._param_name(model_param)] = {
                    key: tensor.detach().cpu().clone()
                    for key, tensor in tensors.items()
                    if key != 'step'
                }

            model_B, optimizer_B = setup_model_and_optimizer(
                seed=3,
                tp=1,
                pp=1,
                chunked_optimizer_state_offload=destination_offload,
                optimizer_state_offload_chunk_size_mb=1,
                use_precision_aware_optimizer=use_precision_aware_optimizer,
                initialize_optimizer_state=False,
            )
            model_sharded_sd_B = model_B[0].sharded_state_dict()
            load_template = optimizer_B.sharded_state_dict(
                model_sharded_sd_B, is_loading=True, metadata=metadata
            )
            optimizer_B.load_state_dict(load(load_template, ckpt_dir_A))

            dist_optimizer_B = optimizer_B.chained_optimizers[0]
            destination_param_names = {
                dist_optimizer_B._param_name(param)
                for param in dist_optimizer_B.model_param_group_index_map
            }
            assert destination_param_names == source_states.keys()
            for model_param in dist_optimizer_B.model_param_group_index_map:
                param_name = dist_optimizer_B._param_name(model_param)
                restored = dist_optimizer_B._get_main_param_and_optimizer_states(model_param)
                for key, expected in source_states[param_name].items():
                    assert torch.equal(restored[key].detach().cpu(), expected), (
                        f"optimizer state '{key}' of parameter '{param_name}' "
                        "was not restored from the checkpoint"
                    )

            if destination_offload:
                manager = dist_optimizer_B._optimizer_state_offloader
                assert manager is not None
                for param in manager.selected_params:
                    for value in manager.optimizer.state[param].values():
                        if isinstance(value, torch.Tensor) and value.numel() == param.numel():
                            assert value.device.type == 'cpu'
                    if manager._master_in_optimizer_state:
                        master = manager.optimizer.state[param].get('master_param')
                        assert isinstance(master, torch.Tensor)
                        assert master.device.type == 'cpu'
                    elif id(param) in manager._explicit_master_param_ids:
                        assert param.device.type == 'cpu'

            save(optimizer_B.sharded_state_dict(model_sharded_sd_B, metadata=metadata), ckpt_dir_B)

    @pytest.mark.skipif(
        not is_te_min_version("2.1.0.dev0"),
        reason="Precision-aware FusedAdam requires TE 2.1.0.dev0",
    )
    @pytest.mark.parametrize(
        ("source_offload", "destination_offload", "fp8_recipe"),
        [
            (False, True, None),
            (True, False, None),
            (True, True, None),
            (True, False, 'mxfp8'),
            (True, True, 'mxfp8'),
        ],
    )
    def test_chunked_offload_fp16_moments_distributed_checkpoint_compatibility(
        self, tmp_path_dist_ckpt, source_offload, destination_offload, fp8_recipe
    ):
        """FP16 precision-aware moments + TE _scales round-trip across dist-ckpt and resume."""

        Utils.initialize_model_parallel(1, 1)
        optimizer_config_kwargs = {
            'lr': 1e-2,
            'exp_avg_dtype': torch.float16,
            'exp_avg_sq_dtype': torch.float16,
            'store_param_remainders': True,
            'fp8_recipe': fp8_recipe,
        }
        with (
            TempNamedDir(tmp_path_dist_ckpt / 'chunked_fp16_A', sync=True) as ckpt_dir_A,
            TempNamedDir(tmp_path_dist_ckpt / 'chunked_fp16_B', sync=True) as ckpt_dir_B,
        ):
            metadata = {'distrib_optim_sharding_type': 'dp_reshardable'}
            model_A, optimizer_A = setup_model_and_optimizer(
                seed=2,
                tp=1,
                pp=1,
                chunked_optimizer_state_offload=source_offload,
                optimizer_state_offload_chunk_size_mb=1,
                use_precision_aware_optimizer=True,
                optimizer_config_kwargs=optimizer_config_kwargs,
            )

            def _assign_grads(models, gen, scale_fn):
                for idx, params in enumerate(zip(*(m.parameters() for m in models))):
                    if not params[0].requires_grad:
                        continue
                    grad = torch.randn(
                        params[0].shape,
                        device=params[0].device,
                        dtype=params[0].dtype,
                        generator=gen,
                    ) * scale_fn(idx)
                    for param in params:
                        if hasattr(param, 'main_grad'):
                            param.main_grad.copy_(grad.to(param.main_grad.dtype))
                        else:
                            param.grad = grad.clone()

            # Populate non-zero, multi-scale moments so TE per-tensor _scales are non-trivial.
            gen = torch.Generator(device='cuda')
            gen.manual_seed(1234)
            for _ in range(2):
                _assign_grads([model_A[0]], gen, lambda idx: 1e-5 if idx % 2 == 0 else 1e-1)
                optimizer_A.step()
                if source_offload:
                    optimizer_A.offload_optimizer_state_for_forward()

            model_sharded_sd_A = model_A[0].sharded_state_dict()
            save(optimizer_A.sharded_state_dict(model_sharded_sd_A, metadata=metadata), ckpt_dir_A)

            dist_optimizer_A = optimizer_A.chained_optimizers[0]
            if fp8_recipe == 'mxfp8':
                assert not dist_optimizer_A.config.use_precision_aware_optimizer_no_fp8_or_ds_fp8
            else:
                assert dist_optimizer_A.config.use_precision_aware_optimizer_no_fp8_or_ds_fp8
            source_states = {}
            for model_param in dist_optimizer_A.model_param_group_index_map:
                tensors = dist_optimizer_A._get_main_param_and_optimizer_states(model_param)
                source_states[dist_optimizer_A._param_name(model_param)] = {
                    key: tensor.detach().cpu().clone()
                    for key, tensor in tensors.items()
                    if key != 'step'
                }

            model_B, optimizer_B = setup_model_and_optimizer(
                seed=3,
                tp=1,
                pp=1,
                chunked_optimizer_state_offload=destination_offload,
                optimizer_state_offload_chunk_size_mb=1,
                use_precision_aware_optimizer=True,
                initialize_optimizer_state=False,
                optimizer_config_kwargs=optimizer_config_kwargs,
            )
            # Align model_B BF16 weights with model_A so int16 remainders match identically.
            with torch.no_grad():
                for p_a, p_b in zip(model_A[0].parameters(), model_B[0].parameters()):
                    p_b.copy_(p_a)

            model_sharded_sd_B = model_B[0].sharded_state_dict()
            load_template = optimizer_B.sharded_state_dict(
                model_sharded_sd_B, is_loading=True, metadata=metadata
            )
            optimizer_B.load_state_dict(load(load_template, ckpt_dir_A))

            dist_optimizer_B = optimizer_B.chained_optimizers[0]
            destination_param_names = {
                dist_optimizer_B._param_name(param)
                for param in dist_optimizer_B.model_param_group_index_map
            }
            assert destination_param_names == source_states.keys()
            for model_param in dist_optimizer_B.model_param_group_index_map:
                param_name = dist_optimizer_B._param_name(model_param)
                restored = dist_optimizer_B._get_main_param_and_optimizer_states(model_param)
                for key, expected in source_states[param_name].items():
                    actual = restored[key].detach().cpu()
                    if key == 'param':
                        assert torch.equal(actual, expected), (
                            f"optimizer state '{key}' of parameter '{param_name}' "
                            "was not restored from the checkpoint"
                        )
                    else:
                        assert expected.dtype == torch.float32 and actual.dtype == torch.float32
                        torch.testing.assert_close(actual, expected, rtol=1e-3, atol=1e-12)

            if destination_offload:
                manager = dist_optimizer_B._optimizer_state_offloader
                assert manager is not None
                if fp8_recipe == 'mxfp8':
                    assert not manager._master_in_optimizer_state
                for param in manager.selected_params:
                    for key, value in manager.optimizer.state[param].items():
                        if isinstance(value, torch.Tensor) and value.numel() == param.numel():
                            assert value.device.type == 'cpu' and value.is_pinned()
                            if key in ('exp_avg', 'exp_avg_sq'):
                                assert value.dtype == torch.float16
                                assert manager.optimizer._scales[param][key].device.type == 'cpu'

            # Verify _set_main_param_and_optimizer_states never mutates caller-owned checkpoint
            # tensors in place (TE _apply_scale scales FP32 inputs in place when devices match).
            for model_param in dist_optimizer_B.model_param_group_index_map:
                param_name = dist_optimizer_B._param_name(model_param)
                caller_tensors = {
                    key: tensor.clone() for key, tensor in source_states[param_name].items()
                }
                for _ in range(2):
                    dist_optimizer_B._set_main_param_and_optimizer_states(
                        model_param, caller_tensors
                    )
                    for key, expected in source_states[param_name].items():
                        assert torch.equal(
                            caller_tensors[key], expected
                        ), f"caller-owned tensor '{key}' for '{param_name}' was mutated in place"
                restored_after_repeat = dist_optimizer_B._get_main_param_and_optimizer_states(
                    model_param
                )
                for key, expected in source_states[param_name].items():
                    actual = restored_after_repeat[key].detach().cpu()
                    if key == 'param':
                        assert torch.equal(actual, expected)
                    else:
                        torch.testing.assert_close(actual, expected, rtol=1e-3, atol=1e-12)

            # Resume for one more step on both optimizers and verify post-resume state & re-save.
            gen_resume = torch.Generator(device='cuda')
            gen_resume.manual_seed(5678)
            _assign_grads([model_A[0], model_B[0]], gen_resume, lambda _: 1e-3)

            optimizer_A.step()
            optimizer_B.step()
            if source_offload:
                optimizer_A.offload_optimizer_state_for_forward()
            if destination_offload:
                optimizer_B.offload_optimizer_state_for_forward()
                manager_B = dist_optimizer_B._optimizer_state_offloader
                for param in manager_B.selected_params:
                    for key in ('exp_avg', 'exp_avg_sq'):
                        assert manager_B.optimizer._scales[param][key].device.type == 'cpu'
                        assert manager_B.optimizer._scales[param][key].is_pinned()
                manager_B.synchronize_for_checkpoint()
                for param in manager_B.selected_params:
                    for key in ('exp_avg', 'exp_avg_sq'):
                        assert manager_B.optimizer._scales[param][key].device.type == 'cpu'

            for p_a, p_b in zip(model_A[0].parameters(), model_B[0].parameters()):
                torch.testing.assert_close(
                    p_b.detach().cpu(), p_a.detach().cpu(), rtol=1e-3, atol=1e-5
                )

            save(optimizer_B.sharded_state_dict(model_sharded_sd_B, metadata=metadata), ckpt_dir_B)

    @pytest.mark.skipif(
        not is_te_min_version("2.1.0.dev0"),
        reason="Precision-aware FusedAdam requires TE 2.1.0.dev0",
    )
    def test_chunked_offload_fp16_moments_mixed_bf16_fp32_params_checkpoint(
        self, tmp_path_dist_ckpt
    ):
        """BF16 model with native FP32 params keeps FP32 masters under store_param_remainders."""
        from megatron.core.transformer.module import convert_module_to_dtype_except_fp32_marked

        Utils.initialize_model_parallel(1, 1)

        def _build_mixed_model_and_optimizer(seed: int):
            torch.manual_seed(seed)
            model = MixedDtypeNet().cuda()
            convert_module_to_dtype_except_fp32_marked(model, torch.bfloat16)
            assert model.linear1.weight.dtype == torch.bfloat16
            assert model.linear2.weight.dtype == torch.bfloat16
            assert model.alpha.dtype == torch.float32
            ddp_config = DistributedDataParallelConfig(
                use_distributed_optimizer=True, grad_reduce_in_fp32=True
            )
            ddp_model = DistributedDataParallel(
                TransformerConfig(num_attention_heads=1, num_layers=1), ddp_config, model
            )
            optimizer_config = OptimizerConfig(
                optimizer='adam',
                lr=1e-2,
                bf16=True,
                use_distributed_optimizer=True,
                use_precision_aware_optimizer=True,
                exp_avg_dtype=torch.float16,
                exp_avg_sq_dtype=torch.float16,
                store_param_remainders=True,
                chunked_optimizer_state_offload=True,
                optimizer_state_offload_chunk_size_mb=1,
            )
            optim = get_megatron_optimizer(optimizer_config, [ddp_model])
            return ddp_model, optim

        with TempNamedDir(
            tmp_path_dist_ckpt / 'chunked_fp16_mixed_bf16_fp32', sync=True
        ) as ckpt_dir:
            metadata = {'distrib_optim_sharding_type': 'dp_reshardable'}
            model_A, optimizer_A = _build_mixed_model_and_optimizer(seed=11)
            dist_opt_A = optimizer_A.chained_optimizers[0]

            torch.manual_seed(123)
            for _ in range(2):
                inputs = torch.randn(8, 128, dtype=torch.bfloat16, device='cuda')
                model_A(inputs).sum().backward()
                optimizer_A.step()
                optimizer_A.offload_optimizer_state_for_forward()
                optimizer_A.zero_grad()

            save(
                optimizer_A.sharded_state_dict(model_A.sharded_state_dict(), metadata=metadata),
                ckpt_dir,
            )

            source_states = {}
            for model_param in dist_opt_A.model_param_group_index_map:
                tensors = dist_opt_A._get_main_param_and_optimizer_states(model_param)
                expected_param_dtype = (
                    torch.int16 if model_param.dtype == torch.bfloat16 else torch.float32
                )
                assert tensors['param'].dtype == expected_param_dtype
                source_states[dist_opt_A._param_name(model_param)] = {
                    key: tensor.detach().cpu().clone()
                    for key, tensor in tensors.items()
                    if key != 'step'
                }

            model_B, optimizer_B = _build_mixed_model_and_optimizer(seed=12)
            with torch.no_grad():
                for p_a, p_b in zip(model_A.parameters(), model_B.parameters()):
                    p_b.copy_(p_a)

            dist_opt_B = optimizer_B.chained_optimizers[0]
            load_template = optimizer_B.sharded_state_dict(
                model_B.sharded_state_dict(), is_loading=True, metadata=metadata
            )
            for model_param, (
                group_idx,
                group_order,
            ) in dist_opt_B.model_param_group_index_map.items():
                shard = dist_opt_B.optimizer.param_groups[group_idx]['params'][group_order]
                master = dist_opt_B.optimizer.state[shard]['master_param']
                expected_dtype = (
                    torch.int16 if model_param.dtype == torch.bfloat16 else torch.float32
                )
                assert master.dtype == expected_dtype

            optimizer_B.load_state_dict(load(load_template, ckpt_dir))
            for model_param in dist_opt_B.model_param_group_index_map:
                param_name = dist_opt_B._param_name(model_param)
                restored = dist_opt_B._get_main_param_and_optimizer_states(model_param)
                for key, expected in source_states[param_name].items():
                    actual = restored[key].detach().cpu()
                    if key == 'param':
                        assert torch.equal(actual, expected)
                    else:
                        torch.testing.assert_close(actual, expected, rtol=1e-3, atol=1e-12)

            inputs = torch.randn(8, 128, dtype=torch.bfloat16, device='cuda')
            for model, optimizer in ((model_A, optimizer_A), (model_B, optimizer_B)):
                model(inputs).sum().backward()
                optimizer.step()
                optimizer.offload_optimizer_state_for_forward()
                optimizer.zero_grad()

            for p_a, p_b in zip(model_A.parameters(), model_B.parameters()):
                atol = 1e-5 if p_a.dtype == torch.float32 else 5e-4
                torch.testing.assert_close(
                    p_b.detach().cpu(), p_a.detach().cpu(), rtol=1e-3, atol=atol
                )

    @pytest.mark.skipif(
        not is_te_min_version("2.1.0.dev0"),
        reason="Precision-aware FusedAdam requires TE 2.1.0.dev0",
    )
    @pytest.mark.parametrize(
        ("moment_dtype", "chunked_offload", "fp8_recipe"),
        [
            (torch.float16, True, None),
            (torch.float16, False, None),
            (torch.float16, True, 'mxfp8'),
            pytest.param(
                torch.bfloat16,
                True,
                None,
                marks=pytest.mark.skipif(
                    not is_te_min_version("2.3.0"), reason="BF16 optimizer moments require TE 2.3.0"
                ),
            ),
        ],
    )
    def test_precision_aware_deferred_unscale_checkpoint_save(
        self, tmp_path_dist_ckpt, moment_dtype, chunked_offload, fp8_recipe
    ):
        """Saving dp_reshardable defers FP16/BF16->FP32 unscaling until per-shard write."""
        Utils.initialize_model_parallel(1, 1)
        optimizer_config_kwargs = {
            'lr': 1e-2,
            'exp_avg_dtype': moment_dtype,
            'exp_avg_sq_dtype': moment_dtype,
            'store_param_remainders': True,
            'fp8_recipe': fp8_recipe,
        }
        with TempNamedDir(
            tmp_path_dist_ckpt / f'deferred_unscale_{moment_dtype}_{chunked_offload}_{fp8_recipe}',
            sync=True,
        ) as ckpt_dir:
            metadata = {'distrib_optim_sharding_type': 'dp_reshardable'}
            model, optimizer = setup_model_and_optimizer(
                seed=7,
                tp=1,
                pp=1,
                chunked_optimizer_state_offload=chunked_offload,
                optimizer_state_offload_chunk_size_mb=1,
                use_precision_aware_optimizer=True,
                optimizer_config_kwargs=optimizer_config_kwargs,
            )
            gen = torch.Generator(device='cuda')
            gen.manual_seed(4321)
            for _ in range(2):
                for idx, param in enumerate(model[0].parameters()):
                    if not param.requires_grad:
                        continue
                    grad = torch.randn(
                        param.shape, device=param.device, dtype=param.dtype, generator=gen
                    ) * (1e-5 if idx % 2 == 0 else 1e-1)
                    if hasattr(param, 'main_grad'):
                        param.main_grad.copy_(grad.to(param.main_grad.dtype))
                    else:
                        param.grad = grad.clone()
                optimizer.step()
                if chunked_offload:
                    optimizer.offload_optimizer_state_for_forward()

            dist_opt = optimizer.chained_optimizers[0]
            inner = dist_opt.optimizer

            # Public get_parameter_state_dp_reshardable() defaults to plain FP32 tensors.
            eager_state = dist_opt.get_parameter_state_dp_reshardable()
            for dtype_buckets in eager_state[0].values():
                for bucket in dtype_buckets:
                    for entry in bucket:
                        for key in ('exp_avg', 'exp_avg_sq'):
                            assert type(entry[key]) is torch.Tensor
                            assert entry[key].dtype == torch.float32

            # Building sharded_state_dict for save must NOT call get_unscaled_state for moments.
            orig_get_unscaled = inner.get_unscaled_state
            moment_unscale_calls = 0

            def _counting_get_unscaled(param, state_name, *args, **kwargs):
                nonlocal moment_unscale_calls
                if state_name in ('exp_avg', 'exp_avg_sq'):
                    moment_unscale_calls += 1
                return orig_get_unscaled(param, state_name, *args, **kwargs)

            model_sd = model[0].sharded_state_dict()
            inner.get_unscaled_state = _counting_get_unscaled
            try:
                sharded_sd = optimizer.sharded_state_dict(
                    model_sd, is_loading=False, metadata=metadata
                )
            finally:
                inner.get_unscaled_state = orig_get_unscaled

            assert moment_unscale_calls == 0
            deferred_moment_tensors = [
                sh_ten
                for sh_ten in nested_values(sharded_sd)
                if isinstance(sh_ten, ShardedTensor)
                and (sh_ten.key.endswith('.exp_avg') or sh_ten.key.endswith('.exp_avg_sq'))
                and isinstance(sh_ten.data, DeferredUnscaledTensor)
            ]
            assert len(deferred_moment_tensors) > 0
            for sh_ten in deferred_moment_tensors:
                assert sh_ten.dtype == torch.float32
                assert sh_ten.data.dtype == torch.float32

            # Verify local non-persistent checkpoint helpers materialize deferred wrappers cleanly.
            sample_sh_ten = deferred_moment_tensors[0]
            expected_cpu = sample_sh_ten.data.materialize().cpu()
            tasd_copy = MCoreTensorAwareStateDict(
                common={}, sharded_state_dict={'t': dataclasses.replace(sample_sh_ten)}
            )
            tasd_copy.copy_tensors_to_cpu(non_blocking=True)
            torch.cuda.synchronize()
            snap = tasd_copy.sharded_state_dict['t'].data
            assert type(snap) is torch.Tensor
            assert snap.device.type == "cpu" and snap.dtype == torch.float32
            assert torch.equal(snap, expected_cpu)

            tasd_pop = MCoreTensorAwareStateDict(
                common={}, sharded_state_dict={'t': dataclasses.replace(sample_sh_ten)}
            )
            popped = tasd_pop.pop_tensors()
            assert len(popped) == 1 and type(popped[0]) is torch.Tensor
            assert popped[0].dtype == torch.float32
            assert torch.equal(popped[0].cpu(), expected_cpu)

            # Capture exact expected unscaled states before saving.
            expected_states = {}
            for model_param in dist_opt.model_param_group_index_map:
                tensors = dist_opt._get_main_param_and_optimizer_states(model_param)
                expected_states[dist_opt._param_name(model_param)] = {
                    key: tensor.detach().cpu().clone()
                    for key, tensor in tensors.items()
                    if key != 'step'
                }

            save(sharded_sd, ckpt_dir)

            # Verify bit-exact FP32 checkpoint content on disk by loading into a fresh FP32-moment
            # optimizer (no rescaling loss on load, proving exact save-time unscaling).
            model_fp32, optimizer_fp32 = setup_model_and_optimizer(
                seed=8,
                tp=1,
                pp=1,
                chunked_optimizer_state_offload=False,
                use_precision_aware_optimizer=True,
                initialize_optimizer_state=False,
                optimizer_config_kwargs={
                    'lr': 1e-2,
                    'exp_avg_dtype': torch.float32,
                    'exp_avg_sq_dtype': torch.float32,
                    'store_param_remainders': True,
                    'fp8_recipe': fp8_recipe,
                },
            )
            with torch.no_grad():
                for p_a, p_b in zip(model[0].parameters(), model_fp32[0].parameters()):
                    p_b.copy_(p_a)

            load_template = optimizer_fp32.sharded_state_dict(
                model_fp32[0].sharded_state_dict(), is_loading=True, metadata=metadata
            )
            optimizer_fp32.load_state_dict(load(load_template, ckpt_dir))

            dist_opt_fp32 = optimizer_fp32.chained_optimizers[0]
            for model_param in dist_opt_fp32.model_param_group_index_map:
                param_name = dist_opt_fp32._param_name(model_param)
                loaded = dist_opt_fp32._get_main_param_and_optimizer_states(model_param)
                for key, expected in expected_states[param_name].items():
                    assert torch.equal(
                        loaded[key].detach().cpu(), expected
                    ), f"Deferred-unscaled checkpoint mismatch for {param_name}.{key}"

    @pytest.mark.parametrize("thread_count", [1, 2])
    def test_deferred_unscale_sync_save_releases_tensors_across_buckets(
        self, tmp_path_dist_ckpt, thread_count
    ):
        """Sync TORCH_SAVE releases materialized FP32 shards even across many distinct FQNs."""
        Utils.initialize_model_parallel(1, 1)
        num_buckets = 16
        # 16 buckets x 2 moments = 32 distinct FQNs x 4 MiB FP32 (128 MiB if retained),
        # exceeding FileSystemWriter's default 10 MB per_thread_copy_ahead window.
        sharded_sd = {}
        expected = {}
        for bucket_idx in range(num_buckets):
            for moment_idx, moment_name in enumerate(("exp_avg", "exp_avg_sq")):
                raw = torch.full(
                    (1, 1024, 1024), float(bucket_idx + 1 + 0.1 * moment_idx), dtype=torch.float16
                )
                scale = torch.tensor(0.5 + 0.01 * bucket_idx, dtype=torch.float32)
                key = f"opt.bucket_idx_{bucket_idx}.{moment_name}"
                deferred = DeferredUnscaledTensor(raw, scale)
                expected[key] = deferred.materialize()
                sharded_sd[key] = ShardedTensor.from_rank_offsets(
                    key, deferred, (0, Utils.rank, Utils.world_size), replica_id=(0, 0, 0)
                )

        with TempNamedDir(
            tmp_path_dist_ckpt / f"deferred_unscale_release_t{thread_count}", sync=True
        ) as ckpt_dir:
            refs: list[weakref.ref[torch.Tensor]] = []
            live_counts: list[int] = []
            lock = threading.Lock()
            orig_torch_save = torch.save

            def _tracking_save(obj, *args, **kwargs):
                res = orig_torch_save(obj, *args, **kwargs)
                if isinstance(obj, torch.Tensor):
                    with lock:
                        refs.append(weakref.ref(obj))
                        live_counts.append(sum(ref() is not None for ref in refs))
                return res

            strategy = TorchDistSaveShardedStrategy(thread_count=thread_count)
            with mock.patch.object(torch, "save", new=_tracking_save):
                save(sharded_sd, ckpt_dir, sharded_strategy=strategy)

            gc.collect()
            assert len(live_counts) == num_buckets * 2
            # Stock PyTorch FileSystemWriter retains all 32 tensors (one per FQN) until close.
            # With thread_count=1 (_OverlappingCpuLoader, 10 MB copy-ahead, 4 MiB tensors) at most
            # ~4 tensors are in flight; with thread_count=2 (_SerialCpuLoader) at most thread_count.
            max_expected_live = 5 if thread_count == 1 else thread_count
            assert max(live_counts) <= max_expected_live, (
                f"Expected materialized FP32 tensors to be released incrementally "
                f"(<= {max_expected_live}), got max live {max(live_counts)} / {len(live_counts)}"
            )
            assert sum(ref() is not None for ref in refs) == 0

            load_sd = {
                key: ShardedTensor.from_rank_offsets(
                    key,
                    torch.empty_like(exp_tensor),
                    (0, Utils.rank, Utils.world_size),
                    replica_id=(0, 0, 0),
                )
                for key, exp_tensor in expected.items()
            }
            loaded = load(load_sd, ckpt_dir)
            for key, exp_tensor in expected.items():
                assert torch.equal(loaded[key], exp_tensor)

    @pytest.mark.skipif(
        not is_torch_min_version("2.6a0"),
        reason="distributed optimizer torch_dist formats require PyTorch 2.6a0 or later",
    )
    @pytest.mark.parametrize(
        'sharding_type',
        [
            'dp_reshardable',
            'dp_zero_gather_scatter',
            'fully_reshardable',
            # fsdp_dtensor uses a separate optimizer path. fully_sharded_model_space is
            # deprecated and cannot be constructed with the current ShardedTensor API.
        ],
    )
    def test_torch_dist_optimizer_state_dict_key_types(self, sharding_type):
        """torch_dist optimizer checkpoints use only string or integer mapping keys."""
        # PP=2 keeps DP at world_size / 2: with DP == world_size the last rank's slice of the
        # single grad bucket of this tiny model is empty on 8 GPUs ('empty bucket encountered').
        Utils.initialize_model_parallel(1, 2)
        model, optimizer = setup_model_and_optimizer(
            seed=2, tp=1, pp=2, bf16=True, dist_opt=True, initialize_fn=initialize_pp_agnostic_model
        )
        distributed_optimizer = self._unwrap_distributed_optimizer(optimizer)
        runtime_dtype_keys = [
            dtype
            for per_buffer_numel in distributed_optimizer.per_bucket_numel
            for dtype in per_buffer_numel
        ]
        assert runtime_dtype_keys
        assert set(runtime_dtype_keys) == {'param_torch:bfloat16'}
        metadata = {
            'distrib_optim_sharding_type': sharding_type,
            'distrib_optim_fully_reshardable_mem_efficient': False,
        }

        optim_sd = optimizer.sharded_state_dict(model[0].sharded_state_dict(), metadata=metadata)
        unsupported_keys = [
            (path, key)
            for path, key in iter_state_dict_keys(optim_sd)
            if not isinstance(key, (str, int))
        ]

        assert not unsupported_keys
        runtime_dtype_keys = [
            dtype
            for per_buffer_numel in distributed_optimizer.per_bucket_numel
            for dtype in per_buffer_numel
        ]
        assert runtime_dtype_keys and all(isinstance(key, str) for key in runtime_dtype_keys)

    @pytest.mark.skipif(
        not is_torch_min_version("2.6a0"),
        reason="distributed optimizer torch_dist formats require PyTorch 2.6a0 or later",
    )
    @pytest.mark.parametrize('sharding_type', ['dp_reshardable', 'dp_zero_gather_scatter'])
    @pytest.mark.parametrize('legacy_keys', [False, True])
    @pytest.mark.parametrize('grad_dtype_change', [False, True])
    def test_optimizer_checkpoint_key_compatibility(
        self, tmp_path_dist_ckpt, sharding_type, legacy_keys, grad_dtype_change
    ):
        """String- and tuple-key checkpoints load without compatibility settings.

        With `grad_dtype_change` the checkpoint is saved with bf16 main grads and loaded by an
        optimizer using fp32 main grads: the optimizer state does not depend on the grad dtype,
        so the load must succeed for both key spellings.
        """
        # PP=2 keeps DP at world_size / 2 (see test_torch_dist_optimizer_state_dict_key_types).
        Utils.initialize_model_parallel(1, 2)
        checkpoint_version = 3.0 if legacy_keys else 3.1
        metadata = {'distrib_optim_sharding_type': sharding_type}

        with TempNamedDir(
            tmp_path_dist_ckpt
            / f'test_key_compatibility_{sharding_type}_{legacy_keys}_{grad_dtype_change}',
            sync=True,
        ) as ckpt_dir:
            # Legacy (pre-3.1) keys carried the grad dtype of the saving run (bf16 here).
            dtype_key_context = (
                mock.patch(
                    'megatron.core.optimizer.distrib_optimizer._get_dtype_key',
                    side_effect=lambda param_dtype: (param_dtype, torch.bfloat16),
                )
                if legacy_keys
                else nullcontext()
            )
            with dtype_key_context:
                model_A, optimizer_A = setup_model_and_optimizer(
                    seed=2,
                    tp=1,
                    pp=2,
                    bf16=True,
                    dist_opt=True,
                    initialize_fn=initialize_pp_agnostic_model,
                )
                optim_sd = optimizer_A.sharded_state_dict(
                    model_A[0].sharded_state_dict(), metadata=metadata
                )

            has_tuple_key = torch.tensor(
                any(isinstance(key, tuple) for _, key in iter_state_dict_keys(optim_sd)),
                device='cuda',
                dtype=torch.int,
            )
            torch.distributed.all_reduce(has_tuple_key, op=torch.distributed.ReduceOp.MAX)
            assert bool(has_tuple_key.item()) == legacy_keys

            save(
                {'checkpoint_version': checkpoint_version, 'optimizer': optim_sd},
                ckpt_dir,
                content_metadata=metadata,
            )
            optim_param_state_A = get_param_state_dp_zero(optimizer_A)

            model_B, optimizer_B = setup_model_and_optimizer(
                seed=3,
                tp=1,
                pp=2,
                bf16=True,
                dist_opt=True,
                initialize_fn=initialize_pp_agnostic_model,
                grad_reduce_in_fp32=grad_dtype_change,
            )
            distributed_optimizer_B = self._unwrap_distributed_optimizer(optimizer_B)
            assert all(
                buffer.grad_dtype == (torch.float32 if grad_dtype_change else torch.bfloat16)
                for buffer in distributed_optimizer_B.buffers
            )
            common_state = load_common_state_dict(ckpt_dir)
            assert common_state['checkpoint_version'] == checkpoint_version
            loaded_metadata = load_content_metadata(preloaded_state_dict=common_state)
            loaded_metadata['checkpoint_version'] = common_state['checkpoint_version']
            if legacy_keys:
                # What `load_checkpoint` derives from the checkpoint for pre-3.1 optimizer FQNs.
                # Only dp_reshardable puts the dtype into ShardedTensor FQNs; dp_zero_gather_scatter
                # keeps it as dict keys inside a ShardedObject, which load_state_dict normalizes.
                loaded_metadata['legacy_grad_dtypes'] = get_legacy_grad_dtypes(
                    load_tensors_metadata(ckpt_dir).keys()
                )
                assert loaded_metadata['legacy_grad_dtypes'] == (
                    {'torch.bfloat16': 'torch.bfloat16'}
                    if sharding_type == 'dp_reshardable'
                    else {}
                )
            load_sharded_state_dict = {
                'optimizer': optimizer_B.sharded_state_dict(
                    model_B[0].sharded_state_dict(), metadata=loaded_metadata, is_loading=True
                )
            }
            if sharding_type == 'dp_reshardable':
                uses_legacy_dtype_fqn = any(
                    '.dtype_(torch.' in value.key
                    for value in nested_values(load_sharded_state_dict)
                    if isinstance(value, ShardedTensor)
                )
                assert uses_legacy_dtype_fqn == legacy_keys
            loaded_state_dict = load(load_sharded_state_dict, ckpt_dir)
            loaded_has_tuple_key = torch.tensor(
                any(isinstance(key, tuple) for _, key in iter_state_dict_keys(loaded_state_dict)),
                device='cuda',
                dtype=torch.int,
            )
            torch.distributed.all_reduce(loaded_has_tuple_key, op=torch.distributed.ReduceOp.MAX)
            assert bool(loaded_has_tuple_key.item()) == legacy_keys

            optimizer_B.load_state_dict(loaded_state_dict['optimizer'])
            optim_param_state_B = get_param_state_dp_zero(optimizer_B)

            # The compatibility boundary normalizes old state before the regular loader sees it.
            loaded_has_tuple_key = torch.tensor(
                any(isinstance(key, tuple) for _, key in iter_state_dict_keys(loaded_state_dict)),
                device='cuda',
                dtype=torch.int,
            )
            torch.distributed.all_reduce(loaded_has_tuple_key, op=torch.distributed.ReduceOp.MAX)
            assert not bool(loaded_has_tuple_key.item())

            if legacy_keys:
                distributed_optimizer_A = self._unwrap_distributed_optimizer(optimizer_A)
                distributed_optimizer_A._back_compat_normalize_loaded_dtype_keys(
                    optim_param_state_A, checkpoint_version
                )

            assert self.check_equal_dp_zero_state(
                optim_param_state_A,
                optim_param_state_B,
                same_dp_group=True,
                raise_if_different=True,
            )

            # Loading a tuple-key checkpoint must not affect subsequent checkpoint saves.
            resaved_optim_sd = optimizer_B.sharded_state_dict(
                model_B[0].sharded_state_dict(), metadata=metadata
            )
            assert all(
                isinstance(key, (str, int)) for _, key in iter_state_dict_keys(resaved_optim_sd)
            )

    def test_optimizer_load_template_without_checkpoint_version_warns(self, caplog):
        """A loading template built without metadata['checkpoint_version'] says so loudly.

        The legacy (pre-3.1) key mapping is selected by that version. Without it the template
        silently uses the current key spelling and a pre-3.1 checkpoint fails later with an opaque
        'missing key' error, so the optimizer now warns at template-construction time.
        """
        Utils.initialize_model_parallel(1, 2)
        model, optimizer = setup_model_and_optimizer(
            seed=2, tp=1, pp=2, bf16=True, dist_opt=True, initialize_fn=initialize_pp_agnostic_model
        )
        model_sd = model[0].sharded_state_dict()
        logger_name = 'megatron.core.optimizer.distrib_optimizer'

        def version_warnings():
            return [r for r in caplog.records if "metadata['checkpoint_version']" in r.getMessage()]

        with caplog.at_level(logging.WARNING, logger=logger_name):
            optimizer.sharded_state_dict(
                model_sd,
                is_loading=True,
                metadata={'distrib_optim_sharding_type': 'dp_reshardable'},
            )
        # log_single_rank only emits on rank 0.
        assert bool(version_warnings()) == (Utils.rank == 0)

        caplog.clear()
        with caplog.at_level(logging.WARNING, logger=logger_name):
            optimizer.sharded_state_dict(
                model_sd,
                is_loading=True,
                metadata={
                    'distrib_optim_sharding_type': 'dp_reshardable',
                    'checkpoint_version': 3.1,
                },
            )
        assert not version_warnings()

    @pytest.mark.skipif(
        not is_torch_min_version("2.6a0"),
        reason="distributed optimizer torch_dist formats require PyTorch 2.6a0 or later",
    )
    @pytest.mark.parametrize('sharding_type', ['dp_reshardable', 'dp_zero_gather_scatter'])
    @pytest.mark.parametrize('legacy_keys', [False, True])
    @pytest.mark.parametrize(
        ('precision', 'recipe'), [('fp8', 'delayed'), ('fp8', 'mxfp8'), ('fp4', 'nvfp4')]
    )
    def test_optimizer_checkpoint_key_compatibility_quantized_params(
        self, tmp_path_dist_ckpt, sharding_type, legacy_keys, precision, recipe
    ):
        """fp8 / nvfp4 parameters live in torch.uint8 buffers next to the bf16 ones.

        Saves with bf16 main grads and loads with fp32 main grads, with the string keys and with
        the legacy tuple keys, so both buffer kinds and the uint8-aware code (key spelling,
        `split_state_dict_if_needed` detection on the dp_zero path) are exercised.
        """
        available, reason = _quantized_param_storage_support(precision, recipe)
        if not available:
            pytest.skip(f'{precision}/{recipe} parameter storage not available here: {reason}')
        Utils.initialize_model_parallel(1, 2)
        checkpoint_version = 3.0 if legacy_keys else 3.1
        metadata = {'distrib_optim_sharding_type': sharding_type}
        initialize_fn = partial(initialize_quantized_gpt_model, precision=precision, recipe=recipe)
        gather_kwargs = {
            'fp8_param_gather': precision == 'fp8',
            'fp4_param_gather': precision == 'fp4',
            'reuse_grad_buf_for_mxfp8_param_ag': recipe == 'mxfp8',
        }

        with TempNamedDir(
            tmp_path_dist_ckpt
            / f'test_key_compatibility_{precision}_{recipe}_{sharding_type}_{legacy_keys}',
            sync=True,
        ) as ckpt_dir:
            # Legacy (pre-3.1) keys carried the grad dtype of the saving run (bf16 here).
            dtype_key_context = (
                mock.patch(
                    'megatron.core.optimizer.distrib_optimizer._get_dtype_key',
                    side_effect=lambda param_dtype: (param_dtype, torch.bfloat16),
                )
                if legacy_keys
                else nullcontext()
            )
            with dtype_key_context:
                model_A, optimizer_A = setup_model_and_optimizer(
                    seed=2,
                    tp=1,
                    pp=2,
                    bf16=True,
                    dist_opt=True,
                    initialize_fn=initialize_fn,
                    **gather_kwargs,
                )
                optim_sd = optimizer_A.sharded_state_dict(
                    model_A[0].sharded_state_dict(), metadata=metadata
                )
            distributed_optimizer_A = self._unwrap_distributed_optimizer(optimizer_A)
            assert {buffer.param_dtype for buffer in distributed_optimizer_A.buffers} == {
                torch.uint8,
                torch.bfloat16,
            }
            runtime_keys = {
                key
                for per_buffer_numel in distributed_optimizer_A.per_bucket_numel
                for key in per_buffer_numel
            }
            if legacy_keys:
                assert runtime_keys == {
                    (torch.uint8, torch.bfloat16),
                    (torch.bfloat16, torch.bfloat16),
                }
            else:
                assert runtime_keys == {'param_torch:uint8', 'param_torch:bfloat16'}

            save(
                {'checkpoint_version': checkpoint_version, 'optimizer': optim_sd},
                ckpt_dir,
                content_metadata=metadata,
            )
            optim_param_state_A = get_param_state_dp_zero(optimizer_A)

            model_B, optimizer_B = setup_model_and_optimizer(
                seed=3,
                tp=1,
                pp=2,
                bf16=True,
                dist_opt=True,
                initialize_fn=initialize_fn,
                grad_reduce_in_fp32=True,
                **gather_kwargs,
            )
            distributed_optimizer_B = self._unwrap_distributed_optimizer(optimizer_B)
            assert all(
                buffer.grad_dtype == torch.float32 for buffer in distributed_optimizer_B.buffers
            )
            common_state = load_common_state_dict(ckpt_dir)
            loaded_metadata = load_content_metadata(preloaded_state_dict=common_state)
            loaded_metadata['checkpoint_version'] = common_state['checkpoint_version']
            if legacy_keys:
                loaded_metadata['legacy_grad_dtypes'] = get_legacy_grad_dtypes(
                    load_tensors_metadata(ckpt_dir).keys()
                )
                if sharding_type == 'dp_reshardable':
                    assert loaded_metadata['legacy_grad_dtypes'] == {
                        'torch.uint8': 'torch.bfloat16',
                        'torch.bfloat16': 'torch.bfloat16',
                    }
            load_sharded_state_dict = {
                'optimizer': optimizer_B.sharded_state_dict(
                    model_B[0].sharded_state_dict(), metadata=loaded_metadata, is_loading=True
                )
            }
            if sharding_type == 'dp_reshardable':
                legacy_fqns = [
                    value.key
                    for value in nested_values(load_sharded_state_dict)
                    if isinstance(value, ShardedTensor) and '.dtype_(torch.' in value.key
                ]
                assert bool(legacy_fqns) == legacy_keys
                if legacy_keys:
                    assert any(
                        '.dtype_(torch.uint8, torch.bfloat16).' in key for key in legacy_fqns
                    )
            loaded_state_dict = load(load_sharded_state_dict, ckpt_dir)
            optimizer_B.load_state_dict(loaded_state_dict['optimizer'])
            optim_param_state_B = get_param_state_dp_zero(optimizer_B)

            if legacy_keys:
                distributed_optimizer_A._back_compat_normalize_loaded_dtype_keys(
                    optim_param_state_A, checkpoint_version
                )
            assert self.check_equal_dp_zero_state(
                optim_param_state_A,
                optim_param_state_B,
                same_dp_group=True,
                raise_if_different=True,
            )

    @pytest.mark.parametrize("fully_parallel", [False, True])
    @pytest.mark.parametrize(
        ("tp_pp_ep", "is_moe", "is_mla", "test_step", "kwargs"),
        [
            ((2, 2, 1), False, False, False, {}),  # check TP
            ((1, 2, 1), False, False, True, {}),  # check "step" is synced
            ((1, 2, 1), False, True, False, {}),  # check param group order is right
            (
                (1, 8, 1),
                False,
                False,
                False,
                {
                    "account_for_embedding_in_pipeline_split": True,
                    "account_for_loss_in_pipeline_split": True,
                },
            ),  # check embedding standalone
            (
                (1, 2, 2),
                True,
                False,
                True,
                {"moe_layer_freq": [0, 0, 0, 1, 1, 1]},
            ),  # check moe not on all ranks (case 1)
            (
                (1, 2, 2),
                True,
                False,
                True,
                {"moe_layer_freq": [1, 1, 1, 0, 0, 0]},
            ),  # check moe not on all ranks (case 2)
        ],
    )
    def test_optimizer_common_state_dict(
        self, tmp_path_dist_ckpt, fully_parallel, tp_pp_ep, is_moe, is_mla, test_step, kwargs
    ):
        initialize_fn = partial(initialize_real_model, is_moe=is_moe, is_mla=is_mla, **kwargs)

        # Initialize parallel
        tp, pp, ep = tp_pp_ep
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=tp,
            pipeline_model_parallel_size=pp,
            expert_model_parallel_size=ep,
        )
        rank = torch.distributed.get_rank()

        with TempNamedDir(tmp_path_dist_ckpt / 'test_dp_sharding', sync=True) as ckpt_dir:
            mock_args = parse_args(ignore_unknown_args=True)
            mock_args.use_distributed_optimizer = True
            mock_args.save_tokenizer_assets = False
            with mock.patch('megatron.training.checkpointing.get_args', new=lambda: mock_args):
                # Initialize model and optimizer A
                if is_moe:
                    model, optimizer_A = setup_moe_model_and_optimizer(
                        seed=2, tp=tp, pp=pp, ep=ep, initialize_fn=initialize_fn
                    )
                else:
                    model, optimizer_A = setup_model_and_optimizer(
                        seed=2, tp=tp, pp=pp, initialize_fn=initialize_fn
                    )
                if test_step:
                    # Simulate "step" not set in some of the param groups on rank 0.
                    # TE FusedAdam may have "step" not set in some of the param groups on some ranks.
                    for i, param_group in enumerate(
                        optimizer_A.chained_optimizers[0].optimizer.param_groups
                    ):
                        if rank > 0 or i == 0:
                            param_group['step'] = 1234

                # Save checkpoint
                init_checkpointing_mock_args(mock_args, ckpt_dir, fully_parallel=fully_parallel)
                from megatron.training.training import preprocess_common_state_dict

                sync_checkpoint_config(mock_args)
                save_checkpoint(
                    10,
                    model,
                    optimizer_A,
                    None,
                    0,
                    preprocess_common_state_dict_fn=preprocess_common_state_dict,
                )

                # Get optimizer A param state
                optim_param_state_A = optimizer_A.state_dict()

                # Initialize model and optimizer B
                if is_moe:
                    model, optimizer_B = setup_moe_model_and_optimizer(
                        seed=3, tp=tp, pp=pp, ep=ep, initialize_fn=initialize_fn
                    )
                else:
                    model, optimizer_B = setup_model_and_optimizer(
                        seed=3, tp=tp, pp=pp, initialize_fn=initialize_fn
                    )
                # Load optimizer B from checkpoint
                sync_checkpoint_config(mock_args)
                load_checkpoint_no_arg_checks(model, optimizer_B, None)
                if test_step:
                    # Complete "step" for comparison
                    for i, param_group in enumerate(
                        optimizer_A.chained_optimizers[0].optimizer.param_groups
                    ):
                        if rank == 0 and i > 0:
                            param_group['step'] = 1234
                # Get optimizer B param state
                optim_param_state_B = optimizer_B.state_dict()

                # Test both param state dicts are equal
                diffs = diff(optim_param_state_A, optim_param_state_B)
                assert not any(map(bool, diffs)), (rank, diffs)

        Utils.destroy_model_parallel()

    @pytest.mark.parametrize(
        ('src_tp_pp', 'dest_tp_pp', 'use_glu'),
        [((2, 2), (2, 4), False), ((1, 8), (4, 1), True), ((2, 4), (4, 2), False)],
    )
    def test_finetune_doesnt_load_optimizer(
        self, tmp_path_dist_ckpt, src_tp_pp, dest_tp_pp, use_glu, run_config
    ):
        """Test finetuning doesn't try to load the optimizer."""
        Utils.initialize_model_parallel(*src_tp_pp)
        with TempNamedDir(
            tmp_path_dist_ckpt / 'test_finetune_doesnt_load_optimizer', sync=True
        ) as ckpt_dir:
            mock_args = parse_args(ignore_unknown_args=True)
            mock_args.save_tokenizer_assets = False
            with mock.patch('megatron.training.checkpointing.get_args', new=lambda: mock_args):
                init_basic_mock_args(mock_args, tp=src_tp_pp[0], pp=src_tp_pp[1])
                init_checkpointing_mock_args(mock_args, ckpt_dir, False)

                model, optimizer = setup_model_and_optimizer(
                    seed=2,
                    tp=src_tp_pp[0],
                    pp=src_tp_pp[1],
                    initialize_fn=partial(initialize_gpt_model, use_glu=use_glu),
                )

                run_config.model.transformer = model[0].config
                sync_checkpoint_config(mock_args)
                save_checkpoint(10, model, optimizer, None, 0)
                Utils.destroy_model_parallel()

                Utils.initialize_model_parallel(*dest_tp_pp)
                mock_args.tensor_model_parallel_size = dest_tp_pp[0]
                mock_args.pipeline_model_parallel_size = dest_tp_pp[1]
                model, optimizer = setup_model_and_optimizer(
                    seed=3,
                    tp=dest_tp_pp[0],
                    pp=dest_tp_pp[1],
                    initialize_fn=partial(initialize_gpt_model, use_glu=use_glu),
                )
                run_config.model.transformer = model[0].config
                model_unloaded_state_dict = deepcopy(model[0].state_dict())
                optim_unloaded_state_dict = deepcopy(optimizer.state_dict())

                # Load with different TPxPP should raise DistributeOptimizer error
                with pytest.raises(RuntimeError) as exc_info:
                    sync_checkpoint_config(mock_args)
                    load_checkpoint_no_arg_checks(model, optimizer, None)
                # "(TP, PP) mismatch" check is for backwards compatibility tests
                assert "(TP, PP) mismatch" in str(
                    exc_info.value
                ) or "(TP, PP, encoder TP, encoder PP) mismatch" in str(exc_info.value)

                # Check that the state didn't change
                assert not any(diff(model[0].state_dict(), model_unloaded_state_dict))
                assert not any(diff(optimizer.state_dict(), optim_unloaded_state_dict))

                # Now test the same with a `finetune` flag
                mock_args.finetune = True
                sync_checkpoint_config(mock_args)
                load_checkpoint_no_arg_checks(model, optimizer, None)

                # Model weights should be different, but optimizer state is unchanged
                diffs = diff(model[0].state_dict(), model_unloaded_state_dict)
                # diffs[0] and diffs[1] is structural diff, diffs[2] is values diff -
                # we expect only values diff
                assert not diffs[0] and not diffs[1] and diffs[2]
                assert not any(diff(optimizer.state_dict(), optim_unloaded_state_dict))

                # ... or `no_load_optim` flag
                model, optimizer = setup_model_and_optimizer(
                    seed=3,
                    tp=dest_tp_pp[0],
                    pp=dest_tp_pp[1],
                    initialize_fn=partial(initialize_gpt_model, use_glu=use_glu),
                )
                mock_args.finetune = False
                mock_args.no_load_optim = True
                mock_args.no_load_rng = True
                sync_checkpoint_config(mock_args)
                load_checkpoint_no_arg_checks(model, optimizer, None)

                # Model weights should be different, but optimizer state is unchanged
                diffs = diff(model[0].state_dict(), model_unloaded_state_dict)
                # diffs[0] and diffs[1] is structural diff, diffs[2] is values diff -
                # we expect only values diff
                assert not diffs[0] and not diffs[1] and diffs[2]
                assert not any(diff(optimizer.state_dict(), optim_unloaded_state_dict))

    @pytest.mark.skipif(
        not is_torch_min_version("2.6a0"), reason="dp_reshardable requires PyTorch 2.6a0 or later"
    )
    @pytest.mark.parametrize(
        ('src_tp_pp', 'dest_tp_pp', 'src_bucket_pad_divisor', 'dest_bucket_pad_divisor'),
        [
            # PP must be decreasing
            # Note: PP must be > 1 if TP <= 2 because of empty buckets otherwise
            ((1, 2), (1, 2), 8 * 7, 8 * 5),
            ((2, 4), (2, 4), 128, 128),
            ((8, 1), (8, 1), 8, 4 * 11),
            # DP resharding:
            ((4, 2), (4, 1), 8 * 7, 8 * 5),
            ((2, 4), (2, 2), 128, 128),
            ((1, 4), (1, 2), 8, 4 * 11),
            ((1, 8), (1, 4), 8 * 7, 8 * 5),
            ((1, 8), (1, 2), 128, 128),
        ],
    )
    def test_bucket_space_optimizer_save_load(
        self,
        tmp_path_dist_ckpt,
        src_tp_pp,
        dest_tp_pp,
        src_bucket_pad_divisor,
        dest_bucket_pad_divisor,
    ):
        """Test DistOpt save/load with dp_reshardable format.

        Since unit test have a fixed world size and "bucket_space" format is
        only DP-reshardable, we can't simply change DP. The trick is to use PP rank
        agnostic model and decrease PP for load - some DP groups will be missing
        but the common subset is enough to test correctness.
        """
        Utils.initialize_model_parallel(*src_tp_pp)
        src_num_dp_groups = src_tp_pp[1] * src_tp_pp[0]
        dest_num_dp_groups = dest_tp_pp[1] * dest_tp_pp[0]
        assert (
            dest_num_dp_groups <= src_num_dp_groups
        ), 'This test cant be run with increasing number of DP groups'

        with (
            TempNamedDir(
                tmp_path_dist_ckpt / 'test_bucket_state_optimizer_save_load_A', sync=True
            ) as ckpt_dir_A,
            TempNamedDir(
                tmp_path_dist_ckpt / 'test_bucket_state_optimizer_save_load_B', sync=True
            ) as ckpt_dir_B,
        ):
            # Init model and optimizer with "src" bucket padding
            with patch('megatron.core.optimizer.param_layout.math.lcm') as lcm_mock:
                lcm_mock.return_value = src_bucket_pad_divisor

                model_A, optimizer_A = setup_model_and_optimizer(
                    seed=2,
                    tp=src_tp_pp[0],
                    pp=src_tp_pp[1],
                    bf16=True,
                    dist_opt=True,
                    initialize_fn=initialize_pp_agnostic_model,
                )

            metadata = {'distrib_optim_sharding_type': 'dp_reshardable'}

            model_sharded_sd = model_A[0].sharded_state_dict()
            optim_sd = optimizer_A.sharded_state_dict(model_sharded_sd, metadata=metadata)
            per_bucket_numel_unpadded_A = optim_sd['param_state']['per_bucket_numel_unpadded'].data
            save(optim_sd, ckpt_dir_A)
            Utils.destroy_model_parallel()

            # Load checkpoint A with different PP (and therefore DP) and save as checkpoint B
            Utils.initialize_model_parallel(*dest_tp_pp)
            dest_dp_group_idx = torch.distributed.get_rank(
                parallel_state.get_model_parallel_group()
            )
            # Init model and optimizer with "dest" bucket padding
            with patch('megatron.core.optimizer.param_layout.math.lcm') as lcm_mock:
                lcm_mock.return_value = dest_bucket_pad_divisor

                model_B, optimizer_B = setup_model_and_optimizer(
                    seed=3,
                    tp=dest_tp_pp[0],
                    pp=dest_tp_pp[1],
                    bf16=True,
                    dist_opt=True,
                    initialize_fn=initialize_pp_agnostic_model,
                )

            model_sharded_sd = model_B[0].sharded_state_dict()
            load_sharded_state_dict = optimizer_B.sharded_state_dict(
                model_sharded_sd, metadata=metadata, is_loading=True
            )
            state_dict, missing_keys, unexpected_keys = load(
                load_sharded_state_dict, ckpt_dir_A, strict=StrictHandling.RETURN_ALL
            )

            # Check that because of decreasing PP, some DP groups were not read.
            assert not unexpected_keys
            missing_dp_groups = set()
            for missing_key in missing_keys:
                match = re.search(r'dp_group_idx_(\d+)', missing_key)
                assert match is not None
                missing_dp_groups.add(int(match.group(1)))

            assert missing_dp_groups == set(range(dest_num_dp_groups, src_num_dp_groups))

            # Save optimizer B checkpoint to compare them
            optimizer_B.load_state_dict(state_dict)
            model_sharded_sd = model_B[0].sharded_state_dict()
            optim_sd = optimizer_B.sharded_state_dict(model_sharded_sd, metadata=metadata)
            per_bucket_numel_unpadded_B = optim_sd['param_state']['per_bucket_numel_unpadded'].data
            save(optim_sd, ckpt_dir_B)
            Utils.destroy_model_parallel()

            # Test both checkpoints are equal
            # Ckpt A has more keys because of larger PP.
            # Each rank tests correctness within its DP group, and only unpadded tensor part.
            assert per_bucket_numel_unpadded_A == per_bucket_numel_unpadded_B
            assert len(per_bucket_numel_unpadded_A) == 1  # Assuming a simple case with one buffer
            per_bucket_numel_unpadded_A = per_bucket_numel_unpadded_A[0]
            assert len(per_bucket_numel_unpadded_A) == 1  # Assuming a simple case with one dtype
            per_bucket_numel_unpadded = next(iter(per_bucket_numel_unpadded_A.values()))
            Utils.initialize_model_parallel(1, 1)
            plain_state_dict_A = load_plain_tensors(ckpt_dir_A)
            plain_state_dict_B = load_plain_tensors(ckpt_dir_B)
            torch.distributed.barrier()

            assert any('.dtype_param_torch:bfloat16.' in key for key in plain_state_dict_B)
            assert not any('.dtype_(torch.' in key for key in plain_state_dict_B)

            # We test only the `plain_state_dict_B` keys because of decreasing PP
            for key in list(plain_state_dict_B.keys()):
                if 'per_bucket_numel' in key or 'param_state_sharding_type' in key:
                    del plain_state_dict_A[key]
                    del plain_state_dict_B[key]
                    continue
                match = re.search(r'dp_group_idx_(\d+).+bucket_idx_(\d+)', key)
                assert match is not None, key
                dp_group_idx = int(match.group(1))
                bucket_idx = int(match.group(2))
                if dp_group_idx != dest_dp_group_idx:
                    del plain_state_dict_A[key]
                    del plain_state_dict_B[key]
                else:
                    numel_unpadded = per_bucket_numel_unpadded[bucket_idx]
                    assert len(plain_state_dict_A[key]) == numel_unpadded
                    assert len(plain_state_dict_B[key]) == numel_unpadded

            only_left, only_right, mismatch = diff(plain_state_dict_A, plain_state_dict_B)

            missing_tensors = set(
                key
                for key in missing_keys
                if 'per_bucket_numel' not in key and not key.endswith('.optimizer')
            )
            assert set(key[0] for key in only_left) == missing_tensors
            assert not only_right
            assert not mismatch

    @pytest.mark.skipif(
        not is_torch_min_version("2.6a0"), reason="dp_reshardable requires PyTorch 2.6a0 or later"
    )
    @pytest.mark.parametrize(
        ('src_tp_pp', 'dest_tp_pp', 'sharding_type', 'mem_efficient'),
        [
            # PP must be decreasing
            # Note: PP must be > 1 if TP <= 2 because of empty buckets otherwise
            ((2, 4), (2, 4), 'fully_reshardable', False),
            ((4, 2), (4, 2), 'dp_reshardable', None),
            # DP resharding:
            ((4, 2), (4, 1), 'dp_reshardable', None),
            ((2, 4), (2, 2), 'fully_reshardable', False),
            ((2, 4), (2, 2), 'fully_reshardable', True),
        ],
    )
    @pytest.mark.parametrize("initalize_fn", [initialize_pp_agnostic_model])
    def test_nonreshardable_optimizer_save_load(
        self, tmp_path_dist_ckpt, src_tp_pp, dest_tp_pp, initalize_fn, sharding_type, mem_efficient
    ):
        """Generalization of the test above for different formats.

        This time we don't load "plain" tensors from the checkpoint to compare.
        Instead, we use `get_param_state_dp_zero` method to have common representation
        irrespective of DP size.

        This test requires src and dest optimizers to be on the same rank.
        The `test_model_parallel_dp_group_idx_preservation` test checks that
        there is at least one testing rank for each DP group, given the 'tp-pp-dp'
        parallel state order.
        """
        Utils.initialize_model_parallel(*src_tp_pp, order='tp-pp-dp')
        src_num_dp_groups = src_tp_pp[1] * src_tp_pp[0]
        dest_num_dp_groups = dest_tp_pp[1] * dest_tp_pp[0]
        src_dp_group_idx = torch.distributed.get_rank(parallel_state.get_model_parallel_group())
        assert (
            dest_num_dp_groups <= src_num_dp_groups
        ), 'This test cant be run with increasing number of DP groups'

        with TempNamedDir(
            tmp_path_dist_ckpt / 'test_nonreshardable_optimizer_save_load', sync=True
        ) as ckpt_dir_A:
            model_A, optimizer_A = setup_model_and_optimizer(
                seed=2,
                tp=src_tp_pp[0],
                pp=src_tp_pp[1],
                bf16=True,
                dist_opt=True,
                initialize_fn=initalize_fn,
            )

            metadata = {
                'distrib_optim_sharding_type': sharding_type,
                'distrib_optim_fully_reshardable_mem_efficient': mem_efficient,
            }

            model_sharded_sd = model_A[0].sharded_state_dict()
            optim_sd = optimizer_A.sharded_state_dict(model_sharded_sd, metadata=metadata)
            save(optim_sd, ckpt_dir_A)

            dp_zero_optim_A = get_param_state_dp_zero(optimizer_A)
            Utils.destroy_model_parallel()

            # Load checkpoint A with different TP/PP and save as checkpoint B
            Utils.initialize_model_parallel(*dest_tp_pp, order='tp-pp-dp')
            dest_dp_group_idx = torch.distributed.get_rank(
                parallel_state.get_model_parallel_group()
            )
            same_dp_group = src_dp_group_idx == dest_dp_group_idx
            model_B, optimizer_B = setup_model_and_optimizer(
                seed=3,
                tp=dest_tp_pp[0],
                pp=dest_tp_pp[1],
                bf16=True,
                dist_opt=True,
                initialize_fn=initalize_fn,
            )
            # Before checkpoint load the state is expected to differ
            dp_zero_optim_B = get_param_state_dp_zero(optimizer_B)
            assert not self.check_equal_dp_zero_state(
                dp_zero_optim_A, dp_zero_optim_B, same_dp_group
            )

            model_sharded_sd = model_B[0].sharded_state_dict()
            load_sharded_state_dict = optimizer_B.sharded_state_dict(
                model_sharded_sd, metadata=metadata, is_loading=True
            )

            state_dict, missing_keys, unexpected_keys = load(
                load_sharded_state_dict, ckpt_dir_A, strict=StrictHandling.RETURN_ALL
            )
            assert not unexpected_keys
            missing_dp_groups = set()
            for missing_key in missing_keys:
                match = re.search(r'dp_group_idx_(\d+)', missing_key)
                assert match is not None
                missing_dp_groups.add(int(match.group(1)))

            optimizer_B.load_state_dict(state_dict)
            dp_zero_optim_B = get_param_state_dp_zero(optimizer_B)

            assert self.check_equal_dp_zero_state(
                dp_zero_optim_A, dp_zero_optim_B, same_dp_group, raise_if_different=True
            )

    @staticmethod
    def _unwrap_distributed_optimizer(optimizer):
        if isinstance(optimizer, ChainedOptimizer):
            assert len(optimizer.chained_optimizers) == 1
            return optimizer.chained_optimizers[0]
        return optimizer

    @staticmethod
    def _bucket_end_paddings(buffer):
        """Bucket-end padding stripped from the coalesced world tensors, per bucket."""
        return [bucket.grad_data.numel() - bucket.numel_unpadded for bucket in buffer.buckets[:-1]]

    @pytest.mark.skipif(
        not is_torch_min_version("2.6a0"),
        reason="fully_reshardable requires PyTorch 2.6a0 or later",
    )
    @pytest.mark.parametrize(('num_buckets', 'pad_buckets'), [(2, False), (3, False), (3, True)])
    def test_fully_reshardable_multi_bucket_save_load(
        self, tmp_path_dist_ckpt, num_buckets, pad_buckets
    ):
        """Round-trip fully-reshardable optimizer state across a multi-bucket grad buffer.

        `sharded_param_state_fully_reshardable` slices the coalesced world tensors using
        `param_index_map` offsets, which include each bucket's end padding, while the world
        tensors are packed with that padding stripped. Without the per-bucket adjustment,
        every param past the first bucket is saved from the wrong offset. Existing coverage
        misses this because the default bucket size puts the whole buffer in one bucket,
        where the adjustment is always zero.
        """
        Utils.initialize_model_parallel(1, 1)
        metadata = {
            'distrib_optim_sharding_type': 'fully_reshardable',
            'distrib_optim_fully_reshardable_mem_efficient': False,
        }
        setup_kwargs = dict(
            tp=1,
            pp=1,
            bf16=True,
            dist_opt=True,
            initialize_fn=initialize_multi_bucket_model,
            ddp_num_buckets=num_buckets,
            ddp_pad_buckets_for_high_nccl_busbw=pad_buckets,
        )

        with TempNamedDir(
            tmp_path_dist_ckpt / 'test_fully_reshardable_multi_bucket_save_load', sync=True
        ) as ckpt_dir:
            model_A, optimizer_A = setup_model_and_optimizer(seed=2, **setup_kwargs)

            # Guard against the test silently degenerating into the single-bucket case that
            # already passes, or into buckets that happen to need no padding.
            for buffer in self._unwrap_distributed_optimizer(optimizer_A).buffers:
                assert len(buffer.buckets) == num_buckets, (
                    f"expected {num_buckets} buckets, got {len(buffer.buckets)}; "
                    f"the bucket-padding adjustment is a no-op with a single bucket"
                )
                paddings = self._bucket_end_paddings(buffer)
                assert any(padding > 0 for padding in paddings), (
                    f"no bucket-end padding to strip ({paddings}); this test cannot "
                    f"distinguish adjusted from unadjusted indices"
                )

            optim_sd = optimizer_A.sharded_state_dict(
                model_A[0].sharded_state_dict(), metadata=metadata
            )
            save(optim_sd, ckpt_dir)
            dp_zero_optim_A = get_param_state_dp_zero(optimizer_A)

            # A different seed, so an unloaded optimizer B is guaranteed to differ from A.
            model_B, optimizer_B = setup_model_and_optimizer(seed=3, **setup_kwargs)
            dp_zero_optim_B = get_param_state_dp_zero(optimizer_B)
            assert not self.check_equal_dp_zero_state(
                dp_zero_optim_A, dp_zero_optim_B, same_dp_group=True
            )

            load_sharded_state_dict = optimizer_B.sharded_state_dict(
                model_B[0].sharded_state_dict(), metadata=metadata, is_loading=True
            )
            state_dict, _, unexpected_keys = load(
                load_sharded_state_dict, ckpt_dir, strict=StrictHandling.RETURN_ALL
            )
            assert not unexpected_keys
            optimizer_B.load_state_dict(state_dict)

            dp_zero_optim_B = get_param_state_dp_zero(optimizer_B)
            assert self.check_equal_dp_zero_state(
                dp_zero_optim_A, dp_zero_optim_B, same_dp_group=True, raise_if_different=True
            )

    @pytest.mark.parametrize('pad_buckets', [False, True])
    def test_coalesced_world_tensors_are_compact(self, pad_buckets):
        """The coalesced world tensors are sized to exactly what the fill and read paths use.

        `get_parameter_state_dp_zero` packs bucket-by-bucket with bucket-end padding stripped,
        so `numel_unpadded` is both the last element written and the last element read once
        `param_index_map` offsets are rebased. Oversizing them would append a zero tail to
        every dp_zero_gather_scatter and legacy checkpoint, and would let an out-of-range
        slice still satisfy the length assert in the reshardable save path.
        """
        Utils.initialize_model_parallel(1, 1)
        _, optimizer = setup_model_and_optimizer(
            seed=2,
            tp=1,
            pp=1,
            bf16=True,
            dist_opt=True,
            initialize_fn=initialize_multi_bucket_model,
            ddp_num_buckets=3,
            ddp_pad_buckets_for_high_nccl_busbw=pad_buckets,
        )
        distributed_optimizer = self._unwrap_distributed_optimizer(optimizer)
        state = distributed_optimizer.get_parameter_state_dp_zero(use_gloo_comm=False)
        if parallel_state.get_data_parallel_rank(with_context_parallel=True) != 0:
            return

        for gbuf_idx, buffer in enumerate(distributed_optimizer.buffers):
            assert any(padding > 0 for padding in self._bucket_end_paddings(buffer))

            for world_tensors in state[gbuf_idx].values():
                for key, tensor in world_tensors.items():
                    if not isinstance(tensor, torch.Tensor):
                        continue
                    assert tensor.numel() == buffer.numel_unpadded, (
                        f"world tensor '{key}' is {tensor.numel()} elements, expected the "
                        f"compact {buffer.numel_unpadded}"
                    )

            # The rebased ranges must end exactly at numel_unpadded: any less and the
            # compact allocation would be wasteful, any more and it would truncate.
            cumulative_padding_stripped = [0]
            for padding in self._bucket_end_paddings(buffer):
                cumulative_padding_stripped.append(cumulative_padding_stripped[-1] + padding)
            adjusted_ends = [
                param_world_end - cumulative_padding_stripped[bucket_id]
                for _, param_world_end, bucket_id in buffer.param_index_map.values()
            ]
            assert max(adjusted_ends) == buffer.numel_unpadded

    @pytest.mark.skipif(
        not HAVE_EMERGING_OPTIMIZERS, reason="emerging_optimizers package not installed"
    )
    @pytest.mark.skipif(
        not is_torch_min_version("2.6a0"), reason="dp_reshardable requires PyTorch 2.6a0 or later"
    )
    @pytest.mark.parametrize(
        ('sharding_type', 'mem_efficient'),
        [('dp_reshardable', False), ('fully_reshardable', False), ('fully_reshardable', True)],
    )
    def test_lion_optimizer_checkpoint_round_trip(
        self, tmp_path_dist_ckpt, sharding_type, mem_efficient
    ):
        """Test DistributedOptimizer checkpoint save/load with Lion (single-moment optimizer).

        Lion is used as the scalar optimizer for Muon (muon_scalar_optimizer='lion'),
        which is the natural path where Lion ends up inside a DistributedOptimizer.
        This exercises the dynamic optimizer_state_keys logic with Lion's single
        moment ('exp_avg') instead of Adam's two ('exp_avg', 'exp_avg_sq').
        The memory-efficient fully reshardable format gathers optimizer state over the
        DistributedOptimizer's Gloo group, which the layer-wise path must pass through.
        """
        Utils.initialize_model_parallel(2, 1, order='tp-pp-dp')

        def _get_lion_distopt(optimizer):
            """Extract the Lion DistributedOptimizer from a Muon+Lion ChainedOptimizer."""
            assert isinstance(optimizer, ChainedOptimizer)
            for child in optimizer.chained_optimizers:
                if isinstance(child, DistributedOptimizer):
                    return child
            raise AssertionError("No DistributedOptimizer found in ChainedOptimizer")

        def _seed_random_optimizer_state(distopt, seed):
            """Seed non-zero random exp_avg values in the DistOpt's raw optimizer state."""
            torch.manual_seed(seed)
            for group in distopt.optimizer.param_groups:
                for p in group['params']:
                    state = distopt.optimizer.state[p]
                    if 'exp_avg' in state:
                        state['exp_avg'].copy_(torch.randn_like(p.data))

        with TempNamedDir(
            tmp_path_dist_ckpt / 'test_lion_optimizer_checkpoint', sync=True
        ) as ckpt_dir_A:
            model_A, optimizer_A = setup_model_and_optimizer(
                seed=2,
                tp=2,
                pp=1,
                bf16=True,
                dist_opt=True,
                optimizer='muon',
                optimizer_config_kwargs={'muon_scalar_optimizer': 'lion'},
            )

            lion_distopt_A = _get_lion_distopt(optimizer_A)
            assert lion_distopt_A.optimizer_state_keys == ("exp_avg",)
            _seed_random_optimizer_state(lion_distopt_A, seed=100)

            metadata = {
                'distrib_optim_sharding_type': sharding_type,
                'distrib_optim_fully_reshardable_mem_efficient': mem_efficient,
            }

            model_sharded_sd = model_A[0].sharded_state_dict()
            optim_sd = optimizer_A.sharded_state_dict(model_sharded_sd, metadata=metadata)
            save(optim_sd, ckpt_dir_A)

            dp_zero_optim_A = lion_distopt_A.get_parameter_state_dp_zero(use_gloo_comm=False)

            model_B, optimizer_B = setup_model_and_optimizer(
                seed=3,
                tp=2,
                pp=1,
                bf16=True,
                dist_opt=True,
                optimizer='muon',
                optimizer_config_kwargs={'muon_scalar_optimizer': 'lion'},
            )

            lion_distopt_B = _get_lion_distopt(optimizer_B)
            _seed_random_optimizer_state(lion_distopt_B, seed=200)

            # Before loading, state should differ.
            dp_zero_optim_B = lion_distopt_B.get_parameter_state_dp_zero(use_gloo_comm=False)
            assert not self.check_equal_dp_zero_state(dp_zero_optim_A, dp_zero_optim_B, True)

            model_sharded_sd = model_B[0].sharded_state_dict()
            load_sharded_state_dict = optimizer_B.sharded_state_dict(
                model_sharded_sd, metadata=metadata, is_loading=True
            )
            state_dict = load(load_sharded_state_dict, ckpt_dir_A)
            optimizer_B.load_state_dict(state_dict)

            # After loading, state should match.
            dp_zero_optim_B = lion_distopt_B.get_parameter_state_dp_zero(use_gloo_comm=False)
            assert self.check_equal_dp_zero_state(
                dp_zero_optim_A, dp_zero_optim_B, True, raise_if_different=True
            )

        Utils.destroy_model_parallel()

    def check_equal_dp_zero_state(
        self, dp_zero_state_A, dp_zero_state_B, same_dp_group, raise_if_different=False
    ):
        if same_dp_group and parallel_state.get_data_parallel_rank(with_context_parallel=True) == 0:
            diffs = diff(dp_zero_state_A, dp_zero_state_B)
            is_equal = not any(map(bool, diffs))
        else:
            diffs = None
            is_equal = True

        all_equal = torch.tensor(int(is_equal), device='cuda')
        torch.distributed.all_reduce(all_equal, op=torch.distributed.ReduceOp.MIN)
        if bool(all_equal.item()):
            return True
        else:
            if raise_if_different:
                raise RuntimeError(f'[{Utils.rank}] {diffs}')
            return False

    @pytest.mark.parametrize('tp_pp', [(2, 4), (4, 2), (1, 1), (2, 1), (1, 8)])
    def test_model_parallel_rank_order(self, tp_pp):
        """Verifies that DP group idx is `PP rank * TP size + TP rank`."""
        Utils.initialize_model_parallel(*tp_pp, order='tp-pp-dp')
        pp_rank = parallel_state.get_pipeline_model_parallel_rank()
        tp_rank = parallel_state.get_tensor_model_parallel_rank()
        tp_size = parallel_state.get_tensor_model_parallel_world_size()
        dp_group_idx = torch.distributed.get_rank(parallel_state.get_model_parallel_group())

        assert pp_rank * tp_size + tp_rank == dp_group_idx

    @pytest.mark.parametrize(
        ('src_pp', 'dest_pp'),
        [
            # PP must be decreasing
            (8, 1),
            (4, 1),
            (2, 1),
            (1, 1),
            (8, 2),
            (4, 2),
            (2, 2),
            (8, 4),
            (4, 4),
            (8, 4),
        ],
    )
    @pytest.mark.parametrize('tp', [1, 2, 4, 8])
    def test_model_parallel_dp_group_idx_preservation(self, tp, src_pp, dest_pp):
        """For each dst DP group, test there is at least one DP 0 rank both in the src and dest group.

        For this condition to hold, `parallel_state` must be initialized with 'tp-pp-dp' order.
        """
        assert src_pp >= dest_pp, 'This test is only for decreasing PP'
        if tp * src_pp > Utils.world_size:
            pytest.skip(f'TP ({tp}) * PP ({src_pp}) > {Utils.world_size}')

        Utils.initialize_model_parallel(tp, src_pp, order='tp-pp-dp')
        src_dp_group_idx = torch.distributed.get_rank(parallel_state.get_model_parallel_group())
        Utils.initialize_model_parallel(tp, dest_pp, order='tp-pp-dp')
        dest_dp_group_idx = torch.distributed.get_rank(parallel_state.get_model_parallel_group())
        num_dest_dp_groups = tp * dest_pp

        is_dp_rank_zero = parallel_state.get_data_parallel_rank(with_context_parallel=True) == 0
        if src_dp_group_idx == dest_dp_group_idx and is_dp_rank_zero:
            same_dp_group_idx = src_dp_group_idx
        else:
            same_dp_group_idx = None

        same_groups = [None] * Utils.world_size
        torch.distributed.all_gather_object(same_groups, same_dp_group_idx)

        same_groups = set(g for g in same_groups if g is not None)
        # Check each dst group has at least 1 rank both in src and dest
        assert same_groups == set(range(num_dest_dp_groups))


class TestFP32Optimizer:
    def setup_method(self, method):
        pass

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    @pytest.mark.parametrize(
        ('src_tp_pp', 'dest_tp_pp'), [((2, 4), (2, 4)), ((2, 4), (4, 2)), ((8, 1), (1, 2))]
    )
    def test_fp32_optimizer_resharding(self, tmp_path_dist_ckpt, src_tp_pp, dest_tp_pp):
        # sync=True to make sure other ranks wait for rank 0 to finish creating directory.

        def preprocess_fn(optim_common_dict):
            import copy

            preprocessed_optimzier_common_dict = copy.deepcopy(optim_common_dict)
            list = preprocessed_optimzier_common_dict['optimizer']['param_groups']
            for dict_item in list:
                del dict_item['wd_mult']
            return preprocessed_optimzier_common_dict

        Utils.initialize_model_parallel(*src_tp_pp)
        with TempNamedDir(
            tmp_path_dist_ckpt / 'test_fp32_optimizer_state_dict_A', sync=True
        ) as ckpt_dir_A:
            with TempNamedDir(
                tmp_path_dist_ckpt / 'test_fp32_optimizer_state_dict_B', sync=True
            ) as ckpt_dir_B:

                model_A, optimizer_A = setup_model_and_optimizer(
                    seed=2,
                    tp=src_tp_pp[0],
                    pp=src_tp_pp[1],
                    initialize_fn=initialize_small_model,
                    bf16=False,
                )

                metadata = {'distrib_optim_sharding_type': 'fully_reshardable'}

                save(
                    optimizer_A.sharded_state_dict(
                        model_A[0].sharded_state_dict(), metadata=metadata
                    ),
                    ckpt_dir_A,
                    preprocess_common_before_consistancy_check=preprocess_fn,
                )
                Utils.destroy_model_parallel()

                # Load checkpoint A with different TP/PP and save as checkpoint B
                Utils.initialize_model_parallel(*dest_tp_pp)
                model_B, optimizer_B = setup_model_and_optimizer(
                    seed=3,
                    tp=dest_tp_pp[0],
                    pp=dest_tp_pp[1],
                    initialize_fn=initialize_small_model,
                    bf16=False,
                )
                load_sharded_state_dict = optimizer_B.sharded_state_dict(
                    model_B[0].sharded_state_dict(), is_loading=True, metadata=metadata
                )
                state_dict = load(load_sharded_state_dict, ckpt_dir_A)

                optimizer_B.load_state_dict(state_dict)
                save(
                    optimizer_B.sharded_state_dict(
                        model_B[0].sharded_state_dict(), metadata=metadata
                    ),
                    ckpt_dir_B,
                )
                Utils.destroy_model_parallel()

                # Test both checkpoints are equal
                Utils.initialize_model_parallel(1, 1)
                plain_state_dict_A = load_plain_tensors(ckpt_dir_A)
                plain_state_dict_B = load_plain_tensors(ckpt_dir_B)
                diffs = diff(plain_state_dict_A, plain_state_dict_B)
                assert not any(map(bool, diffs)), diffs


class TestOptimizerResharding:
    def setup_method(self, method):
        pass

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    @pytest.mark.parametrize(
        ('use_dist_opt', 'bf16', 'fully_parallel'),
        (
            (False, True, False),  # regular BF16
            (True, True, False),  # DistOpt BF16
            (True, True, True),  # DistOpt BF16
            (False, False, False),  # FP32
        ),
    )
    @pytest.mark.parametrize(
        ('src_tp_pp', 'dest_tp_pp'),
        [((2, 4), (2, 4)), ((2, 4), (2, 2)), ((2, 4), (4, 2)), ((8, 1), (1, 2))],
    )
    @pytest.mark.parametrize(
        "initialize_fn", [initialize_gpt_model, initialize_1d_flatten_tensor_model]
    )
    def test_optimizer_resharding(
        self,
        tmp_path_dist_ckpt,
        src_tp_pp,
        dest_tp_pp,
        use_dist_opt,
        bf16,
        initialize_fn,
        fully_parallel,
    ):
        Utils.initialize_model_parallel(*src_tp_pp)
        with TempNamedDir(
            tmp_path_dist_ckpt / 'test_fp32_optimizer_state_dict_A', sync=True
        ) as ckpt_dir_A:
            with TempNamedDir(
                tmp_path_dist_ckpt / 'test_fp32_optimizer_state_dict_B', sync=True
            ) as ckpt_dir_B:
                model_A, optimizer_A = setup_model_and_optimizer(
                    seed=2,
                    tp=src_tp_pp[0],
                    pp=src_tp_pp[1],
                    bf16=bf16,
                    dist_opt=use_dist_opt,
                    initialize_fn=initialize_fn,
                )

                metadata = {'distrib_optim_sharding_type': 'fully_reshardable'}

                save(
                    optimizer_A.sharded_state_dict(
                        model_A[0].sharded_state_dict(), metadata=metadata
                    ),
                    ckpt_dir_A,
                )
                Utils.destroy_model_parallel()

                # Load checkpoint A with different TP/PP and save as checkpoint B
                Utils.initialize_model_parallel(*dest_tp_pp)
                model_B, optimizer_B = setup_model_and_optimizer(
                    seed=3,
                    tp=dest_tp_pp[0],
                    pp=dest_tp_pp[1],
                    bf16=bf16,
                    dist_opt=use_dist_opt,
                    initialize_fn=initialize_fn,
                )
                load_sharded_state_dict = optimizer_B.sharded_state_dict(
                    model_B[0].sharded_state_dict(), metadata=metadata, is_loading=True
                )
                state_dict = load(load_sharded_state_dict, ckpt_dir_A)

                optimizer_B.load_state_dict(state_dict)
                save(
                    optimizer_B.sharded_state_dict(
                        model_B[0].sharded_state_dict(), metadata=metadata
                    ),
                    ckpt_dir_B,
                )
                Utils.destroy_model_parallel()

                # Test both checkpoints are equal
                Utils.initialize_model_parallel(1, 1)
                plain_state_dict_A = load_plain_tensors(ckpt_dir_A)
                plain_state_dict_B = load_plain_tensors(ckpt_dir_B)
                diffs = diff(plain_state_dict_A, plain_state_dict_B)
                assert not any(map(bool, diffs)), diffs

    @pytest.mark.parametrize('fully_parallel', (False, True))
    @pytest.mark.parametrize(('use_te', 'use_grouped_mlp'), ((False, False), (False, True)))
    @pytest.mark.parametrize('use_glu', [False, True])
    @pytest.mark.parametrize(
        ('src_tp_pp_exp', 'dest_tp_pp_exp'),
        [
            ((2, 2, 2), (2, 2, 2)),
            ((4, 1, 2), (1, 2, 2)),
            ((1, 1, 2), (1, 1, 4)),
            ((2, 1, 2), (1, 1, 8)),
        ],
    )
    def test_chained_optimizer_resharding(
        self,
        tmp_path_dist_ckpt,
        src_tp_pp_exp,
        dest_tp_pp_exp,
        use_te,
        use_grouped_mlp,
        use_glu,
        fully_parallel,
    ):
        src_tp, src_pp, src_exp = src_tp_pp_exp
        dest_tp, dest_pp, dest_exp = dest_tp_pp_exp
        with TempNamedDir(
            tmp_path_dist_ckpt / 'test_fp32_optimizer_state_dict_A', sync=True
        ) as ckpt_dir_A:
            with TempNamedDir(
                tmp_path_dist_ckpt / 'test_fp32_optimizer_state_dict_B', sync=True
            ) as ckpt_dir_B:
                Utils.initialize_model_parallel(src_tp, src_pp, expert_model_parallel_size=src_exp)
                model_A, optimizer_A = setup_moe_model_and_optimizer(
                    seed=2,
                    tp=src_tp,
                    pp=src_pp,
                    ep=src_exp,
                    bf16=True,
                    dist_opt=True,
                    use_te=use_te,
                    use_grouped_mlp=use_grouped_mlp,
                    use_glu=use_glu,
                )

                metadata = {'distrib_optim_sharding_type': 'fully_reshardable'}

                save(
                    optimizer_A.sharded_state_dict(
                        model_A[0].sharded_state_dict(), metadata=metadata
                    ),
                    ckpt_dir_A,
                )
                Utils.destroy_model_parallel()

                # Load checkpoint A with different TP/PP and save as checkpoint B
                Utils.initialize_model_parallel(
                    dest_tp, dest_pp, expert_model_parallel_size=dest_exp
                )
                model_B, optimizer_B = setup_moe_model_and_optimizer(
                    seed=3,
                    tp=dest_tp,
                    pp=dest_pp,
                    ep=dest_exp,
                    bf16=True,
                    dist_opt=True,
                    use_te=use_te,
                    use_grouped_mlp=use_grouped_mlp,
                    use_glu=use_glu,
                )
                load_sharded_state_dict = optimizer_B.sharded_state_dict(
                    model_B[0].sharded_state_dict(), metadata=metadata, is_loading=True
                )
                state_dict = load(load_sharded_state_dict, ckpt_dir_A)

                optimizer_B.load_state_dict(state_dict)
                save(
                    optimizer_B.sharded_state_dict(
                        model_B[0].sharded_state_dict(), metadata=metadata
                    ),
                    ckpt_dir_B,
                )
                Utils.destroy_model_parallel()

                # Test both checkpoints are equal
                Utils.initialize_model_parallel(1, 1)
                plain_state_dict_A = load_plain_tensors(ckpt_dir_A)
                plain_state_dict_B = load_plain_tensors(ckpt_dir_B)
                diffs = diff(plain_state_dict_A, plain_state_dict_B)
                assert not any(map(bool, diffs)), diffs
                Utils.destroy_model_parallel()


@pytest.mark.launch_on_gb200
class TestCheckpointParameterIdentity:
    @pytest.mark.parametrize("factory", [False, True])
    def test_optimizer_maps_original_parameter_and_keeps_moment_dtype(self, factory):
        param = torch.nn.Parameter(torch.ones(2, 4))
        payload = param.detach().to(torch.bfloat16)
        set_checkpoint_parameter_id(payload, param)
        entry = ShardedTensor.from_rank_offsets("weight", payload)
        if factory:
            entry = ShardedTensorFactory(
                "weight",
                payload,
                lambda key, data, replica_id, _: [
                    ShardedTensor.from_rank_offsets(key, data, replica_id=replica_id)
                ],
                lambda parts: parts[0],
            )
        other = torch.nn.Parameter(torch.ones_like(param))
        other_entry = ShardedTensor.from_rank_offsets("other", other)
        mapping = get_param_id_to_sharded_param_map(
            {"w": entry, "other": other_entry}, [other, param]
        )
        assert mapping == {0: other_entry, 1: entry}
        moment = torch.full_like(param, 123, dtype=torch.float32)
        optimizer_entry = make_sharded_optimizer_tensor(mapping[1], moment, "optimizer.exp_avg")
        if factory:
            optimizer_entry = optimizer_entry.build()[0]
        assert optimizer_entry.key == "optimizer.exp_avg.weight"
        assert optimizer_entry.data is moment
        assert get_checkpoint_parameter_id(optimizer_entry.data) == id(moment)
        assert optimizer_entry.dtype == torch.float32
        assert optimizer_entry.global_shape == param.shape

    @pytest.fixture
    def native_mxfp8_entry(self):
        import transformer_engine.pytorch as te
        from transformer_engine.common.recipe import MXFP8BlockScaling
        from transformer_engine.pytorch import fp8_autocast, fp8_model_init, is_mxfp8_available

        from megatron.core.fp8_utils import is_float8tensor
        from megatron.core.tensor_parallel.gtp_api import HAVE_GTP, attach_gtp_to_presharded_module
        from megatron.core.utils import make_tp_sharded_tensor_for_checkpoint

        available, reason = is_mxfp8_available(return_reason=True)
        if not HAVE_GTP or not available:
            pytest.skip(f"Native MXFP8 GTP unavailable: {reason}")
        Utils.initialize_model_parallel()
        try:
            gtp_group = torch.distributed.group.WORLD
            if gtp_group.size() < 2:
                pytest.skip("Requires at least two GTP ranks")
            tp_group = parallel_state.get_tensor_model_parallel_group()
            recipe = MXFP8BlockScaling()
            with fp8_model_init(enabled=True, recipe=recipe, preserve_high_precision_init_val=True):
                layer = te.Linear(128, 32, bias=False, params_dtype=torch.bfloat16, device="cuda")
            layer.gtp_remat_size = gtp_group.size()
            attach_gtp_to_presharded_module(layer, gtp_group, 0, replica_group=tp_group)
            with fp8_autocast(enabled=True, fp8_recipe=recipe):
                layer(torch.randn(32, 128, dtype=torch.bfloat16, device="cuda"))
            param = layer.weight
            entry = make_tp_sharded_tensor_for_checkpoint(
                param, "weight", tp_group=tp_group, dp_cp_group=tp_group
            )
            assert is_float8tensor(param)
            assert entry.data is not param and not is_float8tensor(entry.data)
            assert entry.data._gtp_dequant_src is param
            yield param, entry, tp_group, gtp_group
        finally:
            Utils.destroy_model_parallel()

    @pytest.mark.parametrize("layout", ["fully_reshardable", "fs_model_space"])
    def test_native_mxfp8_distributed_optimizer_mapping(self, native_mxfp8_entry, layout):
        param, entry, _, _ = native_mxfp8_entry
        if layout == "fs_model_space":
            # Flattened optimizer ranges require factory-backed model metadata.
            entry = apply_swiglu_sharded_factory(entry, ())
        del entry.data._gtp_dequant_src
        master = torch.zeros(param.numel(), device=entry.data.device, dtype=torch.float32)
        moment = torch.full_like(master, 123)
        param_range = SimpleNamespace(start=0, end=param.numel())
        ranges = [{torch.float32: [{"param_map": {param: {"param": param_range}}}]}]
        buffer = SimpleNamespace(buckets=[None], param_index_map={param: (0, param.numel(), 0)})
        optimizer = SimpleNamespace(
            gbuf_ranges=ranges,
            buffers=[buffer],
            distributed_optimizer_instance_id=0,
            get_parameter_state_dp_zero=lambda **kwargs: {0: {torch.float32: {"exp_avg": moment}}},
            _get_main_param_and_optimizer_states=lambda _: {"param": master, "exp_avg": moment},
        )
        method = getattr(DistributedOptimizer, f"sharded_param_state_{layout}")
        state = method(optimizer, {"w": entry}, metadata={})
        saved_moment = state[0]["exp_avg"]
        assert saved_moment.key == "optimizer.state.exp_avg.weight"
        assert saved_moment.data.dtype == torch.float32
        assert torch.equal(saved_moment.data.flatten(), moment)
        assert saved_moment.replica_id == entry.replica_id

    def test_native_mxfp8_checkpoint_roundtrip(self, native_mxfp8_entry, tmp_path_dist_ckpt):
        param, entry, _, _ = native_mxfp8_entry
        del entry.data._gtp_dequant_src
        assert get_param_id_to_sharded_param_map({"w": entry}, [param]) == {0: entry}
        moment = torch.full_like(entry.data, 123, dtype=torch.float32)
        optimizer_entry = make_sharded_optimizer_tensor(entry, moment, "optimizer.exp_avg")
        with TempNamedDir(tmp_path_dist_ckpt / "gtp_parameter_identity", sync=True) as path:
            save({"weight": entry, "moment": optimizer_entry}, path)
            loaded = load_plain_tensors(path)
        start = entry.global_offset[0]
        torch.testing.assert_close(
            loaded["weight"][start : start + param.shape[0]].cpu(), entry.data.cpu(), rtol=0, atol=0
        )
        assert loaded["optimizer.exp_avg.weight"].dtype == torch.float32
        assert torch.all(loaded["optimizer.exp_avg.weight"] == 123)
        assert not hasattr(loaded["weight"], "_checkpoint_parameter_id")

    def test_native_mxfp8_muon_checkpoint_mapping(self, native_mxfp8_entry):
        from megatron.core.optimizer import OptimizerConfig
        from megatron.core.optimizer.emerging_optimizers import (
            HAVE_EMERGING_OPTIMIZERS,
            TensorParallelMuon,
        )
        from megatron.core.optimizer.optimizer import Float16OptimizerWithFloat16Params
        from megatron.core.process_groups_config import ProcessGroupCollection

        if not HAVE_EMERGING_OPTIMIZERS:
            pytest.skip("Muon requires emerging_optimizers")
        param, entry, tp_group, gtp_group = native_mxfp8_entry
        del entry.data._gtp_dequant_src
        groups = ProcessGroupCollection(tp=tp_group, expt_tp=tp_group, gtp_remat=gtp_group)
        raw_optimizer = TensorParallelMuon([param], pg_collection=groups)
        optimizer = Float16OptimizerWithFloat16Params(
            raw_optimizer, OptimizerConfig(bf16=True), None, None
        )
        master = raw_optimizer.param_groups[0]["params"][0]
        momentum = torch.full_like(master, 123)
        raw_optimizer.state[master]["momentum_buffer"] = momentum
        # Generic matching must succeed before Muon's GTP-specific fallback.
        with patch(
            "megatron.core.tensor_parallel.gtp_api.is_gtp_param",
            side_effect=AssertionError("Unexpected GTP backfill"),
        ):
            state = optimizer.sharded_state_dict({"w": entry})
        saved_momentum = state["optimizer"]["state"][0]["momentum_buffer"]
        assert saved_momentum.data is momentum
        assert saved_momentum.dtype == torch.float32
        assert saved_momentum.key == "optimizer.state.momentum_buffer.weight"

    def test_checkpoint_parameter_registration_is_explicit_and_composable(self):
        param = torch.nn.Parameter(torch.ones(2, 4))
        payload = param.detach().to(torch.bfloat16)
        set_checkpoint_parameter_id(payload, param)
        converted = payload.float()
        set_checkpoint_parameter_id(converted, payload)
        assert get_checkpoint_parameter_id(converted) == id(param)
        # GDP uses a fresh view to keep its semantic factory out of optimizer matching.
        view = payload.view_as(payload)
        assert get_checkpoint_parameter_id(view) == id(view)
        assert get_checkpoint_parameter_id(param) == id(param)

    def test_checkpoint_parameter_registration_rejects_changed_shape(self):
        param = torch.nn.Parameter(torch.ones(2, 4))
        with pytest.raises(ValueError, match="same shape"):
            set_checkpoint_parameter_id(param.flatten(), param)
