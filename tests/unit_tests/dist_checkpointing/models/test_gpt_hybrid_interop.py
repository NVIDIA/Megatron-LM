# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Tests for loading GPT checkpoints into HybridModel runs.

Covers the load-time sharded state dict retargeting in
``megatron.core.dist_checkpointing.gpt_checkpoint_interop``:

* pure layer-map derivation and validation (no GPU state),
* pure key retargeting on synthetic sharded state dicts,
* end-to-end: save a GPTModel dist checkpoint under one (TP, PP, EP, ETP)
  layout, load it into a HybridModel under another layout, and verify
  attention/MLP weights round-trip bit-for-bit while layers without a GPT
  counterpart keep their fresh initialization.
"""

from functools import partial
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from megatron.core import parallel_state as ps
from megatron.core.dist_checkpointing import load, load_plain_tensors, load_tensors_metadata, save
from megatron.core.dist_checkpointing.dict_utils import diff
from megatron.core.dist_checkpointing.gpt_checkpoint_interop import (
    gpt_compatible_layer_maps,
    retarget_fsdp_state_dict_to_gpt_checkpoint,
    retarget_sharded_state_dict_to_gpt_checkpoint,
)
from megatron.core.dist_checkpointing.mapping import (
    LocalNonpersistentObject,
    ShardedObject,
    ShardedTensor,
    ShardedTensorFactory,
)
from megatron.core.dist_checkpointing.validation import StrictHandling
from megatron.core.models.gpt.gpt_layer_specs import (
    get_gpt_decoder_block_spec,
    get_gpt_layer_with_transformer_engine_spec,
)
from megatron.core.models.gpt.gpt_model import GPTModel
from megatron.core.models.hybrid.hybrid_layer_allocation import get_hybrid_total_layer_count
from megatron.core.models.hybrid.hybrid_layer_specs import hybrid_stack_spec
from megatron.core.models.hybrid.hybrid_model import HybridModel
from megatron.core.models.hybrid.layers.utils import create_layer_config
from megatron.core.models.multimodal.llava_model import LLaVAModel
from megatron.core.num_microbatches_calculator import (
    destroy_num_microbatches_calculator,
    init_num_microbatches_calculator,
)
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.training.arguments import parse_args
from megatron.training.checkpointing import (
    _maybe_setup_gpt_to_hybrid_load,
    load_checkpoint,
    save_checkpoint,
)
from megatron.training.global_vars import get_run_config
from megatron.training.models import GPTModelConfig, HybridModelConfig, LLaVAModelConfig
from tests.unit_tests.dist_checkpointing import TempNamedDir
from tests.unit_tests.dist_checkpointing.utils import (
    init_checkpointing_mock_args,
    setup_model_and_optimizer,
)
from tests.unit_tests.test_utilities import Utils, make_flops_test_layer, sync_checkpoint_config


class TestGPTCompatLayerMaps:
    @pytest.mark.parametrize("canonical", [{}, {"hybrid_layer_pattern": None}])
    def test_old_bridge_hybrid_config_uses_regular_load_path(self, canonical):
        runtime_model = object.__new__(HybridModel)
        checkpoint_model = {"hybrid_override_pattern": "M*-", **canonical}
        assert _maybe_setup_gpt_to_hybrid_load(
            mock.Mock(),
            SimpleNamespace(),
            [runtime_model],
            load_optim=True,
            saved_save_optim=True,
            checkpoint_model=checkpoint_model,
        ) == (None, False)

    def test_metadata_less_bridge_checkpoint_uses_regular_load_path(self):
        runtime_model = object.__new__(HybridModel)

        assert _maybe_setup_gpt_to_hybrid_load(
            mock.Mock(), SimpleNamespace(), [runtime_model], load_optim=True, saved_save_optim=True
        ) == (None, False)

    def test_pairs_positions_in_pattern_order(self):
        maps = gpt_compatible_layer_maps('M*-M*-')
        assert maps.attention_to_gpt == {1: 0, 4: 1}
        assert maps.mlp_to_gpt == {2: 0, 5: 1}
        assert maps.fresh_init == frozenset({0, 3})
        assert maps.num_gpt_layers == 2

    def test_pipeline_separators_are_ignored(self):
        assert gpt_compatible_layer_maps('M*-|M*-') == gpt_compatible_layer_maps('M*-M*-')

    def test_moe_positions_pair_like_dense_ones(self):
        maps = gpt_compatible_layer_maps('M*EM*E')
        assert maps.attention_to_gpt == {1: 0, 4: 1}
        assert maps.mlp_to_gpt == {2: 0, 5: 1}
        assert maps.num_gpt_layers == 2

    def test_attention_only_positions_can_precede_all_mlps(self):
        # Pairing is positional per type, not adjacency-based.
        maps = gpt_compatible_layer_maps('**--')
        assert maps.attention_to_gpt == {0: 0, 1: 1}
        assert maps.mlp_to_gpt == {2: 0, 3: 1}
        assert maps.fresh_init == frozenset()

    @pytest.mark.parametrize(
        ('bracketed', 'flat'),
        [('[M*-][M*-]', 'M*-M*-'), ('M[*-]|*[-*]-', 'M*-|*-*-'), ('[M][*E]|[M*E]', 'M*E|M*E')],
    )
    def test_bracketed_groups_pair_like_the_flat_pattern(self, bracketed, flat):
        # Brackets only select EP-overlap schedule entries. The layers stay flat
        # under decoder.layers, so the GPT pairing must not change.
        assert gpt_compatible_layer_maps(bracketed) == gpt_compatible_layer_maps(flat)

    def test_bracketed_group_indices_are_global_layer_indices(self):
        maps = gpt_compatible_layer_maps('M[*-]|*[-*]-')
        assert maps.attention_to_gpt == {1: 0, 3: 1, 5: 2}
        assert maps.mlp_to_gpt == {2: 0, 4: 1, 6: 2}
        assert maps.fresh_init == frozenset({0})
        assert maps.num_gpt_layers == 3

    def test_rejects_malformed_groups(self):
        with pytest.raises(ValueError, match='matching'):
            gpt_compatible_layer_maps('[M*-M*-')

    def test_rejects_empty_pattern(self):
        with pytest.raises(ValueError, match='empty'):
            gpt_compatible_layer_maps(None)

    def test_rejects_mtp_pattern(self):
        with pytest.raises(ValueError, match='MTP'):
            gpt_compatible_layer_maps('M*-M*-/MM/MM')

    def test_rejects_untranslatable_layer_types(self):
        with pytest.raises(ValueError, match='cannot be translated'):
            gpt_compatible_layer_maps('M*-G*-')
        # 'D' cannot be combined with '*' at all, so use a pattern the
        # production parser accepts and let the interop validation reject it.
        with pytest.raises(ValueError, match='cannot be translated'):
            gpt_compatible_layer_maps('MD-')

    def test_rejects_mixed_dense_and_moe(self):
        with pytest.raises(ValueError, match="one of '-' or 'E'"):
            gpt_compatible_layer_maps('M*-M*E')

    def test_rejects_unbalanced_attention_and_mlp(self):
        with pytest.raises(ValueError, match='equal, nonzero'):
            gpt_compatible_layer_maps('M**-')
        with pytest.raises(ValueError, match='equal, nonzero'):
            gpt_compatible_layer_maps('MMMM')


def _sharded_tensor(key):
    return ShardedTensor.from_rank_offsets(key, torch.ones(4))


class TestRetargetShardedStateDict:
    @pytest.mark.parametrize('indexed', [False, True], ids=['homogeneous', 'indexed'])
    @pytest.mark.parametrize('pattern', ['M*-*-*-', 'M[*-]*[-*]-'])
    def test_layer_entries_retarget_to_either_gpt_layer_format(self, pattern, indexed):
        # A bracketed pattern keeps the keys of the pattern without brackets,
        # so both patterns retarget the same way.
        maps = gpt_compatible_layer_maps(pattern)
        # Homogeneous GPT checkpoints have no layer index in their layer keys.
        checkpoint_keys = [
            (
                'decoder.layers.0.self_attention.linear_qkv.weight'
                if indexed
                else 'decoder.layers.self_attention.linear_qkv.weight'
            ),
            'embedding.word_embeddings.weight',
        ]
        cases = {
            'decoder.layers.1.self_attention.linear_qkv.weight': 0,
            'decoder.layers.2.mlp.linear_fc1.weight': 0,
            'decoder.layers.3.self_attention.linear_proj.weight': 1,
            'decoder.layers.4.pre_mlp_layernorm.weight': 1,
            'decoder.layers.5.input_layernorm.weight': 2,
            'decoder.layers.6.mlp.linear_fc2.weight': 2,
        }
        sharded_sd = {key: _sharded_tensor(key) for key in cases}
        sharded_sd['decoder.final_norm.weight'] = _sharded_tensor('decoder.final_norm.weight')

        retarget_sharded_state_dict_to_gpt_checkpoint(sharded_sd, maps, checkpoint_keys)

        # Local state dict keys stay intact; only the storage metadata changes.
        assert set(sharded_sd) == set(cases) | {'decoder.final_norm.weight'}
        for source_key, gpt_idx in cases.items():
            suffix = source_key.split('.', 3)[3]
            entry = sharded_sd[source_key]
            if indexed:
                assert entry.key == f'decoder.layers.{gpt_idx}.{suffix}'
                assert entry.prepend_axis_num == 0
                assert entry.global_shape == (4,)
                assert entry.global_offset == (0,)
            else:
                assert entry.key == f'decoder.layers.{suffix}'
                assert entry.prepend_axis_num == 1
                assert entry.global_shape == (3, 4)
                assert entry.global_offset == (gpt_idx, 0)
        assert sharded_sd['decoder.final_norm.weight'].key == 'decoder.final_layernorm.weight'

    def test_indexed_factories_extra_state_and_fresh_optimizer_state(self):
        # '[M*E][M*E]' stores its layers as 'M*EM*E' does: layer 3 is the
        # second Mamba layer and layer 5 the second MoE layer (GPT layer 1).
        maps = gpt_compatible_layer_maps('[M*E][M*E]')
        checkpoint_keys = [
            'decoder.layers.0.mlp.router.weight',
            'optimizer.state.exp_avg.decoder.layers.0.mlp.router.weight',
        ]

        def build_fn(key, data, replica_id, flattened_range):
            return {'chunk': ShardedTensor.from_rank_offsets(key, data, replica_id=replica_id)}

        factory = ShardedTensorFactory(
            'optimizer.state.exp_avg.decoder.layers.5.mlp.experts.linear_fc1.weight',
            torch.ones(4),
            build_fn,
            lambda sd: sd['chunk'],
        )
        # An expert extra state keeps its expert axis and gets no layer axis.
        extra_state = ShardedObject(
            'decoder.layers.5.mlp.experts.linear_fc1._extra_state', None, (3,), (1,)
        )
        fresh_tensor = torch.ones(4)
        sharded_sd = {
            'factory': factory,
            'extra_state': extra_state,
            'fresh': ShardedTensor.from_rank_offsets(
                'optimizer.state.exp_avg.decoder.layers.3.mixer.in_proj.weight', fresh_tensor
            ),
            'fresh_norm': _sharded_tensor('decoder.layers.3.norm.weight'),
        }

        retarget_sharded_state_dict_to_gpt_checkpoint(sharded_sd, maps, checkpoint_keys)

        assert isinstance(sharded_sd['fresh'], LocalNonpersistentObject)
        assert sharded_sd['fresh'].unwrap() is fresh_tensor
        assert isinstance(sharded_sd['fresh_norm'], LocalNonpersistentObject)
        built = factory.build()['chunk']
        assert built.key == 'optimizer.state.exp_avg.decoder.layers.1.mlp.experts.linear_fc1.weight'
        assert built.prepend_axis_num == 0
        assert built.global_offset == (0,)
        assert extra_state.key == 'decoder.layers.1.mlp.experts.linear_fc1._extra_state'
        assert extra_state.global_shape == (3,)
        assert extra_state.global_offset == (1,)

    def test_layer_format_is_detected_per_key_prefix(self):
        # A multimodal checkpoint can store a homogeneous language model next to
        # an indexed vision encoder. Each entry follows the format of its own
        # key prefix, and optimizer state follows the optimizer keys.
        maps = gpt_compatible_layer_maps('*-')
        checkpoint_keys = [
            'vision_model.decoder.layers.0.self_attention.linear_qkv.weight',
            'language_model.decoder.layers.self_attention.linear_qkv.weight',
            'optimizer.state.exp_avg.language_model.decoder.layers.0.mlp.linear_fc1.weight',
        ]
        sharded_sd = {
            'lm': _sharded_tensor(
                'language_model.decoder.layers.0.self_attention.linear_qkv.weight'
            ),
            'lm_exp_avg': _sharded_tensor(
                'optimizer.state.exp_avg.language_model.decoder.layers.1.mlp.linear_fc1.weight'
            ),
        }

        retarget_sharded_state_dict_to_gpt_checkpoint(sharded_sd, maps, checkpoint_keys)

        assert (
            sharded_sd['lm'].key == 'language_model.decoder.layers.self_attention.linear_qkv.weight'
        )
        assert sharded_sd['lm'].global_offset == (0, 0)
        assert sharded_sd['lm_exp_avg'].key == (
            'optimizer.state.exp_avg.language_model.decoder.layers.0.mlp.linear_fc1.weight'
        )
        assert sharded_sd['lm_exp_avg'].prepend_axis_num == 0

    def test_keys_point_at_gpt_layout_and_fresh_layers_stay_local(self):
        # GPT checkpoints use the homogeneous layer format: numberless keys
        # with the layer index as the leading sharding axis.
        maps = gpt_compatible_layer_maps('M*-')
        mixer_weight = torch.full((4,), 7.0)
        sharded_sd = {
            'attn': _sharded_tensor('decoder.layers.1.self_attention.linear_qkv.weight'),
            'mlp': _sharded_tensor('decoder.layers.2.mlp.linear_fc1.layer_norm_weight'),
            'mixer': ShardedTensor.from_rank_offsets(
                'decoder.layers.0.mixer.in_proj.weight', mixer_weight
            ),
            'final_norm': _sharded_tensor('decoder.final_norm.weight'),
            'embedding': _sharded_tensor('embedding.word_embeddings.weight'),
            'output_extra_state': ShardedObject('output_layer._extra_state', None, (1,), (0,)),
            'nested': {
                'proj': _sharded_tensor('decoder.layers.1.self_attention.linear_proj.weight')
            },
        }

        retarget_sharded_state_dict_to_gpt_checkpoint(sharded_sd, maps)

        attn = sharded_sd['attn']
        assert attn.key == 'decoder.layers.self_attention.linear_qkv.weight'
        assert attn.prepend_axis_num == 1
        assert attn.global_shape == (1, 4)
        assert attn.global_offset == (0, 0)
        assert attn.axis_fragmentations == (1, 1)
        assert sharded_sd['mlp'].key == 'decoder.layers.mlp.linear_fc1.layer_norm_weight'
        assert sharded_sd['mlp'].global_offset == (0, 0)
        assert (
            sharded_sd['nested']['proj'].key == 'decoder.layers.self_attention.linear_proj.weight'
        )
        assert sharded_sd['final_norm'].key == 'decoder.final_layernorm.weight'
        assert sharded_sd['final_norm'].prepend_axis_num == 0
        assert sharded_sd['embedding'].key == 'embedding.word_embeddings.weight'
        assert isinstance(sharded_sd['output_extra_state'], LocalNonpersistentObject)
        assert sharded_sd['output_extra_state'].unwrap() is None
        assert isinstance(sharded_sd['mixer'], LocalNonpersistentObject)
        assert sharded_sd['mixer'].unwrap() is mixer_weight

    def test_extra_state_and_factory_entries_follow_the_layer_axis(self):
        maps = gpt_compatible_layer_maps('M*-M*-')  # 2 GPT layers
        extra_state = ShardedObject(
            'decoder.layers.5.mlp.linear_fc2._extra_state', None, (1,), (0,)
        )

        def build_fn(key, data, replica_id, flattened_range):
            return {
                'chunk': ShardedTensor.from_rank_offsets(
                    f'{key}_chunk', data, replica_id=replica_id
                )
            }

        factory = ShardedTensorFactory(
            'decoder.layers.2.mlp.linear_fc1.weight',
            torch.ones(4),
            build_fn,
            lambda sd: sd['chunk'],
        )
        sharded_sd = {'extra_state': extra_state, 'factory': factory}

        retarget_sharded_state_dict_to_gpt_checkpoint(sharded_sd, maps)

        # Hybrid layer 5 is the 2nd MLP position -> GPT layer 1.
        assert extra_state.key == 'decoder.layers.mlp.linear_fc2._extra_state'
        assert extra_state.global_shape == (2,)
        assert extra_state.global_offset == (1,)
        # Hybrid layer 2 is the 1st MLP position -> GPT layer 0; sub-tensors
        # built by the factory inherit the layer axis.
        assert factory.key == 'decoder.layers.mlp.linear_fc1.weight'
        built = factory.build()
        assert built['chunk'].key == 'decoder.layers.mlp.linear_fc1.weight_chunk'
        assert built['chunk'].prepend_axis_num == 1
        assert built['chunk'].global_shape == (2, 4)
        assert built['chunk'].global_offset == (0, 0)

    def test_layer_outside_pattern_raises(self):
        maps = gpt_compatible_layer_maps('M*-')
        sharded_sd = {'bad': _sharded_tensor('decoder.layers.7.self_attention.linear_qkv.weight')}
        with pytest.raises(ValueError, match='not part of the hybrid layer pattern'):
            retarget_sharded_state_dict_to_gpt_checkpoint(sharded_sd, maps)

    def test_optimizer_state_entries_retarget_like_the_model(self):
        # The distributed optimizer's model-space sharded state dict embeds the
        # model key under ``optimizer.state.<state>.<model_key>`` and mirrors the
        # model param's sharding, so the same retargeting must point the moments
        # and fp32 master params at the GPT checkpoint and keep fresh-layer
        # optimizer state local.
        maps = gpt_compatible_layer_maps('M*-')
        fresh_exp_avg = torch.full((4,), 3.0)
        optim_sd = {
            'param_state': {
                # attention position (hybrid layer 1 -> GPT layer 0)
                0: {
                    'exp_avg': _sharded_tensor(
                        'optimizer.state.exp_avg.decoder.layers.1.self_attention.linear_qkv.weight'
                    ),
                    'fp32_param': _sharded_tensor(
                        'optimizer.state.fp32_param.decoder.layers.1.self_attention.linear_qkv.weight'
                    ),
                },
                # MLP position (hybrid layer 2 -> GPT layer 0)
                1: {
                    'exp_avg_sq': _sharded_tensor(
                        'optimizer.state.exp_avg_sq.decoder.layers.2.mlp.linear_fc1.weight'
                    )
                },
                # fresh Mamba position (hybrid layer 0) -> stays local
                2: {
                    'exp_avg': ShardedTensor.from_rank_offsets(
                        'optimizer.state.exp_avg.decoder.layers.0.mixer.in_proj.weight',
                        fresh_exp_avg,
                    )
                },
            },
            'param_state_sharding_type': 'fully_sharded_model_space',
        }

        retarget_sharded_state_dict_to_gpt_checkpoint(optim_sd, maps)

        attn = optim_sd['param_state'][0]['exp_avg']
        assert attn.key == 'optimizer.state.exp_avg.decoder.layers.self_attention.linear_qkv.weight'
        assert attn.prepend_axis_num == 1
        assert attn.global_shape == (1, 4)
        assert attn.global_offset == (0, 0)
        master = optim_sd['param_state'][0]['fp32_param']
        assert (
            master.key
            == 'optimizer.state.fp32_param.decoder.layers.self_attention.linear_qkv.weight'
        )
        assert optim_sd['param_state'][1]['exp_avg_sq'].key == (
            'optimizer.state.exp_avg_sq.decoder.layers.mlp.linear_fc1.weight'
        )
        fresh = optim_sd['param_state'][2]['exp_avg']
        assert isinstance(fresh, LocalNonpersistentObject)
        assert fresh.unwrap() is fresh_exp_avg
        # Non-sharded bookkeeping is passed through untouched.
        assert optim_sd['param_state_sharding_type'] == 'fully_sharded_model_space'

    def test_fsdp_model_and_optimizer_keys_retarget_recursively(self):
        maps = gpt_compatible_layer_maps('M*-')
        attn = torch.ones(2)
        mlp_moment = torch.ones(2)
        fresh = torch.ones(2)
        state_dict = {
            'model': {
                'decoder.layers.1.self_attention.linear_qkv.weight': attn,
                'decoder.layers.0.mixer.in_proj.weight': fresh,
                'decoder.final_norm.weight': torch.ones(2),
                'output_layer._extra_state': None,
            },
            'optimizer': {
                'state': {
                    'decoder.layers.2.mlp.linear_fc1.weight': {'exp_avg': mlp_moment},
                    'decoder.layers.0.mixer.in_proj.weight': {'exp_avg': fresh},
                },
                'param_to_group_meta': {
                    'decoder.layers.2.mlp.linear_fc1.weight': {'lr_mult': 1.0},
                    'decoder.layers.0.mixer.in_proj.weight': {'lr_mult': 1.0},
                },
            },
        }

        translated = retarget_fsdp_state_dict_to_gpt_checkpoint(state_dict, maps)

        assert set(translated['model']) == {
            'decoder.layers.0.self_attention.linear_qkv.weight',
            'decoder.final_layernorm.weight',
        }
        assert translated['model']['decoder.layers.0.self_attention.linear_qkv.weight'] is attn
        assert set(translated['optimizer']['state']) == {'decoder.layers.0.mlp.linear_fc1.weight'}
        assert (
            translated['optimizer']['state']['decoder.layers.0.mlp.linear_fc1.weight']['exp_avg']
            is mlp_moment
        )
        assert set(translated['optimizer']['param_to_group_meta']) == {
            'decoder.layers.0.mlp.linear_fc1.weight'
        }

        wrapped = {'module.module.module.decoder.layers.1.self_attention.linear_qkv.weight': attn}
        translated = retarget_fsdp_state_dict_to_gpt_checkpoint(
            wrapped,
            maps,
            ('optimizer.state.module.module.decoder.layers.0.' 'self_attention.linear_qkv.weight',),
            checkpoint_prefix='optimizer.state',
        )
        assert set(translated) == {
            'module.module.decoder.layers.0.self_attention.linear_qkv.weight'
        }


def _base_config_kwargs(parallel, moe, glu):
    tp, pp, ep, etp = parallel
    config_kwargs = dict(
        num_attention_heads=8,
        # for Mamba: expand=2, headdim=64 -> nheads=8 (divisible by ngroups=8)
        hidden_size=256,
        use_cpu_initialization=True,
        pipeline_dtype=torch.bfloat16,
        tensor_model_parallel_size=tp,
        pipeline_model_parallel_size=pp,
        sequence_parallel=(tp > 1 and ep > 1),
        # gated MLPs exercise the swiglu ShardedTensorFactory path
        gated_linear_unit=glu,
        add_bias_linear=not glu,
    )
    if moe:
        config_kwargs.update(
            num_moe_experts=8,
            moe_token_dispatcher_type="alltoall",
            moe_grouped_gemm=True,  # the hybrid moe spec is built with grouped GEMM experts
            add_bias_linear=False,
            moe_router_topk=2,
            expert_model_parallel_size=ep,
            expert_tensor_parallel_size=etp,
        )
    return config_kwargs


def initialize_gpt_model(seed, num_gpt_layers, parallel, moe, glu=False):
    torch.manual_seed(seed)
    model_parallel_cuda_manual_seed(seed)

    config = TransformerConfig(num_layers=num_gpt_layers, **_base_config_kwargs(parallel, moe, glu))
    if moe:
        layer_spec = get_gpt_decoder_block_spec(config, use_transformer_engine=True)
    else:
        layer_spec = get_gpt_layer_with_transformer_engine_spec()
    model = GPTModel(
        config=config,
        transformer_layer_spec=layer_spec,
        vocab_size=128,
        max_sequence_length=4,
        pre_process=ps.is_pipeline_first_stage(),
        post_process=ps.is_pipeline_last_stage(),
        position_embedding_type='rope',
        share_embeddings_and_output_weights=True,
        pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
    )
    with torch.no_grad():
        for param in model.parameters():
            param.random_()
    return model


def initialize_hybrid_model(seed, pattern, parallel, moe, glu=False):
    torch.manual_seed(seed)
    model_parallel_cuda_manual_seed(seed)

    num_layers = get_hybrid_total_layer_count(pattern)
    config = TransformerConfig(num_layers=num_layers, **_base_config_kwargs(parallel, moe, glu))
    return HybridModel(
        config=config,
        hybrid_stack_spec=hybrid_stack_spec,
        vocab_size=128,
        max_sequence_length=4,
        hybrid_layer_pattern=pattern,
        pre_process=ps.is_pipeline_first_stage(),
        post_process=ps.is_pipeline_last_stage(),
        position_embedding_type='rope',
        share_embeddings_and_output_weights=True,
        pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
    )


def _snapshot_fresh_layers(hybrid_model, layer_maps):
    """Clone all tensors of layers that must keep their fresh initialization."""
    snapshot = {}
    for layer in hybrid_model.decoder.layers:
        global_idx = layer.layer_number - 1
        if global_idx in layer_maps.fresh_init:
            snapshot[global_idx] = {
                name: tensor.detach().clone()
                for name, tensor in layer.state_dict().items()
                if isinstance(tensor, torch.Tensor)
            }
    return snapshot


def _assert_fresh_layers_untouched(hybrid_model, layer_maps, snapshot):
    for layer in hybrid_model.decoder.layers:
        global_idx = layer.layer_number - 1
        if global_idx not in layer_maps.fresh_init:
            continue
        for name, tensor in layer.state_dict().items():
            if not isinstance(tensor, torch.Tensor):
                continue
            assert torch.equal(
                tensor, snapshot[global_idx][name]
            ), f'fresh layer {global_idx} tensor {name} was overwritten by the GPT load'


def _drop_extra_state(plain_state_dict):
    return {k: v for k, v in plain_state_dict.items() if '_extra_state' not in k}


class TestGPTToHybridLoad:
    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    @pytest.mark.internal
    @pytest.mark.parametrize('config_list', [False, True], ids=['pattern', 'config-list'])
    def test_resume_with_dedicated_encoder_stage(
        self, tmp_path_dist_ckpt, run_config, monkeypatch, config_list
    ):
        Utils.initialize_model_parallel(1, 2)
        config = TransformerConfig(
            num_layers=2,
            hidden_size=8,
            num_attention_heads=2,
            pipeline_model_parallel_size=2,
            pipeline_dtype=torch.float32,
        )
        if config_list:
            run_config.model = HybridModelConfig(
                transformer=config,
                hybrid_layer_config_list=[create_layer_config(config, symbol) for symbol in '*-'],
            )
        else:
            run_config.model = LLaVAModelConfig(
                transformer=config, seq_length=4, hybrid_layer_pattern='*-'
            )
        encoder_only = ps.is_pipeline_first_stage()
        projection = torch.nn.Linear(8, 8, bias=False, device='cuda')
        # Keep one parameter per rank under its native multimodal checkpoint key.
        decoder = (
            None
            if encoder_only
            else make_flops_test_layer(
                HybridModel,
                config,
                output_layer=projection,
                post_process=True,
                share_embeddings_and_output_weights=False,
            )
        )
        chunk = make_flops_test_layer(
            LLaVAModel,
            config,
            add_encoder=encoder_only,
            add_decoder=not encoder_only,
            language_model=decoder,
            vision_model=projection if encoder_only else None,
            _allow_llm_only_checkpoint=False,
        )
        monkeypatch.setattr('megatron.training.checkpointing.get_args', lambda: None)
        run_config.checkpoint.save_tokenizer_assets = False
        run_config.checkpoint.save_rng = False
        with (
            TempNamedDir(tmp_path_dist_ckpt / 'hybrid_encoder_resume') as ckpt_dir,
            torch.no_grad(),
        ):
            weight = 1 if encoder_only else 2
            projection.weight.fill_(weight)
            save_checkpoint(3, [chunk], None, None, 0, save=str(ckpt_dir), ckpt_format='torch_dist')
            projection.weight.zero_()
            iteration, _ = load_checkpoint(
                [chunk], None, None, load_dir=str(ckpt_dir), ckpt_format='torch_dist'
            )
            assert iteration == 3
            assert torch.all(projection.weight == weight)

    @pytest.mark.internal
    @pytest.mark.parametrize(
        ('src_parallel', 'dest_parallel', 'pattern', 'moe', 'glu'),
        [
            # (tp, pp, ep, etp) of the GPT save -> of the hybrid load.
            # Dense: TP/PP resharding.
            ((1, 1, 1, 1), (1, 1, 1, 1), 'M*-M*-M*-M*-', False, False),
            ((2, 1, 1, 1), (1, 2, 1, 1), 'M*-M*-M*-M*-', False, False),
            ((1, 2, 1, 1), (2, 1, 1, 1), 'M*-M*-M*-M*-', False, False),
            ((2, 2, 1, 1), (4, 1, 1, 1), 'M*-M*-M*-M*-', False, False),
            ((4, 1, 1, 1), (2, 4, 1, 1), 'M*-M*-M*-M*-', False, False),
            # Gated MLP exercises the swiglu factory path.
            ((2, 1, 1, 1), (1, 2, 1, 1), 'M*-M*-M*-M*-', False, True),
            # Pipeline stage boundaries given explicitly with '|'.
            ((1, 2, 1, 1), (1, 2, 1, 1), 'M*-M*-|M*-M*-', False, False),
            # MoE: EP/ETP resharding (ETP defaults to TP when 1).
            ((1, 1, 1, 1), (1, 1, 4, 1), 'M*EM*E', True, False),
            ((1, 1, 4, 1), (2, 1, 1, 2), 'M*EM*E', True, False),
            ((2, 1, 2, 2), (1, 1, 8, 1), 'M*EM*E', True, False),
            ((1, 1, 2, 1), (4, 1, 2, 4), 'M*EM*E', True, False),
            # MoE with PP as well.
            ((2, 1, 2, 2), (1, 2, 2, 1), 'M*EM*EM*EM*E', True, False),
            # Bracketed groups load like the pattern without brackets.
            ((2, 1, 1, 1), (1, 2, 1, 1), '[M*-][M*-]|[M*-][M*-]', False, True),
            ((1, 1, 4, 1), (2, 1, 1, 2), '[M*E][M*E]', True, False),
        ],
    )
    def test_gpt_checkpoint_loads_into_hybrid_across_parallel_layouts(
        self, tmp_path_dist_ckpt, src_parallel, dest_parallel, pattern, moe, glu
    ):
        self._check_gpt_to_hybrid_roundtrip(
            tmp_path_dist_ckpt, src_parallel, dest_parallel, pattern, moe, glu
        )

    @pytest.mark.internal
    @pytest.mark.parametrize(
        ('src_parallel', 'dest_parallel', 'pattern', 'moe', 'glu'),
        [
            ((2, 1, 1, 1), (1, 2, 1, 1), 'M*-M*-M*-M*-', False, True),
            ((1, 2, 1, 1), (2, 2, 1, 1), '[M*-][M*-]|[M*-][M*-]', False, False),
            ((1, 1, 4, 1), (2, 1, 1, 2), '[M*E][M*E]', True, False),
        ],
    )
    def test_indexed_gpt_checkpoint_loads_into_hybrid(
        self, tmp_path_dist_ckpt, src_parallel, dest_parallel, pattern, moe, glu
    ):
        # TransformerBlock saves indexed layer keys (decoder.layers.<i>.) with
        # non_homogeneous_layers=True and in several other configurations.
        self._check_gpt_to_hybrid_roundtrip(
            tmp_path_dist_ckpt,
            src_parallel,
            dest_parallel,
            pattern,
            moe,
            glu,
            non_homogeneous_layers=True,
        )

    def _check_gpt_to_hybrid_roundtrip(
        self,
        tmp_path_dist_ckpt,
        src_parallel,
        dest_parallel,
        pattern,
        moe,
        glu,
        non_homogeneous_layers=False,
    ):
        layer_maps = gpt_compatible_layer_maps(pattern)
        src_tp, src_pp, src_ep, src_etp = src_parallel
        dest_tp, dest_pp, dest_ep, dest_etp = dest_parallel

        Utils.initialize_model_parallel(
            src_tp, src_pp, expert_model_parallel_size=src_ep, expert_tensor_parallel_size=src_etp
        )
        with (
            TempNamedDir(tmp_path_dist_ckpt / 'gpt_hybrid_interop_gpt_src') as ckpt_dir_gpt,
            TempNamedDir(tmp_path_dist_ckpt / 'gpt_hybrid_interop_roundtrip') as ckpt_dir_back,
        ):
            # Save a GPT checkpoint under the source parallel layout.
            gpt_model = initialize_gpt_model(1, layer_maps.num_gpt_layers, src_parallel, moe, glu)
            save(
                gpt_model.sharded_state_dict(
                    metadata={'non_homogeneous_layers': non_homogeneous_layers}
                ),
                ckpt_dir_gpt,
            )
            checkpoint_keys = load_tensors_metadata(ckpt_dir_gpt).keys()
            Utils.destroy_model_parallel()

            # Load it into a hybrid model under the destination layout by
            # retargeting the hybrid sharded state dict, exactly as
            # load_checkpoint does for GPT checkpoints.
            Utils.initialize_model_parallel(
                dest_tp,
                dest_pp,
                expert_model_parallel_size=dest_ep,
                expert_tensor_parallel_size=dest_etp,
            )
            hybrid_model = initialize_hybrid_model(2, pattern, dest_parallel, moe, glu)
            fresh_snapshot = _snapshot_fresh_layers(hybrid_model, layer_maps)

            sharded_sd = hybrid_model.sharded_state_dict()
            retarget_sharded_state_dict_to_gpt_checkpoint(sharded_sd, layer_maps, checkpoint_keys)
            state_dict, missing_keys, unexpected_keys = load(
                sharded_sd, ckpt_dir_gpt, strict=StrictHandling.RETURN_ALL
            )
            # Any mismatch beyond TE extra states means the retargeting missed keys.
            assert all('_extra_state' in k for k in missing_keys), missing_keys
            assert all('_extra_state' in k for k in unexpected_keys), unexpected_keys
            hybrid_model.load_state_dict(state_dict)

            _assert_fresh_layers_untouched(hybrid_model, layer_maps, fresh_snapshot)

            # Save the hybrid model back under GPT keys (fresh layers stay
            # local and are skipped) and compare both checkpoints tensorwise.
            sharded_sd_back = hybrid_model.sharded_state_dict()
            retarget_sharded_state_dict_to_gpt_checkpoint(
                sharded_sd_back, layer_maps, checkpoint_keys
            )
            save(sharded_sd_back, ckpt_dir_back)
            Utils.destroy_model_parallel()

            Utils.initialize_model_parallel(1, 1)
            plain_gpt = _drop_extra_state(load_plain_tensors(ckpt_dir_gpt))
            plain_back = _drop_extra_state(load_plain_tensors(ckpt_dir_back))
            only_gpt, only_back, mismatch = diff(plain_gpt, plain_back)
            assert not only_back, f'roundtrip produced keys missing from the GPT ckpt: {only_back}'
            assert not only_gpt, f'GPT ckpt keys not covered by the hybrid load: {only_gpt}'
            assert not mismatch, f'weights changed by the GPT->hybrid->GPT roundtrip: {mismatch}'


# ---------------------------------------------------------------------------
# End-to-end optimizer loading through save_checkpoint / load_checkpoint.
# ---------------------------------------------------------------------------

_OPT_HIDDEN = 256
_OPT_HEADS = 8


def _opt_provider_config(num_layers, moe=False, **config_kwargs):
    # get_model passes these through; they are not TransformerConfig fields.
    for extra in ('pg_collection', 'config', 'vp_stage'):
        config_kwargs.pop(extra, None)
    config_kwargs.update(
        num_layers=num_layers,
        hidden_size=_OPT_HIDDEN,
        num_attention_heads=_OPT_HEADS,
        use_cpu_initialization=True,
        add_bias_linear=not moe,
        gated_linear_unit=False,
    )
    if moe:
        config_kwargs.update(
            num_moe_experts=8,
            moe_token_dispatcher_type="alltoall",
            moe_grouped_gemm=True,
            moe_router_topk=2,
            sequence_parallel=(
                config_kwargs['tensor_model_parallel_size'] > 1
                and config_kwargs['expert_model_parallel_size'] > 1
            ),
        )
    return TransformerConfig(**config_kwargs)


def gpt_provider_for_opt(
    pre_process=True, post_process=True, *, seed=0, num_gpt_layers, moe=False, **kw
):
    torch.manual_seed(seed)
    model_parallel_cuda_manual_seed(seed)
    config = _opt_provider_config(num_gpt_layers, moe=moe, **kw)
    layer_spec = (
        get_gpt_decoder_block_spec(config, use_transformer_engine=True)
        if moe
        else get_gpt_layer_with_transformer_engine_spec()
    )
    return GPTModel(
        config=config,
        transformer_layer_spec=layer_spec,
        vocab_size=128,
        max_sequence_length=4,
        pre_process=pre_process,
        post_process=post_process,
        position_embedding_type='rope',
        share_embeddings_and_output_weights=True,
        pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
    )


def hybrid_provider_for_opt(
    pre_process=True, post_process=True, *, seed=0, pattern, moe=False, **kw
):
    torch.manual_seed(seed)
    model_parallel_cuda_manual_seed(seed)
    num_layers = get_hybrid_total_layer_count(pattern)
    return HybridModel(
        config=_opt_provider_config(num_layers, moe=moe, **kw),
        hybrid_stack_spec=hybrid_stack_spec,
        vocab_size=128,
        max_sequence_length=4,
        hybrid_layer_pattern=pattern,
        pre_process=pre_process,
        post_process=post_process,
        position_embedding_type='rope',
        share_embeddings_and_output_weights=True,
        pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
    )


def _inner_optimizers(optimizer):
    if hasattr(optimizer, 'chained_optimizers'):
        return [o for opt in optimizer.chained_optimizers for o in _inner_optimizers(opt)]
    inner = getattr(optimizer, 'optimizer', None)
    return [inner] if inner is not None else []


def _optimizer_moment_fingerprint(optimizer):
    """Sum of norms of every floating-point optimizer-state tensor (per rank)."""
    total = 0.0
    for inner in _inner_optimizers(optimizer):
        for state in inner.state.values():
            for value in state.values():
                if torch.is_tensor(value) and value.is_floating_point():
                    total += value.detach().double().norm().item()
    return total


def _seed_optimizer_moments(optimizer, seed):
    """Populate Adam moments even when DistOpt is nested in a chained optimizer."""
    torch.manual_seed(seed)
    for inner in _inner_optimizers(optimizer):
        for group in inner.param_groups:
            for param in group['params']:
                state = inner.state[param]
                state['exp_avg'] = torch.rand_like(param)
                state['exp_avg_sq'] = torch.rand_like(param)


def _set_checkpoint_parallel_args(args, parallel, moe):
    tp, pp, cp, ep, etp = parallel
    args.world_size = torch.distributed.get_world_size()
    args.data_parallel_size = ps.get_data_parallel_world_size()
    args.tensor_model_parallel_size = tp
    args.pipeline_model_parallel_size = pp
    args.context_parallel_size = cp
    args.expert_model_parallel_size = ep
    args.expert_tensor_parallel_size = etp
    args.num_experts = 8 if moe else None


def _model_parameter_snapshot(model):
    return {name: param.detach().clone() for name, param in model.named_parameters()}


def _unwrap_interop_model(model):
    """Reach GPTModel/HybridModel through Float16 and Megatron-FSDP wrappers."""
    while not hasattr(model, 'decoder') and hasattr(model, 'module'):
        model = model.module
    return model


def _configure_checkpoint_args(args, ckpt_dir, parallel, moe, use_megatron_fsdp, model):
    init_checkpointing_mock_args(args, ckpt_dir, fully_parallel=not use_megatron_fsdp)
    _set_checkpoint_parallel_args(args, parallel, moe)
    args.use_distributed_optimizer = True
    args.use_megatron_fsdp = use_megatron_fsdp
    args.data_parallel_sharding_strategy = 'optim_grads_params' if use_megatron_fsdp else 'no_shard'
    args.ckpt_format = 'fsdp_dtensor' if use_megatron_fsdp else 'torch_dist'
    args.dist_ckpt_optim_fully_reshardable = not use_megatron_fsdp
    args.hidden_size = _OPT_HIDDEN
    args.num_attention_heads = _OPT_HEADS
    # Checkpoint architecture and layout now come from the model config, not mock args.
    runtime_model = _unwrap_interop_model(model[0])
    config_type = HybridModelConfig if isinstance(runtime_model, HybridModel) else GPTModelConfig
    model_kwargs = dict(
        transformer=runtime_model.config,
        vocab_size=runtime_model.vocab_size,
        should_pad_vocab=False,
        seq_length=runtime_model.max_sequence_length,
        position_embedding_type=runtime_model.position_embedding_type,
        share_embeddings_and_output_weights=runtime_model.share_embeddings_and_output_weights,
    )
    if isinstance(runtime_model, HybridModel):
        model_kwargs['hybrid_layer_pattern'] = runtime_model.hybrid_layer_pattern
    get_run_config().model = config_type(**model_kwargs)


def _run_gpt_to_hybrid_optimizer_load(
    tmp_path_dist_ckpt,
    src_parallel,
    dest_parallel,
    pattern,
    moe,
    *,
    finetune=True,
    use_megatron_fsdp=False,
    non_homogeneous_layers=False,
):
    layer_maps = gpt_compatible_layer_maps(pattern)
    num_gpt_layers = layer_maps.num_gpt_layers

    src_tp, src_pp, src_cp, src_ep, src_etp = src_parallel
    dest_tp, dest_pp, dest_cp, dest_ep, dest_etp = dest_parallel

    Utils.initialize_model_parallel(
        src_tp,
        src_pp,
        context_parallel_size=src_cp,
        expert_model_parallel_size=src_ep,
        expert_tensor_parallel_size=src_etp,
    )
    with TempNamedDir(tmp_path_dist_ckpt / 'gpt_hybrid_opt_interop') as ckpt_dir:
        mock_args = parse_args(ignore_unknown_args=True)
        mock_args.save_tokenizer_assets = False
        with mock.patch('megatron.training.checkpointing.get_args', new=lambda: mock_args):
            # Build a GPT model + distributed optimizer whose Adam moments are
            # seeded to random values, then save a full checkpoint.
            gpt_model, gpt_optimizer = setup_model_and_optimizer(
                seed=2,
                tp=src_tp,
                pp=src_pp,
                cp=src_cp,
                ep=src_ep,
                etp=src_etp,
                use_megatron_fsdp=use_megatron_fsdp,
                initialize_fn=partial(gpt_provider_for_opt, num_gpt_layers=num_gpt_layers, moe=moe),
            )
            _seed_optimizer_moments(gpt_optimizer, seed=3)
            # Make the GPT run save indexed layer keys for model and optimizer state.
            _unwrap_interop_model(gpt_model[0]).config.hetereogenous_dist_checkpoint = (
                non_homogeneous_layers
            )
            _configure_checkpoint_args(
                mock_args, ckpt_dir, src_parallel, moe, use_megatron_fsdp, gpt_model
            )
            mock_args.num_layers = num_gpt_layers
            sync_checkpoint_config(mock_args)
            save_checkpoint(10, gpt_model, gpt_optimizer, None, 0)
            Utils.destroy_model_parallel()

            # Build a hybrid model + optimizer (independently seeded moments) and
            # load the GPT checkpoint, translating model and optimizer state.
            Utils.initialize_model_parallel(
                dest_tp,
                dest_pp,
                context_parallel_size=dest_cp,
                expert_model_parallel_size=dest_ep,
                expert_tensor_parallel_size=dest_etp,
            )
            hybrid_model, hybrid_optimizer = setup_model_and_optimizer(
                seed=4,
                tp=dest_tp,
                pp=dest_pp,
                cp=dest_cp,
                ep=dest_ep,
                etp=dest_etp,
                use_megatron_fsdp=use_megatron_fsdp,
                initialize_fn=partial(hybrid_provider_for_opt, pattern=pattern, moe=moe),
            )
            _seed_optimizer_moments(hybrid_optimizer, seed=5)
            hybrid_module = _unwrap_interop_model(hybrid_model[0])
            fresh_snapshot = _snapshot_fresh_layers(hybrid_module, layer_maps)
            model_before = _model_parameter_snapshot(hybrid_module)
            moments_before = _optimizer_moment_fingerprint(hybrid_optimizer)

            _configure_checkpoint_args(
                mock_args, ckpt_dir, dest_parallel, moe, use_megatron_fsdp, hybrid_model
            )
            mock_args.finetune = finetune
            mock_args.hybrid_layer_pattern = pattern
            mock_args.num_layers = get_hybrid_total_layer_count(pattern)

            if not finetune:
                data_parallel_size = ps.get_data_parallel_world_size()
                init_num_microbatches_calculator(
                    rank=torch.distributed.get_rank(),
                    global_batch_size=data_parallel_size,
                    micro_batch_size=1,
                    data_parallel_size=data_parallel_size,
                )
            try:
                sync_checkpoint_config(mock_args)
                iteration, _ = load_checkpoint(
                    hybrid_model, hybrid_optimizer, None, restore_training_state=True
                )
            finally:
                if not finetune:
                    destroy_num_microbatches_calculator()

            # GPT-to-Hybrid translation does not select checkpoint semantics:
            # --finetune restarts iteration, while a regular load resumes it.
            assert iteration == (0 if finetune else 10)
            assert any(
                not torch.equal(param, model_before[name])
                for name, param in hybrid_module.named_parameters()
            ), 'model parameters do not appear to have been loaded'
            # The optimizer state was actually loaded (GPT-sourced moments
            # overwrite the freshly seeded ones).
            moments_after = _optimizer_moment_fingerprint(hybrid_optimizer)
            assert (
                abs(moments_after - moments_before) > 1e-6
            ), 'optimizer state does not appear to have been loaded'
            # Layers without a GPT counterpart keep their fresh weights.
            _assert_fresh_layers_untouched(hybrid_module, layer_maps, fresh_snapshot)


class TestGPTToHybridOptimizerLoad:
    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    @pytest.mark.internal
    @pytest.mark.parametrize(
        ('src_parallel', 'dest_parallel', 'pattern', 'moe', 'finetune'),
        [
            pytest.param(
                (1, 1, 1, 1, 1),
                (1, 1, 1, 1, 1),
                'M*-M*-',
                False,
                False,
                id='resume-without-finetune',
            ),
            pytest.param((1, 1, 1, 1, 1), (1, 1, 1, 1, 1), '*-*-', False, True, id='dp8-dense'),
            pytest.param((1, 1, 1, 1, 1), (1, 1, 1, 1, 1), 'M*-M*-', False, True, id='dp8-hybrid'),
            pytest.param(
                (1, 1, 1, 1, 1), (2, 1, 1, 1, 1), 'M*-M*-', False, True, id='dp8-to-tp2-dp4'
            ),
            pytest.param(
                (2, 1, 1, 1, 1), (1, 2, 1, 1, 1), 'M*-M*-', False, True, id='tp2-dp4-to-pp2-dp4'
            ),
            pytest.param(
                (1, 1, 2, 1, 1), (2, 1, 1, 1, 1), 'M*-M*-', False, True, id='cp2-dp4-to-tp2-dp4'
            ),
            pytest.param(
                (1, 1, 2, 4, 1), (2, 1, 1, 2, 2), 'M*EM*E', True, True, id='cp2-ep4-to-tp2-ep2-etp2'
            ),
            pytest.param(
                (2, 1, 1, 2, 2), (1, 2, 1, 4, 1), 'M*EM*E', True, True, id='tp2-ep2-etp2-to-pp2-ep4'
            ),
            pytest.param(
                (1, 1, 1, 1, 1), (1, 1, 1, 1, 1), '[M*-][M*-]', False, True, id='dp8-grouped'
            ),
            pytest.param(
                (1, 1, 1, 2, 1),
                (1, 2, 1, 2, 1),
                '[M*E][M*E]|[M*E][M*E]',
                True,
                True,
                id='ep2-to-pp2-ep2-grouped',
            ),
        ],
    )
    def test_gpt_optimizer_state_loads_into_hybrid(
        self, tmp_path_dist_ckpt, src_parallel, dest_parallel, pattern, moe, finetune
    ):
        _run_gpt_to_hybrid_optimizer_load(
            tmp_path_dist_ckpt, src_parallel, dest_parallel, pattern, moe, finetune=finetune
        )

    @pytest.mark.internal
    @pytest.mark.parametrize(
        ('src_parallel', 'dest_parallel', 'pattern', 'moe'),
        [
            pytest.param((1, 1, 1, 1, 1), (2, 1, 1, 1, 1), 'M*-M*-', False, id='dp8-to-tp2-dp4'),
            pytest.param(
                (2, 1, 1, 2, 2), (1, 2, 1, 4, 1), 'M*EM*E', True, id='tp2-ep2-etp2-to-pp2-ep4'
            ),
            pytest.param((1, 1, 1, 1, 1), (1, 1, 1, 1, 1), '[M*-][M*-]', False, id='dp8-grouped'),
        ],
    )
    def test_indexed_gpt_optimizer_state_loads_into_hybrid(
        self, tmp_path_dist_ckpt, src_parallel, dest_parallel, pattern, moe
    ):
        # load_checkpoint reads the layer format from the GPT checkpoint's tensor keys.
        _run_gpt_to_hybrid_optimizer_load(
            tmp_path_dist_ckpt,
            src_parallel,
            dest_parallel,
            pattern,
            moe,
            non_homogeneous_layers=True,
        )


class TestGPTToHybridFSDPLoad:
    # Keep each case's NCCL groups alive for the rest of the class (tests/unit_tests/conftest.py).
    # Every case builds equal device meshes, and DTensor caches meshes by value, so a later case's
    # FSDP DTensors can resolve an earlier case's mesh groups. With those destroyed when the
    # earlier case ended, the later cases failed on some ranks with "Could not resolve the process
    # group registered under the name ...".
    keep_nccl_process_groups = True

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    @pytest.mark.internal
    @pytest.mark.parametrize(
        ('src_parallel', 'dest_parallel', 'pattern', 'moe', 'finetune'),
        [
            pytest.param(
                (1, 1, 1, 1, 1),
                (1, 1, 1, 1, 1),
                'M*-M*-',
                False,
                False,
                id='resume-without-finetune',
            ),
            pytest.param((1, 1, 1, 1, 1), (1, 1, 1, 1, 1), '*-*-', False, True, id='fsdp4-dense'),
            pytest.param(
                (1, 1, 1, 1, 1), (1, 1, 1, 1, 1), '[M*-][M*-]', False, True, id='fsdp-grouped'
            ),
            pytest.param(
                (2, 1, 1, 1, 1), (1, 1, 1, 1, 1), 'M*-M*-', False, True, id='tp2-fsdp2-to-fsdp4'
            ),
            pytest.param(
                (1, 1, 2, 1, 1), (2, 1, 1, 1, 1), 'M*-M*-', False, True, id='cp2-fsdp2-to-tp2-fsdp2'
            ),
            pytest.param(
                (1, 1, 1, 2, 1),
                (2, 1, 1, 2, 2),
                'M*EM*E',
                True,
                True,
                id='fsdp4-ep2-to-tp2-fsdp2-ep2-etp2',
            ),
        ],
    )
    def test_gpt_fsdp_model_and_optimizer_load_into_hybrid(
        self, tmp_path_dist_ckpt, src_parallel, dest_parallel, pattern, moe, finetune
    ):
        _run_gpt_to_hybrid_optimizer_load(
            tmp_path_dist_ckpt,
            src_parallel,
            dest_parallel,
            pattern,
            moe,
            finetune=finetune,
            use_megatron_fsdp=True,
        )
