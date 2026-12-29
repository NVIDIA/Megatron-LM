# Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.

from functools import partial
from unittest import mock

import pytest
import torch

from megatron.core import parallel_state
from megatron.core.dist_checkpointing import load, load_plain_tensors, save
from megatron.core.dist_checkpointing.dict_utils import nested_values
from megatron.core.dist_checkpointing.mapping import LocalNonpersistentObject, ShardedTensor
from megatron.core.models.gpt.gpt_layer_specs import (
    get_gpt_decoder_block_spec,
    get_gpt_layer_with_transformer_engine_spec,
)
from megatron.core.models.gpt.gpt_model import GPTModel
from megatron.core.optimizer.layer_wise_optimizer import LayerWiseDistributedOptimizer
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel import model_parallel_cuda_manual_seed
from megatron.core.transformer import MLATransformerConfig, TransformerConfig
from megatron.training.checkpointing import load_checkpoint
from tests.unit_tests.dist_checkpointing import (
    TempNamedDir,
    initialize_gpt_model,
    setup_model_and_optimizer,
    setup_moe_model_and_optimizer,
)
from tests.unit_tests.dist_checkpointing.utils import initialize_moe_model
from tests.unit_tests.test_utilities import Utils

PARAM_LAYOUTS = ['padded', 'compact']


def check_equal(input_1, input_2, path="state_dict"):
    """Check if two inputs are equal, used for checking checkpointing."""
    if isinstance(input_1, dict) and isinstance(input_2, dict):
        assert input_1.keys() == input_2.keys(), path
        for key in input_1.keys():
            check_equal(input_1[key], input_2[key], f"{path}.{key}")
    elif isinstance(input_1, list) and isinstance(input_2, list):
        assert len(input_1) == len(input_2), path
        for i in range(len(input_1)):
            check_equal(input_1[i], input_2[i], f"{path}[{i}]")
    elif isinstance(input_1, torch.Tensor) and isinstance(input_2, torch.Tensor):
        assert torch.all(input_1 == input_2), f"{path}: Input 1: {input_1} != Input 2: {input_2}"
    elif type(input_1) != type(input_2):
        assert False, f"{path}: Input 1 type: {type(input_1)} != Input 2 type: {type(input_2)}"
    else:
        assert input_1 == input_2, f"{path}: Input 1: {input_1} != Input 2: {input_2}"


def zero_distopt_padding(sharded_state_dict):
    """Zero the intra-bucket padding entries of a DistOpt ``dp_reshardable`` state dict.

    The padding is saved from fresh ``torch.empty`` tensors, so two checkpoints of equal
    optimizer state differ there; zeroing it lets a bitwise comparison cover the real state.
    """
    if isinstance(sharded_state_dict, dict):
        padding = sharded_state_dict.get('padding')
        if isinstance(padding, LocalNonpersistentObject) and padding.obj:
            for value in sharded_state_dict.values():
                if isinstance(value, ShardedTensor):
                    value.data.zero_()
            return
        values = sharded_state_dict.values()
    elif isinstance(sharded_state_dict, list):
        values = sharded_state_dict
    else:
        return
    for value in values:
        zero_distopt_padding(value)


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
        default_config_kwargs["moe_token_dispatcher_type"] = "alltoall"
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
    config_kwargs.pop("pg_collection", None)
    config_kwargs.pop("config", None)
    default_config_kwargs.update(**config_kwargs)
    config_cls = MLATransformerConfig if is_mla else TransformerConfig
    transformer_config = config_cls(**default_config_kwargs)

    if is_moe:
        layer_spec = get_gpt_decoder_block_spec(
            transformer_config, use_transformer_engine=True, vp_stage=vp_stage
        )
    else:
        layer_spec = get_gpt_layer_with_transformer_engine_spec(multi_latent_attention=is_mla)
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


def _layer_wise_of(optimizer):
    """The LayerWiseDistributedOptimizer of an optimizer chain."""
    if isinstance(optimizer, LayerWiseDistributedOptimizer):
        return optimizer
    return next(
        sub_optimizer
        for sub_optimizer in optimizer.chained_optimizers
        if isinstance(sub_optimizer, LayerWiseDistributedOptimizer)
    )


def load_checkpoint_no_arg_checks(*args, **kwargs):
    with mock.patch('megatron.training.checkpointing.check_checkpoint_args'):
        return load_checkpoint(*args, restore_training_state=True, **kwargs)


class TestLayerWiseOptimizer:
    """Tests for LayerWiseDistributedOptimizer functionality."""

    def setup_method(self, method):
        pass

    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    @pytest.mark.parametrize(('tp', 'pp'), [(1, 1), (2, 2), (1, 4)])
    @pytest.mark.parametrize('param_layout', PARAM_LAYOUTS)
    def test_layer_wise_optimizer_save_load(self, tmp_path_dist_ckpt, tp, pp, param_layout):
        """Test save/load of LayerWiseDistributedOptimizer checkpoints."""
        bf16 = True
        Utils.initialize_model_parallel(tp, pp)
        # The padded and compact layouts chain a DistOpt sibling, which needs the sharding
        # type that training passes (see _build_sharded_state_dict_metadata).
        metadata = {'distrib_optim_sharding_type': 'dp_reshardable'}

        with TempNamedDir(
            tmp_path_dist_ckpt / 'test_layer_wise_optimizer_A', sync=True
        ) as ckpt_dir_A:
            with TempNamedDir(
                tmp_path_dist_ckpt / 'test_layer_wise_optimizer_B', sync=True
            ) as ckpt_dir_B:
                # Create model and optimizer A
                model_A, optimizer_A = setup_model_and_optimizer(
                    seed=2,
                    tp=tp,
                    pp=pp,
                    bf16=bf16,
                    dist_opt=False,
                    initialize_fn=initialize_gpt_model,
                    optimizer='dist_muon',
                    param_layout=param_layout,
                )

                # Save checkpoint A
                model_sharded_sd_A = model_A[0].sharded_state_dict()
                optim_sd_A = optimizer_A.sharded_state_dict(model_sharded_sd_A, metadata=metadata)
                zero_distopt_padding(optim_sd_A)
                save(optim_sd_A, ckpt_dir_A)

                # Create model and optimizer B with different seed
                model_B, optimizer_B = setup_model_and_optimizer(
                    seed=3,
                    tp=tp,
                    pp=pp,
                    bf16=bf16,
                    dist_opt=False,
                    initialize_fn=initialize_gpt_model,
                    optimizer='dist_muon',
                    param_layout=param_layout,
                )

                # Load checkpoint A into optimizer B
                model_sharded_sd_B = model_B[0].sharded_state_dict()
                load_sharded_sd = optimizer_B.sharded_state_dict(
                    model_sharded_sd_B, is_loading=True, metadata=metadata
                )
                state_dict = load(load_sharded_sd, ckpt_dir_A)
                optimizer_B.load_state_dict(state_dict)

                # Save as checkpoint B
                optim_sd_B = optimizer_B.sharded_state_dict(model_sharded_sd_B, metadata=metadata)
                zero_distopt_padding(optim_sd_B)
                save(optim_sd_B, ckpt_dir_B)

                Utils.destroy_model_parallel()

                # Compare checkpoints
                Utils.initialize_model_parallel(1, 1)
                from megatron.core.dist_checkpointing import load_plain_tensors

                plain_sd_A = load_plain_tensors(ckpt_dir_A)
                plain_sd_B = load_plain_tensors(ckpt_dir_B)

                check_equal(plain_sd_A, plain_sd_B)

    @pytest.mark.parametrize(
        ('src_tp', 'src_pp', 'dest_tp', 'dest_pp'),
        [(1, 1, 2, 2), (2, 2, 1, 1), (4, 1, 1, 4), (1, 4, 4, 2)],
    )
    def test_layer_wise_optimizer_resharding(
        self, tmp_path_dist_ckpt, src_tp, src_pp, dest_tp, dest_pp
    ):
        """Test resharding of LayerWiseDistributedOptimizer across different TP/PP."""
        Utils.initialize_model_parallel(src_tp, src_pp)

        with TempNamedDir(
            tmp_path_dist_ckpt / 'test_layer_wise_resharding_A', sync=True
        ) as ckpt_dir:
            # Create and save with source configuration
            model_A, optimizer_A = setup_model_and_optimizer(
                seed=2,
                tp=src_tp,
                pp=src_pp,
                bf16=True,
                dist_opt=False,
                initialize_fn=initialize_gpt_model,
                optimizer='dist_muon',
            )

            # Resharding across TP/PP needs the model-space format of the sibling DistOpt.
            metadata = {'distrib_optim_sharding_type': 'fully_reshardable'}
            model_sharded_sd = model_A[0].sharded_state_dict()
            optim_sd = optimizer_A.sharded_state_dict(model_sharded_sd, metadata=metadata)
            save(optim_sd, ckpt_dir)

            Utils.destroy_model_parallel()

            # Load with destination configuration
            Utils.initialize_model_parallel(dest_tp, dest_pp)
            model_B, optimizer_B = setup_model_and_optimizer(
                seed=3,
                tp=dest_tp,
                pp=dest_pp,
                bf16=True,
                dist_opt=False,
                initialize_fn=initialize_gpt_model,
                optimizer='dist_muon',
            )

            model_sharded_sd = model_B[0].sharded_state_dict()
            load_sharded_sd = optimizer_B.sharded_state_dict(
                model_sharded_sd, is_loading=True, metadata=metadata
            )

            state_dict = load(load_sharded_sd, ckpt_dir)
            optimizer_B.load_state_dict(state_dict)

            # Saving the loaded state again must reproduce the original values. Changing TP/PP
            # at a fixed world size also changes the DP size LayerWise shards over.
            with TempNamedDir(
                tmp_path_dist_ckpt / 'test_layer_wise_resharding_B', sync=True
            ) as ckpt_dir_B:
                optim_sd_B = optimizer_B.sharded_state_dict(model_sharded_sd, metadata=metadata)
                save(optim_sd_B, ckpt_dir_B)

                Utils.destroy_model_parallel()
                Utils.initialize_model_parallel(1, 1)
                check_equal(load_plain_tensors(ckpt_dir), load_plain_tensors(ckpt_dir_B))

    @pytest.mark.parametrize(('tp', 'pp', 'ep'), [(1, 1, 2), (2, 1, 4), (1, 2, 4)])
    @pytest.mark.parametrize('param_layout', PARAM_LAYOUTS)
    def test_layer_wise_optimizer_with_moe(self, tmp_path_dist_ckpt, tp, pp, ep, param_layout):
        """Test LayerWiseDistributedOptimizer with MoE models."""
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=tp,
            pipeline_model_parallel_size=pp,
            expert_model_parallel_size=ep,
        )

        metadata = {'distrib_optim_sharding_type': 'dp_reshardable'}
        with TempNamedDir(tmp_path_dist_ckpt / 'test_layer_wise_moe', sync=True) as ckpt_dir:
            # Create MoE model with optimizer
            model, optimizer = setup_moe_model_and_optimizer(
                seed=2,
                tp=tp,
                pp=pp,
                ep=ep,
                bf16=True,
                dist_opt=False,
                optimizer='dist_muon',
                param_layout=param_layout,
            )

            # Test that optimizer handles expert parallel parameters
            if ep > 1:
                # Check that expt_dp_params_list exists if EP > 1
                assert hasattr(_layer_wise_of(optimizer), 'expt_dp_params_list')

            # Test save/load
            model_sharded_sd = model[0].sharded_state_dict()
            optim_sd = optimizer.sharded_state_dict(model_sharded_sd, metadata=metadata)
            save(optim_sd, ckpt_dir)

            # Create new optimizer and load
            model_new, optimizer_new = setup_moe_model_and_optimizer(
                seed=3,
                tp=tp,
                pp=pp,
                ep=ep,
                bf16=True,
                dist_opt=False,
                optimizer='dist_muon',
                param_layout=param_layout,
            )

            model_sharded_sd = model_new[0].sharded_state_dict()
            load_sharded_sd = optimizer_new.sharded_state_dict(
                model_sharded_sd, is_loading=True, metadata=metadata
            )
            state_dict = load(load_sharded_sd, ckpt_dir)
            optimizer_new.load_state_dict(state_dict)

    def test_layer_wise_optimizer_replica_id(self):
        """Test that LayerWiseDistributedOptimizer sets replica_id correctly."""
        Utils.initialize_model_parallel(2, 2)

        model, optimizer = setup_model_and_optimizer(
            seed=2,
            tp=2,
            pp=2,
            bf16=True,
            dist_opt=False,
            initialize_fn=initialize_gpt_model,
            optimizer='dist_muon',
        )

        model_sharded_sd = model[0].sharded_state_dict()
        optim_sd = _layer_wise_of(optimizer).sharded_state_dict(model_sharded_sd)

        # Extract ShardedTensors and check replica_id
        from megatron.core.dist_checkpointing import ShardedTensor

        for sh_base in nested_values(optim_sd):
            if isinstance(sh_base, ShardedTensor):
                # Check that replica_id has been modified
                assert len(sh_base.replica_id) == 3
                # DP component should be 0 for layer-wise optimizer
                assert sh_base.replica_id[2] == 0

    @staticmethod
    def _check_metadata_roundtrip(ckpt_dir, setup):
        """Save a known ``common_step`` and group-level ``step``, load them into a fresh
        optimizer and check them on every param this rank owns.

        Returns the number of params checked and the mismatches, without raising, so that the
        caller can fail on all ranks together.
        """
        metadata = {'distrib_optim_sharding_type': 'dp_reshardable'}
        model_A, optimizer_A = setup(seed=2)
        for sub_optimizer in _layer_wise_of(optimizer_A).chained_optimizers:
            for group in sub_optimizer.optimizer.param_groups:
                if group['params']:
                    group['step'] = 5
                for param in group['params']:
                    sub_optimizer.optimizer.state[param]['step'] = torch.tensor(7.0)
        save(
            optimizer_A.sharded_state_dict(model_A[0].sharded_state_dict(), metadata=metadata),
            ckpt_dir,
        )

        model_B, optimizer_B = setup(seed=3)
        load_sharded_sd = optimizer_B.sharded_state_dict(
            model_B[0].sharded_state_dict(), is_loading=True, metadata=metadata
        )
        optimizer_B.load_state_dict(load(load_sharded_sd, ckpt_dir))

        checked, errors = 0, []
        for sub_optimizer in _layer_wise_of(optimizer_B).chained_optimizers:
            for group in sub_optimizer.optimizer.param_groups:
                for param in group['params']:
                    group_step = group.get('step')
                    common_step = sub_optimizer.optimizer.state[param].get('step')
                    if group_step != 5 or common_step is None or float(common_step) != 7.0:
                        errors.append(f"group step {group_step}, common_step {common_step}")
                    checked += 1
        return checked, errors

    @staticmethod
    def _assert_all_ranks(checked, errors):
        """Fail on every rank together, so that no rank waits in a later collective."""
        results = [None] * torch.distributed.get_world_size()
        torch.distributed.all_gather_object(results, (checked, errors))
        assert sum(rank_checked for rank_checked, _ in results) > 0
        failures = {
            rank: rank_errors[0] for rank, (_, rank_errors) in enumerate(results) if rank_errors
        }
        assert not failures, f"Metadata not restored on ranks: {failures}"

    def test_layer_wise_optimizer_metadata_with_empty_rank0(self, tmp_path_dist_ckpt):
        """Rank 0 writes the common state even if it owns no LayerWise param, so the per-param
        ``common_step`` must come from a data-parallel peer."""
        if torch.distributed.get_world_size() < 2:
            pytest.skip("Needs at least 2 ranks")
        Utils.initialize_model_parallel(1, 1)
        shard_params_ping_pong = LayerWiseDistributedOptimizer._shard_params_ping_pong

        def shard_without_rank0(self, optimizers, *args, **kwargs):
            # Shard as usual, then hand data-parallel rank 0's params to rank 1, so that every
            # param still has an owner (the checkpoint stays complete) but rank 0 owns none.
            param_groups = [group for optimizer in optimizers for group in optimizer.param_groups]
            all_params = [list(group['params']) for group in param_groups]
            shard_params_ping_pong(self, optimizers, *args, **kwargs)
            self.dp_cp_params_list[1] += self.dp_cp_params_list[0]
            self.dp_cp_params_list[0] = []
            rank = torch.distributed.get_rank(group=self.dp_cp)
            owned = {id(param) for param in self.dp_cp_params_list[rank]}
            for group, params in zip(param_groups, all_params):
                group['params'] = [param for param in params if id(param) in owned]

        def setup(seed):
            return setup_model_and_optimizer(
                seed=seed,
                tp=1,
                pp=1,
                bf16=True,
                dist_opt=False,
                initialize_fn=initialize_gpt_model,
                optimizer='dist_muon',
                param_layout='compact',
            )

        with (
            TempNamedDir(tmp_path_dist_ckpt / 'test_layer_wise_empty_rank0', sync=True) as ckpt_dir,
            mock.patch.object(
                LayerWiseDistributedOptimizer, '_shard_params_ping_pong', new=shard_without_rank0
            ),
        ):
            checked, errors = self._check_metadata_roundtrip(ckpt_dir, setup)
        if torch.distributed.get_rank() == 0 and checked:
            errors.append(f"rank 0 owns {checked} params")
        self._assert_all_ranks(checked, errors)

    def test_layer_wise_optimizer_metadata_with_dense_pp_stage0(self, tmp_path_dist_ckpt):
        """MoE layers only on the last pipeline stage: no rank of stage 0 (which holds rank 0)
        owns an expert param, so the expert ``common_step`` and group metadata must come from
        another stage."""
        world_size = torch.distributed.get_world_size()
        if world_size < 4 or world_size % 4:
            pytest.skip("Needs a multiple of 4 ranks")
        pp, ep = 2, 2
        Utils.initialize_model_parallel(
            pipeline_model_parallel_size=pp, expert_model_parallel_size=ep
        )

        def setup(seed):
            return setup_moe_model_and_optimizer(
                seed=seed,
                tp=1,
                pp=pp,
                ep=ep,
                initialize_fn=partial(
                    initialize_real_model, is_moe=True, moe_layer_freq=[0, 0, 0, 1, 1, 1]
                ),
                bf16=True,
                dist_opt=False,
                optimizer='dist_muon',
            )

        with TempNamedDir(
            tmp_path_dist_ckpt / 'test_layer_wise_dense_stage0', sync=True
        ) as ckpt_dir:
            checked, errors = self._check_metadata_roundtrip(ckpt_dir, setup)
        self._assert_all_ranks(checked, errors)

    @pytest.mark.parametrize('param_layout', PARAM_LAYOUTS)
    def test_layer_wise_optimizer_single_rank_dense_group(self, tmp_path_dist_ckpt, param_layout):
        """TP spans all ranks (dp_cp has one rank) while experts shard over expt_dp.

        Every expert param must still have exactly one main replica in the checkpoint.
        """
        world_size = torch.distributed.get_world_size()
        if world_size < 4 or world_size % 2:
            pytest.skip("Needs an even number of at least 4 ranks")
        tp, ep, etp = world_size, 2, 1
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=tp,
            expert_model_parallel_size=ep,
            expert_tensor_parallel_size=etp,
        )
        assert parallel_state.get_data_parallel_world_size(with_context_parallel=True) == 1
        assert parallel_state.get_expert_data_parallel_world_size() == world_size // ep
        metadata = {'distrib_optim_sharding_type': 'dp_reshardable'}

        def setup(seed):
            return setup_model_and_optimizer(
                seed=seed,
                tp=tp,
                pp=1,
                ep=ep,
                etp=etp,
                bf16=True,
                dist_opt=False,
                initialize_fn=partial(initialize_moe_model, use_sp=True),
                optimizer='dist_muon',
                param_layout=param_layout,
            )

        with (
            TempNamedDir(
                tmp_path_dist_ckpt / 'test_layer_wise_dense_dp1_A', sync=True
            ) as ckpt_dir_A,
            TempNamedDir(
                tmp_path_dist_ckpt / 'test_layer_wise_dense_dp1_B', sync=True
            ) as ckpt_dir_B,
        ):
            model_A, optimizer_A = setup(seed=2)
            layer_wise = _layer_wise_of(optimizer_A)
            assert layer_wise.dp_cp_params_list is None
            owned = [len(params) for params in layer_wise.expt_dp_params_list]
            assert 0 < max(owned) < sum(owned)

            optim_sd_A = optimizer_A.sharded_state_dict(
                model_A[0].sharded_state_dict(), metadata=metadata
            )
            zero_distopt_padding(optim_sd_A)
            # Raises if two ranks claim the main replica of the same expert param.
            save(optim_sd_A, ckpt_dir_A, validate_access_integrity=True)

            model_B, optimizer_B = setup(seed=3)
            model_sharded_sd_B = model_B[0].sharded_state_dict()
            load_sharded_sd = optimizer_B.sharded_state_dict(
                model_sharded_sd_B, is_loading=True, metadata=metadata
            )
            optimizer_B.load_state_dict(load(load_sharded_sd, ckpt_dir_A))
            optim_sd_B = optimizer_B.sharded_state_dict(model_sharded_sd_B, metadata=metadata)
            zero_distopt_padding(optim_sd_B)
            save(optim_sd_B, ckpt_dir_B, validate_access_integrity=True)

            Utils.destroy_model_parallel()
            Utils.initialize_model_parallel(1, 1)
            check_equal(load_plain_tensors(ckpt_dir_A), load_plain_tensors(ckpt_dir_B))
