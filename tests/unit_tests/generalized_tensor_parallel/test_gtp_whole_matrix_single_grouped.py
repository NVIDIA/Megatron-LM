# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Tests for moe_single_grouped_weight + whole_matrix GTP storage with AdamW and BF16/MXFP8."""

from contextlib import nullcontext
from dataclasses import replace

import pytest
import torch
import transformer_engine.pytorch as te
from transformer_engine.common.recipe import MXFP8BlockScaling

from megatron.core import parallel_state
from megatron.core.dist_checkpointing.mapping import (
    ShardedTensor,
    apply_factories,
    apply_factory_merges,
)
from megatron.core.dist_checkpointing.optimizer import make_sharded_optimizer_tensor
from megatron.core.dist_checkpointing.utils import replace_prefix_for_sharding
from megatron.core.distributed import DistributedDataParallel, DistributedDataParallelConfig
from megatron.core.extensions.transformer_engine import (
    TEColumnParallelGroupedLinear,
    TERowParallelGroupedLinear,
)
from megatron.core.fp8_utils import is_grouped_mxfp8tensor
from megatron.core.optimizer import OptimizerConfig, get_megatron_optimizer
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel import generalized_tensor_parallelism as gtp
from megatron.core.tensor_parallel.gtp_ckpt_util import (
    apply_swiglu_to_whole_matrix_single_grouped_factory,
    make_whole_matrix_single_grouped_checkpoint_factory,
)
from megatron.core.tensor_parallel.gtp_placements import is_whole_matrix_single_grouped
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.enums import AttnBackend
from megatron.core.transformer.mlp import MLPSubmodules, apply_swiglu_sharded_factory
from megatron.core.transformer.moe.experts import (
    TEGroupedMLP,
    _te_grouped_tensor_supports_sharded_weights,
)
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.utils import is_te_min_version
from tests.unit_tests.generalized_tensor_parallel.gtp_test_utils import (  # noqa: F401
    _requires_mxfp8,
    _torchrun_dist_init,
    reset_gtp_globals,
)


def _make_config(
    *,
    egtp_size: int = 2,
    num_moe_experts: int = 8,
    single_grouped_weight: bool = True,
    storage_placement: str = "whole_matrix",
    mxfp8: bool = False,
    op_fuser: bool = False,
    single_grouped_bias: bool = False,
):
    kwargs = dict(
        num_layers=1,
        hidden_size=128,
        ffn_hidden_size=128,
        moe_ffn_hidden_size=128,
        num_attention_heads=4,
        num_moe_experts=num_moe_experts,
        moe_router_topk=2,
        moe_grouped_gemm=True,
        moe_use_grouped_tensor=True,
        moe_single_grouped_weight=single_grouped_weight,
        moe_single_grouped_bias=single_grouped_bias,
        add_bias_linear=False,
        gated_linear_unit=False,
        bf16=True,
        params_dtype=torch.bfloat16,
        use_cpu_initialization=False,
        expert_tensor_parallel_num_weight_shards=egtp_size,
        gtp_storage_placement=storage_placement,
        use_transformer_engine_op_fuser=op_fuser,
        attention_backend=AttnBackend.unfused,
    )
    if mxfp8:
        kwargs.update(fp8="e4m3", fp8_recipe="mxfp8", fp8_param=True)
    return TransformerConfig(**kwargs)


def test_config_validation_single_grouped_whole_matrix():
    if not is_te_min_version("2.14.0"):
        pytest.skip("moe_single_grouped_weight requires transformer-engine>=2.14.0")

    cfg = _make_config(egtp_size=2, single_grouped_weight=True, storage_placement="whole_matrix")
    assert cfg.moe_single_grouped_weight
    assert cfg.gtp_storage_placement == "whole_matrix"

    with pytest.raises(ValueError, match="whole_matrix"):
        _make_config(egtp_size=2, single_grouped_weight=True, storage_placement="row_shard")

    with pytest.raises(ValueError, match="use_transformer_engine_op_fuser=False"):
        _make_config(
            egtp_size=2, single_grouped_weight=True, storage_placement="whole_matrix", op_fuser=True
        )

    with pytest.raises(ValueError, match="bias-free"):
        _make_config(
            egtp_size=2,
            single_grouped_weight=True,
            storage_placement="whole_matrix",
            single_grouped_bias=True,
        )


def test_checkpoint_factory_roundtrip_multi_expert_and_optimizer():
    """ShardedTensorFactory preserves distinct owned experts and optimizer prefixes."""
    weight = torch.stack(
        [
            torch.full((4, 8), 10.0, dtype=torch.bfloat16),
            torch.full((4, 8), 20.0, dtype=torch.bfloat16),
        ],
        dim=0,
    )
    expert_shards = [
        (
            gemm_idx,
            ShardedTensor.from_rank_offsets(
                "experts.linear_fc1.weight",
                weight[gemm_idx],
                (0, gemm_idx, 4),
                replica_id=(0, 0, 0),
                prepend_axis_num=1,
            ),
        )
        for gemm_idx in range(2)
    ]
    factory = make_whole_matrix_single_grouped_checkpoint_factory(weight, expert_shards)

    # Model state roundtrip through apply_factories / apply_factory_merges.
    model_sd = {"experts.linear_fc1.weight": factory}
    model_template = {"experts.linear_fc1.weight": factory}
    apply_factories(model_sd)
    built_model = model_sd["experts.linear_fc1.weight"]
    assert set(built_model.keys()) == {"weight0", "weight1"}
    for idx, sub_key in enumerate(("weight0", "weight1")):
        sh_ten = built_model[sub_key]
        sh_ten.validate_metadata_integrity()
        assert sh_ten.key == "experts.linear_fc1.weight"
        assert sh_ten.global_offset == (idx, 0, 0)
    loaded_model = {
        "experts.linear_fc1.weight": {k: v.data.clone() for k, v in built_model.items()}
    }
    apply_factory_merges(loaded_model, model_template)
    torch.testing.assert_close(loaded_model["experts.linear_fc1.weight"], weight, rtol=0, atol=0)

    # 3D optimizer state (fs_model_space) preserves optimizer prefix and custom replica_id.
    opt_3d = torch.arange(weight.numel(), dtype=torch.float32).reshape(weight.shape)
    opt_factory = replace(
        make_sharded_optimizer_tensor(factory, opt_3d, prefix="optimizer.state.exp_avg"),
        replica_id=(0, 0, 3),
    )
    opt_sd = {"exp_avg": opt_factory}
    opt_template = {"exp_avg": opt_factory}
    apply_factories(opt_sd)
    built_opt = opt_sd["exp_avg"]
    assert set(built_opt.keys()) == {"weight0", "weight1"}
    for sub_key in ("weight0", "weight1"):
        sh_ten = built_opt[sub_key]
        sh_ten.validate_metadata_integrity()
        assert sh_ten.key == "optimizer.state.exp_avg.experts.linear_fc1.weight"
        assert sh_ten.replica_id == (0, 0, 3)
    loaded_opt = {"exp_avg": {k: v.data.clone() for k, v in built_opt.items()}}
    apply_factory_merges(loaded_opt, opt_template)
    torch.testing.assert_close(loaded_opt["exp_avg"], opt_3d, rtol=0, atol=0)

    # Legacy flattened_range is rejected in favor of fully_reshardable 3D optimizer states.
    with pytest.raises(NotImplementedError, match="fully_reshardable"):
        apply_factories({"exp_avg_sq": replace(opt_factory, flattened_range=slice(0, 4))})


@pytest.mark.parametrize("singleton_local_shards", [True, False])
def test_checkpoint_factory_gated_singleton_and_stacked_roundtrip(singleton_local_shards):
    """Gated FC1 single-grouped factory matches discrete SwiGLU keys/shapes and roundtrips."""
    weight = torch.arange(2 * 8 * 4, dtype=torch.bfloat16).reshape(2, 8, 4)
    num_global_experts = 4
    if singleton_local_shards:
        expert_shards = [
            (
                i,
                ShardedTensor.from_rank_offsets(
                    f"{i}.linear_fc1.weight", weight[i], replica_id=(0, 0, 0)
                ),
            )
            for i in range(2)
        ]
    else:
        expert_shards = [
            (
                i,
                ShardedTensor.from_rank_offsets(
                    "linear_fc1.weight",
                    weight[i],
                    (0, i, num_global_experts),
                    replica_id=(0, 0, 0),
                    prepend_axis_num=1,
                ),
            )
            for i in range(2)
        ]

    base_factory = make_whole_matrix_single_grouped_checkpoint_factory(weight, expert_shards)
    factory = apply_swiglu_to_whole_matrix_single_grouped_factory(
        base_factory,
        sharded_offsets=(),
        singleton_local_shards=singleton_local_shards,
        num_global_experts=num_global_experts,
        local_expert_indices_offset=0,
    )

    # Mirror TEGroupedMLP.sharded_state_dict prefix renaming and compare against discrete SwiGLU.
    sub_sd = {"linear_fc1.weight": factory}
    discrete_sd = {}
    for i, base_sharded in expert_shards:
        offsets = () if singleton_local_shards else ((0, i, num_global_experts),)
        discrete_sd[f"linear_fc1.weight{i}"] = apply_swiglu_sharded_factory(
            base_sharded, offsets, singleton_local_shards
        )
    if singleton_local_shards:
        replace_prefix_for_sharding(sub_sd, "", "mlp.experts.")
        replace_prefix_for_sharding(discrete_sd, "", "mlp.experts.")
    else:
        replace_prefix_for_sharding(sub_sd, "linear_fc1.", "mlp.experts.linear_fc1.")
        replace_prefix_for_sharding(discrete_sd, "linear_fc1.", "mlp.experts.linear_fc1.")

    template_sd = {"linear_fc1.weight": sub_sd["linear_fc1.weight"]}
    apply_factories(sub_sd)
    apply_factories(discrete_sd)

    built = sub_sd["linear_fc1.weight"]
    assert set(built.keys()) == {"weight0", "weight1"}
    for i in range(2):
        packed_pair = built[f"weight{i}"]
        disc_pair = discrete_sd[f"linear_fc1.weight{i}"]
        assert len(packed_pair) == len(disc_pair) == 2
        for p_sh, d_sh in zip(packed_pair, disc_pair):
            assert p_sh.key == d_sh.key
            assert p_sh.global_shape == d_sh.global_shape
            assert p_sh.global_offset == d_sh.global_offset
            torch.testing.assert_close(p_sh.data, d_sh.data, rtol=0, atol=0)
        if singleton_local_shards:
            assert packed_pair[0].key == f"mlp.experts.{i}.linear_fc1.weight_w"
            assert packed_pair[1].key == f"mlp.experts.{i}.linear_fc1.weight_v"

    # Cross-load discrete checkpoint tensors into the packed single-grouped weight.
    loaded_from_discrete = {
        "linear_fc1.weight": {
            f"weight{i}": [t.data.clone() for t in discrete_sd[f"linear_fc1.weight{i}"]]
            for i in range(2)
        }
    }
    apply_factory_merges(loaded_from_discrete, template_sd)
    torch.testing.assert_close(loaded_from_discrete["linear_fc1.weight"], weight, rtol=0, atol=0)

    # 3D optimizer state (fully_reshardable) roundtrip with SwiGLU split.
    opt_3d = torch.arange(weight.numel(), dtype=torch.float32).reshape(weight.shape)
    opt_factory = make_sharded_optimizer_tensor(
        template_sd["linear_fc1.weight"], opt_3d, prefix="optimizer.state.exp_avg"
    )
    opt_sd = {"exp_avg": opt_factory}
    opt_template = {"exp_avg": opt_factory}
    apply_factories(opt_sd)
    built_opt = opt_sd["exp_avg"]
    for i in range(2):
        expected_base = (
            f"optimizer.state.exp_avg.mlp.experts.{i}.linear_fc1.weight"
            if singleton_local_shards
            else "optimizer.state.exp_avg.mlp.experts.linear_fc1.weight"
        )
        assert built_opt[f"weight{i}"][0].key == (
            f"{expected_base}_w" if singleton_local_shards else expected_base
        )
        assert built_opt[f"weight{i}"][1].key == (
            f"{expected_base}_v" if singleton_local_shards else expected_base
        )
    loaded_opt = {"exp_avg": {k: [t.data.clone() for t in v] for k, v in built_opt.items()}}
    apply_factory_merges(loaded_opt, opt_template)
    torch.testing.assert_close(loaded_opt["exp_avg"], opt_3d, rtol=0, atol=0)


def _build_expert_mlp_and_optimizer(
    *,
    egtp_size: int,
    num_experts: int,
    single_grouped_weight: bool,
    mxfp8: bool,
    fp32_accum_rs: bool = False,
):
    gtp._destroy_gtp_state()
    parallel_state.destroy_model_parallel()
    parallel_state.initialize_model_parallel(
        tensor_model_parallel_size=1,
        pipeline_model_parallel_size=1,
        expert_model_parallel_size=1,
        expert_tensor_parallel_size=1,
        expert_gtp_remat_size=egtp_size,
    )
    gtp.configure_gtp_remat_from_recipe(
        fp8=mxfp8,
        fp8_recipe="mxfp8" if mxfp8 else None,
        reduce_scatter_with_fp32_accumulation=fp32_accum_rs,
    )
    config = _make_config(
        egtp_size=egtp_size,
        num_moe_experts=num_experts,
        single_grouped_weight=single_grouped_weight,
        storage_placement="whole_matrix",
        mxfp8=mxfp8,
    )
    pg_collection = ProcessGroupCollection.use_mpu_process_groups()
    model_parallel_cuda_manual_seed(1234)
    recipe = MXFP8BlockScaling() if mxfp8 else None
    init_ctx = te.quantized_model_init(enabled=True, recipe=recipe) if mxfp8 else nullcontext()
    with init_ctx:
        mlp = TEGroupedMLP(
            num_local_experts=config.num_moe_experts,
            config=config,
            submodules=MLPSubmodules(
                linear_fc1=TEColumnParallelGroupedLinear, linear_fc2=TERowParallelGroupedLinear
            ),
            pg_collection=pg_collection,
        ).cuda()
    gtp._register_default_prefetch_chains([mlp])

    ddp_config = DistributedDataParallelConfig(
        grad_reduce_in_fp32=True,
        overlap_grad_reduce=False,
        use_distributed_optimizer=True,
        reuse_grad_buf_for_mxfp8_param_ag=mxfp8,
        fp8_param_gather=mxfp8,
    )
    ddp_mlp = DistributedDataParallel(
        config=config, ddp_config=ddp_config, module=mlp, pg_collection=pg_collection
    )
    opt_config = OptimizerConfig(
        optimizer="adam",
        lr=1e-3,
        weight_decay=0.01,
        bf16=True,
        use_distributed_optimizer=True,
        fp8_recipe="mxfp8" if mxfp8 else None,
        reuse_grad_buf_for_mxfp8_param_ag=mxfp8,
    )
    optimizer = get_megatron_optimizer(opt_config, [ddp_mlp])
    return config, pg_collection, ddp_mlp, optimizer


@pytest.mark.parametrize("fp32_accum_rs", [False, True])
@pytest.mark.parametrize("mxfp8", [False, pytest.param(True, marks=pytest.mark.launch_on_gb200)])
def test_single_grouped_whole_matrix_adamw_train_step_parity(monkeypatch, mxfp8, fp32_accum_rs):
    if mxfp8:
        _requires_mxfp8()
    if not is_te_min_version("2.14.0"):
        pytest.skip("requires transformer-engine>=2.14.0")
    if is_te_min_version("2.21"):
        assert (
            _te_grouped_tensor_supports_sharded_weights()
        ), "_te_grouped_tensor_supports_sharded_weights() returned False on TE >= 2.21"
    elif not _te_grouped_tensor_supports_sharded_weights():
        pytest.skip("requires TE with DistributedWeight support on the GroupedTensor path")
    world = torch.distributed.group.WORLD
    if world.size() < 2:
        pytest.skip("requires world size >= 2")
    egtp_size = 4 if world.size() % 4 == 0 else 2
    num_experts = 8
    if num_experts % egtp_size != 0:
        pytest.skip("requires num_experts divisible by egtp_size")

    monkeypatch.setenv("NVTE_GROUPED_LINEAR_SINGLE_PARAM", "1")
    try:
        _, pg_collection, ddp_single, opt_single = _build_expert_mlp_and_optimizer(
            egtp_size=egtp_size,
            num_experts=num_experts,
            single_grouped_weight=True,
            mxfp8=mxfp8,
            fp32_accum_rs=fp32_accum_rs,
        )
        egtp_group = pg_collection.expt_gtp_remat
        fc1_w = ddp_single.module.linear_fc1.weight
        fc2_w = ddp_single.module.linear_fc2.weight
        assert is_whole_matrix_single_grouped(fc1_w)
        assert is_whole_matrix_single_grouped(fc2_w)
        assert is_grouped_mxfp8tensor(fc1_w) == mxfp8
        assert is_grouped_mxfp8tensor(fc2_w) == mxfp8
        assert getattr(fc1_w, "_gtp_native_fp8", False) == mxfp8
        owned_k = num_experts // egtp_size
        assert fc1_w.shape == (owned_k, 128, 128)
        assert fc2_w.shape == (owned_k, 128, 128)
        assert fc1_w.gtp_owned_experts == (
            egtp_group.rank() * owned_k,
            (egtp_group.rank() + 1) * owned_k,
        )

        # Snapshot initial owned expert weights so we can compare against discrete whole_matrix.
        init_fc1 = (
            fc1_w.dequantize().clone() if mxfp8 else fc1_w.rowwise_data.view(fc1_w.shape).clone()
        )
        init_fc2 = (
            fc2_w.dequantize().clone() if mxfp8 else fc2_w.rowwise_data.view(fc2_w.shape).clone()
        )

        tokens_per_expert = torch.full((num_experts,), 32, dtype=torch.int64, device="cuda")
        total_tokens = int(tokens_per_expert.sum().item())
        permuted_probs = torch.ones((total_tokens,), dtype=torch.bfloat16, device="cuda")
        recipe = MXFP8BlockScaling() if mxfp8 else None
        gen = torch.Generator(device="cuda").manual_seed(42 + world.rank())
        step_inputs = [
            torch.randn((total_tokens, 128), dtype=torch.bfloat16, device="cuda", generator=gen)
            for _ in range(3)
        ]

        losses_single = []
        for x_in in step_inputs:
            opt_single.zero_grad()
            ddp_single.zero_grad_buffer()
            x = x_in.clone().requires_grad_(True)
            fp8_ctx = te.autocast(enabled=True, recipe=recipe) if mxfp8 else nullcontext()
            with fp8_ctx:
                out, _ = ddp_single(x, tokens_per_expert, permuted_probs)
            loss = (out.float() ** 2).mean()
            loss.backward()
            gtp.wait_for_gtp_grad_reduction_on_current_stream()
            ddp_single.finish_grad_sync()
            opt_single.step()
            assert torch.isfinite(loss)
            losses_single.append(loss.item())

        after_fc1 = (
            fc1_w.dequantize().clone() if mxfp8 else fc1_w.rowwise_data.view(fc1_w.shape).clone()
        )
        assert not torch.equal(
            init_fc1, after_fc1
        ), "AdamW step did not update single-grouped weight"
        assert torch.isfinite(after_fc1).all()

        # Check distributed checkpointing sharded_state_dict through apply_factories / merges.
        ckpt_metadata = {
            "dp_cp_group": pg_collection.dp_cp,
            "distrib_optim_sharding_type": "fully_reshardable",
        }
        sharded_sd = ddp_single.module.sharded_state_dict(prefix="experts.", metadata=ckpt_metadata)
        assert "experts.linear_fc1.weight" in sharded_sd
        factory = sharded_sd["experts.linear_fc1.weight"]
        built_sd = {"experts.linear_fc1.weight": factory}
        apply_factories(built_sd)
        expanded = built_sd["experts.linear_fc1.weight"]
        assert len(expanded) == owned_k

        opt_sd = opt_single.sharded_state_dict(sharded_sd, metadata=ckpt_metadata)
        apply_factories(opt_sd)

        # Compare against discrete whole_matrix starting from the exact same owned expert weights.
        del opt_single, ddp_single
        gtp.reset_gtp_state()
        gtp._GTP_PARAMS.clear()
        _, pg_collection, ddp_disc, opt_disc = _build_expert_mlp_and_optimizer(
            egtp_size=egtp_size,
            num_experts=num_experts,
            single_grouped_weight=False,
            mxfp8=mxfp8,
            fp32_accum_rs=fp32_accum_rs,
        )
        owned_start = pg_collection.expt_gtp_remat.rank() * owned_k
        with torch.no_grad():
            for local_i in range(owned_k):
                w1 = getattr(ddp_disc.module.linear_fc1, f"weight{owned_start + local_i}")
                w2 = getattr(ddp_disc.module.linear_fc2, f"weight{owned_start + local_i}")
                w1.copy_(init_fc1[local_i])
                w2.copy_(init_fc2[local_i])
        opt_disc.reload_model_params()

        losses_disc = []
        for x_in in step_inputs:
            opt_disc.zero_grad()
            ddp_disc.zero_grad_buffer()
            x = x_in.clone().requires_grad_(True)
            fp8_ctx = te.autocast(enabled=True, recipe=recipe) if mxfp8 else nullcontext()
            with fp8_ctx:
                out, _ = ddp_disc(x, tokens_per_expert, permuted_probs)
            loss = (out.float() ** 2).mean()
            loss.backward()
            gtp.wait_for_gtp_grad_reduction_on_current_stream()
            ddp_disc.finish_grad_sync()
            opt_disc.step()
            losses_disc.append(loss.item())

        tol = 5e-2 if mxfp8 else 0.0
        for step_idx, (ls, ld) in enumerate(zip(losses_single, losses_disc)):
            rel = abs(ls - ld) / max(abs(ld), 1e-6)
            assert rel <= tol, (
                f"Step {step_idx} loss mismatch (mxfp8={mxfp8}, fp32_accum_rs={fp32_accum_rs}): "
                f"single={ls:.6f} vs discrete={ld:.6f} (rel={rel:.6e})"
            )
        torch.distributed.barrier()
    finally:
        gtp.reset_gtp_state()
        gtp._GTP_PARAMS.clear()
        parallel_state.destroy_model_parallel()
        parallel_state.initialize_model_parallel()
