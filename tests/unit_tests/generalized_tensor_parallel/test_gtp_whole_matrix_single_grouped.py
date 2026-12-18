# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Tests for moe_single_grouped_weight + whole_matrix GTP storage with AdamW and BF16/MXFP8."""

from types import SimpleNamespace

from contextlib import nullcontext

import pytest
import torch
import transformer_engine.pytorch as te
from transformer_engine.common.recipe import MXFP8BlockScaling

from megatron.core import parallel_state
from megatron.core.distributed import DistributedDataParallel, DistributedDataParallelConfig
from megatron.core.extensions.transformer_engine import (
    TEColumnParallelGroupedLinear,
    TERowParallelGroupedLinear,
)
from megatron.core.fp8_utils import is_grouped_mxfp8tensor
from megatron.core.optimizer import OptimizerConfig, get_megatron_optimizer
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel import generalized_tensor_parallelism as gtp
from megatron.core.tensor_parallel.gtp_whole_matrix import is_whole_matrix_single_grouped
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.enums import AttnBackend
from megatron.core.transformer.mlp import MLPSubmodules
from megatron.core.transformer.moe.experts import TEGroupedMLP
from megatron.core.transformer.transformer_config import TransformerConfig
from tests.unit_tests.generalized_tensor_parallel.gtp_test_utils import (  # noqa: F401
    _torchrun_dist_init,
    reset_gtp_globals,
)


def _make_config(
    *,
    egtp_size: int = 2,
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
        num_moe_experts=4,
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
        expert_gtp_weight_remat_size=egtp_size,
        expert_gtp_storage_placement=storage_placement,
        use_transformer_engine_op_fuser=op_fuser,
        attention_backend=AttnBackend.unfused,
    )
    if mxfp8:
        kwargs.update(
            fp8="e4m3",
            fp8_recipe="mxfp8",
            fp8_param=True,
        )
    return TransformerConfig(**kwargs)


def test_config_validation_single_grouped_whole_matrix():
    cfg = _make_config(egtp_size=2, single_grouped_weight=True, storage_placement="whole_matrix")
    assert cfg.moe_single_grouped_weight
    assert cfg.expert_gtp_storage_placement == "whole_matrix"

    with pytest.raises(ValueError, match="whole_matrix"):
        _make_config(egtp_size=2, single_grouped_weight=True, storage_placement="row_shard")

    with pytest.raises(ValueError, match="use_transformer_engine_op_fuser=False"):
        _make_config(
            egtp_size=2,
            single_grouped_weight=True,
            storage_placement="whole_matrix",
            op_fuser=True,
        )

    with pytest.raises(ValueError, match="bias-free"):
        _make_config(
            egtp_size=2,
            single_grouped_weight=True,
            storage_placement="whole_matrix",
            single_grouped_bias=True,
        )


def _make_pg_collection(group):
    single_rank_group = torch.distributed.new_group([group.rank()])
    return ProcessGroupCollection(
        tp=single_rank_group,
        pp=single_rank_group,
        cp=single_rank_group,
        dp=group,
        dp_cp=group,
        ep=single_rank_group,
        expt_tp=single_rank_group,
        expt_dp=single_rank_group,
        expt_dp_gtp_remat=group,
        gtp_remat=single_rank_group,
        expt_gtp_remat=group,
        intra_dp_cp=group,
        intra_expt_dp=single_rank_group,
    )


def _build_expert_mlp_and_optimizer(
    *,
    single_grouped_weight: bool,
    mxfp8: bool,
    group,
    fp32_accum_rs: bool = False,
):
    gtp._destroy_gtp_state()
    parallel_state.destroy_model_parallel()
    parallel_state.initialize_model_parallel(
        tensor_model_parallel_size=1,
        pipeline_model_parallel_size=1,
        expert_model_parallel_size=1,
        expert_tensor_parallel_size=1,
        expert_gtp_remat_size=group.size(),
    )
    gtp.configure_gtp_remat_from_recipe(
        fp8=mxfp8,
        fp8_recipe="mxfp8" if mxfp8 else None,
        reduce_scatter_with_fp32_accumulation=fp32_accum_rs,
    )
    config = _make_config(
        egtp_size=group.size(),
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
                linear_fc1=TEColumnParallelGroupedLinear,
                linear_fc2=TERowParallelGroupedLinear,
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
        config=config,
        ddp_config=ddp_config,
        module=mlp,
        pg_collection=pg_collection,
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
@pytest.mark.parametrize("mxfp8", [False, True])
def test_single_grouped_whole_matrix_adamw_train_step_parity(mxfp8, fp32_accum_rs):
    group = torch.distributed.group.WORLD
    if group.size() < 2 or 4 % group.size() != 0:
        pytest.skip("requires world size dividing 4 experts (>= 2)")

    _, _, ddp_single, opt_single = _build_expert_mlp_and_optimizer(
        single_grouped_weight=True,
        mxfp8=mxfp8,
        group=group,
        fp32_accum_rs=fp32_accum_rs,
    )
    fc1_w = ddp_single.module.linear_fc1.weight
    fc2_w = ddp_single.module.linear_fc2.weight
    assert is_whole_matrix_single_grouped(fc1_w)
    assert is_whole_matrix_single_grouped(fc2_w)
    assert is_grouped_mxfp8tensor(fc1_w) == mxfp8
    assert is_grouped_mxfp8tensor(fc2_w) == mxfp8
    assert getattr(fc1_w, "_gtp_native_fp8", False) == mxfp8
    owned_k = 4 // group.size()
    assert fc1_w.shape == (owned_k, 128, 128)
    assert fc2_w.shape == (owned_k, 128, 128)
    assert fc1_w.gtp_owned_experts == (group.rank() * owned_k, (group.rank() + 1) * owned_k)

    # Snapshot initial owned expert weights so we can compare against discrete whole_matrix.
    init_fc1 = (
        fc1_w.dequantize().clone() if mxfp8 else fc1_w.rowwise_data.view(fc1_w.shape).clone()
    )
    init_fc2 = (
        fc2_w.dequantize().clone() if mxfp8 else fc2_w.rowwise_data.view(fc2_w.shape).clone()
    )

    tokens_per_expert = torch.tensor([32, 32, 32, 32], dtype=torch.int64, device="cuda")
    permuted_probs = torch.ones((128,), dtype=torch.bfloat16, device="cuda")
    recipe = MXFP8BlockScaling() if mxfp8 else None
    gen = torch.Generator(device="cuda").manual_seed(42 + group.rank())
    step_inputs = [
        torch.randn((128, 128), dtype=torch.bfloat16, device="cuda", generator=gen)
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
    assert not torch.equal(init_fc1, after_fc1), "AdamW step did not update single-grouped weight"
    assert torch.isfinite(after_fc1).all()

    # Check distributed checkpointing sharded_state_dict structure.
    sharded_sd = ddp_single.module.sharded_state_dict(
        prefix="experts.", metadata={"dp_cp_group": group}
    )
    assert "experts.linear_fc1.weight" in sharded_sd
    factory = sharded_sd["experts.linear_fc1.weight"]
    expanded = factory.build_fn(fc1_w)
    assert len(expanded) == owned_k
    flat_opt_state = torch.arange(fc1_w.numel(), dtype=torch.float32, device="cuda")
    expanded_opt = factory.build_fn(flat_opt_state)
    assert len(expanded_opt) == owned_k
    merged_opt = factory.merge_fn({k: v.data for k, v in expanded_opt.items()})
    torch.testing.assert_close(merged_opt, flat_opt_state, rtol=0, atol=0)

    # Compare against discrete whole_matrix starting from the exact same owned expert weights.
    del opt_single, ddp_single
    gtp.reset_gtp_state()
    gtp._GTP_PARAMS.clear()
    _, _, ddp_disc, opt_disc = _build_expert_mlp_and_optimizer(
        single_grouped_weight=False,
        mxfp8=mxfp8,
        group=group,
        fp32_accum_rs=fp32_accum_rs,
    )
    owned_start = group.rank() * owned_k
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

    if group.rank() == 0:
        print(
            f"[mxfp8={mxfp8}, fp32_accum_rs={fp32_accum_rs}] "
            f"losses_single={losses_single} losses_disc={losses_disc}",
            flush=True,
        )
    tol = 5e-2 if mxfp8 else 0.0
    for step_idx, (ls, ld) in enumerate(zip(losses_single, losses_disc)):
        rel = abs(ls - ld) / max(abs(ld), 1e-6)
        assert rel <= tol, (
            f"Step {step_idx} loss mismatch (mxfp8={mxfp8}, fp32_accum_rs={fp32_accum_rs}): "
            f"single={ls:.6f} vs discrete={ld:.6f} (rel={rel:.6e})"
        )
    torch.distributed.barrier()


if __name__ == "__main__":
    import os

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    torch.distributed.init_process_group(backend="nccl")
    try:
        test_config_validation_single_grouped_whole_matrix()
        for use_mxfp8 in (False, True):
            for fp32_accum in (False, True):
                gtp.reset_gtp_state()
                gtp._GTP_PARAMS.clear()
                test_single_grouped_whole_matrix_adamw_train_step_parity(use_mxfp8, fp32_accum)
                if torch.distributed.get_rank() == 0:
                    print(
                        f"PASS: single_grouped_whole_matrix AdamW mxfp8={use_mxfp8} "
                        f"fp32_accum_rs={fp32_accum}",
                        flush=True,
                    )
    finally:
        torch.distributed.destroy_process_group()
