# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Regression tests for SharedExpertMLP FP8 quantizer & TP setup under overlap (#1863)."""

import os
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F

from megatron.core import parallel_state
from megatron.core.extensions.transformer_engine import (
    HAVE_TE,
    TEColumnParallelLinear,
    TERowParallelLinear,
    te_explicit_tp_comm_context,
)
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.mlp import MLPSubmodules
from megatron.core.transformer.moe.shared_experts import SharedExpertMLP
from megatron.core.transformer.transformer_config import TransformerConfig


def _ensure_distributed() -> int:
    """Initialize the default NCCL process group if needed and return world size."""
    if not dist.is_initialized():
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
    return dist.get_world_size()


if HAVE_TE:
    import transformer_engine as te
    from transformer_engine.common.recipe import Float8CurrentScaling
else:
    te = None
    Float8CurrentScaling = None


def _build_config(
    tp_size: int,
    *,
    overlap: bool,
    fp8: str | None = "e4m3",
    fp8_recipe: str = "tensorwise",
    fp8_param: bool = True,
    sequence_parallel: bool = True,
) -> TransformerConfig:
    """Create a minimal TransformerConfig for SharedExpertMLP tests."""
    return TransformerConfig(
        num_layers=1,
        hidden_size=256,
        ffn_hidden_size=1024,
        num_attention_heads=max(8, tp_size),
        tensor_model_parallel_size=tp_size,
        sequence_parallel=sequence_parallel and tp_size > 1,
        bf16=True,
        params_dtype=torch.bfloat16,
        add_bias_linear=False,
        gated_linear_unit=True,
        activation_func=F.silu,
        fp8=fp8,
        fp8_recipe=fp8_recipe,
        fp8_param=fp8_param,
        moe_shared_expert_intermediate_size=1024,
        moe_shared_expert_overlap=overlap,
    )


class _DummyBlockwiseLinear(torch.nn.Module):
    """Minimal TE-like linear stub simulating TE >= 2.8 blockwise FP8 quantizer flags."""

    def __init__(self, parallel_mode: str, tp_group):
        super().__init__()
        self.parallel_mode = parallel_mode
        self.sequence_parallel = True
        self.ub_overlap_rs_fprop = True
        self.ub_overlap_ag_dgrad = True
        self.ub_overlap_ag_fprop = True
        self.ub_overlap_rs_dgrad = True
        self.ub_bulk_dgrad = True
        self.ub_bulk_wgrad = True
        self.bi_tp_reduce_by_caller = False
        self.weight = torch.nn.Parameter(torch.empty(16, 16))
        fwd_q = SimpleNamespace(
            all_gather_usage=(parallel_mode == "column"),
            with_amax_reduction=(parallel_mode == "column"),
            amax_reduction_group=tp_group if parallel_mode == "column" else None,
        )
        bwd_q = SimpleNamespace(
            all_gather_usage=(parallel_mode == "row"),
            with_amax_reduction=(parallel_mode == "row"),
            amax_reduction_group=tp_group if parallel_mode == "row" else None,
        )
        self.quantizers = {"scaling_fwd": [fwd_q], "scaling_bwd": [bwd_q]}

    def forward(self, hidden_states):
        """Return hidden_states unchanged."""
        return hidden_states, None


@pytest.mark.skipif(
    not HAVE_TE or not torch.cuda.is_available(), reason="Transformer Engine and CUDA are required"
)
def test_shared_expert_overlap_fp8_quantizers_metadata_and_parity():
    """SharedExpertMLP with overlap and fp8_param must not enable TP/SP quantizers."""
    world_size = _ensure_distributed()
    tp_size = min(world_size, 8)
    parallel_state.destroy_model_parallel()
    parallel_state.initialize_model_parallel(tensor_model_parallel_size=tp_size)
    try:
        model_parallel_cuda_manual_seed(123)
        pg = ProcessGroupCollection.use_mpu_process_groups()
        submodules = MLPSubmodules(
            linear_fc1=TEColumnParallelLinear, linear_fc2=TERowParallelLinear
        )
        recipe = Float8CurrentScaling()

        cfg_overlap = _build_config(tp_size, overlap=True)
        cfg_ref = _build_config(tp_size, overlap=False)

        with te.pytorch.fp8_model_init(enabled=True, recipe=recipe):
            se_overlap = SharedExpertMLP(
                cfg_overlap, submodules, gate=False, pg_collection=pg
            ).cuda()

        # Verify TE linear layers initialized cleanly with TP/SP comms and quantizer hooks off.
        for linear in (se_overlap.linear_fc1, se_overlap.linear_fc2):
            assert linear.parallel_mode is None
            assert not linear.sequence_parallel
            assert not linear.ub_overlap_ag_fprop
            assert not linear.ub_overlap_rs_fprop
            assert not linear.ub_overlap_ag_dgrad
            assert not linear.ub_overlap_rs_dgrad
            assert not getattr(linear, "ub_bulk_dgrad", False)
            assert not getattr(linear, "ub_bulk_wgrad", False)
            assert linear.bi_tp_reduce_by_caller is True

        fc1_fwd_q = se_overlap.linear_fc1.quantizers["scaling_fwd"][0]
        fc2_bwd_q = se_overlap.linear_fc2.quantizers["scaling_bwd"][0]
        assert not getattr(fc1_fwd_q, "all_gather_usage", False)
        assert not getattr(fc1_fwd_q, "with_amax_reduction", False)
        assert getattr(fc1_fwd_q, "amax_reduction_group", None) is None
        assert not getattr(fc2_bwd_q, "all_gather_usage", False)
        assert not getattr(fc2_bwd_q, "with_amax_reduction", False)
        assert getattr(fc2_bwd_q, "amax_reduction_group", None) is None

        # Verify TP parameter metadata is preserved at init and across reset_parameters().
        for linear, expected_dim, expected_stride in (
            (se_overlap.linear_fc1, 0, 2),
            (se_overlap.linear_fc2, 1, 1),
        ):
            assert getattr(linear.weight, "tensor_model_parallel", False) is True
            assert getattr(linear.weight, "partition_dim", None) == expected_dim
            assert getattr(linear.weight, "partition_stride", None) == expected_stride
            assert getattr(linear.weight, "allreduce", False) is True

        se_overlap.linear_fc2.reset_parameters()
        assert getattr(se_overlap.linear_fc2.weight, "tensor_model_parallel", False) is True
        assert getattr(se_overlap.linear_fc2.weight, "partition_dim", None) == 1
        assert getattr(se_overlap.linear_fc2.weight, "partition_stride", None) == 1

        # Build non-overlapped reference with identical weights and check sharded_state_dict + parity.
        model_parallel_cuda_manual_seed(456)
        with te.pytorch.fp8_model_init(enabled=True, recipe=recipe):
            se_ref = SharedExpertMLP(cfg_ref, submodules, gate=False, pg_collection=pg).cuda()

        with torch.no_grad():
            se_overlap.linear_fc1.weight.copy_(se_ref.linear_fc1.weight)
            se_overlap.linear_fc2.weight.copy_(se_ref.linear_fc2.weight)

        sd_meta = {"dp_cp_group": pg.dp_cp}
        sd_overlap = se_overlap.sharded_state_dict(metadata=sd_meta)
        sd_ref = se_ref.sharded_state_dict(metadata=sd_meta)
        assert set(sd_overlap.keys()) == set(sd_ref.keys())
        for key in ("linear_fc1.weight", "linear_fc2.weight"):
            entry_o, entry_r = sd_overlap[key], sd_ref[key]
            assert type(entry_o) is type(entry_r)
            assert entry_o.replica_id == entry_r.replica_id
            if hasattr(entry_o, "build"):
                built_o, built_r = entry_o.build(), entry_r.build()
                assert len(built_o) == len(built_r)
                for st_o, st_r in zip(built_o, built_r):
                    assert st_o.global_shape == st_r.global_shape
                    assert st_o.global_offset == st_r.global_offset
            else:
                assert entry_o.global_shape == entry_r.global_shape
                assert entry_o.global_offset == entry_r.global_offset

        torch.manual_seed(789 + torch.distributed.get_rank())
        x_base = torch.randn(16, 2, 256, device="cuda", dtype=torch.bfloat16)
        x_overlap = x_base.detach().clone().requires_grad_(True)
        x_ref = x_base.detach().clone().requires_grad_(True)

        with te.pytorch.fp8_autocast(enabled=True, fp8_recipe=recipe):
            se_overlap.pre_forward_comm(x_overlap)
            se_overlap.linear_fc1_forward_and_act()
            se_overlap.linear_fc2_forward()
            se_overlap.post_forward_comm()
            out_overlap = se_overlap.get_output()

            out_ref = se_ref(x_ref)

        grad_out = torch.randn_like(out_overlap)
        out_overlap.backward(grad_out)
        out_ref.backward(grad_out)
        torch.cuda.synchronize()

        torch.testing.assert_close(out_overlap, out_ref, rtol=1e-2, atol=2e-2)
        torch.testing.assert_close(x_overlap.grad, x_ref.grad, rtol=2e-2, atol=5e-2)
        torch.testing.assert_close(
            se_overlap.linear_fc1.weight.grad, se_ref.linear_fc1.weight.grad, rtol=2e-2, atol=5e-2
        )
        torch.testing.assert_close(
            se_overlap.linear_fc2.weight.grad, se_ref.linear_fc2.weight.grad, rtol=2e-2, atol=5e-2
        )
    finally:
        parallel_state.destroy_model_parallel()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_shared_expert_overlap_clears_custom_te_blockwise_quantizers():
    """Custom TE linear wrappers not using TELinear must also have TP quantizer flags cleared."""
    world_size = _ensure_distributed()
    tp_size = min(world_size, 2)
    parallel_state.destroy_model_parallel()
    parallel_state.initialize_model_parallel(tensor_model_parallel_size=tp_size)
    try:
        pg = ProcessGroupCollection.use_mpu_process_groups()
        cfg = _build_config(tp_size, overlap=True, fp8=None, fp8_param=False)
        submodules = MLPSubmodules(
            linear_fc1=lambda *args, **kwargs: _DummyBlockwiseLinear("column", pg.tp),
            linear_fc2=lambda *args, **kwargs: _DummyBlockwiseLinear("row", pg.tp),
        )
        se = SharedExpertMLP(cfg, submodules, gate=False, pg_collection=pg)

        for linear in (se.linear_fc1, se.linear_fc2):
            assert linear.parallel_mode is None
            assert linear.sequence_parallel is False
            assert linear.ub_overlap_rs_fprop is False
            assert linear.ub_overlap_ag_dgrad is False
            assert linear.ub_overlap_ag_fprop is False
            assert linear.ub_overlap_rs_dgrad is False
            assert linear.ub_bulk_dgrad is False
            assert linear.ub_bulk_wgrad is False
            assert linear.bi_tp_reduce_by_caller is True

        fc1_q = se.linear_fc1.quantizers["scaling_fwd"][0]
        fc2_q = se.linear_fc2.quantizers["scaling_bwd"][0]
        assert fc1_q.all_gather_usage is False
        assert fc1_q.with_amax_reduction is False
        assert fc1_q.amax_reduction_group is None
        assert fc2_q.all_gather_usage is False
        assert fc2_q.with_amax_reduction is False
        assert fc2_q.amax_reduction_group is None
    finally:
        parallel_state.destroy_model_parallel()


@pytest.mark.skipif(
    not HAVE_TE or not torch.cuda.is_available(), reason="Transformer Engine and CUDA are required"
)
def test_te_explicit_tp_comm_context_resets_on_exception():
    """An exception inside te_explicit_tp_comm_context must restore default TELinear behavior."""
    world_size = _ensure_distributed()
    tp_size = min(world_size, 2)
    parallel_state.destroy_model_parallel()
    parallel_state.initialize_model_parallel(tensor_model_parallel_size=tp_size)
    try:
        model_parallel_cuda_manual_seed(42)
        pg = ProcessGroupCollection.use_mpu_process_groups()
        cfg = _build_config(tp_size, overlap=False, fp8=None, fp8_param=False)

        with pytest.raises(RuntimeError, match="boom"):
            with te_explicit_tp_comm_context():
                raise RuntimeError("boom")

        linear = TEColumnParallelLinear(
            64,
            128,
            config=cfg,
            init_method=cfg.init_method,
            gather_output=False,
            bias=False,
            skip_bias_add=True,
            is_expert=False,
            tp_group=pg.tp,
            pg_collection=pg,
        )
        assert linear.parallel_mode == "column"
        assert linear.bi_tp_reduce_by_caller is False
    finally:
        parallel_state.destroy_model_parallel()
