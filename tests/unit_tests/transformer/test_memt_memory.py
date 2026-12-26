# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Unit tests for MemT-1.0-Pro native memory block, kernels, parallelism, and checkpointing."""

from __future__ import annotations

import copy
import importlib
from pathlib import Path
from typing import Literal

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F

from megatron.core import dist_checkpointing, parallel_state
from megatron.core.extensions.thd_cp_reorder_cache import (
    compute_thd_reorder_indices_after_attn,
    compute_thd_reorder_indices_before_attn,
    disable_thd_cp_reorder_cache,
    enable_thd_cp_reorder_cache,
    get_thd_cp_reorder_cache_stats,
)
from megatron.core.models.hybrid.hybrid_layer_specs import memt_hybrid_stack_spec
from megatron.core.models.hybrid.hybrid_model import HybridModel
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.pipeline_parallel.p2p_communication import P2PCommunicator
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer import TransformerConfig
from megatron.core.transformer.memt import (
    MemTConfig,
    MemTMemoryBlock,
    build_fixed_token_layout,
    build_sbhd_layout,
    freeze_backbone_except_memt,
    get_memt_param_groups,
    iter_memt_blocks,
    load_memt_delta_checkpoint,
    save_memt_delta_checkpoint,
    seed_all_memt_from_backbone,
)
from megatron.core.transformer.memt.kernels import (
    gdn2_sequential_step,
    gdn2_wy_transition,
    memt_memory_scan_reference,
    memt_memory_scan_triton,
    triton_available,
)
from megatron.core.transformer.module import convert_module_to_dtype_except_fp32_marked
from tests.unit_tests.test_utilities import Utils


def _make_base_config(
    *,
    num_layers: int = 2,
    hidden_size: int = 256,
    num_attention_heads: int = 4,
    num_query_groups: int = 2,
    kv_channels: int = 64,
    hybrid_layer_pattern: str = "M*",
    memt: MemTConfig | None = None,
    cp_size: int = 1,
    pp_size: int = 1,
    ep_size: int = 1,
    num_moe_experts: int | None = None,
    recompute_granularity: str | None = None,
    recompute_method: str | None = None,
    recompute_num_layers: int | None = None,
    use_gloo_p2p_shapes: bool = False,
) -> TransformerConfig:
    return TransformerConfig(
        num_layers=num_layers,
        hidden_size=hidden_size,
        ffn_hidden_size=hidden_size * 2,
        num_attention_heads=num_attention_heads,
        num_query_groups=num_query_groups,
        kv_channels=kv_channels,
        normalization="RMSNorm",
        activation_func=F.silu,
        bf16=True,
        params_dtype=torch.bfloat16,
        pipeline_dtype=torch.bfloat16,
        add_bias_linear=False,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        is_hybrid_model=True,
        hybrid_layer_pattern=hybrid_layer_pattern,
        mamba_state_dim=16,
        mamba_head_dim=32,
        mamba_num_groups=2,
        mamba_num_heads=16,
        context_parallel_size=cp_size,
        pipeline_model_parallel_size=pp_size,
        expert_model_parallel_size=ep_size,
        num_moe_experts=num_moe_experts,
        moe_router_topk=2 if num_moe_experts is not None else 2,
        moe_token_dispatcher_type="alltoall",
        variable_seq_lengths=True,
        recompute_granularity=recompute_granularity,
        recompute_method=recompute_method,
        recompute_num_layers=recompute_num_layers,
        use_gloo_p2p_shapes=use_gloo_p2p_shapes,
        memt=memt,
    )


def _build_pg_collection() -> ProcessGroupCollection:
    return ProcessGroupCollection.use_mpu_process_groups()


# ---------------------------------------------------------------------------
# 1. Negative config validation tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        {"gdn_version": "unknown"},
        {"head_mode": "invalid"},
        {"num_kv_heads": 0},
        {"num_kv_heads": -2},
        {"erase_gate_rank": -1},
        {"write_gate_rank": -4},
        {"decay_gate_rank": -1},
        {"output_gate_rank": -1},
        {"output_gate_bias": False, "output_gate_bias_init": 0.5},
        {"output_gate_softcap_limit": 0.0},
        {"output_gate_softcap_limit": -1.0},
        {"min_half_life_steps": 0.0},
        {"min_half_life_steps": 1024.0, "max_half_life_steps": 128.0},
        {"min_decay_scale": 0.0},
        {"min_decay_scale": 2.0, "max_decay_scale": 1.0},
        {"fusion_mode": "unsupported"},
        {"update_mode": "turn"},
        {"commit_policy": "dynamic"},
        {"chunk_tokens": 0},
        {"tail_policy": "pad"},
        {"sub_chunk_tokens": 0},
        {"kernel_backend": "cuda_custom"},
        {"triton_precision": "fp8"},
        {"layer_ids": (1, 1)},
        {"layer_ids": (-1,)},
        {"rms_norm_eps": 0.0},
    ],
)
def test_config_validation_rejects_invalid_values(kwargs):
    """Invalid MemTConfig options must fail fast with ValueError."""
    with pytest.raises(ValueError):
        MemTConfig(**kwargs)


def test_config_resolve_num_kv_heads_rejects_non_divisor():
    """num_kv_heads must divide num_attention_heads."""
    cfg = MemTConfig(enabled=True, num_kv_heads=3)
    with pytest.raises(ValueError):
        cfg.resolve_num_kv_heads(num_attention_heads=8, num_query_groups=2)


# ---------------------------------------------------------------------------
# 2. Fixed-token chunking layout tests
# ---------------------------------------------------------------------------


def test_fixed_token_layout_commit_and_drop_tail():
    """fixed_tokens_v1 preserves sample boundaries and honors tail_policy."""
    sample_offsets = [0, 100, 196]
    layout_commit = build_fixed_token_layout(sample_offsets, chunk_tokens=64, tail_policy="commit")
    assert layout_commit.turn_offsets.tolist() == [0, 64, 100, 164, 196]
    assert layout_commit.commit_mask.tolist() == [True, True, True, True]
    assert layout_commit.max_turn_tokens == 64

    layout_drop = build_fixed_token_layout(sample_offsets, chunk_tokens=64, tail_policy="drop")
    assert layout_drop.turn_offsets.tolist() == [0, 64, 100, 164, 196]
    assert layout_drop.commit_mask.tolist() == [True, False, True, False]

    sbhd = build_sbhd_layout(seq_len=96, batch_size=2, chunk_tokens=64, tail_policy="drop")
    assert sbhd.sample_offsets.tolist() == [0, 96, 192]
    assert sbhd.turn_offsets.tolist() == [0, 64, 96, 160, 192]
    assert sbhd.commit_mask.tolist() == [True, False, True, False]


# ---------------------------------------------------------------------------
# 3. Kernel numerical parity: Per-token oracle vs WY reference vs Triton scan
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("stable_mode", [True, False])
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("tail_policy", ["commit", "drop"])
def test_triton_vs_reference_forward_and_backward_parity(
    stable_mode: bool, head_dim: int, tail_policy: Literal["commit", "drop"]
):
    """Triton WY scan must match PyTorch reference in forward, final state, and all gradients."""
    assert triton_available(torch.device("cuda")), "Triton CUDA kernel required on GPU."
    torch.manual_seed(42)
    device = torch.device("cuda")
    num_q_heads = 4
    num_kv_heads = 2
    chunk_tokens = 64
    sample_offsets = torch.tensor([0, 192, 320, 416], dtype=torch.int32, device=device)
    layout = build_fixed_token_layout(
        sample_offsets, chunk_tokens=chunk_tokens, tail_policy=tail_policy, device=device
    )
    total_tokens = layout.total_tokens
    scale = head_dim**-0.5

    # Run oracle and IEEE-precision Triton vs reference with TF32 disabled so both sides use
    # exact IEEE FP32 matmuls.
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        # First verify WY transition matches literal sequential oracle on one sample chunk.
        k_oracle = F.normalize(torch.randn(2, 48, head_dim, device=device), dim=-1)
        u_oracle = torch.randn(2, 48, head_dim, device=device) * 0.2
        b_oracle = (
            None if stable_mode else torch.sigmoid(torch.randn(2, 48, head_dim, device=device))
        )
        g_oracle = -0.02 * F.softplus(torch.randn(2, 48, head_dim, device=device))
        m0_oracle = torch.randn(2, head_dim, head_dim, device=device) * 0.1
        m_seq = gdn2_sequential_step(m0_oracle, k_oracle, u_oracle, b_oracle, g_oracle)
        m_wy = gdn2_wy_transition(
            m0_oracle, k_oracle, u_oracle, b_oracle, g_oracle, sub_chunk_size=16
        )
        assert (m_seq - m_wy).abs().max().item() < 1e-5

        # Prepare paired inputs for reference vs Triton scan (ieee precision for strict parity).
        def make_inputs():
            q = F.normalize(
                torch.randn(1, total_tokens, num_q_heads, head_dim, device=device), dim=-1
            ).requires_grad_(True)
            k = F.normalize(
                torch.randn(1, total_tokens, num_kv_heads, head_dim, device=device), dim=-1
            ).requires_grad_(True)
            v = (
                torch.randn(1, total_tokens, num_kv_heads, head_dim, device=device) * 0.25
            ).requires_grad_(True)
            g = (
                -0.01
                * F.softplus(torch.randn(1, total_tokens, num_kv_heads, head_dim, device=device))
            ).requires_grad_(True)
            w = torch.sigmoid(
                torch.randn(1, total_tokens, num_kv_heads, head_dim, device=device)
            ).requires_grad_(True)
            b = (
                None
                if stable_mode
                else torch.sigmoid(
                    torch.randn(1, total_tokens, num_kv_heads, head_dim, device=device)
                ).requires_grad_(True)
            )
            m0 = (
                torch.randn(3, num_kv_heads, head_dim, head_dim, device=device) * 0.1
            ).requires_grad_(True)
            return q, k, v, g, b, w, m0

        q_ref, k_ref, v_ref, g_ref, b_ref, w_ref, m0_ref = make_inputs()
        q_tri = q_ref.detach().clone().requires_grad_(True)
        k_tri = k_ref.detach().clone().requires_grad_(True)
        v_tri = v_ref.detach().clone().requires_grad_(True)
        g_tri = g_ref.detach().clone().requires_grad_(True)
        w_tri = w_ref.detach().clone().requires_grad_(True)
        b_tri = None if b_ref is None else b_ref.detach().clone().requires_grad_(True)
        m0_tri = m0_ref.detach().clone().requires_grad_(True)

        out_ref, fin_ref = memt_memory_scan_reference(
            q_ref,
            k_ref,
            v_ref,
            g_ref,
            b_ref,
            w_ref,
            sample_offsets=layout.sample_offsets,
            turn_offsets=layout.turn_offsets,
            commit_mask=layout.commit_mask,
            scale=scale,
            initial_state=m0_ref,
            output_final_state=True,
            sub_chunk_size=32,
        )
        out_tri, fin_tri = memt_memory_scan_triton(
            q_tri,
            k_tri,
            v_tri,
            g_tri,
            b_tri,
            w_tri,
            sample_offsets=layout.sample_offsets,
            turn_offsets=layout.turn_offsets,
            commit_mask=layout.commit_mask,
            scale=scale,
            initial_state=m0_tri,
            output_final_state=True,
            sub_chunk_size=32,
            precision="ieee",
        )

        assert fin_ref is not None and fin_tri is not None
        fwd_err = (out_ref - out_tri).abs().max().item()
        fin_err = (fin_ref - fin_tri).abs().max().item()
        assert fwd_err < 1e-4, f"Forward readout mismatch: {fwd_err}"
        assert fin_err < 1e-4, f"Final state mismatch: {fin_err}"

        grad_out = torch.randn_like(out_ref)
        grad_fin = torch.randn_like(fin_ref) * 0.1
        (out_ref * grad_out).sum().add((fin_ref * grad_fin).sum()).backward()
        (out_tri * grad_out).sum().add((fin_tri * grad_fin).sum()).backward()

        pairs = [
            ("dq", q_ref.grad, q_tri.grad),
            ("dk", k_ref.grad, k_tri.grad),
            ("dv", v_ref.grad, v_tri.grad),
            ("dg", g_ref.grad, g_tri.grad),
            ("dw", w_ref.grad, w_tri.grad),
            ("dm0", m0_ref.grad, m0_tri.grad),
        ]
        if b_ref is not None and b_tri is not None:
            pairs.append(("db", b_ref.grad, b_tri.grad))
        max_bwd_err = 0.0
        for name, gr, gt in pairs:
            err = (gr - gt).abs().max().item()
            max_bwd_err = max(max_bwd_err, err)
            assert err < 5e-4, f"Backward gradient {name} mismatch: {err}"
        if not dist.is_initialized() or dist.get_rank() == 0:
            print(
                f"TRITON_VS_REF(stable={stable_mode}, d={head_dim}, tail={tail_policy}): "
                f"fwd_max={fwd_err:.2e} fin_max={fin_err:.2e} bwd_max={max_bwd_err:.2e}",
                flush=True,
            )
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32


# ---------------------------------------------------------------------------
# 4. MemTMemoryBlock forward/backward & gradient health
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("gdn_version", ["stable_gdn2", "gdn2"])
@pytest.mark.parametrize("fusion_mode", ["attn_gate_mem_norm", "learnable_gate"])
@pytest.mark.parametrize("low_rank", [False, True])
def test_memt_block_forward_backward_finite_nonzero_grads(
    gdn_version: Literal["stable_gdn2", "gdn2"],
    fusion_mode: Literal["attn_gate_mem_norm", "learnable_gate"],
    low_rank: bool,
):
    """MemTMemoryBlock produces finite outputs and finite non-zero grads on every parameter."""
    torch.manual_seed(123)
    device = torch.device("cuda")
    memt_cfg = MemTConfig(
        enabled=True,
        gdn_version=gdn_version,
        stable_gdn2_sqrt_b=True,
        head_mode="mha",
        erase_gate_rank=64 if low_rank else 0,
        write_gate_rank=64 if low_rank else 0,
        decay_gate_rank=64 if low_rank else 0,
        output_gate_rank=64 if low_rank else 0,
        gate_latent_norm=low_rank,
        fusion_mode=fusion_mode,
        chunk_tokens=64,
        sub_chunk_tokens=32,
        kernel_backend="triton",
    )
    t_cfg = _make_base_config(memt=memt_cfg)
    block = MemTMemoryBlock(
        config=t_cfg,
        memt_config=memt_cfg,
        hidden_size=256,
        num_query_heads=4,
        num_kv_heads=4,
        head_dim=64,
    ).to(device=device, dtype=torch.bfloat16)

    layout = build_fixed_token_layout([0, 128, 256], chunk_tokens=64, device=device)
    hidden = torch.randn(1, 256, 256, device=device, dtype=torch.bfloat16, requires_grad=True)
    attn_out = torch.randn(1, 256, 256, device=device, dtype=torch.bfloat16, requires_grad=True)

    mem_out = block(
        hidden,
        sample_offsets=layout.sample_offsets,
        turn_offsets=layout.turn_offsets,
        commit_mask=layout.commit_mask,
        output_final_state=True,
    )
    fused = block.integrate(attn_out, mem_out)
    assert torch.isfinite(fused).all()
    assert mem_out.final_state is not None and torch.isfinite(mem_out.final_state).all()

    loss = fused.float().pow(2).mean()
    loss.backward()

    assert hidden.grad is not None and torch.isfinite(hidden.grad).all()
    assert attn_out.grad is not None and torch.isfinite(attn_out.grad).all()
    # Note: low-rank f_down is zero-initialized by design (so step-0 decay follows decay_bias),
    # which makes f_norm.weight.grad zero on step 0 until f_down receives its first update.
    for name, param in block.named_parameters():
        assert param.grad is not None, f"Missing gradient on {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite gradient on {name}"
        if name == "f_norm.weight" and low_rank:
            continue
        assert param.grad.abs().max().item() > 0.0, f"Zero gradient on {name}"

    if low_rank:
        with torch.no_grad():
            assert block.f_down is not None and block.f_down.weight.grad is not None
            block.f_down.weight.sub_(0.1 * block.f_down.weight.grad)
        block.zero_grad(set_to_none=True)
        mem_out_2 = block(
            hidden,
            sample_offsets=layout.sample_offsets,
            turn_offsets=layout.turn_offsets,
            commit_mask=layout.commit_mask,
            output_final_state=True,
        )
        block.integrate(attn_out, mem_out_2).float().pow(2).mean().backward()
        assert block.f_norm is not None and block.f_norm.weight.grad is not None
        assert block.f_norm.weight.grad.abs().max().item() > 0.0


# ---------------------------------------------------------------------------
# 5. Distributed tests (Empty memory parity, Freeze+Optimizer, CP=2, PP=2, Checkpoints)
# ---------------------------------------------------------------------------


class TestMemTDistributed:
    """Distributed MemT unit tests on 4 GPUs."""

    def teardown_method(self, _method):
        Utils.destroy_model_parallel()

    @pytest.mark.parametrize("fusion_mode", ["attn_gate_mem_norm", "learnable_gate"])
    def test_empty_memory_matches_backbone_attention_exactly(
        self, fusion_mode: Literal["attn_gate_mem_norm", "learnable_gate"]
    ):
        """Empty memory state (single chunk) and teacher bypass match backbone output exactly."""
        Utils.initialize_model_parallel(1, 1)
        model_parallel_cuda_manual_seed(42)
        device = torch.device("cuda")
        pg = _build_pg_collection()

        memt_cfg = MemTConfig(
            enabled=True,
            fusion_mode=fusion_mode,
            decay_gate_rank=64,
            output_gate_rank=64,
            chunk_tokens=128,
            sub_chunk_tokens=32,
        )
        cfg = _make_base_config(num_layers=1, hybrid_layer_pattern="*", memt=memt_cfg)
        model = HybridModel(
            config=cfg,
            hybrid_stack_spec=memt_hybrid_stack_spec,
            vocab_size=256,
            max_sequence_length=128,
            hybrid_layer_pattern="*",
            pg_collection=pg,
        ).to(device=device, dtype=torch.bfloat16)

        layer = model.decoder.layers[0]
        seq_len = 64  # <= chunk_tokens -> every token reads empty initial state 0
        hidden = torch.randn(seq_len, 1, cfg.hidden_size, device=device, dtype=torch.bfloat16)
        cu_seqlens = torch.tensor([0, seq_len], dtype=torch.int32, device=device)

        layout_student = build_fixed_token_layout(
            cu_seqlens, chunk_tokens=128, role="student", memory_enabled=True, device=device
        )
        layout_teacher = build_fixed_token_layout(
            cu_seqlens, chunk_tokens=128, role="teacher", memory_enabled=True, device=device
        )
        layout_off = build_fixed_token_layout(
            cu_seqlens, chunk_tokens=128, role="student", memory_enabled=False, device=device
        )

        def make_packed(layout):
            return PackedSeqParams(
                qkv_format="thd",
                cu_seqlens_q=cu_seqlens,
                cu_seqlens_kv=cu_seqlens,
                max_seqlen_q=seq_len,
                max_seqlen_kv=seq_len,
                total_tokens=seq_len,
                memt_layout=layout,
            )

        with torch.no_grad():
            out_student, _ = layer(
                hidden, attention_mask=None, packed_seq_params=make_packed(layout_student)
            )
            out_teacher, _ = layer(
                hidden, attention_mask=None, packed_seq_params=make_packed(layout_teacher)
            )
            out_off, _ = layer(
                hidden, attention_mask=None, packed_seq_params=make_packed(layout_off)
            )

        assert torch.equal(out_student, out_teacher), (
            f"Empty-memory student differs from teacher baseline: "
            f"max diff={(out_student - out_teacher).abs().max().item()}"
        )
        assert torch.equal(out_teacher, out_off)

    def test_freeze_backbone_seed_qkv_and_optimizer_step(self):
        """Freezing backbone updates only MemT parameters while leaving backbone bit-identical."""
        Utils.initialize_model_parallel(1, 1)
        model_parallel_cuda_manual_seed(7)
        device = torch.device("cuda")
        pg = _build_pg_collection()

        memt_cfg = MemTConfig(
            enabled=True,
            decay_gate_rank=64,
            output_gate_rank=64,
            chunk_tokens=32,
            sub_chunk_tokens=16,
            freeze_backbone=True,
        )
        cfg = _make_base_config(num_layers=2, hybrid_layer_pattern="M*", memt=memt_cfg)
        model = HybridModel(
            config=cfg,
            hybrid_stack_spec=memt_hybrid_stack_spec,
            vocab_size=256,
            max_sequence_length=128,
            hybrid_layer_pattern="M*",
            pg_collection=pg,
        ).to(device=device)
        convert_module_to_dtype_except_fp32_marked(model, torch.bfloat16)

        seeded = seed_all_memt_from_backbone(model)
        assert len(seeded) == 1
        trainable_n, frozen_n = freeze_backbone_except_memt(model)
        assert trainable_n > 0 and frozen_n > 0

        backbone_before = {
            name: p.detach().clone() for name, p in model.named_parameters() if not p.requires_grad
        }
        memt_before = {
            name: p.detach().clone() for name, p in model.named_parameters() if p.requires_grad
        }

        param_groups = get_memt_param_groups(model, weight_decay=0.01, lr=1e-2)
        assert len(param_groups) == 2
        optimizer = torch.optim.AdamW(param_groups)

        input_ids = torch.randint(0, 256, (1, 96), device=device)
        position_ids = torch.arange(96, device=device).unsqueeze(0)
        labels = torch.randint(0, 256, (1, 96), device=device)
        cu_seqlens = torch.tensor([0, 96], dtype=torch.int32, device=device)
        packed = PackedSeqParams(
            qkv_format="thd",
            cu_seqlens_q=cu_seqlens,
            cu_seqlens_kv=cu_seqlens,
            max_seqlen_q=96,
            max_seqlen_kv=96,
            total_tokens=96,
            memt_layout=build_fixed_token_layout(cu_seqlens, chunk_tokens=32, device=device),
        )

        # Ensure input-grad edge flows into recomputed/frozen backbone layers.
        loss = model(
            input_ids, position_ids, attention_mask=None, labels=labels, packed_seq_params=packed
        )
        loss.mean().backward()
        optimizer.step()
        optimizer.zero_grad()

        for name, p in model.named_parameters():
            if not p.requires_grad:
                assert torch.equal(
                    p.detach(), backbone_before[name]
                ), f"Frozen param {name} changed!"
            else:
                assert not torch.equal(
                    p.detach(), memt_before[name]
                ), f"Trainable param {name} did not update!"

    def test_cp2_vs_cp1_thd_and_sbhd_equivalence(self):
        """Head-parallel CP=2 matches CP=1 forward outputs and summed parameter gradients."""
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=1, pipeline_model_parallel_size=1, context_parallel_size=2
        )
        model_parallel_cuda_manual_seed(11)
        device = torch.device("cuda")
        cp_group = parallel_state.get_context_parallel_group()
        cp_rank = dist.get_rank(cp_group)
        cp_size = dist.get_world_size(cp_group)
        assert cp_size == 2

        memt_cfg = MemTConfig(
            enabled=True,
            gdn_version="stable_gdn2",
            head_mode="mha",
            erase_gate_rank=0,
            write_gate_rank=0,
            decay_gate_rank=64,
            output_gate_rank=64,
            chunk_tokens=32,
            sub_chunk_tokens=16,
            kernel_backend="triton",
            triton_precision="ieee",
        )
        t_cfg = _make_base_config(
            num_layers=1,
            hidden_size=256,
            num_attention_heads=4,
            num_query_groups=4,
            kv_channels=64,
            hybrid_layer_pattern="*",
            memt=memt_cfg,
        )

        # Build identical MemTMemoryBlock weights across ranks.
        torch.manual_seed(99)
        block_cp1 = MemTMemoryBlock(
            config=t_cfg,
            memt_config=memt_cfg,
            hidden_size=256,
            num_query_heads=4,
            num_kv_heads=4,
            head_dim=64,
        ).to(device=device, dtype=torch.float32)
        block_cp2 = copy.deepcopy(block_cp1)

        from megatron.core.transformer.memt.context_parallel import MemTHeadParallelContext

        cp_ctx = MemTHeadParallelContext.from_memory_block(block_cp2, cp_group)
        assert cp_ctx is not None

        # --- Contiguous THD CP=2 vs CP=1 ---
        prev_tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            torch.manual_seed(1234)
            total_tokens = 128
            full_hidden = torch.randn(total_tokens, 1, 256, device=device, dtype=torch.float32)
            grad_out_full = torch.randn(total_tokens, 1, 256, device=device, dtype=torch.float32)
            sample_offsets = torch.tensor([0, 64, 128], dtype=torch.int32, device=device)
            layout = build_fixed_token_layout(
                sample_offsets,
                chunk_tokens=32,
                cp_size=cp_size,
                cp_rank=cp_rank,
                padded_tokens=total_tokens,
                device=device,
            )

            h1 = full_hidden.detach().clone().requires_grad_(True)
            out1 = block_cp1(
                h1.transpose(0, 1),
                sample_offsets=layout.sample_offsets,
                turn_offsets=layout.turn_offsets,
                commit_mask=layout.commit_mask,
            ).output.transpose(0, 1)
            (out1 * grad_out_full).sum().backward()

            local_tokens = total_tokens // cp_size
            sl = slice(cp_rank * local_tokens, (cp_rank + 1) * local_tokens)
            h2 = full_hidden[sl].detach().clone().requires_grad_(True)
            out2 = cp_ctx.forward_thd(block_cp2, h2, layout).output
            (out2 * grad_out_full[sl]).sum().backward()

            fwd_diff = (out2 - out1[sl]).abs().max().item()
            assert fwd_diff < 1e-4, f"CP=2 THD forward mismatch vs CP=1: {fwd_diff}"

            dx_diff = (h2.grad - h1.grad[sl]).abs().max().item()
            assert dx_diff < 5e-4, f"CP=2 THD dX mismatch vs CP=1: {dx_diff}"

            max_p_diff = 0.0
            for (name, p1), (_, p2) in zip(
                block_cp1.named_parameters(), block_cp2.named_parameters()
            ):
                g2 = p2.grad.detach().clone()
                dist.all_reduce(g2, op=dist.ReduceOp.SUM, group=cp_group)
                g_diff = (g2 - p1.grad).abs().max().item()
                max_p_diff = max(max_p_diff, g_diff)
                assert g_diff < 5e-4, f"CP=2 THD grad mismatch for {name}: {g_diff}"

            # --- Zigzag SBHD CP=2 vs CP=1 ---
            block_cp1.zero_grad(set_to_none=True)
            block_cp2.zero_grad(set_to_none=True)
            torch.manual_seed(5678)
            seq_len, batch_size = 64, 2
            sbhd_full = torch.randn(seq_len, batch_size, 256, device=device, dtype=torch.float32)
            sbhd_grad = torch.randn(seq_len, batch_size, 256, device=device, dtype=torch.float32)
            sbhd_layout = build_sbhd_layout(seq_len, batch_size, chunk_tokens=32, device=device)

            h1_s = sbhd_full.detach().clone().requires_grad_(True)
            packed_in = h1_s.transpose(0, 1).reshape(1, batch_size * seq_len, 256)
            out1_s = (
                block_cp1(
                    packed_in,
                    sample_offsets=sbhd_layout.sample_offsets,
                    turn_offsets=sbhd_layout.turn_offsets,
                    commit_mask=sbhd_layout.commit_mask,
                )
                .output[0]
                .view(batch_size, seq_len, 256)
                .transpose(0, 1)
            )
            (out1_s * sbhd_grad).sum().backward()

            # Zigzag split for CP=2: rank 0 holds chunks [0, 3], rank 1 holds chunks [1, 2].
            chunk = seq_len // (2 * cp_size)
            chunks = sbhd_full.view(2 * cp_size, chunk, batch_size, 256)
            g_chunks = sbhd_grad.view(2 * cp_size, chunk, batch_size, 256)
            h2_s = (
                torch.cat([chunks[cp_rank], chunks[2 * cp_size - 1 - cp_rank]], dim=0)
                .detach()
                .clone()
                .requires_grad_(True)
            )
            g2_s = torch.cat([g_chunks[cp_rank], g_chunks[2 * cp_size - 1 - cp_rank]], dim=0)
            o1_chunks = out1_s.view(2 * cp_size, chunk, batch_size, 256)
            o1_local = torch.cat([o1_chunks[cp_rank], o1_chunks[2 * cp_size - 1 - cp_rank]], dim=0)

            out2_s = cp_ctx.forward_sbhd(block_cp2, h2_s, sbhd_layout).output
            (out2_s * g2_s).sum().backward()

            sbhd_fwd_diff = (out2_s - o1_local).abs().max().item()
            assert sbhd_fwd_diff < 1e-4
            max_sbhd_p_diff = 0.0
            for (name, p1), (_, p2) in zip(
                block_cp1.named_parameters(), block_cp2.named_parameters()
            ):
                g2 = p2.grad.detach().clone()
                dist.all_reduce(g2, op=dist.ReduceOp.SUM, group=cp_group)
                g_diff = (g2 - p1.grad).abs().max().item()
                max_sbhd_p_diff = max(max_sbhd_p_diff, g_diff)
                assert g_diff < 5e-4, f"CP=2 SBHD grad mismatch for {name}: {g_diff}"
            if dist.get_rank() == 0:
                print(
                    f"CP2_VS_CP1: thd_fwd={fwd_diff:.2e} thd_dx={dx_diff:.2e} "
                    f"thd_dp={max_p_diff:.2e} sbhd_fwd={sbhd_fwd_diff:.2e} "
                    f"sbhd_dp={max_sbhd_p_diff:.2e}",
                    flush=True,
                )
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32

    def test_pp2_recompute_gloo_p2p_and_checkpoint_roundtrip(self, tmp_path: Path):
        """PP=2 with full recompute, Gloo P2P shapes, and portable + DCP checkpoint round-trips."""
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=1, pipeline_model_parallel_size=2, context_parallel_size=1
        )
        model_parallel_cuda_manual_seed(21)
        device = torch.device("cuda")
        pg = _build_pg_collection()
        pp_rank = dist.get_rank(pg.pp)
        dp_rank = dist.get_rank(pg.dp)

        memt_cfg = MemTConfig(
            enabled=True,
            decay_gate_rank=64,
            output_gate_rank=64,
            chunk_tokens=32,
            sub_chunk_tokens=16,
            freeze_backbone=True,
        )
        cfg = _make_base_config(
            num_layers=4,
            hybrid_layer_pattern="M*|M*",
            memt=memt_cfg,
            pp_size=2,
            recompute_granularity="full",
            recompute_method="uniform",
            recompute_num_layers=1,
            use_gloo_p2p_shapes=True,
        )
        model = HybridModel(
            config=cfg,
            hybrid_stack_spec=memt_hybrid_stack_spec,
            vocab_size=256,
            max_sequence_length=128,
            hybrid_layer_pattern="M*|M*",
            pre_process=(pp_rank == 0),
            post_process=(pp_rank == 1),
            pg_collection=pg,
        ).to(device=device, dtype=torch.bfloat16)

        freeze_backbone_except_memt(model)
        # Ensure recomputation has a requires_grad input edge when backbone embedding is frozen.
        if pp_rank == 0:

            def _require_grad(_module, args, kwargs):
                if args:
                    h = args[0]
                    if torch.is_tensor(h) and not h.requires_grad:
                        h = h.detach().requires_grad_(True)
                    return (h, *args[1:]), kwargs
                if "hidden_states" in kwargs and not kwargs["hidden_states"].requires_grad:
                    kwargs = dict(kwargs)
                    kwargs["hidden_states"] = kwargs["hidden_states"].detach().requires_grad_(True)
                return args, kwargs

            model.decoder.register_forward_pre_hook(_require_grad, with_kwargs=True)

        p2p = P2PCommunicator(pg.pp, cfg)
        assert p2p.gloo_pp_group is not None

        seq_len = 64
        cu_seqlens = torch.tensor([0, seq_len], dtype=torch.int32, device=device)
        packed = PackedSeqParams(
            qkv_format="thd",
            cu_seqlens_q=cu_seqlens,
            cu_seqlens_kv=cu_seqlens,
            max_seqlen_q=seq_len,
            max_seqlen_kv=seq_len,
            total_tokens=seq_len,
            memt_layout=build_fixed_token_layout(cu_seqlens, chunk_tokens=32, device=device),
        )

        # Forward + backward across PP=2 using Gloo dynamic shape exchange (dummy nominal shape
        # (1, 1, hidden_size) proves _communicate_shapes_gloo transmits the real dynamic shape).
        dummy_shape = (1, 1, cfg.hidden_size)
        if pp_rank == 0:
            input_ids = torch.randint(0, 256, (1, seq_len), device=device)
            position_ids = torch.arange(seq_len, device=device).unsqueeze(0)
            hidden = model(input_ids, position_ids, attention_mask=None, packed_seq_params=packed)
            p2p.send_forward(hidden, is_last_stage=False)
            grad_hidden = p2p.recv_backward(dummy_shape, is_last_stage=False)
            hidden.backward(grad_hidden)
        else:
            recv_hidden = p2p.recv_forward(dummy_shape, is_first_stage=False)
            assert tuple(recv_hidden.shape) == (seq_len, 1, cfg.hidden_size)
            recv_hidden.requires_grad_(True)
            model.set_input_tensor(recv_hidden)
            labels = torch.randint(0, 256, (1, seq_len), device=device)
            loss = model(
                input_ids=None,
                position_ids=None,
                attention_mask=None,
                labels=labels,
                packed_seq_params=packed,
            )
            loss.mean().backward()
            p2p.send_backward(recv_hidden.grad, is_first_stage=False)

        for _, block in iter_memt_blocks(model):
            for name, param in block.named_parameters():
                assert (
                    param.grad is not None and torch.isfinite(param.grad).all()
                ), f"PP={pp_rank} bad grad on {name}"

        # --- Portable delta checkpoint round-trip across PP=2 ---
        ckpt_dir_list: list[str | None] = (
            [str(tmp_path / "memt_delta")] if dist.get_rank() == 0 else [None]
        )
        dist.broadcast_object_list(ckpt_dir_list, src=0)
        assert ckpt_dir_list[0] is not None
        delta_dir = Path(ckpt_dir_list[0])
        save_memt_delta_checkpoint(
            model, delta_dir, memt_config=memt_cfg, pp_group=pg.pp, dp_rank=dp_rank
        )
        dist.barrier()

        saved_local = {
            name: p.detach().clone()
            for _, block in iter_memt_blocks(model)
            for name, p in block.named_parameters()
        }
        with torch.no_grad():
            for _, block in iter_memt_blocks(model):
                for p in block.parameters():
                    p.zero_()
        load_memt_delta_checkpoint(model, delta_dir, strict=True)
        for _, block in iter_memt_blocks(model):
            for name, p in block.named_parameters():
                assert torch.equal(
                    p.detach(), saved_local[name]
                ), f"Delta checkpoint round-trip mismatch on {name}"

        # --- Full Megatron distributed checkpoint round-trip ---
        dcp_dir_list: list[str | None] = (
            [str(tmp_path / "dcp_ckpt")] if dist.get_rank() == 0 else [None]
        )
        dist.broadcast_object_list(dcp_dir_list, src=0)
        assert dcp_dir_list[0] is not None
        dcp_dir = Path(dcp_dir_list[0])
        if dist.get_rank() == 0:
            dcp_dir.mkdir(parents=True, exist_ok=True)
        dist.barrier()

        sharded_sd = model.sharded_state_dict()
        dist_checkpointing.save(sharded_sd, str(dcp_dir))
        dist.barrier()

        with torch.no_grad():
            for _, block in iter_memt_blocks(model):
                for p in block.parameters():
                    p.fill_(0.123)
        loaded_sd = dist_checkpointing.load(model.sharded_state_dict(), str(dcp_dir))
        model.load_state_dict(loaded_sd)
        for _, block in iter_memt_blocks(model):
            for name, p in block.named_parameters():
                assert torch.equal(
                    p.detach(), saved_local[name]
                ), f"DCP round-trip mismatch on {name}"


# ---------------------------------------------------------------------------
# 6. THD CP reorder cache parity test
# ---------------------------------------------------------------------------


def test_thd_cp_reorder_cache_matches_te_reference():
    """Host-cached THD A2A reorder indices match Transformer Engine bit-for-bit with 1 sync."""
    te_cp = importlib.import_module(
        "transformer_engine.pytorch.attention.dot_product_attention.context_parallel"
    )

    device = torch.device("cuda")
    cu_seqlens = torch.tensor([0, 32, 80, 128], dtype=torch.int32, device=device)
    cp_size = 2
    seq_chunk_ids = [0, 2, 3, 1]
    x = torch.arange(128 * 4, device=device, dtype=torch.float32).view(128, 4)

    disable_thd_cp_reorder_cache()
    ref_before = te_cp.reorder_seq_chunks_after_a2a_before_attn_thd(
        x, cu_seqlens, seq_chunk_ids, cp_size, 0
    )
    ref_after = te_cp.reorder_seq_chunks_before_a2a_after_attn_thd(x, cu_seqlens, cp_size, 0)

    assert enable_thd_cp_reorder_cache()
    try:
        cached_before_1 = te_cp.reorder_seq_chunks_after_a2a_before_attn_thd(
            x, cu_seqlens, seq_chunk_ids, cp_size, 0
        )
        cached_before_2 = te_cp.reorder_seq_chunks_after_a2a_before_attn_thd(
            x, cu_seqlens, seq_chunk_ids, cp_size, 0
        )
        cached_after = te_cp.reorder_seq_chunks_before_a2a_after_attn_thd(x, cu_seqlens, cp_size, 0)
        assert torch.equal(ref_before, cached_before_1)
        assert torch.equal(ref_before, cached_before_2)
        assert torch.equal(ref_after, cached_after)
        stats = get_thd_cp_reorder_cache_stats()
        assert stats["calls"] == 3
        assert stats["host_syncs"] == 1
        assert len(compute_thd_reorder_indices_before_attn([0, 32, 80, 128], cp_size)) == 128
        assert len(compute_thd_reorder_indices_after_attn([0, 32, 80, 128], cp_size)) == 128
    finally:
        disable_thd_cp_reorder_cache()
