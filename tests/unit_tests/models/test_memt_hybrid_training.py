# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""End-to-end MemT-1.0-Pro HybridModel (Mamba + MoE + MemT-Attention) training smoke test."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F

from megatron.core.models.hybrid.hybrid_layer_specs import memt_hybrid_stack_spec
from megatron.core.models.hybrid.hybrid_model import HybridModel
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.pipeline_parallel.p2p_communication import P2PCommunicator
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer import TransformerConfig
from megatron.core.transformer.memt import (
    MemTConfig,
    build_fixed_token_layout,
    freeze_backbone_except_memt,
    get_memt_param_groups,
    iter_memt_blocks,
    load_memt_delta_checkpoint,
    save_memt_delta_checkpoint,
    seed_all_memt_from_backbone,
)
from megatron.core.transformer.module import convert_module_to_dtype_except_fp32_marked
from tests.unit_tests.test_utilities import Utils


def _build_memt_hybrid_model(
    *, pp_size: int, ep_size: int, cp_size: int, pg: ProcessGroupCollection, seed: int = 42
) -> tuple[HybridModel, TransformerConfig, MemTConfig]:
    """Build a compact Mamba + MoE + MemT-Attention hybrid model for training smoke tests."""
    model_parallel_cuda_manual_seed(seed)
    torch.manual_seed(seed)
    pp_rank = dist.get_rank(pg.pp)

    memt_cfg = MemTConfig(
        enabled=True,
        gdn_version="stable_gdn2",
        stable_gdn2_sqrt_b=True,
        head_mode="mha",
        erase_gate_rank=0,
        write_gate_rank=0,
        decay_gate_rank=64,
        output_gate_rank=64,
        fusion_mode="attn_gate_mem_norm",
        chunk_tokens=32,
        tail_policy="commit",
        sub_chunk_tokens=16,
        kernel_backend="triton",
        freeze_backbone=True,
    )
    pattern = "ME*|ME*" if pp_size == 2 else "ME*ME*"
    config = TransformerConfig(
        num_layers=6,
        hidden_size=256,
        ffn_hidden_size=512,
        num_attention_heads=4,
        num_query_groups=2,
        kv_channels=64,
        normalization="RMSNorm",
        activation_func=F.silu,
        bf16=True,
        params_dtype=torch.bfloat16,
        pipeline_dtype=torch.bfloat16,
        add_bias_linear=False,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        is_hybrid_model=True,
        hybrid_layer_pattern=pattern,
        mamba_state_dim=16,
        mamba_head_dim=32,
        mamba_num_groups=2,
        mamba_num_heads=16,
        num_moe_experts=4,
        moe_router_topk=2,
        moe_token_dispatcher_type="alltoall",
        moe_grouped_gemm=True,
        pipeline_model_parallel_size=pp_size,
        expert_model_parallel_size=ep_size,
        context_parallel_size=cp_size,
        variable_seq_lengths=True,
        use_gloo_p2p_shapes=True,
        recompute_granularity="full",
        recompute_method="uniform",
        recompute_num_layers=1,
        memt=memt_cfg,
    )
    model = HybridModel(
        config=config,
        hybrid_stack_spec=memt_hybrid_stack_spec,
        vocab_size=256,
        max_sequence_length=256,
        hybrid_layer_pattern=pattern,
        pre_process=(pp_rank == 0),
        post_process=(pp_rank == pp_size - 1),
        pg_collection=pg,
    ).to(device=torch.device("cuda"))
    convert_module_to_dtype_except_fp32_marked(model, torch.bfloat16)

    seed_all_memt_from_backbone(model)
    freeze_backbone_except_memt(model)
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
    return model, config, memt_cfg


def _run_pp2_step(
    model: HybridModel,
    p2p: P2PCommunicator,
    optimizer: torch.optim.Optimizer,
    pg: ProcessGroupCollection,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    cu_seqlens: torch.Tensor,
    chunk_tokens: int,
) -> float:
    """Execute one PP=2 packed/THD training step and return the step loss on all ranks."""
    device = input_ids.device
    pp_rank = dist.get_rank(pg.pp)
    seq_len = int(input_ids.shape[1])
    position_ids = torch.arange(seq_len, device=device).unsqueeze(0)
    packed = PackedSeqParams(
        qkv_format="thd",
        cu_seqlens_q=cu_seqlens,
        cu_seqlens_kv=cu_seqlens,
        max_seqlen_q=seq_len,
        max_seqlen_kv=seq_len,
        total_tokens=seq_len,
        memt_layout=build_fixed_token_layout(cu_seqlens, chunk_tokens=chunk_tokens, device=device),
    )

    optimizer.zero_grad(set_to_none=True)
    loss_tensor = torch.zeros(1, device=device, dtype=torch.float32)
    dummy_shape = (1, 1, model.config.hidden_size)
    if pp_rank == 0:
        hidden = model(input_ids, position_ids, attention_mask=None, packed_seq_params=packed)
        p2p.send_forward(hidden, is_last_stage=False)
        grad_hidden = p2p.recv_backward(dummy_shape, is_last_stage=False)
        hidden.backward(grad_hidden)
    else:
        recv_hidden = p2p.recv_forward(dummy_shape, is_first_stage=False)
        recv_hidden.requires_grad_(True)
        model.set_input_tensor(recv_hidden)
        loss = model(
            input_ids=None,
            position_ids=None,
            attention_mask=None,
            labels=labels,
            packed_seq_params=packed,
        )
        step_loss = loss.float().mean()
        loss_tensor.fill_(step_loss.detach())
        step_loss.backward()
        p2p.send_backward(recv_hidden.grad, is_first_stage=False)

    # All-reduce trainable MemT gradients across DP ranks.
    dp_size = dist.get_world_size(pg.dp)
    if dp_size > 1:
        for _, block in iter_memt_blocks(model):
            for param in block.parameters():
                if param.grad is not None:
                    dist.all_reduce(param.grad, op=dist.ReduceOp.AVG, group=pg.dp)

    torch.nn.utils.clip_grad_norm_(
        [p for _, block in iter_memt_blocks(model) for p in block.parameters() if p.requires_grad],
        max_norm=1.0,
    )
    optimizer.step()

    dist.broadcast(loss_tensor, src=dist.get_global_rank(pg.pp, 1), group=pg.pp)
    if dp_size > 1:
        dist.all_reduce(loss_tensor, op=dist.ReduceOp.AVG, group=pg.dp)
    return float(loss_tensor.item())


class TestMemTHybridEndToEndSmoke:
    """End-to-end training smoke test with PP=2, EP=2, packed/THD, recompute, and resume parity."""

    def teardown_method(self, _method):
        Utils.destroy_model_parallel()

    def test_pp2_ep2_packed_training_convergence_and_resume_parity(self, tmp_path: Path):
        """Multi-step training converges without NaN/Inf and checkpoint resume reproduces losses."""
        world_size = int(os.environ.get("WORLD_SIZE", "1"))
        ep_size = 2 if world_size >= 4 else 1
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=1,
            pipeline_model_parallel_size=2,
            expert_model_parallel_size=ep_size,
            context_parallel_size=1,
        )
        pg = ProcessGroupCollection.use_mpu_process_groups()
        device = torch.device("cuda")
        dp_rank = dist.get_rank(pg.dp)

        model, cfg, memt_cfg = _build_memt_hybrid_model(
            pp_size=2, ep_size=ep_size, cp_size=1, pg=pg, seed=42
        )
        p2p = P2PCommunicator(pg.pp, cfg)
        optimizer = torch.optim.AdamW(get_memt_param_groups(model, weight_decay=0.01, lr=5e-3))

        # Fixed repeating packed batch so overfit convergence is fast and deterministic.
        gen = torch.Generator(device=device).manual_seed(100 + dp_rank)
        input_ids = torch.randint(0, 256, (1, 128), generator=gen, device=device)
        labels = torch.roll(input_ids, shifts=-1, dims=1)
        cu_seqlens = torch.tensor([0, 64, 128], dtype=torch.int32, device=device)

        ckpt_paths: list[str | None] = (
            [str(tmp_path / "delta_step3"), str(tmp_path / "opt_step3_rank")]
            if dist.get_rank() == 0
            else [None, None]
        )
        dist.broadcast_object_list(ckpt_paths, src=0)
        assert ckpt_paths[0] is not None and ckpt_paths[1] is not None
        delta_dir = Path(ckpt_paths[0])
        opt_prefix = Path(ckpt_paths[1])

        losses: list[float] = []
        for step in range(1, 9):
            step_loss = _run_pp2_step(
                model, p2p, optimizer, pg, input_ids, labels, cu_seqlens, memt_cfg.chunk_tokens
            )
            assert torch.isfinite(torch.tensor(step_loss)), f"Non-finite loss at step {step}"
            losses.append(step_loss)
            if step == 4:
                save_memt_delta_checkpoint(
                    model, delta_dir, memt_config=memt_cfg, pp_group=pg.pp, dp_rank=dp_rank
                )
                opt_prefix.parent.mkdir(parents=True, exist_ok=True)
                torch.save(optimizer.state_dict(), f"{opt_prefix}_{dist.get_rank()}.pt")
                dist.barrier()

        assert losses[-1] < losses[0], f"Expected loss decrease, got {losses}"

        # Resume from step-4 checkpoint into a fresh model + optimizer and compare steps 5..8.
        resumed_model, resumed_cfg, _ = _build_memt_hybrid_model(
            pp_size=2, ep_size=ep_size, cp_size=1, pg=pg, seed=42
        )
        load_memt_delta_checkpoint(resumed_model, delta_dir, strict=True)
        resumed_opt = torch.optim.AdamW(
            get_memt_param_groups(resumed_model, weight_decay=0.01, lr=5e-3)
        )
        resumed_opt.load_state_dict(
            torch.load(
                f"{opt_prefix}_{dist.get_rank()}.pt", map_location=device, weights_only=False
            )
        )
        resumed_p2p = P2PCommunicator(pg.pp, resumed_cfg)

        resumed_losses: list[float] = []
        for step in range(5, 9):
            step_loss = _run_pp2_step(
                resumed_model,
                resumed_p2p,
                resumed_opt,
                pg,
                input_ids,
                labels,
                cu_seqlens,
                memt_cfg.chunk_tokens,
            )
            resumed_losses.append(step_loss)

        for idx, (orig_l, res_l) in enumerate(zip(losses[4:], resumed_losses), start=5):
            assert (
                abs(orig_l - res_l) < 1e-4
            ), f"Resume loss mismatch at step {idx}: orig={orig_l:.6f} vs resumed={res_l:.6f}"
        if dist.get_rank() == 0:
            print(
                f"MEMT_SMOKE_PP2_EP{ep_size}: losses={[round(v, 5) for v in losses]} "
                f"resumed={[round(v, 5) for v in resumed_losses]}",
                flush=True,
            )

    def test_pp2_cp2_ep2_multinode_packed_smoke(self, tmp_path: Path):
        """2-node (8-GPU) smoke test exercising PP=2, CP=2, EP=2 on packed HybridModel."""
        world_size = int(os.environ.get("WORLD_SIZE", "1"))
        if world_size < 8:
            pytest.skip("Requires >= 8 GPUs (PP=2 x CP=2 x EP=2).")
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=1,
            pipeline_model_parallel_size=2,
            expert_model_parallel_size=2,
            context_parallel_size=2,
        )
        pg = ProcessGroupCollection.use_mpu_process_groups()
        device = torch.device("cuda")
        pp_rank = dist.get_rank(pg.pp)
        cp_rank = dist.get_rank(pg.cp)
        dp_rank = dist.get_rank(pg.dp)

        model, cfg, memt_cfg = _build_memt_hybrid_model(
            pp_size=2, ep_size=2, cp_size=2, pg=pg, seed=77
        )
        p2p = P2PCommunicator(pg.pp, cfg)
        optimizer = torch.optim.AdamW(get_memt_param_groups(model, weight_decay=0.01, lr=5e-3))

        # SBHD sequence sharded across CP=2 (full seq_len=128 -> 64 local tokens per CP rank).
        seq_local = 64
        batch_size = 1
        gen = torch.Generator(device=device).manual_seed(200 + dp_rank)
        full_ids = torch.randint(0, 256, (batch_size, seq_local * 2), generator=gen, device=device)
        full_labels = torch.roll(full_ids, shifts=-1, dims=1)
        half = seq_local // 2
        if cp_rank == 0:
            input_ids = torch.cat([full_ids[:, :half], full_ids[:, -half:]], dim=1)
            labels = torch.cat([full_labels[:, :half], full_labels[:, -half:]], dim=1)
        else:
            input_ids = full_ids[:, half : half + seq_local]
            labels = full_labels[:, half : half + seq_local]
        position_ids = torch.arange(seq_local, device=device).unsqueeze(0)

        losses: list[float] = []
        for step in range(1, 5):
            optimizer.zero_grad(set_to_none=True)
            loss_tensor = torch.zeros(1, device=device, dtype=torch.float32)
            dummy_shape = (1, 1, cfg.hidden_size)
            if pp_rank == 0:
                hidden = model(input_ids, position_ids, attention_mask=None)
                p2p.send_forward(hidden, is_last_stage=False)
                grad_hidden = p2p.recv_backward(dummy_shape, is_last_stage=False)
                hidden.backward(grad_hidden)
            else:
                recv_hidden = p2p.recv_forward(dummy_shape, is_first_stage=False)
                recv_hidden.requires_grad_(True)
                model.set_input_tensor(recv_hidden)
                loss = model(input_ids=None, position_ids=None, attention_mask=None, labels=labels)
                step_loss = loss.float().mean()
                loss_tensor.fill_(step_loss.detach())
                step_loss.backward()
                p2p.send_backward(recv_hidden.grad, is_first_stage=False)

            for _, block in iter_memt_blocks(model):
                for param in block.parameters():
                    if param.grad is not None:
                        dist.all_reduce(param.grad, op=dist.ReduceOp.SUM, group=pg.cp)
                        if dist.get_world_size(pg.dp) > 1:
                            dist.all_reduce(param.grad, op=dist.ReduceOp.AVG, group=pg.dp)

            torch.nn.utils.clip_grad_norm_(
                [
                    p
                    for _, block in iter_memt_blocks(model)
                    for p in block.parameters()
                    if p.requires_grad
                ],
                max_norm=1.0,
            )
            optimizer.step()
            dist.broadcast(loss_tensor, src=dist.get_global_rank(pg.pp, 1), group=pg.pp)
            dist.all_reduce(loss_tensor, op=dist.ReduceOp.AVG, group=pg.cp)
            val = float(loss_tensor.item())
            assert torch.isfinite(torch.tensor(val)), f"Non-finite loss at step {step}"
            losses.append(val)

        assert losses[-1] < losses[0], f"Expected loss decrease on PP2/CP2/EP2, got {losses}"
        if dist.get_rank() == 0:
            print(f"MEMT_SMOKE_PP2_CP2_EP2: losses={[round(v, 5) for v in losses]}", flush=True)
