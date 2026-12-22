# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

from copy import deepcopy

import pytest
import torch
from torch import nn

from megatron.core import dist_checkpointing
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel import ColumnParallelLinear, RowParallelLinear
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.training.peft import LoRAConfig, MultiLoRAConfig
from megatron.training.peft.transform import apply_lora
from tests.unit_tests.test_utilities import Utils


def test_multi_lora_packed_routing_and_resume(tmp_path_dist_ckpt):
    from megatron.core.transformer.peft.multi_lora_routing import set_tokens_per_adapter_slot

    Utils.initialize_model_parallel(1, 1)
    try:
        model_parallel_cuda_manual_seed(123)
        groups = ProcessGroupCollection.use_mpu_process_groups()
        config = TransformerConfig(
            num_layers=1, hidden_size=8, num_attention_heads=2, gradient_accumulation_fusion=False
        )
        policy = MultiLoRAConfig(
            target_modules=["linear_qkv"], dim=4, slot_ranks=[2, 4], slot_alphas=[2, 8]
        )

        def build():
            model = nn.Module()
            model.linear_qkv = ColumnParallelLinear(
                8,
                16,
                config=config,
                init_method=config.init_method,
                bias=False,
                gather_output=False,
                tp_group=groups.tp,
            )
            apply_lora(model, policy, pg_collection=groups)
            model.cuda()
            return model, torch.optim.Adam(model.parameters())

        model, optimizer = build()
        layer = model.linear_qkv
        x = torch.ones(3, 1, 8, device="cuda")
        set_tokens_per_adapter_slot(model, torch.tensor([1, 2]))
        with torch.no_grad():
            for idx, slot in enumerate(layer.adapter.values()):
                slot.linear_out.weight.fill_(idx + 1)
                layer._apply_rank_mask(idx, policy.slot_ranks[idx])
        expected = layer.to_wrap(x)[0].detach()
        for idx, rows in enumerate((slice(0, 1), slice(1, 3))):
            slot = layer.adapter[str(idx)]
            expected[rows] += (
                x[rows]
                @ slot.linear_in.weight.T
                @ slot.linear_out.weight.T
                * (policy.slot_alphas[idx] / policy.slot_ranks[idx])
            )
        torch.testing.assert_close(layer(x)[0], expected)
        layer(x)[0].sum().backward()
        optimizer.step()
        restored, restored_optimizer = build()
        restored.linear_qkv.to_wrap.load_state_dict(layer.to_wrap.state_dict())
        metadata = {"dp_cp_group": groups.dp_cp}
        dist_checkpointing.save(
            layer.adapter.sharded_state_dict(metadata=metadata), str(tmp_path_dist_ckpt)
        )
        loaded = dist_checkpointing.load(
            restored.linear_qkv.adapter.sharded_state_dict(metadata=metadata),
            str(tmp_path_dist_ckpt),
        )
        restored.linear_qkv.adapter.load_state_dict(loaded)
        restored_optimizer.load_state_dict(deepcopy(optimizer.state_dict()))
        for chunk, opt in ((model, optimizer), (restored, restored_optimizer)):
            set_tokens_per_adapter_slot(chunk, torch.tensor([3, 0]))
            opt.zero_grad()
            chunk.linear_qkv(x)[0].sum().backward()
            opt.step()
        for key, value in model.state_dict().items():
            if isinstance(value, torch.Tensor):
                torch.testing.assert_close(restored.state_dict()[key], value)
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.parametrize("row", [False, True])
def test_multi_lora_tp_gradients_match_independent_adapters(row):
    from megatron.core.transformer.peft.multi_lora_routing import set_tokens_per_adapter_slot

    if Utils.world_size < 2:
        pytest.skip("Requires two TP ranks")
    Utils.initialize_model_parallel(2, 1)
    previous_precision = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("highest")
        model_parallel_cuda_manual_seed(123)
        groups = ProcessGroupCollection.use_mpu_process_groups()
        cfg = TransformerConfig(
            num_layers=1,
            hidden_size=8,
            num_attention_heads=2,
            tensor_model_parallel_size=2,
            gradient_accumulation_fusion=False,
        )

        def build(policy):
            chunk = nn.Module()
            kw = (
                dict(input_is_parallel=True, skip_bias_add=False)
                if row
                else dict(gather_output=False)
            )
            layer = RowParallelLinear if row else ColumnParallelLinear
            chunk.proj = layer(
                8, 8, config=cfg, init_method=cfg.init_method, bias=False, tp_group=groups.tp, **kw
            )
            apply_lora(chunk, policy, pg_collection=groups)
            return chunk.cuda()

        settings = dict(target_modules=["proj"], dim=4, alpha=4, lora_B_init_method="normal")
        model = build(MultiLoRAConfig(**settings))
        refs = [build(LoRAConfig(**settings)).proj for _ in range(2)]
        for i, ref in enumerate(refs):
            ref.to_wrap.load_state_dict(model.proj.to_wrap.state_dict())
            ref.adapter.load_state_dict(model.proj.adapter[str(i)].state_dict())
        x = torch.ones(3, 1, 4 if row else 8, device="cuda", requires_grad=True)
        rx = x.detach().clone().requires_grad_()
        set_tokens_per_adapter_slot(model, torch.tensor([1, 2]))
        out = model.proj(x)[0]
        expected = torch.cat([ref(part)[0] for ref, part in zip(refs, rx.split((1, 2)))])
        torch.testing.assert_close(out, expected)
        out.sum().backward()
        expected.sum().backward()
        torch.testing.assert_close(x.grad, rx.grad)
        for i, ref in enumerate(refs):
            for param, reference in zip(
                model.proj.adapter[str(i)].parameters(), ref.adapter.parameters()
            ):
                torch.testing.assert_close(param.grad, reference.grad)
    finally:
        torch.set_float32_matmul_precision(previous_precision)
        Utils.destroy_model_parallel()


@pytest.mark.parametrize(
    "dtype,rank", [(torch.float32, 3), (torch.bfloat16, 8)], ids=["fallback", "grouped-mm"]
)
def test_multi_lora_grouped_experts_route_packed_tokens(dtype, rank):
    from unittest.mock import patch

    from megatron.core.models.gpt.gpt_layer_specs import (
        get_gpt_layer_with_transformer_engine_submodules,
    )
    from megatron.core.transformer.moe.moe_layer import MoELayer
    from megatron.core.transformer.peft.multi_lora_routing import set_tokens_per_adapter_slot
    from megatron.core.transformer.spec_utils import get_submodules

    Utils.initialize_model_parallel(1, 1)
    try:
        model_parallel_cuda_manual_seed(123)
        groups = ProcessGroupCollection.use_mpu_process_groups()
        cfg = TransformerConfig(
            bf16=dtype == torch.bfloat16,
            params_dtype=dtype,
            num_layers=1,
            hidden_size=32,
            num_attention_heads=4,
            num_moe_experts=2,
            moe_router_topk=2,
            moe_token_dispatcher_type="alltoall",
            moe_permute_fusion=False,
            gradient_accumulation_fusion=False,
            add_bias_linear=False,
        )
        submodules = get_submodules(
            get_gpt_layer_with_transformer_engine_submodules(num_experts=2).mlp
        )
        chunk = nn.Module()
        chunk.mlp = MoELayer(cfg, submodules, layer_number=1, pg_collection=groups).cuda()
        policy = MultiLoRAConfig(
            target_modules=["linear_fc1"], dim=rank, lora_B_init_method="normal"
        )
        apply_lora(chunk, policy, pg_collection=groups)
        chunk.cuda()
        x = torch.randn(8, 1, 32, device="cuda", dtype=dtype, requires_grad=True)
        set_tokens_per_adapter_slot(chunk, torch.tensor([8, 0]))
        # Slot 1 is empty. Aligned BF16 still uses the GPU offsets for both projections.
        with patch.object(torch, "_grouped_mm", wraps=torch._grouped_mm) as grouped_mm:
            first = chunk.mlp(x)[0]
        assert grouped_mm.call_count == (2 if dtype == torch.bfloat16 else 0)
        if dtype == torch.bfloat16:
            params = (x, *chunk.mlp.experts.linear_fc1.adapter.parameters())
            grad = torch.randn_like(first)
            actual_grads = torch.autograd.grad(first, params, grad)
            with patch(
                "megatron.core.transformer.peft.multi_lora._can_use_grouped_mm", return_value=False
            ):
                reference = chunk.mlp(x)[0]
            torch.testing.assert_close(first, reference)
            for actual, expected in zip(actual_grads, torch.autograd.grad(reference, params, grad)):
                torch.testing.assert_close(actual, expected)

        with torch.no_grad():
            set_tokens_per_adapter_slot(chunk, torch.tensor([0, 8]))
            second = chunk.mlp(x)[0]
        set_tokens_per_adapter_slot(chunk, torch.tensor([3, 5]))
        mixed = chunk.mlp(x)[0]
        torch.testing.assert_close(mixed, torch.cat([first[:3], second[3:]]))
        mixed.sum().backward()
        for slot in chunk.mlp.experts.linear_fc1.adapter.values():
            assert slot.linear_out.weight.grad.abs().sum() > 0
    finally:
        Utils.destroy_model_parallel()


def test_grouped_mm_matches_independent_slot_linears(monkeypatch):
    from unittest.mock import Mock

    from megatron.core.transformer.peft.multi_lora import _can_use_grouped_mm, _dense_multi_lora_mm

    counts = (16, 32)
    x = torch.randn(sum(counts), 32, dtype=torch.bfloat16, device="cuda", requires_grad=True)
    weights = torch.randn(2, 16, 32, dtype=x.dtype, device=x.device, requires_grad=True)
    if not _can_use_grouped_mm(x, weights.transpose(1, 2)):
        pytest.skip("Requires CUDA grouped MM with BF16 support")
    grouped_mm = Mock(wraps=torch._grouped_mm)
    monkeypatch.setattr(torch, "_grouped_mm", grouped_mm)
    offsets = torch.tensor(counts, device=x.device).cumsum(0, dtype=torch.int32)
    actual = _dense_multi_lora_mm(x, weights, token_splits=counts, offsets=offsets)
    grouped_mm.assert_called_once()
    expected = torch.cat(
        [nn.functional.linear(rows, w) for rows, w in zip(x.split(counts), weights)]
    )
    upstream = torch.randn_like(expected)
    torch.testing.assert_close(actual, expected)
    for grad, reference in zip(
        torch.autograd.grad(actual, (x, weights), upstream),
        torch.autograd.grad(expected, (x, weights), upstream),
    ):
        torch.testing.assert_close(grad, reference)


def test_multi_lora_reads_gathered_weights_after_optimizer_step():
    from collections import OrderedDict

    from megatron.core.distributed import DistributedDataParallel, DistributedDataParallelConfig
    from megatron.core.optimizer import OptimizerConfig, get_megatron_optimizer
    from megatron.core.transformer.peft.multi_lora_routing import set_tokens_per_adapter_slot

    if Utils.world_size < 2:
        pytest.skip("Requires two data-parallel ranks")
    Utils.initialize_model_parallel(1, 1)
    try:
        model_parallel_cuda_manual_seed(123)
        groups = ProcessGroupCollection.use_mpu_process_groups()
        cfg = TransformerConfig(
            num_layers=1, hidden_size=32, num_attention_heads=2, gradient_accumulation_fusion=False
        )
        proj = ColumnParallelLinear(
            32,
            32,
            config=cfg,
            init_method=cfg.init_method,
            bias=False,
            gather_output=False,
            tp_group=groups.tp,
        )
        model = nn.Sequential(OrderedDict(proj=proj))
        apply_lora(
            model, MultiLoRAConfig(target_modules=["proj"], dim=4, alpha=4), pg_collection=groups
        )
        model.cuda()
        ddp = DistributedDataParallel(
            cfg,
            DistributedDataParallelConfig(
                use_distributed_optimizer=True, overlap_param_gather=True, overlap_grad_reduce=True
            ),
            model,
            pg_collection=groups,
        )
        optimizer = get_megatron_optimizer(
            OptimizerConfig(optimizer="adam", lr=0.01, use_distributed_optimizer=True),
            [ddp],
            use_gloo_process_groups=True,
        )
        set_tokens_per_adapter_slot(model, torch.tensor([1, 2]))
        x = torch.ones(3, 1, 32, device="cuda")
        ddp.zero_grad_buffer()
        optimizer.zero_grad()
        before = ddp(x)[0]
        before.sum().backward()
        ddp.finish_grad_sync()
        assert optimizer.step()[0]

        ddp.zero_grad_buffer()
        with torch.no_grad():
            actual = ddp(x)[0]
            # The independent reference reads the complete post-update parameters.
            ddp.start_param_sync(force_sync=True)
            base = model.proj.to_wrap(x)[0]
            updates = [
                nn.functional.linear(
                    nn.functional.linear(rows, slot.linear_in.weight), slot.linear_out.weight
                )
                for rows, slot in zip(x.split([1, 2]), model.proj.adapter.values())
            ]
            expected = base + torch.cat(updates)
        assert not torch.equal(before, expected)
        torch.testing.assert_close(actual, expected)
    finally:
        Utils.destroy_model_parallel()
