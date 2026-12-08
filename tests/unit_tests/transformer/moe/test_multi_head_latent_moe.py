# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Unit tests for ``MultiHeadLatentMoE``, ``GroupedExpertLinear``, and 2D HP x inner-EP splits."""

import os
import socket

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F
from torch import nn

from megatron.core import parallel_state
from megatron.core.distributed.fsdp.fsdp_unit_collector import FsdpUnitCollector
from megatron.core.models.gpt.gpt_layer_specs import (
    get_gpt_decoder_block_spec,
    get_gpt_layer_local_spec,
)
from megatron.core.models.gpt.gpt_model import GPTModel
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer.enums import AttnBackend
from megatron.core.transformer.fsdp_dtensor_checkpoint import (
    handle_grouped_expert_projections_in_state_dict,
)
from megatron.core.transformer.moe.moe_utils import get_updated_expert_bias
from megatron.core.transformer.moe.multi_head_latent_moe import (
    GroupedExpertLinear,
    MultiHeadLatentMoE,
    MultiHeadLatentMoELayer,
    expert_swiglu7,
    gather_group_row_counts,
    make_shared_expert_overlap_hook,
    record_module_params_on_stream,
    split_ep_into_hp_and_inner_ep,
)
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.transformer.transformer_layer import TransformerLayer
from tests.unit_tests.test_utilities import Utils

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def _reference_parameter_name(name: str) -> str:
    for child, source in (
        ("gate_proj.weight", "W_gate"),
        ("up_proj.weight", "W_up"),
        ("down_proj.weight", "W_down"),
    ):
        if name == child or name.endswith("." + child):
            return name[: -len(child)] + source
    return name


def _naive_multi_head_moe(
    x: torch.Tensor,
    w: dict[str, torch.Tensor],
    heads: int,
    experts: int,
    topk: int,
    scale: float,
    *,
    activation_fn=expert_swiglu7,
) -> torch.Tensor:
    """Independent head-local reference with explicit per-expert loops and FP32 router math."""
    orig_shape = x.shape
    x_2d = x.reshape(-1, orig_shape[-1])
    if x_2d.shape[0] == 0:
        zero_anchor = sum(t.float().sum() for t in w.values() if t.requires_grad) * 0.0
        out_empty = x_2d + zero_anchor.to(x.dtype)
        return out_empty.reshape(orig_shape)

    width = x_2d.shape[-1] // heads
    outputs = []
    inputs_fp32 = x_2d.float()
    for head in range(heads):
        z = inputs_fp32[:, head * width : (head + 1) * width]
        start = head * experts
        router = w["gate"][start : start + experts].float()
        scores = (z @ router.T).sigmoid()
        bias = w["router.expert_bias"][start : start + experts].to(
            device=x.device, dtype=torch.float32
        )
        selected = (scores + bias).topk(topk, dim=-1, sorted=True).indices
        probability = scores.gather(-1, selected)
        if topk > 1:
            probability = probability / (probability.sum(dim=-1, keepdim=True) + 1e-20)
        probability = probability * scale
        result_fp32 = torch.zeros_like(z, dtype=torch.float32)
        for expert in range(experts):
            rows, slots = torch.where(selected == expert)
            if rows.numel() == 0:
                continue
            inp = z[rows].to(x.dtype)
            w_gate = w["W_gate"][start + expert].to(x.dtype)
            w_up = w["W_up"][start + expert].to(x.dtype)
            w_down = w["W_down"][start + expert].to(x.dtype)
            active = activation_fn(inp @ w_gate, inp @ w_up, x.dtype)
            value = (active @ w_down).float() * probability[rows, slots, None]
            result_fp32 = result_fp32.index_add(0, rows, value)
        outputs.append(result_fp32.to(x.dtype))
    out_2d = torch.cat(outputs, dim=-1)
    return out_2d if len(orig_shape) == 2 else out_2d.reshape(*orig_shape[:-1], out_2d.shape[-1])


@pytest.mark.single_rank
def test_validation_guards():
    with pytest.raises(ValueError, match="Invalid multi-head MoE dimensions"):
        MultiHeadLatentMoE(30, 4, 8, 2, 16, torch.float32)
    with pytest.raises(ValueError, match="Invalid multi-head MoE dimensions"):
        MultiHeadLatentMoE(32, 4, 4, 5, 16, torch.float32)
    with pytest.raises(ValueError, match="hp_size must be a positive integer"):
        split_ep_into_hp_and_inner_ep(None, 0)
    with pytest.raises(ValueError, match="requires an explicit EP process group"):
        split_ep_into_hp_and_inner_ep(None, 2)

    moe = MultiHeadLatentMoE(32, 2, 4, 2, 16, torch.float32)
    with pytest.raises(ValueError, match="Expected hidden shape"):
        moe(torch.randn(32))
    with pytest.raises(ValueError, match="Expected hidden shape"):
        moe(torch.randn(4, 16))


@pytest.mark.single_rank
def test_cpu_initialization_precision_seed_and_meta():
    for dtype in (torch.float32, torch.bfloat16):
        torch.manual_seed(197)
        module = MultiHeadLatentMoE(256, 2, 16, 2, 256, dtype)
        torch.manual_seed(197)
        repeated = MultiHeadLatentMoE(256, 2, 16, 2, 256, dtype)
        for name, parameter in module.named_parameters():
            assert parameter.dtype == (torch.float32 if name == "gate" else dtype)
            assert torch.isfinite(parameter).all().item(), name
            torch.testing.assert_close(
                parameter, dict(repeated.named_parameters())[name], rtol=0, atol=0
            )
        torch.manual_seed(197)
        for name, parameter in module.named_parameters():
            reference = torch.empty(parameter.shape, dtype=torch.float32).normal_(std=0.02)
            torch.testing.assert_close(parameter, reference.to(parameter.dtype), rtol=0, atol=0)
            if name != "gate":
                assert abs(parameter.float().mean().item()) < 1e-4
                assert abs(parameter.float().std().item() - 0.02) < 2e-4
        assert module.gate.keep_in_fp32
        assert module.router.expert_bias.keep_in_fp32
        assert module.router.expert_bias_ema.keep_in_fp32

    with torch.device("meta"):
        meta_module = MultiHeadLatentMoE(32, 2, 4, 2, 16, torch.bfloat16)
    assert all(parameter.is_meta for parameter in meta_module.parameters())
    assert meta_module.gate.dtype == torch.float32
    assert meta_module.gate_proj.weight.dtype == torch.bfloat16


@pytest.mark.single_rank
@pytest.mark.parametrize("top_k", [1, 2])
@pytest.mark.parametrize("shape", [(13, 32), (5, 3, 32), (0, 32)])
def test_cpu_dtype_conversion_and_shapes_match_oracle(top_k: int, shape: tuple[int, ...]):
    torch.manual_seed(71 + top_k)
    module = MultiHeadLatentMoE(32, 2, 4, top_k, 16, torch.bfloat16)
    with torch.no_grad():
        module.router.expert_bias.copy_(torch.linspace(-0.1, 0.1, 8))

    for dtype in (torch.float32, torch.bfloat16):
        module.to(dtype=dtype, device="cpu")
        assert module.expert_dtype == dtype
        hidden = torch.randn(*shape, dtype=dtype, requires_grad=True)
        reference_input = hidden.detach().clone().requires_grad_(True)
        weights = {
            _reference_parameter_name(name): value.detach().clone().requires_grad_(True)
            for name, value in module.named_parameters()
        }
        weights.update({name: value.detach().clone() for name, value in module.named_buffers()})

        actual = module(hidden)
        expected = _naive_multi_head_moe(reference_input, weights, 2, 4, top_k, 4.9)
        assert actual.shape == shape
        fwd_atol = 1e-3 if dtype == torch.bfloat16 else 2e-5
        bwd_atol = 2e-3 if dtype == torch.bfloat16 else 2e-5
        torch.testing.assert_close(
            actual, expected, rtol=0.01 if dtype == torch.bfloat16 else 1e-5, atol=fwd_atol
        )

        cotangent = torch.randn_like(actual)
        module.zero_grad(set_to_none=True)
        actual.backward(cotangent)
        expected.backward(cotangent)
        tol = 0.025 if dtype == torch.bfloat16 else 2e-5
        torch.testing.assert_close(hidden.grad, reference_input.grad, rtol=tol, atol=bwd_atol)
        for name, parameter in module.named_parameters():
            ref_grad = weights[_reference_parameter_name(name)].grad
            assert parameter.grad is not None
            torch.testing.assert_close(parameter.grad, ref_grad, rtol=tol, atol=bwd_atol, msg=name)
        if hidden.numel() > 0:
            assert module.gate.grad.abs().sum().item() > 0


@pytest.mark.single_rank
def test_custom_activation_fn_and_grouped_expert_linear():
    def custom_swiglu(gate: torch.Tensor, up: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
        return (F.silu(gate.float()) * up.float()).to(out_dtype)

    torch.manual_seed(109)
    module = MultiHeadLatentMoE(24, 3, 4, 2, 12, torch.float32, activation_fn=custom_swiglu)
    hidden = torch.randn(9, 24, dtype=torch.float32, requires_grad=True)
    ref_in = hidden.detach().clone().requires_grad_(True)
    weights = {
        _reference_parameter_name(name): value.detach().clone().requires_grad_(True)
        for name, value in module.named_parameters()
    }
    weights.update({name: value.detach().clone() for name, value in module.named_buffers()})

    actual = module(hidden)
    expected = _naive_multi_head_moe(ref_in, weights, 3, 4, 2, 4.9, activation_fn=custom_swiglu)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=2e-5)

    proj = GroupedExpertLinear(3, 8, 12, torch.float32, is_expert=True)
    assert getattr(proj.weight, "allreduce") is False
    empty_out = proj(torch.zeros((0, 8), dtype=torch.float32, requires_grad=True), [0, 0, 0])
    assert empty_out.shape == (0, 12)
    empty_out.sum().backward()
    assert proj.weight.grad is not None


@pytest.mark.single_rank
@needs_cuda
@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize("heads", [1, 2])
def test_cuda_grouped_expert_routing_and_gradients(fused: bool, heads: int):
    previous_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        torch.manual_seed(59)
        module = MultiHeadLatentMoE(
            32 * heads,
            heads,
            4,
            2,
            16,
            torch.bfloat16,
            moe_permute_fusion=fused,
            moe_router_fusion=fused,
        ).cuda()
        with torch.no_grad():
            module.router.expert_bias.copy_(
                torch.linspace(-0.1, 0.1, heads * 4, device="cuda", dtype=torch.float32)
            )
        hidden = torch.randn(
            17, 32 * heads, device="cuda", dtype=torch.bfloat16, requires_grad=True
        )
        reference_input = hidden.detach().clone().requires_grad_(True)
        weights = {
            _reference_parameter_name(name): value.detach().clone().requires_grad_(True)
            for name, value in module.named_parameters()
        }
        weights.update({name: value.detach().clone() for name, value in module.named_buffers()})

        actual = module(hidden)
        expected = _naive_multi_head_moe(reference_input, weights, heads, 4, 2, 4.9)
        torch.testing.assert_close(actual, expected, rtol=0.01, atol=1e-3)

        grad = torch.randn_like(actual)
        actual.backward(grad)
        expected.backward(grad)
        torch.testing.assert_close(hidden.grad, reference_input.grad, rtol=0.025, atol=2e-3)
        for name, parameter in module.named_parameters():
            torch.testing.assert_close(
                parameter.grad,
                weights[_reference_parameter_name(name)].grad,
                rtol=0.025,
                atol=2e-3,
                msg=name,
            )
        assert module.gate.grad.abs().sum().item() > 0
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous_tf32


def _gloo_hp_ep_worker(
    rank: int,
    world_size: int,
    port: int,
    hp_size: int,
    top_k: int,
    init_sd: dict[str, torch.Tensor],
    samples: list[tuple[torch.Tensor, torch.Tensor]],
    ref_outs: list[torch.Tensor],
    ref_grads: dict[str, torch.Tensor],
) -> None:
    if os.path.exists("/sys/class/net/lo"):
        os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")
    dist.init_process_group(
        "gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world_size
    )
    try:
        ep_group = dist.new_group(ranks=list(range(world_size)))
        hp_group, inner_ep_group = split_ep_into_hp_and_inner_ep(ep_group, hp_size)
        num_heads, num_experts, head_dim, inter = 4, 4, 8, 12
        hidden_size = num_heads * head_dim
        model = MultiHeadLatentMoE(
            hidden_size,
            num_heads,
            num_experts,
            top_k,
            inter,
            torch.float32,
            ep_group=inner_ep_group,
            hp_group=hp_group,
        )
        total_experts = num_heads * num_experts
        local_experts = total_experts // world_size
        start, end = rank * local_experts, (rank + 1) * local_experts
        local_sd = {
            k: (
                v[start:end].clone()
                if k in ("gate_proj.weight", "up_proj.weight", "down_proj.weight")
                else v.clone()
            )
            for k, v in init_sd.items()
        }
        model.load_state_dict(local_sd, strict=True)
        model.zero_grad()

        inp, cot = samples[rank]
        inp = inp.detach().clone().requires_grad_(True)
        hp_splits = (
            gather_group_row_counts(inp.shape[0], inp.device, hp_group)
            if hp_group is not None
            else None
        )
        out = model(inp, hp_splits=hp_splits)
        torch.testing.assert_close(out, ref_outs[rank], rtol=1e-5, atol=1e-5)

        ((out * cot).sum() / world_size).backward()
        for name, param in model.named_parameters():
            grad = param.grad.detach().clone()
            if not getattr(param, "allreduce", True):
                torch.testing.assert_close(
                    grad, ref_grads[name][start:end], rtol=1e-5, atol=1e-5, msg=name
                )
            else:
                dist.all_reduce(grad, op=dist.ReduceOp.SUM)
                torch.testing.assert_close(grad, ref_grads[name], rtol=1e-5, atol=1e-5, msg=name)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(
    dist.is_initialized() or "RANK" in os.environ,
    reason="covered natively on NCCL under torchrun; standalone Gloo spawn for single-process pytest",
)
@pytest.mark.parametrize("top_k", [1, 2])
def test_variable_length_gloo_hp_and_inner_ep_match_single_rank_oracle(top_k: int):
    num_heads, num_experts, head_dim, inter = 4, 4, 8, 12
    hidden_size = num_heads * head_dim
    torch.manual_seed(1234 + top_k)
    ref_model = MultiHeadLatentMoE(hidden_size, num_heads, num_experts, top_k, inter, torch.float32)
    with torch.no_grad():
        ref_model.router.expert_bias.copy_(torch.linspace(-0.08, 0.08, num_heads * num_experts))
    init_sd = {k: v.detach().clone() for k, v in ref_model.state_dict().items()}

    # Include a 0-token rank alongside uneven non-empty ranks.
    samples = []
    for idx, rows in enumerate([0, 7, 3, 5]):
        g = torch.Generator().manual_seed(900 + idx)
        x = torch.randn(rows, hidden_size, generator=g, dtype=torch.float32)
        cot = torch.randn(rows, hidden_size, generator=g, dtype=torch.float32)
        samples.append((x, cot))

    ref_outs = []
    ref_model.zero_grad()
    for x, cot in samples:
        x_req = x.detach().clone().requires_grad_(True)
        out = ref_model(x_req)
        ref_outs.append(out.detach().clone())
        ((out * cot).sum() / len(samples)).backward()
    ref_grads = {k: p.grad.detach().clone() for k, p in ref_model.named_parameters()}

    for hp_size in (4, 2, 1):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        mp.spawn(
            _gloo_hp_ep_worker,
            args=(4, port, hp_size, top_k, init_sd, samples, ref_outs, ref_grads),
            nprocs=4,
            join=True,
        )


class TestMultiHeadLatentMoEDistributedCUDA:
    """Validate real NCCL HP x inner-EP execution, MFSDP v2, and GPTModel integration."""

    @needs_cuda
    def test_nccl_hp_ep_and_shared_expert_overlap_match_single_rank(self):
        Utils.initialize_model_parallel(1, 1, expert_model_parallel_size=Utils.world_size)
        previous_tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            ep = Utils.world_size
            rank = dist.get_rank()
            ep_group = parallel_state.get_expert_model_parallel_group() if ep > 1 else None
            num_heads = max(2, ep)
            num_experts, top_k, head_dim, inter = 4, 2, 16, 32
            hidden_size = num_heads * head_dim

            torch.manual_seed(2026)
            ref_moe = MultiHeadLatentMoE(
                hidden_size, num_heads, num_experts, top_k, inter, torch.bfloat16
            ).cuda()
            ref_shared = nn.Linear(
                hidden_size, hidden_size, bias=False, dtype=torch.bfloat16
            ).cuda()
            init_moe_sd = {k: v.detach().clone() for k, v in ref_moe.state_dict().items()}
            init_shared_w = ref_shared.weight.detach().clone()

            samples = []
            for r in range(ep):
                g = torch.Generator(device="cuda").manual_seed(500 + r)
                rows = 0 if (ep > 1 and r == 0) else (4 + 2 * r)
                x = torch.randn(rows, hidden_size, device="cuda", generator=g, dtype=torch.bfloat16)
                cot = torch.randn(
                    rows, hidden_size, device="cuda", generator=g, dtype=torch.bfloat16
                )
                samples.append((x, cot))

            ref_moe.zero_grad()
            ref_shared.zero_grad()
            ref_outs = []
            ref_grads = {
                k: torch.zeros_like(p, dtype=torch.float32) for k, p in ref_moe.named_parameters()
            }
            ref_shared_grad = torch.zeros_like(ref_shared.weight, dtype=torch.float32)
            for x, cot in samples:
                ref_moe.zero_grad(set_to_none=True)
                ref_shared.zero_grad(set_to_none=True)
                x_req = x.detach().clone().requires_grad_(True)
                y = ref_moe(x_req) + ref_shared(x_req)
                ref_outs.append(y.detach().clone())
                ((y.float() * cot.float()).sum() / ep).backward()
                for k, p in ref_moe.named_parameters():
                    ref_grads[k] += p.grad.detach().float()
                ref_shared_grad += ref_shared.weight.grad.detach().float()

            hp_candidates = sorted({1, ep} | ({2} if ep % 2 == 0 else set()))
            total_experts = num_heads * num_experts
            local_experts = total_experts // ep
            start, end = rank * local_experts, (rank + 1) * local_experts

            for hp_size in hp_candidates:
                hp_group, inner_ep_group = split_ep_into_hp_and_inner_ep(ep_group, hp_size)
                moe = MultiHeadLatentMoE(
                    hidden_size,
                    num_heads,
                    num_experts,
                    top_k,
                    inter,
                    torch.bfloat16,
                    ep_group=inner_ep_group,
                    hp_group=hp_group,
                    moe_permute_fusion=True,
                    moe_router_fusion=True,
                ).cuda()
                local_sd = {
                    k: (
                        v[start:end].clone()
                        if k in ("gate_proj.weight", "up_proj.weight", "down_proj.weight")
                        else v.clone()
                    )
                    for k, v in init_moe_sd.items()
                }
                moe.load_state_dict(local_sd, strict=True)
                shared = nn.Linear(
                    hidden_size, hidden_size, bias=False, dtype=torch.bfloat16
                ).cuda()
                with torch.no_grad():
                    shared.weight.copy_(init_shared_w)

                x_local = samples[rank][0].detach().clone().requires_grad_(True)
                cot_local = samples[rank][1]
                shared_stream = torch.cuda.Stream(device=x_local.device)
                x_local.record_stream(shared_stream)
                record_module_params_on_stream(shared, shared_stream)

                if ep > 1:
                    holder: list[torch.Tensor] = []
                    out_routed = moe(
                        x_local,
                        shared_stream=shared_stream,
                        on_dispatch_comm=make_shared_expert_overlap_hook(
                            lambda x_in=x_local, mod=shared: mod(x_in), holder, shared_stream
                        ),
                    )
                    torch.cuda.current_stream().wait_stream(shared_stream)
                    shared_out = holder[0]
                    shared_out.record_stream(torch.cuda.current_stream())
                    out_total = out_routed + shared_out
                else:
                    out_total = moe(x_local) + shared(x_local)

                torch.testing.assert_close(out_total, ref_outs[rank], rtol=0.015, atol=2e-3)
                ((out_total.float() * cot_local.float()).sum() / ep).backward()

                shared_grad = shared.weight.grad.detach().float()
                if ep > 1:
                    dist.all_reduce(shared_grad, op=dist.ReduceOp.SUM)
                torch.testing.assert_close(shared_grad, ref_shared_grad, rtol=0.025, atol=3e-3)

                for name, param in moe.named_parameters():
                    grad = param.grad.detach().float()
                    if not getattr(param, "allreduce", True):
                        torch.testing.assert_close(
                            grad, ref_grads[name][start:end], rtol=0.03, atol=3e-3, msg=name
                        )
                    else:
                        if ep > 1:
                            dist.all_reduce(grad, op=dist.ReduceOp.SUM)
                        torch.testing.assert_close(
                            grad, ref_grads[name], rtol=0.03, atol=3e-3, msg=name
                        )
        finally:
            torch.backends.cuda.matmul.allow_tf32 = previous_tf32
            Utils.destroy_model_parallel()

    @needs_cuda
    def test_mfsdp_v2_grouped_expert_two_adam_steps_cuda(self):
        """MFSDP v2 shards GroupedExpertLinear as an independent unit across two Adam steps."""
        from megatron.core.distributed import DistributedDataParallelConfig
        from megatron.core.distributed.fsdp.mcore_adapter_v2 import FullyShardedDataParallelV2
        from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental.module import FsdpModule
        from megatron.core.optimizer import OptimizerConfig, get_megatron_optimizer
        from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
        from megatron.core.transformer.module import MegatronModule
        from tests.unit_tests.distributed.mfsdp_v2.mcore_training_utils import (
            run_forward_backward_on_microbatches,
        )

        if Utils.world_size < 2:
            pytest.skip("MFSDP v2 test requires >= 2 GPUs")

        Utils.initialize_model_parallel(1, 1, expert_model_parallel_size=1)

        class _ProjectionWrapper(MegatronModule):
            def __init__(self, cfg, experts, width, inter):
                super().__init__(cfg)
                self.projection = GroupedExpertLinear(experts, width, inter, torch.bfloat16)

            def forward(self, inputs, split_sizes):
                return torch.utils.checkpoint.checkpoint(
                    self.projection, inputs, split_sizes, use_reentrant=False
                )

        previous_tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            torch.manual_seed(197)
            model_parallel_cuda_manual_seed(197)
            experts, width, inter = 16, 32, 64
            active_experts, rows_per_expert = 8, 2
            cfg = TransformerConfig(
                num_layers=1,
                hidden_size=width,
                num_attention_heads=1,
                kv_channels=width,
                ffn_hidden_size=inter,
                bf16=True,
                params_dtype=torch.bfloat16,
                attention_dropout=0.0,
                hidden_dropout=0.0,
                gradient_accumulation_fusion=False,
            )
            groups = ProcessGroupCollection.use_mpu_process_groups()
            candidate = _ProjectionWrapper(cfg, experts, width, inter).cuda()
            reference = nn.Parameter(
                candidate.projection.weight[:active_experts].detach().float().clone()
            )
            wrapped = FullyShardedDataParallelV2(
                config=cfg,
                ddp_config=DistributedDataParallelConfig(
                    use_megatron_fsdp=True,
                    megatron_fsdp_version=2,
                    data_parallel_sharding_strategy="optim_grads_params",
                    use_distributed_optimizer=False,
                    overlap_grad_reduce=False,
                    overlap_param_gather=False,
                    suggested_communication_unit_size=0,
                    megatron_fsdp_main_params_dtype=torch.float32,
                    megatron_fsdp_main_grads_dtype=torch.float32,
                    megatron_fsdp_grad_comm_dtype=torch.float32,
                ),
                module=candidate,
                pg_collection=groups,
            )
            assert isinstance(wrapped.module.projection, FsdpModule)
            optimizer = get_megatron_optimizer(
                OptimizerConfig(
                    optimizer="adam",
                    lr=1e-3,
                    weight_decay=0.0,
                    bf16=True,
                    params_dtype=torch.bfloat16,
                    clip_grad=0.01,
                    adam_beta1=0.9,
                    adam_beta2=0.95,
                    use_distributed_optimizer=False,
                    use_precision_aware_optimizer=True,
                ),
                [wrapped],
            )
            optimizer.reload_model_params()
            ref_opt = torch.optim.AdamW(
                [reference], lr=1e-3, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0
            )
            split_sizes = torch.zeros((experts,), device="cuda", dtype=torch.int64)
            split_sizes[:active_experts] = rows_per_expert
            for _ in range(2):
                optimizer.zero_grad()
                ref_opt.zero_grad(set_to_none=True)
                inputs = torch.randn(
                    active_experts * rows_per_expert, width, device="cuda", dtype=torch.bfloat16
                )
                cot = torch.randn(active_experts * rows_per_expert, inter, device="cuda")
                ref_out = torch.cat(
                    [
                        inputs[i * rows_per_expert : (i + 1) * rows_per_expert]
                        @ reference[i].to(torch.bfloat16)
                        for i in range(active_experts)
                    ]
                )
                expected_loss = (ref_out * cot).mean()
                expected_loss.backward()
                losses = run_forward_backward_on_microbatches(
                    wrapped, lambda x=inputs, c=cot: (wrapped(x, split_sizes) * c).mean()
                )
                torch.testing.assert_close(losses[0], expected_loss.detach(), rtol=2e-3, atol=2e-4)
                torch.nn.utils.clip_grad_norm_([reference], 0.01)
                ref_opt.step()
                success, _, _ = optimizer.step()
                assert success
        finally:
            torch.backends.cuda.matmul.allow_tf32 = previous_tf32
            Utils.destroy_model_parallel()

    @needs_cuda
    def test_multi_head_latent_moe_layer_gpt_and_fsdp_dtensor_cuda(self):
        """8-GPU NCCL test: MultiHeadLatentMoELayer (EP=4, HP=2), MFSDP v2, 2D DTensor, GPTModel."""
        from torch.distributed import DeviceMesh
        from torch.distributed._tensor import DTensor
        from torch.distributed.tensor.placement_types import Shard

        from megatron.core.distributed import DistributedDataParallelConfig
        from megatron.core.distributed.fsdp.mcore_adapter_v2 import FullyShardedDataParallelV2
        from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental.module import FsdpModule
        from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
        from tests.unit_tests.distributed.mfsdp_v2.mcore_training_utils import (
            run_forward_backward_on_microbatches,
        )

        world = Utils.world_size
        ep_size = 4 if (world >= 4 and world % 4 == 0) else world
        hp_size = 2 if ep_size % 2 == 0 else 1
        Utils.initialize_model_parallel(1, 1, expert_model_parallel_size=ep_size)
        previous_tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            rank = dist.get_rank()
            pgs = ProcessGroupCollection.use_mpu_process_groups()
            single_group = [dist.new_group(ranks=[r]) for r in range(world)][rank]
            single_pgs = ProcessGroupCollection()
            for field_name in (
                "tp",
                "pp",
                "mp",
                "embd",
                "pos_embd",
                "cp",
                "tp_cp",
                "ep",
                "expt_tp",
                "tp_ep",
                "tp_ep_pp",
                "dp",
                "dp_cp",
                "expt_dp",
            ):
                setattr(single_pgs, field_name, single_group)

            base_kwargs = dict(
                num_layers=2,
                hidden_size=64,
                num_attention_heads=4,
                ffn_hidden_size=128,
                moe_ffn_hidden_size=96,
                num_moe_experts=4,
                moe_router_topk=2,
                moe_router_topk_scaling_factor=2.5,
                moe_router_score_function="sigmoid",
                moe_router_enable_expert_bias=True,
                moe_router_bias_update_rate=1e-2,
                moe_latent_size=32,
                moe_use_norm_before_up_proj=True,
                moe_num_heads=4,
                moe_shared_expert_intermediate_size=64,
                moe_layer_freq=[0, 1],
                gated_linear_unit=True,
                activation_func=F.silu,
                add_bias_linear=False,
                hidden_dropout=0.0,
                attention_dropout=0.0,
                transformer_impl="local",
                attention_backend=AttnBackend.unfused,
                params_dtype=torch.float32,
                gradient_accumulation_fusion=False,
            )
            torch.manual_seed(555)
            model_parallel_cuda_manual_seed(555)
            ref_cfg = TransformerConfig(
                **base_kwargs, expert_model_parallel_size=1, moe_head_parallel_size=1
            )
            ref_spec = get_gpt_layer_local_spec(num_experts=4, moe_grouped_gemm=True)
            ref_layer = TransformerLayer(
                config=ref_cfg,
                submodules=ref_spec.submodules,
                layer_number=2,
                pg_collection=single_pgs,
            )
            assert isinstance(ref_layer.mlp, MultiHeadLatentMoELayer)
            assert ref_layer.is_moe_layer

            collector = FsdpUnitCollector()
            units = collector.collect(nn.Sequential(ref_layer))
            moe_mlp = ref_layer.mlp.moe_mlp
            assert units[:4] == [moe_mlp.gate_proj, moe_mlp.up_proj, moe_mlp.down_proj, ref_layer]

            dist_cfg = TransformerConfig(
                **base_kwargs, expert_model_parallel_size=ep_size, moe_head_parallel_size=hp_size
            )
            dist_layer = TransformerLayer(
                config=dist_cfg, submodules=ref_spec.submodules, layer_number=2, pg_collection=pgs
            )
            ep_rank = pgs.ep.rank() if ep_size > 1 else 0
            total_experts = 4 * 4
            local_experts = total_experts // ep_size
            s_idx, e_idx = ep_rank * local_experts, (ep_rank + 1) * local_experts
            sliced_sd = {}
            for k, v in ref_layer.mlp.state_dict().items():
                if k.endswith(("gate_proj.weight", "up_proj.weight", "down_proj.weight")):
                    sliced_sd[k] = v[s_idx:e_idx].clone()
                else:
                    sliced_sd[k] = v.clone() if isinstance(v, torch.Tensor) else v
            dist_layer.mlp.load_state_dict(sliced_sd, strict=True)

            rank_inputs, rank_cots = [], []
            for r in range(ep_size):
                g = torch.Generator(device="cuda").manual_seed(777 + r)
                rank_inputs.append(
                    torch.randn(3 + r, 2, 64, device="cuda", generator=g, dtype=torch.float32)
                )
                rank_cots.append(
                    torch.randn(3 + r, 2, 64, device="cuda", generator=g, dtype=torch.float32)
                )

            ref_outs = []
            for r in range(ep_size):
                x_r = rank_inputs[r].detach().clone().requires_grad_(True)
                y_r, _ = ref_layer.mlp(x_r)
                ref_outs.append(y_r.detach().clone())
                ((y_r * rank_cots[r]).sum() / ep_size).backward()

            x_local = rank_inputs[ep_rank].detach().clone().requires_grad_(True)
            y_local, bias_local = dist_layer.mlp(x_local)
            assert bias_local is None
            torch.testing.assert_close(y_local, ref_outs[ep_rank], rtol=1e-5, atol=1e-5)
            ((y_local * rank_cots[ep_rank]).sum() / ep_size).backward()

            for k, p in dist_layer.mlp.named_parameters():
                grad = p.grad.detach().clone()
                ref_grad = dict(ref_layer.mlp.named_parameters())[k].grad.detach()
                if not getattr(p, "allreduce", True):
                    torch.testing.assert_close(
                        grad, ref_grad[s_idx:e_idx], rtol=1e-5, atol=1e-5, msg=k
                    )
                else:
                    if ep_size > 1:
                        dist.all_reduce(grad, group=pgs.ep)
                    torch.testing.assert_close(grad, ref_grad, rtol=1e-5, atol=1e-5, msg=k)

            # Verify expert_bias global-batch update matches across HP x inner-EP (normalize by expt_dp).
            edp_size = pgs.expt_dp.size() if pgs.expt_dp is not None else 1
            updated_dist_bias = get_updated_expert_bias(
                dist_layer.mlp.router.local_tokens_per_expert.clone() / edp_size,
                dist_layer.mlp.router.expert_bias,
                dist_cfg.moe_router_bias_update_rate,
                tp_dp_cp_group=pgs.dp_cp,
            )
            updated_ref_bias = get_updated_expert_bias(
                ref_layer.mlp.router.local_tokens_per_expert.clone(),
                ref_layer.mlp.router.expert_bias,
                ref_cfg.moe_router_bias_update_rate,
                tp_dp_cp_group=single_group,
            )
            torch.testing.assert_close(updated_dist_bias, updated_ref_bias, rtol=0, atol=0)

            # Verify MFSDP v2 wraps MultiHeadLatentMoELayer projections on expert_dp_mesh when edp > 1.
            if edp_size > 1 and ep_size > 1:
                fsdp_layer = TransformerLayer(
                    config=dist_cfg,
                    submodules=ref_spec.submodules,
                    layer_number=2,
                    pg_collection=pgs,
                )
                wrapped_layer = FullyShardedDataParallelV2(
                    config=dist_cfg,
                    ddp_config=DistributedDataParallelConfig(
                        use_megatron_fsdp=True,
                        megatron_fsdp_version=2,
                        data_parallel_sharding_strategy="optim_grads_params",
                        use_distributed_optimizer=False,
                        overlap_grad_reduce=False,
                        overlap_param_gather=False,
                        suggested_communication_unit_size=0,
                        megatron_fsdp_main_params_dtype=torch.float32,
                        megatron_fsdp_main_grads_dtype=torch.float32,
                        megatron_fsdp_grad_comm_dtype=torch.float32,
                    ),
                    module=fsdp_layer,
                    pg_collection=pgs,
                )
                assert isinstance(wrapped_layer.module.mlp.moe_mlp.gate_proj, FsdpModule)
                mb_in = torch.randn(4, 2, 64, device="cuda", dtype=torch.float32)
                mb_mask = torch.zeros((2, 1, 4, 4), dtype=torch.bool, device="cuda")
                losses = run_forward_backward_on_microbatches(
                    wrapped_layer,
                    lambda x=mb_in, m=mb_mask: wrapped_layer(x, attention_mask=m)[0].mean(),
                )
                assert torch.isfinite(losses[0])

                # Verify 2D (ep, expert_dp) DTensor canonical reconstruction over NCCL groups.
                edp_ranks = dist.get_process_group_ranks(pgs.expt_dp)
                edp_mesh = DeviceMesh.from_group(
                    pgs.expt_dp,
                    device_type="cuda",
                    mesh=torch.tensor(edp_ranks, device="cpu"),
                    mesh_dim_names=("expert_dp",),
                )
                edp_rank = pgs.expt_dp.rank()
                ep_chunk = edp_size * 2
                total_e = ep_size * ep_chunk

                class _DummyCudaModel(nn.Module):
                    def __init__(self):
                        super().__init__()
                        self.proj = GroupedExpertLinear(
                            ep_chunk, 2, 3, torch.float32, is_expert=True, ep_group=pgs.ep
                        ).cuda()

                dummy = _DummyCudaModel()
                canonical = torch.arange(
                    total_e * 2 * 3, device="cuda", dtype=torch.float32
                ).reshape(total_e, 2, 3)
                local_chunk = canonical[ep_rank * ep_chunk : (ep_rank + 1) * ep_chunk][
                    edp_rank * 2 : (edp_rank + 1) * 2
                ].contiguous()
                dt_1d = DTensor.from_local(local_chunk, edp_mesh, [Shard(0)], run_check=False)
                msd = {"module.proj.weight": dt_1d}
                osd = {"state": {"module.proj.weight": {"exp_avg": dt_1d}}}
                new_msd, new_osd = handle_grouped_expert_projections_in_state_dict(dummy, msd, osd)
                assert new_msd["module.proj.weight"].device_mesh.mesh_dim_names == (
                    "ep",
                    "expert_dp",
                )
                assert torch.equal(new_msd["module.proj.weight"].full_tensor(), canonical)
                assert torch.equal(
                    new_osd["state"]["module.proj.weight"]["exp_avg"].full_tensor(), canonical
                )

            # End-to-end TE GPTModel construction & forward/backward with moe_shared_expert_overlap.
            te_gpt_cfg = TransformerConfig(
                num_layers=2,
                hidden_size=64,
                num_attention_heads=4,
                ffn_hidden_size=128,
                moe_ffn_hidden_size=96,
                num_moe_experts=4,
                moe_router_topk=2,
                moe_router_score_function="sigmoid",
                moe_latent_size=32,
                moe_use_norm_before_up_proj=True,
                moe_num_heads=4,
                moe_head_parallel_size=hp_size,
                expert_model_parallel_size=ep_size,
                moe_shared_expert_intermediate_size=64,
                moe_shared_expert_overlap=(ep_size > 1),
                moe_layer_freq=[0, 1],
                gated_linear_unit=True,
                activation_func=F.silu,
                add_bias_linear=False,
                bf16=True,
                params_dtype=torch.bfloat16,
                transformer_impl="transformer_engine",
                gradient_accumulation_fusion=False,
            )
            gpt_block_spec = get_gpt_decoder_block_spec(te_gpt_cfg, use_transformer_engine=True)
            gpt = GPTModel(
                config=te_gpt_cfg,
                transformer_layer_spec=gpt_block_spec,
                vocab_size=64,
                max_sequence_length=16,
                pg_collection=pgs,
            ).cuda()
            assert not isinstance(gpt.decoder.layers[0].mlp, MultiHeadLatentMoELayer)
            assert isinstance(gpt.decoder.layers[1].mlp, MultiHeadLatentMoELayer)
            tokens = torch.randint(0, 64, (2, 8), device="cuda")
            pos = torch.arange(8, device="cuda").unsqueeze(0).expand(2, 8)
            mask = torch.zeros((2, 1, 8, 8), dtype=torch.bool, device="cuda")
            logits = gpt(tokens, pos, mask)
            assert logits.shape == (2, 8, 64)
            logits.float().sum().backward()
            assert gpt.decoder.layers[1].mlp.moe_mlp.gate_proj.weight.grad is not None
        finally:
            torch.backends.cuda.matmul.allow_tf32 = previous_tf32
            Utils.destroy_model_parallel()


def _make_dummy_pg_collection(
    *, ep_group=None, tp_group=None, dp_cp_group=None, expt_dp_group=None
) -> ProcessGroupCollection:
    pgs = ProcessGroupCollection()
    pgs.tp = tp_group
    pgs.pp = None
    pgs.cp = None
    pgs.ep = ep_group
    pgs.expt_tp = tp_group
    pgs.dp = dp_cp_group
    pgs.dp_cp = dp_cp_group
    pgs.expt_dp = expt_dp_group
    return pgs


@pytest.mark.single_rank
def test_transformer_config_and_cli_validation(monkeypatch):
    """CLI and TransformerConfig accept non-divisible per-head experts under HP and reject bad dims."""
    from megatron.training.argument_utils import core_transformer_config_from_args
    from megatron.training.arguments import parse_args, validate_args

    cli = [
        "pretrain_gpt.py",
        "--num-layers",
        "2",
        "--hidden-size",
        "384",
        "--num-attention-heads",
        "6",
        "--seq-length",
        "32",
        "--max-position-embeddings",
        "32",
        "--micro-batch-size",
        "1",
        "--global-batch-size",
        "12",
        "--swiglu",
        "--num-experts",
        "256",
        "--moe-ffn-hidden-size",
        "128",
        "--moe-router-topk",
        "6",
        "--moe-router-topk-scaling-factor",
        "4.9",
        "--moe-latent-size",
        "192",
        "--moe-num-heads",
        "12",
        "--moe-head-parallel-size",
        "4",
        "--expert-model-parallel-size",
        "12",
        "--transformer-impl",
        "local",
    ]
    monkeypatch.setattr("sys.argv", cli)
    monkeypatch.setenv("WORLD_SIZE", "12")
    monkeypatch.setenv("RANK", "0")
    args = parse_args()
    validate_args(args)
    cfg = core_transformer_config_from_args(args)
    assert cfg.moe_num_heads == 12
    assert cfg.moe_head_parallel_size == 4
    assert cfg.moe_latent_size == 192
    assert cfg.moe_router_topk_scaling_factor == pytest.approx(4.9)

    with pytest.raises(ValueError, match="moe_num_heads"):
        TransformerConfig(
            num_layers=1, hidden_size=32, num_attention_heads=2, moe_head_parallel_size=2
        )
    with pytest.raises(ValueError, match="divisible by moe_num_heads"):
        TransformerConfig(
            num_layers=1,
            hidden_size=32,
            num_attention_heads=2,
            num_moe_experts=4,
            moe_ffn_hidden_size=64,
            moe_latent_size=30,
            moe_num_heads=4,
            gated_linear_unit=True,
        )
    with pytest.raises(ValueError, match="gated_linear_unit"):
        TransformerConfig(
            num_layers=1,
            hidden_size=32,
            num_attention_heads=2,
            num_moe_experts=4,
            moe_ffn_hidden_size=64,
            moe_num_heads=4,
            gated_linear_unit=False,
        )
    with pytest.raises(ValueError, match="dynamic token dispatch"):
        TransformerConfig(
            num_layers=1,
            hidden_size=32,
            num_attention_heads=2,
            num_moe_experts=4,
            moe_ffn_hidden_size=64,
            moe_num_heads=4,
            gated_linear_unit=True,
            cuda_graph_impl="local",
            cuda_graph_modules=["moe"],
        )


def _gloo_gpt_and_dtensor_worker(rank: int, world_size: int, port: int) -> None:
    from torch.distributed import DeviceMesh
    from torch.distributed._tensor import DTensor
    from torch.distributed.tensor.placement_types import Shard

    if os.path.exists("/sys/class/net/lo"):
        os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")
    dist.init_process_group(
        backend="gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world_size
    )
    try:
        full_group = dist.new_group(ranks=list(range(world_size)))
        single_group = [dist.new_group(ranks=[r]) for r in range(world_size)][rank]

        # 1) End-to-end MultiHeadLatentMoELayer inside TransformerLayer: EP=4, HP=2 vs EP=1, HP=1
        base_kwargs = dict(
            num_layers=2,
            hidden_size=32,
            num_attention_heads=2,
            ffn_hidden_size=64,
            moe_ffn_hidden_size=48,
            num_moe_experts=4,
            moe_router_topk=2,
            moe_router_topk_scaling_factor=2.5,
            moe_router_score_function="sigmoid",
            moe_router_enable_expert_bias=True,
            moe_router_bias_update_rate=1e-2,
            moe_latent_size=24,
            moe_use_norm_before_up_proj=True,
            moe_num_heads=4,
            moe_shared_expert_intermediate_size=32,
            moe_layer_freq=[0, 1],
            gated_linear_unit=True,
            activation_func=F.silu,
            add_bias_linear=False,
            hidden_dropout=0.0,
            attention_dropout=0.0,
            transformer_impl="local",
            attention_backend=AttnBackend.unfused,
            params_dtype=torch.float32,
            use_cpu_initialization=True,
        )
        torch.manual_seed(555)
        ref_cfg = TransformerConfig(
            **base_kwargs, expert_model_parallel_size=1, moe_head_parallel_size=1
        )
        ref_pgs = _make_dummy_pg_collection(
            ep_group=single_group, tp_group=single_group, dp_cp_group=full_group
        )
        ref_spec = get_gpt_layer_local_spec(num_experts=4, moe_grouped_gemm=True)
        ref_layer = TransformerLayer(
            config=ref_cfg, submodules=ref_spec.submodules, layer_number=2, pg_collection=ref_pgs
        )
        assert isinstance(ref_layer.mlp, MultiHeadLatentMoELayer)
        assert ref_layer.is_moe_layer

        # Verify FsdpUnitCollector extracts each projection before the TransformerLayer.
        collector = FsdpUnitCollector()
        units = collector.collect(nn.Sequential(ref_layer))
        moe_mlp = ref_layer.mlp.moe_mlp
        assert units[:4] == [moe_mlp.gate_proj, moe_mlp.up_proj, moe_mlp.down_proj, ref_layer]

        # Build 4-rank EP=4, HP=2 layer and slice weights from ref_layer.
        dist_cfg = TransformerConfig(
            **base_kwargs, expert_model_parallel_size=world_size, moe_head_parallel_size=2
        )
        dist_pgs = _make_dummy_pg_collection(
            ep_group=full_group, tp_group=single_group, dp_cp_group=full_group
        )
        dist_layer = TransformerLayer(
            config=dist_cfg, submodules=ref_spec.submodules, layer_number=2, pg_collection=dist_pgs
        )
        total_experts = 4 * 4
        local_experts = total_experts // world_size
        s_idx, e_idx = rank * local_experts, (rank + 1) * local_experts
        sliced_sd = {}
        for k, v in ref_layer.mlp.state_dict().items():
            if k.endswith(("gate_proj.weight", "up_proj.weight", "down_proj.weight")):
                sliced_sd[k] = v[s_idx:e_idx].clone()
            else:
                sliced_sd[k] = v.clone() if isinstance(v, torch.Tensor) else v
        dist_layer.mlp.load_state_dict(sliced_sd, strict=True)

        torch.manual_seed(777)
        rank_inputs = [torch.randn(3 + r, 2, 32, dtype=torch.float32) for r in range(world_size)]
        rank_cots = [torch.randn(3 + r, 2, 32, dtype=torch.float32) for r in range(world_size)]

        ref_outs = []
        for r in range(world_size):
            x_r = rank_inputs[r].detach().clone().requires_grad_(True)
            y_r, _ = ref_layer.mlp(x_r)
            ref_outs.append(y_r.detach().clone())
            ((y_r * rank_cots[r]).sum() / world_size).backward()

        x_local = rank_inputs[rank].detach().clone().requires_grad_(True)
        y_local, bias_local = dist_layer.mlp(x_local)
        assert bias_local is None
        torch.testing.assert_close(y_local, ref_outs[rank], rtol=1e-5, atol=1e-5)
        ((y_local * rank_cots[rank]).sum() / world_size).backward()

        for k, p in dist_layer.mlp.named_parameters():
            grad = p.grad.detach().clone()
            ref_grad = dict(ref_layer.mlp.named_parameters())[k].grad.detach()
            if not getattr(p, "allreduce", True):
                torch.testing.assert_close(grad, ref_grad[s_idx:e_idx], rtol=1e-5, atol=1e-5)
            else:
                dist.all_reduce(grad, group=full_group)
                torch.testing.assert_close(grad, ref_grad, rtol=1e-5, atol=1e-5)

        # Verify expert_bias global-batch update matches across HP x inner-EP.
        updated_dist_bias = get_updated_expert_bias(
            dist_layer.mlp.router.local_tokens_per_expert.clone(),
            dist_layer.mlp.router.expert_bias,
            dist_cfg.moe_router_bias_update_rate,
            tp_dp_cp_group=full_group,
        )
        single_tp_dp = single_group
        updated_ref_bias = get_updated_expert_bias(
            ref_layer.mlp.router.local_tokens_per_expert.clone(),
            ref_layer.mlp.router.expert_bias,
            ref_cfg.moe_router_bias_update_rate,
            tp_dp_cp_group=single_tp_dp,
        )
        torch.testing.assert_close(updated_dist_bias, updated_ref_bias, rtol=0, atol=0)

        # 2) Verify handle_grouped_expert_projections_in_state_dict canonical (ep, expert_dp) order
        ep_groups = [dist.new_group([0, 1]), dist.new_group([2, 3])]
        edp_groups = [dist.new_group([0, 2]), dist.new_group([1, 3])]
        ep_g = ep_groups[rank // 2]
        edp_g = edp_groups[rank % 2]
        ep_r = rank % 2
        edp_r = rank // 2
        edp_ranks = dist.get_process_group_ranks(edp_g)
        edp_mesh = DeviceMesh.from_group(
            edp_g, device_type="cpu", mesh=torch.tensor(edp_ranks), mesh_dim_names=("expert_dp",)
        )

        class _DummyModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.proj = GroupedExpertLinear(
                    4, 2, 3, torch.float32, is_expert=True, ep_group=ep_g
                )

        dummy = _DummyModel()
        canonical = torch.arange(8 * 2 * 3, dtype=torch.float32).reshape(8, 2, 3)
        local_chunk = canonical[ep_r * 4 : (ep_r + 1) * 4][edp_r * 2 : (edp_r + 1) * 2].contiguous()
        dt_1d = DTensor.from_local(local_chunk, edp_mesh, [Shard(0)], run_check=False)
        msd = {"module.proj.weight": dt_1d}
        osd = {"state": {"module.proj.weight": {"exp_avg": dt_1d}}}
        new_msd, new_osd = handle_grouped_expert_projections_in_state_dict(dummy, msd, osd)
        assert new_msd["module.proj.weight"].device_mesh.mesh_dim_names == ("ep", "expert_dp")
        assert torch.equal(new_msd["module.proj.weight"].full_tensor(), canonical)
        assert torch.equal(
            new_osd["state"]["module.proj.weight"]["exp_avg"].full_tensor(), canonical
        )

        # 3) End-to-end GPTModel construction & forward/backward on rank 0 with single_group PGs.
        if rank == 0:
            gpt_block_spec = get_gpt_decoder_block_spec(
                ref_cfg, use_transformer_engine=False, pp_rank=0
            )
            gpt_pgs = ProcessGroupCollection()
            for field_name in (
                "tp",
                "pp",
                "mp",
                "embd",
                "pos_embd",
                "cp",
                "tp_cp",
                "ep",
                "expt_tp",
                "tp_ep",
                "tp_ep_pp",
                "dp",
                "dp_cp",
                "expt_dp",
            ):
                setattr(gpt_pgs, field_name, single_group)
            gpt = GPTModel(
                config=ref_cfg,
                transformer_layer_spec=gpt_block_spec,
                vocab_size=64,
                max_sequence_length=16,
                pg_collection=gpt_pgs,
            )
            assert not isinstance(gpt.decoder.layers[0].mlp, MultiHeadLatentMoELayer)
            assert isinstance(gpt.decoder.layers[1].mlp, MultiHeadLatentMoELayer)

            class _CpuCoreAttn(nn.Module):
                def forward(self, query, key, value, *args, **kwargs):
                    del args, kwargs
                    # query/key/value: [S, B, H, D] -> [B, H, S, D] -> [S, B, H * D]
                    q = query.permute(1, 2, 0, 3)
                    k = key.permute(1, 2, 0, 3)
                    v = value.permute(1, 2, 0, 3)
                    out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
                    return out.permute(2, 0, 1, 3).flatten(2)

            for lyr in gpt.decoder.layers:
                lyr.self_attention.core_attention = _CpuCoreAttn()
            tokens = torch.randint(0, 64, (2, 8))
            pos = torch.arange(8).unsqueeze(0).expand(2, 8)
            mask = torch.zeros((2, 1, 8, 8), dtype=torch.bool)
            logits = gpt(tokens, pos, mask)
            assert logits.shape == (2, 8, 64)
            logits.sum().backward()
            assert gpt.decoder.layers[1].mlp.moe_mlp.gate_proj.weight.grad is not None
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(
    dist.is_initialized() or "RANK" in os.environ,
    reason="covered natively on NCCL under torchrun; standalone Gloo spawn for single-process pytest",
)
def test_multi_head_latent_moe_layer_gpt_and_fsdp_dtensor_gloo():
    """End-to-end MultiHeadLatentMoELayer (EP=4, HP=2), GPTModel, and 2D DTensor ckpt on Gloo."""
    world_size = 4
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    mp.spawn(_gloo_gpt_and_dtensor_worker, args=(world_size, port), nprocs=world_size, join=True)
