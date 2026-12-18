# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Unit and distributed parity tests for Multi-Head (Latent) MoE on native ``MoELayer``."""

from __future__ import annotations

import ctypes
import os
import socket

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F
from torch import nn

import megatron.core.transformer.moe.multi_head_latent_moe as mhl_moe_module
from megatron.core import parallel_state
from megatron.core.distributed import DistributedDataParallelConfig, finalize_model_grads
from megatron.core.distributed.finalize_model_grads import reset_model_temporary_tensors
from megatron.core.distributed.fsdp.mcore_fsdp_adapter import FullyShardedDataParallel
from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental import (
    GradientFinalizationMode,
    fully_shard_optimizer,
)
from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental.module import FsdpModule
from megatron.core.models.gpt import GPTModel
from megatron.core.models.gpt.gpt_layer_specs import (
    get_gpt_layer_local_spec,
    get_gpt_layer_local_submodules,
    get_gpt_layer_with_transformer_engine_spec,
)
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.cuda_graphs import CudaGraphModule
from megatron.core.transformer.moe import moe_utils
from megatron.core.transformer.moe.experts import SequentialMLP, TEGroupedMLP
from megatron.core.transformer.moe.fused_a2a import HAVE_DEEP_EP, HAVE_HYBRIDEP, HAVE_TE_EP
from megatron.core.transformer.moe.moe_layer import MoELayer
from megatron.core.transformer.moe.multi_head_latent_moe import MultiHeadTopKRouter
from megatron.core.transformer.spec_utils import get_submodules
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.training.arguments import parse_args, validate_args
from megatron.training.global_vars import unset_global_variables
from tests.unit_tests.test_utilities import Utils

HAVE_TE = moe_utils.HAVE_TE


def _can_run_hybridep_runtime() -> bool:
    """Verify HybridEP is installed and the host kernel driver supports the container CUDA ABI."""
    if not HAVE_HYBRIDEP or not torch.cuda.is_available():
        return False
    cuda_ver = torch.version.cuda or "0.0"
    major = int(cuda_ver.split(".")[0])
    if major >= 13:
        try:
            with open("/proc/driver/nvidia/version", encoding="utf-8") as f:
                first_line = f.readline()
            # Format: "NVRM version: NVIDIA UNIX <arch> Kernel Module  <major>.<minor>..."
            for token in first_line.split():
                parts = token.split(".")
                if len(parts) >= 2 and all(p.isdigit() for p in parts[:2]):
                    if int(parts[0]) < 580:
                        return False
                    break
        except OSError:
            pass
    try:
        libcuda = ctypes.CDLL("libcuda.so.1")
        probe = torch.empty(16, dtype=torch.uint8, device="cuda")
        psize = ctypes.c_size_t(0)
        sym = "cuMemGetAddressRange_v3" if major >= 13 else "cuMemGetAddressRange_v2"
        fn = getattr(libcuda, sym, getattr(libcuda, "cuMemGetAddressRange_v2", None))
        if fn is None:
            return False
        return int(fn(None, ctypes.byref(psize), ctypes.c_uint64(probe.data_ptr()))) == 0
    except OSError:
        return False


class _ReferenceRMSNorm(nn.Module):
    """Explicit PyTorch RMSNorm oracle."""

    def __init__(self, hidden_size: int, eps: float = 1e-5, dtype: torch.dtype = torch.float32):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply RMSNorm in float32 and cast back to input dtype."""
        orig_dtype = x.dtype
        x_fp32 = x.float()
        rms = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_fp32 * rms).to(orig_dtype) * self.weight.to(orig_dtype)


class _ReferenceSwiGLUExpert(nn.Module):
    """Explicit PyTorch SwiGLU (or SiLU) MLP oracle for one expert or shared expert."""

    def __init__(
        self,
        in_features: int,
        ffn_hidden_size: int,
        *,
        gated: bool = True,
        dtype: torch.dtype = torch.float32,
    ):
        super().__init__()
        self.gated = gated
        fc1_out = ffn_hidden_size * 2 if gated else ffn_hidden_size
        self.fc1 = nn.Linear(in_features, fc1_out, bias=False, dtype=dtype)
        self.fc2 = nn.Linear(ffn_hidden_size, in_features, bias=False, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run ``fc1 -> SwiGLU/SiLU -> fc2``."""
        inter = self.fc1(x)
        if self.gated:
            gate, up = inter.chunk(2, dim=-1)
            act = F.silu(gate) * up
        else:
            act = F.silu(inter)
        return self.fc2(act)


class _ReferenceMultiHeadMoE(nn.Module):
    """Independent single-process PyTorch oracle for Multi-Head (Latent) ``MoELayer``."""

    def __init__(self, config: TransformerConfig):
        super().__init__()
        assert config.moe_num_heads is not None
        assert config.num_moe_experts is not None
        self.config = config
        self.num_heads = config.moe_num_heads
        self.num_experts = config.num_moe_experts
        self.experts_per_head = self.num_experts // self.num_heads
        self.routed_width = (
            config.moe_latent_size if config.moe_latent_size is not None else config.hidden_size
        )
        self.head_dim = self.routed_width // self.num_heads
        self.topk = config.moe_router_topk
        self.score_function = config.moe_router_score_function
        self.norm_topk_prob = bool(config.moe_router_pre_softmax is False and self.topk > 1)
        dtype = config.params_dtype

        if config.moe_latent_size is not None:
            self.fc1_latent_proj: nn.Linear | None = nn.Linear(
                config.hidden_size, config.moe_latent_size, bias=False, dtype=dtype
            )
            self.fc2_norm: _ReferenceRMSNorm | None = (
                _ReferenceRMSNorm(config.moe_latent_size, eps=config.layernorm_epsilon, dtype=dtype)
                if config.moe_use_norm_before_up_proj
                else None
            )
            self.fc2_latent_proj: nn.Linear | None = nn.Linear(
                config.moe_latent_size, config.hidden_size, bias=False, dtype=dtype
            )
        else:
            self.fc1_latent_proj = None
            self.fc2_norm = None
            self.fc2_latent_proj = None

        self.router_weight = nn.Parameter(torch.empty(self.num_experts, self.head_dim, dtype=dtype))
        if config.moe_router_enable_expert_bias:
            self.register_buffer(
                "expert_bias", torch.zeros(self.num_experts, dtype=torch.float32), persistent=True
            )
        else:
            self.expert_bias = None

        ffn_size = (
            config.moe_ffn_hidden_size
            if config.moe_ffn_hidden_size is not None
            else config.ffn_hidden_size
        )
        self.experts = nn.ModuleList(
            [
                _ReferenceSwiGLUExpert(
                    self.head_dim, ffn_size, gated=config.gated_linear_unit, dtype=dtype
                )
                for _ in range(self.num_experts)
            ]
        )
        if config.moe_shared_expert_intermediate_size is not None:
            self.shared_experts: _ReferenceSwiGLUExpert | None = _ReferenceSwiGLUExpert(
                config.hidden_size,
                config.moe_shared_expert_intermediate_size,
                gated=config.gated_linear_unit,
                dtype=dtype,
            )
        else:
            self.shared_experts = None

    def forward(
        self, hidden_states: torch.Tensor, padding_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Compute reference Multi-Head (Latent) MoE output."""
        orig_shape = hidden_states.shape
        flat_in = hidden_states.reshape(-1, orig_shape[-1])
        routed_in = self.fc1_latent_proj(flat_in) if self.fc1_latent_proj is not None else flat_in
        tokens = routed_in.shape[0]
        heads = routed_in.view(tokens, self.num_heads, self.head_dim)
        _ = padding_mask  # Native TopKRouter applies padding_mask only to aux loss / bias counts.

        head_outputs: list[torch.Tensor] = []
        for h in range(self.num_heads):
            x_h = heads[:, h, :]
            w_h = self.router_weight[h * self.experts_per_head : (h + 1) * self.experts_per_head]
            logits = F.linear(x_h.float(), w_h.float())
            if self.score_function == "softmax":
                scores = torch.softmax(logits, dim=-1)
                probs, top_idx = torch.topk(scores, k=self.topk, dim=-1)
                if self.topk > 1:
                    probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-20)
            elif self.score_function == "sigmoid":
                scores = torch.sigmoid(logits)
                choice_scores = (
                    scores
                    + self.expert_bias[h * self.experts_per_head : (h + 1) * self.experts_per_head]
                    if self.expert_bias is not None
                    else scores
                )
                _, top_idx = torch.topk(choice_scores, k=self.topk, dim=-1)
                probs = scores.gather(1, top_idx)
                if self.topk > 1:
                    probs = probs / (probs.sum(dim=-1, keepdim=True) + 1e-20)
            else:
                raise ValueError(f"Unsupported score_function={self.score_function}")

            if self.config.moe_router_topk_scaling_factor is not None:
                probs = probs * self.config.moe_router_topk_scaling_factor

            out_h = torch.zeros_like(x_h)
            for e_local in range(self.experts_per_head):
                global_e = h * self.experts_per_head + e_local
                match = top_idx == e_local
                if not match.any():
                    # Touch parameters with zero weight so autograd populates zero grads.
                    out_h = out_h + self.experts[global_e](x_h[:1])[:1].sum() * 0.0
                    continue
                token_ids, slot_ids = torch.nonzero(match, as_tuple=True)
                expert_out = self.experts[global_e](x_h[token_ids])
                weighted = (expert_out.float() * probs[token_ids, slot_ids].unsqueeze(-1)).to(
                    out_h.dtype
                )
                out_h.index_add_(0, token_ids, weighted)
            head_outputs.append(out_h)

        merged = torch.cat(head_outputs, dim=-1)
        if self.fc2_norm is not None:
            merged = self.fc2_norm(merged)
        out = self.fc2_latent_proj(merged) if self.fc2_latent_proj is not None else merged
        if self.shared_experts is not None:
            out = out + self.shared_experts(flat_in)
        return out.view(orig_shape)


def _copy_single_rank_moe_to_reference(layer: MoELayer, ref: _ReferenceMultiHeadMoE) -> None:
    """Copy parameters from a single-rank ``MoELayer`` into ``_ReferenceMultiHeadMoE``."""
    with torch.no_grad():
        if ref.fc1_latent_proj is not None:
            assert layer.fc1_latent_proj is not None
            ref.fc1_latent_proj.weight.copy_(layer.fc1_latent_proj.weight)
        if ref.fc2_norm is not None:
            assert layer.fc2_norm is not None
            ref.fc2_norm.weight.copy_(layer.fc2_norm.weight)
        if ref.fc2_latent_proj is not None:
            assert layer.fc2_latent_proj is not None
            ref.fc2_latent_proj.weight.copy_(layer.fc2_latent_proj.weight)
        ref.router_weight.copy_(layer.router.weight.to(ref.router_weight.dtype))
        if ref.expert_bias is not None and layer.router.expert_bias is not None:
            ref.expert_bias.copy_(layer.router.expert_bias.float())
        if isinstance(layer.experts, SequentialMLP):
            for idx, exp in enumerate(layer.experts.local_experts):
                ref.experts[idx].fc1.weight.copy_(exp.linear_fc1.weight)
                ref.experts[idx].fc2.weight.copy_(exp.linear_fc2.weight)
        elif isinstance(layer.experts, TEGroupedMLP):
            for idx in range(ref.num_experts):
                ref.experts[idx].fc1.weight.copy_(getattr(layer.experts.linear_fc1, f"weight{idx}"))
                ref.experts[idx].fc2.weight.copy_(getattr(layer.experts.linear_fc2, f"weight{idx}"))
        else:
            raise TypeError(f"Unsupported expert container: {type(layer.experts)}")
        if ref.shared_experts is not None:
            assert layer.shared_experts is not None
            ref.shared_experts.fc1.weight.copy_(layer.shared_experts.linear_fc1.weight)
            ref.shared_experts.fc2.weight.copy_(layer.shared_experts.linear_fc2.weight)


def _copy_reference_to_distributed_moe(
    ref: _ReferenceMultiHeadMoE, layer: MoELayer, ep_group: dist.ProcessGroup
) -> None:
    """Copy ``_ReferenceMultiHeadMoE`` weights into a distributed ``MoELayer`` shard."""
    ep_rank = dist.get_rank(ep_group)
    num_local = layer.num_local_experts
    expert_offset = ep_rank * num_local
    with torch.no_grad():
        if ref.fc1_latent_proj is not None:
            assert layer.fc1_latent_proj is not None
            layer.fc1_latent_proj.weight.copy_(ref.fc1_latent_proj.weight)
        if ref.fc2_norm is not None:
            assert layer.fc2_norm is not None
            layer.fc2_norm.weight.copy_(ref.fc2_norm.weight)
        if ref.fc2_latent_proj is not None:
            assert layer.fc2_latent_proj is not None
            layer.fc2_latent_proj.weight.copy_(ref.fc2_latent_proj.weight)
        layer.router.weight.copy_(ref.router_weight.to(layer.router.weight.dtype))
        if layer.router.expert_bias is not None and ref.expert_bias is not None:
            layer.router.expert_bias.copy_(ref.expert_bias.to(layer.router.expert_bias.dtype))
        if isinstance(layer.experts, SequentialMLP):
            for local_idx, exp in enumerate(layer.experts.local_experts):
                src = ref.experts[expert_offset + local_idx]
                exp.linear_fc1.weight.copy_(src.fc1.weight)
                exp.linear_fc2.weight.copy_(src.fc2.weight)
        elif isinstance(layer.experts, TEGroupedMLP):
            for local_idx in range(num_local):
                src = ref.experts[expert_offset + local_idx]
                getattr(layer.experts.linear_fc1, f"weight{local_idx}").copy_(src.fc1.weight)
                getattr(layer.experts.linear_fc2, f"weight{local_idx}").copy_(src.fc2.weight)
        else:
            raise TypeError(f"Unsupported expert container: {type(layer.experts)}")
        if ref.shared_experts is not None:
            assert layer.shared_experts is not None
            layer.shared_experts.linear_fc1.weight.copy_(ref.shared_experts.fc1.weight)
            layer.shared_experts.linear_fc2.weight.copy_(ref.shared_experts.fc2.weight)


def _make_moe_layer(config: TransformerConfig) -> MoELayer:
    """Build native ``MoELayer`` with TE or local submodules matching ``config``."""
    assert config.num_moe_experts is not None
    if config.moe_grouped_gemm and HAVE_TE:
        mlp_spec = get_gpt_layer_with_transformer_engine_spec(
            num_experts=config.num_moe_experts, moe_grouped_gemm=True
        ).submodules.mlp
    else:
        config.moe_grouped_gemm = False
        mlp_spec = get_gpt_layer_local_submodules(
            num_experts=config.num_moe_experts, moe_grouped_gemm=False
        ).mlp
    layer = MoELayer(config, get_submodules(mlp_spec))
    layer.set_layer_number(1)
    return layer


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _gloo_worker(rank: int, world_size: int, port: int) -> None:
    """Run 4-rank CPU Gloo 2D ``(EP=4, HP=2, inner_EP=2)`` forward/backward parity check."""
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        parallel_state.initialize_model_parallel(expert_model_parallel_size=world_size)
        torch.manual_seed(1234)
        config = TransformerConfig(
            num_layers=1,
            hidden_size=64,
            ffn_hidden_size=128,
            moe_ffn_hidden_size=48,
            num_attention_heads=4,
            num_moe_experts=8,
            moe_num_heads=4,
            moe_head_parallel_size=2,
            expert_model_parallel_size=4,
            moe_latent_size=32,
            moe_use_norm_before_up_proj=True,
            moe_router_topk=2,
            moe_router_score_function="sigmoid",
            moe_router_enable_expert_bias=True,
            moe_router_load_balancing_type="none",
            moe_token_dispatcher_type="alltoall",
            moe_grouped_gemm=False,
            gated_linear_unit=True,
            activation_func=F.silu,
            bias_activation_fusion=False,
            add_bias_linear=False,
            params_dtype=torch.float32,
            use_cpu_initialization=True,
            normalization="RMSNorm",
            moe_shared_expert_intermediate_size=48,
        )
        ref = _ReferenceMultiHeadMoE(config)
        with torch.no_grad():
            nn.init.normal_(ref.router_weight, std=0.2)
            assert ref.expert_bias is not None
            ref.expert_bias.copy_(torch.linspace(-0.1, 0.1, 8))

        mlp_spec = get_gpt_layer_local_submodules(num_experts=8, moe_grouped_gemm=False).mlp
        layer = MoELayer(config, get_submodules(mlp_spec))
        _copy_reference_to_distributed_moe(
            ref, layer, parallel_state.get_expert_model_parallel_group()
        )

        torch.manual_seed(999)
        global_x = torch.randn(world_size, 6, 2, 64, dtype=torch.float32)
        global_dy = torch.randn(world_size, 6, 2, 64, dtype=torch.float32)

        ref_in = global_x[rank].detach().clone().requires_grad_(True)
        ref_out = ref(ref_in)
        (ref_out * global_dy[rank]).sum().backward()

        # Accumulate full-batch reference grads across all 4 EP ranks.
        ref_full = _ReferenceMultiHeadMoE(config)
        ref_full.load_state_dict(ref.state_dict())
        for r in range(world_size):
            rx = global_x[r].detach().clone().requires_grad_(True)
            rout = ref_full(rx)
            (rout * global_dy[r]).sum().backward()

        x = global_x[rank].detach().clone().requires_grad_(True)
        out, _ = layer(x)
        (out * global_dy[rank]).sum().backward()

        assert torch.allclose(out, ref_out, atol=1e-5, rtol=1e-5)
        assert x.grad is not None and ref_in.grad is not None
        assert torch.allclose(x.grad, ref_in.grad, atol=1e-5, rtol=1e-5)

        assert layer.fc1_latent_proj is not None and layer.fc1_latent_proj.weight.grad is not None
        fc1_grad = layer.fc1_latent_proj.weight.grad.clone()
        dist.all_reduce(fc1_grad)
        assert (
            ref_full.fc1_latent_proj is not None
            and ref_full.fc1_latent_proj.weight.grad is not None
        )
        assert torch.allclose(fc1_grad, ref_full.fc1_latent_proj.weight.grad, atol=1e-5, rtol=1e-5)

        router_grad = layer.router.weight.grad.clone()
        dist.all_reduce(router_grad)
        assert ref_full.router_weight.grad is not None
        assert torch.allclose(router_grad, ref_full.router_weight.grad, atol=1e-5, rtol=1e-5)

        for local_idx, exp in enumerate(layer.experts.local_experts):
            global_e = rank * layer.num_local_experts + local_idx
            assert torch.allclose(
                exp.linear_fc1.weight.grad,
                ref_full.experts[global_e].fc1.weight.grad,
                atol=1e-5,
                rtol=1e-5,
            )
            assert torch.allclose(
                exp.linear_fc2.weight.grad,
                ref_full.experts[global_e].fc2.weight.grad,
                atol=1e-5,
                rtol=1e-5,
            )
    finally:
        parallel_state.destroy_model_parallel()
        dist.destroy_process_group()


class TestMultiHeadMoEConfigAndCLI:
    """Single-rank validation tests for ``TransformerConfig`` and CLI flags."""

    @pytest.mark.single_rank
    def test_transformer_config_validation(self):
        """Invalid Multi-Head MoE combinations raise ``ValueError`` with clear diagnostics."""
        base = dict(
            num_layers=1,
            hidden_size=128,
            ffn_hidden_size=256,
            num_attention_heads=4,
            num_moe_experts=8,
        )
        with pytest.raises(ValueError, match="moe_head_parallel_size > 1 requires moe_num_heads"):
            TransformerConfig(**base, moe_head_parallel_size=2, expert_model_parallel_size=2)

        with pytest.raises(ValueError, match="must be divisible by moe_num_heads"):
            TransformerConfig(**base, moe_num_heads=3)

        with pytest.raises(ValueError, match="moe_router_topk"):
            TransformerConfig(**base, moe_num_heads=4, moe_router_topk=3)

        with pytest.raises(ValueError, match="MoE routed width"):
            TransformerConfig(**base, moe_num_heads=4, moe_latent_size=30)

        with pytest.raises(ValueError, match="must be divisible by moe_head_parallel_size"):
            TransformerConfig(
                **base, moe_num_heads=2, moe_head_parallel_size=4, expert_model_parallel_size=4
            )

        with pytest.raises(ValueError, match="expert_tensor_parallel_size == 1"):
            TransformerConfig(**base, moe_num_heads=4, expert_tensor_parallel_size=2)

        with pytest.raises(ValueError, match="moe_router/moe_preprocess partial CUDA graph scopes"):
            TransformerConfig(
                **base,
                moe_num_heads=4,
                cuda_graph_impl="local",
                cuda_graph_modules=[CudaGraphModule.moe_router],
            )

    @pytest.mark.single_rank
    def test_cli_arguments_parsing_and_validation(self, monkeypatch):
        """``--moe-num-heads`` and ``--moe-head-parallel-size`` parse and validate cleanly."""
        unset_global_variables()
        monkeypatch.setenv("WORLD_SIZE", "4")
        monkeypatch.setenv("RANK", "0")
        argv = [
            "prog",
            "--num-layers",
            "2",
            "--hidden-size",
            "128",
            "--ffn-hidden-size",
            "256",
            "--num-attention-heads",
            "4",
            "--num-experts",
            "8",
            "--moe-num-heads",
            "4",
            "--moe-head-parallel-size",
            "2",
            "--expert-model-parallel-size",
            "4",
            "--moe-latent-size",
            "64",
            "--moe-use-norm-before-up-proj",
            "--seq-length",
            "32",
            "--max-position-embeddings",
            "32",
            "--micro-batch-size",
            "1",
            "--global-batch-size",
            "4",
        ]
        monkeypatch.setattr("sys.argv", argv)
        args = parse_args()
        validate_args(args)
        assert args.moe_num_heads == 4
        assert args.moe_head_parallel_size == 2
        assert args.moe_latent_size == 64
        assert args.moe_use_norm_before_up_proj is True


class TestMultiHeadMoECPU:
    """CPU Gloo distributed test when running outside a ``torchrun`` process."""

    @pytest.mark.single_rank
    def test_cpu_gloo_4rank_hp2_ep2_parity(self):
        """4-rank Gloo ``(EP=4, HP=2, inner_EP=2)`` matches ``_ReferenceMultiHeadMoE``."""
        if dist.is_initialized() or "RANK" in os.environ:
            pytest.skip("mp.spawn Gloo test only runs outside torchrun")
        port = _free_port()
        mp.spawn(_gloo_worker, args=(4, port), nprocs=4, join=True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
class TestMultiHeadMoESingleGPU:
    """Single-GPU numerical parity across native ``MoELayer`` backbones."""

    def teardown_method(self, method):
        """Tear down model-parallel groups after each test."""
        Utils.destroy_model_parallel()

    @pytest.mark.single_rank
    @pytest.mark.parametrize("moe_num_heads", [1, 4])
    @pytest.mark.parametrize("score_fn", ["sigmoid", "softmax"])
    @pytest.mark.parametrize("grouped_gemm", [False, True])
    @pytest.mark.parametrize("bias_act_fusion", [False, True])
    @pytest.mark.parametrize("use_latent", [False, True])
    def test_single_gpu_forward_backward_parity(
        self,
        moe_num_heads: int,
        score_fn: str,
        grouped_gemm: bool,
        bias_act_fusion: bool,
        use_latent: bool,
    ):
        """Native ``MoELayer`` (TEGroupedMLP/SequentialMLP, jit/unfused) matches oracle."""
        if grouped_gemm and not HAVE_TE:
            pytest.skip("TEGroupedMLP requires TransformerEngine")
        Utils.initialize_model_parallel(expert_model_parallel_size=1)
        model_parallel_cuda_manual_seed(2026)

        config = TransformerConfig(
            num_layers=1,
            hidden_size=128,
            ffn_hidden_size=256,
            moe_ffn_hidden_size=64,
            num_attention_heads=4,
            num_moe_experts=8,
            moe_num_heads=moe_num_heads,
            moe_latent_size=64 if use_latent else None,
            moe_use_norm_before_up_proj=use_latent,
            moe_router_topk=2,
            moe_router_score_function=score_fn,
            moe_router_enable_expert_bias=(score_fn == "sigmoid"),
            moe_router_load_balancing_type="none",
            moe_router_dtype="fp32",
            moe_token_dispatcher_type="alltoall",
            moe_grouped_gemm=grouped_gemm,
            gated_linear_unit=True,
            activation_func=F.silu,
            bias_activation_fusion=bias_act_fusion,
            gradient_accumulation_fusion=False,
            add_bias_linear=False,
            params_dtype=torch.float32,
            use_cpu_initialization=True,
            normalization="RMSNorm",
            moe_shared_expert_intermediate_size=64,
        )
        layer = _make_moe_layer(config).cuda()
        assert isinstance(layer.router, MultiHeadTopKRouter)
        if layer.router.expert_bias is not None:
            with torch.no_grad():
                layer.router.expert_bias.copy_(torch.linspace(-0.08, 0.08, 8, device="cuda"))

        ref = _ReferenceMultiHeadMoE(config).cuda()
        _copy_single_rank_moe_to_reference(layer, ref)

        torch.manual_seed(77)
        x = torch.randn(12, 2, 128, device="cuda", dtype=torch.float32, requires_grad=True)
        x_ref = x.detach().clone().requires_grad_(True)
        padding_mask = torch.zeros(12, 2, device="cuda", dtype=torch.bool)
        padding_mask[-2:, 1] = True
        dy = torch.randn_like(x)

        out, _ = layer(x, padding_mask=padding_mask)
        out_ref = ref(x_ref, padding_mask=padding_mask)
        torch.testing.assert_close(out, out_ref, atol=5e-4, rtol=5e-4)
        if score_fn == "sigmoid":
            expected_valid_routes = (12 * 2 - 2) * moe_num_heads * 2
            assert int(layer.router.local_tokens_per_expert.sum().item()) == expected_valid_routes

        (out * dy).sum().backward()
        (out_ref * dy).sum().backward()
        assert x.grad is not None and x_ref.grad is not None
        torch.testing.assert_close(x.grad, x_ref.grad, atol=5e-4, rtol=5e-4)
        torch.testing.assert_close(
            layer.router.weight.grad, ref.router_weight.grad, atol=5e-4, rtol=5e-4
        )
        if use_latent:
            assert layer.fc1_latent_proj is not None and ref.fc1_latent_proj is not None
            torch.testing.assert_close(
                layer.fc1_latent_proj.weight.grad,
                ref.fc1_latent_proj.weight.grad,
                atol=5e-4,
                rtol=5e-4,
            )

    @pytest.mark.single_rank
    @pytest.mark.parametrize("backend", ["deepep", "hybridep", "ncclep"])
    def test_multi_head_router_dense_flex_formats(self, monkeypatch, backend: str):
        """``MultiHeadTopKRouter`` emits compact ``int64`` or full-prob ``int16`` flex formats."""
        Utils.initialize_model_parallel(expert_model_parallel_size=1)
        monkeypatch.setattr(mhl_moe_module, "HAVE_HYBRIDEP_DENSE_ROUTING", True)
        monkeypatch.setattr(
            mhl_moe_module, "fused_topk_with_score_function_supports_topk_indices", False
        )
        config = TransformerConfig(
            num_layers=1,
            hidden_size=64,
            ffn_hidden_size=128,
            num_attention_heads=4,
            num_moe_experts=16,
            moe_num_heads=4,
            moe_router_topk=2,
            moe_router_fusion=True,
            moe_router_score_function="sigmoid",
            moe_router_enable_expert_bias=True,
            moe_router_load_balancing_type="none",
            moe_token_dispatcher_type="flex",
            moe_flex_dispatcher_backend=backend,
            moe_hybridep_routing_map_mode="indices",
            params_dtype=torch.bfloat16,
            bf16=True,
            use_cpu_initialization=True,
        )
        router = MultiHeadTopKRouter(
            config=config, pg_collection=ProcessGroupCollection.use_mpu_process_groups()
        ).cuda()
        head_tokens = torch.randn(4 * 10, 16, device="cuda", dtype=torch.bfloat16)
        full_probs, bool_map = router(head_tokens)
        assert bool_map.dtype == torch.bool
        assert bool_map.shape == (40, 16)
        assert full_probs.shape == (40, 16)

        monkeypatch.setattr(
            mhl_moe_module, "fused_topk_with_score_function_supports_topk_indices", True
        )
        probs, routing_map = router(head_tokens)
        if backend in ("deepep", "ncclep"):
            assert routing_map.dtype == torch.int64
            assert routing_map.shape == (40, 2)
            assert probs.shape == (40, 2)
            assert bool_map.gather(1, routing_map).all()
            assert torch.equal(probs, full_probs.gather(1, routing_map))
        else:
            assert routing_map.dtype == torch.int16
            assert routing_map.shape == (40, 2)
            assert probs.shape == (40, 16)
            assert bool_map.gather(1, routing_map.long()).all()
            assert torch.equal(probs, full_probs)
        # Head h must only select experts in [h*4, (h+1)*4).
        for h in range(4):
            head_indices = routing_map[h * 10 : (h + 1) * 10]
            assert int(head_indices.min().item()) >= h * 4
            assert int(head_indices.max().item()) < (h + 1) * 4


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
class TestMultiHeadMoEDistributedCUDA:
    """Multi-GPU NCCL tests for 2D ``(HP, inner_EP)``, flex dispatchers, FSDP v2, and DCP."""

    def teardown_method(self, method):
        """Destroy model-parallel state after each test."""
        Utils.destroy_model_parallel()

    @pytest.mark.parametrize(
        "dispatcher,hp,extra",
        [
            pytest.param("allgather", 2, {}, id="allgather-hp2"),
            pytest.param("alltoall", 1, {}, id="alltoall-hp1"),
            pytest.param("alltoall", 2, {}, id="alltoall-hp2"),
            pytest.param("alltoall", 4, {}, id="alltoall-hp4"),
            pytest.param(
                "alltoall", 2, {"moe_shared_expert_overlap": True}, id="alltoall-hp2-shared-overlap"
            ),
            pytest.param("alltoall", 2, {"variable_seq_lengths": True}, id="alltoall-hp2-varlen"),
            pytest.param(
                "flex",
                2,
                {"moe_flex_dispatcher_backend": "deepep"},
                id="flex-deepep-hp2",
                marks=pytest.mark.skipif(not HAVE_DEEP_EP, reason="DeepEP not installed"),
            ),
            pytest.param(
                "flex",
                4,
                {"moe_flex_dispatcher_backend": "deepep"},
                id="flex-deepep-hp4-inner-ep1-fallback",
                marks=pytest.mark.skipif(not HAVE_DEEP_EP, reason="DeepEP not installed"),
            ),
            pytest.param(
                "flex",
                2,
                {"moe_flex_dispatcher_backend": "hybridep"},
                id="flex-hybridep-hp2",
                marks=pytest.mark.skipif(not HAVE_HYBRIDEP, reason="HybridEP not installed"),
            ),
            pytest.param(
                "flex",
                2,
                {"moe_flex_dispatcher_backend": "ncclep"},
                id="flex-ncclep-hp2",
                marks=pytest.mark.skipif(not HAVE_TE_EP, reason="TE NCCL EP not installed"),
            ),
        ],
    )
    def test_nccl_2d_hp_ep_across_dispatchers_and_shared_overlap(
        self, dispatcher: str, hp: int, extra: dict
    ):
        """2D ``(EP=4, HP=hp, inner_EP=4//hp)`` matches oracle across all native dispatchers."""
        ep = 4
        if Utils.world_size < ep or Utils.world_size % ep != 0:
            pytest.skip(f"requires world_size divisible by EP={ep}")
        Utils.initialize_model_parallel(expert_model_parallel_size=ep)
        if (
            extra.get("moe_flex_dispatcher_backend") == "hybridep"
            and not _can_run_hybridep_runtime()
        ):
            pytest.skip("Host CUDA driver lacks CUDA 13 cuMemGetAddressRange for HybridEP")
        model_parallel_cuda_manual_seed(31415)

        ep_group = parallel_state.get_expert_model_parallel_group()
        ep_rank = dist.get_rank(ep_group)
        varlen = bool(extra.get("variable_seq_lengths", False))

        config = TransformerConfig(
            num_layers=1,
            hidden_size=256,
            ffn_hidden_size=512,
            moe_ffn_hidden_size=128,
            num_attention_heads=8,
            num_moe_experts=16,
            moe_num_heads=4,
            moe_head_parallel_size=hp,
            expert_model_parallel_size=ep,
            moe_latent_size=128,
            moe_use_norm_before_up_proj=True,
            moe_router_topk=2,
            moe_router_score_function="sigmoid",
            moe_router_enable_expert_bias=True,
            moe_router_load_balancing_type="none",
            moe_router_dtype="fp32",
            moe_token_dispatcher_type=dispatcher,
            moe_grouped_gemm=HAVE_TE,
            gated_linear_unit=True,
            activation_func=F.silu,
            bias_activation_fusion=True,
            gradient_accumulation_fusion=False,
            add_bias_linear=False,
            bf16=True,
            params_dtype=torch.bfloat16,
            use_cpu_initialization=True,
            normalization="RMSNorm",
            moe_shared_expert_intermediate_size=128,
            **extra,
        )

        torch.manual_seed(4242)
        ref = _ReferenceMultiHeadMoE(config).cuda()
        with torch.no_grad():
            nn.init.normal_(ref.router_weight, std=0.15)
            assert ref.expert_bias is not None
            ref.expert_bias.copy_(torch.linspace(-0.06, 0.06, 16, device="cuda"))

        layer = _make_moe_layer(config).cuda()
        _copy_reference_to_distributed_moe(ref, layer, ep_group)

        seq_lens = [64, 80, 96, 112] if varlen else [64, 64, 64, 64]
        torch.manual_seed(8080)
        xs = [torch.randn(s, 2, 256, device="cuda", dtype=torch.bfloat16) for s in seq_lens]
        dys = [0.05 * torch.randn(s, 2, 256, device="cuda", dtype=torch.bfloat16) for s in seq_lens]

        ref_in = xs[ep_rank].detach().clone().requires_grad_(True)
        ref_out = ref(ref_in)
        (ref_out.float() * dys[ep_rank].float()).sum().backward()

        # Accumulate full-EP-group reference grads in float32.
        fc1_grad_ref = torch.zeros_like(ref.fc1_latent_proj.weight, dtype=torch.float32)
        router_grad_ref = torch.zeros_like(ref.router_weight, dtype=torch.float32)
        exp_fc1_grad_ref = [
            torch.zeros_like(exp.fc1.weight, dtype=torch.float32) for exp in ref.experts
        ]
        for r in range(ep):
            ref_r = _ReferenceMultiHeadMoE(config).cuda()
            ref_r.load_state_dict(ref.state_dict())
            rx = xs[r].detach().clone().requires_grad_(True)
            rout = ref_r(rx)
            (rout.float() * dys[r].float()).sum().backward()
            assert (
                ref_r.fc1_latent_proj is not None and ref_r.fc1_latent_proj.weight.grad is not None
            )
            fc1_grad_ref += ref_r.fc1_latent_proj.weight.grad.float()
            assert ref_r.router_weight.grad is not None
            router_grad_ref += ref_r.router_weight.grad.float()
            for e_idx, exp in enumerate(ref_r.experts):
                assert exp.fc1.weight.grad is not None
                exp_fc1_grad_ref[e_idx] += exp.fc1.weight.grad.float()

        x = xs[ep_rank].detach().clone().requires_grad_(True)
        hp_splits = [s * 2 for s in seq_lens] if varlen and hp == ep else None
        out, _ = layer(x, hp_splits=hp_splits)
        (out.float() * dys[ep_rank].float()).sum().backward()

        assert layer.fc1_latent_proj is not None and layer.fc1_latent_proj.weight.grad is not None
        fc1_grad_dist = layer.fc1_latent_proj.weight.grad.float().clone()
        dist.all_reduce(fc1_grad_dist, group=ep_group)

        router_grad_dist = layer.router.weight.grad.float().clone()
        dist.all_reduce(router_grad_dist, group=ep_group)

        torch.testing.assert_close(out, ref_out, atol=2e-2, rtol=2e-2)
        assert x.grad is not None and ref_in.grad is not None
        torch.testing.assert_close(x.grad, ref_in.grad, atol=1e-2, rtol=3e-2)
        torch.testing.assert_close(fc1_grad_dist, fc1_grad_ref, atol=1e-1, rtol=3e-2)
        torch.testing.assert_close(router_grad_dist, router_grad_ref, atol=5e-2, rtol=3e-2)

        for local_idx in range(layer.num_local_experts):
            global_e = ep_rank * layer.num_local_experts + local_idx
            if isinstance(layer.experts, TEGroupedMLP):
                w_grad = getattr(layer.experts.linear_fc1, f"weight{local_idx}").grad.float()
            else:
                w_grad = layer.experts.local_experts[local_idx].linear_fc1.weight.grad.float()
            torch.testing.assert_close(w_grad, exp_fc1_grad_ref[global_e], atol=1e-1, rtol=3e-2)

    def test_gpt_model_expert_bias_mfsdp_v2_and_sharded_state_dict(self):
        """End-to-end ``GPTModel`` with 2D ``(EP=4, HP=2, inner_EP=2)``, expert bias, FSDP v2, DCP."""
        if Utils.world_size < 4 or Utils.world_size % 4 != 0:
            pytest.skip("requires world_size divisible by 4")
        Utils.initialize_model_parallel(expert_model_parallel_size=4)
        model_parallel_cuda_manual_seed(202612)

        config = TransformerConfig(
            num_layers=2,
            hidden_size=256,
            ffn_hidden_size=512,
            moe_ffn_hidden_size=128,
            num_attention_heads=8,
            num_moe_experts=16,
            moe_num_heads=4,
            moe_head_parallel_size=2,
            expert_model_parallel_size=4,
            moe_latent_size=128,
            moe_use_norm_before_up_proj=True,
            moe_router_topk=2,
            moe_router_score_function="sigmoid",
            moe_router_enable_expert_bias=True,
            moe_router_bias_update_rate=1e-2,
            moe_router_load_balancing_type="none",
            moe_router_dtype="fp32",
            moe_token_dispatcher_type="alltoall",
            moe_grouped_gemm=HAVE_TE,
            gated_linear_unit=True,
            activation_func=F.silu,
            bias_activation_fusion=False,
            gradient_accumulation_fusion=False,
            add_bias_linear=False,
            bf16=True,
            params_dtype=torch.bfloat16,
            use_cpu_initialization=False,
            normalization="RMSNorm",
            moe_shared_expert_intermediate_size=128,
        )
        pg_collection = ProcessGroupCollection.use_mpu_process_groups()
        layer_spec = (
            get_gpt_layer_with_transformer_engine_spec(num_experts=16, moe_grouped_gemm=True)
            if HAVE_TE
            else get_gpt_layer_local_spec(num_experts=16, moe_grouped_gemm=False)
        )
        model = GPTModel(
            config=config,
            transformer_layer_spec=layer_spec,
            vocab_size=256,
            max_sequence_length=32,
            pre_process=True,
            post_process=True,
            pg_collection=pg_collection,
        ).cuda()

        # Verify native sharded_state_dict maps local experts to global [0..15] without custom hooks.
        sharded_sd = model.sharded_state_dict()
        assert any("mlp.router.weight" in k for k in sharded_sd)
        assert any("mlp.fc1_latent_proj.weight" in k for k in sharded_sd)
        assert any("mlp.experts.linear_fc1" in k for k in sharded_sd)

        ddp_config = DistributedDataParallelConfig(
            use_megatron_fsdp=True,
            megatron_fsdp_version=2,
            data_parallel_sharding_strategy="optim_grads_params",
            fp8_param_gather=False,
        )
        wrapped = FullyShardedDataParallel(
            config=config, ddp_config=ddp_config, module=model, pg_collection=pg_collection
        )
        layer0 = wrapped.module.decoder.layers[0]
        assert isinstance(layer0, FsdpModule)
        assert not isinstance(layer0.mlp, FsdpModule)
        assert not isinstance(layer0.mlp.router, FsdpModule)
        assert isinstance(layer0.mlp.experts, FsdpModule)

        optimizer = torch.optim.AdamW(wrapped.parameters(), lr=1e-3)
        fully_shard_optimizer(optimizer)

        rank = dist.get_rank()
        router0 = layer0.mlp.router
        bias_before = router0.expert_bias.detach().clone()

        for step in range(3):
            optimizer.zero_grad()
            tokens = torch.randint(
                0,
                256,
                (2, 32),
                device="cuda",
                generator=torch.Generator("cuda").manual_seed(100 + step * 17 + rank),
            )
            pos_ids = torch.arange(32, device="cuda").unsqueeze(0).expand(2, -1)
            attn_mask = torch.zeros((2, 1, 32, 32), dtype=torch.bool, device="cuda")
            with wrapped.module.context.finalize_gradients(
                mode=GradientFinalizationMode.REDUCE_OUTER
            ):
                logits = wrapped(tokens, pos_ids, attn_mask)
                loss = logits.float().pow(2).mean()
                loss.backward()
                finalize_model_grads([wrapped])
                reset_model_temporary_tensors(config, [wrapped])
            assert int(router0.local_tokens_per_expert.sum().item()) == 0
            optimizer.step()
            assert torch.isfinite(loss).all()
            if step == 0:
                assert not torch.equal(router0.expert_bias, bias_before)

        # Expert bias remains identical across all DP/EP ranks after all-reduce in _update_router_expert_bias.
        bias_rank0 = router0.expert_bias.detach().clone()
        dist.broadcast(bias_rank0, src=0)
        assert not torch.equal(router0.expert_bias, bias_before)
        torch.testing.assert_close(router0.expert_bias, bias_rank0, atol=0.0, rtol=0.0)
