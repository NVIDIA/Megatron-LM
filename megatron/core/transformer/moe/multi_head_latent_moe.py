# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Multi-Head Latent MoE with 2D Ulysses head-parallel and inner expert-parallel execution."""

from __future__ import annotations

import weakref
from collections.abc import Callable
from dataclasses import replace

import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F

from megatron.core.extensions.transformer_engine import (
    HAVE_TE,
    TELinear,
    TENorm,
    fused_permute,
    fused_sort_chunks_by_index,
    fused_topk_with_score_function,
    fused_unpermute,
)
from megatron.core.fusions.fused_bias_geglu import quick_gelu
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.mappings import all_to_all
from megatron.core.transformer.module import MegatronModule, mark_keep_in_fp32
from megatron.core.transformer.moe.moe_utils import (
    permute,
    sort_chunks_by_idxs,
    topk_routing_with_score_function,
    unpermute,
)
from megatron.core.transformer.moe.shared_experts import set_tensor_grad_fn_sequence_sr
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.transformer.utils import precision_aware_checkpoint

if HAVE_TE:
    try:
        import transformer_engine_torch as tex
        from transformer_engine.pytorch.cpp_extensions import (
            general_grouped_gemm_for_grouped_tensor,
        )
        from transformer_engine.pytorch.tensor.storage.grouped_tensor_storage import (
            GroupedTensorStorage,
        )
    except ImportError:
        tex = None
        general_grouped_gemm_for_grouped_tensor = None
        GroupedTensorStorage = None
else:
    tex = None
    general_grouped_gemm_for_grouped_tensor = None
    GroupedTensorStorage = None

__all__ = [
    "GroupedExpertLinear",
    "MultiHeadLatentMoE",
    "MultiHeadLatentMoELayer",
    "expert_swiglu7",
    "gather_group_row_counts",
    "make_shared_expert_overlap_hook",
    "record_module_params_on_stream",
    "split_ep_into_hp_and_inner_ep",
]

_COMPILED_EXPERT_ACT: Callable[[torch.Tensor, torch.Tensor, torch.dtype], torch.Tensor] | None = (
    None
)


def expert_swiglu7(gate: torch.Tensor, up: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    """Apply asymmetric clamped SwiGLU7 activation in FP32 and cast to ``out_dtype``."""
    g = gate.float().clamp(max=7.0)
    u = up.float().clamp(min=-7.0, max=7.0)
    return (g * torch.sigmoid(1.702 * g) * (u + 1.0)).to(out_dtype)


def _fused_expert_activation(
    gate: torch.Tensor, up: torch.Tensor, out_dtype: torch.dtype
) -> torch.Tensor:
    """Compile ``expert_swiglu7`` on CUDA to avoid materializing FP32 intermediates."""
    if not gate.is_cuda or gate.shape[0] <= 1:
        return expert_swiglu7(gate, up, out_dtype)
    global _COMPILED_EXPERT_ACT
    if _COMPILED_EXPERT_ACT is None:
        _COMPILED_EXPERT_ACT = torch.compile(expert_swiglu7, dynamic=True, fullgraph=True)
    return _COMPILED_EXPERT_ACT(gate, up, out_dtype)


def _splits_to_int64_tensor(splits, *, device: torch.device) -> torch.Tensor:
    """Normalize per-expert split counts (tensor or sequence) to ``int64`` on ``device``."""
    if isinstance(splits, torch.Tensor):
        return splits.detach().to(device=device, dtype=torch.int64).contiguous()
    if isinstance(splits, (list, tuple)):
        return torch.tensor(splits, dtype=torch.int64, device=device)
    raise TypeError(f"Unsupported grouped GEMM split specification: {type(splits)!r}")


def _splits_to_list(splits) -> list[int]:
    """Normalize per-expert split counts (sequence or tensor) to ``list[int]``."""
    if isinstance(splits, list):
        return splits
    if isinstance(splits, tuple):
        return list(splits)
    if isinstance(splits, torch.Tensor):
        return splits.tolist()
    raise TypeError(f"Unsupported grouped GEMM split specification: {type(splits)!r}")


class _TEGroupedExpertGemm(torch.autograd.Function):
    """Autograd wrapper around TE ``general_grouped_gemm_for_grouped_tensor`` (``[E, in, out]``).

    Uses device-side ``split_sizes`` and ``tex.splits_to_offsets``, eliminating GPU-to-CPU
    ``.tolist()`` synchronization and multi-stream launch overhead.
    """

    @staticmethod
    def forward(ctx, hidden: torch.Tensor, weights: torch.Tensor, split_sizes: torch.Tensor):
        """Execute ``y_i = x_i @ w_i`` across expert splits using TE ``GroupedTensorStorage``."""
        num_experts, in_features, out_features = weights.shape
        act_dtype = weights.dtype
        inp = (hidden if hidden.dtype == act_dtype else hidden.to(act_dtype)).contiguous()
        w = weights.contiguous()
        total_rows = inp.shape[0]
        ctx.input_dtype = hidden.dtype
        ctx.act_dtype = act_dtype
        ctx.num_experts = num_experts
        ctx.in_features = in_features
        ctx.out_features = out_features

        if total_rows == 0 or num_experts == 0:
            ctx.save_for_backward(inp, w, split_sizes, split_sizes)
            return inp.new_zeros((0, out_features))

        out = torch.empty((total_rows, out_features), dtype=act_dtype, device=inp.device)
        base_offsets = tex.splits_to_offsets(split_sizes, 1)
        ctx.save_for_backward(inp, w, split_sizes, base_offsets)
        grouped_w = GroupedTensorStorage(
            shape=(num_experts * in_features, out_features),
            dtype=act_dtype,
            num_tensors=num_experts,
            data=w.reshape(-1),
        )
        grouped_x = GroupedTensorStorage(
            shape=(total_rows, in_features),
            dtype=act_dtype,
            num_tensors=num_experts,
            data=inp.reshape(-1),
            first_dims=split_sizes,
            tensor_offsets=base_offsets * in_features,
        )
        grouped_out = GroupedTensorStorage(
            shape=(total_rows, out_features),
            dtype=act_dtype,
            num_tensors=num_experts,
            data=out.reshape(-1),
            first_dims=split_sizes,
            tensor_offsets=base_offsets * out_features,
        )
        general_grouped_gemm_for_grouped_tensor(grouped_w, grouped_x, grouped_out, layout="NN")
        return out

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        """Compute input and weight gradients using TE ``GroupedTensorStorage``."""
        inp, w, split_sizes, base_offsets = ctx.saved_tensors
        act_dtype = ctx.act_dtype
        num_experts = ctx.num_experts
        in_features = ctx.in_features
        out_features = ctx.out_features
        total_rows = inp.shape[0]

        if total_rows == 0 or num_experts == 0:
            dx = (
                inp.new_zeros(inp.shape, dtype=ctx.input_dtype) if ctx.needs_input_grad[0] else None
            )
            dw = torch.zeros_like(w) if ctx.needs_input_grad[1] else None
            return dx, dw, None

        dy = (
            grad_output if grad_output.dtype == act_dtype else grad_output.to(act_dtype)
        ).contiguous()
        dx = None
        dw = None
        grouped_dy = GroupedTensorStorage(
            shape=(total_rows, out_features),
            dtype=act_dtype,
            num_tensors=num_experts,
            data=dy.reshape(-1),
            first_dims=split_sizes,
            tensor_offsets=base_offsets * out_features,
        )
        if ctx.needs_input_grad[0]:
            dx = torch.empty((total_rows, in_features), dtype=act_dtype, device=dy.device)
            grouped_w = GroupedTensorStorage(
                shape=(num_experts * in_features, out_features),
                dtype=act_dtype,
                num_tensors=num_experts,
                data=w.reshape(-1),
            )
            grouped_dx = GroupedTensorStorage(
                shape=(total_rows, in_features),
                dtype=act_dtype,
                num_tensors=num_experts,
                data=dx.reshape(-1),
                first_dims=split_sizes,
                tensor_offsets=base_offsets * in_features,
            )
            general_grouped_gemm_for_grouped_tensor(grouped_w, grouped_dy, grouped_dx, layout="TN")
            if dx.dtype != ctx.input_dtype:
                dx = dx.to(ctx.input_dtype)

        if ctx.needs_input_grad[1]:
            dw = torch.zeros_like(w)
            grouped_x = GroupedTensorStorage(
                shape=(total_rows, in_features),
                dtype=act_dtype,
                num_tensors=num_experts,
                data=inp.reshape(-1),
                first_dims=split_sizes,
                tensor_offsets=base_offsets * in_features,
            )
            grouped_dw = GroupedTensorStorage(
                shape=(num_experts * in_features, out_features),
                dtype=act_dtype,
                num_tensors=num_experts,
                data=dw.reshape(-1),
            )
            general_grouped_gemm_for_grouped_tensor(grouped_dy, grouped_x, grouped_dw, layout="NT")
        return dx, dw, None


def _native_grouped_mm(
    left: torch.Tensor, right: torch.Tensor, m_splits: list[int]
) -> torch.Tensor:
    """Differentiable FP32 CUDA fallback when TE grouped GEMM is unavailable or in FP32."""
    grouped = getattr(F, "grouped_mm", None) or getattr(torch, "_grouped_mm", None)
    if grouped is not None:
        offsets = (
            torch.tensor(m_splits, device=left.device, dtype=torch.int32).cumsum(0).to(torch.int32)
        )
        return grouped(left.float().contiguous(), right.float().contiguous(), offs=offsets)
    pieces = torch.split(left.float(), m_splits, dim=0)
    return torch.cat([x @ right[idx].float() for idx, x in enumerate(pieces)], dim=0)


def _grouped_gemm(hidden: torch.Tensor, weights: torch.Tensor, splits) -> torch.Tensor:
    """Dispatch to TE grouped-tensor GEMM on BF16/FP16 CUDA or exact FP32 fallback."""
    if hidden.shape[0] == 0:
        out_dtype = (
            weights.dtype if weights.dtype in (torch.bfloat16, torch.float16) else torch.float32
        )
        return hidden.new_zeros((0, weights.shape[-1]), dtype=out_dtype) + (
            (hidden.float().sum() + weights.float().sum()).to(out_dtype) * 0.0
        )
    if (
        hidden.is_cuda
        and HAVE_TE
        and general_grouped_gemm_for_grouped_tensor is not None
        and GroupedTensorStorage is not None
        and tex is not None
        and weights.dtype in (torch.bfloat16, torch.float16)
    ):
        split_sizes = _splits_to_int64_tensor(splits, device=hidden.device)
        return _TEGroupedExpertGemm.apply(hidden, weights, split_sizes)
    m_splits = _splits_to_list(splits)
    if hidden.is_cuda:
        return _native_grouped_mm(hidden, weights, m_splits).to(hidden.dtype)
    pieces = torch.split(hidden.float(), m_splits, dim=0)
    out = torch.cat([x @ weights[idx].float() for idx, x in enumerate(pieces)], dim=0)
    return out.to(weights.dtype if weights.dtype == torch.bfloat16 else hidden.dtype)


def _initialize_expert_weight(parameter: nn.Parameter) -> None:
    """Sample CPU BF16 weights through bounded FP32 Gaussian temporaries."""
    if parameter.device.type == "cpu" and parameter.dtype == torch.bfloat16:
        with torch.no_grad():
            for chunk in parameter.view(-1).split(16 * 1024 * 1024):
                chunk.copy_(nn.init.normal_(torch.empty_like(chunk, dtype=torch.float32), std=0.02))
    else:
        nn.init.normal_(parameter, std=0.02)


class GroupedExpertLinear(nn.Module):
    """One independently sharded expert projection backed by TE grouped GEMM."""

    def __init__(
        self,
        num_experts: int,
        input_size: int,
        output_size: int,
        dtype: torch.dtype,
        *,
        is_expert: bool = False,
        ep_group: dist.ProcessGroup | None = None,
    ) -> None:
        super().__init__()
        self.is_expert = is_expert
        self.ep_group = ep_group
        self.weight = nn.Parameter(torch.empty(num_experts, input_size, output_size, dtype=dtype))
        if is_expert:
            setattr(self.weight, "allreduce", False)
        self.compute_dtype = dtype
        self.reset_parameters()

    def _apply(self, fn, recurse: bool = True):
        # Native FSDP may temporarily install FP32 optimizer DTensors. A
        # device-only transform must not mistake their dtype for compute dtype.
        previous_dtype = self.weight.dtype
        result = super()._apply(fn, recurse=recurse)
        if self.is_expert:
            setattr(self.weight, "allreduce", False)
        if self.weight.dtype != previous_dtype:
            self.compute_dtype = self.weight.dtype
        return result

    def reset_parameters(self) -> None:
        """Materialize and initialize this projection independently of its parent."""
        _initialize_expert_weight(self.weight)
        if self.is_expert:
            setattr(self.weight, "allreduce", False)

    def forward(self, hidden: torch.Tensor, splits) -> torch.Tensor:
        """Execute grouped expert projection over ``splits``."""
        return _grouped_gemm(hidden, self.weight, splits)


class _RouterState(nn.Module):
    """Persistent routing bias buffers with optional global-batch token-count tracking."""

    def __init__(self, experts: int, *, enable_expert_bias: bool = False) -> None:
        super().__init__()
        self.enable_expert_bias = bool(enable_expert_bias)
        self.frozen_expert_bias = not self.enable_expert_bias
        self.register_buffer("expert_bias", torch.zeros(experts, dtype=torch.float32, device="cpu"))
        self.register_buffer(
            "expert_bias_ema", torch.zeros(experts, dtype=torch.float32, device="cpu")
        )
        mark_keep_in_fp32(self.expert_bias)
        mark_keep_in_fp32(self.expert_bias_ema)
        if self.enable_expert_bias:
            self.register_buffer(
                "local_tokens_per_expert",
                torch.zeros(experts, dtype=torch.int64, device="cpu"),
                persistent=False,
            )
        else:
            self.local_tokens_per_expert = None

    def _maintain_float32_expert_bias(self) -> None:
        """Keep ``expert_bias`` in FP32 across module-wide dtype conversions."""
        if self.expert_bias is not None and self.expert_bias.dtype != torch.float32:
            self.expert_bias.data = self.expert_bias.data.to(torch.float32)


class _CPUVariableAllToAll(torch.autograd.Function):
    """CPU/Gloo fallback when Megatron's ``mappings.all_to_all`` has no active CUDA device."""

    @staticmethod
    def forward(
        ctx, group, inputs: torch.Tensor, output_splits: list[int], input_splits: list[int]
    ):
        """Exchange variable-length slices along dim 0 across ranks in ``group``."""
        ctx.group = group
        ctx.input_splits = input_splits
        ctx.output_splits = output_splits
        inputs = inputs.contiguous()
        output = inputs.new_empty((sum(output_splits), *inputs.shape[1:]))
        dist.all_to_all_single(
            output,
            inputs,
            output_split_sizes=output_splits,
            input_split_sizes=input_splits,
            group=group,
        )
        return output

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_output: torch.Tensor):
        """Reverse the variable-split all-to-all exchange for gradients."""
        grad_output = grad_output.contiguous()
        grad_input = grad_output.new_empty((sum(ctx.input_splits), *grad_output.shape[1:]))
        dist.all_to_all_single(
            grad_input,
            grad_output,
            output_split_sizes=ctx.input_splits,
            input_split_sizes=ctx.output_splits,
            group=ctx.group,
        )
        return None, grad_input, None, None


class _RecordBwdEvent(torch.autograd.Function):
    """Record a CUDA event on the main stream immediately before a backward A2A collective."""

    @staticmethod
    def forward(ctx, tensor: torch.Tensor, event: torch.cuda.Event):
        """Pass ``tensor`` through while attaching ``event`` to its backward edge."""
        ctx.event = event
        return tensor.view_as(tensor)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        """Record ``ctx.event`` on the current stream before launching the backward collective."""
        ctx.event.record(torch.cuda.current_stream())
        return grad_output, None


class _WaitBwdEvent(torch.autograd.Function):
    """Delay shared-expert backward on its side stream until preceding main-stream GEMMs finish."""

    @staticmethod
    def forward(ctx, tensor: torch.Tensor, stream: torch.cuda.Stream, event: torch.cuda.Event):
        """Pass ``tensor`` through while binding ``(stream, event)`` for backward coordination."""
        ctx.stream = stream
        ctx.event = event
        return tensor.view_as(tensor)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        """Make ``ctx.stream`` wait for ``ctx.event`` without waiting on the NCCL collective."""
        ctx.stream.wait_event(ctx.event)
        return grad_output, None, None


def record_module_params_on_stream(module: nn.Module, stream: torch.cuda.Stream) -> None:
    """Extend caching-allocator lifetimes of ``module`` parameters used on ``stream``."""
    for param in module.parameters():
        data = param.data
        if isinstance(data, torch.Tensor) and data.is_cuda:
            data.record_stream(stream)
        local = getattr(param, "_local_tensor", None)
        if isinstance(local, torch.Tensor) and local.is_cuda:
            local.record_stream(stream)


def make_shared_expert_overlap_hook(
    branch_fn: Callable[[], torch.Tensor],
    holder: list[torch.Tensor],
    shared_stream: torch.cuda.Stream,
) -> Callable[[torch.Tensor], torch.Tensor]:
    """Build a communication hook that runs ``branch_fn`` on ``shared_stream`` with bwd ordering."""

    def _hook(comm_out: torch.Tensor) -> torch.Tensor:
        comm_seq = comm_out.grad_fn._sequence_nr() if comm_out.grad_fn is not None else None
        bwd_event = torch.cuda.Event() if torch.is_grad_enabled() else None
        if bwd_event is not None and comm_out.requires_grad:
            comm_out = _RecordBwdEvent.apply(comm_out, bwd_event)
        with torch.cuda.stream(shared_stream):
            out = branch_fn()
            if bwd_event is not None and out.requires_grad:
                out = _WaitBwdEvent.apply(out, shared_stream, bwd_event)
                if comm_seq is not None:
                    set_tensor_grad_fn_sequence_sr(out, max(0, comm_seq - 1))
        holder.append(out)
        return comm_out

    return _hook


def _all_to_all_varlen(
    group,
    inputs: torch.Tensor,
    output_splits: list[int],
    input_splits: list[int],
    *,
    use_nccl_stream: bool = False,
) -> torch.Tensor:
    """Dispatch CUDA tensors through Megatron ``mappings.all_to_all`` (with CPU Gloo fallback)."""
    if inputs.is_cuda:
        return all_to_all(
            group, inputs, output_splits, input_splits, use_nccl_stream=use_nccl_stream
        )
    if dist.get_world_size(group) == 1:
        return inputs
    return _CPUVariableAllToAll.apply(group, inputs, output_splits, input_splits)


def gather_group_row_counts(rows: int, device: torch.device, group) -> list[int]:
    """All-gather per-rank token counts across ``group`` once so MoE layers avoid syncs."""
    group_size = dist.get_world_size(group)
    local_count = torch.tensor([rows], device=device, dtype=torch.int64)
    gathered = torch.empty((group_size,), device=device, dtype=torch.int64)
    dist.all_gather_into_tensor(gathered, local_count, group=group)
    return gathered.cpu().tolist()


_SPLIT_EP_CACHE: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
_SUBGROUP_PARENT_EP: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def split_ep_into_hp_and_inner_ep(
    ep_group: dist.ProcessGroup | None, hp_size: int
) -> tuple[dist.ProcessGroup | None, dist.ProcessGroup | None]:
    """Decompose ``ep_group`` into 2D ``(hp_group, inner_ep_group)`` subgroups.

    Uses row-major ``[hp_size, inner_ep_size]`` ordering within each EP group so
    ``inner_ep_group`` occupies contiguous intra-node ranks while global expert ownership
    remains contiguous ``[ep_rank * local_experts : (ep_rank + 1) * local_experts]``.
    """
    if type(hp_size) is not int or hp_size < 1:
        raise ValueError(f"hp_size must be a positive integer, got {hp_size!r}")
    if ep_group is None:
        if hp_size != 1:
            raise ValueError("hp_size > 1 requires an explicit EP process group")
        return None, None
    ep_size = dist.get_world_size(ep_group)
    if ep_size % hp_size != 0:
        raise ValueError(
            f"expert_model_parallel_size ({ep_size}) must be divisible by hp_size ({hp_size})"
        )
    inner_ep_size = ep_size // hp_size
    if hp_size == 1:
        return None, (ep_group if inner_ep_size > 1 else None)
    if inner_ep_size == 1:
        return ep_group, None

    by_hp = _SPLIT_EP_CACHE.get(ep_group)
    if by_hp is not None and hp_size in by_hp:
        return by_hp[hp_size]

    world_size = dist.get_world_size()
    my_rank = dist.get_rank()
    my_ep_ranks = tuple(dist.get_process_group_ranks(ep_group))
    all_ep_ranks = [None] * world_size
    dist.all_gather_object(all_ep_ranks, my_ep_ranks)
    unique_ep_groups = sorted(set(all_ep_ranks), key=lambda r: r[0])

    my_hp_group = None
    my_inner_ep_group = None
    for ranks in unique_ep_groups:
        for h in range(hp_size):
            row = list(ranks[h * inner_ep_size : (h + 1) * inner_ep_size])
            g_inner = dist.new_group(ranks=row)
            if my_rank in row:
                my_inner_ep_group = g_inner
        for e in range(inner_ep_size):
            col = [ranks[h * inner_ep_size + e] for h in range(hp_size)]
            g_hp = dist.new_group(ranks=col)
            if my_rank in col:
                my_hp_group = g_hp

    if by_hp is None:
        by_hp = {}
        _SPLIT_EP_CACHE[ep_group] = by_hp
    by_hp[hp_size] = (my_hp_group, my_inner_ep_group)
    if my_hp_group is not None:
        _SUBGROUP_PARENT_EP[my_hp_group] = ep_group
    if my_inner_ep_group is not None:
        _SUBGROUP_PARENT_EP[my_inner_ep_group] = ep_group
    return my_hp_group, my_inner_ep_group


class MultiHeadLatentMoE(nn.Module):
    """Head-local sigmoid router with TE grouped experts and Megatron/TE permute & unpermute.

    Supports a 2D ``(hp_group, ep_group)`` decomposition of global expert-parallel ranks:
      * ``hp_group`` (size ``hp_size``, dividing ``num_heads``) performs Ulysses head-to-token
        and token-to-head all-to-alls *before* ``top_k`` expansion so each rank evaluates only
        ``local_heads = num_heads // hp_size`` latent MoE heads over ``hp_size`` ranks' tokens.
      * ``ep_group`` (size ``inner_ep_size``, dividing ``local_heads * num_experts``) optionally
        shards the experts belonging to ``local_heads`` across contiguous intra-node ranks.
    """

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_experts: int,
        top_k: int,
        intermediate_size: int,
        dtype: torch.dtype,
        route_scale: float = 4.9,
        ep_group: dist.ProcessGroup | None = None,
        hp_group: dist.ProcessGroup | None = None,
        *,
        moe_permute_fusion: bool = False,
        moe_router_fusion: bool = False,
        activation_fn: (
            Callable[[torch.Tensor, torch.Tensor, torch.dtype], torch.Tensor] | None
        ) = None,
        enable_expert_bias: bool = False,
        full_ep_group: dist.ProcessGroup | None = None,
    ) -> None:
        super().__init__()
        if (
            hidden_size < 1
            or num_heads < 1
            or intermediate_size < 1
            or hidden_size % num_heads != 0
            or not 1 <= top_k <= num_experts
        ):
            raise ValueError("Invalid multi-head MoE dimensions")
        self.num_heads, self.num_experts, self.top_k = num_heads, num_experts, top_k
        self.head_dim = hidden_size // num_heads
        self.route_scale = route_scale
        self.total_experts = num_heads * num_experts
        self.moe_permute_fusion = bool(moe_permute_fusion)
        self.moe_router_fusion = bool(moe_router_fusion)
        self.activation_fn = activation_fn
        self.enable_expert_bias = bool(enable_expert_bias)

        self.hp_group = hp_group
        if hp_group is not None and dist.is_initialized():
            self.hp_size = dist.get_world_size(hp_group)
            self.hp_rank = dist.get_rank(hp_group)
        else:
            self.hp_size = 1
            self.hp_rank = 0
        if num_heads % self.hp_size != 0:
            raise ValueError(
                f"moe_num_heads ({num_heads}) must be divisible by hp_size ({self.hp_size})"
            )
        self.local_heads = num_heads // self.hp_size
        self.routed_experts = self.local_heads * num_experts

        self.ep_group = ep_group
        if ep_group is not None and dist.is_initialized():
            self.inner_ep_size = dist.get_world_size(ep_group)
            self.inner_ep_rank = dist.get_rank(ep_group)
        else:
            self.inner_ep_size = 1
            self.inner_ep_rank = 0
        self.ep_size = self.hp_size * self.inner_ep_size
        self.ep_rank = self.hp_rank * self.inner_ep_size + self.inner_ep_rank

        if full_ep_group is not None:
            self.full_ep_group = full_ep_group
        elif self.hp_size == 1:
            self.full_ep_group = ep_group if self.inner_ep_size > 1 else None
        elif self.inner_ep_size == 1:
            self.full_ep_group = hp_group
        else:
            self.full_ep_group = _SUBGROUP_PARENT_EP.get(hp_group) or _SUBGROUP_PARENT_EP.get(
                ep_group
            )

        if self.routed_experts % self.inner_ep_size != 0:
            raise ValueError(
                f"Head-local experts ({self.routed_experts}) must be divisible by "
                f"inner_ep_size ({self.inner_ep_size})"
            )
        self.local_expert_count = self.routed_experts // self.inner_ep_size
        is_expert = self.ep_size > 1

        # Router gate and bias remain replicated across ranks (~3 MB per layer).
        self.gate = nn.Parameter(
            torch.empty(self.total_experts, self.head_dim, dtype=torch.float32)
        )
        mark_keep_in_fp32(self.gate)
        # Keep RNG draw order identical to (gate, gate_proj, up_proj, down_proj).
        nn.init.normal_(self.gate, std=0.02)
        self.gate_proj = GroupedExpertLinear(
            self.local_expert_count,
            self.head_dim,
            intermediate_size,
            dtype,
            is_expert=is_expert,
            ep_group=self.full_ep_group,
        )
        self.up_proj = GroupedExpertLinear(
            self.local_expert_count,
            self.head_dim,
            intermediate_size,
            dtype,
            is_expert=is_expert,
            ep_group=self.full_ep_group,
        )
        self.down_proj = GroupedExpertLinear(
            self.local_expert_count,
            intermediate_size,
            self.head_dim,
            dtype,
            is_expert=is_expert,
            ep_group=self.full_ep_group,
        )
        self.router = _RouterState(self.total_experts, enable_expert_bias=self.enable_expert_bias)

    @property
    def expert_dtype(self) -> torch.dtype:
        """Follow module-level dtype conversions instead of freezing the constructor dtype."""
        return self.gate_proj.compute_dtype

    def reset_parameters(self) -> None:
        """Reset router parameters without reinitializing independently sharded child units."""
        nn.init.normal_(self.gate, std=0.02)
        mark_keep_in_fp32(self.gate)
        nn.init.zeros_(self.router.expert_bias)
        nn.init.zeros_(self.router.expert_bias_ema)

    def _route(self, tokens: torch.Tensor, local_rows: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute ``(probs, routing_map)`` of shape ``[num_tokens, routed_experts]``."""
        head_start = self.hp_rank * self.routed_experts
        head_end = head_start + self.routed_experts
        gate_slice = self.gate[head_start:head_end].float()
        bias_slice = self.router.expert_bias[head_start:head_end].to(
            device=tokens.device, dtype=torch.float32
        )

        if self.local_heads == 1:
            logits = F.linear(tokens.float(), gate_slice)
            if local_rows == 0:
                probs = logits.new_zeros((0, self.routed_experts)) + logits.sum() * 0.0
                routing_map = torch.zeros(
                    (0, self.routed_experts), dtype=torch.bool, device=tokens.device
                )
                return probs, routing_map
            use_fused_router = (
                self.moe_router_fusion
                and tokens.is_cuda
                and HAVE_TE
                and fused_topk_with_score_function is not None
            )
            return topk_routing_with_score_function(
                logits,
                self.top_k,
                score_function="sigmoid",
                expert_bias=bias_slice,
                scaling_factor=self.route_scale,
                fused=use_fused_router,
            )

        num_tokens = self.local_heads * local_rows
        heads_fp32 = tokens.float().view(self.local_heads, local_rows, self.head_dim)
        logits = torch.bmm(
            heads_fp32,
            gate_slice.view(self.local_heads, self.num_experts, self.head_dim).transpose(1, 2),
        )
        if local_rows == 0:
            probs = logits.new_zeros((0, self.routed_experts)) + logits.sum() * 0.0
            routing_map = torch.zeros(
                (0, self.routed_experts), dtype=torch.bool, device=tokens.device
            )
            return probs, routing_map

        scores = logits.sigmoid()
        top_indices = (
            (scores + bias_slice.view(self.local_heads, 1, self.num_experts))
            .topk(self.top_k, dim=-1, sorted=True)
            .indices
        )
        top_probs = scores.gather(-1, top_indices)
        if self.top_k > 1:
            top_probs = top_probs / (top_probs.sum(dim=-1, keepdim=True) + 1e-20)
        top_probs = top_probs * self.route_scale
        head_offsets = (
            torch.arange(self.local_heads, device=tokens.device, dtype=top_indices.dtype)[
                :, None, None
            ]
            * self.num_experts
        )
        global_indices = (top_indices + head_offsets).reshape(num_tokens, self.top_k)
        flat_probs = top_probs.reshape(num_tokens, self.top_k)

        if torch.are_deterministic_algorithms_enabled():
            rows_idx = torch.arange(num_tokens, device=tokens.device).unsqueeze(1)
            probs = torch.zeros(
                (num_tokens, self.routed_experts), dtype=torch.float32, device=tokens.device
            )
            probs.index_put_((rows_idx, global_indices), flat_probs, accumulate=False)
            routing_map_i32 = torch.zeros(
                (num_tokens, self.routed_experts), dtype=torch.int32, device=tokens.device
            )
            routing_map_i32.index_put_(
                (rows_idx, global_indices),
                torch.ones_like(global_indices, dtype=torch.int32),
                accumulate=False,
            )
            routing_map = routing_map_i32.bool()
        else:
            routing_map = torch.zeros(
                (num_tokens, self.routed_experts), dtype=torch.bool, device=tokens.device
            )
            routing_map.scatter_(1, global_indices, True)
            probs = torch.zeros(
                (num_tokens, self.routed_experts), dtype=torch.float32, device=tokens.device
            )
            probs.scatter_(1, global_indices, flat_probs)
        return probs, routing_map

    def forward(
        self,
        hidden: torch.Tensor,
        hp_splits: list[int] | None = None,
        *,
        shared_stream: torch.cuda.Stream | None = None,
        on_dispatch_comm: Callable[[torch.Tensor], torch.Tensor] | None = None,
        on_combine_comm: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Execute multi-head latent MoE via Ulysses HP + Megatron/TE permute & grouped GEMM."""
        expected_width = self.num_heads * self.head_dim
        if hidden.ndim < 2 or hidden.shape[-1] != expected_width:
            raise ValueError(
                f"Expected hidden shape [..., {expected_width}], got {tuple(hidden.shape)}"
            )
        orig_shape = hidden.shape
        hidden_2d = hidden if hidden.ndim == 2 else hidden.reshape(-1, expected_width)

        rows = hidden_2d.shape[0]
        act_dtype = hidden_2d.dtype
        overlap_hp = shared_stream is not None and self.hp_size > 1 and hidden_2d.is_cuda
        overlap_ep = (
            shared_stream is not None
            and self.hp_size == 1
            and self.inner_ep_size > 1
            and hidden_2d.is_cuda
        )

        send_splits: list[int] = []
        resolved_hp_splits: list[int] = []
        if self.hp_size > 1:
            resolved_hp_splits = (
                gather_group_row_counts(rows, hidden_2d.device, self.hp_group)
                if hp_splits is None
                else list(hp_splits)
            )
            send_splits = [rows] * self.hp_size
            packed = (
                hidden_2d.reshape(rows, self.hp_size, self.local_heads, self.head_dim)
                .permute(1, 0, 2, 3)
                .contiguous()
                .reshape(self.hp_size * rows, self.local_heads, self.head_dim)
            )
            if overlap_hp and on_dispatch_comm is not None:
                shared_stream.wait_stream(torch.cuda.current_stream())
            gathered = _all_to_all_varlen(
                self.hp_group, packed, resolved_hp_splits, send_splits, use_nccl_stream=overlap_hp
            )
            del packed
            if overlap_hp and on_dispatch_comm is not None:
                gathered = on_dispatch_comm(gathered)
            local_rows = gathered.shape[0]
        else:
            gathered = hidden_2d.reshape(rows, self.local_heads, self.head_dim)
            local_rows = rows

        if self.local_heads == 1:
            tokens = gathered.reshape(local_rows, self.head_dim)
        else:
            tokens = (
                gathered.transpose(0, 1)
                .contiguous()
                .reshape(self.local_heads * local_rows, self.head_dim)
            )
        del gathered

        probs, routing_map = self._route(tokens, local_rows)
        tokens_per_expert = routing_map.sum(dim=0).long()
        if self.enable_expert_bias and self.router.local_tokens_per_expert is not None:
            if self.router.expert_bias.device != tokens.device:
                self.router.expert_bias = mark_keep_in_fp32(
                    self.router.expert_bias.to(device=tokens.device, dtype=torch.float32)
                )
            if self.router.local_tokens_per_expert.device != tokens.device:
                self.router.local_tokens_per_expert = self.router.local_tokens_per_expert.to(
                    device=tokens.device, dtype=torch.int64
                )
            if self.training and torch.is_grad_enabled() and not self.router.frozen_expert_bias:
                head_start = self.hp_rank * self.routed_experts
                self.router.local_tokens_per_expert[
                    head_start : head_start + self.routed_experts
                ] += tokens_per_expert
        num_out_tokens = tokens.shape[0] * self.top_k
        use_fused_permute = (
            self.moe_permute_fusion
            and tokens.is_cuda
            and HAVE_TE
            and fused_permute is not None
            and fused_unpermute is not None
            and tokens.dtype in (torch.bfloat16, torch.float16, torch.float32)
        )

        if tokens.shape[0] > 0:
            dispatched_tokens, _, reversed_mapping, _, _ = permute(
                tokens, routing_map, num_out_tokens=num_out_tokens, fused=use_fused_permute
            )
        else:
            dispatched_tokens = tokens.reshape(0, self.head_dim)
            reversed_mapping = torch.zeros((0,), dtype=torch.int32, device=tokens.device)

        input_splits: list[int] = []
        output_splits: list[int] = []
        recv_ep_counts: torch.Tensor | None = None
        restore_by_rank: torch.Tensor | None = None
        use_fused_sort = use_fused_permute and fused_sort_chunks_by_index is not None
        if self.inner_ep_size > 1:
            ep_counts = tokens_per_expert.view(self.inner_ep_size, self.local_expert_count)
            recv_ep_counts = torch.empty_like(ep_counts)
            dist.all_to_all_single(recv_ep_counts, ep_counts, group=self.ep_group)
            counts_cpu = (
                torch.cat((ep_counts.sum(dim=1), recv_ep_counts.sum(dim=1)), dim=0).cpu().tolist()
            )
            input_splits = counts_cpu[: self.inner_ep_size]
            output_splits = counts_cpu[self.inner_ep_size :]
            if overlap_ep and on_dispatch_comm is not None:
                shared_stream.wait_stream(torch.cuda.current_stream())
            dispatched_tokens = _all_to_all_varlen(
                self.ep_group,
                dispatched_tokens,
                output_splits,
                input_splits,
                use_nccl_stream=overlap_ep,
            )
            if overlap_ep and on_dispatch_comm is not None:
                dispatched_tokens = on_dispatch_comm(dispatched_tokens)
            if self.local_expert_count > 1 and dispatched_tokens.shape[0] > 0:
                chunk_idxs = torch.arange(self.routed_experts, device=tokens.device)
                sort_by_expert = chunk_idxs.view(
                    self.inner_ep_size, self.local_expert_count
                ).T.ravel()
                restore_by_rank = chunk_idxs.view(
                    self.local_expert_count, self.inner_ep_size
                ).T.ravel()
                dispatched_tokens, _ = sort_chunks_by_idxs(
                    dispatched_tokens, recv_ep_counts.ravel(), sort_by_expert, fused=use_fused_sort
                )
            expert_splits = recv_ep_counts.sum(dim=0).to(dtype=torch.int64)
        else:
            expert_splits = tokens_per_expert

        gate = self.gate_proj(dispatched_tokens, expert_splits)
        up = self.up_proj(dispatched_tokens, expert_splits)
        del dispatched_tokens
        act_fn = self.activation_fn if self.activation_fn is not None else _fused_expert_activation
        activated = act_fn(gate, up, self.expert_dtype)
        del gate, up
        expert_out = self.down_proj(activated, expert_splits)
        del activated

        if self.inner_ep_size > 1:
            if (
                self.local_expert_count > 1
                and expert_out.shape[0] > 0
                and recv_ep_counts is not None
                and restore_by_rank is not None
            ):
                expert_out, _ = sort_chunks_by_idxs(
                    expert_out, recv_ep_counts.T.ravel(), restore_by_rank, fused=use_fused_sort
                )
            if overlap_ep and on_combine_comm is not None:
                shared_stream.wait_stream(torch.cuda.current_stream())
            expert_out = _all_to_all_varlen(
                self.ep_group, expert_out, input_splits, output_splits, use_nccl_stream=overlap_ep
            )
            if overlap_ep and on_combine_comm is not None:
                expert_out = on_combine_comm(expert_out)

        if tokens.shape[0] > 0:
            combined = unpermute(
                expert_out,
                reversed_mapping,
                restore_shape=tokens.shape,
                probs=probs,
                routing_map=routing_map,
                fused=use_fused_permute,
            )
        else:
            combined = tokens.reshape(0, self.head_dim) + (
                (expert_out.sum() + probs.sum()).to(act_dtype) * 0.0
            )
        combined = combined.to(act_dtype)
        # Unused head slices of self.gate receive zero gradient so FSDP grad buffers stay matched.
        if self.hp_size > 1:
            combined = combined + (self.gate.sum() * 0.0).to(act_dtype)

        if self.local_heads == 1:
            local_out = combined.reshape(local_rows, 1, self.head_dim)
        else:
            local_out = (
                combined.view(self.local_heads, local_rows, self.head_dim)
                .transpose(0, 1)
                .contiguous()
            )

        if self.hp_size == 1:
            out_2d = local_out.reshape(rows, expected_width)
        else:
            if overlap_hp and on_combine_comm is not None:
                shared_stream.wait_stream(torch.cuda.current_stream())
            returned = _all_to_all_varlen(
                self.hp_group,
                local_out,
                send_splits,
                resolved_hp_splits,
                use_nccl_stream=overlap_hp,
            )
            del local_out
            if overlap_hp and on_combine_comm is not None:
                returned = on_combine_comm(returned)
            if rows == 0:
                out_2d = returned.reshape(0, expected_width)
            else:
                out_2d = (
                    returned.reshape(self.hp_size, rows, self.local_heads, self.head_dim)
                    .permute(1, 0, 2, 3)
                    .contiguous()
                    .reshape(rows, expected_width)
                )

        return out_2d if len(orig_shape) == 2 else out_2d.reshape(*orig_shape[:-1], expected_width)


def _build_config_expert_activation(
    config: TransformerConfig,
) -> Callable[[torch.Tensor, torch.Tensor, torch.dtype], torch.Tensor] | None:
    """Resolve the per-expert GLU activation callable from ``TransformerConfig``."""
    act_fn = config.activation_func
    clamp_val = config.activation_func_clamp_value
    glu_offset = config.glu_linear_offset
    if act_fn is quick_gelu and clamp_val == 7.0 and glu_offset == 1.0:
        return None

    def _activate(gate: torch.Tensor, up: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
        g = gate.float()
        u = up.float()
        if clamp_val is not None:
            g = g.clamp(max=clamp_val)
            u = u.clamp(min=-clamp_val, max=clamp_val)
        return (act_fn(g) * (u + glu_offset)).to(out_dtype)

    return _activate


class MultiHeadLatentMoELayer(MegatronModule):
    """MCore ``TransformerLayer``-compatible wrapper around :class:`MultiHeadLatentMoE`.

    Activated automatically in GPT / Hybrid MoE specs when ``config.moe_num_heads`` is set.
    Combines optional ``fc1_latent_proj`` / ``fc2_latent_proj`` projections, multi-head latent
    routing with 2D ``(moe_head_parallel_size, inner_ep_size)`` decomposition, and optional
    ``shared_experts`` (including side-stream overlap when ``moe_shared_expert_overlap=True``).
    """

    _shared_expert_stream: torch.cuda.Stream | None = None

    def __init__(
        self,
        config: TransformerConfig,
        submodules=None,
        layer_number: int | None = None,
        pg_collection: ProcessGroupCollection | None = None,
        is_mtp_layer: bool = False,
        hash_moe_layer_threshold: int | None = None,
        name: str | None = None,
    ) -> None:
        super().__init__(config=config)
        del hash_moe_layer_threshold  # Unused; accepted for MoELayer builder parity.
        if config.moe_num_heads is None or config.num_moe_experts is None:
            raise ValueError("MultiHeadLatentMoELayer requires moe_num_heads and num_moe_experts.")
        if pg_collection is None and (
            config.expert_model_parallel_size > 1
            or config.moe_shared_expert_intermediate_size is not None
        ):
            raise ValueError(
                "MultiHeadLatentMoELayer requires an explicit pg_collection when "
                "expert_model_parallel_size > 1 or shared experts are enabled."
            )

        self.submodules = submodules
        self.layer_number = layer_number
        self.is_mtp_layer = is_mtp_layer
        self.pg_collection = pg_collection
        self.tp_group = getattr(pg_collection, "tp", None)

        self.moe_layer_recompute = (
            config.recompute_granularity == "selective"
            and "moe" in (config.recompute_modules or [])
            and config.cuda_graph_impl != "local"
        )
        self.shared_experts_recompute = config.recompute_granularity == "selective" and (
            "shared_experts" in (config.recompute_modules or [])
        )

        ep_group = (
            pg_collection.ep
            if (pg_collection is not None and config.expert_model_parallel_size > 1)
            else None
        )
        hp_group, inner_ep_group = split_ep_into_hp_and_inner_ep(
            ep_group, config.moe_head_parallel_size
        )

        self.fc1_latent_proj: nn.Module | None = None
        self.fc2_norm: nn.Module | None = None
        self.fc2_latent_proj: nn.Module | None = None
        use_te_linear = (
            config.transformer_impl == "transformer_engine" and HAVE_TE and TELinear is not None
        )
        if config.moe_latent_size is not None:
            if use_te_linear:
                self.fc1_latent_proj = TELinear(
                    config.hidden_size,
                    config.moe_latent_size,
                    parallel_mode="duplicated",
                    config=config,
                    init_method=config.init_method,
                    bias=config.add_bias_linear,
                    skip_bias_add=False,
                    skip_weight_param_allocation=False,
                    is_expert=False,
                    name=(name + ".fc1_latent_proj") if name is not None else None,
                )
                if config.moe_use_norm_before_up_proj:
                    self.fc2_norm = TENorm(
                        config=config,
                        hidden_size=config.moe_latent_size,
                        eps=config.layernorm_epsilon,
                    )
                self.fc2_latent_proj = TELinear(
                    config.moe_latent_size,
                    config.hidden_size,
                    parallel_mode="duplicated",
                    config=config,
                    init_method=config.output_layer_init_method,
                    bias=config.add_bias_linear,
                    skip_bias_add=False,
                    skip_weight_param_allocation=False,
                    is_expert=False,
                    name=(name + ".fc2_latent_proj") if name is not None else None,
                )
                self.fc1_latent_proj._tp_group = self.tp_group
                self.fc2_latent_proj._tp_group = self.tp_group
            else:
                self.fc1_latent_proj = nn.Linear(
                    config.hidden_size,
                    config.moe_latent_size,
                    bias=config.add_bias_linear,
                    dtype=config.params_dtype,
                )
                if config.perform_initialization:
                    config.init_method(self.fc1_latent_proj.weight)
                    if self.fc1_latent_proj.bias is not None:
                        nn.init.zeros_(self.fc1_latent_proj.bias)
                if config.moe_use_norm_before_up_proj:
                    norm_cls = nn.RMSNorm if config.normalization == "RMSNorm" else nn.LayerNorm
                    self.fc2_norm = norm_cls(
                        config.moe_latent_size,
                        eps=config.layernorm_epsilon,
                        dtype=config.params_dtype,
                    )
                self.fc2_latent_proj = nn.Linear(
                    config.moe_latent_size,
                    config.hidden_size,
                    bias=config.add_bias_linear,
                    dtype=config.params_dtype,
                )
                if config.perform_initialization:
                    config.output_layer_init_method(self.fc2_latent_proj.weight)
                    if self.fc2_latent_proj.bias is not None:
                        nn.init.zeros_(self.fc2_latent_proj.bias)

        routed_width = (
            config.moe_latent_size if config.moe_latent_size is not None else config.hidden_size
        )
        route_scale = (
            config.moe_router_topk_scaling_factor
            if config.moe_router_topk_scaling_factor is not None
            else 1.0
        )
        expert_width = config.moe_ffn_hidden_size or config.ffn_hidden_size
        self.moe_mlp = MultiHeadLatentMoE(
            hidden_size=routed_width,
            num_heads=config.moe_num_heads,
            num_experts=config.num_moe_experts,
            top_k=config.moe_router_topk,
            intermediate_size=expert_width,
            dtype=config.params_dtype,
            route_scale=route_scale,
            ep_group=inner_ep_group,
            hp_group=hp_group,
            moe_permute_fusion=config.moe_permute_fusion,
            moe_router_fusion=config.moe_router_fusion,
            activation_fn=_build_config_expert_activation(config),
            enable_expert_bias=config.moe_router_enable_expert_bias,
            full_ep_group=ep_group,
        )
        self.router = self.moe_mlp.router

        self.use_shared_expert = config.moe_shared_expert_intermediate_size is not None
        self.shared_expert_overlap = bool(config.moe_shared_expert_overlap)
        self.shared_experts: nn.Module | None = None
        if self.use_shared_expert:
            if submodules is None or getattr(submodules, "shared_experts", None) is None:
                raise ValueError("Shared experts builder is required when shared experts are used.")
            shared_cfg = (
                replace(config, moe_shared_expert_overlap=False)
                if self.shared_expert_overlap
                else config
            )
            self.shared_experts = submodules.shared_experts(
                config=shared_cfg,
                pg_collection=pg_collection,
                gate=config.moe_shared_expert_gate,
                name=(name + ".shared_experts") if name is not None else None,
            )

        if (
            not config.use_cpu_initialization
            and not config.init_model_with_meta_device
            and self.moe_mlp.gate.device.type == "cpu"
        ):
            target_device = torch.cuda.current_device()
            if self.fc1_latent_proj is not None and not use_te_linear:
                self.fc1_latent_proj.to(device=target_device)
                if self.fc2_norm is not None:
                    self.fc2_norm.to(device=target_device)
                self.fc2_latent_proj.to(device=target_device)
            self.moe_mlp.to(device=target_device)

    @classmethod
    def _get_shared_expert_stream(cls, device: torch.device) -> torch.cuda.Stream:
        """Lazily allocate one CUDA side stream per device for shared-expert overlap."""
        if cls._shared_expert_stream is None or cls._shared_expert_stream.device != device:
            cls._shared_expert_stream = torch.cuda.Stream(device=device)
        return cls._shared_expert_stream

    def set_layer_number(self, layer_number: int) -> None:
        """Record the 1-indexed transformer layer number."""
        self.layer_number = layer_number

    def set_for_recompute_pre_mlp_layernorm(self) -> None:
        """Configure shared-expert input saving for FP8/FP4 pre-MLP layernorm recompute."""
        if (
            self.shared_experts is not None
            and not self.shared_experts_recompute
            and hasattr(self.shared_experts, "linear_fc1")
            and HAVE_TE
            and TELinear is not None
            and isinstance(self.shared_experts.linear_fc1, TELinear)
        ):
            from megatron.core.extensions.transformer_engine import set_save_original_input

            set_save_original_input(self.shared_experts.linear_fc1)

    def estimate_flops(
        self,
        *,
        total_real_tokens_in_batch: float,
        seqlen_squared_sum_in_batch: float,
        include_backward: bool = False,
    ) -> float:
        """Estimate FLOPs for routed/shared experts and latent projections."""
        del seqlen_squared_sum_in_batch
        from megatron.core.transformer.moe.moe_layer import moe_flops

        forward = moe_flops(self.config, total_real_tokens_in_batch)
        return (3 if include_backward else 1) * forward

    def _project_down(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.fc1_latent_proj is None:
            return hidden_states
        out = self.fc1_latent_proj(hidden_states)
        return out[0] if isinstance(out, tuple) else out

    def _project_up(self, routed_states: torch.Tensor) -> torch.Tensor:
        if self.fc2_norm is not None:
            routed_states = self.fc2_norm(routed_states)
        if self.fc2_latent_proj is None:
            return routed_states
        out = self.fc2_latent_proj(routed_states)
        return out[0] if isinstance(out, tuple) else out

    def _run_shared_experts(self, hidden_states: torch.Tensor) -> torch.Tensor:
        assert self.shared_experts is not None
        if self.shared_experts_recompute and self.training:
            out = precision_aware_checkpoint(
                self.shared_experts, self.config, self.tp_group, hidden_states
            )
        else:
            out = self.shared_experts(hidden_states)
        return out[0] if isinstance(out, tuple) else out

    def _forward_impl(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, None]:
        can_overlap = (
            self.use_shared_expert
            and self.shared_expert_overlap
            and hidden_states.is_cuda
            and self.moe_mlp.ep_size > 1
        )
        if not can_overlap:
            routed = self._project_up(self.moe_mlp(self._project_down(hidden_states)))
            if self.use_shared_expert:
                routed = routed + self._run_shared_experts(hidden_states)
            return routed, None

        assert self.shared_experts is not None
        shared_stream = self._get_shared_expert_stream(hidden_states.device)
        hidden_states.record_stream(shared_stream)
        record_module_params_on_stream(self.shared_experts, shared_stream)
        shared_holder: list[torch.Tensor] = []
        routed_latent = self.moe_mlp(
            self._project_down(hidden_states),
            shared_stream=shared_stream,
            on_dispatch_comm=make_shared_expert_overlap_hook(
                lambda: self._run_shared_experts(hidden_states), shared_holder, shared_stream
            ),
        )
        routed = self._project_up(routed_latent)
        main_stream = torch.cuda.current_stream()
        main_stream.wait_stream(shared_stream)
        shared = shared_holder[0]
        shared.record_stream(main_stream)
        return routed + shared, None

    def forward(
        self,
        hidden_states: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
        input_ids: torch.Tensor | None = None,
        packed_seq_params=None,
        **kwargs,
    ) -> tuple[torch.Tensor, None]:
        """Execute Multi-Head Latent MoE and return ``(output, None)``."""
        del padding_mask, input_ids, packed_seq_params, kwargs
        if self.moe_layer_recompute and self.training:
            return precision_aware_checkpoint(
                self._forward_impl, self.config, self.tp_group, hidden_states
            )
        return self._forward_impl(hidden_states)
