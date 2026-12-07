# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Trainable independently routed latent heads with TE grouped GEMMs and Megatron MoE permute."""

import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F

from megatron.core.extensions.transformer_engine import (
    HAVE_TE,
    fused_permute,
    fused_sort_chunks_by_index,
    fused_topk_with_score_function,
    fused_unpermute,
)
from megatron.core.tensor_parallel.mappings import all_to_all
from megatron.core.transformer.module import mark_keep_in_fp32
from megatron.core.transformer.moe.moe_utils import (
    permute,
    sort_chunks_by_idxs,
    topk_routing_with_score_function,
    unpermute,
)
from megatron.core.transformer.moe.shared_experts import set_tensor_grad_fn_sequence_sr

from .grouped_layers import GroupedLinear, GroupedRMSNorm, _resolve_modality_rows, swiglu7

if HAVE_TE:
    import transformer_engine_torch as tex
    from transformer_engine.pytorch.cpp_extensions import general_grouped_gemm_for_grouped_tensor
    from transformer_engine.pytorch.tensor.storage.grouped_tensor_storage import (
        GroupedTensorStorage,
    )
else:
    tex = None
    general_grouped_gemm_for_grouped_tensor = None
    GroupedTensorStorage = None

_COMPILED_EXPERT_ACT = None


def _expert_swiglu7(gate, up, out_dtype):
    g = gate.float().clamp(max=7.0)
    u = up.float().clamp(min=-7.0, max=7.0)
    return (g * torch.sigmoid(1.702 * g) * (u + 1.0)).to(out_dtype)


def _fused_expert_activation(gate, up, out_dtype):
    if not gate.is_cuda or gate.shape[0] <= 1:
        return _expert_swiglu7(gate, up, out_dtype)
    global _COMPILED_EXPERT_ACT
    if _COMPILED_EXPERT_ACT is None:
        _COMPILED_EXPERT_ACT = torch.compile(_expert_swiglu7, dynamic=True, fullgraph=True)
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


def _native_grouped_mm(left, right, m_splits: list[int]):
    """Differentiable FP32 CUDA fallback when running exact IEEE FP32 tests."""
    grouped = getattr(F, "grouped_mm", None) or getattr(torch, "_grouped_mm", None)
    if grouped is not None:
        offsets = (
            torch.tensor(m_splits, device=left.device, dtype=torch.int32).cumsum(0).to(torch.int32)
        )
        return grouped(left.float().contiguous(), right.float().contiguous(), offs=offsets)
    pieces = torch.split(left.float(), m_splits, dim=0)
    return torch.cat([x @ right[idx].float() for idx, x in enumerate(pieces)], dim=0)


def _grouped_gemm(hidden: torch.Tensor, weights: torch.Tensor, splits):
    """Dispatch to TE grouped-tensor GEMM on BF16/FP16 CUDA or exact FP32 fallback."""
    if hidden.shape[0] == 0:
        out_dtype = (
            weights.dtype if weights.dtype in (torch.bfloat16, torch.float16) else torch.float32
        )
        return hidden.new_zeros((0, weights.shape[-1]), dtype=out_dtype) + (
            weights.sum().to(out_dtype) * 0.0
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


def _initialize_expert_weight(parameter):
    """Sample CPU BF16 weights through bounded FP32 Gaussian temporaries."""
    if parameter.device.type == "cpu" and parameter.dtype == torch.bfloat16:
        with torch.no_grad():
            for chunk in parameter.view(-1).split(16 * 1024 * 1024):
                chunk.copy_(nn.init.normal_(torch.empty_like(chunk, dtype=torch.float32), std=0.02))
    else:
        nn.init.normal_(parameter, std=0.02)


class GroupedExpertLinear(nn.Module):
    """One independently sharded expert projection backed by TE grouped GEMM."""

    def __init__(self, num_experts, input_size, output_size, dtype, *, is_expert=False):
        super().__init__()
        self.is_expert = is_expert
        self.weight = nn.Parameter(torch.empty(num_experts, input_size, output_size, dtype=dtype))
        if is_expert:
            setattr(self.weight, "allreduce", False)
        self.compute_dtype = dtype
        self.reset_parameters()

    def _apply(self, fn, recurse=True):
        # Native FSDP may temporarily install FP32 optimizer DTensors. A
        # device-only transform must not mistake their dtype for compute dtype.
        previous_dtype = self.weight.dtype
        result = super()._apply(fn, recurse=recurse)
        if self.is_expert:
            setattr(self.weight, "allreduce", False)
        if self.weight.dtype != previous_dtype:
            self.compute_dtype = self.weight.dtype
        return result

    def reset_parameters(self):
        """Materialize and initialize this projection independently of its parent."""
        _initialize_expert_weight(self.weight)
        if self.is_expert:
            setattr(self.weight, "allreduce", False)

    def forward(self, hidden, splits):
        """Execute grouped expert projection over ``splits``."""
        return _grouped_gemm(hidden, self.weight, splits)


class _RouterState(nn.Module):
    """Persistent inference-compatible routing statistics; no implicit load-balancing updates."""

    def __init__(self, experts):
        super().__init__()
        self.register_buffer("expert_bias", torch.zeros(experts, dtype=torch.float32, device="cpu"))
        self.register_buffer(
            "expert_bias_ema", torch.zeros(experts, dtype=torch.float32, device="cpu")
        )
        mark_keep_in_fp32(self.expert_bias)
        mark_keep_in_fp32(self.expert_bias_ema)


class _CPUVariableAllToAll(torch.autograd.Function):
    """CPU/Gloo fallback when Megatron's ``mappings.all_to_all`` has no active CUDA device."""

    @staticmethod
    def forward(ctx, group, inputs, output_splits, input_splits):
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
    def backward(ctx, grad_output):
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


def _record_module_params_on_stream(module: nn.Module, stream: torch.cuda.Stream) -> None:
    """Extend caching-allocator lifetimes of ``module`` parameters used on ``stream``."""
    for param in module.parameters():
        data = param.data
        if isinstance(data, torch.Tensor) and data.is_cuda:
            data.record_stream(stream)
        local = getattr(param, "_local_tensor", None)
        if isinstance(local, torch.Tensor) and local.is_cuda:
            local.record_stream(stream)


def _all_to_all_varlen(
    group,
    inputs: torch.Tensor,
    output_splits: list[int],
    input_splits: list[int],
    *,
    use_nccl_stream: bool = False,
):
    """Dispatch CUDA tensors through Megatron ``mappings.all_to_all`` (with CPU Gloo fallback)."""
    if inputs.is_cuda:
        return all_to_all(
            group, inputs, output_splits, input_splits, use_nccl_stream=use_nccl_stream
        )
    if dist.get_world_size(group) == 1:
        return inputs
    return _CPUVariableAllToAll.apply(group, inputs, output_splits, input_splits)


def _gather_group_row_counts(rows: int, device: torch.device, group) -> list[int]:
    """All-gather per-rank token counts across ``group`` once so MoE layers avoid syncs."""
    group_size = dist.get_world_size(group)
    local_count = torch.tensor([rows], device=device, dtype=torch.int64)
    gathered = torch.empty((group_size,), device=device, dtype=torch.int64)
    dist.all_gather_into_tensor(gathered, local_count, group=group)
    return gathered.cpu().tolist()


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
        hidden_size,
        num_heads,
        num_experts,
        top_k,
        intermediate_size,
        dtype,
        route_scale=4.9,
        ep_group=None,
        hp_group=None,
        *,
        moe_permute_fusion: bool = False,
        moe_router_fusion: bool = False,
    ):
        super().__init__()
        if hidden_size % num_heads != 0 or not 1 <= top_k <= num_experts:
            raise ValueError("Invalid multi-head MoE dimensions")
        self.num_heads, self.num_experts, self.top_k = num_heads, num_experts, top_k
        self.head_dim = hidden_size // num_heads
        self.route_scale = route_scale
        self.total_experts = num_heads * num_experts
        self.moe_permute_fusion = bool(moe_permute_fusion)
        self.moe_router_fusion = bool(moe_router_fusion)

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
            self.local_expert_count, self.head_dim, intermediate_size, dtype, is_expert=is_expert
        )
        self.up_proj = GroupedExpertLinear(
            self.local_expert_count, self.head_dim, intermediate_size, dtype, is_expert=is_expert
        )
        self.down_proj = GroupedExpertLinear(
            self.local_expert_count, intermediate_size, self.head_dim, dtype, is_expert=is_expert
        )
        self.router = _RouterState(self.total_experts)

    @property
    def expert_dtype(self):
        """Follow module-level dtype conversions instead of freezing the constructor dtype."""
        return self.gate_proj.compute_dtype

    def reset_parameters(self):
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
            .topk(self.top_k, dim=-1)
            .indices
        )
        top_probs = scores.gather(-1, top_indices)
        top_probs = (
            top_probs / top_probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        ) * self.route_scale
        head_offsets = (
            torch.arange(self.local_heads, device=tokens.device, dtype=top_indices.dtype)[
                :, None, None
            ]
            * self.num_experts
        )
        global_indices = (top_indices + head_offsets).reshape(num_tokens, self.top_k)
        flat_probs = top_probs.reshape(num_tokens, self.top_k)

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
        hidden,
        hp_splits=None,
        *,
        shared_stream: torch.cuda.Stream | None = None,
        on_dispatch_comm=None,
        on_combine_comm=None,
    ):
        """Execute multi-head latent MoE via Ulysses HP + Megatron/TE permute & grouped GEMM."""
        rows = hidden.shape[0]
        act_dtype = hidden.dtype
        overlap_hp = shared_stream is not None and self.hp_size > 1 and hidden.is_cuda
        overlap_ep = (
            shared_stream is not None
            and self.hp_size == 1
            and self.inner_ep_size > 1
            and hidden.is_cuda
        )

        if self.hp_size > 1:
            if hp_splits is None:
                hp_splits = _gather_group_row_counts(rows, hidden.device, self.hp_group)
            send_splits = [rows] * self.hp_size
            packed = (
                hidden.reshape(rows, self.hp_size, self.local_heads, self.head_dim)
                .permute(1, 0, 2, 3)
                .contiguous()
                .reshape(self.hp_size * rows, self.local_heads, self.head_dim)
            )
            if overlap_hp and on_dispatch_comm is not None:
                shared_stream.wait_stream(torch.cuda.current_stream())
            gathered = _all_to_all_varlen(
                self.hp_group, packed, hp_splits, send_splits, use_nccl_stream=overlap_hp
            )
            del packed
            if overlap_hp and on_dispatch_comm is not None:
                gathered = on_dispatch_comm(gathered)
            local_rows = gathered.shape[0]
        else:
            gathered = hidden.reshape(rows, self.local_heads, self.head_dim)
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
            use_fused_sort = use_fused_permute and fused_sort_chunks_by_index is not None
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
        activated = _fused_expert_activation(gate, up, self.expert_dtype)
        del gate, up
        expert_out = self.down_proj(activated, expert_splits)
        del activated

        if self.inner_ep_size > 1:
            if self.local_expert_count > 1 and expert_out.shape[0] > 0:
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
            return local_out.reshape(rows, self.num_heads * self.head_dim)

        if overlap_hp and on_combine_comm is not None:
            shared_stream.wait_stream(torch.cuda.current_stream())
        returned = _all_to_all_varlen(
            self.hp_group, local_out, send_splits, hp_splits, use_nccl_stream=overlap_hp
        )
        del local_out
        if overlap_hp and on_combine_comm is not None:
            returned = on_combine_comm(returned)
        if rows == 0:
            return returned.reshape(0, self.num_heads * self.head_dim)
        return (
            returned.reshape(self.hp_size, rows, self.local_heads, self.head_dim)
            .permute(1, 0, 2, 3)
            .contiguous()
            .reshape(rows, self.num_heads * self.head_dim)
        )


class GroupedSwiGLU(nn.Module):
    """Zero-centered pre-norm and interleaved SwiGLU7 feed-forward matrices."""

    def __init__(self, hidden_size, intermediate_size, num_groups, dtype, eps=1e-6):
        super().__init__()
        self.pre_norm = GroupedRMSNorm(hidden_size, num_groups=num_groups, eps=eps)
        self.up_gate_proj = GroupedLinear(
            hidden_size, 2 * intermediate_size, num_groups, dtype=dtype
        )
        self.down_proj = GroupedLinear(intermediate_size, hidden_size, num_groups, dtype=dtype)

    def forward(self, hidden, token_tags):
        """Evaluate the dense per-modality feed-forward branch."""
        hidden = self.pre_norm(hidden, token_tags)
        return self.down_proj(swiglu7(self.up_gate_proj(hidden, token_tags)), token_tags)


class MultiHeadMoEFeedForward(nn.Module):
    """Latent routed experts plus shared and modality-specific shared experts."""

    _shared_expert_stream: torch.cuda.Stream | None = None

    def __init__(
        self,
        hidden_size,
        architecture,
        dtype,
        eps=1e-6,
        ep_group=None,
        hp_group=None,
        *,
        moe_permute_fusion: bool = False,
        moe_router_fusion: bool = False,
        moe_shared_expert_overlap: bool = False,
    ):
        super().__init__()
        c = architecture
        mid = c.moe_hidden_size or hidden_size
        self.moe_shared_expert_overlap = bool(moe_shared_expert_overlap)
        self.moe_mlp = MultiHeadLatentMoE(
            mid,
            c.moe_num_heads,
            c.num_experts,
            c.top_k,
            c.expert_intermediate_size,
            dtype,
            c.route_scale,
            ep_group=ep_group,
            hp_group=hp_group,
            moe_permute_fusion=moe_permute_fusion,
            moe_router_fusion=moe_router_fusion,
        )
        self.pre_norm = GroupedRMSNorm(hidden_size, num_groups=3, eps=eps)
        self.split_linear = GroupedLinear(hidden_size, mid, dtype=dtype)
        self.merge_linear = GroupedLinear(mid, hidden_size, dtype=dtype)
        self.shared_expert_fc1 = GroupedLinear(
            hidden_size, 2 * c.shared_expert_intermediate_size, dtype=dtype
        )
        self.shared_expert_fc2 = GroupedLinear(
            c.shared_expert_intermediate_size, hidden_size, dtype=dtype
        )
        self.modality_specific_shared_expert_fc1 = GroupedLinear(
            hidden_size, 2 * c.modality_expert_intermediate_size, num_groups=3, dtype=dtype
        )
        self.modality_specific_shared_expert_fc2 = GroupedLinear(
            c.modality_expert_intermediate_size, hidden_size, num_groups=3, dtype=dtype
        )

    @classmethod
    def _get_shared_expert_stream(cls, device: torch.device) -> torch.cuda.Stream:
        """Lazily allocate one shared-expert side stream per CUDA device."""
        if cls._shared_expert_stream is None or cls._shared_expert_stream.device != device:
            cls._shared_expert_stream = torch.cuda.Stream(device=device)
        return cls._shared_expert_stream

    def forward(self, hidden, token_tags, hp_splits=None):
        """Combine routed experts with global and modality-specific shared SwiGLU7 branches."""
        normalized = self.pre_norm(hidden, token_tags)
        can_overlap = (
            self.moe_shared_expert_overlap and normalized.is_cuda and self.moe_mlp.ep_size > 1
        )
        if not can_overlap:
            routed = self.merge_linear(
                self.moe_mlp(self.split_linear(normalized), hp_splits=hp_splits)
            )
            shared = self.shared_expert_fc2(swiglu7(self.shared_expert_fc1(normalized)))
            modal = self.modality_specific_shared_expert_fc2(
                swiglu7(self.modality_specific_shared_expert_fc1(normalized, token_tags)),
                token_tags,
            )
            return routed + (shared + modal)

        shared_stream = self._get_shared_expert_stream(normalized.device)
        normalized.record_stream(shared_stream)
        token_tags.record_stream(shared_stream)
        for row_idx in _resolve_modality_rows(token_tags, 3):
            row_idx.record_stream(shared_stream)
        for mod in (
            self.shared_expert_fc1,
            self.shared_expert_fc2,
            self.modality_specific_shared_expert_fc1,
            self.modality_specific_shared_expert_fc2,
        ):
            _record_module_params_on_stream(mod, shared_stream)

        shared_holder: list[torch.Tensor] = []
        modal_holder: list[torch.Tensor] = []

        def _make_overlap_hook(branch_fn, holder: list[torch.Tensor]):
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

        routed_latent = self.moe_mlp(
            self.split_linear(normalized),
            hp_splits=hp_splits,
            shared_stream=shared_stream,
            on_dispatch_comm=_make_overlap_hook(
                lambda: self.shared_expert_fc2(swiglu7(self.shared_expert_fc1(normalized))),
                shared_holder,
            ),
            on_combine_comm=_make_overlap_hook(
                lambda: self.modality_specific_shared_expert_fc2(
                    swiglu7(self.modality_specific_shared_expert_fc1(normalized, token_tags)),
                    token_tags,
                ),
                modal_holder,
            ),
        )
        routed = self.merge_linear(routed_latent)
        main_stream = torch.cuda.current_stream()
        main_stream.wait_stream(shared_stream)
        shared = shared_holder[0]
        modal = modal_holder[0]
        shared.record_stream(main_stream)
        modal.record_stream(main_stream)
        return (routed + modal) + shared
