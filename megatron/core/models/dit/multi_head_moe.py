# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Trainable independently routed latent heads with sparse grouped expert GEMMs."""

import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F

from megatron.core.transformer.module import mark_keep_in_fp32

from .grouped_layers import GroupedLinear, GroupedRMSNorm, swiglu7

_COMPILED_EXPERT_ACT = None


def _expert_swiglu7(gate, up, out_dtype):
    g = gate.clamp(max=7.0)
    u = up.clamp(min=-7.0, max=7.0)
    return (g * torch.sigmoid(1.702 * g) * (u + 1.0)).to(out_dtype)


def _fused_expert_activation(gate, up, out_dtype):
    if not gate.is_cuda or gate.shape[0] <= 1:
        return _expert_swiglu7(gate, up, out_dtype)
    global _COMPILED_EXPERT_ACT
    if _COMPILED_EXPERT_ACT is None:
        _COMPILED_EXPERT_ACT = torch.compile(_expert_swiglu7, dynamic=True, fullgraph=True)
    return _COMPILED_EXPERT_ACT(gate, up, out_dtype)


def _native_grouped_mm(left, right, offsets):
    """Call the native differentiable grouped operator without changing operand precision."""
    grouped = getattr(F, "grouped_mm", None) or getattr(torch, "_grouped_mm", None)
    if grouped is None:
        raise RuntimeError("Multi-head MoE requires PyTorch grouped_mm with CUDA autograd support")
    return grouped(left, right, offs=offsets)


def _grouped_gemm(hidden, weights, offsets, bf16_input=False):
    """Use BF16-input/FP32-output CUDA GEMM or exact FP32 native/CPU arithmetic."""
    if hidden.shape[0] == 0:
        return hidden.new_zeros((0, weights.shape[-1]), dtype=torch.float32) + (
            weights.float().sum() * 0.0
        )
    if hidden.is_cuda:
        if bf16_input:
            from megatron.core.fusions.fused_grouped_gemm import grouped_gemm_bf16_fp32

            return grouped_gemm_bf16_fp32(hidden, weights, offsets, input_is_bf16=True)
        return _native_grouped_mm(hidden.float().contiguous(), weights.float(), offsets)
    ends = offsets.tolist()
    starts = [0] + ends[:-1]
    return torch.cat(
        [
            hidden[start:end].float() @ weights[group].float()
            for group, (start, end) in enumerate(zip(starts, ends))
        ],
        dim=0,
    )


def _initialize_expert_weight(parameter):
    """Sample CPU BF16 weights through bounded FP32 Gaussian temporaries."""
    if parameter.device.type == "cpu" and parameter.dtype == torch.bfloat16:
        with torch.no_grad():
            for chunk in parameter.view(-1).split(16 * 1024 * 1024):
                chunk.copy_(nn.init.normal_(torch.empty_like(chunk, dtype=torch.float32), std=0.02))
    else:
        nn.init.normal_(parameter, std=0.02)


class GroupedExpertLinear(nn.Module):
    """One independently sharded expert projection with ordinary module hooks."""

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

    def forward(self, hidden, offsets, bf16_input=False):
        """Apply the existing grouped projection without altering its arithmetic."""
        return _grouped_gemm(hidden, self.weight, offsets, bf16_input)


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


class _EPAllToAll(torch.autograd.Function):
    """Differentiable variable-split all-to-all across the expert-parallel group."""

    @staticmethod
    def forward(ctx, inputs, output_splits, input_splits, group):
        """Exchange variable-length routed token slices across EP ranks."""
        ctx.input_splits = input_splits
        ctx.output_splits = output_splits
        ctx.group = group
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
        """Reverse the EP all-to-all exchange for routed gradients."""
        grad_output = grad_output.contiguous()
        grad_input = grad_output.new_empty((sum(ctx.input_splits), *grad_output.shape[1:]))
        dist.all_to_all_single(
            grad_input,
            grad_output,
            output_split_sizes=ctx.input_splits,
            input_split_sizes=ctx.output_splits,
            group=ctx.group,
        )
        return grad_input, None, None, None


class MultiHeadLatentMoE(nn.Module):
    """Separate sigmoid top-k router and expert pool for every latent head.

    Biases affect selection only. Selected unbiased sigmoid scores are normalized
    and scaled; gradients reach both selected scores and all selected expert matrices.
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
    ):
        super().__init__()
        if hidden_size % num_heads or not 1 <= top_k <= num_experts:
            raise ValueError("Invalid multi-head expert dimensions or top-k")
        self.num_heads, self.num_experts, self.top_k = num_heads, num_experts, top_k
        self.head_dim, self.route_scale = hidden_size // num_heads, route_scale
        self.ep_group = ep_group
        self.ep_size = dist.get_world_size(ep_group) if ep_group is not None else 1
        count = num_heads * num_experts
        if count % self.ep_size != 0:
            raise ValueError(
                f"Total latent experts ({count}) must be divisible by EP size ({self.ep_size})"
            )
        self.total_experts = count
        self.local_expert_count = count // self.ep_size
        is_expert = self.ep_size > 1
        self.gate = nn.Parameter(torch.empty(count, self.head_dim, dtype=torch.float32))
        # Initialize the router before the child projections to preserve the
        # original seeded router, gate, up, down initialization order.
        self.reset_parameters()
        self.gate_proj = GroupedExpertLinear(
            self.local_expert_count, self.head_dim, intermediate_size, dtype, is_expert=is_expert
        )
        self.up_proj = GroupedExpertLinear(
            self.local_expert_count, self.head_dim, intermediate_size, dtype, is_expert=is_expert
        )
        self.down_proj = GroupedExpertLinear(
            self.local_expert_count, intermediate_size, self.head_dim, dtype, is_expert=is_expert
        )
        self.router = _RouterState(count)

    @property
    def expert_dtype(self):
        """Read child compute metadata before its FSDP unshard hook runs."""
        return self.gate_proj.compute_dtype

    def reset_parameters(self):
        """Initialize only direct parameters; FSDP materializes children separately."""
        nn.init.normal_(self.gate, std=0.02)
        mark_keep_in_fp32(self.gate)

    def _forward_expert_parallel(self, hidden, heads, expert_ids, probabilities):
        """Dispatch sparse top-k latent-head tokens via EP all-to-all, run experts, and combine."""
        rows = hidden.shape[0]
        flat_expert_ids = expert_ids.flatten()
        if flat_expert_ids.numel() > 0:
            order = flat_expert_ids.argsort(stable=True)
            source_rows = (
                torch.arange(rows * self.num_heads, device=hidden.device)
                .view(rows, self.num_heads)
                .transpose(0, 1)
                .unsqueeze(-1)
                .expand(-1, -1, self.top_k)
                .reshape(-1)
                .index_select(0, order)
            )
            token_dtype = (
                torch.bfloat16
                if (hidden.dtype == self.expert_dtype == torch.bfloat16)
                else heads.dtype
            )
            send_tokens = (
                heads.to(token_dtype).reshape(-1, self.head_dim).index_select(0, source_rows)
            )
            send_probs = probabilities.flatten().index_select(0, order)
            expert_counts = torch.bincount(flat_expert_ids, minlength=self.total_experts).view(
                self.ep_size, self.local_expert_count
            )
        else:
            order = flat_expert_ids
            source_rows = flat_expert_ids
            token_dtype = (
                torch.bfloat16
                if (hidden.dtype == self.expert_dtype == torch.bfloat16)
                else heads.dtype
            )
            send_tokens = heads.to(token_dtype).new_zeros((0, self.head_dim))
            send_probs = probabilities.new_zeros((0,))
            expert_counts = torch.zeros(
                (self.ep_size, self.local_expert_count), device=hidden.device, dtype=torch.int64
            )

        recv_expert_counts = torch.empty_like(expert_counts)
        dist.all_to_all_single(recv_expert_counts, expert_counts, group=self.ep_group)
        splits_cpu = torch.stack(
            (expert_counts.sum(dim=1), recv_expert_counts.sum(dim=1)), dim=0
        ).cpu()
        send_splits = splits_cpu[0].tolist()
        recv_splits = splits_cpu[1].tolist()
        total_recv = sum(recv_splits)

        recv_tokens = _EPAllToAll.apply(send_tokens, recv_splits, send_splits, self.ep_group)
        recv_probs = _EPAllToAll.apply(send_probs, recv_splits, send_splits, self.ep_group)
        del send_tokens, send_probs

        offsets = recv_expert_counts.sum(dim=0).cumsum(0).to(torch.int32)
        if total_recv > 0:
            seg_experts = torch.arange(
                self.local_expert_count, device=hidden.device, dtype=torch.int32
            ).repeat(self.ep_size)
            row_experts = torch.repeat_interleave(seg_experts, recv_expert_counts.reshape(-1))
            perm = torch.argsort(row_experts, stable=True)
            grouped_hidden = recv_tokens.index_select(0, perm)
            grouped_probs = recv_probs.index_select(0, perm)
        else:
            perm = None
            grouped_hidden = recv_tokens
            grouped_probs = recv_probs
        del recv_tokens, recv_probs

        bf16_input = hidden.is_cuda and hidden.dtype == self.expert_dtype == torch.bfloat16
        gate = self.gate_proj(grouped_hidden, offsets, bf16_input)
        up = self.up_proj(grouped_hidden, offsets, bf16_input)
        del grouped_hidden
        activated = _fused_expert_activation(gate, up, self.expert_dtype)
        del gate, up
        values = self.down_proj(activated, offsets, bf16_input)
        del activated
        values = (values * grouped_probs.unsqueeze(-1)).to(token_dtype)
        del grouped_probs

        if perm is not None:
            inv_perm = torch.empty_like(perm)
            inv_perm[perm] = torch.arange(total_recv, device=hidden.device, dtype=perm.dtype)
            unpermuted_values = values.index_select(0, inv_perm)
        else:
            unpermuted_values = values
        del values

        returned_values = _EPAllToAll.apply(
            unpermuted_values, send_splits, recv_splits, self.ep_group
        )
        del unpermuted_values
        output = returned_values.new_zeros((rows * self.num_heads, self.head_dim))
        if returned_values.shape[0] > 0:
            output = output.index_add(0, source_rows, returned_values)
        else:
            output = output + returned_values.sum() * 0.0
        return output.to(hidden.dtype).reshape(rows, self.num_heads * self.head_dim)

    def forward(self, hidden):
        """Sort selected token/head pairs by expert, execute three grouped GEMMs, and combine."""
        rows = hidden.shape[0]
        # Accumulate routing and expert input gradients in FP32 before the single
        # cast back to the model activation dtype. Per-expert BF16 casts make
        # cancellation depend on dispatch/scatter order.
        heads = hidden.float().reshape(rows, self.num_heads, self.head_dim)
        logits = torch.einsum(
            "shd,hed->hse",
            heads.float(),
            self.gate.float().view(self.num_heads, self.num_experts, self.head_dim),
        )
        scores = logits.sigmoid()
        bias = self.router.expert_bias.to(device=hidden.device, dtype=torch.float32).view(
            self.num_heads, 1, self.num_experts
        )
        choices = (scores + bias).topk(self.top_k, dim=-1).indices
        probabilities = scores.gather(-1, choices)
        probabilities = probabilities / probabilities.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        probabilities = probabilities * self.route_scale
        expert_ids = (
            choices
            + torch.arange(self.num_heads, device=hidden.device)[:, None, None] * self.num_experts
        )
        if self.ep_size > 1:
            return self._forward_expert_parallel(hidden, heads, expert_ids, probabilities)

        order = expert_ids.flatten().argsort(stable=True)
        # Flatten routing as [head, token, top-k], but keep model activations [token, head].
        source_rows = (
            torch.arange(rows * self.num_heads, device=hidden.device)
            .view(rows, self.num_heads)
            .transpose(0, 1)
            .unsqueeze(-1)
            .expand(-1, -1, self.top_k)
            .reshape(-1)
        )
        source_rows = source_rows.index_select(0, order)
        gathered = heads.reshape(-1, self.head_dim).index_select(0, source_rows)
        counts = torch.bincount(expert_ids.flatten(), minlength=self.num_heads * self.num_experts)
        offsets = counts.cumsum(0).to(torch.int32)
        # Only BF16 source activations use the BF16 tensor-core path. Gathered
        # values are lifted to FP32 for shared router/expert gradient accumulation;
        # arbitrary FP32 activations retain the FP32 native arithmetic path.
        bf16_input = hidden.is_cuda and hidden.dtype == self.expert_dtype == torch.bfloat16
        gate = self.gate_proj(gathered, offsets, bf16_input).clamp(max=7.0)
        up = self.up_proj(gathered, offsets, bf16_input).clamp(min=-7.0, max=7.0)
        activated = (gate * torch.sigmoid(1.702 * gate) * (up + 1)).to(self.expert_dtype)
        # Keep FP32 GEMM results through activation/probability, matching the fused
        # reference precision boundaries. A BF16-output grouped GEMM would round early.
        values = self.down_proj(activated, offsets, bf16_input)
        values = (values * probabilities.flatten().index_select(0, order).unsqueeze(-1)).to(
            hidden.dtype
        )
        output = values.new_zeros((rows * self.num_heads, self.head_dim)).index_add(
            0, source_rows, values
        )
        return output.reshape(rows, self.num_heads * self.head_dim)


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

    def __init__(self, hidden_size, architecture, dtype, eps=1e-6, ep_group=None):
        super().__init__()
        c = architecture
        mid = c.moe_hidden_size or hidden_size
        self.moe_mlp = MultiHeadLatentMoE(
            mid,
            c.moe_num_heads,
            c.num_experts,
            c.top_k,
            c.expert_intermediate_size,
            dtype,
            c.route_scale,
            ep_group=ep_group,
        )
        self.shared_expert_fc1 = GroupedLinear(
            hidden_size, 2 * c.shared_expert_intermediate_size, dtype=dtype
        )
        self.shared_expert_fc2 = GroupedLinear(
            c.shared_expert_intermediate_size, hidden_size, dtype=dtype
        )
        self.modality_specific_shared_expert_fc1 = GroupedLinear(
            hidden_size, 2 * c.modality_expert_intermediate_size, 3, dtype=dtype
        )
        self.modality_specific_shared_expert_fc2 = GroupedLinear(
            c.modality_expert_intermediate_size, hidden_size, 3, dtype=dtype
        )
        self.pre_norm = GroupedRMSNorm(hidden_size, num_groups=3, eps=eps)
        self.split_linear = GroupedLinear(hidden_size, mid, dtype=dtype)
        self.merge_linear = GroupedLinear(mid, hidden_size, dtype=dtype)

    def forward(self, hidden, token_tags):
        """Combine sparse head experts and the two dense shared paths."""
        normalized = self.pre_norm(hidden, token_tags)
        routed = self.merge_linear(self.moe_mlp(self.split_linear(normalized)))
        shared = self.shared_expert_fc2(swiglu7(self.shared_expert_fc1(normalized)))
        modality = self.modality_specific_shared_expert_fc2(
            swiglu7(self.modality_specific_shared_expert_fc1(normalized, token_tags)), token_tags
        )
        return routed + (shared + modality)
