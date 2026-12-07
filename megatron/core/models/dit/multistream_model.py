# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Multistream diffusion transformer with manifold-constrained residual mixing.

The architecture follows SandAI MAGI-2 Preview revision
f68a0f9bbccbea56e0177a9bd912abc3b18ffe61. All operations here support autograd;
the released inference custom operators and global process groups are not used.
"""

import math
from dataclasses import dataclass

import torch
import torch.distributed as dist
from torch import nn
from torch.utils.checkpoint import checkpoint

from megatron.core.fusions.fused_mhc_kernels import fused_add_3, fused_h_aggregate, fused_h_post_bda
from megatron.core.transformer.hyper_connection import BroadcastTensorFused
from megatron.core.transformer.module import MegatronModule, mark_keep_in_fp32

from .config import validate_dit_activation_config
from .gated_attention import GatedGroupedAttention
from .grouped_layers import CoordinateFourierEmbedding, GroupedRMSNorm
from .model import _validate_context_parallel_boundaries, _validate_packed_boundaries
from .multi_head_moe import GroupedSwiGLU, MultiHeadMoEFeedForward, _gather_group_row_counts
from .transformer_layer import DiTTransformerLayer


@dataclass(frozen=True)
class MultiStreamDiTConfig:
    """Architecture fields not already owned by the native TransformerConfig."""

    in_channels: int = 48
    audio_in_channels: int = 64
    text_dim: int = 5120
    patch_size: tuple[int, int, int] = (1, 1, 1)
    num_streams: int = 4
    modality_layers: tuple[int, ...] = (0, 1, 38, 39)
    moe_layers: tuple[int, ...] = tuple(range(2, 38))
    moe_num_heads: int = 12
    moe_head_parallel_size: int = 1
    num_experts: int = 256
    top_k: int = 6
    expert_intermediate_size: int = 1280
    shared_expert_intermediate_size: int = 1280
    modality_expert_intermediate_size: int = 1280
    moe_hidden_size: int | None = None
    route_scale: float = 4.9
    time_channel_dim: int = 64
    alpha_init: float = 0.01
    sinkhorn_iterations: int = 20
    sinkhorn_epsilon: float = 1e-12
    data_layout: object = None

    def __post_init__(self):
        """Preserve tuple fields after native typed checkpoint deserialization."""
        for name in ("patch_size", "modality_layers", "moe_layers"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        for name in (
            "in_channels",
            "audio_in_channels",
            "text_dim",
            "num_streams",
            "moe_num_heads",
            "moe_head_parallel_size",
            "num_experts",
            "top_k",
            "expert_intermediate_size",
            "shared_expert_intermediate_size",
            "modality_expert_intermediate_size",
            "time_channel_dim",
            "sinkhorn_iterations",
        ):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if len(self.patch_size) != 3 or any(type(p) is not int or p < 1 for p in self.patch_size):
            raise ValueError("patch_size must contain three positive integers")
        if self.moe_hidden_size is not None and (
            type(self.moe_hidden_size) is not int or getattr(self, "moe_hidden_size") < 1
        ):
            raise ValueError("moe_hidden_size must be a positive integer or None")
        if self.top_k > self.num_experts:
            raise ValueError("top_k must not exceed num_experts")
        if self.time_channel_dim % 2:
            raise ValueError("time_channel_dim must be even")
        for name in ("route_scale", "alpha_init", "sinkhorn_epsilon"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be finite and positive")

    @property
    def video_patch_dim(self):
        """Latent features consumed by the video adapter."""
        return self.in_channels * math.prod(self.patch_size)

    def validate_transformer_config(self, config):
        """Require supported native execution and independently routed expert dimensions."""
        for name in (
            "tensor_model_parallel_size",
            "pipeline_model_parallel_size",
            "expert_tensor_parallel_size",
        ):
            if getattr(config, name, 1) != 1:
                raise ValueError(f"Multistream DiT currently requires {name}=1")
        ep_size = getattr(config, "expert_model_parallel_size", 1)
        if type(ep_size) is not int or ep_size < 1:
            raise ValueError("Multistream DiT expert_model_parallel_size must be a positive int")
        if self.moe_num_heads % self.moe_head_parallel_size != 0:
            raise ValueError("Latent MoE head count must be divisible by moe_head_parallel_size")
        if ep_size % self.moe_head_parallel_size != 0:
            raise ValueError(
                "expert_model_parallel_size must be divisible by moe_head_parallel_size"
            )
        inner_ep_size = ep_size // self.moe_head_parallel_size
        local_heads = self.moe_num_heads // self.moe_head_parallel_size
        if (local_heads * self.num_experts) % inner_ep_size != 0:
            raise ValueError(
                "Head-group latent experts must be divisible by inner expert-parallel size"
            )
        if config.num_layers < 1 or config.hidden_size < 1 or config.kv_channels < 8:
            raise ValueError("Multistream DiT requires positive layers/hidden and head_dim >= 8")
        if config.hidden_size != config.num_attention_heads * config.kv_channels:
            raise ValueError("Multistream DiT requires hidden_size=heads*head_dim")
        if config.num_attention_heads % config.num_query_groups:
            raise ValueError("Query heads must be divisible by KV heads")
        if (self.moe_hidden_size or config.hidden_size) % self.moe_num_heads:
            raise ValueError("Latent MoE width must be divisible by its head count")
        if self.time_channel_dim > config.hidden_size * self.num_streams:
            raise ValueError("Time channels exceed the expanded adapter width")
        for layers in (self.modality_layers, self.moe_layers):
            if len(set(layers)) != len(layers) or any(
                type(i) is not int or not 0 <= i < config.num_layers for i in layers
            ):
                raise ValueError("Layer indices must be unique and in the transformer range")
        if config.num_moe_experts != self.num_experts or config.moe_router_topk != self.top_k:
            raise ValueError(
                "Native MoE expert count/top-k must match the latent-head architecture"
            )
        if config.moe_ffn_hidden_size != self.expert_intermediate_size:
            raise ValueError("Native moe_ffn_hidden_size must match each head's expert width")
        if config.context_parallel_size > 1:
            if config.transformer_impl != "transformer_engine" or not config.bf16:
                raise ValueError("Multistream CP requires Transformer Engine BF16 attention")
            if config.attention_cp_layout != "zigzag":
                raise ValueError("Multistream CP requires zigzag packing")
            if (
                config.num_attention_heads % config.context_parallel_size
                or config.num_query_groups % config.context_parallel_size
            ):
                raise ValueError("Learned-sink a2a CP requires query and KV heads divisible by CP")

        if (
            config.dynamic_context_parallel
            or config.sequence_parallel
            or config.virtual_pipeline_model_parallel_size is not None
        ):
            raise ValueError("Multistream DiT does not support dynamic CP, SP or virtual pipelines")
        if config.hidden_dropout or config.attention_dropout:
            raise ValueError("Multistream DiT requires zero dropout")
        if (
            config.fp16
            or config.fp8 is not None
            or config.fp4 is not None
            or config.cuda_graph_impl != "none"
        ):
            raise ValueError("Multistream DiT supports eager FP32/BF16 execution")
        if config.transformer_impl not in ("local", "transformer_engine"):
            raise ValueError("Multistream DiT requires local or transformer_engine attention")
        validate_dit_activation_config(config)


class MultiStreamPreAdapter(nn.Module):
    """Independent FP32 modality projections into the expanded residual stream."""

    def __init__(self, config, architecture):
        super().__init__()
        width = config.hidden_size * architecture.num_streams
        self.video_embedder = nn.Linear(architecture.video_patch_dim, width, dtype=torch.float32)
        self.text_embedder = nn.Linear(architecture.text_dim, width, dtype=torch.float32)
        self.audio_embedder = nn.Linear(architecture.audio_in_channels, width, dtype=torch.float32)
        self.rope = CoordinateFourierEmbedding(config.kv_channels)

    def forward(self, batch):
        """Embed three modalities without allocating a max-input-width packed matrix."""
        text = batch.encoder_hidden_states
        if batch.context_parallel_size > 1:
            text = text.index_select(0, batch.text_source_indices)
        hidden = self.text_embedder.weight.new_zeros(
            (batch.position_ids.shape[0], self.text_embedder.out_features)
        )
        # Empty projections remain connected to autograd, including CP-local empty modalities.
        hidden = hidden.index_copy(0, batch.text_indices, self.text_embedder(text.float()))
        hidden = hidden.index_copy(
            0, batch.video_indices, self.video_embedder(batch.hidden_states.float())
        )
        hidden = hidden.index_copy(
            0, batch.audio_indices, self.audio_embedder(batch.audio_hidden_states.float())
        )
        return hidden, self.rope(batch.position_ids)


class MultiStreamPostAdapter(nn.Module):
    """FP32 output normalization/projections for generated video and audio rows."""

    def __init__(self, config, architecture):
        super().__init__()
        width = config.hidden_size * architecture.num_streams
        self.final_norm_video = GroupedRMSNorm(width, eps=config.layernorm_epsilon)
        self.final_norm_audio = GroupedRMSNorm(width, eps=config.layernorm_epsilon)
        self.final_linear_video = nn.Linear(
            width, architecture.video_patch_dim, bias=False, dtype=torch.float32
        )
        self.final_linear_audio = nn.Linear(
            width, architecture.audio_in_channels, bias=False, dtype=torch.float32
        )

    def forward(self, hidden, video_indices, audio_indices):
        """Keep output heads on only their own modality's rows."""
        video = self.final_norm_video(hidden.index_select(0, video_indices).float())
        audio = self.final_norm_audio(hidden.index_select(0, audio_indices).float())
        return self.final_linear_video(video), self.final_linear_audio(audio)


_COMPILED_MHC_AFFINE = None
_COMPILED_SINKHORN_5 = None


def _mhc_affine_impl(
    coefficients: torch.Tensor,
    alpha_pre: torch.Tensor,
    alpha_post: torch.Tensor,
    alpha_res: torch.Tensor,
    bias_pre: torch.Tensor,
    bias_post: torch.Tensor,
    bias_res: torch.Tensor,
    scale: float,
    n: int,
    out_dtype: torch.dtype,
):
    pre, post, residual = coefficients.split((n, n, n * n), dim=-1)
    pre_out = (alpha_pre * scale * pre + bias_pre).sigmoid().to(out_dtype)
    post_out = (2.0 * (alpha_post * scale * post + bias_post).sigmoid()).to(out_dtype)
    res_logits = alpha_res * scale * residual.reshape(-1, n, n) + bias_res
    return pre_out, post_out, res_logits


def _compiled_mhc_affine(
    coefficients, alpha_pre, alpha_post, alpha_res, bias_pre, bias_post, bias_res, scale, n, dtype
):
    global _COMPILED_MHC_AFFINE
    if _COMPILED_MHC_AFFINE is None:
        _COMPILED_MHC_AFFINE = torch.compile(_mhc_affine_impl, dynamic=True, fullgraph=True)
    return _COMPILED_MHC_AFFINE(
        coefficients,
        alpha_pre,
        alpha_post,
        alpha_res,
        bias_pre,
        bias_post,
        bias_res,
        scale,
        n,
        dtype,
    )


def _sinkhorn_col_row_5_impl(matrix: torch.Tensor, eps: float) -> torch.Tensor:
    for _ in range(5):
        matrix = matrix / (matrix.sum(dim=-2, keepdim=True) + eps)
        matrix = matrix / (matrix.sum(dim=-1, keepdim=True) + eps)
    return matrix


def _run_sinkhorn_col_row(logits: torch.Tensor, num_iterations: int, eps: float) -> torch.Tensor:
    matrix = (logits - logits.amax(dim=(-2, -1), keepdim=True)).exp()
    if logits.is_cuda and logits.shape[0] > 1:
        global _COMPILED_SINKHORN_5
        if _COMPILED_SINKHORN_5 is None:
            _COMPILED_SINKHORN_5 = torch.compile(
                _sinkhorn_col_row_5_impl, dynamic=True, fullgraph=True
            )
        chunks, rem = divmod(num_iterations, 5)
        for _ in range(chunks):
            matrix = _COMPILED_SINKHORN_5(matrix, eps)
    else:
        rem = num_iterations
    for _ in range(rem):
        matrix = matrix / (matrix.sum(dim=-2, keepdim=True) + eps)
        matrix = matrix / (matrix.sum(dim=-1, keepdim=True) + eps)
    return matrix


class _CheckpointedSinkhornColRow(torch.autograd.Function):
    """Recompute Sinkhorn iterations in backward without storing per-iteration intermediates."""

    @staticmethod
    def forward(ctx, logits: torch.Tensor, num_iterations: int, eps: float) -> torch.Tensor:
        """Project ``logits`` to doubly stochastic matrices using compiled 5-step chunks."""
        out = _run_sinkhorn_col_row(logits.detach(), num_iterations, eps)
        ctx.save_for_backward(logits)
        ctx.num_iterations = num_iterations
        ctx.eps = eps
        return out

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        """Re-execute Sinkhorn under autograd to differentiate through the iterative projection."""
        (saved_logits,) = ctx.saved_tensors
        with torch.enable_grad():
            logits = saved_logits.detach().requires_grad_(True)
            out = _run_sinkhorn_col_row(logits, ctx.num_iterations, ctx.eps)
            out.backward(grad_output)
        return logits.grad, None, None


class ManifoldTransformerLayer(DiTTransformerLayer):
    """Two attention/MLP updates with learned, Sinkhorn-normalized residual transport.

    This is a DiTTransformerLayer subtype so native MFSDPv2 treats each complete
    layer as one gather/release unit. It intentionally supplies a different
    residual policy rather than invoking the AdaLN layer constructor.
    """

    def __init__(
        self,
        config,
        architecture,
        layer_number,
        pg_collection=None,
        *,
        hp_group=None,
        inner_ep_group=None,
    ):
        MegatronModule.__init__(self, config)
        self.architecture = architecture
        index = layer_number - 1
        self.is_moe_layer = index in architecture.moe_layers
        groups = 3 if index in architecture.modality_layers else 1
        self.attention = GatedGroupedAttention(config, groups, pg_collection, layer_number)
        if self.is_moe_layer:
            self.mlp = MultiHeadMoEFeedForward(
                config.hidden_size,
                architecture,
                config.params_dtype,
                eps=config.layernorm_epsilon,
                ep_group=inner_ep_group,
                hp_group=hp_group,
                moe_permute_fusion=config.moe_permute_fusion,
                moe_router_fusion=config.moe_router_fusion,
                moe_shared_expert_overlap=config.moe_shared_expert_overlap,
            )
        else:
            self.mlp = GroupedSwiGLU(
                config.hidden_size,
                config.ffn_hidden_size,
                groups,
                config.params_dtype,
                eps=config.layernorm_epsilon,
            )
        n, width = architecture.num_streams, config.hidden_size
        for branch in ("attn", "mlp"):
            for kind in ("pre", "post", "res"):
                self.register_parameter(
                    f"mhc_alpha_{kind}_{branch}",
                    nn.Parameter(torch.full((1,), architecture.alpha_init, dtype=torch.float32)),
                )
                shape = (n, n) if kind == "res" else (n,)
                self.register_parameter(
                    f"mhc_bias_{kind}_{branch}",
                    nn.Parameter(torch.zeros(shape, dtype=torch.float32)),
                )
            self.register_parameter(
                f"mhc_phi_fused_{branch}",
                nn.Parameter(torch.empty(n * width, 2 * n + n * n, dtype=torch.float32)),
            )
        self.mhc_norm = GroupedRMSNorm(
            width * n, num_groups=groups, eps=config.layernorm_epsilon, out_dtype=torch.float32
        )
        self.reset_parameters()

    def reset_parameters(self):
        """Initialize only this layer's own mHC tensors, never child weights."""
        for name, parameter in self.named_parameters(recurse=False):
            mark_keep_in_fp32(parameter)
            if "alpha" in name:
                nn.init.constant_(parameter, self.architecture.alpha_init)
            elif "bias" in name:
                nn.init.zeros_(parameter)
            else:
                nn.init.normal_(parameter, std=0.02)

    def _mixing(self, streams, token_tags, branch):
        n = self.architecture.num_streams
        normalized = self.mhc_norm(streams.flatten(1), token_tags)
        coefficients = normalized @ getattr(self, f"mhc_phi_fused_{branch}")
        scale = 1.0 / math.sqrt(streams.shape[1] * streams.shape[2])
        use_fast_path = streams.is_cuda and streams.shape[0] > 1
        affine_fn = _compiled_mhc_affine if use_fast_path else _mhc_affine_impl
        pre, post, res_logits = affine_fn(
            coefficients,
            getattr(self, f"mhc_alpha_pre_{branch}"),
            getattr(self, f"mhc_alpha_post_{branch}"),
            getattr(self, f"mhc_alpha_res_{branch}"),
            getattr(self, f"mhc_bias_pre_{branch}"),
            getattr(self, f"mhc_bias_post_{branch}"),
            getattr(self, f"mhc_bias_res_{branch}"),
            scale,
            n,
            streams.dtype,
        )
        if use_fast_path:
            residual = _CheckpointedSinkhornColRow.apply(
                res_logits,
                self.architecture.sinkhorn_iterations,
                self.architecture.sinkhorn_epsilon,
            )
        else:
            residual = _run_sinkhorn_col_row(
                res_logits,
                self.architecture.sinkhorn_iterations,
                self.architecture.sinkhorn_epsilon,
            )
        return pre, post, residual.to(streams.dtype)

    def forward(
        self,
        hidden,
        token_tags,
        rotary,
        cu_seqlens,
        max_seqlen,
        cu_seqlens_padded=None,
        hp_splits=None,
    ):
        """Mix streams, apply each branch, and transport the residual in source order."""
        n = self.architecture.num_streams
        streams = hidden.reshape(hidden.shape[0], n, self.config.hidden_size)
        use_fused_mhc = streams.is_cuda and streams.shape[0] > 1 and (n & (n - 1)) == 0
        for branch in ("attn", "mlp"):
            if use_fused_mhc:
                s_mix, s_agg, s_res = BroadcastTensorFused.apply(streams, fused_add_3)
                pre, post, residual = self._mixing(s_mix, token_tags, branch)
                inputs = fused_h_aggregate(s_agg.unsqueeze(1), pre.unsqueeze(1)).squeeze(1)
            else:
                pre, post, residual = self._mixing(streams, token_tags, branch)
                inputs = torch.einsum("tn,tnc->tc", pre, streams)

            if branch == "attn":
                output = self.attention(
                    inputs, token_tags, rotary, cu_seqlens, max_seqlen, cu_seqlens_padded
                )
            elif self.is_moe_layer:
                output = self.mlp(inputs, token_tags, hp_splits=hp_splits)
            else:
                output = self.mlp(inputs, token_tags)

            if use_fused_mhc:
                streams = fused_h_post_bda(
                    residual.transpose(-1, -2).unsqueeze(1),
                    s_res.unsqueeze(1),
                    post.unsqueeze(1),
                    output.unsqueeze(1),
                    None,
                ).squeeze(1)
            else:
                streams = torch.einsum("tij,tjc->tic", residual, streams) + torch.einsum(
                    "tn,tc->tnc", post, output
                )
        return streams.flatten(1)


def _split_ep_into_hp_and_inner_ep(ep_group, hp_size):
    """Decompose ``ep_group`` into ``(hp_group, inner_ep_group)`` of sizes ``(HP, EP // HP)``.

    Uses row-major ``[hp_size, inner_ep_size]`` ordering within each EP group so ``inner_ep_group``
    occupies contiguous intra-node ranks while global expert ownership remains contiguous
    ``[ep_rank * local_experts : (ep_rank + 1) * local_experts]``.
    """
    if ep_group is None:
        if hp_size != 1:
            raise ValueError("moe_head_parallel_size > 1 requires an explicit EP process group")
        return None, None
    ep_size = dist.get_world_size(ep_group)
    if ep_size % hp_size != 0:
        raise ValueError(
            f"expert_model_parallel_size ({ep_size}) must be divisible by "
            f"moe_head_parallel_size ({hp_size})"
        )
    inner_ep_size = ep_size // hp_size
    if hp_size == 1:
        return None, (ep_group if inner_ep_size > 1 else None)
    if inner_ep_size == 1:
        return ep_group, None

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
    return my_hp_group, my_inner_ep_group


class _MultiStreamBlock(nn.Module):
    def __init__(self, config, architecture, pg_collection, *, hp_group=None, inner_ep_group=None):
        super().__init__()
        self.layers = nn.ModuleList(
            [
                ManifoldTransformerLayer(
                    config,
                    architecture,
                    i + 1,
                    pg_collection,
                    hp_group=hp_group,
                    inner_ep_group=inner_ep_group,
                )
                for i in range(config.num_layers)
            ]
        )
        self.recompute = config.recompute_granularity == "full"

    def forward(self, hidden, *inputs):
        """Run all manifold transformer layers with optional full-layer checkpointing."""
        for layer in self.layers:
            if self.recompute and torch.is_grad_enabled():
                hidden = checkpoint(layer, hidden, *inputs, use_reentrant=False)
            else:
                hidden = layer(hidden, *inputs)
        return hidden


class MultiStreamDiTModel(MegatronModule):
    """Packed audio/video transformer using explicit process groups and native FSDP units."""

    def __init__(
        self,
        config,
        dit_config,
        pg_collection=None,
        pre_process=True,
        post_process=True,
        vp_stage=None,
    ):
        super().__init__(config)
        dit_config.validate_transformer_config(config)
        if not pre_process or not post_process or vp_stage is not None:
            raise ValueError("Multistream DiT requires a complete pipeline stage")
        if config.transformer_impl == "transformer_engine" and (
            pg_collection is None or pg_collection.tp is None
        ):
            raise ValueError("Transformer Engine requires an explicit TP=1 process group")
        if config.context_parallel_size > 1 and (
            pg_collection is None
            or pg_collection.cp is None
            or pg_collection.cp.size() != config.context_parallel_size
        ):
            raise ValueError("Multistream DiT requires a matching explicit CP group")
        if config.expert_model_parallel_size > 1 and (
            pg_collection is None
            or pg_collection.ep is None
            or pg_collection.ep.size() != config.expert_model_parallel_size
        ):
            raise ValueError("Multistream DiT requires a matching explicit EP group")
        self.dit_config, self.pg_collection = dit_config, pg_collection
        self.pre_process, self.post_process, self.vp_stage = pre_process, post_process, vp_stage
        self.share_embeddings_and_output_weights = False
        ep_group = (
            pg_collection.ep
            if (pg_collection is not None and config.expert_model_parallel_size > 1)
            else None
        )
        self.hp_group, self.inner_ep_group = _split_ep_into_hp_and_inner_ep(
            ep_group, dit_config.moe_head_parallel_size
        )
        self.pre_adapter = MultiStreamPreAdapter(config, dit_config)
        self.post_adapter = MultiStreamPostAdapter(config, dit_config)
        self.block = _MultiStreamBlock(
            config,
            dit_config,
            pg_collection,
            hp_group=self.hp_group,
            inner_ep_group=self.inner_ep_group,
        )
        for module in (self.pre_adapter, self.post_adapter):
            for parameter in module.parameters():
                mark_keep_in_fp32(parameter)

    def set_input_tensor(self, input_tensor):
        """Reject pipeline inputs; the native non-pipelined scheduler supplies None."""
        if input_tensor is not None and not (
            isinstance(input_tensor, (list, tuple)) and all(x is None for x in input_tensor)
        ):
            raise ValueError("Multistream DiT does not accept pipeline inputs")

    def forward(self, batch):
        """Return video/audio velocities in their original packed modality order."""
        cp_size = self.config.context_parallel_size
        if batch.context_parallel_size != cp_size:
            raise ValueError("Multistream batch/model CP sizes do not match")
        if cp_size > 1:
            _validate_context_parallel_boundaries(
                batch.cu_seqlens,
                batch.cu_seqlens_padded,
                batch.position_ids.shape[0],
                batch.max_seqlen,
                cp_size,
            )
        else:
            _validate_packed_boundaries(
                batch.cu_seqlens, batch.position_ids.shape[0], batch.max_seqlen, "cu_seqlens"
            )
        tags = batch.token_tags
        torch._assert_async(
            ((tags >= 0) & (tags < 3)).all(),
            "Multistream tokens require video/audio/text IDs 0/1/2",
        )
        hidden, rotary = self.pre_adapter(batch)
        timesteps = batch.per_token_timesteps
        if timesteps is None or timesteps.shape != tags.shape:
            raise ValueError("Multistream DiT requires one explicit model timestep per token")
        half = self.dit_config.time_channel_dim // 2
        frequencies = torch.exp(
            -math.log(10000) * torch.arange(half, device=hidden.device, dtype=torch.float32) / half
        )
        phase = (timesteps.float() * 1000)[:, None] * frequencies[None]
        time_channels = torch.cat((phase.cos(), phase.sin()), dim=-1)
        hidden = torch.cat(
            (time_channels, hidden[:, self.dit_config.time_channel_dim :]), dim=-1
        ).to(self.config.params_dtype)
        hp_splits = (
            _gather_group_row_counts(hidden.shape[0], hidden.device, self.hp_group)
            if self.hp_group is not None
            else None
        )
        hidden = self.block(
            hidden,
            tags,
            rotary,
            batch.cu_seqlens,
            batch.max_seqlen,
            batch.cu_seqlens_padded,
            hp_splits,
        )
        return self.post_adapter(hidden, batch.video_indices, batch.audio_indices)
