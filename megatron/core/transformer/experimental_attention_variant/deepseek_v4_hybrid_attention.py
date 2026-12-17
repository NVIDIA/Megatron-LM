# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.


import logging
from contextlib import nullcontext
from dataclasses import dataclass
from functools import lru_cache, partial
from typing import Callable, NoReturn, Optional, Union

import torch

from megatron.core import tensor_parallel
from megatron.core.component_nvtx import component, layer_scope
from megatron.core.dist_checkpointing.mapping import ShardedStateDict, ShardedTensor
from megatron.core.env_flags import env_flag
from megatron.core.extensions import te_wgrad_overlap
from megatron.core.extensions.transformer_engine import HAVE_TE
from megatron.core.models.common.embeddings import (
    RotaryEmbedding,
    YarnRotaryEmbedding,
    apply_rotary_pos_emb,
)
from megatron.core.ops.attention.csa import output_rope as output_rope_ops
from megatron.core.ops.attention.csa.output_rope import OutputRopeParams
from megatron.core.pipeline_parallel.fine_grained_activation_offload import (
    FineGrainedActivationOffloadingInterface as off_interface,
)
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer.attention import Attention, QKVLayout
from megatron.core.transformer.enums import AttnMaskType
from megatron.core.transformer.experimental_attention_variant.csa import (
    CompressedSparseAttentionBuilder,
)
from megatron.core.transformer.experimental_attention_variant.csa_utils import (
    cp_utils,
    csa2_early_compressor,
)
from megatron.core.transformer.spec_utils import ModuleSpec, build_module, get_module
from megatron.core.transformer.torch_norm import LayerNormBuilder
from megatron.core.transformer.transformer_config import MLATransformerConfig
from megatron.core.typed_torch import apply_module, not_none
from megatron.core.utils import ensure_params_ready, get_pg_size, is_te_min_version

try:
    from megatron.core.fusions.fused_mla_yarn_rope_apply import (
        fused_mla_rope_inplace,
        fused_mla_rope_out_of_place,
    )
except Exception:
    fused_mla_rope_inplace = None
    fused_mla_rope_out_of_place = None


if HAVE_TE:
    from megatron.core.extensions.transformer_engine import (
        TELinear,
        fp8_autocast,
        fp8_model_init,
        set_save_original_input,
    )
else:
    TEColumnParallelLinear, TELinear, set_save_original_input = (None, None, None)
    fp8_autocast, fp8_model_init = None, None


@torch.compile
def _q_rms_norm(q: torch.Tensor, eps: float) -> torch.Tensor:
    """Fused RMS normalization for query tensor (no learnable weight)."""
    return q * torch.rsqrt(q.square().mean(-1, keepdim=True) + eps)


def _initialize_grouped_output_projection(
    weight: torch.Tensor,
    *,
    init_method: Callable[[torch.Tensor], None],
    perform_initialization: bool,
) -> None:
    """Preserve the legacy initialization layout and the no-initialization contract."""
    if perform_initialization:
        init_method(weight.view(-1, weight.size(-1)))


# MCORE_DSV4_GROUP_PROJ_BMM (read once at import; on by default) runs the legacy (non-TE) grouped
# output projection as strided-batched GEMMs on the token-major tensors instead of torch.einsum.
# einsum runs the same per-group BF16 GEMMs over a group-major [g, tokens, *] layout, so its
# output and, in backward, the [tokens, g, d] input gradient are copied back to token-major; at
# the 64K CP16 proxy shape those copies cost ~0.6 s/step (one strided copy of the input gradient
# per layer and microbatch dominates). Outputs and both gradients matched einsum bit for bit in
# testing, but cuBLAS may select another algorithm for the strided operands on other GPUs or
# library versions. MCORE_DSV4_GROUP_PROJ_BMM=0 restores einsum.
_GROUP_PROJ_BMM = env_flag("MCORE_DSV4_GROUP_PROJ_BMM", True)

# MCORE_DSV4_WQB_WGRAD_OVERLAP (read once at import; off by default) runs the wgrad GEMM of the
# TE query up-projection (wq_b) on a side stream next to its dgrad GEMM (te_wgrad_overlap). At
# 4096 tokens per rank the dgrad (M=4096, N=1280, K=32768) is 320 output tiles, 2.1 waves on a
# GB300's 152 SMs; the wgrad's tiles fill the SMs its last wave leaves idle. Same kernels on the
# same inputs: outputs and gradients are bit-identical.
_WQB_WGRAD_OVERLAP = env_flag("MCORE_DSV4_WQB_WGRAD_OVERLAP", False)


class _GroupedProjectionBMM(torch.autograd.Function):
    """y[..., j, :] = x[..., j, :] @ w[j].T with w = weight.view(groups, rank, d), copy-free.

    cuBLAS reads and writes the token-major tensors through per-group strided views (leading
    dimension groups * width, batch stride width), so neither direction materializes a
    group-major copy of the input, the output or the input gradient.
    """

    @staticmethod
    def forward(ctx, input_: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        """Project each group of the contiguous [..., groups, d] input to [..., groups, rank]."""
        groups, width = input_.shape[-2:]
        x = input_.view(-1, groups, width)
        w = weight.view(groups, -1, width)
        out = torch.empty((x.size(0), groups, w.size(1)), dtype=x.dtype, device=x.device)
        torch.bmm(x.transpose(0, 1), w.transpose(1, 2), out=out.transpose(0, 1))
        ctx.save_for_backward(input_, weight)
        return out.view(*input_.shape[:-1], w.size(1))

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        """Input and weight gradients, again through strided views of the token-major tensors."""
        input_, weight = ctx.saved_tensors
        groups, width = input_.shape[-2:]
        x = input_.view(-1, groups, width)
        w = weight.view(groups, -1, width)
        grad = grad_output.contiguous().view(-1, groups, w.size(1)).transpose(0, 1)
        grad_input = grad_weight = None
        if ctx.needs_input_grad[0]:
            grad_input = torch.empty_like(x)
            torch.bmm(grad, w, out=grad_input.transpose(0, 1))
            grad_input = grad_input.view(input_.shape)
        if ctx.needs_input_grad[1]:
            grad_weight = torch.bmm(grad.transpose(1, 2), x.transpose(0, 1)).view(weight.shape)
        return grad_input, grad_weight


def _cp_halo_rows(compress_ratio: int, csa_window_size: int) -> int:
    """The number of hidden rows cp_utils.exchange_cp_boundary_hidden sends (its D_window)."""
    d_comp = 8 if compress_ratio == 4 else compress_ratio if compress_ratio > 1 else 0
    return max(int(csa_window_size), d_comp)


# MCORE_DSV4_CP_SHARED_ROPE_POSITIONS (read once at import; off by default): with context
# parallelism, the fused Q and KV RoPE of get_query_key_value_tensors each looked up their rows'
# positions within the packed sequences (cp_utils._thd_cp_position_ids: arange, searchsorted,
# clamp, two gathers, compares and a where, 14 small kernels), for the Q rows and again for the
# KV rows (the halo rows, then the same local rows), in every layer and microbatch: 28 of the 61
# kernels of a layer's QKV projection, about 51 us per layer and microbatch at the 64K CP16
# proxy shape (66 ms per step in the 1040 TF/GPU profile). A row's position depends only on the
# packed prefixes and the row, which all layers of a forward share. With the switch the KV
# rows' positions are computed once per CSA2State (one forward of the stack), and the Q rows'
# (and the CP output RoPE's) are slices of them. The RoPE kernels read the same positions, so
# outputs and gradients are bit-identical.
_CP_SHARED_ROPE_POSITIONS = env_flag("MCORE_DSV4_CP_SHARED_ROPE_POSITIONS", False)


def _cp_rope_positions(
    state, cu_seqlens: torch.Tensor, global_start: int, rows: int
) -> torch.Tensor:
    """``cp_utils._thd_cp_position_ids(cu_seqlens, global_start, rows)``, shared per forward.

    With a ``state`` (the forward's CSA2State; MCORE_DSV4_CP_SHARED_ROPE_POSITIONS), the first
    call computes the positions and keeps them on the state; a later call for the same prefix
    tensor (by identity) and rows within the kept range returns a view of them, since each
    row's position depends only on the prefixes and the row. Other calls compute their own.
    """
    cached = getattr(state, "dsv4_cp_rope_positions", None)
    if cached is not None:
        prefix, start, positions = cached
        offset = int(global_start) - start
        if prefix is cu_seqlens and offset >= 0 and offset + rows <= positions.shape[0]:
            return positions[offset : offset + rows]
    positions = cp_utils._thd_cp_position_ids(cu_seqlens, global_start, rows)
    if state is not None:
        # A Python attribute of this forward's state: CSA2State is created per forward.
        state.dsv4_cp_rope_positions = (cu_seqlens, int(global_start), positions)
    return positions


# MCORE_DSV4_CP_HALO_KV_BUFFER (read once at import; off by default): with context parallelism,
# the KV projection reads the D_window (128) halo rows received from the previous CP rank and
# then this rank's hidden rows, and torch.cat built that input ([128 + 4096, 5120] at the 64K
# CP16 proxy shape, a 43 MB copy, 17 us per layer and microbatch: 22 ms per step in the 1040
# TF/GPU profile). With the switch the layer's input RMSNorm writes its output into rows 128..
# of a buffer of 128 + 4096 rows (DSv4HybridAttention.norm_input_into_halo_buffer, which
# TransformerLayer._run_input_layernorm calls), the halo exchange receives into rows 0..127, and
# the KV projection reads the buffer in place (_JoinAdjacentRows, whose backward hands on the
# two row ranges of the gradient as torch.cat's does). The halo receive buffer's zero fill then
# runs only on CP rank 0, which receives nothing. The norm calls TE's rmsnorm_fwd/rmsnorm_bwd
# with the arguments of transformer_engine.pytorch.RMSNorm, and the KV projection reads the
# same values: bit-identical. Other norms, offloaded or checkpointed input norms and other
# callers keep torch.cat.
_CP_HALO_KV_BUFFER = env_flag("MCORE_DSV4_CP_HALO_KV_BUFFER", False)


class _RMSNormIntoHaloBuffer(torch.autograd.Function):
    """transformer_engine.pytorch.RMSNorm writing into rows ``head_rows..`` of a new buffer.

    The same rmsnorm_fwd and rmsnorm_bwd calls, with the same arguments, as TE's RMSNorm
    operation (MCORE_DSV4_CP_HALO_KV_BUFFER). Returns the normalized rows and the buffer's
    first ``head_rows`` rows (zeros if ``zero_head``, else uninitialized: the CP halo
    exchange receives into them), both views of the buffer. Nothing may modify the buffer in
    place afterwards: autograd would then rebuild these views' history from the buffer, which
    has none. The exchange's receive and the norm's own write are not tracked by autograd.
    """

    @staticmethod
    def forward(
        ctx, x, weight, head_rows, zero_head, eps, zero_centered_gamma, sm_margin, bwd_sm_margin
    ):
        """Normalize ``x`` into the new buffer; return (normalized rows, head rows)."""
        import transformer_engine_torch as tex
        from transformer_engine.pytorch.constants import TE_DType

        ctx.set_materialize_grads(False)
        inner = weight.numel()
        buffer = torch.empty(
            (head_rows + x.shape[0],) + tuple(x.shape[1:]), dtype=x.dtype, device=x.device
        )
        if zero_head:
            buffer[:head_rows].zero_()
        out = buffer[head_rows:]
        x_2d = x.contiguous().view(-1, inner)
        _, _, rstdevs = tex.rmsnorm_fwd(
            x_2d,
            weight.view(inner),
            eps,
            out.view(-1, inner),
            None,
            TE_DType[x.dtype],
            sm_margin,
            zero_centered_gamma,
        )
        ctx.save_for_backward(x_2d, rstdevs, weight)
        ctx.zero_centered_gamma = zero_centered_gamma
        ctx.bwd_sm_margin = bwd_sm_margin
        return out, buffer[:head_rows]

    @staticmethod
    def backward(ctx, grad_out, grad_head):
        """TE RMSNorm's backward; the head rows are not outputs of the norm."""
        import transformer_engine_torch as tex
        from transformer_engine.pytorch.utils import clear_tensor_data

        if grad_out is None:
            return (None,) * 8
        x_2d, rstdevs, weight = ctx.saved_tensors
        dy = grad_out.contiguous().view(x_2d.size())
        dx, dw = tex.rmsnorm_bwd(
            dy, x_2d, rstdevs, weight.view(-1), ctx.bwd_sm_margin, ctx.zero_centered_gamma
        )
        clear_tensor_data(x_2d)
        clear_tensor_data(rstdevs)
        return dx.view(grad_out.size()), dw.view(weight.shape), None, None, None, None, None, None


def _norm_into_halo_buffer_supported(norm, hidden_states: torch.Tensor) -> bool:
    """Whether ``norm`` is a plain TE RMSNorm that _RMSNormIntoHaloBuffer reproduces exactly."""
    if not HAVE_TE:
        return False
    import transformer_engine.pytorch as te

    weight = getattr(norm, "weight", None)
    return (
        type(norm) is te.RMSNorm
        and not getattr(norm, "returns_residual", False)
        and isinstance(getattr(norm, "_sm_margins", None), dict)
        and isinstance(weight, torch.Tensor)
        and type(weight) is torch.nn.Parameter
        and weight.dtype == hidden_states.dtype
        and hidden_states.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and hidden_states.is_cuda
        and hidden_states.ndim >= 2
        and hidden_states.shape[-1] == weight.numel()
        and not torch.is_autocast_enabled("cuda")
    )


class _JoinAdjacentRows(torch.autograd.Function):
    """``torch.cat((head, tail))`` of two contiguous row blocks that are adjacent in memory.

    Returns a view spanning both (MCORE_DSV4_CP_HALO_KV_BUFFER: the received halo rows and the
    hidden rows written by the input norm), without copying; backward returns the two row
    ranges of the gradient, as torch.cat's backward does.
    """

    @staticmethod
    def forward(ctx, head, tail):
        """View head and tail as one tensor."""
        ctx.rows = head.shape[0]
        shape = (head.shape[0] + tail.shape[0],) + tuple(head.shape[1:])
        return head.as_strided(shape, tail.stride(), head.storage_offset())

    @staticmethod
    def backward(ctx, grad):
        """The rows of each input."""
        return grad[: ctx.rows], grad[ctx.rows :]


def _rows_adjacent(head: torch.Tensor, tail: torch.Tensor) -> bool:
    """Whether contiguous ``tail`` starts right where contiguous ``head`` ends in one storage."""
    return (
        head.is_contiguous()
        and tail.is_contiguous()
        and head.dtype == tail.dtype
        and head.device == tail.device
        and head.ndim == tail.ndim
        and head.shape[1:] == tail.shape[1:]
        and head.untyped_storage().data_ptr() == tail.untyped_storage().data_ptr()
        and head.data_ptr() + head.numel() * head.element_size() == tail.data_ptr()
    )


# MCORE_DSV4_SHARED_INPUT_QUANT (read once at import; off by default): the input norm's output h
# is quantized to MXFP8 once for the query down-projection (wq_a) and the KV projection (wkv).
# Each TE Linear quantized its own input (row-wise for fprop, column-wise for wgrad, kept for
# backward): h [4096, 5120] for wq_a (12.8 us) and, under context parallelism, the halo rows and
# h, [4224, 5120], for wkv (19.6-20 us per layer and microbatch in a 16-GPU profile, h having left
# the L2 cache). With the switch (te_shared_input_quantization), wq_a's quantization of h writes
# into rows 128.. of buffers sized for [halo; h], and wkv's quantizes only the 128 halo rows
# (after the halo exchange) and interleaves the two blocks' column-wise scale tiles (676 KB):
# MXFP8 scales cover 32-element blocks and the halo is whole 128-row tiles of the swizzled scale
# layout, so every byte equals TE's own quantization of each input. Only where wkv's input is
# the halo rows in front of h's memory (MCORE_DSV4_CP_HALO_KV_BUFFER), or h itself (no context
# parallelism); not under mla_up_proj recompute. Measured at the proxy shape: 5.1-6.7 us less per
# layer and microbatch (the halo quantize and the interleave cost 7.6 us, and wkv's GEMM reads h's
# FP8 rows from DRAM instead of L2). Both layers keep the shared column-wise data for backward
# (20 MiB less per layer and microbatch). Bit-identical.
_SHARED_INPUT_QUANT = env_flag("MCORE_DSV4_SHARED_INPUT_QUANT", False)


# MCORE_DSV4_WQA_DGRAD_ACCUMULATE (read once at import; off by default): the attention input (the
# normalized hidden states, 4096 x 5120 at the 64K CP16 proxy shape) is read by the Q
# down-projection (wq_a) and by the KV projection (and, in Full layers, by the CSA compressor),
# and autograd added wq_a's dgrad to the other readers' gradient sum in a separate BF16 add (about
# 20 us per layer and microbatch; 26 ms per step in a 16-GPU profile). With the switch the other
# readers read the hidden states through a node (te_dgrad_accumulate.route_input_gradient) that
# hands their gradient sum, summed by autograd as before, to wq_a's backward, whose MXFP8 (or
# BF16) dgrad GEMM accumulates into it (cuBLASLt beta = 1: its FP32 result is rounded to BF16 and
# then added, as the BF16 add did). The node also makes autograd run wq_a's backward after the
# other readers', as it did anyway (wq_a reads the input first in forward); the CP halo
# exchange's gradient is added afterwards, as before. Same sums in the same order: outputs and
# gradients are bit-identical.
_WQA_DGRAD_ACCUMULATE = env_flag("MCORE_DSV4_WQA_DGRAD_ACCUMULATE", False)


def _take_wqa_routed_hidden(attention, hidden_states: torch.Tensor) -> torch.Tensor:
    """The routed alias of ``hidden_states`` that ``attention.get_query_key_value_tensors`` made
    for wq_a's other readers (MCORE_DSV4_WQA_DGRAD_ACCUMULATE), else ``hidden_states``."""
    if not _WQA_DGRAD_ACCUMULATE:
        return hidden_states
    routed = getattr(attention, "_wqa_routed_hidden", None)
    if routed is None:
        return hidden_states
    attention._wqa_routed_hidden = None
    if routed[0] is not hidden_states:
        # Not the tensor wq_a's route was made for: the core attention reads it unrouted, so its
        # gradient reaches the input before wq_a's accumulated dgrad (the same values summed in
        # another order: no longer bit-identical to the switch off). No caller does this today.
        _warn_wqa_route_mismatch()
        return hidden_states
    return routed[1]


@lru_cache(maxsize=None)
def _warn_output_rope_o_inplace_unused(reason: str) -> None:
    """Logged once per process and reason (MCORE_OUTPUT_ROPE_O_INPLACE)."""
    logging.getLogger(__name__).warning(
        "MCORE_OUTPUT_ROPE_O_INPLACE has no effect: %s, which is not verified to be done with "
        "the rotated attention output before the attention backward, so the saved output is "
        "still un-rotated out of place (the default path).",
        reason,
    )


@lru_cache(maxsize=None)
def _warn_shared_input_quant_unused() -> None:
    """Logged once per process (MCORE_DSV4_SHARED_INPUT_QUANT)."""
    logging.getLogger(__name__).warning(
        "MCORE_DSV4_SHARED_INPUT_QUANT has no effect under context parallelism where the input "
        "norm did not write h behind the halo rows of the KV projection's input "
        "(MCORE_DSV4_CP_HALO_KV_BUFFER): wq_a and wkv quantize their inputs separately (the "
        "default path)."
    )


@lru_cache(maxsize=None)
def _warn_wqa_route_mismatch() -> None:
    """Logged once per process (MCORE_DSV4_WQA_DGRAD_ACCUMULATE)."""
    logging.getLogger(__name__).warning(
        "MCORE_DSV4_WQA_DGRAD_ACCUMULATE: the core attention got hidden states other than the "
        "ones wq_a's input-gradient route was made for; they stay unrouted (same values, summed "
        "in another order)."
    )


@dataclass
class DSv4HybridSelfAttentionSubmodules:
    """Submodules for the DSv4HybridAttention layer."""

    q_layernorm: LayerNormBuilder
    kv_layernorm: LayerNormBuilder

    linear_q_down_proj: Union[ModuleSpec, type] = None
    linear_q_up_proj: Union[ModuleSpec, type] = None
    linear_kv_proj: Union[ModuleSpec, type] = None
    core_attention: CompressedSparseAttentionBuilder | None = None
    linear_o_group_proj: Union[ModuleSpec, type] = None
    linear_proj: Union[ModuleSpec, type] = None


class DSv4HybridAttention(Attention):
    """DeepSeek-v4 Hybrid Attention layer."""

    def __init__(
        self,
        config: MLATransformerConfig,
        submodules: DSv4HybridSelfAttentionSubmodules,
        layer_number: int,
        attn_mask_type: AttnMaskType,
        attention_type: str,
        cp_comm_type: Optional[str] = None,
        pg_collection: Optional[ProcessGroupCollection] = None,
        pp_layer_offset: Optional[int] = None,
        is_mtp_layer: bool = False,
        compress_ratio: Optional[int] = None,
        name: str | None = None,
    ) -> None:

        if pg_collection is None:
            raise ValueError("DSv4 hybrid attention requires an explicit ProcessGroupCollection.")

        if config.experimental_attention_variant != "dsv4_hybrid":
            raise ValueError(
                "DSv4 attention requires experimental_attention_variant='dsv4_hybrid' "
                "so the config validates and derives DSv4 projection dimensions."
            )
        assert config.multi_latent_attention, "Currently only MLA supports sparse attention."
        assert config.qk_l2_norm is False, "qk_l2_norm is not supported with MLA."
        assert (
            config.transformer_impl == "transformer_engine"
        ), "DSv4 HybridModel currently supports only the transformer-engine implementation."

        super().__init__(
            config=config,
            submodules=submodules,
            layer_number=layer_number,
            attention_type=attention_type,
            attn_mask_type=attn_mask_type,
            cp_comm_type=cp_comm_type,
            pg_collection=pg_collection,
            pp_layer_offset=pp_layer_offset,
            is_mtp_layer=is_mtp_layer,
            name=name,
        )
        self.config: MLATransformerConfig

        assert (
            get_pg_size(self.pg_collection.tp) == 1
        ), "DSv4 Hybrid Attention only supports TP size 1."

        assert (
            not self.checkpoint_core_attention
        ), "Checkpoint core attention is not supported in DSv4 Hybrid Attention."
        assert (
            not self.offload_qkv_linear
        ), "Offload qkv linear is not supported in DSv4 Hybrid Attention."

        self.query_projection_size = self.config.v_head_dim * self.config.num_attention_heads

        self.q_head_dim = self.config.v_head_dim

        self.key_hidden_size = self.q_head_dim
        self.val_hidden_size = self.config.v_head_dim

        self.recompute_up_proj = (
            self.config.recompute_granularity == 'selective'
            and "mla_up_proj" in self.config.recompute_modules
        )
        self.qkv_up_checkpoint = None

        self.softmax_scale = None

        ratio_idx = self.config.num_layers + layer_number - 1 if is_mtp_layer else layer_number - 1
        if compress_ratio is None:
            # HybridModel carries the C/H/W choice on each layer config. Keep the
            # global ratio list as a fallback for the legacy D-symbol and direct
            # DSv4 attention construction paths.
            compress_ratio = getattr(self.config, "compress_ratio", None)
        if compress_ratio is None:
            if ratio_idx >= len(self.config.csa_compress_ratios):
                layer_kind = "MTP" if is_mtp_layer else "decoder"
                raise ValueError(
                    "csa_compress_ratios does not contain an entry for "
                    f"{layer_kind} layer {layer_number}: index {ratio_idx} requires at least "
                    f"{ratio_idx + 1} entries, got {len(self.config.csa_compress_ratios)}."
                )
            compress_ratio = self.config.csa_compress_ratios[ratio_idx]
        use_compressed_yarn = compress_ratio > (0 if config.dsv4_version == "v4.1" else 1)
        rope_base = (
            self.config.csa_compress_rotary_base if use_compressed_yarn else self.config.rotary_base
        )
        self._dsv4_compress_ratio = compress_ratio
        self._dsv4_rope_base = rope_base
        self._dsv4_uses_yarn_rope = use_compressed_yarn
        if not use_compressed_yarn:
            self.rotary_pos_emb = RotaryEmbedding(
                self.config.qk_pos_emb_head_dim,
                rotary_percent=self.config.rotary_percent,
                rotary_base=rope_base,
                cp_group=self.pg_collection.cp,
            )
        else:
            self.rotary_pos_emb = YarnRotaryEmbedding(
                self.config.qk_pos_emb_head_dim,
                rotary_base=rope_base,
                scaling_factor=self.config.rotary_scaling_factor,
                original_max_position_embeddings=self.config.original_max_position_embeddings,
                beta_fast=self.config.beta_fast,
                beta_slow=self.config.beta_slow,
                mscale=self.config.mscale,
                mscale_all_dim=self.config.mscale_all_dim,
                cp_group=self.pg_collection.cp,
            )

        self.core_attention = not_none(submodules.core_attention)(
            config=self.config,
            layer_number=self.layer_number,
            attn_mask_type=self.attn_mask_type,
            attention_type=self.attention_type,
            softmax_scale=self.softmax_scale,
            k_channels=self.q_head_dim,
            v_channels=self.config.v_head_dim,
            cp_comm_type=cp_comm_type,
            pg_collection=self.pg_collection,
            rotary_pos_emb=self.rotary_pos_emb,
            compress_ratio=compress_ratio,
            is_mtp_layer=is_mtp_layer,
            name=(name + ".core_attention") if name is not None else None,
        )

        # Output.
        self.output_projection_local_groups = self.config.output_projection_groups
        assert (
            self.query_projection_size % self.config.output_projection_groups == 0
        ), "num_attention_heads * v_head_dim must be divisible by output_projection_groups"
        group_proj_in_size = self.query_projection_size // self.config.output_projection_groups
        group_proj_out_size = (
            self.config.output_projection_groups * self.config.output_projection_lora_rank
        )

        group_proj_device = (
            'cpu' if self.config.use_cpu_initialization else torch.cuda.current_device()
        )
        self._uses_batched_linear = submodules.linear_o_group_proj is not None
        # BatchedLinear supports MXFP8 and high precision. Other recipes retain
        # the legacy grouped projection's high-precision weights and computation.
        self._group_projection_high_precision = bool(
            self.config.fp4 or (self.config.fp8 and self.config.fp8_recipe != 'mxfp8')
        )
        if self._uses_batched_linear:
            init_context = (
                fp8_model_init(enabled=False)
                if self._group_projection_high_precision
                else nullcontext()
            )
            with init_context:
                self.linear_o_group_proj = build_module(
                    submodules.linear_o_group_proj,
                    self.output_projection_local_groups,
                    group_proj_in_size,
                    self.config.output_projection_lora_rank,
                    input_batch_dim=-2,
                    device=group_proj_device,
                    dtype=self.config.params_dtype,
                    bias=False,
                    accumulate_into_main_grad=self.config.gradient_accumulation_fusion,
                    save_original_input=True,
                    init_method=partial(
                        _initialize_grouped_output_projection,
                        init_method=self.config.init_method,
                        perform_initialization=self.config.perform_initialization,
                    ),
                    name=(name + ".linear_o_group_proj") if name is not None else None,
                )
            if self.linear_o_group_proj.weight.shape != (group_proj_out_size, group_proj_in_size):
                raise ValueError(
                    'DSv4 grouped projection must preserve the flattened 2D weight layout.'
                )
            self._register_state_dict_hook(self._linear_o_group_proj_state_dict_hook)
        else:
            # Older TE versions and specs without BatchedLinear retain the existing path.
            weight = torch.empty(
                group_proj_out_size,
                group_proj_in_size,
                device=group_proj_device,
                dtype=self.config.params_dtype,
            )
            if self.config.perform_initialization:
                self.config.init_method(weight)
            self.linear_o_group_proj = torch.nn.Parameter(weight)

        linear_proj_in_size = (
            self.config.output_projection_groups * self.config.output_projection_lora_rank
        )

        self.linear_proj = build_module(
            submodules.linear_proj,
            linear_proj_in_size,
            self.config.hidden_size,
            config=self.config,
            init_method=self.config.output_layer_init_method,
            bias=self.config.add_bias_linear,
            input_is_parallel=True,
            skip_bias_add=True,
            is_expert=False,
            tp_comm_buffer_name='proj',
            tp_group=self.pg_collection.tp,
            pg_collection=self.pg_collection,
        )

        if (
            HAVE_TE
            and isinstance(self.linear_proj, TELinear)
            and (
                (
                    self.config.fp8
                    and self.config.fp8_recipe != 'delayed'
                    and is_te_min_version("2.6.0dev0")
                )
                or (self.config.fp4 and is_te_min_version("2.7.0.dev0"))
            )
        ):
            # For fp8/fp4 training, the output of the fused core_attn is saved by itself, and
            # linear_proj also saves the quantized tensor of this output. Here we set the
            # linear_proj to save the original input tensors to avoid the extra memory usage of
            # the quantized tensor.
            set_save_original_input(self.linear_proj)

    def norm_input_into_halo_buffer(self, norm, hidden_states: torch.Tensor):
        """Run the layer's input norm into the KV projection's input buffer, or return None.

        TransformerLayer._run_input_layernorm calls this before running ``norm`` itself. With
        MCORE_DSV4_CP_HALO_KV_BUFFER, context parallelism and a TE RMSNorm, it normalizes
        ``hidden_states`` into rows D_window.. of a new buffer whose first D_window rows the halo
        exchange receives into (zeros on CP rank 0), and returns the normalized rows, tagged with
        those head rows for forward(). Returns None otherwise; the layer then runs ``norm`` as
        usual.
        """
        if not _CP_HALO_KV_BUFFER:
            return None
        cp_group = self.pg_collection.cp
        if cp_group is None or cp_group.size() <= 1:
            return None
        if not _norm_into_halo_buffer_supported(norm, hidden_states):
            return None
        rows = _cp_halo_rows(self._dsv4_compress_ratio, self.config.csa_window_size)
        if hidden_states.shape[0] < rows:
            return None
        # The norm module's __call__ does not run on this path, and with it neither does DDP's
        # forward pre-hook, which publishes the weight under --overlap-param-gather (the first
        # layer's norm would read last step's weight on the ranks that do not own its shard).
        ensure_params_ready([norm.weight])
        needs_grad = torch.is_grad_enabled() and (
            hidden_states.requires_grad or norm.weight.requires_grad
        )
        margins = norm._sm_margins
        output, head = _RMSNormIntoHaloBuffer.apply(
            hidden_states,
            norm.weight,
            rows,
            cp_group.rank() == 0,
            norm.eps,
            norm.zero_centered_gamma,
            margins["forward" if needs_grad else "inference"],
            margins["backward"],
        )
        output._dsv4_cp_halo_head = head
        return output

    @property
    def _linear_o_group_proj_weight(self) -> torch.nn.Parameter:
        """Return the grouped output-projection weight from either implementation."""
        if self._uses_batched_linear:
            return self.linear_o_group_proj.weight
        return self.linear_o_group_proj

    def _linear_o_group_proj_state_dict_hook(
        self, module, state_dict, prefix, local_metadata
    ) -> None:
        """Keep the legacy parameter name when the projection is a submodule."""
        assert module is self
        checkpoint_key = f"{prefix}linear_o_group_proj"
        state_dict[checkpoint_key] = state_dict.pop(f"{checkpoint_key}.weight")
        state_dict.pop(f"{checkpoint_key}._extra_state", None)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        """Load the native grouped projection into the equivalent TE parameter."""
        if self._uses_batched_linear:
            checkpoint_key = f"{prefix}linear_o_group_proj"
            if checkpoint_key in state_dict:
                state_dict[f"{checkpoint_key}.weight"] = state_dict.pop(checkpoint_key)
            state_dict.setdefault(f"{checkpoint_key}._extra_state", None)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def sharded_state_dict(
        self, prefix: str = "", sharded_offsets: tuple = (), metadata: Optional[dict] = None
    ) -> ShardedStateDict:
        """Keep the native distributed-checkpoint key and 2D weight layout."""
        state = super().sharded_state_dict(prefix, sharded_offsets, metadata)
        if self._uses_batched_linear:
            checkpoint_key = f"{prefix}linear_o_group_proj"
            weight = state.pop(f"{checkpoint_key}.weight")
            assert isinstance(weight, ShardedTensor)
            weight.key = checkpoint_key
            state[checkpoint_key] = weight
            state.pop(f"{checkpoint_key}._extra_state", None)
        return state

    def _apply_linear_o_group_proj(self, input_: torch.Tensor) -> torch.Tensor:
        """Apply TE BatchedLinear when available, otherwise the legacy grouped projection.

        The legacy projection runs as copy-free strided-batched GEMMs (MCORE_DSV4_GROUP_PROJ_BMM)
        for nonempty contiguous CUDA inputs with the weight's dtype, else as torch.einsum.
        """
        if self._uses_batched_linear:
            input_ = input_.contiguous()
            if self._group_projection_high_precision:
                with fp8_autocast(enabled=False):
                    return self.linear_o_group_proj(input_)
            return self.linear_o_group_proj(input_)
        weight = self._linear_o_group_proj_weight
        if (
            _GROUP_PROJ_BMM
            and input_.is_cuda
            and input_.numel() > 0
            and input_.is_contiguous()
            and weight.is_contiguous()
            and input_.dtype == weight.dtype
            and input_.size(-2) == self.output_projection_local_groups
        ):
            return _GroupedProjectionBMM.apply(input_, weight)
        weight = weight.reshape(
            self.output_projection_local_groups, self.config.output_projection_lora_rank, -1
        )
        return torch.einsum("...gd,grd->...gr", input_, weight)

    @component("attention")
    @layer_scope
    def forward(
        self,
        hidden_states,
        attention_mask,
        key_value_states=None,
        inference_context=None,
        rotary_pos_emb=None,
        rotary_pos_cos=None,
        rotary_pos_sin=None,
        rotary_pos_cos_sin=None,
        attention_bias=None,
        packed_seq_params=None,
        position_ids=None,
        sequence_len_offset=None,
        *,
        inference_params=None,
        csa2_state=None,
    ):
        """Forward pass for DeepSeek-v4 Hybrid Attention"""
        assert (
            rotary_pos_emb is None
        ), "Rotary position embeddings should not be passed into DSv4HybridAttention."
        assert (
            attention_bias is None
        ), "Attention bias should not be passed into DSv4HybridAttention."
        assert (
            rotary_pos_cos is None and rotary_pos_sin is None
        ), "DSv4HybridAttention does not support Flash Decoding"
        assert (
            not rotary_pos_cos_sin
        ), "Flash-infer rope has not been tested with DSv4HybridAttention."
        assert (
            inference_context is None and inference_params is None
        ), "Inference is not supported for DSv4HybridAttention."

        cp_group = self.pg_collection.cp
        cp_size = cp_group.size()
        packed_seq = packed_seq_params is not None
        if packed_seq:
            cp_utils.validate_packed_inputs(packed_seq_params, self.config, cp_group)
            if hidden_states.shape[1] != 1:
                raise ValueError("Packed DSv4 hidden states require a singleton batch dimension.")
        elif cp_size > 1:
            raise ValueError("DSv4 context parallelism requires packed THD input.")
        use_thd_cp = cp_size > 1
        # MCORE_DSV4_CP_HALO_KV_BUFFER: the rows in front of the hidden rows that the input norm
        # wrote into the KV projection's buffer (norm_input_into_halo_buffer), received into.
        halo_head = getattr(hidden_states, "_dsv4_cp_halo_head", None) if use_thd_cp else None
        if halo_head is not None and not _rows_adjacent(halo_head, hidden_states):
            halo_head = None

        boundary_hidden = None
        if use_thd_cp:
            # With MCORE_DSV4_CP_HALO_ASYNC this is a PendingCPBoundary: the QKV projection
            # joins the exchange where it first reads the rows, after the Q projections.
            boundary_hidden = cp_utils.exchange_cp_boundary_hidden(
                hidden_states,
                self._dsv4_compress_ratio,
                self.config.csa_window_size,
                self.pg_collection.cp,
                async_op=cp_utils.HALO_ASYNC,
                **({"recv": halo_head} if halo_head is not None else {}),
            )

        # =====================
        # Query, Key, and Value
        # =====================
        # Get the query, key and value tensors based on the type of attention -
        # self or cross attn.
        qkv = self.get_query_key_value_tensors(
            hidden_states,
            key_value_states,
            position_ids,
            packed_seq_params,
            inference_context=inference_context,
            boundary_hidden=boundary_hidden,
            **(
                {"csa2_state": csa2_state}
                if _CP_SHARED_ROPE_POSITIONS or csa2_early_compressor.EARLY_COMPRESSOR
                else {}
            ),
        )
        if isinstance(boundary_hidden, cp_utils.PendingCPBoundary):
            # Already joined by the KV projection; the compressor must read the same tensor.
            boundary_hidden = boundary_hidden.wait()
        if use_thd_cp:
            query, key, value, q_compressed, kv_compressed, boundary_kv = qkv
        else:
            query, key, value, q_compressed, kv_compressed = qkv
            boundary_kv = None

        # TODO: Currently, TE can only accept contiguous tensors for MLA
        query = query.contiguous()
        key = key.contiguous()
        value = value.contiguous()

        out_rope = None
        if self.config.apply_rope_fusion and self.core_attention.use_fused_kernels:
            cu_seqlens = None
            rope_seqlen = hidden_states.shape[0]
            if packed_seq:
                cu_seqlens = packed_seq_params.cu_seqlens_q_padded
                if cu_seqlens is None:
                    cu_seqlens = packed_seq_params.cu_seqlens_q
                rope_seqlen = packed_seq_params.max_seqlen_q
            cos, sin = self.rotary_pos_emb.get_cached_cos_sin(
                rope_seqlen, dtype=hidden_states.dtype, packed_seq=packed_seq, mscale=1.0
            )
            if use_thd_cp and _CP_SHARED_ROPE_POSITIONS:
                # The Q rows' positions, which the QKV projection already shared.
                positions = _cp_rope_positions(
                    csa2_state, cu_seqlens, cp_group.rank() * query.shape[0], query.shape[0]
                )
            else:
                positions = (
                    cp_utils._thd_cp_position_ids(
                        cu_seqlens, cp_group.rank() * query.shape[0], query.shape[0]
                    )
                    if use_thd_cp
                    else None
                )
            out_rope = OutputRopeParams(
                cos,
                sin,
                self.config.v_head_dim - self.config.qk_pos_emb_head_dim,
                self.config.qk_pos_emb_head_dim,
                cu_seqlens,
                0 if positions is not None else cp_group.rank(),
                1 if positions is not None else cp_size,
                positions,
                None if packed_seq else hidden_states.shape[1],
                # The rotated output's only other reader is the grouped projection in
                # _output_projection. The legacy one (strided BMM or einsum) reads its saved
                # input for the weight gradient inside its own backward node, which completes
                # before the attention backward that consumes its input gradient, and
                # backward_dw does not defer it. TE BatchedLinear and offloaded core attention
                # are not verified, so they keep the saved output intact.
                backward_may_overwrite_output=(
                    not self._uses_batched_linear and not self.offload_core_attention
                ),
            )
            if output_rope_ops.OUTPUT_ROPE_O_INPLACE and not out_rope.backward_may_overwrite_output:
                # The switch then keeps the default out-of-place reconstruction: say so once.
                _warn_output_rope_o_inplace_unused(
                    "the grouped output projection is TE BatchedLinear"
                    if self._uses_batched_linear
                    else "the core attention is offloaded"
                )

        # ==================================
        # core attention computation
        # ==================================
        # Need corresponding TE change
        core_attn_manager = off_interface(
            self.offload_core_attention and self.training, query, "core_attn"
        )
        with core_attn_manager as query:
            core_attn_out = apply_module(self.core_attention)(
                query,
                key,
                value,
                attention_mask,
                packed_seq_params=packed_seq_params,
                x=_take_wqa_routed_hidden(self, hidden_states),
                qr=q_compressed,
                boundary_hidden=boundary_hidden,
                boundary_kv=boundary_kv,
                out_rope=out_rope,
                **({"csa2_state": csa2_state} if self.config.dsv4_version == "v4.1" else {}),
            )
        forced_released_tensors = [query, key, value]
        if boundary_kv is not None:
            forced_released_tensors.append(boundary_kv)
        core_attn_out = core_attn_manager.group_offload(
            core_attn_out, forced_released_tensors=forced_released_tensors
        )

        if packed_seq_params is not None and packed_seq_params.qkv_format == 'thd':
            # reshape to same output shape as unpacked case
            # (t, np, hn) -> (t, b=1, h=np*hn)
            # t is the pack size = sum (sq_i)
            # note that batch is a dummy dimension in the packed case
            core_attn_out = core_attn_out.reshape(core_attn_out.size(0), 1, -1)

        if self.recompute_up_proj:
            assert self.qkv_up_checkpoint is not None
            self.qkv_up_checkpoint.discard_output_and_register_recompute(core_attn_out)
            self.qkv_up_checkpoint = None

        if out_rope is None:
            # inverse RoPE on last qk_pos_emb_head_dim of each head
            seq_len = core_attn_out.size(0)
            n_heads = self.num_attention_heads_per_partition
            pos_dim = self.config.qk_pos_emb_head_dim
            nope_dim = self.config.v_head_dim - pos_dim
            core_attn_out = core_attn_out.view(seq_len, core_attn_out.size(1), n_heads, -1)
            packed_seq = packed_seq_params is not None and packed_seq_params.qkv_format == 'thd'
            if packed_seq:
                cu_seqlens_kv = (
                    packed_seq_params.cu_seqlens_kv_padded
                    if packed_seq_params.cu_seqlens_kv_padded is not None
                    else packed_seq_params.cu_seqlens_kv
                )
                rope_seqlen = packed_seq_params.max_seqlen_kv
                rope_max_seqlen_kv = packed_seq_params.max_seqlen_kv
            else:
                cu_seqlens_kv = None
                rope_seqlen = seq_len
                rope_max_seqlen_kv = None
            # DSv4 reference (DS-Inf) RoPE is pure rotation (norm-preserving). Yarn's
            # concentration factor (mscale) is NOT part of the DSv4 model contract --
            # the model relies on Q/KV RMS-norm + unit-magnitude rotation. Force 1.0.
            mscale = 1.0
            rotary_pos_cos = None
            rotary_pos_sin = None
            if self.config.apply_rope_fusion:
                # ``mscale=1.0`` strips yarn's concentration factor from the
                # cached cos/sin so the fused kernel matches the unfused
                # path's forced ``mscale=1.0`` (DSv4 "pure rotation").
                rotary_pos_cos, rotary_pos_sin = self.rotary_pos_emb.get_cached_cos_sin(
                    rope_seqlen, dtype=hidden_states.dtype, packed_seq=packed_seq, mscale=mscale
                )
                rotary_pos_emb = None
                assert inference_context is None, "Inference with MLA RoPE fusion is not supported"
                assert (
                    fused_mla_rope_inplace is not None
                ), "Fused MLA RoPE apply is not imported successfully"
            elif self._dsv4_uses_yarn_rope:
                rotary_pos_emb, _ = self.rotary_pos_emb(rope_seqlen, packed_seq=packed_seq)
            else:
                rotary_pos_emb = self.rotary_pos_emb(rope_seqlen, packed_seq=packed_seq)
            if self.config.apply_rope_fusion:
                if use_thd_cp:
                    global_start = self.pg_collection.cp.rank() * core_attn_out.shape[0]
                    core_attn_out = cp_utils.apply_thd_cp_local_rope_fused(
                        core_attn_out,
                        rotary_pos_cos,
                        rotary_pos_sin,
                        nope_dim,
                        pos_dim,
                        cu_seqlens_kv,
                        global_start,
                        inverse=True,
                    )
                else:
                    if packed_seq:
                        core_attn_out = core_attn_out.squeeze(1)
                    # Fused DSA backward retains the raw attention output O. Applying
                    # inverse RoPE to its view in-place corrupts the retained O used by
                    # the softmax backward, so this call needs private storage.
                    core_attn_out = fused_mla_rope_out_of_place(
                        core_attn_out,
                        rotary_pos_cos,
                        rotary_pos_sin,
                        nope_dim,
                        pos_dim,
                        cu_seqlens_kv,
                        self.pg_collection.cp.rank(),
                        self.pg_collection.cp.size(),
                        inverse=True,
                        remove_interleaving=True,
                    )
                    if packed_seq:
                        core_attn_out = core_attn_out.unsqueeze(1)
            elif use_thd_cp:
                global_start = self.pg_collection.cp.rank() * core_attn_out.shape[0]
                core_attn_out = cp_utils.apply_thd_cp_local_rope_unfused(
                    core_attn_out,
                    rotary_pos_emb,
                    nope_dim,
                    pos_dim,
                    cu_seqlens_kv,
                    global_start,
                    self.config,
                    inverse=True,
                )
            else:
                content_part, rot_part = torch.split(
                    core_attn_out, [core_attn_out.size(-1) - pos_dim, pos_dim], dim=-1
                )
                # ``_apply_rotary_pos_emb_thd`` documents 3-D ``(total, h, d)`` input
                # and adds its own batch dim internally; drop the dummy ``b=1`` axis
                # for THD before the rope and add it back after.
                if packed_seq:
                    rot_part_in = rot_part.squeeze(1)
                else:
                    rot_part_in = rot_part
                rot_part_out = apply_rotary_pos_emb(
                    rot_part_in,
                    rotary_pos_emb,
                    self.config,
                    cu_seqlens=cu_seqlens_kv,
                    mscale=mscale,
                    cp_group=self.pg_collection.cp,
                    mla_rotary_interleaved=True,
                    inverse=True,
                    mla_output_remove_interleaving=True,
                    max_seqlen=rope_max_seqlen_kv,
                )
                if packed_seq:
                    rot_part = rot_part_out.unsqueeze(1)
                else:
                    rot_part = rot_part_out
                core_attn_out = torch.cat([content_part, rot_part], dim=-1)
            core_attn_out = core_attn_out.view(seq_len, core_attn_out.size(1), -1)
        return self._output_projection(core_attn_out)

    @component("out_proj")
    def _output_projection(self, core_attn_out):
        """Grouped low-rank output projection followed by linear_proj."""
        # Grouped output
        core_attn_out = core_attn_out.view(
            core_attn_out.size(0), core_attn_out.size(1), self.output_projection_local_groups, -1
        )
        core_attn_out = self._apply_linear_o_group_proj(core_attn_out)
        core_attn_out = core_attn_out.reshape(*core_attn_out.shape[:-2], -1)

        # =================
        # Output. [sq, b, h]
        # =================
        attn_proj_manager = off_interface(self.offload_attn_proj, core_attn_out, "attn_proj")
        with attn_proj_manager as core_attn_out:
            output, bias = self.linear_proj(core_attn_out)
        output = attn_proj_manager.group_offload(output, forced_released_tensors=[core_attn_out])

        return output, bias


class DSv4HybridSelfAttention(DSv4HybridAttention):
    """DSv4Hybrid Self-attention layer class

    Self-attention layer takes input with size [s, b, h]
    and returns output of the same size.
    """

    def __init__(
        self,
        config: MLATransformerConfig,
        submodules: DSv4HybridSelfAttentionSubmodules,
        layer_number: int,
        attn_mask_type=AttnMaskType.padding,
        cp_comm_type: Optional[str] = None,
        pg_collection: Optional[ProcessGroupCollection] = None,
        pp_layer_offset: Optional[int] = None,
        is_mtp_layer: bool = False,
        compress_ratio: Optional[int] = None,
        name: str | None = None,
    ) -> None:
        super().__init__(
            config=config,
            submodules=submodules,
            layer_number=layer_number,
            attn_mask_type=attn_mask_type,
            attention_type="self",
            cp_comm_type=cp_comm_type,
            pg_collection=pg_collection,
            pp_layer_offset=pp_layer_offset,
            is_mtp_layer=is_mtp_layer,
            compress_ratio=compress_ratio,
            name=name,
        )

        q_down_proj_kwargs = {}
        # The backend supplies a duplicated linear projection. Only TE requires
        # an explicit parallel-mode selector; other builders own that contract.
        q_down_proj_module = get_module(submodules.linear_q_down_proj)
        if (
            TELinear is not None
            and isinstance(q_down_proj_module, type)
            and issubclass(q_down_proj_module, TELinear)
        ):
            q_down_proj_kwargs['parallel_mode'] = 'duplicated'

        self.linear_q_down_proj = build_module(
            submodules.linear_q_down_proj,
            self.config.hidden_size,
            self.config.q_lora_rank,
            config=self.config,
            init_method=self.config.init_method,
            bias=False,
            skip_bias_add=False,
            is_expert=False,
            tp_comm_buffer_name='q_down_proj',
            skip_weight_param_allocation=False,
            tp_group=None,
            name=(name + ".linear_q_down_proj") if name is not None else None,
            **q_down_proj_kwargs,
        )

        self.linear_q_up_proj = build_module(
            submodules.linear_q_up_proj,
            self.config.q_lora_rank,
            self.config.num_attention_heads * self.q_head_dim,
            config=self.config,
            init_method=self.config.init_method,
            gather_output=False,
            bias=False,
            skip_bias_add=False,
            is_expert=False,
            tp_comm_buffer_name='q_up_proj',
            tp_group=pg_collection.tp,
            pg_collection=self.pg_collection,
            name=(name + ".linear_q_up_proj") if name is not None else None,
        )
        if _WQB_WGRAD_OVERLAP:
            te_wgrad_overlap.enable(self.linear_q_up_proj)
        if _WQA_DGRAD_ACCUMULATE:
            self._enable_wqa_dgrad_accumulate()

        self.linear_kv_proj = build_module(
            submodules.linear_kv_proj,
            self.config.hidden_size,
            self.config.v_head_dim,
            config=self.config,
            init_method=self.config.init_method,
            gather_output=False,
            bias=False,
            skip_bias_add=False,
            is_expert=False,
            tp_comm_buffer_name='kv_up_proj',
            tp_group=pg_collection.tp,
            pg_collection=self.pg_collection,
            name=(name + ".linear_kv_proj") if name is not None else None,
        )
        if self.config.dsv4_version == "v4.1":
            # Each query head includes both its content and RoPE rows. The shared
            # KV projection is a single head, so head-wise Muon keeps it intact.
            self.linear_q_up_proj.weight.qkv_layout = QKVLayout.from_mla_head_components(
                self.config.num_attention_heads, (self.q_head_dim,)
            )
            self.linear_kv_proj.weight.qkv_layout = QKVLayout.from_mla_head_components(
                1, (self.config.v_head_dim,)
            )
        self.kv_layernorm = submodules.kv_layernorm(
            hidden_size=self.config.v_head_dim,
            config=self.config,
            eps=self.config.attention_latent_norm_epsilon,
        )
        self.q_layernorm = submodules.q_layernorm(
            hidden_size=self.config.q_lora_rank,
            config=self.config,
            eps=self.config.attention_latent_norm_epsilon,
        )
        if _SHARED_INPUT_QUANT:
            self._share_input_quantization()

    @component("qkv_proj")
    def get_query_key_value_tensors(
        self,
        hidden_states,
        key_value_states=None,
        position_ids=None,
        packed_seq_params=None,
        inference_context=None,
        *,
        inference_params=None,
        boundary_hidden=None,
        csa2_state=None,
    ):
        """
        Derives `query`, `key` and `value` tensors from `hidden_states`.

        ``csa2_state`` (MCORE_DSV4_CP_SHARED_ROPE_POSITIONS) is the forward's CSA2State, which
        keeps the CP RoPE positions for the later layers of the forward.

        Returns:
            Tuple of ``(query, key, value, q_compressed, kv_compressed)``. The THD CP
            path appends ``boundary_kv`` carrying the projected left-boundary rows.
        """
        # s = sequence length, b = batch size, h = hidden size, n = num attention heads
        # Attention heads [s, b, n*h]
        assert (
            hidden_states.ndim == 3
        ), f"hidden_states should be 3D, [s, b, n*h], got {hidden_states.ndim}D"

        assert (
            inference_context is None and inference_params is None
        ), "Inference is not supported for DSv4HybridSelfAttention."

        # =========================================
        # Prepare RoPE and seqlen related params
        # =========================================
        rotary_seq_len = self.rotary_pos_emb.get_rotary_seq_len(
            inference_context, None, hidden_states, self.config, packed_seq_params
        )

        # rotary_pos_emb:[s, b, 1, 64]
        # DSv4 reference (DS-Inf) RoPE is pure rotation (norm-preserving). Yarn's
        # concentration factor (mscale) is NOT part of the DSv4 model contract --
        # the model relies on Q/KV RMS-norm + unit-magnitude rotation. Force 1.0.
        mscale = 1.0
        rotary_pos_cos = None
        rotary_pos_sin = None
        packed_seq = packed_seq_params is not None and packed_seq_params.qkv_format == 'thd'
        if self.config.apply_rope_fusion:
            # ``mscale=1.0`` strips yarn's concentration factor from the
            # cached cos/sin so the fused kernel matches the unfused
            # path's forced ``mscale=1.0`` (DSv4 "pure rotation").
            rotary_pos_cos, rotary_pos_sin = self.rotary_pos_emb.get_cached_cos_sin(
                rotary_seq_len, dtype=hidden_states.dtype, packed_seq=packed_seq, mscale=mscale
            )
            rotary_pos_emb = None
            assert inference_context is None, "Inference with MLA RoPE fusion is not supported"
            assert (
                fused_mla_rope_inplace is not None
            ), "Fused MLA RoPE apply is not imported successfully"
        elif self._dsv4_uses_yarn_rope:
            rotary_pos_emb, _ = self.rotary_pos_emb(rotary_seq_len, packed_seq=packed_seq)
        else:
            rotary_pos_emb = self.rotary_pos_emb(rotary_seq_len, packed_seq=packed_seq)

        if packed_seq_params is not None and packed_seq_params.qkv_format == 'thd':
            if packed_seq_params.cu_seqlens_q_padded is not None:
                cu_seqlens_q = packed_seq_params.cu_seqlens_q_padded
            else:
                cu_seqlens_q = packed_seq_params.cu_seqlens_q
            if packed_seq_params.cu_seqlens_kv_padded is not None:
                cu_seqlens_kv = packed_seq_params.cu_seqlens_kv_padded
            else:
                cu_seqlens_kv = packed_seq_params.cu_seqlens_kv
            rope_max_seqlen_q = packed_seq_params.max_seqlen_q
            rope_max_seqlen_kv = packed_seq_params.max_seqlen_kv
        else:
            cu_seqlens_q = cu_seqlens_kv = None
            rope_max_seqlen_q = rope_max_seqlen_kv = None

        # =========================================
        # QKV down projection and layernorm
        # =========================================
        # q_compressed: [s, b, q_lora_rank]
        # MCORE_DSV4_SHARED_INPUT_QUANT: wkv's forward below reuses this call's MXFP8
        # quantization of hidden_states (matched by data pointer and size), so nothing may write
        # hidden_states in place between the two projections.
        q_compressed, _ = self.linear_q_down_proj(hidden_states)
        # MCORE_DSV4_WQA_DGRAD_ACCUMULATE: the other readers read hidden_states through a node
        # that hands their gradient sum to wq_a's dgrad GEMM, which accumulates into it.
        hidden_states, q_compressed = self._route_wqa_input_gradient(hidden_states, q_compressed)

        # Despite their legacy names, these are hidden-state inputs to linear_kv_proj;
        # DSv4's actual compressed KV is produced later by the CSA compressor.
        kv_compressed = hidden_states
        k_pos_emb = None
        boundary_kv_compressed = boundary_hidden
        # MCORE_DSV4_CP_HALO_ASYNC: the boundary exchange is still in flight. join_boundary
        # waits for it and squeezes the rows as below, at its first reader.
        boundary_pending = isinstance(boundary_hidden, cp_utils.PendingCPBoundary)

        if packed_seq_params is not None:
            # If sequence packing, TE expect [t, h, d] shaped qkv input.
            # In Megatron-Core, the qkv shape is [t, 1, h, d].
            # So we need to reshape qkv from [t, 1, h, d] to [t, h, d].
            q_compressed = q_compressed.squeeze(1)
            kv_compressed = kv_compressed.squeeze(1)
            if boundary_kv_compressed is not None and not boundary_pending:
                boundary_kv_compressed = boundary_kv_compressed.squeeze(1)

        def join_boundary(pending):
            """Join the boundary exchange; shape the rows like the tensor branch above."""
            boundary = pending.wait()
            return boundary.squeeze(1) if packed_seq_params is not None else boundary

        # =========================================
        # Apply norm
        # =========================================

        if self.config.q_lora_rank is not None:
            # q_compressed: [num_tokens, q_lora_rank]
            q_compressed = apply_module(self.q_layernorm)(q_compressed)

        if csa2_early_compressor.EARLY_COMPRESSOR and not self.recompute_up_proj:
            # MCORE_CSA2_EARLY_COMPRESSOR: a CSA2 KV source runs its compressor and launches its
            # shared-K gathers here, so that the backward of wq_b, wkv and their norms and RoPE
            # (created after it) runs while the gathers' reduce-scatters are in flight.
            csa2_early_compressor.run(
                self.core_attention,
                hidden_states,
                q_compressed,
                boundary_hidden,
                packed_seq_params,
                csa2_state,
            )

        # =========================================
        # QKV up projection and RoPE apply
        # =========================================

        def qkv_up_proj_and_rope_apply(
            q_compressed,
            kv_compressed,
            k_pos_emb,
            rotary_pos_emb,
            cp_group,
            boundary_kv_compressed=None,
        ):
            """
            Apply the up projection and RoPE to the query and key.
            When sequence packing enabled, the input tensors adopt a packed shape of [t, ...];
            otherwise, they maintain the unpacked shape [s, b, ...]. In subsequent code comments,
            we uniformly use [num_tokens, ...] to denote [s, b, ...] or [t, ...] for two cases.
            """
            # q_compressed: [num_tokens, q_lora_rank]
            # q: [num_tokens, n * (qk_head_dim + qk_pos_emb_head_dim)]
            q, _ = self.linear_q_up_proj(q_compressed)

            # q: [num_tokens, n, q_head_dim]
            q = q.view(*q.size()[:-1], self.num_attention_heads_per_partition, self.q_head_dim)
            if self.config.dsv4_version != "v4.1":
                q = _q_rms_norm(q, self.config.layernorm_epsilon)

            boundary_rows = 0
            if boundary_kv_compressed is not None:
                if isinstance(boundary_kv_compressed, cp_utils.PendingCPBoundary):
                    # The Q projections above overlapped the exchange.
                    boundary_kv_compressed = join_boundary(boundary_kv_compressed)
                boundary_rows = boundary_kv_compressed.shape[0]
                if _CP_HALO_KV_BUFFER and _rows_adjacent(boundary_kv_compressed, kv_compressed):
                    # The input norm wrote the hidden rows right behind the received rows
                    # (norm_input_into_halo_buffer): read them in place.
                    kv_projection_input = _JoinAdjacentRows.apply(
                        boundary_kv_compressed, kv_compressed
                    )
                else:
                    kv_projection_input = torch.cat([boundary_kv_compressed, kv_compressed], dim=0)
            else:
                kv_projection_input = kv_compressed

            kv, _ = self.linear_kv_proj(kv_projection_input)
            kv = apply_module(self.kv_layernorm)(kv)
            boundary_kv = None

            # [num_tokens, qk_pos_emb_head_dim] -> [num_tokens, 1, qk_pos_emb_head_dim]
            if k_pos_emb is not None:
                k_pos_emb = torch.unsqueeze(k_pos_emb, -2)

            cp_size = cp_group.size()
            if self.config.apply_rope_fusion:
                if cp_size > 1 and packed_seq:
                    cp_rank = cp_group.rank()
                    # Rank r owns global rows [r * local_rows, (r + 1) * local_rows).
                    global_start = cp_rank * q.shape[0]
                    q_positions = kv_positions = None
                    if _CP_SHARED_ROPE_POSITIONS:
                        # The KV rows are the halo rows, then the Q rows.
                        kv_positions = _cp_rope_positions(
                            csa2_state, cu_seqlens_q, global_start - boundary_rows, kv.shape[0]
                        )
                        q_positions = kv_positions[boundary_rows:]
                    query = cp_utils.apply_thd_cp_local_rope_fused(
                        q,
                        rotary_pos_cos,
                        rotary_pos_sin,
                        self.config.qk_head_dim,
                        self.config.qk_pos_emb_head_dim,
                        cu_seqlens_q,
                        global_start,
                        position_ids=q_positions,
                    )
                    kv = kv.unsqueeze(-2)
                    kv = cp_utils.apply_thd_cp_local_rope_fused(
                        kv,
                        rotary_pos_cos,
                        rotary_pos_sin,
                        self.config.qk_head_dim,
                        self.config.qk_pos_emb_head_dim,
                        cu_seqlens_q,
                        global_start - boundary_rows,
                        position_ids=kv_positions,
                    )
                    if boundary_kv_compressed is not None:
                        boundary_kv = kv[:boundary_rows]
                        kv = kv[boundary_rows:]
                else:
                    cp_rank = cp_group.rank()
                    query = fused_mla_rope_inplace(
                        q,
                        rotary_pos_cos,
                        rotary_pos_sin,
                        self.config.qk_head_dim,
                        self.config.qk_pos_emb_head_dim,
                        cu_seqlens_q,
                        cp_rank,
                        cp_size,
                        remove_interleaving=True,
                    )
                    kv = kv.unsqueeze(-2)
                    kv = fused_mla_rope_inplace(
                        kv,
                        rotary_pos_cos,
                        rotary_pos_sin,
                        self.config.qk_head_dim,
                        self.config.qk_pos_emb_head_dim,
                        cu_seqlens_q,
                        cp_rank,
                        cp_size,
                        remove_interleaving=True,
                    )
                key = kv
                value = kv
            else:
                if packed_seq and cp_size > 1:
                    global_start = cp_group.rank() * q.shape[0]
                    query = cp_utils.apply_thd_cp_local_rope_unfused(
                        q,
                        rotary_pos_emb,
                        self.config.qk_head_dim,
                        self.config.qk_pos_emb_head_dim,
                        cu_seqlens_q,
                        global_start,
                        self.config,
                    )
                    kv = cp_utils.apply_thd_cp_local_rope_unfused(
                        kv.unsqueeze(-2),
                        rotary_pos_emb,
                        self.config.qk_head_dim,
                        self.config.qk_pos_emb_head_dim,
                        cu_seqlens_kv,
                        global_start - boundary_rows,
                        self.config,
                    )
                    if boundary_kv_compressed is not None:
                        boundary_kv = kv[:boundary_rows]
                        kv = kv[boundary_rows:]
                    key = value = kv
                else:
                    q_len = q.size()[0]
                    # Shorten rotary_pos_emb to the sequence length when inference_params
                    # is not provided so direct forward accepts any sequence length.
                    rotary_pos_emb = rotary_pos_emb[0:q_len]

                    # q_no_pe: [num_tokens, n, qk_head_dim]
                    # q_pos_emb: [num_tokens, n, qk_pos_emb_head_dim]
                    q_no_pe, q_pos_emb = torch.split(
                        q, [self.config.qk_head_dim, self.config.qk_pos_emb_head_dim], dim=-1
                    )

                    # RoPE and query (shared for wkv and latent)
                    # q_pos_emb: [num_tokens, n, qk_pos_emb_head_dim]
                    q_pos_emb = apply_rotary_pos_emb(
                        q_pos_emb,
                        rotary_pos_emb,
                        config=self.config,
                        cu_seqlens=cu_seqlens_q,
                        mscale=mscale,
                        cp_group=cp_group,
                        mla_rotary_interleaved=True,
                        mla_output_remove_interleaving=True,
                        max_seqlen=rope_max_seqlen_q,
                    )
                    # query: [num_tokens, n, (qk_head_dim + v_head_dim)]
                    query = torch.cat([q_no_pe, q_pos_emb], dim=-1)

                    pos_dim = self.config.qk_pos_emb_head_dim
                    kv_no_pe, k_pos_emb = torch.split(kv, [kv.size(-1) - pos_dim, pos_dim], dim=-1)

                    # k_pos_emb:[num_tokens, 1, qk_pos_emb_head_dim]
                    k_pos_emb = apply_rotary_pos_emb(
                        k_pos_emb,
                        rotary_pos_emb,
                        config=self.config,
                        cu_seqlens=cu_seqlens_kv,
                        mscale=mscale,
                        cp_group=cp_group,
                        mla_rotary_interleaved=True,
                        mla_output_remove_interleaving=True,
                        max_seqlen=rope_max_seqlen_kv,
                    )

                    # Single head: key = value = [num_tokens, 1, v_head_dim]
                    kv = torch.cat([kv_no_pe, k_pos_emb], dim=-1).unsqueeze(-2)
                    key = value = kv

            query = query.contiguous()
            key = key.contiguous()
            value = value.contiguous()
            if boundary_kv is not None:
                boundary_kv = boundary_kv.contiguous()

            if boundary_kv is None:
                return query, key, value
            return query, key, value, boundary_kv

        if self.recompute_up_proj:
            if boundary_pending:
                # The checkpoint saves tensor arguments: join before it. q_down_proj and
                # q_layernorm still overlap the exchange.
                boundary_kv_compressed = join_boundary(boundary_kv_compressed)
            quantization = self.config.fp8 or self.config.fp4
            self.qkv_up_checkpoint = tensor_parallel.CheckpointWithoutOutput(fp8=quantization)
            if boundary_kv_compressed is None:
                query, key, value = self.qkv_up_checkpoint.checkpoint(
                    qkv_up_proj_and_rope_apply,
                    q_compressed,
                    kv_compressed,
                    k_pos_emb,
                    rotary_pos_emb,
                    self.pg_collection.cp,
                )
                boundary_kv = None
            else:
                query, key, value, boundary_kv = self.qkv_up_checkpoint.checkpoint(
                    qkv_up_proj_and_rope_apply,
                    q_compressed,
                    kv_compressed,
                    k_pos_emb,
                    rotary_pos_emb,
                    self.pg_collection.cp,
                    boundary_kv_compressed,
                )
        else:
            if boundary_kv_compressed is None:
                query, key, value = qkv_up_proj_and_rope_apply(
                    q_compressed, kv_compressed, k_pos_emb, rotary_pos_emb, self.pg_collection.cp
                )
                boundary_kv = None
            else:
                query, key, value, boundary_kv = qkv_up_proj_and_rope_apply(
                    q_compressed,
                    kv_compressed,
                    k_pos_emb,
                    rotary_pos_emb,
                    self.pg_collection.cp,
                    boundary_kv_compressed,
                )

        result = (query, key, value, q_compressed, kv_compressed)
        if boundary_kv is not None:
            return result + (boundary_kv,)
        return result

    def _enable_wqa_dgrad_accumulate(self) -> None:
        """MCORE_DSV4_WQA_DGRAD_ACCUMULATE: opt wq_a in (at construction, outside any CUDA-graph
        capture: installs te_dgrad_accumulate's wrapper of TE's general_gemm)."""
        from megatron.core.extensions import te_dgrad_accumulate

        te_dgrad_accumulate.enable(self.linear_q_down_proj)

    def _route_wqa_input_gradient(self, hidden_states, q_compressed):
        """MCORE_DSV4_WQA_DGRAD_ACCUMULATE: route ``hidden_states``' other readers' gradient sum
        into wq_a's dgrad GEMM. Returns ``(hidden states for the other readers, wq_a's output)``,
        both unchanged when the switch is off or the route does not apply (no gradients, wq_a
        not an opted-in TE Linear). forward() hands the same routed hidden states to the core
        attention (_take_wqa_routed_hidden)."""
        if not _WQA_DGRAD_ACCUMULATE:
            return hidden_states, q_compressed
        self._wqa_routed_hidden = None
        from megatron.core.extensions import te_dgrad_accumulate

        routed, q_compressed = te_dgrad_accumulate.route_input_gradient(hidden_states, q_compressed)
        if routed is not hidden_states:
            self._wqa_routed_hidden = (hidden_states, routed)
        return routed, q_compressed

    def _share_input_quantization(self) -> None:
        """MCORE_DSV4_SHARED_INPUT_QUANT: wq_a's MXFP8 quantization of h also serves wkv, whose
        input is h behind ``_shared_input_head_rows`` rows (te_shared_input_quantization)."""
        if not (
            HAVE_TE
            and isinstance(self.linear_q_down_proj, TELinear)
            and isinstance(self.linear_kv_proj, TELinear)
        ):
            return
        from megatron.core.extensions import te_shared_input_quantization

        te_shared_input_quantization.enable(
            self.linear_q_down_proj, self.linear_kv_proj, self._shared_input_head_rows
        )

    def _shared_input_head_rows(self, hidden_states: torch.Tensor) -> Optional[int]:
        """The rows in front of h (wq_a's input) in wkv's next input: 0 without context
        parallelism (wkv reads h), the halo rows when the input norm wrote h behind them in the
        KV projection's buffer (MCORE_DSV4_CP_HALO_KV_BUFFER); None (separate quantizations)
        otherwise (logged once), under mla_up_proj recompute and with the switch off."""
        if not _SHARED_INPUT_QUANT or self.recompute_up_proj:
            return None
        cp_group = self.pg_collection.cp
        if cp_group is None or cp_group.size() == 1:
            return 0
        rows = _cp_halo_rows(self._dsv4_compress_ratio, self.config.csa_window_size)
        if hidden_states.storage_offset() != rows * hidden_states.shape[-1]:
            _warn_shared_input_quant_unused()
            return None  # torch.cat builds wkv's input from a copy of h
        return rows

    def backward_dw(self) -> NoReturn:
        """Execute weight gradient computation"""
        self._backward_kv_proj()
        self._backward_q_proj()
        self.core_attention.backward_dw()
        self._backward_output_proj()

    def _backward_kv_proj(self):
        """Computes weight gradients of KV projection layers"""
        self.linear_kv_proj.backward_dw()

    def _backward_q_proj(self):
        """Computes weight gradients of Q projection layers"""
        self.linear_q_down_proj.backward_dw()
        self.linear_q_up_proj.backward_dw()

    def _backward_output_proj(self):
        """Computes weight gradients of output projection layer"""
        self.linear_proj.backward_dw()

    def set_for_recompute_input_layernorm(self):
        """Set the attention layer for recompute input_layernorm. Only needed for fp8/fp4."""
        set_save_original_input(self.linear_q_down_proj)
        set_save_original_input(self.linear_kv_proj)
