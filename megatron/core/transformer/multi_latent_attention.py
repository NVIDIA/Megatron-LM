# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
from __future__ import annotations

import functools
import logging
import math
import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, NoReturn, Optional, Union

import torch
import torch.nn.functional as F

try:
    from einops import rearrange

    HAVE_EINOPS = True
except ImportError:
    HAVE_EINOPS = False


from megatron.core import tensor_parallel
from megatron.core.dist_checkpointing.mapping import ShardedObject
from megatron.core.extensions.transformer_engine import HAVE_TE
from megatron.core.fusions.fused_row_copy import contiguous_rows
from megatron.core.jit import jit_fuser
from megatron.core.models.common.embeddings import (
    RotaryEmbedding,
    YarnRotaryEmbedding,
    _yarn_get_mscale,
    apply_rotary_pos_emb,
    should_use_fused_mla_rope,
)
from megatron.core.ops.norm.torch_norm import LayerNormBuilder
from megatron.core.packed_seq_params import resolve_cp_group
from megatron.core.pipeline_parallel.fine_grained_activation_offload import (
    FineGrainedActivationOffloadingInterface as off_interface,
)
from megatron.core.process_groups_config import (
    ProcessGroupCollection,
    warn_global_process_group_fallback,
)
from megatron.core.tensor_parallel.layers import ColumnParallelLinear
from megatron.core.tensor_parallel.mappings import (
    gather_from_sequence_parallel_region,
    gather_from_tensor_model_parallel_region,
    scatter_to_sequence_parallel_region,
)
from megatron.core.transformer.attention import (
    Attention,
    LinearProjBuilder,
    QKVLayout,
    resolve_absorbed_mla_decode_kernel,
)
from megatron.core.transformer.attention_output_gate import (
    apply_attention_output_gate,
    apply_elementwise_attention_output_gate_before_cast,
)
from megatron.core.transformer.enums import AttnMaskType
from megatron.core.transformer.mla_qk_norm_config import QKNormConfigResolver
from megatron.core.transformer.module import estimate_layer_flops
from megatron.core.transformer.spec_utils import ModuleSpec, build_module
from megatron.core.transformer.transformer_config import MLATransformerConfig
from megatron.core.typed_torch import apply_module, not_none
from megatron.core.utils import (
    deprecate_inference_params,
    get_pg_size,
    is_te_min_version,
    log_single_rank,
    make_tp_sharded_tensor_for_checkpoint,
)

try:
    from megatron.core.fusions.fused_mla_yarn_rope_apply import (
        _FusedMLARoPEKVSplit,
        fused_apply_mla_rope_for_kv,
        fused_apply_mla_rope_for_q,
        fused_mla_rope_kv_split_emb_grad,
    )
except:
    _FusedMLARoPEKVSplit = None
    fused_apply_mla_rope_for_kv = None
    fused_apply_mla_rope_for_q = None
    fused_mla_rope_kv_split_emb_grad = None


if HAVE_TE:
    import transformer_engine.pytorch as te

    try:
        from transformer_engine.pytorch.attention import (
            FusedMLAQUpProjFunction,
            FusedMLAQUpProjRopeQuant,
        )
        from transformer_engine.pytorch.attention.dot_product_attention.utils import (
            mxfp8_quantize_only,
            mxfp8_transpose_swizzle,
        )
    except ImportError:
        # Older TE lacks the fused MLA Q up-proj kernel and its MXFP8 quantize/swizzle
        # helpers. Stub them all together so this module still imports; the fused path is
        # gated on FusedMLAQUpProjRopeQuant being non-None.
        FusedMLAQUpProjFunction = None
        FusedMLAQUpProjRopeQuant = None
        mxfp8_quantize_only = None
        mxfp8_transpose_swizzle = None
    try:
        from transformer_engine.pytorch.attention.dot_product_attention.utils import (
            fused_mla_kv_rope_mxfp8,
        )
    except ImportError:
        # Older TE lacks the fused MLA key/value split + RoPE + MXFP8 quantize kernel.
        fused_mla_kv_rope_mxfp8 = None
    try:
        from transformer_engine.pytorch.attention.dot_product_attention.utils import (
            fused_mla_q_rope_backward_,
            fused_mla_q_rope_mxfp8,
        )
    except ImportError:
        # Older TE lacks the query RoPE + MXFP8 kernel and the kernels writing the attention
        # scale layout (fused_mla_kv_rope_mxfp8's transpose_swizzle_scales).
        fused_mla_q_rope_mxfp8 = None
        fused_mla_q_rope_backward_ = None
    try:
        from transformer_engine.pytorch.attention.dot_product_attention.utils import (
            fused_mla_kv_split_backward_mxfp8,
            fused_mla_q_rope_backward_mxfp8,
        )
    except ImportError:
        # Older TE lacks the RoPE backward kernels that write the MXFP8 up-projection gradients.
        fused_mla_kv_split_backward_mxfp8 = None
        fused_mla_q_rope_backward_mxfp8 = None
    from transformer_engine.common.recipe import Format
    from transformer_engine.pytorch.fp8 import FP8GlobalStateManager
    from transformer_engine.pytorch.quantized_tensor import QuantizedTensor
    from transformer_engine.pytorch.tensor.mxfp8_tensor import MXFP8Quantizer

    from megatron.core.extensions.transformer_engine import (
        TEColumnParallelLinear,
        TELayerNormColumnParallelLinear,
        TELinear,
        set_save_original_input,
        split_te_layernorm_column_parallel_linear,
    )
    from megatron.core.post_training.modelopt.layers import Linear
else:
    (
        te,
        TEColumnParallelLinear,
        TELayerNormColumnParallelLinear,
        TELinear,
        Linear,
        set_save_original_input,
        split_te_layernorm_column_parallel_linear,
        FusedMLAQUpProjFunction,
        FusedMLAQUpProjRopeQuant,
        mxfp8_quantize_only,
        mxfp8_transpose_swizzle,
        fused_mla_kv_rope_mxfp8,
        fused_mla_q_rope_mxfp8,
        fused_mla_q_rope_backward_,
        fused_mla_kv_split_backward_mxfp8,
        fused_mla_q_rope_backward_mxfp8,
        Format,
        FP8GlobalStateManager,
        QuantizedTensor,
        MXFP8Quantizer,
    ) = (None,) * 20

if TYPE_CHECKING:
    from megatron.core.inference.contexts import BaseInferenceContext
    from megatron.core.packed_seq_params import PackedSeqParams

logger = logging.getLogger(__name__)


@functools.lru_cache(maxsize=None)
def _warn_unabsorbed_decode(reason: str) -> None:
    """Warn, once per reason, that MLA layers decode without an absorbed kernel."""
    log_single_rank(
        logger,
        logging.WARNING,
        f"Dynamic MLA decode steps run unabsorbed: {reason}. Each decode step up-projects "
        "the layer's whole latent cache to keys and values and runs FlashAttention over them, "
        "as a mixed step does, which makes decoding much slower.",
    )


class _QuantizeKVForFusedAttn(torch.autograd.Function):
    """Bridge the autograd graph across mxfp8_quantize_only's tensor reconstruction."""

    @staticmethod
    def forward(ctx, key, value):
        """Quantize the k anv v tensors"""
        kq = MXFP8Quantizer(fp8_dtype=te.DType.kFloat8E4M3, rowwise=True, columnwise=True)
        vq = MXFP8Quantizer(fp8_dtype=te.DType.kFloat8E4M3, rowwise=True, columnwise=True)
        k_mx, v_mx = mxfp8_quantize_only([(key.contiguous(), kq), (value.contiguous(), vq)], "sbhd")
        return k_mx, v_mx

    @staticmethod
    def backward(ctx, dk, dv):
        """Attention returns bf16 tensors, so no need to quantize/unquantize in bwd"""
        return dk, dv


class _QuantizeQueryForFusedAttn(torch.autograd.Function):
    """Quantize the RoPE'd query to MXFP8 as attention would; its gradient passes through."""

    @staticmethod
    def forward(ctx, query):
        """Quantize the query"""
        quantizer = MXFP8Quantizer(fp8_dtype=te.DType.kFloat8E4M3, rowwise=True, columnwise=True)
        return mxfp8_quantize_only([(query.contiguous(), quantizer)], "sbhd")[0]

    @staticmethod
    def backward(ctx, dq):
        """Attention returns a bf16 query gradient"""
        return dq


class _FusedKVRoPEQuantForFusedAttn(torch.autograd.Function):
    """Split kv, apply RoPE to the key and quantize key and value to MXFP8 in one TE kernel.

    The outputs are those of fused_apply_mla_rope_for_kv quantized by mxfp8_quantize_only. The
    backward is that of the key/value split RoPE, given the same saved state.
    """

    @staticmethod
    def forward(
        ctx, kv, k_pos_emb, cos, sin, emb_dim, k_dim, v_dim, transpose_swizzle_scales=False
    ):
        """Split kv, apply RoPE to k_pos_emb and quantize key and value. With
        transpose_swizzle_scales, the scales are written in attention's layout (as
        mxfp8_transpose_swizzle would leave them)."""
        if transpose_swizzle_scales:
            key, value = fused_mla_kv_rope_mxfp8(
                kv, k_pos_emb, cos, sin, v_dim, transpose_swizzle_scales=True
            )
        else:
            key, value = fused_mla_kv_rope_mxfp8(kv, k_pos_emb, cos, sin, v_dim)
        ctx.save_for_backward(cos, sin)
        ctx.emb_dim, ctx.k_dim, ctx.v_dim = emb_dim, k_dim, v_dim
        ctx.cu_seqlens_kv, ctx.cp_rank, ctx.cp_size = None, 0, 1
        ctx.remove_interleaving = False
        return key, value

    @staticmethod
    def backward(ctx, dk, dv):
        """Attention returns bf16 key and value gradients"""
        d_kv, d_emb = _FusedMLARoPEKVSplit.backward(ctx, dk, dv)[:2]
        return d_kv, d_emb, None, None, None, None, None, None


class _FusedQRoPEQuantForFusedAttn(torch.autograd.Function):
    """Apply RoPE to the query and quantize it to MXFP8 in one TE kernel, with the scales in
    attention's layout.

    The output is that of _QuantizeQueryForFusedAttn(fused_apply_mla_rope_for_q(q)) after
    mxfp8_transpose_swizzle. The backward is the query RoPE backward of
    fused_apply_mla_rope_for_q (same BF16 operations), in place on the query gradient.
    """

    @staticmethod
    def forward(ctx, q, cos, sin):
        """Apply RoPE to the query and quantize it"""
        query = fused_mla_q_rope_mxfp8(q, cos, sin)
        ctx.save_for_backward(cos, sin)
        return query

    @staticmethod
    def backward(ctx, dq):
        """Attention returns a bf16 query gradient"""
        cos, sin = ctx.saved_tensors
        return fused_mla_q_rope_backward_(dq.contiguous(), cos, sin), None, None


class _FusedQUpProjRoPEQuantForFusedAttn(torch.autograd.Function):
    """_FusedQRoPEQuantForFusedAttn on the query projection output [num_tokens, n * d], whose
    gradient is returned already quantized to MXFP8.

    The backward applies the query RoPE backward and quantizes the result as the projection's
    grad_output (row-wise and column-wise, GEMM-swizzled scales, E4M3) in one TE kernel. TE's
    linear layers use a quantized grad_output as is, so the BF16 gradient is neither written nor
    quantized again. Bitwise identical to _FusedQRoPEQuantForFusedAttn followed by TE's
    quantization of the BF16 gradient.
    """

    @staticmethod
    def forward(ctx, q_proj_out, cos, sin, num_heads):
        """Apply RoPE to the query and quantize it"""
        s, b, n = q_proj_out.shape
        query = fused_mla_q_rope_mxfp8(q_proj_out.view(s, b, num_heads, n // num_heads), cos, sin)
        ctx.save_for_backward(cos, sin)
        return query

    @staticmethod
    def backward(ctx, dq):
        """Attention returns a bf16 query gradient"""
        cos, sin = ctx.saved_tensors
        return fused_mla_q_rope_backward_mxfp8(dq.contiguous(), cos, sin), None, None, None


class _FusedKVUpProjRoPEQuantForFusedAttn(torch.autograd.Function):
    """_FusedKVRoPEQuantForFusedAttn (attention scale layout) on the key/value up-projection
    output [num_tokens, n * (k_dim + v_dim)], whose gradient is returned already quantized to
    MXFP8.

    The backward writes the key/value split gradient as the projection's grad_output (row-wise and
    column-wise MXFP8, GEMM-swizzled scales, E4M3) in one TE kernel, and the k_pos_emb gradient
    with the Triton key/value split backward kernel (same autotuned config, same bits). Bitwise
    identical to _FusedKVRoPEQuantForFusedAttn followed by TE's quantization of the BF16 gradient.
    """

    @staticmethod
    def forward(ctx, kv_proj_out, k_pos_emb, cos, sin, num_heads, emb_dim, k_dim, v_dim):
        """Split kv, apply RoPE to k_pos_emb and quantize key and value"""
        s, b, n = kv_proj_out.shape
        kv = kv_proj_out.view(s, b, num_heads, n // num_heads)
        key, value = fused_mla_kv_rope_mxfp8(
            kv, k_pos_emb, cos, sin, v_dim, transpose_swizzle_scales=True
        )
        ctx.save_for_backward(cos, sin)
        ctx.emb_dim, ctx.k_dim, ctx.v_dim = emb_dim, k_dim, v_dim
        return key, value

    @staticmethod
    def backward(ctx, dk, dv):
        """Attention returns bf16 key and value gradients"""
        cos, sin = ctx.saved_tensors
        dk, dv = dk.contiguous(), dv.contiguous()
        d_emb = fused_mla_rope_kv_split_emb_grad(dk, cos, sin, ctx.emb_dim, ctx.k_dim, ctx.v_dim)
        d_kv = fused_mla_kv_split_backward_mxfp8(dk, dv, ctx.k_dim)
        return d_kv, d_emb, None, None, None, None, None, None


def _quantizes_grad_output_to_mxfp8_e4m3(projection: torch.nn.Module) -> bool:
    """Whether the TE linear ``projection``, as set up by its last forward, runs an FP8 backward
    that quantizes its grad_output to MXFP8 E4M3 (so that an MXFP8 E4M3 grad_output with
    GEMM-swizzled scales is used as is)."""
    fp8_meta = getattr(projection, "fp8_meta", None)
    if not getattr(projection, "fp8", False) or not isinstance(fp8_meta, dict):
        return False
    # TE's debug tools (e.g. DisableQuantizationGEMM) may run this iteration's backward in high
    # precision or through debug quantizers, which need the BF16 grad_output.
    if getattr(projection, "debug_enabled_in_this_iteration", False):
        return False
    recipe = fp8_meta.get("recipe")
    return (
        recipe is not None
        and recipe.mxfp8()
        and recipe.fp8_format == Format.E4M3
        and getattr(recipe, "backward_override", None) is None
    )


# TE's query RoPE + MXFP8 kernel and the key/value kernel writing attention's scale layout use
# 32-bit offsets: they reject a BF16 key/value up-projection output [s, b, h, 256] of 2 GiB or more.
_FUSED_MLA_QKV_ROPE_QUANT_MAX_KV_BYTES = 2**31
_logged_fused_mla_qkv_rope_quant_size = False


def _fits_fused_mla_qkv_rope_quant_kernels(kv: torch.Tensor) -> bool:
    """Whether TE's fused query (and attention-layout key/value) RoPE + MXFP8 kernels accept the
    key/value up-projection output ``kv`` [s, b, h, 256]; logs once when it is too large."""
    global _logged_fused_mla_qkv_rope_quant_size
    if kv.shape[2] % 2 != 0:
        return False
    if kv.numel() * kv.element_size() < _FUSED_MLA_QKV_ROPE_QUANT_MAX_KV_BYTES:
        return True
    if not _logged_fused_mla_qkv_rope_quant_size:
        _logged_fused_mla_qkv_rope_quant_size = True
        logger.info(
            f"use_fused_mla_kv_rope_quant: the key/value up-projection output {tuple(kv.shape)} "
            "is at or above the 2 GiB limit of the fused MLA query RoPE + MXFP8 kernel; the "
            "query is RoPE'd and quantized separately."
        )
    return False


# Transformer Engine's DotProductAttention reads these once, when it is imported; mirror that.
_DPA_FP8_RECIPE = os.getenv("NVTE_DPA_FP8_RECIPE", "")
_DPA_FP8_FORMAT = os.getenv("NVTE_DPA_FP8_FORMAT", "HYBRID")


def _is_mxfp8_attention_active() -> bool:
    """Whether attention runs in MXFP8 here: in an FP8 autocast with an MXFP8 recipe and FP8 DPA
    (layers kept in BF16 run outside it), or in an NVFP4 autocast with FP8 DPA that Transformer
    Engine runs in MXFP8 (NVTE_DPA_FP8_RECIPE=MXFP8BlockScaling), with an FP8 backward. With
    NVTE_FP8_DPA_BWD=0, attention keeps the BF16 q/k/v for its backward, which pre-quantized
    inputs would replace by their dequantized values."""
    if not FP8GlobalStateManager.is_fp8_enabled():
        return False
    if int(os.getenv("NVTE_FP8_DPA_BWD", "1")) == 0:
        return False
    recipe = FP8GlobalStateManager.get_fp8_recipe()
    if recipe.custom():
        # Custom recipes take their attention quantizers from their factory, not the env.
        return False
    if recipe.nvfp4() and recipe.fp8_dpa:
        # TE builds the MXFP8 attention recipe in NVTE_DPA_FP8_FORMAT; the fused kernel writes
        # E4M3, the forward format of HYBRID and E4M3.
        return _DPA_FP8_RECIPE == "MXFP8BlockScaling" and _DPA_FP8_FORMAT in ("HYBRID", "E4M3")
    # TE switches MXFP8 attention to BF16 or to a delayed/current-scaling recipe for these.
    return (
        recipe.mxfp8()
        and recipe.fp8_dpa
        and _DPA_FP8_RECIPE not in ("F16", "DelayedScaling", "Float8CurrentScaling")
    )


def _prepare_mla_core_attention_value(parallel_attention, query, value, packed_seq_params):
    """Prepare value tensor for MLA core attention THD execution."""
    orig_v_dim = value.shape[-1] if value is not None else None
    padded_v_dim = orig_v_dim
    need_v_pad = (
        packed_seq_params is not None
        and packed_seq_params.qkv_format == "thd"
        and parallel_attention.config.experimental_attention_variant is None
        and value is not None
        and query.shape[-1] != orig_v_dim
    )
    if need_v_pad:
        value = F.pad(value, [0, query.shape[-1] - orig_v_dim])
        padded_v_dim = value.shape[-1]
    return value, need_v_pad, orig_v_dim, padded_v_dim


def _trim_mla_core_attention_output(core_attn_out, need_v_pad, orig_v_dim, padded_v_dim):
    """Trim THD MLA core attention output back to the original V dimension."""
    if need_v_pad:
        if core_attn_out.ndim == 2:
            core_attn_out = core_attn_out.reshape(*core_attn_out.shape[:-1], -1, padded_v_dim)
        core_attn_out = core_attn_out[..., :orig_v_dim]
    return core_attn_out


def _up_proj_input(projection: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Return the up-projection input, copied to contiguous memory if ``projection`` needs it.

    ``x`` is a column slice of the down-projection output. Transformer Engine projections make
    such a row-strided input contiguous with ``Tensor.contiguous``, so for them the slice is
    copied first with the vectorized ``contiguous_rows``; other projections read it as it is.
    """
    if HAVE_TE and isinstance(projection, (TELinear, TELayerNormColumnParallelLinear)):
        return contiguous_rows(x)
    return x


@dataclass
class MLASelfAttentionSubmodules:
    """Submodules for the MLA self-attention layer."""

    linear_proj: LinearProjBuilder

    # TODO(nschank): Move layernorms back to the bottom once all other layers have defaults removed.
    q_layernorm: LayerNormBuilder
    kv_layernorm: LayerNormBuilder

    linear_q_proj: Union[ModuleSpec, type] = None
    linear_q_down_proj: Union[ModuleSpec, type] = None
    linear_q_up_proj: Union[ModuleSpec, type] = None
    linear_kv_down_proj: Union[ModuleSpec, type] = None
    linear_kv_up_proj: Union[ModuleSpec, type] = None
    linear_qkv_down_proj: Union[ModuleSpec, type] = None
    core_attention: Union[ModuleSpec, type] = None
    linear_gate: Union[ModuleSpec, type] = None


class MultiLatentAttention(Attention):
    """Multi-Latent Attention layer abstract class.

    This layer only contains common modules required for the "self attn" and
    "cross attn" specializations.
    """

    def __init__(
        self,
        config: MLATransformerConfig,
        submodules: MLASelfAttentionSubmodules,
        layer_number: int,
        attn_mask_type: AttnMaskType,
        attention_type: str,
        cp_comm_type: Optional[str] = None,
        pg_collection: Optional[ProcessGroupCollection] = None,
        pp_layer_offset: Optional[int] = None,
        is_mtp_layer: bool = False,
        name: str | None = None,
    ) -> None:
        if config.context_parallel_size > 1 and config.attention_cp_layout == "contiguous":
            raise ValueError("MultiLatentAttention does not support contiguous attention CP.")
        # TODO(nschank): Restructure so that the Attention initializer knows which specific
        # submodules it will construct, so that MLASelfAttentionSubmodules honors that interface.
        super().__init__(
            config=config,
            submodules=submodules,
            layer_number=layer_number,
            attention_type=attention_type,
            attn_mask_type=attn_mask_type,
            pg_collection=pg_collection,
            pp_layer_offset=pp_layer_offset,
            is_mtp_layer=is_mtp_layer,
            name=name,
        )
        self.config: MLATransformerConfig

        self.query_projection_size = self.config.v_head_dim * self.config.num_attention_heads
        if self.config.gated_attention_proj_granularity == 'elementwise':
            self.gate_projection_size = self.query_projection_size
        else:
            self.gate_projection_size = self.config.num_attention_heads

        self.q_head_dim = self.config.qk_head_dim + self.config.qk_pos_emb_head_dim

        # Overwrite the base class kv shape to support MLA inference
        self.key_hidden_size = self.q_head_dim
        self.val_hidden_size = self.config.v_head_dim

        self.recompute_up_proj = (
            self.config.recompute_granularity == 'selective'
            and "mla_up_proj" in self.config.recompute_modules
        )
        self.qkv_up_checkpoint = None

        self.use_rope = (
            not bool(self.config.no_rope_freq[self.layer_number - 1])
            if self.config.no_rope_freq
            else True
        )

        # Fused MLA Q up-proj+rope+quant via cuDNN gemm_proj_rope_mxfp8.
        # The q_layernorm is absorbed into the fusion so that MXFP8 is produced in one step
        # from the norm's FP32 accumulator, as TELayerNormColumnParallelLinear does; that
        # requires the norm to exist and to be an RMSNorm (because currently it is only
        # tested with DSv3 which uses RMSNorm). The kernel also applies RoPE, so NoPE
        # layers never take it.
        self._use_fused_q_uproj = (
            getattr(self.config, "use_fused_mla_q_uproj", False)
            and FusedMLAQUpProjRopeQuant is not None
            and FusedMLAQUpProjRopeQuant.is_supported()
            and get_pg_size(self.tp_group) == 1
            and self.config.qk_layernorm
            and self.config.normalization == "RMSNorm"
            and self.use_rope
        )
        # Key/value split, key RoPE and MXFP8 quantization in one TE kernel, for the head
        # dimensions it supports; q, k and v then reach the attention pre-quantized, as on the
        # fused Q up-projection path. The kernel applies RoPE, so NoPE layers never take it.
        self._use_fused_kv_rope_quant = (
            getattr(self.config, "use_fused_mla_kv_rope_quant", False)
            and fused_mla_kv_rope_mxfp8 is not None
            and mxfp8_quantize_only is not None
            and mxfp8_transpose_swizzle is not None
            and _FusedMLARoPEKVSplit is not None
            and get_pg_size(self.tp_group) == 1
            and self.num_attention_heads_per_partition % 2 == 0
            and self.config.qk_head_dim == 128
            and self.config.qk_pos_emb_head_dim == 64
            and self.config.v_head_dim == 128
            and self.use_rope
        )
        # When TE has it, use_fused_mla_kv_rope_quant also runs the query RoPE and quantization in
        # one TE kernel, with both kernels writing the scales in attention's layout (no separate
        # scale permute and swizzle). Same bits; an older TE keeps the key/value-only path.
        self._use_fused_qkv_rope_quant = (
            self._use_fused_kv_rope_quant
            and fused_mla_q_rope_mxfp8 is not None
            and self.config.qk_head_dim + self.config.qk_pos_emb_head_dim == 192
        )
        # On top of that, when TE has them: the RoPE backward kernels write the up-projections'
        # gradients already quantized to MXFP8, for the projections' backward to use as is. Same
        # bits.
        self._use_fused_up_proj_grad_quant = (
            self._use_fused_qkv_rope_quant
            and fused_mla_q_rope_backward_mxfp8 is not None
            and fused_mla_kv_split_backward_mxfp8 is not None
            and fused_mla_rope_kv_split_emb_grad is not None
        )

        mscale = _yarn_get_mscale(self.config.rotary_scaling_factor, self.config.mscale_all_dim)
        self.softmax_scale = (
            mscale
            * mscale
            * (
                (1 / math.sqrt(self.q_head_dim))
                if self.config.softmax_scale is None
                else self.config.softmax_scale
            )
        )
        self.cache_mla_latents = self.config.cache_mla_latents
        assert (
            self.use_rope or not self.cache_mla_latents
        ), "Caching MLA latents is not supported for layers without RoPE."
        # The kernel for absorbed decode over the cached latents on this device, or None if
        # none covers this layer (see _absorbs_cached_latents).
        self.absorbed_decode_kernel = None
        if self.cache_mla_latents:
            self.absorbed_decode_kernel, reason = resolve_absorbed_mla_decode_kernel(self.config)
            if self.absorbed_decode_kernel is None and not self.batch_invariant_mode:
                _warn_unabsorbed_decode(reason)

        if not self.use_rope:
            self.rotary_pos_emb = None
        elif self.config.rope_type == "rope":
            self.rotary_pos_emb = RotaryEmbedding(
                self.config.qk_pos_emb_head_dim,
                rotary_percent=self.config.rotary_percent,
                rotary_base=self.config.rotary_base,
                cp_group=self.pg_collection.cp,
            )
        elif self.config.rope_type == "yarn":

            self.rotary_pos_emb = YarnRotaryEmbedding(
                self.config.qk_pos_emb_head_dim,
                rotary_base=self.config.rotary_base,
                scaling_factor=self.config.rotary_scaling_factor,
                original_max_position_embeddings=self.config.original_max_position_embeddings,
                beta_fast=self.config.beta_fast,
                beta_slow=self.config.beta_slow,
                mscale=self.config.mscale,
                mscale_all_dim=self.config.mscale_all_dim,
                cp_group=self.pg_collection.cp,
            )
        else:
            raise ValueError(
                f"Unsupported RoPE type: {self.config.rope_type}, supported types are "
                "'rope' and 'yarn'"
            )

        if self.config.experimental_attention_variant == "dsa":
            core_attn_extra_kwargs = {"is_mtp_layer": is_mtp_layer}
        else:
            core_attn_extra_kwargs = {}

        self.core_attention = build_module(
            submodules.core_attention,
            config=self.config,
            layer_number=self.layer_number,
            attn_mask_type=self.attn_mask_type,
            attention_type=self.attention_type,
            softmax_scale=self.softmax_scale,
            k_channels=self.q_head_dim,
            v_channels=self.config.v_head_dim,
            cp_comm_type=cp_comm_type,
            pg_collection=self.pg_collection,
            **core_attn_extra_kwargs,
        )

        if self.config.attention_output_gate:
            if submodules.linear_gate is None:
                raise ValueError("MLA output gating requires a linear_gate module spec.")
            self.linear_gate = build_module(
                submodules.linear_gate,
                self.config.hidden_size,
                self.gate_projection_size,
                config=self.config,
                init_method=self.config.init_method,
                gather_output=False,
                bias=False,
                skip_bias_add=False,
                is_expert=False,
                tp_comm_buffer_name='mla_gate',
                tp_group=self.pg_collection.tp,
                name=(name + ".linear_gate") if name is not None else None,
            )
        else:
            self.linear_gate = None

        # Output.
        self.linear_proj = submodules.linear_proj(
            self.query_projection_size,
            self.config.hidden_size,
            config=self.config,
            init_method=not_none(self.config.output_layer_init_method),
            bias=self.config.add_bias_linear,
            input_is_parallel=True,
            skip_bias_add=True,
            is_expert=False,
            tp_comm_buffer_name='proj',
            tp_group=self.pg_collection.tp,
            name=(name + ".linear_proj") if name is not None else None,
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

    def _run_core_attention(
        self,
        query,
        key,
        value,
        attention_mask,
        packed_seq_params=None,
        attn_mask_type=None,
        **extra_kwargs,
    ):
        """Run MLA core attention with the THD value pad/trim workaround."""
        value, need_v_pad, orig_v_dim, padded_v_dim = _prepare_mla_core_attention_value(
            self, query, value, packed_seq_params
        )
        if attn_mask_type is None:
            attn_mask_type = self.attn_mask_type

        orig_v_head_dim = None
        if (
            need_v_pad
            and value is not None
            and hasattr(self.core_attention, 'hidden_size_per_attention_head_v')
        ):
            orig_v_head_dim = self.core_attention.hidden_size_per_attention_head_v
            if value.shape[-1] == orig_v_head_dim:
                orig_v_head_dim = None
            else:
                self.core_attention.hidden_size_per_attention_head_v = value.shape[-1]

        try:
            core_attn_out = self.core_attention(
                query,
                key,
                value,
                attention_mask,
                packed_seq_params=packed_seq_params,
                attn_mask_type=attn_mask_type,
                **extra_kwargs,
            )
        finally:
            if orig_v_head_dim is not None:
                self.core_attention.hidden_size_per_attention_head_v = orig_v_head_dim

        return _trim_mla_core_attention_output(core_attn_out, need_v_pad, orig_v_dim, padded_v_dim)

    def _absorbs_cached_latents(self, inference_context: BaseInferenceContext) -> bool:
        """Whether this step attends over the cached latents with absorbed attention.

        Only decode-only steps absorb, and only where a decode kernel covers this layer
        (``absorbed_decode_kernel``: FlashMLA, on SM90). Every other step up-projects the cached
        latents and runs unabsorbed attention, the math training uses. Batch-invariant mode never
        absorbs: FlashMLA derives its split-KV schedule from the whole batch, and absorbed and
        unabsorbed attention round differently, so a request's output would depend on its
        co-batch.
        """
        return (
            self.cache_mla_latents
            and self.absorbed_decode_kernel is not None
            and not self.batch_invariant_mode
            and inference_context.is_decode_only()
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
        key_value_states: torch.Tensor | None = None,
        inference_context: BaseInferenceContext | None = None,
        rotary_pos_emb: torch.Tensor | tuple[torch.Tensor, torch.Tensor] | None = None,
        rotary_pos_cos: torch.Tensor | None = None,
        rotary_pos_sin: torch.Tensor | None = None,
        rotary_pos_cos_sin: torch.Tensor | None = None,
        attention_bias: torch.Tensor | None = None,
        packed_seq_params: PackedSeqParams | None = None,
        position_ids: torch.Tensor | None = None,
        sequence_len_offset: int | None = None,
        *,
        inference_params: BaseInferenceContext | None = None,
        packed_sequence_cp_metadata=None,
    ):
        """Forward pass for multi-latent attention"""
        assert (
            packed_sequence_cp_metadata is None
        ), "MLA does not support packed-sequence chunkwise CP metadata."
        assert rotary_pos_emb is None, "Rotary position embeddings should not be passed into MLA."
        assert attention_bias is None, "Attention bias should not be passed into MLA."
        assert (
            rotary_pos_cos is None and rotary_pos_sin is None
        ), "MLA does not support Flash Decoding"
        assert not rotary_pos_cos_sin, "Flash-infer rope has not been tested with MLA."
        assert not (
            self.training and self.cache_mla_latents
        ), "cache_mla_latents conflicts with training."

        # hidden_states: [sq, b, h]

        gate_input = hidden_states

        inference_context = deprecate_inference_params(inference_context, inference_params)
        if inference_context and not inference_context.is_static_batching():
            assert (
                self.config.cache_mla_latents
            ), "currently to use dynamic backend for MLA cache mla latents must be true"

        if self.config.cache_mla_latents:
            self.prepare_for_absorption()

        # Set the right cp group for dynamic-cp. Mirrors Attention.forward:
        # downstream RoPE uses self.pg_collection.cp, which must point at this
        # microbatch's dynamic CP group. Restored before every return.
        _orig_cp_group = self.pg_collection.cp
        self.pg_collection.cp = resolve_cp_group(_orig_cp_group, packed_seq_params)
        if (
            packed_seq_params is not None
            and packed_seq_params.qkv_format == "thd"
            and self.pg_collection.cp is not None
            and get_pg_size(self.pg_collection.cp) > 1
            and packed_seq_params.cp_partition_mode not in (None, "zigzag")
        ):
            raise ValueError(
                "MultiLatentAttention requires cp_partition_mode='zigzag', but "
                f"packed_seq_params has {packed_seq_params.cp_partition_mode!r}. CP partition "
                "conversion must be handled before entering MLA."
            )

        # =====================
        # Query, Key, and Value
        # =====================
        # Get the query, key and value tensors based on the type of attention -
        # self or cross attn.
        # query: [96, 1, 16, 128], key:[96, 1, 16, 128], value:[96, 1, 16, 128]
        qkv_linear_manager = off_interface(self.offload_qkv_linear, hidden_states, "qkv_linear")
        with qkv_linear_manager as hidden_states:
            query, key, value, q_compressed, kv_compressed = self.get_query_key_value_tensors(
                hidden_states,
                key_value_states,
                position_ids,
                packed_seq_params,
                inference_context=inference_context,
            )
        query = qkv_linear_manager.group_offload(query, forced_released_tensors=[hidden_states])

        # ===================================================
        # Adjust key, value for inference
        # ===================================================
        # rotary_pos_emb = None
        query, key, value, _, attn_mask_type, block_table = self._adjust_key_value_for_inference(
            inference_context, query, key, value, rotary_pos_emb=None
        )

        # TODO: Currently, TE can only accept contiguous tensors for MLA
        query = query.contiguous()
        key = key.contiguous()

        # Value is none during decode for absorption
        if value is not None:
            value = value.contiguous()

        thd_packed_seq = packed_seq_params is not None and packed_seq_params.qkv_format == "thd"

        core_attention_extra_kwargs = {}
        if getattr(self.core_attention, "requires_dsa_inputs", False):
            core_attention_extra_kwargs = {"x": hidden_states, "qr": q_compressed}
        if self.training and (
            self._use_fused_q_uproj
            or (self._use_fused_kv_rope_quant and isinstance(query, QuantizedTensor))
        ):
            # Fused path fed pre-quantized MXFP8 q/k/v (is_input_fp8). Return bf16
            # grads (skip attention's backward re-quantize) so the Q/KV backward
            # paths receive plain bf16 gradients -- no swizzled-fp8 dequant needed.
            core_attention_extra_kwargs["bf16_backward"] = True

        # ==================================
        # core attention computation
        # ==================================
        # Need corresponding TE change
        needs_output_trim = False
        core_attn_manager = off_interface(
            self.offload_core_attention and self.training, query, "core_attn"
        )
        orig_v_dim = None
        padded_v_dim = None
        if self.checkpoint_core_attention and self.training:
            assert not self._use_fused_q_uproj, (
                "use_fused_mla_q_uproj is incompatible with checkpoint_core_attention: "
                "bf16_backward is not threaded through the checkpointed attention path. "
                "Disable one of them."
            )
            core_attn_out = self._checkpointed_attention_forward(
                query,
                key,
                value,
                attention_mask,
                packed_seq_params=packed_seq_params,
                core_attention_extra_kwargs=core_attention_extra_kwargs,
            )
        else:
            if inference_context is None or inference_context.is_static_batching():
                with core_attn_manager as query:
                    core_attn_out = self._run_core_attention(
                        query,
                        key,
                        value,
                        attention_mask,
                        packed_seq_params=packed_seq_params,
                        attn_mask_type=attn_mask_type,
                        **core_attention_extra_kwargs,
                    )
            elif self.cache_mla_latents:
                value, need_v_pad, orig_v_dim, padded_v_dim = _prepare_mla_core_attention_value(
                    self, query, value, packed_seq_params
                )
                # Dynamic batching attention kernel.
                q, k, v = (query, key, value)
                cu_query_lengths, max_seqlen_q = inference_context.cu_query_lengths()
                cu_kv_lengths, kv_lengths, max_seqlen_k = inference_context.cu_kv_lengths()
                # Absorbed steps run the FlashMLA decode kernel over the latents; all others run
                # the varlen kernel over the up-projected keys and values.
                absorbed = self._absorbs_cached_latents(inference_context)

                core_attn_out = self.flash_decode_and_prefill(
                    q,
                    k,
                    v,
                    max_seqlen_q,
                    max_seqlen_k,
                    cu_query_lengths,
                    cu_kv_lengths,
                    kv_lengths,
                    block_table,
                    absorbed,
                    softmax_offset=self._get_inference_softmax_offset(),
                )
                # Only rearrange if not in absorption mode (Flash MLA handles format correctly)
                if not absorbed:
                    core_attn_out = rearrange(core_attn_out, 's b h d -> s b (h d)')
                needs_output_trim = need_v_pad
            forced = [
                t
                for t in [query, key, value]
                if t is not None and not isinstance(t, QuantizedTensor)
            ]
            core_attn_out = core_attn_manager.group_offload(
                core_attn_out, forced_released_tensors=forced
            )

        # We are doing absorption with cache mla latents and decode mode.
        if self._absorbs_cached_latents(inference_context):
            # core_attn_out = self.self.up_v_layer(core_attn_out)
            core_attn_out = torch.einsum("sbhc,hdc->sbhd", core_attn_out, self.up_v_weight)
            core_attn_out = core_attn_out.contiguous()

            # Flatten back: [seq, batch, num_heads * v_head_dim]
            core_attn_out = core_attn_out.view(core_attn_out.size(0), core_attn_out.size(1), -1)

        if needs_output_trim:
            core_attn_out = _trim_mla_core_attention_output(
                core_attn_out, need_v_pad, orig_v_dim, padded_v_dim
            )

        if thd_packed_seq:
            # reshape to same output shape as unpacked case
            # (t, np, hn) -> (t, b=1, h=np*hn)
            # t is the pack size = sum (sq_i)
            # note that batch is a dummy dimension in the packed case
            core_attn_out = core_attn_out.reshape(core_attn_out.size(0), 1, -1)

        if self.recompute_up_proj:
            assert self.qkv_up_checkpoint is not None
            self.qkv_up_checkpoint.discard_output_and_register_recompute(core_attn_out)
            self.qkv_up_checkpoint = None

        if self.linear_gate is not None:
            core_attn_out = self._project_and_apply_mla_output_gate(core_attn_out, gate_input)

        # =================
        # Output. [sq, b, h]
        # =================
        attn_proj_manager = off_interface(self.offload_attn_proj, core_attn_out, "attn_proj")
        with attn_proj_manager as core_attn_out:
            output, bias = apply_module(self.linear_proj)(core_attn_out)
        output = attn_proj_manager.group_offload(output, forced_released_tensors=[core_attn_out])

        self.pg_collection.cp = _orig_cp_group
        return output, bias

    def _project_and_apply_mla_output_gate(
        self, core_attn_out: torch.Tensor, gate_input: torch.Tensor
    ) -> torch.Tensor:
        """Project the gate after core attention, then apply it to the MLA output."""
        gate, _ = apply_module(self.linear_gate)(gate_input)
        return self._apply_mla_output_gate(core_attn_out, gate)

    def _apply_mla_output_gate(
        self, core_attn_out: torch.Tensor, gate: torch.Tensor
    ) -> torch.Tensor:
        """Apply an MLA output gate with the configured projection granularity."""
        granularity = self.config.gated_attention_proj_granularity
        if granularity == 'headwise':
            # Retain the existing fused headwise entry point.
            return self._apply_mla_headwise_output_gate(core_attn_out, gate)
        # Keep the FP32 sigmoid followed by native-dtype multiplication used by the
        # released model. Do not jit-fuse this elementwise path: preserve its eager
        # cast/multiply rounding and VJP. Eagerly, autograd keeps the FP32 sigmoid output
        # and the cast scale alive until backward (384 MiB per MLA layer and microbatch at
        # 32K tokens x 3072 local channels, for every in-flight pipeline microbatch);
        # attention_output_gate_fusion runs the same math as one Triton kernel per
        # direction and saves only the two inputs.
        return apply_elementwise_attention_output_gate_before_cast(
            core_attn_out, gate, fusion=self.config.attention_output_gate_fusion
        )

    @staticmethod
    @jit_fuser
    def _apply_mla_headwise_output_gate(
        core_attn_out: torch.Tensor, gate: torch.Tensor
    ) -> torch.Tensor:
        """Compile the shared gate arithmetic with MLA's headwise cast policy."""
        return apply_attention_output_gate(core_attn_out, gate, 'headwise', cast_mode='before')


def mla_projection_flops_per_token(config: MLATransformerConfig) -> float:
    """Count the Q, KV, and output projection work shared by dense and sparse MLA."""
    q_dim = config.qk_head_dim + config.qk_pos_emb_head_dim
    q_term = (
        config.hidden_size * config.num_attention_heads * q_dim
        if config.q_lora_rank is None
        else config.q_lora_rank * (config.hidden_size + config.num_attention_heads * q_dim + 1)
    )
    return 2 * (
        q_term
        + config.kv_lora_rank
        * (
            config.hidden_size
            + config.num_attention_heads * (config.qk_head_dim + config.v_head_dim)
            + 1
        )
        + config.hidden_size * config.qk_pos_emb_head_dim
        + config.num_attention_heads * config.v_head_dim * config.hidden_size
    )


def mla_attention_flops(
    config: MLATransformerConfig,
    *,
    total_real_tokens_in_batch: float,
    seqlen_squared_sum_in_batch: float,
    absorbed_mla: bool = False,
) -> float:
    """Count MLA projections and attention for one forward pass, excluding the indexer."""
    from megatron.core.transformer.experimental_attention_variant.dsa_layer_config import (
        DSALayerConfig,
    )
    from megatron.core.transformer.mla_layer_config import MLALayerConfig

    if isinstance(config, DSALayerConfig) or (
        (absorbed_mla or not isinstance(config, MLALayerConfig))
        and config.experimental_attention_variant == "dsa"
    ):
        from megatron.core.transformer.experimental_attention_variant.dsa import dsa_attention_flops

        return dsa_attention_flops(
            config,
            total_real_tokens_in_batch=total_real_tokens_in_batch,
            seqlen_squared_sum_in_batch=seqlen_squared_sum_in_batch,
            absorbed_mla=absorbed_mla,
        )

    q_dim = config.qk_head_dim + config.qk_pos_emb_head_dim
    projections = total_real_tokens_in_batch * mla_projection_flops_per_token(config)
    attention = (
        seqlen_squared_sum_in_batch * config.num_attention_heads * (q_dim + config.v_head_dim)
    )
    return projections + attention


class MLASelfAttention(MultiLatentAttention):
    """MLA Self-attention layer class

    Self-attention layer takes input with size [s, b, h]
    and returns output of the same size.
    """

    def estimate_flops(
        self,
        *,
        include_backward: bool = False,
        forward_grad_enabled: bool | None = None,
        **batch_stats: float,
    ) -> float:
        """Include the constructed sparse core's indexer and optional backward work."""
        if getattr(self.core_attention, "requires_dsa_inputs", False):
            return estimate_layer_flops(
                self.core_attention,
                absorbed_mla=False,
                include_backward=include_backward,
                forward_grad_enabled=forward_grad_enabled,
                **batch_stats,
            )
        forward = mla_attention_flops(self.config, absorbed_mla=False, **batch_stats)
        return (3 if include_backward else 1) * forward

    def __init__(
        self,
        config: MLATransformerConfig,
        submodules: MLASelfAttentionSubmodules,
        layer_number: int,
        attn_mask_type=AttnMaskType.padding,
        cp_comm_type: Optional[str] = None,
        pg_collection: Optional[ProcessGroupCollection] = None,
        pp_layer_offset: Optional[int] = None,
        is_mtp_layer: bool = False,
        name: str | None = None,
    ):
        if pg_collection is None:
            warn_global_process_group_fallback(type(self).__name__)
            pg_collection = ProcessGroupCollection.use_mpu_process_groups()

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
            name=name,
        )

        # Resolve which classes to use for Q and KV linear up projections and norms, based on
        # QK-norm selection.
        layer_classes = self._resolve_qk_norm_config(submodules)

        if self.config.q_lora_rank is None:
            # Not projecting query
            self.linear_q_proj = build_module(
                layer_classes["linear_q_proj"],
                self.config.hidden_size,
                self.config.num_attention_heads * self.q_head_dim,
                config=self.config,
                init_method=self.config.init_method,
                gather_output=False,
                bias=False,
                skip_bias_add=False,
                is_expert=False,
                tp_comm_buffer_name='q_proj',
                name=(name + ".linear_q_proj") if name is not None else None,
            )

        else:
            q_down_proj_kwargs = {}
            if submodules.linear_q_down_proj in [TELinear]:
                q_down_proj_kwargs['parallel_mode'] = 'duplicated'
            elif submodules.linear_q_down_proj in [
                Linear,
                TEColumnParallelLinear,
                ColumnParallelLinear,
            ]:
                q_down_proj_kwargs['gather_output'] = False
            else:
                raise ValueError(f"Unsupported linear_q_down_proj: {submodules.linear_q_down_proj}")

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
                tp_group=(
                    pg_collection.tp
                    if q_down_proj_kwargs.get('parallel_mode') != 'duplicated'
                    else None
                ),
                name=(name + ".linear_q_down_proj") if name is not None else None,
                **q_down_proj_kwargs,
            )

            self.linear_q_up_proj = build_module(
                layer_classes["linear_q_up_proj"],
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
                name=(name + ".linear_q_up_proj") if name is not None else None,
            )

        kv_down_proj_kwargs = {}
        if submodules.linear_kv_down_proj in [TELinear]:
            kv_down_proj_kwargs['parallel_mode'] = 'duplicated'
        elif submodules.linear_kv_down_proj in [
            Linear,
            TEColumnParallelLinear,
            ColumnParallelLinear,
        ]:
            kv_down_proj_kwargs['gather_output'] = False
        else:
            raise ValueError(f"Unsupported linear_kv_down_proj: {submodules.linear_kv_down_proj}")

        self.linear_kv_down_proj = build_module(
            submodules.linear_kv_down_proj,
            self.config.hidden_size,
            self.config.kv_lora_rank + self.config.qk_pos_emb_head_dim,
            config=self.config,
            init_method=self.config.init_method,
            bias=False,
            skip_bias_add=False,
            is_expert=False,
            tp_comm_buffer_name='kv_down_proj',
            skip_weight_param_allocation=False,
            tp_group=(
                pg_collection.tp
                if kv_down_proj_kwargs.get('parallel_mode') != 'duplicated'
                else None
            ),
            name=(name + ".linear_kv_down_proj") if name is not None else None,
            **kv_down_proj_kwargs,
        )

        self.linear_kv_up_proj = build_module(
            layer_classes["linear_kv_up_proj"],
            self.config.kv_lora_rank,
            self.config.num_attention_heads * (self.config.qk_head_dim + self.config.v_head_dim),
            config=self.config,
            init_method=self.config.init_method,
            gather_output=False,
            bias=False,
            skip_bias_add=False,
            is_expert=False,
            tp_comm_buffer_name='kv_up_proj',
            tp_group=pg_collection.tp,
            name=(name + ".linear_kv_up_proj") if name is not None else None,
        )

        q_up_proj = self.linear_q_proj if self.config.q_lora_rank is None else self.linear_q_up_proj
        q_up_proj.weight.qkv_layout = QKVLayout.from_splits(
            self.config.num_attention_heads,
            (self.config.qk_head_dim, self.config.qk_pos_emb_head_dim),
        )
        self.linear_kv_up_proj.weight.qkv_layout = QKVLayout.from_splits(
            self.config.num_attention_heads, (self.config.qk_head_dim, self.config.v_head_dim)
        )

        if self.config.q_lora_rank is not None:
            self.q_layernorm = layer_classes["q_layernorm"](
                hidden_size=self.config.q_lora_rank,
                config=self.config,
                eps=self.config.attention_latent_norm_epsilon,
            )

        self.kv_layernorm = layer_classes["kv_layernorm"](
            hidden_size=self.config.kv_lora_rank,
            config=self.config,
            eps=self.config.attention_latent_norm_epsilon,
        )

    def _resolve_qk_norm_config(
        self, submodules
    ) -> dict[str, ModuleSpec | type | LayerNormBuilder]:
        """Resolve which Q/KV norm and up-projection implementations to build."""
        return QKNormConfigResolver(self.config, submodules).resolve()

    def _qkv_down_projection(self, hidden_states):
        """Unfused q/kv down projection path."""
        if self.config.q_lora_rank is not None:
            # if linear_q_down_proj is ColumnParallelLinear:
            #     q_compressed: [s, b, q_lora_rank / TP]
            # elif linear_q_down_proj is Linear:
            #     q_compressed: [s / TP, b, q_lora_rank]
            q_compressed, _ = self.linear_q_down_proj(hidden_states)

            # When output is sharded (ColumnParallelLinear), two things are needed to be
            # identical to a normal Linear.
            #   1. Manually gather output to restore output dim q_lora_rank;
            #   2. Scatter sequence back to s / TP if sequence-parallel since it was
            #      gathered by ColumnParallelLinear.
            if q_compressed.size(-1) != self.config.q_lora_rank:
                q_compressed = gather_from_tensor_model_parallel_region(q_compressed)
                if self.config.sequence_parallel:
                    q_compressed = scatter_to_sequence_parallel_region(q_compressed)
        else:
            q_compressed = hidden_states

        # if linear_kv_down_proj is ColumnParallelLinear:
        #     kv_combined: [s, b, (kv_lora_rank + qk_pos_emb_head_dim) / TP]
        # elif linear_kv_down_proj is Linear:
        #     kv_combined: [s / TP, b, (kv_lora_rank + qk_pos_emb_head_dim)]
        kv_combined, _ = self.linear_kv_down_proj(hidden_states)
        return q_compressed, kv_combined

    def get_query_key_value_tensors(
        self,
        hidden_states,
        key_value_states=None,
        position_ids=None,
        packed_seq_params=None,
        inference_context=None,
        *,
        inference_params=None,
    ):
        """
        Derives `query`, `key` and `value` tensors from `hidden_states`.
        """
        # s = sequence length, b = batch size, h = hidden size, n = num attention heads
        # Attention heads [s, b, n*h]
        assert (
            hidden_states.ndim == 3
        ), f"hidden_states should be 3D, [s, b, n*h], got {hidden_states.ndim}D"

        inference_context = deprecate_inference_params(inference_context, inference_params)
        runtime_cp_group = resolve_cp_group(self.pg_collection.cp, packed_seq_params)
        assert runtime_cp_group is not None, "MLA requires a context-parallel group"

        # =========================================
        # Prepare RoPE and seqlen related params
        # =========================================
        if not self.use_rope and inference_context is not None:
            raise NotImplementedError("MLA no_rope_freq currently supports training only.")
        rotary_seq_len = None
        if self.use_rope:
            rotary_seq_len = self.rotary_pos_emb.get_rotary_seq_len(
                inference_context, None, hidden_states, self.config, packed_seq_params
            )

        # rotary_pos_emb:[s, b, 1, 64]
        mscale = 1.0
        rotary_pos_cos = None
        rotary_pos_sin = None
        thd_packed_seq = packed_seq_params is not None and packed_seq_params.qkv_format == 'thd'
        use_fused_rope = self.use_rope and should_use_fused_mla_rope(self.config)
        if not self.use_rope:
            rotary_pos_emb = None
        elif use_fused_rope:
            assert rotary_seq_len is not None
            rotary_pos_cos, rotary_pos_sin = self.rotary_pos_emb.get_cached_cos_sin(
                rotary_seq_len, dtype=hidden_states.dtype, packed_seq=thd_packed_seq
            )
            rotary_pos_emb = None
            assert inference_context is None, "Inference with MLA RoPE fusion is not supported"
            assert (
                fused_apply_mla_rope_for_q is not None and fused_apply_mla_rope_for_kv is not None
            ), "Fused MLA RoPE apply is not imported successfully"
        elif self.config.rope_type == "rope":
            assert rotary_seq_len is not None
            rotary_pos_emb = self.rotary_pos_emb(rotary_seq_len, packed_seq=thd_packed_seq)
        else:
            assert rotary_seq_len is not None
            rotary_pos_emb, mscale = self.rotary_pos_emb(rotary_seq_len, packed_seq=thd_packed_seq)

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
            rope_freqs_max_seqlen = (
                max(rope_max_seqlen_q, rope_max_seqlen_kv)
                if rope_max_seqlen_q is not None and rope_max_seqlen_kv is not None
                else None
            )
        else:
            cu_seqlens_q = cu_seqlens_kv = None
            rope_freqs_max_seqlen = None

        # =========================================
        # QKV down projection and layernorm
        # =========================================
        q_compressed, kv_combined = self._qkv_down_projection(hidden_states)
        # With sequence parallelism, kv_compressed can stay split along the sequence, since the
        # column-parallel linear_kv_up_proj gathers it. The latent KV cache instead stores every
        # token's latent on each TP rank (latents are shared by all heads), so when caching
        # latents, kv_compressed keeps the full sequence, as k_pos_emb does.
        sequence_parallel = get_pg_size(self.tp_group) > 1 and self.config.sequence_parallel
        if kv_combined.size(-1) != self.config.kv_lora_rank + self.config.qk_pos_emb_head_dim:
            # kv_combined: [s, b, (kv_lora_rank + qk_pos_emb_head_dim)]
            kv_combined = gather_from_tensor_model_parallel_region(kv_combined, group=self.tp_group)
            # kv_compressed:[s, b, kv_lora_rank], k_pos_emb: [s, b, qk_pos_emb_head_dim]
            kv_compressed, k_pos_emb = torch.split(
                kv_combined, [self.config.kv_lora_rank, self.config.qk_pos_emb_head_dim], dim=-1
            )
            if sequence_parallel and not self.cache_mla_latents:
                # kv_compressed:[s / TP, b, kv_lora_rank]
                kv_compressed = scatter_to_sequence_parallel_region(
                    kv_compressed, group=self.tp_group
                )
        else:
            if sequence_parallel and self.cache_mla_latents:
                # kv_combined: [s, b, (kv_lora_rank + qk_pos_emb_head_dim)]
                kv_combined = gather_from_sequence_parallel_region(kv_combined, group=self.tp_group)
            # kv_compressed:[s / TP, b, kv_lora_rank], k_pos_emb: [s / TP, b, qk_pos_emb_head_dim]
            # (both [s, ...] if gathered above)
            kv_compressed, k_pos_emb = torch.split(
                kv_combined, [self.config.kv_lora_rank, self.config.qk_pos_emb_head_dim], dim=-1
            )
            if sequence_parallel and not self.cache_mla_latents:
                # k_pos_emb: [s, b, qk_pos_emb_head_dim]
                k_pos_emb = gather_from_sequence_parallel_region(k_pos_emb, group=self.tp_group)

        if thd_packed_seq:
            # If sequence packing, TE expect [t, h, d] shaped qkv input.
            # In Megatron-Core, the qkv shape is [t, 1, h, d].
            # So we need to reshape qkv from [t, 1, h, d] to [t, h, d].
            q_compressed = q_compressed.squeeze(1)
            kv_compressed = kv_compressed.squeeze(1)
            k_pos_emb = k_pos_emb.squeeze(1)

        # =========================================
        # Apply norm
        # =========================================

        if self.config.q_lora_rank is not None:
            # q_compressed: [num_tokens, q_lora_rank]
            q_compressed = apply_module(self.q_layernorm)(q_compressed)

        kv_compressed = apply_module(self.kv_layernorm)(kv_compressed)

        # =========================================
        # QKV up projection and RoPE apply
        # =========================================

        def qkv_up_proj_and_rope_apply_for_cached_latent_kv(
            q_compressed, kv_compressed, k_pos_emb, rotary_pos_emb
        ):
            if self.config.q_lora_rank is not None:
                # q_compressed: [num_tokens, q_lora_rank]
                # q: [num_tokens, n * (qk_head_dim + qk_pos_emb_head_dim)]
                q, _ = self.linear_q_up_proj(q_compressed)
            else:
                # q_compressed: [num_tokens, hidden_size]
                # q: [num_tokens, n * (qk_head_dim + qk_pos_emb_head_dim)]
                q, _ = self.linear_q_proj(q_compressed)

            # q: [num_tokens, n, q_head_dim]
            q = q.view(*q.size()[:-1], self.num_attention_heads_per_partition, self.q_head_dim)

            # [num_tokens, qk_pos_emb_head_dim] -> [num_tokens, 1, qk_pos_emb_head_dim]
            k_pos_emb = torch.unsqueeze(k_pos_emb, -2)

            q_no_pe, q_pos_emb = torch.split(
                q, [self.config.qk_head_dim, self.config.qk_pos_emb_head_dim], dim=-1
            )

            # Cached MLA latents require RoPE; use the dynamic batching inference context methods.
            q_pos_emb = inference_context.apply_rotary_emb_query(
                q_pos_emb,
                rotary_pos_emb,
                config=self.config,
                cu_seqlens_q=cu_seqlens_q,
                cp_group=runtime_cp_group,
                mscale=mscale,
            )
            # k_pos_emb:[num_tokens, 1, qk_pos_emb_head_dim]
            k_pos_emb = inference_context.apply_rotary_emb_key(
                k_pos_emb,
                rotary_pos_emb,
                config=self.config,
                cp_group=runtime_cp_group,
                mscale=mscale,
            )

            # Create KV cache entry. It will the be the key vector in cache mla latents path
            k_pos_emb_squeezed = k_pos_emb.squeeze(1)
            kv_cached = torch.cat([kv_compressed, k_pos_emb_squeezed], dim=-1)

            # Flag for whether to use absorption (see _absorbs_cached_latents).
            use_absorption = inference_context and self._absorbs_cached_latents(inference_context)
            # Compute query components. Multiply by up k if absorbing
            q_content = (
                torch.einsum("sbhd,hdk->sbhk", q_no_pe, self.up_k_weight)
                if use_absorption
                else q_no_pe
            )
            # Query: content + original positional (latent_dim + pos_dim)
            query = torch.cat([q_content, q_pos_emb], dim=-1)

            key = kv_cached
            value = None

            query = query.contiguous()
            key = key.contiguous()

            return query, key, value

        def qkv_up_proj_and_rope_apply(q_compressed, kv_compressed, k_pos_emb, rotary_pos_emb):
            """
            Apply the up projection and RoPE to the query and key.
            When sequence packing enabled, the input tensors adopt a packed shape of [t, ...];
            otherwise, they maintain the unpacked shape [s, b, ...]. In subsequent code comments,
            we uniformly use [num_tokens, ...] to denote [s, b, ...] or [t, ...] for two cases.
            """
            use_fused_q_uproj = (
                self._use_fused_q_uproj
                and use_fused_rope
                and self.config.q_lora_rank is not None
                and q_compressed.ndim == 3
                and runtime_cp_group.size() == 1
            )

            q_proj_out = None  # The query projection output, unless use_fused_q_uproj.
            if use_fused_q_uproj:
                b = q_compressed.shape[1]

                # With sequence parallelism the input is sequence-split; gather to full
                # sequence before the fused kernel, which owns the norm.
                if self.config.sequence_parallel and get_pg_size(self.tp_group) > 1:
                    q_compressed = gather_from_sequence_parallel_region(
                        q_compressed, group=self.tp_group
                    )
                s = q_compressed.shape[0]

                query = FusedMLAQUpProjFunction.apply(
                    q_compressed,
                    self.linear_q_up_proj.layer_norm_weight,
                    self.linear_q_up_proj.weight,
                    rotary_pos_cos,
                    rotary_pos_sin,
                    self.linear_q_up_proj.wgrad_store,
                    getattr(self.linear_q_up_proj, "fuse_wgrad_accumulation", False),
                    self.num_attention_heads_per_partition,
                    self.q_head_dim,
                    self.config.qk_head_dim,
                    self.config.qk_pos_emb_head_dim,
                    s,
                    b,
                    self.tp_group,
                    self.config.sequence_parallel,
                    self.config.attention_latent_norm_epsilon,
                    self.config.normalization,
                    self.config.layernorm_zero_centered_gamma,
                )
            else:
                if self.config.q_lora_rank is not None:
                    # q_compressed: [num_tokens, q_lora_rank]
                    # q: [num_tokens, n * (qk_head_dim + qk_pos_emb_head_dim)]
                    q, _ = self.linear_q_up_proj(
                        _up_proj_input(self.linear_q_up_proj, q_compressed)
                    )
                else:
                    # q_compressed: [num_tokens, hidden_size]
                    # q: [num_tokens, n * (qk_head_dim + qk_pos_emb_head_dim)]
                    q, _ = self.linear_q_proj(q_compressed)

                q_proj_out = q
                # q: [num_tokens, n, q_head_dim]
                q = q.view(*q.size()[:-1], self.num_attention_heads_per_partition, self.q_head_dim)

            # kv: [num_tokens, n * (qk_head_dim + v_head_dim)]
            kv, _ = self.linear_kv_up_proj(_up_proj_input(self.linear_kv_up_proj, kv_compressed))
            kv_proj_out = kv

            # kv: [num_tokens, n, (qk_head_dim + v_head_dim)]
            kv = kv.view(
                *kv.size()[:-1],
                self.num_attention_heads_per_partition,
                self.config.qk_head_dim + self.config.v_head_dim,
            )

            # [num_tokens, qk_pos_emb_head_dim] -> [num_tokens, 1, qk_pos_emb_head_dim]
            k_pos_emb = torch.unsqueeze(k_pos_emb, -2)

            use_fused_kv_rope_quant = (
                self._use_fused_kv_rope_quant
                and self.training
                and self.config.apply_rope_fusion
                and not self.recompute_up_proj
                and not self.checkpoint_core_attention
                and kv.ndim == 4
                and cu_seqlens_kv is None
                and runtime_cp_group.size() == 1
                and kv.shape[0] % 128 == 0
                and kv.dtype == torch.bfloat16
                and k_pos_emb.dtype == torch.bfloat16
                and _is_mxfp8_attention_active()
            )
            use_fused_qkv_rope_quant = (
                use_fused_kv_rope_quant
                and self._use_fused_qkv_rope_quant
                and not use_fused_q_uproj
                and q.dtype == torch.bfloat16
                and rotary_pos_cos.dtype == torch.bfloat16
                and rotary_pos_sin.dtype == torch.bfloat16
                and _fits_fused_mla_qkv_rope_quant_kernels(kv)
            )
            q_projection = (
                self.linear_q_up_proj if self.config.q_lora_rank is not None else self.linear_q_proj
            )
            if (
                use_fused_qkv_rope_quant
                and self._use_fused_up_proj_grad_quant
                and q_proj_out.is_contiguous()
                and kv_proj_out.is_contiguous()
                and _quantizes_grad_output_to_mxfp8_e4m3(q_projection)
                and _quantizes_grad_output_to_mxfp8_e4m3(self.linear_kv_up_proj)
            ):
                # As the branch below, on the projection outputs: their gradients come back as
                # the MXFP8 grad_output the projections' backward would have quantized.
                quantized_query = _FusedQUpProjRoPEQuantForFusedAttn.apply(
                    q_proj_out,
                    rotary_pos_cos,
                    rotary_pos_sin,
                    self.num_attention_heads_per_partition,
                )
                key, value = _FusedKVUpProjRoPEQuantForFusedAttn.apply(
                    kv_proj_out,
                    k_pos_emb,
                    rotary_pos_cos,
                    rotary_pos_sin,
                    self.num_attention_heads_per_partition,
                    self.config.qk_pos_emb_head_dim,
                    self.config.qk_head_dim,
                    self.config.v_head_dim,
                )
                return quantized_query, key, value
            if use_fused_qkv_rope_quant:
                # One kernel each for q and for k/v: RoPE, MXFP8 quantization and the scales in
                # attention's layout. Same MXFP8 q/k/v as the branch below.
                quantized_query = _FusedQRoPEQuantForFusedAttn.apply(
                    q, rotary_pos_cos, rotary_pos_sin
                )
                key, value = _FusedKVRoPEQuantForFusedAttn.apply(
                    kv,
                    k_pos_emb,
                    rotary_pos_cos,
                    rotary_pos_sin,
                    self.config.qk_pos_emb_head_dim,
                    self.config.qk_head_dim,
                    self.config.v_head_dim,
                    True,
                )
                return quantized_query, key, value
            if use_fused_kv_rope_quant:
                # RoPE'd q quantized as attention would; k and v split, RoPE'd and quantized in
                # one kernel. Same MXFP8 q/k/v as the unfused path gives attention.
                if use_fused_q_uproj:
                    quantized_query = query
                else:
                    quantized_query = _QuantizeQueryForFusedAttn.apply(
                        fused_apply_mla_rope_for_q(
                            q,
                            rotary_pos_cos,
                            rotary_pos_sin,
                            self.config.qk_head_dim,
                            self.config.qk_pos_emb_head_dim,
                        )
                    )
                key, value = _FusedKVRoPEQuantForFusedAttn.apply(
                    kv,
                    k_pos_emb,
                    rotary_pos_cos,
                    rotary_pos_sin,
                    self.config.qk_pos_emb_head_dim,
                    self.config.qk_head_dim,
                    self.config.v_head_dim,
                )
                mxfp8_transpose_swizzle([quantized_query, key, value], "sbhd")
                return quantized_query, key, value

            # todo add assert about fusions and caching
            if not self.use_rope:
                # K3 keeps the positional projection channels (and the original
                # attention scale), but does not rotate them. Dropping those
                # channels would change the architecture and checkpoint shapes.
                query = q
                k_no_pe, value = torch.split(
                    kv, [self.config.qk_head_dim, self.config.v_head_dim], dim=-1
                )
                key = torch.cat([k_no_pe, k_pos_emb.expand(*k_no_pe.shape[:-1], -1)], dim=-1)
            elif use_fused_rope:
                cp_rank = runtime_cp_group.rank()
                cp_size = runtime_cp_group.size()
                if not use_fused_q_uproj:
                    query = fused_apply_mla_rope_for_q(
                        q,
                        rotary_pos_cos,
                        rotary_pos_sin,
                        self.config.qk_head_dim,
                        self.config.qk_pos_emb_head_dim,
                        cu_seqlens_q,
                        cp_rank,
                        cp_size,
                    )
                key, value = fused_apply_mla_rope_for_kv(
                    kv,
                    k_pos_emb,
                    rotary_pos_cos,
                    rotary_pos_sin,
                    self.config.qk_pos_emb_head_dim,
                    self.config.qk_head_dim,
                    self.config.v_head_dim,
                    cu_seqlens_kv,
                    cp_rank,
                    cp_size,
                )
                if use_fused_q_uproj:
                    # Quantize K/V to MXFP8, then transpose+swizzle scales for all three
                    key, value = _QuantizeKVForFusedAttn.apply(key, value)
                    mxfp8_transpose_swizzle([query, key, value], "sbhd")
            else:
                # Apply unfused rope.
                q_len = q.size()[0]
                if inference_context is not None:
                    # add offset to the sequence start for inference
                    sequence_start = inference_context.sequence_len_offset
                    sequence_end = sequence_start + q_len
                    rotary_pos_emb = rotary_pos_emb[sequence_start:sequence_end]
                elif not thd_packed_seq or runtime_cp_group.size() == 1:
                    # Shorten rotary_pos_emb to the sequence length when inference_params
                    # is not provided. This makes sure we can run forward directly with
                    # any sequence length. During training, the sequence length is always
                    # the full rotary_pos_emb length, except for sequence packing + CP.
                    # When sequence packing and context parallel are both enabled, the
                    # position embedding will not split rotary_pos_emb, so it may exceed
                    # the sequence length on this CP rank, but we need the full rotary_pos_emb
                    # to cover the full sequence, so we do not shorten it here.
                    rotary_pos_emb = rotary_pos_emb[0:q_len]

                # q_no_pe: [num_tokens, n, qk_head_dim]
                # q_pos_emb: [num_tokens, n, qk_pos_emb_head_dim]
                q_no_pe, q_pos_emb = torch.split(
                    q, [self.config.qk_head_dim, self.config.qk_pos_emb_head_dim], dim=-1
                )

                # k_no_pe: [num_tokens, n, qk_head_dim]
                # value: [num_tokens, n, v_head_dim]
                k_no_pe, value = torch.split(
                    kv, [self.config.qk_head_dim, self.config.v_head_dim], dim=-1
                )

                # q_pos_emb: [num_tokens, n, qk_pos_emb_head_dim]
                q_pos_emb = apply_rotary_pos_emb(
                    q_pos_emb,
                    rotary_pos_emb,
                    config=self.config,
                    cu_seqlens=cu_seqlens_q,
                    mscale=mscale,
                    cp_group=runtime_cp_group,
                    mla_rotary_interleaved=True,
                    max_seqlen=rope_freqs_max_seqlen,
                )
                # k_pos_emb:[num_tokens, 1, qk_pos_emb_head_dim]
                k_pos_emb = apply_rotary_pos_emb(
                    k_pos_emb,
                    rotary_pos_emb,
                    config=self.config,
                    cu_seqlens=cu_seqlens_kv,
                    mscale=mscale,
                    cp_group=runtime_cp_group,
                    mla_rotary_interleaved=True,
                    max_seqlen=rope_freqs_max_seqlen,
                )

                # query: [num_tokens, n, (qk_head_dim + v_head_dim)]
                query = torch.cat([q_no_pe, q_pos_emb], dim=-1)

                # key: [num_tokens, n, (qk_head_dim + v_head_dim)]
                if k_pos_emb.ndim == 4:
                    k_pos_emb = k_pos_emb.expand(-1, -1, self.num_attention_heads_per_partition, -1)
                else:
                    assert k_pos_emb.ndim == 3
                    k_pos_emb = k_pos_emb.expand(-1, self.num_attention_heads_per_partition, -1)
                key = torch.cat([k_no_pe, k_pos_emb], dim=-1)

            if not use_fused_q_uproj:
                query = query.contiguous()
                key = key.contiguous()
                value = value.contiguous()

            return query, key, value

        if self.recompute_up_proj:
            quantization = self.config.fp8 or self.config.fp4
            self.qkv_up_checkpoint = tensor_parallel.CheckpointWithoutOutput(fp8=quantization)
            query, key, value = self.qkv_up_checkpoint.checkpoint(
                qkv_up_proj_and_rope_apply, q_compressed, kv_compressed, k_pos_emb, rotary_pos_emb
            )
        else:
            if self.cache_mla_latents:
                assert (
                    inference_context and not inference_context.is_static_batching()
                ), "Caching MLA latents only works with dynamic backend inference"
                query, key, value = qkv_up_proj_and_rope_apply_for_cached_latent_kv(
                    q_compressed, kv_compressed, k_pos_emb, rotary_pos_emb
                )
            else:
                query, key, value = qkv_up_proj_and_rope_apply(
                    q_compressed, kv_compressed, k_pos_emb, rotary_pos_emb
                )

        return query, key, value, q_compressed, kv_compressed

    def up_project_whole_latents(self, latents: torch.Tensor) -> torch.Tensor:
        """Up-project KV latents that every TP rank holds in full to this rank's heads.

        With cached latents, each TP rank holds the normalized latent of every token: the latent
        KV cache stores them so, and get_query_key_value_tensors gathers them along the sequence
        under sequence parallelism. Their up-projection is a local GEMM on this rank's column
        shard of the KV up-projection weight, whatever module linear_kv_up_proj_linear is; running
        that module could all-gather its input along the sequence first. As in the absorbed decode
        path (up_k_weight, up_v_weight), the GEMM runs in high precision: quantized (FP8 or MXFP8)
        weight storage is dequantized, and the latents are not quantized.

        Use it wherever such latents are up-projected without absorption, such as the latent
        cache in prefill and mixed steps.

        Args:
            latents: [..., kv_lora_rank] normalized KV latents, the same on every TP rank.

        Returns:
            [..., num_attention_heads_per_partition * (qk_head_dim + v_head_dim)]: for each head
            of this rank, the key without its RoPE part followed by the value.
        """
        weight = self.linear_kv_up_proj_linear.weight
        if HAVE_TE and isinstance(weight, QuantizedTensor):
            weight = weight.dequantize()
        return F.linear(latents, weight)

    def uncompress_kv_from_cache(self, kv_cached):
        """
        Take a compressed kv and uncompress them
        """
        kv_compressed, k_pos_emb = torch.split(
            kv_cached, [self.config.kv_lora_rank, self.config.qk_pos_emb_head_dim], dim=-1
        )

        # The cache holds every token's latent on each TP rank.
        kv = self.up_project_whole_latents(kv_compressed)

        kv = kv.view(
            *kv.size()[:-1],
            self.num_attention_heads_per_partition,
            self.config.qk_head_dim + self.config.v_head_dim,
        )

        k_no_pe, value = torch.split(kv, [self.config.qk_head_dim, self.config.v_head_dim], dim=-1)

        # Add head dimension
        k_pos_emb = k_pos_emb.unsqueeze(-2)
        k_pos_emb = k_pos_emb.expand(-1, -1, self.num_attention_heads_per_partition, -1)

        key = torch.cat([k_no_pe, k_pos_emb], dim=-1)
        return key, value

    def prepare_for_absorption(self):
        """Prepare the model for absorption optimization in MLA (Multi-Latent Attention).

        This method sets up the necessary components for the absorption technique, which
        optimizes memory during inference by caching compressed KV latents instead
        of full KV states. The absorption technique allows efficient decode-only operations
        by pre-computing certain matrix multiplications.

        Note (Peter): Right now we are not doing true absorption. We will add this support
        at a later time.

        The method performs the following operations:
        1. Splits the fused layernorm + linear layer (linear_kv_up_proj) into separate
        components.
        2. Extracts and stores the up-projection weights for K and V separately, which
        are used during the absorption process
        3. Replaces the identity kv_layernorm with the actual layernorm from the split
        4. Stores the linear component separately for uncompressing KV cache during
        prefill/mixed stages

        This is a one-time setup that should only be called once at initialization when
        cache_mla_latents is enabled.
        """
        # We should only have to call to set once at start
        if not hasattr(self, "up_k_weight"):
            with torch.no_grad():
                linear_kv_up_proj_norm, linear_kv_up_proj_linear = (
                    split_te_layernorm_column_parallel_linear(
                        self.linear_kv_up_proj, self.config, None, self.linear_kv_up_proj.tp_group
                    )
                )

                # Note: When caching latents we overide the kv_layernorm
                # which was an identity before because in the is path
                # we unfused the linear_kv_up_proj
                self.kv_layernorm = linear_kv_up_proj_norm

                # This is used in absorption when we are
                # uncompressing the KV cache in prefill/mixed stages
                self.linear_kv_up_proj_linear = linear_kv_up_proj_linear

                kv_up_weight = (
                    self.linear_kv_up_proj.weight
                )  # [num_heads * (qk_head_dim + v_head_dim), kv_lora_rank]
                kv_up_weight = kv_up_weight.view(
                    self.num_attention_heads_per_partition,
                    self.config.qk_head_dim + self.config.v_head_dim,
                    self.config.kv_lora_rank,
                )
                # Split into K and V up-projection weights. These are used for absorption
                self.up_k_weight = kv_up_weight[
                    :, : self.config.qk_head_dim, :
                ]  # [num_heads, qk_head_dim, kv_lora_rank]
                self.up_v_weight = kv_up_weight[
                    :, self.config.qk_head_dim :, :
                ]  # [num_heads, v_head_dim, kv_lora_rank]

                # We delete the original linear_kv_up_proj as we do not
                # need it for the absorbed path.
                del self.linear_kv_up_proj

    def backward_dw(self) -> NoReturn:
        """Execute weight gradient computation"""
        self._backward_kv_proj()
        self._backward_q_proj()
        if self.linear_gate is not None:
            self.linear_gate.backward_dw()
        # For the 'dsa' experimental variant core_attention is DSAttention, whose
        # indexer linears defer their wgrads under delay_wgrad_compute and need an
        # explicit flush. For standard MLA the core is TEDotProductAttention, which
        # owns no linears and defines no backward_dw — hence the guard.
        core_attention_backward_dw = getattr(self.core_attention, "backward_dw", None)
        if core_attention_backward_dw is not None:
            core_attention_backward_dw()
        self._backward_output_proj()

    def _backward_kv_proj(self):
        """Computes weight gradients of KV projection layers"""
        self.linear_kv_up_proj.backward_dw()
        self.linear_kv_down_proj.backward_dw()

    def _backward_q_proj(self):
        """Computes weight gradients of Q projection layers"""
        if self.config.q_lora_rank is None:
            self.linear_q_proj.backward_dw()
        else:
            self.linear_q_down_proj.backward_dw()
            self.linear_q_up_proj.backward_dw()

    def _backward_output_proj(self):
        """Computes weight gradients of output projection layer"""
        self.linear_proj.backward_dw()

    def set_for_recompute_input_layernorm(self):
        """Set the attention layer for recompute input_layernorm. Only needed for fp8/fp4."""
        if self.config.q_lora_rank is not None:
            set_save_original_input(self.linear_q_down_proj)
        set_save_original_input(self.linear_kv_down_proj)

    def clip_qk(self):
        """
        QK Clipping is a technique to clip the query and key attention logits to prevent the
        attention logits from exploding. Per MuonClip usage, we update the weight by calling this
        function after Muon optimizer step.
        """

        if not self.config.qk_clip:
            raise ValueError("qk_clip option needs to be enabled")

        if self.core_attention.current_max_attn_logits is None:
            raise ValueError("current_max_attn_logits is None")

        # Check if we're in absorption mode
        if self.cache_mla_latents and not hasattr(self, 'linear_kv_up_proj'):
            raise ValueError(
                "qk_clip is not supported when cache_mla_latents is enabled and absorption is "
                "active. The linear_kv_up_proj layer has been deleted during absorption "
                "preparation."
            )

        assert self.core_attention.current_max_attn_logits.shape == (
            self.num_attention_heads_per_partition,
        ), f"current_max_attn_logits shape is not ({self.num_attention_heads_per_partition}, ) \
                    but {self.core_attention.current_max_attn_logits.shape}"

        # only update the weight if any head has
        # current_max_attn_logits > qk_clip_threshold
        if torch.any(self.core_attention.current_max_attn_logits > self.config.qk_clip_threshold):
            # Use num_attention_heads_per_partition for tensor parallel scenarios

            # qk_clip_balancing_eta (n, 1, 1)
            assert self.core_attention.current_max_attn_logits.shape == (
                self.num_attention_heads_per_partition,
            ), f"current_max_attn_logits shape is not ({self.num_attention_heads_per_partition},) \
                but {self.core_attention.current_max_attn_logits.shape}"
            self.qk_clip_balancing_eta = torch.clamp(
                self.config.qk_clip_threshold / self.core_attention.current_max_attn_logits, max=1.0
            ).view(self.num_attention_heads_per_partition, 1, 1)
            assert torch.all(self.qk_clip_balancing_eta <= 1.0)

            # Update q side weight, keep qk_pos_emb_head_dim side weight unchanged
            if self.config.q_lora_rank is None:
                q_proj_weight = self.linear_q_proj.weight
            else:
                q_proj_weight = self.linear_q_up_proj.weight

            # Handle different weight access patterns (main_param vs direct access)
            if hasattr(q_proj_weight, 'main_param'):
                q_proj_weight.main_param.data.copy_(
                    self._clip_q_proj_weight(q_proj_weight.main_param.data)
                )
            q_proj_weight.data.copy_(self._clip_q_proj_weight(q_proj_weight.data))

            # Update k side weight, keep v side weight unchanged
            kv_proj_weight = self.linear_kv_up_proj.weight

            # Handle different weight access patterns
            if hasattr(kv_proj_weight, 'main_param'):
                kv_proj_weight.main_param.data.copy_(
                    self._clip_kv_proj_weight(kv_proj_weight.main_param.data)
                )
            kv_proj_weight.data.copy_(self._clip_kv_proj_weight(kv_proj_weight.data))

        # reset current_max_attn_logits
        self.core_attention.current_max_attn_logits = None

    def _clip_q_proj_weight(self, weight):
        """Clip q_proj_weight"""
        # Reshape to (n, a + b, -1)
        weight_reshaped = weight.view(
            self.num_attention_heads_per_partition,
            self.config.qk_head_dim + self.config.qk_pos_emb_head_dim,
            -1,
        )

        # Split into qk_head_dim and qk_pos_emb_head_dim parts: (n, a, -1) and (n, b, -1)
        weight_q_nope = weight_reshaped[:, : self.config.qk_head_dim, :]
        weight_q_pe = weight_reshaped[:, self.config.qk_head_dim :, :]

        # Clipping
        weight_q_nope.mul_(torch.pow(self.qk_clip_balancing_eta, self.config.qk_clip_alpha))
        weight_q_pe.mul_(self.qk_clip_balancing_eta)

        # Concatenate back and reshape to original shape
        weight_q_updated = torch.cat([weight_q_nope, weight_q_pe], dim=1)
        weight_q_updated = weight_q_updated.view(
            self.num_attention_heads_per_partition
            * (self.config.qk_head_dim + self.config.qk_pos_emb_head_dim),
            -1,
        )

        return weight_q_updated

    def _clip_kv_proj_weight(self, weight):
        """Clip kv_proj_weight"""
        # shape: (n, qk_head_dim + v_head_dim, kv_lora_rank)
        weight_reshaped = weight.view(
            self.num_attention_heads_per_partition,
            self.config.qk_head_dim + self.config.v_head_dim,
            -1,
        )

        # Split into qk_head_dim and v_head_dim parts: (n, a, -1) and (n, b, -1)
        weight_k = weight_reshaped[:, : self.config.qk_head_dim, :]
        weight_v = weight_reshaped[:, self.config.qk_head_dim :, :]

        # Clipping
        weight_k.mul_(torch.pow(self.qk_clip_balancing_eta, 1 - self.config.qk_clip_alpha))

        # Concatenate back and reshape to original shape
        weight_kv_updated = torch.cat([weight_k, weight_v], dim=1)
        weight_kv_updated = weight_kv_updated.view(
            self.num_attention_heads_per_partition
            * (self.config.qk_head_dim + self.config.v_head_dim),
            -1,
        )

        return weight_kv_updated


class FusedMLASelfAttention(MLASelfAttention):
    """MLA self-attention with fused q/kv down projection."""

    def __init__(
        self,
        config: MLATransformerConfig,
        submodules: MLASelfAttentionSubmodules,
        layer_number: int,
        attn_mask_type=AttnMaskType.padding,
        cp_comm_type: Optional[str] = None,
        pg_collection: Optional[ProcessGroupCollection] = None,
        is_mtp_layer: bool = False,
        pp_layer_offset: Optional[int] = None,
        name: str | None = None,
    ):
        if pg_collection is None:
            warn_global_process_group_fallback(type(self).__name__)
            pg_collection = ProcessGroupCollection.use_mpu_process_groups()

        MultiLatentAttention.__init__(
            self,
            config=config,
            submodules=submodules,
            layer_number=layer_number,
            attn_mask_type=attn_mask_type,
            attention_type="self",
            cp_comm_type=cp_comm_type,
            pg_collection=pg_collection,
            is_mtp_layer=is_mtp_layer,
            pp_layer_offset=pp_layer_offset,
            name=name,
        )

        assert self.config.q_lora_rank is not None, (
            "FusedMLASelfAttention requires q_lora_rank to be set; "
            "fallback to MLASelfAttention for q_lora_rank=None."
        )
        # Resolve which linear class to use for Q and KV up projections,
        # based on QK-norm selection.
        layer_classes = self._resolve_qk_norm_config(submodules)

        qkv_down_proj_kwargs = {}
        if submodules.linear_qkv_down_proj in [TELinear]:
            qkv_down_proj_kwargs['parallel_mode'] = 'duplicated'
        elif submodules.linear_qkv_down_proj in [
            Linear,
            TEColumnParallelLinear,
            ColumnParallelLinear,
            TELayerNormColumnParallelLinear,
        ]:
            qkv_down_proj_kwargs['gather_output'] = False
        else:
            raise ValueError(f"Unsupported linear_qkv_down_proj: {submodules.linear_qkv_down_proj}")

        self.linear_qkv_down_proj = build_module(
            submodules.linear_qkv_down_proj,
            self.config.hidden_size,
            self.config.q_lora_rank + self.config.kv_lora_rank + self.config.qk_pos_emb_head_dim,
            config=self.config,
            init_method=self.config.init_method,
            bias=False,
            skip_bias_add=False,
            is_expert=False,
            tp_comm_buffer_name='qkv_down_proj',
            skip_weight_param_allocation=False,
            tp_group=(
                pg_collection.tp
                if qkv_down_proj_kwargs.get('parallel_mode') != 'duplicated'
                else None
            ),
            name=(name + ".linear_qkv_down_proj") if name is not None else None,
            **qkv_down_proj_kwargs,
        )

        self.linear_q_up_proj = build_module(
            layer_classes["linear_q_up_proj"],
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
            name=(name + ".linear_q_up_proj") if name is not None else None,
        )

        self.linear_kv_up_proj = build_module(
            layer_classes["linear_kv_up_proj"],
            self.config.kv_lora_rank,
            self.config.num_attention_heads * (self.config.qk_head_dim + self.config.v_head_dim),
            config=self.config,
            init_method=self.config.init_method,
            gather_output=False,
            bias=False,
            skip_bias_add=False,
            is_expert=False,
            tp_comm_buffer_name='kv_up_proj',
            tp_group=pg_collection.tp,
            name=(name + ".linear_kv_up_proj") if name is not None else None,
        )

        self.linear_q_up_proj.weight.qkv_layout = QKVLayout.from_splits(
            self.config.num_attention_heads,
            (self.config.qk_head_dim, self.config.qk_pos_emb_head_dim),
        )
        self.linear_kv_up_proj.weight.qkv_layout = QKVLayout.from_splits(
            self.config.num_attention_heads, (self.config.qk_head_dim, self.config.v_head_dim)
        )

        self.q_layernorm = layer_classes["q_layernorm"](
            hidden_size=self.config.q_lora_rank,
            config=self.config,
            eps=self.config.attention_latent_norm_epsilon,
        )
        self.kv_layernorm = layer_classes["kv_layernorm"](
            hidden_size=self.config.kv_lora_rank,
            config=self.config,
            eps=self.config.attention_latent_norm_epsilon,
        )

    def _qkv_down_projection(self, hidden_states):
        """Fused q/kv down projection path."""
        qkv, _ = self.linear_qkv_down_proj(hidden_states)

        q_split = self.config.q_lora_rank
        kv_split = self.config.kv_lora_rank + self.config.qk_pos_emb_head_dim
        tp_size = get_pg_size(self.tp_group)
        is_tensor_parallel = tp_size > 1

        if is_tensor_parallel:
            assert q_split % tp_size == 0, (
                "q_lora_rank must be divisible by tensor model parallel size when "
                "using MLA down projection fusion"
            )
            assert kv_split % tp_size == 0, (
                "kv_lora_rank + qk_pos_emb_head_dim must be divisible by tensor model "
                "parallel size when using MLA down projection fusion"
            )
            q_split //= tp_size
            kv_split //= tp_size

        q_compressed, kv_combined = torch.split(qkv, [q_split, kv_split], dim=-1)

        if is_tensor_parallel:
            q_compressed = gather_from_tensor_model_parallel_region(q_compressed)
            if self.config.sequence_parallel:
                q_compressed = scatter_to_sequence_parallel_region(q_compressed)

        return q_compressed, kv_combined

    def backward_dw(self) -> NoReturn:
        """Execute weight gradient computation."""
        self.linear_kv_up_proj.backward_dw()
        self.linear_qkv_down_proj.backward_dw()
        self.linear_q_up_proj.backward_dw()
        self._backward_output_proj()

    def set_for_recompute_input_layernorm(self):
        """Set the attention layer for recompute input_layernorm. Only needed for fp8/fp4."""
        set_save_original_input(self.linear_qkv_down_proj)

    def sharded_state_dict(self, prefix: str = "", sharded_offsets: tuple = (), metadata=None):
        """Return a sharded state dict compatible with pre-fusion checkpoints."""
        sharded_state_dict = super().sharded_state_dict(prefix, sharded_offsets, metadata)

        def _clone_sharded_object_with_key(obj: ShardedObject, new_key: str) -> ShardedObject:
            return ShardedObject(
                key=new_key,
                data=obj.data,
                global_shape=obj.global_shape,
                global_offset=obj.global_offset,
                replica_id=obj.replica_id,
            )

        fused_prefix = f"{prefix}linear_qkv_down_proj."

        fused_extra_keys = [
            k
            for k in sharded_state_dict.keys()
            if k.startswith(fused_prefix) and "_extra_state" in k
        ]
        for fused_extra_key in fused_extra_keys:
            suffix = fused_extra_key[len(fused_prefix) :]
            q_extra_key = f"{prefix}linear_q_down_proj.{suffix}"
            kv_extra_key = f"{prefix}linear_kv_down_proj.{suffix}"
            fused_obj = sharded_state_dict.get(fused_extra_key)
            if isinstance(fused_obj, ShardedObject):
                sharded_state_dict[q_extra_key] = _clone_sharded_object_with_key(
                    fused_obj, q_extra_key
                )
                sharded_state_dict[kv_extra_key] = _clone_sharded_object_with_key(
                    fused_obj, kv_extra_key
                )
            elif fused_obj is not None:
                sharded_state_dict[q_extra_key] = fused_obj
                sharded_state_dict[kv_extra_key] = fused_obj

        for key in list(sharded_state_dict.keys()):
            suffix = key[len(fused_prefix) :] if key.startswith(fused_prefix) else ""
            if key.startswith(fused_prefix) and not suffix.startswith("layer_norm_"):
                del sharded_state_dict[key]

        fused_weight = self.linear_qkv_down_proj.weight
        total_out = (
            self.config.q_lora_rank + self.config.kv_lora_rank + self.config.qk_pos_emb_head_dim
        )
        tp_size = get_pg_size(self.tp_group)

        if fused_weight.size(0) == total_out:
            q_split = self.config.q_lora_rank
            kv_split = self.config.kv_lora_rank + self.config.qk_pos_emb_head_dim
        else:
            assert (
                self.config.q_lora_rank % tp_size == 0
            ), "q_lora_rank must be divisible by tensor-parallel size"
            assert (
                self.config.kv_lora_rank + self.config.qk_pos_emb_head_dim
            ) % tp_size == 0, (
                "kv_lora_rank + qk_pos_emb_head_dim must be divisible by tensor-parallel size"
            )
            q_split = self.config.q_lora_rank // tp_size
            kv_split = (self.config.kv_lora_rank + self.config.qk_pos_emb_head_dim) // tp_size

        if q_split + kv_split != fused_weight.size(0):
            raise ValueError(
                "Unexpected fused qkv-down weight shape: "
                f"got {tuple(fused_weight.size())}, expected dim0 {q_split + kv_split}"
            )

        q_weight, kv_weight = torch.split(fused_weight, [q_split, kv_split], dim=0)

        q_key = f"{prefix}linear_q_down_proj.weight"
        kv_key = f"{prefix}linear_kv_down_proj.weight"

        sharded_state_dict[q_key] = make_tp_sharded_tensor_for_checkpoint(
            tensor=q_weight, key=q_key, tp_axis=0, prepend_offsets=sharded_offsets
        )
        sharded_state_dict[kv_key] = make_tp_sharded_tensor_for_checkpoint(
            tensor=kv_weight, key=kv_key, tp_axis=0, prepend_offsets=sharded_offsets
        )

        return sharded_state_dict

    def _synthetic_state_dict_key_suffixes(self):
        """Return source checkpoint keys used to locate this module in a state dict."""
        return ("linear_q_down_proj.weight",)

    def _synthesize_fused_qkv_down_weight(self, state_dict, prefix):
        """Materialize fused qkv-down weight from old separate q/kv checkpoint keys."""
        q_key = f"{prefix}linear_q_down_proj.weight"
        kv_key = f"{prefix}linear_kv_down_proj.weight"
        fused_key = f"{prefix}linear_qkv_down_proj.weight"

        def _as_tensor(x):
            return x.data if hasattr(x, 'data') else x

        if fused_key not in state_dict and q_key in state_dict and kv_key in state_dict:
            q_weight = _as_tensor(state_dict[q_key])
            kv_weight = _as_tensor(state_dict[kv_key])
            state_dict[fused_key] = torch.cat([q_weight, kv_weight], dim=0)
            del state_dict[q_key]
            del state_dict[kv_key]
            state_dict.pop(f"{prefix}linear_q_down_proj.bias", None)
            state_dict.pop(f"{prefix}linear_kv_down_proj.bias", None)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        """Load state dict with automatic unfused->fused conversion."""
        self._synthesize_fused_qkv_down_weight(state_dict, prefix)
        return super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)
