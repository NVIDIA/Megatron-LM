# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.


import warnings
from dataclasses import dataclass
from functools import partial
from typing import Callable, NoReturn, Optional, Protocol, Union

import torch

from megatron.core import tensor_parallel
from megatron.core.dist_checkpointing.mapping import ShardedObject, ShardedStateDict, ShardedTensor
from megatron.core.extensions.transformer_engine import HAVE_TE
from megatron.core.models.common.embeddings import (
    RotaryEmbedding,
    YarnRotaryEmbedding,
    apply_rotary_pos_emb,
)
from megatron.core.ops.attention.csa.output_rope import OutputRopeParams
from megatron.core.ops.norm.torch_norm import LayerNormBuilder
from megatron.core.pipeline_parallel.fine_grained_activation_offload import (
    FineGrainedActivationOffloadingInterface as off_interface,
)
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.quantization.utils import is_quantization_enabled
from megatron.core.transformer.attention import Attention
from megatron.core.transformer.enums import AttnMaskType
from megatron.core.transformer.experimental_attention_variant.csa import (
    CompressedSparseAttentionBuilder,
)
from megatron.core.transformer.experimental_attention_variant.csa_utils import cp_utils
from megatron.core.transformer.experimental_attention_variant.dsa_kernels import (
    use_fused_dsa_kernels,
)
from megatron.core.transformer.spec_utils import ModuleSpec, build_module, name_kwarg_if_accepted
from megatron.core.transformer.transformer_config import MLATransformerConfig
from megatron.core.typed_torch import apply_module, not_none
from megatron.core.utils import (
    get_pg_size,
    is_te_min_version,
    make_tp_sharded_tensor_for_checkpoint,
)

try:
    from megatron.core.fusions.fused_mla_yarn_rope_apply import (
        fused_mla_rope_inplace,
        fused_mla_rope_out_of_place,
    )
except Exception:
    fused_mla_rope_inplace = None
    fused_mla_rope_out_of_place = None


if HAVE_TE:
    from megatron.core.extensions.transformer_engine import TELinear, set_save_original_input
else:
    TEColumnParallelLinear, TELinear, set_save_original_input = (None, None, None)


def _q_rms_norm_impl(q: torch.Tensor, eps: float) -> torch.Tensor:
    """RMS normalization for query tensor (no learnable weight)."""
    return q * torch.rsqrt(q.square().mean(-1, keepdim=True) + eps)


_q_rms_norm = torch.compile(_q_rms_norm_impl)
# AOTAutograd saves low-precision intermediates that inference fusion can otherwise keep in
# FP32. Preserve the eager rounding points in both graphs so toggling grad mode cannot change
# low-precision deterministic forward bytes. Keep the default compiled path unchanged.
_q_rms_norm_deterministic_compiled = torch.compile(
    _q_rms_norm_impl, options={"emulate_precision_casts": True}
)


def _q_rms_norm_deterministic(q: torch.Tensor, eps: float) -> torch.Tensor:
    """Keep query normalization independent of grad-mode compiler specialization."""
    if q.dtype == torch.float32:
        # Precision-cast emulation does not make the FP32 training/inference graphs identical
        # on all GPUs (H100 still differs). Use the same eager operator sequence in both modes;
        # the low-precision training path keeps its compiled implementation.
        return _q_rms_norm_impl(q, eps)
    return _q_rms_norm_deterministic_compiled(q, eps)


def _initialize_grouped_output_projection(
    weight: torch.Tensor, *, init_method: Callable[[torch.Tensor], None]
) -> None:
    """Initialize a grouped weight with the legacy 2D parameter layout."""
    init_method(weight.view(-1, weight.size(-1)))


def _skip_initialization(weight: torch.Tensor) -> None:
    """Leave the weight uninitialized when ``perform_initialization`` is disabled."""


class _GroupedOutputProjectionContext(Protocol):
    """State supplied by autograd and saved by the grouped projection."""

    groups: int
    x_shape: torch.Size
    needs_input_grad: tuple[bool, ...]

    @property
    def saved_tensors(self) -> tuple[torch.Tensor, ...]:
        """Return tensors stored by ``save_for_backward``."""
        ...

    def save_for_backward(self, *tensors: torch.Tensor) -> None:
        """Save tensors for the backward pass."""
        ...


class _GroupedOutputProjection(torch.autograd.Function):
    """Per-group projection ``y[..., g, :] = x[..., g, :] @ w[g].T`` without layout copies.

    Same math as ``einsum("...gd,grd->...gr")`` + reshape, but each batched GEMM reads and
    writes the token-major ``[tokens, groups, dim]`` layout through strides, so neither the
    output nor the input/weight gradients need a transpose copy.
    """

    @staticmethod
    def forward(
        ctx: _GroupedOutputProjectionContext, x: torch.Tensor, weight: torch.Tensor, groups: int
    ) -> torch.Tensor:
        """x: [s, b, groups * d]; weight: [groups * r, d]. Returns [s, b, groups * r]."""
        x3 = x.reshape(-1, groups, x.size(-1) // groups)
        w3 = weight.view(groups, -1, x3.size(-1))
        y = x.new_empty(x3.size(0), groups, w3.size(1))
        torch.bmm(x3.transpose(0, 1), w3.transpose(1, 2), out=y.transpose(0, 1))
        ctx.save_for_backward(x3, weight)
        ctx.groups = groups
        ctx.x_shape = x.shape
        return y.view(*x.shape[:-1], -1)

    @staticmethod
    def backward(
        ctx: _GroupedOutputProjectionContext, grad_y: torch.Tensor
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, None]:
        """Writes both gradients straight into contiguous buffers."""
        x3, weight = ctx.saved_tensors
        groups = ctx.groups
        w3 = weight.view(groups, -1, x3.size(-1))
        gy = grad_y.reshape(x3.size(0), groups, w3.size(1)).transpose(0, 1)
        grad_x = grad_w = None
        if ctx.needs_input_grad[0]:
            grad_x = x3.new_empty(x3.shape)
            torch.bmm(gy, w3, out=grad_x.transpose(0, 1))
            grad_x = grad_x.view(ctx.x_shape)
        if ctx.needs_input_grad[1]:
            grad_w = weight.new_empty(weight.shape)
            torch.bmm(gy.transpose(1, 2), x3.transpose(0, 1), out=grad_w.view(w3.shape))
        return grad_x, grad_w, None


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
        use_compressed_yarn = compress_ratio > 1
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
            **name_kwarg_if_accepted(
                submodules.core_attention, (name + ".core_attention") if name is not None else None
            ),
        )

        # Output.
        self.output_projection_local_groups = self.config.output_projection_groups
        assert (
            self.query_projection_size % self.config.output_projection_groups == 0
        ), "num_attention_heads * v_head_dim must be divisible by output_projection_groups"
        group_proj_in_size = self.query_projection_size // self.config.output_projection_groups
        device = (
            torch.device("cpu")
            if self.config.use_cpu_initialization
            else torch.device("cuda", torch.cuda.current_device())
        )
        self._uses_te_batched_linear = submodules.linear_o_group_proj is not None
        if not self._uses_te_batched_linear:
            warnings.warn(
                "transformer_engine.pytorch.ops.BatchedLinear is unavailable. Please upgrade "
                "Transformer Engine to avoid a performance regression; "
                "DSv4HybridAttention.linear_o_group_proj is falling back to PyTorch batched GEMMs.",
                stacklevel=2,
            )
            group_proj_out_size = (
                self.config.output_projection_groups * self.config.output_projection_lora_rank
            )
            linear_o_group_proj = torch.empty(
                group_proj_out_size,
                group_proj_in_size,
                device=device,
                dtype=self.config.params_dtype,
            )
            if self.config.perform_initialization:
                self.config.init_method(linear_o_group_proj)
            self.linear_o_group_proj = torch.nn.Parameter(linear_o_group_proj)
        else:
            self.linear_o_group_proj = build_module(
                submodules.linear_o_group_proj,
                self.output_projection_local_groups,
                group_proj_in_size,
                self.config.output_projection_lora_rank,
                input_batch_dim=-2,
                device=device,
                dtype=self.config.params_dtype,
                bias=False,
                accumulate_into_main_grad=self.config.gradient_accumulation_fusion,
                init_method=(
                    partial(
                        _initialize_grouped_output_projection, init_method=self.config.init_method
                    )
                    if self.config.perform_initialization
                    else _skip_initialization
                ),
                name=(name + ".linear_o_group_proj") if name is not None else None,
            )
            expected_weight_shape = (
                self.output_projection_local_groups * self.config.output_projection_lora_rank,
                group_proj_in_size,
            )
            if tuple(self.linear_o_group_proj.weight.shape) != expected_weight_shape:
                raise ValueError(
                    "DSv4 grouped projection must expose its legacy 2D optimizer parameter; "
                    "use the TEBatchedLinear adapter instead of a bare TE BatchedLinear."
                )
            set_save_original_input(self.linear_o_group_proj)
            self._register_state_dict_hook(self._linear_o_group_proj_state_dict_hook)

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

    @property
    def _linear_o_group_proj_weight(self) -> torch.nn.Parameter:
        """Return the grouped output-projection weight from either implementation."""
        if self._uses_te_batched_linear:
            return self.linear_o_group_proj.weight
        return self.linear_o_group_proj

    @property
    def _linear_o_group_proj_checkpoint_shape(self) -> tuple[int, int]:
        """Legacy 2D checkpoint shape for the grouped output projection."""
        return (
            self.output_projection_local_groups * self.config.output_projection_lora_rank,
            self._linear_o_group_proj_weight.size(-1),
        )

    def _linear_o_group_proj_state_dict_hook(
        self, module, state_dict, prefix, local_metadata
    ) -> None:
        """Serialize the TE grouped output projection in its legacy 2D layout."""
        assert module is self
        checkpoint_key = f"{prefix}linear_o_group_proj"
        runtime_key = f"{checkpoint_key}.weight"
        state_dict[checkpoint_key] = state_dict.pop(runtime_key).reshape(
            self._linear_o_group_proj_checkpoint_shape
        )
        state_dict.pop(f"{prefix}linear_o_group_proj._extra_state", None)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        """Restore the legacy matrix-shaped grouped projection parameter."""
        if self._uses_te_batched_linear:
            checkpoint_key = f"{prefix}linear_o_group_proj"
            runtime_key = f"{checkpoint_key}.weight"
            if checkpoint_key in state_dict:
                checkpoint_weight = state_dict.pop(checkpoint_key)
                state_dict.setdefault(runtime_key, checkpoint_weight)
            checkpoint_weight = state_dict.get(runtime_key)
            if (
                isinstance(checkpoint_weight, torch.Tensor)
                and tuple(checkpoint_weight.shape) == self._linear_o_group_proj_checkpoint_shape
            ):
                state_dict[runtime_key] = checkpoint_weight.reshape(
                    self._linear_o_group_proj_weight.shape
                )
            state_dict.setdefault(f"{prefix}linear_o_group_proj._extra_state", None)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def sharded_state_dict(
        self, prefix: str = "", sharded_offsets: tuple = (), metadata: Optional[dict] = None
    ) -> ShardedStateDict:
        """Keep the legacy grouped-projection key for model and optimizer checkpoints."""
        sharded_state_dict = super().sharded_state_dict(prefix, sharded_offsets, metadata)
        if not self._uses_te_batched_linear:
            return sharded_state_dict

        checkpoint_key = f"{prefix}linear_o_group_proj"
        runtime_key = f"{checkpoint_key}.weight"
        runtime_sharded_weight = sharded_state_dict.pop(runtime_key)
        sharded_state_dict.pop(f"{prefix}linear_o_group_proj._extra_state", None)
        assert isinstance(runtime_sharded_weight, ShardedTensor)
        assert len(runtime_sharded_weight.local_shape) == 2
        # The optimizer and model now share the legacy matrix layout. Keep the
        # parameter object and shard metadata intact; only its public key changes.
        runtime_sharded_weight.key = checkpoint_key
        sharded_state_dict[checkpoint_key] = runtime_sharded_weight
        return sharded_state_dict

    def _apply_linear_o_group_proj(self, input_: torch.Tensor) -> torch.Tensor:
        """Apply TE BatchedLinear when available, otherwise copy-free batched GEMMs.

        The fallback computes the legacy ``einsum("...gd,grd->...gr")`` on ``[s, b, g, d]``.
        """
        if self._uses_te_batched_linear:
            return self.linear_o_group_proj(input_)
        groups = self.output_projection_local_groups
        output = _GroupedOutputProjection.apply(
            input_.flatten(-2), self._linear_o_group_proj_weight, groups
        )
        return output.unflatten(-1, (groups, -1))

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

        boundary_hidden = None
        if use_thd_cp:
            boundary_hidden = cp_utils.exchange_cp_boundary_hidden(
                hidden_states,
                self._dsv4_compress_ratio,
                self.config.csa_window_size,
                self.pg_collection.cp,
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
        )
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
                x=hidden_states,
                qr=q_compressed,
                boundary_hidden=boundary_hidden,
                boundary_kv=boundary_kv,
                out_rope=out_rope,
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


def dsv4_attention_flops(
    config: MLATransformerConfig,
    *,
    compress_ratio: int,
    total_real_tokens_in_batch: float,
    seqlen_squared_sum_in_batch: float,
    include_backward: bool = False,
) -> float:
    """Estimate W/C/H attention, including projections, compression and indexing.

    Packed top-k saturation uses the token-weighted mean sequence length, as the
    batch aggregates do not retain individual document lengths. At CP=1 without a
    packing scheduler, the indexer backward estimate assumes SBHD. Includes FMA x2.
    """
    if compress_ratio not in (0, 4, 128):
        raise ValueError(f"Unsupported CSA compression ratio: {compress_ratio}")
    if total_real_tokens_in_batch == 0:
        return 0
    hidden = config.hidden_size
    heads = config.num_attention_heads
    # The stack config may still carry ordinary MLA's qk_head_dim default.
    head_dim = config.v_head_dim
    q_rank = config.q_lora_rank
    output_rank = config.output_projection_lora_rank
    output_groups = config.output_projection_groups
    sequence_length = seqlen_squared_sum_in_batch / total_real_tokens_in_batch
    token_term = (
        q_rank * (hidden + heads * head_dim + 1)
        + hidden * head_dim
        + head_dim
        + heads * head_dim * output_rank
        + output_groups * output_rank * hidden
        + heads * config.csa_window_size * head_dim * 2
    )
    core_term = 0
    score_flops = 0
    if compress_ratio == 128:
        token_term += hidden * head_dim * 2
        core_term += heads * head_dim / 128
    elif compress_ratio == 4:
        # Ratio-4 compression overlaps two windows.
        token_term += hidden * (2 * head_dim) * 2
        if config.csa_dense_mode:
            core_term += heads * head_dim / 4
        else:
            indexer_heads = config.dsa_indexer_n_heads
            indexer_dim = config.dsa_indexer_head_dim
            topk = min(config.dsa_indexer_topk, sequence_length // 4)
            average_compressed_keys = topk * (1 - topk * 4 / (2 * sequence_length))
            token_term += heads * average_compressed_keys * head_dim * 2
            token_term += (
                hidden * (2 * indexer_dim) * 2
                + q_rank * indexer_heads * indexer_dim
                + hidden * indexer_heads
            )
            pair_flops = 2 * indexer_heads * indexer_dim
            dense_pairs = seqlen_squared_sum_in_batch / compress_ratio
            score_flops = pair_flops * dense_pairs
            if include_backward:
                native_sbhd = (
                    config.sequence_packing_scheduler is None
                    and config.context_parallel_size == 1
                    and not use_fused_dsa_kernels(config)
                )
                # Native SBHD uses dense gradient matmuls even for a masked or zero loss.
                if native_sbhd or (config.dsa_indexer_loss_coeff or 0.0) > 0:
                    backward_pairs = (
                        total_real_tokens_in_batch * average_compressed_keys
                        if not native_sbhd and config.dsa_indexer_use_sparse_loss
                        else dense_pairs
                    )
                    score_flops += 2 * pair_flops * backward_pairs
    forward = 2 * (
        token_term * total_real_tokens_in_batch + core_term * seqlen_squared_sum_in_batch
    )
    return (3 if include_backward else 1) * forward + score_flops


class DSv4HybridSelfAttention(DSv4HybridAttention):
    """DSv4Hybrid Self-attention layer class

    Self-attention layer takes input with size [s, b, h]
    and returns output of the same size.
    """

    def estimate_flops(
        self,
        *,
        total_real_tokens_in_batch: float,
        seqlen_squared_sum_in_batch: float,
        include_backward: bool = False,
    ) -> float:
        """Estimate W/C/H attention, including projections, compression and indexing."""
        return dsv4_attention_flops(
            self.config,
            compress_ratio=self._dsv4_compress_ratio,
            total_real_tokens_in_batch=total_real_tokens_in_batch,
            seqlen_squared_sum_in_batch=seqlen_squared_sum_in_batch,
            include_backward=include_backward,
        )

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
        if submodules.linear_q_down_proj in [TELinear]:
            q_down_proj_kwargs['parallel_mode'] = 'duplicated'
        else:
            raise ValueError(f"Unsupported linear_q_down_proj: {submodules.linear_q_down_proj}")

        # mla_down_proj_fusion: one [q_lora_rank + v_head_dim, hidden] GEMM replaces
        # linear_q_down_proj and linear_kv_proj. Both read the same input, so the fused
        # projection quantizes it once and returns one dgrad instead of two summed ones.
        self._fuse_qkv_down_proj = bool(self.config.mla_down_proj_fusion)
        if self._fuse_qkv_down_proj:
            self.linear_qkv_down_proj = build_module(
                submodules.linear_q_down_proj,
                self.config.hidden_size,
                self.config.q_lora_rank + self.config.v_head_dim,
                config=self.config,
                init_method=self.config.init_method,
                bias=False,
                skip_bias_add=False,
                is_expert=False,
                tp_comm_buffer_name='qkv_down_proj',
                skip_weight_param_allocation=False,
                tp_group=None,
                name=(name + ".linear_qkv_down_proj") if name is not None else None,
                **q_down_proj_kwargs,
            )
            # Keep Muon's per-projection orthogonalization of the unfused layout: with
            # muon_split_qkv, Muon orthogonalizes the q and kv row blocks separately.
            self.linear_qkv_down_proj.weight.is_qkv = True
            self.linear_qkv_down_proj.weight.qkv_split_shapes = list(self._qkv_down_split_sizes())
        else:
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

        if not self._fuse_qkv_down_proj:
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

    #: Unfused projection names that ``linear_qkv_down_proj`` replaces, in row order.
    #: Checkpoints always use these (see ``sharded_state_dict``).
    unfused_down_proj_names = ("linear_q_down_proj", "linear_kv_proj")

    def _qkv_down_split_sizes(self) -> tuple:
        """Row sizes of the [q, kv] blocks of ``linear_qkv_down_proj``."""
        return (self.config.q_lora_rank, self.config.v_head_dim)

    def _qkv_down_projection(self, hidden_states, boundary_hidden=None):
        """Fused q/kv down projection.

        Returns ``(q_compressed, kv_projected, boundary_kv_projected)``. With THD context
        parallelism the KV projection also needs the left-boundary rows exchanged from the
        previous rank; they go through the same GEMM (so they share its quantization and
        weights) and only their KV columns are kept.
        """
        boundary_rows = 0
        projection_input = hidden_states
        if boundary_hidden is not None:
            boundary_rows = boundary_hidden.shape[0]
            projection_input = torch.cat([boundary_hidden, hidden_states], dim=0)
        qkv, _ = self.linear_qkv_down_proj(projection_input)
        q_rows, kv_rows = torch.split(qkv, list(self._qkv_down_split_sizes()), dim=-1)
        # Downstream norms / TE linears and the up-projection stash get dense tensors.
        q_compressed = q_rows[boundary_rows:].contiguous()
        kv_projected = kv_rows[boundary_rows:].contiguous()
        boundary_kv_projected = (
            kv_rows[:boundary_rows].contiguous() if boundary_hidden is not None else None
        )
        return q_compressed, kv_projected, boundary_kv_projected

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
    ):
        """
        Derives `query`, `key` and `value` tensors from `hidden_states`.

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
        # Despite their legacy names, kv_compressed / boundary_kv_compressed are the
        # inputs of the KV projection inside the up-projection function below; DSv4's
        # actual compressed KV is produced later by the CSA compressor. With the fused
        # down projection they already hold the projected KV rows.
        kv_compressed = hidden_states
        k_pos_emb = None
        if self._fuse_qkv_down_proj:
            # q_compressed: [s, b, q_lora_rank], kv_projected: [s, b, v_head_dim]
            q_compressed, kv_projected, boundary_kv_compressed = self._qkv_down_projection(
                hidden_states, boundary_hidden
            )
        else:
            # q_compressed: [s, b, q_lora_rank]
            q_compressed, _ = self.linear_q_down_proj(hidden_states)
            kv_projected = None
            boundary_kv_compressed = boundary_hidden

        if packed_seq_params is not None:
            # If sequence packing, TE expect [t, h, d] shaped qkv input.
            # In Megatron-Core, the qkv shape is [t, 1, h, d].
            # So we need to reshape qkv from [t, 1, h, d] to [t, h, d].
            q_compressed = q_compressed.squeeze(1)
            kv_compressed = kv_compressed.squeeze(1)
            if kv_projected is not None:
                kv_projected = kv_projected.squeeze(1)
            if boundary_kv_compressed is not None:
                boundary_kv_compressed = boundary_kv_compressed.squeeze(1)

        # =========================================
        # Apply norm
        # =========================================

        if self.config.q_lora_rank is not None:
            # q_compressed: [num_tokens, q_lora_rank]
            q_compressed = apply_module(self.q_layernorm)(q_compressed)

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
            q_norm = _q_rms_norm_deterministic if self.config.deterministic_mode else _q_rms_norm
            q = q_norm(q, self.config.layernorm_epsilon)

            boundary_rows = 0
            if boundary_kv_compressed is not None:
                boundary_rows = boundary_kv_compressed.shape[0]
                kv_projection_input = torch.cat([boundary_kv_compressed, kv_compressed], dim=0)
            else:
                kv_projection_input = kv_compressed

            if self._fuse_qkv_down_proj:
                # linear_qkv_down_proj already projected these rows outside this
                # (possibly recomputed) function.
                kv = kv_projection_input
            else:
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
                    query = cp_utils.apply_thd_cp_local_rope_fused(
                        q,
                        rotary_pos_cos,
                        rotary_pos_sin,
                        self.config.qk_head_dim,
                        self.config.qk_pos_emb_head_dim,
                        cu_seqlens_q,
                        global_start,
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

        # The fused down projection hands the projected KV rows to the up-projection
        # function, so mla_up_proj recompute no longer re-runs (or re-quantizes for) the
        # KV GEMM. Its stash holds those [num_tokens, v_head_dim] rows instead of an alias
        # of hidden_states.
        kv_up_input = kv_projected if self._fuse_qkv_down_proj else kv_compressed
        if self.recompute_up_proj:
            quantization = is_quantization_enabled(self.config)
            self.qkv_up_checkpoint = tensor_parallel.CheckpointWithoutOutput(fp8=quantization)
            if boundary_kv_compressed is None:
                query, key, value = self.qkv_up_checkpoint.checkpoint(
                    qkv_up_proj_and_rope_apply,
                    q_compressed,
                    kv_up_input,
                    k_pos_emb,
                    rotary_pos_emb,
                    self.pg_collection.cp,
                )
                boundary_kv = None
            else:
                query, key, value, boundary_kv = self.qkv_up_checkpoint.checkpoint(
                    qkv_up_proj_and_rope_apply,
                    q_compressed,
                    kv_up_input,
                    k_pos_emb,
                    rotary_pos_emb,
                    self.pg_collection.cp,
                    boundary_kv_compressed,
                )
        else:
            if boundary_kv_compressed is None:
                query, key, value = qkv_up_proj_and_rope_apply(
                    q_compressed, kv_up_input, k_pos_emb, rotary_pos_emb, self.pg_collection.cp
                )
                boundary_kv = None
            else:
                query, key, value, boundary_kv = qkv_up_proj_and_rope_apply(
                    q_compressed,
                    kv_up_input,
                    k_pos_emb,
                    rotary_pos_emb,
                    self.pg_collection.cp,
                    boundary_kv_compressed,
                )

        result = (query, key, value, q_compressed, kv_compressed)
        if boundary_kv is not None:
            return result + (boundary_kv,)
        return result

    def backward_dw(self) -> NoReturn:
        """Execute weight gradient computation"""
        self._backward_kv_proj()
        self._backward_q_proj()
        self.core_attention.backward_dw()
        self._backward_output_proj()

    def _backward_kv_proj(self):
        """Computes weight gradients of KV projection layers"""
        if not self._fuse_qkv_down_proj:
            # The fused projection is flushed with the Q projections.
            self.linear_kv_proj.backward_dw()

    def _backward_q_proj(self):
        """Computes weight gradients of Q projection layers"""
        if self._fuse_qkv_down_proj:
            self.linear_qkv_down_proj.backward_dw()
        else:
            self.linear_q_down_proj.backward_dw()
        self.linear_q_up_proj.backward_dw()

    def _backward_output_proj(self):
        """Computes weight gradients of output projection layer"""
        self.linear_proj.backward_dw()

    def set_for_recompute_input_layernorm(self):
        """Set the attention layer for recompute input_layernorm. Only needed for fp8/fp4."""
        if self._fuse_qkv_down_proj:
            set_save_original_input(self.linear_qkv_down_proj)
        else:
            set_save_original_input(self.linear_q_down_proj)
            set_save_original_input(self.linear_kv_proj)

    # ----- Checkpoint compatibility of the fused down projection -----
    # The fused layout is a runtime detail: distributed checkpoints keep the unfused
    # linear_q_down_proj / linear_kv_proj tensors, so fused and unfused runs load each
    # other's checkpoints (mirrors FusedMLASelfAttention).

    def sharded_state_dict(self, prefix: str = "", sharded_offsets: tuple = (), metadata=None):
        """Return a sharded state dict in the unfused q/kv down-projection layout."""
        sharded_state_dict = super().sharded_state_dict(prefix, sharded_offsets, metadata)
        if not self._fuse_qkv_down_proj:
            return sharded_state_dict

        fused_prefix = f"{prefix}linear_qkv_down_proj."
        unfused_prefixes = [f"{prefix}{name}." for name in self.unfused_down_proj_names]
        for key in [k for k in sharded_state_dict if k.startswith(fused_prefix)]:
            fused_obj = sharded_state_dict.pop(key)
            suffix = key[len(fused_prefix) :]
            if "_extra_state" not in suffix:
                continue
            # TE extra state (quantization metadata) is per module; both unfused modules
            # get a copy of the fused one.
            for unfused_prefix in unfused_prefixes:
                new_key = f"{unfused_prefix}{suffix}"
                if isinstance(fused_obj, ShardedObject):
                    sharded_state_dict[new_key] = ShardedObject(
                        key=new_key,
                        data=fused_obj.data,
                        global_shape=fused_obj.global_shape,
                        global_offset=fused_obj.global_offset,
                        replica_id=fused_obj.replica_id,
                    )
                else:
                    sharded_state_dict[new_key] = fused_obj

        fused_weight = self.linear_qkv_down_proj.weight
        split_sizes = list(self._qkv_down_split_sizes())
        if sum(split_sizes) != fused_weight.size(0):
            raise ValueError(
                "Unexpected fused qkv-down weight shape: "
                f"got {tuple(fused_weight.size())}, expected dim0 {sum(split_sizes)}"
            )
        for unfused_prefix, weight in zip(
            unfused_prefixes, torch.split(fused_weight, split_sizes, dim=0)
        ):
            key = f"{unfused_prefix}weight"
            sharded_state_dict[key] = make_tp_sharded_tensor_for_checkpoint(
                tensor=weight, key=key, tp_axis=0, prepend_offsets=sharded_offsets
            )
        return sharded_state_dict

    def _synthetic_state_dict_key_suffixes(self):
        """Return source checkpoint keys used to locate this module in a state dict."""
        if not self._fuse_qkv_down_proj:
            return ()
        return (f"{self.unfused_down_proj_names[0]}.weight",)

    def _synthesize_fused_qkv_down_weight(self, state_dict, prefix):
        """Materialize the fused qkv-down weight from unfused q/kv checkpoint keys."""
        if not self._fuse_qkv_down_proj:
            return
        q_key, kv_key = (f"{prefix}{name}.weight" for name in self.unfused_down_proj_names)
        fused_key = f"{prefix}linear_qkv_down_proj.weight"
        if fused_key in state_dict or q_key not in state_dict or kv_key not in state_dict:
            return

        def _as_tensor(x):
            return x.data if hasattr(x, 'data') else x

        state_dict[fused_key] = torch.cat(
            [_as_tensor(state_dict.pop(q_key)), _as_tensor(state_dict.pop(kv_key))], dim=0
        )
        for name in self.unfused_down_proj_names:
            state_dict.pop(f"{prefix}{name}.bias", None)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        """Load state dict with automatic unfused->fused down-projection conversion."""
        self._synthesize_fused_qkv_down_weight(state_dict, prefix)
        return super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)
