# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.


import warnings
from dataclasses import dataclass
from functools import partial
from typing import Callable, NoReturn, Optional, Protocol, Union

import torch

from megatron.core import tensor_parallel
from megatron.core.dist_checkpointing.mapping import (
    ReplicaId,
    ShardedStateDict,
    ShardedTensor,
    ShardedTensorFactory,
)
from megatron.core.extensions.transformer_engine import HAVE_TE
from megatron.core.fusions.fused_mla_yarn_rope_apply import fused_mla_rope_inplace
from megatron.core.models.common.embeddings import (
    RotaryEmbedding,
    YarnRotaryEmbedding,
    apply_rotary_pos_emb,
)
from megatron.core.ops.norm.torch_norm import LayerNormBuilder
from megatron.core.packed_seq_params import resolve_cp_group
from megatron.core.pipeline_parallel.fine_grained_activation_offload import (
    FineGrainedActivationOffloadingInterface as off_interface,
)
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer.attention import Attention, QKVLayout
from megatron.core.transformer.enums import AttnMaskType
from megatron.core.transformer.experimental_attention_variant.csa import _build_csa_submodule
from megatron.core.transformer.experimental_attention_variant.csa_utils import cp_utils
from megatron.core.transformer.experimental_attention_variant.dsa_kernels import (
    use_fused_dsa_kernels,
)
from megatron.core.transformer.spec_utils import ModuleSpec, build_module
from megatron.core.transformer.transformer_config import MLATransformerConfig
from megatron.core.typed_torch import apply_module
from megatron.core.utils import get_pg_size, is_te_min_version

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


def _kv_projection_alignment(projection: torch.nn.Module) -> int:
    """Resolve the actual KV linear's quantization, including TE per-module overrides."""
    if not HAVE_TE:
        return 1
    from megatron.core.enums import Fp4Recipe, Fp8Recipe
    from megatron.core.extensions.transformer_engine import (
        FP8GlobalStateManager,
        _get_fp8_autocast_recipe_for_quant_params,
    )
    from megatron.core.fp4_utils import get_fp4_align_size
    from megatron.core.fp8_utils import get_fp8_align_size

    override = _get_fp8_autocast_recipe_for_quant_params(
        getattr(projection, "te_quant_params", None), projection.training
    )
    if override is not None:
        if override.fp4_quantization_recipe is not None:
            return get_fp4_align_size(override.fp4_quantization_recipe)
        if override.fp8_quantization_recipe is not None:
            return get_fp8_align_size(override.fp8_quantization_recipe)
        return 1
    if not FP8GlobalStateManager.is_fp8_enabled():
        return 1
    recipe = FP8GlobalStateManager.get_fp8_recipe()
    if recipe.nvfp4():
        return get_fp4_align_size(Fp4Recipe.nvfp4)
    return get_fp8_align_size(Fp8Recipe.mxfp8 if recipe.mxfp8() else Fp8Recipe.tensorwise)


def _project_zigzag_kv(
    projection: torch.nn.Module, halo: torch.Tensor, local: torch.Tensor
) -> torch.Tensor:
    """Project packed THD rows, excluding any GEMM padding from normalization and RoPE."""
    # The scheduler aligns local rows, but each rank receives a different halo length.
    # Concatenate only once. The slice's backward supplies zero cotangents for padding.
    rows = halo.shape[0] + local.shape[0]
    padding = -rows % _kv_projection_alignment(projection)
    parts = [halo, local]
    if padding:
        parts.append(local.new_zeros((padding, local.shape[-1])))
    kv, _ = projection(torch.cat(parts, dim=0))
    return kv[:rows] if padding else kv


def _thd_physical_cu_seqlens(packed_seq_params) -> torch.Tensor:
    """Padded THD cumulative lengths when present, else the real ones (the CP row domain)."""
    if packed_seq_params.cu_seqlens_q_padded is not None:
        return packed_seq_params.cu_seqlens_q_padded
    return packed_seq_params.cu_seqlens_q


def _uses_dsv4_zigzag_cp(config, packed_seq_params) -> bool:
    """Whether a THD CP microbatch takes the zigzag DSv4 path; reject mismatched metadata.

    The contiguous partition is the default. The zigzag partition needs the
    ``dsv4_cp_zigzag`` opt-in, and an opted-in config must receive zigzag rows.
    """
    mode = packed_seq_params.cp_partition_mode
    if not getattr(config, "dsv4_cp_zigzag", False):
        if mode != "contiguous":
            raise ValueError("DSv4 THD CP requires a contiguous CP partition.")
        return False
    if mode != "zigzag":
        raise ValueError("dsv4_cp_zigzag=True requires cp_partition_mode='zigzag'.")
    return True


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
    core_attention: Union[ModuleSpec, type] = None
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
            pg_collection=pg_collection,
            cp_comm_type=cp_comm_type,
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

        # Per-layer compress ratio. When set explicitly (e.g. hybrid 'C'/'H' layer symbols
        # pass compress_ratio=4/128 via the spec), use it directly; otherwise fall back to the
        # per-(global)-layer csa_compress_ratios array (GPT-parity / array-driven path).
        _ratio_idx = self.config.num_layers + layer_number - 1 if is_mtp_layer else layer_number - 1
        if compress_ratio is None:
            compress_ratio = getattr(self.config, "compress_ratio", None)
        if compress_ratio is None:
            if _ratio_idx >= len(self.config.csa_compress_ratios):
                layer_kind = "MTP" if is_mtp_layer else "decoder"
                raise ValueError(
                    "csa_compress_ratios does not contain an entry for "
                    f"{layer_kind} layer {layer_number}: index {_ratio_idx} requires at least "
                    f"{_ratio_idx + 1} entries, got {len(self.config.csa_compress_ratios)}."
                )
            compress_ratio = self.config.csa_compress_ratios[_ratio_idx]
        # compress_ratio == 0 is a sliding-window-only layer (the 'W' symbol): no compressor /
        # no top-k indexer (see CompressedSparseAttention) AND standard (non-YARN) rope.
        use_compressed_yarn = compress_ratio > 1
        self._dsv4_compress_ratio = compress_ratio
        self._dsv4_uses_yarn_rope = use_compressed_yarn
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

        core_attn_extra_kwargs = {
            "rotary_pos_emb": self.rotary_pos_emb,
            "compress_ratio": compress_ratio,
            "is_mtp_layer": is_mtp_layer,
            "name": (name + ".core_attention") if name is not None else None,
        }
        self.core_attention = _build_csa_submodule(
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

        # Output.
        self.o_local_groups = self.config.o_groups
        self.output_projection_local_groups = self.o_local_groups
        assert (
            self.query_projection_size % self.config.o_groups == 0
        ), "num_attention_heads * v_head_dim must be divisible by o_groups"
        group_proj_in_size = self.query_projection_size // self.config.o_groups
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
            group_proj_out_size = self.config.o_groups * self.config.o_lora_rank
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
                self.o_local_groups,
                group_proj_in_size,
                self.config.o_lora_rank,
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
            set_save_original_input(self.linear_o_group_proj)
            # TE owns a [groups, rank, input] parameter, but Muon must still
            # orthogonalize the same complete matrix as the legacy einsum path.
            self.linear_o_group_proj.weight.muon_matrix_shape = (
                self._linear_o_group_proj_checkpoint_shape
            )
            self._register_state_dict_hook(self._linear_o_group_proj_state_dict_hook)

        linear_proj_in_size = self.config.o_groups * self.config.o_lora_rank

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

    def _apply(self, fn, recurse=True):
        """Restore matrix metadata that TE quantized tensor conversions can drop."""
        result = super()._apply(fn, recurse=recurse)
        if self._uses_te_batched_linear:
            self.linear_o_group_proj.weight.muon_matrix_shape = (
                self._linear_o_group_proj_checkpoint_shape
            )
        return result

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
            self.o_local_groups * self.config.o_lora_rank,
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
        """Map legacy 2D grouped projection weights into TE's 3D layout."""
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
        """Map TE's 3D grouped weight to the legacy 2D dist-checkpoint layout."""
        sharded_state_dict = super().sharded_state_dict(prefix, sharded_offsets, metadata)
        if not self._uses_te_batched_linear:
            return sharded_state_dict

        checkpoint_key = f"{prefix}linear_o_group_proj"
        runtime_key = f"{checkpoint_key}.weight"
        runtime_sharded_weight = sharded_state_dict.pop(runtime_key)
        sharded_state_dict.pop(f"{prefix}linear_o_group_proj._extra_state", None)
        assert isinstance(runtime_sharded_weight, ShardedTensor)
        runtime_shape = runtime_sharded_weight.local_shape
        assert len(runtime_shape) == 3, runtime_shape
        local_groups, local_rank, local_in_features = runtime_shape
        checkpoint_shape = (local_groups * local_rank, local_in_features)

        # TP is fixed at one for DSv4. The only possible parameter sharding is
        # FSDP along the group axis, which becomes axis 0 in the legacy layout.
        group_axis = len(sharded_offsets)
        assert runtime_sharded_weight.prepend_axis_num == group_axis
        assert runtime_sharded_weight.axis_fragmentations is not None
        group_fragmentation = runtime_sharded_weight.axis_fragmentations[group_axis]
        group_offset = runtime_sharded_weight.global_offset[group_axis]
        group_rank, remainder = divmod(group_offset, local_groups)
        assert remainder == 0
        checkpoint_group_offset = (group_axis, group_rank, group_fragmentation)

        @torch.no_grad()
        def build_fn(
            key: str, tensor: torch.Tensor, replica_id: ReplicaId, flattened_range: Optional[slice]
        ) -> ShardedTensor:
            if flattened_range is not None:
                raise ValueError(
                    "DSv4 grouped output projection does not support the deprecated "
                    "fully_sharded_model_space optimizer checkpoint format"
                )
            return ShardedTensor.from_rank_offsets(
                key,
                tensor.reshape(checkpoint_shape),
                *sharded_offsets,
                checkpoint_group_offset,
                replica_id=replica_id,
                prepend_axis_num=len(sharded_offsets),
            )

        def merge_fn(checkpoint_tensor: torch.Tensor) -> torch.Tensor:
            return checkpoint_tensor.reshape(runtime_shape)

        runtime_weight = runtime_sharded_weight.data
        assert runtime_weight is not None
        sharded_state_dict[checkpoint_key] = ShardedTensorFactory(
            checkpoint_key, runtime_weight, build_fn, merge_fn, runtime_sharded_weight.replica_id
        )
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

    def _post_o_group_proj(
        self, attn_out: torch.Tensor, q_compressed: torch.Tensor
    ) -> torch.Tensor:
        """Hook between the grouped output projection and ``linear_proj``.

        Runs after the grouped output projection (wo_a, ``linear_o_group_proj``) and before
        ``linear_proj`` (wo_b). The default returns ``attn_out`` unchanged, which leaves the
        forward pass, the backward pass and the state dict bitwise unchanged. A subclass can
        override it, for example to gate ``attn_out`` with a projection of ``q_compressed``.
        DSv4 attention asserts a tensor-parallel size of 1, so the widths below are global.

        Args:
            attn_out: Grouped output projection result in
                ``[s, b, output_projection_groups * output_projection_lora_rank]`` layout,
                or ``[t, 1, output_projection_groups * output_projection_lora_rank]`` for
                packed THD input.
            q_compressed: ``q_layernorm`` output, reshaped to the leading dims of
                ``attn_out``: ``[s, b, q_lora_rank]``, or ``[t, 1, q_lora_rank]`` for packed
                THD input.

        Returns:
            A tensor with the shape and dtype of ``attn_out``. It becomes the ``linear_proj``
            input.

        Note:
            This hook runs before the ``attn_proj`` fine-grained activation offload group,
            whose input (the tensor returned here) is force-released after it is offloaded.
            An override must therefore not save the returned tensor, or a tensor that shares
            its storage, for backward. An override that builds Transformer Engine linears
            under ``delay_wgrad_compute`` must also override ``backward_dw`` so that their
            weight gradients are computed.
        """
        return attn_out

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

        # Select this microbatch's dynamic CP group. QKV captures it explicitly
        # for recompute; the rest of this forward reads it from pg_collection.
        # Restore the static group before returning.
        _orig_cp_group = self.pg_collection.cp
        cp_group = resolve_cp_group(_orig_cp_group, packed_seq_params)

        cp_size = cp_group.size()
        qkv_format = packed_seq_params.qkv_format if packed_seq_params is not None else None
        if cp_size > 1 and qkv_format != 'thd':
            raise ValueError("DSv4 Hybrid with CP requires qkv_format='thd'.")
        use_thd_cp = cp_size > 1 and qkv_format == 'thd'
        use_zigzag_cp = use_thd_cp and _uses_dsv4_zigzag_cp(self.config, packed_seq_params)
        self.pg_collection.cp = cp_group

        boundary_hidden = None
        zigzag_cp_layout = None
        if use_zigzag_cp:
            # Rows are MCore's per-sequence zigzag chunks r and 2*CP-1-r. The layout is
            # built once per microbatch and shared with CSA and the other layers.
            zigzag_cp_layout = cp_utils.get_dsv4_zigzag_cp_layout(
                packed_seq_params,
                _thd_physical_cu_seqlens(packed_seq_params),
                cp_group,
                hidden_states.shape[0],
                self._dsv4_compress_ratio,
                self.config.csa_window_size,
                self.config,
            )
            boundary_hidden = zigzag_cp_layout.exchange(hidden_states, cp_group)
        elif use_thd_cp:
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
        # Pass the zigzag layout only when it is used, so overrides of
        # get_query_key_value_tensors keep working on the contiguous path.
        zigzag_kwargs = {} if zigzag_cp_layout is None else {"zigzag_cp_layout": zigzag_cp_layout}
        qkv = self.get_query_key_value_tensors(
            hidden_states,
            key_value_states,
            position_ids,
            packed_seq_params,
            inference_context=inference_context,
            boundary_hidden=boundary_hidden,
            **zigzag_kwargs,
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

        # ==================================
        # core attention computation
        # ==================================
        # Need corresponding TE change
        core_attn_manager = off_interface(
            self.offload_core_attention and self.training, query, "core_attn"
        )
        with core_attn_manager as query:
            core_attn_out = self.core_attention(
                query,
                key,
                value,
                attention_mask,
                packed_seq_params=packed_seq_params,
                x=hidden_states,
                qr=q_compressed,
                boundary_hidden=boundary_hidden,
                boundary_kv=boundary_kv,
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

        # ``core_attention`` already applied the inverse RoPE to the last
        # qk_pos_emb_head_dim of each head, fusing it into the sparse-attention
        # Function where that path allows it.

        # Grouped output
        core_attn_out = core_attn_out.view(
            core_attn_out.size(0), core_attn_out.size(1), self.o_local_groups, -1
        )
        core_attn_out = self._apply_linear_o_group_proj(core_attn_out)
        core_attn_out = core_attn_out.reshape(*core_attn_out.shape[:-2], -1)
        core_attn_out = self._post_o_group_proj(
            core_attn_out, q_compressed.reshape(*core_attn_out.shape[:-1], q_compressed.size(-1))
        )

        # =================
        # Output. [sq, b, h]
        # =================
        attn_proj_manager = off_interface(self.offload_attn_proj, core_attn_out, "attn_proj")
        with attn_proj_manager as core_attn_out:
            output, bias = self.linear_proj(core_attn_out)
        output = attn_proj_manager.group_offload(output, forced_released_tensors=[core_attn_out])

        self.pg_collection.cp = _orig_cp_group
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
        is_mtp_layer: bool = False,
        pp_layer_offset: Optional[int] = None,
        compress_ratio: Optional[int] = None,
        name: str | None = None,
    ):
        if pg_collection is None:
            raise ValueError("DSv4 hybrid attention requires an explicit ProcessGroupCollection.")

        super().__init__(
            config=config,
            submodules=submodules,
            layer_number=layer_number,
            attn_mask_type=attn_mask_type,
            attention_type="self",
            cp_comm_type=cp_comm_type,
            pg_collection=pg_collection,
            is_mtp_layer=is_mtp_layer,
            pp_layer_offset=pp_layer_offset,
            compress_ratio=compress_ratio,
            name=name,
        )

        q_down_proj_kwargs = {}
        if submodules.linear_q_down_proj in [TELinear]:
            q_down_proj_kwargs['parallel_mode'] = 'duplicated'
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
            pg_collection=pg_collection,
            name=(name + ".linear_q_up_proj") if name is not None else None,
        )
        # DSv4 hybrid packs each query head as [qk_head_dim | qk_pos_emb_head_dim]
        # (qk_head_dim is derived as v_head_dim - qk_pos_emb_head_dim); linear_kv_proj
        # is a single shared KV head, so it stays a whole matrix for Muon.
        self.linear_q_up_proj.weight.qkv_layout = QKVLayout.from_splits(
            self.config.num_attention_heads,
            (self.config.qk_head_dim, self.config.qk_pos_emb_head_dim),
        )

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
            pg_collection=pg_collection,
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
        zigzag_cp_layout=None,
    ):
        """
        Derives `query`, `key` and `value` tensors from `hidden_states`.

        ``zigzag_cp_layout`` supplies explicit RoPE positions for zigzag THD CP.
        ``boundary_hidden`` holds the left halos in document and segment order.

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
        q_compressed, _ = self.linear_q_down_proj(hidden_states)

        # Despite their legacy names, these are hidden-state inputs to linear_kv_proj;
        # DSv4's actual compressed KV is produced later by the CSA compressor.
        kv_compressed = hidden_states
        k_pos_emb = None
        boundary_kv_compressed = boundary_hidden

        if packed_seq_params is not None:
            # If sequence packing, TE expect [t, h, d] shaped qkv input.
            # In Megatron-Core, the qkv shape is [t, 1, h, d].
            # So we need to reshape qkv from [t, 1, h, d] to [t, h, d].
            q_compressed = q_compressed.squeeze(1)
            kv_compressed = kv_compressed.squeeze(1)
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
            if zigzag_cp_layout is not None and boundary_kv_compressed is not None:
                boundary_rows = boundary_kv_compressed.shape[0]
                kv = _project_zigzag_kv(self.linear_kv_proj, boundary_kv_compressed, kv_compressed)
            else:
                if boundary_kv_compressed is not None:
                    boundary_rows = boundary_kv_compressed.shape[0]
                    kv_projection_input = torch.cat([boundary_kv_compressed, kv_compressed], dim=0)
                else:
                    kv_projection_input = kv_compressed
                kv, _ = self.linear_kv_proj(kv_projection_input)
            kv = self.kv_layernorm(kv)
            boundary_kv = None

            # [num_tokens, qk_pos_emb_head_dim] -> [num_tokens, 1, qk_pos_emb_head_dim]
            if k_pos_emb is not None:
                k_pos_emb = torch.unsqueeze(k_pos_emb, -2)

            cp_size = cp_group.size()
            if self.config.apply_rope_fusion:
                if cp_size > 1 and packed_seq and zigzag_cp_layout is not None:
                    # Each document contributes two segments with its own RoPE origin.
                    query = cp_utils.apply_thd_cp_local_rope_fused(
                        q,
                        rotary_pos_cos,
                        rotary_pos_sin,
                        self.config.qk_head_dim,
                        self.config.qk_pos_emb_head_dim,
                        cu_seqlens_q,
                        None,
                        position_ids=zigzag_cp_layout.q_position_ids,
                    )
                    kv = cp_utils.apply_thd_cp_local_rope_fused(
                        kv.unsqueeze(-2),
                        rotary_pos_cos,
                        rotary_pos_sin,
                        self.config.qk_head_dim,
                        self.config.qk_pos_emb_head_dim,
                        cu_seqlens_q,
                        None,
                        position_ids=zigzag_cp_layout.kv_position_ids,
                    )
                    boundary_kv = kv[:boundary_rows]
                    kv = kv[boundary_rows:]
                elif cp_size > 1 and packed_seq:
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
                if packed_seq and cp_size > 1 and zigzag_cp_layout is not None:
                    query = cp_utils.apply_thd_cp_local_rope_unfused(
                        q,
                        rotary_pos_emb,
                        self.config.qk_head_dim,
                        self.config.qk_pos_emb_head_dim,
                        cu_seqlens_q,
                        None,
                        self.config,
                        position_ids=zigzag_cp_layout.q_position_ids,
                    )
                    kv = cp_utils.apply_thd_cp_local_rope_unfused(
                        kv.unsqueeze(-2),
                        rotary_pos_emb,
                        self.config.qk_head_dim,
                        self.config.qk_pos_emb_head_dim,
                        cu_seqlens_kv,
                        None,
                        self.config,
                        position_ids=zigzag_cp_layout.kv_position_ids,
                    )
                    boundary_kv = kv[:boundary_rows]
                    kv = kv[boundary_rows:]
                    key = value = kv
                elif packed_seq and cp_size > 1:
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

    def backward_dw(self) -> NoReturn:
        """Execute weight gradient computation"""
        self._backward_kv_proj()
        self._backward_q_proj()
        # core_attention is always CompressedSparseAttention for the dsv4_hybrid
        # variant; its compressor/indexer linears defer their wgrads under
        # delay_wgrad_compute and must be flushed here as well.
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
