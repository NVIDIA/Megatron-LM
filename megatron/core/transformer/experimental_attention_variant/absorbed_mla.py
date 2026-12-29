# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""
Absorbed Multi-Latent Attention implementation.

This module implements MLA with matrix absorption:
- Absorbs K's up projection into Q: Q' = Q @ K_up_proj^T
- Applies V's up projection after core attention
- Core attention operates in MQA form with KV being single-head.

The absorption is mathematically equivalent to standard MLA but enables MQA-style attention which
can be more efficient for certain attention variants.
"""

import copy
import inspect
import math
from contextlib import nullcontext
from dataclasses import dataclass
from typing import NoReturn, Optional, Union

import torch

from megatron.core import tensor_parallel
from megatron.core.extensions.transformer_engine import HAVE_TE
from megatron.core.fp8_utils import get_fp8_disabled_context
from megatron.core.jit import jit_fuser
from megatron.core.models.common.embeddings import (
    RotaryEmbedding,
    YarnRotaryEmbedding,
    _yarn_get_mscale,
    apply_rotary_pos_emb,
    should_use_fused_mla_rope,
)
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
from megatron.core.transformer.attention import Attention, QKVLayout
from megatron.core.transformer.attention_output_gate import (
    apply_attention_output_gate,
    apply_elementwise_attention_output_gate_before_cast,
)
from megatron.core.transformer.enums import AttnMaskType
from megatron.core.transformer.experimental_attention_variant.head_batched_matmul import (
    head_batched_matmul,
)
from megatron.core.transformer.loop.live_recompute import requested as live_recompute_requested
from megatron.core.transformer.mla_qk_norm_config import QKNormConfigResolver
from megatron.core.transformer.spec_utils import ModuleSpec, build_module, get_module
from megatron.core.transformer.transformer_config import MLATransformerConfig
from megatron.core.typed_torch import apply_module
from megatron.core.utils import deprecate_inference_params, get_pg_size, is_te_min_version

try:
    from megatron.core.fusions.fused_mla_yarn_rope_apply import fused_mla_rope_concat
except ImportError:
    fused_mla_rope_concat = None

if HAVE_TE:
    from megatron.core.extensions.transformer_engine import (
        TEColumnParallelLinear,
        TELinear,
        set_save_original_input,
    )
    from megatron.core.post_training.modelopt.layers import Linear
else:
    TEColumnParallelLinear, TELinear, Linear, set_save_original_input = None, None, None, None


def _restore_packed_thd_batch_dim(
    core_attn_out: torch.Tensor, hidden_states: torch.Tensor, packed_seq_params
) -> torch.Tensor:
    """Restore the singleton packed-THD batch dim only when core attention omitted it."""
    thd_packed_seq = packed_seq_params is not None and packed_seq_params.qkv_format == 'thd'
    if thd_packed_seq and core_attn_out.ndim == hidden_states.ndim - 1:
        core_attn_out = core_attn_out.unsqueeze(1)
    return core_attn_out


def _apply_absorbed_v_up_projection(
    core_attn_out: torch.Tensor,
    v_up_weight: torch.Tensor,
    num_attention_heads_per_partition: int,
    kv_lora_rank: int,
    v_head_dim: int,
    core_consumed_v_up_projection: bool,
) -> torch.Tensor:
    """Apply V up projection unless core attention already consumed the projection weight."""
    latent_output_size = num_attention_heads_per_partition * kv_lora_rank
    projected_output_size = num_attention_heads_per_partition * v_head_dim
    if core_consumed_v_up_projection:
        if core_attn_out.size(-1) != projected_output_size:
            raise RuntimeError(
                "AbsorbedMLA core attention returned unexpected projected hidden size: "
                f"{core_attn_out.size(-1)}. Expected projected={projected_output_size}."
            )
        return core_attn_out

    if core_attn_out.size(-1) != latent_output_size:
        raise RuntimeError(
            "AbsorbedMLA core attention returned unexpected hidden size: "
            f"{core_attn_out.size(-1)}. Expected latent={latent_output_size}."
        )

    core_attn_out = core_attn_out.view(
        *core_attn_out.shape[:-1], num_attention_heads_per_partition, kv_lora_rank
    )
    core_attn_out = head_batched_matmul(core_attn_out, v_up_weight.transpose(1, 2))
    return core_attn_out.view(*core_attn_out.shape[:-2], -1)


@dataclass
class AbsorbedMLASelfAttentionSubmodules:
    """
    Configuration class for specifying the submodules of absorbed multi-latent self-attention.
    """

    linear_q_proj: Union[ModuleSpec, type] = None
    linear_q_down_proj: Union[ModuleSpec, type] = None
    linear_q_up_proj: Union[ModuleSpec, type] = None
    linear_kv_down_proj: Union[ModuleSpec, type] = None
    linear_kv_up_proj: Union[ModuleSpec, type] = None
    # Kept for dev checkpoint/module-spec compatibility. New ordinary DSA specs
    # use the combined projection above; legacy callers may still provide both
    # split projections below.
    linear_k_up_proj: Union[ModuleSpec, type] = None
    linear_v_up_proj: Union[ModuleSpec, type] = None
    core_attention: Union[ModuleSpec, type] = None
    linear_gate: Union[ModuleSpec, type] = None
    linear_proj: Union[ModuleSpec, type] = None
    q_layernorm: Union[ModuleSpec, type] = None
    kv_layernorm: Union[ModuleSpec, type] = None


def _core_attention_accepts_kwarg(spec_or_module: Union[ModuleSpec, type], name: str) -> bool:
    """Return whether the core-attention module built from a spec accepts keyword ``name``.

    Absorbed MLA forwards ``is_mtp_layer`` to sparse core attention modules such as
    DSAttention, while standard backends such as TEDotProductAttention do not accept it.
    """
    target = spec_or_module
    if isinstance(target, ModuleSpec):
        target = get_module(target)
    try:
        parameters = inspect.signature(target).parameters
    except (TypeError, ValueError):
        # Preserve the previous behaviour when the signature cannot be inspected.
        return True
    return name in parameters or any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in parameters.values()
    )


class AbsorbedMLASelfAttention(Attention):
    """Multi-latent self-attention layer with matrix absorption.

    This layer takes input with shape [s, b, h] and returns output of the same shape.

    Compared to standard MLA, this class implements matrix absorption:
      - K's up projection is applied to the query before core attention, not to the compressed KV.
      - V's up projection is applied to the output of core attention, not to the compressed KV.
      - Core attention operates in MQA form with KV being single-head.

    The absorption is mathematically equivalent to standard MLA but enables MQA-style attention
    computation which can be more efficient for certain attention variants.
    """

    @classmethod
    def estimate_flops(
        cls,
        config: MLATransformerConfig,
        *,
        total_real_tokens_in_batch: float,
        seqlen_squared_sum_in_batch: float,
    ) -> float:
        """Estimate forward absorbed DSA attention, excluding its separately counted indexer."""
        from megatron.core.transformer.experimental_attention_variant.dsa import DSAttention
        from megatron.core.transformer.experimental_attention_variant.dsa_layer_config import (
            DSALayerConfig,
        )
        from megatron.core.transformer.multi_latent_attention import MLASelfAttention

        estimator = (
            DSAttention
            if isinstance(config, DSALayerConfig) or config.experimental_attention_variant == "dsa"
            else MLASelfAttention
        )
        return estimator.estimate_flops(
            config,
            total_real_tokens_in_batch=total_real_tokens_in_batch,
            seqlen_squared_sum_in_batch=seqlen_squared_sum_in_batch,
        )

    def _mla_projection_context(self, *, is_init: bool = False):
        """Use high precision for MLA projections only when explicitly requested."""
        if not self.config.mla_proj_use_quantization:
            return get_fp8_disabled_context(self.config, is_init=is_init)
        return nullcontext()

    def __init__(
        self,
        config: MLATransformerConfig,
        submodules: AbsorbedMLASelfAttentionSubmodules,
        layer_number: int,
        attn_mask_type=AttnMaskType.padding,
        cp_comm_type: Optional[str] = None,
        pg_collection: ProcessGroupCollection = None,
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
        layer_classes = QKNormConfigResolver(self.config, submodules).resolve()

        assert not config.add_bias_linear, "add_bias_linear is not supported for AbsorbedMLA"
        assert not (
            config.tensor_model_parallel_size > 1 and not config.sequence_parallel
        ), "AbsorbedMLA requires sequence_parallel when tensor_model_parallel_size > 1"

        self.query_projection_size = self.config.v_head_dim * self.config.num_attention_heads
        self.q_head_dim = self.config.qk_head_dim + self.config.qk_pos_emb_head_dim

        # Inference is currently not supported.
        self.key_hidden_size = None
        self.val_hidden_size = None

        self.recompute_up_proj = (
            self.config.recompute_granularity == 'selective'
            and "mla_up_proj" in self.config.recompute_modules
        )
        self.qkv_up_checkpoint = None

        mscale = _yarn_get_mscale(self.config.rotary_scaling_factor, self.config.mscale_all_dim)
        self.softmax_scale = mscale * mscale / math.sqrt(self.q_head_dim)
        self.cache_mla_latents = self.config.cache_mla_latents
        assert not self.cache_mla_latents, "cache_mla_latents is not supported for AbsorbedMLA"

        # NoPE has no positional slice to embed or rotate.
        self.use_rope = self.config.qk_pos_emb_head_dim > 0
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

        # Sparse core attention (e.g. DSAttention) needs is_mtp_layer to offset its layer
        # number; standard backends such as TEDotProductAttention do not accept it.
        core_attn_extra_kwargs: dict[str, bool] = {}
        if _core_attention_accepts_kwarg(submodules.core_attention, "is_mtp_layer"):
            core_attn_extra_kwargs["is_mtp_layer"] = is_mtp_layer

        self.core_attention = build_module(
            submodules.core_attention,
            config=self.config,
            layer_number=self.layer_number,
            attn_mask_type=self.attn_mask_type,
            attention_type="self",
            softmax_scale=self.softmax_scale,
            k_channels=self.config.kv_lora_rank + self.config.qk_pos_emb_head_dim,
            v_channels=self.config.kv_lora_rank,
            cp_comm_type=cp_comm_type,
            pg_collection=self.pg_collection,
            **core_attn_extra_kwargs,
        )

        if self.config.attention_output_gate:
            if submodules.linear_gate is None:
                raise ValueError("MLA output gating requires a linear_gate module spec.")
            gate_projection_size = (
                self.config.num_attention_heads
                if self.config.gated_attention_proj_granularity == 'headwise'
                else self.query_projection_size
            )
            self.linear_gate = build_module(
                submodules.linear_gate,
                self.config.hidden_size,
                gate_projection_size,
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
        linear_proj_config = self.config
        linear_proj_buffer = "proj"
        if not self.config.mla_proj_use_quantization:
            # FP8 userbuffers are not registered for this BF16/FP32 projection.  Build the
            # layer with overlap disabled rather than passing a stale ``proj`` buffer name.
            linear_proj_config = copy.copy(self.config)
            linear_proj_config.tp_comm_overlap = False
            linear_proj_buffer = None
        with self._mla_projection_context(is_init=True):
            self.linear_proj = build_module(
                submodules.linear_proj,
                self.query_projection_size,
                self.config.hidden_size,
                config=linear_proj_config,
                init_method=self.config.output_layer_init_method,
                bias=self.config.add_bias_linear,
                input_is_parallel=True,
                skip_bias_add=True,
                is_expert=False,
                tp_comm_buffer_name=linear_proj_buffer,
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

        if self.config.q_lora_rank is None:
            # Not projecting query
            with self._mla_projection_context(is_init=True):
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

            with self._mla_projection_context(is_init=True):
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

        with self._mla_projection_context(is_init=True):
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

        kv_up_proj_config = copy.copy(self.config)
        kv_up_proj_config.delay_wgrad_compute = False

        # Both K absorption and V expansion read weight views directly. They never enter
        # Linear.forward, where GTP gathers its shards and registers the gradient reduction.
        # Keep these TP-local parameters replicated over dense GTP. finalize_model_grads
        # reduces their ordinary parameter gradients over the GTP group.
        kv_up_group_kwargs = {}
        if self.config.gtp_weight_remat_size > 1:
            kv_up_groups = copy.copy(pg_collection)
            kv_up_groups.gtp_remat = None
            kv_up_group_kwargs["pg_collection"] = kv_up_groups

        self._uses_combined_kv_up_projection = submodules.linear_kv_up_proj is not None
        if submodules.linear_kv_up_proj is not None and (
            submodules.linear_k_up_proj is not None or submodules.linear_v_up_proj is not None
        ):
            raise ValueError("Specify either combined or split AbsorbedMLA K/V up projections")
        if not self._uses_combined_kv_up_projection and (
            submodules.linear_k_up_proj is None or submodules.linear_v_up_proj is None
        ):
            raise ValueError("Split AbsorbedMLA requires both K and V up projections")

        with self._mla_projection_context(is_init=True):
            if self._uses_combined_kv_up_projection:
                self.linear_kv_up_proj = build_module(
                    layer_classes["linear_kv_up_proj"],
                    self.config.kv_lora_rank,
                    self.config.num_attention_heads
                    * (self.config.qk_head_dim + self.config.v_head_dim),
                    config=kv_up_proj_config,
                    init_method=self.config.init_method,
                    gather_output=False,
                    bias=False,
                    skip_bias_add=False,
                    is_expert=False,
                    tp_comm_buffer_name='kv_up_proj',
                    tp_group=pg_collection.tp,
                    name=(name + ".linear_kv_up_proj") if name is not None else None,
                    **kv_up_group_kwargs,
                )
            else:
                self.linear_k_up_proj = build_module(
                    submodules.linear_k_up_proj,
                    self.config.kv_lora_rank,
                    self.config.num_attention_heads * self.config.qk_head_dim,
                    config=kv_up_proj_config,
                    init_method=self.config.init_method,
                    gather_output=False,
                    bias=False,
                    skip_bias_add=False,
                    is_expert=False,
                    tp_comm_buffer_name='k_up_proj',
                    tp_group=pg_collection.tp,
                    name=(name + ".linear_k_up_proj") if name is not None else None,
                    **kv_up_group_kwargs,
                )
                self.linear_v_up_proj = build_module(
                    submodules.linear_v_up_proj,
                    self.config.kv_lora_rank,
                    self.config.num_attention_heads * self.config.v_head_dim,
                    config=kv_up_proj_config,
                    init_method=self.config.init_method,
                    gather_output=False,
                    bias=False,
                    skip_bias_add=False,
                    is_expert=False,
                    tp_comm_buffer_name='v_up_proj',
                    tp_group=pg_collection.tp,
                    name=(name + ".linear_v_up_proj") if name is not None else None,
                    **kv_up_group_kwargs,
                )

        q_up_proj = self.linear_q_proj if self.config.q_lora_rank is None else self.linear_q_up_proj
        q_up_proj.weight.qkv_layout = QKVLayout.from_splits(
            self.config.num_attention_heads,
            (self.config.qk_head_dim, self.config.qk_pos_emb_head_dim),
        )
        if self._uses_combined_kv_up_projection:
            self.linear_kv_up_proj.weight.qkv_layout = QKVLayout.from_splits(
                self.config.num_attention_heads, (self.config.qk_head_dim, self.config.v_head_dim)
            )

        latent_eps = self.config.attention_latent_norm_epsilon
        if getattr(self.config, "glm54_release_accuracy", False):
            latent_eps = 1e-5
        if self.config.q_lora_rank is not None:
            self.q_layernorm = build_module(
                layer_classes["q_layernorm"],
                hidden_size=self.config.q_lora_rank,
                config=self.config,
                eps=latent_eps,
            )

        self.kv_layernorm = build_module(
            layer_classes["kv_layernorm"],
            hidden_size=self.config.kv_lora_rank,
            config=self.config,
            eps=latent_eps,
        )

    def get_query_key_value_tensors(
        self,
        hidden_states,
        key_value_states=None,
        packed_seq_params=None,
        inference_context=None,
        reuse_mtp_latent_kv: bool = False,
        *,
        inference_params=None,
    ):
        """
        Derives absorbed q, compressed q, and compressed kv tensors from `hidden_states`.
        """
        # s = sequence length, b = batch size, h = hidden size
        assert (
            hidden_states.ndim == 3
        ), f"hidden_states should be 3D, [s, b, h], got {hidden_states.ndim}D"

        inference_context = deprecate_inference_params(inference_context, inference_params)
        # Retain this microbatch's group when the up-projection checkpoint replays
        # after forward restores pg_collection.cp or another microbatch changes it.
        effective_cp_group = resolve_cp_group(self.pg_collection.cp, packed_seq_params)
        assert effective_cp_group is not None, "Absorbed MLA requires a context-parallel group"

        # =========================================
        # Prepare RoPE and seqlen related params
        # =========================================
        mscale = 1.0
        rotary_pos_cos = None
        rotary_pos_sin = None
        thd_packed_seq = packed_seq_params is not None and packed_seq_params.qkv_format == 'thd'
        use_fused_rope = self.use_rope and should_use_fused_mla_rope(self.config)
        if self.use_rope:
            rotary_seq_len = self.rotary_pos_emb.get_rotary_seq_len(
                inference_context, None, hidden_states, self.config, packed_seq_params
            )
            if use_fused_rope:
                rotary_pos_cos, rotary_pos_sin = self.rotary_pos_emb.get_cached_cos_sin(
                    rotary_seq_len, dtype=hidden_states.dtype, packed_seq=thd_packed_seq
                )
                rotary_pos_emb = None
                assert inference_context is None, "Inference with MLA RoPE fusion is not supported"
                assert (
                    fused_mla_rope_concat is not None
                ), "Fused MLA RoPE apply is not imported successfully"
            elif self.config.rope_type == "rope":
                rotary_pos_emb = self.rotary_pos_emb(rotary_seq_len, packed_seq=thd_packed_seq)
            else:
                rotary_pos_emb, mscale = self.rotary_pos_emb(
                    rotary_seq_len, packed_seq=thd_packed_seq
                )
        else:
            # NoPE: no rotary embedding; q_absorbed/kv_compressed carry no pos slice.
            rotary_pos_emb = None

        if thd_packed_seq:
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
        # Q down projection
        # =========================================
        if self.config.q_lora_rank is not None:
            # if linear_q_down_proj is ColumnParallelLinear:
            #     q_compressed: [s, b, q_lora_rank / TP]
            # elif linear_q_down_proj is Linear:
            #     q_compressed: [s / TP, b, q_lora_rank]
            with self._mla_projection_context():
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

        # =========================================
        # KV down projection
        # =========================================
        # if linear_kv_down_proj is ColumnParallelLinear:
        #     kv_combined: [s, b, (kv_lora_rank + qk_pos_emb_head_dim) / TP]
        # elif linear_kv_down_proj is Linear:
        #     kv_combined: [s / TP, b, (kv_lora_rank + qk_pos_emb_head_dim)]
        if not reuse_mtp_latent_kv:
            with self._mla_projection_context():
                kv_combined, _ = self.linear_kv_down_proj(hidden_states)
            if kv_combined.size(-1) != self.config.kv_lora_rank + self.config.qk_pos_emb_head_dim:
                # kv_combined: [s, b, (kv_lora_rank + qk_pos_emb_head_dim)]
                kv_combined = gather_from_tensor_model_parallel_region(kv_combined)
                # kv_compressed:[s, b, kv_lora_rank], k_pos_emb: [s, b, qk_pos_emb_head_dim]
                kv_compressed, k_pos_emb = torch.split(
                    kv_combined, [self.config.kv_lora_rank, self.config.qk_pos_emb_head_dim], dim=-1
                )
                if self.config.sequence_parallel:
                    # kv_compressed:[s / TP, b, kv_lora_rank]
                    kv_compressed = scatter_to_sequence_parallel_region(kv_compressed)
            else:
                # kv_compressed:[s / TP, b, kv_lora_rank]
                # k_pos_emb: [s / TP, b, qk_pos_emb_head_dim]
                kv_compressed, k_pos_emb = torch.split(
                    kv_combined, [self.config.kv_lora_rank, self.config.qk_pos_emb_head_dim], dim=-1
                )
                if get_pg_size(self.tp_group) > 1 and self.config.sequence_parallel:
                    # k_pos_emb: [s, b, qk_pos_emb_head_dim]
                    k_pos_emb = gather_from_sequence_parallel_region(k_pos_emb, group=self.tp_group)
        else:
            kv_compressed = k_pos_emb = None

        if thd_packed_seq:
            assert q_compressed.ndim == 3 and q_compressed.size(1) == 1
            # If sequence packing, TE expect [t, h, d] shaped qkv input.
            # In Megatron-Core, the qkv shape is [t, 1, h, d].
            # So we need to reshape qkv from [t, 1, h, d] to [t, h, d].
            q_compressed = q_compressed.squeeze(1)
            if not reuse_mtp_latent_kv:
                assert kv_compressed.ndim == 3 and kv_compressed.size(1) == 1
                assert k_pos_emb.ndim == 3 and k_pos_emb.size(1) == 1
                kv_compressed = kv_compressed.squeeze(1)
                k_pos_emb = k_pos_emb.squeeze(1)

        # =========================================
        # Apply norm
        # =========================================
        if self.config.q_lora_rank is not None:
            # q_compressed: [num_tokens, q_lora_rank]
            q_compressed = self.q_layernorm(q_compressed)

        if not reuse_mtp_latent_kv:
            kv_compressed = self.kv_layernorm(kv_compressed)
            # Because we won't apply V up projection to the compressed KV, so we need to gather it
            # manually.
            if get_pg_size(self.tp_group) > 1 and self.config.sequence_parallel:
                kv_compressed = gather_from_sequence_parallel_region(
                    kv_compressed, group=self.tp_group
                )

        # =========================================
        # QKV up projection and RoPE apply
        # =========================================

        def select_rotary_pos_emb(rotary_pos_emb, num_tokens):
            """Select the RoPE rows used by both the query and key branches."""
            if inference_context is not None:
                sequence_start = inference_context.sequence_len_offset
                sequence_end = sequence_start + num_tokens
                return rotary_pos_emb[sequence_start:sequence_end]
            if not thd_packed_seq or get_pg_size(effective_cp_group) == 1:
                # Packed CP keeps the full embedding so every local segment can address its
                # original positions. Other layouts use the local query length.
                return rotary_pos_emb[:num_tokens]
            return rotary_pos_emb

        def q_up_proj_and_rope_apply(q_compressed, rotary_pos_emb):
            """Apply Q up projection, K-weight absorption, and query RoPE."""
            if self.config.q_lora_rank is not None:
                # q_compressed: [num_tokens, q_lora_rank]
                # q: [num_tokens, n * (qk_head_dim + qk_pos_emb_head_dim)]
                with self._mla_projection_context():
                    q, _ = self.linear_q_up_proj(q_compressed)
            else:
                # q_compressed: [num_tokens, hidden_size]
                # q: [num_tokens, n * (qk_head_dim + qk_pos_emb_head_dim)]
                with self._mla_projection_context():
                    q, _ = self.linear_q_proj(q_compressed)

            # q: [num_tokens, n, q_head_dim]
            q = q.view(*q.size()[:-1], self.num_attention_heads_per_partition, self.q_head_dim)
            k_up_weight, _ = self._get_kv_up_weights()

            if getattr(self.config, "loop_direct_query_rope", False):
                # Keep this inside the same selective checkpoint. The K weight
                # is the original strided view of the combined K/V parameter.
                if not (
                    thd_packed_seq
                    and use_fused_rope
                    and cu_seqlens_q is not None
                    and packed_seq_params.cp_partition_mode == "zigzag"
                ):
                    raise ValueError("Direct query RoPE requires fused packed zigzag MLA")
                from . import direct_query_rope

                q_absorbed = direct_query_rope.fused_mla_project_query_rope(
                    q,
                    k_up_weight,
                    rotary_pos_cos,
                    rotary_pos_sin,
                    cu_seqlens_q,
                    effective_cp_group.rank(),
                    effective_cp_group.size(),
                )
            elif not self.use_rope:
                q_absorbed = head_batched_matmul(q, k_up_weight)
                assert q_absorbed.size(-1) == self.config.kv_lora_rank
            elif use_fused_rope:
                # q_no_pe: [num_tokens, n, qk_head_dim]
                # q_pos_emb: [num_tokens, n, qk_pos_emb_head_dim]
                q_no_pe, q_pos_emb = torch.split(
                    q, [self.config.qk_head_dim, self.config.qk_pos_emb_head_dim], dim=-1
                )

                # Absorb k_up_weight into q_no_pe
                # q_absorbed: [num_tokens, n, kv_lora_rank]
                q_absorbed = head_batched_matmul(q_no_pe, k_up_weight)
                assert q_absorbed.ndim == q.ndim
                assert q_absorbed.shape[:-1] == q.shape[:-1]
                assert q_absorbed.size(-1) == self.config.kv_lora_rank

                cp_rank = effective_cp_group.rank()
                cp_size = effective_cp_group.size()
                q_absorbed = fused_mla_rope_concat(
                    q_absorbed,
                    q_pos_emb,
                    rotary_pos_cos,
                    rotary_pos_sin,
                    cu_seqlens_q,
                    cp_rank,
                    cp_size,
                )
            else:
                # q_no_pe: [num_tokens, n, qk_head_dim]
                # q_pos_emb: [num_tokens, n, qk_pos_emb_head_dim]
                q_no_pe, q_pos_emb = torch.split(
                    q, [self.config.qk_head_dim, self.config.qk_pos_emb_head_dim], dim=-1
                )

                # Absorb k_up_weight into q_no_pe
                # q_absorbed: [num_tokens, n, kv_lora_rank]
                q_absorbed = head_batched_matmul(q_no_pe, k_up_weight)
                assert q_absorbed.ndim == q.ndim
                assert q_absorbed.shape[:-1] == q.shape[:-1]
                assert q_absorbed.size(-1) == self.config.kv_lora_rank

                # Apply RoPE to q_pos_emb: [num_tokens, n, qk_pos_emb_head_dim]
                q_pos_emb = apply_rotary_pos_emb(
                    q_pos_emb,
                    select_rotary_pos_emb(rotary_pos_emb, q.size(0)),
                    config=self.config,
                    cu_seqlens=cu_seqlens_q,
                    mscale=mscale,
                    cp_group=effective_cp_group,
                    mla_rotary_interleaved=True,
                    max_seqlen=rope_freqs_max_seqlen,
                )

                # query: [num_tokens, n, (kv_lora_rank + qk_pos_emb_head_dim)]
                q_absorbed = torch.cat([q_absorbed, q_pos_emb], dim=-1)

            assert q_absorbed.is_contiguous()
            return q_absorbed

        def key_rope_apply(kv_compressed, k_pos_emb, rotary_pos_emb, num_query_tokens):
            """Assemble the latent attention key and apply key RoPE."""
            # [num_tokens, kv_lora_rank] -> [num_tokens, 1, kv_lora_rank]
            kv_compressed = torch.unsqueeze(kv_compressed, -2)

            if not self.use_rope:
                assert kv_compressed.is_contiguous()
                # CheckpointWithoutOutput discards output storage; do not alias its saved input.
                return kv_compressed.clone()

            # [num_tokens, qk_pos_emb_head_dim] -> [num_tokens, 1, qk_pos_emb_head_dim]
            k_pos_emb = torch.unsqueeze(k_pos_emb, -2)

            if use_fused_rope:
                cp_rank = effective_cp_group.rank()
                cp_size = effective_cp_group.size()
                kv_compressed = fused_mla_rope_concat(
                    kv_compressed,
                    k_pos_emb,
                    rotary_pos_cos,
                    rotary_pos_sin,
                    cu_seqlens_kv,
                    cp_rank,
                    cp_size,
                )
            else:
                k_pos_emb = apply_rotary_pos_emb(
                    k_pos_emb,
                    select_rotary_pos_emb(rotary_pos_emb, num_query_tokens),
                    config=self.config,
                    cu_seqlens=cu_seqlens_kv,
                    mscale=mscale,
                    cp_group=effective_cp_group,
                    mla_rotary_interleaved=True,
                    max_seqlen=rope_freqs_max_seqlen,
                )
                # key: [num_tokens, 1, (kv_lora_rank + qk_pos_emb_head_dim)]
                kv_compressed = torch.cat([kv_compressed, k_pos_emb], dim=-1)

            assert kv_compressed.is_contiguous()
            return kv_compressed

        def qkv_up_proj_and_rope_apply(q_compressed, kv_compressed, k_pos_emb, rotary_pos_emb):
            """Compose the ordinary joint Q/K checkpoint path from shared primitives."""
            q_absorbed = q_up_proj_and_rope_apply(q_compressed, rotary_pos_emb)
            if not reuse_mtp_latent_kv:
                kv_compressed = key_rope_apply(
                    kv_compressed, k_pos_emb, rotary_pos_emb, q_absorbed.size(0)
                )
            else:
                # DSAttention resolves the canonical depth-0 key from its sharing state.
                kv_compressed = None

            return q_absorbed, kv_compressed

        use_up_proj_ckpt = self.recompute_up_proj or live_recompute_requested("mla_up_proj")
        if use_up_proj_ckpt:
            from megatron.core.transformer.forward_replay import routing_tape_active

            if routing_tape_active():
                use_up_proj_ckpt = False
        if use_up_proj_ckpt:
            # Quantized replay is safe here for the same reason as in MLASelfAttention:
            # CheckpointWithoutOutput records the forward recipe/amax state and replays
            # under the recorded fp8_autocast, and the only quantized op inside
            # qkv_up_proj_and_rope_apply is the Q up projection. The absorption einsum
            # reads the K up-projection weight directly, which is a persistent parameter
            # and therefore identical between the forward pass and the replay.
            quantization = self.config.fp8 or self.config.fp4
            self.qkv_up_checkpoint = tensor_parallel.CheckpointWithoutOutput(fp8=quantization)
            if getattr(self.core_attention, "mtp_latent_kv_share", False) or getattr(
                self.config, "loop_reuse_sparse_kv", False
            ):
                # With latent-KV sharing or cross-loop sparse-KV reuse, the source K must
                # outlive this attention call. Including it in CheckpointWithoutOutput would
                # clear its storage after forward, so checkpoint Q only and construct K outside.
                q_absorbed = self.qkv_up_checkpoint.checkpoint(
                    q_up_proj_and_rope_apply, q_compressed, rotary_pos_emb
                )
                if not reuse_mtp_latent_kv:
                    kv_compressed = key_rope_apply(
                        kv_compressed, k_pos_emb, rotary_pos_emb, q_absorbed.size(0)
                    )
                else:
                    kv_compressed = None
            else:
                q_absorbed, kv_compressed = self.qkv_up_checkpoint.checkpoint(
                    qkv_up_proj_and_rope_apply,
                    q_compressed,
                    kv_compressed,
                    k_pos_emb,
                    rotary_pos_emb,
                )
        else:
            assert not self.cache_mla_latents, "cache_mla_latents is not supported for AbsorbedMLA"
            q_absorbed, kv_compressed = qkv_up_proj_and_rope_apply(
                q_compressed, kv_compressed, k_pos_emb, rotary_pos_emb
            )

        assert q_absorbed.is_contiguous()
        assert kv_compressed is None or kv_compressed.is_contiguous()

        return q_absorbed, kv_compressed, q_compressed

    def _get_v_up_weight(self) -> torch.Tensor:
        """Return V up-projection weight in per-head layout."""
        _, v_up_weight = self._get_kv_up_weights()
        return v_up_weight

    def _get_kv_up_weights(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return K and V up-projection weights in per-head layout."""
        if self._uses_combined_kv_up_projection:
            expected_rows = self.num_attention_heads_per_partition * (
                self.config.qk_head_dim + self.config.v_head_dim
            )
            assert self.linear_kv_up_proj.weight.size(0) == expected_rows
            assert self.linear_kv_up_proj.weight.size(1) == self.config.kv_lora_rank
            kv_up_weight = self.linear_kv_up_proj.weight.view(
                self.num_attention_heads_per_partition,
                self.config.qk_head_dim + self.config.v_head_dim,
                self.config.kv_lora_rank,
            )
            k_up_weight = kv_up_weight[:, : self.config.qk_head_dim, :]
            v_up_weight = kv_up_weight[:, self.config.qk_head_dim :, :]
        else:
            k_up_weight = self.linear_k_up_proj.weight.view(
                self.num_attention_heads_per_partition,
                self.config.qk_head_dim,
                self.config.kv_lora_rank,
            )
            v_up_weight = self.linear_v_up_proj.weight.view(
                self.num_attention_heads_per_partition,
                self.config.v_head_dim,
                self.config.kv_lora_rank,
            )
        return k_up_weight, v_up_weight

    def _combine_split_kv_up_weights(
        self, k_up_weight: torch.Tensor, v_up_weight: torch.Tensor
    ) -> torch.Tensor:
        """Combine pre-refactor split K/V up-projection weights into the new layout."""
        num_heads = self.num_attention_heads_per_partition
        qk_head_dim = self.config.qk_head_dim
        v_head_dim = self.config.v_head_dim
        kv_lora_rank = self.config.kv_lora_rank

        k_up_weight = k_up_weight.view(num_heads, qk_head_dim, kv_lora_rank)
        v_up_weight = v_up_weight.view(num_heads, v_head_dim, kv_lora_rank)
        return (
            torch.cat((k_up_weight, v_up_weight), dim=1)
            .contiguous()
            .view(num_heads * (qk_head_dim + v_head_dim), kv_lora_rank)
        )

    def _split_combined_kv_up_weight(
        self, combined_weight: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Split the combined per-head MLA layout for legacy dev module specs."""
        combined_weight = combined_weight.view(
            self.num_attention_heads_per_partition,
            self.config.qk_head_dim + self.config.v_head_dim,
            self.config.kv_lora_rank,
        )
        k_up_weight = combined_weight[:, : self.config.qk_head_dim, :].contiguous()
        v_up_weight = combined_weight[:, self.config.qk_head_dim :, :].contiguous()
        return k_up_weight.view(-1, self.config.kv_lora_rank), v_up_weight.view(
            -1, self.config.kv_lora_rank
        )

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        """Load checkpoints saved with either combined or split K/V up-projection weights."""
        combined_key = f'{prefix}linear_kv_up_proj.weight'
        k_up_key = f'{prefix}linear_k_up_proj.weight'
        v_up_key = f'{prefix}linear_v_up_proj.weight'

        combined_extra_state_key = f'{prefix}linear_kv_up_proj._extra_state'
        k_up_extra_state_key = f'{prefix}linear_k_up_proj._extra_state'
        v_up_extra_state_key = f'{prefix}linear_v_up_proj._extra_state'

        if self._uses_combined_kv_up_projection:
            if combined_key not in state_dict and k_up_key in state_dict and v_up_key in state_dict:
                state_dict[combined_key] = self._combine_split_kv_up_weights(
                    state_dict.pop(k_up_key), state_dict.pop(v_up_key)
                )
            if k_up_extra_state_key in state_dict or v_up_extra_state_key in state_dict:
                k_extra_state = state_dict.pop(k_up_extra_state_key, None)
                v_extra_state = state_dict.pop(v_up_extra_state_key, None)
                if combined_extra_state_key not in state_dict:
                    state_dict[combined_extra_state_key] = (
                        k_extra_state if k_extra_state is not None else v_extra_state
                    )
        else:
            if combined_key in state_dict:
                state_dict[k_up_key], state_dict[v_up_key] = self._split_combined_kv_up_weight(
                    state_dict.pop(combined_key)
                )
            if combined_extra_state_key in state_dict:
                combined_extra_state = state_dict.pop(combined_extra_state_key)
                state_dict[k_up_extra_state_key] = combined_extra_state
                state_dict[v_up_extra_state_key] = (
                    combined_extra_state.clone()
                    if isinstance(combined_extra_state, torch.Tensor)
                    else combined_extra_state
                )

        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def _checkpointed_attention_forward(
        self,
        q_absorbed,
        k_compressed,
        hidden_states,
        q_compressed,
        attention_mask,
        up_v_weight,
        position_ids=None,
        attn_mask_type=None,
        packed_seq_params=None,
    ):
        """Forward method with selective activation checkpointing."""

        effective_cp_group = self.pg_collection.cp

        def custom_forward(*inputs):
            q_absorbed = inputs[0]
            k_compressed = inputs[1]
            hidden_states = inputs[2]
            q_compressed = inputs[3]
            attention_mask = inputs[4]
            up_v_weight = inputs[5]
            attn_mask_type = inputs[6]
            attn_mask_type = AttnMaskType(attn_mask_type.item())
            original_cp_group = self.pg_collection.cp
            self.pg_collection.cp = effective_cp_group
            try:
                return self.core_attention(
                    q_absorbed,
                    k_compressed,
                    value=None,
                    attention_mask=attention_mask,
                    x=hidden_states,
                    qr=q_compressed,
                    up_v_weight=up_v_weight,
                    position_ids=position_ids,
                    attn_mask_type=attn_mask_type,
                    packed_seq_params=packed_seq_params,
                )
            finally:
                self.pg_collection.cp = original_cp_group

        if attn_mask_type is None:
            attn_mask_type = self.attn_mask_type
        attn_mask_type = torch.tensor([attn_mask_type.value], dtype=torch.int)
        if getattr(self.core_attention, "mtp_cross_depth_share", False) or getattr(
            self.core_attention, "index_share", False
        ):
            from megatron.core.transformer.experimental_attention_variant.dsa import (
                dsa_forward_carrier_binder,
            )
            from megatron.core.transformer.multi_token_prediction import (
                mtp_repeated_depth,
                mtp_repeated_depth_scope,
            )

            # The replay runs as its first call did: at the same repeated-MTP depth and on the
            # same sharing carrier (checkpointing hands it a detached copy of the mask).
            layer_number = self.core_attention.layer_number
            depth = mtp_repeated_depth(layer_number)
            bind_sharing_carrier = dsa_forward_carrier_binder(
                packed_seq_params, attention_mask, self.config
            )
            unscoped_forward = custom_forward

            def custom_forward(*inputs):
                with mtp_repeated_depth_scope(layer_number, depth), bind_sharing_carrier():
                    return unscoped_forward(*inputs)

        if getattr(self.core_attention, "index_share", False) and getattr(
            self.config, "dsa_indexer_reuse_checkpoint_topk", False
        ):
            from megatron.core.transformer.experimental_attention_variant.dsa import (
                dsa_checkpoint_phase_wrapper,
            )

            # DSA reuses its first call's top-k in this checkpoint's replay (the reuse requires
            # IndexShare, so only a DSA core attention gets here).
            custom_forward = dsa_checkpoint_phase_wrapper(custom_forward)

        hidden_states = tensor_parallel.checkpoint(
            custom_forward,
            False,
            q_absorbed,
            k_compressed,
            hidden_states,
            q_compressed,
            attention_mask,
            up_v_weight,
            attn_mask_type,
        )

        return hidden_states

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
        """Forward pass for multi-latent attention with matrix absorption"""
        assert rotary_pos_emb is None, "Rotary position embeddings should not be passed into MLA."
        assert attention_bias is None, "Attention bias should not be passed into MLA."
        assert (
            rotary_pos_cos is None and rotary_pos_sin is None
        ), "MLA does not support Flash Decoding"
        assert not rotary_pos_cos_sin, "Flash-infer rope has not been tested with MLA."
        assert not (
            self.training and self.cache_mla_latents
        ), "cache_mla_latents conflicts with training."
        assert (
            inference_context is None and inference_params is None
        ), "Inference is not supported for AbsorbedMLA"
        if (
            getattr(self.core_attention, "mtp_latent_kv_share", False)
            and self.checkpoint_core_attention
            and self.training
        ):
            raise RuntimeError(
                "Repeated-MTP latent_kv sharing does not support selective core_attn recompute."
            )

        if getattr(self.config, "glm54_release_accuracy", False):
            if key_value_states is not None or self.linear_gate is not None:
                raise ValueError("GLM-5.4 release MLA requires ungated self-attention")
            return (
                self.core_attention.forward_release(
                    self, hidden_states, attention_mask, packed_seq_params, position_ids
                ),
                None,
            )

        # Set the right cp group for dynamic-cp. Downstream RoPE and CSA core
        # attention use self.pg_collection.cp, which must point at this
        # microbatch's dynamic CP group. Restored before returning.
        _orig_cp_group = self.pg_collection.cp
        self.pg_collection.cp = resolve_cp_group(_orig_cp_group, packed_seq_params)
        thd_packed_seq = packed_seq_params is not None and packed_seq_params.qkv_format == "thd"
        if (
            thd_packed_seq
            and self.pg_collection.cp is not None
            and get_pg_size(self.pg_collection.cp) > 1
            and packed_seq_params.cp_partition_mode != "zigzag"
        ):
            raise ValueError(
                "AbsorbedMLASelfAttention requires cp_partition_mode='zigzag'. "
                "CP partition conversion must be handled before entering AbsorbedMLA."
            )

        # =====================
        # Query, Key, and Value
        # =====================
        should_reuse_mtp_latent_kv = getattr(
            self.core_attention, "should_reuse_mtp_latent_kv", None
        )
        reuse_mtp_latent_kv = (
            should_reuse_mtp_latent_kv(packed_seq_params, attention_mask)
            if should_reuse_mtp_latent_kv is not None
            else False
        )
        mtp_latent_kv_kwargs = {}
        if reuse_mtp_latent_kv:
            mtp_latent_kv_kwargs["reuse_mtp_latent_kv"] = True
        qkv_linear_manager = off_interface(
            self.offload_qkv_linear and self.training, hidden_states, "qkv_linear"
        )
        with qkv_linear_manager as hidden_states:
            q_absorbed, kv_compressed, q_compressed = self.get_query_key_value_tensors(
                hidden_states,
                key_value_states,
                packed_seq_params,
                inference_context=inference_context,
                **mtp_latent_kv_kwargs,
            )
        # hidden_states is still consumed by core_attention (x=hidden_states) and optional gate.
        q_absorbed = qkv_linear_manager.group_offload(q_absorbed, forced_released_tensors=[])

        assert q_absorbed.is_contiguous()
        assert q_compressed.is_contiguous()
        assert kv_compressed is None or kv_compressed.is_contiguous()
        v_up_weight = self._get_v_up_weight()

        # ==================================
        # Core attention computation
        # ==================================
        core_attn_manager = off_interface(
            self.offload_core_attention and self.training, q_absorbed, "core_attn"
        )
        if self.checkpoint_core_attention and self.training:
            core_attn_out = self._checkpointed_attention_forward(
                q_absorbed,
                kv_compressed,
                hidden_states,
                q_compressed,
                attention_mask,
                v_up_weight,
                position_ids=position_ids,
                packed_seq_params=packed_seq_params,
            )
        else:
            with core_attn_manager as q_absorbed:
                core_attn_out = self.core_attention(
                    q_absorbed,
                    kv_compressed,
                    value=None,
                    attention_mask=attention_mask,
                    x=hidden_states,
                    qr=q_compressed,
                    up_v_weight=v_up_weight,
                    position_ids=position_ids,
                    packed_seq_params=packed_seq_params,
                    attn_mask_type=self.attn_mask_type,
                )

                # ==================================
                # Apply V up projection
                # ==================================
                core_consumed_v_up_projection = getattr(
                    self.core_attention, "consumes_absorbed_v_up_projection", False
                )
                core_attn_out = _apply_absorbed_v_up_projection(
                    core_attn_out,
                    v_up_weight,
                    self.num_attention_heads_per_partition,
                    self.config.kv_lora_rank,
                    self.config.v_head_dim,
                    core_consumed_v_up_projection,
                )
            # Do not force-release kv_compressed or q_compressed: kv_compressed may be shared
            # across loop visits or MTP depths, and q_compressed may have an inflight D2H copy
            # from qkv_linear. Dropping local refs releases unshared GPU storages safely.
            core_attn_out = core_attn_manager.group_offload(
                core_attn_out, forced_released_tensors=[]
            )

        if self.checkpoint_core_attention and self.training:
            core_consumed_v_up_projection = getattr(
                self.core_attention, "consumes_absorbed_v_up_projection", False
            )
            core_attn_out = _apply_absorbed_v_up_projection(
                core_attn_out,
                v_up_weight,
                self.num_attention_heads_per_partition,
                self.config.kv_lora_rank,
                self.config.v_head_dim,
                core_consumed_v_up_projection,
            )

        del q_absorbed, q_compressed

        core_attn_out = _restore_packed_thd_batch_dim(
            core_attn_out, hidden_states, packed_seq_params
        )

        assert core_attn_out.ndim == hidden_states.ndim
        assert core_attn_out.shape[0] == (
            hidden_states.shape[0] * self.config.tensor_model_parallel_size
        ), (
            f"{core_attn_out.shape[0]} != "
            f"{hidden_states.shape[0]} * "
            f"{self.config.tensor_model_parallel_size}"
        )
        assert core_attn_out.shape[1:-1] == hidden_states.shape[1:-1]
        assert core_attn_out.size(-1) == (
            self.config.v_head_dim * self.num_attention_heads_per_partition
        )

        if self.qkv_up_checkpoint is not None:
            self.qkv_up_checkpoint.discard_output_and_register_recompute(core_attn_out)
            self.qkv_up_checkpoint = None

        if self.linear_gate is not None:
            core_attn_out = self._project_and_apply_mla_output_gate(core_attn_out, hidden_states)

        # =================
        # Output. [sq, b, h]
        # =================
        attn_proj_manager = off_interface(
            self.offload_attn_proj and self.training, core_attn_out, "attn_proj"
        )
        with attn_proj_manager as core_attn_out:
            with self._mla_projection_context():
                output, bias = self.linear_proj(core_attn_out)
        output = attn_proj_manager.group_offload(output, forced_released_tensors=[core_attn_out])

        self.pg_collection.cp = _orig_cp_group
        return output, bias

    def _project_and_apply_mla_output_gate(
        self, core_attn_out: torch.Tensor, gate_input: torch.Tensor
    ) -> torch.Tensor:
        """Project the gate after V expansion, then apply it to the MLA output."""
        gate, _ = apply_module(self.linear_gate)(gate_input)
        return self._apply_mla_output_gate(core_attn_out, gate)

    def _apply_mla_output_gate(
        self, core_attn_out: torch.Tensor, gate: torch.Tensor
    ) -> torch.Tensor:
        """Dispatch to the compiled headwise or the eager / fused elementwise gate."""
        granularity = self.config.gated_attention_proj_granularity
        if granularity == 'headwise':
            return self._apply_mla_headwise_output_gate(core_attn_out, gate)
        # Match ordinary MLA's FP32 sigmoid followed by native-dtype multiplication.
        # Do not jit-fuse this elementwise path: preserve its eager cast/multiply
        # rounding and VJP; attention_output_gate_fusion runs the same math as one
        # Triton kernel per direction.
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

    def backward_dw(self) -> NoReturn:
        """Execute weight gradient computation."""
        self._backward_kv_proj()
        self._backward_q_proj()
        if self.linear_gate is not None:
            self.linear_gate.backward_dw()
        core_attention_backward_dw = getattr(self.core_attention, "backward_dw", None)
        if core_attention_backward_dw is not None:
            core_attention_backward_dw()
        self._backward_output_proj()

    def _backward_kv_proj(self):
        """Computes weight gradients of KV projection layers."""
        self.linear_kv_down_proj.backward_dw()

    def _backward_q_proj(self):
        """Computes weight gradients of Q projection layers."""
        if self.config.q_lora_rank is None:
            self.linear_q_proj.backward_dw()
        else:
            self.linear_q_down_proj.backward_dw()
            self.linear_q_up_proj.backward_dw()

    def _backward_output_proj(self):
        """Computes weight gradients of output projection layer."""
        self.linear_proj.backward_dw()

    def set_for_recompute_input_layernorm(self):
        """Set the attention layer for recompute input_layernorm. Only needed for fp8/fp4."""
        from megatron.core.extensions.transformer_engine import set_save_original_input

        if self.config.q_lora_rank is not None:
            set_save_original_input(self.linear_q_down_proj)
        set_save_original_input(self.linear_kv_down_proj)
        if self.linear_gate is not None:
            set_save_original_input(self.linear_gate)

    def clip_qk(self):
        """
        QK Clipping is a technique to clip the query and key attention logits to prevent the
        attention logits from exploding. Per MuonClip usage, we update the weight by calling this
        function after Muon optimizer step.
        """
        raise NotImplementedError("clip_qk is not implemented for AbsorbedMLA")
