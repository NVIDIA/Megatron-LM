# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Kimi Delta Attention, a channel-wise Gated DeltaNet variant."""

import math
from dataclasses import dataclass
from functools import partial
from typing import Optional

import torch
import torch.nn.functional as F

from megatron.core import tensor_parallel
from megatron.core.context_parallel_layout import convert_module_input_tensors_cp_partition_mode
from megatron.core.fp8_utils import get_fp8_align_size, get_fp8_disabled_context, is_mxfp8tensor
from megatron.core.inference.contexts import BaseInferenceContext
from megatron.core.jit import jit_fuser
from megatron.core.packed_seq_params import PackedSeqParams, resolve_cp_group
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.ssm.gated_delta_net.common import (
    HAVE_FLA,
    GatedDeltaNetSubmodules,
    _build_with_kda_fp8_disabled,
    _GDNBase,
    _kda_fp8_disabled,
    a2a_cp_to_hp,
    a2a_hp_to_cp,
    build_cp_context,
    causal_conv1d,
    conv_and_recurrence_macs_per_token,
    get_parameter_local_cp,
)
from megatron.core.ssm.kda_layer_config import KDALayerConfig
from megatron.core.transformer.attention import QKVLayout
from megatron.core.transformer.attention_output_gate import apply_attention_output_gate
from megatron.core.transformer.identity_op import IdentityOp
from megatron.core.transformer.module import mark_keep_in_fp32
from megatron.core.transformer.spec_utils import ModuleSpec
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.transformer.utils import use_te_checkpoint
from megatron.core.utils import deprecate_inference_params, nvtx_range_pop, nvtx_range_push

try:
    from fla.modules.fused_norm_gate import rms_norm_gated
    from fla.ops.kda import chunk_kda

    # KDA also relies on the shared FLA convolution, normalization, and CP helpers.
    HAVE_FLA_KDA = HAVE_FLA
except ImportError:  # pragma: no cover
    chunk_kda = None
    HAVE_FLA_KDA = False

try:
    from megatron.core.fusions.fused_pre_kda import KDAReplayState, fused_streamed_pre_kda
except ImportError:
    fused_streamed_pre_kda = None


class _SharedProjectionInput(torch.autograd.Function):
    """Share MXFP8 storage without grouping projection gradients before the residual."""

    @staticmethod
    def forward(ctx, hidden_states, quantized):
        """Give this projection a separate autograd edge to the original activation."""
        return quantized.detach()

    @staticmethod
    def backward(ctx, grad):
        """TE returns the gradient in the original activation dtype."""
        return grad, None


@dataclass
class KimiDeltaAttentionSubmodules(GatedDeltaNetSubmodules):
    """Submodules used by Kimi Delta Attention."""

    beta_proj: ModuleSpec | type = IdentityOp

    # Optional separate F-decay and output-gate projections: full-rank (f_proj / g_proj)
    # or low-rank two-stage (f_a_proj -> f_b_proj / g_a_proj -> g_b_proj).
    f_proj: ModuleSpec | type = IdentityOp
    f_a_proj: ModuleSpec | type = IdentityOp
    f_b_proj: ModuleSpec | type = IdentityOp
    g_proj: ModuleSpec | type = IdentityOp
    g_a_proj: ModuleSpec | type = IdentityOp
    g_b_proj: ModuleSpec | type = IdentityOp


class KimiDeltaAttention(_GDNBase):
    """Channel-wise Gated DeltaNet variant with configurable KDA projections.

    KDA supports the historical fused Q/K/V/F/G input projection, two-stage gates
    (``KDALayerConfig.kda_two_stage_gates``: head-dim latent f_b(f_a(x)) / g_b(g_a(x))
    gates with a QKV-only input projection) and full-rank or bias-free low-rank F-decay
    and output-gate projections (``kda_f_lora_rank`` / ``kda_gate_lora_rank``). When
    neither separate projection is enabled, the fused input projection is preserved for
    checkpoint compatibility. Training supports equal query/key and value head layouts;
    recurrent inference remains unsupported.
    """

    def estimate_flops(
        self,
        *,
        total_real_tokens_in_batch: float,
        seqlen_squared_sum_in_batch: float,
        include_backward: bool = False,
    ) -> float:
        """Estimate KDA projections, QKV convolution, and the channel-wise delta rule."""
        config = self.config
        heads = config.linear_num_key_heads
        head_dim = config.linear_key_head_dim
        channels = heads * head_dim  # KDA uses the same head geometry for Q, K, and V.
        hidden = config.hidden_size

        # QKV input, per-head beta, and output projections.
        projection_macs = hidden * (3 * channels + heads) + channels * hidden
        if config.kda_two_stage_gates:
            gate_macs = 2 * head_dim * (hidden + channels)
        else:
            gate_macs = 2 * hidden * channels
        delta_macs = conv_and_recurrence_macs_per_token(
            config.linear_conv_kernel_dim, 3 * channels, head_dim, channels
        )
        forward = 2 * total_real_tokens_in_batch * (projection_macs + gate_macs + delta_macs)
        return (3 if include_backward else 1) * forward

    def __init__(
        self,
        config: TransformerConfig,
        submodules: KimiDeltaAttentionSubmodules,
        layer_number: int | None = None,
        bias: bool = False,
        conv_bias: bool = False,
        conv_init: float | None = None,
        use_qk_l2norm: bool = True,
        A_init_range: tuple[float, float] = (1, 16),
        pg_collection: ProcessGroupCollection | None = None,
        *,
        name: str | None = None,
        cp_comm_type: str | None = None,
        pp_layer_offset: Optional[int] = None,
        is_mtp_layer: bool = False,
    ) -> None:
        if isinstance(config, KDALayerConfig):
            # Hybrid layer configs are copied with from_config, which skips __post_init__.
            config.validate_kda()
        if not HAVE_FLA or not HAVE_FLA_KDA:  # pragma: no cover
            raise ImportError(
                "FLA KDA is not installed. Install flash-linear-attention with KDA support."
            )
        if config.gdn_pre_gated_delta_rule_fusion and fused_streamed_pre_kda is None:
            raise ImportError(
                "gdn_pre_gated_delta_rule_fusion for KDA requires the streamed "
                "fusion dependencies, including causal-conv1d."
            )

        # Non-hybrid models build KDA from a plain TransformerConfig, which has no
        # two-stage gate setting, so read it with a direct-gate default.
        self.two_stage_gates = getattr(config, "kda_two_stage_gates", False)
        if self.two_stage_gates and (
            config.kda_f_lora_rank is not None or config.kda_gate_lora_rank is not None
        ):
            raise ValueError(
                "kda_two_stage_gates pins the F-decay / output-gate latent width to the head "
                "dimension and cannot be combined with kda_f_lora_rank / kda_gate_lora_rank."
            )

        if config.fp8 and not _kda_fp8_disabled(config):
            fp8_align_size = get_fp8_align_size(config.fp8_recipe)
            for field_name in ("kda_f_lora_rank", "kda_gate_lora_rank"):
                rank = getattr(config, field_name)
                if rank is not None and rank % fp8_align_size != 0:
                    raise ValueError(
                        f"KDA requires {field_name} to be a multiple of "
                        f"{fp8_align_size} under FP8, got {rank}."
                    )

        super().__init__(
            config=config,
            submodules=submodules,
            layer_number=layer_number,
            bias=bias,
            conv_bias=conv_bias,
            conv_init=conv_init,
            use_qk_l2norm=use_qk_l2norm,
            A_init_range=A_init_range,
            pg_collection=pg_collection,
            name=name,
            cp_comm_type=cp_comm_type,
            pp_layer_offset=pp_layer_offset,
            is_mtp_layer=is_mtp_layer,
        )

        self.in_proj.weight.qkv_layout = self._get_in_proj_qkv_layout()

        # Separate F-decay projection. Two-stage gates (GLM-5.3-Flash) pin the latent width
        # to the head dimension and follow ``bias``; the Kimi-K3 low-rank projections use the
        # configured rank and stay bias-free, and a None rank keeps the projection full-rank.
        # The down projection is replicated across TP and the up projection is sharded by head.
        separate_proj_bias = bias if self.two_stage_gates else False
        if not self.use_legacy_fused_projections:
            if self.f_latent_dim is None:
                self.f_proj = _build_with_kda_fp8_disabled(
                    self.config,
                    submodules.f_proj,
                    self.hidden_size,
                    self.qk_dim,
                    config=self.config,
                    init_method=self.config.init_method,
                    gather_output=False,
                    bias=False,
                    skip_bias_add=False,
                    is_expert=False,
                    tp_comm_buffer_name="f_proj",
                    tp_group=self.pg_collection.tp,
                    name=(name + ".f_proj") if name is not None else None,
                )
            else:
                self.f_a_proj = _build_with_kda_fp8_disabled(
                    self.config,
                    submodules.f_a_proj,
                    self.hidden_size,
                    self.f_latent_dim,
                    config=self.config,
                    init_method=self.config.init_method,
                    parallel_mode="duplicated",
                    bias=separate_proj_bias,
                    skip_bias_add=False,
                    skip_weight_param_allocation=False,
                    is_expert=False,
                    name=(name + ".f_a_proj") if name is not None else None,
                )
                self.f_b_proj = _build_with_kda_fp8_disabled(
                    self.config,
                    submodules.f_b_proj,
                    self.f_latent_dim,
                    self.qk_dim,
                    config=self.config,
                    init_method=self.config.init_method,
                    gather_output=False,
                    bias=separate_proj_bias,
                    skip_bias_add=False,
                    is_expert=False,
                    tp_comm_buffer_name="f_b_proj",
                    tp_group=self.pg_collection.tp,
                    name=(name + ".f_b_proj") if name is not None else None,
                )

        # KDA keeps beta in a separate projection so its checkpoint layout remains
        # independent from the Q/K/V(/F/G) projection. Beta has only one scalar per key
        # head. Keep this small projection replicated across TP ranks so MXFP8 quantizes the
        # globally aligned output dimension rather than a potentially unaligned local shard
        # (for example, 96 / TP2 = 48). Under sequence parallelism it consumes this rank's
        # sequence shard like the other projections and _forward_compute all-to-alls its
        # narrow output into the head-parallel layout, so the replicated weight only sees
        # local tokens and its gradient is completed by the sequence-parallel
        # parameter-gradient all-reduce (the duplicated TELinear sets the
        # ``sequence_parallel`` parameter attribute).
        self.beta_proj = _build_with_kda_fp8_disabled(
            self.config,
            submodules.beta_proj,
            self.hidden_size,
            self.num_key_heads,
            config=self.config,
            init_method=self.config.init_method,
            parallel_mode="duplicated",
            bias=bias,
            skip_bias_add=False,
            skip_weight_param_allocation=False,
            is_expert=False,
            name=(name + ".beta_proj") if name is not None else None,
        )

        # Separate output-gate projection, laid out like the F-decay projection above.
        if not self.use_legacy_fused_projections:
            if self.gate_latent_dim is None:
                self.g_proj = _build_with_kda_fp8_disabled(
                    self.config,
                    submodules.g_proj,
                    self.hidden_size,
                    self.v_dim,
                    config=self.config,
                    init_method=self.config.init_method,
                    gather_output=False,
                    bias=False,
                    skip_bias_add=False,
                    is_expert=False,
                    tp_comm_buffer_name="g_proj",
                    tp_group=self.pg_collection.tp,
                    name=(name + ".g_proj") if name is not None else None,
                )
            else:
                self.g_a_proj = _build_with_kda_fp8_disabled(
                    self.config,
                    submodules.g_a_proj,
                    self.hidden_size,
                    self.gate_latent_dim,
                    config=self.config,
                    init_method=self.config.init_method,
                    parallel_mode="duplicated",
                    bias=separate_proj_bias,
                    skip_bias_add=False,
                    skip_weight_param_allocation=False,
                    is_expert=False,
                    name=(name + ".g_a_proj") if name is not None else None,
                )
                self.g_b_proj = _build_with_kda_fp8_disabled(
                    self.config,
                    submodules.g_b_proj,
                    self.gate_latent_dim,
                    self.v_dim,
                    config=self.config,
                    init_method=self.config.init_method,
                    gather_output=False,
                    bias=separate_proj_bias,
                    skip_bias_add=False,
                    is_expert=False,
                    tp_comm_buffer_name="g_b_proj",
                    tp_group=self.pg_collection.tp,
                    name=(name + ".g_b_proj") if name is not None else None,
                )

        # These kernel parameters participate in FP32 gate math and must remain
        # FP32 through model casting, optimizer construction, and checkpointing.
        mark_keep_in_fp32(self.dt_bias)
        mark_keep_in_fp32(self.A_log)

        # Pass raw g to FLA and let the KDA kernel apply A_log and dt_bias.
        self.use_gate_in_kernel = True

        # Rebuild the fused norm locally. TE must retain the original input so the
        # norm checkpoint can also release the projection's saved activation.
        if (
            config.kda_pre_gdr_memory_efficient
            and config.gdn_gated_output_norm_fusion
            and not self.recompute_gdn
            and config.recompute_granularity != "full"
            and config.linear_cp_mode == "chunkwise"
            and config.fp8
            and config.fp8_recipe == "mxfp8"
            and not _kda_fp8_disabled(config)
            and hasattr(self.out_proj, "save_original_input")
        ):
            from megatron.core.extensions.transformer_engine import set_save_original_input

            set_save_original_input(self.out_proj)
            self.recompute_norm_out = True

    def _setup_variant_attrs(self) -> None:
        """Set KDA dimensions, projection checkpoint metadata, and kernel callable."""

        self.gdn_pre_gated_delta_rule_fusion = self.config.gdn_pre_gated_delta_rule_fusion
        if self.config.deterministic_mode and self.gdn_pre_gated_delta_rule_fusion:
            raise ValueError(
                "Pre-GDR fusion is non-deterministic, but deterministic_mode=True. "
                "Disable gdn_pre_gated_delta_rule_fusion or deterministic_mode."
            )
        if self.two_stage_gates and self.gdn_pre_gated_delta_rule_fusion:
            raise NotImplementedError(
                "gdn_pre_gated_delta_rule_fusion is not supported with kda_two_stage_gates: "
                "the fused pre-GDR path applies QK L2 normalization before the kernel, while "
                "two-stage gates normalize inside the KDA kernel."
            )

        # Latent widths of the separate F-decay / output-gate projections (None = full rank).
        # Two-stage gates pin them to the head dimension; Kimi-K3 uses the configured ranks.
        if self.two_stage_gates:
            self.f_latent_dim = self.key_head_dim
            self.gate_latent_dim = self.value_head_dim
        else:
            self.f_latent_dim = self.config.kda_f_lora_rank
            self.gate_latent_dim = self.config.kda_gate_lora_rank
        self.use_legacy_fused_projections = (
            not self.two_stage_gates
            and self.config.kda_f_lora_rank is None
            and self.config.kda_gate_lora_rank is None
        )

        if self.use_legacy_fused_projections:
            # Preserve the original input-projection shape and distributed-checkpoint
            # split keys so existing KDA checkpoints load without migration.
            self.in_proj_extra_dim = self.qk_dim
            self.in_proj_split_names = ["query", "key", "value", "g", "gate"]
            self.in_proj_split_sections = (
                self.qk_dim_local_tp,
                self.qk_dim_local_tp,
                self.v_dim_local_tp,
                self.qk_dim_local_tp,
                self.v_dim_local_tp,
            )
        else:
            # Two-stage-gate and low-rank-enabled layouts keep only Q/K/V in the fused
            # projection.
            self.in_proj_extra_dim = 0
            self.in_proj_split_names = ["query", "key", "value"]
            self.in_proj_split_sections = (
                self.qk_dim_local_tp,
                self.qk_dim_local_tp,
                self.v_dim_local_tp,
            )

        self.dt_bias_dim = self.qk_dim_local_tp
        self.a_log_dim = self.num_k_heads_local_tp
        self.gate_params_dtype = torch.float32
        self.gated_delta_rule = chunk_kda

    def _get_in_proj_qkv_layout(self) -> QKVLayout:
        """Describe KDA's rank-major packed input projection for Muon splitting."""

        per_head_split_shapes = (
            (self.key_head_dim,) * self.num_k_heads_local_tp
            + (self.key_head_dim,) * self.num_k_heads_local_tp
            + (self.value_head_dim,) * self.num_v_heads_local_tp
        )
        if self.use_legacy_fused_projections:
            # The legacy packed projection also contains per-key-head decay gates and
            # per-value-head output gates; split those rows on the same physical heads.
            per_head_split_shapes += (self.key_head_dim,) * self.num_k_heads_local_tp + (
                self.value_head_dim,
            ) * self.num_v_heads_local_tp

        projection_split_shapes = tuple(self.in_proj_split_sections)
        assert sum(per_head_split_shapes) == sum(projection_split_shapes)
        return QKVLayout(
            # GDN input-projection rows are physically packed rank-major: each TP rank owns
            # one complete local Q/K/V[/g/gate] group.
            num_groups=self.tp_size,
            projection_split_shapes=projection_split_shapes,
            per_head_split_shapes=per_head_split_shapes,
        )

    def _get_in_proj_dim(self) -> int:
        """Return the legacy fused width, or the QKV-only width with separate F/G projections."""

        if self.use_legacy_fused_projections:
            return super()._get_in_proj_dim()
        return self.qk_dim * 2 + self.v_dim

    def _get_feat_dim_split(self, cp_size_headwise: int) -> tuple[int, int, int]:
        """Return KDA qkv/raw-g/output-gate split sizes for runtime headwise CP."""

        return (
            (self.qk_dim_local_tp * 2 + self.v_dim_local_tp) // cp_size_headwise,
            self.qk_dim_local_tp // cp_size_headwise,
            self.v_dim_local_tp // cp_size_headwise,
        )

    def _reset_dt_bias(self) -> None:
        """Initialize the KDA channel-wise step-size bias in inverse-softplus space."""

        dt_min, dt_max, dt_init_floor = 0.001, 0.1, 1e-4
        dt = torch.exp(
            torch.rand(self.dt_bias_dim, device=self.dt_bias.device, dtype=self.dt_bias.dtype)
            * (math.log(dt_max) - math.log(dt_min))
            + math.log(dt_min)
        ).clamp(min=dt_init_floor)
        self.dt_bias.data.copy_(dt + torch.log(-torch.expm1(-dt)))

    @jit_fuser
    def _compute_gates(
        self,
        A_log_local_cp: torch.Tensor,
        dt_bias_local_cp: torch.Tensor,
        batch: int,
        seq_len: int,
        *gate_feats: tuple[torch.Tensor],
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Shape the raw channel-wise decay gate and activate the write strength."""

        # ``gate_feats`` follows the KDA pre-GDR order: raw g, then separate beta.
        raw_g, beta = gate_feats
        num_key_heads = A_log_local_cp.numel()
        raw_g = raw_g.reshape(batch, seq_len, num_key_heads, self.key_head_dim)
        beta = beta.reshape(batch, seq_len, num_key_heads).float().sigmoid()
        return raw_g, {"beta": beta.contiguous()}

    def _apply_gated_norm(self, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        """Apply output RMSNorm and KDA's sigmoid gate, optionally fused."""
        if self.config.gdn_gated_output_norm_fusion:
            from megatron.core.fusions.fused_gated_norm import fused_gated_norm, validate_gated_norm

            validate_gated_norm(self, x, gate, gate_activation="sigmoid")
            return fused_gated_norm(
                x,
                gate,
                self.out_norm.weight,
                self.out_norm.eps,
                self.out_norm.zero_centered_gamma,
                gate_activation="sigmoid",
            ).reshape(-1, self.value_head_dim)
        return self._apply_gated_norm_unfused(x, gate)

    @jit_fuser
    def _apply_gated_norm_unfused(self, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        """Apply per-head RMSNorm followed by KDA's sigmoid output gate."""

        x_dtype = x.dtype
        x = x.reshape(-1, self.value_head_dim)
        if self.two_stage_gates:
            # Round only after both normalization and sigmoid gating.
            gate = gate.reshape(-1, self.value_head_dim)
            weight = self.out_norm.weight
            if self.config.layernorm_zero_centered_gamma:
                weight = weight + 1
            return rms_norm_gated(
                x, gate, weight, None, activation="sigmoid", eps=self.config.layernorm_epsilon
            )
        # Keep the direct-gate graph order (norm, then gate reshape) so the compiled
        # rounding matches the pinned upstream primitive.
        x = self.out_norm(x)
        gate = gate.reshape(-1, self.value_head_dim)
        return apply_attention_output_gate(x, gate, 'elementwise', cast_mode='none').to(x_dtype)

    def _shared_projection_input(self, x: torch.Tensor) -> torch.Tensor:
        """Quantize once for the pointwise TE projections that read the same activation."""
        if (
            self.config.fp8_recipe != "mxfp8"
            or not self.config.fp8
            or self.config.sequence_parallel
            or _kda_fp8_disabled(self.config)
            or x.dtype != torch.bfloat16
            or is_mxfp8tensor(x)
            or not x.is_contiguous()
        ):
            return x

        from transformer_engine.pytorch.fp8 import FP8GlobalStateManager

        from megatron.core.extensions.transformer_engine import TELinear

        if not FP8GlobalStateManager.is_fp8_enabled():
            return x
        recipe = FP8GlobalStateManager.get_fp8_recipe()
        # Respect module-specific precision overrides and input layernorm recomputation.
        if not recipe.mxfp8() or any(
            not isinstance(proj, TELinear)
            or proj.te_quant_params is not None
            or getattr(proj, "save_original_input", False)
            for proj in self._projections_reading_hidden_states()
        ):
            return x

        import transformer_engine_torch as tex
        from transformer_engine.pytorch.tensor.mxfp8_tensor import MXFP8Quantizer

        quantizer = MXFP8Quantizer(fp8_dtype=tex.DType.kFloat8E4M3, rowwise=True, columnwise=True)
        quantizer.optimize_for_gemm = True
        return quantizer(x.detach())

    def _proj(self, proj, x):
        """Apply a projection GEMM, forcing BF16 when kda_disable_fp8 is set.

        vLLM rollout keeps every KDA projection in BF16 (the checkpoint stores them
        BF16 with no FP8 scales), so the actor must match to keep actor<->rollout
        pearson sharp under FP8 hybrid training."""
        if _kda_fp8_disabled(self.config):
            with get_fp8_disabled_context(self.config):
                return proj(x)
        return proj(x)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
        inference_context: Optional[BaseInferenceContext] = None,
        packed_seq_params: Optional[PackedSeqParams] = None,
        sequence_len_offset: Optional[int] = None,
        *,
        pg_collection: Optional[ProcessGroupCollection] = None,
        inference_params: Optional[BaseInferenceContext] = None,
        strict_runtime_validation: bool = True,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Run the configurable-projection KDA training path.

        Chunkwise CP converts its input to the contiguous layout here and restores the caller's
        layout on output. Headwise CP expects zigzag-partitioned inputs.
        """

        del attention_mask, sequence_len_offset, kwargs
        inference_context = deprecate_inference_params(inference_context, inference_params)

        active_pg_collection = pg_collection if pg_collection is not None else self.pg_collection
        base_cp_group = active_pg_collection.cp
        cp_group = resolve_cp_group(base_cp_group, packed_seq_params)
        if self.config.linear_cp_mode == "chunkwise":
            cp_group_chunkwise = cp_group
            cp_group_headwise = None
        elif self.config.linear_cp_mode == "headwise":
            cp_group_chunkwise = None
            cp_group_headwise = cp_group
        elif cp_group.size() == 1:
            cp_group_chunkwise = None
            cp_group_headwise = None
        else:
            raise ValueError(
                f"Unsupported linear_cp_mode {self.config.linear_cp_mode!r}; "
                "expected 'headwise' or 'chunkwise'."
            )

        cp_size_chunkwise = cp_group_chunkwise.size() if cp_group_chunkwise is not None else 1
        cp_size_headwise = cp_group_headwise.size() if cp_group_headwise is not None else 1
        cp_size_runtime = cp_group.size()
        back_to_input_converter = None
        if self.config.linear_cp_mode == "chunkwise":
            hidden_states, back_to_input_converter = convert_module_input_tensors_cp_partition_mode(
                hidden_states=hidden_states,
                packed_seq_params=packed_seq_params,
                cp_group=cp_group_chunkwise,
                tp_group=self.tp_group,
                tp_cp_group=getattr(active_pg_collection, "tp_cp", None),
                target_partition_mode="contiguous",
                sequence_parallel=self.config.sequence_parallel,
                config=self.config,
            )

        seq_len_local, batch, _ = hidden_states.shape
        seq_len_post_headwise = seq_len_local * self.sp_size * cp_size_headwise
        seq_len_global = seq_len_post_headwise * cp_size_chunkwise

        if inference_context is not None:
            assert (
                inference_context.is_static_batching()
            ), "KimiDeltaAttention does not currently support dynamic inference batching."
            assert not self.config.sequence_parallel
            raise NotImplementedError("KimiDeltaAttention does not support inference for now.")

        if strict_runtime_validation:
            if cp_size_chunkwise > 1:
                if batch > 1:
                    raise ValueError(
                        "KDA chunkwise CP with SBHD inputs currently requires "
                        "micro_batch_size == 1 when cp_context is used. Use packed THD input "
                        "or micro_batch_size=1."
                    )
                if self.config.deterministic_mode or causal_conv1d is None:
                    raise NotImplementedError(
                        "KDA chunkwise CP requires the causal_conv1d path to exchange "
                        "convolution history across ranks; the deterministic/fallback "
                        "convolution is not valid for chunkwise CP."
                    )
                if self.config.gdn_conv_pad_alignment is not None:
                    raise ValueError(
                        "gdn_conv_pad_alignment is incompatible with KDA chunkwise CP. "
                        "Padding chunk-local causal-conv inputs can change later chunk numerics."
                    )

        if cp_size_headwise > 1 and (
            (
                packed_seq_params is not None
                and packed_seq_params.qkv_format == "thd"
                and packed_seq_params.cp_partition_mode != "zigzag"
            )
            or (
                (packed_seq_params is None or packed_seq_params.qkv_format != "thd")
                and self.config.cp_partition_mode != "zigzag"
            )
        ):
            raise ValueError(
                "KimiDeltaAttention with headwise CP requires zigzag layout. CP partition "
                "conversion must be handled before calling KimiDeltaAttention."
            )

        if packed_seq_params is not None and packed_seq_params.qkv_format == "thd":
            if batch != 1:
                raise ValueError("Packed KDA expects batch dimension to be 1.")
            if self.config.deterministic_mode or causal_conv1d is None:
                raise ValueError(
                    "Packed KDA requires causal_conv1d and deterministic_mode=False. "
                    "The convolution fallback does not support sequence boundaries."
                )
            cu_seqlens_q = self._resolve_cu_seqlens(
                packed_seq_params.cu_seqlens_q_padded,
                packed_seq_params.cu_seqlens_q,
                seq_len_global,
                "cu_seqlens_q",
                cp_size=cp_size_runtime,
                strict_runtime_validation=strict_runtime_validation,
            )
            cu_seqlens_kv = self._resolve_cu_seqlens(
                packed_seq_params.cu_seqlens_kv_padded,
                packed_seq_params.cu_seqlens_kv,
                seq_len_global,
                "cu_seqlens_kv",
                cp_size=cp_size_runtime,
                strict_runtime_validation=strict_runtime_validation,
            )
            if strict_runtime_validation:
                self._validate_packed_cu_seqlens(cu_seqlens_q, cu_seqlens_kv)
        else:
            cu_seqlens_q = None

        if cp_size_chunkwise > 1:
            if build_cp_context is None:
                raise ImportError(
                    "FLA chunkwise context parallelism requires fla.ops.cp.build_cp_context. "
                    "Install an FLA build that provides the CP extension, or use CP=1/headwise CP."
                )
            if cu_seqlens_q is None:
                # A runtime CP group can change between microbatches.  Its context embeds the
                # communicator, so never reuse a cached SBHD context for dynamic CP metadata.
                use_cached_context = packed_seq_params is None or packed_seq_params.cp_group is None
                cache_key = (seq_len_global, batch)
                cached = (
                    self._chunkwise_cp_context_cache.get(cache_key) if use_cached_context else None
                )
                if cached is None:
                    cached_cu_seqlens = (
                        torch.arange(
                            batch + 1, device=torch.cuda.current_device(), dtype=torch.long
                        )
                        * seq_len_global
                    )
                    cached_ctx = build_cp_context(
                        cu_seqlens=cached_cu_seqlens,
                        group=cp_group_chunkwise,
                        conv1d_kernel_size=self.conv_kernel_dim,
                    )
                    cached = (cached_cu_seqlens, cached_ctx)
                    if use_cached_context:
                        self._chunkwise_cp_context_cache[cache_key] = cached
                cu_seqlens_q, chunkwise_cp_context = cached
            else:
                chunkwise_cp_context = build_cp_context(
                    cu_seqlens=cu_seqlens_q,
                    group=cp_group_chunkwise,
                    conv1d_kernel_size=self.conv_kernel_dim,
                )
        else:
            chunkwise_cp_context = None

        if self.recompute_gdn and self.training:

            def _checkpointed_compute(hidden_states):
                return self._forward_compute(
                    hidden_states,
                    batch,
                    seq_len_post_headwise,
                    cp_size_headwise,
                    cp_group_headwise,
                    cp_size_chunkwise,
                    cp_group_chunkwise,
                    cu_seqlens_q,
                    packed_seq_params,
                    chunkwise_cp_context,
                    strict_runtime_validation,
                )

            # Quantized recompute must restore TE's FP8/FP4 state, matching the
            # selective MLP and MoE recompute paths.
            if use_te_checkpoint(self.config):
                # Import here to avoid a circular dependency.
                from megatron.core.extensions.transformer_engine import te_checkpoint

                out, out_bias = te_checkpoint(
                    _checkpointed_compute,
                    False,
                    tensor_parallel.random.get_cuda_rng_tracker,
                    active_pg_collection.tp,
                    hidden_states,
                )
            else:
                out, out_bias = tensor_parallel.checkpoint(
                    _checkpointed_compute, False, hidden_states
                )
        else:
            out, out_bias = self._forward_compute(
                hidden_states,
                batch,
                seq_len_post_headwise,
                cp_size_headwise,
                cp_group_headwise,
                cp_size_chunkwise,
                cp_group_chunkwise,
                cu_seqlens_q,
                packed_seq_params,
                chunkwise_cp_context,
                strict_runtime_validation,
            )

        if back_to_input_converter is not None:
            out = back_to_input_converter.convert(
                out, seq_dim=0, sequence_parallel=self.config.sequence_parallel
            )

        return out, out_bias

    def _forward_compute(
        self,
        hidden_states,
        batch,
        seq_len_post_headwise,
        cp_size_headwise,
        cp_group_headwise,
        cp_size_chunkwise,
        cp_group_chunkwise,
        cu_seqlens_q,
        packed_seq_params,
        chunkwise_cp_context,
        strict_runtime_validation,
    ):
        """Core KDA computation (projections -> conv1d -> KDA -> norm -> out_proj)."""

        pre_kda_checkpoint = None
        expand_f = None
        if (
            self.gdn_pre_gated_delta_rule_fusion
            and self.config.kda_pre_gdr_memory_efficient
            and self.training
            and torch.is_grad_enabled()
            and not self.recompute_gdn
            and self.config.recompute_granularity != "full"
        ):
            # Save the narrow F latent instead of the expanded decay. Keep projection
            # collectives outside the replay when using headwise CP or sequence parallelism.
            if (
                self.f_latent_dim is not None
                and self.f_latent_dim < self.qk_dim_local_tp
                and cp_size_headwise == 1
                and not self.config.sequence_parallel
                and not self.config.fp4
            ):
                expand_f = partial(self._proj, self.f_b_proj)
            pre_kda_checkpoint = tensor_parallel.CheckpointWithoutOutput(
                fp8=self.config.fp8 if expand_f is not None else None,
                retain_input_tensors=not self.use_legacy_fused_projections,
            )

        nvtx_range_push(suffix="in_proj")
        shared = (
            self._shared_projection_input(hidden_states)
            if pre_kda_checkpoint is not None
            else hidden_states
        )

        def projection_input():
            if shared is hidden_states:
                return hidden_states
            return _SharedProjectionInput.apply(hidden_states, shared)

        raw_g = None
        gate = None

        # TODO: Overlap each projection GEMM with its headwise-CP A2A.
        if self.use_legacy_fused_projections:
            qkvfg, _ = self._proj(self.in_proj, projection_input())
            qkv_or_qkvfg, thd_cp_a2a_inv = a2a_cp_to_hp(
                qkvfg,
                self.in_proj_split_sections,
                cp_size_headwise,
                cp_group_headwise,
                cu_seqlens_q,
                seq_len_post_headwise,
                packed_seq_params,
            )
        else:
            qkv, _ = self._proj(self.in_proj, projection_input())
            qkv_or_qkvfg, thd_cp_a2a_inv = a2a_cp_to_hp(
                qkv,
                self.in_proj_split_sections,
                cp_size_headwise,
                cp_group_headwise,
                cu_seqlens_q,
                seq_len_post_headwise,
                packed_seq_params,
            )
            if self.f_latent_dim is None:
                raw_g, _ = self._proj(self.f_proj, projection_input())
            else:
                f_latent, _ = self._proj(self.f_a_proj, projection_input())
                if expand_f is not None:
                    raw_g = f_latent
                else:
                    raw_g, _ = self._proj(self.f_b_proj, f_latent)
            raw_g, _ = a2a_cp_to_hp(
                raw_g,
                (self.qk_dim_local_tp,),
                cp_size_headwise,
                cp_group_headwise,
                cu_seqlens_q,
                seq_len_post_headwise,
                packed_seq_params,
            )
            if self.gate_latent_dim is None:
                gate, _ = self._proj(self.g_proj, projection_input())
            else:
                gate_latent, _ = self._proj(self.g_a_proj, projection_input())
                gate, _ = self._proj(self.g_b_proj, gate_latent)
            gate, _ = a2a_cp_to_hp(
                gate,
                (self.v_dim_local_tp,),
                cp_size_headwise,
                cp_group_headwise,
                cu_seqlens_q,
                seq_len_post_headwise,
                packed_seq_params,
            )
        beta, _ = self._proj(self.beta_proj, projection_input())
        if self.config.sequence_parallel:
            # The replicated projection ran on this rank's sequence shard. Exchange its
            # [S/TP, B, H_k] output for the head-parallel [S, B, H_k/TP] layout with one
            # all-to-all of the beta values: H_k columns instead of all-gathering the
            # hidden_size-wide input (96 vs 7168 for Kimi-K3). Its backward is the inverse
            # all-to-all, which hands every rank the complete gradient of its own tokens.
            beta = tensor_parallel.all_to_all_sp2hp(beta, group=self.pg_collection.tp)
            beta = beta.view(
                hidden_states.shape[0] * self.sp_size, batch, self.num_k_heads_local_tp
            )
        else:
            beta = tensor_parallel.scatter_to_tensor_model_parallel_region(
                beta, group=self.pg_collection.tp
            )
        beta, _ = a2a_cp_to_hp(
            beta,
            (self.num_k_heads_local_tp,),
            cp_size_headwise,
            cp_group_headwise,
            cu_seqlens_q,
            seq_len_post_headwise,
            packed_seq_params,
        )
        nvtx_range_pop(suffix="in_proj")

        if self.gdn_pre_gated_delta_rule_fusion:
            nvtx_range_push(suffix="fused_streamed_pre_kda")
            seq_idx = (
                packed_seq_params.seq_idx
                if packed_seq_params is not None
                and packed_seq_params.qkv_format == "thd"
                and cp_size_chunkwise == 1
                else None
            )
            fused_cu_seqlens_q = (
                cu_seqlens_q
                if packed_seq_params is not None and packed_seq_params.qkv_format == "thd"
                else None
            )
            query, key, value, gate, beta, raw_g, A_log, dt_bias = self._fused_streamed_pre_kda(
                qkv_or_qkvfg,
                beta,
                cu_seqlens_q=fused_cu_seqlens_q,
                seq_idx=seq_idx,
                checkpoint=pre_kda_checkpoint,
                expand_f=expand_f,
                cp_group=cp_group_chunkwise if cp_size_chunkwise > 1 else None,
                cp_group_headwise=cp_group_headwise,
                cp_size_headwise=cp_size_headwise,
                raw_g=raw_g,
                gate=gate,
                strict_runtime_validation=strict_runtime_validation,
            )
            nvtx_range_pop(suffix="fused_streamed_pre_kda")
        else:
            nvtx_range_push(suffix="pre_gated_delta_rule")
            query, key, value, gate, beta, raw_g, A_log, dt_bias = self.pre_gated_delta_rule(
                qkv_or_qkvfg,
                beta,
                batch,
                seq_len_post_headwise,
                cp_size_headwise,
                cp_group_headwise,
                cu_seqlens_q,
                chunkwise_cp_context,
                packed_seq_params=packed_seq_params,
                raw_g=raw_g,
                gate=gate,
            )
            nvtx_range_pop(suffix="pre_gated_delta_rule")
        kernel_inputs = {
            "q": query,
            "k": key,
            "v": value,
            "g": raw_g,
            "beta": beta,
            "A_log": A_log,
            "dt_bias": dt_bias,
        }

        nvtx_range_push(suffix="gated_delta_rule")
        core_attn_out, _ = self.gated_delta_rule(
            **kernel_inputs,
            initial_state=None,
            output_final_state=False,
            use_qk_l2norm_in_kernel=self.two_stage_gates and self.use_qk_l2norm,
            use_gate_in_kernel=self.use_gate_in_kernel,
            safe_gate=getattr(self.config, "kda_safe_gate", False),
            lower_bound=getattr(self.config, "kda_lower_bound", None),
            cu_seqlens=cu_seqlens_q,
            cp_context=chunkwise_cp_context,
        )
        nvtx_range_pop(suffix="gated_delta_rule")

        if self.recompute_norm_out and self.training:
            self.norm_out_checkpoint = tensor_parallel.CheckpointWithoutOutput()
            norm_func = partial(
                self._gated_norm_and_layout_restore,
                thd_cp_a2a_inv=thd_cp_a2a_inv,
                batch=batch,
                seq_len=seq_len_post_headwise,
                packed_seq_params=packed_seq_params,
                cp_size_headwise=cp_size_headwise,
                cp_group_headwise=cp_group_headwise,
                cp_size_chunkwise=cp_size_chunkwise,
                cp_group_chunkwise=cp_group_chunkwise,
                cu_seqlens_q=cu_seqlens_q,
            )
            norm_out = self.norm_out_checkpoint.checkpoint(norm_func, core_attn_out, gate)
        else:
            norm_out = self._gated_norm_and_layout_restore(
                core_attn_out,
                gate,
                thd_cp_a2a_inv,
                batch,
                seq_len_post_headwise,
                packed_seq_params,
                cp_size_headwise,
                cp_group_headwise,
                cp_size_chunkwise,
                cp_group_chunkwise,
                cu_seqlens_q,
            )

        # Output projection.
        nvtx_range_push(suffix="out_proj")
        out, out_bias = self._proj(self.out_proj, norm_out)
        nvtx_range_pop(suffix="out_proj")

        if pre_kda_checkpoint is not None:
            # The gate is also consumed by output norm. Restore it before the norm
            # checkpoint's hook, then let recurrence backward read the restored Q/K/V.
            hook = out if self.recompute_norm_out and self.training else norm_out
            pre_kda_checkpoint.discard_output_and_register_recompute(hook)
        if self.recompute_norm_out and self.training:
            self.norm_out_checkpoint.discard_output_and_register_recompute(out)

        return out, out_bias

    def _gated_norm_and_layout_restore(
        self,
        core_attn_out: torch.Tensor,
        gate: torch.Tensor,
        thd_cp_a2a_inv: torch.Tensor | None,
        batch: int,
        seq_len: int,
        packed_seq_params: PackedSeqParams | None,
        cp_size_headwise: int,
        cp_group_headwise: torch.distributed.ProcessGroup | None,
        cp_size_chunkwise: int,
        cp_group_chunkwise: torch.distributed.ProcessGroup | None,
        cu_seqlens_q: torch.Tensor | None,
    ) -> torch.Tensor:
        """Apply KDA's gated output norm and restore its context-parallel layout."""

        nvtx_range_push(suffix="gated_norm")
        norm_out = self._apply_gated_norm(core_attn_out, gate)
        nvtx_range_pop(suffix="gated_norm")

        norm_out = norm_out.reshape(batch, seq_len, -1)
        norm_out = norm_out.transpose(0, 1).contiguous()

        return a2a_hp_to_cp(
            norm_out, cp_size_headwise, cp_group_headwise, packed_seq_params, thd_cp_a2a_inv
        )

    def pre_gated_delta_rule(
        self,
        qkv_or_qkvfg,
        beta,
        batch,
        seq_len,
        cp_size_headwise,
        cp_group_headwise,
        cu_seqlens_q=None,
        chunkwise_cp_context=None,
        packed_seq_params=None,
        *,
        raw_g=None,
        gate=None,
    ):
        """Prepare QKV, output gate, beta, and raw decay tensors before KDA.

        With separate F-decay / output-gate projections (two-stage gates or Kimi-K3 low-rank
        projections), ``qkv_or_qkvfg`` carries only Q/K/V and the precomputed ``raw_g`` and
        ``gate`` tensors are passed separately.
        """

        qkv_or_qkvfg = qkv_or_qkvfg.transpose(0, 1)
        beta = beta.transpose(0, 1)
        if self.use_legacy_fused_projections:
            if raw_g is not None or gate is not None:
                raise ValueError("Legacy KDA projections must pass raw_g and gate in qkvfg.")
            qkv, raw_g, gate = torch.split(
                qkv_or_qkvfg, self._get_feat_dim_split(cp_size_headwise), dim=-1
            )
        else:
            if raw_g is None or gate is None:
                raise ValueError("Non-legacy KDA projections require standalone raw_g and gate.")
            qkv = qkv_or_qkvfg
            raw_g = raw_g.transpose(0, 1)
            gate = gate.transpose(0, 1)
        gate = gate.reshape(batch, seq_len, -1, self.value_head_dim)

        nvtx_range_push(suffix="conv1d")
        kernel_seq_len = qkv.shape[1]
        qkv_channels_split_sections = [
            self.qk_dim_local_tp,
            self.qk_dim_local_tp,
            self.v_dim_local_tp,
        ]
        conv1d_weight = get_parameter_local_cp(
            self.conv1d.weight,
            dim=0,
            cp_group=cp_group_headwise,
            split_sections=qkv_channels_split_sections,
        )
        conv1d_bias = (
            get_parameter_local_cp(
                self.conv1d.bias,
                dim=0,
                cp_group=cp_group_headwise,
                split_sections=qkv_channels_split_sections,
            )
            if self.conv_bias
            else None
        )
        if self.config.deterministic_mode or causal_conv1d is None:
            qkv = qkv.transpose(1, 2).contiguous()
            conv_out = F.conv1d(
                input=qkv,
                weight=conv1d_weight,
                bias=conv1d_bias,
                stride=self.conv1d.stride,
                padding=self.conv1d.padding,
                dilation=self.conv1d.dilation,
                groups=self.conv_dim_local_tp // cp_size_headwise,
            )
            qkv = self.act_fn(conv_out[..., :kernel_seq_len])
            qkv = qkv.transpose(1, 2).contiguous()
        else:
            if self.activation not in ("silu", "swish"):
                raise ValueError(f"FLA causal convolution requires SiLU, got {self.activation}.")
            orig_seq = qkv.shape[1]
            pad_n = 0
            conv_input = qkv.contiguous()
            conv_cu_seqlens = cu_seqlens_q
            conv_cp_context = chunkwise_cp_context
            if self.config.gdn_conv_pad_alignment is not None:
                if packed_seq_params is None or cu_seqlens_q is None:
                    raise ValueError(
                        "gdn_conv_pad_alignment is only supported with packed sequence "
                        "parameters in THD format. SBHD inputs do not need causal-conv padding."
                    )
                pad_n = -orig_seq % self.config.gdn_conv_pad_alignment
            if pad_n > 0:
                conv_input = torch.nn.functional.pad(conv_input, (0, 0, 0, pad_n))
                conv_cu_seqlens = cu_seqlens_q.clone()
                conv_cu_seqlens[-1] += pad_n
            qkv, _ = causal_conv1d(
                x=conv_input,
                weight=conv1d_weight.squeeze(1),
                bias=conv1d_bias,
                activation=self.activation,
                initial_state=None,
                output_final_state=False,
                cu_seqlens=conv_cu_seqlens,
                cp_context=conv_cp_context,
            )
            if pad_n > 0:
                qkv = qkv[:, :orig_seq, :]
        nvtx_range_pop(suffix="conv1d")

        A_log_local_cp = get_parameter_local_cp(self.A_log, dim=0, cp_group=cp_group_headwise)
        dt_bias_local_cp = get_parameter_local_cp(self.dt_bias, dim=0, cp_group=cp_group_headwise)

        if self.two_stage_gates:
            query_key, value = torch.split(
                qkv,
                [
                    2 * self.qk_dim_local_tp // cp_size_headwise,
                    self.v_dim_local_tp // cp_size_headwise,
                ],
                dim=-1,
            )
            query_key = query_key.reshape(batch, seq_len, -1, self.key_head_dim)
            value = value.reshape(batch, seq_len, -1, self.value_head_dim)
            query, key = query_key.chunk(2, dim=2)
            repeat_factor = self.num_value_heads // self.num_key_heads
            if repeat_factor > 1:
                query = query.repeat_interleave(repeat_factor, dim=2)
                key = key.repeat_interleave(repeat_factor, dim=2)
            num_key_heads = A_log_local_cp.numel()
            raw_g = raw_g.reshape(batch, seq_len, num_key_heads, self.key_head_dim)
            beta = beta.reshape(batch, seq_len, num_key_heads).float().sigmoid()
            return (
                query.contiguous(),
                key.contiguous(),
                value.contiguous(),
                gate,
                beta.contiguous(),
                raw_g.contiguous(),
                A_log_local_cp,
                dt_bias_local_cp,
            )

        nvtx_range_push(suffix="prepare_input_for_gated_delta_rule")
        kernel_inputs = self._prepare_input_for_gated_delta_rule(
            qkv,
            gate,
            A_log_local_cp,
            dt_bias_local_cp,
            batch,
            kernel_seq_len,
            raw_g,
            beta,
            cp_size_headwise=cp_size_headwise,
        )
        nvtx_range_pop(suffix="prepare_input_for_gated_delta_rule")

        gate = kernel_inputs.pop("gate")

        return (
            kernel_inputs["q"],
            kernel_inputs["k"],
            kernel_inputs["v"],
            gate,
            kernel_inputs["beta"],
            kernel_inputs["g"],
            A_log_local_cp,
            dt_bias_local_cp,
        )

    def _fused_streamed_pre_kda(
        self,
        qkv_or_qkvfg,
        beta,
        cu_seqlens_q=None,
        seq_idx=None,
        cp_group=None,
        cp_group_headwise=None,
        cp_size_headwise=1,
        raw_g=None,
        gate=None,
        strict_runtime_validation=True,
        checkpoint=None,
        expand_f=None,
    ):
        """Call the streamed KDA fusion with legacy or standalone projection tensors."""

        if self.use_legacy_fused_projections:
            if strict_runtime_validation and (raw_g is not None or gate is not None):
                raise ValueError("Legacy KDA projections must pass raw_g and gate in qkvfg.")
            qkv, raw_g, gate = torch.split(
                qkv_or_qkvfg, self._get_feat_dim_split(cp_size_headwise), dim=-1
            )
        else:
            if strict_runtime_validation and (raw_g is None or gate is None):
                raise ValueError("Non-legacy KDA projections require standalone raw_g and gate.")
            qkv = qkv_or_qkvfg

        qkv_channels_split_sections = [
            self.qk_dim_local_tp,
            self.qk_dim_local_tp,
            self.v_dim_local_tp,
        ]
        conv1d_weight = get_parameter_local_cp(
            self.conv1d.weight,
            dim=0,
            cp_group=cp_group_headwise,
            split_sections=qkv_channels_split_sections,
        )
        conv1d_bias = (
            get_parameter_local_cp(
                self.conv1d.bias,
                dim=0,
                cp_group=cp_group_headwise,
                split_sections=qkv_channels_split_sections,
            )
            if self.conv_bias
            else None
        )
        A_log = get_parameter_local_cp(self.A_log, dim=0, cp_group=cp_group_headwise)
        dt_bias = get_parameter_local_cp(self.dt_bias, dim=0, cp_group=cp_group_headwise)
        # The gate can alias a checkpoint input. The expanded F projection, when
        # replayed, aliases only a temporary and is still eligible for release.
        replay_state = (
            KDAReplayState(reuse_views=not self.use_legacy_fused_projections)
            if checkpoint is not None
            else None
        )
        run_pre_kda = partial(
            fused_streamed_pre_kda,
            num_heads=A_log.numel(),
            head_dim=self.key_head_dim,
            use_qk_l2norm=self.use_qk_l2norm,
            cp_group=cp_group,
            strict_runtime_validation=strict_runtime_validation,
            replay_state=replay_state,
        )

        def preprocess(qkv, raw_g, gate, beta, weight, bias, cu, indices):
            if expand_f is not None:
                raw_g, _ = expand_f(raw_g)
            return run_pre_kda(qkv, raw_g, gate, beta, weight, bias, cu_seqlens=cu, seq_idx=indices)

        args = (qkv, raw_g, gate, beta, conv1d_weight, conv1d_bias, cu_seqlens_q, seq_idx)
        if checkpoint is None:
            outputs = preprocess(*args)
        else:
            outputs = checkpoint.checkpoint(preprocess, *args)
        return (*outputs, A_log, dt_bias)

    @staticmethod
    def _validate_packed_cu_seqlens(
        cu_seqlens_q: torch.Tensor, cu_seqlens_kv: torch.Tensor
    ) -> None:
        """Validate the self-attention boundary contract for packed KDA."""

        if cu_seqlens_q.numel() < 2 or cu_seqlens_kv.numel() < 2:
            raise ValueError(
                "Packed KDA requires at least one sequence in both Q and KV boundaries."
            )
        # torch.equal synchronises with the device, which a CUDA graph capture forbids; the
        # boundaries were validated during the eager warm-up steps and the captured graph's static
        # cu_seqlens are identical by construction.
        if cu_seqlens_q.shape != cu_seqlens_kv.shape or (
            not torch.cuda.is_current_stream_capturing()
            and not torch.equal(cu_seqlens_q, cu_seqlens_kv)
        ):
            raise ValueError(
                "Packed KDA requires cu_seqlens_q to equal cu_seqlens_kv, "
                f"but got shapes {tuple(cu_seqlens_q.shape)} and "
                f"{tuple(cu_seqlens_kv.shape)}."
            )

    def _projections_reading_hidden_states(self) -> list[torch.nn.Module]:
        """in_proj plus the separate f / gate / beta projections that also read hidden states.

        f_b_proj and g_b_proj consume the low-rank latents, not the hidden states. beta_proj
        reads the same (sequence-sharded) layernorm output as in_proj in every parallel mode.
        """
        modules = super()._projections_reading_hidden_states()
        if not self.use_legacy_fused_projections:
            modules.append(self.f_proj if self.f_latent_dim is None else self.f_a_proj)
            modules.append(self.g_proj if self.gate_latent_dim is None else self.g_a_proj)
        modules.append(self.beta_proj)
        return modules

    def backward_dw(self) -> None:
        """Execute weight-gradient computation for all KDA projections."""

        super().backward_dw()
        self.beta_proj.backward_dw()
        if not self.use_legacy_fused_projections:
            if self.f_latent_dim is None:
                self.f_proj.backward_dw()
            else:
                self.f_a_proj.backward_dw()
                self.f_b_proj.backward_dw()
            if self.gate_latent_dim is None:
                self.g_proj.backward_dw()
            else:
                self.g_a_proj.backward_dw()
                self.g_b_proj.backward_dw()
