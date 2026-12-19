# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Kimi Delta Attention, a channel-wise Gated DeltaNet variant."""

import math
from dataclasses import dataclass
from functools import partial
from typing import Optional

import torch
import torch.nn.functional as F

from megatron.core import tensor_parallel
from megatron.core.fp8_utils import get_fp8_disabled_context
from megatron.core.inference.contexts import BaseInferenceContext
from megatron.core.jit import jit_fuser
from megatron.core.packed_seq_params import PackedSeqParams, resolve_cp_group
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.ssm.gated_delta_net.common import (
    HAVE_FLA,
    GatedDeltaNetSubmodules,
    _build_with_kda_fp8_disabled,
    _GDNBase,
    a2a_cp_to_hp,
    a2a_hp_to_cp,
    build_cp_context,
    causal_conv1d,
    conv_and_recurrence_macs_per_token,
    get_parameter_local_cp,
)
from megatron.core.ssm.kda_layer_config import KDALayerConfig
from megatron.core.transformer.identity_op import IdentityOp
from megatron.core.transformer.module import mark_keep_in_fp32
from megatron.core.transformer.spec_utils import ModuleSpec
from megatron.core.utils import deprecate_inference_params, nvtx_range_pop, nvtx_range_push

try:
    from fla.modules.fused_norm_gate import rms_norm_gated
    from fla.ops.kda import chunk_kda

    # KDA also relies on the shared FLA convolution, normalization, and CP helpers.
    HAVE_FLA_KDA = HAVE_FLA
except ImportError:  # pragma: no cover
    chunk_kda = None
    HAVE_FLA_KDA = False


@dataclass
class KimiDeltaAttentionSubmodules(GatedDeltaNetSubmodules):
    """Submodules used by Kimi Delta Attention."""

    beta_proj: ModuleSpec | type = IdentityOp

    # Optional low-rank decay and output gates.
    f_a_proj: ModuleSpec | type = IdentityOp
    f_b_proj: ModuleSpec | type = IdentityOp
    g_a_proj: ModuleSpec | type = IdentityOp
    g_b_proj: ModuleSpec | type = IdentityOp


def _causal_conv1d_packed_deterministic(
    qkv: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    cu_seqlens: torch.Tensor,
    act_fn,
    dilation: int = 1,
) -> torch.Tensor:
    """Deterministic depthwise causal 1D convolution respecting packed THD cu_seqlens."""
    _, seq_len, _ = qkv.shape
    if seq_len == 0:
        return qkv.contiguous()
    kernel_size = weight.shape[-1]
    x = qkv.float()
    w = weight.squeeze(1).float()
    pad_left = (kernel_size - 1) * dilation
    x_pad = F.pad(x, (0, 0, pad_left, 0))

    positions = torch.arange(seq_len, device=qkv.device, dtype=torch.long)
    starts = cu_seqlens.to(device=qkv.device, dtype=torch.long)
    doc_idx = torch.searchsorted(starts, positions, right=True) - 1
    pos_in_seq = positions - starts[doc_idx.clamp_min(0)]

    out = x * w[:, kernel_size - 1]
    for offset in range(1, kernel_size):
        shift = offset * dilation
        start = pad_left - shift
        tap = x_pad[:, start : start + seq_len, :]
        valid = (pos_in_seq >= shift).to(x.dtype).view(1, seq_len, 1)
        out = out + (tap * valid) * w[:, kernel_size - 1 - offset]

    if bias is not None:
        out = out + bias.float()
    return act_fn(out).to(qkv.dtype).contiguous()


@torch.compiler.disable
def _rms_norm_gated_deterministic(
    x: torch.Tensor,
    gate: torch.Tensor,
    weight: Optional[torch.Tensor],
    eps: float,
) -> torch.Tensor:
    """Deterministic PyTorch FP32 equivalent of fla's sigmoid-gated rms_norm_gated."""
    x_f32 = x.float()
    rstd = torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + eps)
    y = x_f32 * rstd
    if weight is not None:
        y = y * weight.float()
    y = y * torch.sigmoid(gate.float())
    return y.to(x.dtype)


class KimiDeltaAttention(_GDNBase):
    """Channel-wise Gated DeltaNet variant with direct Q/K/V/F/G projections.

    Supports direct or two-stage gates with equal query/key and value heads.
    Recurrent inference is not implemented.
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
        config: KDALayerConfig,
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
        config.validate_kda()
        if not HAVE_FLA or not HAVE_FLA_KDA:  # pragma: no cover
            raise ImportError(
                "FLA KDA is not installed. Install flash-linear-attention with KDA support."
            )

        self.two_stage_gates = config.kda_two_stage_gates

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

        # KDA keeps beta in a separate projection so its checkpoint layout remains
        # independent from the direct Q/K/V/F/G projection.
        self.beta_proj = _build_with_kda_fp8_disabled(
            self.config,
            submodules.beta_proj,
            self.hidden_size,
            self.num_key_heads,
            config=self.config,
            init_method=self.config.init_method,
            gather_output=False,
            bias=bias,
            skip_bias_add=False,
            is_expert=False,
            tp_comm_buffer_name="beta_proj",
            tp_group=self.pg_collection.tp,
            name=(name + ".beta_proj") if name is not None else None,
        )

        # These kernel parameters participate in FP32 gate math and must remain
        # FP32 through model casting, optimizer construction, and checkpointing.
        mark_keep_in_fp32(self.dt_bias)
        mark_keep_in_fp32(self.A_log)

        # Low-rank gates are precomputed in FP32.
        if self.two_stage_gates:
            for prefix, head_dim, output_dim in (
                ("f", self.key_head_dim, self.qk_dim),
                ("g", self.value_head_dim, self.v_dim),
            ):
                a_name, b_name = f"{prefix}_a_proj", f"{prefix}_b_proj"
                setattr(
                    self,
                    a_name,
                    _build_with_kda_fp8_disabled(
                        self.config,
                        getattr(submodules, a_name),
                        self.hidden_size,
                        head_dim,
                        config=self.config,
                        init_method=self.config.init_method,
                        bias=bias,
                        skip_bias_add=False,
                        skip_weight_param_allocation=False,
                        parallel_mode="duplicated",
                        name=f"{name}.{a_name}" if name is not None else None,
                    ),
                )
                setattr(
                    self,
                    b_name,
                    _build_with_kda_fp8_disabled(
                        self.config,
                        getattr(submodules, b_name),
                        head_dim,
                        output_dim,
                        config=self.config,
                        init_method=self.config.init_method,
                        gather_output=False,
                        bias=bias,
                        skip_bias_add=False,
                        is_expert=False,
                        tp_comm_buffer_name=b_name,
                        tp_group=self.pg_collection.tp,
                        name=f"{name}.{b_name}" if name is not None else None,
                    ),
                )

    def _setup_variant_attrs(self) -> None:
        """Set KDA dimensions, projection checkpoint metadata, and kernel callable."""

        self.gdn_pre_gated_delta_rule_fusion = self.config.gdn_pre_gated_delta_rule_fusion

        # Channel-wise raw memory-decay gate g.
        self.in_proj_extra_dim = self.qk_dim

        # Per-section sizes (and names) of the in_proj output, local to this TP rank.
        # Used for the CP head permutation, post-a2a split, and sharded checkpoint split.
        self.in_proj_split_names = ["query", "key", "value", "g", "gate"]
        self.in_proj_split_sections = (
            self.qk_dim_local_tp,
            self.qk_dim_local_tp,
            self.v_dim_local_tp,
            self.qk_dim_local_tp,
            self.v_dim_local_tp,
        )
        if self.two_stage_gates:
            self.in_proj_extra_dim = 0
            self.in_proj_split_names = self.in_proj_split_names[:3]
            self.in_proj_split_sections = self.in_proj_split_sections[:3]
        self.dt_bias_dim = self.qk_dim_local_tp
        self.a_log_dim = self.num_k_heads_local_tp
        self.gate_params_dtype = torch.float32
        self.gated_delta_rule = chunk_kda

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

    @jit_fuser
    def _apply_gated_norm(self, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        """Apply per-head RMSNorm followed by KDA's sigmoid output gate."""

        x_dtype = x.dtype
        x = x.reshape(-1, self.value_head_dim)
        gate = gate.reshape(-1, self.value_head_dim)
        if self.two_stage_gates:
            # Round only after both normalization and sigmoid gating.
            weight = self.out_norm.weight
            if self.config.layernorm_zero_centered_gamma:
                weight = weight + 1
            if self.config.deterministic_mode:
                return _rms_norm_gated_deterministic(
                    x, gate, weight, eps=self.config.layernorm_epsilon
                )
            return rms_norm_gated(
                x, gate, weight, None, activation="sigmoid", eps=self.config.layernorm_epsilon
            )
        x = self.out_norm(x)
        return (x * torch.sigmoid(gate.float())).to(x_dtype)

    def _proj(self, proj, x):
        """Apply a projection GEMM, forcing BF16 when kda_disable_fp8 is set.

        vLLM rollout keeps every KDA projection in BF16 (the checkpoint stores them
        BF16 with no FP8 scales), so the actor must match to keep actor<->rollout
        pearson sharp under FP8 hybrid training."""
        if self.config.kda_disable_fp8:
            with get_fp8_disabled_context(self.config):
                return proj(x)
        return proj(x)

    def supports_two_stage_attention(self) -> bool:
        """KDA currently implements only the atomic forward path."""
        return False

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
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Run KDA on the compute-branch view selected by the shared CP adapter."""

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
        seq_len_local, batch, _ = hidden_states.shape
        seq_len_post_headwise = seq_len_local * self.sp_size * cp_size_headwise
        seq_len_global = seq_len_post_headwise * cp_size_chunkwise

        if inference_context is not None:
            assert (
                inference_context.is_static_batching()
            ), "KimiDeltaAttention does not currently support dynamic inference batching."
            assert not self.config.sequence_parallel
            raise NotImplementedError("KimiDeltaAttention does not support inference for now.")

        if cp_size_headwise > 1 and self.config.linear_attention_cp_layout != "zigzag":
            raise ValueError(
                "KimiDeltaAttention with headwise CP requires zigzag layout. CP partition "
                "conversion must be handled before calling KimiDeltaAttention."
            )

        if packed_seq_params is not None and packed_seq_params.qkv_format == "thd":
            if batch != 1:
                raise ValueError("Packed KDA expects batch dimension to be 1.")
            cu_seqlens_q = self._resolve_cu_seqlens(
                packed_seq_params.cu_seqlens_q_padded,
                packed_seq_params.cu_seqlens_q,
                seq_len_global,
                "cu_seqlens_q",
                cp_size=cp_size_runtime,
            )
            cu_seqlens_kv = self._resolve_cu_seqlens(
                packed_seq_params.cu_seqlens_kv_padded,
                packed_seq_params.cu_seqlens_kv,
                seq_len_global,
                "cu_seqlens_kv",
                cp_size=cp_size_runtime,
            )
            self._validate_packed_cu_seqlens(cu_seqlens_q, cu_seqlens_kv)
        else:
            cu_seqlens_q = None

        if cp_size_chunkwise > 1:
            if build_cp_context is None:
                raise ImportError("KDA chunkwise CP requires FLA's fla.ops.cp.build_cp_context.")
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
                )

            if self.config.fp8 or self.config.fp4:
                from megatron.core.extensions.transformer_engine import te_checkpoint

                out, out_bias = te_checkpoint(
                    _checkpointed_compute,
                    self.config.distribute_saved_activations,
                    tensor_parallel.random.get_cuda_rng_tracker,
                    self.pg_collection.tp,
                    hidden_states,
                )
            else:
                out, out_bias = tensor_parallel.checkpoint(
                    _checkpointed_compute,
                    self.config.distribute_saved_activations,
                    hidden_states,
                    tp_group=self.pg_collection.tp,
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
    ):
        """Core KDA computation (in_proj -> conv1d -> gated_delta_rule -> norm -> out_proj)."""

        # Input projections. Beta intentionally remains a separate matrix.
        nvtx_range_push(suffix="in_proj")
        qkvfg, _ = self._proj(self.in_proj, hidden_states)
        beta, _ = self._proj(self.beta_proj, hidden_states)
        nvtx_range_pop(suffix="in_proj")

        qkvfg, thd_cp_a2a_inv = a2a_cp_to_hp(
            qkvfg,
            self.in_proj_split_sections,
            cp_size_headwise,
            cp_group_headwise,
            cu_seqlens_q,
            seq_len_post_headwise,
            packed_seq_params,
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

        raw_g = gate = None
        if self.two_stage_gates:
            f_a, _ = self._proj(self.f_a_proj, hidden_states)
            raw_g, _ = self._proj(self.f_b_proj, f_a)
            g_a, _ = self._proj(self.g_a_proj, hidden_states)
            gate, _ = self._proj(self.g_b_proj, g_a)
            raw_g, _ = a2a_cp_to_hp(
                raw_g,
                (self.qk_dim_local_tp,),
                cp_size_headwise,
                cp_group_headwise,
                cu_seqlens_q,
                seq_len_post_headwise,
                packed_seq_params,
            )
            gate, _ = a2a_cp_to_hp(
                gate,
                (self.v_dim_local_tp,),
                cp_size_headwise,
                cp_group_headwise,
                cu_seqlens_q,
                seq_len_post_headwise,
                packed_seq_params,
            )

        if self.gdn_pre_gated_delta_rule_fusion:
            raise NotImplementedError(
                "gdn_pre_gated_delta_rule_fusion is not implemented for KDA yet."
            )

        if cp_size_chunkwise > 1 and packed_seq_params is None and batch > 1:
            raise ValueError(
                "KDA chunkwise CP with SBHD inputs currently requires micro_batch_size == 1 "
                "when cp_context is used. Use packed THD input or micro_batch_size=1."
            )
        if cp_size_chunkwise > 1 and (self.config.deterministic_mode or causal_conv1d is None):
            raise NotImplementedError(
                "KDA chunkwise CP requires the causal_conv1d path to exchange convolution "
                "history across ranks; the deterministic/fallback convolution is not valid "
                "for chunkwise CP."
            )
        if cp_size_chunkwise > 1 and self.config.gdn_conv_pad_alignment is not None:
            raise ValueError(
                "gdn_conv_pad_alignment is incompatible with KDA chunkwise CP. Padding "
                "chunk-local causal-conv inputs can change later chunk numerics."
            )

        nvtx_range_push(suffix="pre_gated_delta_rule")
        query, key, value, gate, beta, raw_g, A_log, dt_bias = self.pre_gated_delta_rule(
            qkvfg,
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
        kernel_inputs = {"q": query, "k": key, "v": value, "g": raw_g, "beta": beta}
        kernel_inputs["A_log"] = A_log
        kernel_inputs["dt_bias"] = dt_bias
        nvtx_range_pop(suffix="pre_gated_delta_rule")

        nvtx_range_push(suffix="gated_delta_rule")
        core_attn_out, _ = self.gated_delta_rule(
            **kernel_inputs,
            initial_state=None,
            output_final_state=False,
            use_qk_l2norm_in_kernel=self.two_stage_gates and self.use_qk_l2norm,
            use_gate_in_kernel=True,
            safe_gate=self.config.kda_safe_gate,
            lower_bound=self.config.kda_lower_bound,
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
        qkvfg,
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
        """Prepare QKV, output gate, beta, and raw decay tensors before KDA."""

        qkvfg = qkvfg.transpose(0, 1)
        beta = beta.transpose(0, 1)
        if self.two_stage_gates:
            qkv = qkvfg
            raw_g = raw_g.transpose(0, 1)
            gate = gate.transpose(0, 1)
        else:
            qkv, raw_g, gate = torch.split(
                qkvfg, self._get_feat_dim_split(cp_size_headwise), dim=-1
            )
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
            if cu_seqlens_q is not None:
                if self.conv1d.stride != (1,):
                    raise ValueError(
                        "Deterministic packed KDA conv1d requires stride=(1,), "
                        f"got {self.conv1d.stride}."
                    )
                qkv = _causal_conv1d_packed_deterministic(
                    qkv=qkv,
                    weight=conv1d_weight,
                    bias=conv1d_bias,
                    cu_seqlens=cu_seqlens_q,
                    act_fn=self.act_fn,
                    dilation=self.conv1d.dilation[0],
                )
            else:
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
                if chunkwise_cp_context is not None:
                    raise ValueError(
                        "gdn_conv_pad_alignment is incompatible with KDA chunkwise CP. Padding "
                        "chunk-local causal-conv inputs can change later chunk numerics."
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

    @staticmethod
    def _validate_packed_cu_seqlens(
        cu_seqlens_q: torch.Tensor, cu_seqlens_kv: torch.Tensor
    ) -> None:
        """Validate the self-attention boundary contract for packed KDA."""

        if cu_seqlens_q.numel() < 2 or cu_seqlens_kv.numel() < 2:
            raise ValueError(
                "Packed KDA requires at least one sequence in both Q and KV boundaries."
            )
        if cu_seqlens_q.shape != cu_seqlens_kv.shape or not torch.equal(
            cu_seqlens_q, cu_seqlens_kv
        ):
            raise ValueError(
                "Packed KDA requires cu_seqlens_q to equal cu_seqlens_kv, "
                f"but got shapes {tuple(cu_seqlens_q.shape)} and "
                f"{tuple(cu_seqlens_kv.shape)}."
            )

    def backward_dw(self) -> None:
        """Execute weight-gradient computation for all KDA projections."""

        super().backward_dw()
        self.beta_proj.backward_dw()
        if self.two_stage_gates:
            self.f_a_proj.backward_dw()
            self.f_b_proj.backward_dw()
            self.g_a_proj.backward_dw()
            self.g_b_proj.backward_dw()
