# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""MemT-1.0-Pro native memory block (``stable_gdn2`` / ``gdn2``)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from megatron.bridge.models.memt.memt_config import MemTConfig
from megatron.bridge.models.memt.modeling.kernels.reference import (
    l2_normalize,
    memt_memory_scan_reference,
    prepare_stable_gdn2_qk,
)
from megatron.bridge.models.memt.modeling.kernels.triton_scan import (
    memt_memory_scan_triton,
    triton_available,
)
from megatron.core.transformer.module import MegatronModule, mark_keep_in_fp32
from megatron.core.transformer.transformer_config import TransformerConfig


@dataclass
class MemTMemoryOutput:
    """Output bundle from :meth:`MemTMemoryBlock.forward`."""

    output: Tensor
    final_state: Tensor | None
    write_indicator: Tensor | None


class MemTGatedRMSNorm(nn.Module):
    """Gated RMSNorm with optional smooth tanh softcap on the SiLU output gate."""

    def __init__(
        self,
        head_dim: int,
        *,
        eps: float = 1e-6,
        softcap_enabled: bool = True,
        softcap_limit: float = 2.0,
    ) -> None:
        super().__init__()
        if not math.isfinite(softcap_limit) or softcap_limit <= 0.0:
            raise ValueError(f"softcap_limit must be finite and positive, got {softcap_limit!r}.")
        self.weight = nn.Parameter(torch.ones(head_dim))
        self.weight._no_weight_decay = True
        self.eps = eps
        self.softcap_enabled = softcap_enabled
        self.softcap_limit = float(softcap_limit)

    def forward(self, hidden_states: Tensor, gate: Tensor) -> Tensor:
        """Apply FP32 RMSNorm followed by SiLU-gated scaling."""
        input_dtype = hidden_states.dtype
        work = hidden_states.float()
        normed = work * torch.rsqrt(work.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        scaled = self.weight * normed.to(input_dtype)
        gate_val = F.silu(gate.float())
        if self.softcap_enabled:
            gate_val = self.softcap_limit * torch.tanh(gate_val / self.softcap_limit)
        return (scaled.float() * gate_val).to(input_dtype)


def _gate_width(rank: int, hidden_size: int, output_width: int) -> int:
    if rank < 0 or rank > min(hidden_size, output_width):
        raise ValueError(
            f"Gate rank ({rank}) must be in [0, min(hidden_size={hidden_size}, "
            f"output_width={output_width})]."
        )
    return rank if rank > 0 else output_width


def _make_latent_norm(rank: int, enabled: bool, eps: float) -> nn.RMSNorm | None:
    if rank <= 0 or not enabled:
        return None
    norm = nn.RMSNorm(rank, eps=eps)
    norm.weight._no_weight_decay = True
    return norm


def _expand_gate(
    latent: Tensor,
    weight: Tensor | None = None,
    bias: Tensor | None = None,
    norm_weight: Tensor | None = None,
    eps: float = 1e-6,
) -> Tensor:
    if norm_weight is not None:
        work = latent.float() if latent.dtype in (torch.float16, torch.bfloat16) else latent
        normed = work * torch.rsqrt(work.square().mean(dim=-1, keepdim=True) + eps)
        latent = (normed * norm_weight.to(work.dtype)).to(latent.dtype)
    if weight is not None:
        return F.linear(latent, weight, bias)
    return latent if bias is None else latent + bias


def initialize_half_life_decay(
    *,
    num_heads: int,
    head_dim: int,
    min_half_life: float,
    max_half_life: float,
    min_decay_scale: float,
    max_decay_scale: float,
    device: torch.device,
) -> tuple[Tensor, Tensor]:
    """Sample log-uniform per-channel decay biases and per-head rate scales in FP32."""
    log_min = math.log(min_half_life)
    log_span = math.log(max_half_life) - log_min
    half_life = (
        log_min + torch.rand((num_heads, head_dim), dtype=torch.float32, device=device) * log_span
    ).exp()
    dt = math.log(2.0) / half_life
    bias = dt + torch.log(-torch.expm1(-dt))

    if min_decay_scale == max_decay_scale:
        scale_log = torch.full(
            (num_heads,), math.log(min_decay_scale), dtype=torch.float32, device=device
        )
    else:
        rates = torch.empty(num_heads, dtype=torch.float32, device=device).uniform_(
            min_decay_scale, max_decay_scale
        )
        scale_log = rates.log()
    return scale_log, bias.flatten()


class MemTMemoryBlock(MegatronModule):
    """MemT-1.0-Pro native memory branch attached to a hybrid attention layer.

    Projects normalized pre-attention hidden states into queries, keys, values, and
    channel-wise erase/write/decay/output gates, executes the ``stable_gdn2`` or ``gdn2``
    recurrence under forward/commit chunk separation, and fuses the gated-RMSNorm readout
    with the attention output prior to the shared ``linear_proj``.
    """

    def __init__(
        self,
        config: TransformerConfig,
        memt_config: MemTConfig,
        *,
        hidden_size: int,
        num_query_heads: int,
        num_kv_heads: int,
        head_dim: int,
        layer_number: int = 1,
    ) -> None:
        super().__init__(config=config)
        if num_query_heads % num_kv_heads != 0:
            raise ValueError(
                f"num_kv_heads ({num_kv_heads}) must divide num_query_heads ({num_query_heads})."
            )
        self.memt_config = memt_config
        self.layer_number = layer_number
        self.hidden_size = hidden_size
        self.num_query_heads = num_query_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.num_groups = num_query_heads // num_kv_heads
        self.value_dim = num_query_heads * head_dim
        self.kv_dim = num_kv_heads * head_dim
        self.read_scale = head_dim**-0.5
        self.stable_gdn2 = memt_config.gdn_version == "stable_gdn2"
        self.sqrt_erase = memt_config.stable_gdn2_sqrt_b
        self.eps = memt_config.rms_norm_eps

        erase_rank = memt_config.erase_gate_rank
        write_rank = memt_config.write_gate_rank
        decay_rank = memt_config.decay_gate_rank
        output_rank = memt_config.output_gate_rank

        self.qkv_rows = (self.value_dim, self.kv_dim, self.kv_dim)
        self.gate_rows = (
            _gate_width(erase_rank, hidden_size, self.kv_dim),
            _gate_width(write_rank, hidden_size, self.kv_dim),
            _gate_width(decay_rank, hidden_size, self.kv_dim),
            _gate_width(output_rank, hidden_size, self.value_dim),
        )
        self.in_proj_rows = self.qkv_rows + self.gate_rows
        self.qkv_width = sum(self.qkv_rows)

        self.in_proj = nn.Linear(hidden_size, sum(self.in_proj_rows), bias=False)
        self.b_up = nn.Linear(erase_rank, self.kv_dim, bias=False) if erase_rank > 0 else None
        self.w_up = nn.Linear(write_rank, self.kv_dim, bias=False) if write_rank > 0 else None
        self.f_down = nn.Linear(decay_rank, self.kv_dim, bias=False) if decay_rank > 0 else None
        self.g_down = (
            nn.Linear(output_rank, self.value_dim, bias=memt_config.output_gate_bias)
            if output_rank > 0
            else None
        )
        self.g_bias = (
            nn.Parameter(torch.zeros(self.value_dim))
            if memt_config.output_gate_bias and output_rank == 0
            else None
        )
        if self.g_down is not None and self.g_down.bias is not None:
            self.g_down.bias._no_weight_decay = True
        if self.g_bias is not None:
            self.g_bias._no_weight_decay = True

        self.b_norm = _make_latent_norm(erase_rank, memt_config.gate_latent_norm, self.eps)
        self.w_norm = _make_latent_norm(write_rank, memt_config.gate_latent_norm, self.eps)
        self.f_norm = _make_latent_norm(decay_rank, memt_config.gate_latent_norm, self.eps)
        self.g_norm = _make_latent_norm(output_rank, memt_config.gate_latent_norm, self.eps)

        scale_log, decay_bias = initialize_half_life_decay(
            num_heads=num_kv_heads,
            head_dim=head_dim,
            min_half_life=memt_config.min_half_life_steps,
            max_half_life=memt_config.max_half_life_steps,
            min_decay_scale=memt_config.min_decay_scale,
            max_decay_scale=memt_config.max_decay_scale,
            device=self.in_proj.weight.device,
        )
        self.decay_scale_log = nn.Parameter(scale_log)
        self.decay_scale_log._no_weight_decay = True
        mark_keep_in_fp32(self.decay_scale_log)
        self.decay_bias = nn.Parameter(decay_bias)
        self.decay_bias._no_weight_decay = True
        mark_keep_in_fp32(self.decay_bias)

        self.o_norm = MemTGatedRMSNorm(
            head_dim,
            eps=self.eps,
            softcap_enabled=memt_config.output_gate_softcap_enabled,
            softcap_limit=memt_config.output_gate_softcap_limit,
        )

        self.fusion_gate_proj: nn.Linear | None = None
        if memt_config.fusion_mode == "learnable_gate":
            self.fusion_gate_proj = nn.Linear(head_dim, 1, bias=True)
            with torch.no_grad():
                self.fusion_gate_proj.bias.zero_()
            self.fusion_gate_proj.bias._no_weight_decay = True

        self._reset_projection_parameters()

    @torch.no_grad()
    def _reset_projection_parameters(self) -> None:
        """Initialize Q/K/V and gate row blocks independently."""
        start = 0
        for rows in self.qkv_rows:
            nn.init.xavier_uniform_(self.in_proj.weight[start : start + rows], gain=2**-2.5)
            start += rows
        nn.init.normal_(self.in_proj.weight[self.qkv_width :], mean=0.0, std=0.02)
        if self.g_down is None:
            self.in_proj.weight[-self.value_dim :].mul_(0.001 / 0.02)

        for idx, expansion in enumerate((self.b_up, self.w_up, self.f_down, self.g_down)):
            if expansion is None:
                continue
            if idx == 2:
                nn.init.zeros_(expansion.weight)
            else:
                nn.init.normal_(expansion.weight, mean=0.0, std=0.001 if idx == 3 else 0.02)
            if expansion.bias is not None:
                nn.init.zeros_(expansion.bias)

        if self.memt_config.output_gate_bias_init is not None:
            bias = self.g_bias if self.g_down is None else self.g_down.bias
            if bias is not None:
                nn.init.constant_(bias, self.memt_config.output_gate_bias_init)

    @torch.no_grad()
    def seed_qkv_from_backbone(self, q_weight: Tensor, k_weight: Tensor, v_weight: Tensor) -> None:
        """Warm-start the fused ``in_proj`` Q/K/V row blocks from backbone attention weights."""
        start = 0
        for width, weight in zip(self.qkv_rows, (q_weight, k_weight, v_weight)):
            expected = (width, self.hidden_size)
            if tuple(weight.shape) != expected:
                raise ValueError(
                    f"Backbone QKV seed shape mismatch: expected {expected}, "
                    f"got {tuple(weight.shape)}."
                )
            self.in_proj.weight[start : start + width].copy_(
                weight.to(device=self.in_proj.weight.device, dtype=self.in_proj.weight.dtype)
            )
            start += width

    def _compute_write_indicator(
        self,
        sample_offsets: Tensor,
        turn_offsets: Tensor,
        commit_mask: Tensor,
        seq_len: int,
        has_initial_state: bool,
        dtype: torch.dtype,
        device: torch.device,
    ) -> Tensor | None:
        """Compute per-token hard indicator ``1{chunk start snapshot has prior commit}``."""
        if self.fusion_gate_proj is None:
            return None
        if has_initial_state:
            return torch.ones(1, seq_len, 1, 1, dtype=dtype, device=device)

        turn_lens = (turn_offsets[1:] - turn_offsets[:-1]).long()
        turn_ids = torch.repeat_interleave(
            torch.arange(turn_lens.numel(), device=device), turn_lens, output_size=seq_len
        )
        prefix = F.pad(commit_mask.long().cumsum(0), (1, 0))
        turn_indices = torch.arange(turn_lens.numel(), device=device)
        sample_turns = torch.searchsorted(turn_offsets, sample_offsets[:-1])
        sample_ids = torch.searchsorted(sample_offsets[1:], turn_offsets[:-1], right=True)
        has_prior_write = prefix[turn_indices] > prefix[sample_turns[sample_ids]]
        return has_prior_write[turn_ids].to(dtype).view(1, seq_len, 1, 1)

    def _project_inputs(
        self,
        hidden_states: Tensor,
        *,
        head_range: tuple[int, int] | None = None,
        input_projection: Callable[[Tensor, tuple[Tensor, ...]], tuple[Tensor, ...]] | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Project normalized hidden states to ``(q, k, v, b, w, log_decay, output_gate)``."""
        batch, seq_len, _ = hidden_states.shape
        head_dim = self.head_dim
        if head_range is None:
            lo, hi = 0, self.num_query_heads
        else:
            lo, hi = head_range
            if (
                not 0 <= lo < hi <= self.num_query_heads
                or lo % self.num_groups != 0
                or hi % self.num_groups != 0
            ):
                raise ValueError(
                    f"head_range {head_range} must span complete KV groups within "
                    f"[0, {self.num_query_heads}]."
                )
        kv_lo, kv_hi = lo // self.num_groups, hi // self.num_groups
        local_q_heads = hi - lo
        local_kv_heads = kv_hi - kv_lo
        q_rows = slice(lo * head_dim, hi * head_dim)
        kv_rows = slice(kv_lo * head_dim, kv_hi * head_dim)

        raw_blocks = self.in_proj.weight.split(self.in_proj_rows, dim=0)
        q_w = raw_blocks[0][q_rows]
        k_w = raw_blocks[1][kv_rows]
        v_w = raw_blocks[2][kv_rows]
        b_w = raw_blocks[3] if self.b_up is not None else raw_blocks[3][kv_rows]
        w_w = raw_blocks[4] if self.w_up is not None else raw_blocks[4][kv_rows]
        f_w = raw_blocks[5] if self.f_down is not None else raw_blocks[5][kv_rows]
        g_w = raw_blocks[6] if self.g_down is not None else raw_blocks[6][q_rows]

        weights = (q_w, k_w, v_w, b_w, w_w, f_w, g_w)
        if input_projection is not None:
            q_raw, k_raw, v_raw, b_lat, w_lat, f_lat, g_lat = input_projection(
                hidden_states, weights
            )
        else:
            fused = F.linear(hidden_states, torch.cat(weights, dim=0))
            q_raw, k_raw, v_raw, b_lat, w_lat, f_lat, g_lat = fused.split(
                tuple(w.shape[0] for w in weights), dim=-1
            )

        b_up_w = None if self.b_up is None else self.b_up.weight[kv_rows]
        w_up_w = None if self.w_up is None else self.w_up.weight[kv_rows]
        f_down_w = None if self.f_down is None else self.f_down.weight[kv_rows]
        g_down_w = None if self.g_down is None else self.g_down.weight[q_rows]
        g_bias_full = self.g_bias if self.g_down is None else self.g_down.bias
        g_bias = None if g_bias_full is None else g_bias_full[q_rows]

        b_norm_w = None if self.b_norm is None else self.b_norm.weight
        w_norm_w = None if self.w_norm is None else self.w_norm.weight
        f_norm_w = None if self.f_norm is None else self.f_norm.weight
        g_norm_w = None if self.g_norm is None else self.g_norm.weight

        erase_raw = _expand_gate(b_lat, b_up_w, norm_weight=b_norm_w, eps=self.eps)
        write_raw = _expand_gate(w_lat, w_up_w, norm_weight=w_norm_w, eps=self.eps)
        decay_raw = _expand_gate(f_lat, f_down_w, norm_weight=f_norm_w, eps=self.eps)
        output_gate = _expand_gate(g_lat, g_down_w, bias=g_bias, norm_weight=g_norm_w, eps=self.eps)

        decay_bias = self.decay_bias[kv_rows]
        decay_scale_log = self.decay_scale_log[kv_lo:kv_hi]
        decay_gate = F.softplus(decay_raw.float() + decay_bias.float())
        log_decay = -decay_scale_log.float().exp().view(1, 1, local_kv_heads, 1) * decay_gate.view(
            batch, seq_len, local_kv_heads, head_dim
        )

        if self.stable_gdn2 and self.sqrt_erase:
            erase_work = (
                erase_raw.float()
                if erase_raw.dtype in (torch.float16, torch.bfloat16)
                else erase_raw
            )
            erase_factor = (0.5 * F.logsigmoid(erase_work)).exp().to(erase_raw.dtype)
        else:
            erase_factor = torch.sigmoid(erase_raw)

        write_gate = torch.sigmoid(write_raw)
        q = q_raw.view(batch, seq_len, local_q_heads, head_dim)
        k = k_raw.view(batch, seq_len, local_kv_heads, head_dim)
        v = v_raw.view(batch, seq_len, local_kv_heads, head_dim)
        erase_factor = erase_factor.view(batch, seq_len, local_kv_heads, head_dim)
        write_gate = write_gate.view(batch, seq_len, local_kv_heads, head_dim)
        return q, k, v, erase_factor, write_gate, log_decay, output_gate

    def _run_scan(
        self,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        log_decay: Tensor,
        erase_gate: Tensor | None,
        write_gate: Tensor,
        *,
        sample_offsets: Tensor,
        turn_offsets: Tensor,
        commit_mask: Tensor,
        initial_state: Tensor | None,
        output_final_state: bool,
    ) -> tuple[Tensor, Tensor | None]:
        backend = self.memt_config.kernel_backend
        use_triton = backend == "triton" or (backend == "auto" and triton_available(q.device))
        if use_triton:
            return memt_memory_scan_triton(
                q,
                k,
                v,
                log_decay,
                erase_gate,
                write_gate,
                sample_offsets=sample_offsets,
                turn_offsets=turn_offsets,
                commit_mask=commit_mask,
                scale=self.read_scale,
                initial_state=initial_state,
                output_final_state=output_final_state,
                sub_chunk_size=self.memt_config.sub_chunk_tokens,
                precision=self.memt_config.triton_precision,
            )
        return memt_memory_scan_reference(
            q,
            k,
            v,
            log_decay,
            erase_gate,
            write_gate,
            sample_offsets=sample_offsets,
            turn_offsets=turn_offsets,
            commit_mask=commit_mask,
            scale=self.read_scale,
            initial_state=initial_state,
            output_final_state=output_final_state,
            sub_chunk_size=self.memt_config.sub_chunk_tokens,
        )

    def forward(
        self,
        hidden_states: Tensor,
        *,
        sample_offsets: Tensor,
        turn_offsets: Tensor,
        commit_mask: Tensor,
        initial_state: Tensor | None = None,
        output_final_state: bool = False,
        head_range: tuple[int, int] | None = None,
        input_projection: Callable[[Tensor, tuple[Tensor, ...]], tuple[Tensor, ...]] | None = None,
    ) -> MemTMemoryOutput:
        """Compute packed ``[1, T, H_local * D]`` memory readout and optional final state.

        Args:
            hidden_states: Pre-attention normalized hidden states ``[1, T, hidden_size]``.
            sample_offsets: 1-D ``int32`` sample boundaries ``[0, ..., T]``.
            turn_offsets: 1-D ``int32`` chunk boundaries ``[0, ..., T]``.
            commit_mask: 1-D ``bool`` tensor of length ``len(turn_offsets) - 1``.
            initial_state: Optional FP32 initial states ``[num_samples, Hkv_local, D, D]``.
            output_final_state: Whether to return per-sample final FP32 states.
            head_range: Optional ``(lo, hi)`` query-head slice for head-parallel CP.
            input_projection: Optional custom linear wrapper for CP FP32 input grad accumulation.

        Returns:
            :class:`MemTMemoryOutput` with ``output`` of shape ``[1, T, local_value_dim]``.
        """
        batch, seq_len, _ = hidden_states.shape
        if batch != 1:
            raise ValueError(
                f"MemTMemoryBlock expects packed batch=1, got shape {hidden_states.shape}."
            )

        q, k, v, erase_factor, write_gate, log_decay, output_gate = self._project_inputs(
            hidden_states, head_range=head_range, input_projection=input_projection
        )

        if self.stable_gdn2:
            q_scan, k_scan = prepare_stable_gdn2_qk(q, k, erase_factor, eps=self.eps)
            b_scan: Tensor | None = None
        else:
            q_work = q.float() if q.dtype in (torch.float16, torch.bfloat16) else q
            k_work = k.float() if k.dtype in (torch.float16, torch.bfloat16) else k
            q_scan = l2_normalize(q_work, eps=self.eps).to(q.dtype)
            k_scan = l2_normalize(k_work, eps=self.eps).to(k.dtype)
            b_scan = erase_factor

        read, final_state = self._run_scan(
            q_scan,
            k_scan,
            v,
            log_decay,
            b_scan,
            write_gate,
            sample_offsets=sample_offsets,
            turn_offsets=turn_offsets,
            commit_mask=commit_mask,
            initial_state=initial_state,
            output_final_state=output_final_state,
        )

        local_value_dim = q.shape[2] * self.head_dim
        normed = self.o_norm(
            read.reshape(-1, self.head_dim), output_gate.reshape(-1, self.head_dim)
        ).view(batch, seq_len, local_value_dim)

        write_indicator = self._compute_write_indicator(
            sample_offsets,
            turn_offsets,
            commit_mask,
            seq_len,
            initial_state is not None,
            normed.dtype,
            normed.device,
        )
        return MemTMemoryOutput(
            output=normed, final_state=final_state, write_indicator=write_indicator
        )

    def integrate(self, attn_out: Tensor, mem_out: MemTMemoryOutput) -> Tensor:
        """Fuse memory readout with core attention output prior to ``linear_proj``.

        Both inputs have matching shape ``[B, S, Hq * D]`` (or ``[S, B, Hq * D]``).
        """
        memory = mem_out.output.to(attn_out.dtype)
        if self.fusion_gate_proj is None:
            return attn_out + memory
        if mem_out.write_indicator is None:
            raise ValueError("learnable_gate fusion requires a non-None write_indicator.")
        head_shape = (*attn_out.shape[:-1], attn_out.shape[-1] // self.head_dim, self.head_dim)
        mem_heads = memory.view(head_shape)
        attn_heads = attn_out.view(head_shape)
        gate = torch.sigmoid(self.fusion_gate_proj(mem_heads))
        indicator = mem_out.write_indicator.to(gate.dtype).view(*attn_out.shape[:-1], 1, 1)
        gate = gate * indicator
        return (gate * mem_heads + (1.0 - gate) * attn_heads).reshape_as(attn_out)
