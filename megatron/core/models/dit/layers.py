# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Reusable packed diffusion-transformer components with native TE kernels."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.transformer.enums import AttnMaskType
from megatron.core.transformer.module import MegatronModule

from .transformer_layer import modulate


def timestep_embedding(timestep, width):
    """Cosine-then-sine sinusoidal timestep features."""
    half = width // 2
    frequencies = torch.exp(
        -math.log(10000.0) * torch.arange(half, dtype=torch.float32, device=timestep.device) / half
    )
    angles = timestep.float().unsqueeze(-1) * frequencies
    return torch.cat((angles.cos(), angles.sin()), dim=-1)


def _init_linear_weight(weight):
    """Ordinary linear initialization, without DiT-zero or depth scaling."""
    nn.init.kaiming_uniform_(weight, a=math.sqrt(5))


def _linear(config, input_size, output_size, pg_collection, *, column=True, bias=False):
    """Use native TE zero bias initialization; the local nn.Linear uses uniform bias.

    Arithmetic parity compares identical weights, not initial RNG states.
    """
    if config.transformer_impl == "local":
        return nn.Linear(input_size, output_size, bias=bias, dtype=config.params_dtype)
    from megatron.core.extensions.transformer_engine import (
        TEColumnParallelLinear,
        TERowParallelLinear,
    )

    common = dict(
        config=config,
        init_method=_init_linear_weight,
        bias=bias,
        skip_bias_add=False,
        is_expert=False,
        tp_group=pg_collection.tp,
        pg_collection=pg_collection,
    )
    if column:
        return TEColumnParallelLinear(input_size, output_size, gather_output=False, **common)
    return TERowParallelLinear(input_size, output_size, input_is_parallel=True, **common)


def linear_output(layer, tensor):
    """Normalize native TE's (output, optional_bias) convention."""
    result = layer(tensor)
    if isinstance(result, tuple):
        result, bias = result
        if bias is not None:
            result = result + bias
    return result


class TimestepEmbedding(nn.Module):
    """Sinusoidal timestep features followed by a two-layer SiLU projection."""

    def __init__(self, freq_dim, hidden_dim, output_dim, *, dtype):
        super().__init__()
        self.freq_dim = freq_dim
        self.linear_1 = nn.Linear(freq_dim, hidden_dim, dtype=dtype)
        self.linear_2 = nn.Linear(hidden_dim, output_dim, dtype=dtype)

    def forward(self, timestep):
        """Encode raw timesteps before projecting in the configured compute dtype."""
        embedding = timestep_embedding(timestep, self.freq_dim)
        embedding = embedding.to(self.linear_1.weight.dtype)
        return self.linear_2(F.silu(self.linear_1(embedding)))


class RotaryEmbedding3D(nn.Module):
    """FP32 rotary frequencies for independent time, height and width channel counts."""

    def __init__(self, rope_dims, theta) -> None:
        super().__init__()
        self.rope_dims = tuple(rope_dims)
        if len(self.rope_dims) != 3 or any(
            type(dim) is not int or dim < 0 or dim % 2 for dim in self.rope_dims
        ):
            raise ValueError("rope_dims must contain three nonnegative even integers")
        self.theta = theta
        # Match native RotaryEmbedding: derived frequencies are an ordinary
        # Tensor, initialized on a real device even inside a meta context. Module
        # dtype conversion and FSDP materialization leave this FP32 tensor alone.
        frequencies = []
        for dim in self.rope_dims:
            if dim == 0:
                frequencies.append(torch.empty(0, dtype=torch.float32, device="cpu"))
            else:
                exponents = torch.arange(0, dim, 2, dtype=torch.float32, device="cpu") / dim
                frequencies.append(1.0 / theta**exponents)
        self.inv_freq = torch.cat(frequencies)

    def forward(self, position_ids):
        """Return FP32 cosine and sine rows on the position tensor's device."""
        # Cache the transfer at the first forward, as native CPU-initialized RoPE
        # does. Using the input device also supports CPU validation and relocation.
        if self.inv_freq.device != position_ids.device:
            self.inv_freq = self.inv_freq.to(device=position_ids.device)
        positions = position_ids.float()
        frequencies = self.inv_freq.split([dim // 2 for dim in self.rope_dims])
        angles = torch.cat(
            [
                positions[:, axis : axis + 1] * frequency
                for axis, frequency in enumerate(frequencies)
            ],
            dim=-1,
        )
        # [t frequencies, h frequencies, w frequencies], then duplicate the entire half.
        angles = torch.cat((angles, angles), dim=-1)
        return angles.cos(), angles.sin()


def apply_rotary(tensor, rotary):
    """Rotate the leading Q/K channels and preserve the unrotated tail."""
    cosine, sine = rotary
    width = cosine.shape[-1]
    if width == 0:
        return tensor
    rotated, tail = tensor[..., :width], tensor[..., width:]
    left, right = rotated.chunk(2, dim=-1)
    quarter_turn = torch.cat((-right, left), dim=-1)
    rotated = rotated * cosine.to(tensor.dtype).unsqueeze(1) + quarter_turn * sine.to(
        tensor.dtype
    ).unsqueeze(1)
    return torch.cat((rotated, tail), dim=-1).contiguous()


class DiTAttention(MegatronModule):
    """Q/K-normalized attention with independent projection and residual widths."""

    def __init__(self, config, dit_config, pg_collection, layer_number):
        super().__init__(config)
        self.heads = config.num_attention_heads
        width = self.heads * config.kv_channels
        hidden = config.hidden_size
        self.to_q = _linear(config, hidden, width, pg_collection)
        self.to_k = _linear(config, hidden, width, pg_collection)
        self.to_v = _linear(config, hidden, width, pg_collection)
        self.norm_q = nn.RMSNorm(
            config.kv_channels, eps=dit_config.qk_norm_eps, dtype=config.params_dtype
        )
        self.norm_k = nn.RMSNorm(
            config.kv_channels, eps=dit_config.qk_norm_eps, dtype=config.params_dtype
        )
        self.to_out = nn.ModuleList([_linear(config, width, hidden, pg_collection, column=False)])
        self.core_attention = None
        if config.transformer_impl == "transformer_engine":
            from megatron.core.extensions.transformer_engine import TEDotProductAttention

            self.core_attention = TEDotProductAttention(
                config=config,
                layer_number=layer_number,
                attn_mask_type=AttnMaskType.no_mask,
                attention_type="self",
                attention_dropout=0.0,
                cp_comm_type="p2p",
                pg_collection=pg_collection,
            )

    def forward(self, hidden, cu_seqlens, max_seqlen, rotary=None, cu_seqlens_padded=None):
        """Attend within each document using validated packed sequence boundaries."""
        query = self.norm_q(linear_output(self.to_q, hidden).unflatten(-1, (self.heads, -1)))
        key = self.norm_k(linear_output(self.to_k, hidden).unflatten(-1, (self.heads, -1)))
        value = linear_output(self.to_v, hidden).unflatten(-1, (self.heads, -1))
        if rotary is not None:
            query, key = apply_rotary(query, rotary), apply_rotary(key, rotary)
        if self.core_attention is not None and (
            self.config.context_parallel_size == 1
            and cu_seqlens.numel() == 2
            and max_seqlen == hidden.shape[0]
            and hidden.shape[0] > 0
        ):
            # The model validates [0, sequence_length] once at its input boundary.
            # A single complete document needs no ragged/padding metadata. Native
            # TE defaults to SBHD; keep that default unchanged across calls so a
            # subsequent packed batch can still override it with THD metadata.
            output = self.core_attention(
                query.unsqueeze(1),
                key.unsqueeze(1),
                value.unsqueeze(1),
                attention_mask=None,
                attn_mask_type=AttnMaskType.no_mask,
                packed_seq_params=None,
            ).reshape(hidden.shape[0], -1)
        elif self.core_attention is not None:
            packed = PackedSeqParams(
                qkv_format="thd",
                cu_seqlens_q=cu_seqlens,
                cu_seqlens_kv=cu_seqlens,
                cu_seqlens_q_padded=cu_seqlens_padded,
                cu_seqlens_kv_padded=cu_seqlens_padded,
                pad_between_seqs=True if cu_seqlens_padded is not None else None,
                max_seqlen_q=max_seqlen,
                max_seqlen_kv=max_seqlen,
            )
            output = self.core_attention(
                query,
                key,
                value,
                attention_mask=None,
                attn_mask_type=AttnMaskType.no_mask,
                packed_seq_params=packed,
            ).reshape(hidden.shape[0], -1)
        else:
            # Explicit local implementation for CPU validation; production recipes use TE.
            chunks = []
            boundaries = cu_seqlens.tolist()
            for start, end in zip(boundaries[:-1], boundaries[1:]):
                q, k, v = (x[start:end].transpose(0, 1).unsqueeze(0) for x in (query, key, value))
                attended = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False)
                chunks.append(attended.squeeze(0).transpose(0, 1))
            output = torch.cat(chunks, dim=0).flatten(1)
        return linear_output(self.to_out[0], output)


class SwiGLU(MegatronModule):
    """The projection stores [up, gate]; the gate is the second half."""

    def __init__(self, config, pg_collection):
        super().__init__(config)
        self.proj = _linear(config, config.hidden_size, 2 * config.ffn_hidden_size, pg_collection)

    def forward(self, hidden):
        """Multiply the up projection by the activated second-half gate."""
        up, gate = linear_output(self.proj, hidden).chunk(2, dim=-1)
        return up * F.silu(gate)


class DiTFeedForward(MegatronModule):
    """Native column/row projections with up-then-gate SwiGLU ordering."""

    def __init__(self, config, pg_collection):
        super().__init__(config)
        self.net = nn.ModuleList(
            [
                SwiGLU(config, pg_collection),
                nn.Identity(),
                _linear(
                    config, config.ffn_hidden_size, config.hidden_size, pg_collection, column=False
                ),
            ]
        )

    def forward(self, hidden):
        """Apply the SwiGLU expansion and project back to the residual width."""
        return linear_output(self.net[2], self.net[0](hidden))


class AdaLNModulation(MegatronModule):
    """Six block modulation vectors per timestep and per configured modality."""

    def __init__(self, config, dit_config, pg_collection):
        super().__init__(config)
        self.hidden_size = config.hidden_size
        self.linear = _linear(
            config,
            dit_config.time_embed_dim,
            6 * self.hidden_size * dit_config.modality_count,
            pg_collection,
            bias=True,
        )

    def forward(self, time_embedding):
        # Activate conditioning before converting to the projection compute dtype.
        """Produce six modulation vectors for each timestep and modality."""
        projected = linear_output(self.linear, F.silu(time_embedding).to(self.linear.weight.dtype))
        return projected.reshape(-1, 6 * self.hidden_size).chunk(6, dim=-1)


class AdaLNOutput(MegatronModule):
    """Affine RMSNorm followed by timestep-specific output modulation."""

    def __init__(self, config, dit_config, pg_collection):
        super().__init__(config)
        self.norm = nn.RMSNorm(
            config.hidden_size, eps=dit_config.final_norm_eps, dtype=config.params_dtype
        )
        self.linear = _linear(
            config, dit_config.time_embed_dim, 2 * config.hidden_size, pg_collection, bias=True
        )

    def forward(self, hidden, time_embedding, timestep_indices):
        """Normalize hidden rows and apply their timestep-specific scale and shift."""
        shift, scale = linear_output(
            self.linear, F.silu(time_embedding).to(self.linear.weight.dtype)
        ).chunk(2, dim=-1)
        return modulate(self.norm(hidden), shift, scale, timestep_indices)
