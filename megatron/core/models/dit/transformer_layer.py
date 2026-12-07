# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Composable diffusion-transformer layers over a packed token stream."""

from dataclasses import dataclass

from megatron.core.transformer.module import MegatronModule
from megatron.core.transformer.spec_utils import ModuleSpec, build_module


@dataclass
class DiTTransformerLayerSubmodules:
    """Specifications for normalization, attention, MLP and optional modulation.

    Normalization specs bind their constructor arguments. Attention receives
    config, pg_collection and layer_number; MLP and modulation receive config
    and pg_collection. All components are ordinary registered submodules.
    """

    norm1: ModuleSpec | type
    attention: ModuleSpec | type
    norm2: ModuleSpec | type
    mlp: ModuleSpec | type
    modulation: ModuleSpec | type | None = None


def modulate(hidden, shift, scale, indices):
    """Select compact condition-table rows and apply scale and shift."""
    return hidden * (1 + scale.index_select(0, indices)) + shift.index_select(0, indices)


class DiTTransformerLayer(MegatronModule):
    """One attention/MLP residual layer, optionally conditioned by adaptive norms.

    The modulation module maps conditioning to six compact tables, ordered as
    (shift_attn, scale_attn, gate_attn, shift_mlp, scale_mlp, gate_mlp).
    Each table has shape [condition_rows, hidden_size]. condition_indices maps
    each local token row to a condition row; its meaning belongs to the caller.
    Tables stay compact until the corresponding normalization or residual update.

    Attention accepts (hidden, cu_seqlens, max_seqlen, rotary, cu_seqlens_padded)
    and returns a tensor with the same packed [tokens, hidden_size] shape.
    The MLP preserves that shape as well. A missing modulation spec selects
    ordinary normalized attention/MLP residuals, without scale, shift or gates.
    """

    def __init__(self, config, submodules, pg_collection=None, layer_number=1):
        super().__init__(config)
        # Preserve constructor order: normalization, attention, normalization,
        # MLP, then optional modulation. In particular, spec construction must
        # not change the order in which parameter initialization consumes RNG.
        self.norm1 = build_module(submodules.norm1)
        self.attn = build_module(
            submodules.attention,
            config=config,
            pg_collection=pg_collection,
            layer_number=layer_number,
        )
        self.norm2 = build_module(submodules.norm2)
        self.ff = build_module(submodules.mlp, config=config, pg_collection=pg_collection)
        self.adaln_proj = (
            build_module(submodules.modulation, config=config, pg_collection=pg_collection)
            if submodules.modulation is not None
            else None
        )

    def forward(
        self,
        hidden,
        cu_seqlens,
        max_seqlen,
        rotary=None,
        conditioning=None,
        condition_indices=None,
        cu_seqlens_padded=None,
    ):
        """Apply packed attention and MLP with optional indexed modulation."""
        if self.adaln_proj is None:
            hidden = hidden + self.attn(
                self.norm1(hidden), cu_seqlens, max_seqlen, rotary, cu_seqlens_padded
            )
            return hidden + self.ff(self.norm2(hidden))

        if conditioning is None or condition_indices is None:
            raise ValueError("A modulated DiT layer requires conditioning and condition_indices")
        shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = self.adaln_proj(conditioning)
        attended = self.attn(
            modulate(self.norm1(hidden), shift_a, scale_a, condition_indices),
            cu_seqlens,
            max_seqlen,
            rotary,
            cu_seqlens_padded,
        )
        hidden = hidden + gate_a.index_select(0, condition_indices) * attended
        feed_forward = self.ff(modulate(self.norm2(hidden), shift_f, scale_f, condition_indices))
        return hidden + gate_f.index_select(0, condition_indices) * feed_forward
