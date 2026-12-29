# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""MemT-1.0-Pro hybrid attention layer mounting a native memory branch before ``linear_proj``."""

from __future__ import annotations

from torch import Tensor

from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer.attention import SelfAttention, SelfAttentionSubmodules
from megatron.core.transformer.enums import AttnMaskType
from megatron.core.transformer.memt.config import MemTConfig
from megatron.core.transformer.memt.context_parallel import MemTHeadParallelContext
from megatron.core.transformer.memt.layout import (
    MemTLayout,
    build_fixed_token_layout,
    build_sbhd_layout,
)
from megatron.core.transformer.memt.memory_block import MemTMemoryBlock, MemTMemoryOutput
from megatron.core.transformer.transformer_config import TransformerConfig


class MemTSelfAttention(SelfAttention):
    """Self-attention layer with an optional MemT-1.0-Pro native memory branch.

    When ``config.memt`` is configured and active for this layer's 0-based global index,
    a :class:`MemTMemoryBlock` consumes the pre-attention normalized ``hidden_states``,
    computes the chunk-separated GDN2 / ``stable_gdn2`` readout, and fuses it into
    ``core_attn_out`` prior to the shared ``linear_proj``.

    When ``config.memt`` is ``None``, ``config.memt.enabled`` is ``False``, the layer index
    is excluded by ``config.memt.layer_ids``, or ``layout.role == "teacher"`` /
    ``layout.memory_enabled is False``, the module behaves identically to
    :class:`SelfAttention`.
    """

    def __init__(
        self,
        config: TransformerConfig,
        submodules: SelfAttentionSubmodules,
        layer_number: int,
        attn_mask_type: AttnMaskType = AttnMaskType.padding,
        cp_comm_type: str | None = None,
        pg_collection: ProcessGroupCollection | None = None,
        pp_layer_offset: int | None = None,
        **kwargs,
    ) -> None:
        super().__init__(
            config=config,
            submodules=submodules,
            layer_number=layer_number,
            attn_mask_type=attn_mask_type,
            cp_comm_type=cp_comm_type,
            pg_collection=pg_collection,
            pp_layer_offset=pp_layer_offset,
            **kwargs,
        )
        self.memt_memory: MemTMemoryBlock | None = None
        memt_cfg: MemTConfig | None = getattr(config, "memt", None)
        if memt_cfg is not None and memt_cfg.applies_to_layer(layer_number - 1):
            if config.tensor_model_parallel_size != 1:
                raise ValueError(
                    "MemTSelfAttention currently requires tensor_model_parallel_size == 1, "
                    f"got {config.tensor_model_parallel_size}."
                )
            num_query_groups = (
                config.num_query_groups
                if config.num_query_groups is not None
                else config.num_attention_heads
            )
            head_dim = (
                config.kv_channels
                if config.kv_channels is not None
                else config.hidden_size // config.num_attention_heads
            )
            num_kv_heads = memt_cfg.resolve_num_kv_heads(
                config.num_attention_heads, num_query_groups
            )
            self.memt_memory = MemTMemoryBlock(
                config=config,
                memt_config=memt_cfg,
                hidden_size=config.hidden_size,
                num_query_heads=config.num_attention_heads,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                layer_number=layer_number,
            )

    def _resolve_layout(
        self,
        hidden_states: Tensor,
        packed_seq_params: PackedSeqParams | None,
        cp_size: int,
        cp_rank: int,
    ) -> tuple[MemTLayout, bool]:
        """Resolve the :class:`MemTLayout` and whether input is THD packed."""
        assert self.memt_memory is not None
        memt_cfg = self.memt_memory.memt_config
        is_thd = packed_seq_params is not None and packed_seq_params.qkv_format == "thd"

        explicit_layout = getattr(packed_seq_params, "memt_layout", None)
        if explicit_layout is not None:
            return explicit_layout, is_thd

        if is_thd:
            assert packed_seq_params is not None
            cu_seqlens = packed_seq_params.cu_seqlens_q
            if cu_seqlens is None:
                raise ValueError("THD packed execution requires packed_seq_params.cu_seqlens_q.")
            total_tokens = (
                int(packed_seq_params.total_tokens)
                if packed_seq_params.total_tokens is not None
                else int(cu_seqlens[-1].item())
            )
            padded_tokens = hidden_states.shape[0] * cp_size if cp_size > 1 else total_tokens
            layout = build_fixed_token_layout(
                cu_seqlens,
                chunk_tokens=memt_cfg.chunk_tokens,
                tail_policy=memt_cfg.tail_policy,
                cp_size=cp_size,
                cp_rank=cp_rank,
                padded_tokens=padded_tokens,
                device=hidden_states.device,
            )
            return layout, True

        seq_len_local, batch_size, _ = hidden_states.shape
        full_seq_len = seq_len_local * cp_size
        layout = build_sbhd_layout(
            seq_len=full_seq_len,
            batch_size=batch_size,
            chunk_tokens=memt_cfg.chunk_tokens,
            tail_policy=memt_cfg.tail_policy,
            device=hidden_states.device,
        )
        return layout, False

    def _run_memt_memory(
        self, hidden_states: Tensor, packed_seq_params: PackedSeqParams | None
    ) -> MemTMemoryOutput | None:
        """Execute the attached memory branch (single-rank or head-parallel CP)."""
        if self.memt_memory is None:
            return None

        cp_group = getattr(self.pg_collection, "cp", None)
        cp_ctx = MemTHeadParallelContext.from_memory_block(self.memt_memory, cp_group)
        cp_size = 1 if cp_ctx is None else cp_ctx.cp_size
        cp_rank = 0 if cp_ctx is None else cp_ctx.cp_rank

        layout, is_thd = self._resolve_layout(hidden_states, packed_seq_params, cp_size, cp_rank)
        if layout.role == "teacher" or not layout.memory_enabled:
            return None

        if cp_ctx is not None:
            if is_thd:
                return cp_ctx.forward_thd(self.memt_memory, hidden_states, layout)
            return cp_ctx.forward_sbhd(self.memt_memory, hidden_states, layout)

        if is_thd:
            # hidden_states: [T, 1, H] -> packed [1, T, H]
            mem_out = self.memt_memory(
                hidden_states.transpose(0, 1),
                sample_offsets=layout.sample_offsets,
                turn_offsets=layout.turn_offsets,
                commit_mask=layout.commit_mask,
                output_final_state=False,
            )
            return MemTMemoryOutput(
                output=mem_out.output.transpose(0, 1).contiguous(),
                final_state=mem_out.final_state,
                write_indicator=(
                    None
                    if mem_out.write_indicator is None
                    else mem_out.write_indicator.transpose(0, 1).contiguous()
                ),
            )

        # Unpacked SBHD: [S, B, H] -> packed [1, B * S, H] -> restore [S, B, Hq * D]
        seq_len, batch_size, hidden_size = hidden_states.shape
        packed_in = hidden_states.transpose(0, 1).reshape(1, batch_size * seq_len, hidden_size)
        mem_out = self.memt_memory(
            packed_in,
            sample_offsets=layout.sample_offsets,
            turn_offsets=layout.turn_offsets,
            commit_mask=layout.commit_mask,
            output_final_state=False,
        )
        restored = mem_out.output[0].view(batch_size, seq_len, -1).transpose(0, 1).contiguous()
        indicator = None
        if mem_out.write_indicator is not None:
            indicator = (
                mem_out.write_indicator[0, :, 0, 0]
                .view(batch_size, seq_len)
                .transpose(0, 1)
                .unsqueeze(-1)
                .unsqueeze(-1)
            )
        return MemTMemoryOutput(
            output=restored, final_state=mem_out.final_state, write_indicator=indicator
        )

    def forward_pre_attn_and_core_attn(
        self,
        hidden_states: Tensor,
        attention_mask: Tensor | None,
        key_value_states: Tensor | None = None,
        inference_context=None,
        rotary_pos_emb=None,
        rotary_pos_cos=None,
        rotary_pos_sin=None,
        rotary_pos_cos_sin=None,
        attention_bias=None,
        packed_seq_params: PackedSeqParams | None = None,
        sequence_len_offset=None,
        *,
        inference_params=None,
    ) -> Tensor:
        """Run core self-attention and fuse the MemT memory branch before ``linear_proj``."""
        core_attn_out = super().forward_pre_attn_and_core_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            key_value_states=key_value_states,
            inference_context=inference_context,
            rotary_pos_emb=rotary_pos_emb,
            rotary_pos_cos=rotary_pos_cos,
            rotary_pos_sin=rotary_pos_sin,
            rotary_pos_cos_sin=rotary_pos_cos_sin,
            attention_bias=attention_bias,
            packed_seq_params=packed_seq_params,
            sequence_len_offset=sequence_len_offset,
            inference_params=inference_params,
        )
        if self.memt_memory is not None:
            mem_out = self._run_memt_memory(hidden_states, packed_seq_params)
            if mem_out is not None:
                core_attn_out = self.memt_memory.integrate(core_attn_out, mem_out)
        return core_attn_out
