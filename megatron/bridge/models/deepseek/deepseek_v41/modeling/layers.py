# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""DeepSeek-V4.1 blocks as custom layers of Megatron Core's ``HybridModel``.

Each released block becomes two hybrid layers, as in Megatron Core's DeepSeek-V4: an attention
layer followed by a MoE layer. Both wrap their sublayer in a single-pass hyper connection and
nest it under ``inner_layer``, so parameter names match Core's DeepSeek layout
(``decoder.layers.<2i>.inner_layer.self_attention...``, ``decoder.layers.<2i + 1>.inner_layer.mlp...``,
``decoder.layers.<n>.hyper_connection...``). The MoE sublayer is Core's own MoE transformer
layer.

The layers exchange per-forward tensors through a :class:`V41ForwardState` that the model
binds before running the stack: the hyper-connection collapse weights that every sublayer
leaves for the next one, and the CSA2 keys/values and selections that attention layers share.
That state does not cross pipeline stages, checkpointed regions or captured graphs, which is
why the model requires PP=CP=1 without activation recomputation or CUDA graphs.
"""

from dataclasses import dataclass, field
from typing import ClassVar

import torch
from torch import Tensor, nn

from megatron.bridge.models.deepseek.deepseek_v41.deepseek_v41_config import (
    DeepSeekV41TransformerConfig,
)
from megatron.bridge.models.deepseek.deepseek_v41.modeling import engram_hash, ops
from megatron.bridge.models.deepseek.deepseek_v41.modeling.engram import V41Engram
from megatron.bridge.models.deepseek.deepseek_v41.modeling.sparse_attention import (
    CSA2State,
    V41AttentionBranch,
    V41HyperConnection,
    csa2_layer_role,
)
from megatron.core.models.hybrid.hybrid_layer_specs import (
    hybrid_stack_spec as default_hybrid_stack_spec,
)
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer.module import (
    MegatronModule,
    convert_module_to_dtype_except_fp32_marked,
    estimate_layer_flops,
    mark_keep_in_fp32,
)
from megatron.core.transformer.spec_utils import ModuleSpec, build_module


class _DocumentLayout:
    """Convert Megatron's sequence-major activations to batch-major documents and back.

    Ordinary ``[sequence, batch, ...]`` activations hold one document per batch entry. Packed
    (``thd``) activations hold all documents of the microbatch back to back in one row; they are
    spread over a zero-padded ``[documents, max_length, ...]`` batch. Padding inside a document's
    span stays at its end, where causal attention and n-gram lookback never read it.
    """

    def __init__(self, hidden_states: Tensor, packed_seq_params: PackedSeqParams | None) -> None:
        self.packed = packed_seq_params is not None and packed_seq_params.qkv_format == "thd"
        if not self.packed:
            return
        if hidden_states.size(1) != 1:
            raise ValueError("Packed DeepSeek-V4.1 inputs must hold all documents in one row.")
        cu_seqlens = packed_seq_params.cu_seqlens_q_padded
        if cu_seqlens is None:
            cu_seqlens = packed_seq_params.cu_seqlens_q
        self.rows, self.columns, documents, max_length = ops.document_layout(
            cu_seqlens.to(hidden_states.device), hidden_states.size(0)
        )
        self.shape = (documents, max_length)

    def documents(self, hidden_states: Tensor) -> Tensor:
        """``[sequence, batch, ...]`` to ``[documents, length, ...]``."""
        if not self.packed:
            return hidden_states.transpose(0, 1)
        return ops.unpack_documents(hidden_states[:, 0], self.rows, self.columns, self.shape)

    def sequence(self, documents: Tensor) -> Tensor:
        """``[documents, length, ...]`` to ``[sequence, batch, ...]``."""
        if not self.packed:
            return documents.transpose(0, 1)
        return ops.pack_documents(documents, self.rows, self.columns).unsqueeze(1)

    def document_ids(self, input_ids: Tensor) -> Tensor:
        """``[batch, sequence]`` token IDs to ``[documents, length]``."""
        if not self.packed:
            return input_ids
        return ops.unpack_documents(input_ids[0], self.rows, self.columns, self.shape)


@dataclass
class V41ForwardState:
    """Tensors the hybrid layers of one model hand to each other during one forward pass."""

    pre_mix: Tensor | None = None
    """Hyper-connection collapse weights left by the previous sublayer; None before the first."""

    csa2: CSA2State = field(default_factory=CSA2State)
    """Compressed keys/values and selections shared by the attention layers."""

    layout: _DocumentLayout | None = None
    """Document layout of this forward pass, built by the first layer that needs it."""

    def documents(
        self, hidden_states: Tensor, packed_seq_params: PackedSeqParams | None
    ) -> _DocumentLayout:
        """Return the document layout of this forward pass."""
        if self.layout is None:
            self.layout = _DocumentLayout(hidden_states, packed_seq_params)
        return self.layout


class _V41HybridLayer(MegatronModule):
    """Shared construction of the attention and MoE layers."""

    forward_state: V41ForwardState | None = None
    """Bound by the model around every forward pass; never a module or a buffer."""

    def __init__(
        self,
        config: DeepSeekV41TransformerConfig,
        *,
        pg_collection: ProcessGroupCollection,
        layer_number: int,
        pp_layer_offset: int = 0,
        is_mtp_layer: bool = False,
        mtp_layer_number: int | None = None,
        name: str | None = None,
    ) -> None:
        super().__init__(config)
        if is_mtp_layer or mtp_layer_number is not None:
            raise NotImplementedError("DeepSeek-V4.1 layers do not build MTP or DSpark stacks.")
        if pp_layer_offset:
            raise NotImplementedError("DeepSeek-V4.1 layers require a single pipeline stage.")
        self.layer_number = layer_number
        self.tp_group = pg_collection.tp
        self.hyper_connection = V41HyperConnection(config)
        for parameter in self.hyper_connection.parameters():
            mark_keep_in_fp32(parameter)

    def _state(self) -> V41ForwardState:
        if self.forward_state is None:
            raise RuntimeError(
                "DeepSeek-V4.1 layers run inside DeepSeekV41HybridModel.forward, which binds "
                "their shared forward state."
            )
        return self.forward_state

    def _hyper_connection_flops(self, tokens: float) -> float:
        n, hidden = self.config.mhc_num_residual_streams, self.config.hidden_size
        # Mapping projection, collapse of the streams, and the stream-to-stream mix with the write.
        return 2 * tokens * n * hidden * (n * n + 2 * n + 1 + n + 1)


class V41AttentionLayer(_V41HybridLayer):
    """Optional Engram, then CSA2 attention inside a single-pass hyper connection."""

    def __init__(
        self,
        config: DeepSeekV41TransformerConfig,
        *,
        pg_collection: ProcessGroupCollection,
        layer_number: int,
        **kwargs: object,
    ) -> None:
        super().__init__(config, pg_collection=pg_collection, layer_number=layer_number, **kwargs)
        if (layer_number - 1) % 2:
            raise ValueError("DeepSeek-V4.1 attention layers sit at even physical positions.")
        init_method = config.init_method if config.perform_initialization else None
        self.role = csa2_layer_role(config, layer_number)
        self.inner_layer = V41AttentionBranch(config, self.role, init_method)
        mark_keep_in_fp32(self.inner_layer.self_attention.core_attention.attn_sink)

        self.engram = None
        engram_layers = list(config.engram_layers or [])
        if layer_number - 1 in engram_layers:
            if not config.engram_token_map_path:
                raise ValueError(
                    "DeepSeek-V4.1 Engram needs engram_token_map_path, the compressed token map "
                    "built from the model's tokenizer."
                )
            token_map = engram_hash.load_token_map(config.engram_token_map_path)
            compressed_vocab_size = int(token_map.max()) + 1
            if compressed_vocab_size != config.engram_compressed_vocab_size:
                raise ValueError(
                    f"The Engram token map has {compressed_vocab_size} compressed IDs, but the "
                    f"model expects {config.engram_compressed_vocab_size}. The hash multipliers "
                    "derive from that size, so the map must come from the model's tokenizer."
                )
            table_sizes = engram_hash.engram_table_sizes(
                len(engram_layers),
                config.engram_max_ngram_size,
                config.engram_n_heads,
                config.engram_table_vocab_size,
            )[engram_layers.index(layer_number - 1)]
            self.engram = V41Engram(
                config,
                table_sizes,
                # The multipliers are seeded by the released (logical) block number.
                engram_hash.engram_hash_multipliers(
                    (layer_number - 1) // 2, config.engram_max_ngram_size, compressed_vocab_size
                ),
                token_map,
                ep_group=pg_collection.ep,
                expt_dp_group=pg_collection.expt_dp,
                tp_group=pg_collection.tp,
                init_method=init_method,
            )
        if config.params_dtype is not None:
            convert_module_to_dtype_except_fp32_marked(self, config.params_dtype)

    def estimate_flops(
        self,
        *,
        total_real_tokens_in_batch: float,
        seqlen_squared_sum_in_batch: float,
        include_backward: bool = False,
    ) -> float:
        """Matrix-multiply work of the projections, the sparse attention and the indexer.

        The sparse support uses the window and top-k upper bounds, and the indexer the causal
        half of all (query, compressed position) pairs. Backward is taken as twice the forward
        work of everything but the indexer, which runs without gradients.
        """
        c, tokens = self.config, total_real_tokens_in_batch
        hidden, heads, head_dim = c.hidden_size, c.num_attention_heads, c.v_head_dim
        ratio = self.role.compress_ratio
        slots = c.csa_window_size + (c.dsa_indexer_topk if ratio else 0)
        trained = tokens * (
            hidden * c.q_lora_rank
            + c.q_lora_rank * heads * head_dim
            + hidden * head_dim
            + 2 * heads * head_dim * slots
            + heads * head_dim * c.output_projection_lora_rank
            + c.output_projection_groups * c.output_projection_lora_rank * hidden
        )
        if self.role.is_kv_source:
            trained += tokens * hidden * head_dim * (2 if ratio > 1 else 1)
        if self.engram is not None:
            memory = (c.engram_max_ngram_size - 1) * c.engram_n_heads * c.engram_head_dim
            trained += tokens * memory * (c.mhc_num_residual_streams + 1) * hidden
        indexer = 0.0
        if self.role.is_index_source:
            index_width = c.dsa_indexer_n_heads * c.dsa_indexer_head_dim
            indexer = tokens * (c.q_lora_rank * index_width + hidden * c.dsa_indexer_n_heads)
            indexer += seqlen_squared_sum_in_batch / (2 * ratio) * index_width
            if self.role.is_kv_source:
                indexer += tokens / ratio * head_dim * c.dsa_indexer_head_dim
        forward = 2 * (trained + indexer) + self._hyper_connection_flops(tokens)
        if not include_backward:
            return forward
        return forward + 2 * (2 * trained + self._hyper_connection_flops(tokens))

    def forward(
        self,
        hidden_states: Tensor,
        *,
        attention_mask: Tensor | None = None,
        rotary_pos_emb: Tensor | tuple[Tensor, Tensor] | None = None,
        packed_seq_params: PackedSeqParams | None = None,
        padding_mask: Tensor | None = None,
        input_ids: Tensor | None = None,
    ) -> Tensor:
        """Update the ``[sequence, batch, streams * hidden]`` residual streams.

        The attention is causal within each document; ``attention_mask`` and ``padding_mask``
        are not consulted, so padding must follow the real tokens of its document.
        """
        state = self._state()
        layout = state.documents(hidden_states, packed_seq_params)
        if self.engram is not None:
            if input_ids is None:
                raise ValueError("DeepSeek-V4.1 Engram layers need the token IDs of the batch.")
            hidden_states = layout.sequence(
                self.engram(layout.documents(hidden_states), layout.document_ids(input_ids))
            )

        def attention(collapsed: Tensor) -> Tensor:
            return layout.sequence(self.inner_layer(layout.documents(collapsed), state.csa2))

        hidden_states, state.pre_mix = self.hyper_connection(
            hidden_states, state.pre_mix, attention
        )
        return hidden_states


class V41MoELayer(_V41HybridLayer):
    """Megatron Core's MoE transformer layer inside a single-pass hyper connection."""

    def __init__(
        self,
        config: DeepSeekV41TransformerConfig,
        *,
        pg_collection: ProcessGroupCollection,
        layer_number: int,
        name: str | None = None,
        **kwargs: object,
    ) -> None:
        super().__init__(
            config, pg_collection=pg_collection, layer_number=layer_number, name=name, **kwargs
        )
        if (layer_number - 1) % 2 == 0:
            raise ValueError("DeepSeek-V4.1 MoE layers sit at odd physical positions.")
        self.inner_layer = build_module(
            default_hybrid_stack_spec.submodules.moe_layer,
            config=config,
            layer_number=layer_number,
            pg_collection=pg_collection,
            is_mtp_layer=False,
            add_layer_offset=False,
            name=f"{name}.inner_layer" if name is not None else None,
        )

    def estimate_flops(
        self,
        *,
        total_real_tokens_in_batch: float,
        seqlen_squared_sum_in_batch: float,
        include_backward: bool = False,
    ) -> float:
        """Core's estimate of the MoE layer plus the hyper connection around it."""
        mixing = self._hyper_connection_flops(total_real_tokens_in_batch)
        return estimate_layer_flops(
            self.inner_layer,
            include_backward=include_backward,
            total_real_tokens_in_batch=total_real_tokens_in_batch,
            seqlen_squared_sum_in_batch=seqlen_squared_sum_in_batch,
        ) + (3 * mixing if include_backward else mixing)

    def forward(
        self,
        hidden_states: Tensor,
        *,
        attention_mask: Tensor | None = None,
        rotary_pos_emb: Tensor | tuple[Tensor, Tensor] | None = None,
        packed_seq_params: PackedSeqParams | None = None,
        padding_mask: Tensor | None = None,
        input_ids: Tensor | None = None,
    ) -> Tensor:
        """Update the ``[sequence, batch, streams * hidden]`` residual streams."""
        state = self._state()

        def moe(collapsed: Tensor) -> Tensor:
            # The raw branch output: Core's layer would otherwise add its own residual.
            (output, bias), _ = self.inner_layer._forward_mlp_output_with_bias(
                collapsed, padding_mask=padding_mask, packed_seq_params=packed_seq_params
            )
            return output if bias is None else output + bias

        hidden_states, state.pre_mix = self.hyper_connection(hidden_states, state.pre_mix, moe)
        return hidden_states


class V41OutputNorm(nn.Module):
    """Collapse the residual streams with the last sublayer's weights, then RMS-normalize.

    DeepSeek-V4.1 has no learned output contraction: the collapse weights that the last MoE
    sublayer leaves behind select the stream mix that the prediction head reads.
    """

    forward_state: V41ForwardState | None = None

    def __init__(
        self, config: DeepSeekV41TransformerConfig, hidden_size: int, eps: float = 1e-5
    ) -> None:
        super().__init__()
        self.n = config.mhc_num_residual_streams
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=config.params_dtype))

    def forward(self, hidden_states: Tensor) -> Tensor:
        """``[sequence, batch, streams * hidden]`` to ``[sequence, batch, hidden]``."""
        state = self.forward_state
        if state is None or state.pre_mix is None:
            raise RuntimeError(
                "The DeepSeek-V4.1 output norm runs after the hybrid layers of "
                "DeepSeekV41HybridModel.forward."
            )
        collapsed = ops.aggregate_streams(hidden_states, state.pre_mix, self.n)
        return ops.rms_norm(collapsed, self.weight, self.eps)


@dataclass
class V41AttentionLayerConfig(DeepSeekV41TransformerConfig):
    """Per-layer config that builds a :class:`V41AttentionLayer`."""

    layer_type: ClassVar[type[MegatronModule]] = V41AttentionLayer


@dataclass
class V41MoELayerConfig(DeepSeekV41TransformerConfig):
    """Per-layer config that builds a :class:`V41MoELayer`."""

    layer_type: ClassVar[type[MegatronModule]] = V41MoELayer


def get_deepseek_v41_layer_config_list(
    config: DeepSeekV41TransformerConfig,
) -> list[DeepSeekV41TransformerConfig]:
    """One attention and one MoE layer config per released block, in execution order."""
    if config.num_layers % 2:
        raise ValueError("DeepSeek-V4.1 uses an attention/MoE layer pair for every block.")
    layers: list[DeepSeekV41TransformerConfig] = []
    for _ in range(config.num_layers // 2):
        layers.append(V41AttentionLayerConfig.from_config(config))
        layers.append(V41MoELayerConfig.from_config(config))
    return layers


def get_deepseek_v41_hybrid_stack_spec() -> ModuleSpec:
    """Core's hybrid stack with the stream-collapsing DeepSeek-V4.1 output norm."""
    from dataclasses import replace

    return replace(
        default_hybrid_stack_spec,
        submodules=replace(default_hybrid_stack_spec.submodules, final_norm=V41OutputNorm),
    )
