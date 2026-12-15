# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""DeepSeek-V4.1 blocks as custom layers of Megatron Core's ``HybridModel``.

Each released block becomes two hybrid layers, as in Megatron Core's DeepSeek-V4: an attention
layer followed by a MoE layer. Both wrap their sublayer in a single-pass hyper connection and
nest it under ``inner_layer``, so parameter names match Core's DeepSeek layout
(``decoder.layers.<2i>.inner_layer.self_attention...``, ``decoder.layers.<2i + 1>.inner_layer.mlp...``,
``decoder.layers.<n>.hyper_connection...``). The MoE sublayer is Core's own MoE transformer
layer.

A layer reads what earlier layers computed: the hyper-connection collapse weights that every
sublayer leaves for the next one, and the CSA2 keys/values and selections that attention layers
share. The layers therefore take that state as an argument and return it updated; the stack
(:mod:`.stack`) threads it through recomputation and pipeline stages.
"""

from dataclasses import dataclass
from typing import ClassVar

import torch
from torch import Tensor, nn

from megatron.bridge.models.deepseek.deepseek_v41.deepseek_v41_config import (
    DeepSeekV41TransformerConfig,
)
from megatron.bridge.models.deepseek.deepseek_v41.modeling import engram_hash, ops
from megatron.bridge.models.deepseek.deepseek_v41.modeling.engram import V41Engram
from megatron.bridge.models.deepseek.deepseek_v41.modeling.layout import DocumentLayout
from megatron.bridge.models.deepseek.deepseek_v41.modeling.sparse_attention import (
    V41AttentionBranch,
    V41HyperConnection,
    csa2_layer_role,
)
from megatron.bridge.models.deepseek.deepseek_v41.modeling.state import (
    V41State,
    csa2_state,
    with_csa2,
)
from megatron.core.activation_policy.recompute.residual_recompute import (
    ResidualStreamRecomputeContext,
)
from megatron.core.models.hybrid.hybrid_layer_allocation import PipelineSplit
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
from megatron.core.transformer.spec_utils import build_module


class _V41HybridLayer(MegatronModule):
    """Shared construction of the attention and MoE layers.

    The layers are called by :class:`~.stack.DeepSeekV41Stack`, which passes the state of the
    forward pass in and takes the updated state back.
    """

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
        del pp_layer_offset  # layer_number is already global
        self.layer_number = layer_number
        self.tp_group = pg_collection.tp
        self.hyper_connection = V41HyperConnection(config)
        for parameter in self.hyper_connection.parameters():
            mark_keep_in_fp32(parameter)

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
        streams: Tensor,
        state: V41State,
        layout: DocumentLayout,
        *,
        packed_seq_params: PackedSeqParams | None = None,
        padding_mask: Tensor | None = None,
        recompute: ResidualStreamRecomputeContext | None = None,
    ) -> tuple[Tensor, V41State]:
        """Update the ``[sequence, batch, streams * hidden]`` residual streams and the state.

        The attention is causal within each document; ``padding_mask`` is not consulted, so
        padding must follow the real tokens of its document. With context parallelism the
        layer reads the last tokens of the previous rank and, when it compresses its input,
        shares the result with every rank (see :mod:`.layout`). ``recompute`` is this layer's
        share of a selective ``mhc`` recompute block.
        """
        del packed_seq_params, padding_mask  # the layout already describes the documents
        if self.engram is not None:
            if not state.token_ids.size(1):
                raise ValueError("DeepSeek-V4.1 Engram layers need the token IDs of the batch.")
            # A token's memory depends on token IDs only, and those carry their halo already.
            streams = layout.sequence(self.engram(layout.documents(streams), state.token_ids))
        csa2 = csa2_state(state, layout)

        def attention(collapsed: Tensor) -> Tensor:
            return layout.sequence(self.inner_layer(layout.with_halo(collapsed), csa2))

        streams, pre_mix = self.hyper_connection(streams, state.pre_mix, attention, recompute)
        return streams, with_csa2(state, csa2)._replace(pre_mix=pre_mix)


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
        streams: Tensor,
        state: V41State,
        layout: DocumentLayout,
        *,
        packed_seq_params: PackedSeqParams | None = None,
        padding_mask: Tensor | None = None,
        recompute: ResidualStreamRecomputeContext | None = None,
    ) -> tuple[Tensor, V41State]:
        """Update the ``[sequence, batch, streams * hidden]`` residual streams and the state.

        ``recompute`` is this layer's share of a selective ``mhc`` recompute block.
        """
        del layout

        def moe(collapsed: Tensor) -> Tensor:
            # The raw branch output: Core's layer would otherwise add its own residual.
            (output, bias), _ = self.inner_layer._forward_mlp_output_with_bias(
                collapsed, padding_mask=padding_mask, packed_seq_params=packed_seq_params
            )
            return output if bias is None else output + bias

        streams, pre_mix = self.hyper_connection(streams, state.pre_mix, moe, recompute)
        return streams, state._replace(pre_mix=pre_mix)


class V41OutputNorm(nn.Module):
    """Collapse the residual streams with the last sublayer's weights, then RMS-normalize.

    DeepSeek-V4.1 has no learned output contraction: the collapse weights that the last MoE
    sublayer leaves behind select the stream mix that the prediction head reads.
    """

    def __init__(
        self, config: DeepSeekV41TransformerConfig, hidden_size: int, eps: float = 1e-5
    ) -> None:
        super().__init__()
        self.n = config.mhc_num_residual_streams
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=config.params_dtype))

    def forward(self, streams: Tensor, pre_mix: Tensor) -> Tensor:
        """``[sequence, batch, streams * hidden]`` to ``[sequence, batch, hidden]``."""
        return ops.rms_norm(ops.aggregate_streams(streams, pre_mix, self.n), self.weight, self.eps)


@dataclass
class V41AttentionLayerConfig(DeepSeekV41TransformerConfig):
    """Per-layer config that builds a :class:`V41AttentionLayer`."""

    layer_type: ClassVar[type[MegatronModule]] = V41AttentionLayer


@dataclass
class V41MoELayerConfig(DeepSeekV41TransformerConfig):
    """Per-layer config that builds a :class:`V41MoELayer`."""

    layer_type: ClassVar[type[MegatronModule]] = V41MoELayer


def pipeline_block_counts(num_blocks: int, num_stages: int) -> list[int]:
    """Blocks of every pipeline stage (virtual stages included), as even as possible."""
    if num_stages < 1 or num_blocks < num_stages:
        raise ValueError(
            f"{num_blocks} DeepSeek-V4.1 blocks cannot fill {num_stages} pipeline stages; every "
            "stage needs at least one block."
        )
    base, extra = divmod(num_blocks, num_stages)
    return [base + (stage < extra) for stage in range(num_stages)]


def get_deepseek_v41_layer_config_list(
    config: DeepSeekV41TransformerConfig,
) -> list[DeepSeekV41TransformerConfig | type[PipelineSplit]]:
    """One attention and one MoE layer config per released block, in execution order.

    With pipeline parallelism the list carries a ``PipelineSplit`` between stages. A block's
    attention and MoE layers always share a stage.
    """
    if config.num_layers % 2:
        raise ValueError("DeepSeek-V4.1 uses an attention/MoE layer pair for every block.")
    stages = config.pipeline_model_parallel_size * (
        config.virtual_pipeline_model_parallel_size or 1
    )
    layers: list[DeepSeekV41TransformerConfig | type[PipelineSplit]] = []
    for stage, blocks in enumerate(pipeline_block_counts(config.num_layers // 2, stages)):
        if stage:
            layers.append(PipelineSplit)
        for _ in range(blocks):
            layers.append(V41AttentionLayerConfig.from_config(config))
            layers.append(V41MoELayerConfig.from_config(config))
    return layers
