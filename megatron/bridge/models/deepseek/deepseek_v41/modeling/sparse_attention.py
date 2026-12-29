# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# The module structure follows DeepSeek's reference implementation of DeepSeek-V4.1:
# https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py
# Source license: MIT (Copyright (c) 2023 DeepSeek); see LICENSE.deepseek in this directory.

"""DeepSeek-V4.1 attention sublayer and hyper-connection mixer as plain PyTorch modules.

The attention is multi-latent attention over a sliding window of raw keys plus, on layers with a
compression ratio, the top-scoring positions of a compressed key/value sequence (CSA2). Layers
share that compressed sequence and the selection through a :class:`CSA2State`:

* a *KV source* layer compresses its own input and publishes the compressed keys/values and the
  index keys derived from them;
* an *index source* layer runs its indexer over the published index keys and publishes the
  selected positions (a "Full" layer is both; a "Reindex" layer is an index source only);
* every other layer with a compression ratio reuses the last published selection ("Reuse").

With ``dsa_kernel_backend="cudnn"`` the sparse attention, the sparse indexer loss and the hyper
connections run on Megatron Core's fused kernels (:mod:`.kernels`); otherwise everything is
:mod:`.ops`.

The parameter names match Megatron Core's DeepSeek-V4 attention and hyper-connection modules.
All modules take batch-major tensors and treat every row as one causal document. With context
parallelism a row is the stretch of a document that one rank holds; the layout in the
:class:`CSA2State` then says where the row sits in its document and shares what a KV source
compresses with the ranks that hold the rest.
"""

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from megatron.bridge.models.deepseek.deepseek_v41.modeling import kernels, ops
from megatron.bridge.models.deepseek.deepseek_v41.modeling.projection import linear, project, weight


@dataclass(frozen=True)
class CSA2LayerRole:
    """What one attention layer contributes to, and reads from, the shared CSA2 state."""

    compress_ratio: int
    """0 for sliding-window attention only; otherwise tokens per compressed position."""

    is_kv_source: bool
    """The layer compresses its input into the shared keys/values and index keys."""

    is_index_source: bool
    """The layer selects compressed positions with its own indexer."""

    is_candidate_source: bool
    """The layer's indexer also publishes the candidate blocks for later index sources."""

    uses_candidates: bool
    """The layer's indexer selects inside the candidate blocks of an earlier layer."""


def csa2_layer_role(config: Any, layer_number: int) -> CSA2LayerRole:
    """Read a layer's CSA2 role from the model config.

    Args:
        config: Config with ``csa_compress_ratios`` and the ``csa2_*`` layer lists, all indexed
            by zero-based physical layer.
        layer_number: One-based physical layer number of the attention layer.
    """
    index = layer_number - 1
    candidate_source = config.csa2_candidate_source_layer
    is_index_source = index in config.csa2_index_source_layers
    return CSA2LayerRole(
        compress_ratio=config.csa_compress_ratios[index],
        is_kv_source=index in config.csa2_kv_source_layers,
        is_index_source=is_index_source,
        is_candidate_source=candidate_source is not None and index == candidate_source,
        uses_candidates=(
            is_index_source and candidate_source is not None and index > candidate_source
        ),
    )


@dataclass
class CSA2State:
    """Tensors that attention layers hand down the stack during one forward pass."""

    compressed_kv: Tensor | None = None
    """``[batch, positions, head_dim]`` rotated compressed keys/values of the last KV source."""

    index_keys: Tensor | None = None
    """``[batch, positions, index_head_dim]`` rotated index keys of the last KV source."""

    topk_indices: Tensor | None = None
    """``[batch, sequence, slots]`` selection of the last index source."""

    candidates: Tensor | None = None
    """``[batch, sequence, blocks]`` sorted block IDs of the candidate source, padded with -1."""

    compress_ratio: int = 0
    """Compression ratio of the published keys/values."""

    valid_tokens: Tensor | None = None
    """``[batch, sequence]`` bool of the real tokens; None when every token is real."""

    indexer_loss: Tensor | None = None
    """Sum of the indexer supervision losses of the layers run so far, already scaled."""

    layout: Any | None = None
    """Where the rows sit in their documents (:class:`~.layout.DocumentLayout`); None when
    every row is a whole document."""

    def publish(self, values: Tensor, ratio: int) -> Tensor:
        """Give every row all compressed positions of its document, from whichever rank.

        Args:
            values: ``[batch, sequence // ratio, dim]`` compressed positions computed here.
            ratio: Tokens per compressed position.

        Returns:
            ``[batch, positions, dim]``; ``values`` itself when the rows are whole documents.
        """
        return values if self.layout is None else self.layout.publish(values, ratio)

    def token_positions(self) -> Tensor | None:
        """``[batch, sequence]`` position of every column in its document; None if its own."""
        return None if self.layout is None else self.layout.token_positions

    def visible_lengths(self, seq_len: int, ratio: int, device: torch.device) -> Tensor:
        """Number of compressed positions each query can attend to (see :mod:`.ops`)."""
        positions = self.token_positions()
        if positions is None:
            return ops.visible_compressed_lengths(seq_len, ratio, device)
        return ((positions + 1) // ratio).unsqueeze(-1)


@dataclass
class IndexerSupervision:
    """What an index source's loss needs once the layer's attention has run."""

    scores: Tensor
    """Scores over all positions for PyTorch or only the selected slots for the fused loss."""

    target_set: Tensor | None = None
    """``[batch, sequence, positions]`` bool of the positions each query is trained on."""

    selected: Tensor | None = None
    """Fused loss only: ``[batch, sequence, slots]`` selected positions, -1 in unused slots."""

    index_query: Tensor | None = None
    """Fused loss only: ``[batch, sequence, index_heads, index_dim]`` rotated indexer queries."""

    index_keys: Tensor | None = None
    """Fused loss only: ``[batch, positions, index_dim]`` rotated indexer keys."""

    head_weights: Tensor | None = None
    """Fused loss only: ``[batch, sequence, index_heads]`` scaled head weights."""


def recomputes(config: Any, module: str) -> bool:
    """Whether selective activation recomputation covers ``module`` of the layers."""
    return getattr(config, "recompute_granularity", None) == "selective" and module in (
        getattr(config, "recompute_modules", None) or ()
    )


def uses_fused_kernels(config: Any) -> bool:
    """Whether the config asks for Megatron Core's fused sparse-attention kernels."""
    return getattr(config, "dsa_kernel_backend", None) == "cudnn"


class V41RMSNorm(nn.Module):
    """RMS normalization computed in FP32, with the epsilon inside the square root.

    Args:
        dim: Channels of the normalized dimension.
        eps: Epsilon inside the square root.
        fused: Normalize BF16 activations with Transformer Engine's kernel, which reads the
            input and writes the output once; the PyTorch arithmetic takes several passes
            over FP32 copies of them.
    """

    def __init__(self, dim: int, eps: float, fused: bool = False) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))
        # Kept out of the submodules: the module's state is its weight, whichever arithmetic
        # runs, and the kernel's module would add a state entry of its own.
        self.__dict__["_kernel"] = None
        if fused:
            import transformer_engine.pytorch as te

            self.__dict__["_kernel"] = te.RMSNorm(normalized_shape=dim, eps=eps)

    def forward(self, x: Tensor) -> Tensor:
        """Normalize the last dimension of ``x``."""
        kernel = self._kernel
        if kernel is None or x.dtype != torch.bfloat16 or self.weight.dtype != torch.bfloat16:
            return ops.rms_norm(x, self.weight, self.eps)
        if kernel.weight is not self.weight:
            kernel.weight = self.weight
        return kernel(x)


class V41Compressor(nn.Module):
    """Pool ``compress_ratio`` consecutive tokens into one key/value latent, before RoPE."""

    def __init__(
        self, config: Any, compress_ratio: int, init_method: Callable[[Tensor], Any] | None
    ) -> None:
        super().__init__()
        self.compress_ratio = compress_ratio
        # One token per group is projected in the model's dtype and needs no gate; the softmax
        # pooling of several tokens runs in FP32 on weights cast for it.
        build = weight if compress_ratio > 1 else linear
        self.linear_wkv = build(config.hidden_size, config.v_head_dim, init_method)
        self.linear_wgate = (
            weight(config.hidden_size, config.v_head_dim, init_method)
            if compress_ratio > 1
            else None
        )
        fused = uses_fused_kernels(config)
        self.norm = V41RMSNorm(config.v_head_dim, config.layernorm_epsilon, fused)

    def forward(self, x: Tensor) -> Tensor:
        """``[batch, sequence, hidden]`` to ``[batch, sequence // compress_ratio, head_dim]``."""
        if self.linear_wgate is None:
            return self.norm(self.linear_wkv(x))
        # The softmax pooling runs in FP32, as do the projections that feed it.
        hidden = x.float()
        kv = F.linear(hidden, self.linear_wkv().float())
        gate = F.linear(hidden, self.linear_wgate().float())
        return self.norm(ops.pool_compressed_kv(kv, gate, self.compress_ratio).to(x.dtype))


class V41Indexer(nn.Module):
    """Select the compressed positions each query attends to.

    The selection itself is not differentiable. With ``dsa_indexer_loss_coeff`` the indexer is
    trained to rank compressed keys the way the attention weighs them (see
    :func:`~.ops.indexer_supervision_loss`); without it the indexer is frozen. Either way the
    indexer reads detached inputs, so it never shapes the rest of the model.
    """

    def __init__(
        self, config: Any, role: CSA2LayerRole, init_method: Callable[[Tensor], Any] | None
    ) -> None:
        super().__init__()
        self.role = role
        self.n_heads = config.dsa_indexer_n_heads
        self.head_dim = config.dsa_indexer_head_dim
        self.rope_dim = config.qk_pos_emb_head_dim
        self.topk = config.dsa_indexer_topk
        self.candidate_topk_blocks = config.csa2_candidate_topk_blocks
        self.candidate_block_size = config.csa2_candidate_block_size
        self.loss_coeff = float(getattr(config, "dsa_indexer_loss_coeff", None) or 0.0)
        self.sparse_loss = bool(getattr(config, "dsa_indexer_use_sparse_loss", False))
        # The fused loss trains the indexer on its own selection only, and cuDNN's backward for
        # it is built for one head width; any other setting keeps the PyTorch loss.
        fused = uses_fused_kernels(config) and self.head_dim == kernels.INDEX_HEAD_DIM
        self.fused_loss = fused and self.sparse_loss
        # The kernels' scores carry no gradient: they serve a frozen indexer and the fused loss.
        self.fused_selection = (
            fused
            and self.n_heads in kernels.INDEX_HEADS
            and (self.loss_coeff <= 0 or self.fused_loss)
        )
        precision = getattr(config, "dsa_indexer_precision", "bf16")
        if precision not in ("bf16", "mxfp8"):
            raise ValueError("dsa_indexer_precision must be 'bf16' or 'mxfp8'.")
        self.mxfp8 = precision == "mxfp8"
        if self.mxfp8 and not self.fused_selection:
            raise ValueError(
                "MXFP8 selection requires cuDNN, 32 or 64 indexer heads of width 128, "
                "and sparse supervision or a frozen indexer."
            )
        self.linear_wq_b = linear(
            config.q_lora_rank, self.n_heads * self.head_dim, init_method, config
        )
        self.linear_weights_proj = linear(config.hidden_size, self.n_heads, init_method)
        # Index keys derive from the compressor's latent, so only a KV source owns them.
        self.linear_wk = self.k_norm = None
        if role.is_kv_source:
            self.linear_wk = linear(config.v_head_dim, self.head_dim, init_method)
            self.k_norm = V41RMSNorm(
                self.head_dim, config.layernorm_epsilon, uses_fused_kernels(config)
            )
        if self.loss_coeff <= 0:
            self.requires_grad_(False)

    def forward(
        self,
        x: Tensor,
        query_latent: Tensor,
        kv_latent: Tensor | None,
        freqs: Tensor,
        group_freqs: Tensor,
        state: CSA2State,
        offset: int,
    ) -> tuple[Tensor, IndexerSupervision | None]:
        """Select compressed positions and, when the indexer trains, keep what its loss needs.

        Args:
            x: ``[batch, sequence, hidden]`` attention input.
            query_latent: ``[batch, sequence, q_lora_rank]`` normalized query latent.
            kv_latent: This layer's compressed latent before RoPE; required on a KV source.
            freqs: Rotations of the token positions, ``[sequence, rope_dim // 2]`` or one set
                per row.
            group_freqs: Rotations of the first token of every compressed group.
            state: Shared CSA2 state; a KV source publishes its index keys and a candidate
                source its candidate blocks.
            offset: Row of the first compressed position in the attention's key/value tensor.

        Returns:
            ``[batch, sequence, slots]`` rows of the selected compressed positions; then, only
            while the indexer trains, the inputs of its loss.
        """
        ratio = self.role.compress_ratio
        seq_len = x.size(1)
        supervised = self.loss_coeff > 0 and torch.is_grad_enabled()
        with torch.set_grad_enabled(supervised):
            # The loss trains the index keys but must not reach the compressor or the trunk.
            if self.linear_wk is not None:
                if kv_latent is None:
                    raise ValueError("A CSA2 KV source must compress its input before indexing.")
                keys = self.k_norm(self.linear_wk(kv_latent.detach()))
                state.index_keys = state.publish(
                    ops.rotate_tail(keys, group_freqs, self.rope_dim), ratio
                )
            if state.index_keys is None:
                raise ValueError("A CSA2 index source needs index keys from an earlier KV source.")
            positions = state.index_keys.size(1)
            if not positions:
                # No document here is long enough to have a compressed position yet.
                selected = torch.empty(x.size(0), seq_len, 0, dtype=torch.long, device=x.device)
                if not supervised:
                    return selected, None
                # The other ranks of a context-parallel group may hold positions. Every rank
                # returns its share of the index keys' gradient, so this rank's (zero) loss
                # must depend on them too. It must also depend on the indexer's two projections:
                # overlapped gradient reduction waits for a gradient of every trainable weight.
                anchor = (
                    state.index_keys.sum()
                    + project(self.linear_wq_b, query_latent.detach()).sum()
                    + self.linear_weights_proj(x.detach()).sum()
                )
                scores = state.index_keys.new_zeros(x.size(0), seq_len, 0) + anchor
                return selected, IndexerSupervision(scores, selected.bool())
            query = project(self.linear_wq_b, query_latent.detach())
            query = ops.rotate_tail_(query, freqs, self.rope_dim, heads=self.n_heads)
            query = query.unflatten(-1, (self.n_heads, self.head_dim))
            head_weights = self.linear_weights_proj(x.detach()) * (
                self.head_dim**-0.5 * self.n_heads**-0.5
            )
            visible = state.visible_lengths(seq_len, ratio, x.device)
            first_key = None
            if state.layout is not None and state.layout.document_starts is not None:
                # Graph packs keep all compressed groups in one physical table.
                first_key = (state.layout.document_starts // ratio).unsqueeze(-1)
                visible = torch.where(visible > 0, visible + first_key, 0)
            if self.role.uses_candidates and state.candidates is None:
                raise ValueError("The CSA2 candidate source must run before its consumers.")
            if self.fused_selection:
                local, blocks, prediction = kernels.select_indexer_keys(
                    query,
                    state.index_keys,
                    head_weights,
                    visible,
                    self.topk,
                    candidates=state.candidates if self.role.uses_candidates else None,
                    block_size=self.candidate_block_size,
                    publish_blocks=(
                        self.candidate_topk_blocks if self.role.is_candidate_source else 0
                    ),
                    first_key=first_key,
                    mxfp8=self.mxfp8,
                    supervised=supervised,
                )
                if blocks is not None:
                    state.candidates = blocks
                selected = torch.where(local < 0, -1, local + offset)
                if not supervised:
                    return selected, None
                return selected, IndexerSupervision(
                    prediction,
                    selected=local,
                    index_query=query,
                    index_keys=state.index_keys,
                    head_weights=head_weights,
                )

            with torch.set_grad_enabled(supervised and not self.fused_loss):
                scores = ops.indexer_scores(query, state.index_keys, head_weights, visible)
                if first_key is not None:
                    scores.masked_fill_(
                        torch.arange(positions, device=x.device) < first_key, -torch.inf
                    )

        with torch.no_grad():
            ranking = scores.detach()
            if self.role.is_candidate_source:
                state.candidates = ops.select_candidate_blocks(
                    ranking, visible, self.candidate_topk_blocks, self.candidate_block_size
                )
            elif self.role.uses_candidates:
                keep = ops.candidate_mask(state.candidates, self.candidate_block_size, positions)
                ranking = ranking.masked_fill(~keep, -torch.inf)
            selected = ops.select_topk_positions(ranking, visible, self.topk, offset)
            if not supervised:
                return selected, None
            if self.fused_loss:
                local = torch.where(selected < 0, -1, selected - offset)
                return selected, IndexerSupervision(
                    scores.gather(-1, local.clamp_min(0)),
                    selected=local,
                    index_query=query,
                    index_keys=state.index_keys,
                    head_weights=head_weights,
                )
            if self.sparse_loss:
                target_set = ops.selected_positions_mask(selected, offset, positions)
            else:
                # Every key in reach; a Reindex layer inside the candidates only sees those.
                target_set = ranking > -torch.inf
        return selected, IndexerSupervision(scores, target_set)


class V41CoreAttention(nn.Module):
    """Sparse attention kernel inputs: the sink logits and the CSA2 compressor and indexer."""

    def __init__(
        self, config: Any, role: CSA2LayerRole, init_method: Callable[[Tensor], Any] | None
    ) -> None:
        super().__init__()
        self.role = role
        self.rope_dim = config.qk_pos_emb_head_dim
        self.attn_sink = nn.Parameter(torch.zeros(config.num_attention_heads))
        self.compressor = (
            V41Compressor(config, role.compress_ratio, init_method) if role.is_kv_source else None
        )
        self.indexer = V41Indexer(config, role, init_method) if role.is_index_source else None

    def forward(self) -> Tensor:
        """Return the ``[heads]`` sink logits (a call, so that forward pre-hooks run)."""
        return self.attn_sink

    def compressed_inputs(
        self, x: Tensor, query_latent: Tensor, freqs: Tensor, state: CSA2State, offset: int
    ) -> tuple[Tensor, Tensor, IndexerSupervision | None]:
        """Return this layer's compressed keys/values and the rows its queries select from them.

        Args:
            x: ``[batch, sequence, hidden]`` attention input.
            query_latent: ``[batch, sequence, q_lora_rank]`` normalized query latent.
            freqs: Rotations of the token positions, ``[sequence, rope_dim // 2]`` or one set
                per row.
            state: Shared CSA2 state, read and updated according to the layer's role.
            offset: Row of the first compressed position in the attention's key/value tensor.

        Returns:
            ``[batch, positions, head_dim]`` keys/values of the rows' documents,
            ``[batch, sequence, slots]`` selected rows, and, on an index source whose indexer
            trains, the inputs of its loss (see :class:`V41Indexer`).
        """
        ratio = self.role.compress_ratio
        seq_len = x.size(1)
        # A latent stands for the first token of its group.
        group_freqs = freqs[..., : seq_len - seq_len % ratio : ratio, :]

        latent = self.compressor(x) if self.compressor is not None else None
        # The indexer reads the latent before RoPE, so it runs before the latent is published.
        supervision = None
        if self.indexer is not None:
            state.topk_indices, supervision = self.indexer(
                x, query_latent, latent, freqs, group_freqs, state, offset
            )
        if latent is not None:
            state.compressed_kv = state.publish(
                ops.rotate_tail(latent, group_freqs, self.rope_dim), ratio
            )
            state.compress_ratio = ratio

        if state.compressed_kv is None or state.topk_indices is None:
            raise ValueError(
                "A CSA2 layer with a compression ratio needs an earlier KV source and index "
                "source."
            )
        if state.compress_ratio != ratio:
            raise ValueError(
                f"A CSA2 layer with ratio {ratio} cannot read keys/values compressed with ratio "
                f"{state.compress_ratio}."
            )
        return state.compressed_kv, state.topk_indices, supervision


class V41SelfAttention(nn.Module):
    """Multi-latent attention with low-rank queries and a grouped low-rank output projection."""

    def __init__(
        self, config: Any, role: CSA2LayerRole, init_method: Callable[[Tensor], Any] | None = None
    ) -> None:
        super().__init__()
        self.role = role
        self.n_heads = config.num_attention_heads
        self.head_dim = config.v_head_dim
        self.rope_dim = config.qk_pos_emb_head_dim
        self.n_groups = config.output_projection_groups
        self.o_lora_rank = config.output_projection_lora_rank
        self.window = config.csa_window_size
        self.scale = self.head_dim**-0.5
        self.fused = uses_fused_kernels(config)
        self.recompute_up_proj = recomputes(config, "mla_up_proj")
        self.per_token_loss = bool(getattr(config, "calculate_per_token_loss", False))
        if self.n_heads % self.n_groups:
            raise ValueError("The attention heads must divide evenly into output groups.")

        # Sliding-window layers use the plain base; compressed layers the YaRN-scaled one.
        if role.compress_ratio:
            rope = dict(
                base=config.csa_compress_rotary_base,
                original_seq_len=config.original_max_position_embeddings,
                factor=config.rotary_scaling_factor,
                beta_fast=config.beta_fast,
                beta_slow=config.beta_slow,
            )
        else:
            rope = dict(base=config.attention_rotary_base)
        # FP32 whatever the model's dtype, so not a buffer: a cast of the module would round
        # it. The first forward pass moves it to the device of its input.
        self._rotation_key = (self.rope_dim, *rope.items())
        self._angular_frequencies = ops.rope_angular_frequencies(self.rope_dim, **rope)

        hidden, eps = config.hidden_size, config.layernorm_epsilon
        # FP8 training quantizes the four projections of the attention itself.
        self.linear_q_down_proj = linear(hidden, config.q_lora_rank, init_method, config)
        self.q_layernorm = V41RMSNorm(config.q_lora_rank, eps, self.fused)
        self.linear_q_up_proj = linear(
            config.q_lora_rank, self.n_heads * self.head_dim, init_method, config
        )
        self.linear_kv_proj = linear(hidden, self.head_dim, init_method, config)
        self.kv_layernorm = V41RMSNorm(self.head_dim, eps, self.fused)
        # Block-diagonal over the groups: each projects only its own heads.
        self.linear_o_group_proj = nn.Parameter(
            torch.empty(
                self.n_groups * self.o_lora_rank, self.n_heads * self.head_dim // self.n_groups
            )
        )
        if init_method is not None:
            init_method(self.linear_o_group_proj)
        else:
            nn.init.normal_(self.linear_o_group_proj, std=0.02)
        self.linear_proj = linear(self.n_groups * self.o_lora_rank, hidden, init_method, config)
        self.core_attention = V41CoreAttention(config, role, init_method)

    def forward(self, x: Tensor, state: CSA2State) -> Tensor:
        """Attend within each row of ``x``.

        Args:
            x: ``[batch, sequence, hidden]`` normalized attention input.
            state: Shared CSA2 state of this forward pass.

        Returns:
            ``[batch, sequence, hidden]``.
        """
        batch, seq_len, _ = x.shape
        layout = state.layout
        rotations = layout.rotations if layout is not None else {}
        if self._rotation_key not in rotations:
            positions = state.token_positions()
            if positions is None:
                positions = torch.arange(seq_len, device=x.device)
            self._angular_frequencies = self._angular_frequencies.to(x.device)
            rotations[self._rotation_key] = ops.rope_rotations(self._angular_frequencies, positions)
        freqs = rotations[self._rotation_key]

        query_latent = self.q_layernorm(project(self.linear_q_down_proj, x))
        up_projection = None
        if self.recompute_up_proj and self.training:
            # The query is by far the widest tensor of the layer: release it after the forward
            # pass and project the latent again in backward.
            from megatron.core.tensor_parallel.random import CheckpointWithoutOutput

            up_projection = CheckpointWithoutOutput()
            query = up_projection.checkpoint(self._up_project, query_latent, freqs)
        else:
            query = self._up_project(query_latent, freqs)

        kv = self.kv_layernorm(project(self.linear_kv_proj, x))
        kv = ops.rotate_tail(kv, freqs, self.rope_dim)
        windows = layout.windows if layout is not None else {}
        if self.window not in windows:
            window = ops.window_indices(seq_len, self.window, x.device).expand(batch, -1, -1)
            if layout is not None and layout.document_starts is not None:
                first = torch.arange(seq_len, device=x.device) - layout.token_positions
                window = window.masked_fill(window < first.unsqueeze(-1), -1)
            windows[self.window] = window
        indices = windows[self.window]
        window_kv, compressed, supervision, selected = kv, None, None, None
        if self.role.compress_ratio:
            compressed, selected, supervision = self.core_attention.compressed_inputs(
                x, query_latent, freqs, state, offset=seq_len
            )
            kv = torch.cat([kv, compressed], dim=1)

        sink, lse = self.core_attention(), None
        # The output loses the query's rotation again, so every position's is in one frame.
        if self.fused:
            output, lse = kernels.sparse_attention(
                query, kv, sink, indices, self.scale, freqs, selected=selected, layout=layout
            )
        else:
            if selected is not None:
                indices = torch.cat([indices, selected], dim=-1)
            output = ops.sparse_attention(query, kv, sink, indices, self.scale)
            output = ops.rotate_tail(output, freqs, self.rope_dim, inverse=True)
        if supervision is not None:
            self._supervise_indexer(supervision, query, window_kv, compressed, lse, state)
        if up_projection is not None:
            # Backward reaches the attention output before it needs the query.
            up_projection.discard_output_and_register_recompute(output)
        output = output.reshape(batch, seq_len, self.n_groups, -1)
        group_weight = self.linear_o_group_proj.view(self.n_groups, self.o_lora_rank, -1)
        output = ops.grouped_projection(output, group_weight)
        return project(self.linear_proj, output.flatten(2))

    def _up_project(self, query_latent: Tensor, freqs: Tensor) -> Tensor:
        """``[batch, sequence, rank]`` latent to rotated ``[batch, sequence, heads, head_dim]``."""
        # By far the widest tensor of the layer: rotated where it is.
        query = project(self.linear_q_up_proj, query_latent)
        query = ops.rotate_tail_(query, freqs, self.rope_dim, heads=self.n_heads)
        return query.unflatten(-1, (self.n_heads, self.head_dim))

    def _supervise_indexer(
        self,
        supervision: IndexerSupervision,
        query: Tensor,
        window_kv: Tensor,
        compressed: Tensor,
        lse: Tensor | None,
        state: CSA2State,
    ) -> None:
        """Add this layer's indexer loss, per real token and scaled, to the shared state."""
        scores, sink = supervision.scores, self.core_attention()
        if supervision.selected is not None:
            loss = kernels.sparse_indexer_loss(
                supervision.index_query,
                supervision.index_keys,
                supervision.head_weights,
                scores,
                supervision.selected,
                query,
                compressed,
                sink,
                lse,
                self.scale,
                state.valid_tokens,
            )
        else:
            loss = ops.indexer_supervision_loss(
                scores,
                supervision.target_set,
                query.detach(),
                window_kv.detach(),
                compressed.detach(),
                sink.detach(),
                self.window,
                self.scale,
                state.valid_tokens,
                state.token_positions(),
            )
        if not self.per_token_loss:
            tokens = (
                scores.size(0) * scores.size(1)
                if state.valid_tokens is None
                else state.valid_tokens.sum().clamp_min(1)
            )
            loss = loss / tokens
        loss = loss * self.core_attention.indexer.loss_coeff
        state.indexer_loss = loss if state.indexer_loss is None else state.indexer_loss + loss


class V41AttentionBranch(nn.Module):
    """Input normalization followed by attention; the residual belongs to the hyper connection."""

    def __init__(
        self, config: Any, role: CSA2LayerRole, init_method: Callable[[Tensor], Any] | None = None
    ) -> None:
        super().__init__()
        self.input_layernorm = V41RMSNorm(
            config.hidden_size, config.layernorm_epsilon, uses_fused_kernels(config)
        )
        self.self_attention = V41SelfAttention(config, role, init_method)

    def forward(self, x: Tensor, state: CSA2State) -> Tensor:
        """``[batch, sequence, hidden]`` to ``[batch, sequence, hidden]``."""
        return self.self_attention(self.input_layernorm(x), state)


class V41HyperConnection(nn.Module):
    """Single-pass hyper connection around one sublayer.

    The residual is ``mhc_num_residual_streams`` parallel streams. Each sublayer computes one
    set of mixing coefficients from the streams it reads: it writes back with its own ``post``
    and ``comb`` and leaves its ``pre`` for the next sublayer, whose input it collapses.
    """

    def __init__(self, config: Any) -> None:
        super().__init__()
        self.n = config.mhc_num_residual_streams
        self.norm_eps = config.layernorm_epsilon
        self.eps = config.mhc_epsilon
        self.sinkhorn_iterations = config.mhc_sinkhorn_iterations
        self.fused = uses_fused_kernels(config)
        num_mixes = self.n * self.n + 2 * self.n
        self.mapping_proj = weight(self.n * config.hidden_size, num_mixes, nn.init.xavier_uniform_)
        # The coefficients stay in FP32, so Muon would hold the one FP32 matrix among BF16
        # ones, and Megatron's compact optimizer layout reduces the gradients of all Muon
        # tensors in one collective of a single precision. Like the MoE router's weight, this
        # one is left to the scalar optimizer.
        self.mapping_proj.weight.use_muon = False
        init_alpha = config.mhc_init_gating_factor
        self.alpha_pre = nn.Parameter(torch.full((1,), init_alpha))
        self.alpha_post = nn.Parameter(torch.full((1,), init_alpha))
        self.alpha_res = nn.Parameter(torch.full((1,), init_alpha))
        self.bias = nn.Parameter(torch.zeros(num_mixes))

    def forward(
        self,
        streams: Tensor,
        pre_mix: Tensor | None,
        branch: Callable[[Tensor], Tensor],
        recompute: Any = None,
    ) -> tuple[Tensor, Tensor]:
        """Run ``branch`` on the collapsed streams and mix its output back.

        Args:
            streams: ``[..., streams * hidden]`` residual streams.
            pre_mix: ``[..., streams]`` collapse weights left by the previous sublayer, or None
                for the first sublayer.
            branch: The sublayer, mapping ``[..., hidden]`` to ``[..., hidden]``.
            recompute: This sublayer's share of a selective ``mhc`` recompute block (Megatron
                Core's ``ResidualStreamRecomputeContext``), or None. With it, the collapsed
                input and the mixed streams are released once the block's forward pass ends
                and are recomputed in backward; the streams that end a block are kept.

        Returns:
            The updated streams and the collapse weights for the next sublayer.
        """
        if pre_mix is None:
            pre_mix = ops.initial_pre_mix(streams, self.n)
        weight = self.mapping_proj()
        if (
            self.fused
            and recompute is None
            and kernels.single_pass_supported(streams, weight, self.n)
        ):
            collapsed, next_pre, post, comb, stash = kernels.single_pass_collapse(
                streams,
                pre_mix,
                weight,
                self.bias,
                self.alpha_pre,
                self.alpha_post,
                self.alpha_res,
                self.n,
                self.norm_eps,
                self.eps,
                self.sinkhorn_iterations,
            )
            mixed = kernels.single_pass_mix(branch(collapsed), streams, post, comb, self.n, stash)
            return mixed, next_pre
        impl = kernels if self.fused else ops
        next_pre, post, comb = impl.hyper_connection_mixes(
            streams,
            weight,
            self.bias,
            self.alpha_pre,
            self.alpha_post,
            self.alpha_res,
            self.n,
            self.norm_eps,
            self.eps,
            self.sinkhorn_iterations,
        )
        aggregate = partial(impl.aggregate_streams, num_streams=self.n)
        mix = partial(impl.mix_streams, num_streams=self.n)
        if recompute is None:
            return mix(branch(aggregate(streams, pre_mix)), streams, post, comb), next_pre
        output = branch(recompute.checkpoint(aggregate, streams, pre_mix))
        if recompute.is_block_end:
            # These streams stay: backward starts the block's recomputation from them.
            return mix(output, streams, post, comb), next_pre
        return recompute.checkpoint(mix, output, streams, post, comb), next_pre
