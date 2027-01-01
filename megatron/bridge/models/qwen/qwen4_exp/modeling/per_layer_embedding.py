# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Adapted from https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/98c436ee3a9a484643e40cc6814dcd1e531073ef/src/megatron/bridge/models/qwen/modeling_qwen4_exp/per_layer_embedding.py
# Source license: Apache-2.0.

"""Per-Layer (hashed n-gram) Embedding of Qwen4-Exp / Qwen3.8-Flash-Next.

A PLE module sits at the start of a decoder layer and adds a token-local lexical signal to every
hyper-connection residual stream:

    e      = concat_h  E_h[ hash_h(n-gram ending at t) ]          # [.., ple_embed_dim]
    key    = GroupRMSNorm(W_k e)        (one key per residual stream)
    value  = W_v e                       (shared across streams)
    gate_j = signed_sqrt( <key_j, GroupRMSNorm(x)_j> / sqrt(C) )
    g      = sigmoid(gate_j) * value                                # [.., n, C]
    out    = g + silu( DilatedDepthwiseCausalConv1d( GroupRMSNorm(g) ) )

The hashed n-gram table is the bulk of the parameters (51B for Qwen3.8-Flash-Next) and is stored
vocab-parallel across the tensor-parallel group with :class:`VocabParallelEmbedding`, or
row-sharded across EP when the n-gram table is frozen.

The n-gram ids depend on the raw token ids, which decoder layers do not receive. ``Qwen4ExpHybridModel``
therefore calls :meth:`PerLayerEmbedding.prepare` with the token ids (and packed-sequence
boundaries) before running the decoder; the module keeps them until the next ``prepare``.
"""

import math
from typing import List, Optional, Tuple

import torch
import torch.distributed
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

try:
    import torch.distributed.nn.functional as dist_nn_functional
except ImportError:  # pragma: no cover - torch built without distributed support
    dist_nn_functional = None

from megatron.bridge.models.qwen.qwen4_exp.modeling.cp_utils import (
    CPZigzagMeta,
    cp_causal_dilated_conv,
    gather_unzigzag_nograd,
    get_cp_zigzag_meta_from_cu,
)
from megatron.bridge.models.qwen.qwen4_exp.modeling.ep_ngram_embedding import FrozenEPNgramEmbedding
from megatron.bridge.models.qwen.qwen4_exp.modeling.gated_residual import (
    gated_residual_group_rmsnorm,
)
from megatron.core.packed_seq_params import PackedSeqParams, resolve_cp_group, resolve_tp_cp_group
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.layers import VocabParallelEmbedding
from megatron.core.transformer.module import MegatronModule
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.utils import ensure_params_ready, get_pg_rank, get_pg_size

_MASK64 = (1 << 64) - 1
_SPLITMIX_GAMMA = 0x9E3779B97F4A7C15
_SPLITMIX_M1 = 0xBF58476D1CE4E5B9
_SPLITMIX_M2 = 0x94D049BB133111EB
_PLE_LAYER_PRIME = 10007


def _splitmix64(value: int) -> int:
    value = (value + _SPLITMIX_GAMMA) & _MASK64
    value = ((value ^ (value >> 30)) * _SPLITMIX_M1) & _MASK64
    value = ((value ^ (value >> 27)) * _SPLITMIX_M2) & _MASK64
    return (value ^ (value >> 31)) & _MASK64


def build_ngram_layer_multipliers(
    unigram_vocab_size: int, ngram_size: int, ple_layer_index: int, seed: int
) -> List[int]:
    """Deterministic odd hash multipliers for one PLE module (matches the HF reference)."""
    max_long = (1 << 63) - 1
    multiplier_max = max_long // max(unigram_vocab_size, 1)
    half_bound = max(1, multiplier_max // 2)
    base_seed = seed + _PLE_LAYER_PRIME * ple_layer_index
    return [
        2 * (_splitmix64((base_seed + _SPLITMIX_GAMMA * (index + 1)) & _MASK64) % half_bound) + 1
        for index in range(ngram_size)
    ]


def _is_prime(value: int) -> bool:
    if value < 2:
        return False
    for prime in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if value % prime == 0:
            return value == prime
    # Deterministic Miller-Rabin for 64-bit integers.
    exponent, shifts = value - 1, 0
    while exponent % 2 == 0:
        exponent //= 2
        shifts += 1
    for base in (2, 325, 9375, 28178, 450775, 9780504, 1795265022):
        if base % value == 0:
            continue
        witness = pow(base, exponent, value)
        if witness in (1, value - 1):
            continue
        for _ in range(shifts - 1):
            witness = pow(witness, 2, value)
            if witness == value - 1:
                break
        else:
            return False
    return True


def find_nth_prime_after(start: int, count: int) -> int:
    """Return the ``count``-th prime strictly greater than ``start``."""
    prime = start
    for _ in range(count):
        prime += 1
        while not _is_prime(prime):
            prime += 1
    return prime


def build_ngram_vocab_layout(
    ngram_vocab_size_base: int, ngram_heads: int, ple_layer_index: int
) -> Tuple[List[int], List[int], int]:
    """Per-head prime vocabulary sizes, row offsets and the total row count of one PLE table."""
    sizes, offsets, total = [], [], 0
    for head_idx in range(ngram_heads):
        global_head_idx = ple_layer_index * ngram_heads + head_idx
        size = find_nth_prime_after(ngram_vocab_size_base - 1, global_head_idx + 1)
        sizes.append(size)
        offsets.append(total)
        total += size
    return sizes, offsets, total


def ngram_segment_positions(
    token_ids: Tensor, eos_token_id: int, cu_seqlens: Optional[Tensor] = None
) -> Tensor:
    """Position of every token inside its n-gram segment.

    A segment starts after an ``eos_token_id`` token and at every packed-sequence boundary
    (``cu_seqlens``, THD layout with ``token_ids`` of shape ``[1, T]``).

    Args:
        token_ids: [b, s] token ids.
        eos_token_id: Reset token id.
        cu_seqlens: Optional cumulative sequence lengths of packed sequences.

    Returns:
        [b, s] int64 positions within the segment (0 for the first token of a segment).
    """
    batch_size, seq_len = token_ids.shape
    positions = torch.arange(seq_len, device=token_ids.device, dtype=torch.long)
    eos_positions = torch.where(token_ids == eos_token_id, positions, -1)
    previous_eos_inclusive = torch.cummax(eos_positions, dim=1).values
    previous_eos = torch.cat(
        [eos_positions.new_full((batch_size, 1), -1), previous_eos_inclusive[:, :-1]], dim=1
    )
    segment_start = previous_eos + 1
    if cu_seqlens is not None:
        assert batch_size == 1, "packed sequences (THD) require a single flattened batch row"
        starts = cu_seqlens.to(device=token_ids.device, dtype=torch.long)[:-1]
        doc_index = torch.searchsorted(starts, positions, right=True) - 1
        doc_start = starts[doc_index.clamp_min(0)].unsqueeze(0)
        segment_start = torch.maximum(segment_start, doc_start)
    return positions.unsqueeze(0) - segment_start


def shift_tokens_in_segment(
    token_ids: Tensor, position_in_segment: Tensor, shift: int, eos_token_id: int
) -> Tensor:
    """Token ``shift`` steps back, or ``eos_token_id`` when that crosses a segment start."""
    if shift == 0:
        return token_ids
    seq_len = token_ids.shape[1]
    positions = torch.arange(seq_len, device=token_ids.device, dtype=torch.long)
    source = (positions - shift).clamp_min(0)
    shifted = token_ids.gather(1, source.unsqueeze(0).expand_as(token_ids))
    valid = position_in_segment >= shift
    return torch.where(valid, shifted, token_ids.new_full((), eos_token_id))


class NGramEmbedding(MegatronModule):
    """Hashed n-gram embedding table of one PLE module (``ple.ple_embedding`` in HF).

    Every n-gram order (bigrams, trigrams, ...) owns ``heads_per_ngram`` independently hashed
    heads; each head indexes its own prime-sized slice of a single vocab-parallel table whose rows
    are ``embedding_dim // ngram_heads`` wide. The concatenation of all heads is the embedding.
    """

    def __init__(
        self,
        config: TransformerConfig,
        embedding_dim: int,
        ple_layer_index: int,
        *,
        pg_collection: ProcessGroupCollection,
    ):
        super().__init__(config)
        self.config = config
        self.ngram_size = config.ple_ngram_size
        self.heads_per_ngram = config.ple_heads_per_ngram
        self.ngram_heads = (self.ngram_size - 1) * self.heads_per_ngram
        self.ple_layer_index = ple_layer_index
        self.eos_token_id = config.ple_eos_token_id
        assert embedding_dim % self.ngram_heads == 0
        self.head_dim = embedding_dim // self.ngram_heads

        sizes, offsets, total = build_ngram_vocab_layout(
            config.ple_ngram_vocab_size_base, self.ngram_heads, ple_layer_index
        )
        self.head_vocab_sizes, self.head_offsets, self.total_vocab_size = sizes, offsets, total
        divisor = config.ple_ngram_vocab_divisible_by
        self.padded_vocab_size = math.ceil(total / divisor) * divisor

        assert config.ple_unigram_vocab_size is not None, (
            "ple_unigram_vocab_size (the token vocabulary size the hash multipliers were derived "
            "from) must be set when PLE layers are enabled"
        )
        multipliers = build_ngram_layer_multipliers(
            config.ple_unigram_vocab_size, self.ngram_size, ple_layer_index, config.ple_seed
        )
        device = torch.cuda.current_device() if torch.cuda.is_available() else "cpu"
        # Derived deterministically from the config; kept as persistent buffers so checkpoints
        # (Megatron and HF, which stores them too) carry them and can be cross-checked on load.
        self.register_buffer(
            "layer_multipliers", torch.tensor(multipliers, dtype=torch.long, device=device)
        )
        self.register_buffer(
            "ngram_heads_vocab_sizes", torch.tensor(sizes, dtype=torch.long, device=device)
        )
        self.register_buffer(
            "ngram_heads_offsets", torch.tensor(offsets, dtype=torch.long, device=device)
        )

        self.tp_group = pg_collection.tp
        self.ep_sharded = config.ple_embedding_sharding == "ep"
        if self.ep_sharded:
            if not config.ple_freeze_ngram_embeddings:
                raise ValueError("EP-sharded PLE requires frozen n-gram embeddings.")
            self.ngram_embedding = FrozenEPNgramEmbedding(
                config,
                self.padded_vocab_size,
                self.head_dim,
                init_method=config.init_method,
                ep_group=pg_collection.ep,
                expt_dp_group=pg_collection.expt_dp,
            )
        else:
            self.ngram_embedding = VocabParallelEmbedding(
                self.padded_vocab_size,
                self.head_dim,
                init_method=config.init_method,
                reduce_scatter_embeddings=config.sequence_parallel,
                config=config,
                tp_group=self.tp_group,
            )
            if config.ple_freeze_ngram_embeddings:
                self.ngram_embedding.weight.requires_grad_(False)

    def estimate_flops(
        self,
        *,
        total_real_tokens_in_batch: float,
        seqlen_squared_sum_in_batch: float,
        include_backward: bool = False,
    ) -> float:
        """Integer hashing and table lookups have no projection FLOPs."""
        return 0.0

    def compute_ngram_ids(self, token_ids: Tensor, cu_seqlens: Optional[Tensor] = None) -> Tensor:
        """Hashed table rows for every token and head.

        Args:
            token_ids: [b, s] token ids.
            cu_seqlens: Optional packed-sequence boundaries (THD).

        Returns:
            [b, s, ngram_heads] int64 row ids into the (global) n-gram table.
        """
        token_ids = token_ids.long()
        position_in_segment = ngram_segment_positions(token_ids, self.eos_token_id, cu_seqlens)
        shifted = [
            shift_tokens_in_segment(token_ids, position_in_segment, shift, self.eos_token_id)
            for shift in range(self.ngram_size)
        ]
        blocks = []
        for ngram in range(2, self.ngram_size + 1):
            start_idx = (ngram - 2) * self.heads_per_ngram
            end_idx = start_idx + self.heads_per_ngram
            mixed_ids = shifted[0] * self.layer_multipliers[0]
            for position in range(1, ngram):
                mixed_ids = torch.bitwise_xor(
                    mixed_ids, shifted[position] * self.layer_multipliers[position]
                )
            head_vocab_sizes = self.ngram_heads_vocab_sizes[start_idx:end_idx]
            head_offsets = self.ngram_heads_offsets[start_idx:end_idx]
            ngram_ids = torch.remainder(mixed_ids.unsqueeze(-1), head_vocab_sizes.view(1, 1, -1))
            blocks.append(ngram_ids + head_offsets.view(1, 1, -1))
        return torch.cat(blocks, dim=-1)

    def forward(self, ngram_ids: Tensor) -> Tensor:
        """Look up ``[b, s, heads]`` ids -> ``[s_local, b, embedding_dim]`` (sequence-first).

        With sequence parallelism the output covers this rank's ``s // tp`` tokens.
        TP tables reduce-scatter embeddings; EP tables route only this SP rank's requests.
        """
        if self.ep_sharded:
            # Hash on the complete sequence before selecting this SP shard: shard-local
            # hashing would lose the preceding tokens at every TP boundary.
            if self.config.sequence_parallel:
                tp_size = get_pg_size(self.tp_group)
                if ngram_ids.shape[1] % tp_size:
                    raise ValueError("PLE sequence length must be divisible by tensor parallelism.")
                local_tokens = ngram_ids.shape[1] // tp_size
                ngram_ids = ngram_ids.narrow(
                    1, get_pg_rank(self.tp_group) * local_tokens, local_tokens
                )
            emb = self.ngram_embedding(ngram_ids)
            return emb.transpose(0, 1).flatten(-2).contiguous()
        emb = self.ngram_embedding(ngram_ids)  # [s(/tp), b, heads, d] if SP else [b, s, heads, d]
        if not self.ngram_embedding.reduce_scatter_embeddings:
            emb = emb.transpose(0, 1)
        return emb.flatten(-2).contiguous()


class PerLayerEmbedding(MegatronModule):
    """Qwen4-Exp PLE layer: gate hashed n-gram values into every residual stream.

    Built from a ``per_layer_embedding`` layer-spec slot; ``layer_number`` (one-indexed) selects the
    PLE index through ``config.ple_layer_ids``.
    """

    def __init__(
        self, config: TransformerConfig, layer_number: int, *, pg_collection: ProcessGroupCollection
    ):
        super().__init__(config)
        self.config = config
        self.layer_number = layer_number
        assert (
            layer_number in config.ple_layer_ids
        ), f"layer {layer_number} is not a PLE layer ({config.ple_layer_ids})"
        self.ple_layer_index = list(config.ple_layer_ids).index(layer_number)
        self.n = config.mhc_num_residual_streams
        self.hidden_size = config.hidden_size
        self.norm_eps = config.layernorm_epsilon
        self.embed_dim = config.ple_embed_dim or config.hidden_size
        hc_hidden_size = self.n * self.hidden_size
        dtype = config.params_dtype

        self.ple_embedding = NGramEmbedding(
            config, self.embed_dim, self.ple_layer_index, pg_collection=pg_collection
        )
        self.key_proj = nn.Linear(self.embed_dim, hc_hidden_size, bias=False, dtype=dtype)
        self.value_proj = nn.Linear(self.embed_dim, self.hidden_size, bias=False, dtype=dtype)
        for name in ("norm_key", "norm_query", "norm_conv"):
            norm = nn.Module()
            norm.weight = nn.Parameter(torch.zeros(hc_hidden_size, dtype=dtype))
            setattr(self, name, norm)
        self.conv_kernel_size = config.ple_conv_kernel_size
        self.conv_dilation = config.ple_ngram_size
        self.halo = (self.conv_kernel_size - 1) * self.conv_dilation
        # Depthwise conv weight in the nn.Conv1d layout [channels, 1, kernel].
        self.conv1d = nn.Module()
        self.conv1d.weight = nn.Parameter(
            torch.zeros(hc_hidden_size, 1, self.conv_kernel_size, dtype=dtype)
        )

        if config.perform_initialization:
            nn.init.normal_(self.key_proj.weight, mean=0.0, std=config.init_method_std)
            nn.init.normal_(self.value_proj.weight, mean=0.0, std=config.init_method_std)

        # Replicated parameters need their gradients all-reduced across TP under SP.
        if config.sequence_parallel:
            for name, param in self.named_parameters():
                if not name.startswith("ple_embedding.ngram_embedding."):
                    setattr(param, "sequence_parallel", True)

        self.tp_group = pg_collection.tp
        self.cp_group = pg_collection.cp
        self._tp_cp_group = getattr(pg_collection, "tp_cp", None)
        self._active_cp_group: Optional[torch.distributed.ProcessGroup] = self.cp_group
        self._active_tp_cp_group: Optional[torch.distributed.ProcessGroup] = self._tp_cp_group
        self._cp_packed_seq_params: Optional[PackedSeqParams] = None
        self._ngram_ids: Optional[Tensor] = None
        self._position_in_segment: Optional[Tensor] = None
        self._position_in_sequence: Optional[Tensor] = None
        self._cp_prepared = False
        self._cp_token_ids: Optional[Tensor] = None
        self._cp_cu_seqlens: Optional[Tensor] = None
        self._cp_ple_meta: Optional[CPZigzagMeta] = None

    def estimate_flops(
        self,
        *,
        total_real_tokens_in_batch: float,
        seqlen_squared_sum_in_batch: float,
        include_backward: bool = False,
    ) -> float:
        """Count key/value projections, the gate dot product and depthwise convolution.

        Frozen embeddings need no input-gradient matmul for the two projections;
        their weight gradients and the rest of the PLE backward still run.
        Hashing, lookups, normalization and pointwise activation are excluded.
        """
        width = self.n * self.hidden_size
        projections = self.embed_dim * (width + self.hidden_size)
        other = width * (self.conv_kernel_size + 1)
        projection_factor = 1
        if include_backward:
            projection_factor += 1 + int(not self.config.ple_freeze_ngram_embeddings)
        return (
            2
            * total_real_tokens_in_batch
            * (projection_factor * projections + (3 if include_backward else 1) * other)
        )

    # ------------------------------------------------------------------ inputs
    def prepare(
        self,
        token_ids: Tensor,
        cu_seqlens: Optional[Tensor] = None,
        packed_seq_params: Optional[PackedSeqParams] = None,
    ) -> None:
        """Stash the n-gram ids and positions for the next forward pass.

        Args:
            token_ids: [b, s_local] raw token ids (CP-sharded when CP > 1, not SP-sharded).
            cu_seqlens: Packed-sequence boundaries for THD inputs (``[1, T]`` token ids).
            packed_seq_params: Optional packed-sequence metadata for dynamic CP group resolution.
        """
        cp_group = resolve_cp_group(self.cp_group, packed_seq_params)
        tp_cp_group = resolve_tp_cp_group(
            self._tp_cp_group,
            packed_seq_params,
            sequence_parallel=bool(self.config.sequence_parallel),
            tp_group=self.tp_group,
        )
        self._active_cp_group = cp_group
        self._active_tp_cp_group = tp_cp_group
        self._cp_packed_seq_params = packed_seq_params
        if get_pg_size(cp_group) > 1:
            self._cp_token_ids = token_ids
            self._cp_cu_seqlens = cu_seqlens
            self._cp_prepared = False
            self._ngram_ids = None
            self._position_in_sequence = None
            self._cp_ple_meta = None
            return
        self._cp_prepared = False
        self._cp_token_ids = None
        self._cp_cu_seqlens = None
        self._cp_ple_meta = None
        with torch.no_grad():
            self._ngram_ids = self.ple_embedding.compute_ngram_ids(token_ids, cu_seqlens)
            # Conv taps must not read across packed-sequence boundaries.
            batch_size, seq_len = token_ids.shape
            positions = torch.arange(seq_len, device=token_ids.device, dtype=torch.long)
            if cu_seqlens is not None:
                starts = cu_seqlens.to(device=token_ids.device, dtype=torch.long)[:-1]
                doc_index = torch.searchsorted(starts, positions, right=True) - 1
                positions = positions - starts[doc_index.clamp_min(0)]
            self._position_in_sequence = positions.unsqueeze(0).expand(batch_size, -1).contiguous()

    @torch.no_grad()
    def _prepare_cp_deferred(self) -> None:
        tok_local = self._cp_token_ids
        if tok_local is None:
            raise RuntimeError("PerLayerEmbedding.prepare() must be called before forward().")
        cp_group = self._active_cp_group if self._active_cp_group is not None else self.cp_group
        batch_size, s_local = tok_local.shape
        cu_seqlens = self._cp_cu_seqlens
        meta = get_cp_zigzag_meta_from_cu(
            s_local,
            batch_size,
            cu_seqlens,
            cp_group,
            tok_local.device,
            cache_owner=self._cp_packed_seq_params,
        )
        tok_sb = tok_local.transpose(0, 1).contiguous()
        full_tok = (
            gather_unzigzag_nograd(tok_sb, cp_group, meta.idx_unzigzag).transpose(0, 1).contiguous()
        )
        full_ngram_ids = self.ple_embedding.compute_ngram_ids(full_tok, cu_seqlens)
        self._ngram_ids = full_ngram_ids.index_select(1, meta.local_to_global).contiguous()
        self._position_in_sequence = meta.pos_local.to(torch.long).contiguous()
        self._cp_ple_meta = meta
        self._cp_prepared = True

    def _local_positions(self, seq_len_local: int) -> Tensor:
        """[s_local, b] positions (within their document) of this rank's tokens."""
        if self._position_in_sequence is None:
            raise RuntimeError("Call PLE.prepare() before running the decoder layer.")
        positions = self._position_in_sequence.transpose(0, 1)  # [s, b]
        if self.config.sequence_parallel and self.tp_group.size() > 1:
            rank = self.tp_group.rank()
            positions = positions[rank * seq_len_local : (rank + 1) * seq_len_local]
        assert positions.shape[0] == seq_len_local, (
            f"PLE positions cover {positions.shape[0]} tokens but the layer input has "
            f"{seq_len_local}; was `prepare` called for this batch?"
        )
        return positions

    # ------------------------------------------------------------------ conv
    def _causal_dilated_conv(self, x: Tensor, positions: Tensor) -> Tensor:
        """Depthwise causal conv with dilation over the sequence dim of ``x`` [s_local, b, D].

        Taps that reach before the token's document start read zeros. Under sequence
        parallelism the ``halo`` rows preceding this rank's chunk are fetched from the previous
        tensor-parallel rank.
        """
        s_local = x.shape[0]
        if self.halo > 0 and self.config.sequence_parallel and self.tp_group.size() > 1:
            assert (
                s_local >= self.halo
            ), f"sequence-parallel chunk ({s_local} tokens) shorter than the PLE conv receptive field ({self.halo})"
            # Differentiable all-gather of every rank's trailing `halo` rows; rank r consumes
            # rank r-1's. Rank 0 has no predecessor but must keep the gathered tensors in its
            # autograd graph (multiplied by zero): the all-gather backward is a collective, so
            # every rank has to reach it or the tensor-parallel group deadlocks in backward.
            if dist_nn_functional is None:
                raise RuntimeError(
                    "PLE sequence parallelism requires differentiable distributed collectives."
                )
            tails = dist_nn_functional.all_gather(x[-self.halo :].contiguous(), group=self.tp_group)
            rank = self.tp_group.rank()
            prev = tails[rank - 1] if rank > 0 else tails[-1] * 0.0
            x_ext = torch.cat([prev, x], dim=0)
        else:
            x_ext = F.pad(x, (0, 0, 0, 0, self.halo, 0))
        weight = self.conv1d.weight.squeeze(1).to(x.dtype)  # [D, K]
        kernel_size, dilation = self.conv_kernel_size, self.conv_dilation
        out = torch.zeros_like(x, dtype=torch.float32)
        for tap in range(kernel_size):
            offset = (kernel_size - 1 - tap) * dilation  # tap k reads x[t - offset]
            src = x_ext[self.halo - offset : self.halo - offset + s_local]
            valid = (positions >= offset).unsqueeze(-1)
            out = out + torch.where(valid, src.float(), 0.0) * weight[:, tap].float()
        return out.to(x.dtype)

    # ------------------------------------------------------------------ forward
    def forward(self, hidden_states: Tensor) -> Tensor:
        """[s_input, b, n*C] streams -> [s_input, b, n*C] PLE update (to be added by the layer)."""
        cp_group = self._active_cp_group if self._active_cp_group is not None else self.cp_group
        cp_size = get_pg_size(cp_group)
        if cp_size > 1 and not self._cp_prepared:
            self._prepare_cp_deferred()
        if self._ngram_ids is None:
            raise RuntimeError("PerLayerEmbedding.prepare() must be called before forward().")
        s_input, batch_size, hc_hidden_size = hidden_states.shape
        n, C = self.n, self.hidden_size
        dtype = hidden_states.dtype

        embeddings = self.ple_embedding(self._ngram_ids).to(dtype)  # [s_input, b, embed_dim]
        assert (
            embeddings.shape[0] == s_input
        ), f"PLE embeddings cover {embeddings.shape[0]} tokens but the layer input has {s_input}"
        ensure_params_ready((self.norm_key.weight, self.norm_query.weight, self.norm_conv.weight))
        key = gated_residual_group_rmsnorm(
            self.key_proj(embeddings), self.norm_key.weight, n, self.norm_eps
        )
        value = self.value_proj(embeddings)  # [s, b, C]
        query = gated_residual_group_rmsnorm(
            hidden_states, self.norm_query.weight, n, self.norm_eps
        )

        gate = (key.view(s_input, batch_size, n, C) * query.view(s_input, batch_size, n, C)).sum(
            dim=-1, keepdim=True
        ) / math.sqrt(C)
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        gated_value = (torch.sigmoid(gate) * value.unsqueeze(-2)).to(dtype)  # [s, b, n, C]
        gated_value = gated_value.view(s_input, batch_size, hc_hidden_size)
        gated_value_normed = gated_residual_group_rmsnorm(
            gated_value, self.norm_conv.weight, n, self.norm_eps
        )
        if cp_size > 1:
            conv_out = cp_causal_dilated_conv(
                self,
                gated_value_normed,
                cp_group=cp_group,
                tp_cp_group=self._active_tp_cp_group,
                packed_seq_params=self._cp_packed_seq_params,
            )
        else:
            ensure_params_ready((self.conv1d.weight,))
            positions = self._local_positions(s_input)
            conv_out = self._causal_dilated_conv(gated_value_normed, positions)
        return gated_value + F.silu(conv_out)
