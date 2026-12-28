# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

import math
from dataclasses import dataclass
from typing import Optional, Tuple, Union

import torch
import torch.nn.functional as F

from megatron.core.fp8_utils import get_fp8_disabled_context
from megatron.core.inference.contexts.dynamic_context import DynamicInferenceContext
from megatron.core.models.common.embeddings import (
    RotaryEmbedding,
    YarnRotaryEmbedding,
    apply_rotary_pos_emb,
)
from megatron.core.packed_seq_params import PackedSeqParams, resolve_cp_group
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.inference_layers import (
    _flashinfer_rms_norm,
    _flashinfer_rms_norm_eligible,
)
from megatron.core.tensor_parallel.mappings import gather_from_sequence_parallel_region
from megatron.core.transformer.attention import SelfAttention
from megatron.core.transformer.custom_layers.batch_invariant_kernels import (
    is_batch_invariant_mode_enabled,
)
from megatron.core.transformer.enums import AttnMaskType
from megatron.core.transformer.experimental_attention_variant.dsa import (
    DSAIndexerLossAutoScaler,
    DSAIndexerLossLoggingHelper,
)
from megatron.core.transformer.experimental_attention_variant.dsa_layout import (
    build_packed_allgather_cp_query_positions_and_key_reorder,
    build_zigzag_allgather_cp_key_reorder,
    ensure_sbhd,
    get_packed_qk_cu_seqlens,
    normalize_cp_comm_type,
)
from megatron.core.transformer.experimental_attention_variant.dsa_min_memory import (
    _apply_rope_at_positions,
    _gather_sequence_parallel_hidden_states,
    _module_weight,
    dsa_dense_indexer_loss,
    dsa_min_memory_gqa,
    dsa_min_memory_gqa_forward_only,
)
from megatron.core.transformer.module import MegatronModule
from megatron.core.transformer.spec_utils import ModuleSpec, build_module
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.transformer.utils import capped_causal_attention_fraction, causal_window_max_keys
from megatron.core.utils import get_pg_size

# pylint: disable=line-too-long,missing-class-docstring,missing-function-docstring


def _repeat_grouped_key_value(key: torch.Tensor, value: torch.Tensor, num_query_heads: int):
    """Expand grouped keys/values to per-query-head layout for reference attention math."""
    num_query_groups = key.size(2)
    assert num_query_heads % num_query_groups == 0, (
        f"num_query_heads ({num_query_heads}) must be divisible by num_query_groups "
        f"({num_query_groups})."
    )
    repeat_factor = num_query_heads // num_query_groups
    if repeat_factor == 1:
        return key, value
    key = key.repeat_interleave(repeat_factor, dim=2)
    value = value.repeat_interleave(repeat_factor, dim=2)
    return key, value


@dataclass(frozen=True)
class _DSAIndexerInputNormSpec:
    normalization: str
    weight: torch.Tensor
    bias: Optional[torch.Tensor]
    eps: float
    zero_centered_gamma: bool


def _indexer_input_norm_spec(
    linear_qkv, config: TransformerConfig
) -> Optional[_DSAIndexerInputNormSpec]:
    """Describe a norm fused into main QKV without registering another parameter copy."""
    norm_weight = getattr(linear_qkv, "layer_norm_weight", None)
    if norm_weight is None:
        return None
    norm_bias = getattr(linear_qkv, "layer_norm_bias", None)
    return _DSAIndexerInputNormSpec(
        normalization=config.normalization,
        weight=norm_weight.detach(),
        bias=None if norm_bias is None else norm_bias.detach(),
        eps=getattr(linear_qkv, "eps", config.layernorm_epsilon),
        zero_centered_gamma=config.layernorm_zero_centered_gamma,
    )


def _normalized_indexer_input(
    hidden_states: torch.Tensor, norm_spec: Optional[_DSAIndexerInputNormSpec]
) -> torch.Tensor:
    """Return the detached activation seen by the main Q projection.

    TE layer specs commonly fuse the attention input norm into ``linear_qkv``. An indexer that
    opts into the main-Q input norm must consume that normalized activation too; otherwise its
    projection weights are applied to a different distribution. With an unfused spec,
    ``hidden_states`` has already passed through the transformer's input norm.
    """
    hidden_states = hidden_states.detach()
    if norm_spec is None:
        return hidden_states

    norm_weight = norm_spec.weight
    if norm_spec.zero_centered_gamma:
        norm_weight = norm_weight + 1.0
    eps = norm_spec.eps
    normalized_shape = (hidden_states.size(-1),)
    with torch.no_grad():
        if norm_spec.normalization == "RMSNorm":
            hidden_float = hidden_states.float()
            inv_rms = torch.rsqrt(hidden_float.square().mean(dim=-1, keepdim=True) + eps)
            return (hidden_float * inv_rms * norm_weight.float()).to(hidden_states.dtype)
        if norm_spec.normalization == "LayerNorm":
            return F.layer_norm(hidden_states, normalized_shape, norm_weight, norm_spec.bias, eps)
    raise NotImplementedError(
        "DSA cannot reproduce the fused main-Q input normalization "
        f"for normalization={norm_spec.normalization!r}."
    )


def _normalized_indexer_input_for_inference(
    hidden_states: torch.Tensor, norm_spec: Optional[_DSAIndexerInputNormSpec]
) -> torch.Tensor:
    """`_normalized_indexer_input` for dynamic inference.

    A plain RMSNorm runs as one FlashInfer RMSNorm kernel instead of the reference's chain of
    elementwise ops, when it applies (the inference-optimized layers' rule); anything else, and
    batch-invariant mode, runs the reference.
    """
    if (
        norm_spec is not None
        and norm_spec.normalization == "RMSNorm"
        and not norm_spec.zero_centered_gamma
    ):
        hidden_states = hidden_states.detach()
        if _flashinfer_rms_norm_eligible(hidden_states, norm_spec.weight):
            return _flashinfer_rms_norm(hidden_states, norm_spec.weight, norm_spec.eps)
    return _normalized_indexer_input(hidden_states, norm_spec)


# Preserve internal names imported by existing simplified-DSA tests and downstream code.
_SimplifiedIndexerInputNormSpec = _DSAIndexerInputNormSpec
_simplified_indexer_norm_spec = _indexer_input_norm_spec
_simplified_indexer_input = _normalized_indexer_input


# RoPE settings the indexer needs are not fields on TransformerConfig: the CLI already declares
# --rotary-base and friends by hand, and adding fields would make ArgumentGroupFactory generate a
# second flag for each. megatron/training maps args onto the config for real runs (see
# _apply_dsa_rope_config_from_args); these defaults cover configs built without it, such as tests.
_DSA_ROPE_DEFAULTS = {
    "rope_type": "rope",
    "rotary_base": 10000.0,
    "rotary_percent": 1.0,
    "rotary_seq_len_interpolation_factor": None,
    "use_rope_scaling": False,
    "rope_scaling_factor": 8.0,
}


def _dsa_rope_setting(config: TransformerConfig, name: str):
    """Read a RoPE setting the indexer needs, falling back to the model-wide default."""
    return getattr(config, name, _DSA_ROPE_DEFAULTS[name])


def _simplified_indexer_uses_main_input_norm(config: TransformerConfig) -> bool:
    """Whether simplified DSA reproduces a norm fused into main QKV.

    The indexer always consumes the same normalized activation as the main Q projection. With an
    unfused layer spec the incoming hidden states have already been normalized and there is no
    fused norm to reproduce, so this is only True for the fused case -- the input the indexer
    sees is the same either way.
    """
    return getattr(config, "dsa_indexer_mode", "standard") == "simplified"


def _dsa_recomputes(config, module: str) -> bool:
    """Whether the shared activation-recompute policy asks for ``module`` to be recomputed."""
    if getattr(config, "recompute_granularity", None) != "selective":
        return False
    return module in (getattr(config, "recompute_modules", None) or ())


def _dsa_caches_routing(config) -> bool:
    """Whether the min-memory DSA kernels save the forward routing top-k for the backward pass.

    Saving the route is the default; list ``dsa_simple_routing`` in ``recompute_modules`` to
    recompute it in the backward pass instead, trading backward compute for roughly
    O(batch * seq_len * dsa_indexer_topk) of index storage.
    """
    if getattr(config, "dsa_fwd_use_dense_attn", False):
        # Dense indexer warmup bypasses routing altogether, so there is nothing to save.
        return False
    return not _dsa_recomputes(config, "dsa_simple_routing")


def _dsa_caches_indexer_k(config) -> bool:
    """Whether the min-memory DSA kernels save the full projected indexer K.

    Saving it is the default; list ``dsa_indexer_k`` in ``recompute_modules`` to reproject in
    the backward pass instead, trading backward compute for roughly
    O(batch * seq_len * dsa_indexer_head_dim) of storage.
    """
    if getattr(config, "dsa_fwd_use_dense_attn", False):
        # Dense indexer warmup reprojects a dense indexer K of its own.
        return False
    return not _dsa_recomputes(config, "dsa_indexer_k")


def _dsa_caches_selected_scores(config) -> bool:
    """Whether the min-memory DSA kernels save the selected indexer logits.

    Only the sparse KL objective consumes them, so the cache follows the objective first and
    the recompute policy second: it is unavailable without ``dsa_indexer_use_sparse_loss``,
    and ``dsa_selected_scores`` in ``recompute_modules`` recomputes them in the backward pass
    rather than saving roughly O(batch * seq_len * dsa_indexer_topk) of logits.
    """
    if getattr(config, "dsa_fwd_use_dense_attn", False):
        # Dense indexer warmup scores densely and selects nothing.
        return False
    if not getattr(config, "dsa_indexer_use_sparse_loss", False):
        # Sparse-forward dense-loss mode never materializes selected scores.
        return False
    return not _dsa_recomputes(config, "dsa_selected_scores")


def compute_gqa_dsa_indexer_loss(
    index_scores: Optional[torch.Tensor],
    topk_indices: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor,
    softmax_scale: float,
    loss_coeff: float,
    sparse_loss: bool,
    pg_collection: ProcessGroupCollection,
) -> torch.Tensor:
    """Compute DSA indexer KL loss for grouped-query attention."""
    sq, b, np, hn = query.size()
    sk, _, ng, _ = key.size()
    assert index_scores is not None, "index_scores must be provided."
    assert sq == index_scores.size(1), "Query sequence length must match index_scores."
    assert sk == index_scores.size(2), "Key sequence length must match index_scores."

    if np != ng:
        assert np % ng == 0, f"num_query_heads ({np}) must be divisible by num_query_groups ({ng})."
        repeat_factor = np // ng
        key = key.repeat_interleave(repeat_factor, dim=2)

    query = query.permute(1, 2, 0, 3).reshape(b * np, sq, hn)
    key = key.permute(1, 2, 3, 0).reshape(b * np, hn, sk)
    attention_scores = torch.bmm(query.float(), key.float()) * softmax_scale
    attention_scores = attention_scores.reshape(b, np, sq, sk)

    causal_mask = torch.triu(
        torch.full((sq, sk), float('-inf'), dtype=torch.float32, device=attention_scores.device),
        diagonal=1,
    )
    # Route the indexer's -1 padding into a sink column that is dropped, so
    # padded slots cannot unmask key 0 via a clamped index.
    sink_indices = torch.where(topk_indices < 0, torch.full_like(topk_indices, sk), topk_indices)
    index_mask = torch.full(
        (b, sq, sk + 1), float("-inf"), dtype=torch.float32, device=attention_scores.device
    ).scatter_(-1, sink_indices, 0)[..., :sk]

    attention_scores = attention_scores + causal_mask.view(1, 1, sq, sk)
    if sparse_loss:
        attention_scores = attention_scores + index_mask.view(b, 1, sq, sk)
        index_scores = index_scores + index_mask

    attention_scores = torch.nn.functional.softmax(attention_scores, dim=-1, dtype=torch.float32)
    index_scores = torch.nn.functional.softmax(index_scores, dim=-1, dtype=torch.float32)

    attention_scores = attention_scores.sum(dim=1)

    if pg_collection.tp.size() > 1:
        torch.distributed.all_reduce(attention_scores.contiguous(), group=pg_collection.tp)
    attention_scores = attention_scores / attention_scores.sum(dim=-1, keepdim=True)

    kl_per_element = attention_scores * (
        torch.log(attention_scores + 1e-10) - torch.log(index_scores + 1e-10)
    )
    return kl_per_element.sum(dim=-1).mean() * loss_coeff


def _dense_grouped_dsa_fn(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    topk_indices: torch.Tensor,
    softmax_scale: float,
    mask: Optional[torch.Tensor] = None,
):
    """Dense-mask reference grouped-query sparse attention."""
    sq, b, np, hn = query.size()
    skv = key.size(0)
    key, value = _repeat_grouped_key_value(key, value, np)
    hnv = value.size(3)

    query = query.permute(1, 2, 0, 3).reshape(b * np, sq, hn)
    key = key.permute(1, 2, 3, 0).reshape(b * np, hn, skv)
    attention_scores = torch.bmm(query.float(), key.float()) * softmax_scale
    attention_scores = attention_scores.reshape(b, np, sq, skv)

    sink_indices = torch.where(topk_indices < 0, torch.full_like(topk_indices, skv), topk_indices)
    index_mask = torch.full((b, sq, skv + 1), float("-inf"), device=attention_scores.device)
    index_mask = index_mask.scatter_(-1, sink_indices, 0)[..., :skv]
    if mask is None:
        mask = torch.triu(
            torch.full((sq, skv), float("-inf"), dtype=torch.float32, device=index_mask.device),
            diagonal=1,
        )
    elif mask.dtype == torch.bool:
        mask = torch.zeros(mask.shape, dtype=torch.float32, device=mask.device).masked_fill(
            mask, float("-inf")
        )
    else:
        mask = mask.to(dtype=torch.float32, device=index_mask.device)
    if mask.dim() == 2:
        mask = mask.view(1, sq, skv)
    else:
        assert mask.shape == (b, sq, skv), "mask shape must be [sq, skv] or [b, sq, skv]"
    index_mask = index_mask + mask
    attention_scores = attention_scores + index_mask.unsqueeze(1)
    attention_scores = torch.nn.functional.softmax(attention_scores, dim=-1, dtype=torch.float32)

    value = value.permute(1, 2, 0, 3).reshape(b * np, skv, hnv)
    attention_scores = attention_scores.reshape(b * np, sq, skv)
    output = torch.bmm(attention_scores.to(value.dtype), value)
    output = output.reshape(b, np, sq, hnv).permute(2, 0, 1, 3).contiguous()
    return output.reshape(sq, b, np * hnv)


def unfused_grouped_dsa_fn(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    topk_indices: torch.Tensor,
    softmax_scale: float,
    mask: Optional[torch.Tensor] = None,
):
    """Reference grouped-query sparse attention: masked dense scores over the selected keys."""
    return _dense_grouped_dsa_fn(query, key, value, topk_indices, softmax_scale, mask=mask)


@dataclass
class SimplifiedDSGQAIndexerSubmodules:
    """Submodules of the simplified DSA indexer: its Q and optional learned-K projections."""

    linear_q: Union[ModuleSpec, type] = None
    linear_k: Union[ModuleSpec, type] = None


@dataclass
class DSGQAAttentionSubmodules:
    """Submodules of a DSA-over-GQA core attention: the indexer and the dense fallback."""

    indexer: Union[ModuleSpec, type] = None
    dense_core_attention: Union[ModuleSpec, type] = None


class SimplifiedDSGQAIndexer(MegatronModule):
    """One-head dot-product router over main-attention or separately learned K vectors."""

    def __init__(
        self,
        config: TransformerConfig,
        submodules: SimplifiedDSGQAIndexerSubmodules,
        pg_collection: Optional[ProcessGroupCollection] = None,
    ) -> None:
        super().__init__(config=config)
        # The public config enforces one global KV group. Attention internally rewrites
        # num_query_groups to the TP size when G < TP so its local dense-attention modules see
        # one group per partition; the actual K passed to this indexer remains one replicated
        # local group on every TP rank.
        self.hidden_size = config.hidden_size
        self.index_n_heads = 1
        self.index_head_dim = config.dsa_indexer_head_dim
        self.index_topk = config.dsa_indexer_topk
        self.softmax_scale = self.index_head_dim**-0.5
        self.index_rotary_dim = int(
            self.index_head_dim * _dsa_rope_setting(config, "rotary_percent")
        )
        self.index_rotary_dim -= self.index_rotary_dim % 2

        if pg_collection is None:
            pg_collection = ProcessGroupCollection.use_mpu_process_groups(required_pgs=['tp', 'cp'])
        self.pg_collection = pg_collection

        self.rotary_pos_emb = None
        if self.index_rotary_dim > 0:
            if _dsa_rope_setting(config, "rope_type") == 'rope':
                self.rotary_pos_emb = RotaryEmbedding(
                    self.index_rotary_dim,
                    rotary_percent=1.0,
                    rotary_interleaved=config.rotary_interleaved,
                    seq_len_interpolation_factor=_dsa_rope_setting(
                        config, "rotary_seq_len_interpolation_factor"
                    ),
                    rotary_base=_dsa_rope_setting(config, "rotary_base"),
                    rope_scaling=_dsa_rope_setting(config, "use_rope_scaling"),
                    rope_scaling_factor=_dsa_rope_setting(config, "rope_scaling_factor"),
                    use_cpu_initialization=config.use_cpu_initialization,
                    cp_group=self.pg_collection.cp,
                )
            elif _dsa_rope_setting(config, "rope_type") == 'yarn':
                self.rotary_pos_emb = YarnRotaryEmbedding(
                    self.index_rotary_dim,
                    rotary_interleaved=config.rotary_interleaved,
                    seq_len_interpolation_factor=_dsa_rope_setting(
                        config, "rotary_seq_len_interpolation_factor"
                    ),
                    rotary_base=_dsa_rope_setting(config, "rotary_base"),
                    scaling_factor=config.rotary_scaling_factor,
                    original_max_position_embeddings=config.original_max_position_embeddings,
                    beta_fast=config.beta_fast,
                    beta_slow=config.beta_slow,
                    mscale=config.mscale,
                    mscale_all_dim=config.mscale_all_dim,
                    use_cpu_initialization=config.use_cpu_initialization,
                    cp_group=self.pg_collection.cp,
                )

        # The indexer scores every query against every key to pick top-k, so its inputs decide
        # which keys the layer attends to at all. Quantizing these two projections would put that
        # discrete choice at FP8 resolution while buying almost nothing: both are hidden_size ->
        # index_head_dim (128), negligible beside the attention projections.
        with get_fp8_disabled_context(config, is_init=True):
            self.linear_q = build_module(
                submodules.linear_q,
                self.hidden_size,
                self.index_head_dim,
                config=config,
                init_method=config.init_method,
                bias=False,
                skip_bias_add=False,
                skip_weight_param_allocation=False,
                parallel_mode="duplicated",
            )
            self.linear_k = build_module(
                submodules.linear_k,
                self.hidden_size,
                self.index_head_dim,
                config=config,
                init_method=config.init_method,
                bias=False,
                skip_bias_add=False,
                skip_weight_param_allocation=False,
                parallel_mode="duplicated",
            )
        if self.pg_collection.tp is not None and self.pg_collection.tp.size() > 1:
            for param in self.parameters():
                # Indexer inputs are gathered to the full sequence on every TP rank, so these
                # duplicated weights compute full gradients (averaged across TP, not SP-summed).
                setattr(param, "sequence_parallel", False)
                setattr(param, "average_gradients_across_tp_domain", True)

    def _apply_rope(self, q: torch.Tensor, use_rope: bool, packed_seq_params=None):
        if not use_rope or self.rotary_pos_emb is None or self.index_rotary_dim == 0:
            return q
        if packed_seq_params is not None:
            rotary_seq_len = self.rotary_pos_emb.get_rotary_seq_len(
                None, None, q, self.config, packed_seq_params
            )
        else:
            # forward_qk gathers SP shards before calling _apply_rope, so q.size(0) is already
            # the full TP sequence length rather than S // TP.
            cp_size = (
                self.pg_collection.cp.size()
                if self.pg_collection.cp is not None
                else self.config.context_parallel_size
            )
            rotary_seq_len = q.size(0) * cp_size
        if _dsa_rope_setting(self.config, "rope_type") == "rope":
            rotary_pos_emb = self.rotary_pos_emb(rotary_seq_len, packed_seq=False)
            mscale = 1.0
        else:
            rotary_pos_emb, mscale = self.rotary_pos_emb(rotary_seq_len, packed_seq=False)
        q_nope, q_pe = torch.split(
            q, [self.index_head_dim - self.index_rotary_dim, self.index_rotary_dim], dim=-1
        )
        q_pe = apply_rotary_pos_emb(
            q_pe,
            rotary_pos_emb,
            config=self.config,
            cu_seqlens=None,
            mscale=mscale,
            cp_group=self.pg_collection.cp,
        )
        return torch.cat([q_nope, q_pe], dim=-1)

    def forward_qk(
        self,
        hidden_states: torch.Tensor,
        use_rope: bool,
        packed_seq_params: Optional[PackedSeqParams] = None,
        gather_sp: Optional[bool] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Project the indexer's Q and its separately learned K from the layer input."""
        tp_size = self.pg_collection.tp.size() if self.pg_collection.tp is not None else 1
        should_gather_sp = (
            self.config.sequence_parallel and tp_size > 1 if gather_sp is None else gather_sp
        )
        if should_gather_sp:
            hidden_states = gather_from_sequence_parallel_region(
                hidden_states, group=self.pg_collection.tp
            )
        seqlen, batch_size, _ = hidden_states.shape
        # Matches the construction context above: high-precision parameters would still be
        # multiplied in FP8 inside an enclosing autocast.
        if is_batch_invariant_mode_enabled():
            # The min-memory training kernels project with the raw weights; generation must
            # use the same GEMM to reproduce their indexer Q/K bitwise.
            q = F.linear(hidden_states, _module_weight(self.linear_q))
            k = F.linear(hidden_states, _module_weight(self.linear_k))
        else:
            with get_fp8_disabled_context(self.config):
                q, _ = self.linear_q(hidden_states)
                k, _ = self.linear_k(hidden_states)
        q = q.reshape(seqlen, batch_size, 1, self.index_head_dim)
        k = k.reshape(seqlen, batch_size, 1, self.index_head_dim)
        return (
            self._apply_rope(q, use_rope=use_rope, packed_seq_params=packed_seq_params),
            self._apply_rope(k, use_rope=use_rope, packed_seq_params=packed_seq_params),
        )

    def _apply_rope_dynamic(
        self, q: torch.Tensor, inference_context, *, indexer_key: bool = False
    ) -> torch.Tensor:
        """Apply indexer RoPE using each dynamic token's absolute request position."""
        if self.rotary_pos_emb is None or self.index_rotary_dim == 0:
            return q

        n = q.size(0)
        gpu_view = inference_context.gpu_view
        # Both positions and padding can change while replaying the same padded graph.
        valid = (
            gpu_view.token_to_block_idx[:n] != inference_context.kv_block_allocator.dummy_block_idx
        )
        positions = (
            gpu_view.token_to_position_in_request[:n]
            if indexer_key
            else gpu_view.token_to_pos_ids[:n]
        ).masked_fill(~valid, 0)

        q = _apply_rope_at_positions(
            q,
            positions,
            self.index_head_dim,
            self.index_rotary_dim,
            self.rotary_pos_emb,
            self.config.rotary_interleaved,
        )
        return q.masked_fill(~valid[:, None, None, None], 0)

    def forward_qk_dynamic(
        self, hidden_states: torch.Tensor, use_rope: bool, inference_context
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Project dynamic tokens to indexer Q/K with absolute-position RoPE."""
        q, k = self.forward_qk(hidden_states, use_rope=False)
        if not use_rope:
            return q, k
        return self._apply_rope_dynamic(q, inference_context), self._apply_rope_dynamic(
            k, inference_context, indexer_key=True
        )


class _DSAZeroParamDependency(torch.autograd.Function):
    """Attach zero indexer grads without reading overlap-gathered parameter storage."""

    @staticmethod
    def forward(ctx, output: torch.Tensor, *params: torch.Tensor) -> torch.Tensor:
        """Pass the output through, recording the parameter shapes backward must produce."""
        ctx.param_metadata = tuple((param.shape, param.dtype, param.device) for param in params)
        return output

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        """Return the incoming gradient unchanged, plus a zero gradient per indexer parameter."""
        zero_grads = tuple(
            torch.zeros(shape, dtype=dtype, device=device)
            for shape, dtype, device in ctx.param_metadata
        )
        return (grad_output, *zero_grads)


def _simplified_index_scores(
    q_index: torch.Tensor, main_key: torch.Tensor, softmax_scale: float
) -> torch.Tensor:
    """Return token scores [B,Q,K] for the one-KV-group simplified router."""
    assert q_index.size(2) == 1 and main_key.size(2) == 1
    return (
        torch.einsum("qbd,kbd->bqk", q_index[:, :, 0, :].float(), main_key[:, :, 0, :].float())
        * softmax_scale
    )


def _simplified_qk_topk_naive(
    q_index: torch.Tensor,
    main_key: torch.Tensor,
    topk: int,
    softmax_scale: float,
    mask: Optional[torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor]:
    scores = _simplified_index_scores(q_index, main_key, softmax_scale)
    if mask is not None:
        scores = scores + mask
    return scores, scores.topk(min(topk, scores.size(-1)), dim=-1).indices


def dsa_inference_attention(backend: str):
    """The ``dynamic_sparse_attention`` of DSA inference backend ``backend``
    (``InferenceConfig.dsa_backend``): Megatron's Triton/Gluon kernels (``dsa_gqa_inference``,
    "triton") or FlashInfer's DSA kernels (``dsa_gqa_flashinfer``, "flashinfer")."""
    if backend == "triton":
        from .dsa_gqa_inference import dynamic_sparse_attention
    elif backend == "flashinfer":
        from .dsa_gqa_flashinfer import dynamic_sparse_attention
    else:
        raise ValueError(f"Unknown DSA inference backend {backend!r}.")
    return dynamic_sparse_attention


class DSGQACoreAttention(MegatronModule):
    """Token-level DSA core attention for grouped-query attention."""

    def estimate_flops(
        self,
        *,
        total_real_tokens_in_batch: float,
        seqlen_squared_sum_in_batch: float,
        include_backward: bool = False,
        forward_grad_enabled: bool | None = None,
    ) -> float:
        """Count attention, indexer and auxiliary-loss matmuls, excluding kernel recomputation."""
        config = self.config
        reference = config.dsa_kernel_backend == "reference"
        warmup = not reference and config.dsa_fwd_use_dense_attn
        # Reference BMMs compute the full square before masking. The min-memory
        # kernels route over the causal triangle and attend only to selected keys.
        pairs = seqlen_squared_sum_in_batch if reference else seqlen_squared_sum_in_batch / 2
        support = 1.0
        if not reference:
            support = capped_causal_attention_fraction(
                total_real_tokens_in_batch,
                seqlen_squared_sum_in_batch,
                (
                    causal_window_max_keys(config, self.layer_number)
                    if warmup
                    else self.indexer.index_topk
                ),
            )
        head_width = config.num_attention_heads * config.kv_channels
        attention = 4 * pairs * head_width * support
        flops = (3 if include_backward else 1) * attention
        # A frozen MTP backbone stays in training mode but skips the indexer loss.
        train_indexer = (
            self.training
            and (include_backward or forward_grad_enabled is not False)
            and (config.dsa_indexer_loss_coeff or 0) > 0
        )
        if warmup and not train_indexer:
            return flops

        width = self.indexer.index_head_dim
        projections = 4 * total_real_tokens_in_batch * config.hidden_size * width
        if not warmup:
            flops += projections + 2 * pairs * width  # Top-k routing.
        if train_indexer:
            loss_pairs = pairs * support
            if not reference and not config.dsa_indexer_use_sparse_loss:
                # Dense KL projects its own indexer Q/K and scores the full square before masking.
                loss_pairs = seqlen_squared_sum_in_batch
                flops += projections + 2 * loss_pairs * width
            flops += 2 * loss_pairs * head_width  # Detached teacher's QK scores.
            if include_backward:
                # Detached indexer input needs weight gradients only; scores need dQ and dK.
                flops += projections + 4 * loss_pairs * width
        return flops

    def __init__(
        self,
        config: TransformerConfig,
        submodules: DSGQAAttentionSubmodules,
        layer_number: int,
        attn_mask_type: AttnMaskType,
        attention_type: str,
        attention_dropout: Optional[float] = None,
        softmax_scale: Optional[float] = None,
        k_channels: Optional[int] = None,
        v_channels: Optional[int] = None,
        cp_comm_type: str = "p2p",
        pg_collection: ProcessGroupCollection = None,
    ):
        super().__init__(config=config)
        # Asserted here, not in transformer_config: the config cannot tell which attention class
        # a spec will build.
        assert config.experimental_attention_variant == "dsa", (
            "DSGQACoreAttention is wired in by the DSA layer specs; got "
            f"experimental_attention_variant={config.experimental_attention_variant!r}."
        )
        assert config.dsa_indexer_mode == 'simplified', (
            "DSGQACoreAttention implements only the simplified indexer; got "
            f"dsa_indexer_mode={config.dsa_indexer_mode!r}. The standard DeepSeek indexer "
            "remains available for DSA over MLA."
        )
        self.layer_number = layer_number
        self.cp_comm_type = normalize_cp_comm_type(cp_comm_type)
        self.indexer = build_module(submodules.indexer, config=config, pg_collection=pg_collection)
        self.dense_core_attention = None
        if (
            getattr(config, "dsa_fwd_use_dense_attn", False)
            and submodules.dense_core_attention is not None
        ):
            self.dense_core_attention = build_module(
                submodules.dense_core_attention,
                config=config,
                layer_number=layer_number,
                attn_mask_type=attn_mask_type,
                attention_type=attention_type,
                softmax_scale=softmax_scale,
                cp_comm_type=cp_comm_type,
                pg_collection=pg_collection,
            )
        if softmax_scale is None:
            softmax_scale = 1.0 / math.sqrt(
                k_channels if k_channels is not None else config.kv_channels
            )
        self.softmax_scale = softmax_scale

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attention_mask: torch.Tensor,
        hidden_states: torch.Tensor,
        use_indexer_rope: bool = False,
        indexer_input_norm: Optional[_DSAIndexerInputNormSpec] = None,
        attn_mask_type: AttnMaskType = None,
        attention_bias: torch.Tensor = None,
        packed_seq_params: PackedSeqParams = None,
    ):
        """Run DSA over the grouped-query Q/K/V, returning attention output and indexer loss."""
        assert attention_bias is None, "attention_bias is not supported for DSA-GQA."
        pg_collection = getattr(self.indexer, "pg_collection", None)
        tp_group = getattr(pg_collection, "tp", None)
        tp_size = tp_group.size() if tp_group is not None else 1
        sp_sharded = (
            getattr(self.config, "sequence_parallel", False)
            and tp_size > 1
            and hidden_states.size(0) * tp_size == key.size(0)
        )
        if key.size(0) != hidden_states.size(0) and not sp_sharded:
            raise NotImplementedError(
                "DSA-GQA currently supports full-sequence attention only. Decode-time "
                "indexer caching is not implemented yet."
            )

        dsa_kernel_backend = getattr(self.config, "dsa_kernel_backend", "reference")
        if dsa_kernel_backend in ("min-memory-triton", "min-memory-torch"):
            return self._forward_min_memory(
                query=query,
                key=key,
                value=value,
                attention_mask=attention_mask,
                hidden_states=hidden_states,
                use_indexer_rope=use_indexer_rope,
                indexer_input_norm=indexer_input_norm,
                attn_mask_type=attn_mask_type,
                attention_bias=attention_bias,
                packed_seq_params=packed_seq_params,
                sequence_parallel=sp_sharded,
            )

        assert packed_seq_params is None, "Packed sequence is not supported for DSA-GQA."
        sq, b, _, _ = query.size()
        skv = key.size(0)

        hidden_states = hidden_states.detach()
        if _simplified_indexer_uses_main_input_norm(self.config):
            hidden_states = _normalized_indexer_input(hidden_states, indexer_input_norm)

        if attn_mask_type is not None:
            assert attn_mask_type == AttnMaskType.causal, 'Only causal mask is supported for now'
            routing_mask = torch.triu(
                torch.full((sq, skv), float('-inf'), dtype=torch.float32, device=query.device),
                diagonal=1,
            )
            sparse_attention_mask = routing_mask
        else:
            assert attention_mask.shape == (b, 1, sq, skv), 'attention_mask shape mismatch'
            sparse_attention_mask = attention_mask.squeeze(1)
            routing_mask = torch.zeros_like(sparse_attention_mask, dtype=torch.float32).masked_fill(
                sparse_attention_mask, float('-inf')
            )
            sparse_attention_mask = routing_mask

        indexer_loss_coeff = getattr(self.config, 'dsa_indexer_loss_coeff', 0.0) or 0.0
        forward_qk_kwargs = (
            {"gather_sp": sp_sharded} if getattr(self.config, "sequence_parallel", False) else {}
        )
        if self.training and torch.is_grad_enabled():
            sparse_indexer_loss = getattr(self.config, "dsa_indexer_use_sparse_loss", False)
            q_index, k_index = self.indexer.forward_qk(
                hidden_states,
                use_rope=use_indexer_rope,
                packed_seq_params=packed_seq_params,
                **forward_qk_kwargs,
            )
            index_scores, topk_indices = _simplified_qk_topk_naive(
                q_index, k_index, self.indexer.index_topk, self.indexer.softmax_scale, routing_mask
            )

            indexer_loss = None
            if indexer_loss_coeff > 0:
                query_detached = query.detach()
                key_detached = key.detach()

                def _compute_indexer_loss(index_scores_tensor: torch.Tensor) -> torch.Tensor:
                    return compute_gqa_dsa_indexer_loss(
                        index_scores_tensor,
                        topk_indices,
                        query_detached,
                        key_detached,
                        self.softmax_scale,
                        indexer_loss_coeff,
                        sparse_indexer_loss,
                        self.indexer.pg_collection,
                    )

                indexer_loss = _compute_indexer_loss(index_scores)
                DSAIndexerLossLoggingHelper.save_loss_to_tracker(
                    loss=indexer_loss,
                    raw_loss=indexer_loss / indexer_loss_coeff,
                    layer_number=self.layer_number,
                    num_layers=self.config.num_layers,
                )
            output = unfused_grouped_dsa_fn(
                query, key, value, topk_indices, self.softmax_scale, mask=sparse_attention_mask
            )
            if indexer_loss is not None:
                output = DSAIndexerLossAutoScaler.apply(output, indexer_loss)
            return output

        q_index, k_index = self.indexer.forward_qk(
            hidden_states,
            use_rope=use_indexer_rope,
            packed_seq_params=packed_seq_params,
            **forward_qk_kwargs,
        )
        _, topk_indices = _simplified_qk_topk_naive(
            q_index, k_index, self.indexer.index_topk, self.indexer.softmax_scale, routing_mask
        )
        return unfused_grouped_dsa_fn(
            query, key, value, topk_indices, self.softmax_scale, mask=sparse_attention_mask
        )

    def forward_dynamic(
        self,
        query: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        hidden_states: torch.Tensor,
        inference_context: DynamicInferenceContext,
        packed_seq_params: Optional[PackedSeqParams],
        provider_layer_number: int,
        block_table: torch.Tensor,
        use_indexer_rope: bool = False,
        indexer_input_norm: Optional[_DSAIndexerInputNormSpec] = None,
    ) -> torch.Tensor:
        """Run sparse attention over the paged caches through the kernels of
        ``inference_context.dsa_backend`` (``dsa_inference_attention``)."""
        assert not self.training, "Dynamic DSA-GQA inference only supports eval mode."
        if self.config.dsa_fwd_use_dense_attn:
            raise NotImplementedError("Dynamic DSA-GQA requires sparse indexer routing.")
        if self.config.dsa_indexer_mode != "simplified":
            raise NotImplementedError("Dynamic DSA-GQA supports the simplified indexer only.")
        if query.dim() == 3:
            query = query.unsqueeze(1)
        elif query.dim() != 4:
            raise ValueError(f"Dynamic DSA-GQA expected THD/SBHD query, got {query.shape}.")

        _, batch_size, _, _ = query.shape
        assert batch_size == 1, "Dynamic DSA-GQA expects packed tokens with batch=1."
        indexer_hidden_states = hidden_states.detach()
        if _simplified_indexer_uses_main_input_norm(self.config):
            indexer_hidden_states = _normalized_indexer_input_for_inference(
                indexer_hidden_states, indexer_input_norm
            )

        index_q, current_index_key = self.indexer.forward_qk_dynamic(
            indexer_hidden_states, use_rope=use_indexer_rope, inference_context=inference_context
        )
        inference_context.append_dsa_key_cache(provider_layer_number, current_index_key)
        index_key_cache, _ = inference_context.dsa_key_cache(provider_layer_number)

        dynamic_sparse_attention = dsa_inference_attention(inference_context.dsa_backend)
        return dynamic_sparse_attention(
            query=query,
            key_cache=key_cache,
            value_cache=value_cache,
            index_query=index_q,
            index_key_cache=index_key_cache,
            inference_context=inference_context,
            index_topk=self.indexer.index_topk,
            softmax_scale=self.softmax_scale,
        )

    def _forward_min_memory(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attention_mask: torch.Tensor,
        hidden_states: torch.Tensor,
        use_indexer_rope: bool = False,
        indexer_input_norm: Optional[_DSAIndexerInputNormSpec] = None,
        attn_mask_type: AttnMaskType = None,
        attention_bias: torch.Tensor = None,
        packed_seq_params: PackedSeqParams = None,
        sequence_parallel: bool = False,
    ) -> torch.Tensor:
        """Minimum-activation DSA-GQA path for SBHD and packed THD (CP=1 and all-gather CP)."""
        dsa_kernel_backend = getattr(self.config, "dsa_kernel_backend", "reference")
        use_triton = dsa_kernel_backend == "min-memory-triton"
        dense_warmup = getattr(self.config, "dsa_fwd_use_dense_attn", False)
        sparse_indexer_loss = getattr(self.config, "dsa_indexer_use_sparse_loss", False)
        sparse_fwd_dense_loss = not dense_warmup and not sparse_indexer_loss
        assert attention_bias is None, "attention_bias is not supported for DSA-GQA."
        allowed_masks = (
            (AttnMaskType.causal, AttnMaskType.padding_causal)
            if packed_seq_params is not None
            else (AttnMaskType.causal,)
        )
        if attn_mask_type not in allowed_masks:
            raise NotImplementedError(
                f"dsa_kernel_backend='{dsa_kernel_backend}' only supports causal "
                "fixed-length or packed batches."
            )
        pg_collection = getattr(self.indexer, "pg_collection", None)
        tp_group = getattr(pg_collection, "tp", None)
        tp_size = tp_group.size() if tp_group is not None else 1
        expected_hidden_len = key.size(0) // tp_size if sequence_parallel else key.size(0)
        if query.size(0) != key.size(0) or hidden_states.size(0) != expected_hidden_len:
            raise NotImplementedError(
                f"dsa_kernel_backend='{dsa_kernel_backend}' requires full-sequence self "
                "attention."
            )
        if dense_warmup and sparse_indexer_loss:
            raise NotImplementedError(
                "dsa_fwd_use_dense_attn uses dense indexer loss; do not set "
                "dsa_indexer_use_sparse_loss."
            )

        pg_collection = getattr(self.indexer, "pg_collection", None)
        cp_group = resolve_cp_group(getattr(pg_collection, "cp", None), packed_seq_params)
        cp_size = get_pg_size(cp_group)
        cp_rank = cp_group.rank() if cp_size > 1 else 0
        if cp_size > 1:
            assert (
                getattr(self, "cp_comm_type", "p2p") == "allgather"
            ), "DSA-GQA context parallelism currently supports cp_comm_type='allgather' only."
            assert getattr(self.config, "attention_cp_layout", "zigzag") == "zigzag", (
                "DSA-GQA context parallelism currently supports "
                "attention_cp_layout='zigzag' only; "
                f"got {self.config.attention_cp_layout!r}."
            )

        raw_query, raw_key, raw_value = query, key, value
        squeezed = False
        if packed_seq_params is not None:
            if packed_seq_params.qkv_format != "thd":
                raise NotImplementedError(
                    "Packed DSA-GQA supports qkv_format='thd' only; got "
                    f"{packed_seq_params.qkv_format!r}."
                )
            query, squeezed = ensure_sbhd(query, "query")
            key, _ = ensure_sbhd(key, "key")
            value, _ = ensure_sbhd(value, "value")
            if hidden_states.ndim == 2:
                hidden_states = hidden_states.unsqueeze(1)
            if query.size(1) != 1 or hidden_states.size(1) != 1:
                raise ValueError(
                    "Packed THD DSA-GQA expects batch size 1, got "
                    f"query={query.shape}, hidden_states={hidden_states.shape}."
                )
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "Packed DSA-GQA does not support CUDA graph capture because document "
                    "segmentation reads cu_seqlens on the host."
                )
            cu_seqlens_q, cu_seqlens_kv = get_packed_qk_cu_seqlens(packed_seq_params)
            cu_list = cu_seqlens_q.tolist()
            if cu_seqlens_kv is not cu_seqlens_q and cu_seqlens_kv.tolist() != cu_list:
                raise NotImplementedError(
                    "Packed DSA-GQA requires matching query and key/value cu_seqlens."
                )
            unpadded_cu_q = packed_seq_params.cu_seqlens_q
            if unpadded_cu_q is not None and unpadded_cu_q is not cu_seqlens_q:
                unpadded_list = unpadded_cu_q.tolist()
                if len(unpadded_list) != len(cu_list):
                    raise ValueError(
                        "Packed DSA-GQA requires cu_seqlens_q and cu_seqlens_q_padded to have "
                        f"the same length, got {len(unpadded_list)} and {len(cu_list)}."
                    )
            else:
                unpadded_list = None
            segments = []
            for i in range(len(cu_list) - 1):
                start, end = cu_list[i], cu_list[i + 1]
                if end <= start:
                    continue
                padded_len = end - start
                if unpadded_list is None:
                    valid_len = padded_len
                else:
                    valid_len = unpadded_list[i + 1] - unpadded_list[i]
                    if valid_len < 0 or valid_len > padded_len:
                        raise ValueError(
                            f"Packed DSA-GQA sequence {i} has valid length {valid_len} outside "
                            f"[0, {padded_len}]."
                        )
                segments.append((start, end, valid_len))
            if not segments:
                raise ValueError("Packed DSA-GQA requires at least one non-empty sequence.")
            if cp_size > 1 and any(
                (end - start) % (2 * cp_size) != 0 for start, end, _ in segments
            ):
                raise ValueError(
                    f"Packed DSA-GQA CP requires every sequence length divisible by {2 * cp_size}."
                )
            if cu_list[-1] > query.size(0) * cp_size:
                raise ValueError(
                    f"Packed cu_seqlens end {cu_list[-1]} exceeds total tokens "
                    f"{query.size(0) * cp_size}."
                )
        else:
            cu_seqlens_q = cu_seqlens_kv = None
            global_seq_len = query.size(0) * cp_size
            segments = [(0, global_seq_len, global_seq_len)]
        total_valid_tokens = sum(valid_len for _, _, valid_len in segments)
        calculate_per_token_loss = getattr(self.config, "calculate_per_token_loss", False)
        mean_loss_denom = max(total_valid_tokens, 1) * query.size(1)
        loss_denom = 1 if calculate_per_token_loss else mean_loss_denom
        detached_hidden_states = hidden_states.detach()
        seg_sequence_parallel = sequence_parallel
        if packed_seq_params is not None and sequence_parallel:
            with torch.no_grad():
                detached_hidden_states = _gather_sequence_parallel_hidden_states(
                    detached_hidden_states, self.indexer.pg_collection, True
                )
            seg_sequence_parallel = False

        def _slice_hidden(local_start: int, local_end: int) -> torch.Tensor:
            if seg_sequence_parallel:
                return detached_hidden_states
            return detached_hidden_states[local_start:local_end]

        def _log_indexer_loss(loss: torch.Tensor, loss_coeff: float) -> None:
            # Under calculate_per_token_loss, indexer_loss stays an unnormalized token sum for
            # DSAIndexerLossAutoScaler (finalize_model_grads divides gradients by total_num_tokens),
            # while tracker logging divides by global valid tokens so the logged metric is a
            # per-token mean invariant to batch and sequence length.
            logged_loss = loss.detach() / mean_loss_denom if calculate_per_token_loss else loss
            DSAIndexerLossLoggingHelper.save_loss_to_tracker(
                loss=logged_loss,
                raw_loss=logged_loss / loss_coeff,
                layer_number=self.layer_number,
                num_layers=self.config.num_layers,
                reduce_group=cp_group if cp_size > 1 else None,
            )

        def _gather_cp_kv(tensor: torch.Tensor, reorder_idx: torch.Tensor) -> torch.Tensor:
            return gather_from_sequence_parallel_region(tensor, group=cp_group).index_select(
                0, reorder_idx
            )

        def _kv_reorder_idx() -> Optional[torch.Tensor]:
            if cp_size <= 1:
                return None
            if packed_seq_params is None:
                return build_zigzag_allgather_cp_key_reorder(key.size(0), cp_size, query.device)
            return build_packed_allgather_cp_query_positions_and_key_reorder(
                cu_seqlens_q,
                cu_seqlens_kv,
                cp_size,
                cp_rank,
                query.device,
                local_output_size=key.size(0),
                global_output_size=key.size(0) * cp_size,
            )[1]

        # No quantization check here. The min-memory kernels read indexer.linear_q and
        # linear_k as raw tensors, which is what an FP8 parameter would break; the indexer
        # builds and runs both under get_fp8_disabled_context, so they keep a high-precision
        # copy. Everything else the kernels consume -- query, key, value, hidden_states -- is a
        # TE module output, which is dequantized before it leaves the module.
        if dense_warmup:
            if self.dense_core_attention is None:
                raise RuntimeError(
                    "Dense DSA warmup requires an original dense core attention spec."
                )
            if not torch.is_grad_enabled():
                return self.dense_core_attention(
                    raw_query,
                    raw_key,
                    raw_value,
                    attention_mask,
                    attn_mask_type=attn_mask_type,
                    attention_bias=attention_bias,
                    packed_seq_params=packed_seq_params,
                )
            if not self.training:
                raise NotImplementedError(
                    f"dsa_kernel_backend='{dsa_kernel_backend}' currently supports "
                    "training only."
                )

            indexer_loss_coeff = getattr(self.config, "dsa_indexer_loss_coeff", 0.0) or 0.0
            if indexer_loss_coeff <= 0:
                raise NotImplementedError(
                    f"dsa_kernel_backend='{dsa_kernel_backend}' expects "
                    "dsa_indexer_loss_coeff > 0 "
                    "for dense indexer warmup."
                )

            output = self.dense_core_attention(
                raw_query,
                raw_key,
                raw_value,
                attention_mask,
                attn_mask_type=attn_mask_type,
                attention_bias=attention_bias,
                packed_seq_params=packed_seq_params,
            )
            indexer_key = key.detach()
            if cp_size > 1:
                with torch.no_grad():
                    indexer_key = _gather_cp_kv(indexer_key, _kv_reorder_idx())
            # Each rank contributes a CP-partial sum over its local queries divided by the
            # global denominator; schedules.py applies the CP scale factor to
            # DSAIndexerLossAutoScaler to cancel DDP's dp_cp average.
            scaled_loss_coeff = indexer_loss_coeff if total_valid_tokens > 0 else 0.0
            losses = [
                dsa_dense_indexer_loss(
                    query=query[start // cp_size : end // cp_size].detach(),
                    key=indexer_key[start:end],
                    hidden_states=_slice_hidden(start // cp_size, end // cp_size),
                    indexer=self.indexer,
                    softmax_scale=self.softmax_scale,
                    loss_coeff=scaled_loss_coeff,
                    use_indexer_rope=use_indexer_rope,
                    simplified_input_norm=indexer_input_norm,
                    use_triton=use_triton,
                    sequence_parallel=seg_sequence_parallel,
                    cp_group=cp_group,
                    valid_query_len=valid_len,
                    loss_denominator=loss_denom,
                )
                for start, end, valid_len in segments
            ]
            indexer_loss = losses[0] if len(losses) == 1 else torch.stack(losses).sum()
            _log_indexer_loss(indexer_loss, indexer_loss_coeff)
            return DSAIndexerLossAutoScaler.apply(output, indexer_loss)

        del attention_mask
        reorder_idx = _kv_reorder_idx()
        if reorder_idx is not None:
            key = _gather_cp_kv(key, reorder_idx)
            value = _gather_cp_kv(value, reorder_idx)

        def _finalize_outputs(outputs: list[torch.Tensor], last_local_end: int) -> torch.Tensor:
            if last_local_end < query.size(0):
                outputs.append(
                    query.new_zeros(
                        (query.size(0) - last_local_end, 1, query.size(2) * value.size(3))
                    )
                )
            out = outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=0)
            return out.squeeze(1) if squeezed else out

        if not torch.is_grad_enabled():
            outputs = [
                dsa_min_memory_gqa_forward_only(
                    query=query[start // cp_size : end // cp_size],
                    key=key[start:end],
                    value=value[start:end],
                    hidden_states=_slice_hidden(start // cp_size, end // cp_size),
                    indexer=self.indexer,
                    softmax_scale=self.softmax_scale,
                    use_indexer_rope=use_indexer_rope,
                    simplified_input_norm=indexer_input_norm,
                    cache_indexer_k=_dsa_caches_indexer_k(self.config),
                    use_triton=use_triton,
                    sequence_parallel=seg_sequence_parallel,
                    cp_group=cp_group,
                )
                for start, end, _ in segments
            ]
            return _finalize_outputs(outputs, segments[-1][1] // cp_size)

        if not self.training:
            raise NotImplementedError(
                f"dsa_kernel_backend='{dsa_kernel_backend}' currently supports training " "only."
            )

        configured_indexer_loss_coeff = getattr(self.config, "dsa_indexer_loss_coeff", 0.0) or 0.0
        if configured_indexer_loss_coeff <= 0:
            raise NotImplementedError(
                f"dsa_kernel_backend='{dsa_kernel_backend}' expects dsa_indexer_loss_coeff "
                "> 0 "
                "for indexer training."
            )
        indexer_loss_coeff = configured_indexer_loss_coeff
        # Each rank contributes a CP-partial sum over its local queries divided by the
        # global denominator; schedules.py applies the CP scale factor to
        # DSAIndexerLossAutoScaler to cancel DDP's dp_cp average.
        scaled_loss_coeff = indexer_loss_coeff if total_valid_tokens > 0 else 0.0
        sparse_loss_coeff = scaled_loss_coeff if sparse_indexer_loss else 0.0

        outputs, losses = [], []
        for start, end, valid_len in segments:
            local_start, local_end = start // cp_size, end // cp_size
            q_seg = query[local_start:local_end]
            k_seg, v_seg = key[start:end], value[start:end]
            h_seg = _slice_hidden(local_start, local_end)
            gathered_kwargs = {}
            if seg_sequence_parallel and sparse_fwd_dense_loss:
                # Share one transient SP all-gather across sparse attention and dense indexer loss
                # while each autograd Function still saves only the local SP shard for backward.
                with torch.no_grad():
                    gathered_kwargs["gathered_hidden_states"] = (
                        _gather_sequence_parallel_hidden_states(
                            h_seg, self.indexer.pg_collection, True
                        )
                    )
            out_seg, loss_seg = dsa_min_memory_gqa(
                query=q_seg,
                key=k_seg,
                value=v_seg,
                hidden_states=h_seg,
                indexer=self.indexer,
                softmax_scale=self.softmax_scale,
                loss_coeff=sparse_loss_coeff,
                use_indexer_rope=use_indexer_rope,
                simplified_input_norm=indexer_input_norm,
                cache_routing=_dsa_caches_routing(self.config),
                cache_indexer_k=_dsa_caches_indexer_k(self.config),
                cache_selected_scores=_dsa_caches_selected_scores(self.config),
                use_triton=use_triton,
                sequence_parallel=seg_sequence_parallel,
                cp_group=cp_group,
                valid_query_len=valid_len,
                loss_denominator=loss_denom,
                **gathered_kwargs,
            )
            if sparse_fwd_dense_loss:
                loss_seg = dsa_dense_indexer_loss(
                    query=q_seg.detach(),
                    key=k_seg.detach(),
                    hidden_states=h_seg,
                    indexer=self.indexer,
                    softmax_scale=self.softmax_scale,
                    loss_coeff=scaled_loss_coeff,
                    use_indexer_rope=use_indexer_rope,
                    simplified_input_norm=indexer_input_norm,
                    use_triton=use_triton,
                    sequence_parallel=seg_sequence_parallel,
                    cp_group=cp_group,
                    valid_query_len=valid_len,
                    loss_denominator=loss_denom,
                    **gathered_kwargs,
                )
            gathered_kwargs.clear()
            outputs.append(out_seg)
            losses.append(loss_seg)
        output = _finalize_outputs(outputs, segments[-1][1] // cp_size)
        indexer_loss = losses[0] if len(losses) == 1 else torch.stack(losses).sum()
        _log_indexer_loss(indexer_loss, indexer_loss_coeff)
        return DSAIndexerLossAutoScaler.apply(output, indexer_loss)


class DSGroupedSelfAttention(SelfAttention):
    """Self-attention that swaps in token-level DSA for grouped-query attention."""

    # The DSA core attention and its indexer are declared in dsa_layer_specs.py rather than
    # assembled here, so the composition is readable from the spec alone. This class adds only
    # the indexer's extra forward inputs; construction is SelfAttention's unchanged.

    def _use_indexer_rope(
        self, rotary_pos_emb, rotary_pos_cos, rotary_pos_sin, rotary_pos_cos_sin
    ) -> bool:
        no_rope = (
            self.config.no_rope_freq[self.layer_number - 1] if self.config.no_rope_freq else False
        )
        if no_rope:
            return False

        position_embedding_type = getattr(self.config, "position_embedding_type", None)
        if position_embedding_type is not None:
            return position_embedding_type in ("rope", "yarn")
        return any(
            tensor is not None
            for tensor in (rotary_pos_emb, rotary_pos_cos, rotary_pos_sin, rotary_pos_cos_sin)
        )

    def _get_core_attention_extra_kwargs(
        self,
        hidden_states: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attention_mask: torch.Tensor,
        inference_context,
        rotary_pos_emb,
        rotary_pos_cos,
        rotary_pos_sin,
        rotary_pos_cos_sin,
        attn_mask_type: AttnMaskType,
        packed_seq_params: Optional[PackedSeqParams],
    ) -> dict:
        if self.config.experimental_attention_variant != "dsa":
            return {}
        indexer_input_norm = None
        if _simplified_indexer_uses_main_input_norm(self.config):
            indexer_input_norm = _indexer_input_norm_spec(self.linear_qkv, self.config)
        return {
            "hidden_states": hidden_states,
            "use_indexer_rope": self._use_indexer_rope(
                rotary_pos_emb, rotary_pos_cos, rotary_pos_sin, rotary_pos_cos_sin
            ),
            "indexer_input_norm": indexer_input_norm,
        }

    def _dynamic_core_attention_forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attention_mask: torch.Tensor,
        inference_context,
        block_table: torch.Tensor,
        attn_mask_type: AttnMaskType,
        attention_bias: torch.Tensor,
        packed_seq_params: Optional[PackedSeqParams],
        hidden_states: torch.Tensor,
        use_indexer_rope: bool,
        indexer_input_norm: Optional[_DSAIndexerInputNormSpec] = None,
    ) -> torch.Tensor:
        """Dispatch dynamic batching to the mixed prefill/decode DSA path."""
        provider_layer_number = self.layer_number - self._get_pp_layer_offset_for_inference()
        return self.core_attention.forward_dynamic(
            query=query,
            key_cache=key,
            value_cache=value,
            hidden_states=hidden_states,
            inference_context=inference_context,
            packed_seq_params=packed_seq_params,
            provider_layer_number=provider_layer_number,
            block_table=block_table,
            use_indexer_rope=use_indexer_rope,
            indexer_input_norm=indexer_input_norm,
        )
