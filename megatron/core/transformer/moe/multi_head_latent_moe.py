# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Multi-Head MoE helpers and router built on native ``MoELayer``."""

from __future__ import annotations

import copy
import weakref
from dataclasses import dataclass, replace
from typing import Optional

import torch
import torch.distributed as dist
from torch import nn

from megatron.core import utils
from megatron.core.extensions.transformer_engine import HAVE_TE
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.parallel_state import TeardownStage, register_model_parallel_teardown
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.mappings import all_to_all
from megatron.core.transformer.moe.fused_a2a import HAVE_HYBRIDEP_DENSE_ROUTING
from megatron.core.transformer.moe.moe_utils import (
    COMPACT_ROUTE_PROBS_FLEX_BACKENDS,
    apply_router_token_dropping,
    compute_routing_scores_for_aux_loss,
    fused_topk_with_score_function_supports_topk_indices,
    get_tokens_per_expert_and_token_count,
    router_gating_linear,
    switch_load_balancing_loss_func,
    topk_routing_with_score_function,
)
from megatron.core.transformer.moe.router import TopKRouter
from megatron.core.transformer.moe.shared_experts import _BackwardStreamWait
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.typed_torch import not_none

__all__ = [
    "HPDispatchContext",
    "MultiHeadMoEConfigBundle",
    "MultiHeadTopKRouter",
    "gather_group_row_counts",
    "hp_combine_tokens",
    "hp_dispatch_tokens",
    "join_multi_head_shared_experts",
    "launch_multi_head_shared_experts",
    "record_module_params_on_stream",
    "setup_multi_head_moe_configs",
    "split_ep_into_hp_and_inner_ep",
]

_HYBRIDEP_INT16_EXPERT_LIMIT = 1 << 15
_SPLIT_EP_CACHE: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
_SHARED_EXPERT_STREAMS: dict[int, torch.cuda.Stream] = {}


def _clear_split_ep_cache() -> None:
    """Release cached HP/inner-EP subgroup references during model-parallel teardown."""
    _SPLIT_EP_CACHE.clear()


register_model_parallel_teardown(TeardownStage.RELEASE_COMMUNICATION, _clear_split_ep_cache)


class _CPUAllToAll(torch.autograd.Function):
    """CPU/Gloo fallback when Megatron's ``mappings.all_to_all`` has no active CUDA device."""

    @staticmethod
    def forward(
        ctx,
        group: dist.ProcessGroup,
        inputs: torch.Tensor,
        output_splits: list[int] | None,
        input_splits: list[int] | None,
    ) -> torch.Tensor:
        """Exchange equal or variable-length slices along dim 0 across ``group``."""
        ctx.group = group
        ctx.input_splits = input_splits
        ctx.output_splits = output_splits
        inputs = inputs.contiguous()
        out_rows = inputs.shape[0] if output_splits is None else sum(output_splits)
        output = inputs.new_empty((out_rows, *inputs.shape[1:]))
        dist.all_to_all_single(
            output,
            inputs,
            output_split_sizes=output_splits,
            input_split_sizes=input_splits,
            group=group,
        )
        return output

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_output: torch.Tensor):
        """Reverse the all-to-all exchange for gradients."""
        grad_output = grad_output.contiguous()
        in_rows = grad_output.shape[0] if ctx.input_splits is None else sum(ctx.input_splits)
        grad_input = grad_output.new_empty((in_rows, *grad_output.shape[1:]))
        dist.all_to_all_single(
            grad_input,
            grad_output,
            output_split_sizes=ctx.input_splits,
            input_split_sizes=ctx.output_splits,
            group=ctx.group,
        )
        return None, grad_input, None, None


def _hp_all_to_all(
    group: dist.ProcessGroup,
    inputs: torch.Tensor,
    output_splits: list[int] | None = None,
    input_splits: list[int] | None = None,
    *,
    use_nccl_stream: bool = False,
) -> torch.Tensor:
    """Dispatch CUDA tensors through Megatron ``mappings.all_to_all`` with CPU/Gloo fallback."""
    if inputs.is_cuda:
        return all_to_all(
            group, inputs, output_splits, input_splits, use_nccl_stream=use_nccl_stream
        )
    if utils.get_pg_size(group) == 1:
        return inputs
    return _CPUAllToAll.apply(group, inputs, output_splits, input_splits)


def gather_group_row_counts(rows: int, device: torch.device, group: dist.ProcessGroup) -> list[int]:
    """All-gather per-rank token counts across ``group`` for variable-length HP exchanges."""
    group_size = utils.get_pg_size(group)
    local_count = torch.tensor([rows], device=device, dtype=torch.int64)
    gathered = torch.empty((group_size,), device=device, dtype=torch.int64)
    dist.all_gather_into_tensor(gathered, local_count, group=group)
    return gathered.cpu().tolist()


def split_ep_into_hp_and_inner_ep(
    ep_group: dist.ProcessGroup | None, hp_size: int
) -> tuple[dist.ProcessGroup | None, dist.ProcessGroup | None]:
    """Decompose ``ep_group`` into orthogonal 2D ``(hp_group, inner_ep_group)`` subgroups.

    Uses row-major ordering ``full_ep_rank = hp_rank * inner_ep_size + inner_ep_rank`` so the
    global expert shard owned by ``(hp_rank, inner_ep_rank)`` matches 1D ``ep_group`` sharding.
    """
    if type(hp_size) is not int or hp_size < 1:
        raise ValueError(f"hp_size must be a positive integer, got {hp_size!r}")
    if ep_group is None or not dist.is_initialized():
        if hp_size != 1:
            raise ValueError(f"hp_size={hp_size} > 1 requires an initialized ep_group")
        return None, ep_group

    ep_size = utils.get_pg_size(ep_group)
    if ep_size % hp_size != 0:
        raise ValueError(
            f"ep_group world size ({ep_size}) must be divisible by hp_size ({hp_size})"
        )
    if hp_size == 1:
        return None, ep_group

    cached = _SPLIT_EP_CACHE.get(ep_group)
    if cached is not None and hp_size in cached:
        return cached[hp_size]

    inner_ep_size = ep_size // hp_size
    backend = dist.get_backend(ep_group)
    ep_global_ranks = tuple(dist.get_process_group_ranks(ep_group))
    world_size = dist.get_world_size()
    my_global_rank = dist.get_rank()

    if ep_size == world_size:
        all_ep_groups = [ep_global_ranks]
    else:
        gathered_groups: list[tuple[int, ...] | None] = [None] * world_size
        dist.all_gather_object(gathered_groups, ep_global_ranks)
        all_ep_groups = sorted({grp for grp in gathered_groups if grp is not None})

    my_hp_group: dist.ProcessGroup | None = None
    my_inner_ep_group: dist.ProcessGroup | None = None

    if hp_size == ep_size:
        my_hp_group = ep_group
    else:
        for grp_ranks in all_ep_groups:
            for inner_idx in range(inner_ep_size):
                hp_ranks = [
                    grp_ranks[hp_idx * inner_ep_size + inner_idx] for hp_idx in range(hp_size)
                ]
                pg = dist.new_group(ranks=hp_ranks, backend=backend)
                if grp_ranks == ep_global_ranks and my_global_rank in hp_ranks:
                    my_hp_group = pg

    for grp_ranks in all_ep_groups:
        for hp_idx in range(hp_size):
            inner_ranks = [
                grp_ranks[hp_idx * inner_ep_size + inner_idx] for inner_idx in range(inner_ep_size)
            ]
            pg = dist.new_group(ranks=inner_ranks, backend=backend)
            if grp_ranks == ep_global_ranks and my_global_rank in inner_ranks:
                my_inner_ep_group = pg

    assert my_hp_group is not None and my_inner_ep_group is not None
    _SPLIT_EP_CACHE.setdefault(ep_group, {})[hp_size] = (my_hp_group, my_inner_ep_group)
    return my_hp_group, my_inner_ep_group


@dataclass(frozen=True)
class MultiHeadMoEConfigBundle:
    """Resolved process groups and inner single-slice configs for Multi-Head ``MoELayer``."""

    hp_group: dist.ProcessGroup | None
    inner_ep_group: dist.ProcessGroup | None
    inner_pg_collection: ProcessGroupCollection
    inner_local_expert_indices: list[int]
    dispatcher_config: TransformerConfig
    expert_config: TransformerConfig
    head_dim: int
    local_heads: int


def setup_multi_head_moe_configs(
    config: TransformerConfig, pg_collection: ProcessGroupCollection, num_local_experts: int
) -> MultiHeadMoEConfigBundle:
    """Build subgroup handles and effective inner configs for ``MoELayer`` submodules."""
    moe_num_heads = not_none(config.moe_num_heads)
    hp_size = config.moe_head_parallel_size
    routed_width = (
        config.moe_latent_size if config.moe_latent_size is not None else config.hidden_size
    )
    if routed_width % moe_num_heads != 0:
        raise ValueError(
            f"MoE routed width ({routed_width}) must be divisible by "
            f"moe_num_heads ({moe_num_heads})."
        )
    if moe_num_heads % hp_size != 0:
        raise ValueError(
            f"moe_num_heads ({moe_num_heads}) must be divisible by "
            f"moe_head_parallel_size ({hp_size})."
        )
    if utils.get_pg_size(pg_collection.expt_tp) != 1:
        raise ValueError("Multi-Head MoE requires expert_tensor_parallel_size == 1.")

    hp_group, inner_ep_group = split_ep_into_hp_and_inner_ep(pg_collection.ep, hp_size)
    inner_ep_size = utils.get_pg_size(inner_ep_group)
    inner_ep_rank = utils.get_pg_rank(inner_ep_group)
    head_dim = routed_width // moe_num_heads
    local_heads = moe_num_heads // hp_size
    hp_slice_experts = not_none(config.num_moe_experts) // hp_size
    if hp_slice_experts != inner_ep_size * num_local_experts:
        raise ValueError(
            f"HP expert slice ({hp_slice_experts}) must equal inner_ep_size ({inner_ep_size}) * "
            f"num_local_experts ({num_local_experts})."
        )

    inner_pg_collection = copy.copy(pg_collection)
    inner_pg_collection.ep = inner_ep_group
    inner_pg_collection.tp_ep = inner_ep_group
    inner_local_expert_indices = [
        inner_ep_rank * num_local_experts + idx for idx in range(num_local_experts)
    ]

    dispatcher_type = config.moe_token_dispatcher_type
    if (
        inner_ep_size == 1
        and dispatcher_type == "flex"
        and config.moe_flex_dispatcher_backend in ("deepep", "deepepv2", "ncclep")
    ):
        # Flex backends that assert TPxEP > 1 have no cross-rank traffic when inner_EP == 1.
        dispatcher_type = "alltoall"

    max_seqlen_per_dp_cp_rank = (
        config.max_seqlen_per_dp_cp_rank * moe_num_heads
        if config.max_seqlen_per_dp_cp_rank is not None
        else None
    )
    max_seq_length_per_sample = (
        config.max_seq_length_per_sample * moe_num_heads
        if config.max_seq_length_per_sample is not None
        else None
    )

    dispatcher_config = replace(
        config,
        hidden_size=head_dim,
        moe_latent_size=None,
        moe_use_norm_before_up_proj=False,
        moe_num_heads=None,
        moe_head_parallel_size=1,
        num_moe_experts=hp_slice_experts,
        expert_model_parallel_size=inner_ep_size,
        moe_token_dispatcher_type=dispatcher_type,
        max_seqlen_per_dp_cp_rank=max_seqlen_per_dp_cp_rank,
        max_seq_length_per_sample=max_seq_length_per_sample,
    )
    expert_config = replace(
        config,
        hidden_size=head_dim,
        moe_latent_size=None,
        moe_use_norm_before_up_proj=False,
        moe_num_heads=None,
        moe_head_parallel_size=1,
    )
    return MultiHeadMoEConfigBundle(
        hp_group=hp_group,
        inner_ep_group=inner_ep_group,
        inner_pg_collection=inner_pg_collection,
        inner_local_expert_indices=inner_local_expert_indices,
        dispatcher_config=dispatcher_config,
        expert_config=expert_config,
        head_dim=head_dim,
        local_heads=local_heads,
    )


@dataclass(frozen=True)
class HPDispatchContext:
    """Shape and split metadata saved between Ulysses HP dispatch and combine."""

    orig_shape: torch.Size
    rows: int
    local_rows: int
    local_heads: int
    head_dim: int
    hp_group: dist.ProcessGroup | None
    hp_size: int
    recv_splits: list[int] | None
    send_splits: list[int] | None


def hp_dispatch_tokens(
    routed_states: torch.Tensor,
    *,
    moe_num_heads: int,
    head_dim: int,
    hp_group: dist.ProcessGroup | None,
    padding_mask: torch.Tensor | None = None,
    hp_splits: list[int] | None = None,
    variable_seq_lengths: bool = False,
    use_nccl_stream: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None, HPDispatchContext]:
    """Slice ``routed_states`` into heads, exchange over ``hp_group``, and pack head-major."""
    expected_width = moe_num_heads * head_dim
    if routed_states.ndim < 2 or routed_states.shape[-1] != expected_width:
        raise ValueError(
            f"Expected routed_states shape [..., {expected_width}], "
            f"got {tuple(routed_states.shape)}"
        )
    orig_shape = routed_states.shape
    rows = routed_states.numel() // expected_width
    routed_2d = routed_states.reshape(rows, expected_width)
    hp_size = utils.get_pg_size(hp_group) if hp_group is not None else 1
    local_heads = moe_num_heads // hp_size

    recv_splits: list[int] | None = None
    send_splits: list[int] | None = None
    if hp_size > 1:
        assert hp_group is not None
        if hp_splits is not None:
            recv_splits = list(hp_splits)
            send_splits = [rows] * hp_size
        elif variable_seq_lengths:
            recv_splits = gather_group_row_counts(rows, routed_2d.device, hp_group)
            send_splits = [rows] * hp_size
        packed = (
            routed_2d.reshape(rows, hp_size, local_heads, head_dim)
            .permute(1, 0, 2, 3)
            .contiguous()
            .reshape(hp_size * rows, local_heads, head_dim)
        )
        gathered = _hp_all_to_all(
            hp_group, packed, recv_splits, send_splits, use_nccl_stream=use_nccl_stream
        )
        local_rows = gathered.shape[0]
    else:
        gathered = routed_2d.reshape(rows, local_heads, head_dim)
        local_rows = rows

    if local_heads == 1:
        head_tokens = gathered.reshape(local_rows, 1, head_dim)
    else:
        head_tokens = (
            gathered.transpose(0, 1).contiguous().reshape(local_heads * local_rows, 1, head_dim)
        )

    head_padding_mask: torch.Tensor | None = None
    if padding_mask is not None:
        seq_first_mask = padding_mask.transpose(0, 1).bool().reshape(rows)
        if hp_size > 1:
            assert hp_group is not None
            mask_u8 = seq_first_mask.to(dtype=torch.uint8)
            if recv_splits is None:
                gathered_mask = mask_u8.new_empty((hp_size * rows,))
                dist.all_gather_into_tensor(gathered_mask, mask_u8, group=hp_group)
            else:
                send_mask = mask_u8.unsqueeze(0).expand(hp_size, rows).contiguous().view(-1)
                gathered_mask = mask_u8.new_empty((sum(recv_splits),))
                dist.all_to_all_single(
                    gathered_mask,
                    send_mask,
                    output_split_sizes=recv_splits,
                    input_split_sizes=send_splits,
                    group=hp_group,
                )
            seq_first_mask = gathered_mask.bool()
        if local_heads > 1:
            seq_first_mask = seq_first_mask.unsqueeze(0).expand(local_heads, local_rows).reshape(-1)
        head_padding_mask = seq_first_mask.reshape(1, -1)

    ctx = HPDispatchContext(
        orig_shape=orig_shape,
        rows=rows,
        local_rows=local_rows,
        local_heads=local_heads,
        head_dim=head_dim,
        hp_group=hp_group,
        hp_size=hp_size,
        recv_splits=recv_splits,
        send_splits=send_splits,
    )
    return head_tokens, head_padding_mask, ctx


def hp_combine_tokens(
    combined_head_tokens: torch.Tensor, ctx: HPDispatchContext, *, use_nccl_stream: bool = False
) -> torch.Tensor:
    """Unpack head-major tokens and reverse the Ulysses ``hp_group`` all-to-all."""
    if ctx.local_heads == 1:
        per_rank_heads = combined_head_tokens.reshape(ctx.local_rows, 1, ctx.head_dim)
    else:
        per_rank_heads = (
            combined_head_tokens.reshape(ctx.local_heads, ctx.local_rows, ctx.head_dim)
            .transpose(0, 1)
            .contiguous()
        )

    if ctx.hp_size > 1:
        assert ctx.hp_group is not None
        gathered_back = _hp_all_to_all(
            ctx.hp_group,
            per_rank_heads,
            ctx.send_splits,
            ctx.recv_splits,
            use_nccl_stream=use_nccl_stream,
        )
        restored = (
            gathered_back.reshape(ctx.hp_size, ctx.rows, ctx.local_heads, ctx.head_dim)
            .permute(1, 0, 2, 3)
            .contiguous()
        )
    else:
        restored = per_rank_heads
    return restored.reshape(ctx.orig_shape)


def record_module_params_on_stream(module: nn.Module, stream: torch.cuda.Stream) -> None:
    """Extend caching-allocator lifetimes of ``module`` parameters used on ``stream``."""
    for param in module.parameters():
        data = param.data
        if isinstance(data, torch.Tensor) and data.is_cuda:
            data.record_stream(stream)
        local = getattr(param, "_local_tensor", None)
        if isinstance(local, torch.Tensor) and local.is_cuda:
            local.record_stream(stream)


def _get_shared_expert_stream(device: torch.device) -> torch.cuda.Stream:
    """Lazily allocate one side stream per CUDA device index."""
    idx = device.index if device.index is not None else torch.cuda.current_device()
    stream = _SHARED_EXPERT_STREAMS.get(idx)
    if stream is None:
        stream = torch.cuda.Stream(device=device)
        _SHARED_EXPERT_STREAMS[idx] = stream
    return stream


def launch_multi_head_shared_experts(
    layer_input: torch.Tensor, shared_experts: nn.Module, compute_fn
) -> tuple[torch.Tensor, torch.cuda.Stream]:
    """Launch ``compute_fn(layer_input)`` on a side CUDA stream overlapped with MoE comms."""
    side_stream = _get_shared_expert_stream(layer_input.device)
    main_stream = torch.cuda.current_stream(layer_input.device)
    side_stream.wait_stream(main_stream)
    layer_input.record_stream(side_stream)
    record_module_params_on_stream(shared_experts, side_stream)
    with torch.cuda.stream(side_stream):
        shared_out = compute_fn(layer_input)
        if torch.is_grad_enabled() and shared_out.requires_grad:
            shared_out = _BackwardStreamWait.apply(shared_out, side_stream)
    return shared_out, side_stream


def join_multi_head_shared_experts(
    routed_output: torch.Tensor, shared_output: torch.Tensor, side_stream: torch.cuda.Stream
) -> torch.Tensor:
    """Wait for ``side_stream`` on the current stream and sum ``routed_output + shared_output``."""
    main_stream = torch.cuda.current_stream(routed_output.device)
    main_stream.wait_stream(side_stream)
    shared_output.record_stream(main_stream)
    return routed_output + shared_output


def _scatter_probs_only(
    compact_probs: torch.Tensor, indices: torch.Tensor, num_experts: int
) -> torch.Tensor:
    """Scatter ``[num_tokens, topk]`` probabilities into ``[num_tokens, num_experts]``."""
    num_tokens = compact_probs.shape[0]
    full_probs = torch.zeros(
        (num_tokens, num_experts), dtype=compact_probs.dtype, device=compact_probs.device
    )
    idx_long = indices.to(dtype=torch.long)
    if torch.are_deterministic_algorithms_enabled():
        rows = torch.arange(num_tokens, device=compact_probs.device).unsqueeze(1)
        full_probs.index_put_((rows, idx_long), compact_probs, accumulate=False)
    else:
        full_probs.scatter_(1, idx_long, compact_probs)
    return full_probs


def _scatter_probs_and_bool_map(
    compact_probs: torch.Tensor, indices: torch.Tensor, num_experts: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Scatter ``[num_tokens, topk]`` probabilities and boolean mask over ``num_experts``."""
    full_probs = _scatter_probs_only(compact_probs, indices, num_experts)
    num_tokens = compact_probs.shape[0]
    idx_long = indices.to(dtype=torch.long)
    if torch.are_deterministic_algorithms_enabled():
        rows = torch.arange(num_tokens, device=compact_probs.device).unsqueeze(1)
        map_i32 = torch.zeros(
            (num_tokens, num_experts), dtype=torch.int32, device=compact_probs.device
        )
        map_i32.index_put_(
            (rows, idx_long), torch.ones_like(idx_long, dtype=torch.int32), accumulate=False
        )
        routing_map = map_i32.bool()
    else:
        routing_map = torch.zeros(
            (num_tokens, num_experts), dtype=torch.bool, device=compact_probs.device
        )
        routing_map.scatter_(1, idx_long, True)
    return full_probs, routing_map


class MultiHeadTopKRouter(TopKRouter):
    """Per-head top-k router compatible with all native ``MoELayer`` token dispatchers.

    Owns ``weight`` of shape ``[num_moe_experts, head_dim]`` (and full-width ``expert_bias`` /
    ``local_tokens_per_expert`` buffers across all ``moe_num_heads`` heads), while slicing to the
    current ``hp_group`` rank's ``local_heads * experts_per_head`` experts on forward.
    """

    def __init__(
        self,
        config: TransformerConfig,
        pg_collection: Optional[ProcessGroupCollection] = None,
        is_mtp_layer: bool = False,
        hash_moe_layer_threshold: Optional[int] = None,
        *,
        hp_group: Optional[dist.ProcessGroup] = None,
        dispatcher_config: Optional[TransformerConfig] = None,
    ) -> None:
        self.moe_num_heads = not_none(config.moe_num_heads)
        routed_width = (
            config.moe_latent_size if config.moe_latent_size is not None else config.hidden_size
        )
        self.head_dim = routed_width // self.moe_num_heads
        total_experts = not_none(config.num_moe_experts)
        if total_experts % self.moe_num_heads != 0:
            raise ValueError(
                f"num_moe_experts ({total_experts}) must be divisible by "
                f"moe_num_heads ({self.moe_num_heads})."
            )
        self.experts_per_head = total_experts // self.moe_num_heads
        self.hp_group = hp_group
        self.hp_size = utils.get_pg_size(hp_group) if hp_group is not None else 1
        self.hp_rank = utils.get_pg_rank(hp_group) if hp_group is not None else 0
        self.local_heads = self.moe_num_heads // self.hp_size
        self.hp_slice_experts = self.local_heads * self.experts_per_head
        self.expert_start = self.hp_rank * self.hp_slice_experts
        self.expert_end = self.expert_start + self.hp_slice_experts

        router_init_config = replace(
            config,
            hidden_size=self.head_dim,
            moe_latent_size=None,
            moe_use_norm_before_up_proj=False,
        )
        super().__init__(
            config=router_init_config,
            pg_collection=pg_collection,
            is_mtp_layer=is_mtp_layer,
            hash_moe_layer_threshold=hash_moe_layer_threshold,
        )
        self._dispatcher_config = dispatcher_config or router_init_config

    def _dense_route_indices_dtype(self) -> Optional[torch.dtype]:
        """Match the active inner ``token_dispatcher``'s expected route-index dtype."""
        d_cfg = self._dispatcher_config
        if d_cfg.moe_megakernel_backend is not None:
            return None
        fused_dense_routing = (
            d_cfg.moe_token_dispatcher_type == "flex"
            and d_cfg.moe_expert_capacity_factor is None
            and d_cfg.moe_router_fusion
            and fused_topk_with_score_function_supports_topk_indices
            and not self.is_hash_layer
            and self.routing_type != "sinkhorn"
        )
        backend = d_cfg.moe_flex_dispatcher_backend
        if d_cfg.moe_virtual_expert_load_balance:
            return torch.int64
        if fused_dense_routing and backend in COMPACT_ROUTE_PROBS_FLEX_BACKENDS:
            return torch.int64
        if (
            fused_dense_routing
            and backend == "hybridep"
            and d_cfg.moe_hybridep_routing_map_mode == "indices"
            and HAVE_HYBRIDEP_DENSE_ROUTING
            and self.expt_tp_group.size() * self.hp_slice_experts <= _HYBRIDEP_INT16_EXPERT_LIMIT
        ):
            return torch.int16
        return None

    def _compact_route_probs(self, dense_output: bool) -> bool:
        """Whether dense top-k indices carry compact ``[num_tokens, topk]`` probabilities."""
        d_cfg = self._dispatcher_config
        return dense_output and (
            d_cfg.moe_virtual_expert_load_balance
            or d_cfg.moe_flex_dispatcher_backend in COMPACT_ROUTE_PROBS_FLEX_BACKENDS
        )

    def gating(self, input: torch.Tensor) -> torch.Tensor:
        """Compute per-head router logits ``[num_head_tokens, 1, experts_per_head]``."""
        if input.is_cuda and self.weight.device.type == "cpu":
            self.weight.data = self.weight.data.to(device=input.device)
        if input.is_cuda and self.bias is not None and self.bias.device.type == "cpu":
            self.bias.data = self.bias.data.to(device=input.device)

        router_dtype = input.dtype
        if self.config.moe_router_dtype == "fp32":
            router_dtype = torch.float32
        elif self.config.moe_router_dtype == "fp64":
            router_dtype = torch.float64

        weight_slice = self.weight[self.expert_start : self.expert_end]
        bias_slice = (
            self.bias[self.expert_start : self.expert_end] if self.bias is not None else None
        )

        if self.local_heads == 1:
            return router_gating_linear(input, weight_slice, bias_slice, router_dtype)

        num_tokens = input.numel() // self.head_dim
        local_rows = num_tokens // self.local_heads
        heads_in = input.reshape(self.local_heads, local_rows, self.head_dim).to(dtype=router_dtype)
        heads_w = weight_slice.view(self.local_heads, self.experts_per_head, self.head_dim).to(
            dtype=router_dtype
        )
        logits = torch.bmm(heads_in, heads_w.transpose(1, 2))
        if bias_slice is not None:
            logits = logits + bias_slice.view(self.local_heads, 1, self.experts_per_head).to(
                dtype=router_dtype
            )
        return logits.reshape(num_tokens, 1, self.experts_per_head)

    def _accumulate_slice_expert_bias_counts(
        self, routing_map: torch.Tensor, flat_mask: Optional[torch.Tensor]
    ) -> None:
        """Accumulate local-slice counts into ``local_tokens_per_expert``."""
        if not (self.enable_expert_bias and torch.is_grad_enabled() and self.training):
            return
        if self.frozen_expert_bias or self.local_tokens_per_expert is None:
            return
        with torch.no_grad():
            if self.local_tokens_per_expert.device != routing_map.device:
                self.local_tokens_per_expert = self.local_tokens_per_expert.to(
                    device=routing_map.device
                )
            target_slice = self.local_tokens_per_expert[self.expert_start : self.expert_end]
            use_dense_indices = routing_map.dtype != torch.bool
            if use_dense_indices:
                expert_indices = routing_map.reshape(-1).to(torch.long)
                token_counts = torch.ones_like(expert_indices, dtype=target_slice.dtype)
                if flat_mask is not None:
                    valid = (~flat_mask).unsqueeze(-1).expand(-1, routing_map.shape[-1])
                    token_counts = token_counts * valid.reshape(-1).to(token_counts.dtype)
                invalid_routes = expert_indices < 0
                expert_indices = expert_indices.masked_fill(invalid_routes, 0)
                token_counts = token_counts.masked_fill(invalid_routes, 0)
                if torch.are_deterministic_algorithms_enabled():
                    target_slice.index_add_(0, expert_indices, token_counts)
                else:
                    target_slice.scatter_add_(0, expert_indices, token_counts)
            else:
                masked_map = (
                    routing_map & (~flat_mask).unsqueeze(-1)
                    if flat_mask is not None
                    else routing_map
                )
                target_slice += masked_map.sum(dim=0)

    def _route_multiple_local_heads(
        self,
        logits_2d: torch.Tensor,
        bias_slice: Optional[torch.Tensor],
        *,
        fused: bool,
        dense_output: bool,
        topk_indices_dtype: Optional[torch.dtype],
        compact_probs_flag: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Route ``[local_heads * local_rows, experts_per_head]`` and offset indices per head."""
        num_tokens = logits_2d.shape[0]
        local_rows = num_tokens // self.local_heads

        if bias_slice is None:
            can_fuse_dense = fused and fused_topk_with_score_function_supports_topk_indices
            topk_buf = (
                torch.empty((num_tokens, self.topk), dtype=torch.int64, device=logits_2d.device)
                if can_fuse_dense
                else None
            )
            compact_probs, local_indices = topk_routing_with_score_function(
                logits_2d,
                self.topk,
                use_pre_softmax=self.config.moe_router_pre_softmax,
                num_groups=self.config.moe_router_num_groups,
                group_topk=self.config.moe_router_group_topk,
                scaling_factor=self.config.moe_router_topk_scaling_factor,
                score_function=self.score_function,
                expert_bias=None,
                fused=can_fuse_dense,
                router_replay=self.router_replay,
                topk_indices=topk_buf,
                dense_output=True,
            )
        elif (
            self.score_function == "sigmoid"
            and self.config.moe_router_num_groups is None
            and self.router_replay is None
        ):
            logits_3d = logits_2d.view(self.local_heads, local_rows, self.experts_per_head).float()
            scores = torch.sigmoid(logits_3d)
            biased = scores + bias_slice.view(self.local_heads, 1, self.experts_per_head).float()
            local_indices = biased.topk(self.topk, dim=-1).indices
            top_scores = scores.gather(-1, local_indices)
            if self.topk > 1:
                top_scores = top_scores / (top_scores.sum(dim=-1, keepdim=True) + 1e-20)
            if self.config.moe_router_topk_scaling_factor:
                top_scores = top_scores * self.config.moe_router_topk_scaling_factor
            compact_probs = top_scores.to(dtype=logits_2d.dtype).reshape(num_tokens, self.topk)
            local_indices = local_indices.reshape(num_tokens, self.topk)
        else:
            can_fuse_dense = fused and fused_topk_with_score_function_supports_topk_indices
            logits_3d = logits_2d.view(self.local_heads, local_rows, self.experts_per_head)
            bias_2d = bias_slice.view(self.local_heads, self.experts_per_head)
            probs_parts: list[torch.Tensor] = []
            idx_parts: list[torch.Tensor] = []
            for h_idx in range(self.local_heads):
                topk_buf = (
                    torch.empty((local_rows, self.topk), dtype=torch.int64, device=logits_2d.device)
                    if can_fuse_dense
                    else None
                )
                p_h, idx_h = topk_routing_with_score_function(
                    logits_3d[h_idx],
                    self.topk,
                    use_pre_softmax=self.config.moe_router_pre_softmax,
                    num_groups=self.config.moe_router_num_groups,
                    group_topk=self.config.moe_router_group_topk,
                    scaling_factor=self.config.moe_router_topk_scaling_factor,
                    score_function=self.score_function,
                    expert_bias=bias_2d[h_idx],
                    fused=can_fuse_dense,
                    router_replay=self.router_replay,
                    topk_indices=topk_buf,
                    dense_output=True,
                )
                probs_parts.append(p_h)
                idx_parts.append(idx_h)
            compact_probs = torch.cat(probs_parts, dim=0)
            local_indices = torch.cat(idx_parts, dim=0)

        head_offsets = (
            torch.arange(self.local_heads, device=logits_2d.device, dtype=local_indices.dtype)[
                :, None, None
            ]
            * self.experts_per_head
        )
        hp_indices = (
            local_indices.view(self.local_heads, local_rows, self.topk) + head_offsets
        ).reshape(num_tokens, self.topk)

        if dense_output:
            assert topk_indices_dtype is not None
            routing_map = hp_indices.to(dtype=topk_indices_dtype)
            probs = (
                compact_probs
                if compact_probs_flag
                else _scatter_probs_only(compact_probs, hp_indices, self.hp_slice_experts)
            )
            return probs, routing_map
        return _scatter_probs_and_bool_map(compact_probs, hp_indices, self.hp_slice_experts)

    def routing(
        self,
        logits: torch.Tensor,
        padding_mask: Optional[torch.Tensor] = None,
        input_ids: Optional[torch.Tensor] = None,
        packed_seq_params: Optional[PackedSeqParams] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Route per-head logits into ``hp_slice_experts`` for the active ``MoETokenDispatcher``."""
        del input_ids
        logits_2d = logits.view(-1, self.experts_per_head)
        num_tokens = logits_2d.shape[0]
        flat_mask = padding_mask.reshape(-1) if padding_mask is not None else None

        logits_2d = self.apply_z_loss(logits_2d, padding_mask=flat_mask)

        topk_indices_dtype = self._dense_route_indices_dtype()
        dense_output = topk_indices_dtype is not None
        compact_probs_flag = self._compact_route_probs(dense_output)

        if num_tokens == 0:
            zero_grad_anchor = logits_2d.sum() * 0.0
            prob_width = self.topk if compact_probs_flag else self.hp_slice_experts
            probs = logits_2d.new_zeros((0, prob_width)) + zero_grad_anchor
            if dense_output:
                assert topk_indices_dtype is not None
                routing_map = torch.empty(
                    (0, self.topk), dtype=topk_indices_dtype, device=logits.device
                )
            else:
                routing_map = torch.zeros(
                    (0, self.hp_slice_experts), dtype=torch.bool, device=logits.device
                )
            return probs, routing_map

        bias_slice = None
        if self.expert_bias is not None:
            if self.expert_bias.device != logits_2d.device:
                self.expert_bias.data = self.expert_bias.data.to(device=logits_2d.device)
            bias_slice = self.expert_bias[self.expert_start : self.expert_end]

        fused = (
            self.config.moe_router_fusion
            and logits_2d.is_cuda
            and HAVE_TE
            and (not dense_output or fused_topk_with_score_function_supports_topk_indices)
        )

        if self.local_heads == 1:
            if self.routing_type == "sinkhorn":
                probs, routing_map = self.sinkhorn_load_balancing(logits_2d)
            else:
                topk_indices = (
                    torch.empty(
                        (num_tokens, self.topk), dtype=topk_indices_dtype, device=logits_2d.device
                    )
                    if dense_output and fused
                    else None
                )
                probs, routing_map = topk_routing_with_score_function(
                    logits_2d,
                    self.topk,
                    use_pre_softmax=self.config.moe_router_pre_softmax,
                    num_groups=self.config.moe_router_num_groups,
                    group_topk=self.config.moe_router_group_topk,
                    scaling_factor=self.config.moe_router_topk_scaling_factor,
                    score_function=self.score_function,
                    expert_bias=bias_slice,
                    fused=fused,
                    router_replay=self.router_replay,
                    topk_indices=topk_indices,
                    dense_output=dense_output and not fused,
                )
                if fused and compact_probs_flag:
                    probs = probs.gather(1, routing_map.long())
        else:
            probs, routing_map = self._route_multiple_local_heads(
                logits_2d,
                bias_slice,
                fused=fused,
                dense_output=dense_output,
                topk_indices_dtype=topk_indices_dtype,
                compact_probs_flag=compact_probs_flag,
            )

        if self.config.moe_expert_capacity_factor is not None:
            probs, routing_map = apply_router_token_dropping(
                probs,
                routing_map,
                router_topk=self.topk,
                capacity_factor=self.config.moe_expert_capacity_factor,
                drop_policy=self.config.moe_token_drop_policy,
                pad_to_capacity=self.config.moe_pad_expert_input_to_capacity,
            )

        aux_loss_coeff = self.get_aux_loss_coeff("aux_loss")
        if (
            self.training
            and torch.is_grad_enabled()
            and not self.is_hash_layer
            and aux_loss_coeff > 0
        ):
            routing_map_aux, scores_aux = compute_routing_scores_for_aux_loss(
                logits_2d,
                self.topk,
                self.score_function,
                fused=self.config.moe_router_aux_loss_fusion,
                padding_mask=flat_mask,
            )
            aux_groups = self._get_aux_loss_groups(packed_seq_params)
            global_tokens_per_expert, local_num_tokens, total_num_tokens = (
                get_tokens_per_expert_and_token_count(
                    routing_map=routing_map_aux,
                    reduce_group=aux_groups.loss_reduce_groups,
                    topk=self.topk,
                    with_padding_mask=flat_mask is not None,
                    num_local_tokens=scores_aux.shape[0],
                )
            )
            aux_loss = switch_load_balancing_loss_func(
                probs=scores_aux,
                tokens_per_expert=global_tokens_per_expert,
                total_num_tokens=total_num_tokens,
                topk=self.topk,
                num_experts=self.experts_per_head,
                moe_aux_loss_coeff=aux_loss_coeff,
                fused=self.config.moe_router_aux_loss_fusion,
                deterministic=self.config.deterministic_mode,
            )
            probs = self.attach_and_log_load_balancing_loss(
                probs,
                aux_loss_coeff,
                aux_loss,
                "load_balancing_loss",
                aux_groups.metric_reduce_group,
                avg_group=aux_groups.metric_avg_group,
                needs_dp_avg=aux_groups.metric_needs_dp_avg,
                valid_token_count=local_num_tokens,
                aux_loss_logging_reduce_groups=aux_groups.metric_pre_reduce_groups,
                aux_loss_scale_reduce_groups=aux_groups.loss_reduce_groups,
                aux_loss_scale_num_tokens=total_num_tokens,
            )

        self._accumulate_slice_expert_bias_counts(routing_map, flat_mask)
        return probs, routing_map
