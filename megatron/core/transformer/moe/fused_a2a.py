# Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.
# Portions of this code are from DeepSeek DeepEP project
# Copyright (c) 2025 DeepSeek
# Licensed under the MIT License - https://github.com/deepseek-ai/DeepEP/blob/main/LICENSE

import inspect
from typing import Callable, Optional

from megatron.core.fusions.fused_hybridep_local_combine import (
    fused_hybridep_local_combine_probs,
    fused_hybridep_local_row_id_map,
)
from megatron.core.fusions.fused_hybridep_row_to_token import (
    hybridep_local_gather_rows,
    hybridep_local_row_to_token,
)
from megatron.core.parallel_state import TeardownStage, register_model_parallel_teardown
from megatron.core.utils import internal_api

try:
    from deep_ep.utils import EventHandle, EventOverlap
except ImportError:
    try:
        from deep_ep import EventHandle, EventOverlap
    except ImportError:
        EventHandle = None
        EventOverlap = None

try:
    from deep_ep import Buffer

    HAVE_DEEP_EP = True
except ImportError:
    HAVE_DEEP_EP = False

try:
    from deep_ep import ElasticBuffer

    HAVE_DEEP_EP_V2 = True
except ImportError:
    HAVE_DEEP_EP_V2 = False

import torch

_buffer = None
_elastic_buffer = None


def get_hidden_bytes(x: torch.Tensor) -> int:
    """Calculate the number of hidden bytes for a tensor.

    Args:
        x (torch.Tensor): Input tensor

    Returns:
        int: Number of hidden bytes
    """
    return x.size(1) * max(x.element_size(), 2)


def get_buffer(group: torch.distributed.ProcessGroup, hidden_bytes: int):
    """Get or create a buffer for all-to-all communication.

    Args:
        group (torch.distributed.ProcessGroup): Process group for communication
        hidden_bytes (int): Number of hidden bytes needed

    Returns:
        Buffer: Communication buffer
    """
    global _buffer
    num_nvl_bytes, num_rdma_bytes = 0, 0
    for config in (
        Buffer.get_dispatch_config(group.size()),
        Buffer.get_combine_config(group.size()),
    ):
        # Split long line for PEP8 compliance
        num_nvl_bytes = max(
            config.get_nvl_buffer_size_hint(hidden_bytes, group.size()), num_nvl_bytes
        )
        num_rdma_bytes = max(
            config.get_rdma_buffer_size_hint(hidden_bytes, group.size()), num_rdma_bytes
        )

    # Allocate buffer if not existed or not enough buffer
    # NOTES: the adaptive routing configuration of the network **must be off**
    if (
        _buffer is None
        or _buffer.group != group
        or _buffer.num_nvl_bytes < num_nvl_bytes
        or _buffer.num_rdma_bytes < num_rdma_bytes
    ):
        _buffer = Buffer(group, num_nvl_bytes, num_rdma_bytes)
    return _buffer


def get_elastic_buffer(
    group: torch.distributed.ProcessGroup, num_max_tokens_per_rank: int, hidden: int, num_topk: int
):
    """Get or create a DeepEP v2 elastic buffer for all-to-all communication."""
    global _elastic_buffer

    if _elastic_buffer is None or _elastic_buffer.group != group:
        # Initialize the NCCL communicator before DeepEP reads _comm_ptr() in
        # get_buffer_size_hint(); a fresh group's pointer may still be null.
        torch.distributed.all_reduce(torch.zeros(1, device="cuda"), group=group)

    num_bytes = ElasticBuffer.get_buffer_size_hint(
        group, num_max_tokens_per_rank=num_max_tokens_per_rank, hidden=hidden, num_topk=num_topk
    )

    if (
        _elastic_buffer is None
        or _elastic_buffer.group != group
        or _elastic_buffer.num_bytes < num_bytes
        or _elastic_buffer.num_max_tokens_per_rank < num_max_tokens_per_rank
    ):
        _elastic_buffer = ElasticBuffer(
            group,
            num_bytes=num_bytes,
            num_max_tokens_per_rank=num_max_tokens_per_rank,
            hidden=hidden,
            num_topk=num_topk,
            deterministic=True,
        )
    return _elastic_buffer


class FusedDispatch(torch.autograd.Function):
    """Fused dispatch operation for MoE routing combining computation and communication."""

    @staticmethod
    def forward(
        ctx,
        x,
        token_indices,
        token_probs,
        num_experts,
        group,
        async_finish=False,
        allocate_on_comm_stream=False,
    ):
        """Forward pass of fused dispatch."""
        previous_event = None
        if async_finish:
            previous_event = EventOverlap(EventHandle())
        # Calculate layout before actual dispatch
        buffer = get_buffer(group, get_hidden_bytes(x))
        (
            num_tokens_per_rank,
            num_tokens_per_rdma_rank,
            num_tokens_per_expert,
            is_token_in_rank,
            event,
        ) = buffer.get_dispatch_layout(
            token_indices,
            num_experts,
            previous_event=previous_event,
            async_finish=async_finish,
            allocate_on_comm_stream=allocate_on_comm_stream,
        )

        # Do MoE dispatch
        # NOTES: the CPU will wait for GPU's signal to arrive,
        # so this is not compatible with CUDA graph
        (
            recv_x,
            recv_token_indices,
            recv_token_probs,
            num_recv_tokens_per_expert_list,
            handle,
            after_event_overlap,
        ) = buffer.dispatch(
            x,
            topk_idx=token_indices,
            topk_weights=token_probs,  # DeepEP only supports float32 probs
            num_tokens_per_rank=num_tokens_per_rank,
            num_tokens_per_rdma_rank=num_tokens_per_rdma_rank,
            is_token_in_rank=is_token_in_rank,
            num_tokens_per_expert=num_tokens_per_expert,
            previous_event=event,  # wait in deepep::intra/inter_dispatch
            async_finish=async_finish,
            allocate_on_comm_stream=allocate_on_comm_stream,
        )

        # Make sure current stream is synchronized
        if async_finish:
            after_event_overlap.current_stream_wait()

        # Save for backward
        ctx.group = group
        ctx.handle = handle
        ctx.async_finish = async_finish
        ctx.allocate_on_comm_stream = allocate_on_comm_stream
        tokens_per_expert = torch.tensor(num_recv_tokens_per_expert_list)

        return (recv_x, recv_token_indices, recv_token_probs, tokens_per_expert, handle)

    @staticmethod
    def backward(
        ctx, grad_output, grad_token_indices, grad_token_probs, grad_tokens_per_expert, grad_handle
    ):
        """Backward pass of fused dispatch."""
        buffer = get_buffer(ctx.group, get_hidden_bytes(grad_output))
        handle = ctx.handle
        previous_event = None
        if ctx.async_finish:
            previous_event = EventOverlap(EventHandle())
        grad_x, grad_token_probs, after_event = buffer.combine(
            grad_output.contiguous(),
            handle,
            topk_weights=grad_token_probs.float(),
            previous_event=previous_event,
            async_finish=ctx.async_finish,
            allocate_on_comm_stream=ctx.allocate_on_comm_stream,
        )
        # Make sure current stream is synchronized
        if ctx.async_finish:
            after_event.current_stream_wait()
        return grad_x, None, grad_token_probs, None, None, None, None


class FusedCombine(torch.autograd.Function):
    """Fused combine operation for MoE output combining computation and communication."""

    @staticmethod
    def forward(ctx, x, group, handle, async_finish=False, allocate_on_comm_stream=False):
        """Forward pass of fused combine."""
        previous_event = None
        if async_finish:
            previous_event = EventOverlap(EventHandle())
        buffer = get_buffer(group, get_hidden_bytes(x))
        combined_x, _, after_event = buffer.combine(
            x,
            handle=handle,
            async_finish=async_finish,
            previous_event=previous_event,
            allocate_on_comm_stream=allocate_on_comm_stream,
        )
        # Make sure current stream is synchronized
        if async_finish:
            after_event.current_stream_wait()

        ctx.handle = handle
        ctx.group = group
        ctx.async_finish = async_finish
        ctx.allocate_on_comm_stream = allocate_on_comm_stream
        return combined_x, None

    @staticmethod
    def backward(ctx, grad_output, previous_event=None):
        """Backward pass of fused combine."""
        previous_event = None
        if ctx.async_finish:
            previous_event = EventOverlap(EventHandle())
        buffer = get_buffer(ctx.group, get_hidden_bytes(grad_output))
        grad_x, _, _, _, _, after_event = buffer.dispatch(
            grad_output.contiguous(),
            handle=ctx.handle,
            previous_event=previous_event,
            async_finish=ctx.async_finish,
            allocate_on_comm_stream=ctx.allocate_on_comm_stream,
        )
        # Make sure current stream is synchronized
        if ctx.async_finish:
            after_event.current_stream_wait()
        return grad_x, None, None, None, None


if HAVE_DEEP_EP:

    def fused_dispatch(
        x,
        token_indices,
        token_probs,
        num_experts,
        group,
        async_finish=False,
        allocate_on_comm_stream=False,
    ):
        """Perform fused dispatch operation if deep_ep is available.

        Args:
            x: Input tensor [num_tokens, hidden_size]
            token_indices: Token routing indices [num_tokens, topk]
            token_probs: Token routing probabilities [num_tokens, topk]
            num_experts: Number of experts
            group: Process group
            previous_event: Previous CUDA event

        Returns:
            Result of FusedDispatch
        """
        return FusedDispatch.apply(
            x.contiguous(),
            token_indices,
            token_probs,
            num_experts,
            group,
            async_finish,
            allocate_on_comm_stream,
        )

    def fused_combine(x, group, handle, async_finish=False, allocate_on_comm_stream=False):
        """Perform fused combine operation if deep_ep is available.

        Args:
            x: Input tensor
            group: Process group
            handle: Communication handle
            previous_event: Previous CUDA event

        Returns:
            Result of FusedCombine
        """
        return FusedCombine.apply(x, group, handle, async_finish, allocate_on_comm_stream)

    def set_deepep_num_sms(num_sms):
        """Sets the number of SMs to use for DeepEP"""
        Buffer.set_num_sms(num_sms)

else:
    fused_dispatch = None
    fused_combine = None
    set_deepep_num_sms = None


class DeepepV2Dispatch(torch.autograd.Function):
    """Dispatch operation using the DeepEP v2 ElasticBuffer backend."""

    @staticmethod
    def forward(
        ctx,
        buffer,
        x,
        token_indices,
        token_probs,
        num_experts,
        num_max_tokens_per_rank,
        expert_alignment,
        num_sms,
        async_finish=False,
        allocate_on_comm_stream=False,
    ):
        """Forward pass of dispatch using the DeepEP v2 ElasticBuffer backend."""
        # Capture the current stream for the communication stream to wait on when
        # DeepEP v2 allocates output tensors on the communication stream.
        previous_event = buffer.capture() if async_finish and allocate_on_comm_stream else None
        # Process the dispatch and keep the handle for the subsequent combine call.
        recv_x, recv_token_indices, recv_token_probs, handle, event = buffer.dispatch(
            x,
            topk_idx=token_indices,
            topk_weights=token_probs,
            num_experts=num_experts,
            num_max_tokens_per_rank=num_max_tokens_per_rank,
            expert_alignment=expert_alignment,
            num_sms=num_sms,
            previous_event=previous_event,
            async_with_compute_stream=async_finish,
            allocate_on_comm_stream=allocate_on_comm_stream,
        )

        if async_finish:
            event.current_stream_wait()

        ctx.buffer = buffer
        ctx.handle = handle
        ctx.num_sms = handle.num_sms
        ctx.async_finish = async_finish
        ctx.allocate_on_comm_stream = allocate_on_comm_stream
        tokens_per_expert = torch.tensor(handle.num_recv_tokens_per_expert_list)

        return (recv_x, recv_token_indices, recv_token_probs, tokens_per_expert, handle)

    @staticmethod
    def backward(
        ctx, grad_output, grad_token_indices, grad_token_probs, grad_tokens_per_expert, grad_handle
    ):
        """Backward pass of dispatch using the DeepEP v2 ElasticBuffer backend."""
        # Queue input conversions before recording the event that DeepEP waits on.
        grad_output = grad_output.contiguous()
        grad_token_probs = grad_token_probs.float()
        # The backward pass of dispatch is a combine over the dispatch handle.
        previous_event = (
            ctx.buffer.capture() if ctx.async_finish and ctx.allocate_on_comm_stream else None
        )
        grad_x, grad_token_probs, event = ctx.buffer.combine(
            grad_output,
            handle=ctx.handle,
            topk_weights=grad_token_probs,
            num_sms=ctx.num_sms,
            previous_event=previous_event,
            async_with_compute_stream=ctx.async_finish,
            allocate_on_comm_stream=ctx.allocate_on_comm_stream,
        )
        if ctx.async_finish:
            event.current_stream_wait()
        return None, grad_x, None, grad_token_probs, None, None, None, None, None, None


class DeepepV2Combine(torch.autograd.Function):
    """DeepEP v2 elastic combine with autograd support."""

    @staticmethod
    def forward(ctx, buffer, x, handle, num_sms, async_finish=False, allocate_on_comm_stream=False):
        """Forward pass of DeepEP v2 elastic combine."""
        previous_event = buffer.capture() if async_finish and allocate_on_comm_stream else None
        combined_x, combined_token_probs, event = buffer.combine(
            x,
            handle=handle,
            num_sms=num_sms,
            previous_event=previous_event,
            async_with_compute_stream=async_finish,
            allocate_on_comm_stream=allocate_on_comm_stream,
        )
        if async_finish:
            event.current_stream_wait()

        ctx.buffer = buffer
        ctx.handle = handle
        ctx.num_sms = handle.num_sms if num_sms == 0 else num_sms
        ctx.async_finish = async_finish
        ctx.allocate_on_comm_stream = allocate_on_comm_stream
        return combined_x, combined_token_probs

    @staticmethod
    def backward(ctx, grad_output, grad_combined_token_probs):
        """Backward pass of DeepEP v2 elastic combine."""
        # The communication stream must wait for the contiguous copy as well.
        grad_output = grad_output.contiguous()
        previous_event = (
            ctx.buffer.capture() if ctx.async_finish and ctx.allocate_on_comm_stream else None
        )
        grad_x, _, _, _, event = ctx.buffer.dispatch(
            grad_output,
            handle=ctx.handle,
            num_sms=ctx.num_sms,
            previous_event=previous_event,
            async_with_compute_stream=ctx.async_finish,
            allocate_on_comm_stream=ctx.allocate_on_comm_stream,
        )
        if ctx.async_finish:
            event.current_stream_wait()
        return None, grad_x, None, None, None, None


if HAVE_DEEP_EP_V2:

    def deepepv2_dispatch(
        buffer,
        x,
        token_indices,
        token_probs,
        num_experts,
        num_max_tokens_per_rank,
        expert_alignment=1,
        num_sms=0,
        async_finish=False,
        allocate_on_comm_stream=False,
    ):
        """Perform dispatch using the DeepEP v2 ElasticBuffer backend.

        Args:
            buffer (ElasticBuffer):
                DeepEP v2 buffer used for all-to-all communication.
            x (torch.Tensor):
                Input hidden states to dispatch.
            token_indices (torch.Tensor):
                Top-k expert indices for each token.
            token_probs (torch.Tensor):
                Top-k routing probabilities for each token.
            num_experts (int):
                Total number of experts across the communication group.
            num_max_tokens_per_rank (int):
                Maximum number of input tokens on each rank.
            expert_alignment (int):
                Alignment applied to per-expert token counts.
            num_sms (int):
                Number of SMs used by the dispatch API.
            async_finish (bool):
                Whether to use asynchronous communication completion.
            allocate_on_comm_stream (bool):
                Whether to allocate DeepEP output buffers on the communication stream.
        """
        return DeepepV2Dispatch.apply(
            buffer,
            x.contiguous(),
            token_indices,
            token_probs,
            num_experts,
            num_max_tokens_per_rank,
            expert_alignment,
            num_sms,
            async_finish,
            allocate_on_comm_stream,
        )

    def deepepv2_combine(
        buffer, x, handle, num_sms=0, async_finish=False, allocate_on_comm_stream=False
    ):
        """Perform DeepEP v2 elastic combine."""
        return DeepepV2Combine.apply(
            buffer, x.contiguous(), handle, num_sms, async_finish, allocate_on_comm_stream
        )

else:
    deepepv2_dispatch = None
    deepepv2_combine = None


def _has_parameter(function: Callable, parameter: str) -> bool:
    """Return whether a callable exposes a named parameter."""
    try:
        return parameter in inspect.signature(function).parameters
    except (TypeError, ValueError):
        return False


try:
    from deep_ep import HybridEPBuffer

    HAVE_HYBRIDEP = True
    # HybridEP accepts dense [num_tokens, topk] expert ids (topk_idx) when its config carries a
    # topk field; older builds only take the bool [num_tokens, num_experts] routing map.
    try:
        import hybrid_ep_cpp

        HAVE_HYBRIDEP_DENSE_ROUTING = hasattr(hybrid_ep_cpp.HybridEpConfigInstance(), "topk")
    except (ImportError, AttributeError, TypeError, ValueError):
        HAVE_HYBRIDEP_DENSE_ROUTING = False
except ImportError:
    HAVE_HYBRIDEP = False
    HAVE_HYBRIDEP_DENSE_ROUTING = False

_hybrid_ep_buffer = None


# HybridEP dispatch/combine kernels use 64-token chunks for their public APIs.
HYBRIDEP_TOKEN_ALIGNMENT = 64

try:
    # The local (single-rank) HybridEP combine sums the expert rows with TE's mask-map unpermute.
    from transformer_engine.pytorch.permutation import moe_unpermute as te_moe_unpermute

    HAVE_TE_MOE_UNPERMUTE = True
except ImportError:
    te_moe_unpermute = None
    HAVE_TE_MOE_UNPERMUTE = False

# TE's unpermute that also adds a residual (moe_hybridep_ep1_fused_residual_add).
HAVE_TE_MOE_UNPERMUTE_RESIDUAL = HAVE_TE_MOE_UNPERMUTE and _has_parameter(
    te_moe_unpermute, "residual"
)


def _have_ep1_quantized_dispatch() -> bool:
    """Whether moe_hybridep_ep1_quantized_dispatch can run: TE's group_quantize with a row_index
    gather (and splits_to_offsets), and the HybridEPBuffer metadata-preprocessing methods that
    HybridEPLocalQuantizedDispatch calls instead of dispatch_with_permute."""
    if not HAVE_HYBRIDEP:
        return False
    try:
        import transformer_engine_torch as tex
    except ImportError:
        return False
    group_quantize = getattr(tex, "group_quantize", None)
    if group_quantize is None or "row_index" not in (group_quantize.__doc__ or ""):
        return False
    return hasattr(tex, "splits_to_offsets") and all(
        hasattr(HybridEPBuffer, name)
        for name in (
            "_prepare_routing_data",
            "_resolve_token_slots",
            "_pad_routing_rows",
            "update_template_config",
        )
    )


# moe_hybridep_ep1_quantized_dispatch: TE row-gather group_quantize and HybridEP's metadata APIs.
HAVE_EP1_QUANTIZED_DISPATCH = _have_ep1_quantized_dispatch()


def hybrid_ep_local_row_id_map(handle) -> torch.Tensor:
    """Build TE's mask-map ``row_id_map`` from the handle of a single-rank HybridEP dispatch.

    In a HybridEP group of one rank, ``combine_with_unpermute`` is a local reduction. For dense
    token ``d``, HybridEP's unpermute kernel sums the permuted rows ``dense_to_expert_map[d, e]``
    (``-1`` = not routed) in fp32, in ascending local expert order, starting from +0, and rounds
    once to bf16. Its combine kernel then adds that row to a +0 fp32 accumulator for every token
    ``t`` with ``rdma_to_attn_map[t]`` set, reading dense row ``sparse_to_dense_map[t, 0]``, and
    writes zeros for the other tokens.

    The returned map has TE's layout ``[num_token_slots, 2 * E + 1]``: per token, the first
    ``n`` entries are its source rows, entries ``[E, E + n)`` their local expert ids and the last
    entry is ``n``. The sources are listed in ascending expert order, so TE's unpermute, which
    accumulates in fp32 in map order from +0, reproduces HybridEP's sum bit for bit.

    Args:
        handle (tuple): The 12-entry handle returned by ``HybridEPBuffer.dispatch_with_permute``.

    Returns:
        torch.Tensor: int32 ``row_id_map`` of shape ``[num_token_slots, 2 * E + 1]``.
    """
    return fused_hybridep_local_row_id_map(
        sparse_to_dense_map=handle[0],
        rdma_to_attn_map=handle[1],
        dense_to_expert_map=handle[6],
        num_tokens=handle[8],
    )


def hybrid_ep_local_combine(hidden, probs, handle, row_id_map, residual=None):
    """``HybridEPBuffer.combine_with_unpermute`` of a single-rank group, computed locally.

    Bitwise equal to HybridEP's result: the rows are summed by TE's unpermute in HybridEP's
    order (see ``hybrid_ep_local_row_id_map``), and the probabilities are gathered back to
    ``[tokens, E]`` with the +0 that HybridEP's combine kernel adds (it turns a -0 into +0).

    With ``residual``, the combined rows come back as ``residual + combined`` from the same TE
    kernel, bitwise equal to adding the residual afterwards: each combined row is rounded to bf16
    first, as HybridEP's combine output is, then added to the residual in fp32 and rounded again.

    Args:
        hidden (torch.Tensor): Permuted rows ``[num_permuted_tokens, H]`` (bf16). After a padded
            dispatch (``_LocalPaddedHandle``) the rows may be wider; only their first
            ``handle.hidden_size`` columns are combined.
        probs (torch.Tensor, optional): Permuted probabilities ``[num_permuted_tokens]`` (fp32).
        handle (tuple): The handle of the matching dispatch.
        row_id_map (torch.Tensor): ``hybrid_ep_local_row_id_map(handle)``.
        residual (torch.Tensor, optional): ``[num_valid_tokens, H]`` tensor with the dtype of
            ``hidden``, added to the combined rows (only without ``probs``: the MoE combine).

    Returns:
        Tuple of the combined rows ``[num_valid_tokens, H]`` (plus ``residual`` if given) and the
        combined probabilities ``[num_valid_tokens, E]`` (None without ``probs``).
    """
    num_token_slots, num_valid_tokens = handle[8], handle[10]
    hidden_size = getattr(handle, "hidden_size", None)
    if hidden_size is not None and hidden.size(1) != hidden_size:
        # moe_expert_width_pad_multiple: the expert rows are wider than the tokens. Only their
        # logical columns are combined: TE's unpermute reads the rows of the strided view.
        hidden = hidden.narrow(1, 0, hidden_size)
    if residual is not None:
        assert probs is None, "the residual is only added in the MoE combine (no probs)"
        if residual.shape != (num_valid_tokens, hidden.size(1)):
            raise ValueError(
                f"residual has shape {tuple(residual.shape)}, expected the combine output's "
                f"{(num_valid_tokens, hidden.size(1))}"
            )
        if hidden.size(0) == 0:
            # Nothing was dispatched: the combined rows are +0.
            return residual + torch.zeros_like(residual), None
        # The first num_valid_tokens rows of the map: the narrowed combine output.
        combined_hidden = te_moe_unpermute(
            hidden, row_id_map, restore_shape=tuple(residual.shape), residual=residual
        )
        return combined_hidden, None
    if hidden.size(0) == 0:
        # Nothing was dispatched: every token row is +0 (TE's unpermute returns its empty input).
        combined_hidden = hidden.new_zeros((num_token_slots, hidden.size(1)))
    else:
        combined_hidden = te_moe_unpermute(
            hidden, row_id_map, restore_shape=(num_token_slots, hidden.size(1))
        )
    combined_probs = None
    if probs is not None:
        combined_probs = fused_hybridep_local_combine_probs(
            probs, handle[0], handle[1], handle[6], num_token_slots
        )
    if num_valid_tokens != num_token_slots:
        combined_hidden = combined_hidden.narrow(0, 0, num_valid_tokens)
        if combined_probs is not None:
            combined_probs = combined_probs.narrow(0, 0, num_valid_tokens)
    return combined_hidden, combined_probs


def init_hybrid_ep_buffer(
    group: torch.distributed.ProcessGroup,
    hidden_dim: int,
    num_tokens: int,
    num_local_experts: int,
    num_sms_dispatch_api: Optional[int] = None,
    num_sms_combine_api: Optional[int] = None,
    num_blocks_permute: Optional[int] = None,
    num_blocks_unpermute: Optional[int] = None,
    fp8_dispatch: bool = False,
    num_sms_preprocessing_api: Optional[int] = None,
) -> None:
    '''
    Initialize the HybridEP buffer, including buffer allocation and metadata
    initialization.

    If a runtime dispatch/combine requires a larger buffer than the one
    initialized, the buffer will be reallocated at runtime,
    incuring extra run-time overhead.

    Args:
        group (torch.distributed.ProcessGroup):
            Process group for HybridEP all-to-all communication.
        hidden_dim (int):
            Hidden dimension of the input tensor.
        num_tokens (int):
            Maximum token count of the input tensor.
        num_local_experts (int):
            Number of local experts.
        num_sms_dispatch_api (Optional[int]):
            Number of SMs used by the dispatch API.
        num_sms_combine_api (Optional[int]):
            Number of SMs used by the combine API.
        num_blocks_permute (Optional[int]):
            Number of blocks used by the permute part.
        num_blocks_unpermute (Optional[int]):
            Number of blocks used by the unpermute part.
        fp8_dispatch (bool):
            Whether to use FP8 communication during the dispatch phase.
        num_sms_preprocessing_api (Optional[int]):
            Number of SMs used by the preprocessing (metadata scan) kernel.
    '''
    assert not fp8_dispatch, "HybridEP dispatcher does not support fp8 dispatch now"
    global _hybrid_ep_buffer
    kwargs = {}
    if num_sms_dispatch_api is not None:
        kwargs['num_sms_dispatch_api'] = num_sms_dispatch_api
    if num_sms_combine_api is not None:
        kwargs['num_sms_combine_api'] = num_sms_combine_api
    if num_blocks_permute is not None:
        kwargs['num_blocks_permute'] = num_blocks_permute
    if num_blocks_unpermute is not None:
        kwargs['num_blocks_unpermute'] = num_blocks_unpermute
    if num_sms_preprocessing_api is not None:
        kwargs['num_sms_preprocessing_api'] = num_sms_preprocessing_api
    # HybridEP's custom allgather gives up after ~20 s if a rank is late and continues with that
    # rank's routing rows from the previous dispatch, silently corrupting it. Use NCCL instead.
    if 'enable_custom_allgather' in inspect.signature(HybridEPBuffer.__init__).parameters:
        kwargs['enable_custom_allgather'] = False
    _hybrid_ep_buffer = HybridEPBuffer(
        group=group,
        hidden_dim=hidden_dim,
        max_num_of_tokens_per_rank=num_tokens,
        num_local_experts=num_local_experts,
        use_fp8=fp8_dispatch,
        **kwargs,
    )


def reset_hybrid_ep_buffer():
    '''
    Reset the HybridEP buffer
    '''
    global _hybrid_ep_buffer
    _hybrid_ep_buffer = None


def reset_fused_a2a_buffers() -> None:
    """Drop every module-global buffer bound to a process group (DeepEP and HybridEP).

    Destructors can synchronize CUDA work and rendezvous with expert-parallel peers.
    All participating ranks must finish their communication and release the buffers
    together. Aborting torch process groups does not abort these libraries' transports.
    """
    global _buffer, _elastic_buffer
    _buffer = None
    _elastic_buffer = None
    reset_hybrid_ep_buffer()


class HybridEPDispatch(torch.autograd.Function):
    '''
    Fused dispatch operation for permute + dispatch a2a + permute using the HybridEP backend
    '''

    @staticmethod
    def forward(
        ctx,
        x,
        routing_map,
        probs,
        group,
        num_local_experts,
        num_sms_dispatch_api=None,
        num_sms_combine_api=None,
        num_blocks_permute=None,
        num_blocks_unpermute=None,
        fused=False,
        num_permuted_tokens=None,
        pad_multiple=None,
        num_sms_preprocessing_api=108,
        topk_idx=None,
        num_of_experts=None,
        local_combine=False,
    ):
        '''
        Forward pass of fused dispatch of the HybridEP backend
        '''
        if fused or num_blocks_permute is not None or num_blocks_unpermute is not None:
            import warnings

            if not _has_parameter(HybridEPBuffer.dispatch_with_permute, 'fuse_permute_dispatch'):
                warnings.warn(
                    "Current DeepEP version does not support fused permute dispatch or "
                    "num_blocks_permute/num_blocks_unpermute. Falling back to unfused "
                    "HybridEP dispatch.",
                    UserWarning,
                    stacklevel=2,
                )
                fused = False
                num_blocks_permute = None
                num_blocks_unpermute = None

        if _hybrid_ep_buffer is None or _hybrid_ep_buffer.group != group:
            num_tokens, hidden_dim = x.shape[-2:]
            fp8_dispatch = False  # Currently, we do not support fp8 dispatch
            init_hybrid_ep_buffer(
                group,
                hidden_dim,
                num_tokens,
                num_local_experts,
                num_sms_dispatch_api,
                num_sms_combine_api,
                num_blocks_permute,
                num_blocks_unpermute,
                fp8_dispatch,
                num_sms_preprocessing_api,
            )
        # If we provide the num_permuted_tokens, we do not need to use sync to
        # wait for the data in pinned memory ready
        non_blocking = num_permuted_tokens is not None
        use_dense = topk_idx is not None and HAVE_HYBRIDEP_DENSE_ROUTING
        if use_dense:
            assert num_of_experts is not None, "num_of_experts is required for dense routing"
            dispatch_kwargs = {"topk_idx": topk_idx, "num_of_experts": num_of_experts}
        else:
            assert (
                routing_map is not None
            ), "routing_map is required when dense HybridEP routing is unavailable"
            dispatch_kwargs = {"routing_map": routing_map}

        (
            dispatched_hidden,
            dispatched_probs,
            dispatched_scaling_factor,
            tokens_per_expert,
            handle,
        ) = _hybrid_ep_buffer.dispatch_with_permute(
            hidden=x,
            probs=probs,
            scaling_factor=None,
            num_of_experts_per_rank=num_local_experts,
            pad_multiple=pad_multiple,
            num_permuted_tokens=num_permuted_tokens,
            non_blocking=non_blocking,
            **({"fuse_permute_dispatch": fused} if fused else {}),
            **dispatch_kwargs,
        )

        ctx.handle = handle
        ctx.pad_multiple = pad_multiple
        ctx.fused = fused
        ctx.row_id_map = None
        outputs = (
            dispatched_hidden,
            dispatched_probs,
            dispatched_scaling_factor,
            tokens_per_expert,
            handle,
        )
        if not local_combine:
            return outputs
        # Single-rank group: the combines of this dispatch (the backward below and the forward
        # combine, which gets the map as a sixth output) run locally with TE.
        row_id_map = hybrid_ep_local_row_id_map(handle)
        ctx.row_id_map = row_id_map
        ctx.mark_non_differentiable(row_id_map)
        return outputs + (row_id_map,)

    @staticmethod
    def backward(
        ctx,
        grad_x,
        grad_probs,
        grad_scaling_factor,
        grad_tokens_per_expert,
        grad_handle,
        grad_row_id_map=None,
    ):
        '''
        Backward pass of fused dispatch of the HybridEP backend
        '''
        handle = ctx.handle
        if ctx.row_id_map is not None:
            combined_hidden, combined_probs = hybrid_ep_local_combine(
                grad_x, grad_probs, handle, ctx.row_id_map
            )
        else:
            combined_hidden, combined_probs = _hybrid_ep_buffer.combine_with_unpermute(
                hidden=grad_x,
                probs=grad_probs,
                handle=handle,
                pad_multiple=ctx.pad_multiple,
                **({"fuse_unpermute_combine": ctx.fused} if ctx.fused else {}),
            )
        return (
            combined_hidden,
            None,
            combined_probs,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


@internal_api
class HybridEPCombine(torch.autograd.Function):
    '''
    Fused combine operation for permute + combine a2a + permute using the HybridEP backend
    '''

    @staticmethod
    def forward(
        ctx,
        x,
        handle,
        num_permuted_tokens=None,
        pad_multiple=None,
        fused=False,
        row_id_map=None,
        residual=None,
    ):
        '''
        Forward pass of fused combine of the HybridEP backend. With ``residual`` (local combine
        only) it returns ``residual + combine(x)``, bitwise equal to a separate add.
        '''
        ctx.with_residual = residual is not None
        if residual is not None:
            assert row_id_map is not None, "the residual add needs the EP=1 local combine"
            combined_hidden, _ = hybrid_ep_local_combine(
                x, None, handle, row_id_map, residual=residual
            )
        elif row_id_map is not None:
            combined_hidden, _ = hybrid_ep_local_combine(x, None, handle, row_id_map)
        else:
            combined_hidden, _ = _hybrid_ep_buffer.combine_with_unpermute(
                hidden=x,
                handle=handle,
                pad_multiple=pad_multiple,
                **({"fuse_unpermute_combine": fused} if fused else {}),
            )
        ctx.handle = handle
        ctx.pad_multiple = pad_multiple
        ctx.num_permuted_tokens = num_permuted_tokens
        ctx.fused = fused
        return combined_hidden

    @staticmethod
    def backward(ctx, grad_x):
        '''
        Backward pass of fused combine of the HybridEP backend. The residual's gradient is
        ``grad_x`` itself, as the backward of a separate add passes it on.
        '''
        handle = ctx.handle
        # getattr: callers that run this backward with their own ctx (no residual) keep working.
        grad_residual = grad_x if getattr(ctx, "with_residual", False) else None
        if isinstance(handle, _LocalPaddedHandle):
            # EP=1 padded dispatch: gather the gradient rows into the zero-padded expert rows,
            # as the dispatch did for the forward.
            dispatched_hidden = _gather_rows_padded(grad_x, handle)
            return dispatched_hidden, None, None, None, None, None, grad_residual
        if isinstance(handle, _LocalQuantizedHandle) and handle.quantize_combine_grad:
            # EP=1 quantized dispatch: gather the gradient rows straight into the MXFP8 operand
            # of the expert GEMM backward, as the dispatch did for the forward.
            dispatched_hidden = _group_quantize_rows(
                grad_x, handle.row_to_token, handle.tokens_per_expert, columnwise=True
            )
            return dispatched_hidden, None, None, None, None, None, grad_residual
        dispatched_hidden, _, _, _, _ = _hybrid_ep_buffer.dispatch_with_permute(
            hidden=grad_x,
            scaling_factor=None,
            handle=handle,
            pad_multiple=ctx.pad_multiple,
            num_permuted_tokens=ctx.num_permuted_tokens,
            **({"fuse_permute_dispatch": ctx.fused} if ctx.fused else {}),
        )
        return dispatched_hidden, None, None, None, None, None, grad_residual


class _LocalQuantizedHandle(tuple):
    '''
    HybridEP handle of an EP=1 quantized dispatch (HybridEPLocalQuantizedDispatch). It is the
    usual 12-entry handle, so HybridEP's combine accepts it, and it also carries the row_to_token
    map and the padded tokens per expert. With quantize_combine_grad, the combine backward uses them
    to gather the expert-output gradient rows straight into an MXFP8 GroupedTensor.
    '''

    row_to_token: torch.Tensor
    tokens_per_expert: torch.Tensor
    quantize_combine_grad: bool


def _group_quantize_rows(x, row_to_token, tokens_per_expert, columnwise):
    '''
    Gather rows of x through row_to_token (-1: zero row) and quantize them to the MXFP8 operand of
    the TE fused grouped MLP: E4M3, rowwise (+ columnwise), GEMM-swizzled scales, one group per
    local expert. Bitwise equal to tex.group_quantize of the gathered bf16 rows.
    '''
    import transformer_engine_torch as tex
    from transformer_engine.pytorch import DType
    from transformer_engine.pytorch.tensor.mxfp8_tensor import MXFP8Quantizer

    quantizer = MXFP8Quantizer(DType.kFloat8E4M3, rowwise=True, columnwise=columnwise)
    quantizer.optimize_for_gemm = True
    quantizer.internal = False  # a GroupedTensor (a torch.Tensor), so it can flow through autograd
    return tex.group_quantize(
        x.contiguous(),
        quantizer,
        tokens_per_expert.numel(),
        tokens_per_expert,
        tensor_offsets=tex.splits_to_offsets(tokens_per_expert, x.shape[-1]),
        row_index=row_to_token,
    )


def mxfp8_autocast_active() -> bool:
    '''
    Whether Transformer Engine's quantized autocast is active with an MXFP8 recipe, i.e. whether
    the TE expert GEMMs of the running layer consume MXFP8 operands. False for a layer kept in
    bf16 (first_last_layers_bf16) and for a forward outside the FP8 context: their experts expect
    bf16 rows and would otherwise silently dequantize the MXFP8 operand of the quantized dispatch.
    '''
    try:
        from transformer_engine.pytorch.fp8 import FP8GlobalStateManager
    except ImportError:
        return False
    if not FP8GlobalStateManager.is_fp8_enabled():
        return False
    recipe = FP8GlobalStateManager.get_fp8_recipe()
    return recipe is not None and recipe.mxfp8()


def _hybridep_local_metadata(
    x,
    routing_map,
    probs,
    group,
    num_local_experts,
    num_sms_dispatch_api,
    num_sms_combine_api,
    num_blocks_permute,
    num_blocks_unpermute,
    num_permuted_tokens,
    pad_multiple,
    num_sms_preprocessing_api,
    topk_idx,
    num_of_experts,
):
    '''
    The routing metadata of a single-rank (EP=1) HybridEP dispatch without its data movement:
    the same routing-data preparation and metadata preprocessing as
    HybridEPBuffer.dispatch_with_permute(non_blocking=True).

    Returns:
        The 12-entry HybridEP handle, the padded tokens per local expert, the token of every
        permuted row (``row_to_token``, -1 on padding rows) and the permuted probabilities.
    '''
    num_tokens, hidden_dim = x.shape
    if _hybrid_ep_buffer is None or _hybrid_ep_buffer.group != group:
        init_hybrid_ep_buffer(
            group,
            hidden_dim,
            num_tokens,
            num_local_experts,
            num_sms_dispatch_api,
            num_sms_combine_api,
            num_blocks_permute,
            num_blocks_unpermute,
            False,
            num_sms_preprocessing_api,
        )
    buffer = _hybrid_ep_buffer
    use_dense = topk_idx is not None and HAVE_HYBRIDEP_DENSE_ROUTING
    topk, routing_data, probs, _ = buffer._prepare_routing_data(
        topk_idx=topk_idx if use_dense else None,
        topk_weights=None,
        num_of_tokens=num_tokens,
        num_of_experts=num_of_experts if use_dense else None,
        probs=probs,
        routing_map=None if use_dense else routing_map,
        num_of_experts_per_rank=num_local_experts,
    )
    num_of_token_slots = buffer._resolve_token_slots(None, num_tokens)
    routing_data = buffer._pad_routing_rows(routing_data, topk, num_of_token_slots)
    config = buffer.update_template_config(
        hidden_dim=hidden_dim,
        num_of_tokens_per_rank=num_of_token_slots,
        num_local_experts=num_local_experts,
        pad_multiple=pad_multiple,
        fuse_permute_dispatch=False,
        topk=topk,
    )
    handle_impl = buffer.runtime.metadata_preprocessing(
        config=config,
        routing_map=routing_data,
        num_of_tokens_per_rank=num_of_token_slots,
        num_of_valid_tokens=num_tokens,
        num_permuted_tokens=num_permuted_tokens,
        pad_multiple=pad_multiple,
        enable_permute=True,
        fuse_permute_dispatch=False,
        non_blocking=True,
    )
    handle = (
        handle_impl.sparse_to_dense_map,
        handle_impl.rdma_to_attn_map,
        handle_impl.attn_to_rdma_map,
        handle_impl.num_dispatched_tokens_tensor,
        handle_impl.local_expert_routing_map,
        handle_impl.dense_chunk_layout,
        handle_impl.dense_to_expert_map,
        handle_impl.tokens_per_expert,
        handle_impl.num_of_tokens_per_rank,
        handle_impl.config,
        handle_impl.num_of_valid_tokens,
        handle_impl.overflow_flag,
    )
    # Token of every permuted row (-1 on padding), from the handle's maps.
    row_to_token, permuted_probs = hybridep_local_row_to_token(
        handle_impl.sparse_to_dense_map,
        handle_impl.dense_to_expert_map,
        probs.float(),
        num_tokens,
        num_permuted_tokens,
    )
    return handle, handle_impl.padded_tokens_per_expert, row_to_token, permuted_probs


class _LocalPaddedHandle(tuple):
    '''
    HybridEP handle of an EP=1 padded dispatch (HybridEPLocalPaddedDispatch,
    moe_expert_width_pad_multiple): the usual 12-entry handle plus the row_to_token map, the
    logical token width (hidden_size) and the padded width of the expert rows (out_width). The
    local combine reads only the logical columns of the expert rows; its backward gathers the
    gradient rows into zero-padded rows of out_width.
    '''

    row_to_token: torch.Tensor
    hidden_size: int
    out_width: int


def _gather_rows_padded(x, handle):
    '''Gather the token rows of x into the zero-padded permuted rows of a padded handle.'''
    if x.stride(-1) != 1:
        x = x.contiguous()
    return hybridep_local_gather_rows(x, handle.row_to_token, handle.out_width)


@internal_api
class HybridEPLocalPaddedDispatch(torch.autograd.Function):
    '''
    EP=1 HybridEP dispatch into zero-padded expert rows (moe_expert_width_pad_multiple).

    HybridEP's routing metadata as in HybridEPLocalQuantizedDispatch; the routed token rows
    [num_tokens, H] are gathered in one kernel into the permuted expert input
    [num_permuted_tokens, out_width] with zero columns H..out_width and zero padding rows. The
    rows are bitwise HybridEP's permuted rows (zero-padded). The combines of this dispatch run
    locally with TE (moe_hybridep_ep1_local_combine) and read only the logical columns; the
    row_id_map for hybrid_ep_combine is returned as a sixth output.
    '''

    @staticmethod
    def forward(
        ctx,
        x,
        routing_map,
        probs,
        group,
        num_local_experts,
        num_sms_dispatch_api,
        num_sms_combine_api,
        num_blocks_permute,
        num_blocks_unpermute,
        num_permuted_tokens,
        pad_multiple,
        num_sms_preprocessing_api,
        topk_idx,
        num_of_experts,
        out_width,
    ):
        '''
        Forward pass of the EP=1 padded dispatch of the HybridEP backend
        '''
        handle, tokens_per_expert, row_to_token, permuted_probs = _hybridep_local_metadata(
            x,
            routing_map,
            probs,
            group,
            num_local_experts,
            num_sms_dispatch_api,
            num_sms_combine_api,
            num_blocks_permute,
            num_blocks_unpermute,
            num_permuted_tokens,
            pad_multiple,
            num_sms_preprocessing_api,
            topk_idx,
            num_of_experts,
        )
        handle = _LocalPaddedHandle(handle)
        handle.row_to_token = row_to_token
        handle.hidden_size = x.shape[-1]
        handle.out_width = out_width
        dispatched_hidden = _gather_rows_padded(x, handle)
        row_id_map = hybrid_ep_local_row_id_map(handle)
        ctx.handle = handle
        ctx.row_id_map = row_id_map
        ctx.mark_non_differentiable(row_id_map)
        return dispatched_hidden, permuted_probs, None, tokens_per_expert, handle, row_id_map

    @staticmethod
    def backward(
        ctx,
        grad_x,
        grad_probs,
        grad_scaling_factor,
        grad_tokens_per_expert,
        grad_handle,
        grad_row_id_map=None,
    ):
        '''
        Backward pass of the EP=1 padded dispatch: the local combine of the logical columns
        '''
        combined_hidden, combined_probs = hybrid_ep_local_combine(
            grad_x, grad_probs, ctx.handle, ctx.row_id_map
        )
        # One gradient per forward input (15).
        return (combined_hidden, None, combined_probs) + (None,) * 12


@internal_api
class HybridEPLocalQuantizedDispatch(torch.autograd.Function):
    '''
    Single-rank (EP=1) HybridEP dispatch that quantizes while it permutes.

    HybridEP's metadata preprocessing builds the usual handle, so tokens_per_expert, the overflow
    flag, the combine and this function's backward are unchanged. The token rows are not copied
    and permuted in bf16: Transformer Engine's group_quantize gathers them through row_to_token
    and writes the MXFP8 operand of the grouped expert GEMMs (rowwise and, for training,
    columnwise data with GEMM-swizzled scales) in one kernel. The result is bitwise equal to
    quantizing HybridEP's permuted rows, and it is returned as a TE GroupedTensor that the TE
    fused grouped MLP consumes without requantizing. The returned handle (_LocalQuantizedHandle)
    lets the backward of hybrid_ep_combine do the same for the expert-output gradient.
    '''

    @staticmethod
    def forward(
        ctx,
        x,
        routing_map,
        probs,
        group,
        num_local_experts,
        num_sms_dispatch_api,
        num_sms_combine_api,
        num_blocks_permute,
        num_blocks_unpermute,
        num_permuted_tokens,
        pad_multiple,
        num_sms_preprocessing_api,
        topk_idx,
        num_of_experts,
        columnwise,
        quantize_combine_grad,
        local_combine=False,
    ):
        '''
        Forward pass of the EP=1 quantized dispatch of the HybridEP backend
        '''
        handle, tokens_per_expert, row_to_token, permuted_probs = _hybridep_local_metadata(
            x,
            routing_map,
            probs,
            group,
            num_local_experts,
            num_sms_dispatch_api,
            num_sms_combine_api,
            num_blocks_permute,
            num_blocks_unpermute,
            num_permuted_tokens,
            pad_multiple,
            num_sms_preprocessing_api,
            topk_idx,
            num_of_experts,
        )
        dispatched_hidden = _group_quantize_rows(x, row_to_token, tokens_per_expert, columnwise)
        handle = _LocalQuantizedHandle(handle)
        handle.row_to_token = row_to_token
        handle.tokens_per_expert = tokens_per_expert
        handle.quantize_combine_grad = quantize_combine_grad

        ctx.handle = handle
        ctx.pad_multiple = pad_multiple
        ctx.row_id_map = None
        outputs = (dispatched_hidden, permuted_probs, None, tokens_per_expert, handle)
        if not local_combine:
            return outputs
        # moe_hybridep_ep1_local_combine: as in HybridEPDispatch, the combines of this dispatch
        # (the backward below and the forward combine, which gets the map as a sixth output) run
        # locally with TE. The map is built from the same 12-entry HybridEP handle.
        row_id_map = hybrid_ep_local_row_id_map(handle)
        ctx.row_id_map = row_id_map
        ctx.mark_non_differentiable(row_id_map)
        return outputs + (row_id_map,)

    @staticmethod
    def backward(
        ctx,
        grad_x,
        grad_probs,
        grad_scaling_factor,
        grad_tokens_per_expert,
        grad_handle,
        grad_row_id_map=None,
    ):
        '''
        Backward pass of the EP=1 quantized dispatch: the same combine as HybridEPDispatch
        '''
        if ctx.row_id_map is not None:
            combined_hidden, combined_probs = hybrid_ep_local_combine(
                grad_x, grad_probs, ctx.handle, ctx.row_id_map
            )
        else:
            combined_hidden, combined_probs = _hybrid_ep_buffer.combine_with_unpermute(
                hidden=grad_x, probs=grad_probs, handle=ctx.handle, pad_multiple=ctx.pad_multiple
            )
        # One gradient per forward input (17 with local_combine).
        return (combined_hidden, None, combined_probs) + (None,) * 14


if HAVE_HYBRIDEP:

    @internal_api
    def hybrid_ep_dispatch(
        x,
        routing_map,
        probs,
        group,
        num_local_experts,
        num_sms_dispatch_api=None,
        num_sms_combine_api=None,
        num_blocks_permute=None,
        num_blocks_unpermute=None,
        fused=False,
        num_permuted_tokens=None,
        pad_multiple=None,
        num_sms_preprocessing_api=108,
        topk_idx=None,
        num_of_experts=None,
        local_combine=False,
    ):
        '''
        Perform fused dispatch for "permute + dispatch a2a + permute" using the
        HybridEP backend.

        Args:
            x (torch.Tensor):
                Input hidden states to dispatch.
            routing_map (torch.Tensor):
                Map indicating which expert each token is routed to.
            probs (torch.Tensor):
                Routing probabilities for each token-expert pair.
            group (torch.distributed.ProcessGroup):
                Process group used for communication.
            num_local_experts (int):
                Number of local experts.
            num_sms_dispatch_api (Optional[int]):
                Number of SMs used by the dispatch API.
            num_sms_combine_api (Optional[int]):
                Number of SMs used by the combine API.
            num_blocks_permute (Optional[int]):
                Number of blocks used by the permute part.
            num_blocks_unpermute (Optional[int]):
                Number of blocks used by the unpermute part.
            num_permuted_tokens (int):
                Number of tokens after permute. HybridEP uses this to allocate buffers.
                If not provided, HybridEP obtains the size from a GPU tensor,
                which causes a D2H synchronization.
            pad_multiple (int):
                Alignment multiple required for FP8 GEMM. If not provided, no padding
                is performed.
            num_sms_preprocessing_api (int):
                Number of SMs used by the preprocessing (metadata scan) kernel.
            topk_idx (torch.Tensor, optional):
                Dense top-k expert indices with shape [num_tokens, topk].
            num_of_experts (int, optional):
                Total number of experts. Required when topk_idx is provided.
            local_combine (bool):
                The group has a single rank: compute the combine in this dispatch's backward
                locally with TE (bitwise equal to HybridEP's combine) and also return the
                ``row_id_map`` for ``hybrid_ep_combine`` as a sixth output.
        '''
        return HybridEPDispatch.apply(
            x,
            routing_map,
            probs,
            group,
            num_local_experts,
            num_sms_dispatch_api,
            num_sms_combine_api,
            num_blocks_permute,
            num_blocks_unpermute,
            fused,
            num_permuted_tokens,
            pad_multiple,
            num_sms_preprocessing_api,
            topk_idx,
            num_of_experts,
            local_combine,
        )

    @internal_api
    def hybrid_ep_combine(
        x, handle, num_permuted_tokens, pad_multiple, fused=False, row_id_map=None, residual=None
    ):
        '''
        Perform fused combine operation for unpermute + combine a2a + unpermute
        using the HybridEP backend

        args:
            x (torch.Tensor):
                Input hidden states to combine
            handle (EventHandle):
                Communication handle from dispatch operation
            num_permuted_tokens (int): The number of tokens before unpermute. HybridEP uses this
                to allocate buffers. If not provided, HybridEP obtains the size from a GPU tensor,
                which causes a D2H synchronization.
            pad_multiple (int):
                The alignment multiple required for FP8 GEMM. If not provided, no padding
                is performed.
            row_id_map (torch.Tensor, optional):
                The ``row_id_map`` returned by ``hybrid_ep_dispatch(..., local_combine=True)``
                of a single-rank group. If given, the combine runs locally with TE (bitwise equal
                to HybridEP's combine); its backward is HybridEP's dispatch either way.
            residual (torch.Tensor, optional):
                ``[num_tokens, H]`` tensor (the dtype of ``x``) to add to the combined tokens in
                the local combine kernel (requires ``row_id_map``): the result is bitwise equal to
                ``residual + hybrid_ep_combine(...)``, and the residual's gradient is the
                incoming gradient.
        '''
        if residual is None:
            return HybridEPCombine.apply(
                x, handle, num_permuted_tokens, pad_multiple, fused, row_id_map
            )
        if row_id_map is None:
            raise ValueError("hybrid_ep_combine adds a residual only in the EP=1 local combine")
        return HybridEPCombine.apply(
            x, handle, num_permuted_tokens, pad_multiple, fused, row_id_map, residual
        )

    @internal_api
    def hybrid_ep_local_quantized_dispatch(
        x,
        routing_map,
        probs,
        group,
        num_local_experts,
        num_sms_dispatch_api=None,
        num_sms_combine_api=None,
        num_blocks_permute=None,
        num_blocks_unpermute=None,
        fused=False,
        num_permuted_tokens=None,
        pad_multiple=None,
        num_sms_preprocessing_api=108,
        topk_idx=None,
        num_of_experts=None,
        columnwise=True,
        quantize_combine_grad=False,
        local_combine=False,
    ):
        '''
        Single-rank (EP=1) counterpart of hybrid_ep_dispatch that fuses the permutation into the
        MXFP8 quantization of the expert GEMM input (see HybridEPLocalQuantizedDispatch).

        Takes the arguments of hybrid_ep_dispatch (num_blocks_permute and num_blocks_unpermute only
        configure the HybridEP buffer if this call creates it; fused must be False).
        num_permuted_tokens (the static dispatch budget) is required, and pad_multiple must be a
        multiple of 128.

        Args:
            columnwise (bool): Also produce the columnwise MXFP8 copy for the wgrad GEMM.
            quantize_combine_grad (bool): The backward of hybrid_ep_combine with the returned
                handle gathers the gradient rows straight into an MXFP8 GroupedTensor as well
                (requires an expert MLP without fc2 bias, which needs the bf16 gradient).
            local_combine (bool): As in hybrid_ep_dispatch (moe_hybridep_ep1_local_combine): the
                combine in this dispatch's backward runs locally with TE, and the ``row_id_map``
                for ``hybrid_ep_combine`` is returned as a sixth output.

        Returns:
            The tuple of hybrid_ep_dispatch, with the dispatched hidden states as an MXFP8
            Transformer Engine GroupedTensor of shape [num_permuted_tokens, hidden].
        '''
        assert not fused, "The EP=1 quantized dispatch does not fuse the permute into HybridEP"
        assert num_permuted_tokens is not None, "The EP=1 quantized dispatch needs a static budget"
        assert (
            pad_multiple is not None and pad_multiple % 128 == 0
        ), f"The EP=1 quantized dispatch needs 128-row aligned experts, got {pad_multiple}"
        return HybridEPLocalQuantizedDispatch.apply(
            x,
            routing_map,
            probs,
            group,
            num_local_experts,
            num_sms_dispatch_api,
            num_sms_combine_api,
            num_blocks_permute,
            num_blocks_unpermute,
            num_permuted_tokens,
            pad_multiple,
            num_sms_preprocessing_api,
            topk_idx,
            num_of_experts,
            columnwise,
            quantize_combine_grad,
            local_combine,
        )

    @internal_api
    def hybrid_ep_local_padded_dispatch(
        x,
        routing_map,
        probs,
        group,
        num_local_experts,
        num_sms_dispatch_api=None,
        num_sms_combine_api=None,
        num_blocks_permute=None,
        num_blocks_unpermute=None,
        fused=False,
        num_permuted_tokens=None,
        pad_multiple=None,
        num_sms_preprocessing_api=108,
        topk_idx=None,
        num_of_experts=None,
        local_combine=True,
        out_width=None,
    ):
        '''
        Single-rank (EP=1) counterpart of hybrid_ep_dispatch whose permuted rows are
        ``out_width`` wide (moe_expert_width_pad_multiple): the routed token rows are gathered
        straight into zero-padded expert rows (see HybridEPLocalPaddedDispatch).

        Takes the arguments of hybrid_ep_dispatch (fused must be False, local_combine True:
        the combines of a padded dispatch run locally and read the logical columns only).
        num_permuted_tokens (the static dispatch budget) is required.

        Args:
            out_width (int): Width of the permuted rows (>= the token width).

        Returns:
            The six outputs of hybrid_ep_dispatch(..., local_combine=True), the dispatched hidden
            states being ``[num_permuted_tokens, out_width]``.
        '''
        assert not fused, "The EP=1 padded dispatch does not fuse the permute into HybridEP"
        assert local_combine, "The EP=1 padded dispatch requires the local combine"
        assert num_permuted_tokens is not None, "The EP=1 padded dispatch needs a static budget"
        assert out_width is not None and out_width >= x.shape[-1], (x.shape, out_width)
        return HybridEPLocalPaddedDispatch.apply(
            x,
            routing_map,
            probs,
            group,
            num_local_experts,
            num_sms_dispatch_api,
            num_sms_combine_api,
            num_blocks_permute,
            num_blocks_unpermute,
            num_permuted_tokens,
            pad_multiple,
            num_sms_preprocessing_api,
            topk_idx,
            num_of_experts,
            out_width,
        )

else:
    hybrid_ep_dispatch = None
    hybrid_ep_combine = None
    hybrid_ep_local_quantized_dispatch = None
    hybrid_ep_local_padded_dispatch = None


try:
    from transformer_engine.pytorch import ep as te_ep

    HAVE_TE_EP = True
except ImportError:
    HAVE_TE_EP = False


def ensure_nccl_ep_bootstrapped(
    ep_group,
    num_experts,
    max_tokens_per_rank,
    recv_capacity_per_rank,
    hidden_dim,
    num_topk,
    num_sms=0,
    zero_copy=False,
):
    """Initialize the process-wide NCCL EP context once. Idempotent.

    Collective on ``ep_group``: TE's ``ep_bootstrap`` issues a barrier and borrows the
    group's NCCL communicator, so every rank must call this with identical arguments
    before the first dispatch. Reuses TransformerEngine's own one-time flag, so repeated
    calls (e.g. once per MoE layer) are no-ops.

    Args:
        ep_group (torch.distributed.ProcessGroup): The expert-parallel process group.
        num_experts (int): Total experts across ``ep_group`` (global, not per-rank).
        max_tokens_per_rank (int): Upper bound on local input tokens per forward. Must be
            even (NCCL EP requires ``num_tokens_per_rank * inner_dim % 4 == 0``).
        recv_capacity_per_rank (int, optional): Per-rank receive-buffer capacity in tokens. Must
            be ``>= max_tokens_per_rank``. ``None`` selects eager mode, where TE sizes the
            receive buffer per step from the actual received-token count.
        hidden_dim (int): Token hidden size.
        num_topk (int): Per-token top-k over ``ep_group``; sizes NCCL EP's internal buffers.
            This is the same TP-scaled top-k used for the receive-capacity budget, not the
            raw ``moe_router_topk``.
        num_sms (int): SM cap passed to TE as ``max_num_sms`` (0 lets TE/NCCL choose).
    """
    if not HAVE_TE_EP:
        raise RuntimeError(
            "transformer_engine.pytorch.ep is unavailable. The 'ncclep' flex dispatcher backend "
            "requires a TransformerEngine build with NCCL EP support (NVTE_BUILD_WITH_NCCL_EP=1)."
        )
    if is_nccl_ep_bootstrapped():  # reuse TE's own one-time guard; no parallel state to drift
        return
    te_ep.ep_bootstrap(
        ep_group,
        num_experts=num_experts,
        max_tokens_per_rank=max_tokens_per_rank,
        recv_capacity_per_rank=recv_capacity_per_rank,
        hidden_dim=hidden_dim,
        num_topk=num_topk,
        max_num_sms=num_sms,
        zero_copy=zero_copy,
        drop_on_overflow=recv_capacity_per_rank is not None,
    )


def is_nccl_ep_bootstrapped() -> bool:
    """Whether TE's process-wide NCCL EP context is live. is_ep_bootstrapped is TE 3321."""
    if not HAVE_TE_EP:
        return False
    if hasattr(te_ep, "is_ep_bootstrapped"):
        return te_ep.is_ep_bootstrapped()
    return te_ep._BOOTSTRAPPED


def nccl_ep_finalize():
    """Tear down the NCCL EP context. Idempotent; safe when never bootstrapped.

    Releases the borrowed NCCL communicator and must run before the process group is
    destroyed.
    """
    if HAVE_TE_EP:
        te_ep.ep_finalize()


# Teardown runs these in reverse order: finalize NCCL EP, then drop the DeepEP and
# HybridEP buffers.
register_model_parallel_teardown(TeardownStage.RELEASE_COMMUNICATION, reset_fused_a2a_buffers)
register_model_parallel_teardown(TeardownStage.RELEASE_COMMUNICATION, nccl_ep_finalize)


if HAVE_TE_EP:

    def alloc_ep_symm_buffer(shape, dtype, ep_group):
        """Allocate one persistent NCCL symm-mem buffer (per-buffer collective rendezvous). mcore's
        zero-copy buffers are all persistent and non-pool; the symm mem-pool is used only by TE for
        the per-call recv buffers it recycles."""
        return te_ep.symm_mem_alloc(shape, dtype, ep_group)

    # Whether this TE build supports quantized EP dispatch/combine payloads.
    _TE_EP_BUFFER_HAS_QUANT_RECIPE = (
        "dispatch_fwd_quant_recipe" in inspect.signature(te_ep.EpBuffer).parameters
    )

    def new_nccl_ep_buffer(
        top_k,
        max_tokens_per_rank,
        recv_capacity_per_rank,
        hidden_dim,
        num_local_experts,
        alignment=0,
        dispatch_fwd_quant_recipe=None,
        combine_bwd_quant_recipe=None,
    ):
        """Build a fresh TE EpBuffer for one dispatch/combine pair.

        The buffer owns handle_mem (the routing table dispatch writes and combine reads); a new one
        is built per dispatch and dropped after combine. Payload symm buffers are not owned here —
        they are caller-supplied to dispatch/combine or allocated on the fly by TE.

        dispatch_fwd_quant_recipe / combine_bwd_quant_recipe (TE Recipe, optional): quantize the
        dispatch forward payload / combine backward gradient over the wire,
        the corresponding output is returned as a per-expert GroupedTensor.
        """
        quant_kwargs = {}
        if dispatch_fwd_quant_recipe is not None or combine_bwd_quant_recipe is not None:
            if not _TE_EP_BUFFER_HAS_QUANT_RECIPE:
                raise RuntimeError(
                    "Quantized NCCL EP dispatch/combine payloads require a TransformerEngine "
                    "build with EpBuffer quant-recipe support "
                    "(dispatch_fwd_quant_recipe / combine_bwd_quant_recipe)."
                )
            quant_kwargs = dict(
                dispatch_fwd_quant_recipe=dispatch_fwd_quant_recipe,
                combine_bwd_quant_recipe=combine_bwd_quant_recipe,
            )
        return te_ep.EpBuffer(
            top_k=top_k,
            max_tokens_per_rank=max_tokens_per_rank,
            recv_capacity_per_rank=recv_capacity_per_rank,
            hidden_dim=hidden_dim,
            num_local_experts=num_local_experts,
            alignment=alignment,
            **quant_kwargs,
        )

    def nccl_ep_dispatch(
        buffer, tokens, topk_idx, topk_weights, recv_tokens=None, recv_topk_weights=None
    ):
        """Autograd-aware prepare + dispatch via TransformerEngine NCCL EP.

        Args:
            buffer (te_ep.EpBuffer): The TE EP buffer for this dispatch.
            tokens (torch.Tensor): Local input tokens ``[num_local_tokens, hidden]``
                (leading dims flattened by TE), ``payload_dtype``.
            topk_idx (torch.Tensor): ``int64`` ``[num_local_tokens, top_k]`` global expert
                ids per token.
            topk_weights (torch.Tensor): ``float32`` ``[num_local_tokens, top_k]`` weights.
            recv_tokens, recv_topk_weights (torch.Tensor, optional): caller-owned symm dispatch
                recv buffers (fp8 zero-copy). Left None, TE allocates them (bf16 zero-copy: symm
                mem-pool; normal: plain).

        Returns:
            tuple: ``(recv_tokens, tokens_per_expert, dispatched_probs)``:
              * ``recv_tokens``: packed received tokens ``[recv_rows, hidden]``, grouped by local
                expert (no separate compaction step). ``recv_rows`` is
                ``recv_capacity_per_rank``, or this step's received-token count in eager mode.
              * ``tokens_per_expert``: ``int64`` ``[num_local_experts]`` device tensor of
                received counts per local expert (feeds grouped GEMM as group sizes;
                alignment-padded, == actual when ``alignment=0``).
              * ``dispatched_probs``: ``float32`` ``[recv_rows]`` per-slot
                weights; apply them in the expert MLP (combine is called unweighted).

            ``tokens_per_expert`` is non-differentiable.
        """
        recv_tokens, dispatched_probs, tokens_per_expert = te_ep.ep_dispatch(
            buffer,
            tokens,
            topk_idx,
            topk_weights,
            recv_tokens=recv_tokens,
            recv_topk_weights=recv_topk_weights,
        )
        return recv_tokens, tokens_per_expert, dispatched_probs

    def nccl_ep_combine(buffer, expert_out, num_local_tokens=None, grad_out=None):
        """Autograd-aware combine via TransformerEngine NCCL EP (no scatter step).

        Args:
            buffer (te_ep.EpBuffer): The TE EP buffer for this combine.
            expert_out (torch.Tensor): Expert outputs ``[recv_rows, hidden]`` (the row count
                ``nccl_ep_dispatch`` returned), already weighted.
            num_local_tokens (int): Rows of the result (local token count for this
                forward). When None, TE uses ``buffer.max_tokens_per_rank``.
            grad_out (torch.Tensor, optional): caller-owned symm buffer the backward scatters the
                expert_out grad into (zero-copy). Left None, TE allocates it (bf16: symm mem-pool;
                normal: plain).

        Returns:
            torch.Tensor: ``[num_local_tokens, hidden]`` combined output, in local token
            order.
        """
        return te_ep.ep_combine(
            buffer, expert_out, num_local_tokens=num_local_tokens, grad_out=grad_out
        )

else:
    alloc_ep_symm_buffer = None
    new_nccl_ep_buffer = None
    nccl_ep_dispatch = None
    nccl_ep_combine = None
