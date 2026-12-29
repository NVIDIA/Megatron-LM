# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import logging
import warnings
from abc import ABC, abstractmethod
from typing import Callable, List, Optional, Tuple

import torch

from megatron.core import utils
from megatron.core.config import is_experimental_enabled
from megatron.core.fp8_utils import get_fp8_recipe_for_a2a
from megatron.core.fusions.fused_indices_converter import fused_indices_to_multihot
from megatron.core.fusions.fused_pad_routing_map import fused_pad_routing_map
from megatron.core.jit import jit_fuser
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.parallel_state import TeardownStage, register_model_parallel_teardown
from megatron.core.tensor_parallel import (
    all_to_all,
    gather_from_sequence_parallel_region,
    reduce_scatter_to_sequence_parallel_region,
)
from megatron.core.transformer.enums import CudaGraphModule
from megatron.core.transformer.moe.fused_a2a import (
    HAVE_HYBRIDEP_DENSE_ROUTING,
    HYBRIDEP_TOKEN_ALIGNMENT,
    alloc_ep_symm_buffer,
    deepepv2_combine,
    deepepv2_dispatch,
    ensure_nccl_ep_bootstrapped,
    fused_combine,
    fused_dispatch,
    get_elastic_buffer,
    hybrid_ep_combine,
    hybrid_ep_dispatch,
    is_nccl_ep_bootstrapped,
    nccl_ep_combine,
    nccl_ep_dispatch,
    nccl_ep_finalize,
    new_nccl_ep_buffer,
    set_deepep_num_sms,
)
from megatron.core.transformer.moe.moe_utils import (
    COMPACT_ROUTE_PROBS_FLEX_BACKENDS,
    ProcessGroupCollection,
    get_align_size_for_quantization,
    get_capacity,
    pad_routing_map,
    permute,
    sort_chunks_by_idxs,
    unpermute,
)
from megatron.core.transformer.moe.shared_experts import SharedExpertMLP
from megatron.core.transformer.moe.virtual_expert_load_balancer import VirtualExpertLoadBalancer
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.utils import maybe_move_tensor_to_cpu

logger = logging.getLogger(__name__)

_HYBRIDEP_INT16_EXPERT_LIMIT = 1 << 15

""" We use the following notation throughout this file:
     H: hidden size
     B: micro batch size
     S: sequence length
     TP: tensor model parallel size
     EP: expert model parallel size
     num_local_tokens: S/TP*B
     num_global_tokens: num_local_tokens*TP*EP
"""


def _record_current_stream(*tensors: Optional[torch.Tensor]) -> None:
    """Keep CUDA tensors alive until the work already queued on the current stream has used them.

    Routing tensors are allocated on the compute stream, but under the EP A2A overlap schedule the
    combine reads them on the communication stream; releasing their last reference there without
    ``record_stream`` hands the storage back to the compute stream while the read is in flight.
    On the allocating stream this is a no-op.
    """
    stream = torch.cuda.current_stream()
    for tensor in tensors:
        if isinstance(tensor, torch.Tensor) and tensor.is_cuda:
            tensor.record_stream(stream)


class MoETokenDispatcher:
    """
    MoE Token Dispatcher
    """

    def __init__(
        self, config: TransformerConfig, pg_collection: Optional[ProcessGroupCollection] = None
    ) -> None:
        """
        Initialize the MoE Token Dispatcher.

        Args:
            config (TransformerConfig): Configuration for the MoE layer.
            pg_collection (ProcessGroupCollection, optional): Process groups for MoE operations.
        """
        self.config = config
        self.shared_experts: Optional[SharedExpertMLP] = None
        # Whether to use NCCL stream for A2A communication, otherwise default stream is used.
        self.use_nccl_stream = False  # Will be set to True when shared_experts is set.

        self.ep_group = pg_collection.ep
        # use pg_collection.expt_tp_group as tensor parallel group in this module.
        self.tp_group = pg_collection.expt_tp
        self.tp_ep_group = pg_collection.tp_ep

        self.tp_size = utils.get_pg_size(self.tp_group)
        self.tp_rank = utils.get_pg_rank(self.tp_group)
        self.ep_size = utils.get_pg_size(self.ep_group)
        self.ep_rank = utils.get_pg_rank(self.ep_group)

        # Attributes that need to be captured in cudagraph. These attributes are returned
        # as cudagraph outputs when the cuda_graph_modules contains moe_preprocess.
        self.cudagraph_attrs = []

    def get_cudagraph_attr(self, attr_name: str):
        """Resolve a cudagraph attribute path, including nested attributes."""
        attr = self
        for name in attr_name.split('.'):
            attr = getattr(attr, name, None)
            if attr is None:
                return None
        return attr

    def set_cudagraph_attr(self, attr_name: str, value) -> None:
        """Assign to a cudagraph attribute path, including nested attributes."""
        hier_attr_name = attr_name.split('.')
        attr = self
        for name in hier_attr_name[:-1]:
            attr = getattr(attr, name)
        setattr(attr, hier_attr_name[-1], value)

    def reset_transient_forward_state(self) -> None:
        """Release the transient per-forward routing state held on the dispatcher
        (probs / routing map / permutation mappings, etc.).

        Used by the EP A2A overlap full recompute path: the backward-time replay re-runs
        ``dispatch_preprocess`` and repopulates all of it, so freeing it here only
        reduces the metadata retained across the forward->backward gap. The base
        implementation is a no-op; dispatchers that cache such state override it.
        """

    @abstractmethod
    def dispatch_preprocess(
        self, tokens: torch.Tensor, routing_map: torch.Tensor, probs: torch.Tensor
    ):
        """Prepares tokens for dispatch without inter-device communication.

        This method should handle all local computations like tensor rearrangement and
        metadata extraction before the main communication step.

        Note:
            Try to avoid any communication here to enable optimal computation-communication
            overlapping when enabling communication overlap, since communications in the
            same stream runs sequentially and may get exposed.

        Args:
            tokens (torch.Tensor): Input tokens.
            routing_map (torch.Tensor): Token to expert mapping tensor.
            probs (torch.Tensor): The routing probability tensor, [num_tokens, num_experts].

        Returns:
            A tuple of preprocessed tokens and probabilities.
        """
        raise NotImplementedError("dispatch_preprocess function not implemented.")

    @abstractmethod
    def token_dispatch(self, hidden_states: torch.Tensor, probs: torch.Tensor):
        """Dispatches tokens to expert devices using communication.

        This method performs the main communication (e.g., All-to-All) to send
        tokens to the devices where their assigned experts reside.

        Args:
            hidden_states (torch.Tensor): Preprocessed hidden states to be dispatched.
            probs (torch.Tensor): Preprocessed probabilities for each token-expert pair.

        Returns:
            A tuple of dispatched tokens and probabilities.
        """
        raise NotImplementedError("token_dispatch function not implemented.")

    @abstractmethod
    def dispatch_postprocess(self, hidden_states: torch.Tensor, probs: torch.Tensor):
        """Performs local processing after token dispatch communication.

        This method handles post-communication tasks like token reordering and
        preparing metadata for the expert forward pass.

        Note:
            Try to avoid any communication here to enable optimal computation-communication
            overlapping when enabling communication overlap, since communications in the
            same stream runs sequentially and may get exposed.

        Args:
            hidden_states (torch.Tensor): Dispatched hidden states.
            probs (torch.Tensor): Dispatched probabilities.

        Returns:
            A tuple containing the permuted tokens for experts, the number of
            tokens per expert, and the permuted probabilities.
        """
        raise NotImplementedError("dispatch_postprocess function not implemented.")

    @abstractmethod
    def combine_preprocess(self, hidden_states):
        """Prepares expert outputs for the combine step.

        This method performs local computations on expert outputs before the
        communication step for combining them.

        Note:
            Try to avoid any communication here to enable optimal computation-communication
            overlapping when enabling communication overlap, since communications in the
            same stream runs sequentially and may get exposed.

        Args:
            hidden_states (torch.Tensor): The output tensor from the experts.

        Returns:
            The preprocessed expert output.
        """
        raise NotImplementedError("combine_preprocess function not implemented.")

    @abstractmethod
    def token_combine(self, hidden_states):
        """Combines expert outputs across devices using communication.

        This method aggregates expert outputs from different devices via
        communication (e.g., All-to-All or Reduce-Scatter).

        Args:
            hidden_states (torch.Tensor): Preprocessed output from experts.

        Returns:
            The combined expert outputs.
        """
        raise NotImplementedError("token_combine function not implemented.")

    @abstractmethod
    def combine_postprocess(self, hidden_states):
        """Performs local processing after token combine.

        This method handles post-communication tasks like unpermuting and
        reshaping to restore the original tensor structure.

        Note:
            Try to avoid any communication here to enable optimal computation-communication
            overlapping when enabling communication overlap, since communications in the
            same stream runs sequentially and may get exposed.

        Args:
            hidden_states (torch.Tensor): Combined hidden states from token combination

        Returns:
            The final output tensor.
        """
        raise NotImplementedError("combine_postprocess function not implemented.")

    def wrap_layer_input(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Attach dispatcher-specific work to the MoE layer input."""
        return hidden_states

    def finalize_layer_output(self, output: torch.Tensor) -> torch.Tensor:
        """Attach dispatcher-specific work to the MoE layer output."""
        return output

    def set_shared_experts(self, shared_experts):
        """Set shared expert to the dispatcher."""
        assert self.config.moe_shared_expert_overlap
        self.shared_experts = shared_experts
        self.use_nccl_stream = True

    def get_expert_zero_copy_buffers(self):
        """Buffers the experts should write their output / grad input into, if any.

        Returns:
            A ``(output_buffer, grad_input_buffer)`` tuple. ``(None, None)`` unless the
            dispatcher supports zero-copy, in which case the experts write straight into
            the communication buffers instead of into fresh allocations.
        """
        return None, None


class MoEAllGatherTokenDispatcher(MoETokenDispatcher):
    """
    AllGather Based Token dispatcher.
    Note that this allgather spans the communication domain of TP*EP:
    """

    def __init__(
        self,
        num_local_experts: int,
        local_expert_indices: List[int],
        config: TransformerConfig,
        pg_collection: Optional[ProcessGroupCollection] = None,
    ) -> None:
        """Initialize the AllGather based token dispatcher.

        Args:
            num_local_experts (int): Number of local experts.
            local_expert_indices (List[int]): Indices of local experts.
            config (TransformerConfig): Configuration for the MoE layer.
            pg_collection (ProcessGroupCollection, optional): Process groups for MoE operations.
        """
        super().__init__(config=config, pg_collection=pg_collection)
        self.num_local_experts = num_local_experts
        assert self.num_local_experts > 0, "Expected at least one expert"
        self.local_expert_indices = local_expert_indices
        assert len(self.local_expert_indices) > 0, "Expected at least one local expert index"
        self.router_topk = config.moe_router_topk
        self.add_bias = config.add_bias_linear

        # self.global_local_map: 2D tensor. A mask of mapping between global and local tokens where
        # each element is True if it's between the local_expert_indices. Only useful when cross
        # device token permutation is enabled and **AllGahter** is performed.
        self.global_local_map = None

        # Attributes that need to be captured in cudagraph. These attributes are returned
        # as cudagraph outputs when the cuda_graph_modules contains moe_preprocess.
        self.cudagraph_attrs = ['routing_map']

    def dispatch_preprocess(
        self, hidden_states: torch.Tensor, routing_map: torch.Tensor, probs: torch.Tensor
    ):
        """Reshapes hidden states and caches the routing map."""
        self.hidden_shape = hidden_states.shape
        # [S/TP, B, H] -> [S*B/TP, H]
        hidden_states = hidden_states.view(-1, self.hidden_shape[-1])
        self.routing_map = routing_map
        return hidden_states, probs

    def token_dispatch(self, hidden_states, probs):
        """Gathers tokens from all TP*EP ranks using AllGather."""

        # Permute the tokens across the expert parallel devices.
        if self.tp_size > 1 or self.ep_size > 1:
            ## local_indices calculation
            with torch.no_grad():
                # [num_local_tokens, num_experts] -> [num_global_tokens, num_experts], where:
                #     num_local_tokens=(S/TP)*B, num_global_tokens=S*B*EP
                self.routing_map = gather_from_sequence_parallel_region(
                    self.routing_map, group=self.tp_ep_group
                )

            ## local_probs calculation
            # max_prob: [S/TP*B, num_experts] -> global_probs: [S*B*EP, num_experts]
            probs = gather_from_sequence_parallel_region(probs, group=self.tp_ep_group)
            # Note that this allgather spans the communication domain of TP*EP.
            #  [(S/TP)*B, H] -> [((S/TP)*B)*(TP*EP), H] = [S*B*EP, H]
            hidden_states = gather_from_sequence_parallel_region(
                hidden_states, group=self.tp_ep_group, use_global_buffer=True
            )

        return hidden_states, probs

    def dispatch_postprocess(self, hidden_states, probs):
        """After gathering in token_dispatch, this method identifies tokens for local experts and
        permutes them for expert processing.
        """
        self.hidden_shape_before_permute = hidden_states.shape

        # The routing map and probs that for local experts.
        self.local_map = self.routing_map[
            :, self.local_expert_indices[0] : self.local_expert_indices[-1] + 1
        ].contiguous()
        # probs of global token assignment to local experts.
        self.local_probs = probs[
            :, self.local_expert_indices[0] : self.local_expert_indices[-1] + 1
        ].contiguous()

        tokens_per_expert = self.local_map.sum(dim=0).long().cpu()

        permuted_local_hidden_states, _, self.reversed_local_input_permutation_mapping, _, _ = (
            permute(
                hidden_states,
                self.local_map,
                num_out_tokens=tokens_per_expert.sum().item(),
                fused=self.config.moe_permute_fusion,
            )
        )

        self.local_probs = self.local_probs.T.contiguous().masked_select(
            self.local_map.T.contiguous()
        )
        self.routing_map = None
        return permuted_local_hidden_states, tokens_per_expert, self.local_probs

    def combine_preprocess(self, hidden_states):
        """
        Reverses token permutation to restore original ordering before reduction operations.

        This method unpermutes the expert outputs using the cached permutation mapping
        from the dispatch phase. The unpermutation operation restores tokens to their
        original sequence positions, preparing them for the subsequent reduction scatter
        operation that will aggregate results across ranks.
        """
        unpermuted_local_hidden = unpermute(
            hidden_states,
            self.reversed_local_input_permutation_mapping,
            restore_shape=self.hidden_shape_before_permute,
            routing_map=self.local_map,
            fused=self.config.moe_permute_fusion,
        )
        return unpermuted_local_hidden

    def token_combine(self, hidden_states):
        """Combines expert outputs using Reduce-Scatter.

        This method performs the ReduceScatter communication operation to collect expert
        outputs from their processing ranks and redistribute tokens back to the ranks that
        originally held them. This completes the expert processing
        communication pattern and prepares tokens for final unpermutation.
        """
        # Unpermute the tokens across ranks.
        if self.tp_size > 1 or self.ep_size > 1:
            hidden_states = reduce_scatter_to_sequence_parallel_region(
                hidden_states.to(self.local_probs.dtype), group=self.tp_ep_group
            ).to(hidden_states.dtype)
        return hidden_states

    def combine_postprocess(self, hidden_states):
        """Restores the original tensor shape."""
        return hidden_states.view(self.hidden_shape)


class MoEAlltoAllTokenDispatcher(MoETokenDispatcher):
    """
    AlltoAll-based token dispatcher.

    The workflow of AlltoAll token dispatcher is as follows:
    (1) preprocess: calculate necessary metadata for communication and permute
    (2) dispatch process: permute tokens
    (3) token dispatch: A2A(EP)
    (4) dispatch postprocess: AG(TP)->sort_chunk(if num_local_experts>1)
    (5) combine preprocess: sort_chunk(if num_local_experts>1)->RS(TP)
    (6) token combine: A2A(EP)
    (7) combine postprocess: unpermute tokens
    """

    # DtoH copies are performed on this stream for overlapping with the main stream.
    cuda_dtoh_stream = None

    def __init__(
        self,
        num_local_experts: int,
        local_expert_indices: List[int],
        config: TransformerConfig,
        pg_collection: Optional[ProcessGroupCollection] = None,
    ) -> None:
        """
        Initialize the AlltoAll token dispatcher.

        Args:
            num_local_experts (int): Number of local experts on the current device.
            local_expert_indices (List[int]): Indices of local experts on the current device.
            config (TransformerConfig): Configuration for the transformer model.
            pg_collection (ProcessGroupCollection, optional): Process groups for MoE operations.
        """
        super().__init__(config=config, pg_collection=pg_collection)
        self.num_local_experts = num_local_experts
        assert config.num_moe_experts is not None
        self.num_experts = config.num_moe_experts
        assert self.num_local_experts > 0, "Expected at least one expert"
        self.local_expert_indices = local_expert_indices
        assert (
            len(self.local_expert_indices) == self.num_local_experts
        ), "Invalid local expert indices"
        for i in range(len(self.local_expert_indices) - 1):
            assert (
                self.local_expert_indices[i] == self.local_expert_indices[i + 1] - 1
            ), "local_expert_indices must be continuous"

        # [ep_size]. Represents the number of tokens sent by the current rank to other
        # EP ranks.
        self.input_splits = None
        # [ep_size]. Represents the number of tokens received by the current rank from
        # other EP ranks.
        self.output_splits = None
        # [tp_size]. Represents the number of tokens received by the current rank from
        # other TP ranks.
        self.output_splits_tp = None
        self.permute_idx_device = torch.device("cuda") if self.config.moe_permute_fusion else "cpu"
        input_chunk_idxs = torch.arange(
            self.num_experts * self.tp_size, device=self.permute_idx_device
        )
        # [num_local_experts, tp_size * ep_size]. Sort the input chunks by local experts.
        self.sort_input_by_local_experts = input_chunk_idxs.reshape(
            -1, self.num_local_experts
        ).T.ravel()
        # [tp_size * ep_size, num_local_experts]. Restore the output chunks by local experts.
        self.restore_output_by_local_experts = input_chunk_idxs.reshape(
            self.num_local_experts, -1
        ).T.ravel()

        # Token drop and padding.
        # Drop and pad the input to capacity.
        self.drop_and_pad = self.config.moe_pad_expert_input_to_capacity
        if self.drop_and_pad:
            assert self.config.moe_expert_capacity_factor is not None
            self.moe_expert_capacity_factor = self.config.moe_expert_capacity_factor
        self.capacity = None

        # A cuda stream synchronization is needed in during token permutation in some cases,
        # because there are several non-blocking DtoH data transfers called at
        # `self.cuda_dtoh_point`. The synchronization happens at `self.cuda_sync_point`, which is
        # decided based on the MoE and parallel settings. Valid points are "before_permutation_1",
        # "before_ep_alltoall", "before_permutation_2", "before_finish", and "no_sync".
        self.cuda_sync_point = "no_sync"
        self.cuda_sync_point_priority = {
            "before_permutation_1": 0,
            "before_ep_alltoall": 1,
            "before_permutation_2": 2,
            "before_finish": 3,
            "no_sync": 4,
        }
        self.cuda_dtoh_point = "before_permutation_1"
        if config.cuda_graph_impl != "none" and (
            CudaGraphModule.moe_preprocess in config.cuda_graph_modules
            or not self.config.cuda_graph_modules
        ):
            self.cuda_dtoh_point = "before_ep_alltoall"
        if MoEAlltoAllTokenDispatcher.cuda_dtoh_stream is None:
            MoEAlltoAllTokenDispatcher.cuda_dtoh_stream = torch.cuda.Stream()

        # Attributes that need to be captured in cudagraph. These attributes are returned
        # as cudagraph outputs when the cuda_graph_modules contains moe_preprocess.
        self.cudagraph_attrs = [
            'tokens_per_expert',
            'input_splits',
            'output_splits',
            'output_splits_tp',
            'num_out_tokens',
            'num_global_tokens_per_local_expert',
            'reversed_local_input_permutation_mapping',
            'routing_map',
            'hidden_shape',
            'probs',
        ]
        self.batch_invariant_inverse_permutation_mapping = None
        if self.config.batch_invariant_mode:
            self.cudagraph_attrs.append('batch_invariant_inverse_permutation_mapping')

        self.shared_experts = None

    def set_shared_experts(self, shared_experts):
        """Set shared expert to the dispatcher."""
        super().set_shared_experts(shared_experts)
        if shared_experts.use_shared_expert_gate:
            self.cudagraph_attrs.append('shared_experts.gate_score')
        self.cudagraph_attrs.append('shared_experts.cached_fc1_input')

    def _local_expert_chunk_sort_is_identity(self) -> bool:
        """Return true when permutation 2 would only copy already grouped local chunks."""
        return self.tp_size == 1 and self.ep_size == 1

    def preprocess(self, routing_map: torch.Tensor) -> torch.Tensor:
        """
        Preprocesses the token routing map for All-to-All communication and token permutation.

        This method computes the number of tokens assigned to each expert based on the routing_map.
        It also initializes necessary data structures for All-to-All communication, such as input
        and output splits, and the mapping between global tokens and local experts. This method
        should not call any DtoH data copying due to performance consideration. The necessary DtoH
        copies are made on the `self.cuda_dtoh_stream` at `self.cuda_dtoh_point`.

        Args:
            routing_map (torch.Tensor): The mapping of tokens to experts.

        Returns:
            A tensor with the number of tokens for each local expert.
        """
        if self.drop_and_pad:
            # Drop and pad the input to capacity.
            num_tokens = routing_map.size(0) * self.config.moe_router_topk
            self.capacity = get_capacity(
                num_tokens=num_tokens,
                num_experts=self.num_experts,
                capacity_factor=self.moe_expert_capacity_factor,
            )
            self.num_out_tokens = self.capacity * self.num_experts
            # [num_local_experts], number of tokens processed by each expert.
            num_tokens_per_local_expert = torch.full(
                (self.num_local_experts,),
                self.capacity * self.tp_size * self.ep_size,
                dtype=torch.long,
            )
            # [tp_size * ep_size, num_local_experts]. Represents the number of tokens sent
            # to each local expert by all ranks.
            self.num_global_tokens_per_local_expert = torch.full(
                (self.num_experts * self.tp_size,),
                self.capacity,
                dtype=torch.long,
                device=self.permute_idx_device,
            )
            return num_tokens_per_local_expert

        # [num_experts], number of tokens assigned to each expert from the current rank's input.
        num_local_tokens_per_expert = routing_map.sum(dim=0).long()

        if (
            self.config.moe_expert_capacity_factor is not None
            or self.config.moe_router_padding_for_quantization
        ):
            # When using token dropping or router padding, output size is dynamic.
            # Need to sync output size GPU->CPU before allocating output buffer
            self.num_out_tokens = num_local_tokens_per_expert.sum()
            self._maybe_update_cuda_sync_point("before_permutation_1")
        else:
            # For dropless training, output size is static (num_tokens * topk)
            # No explicit sync needed
            self.num_out_tokens = routing_map.size(0) * self.config.moe_router_topk
        if self.ep_size > 1 or self.tp_size > 1:
            # ===================================================
            # Calculate input_splits, output_splits for alltoall/allgather in variable size.
            # ===================================================
            # [ep_size]. Represents the number of tokens sent by the current rank to other
            # EP ranks.
            self.input_splits = num_local_tokens_per_expert.reshape(
                self.ep_size, self.num_local_experts
            ).sum(axis=1)
            # Gather the global distribution of tokens across ranks.
            # num_global_tokens_per_expert represents the number of tokens sent to each
            # expert by all ranks.
            # [tp_size, ep_size, num_experts]
            num_global_tokens_per_expert = (
                gather_from_sequence_parallel_region(
                    num_local_tokens_per_expert, group=self.tp_ep_group
                )
                .reshape(self.ep_size, self.tp_size, self.num_experts)
                .transpose(0, 1)
            )
            # [tp_size, ep_size, num_experts] -> [tp_size, ep_size, num_local_experts]
            num_global_tokens_per_local_expert = num_global_tokens_per_expert[
                :, :, self.local_expert_indices[0] : self.local_expert_indices[-1] + 1
            ].contiguous()
            # [tp_size, ep_size, num_local_experts] -> [tp_size, ep_size]
            num_global_tokens_per_rank = num_global_tokens_per_local_expert.sum(axis=2)
            # [tp_size, ep_size] -> [ep_size]
            # self.output_splits represents the number of tokens received by the current rank
            # from other EP rank.
            self.output_splits = num_global_tokens_per_rank[self.tp_rank]
            # [tp_size, ep_size] -> [tp_size]
            # self.output_splits_tp represents the number of tokens received by the current
            # rank from other TP rank.
            self.output_splits_tp = num_global_tokens_per_rank.sum(axis=1)
            # [tp_size, ep_size, num_local_experts] -> [num_local_experts]
            num_tokens_per_local_expert = num_global_tokens_per_local_expert.sum(dim=(0, 1))

            # A synchronization is needed before expert parallel AlltoAll communication
            # to get the `input_splits` and `output_splits` CPU values.
            self._maybe_update_cuda_sync_point("before_ep_alltoall")
        else:
            num_global_tokens_per_local_expert = num_local_tokens_per_expert.reshape(
                self.num_experts
            )
            num_tokens_per_local_expert = num_local_tokens_per_expert

            # A synchronization is needed before the returns
            # to get the `num_tokens_per_local_expert` CPU value.
            self._maybe_update_cuda_sync_point("before_finish")

        if self.num_local_experts > 1:
            # [tp_size * ep_size, num_local_experts]. Represents the number of tokens sent
            # to each local expert by all ranks.
            self.num_global_tokens_per_local_expert = num_global_tokens_per_local_expert.view(
                -1, self.num_local_experts
            )
            if not self.config.moe_permute_fusion:
                # A synchronization is needed before permutation 2
                # to get the `num_global_tokens_per_local_expert` CPU value.
                self._maybe_update_cuda_sync_point("before_permutation_2")

        assert (
            self.cuda_sync_point_priority[self.cuda_dtoh_point]
            <= self.cuda_sync_point_priority[self.cuda_sync_point]
        ), "cuda_sync_point must be after cuda_dtoh_point."
        return num_tokens_per_local_expert

    def reset_transient_forward_state(self) -> None:
        """Release the routing metadata cached by ``dispatch_preprocess`` /
        ``combine_postprocess`` (probs, routing map, permutation mapping, cached
        shapes). ``dispatch_preprocess`` reassigns all of these unconditionally, so
        the backward-time recompute repopulates them before combine runs; clearing
        them after the initial forward only frees the across-gap metadata."""
        self._release_routing_tensors()
        self.hidden_shape = None
        self.hidden_shape_before_permute = None

    def _release_routing_tensors(self) -> None:
        """Drop the routing tensors cached by ``dispatch_preprocess`` for ``combine_postprocess``.

        ``probs`` carries the router's autograd graph back to the layer input. Kept until the
        layer's next forward, it holds that graph, and under full recompute the checkpointed
        layer input with its gradient, across the rest of the step. Shapes are left alone:
        CUDA graph replay of the preprocess restores only tensor attributes. The tensors are
        recorded on the current stream first, because the EP A2A overlap schedule runs the
        combine on the communication stream.
        """
        _record_current_stream(
            self.probs,
            self.routing_map,
            self.reversed_local_input_permutation_mapping,
            self.batch_invariant_inverse_permutation_mapping,
        )
        self.probs = None
        self.routing_map = None
        self.reversed_local_input_permutation_mapping = None
        self.batch_invariant_inverse_permutation_mapping = None

    def dispatch_preprocess(
        self, hidden_states: torch.Tensor, routing_map: torch.Tensor, probs: torch.Tensor
    ):
        """Prepares hidden states and probabilities for dispatch.

        This method reshapes the hidden states, computes communication metadata,
        and permutes the tokens and probabilities before the All-to-All communication.

        Args:
            hidden_states (torch.Tensor): Input token embeddings.
            routing_map (torch.Tensor): The mapping of tokens to experts.
            probs (torch.Tensor): Routing probabilities.

        Returns:
            A tuple of permuted hidden states and probabilities.
        """
        # Preprocess: Get the metadata for communication, permutation and computation operations.
        self.hidden_shape = hidden_states.shape
        self.probs = probs
        self.routing_map = routing_map
        assert probs.dim() == 2, "Expected 2D tensor for probs"
        assert routing_map.dim() == 2, "Expected 2D tensor for token2expert mask"
        assert routing_map.dtype == torch.bool, "Expected bool tensor for mask"
        hidden_states = hidden_states.view(-1, self.hidden_shape[-1])

        if self.config.moe_router_padding_for_quantization:
            pad_multiple = get_align_size_for_quantization(self.config)
            if is_experimental_enabled() and self.config.moe_permute_fusion:
                self.routing_map = fused_pad_routing_map(self.routing_map, pad_multiple)
            else:
                self.routing_map = pad_routing_map(self.routing_map, pad_multiple)
        self.tokens_per_expert = self.preprocess(self.routing_map)

        if self.shared_experts is not None:
            self.shared_experts.pre_forward_comm(hidden_states.view(self.hidden_shape))

        # Permutation 1: input to AlltoAll input
        self.tokens_per_expert = self._maybe_dtoh_and_synchronize(
            "before_permutation_1", self.tokens_per_expert
        )
        self.hidden_shape_before_permute = hidden_states.shape
        (
            permutated_local_input_tokens,
            permuted_probs,
            self.reversed_local_input_permutation_mapping,
            self.batch_invariant_inverse_permutation_mapping,
            _,
        ) = permute(
            hidden_states,
            self.routing_map,
            probs=probs,
            num_out_tokens=self.num_out_tokens,
            fused=self.config.moe_permute_fusion,
            drop_and_pad=self.drop_and_pad,
            return_batch_invariant_inverse_map=self.config.batch_invariant_mode,
        )
        return permutated_local_input_tokens, permuted_probs

    def token_dispatch(self, permutated_local_input_tokens, permuted_probs):
        """
        Perform all-to-all communication for dispatching tokens.

        This method performs the all-to-all communication step to dispatch tokens across
        expert parallel ranks. It synchronizes metadata at the appropriate point before
        performing the communication.

        Args:
            permutated_local_input_tokens (torch.Tensor): Pre-permuted input tokens.
            permuted_probs (torch.Tensor): Pre-permuted probabilities.

        Returns:
            A tuple of tokens and probabilities after All-to-All.
        """
        # Make sure the shared experts fc1 is overlapped with dispatch A2A
        # when CUDA_DEVICE_MAX_CONNECTIONS>1.
        if self.shared_experts is not None:
            self.shared_experts.wait_current_stream()
        # Perform expert parallel AlltoAll communication
        self.tokens_per_expert = self._maybe_dtoh_and_synchronize(
            "before_ep_alltoall", self.tokens_per_expert
        )
        global_input_tokens = all_to_all(
            self.ep_group,
            permutated_local_input_tokens,
            self.output_splits,
            self.input_splits,
            use_nccl_stream=self.use_nccl_stream,
        )
        # Move the shared experts fc1 right after the tokens A2A, to prevent the probs A2A
        # block the launch of fc1 GEMM when CUDA_DEVICE_MAX_CONNECTIONS=1.
        # Forward launch order: tokens A2A -> shared experts fc1 -> probs A2A
        # Backward launch order: probs A2A -> tokens A2A -> shared experts fc1
        if self.shared_experts is not None:
            self.shared_experts.linear_fc1_forward_and_act(global_input_tokens)
        global_probs = all_to_all(
            self.ep_group,
            permuted_probs,
            self.output_splits,
            self.input_splits,
            use_nccl_stream=self.use_nccl_stream,
        )

        return global_input_tokens, global_probs

    def dispatch_postprocess(self, global_input_tokens, global_probs):
        """Post-processes tokens after All-to-All communication.

        This involves an All-Gather in the tensor parallel dimension and sorting
        tokens by expert if there are multiple local experts.

        Args:
            global_input_tokens (torch.Tensor): Tokens after All-to-All.
            global_probs (torch.Tensor): Probabilities after All-to-All.

        Returns:
            A tuple of processed tokens, token counts per expert, and processed probabilities.
        """
        if self.tp_size > 1:
            if self.output_splits_tp is None:
                output_split_sizes = None
            else:
                output_split_sizes = self.output_splits_tp.tolist()
            global_input_tokens = gather_from_sequence_parallel_region(
                global_input_tokens, group=self.tp_group, output_split_sizes=output_split_sizes
            )
            global_probs = gather_from_sequence_parallel_region(
                global_probs, group=self.tp_group, output_split_sizes=output_split_sizes
            )

        # Permutation 2: Sort tokens by local expert.
        self.tokens_per_expert = self._maybe_dtoh_and_synchronize(
            "before_permutation_2", self.tokens_per_expert
        )
        if self.num_local_experts > 1 and not self._local_expert_chunk_sort_is_identity():
            if self.drop_and_pad:
                global_input_tokens = (
                    global_input_tokens.view(
                        self.tp_size * self.ep_size,
                        self.num_local_experts,
                        self.capacity,
                        *global_input_tokens.size()[1:],
                    )
                    .transpose(0, 1)
                    .contiguous()
                    .flatten(start_dim=0, end_dim=2)
                )
                global_probs = (
                    global_probs.view(
                        self.tp_size * self.ep_size,
                        self.num_local_experts,
                        self.capacity,
                        *global_probs.size()[1:],
                    )
                    .transpose(0, 1)
                    .contiguous()
                    .flatten(start_dim=0, end_dim=2)
                )
            else:
                global_input_tokens, global_probs = sort_chunks_by_idxs(
                    global_input_tokens,
                    self.num_global_tokens_per_local_expert.ravel(),
                    self.sort_input_by_local_experts,
                    probs=global_probs,
                    fused=self.config.moe_permute_fusion,
                )

        tokens_per_expert = self._maybe_dtoh_and_synchronize(
            "before_finish", self.tokens_per_expert
        )
        self.tokens_per_expert = None
        return global_input_tokens, tokens_per_expert, global_probs

    def combine_preprocess(self, hidden_states):
        """Prepares hidden states for token combination after expert computations.

        This may involve un-sorting tokens and a Reduce-Scatter in the tensor
        parallel dimension.
        """
        # Unpermutation 2: Unsort tokens by local expert.
        if self.num_local_experts > 1 and not self._local_expert_chunk_sort_is_identity():
            if self.drop_and_pad:
                hidden_states = (
                    hidden_states.view(
                        self.num_local_experts,
                        self.tp_size * self.ep_size,
                        self.capacity,
                        *hidden_states.size()[1:],
                    )
                    .transpose(0, 1)
                    .contiguous()
                    .flatten(start_dim=0, end_dim=2)
                )
            else:
                hidden_states, _ = sort_chunks_by_idxs(
                    hidden_states,
                    self.num_global_tokens_per_local_expert.T.ravel(),
                    self.restore_output_by_local_experts,
                    fused=self.config.moe_permute_fusion,
                )

        if self.tp_size > 1:
            if self.output_splits_tp is None:
                input_split_sizes = None
            else:
                input_split_sizes = self.output_splits_tp.tolist()
            hidden_states = reduce_scatter_to_sequence_parallel_region(
                hidden_states.to(self.probs.dtype),
                group=self.tp_group,
                input_split_sizes=input_split_sizes,
            ).to(hidden_states.dtype)

        return hidden_states

    def token_combine(
        self,
        hidden_states: torch.Tensor,
        async_finish: bool = True,
        allocate_on_comm_stream: bool = True,
    ):
        """Executes fused un-permutation and communication using DeepEP kernels.

        This method performs the inverse AlltoAll communication operation to collect expert
        outputs from their processing ranks and redistribute them back to the ranks that
        originally held the corresponding tokens. This completes the expert processing
        communication pattern and prepares tokens for final unpermutation.

        Args:
            hidden_states (torch.Tensor): Expert outputs ready for combination
            async_finish (bool): Whether to use asynchronous communication completion
            allocate_on_comm_stream (bool): Whether to allocate buffers on communication stream

        Returns:
            Tokens after the All-to-All communication for combining.
        """
        # Make sure the shared experts fc2 is not overlapped with routed experts fc1
        # when CUDA_DEVICE_MAX_CONNECTIONS>1.
        if self.shared_experts is not None:
            self.shared_experts.wait_current_stream()
        # Perform expert parallel AlltoAll communication
        # hidden_states: [SEQL, H] -> [SEQL, H/TP]
        permutated_local_input_tokens = all_to_all(
            self.ep_group,
            hidden_states,
            self.input_splits,
            self.output_splits,
            use_nccl_stream=self.use_nccl_stream,
        )
        if self.shared_experts is not None:
            self.shared_experts.linear_fc2_forward(permutated_local_input_tokens)
            self.shared_experts.post_forward_comm()
        return permutated_local_input_tokens

    def combine_postprocess(self, permutated_local_input_tokens):
        """Finalizes token reconstruction with un-permutation and reshaping.

        This method un-permutes the tokens back to their original order,
        reshapes the tensor to its original shape, and adds the shared
        expert output if enabled. It then releases the router probabilities
        stored by `dispatch_preprocess`, which this forward no longer needs.

        Args:
            permutated_local_input_tokens (torch.Tensor): Permuted hidden states from token combine.

        Returns:
            The final MoE layer output reshaped to its original dimensions.
        """

        # Unpermutation 1: AlltoAll output to output
        output = unpermute(
            permutated_local_input_tokens,
            self.reversed_local_input_permutation_mapping,
            restore_shape=self.hidden_shape_before_permute,
            routing_map=self.routing_map,
            fused=self.config.moe_permute_fusion,
            drop_and_pad=self.drop_and_pad,
            batch_invariant_inverse_map=self.batch_invariant_inverse_permutation_mapping,
            ep_invariant_combine=self.config.moe_ep_invariant_combine,
        )
        # The combine was the last reader of this forward's routing tensors.
        self._release_routing_tensors()

        # Reshape the output tensor
        output = output.view(self.hidden_shape)

        # Add shared experts output
        if self.shared_experts is not None:
            shared_expert_output = self.shared_experts.get_output()
            output += shared_expert_output
        # combine_preprocess is the last consumer of router probs. Retaining them
        # here pins the recomputed MoE forward graph until the next iteration.
        self.probs = None
        return output

    def _maybe_update_cuda_sync_point(self, point: str):
        """
        Update the CUDA sync point if the priority of the new point is higher than the current
        sync point, which means the new point is reached earlier than the current sync point.
        """
        if (
            self.cuda_sync_point_priority[point]
            < self.cuda_sync_point_priority[self.cuda_sync_point]
        ):
            self.cuda_sync_point = point

    def _maybe_dtoh_and_synchronize(
        self, point: str, tokens_per_expert: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Move all possible GPU tensors to CPU and make a synchronization at the expected point.
        """
        if not self.drop_and_pad:
            if point == self.cuda_dtoh_point:
                # Move all possible GPU tensors to CPU at self.cuda_dtoh_point.
                on_side_stream = torch.cuda.current_stream() != self.cuda_dtoh_stream
                if on_side_stream:
                    self.cuda_dtoh_stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(self.cuda_dtoh_stream):
                    # TODO: use MemcpyBatchAsync instead.
                    tokens_per_expert = maybe_move_tensor_to_cpu(
                        tokens_per_expert, record_stream=on_side_stream
                    )
                    self.input_splits = maybe_move_tensor_to_cpu(
                        self.input_splits, as_numpy=True, record_stream=on_side_stream
                    )
                    self.output_splits = maybe_move_tensor_to_cpu(
                        self.output_splits, as_numpy=True, record_stream=on_side_stream
                    )
                    self.output_splits_tp = maybe_move_tensor_to_cpu(
                        self.output_splits_tp, as_numpy=True, record_stream=on_side_stream
                    )
                    self.num_out_tokens = maybe_move_tensor_to_cpu(
                        self.num_out_tokens, record_stream=on_side_stream
                    )
                    if self.num_local_experts > 1 and not self.config.moe_permute_fusion:
                        self.num_global_tokens_per_local_expert = maybe_move_tensor_to_cpu(
                            self.num_global_tokens_per_local_expert, record_stream=on_side_stream
                        )
                self.d2h_event = self.cuda_dtoh_stream.record_event()

            if point == self.cuda_sync_point:
                # Synchronize with the DtoH stream at self.cuda_sync_point.
                self.d2h_event.synchronize()

        return tokens_per_expert


def _compact_route_metadata(routing_map: torch.Tensor, probs: torch.Tensor):
    """Dense top-k indices and the compact per-route probs paired with them, for the 'deepep' /
    'ncclep' managers.

    With dense indices the router hands these backends [num_tokens, topk] probs in the order of
    the indices (COMPACT_ROUTE_PROBS_FLEX_BACKENDS). Routes marked -1 must already carry zero
    weight. Returns int64 indices and the probs.
    """
    assert probs.shape == routing_map.shape, (
        "dense top-k indices need compact [num_tokens, topk] route probs, got probs "
        f"{tuple(probs.shape)} and indices {tuple(routing_map.shape)}"
    )
    token_indices = routing_map.contiguous()
    if token_indices.dtype != torch.int64:
        token_indices = token_indices.to(torch.int64)
    return token_indices, probs


class _DispatchManager(ABC):
    """
    A manager class to handle dispatch and combine processes for MoE models.

    DispatcherManager handles token dispatching from either a bool routing map of shape
    [num_local_tokens, world_size, num_instances] or dense top-k expert indices.

    num_instances is the maximum number of tokens instances dispatched into a target rank, it
    can be the number of local experts, or the size of sub_group.
    """

    # Per-forward routing metadata cached on the manager that is (a) reassigned
    # unconditionally by setup_metadata / dispatch / get_permuted_hidden_states_by_experts
    # on the next forward, and (b) not needed by the backward autograd graph (the
    # combine kernels save what they need via save_for_backward, which is why
    # ``combine`` already nulls handle / dispatched_* itself). Names cover all flex
    # backends; getattr-guarded so each manager only clears what it actually holds:
    #   - all backends: token_probs, token_indices, tokens_per_expert
    #   - HybridEP:     routing_map, dispatched_probs
    #   - DeepEP / v2:  dispatched_indices, dispatched_probs, dispatched_routing_map,
    #                   reversed_mapping_for_combine, pad_offsets
    _TRANSIENT_FORWARD_ATTRS = (
        "token_probs",
        "token_indices",
        "tokens_per_expert",
        "routing_map",
        "topk_idx",
        "dispatched_probs",
        "dispatched_indices",
        "dispatched_routing_map",
        "reversed_mapping_for_combine",
        "pad_offsets",
    )

    def release_router_probs(self) -> None:
        """Drop the router probabilities cached for this forward once combine has read them.

        ``token_probs`` and ``dispatched_probs`` carry the router's autograd graph back to the
        layer input. Other routing metadata stays: HybridEP drop-and-pad keeps a static
        ``tokens_per_expert`` that only ``setup_metadata`` writes and CUDA graph replay skips.
        """
        _record_current_stream(
            getattr(self, "token_probs", None), getattr(self, "dispatched_probs", None)
        )
        self.token_probs = None
        self.dispatched_probs = None

    def reset_transient_forward_state(self) -> None:
        """Release the transient per-forward routing metadata cached on the manager.

        Used by the EP A2A overlap full recompute path: the backward-time replay re-runs
        setup_metadata / dispatch / get_permuted before combine, and the backward reads
        autograd-saved tensors rather than these attributes, so clearing them only frees
        metadata retained across the gap (persistent comm buffers / bootstrap state stay)."""
        for attr in self._TRANSIENT_FORWARD_ATTRS:
            if getattr(self, attr, None) is not None:
                setattr(self, attr, None)

    @abstractmethod
    def setup_metadata(
        self,
        routing_map: torch.Tensor,
        probs: torch.Tensor,
        padding_mask: Optional[torch.Tensor] = None,
        packed_seq_params: Optional[PackedSeqParams] = None,
    ):
        """Set up metadata of routing_map and probs.

        padding_mask is the batch-first [b, s] mask of padding tokens and packed_seq_params the
        packed-sequence metadata of the microbatch; backends that do not need them ignore them.
        """
        pass

    @abstractmethod
    def dispatch(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Dispatch the hidden_states according to the routing_map."""
        pass

    @abstractmethod
    def combine(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Combine the hidden_states after expert processing."""
        pass

    @abstractmethod
    def get_permuted_hidden_states_by_experts(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Get the permuted hidden states by instances."""
        pass

    @abstractmethod
    def get_restored_hidden_states_by_experts(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Get the restored hidden states by instances."""
        pass

    def wrap_layer_input(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Return the layer input unchanged."""
        return hidden_states

    def finalize_layer_output(self, output: torch.Tensor) -> torch.Tensor:
        """Return the layer output unchanged."""
        return output


class _HybridEPManager(_DispatchManager):
    """
    A manager class to handle fused all-to-all communication processes for MoE models using
    HybridEP backend. See https://github.com/deepseek-ai/DeepEP/tree/hybrid-ep for more details.

    The workflow of the HybridEP dispatcher is:
    (1) setup_metadata(): Process routing map and probabilities to prepare dispatch metadata
    (2) dispatch():
        - Permute tokens for communication, perform all-to-all communication,
        and permute tokens for experts in single step
    (3) combine():
        - Unpermute tokens for communication, perform all-to-all communication,
        and unpermute tokens for attention in single step
    """

    def __init__(
        self,
        group: torch.distributed.ProcessGroup,
        num_local_experts: int,
        num_experts: int,
        config: TransformerConfig,
        router_topk: Optional[int] = None,
    ):
        """
        Initialize the HybridEP dispatcher.

        Args:
            group (torch.distributed.ProcessGroup): The process group to use for communication.
                This should be the ETPxEP group.
            num_local_experts (int): The number of local experts.
            num_experts (int): The total number of experts in the group.
            config (TransformerConfig): The configuration for the transformer model.
            router_topk (int, optional): The top-k width after expert-TP expansion.
        """
        self.group = group
        self.num_local_experts = num_local_experts
        self.num_experts = num_experts
        self.config = config
        self.router_topk = router_topk if router_topk is not None else config.moe_router_topk
        self.permute_fusion = config.moe_permute_fusion
        self.capacity_factor = config.moe_expert_capacity_factor
        # Drop and pad the input to capacity.
        self.drop_and_pad = self.config.moe_pad_expert_input_to_capacity
        # Dense [num_tokens, topk] expert ids for HybridEP are int16, so the expert-TP-expanded
        # expert count must fit. Resolved once here: every input to the decision is static.
        self.dense_routing_supported = (
            HAVE_HYBRIDEP_DENSE_ROUTING and self.num_experts <= _HYBRIDEP_INT16_EXPERT_LIMIT
        )
        # With pad-to-capacity the routing map is the capacity mask, so a token can carry more
        # than topk assignments; dense ids cannot represent that, so keep the bool map.
        self.use_dense_routing_for_bool_map = (
            self.dense_routing_supported
            and self.config.moe_hybridep_routing_map_mode == "indices"
            and not self.drop_and_pad
        )
        if self.drop_and_pad:
            assert self.capacity_factor is not None
        self.capacity = None
        # Actually the the up-bound for the number of tokens
        # after permute op, None means no up-bound, will cause a CPU sync
        self.num_permuted_tokens = None

        # Metadata
        self.token_probs: Optional[torch.Tensor] = None
        # Handle used for combine operation
        self.handle = None
        # Used for padding the output for each expert
        self.pad_multiple = None

        if hybrid_ep_dispatch is None:
            raise ImportError(
                "HybridEP is not installed. Please install HybridEP package from "
                "https://github.com/deepseek-ai/DeepEP/tree/hybrid-ep."
            )

        self.moe_expert_rank_capacity_factor = self.config.moe_expert_rank_capacity_factor
        self.over_budget = torch.zeros(1, dtype=torch.bool, device='cuda')
        # Peak padded row count an over-budget dispatch needed, when the HybridEP build reports it
        # (see dispatch()); 0 otherwise. Same contract as the NCCL EP manager's required_recv.
        self.required_recv = torch.zeros(1, dtype=torch.int64, device='cuda')
        # Token rows per rank of the last dispatch: with router_topk, the denominator that turns
        # required_recv into a moe_expert_rank_capacity_factor.
        self._max_tokens_per_rank: int = 0
        # When runtime token equalization is enabled, HybridEP metadata and hidden
        # states are padded to the group-wide max and trimmed again in combine.
        self._original_num_tokens: Optional[int] = None
        self._padded_num_tokens: Optional[int] = None

    def _record_overflow(self, overflow_flag: torch.Tensor, num_tokens: int) -> None:
        """Accumulate the overflow flag of one static-budget dispatch, without a host sync.

        The flag is 0 when the dispatch fitted and 1 on a HybridEP build that only signals the
        overflow. A build that reports demand writes the padded row count this rank needed
        instead; that is at least one padded expert, so it is above 1. Only such a count goes to
        ``required_recv``.
        """
        overflow_flag = overflow_flag.reshape(1)
        self.over_budget |= overflow_flag != 0
        self._max_tokens_per_rank = num_tokens
        required = overflow_flag.to(torch.int64)
        torch.maximum(
            self.required_recv,
            torch.where(required > 1, required, torch.zeros_like(required)),
            out=self.required_recv,
        )

    def setup_metadata(
        self,
        routing_map: torch.Tensor,
        probs: torch.Tensor,
        padding_mask: Optional[torch.Tensor] = None,
        packed_seq_params: Optional[PackedSeqParams] = None,
    ):
        num_tokens = routing_map.shape[0]
        self._original_num_tokens = num_tokens

        padded_num_tokens = num_tokens
        if self.config.moe_hybridep_pad_variable_tokens:
            # Use the actual tp_ep max so all ranks in the MoE communication
            # group pass the same token count to HybridEP.
            max_num_tokens_across_ep = torch.tensor(
                [num_tokens], device=routing_map.device, dtype=torch.long
            )
            torch.distributed.all_reduce(
                max_num_tokens_across_ep, op=torch.distributed.ReduceOp.MAX, group=self.group
            )
            padded_num_tokens = int(max_num_tokens_across_ep.item())
            padded_num_tokens += -padded_num_tokens % HYBRIDEP_TOKEN_ALIGNMENT
        self._padded_num_tokens = padded_num_tokens

        probs = probs.reshape(num_tokens, self.num_experts)

        # Dropless HybridEP consumes the routing metadata directly, so padding rows must be
        # excluded here or they are dispatched to experts. Capacity-based modes keep their
        # fixed-route layout, where padded rows are already accounted for by the capacity.
        dropless = self.capacity_factor is None and self.moe_expert_rank_capacity_factor is None
        if padding_mask is not None and dropless:
            # The mask is batch-first [b, s] while tokens are flattened from sequence-first
            # [s, b, h] hidden states, so transpose before flattening to line up token rows.
            padding_rows = padding_mask.transpose(0, 1).reshape(-1)
            assert (
                padding_rows.shape[0] == num_tokens
            ), f"padding_mask has {padding_rows.shape[0]} tokens, routing_map has {num_tokens}"
            probs = probs.masked_fill(padding_rows.unsqueeze(-1), 0)
            if routing_map.dtype == torch.bool:
                routing_map = routing_map.reshape(num_tokens, self.num_experts) & (
                    ~padding_rows
                ).unsqueeze(-1)
            else:
                routing_map = routing_map.reshape(num_tokens, -1).masked_fill(
                    padding_rows.unsqueeze(-1), -1
                )

        if routing_map.dtype == torch.bool:
            routing_map = routing_map.reshape(num_tokens, self.num_experts)
            if padded_num_tokens > num_tokens:
                pad_rows = padded_num_tokens - num_tokens
                routing_map = torch.cat(
                    [routing_map, routing_map.new_zeros((pad_rows, self.num_experts))], dim=0
                )
            self.routing_map = routing_map
            if self.use_dense_routing_for_bool_map:
                # Dense expert ids come from the bool map itself, not from the probabilities:
                # callers may pass full-width weights that are nonzero outside the selected
                # routes. HybridEP gathers the weights by index, so the in-row order of the ids
                # does not matter. Rows with fewer than topk routes are filled with -1.
                route_hits, topk_idx = torch.topk(
                    routing_map.to(probs.dtype), self.router_topk, dim=-1
                )
                self.topk_idx = topk_idx.to(torch.int16).masked_fill(route_hits == 0, -1)
            else:
                self.topk_idx = None
        else:
            if not self.dense_routing_supported:
                raise RuntimeError(
                    "HybridEP dense routing map was provided, but the installed HybridEPBuffer "
                    "does not support dense topk_idx metadata or the expert-TP-expanded expert "
                    f"count {self.num_experts} exceeds the int16 limit "
                    f"{_HYBRIDEP_INT16_EXPERT_LIMIT}. Use a newer HybridEP backend or disable "
                    "dense routing."
                )
            self.routing_map = None
            topk_idx = routing_map.reshape(num_tokens, self.router_topk).to(torch.int16)
            if padded_num_tokens > num_tokens:
                pad_rows = padded_num_tokens - num_tokens
                topk_idx = torch.cat(
                    [topk_idx, topk_idx.new_full((pad_rows, self.router_topk), -1)], dim=0
                )
            self.topk_idx = topk_idx.contiguous()

        if padded_num_tokens > num_tokens:
            pad_rows = padded_num_tokens - num_tokens
            probs = torch.cat([probs, probs.new_zeros((pad_rows, self.num_experts))], dim=0)

        self.token_probs = probs

        if self.moe_expert_rank_capacity_factor is not None:
            pad_multiple = get_align_size_for_quantization(self.config)
            # Static upper bound on permuted tokens passed to HybridEP (dropless EP rank
            # budget). Tokens above this budget are dropped inside HybridEP; dispatch then
            # sets overflow_flag on the handle (accumulated in over_budget in dispatch()).
            budget = int(
                padded_num_tokens
                * self.config.moe_router_topk
                * self.moe_expert_rank_capacity_factor
            )
            # Round budget up to pad_multiple (FP8/FP4/CUTLASS alignment for permute buffers).
            budget += -budget % pad_multiple
            self.num_permuted_tokens = budget
        else:
            # HybridEP sizes buffers dynamically (CPU sync in dispatch) and does not drop
            # tokens or report overflow. combine() keeps a factor-derived budget for CUDA
            # graph replay, so drop it once the factor is unset (e.g. a dropless retry).
            self.num_permuted_tokens = None
        # Compute the capacity for each expert at the drop_and_pad mode
        if self.drop_and_pad:
            num_out_tokens = padded_num_tokens * self.config.moe_router_topk
            # Drop and pad the input to capacity.
            self.capacity = get_capacity(
                num_tokens=num_out_tokens,
                num_experts=self.num_experts,
                capacity_factor=self.capacity_factor,
            )
            # In drop_and_pad mode, the number of tokens after the permute op
            # can be computed on the CPU
            self.num_permuted_tokens = self.capacity * self.group.size() * self.num_local_experts
            self.tokens_per_expert = torch.full(
                (self.num_local_experts,), self.capacity * self.group.size(), dtype=torch.long
            )

    def dispatch(
        self,
        hidden_states: torch.Tensor,
        async_finish: bool = True,
        allocate_on_comm_stream: bool = True,
        *,
        rank_capacity: Optional[int] = None,
    ) -> torch.Tensor:
        # HybridEP only supports float32 probs
        if self.token_probs.dtype != torch.float32:
            if self.token_probs.dtype in [torch.bfloat16, torch.float16]:
                logger.warning(
                    "HybridEP only supports float32 probs, please set --moe-router-dtype=fp32"
                )
            self.token_probs = self.token_probs.float()  # downcast or upcast
        # MoonEP supplies its planner-derived budget; ordinary HybridEP uses setup_metadata's
        # factor-derived budget. Read the factor each call because overflow retries clear it.
        has_rank_capacity = (
            rank_capacity is not None or self.moe_expert_rank_capacity_factor is not None
        )
        if rank_capacity is not None:
            self.num_permuted_tokens = rank_capacity
        align_size = get_align_size_for_quantization(self.config)
        if align_size > 0:
            self.pad_multiple = align_size
        if self._padded_num_tokens is not None and hidden_states.shape[0] < self._padded_num_tokens:
            pad_rows = self._padded_num_tokens - hidden_states.shape[0]
            hidden_states = torch.cat(
                [hidden_states, hidden_states.new_zeros((pad_rows, hidden_states.shape[-1]))], dim=0
            )
        dispatched_hidden, self.dispatched_probs, _, tokens_per_expert, self.handle = (
            hybrid_ep_dispatch(
                x=hidden_states,
                routing_map=self.routing_map,
                probs=self.token_probs,
                group=self.group,
                num_local_experts=self.num_local_experts,
                num_sms_dispatch_api=self.config.moe_flex_dispatcher_num_sms,
                num_sms_combine_api=self.config.moe_flex_dispatcher_num_sms,
                num_blocks_permute=self.config.moe_hybridep_num_blocks_permute,
                num_blocks_unpermute=self.config.moe_hybridep_num_blocks_unpermute,
                num_permuted_tokens=self.num_permuted_tokens,
                pad_multiple=self.pad_multiple,
                fused=self.config.moe_permute_fusion_into_hybridep,
                num_sms_preprocessing_api=self.config.moe_hybridep_num_sms_preprocessing,
                topk_idx=self.topk_idx,
                num_of_experts=self.num_experts,
            )
        )
        if has_rank_capacity:
            # Static-budget path only: handle[-1] is HybridEP overflow_flag when tokens were
            # dropped because the receive count exceeded num_permuted_tokens.
            self._record_overflow(self.handle[-1], hidden_states.shape[0])
        # Dynamic dispatch resolves the permuted size from tokens_per_expert.sum().

        if self.num_permuted_tokens is None:
            self.tokens_per_expert = tokens_per_expert.to(torch.int64)
            # num_permuted_tokens is necessary to allocate the output tensor for combine.
            self.num_permuted_tokens = self.tokens_per_expert.sum()
        if has_rank_capacity:
            self.tokens_per_expert = tokens_per_expert.to(torch.int64)
        return dispatched_hidden

    def combine(
        self,
        hidden_states: torch.Tensor,
        async_finish: bool = True,
        allocate_on_comm_stream: bool = True,
    ) -> torch.Tensor:
        hidden_states = hybrid_ep_combine(
            x=hidden_states,
            handle=self.handle,
            num_permuted_tokens=self.num_permuted_tokens,
            pad_multiple=self.pad_multiple,
            fused=self.config.moe_permute_fusion_into_hybridep,
        )
        if (
            self._padded_num_tokens is not None
            and self._original_num_tokens is not None
            and hidden_states.shape[0] > self._original_num_tokens
        ):
            hidden_states = hidden_states[: self._original_num_tokens]
        # Release the used handle and any dynamically computed token count. Keep static
        # drop-and-pad and expert-rank-capacity budgets: CUDA graph replay skips
        # setup_metadata(), so clearing a static budget would make a replayed dispatch fall
        # back to HybridEP's host-synchronized dynamic-size path.
        self.handle = None
        self.routing_map = None
        self.topk_idx = None
        self.token_probs = None
        self.dispatched_probs = None
        if not self.drop_and_pad and self.moe_expert_rank_capacity_factor is None:
            self.num_permuted_tokens = None
        self._original_num_tokens = None
        self._padded_num_tokens = None
        return hidden_states

    def get_permuted_hidden_states_by_experts(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return hidden_states, self.dispatched_probs

    def get_restored_hidden_states_by_experts(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return hidden_states

    def get_number_of_tokens_per_expert(self) -> torch.Tensor:
        '''
        Get the number of tokens per expert.
        '''
        return self.tokens_per_expert


class _VirtualExpertHybridEPManager(VirtualExpertLoadBalancer, _HybridEPManager):
    """Glue virtual-expert load balancing onto the HybridEP transport."""

    def __init__(self, group, num_local_experts: int, num_experts: int, config, router_topk=None):
        router_topk = router_topk if router_topk is not None else config.moe_router_topk
        self.initialize_virtual_expert_load_balancer(
            group=group,
            num_local_experts=num_local_experts,
            router_topk=router_topk,
            num_experts=num_experts,
            config=config,
        )
        # HybridEP transports to the runtime experts: the natives plus the virtual-expert slots.
        super().__init__(
            group=group,
            num_local_experts=self.num_runtime_experts,
            num_experts=self.ep_size * self.num_runtime_experts,
            config=config,
            router_topk=router_topk,
        )
        assert (
            self.dense_routing_supported
        ), "Virtual experts require HybridEP's dense top-k routing API for runtime experts."

    def setup_metadata(
        self,
        routing_map: torch.Tensor,
        probs: torch.Tensor,
        padding_mask: Optional[torch.Tensor] = None,
        packed_seq_params: Optional[PackedSeqParams] = None,
    ):
        """Consume compact router metadata and start the planner and weight push."""
        if (
            routing_map.dtype not in (torch.int16, torch.int32, torch.int64)
            or routing_map.ndim != 2
            or routing_map.shape[1] != self.router_topk
            or probs.shape != routing_map.shape
        ):
            raise ValueError("MoonEP requires expert IDs and probabilities shaped [tokens, topk].")
        top_indices = routing_map.long()
        # ``token_probs`` holds the router's probabilities until dispatch, where the dispatcher's
        # preprocessing returns them; HybridEP's ``setup_metadata`` then replaces them with the
        # dense runtime probabilities it transports (a CUDA-graph attribute, so one field).
        if padding_mask is not None:
            probs = probs.masked_fill(padding_mask.transpose(0, 1).reshape(-1, 1), 0)
        self.token_probs = probs
        self.plan_dispatch(top_indices)

    def dispatch(
        self,
        hidden_states: torch.Tensor,
        async_finish: bool = True,
        allocate_on_comm_stream: bool = True,
    ) -> torch.Tensor:
        hidden_states, runtime_experts = self.prepare_virtual_expert_dispatch(hidden_states)
        # HybridEP's metadata from the planner's runtime ids and the router's probabilities.
        # Upstream HybridEP accepts expert IDs with full-width probabilities.
        runtime_probs = self.token_probs.new_zeros(
            (runtime_experts.shape[0], self.num_experts)
        ).scatter(1, runtime_experts.long(), self.token_probs)
        super().setup_metadata(runtime_experts, runtime_probs)

        return super().dispatch(
            hidden_states,
            async_finish=async_finish,
            allocate_on_comm_stream=allocate_on_comm_stream,
            # Capacity includes each logical expert's final partial alignment block.
            rank_capacity=self.rank_capacity,
        )

    def combine(
        self,
        hidden_states: torch.Tensor,
        async_finish: bool = True,
        allocate_on_comm_stream: bool = True,
    ) -> torch.Tensor:
        hidden_states = self.prepare_virtual_expert_combine(hidden_states)
        hidden_states = super().combine(
            hidden_states,
            async_finish=async_finish,
            allocate_on_comm_stream=allocate_on_comm_stream,
        )
        self.token_probs = self.routing_map = self.topk_idx = None
        return hidden_states


class _DeepepManager(_DispatchManager):
    """
    A manager class to handle fused all-to-all communication processes for MoE models using
    DeepEP backend. See https://github.com/deepseek-ai/deepep for more details.

    The workflow of the DeepEP dispatcher is:
    (1) setup_metadata(): Process routing map and probabilities to prepare dispatch metadata
    (2) dispatch():
        - Use fused kernel to permute tokens and perform all-to-all communication in single step
    (3) get_permuted_hidden_states_by_instances():
        - Convert routing map and probabilities to multihot format
        - Permute tokens using fused kernel
    (4) get_restored_hidden_states_by_instances():
        - Reverse permutation using fused kernel
    (5) combine():
        - Reverse process using fused kernel to unpermute and perform all-to-all in single step

    This implementation uses fused communication kernels (fused_dispatch/fused_combine) that
    combine permutation and communication operations for improved efficiency compared to
    separate permute+alltoall steps.
    """

    def __init__(
        self,
        group: torch.distributed.ProcessGroup,
        num_local_experts: int,
        router_topk: int,
        num_experts: int,
        config: TransformerConfig,
    ):
        """
        Initialize the DeepEP dispatcher.

        Args:
            group (torch.distributed.ProcessGroup): The process group to use for communication.
                This should be the ETPxEP group.
            num_local_experts (int): The number of local experts.
            router_topk (int): The number of experts for each token to select.
            num_experts (int): The total number of experts in the group.
            config (TransformerConfig): The configuration for the transformer model.
        """
        self.group = group
        self.num_local_experts = num_local_experts
        self.config = config

        self.router_topk = router_topk
        self.num_experts = num_experts
        self.router_dtype = config.moe_router_dtype
        self.capacity_factor = config.moe_expert_capacity_factor
        self.permute_fusion = config.moe_permute_fusion

        # Metadata
        self.token_indices: Optional[torch.Tensor] = None
        self.token_probs: Optional[torch.Tensor] = None
        # Handle used for combine operation
        self.handle = None

        if fused_dispatch is None:
            raise ImportError(
                "DeepEP is not installed. Please install DeepEP package from "
                "https://github.com/deepseek-ai/deepep."
            )
        # None -> 20 (DeepEP's historical mcore default when moe_flex_dispatcher_num_sms is unset).
        set_deepep_num_sms(
            config.moe_flex_dispatcher_num_sms
            if config.moe_flex_dispatcher_num_sms is not None
            else 20
        )

    def setup_metadata(
        self,
        routing_map: torch.Tensor,
        probs: torch.Tensor,
        padding_mask: Optional[torch.Tensor] = None,
        packed_seq_params: Optional[PackedSeqParams] = None,
    ):
        num_tokens = routing_map.shape[0]

        if routing_map.dtype == torch.bool:
            probs = probs.reshape(num_tokens, -1)
            routing_map = routing_map.reshape(num_tokens, self.num_experts)
            # Convert the format of routing map from multihot to indices.
            self.token_probs, self.token_indices = torch.topk(probs, self.router_topk, dim=-1)
        else:
            self.token_indices, self.token_probs = _compact_route_metadata(routing_map, probs)
        # Mask the indices of dropped tokens with -1
        if self.capacity_factor is not None:
            mask = self.token_probs == 0
            self.token_indices = self.token_indices.masked_fill(mask, -1)

    def dispatch(
        self,
        hidden_states: torch.Tensor,
        async_finish: bool = False,
        allocate_on_comm_stream: bool = False,
    ) -> torch.Tensor:
        # DeepEP only supports float32 probs
        if self.token_probs.dtype != torch.float32:
            if self.token_probs.dtype in [torch.bfloat16, torch.float16]:
                logger.warning(
                    "DeepEP only supports float32 probs, please set --moe-router-dtype=fp32"
                )
            self.token_probs = self.token_probs.float()  # downcast or upcast
        hidden_states, dispatched_indices, dispatched_probs, num_tokens_per_expert, handle = (
            fused_dispatch(
                hidden_states,
                self.token_indices,
                self.token_probs,
                self.num_experts,
                self.group,
                async_finish=async_finish,
                allocate_on_comm_stream=allocate_on_comm_stream,
            )
        )
        self.handle = handle
        self.tokens_per_expert = num_tokens_per_expert
        self.dispatched_indices = dispatched_indices
        self.dispatched_probs = dispatched_probs

        return hidden_states

    def _indices_to_multihot(self, indices, probs):
        """
        Converts a tensor of indices to a multihot vector.

        Args:
            indices (torch.Tensor): [num_tokens, topk] token indices, where -1 means masked out.
            probs (torch.Tensor): [num_tokens, topk] token probabilities.

        Returns:
            A tuple of (routing_map, probs), where routing_map is the multihot vector
            and probs is the multihot probabilities.
        """
        batch_size = indices.shape[0]
        multihot_routing_map = torch.zeros(
            (batch_size, self.num_local_experts), dtype=torch.long, device=indices.device
        )

        multihot_probs = torch.zeros(
            (batch_size, self.num_local_experts), dtype=torch.float, device=indices.device
        )

        mask = indices != -1
        valid_indices = indices[mask]
        row_indices = torch.arange(batch_size, device=indices.device).repeat_interleave(
            mask.sum(dim=1)
        )
        multihot_routing_map[row_indices, valid_indices] = 1
        multihot_probs[row_indices, valid_indices] = probs[mask]
        return multihot_routing_map.bool(), multihot_probs

    def get_number_of_tokens_per_expert(self) -> torch.Tensor:
        """
        Get the number of tokens per expert.
        """
        return self.tokens_per_expert

    def combine(
        self,
        hidden_states: torch.Tensor,
        async_finish: bool = False,
        allocate_on_comm_stream: bool = False,
    ) -> torch.Tensor:
        hidden_states, _ = fused_combine(
            hidden_states,
            self.group,
            self.handle,
            async_finish=async_finish,
            allocate_on_comm_stream=allocate_on_comm_stream,
        )
        # Release the handle after combine operation
        self.handle = None
        # Manually release the metadata to avoid memory leak.
        self.dispatched_indices = None
        self.dispatched_probs = None
        return hidden_states

    def _pad_routing_map(
        self, routing_map: torch.Tensor, tokens_per_expert: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Pad the routing map to the nearest multiple of the pad_multiple.
        """
        pad_multiple = get_align_size_for_quantization(self.config)

        num_input_tokens = routing_map.shape[0]
        target_tokens_per_expert = (
            torch.ceil(tokens_per_expert / pad_multiple) * pad_multiple
        ).long()

        # Check if there are enough tokens to pad
        enough_tokens_to_pad = torch.all(target_tokens_per_expert <= num_input_tokens)
        if not enough_tokens_to_pad:
            logger.warning(
                "Not enough tokens to pad. The total number of tokens received in this rank "
                "is smaller than the target number of tokens for each expert. "
                "Falling back to explicit padding within GroupedMLP"
            )
        else:
            if is_experimental_enabled() and self.permute_fusion:
                from megatron.core.fusions.fused_pad_routing_map import fused_pad_routing_map

                routing_map = fused_pad_routing_map(routing_map, pad_multiple)
            else:
                routing_map = pad_routing_map(routing_map, pad_multiple)
            tokens_per_expert = target_tokens_per_expert
        return routing_map, tokens_per_expert

    def get_permuted_hidden_states_by_experts(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if is_experimental_enabled() and self.permute_fusion:
            self.dispatched_routing_map, self.dispatched_probs = fused_indices_to_multihot(
                self.dispatched_indices, self.dispatched_probs, self.num_local_experts
            )
        else:
            self.dispatched_routing_map, self.dispatched_probs = self._indices_to_multihot(
                self.dispatched_indices, self.dispatched_probs
            )
        if self.config.moe_router_padding_for_quantization:
            self.dispatched_routing_map, self.tokens_per_expert = self._pad_routing_map(
                self.dispatched_routing_map, self.tokens_per_expert
            )

        self.hidden_shape_before_permute = hidden_states.shape
        assert self.dispatched_probs.dtype == torch.float32, "DeepEP only supports float32 probs"
        (
            hidden_states,
            permuted_probs,
            self.reversed_mapping_for_combine,
            self.pad_offsets,
            self.tokens_per_expert,
        ) = permute(
            hidden_states,
            self.dispatched_routing_map,
            probs=self.dispatched_probs,
            num_out_tokens=self.tokens_per_expert.sum().item(),
            fused=self.permute_fusion,
            tokens_per_expert=self.tokens_per_expert,
            align_size=get_align_size_for_quantization(self.config),
        )
        if self.router_dtype == "fp64":
            permuted_probs = permuted_probs.to(torch.float64)
        return hidden_states, permuted_probs

    def get_restored_hidden_states_by_experts(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = unpermute(
            hidden_states,
            self.reversed_mapping_for_combine,
            restore_shape=self.hidden_shape_before_permute,
            routing_map=self.dispatched_routing_map,
            fused=self.permute_fusion,
            pad_offsets=self.pad_offsets,
        )
        return hidden_states


class _DeepepV2Manager(_DeepepManager):
    """
    A manager class for the DeepEP v2 ElasticBuffer backend.

    This keeps the original DeepEP backend isolated under "deepep", while "deepepv2"
    uses the v2 dispatch/combine APIs.
    """

    def __init__(
        self,
        group: torch.distributed.ProcessGroup,
        num_local_experts: int,
        router_topk: int,
        num_experts: int,
        config: TransformerConfig,
    ):
        # Do not call _DeepepManager.__init__; v2-only images may not ship the v1 Buffer API.
        self.group = group
        self.num_local_experts = num_local_experts
        self.config = config

        self.router_topk = router_topk
        self.num_experts = num_experts
        self.router_dtype = config.moe_router_dtype
        self.capacity_factor = config.moe_expert_capacity_factor
        self.permute_fusion = config.moe_permute_fusion
        self.num_sms = (
            config.moe_flex_dispatcher_num_sms
            if config.moe_flex_dispatcher_num_sms is not None
            else 0
        )

        self.token_indices: Optional[torch.Tensor] = None
        self.token_probs: Optional[torch.Tensor] = None
        self.handle = None
        self.buffer = None

        if deepepv2_dispatch is None:
            raise ImportError(
                "DeepEP v2 (deep_ep.ElasticBuffer) is unavailable. Install or upgrade DeepEP "
                "in your container following https://github.com/deepseek-ai/DeepEP#installation "
                "and ensure its CUDA, PyTorch, and NCCL requirements are met. "
                "HybridEP also uses the deep_ep Python module and may need to be uninstalled "
                "first; replacing it with DeepEP v2 can make the hybridep backend unavailable."
            )

    def setup_metadata(
        self,
        routing_map: torch.Tensor,
        probs: torch.Tensor,
        padding_mask: Optional[torch.Tensor] = None,
        packed_seq_params: Optional[PackedSeqParams] = None,
    ):
        if routing_map.dtype != torch.bool:
            # 'deepepv2' is not in COMPACT_ROUTE_PROBS_FLEX_BACKENDS, so the router pairs its
            # dense top-k indices with the full-width [num_tokens, num_experts] probs. Select the
            # weights at those indices here; -1 marks an invalid route and gets zero weight.
            num_tokens = routing_map.shape[0]
            routing_map = routing_map.reshape(num_tokens, -1).to(torch.int64)
            invalid_routes = routing_map < 0
            probs = probs.reshape(num_tokens, -1).gather(
                1, routing_map.masked_fill(invalid_routes, 0)
            )
            probs = probs.masked_fill(invalid_routes, 0)
        super().setup_metadata(routing_map, probs, padding_mask, packed_seq_params)

    def _get_buffer(self, hidden_states: torch.Tensor):
        self.buffer = get_elastic_buffer(
            self.group,
            num_max_tokens_per_rank=hidden_states.shape[0],
            hidden=hidden_states.shape[1],
            num_topk=self.token_indices.shape[1],
        )
        return self.buffer

    def dispatch(
        self,
        hidden_states: torch.Tensor,
        async_finish: bool = False,
        allocate_on_comm_stream: bool = False,
    ) -> torch.Tensor:
        # DeepEP v2 only supports float32 probs.
        if self.token_probs.dtype != torch.float32:
            if self.token_probs.dtype in [torch.bfloat16, torch.float16]:
                logger.warning(
                    "DeepEP v2 only supports float32 probs, please set --moe-router-dtype=fp32"
                )
            self.token_probs = self.token_probs.float()
        buffer = self._get_buffer(hidden_states)
        hidden_states, dispatched_indices, dispatched_probs, num_tokens_per_expert, handle = (
            deepepv2_dispatch(
                buffer,
                hidden_states,
                self.token_indices,
                self.token_probs,
                self.num_experts,
                num_max_tokens_per_rank=hidden_states.shape[0],
                expert_alignment=1,
                num_sms=self.num_sms,
                async_finish=async_finish,
                allocate_on_comm_stream=allocate_on_comm_stream,
            )
        )
        self.handle = handle
        self.tokens_per_expert = num_tokens_per_expert
        self.dispatched_indices = dispatched_indices
        self.dispatched_probs = dispatched_probs

        return hidden_states

    def combine(
        self,
        hidden_states: torch.Tensor,
        async_finish: bool = False,
        allocate_on_comm_stream: bool = False,
    ) -> torch.Tensor:
        hidden_states, _ = deepepv2_combine(
            self.buffer,
            hidden_states,
            self.handle,
            num_sms=self.num_sms,
            async_finish=async_finish,
            allocate_on_comm_stream=allocate_on_comm_stream,
        )
        self.handle = None
        self.dispatched_indices = None
        self.dispatched_probs = None
        return hidden_states


class _NCCLEPManager(_DispatchManager):
    """A manager class to handle dispatch/combine for MoE models using the NCCL Expert
    Parallelism backend, via TransformerEngine's transformer_engine.pytorch.ep API
    (wrapped in fused_a2a.py).

    The workflow mirrors the other flex backends:
    (1) setup_metadata(): reconstruct topk indices/probs from the routing map (like DeepEP).
    (2) dispatch(): TE ep_dispatch permutes tokens to expert-major layout and performs the
        all-to-all in one step, returning a packed receive buffer + per-expert counts.
    (3) get_permuted_hidden_states_by_experts(): pass-through; the receive buffer is already
        expert-major and is exactly what the experts consume.
    (4) get_restored_hidden_states_by_experts(): pass-through; the expert output is already what
        TE ep_combine reads from.
    (5) combine(): TE ep_combine scatters expert outputs back to the original tokens.

    moe_expert_rank_capacity_factor selects the mode: set for static shapes (fixed receive
    buffer, CUDA-graph capturable, needs the fused grouped GEMM), unset for eager (TE sizes the
    receive buffer per step from the actual received-token count).

    The TE NCCL EP context (a single EpBuffer) and the process-wide bootstrap are created
    lazily on the first dispatch, when the local token count is known.
    """

    # Zero-copy shared symm buffers, allocated once and reused across all layers/microbatches
    # (class-level so every per-layer manager shares one set). _zc_fwd_token_buf is the forward symm
    # buffer combine reads (the fc2 output); _zc_bwd_token_buf holds the backward grad.
    #  - fp8/fp4 (mxfp8 CuTe DSL grouped GEMM, Blackwell+): recv_tokens dies after FC1 quantizes it,
    #    so _zc_fwd_token_buf doubles as the dispatch recv_tokens; mcore also holds the dispatch
    #    probs (_zc_recv_topk_weights_buf) -- TE allocates nothing.
    #  - bf16 (op-fuser GroupedLinear GEMM, Hopper+): recv_tokens is the saved activation and
    #    can't double-duty, so TE pools the per-call recv_tokens/topk; _zc_fwd_token_buf holds only
    #    the fc2 output.
    # TODO: move all to TE pool based allocation when symm memory pool supports cuda graph
    _zc_fwd_token_buf = None
    _zc_bwd_token_buf = None
    _zc_recv_topk_weights_buf = None

    def __init__(
        self,
        group: torch.distributed.ProcessGroup,
        num_local_experts: int,
        router_topk: int,
        num_experts: int,
        config: TransformerConfig,
    ):
        """
        Initialize the NCCL EP dispatcher.

        Args:
            group (torch.distributed.ProcessGroup): The process group to use for communication.
                This should be the TPxEP group.
            num_local_experts (int): The number of local experts.
            router_topk (int): The number of experts each token selects (TP-folded).
            num_experts (int): The total number of experts in the group (TP-folded).
            config (TransformerConfig): The configuration for the transformer model.
        """
        self.group = group
        self.num_local_experts = num_local_experts
        self.router_topk = router_topk
        self.num_experts = num_experts
        self.config = config
        # With MoE latent projections, the dispatcher operates on latent-dim tensors
        # (fc1_latent_proj runs before dispatch; see moe_layer.py), so the EP buffers must be
        # sized to the latent dim, not hidden_size.
        self.hidden_dim = config.moe_latent_size or config.hidden_size
        # Per-expert packing alignment for the receive buffer (grouped-GEMM tile)
        self.alignment = get_align_size_for_quantization(config)
        self.moe_expert_rank_capacity_factor = config.moe_expert_rank_capacity_factor
        self.eager = self.moe_expert_rank_capacity_factor is None
        self.zero_copy = config.moe_ncclep_zero_copy
        self._zc_quant = self.zero_copy and bool(config.fp8 or config.fp4)
        # Grown by grow_recv_capacity() after an overflow, to the peak the dropped step needed.
        self._recv_capacity_override = None
        if not self.eager:
            # Accumulated device-side per dispatch, so the happy path never syncs.
            self.over_budget = torch.zeros(1, dtype=torch.bool, device='cuda')
            self.required_recv = torch.zeros(1, dtype=torch.int64, device='cuda')

        if nccl_ep_dispatch is None:
            raise ImportError(
                "TransformerEngine NCCL EP is unavailable. The 'ncclep' backend requires a "
                "TransformerEngine build with NCCL EP support (NVTE_BUILD_WITH_NCCL_EP=1)."
            )
        # [TODO] Add support for drop and pad with the 'ncclep' backend.
        if config.moe_pad_expert_input_to_capacity or config.moe_expert_capacity_factor is not None:
            raise ValueError("drop and pad is not supported yet with the 'ncclep' backend.")

        if self.eager:
            if self.zero_copy:
                raise ValueError(
                    "moe_ncclep_zero_copy requires moe_expert_rank_capacity_factor: the symm-mem "
                    "buffers are a fixed [recv_capacity, hidden] and cannot be resized per step."
                )
        else:
            # Static shapes feed the experts the full receive buffer, so the grouped GEMM must
            # consume the ragged per-expert counts on device and never read the slack tail:
            # moe_grouped_gemm selects the grouped experts and use_transformer_engine_op_fuser
            # fuses FC1+act+FC2 over them (fp8/fp4 via the CuTe DSL fused grouped MLP, bf16 via
            # the op-fuser GroupedLinear grouped-tensor path).
            if not (config.use_transformer_engine_op_fuser and config.moe_grouped_gemm):
                raise ValueError(
                    "moe_expert_rank_capacity_factor with the 'ncclep' backend requires BOTH "
                    "use_transformer_engine_op_fuser and moe_grouped_gemm (the fused grouped GEMM "
                    "over device-side per-expert counts); unset it to use eager mode instead."
                )
            if config.fp8 or config.fp4:
                if torch.cuda.get_device_capability()[0] < 10:
                    raise ValueError(
                        "moe_expert_rank_capacity_factor with the 'ncclep' backend and fp8/fp4 "
                        "requires an sm100+ (Blackwell+) GPU for the CuTe DSL grouped GEMM; unset "
                        "it to use eager mode on older GPUs."
                    )

        self.dispatch_fwd_quant_recipe = get_fp8_recipe_for_a2a(config.moe_dispatch_fwd_dtype)
        self.combine_bwd_quant_recipe = get_fp8_recipe_for_a2a(config.moe_combine_bwd_dtype)

        # Fresh EpBuffer per dispatch, held until the matching combine consumes it. dispatch
        # and combine share one buffer: handle_mem is the routing table that dispatch writes
        # and combine reads. Safe because dispatch i / combine i strictly alternate.
        self._buffer = None
        self._bootstrapped: bool = False
        self._max_tokens_per_rank: Optional[int] = None

        self._recv_capacity: Optional[int] = None

        # Metadata
        self.token_probs: Optional[torch.Tensor] = None
        self.token_indices: Optional[torch.Tensor] = None
        self.dispatched_probs: Optional[torch.Tensor] = None
        self.tokens_per_expert: Optional[torch.Tensor] = None
        self.num_local_tokens: Optional[int] = None
        self._is_thd: bool = False

    def setup_metadata(
        self,
        routing_map: torch.Tensor,
        probs: torch.Tensor,
        padding_mask: Optional[torch.Tensor] = None,
        packed_seq_params: Optional[PackedSeqParams] = None,
    ):
        num_tokens = routing_map.shape[0]
        padding_rows = None
        if padding_mask is not None:
            # The mask is batch-first [b, s] while tokens are flattened from sequence-first
            # [s, b, h] hidden states, so transpose before flattening to line up token rows.
            padding_rows = padding_mask.transpose(0, 1).reshape(-1, 1)
            assert (
                padding_rows.shape[0] == num_tokens
            ), f"padding_mask has {padding_rows.shape[0]} tokens, routing_map has {num_tokens}"
        if routing_map.dtype == torch.bool:
            # Convert the multihot routing map to (topk weights, topk indices).
            probs = probs.reshape(num_tokens, -1)
            self.token_probs, self.token_indices = torch.topk(probs, self.router_topk, dim=-1)
        else:
            self.token_indices, self.token_probs = _compact_route_metadata(routing_map, probs)
        if padding_rows is not None:
            # topk still returns valid ids for a padded row; -1 makes NCCL EP skip the route
            # and combine writes zeros back for the row.
            self.token_indices = self.token_indices.masked_fill(padding_rows, -1)
            self.token_probs = self.token_probs.masked_fill(padding_rows, 0)
        self.num_local_tokens = num_tokens
        # tokens_per_sample marks fixed-length samples (inter-document masking), whose per-rank
        # count is fixed like BSHD; only variable-length packing needs the config bound.
        self._is_thd = (
            packed_seq_params is not None
            and packed_seq_params.qkv_format == "thd"
            and packed_seq_params.tokens_per_sample is None
        )

    def _dispatch_token_bound(self) -> int:
        """Upper bound on the tokens one rank feeds into a dispatch, fixed at bootstrap.

        BSHD microbatches all have the first microbatch's shape. Packed (THD) microbatches vary
        per rank and per step, so the bound comes from the config: max_seqlen_per_dp_cp_rank is
        the per-CP-rank ceiling the mcore packing schedulers enforce, otherwise seq_length is the
        packed length, split over CP. Both are sequence-parallel slices under TP. The bound is
        identical on every rank, as NCCL EP bootstrap requires, so a rank whose input exceeds it
        is a configuration error.
        """
        if not self._is_thd:
            return self.num_local_tokens
        config = self.config
        tp_size = config.tensor_model_parallel_size if config.sequence_parallel else 1
        if config.max_seqlen_per_dp_cp_rank is not None:
            bound = -(-config.max_seqlen_per_dp_cp_rank // tp_size)
            source = "max_seqlen_per_dp_cp_rank"
        elif config.max_seq_length_per_sample is not None:
            bound = -(-config.max_seq_length_per_sample // (config.context_parallel_size * tp_size))
            source = "max_seq_length_per_sample"
        else:
            raise ValueError(
                "The 'ncclep' backend sizes its buffers once from an upper bound on the tokens "
                "per rank, and packed (THD) inputs vary per rank: set "
                "TransformerConfig.max_seq_length_per_sample (the packed sequence length) or "
                "max_seqlen_per_dp_cp_rank."
            )
        if self.num_local_tokens > bound:
            raise RuntimeError(
                f"'ncclep' got {self.num_local_tokens} packed tokens on this rank, above the "
                f"{bound} per-rank bound from {source}; raise max_seqlen_per_dp_cp_rank or "
                "max_seq_length_per_sample to the real per-rank maximum."
            )
        utils.log_single_rank(
            logger, logging.INFO, f"ncclep: max dispatch tokens per rank {bound} from {source}"
        )
        return bound

    def _ensure_bootstrap(self):
        """
        Bootstrap NCCL EP and size the receive buffer on first use or after paged stash rerun
        """
        # A released context always needs a rebuild, and every mode change is paired with one.
        if self._bootstrapped and is_nccl_ep_bootstrapped():
            return
        # PagedStashRunner will set factor to None during rerun to enable eager mode
        self.eager = self.moe_expert_rank_capacity_factor is None
        # TODO: support eager mode with zero_copy
        self.zero_copy = self.config.moe_ncclep_zero_copy and not self.eager
        self._zc_quant = self.zero_copy and bool(self.config.fp8 or self.config.fp4)
        # NCCL EP's HT backend requires max_dispatch_tokens_per_rank to be a multiple of the HT
        # chunk size (64); ncclEpCreateGroup otherwise fails with "invalid usage".
        # (nccl_ep device/hybridep_adapter.cu).
        _HT_TOKENS_PER_CHUNK = 64
        bound = self._dispatch_token_bound()
        self._max_tokens_per_rank = bound + -bound % _HT_TOKENS_PER_CHUNK
        if self.eager:
            self._recv_capacity = None
        else:
            budget = int(
                self._max_tokens_per_rank * self.router_topk * self.moe_expert_rank_capacity_factor
            )
            if self._recv_capacity_override is not None:
                budget = max(budget, self._recv_capacity_override)
            if self.alignment != 0:
                budget += -budget % self.alignment
            self._recv_capacity = budget

        ensure_nccl_ep_bootstrapped(
            self.group,
            num_experts=self.num_experts,
            max_tokens_per_rank=self._max_tokens_per_rank,
            recv_capacity_per_rank=self._recv_capacity,
            hidden_dim=self.hidden_dim,
            num_topk=self.router_topk,
            num_sms=(
                self.config.moe_flex_dispatcher_num_sms
                if self.config.moe_flex_dispatcher_num_sms is not None
                else 0
            ),
            zero_copy=self.zero_copy,
        )
        if self.zero_copy and _NCCLEPManager._zc_bwd_token_buf is None:
            # Allocate once, shared across all managers. These are all persistent.
            if self.config.overlap_moe_expert_parallel_comm:
                # The 1F1B overlap schedule detaches the dispatch input, so autograd hands the
                # dispatch-backward a non-symm clone of the grad_input buffer
                warnings.warn(
                    "moe_ncclep_zero_copy + overlap_moe_expert_parallel_comm (1F1B EP overlap): "
                    "dispatch-backward gradient is not symm-mem-backed under the overlap schedule, "
                    "so it is staged into a symm buffer with one extra copy per dispatch-backward.",
                    stacklevel=2,
                )
            assert (
                not torch.cuda.is_current_stream_capturing()
            ), "zero-copy symm buffers must be allocated before CUDA-graph capture"
            rc, h = self._recv_capacity, self.hidden_dim
            _NCCLEPManager._zc_bwd_token_buf = alloc_ep_symm_buffer(
                (rc, h), torch.bfloat16, self.group
            )
            # The forward buffer combine reads (fc2 output). fp8 also feeds it to dispatch as
            # recv_tokens (dead after FC1 quantize, so it double-duties); bf16 uses it only for fc2.
            _NCCLEPManager._zc_fwd_token_buf = alloc_ep_symm_buffer(
                (rc, h), torch.bfloat16, self.group
            )
            if self._zc_quant:
                # fp8 also owns the dispatch probs buffer (bf16 pools it per-call in TE).
                _NCCLEPManager._zc_recv_topk_weights_buf = alloc_ep_symm_buffer(
                    (rc,), torch.float32, self.group
                )
        self._bootstrapped = True

    def dispatch(
        self,
        hidden_states: torch.Tensor,
        async_finish: bool = True,
        allocate_on_comm_stream: bool = True,
    ) -> torch.Tensor:
        # Note: this needs to stay out of the torch.compile region because TE's ep_bootstrap does
        # opaque ProcessGroup._get_backend()._comm_ptr() access that dynamo cannot trace.
        self._ensure_bootstrap()
        if hidden_states.shape[0] > self._max_tokens_per_rank:
            remedy = (
                "raise max_seqlen_per_dp_cp_rank or max_seq_length_per_sample to the real "
                "per-rank maximum"
                if self._is_thd
                else "non-packed (BSHD) inputs are sized from the first microbatch, so later "
                "microbatches must not carry more tokens per rank"
            )
            raise RuntimeError(
                f"'ncclep' dispatch got {hidden_states.shape[0]} tokens on this rank, above the "
                f"{self._max_tokens_per_rank} its NCCL EP buffers were sized for at bootstrap; "
                f"{remedy}."
            )
        # Fresh buffer per dispatch; held until the matching combine consumes it.
        self._buffer = new_nccl_ep_buffer(
            top_k=self.router_topk,
            max_tokens_per_rank=self._max_tokens_per_rank,
            recv_capacity_per_rank=self._recv_capacity,
            hidden_dim=self.hidden_dim,
            num_local_experts=self.num_local_experts,
            alignment=self.alignment,
            dispatch_fwd_quant_recipe=self.dispatch_fwd_quant_recipe,
            combine_bwd_quant_recipe=self.combine_bwd_quant_recipe,
        )
        # TE requires int64 indices and float32 weights.
        # token_indices/token_probs: [num_local_tokens, router_topk]
        topk_idx = self.token_indices
        topk_weights = self.token_probs.float()
        # hidden_states: [num_local_tokens, H] -> recv_tokens: [recv_rows, H]
        #   tokens_per_expert: [num_local_experts]
        #   dispatched_probs: [recv_rows]
        # recv_rows is the actual number of received tokens in eager mode, otherwise
        # recv_capacity_per_rank.
        recv_tokens, tokens_per_expert, dispatched_probs = nccl_ep_dispatch(
            self._buffer,
            hidden_states,
            topk_idx,
            topk_weights,
            recv_tokens=_NCCLEPManager._zc_fwd_token_buf if self._zc_quant else None,
            recv_topk_weights=(
                _NCCLEPManager._zc_recv_topk_weights_buf if self._zc_quant else None
            ),
        )
        self.tokens_per_expert = tokens_per_expert.to(torch.int64)
        if not self.eager:
            # ep_prepare fills total_recv_tokens from the routing map, before any dropping, so
            # it is the capacity this step actually needed.
            total_recv_tokens = self._buffer.total_recv_tokens
            self.over_budget |= total_recv_tokens > self._recv_capacity
            torch.maximum(self.required_recv, total_recv_tokens, out=self.required_recv)
        # fp8 zero-copy: dispatched_probs aliases the recv_topk_weights symm buffer, which the
        # next layer's dispatch reuses; copy it out so it stays valid through this layer's backward.
        # bf16 gets a fresh per-call pool buffer (not shared), so no copy is needed.
        self.dispatched_probs = dispatched_probs.clone() if self._zc_quant else dispatched_probs
        return recv_tokens

    def grow_recv_capacity(self, new_capacity: int) -> None:
        """Raise the static receive budget to ``new_capacity``, the peak a dropped step needed.

        Applied on the success path after a dropless replay, so the restored static budget covers
        the routing that overflowed instead of dropping again on the next step. Monotonic.
        """
        if self.config.moe_expert_rank_capacity_factor is None:
            return
        # Overflow means total_recv_tokens > _recv_capacity >= the current override, so the
        # peak that triggered it is always strictly larger. Anything else is stale accounting.
        assert new_capacity > (self._recv_capacity_override or 0), (
            f"receive capacity must grow on overflow: peak {new_capacity} is not above the "
            f"current override {self._recv_capacity_override}"
        )
        self._recv_capacity_override = new_capacity
        self._buffer = None
        self._bootstrapped = False

    def get_permuted_hidden_states_by_experts(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return hidden_states, self.dispatched_probs

    def get_number_of_tokens_per_expert(self) -> torch.Tensor:
        '''
        Get the number of tokens per expert.
        '''
        return self.tokens_per_expert

    def get_restored_hidden_states_by_experts(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return hidden_states

    def combine(
        self,
        hidden_states: torch.Tensor,
        async_finish: bool = True,
        allocate_on_comm_stream: bool = True,
    ) -> torch.Tensor:
        # hidden_states: [recv_rows, H] -> [num_local_tokens, H]
        hidden_states = nccl_ep_combine(
            self._buffer,
            hidden_states,
            num_local_tokens=self.num_local_tokens,
            grad_out=_NCCLEPManager._zc_bwd_token_buf,
        )
        # Drop the buffer; backward keeps handle_mem alive via save_for_backward.
        self._buffer = None
        # Release per-iteration metadata.
        self.dispatched_probs = None
        self.tokens_per_expert = None
        return hidden_states


def _release_nccl_ep_symm_buffers() -> None:
    """Drop the shared zero-copy symm buffers, which NCCL EP allocated on its communicator."""
    _NCCLEPManager._zc_fwd_token_buf = None
    _NCCLEPManager._zc_bwd_token_buf = None
    _NCCLEPManager._zc_recv_topk_weights_buf = None


def nccl_ep_release_context() -> None:
    """Release the process-wide NCCL EP context and the shared zero-copy symm buffers.

    Collective, and process-wide rather than per-layer: call it once per rerun transition.
    ``_ensure_bootstrap`` rebuilds both lazily, so the symm-buffer rendezvous lands outside
    CUDA-graph capture.
    """
    _release_nccl_ep_symm_buffers()
    nccl_ep_finalize()


# This module imports fused_a2a, which registered nccl_ep_finalize first, so teardown
# drops the symm buffers before NCCL EP finalizes, as nccl_ep_release_context() does.
register_model_parallel_teardown(TeardownStage.RELEASE_COMMUNICATION, _release_nccl_ep_symm_buffers)


class MoEFlexTokenDispatcher(MoETokenDispatcher):
    """A flexible token dispatcher that abstracts the underlying tensor and expert
    parallelism. It uses a single communication group over all TP and EP ranks,
    making the dispatch logic independent of the specific parallelism strategy.
    """

    def __init__(
        self,
        num_local_experts: int,
        local_expert_indices: List[int],
        config: TransformerConfig,
        pg_collection: Optional[ProcessGroupCollection] = None,
    ):
        """
        Initialize the Flex token dispatcher.

        Args:
            num_local_experts (int): Number of local experts on the current device.
            local_expert_indices (List[int]): Indices of local experts on the current device.
            config (TransformerConfig): Configuration for the transformer model.
            pg_collection (ProcessGroupCollection, optional): Process groups for MoE operations.
        """
        super().__init__(config=config, pg_collection=pg_collection)

        self.num_local_experts = num_local_experts
        self.local_expert_indices = local_expert_indices
        self._comm_manager: _DispatchManager
        if self.config.moe_flex_dispatcher_backend == "deepep":
            assert self.tp_size * self.ep_size > 1, "DeepEP dispatcher requires TPxEP > 1"
            self._comm_manager = _DeepepManager(
                group=self.tp_ep_group,
                num_local_experts=self.num_local_experts,
                router_topk=self.tp_size * self.config.moe_router_topk,
                num_experts=self.tp_size * self.config.num_moe_experts,
                config=self.config,
            )
            self.cudagraph_attrs = ['_comm_manager.token_probs', '_comm_manager.token_indices']
        elif self.config.moe_flex_dispatcher_backend == "deepepv2":
            assert self.tp_size * self.ep_size > 1, "DeepEP v2 dispatcher requires TPxEP > 1"
            self._comm_manager = _DeepepV2Manager(
                group=self.tp_ep_group,
                num_local_experts=self.num_local_experts,
                router_topk=self.tp_size * self.config.moe_router_topk,
                num_experts=self.tp_size * self.config.num_moe_experts,
                config=self.config,
            )
            self.cudagraph_attrs = ['_comm_manager.token_probs', '_comm_manager.token_indices']
        elif self.config.moe_flex_dispatcher_backend == "hybridep":
            manager_cls = (
                _VirtualExpertHybridEPManager
                if self.config.moe_virtual_expert_load_balance
                else _HybridEPManager
            )
            self._comm_manager = manager_cls(
                group=self.tp_ep_group,
                num_local_experts=self.num_local_experts,
                num_experts=self.tp_size * self.config.num_moe_experts,
                config=self.config,
                router_topk=self.tp_size * self.config.moe_router_topk,
            )
            self.cudagraph_attrs = [
                '_comm_manager.token_probs',
                '_comm_manager.routing_map',
                '_comm_manager.topk_idx',
            ]
        elif self.config.moe_flex_dispatcher_backend == "ncclep":
            assert self.tp_size * self.ep_size > 1, "NCCL EP dispatcher requires TPxEP > 1"
            self._comm_manager = _NCCLEPManager(
                group=self.tp_ep_group,
                num_local_experts=self.num_local_experts,
                router_topk=self.tp_size * self.config.moe_router_topk,
                num_experts=self.tp_size * self.config.num_moe_experts,
                config=self.config,
            )
            self.cudagraph_attrs = ['_comm_manager.token_probs', '_comm_manager.token_indices']
        else:
            raise ValueError(
                f"Invalid backend: {self.config.moe_flex_dispatcher_backend}"
                "Please set --moe-flex-dispatcher-backend to deepep, deepepv2, hybridep, or ncclep"
            )

    def reset_transient_forward_state(self) -> None:
        """Delegate to the active communication manager to free its transient
        per-forward routing metadata (see _DispatchManager.reset_transient_forward_state)."""
        self._comm_manager.reset_transient_forward_state()

    def wrap_layer_input(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Attach virtual-expert backward work to the MoE layer input when enabled."""
        return self._comm_manager.wrap_layer_input(hidden_states)

    def finalize_layer_output(self, output: torch.Tensor) -> torch.Tensor:
        """Attach virtual-expert backward work to the MoE layer output when enabled."""
        return self._comm_manager.finalize_layer_output(output)

    def get_expert_zero_copy_buffers(self):
        """NCCL-EP zero-copy: ``(output_buffer, grad_input_buffer)`` — the shared symm buffers the
        experts write the fc2 output / fc1 dgrad into, so combine (fwd) and dispatch (bwd) read and
        scatter them one-sided. ``(None, None)`` for every other backend/mode.

        Returned detached: the op-fuser calls requires_grad_() on its output and returns it,
        so handing it the persistent buffer would permanently mark the shared classvar as requiring
        grad and break the next layer's reuse. The detached view shares storage (zero-copy intact).
        """

        def _detached(name):
            buf = getattr(self._comm_manager, name, None)
            return buf.detach() if buf is not None else None

        # output_buffer (fc2 out / combine in) = _zc_fwd_token_buf; grad_input_buffer (fc1 dgrad /
        # dispatch-bwd scatter) = _zc_bwd_token_buf.
        # Under 1F1B overlap, feeding a symm grad_input_buffer is wasted: the overlap schedule's
        # AccumulateGrad clones the fc1 dgrad into a plain buffer anyway. Return None so the
        # op-fuser writes a plain dgrad;
        dispatch_grad_input = (
            None if self.config.overlap_moe_expert_parallel_comm else _detached("_zc_bwd_token_buf")
        )
        return _detached("_zc_fwd_token_buf"), dispatch_grad_input

    def _initialize_metadata(self, routing_map: torch.Tensor, probs: torch.Tensor) -> torch.Tensor:
        """
        Initialize the routing map and probs to a unified format covering the TPxEP group.
        This design decouples the communication group from underlying model parallelism groups,
        such that the communication strategy of tokens can be agnostic of TP size and EP size.

        Bool routing maps are expanded from [num_local_tokens, num_experts] to
        [num_local_tokens, world_size, num_local_experts]. Dense top-k indices are expanded
        from [num_local_tokens, topk] to [num_local_tokens, topk * expert_tp_size]. With dense
        indices the 'deepep' / 'ncclep' backends get compact [num_local_tokens, topk] probs
        aligned with them (COMPACT_ROUTE_PROBS_FLEX_BACKENDS), which are expanded like the
        indices; all other probs are the router's full [num_local_tokens, num_experts] weights
        and are expanded like a bool map.
        """
        compact_probs = (
            routing_map.dtype != torch.bool
            and self.config.moe_flex_dispatcher_backend in COMPACT_ROUTE_PROBS_FLEX_BACKENDS
        )
        num_local_tokens = routing_map.shape[0]
        world_size = self.tp_size * self.ep_size
        if routing_map.dtype == torch.bool:
            routing_map = (
                routing_map.reshape(num_local_tokens, self.ep_size, 1, self.num_local_experts)
                .expand(-1, -1, self.tp_size, -1)
                .reshape(num_local_tokens, world_size, self.num_local_experts)
            ).contiguous()
        else:
            topk_indices = routing_map.long()
            invalid_routes = topk_indices < 0
            expert_parallel_idx = topk_indices // self.num_local_experts
            local_expert_idx = topk_indices % self.num_local_experts
            tensor_parallel_idx = torch.arange(
                self.tp_size, device=routing_map.device, dtype=topk_indices.dtype
            ).view(1, 1, self.tp_size)
            expanded_indices = (
                expert_parallel_idx.unsqueeze(-1) * self.tp_size + tensor_parallel_idx
            ) * self.num_local_experts + local_expert_idx.unsqueeze(-1)
            expanded_indices = expanded_indices.masked_fill(invalid_routes.unsqueeze(-1), -1)
            routing_map = (
                expanded_indices.reshape(num_local_tokens, -1).to(routing_map.dtype).contiguous()
            )
        if compact_probs:
            if self.tp_size > 1:
                probs = (
                    probs.unsqueeze(-1).expand(-1, -1, self.tp_size).reshape(num_local_tokens, -1)
                )
            return routing_map, probs
        probs = (
            probs.reshape(num_local_tokens, self.ep_size, 1, self.num_local_experts)
            .expand(-1, -1, self.tp_size, -1)
            .reshape(num_local_tokens, world_size, self.num_local_experts)
        ).contiguous()

        return routing_map, probs

    @jit_fuser
    def dispatch_preprocess(
        self,
        hidden_states: torch.Tensor,
        routing_map: torch.Tensor,
        probs: torch.Tensor,
        padding_mask: Optional[torch.Tensor] = None,
        packed_seq_params: Optional[PackedSeqParams] = None,
    ):
        """Initializes routing metadata and prepares tensors for fused dispatch.

        This method reshapes input tensors and processes routing information into a
        unified format, where the routing map is expanded to cover the TPxEP communication domain,
        enabling the token dispatch logic to be agnostic to parallelism strategies.

        Args:
            hidden_states (torch.Tensor): Input hidden states to be processed
            routing_map (torch.Tensor): Map indicating which expert each token should be routed to
            probs (torch.Tensor): Routing probabilities for each token-expert pair
            padding_mask (torch.Tensor, optional): Batch-first [b, s] bool mask of padding
                tokens, as given to the router. Backends that consume routing metadata directly
                (dropless HybridEP, NCCL EP) drop those rows before dispatch; the other backends
                keep their fixed-route layout.
            packed_seq_params (PackedSeqParams, optional): Packed-sequence metadata of the
                microbatch. NCCL EP sizes its per-rank buffers from the config for THD inputs,
                whose token counts vary per rank.

        Returns:
            A tuple of reshaped hidden states and token probabilities.
        """
        self.hidden_shape = hidden_states.shape
        hidden_states = hidden_states.view(-1, self.hidden_shape[-1])

        # Initialize metadata
        if not self.config.moe_virtual_expert_load_balance:
            routing_map, probs = self._initialize_metadata(routing_map, probs)

        self._comm_manager.setup_metadata(
            routing_map, probs, padding_mask=padding_mask, packed_seq_params=packed_seq_params
        )
        return hidden_states, self._comm_manager.token_probs

    def token_dispatch(
        self,
        hidden_states: torch.Tensor,
        probs: Optional[torch.Tensor] = None,
        async_finish: bool = True,
        allocate_on_comm_stream: bool = True,
        dispatch_backward_callback: Callable[[], None] | None = None,
    ):
        """
        Execute fused permutation and AlltoAll communication.

        This method currently leverages DeepEP's fused dispatch kernel, which combines token
        permutation and AlltoAll communication into a single optimized operation.
        The fused approach reduces memory bandwidth requirements and enables better
        overlap between computation and communication operations.

        Args:
            hidden_states (torch.Tensor): Preprocessed hidden states to be dispatched
            probs (torch.Tensor): Routing probabilities (unused in current implementation)
            async_finish (bool): Whether to use asynchronous communication completion
            allocate_on_comm_stream (bool): Whether to allocate buffers on communication stream
            dispatch_backward_callback (Callable, optional): Submit independent work after
                dispatch backward, before its input gradient joins the shared-expert branch.

        Returns:
            A tuple of dispatched tokens and probabilities.
        """
        if self.shared_experts is not None:
            self.shared_experts.wait_current_stream()
        dispatched_hidden_states = self._comm_manager.dispatch(
            hidden_states, async_finish, allocate_on_comm_stream
        )
        if dispatch_backward_callback is not None and dispatched_hidden_states.grad_fn is not None:
            # Managers return the dispatch Function's output directly. Its post-hook
            # submits wgrad before autograd proceeds to the shared-input gradient merge.
            def launch_wgrad(grad_inputs, grad_outputs):
                dispatch_backward_callback()

            dispatched_hidden_states.grad_fn.register_hook(launch_wgrad)
        if self.shared_experts is not None:
            self.shared_experts.pre_forward_comm(hidden_states, wait_current_stream=False)
            self.shared_experts.linear_fc1_forward_and_act(dispatched_hidden_states)

        return dispatched_hidden_states, self._comm_manager.dispatched_probs

    def dispatch_postprocess(self, hidden_states: torch.Tensor, probs: torch.Tensor):
        """Converts dispatched tokens to a per-expert format for expert processing.

        This method transforms the output of the fused dispatch into the tensor
        organization required for the expert computation.

        Args:
            hidden_states (torch.Tensor): Hidden states after fused dispatch
            probs (torch.Tensor): Routing probabilities after fused dispatch

        Returns:
            A tuple of permuted tokens, token counts per expert, and permuted probabilities.
        """
        global_input_tokens, permuted_probs = (
            self._comm_manager.get_permuted_hidden_states_by_experts(hidden_states)
        )
        tokens_per_expert = self._comm_manager.get_number_of_tokens_per_expert()
        return global_input_tokens, tokens_per_expert, permuted_probs

    def combine_preprocess(self, hidden_states: torch.Tensor):
        """Pre-processes hidden states before combining them after expert processing.

        This method restores the hidden states to their original ordering before expert processing
        by using the communication manager's restoration function.
        """
        hidden_states = self._comm_manager.get_restored_hidden_states_by_experts(hidden_states)
        return hidden_states

    def token_combine(
        self,
        hidden_states: torch.Tensor,
        async_finish: bool = True,
        allocate_on_comm_stream: bool = True,
    ):
        """Executes fused un-permutation and communication using DeepEP kernels.

        This is the inverse of the `token_dispatch` operation.

        Args:
            hidden_states (torch.Tensor): Expert outputs ready for combination
            async_finish (bool): Whether to use asynchronous communication completion
            allocate_on_comm_stream (bool): Whether to allocate buffers on communication stream

        Returns:
            Combined tokens after fused un-permutation and communication.
        """
        # Make sure the shared experts fc2 is not overlapped with routed experts GEMM
        # when CUDA_DEVICE_MAX_CONNECTIONS>1.
        if self.shared_experts is not None:
            self.shared_experts.wait_current_stream()
        return self._comm_manager.combine(hidden_states, async_finish, allocate_on_comm_stream)

    def combine_postprocess(self, hidden_states: torch.Tensor):
        """
        Restores the original tensor shape and finalizes the MoE layer output.

        This method performs the final step of the MoE token processing pipeline
        by reshaping the combined tokens back to their original input dimensions.

        Args:
            hidden_states (torch.Tensor): Combined tokens.

        Returns:
            The final MoE layer output reshaped to its original dimensions.
        """
        # The combine was the last reader of this forward's router probabilities.
        self._comm_manager.release_router_probs()
        if self.shared_experts is not None:
            self.shared_experts.linear_fc2_forward(hidden_states)
            self.shared_experts.post_forward_comm()
            hidden_states += self.shared_experts.get_output()
        return hidden_states.view(self.hidden_shape)

    def check_over_budget(self):
        """Check if the dispatcher has exceeded its budget."""
        if hasattr(self._comm_manager, 'over_budget'):
            return self._comm_manager.over_budget
        else:
            return None

    def check_required_capacity(self):
        """Peak per-rank receive capacity the dispatcher needed, or None if it is not tracked."""
        if hasattr(self._comm_manager, 'required_recv'):
            return self._comm_manager.required_recv
        else:
            return None

    def grow_ep_recv_capacity(self, new_capacity: int) -> bool:
        """Grow the backend's receive budget to ``new_capacity`` so an overflowed step can be
        replayed without dropping. Returns whether the backend has such a budget to grow
        (NCCL EP does; HybridEP sizes its buffers per dispatch and returns False)."""
        if hasattr(self._comm_manager, 'grow_recv_capacity'):
            self._comm_manager.grow_recv_capacity(new_capacity)
            return True
        return False

    def invalidate_ep_bootstrap(self) -> None:
        """Force the backend to re-bootstrap on its next dispatch. Call after changing the mode:
        every manager must re-derive it, not just the one that happens to dispatch first."""
        if hasattr(self._comm_manager, '_bootstrapped'):
            self._comm_manager._bootstrapped = False

    def reset_over_budget(self):
        """Reset the accumulated over-budget flag on the communication manager."""
        if hasattr(self._comm_manager, 'over_budget'):
            self._comm_manager.over_budget.fill_(0)
        if hasattr(self._comm_manager, 'required_recv'):
            self._comm_manager.required_recv.fill_(0)
