# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import logging
from abc import ABC, abstractmethod
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from typing import Optional, Sequence, Union

import torch

from megatron.core.inference.moe.sigmoid_topk import HAVE_TRITON as HAVE_SIGMOID_TOPK_KERNEL
from megatron.core.inference.moe.sigmoid_topk import is_sigmoid_topk_supported, sigmoid_topk_routing
from megatron.core.inference.utils import InferenceMode
from megatron.core.jit import jit_fuser
from megatron.core.packed_seq_params import PackedSeqParams, resolve_cp_group, resolve_tp_cp_group
from megatron.core.tensor_observation import is_observing_tensor, observe_tensor
from megatron.core.transformer.cuda_graphs import is_graph_capturing, is_graph_warmup
from megatron.core.transformer.custom_layers.batch_invariant_kernels import (
    is_batch_invariant_mode_enabled,
)
from megatron.core.transformer.module import MegatronModule
from megatron.core.transformer.moe.fused_a2a import HAVE_HYBRIDEP_DENSE_ROUTING
from megatron.core.transformer.moe.moe_logging import get_moe_metrics_tracker
from megatron.core.transformer.moe.moe_utils import (
    COMPACT_ROUTE_PROBS_FLEX_BACKENDS,
    MoEAuxLossAutoScaler,
    ProcessGroupCollection,
    apply_biased_logits,
    apply_random_logits,
    apply_router_token_dropping,
    compute_normalized_router_scores,
    compute_routing_scores_for_aux_loss,
    fused_topk_with_aux_loss_scores,
    fused_topk_with_score_function_supports_topk_indices,
    get_tokens_per_expert_and_token_count,
    qb_dual_update,
    router_gating_linear,
    sinkhorn,
    switch_load_balancing_loss_func,
    topk_routing_with_score_function,
    z_loss_func,
)
from megatron.core.transformer.moe.router_diagnostics import build_router_diagnostics
from megatron.core.transformer.moe.router_replay import RouterReplay
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.utils import log_single_rank

logger = logging.getLogger(__name__)

_HYBRIDEP_INT16_EXPERT_LIMIT = 1 << 15


@dataclass(frozen=True)
class _AuxLossGroupConfig:
    """Process groups used by local aux losses and their metrics."""

    loss_reduce_groups: Sequence[torch.distributed.ProcessGroup]
    metric_reduce_group: Optional[torch.distributed.ProcessGroup]
    metric_avg_group: Optional[torch.distributed.ProcessGroup]
    metric_needs_dp_avg: bool

    @property
    def metric_pre_reduce_groups(self) -> Optional[Sequence[torch.distributed.ProcessGroup]]:
        """Reduce eagerly when runtime CP groups cannot be deferred to the logger."""
        return self.loss_reduce_groups if self.metric_avg_group is not None else None


class Router(ABC, MegatronModule):
    """Base Router class"""

    def __init__(
        self,
        config: TransformerConfig,
        pg_collection: Optional[ProcessGroupCollection] = None,
        is_mtp_layer: bool = False,
        hash_moe_layer_threshold: Optional[int] = None,
    ) -> None:
        """
        Initialize the Router module.

        Args:
            config (TransformerConfig): Configuration object for the Transformer model.
            pg_collection (ProcessGroupCollection, optional): Process groups for MoE operations.
            is_mtp_layer (bool): Flag indicating if this router is part of an MTP layer.
        """
        super().__init__(config)
        self.config = config
        self.num_experts = self.config.num_moe_experts
        self.moe_aux_loss_func = None
        self.layer_number = None
        self.is_mtp_layer = is_mtp_layer
        self.hash_moe_layer_threshold = hash_moe_layer_threshold
        self.tp_group = pg_collection.tp
        self.expt_tp_group = pg_collection.expt_tp
        self.cp_group = pg_collection.cp
        self.tp_cp_group = pg_collection.tp_cp
        self.tp_dp_cp_group = pg_collection.tp_dp_cp

        # Initialize the gate weights.
        # TODO: Add support for GPU initialization, which requires updating the golden values.
        self.weight = torch.nn.Parameter(
            torch.empty((self.config.num_moe_experts, self.config.hidden_size), dtype=torch.float32)
        )
        if self.config.add_bias_linear:
            self.bias = torch.nn.Parameter(
                torch.empty((self.config.num_moe_experts), dtype=torch.float32)
            )
        else:
            self.bias = None
        if self.config.moe_router_skip_muon:
            setattr(self.weight, 'use_muon', False)
            if self.bias is not None:
                setattr(self.bias, 'use_muon', False)
        # If calculate per token loss, we need to scale up moe aux loss by the number of tokens.
        # So we need to know if the model is configured to calculate per token loss.
        self.calculate_per_token_loss = self.config.calculate_per_token_loss
        self.reset_parameters()

    def reset_parameters(self):
        """Reset the router parameters."""
        if self.config.perform_initialization:
            self.config.init_method(self.weight)
            if self.bias is not None:
                self.config.init_method(self.bias)
        self.weight.data = self.weight.data.to(dtype=self.config.params_dtype)
        setattr(self.weight, 'sequence_parallel', self.config.sequence_parallel)
        if self.bias is not None:
            self.bias.data = self.bias.data.to(dtype=self.config.params_dtype)
            setattr(self.bias, 'sequence_parallel', self.config.sequence_parallel)

    def gating(self, input: torch.Tensor):
        """Forward pass of the router gate.

        Args:
            input (torch.Tensor): Input tensor.

        Returns:
            torch.Tensor: Logits tensor.
        """
        if self.weight.device.type == 'cpu':
            # move weights to GPU
            self.weight.data = self.weight.data.to(device=torch.cuda.current_device())
        if self.bias is not None and self.bias.device.type == 'cpu':
            self.bias.data = self.bias.data.to(device=torch.cuda.current_device())

        # Convert to specified datatype for routing computation if enabled
        router_dtype = input.dtype
        if self.config.moe_router_dtype == 'fp32':
            router_dtype = torch.float32
        elif self.config.moe_router_dtype == 'fp64':
            router_dtype = torch.float64
        logits = router_gating_linear(input, self.weight, self.bias, router_dtype)
        return logits

    @abstractmethod
    def routing(self, logits: torch.Tensor):
        """Routing function.

        Args:
            logits (torch.Tensor): Logits tensor.

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: A tuple containing token assignment
            probabilities and mapping.
        """
        raise NotImplementedError("Routing function not implemented.")

    @abstractmethod
    def forward(self, input: torch.Tensor):
        """
        Forward pass of the router.

        Args:
            input (torch.Tensor): Input tensor.
        """
        raise NotImplementedError("Forward function not implemented.")

    def set_layer_number(self, layer_number: int):
        """Set the layer number for the router."""
        self.layer_number = layer_number
        if getattr(self, "router_replay", None) is not None:
            self.router_replay.layer_number = layer_number


class _GlobalAuxLossInBackward(torch.autograd.Function):
    """Identity on the MoE layer output whose backward waits for the global aux loss all-reduce,
    computes the loss and returns its gradient for the router scores.

    The global aux loss changes no forward activation; only its gradient is needed, and only in
    this layer's backward. Deferring the wait and the loss to the backward lets the token-count
    all-reduce overlap the rest of the forward pass. The loss is computed by the same code as the
    synchronous path. The backward waits for the all-reduces of this and any earlier micro-batch
    whose counts are not yet added and adds them in forward order, so the average this loss
    reads, its value and its gradient do not depend on the order in which backward visits the
    micro-batches. A forward whose backward never runs logs no global aux loss, unlike the
    synchronous path, but a later micro-batch's backward still adds its counts.
    """

    @staticmethod
    def forward(ctx, activation, scores_for_aux_loss, router, pending):
        """Return ``activation`` and keep the pending all-reduce for the backward."""
        ctx.router = router
        ctx.pending = pending
        ctx.save_for_backward(scores_for_aux_loss)
        return activation

    @staticmethod
    def backward(ctx, grad_output):
        """Wait for the all-reduce and return the aux loss gradient for the router scores."""
        if ctx.pending is None:
            raise RuntimeError(
                "moe_router_defer_global_aux_loss does not support running the backward of a "
                "MoE layer more than once (retain_graph)"
            )
        (scores_for_aux_loss,) = ctx.saved_tensors
        work, *pending = ctx.pending
        ctx.pending = None
        if work is not None:
            work.wait()
        with torch.enable_grad():
            scores = scores_for_aux_loss.detach().requires_grad_(True)
            # The loss is attached to a scalar stand-in for the activation; its autograd node
            # supplies the aux loss gradient scale regardless of the incoming gradient.
            stand_in = torch.zeros((), device=scores.device, requires_grad=True)
            attached = ctx.router._attach_finished_global_aux_loss(stand_in, scores, *pending)
            (scores_grad,) = torch.autograd.grad(
                attached, scores, grad_outputs=torch.zeros_like(attached)
            )
        return grad_output, scores_grad, None, None


class TopKRouter(Router):
    """Route each token to the top-k experts.

    The workflow of TopKRouter is as follows:
    (1) Calculate the logits by the router gating network.
    (2) Calculate the routing probabilities and map for top-k selection with score function.
    (3) [Optional] Apply token dropping to top-k expert selection.
    (4) [Optional] Apply the auxiliary load balancing loss for the given scores and routing map.

    Naming convention:
        logits: The output logits by the router gating network.
        scores: The scores after score function used to select the experts and calculate aux loss.
        probs: The topk weights used to combined the experts' outputs.
        routing_map: The masked routing map between tokens and experts.
    """

    def __init__(
        self,
        config: TransformerConfig,
        pg_collection: Optional[ProcessGroupCollection] = None,
        is_mtp_layer: bool = False,
        hash_moe_layer_threshold: Optional[int] = None,
    ) -> None:
        """Initialize the zero token dropping router.

        Args:
            config (TransformerConfig): The configuration for the transformer model.
            pg_collection (ProcessGroupCollection, optional): Process groups for MoE operations.
            is_mtp_layer (bool): Flag indicating if this router is part of an MTP layer.
        """
        super().__init__(
            config=config,
            pg_collection=pg_collection,
            is_mtp_layer=is_mtp_layer,
            hash_moe_layer_threshold=hash_moe_layer_threshold,
        )
        self.topk = self.config.moe_router_topk
        self.routing_type = self.config.moe_router_load_balancing_type
        self.score_function = self.config.moe_router_score_function
        self.input_jitter = None
        self.frozen_expert_bias = False
        self.qb_estimation_scope = self.config.moe_router_quantile_balancing_estimation_scope
        self.qb_bias_space = self.config.moe_router_qb_bias_space
        self.register_buffer("qb_logit_span", None, persistent=False)
        self.mtp_layer_number: Optional[int] = None
        self.is_hash_layer = False
        self.register_buffer('tid2eid', None)

        self.enable_expert_bias = self.config.moe_router_enable_expert_bias
        if self.enable_expert_bias:
            self.register_buffer(
                'local_tokens_per_expert',
                torch.zeros(
                    self.config.num_moe_experts,
                    # Keep token counts exact through accumulation and cross-rank reduction.
                    # Float16Module leaves integer buffers in their original dtype.
                    dtype=torch.int64,
                    device=torch.cuda.current_device(),
                ),
                persistent=False,
            )
        else:
            self.local_tokens_per_expert = None

        if self.enable_expert_bias or (
            self.routing_type == "quantile_balancing" and self.qb_estimation_scope == "global_batch"
        ):
            self.register_buffer(
                'expert_bias',
                torch.zeros(
                    self.config.num_moe_experts,
                    dtype=torch.float32,
                    device=torch.cuda.current_device(),
                ),
            )
        else:
            self.expert_bias = None

        # Initialize global tokens per expert for global aux loss
        if self.get_aux_loss_coeff("global_aux_loss") > 0:
            self.register_buffer(
                'global_tokens_per_expert',
                torch.zeros(
                    self.config.num_moe_experts,
                    dtype=torch.float32,
                    device=torch.cuda.current_device(),
                ),
                persistent=False,
            )
            self.register_buffer(
                'ga_steps',
                torch.tensor(0, dtype=torch.float32, device=torch.cuda.current_device()),
                persistent=False,
            )
        else:
            self.global_tokens_per_expert = None
            self.ga_steps = None
        # moe_router_defer_global_aux_loss: set by MoELayer.forward around the router call
        # (defer_global_aux_loss), and the global aux loss inputs whose all-reduce is in flight.
        self._defer_global_aux_loss = False
        self._pending_global_aux_loss = None
        # The deferred global aux losses launched since the last reset, in launch order, as
        # [all-reduce, global counts, average], and how many of them have been added to
        # global_tokens_per_expert (see _fold_deferred_global_counts).
        self._deferred_global_counts = []
        self._num_folded_global_counts = 0

        if self.routing_type == "quantile_balancing" and self.qb_estimation_scope == "global_batch":
            assert not self.is_aux_loss_enabled(), (
                "Quantile balancing handles load balance via the bias update; "
                "aux losses must be disabled (set moe_aux_loss_coeff to 0)."
            )
            self.qb_beta = None
            self.qb_beta_accum = None
            self.qb_beta_count = None
            self.register_buffer(
                'qb_histogram',
                torch.zeros(
                    self.config.num_moe_experts,
                    self.config.moe_router_qb_num_bins,
                    dtype=torch.int32,
                    device=torch.cuda.current_device(),
                ),
                persistent=False,
            )
            initial_bound = (
                self.config.moe_router_qb_logit_initial_bound
                if self.qb_bias_space == "logit"
                else 1.0
            )
            self.register_buffer(
                'qb_bin_bounds',
                torch.tensor(
                    [-initial_bound, initial_bound],
                    dtype=torch.float32,
                    device=torch.cuda.current_device(),
                ),
            )
            if self.qb_bias_space == "logit":
                self.qb_logit_span = torch.zeros(
                    (), dtype=torch.float32, device=torch.cuda.current_device()
                )
        # Quantile balancing replaces the aux loss with a per-expert bias `qb_beta`.
        # `qb_beta_accum`/`qb_beta_count` collect the per-microbatch quantile, reduced
        # and reset each global batch.
        elif self.routing_type == "quantile_balancing":
            assert not self.is_aux_loss_enabled(), (
                "Quantile balancing handles load balance via the bias update; "
                "aux losses must be disabled (set moe_aux_loss_coeff to 0)."
            )
            self.register_buffer(
                'qb_beta',
                torch.zeros(
                    self.config.num_moe_experts,
                    dtype=torch.float32,
                    device=torch.cuda.current_device(),
                ),
            )
            self.register_buffer(
                'qb_beta_accum',
                torch.zeros(
                    self.config.num_moe_experts,
                    dtype=torch.float32,
                    device=torch.cuda.current_device(),
                ),
                persistent=False,
            )
            self.register_buffer(
                'qb_beta_count',
                torch.zeros((), dtype=torch.long, device=torch.cuda.current_device()),
                persistent=False,
            )
            self.qb_histogram = None
            self.qb_bin_bounds = None
        else:
            self.qb_beta = None
            self.qb_beta_accum = None
            self.qb_beta_count = None
            self.qb_histogram = None
            self.qb_bin_bounds = None

        self.router_replay = None
        if self.config.moe_enable_routing_replay:
            self.router_replay = RouterReplay(is_mtp_layer=self.is_mtp_layer)

    def set_layer_number(self, layer_number: int):
        """Set the layer number and initialize hash routing for eligible layers."""
        super().set_layer_number(layer_number)
        hash_moe_layer_threshold = self.hash_moe_layer_threshold
        if hash_moe_layer_threshold is None:
            if (
                self.config.is_hybrid_model
                and self.config.moe_num_hash_layers > 0
                and not self.is_mtp_layer
            ):
                raise ValueError("Hybrid hash routing requires an explicit global layer threshold.")
            hash_moe_layer_threshold = self.config.moe_num_hash_layers
        self.is_hash_layer = (
            not self.is_mtp_layer
            and hash_moe_layer_threshold > 0
            and layer_number <= hash_moe_layer_threshold
        )
        if self.is_hash_layer:
            self._initialize_hash_routing()

    def _initialize_hash_routing(self) -> None:
        """Initialize the hash lookup table and disable learned-routing expert bias."""
        if self.tid2eid is None:
            log_single_rank(
                logger,
                logging.WARNING,
                "Hash MoE initialized with a placeholder round-robin token-to-expert table. "
                "Load a trained table from a checkpoint or provide a workload-aware "
                "initialization before training.",
            )
            token_ids = torch.arange(self.config.hash_moe_vocab_size, device=self.weight.device)
            expert_offsets = torch.arange(self.topk, device=token_ids.device)
            self.tid2eid = ((token_ids[:, None] + expert_offsets) % self.num_experts).to(
                torch.int32
            )

        # Dynamic expert bias applies to learned top-k selection, not a fixed lookup table.
        self.enable_expert_bias = False
        self.local_tokens_per_expert = None
        self.expert_bias = None
        # Global QB discovers routers by their histograms. Keep checkpointed qb_bin_bounds.
        self.qb_histogram = None
        self.qb_logit_span = None

    def _maintain_float32_expert_bias(self):
        """
        Maintain the expert bias in float32.

        When using bf16/fp16, the expert bias gets converted to lower precision in Float16Module.
        We keep it in float32 to avoid routing errors when updating the expert_bias.
        """
        if hasattr(self, 'expert_bias') and self.expert_bias is not None:
            if self.expert_bias.dtype != torch.float32:
                self.expert_bias.data = self.expert_bias.data.to(torch.float32)
        # Keep the QB bias in fp32 for the same reason.
        if hasattr(self, 'qb_beta') and self.qb_beta is not None:
            if self.qb_beta.dtype != torch.float32:
                self.qb_beta.data = self.qb_beta.data.to(torch.float32)
        if hasattr(self, 'qb_beta_accum') and self.qb_beta_accum is not None:
            if self.qb_beta_accum.dtype != torch.float32:
                self.qb_beta_accum.data = self.qb_beta_accum.data.to(torch.float32)
        if hasattr(self, 'qb_bin_bounds') and self.qb_bin_bounds is not None:
            if self.qb_bin_bounds.dtype != torch.float32:
                self.qb_bin_bounds.data = self.qb_bin_bounds.data.to(torch.float32)
        if getattr(self, "qb_logit_span", None) is not None:
            if self.qb_logit_span.dtype != torch.float32:
                self.qb_logit_span.data = self.qb_logit_span.data.to(torch.float32)

    def sinkhorn_load_balancing(self, logits: torch.Tensor):
        """Apply sinkhorn routing to the logits tensor.

        Args:
            logits (torch.Tensor): The logits tensor.

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: A tuple containing token assignment
            probabilities and mask.
        """

        def _sinkhorn_activation(logits):
            if self.topk == 1:
                logits = torch.sigmoid(logits)
            else:  # k > 1
                logits = torch.softmax(logits, dim=-1, dtype=torch.float32).type_as(logits)
            return logits

        assert self.config.moe_aux_loss_coeff == 0, "Sinkhorn routing does not support aux loss."
        if self.training:
            with torch.no_grad():
                norm_logits = sinkhorn(
                    logits.to(dtype=torch.float32)
                )  # explicit fp32 conversion for stability
                _, indices = torch.topk(norm_logits, k=self.topk, dim=1)
            logits = _sinkhorn_activation(logits)
        else:
            logits = _sinkhorn_activation(logits)
            _, indices = torch.topk(logits, k=self.topk, dim=1)
        map = torch.zeros_like(logits).int().scatter(1, indices, 1).bool()
        scores = logits * map
        return scores, map

    def quantile_balancing(
        self,
        logits: torch.Tensor,
        dense_output: bool = False,
        packed_seq_params: Optional[PackedSeqParams] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply quantile-balancing (QB) routing to the logits tensor.

        ``micro_batch`` uses the existing exact estimator and ``qb_beta`` state.
        ``global_batch`` accumulates Kimi K3 margin histograms and updates the shared
        router ``expert_bias`` at the global-batch boundary. Auxiliary losses must be
        disabled for either estimator.

        Args:
            logits (torch.Tensor): The logits tensor, shape ``[num_tokens, num_experts]``.
            dense_output (bool): Return selected probabilities and expert IDs as
                ``[num_tokens, topk]`` tensors.
            packed_seq_params: Context-parallel metadata for the current pack.

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: Routing probabilities and either a boolean
            map or compact expert IDs, according to ``dense_output``.
        """
        if self.qb_estimation_scope == "global_batch":
            # Activation checkpointing runs the original forward under no-grad and its
            # recompute under enable-grad, so this gate records each token exactly once.
            accumulate_histogram = (
                self.training and torch.is_grad_enabled() and not self.frozen_expert_bias
            )
            # Match ordinary top-k routing: older TE versions need the unfused path
            # when the dispatcher requests compact expert IDs.
            fused = self.config.moe_router_fusion and (
                not dense_output or fused_topk_with_score_function_supports_topk_indices
            )
            topk_indices = (
                torch.empty(
                    (logits.shape[0], self.topk),
                    dtype=self._dense_route_indices_dtype() or torch.int64,
                    device=logits.device,
                )
                if dense_output and fused
                else None
            )
            probs, routing_map = topk_routing_with_score_function(
                logits,
                self.topk,
                use_pre_softmax=self.config.moe_router_pre_softmax,
                scaling_factor=self.config.moe_router_topk_scaling_factor,
                score_function=self.score_function,
                expert_bias=self.expert_bias,
                fused=fused,
                topk_indices=topk_indices,
                dense_output=dense_output and not fused,
                qb_histogram=self.qb_histogram if accumulate_histogram else None,
                qb_bin_bounds=self.qb_bin_bounds if accumulate_histogram else None,
                # The histogram is only supplied while accumulating, so every pass must
                # use the reference router to stay bitwise identical across passes.
                allow_batch_invariant_sigmoid_topk=False,
                qb_bias_space=self.qb_bias_space,
                qb_logit_span=self.qb_logit_span if accumulate_histogram else None,
            )
            if fused and self._compact_route_probs(dense_output):
                # TE returns compact IDs but full-width probabilities; normalize the pair.
                probs = probs.gather(1, routing_map)
            return probs, routing_map

        assert (
            not self.config.moe_router_fusion
        ), "Quantile balancing routing does not support moe_router_fusion."
        assert (
            self.config.moe_router_num_groups is None and self.config.moe_router_group_topk is None
        ), "Quantile balancing routing does not support group-limited routing."

        local_num_tokens = logits.shape[0]
        # Gather logits across TP/CP so the quantile sees a whole sequence's tokens.
        # The DP reduction and qb_beta update run at the global-batch boundary in
        # finalize_model_grads._update_router_qb_beta.
        gather_group = self.tp_cp_group
        if packed_seq_params is not None and packed_seq_params.local_cp_size is not None:
            # DCP can put unrelated packs inside a static TP/CP group. Gather
            # only this pack; include TP when sequence parallelism shards its tokens.
            gather_group = resolve_cp_group(self.cp_group, packed_seq_params)
            if self.config.sequence_parallel and self.tp_group.size() > 1:
                gather_group = resolve_tp_cp_group(
                    self.tp_cp_group,
                    packed_seq_params,
                    sequence_parallel=True,
                    tp_group=self.tp_group,
                )
        gather_size = gather_group.size() if gather_group is not None else 1

        should_update_beta = self.training and torch.is_grad_enabled()

        with torch.no_grad():
            logits_fp32 = logits.detach().to(dtype=torch.float32)

            if gather_size > 1:
                full_logits = torch.empty(
                    (local_num_tokens * gather_size, self.config.num_moe_experts),
                    dtype=logits_fp32.dtype,
                    device=logits_fp32.device,
                )
                torch.distributed.all_gather_into_tensor(
                    full_logits, logits_fp32.contiguous(), group=gather_group
                )
                gather_rank = torch.distributed.get_rank(group=gather_group)
            else:
                full_logits = logits_fp32
                gather_rank = 0

            # Route with the previous batch's qb_beta; in training, accumulate this
            # microbatch's quantile for the next update.
            full_indices, beta_local = qb_dual_update(
                full_logits, self.topk, self.qb_beta, update_beta=should_update_beta
            )
            if should_update_beta:
                self.qb_beta_accum.add_(beta_local)
                self.qb_beta_count.add_(1)

            # Take this rank's rows (all_gather orders rows by rank).
            if gather_size > 1:
                indices = full_indices[
                    gather_rank * local_num_tokens : (gather_rank + 1) * local_num_tokens
                ].contiguous()
            else:
                indices = full_indices

        # QB only picks the experts; reuse the shared score function for the probs.
        return topk_routing_with_score_function(
            logits,
            self.topk,
            use_pre_softmax=self.config.moe_router_pre_softmax,
            scaling_factor=self.config.moe_router_topk_scaling_factor,
            score_function=self.score_function,
            fused=self.config.moe_router_fusion,
            precomputed_indices=indices,
            dense_output=dense_output,
        )

    def get_aux_loss_coeff(self, aux_loss_type: str) -> float:
        """Return the aux loss coeff for the given auxiliary loss type.
        If the auxiliary loss type is not found, return 0.0.
        """
        if isinstance(self.routing_type, str):
            if self.routing_type == aux_loss_type:
                return self.config.moe_aux_loss_coeff
        if isinstance(self.routing_type, list):
            try:
                idx = self.routing_type.index(aux_loss_type)
                return self.config.moe_aux_loss_coeff[idx]
            except ValueError:
                return 0.0
        return 0.0

    def is_aux_loss_enabled(self) -> bool:
        """Check if the auxiliary loss is enabled."""
        for aux_loss_type in ["aux_loss", "seq_aux_loss", "global_aux_loss"]:
            if self.get_aux_loss_coeff(aux_loss_type) > 0:
                return True
        return False

    def _dense_route_indices_dtype(self) -> Optional[torch.dtype]:
        """Return the top-k index dtype for TE megakernel, MoonEP, or a supported Flex backend."""
        config = self.config
        # TE requires compact pairs for both learned and hash routing, independent of Flex.
        if config.moe_megakernel_backend == "te":
            return torch.int64
        if config.moe_megakernel_backend is not None:
            return None
        fused_dense_routing = (
            config.moe_token_dispatcher_type == "flex"
            and config.moe_expert_capacity_factor is None
            and config.moe_router_fusion
            and fused_topk_with_score_function_supports_topk_indices
            and not self.is_hash_layer
            and self.routing_type != "sinkhorn"
        )
        backend = config.moe_flex_dispatcher_backend

        if config.moe_virtual_expert_load_balance:
            # The MoonEP planner consumes int64 IDs for every routing mode.
            return torch.int64
        elif fused_dense_routing and backend in COMPACT_ROUTE_PROBS_FLEX_BACKENDS:
            return torch.int64
        elif (
            fused_dense_routing
            and backend == "hybridep"
            and config.moe_hybridep_routing_map_mode == "indices"
            and HAVE_HYBRIDEP_DENSE_ROUTING
            and self.expt_tp_group.size() * config.num_moe_experts <= _HYBRIDEP_INT16_EXPERT_LIMIT
        ):
            return torch.int16
        else:
            return None

    def _compact_route_probs(self, dense_output: bool) -> bool:
        """Whether dense top-k indices come with compact [num_tokens, topk] probs.

        The TE megakernel, MoonEP, and the 'deepep' / 'ncclep' Flex backends
        take per-route probs aligned with the dense indices; HybridEP keeps the full-width
        [num_tokens, num_experts] probs. The layout follows from the config alone.
        """
        return dense_output and (
            self.config.moe_megakernel_backend == "te"
            or self.config.moe_virtual_expert_load_balance
            or self.config.moe_flex_dispatcher_backend in COMPACT_ROUTE_PROBS_FLEX_BACKENDS
        )

    def _apply_aux_loss(
        self,
        probs: torch.Tensor,
        scores_for_aux_loss: torch.Tensor,
        routing_map: Optional[torch.Tensor],
        with_padding_mask: bool = False,
        packed_seq_params: Optional[PackedSeqParams] = None,
        local_tokens_per_expert: Optional[torch.Tensor] = None,
    ):
        """Apply the auxiliary loss for the given scores and routing map.

        local_tokens_per_expert, if given, is ``routing_map.sum(dim=0)`` computed by the fused
        router; routing_map is then None.
        """
        aux_loss_coeff = self.get_aux_loss_coeff("aux_loss")
        if aux_loss_coeff == 0:
            return probs

        aux_loss_groups = self._get_aux_loss_groups(packed_seq_params)
        global_tokens_per_expert, local_num_tokens, total_num_tokens = (
            get_tokens_per_expert_and_token_count(
                routing_map=routing_map,
                reduce_group=aux_loss_groups.loss_reduce_groups,
                topk=self.topk,
                with_padding_mask=with_padding_mask,
                local_tokens_per_expert=local_tokens_per_expert,
                num_local_tokens=scores_for_aux_loss.shape[0],
            )
        )

        aux_loss = switch_load_balancing_loss_func(
            probs=scores_for_aux_loss,
            tokens_per_expert=global_tokens_per_expert,
            total_num_tokens=total_num_tokens,
            topk=self.topk,
            num_experts=self.config.num_moe_experts,
            moe_aux_loss_coeff=aux_loss_coeff,
            fused=self.config.moe_router_aux_loss_fusion,
            deterministic=self.config.deterministic_mode,
        )
        probs = self.attach_and_log_load_balancing_loss(
            probs,
            aux_loss_coeff,
            aux_loss,
            "load_balancing_loss",
            aux_loss_groups.metric_reduce_group,
            avg_group=aux_loss_groups.metric_avg_group,
            needs_dp_avg=aux_loss_groups.metric_needs_dp_avg,
            valid_token_count=local_num_tokens,
            aux_loss_logging_reduce_groups=aux_loss_groups.metric_pre_reduce_groups,
            aux_loss_scale_reduce_groups=aux_loss_groups.loss_reduce_groups,
            aux_loss_scale_num_tokens=total_num_tokens,
        )
        return probs

    def _apply_seq_aux_loss(
        self,
        probs: torch.Tensor,
        scores_for_aux_loss: torch.Tensor,
        routing_map: Optional[torch.Tensor],
        seq_length: int,
        bsz: int,
        with_padding_mask: bool = False,
        packed_seq_params: Optional[PackedSeqParams] = None,
        local_tokens_per_expert: Optional[torch.Tensor] = None,
    ):
        """Apply the sequence-level auxiliary loss for the given scores and routing map.

        To calculate the sequence-level aux loss, we reshape the batch_size dimension to
        experts dimension. The resulted loss by switch_load_balancing_loss_func is equal
        to the sum of aux loss for each sequence in the batch. And then we divide the aux
        loss by the batch size to get averaged aux loss.

        local_tokens_per_expert, if given, is ``routing_map.sum(dim=0)`` computed by the fused
        router for bsz == 1; routing_map is then None.
        """
        seq_aux_loss_coeff = self.get_aux_loss_coeff("seq_aux_loss")
        if seq_aux_loss_coeff == 0:
            return probs

        scores_for_aux_loss = scores_for_aux_loss.reshape(seq_length, -1)
        if routing_map is not None:
            routing_map = routing_map.reshape(seq_length, -1)
        else:
            assert bsz == 1, "precomputed tokens per expert need bsz == 1 for the seq aux loss"

        aux_loss_groups = self._get_aux_loss_groups(packed_seq_params)
        global_tokens_per_expert, local_num_tokens, total_num_tokens = (
            get_tokens_per_expert_and_token_count(
                routing_map=routing_map,
                reduce_group=aux_loss_groups.loss_reduce_groups,
                with_padding_mask=with_padding_mask,
                topk=self.topk * bsz,
                local_tokens_per_expert=local_tokens_per_expert,
                num_local_tokens=seq_length,
            )
        )

        # local_num_tokens is per-sequence (bsz is folded into the expert dim above) and floors
        # uneven padding, so per-token-loss scaling uses the physical valid-token count instead.
        num_valid_tokens = routing_map.sum() // self.topk if with_padding_mask else seq_length * bsz

        aux_loss = (
            switch_load_balancing_loss_func(
                probs=scores_for_aux_loss,
                tokens_per_expert=global_tokens_per_expert,
                total_num_tokens=total_num_tokens,
                topk=self.topk,
                num_experts=self.config.num_moe_experts,
                moe_aux_loss_coeff=seq_aux_loss_coeff,
                fused=self.config.moe_router_aux_loss_fusion,
                deterministic=self.config.deterministic_mode,
            )
            / bsz
        )

        probs = self.attach_and_log_load_balancing_loss(
            probs,
            seq_aux_loss_coeff,
            aux_loss,
            "seq_load_balancing_loss",
            aux_loss_groups.metric_reduce_group,
            avg_group=aux_loss_groups.metric_avg_group,
            needs_dp_avg=aux_loss_groups.metric_needs_dp_avg,
            valid_token_count=num_valid_tokens,
            aux_loss_logging_reduce_groups=aux_loss_groups.metric_pre_reduce_groups,
            aux_loss_scale_reduce_groups=aux_loss_groups.loss_reduce_groups,
        )
        return probs

    def _apply_global_aux_loss(
        self,
        probs: torch.Tensor,
        scores_for_aux_loss: torch.Tensor,
        routing_map: Optional[torch.Tensor],
        with_padding_mask: bool = False,
        local_tokens_per_expert: Optional[torch.Tensor] = None,
    ):
        """Apply the global auxiliary loss for the given scores and routing map.

        local_tokens_per_expert, if given, is ``routing_map.sum(dim=0)`` computed by the fused
        router; routing_map is then None.
        """
        global_aux_loss_coeff = self.get_aux_loss_coeff("global_aux_loss")
        if global_aux_loss_coeff == 0:
            return probs

        if (
            self._defer_global_aux_loss
            and self.training
            and torch.is_grad_enabled()
            and not (
                torch.cuda.is_current_stream_capturing()
                or is_graph_capturing()
                or is_graph_warmup()
            )
        ):
            # Launch the all-reduce now; finish_deferred_global_aux_loss, called on the MoE layer
            # output, has the layer's backward wait for it and compute the loss. When the router
            # is recomputed (full recompute, or "moe" in recompute_modules), the first forward
            # runs without grad and computes no aux loss, so the recomputed forward launches the
            # all-reduce and the counts are added in recompute order, as on the synchronous path.
            if self._pending_global_aux_loss is not None:
                raise RuntimeError("the previous deferred global aux loss was not finished")
            if local_tokens_per_expert is None:
                local_tokens_per_expert = routing_map.sum(dim=0)
            # The all-reduce runs in place on this new tensor.
            counts = local_tokens_per_expert.clone()
            work = None
            if self.tp_dp_cp_group.size() > 1:
                work = torch.distributed.all_reduce(
                    counts, group=self.tp_dp_cp_group, async_op=True
                )
            if with_padding_mask:
                local_num_tokens = local_tokens_per_expert.sum() // self.topk
            else:
                local_num_tokens = (
                    routing_map.shape[0]
                    if routing_map is not None
                    else scores_for_aux_loss.shape[0]
                )
            # The backward adds the counts in launch order (see _fold_deferred_global_counts).
            self._deferred_global_counts.append([work, counts, None])
            self._pending_global_aux_loss = (
                work,
                scores_for_aux_loss,
                self._deferred_global_counts,
                len(self._deferred_global_counts) - 1,
                local_num_tokens,
                with_padding_mask,
            )
            return probs

        # Add any deferred counts launched earlier in this step first, so the synchronous call
        # sees the same running sum as on the synchronous path (waits for their all-reduces).
        # Megatron's training loop does not mix the two paths within a step (CUDA-graph warmup
        # and capture run after the reset); this keeps the running sum right if a caller does.
        # No-op when nothing is deferred.
        self._fold_deferred_global_counts(len(self._deferred_global_counts) - 1)
        # Use unified function to compute tokens_per_expert and num_tokens
        global_tokens_per_expert, local_num_tokens, total_num_tokens = (
            get_tokens_per_expert_and_token_count(
                routing_map=routing_map,
                reduce_group=self.tp_dp_cp_group,
                with_padding_mask=with_padding_mask,
                topk=self.topk,
                local_tokens_per_expert=local_tokens_per_expert,
                num_local_tokens=scores_for_aux_loss.shape[0],
            )
        )
        return self._attach_global_aux_loss(
            probs, scores_for_aux_loss, global_tokens_per_expert, local_num_tokens, total_num_tokens
        )

    @contextmanager
    def defer_global_aux_loss(self):
        """Within this context, the global aux loss of a training forward launches its
        all-reduce asynchronously and returns the probs without the loss attached; the caller
        passes the MoE layer output to ``finish_deferred_global_aux_loss`` before leaving it.
        If the context exits with an exception, the pending all-reduce is waited for and the
        loss dropped. No-op unless ``moe_router_defer_global_aux_loss`` is set."""
        self._defer_global_aux_loss = self.config.moe_router_defer_global_aux_loss
        try:
            yield
        except BaseException:
            if self._pending_global_aux_loss is not None:
                work = self._pending_global_aux_loss[0]
                self._pending_global_aux_loss = None
                if work is not None:
                    work.wait()
            raise
        finally:
            self._defer_global_aux_loss = False

    def finish_deferred_global_aux_loss(self, activation: torch.Tensor) -> torch.Tensor:
        """Finish the global aux loss launched under ``defer_global_aux_loss``. Returns
        ``activation`` wrapped so that its backward waits for the all-reduce and adds the loss
        gradient, or, for a router without gradients, waits now and attaches the loss. Returns
        ``activation`` unchanged when nothing is pending."""
        if self._pending_global_aux_loss is None:
            return activation
        work, scores_for_aux_loss, *pending = self._pending_global_aux_loss
        self._pending_global_aux_loss = None
        # The loss only feeds the backward pass, so wait for the all-reduce there.
        if scores_for_aux_loss.requires_grad:
            return _GlobalAuxLossInBackward.apply(
                activation, scores_for_aux_loss, self, (work, *pending)
            )
        if work is not None:
            work.wait()
        return self._attach_finished_global_aux_loss(activation, scores_for_aux_loss, *pending)

    def _fold_deferred_global_counts(self, index: int):
        """Add the global counts of the deferred global aux losses up to ``index`` that have not
        been added yet, in launch order, with the same ops on the same buffers (in their dtype,
        bf16 under Float16Module) as the synchronous path, and keep each one's running average.
        Waits for the all-reduces it adds."""
        entries = self._deferred_global_counts
        while self._num_folded_global_counts <= index:
            entry = entries[self._num_folded_global_counts]
            if entry[0] is not None:
                entry[0].wait()
            self.global_tokens_per_expert += entry[1]
            self.ga_steps += 1
            entry[2] = self.global_tokens_per_expert / self.ga_steps
            self._num_folded_global_counts += 1

    def _attach_finished_global_aux_loss(
        self,
        activation: torch.Tensor,
        scores_for_aux_loss: torch.Tensor,
        entries: list,
        index: int,
        local_num_tokens: Union[int, torch.Tensor],
        with_padding_mask: bool,
    ) -> torch.Tensor:
        """Attach the deferred global aux loss launched as entry ``index`` of ``entries`` once its
        all-reduce has completed, with the running average after its counts were added."""
        # finalize_model_grads resets the tracker at the end of the step, so every deferred
        # backward must run before it.
        if entries is not self._deferred_global_counts:
            raise RuntimeError(
                "the global aux loss tracker was reset before a deferred global aux loss finished"
            )
        self._fold_deferred_global_counts(index)
        _, global_tokens_per_expert, averaged_tokens_per_expert = entries[index]
        if with_padding_mask:
            total_num_tokens = global_tokens_per_expert.sum() // self.topk
        else:
            total_num_tokens = local_num_tokens * self.tp_dp_cp_group.size()
        return self._attach_global_aux_loss(
            activation,
            scores_for_aux_loss,
            global_tokens_per_expert,
            local_num_tokens,
            total_num_tokens,
            averaged_tokens_per_expert=averaged_tokens_per_expert,
        )

    def _attach_global_aux_loss(
        self,
        activation: torch.Tensor,
        scores_for_aux_loss: torch.Tensor,
        global_tokens_per_expert: torch.Tensor,
        local_num_tokens: Union[int, torch.Tensor],
        total_num_tokens: Union[int, torch.Tensor],
        averaged_tokens_per_expert: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute the global aux loss and attach it to ``activation``. A deferred loss passes
        ``averaged_tokens_per_expert``, whose counts were already accumulated; otherwise the
        global token counts are accumulated here and the loss uses their running average."""
        global_aux_loss_coeff = self.get_aux_loss_coeff("global_aux_loss")
        if averaged_tokens_per_expert is None:
            self.global_tokens_per_expert += global_tokens_per_expert
            self.ga_steps += 1
            averaged_tokens_per_expert = self.global_tokens_per_expert / self.ga_steps

        global_aux_loss = switch_load_balancing_loss_func(
            probs=scores_for_aux_loss,
            tokens_per_expert=averaged_tokens_per_expert,
            total_num_tokens=total_num_tokens,
            topk=self.topk,
            num_experts=self.config.num_moe_experts,
            moe_aux_loss_coeff=global_aux_loss_coeff,
            fused=self.config.moe_router_aux_loss_fusion,
            deterministic=self.config.deterministic_mode,
        )

        # The token counts are reduced over tp_dp_cp_group, so each rank holds a partial term
        # and the partials sum to the global-batch loss across DP too. Gradient finalization
        # assumes every DP rank holds a full loss:
        # - Without per-token loss, the router gradient ends up averaged over DP (DDP divides
        #   by the dp_cp size; the schedule's loss scale restores the CP factor). Multiply the
        #   attached loss by dp_size to cancel that average, and scale the coefficient alike so
        #   the logged value is unchanged.
        # - With per-token loss, weight the loss by the tp_dp_cp-reduced token count it covers,
        #   not by the DP-local count.
        if not self.calculate_per_token_loss:
            dp_size = self.tp_dp_cp_group.size() // self.tp_cp_group.size()
            global_aux_loss = global_aux_loss * dp_size
            global_aux_loss_coeff = global_aux_loss_coeff * dp_size

        return self.attach_and_log_load_balancing_loss(
            activation,
            global_aux_loss_coeff,
            global_aux_loss,
            "global_load_balancing_loss",
            self.tp_dp_cp_group,
            needs_dp_avg=False,
            valid_token_count=local_num_tokens,
            aux_loss_scale_num_tokens=total_num_tokens,
        )

    def _get_aux_loss_groups(
        self, packed_seq_params: Optional[PackedSeqParams] = None
    ) -> _AuxLossGroupConfig:
        """Return the runtime groups for local MoE aux-loss statistics."""
        if packed_seq_params is not None and packed_seq_params.local_cp_size is not None:
            runtime_cp_group = resolve_cp_group(self.cp_group, packed_seq_params)
            assert runtime_cp_group is not None
            if runtime_cp_group.size() == 1:
                loss_reduce_groups = (self.tp_group,)
            else:
                loss_reduce_groups = (runtime_cp_group, self.tp_group)

            return _AuxLossGroupConfig(
                loss_reduce_groups=loss_reduce_groups,
                metric_reduce_group=None,
                metric_avg_group=self.tp_dp_cp_group,
                metric_needs_dp_avg=False,
            )

        return _AuxLossGroupConfig(
            loss_reduce_groups=(self.tp_cp_group,),
            metric_reduce_group=self.tp_cp_group,
            metric_avg_group=None,
            metric_needs_dp_avg=True,
        )

    def attach_and_log_load_balancing_loss(
        self,
        activation: torch.Tensor,
        aux_loss_coeff: float,
        aux_loss: torch.Tensor,
        aux_loss_name: str,
        reduce_group: Optional[torch.distributed.ProcessGroup],
        avg_group: Optional[torch.distributed.ProcessGroup] = None,
        needs_dp_avg: bool = True,
        valid_token_count: Optional[Union[int, torch.Tensor]] = None,
        aux_loss_logging_reduce_groups: Optional[Sequence[torch.distributed.ProcessGroup]] = None,
        aux_loss_scale_reduce_groups: Optional[Sequence[torch.distributed.ProcessGroup]] = None,
        aux_loss_scale_num_tokens: Optional[Union[int, torch.Tensor]] = None,
    ):
        """Attach aux loss function to activation and add to logging.

        Args:
            activation (torch.Tensor): Activation tensor to attach the aux loss to.
            aux_loss_coeff (float): Coefficient already applied to aux_loss. The logged value is
                aux_loss / aux_loss_coeff.
            aux_loss (torch.Tensor): Computed aux loss.
            aux_loss_name (str): Name of the aux loss for logging.
            reduce_group (torch.distributed.ProcessGroup, optional): Deferred metric sum group.
            avg_group (torch.distributed.ProcessGroup, optional): Deferred metric average group.
            needs_dp_avg (bool): Whether to average this metric across DP ranks after reduce_group.
            valid_token_count (int or torch.Tensor, optional): Number of valid tokens excluding
                padding tokens. Can be a Python int or a torch.Tensor (typically 0-d tensor).
                If None, uses activation.shape[0]. Defaults to None.
            aux_loss_logging_reduce_groups (Sequence[torch.distributed.ProcessGroup], optional):
                Groups the logged metric is all-reduced over, in order, before it is recorded.
                Defaults to None (no pre-reduction).
            aux_loss_scale_reduce_groups (Sequence[torch.distributed.ProcessGroup], optional):
                Groups the valid-token count is all-reduced over, in order, to form the
                per-token-loss scale. Defaults to None, which uses (reduce_group,).
            aux_loss_scale_num_tokens (int or torch.Tensor, optional): Already-reduced token
                count used directly as the per-token-loss scale, skipping the reduction above.
                Only used when calculate_per_token_loss is set. Defaults to None.
        """
        # When using repeated MTP layers, the loss is counted "mtp_num_layers" times.
        # To avoid accumulating the load balancing loss multiple times, we scale it by
        # 1/mtp_num_layers so the total loss is correct.
        if (
            self.is_mtp_layer
            and self.config.mtp_use_repeated_layer
            and self.config.mtp_num_layers is not None
        ):
            aux_loss = aux_loss / self.config.mtp_num_layers

        # TODO (zijiey): fix the per_layer_logging for MTP, currently it will incorrectly
        # add the aux loss logging value to other layer's since it is difficult to get the
        # correct layer_number for MTP. It does not affect the correctness of the calculation
        # results and the reduced load_balancing_loss logging value.
        num_layers = self.config.num_layers
        if self.config.mtp_num_layers is not None:
            num_layers += self.config.mtp_num_layers

        layer_number = self._get_metric_layer_number()

        metric_value = aux_loss / aux_loss_coeff
        if aux_loss_logging_reduce_groups is not None:
            metric_value = metric_value.detach().clone()
            for group in aux_loss_logging_reduce_groups:
                torch.distributed.all_reduce(metric_value, group=group)

        get_moe_metrics_tracker().record(
            aux_loss_name,
            metric_value,
            layer_number,
            num_layers,
            reduce_group=reduce_group,
            avg_group=avg_group,
            needs_dp_avg=needs_dp_avg,
        )
        if self.calculate_per_token_loss:
            # Finalize-model-grads divides by the global valid-token count. Weight
            # each aux-loss domain by its exact reduced token count; local_count *
            # static_group_size is invalid when Dynamic CP changes group sizes.
            if aux_loss_scale_num_tokens is None:
                num_local_tokens = (
                    valid_token_count if valid_token_count is not None else activation.shape[0]
                )
                if torch.is_tensor(num_local_tokens):
                    aux_loss_scale_num_tokens = num_local_tokens.clone().to(
                        device=activation.device
                    )
                else:
                    # torch.full is a device-side fill; torch.tensor(int, device=cuda) does a
                    # pageable H2D copy that fails inside the moe_router CUDA graph capture.
                    aux_loss_scale_num_tokens = torch.full(
                        (), num_local_tokens, dtype=torch.int64, device=activation.device
                    )
                if aux_loss_scale_reduce_groups is None:
                    assert reduce_group is not None, "reduce_group is required for aux-loss scaling"
                    aux_loss_scale_reduce_groups = (reduce_group,)
                for group in aux_loss_scale_reduce_groups:
                    torch.distributed.all_reduce(aux_loss_scale_num_tokens, group=group)
            activation = MoEAuxLossAutoScaler.apply(
                activation, aux_loss * aux_loss_scale_num_tokens
            )
        else:
            activation = MoEAuxLossAutoScaler.apply(activation, aux_loss)
        return activation

    def _get_metric_layer_number(self) -> int:
        """Map an internal hybrid layer to its enclosing model/MTP metric slot."""
        if not self.is_mtp_layer:
            return self.layer_number

        # Hybrid MTP depths can contain multiple internal sublayers (for example `/WE`).
        # Metrics are allocated per MTP depth, not per internal hybrid sublayer.
        mtp_layer_number = self.mtp_layer_number or self.layer_number
        if self.config.mtp_num_layers is not None:
            mtp_layer_number = min(mtp_layer_number, self.config.mtp_num_layers)
        return mtp_layer_number + self.config.num_layers

    def apply_z_loss(self, logits, padding_mask: Optional[torch.Tensor] = None):
        """Encourages the router's logits to remain small to enhance stability.
        Please refer to the ST-MoE paper (https://arxiv.org/pdf/2202.08906.pdf) for details.

        Args:
            logits (torch.Tensor): The logits of the router.
            padding_mask (torch.Tensor, optional): Boolean mask indicating padding positions.
                                                   Shape [num_tokens]. True = padding,
                                                   False = valid. Defaults to None.

        Returns:
            torch.Tensor: The logits after applying the z-loss.
        """
        if self.config.moe_z_loss_coeff is not None and self.training and torch.is_grad_enabled():
            # Skip Z loss calculations when using torch.no_grad() or checkpointing.
            moe_z_loss_coeff = self.config.moe_z_loss_coeff / self.tp_cp_group.size()
            z_loss = z_loss_func(logits, moe_z_loss_coeff, padding_mask=padding_mask)
            if self.calculate_per_token_loss:
                # Same derivation as in attach_and_log_load_balancing_loss:
                #   - Target final scaling on z_loss gradients: 1 / (num_micro_batches * dp_size).
                #   - In terms of the router's `num_local_tokens`, the total_global_tokens
                #     divisor that finalize_model_grads applies factors as
                #         num_micro_batches * dp_size * (num_local_tokens * tp_cp_group.size()).
                #   - Pre-multiplying z_loss by num_local_tokens * tp_cp_group.size() cancels
                #     that same factor in total_global_tokens, leaving
                #     1 / (num_micro_batches * dp_size) as the effective scaling — the target.
                # The /tp_cp_group.size() on moe_z_loss_coeff above is a separate forward-side
                # correction: z_loss is computed independently on each TP+CP rank's local
                # logits and must be averaged across TP+CP rather than summed.
                # Count valid tokens: sum of inverted mask (False -> True = valid)
                num_local_tokens = (
                    (~padding_mask).sum() if padding_mask is not None else logits.shape[0]
                )
                logits = MoEAuxLossAutoScaler.apply(
                    logits, z_loss * num_local_tokens * self.tp_cp_group.size()
                )
            else:
                logits = MoEAuxLossAutoScaler.apply(logits, z_loss)

            # TODO: repeated-MTP z_loss is scaled after MoEAuxLossAutoScaler.apply(), so this
            # adjusts logging only; move the scaling above the attach point if z_loss is used.
            # When using repeated MTP layers, the same MTP layer is called mtp_num_layers times.
            # To avoid accumulating the z_loss multiple times, we scale it by 1/mtp_num_layers
            # so the total loss is correct.
            if (
                self.is_mtp_layer
                and self.config.mtp_use_repeated_layer
                and self.config.mtp_num_layers is not None
            ):
                z_loss = z_loss / self.config.mtp_num_layers

            num_layers = self.config.num_layers
            if self.config.mtp_num_layers is not None:
                num_layers += self.config.mtp_num_layers

            layer_number = self._get_metric_layer_number()

            get_moe_metrics_tracker().record(
                "z_loss",
                z_loss / moe_z_loss_coeff,
                layer_number,
                num_layers,
                avg_group=self.tp_dp_cp_group,
            )
        return logits

    def apply_input_jitter(self, input: torch.Tensor):
        """Add noise to the input tensor.
        Refer to https://arxiv.org/abs/2101.03961.

        Args:
            input (Tensor): Input tensor.

        Returns:
            Tensor: Jittered input.
        """
        if self.config.moe_input_jitter_eps is not None:
            eps = self.config.moe_input_jitter_eps
            if self.input_jitter is None:
                self.input_jitter = torch.distributions.uniform.Uniform(
                    torch.tensor(1.0 - eps, dtype=input.dtype, device=input.device),
                    torch.tensor(1.0 + eps, dtype=input.dtype, device=input.device),
                ).rsample
            return input * self.input_jitter(input.shape)
        else:
            return input

    @jit_fuser
    def _apply_expert_bias(
        self, routing_map: torch.Tensor, padding_mask: Optional[torch.Tensor] = None
    ):
        """
        Update expert bias and tokens_per_expert
        Prevent extra local tokens accumulation on evaluation or activation recomputation
        """
        if self.enable_expert_bias and torch.is_grad_enabled():
            with torch.no_grad():
                use_dense_indices = routing_map.dtype != torch.bool
                if padding_mask is not None:
                    flat_mask = padding_mask.reshape(-1)
                    assert (
                        flat_mask.shape[0] == routing_map.shape[0]
                    ), f"padding_mask flat {flat_mask.shape} vs routing_map {routing_map.shape}"
                    if not use_dense_indices:
                        routing_map = routing_map & (~flat_mask).unsqueeze(-1)
                if use_dense_indices:
                    # Fixed-shape counting: keep every [num_tokens, topk] slot and give padding
                    # tokens and invalid (-1) routes a zero weight instead of filtering rows,
                    # which would be a data-dependent shape (nonzero + host sync) inside this
                    # compiled function and inside the moe_router CUDA graph scope.
                    expert_indices = routing_map.reshape(-1).to(torch.long)
                    token_counts = torch.ones_like(
                        expert_indices, dtype=self.local_tokens_per_expert.dtype
                    )
                    if padding_mask is not None:
                        valid = (~flat_mask).unsqueeze(-1).expand(-1, routing_map.shape[-1])
                        token_counts = token_counts * valid.reshape(-1).to(token_counts.dtype)
                    invalid_routes = expert_indices < 0
                    expert_indices = expert_indices.masked_fill(invalid_routes, 0)
                    token_counts = token_counts.masked_fill(invalid_routes, 0)
                    if torch.are_deterministic_algorithms_enabled():
                        self.local_tokens_per_expert.index_add_(0, expert_indices, token_counts)
                    else:
                        self.local_tokens_per_expert.scatter_add_(0, expert_indices, token_counts)
                else:
                    self.local_tokens_per_expert += routing_map.sum(dim=0)

    def _hash_routing(
        self, logits: torch.Tensor, input_ids: torch.Tensor, dense_output: bool = False
    ):
        """Route tokens through the token-to-expert lookup table.

        Gating logits still provide the combination weights, while expert selection
        comes from ``tid2eid``.
        """
        if self.score_function == "softmax":
            scores = (
                torch.softmax(logits, dim=-1, dtype=torch.float32)
                if self.config.moe_router_pre_softmax
                else logits
            )
        elif self.score_function == "sigmoid":
            scores = torch.sigmoid(logits.float())
        elif self.score_function == "sqrtsoftplus":
            scores = torch.nn.functional.softplus(logits.float()).sqrt()
        else:
            raise ValueError(f"Invalid score_function: {self.score_function}")

        # Hidden states are flattened from [sequence, batch, hidden], whereas
        # model token IDs arrive as [batch, sequence].
        flat_ids = input_ids.T.reshape(-1)
        assert flat_ids.numel() == logits.shape[0], (
            f"input_ids contains {flat_ids.numel()} tokens, but router logits contain "
            f"{logits.shape[0]}."
        )
        # Token IDs address the real tokenizer vocabulary; reject out-of-range IDs,
        # including negative IDs, without clamping them to another token's experts.
        default_top_indices = self.tid2eid.index_select(0, flat_ids).long()
        if (
            self.config.moe_router_force_load_balancing
            or self.config.moe_router_force_biased is not None
        ):
            # Benchmark forcing must override the fixed table, just as it overrides
            # learned top-k routing.
            default_top_indices = torch.topk(logits, k=self.topk, dim=1).indices

        def _compute_hash_topk(scores, topk, num_groups=None, group_topk=None):
            del topk, num_groups, group_topk
            return scores.gather(1, default_top_indices), default_top_indices

        if self.router_replay is not None:
            probs, top_indices = self.router_replay.get_replay_topk(
                scores, self.topk, default_compute_topk=_compute_hash_topk
            )
        else:
            probs, top_indices = _compute_hash_topk(scores, self.topk)
        if self.score_function == "softmax" and not self.config.moe_router_pre_softmax:
            probs = torch.softmax(probs, dim=-1, dtype=torch.float32)
        elif self.score_function != "softmax" and self.topk > 1:
            probs = probs / (probs.sum(dim=-1, keepdim=True) + 1e-20)
        if self.config.moe_router_topk_scaling_factor:
            probs = probs * self.config.moe_router_topk_scaling_factor

        probs = probs.type_as(logits)

        if dense_output:
            return probs, top_indices

        routing_probs = torch.zeros_like(logits).scatter(1, top_indices, probs)
        routing_map = torch.zeros_like(logits, dtype=torch.bool).scatter(1, top_indices, True)
        return routing_probs, routing_map

    def _use_fused_aux_scores(
        self,
        logits: torch.Tensor,
        padding_mask: Optional[torch.Tensor],
        bsz: int,
        topk_indices_dtype: Optional[torch.dtype],
        observe_router_diagnostics: bool,
    ) -> bool:
        """Whether this call takes the moe_router_fused_aux_scores path."""
        config = self.config
        if not config.moe_router_fused_aux_scores or fused_topk_with_aux_loss_scores is None:
            return False
        routing_types = (
            self.routing_type if isinstance(self.routing_type, list) else [self.routing_type]
        )
        return (
            self.training
            and torch.is_grad_enabled()
            and padding_mask is None
            and not observe_router_diagnostics
            and not self.is_hash_layer
            # dense int64 top-k indices for the 'deepep' / 'ncclep' flex dispatchers
            and topk_indices_dtype == torch.int64
            and config.moe_flex_dispatcher_backend in COMPACT_ROUTE_PROBS_FLEX_BACKENDS
            and not config.moe_virtual_expert_load_balance
            and config.moe_expert_capacity_factor is None
            and self.router_replay is None
            and set(routing_types) <= {"aux_loss", "seq_aux_loss", "global_aux_loss", "none"}
            # TE's fused top-k has no pre-softmax option.
            and not (self.score_function == "softmax" and config.moe_router_pre_softmax)
            # the fused counts are per expert, not per (sequence, expert)
            and (bsz == 1 or self.get_aux_loss_coeff("seq_aux_loss") == 0)
            and (self.expert_bias is None or self.expert_bias.dtype == torch.float32)
            and (not self.enable_expert_bias or self.local_tokens_per_expert.dtype == torch.int64)
        )

    def _fused_aux_scores_routing(
        self,
        logits: torch.Tensor,
        seq_length: int,
        bsz: int,
        packed_seq_params: Optional[PackedSeqParams] = None,
    ):
        """Top-k routing, aux-loss scores and token counts in one TE call.

        TE runs DeepSeek-V3 routing (sigmoid, 256 experts, top-8, optionally 8 groups with group
        top-4) as a single kernel and composes other configurations from its separate router
        kernels, with the same results.

        Produces what the moe_router_fusion + moe_router_aux_loss_fusion path produces, bit for
        bit: compact [num_tokens, topk] probabilities aligned with the returned dense top-k
        indices. With expert TP == 1 they are float32, the dtype the 'deepep' and 'ncclep'
        dispatchers convert them to, so that cast and its backward disappear; with expert TP > 1
        they keep the logits dtype so that the dispatcher's per-TP-rank expansion sums their
        gradient as before.
        """
        probs, top_indices, scores_for_aux_loss, aux_tokens_per_expert = (
            fused_topk_with_aux_loss_scores(
                logits,
                self.topk,
                self.config.moe_router_num_groups,
                self.config.moe_router_group_topk,
                self.config.moe_router_topk_scaling_factor,
                self.score_function,
                self.expert_bias,
                # The expert-bias token counts are accumulated by the kernel.
                tokens_per_expert=self.local_tokens_per_expert if self.enable_expert_bias else None,
                probs_dtype=torch.float32 if self.expt_tp_group.size() == 1 else None,
            )
        )
        probs = self._apply_aux_loss(
            probs,
            scores_for_aux_loss,
            None,
            packed_seq_params=packed_seq_params,
            local_tokens_per_expert=aux_tokens_per_expert,
        )
        probs = self._apply_seq_aux_loss(
            probs,
            scores_for_aux_loss,
            None,
            seq_length,
            bsz,
            packed_seq_params=packed_seq_params,
            local_tokens_per_expert=aux_tokens_per_expert,
        )
        probs = self._apply_global_aux_loss(
            probs, scores_for_aux_loss, None, local_tokens_per_expert=aux_tokens_per_expert
        )
        return probs, top_indices

    def routing(
        self,
        logits: torch.Tensor,
        padding_mask: Optional[torch.Tensor] = None,
        input_ids: Optional[torch.Tensor] = None,
        packed_seq_params: Optional[PackedSeqParams] = None,
    ):
        """Top-k routing function

        Args:
            logits (torch.Tensor): Logits tensor after gating.
            padding_mask (torch.Tensor, optional): Boolean mask of shape `[seq_length, bsz]`.
                `True` marks padding. Defaults to None.
            input_ids (torch.Tensor, optional): Token IDs with shape [batch, sequence].
                Required when this is a hash-routing layer.

        Returns:
            probs (torch.Tensor): Routing probabilities shaped [num_tokens, topk], aligned with
                top-k indices for the TE megakernel, MoonEP, and 'deepep' / 'ncclep' Flex
                (see _compact_route_probs), or [num_tokens, num_experts] otherwise.
            routing_map (torch.Tensor): The mapping of token to experts assignment,
                with shape [num_tokens, num_experts], or dense top-k indices with shape
                [num_tokens, topk] for the TE megakernel, MoonEP and supported Flex backends.
        """
        seq_length, bsz = logits.shape[:2]
        observe_router_diagnostics = is_observing_tensor("router_diagnostics")
        if self.training and observe_router_diagnostics:
            # The compact summaries normalize within each sequence and cannot reconstruct a
            # complete sequence after it has been partitioned across ranks.
            partitioned_sequence_axes = []
            if self.config.sequence_parallel and self.tp_group.size() > 1:
                partitioned_sequence_axes.append("tensor")
            if self.cp_group.size() > 1:
                partitioned_sequence_axes.append("context")
            if partitioned_sequence_axes:
                raise NotImplementedError(
                    "Router diagnostic observations require complete local sequences and do not "
                    "yet support sequence partitioning across "
                    + " and ".join(partitioned_sequence_axes)
                    + " parallel ranks."
                )
        logits = logits.view(-1, self.config.num_moe_experts)

        # Flatten padding_mask to [num_tokens] if provided
        if padding_mask is not None:
            padding_mask = padding_mask.reshape(-1)

        # Apply Z-Loss
        logits = self.apply_z_loss(logits, padding_mask=padding_mask)

        # Calculate probs and routing_map for token dispatching
        topk_indices_dtype = self._dense_route_indices_dtype()
        dense_output = topk_indices_dtype is not None
        if self.config.moe_num_hash_layers > 0:
            assert self.layer_number is not None, (
                "Hash routing requires a layer number. Construct the router through MoELayer "
                "or call set_layer_number() before routing."
            )
        if self._use_fused_aux_scores(
            logits, padding_mask, bsz, topk_indices_dtype, observe_router_diagnostics
        ):
            return self._fused_aux_scores_routing(logits, seq_length, bsz, packed_seq_params)
        if self.is_hash_layer:
            assert input_ids is not None, (
                "input_ids is required for hash-based routing. Pass token IDs through "
                "the model, transformer block, and transformer layer."
            )
            probs, routing_map = self._hash_routing(logits, input_ids, dense_output=dense_output)
        elif self.routing_type == "sinkhorn":
            probs, routing_map = self.sinkhorn_load_balancing(logits)
        elif self.routing_type == "quantile_balancing":
            assert (
                padding_mask is None
            ), "Quantile balancing routing does not support padding masks yet."
            probs, routing_map = self.quantile_balancing(
                logits, dense_output=dense_output, packed_seq_params=packed_seq_params
            )
        else:
            # TE capability controls the implementation, not the requested output format.
            fused = self.config.moe_router_fusion and (
                not dense_output or fused_topk_with_score_function_supports_topk_indices
            )
            topk_indices = (
                torch.empty(
                    (logits.shape[0], self.topk), dtype=topk_indices_dtype, device=logits.device
                )
                if dense_output and fused
                else None
            )
            probs, routing_map = topk_routing_with_score_function(
                logits,
                self.topk,
                use_pre_softmax=self.config.moe_router_pre_softmax,
                num_groups=self.config.moe_router_num_groups,
                group_topk=self.config.moe_router_group_topk,
                scaling_factor=self.config.moe_router_topk_scaling_factor,
                score_function=self.score_function,
                expert_bias=self.expert_bias,
                fused=fused,
                router_replay=self.router_replay,
                topk_indices=topk_indices,
                dense_output=dense_output and not fused,
            )
            if fused and self._compact_route_probs(dense_output):
                # TE returns compact IDs but full-width probabilities; normalize the pair.
                probs = probs.gather(1, routing_map)

        # Apply token dropping to probs and routing_map.
        if self.config.moe_expert_capacity_factor is not None:
            probs, routing_map = apply_router_token_dropping(
                probs,
                routing_map,
                router_topk=self.topk,
                capacity_factor=self.config.moe_expert_capacity_factor,
                drop_policy=self.config.moe_token_drop_policy,
                pad_to_capacity=self.config.moe_pad_expert_input_to_capacity,
            )

        # Reuse the unbiased aux-loss routing calculation for due router diagnostics.
        # Hash assignments come from tid2eid, so learned-routing aux losses do not apply.
        aux_loss_enabled = not self.is_hash_layer and self.is_aux_loss_enabled()
        apply_aux_loss = torch.is_grad_enabled() and aux_loss_enabled
        compute_aux_inputs = self.training and (observe_router_diagnostics or apply_aux_loss)
        if compute_aux_inputs:
            score_context = nullcontext() if apply_aux_loss else torch.no_grad()
            with score_context:
                routing_map_for_aux_loss, scores_for_aux_loss = compute_routing_scores_for_aux_loss(
                    logits,
                    self.topk,
                    self.score_function,
                    fused=self.config.moe_router_aux_loss_fusion,
                    padding_mask=padding_mask,
                )
            if observe_router_diagnostics:
                # Micro-batch QB subtracts beta; global-batch QB adds expert_bias
                # in the configured score or logit units.
                selection_bias = (
                    -self.qb_beta
                    if self.routing_type == "quantile_balancing"
                    and self.qb_estimation_scope == "micro_batch"
                    else self.expert_bias
                )
                actual_routing_map = routing_map
                if actual_routing_map.dtype != torch.bool:
                    # Diagnostics require a [num_tokens, num_experts] boolean map.
                    # Drop invalid routes (-1) and use scatter_add to handle duplicates.
                    valid = actual_routing_map >= 0
                    actual_routing_map = (
                        torch.zeros_like(scores_for_aux_loss, dtype=torch.int32)
                        .scatter_add_(
                            1,
                            actual_routing_map.long().masked_fill(~valid, 0),
                            valid.to(torch.int32),
                        )
                        .bool()
                    )
                diagnostics = build_router_diagnostics(
                    scores_for_aux_loss,
                    routing_map_for_aux_loss,
                    actual_routing_map,
                    selection_bias,
                    seq_length,
                    bsz,
                    padding_mask=padding_mask,
                )
                observe_tensor(
                    self,
                    "router_diagnostics",
                    "router_diagnostics",
                    diagnostics,
                    tp_shard_dim=None,
                    sequence_dim=None,
                    batch_dim=0,
                )
            if apply_aux_loss:
                probs = self._apply_aux_loss(
                    probs,
                    scores_for_aux_loss,
                    routing_map_for_aux_loss,
                    with_padding_mask=padding_mask is not None,
                    packed_seq_params=packed_seq_params,
                )
                probs = self._apply_seq_aux_loss(
                    probs,
                    scores_for_aux_loss,
                    routing_map_for_aux_loss,
                    seq_length,
                    bsz,
                    with_padding_mask=padding_mask is not None,
                    packed_seq_params=packed_seq_params,
                )
                probs = self._apply_global_aux_loss(
                    probs,
                    scores_for_aux_loss,
                    routing_map_for_aux_loss,
                    with_padding_mask=padding_mask is not None,
                )

        # Optionally apply expert bias
        self._apply_expert_bias(routing_map, padding_mask=padding_mask)

        return probs, routing_map

    def reset_global_aux_loss_tracker(self):
        """Reset the global aux loss tracker."""
        if self.global_tokens_per_expert is not None:
            self.global_tokens_per_expert.zero_()
            self.ga_steps.zero_()
        for work, _, _ in self._deferred_global_counts[self._num_folded_global_counts :]:
            if work is not None:
                work.wait()
        # Replace the list rather than clearing it: a deferred backward still holding the old
        # list detects the reset (see _attach_finished_global_aux_loss). The reset also frees
        # the recorded counts, so it must run every step.
        self._deferred_global_counts = []
        self._num_folded_global_counts = 0

    def forward(
        self,
        input: torch.Tensor,
        padding_mask: Optional[torch.Tensor] = None,
        input_ids: Optional[torch.Tensor] = None,
        packed_seq_params: Optional[PackedSeqParams] = None,
    ):
        """
        Forward pass of the router.

        Raw router observations exclude padding when a mask is supplied. Their shape is then
        `[valid_tokens, num_experts]`, with sequence and batch populations both on dimension zero.
        Without a mask, observations retain the original sequence and batch dimensions. Routing
        itself always receives the full logits and the original mask.

        Args:
            input (torch.Tensor): Input tensor.
            padding_mask (torch.Tensor, optional): Boolean mask of shape `[seq_length, bsz]`.
                `True` marks padding. Defaults to None.
            input_ids (torch.Tensor, optional): Token IDs with shape [batch, sequence].
                Required when this is a hash-routing layer.
        """
        self._maintain_float32_expert_bias()

        # Apply input jitter
        input = self.apply_input_jitter(input)
        logits = self.gating(input)
        observe_logits = is_observing_tensor("router_logits")
        observe_scores = is_observing_tensor("router_scores")
        if observe_logits or observe_scores:
            with torch.no_grad():
                observed_logits = logits.detach()
                if padding_mask is not None:
                    observed_logits = observed_logits[~padding_mask]
                tp_shard_dim = 0 if self.config.sequence_parallel else None
                batch_dim = 0 if padding_mask is not None else 1
                if observe_logits:
                    observe_tensor(
                        self,
                        "router_logits",
                        "router_logits",
                        observed_logits,
                        tp_shard_dim=tp_shard_dim,
                        sequence_dim=0,
                        batch_dim=batch_dim,
                    )
                # Materialize the full decision distribution only for a due metric.
                if observe_scores:
                    scores = compute_normalized_router_scores(observed_logits, self.score_function)
                    observe_tensor(
                        self,
                        "router_scores",
                        "router_scores",
                        scores,
                        tp_shard_dim=tp_shard_dim,
                        sequence_dim=0,
                        batch_dim=batch_dim,
                    )

        if self.config.moe_router_force_load_balancing:
            # Apply force load balancing with random logits for benchmark
            logits = apply_random_logits(logits)

        if self.config.moe_router_force_biased is not None:
            # Apply biased logits with shared random bias across all ranks
            logits = apply_biased_logits(
                logits, self.config.moe_router_force_biased, self.layer_number
            )

        probs, routing_map = self.routing(
            logits,
            padding_mask=padding_mask,
            input_ids=input_ids,
            packed_seq_params=packed_seq_params,
        )

        return probs, routing_map

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        """Load the state dict of the router."""
        self._maintain_float32_expert_bias()  # switch to float32 before loading
        # Bias units are not interchangeable. Distinct keys also protect Core callers
        # and distributed checkpoints, which need not carry Megatron training args.
        if self.qb_bias_space == "logit":
            if prefix + "expert_bias" in state_dict:
                raise RuntimeError(
                    "Cannot load score-space expert_bias into logit-space QB; "
                    "recalibrate the bias first."
                )
            state_dict = state_dict.copy()
            for name in ("expert_bias", "qb_bin_bounds"):
                key = prefix + "logit_" + name
                if key in state_dict:
                    state_dict[prefix + name] = state_dict.pop(key)
        elif prefix + "logit_expert_bias" in state_dict:
            raise RuntimeError("Cannot load logit-space QB bias into a score-space router.")
        return super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def _save_to_state_dict(self, destination, prefix, keep_vars):
        """Save the state dict of the router."""
        self._maintain_float32_expert_bias()  # switch to float32 before saving
        super()._save_to_state_dict(destination, prefix, keep_vars)
        if self.qb_bias_space == "logit":
            for name in ("expert_bias", "qb_bin_bounds"):
                if prefix + name in destination:  # Hash layers disable learned expert bias.
                    destination[prefix + "logit_" + name] = destination.pop(prefix + name)


class InferenceTopKRouter(TopKRouter):
    """Inference-only top-k router that strips out training-specific overhead.

    A stripped-down version of TopKRouter that skips z-loss, auxiliary load
    balancing losses, token dropping, and expert bias updates. The _forward()
    method is @torch.compile()'d and returns dense [num_tokens, topk] tensors
    instead of sparse [num_tokens, num_experts] for compatibility with FlashInfer.

    Falls back to the parent TopKRouter.forward() for training or
    non-CUDA-graphed inference iterations.
    """

    def __init__(
        self,
        config: TransformerConfig,
        pg_collection: Optional[ProcessGroupCollection] = None,
        is_mtp_layer: bool = False,
        hash_moe_layer_threshold: Optional[int] = None,
    ) -> None:
        """Initialize the specialized inference top-k router.

        Args:
            config (TransformerConfig): The configuration for the transformer model.
            pg_collection (ProcessGroupCollection, optional): Process groups for MoE operations.
        """
        # Enforce constraints before calling super().__init__
        assert config.moe_router_num_groups is None, (
            f"InferenceTopKRouter requires moe_router_num_groups=None, "
            f"got {config.moe_router_num_groups}"
        )
        supported_compiled_scores = ["sigmoid", "softmax"]
        assert config.moe_router_score_function in supported_compiled_scores or (
            config.moe_num_hash_layers > 0 and config.moe_router_score_function == "sqrtsoftplus"
        ), (
            "InferenceTopKRouter requires moe_router_score_function to be sigmoid/softmax, "
            "or sqrtsoftplus for hash routing; got "
            f"{config.moe_router_score_function!r}"
        )

        super().__init__(
            config=config,
            pg_collection=pg_collection,
            is_mtp_layer=is_mtp_layer,
            hash_moe_layer_threshold=hash_moe_layer_threshold,
        )

    @staticmethod
    @torch.compile
    def _compiled_topk_routing(
        logits,
        topk,
        use_pre_softmax,
        num_groups,
        group_topk,
        scaling_factor,
        score_function,
        expert_bias,
        fused,
        router_replay,
        dense_output,
        precomputed_indices,
        allow_batch_invariant_sigmoid_topk=True,
        qb_bias_space="score",
    ):
        return topk_routing_with_score_function(
            logits,
            topk,
            use_pre_softmax=use_pre_softmax,
            num_groups=num_groups,
            group_topk=group_topk,
            scaling_factor=scaling_factor,
            score_function=score_function,
            expert_bias=expert_bias,
            fused=fused,
            router_replay=router_replay,
            dense_output=dense_output,
            precomputed_indices=precomputed_indices,
            allow_batch_invariant_sigmoid_topk=allow_batch_invariant_sigmoid_topk,
            qb_bias_space=qb_bias_space,
        )

    def _uses_sigmoid_topk_kernel(
        self, logits: torch.Tensor, precomputed_indices: Optional[torch.Tensor]
    ) -> bool:
        """Whether this inference call uses the fused sigmoid top-k kernel.

        It is selected by config.inference_moe_router_backend='triton' and covers sigmoid
        scores with an expert bias, fp32 logits and supported shapes, without
        group-limited routing, router replay, precomputed indices or TE's fused
        router. Batch-invariant mode routes through topk_routing_with_score_function,
        which runs this kernel with a batch-invariant launch in both training and
        inference, so it does not take this path. forward()
        only reaches this path while InferenceMode is active, whether or not
        gradients are enabled, and the kernel's outputs carry no autograd graph.
        Expert selection matches the compiled path; for top-k of eight or more a
        probability can differ from it in the last bit.
        """
        return (
            self.config.inference_moe_router_backend == 'triton'
            and self.qb_bias_space == "score"
            and HAVE_SIGMOID_TOPK_KERNEL
            and logits.is_cuda
            and logits.dtype == torch.float32
            and self.score_function == "sigmoid"
            and self.expert_bias is not None
            and is_sigmoid_topk_supported(logits.shape[-1], self.topk)
            and precomputed_indices is None
            and self.config.moe_router_group_topk is None
            and not self.config.moe_router_fusion
            and self.router_replay is None
            and not is_batch_invariant_mode_enabled()
        )

    def _forward(
        self,
        input: torch.Tensor,
        padding_mask: Optional[torch.Tensor] = None,
        input_ids: Optional[torch.Tensor] = None,
    ):
        logits = self.gating(input)

        if self.is_hash_layer:
            logits = logits.view(-1, self.config.num_moe_experts)
            assert input_ids is not None, (
                "input_ids is required for hash-based routing. Pass token IDs through "
                "the model, transformer block, and transformer layer."
            )
            return self._hash_routing(logits, input_ids, dense_output=True)

        # Preserve the compiled inference router's established single-batch layout.
        logits = logits.squeeze(1)  # [num_tokens, num_experts]

        # Micro-batch QB selects on (logits - qb_beta). Global-batch QB passes its
        # fixed additive bias through the normal score-function route.
        precomputed_indices = None
        if self.qb_beta is not None:
            precomputed_indices = (logits - self.qb_beta).topk(self.topk, dim=1).indices

        routing = (
            topk_routing_with_score_function
            if is_batch_invariant_mode_enabled()
            else self._compiled_topk_routing
        )
        if self._uses_sigmoid_topk_kernel(logits, precomputed_indices):
            return sigmoid_topk_routing(
                logits.contiguous(),
                self.expert_bias.float(),
                self.topk,
                self.config.moe_router_topk_scaling_factor,
            )
        probs, top_indices = routing(
            logits,
            self.topk,
            use_pre_softmax=self.config.moe_router_pre_softmax,
            num_groups=self.config.moe_router_num_groups,
            group_topk=self.config.moe_router_group_topk,
            scaling_factor=self.config.moe_router_topk_scaling_factor,
            score_function=self.score_function,
            expert_bias=self.expert_bias,
            fused=self.config.moe_router_fusion,
            router_replay=self.router_replay,
            dense_output=True,
            precomputed_indices=precomputed_indices,
            allow_batch_invariant_sigmoid_topk=self.routing_type != "quantile_balancing",
            qb_bias_space=self.qb_bias_space,
        )
        # Keep the dense inference contract [num_tokens, topk] when topk == 1.
        # Squeezing that singleton route dimension breaks inference dispatchers
        # and fused-MoE kernels, all of which index the top-k axis explicitly.
        return probs, top_indices

    def forward(
        self,
        input: torch.Tensor,
        padding_mask: Optional[torch.Tensor] = None,
        input_ids: Optional[torch.Tensor] = None,
        packed_seq_params: Optional[PackedSeqParams] = None,
    ):
        """Simplified forward pass for inference - returns dense tensors only.

        Args:
            input (torch.Tensor): Input tensor of shape [seq_length, bsz, hidden_size].
            padding_mask (torch.Tensor, optional): Not used in inference.
            input_ids (torch.Tensor, optional): Token IDs used by hash routing.

        Returns:
            Tuple[torch.Tensor, torch.Tensor]:
                - probs: Normalized routing probabilities [num_tokens, topk]
                - top_indices: Selected expert indices [num_tokens, topk]
        """

        if not InferenceMode.is_active():
            return super().forward(
                input, padding_mask, input_ids, packed_seq_params=packed_seq_params
            )

        return self._forward(input, padding_mask, input_ids)
