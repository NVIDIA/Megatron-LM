# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""
Inference token dispatchers for MoE expert parallelism.

Two dispatchers are provided, selected via config.inference_moe_token_dispatcher_type:

  NCCLAllGatherDispatcher ('nccl', default)
    Standard NCCL AllGather/ReduceScatter. All EP ranks must contribute the same
    token count per step; decode-only CUDA graphs are forced automatically.

  NVLSAllGatherVDispatcher ('nvls')
    Variable-count NVLS AllGather-V/ReduceScatter-V via multimem kernels. Supports
    different token counts per rank per step. Requires Hopper+ GPUs with NVLink and
    symmetric memory. Opt-in.

InferenceAllGatherDispatcherBase is a minimal base used solely for isinstance checks
and to hold _valid_tokens_tensor — the shared interface that mcore_fused_moe reads to
gate kernel work to the valid token prefix. Each dispatcher defines its own
update_metadata method, invoked from the first instance's token_dispatch so the
per-step metadata kernel is captured inside the CUDA graph.
"""

import operator
from functools import reduce
from typing import List, Optional

import torch
import torch.distributed as dist

from megatron.core.inference.communication.torch_symm_triton import (
    multimem_all_gatherv_2tensor,
    multimem_all_gatherv_3tensor,
    multimem_reduce_scatter_v,
)
from megatron.core.inference.moe import InferenceGroupedGemmBackend, batch_invariant
from megatron.core.inference.moe.metadata import fused_metadata_update
from megatron.core.inference.moe.trtllm_bf16 import pack_routing
from megatron.core.inference.symmetric_memory import SymmetricMemoryManager
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel import (
    gather_from_sequence_parallel_region,
    reduce_scatter_to_sequence_parallel_region,
)
from megatron.core.transformer.custom_layers.batch_invariant_kernels import (
    get_batch_invariant_collective,
)
from megatron.core.transformer.moe.inference_routing_mask_kernel import mask_routing_padding
from megatron.core.transformer.moe.shared_experts import SharedExpertMLP
from megatron.core.transformer.moe.token_dispatcher import MoEAllGatherTokenDispatcher
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.typed_torch import apply_module
from megatron.core.utils import get_pg_rank, get_pg_size


class InferenceAllGatherDispatcherBase(MoEAllGatherTokenDispatcher):
    """Minimal base for inference AllGather token dispatchers.

    Exists for isinstance checks and to expose _valid_tokens_tensor — the single
    class-level value that mcore_fused_moe reads (via experts.py) to gate kernel
    work to the valid token prefix. Each concrete subclass owns its own metadata
    and defines update_metadata independently.
    """

    # [1] int32: total valid tokens across all EP ranks this step.
    # Written in-place each step so CUDA graph replay sees a stable address.
    # NVLSAllGatherVDispatcher points this at _step_metadata[0:1] on first init
    # so that experts.py can always call _valid_tokens() on this base class.
    _valid_tokens_tensor: Optional[torch.Tensor] = None

    # Host-side estimate of the total valid token count across all EP ranks.
    # Computed as local_tokens * ep_size to avoid a device-to-host sync (which
    # would break CUDA graph capture).  This may differ from _valid_tokens_tensor
    # when ranks have unequal token counts.
    _host_valid_tokens_estimate: Optional[int] = None

    def __init__(self, *args, runs_metadata_sync: bool = True, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._runs_metadata_sync = runs_metadata_sync

    @classmethod
    def _valid_tokens(cls) -> torch.Tensor:
        return cls._valid_tokens_tensor

    @classmethod
    def _get_host_valid_tokens_estimate(cls) -> Optional[int]:
        return cls._host_valid_tokens_estimate

    @classmethod
    def allocate_valid_tokens_tensor(cls) -> None:
        """Allocate the per-step valid-tokens scalar shared across all dispatcher subclasses.

        Called at model init from the dynamic context to ensure the buffer receives a valid pointer.
        Must run outside CUDA graph capture so the stable address is available during replay.
        """
        device = torch.cuda.current_device()
        cls._valid_tokens_tensor = torch.zeros(1, dtype=torch.int32, device=device)

    def update_metadata(self, local_tokens: int) -> None:
        """Per-step metadata refresh fired from the first instance's token_dispatch.

        Must be idempotent across a step (only called once) and safe to capture
        into a CUDA graph on the decode path.
        """
        raise NotImplementedError


class NCCLAllGatherDispatcher(InferenceAllGatherDispatcherBase):
    """AllGather token dispatcher for inference using NCCL.

    Two modes, selected by _use_allgather_v (set from the context each step):

    CG path (use_allgather_v=False): all EP ranks contribute the same token count,
    guaranteed by decode-only CUDA graphs. Standard AllGather/ReduceScatter.

    Non-CG path (use_allgather_v=True): ranks may have different token counts
    (prefill). Each rank pads its tensors to max_tokens, runs a standard AllGather,
    then compacts by stripping per-rank padding. Combine is the reverse: expand
    compact output to padded layout, ReduceScatter, truncate to local token count.
    """

    _use_allgather_v: bool = False
    _local_tokens_per_rank: Optional[List[int]] = None

    def __init__(
        self,
        num_local_experts: int,
        local_expert_indices: List[int],
        config: TransformerConfig,
        pg_collection: Optional[ProcessGroupCollection] = None,
        runs_metadata_sync: bool = True,
    ) -> None:
        super().__init__(
            num_local_experts=num_local_experts,
            local_expert_indices=local_expert_indices,
            config=config,
            pg_collection=pg_collection,
            runs_metadata_sync=runs_metadata_sync,
        )
        self.topk = config.moe_router_topk

    @classmethod
    def allocate_buffers(cls) -> None:
        """Allocate the per-step valid-tokens tensor read by mcore_fused_moe.

        Called once at model init from the dynamic context. Must run outside any
        CUDA graph capture so update_metadata can write to a stable address during
        replay without triggering allocations inside the graph.
        """
        device = torch.cuda.current_device()
        InferenceAllGatherDispatcherBase._valid_tokens_tensor = torch.zeros(
            1, dtype=torch.int32, device=device
        )

    def update_metadata(self, local_tokens: int) -> None:
        """Per-step metadata update; invoked from the first instance's token_dispatch.

        CG path (_use_allgather_v=False): ranks have equal counts by construction, so
        we only refresh _valid_tokens_tensor — a single .fill_ that is safe to capture.

        Non-CG path (_use_allgather_v=True): ranks may differ, so we all-gather the
        per-rank counts and host-sync via .tolist() for the pad/compact logic below.
        This path never runs under graph capture.
        """
        cls = NCCLAllGatherDispatcher
        ep_size = self.ep_size
        device = torch.cuda.current_device()

        if cls._use_allgather_v:
            local_count = torch.tensor([local_tokens], dtype=torch.int32, device=device)
            local_tokens_per_rank = torch.empty(ep_size, dtype=torch.int32, device=device)
            dist.all_gather_into_tensor(local_tokens_per_rank, local_count, group=self.ep_group)
            cls._local_tokens_per_rank = local_tokens_per_rank.tolist()
            total = local_tokens_per_rank.sum()
            InferenceAllGatherDispatcherBase._valid_tokens_tensor.copy_(total)
            InferenceAllGatherDispatcherBase._host_valid_tokens_estimate = int(total.item())
        else:
            total = ep_size * local_tokens
            InferenceAllGatherDispatcherBase._valid_tokens_tensor.fill_(total)
            InferenceAllGatherDispatcherBase._host_valid_tokens_estimate = total

    def token_dispatch(self, hidden_states, probs):
        """Gather hidden_states, probs, and routing_map from all EP ranks.

        CG path: standard AllGather (equal token counts guaranteed).
        Non-CG path: pad to max_tokens, AllGather, compact (strip per-rank padding).

        Args:
            hidden_states: [local_tokens, hidden_dim] local input.
            probs: [local_tokens, topk] local routing probabilities.

        Returns:
            (hidden_states, probs) gathered to [total_tokens, *] shape.
            Also updates self.routing_map to [total_tokens, topk].
        """
        if self.ep_size == 1:
            if self._runs_metadata_sync:
                InferenceAllGatherDispatcherBase._valid_tokens_tensor.fill_(hidden_states.shape[0])
                # local_tokens * ep_size, with ep_size == 1; see the matching
                # comment in NVLSAllGatherVDispatcher.token_dispatch.
                InferenceAllGatherDispatcherBase._host_valid_tokens_estimate = hidden_states.shape[
                    0
                ]
            return hidden_states, probs

        if self._runs_metadata_sync:
            self.update_metadata(hidden_states.shape[0])

        if not self.__class__._use_allgather_v:
            # CG path: equal token counts, standard gather.
            with torch.no_grad():
                self.routing_map = gather_from_sequence_parallel_region(
                    self.routing_map, group=self.tp_ep_group
                )
            probs = gather_from_sequence_parallel_region(probs, group=self.tp_ep_group)
            hidden_states = gather_from_sequence_parallel_region(
                hidden_states, group=self.tp_ep_group
            )
            return hidden_states, probs

        # Non-CG path: pad → AllGather → compact.
        tokens_per_rank = self.__class__._local_tokens_per_rank
        max_tokens = max(tokens_per_rank)

        def pad_to_max(tensor):
            deficit = max_tokens - tensor.shape[0]
            if deficit == 0:
                return tensor
            return torch.cat([tensor, tensor.new_empty((deficit,) + tensor.shape[1:])], dim=0)

        def allgather(padded_tensor):
            gathered = padded_tensor.new_empty(
                (self.ep_size * max_tokens,) + padded_tensor.shape[1:]
            )
            dist.all_gather_into_tensor(gathered, padded_tensor, group=self.ep_group)
            return gathered

        hidden_gathered = allgather(pad_to_max(hidden_states))
        probs_gathered = allgather(pad_to_max(probs))
        with torch.no_grad():
            routing_gathered = allgather(pad_to_max(self.routing_map))

        def compact(gathered_tensor):
            return torch.cat(
                [
                    gathered_tensor[src_rank * max_tokens : src_rank * max_tokens + n_tokens]
                    for src_rank, n_tokens in enumerate(tokens_per_rank)
                ],
                dim=0,
            )

        hidden_states = compact(hidden_gathered)
        probs = compact(probs_gathered)
        self.routing_map = compact(routing_gathered)
        return hidden_states, probs

    def dispatch_postprocess(self, hidden_states, probs):
        """Pass-through: mcore_fused_moe operates directly on the gathered tensors."""
        return hidden_states, None, probs

    def combine_preprocess(self, expert_output):
        """Pass-through: unpermute is handled inside mcore_fused_moe."""
        return expert_output

    def token_combine(self, hidden_states):
        """Scatter-reduce expert outputs back to each EP rank.

        CG path: standard ReduceScatter (equal token counts guaranteed).
        Non-CG path: expand compact output to padded layout, ReduceScatter, truncate.

        Args:
            hidden_states: [total_tokens, hidden_dim] expert outputs.

        Returns:
            [local_tokens, hidden_dim] bf16 local token outputs.
        """
        if self.ep_size == 1:
            return hidden_states.to(torch.bfloat16)

        if not self.__class__._use_allgather_v:
            # CG path: equal token counts, standard reduce-scatter.
            hidden_states = reduce_scatter_to_sequence_parallel_region(
                hidden_states, group=self.tp_ep_group
            )
            return hidden_states.to(torch.bfloat16)

        # Non-CG path: expand compact → padded, ReduceScatter, truncate.
        tokens_per_rank = self.__class__._local_tokens_per_rank
        max_tokens = max(tokens_per_rank)
        ep_rank = get_pg_rank(self.ep_group)

        # Expand [total_tokens, H] → [ep_size * max_tokens, H], zeros in padding slots.
        padded_output = hidden_states.new_zeros(self.ep_size * max_tokens, hidden_states.shape[1])
        offset = 0
        for dst_rank, n_tokens in enumerate(tokens_per_rank):
            padded_output[dst_rank * max_tokens : dst_rank * max_tokens + n_tokens] = hidden_states[
                offset : offset + n_tokens
            ]
            offset += n_tokens

        # ReduceScatter: [ep_size * max_tokens, H] → [max_tokens, H].
        scattered = padded_output.new_empty(max_tokens, hidden_states.shape[1])
        dist.reduce_scatter_tensor(scattered, padded_output, group=self.ep_group)

        # Truncate padding and cast.
        return scattered[: tokens_per_rank[ep_rank]].to(torch.bfloat16)


class NVLSAllGatherVDispatcher(InferenceAllGatherDispatcherBase):
    """Variable-count AllGather-V / ReduceScatter-V dispatcher for inference CUDA graphs.

    Replaces the fixed AllGather/ReduceScatter of NCCLAllGatherDispatcher with
    variable-count NVLS collectives so ranks can hold different token counts per step.
    All metadata lives on-device; no host sync is needed between steps.

    Requires Hopper+ GPUs with NVLink and symmetric memory.
    """

    # ── Class-level NVLS step metadata ───────────────────────────────────────────
    # Packed [3] int32: [valid_tokens, rank_token_offset, ep_max_tokens].
    # Written in-place each step for stable CUDA graph addresses.
    # _valid_tokens_tensor on the base is pointed at _step_metadata[0:1] on first
    # init, so experts.py can read valid_tokens via the base class interface.
    _step_metadata: Optional[torch.Tensor] = None  # [3] int32
    _per_rank_worst_case_token_count: int = 2048  # round_up_tokens(max_tokens) // tp_size

    # [1] int32 view onto context.gpu_view.real_token_count. Fixed GPU address;
    # written each step by the context's transfer_bookkeeping_to_gpu(). Holds the
    # real (unpadded) local token count so the dispatcher can mask routing for
    # CUDA-graph padding tokens. Wired once by the context after gpu_view init.
    _real_token_count_tensor: Optional[torch.Tensor] = None

    # Host-known bound on this step's gathered rows, set by the context when the grouped-GEMM
    # backend needs one (TRT-LLM routed MoE, whose cost follows the rows it is handed). None:
    # local rows x EP, exact when every EP rank runs the same token count.
    _host_rows_bound: Optional[int] = None

    # ── Class-level symmetric buffer handles (allocated once at model init) ───────
    # Dtypes: hidden=bf16, routing=int64, probs=fp32, rsv=fp32.
    _symm_agv_hidden: Optional[dict] = None  # {"tensor": ..., "handle": ...}
    _symm_agv_routing: Optional[dict] = None
    _symm_agv_probs: Optional[dict] = None
    _symm_rsv: Optional[dict] = None
    # moe_ep_invariant_combine: the RSV combine finishes the EP-invariant combine tree.
    _ep_invariant_combine: bool = False
    # TRT-LLM routed MoE only: gathered packed routing (expert id << 16 | bf16 prob), int32
    # [global_max, topk], in place of agv_r + agv_p.
    _symm_agv_packed: Optional[dict] = None

    @classmethod
    def _get_rsv_tensor(cls) -> Optional[torch.Tensor]:
        """Return the RSV symmetric buffer tensor so mcore_fused_moe can write
        unpermute output directly into it, avoiding a copy before RSV."""
        return cls._symm_rsv["tensor"] if cls._symm_rsv is not None else None

    @classmethod
    def set_real_token_count_tensor(cls, tensor: torch.Tensor) -> None:
        """Bind the context's GPU real-token-count tensor on the dispatcher class.

        Called once by DynamicInferenceContext after gpu_view is initialised.
        The tensor is a fixed-address int32[1] view whose value is refreshed
        each step by transfer_bookkeeping_to_gpu().
        """
        cls._real_token_count_tensor = tensor

    @classmethod
    def set_host_rows_bound(cls, rows: Optional[int]) -> None:
        """Set this step's host-known bound on the gathered rows (None: local rows x EP)."""
        cls._host_rows_bound = rows

    @classmethod
    def modify_real_token_count_for_mtp(cls, mtp_token_count: int) -> None:
        """Override the routing-mask token count for an MTP forward.

        Each step the context publishes batch_dimensions.token_count into the
        bound tensor. MTP forwards are request-count shaped, so the controller
        calls this before an MTP forward to point the mask at the MTP row count
        instead.
        """
        assert cls._real_token_count_tensor is not None, (
            "real-token-count tensor not wired; DynamicInferenceContext must "
            "call set_real_token_count_tensor first"
        )
        cls._real_token_count_tensor.fill_(mtp_token_count)

    @classmethod
    def _rank_token_offset(cls) -> torch.Tensor:
        return cls._step_metadata[1:2]

    @classmethod
    def _ep_max_tokens(cls) -> torch.Tensor:
        return cls._step_metadata[2:3]

    @classmethod
    def _delete_buffers(cls):
        # needed by CI.
        cls._step_metadata = None
        cls._symm_agv_hidden = None
        cls._symm_agv_routing = None
        cls._symm_agv_probs = None
        cls._symm_rsv = None
        cls._ep_invariant_combine = False
        cls._symm_agv_packed = None
        cls._host_rows_bound = None
        cls._symm_metadata = None
        cls._real_token_count_tensor = None

    @classmethod
    def allocate_buffers(
        cls,
        per_rank_worst_case_token_count: int,
        topk: int,
        hidden_size: int,
        tp_ep_group: torch.distributed.ProcessGroup,
        ep_invariant_combine: bool = False,
        packed_routing: bool = False,
    ) -> None:
        """Allocate all symmetric buffers and initialize class-level metadata.

        Called once at model init. Allocates fixed-size AGV and RSV symmetric
        memory buffers so dispatch/combine can proceed without any allocation on
        the hot path.

        Args:
            per_rank_worst_case_token_count: Max tokens this rank can contribute,
                computed by the context as round_up_tokens(max_tokens) // tp_size.
            topk: MoE router top-k value.
            hidden_size: Model hidden dimension.
            tp_ep_group: Expert tensor and model parallel process group (the EP
                group when expert tensor parallelism is 1).
            ep_invariant_combine: ``moe_ep_invariant_combine``: token_combine sums the
                rank partials as the top of the EP-invariant combine tree.
            packed_routing: also allocate the packed-routing AGV buffer (TRT-LLM routed MoE).
        """
        tp_ep_size = get_pg_size(tp_ep_group)
        cls._ep_invariant_combine = ep_invariant_combine
        cls._per_rank_worst_case_token_count = per_rank_worst_case_token_count
        global_max = per_rank_worst_case_token_count * tp_ep_size
        device = torch.cuda.current_device()

        # Each buffer self-sizes from its exact tensor footprint so non-default
        # max_tokens / hidden_size / ep_size combinations don't silently overflow
        # the symmetric-memory cap.
        _MB = 1024 * 1024

        def _size_mb(shape, dtype) -> int:
            nbytes = reduce(operator.mul, shape, 1) * torch.tensor([], dtype=dtype).element_size()
            return max(1, (nbytes + _MB - 1) // _MB)

        agv_h_shape = [global_max, hidden_size]
        agv_r_shape = [global_max, topk]
        agv_p_shape = [global_max, topk]
        rsv_shape = [global_max, hidden_size]
        meta_shape = [tp_ep_size]

        cls._symm_agv_hidden = SymmetricMemoryManager.get_buffer(
            "ep_agv_h", process_group=tp_ep_group, size_mb=_size_mb(agv_h_shape, torch.bfloat16)
        ).maybe_get_tensor(agv_h_shape, dtype=torch.bfloat16)

        cls._symm_agv_routing = SymmetricMemoryManager.get_buffer(
            "ep_agv_r", process_group=tp_ep_group, size_mb=_size_mb(agv_r_shape, torch.int64)
        ).maybe_get_tensor(agv_r_shape, dtype=torch.int64)

        cls._symm_agv_probs = SymmetricMemoryManager.get_buffer(
            "ep_agv_p", process_group=tp_ep_group, size_mb=_size_mb(agv_p_shape, torch.float32)
        ).maybe_get_tensor(agv_p_shape, dtype=torch.float32)

        cls._symm_rsv = SymmetricMemoryManager.get_buffer(
            "ep_rsv", process_group=tp_ep_group, size_mb=_size_mb(rsv_shape, torch.float32)
        ).maybe_get_tensor(rsv_shape, dtype=torch.float32)

        named_buffers = [
            ("ep_agv_h", cls._symm_agv_hidden),
            ("ep_agv_r", cls._symm_agv_routing),
            ("ep_agv_p", cls._symm_agv_probs),
            ("ep_rsv", cls._symm_rsv),
        ]
        if packed_routing:
            assert (topk * 4) % 8 == 0, f"packed routing rows ({topk} x int32) must be 8-byte aligned"
            cls._symm_agv_packed = SymmetricMemoryManager.get_buffer(
                "ep_agv_pk", process_group=tp_ep_group, size_mb=_size_mb(agv_r_shape, torch.int32)
            ).maybe_get_tensor(agv_r_shape, dtype=torch.int32)
            named_buffers.append(("ep_agv_pk", cls._symm_agv_packed))

        # Small scratch buffer for fused metadata allgather (WORLD_SIZE int32s).
        cls._symm_metadata = SymmetricMemoryManager.get_buffer(
            "ep_meta", process_group=tp_ep_group, size_mb=_size_mb(meta_shape, torch.int32)
        ).maybe_get_tensor(meta_shape, dtype=torch.int32)

        failed = [
            (name, SymmetricMemoryManager.get_buffer(name).init_failure_reason)
            for name, buf in named_buffers + [("ep_meta", cls._symm_metadata)]
            if buf["handle"] is None
        ]
        if failed:
            details = "; ".join(f"{name}: {reason or 'unknown'}" for name, reason in failed)
            raise RuntimeError(
                f"NVLSAllGatherVDispatcher: symmetric memory init failed [{details}]. "
                f"This dispatcher requires Hopper+ GPUs fully connected via NVLink, and torch built"
                f"with torch.distributed._symmetric_memory plus triton installed. "
                f"Use inference_moe_token_dispatcher_type='nccl' on non-NVLS systems."
            )

        # Initialise step-metadata tensor and wire base class valid_tokens pointer.
        cls._step_metadata = torch.zeros(3, dtype=torch.int32, device=device)
        InferenceAllGatherDispatcherBase._valid_tokens_tensor = cls._step_metadata[0:1]

    def update_metadata(self, local_tokens: int) -> None:
        """Per-step metadata update; invoked from the first instance's token_dispatch.

        For FlashInfer, first masks the routing buffer with -1 so rows beyond
        valid_tokens are ignored by the GEMM; the TRT-LLM routed MoE masks its packed routing
        buffer the same way, since it may run past valid_tokens up to the host row bound. The
        fused NVLS metadata update then provides the cross-rank fence which prevents a late
        local clear from erasing an early peer AGV write. The AGV overwrites
        [0, valid_tokens) in-place.
        """
        cls = NVLSAllGatherVDispatcher
        # self.tp_size is the expert-TP size: the AGV spans the tp_ep group.
        host_rows = local_tokens * self.tp_size * self.ep_size
        if cls._host_rows_bound is not None:
            host_rows = cls._host_rows_bound
        host_rows = min(
            host_rows, cls._per_rank_worst_case_token_count * self.tp_size * self.ep_size
        )
        if self.config.inference_grouped_gemm_backend == InferenceGroupedGemmBackend.FLASHINFER:
            cls._symm_agv_routing["tensor"].fill_(-1)
        elif self._packed_routing:
            cls._symm_agv_packed["tensor"].fill_(-1 << 16)  # expert -1, probability 0
        fused_metadata_update(
            local_tokens=local_tokens,
            local_buf=cls._symm_metadata["tensor"],
            symm_mem_hdl=cls._symm_metadata["handle"],
            step_metadata=cls._step_metadata,
        )
        InferenceAllGatherDispatcherBase._host_valid_tokens_estimate = host_rows

    def __init__(
        self,
        num_local_experts: int,
        local_expert_indices: List[int],
        config: TransformerConfig,
        pg_collection: Optional[ProcessGroupCollection] = None,
        runs_metadata_sync: bool = True,
    ) -> None:
        super().__init__(
            num_local_experts=num_local_experts,
            local_expert_indices=local_expert_indices,
            config=config,
            pg_collection=pg_collection,
            runs_metadata_sync=runs_metadata_sync,
        )
        self.topk = config.moe_router_topk
        # TRT-LLM routed MoE: pack routing locally before the dispatch and gather only the
        # packed int32.
        self._packed_routing = (
            InferenceGroupedGemmBackend.from_config(config.inference_grouped_gemm_backend)
            == InferenceGroupedGemmBackend.TRTLLM_BF16_ROUTED
        )
        # Rank inside pg_collection.tp — the *standard* TP group that SP shards
        # the routing map along. Base class self.tp_rank is the expt_tp rank,
        # which is not what we want for the SP padding offset.
        self.sp_rank = get_pg_rank(pg_collection.tp)
        # Set in dispatch_preprocess; consumed by token_dispatch and token_combine.
        self._local_tokens: int = 0
        # When shared_expert_overlap is enabled, the shared expert forward is launched
        # on SharedExpertMLP.stream in dispatch_preprocess and joined in combine_postprocess.
        self._shared_expert_output: Optional[torch.Tensor] = None
        # When True, the layer (not the dispatcher) is responsible for launching the
        # shared expert and adding its output. Used for the latent-MoE inference path
        # where the shared expert must run on full hidden_states (pre-latent) and the
        # add must happen post-latent-back-projection — both outside the dispatcher's
        # view. The dispatcher still tracks self.shared_experts so other side-effects
        # (e.g. AGV CTA cap) keep working.
        self._external_shared_expert_launch: bool = False

    # ── Dispatch path ─────────────────────────────────────────────────────────────

    def dispatch_preprocess(self, hidden_states, routing_map, probs):
        """Store routing map and local token count; no inter-rank communication.

        If shared_expert_overlap is enabled (set_shared_experts has been called)
        AND _external_shared_expert_launch is False, launch the entire shared-
        expert forward on SharedExpertMLP.stream so it runs concurrently with
        AGV dispatch, expert GEMMs, and RSV combine.

        When _external_shared_expert_launch is True (latent-MoE inference path),
        the layer launches the shared expert before its fc1_latent_proj on the
        full hidden_states; the dispatcher does not launch it here.
        """
        self.hidden_shape = hidden_states.shape
        if self.shared_experts is not None and not self._external_shared_expert_launch:
            stream = SharedExpertMLP.stream
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                self._shared_expert_output = apply_module(self.shared_experts)(hidden_states)
        # [S/TP, B, H] -> [S*B/TP, H]
        hidden_states = hidden_states.view(-1, self.hidden_shape[-1])
        self._local_tokens = hidden_states.shape[0]
        self.routing_map = routing_map
        return hidden_states, probs

    def token_dispatch(self, hidden_states, probs):
        """AllGather-V: gather hidden_states, probs, and routing_map from all EP ranks.

        Args:
            hidden_states: [local_tokens, hidden_size] bf16 local input.
            probs: [local_tokens, topk] fp32 local routing probabilities.

        Returns:
            (hidden_states, probs) gathered to [global_max, *] shape.
            Also updates self.routing_map to [global_max, topk] int64.
        """
        # Mask out CUDA-graph padding rows of the local routing map so padding
        # tokens route to no expert. At ep_size > 1 this also makes the AGV
        # propagate -1 into agv_r for those slots. _real_token_count_tensor is
        # wired by the context and holds the *global* unpadded token count, so
        # we pass self.sp_rank to shift local rows into the global frame for the
        # comparison. When unset (standalone dispatcher use without a context)
        # all rows are real, so skip the mask.
        #
        # Runs before the ep_size == 1 early-out: the padding rows are just as
        # real at ep_size == 1, and leaving them unmasked sends every one of
        # them through a full expert GEMM. That is correct -- the results are
        # discarded downstream -- but it scales the MoE cost with the CUDA-graph
        # bucket rather than the live batch, which is most of the bucket
        # whenever the batch is draining.
        if self._packed_routing:
            return self._token_dispatch_packed(hidden_states, probs)

        if self.__class__._real_token_count_tensor is not None:
            mask_routing_padding(
                self.routing_map, self.__class__._real_token_count_tensor, self.sp_rank
            )

        if self.tp_size * self.ep_size == 1:
            if self._runs_metadata_sync:
                InferenceAllGatherDispatcherBase._valid_tokens_tensor.fill_(hidden_states.shape[0])
                # local_tokens * ep_size, with ep_size == 1. Set explicitly
                # rather than left to vllm_fused_moe's `else max_tokens`
                # fallback: that fallback sizes the launch config and grid from
                # whatever buffer it was handed, which is the contract this hint
                # exists to avoid relying on.
                InferenceAllGatherDispatcherBase._host_valid_tokens_estimate = hidden_states.shape[
                    0
                ]
            return hidden_states, probs

        if self._runs_metadata_sync:
            self.update_metadata(hidden_states.shape[0])

        agv_h = self.__class__._symm_agv_hidden
        agv_r = self.__class__._symm_agv_routing
        agv_p = self.__class__._symm_agv_probs

        per_rank_max = self._per_rank_worst_case_token_count
        global_max = per_rank_max * self.tp_size * self.ep_size
        rank_token_offset = self._rank_token_offset()
        ep_max_tokens = self._ep_max_tokens()

        multimem_all_gatherv_3tensor(
            agv_h["tensor"],
            agv_r["tensor"],
            agv_p["tensor"],
            hidden_states,
            self.routing_map,
            probs,
            agv_h["handle"],
            agv_r["handle"],
            agv_p["handle"],
            rank_token_offset=rank_token_offset,
            ep_max_tokens=ep_max_tokens,
            per_rank_max_tokens=per_rank_max,
        )

        topk = probs.shape[1]
        hidden_dim = hidden_states.shape[1]
        self.routing_map = agv_r["tensor"].view(global_max, topk)
        probs = agv_p["tensor"].view(global_max, topk)
        hidden_states = agv_h["tensor"].view(global_max, hidden_dim)
        return hidden_states, probs

    def _token_dispatch_packed(self, hidden_states, probs):
        """TRT-LLM routed MoE path: pack routing locally, then AllGather-V hidden + packed int32.

        pack_routing also masks CUDA-graph padding rows to expert -1 (mask_routing_padding's
        job). Returns the gathered hidden states and the local probs, which the TRT-LLM experts
        ignore; self.routing_map becomes the gathered packed routing [global_max, topk] int32.
        """
        local_tokens = hidden_states.shape[0]
        packed = pack_routing(
            self.routing_map,
            probs,
            self.__class__._real_token_count_tensor,
            row_offset=self.sp_rank * local_tokens,
        )
        if self.tp_size * self.ep_size == 1:
            if self._runs_metadata_sync:
                InferenceAllGatherDispatcherBase._valid_tokens_tensor.fill_(local_tokens)
                InferenceAllGatherDispatcherBase._host_valid_tokens_estimate = local_tokens
            self.routing_map = packed
            return hidden_states, probs

        if self._runs_metadata_sync:
            self.update_metadata(local_tokens)
        cls = self.__class__
        agv_h, agv_pk = cls._symm_agv_hidden, cls._symm_agv_packed
        assert agv_pk is not None, "packed-routing AGV buffer not allocated"
        multimem_all_gatherv_2tensor(
            agv_h["tensor"],
            agv_pk["tensor"],
            hidden_states,
            packed,
            agv_h["handle"],
            agv_pk["handle"],
            rank_token_offset=self._rank_token_offset(),
            ep_max_tokens=self._ep_max_tokens(),
            per_rank_max_tokens=self._per_rank_worst_case_token_count,
        )
        global_max = self._per_rank_worst_case_token_count * self.tp_size * self.ep_size
        self.routing_map = agv_pk["tensor"].view(global_max, self.topk)
        return agv_h["tensor"].view(global_max, hidden_states.shape[1]), probs

    def dispatch_postprocess(self, hidden_states, probs):
        """Pass-through: mcore_fused_moe operates directly on the gathered tensors."""
        return hidden_states, None, probs

    # ── Combine path ──────────────────────────────────────────────────────────────

    def combine_preprocess(self, expert_output):
        """Pass-through: unpermute is handled inside mcore_fused_moe."""
        return expert_output

    def token_combine(self, hidden_states):
        """ReduceScatter-V: sum expert outputs across EP ranks, scatter to local tokens.

        In batch-invariant mode, the symmetric RSV buffer is still used for data
        visibility, but the rank reduction is an explicit fp32 rank-order loop
        rather than a hardware multimem reduction.

        Args:
            hidden_states: [global_max, hidden_size] expert outputs (fp32
                when written directly to the RSV buffer, bf16 otherwise).

        Returns:
            [local_tokens, hidden_size] bf16 local token outputs.
        """
        if self.tp_size * self.ep_size == 1:
            return hidden_states.to(torch.bfloat16)

        rsv = self.__class__._symm_rsv

        if hidden_states is not rsv["tensor"]:
            rsv["tensor"].copy_(hidden_states)
        output = torch.empty(
            self._local_tokens,
            hidden_states.shape[1],
            dtype=rsv["tensor"].dtype,
            device=hidden_states.device,
        )
        # moe_ep_invariant_combine: the rank partials are subtrees of the EP-invariant
        # combine tree, so they are summed as its top levels, pairwise in rank order
        # (ordered kernel, whatever the configured collective).
        ep_invariant = self.__class__._ep_invariant_combine
        use_ordered = ep_invariant or (
            batch_invariant.enabled() and get_batch_invariant_collective() == "ordered"
        )
        # Under batch-invariant mode the "multimem" option keeps the native
        # NVLS in-switch reduce: measured correctly-rounded (exact fp32 sum,
        # bitwise-equal to an fp64 reference), deterministic and
        # batch-invariant; "ordered" (default) uses the explicit fixed
        # rank-order fp32 kernel, deterministic by construction anywhere.
        reduce_scatter_v = (
            batch_invariant.ordered_reduce_scatter_v if use_ordered else multimem_reduce_scatter_v
        )
        reduce_scatter_v(
            output,
            rsv["tensor"],
            rsv["handle"],
            rank_token_offset=self._rank_token_offset(),
            ep_max_tokens=self._ep_max_tokens(),
            per_rank_max_tokens=self._per_rank_worst_case_token_count,
            pairwise_tree=ep_invariant,
        )
        return output.to(torch.bfloat16)

    def combine_postprocess(self, hidden_states):
        """Restore original input shape (e.g. [S/TP, B, H] from [S*B/TP, H]).

        If shared_expert_overlap is enabled AND _external_shared_expert_launch
        is False, join SharedExpertMLP.stream and add the shared-expert output
        produced concurrently during dispatch+combine.

        When _external_shared_expert_launch is True (latent-MoE inference path),
        the join+add happens in the layer's postprocess after fc2_latent_proj,
        so we only restore the shape here.
        """
        output = hidden_states.view(self.hidden_shape)
        if self._shared_expert_output is not None:
            torch.cuda.current_stream().wait_stream(SharedExpertMLP.stream)
            output = output + self._shared_expert_output
            self._shared_expert_output = None
        return output
