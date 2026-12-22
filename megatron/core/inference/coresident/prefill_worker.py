# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prefill worker of a co-resident engine.

The worker is a thread in the engine's process. It computes prompts in place in the
engine's KV and recurrent-state memory. Each round runs inside a CUDA green context that
holds some of the GPU's SMs.

The worker runs the engine's model through a copy of its module tree (see `_shared_copy`).
The copy shares the weights, and nothing that either thread's forward changes. With a
smaller expert-parallel size, the copy computes with a superset of the GPU's experts, and
the engine's experts are views into it (see `expert_sharing`).

Some CUDA calls wait for every kernel in the process, including the other thread's. Those
kernels can be collectives waiting for peer GPUs. Such calls include a device-wide
synchronize, freeing allocator memory, loading a kernel module, and creating a
communicator. The worker makes them only while the engine is not decoding: at build, and on
suspend and resume.
"""

import copy
import logging
import os
import queue
import threading
from collections import defaultdict
from dataclasses import fields, is_dataclass, replace
from typing import Dict, List, Optional, Tuple

import torch
import torch.distributed as dist

from megatron.core.inference.config import (
    AsyncScheduleMode,
    CudaGraphSizingDistribution,
    InferenceConfig,
    KVCacheManagementMode,
)
from megatron.core.inference.coresident.expert_sharing import (
    check_prefill_expert_parallel_size,
    expert_stacks,
    gather_experts,
    prefill_layout,
    share_experts,
    unshare_experts,
    widen_experts,
)
from megatron.core.inference.coresident.green_context import (
    halving_sm_counts,
    release_partitions,
    sm_granularity,
    sm_partitions,
    whole_device_partition,
)
from megatron.core.inference.coresident.messages import PrefillFailure
from megatron.core.inference.coresident.prefill_executor import (
    PrefillExecutor,
    PrefillExecutorEngine,
)
from megatron.core.inference.moe import batch_invariant
from megatron.core.inference.thread_state import (
    reset_thread_state,
    set_thread_state,
    thread_state_scope,
)
from megatron.core.inference.utils import InferenceMode
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer.cuda_graphs import (
    CudaGraphManager,
    delete_cuda_graphs,
    forget_cuda_graphs,
)
from megatron.core.transformer.module import MegatronModule

logger = logging.getLogger(__name__)

# Thread state of the worker thread (see `thread_state`). The engine's thread uses the
# process-wide state.
PREFILL_THREAD_STATE = "prefill"

# Prefill captures its own CUDA graphs: 16 per SM level, evenly spaced up to the largest
# prefill graph. Waves come in every size, and an exponential ladder would pad a wave by up
# to half its size. 16 keeps the padding under a sixteenth of the largest wave while
# capture time and graph memory, which grow with the number of levels, stay small.
_PREFILL_CUDA_GRAPHS = 16


def coresident_configs(config: InferenceConfig) -> Tuple[InferenceConfig, InferenceConfig]:
    """Return the engine's and the prefill worker's configs for a co-resident engine.

    The engine only decodes: one verification window per request, with decode CUDA graphs only.
    The worker prefills with the caller's step budget. Both wrap symmetric-memory
    collectives in separate barrier kernels, so neither thread's work can wait on the
    other's (see `torch_symm_triton.barrier.symm_mem_sync_if`).
    """
    if config.max_requests is None:
        raise ValueError("Co-resident prefill requires an explicit max_requests")
    decode = replace(
        config,
        verbose=config._verbose,
        # The worker always chunks prompts, including previously evicted requests.
        enable_chunked_prefill=True,
        max_tokens=config.max_requests * (1 + config.num_speculative_tokens),
        use_cuda_graphs_for_non_decode_steps=False,
        symm_mem_decoupled_barriers=True,
    )
    prefill = replace(
        config,
        verbose=False,
        coresident=None,
        enable_chunked_prefill=True,
        # Each wave runs the base model then drafts, including on idle EP ranks.
        async_sched_mode=AsyncScheduleMode.LEGACY,
        # The engine owns the memory both contexts address, and offloads and restores it.
        kv_cache_management_mode=KVCacheManagementMode.PERSIST,
        # The worker's engine captures its graphs when built. It never runs a request loop,
        # so it leaves the process's garbage collection alone.
        start_suspended=False,
        gc_mode="default",
        symm_mem_decoupled_barriers=True,
    )
    if prefill.use_cuda_graphs_for_non_decode_steps and prefill.num_cuda_graphs is not None:
        if prefill.max_tokens is not None and not prefill.cuda_graph_all_prefills:
            # Waves never exceed the largest prefill graph, so size the step buffers to it.
            prefill.max_tokens = min(
                prefill.max_tokens, max(prefill.cuda_graph_max_tokens, prefill.max_requests)
            )
        prefill.cuda_graph_sizing_distribution = CudaGraphSizingDistribution.LINEAR
        prefill.num_cuda_graphs = _PREFILL_CUDA_GRAPHS
    return decode, prefill


def check_cuda_env() -> None:
    """Raise unless CUDA loads every kernel module eagerly.

    A module loaded lazily, at its kernel's first launch, waits for every kernel in the
    process. That includes the other thread's collectives, which may be waiting on peer GPUs.

    The user must set `CUDA_MODULE_LOADING=EAGER` before the process initializes CUDA.
    PyTorch does not report the mode. With cuda-python the mode is read back from the
    driver, since the environment may have changed after CUDA read it. Without cuda-python
    the environment variable is checked.
    """
    try:
        from cuda.bindings import driver
    except ImportError:
        eager = os.environ.get("CUDA_MODULE_LOADING") == "EAGER"
    else:
        error, mode = driver.cuModuleGetLoadingMode()
        eager = (
            error == driver.CUresult.CUDA_SUCCESS
            and mode == driver.CUmoduleLoadingMode.CU_MODULE_EAGER_LOADING
        )
    if not eager:
        raise RuntimeError(
            "Co-resident prefill requires CUDA_MODULE_LOADING=EAGER in the environment "
            "before CUDA initializes (before importing torch or Megatron)"
        )


def check_supported(
    model_config,
    config: InferenceConfig,
    pgs: ProcessGroupCollection,
    prefill_expert_parallel_size: Optional[int] = None,
) -> None:
    """Raise if co-resident prefill does not support this configuration.

    `prefill_expert_parallel_size` is prefill's expert-parallel size. None means the
    model's expert-parallel size.

    Every collective of either thread must use symmetric memory with decoupled barriers. An
    NCCL collective, or a symmetric-memory kernel that synchronizes inside its blocks, could
    hold SMs the other thread needs while both wait on peer GPUs.
    """
    if model_config.transformer_impl != "inference_optimized":
        raise ValueError("Co-resident prefill requires transformer_impl='inference_optimized'")
    if model_config.num_moe_experts and model_config.inference_moe_token_dispatcher_type != "nvls":
        raise ValueError("Co-resident prefill requires the NVLS MoE token dispatcher")
    if not config.enable_prefix_caching:
        raise ValueError("Co-resident prefill requires prefix caching")
    if pgs.pp.size() > 1 or pgs.expt_tp.size() > 1:
        raise ValueError("Co-resident prefill requires pipeline and expert tensor parallelism of 1")
    if pgs.tp.size() > 1 and model_config.moe_enable_routing_replay:
        # The routing record's gather across tensor-parallel ranks runs in NCCL.
        raise ValueError(
            "Co-resident prefill does not support MoE routing replay with tensor parallelism"
        )
    if (
        model_config.batch_invariant_mode
        or batch_invariant.enabled()
        or model_config.batch_invariant_tp_shards is not None
        or model_config.moe_ep_invariant_combine
    ):
        raise ValueError(
            "Co-resident prefill does not support the batch-invariant and EP-invariant "
            "reductions, whose kernels synchronize inside every block"
        )
    if pgs.ep.size() > 1 or pgs.tp.size() > 1:
        if config.num_speculative_tokens and (
            model_config.cuda_graph_impl != "local"
            or config.num_cuda_graphs is None
            or not config.use_cuda_graphs_for_non_decode_steps
        ):
            raise ValueError(
                "Distributed co-resident speculative decoding requires local CUDA graphs "
                "for prefill and decode to warm the MTP kernels before serving"
            )
        if model_config.inference_disable_triton_nvls_kernels:
            raise ValueError(
                "Co-resident prefill with expert or tensor parallelism requires the "
                "symmetric-memory collectives (Triton NVLS kernels)"
            )
    if prefill_expert_parallel_size is not None:
        if not model_config.num_moe_experts:
            raise ValueError("A co-resident prefill expert-parallel size requires an MoE model")
        check_prefill_expert_parallel_size(prefill_expert_parallel_size, pgs.ep.size())


def _reachable(root, kind) -> list:
    """Return every object of type `kind` reachable from `root`.

    The search follows containers and the attributes of modules and dataclasses. The order
    is the same on every rank.
    """
    found, seen, pending = [], set(), [root]
    while pending:
        value = pending.pop()
        if id(value) in seen:
            continue
        seen.add(id(value))
        if isinstance(value, kind):
            found.append(value)
        elif isinstance(value, dict):
            pending.extend(reversed(list(value.values())))
        elif isinstance(value, (list, tuple)):
            pending.extend(reversed(value))
        elif isinstance(value, torch.nn.Module):
            pending.extend(reversed(list(vars(value).values())))
        elif is_dataclass(value) and not isinstance(value, type):
            pending.extend(reversed([getattr(value, f.name, None) for f in fields(value)]))
    return found


def _shared_tensors(model) -> list:
    """Return the tensors the prefill copy shares with `model`.

    These are its parameters and buffers, plus the tensors its modules derive from them for
    inference.
    """
    shared = [*model.parameters(), *model.buffers()]
    for module in model.modules():
        if isinstance(module, MegatronModule):
            shared += _reachable(module.derived_inference_state(), torch.Tensor)
    return shared


def _storage_key(tensors) -> tuple:
    """Return a key that identifies the tensor objects in `tensors` and their memory."""
    return tuple((id(tensor), tensor.data_ptr()) for tensor in tensors)


def _shared_copy(model, group_memo: Dict[int, object]):
    """Return the prefill thread's copy of `model`, made by `copy.deepcopy` with a memo.

    - Parameters, buffers, and the tensors modules derive from them for inference
      (`MegatronModule.derived_inference_state`) are shared, not copied. The weights exist
      once, and a refit of the engine's model, with its `refresh_cache`, updates the copy
      too.
    - Each process group maps to a new group over the same ranks (`group_memo`, see
      `_group_memo`). The two threads' collectives never share a communicator.
    - Each CUDA event and stream maps to a new one, with default flags and the same stream
      priority. Each one orders only one thread's work.
    - CUDA graphs that an earlier engine captured on the model are not copied. The copy
      captures its own.
    - Everything else is copied, so the two threads' forwards never share per-call state.
    """
    memo = {id(tensor): tensor for tensor in _shared_tensors(model)}
    for sync in _reachable(model, (torch.cuda.Event, torch.cuda.Stream)):
        memo[id(sync)] = (
            torch.cuda.Event()
            if isinstance(sync, torch.cuda.Event)
            else torch.cuda.Stream(sync.device, priority=sync.priority)
        )
    for module in model.modules():
        if isinstance(module, CudaGraphManager):
            memo[id(module.cudagraph_runners)] = []
            table = module.custom_cudagraphs_lookup_table
            memo[id(table)] = defaultdict(table.default_factory)
    memo.update(group_memo)
    return copy.deepcopy(model, memo)


def _rank_lists(groups) -> List[List[Tuple[int, ...]]]:
    """Return the rank tuples of every rank's group, for each of `groups`.

    Each rank passes its own groups, in the same order on every rank. Collective over all
    ranks.
    """
    mine = [sorted(dist.get_process_group_ranks(group)) for group in groups]
    gathered = [None] * dist.get_world_size()
    dist.all_gather_object(gathered, mine)
    if any(len(lists) != len(mine) for lists in gathered):
        raise RuntimeError("Ranks hold different process group structures")
    return [sorted({tuple(lists[i]) for lists in gathered}) for i in range(len(mine))]


def _new_subgroups(partition, backend) -> dist.ProcessGroup:
    """Return this rank's group of `partition`, a list of rank tuples.

    Collective over all ranks.
    """
    group, _ = dist.new_subgroups_by_enumeration([list(r) for r in partition], backend=backend)
    return group


def _group_memo(collections, layout: Optional[Dict[str, list]] = None) -> Dict[int, object]:
    """Return a deepcopy memo that gives the copy process groups of its own.

    It maps:
    - each process group of `collections` to a new group over the same ranks;
    - each group held in a field that `layout` names to that field's partition (rank
      tuples);
    - each collection to a new collection of the new groups.

    Collective over all ranks.

    Copying a `ProcessGroupCollection` returns the collection itself, so collections are
    mapped explicitly. Process groups cannot be copied, so the copy fails if a module holds
    a group outside these collections.
    """
    groups = list({id(g): g for g in _reachable(collections, dist.ProcessGroup)}.values())
    layout = layout or {}
    remapped_to = {}
    for collection in collections:
        for name, value in vars(collection).items():
            if name in layout and isinstance(value, dist.ProcessGroup):
                if remapped_to.setdefault(id(value), layout[name]) != layout[name]:
                    raise RuntimeError(f"Process group of field {name} has two layouts")
    memo = {}
    for group, partition in zip(groups, _rank_lists(groups)):
        partition = remapped_to.get(id(group), partition)
        memo[id(group)] = _new_subgroups(partition, dist.get_backend(group))
    for collection in collections:
        remapped = ProcessGroupCollection()
        # Copy only the fields in vars(). The collection reads unset fields as None, and some
        # callers check which fields are set.
        for name, value in vars(collection).items():
            setattr(remapped, name, copy.deepcopy(value, memo))
        memo[id(collection)] = remapped
    return memo


def _lockstep_group(pgs: ProcessGroupCollection) -> Optional[dist.ProcessGroup]:
    """Return a Gloo group of the ranks whose forwards run collectives together.

    These are the ranks linked through tensor- and expert-parallel groups. Returns None for
    a rank with no such peers.
    """
    parent = list(range(dist.get_world_size()))

    def root(rank):
        while parent[rank] != rank:
            parent[rank] = parent[parent[rank]]
            rank = parent[rank]
        return rank

    for partition in _rank_lists([pgs.tp, pgs.ep]):
        for ranks in partition:
            for rank in ranks[1:]:
                parent[root(rank)] = root(ranks[0])
    blocks: Dict[int, List[int]] = {}
    for rank in range(len(parent)):
        blocks.setdefault(root(rank), []).append(rank)
    group = _new_subgroups(sorted(blocks.values()), backend="gloo")
    if group.size() > 1:
        return group
    dist.destroy_process_group(group)
    return None


# Groups that a forward's collectives use. The worker creates their communicators up front.
_FORWARD_GROUPS = ("tp", "cp", "tp_cp", "ep", "expt_tp", "tp_ep", "mp")


def _connect(groups) -> None:
    """Create the NCCL communicators of `groups` now, instead of at first use beside decode."""
    probe = torch.zeros(1, device="cuda")
    for group in groups:
        if group.size() > 1 and dist.get_backend(group) == dist.Backend.NCCL:
            dist.all_reduce(probe, group=group)
    torch.cuda.synchronize()


def _all_ranks_have(needed_bytes: int, group: Optional[dist.ProcessGroup]) -> bool:
    """Return whether every rank of `group` has `needed_bytes` of device memory free."""
    deficit = torch.tensor([needed_bytes - torch.cuda.mem_get_info()[0]], dtype=torch.int64)
    if group is not None:
        dist.all_reduce(deficit, op=dist.ReduceOp.MAX, group=group)
    return int(deficit) <= 0


class PrefillWorker:
    """Prefill thread of a co-resident engine on this GPU.

    Args:
        model: The engine's model.
        tokenizer: The engine's tokenizer.
        config: The worker's config (see `coresident_configs`).
        prefill_sms: SM counts of the partitions a round may run on beside decode. None
            derives them from the GPU.
        expert_parallel_size: The worker's expert-parallel size, which must divide the
            model's. None uses the model's size.
    """

    def __init__(
        self,
        model,
        tokenizer,
        config: InferenceConfig,
        prefill_sms: Optional[List[int]] = None,
        expert_parallel_size: Optional[int] = None,
    ):
        pgs = config.resolve_pg_collection()
        check_supported(model.config, config, pgs, expert_parallel_size)
        check_cuda_env()
        self.decode_model = model
        self._tokenizer = tokenizer
        self.device = torch.cuda.current_device()
        self.model = None
        self._shared = ()
        self._decode_addresses = ()
        self.executor = None
        self._thread = None
        self._sampling_rng_state = None

        # With a smaller expert-parallel size, the GPUs whose decode experts make up one
        # prefill rank's experts share them over their own group.
        layout, self._expert_block, self._expert_stacks, self._expert_views = {}, None, [], ()
        if expert_parallel_size is not None and expert_parallel_size < pgs.ep.size():
            (expert_parallel,) = _rank_lists([pgs.ep])
            layout, blocks = prefill_layout(expert_parallel, pgs.ep.size() // expert_parallel_size)
            self._expert_block = _new_subgroups(blocks, backend="nccl")
        collections = [pgs, *_reachable(model, ProcessGroupCollection)]
        self._memo = _group_memo(list({id(c): c for c in collections}.values()), layout)
        self._groups = [g for g in self._memo.values() if isinstance(g, dist.ProcessGroup)]
        prefill_pgs = self._memo[id(pgs)]
        used = [getattr(prefill_pgs, name) for name in _FORWARD_GROUPS if name in vars(pgs)]
        if self._expert_block is not None:
            self._groups.append(self._expert_block)
            used.append(self._expert_block)
        _connect(used)
        # All workers of the engine's expert-parallel group run their rounds in lockstep,
        # because the engines act on each round together. This covers every prefill group.
        self._lockstep = _lockstep_group(pgs)
        self._config = replace(config, pg_collection=prefill_pgs)

        sm_counts = prefill_sms or halving_sm_counts(*sm_granularity())
        # The partitions a round may run on, then the whole GPU with its own hardware queues.
        self.levels = []
        try:
            self.levels = sm_partitions(sorted(set(sm_counts)))
            self.levels.append(whole_device_partition())
        except BaseException:
            self.close()
            raise

    def build_model(self) -> None:
        """Copy the engine's model (see `_shared_copy`). Call once its weights are present."""
        if self.model is not None:
            return
        InferenceMode.set_active()
        if self._expert_block is not None and not self._expert_stacks:
            self._expert_stacks = share_experts(self.decode_model, self._expert_block)
            self._expert_views = _storage_key(expert_stacks(self.decode_model))
            logger.info(
                "co-resident prefill: expert-parallel size %d, %.2f GB of expert weights per "
                "GPU (%d times decode's), shared with decode",
                self._config.pg_collection.ep.size(),
                sum(stack.nbytes for stack in self._expert_stacks) / 2**30,
                self._expert_block.size(),
            )
        self.model = _shared_copy(self.decode_model, self._memo).eval()
        if self._expert_block is not None:
            widen_experts(self.model, self._expert_stacks, self._config.pg_collection)
        self._shared = _storage_key(_shared_tensors(self.decode_model))

    def _decode_graph_addresses(self) -> tuple:
        """Addresses captured by decode. An eager layer can still rebind its parameters."""
        roots = dict.fromkeys(
            runner.base_module
            for module in self.decode_model.modules()
            if isinstance(module, CudaGraphManager)
            for runner in module.cudagraph_runners
            if runner.fwd_graph is not None
        )
        return tuple(t.data_ptr() for root in roots for t in _shared_tensors(root))

    def record_decode_capture(self) -> None:
        """Save the weight addresses after a fresh capture, including on resume."""
        self._decode_addresses = self._decode_graph_addresses()

    def refit(self, *, live_hybrid_state: bool = False) -> None:
        """Follow a refit of the engine's model. The thread must have stopped.

        A refit that writes the weights in place reaches the copy, since the copy shares
        them. With a smaller expert-parallel size, the experts of the GPU's block peers are
        then gathered again. A refit that rebinds the weights to new tensors, or reallocates
        derived state, does not reach the copy. Then the copy and the executor, whose graphs
        address it, are rebuilt.

        Expert stacks shared at a smaller expert-parallel size must be refit in place,
        because the engine's CUDA graphs address them.
        """
        if self.model is None:
            return
        # Check the bound stacks before inspecting derived state. A suspended
        # engine cannot prepare expert weights, and a rebind on one rank must
        # stop its peers before any of them enters the expert gather.
        if self._expert_block is not None:
            moved = _storage_key(expert_stacks(self.decode_model)) != self._expert_views
            if self._lockstep is not None:
                flag = torch.tensor([moved], dtype=torch.int32, device="cpu")
                dist.all_reduce(flag, op=dist.ReduceOp.MAX, group=self._lockstep)
                moved = bool(flag.item())
            if moved:
                raise RuntimeError(
                    "A refit rebound the expert weight stacks shared with co-resident prefill "
                    "at a smaller expert-parallel size; refit them in place"
                )
        rebuild = _storage_key(_shared_tensors(self.decode_model)) != self._shared
        stale = rebuild and self._decode_graph_addresses() != self._decode_addresses
        # Graph capture is collective. A change on a single
        # rank must lead every peer to the same rebuild or error.
        if self._lockstep is not None:
            flags = torch.tensor(
                [rebuild, stale, live_hybrid_state], dtype=torch.int32, device="cpu"
            )
            dist.all_reduce(flags, op=dist.ReduceOp.MAX, group=self._lockstep)
            rebuild, stale, live_hybrid_state = flags.tolist()
        if stale:
            raise RuntimeError(
                "Retained decode CUDA graphs still reference the previous weights. "
                "Refit captured parameters in place."
            )
        if rebuild and live_hybrid_state:
            # Prefill capture warms up on ordinary slots in the shared recurrent cache.
            raise RuntimeError("Refit weights in place while hybrid requests are active.")
        if self._expert_block is not None:
            gather_experts(self._expert_stacks, self._expert_block)
        if not rebuild:
            return
        self.release()
        self.model = None
        self.build_model()

    def start(
        self, engine_context, ready: torch.cuda.Event
    ) -> Tuple[queue.SimpleQueue, queue.SimpleQueue]:
        """Start the executor and return its request and reply queues.

        Only publish queues after startup succeeds. Otherwise shutdown could wait for
        an answer from a thread that never started.
        """
        if self.executor is None:
            try:
                self.executor = self._build_executor(engine_context)
            except BaseException:
                # A failed capture may already have installed runners for earlier levels.
                self._release_graphs()
                raise
        # Autograd modes are per thread. Serve in the engine thread's mode, so each thread
        # can update tensors the other creates.
        rounds, answers = queue.SimpleQueue(), queue.SimpleQueue()
        thread = threading.Thread(
            target=self._serve,
            args=(rounds, answers, ready, torch.is_inference_mode_enabled()),
            name="prefill",
            daemon=True,
        )
        thread.start()
        self._thread = thread
        return rounds, answers

    def join(self) -> None:
        """Wait for the thread. Call once the engine and its lockstep peers sent their stop."""
        if self._thread is not None:
            self._thread.join()
            self._thread = None

    def release(self) -> None:
        """Free the executor's CUDA graphs and buffers. The thread must have stopped.

        Call this before the engine frees the memory they address.
        """
        if self.executor is not None:
            # Rebuilding for a refit or a new KV allocation must not replay old samples.
            self._sampling_rng_state = self.executor.controller.sampling_rng.get_state()
            self._release_graphs()
            self.executor = None

    def _release_graphs(self) -> None:
        """Discard runners belonging to the previous or partially built context."""
        with thread_state_scope(PREFILL_THREAD_STATE):
            delete_cuda_graphs()
        forget_cuda_graphs(self.model)

    def close(self) -> None:
        """Free the executor, the model copy and the worker's process groups, and hand its
        green contexts back for reuse. The thread must have stopped."""
        self.release()
        # The thread state's buffers, such as symmetric memory, were set up over these groups.
        reset_thread_state(PREFILL_THREAD_STATE)
        for group in (*self._groups, self._lockstep):
            if group is not None:
                dist.destroy_process_group(group)
        self._groups, self._memo, self._lockstep = [], {}, None
        if self._expert_stacks:
            # The engine's model, for example an RL trainer's, goes back to its own experts.
            unshare_experts(self.decode_model)
        self._expert_block, self._expert_stacks, self._expert_views = None, [], ()
        self.model = None
        release_partitions(self.levels)
        self.levels = []

    def _serve(
        self,
        rounds: queue.SimpleQueue,
        answers: queue.SimpleQueue,
        ready: torch.cuda.Event,
        inference_mode: bool,
    ) -> None:
        try:
            set_thread_state(PREFILL_THREAD_STATE)
            torch.cuda.set_device(self.device)
            torch.cuda.set_stream(self.levels[-1].stream)
            with torch.inference_mode(inference_mode), torch.no_grad():
                self.executor.run(rounds, answers, ready)
        except BaseException as error:
            # Log here, since peers may be stuck waiting on this thread's collectives. The
            # engine raises the error at its next step.
            logger.exception("The co-resident prefill thread failed")
            answers.put(PrefillFailure(error))

    def _build_executor(self, engine_context) -> PrefillExecutor:
        """Build the executor's engine over `engine_context`'s memory and capture its graphs.

        The whole GPU's graph set is captured first. Then each smaller level's set is
        captured on its own stream, largest first. Capture stops as soon as some lockstep
        peer lacks free memory for another set as large as the last one.
        """
        from megatron.core.inference.engine_factory import build_dynamic_inference_engine

        levels = self.levels
        with thread_state_scope(PREFILL_THREAD_STATE), torch.no_grad():
            # A graph replays on the SMs and queues of the stream it was captured on.
            CudaGraphManager.global_capture_stream = levels[-1].stream
            with torch.cuda.stream(levels[-1].stream):
                reserved = torch.cuda.memory_reserved()
                torch.cuda.reset_peak_memory_stats()
                engine = build_dynamic_inference_engine(
                    model=self.model,
                    tokenizer=self._tokenizer,
                    inference_config=self._config,
                    engine_cls=PrefillExecutorEngine,
                    shared_cache=engine_context.inference_state_tensors(),
                )
                needed = torch.cuda.max_memory_reserved() - reserved
            captured = [levels[-1]]
            for level in reversed(levels[:-1]):
                # The next stream's warmups reuse the previous replay's buffers.
                # Drain before the CPU vote so every peer has finished using them.
                captured[-1].stream.synchronize()
                if not _all_ranks_have(needed, self._lockstep):
                    break
                CudaGraphManager.global_capture_stream = level.stream
                with torch.cuda.stream(level.stream):
                    engine.context.cuda_graph_set = level.sm_count
                    reserved = torch.cuda.memory_reserved()
                    torch.cuda.reset_peak_memory_stats()
                    engine.create_cuda_graphs()
                    needed = torch.cuda.max_memory_reserved() - reserved
                captured.append(level)
            CudaGraphManager.global_capture_stream = levels[-1].stream
            torch.cuda.synchronize()
        levels = sorted(captured, key=lambda level: level.sm_count)
        wave_tokens = max(
            (
                dims.token_count
                for dims in engine.context.cuda_graph_batch_dimensions_list
                if dims.prefill_req_count > 0
            ),
            default=None,
        )
        if wave_tokens is None:
            logger.warning("No CUDA graph serves prefill steps: prefill waves run eagerly")
        executor = PrefillExecutor(engine, self._lockstep, levels, max_wave_tokens=wave_tokens)
        # Both controllers inherit the same model seed and DP rank. Give prefill its own
        # random stream after warmup, keeping the generator the sampling backend holds.
        rng = engine.controller.sampling_rng
        if self._sampling_rng_state is None:
            rng.manual_seed(rng.initial_seed() ^ (1 << 31))
        else:
            rng.set_state(self._sampling_rng_state)
        logger.info(
            "co-resident prefill: SM levels %s, waves of up to %d tokens",
            [level.sm_count for level in levels],
            executor.max_wave_tokens,
        )
        return executor
