# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Plan virtual experts and exchange their weights and gradients within one EP group.

The fused planner produces two views of the same placement. The token dispatcher reads
one runtime expert ID per route. Weight owners read a destination-by-slot table to push
the selected experts' FC1 and FC2 weights into peer memory. In backward, each owner uses
the same table to find replica gradients and accumulate them into its native wgrad buffer.
"""

import functools
import math
from contextvars import copy_context

import torch
import torch.distributed as dist
import triton
import triton.language as tl
from packaging.version import Version

MAX_VIRTUAL_EXPERT_EP_SIZE = 64


# A TMA box spans at most 256 elements in its innermost dimension. Treat each flat
# section as rows of uint64 words for weight copies or rows of BF16/FP32 for gradients.
_ROW = tl.constexpr(256)
_GRAD_TILE_BYTES = 32768
_PUSH_TILE_BYTES = 16384
_PUSH_TILE_BYTES_RUBIN = 32768
_NUM_STAGES = tl.constexpr(4)

# The grid barrier toggles one high bit, so a block detects completion from its own
# pre-arrival value and the barrier resets itself.
_GRID_SYNC_TAG = tl.constexpr(0x40000000)
# One int32 word per ordered rank pair inside the symmetric-memory signal pad.
_SIGNAL_STRIDE = tl.constexpr(4)
_BARRIER_TIMEOUT_NS = tl.constexpr(100_000_000_000)
# 2**18 polls is about 0.05--0.75, allow roughly 1--2 s of timeout sampling slack.
_BARRIER_CLOCK_INTERVAL = tl.constexpr(1 << 18)
# Fixed planner grid, leaving compute resources for the overlapping attention/shared MLP.
PLANNER_PROGRAMS = 32
_PLANNER_PROGRAMS = tl.constexpr(PLANNER_PROGRAMS)
_ROUTE_TILE = tl.constexpr(512)
# One 128-byte line per flag word of the planner's scratch arena.
_FLAG_STRIDE = tl.constexpr(32)


@triton.jit
def _check_barrier_timeout(start, polls, LABEL: tl.constexpr):
    """Sample the GPU timer periodically so healthy polls pay only for the atomic.

    A stalled rank traps even with device assertions disabled. CUDA reports the failure
    asynchronously. Peers still polling the rendezvous time out on their own timers.
    """
    polls += 1
    if polls % _BARRIER_CLOCK_INTERVAL == 0:
        now = tl.extra.cuda.globaltimer()
        if (now - start).to(tl.uint64) >= _BARRIER_TIMEOUT_NS:
            tl.inline_asm_elementwise(
                f"trap; // {LABEL}\n", "=l,0", [now], dtype=tl.int64, is_pure=False, pack=1
            )
    return polls


@triton.jit
def _grid_sync(grid_barrier, NUM_SMS: tl.constexpr):
    """Synchronize the participating blocks of a resident cooperative grid.

    The increments sum to one tag per barrier. The final arrival flips the tag bit,
    which every block can detect relative to the value it saw on entry.
    """
    tl.debug_barrier()
    increment = tl.where(tl.program_id(0) == 0, _GRID_SYNC_TAG - (NUM_SMS - 1), 1)
    previous = tl.atomic_add(grid_barrier, increment, sem="release", scope="gpu")
    complete = False
    start = tl.extra.cuda.globaltimer()
    polls = 0
    while not complete:
        current = tl.atomic_add(grid_barrier, 0, sem="acquire", scope="gpu")
        complete = ((current ^ previous) & _GRID_SYNC_TAG) != 0
        polls = _check_barrier_timeout(start, polls, "virtual-expert grid barrier stalled")
    tl.debug_barrier()


@triton.jit
def _most_loaded(loads, valid, HIGHEST: tl.constexpr = False):
    """Select by load, breaking placement ties low and replica-slot ties high."""
    best = tl.max(tl.where(valid, loads, -2147483648), 0)
    ids = tl.arange(0, loads.shape[0])
    tied = valid & (loads == best)
    if HIGHEST:
        return best, tl.max(tl.where(tied, ids, -1), 0)
    return best, tl.min(tl.where(tied, ids, loads.shape[0]), 0)


@triton.jit
def _prefix_maximum(a, b):
    return tl.maximum(a, b)


# Route-count and slot asserts require TRITON_DEBUG=1; barrier timeouts are always enabled.
@triton.jit(do_not_specialize=["source_rank"])
def _plan_virtual_expert_routes_kernel(
    top_indices,
    virtual_experts,
    experts_to_copy,
    scratch,
    counts_sym_mem,
    source_rank,
    peer_bases,
    signal_bases,
    NUM_TOKENS: tl.constexpr,
    ROUTER_TOPK: tl.constexpr,
    EP_SIZE: tl.constexpr,
    NUM_EXPERTS: tl.constexpr,
    ALIGNMENT: tl.constexpr = 1,
):
    """Place replicas and remap this rank's routes in one cooperative launch.

    All programs histogram contiguous token-major routes. The placement programs exchange
    counts and assign replicas, striding over ranks when EP exceeds the grid size. Alignment
    sets the unit of placement, with lower ranks taking the remainder blocks. After placement,
    every program maps its original routes to native or replica slots. Dispatch orders
    successive plans across ranks so peers can reuse the symmetric histogram windows.
    """

    PLACEMENT_PROGRAMS: tl.constexpr = min(EP_SIZE, _PLANNER_PROGRAMS)
    RANKS_PER_PROGRAM: tl.constexpr = tl.cdiv(EP_SIZE, _PLANNER_PROGRAMS)
    NUM_EXPERTS_PER_GPU: tl.constexpr = NUM_EXPERTS // EP_SIZE
    BLOCK_EP_SIZE: tl.constexpr = 1 << (EP_SIZE - 1).bit_length()
    BLOCK_NUM_EXPERTS_PER_GPU: tl.constexpr = 1 << (NUM_EXPERTS_PER_GPU - 1).bit_length()
    BLOCK_NUM_EXPERTS: tl.constexpr = 1 << (NUM_EXPERTS - 1).bit_length()
    grid_sync = scratch + _FLAG_STRIDE
    balance = scratch + 2 * _FLAG_STRIDE
    allocation = balance + EP_SIZE
    boundaries = allocation + NUM_EXPERTS * EP_SIZE
    slots = boundaries + NUM_EXPERTS * BLOCK_EP_SIZE
    histogram_rows = slots + NUM_EXPERTS * EP_SIZE
    running_counts = histogram_rows + _PLANNER_PROGRAMS * NUM_EXPERTS
    totals = running_counts + _PLANNER_PROGRAMS * NUM_EXPERTS
    program = tl.program_id(0)
    experts = tl.arange(0, BLOCK_NUM_EXPERTS)
    valid_experts = experts < NUM_EXPERTS
    ranks = tl.arange(0, BLOCK_EP_SIZE)
    valid_ranks = ranks < EP_SIZE
    tokens_per_program: tl.constexpr = tl.cdiv(NUM_TOKENS, _PLANNER_PROGRAMS)
    program_start = program * tokens_per_program * ROUTER_TOPK
    program_end = tl.minimum((program + 1) * tokens_per_program, NUM_TOKENS) * ROUTER_TOPK
    flat = tl.arange(0, _ROUTE_TILE)

    # Keep each program's row for remapping. The local sum is the histogram sent to peers.
    row = tl.zeros((BLOCK_NUM_EXPERTS,), dtype=tl.int32)
    for route_start in tl.range(program_start, program_end, _ROUTE_TILE, loop_unroll_factor=1):
        offsets = route_start + flat
        valid = offsets < program_end
        ids = tl.load(top_indices + offsets, mask=valid, other=0)
        row += tl.histogram(ids.to(tl.int32), BLOCK_NUM_EXPERTS, mask=valid)
    tl.store(histogram_rows + program * NUM_EXPERTS + experts, row, mask=valid_experts)
    tl.atomic_add(totals + experts, row, mask=valid_experts)
    _grid_sync(grid_sync, _PLANNER_PROGRAMS)

    if program < PLACEMENT_PROGRAMS:
        owned_ranks = program + tl.arange(0, RANKS_PER_PROGRAM) * _PLANNER_PROGRAMS
        valid_owned_ranks = owned_ranks < EP_SIZE
        histogram = tl.load(totals + experts, mask=valid_experts, other=0)
        # Use the local address so release/acquire also orders our own histogram loads.
        peer_counts = tl.load(
            peer_bases.to(tl.pointer_type(tl.int64)) + owned_ranks, mask=valid_owned_ranks, other=0
        )
        counts_base = tl.where(owned_ranks == source_rank, counts_sym_mem.to(tl.int64), peer_counts)
        peer_rows = counts_base.to(tl.pointer_type(tl.int32)) + source_rank * NUM_EXPERTS
        tl.store(
            peer_rows[:, None] + experts[None, :],
            histogram[None, :],
            mask=valid_owned_ranks[:, None] & valid_experts[None, :],
        )
        # Completed/inactive lanes can retarget this block's scratch word until remapping.
        _rendezvous(
            signal_bases,
            source_rank,
            owned_ranks,
            valid_owned_ranks,
            running_counts + program * NUM_EXPERTS,
            LABEL="virtual-expert planner: histogram exchange stalled",
        )
        _grid_sync(scratch, PLACEMENT_PROGRAMS)
        if program == 0:
            tl.store(totals + experts, 0, mask=valid_experts)

        # Keep owned totals across the barrier to avoid rereading the global histogram.
        owned_experts = tl.arange(0, RANKS_PER_PROGRAM * BLOCK_NUM_EXPERTS_PER_GPU)
        owners = program + (owned_experts // BLOCK_NUM_EXPERTS_PER_GPU) * _PLANNER_PROGRAMS
        local_ids = owned_experts % BLOCK_NUM_EXPERTS_PER_GPU
        native_ids = owners * NUM_EXPERTS_PER_GPU + local_ids
        source_counts = tl.load(
            counts_sym_mem + ranks[:, None] * NUM_EXPERTS + native_ids[None, :],
            mask=valid_ranks[:, None]
            & (owners[None, :] < EP_SIZE)
            & (local_ids[None, :] < NUM_EXPERTS_PER_GPU),
            other=0,
        )
        owned_totals = tl.sum(source_counts, axis=0).to(tl.int32)
        owned_prefix = tl.sum(tl.where(ranks[:, None] < source_rank, source_counts, 0), axis=0).to(
            tl.int32
        )
        # Round each global logical expert exactly once. Placement operates in blocks;
        # ordinals remain real routes, with conceptual padding only at each expert's end.
        owned_totals = tl.cdiv(owned_totals, ALIGNMENT)

        rows = counts_sym_mem + owned_ranks[:, None] * NUM_EXPERTS + experts[None, :]
        mask = valid_owned_ranks[:, None] & valid_experts[None, :]
        source_total = tl.sum(tl.load(rows, mask=mask, other=0), 1)
        tl.device_assert(
            (source_total == NUM_TOKENS * ROUTER_TOPK) | ~valid_owned_ranks,
            "virtual-expert planner: a rank's route count differs from tokens * topk",
        )
        per_rank = tl.reshape(owned_totals, (RANKS_PER_PROGRAM, BLOCK_NUM_EXPERTS_PER_GPU))
        tl.store(balance + owned_ranks, tl.sum(per_rank, 1), mask=valid_owned_ranks)
        _grid_sync(scratch, PLACEMENT_PROGRAMS)

        local_experts = tl.arange(0, BLOCK_NUM_EXPERTS_PER_GPU)
        valid_local_experts = local_experts < NUM_EXPERTS_PER_GPU
        for owned in tl.static_range(RANKS_PER_PROGRAM):
            placing_rank = program + owned * _PLANNER_PROGRAMS
            if placing_rank < EP_SIZE:
                native_experts = placing_rank * NUM_EXPERTS_PER_GPU + local_experts
                indices = owned * BLOCK_NUM_EXPERTS_PER_GPU + local_experts
                native_totals = tl.gather(owned_totals, indices, axis=0)
                routes_before_source = tl.gather(owned_prefix, indices, axis=0)
                # Cover the receiver's whole deficit from one sender, even if that sender
                # gives up more than its excess. A receiver has room for one rank's worth
                # of distinct experts. Filling from several senders could exhaust its slots.
                loads = tl.load(balance + ranks, mask=valid_ranks, other=0)
                if ALIGNMENT == 1:
                    targets = NUM_TOKENS * ROUTER_TOPK
                else:
                    total_blocks = tl.sum(loads, 0)
                    targets = total_blocks // EP_SIZE + (ranks < total_blocks % EP_SIZE)
                balances = tl.where(valid_ranks, loads - targets, 0)
                # quotas[d] counts placement units sent to d: rows at A=1, blocks otherwise.
                quotas = tl.zeros((BLOCK_EP_SIZE,), dtype=tl.int32)
                quota_step = 0
                while (quota_step < EP_SIZE) & (tl.max(balances, 0) > 0):
                    quota_step += 1
                    _, overloaded = _most_loaded(balances, valid_ranks)
                    moved, receiver = _most_loaded(-balances, valid_ranks)
                    quotas = tl.where(
                        (overloaded == placing_rank) & (ranks == receiver), moved, quotas
                    )
                    balances = tl.where(ranks == overloaded, balances - moved, balances)
                    balances = tl.where(ranks == receiver, 0, balances)
                # allocations[local_expert, destination_rank]
                allocations = tl.where(ranks[None, :] == placing_rank, native_totals[:, None], 0)
                remaining = native_totals
                placement_step = 0
                while (placement_step < EP_SIZE + NUM_EXPERTS_PER_GPU) & (tl.max(quotas, 0) > 0):
                    placement_step += 1
                    max_quota, destination = _most_loaded(quotas, valid_ranks)
                    max_remaining, local_expert = _most_loaded(remaining, valid_local_experts)
                    moved = tl.minimum(max_quota, max_remaining).to(tl.int32)
                    transfer = tl.where(
                        ranks[None, :] == destination,
                        moved,
                        tl.where(ranks[None, :] == placing_rank, -moved, 0),
                    )
                    allocations += tl.where(local_experts[:, None] == local_expert, transfer, 0)
                    remaining -= tl.where(local_experts == local_expert, moved, 0)
                    quotas = tl.where(ranks == destination, quotas - moved, quotas)
                allocations *= ALIGNMENT
                tl.store(
                    allocation + native_experts[:, None] * EP_SIZE + ranks[None, :],
                    allocations,
                    mask=valid_local_experts[:, None] & valid_ranks[None, :],
                )
                tl.store(
                    boundaries + native_experts[:, None] * BLOCK_EP_SIZE + ranks[None, :],
                    tl.cumsum(allocations, axis=1) - routes_before_source[:, None],
                    mask=valid_local_experts[:, None],
                )

        _grid_sync(scratch, PLACEMENT_PROGRAMS)

        for owned in tl.static_range(RANKS_PER_PROGRAM):
            placing_rank = program + owned * _PLANNER_PROGRAMS
            if placing_rank < EP_SIZE:
                owner = experts // NUM_EXPERTS_PER_GPU
                valid_remote = (experts < NUM_EXPERTS) & (owner != placing_rank)
                counts = tl.load(
                    allocation + experts * EP_SIZE + placing_rank, mask=valid_remote, other=-1
                )
                for slot in tl.range(0, NUM_EXPERTS_PER_GPU, 1, loop_unroll_factor=1):
                    maximum, expert = _most_loaded(counts, valid_remote, HIGHEST=True)
                    selected = tl.where(maximum > 0, expert, -1).to(tl.int32)
                    tl.store(experts_to_copy + placing_rank * NUM_EXPERTS_PER_GPU + slot, selected)
                    tl.store(slots + selected * EP_SIZE + placing_rank, slot, mask=selected >= 0)
                    counts = tl.where(experts == expert, -1, counts)

                tl.device_assert(
                    tl.max(tl.where(valid_remote, counts, -1), axis=0) <= 0,
                    "virtual-expert placement needs more virtual-expert slots than experts",
                )

    # Every program remaps tokens using the slots written by the placement programs.
    _grid_sync(grid_sync, _PLANNER_PROGRAMS)
    GATHER_RUNNING: tl.constexpr = NUM_EXPERTS <= 512
    HISTOGRAM_TILE: tl.constexpr = min(16, 8192 // BLOCK_NUM_EXPERTS)
    # A route's ordinal within its expert determines which replica receives it. Count
    # earlier programs' routes first, then earlier occurrences within this program.
    # The placement boundaries already account for all lower source ranks.
    running = tl.zeros((BLOCK_NUM_EXPERTS,), dtype=tl.int32)
    rows_tile = tl.arange(0, HISTOGRAM_TILE)
    for row_start in tl.range(0, program, HISTOGRAM_TILE):
        rows = row_start + rows_tile
        ptrs = histogram_rows + rows[:, None] * NUM_EXPERTS + experts[None, :]
        mask = (rows[:, None] < program) & valid_experts[None, :]
        running += tl.sum(tl.load(ptrs, mask=mask, other=0), 0)
    for route_start in tl.range(program_start, program_end, _ROUTE_TILE, loop_unroll_factor=1):
        # Small histograms stay in registers; larger layouts retain the memory fallback.
        if not GATHER_RUNNING:
            tl.store(running_counts + program * NUM_EXPERTS + experts, running, mask=valid_experts)
            tl.debug_barrier()
        route_offsets = route_start + flat
        valid = route_offsets < program_end
        ids = tl.load(top_indices + route_offsets, mask=valid, other=0).to(tl.int32)
        # Sorting by (expert ID, original offset) groups equal IDs in token order.
        # The offset also takes each runtime ID back to its original top-k position.
        packed = tl.sort(tl.where(valid, ids, NUM_EXPERTS) * _ROUTE_TILE + flat, descending=False)
        sorted_ids = packed // _ROUTE_TILE
        previous_ids = tl.gather(sorted_ids, tl.maximum(flat - 1, 0), axis=0)
        first = (flat == 0) | (sorted_ids != previous_ids)
        starts = tl.associative_scan(tl.where(first, flat, 0), 0, _prefix_maximum)
        earlier = flat - starts
        valid = sorted_ids < NUM_EXPERTS
        ids = tl.where(valid, sorted_ids, 0)
        original = packed % _ROUTE_TILE
        route_offsets = route_start + original
        if GATHER_RUNNING:
            ordinal = tl.gather(running, ids, axis=0)
        else:
            ordinal = tl.load(running_counts + program * NUM_EXPERTS + ids, mask=valid, other=0)
        ordinal += earlier
        # Find the first cumulative allocation above this route's ordinal.
        # The final boundary exceeds every valid local ordinal, so skip it.
        destination = tl.zeros((_ROUTE_TILE,), dtype=tl.int32)
        for bit in tl.static_range((EP_SIZE - 1).bit_length() - 1, -1, -1):
            probe = destination + (1 << bit)
            ptr = boundaries + ids * BLOCK_EP_SIZE + probe - 1
            end = tl.load(ptr, mask=valid & (probe < EP_SIZE), other=2147483647)
            destination = tl.where(end <= ordinal, probe, destination)
        remote = valid & (destination != ids // NUM_EXPERTS_PER_GPU)
        slot = tl.load(slots + ids * EP_SIZE + destination, mask=remote, other=0)
        runtime = destination * (2 * NUM_EXPERTS_PER_GPU) + tl.where(
            remote, NUM_EXPERTS_PER_GPU + slot, ids % NUM_EXPERTS_PER_GPU
        )
        tl.store(virtual_experts + route_offsets, runtime.to(tl.int16), mask=valid)
        running += tl.histogram(ids, BLOCK_NUM_EXPERTS, mask=valid)


def _scratch_layout(num_experts: int, ep_size: int) -> tuple[dict, int]:
    """Fields of the planner's int32 scratch arena as ``name -> (offset, shape)`` plus its total
    size; mirrors the field offsets in ``_plan_virtual_expert_routes_kernel``."""
    block_ep = 1 << (ep_size - 1).bit_length()
    # Each flag word gets its own 128-byte line (the kernel's _FLAG_STRIDE).
    fields = (
        ("placement_grid_sync", (1,)),
        ("_pad0", (_FLAG_STRIDE.value - 1,)),
        ("grid_sync", (1,)),
        ("_pad1", (_FLAG_STRIDE.value - 1,)),
        ("balance", (ep_size,)),  # native block count per rank
        ("allocation", (num_experts, ep_size)),  # padded rows of each expert per destination
        ("destination_boundaries", (num_experts, block_ep)),  # segment ends, local ordinals
        ("virtual_expert_slots", (num_experts, ep_size)),  # slot holding an expert on a rank
        ("program_histogram", (PLANNER_PROGRAMS, num_experts)),
        ("running_counts", (PLANNER_PROGRAMS, num_experts)),
        ("tokens_per_expert", (num_experts,)),  # atomic histogram target, zeroed after use
    )
    layout, offset = {}, 0
    for name, shape in fields:
        layout[name] = (offset, shape)
        offset += math.prod(shape)
    return layout, offset


class VirtualExpertPlannerWorkspace:
    """Reusable planner scratch and symmetric histogram window for one EP group.

    Each source writes its row into every rank's [EP, num_experts] histogram window.
    Placement can then read all source counts locally. Intermediate allocations, slot
    indices and per-program histograms share the int32 scratch arena on this rank.
    """

    def __init__(self, *, num_experts: int, device: torch.device, group: dist.ProcessGroup) -> None:
        if Version(triton.__version__) < Version("3.5.0"):
            raise RuntimeError(f"MoonEP requires Triton >= 3.5.0; found {triton.__version__}.")
        import torch.distributed._symmetric_memory as symm_mem

        ep_size = dist.get_world_size(group=group)
        if ep_size > MAX_VIRTUAL_EXPERT_EP_SIZE:
            raise ValueError(
                f"Virtual-expert planner supports at most {MAX_VIRTUAL_EXPERT_EP_SIZE} EP ranks."
            )
        self.planner_kernels = {}
        self.rank = dist.get_rank(group=group)
        # The window needs the group's communicator (created by a first collective).
        dist.all_reduce(torch.zeros(1, device=device), group=group)
        if symm_mem.get_backend(device) != "NCCL":
            symm_mem.set_backend("NCCL")
        window = symm_mem.empty(ep_size * num_experts, dtype=torch.int32, device=device)
        self.histogram_handle = symm_mem.rendezvous(window, group)
        if self.histogram_handle.signal_pad_size < ep_size * 4:
            raise RuntimeError(
                "Virtual-expert planner needs one signal word per EP rank; the symmetric memory "
                f"signal pad holds {self.histogram_handle.signal_pad_size} bytes for {ep_size} "
                "ranks."
            )
        self.gathered_counts = window.view(ep_size, num_experts)
        self._fields, size = _scratch_layout(num_experts, ep_size)
        self.scratch = torch.zeros(size, dtype=torch.int32, device=device)

    def field(self, name: str) -> torch.Tensor:
        """View one field of the scratch arena."""
        offset, shape = self._fields[name]
        return self.scratch[offset : offset + math.prod(shape)].view(shape)

    def destroy(self) -> None:
        """Drop the symmetric window while its process group is still alive."""
        if self.histogram_handle is not None:
            torch.cuda.synchronize(self.gathered_counts.device)
        self.histogram_handle = self.gathered_counts = None


def launch_virtual_expert_planner(
    top_indices: torch.Tensor, workspace, alignment: int = 1
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the runtime route IDs and the replica copy table from one cooperative launch.

    The dispatcher consumes int16 IDs shaped like the router's [tokens, topk] input.
    Transport consumes an int32 [EP, local_experts] table of global expert IDs, with
    -1 for each unused destination slot.
    """
    num_tokens, router_topk = top_indices.shape
    ep_size, num_experts = workspace.gathered_counts.shape
    empty = functools.partial(torch.empty, device=top_indices.device)
    virtual_experts = empty((num_tokens, router_topk), dtype=torch.int16)
    experts_to_copy = empty((ep_size, num_experts // ep_size), dtype=torch.int32)
    # Reuse the compiled launcher across layers. Triton specializes pointer alignment,
    # and a contiguous slice can start at a different byte offset from its parent.
    kernel_key = (top_indices.shape, top_indices.dtype, top_indices.data_ptr() % 16, alignment)
    args = (
        top_indices,
        virtual_experts,
        experts_to_copy,
        workspace.scratch,
        workspace.gathered_counts,
        workspace.rank,
        int(workspace.histogram_handle.buffer_ptrs_dev),
        int(workspace.histogram_handle.signal_pad_ptrs_dev),
    )
    grid = (PLANNER_PROGRAMS, 1, 1)
    kernel = workspace.planner_kernels.get(kernel_key)
    if kernel is None:
        workspace.planner_kernels[kernel_key] = _plan_virtual_expert_routes_kernel[grid](
            *args,
            NUM_TOKENS=num_tokens,
            ROUTER_TOPK=router_topk,
            EP_SIZE=ep_size,
            NUM_EXPERTS=num_experts,
            ALIGNMENT=alignment,
            launch_cooperative_grid=True,
            num_warps=4,
        )
    else:
        kernel[grid](*args)
    return virtual_experts, experts_to_copy


@triton.jit
def _handshake(
    address,
    pending,
    dummy,
    COMPARE: tl.constexpr,
    VALUE: tl.constexpr,
    SEM: tl.constexpr,
    LABEL: tl.constexpr,
):
    """Flip one signal per peer, polling all pending peers in parallel.

    CAS has no lane mask. Redirect a completed lane to scratch so a late poll cannot
    flip the real signal again after its peer has reset it for the next rendezvous.
    """
    compare = tl.full(address.shape, COMPARE, tl.int32)
    flipped = tl.full(address.shape, VALUE, tl.int32)
    start = tl.extra.cuda.globaltimer()
    polls = 0
    while tl.sum(pending.to(tl.int32), 0) > 0:
        target = tl.where(pending, address, dummy.to(tl.int64)).to(tl.pointer_type(tl.int32))
        previous = tl.atomic_cas(target, compare, flipped, sem=SEM, scope="sys")
        pending = pending & (previous != compare)
        polls = _check_barrier_timeout(start, polls, LABEL)


@triton.jit
def _rendezvous(signal_bases, rank, peers, valid, dummy, LABEL: tl.constexpr):
    """Release to every peer, then acquire each peer’s release from the local signal pad."""
    # A release covers only the stores its thread has observed; the block barrier lets one
    # thread's release cover every warp's preceding stores.
    tl.debug_barrier()
    signals = signal_bases.to(tl.pointer_type(tl.int64))
    remote = tl.load(signals + peers, mask=valid, other=0) + rank * _SIGNAL_STRIDE
    local = tl.load(signals + rank) + peers * _SIGNAL_STRIDE
    _handshake(remote, valid, dummy, 0, 1, "release", LABEL)
    _handshake(local, valid, dummy, 1, 0, "acquire", LABEL)


@triton.jit
def _exit_cross_rank_barrier(signals, rank, WORLD: tl.constexpr, NUM_SMS: tl.constexpr):
    """Publish ordinary stores and release non-last CTAs immediately before peer rendezvous."""
    # All CTAs were gang-launched cooperatively, so there is no launch starvation. Once each
    # CTA finishes its stores, the first NUM_SMS - 1 CTAs exit immediately to free their SMs
    # and shared memory for concurrent compute while only the last CTA runs the rendezvous.
    signal_bases, grid_barrier, dummy = signals
    tl.debug_barrier()
    arrived = tl.atomic_add(grid_barrier, 1, sem="acq_rel", scope="sys")
    if (arrived & (_GRID_SYNC_TAG - 1)) == NUM_SMS - 1:
        tl.store(grid_barrier, 0)
        peers = tl.arange(0, 1 << (WORLD - 1).bit_length())
        label: tl.constexpr = "virtual-expert transport rendezvous stalled"
        _rendezvous(signal_bases, rank, peers, peers < WORLD, dummy, label)
        # Bridge the system-scope acquire's generic-proxy visibility to subsequent TMA reads.
        threads = tl.zeros([tl.extra.cuda.num_threads()], tl.int32)
        tl.inline_asm_elementwise(
            "fence.proxy.async.global;", "=r,0", [threads], dtype=tl.int32, is_pure=False, pack=1
        )


@triton.jit(do_not_specialize=["rank"])
def _ep_entry_rendezvous_and_compact_kernel(
    sources,
    plan,
    signal_bases,
    dummy,
    rank,
    NUM_LOCAL_EXPERTS: tl.constexpr,
    WORLD: tl.constexpr,
):
    """Compact replica source lists and run the entry cross-rank rendezvous on a single CTA.

    Running the entry wait on 1 CTA (0 KiB smem) avoids pinning NUM_SMS SMs x 224 KiB smem
    while peers finish backward GEMMs; the subsequent cooperative grad-reduce kernel still
    gang-launches all NUM_SMS CTAs atomically with no launch starvation.
    """
    entry, owner_expert, mine = _owned_slots(plan, rank, WORLD, NUM_LOCAL_EXPERTS)
    virtual_experts = sources + NUM_LOCAL_EXPERTS * WORLD
    found = 0
    for expert in tl.range(0, NUM_LOCAL_EXPERTS, num_stages=1):
        source = mine & (owner_expert == expert)
        tl.store(
            sources + expert * WORLD + tl.cumsum(source.to(tl.int32), 0) - 1, entry, mask=source
        )
        count = tl.sum(source.to(tl.int32), 0)
        tl.store(virtual_experts + found, expert * WORLD + count - 1)
        found += (count != 0).to(tl.int32)
    tl.store(virtual_experts + NUM_LOCAL_EXPERTS, found)
    peers = tl.arange(0, 1 << (WORLD - 1).bit_length())
    label: tl.constexpr = "virtual-expert transport rendezvous stalled"
    _rendezvous(signal_bases, rank, peers, peers < WORLD, dummy, label)


@triton.jit
def _owned_slots(plan, rank, WORLD: tl.constexpr, NUM_LOCAL_EXPERTS: tl.constexpr):
    entry = tl.arange(0, 1 << (WORLD * NUM_LOCAL_EXPERTS - 1).bit_length())
    planned = entry < WORLD * NUM_LOCAL_EXPERTS
    owner_expert = tl.load(plan + entry, mask=planned, other=-1) - rank * NUM_LOCAL_EXPERTS
    mine = planned & (owner_expert >= 0) & (owner_expert < NUM_LOCAL_EXPERTS)
    return entry, owner_expert, mine


@triton.jit
def _push_section(base, dest, start, stop, MEMBER_BYTES: tl.constexpr, TILE_BYTES: tl.constexpr):
    """Copy this segment's tiles of one packed data or scale section."""
    ROW: tl.constexpr = min(_ROW, TILE_BYTES // 8)
    ROWS: tl.constexpr = MEMBER_BYTES // 8 // ROW
    TILE_ROWS: tl.constexpr = TILE_BYTES // 8 // ROW
    if start < stop:
        source = tl.make_tensor_descriptor(
            base.to(tl.pointer_type(tl.uint64)), [ROWS, ROW], [ROW, 1], [TILE_ROWS, ROW]
        )
        destination_base = tl.multiple_of(dest, 16).to(tl.pointer_type(tl.uint64))
        for tile in tl.range(start, stop, num_stages=_NUM_STAGES):
            row = tile * TILE_ROWS
            values = source.load([row, 0])
            offsets = (row + tl.arange(0, TILE_ROWS)[:, None]).to(tl.int64) * ROW + tl.arange(
                0, ROW
            )[None, :]
            tl.store(destination_base + offsets, values, eviction_policy="evict_first")


# ``rank`` must not be specialized: Triton would otherwise compile one kernel per rank value.
@triton.jit(do_not_specialize=["rank"])
def _virtual_expert_weight_push_kernel(
    bases,
    amax_bases,
    peer_bases,
    plan,
    signals,
    rank,
    SECTIONS: tl.constexpr,
    TOTAL_TILES: tl.constexpr,
    AMAX_OFFSET: tl.constexpr,
    NUM_LOCAL_EXPERTS: tl.constexpr,
    WORLD: tl.constexpr,
    NUM_SMS: tl.constexpr,
):
    """Copy the experts owned by this rank into their planned replica slots.

    In the destination-major plan, entries for one owner can be sparse. A prefix sum
    numbers its active entries densely so blocks divide the actual bytes evenly among them.
    Each segment spans tiles from both FCs, including scales when present. One
    rendezvous publishes the entire push, including the NVFP4 amax values.
    """
    entry, _, mine = _owned_slots(plan, rank, WORLD, NUM_LOCAL_EXPERTS)
    ordinal = tl.cumsum(mine.to(tl.int32), 0) - 1
    active = tl.sum(mine.to(tl.int32), 0)
    block = tl.program_id(0)

    total_work = active * TOTAL_TILES
    work_lo = block * total_work // NUM_SMS
    work_hi = (block + 1) * total_work // NUM_SMS
    if work_lo < work_hi:
        slot_lo = work_lo // TOTAL_TILES
        slot_hi = (work_hi - 1) // TOTAL_TILES
        for virtual_expert in tl.range(slot_lo, slot_hi + 1, num_stages=1):
            chosen = tl.sum(tl.where(mine & (ordinal == virtual_expert), entry, 0), 0)
            destination = chosen // NUM_LOCAL_EXPERTS
            slot = (chosen % NUM_LOCAL_EXPERTS).to(tl.int64)
            expert = tl.load(plan + chosen) - rank * NUM_LOCAL_EXPERTS
            arena = tl.load(peer_bases.to(tl.pointer_type(tl.int64)) + destination)
            first = tl.maximum(work_lo - virtual_expert * TOTAL_TILES, 0)
            last = tl.minimum(work_hi - virtual_expert * TOTAL_TILES, TOTAL_TILES)
            offset = 0
            for c in tl.static_range(len(SECTIONS)):
                tiles = SECTIONS[c][0] // SECTIONS[c][2]
                lo = tl.maximum(first - offset, 0)
                hi = tl.minimum(last - offset, tiles)
                dest = arena + SECTIONS[c][1] + slot * SECTIONS[c][0]
                _push_section(
                    tl.load(bases[c] + expert), dest, lo, hi, SECTIONS[c][0], SECTIONS[c][2]
                )
                offset += tiles
            if len(amax_bases) and first == 0:
                maxima = (arena + AMAX_OFFSET).to(tl.pointer_type(tl.float32))
                for fc in tl.static_range(len(amax_bases)):
                    ptr = tl.load(amax_bases[fc] + expert).to(tl.pointer_type(tl.float32))
                    tl.store(maxima + fc * NUM_LOCAL_EXPERTS + slot, tl.load(ptr))
    _exit_cross_rank_barrier(signals, rank, WORLD, NUM_SMS)


@triton.jit
def _staging_pointer(arena, address, ELEMENT_BYTES: tl.constexpr):
    """Recover the aligned native wgrad pointer from its integer pointer-table entry.

    Expressing the address as an aligned offset from a typed base gives Triton the
    alignment it needs to pipeline the native read alongside peer TMA reads.
    """
    offset = (tl.load(address) - arena.to(tl.int64)) // ELEMENT_BYTES
    return arena + tl.multiple_of(offset, 16 // ELEMENT_BYTES)


@triton.jit
def _grad_source(source, fc_base, rows, NUM_LOCAL_EXPERTS: tl.constexpr):
    slot = tl.load(source)
    return slot // NUM_LOCAL_EXPERTS, fc_base + slot % NUM_LOCAL_EXPERTS * rows


@triton.jit
def _reduce_fixed_sources(
    window,
    native,
    sources,
    fc_base,
    rows,
    low,
    high,
    NUM_LOCAL_EXPERTS: tl.constexpr,
    TILE_ROWS: tl.constexpr,
    COUNT: tl.constexpr,
):
    """Keep the peer addresses in registers for small replica counts."""
    locations = ()
    for j in tl.static_range(COUNT):
        locations += (_grad_source(sources + j, fc_base, rows, NUM_LOCAL_EXPERTS),)
    # Pipeline one native tile and COUNT peer tiles per iteration in 224 KiB of shared memory.
    for tile in tl.range(low, high, num_stages=1 + 28 // (COUNT + 1)):
        row = tile * TILE_ROWS
        offset = (row + tl.arange(0, TILE_ROWS)[None, :, None]).to(tl.int64) * _ROW + tl.arange(
            0, _ROW
        )
        value = tl.load(native + offset).to(tl.float32)
        for j in tl.static_range(COUNT):
            peer, first = locations[j]
            value += window.load([peer, first + row, 0]).to(tl.float32)
        tl.store(native + offset, value, eviction_policy="evict_first")


@triton.jit(do_not_specialize=["rank"])
def _virtual_expert_grad_reduce_kernel(
    arena,
    native_bases,
    sources,
    peer_bases,
    plan,
    signals,
    rank,
    FC_ROWS: tl.constexpr,
    TILE_ROWS: tl.constexpr,
    ELEMENT_BYTES: tl.constexpr,
    FC_LAYERS: tl.constexpr,
    FIXED_SOURCES: tl.constexpr,
    NUM_LOCAL_EXPERTS: tl.constexpr,
    WORLD: tl.constexpr,
    NUM_SMS: tl.constexpr,
):
    """Pull replica gradients from their peer slots and add them to the owner's wgrad.

    The entry rendezvous makes each peer's wgrad writes visible before the first read.
    The exit rendezvous lets a peer reuse its slots once every owner has finished reading.
    """
    FC2_BASE_ROW: tl.constexpr = NUM_LOCAL_EXPERTS * FC_ROWS[0]
    ARENA_ROWS: tl.constexpr = NUM_LOCAL_EXPERTS * (FC_ROWS[0] + FC_ROWS[1])
    block = tl.program_id(0)
    virtual_experts = sources + NUM_LOCAL_EXPERTS * WORLD
    materialized = tl.load(virtual_experts + NUM_LOCAL_EXPERTS)

    # The workspace verifies a uniform address stride between peer arenas. Use peer
    # rank as the outer TMA dimension so the pipelined tile loop can switch sources
    # without constructing another descriptor inside the loop.
    bases = peer_bases.to(tl.pointer_type(tl.int64))
    base = tl.load(bases)
    window = tl.make_tensor_descriptor(
        base.to(tl.pointer_type(arena.dtype.element_ty)),
        [WORLD, ARENA_ROWS, _ROW],
        [(tl.load(bases + 1) - base) // ELEMENT_BYTES, _ROW, 1],
        [1, TILE_ROWS, _ROW],
    )
    # Bridge the entry kernel's system-scope acquire to subsequent TMA reads.
    threads = tl.zeros([tl.extra.cuda.num_threads()], tl.int32)
    tl.inline_asm_elementwise(
        "fence.proxy.async.global;", "=r,0", [threads], dtype=tl.int32, is_pure=False, pack=1
    )

    for fc in tl.static_range(2):
        if FC_LAYERS[fc]:
            rows = FC_ROWS[fc]
            tiles = rows // TILE_ROWS
            low = block * tiles // NUM_SMS
            high = (block + 1) * tiles // NUM_SMS
            if low < high:
                # Each block owns a contiguous tile range. Rotate its starting expert so
                # concurrently executing blocks can read different peers even for a sparse plan.
                for step in tl.range(0, materialized, num_stages=1):
                    packed = tl.load(
                        virtual_experts + (step + block) % tl.maximum(materialized, 1)
                    )
                    expert = packed // WORLD
                    count = packed % WORLD + 1
                    native = _staging_pointer(arena, native_bases[fc] + expert, ELEMENT_BYTES)
                    expert_sources = sources + expert * WORLD
                    fc_base = (0, FC2_BASE_ROW)[fc]
                    if FIXED_SOURCES and count <= 4:
                        for num in tl.static_range(1, min(WORLD, 4) + 1):
                            if count == num:
                                _reduce_fixed_sources(
                                    window,
                                    native,
                                    expert_sources,
                                    fc_base,
                                    rows,
                                    low,
                                    high,
                                    NUM_LOCAL_EXPERTS,
                                    TILE_ROWS,
                                    num,
                                )
                    else:
                        partial = tl.zeros([1, TILE_ROWS, _ROW], tl.float32)
                        for work in tl.range(
                            (high - low) * count, num_stages=7 if FIXED_SOURCES else _NUM_STAGES
                        ):
                            tile_row = (low + work // count) * TILE_ROWS
                            index = work % count
                            peer, first = _grad_source(
                                expert_sources + index, fc_base, rows, NUM_LOCAL_EXPERTS
                            )
                            replica = window.load([peer, first + tile_row, 0])
                            offset = (tile_row + tl.arange(0, TILE_ROWS)[None, :, None]).to(
                                tl.int64
                            ) * _ROW + tl.arange(0, _ROW)
                            if index == 0:
                                partial = tl.load(native + offset).to(tl.float32) + replica.to(
                                    tl.float32
                                )
                            else:
                                partial = partial + replica.to(tl.float32)
                            if index == count - 1:
                                tl.store(native + offset, partial, eviction_policy="evict_first")
    _exit_cross_rank_barrier(signals, rank, WORLD, NUM_SMS)


def _transport_tile(limit: int, *components: int) -> int:
    """Return the largest transport tile (in the components' unit) dividing every component."""
    tile = functools.reduce(math.gcd, components, limit)
    if tile % _ROW.value:
        raise ValueError(
            f"Virtual-expert transport components must share a {_ROW.value}-aligned tile, "
            f"got {components} yielding {tile}."
        )
    return tile


def _check_table(
    tensor: torch.Tensor, dtype: torch.dtype, shape: tuple[int, ...], what: str
) -> torch.Tensor:
    """Validate a kernel input table (pointer tables are int64 ``[L]``, plans int32 ``[W, L]``)."""
    if tensor.dtype != dtype or tuple(tensor.shape) != shape or not tensor.is_contiguous():
        raise ValueError(
            f"Virtual-expert {what} must be a contiguous {dtype} tensor of shape {shape}."
        )
    return tensor


def _check_pointer_tables(local, *pairs):
    for pair in pairs:
        if pair is None:
            continue
        if len(pair) != 2:
            raise ValueError("Expected one pointer table for each of FC1 and FC2.")
        for table in pair:
            _check_table(table, torch.int64, (local,), "pointer tables")


@functools.lru_cache(maxsize=None)
def _barrier_scratch(device_index: int) -> torch.Tensor:
    """The inert word that retargets peer lanes which already signalled."""
    return torch.zeros(1, dtype=torch.int32, device=torch.device("cuda", device_index))


@functools.lru_cache(maxsize=None)
def _source_scratch(device_index: int, entries: int) -> torch.Tensor:
    """Graph-stable source table shared by launches on the serialized gradient stream."""
    return torch.empty(entries, dtype=torch.int32, device=torch.device("cuda", device_index))


def _launch_transport(
    kernel, workspace, handle, barrier, plan, *inputs, pre_launch=None, **constants
):
    """Launch with CUDA storage for Triton's TMA descriptors.

    Triton's allocator is context-local. Installing it in a copied context preserves
    the caller's allocator on return and on failure, including during graph capture.
    """
    world, local = workspace.world_size, workspace.num_local_experts
    plan = _check_table(plan, torch.int32, (world, local), "plans")

    def launch():
        triton.set_allocator(
            lambda size, alignment, stream: torch.empty(size, dtype=torch.int8, device="cuda")
        )
        if pre_launch is not None:
            pre_launch()
        kernel[(workspace.num_sms,)](
            *inputs,
            int(handle.buffer_ptrs_dev),
            plan,
            (int(handle.signal_pad_ptrs_dev), barrier, _barrier_scratch(plan.device.index)),
            workspace.rank,
            NUM_LOCAL_EXPERTS=local,
            WORLD=world,
            NUM_SMS=workspace.num_sms,
            num_warps=8,
            launch_cooperative_grid=True,
            **constants,
        )

    copy_context().run(launch)


@functools.lru_cache(maxsize=None)
def _push_layout(numels, local, bits, tile_limit):
    """Build the byte layout shared by the owner and every destination.

    Each FC has one contiguous data section across all slots, followed by its scales
    for quantized weights. MXFP8 has one scale byte per 32 weights and NVFP4 per 16.
    The returned end offset is where NVFP4 stores its separate per-slot FP32 maxima.
    """
    data = tuple(n * bits // 8 for n in numels)
    sizes = [data]
    if bits < 16:
        sizes.append(tuple(n // (bits * 4) for n in numels))
    tiles = [_transport_tile(tile_limit, *pair) for pair in sizes]
    sections = []
    offset = 0
    for fc_sizes in zip(*sizes):
        for size, tile in zip(fc_sizes, tiles):
            sections.append((size, offset, tile))
            offset += size * local
    return tuple(sections), sum(size // tile for size, _, tile in sections), offset


def launch_virtual_expert_weight_prefetch(
    workspace,
    *,
    sources: tuple[torch.Tensor, torch.Tensor],
    experts_to_copy: torch.Tensor,
    scale_sources: tuple[torch.Tensor, torch.Tensor] | None = None,
    amax_sources: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> None:
    """Push both FCs, their block scales and optional NVFP4 amax in one rendezvous."""
    arena = workspace.weight_arena
    bits = 4 if amax_sources is not None else 8 if scale_sources is not None else 16
    if arena.dtype != (torch.bfloat16 if bits == 16 else torch.uint8) or (
        bits == 4 and scale_sources is None
    ):
        raise ValueError("Weight arena dtype and quantization metadata disagree.")
    _check_pointer_tables(workspace.num_local_experts, sources, scale_sources, amax_sources)
    tables = (
        sources
        if scale_sources is None
        else tuple(t for fc in zip(sources, scale_sources) for t in fc)
    )
    amax = amax_sources or ()
    tile_limit = (
        _PUSH_TILE_BYTES_RUBIN
        if torch.cuda.get_device_capability(arena.device) >= (10, 7)
        else _PUSH_TILE_BYTES
    )
    sections, tiles, end = _push_layout(
        workspace.member_numels, workspace.num_local_experts, bits, tile_limit
    )
    _launch_transport(
        _virtual_expert_weight_push_kernel,
        workspace,
        workspace.weight_handle,
        workspace.weight_grid_barrier,
        experts_to_copy,
        tables,
        amax,
        SECTIONS=sections,
        TOTAL_TILES=tiles,
        AMAX_OFFSET=end,
    )


def launch_virtual_expert_grad_reduce(
    workspace,
    *,
    native_grads: tuple[torch.Tensor, torch.Tensor],
    experts_to_copy: torch.Tensor,
    fc_layers: tuple[int, ...] = (0, 1),
) -> None:
    """Add replica partials to the native wgrad buffers addressed by the FC pointer tables.

    The bridge selects the FCs that are ready to reduce. It also owns slot reuse.
    Accumulating GEMMs need cleared replica gradients, while overwrite-mode GEMMs
    replace the previous partials on their next backward.
    """
    arena = workspace.grad_arena
    if arena.dtype not in (torch.float32, torch.bfloat16):
        raise ValueError(f"Virtual-expert gradients must be BF16 or FP32, got {arena.dtype}.")
    local, world = workspace.num_local_experts, workspace.world_size
    _check_pointer_tables(local, native_grads)
    fixed_sources = torch.cuda.get_device_capability(arena.device) >= (10, 3)
    tile_bytes = 8192 if fixed_sources else _GRAD_TILE_BYTES
    tile = _transport_tile(tile_bytes // arena.dtype.itemsize, *workspace.member_numels)
    source_scratch = _source_scratch(arena.device.index, (world + 1) * local + 1)
    dummy = _barrier_scratch(experts_to_copy.device.index)

    def entry_rendezvous():
        _ep_entry_rendezvous_and_compact_kernel[(1,)](
            source_scratch,
            experts_to_copy,
            int(workspace.grad_handle.signal_pad_ptrs_dev),
            dummy,
            workspace.rank,
            NUM_LOCAL_EXPERTS=local,
            WORLD=world,
            num_warps=4,
        )

    _launch_transport(
        _virtual_expert_grad_reduce_kernel,
        workspace,
        workspace.grad_handle,
        workspace.grad_grid_barrier,
        experts_to_copy,
        arena,
        native_grads,
        source_scratch,
        pre_launch=entry_rendezvous,
        FC_ROWS=tuple(n // _ROW.value for n in workspace.member_numels),
        TILE_ROWS=tile // _ROW.value,
        ELEMENT_BYTES=arena.dtype.itemsize,
        FC_LAYERS=(0 in fc_layers, 1 in fc_layers),
        FIXED_SOURCES=fixed_sources,
    )
