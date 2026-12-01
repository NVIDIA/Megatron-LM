# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Triton kernels for virtual-expert planning and intra-node virtual-expert transport.

The planner kernel histograms the router's routes, exchanges the histograms between ranks,
computes the deterministic virtual-expert placement and maps every route to its runtime expert,
writing HybridEP's inputs in one cooperative launch. The transport kernels move only weights and
gradients: owners push weights straight into their peers' virtual-expert slots in symmetric memory
and pull the virtual-expert gradients back into native wgrad staging. Within the reserved SM budget
TMA reads feed coalesced peer stores for weight pushes; gradient returns use tensor-descriptor
peer reads under Triton's loop pipeliner. Ordering against the expert GEMMs is stream order plus
the layer's collectives: the planner's exchange precedes every push and the reduction's rendezvous
brackets every gradient exchange. When native gradients accumulate directly into DDP buffers,
virtual-expert gradient slots are cleared before the accumulating grouped GEMM; other layouts
use overwrite semantics for their staging buffers.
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


@functools.lru_cache(maxsize=1)
def _check_triton_version() -> None:
    """MoonEP style load balancing requires Triton's context local allocator introduced in 3.5."""
    if Version(triton.__version__) < Version("3.5.0"):
        raise RuntimeError(f"MoonEP requires Triton >= 3.5.0; found {triton.__version__}.")


# Constants a kernel reads must be ``tl.constexpr`` objects (``.value`` on the host).
# A tiled TMA descriptor caps its innermost box at 256 elements, so a flat stream is
# addressed as ``[rows, _ROW]``: uint64 words for the push, gradient elements for reduction.
_ROW = tl.constexpr(256)
# Separate tile sizes for the local-weight reads and peer-gradient reads.
# Weight pushes keep local TMA reads but use ordinary peer stores to avoid a second descriptor.
_GRAD_TILE_BYTES = 32768
_PUSH_TILE_BYTES = 16384
_NUM_STAGES = tl.constexpr(4)
_PUSH_NUM_WARPS = 8
_GRAD_NUM_WARPS = 8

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
    """Advance the poll count and sample elapsed time from the wait's fixed start.

    Expiry can overshoot by one sampling interval of polling.
    A PTX trap is enabled even with TRITON_DEBUG=0 and aborts
    the kernel, including blocks waiting at another grid barrier. CUDA reports an
    asynchronous launch failure to the caller; the process must be restarted.
    Other ranks still in these waits expire independently. This does not time out
    unrelated collectives or a GPU instruction that itself stops making progress.
    """
    polls += 1
    if polls % _BARRIER_CLOCK_INTERVAL == 0:
        now = tl.extra.cuda.globaltimer()
        if (now - start).to(tl.uint64) >= _BARRIER_TIMEOUT_NS:
            # tl.device_assert is disabled in release builds. A stalled collective must abort.
            tl.inline_asm_elementwise(
                f"trap; // {LABEL}\n", "=l,0", [now], dtype=tl.int64, is_pure=False, pack=1
            )
    return polls


@triton.jit
def _grid_sync(grid_barrier, TAG: tl.constexpr, NUM_SMS: tl.constexpr):
    """Self-resetting cooperative-grid barrier."""
    tl.debug_barrier()
    increment = tl.where(tl.program_id(0) == 0, TAG - (NUM_SMS - 1), 1)
    previous = tl.atomic_add(grid_barrier, increment, sem="release", scope="gpu")
    complete = False
    start = tl.extra.cuda.globaltimer()
    polls = 0
    while not complete:
        current = tl.atomic_add(grid_barrier, 0, sem="acquire", scope="gpu")
        complete = ((current ^ previous) & TAG) != 0
        polls = _check_barrier_timeout(start, polls, "virtual-expert grid barrier stalled")
    tl.debug_barrier()


@triton.jit
def _argmax_lowest(values, ids, valid, SENTINEL: tl.constexpr):
    """``(max, id)`` over the valid entries; ties take the lowest id (``SENTINEL`` if none)."""
    best = tl.max(tl.where(valid, values, -2147483648), axis=0)
    return best, tl.min(tl.where(valid & (values == best), ids, SENTINEL), axis=0)


@triton.jit
def _argmax_highest(values, ids, valid):
    """``(max, id)`` over the valid entries; ties take the highest id (``-1`` if none)."""
    best = tl.max(tl.where(valid, values, -1), axis=0)
    return best, tl.max(tl.where(valid & (values == best), ids, -1), axis=0)


@triton.jit
def _prefix_maximum(a, b):
    return tl.maximum(a, b)


# Route-count and slot asserts require TRITON_DEBUG=1; barrier timeouts are always enabled.
@triton.jit(do_not_specialize=["source_rank"])
def _plan_virtual_expert_routes_kernel(
    top_indices,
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
    """Compute the distributed histogram and replica placement.

    Up to 32 programs exchange histograms and place experts, striding over EP ranks when the
    group is larger than the grid. Dispatch orders successive plans across ranks, so a new
    histogram cannot overwrite rows still consumed by the prior plan. Contiguous route tiles avoid
    padding top-k to a power of two. Alignment 1 retains the original quotas. Aligned placement balances rounded
    expert blocks, assigning remainder blocks to lower ranks. Tie breaks, router scores, and
    per-expert real-route order are unchanged.
    """

    PLACEMENT_PROGRAMS: tl.constexpr = min(EP_SIZE, _PLANNER_PROGRAMS)
    RANKS_PER_PROGRAM: tl.constexpr = tl.cdiv(EP_SIZE, _PLANNER_PROGRAMS)
    ROUTE_TILE: tl.constexpr = _ROUTE_TILE
    NUM_EXPERTS_PER_GPU: tl.constexpr = NUM_EXPERTS // EP_SIZE
    BLOCK_EP_SIZE: tl.constexpr = 1 << (EP_SIZE - 1).bit_length()
    BLOCK_NUM_EXPERTS_PER_GPU: tl.constexpr = 1 << (NUM_EXPERTS_PER_GPU - 1).bit_length()
    BLOCK_NUM_EXPERTS: tl.constexpr = 1 << (NUM_EXPERTS - 1).bit_length()
    # Keep cooperative barrier words on separate cache lines, apart from their data.
    placement_sync = scratch
    grid_sync = scratch + _FLAG_STRIDE
    balance = scratch + 2 * _FLAG_STRIDE
    allocation = balance + EP_SIZE
    boundaries = allocation + NUM_EXPERTS * EP_SIZE
    slots = boundaries + NUM_EXPERTS * BLOCK_EP_SIZE
    histogram_rows = slots + NUM_EXPERTS * EP_SIZE
    running_counts = histogram_rows + _PLANNER_PROGRAMS * NUM_EXPERTS
    totals = running_counts + _PLANNER_PROGRAMS * NUM_EXPERTS
    program = tl.program_id(0)
    NUM_ROUTES: tl.constexpr = NUM_TOKENS * ROUTER_TOPK
    experts = tl.arange(0, BLOCK_NUM_EXPERTS)
    valid_experts = experts < NUM_EXPERTS
    ranks = tl.arange(0, BLOCK_EP_SIZE)
    valid_ranks = ranks < EP_SIZE
    TOKENS_PER_PROGRAM: tl.constexpr = tl.cdiv(NUM_TOKENS, _PLANNER_PROGRAMS)
    program_start = program * TOKENS_PER_PROGRAM * ROUTER_TOPK
    program_end = tl.minimum((program + 1) * TOKENS_PER_PROGRAM, NUM_TOKENS) * ROUTER_TOPK
    # Contiguous route tiles preserve token-major order without padding top-k slots.
    flat = tl.arange(0, ROUTE_TILE)

    # Phase 1: this program's histogram row.
    row = tl.zeros((BLOCK_NUM_EXPERTS,), dtype=tl.int32)
    for route_start in tl.range(program_start, program_end, ROUTE_TILE, loop_unroll_factor=1):
        offsets = route_start + flat
        valid = offsets < program_end
        ids = tl.load(top_indices + offsets, mask=valid, other=0)
        row += tl.histogram(ids.to(tl.int32), BLOCK_NUM_EXPERTS, mask=valid)
    tl.store(histogram_rows + program * NUM_EXPERTS + experts, row, mask=valid_experts)
    tl.atomic_add(totals + experts, row, mask=valid_experts)
    _grid_sync(grid_sync, _GRID_SYNC_TAG, _PLANNER_PROGRAMS)

    # Phase 2: each block handles ranks program, program + grid size, ... .
    if program < PLACEMENT_PROGRAMS:
        owned_ranks = program + tl.arange(0, RANKS_PER_PROGRAM) * _PLANNER_PROGRAMS
        valid_owned_ranks = owned_ranks < EP_SIZE
        histogram = tl.load(totals + experts, mask=valid_experts, other=0)
        # Use the original local address rather than the symmetric-memory alias so the
        # release/acquire ordering also covers same-GPU loads of our own histogram.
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
        # Exchange both peers together: no rank can block waiting for an unscheduled peer.
        # Completed/inactive lanes can retarget this block's scratch word until remapping.
        _rendezvous(
            signal_bases,
            source_rank,
            owned_ranks,
            valid_owned_ranks,
            running_counts + program * NUM_EXPERTS,
            LABEL="virtual-expert planner: histogram exchange stalled",
        )
        _grid_sync(placement_sync, _GRID_SYNC_TAG, PLACEMENT_PROGRAMS)
        if program == 0:
            tl.store(
                totals + experts, tl.zeros((BLOCK_NUM_EXPERTS,), dtype=tl.int32), mask=valid_experts
            )

        # Keep every owned rank's expert totals across the balance barrier, avoiding a
        # second read of the gathered histogram when a block handles two ranks.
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

        source_total = tl.sum(
            tl.load(
                counts_sym_mem + owned_ranks[:, None] * NUM_EXPERTS + experts[None, :],
                mask=valid_owned_ranks[:, None] & valid_experts[None, :],
                other=0,
            ),
            axis=1,
        )
        tl.device_assert(
            (source_total == NUM_ROUTES) | ~valid_owned_ranks,
            "virtual-expert planner: a rank's route count differs from tokens * topk",
        )
        tl.store(
            balance + owned_ranks,
            tl.sum(
                tl.reshape(owned_totals, (RANKS_PER_PROGRAM, BLOCK_NUM_EXPERTS_PER_GPU)), axis=1
            ),
            mask=valid_owned_ranks,
        )
        _grid_sync(placement_sync, _GRID_SYNC_TAG, PLACEMENT_PROGRAMS)

        local_experts = tl.arange(0, BLOCK_NUM_EXPERTS_PER_GPU)
        valid_local_experts = local_experts < NUM_EXPERTS_PER_GPU
        for owned in tl.static_range(RANKS_PER_PROGRAM):
            placing_rank = program + owned * _PLANNER_PROGRAMS
            if placing_rank < EP_SIZE:
                native_experts = placing_rank * NUM_EXPERTS_PER_GPU + local_experts
                indices = owned * BLOCK_NUM_EXPERTS_PER_GPU + local_experts
                native_totals = tl.gather(owned_totals, indices, axis=0)
                routes_before_source = tl.gather(owned_prefix, indices, axis=0)
                # Pair the most overloaded rank with the emptiest one and move the receiver's
                # whole deficit from that sender. This can exceed the sender's excess, but each
                # receiver gets exactly one sender's experts and therefore fits its available
                # virtual-expert slots. Moving only min(excess, deficit) could draw from several
                # senders and overflow those slots.
                loads = tl.load(balance + ranks, mask=valid_ranks, other=0)
                if ALIGNMENT == 1:
                    targets = NUM_ROUTES
                else:
                    total_blocks = tl.sum(loads, 0)
                    targets = total_blocks // EP_SIZE + (ranks < total_blocks % EP_SIZE)
                balances = tl.where(valid_ranks, loads - targets, 0)
                # quotas[d] counts placement units sent to d: rows at A=1, blocks otherwise.
                quotas = tl.zeros((BLOCK_EP_SIZE,), dtype=tl.int32)
                quota_step = 0
                while (quota_step < EP_SIZE) & (tl.max(balances, 0) > 0):
                    quota_step += 1
                    _, overloaded = _argmax_lowest(balances, ranks, valid_ranks, BLOCK_EP_SIZE)
                    moved, receiver = _argmax_lowest(-balances, ranks, valid_ranks, BLOCK_EP_SIZE)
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
                    max_quota, destination = _argmax_lowest(
                        quotas, ranks, valid_ranks, BLOCK_EP_SIZE
                    )
                    max_remaining, local_expert = _argmax_lowest(
                        remaining, local_experts, valid_local_experts, BLOCK_NUM_EXPERTS_PER_GPU
                    )
                    moved = tl.minimum(max_quota, max_remaining).to(tl.int32)
                    transfer = tl.where(
                        ranks[None, :] == destination,
                        moved,
                        tl.where(ranks[None, :] == placing_rank, -moved, 0),
                    )
                    allocations += tl.where(local_experts[:, None] == local_expert, transfer, 0)
                    remaining = tl.where(
                        local_experts == local_expert, remaining - moved, remaining
                    )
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

        _grid_sync(placement_sync, _GRID_SYNC_TAG, PLACEMENT_PROGRAMS)

        for owned in tl.static_range(RANKS_PER_PROGRAM):
            placing_rank = program + owned * _PLANNER_PROGRAMS
            if placing_rank < EP_SIZE:
                owner = experts // NUM_EXPERTS_PER_GPU
                valid_remote = (experts < NUM_EXPERTS) & (owner != placing_rank)
                counts = tl.load(
                    allocation + experts * EP_SIZE + placing_rank, mask=valid_remote, other=-1
                )
                for slot in tl.range(0, NUM_EXPERTS_PER_GPU, 1, loop_unroll_factor=1):
                    maximum, expert = _argmax_highest(counts, experts, valid_remote)
                    selected = tl.where(maximum > 0, expert, -1).to(tl.int32)
                    tl.store(experts_to_copy + placing_rank * NUM_EXPERTS_PER_GPU + slot, selected)
                    tl.store(slots + selected * EP_SIZE + placing_rank, slot, mask=selected >= 0)
                    counts = tl.where(experts == expert, -1, counts)

                tl.device_assert(
                    tl.max(tl.where(valid_remote, counts, -1), axis=0) <= 0,
                    "virtual-expert placement needs more virtual-expert slots than experts",
                )


@triton.jit
def _remap_virtual_expert_routes_kernel(
    top_indices,
    virtual_experts,
    boundaries,
    NUM_TOKENS: tl.constexpr,
    ROUTER_TOPK: tl.constexpr,
    EP_SIZE: tl.constexpr,
    NUM_EXPERTS: tl.constexpr,
):
    """Remap routes after placement, independently of weight transport."""
    ROUTE_TILE: tl.constexpr = _ROUTE_TILE
    GATHER_RUNNING: tl.constexpr = NUM_EXPERTS <= 512
    NUM_EXPERTS_PER_GPU: tl.constexpr = NUM_EXPERTS // EP_SIZE
    BLOCK_EP_SIZE: tl.constexpr = 1 << (EP_SIZE - 1).bit_length()
    BLOCK_NUM_EXPERTS: tl.constexpr = 1 << (NUM_EXPERTS - 1).bit_length()
    HISTOGRAM_TILE: tl.constexpr = min(16, 8192 // BLOCK_NUM_EXPERTS)
    slots = boundaries + NUM_EXPERTS * BLOCK_EP_SIZE
    histogram_rows = slots + NUM_EXPERTS * EP_SIZE
    running_counts = histogram_rows + _PLANNER_PROGRAMS * NUM_EXPERTS
    program = tl.program_id(0)
    TOKENS_PER_PROGRAM: tl.constexpr = tl.cdiv(NUM_TOKENS, _PLANNER_PROGRAMS)
    program_start = program * TOKENS_PER_PROGRAM * ROUTER_TOPK
    program_end = tl.minimum((program + 1) * TOKENS_PER_PROGRAM, NUM_TOKENS) * ROUTER_TOPK
    experts = tl.arange(0, BLOCK_NUM_EXPERTS)
    valid_experts = experts < NUM_EXPERTS
    flat = tl.arange(0, ROUTE_TILE)
    # Phase 3: map this program's routes. Routes of the same expert issued by earlier programs
    # come first in the ordinal space.
    running = tl.zeros((BLOCK_NUM_EXPERTS,), dtype=tl.int32)
    rows_tile = tl.arange(0, HISTOGRAM_TILE)
    for row_start in tl.range(0, program, HISTOGRAM_TILE):
        rows = row_start + rows_tile
        running += tl.sum(
            tl.load(
                histogram_rows + rows[:, None] * NUM_EXPERTS + experts[None, :],
                mask=(rows[:, None] < program) & valid_experts[None, :],
                other=0,
            ),
            axis=0,
        )
    for route_start in tl.range(program_start, program_end, ROUTE_TILE, loop_unroll_factor=1):
        # Small histograms stay in registers; larger layouts retain the memory fallback.
        if not GATHER_RUNNING:
            tl.store(running_counts + program * NUM_EXPERTS + experts, running, mask=valid_experts)
            tl.debug_barrier()
        route_offsets = route_start + flat
        valid = route_offsets < program_end
        ids = tl.load(top_indices + route_offsets, mask=valid, other=0).to(tl.int32)
        packed = tl.sort(tl.where(valid, ids, NUM_EXPERTS) * ROUTE_TILE + flat, descending=False)
        sorted_ids = packed // ROUTE_TILE
        previous_ids = tl.gather(sorted_ids, tl.maximum(flat - 1, 0), axis=0)
        first = (flat == 0) | (sorted_ids != previous_ids)
        starts = tl.associative_scan(tl.where(first, flat, 0), 0, _prefix_maximum)
        earlier = flat - starts
        valid = sorted_ids < NUM_EXPERTS
        ids = tl.where(valid, sorted_ids, 0)
        original = packed % ROUTE_TILE
        route_offsets = route_start + original
        if GATHER_RUNNING:
            ordinal = tl.gather(running, ids, axis=0)
        else:
            ordinal = tl.load(running_counts + program * NUM_EXPERTS + ids, mask=valid, other=0)
        ordinal += earlier
        # Find the first cumulative allocation above this route's ordinal.
        # The final boundary exceeds every valid local ordinal, so skip it.
        destination = tl.zeros((ROUTE_TILE,), dtype=tl.int32)
        for bit in tl.static_range((EP_SIZE - 1).bit_length() - 1, -1, -1):
            probe = destination + (1 << bit)
            end = tl.load(
                boundaries + ids * BLOCK_EP_SIZE + probe - 1,
                mask=valid & (probe < EP_SIZE),
                other=2147483647,
            )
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
    """Planner scratch for one expert layout and EP group; every plan overwrites it.
    ``gathered_counts`` is this rank's ``[ep_size, num_experts]`` NCCL symmetric-memory window:
    the kernel publishes the local histogram into every peer's window and reads the peers' rows
    from its own, so planning needs no collective. ``scratch`` is the int32 field arena of
    :func:`_scratch_layout`; :meth:`field` views one field for inspection."""

    def __init__(self, *, num_experts: int, device: torch.device, group: dist.ProcessGroup) -> None:
        _check_triton_version()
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
        self.scratch = torch.zeros(
            _scratch_layout(num_experts, ep_size)[1], dtype=torch.int32, device=device
        )
        self.boundaries = self.field("destination_boundaries")

    def field(self, name: str) -> torch.Tensor:
        """View one field of the scratch arena."""
        ep_size, num_experts = self.gathered_counts.shape
        offset, shape = _scratch_layout(num_experts, ep_size)[0][name]
        return self.scratch[offset : offset + math.prod(shape)].view(shape)

    def destroy(self) -> None:
        """Drop the symmetric window while its process group is still alive."""
        if self.histogram_handle is not None:
            torch.cuda.synchronize(self.gathered_counts.device)
        self.histogram_handle = self.gathered_counts = None


def launch_virtual_expert_planner(
    top_indices: torch.Tensor, workspace, alignment: int = 1, placement_done=None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Plan one layer and publish its copy table before remapping its tokens.

    ``top_indices`` are the router's ``[num_tokens, topk]`` expert ids, ``workspace`` the planner
    scratch (``VirtualExpertPlannerWorkspace``) whose ``gathered_counts`` is this rank's symmetric
    buffer of every rank's histogram. Returns the int16 ``[num_tokens, topk]`` runtime ids and
    the int32 ``[ep_size, num_local_experts]`` slot table.
    """
    num_tokens, router_topk = top_indices.shape
    ep_size, num_experts = workspace.gathered_counts.shape
    empty = functools.partial(torch.empty, device=top_indices.device)
    virtual_experts = empty((num_tokens, router_topk), dtype=torch.int16)
    experts_to_copy = empty((ep_size, num_experts // ep_size), dtype=torch.int32)
    # Keep Triton's compiled launchers per workspace, including precision and input-pointer
    # alignment. Re-entering the JIT dispatcher for every layer adds measurable eager overhead.
    # Contiguous slices can still have unaligned base pointers, so shape/dtype alone is unsafe.
    kernel_key = (
        num_tokens,
        router_topk,
        alignment,
        top_indices.dtype,
        top_indices.data_ptr() % 16,
    )
    placement_args = (
        top_indices,
        experts_to_copy,
        workspace.scratch,
        workspace.gathered_counts,
        workspace.rank,
        int(workspace.histogram_handle.buffer_ptrs_dev),
        int(workspace.histogram_handle.signal_pad_ptrs_dev),
    )
    remap_args = (top_indices, virtual_experts, workspace.boundaries)
    grid = (PLANNER_PROGRAMS, 1, 1)
    kernels = workspace.planner_kernels.get(kernel_key)
    if kernels is None:
        shape = dict(
            NUM_TOKENS=num_tokens, ROUTER_TOPK=router_topk, EP_SIZE=ep_size, NUM_EXPERTS=num_experts
        )
        placement = _plan_virtual_expert_routes_kernel[grid](
            *placement_args, **shape, ALIGNMENT=alignment, launch_cooperative_grid=True, num_warps=4
        )
    else:
        kernels[0][grid](*placement_args)
    if placement_done is not None:
        placement_done.record()
    if kernels is None:
        remap = _remap_virtual_expert_routes_kernel[grid](*remap_args, **shape, num_warps=4)
        workspace.planner_kernels[kernel_key] = placement, remap
    else:
        kernels[1][grid](*remap_args)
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
    """Flip one self-resetting signal per rank pair until every peer has flipped.

    Every pair owns an independent word, so the system-scope atomics issue in
    parallel instead of serializing one NVLink round trip per peer. Lanes that
    have already flipped retarget a scratch word, because ``tl.atomic_cas`` takes
    no mask and re-flipping a live signal would forge a second arrival.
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
    """Raise this rank's word in every peer's pad, then consume the word each peer raised in
    ours: a self-resetting release/acquire handshake over one int32 word per ordered rank pair.
    ``peers`` holds the peer ranks, ``valid`` the live lanes."""
    # A release covers only the stores its thread has observed; the block barrier lets one
    # thread's release cover every warp's preceding stores.
    tl.debug_barrier()
    signals = signal_bases.to(tl.pointer_type(tl.int64))
    _handshake(
        tl.load(signals + peers, mask=valid, other=0) + rank * _SIGNAL_STRIDE,
        valid,
        dummy,
        COMPARE=0,
        VALUE=1,
        SEM="release",
        LABEL=LABEL,
    )
    _handshake(
        tl.load(signals + rank) + peers * _SIGNAL_STRIDE,
        valid,
        dummy,
        COMPARE=1,
        VALUE=0,
        SEM="acquire",
        LABEL=LABEL,
    )


@triton.jit
def _cross_rank_barrier(
    signal_bases, grid_barrier, dummy_signal, rank, WORLD: tl.constexpr, NUM_SMS: tl.constexpr
):
    """Publish ordinary stores and acquire peer writes before subsequent TMA reads."""
    # The grid release/acquire publishes all blocks'
    # writes to block 0, whose system-scope handshake publishes them to the peers.
    _grid_sync(grid_barrier, _GRID_SYNC_TAG, NUM_SMS)
    if tl.program_id(0) == 0:
        peers = tl.arange(0, 1 << (WORLD - 1).bit_length())
        _rendezvous(
            signal_bases,
            rank,
            peers,
            peers < WORLD,
            dummy_signal,
            LABEL="virtual-expert transport rendezvous stalled",
        )
    _grid_sync(grid_barrier, _GRID_SYNC_TAG, NUM_SMS)
    # Bridge the system-scope acquire's generic-proxy visibility to subsequent TMA reads.
    threads = tl.zeros([tl.extra.cuda.num_threads()], tl.int32)
    tl.inline_asm_elementwise(
        "fence.proxy.async.global;",
        "=r,0",
        [threads],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _push_section(
    base,
    arena,
    slot,
    start,
    stop,
    MEMBER_BYTES: tl.constexpr,
    ARENA_BYTES: tl.constexpr,
    TILE_BYTES: tl.constexpr,
):
    """Copy this segment’s tiles of one data or scale section into a peer slot."""
    ROW: tl.constexpr = min(_ROW, TILE_BYTES // 8)
    ROWS: tl.constexpr = MEMBER_BYTES // 8 // ROW
    TILE_ROWS: tl.constexpr = TILE_BYTES // 8 // ROW
    if start < stop:
        source = tl.make_tensor_descriptor(
            base.to(tl.pointer_type(tl.uint64)), [ROWS, ROW], [ROW, 1], [TILE_ROWS, ROW]
        )
        destination_base = tl.multiple_of(arena + ARENA_BYTES + slot * MEMBER_BYTES, 16).to(
            tl.pointer_type(tl.uint64)
        )
        for tile in tl.range(start, stop, num_stages=_NUM_STAGES):
            row = tile * TILE_ROWS
            values = source.load([row, 0])
            offsets = (row + tl.arange(0, TILE_ROWS)[:, None]).to(tl.int64) * ROW + tl.arange(
                0, ROW
            )[None, :]
            tl.store(destination_base + offsets, values)


# ``rank`` must not be specialized: Triton would otherwise compile one kernel per rank value.
@triton.jit(do_not_specialize=["rank"])
def _virtual_expert_weight_push_kernel(
    fc1_bases,
    fc2_bases,
    fc1_scale_bases,
    fc2_scale_bases,
    fc1_amax_bases,
    fc2_amax_bases,
    peer_bases,
    signal_bases,
    plan,
    grid_barrier,
    dummy_signal,
    rank,
    NVFP4: tl.constexpr,
    FC1_BYTES: tl.constexpr,
    FC2_BYTES: tl.constexpr,
    FC1_SCALE_BYTES: tl.constexpr,
    FC2_SCALE_BYTES: tl.constexpr,
    TILE_BYTES: tl.constexpr,
    SCALE_TILE_BYTES: tl.constexpr,
    NUM_LOCAL_EXPERTS: tl.constexpr,
    WORLD: tl.constexpr,
    NUM_SMS: tl.constexpr,
):
    """Push every owner-local expert into its virtual-expert slots and rendezvous.

    ``plan`` holds the destination-major ``[world, num_local_experts]`` table of globally numbered
    experts the planner wants materialized, so the entries this rank owns are a sparse subset of it.
    Compacting them into a dense ordinal keeps the sweep free of idle iterations even when a rank
    owns 8 of 512 slots, and recovering each plan entry with one masked reduction avoids staging the
    compacted table through memory. The arena holds ``fc1 data, fc1 scales, fc2 data, fc2 scales``,
    each section ``NUM_LOCAL_EXPERTS`` members long; the two scale sections are empty for BF16
    weights.
    """
    FC1_SCALE_ARENA: tl.constexpr = NUM_LOCAL_EXPERTS * FC1_BYTES
    FC2_ARENA: tl.constexpr = FC1_SCALE_ARENA + NUM_LOCAL_EXPERTS * FC1_SCALE_BYTES
    FC2_SCALE_ARENA: tl.constexpr = FC2_ARENA + NUM_LOCAL_EXPERTS * FC2_BYTES
    entry = tl.arange(0, 1 << (WORLD * NUM_LOCAL_EXPERTS - 1).bit_length())
    planned = entry < WORLD * NUM_LOCAL_EXPERTS
    owner_expert = tl.load(plan + entry, mask=planned, other=-1) - rank * NUM_LOCAL_EXPERTS
    mine = planned & (owner_expert >= 0) & (owner_expert < NUM_LOCAL_EXPERTS)
    ordinal = tl.cumsum(mine.to(tl.int32), 0) - 1
    active = tl.sum(mine.to(tl.int32), 0)
    block = tl.program_id(0)

    # Partition a slot as one tile range. A CTA usually streams only one section.
    bases = (fc1_bases, fc2_bases, fc1_scale_bases, fc2_scale_bases)
    # (member bytes, arena byte offset, tile bytes); keep geometry compile-time.
    components: tl.constexpr = (
        (FC1_BYTES, 0, TILE_BYTES),
        (FC2_BYTES, FC2_ARENA, TILE_BYTES),
        (FC1_SCALE_BYTES, FC1_SCALE_ARENA, SCALE_TILE_BYTES),
        (FC2_SCALE_BYTES, FC2_SCALE_ARENA, SCALE_TILE_BYTES),
    )
    segments = tl.maximum(NUM_SMS // tl.maximum(active, 1), 1)
    for unit in tl.range(block, active * segments, NUM_SMS, num_stages=1):
        virtual_expert = unit % active
        segment = unit // active
        chosen = tl.sum(tl.where(mine & (ordinal == virtual_expert), entry, 0), 0)
        destination = chosen // NUM_LOCAL_EXPERTS
        slot = (chosen % NUM_LOCAL_EXPERTS).to(tl.int64)
        expert = tl.load(plan + chosen) - rank * NUM_LOCAL_EXPERTS
        arena = tl.load(peer_bases.to(tl.pointer_type(tl.int64)) + destination)
        total: tl.constexpr = (FC1_BYTES + FC2_BYTES) // TILE_BYTES + (
            FC1_SCALE_BYTES + FC2_SCALE_BYTES
        ) // max(SCALE_TILE_BYTES, 1)
        first = segment * total // segments
        last = (segment + 1) * total // segments
        offset = 0
        for c in tl.static_range(len(components)):
            if components[c][0] > 0:
                tiles = components[c][0] // components[c][2]
                lo = tl.maximum(first - offset, 0)
                hi = tl.minimum(last - offset, tiles)
                offset += tiles
                _push_section(
                    tl.load(bases[c] + expert),
                    arena,
                    slot,
                    lo,
                    hi,
                    components[c][0],
                    components[c][1],
                    components[c][2],
                )
        if NVFP4 and segment == 0:
            # One scalar per FC shares the destination lookup and completion barrier.
            maxima = (arena + FC2_SCALE_ARENA + NUM_LOCAL_EXPERTS * FC2_SCALE_BYTES).to(
                tl.pointer_type(tl.float32)
            )
            for fc in tl.static_range(2):
                ptr = tl.load((fc1_amax_bases, fc2_amax_bases)[fc] + expert)
                tl.store(
                    maxima + fc * NUM_LOCAL_EXPERTS + slot,
                    tl.load(ptr.to(tl.pointer_type(tl.float32))),
                )
    _cross_rank_barrier(signal_bases, grid_barrier, dummy_signal, rank, WORLD, NUM_SMS)


@triton.jit
def _staging_pointer(arena, address, ELEMENT_BYTES: tl.constexpr):
    """Return one native wgrad base as a pointer whose alignment Triton knows.

    Reached as an offset from the arena pointer rather than by casting the address itself: a pointer
    cast from an integer carries no alignment, and Triton will not prefetch a load through one. The
    staging read then stops overlapping the peer transport and costs a third of the bandwidth.
    Staging is 16-byte aligned, which is what the transport has always assumed of it.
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
        tl.store(native + offset, value)


@triton.jit(do_not_specialize=["rank"])
def _virtual_expert_grad_reduce_kernel(
    arena,
    fc1_bases,
    fc2_bases,
    peer_bases,
    signal_bases,
    plan,
    sources,
    grid_barrier,
    dummy_signal,
    rank,
    FC1_ROWS: tl.constexpr,
    FC2_ROWS: tl.constexpr,
    TILE_ROWS: tl.constexpr,
    ELEMENT_BYTES: tl.constexpr,
    FC_LAYERS: tl.constexpr,
    FIXED_SOURCES: tl.constexpr,
    NUM_LOCAL_EXPERTS: tl.constexpr,
    WORLD: tl.constexpr,
    NUM_SMS: tl.constexpr,
):
    """Reduce every peer's virtual-expert gradients into native wgrad staging.

    The host selects FC1 and FC2 separately so that each reduction can start at its wgrad.

    ``plan`` holds the destination-major ``[world, num_local_experts]`` table of globally numbered
    experts the planner materialized, so the sources of one owner-local expert are the entries
    naming it, one per peer that hosts it. Every block sweeps every materialized expert but only its
    own contiguous slice of the tiles, which splits the payload evenly however sparse the plan is,
    and each block starts at a different expert so the blocks running at any instant are spread over
    the peers instead of queued behind one of them.

    The entry rendezvous proves every peer's wgrad GEMM has finished writing; the exit rendezvous
    proves every owner has read, so a peer may rewrite its slots on the next backward.
    """
    FC2_BASE_ROW: tl.constexpr = NUM_LOCAL_EXPERTS * FC1_ROWS
    ARENA_ROWS: tl.constexpr = NUM_LOCAL_EXPERTS * (FC1_ROWS + FC2_ROWS)
    block = tl.program_id(0)

    entry = tl.arange(0, 1 << (WORLD * NUM_LOCAL_EXPERTS - 1).bit_length())
    planned = entry < WORLD * NUM_LOCAL_EXPERTS
    owner_expert = tl.load(plan + entry, mask=planned, other=-1) - rank * NUM_LOCAL_EXPERTS
    mine = planned & (owner_expert >= 0) & (owner_expert < NUM_LOCAL_EXPERTS)

    # Compact the experts some peer materialized, and each of their sources, into a table the
    # transport reads with scalar loads. Recovering a source inside the transport with a masked
    # reduction instead costs 6% of the wire, because the reduction is block wide and its two
    # barriers land in the middle of the pipelined loop. Compacting the experts as well keeps a
    # sparse plan from starting every block on the same peer. The grid sync inside the rendezvous
    # below publishes the table.
    virtual_experts = sources + NUM_LOCAL_EXPERTS * WORLD
    if block == 0:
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

    # One descriptor whose outermost index selects the peer: the source loop sits inside the
    # pipelined tile loop, where Triton cannot build a descriptor, so one has to reach every peer.
    # The symmetric allocator maps each rank's arena at a fixed virtual stride; the host workspace
    # verifies that once.
    bases = peer_bases.to(tl.pointer_type(tl.int64))
    base = tl.load(bases)
    window = tl.make_tensor_descriptor(
        base.to(tl.pointer_type(arena.dtype.element_ty)),
        [WORLD, ARENA_ROWS, _ROW],
        [(tl.load(bases + 1) - base) // ELEMENT_BYTES, _ROW, 1],
        [1, TILE_ROWS, _ROW],
    )
    _cross_rank_barrier(signal_bases, grid_barrier, dummy_signal, rank, WORLD, NUM_SMS)
    materialized = tl.load(virtual_experts + NUM_LOCAL_EXPERTS)

    for fc in tl.static_range(2):
        if FC_LAYERS[fc]:
            rows = (FC1_ROWS, FC2_ROWS)[fc]
            tiles = rows // TILE_ROWS
            low = block * tiles // NUM_SMS
            high = (block + 1) * tiles // NUM_SMS
            for step in tl.range(0, materialized, num_stages=1):
                packed = tl.load(virtual_experts + (step + block) % tl.maximum(materialized, 1))
                expert = packed // WORLD
                count = packed % WORLD + 1
                native = _staging_pointer(arena, (fc1_bases, fc2_bases)[fc] + expert, ELEMENT_BYTES)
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
                        staged = tl.load(native + offset).to(tl.float32)
                        partial = tl.where(index == 0, staged, partial) + replica.to(tl.float32)
                        tl.store(
                            native + offset,
                            partial.to(arena.dtype.element_ty),
                            mask=index == count - 1,
                        )
    _cross_rank_barrier(signal_bases, grid_barrier, dummy_signal, rank, WORLD, NUM_SMS)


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


@functools.lru_cache(maxsize=None)
def _barrier_scratch(device_index: int) -> torch.Tensor:
    """The inert word that retargets peer lanes which already signalled."""
    return torch.zeros(1, dtype=torch.int32, device=torch.device("cuda", device_index))


@functools.lru_cache(maxsize=None)
def _source_scratch(device_index: int, entries: int) -> torch.Tensor:
    """The table the reduction compacts each expert's sources into; one per device and
    shape so its address is stable under CUDA-graph capture. Launches sharing this storage
    must be serialized, as the bridge does on its shared gradient stream."""
    return torch.empty(entries, dtype=torch.int32, device=torch.device("cuda", device_index))


def _launch_with_descriptor_allocator(kernel, *args, **kwargs):
    """Scope Triton's allocator override to this launch, including exception paths."""

    def launch():
        triton.set_allocator(
            lambda size, alignment, stream: torch.empty(size, dtype=torch.int8, device="cuda")
        )
        return kernel(*args, **kwargs)

    return copy_context().run(launch)


def launch_virtual_expert_weight_prefetch(
    workspace,
    *,
    sources: tuple[torch.Tensor, torch.Tensor],
    experts_to_copy: torch.Tensor,
    scale_sources: tuple[torch.Tensor, torch.Tensor] | None = None,
    amax_sources: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> None:
    """Push both FCs in one rendezvous. Quantized weights carry orientation-specific
    block scales and NVFP4 additionally carries one FP32 amax per expert and FC.
    """
    world_size, num_local_experts = workspace.world_size, workspace.num_local_experts
    member_numels, num_sms = workspace.member_numels, workspace.num_sms
    arena = workspace.weight_arena
    quantized = scale_sources is not None
    if arena.dtype != (torch.uint8 if quantized else torch.bfloat16) or (
        amax_sources is not None and not quantized
    ):
        raise ValueError("Weight arena dtype and quantization metadata disagree.")
    tables = [
        _check_table(table, torch.int64, (num_local_experts,), "pointer tables")
        for table in (*sources, *(scale_sources or sources), *(amax_sources or sources))
    ]
    if amax_sources is not None:
        member_bytes = tuple(n // 2 for n in member_numels)
        scale_bytes = tuple(n // 16 for n in member_numels)
    else:
        member_bytes = tuple(n * arena.element_size() for n in member_numels)
        scale_bytes = tuple(n // 32 for n in member_numels) if quantized else (0, 0)
    _launch_with_descriptor_allocator(
        _virtual_expert_weight_push_kernel[(num_sms,)],
        *tables,
        int(workspace.weight_handle.buffer_ptrs_dev),
        int(workspace.weight_handle.signal_pad_ptrs_dev),
        _check_table(experts_to_copy, torch.int32, (world_size, num_local_experts), "plans"),
        workspace.weight_grid_barrier,
        _barrier_scratch(arena.device.index),
        workspace.rank,
        NVFP4=amax_sources is not None,
        FC1_BYTES=member_bytes[0],
        FC2_BYTES=member_bytes[1],
        FC1_SCALE_BYTES=scale_bytes[0],
        FC2_SCALE_BYTES=scale_bytes[1],
        TILE_BYTES=_transport_tile(_PUSH_TILE_BYTES, *member_bytes),
        SCALE_TILE_BYTES=(_transport_tile(_PUSH_TILE_BYTES, *scale_bytes) if quantized else 0),
        NUM_LOCAL_EXPERTS=num_local_experts,
        WORLD=world_size,
        NUM_SMS=num_sms,
        num_warps=_PUSH_NUM_WARPS,
        launch_cooperative_grid=True,
    )


def launch_virtual_expert_grad_reduce(
    workspace,
    *,
    native_grads: tuple[torch.Tensor, torch.Tensor],
    experts_to_copy: torch.Tensor,
    fc_layers: tuple[int, ...] = (0, 1),
) -> None:
    """Accumulate every peer's virtual-expert gradients into native wgrad staging.

    ``workspace`` is the host's transport workspace: ``grad_arena`` with its symmetric-memory
    ``grad_handle`` and ``grad_grid_barrier``, plus ``rank``, ``world_size``,
    ``num_local_experts``, ``member_numels`` and ``num_sms``. ``native_grads`` are ``int64``
    pointer tables with one FC1 or FC2 staging base per local expert; ``fc_layers`` selects
    which of the two this launch reduces. Used virtual-expert slots are left holding their
    partials; the next wgrad GEMM overwrites them.
    """
    world_size, num_local_experts = workspace.world_size, workspace.num_local_experts
    member_numels, num_sms = workspace.member_numels, workspace.num_sms
    arena = workspace.grad_arena
    if arena.dtype not in (torch.float32, torch.bfloat16):
        raise ValueError(
            f"Virtual-expert gradients must use torch.float32 or torch.bfloat16, got {arena.dtype}."
        )
    device_index = arena.device.index
    fixed_sources = torch.cuda.get_device_capability(arena.device) == (10, 3)
    tile_bytes = 8192 if fixed_sources else _GRAD_TILE_BYTES
    tile = _transport_tile(tile_bytes // arena.dtype.itemsize, *member_numels)
    _launch_with_descriptor_allocator(
        _virtual_expert_grad_reduce_kernel[(num_sms,)],
        arena,
        *(
            _check_table(table, torch.int64, (num_local_experts,), "pointer tables")
            for table in native_grads
        ),
        int(workspace.grad_handle.buffer_ptrs_dev),
        int(workspace.grad_handle.signal_pad_ptrs_dev),
        _check_table(experts_to_copy, torch.int32, (world_size, num_local_experts), "plans"),
        _source_scratch(device_index, (world_size + 1) * num_local_experts + 1),
        workspace.grad_grid_barrier,
        _barrier_scratch(device_index),
        workspace.rank,
        FC1_ROWS=member_numels[0] // _ROW.value,
        FC2_ROWS=member_numels[1] // _ROW.value,
        TILE_ROWS=tile // _ROW.value,
        ELEMENT_BYTES=arena.dtype.itemsize,
        FC_LAYERS=(0 in fc_layers, 1 in fc_layers),
        FIXED_SOURCES=fixed_sources,
        NUM_LOCAL_EXPERTS=num_local_experts,
        WORLD=world_size,
        NUM_SMS=num_sms,
        num_warps=_GRAD_NUM_WARPS,
        launch_cooperative_grid=True,
    )
