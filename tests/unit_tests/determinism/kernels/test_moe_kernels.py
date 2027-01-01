# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Bit-exact replay of the MoE kernels in ``megatron/core/transformer/moe/``.

Operator level: token permute / unpermute (torch and TE-fused, both branches of the
``torch.are_deterministic_algorithms_enabled()`` switch), chunk sorting, top-k routing (torch
and TE-fused), group-limited routing, the load-balancing aux loss (torch and TE-fused), the
router gating GEMM, per-expert token counting, and virtual-expert planning against a CPU oracle
in eager and CUDA graphs. Module level: ``TopKRouter``, ``TEGroupedMLP`` / ``SequentialMLP`` on
deliberately uneven expert loads (including an empty expert), a full ``MoELayer`` through
the all-gather and all-to-all dispatchers (plus the flex/DeepEP dispatcher from
``fused_a2a.py`` when the dependency and the GPUs are available), the megakernel branch of
``MoELayer`` with a stand-in backend that applies the layer's padding mask in MOK's route
compaction (eager and CUDA graphs, no MOK needed), and the inference ``MoELayer`` through
FlashInfer per-token NVFP4 experts on Blackwell.
"""

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F

import megatron.core.extensions.transformer_engine as te_ext
from megatron.core import parallel_state
from megatron.core.activations import squared_relu
from megatron.core.fp8_utils import get_fp8_context
from megatron.core.inference.utils import InferenceMode
from megatron.core.models.gpt.gpt_layer_specs import (
    get_gpt_layer_local_submodules,
    get_gpt_layer_with_transformer_engine_spec,
)
from megatron.core.ops.moe.route_adapter import routing_map_to_indices
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.pipeline_parallel.fine_grained_activation_offload import (
    FineGrainedActivationOffloadingInterface,
    PipelineOffloadManager,
)
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.quantization.quant_config import RecipeConfig
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.moe import batch_invariant, moe_layer, moe_utils
from megatron.core.transformer.moe.experts import (
    SequentialMLP,
    TEGroupedMLP,
    _te_supports_scaled_tanh_srelu,
)
from megatron.core.transformer.moe.megakernel.backend import MegakernelBackend
from megatron.core.transformer.moe.moe_layer import MoELayer
from megatron.core.transformer.moe.ops.virtual_expert_triton import VirtualExpertPlannerWorkspace
from megatron.core.transformer.moe.router import InferenceTopKRouter, TopKRouter
from megatron.core.transformer.moe.router_replay import RouterReplay, RouterReplayAction
from megatron.core.transformer.moe.shared_experts import FusedSharedExpertMLP
from megatron.core.transformer.moe.token_dispatcher import (
    _NCCLEPManager,
    _VirtualExpertHybridEPManager,
)
from megatron.core.transformer.moe.virtual_expert_load_balancer import (
    VirtualExpertLoadBalancer,
    plan_virtual_expert_routes,
)
from megatron.core.transformer.spec_utils import get_submodules
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.utils import is_te_min_version
from tests.unit_tests.determinism.kernels.harness import (
    assert_module_replays_bit_exact,
    assert_replays_bit_exact,
    bytes_equal,
    count_differing_replays,
    deterministic_algorithms,
    run_once,
    seeded,
)
from tests.unit_tests.test_utilities import (
    Utils,
    require_canonical_grouped_glu,
    te_reads_legacy_grouped_env,
)
from tests.unit_tests.transformer.moe.megakernel_test_utils import drop_padding_routes

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

HAVE_TE = moe_utils.HAVE_TE
HAVE_TE_PERMUTE = HAVE_TE and moe_utils.fused_permute is not None
HAVE_TE_ROUTER = HAVE_TE and is_te_min_version("2.7.0")
HAVE_TE_DETERMINISTIC_AUX_LOSS = moe_utils.te_supports_deterministic_moe_aux_loss()
from megatron.core.transformer.moe.fused_a2a import HAVE_DEEP_EP, HAVE_DEEP_EP_V2

NUM_TOKENS, HIDDEN, NUM_EXPERTS, TOPK = 16384, 2048, 64, 8


class _InInferenceMode(torch.nn.Module):
    def __init__(self, module):
        super().__init__()
        self.module = module

    def forward(self, *args, **kwargs):
        with InferenceMode.active():
            return self.module(*args, **kwargs)


# --- virtual-expert planning ----------------------------------------------------------------


@pytest.fixture
def virtual_expert_planner_group(ep_size):
    """Run the planner independently of model parallelism and HybridEP transport."""
    Utils.initialize_distributed()
    world_size = dist.get_world_size()
    if world_size % ep_size:
        pytest.skip(f"EP={ep_size} requires a world size divisible by {ep_size}")
    groups = (
        [
            dist.new_group(list(range(start, start + ep_size)))
            for start in range(0, world_size, ep_size)
        ]
        if ep_size != world_size
        else []
    )
    group = groups[dist.get_rank() // ep_size] if groups else dist.group.WORLD
    try:
        yield group
    finally:
        torch.cuda.synchronize()
        dist.barrier(device_ids=[torch.cuda.current_device()])
        if groups:
            dist.destroy_process_group(group)


def _check_equal(actual, expected, label, errors):
    """Keep comparisons collective-safe while checking every element, including canaries."""
    try:
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    except AssertionError as exc:
        errors.append(f"{label}: {exc}")


def _report(errors, group):
    """Fail on every rank if any rank saw a mismatch."""
    gathered = [None for _ in range(dist.get_world_size(group))]
    dist.all_gather_object(gathered, errors, group=group)
    combined = [error for rank_errors in gathered for error in rank_errors]
    assert not combined, "\n".join(combined)


def _reference_plan(routes, num_experts, alignment=1):
    """CPU greedy placement and stable route assignment, using only semantic input routes."""
    ep_size, num_tokens, topk = routes.shape
    local_experts = num_experts // ep_size
    counts = torch.stack([torch.bincount(row.flatten(), minlength=num_experts) for row in routes])
    totals = counts.sum(0).tolist()
    blocks = [(count + alignment - 1) // alignment for count in totals]
    total_blocks = sum(blocks)
    targets = [total_blocks // ep_size + (rank < total_blocks % ep_size) for rank in range(ep_size)]
    loads = [
        sum(blocks[r * local_experts : (r + 1) * local_experts]) - targets[r]
        for r in range(ep_size)
    ]
    quotas = [[0] * ep_size for _ in range(ep_size)]
    while max(loads) > 0:
        sender = max(range(ep_size), key=lambda r: (loads[r], -r))
        receiver = min(range(ep_size), key=lambda r: (loads[r], r))
        # A receiver takes its entire deficit from one sender, even beyond that sender's
        # excess. This bounds the number of virtual slots by the sender's native experts.
        moved = -loads[receiver]
        quotas[sender][receiver] += moved
        loads[sender] -= moved
        loads[receiver] = 0
    allocation = [[0] * ep_size for _ in range(num_experts)]
    for expert, count in enumerate(blocks):
        allocation[expert][expert // local_experts] = count
    for sender, pending in enumerate(quotas):
        experts = range(sender * local_experts, (sender + 1) * local_experts)
        while any(pending):
            destination = max(range(ep_size), key=lambda r: (pending[r], -r))
            expert = max(experts, key=lambda e: (allocation[e][sender], -e))
            moved = min(pending[destination], allocation[expert][sender])
            assert moved > 0
            allocation[expert][sender] -= moved
            allocation[expert][destination] += moved
            pending[destination] -= moved
    allocation = [[count * alignment for count in row] for row in allocation]
    copies = []
    for destination in range(ep_size):
        remote = sorted(
            (
                e
                for e in range(num_experts)
                if e // local_experts != destination and allocation[e][destination]
            ),
            key=lambda e: (allocation[e][destination], e),
            reverse=True,
        )
        assert len(remote) <= local_experts
        copies.append(remote + [-1] * (local_experts - len(remote)))
    # Stable global order is source rank, token, top-k lane. Partition each expert's
    # positions directly by the CPU allocation, without reading kernel boundaries or slots.
    order = routes.flatten().argsort(stable=True)
    mapped = torch.empty(routes.numel(), dtype=torch.int16)
    cursor = 0
    for expert, destinations in enumerate(allocation):
        remaining = totals[expert]
        for destination, count in enumerate(destinations):
            count = min(count, remaining)
            remaining -= count
            if count:
                local = (
                    expert % local_experts
                    if destination == expert // local_experts
                    else (local_experts + copies[destination].index(expert))
                )
                mapped[order[cursor : cursor + count]] = destination * (2 * local_experts) + local
                cursor += count
    assert cursor == routes.numel()
    return (
        counts.int(),
        torch.tensor(allocation, dtype=torch.int32),
        torch.tensor(copies, dtype=torch.int32),
        mapped.view_as(routes),
    )


def _routes_for_skew(ep_size, num_experts, num_tokens, topk, skew):
    """Generate distinct top-k choices with exact balance, ties or controlled load skew."""
    if skew == "boundary":
        assert topk == 1
        counts = (31, 32, 33, 127, 128, 129, 255, 256, 257)
        flat = torch.cat([torch.full((count,), i % num_experts) for i, count in enumerate(counts)])
        size = ep_size * num_tokens
        return flat.repeat((size + flat.numel() - 1) // flat.numel())[:size].reshape(
            ep_size, num_tokens, 1
        )
    if skew == "ties":
        return torch.arange(9).repeat_interleave(4).reshape(4, 9, 1)
    rows = torch.arange(num_tokens)[:, None] + torch.arange(topk)
    local_experts = num_experts // ep_size
    if skew == "rank_ties":
        return (rows % (num_experts // 2)).repeat(ep_size, 1, 1)
    if skew in ("balanced", "local", "remote"):
        return torch.stack(
            [
                (
                    (rows + rank * local_experts) % num_experts
                    if skew == "balanced"
                    else rows % local_experts
                    + ((rank + (skew == "remote")) % ep_size) * local_experts
                )
                for rank in range(ep_size)
            ]
        )
    if skew == "hot_expert" and topk == 1:
        return torch.zeros((ep_size, num_tokens, topk), dtype=torch.int64)
    weights = torch.ones(num_experts)
    if skew == "hot_expert":
        weights[0] = 20
    elif skew == "hot_rank":
        weights[:local_experts] = 12
    elif skew == "concentrated":
        weights[topk:] = 0
    else:
        assert skew == "random"
    return torch.multinomial(
        weights.expand(ep_size * num_tokens, -1),
        topk,
        replacement=False,
        generator=torch.Generator().manual_seed(1234),
    ).reshape(ep_size, num_tokens, topk)


@pytest.mark.internal
@pytest.mark.single_rank
def test_virtual_expert_planner_reference_tie_breaks():
    """Hand-computed over-migration exercises rank/expert ties and reversed slot ties."""
    # Two equally overloaded senders and two equally empty receivers pair in rank order.
    _, _, copies, mapped = _reference_plan(_routes_for_skew(4, 8, 4, 1, "rank_ties"), 8)
    assert copies.tolist() == [[-1, -1], [-1, -1], [0, -1], [2, -1]]
    assert mapped.flatten().tolist() == [10, 1, 14, 5] * 4
    routes = _routes_for_skew(4, 12, 9, 1, "ties")
    _, allocation, copies, mapped = _reference_plan(routes, 12)
    assert allocation.tolist() == [
        [0, 0, 0, 4],
        [0, 0, 0, 4],
        [3, 0, 0, 1],
        [4, 0, 0, 0],
        [2, 2, 0, 0],
        [0, 4, 0, 0],
        [0, 3, 1, 0],
        [0, 0, 4, 0],
        [0, 0, 4, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
    ]
    assert copies.tolist() == [[3, 4, -1], [6, -1, -1], [-1, -1, -1], [1, 0, 2]]
    expected = [22] * 4 + [21] * 4 + [2] * 3 + [23] + [3] * 4 + [4] * 2 + [7] * 2
    expected += [8] * 4 + [9] * 3 + [12] + [13] * 4 + [14] * 4
    assert mapped.flatten().tolist() == expected


def _check_planner_reference(group, num_experts, num_tokens, topk, skews, alignments=(1,)):
    ep_size = dist.get_world_size(group)
    rank = dist.get_rank(group)
    device = torch.device("cuda", torch.cuda.current_device())
    local_experts = num_experts // ep_size
    workspace = VirtualExpertPlannerWorkspace(num_experts=num_experts, device=device, group=group)
    errors = []
    try:
        cases = [(skew, alignment) for alignment in alignments for skew in skews.split()]
        for iteration, (skew, alignment) in enumerate(cases):
            routes = _routes_for_skew(ep_size, num_experts, num_tokens, topk, skew)
            counts, allocation, copies, mapped = _reference_plan(routes, num_experts, alignment)
            dtype = torch.int32 if iteration % 2 else torch.int64
            own = routes[rank].to(device=device, dtype=dtype)
            if iteration % 3 and num_tokens > 1:
                # A nonzero offset and poisoned gaps catch a wrapper that forgets contiguous().
                storage = torch.full(
                    (num_tokens, 2 * topk + 1), num_experts + 7, device=device, dtype=dtype
                )
                storage[:, 1::2] = own
                own = storage[:, 1::2]
                assert not own.is_contiguous()
            elif num_tokens:
                # A contiguous view need not have a 16-byte-aligned base. Launcher reuse must
                # not borrow the compiler's stronger pointer alignment from another input.
                storage = torch.empty(own.numel() + 1, device=device, dtype=dtype)
                storage[1:].copy_(own.flatten())
                own = storage[1:].view_as(own)
                assert own.is_contiguous() and own.data_ptr() % 16 != 0
            plan = plan_virtual_expert_routes(own, workspace, alignment)
            actual = plan.virtual_experts.cpu()
            actual_copies = plan.experts_to_copy.cpu()
            for label, value, expected in (
                ("histogram", workspace.gathered_counts.cpu(), counts),
                ("allocation", workspace.field("allocation").cpu(), allocation),
                ("copies", actual_copies, copies),
                ("routes", actual, mapped[rank]),
            ):
                _check_equal(value, expected, f"{skew} {label}", errors)
            # Independently decode the public outputs and count real routes, rather than
            # accepting a self-consistent allocation/slot table with the wrong expert owners.
            try:
                assert actual.shape == (num_tokens, topk) and actual.dtype == torch.int16
                assert ((actual >= 0) & (actual < 2 * num_experts)).all()
                destination, local = actual.long() // (2 * local_experts), actual.long() % (
                    2 * local_experts
                )
                semantic = destination * local_experts + local
                remote = local >= local_experts
                semantic[remote] = actual_copies[
                    destination[remote], local[remote] - local_experts
                ].long()
                torch.testing.assert_close(semantic, routes[rank], rtol=0, atol=0)
                if alignment == 1 and skew in ("balanced", "local", "remote"):
                    assert (actual_copies == -1).all()
                if alignment == 1 and skew in ("local", "remote"):
                    assert (
                        (destination == rank) if skew == "local" else (destination != rank)
                    ).all()
                observed = torch.bincount(
                    (routes[rank] * ep_size + destination).flatten(),
                    minlength=num_experts * ep_size,
                ).to(device=device, dtype=torch.int32)
            except (AssertionError, IndexError) as exc:
                errors.append(f"{skew} semantic routes: {exc}")
                observed = torch.zeros(num_experts * ep_size, device=device, dtype=torch.int32)
            dist.all_reduce(observed, group=group)
            real_counts = observed.cpu().reshape(num_experts, ep_size)
            padded_counts = ((real_counts + alignment - 1) // alignment) * alignment
            _check_equal(padded_counts, allocation, f"{skew} route counts", errors)
            _check_equal(
                padded_counts.sum(0),
                torch.tensor(
                    [
                        (
                            int(allocation.sum()) // alignment // ep_size
                            + (r < int(allocation.sum()) // alignment % ep_size)
                        )
                        * alignment
                        for r in range(ep_size)
                    ]
                ),
                f"{skew} balanced load",
                errors,
            )
            assert int(real_counts.sum()) == routes.numel()
            capacity_owner = object.__new__(VirtualExpertLoadBalancer)
            capacity_owner.ep_size = ep_size
            capacity_owner.num_owned_experts = local_experts
            capacity_owner.router_topk = topk
            capacity_owner._alignment = alignment
            assert int(padded_counts.sum(0).max()) <= capacity_owner._compute_rank_capacity(
                num_tokens
            )
            # Every nonempty replica on a receiver belongs to a single owner.
            for row in copies:
                assert len(set((row[row >= 0] // local_experts).tolist())) <= 1
            # The real dispatcher provides this cross-rank ordering between planner launches.
            dist.barrier(group=group, device_ids=[device.index])
        _report(errors, dist.group.WORLD)
    finally:
        workspace.destroy()


@pytest.mark.internal
@pytest.mark.parametrize(
    "ep_size,num_experts,num_tokens,topk,skews",
    [
        (1, 8, 17, 3, "balanced concentrated balanced"),
        (2, 8, 257, 3, "random concentrated balanced"),
        (2, 8, 0, 1, "balanced"),
        (4, 8, 17, 3, "balanced concentrated balanced"),
        (4, 8, 1, 1, "hot_expert random"),
        (4, 8, 0, 1, "balanced"),
        (4, 8, 257, 1, "hot_expert random balanced boundary"),
        (4, 12, 9, 1, "ties local remote"),
        (4, 512, 33, 10, "random concentrated balanced"),
        (8, 16, 17, 3, "rank_ties random balanced"),
    ],
)
def test_virtual_expert_planner_matches_reference(
    virtual_expert_planner_group, ep_size, num_experts, num_tokens, topk, skews
):
    """Aligned remapping preserves identity and balances loads, including reused workspace."""
    _check_planner_reference(
        virtual_expert_planner_group,
        num_experts,
        num_tokens,
        topk,
        skews,
        alignments=(1, 32, 128, 256, 1, 256),
    )


@pytest.mark.internal
@pytest.mark.parametrize("ep_size", [1, 2, 4, 8])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_virtual_expert_planner_graph_replay(virtual_expert_planner_group, ep_size, dtype):
    """Changing routes and cached shapes/alignments must agree with the CPU oracle."""
    group = virtual_expert_planner_group
    rank = dist.get_rank(group)
    device = torch.device("cuda", torch.cuda.current_device())
    workspace = VirtualExpertPlannerWorkspace(num_experts=8, device=device, group=group)
    errors = []
    try:
        for num_tokens, topk, alignment in (
            (17, 1, 1),
            (257, 3, 32),
            (257, 3, 128),
            (33, 1, 256),
            (257, 3, 32),
            (17, 1, 1),
        ):
            routes = _routes_for_skew(ep_size, 8, num_tokens, topk, "balanced")
            own = routes[rank].to(device=device, dtype=dtype)
            # Compile before capture, including a cached launcher on the same workspace.
            plan_virtual_expert_routes(own, workspace, alignment)
            dist.barrier(group=group)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                captured = plan_virtual_expert_routes(own, workspace, alignment)
            dist.barrier(group=group)
            for skew in ("concentrated", "balanced", "random", "balanced"):
                routes = _routes_for_skew(ep_size, 8, num_tokens, topk, skew)
                counts, allocation, copies, mapped = _reference_plan(routes, 8, alignment)
                own.copy_(routes[rank])
                for replay in range(3):
                    graph.replay()
                    dist.barrier(group=group)
                    for label, value, expected in (
                        ("histogram", workspace.gathered_counts.cpu(), counts),
                        ("allocation", workspace.field("allocation").cpu(), allocation),
                        ("copies", captured.experts_to_copy.cpu(), copies),
                        ("routes", captured.virtual_experts.cpu(), mapped[rank]),
                    ):
                        _check_equal(
                            value,
                            expected,
                            f"graph {num_tokens=} {topk=} {alignment=} {skew=} {replay=} {label}",
                            errors,
                        )
                    # Finish reading before peers overwrite the shared histogram on replay.
                    dist.barrier(group=group)
        _report(errors, dist.group.WORLD)
    finally:
        workspace.destroy()


def _routing(num_tokens=NUM_TOKENS, num_experts=NUM_EXPERTS, topk=TOPK):
    logits = torch.randn(num_tokens, num_experts, device="cuda")
    probs_full = torch.softmax(logits, dim=-1)
    idx = probs_full.topk(topk, dim=-1).indices
    routing_map = torch.zeros(num_tokens, num_experts, dtype=torch.bool, device="cuda")
    routing_map.scatter_(1, idx, True)
    probs = torch.zeros_like(probs_full).scatter(1, idx, probs_full.gather(1, idx))
    return routing_map, probs


@pytest.mark.parametrize("dtype", [torch.int16, torch.int64])
@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.single_rank
def test_virtual_expert_routing_adapter_replay(dtype, compiled):
    """Compact router outputs retain their pairing, zero scores, padding and gradients."""
    Utils.initialize_distributed()
    seeded()
    _, full_probs = _routing(num_tokens=258, num_experts=512, topk=10)
    ids = full_probs.topk(10, dim=1).indices
    probs = full_probs.gather(1, ids)
    probs[0].zero_()
    # Exercise noncontiguous IDs and scores without changing selected-route order.
    ids = ids.to(dtype).t().contiguous().t()
    probs = probs.t().contiguous().t().requires_grad_()
    padding_mask = torch.zeros((2, 129), dtype=torch.bool, device="cuda")
    padding_mask[0, 3::7] = True
    flat_padding = padding_mask.t().reshape(-1)
    manager = object.__new__(_VirtualExpertHybridEPManager)
    manager.router_topk = 10
    planned = []
    manager.plan_dispatch = planned.append

    # Invalid metadata must fail before planning; valid inputs below reuse this manager.
    for invalid_ids, invalid_probs in (
        (ids.bool(), probs),
        (ids[:, :-1], probs[:, :-1]),
        (ids, full_probs),
    ):
        with pytest.raises(ValueError, match="expert IDs and probabilities"):
            manager.setup_metadata(invalid_ids, invalid_probs)
        assert not planned, "invalid metadata must not reach the planner"

    def adapt(probs):
        planned.clear()
        manager.setup_metadata(ids, probs, padding_mask)
        return planned[0], manager.token_probs

    if compiled:
        adapt = torch.compile(adapt)
    indices, selected_probs = adapt(probs)
    torch.testing.assert_close(indices, ids.long(), rtol=0, atol=0)
    expected_probs = probs.masked_fill(flat_padding[:, None], 0)
    torch.testing.assert_close(selected_probs, expected_probs, rtol=0, atol=0)
    (gradient,) = torch.autograd.grad(selected_probs.sum(), probs)
    expected_gradient = torch.ones_like(probs).masked_fill(flat_padding[:, None], 0)
    torch.testing.assert_close(gradient, expected_gradient, rtol=0, atol=0)
    assert_replays_bit_exact(
        adapt,
        (probs,),
        replays=3,
        contention=True,
        what=f"virtual-expert routing adapter[{dtype=}, {compiled=}]",
    )


@pytest.mark.parametrize("routing", ["bool", "indices"])
@pytest.mark.single_rank
def test_ncclep_padding_mask_metadata_replays(routing):
    """NCCL EP routing metadata under a padding mask: padded rows become -1 routes with zero
    weight (the kernels skip them and combine writes zeros back), valid rows keep their ids and
    weights, and the packed-sequence flag is recorded; bit-exact on replay. Dense indices come
    with compact per-route probs."""
    Utils.initialize_distributed()
    seeded()
    num_tokens, num_experts, topk = 258, 64, 8
    routing_map, full_probs = _routing(num_tokens=num_tokens, num_experts=num_experts, topk=topk)
    expected_ids = full_probs.topk(topk, dim=1).indices
    probs = full_probs
    if routing == "indices":
        routing_map = expected_ids.to(torch.int32)
        probs = full_probs.gather(1, expected_ids)
    padding_mask = torch.zeros((2, 129), dtype=torch.bool, device="cuda")
    padding_mask[0, 3::7] = True
    flat_padding = padding_mask.t().reshape(-1)
    manager = object.__new__(_NCCLEPManager)
    manager.router_topk = topk

    def adapt(probs):
        manager.setup_metadata(
            routing_map,
            probs,
            padding_mask=padding_mask,
            packed_seq_params=PackedSeqParams(qkv_format="thd"),
        )
        return manager.token_indices, manager.token_probs

    indices, selected_probs = adapt(probs)
    assert manager._is_thd and manager.num_local_tokens == num_tokens
    expected_ids = expected_ids.masked_fill(flat_padding[:, None], -1)
    torch.testing.assert_close(indices, expected_ids, rtol=0, atol=0)
    expected_probs = full_probs.gather(1, expected_ids.clamp_min(0))
    expected_probs = expected_probs.masked_fill(flat_padding[:, None], 0)
    torch.testing.assert_close(selected_probs, expected_probs, rtol=0, atol=0)
    assert_replays_bit_exact(
        adapt,
        (probs,),
        replays=3,
        contention=True,
        what=f"ncclep padding-mask metadata[{routing=}]",
    )


# --- permute / unpermute --------------------------------------------------------------------


def _permute_roundtrip(fused, with_probs):
    def fn(tokens, routing_map, probs):
        permuted, permuted_probs, sorted_indices, *_ = moe_utils.permute(
            tokens,
            routing_map,
            probs=probs if with_probs else None,
            num_out_tokens=NUM_TOKENS * TOPK,
            fused=fused,
        )
        # The experts apply the routed probabilities before the combine; every production
        # caller then unpermutes with ``probs=None``.
        if with_probs:
            permuted = permuted * permuted_probs.unsqueeze(-1).to(permuted.dtype)
        else:
            permuted = permuted * 1.001
        return moe_utils.unpermute(
            permuted, sorted_indices, tokens.shape, routing_map=routing_map, fused=fused
        )

    return fn


@pytest.mark.parametrize(
    "fused",
    [
        False,
        pytest.param(
            True, marks=pytest.mark.skipif(not HAVE_TE_PERMUTE, reason="TE permute missing")
        ),
    ],
)
@pytest.mark.parametrize("with_probs", [False, True])
@pytest.mark.single_rank
def test_permute_unpermute_replay_under_deterministic_algorithms(fused, with_probs):
    """Deterministic branch: ``index_add_`` combine, ``index_put_`` gathers -- bit-exact."""
    seeded()
    routing_map, probs = _routing()
    tokens = torch.randn(
        NUM_TOKENS, HIDDEN, device="cuda", dtype=torch.bfloat16, requires_grad=True
    )
    probs.requires_grad_(with_probs)
    with deterministic_algorithms(True):
        assert_replays_bit_exact(
            _permute_roundtrip(fused, with_probs),
            (tokens, routing_map, probs),
            replays=3,
            what=f"permute/unpermute[fused={fused}, probs={with_probs}]",
        )


@pytest.mark.xfail(
    strict=False,
    reason="Negative control. On GB300 the bf16 scatter_add_ combine replayed bit-exactly 8 "
    "times (2026-09-04), so the race is hardware/shape dependent; recorded, not gated.",
)
@pytest.mark.single_rank
def test_default_unpermute_is_the_racy_path():
    """Negative control: without deterministic algorithms the torch combine uses
    ``scatter_add_`` (atomic bf16 accumulation of 8 rows per token over 16k tokens). When it
    races visibly, the deterministic assertion above is known to be sensitive."""
    seeded()
    routing_map, probs = _routing()
    tokens = torch.randn(
        NUM_TOKENS, HIDDEN, device="cuda", dtype=torch.bfloat16, requires_grad=True
    )
    with deterministic_algorithms(False):
        differing = count_differing_replays(
            _permute_roundtrip(False, False), (tokens, routing_map, probs), replays=8
        )
    assert differing > 0, (
        "the scatter_add_ combine replayed bit-exactly 7 times; either torch made it deterministic "
        "(drop this control) or the shape no longer contends"
    )


@pytest.mark.parametrize(
    "fused",
    [
        False,
        pytest.param(True, marks=pytest.mark.skipif(not HAVE_TE_PERMUTE, reason="TE sort missing")),
    ],
)
@pytest.mark.parametrize("with_probs", [False, True])
@pytest.mark.single_rank
def test_sort_chunks_by_idxs_replays(fused, with_probs):
    seeded()
    num_chunks = 32
    sizes = torch.randint(100, 2000, (num_chunks,))
    sizes[3] = 0
    rows = int(sizes.sum())
    split_sizes = sizes.to("cuda") if fused else sizes
    sorted_idxs = torch.randperm(num_chunks).to("cuda") if fused else torch.randperm(num_chunks)
    x = torch.randn(rows, HIDDEN, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    probs = torch.rand(rows, device="cuda", requires_grad=with_probs)

    def fn(x, probs):
        out, out_probs = moe_utils.sort_chunks_by_idxs(
            x, split_sizes, sorted_idxs, probs=probs if with_probs else None, fused=fused
        )
        return (out, out_probs) if with_probs else out

    assert_replays_bit_exact(fn, (x, probs), replays=3, what=f"sort_chunks_by_idxs[fused={fused}]")


# --- routing --------------------------------------------------------------------------------

ROUTING_CASES = {
    "softmax_topk8": dict(topk=8, score_function="softmax"),
    "softmax_pre_softmax": dict(topk=8, use_pre_softmax=True, score_function="softmax"),
    "sigmoid_scaled": dict(topk=8, score_function="sigmoid", scaling_factor=2.5),
    "group_limited": dict(topk=8, score_function="sigmoid", num_groups=8, group_topk=4),
    "topk2": dict(topk=2, score_function="softmax"),
}


@pytest.mark.parametrize("case", sorted(ROUTING_CASES))
@pytest.mark.parametrize(
    "fused",
    [
        False,
        pytest.param(True, marks=pytest.mark.skipif(not HAVE_TE_ROUTER, reason="TE>=2.7 needed")),
    ],
)
@pytest.mark.parametrize("det_algos", [True, False], ids=["det-branch", "default-branch"])
@pytest.mark.single_rank
def test_topk_routing_replays(case, fused, det_algos):
    seeded()
    kwargs = dict(ROUTING_CASES[case])
    logits = torch.randn(8192, 256, device="cuda", dtype=torch.float32, requires_grad=True)
    expert_bias = (
        torch.randn(256, device="cuda") * 0.01
        if kwargs.get("score_function") == "sigmoid"
        else None
    )

    def fn(logits):
        probs, routing_map = moe_utils.topk_routing_with_score_function(
            logits, fused=fused, expert_bias=expert_bias, **kwargs
        )
        return probs, routing_map

    with deterministic_algorithms(det_algos):
        assert_replays_bit_exact(
            fn, (logits,), replays=3, what=f"topk routing[{case}, fused={fused}]"
        )


@pytest.mark.parametrize("num_tokens", [64, 4096], ids=["decode", "prefill"])
@pytest.mark.parametrize("topk,scaling_factor", [(4, None), (8, 2.5)])
@pytest.mark.single_rank
def test_batch_invariant_sigmoid_topk_routing_replays(num_tokens, topk, scaling_factor):
    """Batch-invariant sigmoid routing runs the Triton top-k kernel (training and inference).

    Forward is the kernel with a token-count-independent launch; backward differentiates the
    reference formula at the kernel's indices. Both must replay bit-exactly.
    """
    from megatron.core.transformer.custom_layers.batch_invariant_kernels import (
        set_batch_invariant_mode,
    )

    seeded()
    logits = torch.randn(num_tokens, 256, device="cuda", dtype=torch.float32, requires_grad=True)
    expert_bias = torch.randn(256, device="cuda") * 0.01
    with set_batch_invariant_mode(True):
        assert moe_utils._use_batch_invariant_sigmoid_topk(
            logits, topk, "sigmoid", expert_bias, False, None, None
        ), "the batch-invariant kernel path must be selected"

        def fn(logits):
            return moe_utils.topk_routing_with_score_function(
                logits,
                topk=topk,
                score_function="sigmoid",
                expert_bias=expert_bias,
                scaling_factor=scaling_factor,
            )

        assert_replays_bit_exact(
            fn,
            (logits,),
            grad_outputs={"out[0]": torch.randn(num_tokens, 256, device="cuda")},
            replays=3,
            contention=True,
            what=f"batch-invariant sigmoid routing[topk={topk}, tokens={num_tokens}]",
        )


@pytest.mark.parametrize("det_algos", [True, False])
@pytest.mark.parametrize("bias_space", ["score", "logit"])
@pytest.mark.single_rank
def test_quantile_balancing_histogram_and_bias_replay(det_algos, bias_space):
    """Replay accumulated integer histograms, routing gradients, and the batch update."""
    seeded()
    num_tokens, num_experts, num_bins = 8192, 64, 128
    logits = torch.randn(num_tokens, num_experts, device="cuda", requires_grad=True)
    bias = torch.linspace(-0.1, 0.1, num_experts, device="cuda")
    bound = 16.0 if bias_space == "logit" else 1.0
    bounds = torch.tensor([-bound, bound], device="cuda")
    histogram = torch.zeros(num_experts, num_bins, device="cuda", dtype=torch.int32)

    def fn(logits, histogram):
        # The harness clones the caller-owned histogram before every replay.
        span = torch.zeros((), device="cuda") if bias_space == "logit" else None
        outputs = []
        for microbatch in logits.chunk(2):
            outputs.append(
                moe_utils.topk_routing_with_score_function(
                    microbatch,
                    topk=8,
                    score_function="sigmoid",
                    expert_bias=bias,
                    qb_histogram=histogram,
                    qb_bin_bounds=bounds,
                    qb_bias_space=bias_space,
                    qb_logit_span=span,
                )
            )
        probs = torch.cat([output[0] for output in outputs])
        routing_map = torch.cat([output[1] for output in outputs])
        updated_bias, updated_bounds = moe_utils.get_updated_expert_bias_with_quantile(
            histogram, bounds, bias, topk=8, logit_span=span
        )
        return probs, routing_map, histogram, updated_bias, updated_bounds

    with deterministic_algorithms(det_algos):
        outputs, grads = assert_replays_bit_exact(
            fn,
            (logits, histogram),
            grad_outputs={"out[0]": torch.randn_like(logits)},
            replays=3,
            contention=True,
            what="global-batch QB histogram and bias update",
        )
    assert torch.equal(
        outputs["out[2]"].sum(dim=-1),
        torch.full((num_experts,), num_tokens, device="cuda", dtype=torch.int64),
    )
    assert torch.all(outputs["out[1]"].sum(dim=-1) == 8)
    assert torch.isfinite(outputs["out[3]"]).all()
    assert torch.isfinite(outputs["out[4]"]).all()
    assert grads["in[0]"].abs().sum() > 0


@pytest.mark.single_rank
def test_group_limited_topk_replays():
    seeded()
    scores = torch.rand(8192, 256, device="cuda")
    assert_replays_bit_exact(
        lambda s: moe_utils.group_limited_topk(s, 8, 8192, 256, 8, 4),
        (scores,),
        backward=False,
        what="group_limited_topk",
    )


@pytest.mark.parametrize(
    "fused",
    [
        False,
        pytest.param(
            True,
            marks=pytest.mark.skipif(
                not HAVE_TE_DETERMINISTIC_AUX_LOSS,
                reason="TE deterministic fused MoE aux loss needed",
            ),
        ),
    ],
)
@pytest.mark.parametrize("all_padding", [False, True])
@pytest.mark.parametrize("torch_enabled", [False, True])
@pytest.mark.single_rank
def test_switch_load_balancing_loss_replays(fused, all_padding, torch_enabled):
    """An explicit deterministic request replays with either PyTorch global setting."""
    seeded()
    routing_map, probs = _routing(num_tokens=65536, num_experts=256, topk=8)
    if all_padding:
        routing_map.zero_()
        probs.zero_()
    probs = probs.detach().requires_grad_(True)
    tokens_per_expert = routing_map.sum(dim=0)
    total_num_tokens = tokens_per_expert.sum() // 8 if all_padding else 65536

    def fn(probs):
        return moe_utils.switch_load_balancing_loss_func(
            probs,
            tokens_per_expert,
            total_num_tokens,
            8,
            256,
            1e-2,
            fused=fused,
            deterministic=True,
        )

    with deterministic_algorithms(torch_enabled):
        assert_replays_bit_exact(
            fn,
            (probs,),
            replays=4,
            contention=True,
            what=f"aux loss[fused={fused}, all_padding={all_padding}, "
            f"torch_deterministic={torch_enabled}]",
        )


@pytest.mark.skipif(not HAVE_TE_ROUTER, reason="TE>=2.7 needed")
@pytest.mark.xfail(
    strict=False,
    reason="Negative control: floating-point atomic accumulation may repeat on some hardware.",
)
@pytest.mark.single_rank
def test_default_fused_aux_loss_is_the_racy_path():
    """The default atomic branch remains non-deterministic without an explicit request."""
    seeded()
    routing_map, probs = _routing(num_tokens=65536, num_experts=256, topk=8)
    tokens_per_expert = routing_map.sum(dim=0)

    def fn(probs):
        return moe_utils.switch_load_balancing_loss_func(
            probs, tokens_per_expert, 65536, 8, 256, 1e-2, fused=True
        )

    with deterministic_algorithms(False):
        differing = count_differing_replays(fn, (probs,), replays=8, backward=False)
    assert differing > 0, "atomic aux loss happened to repeat bit-exactly on this hardware/shape"


@pytest.mark.parametrize("with_padding_mask", [False, True])
def test_tokens_per_expert_and_token_count_replays(with_padding_mask):
    """Per-expert token counts (integer atomics) replay and equal ``routing_map.sum(0)``."""
    Utils.initialize_model_parallel()
    try:
        seeded()
        routing_map, _ = _routing(num_tokens=65536, num_experts=256, topk=8)
        if with_padding_mask:
            routing_map[-1000:] = False
        group = parallel_state.get_tensor_model_parallel_group()
        ref, _ = assert_replays_bit_exact(
            lambda m: moe_utils.get_tokens_per_expert_and_token_count(
                m, group, topk=8, with_padding_mask=with_padding_mask
            )[0],
            (routing_map,),
            backward=False,
            contention=True,
            what="get_tokens_per_expert_and_token_count",
        )
        assert torch.equal(ref["out"], routing_map.sum(dim=0) * group.size())
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.parametrize("router_dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("with_bias", [False, True])
@pytest.mark.single_rank
def test_router_gating_linear_replays(router_dtype, with_bias):
    seeded()
    inp = torch.randn(8192, 4096, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    weight = torch.randn(256, 4096, device="cuda", dtype=torch.bfloat16, requires_grad=True) * 0.02
    weight = weight.detach().requires_grad_(True)
    bias = (
        torch.randn(256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        if with_bias
        else None
    )
    assert_replays_bit_exact(
        lambda i, w, b: moe_utils.router_gating_linear(i, w, b, router_dtype),
        (inp, weight, bias),
        replays=3,
        contention=True,
        what="router_gating_linear",
    )


# --- modules --------------------------------------------------------------------------------


def _moe_config(**overrides):
    kwargs = dict(
        num_layers=1,
        hidden_size=1024,
        ffn_hidden_size=2048,
        num_attention_heads=8,
        num_moe_experts=8,
        moe_router_topk=2,
        moe_router_load_balancing_type="aux_loss",
        moe_aux_loss_coeff=0.01,
        moe_router_dtype="fp32",
        moe_grouped_gemm=True,
        moe_token_dispatcher_type="alltoall",
        gated_linear_unit=True,
        activation_func=F.silu,
        bias_activation_fusion=True,
        add_bias_linear=False,
        bf16=True,
        params_dtype=torch.bfloat16,
        use_cpu_initialization=True,
        deterministic_mode=True,
        sequence_parallel=False,
    )
    kwargs.update(overrides)
    return TransformerConfig(**kwargs)


class _InQuantizationContext(torch.nn.Module):
    """Run the wrapped module inside MCore's FP8 autocast, as TransformerBlock does."""

    def __init__(self, module, config):
        super().__init__()
        self.module = module
        self.config = config

    def forward(self, *args):
        with get_fp8_context(self.config):
            return self.module(*args)


def _padding_mask(pattern, batch_size, seq_length):
    """Batch-first ``[batch_size, seq_length]`` padding mask, True for padding tokens."""
    if pattern == "none":
        return torch.zeros(batch_size, seq_length, dtype=torch.bool, device="cuda")
    if pattern == "all":
        return torch.ones(batch_size, seq_length, dtype=torch.bool, device="cuda")
    if pattern == "right":
        # Right padding of a partial, a full, a one-token and an empty sequence.
        lengths = torch.tensor([3 * seq_length // 4 + 1, seq_length, 1, 0], device="cuda")
        return torch.arange(seq_length, device="cuda") >= lengths[:batch_size, None]
    assert pattern == "random", pattern
    return torch.rand(batch_size, seq_length, device="cuda") < 0.6


class _CompactingMegakernel(MegakernelBackend):
    """Megakernel backend stand-in that runs MOK's route compaction without MOK or Blackwell.

    It compacts the routes it receives with ``routing_map_to_indices``, whose Triton kernel
    drops the routes of the padding tokens, and scales each token by its routed probabilities,
    weighted by ``e + 1`` for expert ``e``. With ``reference`` set, it drops the padding routes
    with the reference semantics (``drop_padding_routes``) and compacts without a mask instead.
    """

    def __init__(self, topk: int) -> None:
        super().__init__()
        self.topk = topk
        self.reference = False
        self.routes = None

    def forward(self, hidden_states, probs, routing_map, padding_mask=None):
        if self.reference:
            probs, routing_map = drop_padding_routes(probs, routing_map, padding_mask)
            padding_mask = None
        weights, indices = routing_map_to_indices(probs, routing_map, self.topk, padding_mask)
        self.routes = (weights.detach(), indices)
        # Unused route slots hold index -1 and weight 0, so they add nothing.
        token_scale = (weights * (indices + 1)).sum(dim=-1)
        tokens = hidden_states.reshape(-1, hidden_states.shape[-1])
        return (tokens * token_scale.to(tokens.dtype).unsqueeze(-1)).view_as(hidden_states)


def _megakernel_moe_layer(monkeypatch):
    """A top-``TOPK`` MoE layer over ``NUM_EXPERTS`` experts whose megakernel backend is a
    ``_CompactingMegakernel``, injected through ``build_megakernel_backend`` as in
    ``test_moe_layer.py``."""
    config = _moe_config(
        hidden_size=256,
        ffn_hidden_size=256,
        num_moe_experts=NUM_EXPERTS,
        moe_router_topk=TOPK,
        moe_shared_expert_intermediate_size=256,
        gradient_accumulation_fusion=True,
        moe_megakernel_backend="mok",
    )
    backend = _CompactingMegakernel(TOPK)
    monkeypatch.setattr(moe_layer, "build_megakernel_backend", lambda **kwargs: backend)
    mlp_spec = get_gpt_layer_with_transformer_engine_spec(
        num_experts=NUM_EXPERTS, moe_grouped_gemm=True
    ).submodules.mlp
    layer = MoELayer(config, get_submodules(mlp_spec)).cuda()
    assert layer.megakernel_experts is backend
    return layer, backend


class TestMoEModules:
    def teardown_method(self, method):
        Utils.destroy_model_parallel()

    def _init(self, ep=1):
        Utils.initialize_model_parallel(expert_model_parallel_size=ep)
        model_parallel_cuda_manual_seed(123)

    @pytest.mark.parametrize("dispatcher", ["allgather", "alltoall"])
    @pytest.mark.parametrize("balancing", ["aux_loss", "seq_aux_loss"])
    @pytest.mark.parametrize("per_token_loss", [False, True])
    def test_runtime_cp_moe_layer_replays(self, dispatcher, balancing, per_token_loss, monkeypatch):
        """Replay real routing, collectives, experts and backward as runtime CP changes.

        CP2/CP4 include a rank with no valid tokens and uneven peer counts. CP1 is
        repeated after the larger groups to catch stale per-microbatch routing state.
        """
        if Utils.world_size < 4 or Utils.world_size % 4:
            pytest.skip("runtime CP1/CP2/CP4 needs a world size divisible by four")
        Utils.initialize_model_parallel(dynamic_context_parallel=True)
        model_parallel_cuda_manual_seed(123)
        seeded()
        config = _moe_config(
            moe_grouped_gemm=False,
            moe_token_dispatcher_type=dispatcher,
            moe_router_load_balancing_type=balancing,
            calculate_per_token_loss=per_token_loss,
        )
        mlp_spec = get_gpt_layer_local_submodules(num_experts=8, moe_grouped_gemm=False).mlp
        layer = MoELayer(config, get_submodules(mlp_spec)).cuda().train()
        layer.set_layer_number(1)
        monkeypatch.setattr(
            moe_utils.MoEAuxLossAutoScaler,
            "main_loss_backward_scale",
            torch.tensor(1.0, device="cuda"),
        )
        hidden = torch.randn(2048, 1, 1024, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        cp1_reference = None
        for cp_size in (1, 2, 4, 1):
            cp_group = parallel_state.get_dynamic_data_context_parallel_groups(group_size=cp_size)
            packed = PackedSeqParams(qkv_format="thd", local_cp_size=cp_size, cp_group=cp_group)
            valid_tokens = 1537 if cp_size == 1 else cp_group.rank() * 511
            padding_mask = torch.arange(2048, device="cuda").unsqueeze(0) >= valid_tokens

            # Integer counts must retain their local value through in-place all-reduces.
            routing_map = torch.zeros(2048, 8, device="cuda", dtype=torch.bool)
            routing_map[:valid_tokens, :2] = True
            counts, local_count, total_count = moe_utils.get_tokens_per_expert_and_token_count(
                routing_map, (cp_group, layer.router.tp_group), 2, True
            )
            expected_total = 1537 if cp_size == 1 else 511 * cp_size * (cp_size - 1) // 2
            assert local_count.item() == valid_tokens
            assert total_count.item() == expected_total
            torch.testing.assert_close(counts[:2], torch.full_like(counts[:2], expected_total))
            assert counts[2:].count_nonzero().item() == 0

            with deterministic_algorithms(True):
                outputs, grads = assert_module_replays_bit_exact(
                    layer,
                    {
                        "hidden_states": hidden,
                        "padding_mask": padding_mask,
                        "packed_seq_params": packed,
                    },
                    replays=3,
                    contention=True,
                    what=f"runtime CP{cp_size} MoELayer[{dispatcher}, {balancing}, per-token={per_token_loss}]",
                )
            assert grads, "backward must produce parameter and input gradients"
            assert any("router" in name for name in grads)
            for tensor in (*outputs.values(), *grads.values()):
                assert torch.isfinite(tensor).all()
            if cp_size == 1:
                if cp1_reference is None:
                    cp1_reference = (outputs, grads)
                else:
                    for reference, current in zip(cp1_reference, (outputs, grads)):
                        assert reference.keys() == current.keys()
                        for name in reference:
                            torch.testing.assert_close(
                                reference[name], current[name], rtol=0, atol=0
                            )
        moe_utils.get_moe_metrics_tracker().clear()

    @pytest.mark.parametrize(
        "balancing,score,expert_bias,hash_routing,per_token_loss",
        [
            pytest.param("aux_loss", "softmax", False, False, False, marks=pytest.mark.single_rank),
            # At full width: in the one-GPU lane this case stopped covering the expert-bias
            # padding-mask update (router.py `_apply_expert_bias`), though it passed there.
            ("seq_aux_loss", "sigmoid", True, False, False),
            pytest.param("sinkhorn", "softmax", False, False, False, marks=pytest.mark.single_rank),
            pytest.param("none", "sigmoid", False, True, False, marks=pytest.mark.single_rank),
            pytest.param("none", "softmax", False, True, False, marks=pytest.mark.single_rank),
            pytest.param(
                "seq_aux_loss", "softmax", False, False, True, marks=pytest.mark.single_rank
            ),
        ],
        ids=[
            "aux_loss",
            "seq_aux_loss+sigmoid+bias",
            "sinkhorn",
            "hash+sigmoid",
            "hash+softmax",
            "seq_aux_loss+per_token_loss",
        ],
    )
    def test_topk_router_replays(
        self, balancing, score, expert_bias, hash_routing, per_token_loss, monkeypatch
    ):
        self._init()
        seeded()
        config = _moe_config(
            num_moe_experts=64,
            moe_router_topk=8 if balancing != "sinkhorn" else 1,
            moe_router_load_balancing_type=balancing,
            moe_router_score_function=score,
            moe_router_enable_expert_bias=expert_bias,
            moe_router_pre_softmax=balancing == "sinkhorn",
            moe_aux_loss_coeff=0.0 if balancing in ("sinkhorn", "none") else 0.01,
            moe_num_hash_layers=int(hash_routing),
            hash_moe_vocab_size=128 if hash_routing else None,
            calculate_per_token_loss=per_token_loss,
        )
        router = TopKRouter(
            config, pg_collection=ProcessGroupCollection.use_mpu_process_groups()
        ).cuda()
        router.set_layer_number(0)
        if per_token_loss:
            # Without a padding mask, seq aux loss uses the Python-int token-count branch.
            monkeypatch.setattr(
                moe_utils.MoEAuxLossAutoScaler,
                "main_loss_backward_scale",
                torch.ones((), device="cuda"),
            )
        hidden = torch.randn(2048, 4, 1024, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        inputs = (hidden,)
        if expert_bias:
            padding_mask = torch.arange(8192, device="cuda").reshape(2048, 4) % 3 == 0
            inputs = {"input": hidden, "padding_mask": padding_mask}
        grad_output = None
        if hash_routing:
            assert router.is_hash_layer
            # Repeated token IDs exercise the fixed table with many tokens per expert.
            input_ids = torch.arange(8192, device="cuda").view(4, 2048) % config.hash_moe_vocab_size
            inputs = {"input": hidden, "input_ids": input_ids}
            # Summing normalized routing probabilities would mask their gradients.
            grad_output = torch.randn(8192, config.num_moe_experts, device="cuda")
        assert_module_replays_bit_exact(
            router,
            inputs,
            replays=3,
            grad_output=grad_output,
            contention=hash_routing,
            what=f"TopKRouter[{balancing}, hash={hash_routing}]",
        )

    @pytest.mark.single_rank
    def test_inference_topk1_router_preserves_route_axis(self):
        from megatron.core.inference.utils import InferenceMode
        from megatron.core.transformer.moe.router import InferenceTopKRouter

        self._init()
        seeded()
        config = _moe_config(
            moe_router_topk=1, moe_router_load_balancing_type="none", moe_router_pre_softmax=True
        )
        router = InferenceTopKRouter(
            config, pg_collection=ProcessGroupCollection.use_mpu_process_groups()
        ).cuda()
        hidden = torch.randn(128, 1, 1024, device="cuda", dtype=torch.bfloat16)

        def run(hidden):
            with InferenceMode.active():
                return router(hidden)

        outputs, _ = assert_replays_bit_exact(
            run, (hidden,), replays=3, backward=False, what="InferenceTopKRouter[topk=1]"
        )
        assert outputs["out[0]"].shape == outputs["out[1]"].shape == (128, 1)

    @pytest.mark.single_rank
    def test_topk_router_per_token_loss_replays_and_captures(self):
        """seq_aux_loss with per-token-loss scaling replays bit-exactly and its scale tensor can
        be created inside CUDA graph capture (a pageable H2D copy there fails the capture)."""
        self._init()
        seeded()
        config = _moe_config(
            num_moe_experts=64,
            moe_router_topk=8,
            moe_router_load_balancing_type="seq_aux_loss",
            moe_router_score_function="sigmoid",
            moe_aux_loss_coeff=0.01,
            calculate_per_token_loss=True,
        )
        router = TopKRouter(
            config, pg_collection=ProcessGroupCollection.use_mpu_process_groups()
        ).cuda()
        router.set_layer_number(0)
        hidden = torch.randn(2048, 4, 1024, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        assert_module_replays_bit_exact(
            router, (hidden,), replays=3, what="TopKRouter[seq_aux_loss, per_token_loss]"
        )
        side_stream = torch.cuda.Stream()
        side_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side_stream):
            router(hidden)
        torch.cuda.current_stream().wait_stream(side_stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            router(hidden)
        graph.replay()
        torch.cuda.synchronize()
        moe_utils.get_moe_metrics_tracker().clear()

    @pytest.mark.parametrize(
        "num_experts,topk,scaling_factor",
        [(128, 6, 2.5), (512, 22, 5.0)],
        ids=["nano", "super-ultra"],
    )
    @pytest.mark.parametrize("num_tokens", [2, 512])
    @pytest.mark.single_rank
    def test_inference_topk_router_replays(self, num_experts, topk, scaling_factor, num_tokens):
        """Inference router replay through the fused sigmoid top-k kernel."""
        self._init()
        seeded()
        config = _moe_config(
            num_moe_experts=num_experts,
            moe_router_topk=topk,
            moe_router_load_balancing_type="none",
            moe_aux_loss_coeff=0.0,
            moe_router_score_function="sigmoid",
            moe_router_enable_expert_bias=True,
            moe_router_topk_scaling_factor=scaling_factor,
            inference_moe_router_backend="triton",
        )
        router = InferenceTopKRouter(
            config, pg_collection=ProcessGroupCollection.use_mpu_process_groups()
        ).cuda()
        router.set_layer_number(0)
        with torch.no_grad():
            router.expert_bias.uniform_(-0.05, 0.05)
        hidden = torch.randn(num_tokens, 1, 1024, device="cuda", dtype=torch.bfloat16)
        with torch.inference_mode():
            assert router._uses_sigmoid_topk_kernel(router.gating(hidden).squeeze(1), None)

        def route(h):
            with InferenceMode.active(), torch.inference_mode():
                return router(h)

        assert_replays_bit_exact(
            route,
            (hidden,),
            replays=3,
            backward=False,
            what=f"InferenceTopKRouter[sigmoid+bias, experts={num_experts}, topk={topk}]",
        )

    @pytest.mark.skipif(
        not (HAVE_TE_ROUTER and moe_utils.fused_topk_with_score_function_supports_topk_indices),
        reason="TE dense fused router output is not available",
    )
    @pytest.mark.parametrize("backend", ["ncclep"])
    @pytest.mark.parametrize("expert_bias", [False, True], ids=["no_bias", "bias"])
    @pytest.mark.single_rank
    def test_topk_router_dense_indices_replays(self, backend, expert_bias):
        """With TE dense fused output, flex ncclep routers return dense int64
        [tokens, topk] indices next to compact [tokens, topk] probs gathered at the indices, and
        count expert loads from the indices."""
        self._init()
        seeded()
        config = _moe_config(
            num_moe_experts=64,
            moe_router_topk=8,
            moe_router_load_balancing_type="aux_loss",
            # Expert bias is only permitted with the sigmoid / sqrtsoftplus score functions.
            moe_router_score_function="sigmoid" if expert_bias else "softmax",
            moe_router_enable_expert_bias=expert_bias,
            moe_router_fusion=True,
            # Dense TopK coverage should not require TE's deterministic aux-loss API.
            moe_router_aux_loss_fusion=False,
            moe_token_dispatcher_type="flex",
            moe_flex_dispatcher_backend=backend,
        )
        router = TopKRouter(
            config, pg_collection=ProcessGroupCollection.use_mpu_process_groups()
        ).cuda()
        router.set_layer_number(0)
        hidden = torch.randn(2048, 4, 1024, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        probs, routing_map = router(hidden)
        assert routing_map.dtype == torch.int64 and routing_map.shape == (8192, 8)
        assert probs.shape == (8192, 8)
        assert_module_replays_bit_exact(
            router, (hidden,), replays=3, what=f"TopKRouter[flex-{backend}-dense]"
        )

    @pytest.mark.skipif(
        not (
            HAVE_TE_ROUTER
            and moe_utils.fused_topk_with_score_function_supports_topk_indices
            and moe_utils.fused_topk_with_aux_loss_scores is not None
        ),
        reason="TE fused_topk_with_aux_loss_scores is not available",
    )
    @pytest.mark.parametrize("backend", ["ncclep"])
    @pytest.mark.parametrize("router_dtype", ["fp32", None], ids=["fp32_logits", "bf16_logits"])
    def test_topk_router_fused_aux_scores_replays(self, backend, router_dtype):
        """moe_router_fused_aux_scores: one TE kernel for top-k, aux-loss scores and both
        token counts (integer atomics) returns compact float32 [tokens, topk] probs, dense
        indices, the seq aux loss and expert-bias counts, and replays them and the input and
        router-weight gradients bit-exactly."""
        self._init()
        seeded()
        config = _moe_config(
            num_moe_experts=256,
            moe_router_topk=8,
            moe_router_num_groups=8,
            moe_router_group_topk=4,
            moe_router_score_function="sigmoid",
            moe_router_topk_scaling_factor=2.5,
            moe_router_enable_expert_bias=True,
            moe_router_load_balancing_type="seq_aux_loss",
            moe_router_dtype=router_dtype,
            moe_router_fusion=True,
            moe_router_aux_loss_fusion=True,
            moe_router_fused_aux_scores=True,
            moe_token_dispatcher_type="flex",
            moe_flex_dispatcher_backend=backend,
        )
        router = TopKRouter(
            config, pg_collection=ProcessGroupCollection.use_mpu_process_groups()
        ).cuda()
        router.set_layer_number(0)
        hidden = torch.randn(8192, 1, 1024, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        probs, routing_map = router(hidden)
        assert routing_map.dtype == torch.int64 and routing_map.shape == (8192, 8)
        assert probs.dtype == torch.float32 and probs.shape == (8192, 8)
        assert_module_replays_bit_exact(
            router, (hidden,), replays=3, what=f"TopKRouter[flex-{backend}-fused-aux-scores]"
        )
        moe_utils.get_moe_metrics_tracker().clear()

    @pytest.mark.parametrize("accumulate", [True, False])
    @pytest.mark.parametrize("bias_space", ["score", "logit"])
    @pytest.mark.parametrize("output_mode", ["bool", "moonep", "moonep-fused", "moonep-fallback"])
    @pytest.mark.single_rank
    def test_global_batch_quantile_router_replays(
        self, accumulate, bias_space, output_mode, monkeypatch
    ):
        """Include the router's nonpersistent histogram in the replay comparison."""
        fused = output_mode in ("moonep-fused", "moonep-fallback")
        compact = output_mode != "bool"
        if output_mode == "moonep-fused" and not (
            te_ext.fused_topk_with_score_function_supports_qb
            and moe_utils.fused_topk_with_score_function_supports_topk_indices
            and (
                bias_space == "score"
                or moe_utils.fused_topk_with_score_function_supports_logit_bias
            )
        ):
            pytest.skip("TE fused routing needs the requested QB bias space and compact expert IDs")
        if output_mode == "moonep-fallback":
            monkeypatch.setattr(
                "megatron.core.transformer.moe.router."
                "fused_topk_with_score_function_supports_topk_indices",
                False,
            )
        self._init()
        seeded()
        config = _moe_config(
            num_moe_experts=64,
            moe_router_topk=8,
            moe_router_load_balancing_type="quantile_balancing",
            moe_router_quantile_balancing_estimation_scope="global_batch",
            moe_router_score_function="sigmoid",
            moe_router_qb_bias_space=bias_space,
            moe_aux_loss_coeff=0.0,
            moe_router_fusion=fused,
            moe_virtual_expert_load_balance=compact,
            moe_token_dispatcher_type="flex" if compact else "alltoall",
            moe_flex_dispatcher_backend="hybridep",
            expert_model_parallel_size=2 if compact else 1,
            gradient_accumulation_fusion=compact,
            use_transformer_engine_op_fuser=compact,
        )
        router = TopKRouter(
            config, pg_collection=ProcessGroupCollection.use_mpu_process_groups()
        ).cuda()
        router.train(accumulate)
        with torch.no_grad():
            router.expert_bias.copy_(torch.linspace(-0.1, 0.1, 64, device="cuda"))
        logits = torch.randn(8192, 64, device="cuda", requires_grad=True)
        full_grad = torch.randn_like(logits)
        reference_histogram = torch.zeros_like(router.qb_histogram)
        reference_probs, reference_map = moe_utils.topk_routing_with_score_function(
            logits,
            topk=8,
            score_function="sigmoid",
            expert_bias=router.expert_bias,
            qb_histogram=reference_histogram if accumulate else None,
            qb_bin_bounds=router.qb_bin_bounds if accumulate else None,
            allow_batch_invariant_sigmoid_topk=False,
            qb_bias_space=bias_space,
        )
        reference_grad = torch.autograd.grad(reference_probs, logits, full_grad)[0]
        probs, routing_map = router.routing(logits)
        if compact:
            assert probs.shape == routing_map.shape == (8192, 8)
            assert routing_map.dtype == torch.int64
            torch.testing.assert_close(
                torch.zeros_like(reference_map).scatter(1, routing_map, True), reference_map
            )
            torch.testing.assert_close(probs, reference_probs.gather(1, routing_map))
        else:
            torch.testing.assert_close(routing_map, reference_map)
            torch.testing.assert_close(probs, reference_probs)

        def fn(logits):
            router.qb_histogram.zero_()
            if router.qb_logit_span is not None:
                router.qb_logit_span.zero_()
            probs, routing_map = router.routing(logits)
            span = router.qb_logit_span.clone() if router.qb_logit_span is not None else None
            return probs, routing_map, router.qb_histogram.clone(), span

        outputs, grads = assert_replays_bit_exact(
            fn,
            (logits,),
            grad_outputs={"out[0]": full_grad.gather(1, routing_map) if compact else full_grad},
            replays=3,
            contention=True,
            what=f"global-batch TopKRouter[accumulate={accumulate}]",
        )
        assert torch.all(outputs["out[2]"].sum(dim=-1) == (8192 if accumulate else 0))
        torch.testing.assert_close(outputs["out[2]"], reference_histogram, rtol=0, atol=0)
        torch.testing.assert_close(grads["in[0]"], reference_grad)
        assert grads["in[0]"].abs().sum() > 0

    @pytest.mark.skipif(not HAVE_TE, reason="TE grouped MLP needs Transformer Engine")
    @pytest.mark.parametrize(
        "use_grouped_tensor",
        [
            False,
            pytest.param(
                True,
                marks=pytest.mark.skipif(
                    not te_ext._TE_GROUPED_LINEAR_SUPPORTS_GROUPED_TENSOR,
                    reason="Installed TE GroupedLinear does not expose use_grouped_tensor",
                ),
            ),
        ],
        ids=["multi-stream", "device-initiated"],
    )
    @pytest.mark.single_rank
    def test_te_grouped_mlp_replays_on_uneven_experts(self, use_grouped_tensor):
        self._init()
        seeded()
        config = _moe_config(
            hidden_size=2048, ffn_hidden_size=4096, moe_use_grouped_tensor=use_grouped_tensor
        )
        spec = get_gpt_layer_with_transformer_engine_spec(num_experts=8, moe_grouped_gemm=True)
        experts = get_submodules(spec.submodules.mlp).experts(
            num_local_experts=8,
            config=config,
            pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
        )
        assert isinstance(experts, TEGroupedMLP)
        experts = experts.cuda()
        tokens_per_expert = torch.tensor([4096, 17, 0, 2048, 1, 8191, 33, 1998], dtype=torch.int64)
        rows = int(tokens_per_expert.sum())
        hidden = torch.randn(rows, 2048, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        probs = torch.rand(rows, device="cuda", requires_grad=True)
        assert_module_replays_bit_exact(
            experts,
            (hidden, tokens_per_expert, probs),
            replays=3,
            contention=True,
            what=f"TEGroupedMLP[grouped_tensor={use_grouped_tensor}]",
        )

    @pytest.mark.skipif(not HAVE_TE, reason="TE grouped MLP needs Transformer Engine")
    @pytest.mark.launch_on_gb200
    def test_te_grouped_mlp_op_fuser_replays_on_uneven_experts(self):
        if not is_te_min_version("2.14.0"):
            pytest.skip("Grouped operation-fuser requires Transformer Engine >=2.14")
        self._init()
        seeded()
        # The weighted squared-ReLU activation selects the operation-fuser path without TE's
        # CuTe DSL kernel selector. In BF16, TE runs the grouped operations unfused, so this
        # replays the deterministic routing-probability placement end to end; the placement
        # itself is checked against a reference in test_grouped_mlp.py.
        config = _moe_config(
            hidden_size=2048,
            ffn_hidden_size=4096,
            use_transformer_engine_op_fuser=True,
            activation_func=squared_relu,
            gated_linear_unit=False,
            use_fused_weighted_squared_relu=True,
            bias_activation_fusion=False,
        )
        spec = get_gpt_layer_with_transformer_engine_spec(num_experts=8, moe_grouped_gemm=True)
        experts = get_submodules(spec.submodules.mlp).experts(
            num_local_experts=8,
            config=config,
            pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
        )
        assert isinstance(experts, TEGroupedMLP)
        assert experts._with_fused_impl
        experts = experts.cuda()
        tokens_per_expert = torch.tensor([4096, 17, 0, 2048, 1, 8191, 33, 1998], dtype=torch.int64)
        rows = int(tokens_per_expert.sum())
        hidden = torch.randn(rows, 2048, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        probs = torch.rand(rows, device="cuda", requires_grad=True)
        assert_module_replays_bit_exact(
            experts,
            (hidden, tokens_per_expert, probs),
            replays=3,
            contention=True,
            what="TEGroupedMLP[operation_fuser=True]",
        )

    @pytest.mark.parametrize("gated", [False, True], ids=["squared_relu", "swiglu"])
    @pytest.mark.single_rank
    def test_inference_nvfp4_moe_layer_replays(self, gated):
        """Inference MoELayer through FlashInfer per-token NVFP4 squared-ReLU or SwiGLU experts."""
        from megatron.core.inference.moe.flashinfer_nvfp4 import HAVE_FLASHINFER_ROUTED_NVFP4
        from megatron.core.models.gpt.moe_module_specs import get_inference_optimized_moe_spec
        from megatron.core.transformer.moe.token_dispatcher_inference import NCCLAllGatherDispatcher

        if not HAVE_FLASHINFER_ROUTED_NVFP4 or torch.cuda.get_device_capability()[0] < 10:
            pytest.skip("per-token NVFP4 MoE needs FlashInfer >= 0.7.0 and Blackwell")

        self._init(ep=1)
        seeded()
        config = TransformerConfig(
            num_layers=1,
            hidden_size=1024,
            num_attention_heads=8,
            num_moe_experts=8,
            moe_ffn_hidden_size=1024,
            moe_router_topk=2,
            moe_router_score_function="sigmoid",
            moe_router_enable_expert_bias=True,
            moe_router_dtype="fp32",
            moe_grouped_gemm=True,
            moe_token_dispatcher_type="alltoall",
            activation_func=F.silu if gated else squared_relu,
            gated_linear_unit=gated,
            add_bias_linear=False,
            bf16=True,
            params_dtype=torch.bfloat16,
            use_cpu_initialization=True,
            normalization="RMSNorm",
            transformer_impl="inference_optimized",
            inference_grouped_gemm_backend="flashinfer",
            inference_moe_token_dispatcher_type="nccl",
            inference_moe_nvfp4_recipe="per_token",
        )
        NCCLAllGatherDispatcher.allocate_buffers()
        layer = get_inference_optimized_moe_spec()(config=config).cuda().eval()
        hidden = torch.randn(512, 1, 1024, device="cuda", dtype=torch.bfloat16)
        with torch.no_grad(), deterministic_algorithms(True):
            assert_module_replays_bit_exact(
                _InInferenceMode(layer),
                (hidden,),
                replays=3,
                backward=False,
                contention=True,
                what="MoELayer[inference, flashinfer per-token NVFP4]",
            )
        assert layer.experts._nvfp4_weights is not None

    @pytest.mark.single_rank
    def test_inference_vllm_moe_layer_replays(self):
        """Inference MoELayer through the vLLM BF16 experts (parallel alignment and tiled
        top-k sum included)."""
        from megatron.core.models.gpt.moe_module_specs import get_inference_optimized_moe_spec
        from megatron.core.transformer.moe.token_dispatcher_inference import NCCLAllGatherDispatcher

        self._init(ep=1)
        seeded()
        config = TransformerConfig(
            num_layers=1,
            hidden_size=1024,
            num_attention_heads=8,
            num_moe_experts=8,
            moe_ffn_hidden_size=1024,
            moe_router_topk=2,
            moe_router_score_function="sigmoid",
            moe_router_enable_expert_bias=True,
            moe_router_dtype="fp32",
            moe_grouped_gemm=True,
            moe_token_dispatcher_type="alltoall",
            activation_func=squared_relu,
            add_bias_linear=False,
            bf16=True,
            params_dtype=torch.bfloat16,
            use_cpu_initialization=True,
            normalization="RMSNorm",
            transformer_impl="inference_optimized",
            inference_grouped_gemm_backend="vllm",
            inference_moe_token_dispatcher_type="nccl",
        )
        NCCLAllGatherDispatcher.allocate_buffers()
        layer = get_inference_optimized_moe_spec()(config=config).cuda().eval()
        # 64 tokens: 32-row tiles, which the parallel alignment covers.
        hidden = torch.randn(64, 1, 1024, device="cuda", dtype=torch.bfloat16)
        with torch.no_grad(), deterministic_algorithms(True), InferenceMode.active():
            assert_module_replays_bit_exact(
                layer,
                (hidden,),
                replays=3,
                backward=False,
                contention=True,
                what="MoELayer[inference, vllm]",
            )

    @pytest.mark.skipif(not HAVE_TE, reason="TE grouped MLP needs Transformer Engine")
    @pytest.mark.parametrize(
        "offload_modules,offloaded_group,op_fuser",
        [
            (["expert_fc1", "moe_act"], "fused_group_mlp", False),
            (["expert_fc1"], "expert_fc1", False),
            (["moe_act"], "moe_act", False),
            (["expert_fc1", "moe_act"], "fused_group_mlp", True),
        ],
        ids=["fc1+act->one_group", "fc1", "act", "fused-mxfp8"],
    )
    @pytest.mark.single_rank
    def test_te_grouped_mlp_replays_under_fine_grained_offloading(
        self, offload_modules, offloaded_group, op_fuser
    ):
        """``TEGroupedMLP`` activations are offloaded and replay bit-exactly.

        Two experts modules run back to back because the offload manager always keeps the
        last group of each name resident; the first module's group is the one that travels.
        The MXFP8 op-fuser case covers the fused input release path changed in this PR.
        """
        if op_fuser and (
            not is_te_min_version("2.21.0") or torch.cuda.get_device_capability()[0] < 10
        ):
            pytest.skip("MXFP8 op-fuser dispatch needs TE >= 2.21 and Blackwell")
        self._init()
        seeded()
        PipelineOffloadManager.reset_instance()
        config = _moe_config(
            hidden_size=2048,
            ffn_hidden_size=4096,
            fine_grained_activation_offloading=True,
            offload_modules=offload_modules,
            min_offloaded_tensor_size=1024,
            use_transformer_engine_op_fuser=op_fuser,
            **({"fp8": "e4m3", "fp8_recipe": "mxfp8"} if op_fuser else {}),
        )
        spec = get_gpt_layer_with_transformer_engine_spec(num_experts=8, moe_grouped_gemm=True)

        def build():
            with get_fp8_context(config, is_init=True):
                experts = get_submodules(spec.submodules.mlp).experts(
                    num_local_experts=8,
                    config=config,
                    pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
                )
            assert isinstance(experts, TEGroupedMLP)
            assert experts._with_fused_impl is op_fuser
            return experts.cuda()

        stack = torch.nn.ModuleList([build(), build()])
        tokens_per_expert = torch.tensor([4096, 17, 0, 2048, 1, 8191, 33, 1998], dtype=torch.int64)
        rows = int(tokens_per_expert.sum())
        hidden = torch.randn(rows, 2048, device="cuda", dtype=torch.bfloat16)
        probs = torch.rand(rows, device="cuda")

        def run():
            FineGrainedActivationOffloadingInterface.init_chunk_handler(
                pp_rank=0,
                vp_size=None,
                vp_stage=None,
                min_offloaded_tensor_size=1024,
                delta_offload_bytes_across_pp_ranks=0,
                activation_offload_fraction=1.0,
            )
            for p in stack.parameters():
                p.grad = None
            h = hidden.clone().requires_grad_(True)
            pr = probs.clone().requires_grad_(True)
            with get_fp8_context(config):
                out, _ = stack[0](h, tokens_per_expert, pr)
                out, _ = stack[1](out, tokens_per_expert, pr)
            out.backward(torch.ones_like(out))
            torch.cuda.synchronize()
            FineGrainedActivationOffloadingInterface.reset()
            return [out.detach().clone(), h.grad.clone(), pr.grad.clone()] + [
                p.grad.detach().clone() for p in stack.parameters()
            ]

        try:
            # The warmup iteration records the groups; the extra reset applies the
            # post-warmup offload decisions.
            run()
            FineGrainedActivationOffloadingInterface.reset()
            offloaded = PipelineOffloadManager.get_instance().offload_summary_bytes
            assert (
                offloaded.get(offloaded_group, 0) > 0
            ), f"nothing offloaded under group {offloaded_group!r}; summary: {dict(offloaded)}"
            assert set(offloaded) == {offloaded_group}, dict(offloaded)
            names = ["out", "grad_hidden", "grad_probs"] + [
                f"grad[{n}]" for n, _ in stack.named_parameters()
            ]
            ref = run()
            for i in range(1, 4):
                for name, a, b in zip(names, ref, run()):
                    assert bytes_equal(
                        a, b
                    ), f"TEGroupedMLP[offload, op_fuser={op_fuser}] replay {i}: {name} differs"
        finally:
            PipelineOffloadManager.reset_instance()

    @pytest.mark.launch_on_gb200
    @pytest.mark.skipif(not HAVE_TE, reason="the fused shared expert needs Transformer Engine")
    @pytest.mark.parametrize("fused", [False, True], ids=["unfused", "fused"])
    @pytest.mark.parametrize("interleave_size", [None, 32], ids=["canonical", "interleave32"])
    def test_fused_shared_expert_replays(
        self, monkeypatch, grouped_mlp_fusions, fused, interleave_size
    ):
        """Replay FusedSharedExpertMLP's grouped TE ops on either route TE's op fuser takes.

        Unfused, TE runs GroupedLinear, the scaled GLU (with one unit scale per row) and
        GroupedLinear in turn; fused, its fused grouped MLP, which ignores the scales. Output,
        input gradient and weight gradients must replay bit-exactly, and the route must be the
        one asked for. Both canonical and interleave32 weights run under MXFP8 on Blackwell.
        """
        from transformer_engine.pytorch.fp8 import FP8GlobalStateManager
        from transformer_engine.pytorch.ops.fused.grouped_mlp import GroupedMLP_CuTeGEMMGLU

        from megatron.core.extensions.transformer_engine import (
            TEColumnParallelLinear,
            TERowParallelLinear,
        )
        from megatron.core.transformer.mlp import MLPSubmodules

        available, reason = FP8GlobalStateManager.is_mxfp8_available()
        if not available:
            pytest.skip(reason)
        if fused and interleave_size is None:
            require_canonical_grouped_glu("mxfp8")
        if fused and not GroupedMLP_CuTeGEMMGLU.is_supported():
            pytest.skip(
                "TE's fused grouped MLP is not available: TE registers it at import, when "
                "NVTE_CUTEDSL_FUSED_GROUPED_MLP=1 is set"
            )
        if not fused:
            # TE's op fuser then runs GroupedLinear, the scaled GLU and GroupedLinear in turn.
            monkeypatch.setattr(
                GroupedMLP_CuTeGEMMGLU, "is_supported", classmethod(lambda cls: False)
            )
        self._init()
        seeded()
        config = TransformerConfig(
            num_layers=1,
            hidden_size=128,
            num_attention_heads=4,
            num_moe_experts=4,
            moe_router_topk=2,
            moe_token_dispatcher_type="alltoall",
            moe_shared_expert_intermediate_size=256,
            activation_func=F.silu,
            gated_linear_unit=True,
            bias_activation_fusion=False,
            add_bias_linear=False,
            bf16=True,
            params_dtype=torch.bfloat16,
            fp8="e4m3",
            fp8_recipe="mxfp8",
            use_grouped_gemm_for_shared_expert=True,
            moe_shared_expert_glu_interleave_size=interleave_size,
        )
        submodules = MLPSubmodules(
            linear_fc1=TEColumnParallelLinear, linear_fc2=TERowParallelLinear
        )
        with get_fp8_context(config, is_init=True):
            shared_expert = FusedSharedExpertMLP(
                config,
                submodules,
                gate=False,
                pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
            ).cuda()
        # 256 tokens, the fused ops' alignment.
        hidden_states = (
            torch.randn(256, 1, config.hidden_size, device="cuda", dtype=torch.bfloat16) * 4
        ).requires_grad_()
        assert_module_replays_bit_exact(
            _InQuantizationContext(shared_expert, config),
            (hidden_states,),
            grad_output=torch.randn_like(hidden_states),
            replays=3,
            contention=True,
            what=f"FusedSharedExpertMLP[fused={fused}, interleave={interleave_size}]",
        )
        (sequential,) = shared_expert._fused_grouped_swiglu_ops
        fused_ops = [
            op
            for fuser in sequential._module_groups
            for op, _ in fuser._forward_ops
            if isinstance(op, GroupedMLP_CuTeGEMMGLU)
        ]
        assert bool(fused_ops) is fused
        if fused:
            assert all(
                getattr(op, "_gate_then_up", False) == (interleave_size is None) for op in fused_ops
            )

    @pytest.mark.launch_on_gb200
    @pytest.mark.skipif(not HAVE_TE, reason="TE grouped MLP needs Transformer Engine")
    @pytest.mark.single_rank
    def test_te_op_fuser_bf16_override_replays_under_mxfp8(self, monkeypatch):
        """Replay the real BF16 TE ops selected inside an outer MXFP8 context."""
        from transformer_engine.pytorch.fp8 import FP8GlobalStateManager

        from megatron.core.enums import Fp8Recipe
        from megatron.core.extensions.transformer_engine import (
            TEQuantizationParams,
            TEQuantizationRecipe,
        )

        try:
            from transformer_engine.pytorch.ops.basic.grouped_linear import (
                is_op_fuser_grouped_tensor_path_supported,
            )
        except ImportError:
            pytest.skip("TE grouped-tensor operation fuser support is required")
        available, reason = FP8GlobalStateManager.is_mxfp8_available()
        if not available:
            pytest.skip(reason)
        if not is_op_fuser_grouped_tensor_path_supported(None, torch.bfloat16):
            pytest.skip("Native BF16 grouped GEMM needs supported hardware and cuBLASLt")
        self._init()
        seeded()
        if te_reads_legacy_grouped_env():
            monkeypatch.setenv("NVTE_CUTEDSL_FUSED_GROUPED_MLP", "1")
        config = _moe_config(
            hidden_size=256,
            ffn_hidden_size=512,
            num_moe_experts=4,
            use_cpu_initialization=False,
            gradient_accumulation_fusion=False,
            bias_activation_fusion=False,
            fp8="e4m3",
            fp8_recipe=Fp8Recipe.mxfp8,
            use_transformer_engine_op_fuser=True,
            moe_token_dispatcher_type="alltoall",
            moe_router_padding_for_quantization=True,
        )
        spec = get_gpt_layer_with_transformer_engine_spec(num_experts=4, moe_grouped_gemm=True)
        experts = (
            get_submodules(spec.submodules.mlp)
            .experts(
                num_local_experts=4,
                config=config,
                pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
            )
            .cuda()
        )
        for linear in (experts.linear_fc1, experts.linear_fc2):
            linear.te_quant_params = TEQuantizationParams(
                training_recipe=TEQuantizationRecipe(), evaluation_recipe=None
            )
        assert experts._with_fused_impl
        contexts = []
        make_ops = experts._make_fused_ops

        def make_ops_with_precision_probe():
            ops = make_ops()
            ops.register_forward_pre_hook(
                lambda _ops, _inputs: contexts.append(FP8GlobalStateManager.is_fp8_enabled())
            )
            return ops

        monkeypatch.setattr(experts, "_make_fused_ops", make_ops_with_precision_probe)
        splits = torch.tensor([256, 768, 0, 3072], device="cuda", dtype=torch.int64)
        hidden = torch.randn(4096, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        probs = torch.rand(4096, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        assert_module_replays_bit_exact(
            _InQuantizationContext(experts, config),
            (hidden, splits, probs),
            replays=3,
            contention=True,
            what="TE op fuser[BF16 override under MXFP8]",
        )
        assert experts._fused_ops is not None
        assert contexts == [False] * 3

    @pytest.mark.skipif(
        not hasattr(torch, "float8_e8m0fnu") or torch.cuda.get_device_capability()[0] < 10,
        reason="MXFP8 parameter storage needs Blackwell",
    )
    @pytest.mark.parametrize("backend", ["vllm", "cutlass", "trtllm"])
    @pytest.mark.single_rank
    def test_mxfp8_expert_weight_build_replays(self, backend):
        """Canonical and write-through routed expert stacks build bit-exactly."""
        from types import SimpleNamespace

        from megatron.core.inference.moe import InferenceGroupedGemmBackend
        from megatron.core.inference.moe.flashinfer_mxfp8 import (
            HAVE_FLASHINFER_CUTLASS_MXFP8,
            HAVE_FLASHINFER_ROUTED_MXFP8,
        )
        from megatron.core.inference.quantization.mxfp8_tensor import MXFP8Tensor
        from megatron.core.transformer.moe.experts import InferenceGroupedMLP

        if backend == "cutlass" and not HAVE_FLASHINFER_CUTLASS_MXFP8:
            pytest.skip("requires FlashInfer CUTLASS MXFP8")
        if backend == "trtllm" and not HAVE_FLASHINFER_ROUTED_MXFP8:
            pytest.skip("requires FlashInfer routed MXFP8")

        class GroupedMLPStub:
            _stack_mxfp8_linear_weight = InferenceGroupedMLP._stack_mxfp8_linear_weight

        seeded()
        weights = tuple(
            torch.randn(128, 128, device="cuda", dtype=torch.bfloat16) for _ in range(4)
        )

        def build_stacks(*bf16_weights):
            grouped = GroupedMLPStub()
            grouped.num_local_experts = 2
            grouped.inference_grouped_gemm_backend = InferenceGroupedGemmBackend.from_config(
                "vllm" if backend == "vllm" else "flashinfer"
            )
            grouped.config = SimpleNamespace(inference_flashinfer_backend=backend)
            grouped.linear_fc1 = SimpleNamespace()
            grouped.linear_fc2 = SimpleNamespace()
            for linear, offset in ((grouped.linear_fc1, 0), (grouped.linear_fc2, 2)):
                for expert in range(2):
                    setattr(
                        linear,
                        f"weight{expert}",
                        MXFP8Tensor.from_bf16(bf16_weights[offset + expert], backend="triton"),
                    )
            InferenceGroupedMLP._build_concatenated_mxfp8_weights(grouped)
            for linear_name, buf_name in InferenceGroupedMLP._EXPERT_WEIGHT_GROUPS:
                stack = getattr(grouped, buf_name)
                for i in range(grouped.num_local_experts):
                    weight = getattr(getattr(grouped, linear_name), f"weight{i}")
                    if backend == "trtllm":
                        assert weight.writeback is not None
                        assert weight.data.untyped_storage().nbytes() == weight.data.element_size()
                        assert (
                            weight.scale.untyped_storage().nbytes() == weight.scale.element_size()
                        )
                    else:
                        assert weight.data.data_ptr() == stack.data[i].data_ptr()
                        assert weight.scale.data_ptr() == stack.scale[i].data_ptr()
            return (
                grouped._fc1_weight.data.view(torch.uint8),
                grouped._fc1_weight.scale.view(torch.uint8),
                grouped._fc2_weight.data.view(torch.uint8),
                grouped._fc2_weight.scale.view(torch.uint8),
            )

        assert_replays_bit_exact(
            build_stacks, weights, backward=False, what=f"{backend} MXFP8 expert-weight build"
        )

    @pytest.mark.skipif(
        not hasattr(torch, "float8_e8m0fnu") or torch.cuda.get_device_capability()[0] < 10,
        reason="MXFP8 parameter storage needs Blackwell",
    )
    @pytest.mark.single_rank
    def test_mxfp8_training_stack_replays(self):
        """The training value pass re-quantizes TE MXFP8 weights bit-exactly on every forward.

        Unlike the load-time conversion generation uses, this runs every step, so a
        nondeterministic dequantize or quantize would move the logprobs between two
        identical forwards.
        """
        import transformer_engine.pytorch as te
        from transformer_engine.pytorch.tensor.mxfp8_tensor import MXFP8Quantizer

        from megatron.core.transformer.moe.training_matches_inference import mxfp8_training_stack

        seeded()
        quantizer = MXFP8Quantizer(te.DType.kFloat8E4M3, rowwise=True, columnwise=False)
        num_experts = 4
        module = torch.nn.Module()
        module.num_local_experts = num_experts
        module.linear_fc1 = torch.nn.Module()
        for expert in range(num_experts):
            weight = torch.randn(128, 256, device="cuda", dtype=torch.bfloat16)
            setattr(
                module.linear_fc1,
                f"weight{expert}",
                torch.nn.Parameter(quantizer(weight), requires_grad=False),
            )

        def build_stack(_unused):
            stack = mxfp8_training_stack(module, "linear_fc1", "triton")
            return stack.data.view(torch.uint8), stack.scale.view(torch.uint8)

        # The stack is derived from the module's parameters, not from an argument; the
        # placeholder keeps the harness's call convention.
        assert_replays_bit_exact(
            build_stack,
            (torch.zeros(1, device="cuda"),),
            backward=False,
            what="MXFP8 training-stack quantization",
        )

    @pytest.mark.parametrize("recipe", ["nvfp4-squared_relu", "nvfp4-swiglu"])
    @pytest.mark.single_rank
    def test_inference_kernel_value_pass_replays(self, recipe):
        """``moe_training_matches_inference``: value pass, recompute and backward replay.

        The value pass runs the FlashInfer kernel on weights requantized from the
        parameters and the backward comes from the TE recompute, so this covers both
        kernels and the switch between them in one fwd+bwd. NVFP4 only, whose BF16
        parameters take gradients. EP=1, so the replay harness needs no process group
        for training's all-to-all dispatcher.
        """
        from megatron.core.transformer.custom_layers.batch_invariant_kernels import (
            disable_batch_invariant_mode,
            enable_batch_invariant_mode,
        )
        from tests.unit_tests.inference.test_moe_training_matches_inference import (
            _build_layer,
            _config,
            _hidden,
            _skip_unless_supported,
        )

        if torch.cuda.get_device_capability()[0] != 10:
            pytest.skip("FlashInfer per-token NVFP4 MoE needs SM100/SM103")
        _skip_unless_supported(recipe)
        self._init(ep=1)
        enable_batch_invariant_mode(backend="te_native")
        try:
            seeded()
            config = _config(
                recipe,
                expert_model_parallel_size=1,
                inference_moe_token_dispatcher_type="nccl",
                moe_training_matches_inference=True,
            )
            layer = _build_layer(config)
            hidden = _hidden(config, seed=1, tokens=512).requires_grad_()
            with deterministic_algorithms(True):
                assert_module_replays_bit_exact(
                    layer, (hidden,), replays=3, contention=True, what=f"value pass[{recipe}]"
                )
        finally:
            disable_batch_invariant_mode()

    @pytest.mark.skipif(not HAVE_TE, reason="TE grouped MLP needs Transformer Engine")
    @pytest.mark.parametrize("op_fuser", [False, True], ids=["unfused", "op-fuser-mxfp8"])
    @pytest.mark.single_rank
    def test_te_grouped_mlp_tanh_clamp_replays_on_uneven_experts(self, op_fuser):
        """Squared ReLU with the tanh soft clamp: the unfused weighted_squared_relu_impl path, and
        the fused cuDNN srelu_tanh grouped GEMM (op fuser + MXFP8; SM100 and ScaledTanhSReLU)."""
        if op_fuser:
            if torch.cuda.get_device_capability()[0] < 10:
                pytest.skip("fused grouped MLP under MXFP8 needs SM100+")
            if not _te_supports_scaled_tanh_srelu():
                pytest.skip("installed TE has no ScaledTanhSReLU")
        self._init()
        seeded()
        config = _moe_config(
            hidden_size=2048,
            ffn_hidden_size=4096,
            gated_linear_unit=False,
            activation_func=squared_relu,
            bias_activation_fusion=False,
            use_fused_weighted_squared_relu=True,
            activation_func_tanh_clamp_scale=16.0,
            use_transformer_engine_op_fuser=op_fuser,
            **({"fp8": "e4m3", "fp8_recipe": "mxfp8"} if op_fuser else {}),
        )
        spec = get_gpt_layer_with_transformer_engine_spec(num_experts=8, moe_grouped_gemm=True)
        with get_fp8_context(config, is_init=True):
            experts = get_submodules(spec.submodules.mlp).experts(
                num_local_experts=8,
                config=config,
                pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
            )
        assert isinstance(experts, TEGroupedMLP)
        assert experts._with_fused_impl is op_fuser
        experts = experts.cuda()
        tokens_per_expert = torch.tensor([4096, 17, 0, 2048, 1, 8191, 33, 1998], dtype=torch.int64)
        rows = int(tokens_per_expert.sum())
        hidden = torch.randn(rows, 2048, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        probs = torch.rand(rows, device="cuda", requires_grad=True)
        module = _InQuantizationContext(experts, config) if op_fuser else experts
        assert_module_replays_bit_exact(
            module,
            (hidden, tokens_per_expert, probs),
            replays=3,
            contention=True,
            what=f"TEGroupedMLP[tanh clamp, {'op fuser' if op_fuser else 'unfused'}]",
        )

    @pytest.mark.launch_on_gb200
    @pytest.mark.skipif(not HAVE_TE, reason="TE grouped MLP needs Transformer Engine")
    @pytest.mark.single_rank
    def test_te_grouped_mlp_replays_under_quantized_precision_override(self, monkeypatch):
        """Fused ``TEGroupedMLP`` whose ``--te-precision-config-file`` override keeps the experts
        quantized but with a different recipe than the ambient autocast (MXFP8 experts under a
        global NVFP4 recipe). Forward and backward must use MXFP8 and replay bit-exactly under
        stream contention; the quantizer check guards against silently inheriting NVFP4.
        """
        if torch.cuda.get_device_capability()[0] < 10:
            pytest.skip("fused grouped MLP under MXFP8 / NVFP4 needs SM100+")
        import transformer_engine.pytorch as te
        from transformer_engine.common.recipe import NVFP4BlockScaling
        from transformer_engine.pytorch import MXFP8Quantizer
        from transformer_engine.pytorch.ops import GroupedLinear

        for probe in (te.is_mxfp8_available, te.is_nvfp4_available):
            available, reason = probe(return_reason=True)
            if not available:
                pytest.skip(reason)
        if te_reads_legacy_grouped_env():
            monkeypatch.setenv("NVTE_CUTEDSL_FUSED_GROUPED_MLP", "1")
        self._init()
        seeded()
        quant_recipe = RecipeConfig.from_config_dict(
            {
                "configs": {
                    "mxfp8": {
                        "transformer_engine_config_type": "TEQuantizationParams",
                        "training_recipe": {"fp8_quantization_recipe": "mxfp8"},
                    }
                },
                "matchers": {
                    "experts_mxfp8": {
                        "type": "glob",
                        "enabled": True,
                        "pattern": "*experts*",
                        "config": "mxfp8",
                    }
                },
            }
        )
        config = _moe_config(
            hidden_size=2048,
            ffn_hidden_size=4096,
            gated_linear_unit=False,
            activation_func=squared_relu,
            bias_activation_fusion=False,
            use_fused_weighted_squared_relu=True,
            use_transformer_engine_op_fuser=True,
            use_cpu_initialization=False,
            quant_recipe=quant_recipe,
        )
        spec = get_gpt_layer_with_transformer_engine_spec(num_experts=8, moe_grouped_gemm=True)
        # Keep BF16 parameter storage; the wrapper below supplies the outer NVFP4 context.
        # Resolve the MXFP8 override by the experts' module path.
        experts = get_submodules(spec.submodules.mlp).experts(
            num_local_experts=8,
            config=config,
            pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
            name="mlp.experts",
        )
        assert isinstance(experts, TEGroupedMLP)
        assert experts._with_fused_impl, "a quantized override must keep fusion"
        assert experts.linear_fc1.te_quant_params is not None
        assert experts.linear_fc1.te_quant_params == experts.linear_fc2.te_quant_params
        experts = experts.cuda()
        tokens_per_expert = torch.tensor([4096, 17, 0, 2048, 1, 8191, 33, 1998], dtype=torch.int64)
        rows = int(tokens_per_expert.sum())
        hidden = torch.randn(rows, 2048, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        probs = torch.rand(rows, device="cuda", requires_grad=True)

        class _InNVFP4Autocast(torch.nn.Module):
            def __init__(self, module) -> None:
                super().__init__()
                self.module = module

            def forward(self, *args):
                with te.fp8_autocast(enabled=True, fp8_recipe=NVFP4BlockScaling()):
                    return self.module(*args)

        assert_module_replays_bit_exact(
            _InNVFP4Autocast(experts),
            (hidden, tokens_per_expert, probs),
            replays=3,
            contention=True,
            what="TEGroupedMLP[op fuser, MXFP8 override under NVFP4 autocast]",
        )
        # The grouped GEMMs quantized with the module's MXFP8 recipe, not the ambient NVFP4 one.
        # Without the CuTeDSL kernel TE runs the same ops unfused, so walk both op layouts.
        (sequential,) = experts._fused_ops
        grouped_linears = [
            basic
            for op, _ in sequential._module_groups[0]._forward_ops
            for basic in getattr(op, "basic_ops", [op])
            if isinstance(basic, GroupedLinear)
        ]
        assert len(grouped_linears) == 2, grouped_linears
        for fc in grouped_linears:
            assert isinstance(fc.get_quantizer("forward", 1), MXFP8Quantizer)

    @pytest.mark.single_rank
    def test_sequential_mlp_replays_on_uneven_experts(self):
        self._init()
        seeded()
        config = _moe_config(hidden_size=2048, ffn_hidden_size=4096, moe_grouped_gemm=False)
        submodules = get_gpt_layer_local_submodules(num_experts=8, moe_grouped_gemm=False)
        experts = get_submodules(submodules.mlp).experts(
            num_local_experts=8,
            config=config,
            pg_collection=ProcessGroupCollection.use_mpu_process_groups(),
        )
        assert isinstance(experts, SequentialMLP)
        experts = experts.cuda()
        tokens_per_expert = torch.tensor([4096, 17, 0, 2048, 1, 8191, 33, 1998], dtype=torch.int64)
        rows = int(tokens_per_expert.sum())
        hidden = torch.randn(rows, 2048, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        probs = torch.rand(rows, device="cuda", requires_grad=True)
        assert_module_replays_bit_exact(
            experts,
            (hidden, tokens_per_expert, probs),
            replays=3,
            contention=True,
            what="SequentialMLP",
        )

    @pytest.mark.parametrize(
        "dispatcher,ep,extra",
        [
            # EP=1 cases need one rank; the EP=2 cases below need several.
            pytest.param("allgather", 1, {}, marks=pytest.mark.single_rank),
            pytest.param("alltoall", 1, {}, marks=pytest.mark.single_rank),
            pytest.param(
                "alltoall",
                1,
                {"moe_shared_expert_intermediate_size": 2048},
                id="alltoall-native-shared-expert",
                marks=pytest.mark.single_rank,
            ),
            pytest.param(
                "alltoall",
                1,
                {
                    "moe_num_hash_layers": 1,
                    "hash_moe_vocab_size": 128,
                    "moe_router_score_function": "sigmoid",
                    "moe_router_load_balancing_type": "none",
                    "moe_aux_loss_coeff": 0.0,
                },
                id="alltoall-hash",
                marks=pytest.mark.single_rank,
            ),
            pytest.param(
                "alltoall",
                1,
                {"moe_expert_capacity_factor": 0.5, "moe_pad_expert_input_to_capacity": True},
                marks=pytest.mark.single_rank,
            ),
            pytest.param("alltoall", 2, {"moe_permute_fusion": HAVE_TE_PERMUTE}, id="alltoall-ep2"),
            # DeepEP v1 is deprecated but still runs; keep this replay until its code is removed.
            pytest.param(
                "flex",
                2,
                {"moe_flex_dispatcher_backend": "deepep"},
                id="flex-deepep-ep2",
                marks=pytest.mark.skipif(not HAVE_DEEP_EP, reason="DeepEP not installed"),
            ),
            pytest.param(
                "flex",
                2,
                {"moe_flex_dispatcher_backend": "deepepv2"},
                id="flex-deepepv2-ep2",
                marks=pytest.mark.skipif(not HAVE_DEEP_EP_V2, reason="DeepEP v2 not installed"),
            ),
        ],
    )
    def test_moe_layer_replays(self, dispatcher, ep, extra):
        if Utils.world_size % ep != 0 or (ep > 1 and Utils.world_size < ep):
            pytest.skip(f"needs a world size divisible by EP={ep}")
        self._init(ep=ep)
        seeded()
        config = _moe_config(
            moe_token_dispatcher_type=dispatcher, expert_model_parallel_size=ep, **extra
        )
        if not HAVE_TE:
            config.moe_grouped_gemm = False
            mlp_spec = get_gpt_layer_local_submodules(num_experts=8, moe_grouped_gemm=False).mlp
        else:
            mlp_spec = get_gpt_layer_with_transformer_engine_spec(
                num_experts=8, moe_grouped_gemm=True
            ).submodules.mlp
        layer = MoELayer(
            config,
            get_submodules(mlp_spec),
            hash_moe_layer_threshold=1 if config.moe_num_hash_layers else None,
        ).cuda()
        layer.set_layer_number(0)
        hidden = torch.randn(2048, 2, 1024, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        inputs = (hidden,)
        if config.moe_num_hash_layers:
            assert layer.router.is_hash_layer
            input_ids = torch.arange(4096, device="cuda").view(2, 2048) % config.hash_moe_vocab_size
            inputs = {"hidden_states": hidden, "input_ids": input_ids}
        with deterministic_algorithms(True):
            prev_fill = torch.utils.deterministic.fill_uninitialized_memory
            try:
                if extra.get("moe_flex_dispatcher_backend") in ("deepep", "deepepv2"):
                    # PyTorch memory-fill kernels can race with DeepEP communication.
                    torch.utils.deterministic.fill_uninitialized_memory = False
                assert_module_replays_bit_exact(
                    layer,
                    inputs,
                    replays=3,
                    contention=True,
                    what=f"MoELayer[{dispatcher}, ep={ep}]",
                )
            finally:
                torch.utils.deterministic.fill_uninitialized_memory = prev_fill

    @pytest.mark.skipif(not HAVE_TE, reason="the HybridEP layer builds TE grouped experts")
    @pytest.mark.parametrize(
        "fused_residual", [False, True], ids=["local_combine", "fused_residual"]
    )
    @pytest.mark.single_rank
    def test_moe_layer_hybridep_ep1_local_combine_replays(self, fused_residual):
        """A MoELayer on the EP=1 HybridEP flex dispatcher with moe_hybridep_ep1_local_combine
        (and moe_hybridep_ep1_fused_residual_add, the residual passed to ``forward``) replays its
        output, input, residual and parameter gradients bit-exactly under contention."""
        from megatron.core.transformer.moe import fused_a2a

        if not fused_a2a.HAVE_HYBRIDEP or not fused_a2a.HAVE_TE_MOE_UNPERMUTE_RESIDUAL:
            pytest.skip("needs HybridEP and TE's moe_unpermute with a residual")
        if not te_ext._TE_GROUPED_LINEAR_SUPPORTS_GROUPED_TENSOR:
            pytest.skip("the HybridEP rank capacity needs TE GroupedLinear's use_grouped_tensor")
        self._init()
        seeded()
        config = _moe_config(
            moe_token_dispatcher_type="flex",
            moe_flex_dispatcher_backend="hybridep",
            moe_hybridep_routing_map_mode="indices",
            # HybridEP's static rank capacity needs the grouped-tensor (or op-fuser) experts.
            moe_expert_rank_capacity_factor=1.2,
            moe_use_grouped_tensor=True,
            moe_hybridep_ep1_local_combine=True,
            moe_hybridep_ep1_fused_residual_add=fused_residual,
            hidden_dropout=0.0,
        )
        mlp_spec = get_gpt_layer_with_transformer_engine_spec(
            num_experts=8, moe_grouped_gemm=True
        ).submodules.mlp
        layer = MoELayer(config, get_submodules(mlp_spec)).cuda()
        layer.set_layer_number(0)
        hidden = torch.randn(2048, 2, 1024, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        inputs = {"hidden_states": hidden}
        if fused_residual:
            residual = torch.randn(2048, 2, 1024, device="cuda", dtype=torch.bfloat16)
            inputs["residual"] = residual.requires_grad_(True)
        prev_fill = torch.utils.deterministic.fill_uninitialized_memory
        try:
            with deterministic_algorithms(True):
                # PyTorch memory-fill kernels can race with HybridEP's kernels.
                torch.utils.deterministic.fill_uninitialized_memory = False
                assert_module_replays_bit_exact(
                    layer,
                    inputs,
                    replays=3,
                    contention=True,
                    what=f"MoELayer[flex-hybridep EP=1 local combine, {fused_residual=}]",
                )
            assert layer.token_dispatcher._comm_manager.local_combine
            assert layer.supports_fused_residual_add() == fused_residual
        finally:
            torch.utils.deterministic.fill_uninitialized_memory = prev_fill
            fused_a2a.reset_hybrid_ep_buffer()

    @pytest.mark.skipif(not HAVE_TE, reason="the HybridEP layer builds TE grouped experts")
    @pytest.mark.parametrize(
        "fused_residual", [False, True], ids=["local_combine", "fused_residual"]
    )
    @pytest.mark.single_rank
    def test_moe_layer_hybridep_ep1_padded_expert_width_replays(self, fused_residual):
        """A MoELayer whose experts are built at padded widths (moe_expert_width_pad_multiple,
        960 -> 1024) behind the EP=1 HybridEP padded dispatch and local combine replays its
        output, input, residual and parameter gradients bit-exactly under contention."""
        from megatron.core.transformer.moe import fused_a2a

        if not fused_a2a.HAVE_HYBRIDEP or not fused_a2a.HAVE_TE_MOE_UNPERMUTE_RESIDUAL:
            pytest.skip("needs HybridEP and TE's moe_unpermute with a residual")
        if not te_ext._TE_GROUPED_LINEAR_SUPPORTS_GROUPED_TENSOR:
            pytest.skip("the HybridEP rank capacity needs TE GroupedLinear's use_grouped_tensor")
        self._init()
        seeded()
        config = _moe_config(
            hidden_size=960,
            ffn_hidden_size=960,
            moe_ffn_hidden_size=960,
            moe_token_dispatcher_type="flex",
            moe_flex_dispatcher_backend="hybridep",
            moe_hybridep_routing_map_mode="indices",
            moe_expert_rank_capacity_factor=1.2,
            moe_use_grouped_tensor=True,
            moe_hybridep_ep1_local_combine=True,
            moe_hybridep_ep1_fused_residual_add=fused_residual,
            moe_expert_width_pad_multiple=128,
            hidden_dropout=0.0,
        )
        mlp_spec = get_gpt_layer_with_transformer_engine_spec(
            num_experts=8, moe_grouped_gemm=True
        ).submodules.mlp
        layer = MoELayer(config, get_submodules(mlp_spec)).cuda()
        layer.set_layer_number(0)
        assert layer.experts.expert_hidden_size == layer.experts.expert_ffn_hidden_size == 1024
        hidden = torch.randn(2048, 2, 960, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        inputs = {"hidden_states": hidden}
        if fused_residual:
            residual = torch.randn(2048, 2, 960, device="cuda", dtype=torch.bfloat16)
            inputs["residual"] = residual.requires_grad_(True)
        padded_dispatches = []
        padded_fn = fused_a2a.HybridEPLocalPaddedDispatch.apply

        def counting(*args):
            padded_dispatches.append(1)
            return padded_fn(*args)

        prev_fill = torch.utils.deterministic.fill_uninitialized_memory
        fused_a2a.HybridEPLocalPaddedDispatch.apply = counting
        try:
            with deterministic_algorithms(True):
                # PyTorch memory-fill kernels can race with HybridEP's kernels.
                torch.utils.deterministic.fill_uninitialized_memory = False
                assert_module_replays_bit_exact(
                    layer,
                    inputs,
                    replays=3,
                    contention=True,
                    what=f"MoELayer[EP=1 HybridEP padded expert width, {fused_residual=}]",
                )
            assert padded_dispatches, "the padded dispatch did not engage"
        finally:
            fused_a2a.HybridEPLocalPaddedDispatch.apply = padded_fn
            torch.utils.deterministic.fill_uninitialized_memory = prev_fill
            fused_a2a.reset_hybrid_ep_buffer()

    @pytest.mark.parametrize("recompute", [False, True], ids=["no_recompute", "moe_recompute"])
    @pytest.mark.single_rank
    def test_moe_layer_replay_topk_idx_replays(self, recompute):
        """Routing replay through ``MoELayer.forward(replay_topk_idx=...)``, which chunked MLPs
        pass per chunk and a selective ``"moe"`` recompute replays again, replays bit-exactly
        and matches replaying the same indices as the micro-batch's target."""
        self._init()
        seeded()
        config = _moe_config(
            moe_token_dispatcher_type="alltoall",
            moe_enable_routing_replay=True,
            **(
                {"recompute_granularity": "selective", "recompute_modules": ["moe"]}
                if recompute
                else {}
            ),
        )
        if not HAVE_TE:
            config.moe_grouped_gemm = False
            mlp_spec = get_gpt_layer_local_submodules(num_experts=8, moe_grouped_gemm=False).mlp
        else:
            mlp_spec = get_gpt_layer_with_transformer_engine_spec(
                num_experts=8, moe_grouped_gemm=True
            ).submodules.mlp
        layer = MoELayer(config, get_submodules(mlp_spec)).cuda().train()
        layer.set_layer_number(0)
        assert layer.moe_layer_recompute is recompute
        replay = layer.router.router_replay
        hidden = torch.randn(2048, 2, 1024, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        # Distinct experts per token, deliberately unlike the router's own choice.
        topk_idx = torch.rand(4096, 8, device="cuda").argsort(dim=-1)[:, :2]
        try:
            # Recompute replays under REPLAY_FORWARD too, so the target path needs no pop.
            replay.set_router_replay_action(RouterReplayAction.REPLAY_FORWARD)
            with deterministic_algorithms(True):
                outputs, grads = assert_module_replays_bit_exact(
                    layer,
                    {"hidden_states": hidden, "replay_topk_idx": topk_idx},
                    replays=3,
                    contention=True,
                    what=f"MoELayer[replay_topk_idx, recompute={recompute}]",
                )
                assert replay.call_topk_idx is None
                replay.set_target_indices(topk_idx)
                ref_outputs, ref_grads = assert_module_replays_bit_exact(
                    layer,
                    {"hidden_states": hidden},
                    replays=2,
                    what=f"MoELayer[target_topk_idx, recompute={recompute}]",
                )
        finally:
            replay.clear_indices()
            replay.clear_router_replay_action()
            RouterReplay.global_router_replay_instances.remove(replay)
        for reference, current in ((ref_outputs, outputs), (ref_grads, grads)):
            assert reference.keys() == current.keys()
            for name in reference:
                assert bytes_equal(reference[name], current[name]), name
        moe_utils.get_moe_metrics_tracker().clear()

    @pytest.mark.single_rank
    def test_moe_layer_separate_reads_replay(self):
        """``MoELayer.forward(router_input=..., shared_expert_input=...)``, which
        ``moe_fuse_input_grad`` uses to give each reader its own view of the pre-MLP norm
        output, replays bit-exactly, and its output is bit-equal to one shared input."""
        self._init()
        seeded()
        config = _moe_config(
            moe_token_dispatcher_type="alltoall", moe_shared_expert_intermediate_size=2048
        )
        if not HAVE_TE:
            config.moe_grouped_gemm = False
            mlp_spec = get_gpt_layer_local_submodules(num_experts=8, moe_grouped_gemm=False).mlp
        else:
            mlp_spec = get_gpt_layer_with_transformer_engine_spec(
                num_experts=8, moe_grouped_gemm=True
            ).submodules.mlp
        layer = MoELayer(config, get_submodules(mlp_spec)).cuda().train()
        layer.set_layer_number(0)
        hidden = torch.randn(2048, 2, 1024, device="cuda", dtype=torch.bfloat16)
        reads = [hidden.clone().requires_grad_(True) for _ in range(3)]
        with deterministic_algorithms(True):
            seeded(7)  # the same RNG state for both runs
            outputs, grads = assert_module_replays_bit_exact(
                layer,
                {
                    "hidden_states": reads[0],
                    "router_input": reads[1],
                    "shared_expert_input": reads[2],
                },
                replays=3,
                contention=True,
                what="MoELayer[separate reads]",
            )
            seeded(7)
            ref_outputs, _ = assert_module_replays_bit_exact(
                layer,
                {"hidden_states": hidden.clone().requires_grad_(True)},
                replays=2,
                what="MoELayer[one input]",
            )
        assert outputs.keys() == ref_outputs.keys()
        for name in outputs:
            assert bytes_equal(outputs[name], ref_outputs[name]), name
        assert all(g is not None for g in grads.values())
        moe_utils.get_moe_metrics_tracker().clear()

    @pytest.mark.single_rank
    def test_alltoall_dispatcher_releases_router_probs_after_forward(self):
        """combine_preprocess drops ``self.probs`` so it does not pin the recompute graph.

        The all-to-all dispatcher sets ``self.probs`` during dispatch and clears it at the end
        of ``combine_preprocess`` (the last consumer of router probs). After a forward pass the
        reference must be gone, otherwise the recomputed MoE forward graph is retained until the
        next iteration.
        """
        self._init(ep=1)
        seeded()
        config = _moe_config(moe_token_dispatcher_type="alltoall", expert_model_parallel_size=1)
        if not HAVE_TE:
            config.moe_grouped_gemm = False
            mlp_spec = get_gpt_layer_local_submodules(num_experts=8, moe_grouped_gemm=False).mlp
        else:
            mlp_spec = get_gpt_layer_with_transformer_engine_spec(
                num_experts=8, moe_grouped_gemm=True
            ).submodules.mlp
        layer = MoELayer(config, get_submodules(mlp_spec)).cuda()
        layer.set_layer_number(0)
        hidden = torch.randn(2048, 2, 1024, device="cuda", dtype=torch.bfloat16)
        with deterministic_algorithms(True):
            layer(hidden)
        assert layer.token_dispatcher.probs is None

    @pytest.mark.skipif(not HAVE_TE, reason="MOK layers build TE grouped experts")
    @pytest.mark.single_rank
    def test_megakernel_padding_routes_replay(self, monkeypatch):
        """The megakernel branch of ``MoELayer`` passes the layer's padding mask to the backend,
        whose MOK route compaction gives padding tokens no routes.

        The compacted routes, the layer output and the gradients of the hidden states and of the
        router probs, through the compaction, replay bit-exactly under side-stream contention, and
        they equal the reference semantics (``drop_padding_routes`` before an unmasked compaction)
        bit for bit.
        """
        self._init()
        seeded()
        batch_size, seq_length = 4, 1024
        layer, backend = _megakernel_moe_layer(monkeypatch)
        routing_map, probs = _routing(num_tokens=batch_size * seq_length)
        router_outputs = []
        monkeypatch.setattr(layer.router, "forward", lambda *args, **kwargs: router_outputs[-1])

        def megakernel_moe(hidden_states, probs, routing_map, padding_mask):
            router_outputs.append((probs, routing_map))
            output, bias = layer(hidden_states, padding_mask=padding_mask)
            assert bias is None
            return (output, *backend.routes)

        hidden = torch.randn(
            seq_length,
            batch_size,
            layer.config.hidden_size,
            device="cuda",
            dtype=torch.bfloat16,
            requires_grad=True,
        )
        padding_mask = _padding_mask("right", batch_size, seq_length)
        inputs = {
            "hidden_states": hidden,
            "probs": probs.requires_grad_(),
            "routing_map": routing_map,
            "padding_mask": padding_mask,
        }
        upstream = {"out[0]": torch.randn_like(hidden)}
        outputs, grads = assert_replays_bit_exact(
            megakernel_moe,
            inputs,
            grad_outputs=upstream,
            replays=3,
            contention=True,
            what="MoELayer[megakernel stand-in, padding mask]",
        )

        # Tokens flatten sequence-first: token s * batch_size + b is padding_mask[b, s]. Padding
        # tokens keep no routes, the other tokens keep all of theirs.
        padded = padding_mask.t().reshape(-1)
        indices = outputs["out[2]"]
        assert (indices[padded] == -1).all() and (indices[~padded] >= 0).all()
        backend.reference = True
        expected_outputs, expected_grads = run_once(megakernel_moe, inputs, upstream)
        assert outputs.keys() == expected_outputs.keys()
        assert grads.keys() == expected_grads.keys() == {"in.hidden_states", "in.probs"}
        for name, expected in (*expected_outputs.items(), *expected_grads.items()):
            actual = outputs[name] if name in outputs else grads[name]
            assert bytes_equal(actual, expected), f"{name} differs from drop_padding_routes"

    @pytest.mark.skipif(not HAVE_TE, reason="MOK layers build TE grouped experts")
    @pytest.mark.single_rank
    def test_megakernel_padding_routes_graph_replay(self, monkeypatch):
        """A CUDA graph of the megakernel branch applies whatever mask its static buffer holds.

        In the TE graph of a megakernel MoE layer (``cuda_graph_modules`` containing ``moe``),
        the padding mask is a static buffer: all padding during the warm-up, then each
        microbatch's mask, copied in before its replay. The compacted routes, the layer output
        and the gradients of the hidden states and of the router probs must match eager bit for
        bit on every replay.
        """
        self._init()
        seeded()
        batch_size, seq_length = 4, 1024
        layer, backend = _megakernel_moe_layer(monkeypatch)
        routing_map, probs = _routing(num_tokens=batch_size * seq_length)
        probs.requires_grad_()
        monkeypatch.setattr(layer.router, "forward", lambda *args, **kwargs: (probs, routing_map))
        hidden = torch.randn(
            seq_length,
            batch_size,
            layer.config.hidden_size,
            device="cuda",
            dtype=torch.bfloat16,
            requires_grad=True,
        )
        upstream = torch.randn_like(hidden)
        static_mask = _padding_mask("all", batch_size, seq_length)

        def run():
            output, _ = layer(hidden, padding_mask=static_mask)
            hidden_grad, probs_grad = torch.autograd.grad(output, (hidden, probs), upstream)
            return (output.detach(), *backend.routes, hidden_grad, probs_grad)

        # As TE does, run the warm-up eagerly on the static inputs before the capture.
        side_stream = torch.cuda.Stream()
        side_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side_stream):
            run()
        torch.cuda.current_stream().wait_stream(side_stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = run()

        names = ("output", "route weights", "route indices", "hidden gradient", "probs gradient")
        for pattern in ("all", "right", "none", "random", "right"):
            static_mask.copy_(_padding_mask(pattern, batch_size, seq_length))
            expected = run()
            for replay in range(2):
                graph.replay()
                torch.cuda.synchronize()
                for name, actual, reference in zip(names, captured, expected):
                    assert bytes_equal(
                        actual, reference
                    ), f"{name} of graph replay {replay} with {pattern} padding differs from eager"


@pytest.mark.parametrize("collective", ["ordered", "multimem"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.single_rank
def test_batch_invariant_unpermute_replays(monkeypatch, collective, dtype):
    """The fused batch-invariant unpermute (``probs=None``) and its backward replay bit-exactly."""
    if not batch_invariant.HAVE_TRITON:
        pytest.skip("requires Triton")
    seeded()
    monkeypatch.setattr(batch_invariant, "get_batch_invariant_collective", lambda: collective)
    monkeypatch.setattr(parallel_state, "get_expert_model_parallel_world_size", lambda: 2)
    num_tokens, hidden = 4096, 520
    rows = torch.randn(2 * num_tokens, hidden, device="cuda", dtype=dtype, requires_grad=True)
    # Two experts on two EP ranks, one slot each: every token sums one row per rank.
    inverse_map = torch.stack(
        (
            torch.arange(2 * num_tokens, device="cuda").view(2, num_tokens).T,
            torch.tensor([0, 1], device="cuda").expand(num_tokens, 2),
        )
    )
    grad = torch.randn(num_tokens, hidden, device="cuda", dtype=dtype)
    grad.view(-1)[::7] = -0.0

    def combine(x):
        return batch_invariant.unpermute(
            x, torch.Size((num_tokens, hidden)), probs=None, num_experts=2, inverse_map=inverse_map
        )

    assert_replays_bit_exact(
        combine,
        (rows,),
        replays=3,
        contention=True,
        grad_outputs={"out": grad},
        what=f"batch-invariant unpermute[{collective=}, {dtype=}]",
    )


@pytest.mark.parametrize("weighted", [False, True], ids=["unweighted", "weighted"])
@pytest.mark.single_rank
def test_ep_invariant_tree_replays(weighted):
    """moe_ep_invariant_combine's training tree (forward, row and probability gradients)
    replays bit-exactly, with missing routes and three-expert leaves (96 experts)."""
    from megatron.core.transformer.moe import ep_invariant_combine as eic

    seeded()
    tokens, experts, topk, hidden = 4096, 96, 6, 256
    cols = torch.rand(tokens, experts, device="cuda").topk(topk, 1).indices
    slot_rows = torch.arange(tokens * topk, device="cuda").view(tokens, topk)
    slot_rows[::5, 0] = -1
    rows = torch.randn(
        tokens * topk, hidden, device="cuda", dtype=torch.bfloat16, requires_grad=True
    )
    if weighted:
        probs = torch.rand(tokens, experts, device="cuda", requires_grad=True)
        fn, inputs = (lambda r, p: eic.tree_combine(r, slot_rows, cols, experts, p)), (rows, probs)
    else:
        fn, inputs = (lambda r: eic.tree_combine(r, slot_rows, cols, experts)), (rows,)
    assert_replays_bit_exact(
        fn, inputs, replays=3, contention=True, what=f"EP-invariant tree, weighted={weighted}"
    )


def _ep1_hybridep_handle_maps(num_tokens, num_experts, topk, budget, pad_multiple=128):
    """Maps of a single-rank HybridEP dispatch: token ``t`` is dense row ``t``, routed tokens are
    flagged in ``rdma_to_attn_map``, and ``dense_to_expert_map[t, e]`` is the permuted row of the
    route (expert segments padded to ``pad_multiple``; -1 if not routed or over the budget). One
    token in 64 is routed nowhere and one route in 16 is dropped."""
    scores = torch.rand(num_tokens, num_experts, device="cuda")
    routing_map = torch.zeros(num_tokens, num_experts, dtype=torch.bool, device="cuda")
    routing_map.scatter_(1, scores.argsort(dim=1)[:, :topk], True)
    routing_map &= torch.rand(num_tokens, num_experts, device="cuda") >= 1 / 16
    routing_map[::64] = False
    position = routing_map.int().cumsum(0) - 1
    counts = routing_map.sum(0)
    padded = (counts + pad_multiple - 1) // pad_multiple * pad_multiple
    offsets = padded.cumsum(0) - padded
    rows = offsets[None, :] + position
    dense_to_expert = torch.where(routing_map & (rows < budget), rows, -1).int()
    routed = routing_map.any(1)
    tokens = torch.arange(num_tokens, device="cuda", dtype=torch.int32)
    sparse_to_dense = torch.where(routed, tokens, -1).view(num_tokens, 1)
    # int64, like HybridEP's padded_tokens_per_expert (TE splits_to_offsets requires it).
    tokens_per_expert = (padded.cumsum(0).clamp(max=budget) - offsets.clamp(max=budget)).long()
    return sparse_to_dense, routed, dense_to_expert.contiguous(), tokens_per_expert


def _defined_row_id_map(row_id_map, num_experts):
    """``row_id_map`` with the entries the kernel leaves unset (past each token's count) at -1."""
    count = row_id_map[:, 2 * num_experts : 2 * num_experts + 1]
    slot = torch.arange(num_experts, device=row_id_map.device)[None, :]
    defined = torch.cat([slot < count, slot < count, torch.ones_like(count, dtype=torch.bool)], 1)
    return torch.where(defined, row_id_map, -1)


@pytest.mark.single_rank
def test_hybridep_local_row_id_map_and_combine_probs_replay():
    """The EP=1 local HybridEP combine's Triton kernels (``fused_hybridep_local_combine.py``):
    the TE ``row_id_map`` and the gathered combine probabilities replay bit-exactly under
    contention and match a torch reference (ascending local expert order, +0 for -0)."""
    from megatron.core.fusions.fused_hybridep_local_combine import (
        fused_hybridep_local_combine_probs,
        fused_hybridep_local_row_id_map,
    )

    seeded()
    num_tokens, num_experts, topk, budget = 16384, 32, 4, 16384 * 4
    sparse_to_dense, routed, dense_to_expert, _ = _ep1_hybridep_handle_maps(
        num_tokens, num_experts, topk, budget
    )
    permuted_probs = torch.rand(budget, device="cuda")
    permuted_probs[::3] = -0.0

    def kernels(permuted_probs):
        row_id_map = fused_hybridep_local_row_id_map(
            sparse_to_dense, routed, dense_to_expert, num_tokens
        )
        probs = fused_hybridep_local_combine_probs(
            permuted_probs, sparse_to_dense, routed, dense_to_expert, num_tokens
        )
        return _defined_row_id_map(row_id_map, num_experts), probs

    out, _ = assert_replays_bit_exact(
        kernels,
        (permuted_probs,),
        replays=3,
        backward=False,
        contention=True,
        what="HybridEP EP=1 local row_id_map / combine probs",
    )
    sources = torch.where(routed[:, None], dense_to_expert, -1)
    active = sources >= 0
    # Stable sort: the routed experts first, in ascending expert order.
    order = torch.sort((~active).int(), dim=1, stable=True).indices.int()
    count = active.sum(1, keepdim=True).int()
    expected_map = torch.cat([sources.gather(1, order.long()), order, count], 1)
    expected_probs = torch.where(
        active, permuted_probs[sources.clamp(min=0).long()] + 0.0, torch.zeros(())
    )
    assert bytes_equal(out["out[0]"], _defined_row_id_map(expected_map, num_experts))
    assert bytes_equal(out["out[1]"], expected_probs)


@pytest.mark.single_rank
def test_hybridep_local_row_to_token_replay():
    """The EP=1 quantized dispatch's row-to-token kernel (``fused_hybridep_row_to_token.py``)
    replays bit-exactly under contention and matches its torch reference, with padding rows and
    routes dropped over the budget."""
    from megatron.core.fusions.fused_hybridep_row_to_token import (
        _row_to_token_torch,
        hybridep_local_row_to_token,
    )

    seeded()
    num_tokens, num_experts, topk = 16384, 32, 4
    budget = num_tokens * topk * 9 // 10
    sparse_to_dense, _, dense_to_expert, _ = _ep1_hybridep_handle_maps(
        num_tokens, num_experts, topk, budget
    )
    probs = torch.rand(num_tokens, num_experts, device="cuda")

    def row_to_token(probs):
        return hybridep_local_row_to_token(
            sparse_to_dense, dense_to_expert, probs, num_tokens, budget
        )

    out, _ = assert_replays_bit_exact(
        row_to_token,
        (probs,),
        replays=3,
        backward=False,
        contention=True,
        what="HybridEP EP=1 row_to_token",
    )
    with deterministic_algorithms(True):
        rows_ref, probs_ref = _row_to_token_torch(
            sparse_to_dense, dense_to_expert, probs, num_tokens, budget
        )
    assert bytes_equal(out["out[0]"], rows_ref)
    assert bytes_equal(out["out[1]"], probs_ref)


@pytest.mark.single_rank
def test_hybridep_local_gather_rows_padded_replay():
    """The EP=1 padded dispatch's row gather (``hybridep_local_gather_rows``,
    moe_expert_width_pad_multiple) replays bit-exactly under contention and matches its torch
    reference: strided source rows, zero padding columns and zero rows for -1 and out-of-range
    tokens."""
    from megatron.core.fusions.fused_hybridep_row_to_token import (
        _gather_rows_padded_torch,
        hybridep_local_gather_rows,
    )

    seeded()
    num_tokens, hidden, out_width, num_rows = 4096, 2880, 2944, 12288
    wide = torch.randn(num_tokens, out_width, device="cuda", dtype=torch.bfloat16)
    src = wide[:, :hidden]
    row_to_token = torch.randint(-1, num_tokens + 2, (num_rows,), device="cuda")
    row_to_token = row_to_token.to(torch.int32)

    def gather(src):
        return hybridep_local_gather_rows(src, row_to_token, out_width)

    out, _ = assert_replays_bit_exact(
        gather,
        (src,),
        replays=3,
        backward=False,
        contention=True,
        what="HybridEP EP=1 padded row gather",
    )
    with deterministic_algorithms(True):
        ref = _gather_rows_padded_torch(src, row_to_token, out_width)
    assert bytes_equal(out["out"], ref)


@pytest.mark.parametrize("residual", [False, True], ids=["combine", "combine_residual"])
@pytest.mark.single_rank
def test_hybridep_local_combine_replays(residual):
    """``fused_a2a.hybrid_ep_local_combine`` (TE's mask-map unpermute in HybridEP's order, with
    the MLP residual added in the same kernel for moe_hybridep_ep1_fused_residual_add): the
    combined rows and probabilities and the gradients of the rows and of the residual replay
    bit-exactly under contention.

    The replayed input is the routed rows only, placed into a fresh zero-filled permuted buffer:
    TE's mask-map unpermute backward (``torch.empty``, no ``pad_offsets``) writes only the rows a
    token maps to, so the padding and over-budget rows of a gradient taken through it are
    undefined. Megatron never takes that gradient: ``HybridEPCombine.backward`` runs HybridEP's
    dispatch (which zeroes the padding rows) or the ``row_to_token`` quantize instead."""
    from megatron.core.fusions.fused_hybridep_local_combine import fused_hybridep_local_row_id_map
    from megatron.core.transformer.moe import fused_a2a

    if not fused_a2a.HAVE_TE_MOE_UNPERMUTE:
        pytest.skip("TE's moe_unpermute is not available")
    if residual and not fused_a2a.HAVE_TE_MOE_UNPERMUTE_RESIDUAL:
        pytest.skip("TE's moe_unpermute with a residual is not available")
    seeded()
    num_tokens, num_experts, topk, hidden = 8192, 32, 4, 2048
    budget = num_tokens * topk + num_experts * 128
    sparse_to_dense, routed, dense_to_expert, _ = _ep1_hybridep_handle_maps(
        num_tokens, num_experts, topk, budget
    )
    # The handle entries the local combine reads: maps 0, 1 and 6, token slots 8, valid tokens 10.
    handle = [None] * 12
    handle[0], handle[1], handle[6] = sparse_to_dense, routed, dense_to_expert
    handle[8] = handle[10] = num_tokens
    handle = tuple(handle)
    row_id_map = fused_hybridep_local_row_id_map(
        sparse_to_dense, routed, dense_to_expert, num_tokens
    )
    routed_rows = dense_to_expert[dense_to_expert >= 0].long().unique()
    rows = torch.randn(
        routed_rows.numel(), hidden, device="cuda", dtype=torch.bfloat16, requires_grad=True
    )

    def permuted(r):
        return r.new_zeros(budget, hidden).index_copy(0, routed_rows, r)

    if residual:
        res = torch.randn(num_tokens, hidden, device="cuda", dtype=torch.bfloat16)
        res.requires_grad_(True)
        fn = lambda r, s: fused_a2a.hybrid_ep_local_combine(
            permuted(r), None, handle, row_id_map, s
        )[0]
        inputs = (rows, res)
    else:
        probs = torch.rand(budget, device="cuda")
        fn = lambda r: fused_a2a.hybrid_ep_local_combine(permuted(r), probs, handle, row_id_map)
        inputs = (rows,)
    grad = torch.randn(num_tokens, hidden, device="cuda", dtype=torch.bfloat16)
    assert_replays_bit_exact(
        fn,
        inputs,
        replays=3,
        contention=True,
        grad_outputs={"out" if residual else "out[0]": grad},
        what=f"HybridEP EP=1 local combine, residual={residual}",
    )


def _te_row_gather_group_quantize_available():
    try:
        import transformer_engine.pytorch as te
        import transformer_engine_torch as tex
    except ImportError:
        return False
    return "row_index" in (tex.group_quantize.__doc__ or "") and te.is_mxfp8_available()


@pytest.mark.skipif(
    not _te_row_gather_group_quantize_available(),
    reason="needs TE's row-gather group_quantize and MXFP8 hardware",
)
@pytest.mark.parametrize("columnwise", [False, True], ids=["rowwise", "rowwise_columnwise"])
@pytest.mark.launch_on_gb200
@pytest.mark.single_rank
def test_hybridep_group_quantize_rows_replays(columnwise):
    """The EP=1 quantized dispatch's row gather into the MXFP8 GroupedTensor of the grouped
    expert GEMMs (``fused_a2a._group_quantize_rows``): the data and the GEMM-swizzled scales of
    the expert segments replay bit-exactly under contention."""
    from megatron.core.fusions.fused_hybridep_row_to_token import hybridep_local_row_to_token
    from megatron.core.transformer.moe import fused_a2a

    seeded()
    num_tokens, num_experts, topk, hidden = 8192, 32, 4, 2048
    budget = num_tokens * topk + num_experts * 128
    sparse_to_dense, _, dense_to_expert, tokens_per_expert = _ep1_hybridep_handle_maps(
        num_tokens, num_experts, topk, budget
    )
    row_to_token, _ = hybridep_local_row_to_token(
        sparse_to_dense,
        dense_to_expert,
        torch.ones(num_tokens, num_experts, device="cuda"),
        num_tokens,
        budget,
    )
    x = torch.randn(num_tokens, hidden, device="cuda", dtype=torch.bfloat16)
    num_used = int(tokens_per_expert.sum())
    parts = [("rowwise_data", num_used * hidden), ("scale_inv", num_used * hidden // 32)]
    if columnwise:
        parts += [
            ("columnwise_data", num_used * hidden),
            ("columnwise_scale_inv", num_used * hidden // 32),
        ]

    def quantize(x):
        grouped = fused_a2a._group_quantize_rows(x, row_to_token, tokens_per_expert, columnwise)
        # Only the expert segments are defined (and read by the GEMMs): a prefix of each buffer.
        return {
            name: getattr(grouped, name).reshape(-1).view(torch.uint8)[:numel].clone()
            for name, numel in parts
        }

    assert_replays_bit_exact(
        quantize,
        (x,),
        replays=3,
        backward=False,
        contention=True,
        what=f"HybridEP EP=1 MXFP8 row-gather quantize, columnwise={columnwise}",
    )
