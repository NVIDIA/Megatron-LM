# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Order of the matrices in TensorParallelMuon's fused step (``MCORE_MUON_STEP_REORDER``).

The optimizer step runs eagerly after the training step's CUDA graph, and the GPU only works on
what the host has already issued. A matrix's fused update (``MCORE_MUON_FUSED_ELEMENTWISE``)
costs the host about 1 ms of launches whatever the matrix's size (some 40 launches; 2 ms with
SYRK steps), while its GPU time ranges from 0.01 ms (router, mHC projection) over 1 ms (expert
fc2) and 3.5 ms (expert fc1) to 7 ms (attention output projection) and 25 ms (Engram wkv). The
LayerWise optimizer lists a rank's matrices by size, smallest first, in each parameter group
(dense, then expert): the step starts with the matrices whose launches outlast their kernels,
so the GPU waits for the host there unless other work queued ahead (today: the gradient clip's
pass over the gradients), and it ends with the fc1 matrices, behind which the host blocks on
the full launch queue.

With this switch (read once at import, off by default) the fused step initializes the state of
every parameter group first and then updates the matrices in the order ``spread`` gives their
estimated GPU times (``estimated_gpu_us``): the heaviest matrix first, then always the heaviest
remaining one while the running sum of GPU time is below the straight line from 0 to the total,
else the lightest remaining one. The GPU starts with a long job while the host issues cheap
matrices behind it, and every later stretch mixes GPU-heavy and host-heavy matrices, so the
queue of issued work neither runs dry nor fills up (a full queue makes the host wait instead of
issuing; with a slow host that wait adds to the step, which a longest-first order showed).

The order changes no result. Each matrix's update reads and writes only its own parameter,
gradient and momentum buffer (and the clip coefficient, ``MCORE_MUON_CLIP_FOLD``): the fused
kernels share no scratch memory between matrices and draw no random numbers, the SYRK steps
(``MCORE_MUON_SYRK_FIXED_CONFIGS`` / ``MCORE_MUON_SYRK_BY_SHAPE``) choose their kernels from the
shape alone, and the switch only reorders at TP size 1 without GTP sharding, where neither the
fused update nor Emerging-Optimizers' per-matrix fallback issues a collective (with TP or GTP
the ranks' collectives must line up, and the step keeps its order). The LayerWise optimizer
gathers the parameters after the whole step, so it sees the same values; the Sinkhorn optimizer
steps its own matrices after this one, as before.
"""

from typing import Iterator, List, Sequence, Tuple

from megatron.core.env_flags import env_flag
from megatron.core.utils import get_pg_size

# Read once at import; TensorParallelMuon's fused step orders its matrices with step_order.
MUON_STEP_REORDER = env_flag("MCORE_MUON_STEP_REORDER", False)

# Per optimizer: (identities of the parameters in group order, the update order as positions).
_CACHE = "_muon_step_order_cache"


def step_order(optimizer) -> Iterator[Tuple[dict, object]]:
    """Yield ``(group, param)`` for every parameter of ``optimizer`` (a ``TensorParallelMuon``)
    in the order its fused step updates them, after initializing the groups' state.

    Off (or with TP/GTP sharding): group by group, each group's state initialized right before
    its parameters, as Emerging-Optimizers' step loop does. On: every group initialized first,
    then the parameters in ``spread`` order of their estimated GPU times (``_order``).
    """
    if not (MUON_STEP_REORDER and _reorder_supported(optimizer)):
        for group in optimizer.param_groups:
            optimizer._init_group(group)
            for param in group["params"]:
                yield group, param
        return
    groups = optimizer.param_groups
    for group in groups:
        optimizer._init_group(group)
    pairs = [(group, param) for group in groups for param in group["params"]]
    for index in _order(optimizer, pairs):
        yield pairs[index]


def _reorder_supported(optimizer) -> bool:
    """No collective in any matrix's update: TP size 1 and no GTP sharding, dense and expert."""
    pg_collection = getattr(optimizer, "pg_collection", None)
    if pg_collection is None:
        return True
    return all(
        get_pg_size(getattr(pg_collection, name, None)) <= 1
        for name in ("tp", "expt_tp", "gtp_remat", "expt_gtp_remat")
    )


def _order(optimizer, pairs: List[Tuple[dict, object]]) -> List[int]:
    """Positions in ``pairs`` in update order; cached while the optimizer holds the same
    parameters in the same order."""
    key = tuple(id(param) for _, param in pairs)
    cached = optimizer.__dict__.get(_CACHE)
    if cached is not None and cached[0] == key:
        return cached[1]
    order = spread([estimated_gpu_us(optimizer, param) for _, param in pairs])
    optimizer.__dict__[_CACHE] = (key, order)
    return order


def spread(costs: Sequence[float]) -> List[int]:
    """A permutation of ``range(len(costs))`` whose running sum of costs follows the straight
    line from 0 to their total: at each position the heaviest remaining item while the running
    sum is below the line, otherwise the lightest remaining one (ties in their original order
    from the heavy end). The heaviest item comes first."""
    count = len(costs)
    by_cost = sorted(range(count), key=lambda index: -costs[index])
    total = float(sum(costs))
    heavy, light, running, order = 0, count - 1, 0.0, []
    for position in range(count):
        if running < total * (position + 1) / count:
            index, heavy = by_cost[heavy], heavy + 1
        else:
            index, light = by_cost[light], light - 1
        order.append(index)
        running += costs[index]
    return order


def estimated_gpu_us(optimizer, param) -> float:
    """Rough GB300 microseconds of one matrix's fused Muon update; only the ratios matter.

    Newton-Schulz on the wide orientation of each matrix (``a = min(m, n)``, ``b = max(m, n)``)
    costs ``steps * (4 a^2 b + 2 a^3)`` flops at ``1.9 PFLOP/s * a / (a + 400)`` (thin BF16
    GEMMs run below peak); a per-head QKV split is one batch of its heads. The elementwise
    passes add 10 us per million elements.
    """
    shape = tuple(param.shape)
    if len(shape) < 2 or 0 in shape:
        return 0.0
    rows, cols = shape[-2], shape[-1]
    batch = param.numel() // (rows * cols)
    mats = [(batch, rows, cols)]
    if (
        getattr(optimizer, "split_qkv", False)
        and getattr(optimizer, "split_qkv_per_head", False)
        and len(shape) == 2
        and optimizer.is_qkv_fn is not None
        and optimizer.is_qkv_fn(param)
    ):
        split = (
            getattr(param, "qkv_split_shapes_global", None)
            or getattr(param, "qkv_split_shapes", None)
            or optimizer.qkv_split_shapes
        )
        if split and sum(split) == rows and all(size > 0 for size in split):
            mats = [(1, size, cols) for size in split]
    steps = getattr(optimizer, "num_ns_steps", 5)
    us = 0.0
    for count, m, n in mats:
        a, b = min(m, n), max(m, n)
        us += count * steps * (4.0 * a * a * b + 2.0 * a**3) / (1.9e9 * a / (a + 400.0))
    return us + 1e-5 * param.numel()
