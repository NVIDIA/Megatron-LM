# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Check norm plans and their setup agreement on two or more Gloo ranks."""

import os
from dataclasses import replace
from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from torch.distributed.tensor import Shard

from megatron.core.optimizer import _get_megatron_optimizer_based_on_param_groups, _get_param_groups
from megatron.core.optimizer import param_norm_constraints as norm_binding
from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer
from megatron.core.optimizer.optimizer_config import OptimizerConfig
from megatron.core.optimizer.param_norm_constraints import ParamNormCheck
from megatron.core.process_groups_config import ProcessGroupCollection

TIMEOUT = timedelta(seconds=30)


@pytest.fixture(scope="module")
def groups():
    world_size = (
        dist.get_world_size() if dist.is_initialized() else int(os.getenv("WORLD_SIZE", "1"))
    )
    if not dist.is_gloo_available() or world_size < 2:
        pytest.skip("requires at least two distributed ranks and Gloo")
    own_default = not dist.is_initialized()
    if own_default:
        dist.init_process_group("gloo", timeout=TIMEOUT)
    peers = dist.new_group(backend="gloo", timeout=TIMEOUT)
    local, _ = dist.new_subgroups_by_enumeration(
        [[rank] for rank in range(world_size)], backend="gloo", timeout=TIMEOUT
    )
    try:
        yield peers, local
    finally:
        dist.destroy_process_group(local)
        dist.destroy_process_group(peers)
        if own_default:
            dist.destroy_process_group()


@pytest.fixture(scope="module")
def tp_dp_groups(groups):
    """Pairs of TP ranks, and the DP groups of ranks with the same TP rank."""
    peers, _ = groups
    if peers.size() % 2:
        pytest.skip("requires two TP ranks per DP replica")
    tp, _ = dist.new_subgroups_by_enumeration(
        [[i, i + 1] for i in range(0, peers.size(), 2)], backend="gloo", timeout=TIMEOUT
    )
    dp, _ = dist.new_subgroups_by_enumeration(
        [list(range(i, peers.size(), 2)) for i in (0, 1)], backend="gloo", timeout=TIMEOUT
    )
    try:
        yield peers, dp, tp
    finally:
        dist.destroy_process_group(dp)
        dist.destroy_process_group(tp)


def _chunk(tables, *, tp_group=None, gtp_group=None):
    chunk = torch.nn.Module()
    for name, weight in tables:
        chunk.register_parameter(name, weight)
    chunk.tp_group, chunk.gtp_remat_group = tp_group, gtp_group
    chunk.config = SimpleNamespace(
        tensor_model_parallel_size=tp_group.size() if tp_group else 1,
        gtp_weight_remat_size=gtp_group.size() if gtp_group else 1,
    )
    return chunk


def _optimizer(chunk, config, dp, local_range=None):
    """A DistributedOptimizer that owns the trainable parameters of ``chunk``."""
    params = [param for param in chunk.parameters() if param.requires_grad]
    optimizer = DistributedOptimizer.__new__(DistributedOptimizer)
    vars(optimizer).update(
        config=config,
        optimizer=SimpleNamespace(param_groups=[{"params": params}]),
        buffers=[SimpleNamespace(params=params)],
        model_chunks=[chunk],
        data_parallel_group=dp,
        distributed_optimizer_instance_id=0,
        _local_param_range=local_range or (lambda param: (0, param.numel())),
        _param_norm_plan=None,
    )
    return optimizer


def _setup(
    chunk, *, dp, peers, threshold=1.0, stub=False, local_range=None, pg=None, owners=1, expert=None
):
    """Bind and check as get_megatron_optimizer does, with ``peers`` as the construction group.

    ``owners`` sets how many optimizers bind the chunk. If ``expert`` is supplied, record an
    expert optimizer with an empty norm plan on that DP group.
    """
    config = OptimizerConfig(use_distributed_optimizer=True, embedding_min_norm=threshold)
    check = ParamNormCheck([chunk], config, pg or ProcessGroupCollection(), peers)
    _get_param_groups([chunk], config, {}, peers, check)  # Peers agree on whether to check.
    optimizer = _optimizer(chunk, config, dp, local_range)
    if stub:
        check.record_distributed_optimizer(None, dp, stub=True)
    for _ in range(0 if stub else owners):
        optimizer._configure_param_norm_constraints(check)
        check.record_distributed_optimizer(optimizer._param_norm_plan, dp, stub=False)
    if expert is not None:
        check.record_distributed_optimizer(norm_binding.ParamNormPlan(()), expert, stub=False)
    check.validate()
    return optimizer


def _marked(values, **attrs):
    weight = torch.nn.Parameter(torch.tensor(values), requires_grad=attrs.pop("trainable", True))
    weight.is_word_embedding_parameter = True
    for key, value in attrs.items():
        setattr(weight, key, value)
    return weight


def test_dp_table_order_with_split_and_empty_shards(groups):
    peers, _ = groups
    a, b = _marked([[0.3, 0.4], [0.0, 0.25]]), _marked([[0.0, 0.25], [3.0, 4.0]])
    tables = [("a", a), ("b", b)]
    if peers.rank() != 0:
        tables.reverse()  # Name order, not registration order, fixes the reduction order.

    def owned(p):
        if p is b:
            return (0, 4) if peers.rank() == 0 else (0, 0)
        return {0: (0, 1), 1: (1, 4)}.get(peers.rank(), (0, 0))

    optimizer = _setup(_chunk(tables), dp=peers, peers=peers, local_range=owned)
    expected = {a: a.detach().clone(), b: b.detach().clone()}
    DistributedOptimizer._post_optimizer_step(optimizer)
    for p, projected in [(a, [1.2, 1.6, 0, 2]), (b, [0, 2, 3.0, 4.0])]:
        start, end = owned(p)
        expected[p].flatten()[start:end] = torch.tensor(projected)[start:end]
        torch.testing.assert_close(p, expected[p])
    totals = optimizer._consume_embedding_min_norm_stats()
    if peers.rank() == 0:
        assert totals.tolist() == [3, 4, 1.5**2 + 2 * 1.75**2, 0]
    else:
        assert totals is None


def _raises(error):
    def raise_error(*_):
        raise error

    return raise_error


@pytest.mark.parametrize(
    "mismatch,error,match",
    [
        ("threshold", ValueError, "differ in reduction group"),
        ("frozen", ValueError, "differ in reduction group"),
        ("off", ValueError, "differ in reduction group"),
        ("stub", ValueError, "stub optimizer on rank 1"),
        ("no-owner", ValueError, "on rank 0: weight .* must own it; found 0"),
        ("two-owners", ValueError, "on rank 0: weight .* must own it; found 2"),
        ("oom", RuntimeError, "on rank 1: boom"),
        ("bind-attr", ValueError, "on rank 1: boom"),
        ("report-attr", ValueError, "on rank 1: boom"),
        (
            "split-row",
            NotImplementedError,
            r"on rank 1: .*for weight .*vector_axis='rows', TP Shard\(dim=1\), GTP Replicate\(\)",
        ),
    ],
    ids=[
        "threshold",
        "frozen",
        "off",
        "stub",
        "no-owner",
        "two-owners",
        "oom",
        "bind-attr",
        "report-attr",
        "split-row",
    ],
)
def test_dp_peers_fail_together_at_setup(groups, mismatch, error, match, monkeypatch):
    """Every DP peer reports, so a peer that would skip or change a reduction fails setup.

    Owners are counted across optimizers, so a missing or second owner fails even when all peers
    agree. An error in local binding or report preparation reaches every peer as the first
    ``_ERROR_TYPES`` class in its MRO, or else as ValueError, and keeps its cause on its own rank.
    """
    peers, _ = groups
    other = peers.rank() != 0
    attrs = {}
    if other and mismatch == "split-row":
        attrs = dict(tensor_model_parallel=True, partition_dim=1)
    injected = {
        "oom": (norm_binding, "_model_parallel_placements", torch.OutOfMemoryError("boom")),
        "bind-attr": (norm_binding, "_model_parallel_placements", AttributeError("boom")),
        "report-attr": (ParamNormCheck, "_tables", AttributeError("boom")),
    }
    if other and mismatch in injected:
        owner, name, exception = injected[mismatch]
        monkeypatch.setattr(owner, name, _raises(exception))
    # A stub optimizer has no trainable parameters, like a peer whose copy is frozen.
    weight = _marked(
        [[0.25, 0.0]], trainable=not (other and mismatch in ("frozen", "stub")), **attrs
    )
    threshold = {"threshold": 2.0, "off": None}.get(mismatch, 1.0) if other else 1.0
    with pytest.raises(error, match=match) as raised:
        _setup(
            _chunk([("weight", weight)]),
            dp=peers,
            peers=peers,
            threshold=threshold,
            stub=other and mismatch == "stub",
            owners={"no-owner": 0, "two-owners": 2}.get(mismatch, 1),
        )
    if mismatch in injected:  # E.g. torch.OutOfMemoryError reaches every peer as RuntimeError.
        assert type(raised.value) is error
        assert (raised.value.__cause__ is not None) == (peers.rank() == 1)


def test_precision_aware_optimizer_error_reaches_construction_peers(groups):
    peers, _ = groups
    chunk = _chunk([("weight", _marked([[0.25]]))])
    config = OptimizerConfig(
        use_distributed_optimizer=True,
        embedding_min_norm=1.0,
        use_precision_aware_optimizer=peers.rank() == 0,
    )
    check = ParamNormCheck([chunk], config, ProcessGroupCollection(), peers)
    _get_param_groups([chunk], config, {}, peers, check)
    optimizer = _optimizer(chunk, config, peers)
    optimizer._configure_param_norm_constraints(check)
    check.record_distributed_optimizer(optimizer._param_norm_plan, peers, stub=False)
    with pytest.raises(
        ValueError, match="setup failed on rank 0: .*requires optimizer-managed FP32"
    ):
        check.validate()


def test_reduction_group_outside_the_construction_group_fails_at_setup(groups):
    """With singleton construction groups, the enabled peer fails setup instead of its step."""
    peers, local = groups
    enabled = peers.rank() == 0
    chunk = _chunk([("weight", _marked([[0.25, 0.0]]))])
    if not enabled:
        _setup(chunk, dp=peers, peers=local, threshold=None)
        return
    with pytest.raises(ValueError, match="extends outside the optimizer construction group"):
        _setup(chunk, dp=peers, peers=local)


def test_dp_construction_groups_accept_vocabulary_partitions(tp_dp_groups):
    """Each DP group may construct its optimizer alone; its TP partitions are not compared."""
    _, dp, tp = tp_dp_groups
    weight = _marked([[0.3, 0.4]], tensor_model_parallel=True, partition_dim=0)
    threshold, owner = 1.0 + tp.rank(), dp.rank() == 0
    optimizer = _setup(
        _chunk([("weight", weight)], tp_group=tp),
        dp=dp,
        peers=dp,
        threshold=threshold,
        local_range=lambda param: (0, param.numel() if owner else 0),
    )
    DistributedOptimizer._post_optimizer_step(optimizer)
    expected = torch.tensor([[0.6, 0.8]]) * 2 * threshold if owner else torch.tensor([[0.3, 0.4]])
    torch.testing.assert_close(weight, expected)


@pytest.mark.parametrize("tied", [False, True], ids=["untied", "tied"])
def test_stage_construction_groups_reject_only_tied_copies_outside(tp_dp_groups, tied):
    """Each pipeline stage's DP group constructs its optimizers alone.

    Groups without entries or rules on a stage may leave its construction group, like the
    untied embedding group and an expert DP group over all ranks. A tied copy may not.
    """
    peers, stage, embd = tp_dp_groups  # The DP groups stand for stages; TP pairs join them.
    input_stage, owner = embd.rank() == 0, stage.rank() == 0
    weight = _marked([[0.3, 0.4]], shared_embedding=tied)
    weight.is_word_embedding_parameter = input_stage or tied
    kwargs = dict(dp=stage, peers=stage, pg=ProcessGroupCollection(embd=embd), expert=peers)
    if tied:
        with pytest.raises(ValueError, match=r"tied group \[\d+, \d+\] extends outside"):
            _setup(_chunk([("weight", weight)]), **kwargs)
        return
    optimizer = _setup(
        _chunk([("weight", weight)]),
        local_range=lambda param: (0, param.numel() if owner else 0),
        **kwargs,
    )
    DistributedOptimizer._post_optimizer_step(optimizer)
    expected = [[1.2, 1.6]] if input_stage and owner else [[0.3, 0.4]]
    torch.testing.assert_close(weight, torch.tensor(expected))


def test_tie_without_rules_may_cross_construction_groups(groups):
    """Four pipeline stages construct in pairs, and only the middle stages enable the recipe.

    They hold no embedding, so the end stages' tie has no rule and may cross both pairs.
    """
    peers, _ = groups
    if peers.size() % 4:
        pytest.skip("requires four pipeline stages")
    size = peers.size() // 4
    stages = [list(range(start, start + size)) for start in range(0, peers.size(), size)]

    def subgroup(enumeration):
        group, _ = dist.new_subgroups_by_enumeration(enumeration, backend="gloo", timeout=TIMEOUT)
        return group

    stage = subgroup(stages)
    pair = subgroup([stages[0] + stages[1], stages[2] + stages[3]])
    embd = subgroup([list(ranks) for ranks in zip(stages[0], stages[3])])  # None in the middle.
    end = embd is not None
    weight = _marked([[0.25, 0.0]], shared_embedding=end, is_word_embedding_parameter=end)
    threshold, pg = None if end else 1.0, ProcessGroupCollection(embd=embd)
    try:
        _setup(_chunk([("weight", weight)]), dp=stage, peers=pair, threshold=threshold, pg=pg)
    finally:
        for group in (stage, pair, embd) if end else (stage, pair):
            dist.destroy_process_group(group)


@pytest.mark.parametrize("axis", ["instance", "tp", "gtp_remat"])
@pytest.mark.parametrize(
    "threshold,match",
    [(2.0, "differ in replica group"), (None, "did not report")],
    ids=["threshold", "off"],
)
def test_replicated_copies_must_agree(groups, axis, threshold, match):
    """Peers hold copies of one shard as optimizer instances or TP/GTP replicas.

    A copy with another rule, or with no plan, fails setup on every peer.
    """
    peers, local = groups
    replicas = {} if axis == "instance" else {f"{axis[:3]}_group": peers}
    with pytest.raises(ValueError, match=match):
        _setup(
            _chunk([("weight", _marked([[0.25, 0.0]]))], **replicas),
            dp=local,
            peers=peers,
            threshold=threshold if peers.rank() else 1.0,
            pg=ProcessGroupCollection(dp_cp=peers) if axis == "instance" else None,
        )


def test_unsupported_owner_fails_on_all_construction_peers(groups, monkeypatch):
    """Only the first stage holds the marked table; its owner error reaches every peer."""
    peers, _ = groups
    monkeypatch.setattr("megatron.core.optimizer.USING_PYTORCH_OPTIMIZER", True)  # CPU Adam.
    # The FP32 wrapper allocates a CUDA loss scale. Only its parameter ownership matters here.
    monkeypatch.setattr("megatron.core.optimizer.FP32Optimizer", lambda optimizer, *_: optimizer)
    tables = [("weight", _marked([[0.25, 0.0]]))] if peers.rank() == 0 else []
    chunk = _chunk(tables + [("other", torch.nn.Parameter(torch.ones(2, 2)))])
    config = OptimizerConfig(lr=0.1, embedding_min_norm=1.0)
    check = ParamNormCheck([chunk], config, ProcessGroupCollection(), peers)
    param_groups = _get_param_groups([chunk], config, {}, peers, check)
    _get_megatron_optimizer_based_on_param_groups(
        config, [chunk], param_groups, pg_collection=check.pg_collection, param_norm_check=check
    )
    with pytest.raises(ValueError, match="on rank 0: .* weight is optimized by replicated adam"):
        check.validate()


def test_owner_recipe_error_reaches_all_construction_peers(groups, monkeypatch):
    peers, _ = groups
    chunk = _chunk([("weight", torch.nn.Parameter(torch.ones(2, 2)))])
    config = OptimizerConfig(embedding_min_norm=1.0)
    check = ParamNormCheck([chunk], config, ProcessGroupCollection(), peers)
    param_groups = _get_param_groups([chunk], config, {}, peers, check)
    with monkeypatch.context() as patch:
        if peers.rank() == 0:
            patch.setattr(check, "recipe", _raises(RuntimeError("recipe failed")))
        check.require_distributed_optimizer(param_groups, "replicated adam")
    with pytest.raises(RuntimeError, match="setup failed on rank 0: recipe failed"):
        check.validate()


@pytest.mark.parametrize("case", ["moved-table", "stub-first-optimizer"])
def test_overlap_split_compares_each_optimizer(groups, case):
    """The overlap split builds separate optimizers for chunk 0 and the remaining chunks."""
    peers, _ = groups
    first = peers.rank() == 0
    table = ("table", _marked([[0.25, 0.0]]))
    tables = [[("a", torch.nn.Parameter(torch.ones(1, 1), requires_grad=case == "moved-table"))]]
    if case == "moved-table":  # Rank 0 assigns the table to a different optimizer than its peers.
        tables.append([("b", torch.nn.Parameter(torch.ones(1, 1)))])
        tables[0 if first else 1].append(table)
    else:  # Even with a stub first optimizer, peers must agree on the second optimizer's rules.
        tables.append([table])
    threshold = 2.0 if case == "stub-first-optimizer" and not first else 1.0
    config = OptimizerConfig(use_distributed_optimizer=True, embedding_min_norm=threshold)
    chunks = [_chunk(chunk_tables) for chunk_tables in tables]
    check = ParamNormCheck(chunks, config, ProcessGroupCollection(), peers)
    for chunk in chunks:
        _get_param_groups([chunk], config, {}, peers, check)
        if any(param.requires_grad for param in chunk.parameters()):
            optimizer = _optimizer(chunk, config, peers)
            optimizer._configure_param_norm_constraints(check)
            check.record_distributed_optimizer(optimizer._param_norm_plan, peers, stub=False)
        else:
            check.record_distributed_optimizer(None, peers, stub=True)
    with pytest.raises(ValueError, match=r"differ in reduction group \[.*\] of DistributedOpt"):
        check.validate()


@pytest.mark.parametrize(
    "axis,absent",
    [("tp", False), ("gtp_remat", False), ("tp", True), ("gtp_remat", True)],
    ids=["tp", "gtp_remat", "tp-absent", "gtp_remat-absent"],
)
def test_missing_active_group_fails_on_all_construction_peers(groups, axis, absent):
    """Rank 0's chunks have no group, as None or as no attribute.

    For an axis over all ranks, a direct caller gets the error there and the factory's check
    raises it on every peer. An axis of one rank needs no group.
    """
    peers, local = groups
    active = _chunk([("weight", _marked([[0.25, 0.0]]))], **{f"{axis[:3]}_group": peers})
    one_rank = _chunk([("weight", _marked([[0.25, 0.0]]))])
    if peers.rank() == 0:
        attribute = "tp_group" if axis == "tp" else "gtp_remat_group"
        for chunk in (active, one_rank):
            if absent:
                delattr(chunk, attribute)
            else:
                setattr(chunk, attribute, None)
        config = OptimizerConfig(use_distributed_optimizer=True, embedding_min_norm=1.0)
        with pytest.raises(ValueError, match=f"^Missing {axis} group"):
            _optimizer(active, config, local)._configure_param_norm_constraints(None)
    with pytest.raises(ValueError, match=rf"setup failed on rank 0: Missing {axis} group"):
        _setup(active, dp=local, peers=peers)
    _setup(one_rank, dp=local, peers=peers)


@pytest.mark.parametrize("axis", ["tp", "gtp_remat"])
@pytest.mark.parametrize("sharded", [False, True], ids=["replicated", "sharded"])
def test_stats_count_each_logical_row_once(tp_dp_groups, axis, sharded):
    peers, dp, mp = tp_dp_groups
    # The first partition has four zero rows, the second has none.
    values = (torch.arange(16) >= 4).float().view(-1, 1) * 0.25
    if sharded:
        values = values.chunk(mp.size())[mp.rank()]
    attrs = {}
    if sharded and axis == "tp":
        attrs = dict(tensor_model_parallel=True, partition_dim=0)
    if sharded and axis == "gtp_remat":
        attrs = dict(is_gtp_weight_remat=True, group=mp, pad_length=0)
    weight = _marked(values.clone().tolist(), **attrs)
    start = dp.rank() * weight.numel() // dp.size()
    end = (dp.rank() + 1) * weight.numel() // dp.size()
    chunk = _chunk([("weight", weight)], **{f"{axis[:3]}_group": mp})
    optimizer = _setup(chunk, dp=dp, peers=peers, local_range=lambda _: (start, end))
    DistributedOptimizer._post_optimizer_step(optimizer)

    totals = DistributedOptimizer._consume_embedding_min_norm_stats(optimizer)
    if totals is None:
        totals = torch.zeros(4, dtype=torch.float64)
    dist.all_reduce(totals, group=peers)
    assert totals.tolist() == [12, 16, 12 * (2 - 0.25) ** 2, 4]
    torch.testing.assert_close(weight.flatten()[start:end], values.flatten()[start:end] * 8)


@pytest.mark.parametrize(
    "case,source",
    [
        ("student", "collection"),
        ("frozen-teacher", "collection"),
        ("pair-thresholds", "collection"),
        ("pair-thresholds", "model"),
        ("one-endpoint", "collection"),
        ("one-endpoint", "model"),
        ("one-endpoint", "unknown"),
        ("half-frozen", "collection"),
    ],
    ids=[
        "student",
        "frozen-teacher",
        "pair-thresholds",
        "pair-thresholds-model-group",
        "one-endpoint",
        "one-endpoint-model-group",
        "one-endpoint-no-group",
        "half-frozen",
    ],
)
def test_tied_copies_agree_per_embedding_group(groups, tp_dp_groups, case, source):
    """Each TP pair stands for the two pipeline endpoints of one tied embedding group.

    A frozen teacher is ignored and each group may use its own threshold. A student floored, or
    trainable, on only one endpoint fails on both. If the optimizer's group collection omits the
    embedding group, the model's ``embd_group`` names it; a floored copy without one fails.
    """
    peers, local = groups
    embd = tp_dp_groups[2]
    first = embd.rank() == 0
    trainable = first or case != "half-frozen"
    student = _marked([[0.3, 0.4]], shared_embedding=True, trainable=trainable)
    tables = [("input_table" if first else "output_head", student)]
    if case == "frozen-teacher" and first:  # One endpoint, so comparing frozen copies fails.
        tables.append(("teacher", _marked([[0.3, 0.4]], trainable=False, shared_embedding=True)))
    threshold = 1.0 + peers.rank() // 2 if case == "pair-thresholds" else 1.0
    if case == "one-endpoint" and not first:
        threshold = None
    chunk = _chunk(tables)
    if source == "model":  # A LanguageModule inside the DDP wrapper holds the group.
        model, chunk = chunk, _chunk([])
        model.embd_group, chunk.module = embd, model
    pg = ProcessGroupCollection(embd=embd) if source == "collection" else ProcessGroupCollection()
    kwargs = dict(dp=local, peers=peers, threshold=threshold, pg=pg)
    if case in ("one-endpoint", "half-frozen"):
        match = "differ in tied group"
        if source == "unknown":
            match = "on rank 0: Cannot find the embedding group of the tied copy input_table"
        with pytest.raises(ValueError, match=match):
            _setup(chunk, **kwargs)
        return
    optimizer = _setup(chunk, **kwargs)
    DistributedOptimizer._post_optimizer_step(optimizer)
    torch.testing.assert_close(student, torch.tensor([[0.6, 0.8]]) * 2 * threshold)


@pytest.mark.parametrize("conflict", [False, True], ids=["singleton-model", "cross-rank-model"])
def test_singleton_optimizer_embedding_group(groups, conflict):
    """A singleton optimizer group is valid only when it agrees with the model's tie."""
    peers, local = groups
    weight = _marked([[0.25]], shared_embedding=True)
    chunk = _chunk([("weight", weight)])
    chunk.embd_group = peers if conflict else local
    threshold = 1.0 if peers.rank() == 0 else None
    kwargs = dict(dp=local, peers=peers, threshold=threshold, pg=ProcessGroupCollection(embd=local))
    if conflict:
        with pytest.raises(ValueError, match="on rank 0: .*embedding groups disagree"):
            _setup(chunk, **kwargs)
        return
    optimizer = _setup(chunk, **kwargs)
    optimizer._post_optimizer_step()
    assert weight.item() == (2.0 if peers.rank() == 0 else 0.25)


@pytest.mark.parametrize("tied", [True, False], ids=["tied", "untied"])
def test_embedding_group_supplied_on_only_one_rank(groups, tied):
    """A supplied communicator and the model fallback can name the same embedding ranks."""
    peers, local = groups
    first = peers.rank() == 0
    weight = _marked([[0.25]], shared_embedding=tied, is_word_embedding_parameter=first or tied)
    chunk = _chunk([("weight", weight)])
    # Rank 0 uses WORLD from the optimizer. The other ranks use the model's Gloo group
    # with the same members.
    pg = ProcessGroupCollection()
    if first:
        pg.embd = dist.group.WORLD
    else:
        chunk.embd_group = peers
    threshold = 1.0 if first or tied else None
    optimizer = _setup(chunk, dp=local, peers=peers, threshold=threshold, pg=pg)
    optimizer._post_optimizer_step()
    assert weight.item() == (2.0 if first or tied else 0.25)


def test_layout_roles_add_reduction_groups(groups, monkeypatch):
    """A role table entry that splits rows over TP adds a TP reduction after the DP one."""
    peers, local = groups
    layout = norm_binding._NORM_LAYOUT_BY_VECTOR_AXIS["rows"]
    roles = {**layout.placement_roles, Shard(1): "reduction"}
    monkeypatch.setitem(
        norm_binding._NORM_LAYOUT_BY_VECTOR_AXIS, "rows", replace(layout, placement_roles=roles)
    )
    value = {0: 0.3, 1: 0.4}.get(peers.rank(), 0.0)
    weight = _marked([[value]], tensor_model_parallel=True, partition_dim=1)
    optimizer = _setup(_chunk([("weight", weight)], tp_group=peers), dp=local, peers=peers)
    [entry] = optimizer._param_norm_plan.entries
    assert entry.reduction_groups == (local, peers)
    DistributedOptimizer._post_optimizer_step(optimizer)
    torch.testing.assert_close(weight, torch.tensor([[value / 0.5 * 2]]))
