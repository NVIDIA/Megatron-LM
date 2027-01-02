# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Check norm plans and their setup agreement on two or more Gloo ranks."""

import os
from collections.abc import Callable, Iterable, Iterator
from datetime import timedelta
from types import SimpleNamespace
from typing import NamedTuple
from unittest.mock import Mock, call

import pytest
import torch
import torch.distributed as dist

from megatron.core.models.mimo.model.base import MimoModel
from megatron.core.optimizer import (
    _get_megatron_optimizer_based_on_param_groups,
    _get_param_groups,
    get_megatron_optimizer,
)
from megatron.core.optimizer import param_norm_constraints as norm_binding
from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer
from megatron.core.optimizer.optimizer import ChainedOptimizer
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


def _exchange(
    chunk: torch.nn.Module,
    config: OptimizerConfig,
    *,
    peers: dist.ProcessGroup,
    recipe: Callable[[torch.nn.Module], Iterable[norm_binding.ParamNormConstraint]] | None = None,
    pg: ProcessGroupCollection | None = None,
) -> ParamNormCheck:
    """Run the factory's first exchange, where every peer raises the first recorded error."""
    check = ParamNormCheck(
        [chunk], config, pg or ProcessGroupCollection(), peers, param_norm_recipe=recipe
    )
    _get_param_groups([chunk], config, {}, peers, check)  # Peers agree on whether to check.
    return check


def _setup(
    chunk,
    *,
    dp,
    peers,
    threshold=1.0,
    recipe: Callable[[torch.nn.Module], Iterable[norm_binding.ParamNormConstraint]] | None = None,
    stub=False,
    local_range=None,
    pg=None,
    owners=1,
    expert=None,
):
    """Bind and check as get_megatron_optimizer does, with ``peers`` as the construction group.

    ``recipe`` selects constraints from each model chunk.
    ``owners`` sets how many optimizers bind the chunk. If ``expert`` is supplied, record an
    expert optimizer with an empty norm plan on that DP group.
    """
    config = OptimizerConfig(use_distributed_optimizer=True, embedding_min_norm=threshold)
    check = _exchange(chunk, config, peers=peers, recipe=recipe, pg=pg)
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


class _RowsRecipe(norm_binding.ParamNormRecipe):
    def __init__(self, rule: norm_binding.ParamNormRule = norm_binding.UnitNorm()) -> None:
        self.rule = rule

    def __call__(self, chunk: torch.nn.Module) -> list[norm_binding.ParamNormConstraint]:
        return [norm_binding.ParamNormConstraint.rows(p, self.rule) for p in chunk.parameters()]


class _SelectOnRanks(_RowsRecipe):
    def __init__(self, *ranks: int) -> None:
        super().__init__()
        self.ranks = ranks

    def __call__(self, chunk: torch.nn.Module) -> list[norm_binding.ParamNormConstraint]:
        return super().__call__(chunk) if dist.get_rank() in self.ranks else []


def _unit_columns(chunk: torch.nn.Module) -> list[norm_binding.ParamNormConstraint]:
    return [norm_binding.ParamNormConstraint.columns(chunk.weight, norm_binding.UnitNorm())]


class _KeyRule(norm_binding.ParamNormRule):
    def __init__(self, key: object) -> None:
        self.key = key

    def validation_key(self) -> object:
        return self.key

    def multipliers(self, norms: torch.Tensor) -> torch.Tensor:
        return torch.ones_like(norms)


class _TargetNorm(norm_binding.UnitNorm):
    def __init__(self, target: float) -> None:
        self.target = target

    def validation_key(self) -> tuple:
        return (self.target,)

    def multipliers(self, norms: torch.Tensor) -> torch.Tensor:
        return self.target * super().multipliers(norms)


@pytest.fixture(params=[None, _RowsRecipe()], ids=["floor", "unit"])
def row_recipe(request):
    return request.param


def test_dp_table_order_with_split_and_empty_shards(groups, row_recipe):
    peers, _ = groups
    a, b = _marked([[0.3, 0.4], [0.0, 0.25]]), _marked([[0.0, 0.25], [3.0, 4.0]])
    tables = [("a", a), ("b", b)]
    if peers.rank() != 0:
        tables.reverse()  # Name order, not registration order, fixes the reduction order.

    def owned(p):
        if p is b:
            return (0, 4) if peers.rank() == 0 else (0, 0)
        return {0: (0, 1), 1: (1, 4)}.get(peers.rank(), (0, 0))

    optimizer = _setup(
        _chunk(tables),
        dp=peers,
        peers=peers,
        local_range=owned,
        threshold=1.0 if row_recipe is None else None,
        recipe=row_recipe,
    )
    expected = {a: a.detach().clone(), b: b.detach().clone()}
    DistributedOptimizer._post_optimizer_step(optimizer)
    projected_weights = (
        [(a, [1.2, 1.6, 0, 2]), (b, [0, 2, 3.0, 4.0])]
        if row_recipe is None
        else [(a, [0.6, 0.8, 0, 1]), (b, [0, 1, 0.6, 0.8])]
    )
    for p, projected in projected_weights:
        start, end = owned(p)
        expected[p].flatten()[start:end] = torch.tensor(projected)[start:end]
        torch.testing.assert_close(p, expected[p])
    totals = optimizer._consume_embedding_min_norm_stats()
    count = optimizer.consume_zero_norm_skip_count()
    if row_recipe is None and peers.rank() == 0:
        assert totals.tolist() == [3, 4, 1.5**2 + 2 * 1.75**2, 0]
    else:
        assert totals is None
    if row_recipe is not None and peers.rank() == 0:
        assert count == 0
    else:
        assert count is None


@pytest.mark.parametrize(
    "values,expected,zero_events",
    [
        ([1e-14] * 4, [0.5] * 4, 0),
        ([2e19, 1.0], [2e19, 1.0], 0),
        ([float("nan"), 1.0], [float("nan"), 1.0], 0),
        ([1e-30], [1e-30], 1),
    ],
    ids=["small-positive", "overflow", "nan", "underflow"],
)
def test_unit_norm_uses_computed_fp32_norm(values, expected, zero_events) -> None:
    weight = _marked([values])
    plan = norm_binding.ParamNormPlan.build(
        [norm_binding.ParamNormConstraint.rows(weight, norm_binding.UnitNorm())],
        [_chunk([("weight", weight)])],
        local_range=lambda p: (0, p.numel()),
        data_parallel_group=SimpleNamespace(rank=lambda: 0, size=lambda: 1),
        report_metrics=True,
    )
    plan.apply_()
    torch.testing.assert_close(weight, torch.tensor([expected]), rtol=1e-6, atol=0, equal_nan=True)
    assert plan.consume_zero_norm_skip_count() == zero_events


def test_chained_unit_norm_count_consumes_each_optimizer(groups) -> None:
    peers, local = groups
    children = [
        _setup(
            _chunk([("weight", _marked([[0.0]] * num_rows))]),
            dp=local,
            peers=peers,
            threshold=None,
            recipe=_RowsRecipe(),
        )
        for num_rows in (1, 2)
    ]
    chain = ChainedOptimizer(children)
    assert chain.consume_zero_norm_skip_count() is None
    children[0]._post_optimizer_step()
    children[1]._post_optimizer_step()
    children[1]._post_optimizer_step()
    assert chain.consume_zero_norm_skip_count() == 5
    assert chain.consume_zero_norm_skip_count() is None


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
    injected = {
        "oom": (norm_binding, "_model_parallel_placements", torch.OutOfMemoryError("boom")),
        "bind-attr": (norm_binding, "_model_parallel_placements", AttributeError("boom")),
        "report-attr": (ParamNormCheck, "_tables", AttributeError("boom")),
    }
    if other and mismatch in injected:
        owner, name, exception = injected[mismatch]
        monkeypatch.setattr(owner, name, _raises(exception))
    # A stub optimizer has no trainable parameters, like a peer whose copy is frozen.
    weight = _marked([[0.25, 0.0]], trainable=not (other and mismatch in ("frozen", "stub")))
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


@pytest.mark.parametrize(
    "threshold,recipe,selector",
    [
        (1.0, None, "embedding_min_norm"),
        (None, norm_binding.EmbeddingMinNormRecipe(1.0), "param_norm_recipe"),
    ],
    ids=["floor", "recipe"],
)
def test_precision_aware_optimizer_error_reaches_construction_peers(
    groups, threshold, recipe, selector: str
) -> None:
    """Every rank records the FP32-master error, and every rank raises rank 0's."""
    peers, _ = groups
    chunk = _chunk([("weight", _marked([[0.25]]))])
    config = OptimizerConfig(
        use_distributed_optimizer=True,
        embedding_min_norm=threshold,
        use_precision_aware_optimizer=True,
    )
    check = _exchange(chunk, config, peers=peers, recipe=recipe)
    optimizer = _optimizer(chunk, config, peers)
    with pytest.raises(
        ValueError, match=f"setup failed on rank 0: {selector} requires optimizer-managed FP32"
    ):
        optimizer._configure_param_norm_constraints(check)
        check.record_distributed_optimizer(optimizer._param_norm_plan, peers, stub=False)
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


class _RaisingRecipe(norm_binding.ParamNormRecipe):
    def __call__(self, chunk: torch.nn.Module) -> list[norm_binding.ParamNormConstraint]:
        raise RuntimeError("recipe failed")


def test_collection_error_reaches_all_construction_peers(groups) -> None:
    peers, _ = groups
    chunk = _chunk([("weight", _marked([[0.25]]))])
    recipe = _RaisingRecipe() if peers.rank() == 0 else _SelectOnRanks()
    config = OptimizerConfig(use_distributed_optimizer=True)
    with pytest.raises(RuntimeError, match="setup failed on rank 0: recipe failed"):
        _exchange(chunk, config, peers=peers, recipe=recipe)


def test_recipe_selections_must_agree_across_dp_peers(groups) -> None:
    peers, _ = groups
    chunk = _chunk([("weight", _marked([[0.25]]))])
    with pytest.raises(ValueError, match="differ in reduction group"):
        _setup(chunk, dp=peers, peers=peers, threshold=None, recipe=_SelectOnRanks(0))


@pytest.mark.parametrize(
    "other_recipe", [_SelectOnRanks(), _unit_columns], ids=["selection", "axis"]
)
def test_recipe_selections_must_agree_across_tied_stages(groups, other_recipe) -> None:
    """Rank 0 normalizes rows. Its tied peers skip the weight or normalize its columns."""
    peers, local = groups
    weight = _marked([[3.0, 4.0], [0.0, 0.0]], shared_embedding=True)
    with pytest.raises(ValueError, match="differ in tied group"):
        _setup(
            _chunk([("weight", weight)]),
            dp=local,
            peers=peers,
            threshold=None,
            recipe=_RowsRecipe() if peers.rank() == 0 else other_recipe,
            pg=ProcessGroupCollection(embd=peers),
        )


@pytest.mark.parametrize(
    "case,error,match",
    [
        ("recipe", NotImplementedError, "param_norm_recipe is not supported by the MIMO optimizer"),
        ("floor", ValueError, "setup failed on rank 1: embedding_min_norm must be .*positive"),
    ],
)
def test_mimo_checks_norms_before_module_dispatch(
    tp_dp_groups, monkeypatch, case: str, error: type[Exception], match: str
) -> None:
    """Rank 1's input must stop both ranks in its pair, without blocking other pairs."""
    peers, _, pair = tp_dp_groups
    model = MimoModel.__new__(MimoModel)
    dispatch = Mock()
    monkeypatch.setattr("megatron.core.models.mimo.optimizer.get_mimo_optimizer", dispatch)
    recipe = Mock(return_value=())
    config = OptimizerConfig(
        embedding_min_norm=float("nan") if case == "floor" and peers.rank() == 1 else None
    )

    def build():
        return get_megatron_optimizer(
            config,
            [model],
            param_group_process_group=pair,
            param_norm_recipe=recipe if case == "recipe" and peers.rank() == 1 else None,
        )

    if peers.rank() < 2:
        with pytest.raises(error, match=match):
            build()
        dispatch.assert_not_called()
    else:
        assert build() is dispatch.return_value
        dispatch.assert_called_once_with(model, config)
    recipe.assert_not_called()


def test_both_selectors_fail_on_every_peer(groups) -> None:
    peers, _ = groups
    chunk = _chunk([("weight", _marked([[0.25]]))])
    config = OptimizerConfig(
        use_distributed_optimizer=True, embedding_min_norm=1.0 if peers.rank() == 0 else None
    )
    with pytest.raises(ValueError, match="on rank 0: .*cannot both be set"):
        _exchange(chunk, config, peers=peers, recipe=_RowsRecipe())


def test_mixed_recipe_presence_fails_on_every_peer(groups) -> None:
    peers, _ = groups
    chunk = _chunk([("weight", _marked([[0.25]]))])
    config = OptimizerConfig(use_distributed_optimizer=True)
    recipe = _SelectOnRanks() if peers.rank() == 1 else None
    with pytest.raises(ValueError, match="all construction peers or none"):
        _exchange(chunk, config, peers=peers, recipe=recipe)


def test_local_axis_type_fails_on_every_peer(groups) -> None:
    """Reject rank 0's unpicklable axis before the plan exchange tries to send it."""
    peers, _ = groups

    class Axis(str):
        pass

    def recipe(chunk):
        axis = Axis("columns") if peers.rank() == 0 else "columns"
        rule = norm_binding.UnitNorm()
        return [norm_binding.ParamNormConstraint(chunk.weight, rule, vector_axis=axis)]

    chunk = _chunk([("weight", _marked([[1.0]]))])
    config = OptimizerConfig(use_distributed_optimizer=True)
    with pytest.raises(ValueError, match="on rank 0: vector_axis must be a plain string"):
        _exchange(chunk, config, peers=peers, recipe=recipe)


@pytest.mark.parametrize(
    "key",
    [(b"setting",), (float("nan"),), frozenset({1.0})],
    ids=["non-primitive", "nan", "not-a-tuple"],
)
def test_invalid_validation_key_fails_on_every_peer(groups, key: object) -> None:
    peers, _ = groups
    with pytest.raises(ValueError, match=r"on rank 0: .*_KeyRule\.validation_key"):
        _setup(
            _chunk([("weight", _marked([[0.25]]))]),
            dp=peers,
            peers=peers,
            threshold=None,
            recipe=_RowsRecipe(_KeyRule(key)),
        )


def test_local_rule_class_fails_on_every_peer(groups) -> None:
    """The same local name and empty key hide different inherited multipliers."""
    peers, _ = groups
    base = _KeyRule if peers.rank() == 0 else _TargetNorm

    class Rule(base):
        def validation_key(self) -> tuple:
            return ()

    chunk = _chunk([("weight", _marked([[3.0, 4.0]]))])
    config = OptimizerConfig(use_distributed_optimizer=True)
    with pytest.raises(ValueError, match=r"on rank 0: Define .*Rule at module scope"):
        _exchange(chunk, config, peers=peers, recipe=_RowsRecipe(Rule(1.0)))


class _Rules:
    class Nested(_KeyRule):
        pass


def test_nested_rule_class_requires_module_scope() -> None:
    constraint = norm_binding.ParamNormConstraint.rows(_marked([[1.0]]), _Rules.Nested(()))
    with pytest.raises(ValueError, match=r"_Rules\.Nested .*module scope"):
        constraint.validation_key()


def test_rebound_rule_class_fails_on_every_peer(groups, monkeypatch) -> None:
    """Only rank 0 has replaced the class since the rule was created."""
    peers, _ = groups
    rule = _KeyRule(())
    if peers.rank() == 0:
        monkeypatch.setitem(globals(), "_KeyRule", _TargetNorm)

    chunk = _chunk([("weight", _marked([[3.0, 4.0]]))])
    config = OptimizerConfig(use_distributed_optimizer=True)
    with pytest.raises(ValueError, match=r"on rank 0: Define _KeyRule at module scope"):
        _exchange(chunk, config, peers=peers, recipe=_RowsRecipe(rule))


def test_recipe_rejects_frozen_selection_on_every_peer(groups) -> None:
    peers, _ = groups
    chunk = _chunk([("weight", _marked([[0.25]], trainable=False))])
    config = OptimizerConfig(use_distributed_optimizer=True)
    with pytest.raises(ValueError, match="on rank 0: .*trainable parameters of its chunk"):
        _exchange(chunk, config, peers=peers, recipe=_SelectOnRanks(0))


@pytest.mark.parametrize(
    "ranks,fragments",
    [((1,), ("([1], (('stage_weight',", "UnitNorm")), ((), ("selected no parameters",))],
    ids=["remote-stage-only", "globally-empty"],
)
def test_setup_logs_group_wide_explicit_selection(
    groups, caplog, ranks: tuple[int, ...], fragments: tuple[str, ...]
) -> None:
    peers, local = groups
    chunk = _chunk([("stage_weight", _marked([[0.25]]))])
    with caplog.at_level("INFO", logger=norm_binding.__name__):
        _setup(chunk, dp=local, peers=peers, threshold=None, recipe=_SelectOnRanks(*ranks))
    messages = [r.getMessage() for r in caplog.records if r.name == norm_binding.__name__]
    if peers.rank() != 0:
        assert messages == []
        return
    assert len(messages) == 1, messages
    for fragment in fragments:
        assert fragment in messages[0]


def test_rule_subclass_retains_caller_settings_on_every_replica(groups):
    peers, local = groups

    weight = _marked([[3.0, 4.0]])
    optimizer = _setup(
        _chunk([("weight", weight)], tp_group=peers),
        dp=local,
        peers=peers,
        threshold=None,
        recipe=_RowsRecipe(_TargetNorm(2.0)),
    )
    optimizer._post_optimizer_step()
    torch.testing.assert_close(weight, torch.tensor([[1.2, 1.6]]))


@pytest.mark.parametrize("invalid", [0.0, float("inf"), float("nan")])
def test_explicit_embedding_floor_validates_threshold_on_all_peers(groups, invalid: float) -> None:
    peers, _ = groups
    with pytest.raises(ValueError, match="on rank 0: .*finite positive threshold"):
        _setup(
            _chunk([("weight", _marked([[0.25]]))]),
            dp=peers,
            peers=peers,
            threshold=None,
            recipe=norm_binding.EmbeddingMinNormRecipe(invalid),
        )


def test_recipe_evaluated_once_across_optimizer_splits(groups):
    peers, local = groups
    chunks = [_chunk([("weight", _marked([[n, 4.0]]))]) for n in (3.0, 0.0)]
    config = OptimizerConfig(use_distributed_optimizer=True)
    recipe = Mock(wraps=_RowsRecipe())
    check = ParamNormCheck(
        chunks, config, ProcessGroupCollection(), peers, param_norm_recipe=recipe
    )
    for index, chunk in enumerate(chunks):
        _get_param_groups([chunk], config, {}, peers, check)
        optimizer = _optimizer(chunk, config, local)
        optimizer._configure_param_norm_constraints(check)
        [entry] = optimizer._param_norm_plan.entries
        assert entry.constraint.name == f"chunk{index}.weight"
        check.record_distributed_optimizer(optimizer._param_norm_plan, local, stub=False)
    check.validate()
    assert recipe.call_args_list == [call(chunk) for chunk in chunks]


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
def test_stats_count_each_logical_row_once(tp_dp_groups, axis, sharded, row_recipe):
    peers, dp, mp = tp_dp_groups
    # The first partition has four zero rows, the second has none.
    values = (torch.arange(16) >= 4).float().view(-1, 1) * 0.25
    if row_recipe is not None:
        # Put two zero events in each independent partition so missing either half is observable.
        values = values.roll(6, dims=0)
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
    optimizer = _setup(
        chunk,
        dp=dp,
        peers=peers,
        local_range=lambda _: (start, end),
        threshold=1.0 if row_recipe is None else None,
        recipe=row_recipe,
    )
    DistributedOptimizer._post_optimizer_step(optimizer)

    totals = DistributedOptimizer._consume_embedding_min_norm_stats(optimizer)
    count = optimizer.consume_zero_norm_skip_count()
    if row_recipe is None:
        assert count is None
        if totals is None:
            totals = torch.zeros(4, dtype=torch.float64)
        dist.all_reduce(totals, group=peers)
        assert totals.tolist() == [12, 16, 12 * (2 - 0.25) ** 2, 4]
        scale = 8
    else:
        assert totals is None
        if count is None:
            count = torch.zeros((), dtype=torch.int64)
        dist.all_reduce(count, group=peers)
        assert count.item() == 4
        scale = 4
    torch.testing.assert_close(weight.flatten()[start:end], values.flatten()[start:end] * scale)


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


class _RulesInOrder(norm_binding.ParamNormRecipe):
    """Give a chunk's parameters these rules in order; None leaves one unselected."""

    def __init__(self, *rules: norm_binding.ParamNormRule | None) -> None:
        self.rules = rules

    def __call__(self, chunk: torch.nn.Module) -> list[norm_binding.ParamNormConstraint]:
        return [
            norm_binding.ParamNormConstraint.rows(param, rule)
            for param, rule in zip(chunk.parameters(), self.rules, strict=True)
            if rule is not None
        ]


def _two_tied_tables(stage: str) -> torch.nn.Module:
    """Two trainable tied tables, named by their pipeline endpoint as stages name them."""
    return _chunk(
        [(f"{stage}_{index}", _marked([[0.3, 0.4]], shared_embedding=True)) for index in range(2)]
    )


@pytest.mark.parametrize(
    "left,right",
    [
        (norm_binding.EmbeddingMinNorm(1.0), norm_binding.EmbeddingMinNorm(2.0)),
        (norm_binding.EmbeddingMinNorm(1.0), None),
        (_KeyRule((False,)), _KeyRule((0.0,))),
        (_KeyRule((True,)), _KeyRule((1,))),
        (_KeyRule((1,)), _KeyRule((1.0,))),
        (_KeyRule((-0.0,)), _KeyRule((0.0,))),
    ],
    ids=[
        "swapped-floors",
        "floor-swapped-with-none",
        "bool-float",
        "bool-int",
        "int-float",
        "signed-zero",
    ],
)
def test_tied_copies_on_one_rank_need_one_rule(
    groups, left: norm_binding.ParamNormRule, right: norm_binding.ParamNormRule | None
) -> None:
    """Peers cannot pair a rank's tied copies with their own, so swapped rules must fail.

    Each _KeyRule pair holds settings that Python treats as equal but a rule may not.
    """
    peers, local = groups
    first = peers.rank() == 0
    with pytest.raises(ValueError, match="on rank 0: Trainable tied copies on one rank must"):
        _setup(
            _two_tied_tables("input" if first else "output"),
            dp=local,
            peers=peers,
            threshold=None,
            recipe=_RulesInOrder(*((left, right) if first else (right, left))),
            pg=ProcessGroupCollection(embd=peers),
        )


def test_tied_endpoints_must_agree_on_their_common_floor(groups) -> None:
    """Each endpoint floors both its tied copies alike, so only the endpoints' floors differ."""
    peers, local = groups
    first = peers.rank() == 0
    floor = norm_binding.EmbeddingMinNorm(1.0 if first else 2.0)
    with pytest.raises(ValueError, match="differ in tied group"):
        _setup(
            _two_tied_tables("input" if first else "output"),
            dp=local,
            peers=peers,
            threshold=None,
            recipe=_RulesInOrder(floor, floor),
            pg=ProcessGroupCollection(embd=peers),
        )


def test_flag_tied_copies_on_one_rank_need_one_rule(groups) -> None:
    """The flag may not floor one tied copy and skip another, even in the same order everywhere.

    Each copy sits in its own model chunk, as with virtual pipeline stages, so the check must
    span a rank's chunks.
    """
    peers, local = groups
    tables = _two_tied_tables("input" if peers.rank() == 0 else "output").named_parameters()
    chunks = [_chunk([table]) for table in tables]
    next(chunks[1].parameters()).is_word_embedding_parameter = False
    config = OptimizerConfig(use_distributed_optimizer=True, embedding_min_norm=1.0)
    check = ParamNormCheck(chunks, config, ProcessGroupCollection(embd=peers), peers)
    for chunk in chunks:  # One optimizer per chunk, as the overlap split builds them.
        _get_param_groups([chunk], config, {}, peers, check)
        optimizer = _optimizer(chunk, config, local)
        optimizer._configure_param_norm_constraints(check)
        check.record_distributed_optimizer(optimizer._param_norm_plan, local, stub=False)
    with pytest.raises(
        ValueError, match="on rank 0: Trainable tied copies on one rank must"
    ) as exc:
        check.validate()
    assert (
        "chunk0.input_0: ('rows', 'megatron.core.optimizer.param_norm_constraints', "
        "'EmbeddingMinNorm'" in str(exc.value)
    )
    assert "chunk1.input_1: unselected" in str(exc.value)


def test_tied_copy_outside_the_model_group_needs_the_rule(groups) -> None:
    """Without pg_collection.embd, a tied copy that no module groups must still share the rule."""
    peers, local = groups
    model = _chunk([("grouped", _marked([[0.3, 0.4]], shared_embedding=True))])
    model.embd_group = peers
    chunk = _chunk([("ungrouped", _marked([[0.3, 0.4]], shared_embedding=True))])
    chunk.module = model
    with pytest.raises(ValueError, match="on rank 0: Trainable tied copies on one rank must"):
        _setup(
            chunk,
            dp=local,
            peers=peers,
            threshold=None,
            recipe=_RulesInOrder(None, norm_binding.EmbeddingMinNorm(1.0)),
        )


def test_tied_copy_counts_must_agree_across_endpoints(groups) -> None:
    """Endpoints that train different numbers of tied copies fail, even with one shared rule."""
    peers, local = groups
    first = peers.rank() == 0
    chunk = _two_tied_tables("input" if first else "output")
    list(chunk.parameters())[1].requires_grad_(first)
    with pytest.raises(ValueError, match="differ in tied group"):
        _setup(chunk, dp=local, peers=peers, pg=ProcessGroupCollection(embd=peers))


@pytest.mark.parametrize(
    "threshold,recipe,row",
    [
        (1.0, None, [1.2, 1.6]),
        (
            None,
            _RulesInOrder(norm_binding.EmbeddingMinNorm(1), norm_binding.EmbeddingMinNorm(1.0)),
            [1.2, 1.6],
        ),
        (None, _RulesInOrder(None, None), [0.3, 0.4]),
    ],
    ids=["floor", "recipe-int-and-float", "recipe-skips-both"],
)
def test_tied_copies_on_one_rank_with_one_rule_stay_equal(
    groups, threshold: float | None, recipe: norm_binding.ParamNormRecipe | None, row: list[float]
) -> None:
    """Every endpoint floors both tied tables alike, or skips both, however peers pair them."""
    peers, local = groups
    chunk = _two_tied_tables("input" if peers.rank() == 0 else "output")
    optimizer = _setup(
        chunk,
        dp=local,
        peers=peers,
        threshold=threshold,
        recipe=recipe,
        pg=ProcessGroupCollection(embd=peers),
    )
    DistributedOptimizer._post_optimizer_step(optimizer)
    for table in chunk.parameters():
        torch.testing.assert_close(table, torch.tensor([row]))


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


@pytest.mark.parametrize("provide_group", [False, True], ids=["absent", "singleton"])
def test_singleton_tp_keeps_tagged_rows_whole(groups, provide_group):
    peers, local = groups
    weight = _marked([[0.25]], tensor_model_parallel=True, partition_dim=1)
    chunk = _chunk([("weight", weight)], tp_group=local if provide_group else None)
    optimizer = _setup(chunk, dp=local, peers=peers)
    optimizer._post_optimizer_step()
    assert weight.item() == 2.0


def test_singleton_dp_skips_norm_reduction(groups, monkeypatch) -> None:
    peers, local = groups
    weight = _marked([[0.25]])
    optimizer = _setup(_chunk([("weight", weight)]), dp=local, peers=peers)
    all_reduce = Mock(wraps=dist.all_reduce)
    monkeypatch.setattr(dist, "all_reduce", all_reduce)
    optimizer._post_optimizer_step()
    assert weight.item() == 2.0  # The step projected, so the zero call count is meaningful.
    assert all_reduce.call_count == 0


def test_rows_split_across_tp_rejected(tp_dp_groups) -> None:
    peers, dp, tp = tp_dp_groups
    weight = _marked([[0.25]], tensor_model_parallel=True, partition_dim=1)
    with pytest.raises(
        NotImplementedError, match=r"on rank 0: .*vector_axis='rows', TP Shard\(dim=1\)"
    ):
        _setup(_chunk([("weight", weight)], tp_group=tp), dp=dp, peers=peers)


@pytest.mark.parametrize("second_end", [19, 7], ids=["head-rows-tail", "inside-one-row"])
def test_columns_with_dp_range_cut_mid_row_on_both_ends(groups, second_end: int) -> None:
    """DP owners hold [0, 5) and [5, second_end); later elements are owned by no rank.

    The second range starts at column 1 and ends inside a row, at any world size of two or more.
    """
    peers, _ = groups
    dense = torch.tensor(
        [[3.0, 1, 4, 1], [5, 9, 2, 6], [5, 3, 5, 8], [9, 7, 9, 3], [2, 3, 8, 4], [6, 2, 6, 4]]
    )
    weight = torch.nn.Parameter(dense.clone())
    start, end = {0: (0, 5), 1: (5, second_end)}.get(peers.rank(), (0, 0))
    optimizer = _setup(
        _chunk([("weight", weight)]),
        dp=peers,
        peers=peers,
        threshold=None,
        recipe=_unit_columns,
        local_range=lambda _: (start, end),
    )
    optimizer._post_optimizer_step()
    owned = torch.zeros_like(dense)
    owned.flatten()[start:end] = weight.detach().flatten()[start:end]
    dist.all_reduce(owned, group=peers)
    masked = torch.zeros(dense.numel(), dtype=torch.float64)
    masked[:second_end] = dense.flatten()[:second_end].double()
    expected = torch.nn.functional.normalize(masked.view_as(dense), dim=0).float()
    torch.testing.assert_close(owned.flatten()[:second_end], expected.flatten()[:second_end])


@pytest.mark.parametrize("tp_dim", [0, 1], ids=["split-columns", "complete-columns"])
def test_tp_columns_across_flat_dp_ranges(tp_dp_groups, tp_dim: int) -> None:
    peers, dp, tp = tp_dp_groups
    dense = torch.tensor([[3, 0, 5, 0], [1, 0, 12, 6], [4, 0, 0, 8], [2, 0, 2, 1.0]])
    tile = dense.chunk(tp.size(), dim=tp_dim)[tp.rank()].contiguous()
    weight = torch.nn.Parameter(tile.clone())
    weight.tensor_model_parallel, weight.partition_dim = True, tp_dim
    cut = tile.numel() // 2 + 1  # Split the middle row between the first two DP owners.
    ranges = [(0, cut), (cut, tile.numel())] if dp.size() > 1 else [(0, tile.numel())]
    start, end = ranges[dp.rank()] if dp.rank() < len(ranges) else (0, 0)
    optimizer = _setup(
        _chunk([("weight", weight)], tp_group=tp),
        dp=dp,
        peers=peers,
        threshold=None,
        recipe=_unit_columns,
        local_range=lambda _: (start, end),
    )
    optimizer._post_optimizer_step()
    owned = torch.zeros_like(tile)
    owned.flatten()[start:end] = weight.detach().flatten()[start:end]
    reconstructed = torch.zeros_like(dense)
    reconstructed.chunk(tp.size(), dim=tp_dim)[tp.rank()].copy_(owned)
    dist.all_reduce(reconstructed, group=peers)
    expected = torch.nn.functional.normalize(dense.double(), dim=0)
    torch.testing.assert_close(reconstructed, expected.float())


def test_gtp_only_split_columns_match_dense_projection(tp_dp_groups):
    """Normalize columns split only across GTP, with one DP owner of each tile."""
    peers, dp, pair = tp_dp_groups
    dense = torch.tensor([[3.0, 0.0, 1.0], [4.0, 0.0, 2.0], [0.0, 0.0, 2.0], [0.0, 5.0, 4.0]])
    tile = dense.chunk(pair.size())[pair.rank()].contiguous()
    weight = torch.nn.Parameter(tile.clone())
    weight.is_gtp_weight_remat, weight.group, weight.pad_length = True, pair, 0
    owns = dp.rank() == 0
    optimizer = _setup(
        _chunk([("weight", weight)], gtp_group=pair),
        dp=dp,
        peers=peers,
        threshold=None,
        recipe=_unit_columns,
        local_range=lambda p: (0, p.numel()) if owns else (0, 0),
    )
    optimizer._post_optimizer_step()
    if owns:
        expected = torch.nn.functional.normalize(dense.double(), dim=0).float()
        torch.testing.assert_close(weight.detach(), expected.chunk(pair.size())[pair.rank()])


class _Grid(NamedTuple):
    """Eight-rank construction peers and this rank's TP, GTP, DP and crossed-GTP pair groups."""

    peers: dist.ProcessGroup
    tp: dist.ProcessGroup
    gtp: dist.ProcessGroup
    dp: dist.ProcessGroup
    crossed_gtp: dist.ProcessGroup


class _SplitColumns(NamedTuple):
    """The bound optimizer, its padded weight tile and its owned flat slice."""

    optimizer: DistributedOptimizer
    weight: torch.nn.Parameter
    owned: slice


def _pair_group(mask: int) -> dist.ProcessGroup:
    """Return this rank's pair group for an XOR mask."""
    size = dist.get_world_size()
    pairs = [[rank, rank ^ mask] for rank in range(size) if rank < (rank ^ mask)]
    return dist.new_subgroups_by_enumeration(pairs, backend="gloo", timeout=TIMEOUT)[0]


@pytest.fixture(scope="module")
def split_grid(groups) -> Iterator[_Grid]:
    """Independent eight-rank grids, with rank = tp + 2 * gtp + 4 * dp inside each grid."""
    peers, _ = groups
    size = peers.size()
    if size % 8:
        pytest.skip("requires TP=2, GTP=2 and DP=2")

    grids = [list(range(base, base + 8)) for base in range(0, size, 8)]
    grid = dist.new_subgroups_by_enumeration(grids, backend="gloo", timeout=TIMEOUT)[0]
    tp, gtp, dp = (_pair_group(mask) for mask in (1, 2, 4))
    # Cross GTP between different TP column partitions, while keeping the same tile height.
    crossed_gtp = _pair_group(3)
    try:
        yield _Grid(grid, tp, gtp, dp, crossed_gtp)
    finally:
        for group in (crossed_gtp, dp, gtp, tp, grid):
            dist.destroy_process_group(group)


def _split_column_optimizer(grid: _Grid, dense: torch.Tensor, tp_dim: int) -> _SplitColumns:
    """Bind a padded TP/GTP tile with a mid-row DP cut and one empty DP owner."""
    tp_weight = dense.chunk(grid.tp.size(), dim=tp_dim)[grid.tp.rank()]
    real_rows = tp_weight.size(0)
    tile_rows, width = 4, tp_weight.size(1)
    padded_rows = tile_rows * grid.gtp.size()
    padded = torch.full((padded_rows, width), 37.0)
    padded[:real_rows] = tp_weight
    tile = padded.chunk(grid.gtp.size())[grid.gtp.rank()]
    weight = torch.nn.Parameter(tile.bfloat16())
    weight.tensor_model_parallel, weight.partition_dim = True, tp_dim
    weight.is_gtp_weight_remat, weight.group, weight.pad_length = (
        True,
        grid.gtp,
        padded_rows - real_rows,
    )
    # Give one DP owner no elements, cut a different rank's tile in the middle of a row.
    cut = tile.numel() if (grid.tp.rank(), grid.gtp.rank()) == (1, 0) else width + 1
    start, end = (0, cut) if grid.dp.rank() == 0 else (cut, tile.numel())
    weight.main_param = tile.flatten()[start:end].clone() if start < end else None
    optimizer = _setup(
        _chunk([("weight", weight)], tp_group=grid.tp, gtp_group=grid.gtp),
        dp=grid.dp,
        peers=grid.peers,
        threshold=None,
        recipe=_unit_columns,
        local_range=lambda _: (start, end),
    )
    return _SplitColumns(optimizer, weight, slice(start, end))


@pytest.mark.parametrize(
    "tp_dim,real_rows", [(1, 5), (1, 3), (0, 5)], ids=["fc2-partial", "fc2-padding-only", "fc1"]
)
def test_split_columns_match_dense_projection(
    split_grid: _Grid, tp_dim: int, real_rows: int
) -> None:
    """Reconstruct every FP32 master element, including untouched padding, on an eight-rank grid."""
    # GTP subdivides each TP shard into two four-row tiles. Five real rows leave a partial
    # second tile; three leave the second tile entirely padding.
    height = real_rows * split_grid.tp.size() if tp_dim == 0 else real_rows
    row = torch.arange(height)[:, None]
    column = torch.arange(6)[None, :]
    dense = ((row + 1) ** 2 - (row + 2) * column + column**2).float()
    dense[:, 1] = 0
    split = _split_column_optimizer(split_grid, dense, tp_dim)
    split.optimizer._post_optimizer_step()

    # Each owner writes its own flat range into the reconstructed TP/GTP tiles.
    masters = torch.zeros(split_grid.tp.size(), split_grid.gtp.size(), *split.weight.shape)
    if split.weight.main_param is not None:
        tile = masters[split_grid.tp.rank(), split_grid.gtp.rank()]
        tile.flatten()[split.owned] = split.weight.main_param
    dist.all_reduce(masters, group=split_grid.peers)
    masters = masters.flatten(1, 2)
    actual = torch.cat(tuple(masters[:, :real_rows]), dim=tp_dim)
    expected = torch.nn.functional.normalize(dense.double(), dim=0).float()
    # Distributed FP32 sums can round differently from the dense FP64 reference.
    torch.testing.assert_close(actual, expected, atol=2e-7, rtol=2e-6)
    padding = masters[:, real_rows:]
    torch.testing.assert_close(padding, torch.full_like(padding, 37.0), rtol=0, atol=0)


@pytest.mark.parametrize("tp_dim", [1, 0], ids=["fc2", "fc1"])
def test_split_column_zero_events_count_each_logical_column_once(
    split_grid: _Grid, tp_dim: int
) -> None:
    """Count each zero column once across the TP, GTP and DP groups."""
    dense = torch.ones(5 * split_grid.tp.size() if tp_dim == 0 else 5, 6)
    dense[:, [1, 4]] = 0  # One zero in each FC2 TP partition.
    dense[:-1, 2] = 0  # Nonzero only outside the reporting GTP tile.
    split = _split_column_optimizer(split_grid, dense, tp_dim)
    split.optimizer._post_optimizer_step()
    count = split.optimizer.consume_zero_norm_skip_count()
    total = count if count is not None else torch.zeros((), dtype=torch.int64)
    dist.all_reduce(total, group=split_grid.peers)
    assert total.item() == 2


def test_split_columns_reject_crossed_gtp_partitions(split_grid: _Grid) -> None:
    """A GTP reduction group that joins two different TP column partitions fails setup."""
    weight = torch.nn.Parameter(torch.tensor([[0.25, 1.0]]))
    weight.tensor_model_parallel, weight.partition_dim = True, 1
    weight.is_gtp_weight_remat, weight.group = True, split_grid.crossed_gtp
    chunk = _chunk([("weight", weight)], tp_group=split_grid.tp, gtp_group=split_grid.crossed_gtp)
    with pytest.raises(ValueError, match="differ in reduction group"):
        _setup(
            chunk, dp=split_grid.dp, peers=split_grid.peers, threshold=None, recipe=_unit_columns
        )
