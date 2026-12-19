# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Check norm plans and their setup agreement on two or more Gloo ranks."""

import os
from collections.abc import Callable, Iterable
from dataclasses import replace
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
import torch
import torch.distributed as dist
from torch.distributed.tensor import Shard

from megatron.core.models.mimo.model.base import MimoModel
from megatron.core.optimizer import (
    _get_megatron_optimizer_based_on_param_groups,
    _get_param_groups,
    get_megatron_optimizer,
)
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
    def __init__(
        self, rule: norm_binding.ParamNormRule = norm_binding.EmbeddingMinNorm(1.0)
    ) -> None:
        self.rule = rule

    def __call__(self, chunk: torch.nn.Module) -> list[norm_binding.ParamNormConstraint]:
        return [norm_binding.ParamNormConstraint.rows(p, self.rule) for p in chunk.parameters()]


class _SelectOnRanks(_RowsRecipe):
    def __init__(self, *ranks: int) -> None:
        super().__init__()
        self.ranks = ranks

    def __call__(self, chunk: torch.nn.Module) -> list[norm_binding.ParamNormConstraint]:
        return super().__call__(chunk) if dist.get_rank() in self.ranks else []


class _KeyRule(norm_binding.ParamNormRule):
    def __init__(self, key: object) -> None:
        self.key = key

    def validation_key(self) -> object:
        return self.key

    def multipliers(self, norms: torch.Tensor) -> torch.Tensor:
        return torch.ones_like(norms)


class _TargetNorm(norm_binding.EmbeddingMinNorm):
    def __init__(self, target: float) -> None:
        super().__init__(target)

    def validation_key(self) -> tuple:
        return (self.threshold,)

    def multipliers(self, norms: torch.Tensor) -> torch.Tensor:
        return torch.where(norms > 0, self.threshold / norms, 1.0)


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


def test_recipe_selections_must_agree_across_tied_stages(groups) -> None:
    peers, local = groups
    chunk = _chunk([("weight", _marked([[0.25]], shared_embedding=True))])
    with pytest.raises(ValueError, match="differ in tied group"):
        _setup(
            chunk,
            dp=local,
            peers=peers,
            threshold=None,
            recipe=_SelectOnRanks(0),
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
    [((1,), ("([1], (('stage_weight',", "EmbeddingMinNorm")), ((), ("selected no parameters",))],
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


def test_layout_roles_add_reduction_groups(groups, monkeypatch):
    """A role table entry that splits rows over TP adds a TP reduction."""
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
    assert entry.reduction_groups == (peers,)
    DistributedOptimizer._post_optimizer_step(optimizer)
    torch.testing.assert_close(weight, torch.tensor([[value / 0.5 * 2]]))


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
