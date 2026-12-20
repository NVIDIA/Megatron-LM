# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import argparse
import json
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import Mock, create_autospec

import numpy as np
import pytest
import torch

import megatron.core.optimizer as optimizer_factory
from megatron.core import parallel_state
from megatron.core.distributed import DistributedDataParallel, DistributedDataParallelConfig
from megatron.core.optimizer import (
    _get_megatron_optimizer_based_on_param_groups,
    get_megatron_optimizer,
)
from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer
from megatron.core.optimizer.optimizer import MixedPrecisionOptimizer, copy_optimizer_param_metadata
from megatron.core.optimizer.optimizer_config import OptimizerConfig
from megatron.core.optimizer.param_norm_constraints import (
    EmbeddingMinNorm,
    EmbeddingMinNormRecipe,
    ParamNormCheck,
    ParamNormConstraint,
    ParamNormPlan,
    _bind_param_norm_constraint,
    _collect_param_norm_constraints,
)
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.layers import VocabParallelEmbedding
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.training.arguments import _add_regularization_args
from tests.unit_tests.test_utilities import Utils


def _chunk(*params):
    """A model chunk without TP or GTP groups, as a single-rank DDP chunk would have."""
    chunk = torch.nn.ParameterList(params)
    chunk.tp_group = chunk.gtp_remat_group = None
    chunk.config = SimpleNamespace(tensor_model_parallel_size=1, gtp_weight_remat_size=1)
    return chunk


def _fake_distributed_optimizer(
    embedding,
    *,
    min_norm,
    start=0,
    end=None,
    owns_shard=True,
    data_parallel_rank=0,
    optimizer_instance_id=0,
    registered=True,
):
    if end is None:
        end = embedding.numel()
    param_range = SimpleNamespace(start=start, end=end)
    embedding.is_word_embedding_parameter = True
    return SimpleNamespace(
        config=SimpleNamespace(
            embedding_min_norm=min_norm, use_precision_aware_optimizer_no_fp8_or_ds_fp8=False
        ),
        optimizer=SimpleNamespace(param_groups=[{"params": [embedding]}]),
        buffers=[SimpleNamespace(params=[embedding])],
        model_chunks=[_chunk(embedding) if registered else _chunk()],
        _param_norm_plan=None,
        model_param_gbuf_map={embedding: object()} if owns_shard else {},
        data_parallel_group=SimpleNamespace(rank=lambda: data_parallel_rank, size=lambda: 2),
        distributed_optimizer_instance_id=optimizer_instance_id,
        _get_model_param_range_map=lambda _: {"param": param_range},
    )


def _initialize_embedding_min_norm(optimizer):
    optimizer._local_param_range = lambda param: DistributedOptimizer._local_param_range(
        optimizer, param
    )
    DistributedOptimizer._configure_param_norm_constraints(optimizer, None)


def test_embedding_min_norm_projects_split_master_shard(monkeypatch):
    """A flat DP shard may begin and end in the middle of embedding rows."""
    full_master = torch.tensor(
        [[0.3, 0.4, 0.1, 0.0], [0.2, 0.0, 0.0, 0.0], [2.0, 0.0, 0.0, 0.0]], dtype=torch.float32
    )
    start, end = 2, 9
    embedding = torch.nn.Parameter(torch.zeros_like(full_master, dtype=torch.bfloat16))
    embedding.main_param = full_master.flatten()[start:end].clone()
    optimizer = _fake_distributed_optimizer(embedding, min_norm=1.0, start=start, end=end)

    local_indices = torch.arange(start, end).div(embedding.shape[1], rounding_mode="floor")
    local_sums = torch.zeros(embedding.shape[0], dtype=torch.float32)
    local_sums.scatter_add_(0, local_indices, embedding.main_param.square())
    remote_sums = full_master.square().sum(dim=1) - local_sums
    observed_groups = []

    def fake_all_reduce(row_sums, *, group):
        observed_groups.append(group)
        row_sums.add_(remote_sums)

    monkeypatch.setattr(torch.distributed, "all_reduce", fake_all_reduce)
    monkeypatch.setattr(
        "megatron.core.optimizer.distrib_optimizer.tensor_parallel.gtp_local_pad_zero_count",
        lambda *_: 0,
    )
    _initialize_embedding_min_norm(optimizer)

    DistributedOptimizer._post_optimizer_step(optimizer)

    expected = full_master.clone()
    norms = expected.norm(dim=1, keepdim=True)
    expected.mul_(torch.where((norms > 0) & (norms < 1.0), 2.0 / norms, 1.0))
    torch.testing.assert_close(embedding.main_param, expected.flatten()[start:end])
    assert observed_groups == [optimizer.data_parallel_group]
    # The transform owns the FP32 master; ordinary optimizer staging updates this BF16 copy later.
    assert torch.count_nonzero(embedding) == 0


@pytest.mark.parametrize(
    "min_norm",
    [1.0, np.float64(1.0), np.float32(1.0)],
    ids=["float", "numpy-float64", "numpy-float32"],
)
def test_embedding_min_norm_leaves_zero_at_and_above_threshold_unchanged(
    monkeypatch, min_norm: float | np.floating
):
    full_master = torch.tensor(
        [[0.0, 0.0], [0.6, 0.8], [0.3, 0.4], [1.5, 0.0]], dtype=torch.float32
    )
    embedding = torch.nn.Parameter(torch.zeros_like(full_master, dtype=torch.bfloat16))
    embedding.main_param = full_master.flatten().clone()
    optimizer = _fake_distributed_optimizer(embedding, min_norm=min_norm)

    monkeypatch.setattr(torch.distributed, "all_reduce", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        "megatron.core.optimizer.distrib_optimizer.tensor_parallel.gtp_local_pad_zero_count",
        lambda *_: 0,
    )
    _initialize_embedding_min_norm(optimizer)

    DistributedOptimizer._post_optimizer_step(optimizer)
    DistributedOptimizer._post_optimizer_step(optimizer)

    expected = torch.tensor([[0.0, 0.0], [0.6, 0.8], [1.2, 1.6], [1.5, 0.0]], dtype=torch.float32)
    torch.testing.assert_close(embedding.main_param.view_as(expected), expected)
    stats = DistributedOptimizer._consume_embedding_min_norm_stats(optimizer)
    torch.testing.assert_close(stats, torch.tensor([1.0, 8.0, 2.25, 2.0], dtype=torch.float64))
    assert DistributedOptimizer._consume_embedding_min_norm_stats(optimizer) is None


def test_embedding_min_norm_projects_an_integer_threshold_as_its_float_value():
    """Validation compares float(threshold), so projection must use that value too.

    Above 2**53, an integer and its float value can round to different float32 values. The
    first row tests the comparison with the threshold, and the second the target norm. Rules
    with equal keys must give tied copies bitwise-equal rows, so the check is exact.
    """
    threshold = 2**53 + 2**29 + 1
    norms = torch.tensor([2.0**53, 1.0])
    torch.testing.assert_close(
        EmbeddingMinNorm(threshold).multipliers(norms),
        EmbeddingMinNorm(float(threshold)).multipliers(norms),
        rtol=0,
        atol=0,
    )


def test_embedding_min_norm_nonowner_still_enters_collective(monkeypatch):
    embedding = torch.nn.Parameter(torch.zeros(3, 2, dtype=torch.bfloat16))
    embedding.main_param = None
    optimizer = _fake_distributed_optimizer(embedding, min_norm=1.0, owns_shard=False)
    calls = []
    padding_calls = 0

    def fake_all_reduce(row_sums, *, group):
        calls.append((row_sums, row_sums.clone(), group))
        row_sums.fill_(4.0)

    def fake_padding(*_args):
        nonlocal padding_calls
        padding_calls += 1
        return 0

    monkeypatch.setattr(torch.distributed, "all_reduce", fake_all_reduce)
    monkeypatch.setattr(
        "megatron.core.optimizer.distrib_optimizer.tensor_parallel.gtp_local_pad_zero_count",
        fake_padding,
    )
    _initialize_embedding_min_norm(optimizer)

    DistributedOptimizer._post_optimizer_step(optimizer)
    DistributedOptimizer._post_optimizer_step(optimizer)

    assert padding_calls == 1
    assert len(calls) == 2
    assert calls[0][0] is calls[1][0] is optimizer._param_norm_plan.entries[0].square_sums
    torch.testing.assert_close(calls[0][1], torch.zeros(3))
    torch.testing.assert_close(calls[1][1], torch.zeros(3))
    assert all(call[2] is optimizer.data_parallel_group for call in calls)


@pytest.mark.parametrize(
    ("data_parallel_rank", "optimizer_instance_id", "shared", "registered"),
    [(1, 0, False, True), (0, 1, False, True), (0, 0, True, True), (0, 0, False, False)],
    ids=["dp-replica", "optimizer-instance", "tied-copy", "missing-from-chunks"],
)
def test_embedding_min_norm_projects_every_owned_copy_and_reports_once(
    monkeypatch, data_parallel_rank, optimizer_instance_id, shared, registered
):
    """Every owned copy is projected; DP replicas, other instances and tied copies don't report.

    As on main, a weight in this optimizer's groups and buffers is floored even when no model
    chunk enumerates it.
    """
    embedding = torch.nn.Parameter(torch.zeros(1, 2, dtype=torch.bfloat16))
    embedding.main_param = torch.tensor([0.21, 0.0])
    # At 0.21, deriving the delta from the rounded multiplier changes the FP32 result.
    expected_squared_delta = (2.0 - embedding.main_param[0]).square().item()
    embedding.shared = shared
    optimizer = _fake_distributed_optimizer(
        embedding,
        min_norm=1.0,
        data_parallel_rank=data_parallel_rank,
        optimizer_instance_id=optimizer_instance_id,
        registered=registered,
    )
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        "megatron.core.optimizer.distrib_optimizer.tensor_parallel.gtp_local_pad_zero_count",
        lambda *_: 0,
    )
    _initialize_embedding_min_norm(optimizer)

    DistributedOptimizer._post_optimizer_step(optimizer)

    torch.testing.assert_close(embedding.main_param, torch.tensor([2.0, 0.0]))
    stats = DistributedOptimizer._consume_embedding_min_norm_stats(optimizer)
    reports = data_parallel_rank == 0 == optimizer_instance_id and not shared
    if reports:
        assert stats.tolist() == [1, 1, expected_squared_delta, 0]
    else:
        assert stats is None


def test_embedding_min_norm_excludes_complete_gtp_padding_rows(monkeypatch):
    full_master = torch.tensor([[0.25, 0.0], [2.0, 0.0], [0.1, 0.2]], dtype=torch.float32)
    embedding = torch.nn.Parameter(torch.zeros_like(full_master, dtype=torch.bfloat16))
    embedding.main_param = full_master.flatten().clone()
    optimizer = _fake_distributed_optimizer(embedding, min_norm=1.0)

    monkeypatch.setattr(torch.distributed, "all_reduce", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        "megatron.core.optimizer.distrib_optimizer.tensor_parallel.gtp_local_pad_zero_count",
        lambda *_: embedding.shape[1],
    )
    _initialize_embedding_min_norm(optimizer)

    DistributedOptimizer._post_optimizer_step(optimizer)

    expected = torch.tensor([[2.0, 0.0], [2.0, 0.0], [0.1, 0.2]], dtype=torch.float32)
    torch.testing.assert_close(embedding.main_param.view_as(expected), expected)


def test_embedding_recipe_selects_trainable_input_and_tied_copy():
    model = torch.nn.ModuleList([torch.nn.Embedding(2, 3) for _ in range(4)])
    for table in model[:3]:
        table.weight.is_word_embedding_parameter = True
    model[1].weight.shared = True
    model[2].weight.requires_grad_(False)
    selected = EmbeddingMinNormRecipe(0.75)(model)
    assert [c.parameter for c in selected] == [model[0].weight, model[1].weight]
    assert all(c.vector_axis == "rows" for c in selected)


@pytest.mark.parametrize("output_axis", ["rows", "columns"])
def test_shared_weight_declarations_must_agree_on_vector_axis(output_axis):
    """Collection merges equal declarations of a shared weight and rejects others before binding."""
    embedding = torch.nn.Embedding(2, 3)
    output = torch.nn.Linear(3, 2, bias=False)
    output.weight = embedding.weight
    rule = EmbeddingMinNorm(1.0)

    def recipe(chunk):
        axis = "rows" if chunk is embedding else output_axis
        return [ParamNormConstraint(chunk.weight, rule, vector_axis=axis)]

    if output_axis == "columns":
        with pytest.raises(
            ValueError,
            match=r"Conflicting norm constraints for chunk1\.weight: "
            r"\('rows', .*\) != \('columns', ",
        ):
            _collect_param_norm_constraints([embedding, output], recipe)
    else:
        (constraint,) = _collect_param_norm_constraints([embedding, output], recipe)
        assert constraint.parameter is embedding.weight


@pytest.mark.parametrize(
    ("shape", "attrs", "local_range", "error", "match"),
    [
        ((2, 2, 2), {}, None, NotImplementedError, "N-D"),
        ((2, 2), dict(allreduce=False), None, NotImplementedError, "expert"),
        ((2, 2), dict(pipeline_parallel=True), None, NotImplementedError, "pipeline"),
        ((2, 2), dict(flextron_router_pp_sync=True), None, NotImplementedError, "pipeline"),
        ((2, 2), dict(grouped=True), None, NotImplementedError, "grouped"),
        ((2,), {}, None, ValueError, "2-D weight"),
        ((2, 0), {}, None, ValueError, "nonempty rows"),
        ((2, 2), dict(tensor_model_parallel=True, partition_dim=2), None, ValueError, "0 or 1"),
        ((2, 2), dict(tensor_model_parallel=True), None, ValueError, "0 or 1"),
        ((2, 2), dict(is_gtp_weight_remat=True), None, ValueError, "Missing gtp_remat group"),
        ((2, 2), {}, (1, 5), ValueError, "outside"),
    ],
    ids=[
        "3-d",
        "expert",
        "pp-replica",
        "flextron-router",
        "grouped",
        "1-d",
        "zero-width",
        "tp-dim",
        "no-tp-dim",
        "no-gtp",
        "range",
    ],
)
def test_binder_rejects_unimplemented_layouts_and_invalid_inputs(
    shape, attrs, local_range, error, match, monkeypatch
):
    weight = torch.nn.Parameter(torch.ones(shape))
    for key, value in attrs.items():
        setattr(weight, key, value)
    monkeypatch.setattr(  # Stands in for a Transformer Engine grouped tensor.
        "megatron.core.optimizer.param_norm_constraints.is_grouped_tensor",
        lambda tensor: getattr(tensor, "grouped", False),
    )
    constraint = ParamNormConstraint(weight, EmbeddingMinNorm(1.0), vector_axis="rows", name="w")
    with pytest.raises(error, match=match):
        _bind_param_norm_constraint(
            constraint,
            chunk=_chunk(),
            local_range=lambda _: local_range or (0, 0),
            data_parallel_group=SimpleNamespace(size=lambda: 1),
        )


def test_embedding_min_norm_disabled_is_noop(monkeypatch):
    embedding = torch.nn.Parameter(torch.zeros(1, 2, dtype=torch.bfloat16))
    embedding.main_param = torch.tensor([0.25, 0.0])
    optimizer = _fake_distributed_optimizer(embedding, min_norm=None)
    monkeypatch.setattr(
        torch.distributed,
        "all_reduce",
        lambda *_args, **_kwargs: pytest.fail("disabled norm floor communicated"),
    )

    DistributedOptimizer._configure_param_norm_constraints(optimizer, None)
    DistributedOptimizer._post_optimizer_step(optimizer)

    torch.testing.assert_close(embedding.main_param, torch.tensor([0.25, 0.0]))
    assert DistributedOptimizer._consume_embedding_min_norm_stats(optimizer) is None


def test_precision_aware_optimizer_rejects_floor_before_binding():
    # The one-dimensional parameter would raise a different error if binding ran first.
    optimizer = _fake_distributed_optimizer(torch.nn.Parameter(torch.ones(2)), min_norm=1.0)
    optimizer.config.use_precision_aware_optimizer_no_fp8_or_ds_fp8 = True
    with pytest.raises(ValueError, match="^embedding_min_norm requires optimizer-managed FP32"):
        _initialize_embedding_min_norm(optimizer)


def test_post_optimizer_transform_runs_before_model_copy():
    events = []
    optimizer = SimpleNamespace(
        config=SimpleNamespace(timers=None, reuse_grad_buf_for_mxfp8_param_ag=False),
        is_stub_optimizer=False,
        optimizer=SimpleNamespace(step=lambda: events.append("inner-step")),
        _post_optimizer_step=lambda: events.append("post-step"),
        _copy_main_params_to_model_params=lambda: events.append("model-copy"),
    )

    assert MixedPrecisionOptimizer.step_with_ready_grads(optimizer)
    assert events == ["inner-step", "post-step", "model-copy"]


@pytest.mark.parametrize(
    ("overlap_param_gather", "expected"),
    [
        (False, ["inner-step", "post-step", "param-buffer-copy"]),
        (True, ["inner-step", "post-step"]),
    ],
)
def test_post_optimizer_transform_precedes_mxfp8_staging(overlap_param_gather, expected):
    """Overlap defers staging, while the synchronous MXFP8 path stages the floored master."""
    events = []
    optimizer = SimpleNamespace(
        config=SimpleNamespace(
            timers=None,
            reuse_grad_buf_for_mxfp8_param_ag=True,
            overlap_param_gather=overlap_param_gather,
        ),
        is_stub_optimizer=False,
        optimizer=SimpleNamespace(step=lambda: events.append("inner-step")),
        _post_optimizer_step=lambda: events.append("post-step"),
        _copy_main_params_to_param_buffer=lambda: events.append("param-buffer-copy"),
    )

    assert MixedPrecisionOptimizer.step_with_ready_grads(optimizer)
    assert events == expected


def test_stub_optimizer_does_not_run_post_optimizer_transform():
    events = []
    optimizer = SimpleNamespace(
        config=SimpleNamespace(timers=None, reuse_grad_buf_for_mxfp8_param_ag=False),
        is_stub_optimizer=True,
        optimizer=SimpleNamespace(step=lambda: events.append("inner-step")),
        _post_optimizer_step=lambda: events.append("post-step"),
        _copy_main_params_to_model_params=lambda: events.append("model-copy"),
    )

    assert MixedPrecisionOptimizer.step_with_ready_grads(optimizer)
    assert events == []


def test_overflow_skips_optimizer_step_and_post_transform():
    events = []
    optimizer = SimpleNamespace(
        config=SimpleNamespace(timers=None),
        prepare_grads=lambda: True,
        step_with_ready_grads=lambda: events.append("step-with-ready-grads"),
    )

    assert MixedPrecisionOptimizer.step(optimizer) == (False, None, None)
    assert events == []


@pytest.mark.parametrize("value", [0.0, -1.0, float("inf"), float("nan")])
def test_embedding_min_norm_rejects_nonpositive_or_nonfinite_values(value):
    with pytest.raises(ValueError, match="finite positive"):
        OptimizerConfig(embedding_min_norm=value).validate()


def test_embedding_min_norm_rejects_tensor_threshold():
    """Tensor thresholds are rejected; every projection step would read them from the device."""
    with pytest.raises(TypeError, match="threshold must be a real number, not Tensor"):
        EmbeddingMinNorm(torch.tensor(1.0)).validation_key()


def test_embedding_min_norm_rejects_optimizer_cuda_graph():
    with pytest.raises(ValueError, match="optimizer_cuda_graph"):
        OptimizerConfig(embedding_min_norm=1.0, optimizer_cuda_graph=True).validate()


@pytest.mark.parametrize("offload_fraction", [0.0, 0.5, 1.0])
def test_embedding_min_norm_rejects_optimizer_cpu_offload(offload_fraction):
    with pytest.raises(ValueError, match="CPU offload"):
        OptimizerConfig(
            embedding_min_norm=1.0,
            optimizer_cpu_offload=True,
            optimizer_offload_fraction=offload_fraction,
            use_precision_aware_optimizer=True,
        ).validate()


def test_embedding_min_norm_rejects_non_distributed_embedding_optimizer():
    embedding = torch.nn.Parameter(torch.zeros(2, 2, dtype=torch.bfloat16))
    embedding.is_word_embedding_parameter = True
    groups = [{"params": [embedding]}]
    assert ParamNormCheck.owner_error(OptimizerConfig(), [], groups, "replicated adam") is None

    with pytest.raises(ValueError, match="distributed optimizer, but .* replicated adam"):
        _get_megatron_optimizer_based_on_param_groups(
            OptimizerConfig(embedding_min_norm=1.0, bf16=True), model_chunks=[], param_groups=groups
        )


@pytest.mark.parametrize("case", ["stub", "active", "direct"])
def test_factory_registers_distributed_optimizer_once(monkeypatch, case):
    """Every optimizer built for a factory check contributes one plan, including real stubs."""
    chunk = torch.nn.Linear(2, 2, bias=False)
    chunk.ddp_config = DistributedDataParallelConfig()
    config = OptimizerConfig(use_distributed_optimizer=True, lr=0.1)
    params, plan, dp = [], None, object()
    if case == "active":
        params, plan = [{"params": [chunk.weight]}], ParamNormPlan(())
        monkeypatch.setattr(optimizer_factory, "USING_PYTORCH_OPTIMIZER", True)
        monkeypatch.setattr(
            optimizer_factory,
            "DistributedOptimizer",
            Mock(return_value=SimpleNamespace(_param_norm_plan=plan, is_stub_optimizer=False)),
        )
    else:
        # Exercise the real stub constructor without allocating the base class's CUDA buffers.
        monkeypatch.setattr(MixedPrecisionOptimizer, "__init__", lambda *_: None)
    check = None if case == "direct" else Mock(spec=ParamNormCheck)
    optimizer = _get_megatron_optimizer_based_on_param_groups(
        config,
        [chunk],
        params,
        data_parallel_group=dp,
        pg_collection=ProcessGroupCollection(),
        param_norm_check=check,
    )
    assert optimizer._param_norm_plan is plan
    if check is not None:
        check.record_distributed_optimizer.assert_called_once_with(plan, dp, stub=case == "stub")


@pytest.fixture
def factory_peers(request):
    """Use a bounded Gloo group for the factory's setup exchanges."""
    dist = torch.distributed
    timeout = timedelta(seconds=30)
    if dist.is_initialized():
        peers = dist.new_group(backend="gloo", timeout=timeout)
    else:
        if Utils.world_size == 1:
            store, rank, size = dist.HashStore(), 0, 1
        else:
            store, rank, size = next(dist.rendezvous("env://", timeout=timeout))
        # Consecutive tests can share torchrun's store, so give each group its own keys.
        dist.init_process_group(
            "gloo",
            store=dist.PrefixStore(request.node.nodeid, store),
            rank=rank,
            world_size=size,
            timeout=timeout,
        )
        peers = dist.group.WORLD
    try:
        yield peers
    finally:
        dist.destroy_process_group(peers)


def test_muon_rejects_constrained_parameter_without_factory_check(monkeypatch, factory_peers):
    model = torch.nn.Linear(2, 2, bias=False)
    model.weight.is_word_embedding_parameter = True
    monkeypatch.setattr(optimizer_factory, "HAVE_EMERGING_OPTIMIZERS", True)
    with pytest.raises(
        ValueError, match="^A parameter norm recipe .* weight is optimized by replicated muon$"
    ):
        optimizer_factory._get_megatron_emerging_optimizer(
            OptimizerConfig(optimizer="muon", embedding_min_norm=1.0),
            [model],
            {},
            ProcessGroupCollection(),
            factory_peers,
        )


def test_fsdp_muon_adam_receives_factory_norm_check(monkeypatch, factory_peers):
    """An FSDP v2 chunk with the floor disabled can assign its weight to Muon's Adam fallback."""
    model = torch.nn.Linear(2, 2, bias=False)
    model.weight.use_muon = False
    build_adam = Mock(return_value=SimpleNamespace())
    monkeypatch.setattr(optimizer_factory, "HAVE_EMERGING_OPTIMIZERS", True)
    monkeypatch.setattr(optimizer_factory, "FullyShardedDataParallelV2", torch.nn.Linear)
    monkeypatch.setattr(optimizer_factory, "is_te_min_version", lambda *_: True)
    monkeypatch.setattr(
        optimizer_factory, "_get_megatron_optimizer_based_on_param_groups", build_adam
    )
    get_megatron_optimizer(
        OptimizerConfig(optimizer="muon", muon_split_qkv=False),
        [model],
        pg_collection=ProcessGroupCollection(),
        param_group_process_group=factory_peers,
    )
    kwargs = build_adam.call_args.kwargs
    assert kwargs["config"].optimizer == "adam"
    assert kwargs["param_norm_check"].process_group is factory_peers


def test_megatron_fsdp_v2_rejects_floor_even_without_muon_wrappers(
    monkeypatch, factory_peers
) -> None:
    """The empty Muon route builds no FullyShardedOptimizer, so the factory rejects the floor."""
    model = torch.nn.Linear(2, 2)
    model.requires_grad_(False)  # No parameter group, so no wrapper would be built.
    monkeypatch.setattr(optimizer_factory, "FullyShardedDataParallelV2", torch.nn.Linear)
    monkeypatch.setattr(optimizer_factory, "HAVE_EMERGING_OPTIMIZERS", True)
    monkeypatch.setattr(optimizer_factory, "_get_default_param_overrides", lambda *_: {})
    config = OptimizerConfig(
        optimizer="muon",
        muon_split_qkv=False,
        embedding_min_norm=1.0 if factory_peers.rank() == 0 else None,
    )
    with pytest.raises(
        ValueError,
        match="setup failed on rank 0: embedding_min_norm is not supported with Megatron FSDP",
    ):
        get_megatron_optimizer(
            config,
            [model],
            pg_collection=ProcessGroupCollection(),
            param_group_process_group=factory_peers,
        )


@pytest.mark.parametrize(
    "route,error,match",
    [
        ("mimo", NotImplementedError, "param_norm_recipe is not supported by the MIMO optimizer"),
        ("cuda-graph", ValueError, "does not support optimizer_cuda_graph"),
        ("fsdp-v1", ValueError, "param_norm_recipe is not supported with Megatron FSDP"),
        ("fsdp-v2", ValueError, "param_norm_recipe is not supported with Megatron FSDP"),
    ],
    ids=["mimo", "cuda-graph", "fsdp-v1", "fsdp-v2"],
)
def test_factory_rejects_incompatible_caller_recipe(
    monkeypatch, factory_peers, route: str, error: type[Exception], match: str
) -> None:
    """An explicit recipe still trips the guard when the numeric floor flag is unset."""
    model = torch.nn.Linear(2, 2).requires_grad_(False)
    if route == "mimo":
        monkeypatch.setattr("megatron.core.models.mimo.model.base.MimoModel", torch.nn.Linear)
        monkeypatch.setattr(
            "megatron.core.models.mimo.optimizer.get_mimo_optimizer",
            lambda *_: pytest.fail("dispatched a MIMO model with a recipe"),
        )
    elif route == "fsdp-v1":
        model.ddp_config = DistributedDataParallelConfig(use_megatron_fsdp=True)
    elif route == "fsdp-v2":
        monkeypatch.setattr(optimizer_factory, "FullyShardedDataParallelV2", torch.nn.Linear)
    monkeypatch.setattr(optimizer_factory, "HAVE_EMERGING_OPTIMIZERS", True)
    monkeypatch.setattr(optimizer_factory, "_get_default_param_overrides", lambda *_: {})
    config = OptimizerConfig(
        optimizer="muon", muon_split_qkv=False, optimizer_cuda_graph=route == "cuda-graph"
    )
    with pytest.raises(error, match=match):
        get_megatron_optimizer(
            config,
            [model],
            pg_collection=ProcessGroupCollection(),
            param_group_process_group=factory_peers,
            param_norm_recipe=lambda chunk: (),
        )


@pytest.mark.parametrize(
    "floor_rank,match",
    [
        (0, "embedding_min_norm is not supported with optimizer_cuda_graph"),
        (1, "A parameter norm recipe does not support optimizer_cuda_graph"),
    ],
)
def test_factory_shares_cuda_graph_errors_across_selectors(
    factory_peers, floor_rank: int, match: str
) -> None:
    """Both selectors are invalid. Every peer must receive rank 0's error without timing out."""
    peers = factory_peers
    if peers.size() < 2:
        pytest.skip("requires a floor on one rank and a recipe on another")
    model = torch.nn.Linear(2, 2, bias=False)
    model.ddp_config = DistributedDataParallelConfig(use_distributed_optimizer=True)
    use_floor = peers.rank() == floor_rank
    config = OptimizerConfig(
        use_distributed_optimizer=True,
        optimizer_cuda_graph=True,
        embedding_min_norm=1.0 if use_floor else None,
    )
    pg = ProcessGroupCollection(
        dp=peers, dp_cp=peers, mp=peers, expt_dp=None, tp_ep_pp=None, intra_dist_opt=peers
    )
    with pytest.raises(ValueError, match=f"setup failed on rank 0: {match}"):
        get_megatron_optimizer(
            config,
            [model],
            pg_collection=pg,
            use_gloo_process_groups=False,
            param_group_process_group=peers,
            param_norm_recipe=None if use_floor else lambda chunk: (),
        )


def test_conflicting_rank_skips_stage_local_flag_validation(monkeypatch, factory_peers) -> None:
    """A NaN floor on one stage still produces the selector conflict on every peer."""
    monkeypatch.setattr(optimizer_factory, "HAVE_EMERGING_OPTIMIZERS", True)
    monkeypatch.setattr(optimizer_factory, "_get_default_param_overrides", lambda *_: {})
    config = OptimizerConfig(
        optimizer="muon",
        muon_split_qkv=False,
        embedding_min_norm=float("nan") if factory_peers.rank() == 0 else None,
    )
    with pytest.raises(ValueError, match="setup failed on rank 0: .*cannot both be set"):
        get_megatron_optimizer(
            config,
            [torch.nn.Linear(2, 2).requires_grad_(False)],
            pg_collection=ProcessGroupCollection(),
            param_group_process_group=factory_peers,
            param_norm_recipe=lambda chunk: (),
        )


def test_conflicting_ranks_validate_shared_config(monkeypatch, factory_peers) -> None:
    """With both selectors on every rank, every rank raises the shared Muon config error."""
    monkeypatch.setattr(optimizer_factory, "HAVE_EMERGING_OPTIMIZERS", True)
    monkeypatch.setattr(optimizer_factory, "_get_default_param_overrides", lambda *_: {})
    config = OptimizerConfig(
        optimizer="muon", muon_split_qkv=False, muon_split_qkv_per_head=True, embedding_min_norm=1.0
    )
    with pytest.raises(ValueError, match="muon_split_qkv_per_head requires"):
        get_megatron_optimizer(
            config,
            [torch.nn.Linear(2, 2).requires_grad_(False)],
            pg_collection=ProcessGroupCollection(),
            param_group_process_group=factory_peers,
            param_norm_recipe=lambda chunk: (),
        )


def test_factory_validates_flag_without_recipe(monkeypatch, factory_peers) -> None:
    """An invalid floor on a stage with no selected rows must reach every peer."""
    monkeypatch.setattr(optimizer_factory, "HAVE_EMERGING_OPTIMIZERS", True)
    monkeypatch.setattr(optimizer_factory, "_get_default_param_overrides", lambda *_: {})
    last = factory_peers.size() - 1
    config = OptimizerConfig(
        optimizer="muon",
        muon_split_qkv=False,
        embedding_min_norm=float("nan") if factory_peers.rank() == last else None,
    )
    match = f"setup failed on rank {last}: embedding_min_norm must be a finite positive value"
    with pytest.raises(ValueError, match=match):
        get_megatron_optimizer(
            config,
            [torch.nn.Linear(2, 2).requires_grad_(False)],
            pg_collection=ProcessGroupCollection(),
            param_group_process_group=factory_peers,
        )


def test_factory_names_muon_owner_of_caller_recipe(monkeypatch, factory_peers):
    monkeypatch.setattr(optimizer_factory, "HAVE_EMERGING_OPTIMIZERS", True)
    monkeypatch.setattr(optimizer_factory, "_get_default_param_overrides", lambda *_: {})
    monkeypatch.setattr(
        optimizer_factory,
        "_create_emerging_optimizer",
        create_autospec(optimizer_factory._create_emerging_optimizer, return_value=(None, None)),
    )
    monkeypatch.setattr(optimizer_factory, "FP32Optimizer", lambda *_: SimpleNamespace())
    monkeypatch.setattr(optimizer_factory, "ChainedOptimizer", list)
    last = factory_peers.size() - 1
    recipe = EmbeddingMinNormRecipe(1.0)
    model = torch.nn.Linear(3, 2, bias=False)
    model.weight.is_word_embedding_parameter = factory_peers.rank() == last
    with pytest.raises(ValueError, match=f"on rank {last}: .*optimized by replicated muon"):
        get_megatron_optimizer(
            OptimizerConfig(optimizer="muon", muon_split_qkv=False),
            [model],
            pg_collection=ProcessGroupCollection(),
            param_group_process_group=factory_peers,
            param_norm_recipe=recipe,
        )


def test_muon_route_accepts_floor_without_ddp_wrapper(monkeypatch, factory_peers):
    """A floor on rank 0 permits unwrapped and DDP chunks. FSDP v1 fails on every peer."""
    monkeypatch.setattr(optimizer_factory, "HAVE_EMERGING_OPTIMIZERS", True)
    monkeypatch.setattr(optimizer_factory, "_get_default_param_overrides", lambda *_: {})
    config = OptimizerConfig(
        optimizer="muon",
        muon_split_qkv=False,
        embedding_min_norm=1.0 if factory_peers.rank() == 0 else None,
    )
    frozen = torch.nn.Linear(2, 2).requires_grad_(False)  # No parameter group to build.
    groups = dict(pg_collection=ProcessGroupCollection(), param_group_process_group=factory_peers)
    get_megatron_optimizer(config, [frozen], **groups)
    frozen.ddp_config = DistributedDataParallelConfig(use_megatron_fsdp=False)
    get_megatron_optimizer(config, [frozen], **groups)
    frozen.ddp_config = DistributedDataParallelConfig(use_megatron_fsdp=True)
    with pytest.raises(
        ValueError,
        match="setup failed on rank 0: embedding_min_norm is not supported with Megatron FSDP",
    ):
        get_megatron_optimizer(config, [frozen], **groups)


def test_embedding_min_norm_cli_flag():
    parser = argparse.ArgumentParser()
    _add_regularization_args(parser)

    assert parser.parse_args([]).embedding_min_norm is None
    assert parser.parse_args(["--embedding-min-norm", "0.75"]).embedding_min_norm == 0.75


def test_copy_optimizer_metadata_preserves_word_embedding_marker():
    source = torch.empty(1)
    source.is_word_embedding_parameter = True
    destination = torch.empty_like(source)

    copy_optimizer_param_metadata(destination, source)

    assert destination.is_word_embedding_parameter is True


@pytest.fixture
def ddp_embedding(request):
    if not torch.cuda.is_available():
        pytest.skip("requires the CUDA distributed optimizer")
    pp_size = getattr(request, "param", 1)
    if Utils.world_size % pp_size:
        pytest.skip(f"requires a world size divisible by {pp_size} pipeline stages")
    # Exercise DP at two ranks and both TP and DP on larger even-sized launches.
    tp_size = 2 if pp_size == 1 and Utils.world_size >= 4 and Utils.world_size % 2 == 0 else 1
    Utils.initialize_model_parallel(
        tensor_model_parallel_size=tp_size, pipeline_model_parallel_size=pp_size
    )
    try:
        config = TransformerConfig(
            num_layers=pp_size,
            hidden_size=64,
            num_attention_heads=2,
            tensor_model_parallel_size=tp_size,
            pipeline_model_parallel_size=pp_size,
            pipeline_dtype=torch.bfloat16,
            bf16=True,
            params_dtype=torch.bfloat16,
            perform_initialization=False,
        )
        model = VocabParallelEmbedding(256, 64, init_method=torch.nn.init.zeros_, config=config)
        torch.nn.init.constant_(model.weight, 1 / 32)  # Every row has norm 1/4.
        model.weight.is_word_embedding_parameter = True
        yield DistributedDataParallel(
            config, DistributedDataParallelConfig(use_distributed_optimizer=True), model
        )
    finally:
        Utils.destroy_model_parallel()


def test_direct_optimizer_applies_embedding_floor(ddp_embedding):
    """DistributedOptimizer floors marked weights in its groups and buffers, as on main."""
    weight = ddp_embedding.module.weight
    config = OptimizerConfig(
        bf16=True, use_distributed_optimizer=True, embedding_min_norm=1.0, clip_grad=0.0
    )
    optimizer = DistributedOptimizer(
        torch.optim.AdamW([weight], lr=0.0),
        config,
        grad_scaler=None,
        init_state_fn=None,
        model_chunks=[ddp_embedding],
        per_model_buffers={0: ddp_embedding.buffers},
        data_parallel_group=ddp_embedding.intra_dp_cp_group,
        data_parallel_group_gloo=None,
        data_parallel_group_idx=0,
        distributed_optimizer_instance_id=0,
    )
    weight.main_grad.zero_()
    assert optimizer.step()[0]
    # With lr=0 every row keeps norm 1/4 until the floor rescales it to 2.
    norms = weight.float().norm(dim=1)
    torch.testing.assert_close(norms, torch.full_like(norms, 2.0))


@pytest.mark.parametrize(
    ("threshold", "use_dp_group"),
    [(None, False), (1.0, False), (1.0, True)],
    ids=["disabled", "world", "dp-construction-group"],
)
def test_embedding_floor_through_optimizer_builder(
    threshold, use_dp_group, ddp_embedding, tmp_path, monkeypatch
):
    """The factory binds only when enabled and checks once; a step publishes the FP32 masters."""
    model = ddp_embedding.module
    lr = 1 / 64
    if use_dp_group:
        # A DP construction group holds every fragment of its TP tile's rows, so each TP tile
        # can use its own threshold; TP partitions outside the group are not compared.
        threshold += parallel_state.get_tensor_model_parallel_rank()
    config = OptimizerConfig(
        bf16=True,
        use_distributed_optimizer=True,
        lr=lr,
        adam_beta1=0.0,
        adam_beta2=0.0,
        adam_eps=0.0,
        weight_decay=0.0,
        clip_grad=0.0,
        embedding_min_norm=threshold,
        config_logger_dir=str(tmp_path),
    )
    calls = []
    for owner, method in [(ParamNormPlan, "build"), (ParamNormCheck, "validate")]:
        original = getattr(owner, method)
        monkeypatch.setattr(
            owner,
            method,
            lambda *args, _f=original, _m=method, **kwargs: calls.append(_m) or _f(*args, **kwargs),
        )
    optimizer = get_megatron_optimizer(
        config,
        [ddp_embedding],
        param_group_process_group=ddp_embedding.dp_cp_group if use_dp_group else None,
    )
    assert calls == (["validate"] if threshold is None else ["build", "validate"])
    log_path = tmp_path / f"DistributedOptimizer.rank_{parallel_state.get_all_ranks()}.iter0.json"
    assert json.loads(log_path.read_text())
    [distributed_optimizer] = optimizer.chained_optimizers
    plan = distributed_optimizer._param_norm_plan
    assert plan is None if threshold is None else len(plan.entries) == 1

    # With zero moments, zero epsilon and gradients of +-1, Adam subtracts exactly lr * grad.
    # Identical inputs on every rank, with distinct rows in each TP and DP shard.
    signs = torch.randint(2, (256, 64), device="cpu", generator=torch.Generator().manual_seed(17))
    grad = signs.to(device=model.weight.device, dtype=torch.float32) * 2 - 1
    vocab = slice(model.vocab_start_index, model.vocab_end_index)
    model.weight.main_grad.copy_(grad[vocab])
    assert optimizer.step()[0]

    expected = 1 / 32 - lr * grad
    if threshold is not None:  # Every row is below the threshold after Adam.
        expected = 2 * threshold * torch.nn.functional.normalize(expected, dim=1)
    local = expected[vocab]
    start, end = distributed_optimizer._local_param_range(model.weight)
    if start < end:
        [master] = optimizer.get_parameters()
        torch.testing.assert_close(master, local.flatten()[start:end])
    torch.testing.assert_close(model.weight, local.bfloat16(), rtol=0, atol=0)


@pytest.mark.parametrize("ddp_embedding", [2], indirect=True, ids=["pp2"])
@pytest.mark.parametrize(
    ("tied", "model_group"),
    [(False, False), (True, False), (True, True)],
    ids=["untied", "tied", "tied-model-group"],
)
def test_embedding_floor_enabled_only_on_input_stage(ddp_embedding, tied, model_group):
    """An untied input-only floor trains; a tied one fails setup on both stages.

    If the optimizer's group collection omits the embedding group, the model's names it.
    """
    input_stage = parallel_state.is_pipeline_first_stage()
    weight = ddp_embedding.module.weight
    weight.is_word_embedding_parameter = input_stage or tied
    weight.shared_embedding = tied
    pg_collection = None
    if model_group:  # As a LanguageModule holds it.
        pg_collection = ProcessGroupCollection.use_mpu_process_groups()
        ddp_embedding.module.embd_group = pg_collection.embd
        del pg_collection.embd
    config = OptimizerConfig(
        bf16=True,
        use_distributed_optimizer=True,
        lr=0.0,
        clip_grad=0.0,
        embedding_min_norm=1.0 if input_stage else None,
    )

    # Bound the wait if one stage skips the optimizer setup check.
    peers = torch.distributed.new_group(backend="gloo", timeout=timedelta(seconds=30))
    groups = dict(pg_collection=pg_collection, param_group_process_group=peers)
    try:
        if tied:
            with pytest.raises(ValueError, match="differ in tied group"):
                get_megatron_optimizer(config, [ddp_embedding], **groups)
            return
        optimizer = get_megatron_optimizer(config, [ddp_embedding], **groups)
        # Both stages must finish setup before either enters optimizer-step collectives.
        torch.distributed.barrier(group=peers)
    finally:
        torch.distributed.destroy_process_group(peers)

    weight.main_grad.zero_()
    assert optimizer.step()[0]
    norms = weight.float().norm(dim=1)
    torch.testing.assert_close(norms, torch.full_like(norms, 2.0 if input_stage else 0.25))
