# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Model module declarations add ownership and matching names to ordinary refit."""

import gc
import warnings
import weakref
from types import SimpleNamespace

import pytest
import torch

from megatron.core import process_groups_config
from megatron.core.process_groups_config import ProcessGroupCollection, ProcessGroupFallbackWarning
from megatron.core.resharding import refit
from megatron.core.resharding.execution import _prepare_refit_dtypes
from megatron.core.resharding.planner import _extract_module_metadata, _find_source_metadata
from megatron.core.resharding.refit import _get_parallel_config, _unwrap_model_cores
from megatron.core.resharding.utils import (
    ReshardPlan,
    TransferOp,
    extract_param_metadata,
    get_refit_tensor_dict,
)
from megatron.core.transformer.module import Float16Module, MegatronModule


def groups(ranks=(0,)):
    return SimpleNamespace(tp=ranks, pp=ranks, dp=ranks, ep=ranks, expt_tp=ranks)


def linear(ranks=(0,)):
    module = torch.nn.Linear(2, 2, bias=False)
    module.pg_collection = groups(ranks)
    return module


class Composite(MegatronModule):
    def __init__(self) -> None:
        super().__init__(SimpleNamespace(num_moe_experts=None))
        self.pg_collection = groups((9,))
        self.first, self.second = linear((0, 1)), linear((2,))

    def refit_modules(self):
        return [
            ("left", self.first, self.first.pg_collection),
            ("right", self.second, self.second.pg_collection),
        ]


@pytest.fixture(autouse=True)
def group_ranks(monkeypatch):
    monkeypatch.setattr(torch.distributed, "get_process_group_ranks", lambda group: list(group))
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)


def metadata(module, offset=0):
    return _extract_module_metadata(module, 0, None, offset, {})


def test_ordinary_models_keep_native_names_and_root_ownership():
    ordinary = MegatronModule(SimpleNamespace())
    ordinary.pg_collection = groups()
    ordinary.child = linear()
    entry = metadata(ordinary)[0]
    assert entry.name == entry.resolved_name == "child.weight"
    with pytest.raises(ValueError, match="Module must have pg_collection"):
        metadata(torch.nn.Module())


def test_vit_constructor_groups_support_refit_metadata(monkeypatch):
    from megatron.core.models.vision import vit_model

    decoder_groups = []

    def decoder(**kwargs):
        decoder_groups.append(kwargs["pg_collection"])
        return torch.nn.Module()

    monkeypatch.setattr(vit_model, "HAVE_TE", True)
    monkeypatch.setattr(vit_model, "TransformerBlock", decoder)
    pg = groups((2, 3))
    model = vit_model.ViTModel(
        transformer_config=SimpleNamespace(hidden_size=2),
        transformer_layer_spec=None,
        patch_dim=1,
        img_h=1,
        img_w=1,
        ln_pre=False,
        pos_emb_type="none",
        pg_collection=pg,
    )

    entries = metadata(model)
    assert len(entries) == 1
    assert entries[0].name == "patch_embed.proj.weight"
    assert entries[0].tensor_parallel_group_ranks == [2, 3]
    assert entries[0].data_parallel_group_ranks == [2, 3]
    assert decoder_groups[0] is pg


@pytest.mark.parametrize("explicit_none", [False, True])
def test_ordinary_models_require_root_groups(explicit_none):
    model = MegatronModule(SimpleNamespace(num_moe_experts=None))
    if explicit_none:
        model.pg_collection = None
    with pytest.raises(RuntimeError, match="Source model missing pg_collection"):
        _unwrap_model_cores(model, None)
    with pytest.raises(RuntimeError, match="Target model missing pg_collection"):
        _unwrap_model_cores(None, model)


@pytest.mark.parametrize("dp", ["missing", "none"])
def test_ordinary_source_without_dp_is_filled_with_a_warning(monkeypatch, dp):
    """Until the fallback is removed, refit fills a missing source dp from the global grid and
    warns. When the warning is an error, it reads no global group and writes nothing."""
    global_group = SimpleNamespace(name="global data-parallel group")
    reads = []
    monkeypatch.setattr(
        "megatron.core.parallel_state.get_data_parallel_group",
        lambda **kwargs: reads.append(kwargs) or global_group,
    )
    monkeypatch.setattr(process_groups_config, "_warned_global_process_group_fallbacks", set())
    model = MegatronModule(SimpleNamespace(num_moe_experts=None))
    model.pg_collection = ProcessGroupCollection(tp=(0,), pp=(0,))
    if dp == "none":
        model.pg_collection.dp = None
    before = dict(vars(model.pg_collection))
    with warnings.catch_warnings():
        warnings.simplefilter("error", ProcessGroupFallbackWarning)
        with pytest.raises(ProcessGroupFallbackWarning, match="pg_collection.dp"):
            _unwrap_model_cores(model, None)
    # Later readers of the collection, such as checkpointing, must not see another grid's group.
    assert vars(model.pg_collection) == before
    assert reads == []
    with pytest.warns(
        ProcessGroupFallbackWarning, match="swap_model_weights .*`pg_collection.dp`.* 0.23"
    ):
        assert _unwrap_model_cores(model, None) == (model, None, None)
    assert model.pg_collection.dp is global_group
    assert reads == [{"with_gtp_remat": False}]


def test_ordinary_source_with_dp_reads_no_global_group(monkeypatch):
    monkeypatch.setattr(
        "megatron.core.parallel_state.get_data_parallel_group",
        lambda **kwargs: pytest.fail("Refit must not read the global DP group"),
    )
    model = MegatronModule(SimpleNamespace(num_moe_experts=None))
    model.pg_collection = groups()
    assert _unwrap_model_cores(model, None) == (model, None, None)
    assert model.pg_collection.dp == (0,)


def test_provider_supplies_matching_names_groups_and_expert_count():
    model = Composite()
    model.first.config = SimpleNamespace(num_moe_experts=8)
    entries = {entry.name: entry for entry in metadata(model, offset=3)}
    assert entries["first.weight"].resolved_name == "left.weight"
    assert entries["first.weight"].tensor_parallel_group_ranks == [3, 4]
    assert entries["second.weight"].tensor_parallel_group_ranks == [5]
    assert entries["first.weight"].num_experts == 8
    assert entries["second.weight"].num_experts is None


@pytest.mark.parametrize("root_groups", ["missing", "none", "partial"])
def test_provider_owns_groups_independently_of_root(monkeypatch, root_groups):
    model = Composite()
    if root_groups == "missing":
        del model.pg_collection
    elif root_groups == "none":
        model.pg_collection = None
    else:
        model.pg_collection.dp = None
    monkeypatch.setattr(
        "megatron.core.parallel_state.get_data_parallel_group",
        lambda **kwargs: pytest.fail("Module declarations must not read global DP groups"),
    )
    assert _unwrap_model_cores(model, None) == (model, None, None)
    assert _unwrap_model_cores(None, model) == (None, model, None)
    if root_groups == "partial":
        assert model.pg_collection.dp is None
    assert len(metadata(model)) == 2


def test_wrappers_and_pipeline_indices_only_change_matching_names():
    model = Composite()
    layer = linear()
    layer.layer_number = 7
    wrapper = Float16Module.__new__(Float16Module)
    torch.nn.Module.__init__(wrapper)
    wrapper.module = torch.nn.ModuleDict({"layers": torch.nn.ModuleList([layer])})
    wrapper.pg_collection = groups()
    model.first = wrapper
    keys = tuple(model.state_dict())
    entry = metadata(model)[0]
    assert entry.name == "first.module.layers.0.weight"
    assert entry.resolved_name == "left.layers.6.weight"
    assert dict(model.named_parameters())[entry.name] is layer.weight
    assert tuple(model.state_dict()) == keys


def test_persistent_state_coverage_and_nonpersistent_scratch():
    model = Composite()
    model.first.register_buffer("state", torch.ones(1))
    model.register_buffer("scratch", torch.zeros(1), persistent=False)
    assert {entry.name for entry in metadata(model)} == {
        "first.weight",
        "first.state",
        "second.weight",
    }
    model.register_buffer("uncovered", torch.zeros(1))
    with pytest.raises(ValueError, match="cover every parameter and persistent buffer once"):
        metadata(model)
    empty = torch.nn.Module()
    empty.refit_modules = lambda: []
    assert metadata(empty) == []


@pytest.mark.parametrize(
    "fault,match",
    [
        ("missing", "cover every parameter"),
        ("unregistered", "original model"),
        ("duplicate", "cover every parameter"),
        ("collision", "duplicate matching"),
        ("shared", "cover every parameter"),
    ],
)
def test_invalid_module_declarations_fail(fault, match):
    model = Composite()
    components = model.refit_modules()
    if fault == "missing":
        components.pop()
    elif fault == "unregistered":
        components[0] = ("left", linear(), groups())
    elif fault == "duplicate":
        components.append(components[0])
    elif fault == "collision":
        components[1] = ("left", model.second, model.second.pg_collection)
    else:
        model.second.weight = model.first.weight
    model.refit_modules = lambda: components
    with pytest.raises(ValueError, match=match):
        metadata(model)


@pytest.mark.parametrize("root", [False, True])
def test_empty_matching_prefix_preserves_native_names(root):
    model = MegatronModule(SimpleNamespace(num_moe_experts=None))
    model.pg_collection = groups()
    model.llava_model = torch.nn.Module()
    model.llava_model.language_model = linear()
    declared = model if root else model.llava_model
    model.refit_modules = lambda: [("", declared, model.pg_collection)]
    keys = tuple(model.state_dict())
    entry = metadata(model)[0]
    assert entry.name == "llava_model.language_model.weight"
    assert entry.resolved_name == (
        "llava_model.language_model.weight" if root else "language_model.weight"
    )
    assert tuple(model.state_dict()) == keys


def mimo_model():
    from megatron.core.models.mimo import MimoModel
    from megatron.core.models.mimo.submodules.vision import VisionModalitySubmodules

    model = MimoModel.__new__(MimoModel)
    torch.nn.Module.__init__(model)
    model.language_model = linear()
    tower = VisionModalitySubmodules(
        encoders={"clip": linear((1,))},
        input_projections=[linear((2,))],
        pg_collection=groups((3,)),
    )
    model.modality_submodules = torch.nn.ModuleDict({"images": tower})
    return model, tower


def test_mimo_provider_uses_actual_component_groups_and_projector_fallback():
    model, tower = mimo_model()
    entries = {entry.resolved_name: entry for entry in metadata(model)}
    assert set(entries) == {
        "language_model.weight",
        "vision_model.weight",
        "vision_projection.weight",
    }
    assert entries["vision_model.weight"].tensor_parallel_group_ranks == [1]
    assert entries["vision_projection.weight"].tensor_parallel_group_ranks == [2]
    tower.input_projections[0].pg_collection = None
    assert metadata(model)[2].tensor_parallel_group_ranks == [3]
    del tower.input_projections[0].pg_collection
    assert metadata(model)[2].tensor_parallel_group_ranks == [3]


@pytest.mark.parametrize(
    "fault,match",
    [
        ("layout", "one image encoder"),
        ("groups", "requires explicit"),
        ("language_groups", "language_model.*requires explicit"),
        ("vision_groups", "vision_model.*requires explicit"),
        ("tp", "TP group disagrees"),
        ("fp8", "Quantized component"),
        ("fp4", "Quantized component"),
        ("quant_recipe", "Quantized component"),
        ("use_kitchen", "Quantized component"),
    ],
)
def test_mimo_rejects_unsupported_metadata(fault, match):
    model, tower = mimo_model()
    if fault == "layout":
        tower.encoders["extra"] = linear()
    elif fault == "groups":
        model.language_model.pg_collection.dp = None
    elif fault == "language_groups":
        del model.language_model.pg_collection
    elif fault == "vision_groups":
        del tower.encoders["clip"].pg_collection
    elif fault == "tp":
        tower.input_projections[0].pg_collection = None
        tower.input_projections[0].tp_group = (9,)
    else:
        model.language_model.config = SimpleNamespace(**{fault: True})
    with pytest.raises(ValueError, match=match):
        metadata(model)


def test_provider_cache_reuses_equivalent_models_without_retaining_them(monkeypatch):
    monkeypatch.setattr(refit, "_plan_cache", {})
    builds = []

    def build(*args, **kwargs):
        builds.append(args)
        return ReshardPlan([], [])

    monkeypatch.setattr(refit, "build_local_reshard_plan", build)
    group = SimpleNamespace(rank=lambda: 0, size=lambda: 4)
    first = Composite()
    plan = refit._build_or_get_plan(first, None, None, group, 0, 0)
    key = _get_parallel_config(first)
    first.refit_modules = lambda: pytest.fail("Cached lookup must not enumerate modules")
    assert _get_parallel_config(first) == key
    reference = weakref.ref(first)
    builds.clear()
    del first
    gc.collect()
    assert reference() is None
    for _ in range(3):
        rebuilt = Composite()
        assert refit._build_or_get_plan(rebuilt, None, None, group, 0, 0) is plan
    assert not builds
    assert len(refit._plan_cache) == 1


@pytest.mark.parametrize("change", ["ranks", "shape", "label", "path", "experts", "layer"])
def test_provider_cache_distinguishes_metadata_changes(change):
    original, changed = Composite(), Composite()
    if change == "ranks":
        changed.first.pg_collection = groups((2, 3))
    elif change == "shape":
        changed.first.weight = torch.nn.Parameter(torch.zeros(3, 2))
    elif change == "label":
        components = changed.refit_modules()
        components[0] = ("renamed", *components[0][1:])
        changed.refit_modules = lambda: components
    elif change == "path":
        changed.renamed = changed.first
        del changed.first
        changed.refit_modules = lambda: [
            ("left", changed.renamed, changed.renamed.pg_collection),
            ("right", changed.second, changed.second.pg_collection),
        ]
    elif change == "experts":
        changed.first.config = SimpleNamespace(num_moe_experts=8)
    else:
        for model, number in ((original, 1), (changed, 2)):
            model.first.layers = torch.nn.ModuleList([linear()])
            model.first.layers[0].layer_number = number
    assert _get_parallel_config(original) != _get_parallel_config(changed)


def test_provider_cache_resolves_experts_in_the_native_rank_space(monkeypatch):
    model = Composite()
    model.first.pg_collection = groups((2, 3))
    model.first.config = SimpleNamespace(num_moe_experts=4)
    model.first.register_parameter("weight0", model.first._parameters.pop("weight"))
    model.first.weight0.allreduce = False
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 3)
    assert _get_parallel_config(model) == _get_parallel_config(model)


def test_clearing_plans_refreshes_provider_fingerprints():
    model = Composite()
    original = _get_parallel_config(model)
    model.first.weight.data = model.first.weight.data.double()
    refit.clear_plan_cache()
    rebuilt = Composite()
    rebuilt.first.weight.data = rebuilt.first.weight.data.double()
    assert _get_parallel_config(model) != original
    assert _get_parallel_config(model) == _get_parallel_config(rebuilt)


def test_tied_embedding_alias_stays_inside_its_component():
    embedding = object()
    roster = {"language.embedding.word_embeddings.weight": [embedding]}
    assert _find_source_metadata(roster, "language.output_layer.weight") == [embedding]
    assert _find_source_metadata(roster, "other.output_layer.weight") is None


@pytest.mark.parametrize("conflicting_shard", [False, True])
def test_buffer_dtypes_match_transfer_ids_across_different_storage_names(
    monkeypatch, conflicting_shard
):
    source, target = torch.nn.ModuleDict({"source_tower": torch.nn.Module()}), torch.nn.ModuleDict(
        {"inference": torch.nn.Module()}
    )
    source["source_tower"].register_buffer("state", torch.ones(2, dtype=torch.float32))
    target["inference"].register_buffer("state", torch.zeros(2, dtype=torch.bfloat16))
    old_tensors = get_refit_tensor_dict(target)
    plan = ReshardPlan(
        [TransferOp("source_tower.state", 1, True, (slice(None),), (slice(None),), task_id=7)],
        [
            TransferOp("inference.state", 0, False, (slice(None),), (slice(None),), task_id=task)
            for task in (7, 9)
        ],
    )
    calls = []

    def gather(gathered, local, group=None):
        calls.append(local)
        receive_dtype = torch.bfloat16 if len(calls) == 1 else torch.float32
        assert local == (
            {7: torch.float32},
            {
                7: (True, receive_dtype, "inference.state"),
                9: (True, receive_dtype, "inference.state"),
            },
        )
        gathered[:] = [local, ({9: torch.float16 if conflicting_shard else torch.float32}, {})]

    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 2)
    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    if conflicting_shard:
        with pytest.raises(ValueError, match="Source shards disagree on buffer dtype"):
            _prepare_refit_dtypes(plan, source, target)
        return
    _prepare_refit_dtypes(plan, source, target)
    assert target["inference"].state.dtype == torch.float32
    assert get_refit_tensor_dict(target) is not old_tensors
    assert get_refit_tensor_dict(target)["inference.state"] is target["inference"].state
    _prepare_refit_dtypes(plan, source, target)
    assert len(calls) == 2


def _sharded_parameter(tensor_parallel=True, expert_parallel=False):
    parameter = torch.nn.Parameter(torch.zeros(2, 2))
    parameter.tensor_model_parallel = tensor_parallel
    parameter.partition_dim = 0
    if expert_parallel:
        parameter.allreduce = False
    return parameter


def test_parameter_metadata_uses_the_groups_of_the_collection():
    pg_collection = ProcessGroupCollection(tp=(0, 1), pp=(0, 2), dp=(1, 3))
    entry = extract_param_metadata(_sharded_parameter(), "linear.weight", 0, pg_collection)
    assert entry.tensor_parallel_group_ranks == [0, 1]
    assert entry.pipeline_parallel_group_ranks == [0, 2]
    assert entry.data_parallel_group_ranks == [1, 3]


@pytest.mark.parametrize("field", ["tp", "pp", "dp"])
def test_parameter_metadata_rejects_an_unset_group(field):
    # An unset field reads as None: without tp, a tensor-parallel shard would be described as a
    # whole tensor, and without dp, torch.distributed would use the default group.
    groups = dict(tp=(0, 1), pp=(0,), dp=(0,))
    del groups[field]
    with pytest.raises(ValueError, match=f"pg_collection to set {field}"):
        extract_param_metadata(
            _sharded_parameter(), "linear.weight", 0, ProcessGroupCollection(**groups)
        )


def test_parameter_metadata_treats_none_tp_and_pp_as_axes_that_are_off(monkeypatch):
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 4)
    pg_collection = ProcessGroupCollection(tp=None, pp=None, dp=(0, 1))
    entry = extract_param_metadata(_sharded_parameter(), "linear.weight", 0, pg_collection)
    assert entry.tensor_parallel_group_ranks is None
    assert entry.pipeline_parallel_group_ranks == [0, 1, 2, 3]


def test_parameter_metadata_rejects_a_none_dp():
    pg_collection = ProcessGroupCollection(tp=(0,), pp=(0,), dp=None)
    with pytest.raises(ValueError, match="pg_collection.dp to be a process group"):
        extract_param_metadata(_sharded_parameter(), "linear.weight", 0, pg_collection)


@pytest.mark.parametrize("ep", ["unset", "none"])
def test_expert_parallel_parameter_metadata_rejects_a_missing_ep(ep):
    groups = dict(tp=(0,), pp=(0,), dp=(0,), expt_tp=(0,))
    if ep == "none":
        groups["ep"] = None
    with pytest.raises(ValueError, match="requires pg_collection.ep"):
        extract_param_metadata(
            _sharded_parameter(expert_parallel=True),
            "experts.weight",
            0,
            ProcessGroupCollection(**groups),
        )


def test_expert_parameter_metadata_uses_the_expert_tensor_parallel_group():
    groups = dict(tp=(0, 1), pp=(0,), dp=(0,), ep=(0, 2))
    parameter = _sharded_parameter(tensor_parallel=False, expert_parallel=True)
    entry = extract_param_metadata(
        parameter, "experts.weight", 0, ProcessGroupCollection(expt_tp=(0, 3), **groups)
    )
    assert entry.tensor_parallel_group_ranks == [0, 3]
    assert entry.expert_parallel_group_ranks == [0, 2]
    # A collection without an expert tensor-parallel group describes expert weights with tp.
    entry = extract_param_metadata(parameter, "experts.weight", 0, ProcessGroupCollection(**groups))
    assert entry.tensor_parallel_group_ranks == [0, 1]
