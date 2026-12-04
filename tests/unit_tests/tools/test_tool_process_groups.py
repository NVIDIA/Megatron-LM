# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""The inference and embedding tools take their process groups from the model they run."""

import importlib
import sys
import types
import warnings
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from megatron.core import parallel_state, process_groups_config
from megatron.core.process_groups_config import ProcessGroupCollection, ProcessGroupFallbackWarning
from tests.unit_tests.test_utilities import Utils

_REPO_ROOT = Path(__file__).resolve().parents[3]


def _forbid_global_grid(monkeypatch, *names):
    """Make the named parallel_state accessors raise for the rest of the test."""

    def read_global_grid(*args, **kwargs):
        raise AssertionError("the tool must use the process groups of the model it runs")

    for name in names:
        monkeypatch.setattr(parallel_state, name, read_global_grid)


@pytest.fixture
def pipeline_group(request):
    """A pipeline group of `request.param` consecutive ranks on a global grid without PP."""
    pipeline_stages = request.param
    world_size = Utils.world_size
    if world_size < pipeline_stages or world_size % pipeline_stages:
        pytest.skip(f"needs a world size divisible by {pipeline_stages}")
    Utils.initialize_model_parallel(tensor_model_parallel_size=1, pipeline_model_parallel_size=1)
    group, _ = torch.distributed.new_subgroups_by_enumeration(
        [
            list(range(start, start + pipeline_stages))
            for start in range(0, world_size, pipeline_stages)
        ]
    )
    try:
        yield group
    finally:
        torch.distributed.destroy_process_group(group)
        Utils.destroy_model_parallel()


@pytest.mark.parametrize("pipeline_group", [1, 2], indirect=True)
def test_static_engine_pipeline_flag_follows_the_wrapper_group(pipeline_group, monkeypatch):
    """The static engine's pipeline flag comes from the wrapper's pipeline group.

    The global grid has no pipeline parallelism, so reading it would report a two-stage
    pipeline group as not pipeline parallel.
    """
    import tools.run_inference_performance_test as performance_test

    class FakeInferenceWrapper:
        def __init__(self, model, inference_context):
            self.pp_group = pipeline_group

    monkeypatch.setattr(performance_test, "get_tokenizer", lambda: None)
    monkeypatch.setattr(performance_test, "StaticInferenceContext", lambda *args: None)
    monkeypatch.setattr(performance_test, "GPTInferenceWrapper", FakeInferenceWrapper)
    monkeypatch.setattr(
        performance_test,
        "TextGenerationController",
        lambda inference_wrapped_model, tokenizer: SimpleNamespace(
            inference_wrapped_model=inference_wrapped_model
        ),
    )
    monkeypatch.setattr(
        performance_test,
        "StaticInferenceEngine",
        lambda text_generation_controller: SimpleNamespace(controller=text_generation_controller),
    )
    _forbid_global_grid(
        monkeypatch,
        "get_pipeline_model_parallel_group",
        "get_pipeline_model_parallel_rank",
        "get_pipeline_model_parallel_world_size",
        "is_pipeline_first_stage",
        "is_pipeline_last_stage",
    )

    engine = performance_test.get_inference_engine(
        SimpleNamespace(
            engine_type="static", inference_max_requests=1, inference_max_sequence_length=8
        ),
        model=None,
    )

    expected = pipeline_group.size() > 1
    assert engine.controller.inference_wrapped_model.model_is_pipeline_parallel is expected


class _StubGroup:
    """A process-group stand-in that reports a fixed rank and size."""

    def __init__(self, rank, size=1):
        self._rank = rank
        self._size = size

    def rank(self):
        return self._rank

    def size(self):
        return self._size


@pytest.mark.parametrize(
    "pp_rank, tp_rank, ep_rank, runs_server",
    [(0, 0, 0, True), (1, 0, 0, False), (0, 1, 0, False), (0, 0, 1, False)],
)
def test_text_generation_server_rank_follows_the_model_groups(
    monkeypatch, pp_rank, tp_rank, ep_rank, runs_server
):
    """The HTTP server runs on the first TP and EP rank of the model's first pipeline stage."""
    import tools.run_text_generation_server as server

    # The rank of a pipeline group counts only once torch.distributed is initialized.
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    _forbid_global_grid(
        monkeypatch,
        "is_pipeline_first_stage",
        "get_pipeline_model_parallel_rank",
        "get_tensor_model_parallel_rank",
        "get_expert_model_parallel_rank",
    )
    pg_collection = ProcessGroupCollection(
        pp=_StubGroup(pp_rank), tp=_StubGroup(tp_rank), ep=_StubGroup(ep_rank)
    )
    # The collection is found through wrappers such as Float16Module.
    model = SimpleNamespace(module=SimpleNamespace(pg_collection=pg_collection))

    assert server._is_server_rank(model) is runs_server


@pytest.fixture
def embed(monkeypatch):
    """The BERT embedding tool, imported with a stand-in for h5py where h5py is not installed.

    h5py is not a dependency of this repository, and the tests here open no block file, so they
    must not skip without it.
    """
    pytest.importorskip("transformers")
    have_h5py = True
    try:
        importlib.import_module("h5py")
    except ImportError:
        have_h5py = False
        monkeypatch.setitem(sys.modules, "h5py", types.ModuleType("h5py"))
    # The embedding tool imports the BERT example's model provider as a top-level module.
    monkeypatch.syspath_prepend(str(_REPO_ROOT / "examples" / "bert"))
    try:
        yield importlib.import_module("tools.bert_embedding.embed")
    finally:
        if not have_h5py:
            # Forget the tool's modules, so that a later import does not find the stand-in.
            for name in [name for name in sys.modules if name.startswith("tools.bert_embedding")]:
                del sys.modules[name]


@pytest.mark.parametrize("explicit", [True, False], ids=["explicit", "fallback"])
def test_get_blocks_by_rank_splits_over_its_group_or_the_warned_global_one(
    embed, monkeypatch, explicit
):
    """`get_blocks_by_rank` splits over the group it is given, also as a positional argument.

    Without one it still splits over the global data-parallel group, as before, and warns that
    this fallback is deprecated.
    """
    group = _StubGroup(rank=1, size=3)
    monkeypatch.setattr(
        embed, "get_blocks", lambda *args: SimpleNamespace(existing=[], missing=list(range(6)))
    )
    # The split pads the list of each rank to the longest one. Skip that all-reduce.
    monkeypatch.setattr(embed.torch.cuda, "LongTensor", torch.LongTensor)
    monkeypatch.setattr(embed.torch.distributed, "all_reduce", lambda *args, **kwargs: None)
    monkeypatch.setattr(process_groups_config, "_warned_global_process_group_fallbacks", set())

    if explicit:
        _forbid_global_grid(monkeypatch, "get_data_parallel_group")
        blocks = embed.get_blocks_by_rank("unused", 6, 1, None, None, group)
    else:
        monkeypatch.setattr(parallel_state, "get_data_parallel_group", lambda: group)
        with pytest.warns(
            ProcessGroupFallbackWarning,
            match="get_blocks_by_rank was called without `process_group`",
        ):
            blocks = embed.get_blocks_by_rank("unused", 6, 1)

    assert blocks.missing == [1, 4]
    assert blocks.n_missing_world == 6


def test_disk_embedder_splits_blocks_over_the_model_data_parallel_group(
    embed, monkeypatch, tmp_path
):
    """The block split uses the embedding model's data-parallel group, not the global one."""
    data_parallel_group = object()
    block_split_calls = []

    def get_blocks_by_rank(*args, **kwargs):
        block_split_calls.append(kwargs)
        return SimpleNamespace(missing=[])

    monkeypatch.setattr(embed, "get_blocks_by_rank", get_blocks_by_rank)
    monkeypatch.setattr(embed.torch.distributed, "barrier", lambda *args, **kwargs: None)
    _forbid_global_grid(monkeypatch, "get_data_parallel_group")

    embedder = embed.BertEmbedder.__new__(embed.BertEmbedder)
    embedder.models = [
        SimpleNamespace(pg_collection=ProcessGroupCollection(dp_gtp_remat=data_parallel_group))
    ]
    disk_embedder = embed.DiskDataParallelBertEmbedder(embedder, block_size=4)

    disk_embedder.embed_text_dataset("train", str(tmp_path), embed.TextDataset(["a", "b"]))

    assert len(block_split_calls) == 1
    assert block_split_calls[0].get("process_group") is data_parallel_group


@pytest.mark.usefixtures("run_config")
def test_bert_embedder_builds_its_model_on_the_collection_of_the_registered_grid(
    embed, monkeypatch
):
    """The embedder builds its model on the collection that pretrain() builds from the registered
    grid, so setup_model_and_optimizer() does not fall back to the global grid."""
    registered = ProcessGroupCollection(
        dp=object(),
        dp_gtp_remat=object(),
        dp_cp=object(),
        dp_cp_gtp_remat=object(),
        intra_dp_cp=object(),
    )
    monkeypatch.setattr(parallel_state, "_REGISTERED_PROCESS_GROUPS", registered)
    monkeypatch.setattr(process_groups_config, "_warned_global_process_group_fallbacks", set())
    args = SimpleNamespace(output_bert_embeddings=True)
    monkeypatch.setattr(embed, "get_args", lambda: args)
    setup = Mock(return_value=([Mock()], None, None))
    monkeypatch.setattr(embed, "setup_model_and_optimizer", setup)

    with warnings.catch_warnings():
        warnings.simplefilter("error", ProcessGroupFallbackWarning)
        embed.BertEmbedder(1, 8, "megatron", warmup=False)

    pg_collection = setup.call_args.kwargs["pg_collection"]
    assert pg_collection is not registered
    assert all(getattr(pg_collection, name) is group for name, group in vars(registered).items())


@pytest.mark.usefixtures("run_config")
def test_bert_embedder_on_an_unregistered_grid_warns_as_setup_model_and_optimizer_did(
    embed, monkeypatch
):
    """On a grid set up without registering a collection, the embedder builds its model on the
    global grid with the single warning that setup_model_and_optimizer() gave before: the
    embedder takes no pg_collection, so a warning that named it would point at an argument it
    lacks."""
    monkeypatch.setattr(parallel_state, "_REGISTERED_PROCESS_GROUPS", None)
    global_groups = ProcessGroupCollection(dp=object())
    monkeypatch.setattr(
        ProcessGroupCollection, "use_mpu_process_groups", Mock(return_value=global_groups)
    )
    monkeypatch.setattr(process_groups_config, "_warned_global_process_group_fallbacks", set())
    args = SimpleNamespace(output_bert_embeddings=True)
    monkeypatch.setattr(embed, "get_args", lambda: args)
    setup = Mock(return_value=([Mock()], None, None))
    monkeypatch.setattr(embed, "setup_model_and_optimizer", setup)

    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        embed.BertEmbedder(1, 8, "megatron", warmup=False)

    assert setup.call_args.kwargs["pg_collection"] is global_groups
    assert [
        str(warning.message).split(" was called")[0]
        for warning in record
        if issubclass(warning.category, ProcessGroupFallbackWarning)
    ] == ["setup_model_and_optimizer"]


def test_bert_embedder_takes_the_separate_all_gather_groups_of_the_registered_grid(
    embed, monkeypatch, run_config
):
    """With separate all-gather groups, the embedder takes them from the registered collection, as
    pretrain() does."""
    registered = ProcessGroupCollection(
        dp=object(),
        dp_gtp_remat=object(),
        dp_cp=object(),
        dp_cp_gtp_remat=object(),
        intra_dp_cp=object(),
        dp_cp_ag=object(),
        expt_dp_ag=object(),
    )
    monkeypatch.setattr(parallel_state, "_REGISTERED_PROCESS_GROUPS", registered)
    monkeypatch.setattr(process_groups_config, "_warned_global_process_group_fallbacks", set())
    run_config.dist.create_separate_param_all_gather_groups = True
    monkeypatch.setattr(embed, "get_args", lambda: SimpleNamespace(output_bert_embeddings=True))
    setup = Mock(return_value=([Mock()], None, None))
    monkeypatch.setattr(embed, "setup_model_and_optimizer", setup)

    with warnings.catch_warnings():
        warnings.simplefilter("error", ProcessGroupFallbackWarning)
        embed.BertEmbedder(1, 8, "megatron", warmup=False)

    pg_collection = setup.call_args.kwargs["pg_collection"]
    assert pg_collection is not registered
    assert pg_collection.dp_cp_ag is registered.dp_cp_ag
    assert pg_collection.expt_dp_ag is registered.expt_dp_ag


def test_bert_embedder_with_separate_all_gather_groups_on_an_unregistered_grid_passes_no_groups(
    embed, monkeypatch, run_config
):
    """Without a registered collection, the embedder passes no collection when separate
    all-gather groups are requested, so that setup_model_and_optimizer() raises that they are
    missing."""
    monkeypatch.setattr(parallel_state, "_REGISTERED_PROCESS_GROUPS", None)
    monkeypatch.setattr(
        ProcessGroupCollection,
        "use_mpu_process_groups",
        Mock(return_value=ProcessGroupCollection(dp=object())),
    )
    monkeypatch.setattr(process_groups_config, "_warned_global_process_group_fallbacks", set())
    run_config.dist.create_separate_param_all_gather_groups = True
    monkeypatch.setattr(embed, "get_args", lambda: SimpleNamespace(output_bert_embeddings=True))
    setup = Mock(return_value=([Mock()], None, None))
    monkeypatch.setattr(embed, "setup_model_and_optimizer", setup)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ProcessGroupFallbackWarning)
        embed.BertEmbedder(1, 8, "megatron", warmup=False)

    assert setup.call_args.kwargs["pg_collection"] is None
