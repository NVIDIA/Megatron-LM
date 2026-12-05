# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""The inference entry points build their model on the groups they are given.

get_model_for_inference() and get_dynamic_inference_engine() build the model on the collection
they are given; a caller that omits it falls back to the global grid with a
ProcessGroupFallbackWarning. The tests run without torch.distributed, with stand-ins for the model
builder and the checkpoint loader.
"""

import warnings
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from megatron.core import parallel_state, process_groups_config
from megatron.core.process_groups_config import ProcessGroupCollection, ProcessGroupFallbackWarning
from megatron.inference import utils

# The groups that get_model_for_inference passes to load_checkpoint.
CHECKPOINT_GROUPS = {
    "tp_group": "tp",
    "pp_group": "pp",
    "dp_cp_group": "dp_cp",
    "dp_group": "dp",
    "expt_dp_group": "expt_dp",
}


@pytest.fixture(autouse=True)
def fresh_warning_registry(monkeypatch):
    """Each test observes the first fallback warning of every owner."""
    monkeypatch.setattr(process_groups_config, "_warned_global_process_group_fallbacks", set())


class _Model:
    def eval(self):
        pass


def _groups():
    return ProcessGroupCollection(**{name: Mock() for name in CHECKPOINT_GROUPS.values()})


def _forbid_the_shim(monkeypatch):
    monkeypatch.setattr(
        ProcessGroupCollection,
        "use_mpu_process_groups",
        Mock(side_effect=AssertionError("the groups were rebuilt from the global grid")),
    )


@pytest.fixture
def inference(monkeypatch):
    """Stand-ins for the arguments, the run config, the model builder and the checkpoint loader."""
    args = SimpleNamespace(
        inference_ckpt_non_strict=False,
        transformer_impl="local",
        fp8_recipe=None,
        modelopt_enabled=False,
    )
    # The checkpoint to load is a setting of the run config's checkpoint section.
    run_config = SimpleNamespace(
        tokenizer=Mock(),
        checkpoint=SimpleNamespace(load="checkpoint"),
        model=SimpleNamespace(transformations=None),
    )
    built, loaded = [], []

    class Builder:
        def build_distributed_models(self, pg_collection, wrap_with_ddp):
            built.append(pg_collection)
            return [_Model()]

    monkeypatch.setattr(utils, "get_args", lambda: args)
    monkeypatch.setattr(utils, "get_run_config", lambda: run_config)
    monkeypatch.setattr(
        utils, "get_model_builder", lambda args, tokenizer_config, pg_collection: Builder()
    )
    monkeypatch.setattr(utils, "load_checkpoint", lambda **kwargs: loaded.append(kwargs))
    monkeypatch.setattr(utils, "_get_checkpoint_model_modifier", lambda args, keys: None)
    return SimpleNamespace(args=args, built=built, loaded=loaded)


@pytest.fixture
def modelopt(inference, monkeypatch):
    """The ModelOpt path, which a run config with ModelOpt transformations selects, with a
    stand-in for build_inference_models.

    Returns the run configs build_inference_models receives.
    """
    run_config = utils.get_run_config()
    monkeypatch.setattr(run_config.model, "transformations", Mock())
    received = []

    def build_inference_models(cfg):
        received.append(cfg)
        return [_Model()]

    monkeypatch.setattr(utils, "build_inference_models", build_inference_models, raising=False)
    return received


def test_the_given_collection_builds_and_loads_the_model(inference, monkeypatch):
    _forbid_the_shim(monkeypatch)
    pg_collection = _groups()

    with warnings.catch_warnings():
        warnings.simplefilter("error", ProcessGroupFallbackWarning)
        utils.get_model_for_inference(pg_collection=pg_collection)

    assert inference.built == [pg_collection]
    for argument, field in CHECKPOINT_GROUPS.items():
        assert inference.loaded[0][argument] is getattr(pg_collection, field)


def test_without_a_collection_it_warns_and_uses_the_global_grid(inference, monkeypatch):
    global_groups = _groups()
    shim = Mock(return_value=global_groups)
    monkeypatch.setattr(ProcessGroupCollection, "use_mpu_process_groups", shim)

    with pytest.warns(
        ProcessGroupFallbackWarning,
        match="get_model_for_inference was called without `pg_collection`",
    ):
        utils.get_model_for_inference()

    shim.assert_called_once_with()
    assert inference.built == [global_groups]


def test_modelopt_accepts_the_registered_collection(inference, modelopt, monkeypatch):
    """The ModelOpt builder accepts the registered groups and loads with those of the model."""
    _forbid_the_shim(monkeypatch)
    registered = _groups()
    monkeypatch.setattr(parallel_state, "_REGISTERED_PROCESS_GROUPS", registered)

    with warnings.catch_warnings():
        warnings.simplefilter("error", ProcessGroupFallbackWarning)
        utils.get_model_for_inference(pg_collection=registered)

    assert modelopt == [utils.get_run_config()]
    assert all(inference.loaded[0][argument] is None for argument in CHECKPOINT_GROUPS)


def test_modelopt_rejects_other_collections(inference, modelopt, monkeypatch):
    monkeypatch.setattr(parallel_state, "_REGISTERED_PROCESS_GROUPS", _groups())

    with pytest.raises(ValueError, match="Custom inference process groups are not supported"):
        utils.get_model_for_inference(pg_collection=_groups())

    assert modelopt == []


@pytest.fixture
def engine_parts(monkeypatch):
    """Stand-ins for what get_dynamic_inference_engine() builds around the model."""
    monkeypatch.setattr(utils, "get_tokenizer", lambda: "tokenizer")
    monkeypatch.setattr(
        utils, "get_inference_config_from_model_and_args", lambda model, args: "config"
    )
    monkeypatch.setattr(utils, "build_dynamic_inference_engine", lambda **kwargs: kwargs)


def test_the_dynamic_engine_builds_its_model_on_the_given_collection(engine_parts, monkeypatch):
    pg_collection = _groups()
    requested = []
    monkeypatch.setattr(utils, "get_args", lambda: SimpleNamespace())
    monkeypatch.setattr(
        utils, "get_model_for_inference", lambda **kwargs: requested.append(kwargs) or "model"
    )

    engine = utils.get_dynamic_inference_engine(pg_collection=pg_collection)

    assert requested == [{"pg_collection": pg_collection}]
    assert engine["model"] == "model"


def test_the_dynamic_engine_without_groups_warns_and_uses_the_global_grid(
    inference, engine_parts, monkeypatch
):
    """It does not take the registered collection, which a framework may register partially."""
    monkeypatch.setattr(
        parallel_state, "_REGISTERED_PROCESS_GROUPS", ProcessGroupCollection(tp=Mock())
    )
    global_groups = _groups()
    monkeypatch.setattr(
        ProcessGroupCollection, "use_mpu_process_groups", Mock(return_value=global_groups)
    )

    with pytest.warns(
        ProcessGroupFallbackWarning,
        match="get_model_for_inference was called without `pg_collection`",
    ):
        utils.get_dynamic_inference_engine()

    assert inference.built == [global_groups]
