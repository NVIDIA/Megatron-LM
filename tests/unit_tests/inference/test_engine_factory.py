# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Tests for the framework-facing dynamic inference engine factory."""

import warnings
from types import SimpleNamespace
from unittest.mock import MagicMock

import msgpack
import pytest
import torch

import megatron.core.inference.engine_factory as factory_module
from megatron.core.inference.config import InferenceConfig
from megatron.core.inference.disaggregation.engine import (
    DisaggDynamicInferenceEngine,
    StateHandoffDynamicInferenceEngine,
)
from megatron.core.inference.headers import Headers
from megatron.core.inference.inference_request import Status
from megatron.core.process_groups_config import ProcessGroupCollection, ProcessGroupFallbackWarning
from tests.unit_tests.test_utilities import forbid_global_process_groups


class _DynamicEngine:
    requires_recurrent_state_dummy_slot = False

    def __init__(self, *, controller, context):
        self.controller = controller
        self.context = context


@pytest.mark.asyncio
async def test_native_disagg_requires_coordinator_launch():
    engine = object.__new__(DisaggDynamicInferenceEngine)
    engine._disagg_config = object()
    with pytest.raises(ValueError, match="launch_inference_coordinator=True"):
        await engine.start_listening_to_data_parallel_coordinator(
            launch_inference_coordinator=False
        )


@pytest.mark.parametrize("native, require_claim", [(True, False), (False, False), (False, True)])
def test_prefill_reply_registers_external_ownership_or_sends_compact_native_metadata(
    native, require_claim
):
    cls = DisaggDynamicInferenceEngine if native else StateHandoffDynamicInferenceEngine
    engine = object.__new__(cls)
    engine._initialize_disaggregation_state()
    engine._require_handoff_claim = require_claim
    engine._disagg_config = object() if native else None
    engine._kv_transfer_role = "prefill"
    engine.local_metadata_ledger_enabled = False
    engine.payload_stager = None
    engine.socket_for_receiving_requests = MagicMock()
    handoff = {"request_id": 7, "block_ids": [1], "kv_meta": {"agent": "prefill"}}
    serialized = {"request_id": 7, "prompt_tokens": [1] * 16384, "disaggregated_params": handoff}
    request = SimpleNamespace(
        request_id=7,
        prompt_tokens=torch.tensor(serialized["prompt_tokens"]),
        offload_params={"destination": "payload-store"},
        status=Status.COMPLETED,
        disaggregated_params=handoff,
        serialize=MagicMock(return_value=serialized),
    )
    engine._send_requests_to_coordinator([request])
    calls = engine.socket_for_receiving_requests.mock_calls
    if native:
        assert len(calls) == 1
        request.serialize.assert_not_called()
        expected = {
            "request_id": 7,
            "disaggregated_params": handoff,
            "prompt_frame": msgpack.packb(serialized["prompt_tokens"], use_bin_type=True),
            "offload_frame": msgpack.packb(request.offload_params, use_bin_type=True),
        }
    else:
        assert msgpack.unpackb(calls[0].args[0]) == [Headers.REGISTER_KV.value, 7, require_claim]
        expected = serialized
    reply = calls[-1].args[0]
    assert msgpack.unpackb(reply[0]) == [Headers.ENGINE_REPLY.value, [[7, False]]]
    assert msgpack.unpackb(reply[1]) == expected


class _DisaggEngine(_DynamicEngine):
    requires_recurrent_state_dummy_slot = True


@pytest.fixture
def mock_pipeline(monkeypatch):
    context = MagicMock(name="context")
    wrapper = MagicMock(name="wrapper")
    controller = MagicMock(name="controller")
    monkeypatch.setattr(factory_module, "DynamicInferenceContext", MagicMock(return_value=context))
    wrapper_cls = MagicMock(return_value=wrapper)
    monkeypatch.setattr(
        factory_module, "TextGenerationController", MagicMock(return_value=controller)
    )
    monkeypatch.setattr(factory_module, "DynamicInferenceEngine", _DynamicEngine)
    monkeypatch.setattr(factory_module, "DisaggDynamicInferenceEngine", _DisaggEngine)
    configure = MagicMock()
    monkeypatch.setattr(factory_module, "configure_prebuilt_disagg_engine", configure)
    monkeypatch.setattr(
        factory_module,
        "dist",
        SimpleNamespace(
            get_world_size=MagicMock(return_value=2), get_rank=MagicMock(return_value=0)
        ),
    )
    return context, wrapper_cls, controller, configure


def _model():
    """A stand-in model whose collection sets every group that inference reads.

    No process group is created: the groups that inference runs collectives on are stand-in
    objects, and the groups whose axis may be off are None.
    """
    groups = dict.fromkeys(("ep", "cp", "expt_tp", "expt_dp", "tp_ep"))
    groups.update({name: object() for name in ("tp", "pp", "dp", "mp")})
    return SimpleNamespace(config=MagicMock(), pg_collection=ProcessGroupCollection(**groups))


@pytest.mark.parametrize("disaggregated", [False, True])
def test_builds_and_configures_engine(mock_pipeline, disaggregated):
    context, wrapper_cls, controller, configure = mock_pipeline
    config = InferenceConfig(
        disaggregation_shards="tp=1,role=prefill+tp=1,role=decode" if disaggregated else None,
        enable_prefix_caching=True,
    )
    # The factory resolves the process groups of a config without a collection from the model.
    model = _model()

    engine = factory_module.build_dynamic_inference_engine(
        model=model,
        tokenizer="tokenizer",
        inference_config=config,
        inference_wrapper_cls=wrapper_cls,
    )

    assert type(engine) is (_DisaggEngine if disaggregated else _DynamicEngine)
    assert engine.context is context
    assert engine.controller is controller
    assert config.reserve_recurrent_state_dummy_slot is disaggregated
    wrapper_cls.assert_called_once_with(model, context)
    if disaggregated:
        configure.assert_called_once_with(engine)
    else:
        configure.assert_not_called()
    assert config.disaggregation_role == ("prefill" if disaggregated else None)


@pytest.mark.parametrize("rank, role", [(0, "prefill"), (1, "decode")])
def test_disaggregation_role_is_set_before_the_context_is_built(
    mock_pipeline, monkeypatch, rank, role
):
    """The context sizes role-specific buffers (the Mamba prefix cache) from the role."""
    monkeypatch.setattr(factory_module.dist, "get_rank", MagicMock(return_value=rank))
    roles_at_build = []
    monkeypatch.setattr(
        factory_module,
        "DynamicInferenceContext",
        lambda _model_config, inference_config: roles_at_build.append(
            inference_config.disaggregation_role
        ),
    )
    config = InferenceConfig(
        disaggregation_shards="tp=1,role=prefill+tp=1,role=decode", enable_prefix_caching=True
    )

    factory_module.build_dynamic_inference_engine(
        model=_model(),
        tokenizer="tokenizer",
        inference_config=config,
        inference_wrapper_cls=MagicMock(),
    )

    assert roles_at_build == [role]


def test_config_without_collection_takes_the_collection_of_the_model(mock_pipeline, monkeypatch):
    """The context is built before the wrapper and does not hold the model, so the factory
    resolves the process groups with the model first. The context then finds the model's
    collection, not the warned fallback to the global grid."""
    context, wrapper_cls, _, _ = mock_pipeline
    collections_at_context_build = []

    def build_context(model_config, inference_config):
        collections_at_context_build.append(inference_config.pg_collection)
        return context

    monkeypatch.setattr(factory_module, "DynamicInferenceContext", build_context)
    config = InferenceConfig()
    model = _model()

    with forbid_global_process_groups(), warnings.catch_warnings():
        warnings.simplefilter("error", ProcessGroupFallbackWarning)
        factory_module.build_dynamic_inference_engine(
            model=model,
            tokenizer="tokenizer",
            inference_config=config,
            inference_wrapper_cls=wrapper_cls,
        )

    assert len(collections_at_context_build) == 1
    assert collections_at_context_build[0] is model.pg_collection
    assert config.pg_collection is model.pg_collection


def test_disaggregation_rejects_incompatible_engine_override(mock_pipeline):
    config = InferenceConfig(
        disaggregation_shards="tp=1,role=prefill+tp=1,role=decode", enable_prefix_caching=True
    )
    with pytest.raises(ValueError, match="requires a DisaggDynamicInferenceEngine"):
        factory_module.build_dynamic_inference_engine(
            model=SimpleNamespace(config=MagicMock()),
            tokenizer="tokenizer",
            inference_config=config,
            engine_cls=_DynamicEngine,
        )


def test_disaggregation_rejects_disabled_prefix_caching(mock_pipeline):
    config = InferenceConfig(disaggregation_shards="tp=1,role=prefill+tp=1,role=decode")
    with pytest.raises(ValueError, match="requires prefix caching"):
        factory_module.build_dynamic_inference_engine(
            model=SimpleNamespace(config=MagicMock()),
            tokenizer="tokenizer",
            inference_config=config,
        )


@pytest.mark.parametrize("rank, expected_mamba_gb", [(0, 8.0), (1, None)])
def test_disaggregation_drops_mamba_prefix_cache_on_decode_shards(
    mock_pipeline, monkeypatch, rank, expected_mamba_gb
):
    """A shared launch's mamba prefix-cache budget applies to prefill, not decode, shards."""
    _, wrapper_cls, _, _ = mock_pipeline
    monkeypatch.setattr(
        factory_module, "dist", SimpleNamespace(get_world_size=lambda: 2, get_rank=lambda: rank)
    )
    config = InferenceConfig(
        disaggregation_shards="tp=1,role=prefill+tp=1,role=decode",
        enable_prefix_caching=True,
        prefix_caching_mamba_gb=8.0,
    )
    factory_module.build_dynamic_inference_engine(
        model=_model(),
        tokenizer="tokenizer",
        inference_config=config,
        inference_wrapper_cls=wrapper_cls,
    )
    assert config.prefix_caching_mamba_gb == expected_mamba_gb
