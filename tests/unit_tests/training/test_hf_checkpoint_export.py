# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""--also-save-hf-checkpoint: configuration rules, HF source resolution and the export routine."""

from types import SimpleNamespace
from unittest import mock

import pytest

from megatron.training import checkpointing
from megatron.training.config import CheckpointConfig


@pytest.fixture(autouse=True)
def _fresh_bridge_cache():
    checkpointing._clear_auto_bridge_cache()
    yield
    checkpointing._clear_auto_bridge_cache()


def _cfg(*, hf_source_path=None, model=None, tokenizer_model=None, **checkpoint):
    return SimpleNamespace(
        checkpoint=CheckpointConfig(hf_source_path=hf_source_path, **checkpoint),
        model=model if model is not None else SimpleNamespace(),
        tokenizer=SimpleNamespace(tokenizer_model=tokenizer_model),
    )


def test_hf_export_is_off_by_default():
    checkpoint = CheckpointConfig()
    assert checkpoint.also_save_hf_checkpoint is False
    assert checkpoint.hf_source_path is None
    assert checkpoint.hf_trust_remote_code is False
    assert checkpoint.hf_distributed_save is False
    assert checkpoint.hf_save_every_n_ranks == 1


@pytest.mark.parametrize(
    "overrides, message",
    [
        (dict(ckpt_format="fsdp_dtensor"), "fsdp_dtensor"),
        (dict(ckpt_format="torch"), "distributed checkpoint format"),
        (dict(non_persistent_ckpt_type="local"), "local non-persistent"),
    ],
)
def test_incompatible_checkpoint_settings_are_rejected(overrides, message):
    checkpoint = CheckpointConfig(also_save_hf_checkpoint=True, **overrides)
    with pytest.raises(AssertionError, match=message):
        checkpoint.validate()


def test_the_hf_settings_are_not_checked_when_the_export_is_off():
    CheckpointConfig(ckpt_format="fsdp_dtensor", hf_distributed_save=True).validate()


def test_save_every_n_ranks_must_be_positive():
    with pytest.raises(AssertionError, match="hf-save-every-n-ranks"):
        CheckpointConfig(hf_save_every_n_ranks=0).validate()


def test_the_source_comes_from_the_explicit_path_first():
    model = SimpleNamespace(extra_checkpoint_metadata={"hf_model_id": "org/recorded"})
    cfg = _cfg(hf_source_path="/explicit", model=model, tokenizer_model="org/tokenizer")
    assert checkpointing._resolve_hf_source(cfg) == "/explicit"


def test_the_source_falls_back_to_the_recorded_id_then_the_tokenizer():
    model = SimpleNamespace(extra_checkpoint_metadata={"hf_model_id": "org/recorded"})
    assert (
        checkpointing._resolve_hf_source(_cfg(model=model, tokenizer_model="org/tokenizer"))
        == "org/recorded"
    )
    assert (
        checkpointing._resolve_hf_source(_cfg(tokenizer_model="org/tokenizer")) == "org/tokenizer"
    )
    assert checkpointing._resolve_hf_source(_cfg()) is None


def test_a_missing_source_is_an_error_when_building_the_bridge():
    with pytest.raises(ValueError, match="requires an HF source"):
        checkpointing._build_auto_bridge_for_save(_cfg())


def test_the_bridge_is_built_once_per_source_and_trust_setting():
    cfg = _cfg(hf_source_path="org/model", hf_trust_remote_code=True)
    with mock.patch(
        "megatron.bridge.conversion.auto_bridge.AutoBridge.from_hf_pretrained"
    ) as build:
        first = checkpointing._build_auto_bridge_for_save(cfg)
        second = checkpointing._build_auto_bridge_for_save(cfg)
    assert first is second
    build.assert_called_once_with("org/model", trust_remote_code=True)


def test_a_recorded_revision_is_pinned_for_full_models_too():
    model = SimpleNamespace(
        extra_checkpoint_metadata={"hf_model_id": "org/recorded", "hf_model_revision": "abc"},
        hf_model_text_only=False,
    )
    with mock.patch(
        "megatron.bridge.conversion.auto_bridge.AutoBridge.from_hf_pretrained"
    ) as build:
        checkpointing._build_auto_bridge_for_save(_cfg(model=model))
    build.assert_called_once_with("org/recorded", trust_remote_code=False, revision="abc")


def test_a_recorded_revision_only_applies_to_the_recorded_source():
    model = SimpleNamespace(
        extra_checkpoint_metadata={"hf_model_id": "org/recorded", "hf_model_revision": "abc"},
        hf_model_text_only=True,
    )
    with mock.patch(
        "megatron.bridge.conversion.auto_bridge.AutoBridge.from_hf_pretrained"
    ) as build:
        checkpointing._build_auto_bridge_for_save(_cfg(model=model))
        checkpointing._clear_auto_bridge_cache()
        checkpointing._build_auto_bridge_for_save(_cfg(hf_source_path="/other", model=model))
    assert build.call_args_list[0] == mock.call(
        "org/recorded", trust_remote_code=False, text_only=True, revision="abc"
    )
    assert build.call_args_list[1] == mock.call(
        "/other", trust_remote_code=False, text_only=True
    )


def test_the_hf_weights_go_to_an_hf_subdirectory():
    assert checkpointing._hf_weights_dir("/ckpt/iter_0000010") == "/ckpt/iter_0000010/hf"


def _bridge(supports_export=True, has_save_generator=True):
    source = mock.Mock()
    if not has_save_generator:
        del source.save_generator
    bridge = mock.Mock()
    bridge._model_bridge.SUPPORTS_HF_PRETRAINED_EXPORT = supports_export
    bridge.hf_pretrained.state.source = source
    return bridge, source


def _run_export(bridge, cfg, *, rank=0, model=("chunk",)):
    with (
        mock.patch.object(checkpointing, "get_run_config", return_value=cfg),
        mock.patch.object(checkpointing, "_build_auto_bridge_for_save", return_value=bridge),
        mock.patch.object(checkpointing, "ensure_directory_exists") as ensure,
        mock.patch("torch.distributed.is_initialized", return_value=False),
    ):
        checkpointing._save_hf_weights(list(model), "/ckpt/iter_1/hf")
    return ensure


def test_the_export_goes_through_the_bridge_save_so_its_hooks_run():
    bridge, source = _bridge()
    cfg = _cfg(hf_source_path="org/model", also_save_hf_checkpoint=True)
    ensure = _run_export(bridge, cfg)
    ensure.assert_called_once_with("/ckpt/iter_1/hf", check_parent=False)
    # The bridge's own save keeps weights that are absent from the source checkpoint (such as a
    # trained router bias); a direct save_generator call would drop them.
    bridge.save_hf_pretrained.assert_called_once_with(
        ["chunk"],
        "/ckpt/iter_1/hf",
        show_progress=False,
        source_path="org/model",
        strict=False,
        distributed_save=False,
        save_every_n_ranks=1,
    )
    source.save_generator.assert_not_called()
    # save_hf_pretrained saves the artifacts itself, running the model-specific hooks.
    bridge.hf_pretrained.save_artifacts.assert_not_called()


def test_peft_exports_the_adapter_instead_of_the_full_model():
    bridge, _ = _bridge()
    peft = object()
    cfg = _cfg(
        hf_source_path="org/model",
        model=SimpleNamespace(peft=peft),
        also_save_hf_checkpoint=True,
    )
    ensure = _run_export(bridge, cfg)
    # The collective adapter writer creates the directory and propagates filesystem errors.
    ensure.assert_not_called()
    bridge.save_hf_adapter.assert_called_once_with(
        ["chunk"],
        "/ckpt/iter_1/hf",
        peft_config=peft,
        base_model_name_or_path="org/model",
        show_progress=False,
    )
    bridge.save_hf_pretrained.assert_not_called()


def test_a_distributed_save_hands_the_shard_writing_to_the_ranks():
    bridge, source = _bridge()
    cfg = _cfg(
        hf_source_path="org/model",
        also_save_hf_checkpoint=True,
        hf_distributed_save=True,
        hf_save_every_n_ranks=4,
    )
    _run_export(bridge, cfg)
    _, kwargs = bridge.save_hf_pretrained.call_args
    assert kwargs["distributed_save"] is True and kwargs["save_every_n_ranks"] == 4


def test_other_ranks_join_the_collective_save():
    bridge, source = _bridge()
    cfg = _cfg(hf_source_path="org/model", also_save_hf_checkpoint=True)
    with (
        mock.patch.object(checkpointing, "get_run_config", return_value=cfg),
        mock.patch.object(checkpointing, "_build_auto_bridge_for_save", return_value=bridge),
        mock.patch.object(checkpointing, "ensure_directory_exists") as ensure,
        mock.patch("torch.distributed.is_available", return_value=True),
        mock.patch("torch.distributed.is_initialized", return_value=True),
        mock.patch("torch.distributed.get_rank", return_value=3),
        mock.patch("torch.distributed.barrier"),
    ):
        checkpointing._save_hf_weights(["chunk"], "/ckpt/iter_1/hf")
    ensure.assert_not_called()
    bridge.save_hf_pretrained.assert_called_once()
    bridge.hf_pretrained.save_artifacts.assert_not_called()


def test_a_bridge_without_hf_export_support_is_reported():
    bridge, _ = _bridge(supports_export=False)
    with pytest.raises(NotImplementedError, match="standalone Hugging Face"):
        _run_export(bridge, _cfg(hf_source_path="org/model"))


def test_a_source_without_safetensors_support_is_reported():
    bridge, _ = _bridge(has_save_generator=False)
    with pytest.raises(RuntimeError, match="SafeTensorsStateSource"):
        _run_export(bridge, _cfg(hf_source_path="org/model"))
