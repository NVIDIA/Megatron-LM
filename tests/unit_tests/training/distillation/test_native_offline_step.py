# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Native offline KD uses shared batching without constructing legacy CLI args."""

from functools import partial
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from megatron.core.context_parallel import ContextParallelBatch
from megatron.core.datasets.gpt_dataset import GPTDatasetConfig
from megatron.training import api
from megatron.training.config import LogitsLoadConfig, LogitsSaveConfig, OfflineDistillationConfig
from megatron.training.forward_steps import llm_step, offline_kd_step
from megatron.training.models import GPTModelConfig, HybridModelConfig


def _dataset_config():
    return GPTDatasetConfig(
        random_seed=1234,
        sequence_length=16,
        reset_position_ids=False,
        reset_attention_mask=False,
        eod_mask_loss=False,
        create_attention_mask=False,
    )


@pytest.mark.parametrize("tp_rank", [0, 1])
def test_tp0_interception_precedes_transfer_and_broadcast(run_config, monkeypatch, tp_rank):
    cfg = run_config
    cfg.model.transformer.sequence_packing_scheduler = None
    cfg.model.transformer.dynamic_context_parallel = False
    cfg.model.transformer.sequence_parallel = False
    monkeypatch.setattr(llm_step, "get_run_config", lambda: cfg)
    monkeypatch.setattr(llm_step, "mtp_on_this_rank", lambda **kwargs: False)
    monkeypatch.setattr(llm_step, "is_pp_first_stage", lambda group: True)
    monkeypatch.setattr(llm_step, "is_pp_last_stage", lambda group: True)
    monkeypatch.setattr(llm_step, "is_vp_first_stage", lambda *args: True)
    monkeypatch.setattr(llm_step, "is_vp_last_stage", lambda *args: True)
    monkeypatch.setattr(torch.distributed, "get_global_rank", lambda group, rank: 0)
    events = []
    monkeypatch.setattr(
        torch.Tensor, "cuda", lambda tensor, **kwargs: events.append("transfer") or tensor
    )
    sample = {"tokens": torch.ones(1, 8, dtype=torch.long)}

    def transform(batch):
        assert batch["tokens"].device.type == "cpu"
        events.append("transform")
        return {**batch, "tokens": batch["tokens"] + 1}

    def broadcast(batch, **kwargs):
        events.append("broadcast")
        assert kwargs["seq_length"] == 8
        assert kwargs["micro_batch_size"] == 3
        assert kwargs["has_cu_seqlens"]
        if tp_rank == 0:
            assert torch.all(batch["tokens"] == 2)
        else:
            assert batch == {}
        return batch

    monkeypatch.setattr(llm_step, "get_batch_on_this_tp_rank", broadcast)
    monkeypatch.setattr(llm_step, "flatten_batch_for_packed_sequences", lambda batch: batch)
    monkeypatch.setattr(
        llm_step,
        "get_batches_on_this_cp_rank",
        lambda batch, **kwargs: ContextParallelBatch.from_single_layout(
            cfg.model.transformer.linear_cp_layout, batch, None
        ),
    )
    tp = MagicMock()
    tp.rank.return_value = tp_rank
    cp = MagicMock()
    cp.size.return_value = 1
    groups = SimpleNamespace(tp=tp, cp=cp, pp=MagicMock())
    llm_step.get_batch(
        iter([sample]) if tp_rank == 0 else None,
        pg_collection=groups,
        vp_stage=None,
        _tp0_batch_transform=transform,
        _batch_options={
            "seq_length": 8,
            "micro_batch_size": 3,
            "has_cu_seqlens": True,
            "create_attention_mask_in_dataloader": False,
            "use_per_sequence_balancing": True,
        },
    )
    assert events == (["transform", "transfer", "broadcast"] if tp_rank == 0 else ["broadcast"])


@pytest.mark.parametrize("hybrid", [False, True])
@pytest.mark.parametrize(
    "mode",
    [
        "v2-load",
        "v3-load",
        "corpus-load",
        pytest.param("v2-save", marks=pytest.mark.skip(reason="V2 dumping is disabled")),
        "v3-save",
    ],
)
def test_native_step_pairs_inputs_targets_boundaries_and_loss(
    run_config, monkeypatch, hybrid, mode
):
    from megatron.training.distillation import logits_saver, v3_runtime

    cfg = run_config
    if hybrid:
        cfg.model = HybridModelConfig(transformer=cfg.model.transformer, vocab_size=128)
    loading = mode.endswith("load")
    paired = not mode.startswith("v2")
    cfg.offline_distillation = OfflineDistillationConfig(
        student_load=(
            LogitsLoadConfig(
                directory="cache",
                format=2 if mode == "v2-load" else 3,
                corpus_blend="blend.json" if mode == "corpus-load" else None,
            )
            if loading
            else None
        ),
        teacher_save=(None if loading else LogitsSaveConfig(directory="cache")),
    )
    monkeypatch.setattr(offline_kd_step, "get_run_config", lambda: cfg)
    monkeypatch.setattr(llm_step, "get_run_config", lambda: cfg)
    monkeypatch.setattr(llm_step, "get_timers", MagicMock())
    monkeypatch.setattr(llm_step, "stimer", MagicMock())
    monkeypatch.setattr(llm_step, "update_seqlen_stats_from_cu_seqlens", lambda _: None)
    events = []
    boundaries = torch.tensor([0, 4], dtype=torch.int32)
    padded_boundaries = torch.tensor([0, 8], dtype=torch.int32)
    mask = torch.ones(1, 4)
    cp_batch = ContextParallelBatch.from_single_layout(
        cfg.model.transformer.linear_cp_layout,
        {"loss_mask": mask, "cu_seqlens": boundaries, "cu_seqlens_padded": padded_boundaries},
        None,
    )
    saver = MagicMock()
    saver.set_current_cu_seqlens.side_effect = lambda value: events.append(("boundaries", value))
    monkeypatch.setattr(logits_saver, "get_logits_saver", lambda: saver)
    monkeypatch.setattr(
        v3_runtime,
        "on_tp0_batch",
        lambda batch, **kwargs: events.append(("inputs", kwargs)) or batch,
    )
    monkeypatch.setattr(
        v3_runtime, "stage_targets", lambda **kwargs: events.append(("targets", kwargs))
    )
    replay_options = {"seq_length": 4}
    monkeypatch.setattr(v3_runtime, "replay_batch_options", lambda: replay_options)

    def batch(_iterator, **kwargs):
        transform = kwargs.get("_tp0_batch_transform")
        if transform is not None:
            transform({"tokens": torch.zeros(1, 4, dtype=torch.long)})
        assert kwargs.get("_batch_options") == (replay_options if paired and loading else None)
        return cp_batch

    monkeypatch.setattr(llm_step, "get_batch", batch)
    model = MagicMock(pg_collection=object(), vp_stage=2, training=True)
    output = torch.ones(1, 4)
    model.side_effect = lambda **kwargs: events.append(("model", kwargs)) or output
    loss = MagicMock(return_value=(torch.tensor(4.0), torch.tensor(4), {}))
    factory = MagicMock(return_value=loss)
    monkeypatch.setattr(offline_kd_step, "build_loss_func", factory)
    step = offline_kd_step.build_forward_step(cfg)
    for _ in range(2):
        events.clear()
        result, loss_callback = step(None, model)
        assert result is output
        loss_callback(result)
        loss.assert_called_with(mask, output, model=model)
        names = [event[0] for event in events]
        assert names == (
            (["inputs"] if paired else [])
            + (["targets"] if paired and loading else [])
            + ["boundaries", "model"]
        )
        assert events[-2][1] is padded_boundaries
        if paired:
            assert events[0][1] == {"hybrid": hybrid, "vp_stage": 2}
        assert ("cp_batch" in events[-1][1]) == hybrid
    factory.assert_called_once_with(cfg)


def test_replay_validation_uses_validation_layout_without_staging_targets(run_config, monkeypatch):
    from megatron.training.distillation import v3_runtime

    cfg = run_config
    cfg.offline_distillation = OfflineDistillationConfig(
        student_load=LogitsLoadConfig(directory="cache")
    )
    cfg.data.dataset = _dataset_config()
    cfg.model.transformer.max_seq_length_per_sample = 64
    cfg.train.micro_batch_size = 8
    cfg.validation.eval_micro_batch_size = 2
    monkeypatch.setattr(offline_kd_step, "get_run_config", lambda: cfg)
    shared = MagicMock(return_value=(object(), object()))
    monkeypatch.setattr(llm_step, "forward_step", shared)
    batch_options = MagicMock()
    monkeypatch.setattr(v3_runtime, "replay_batch_options", batch_options)
    loss = object()
    model = SimpleNamespace(training=False)
    offline_kd_step.forward_step(None, model, loss_func=loss)
    assert shared.call_args.kwargs["_batch_options"] == {
        "seq_length": 16,
        "micro_batch_size": 2,
        "has_cu_seqlens": False,
        "create_attention_mask_in_dataloader": False,
        "use_per_sequence_balancing": False,
    }
    assert "_tp0_batch_transform" not in shared.call_args.kwargs
    assert shared.call_args.kwargs["_before_forward"].keywords == {"replay": False}
    batch_options.assert_not_called()


@pytest.mark.parametrize("model_type", [GPTModelConfig, HybridModelConfig])
@pytest.mark.parametrize("paired", [False, True])
def test_native_api_selects_kd_step_and_validation_only_provider(
    run_config, monkeypatch, model_type, paired
):
    from megatron.training.distillation.v3_datasets import build_validation_datasets

    cfg = run_config
    cfg.model = model_type(transformer=cfg.model.transformer, vocab_size=128)
    cfg.offline_distillation = OfflineDistillationConfig(
        student_load=LogitsLoadConfig(directory="cache", format=3 if paired else 2)
    )
    if paired:
        cfg.data.dataset = None
    else:
        cfg.data.dataset = _dataset_config()
    monkeypatch.setattr(cfg, "validate", lambda: None)
    monkeypatch.setattr(api, "set_run_config", lambda config: None)
    loop = MagicMock()
    monkeypatch.setattr(api, "pretrain_loop", loop)
    loss = object()
    monkeypatch.setattr(offline_kd_step, "build_loss_func", lambda config: loss)
    api.pretrain(cfg, llm_step.forward_step)
    args = loop.call_args.args
    step = args[3]
    assert isinstance(step, partial)
    assert step.func is offline_kd_step.forward_step
    assert step.keywords["loss_func"] is loss
    assert (args[1].func is build_validation_datasets) == paired
    assert args[1].is_distributed
    if paired:
        # Non-VPP startup calls the provider with only sample counts; VPP startup
        # overrides the same default with its virtual stage number.
        from megatron.training.distillation import v3_runtime

        monkeypatch.setattr(v3_runtime, "use_hybrid_layout", MagicMock())
        cfg.validation.eval_iters = 0
        cfg.validation.full_validation = False
        assert args[1]([8, 0, 0]) == (None, None, None)
        assert partial(args[1], vp_stage=2)([8, 0, 0]) == (None, None, None)


def test_recipe_runner_selects_offline_step(run_config, monkeypatch):
    from examples.bridge.recipes import run_recipe

    cfg = run_config
    cfg.offline_distillation = OfflineDistillationConfig(
        student_load=LogitsLoadConfig(directory="cache")
    )
    loaded = []

    def load(path):
        loaded.append(path)
        return (lambda: cfg) if path == "test:recipe" else offline_kd_step.forward_step

    monkeypatch.setattr(run_recipe, "_load_callable", load)
    pretrain = MagicMock()
    monkeypatch.setattr(api, "pretrain", pretrain)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)
    run_recipe.main(["--recipe", "test:recipe"])
    assert loaded == ["test:recipe", "megatron.training.forward_steps.offline_kd_step:forward_step"]
    pretrain.assert_called_once_with(cfg, offline_kd_step.forward_step)


def test_native_api_keeps_online_kd_rejection(run_config):
    run_config.distillation = object()
    run_config.data.dataset = _dataset_config()
    with pytest.raises(ValueError, match="do not support online"):
        api.pretrain(run_config, partial(llm_step.forward_step))


def test_native_api_rejects_offline_vlm_before_launch(run_config, monkeypatch):
    class VLMConfig(HybridModelConfig):
        vision_config: object = None

    run_config.model = VLMConfig(transformer=run_config.model.transformer, vocab_size=128)
    run_config.offline_distillation = OfflineDistillationConfig(
        student_load=LogitsLoadConfig(directory="cache")
    )
    run_config.data.dataset = _dataset_config()
    loop = MagicMock()
    monkeypatch.setattr(api, "pretrain_loop", loop)
    with pytest.raises(ValueError, match="not VLMs"):
        api.pretrain(run_config, offline_kd_step.forward_step)
    loop.assert_not_called()


@pytest.mark.parametrize("base", [GPTModelConfig, HybridModelConfig])
def test_text_bridge_subclasses_are_accepted_by_native_offline_kd_and_recipe_runner(
    run_config, monkeypatch, base
):
    from examples.bridge.recipes import run_recipe
    from megatron.training.distillation.native_config import validate_native_config
    from megatron.training.models import is_text_model_config

    class TextBridgeConfig(base):
        hf_model_text_only: bool = False

    class VLMBridgeConfig(base):
        freeze_vision_model: bool = False

    cfg = run_config
    cfg.model = TextBridgeConfig(transformer=cfg.model.transformer, vocab_size=128)
    cfg.model.transformer.max_seq_length_per_sample = 16
    cfg.offline_distillation = OfflineDistillationConfig(
        student_load=LogitsLoadConfig(directory="cache")
    )
    cfg.data.dataset = None
    assert is_text_model_config(cfg.model)
    validate_native_config(cfg)

    monkeypatch.setattr(cfg, "validate", lambda: None)
    monkeypatch.setattr(api, "set_run_config", lambda config: None)
    loop = MagicMock()
    monkeypatch.setattr(api, "pretrain_loop", loop)
    monkeypatch.setattr(offline_kd_step, "build_loss_func", lambda config: object())
    api.pretrain(cfg, llm_step.forward_step)
    assert loop.call_args.args[3].func is offline_kd_step.forward_step

    loaded = []

    def load(path):
        loaded.append(path)
        return (lambda: cfg) if path == "test:recipe" else offline_kd_step.forward_step

    monkeypatch.setattr(run_recipe, "_load_callable", load)
    pretrain = MagicMock()
    monkeypatch.setattr(api, "pretrain", pretrain)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)
    run_recipe.main(["--recipe", "test:recipe"])
    assert loaded == ["test:recipe", "megatron.training.forward_steps.offline_kd_step:forward_step"]

    vlm_model = VLMBridgeConfig(transformer=cfg.model.transformer, vocab_size=128)
    assert not is_text_model_config(vlm_model)
    cfg.model = vlm_model
    with pytest.raises(ValueError, match="GPTModelConfig or HybridModelConfig"):
        validate_native_config(cfg)


def test_native_api_auto_enables_modelopt_transformations_before_validate(run_config, monkeypatch):
    import sys
    import types

    from megatron.training.models import ModelTransformConfig

    cfg = run_config
    cfg.data.dataset = _dataset_config()
    cfg.checkpoint.pretrained_checkpoint = "/ptq"
    assert cfg.model.transformations is None

    events = []

    def fake_ensure(model_config, checkpoint):
        events.append("ensure")
        if model_config.transformations is None and checkpoint.pretrained_checkpoint == "/ptq":
            model_config.transformations = ModelTransformConfig()
            return True
        return False

    fake_utils = types.ModuleType("megatron.post_training.utils")
    fake_utils.ensure_modelopt_transformations = fake_ensure
    monkeypatch.setitem(sys.modules, "megatron.post_training.utils", fake_utils)
    monkeypatch.setattr(cfg, "validate", lambda: events.append("validate"))
    monkeypatch.setattr(api, "set_run_config", lambda config: None)
    loop = MagicMock()
    monkeypatch.setattr(api, "pretrain_loop", loop)

    api.pretrain(cfg, llm_step.forward_step)
    assert events == ["ensure", "validate"]
    assert cfg.model.transformations == ModelTransformConfig()

    # An explicit ModelTransformConfig from the recipe is preserved.
    explicit = ModelTransformConfig(lsq_scale_lr=1e-4)
    cfg.model.transformations = explicit
    events.clear()
    api.pretrain(cfg, llm_step.forward_step)
    assert events == ["ensure", "validate"]
    assert cfg.model.transformations is explicit

    # Without modelopt installed, a normal checkpoint path leaves transformations unset cleanly.
    monkeypatch.delitem(sys.modules, "megatron.post_training.utils")
    cfg.model.transformations = None
    cfg.checkpoint.pretrained_checkpoint = None
    cfg.checkpoint.load = "/plain_ckpt"
    events.clear()
    api.pretrain(cfg, llm_step.forward_step)
    assert events == ["validate"]
    assert cfg.model.transformations is None


def test_teacher_validation_skips_tp0_capture_and_handles_missing_dataset(run_config, monkeypatch):
    cfg = run_config
    cfg.offline_distillation = OfflineDistillationConfig(
        teacher_save=LogitsSaveConfig(directory="cache")
    )
    cfg.data.dataset = None
    monkeypatch.setattr(offline_kd_step, "get_run_config", lambda: cfg)
    shared = MagicMock(return_value=(object(), object()))
    monkeypatch.setattr(llm_step, "forward_step", shared)
    offline_kd_step.forward_step(None, SimpleNamespace(training=False), loss_func=object())
    assert "_tp0_batch_transform" not in shared.call_args.kwargs
    assert "_batch_options" not in shared.call_args.kwargs


def test_native_api_validates_before_building_step_and_preserves_bound_loss(
    run_config, monkeypatch
):
    cfg = run_config
    cfg.offline_distillation = OfflineDistillationConfig(
        student_load=LogitsLoadConfig(directory="cache")
    )
    cfg.data.dataset = None
    events = []
    monkeypatch.setattr(cfg, "validate", lambda: events.append("validate"))
    monkeypatch.setattr(api, "set_run_config", lambda config: None)
    loop = MagicMock()
    monkeypatch.setattr(api, "pretrain_loop", loop)
    monkeypatch.setattr(
        offline_kd_step, "build_loss_func", lambda config: events.append("build_loss") or "built"
    )

    api.pretrain(cfg, llm_step.forward_step)
    assert events == ["validate", "build_loss"]

    events.clear()
    custom_loss = object()
    custom_step = partial(offline_kd_step.forward_step, loss_func=custom_loss)
    api.pretrain(cfg, custom_step)
    assert events == ["validate"]
    assert loop.call_args.args[3] is custom_step


def test_v3_validation_config_preserves_gpt_dataset_isinstance():
    from megatron.training.distillation.v3_datasets import _ValidationConfig

    source = GPTDatasetConfig(
        random_seed=1234,
        sequence_length=16,
        reset_position_ids=False,
        reset_attention_mask=False,
        eod_mask_loss=False,
        fast_cache_load=True,
        path_to_cache="/cache",
        blend_per_split=[(["/train"], None), (["/valid"], None), None],
    )
    view = _ValidationConfig(source)
    assert isinstance(view, GPTDatasetConfig)
    assert view.fast_cache_load is True
    assert view.blend_per_split == [None, (["/valid"], None), None]
    assert source.blend_per_split[0] == (["/train"], None)
