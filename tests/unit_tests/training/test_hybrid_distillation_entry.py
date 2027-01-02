# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Entry-point contracts retained across the main/dev config migration."""

import runpy
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import torch

import pretrain_hybrid
from megatron import training
from megatron.training import argument_utils, arguments, global_vars, utils


def test_hybrid_cached_logits_loss_uses_reader_and_keeps_reporting(monkeypatch, run_config):
    # Since main #9786, the entry passes forward_step a loss callback built from the run
    # config's offline distillation section; args no longer carry the cached-logits inputs.
    # Main's build_loss_func also forwards the transformer's global_cp_layout as cp_layout.
    from megatron.training import distillation
    from megatron.training.config import LogitsLoadConfig, OfflineDistillationConfig

    run_config.offline_distillation = OfflineDistillationConfig(
        student_load=LogitsLoadConfig(
            directory="teacher-cache",
            loss_alpha=0.5,
            decode_threads=2,
            msc_prefetch_depth=4,
            ignore_errors=False,
            ignore_hash=True,
        )
    )
    run_config.rerun_state_machine.check_for_nan_in_loss = False
    run_config.rerun_state_machine.check_for_spiky_loss = False
    expected = (torch.tensor(12.0), torch.tensor(3), {"kd loss": torch.tensor([12.0, 3.0])})
    reader = Mock(return_value=expected)
    factory = Mock(return_value=reader)
    monkeypatch.setattr(distillation, "LossFuncCallable", factory)
    loss_func = pretrain_hybrid.build_loss_func(run_config)
    mask, output, model = torch.ones(3), torch.randn(3), object()
    result = loss_func(mask, output, model=model)
    reader.assert_called_once_with(mask, output, model=model)
    factory.assert_called_once_with(
        logprobs_dir="teacher-cache",
        decode_threads=2,
        msc_prefetch_depth=4,
        kd_loss_alpha=0.5,
        ignore_errors=False,
        ignore_hash=True,
        cp_layout=run_config.model.transformer.global_cp_layout,
    )
    assert all(actual is wanted for actual, wanted in zip(result, expected))


def test_multimodal_dev_entry_leaves_runtime_setup_to_pretrain(monkeypatch):
    # Since main #8272, initialize_megatron (called by pretrain) owns runtime services and
    # tokenizer vocabulary resolution; the entry only registers the validated run config.
    args = SimpleNamespace(pipeline_model_parallel_size=1, padded_vocab_size=None)
    config = SimpleNamespace(profiling=None)
    events = []
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(arguments, "parse_and_validate_args", lambda **kwargs: args)
    monkeypatch.setattr(argument_utils, "pretrain_cfg_container_from_args", lambda value: config)
    monkeypatch.setattr(
        global_vars, "set_run_config", lambda value: events.append(("config", value))
    )
    services = Mock(side_effect=AssertionError("entrypoint initialized services before pretrain"))
    monkeypatch.setattr(global_vars, "initialize_runtime_services", services)
    vocab = Mock(side_effect=AssertionError("entrypoint resolved vocabulary before pretrain"))
    monkeypatch.setattr(argument_utils, "resolve_tokenizer_vocab_size", vocab)
    monkeypatch.setattr(
        utils, "start_memory_history_recording", lambda value: events.append(("memory", value))
    )

    def pretrain(value, *rest, **kwargs):
        assert value is config
        assert events == [("config", config), ("memory", None)]
        events.append(("pretrain", value))

    monkeypatch.setattr(training, "pretrain", pretrain)
    runpy.run_module("examples.multimodal_dev.pretrain_multimodal", run_name="__main__")
    assert events[-1] == ("pretrain", config)
    services.assert_not_called()
    vocab.assert_not_called()
