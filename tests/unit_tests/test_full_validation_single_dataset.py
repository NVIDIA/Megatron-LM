# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

from types import SimpleNamespace

import torch

import megatron.training.training as training


def test_full_validation_single_dataset_broadcasts_list(monkeypatch):
    """full_validation=True with a single dataset must broadcast [eval_iters] as a 1D tensor."""
    orig_tensor = torch.tensor
    broadcast_shapes = []
    evaluated_iters = []

    def _fake_tensor(data, *args, **kwargs):
        kw = dict(kwargs)
        kw["device"] = "cpu"
        return orig_tensor(data, *args, **kw)

    def _fake_broadcast(t, src):
        broadcast_shapes.append(tuple(t.shape))

    def _fake_evaluate(*args, **kwargs):
        evaluated_iters.append(kwargs.get("eval_iters", args[3] if len(args) > 3 else None))
        return {}, None, False

    monkeypatch.setattr(torch, "tensor", _fake_tensor)
    monkeypatch.setattr(torch.distributed, "broadcast", _fake_broadcast)
    monkeypatch.setattr(training, "get_wandb_writer", lambda: None)
    monkeypatch.setattr(training, "evaluate", _fake_evaluate)
    monkeypatch.setattr(training.mpu, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(training.mpu, "is_pipeline_last_stage", lambda ignore_virtual=True: False)
    monkeypatch.setattr(
        training,
        "callback_manager",
        SimpleNamespace(trigger=lambda *a, **kw: None),
        raising=False,
    )
    monkeypatch.setattr(training, "get_run_config", lambda: cfg)
    monkeypatch.setattr(training, "get_timers", lambda: SimpleNamespace(log=lambda *a, **kw: None))
    monkeypatch.setattr(training, "print_rank_last", lambda *a, **kw: None)
    monkeypatch.setattr(training, "write_to_wandb", lambda *a, **kw: None, raising=False)

    cfg = SimpleNamespace(
        validation=SimpleNamespace(
            multiple_validation_sets=False,
            eval_iters=3,
            full_validation=True,
            validation_set_names=None,
        ),
        logger=SimpleNamespace(log_progress=False),
    )

    training.evaluate_and_print_results(
        "val",
        forward_step_func=lambda *a: None,
        data_iterator=iter([]),
        model=[SimpleNamespace()],
        iteration=1,
        process_non_loss_data_func=None,
        config=cfg,
    )

    assert broadcast_shapes == [(1,)]
    assert cfg.validation.eval_iters == 3
