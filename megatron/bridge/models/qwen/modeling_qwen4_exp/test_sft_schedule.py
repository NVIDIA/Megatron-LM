# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Exercise strict scheduler restart using the package's native training configuration."""

import os
import sys
from types import SimpleNamespace

import pytest
import torch

from megatron.bridge.models.qwen.modeling_qwen4_exp import train
from megatron.training.global_vars import unset_global_variables
from megatron.training.training import get_optimizer_param_scheduler
from tests.unit_tests.bridge.qwen.test_qwen4_exp_vlm import full_hf_config


@pytest.mark.skipif(
    not torch.cuda.is_available() or int(os.environ.get("WORLD_SIZE", 1)) != 4,
    reason="requires four GPU ranks for native recipe configuration",
)
def test_sft_scheduler_restart(full_hf_config, monkeypatch):
    hf_model = os.environ.get("QWEN_SCHEDULER_HF_MODEL")
    if hf_model is None:
        hf_model = "qwen4-reduced-fixture"
        monkeypatch.setattr(train, "safe_load_config_with_retry", lambda *a, **kw: full_hf_config)

    def scheduler(*extra):
        unset_global_variables()
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "qwen-sft",
                "--hf-model",
                hf_model,
                "--chat-jsonl",
                "unused.jsonl",
                "--context-parallel-size",
                "2",
                "--expert-model-parallel-size",
                "2",
                "--global-batch-size",
                "4",
                *extra,
            ],
        )
        _, cfg, _ = train.build_run()
        cfg.validate()
        cfg.finalize()
        return get_optimizer_param_scheduler(SimpleNamespace(param_groups=[{}]))

    try:
        original = scheduler()
        for _ in range(3):
            original.step(4)
        resumed = scheduler("--train-iters", "4")
        resumed.load_state_dict(original.state_dict())
        assert resumed.num_steps == 12
        resumed.step(4)
        assert resumed.num_steps == resumed.lr_decay_steps == resumed.wd_incr_steps == 16

        longer = scheduler("--train-iters", "6")
        assert longer.lr_decay_steps == longer.wd_incr_steps == 24
        custom = scheduler("--train-iters", "3", "--max-steps", "9")
        assert custom.lr_decay_steps == custom.wd_incr_steps == 36
    finally:
        unset_global_variables()
