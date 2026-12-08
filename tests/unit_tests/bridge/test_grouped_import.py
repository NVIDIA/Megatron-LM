# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Grouped HF weights should live only as long as their local consumer tasks."""

import weakref
from types import SimpleNamespace

import torch

from megatron.bridge.models.conversion.model_bridge import WeightConversionTask
from megatron.bridge.models.gpt_oss.gpt_oss_bridge import GPTOSSBridge


def test_interleaved_grouped_weights_released_after_last_local_consumer(monkeypatch):
    bridge = GPTOSSBridge()
    owner = torch.nn.Module()
    source = SimpleNamespace(model_name_or_path="grouped", state={})
    layout = [("a", 0), ("b", 0), ("a", 1), ("b", 1), ("c", 0), ("a", None)]
    tasks = [
        WeightConversionTask(
            param_name=str(i),
            global_param_name=str(i),
            mapping=SimpleNamespace(hf_param=key, is_grouped_export=True),
            megatron_module=owner if expert is not None else None,
            param_weight=torch.empty(2),
        )
        for i, (key, expert) in enumerate(layout)
    ]
    observed = {}

    def load(key, state):
        assert key not in observed, "each shared source should only be decoded once"
        if key == "c":
            assert observed["a"]() is None and observed["b"]() is None
        tensor = torch.arange(4, dtype=torch.float32).view(2, 2) + ord(key)
        observed[key] = weakref.ref(tensor)
        return tensor

    def convert(task, tensor):
        return tensor[layout[int(task.param_name)][1]].clone()

    monkeypatch.setattr(bridge, "build_conversion_tasks", lambda *args: tasks)
    monkeypatch.setattr(bridge, "_load_hf_weights", load)
    monkeypatch.setattr(bridge, "_convert_loaded_hf_weight", convert)
    monkeypatch.setattr(bridge, "finalize_hf_import", lambda model: None)
    bridge.load_weights_hf_to_megatron(source, [owner])

    assert set(observed) == {"a", "b", "c"}
    for task, (key, expert) in zip(tasks, layout):
        if expert is not None:
            torch.testing.assert_close(task.param_weight, torch.arange(2.0) + 2 * expert + ord(key))
