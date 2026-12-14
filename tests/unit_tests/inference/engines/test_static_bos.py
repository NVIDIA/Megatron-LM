# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

from unittest.mock import Mock, call

import pytest

from megatron.core.inference.engines import StaticInferenceEngine
from megatron.core.inference.sampling_params import SamplingParams


@pytest.mark.parametrize("add_bos", [True, False])
def test_legacy_generate_passes_bos_to_tokenizer(add_bos):
    engine = StaticInferenceEngine.__new__(StaticInferenceEngine)
    engine.legacy = True
    engine.random_seed = None
    engine.controller = Mock()
    engine.scheduler = Mock()
    engine.scheduler.add_request.side_effect = ["a", "b"]
    engine.scheduler.completed_request_pool = {"a": 1, "b": 2}
    engine.run_engine = Mock()
    assert engine.generate(prompts=["one", "two"], add_BOS=add_bos) == [1, 2]
    assert engine.controller.tokenize_prompt.call_args_list == [
        call(engine.controller.tokenizer, text, add_bos) for text in ("one", "two")
    ]


@pytest.mark.parametrize("use_defaults", [True, False])
def test_dynamic_bos_override_is_request_local(use_defaults):
    engine = StaticInferenceEngine.__new__(StaticInferenceEngine)
    engine.legacy = False
    engine.dynamic_engine = Mock()
    engine.dynamic_engine.generate.return_value = []
    params = None if use_defaults else SamplingParams(top_k=5)
    engine.generate(prompts=["one"], add_BOS=True, sampling_params=params)
    received = engine.dynamic_engine.generate.call_args.kwargs["sampling_params"]
    assert received.add_BOS
    if params is not None:
        assert received.top_k == 5
        assert not params.add_BOS
