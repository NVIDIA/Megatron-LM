# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

from megatron.core.utils import null_decorator


def test_null_decorator_preserves_function():
    @null_decorator
    def function(value):
        return value + 1

    assert function(1) == 2


def test_null_decorator_factory_preserves_function():
    @null_decorator(configs=[1, 2], key=["x"])
    def function(value):
        return value + 1

    assert function(1) == 2
