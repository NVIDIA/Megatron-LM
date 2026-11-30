# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Elementwise activations with input-shaped outputs and operation-local state.

Stateful activations own replicated parameters. Their TP gradient reduction is
performed by the model gradient finalizer, using the parameter's reduction flag.
"""
