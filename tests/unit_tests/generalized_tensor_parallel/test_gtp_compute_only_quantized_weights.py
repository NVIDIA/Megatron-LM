# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The startup report of GTP weights that a per-module recipe quantizes at compute time only.

The storage-format predicates are mocked, so this needs neither a GPU nor Transformer Engine.
"""

import logging
from types import SimpleNamespace
from unittest import mock

import torch

import megatron.core.tensor_parallel.generalized_tensor_parallelism as gtp
from megatron.core._rank_utils import safe_get_rank


class _Linear(torch.nn.Module):
    """A layer with one weight and, optionally, a per-module quantization recipe."""

    def __init__(self, *, recipe=None, gtp_weight=True):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(4, 4, dtype=torch.bfloat16))
        self.weight.is_gtp_weight_remat = gtp_weight
        if recipe is not None:
            self.te_quant_params = SimpleNamespace(
                training_recipe=SimpleNamespace(
                    fp8_quantization_recipe=recipe, fp4_quantization_recipe=None
                )
            )


def _build_test_model():
    model = torch.nn.Module()
    model.bf16_stored = _Linear(recipe="mxfp8")
    model.mxfp8_stored = _Linear(recipe="mxfp8")
    model.bf16_recipe = _Linear(recipe=None)
    model.bf16_recipe.te_quant_params = SimpleNamespace(
        training_recipe=SimpleNamespace(fp8_quantization_recipe=None, fp4_quantization_recipe=None)
    )
    model.no_recipe = _Linear()
    model.not_gtp = _Linear(recipe="mxfp8", gtp_weight=False)
    return model


def test_gtp_weights_quantized_only_at_compute_are_reported():
    """Only a GTP weight left in high precision by a quantized per-module recipe qualifies."""
    model = _build_test_model()
    stored_quantized = model.mxfp8_stored.weight

    with mock.patch.object(
        gtp, "_gtp_param_uses_quantized_storage", side_effect=lambda p: p is stored_quantized
    ):
        names = gtp._gtp_weights_quantized_only_at_compute(model)

    assert names == ["bf16_stored.weight"]


def test_classify_gtp_remat_chains_warns_on_compute_only_quantized_weights(caplog):
    """Startup chain classification logs the compute-only quantized GTP weight warning."""
    model = _build_test_model()
    stored_quantized = model.mxfp8_stored.weight

    with (
        mock.patch.object(
            gtp, "_gtp_param_uses_quantized_storage", side_effect=lambda p: p is stored_quantized
        ),
        mock.patch.object(gtp, "_register_default_prefetch_chains"),
        mock.patch.object(gtp, "tag_gtp_params_with_names"),
        mock.patch.object(gtp, "classify_gtp_chains"),
        caplog.at_level(logging.WARNING, logger=gtp.logger.name),
    ):
        gtp.classify_gtp_remat_chains(model)

    if safe_get_rank() == 0:
        assert any(
            "bf16_stored.weight" in record.message and "stored in high precision" in record.message
            for record in caplog.records
        )
    else:
        assert not caplog.records


def test_classify_gtp_remat_chains_warning_respects_rank_env_before_dist_init(caplog, monkeypatch):
    """Before torch.distributed is initialized, RANK controls whether the warning is emitted."""
    model = _build_test_model()
    stored_quantized = model.mxfp8_stored.weight
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)

    with (
        mock.patch.object(
            gtp, "_gtp_param_uses_quantized_storage", side_effect=lambda p: p is stored_quantized
        ),
        mock.patch.object(gtp, "_register_default_prefetch_chains"),
        mock.patch.object(gtp, "tag_gtp_params_with_names"),
        mock.patch.object(gtp, "classify_gtp_chains"),
        caplog.at_level(logging.WARNING, logger=gtp.logger.name),
    ):
        monkeypatch.setenv("RANK", "1")
        caplog.clear()
        gtp.classify_gtp_remat_chains(model)
        assert not caplog.records

        monkeypatch.setenv("RANK", "0")
        caplog.clear()
        gtp.classify_gtp_remat_chains(model)
        assert any(
            "bf16_stored.weight" in record.message and "stored in high precision" in record.message
            for record in caplog.records
        )
