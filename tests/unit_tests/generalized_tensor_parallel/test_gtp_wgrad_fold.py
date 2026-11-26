# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Folding GTP wgrad reduce-scatter results into main_grad.

The fold options change only how and where a reduce-scattered wgrad is added into main_grad,
so training must match the default fold. The end-to-end cases launch with
``torchrun --nproc-per-node=4 -m pytest`` and train an MXFP8 GTP model (dense GTP2 x DP2,
routed experts EP2 x EGTP2) with each option on and off.
"""

import logging

import pytest
import torch

from megatron.core.tensor_parallel.gtp_api import HAVE_GTP

if not HAVE_GTP:
    pytest.skip("GTP requires TransformerEngine >= 2.19", allow_module_level=True)

import megatron.core.tensor_parallel.generalized_tensor_parallelism as gtp
from megatron.core.utils import is_te_min_version
from megatron.training.utils import get_device_arch_version
from tests.unit_tests.test_fp8_param import TestFP8Param as _FP8ParamHarness
from tests.unit_tests.test_fp8_param import fp8_available, reason_for_no_fp8
from tests.unit_tests.test_utilities import Utils

_COMMON = dict(
    tp_size=1,
    num_steps=4,
    global_batch_size=8,
    overlap_param_gather=True,
    overlap_grad_reduce=True,
    tensor_parallel_num_weight_shards=2,
    untie_embeddings_and_output_weights=True,
    num_experts=2,
    moe_grouped_gemm=True,
    expert_model_parallel_size=2,
    expert_tensor_parallel_num_weight_shards=2,
    moe_token_dispatcher_type="alltoall",
    moe_router_topk=1,
    moe_router_pre_softmax=True,
    moe_router_load_balancing_type="none",
    moe_aux_loss_coeff=0.0,
    moe_ffn_hidden_size=128,
)


class _Weight:
    def __init__(self, value, marked):
        self.main_grad = torch.full((4,), value, device="cuda")
        self._gtp_main_grad_zero = marked


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_first_fold_copies_and_later_folds_add(monkeypatch):
    """A marked weight is cast-written and unmarked; an unmarked one is added into."""
    monkeypatch.setattr(gtp, "_ENGAGED", set())
    marked, unmarked = _Weight(0.0, True), _Weight(1.0, False)
    wgrads = [torch.full((4,), -0.0, device="cuda"), torch.full((4,), 2.0, device="cuda")]
    gtp._fold_wgrad_rs_into_main_grad([marked, unmarked], wgrads)
    assert torch.equal(marked.main_grad, wgrads[0])
    assert torch.signbit(marked.main_grad).all(), "the copy keeps -0.0"
    assert torch.equal(unmarked.main_grad, torch.full((4,), 3.0, device="cuda"))
    assert not marked._gtp_main_grad_zero
    assert gtp._ENGAGED == {"copy_first_wgrad_fold"}
    gtp._fold_wgrad_rs_into_main_grad([marked], [torch.full((4,), 5.0, device="cuda")])
    assert torch.equal(marked.main_grad, torch.full((4,), 5.0, device="cuda")), "second fold adds"


def _flag_warnings(caplog, name):
    return [
        r
        for r in caplog.records
        if r.levelno == logging.WARNING and r.getMessage().startswith(f"gtp_remat_{name}:")
    ]


def _enable(monkeypatch, name):
    """Turn on the GTP option ``name`` as training would."""
    monkeypatch.setattr(gtp.GTP_CONFIG, name, True)


@pytest.mark.parametrize("name", ["copy_first_wgrad_fold"])
def test_an_option_a_step_did_not_use_warns_once(monkeypatch, caplog, name):
    """The GTP fence warns, once per process, about an option that is on but that a step's
    backward used nowhere; a step that used it stays quiet."""
    monkeypatch.setattr(gtp, "_ENGAGED", set())
    monkeypatch.setattr(gtp, "_WARNED", set())
    with caplog.at_level(logging.WARNING):
        gtp._check_engagement()
        assert not _flag_warnings(caplog, name), "the option is off"
        _enable(monkeypatch, name)
        gtp._ENGAGED.add(name)
        gtp._check_engagement()
        assert not _flag_warnings(caplog, name), "the step used the option"
        gtp._check_engagement()
        gtp._check_engagement()
    assert len(_flag_warnings(caplog, name)) == 1


# GTP_CONFIG keys the fold options set; reset after every run.
_FOLD_KEYS = ("copy_first_wgrad_fold",)


def _train(**flags):
    harness = _FP8ParamHarness()
    harness.setup_method(None)
    harness.micro_batch_size = 1
    try:
        return harness._run_test_helper(recipe="mxfp8", fp8_param_gather=True, **_COMMON, **flags)
    finally:
        harness.teardown_method(None)
        gtp.update_gtp_config(
            pad_for_alignment=16,
            calculate_per_token_loss=False,
            **{key: False for key in _FOLD_KEYS},
        )


@pytest.mark.launch_on_gb200
@pytest.mark.skipif(
    get_device_arch_version() < 10, reason="MXFP8 is supported since Blackwell architecture"
)
@pytest.mark.skipif(not fp8_available, reason=reason_for_no_fp8)
@pytest.mark.skipif(not is_te_min_version("2.3.0.dev0"), reason="TE 2.3.0.dev0 is required")
@pytest.mark.parametrize("option", ["gtp_remat_copy_first_wgrad_fold"])
def test_fold_option_trains_identically(option, caplog):
    """Each fold option trains to the same losses as the default fold, and is used."""
    if Utils.world_size != 4:
        pytest.skip("Requires exactly 4 torchrun ranks for GTP2 x DP2 and EP2 x EGTP2")
    with caplog.at_level(logging.WARNING):
        on = _train(**{option: True})
    unused = [r.getMessage() for r in caplog.records if r.getMessage().startswith("gtp_remat_")]
    assert not unused, unused
    off = _train()
    assert torch.isfinite(on).all(), on
    assert torch.equal(on, off), (on, off)
