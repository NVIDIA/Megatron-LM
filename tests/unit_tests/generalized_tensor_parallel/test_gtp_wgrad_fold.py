# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Folding GTP wgrad reduce-scatter results into main_grad.

The fold options change only how and where a reduce-scattered wgrad is added into main_grad,
so training must match the default fold. The end-to-end cases launch with
``torchrun --nproc-per-node=4 -m pytest`` and train an MXFP8 GTP model (dense GTP2 x DP2,
routed experts EP2 x EGTP2) with each option on and off.
"""

import logging
from types import SimpleNamespace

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
    gtp._fold_wgrad_rs_into_main_grad(SimpleNamespace(_weights=[marked, unmarked]), wgrads)
    assert torch.equal(marked.main_grad, wgrads[0])
    assert torch.signbit(marked.main_grad).all(), "the copy keeps -0.0"
    assert torch.equal(unmarked.main_grad, torch.full((4,), 3.0, device="cuda"))
    assert not marked._gtp_main_grad_zero
    assert gtp._ENGAGED == {"copy_first_wgrad_fold"}
    gtp._fold_wgrad_rs_into_main_grad(
        SimpleNamespace(_weights=[marked]), [torch.full((4,), 5.0, device="cuda")]
    )
    assert torch.equal(marked.main_grad, torch.full((4,), 5.0, device="cuda")), "second fold adds"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_first_fold_overwrites_an_unzeroed_fp32_main_grad(monkeypatch):
    """A separate FP32 main_grad DDP did not zero holds the previous step's values: its first
    fold of the step copies, later folds add."""
    monkeypatch.setattr(gtp, "_ENGAGED", set())
    monkeypatch.setattr(gtp, "_WARNED", set())
    stale = _Weight(7.0, False)
    stale.main_grad_first_write_pending = True
    gtp._fold_wgrad_rs_into_main_grad(
        SimpleNamespace(_weights=[stale]), [torch.full((4,), 2.0, device="cuda")]
    )
    assert torch.equal(stale.main_grad, torch.full((4,), 2.0, device="cuda"))
    assert not stale.main_grad_first_write_pending
    assert gtp._ENGAGED == {"overwrite_fp32_main_grads"}
    gtp._fold_wgrad_rs_into_main_grad(
        SimpleNamespace(_weights=[stale]), [torch.full((4,), 3.0, device="cuda")]
    )
    assert torch.equal(stale.main_grad, torch.full((4,), 5.0, device="cuda")), "second fold adds"


def _flag_warnings(caplog, name):
    return [
        r
        for r in caplog.records
        if r.levelno == logging.WARNING and r.getMessage().startswith(f"gtp_remat_{name}:")
    ]


def _enable(monkeypatch, name):
    """Turn on the GTP option ``name`` as training would."""
    if name == "separate_rs_communicator":
        monkeypatch.setattr(gtp, "_GTP_RS_GROUPS", {"dense": object()})
    else:
        monkeypatch.setattr(gtp.GTP_CONFIG, name, True)


def test_fold_kernel_without_sm100_warns_and_folds_with_aten(monkeypatch, caplog):
    monkeypatch.setattr(gtp, "_WARNED", set())
    monkeypatch.setattr(gtp, "_WGRAD_FOLD_KERNEL", {})
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *args: (9, 0))
    _enable(monkeypatch, "fused_wgrad_fold")
    with caplog.at_level(logging.WARNING):
        assert gtp._wgrad_fold_kernel() is None
        assert gtp._wgrad_fold_kernel() is None
    assert len(_flag_warnings(caplog, "fused_wgrad_fold")) == 1


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 10,
    reason="The fold kernel needs an SM100+ GPU",
)
def test_fold_kernel_folds_what_it_takes_and_warns_once_for_the_rest(monkeypatch, caplog):
    kernels = pytest.importorskip(
        "megatron.core.tensor_parallel.gtp_wgrad_fold_kernel",
        reason="The fold kernel needs nvidia-cutlass-dsl",
    )
    monkeypatch.setattr(gtp, "_WARNED", set())
    monkeypatch.setattr(gtp, "_ENGAGED", set())
    large, small = _Weight(0.0, True), _Weight(1.0, False)
    large.main_grad = torch.zeros(4096, device="cuda")
    owner = SimpleNamespace(_rs_unsummed_shards=None)
    wgrad = torch.full((4096,), 2.0, dtype=torch.bfloat16, device="cuda")
    odd = torch.full((4,), 2.0, device="cuda")  # Not a whole vector: ATen folds it.
    with caplog.at_level(logging.WARNING):
        gtp._fold_wgrad_rs_kernel(kernels, owner, [large], [wgrad])
        assert not _flag_warnings(caplog, "fused_wgrad_fold")
        gtp._fold_wgrad_rs_kernel(kernels, owner, [small], [odd])
        gtp._fold_wgrad_rs_kernel(kernels, owner, [small], [odd])
    assert torch.equal(large.main_grad, torch.full((4096,), 2.0, device="cuda"))
    assert torch.equal(small.main_grad, torch.full((4,), 5.0, device="cuda"))
    assert gtp._ENGAGED == {"copy_first_wgrad_fold"}, "the kernel's copy counts"
    assert len(_flag_warnings(caplog, "fused_wgrad_fold")) == 1


@pytest.mark.parametrize(
    "name",
    [
        "copy_first_wgrad_fold",
        "late_chain_head_fold",
        "separate_rs_communicator",
        "wgrad_side_stream",
        "hold_gdp_in_proj_wgrad",
        "overwrite_fp32_main_grads",
    ],
)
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
_FOLD_KEYS = (
    "copy_first_wgrad_fold",
    "fused_wgrad_fold",
    "late_chain_head_fold",
    "wgrad_side_stream",
    "reduce_scatter_with_fp32_accumulation",
    "overwrite_fp32_main_grads",
)

# Routed experts sharded four ways, with the fp32-accumulating reduce-scatter: its all-to-all
# shards are what the fold kernel sums. BF16 grad reduction, since FP32 grad reduction turns the
# fp32-accumulating reduce-scatter off.
_EGTP4_FP32_ACCUM = dict(
    expert_model_parallel_size=1,
    expert_tensor_parallel_num_weight_shards=4,
    gtp_remat_reduce_scatter_with_fp32_accumulation=True,
    grad_reduce_in_bf16=True,
)


# The output layer accumulates its grads in a separate FP32 main_grad.
_FP32_OUTPUT_LAYER = dict(
    ddp_param_name_patterns_for_fp32_local_accumulation=["*output_layer*"], grad_reduce_in_bf16=True
)


class _LateWeight:
    def __init__(self, folds):
        self.folds = folds

    def _fold_finished_reduce_scatter(self):
        self.folds.append(self)


def test_late_folds_run_two_reduce_scatters_later_or_at_the_fence(monkeypatch):
    folds = []
    first, second = _LateWeight(folds), _LateWeight(folds)
    monkeypatch.setattr(gtp, "_GTP_LATE_FOLDS", [[first, gtp._LATE_FOLD_DEPTH]])
    gtp._advance_late_folds()  # the next reduce-scatter
    gtp._GTP_LATE_FOLDS.append([second, gtp._LATE_FOLD_DEPTH])
    assert folds == []
    gtp._advance_late_folds()  # the second one after first's
    assert folds == [first]
    gtp._advance_late_folds(fold_all=True)  # the fence
    assert folds == [first, second] and not gtp._GTP_LATE_FOLDS


def _train(**flags):
    harness = _FP8ParamHarness()
    harness.setup_method(None)
    harness.micro_batch_size = 1
    try:
        return harness._run_test_helper(
            recipe="mxfp8", fp8_param_gather=True, **{**_COMMON, **flags}
        )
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
@pytest.mark.parametrize(
    "options, setup",
    [
        (dict(gtp_remat_copy_first_wgrad_fold=True), {}),
        (dict(gtp_remat_fused_wgrad_fold=True), {}),
        (dict(gtp_remat_fused_wgrad_fold=True), _EGTP4_FP32_ACCUM),
        (
            dict(gtp_remat_fused_wgrad_fold=True, gtp_remat_copy_first_wgrad_fold=True),
            _EGTP4_FP32_ACCUM,
        ),
        (dict(gtp_remat_late_chain_head_fold=True), _EGTP4_FP32_ACCUM),
        (dict(gtp_remat_wgrad_side_stream=True), {}),
        (dict(gtp_remat_overwrite_fp32_main_grads=True), _FP32_OUTPUT_LAYER),
        (
            dict(gtp_remat_overwrite_fp32_main_grads=True, gtp_remat_fused_wgrad_fold=True),
            _FP32_OUTPUT_LAYER,
        ),
    ],
    ids=[
        "copy_first",
        "fused",
        "fused_fp32_accum",
        "fused_copy_first_fp32_accum",
        "late_head_fp32_accum",
        "wgrad_side_stream",
        "overwrite_fp32_main_grads",
        "overwrite_fp32_main_grads_fused",
    ],
)
def test_fold_option_trains_identically(options, setup, caplog):
    """Each fold option trains to the same losses as the default fold, and is used."""
    if Utils.world_size != 4:
        pytest.skip("Requires exactly 4 torchrun ranks")
    with caplog.at_level(logging.WARNING):
        on = _train(**setup, **options)
    unused = [
        m
        for m in (r.getMessage() for r in caplog.records)
        if m.startswith("gtp_remat_") and ": engaged," not in m
    ]
    assert not unused, unused
    off = _train(**setup)
    assert torch.isfinite(on).all(), on
    assert torch.equal(on, off), (on, off)


@pytest.mark.launch_on_gb200
@pytest.mark.skipif(
    get_device_arch_version() < 10, reason="MXFP8 is supported since Blackwell architecture"
)
@pytest.mark.skipif(not fp8_available, reason=reason_for_no_fp8)
@pytest.mark.skipif(not is_te_min_version("2.3.0.dev0"), reason="TE 2.3.0.dev0 is required")
def test_wgrad_side_stream_routes_the_dense_wgrad_gemms(monkeypatch):
    """With the option on, dense GTP wgrad GEMMs go through the side stream; off, none do."""
    if Utils.world_size != 4:
        pytest.skip("Requires exactly 4 torchrun ranks")
    from megatron.core.tensor_parallel import gtp_wgrad_stream

    routed = []
    original = gtp_wgrad_stream.run

    def counting(gemms, tensors):
        routed.append(True)
        return original(gemms, tensors)

    monkeypatch.setattr(gtp_wgrad_stream, "run", counting)
    _train(gtp_remat_wgrad_side_stream=True)
    assert routed, "no wgrad GEMM was routed to the side stream"
    routed.clear()
    _train()
    assert not routed, "wgrad GEMMs were routed with the option off"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_side_stream_gemms_count_as_used(monkeypatch):
    """The GTP fence reads what the side stream ran since the last fence."""
    from megatron.core.tensor_parallel import gtp_wgrad_stream

    monkeypatch.setattr(gtp, "_ENGAGED", set())
    monkeypatch.setattr(gtp, "_WARNED", set())
    gtp_wgrad_stream.take_used()
    gtp_wgrad_stream.run(lambda: None, ())
    assert gtp_wgrad_stream.take_used() == {"wgrad_side_stream"}
    assert gtp_wgrad_stream.take_used() == set()
    _enable(monkeypatch, "wgrad_side_stream")
    gtp_wgrad_stream.run(lambda: None, ())
    gtp._check_engagement()
    assert not gtp._WARNED


def _gdp_stack_args():
    """A GTP2 Gated Delta Product + MoE stack with two GDP mixers (MEME), Adam, MXFP8."""
    from tests.unit_tests.generalized_tensor_parallel.test_gtp_fp8_param_gather import (
        _gdp_moe_test_args,
    )

    args = _gdp_moe_test_args(True, num_weight_shards=2)
    for key in [k for k in args if k.startswith("muon_")] + ["use_layer_wise_param_layout"]:
        args.pop(key)
    args.update(optimizer="adam", num_layers=4, hybrid_layer_pattern="MEME")
    return args


@pytest.mark.launch_on_gb200
@pytest.mark.skipif(
    get_device_arch_version() < 10, reason="MXFP8 is supported since Blackwell architecture"
)
@pytest.mark.skipif(not fp8_available, reason=reason_for_no_fp8)
@pytest.mark.skipif(not is_te_min_version("2.3.0.dev0"), reason="TE 2.3.0.dev0 is required")
def test_held_gdp_in_proj_wgrad_trains_identically(monkeypatch, caplog):
    """Holding the GDP in_proj wgrad GEMMs for the next GDP scan trains bit for bit the same.

    The second mixer's held GEMM is enqueued by the first mixer's scan hook. The first mixer's
    is not held: no later scan would release it.
    """
    from tests.unit_tests.generalized_tensor_parallel.test_gtp_fp8_param_gather import (
        FLA_SEQUENCE_PACKING_REASON,
        HAVE_GDP_DEPS,
    )

    if not HAVE_GDP_DEPS:
        pytest.skip(
            FLA_SEQUENCE_PACKING_REASON or "GDP needs mamba-ssm, einops, FLA, causal-conv1d"
        )
    if Utils.world_size != 4:
        pytest.skip("Requires exactly 4 torchrun ranks")
    from megatron.core.ssm import gated_delta_product
    from megatron.core.tensor_parallel import gtp_wgrad_stream

    # Deterministic causal-conv dweight, so two runs can match bit for bit.
    monkeypatch.setenv("CAUSAL_CONV1D_DETERMINISTIC", "1")
    holds, scan_flushes = [], []
    original_hold, original_flush = gtp_wgrad_stream.hold, gated_delta_product._flush_held_wgrad

    def counting_hold(gemm, operands, out):
        holds.append(True)
        return original_hold(gemm, operands, out)

    def counting_flush(grad):
        scan_flushes.append(gtp_wgrad_stream._HELD is not None)
        return original_flush(grad)

    monkeypatch.setattr(gtp_wgrad_stream, "hold", counting_hold)
    monkeypatch.setattr(gated_delta_product, "_flush_held_wgrad", counting_flush)
    harness = _FP8ParamHarness()
    harness.setup_method(None)
    harness.seq_length = 128
    harness.micro_batch_size = 1
    try:
        args = _gdp_stack_args()
        with caplog.at_level(logging.WARNING):
            held = harness._run_test_helper(
                recipe="mxfp8",
                gtp_remat_wgrad_side_stream=True,
                gtp_remat_hold_gdp_in_proj_wgrad=True,
                **args,
            )
        unused = [r.getMessage() for r in caplog.records if r.getMessage().startswith("gtp_remat_")]
        assert not unused, unused
        assert holds, "no in_proj wgrad GEMM was held"
        assert any(scan_flushes), "no GDP scan enqueued a held GEMM"
        # Per step, one held GEMM (the second mixer's), released by the first mixer's scan.
        assert len(holds) == sum(scan_flushes), (holds, scan_flushes)
        plain = harness._run_test_helper(recipe="mxfp8", **args)
    finally:
        harness.teardown_method(None)
        gtp.update_gtp_config(
            pad_for_alignment=16,
            calculate_per_token_loss=False,
            wgrad_side_stream=False,
            hold_gdp_in_proj_wgrad=False,
        )
    assert torch.isfinite(held).all(), held
    assert torch.equal(held, plain), (held, plain)
