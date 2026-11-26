# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Pre-reduce-scatter NaN/Inf flags name every offending GTP weight and work with reruns."""

import logging

import pytest
import torch

from megatron.core.distributed.distributed_data_parallel_config import DistributedDataParallelConfig
from megatron.core.distributed.param_and_grad_buffer import (
    _ParamAndGradBucket,
    _ParamAndGradBucketGroup,
)
from megatron.core.rerun_state_machine import (
    RerunMode,
    destroy_rerun_state_machine,
    get_rerun_state_machine,
    initialize_rerun_state_machine,
)
from megatron.core.tensor_parallel.gtp_api import HAVE_GTP

pytestmark = [
    pytest.mark.skipif(not HAVE_GTP, reason="GTP requires TransformerEngine"),
    pytest.mark.skipif(not torch.cuda.is_available(), reason="The flags live on the GPU"),
]

if HAVE_GTP:
    import megatron.core.tensor_parallel.generalized_tensor_parallelism as gtp
    from megatron.core.tensor_parallel.generalized_tensor_parallelism import (
        NonFiniteWgrads,
        _load_wgrad_finite_kernel,
        attach_nonfinite_wgrad_tracker,
        check_gtp_wgrads_finite,
        update_gtp_config,
    )


@pytest.fixture(autouse=True)
def rerun_disabled():
    # An earlier test in the process may have left one (get_rerun_state_machine creates it).
    destroy_rerun_state_machine()
    initialize_rerun_state_machine(mode=RerunMode.DISABLED)
    yield
    destroy_rerun_state_machine()


class _GTPModel(torch.nn.Module):
    """Two dense GTP weights and one routed-expert param covering two expert weights."""

    def __init__(self):
        super().__init__()
        self.fc1 = torch.nn.Parameter(torch.zeros(4, 4, device="cuda"))
        self.fc2 = torch.nn.Parameter(torch.zeros(4, 4, device="cuda"))
        self.expert0 = torch.nn.Parameter(torch.zeros(4, 4, device="cuda"))
        self.expert1 = torch.nn.Parameter(torch.zeros(4, 4, device="cuda"))
        for param in self.parameters():
            param.is_gtp_weight_remat = True
        # As GTP wraps grouped experts: every expert is routed, only the first holds the list.
        self.expert0.is_routed_expert = True
        self.expert1.is_routed_expert = True
        self.expert0.weight_list = [self.expert0, self.expert1]
        self.expert1.weight_list = None


def _record(param, *values):
    wgrads = [torch.full((4, 4), value, device="cuda") for value in values]
    param._nonfinite_wgrad_tracker.record(param._nonfinite_wgrad_slots, wgrads)


@pytest.fixture
def model():
    model = _GTPModel()
    attach_nonfinite_wgrad_tracker(model)
    return model


def test_every_weight_shares_one_tracker(model):
    trackers = {id(p._nonfinite_wgrad_tracker) for p in (model.fc1, model.fc2, model.expert0)}
    assert len(trackers) == 1
    assert model.expert0._nonfinite_wgrad_slots == (2, 3)
    # A non-first expert has no weight_list and covers only its own slot.
    assert model.expert1._nonfinite_wgrad_slots == (3,)


def test_finite_wgrads_pass(model):
    _record(model.fc1, 1.0)
    _record(model.expert0, 1.0, 2.0)
    check_gtp_wgrads_finite(model)


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_every_offending_weight_is_named_and_flags_clear(model, bad):
    _record(model.fc1, 1.0)
    _record(model.expert0, 1.0, bad)  # Only expert1 is bad within the batched call.
    _record(model.fc2, bad)
    with pytest.raises(RuntimeError, match=r"2 GTP weight\(s\).*fc2.*expert1"):
        check_gtp_wgrads_finite(model)
    check_gtp_wgrads_finite(model)  # Reported once: the flags were cleared.


def test_later_clean_reduce_scatter_does_not_clear_a_flag(model):
    # A weight can be reduce-scattered more than once per step (microbatches, MTP); flags stick.
    _record(model.fc1, float("nan"))
    _record(model.fc1, 1.0)
    with pytest.raises(RuntimeError, match="fc1"):
        check_gtp_wgrads_finite(model)


def test_check_uses_the_tracker_recorded_on_the_model(model, monkeypatch):
    assert model._gtp_nonfinite_wgrad_tracker is model.fc1._nonfinite_wgrad_tracker

    def walk_parameters(*args, **kwargs):
        raise AssertionError("check_gtp_wgrads_finite walked the parameters")

    monkeypatch.setattr(model, "parameters", walk_parameters)
    _record(model.fc2, float("nan"))
    with pytest.raises(RuntimeError, match="fc2"):
        check_gtp_wgrads_finite(model)


def test_names_tell_model_chunks_apart():
    chunks = [_GTPModel(), _GTPModel()]
    attach_nonfinite_wgrad_tracker(chunks)
    names = chunks[0].fc1._nonfinite_wgrad_tracker.names
    assert names[:2] == ["chunk0.fc1", "chunk0.fc2"]
    assert names[4:6] == ["chunk1.fc1", "chunk1.fc2"]


def test_model_without_gtp_weights_is_a_no_op():
    model = torch.nn.Linear(4, 4, device="cuda")
    attach_nonfinite_wgrad_tracker(model)
    assert not hasattr(model.weight, "_nonfinite_wgrad_tracker")
    assert model._gtp_nonfinite_wgrad_tracker is None
    check_gtp_wgrads_finite(model)


def test_result_prints_at_most_five_names():
    weights = tuple((slot, f"layer{slot}.weight") for slot in range(8))
    assert repr(NonFiniteWgrads(weights)) == (
        "8 GTP weight(s): layer0.weight, layer1.weight, layer2.weight, layer3.weight, "
        "layer4.weight and 3 more"
    )
    assert repr(NonFiniteWgrads(())) == "no GTP weights"
    assert not NonFiniteWgrads(())


def _rerun_machine(monkeypatch, mode):
    """The live rerun state machine in ``mode``, without RNG snapshots or collectives."""
    machine = get_rerun_state_machine()
    machine.set_mode(mode)
    machine.first_iteration_complete = True
    monkeypatch.setattr(machine, "_save_state", lambda: None)
    monkeypatch.setattr(machine, "_restore_state", lambda: None)
    monkeypatch.setattr(machine, "_reduce_any", lambda value: value)
    return machine


@pytest.mark.parametrize(
    "initial_slots, rerun_slots, expected_status",
    [
        ((0,), (), "first_rerun_not_reproducible"),
        ((0,), (0,), "first_rerun_reproducible"),
        ((0,), (1,), "first_rerun_not_reproducible"),
        ((0,), (0, 1), "first_rerun_not_reproducible"),
        ((0, 1), (0,), "first_rerun_not_reproducible"),
    ],
)
def test_rerun_compares_the_flagged_weights(
    model, monkeypatch, initial_slots, rerun_slots, expected_status
):
    machine = _rerun_machine(monkeypatch, RerunMode.VALIDATE_RESULTS)
    statuses = []
    monkeypatch.setattr(
        machine,
        "_log_validation_error_to_file",
        lambda **kwargs: statuses.append(kwargs["status"].value),
    )
    tracker = model.fc1._nonfinite_wgrad_tracker
    # Equal names must not hide a switch between two different weights.
    tracker.names[1] = tracker.names[0]

    assert machine.should_run_forward_backward(None)
    for slot in initial_slots:
        tracker.flags[slot] = 1
    check_gtp_wgrads_finite(model)
    assert machine.should_run_forward_backward(None)  # The flagged step is rerun.
    for slot in rerun_slots:
        tracker.flags[slot] = 1
    check_gtp_wgrads_finite(model)
    assert not machine.should_run_forward_backward(None)

    assert statuses == ["initial_run", expected_status]
    # Fatal either way. Whether a checkpoint is saved first is the state machine's policy.
    _, should_exit, _ = machine.should_checkpoint_and_exit()
    assert should_exit


def test_determinism_stats_pairs_a_clean_check_with_a_flagged_rerun(model, monkeypatch):
    machine = _rerun_machine(monkeypatch, RerunMode.REPORT_DETERMINISM_STATS)
    monkeypatch.setattr(machine, "_maybe_report_stats", lambda: None)

    assert machine.should_run_forward_backward(None)
    check_gtp_wgrads_finite(model)
    assert machine.should_run_forward_backward(None)
    _record(model.fc1, float("nan"))
    check_gtp_wgrads_finite(model)  # Must find the initial run's clean result, not assert.
    assert not machine.should_run_forward_backward(None)
    assert machine.should_checkpoint_and_exit() == (False, False, 0)


def _bucket_group(param):
    """A real DDP bucket group; check_grads itself needs no distributed collective."""
    bucket = _ParamAndGradBucket(
        params=[param],
        param_data=None,
        grad_data=torch.zeros_like(param).flatten(),
        offset=0,
        numel_unpadded=param.numel(),
        gradient_scaling_factor=1.0,
        bucket_id=0,
        param_index_map={param: (0, param.numel(), 0)},
        params_with_extra_main_grads=[],
    )
    return _ParamAndGradBucketGroup(
        buckets=[bucket],
        ddp_config=DistributedDataParallelConfig(overlap_grad_reduce=True),
        collective_group=None,
        collective_group_size=1,
    )


@pytest.mark.parametrize(
    "first_name, other_name, final_model_check",
    [("fc1", "fc2", False), ("expert0", "expert1", False), ("fc1", "fc2", True)],
)
def test_ddp_check_preserves_other_bucket_flags(model, first_name, other_name, final_model_check):
    """A bucket reports only its weights and leaves the others for their own check."""
    first, other = getattr(model, first_name), getattr(model, other_name)
    if first_name == "expert0":
        _record(first, float("nan"), float("nan"))  # One RS records both experts.
    else:
        _record(first, float("nan"))
        _record(other, float("nan"))

    with pytest.raises(RuntimeError, match=rf"1 GTP weight\(s\): {first_name}"):
        _bucket_group(first).check_grads(check_for_nan_or_inf=True, check_for_large=False)
    with pytest.raises(RuntimeError, match=rf"1 GTP weight\(s\): {other_name}"):
        if final_model_check:
            check_gtp_wgrads_finite(model)
        else:
            _bucket_group(other).check_grads(check_for_nan_or_inf=True, check_for_large=False)
    check_gtp_wgrads_finite(model)  # Both checked slots were cleared.


def test_ddp_rerun_ignores_other_bucket_completion_order(model, monkeypatch):
    """Model B's flag becoming visible after A's check initially, but before it on rerun."""
    groups = [_bucket_group(model.fc1), _bucket_group(model.fc2)]
    machine = _rerun_machine(monkeypatch, RerunMode.VALIDATE_RESULTS)
    statuses = []
    monkeypatch.setattr(
        machine,
        "_log_validation_error_to_file",
        lambda **kwargs: statuses.append(kwargs["status"].value),
    )
    for rerun in (False, True):
        assert machine.should_run_forward_backward(None)
        _record(model.fc1, float("nan"))
        if rerun:
            _record(model.fc2, float("nan"))
        groups[0].check_grads(check_for_nan_or_inf=True, check_for_large=False)
        if not rerun:
            _record(model.fc2, float("nan"))
        groups[1].check_grads(check_for_nan_or_inf=True, check_for_large=False)
    assert not machine.should_run_forward_backward(None)
    assert statuses == ["initial_run", "first_rerun_reproducible"]


def test_captured_records_survive_separate_bucket_checks(model):
    """Replay writes the same flag storage, and checking one bucket preserves the other."""
    tracker = model.fc1._nonfinite_wgrad_tracker
    groups = [_bucket_group(model.fc1), _bucket_group(model.fc2)]
    bad = torch.full_like(model.fc1, float("nan"))
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for param in (model.fc1, model.fc2):
            tracker.record(param._nonfinite_wgrad_slots, [bad])
    stream.synchronize()
    tracker.flags.zero_()
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        for param in (model.fc1, model.fc2):
            tracker.record(param._nonfinite_wgrad_slots, [bad])

    for _ in range(2):
        graph.replay()
        for index, group in enumerate(groups, start=1):
            with pytest.raises(RuntimeError, match=rf"1 GTP weight\(s\): fc{index}"):
                group.check_grads(check_for_nan_or_inf=True, check_for_large=False)
        check_gtp_wgrads_finite(model)


# --- --gtp-remat-fused-wgrad-finite-check: the flag kernel and the once-per-step read ---


@pytest.fixture
def fused_model():
    update_gtp_config(fused_wgrad_finite_check=True)
    try:
        model = _GTPModel()
        attach_nonfinite_wgrad_tracker(model)
    finally:
        update_gtp_config(fused_wgrad_finite_check=False)
    return model


def _kernel_or_skip(model):
    if model.fc1._nonfinite_wgrad_tracker.kernels is None:
        pytest.skip("the flag kernel needs an SM100+ GPU and nvidia-cutlass-dsl")


def test_fused_mode_uses_the_kernel_where_it_runs(fused_model):
    tracker = fused_model.fc1._nonfinite_wgrad_tracker
    assert (tracker.kernels is not None) == (_load_wgrad_finite_kernel() is not None)
    assert not hasattr(fused_model.fc1, "_nonfinite_wgrad_slot")


def test_ddp_bucket_check_leaves_the_flags_to_the_model_check(fused_model):
    """Once per step: a DDP bucket check neither reads nor clears the flags."""
    _record(fused_model.fc1, float("nan"))
    _record(fused_model.expert0, 1.0, float("nan"))
    for param in (fused_model.fc1, fused_model.expert0):
        _bucket_group(param).check_grads(check_for_nan_or_inf=True, check_for_large=False)
    with pytest.raises(RuntimeError, match=r"2 GTP weight\(s\): fc1, expert1"):
        check_gtp_wgrads_finite(fused_model)
    check_gtp_wgrads_finite(fused_model)  # Reported once: the flags were cleared.


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize("position", [0, 4097, -1])
def test_kernel_flags_one_bad_element(fused_model, dtype, bad, position):
    _kernel_or_skip(fused_model)
    wgrad = torch.ones(64, 128, dtype=dtype, device="cuda")
    wgrad.view(-1)[position] = bad
    fused_model.fc1._nonfinite_wgrad_tracker.record(fused_model.fc1._nonfinite_wgrad_slots, [wgrad])
    with pytest.raises(RuntimeError, match=r"1 GTP weight\(s\): fc1"):
        check_gtp_wgrads_finite(fused_model)


def test_kernel_passes_large_finite_wgrads(fused_model):
    """Finite values whose L2 norm overflows fp32 are still finite: only NaN/Inf is flagged."""
    _kernel_or_skip(fused_model)
    tracker = fused_model.fc1._nonfinite_wgrad_tracker
    tracker.record((0,), [torch.full((64, 64), 3.0e38, device="cuda")])
    tracker.record((1,), [torch.full((64, 64), 3.0e38, dtype=torch.bfloat16, device="cuda")])
    check_gtp_wgrads_finite(fused_model)


def _flag_warnings(caplog):
    return [
        r
        for r in caplog.records
        if r.levelno == logging.WARNING
        and r.getMessage().startswith("gtp_remat_fused_wgrad_finite_check:")
    ]


def test_kernel_falls_back_for_unsupported_wgrads(fused_model, monkeypatch, caplog):
    """Odd-length bf16, misaligned, strided and fp16 wgrads take the ATen record, with one
    warning."""
    _kernel_or_skip(fused_model)
    monkeypatch.setattr(gtp, "_WARNED", set())
    tracker = fused_model.fc1._nonfinite_wgrad_tracker
    odd = torch.ones(4095, dtype=torch.bfloat16, device="cuda")
    misaligned = torch.ones(4097, dtype=torch.bfloat16, device="cuda")[1:]
    strided = torch.ones(64, 65, dtype=torch.bfloat16, device="cuda").t()
    half = torch.ones(16, dtype=torch.float16, device="cuda")
    odd[-1] = misaligned[-1] = half[-1] = float("nan")
    strided[3, 5] = float("inf")
    with caplog.at_level(logging.WARNING):
        tracker.record((0,), [torch.ones(64, dtype=torch.bfloat16, device="cuda")])
        assert not _flag_warnings(caplog), "the kernel takes this one"
        tracker.record((0, 1, 2, 3), [odd, misaligned, strided, half])
        tracker.record((0,), [half])
    assert len(_flag_warnings(caplog)) == 1
    with pytest.raises(RuntimeError, match=r"4 GTP weight\(s\)"):
        check_gtp_wgrads_finite(fused_model)


def test_kernel_without_sm100_warns_and_records_with_aten(monkeypatch, caplog):
    monkeypatch.setattr(gtp, "_WARNED", set())
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *args: (9, 0))
    with caplog.at_level(logging.WARNING):
        assert _load_wgrad_finite_kernel() is None
    assert len(_flag_warnings(caplog)) == 1


def test_kernel_covers_more_wgrads_than_one_launch_and_split_pieces(monkeypatch):
    """Over MAXT wgrads per call, and wgrads split into pieces that end off block bounds."""
    update_gtp_config(fused_wgrad_finite_check=True)
    names = [f"expert{i}" for i in range(20)]
    model = torch.nn.Module()
    for name in names:
        param = torch.nn.Parameter(torch.zeros(4, 4, device="cuda"))
        param.is_gtp_weight_remat = True
        param.is_routed_expert = True
        param.weight_list = None
        model.register_parameter(name, param)
    first = getattr(model, names[0])
    first.weight_list = [getattr(model, name) for name in names]
    try:
        attach_nonfinite_wgrad_tracker(model)
    finally:
        update_gtp_config(fused_wgrad_finite_check=False)
    tracker = first._nonfinite_wgrad_tracker
    if tracker.kernels is None:
        pytest.skip("the flag kernel needs an SM100+ GPU and nvidia-cutlass-dsl")
    kernels = tracker.kernels
    for piece in (kernels.PIECE, 4 * kernels.VEC * kernels.BLK + kernels.VEC):
        monkeypatch.setattr(kernels, "PIECE", piece)
        wgrads = [torch.ones(256, 640, dtype=torch.bfloat16, device="cuda") for _ in names]
        for index in (0, 9, 19):
            wgrads[index][index % 256, -1] = float("nan")
        tracker.record(first._nonfinite_wgrad_slots, wgrads)
        with pytest.raises(RuntimeError, match=r"3 GTP weight\(s\): expert0, expert9, expert19"):
            check_gtp_wgrads_finite(model)


def test_kernel_record_allocates_no_wgrad_sized_temporary(fused_model):
    _kernel_or_skip(fused_model)
    wgrad = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    fused_model.fc1._nonfinite_wgrad_tracker.record((0,), [wgrad])
    torch.cuda.synchronize()
    assert torch.cuda.max_memory_allocated() - base < (1 << 20)
    check_gtp_wgrads_finite(fused_model)


# --- --gtp-remat-device-grad-finite-check: DDP bucket and loss flags in the tracker ---


def _ddp_model():
    """A GTP model carrying one dense and one expert DDP bucket group, as a DDP wrapper does."""
    model = _GTPModel()
    dense, expert = _bucket_group(model.fc1), _bucket_group(model.expert0)
    for group in (dense, expert):
        group.is_first_batch = False  # Dispatched from the backward hooks.
    model.bucket_groups = [dense]
    model.expert_parallel_bucket_groups = [expert]
    update_gtp_config(fused_wgrad_finite_check=True, device_grad_finite_check=True)
    try:
        attach_nonfinite_wgrad_tracker(model)
    finally:
        update_gtp_config(fused_wgrad_finite_check=False, device_grad_finite_check=False)
    return model


def test_bucket_and_loss_slots_follow_the_weights():
    model = _ddp_model()
    names = model._gtp_nonfinite_wgrad_tracker.names
    assert names[:4] == ["fc1", "fc2", "expert0", "expert1"]
    assert model.bucket_groups[0].nonfinite_grad_slots == (4,)
    assert model.expert_parallel_bucket_groups[0].nonfinite_grad_slots == (5,)
    assert names[4].startswith("dense DDP bucket group 0 bucket #0")
    assert names[5].startswith("expert DDP bucket group 0 bucket #0")
    assert model._gtp_nonfinite_loss_slot == 6 and names[6] == "local forward loss"


def test_without_the_option_buckets_keep_their_host_check(fused_model):
    assert not hasattr(fused_model, "_gtp_nonfinite_loss_slot")
    assert fused_model._gtp_nonfinite_wgrad_tracker.names == ["fc1", "fc2", "expert0", "expert1"]


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_hook_dispatched_bucket_flags_on_device_and_the_model_check_names_it(bad):
    model = _ddp_model()
    group = model.expert_parallel_bucket_groups[0]
    group.buckets[0].grad_data[3] = bad
    group.check_grads(check_for_nan_or_inf=True, check_for_large=False)  # Must not raise.
    model.bucket_groups[0].check_grads(check_for_nan_or_inf=True, check_for_large=False)
    with pytest.raises(RuntimeError, match=r"1 GTP weight\(s\): expert DDP bucket group 0"):
        check_gtp_wgrads_finite(model)
    check_gtp_wgrads_finite(model)  # Reported once: the flags were cleared.


@pytest.mark.parametrize("first_batch, overlap", [(True, True), (False, False)])
def test_bucket_synced_after_the_model_check_validates_on_the_host(first_batch, overlap):
    model = _ddp_model()
    group = model.bucket_groups[0]
    group.is_first_batch = first_batch
    group.ddp_config.overlap_grad_reduce = overlap
    group.buckets[0].grad_data[0] = float("nan")
    with pytest.raises(RuntimeError, match="found NaN in local grad norm for bucket #0"):
        group.check_grads(check_for_nan_or_inf=True, check_for_large=False)
    check_gtp_wgrads_finite(model)  # Nothing was flagged on device.


def test_nonfinite_loss_is_named():
    model = _ddp_model()
    tracker = model._gtp_nonfinite_wgrad_tracker
    loss = torch.tensor(float("nan"), device="cuda")
    tracker.record((model._gtp_nonfinite_loss_slot,), [loss.view(1)])
    with pytest.raises(RuntimeError, match=r"1 GTP weight\(s\): local forward loss"):
        check_gtp_wgrads_finite(model)


def test_injected_bucket_nan_reruns_in_place_then_exits(monkeypatch):
    """A NaN in one bf16 grad bucket goes through the rerun state machine: the step is rerun
    in place, the NaN reproduces, and the job exits (fatal), as the per-bucket check did."""
    machine = _rerun_machine(monkeypatch, RerunMode.VALIDATE_RESULTS)
    statuses = []
    monkeypatch.setattr(
        machine,
        "_log_validation_error_to_file",
        lambda **kwargs: statuses.append(kwargs["status"].value),
    )
    model = _GTPModel()
    param = torch.nn.Parameter(torch.zeros(64, 128, dtype=torch.bfloat16, device="cuda"))
    group = _bucket_group(param)
    group.is_first_batch = False
    model.bucket_groups = [group]
    update_gtp_config(fused_wgrad_finite_check=True, device_grad_finite_check=True)
    try:
        attach_nonfinite_wgrad_tracker(model)
    finally:
        update_gtp_config(fused_wgrad_finite_check=False, device_grad_finite_check=False)

    assert machine.should_run_forward_backward(None)
    for _ in range(2):  # The initial run, then the in-place rerun.
        group.buckets[0].grad_data.zero_()
        group.buckets[0].grad_data[4097] = float("nan")
        group.check_grads(check_for_nan_or_inf=True, check_for_large=False)
        check_gtp_wgrads_finite(model)
        if not machine.should_run_forward_backward(None):
            break
    assert statuses == ["initial_run", "first_rerun_reproducible"]
    _, should_exit, _ = machine.should_checkpoint_and_exit()
    assert should_exit
