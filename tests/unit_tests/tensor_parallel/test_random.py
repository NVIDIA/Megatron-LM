# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import contextlib
import warnings

import pytest
import torch

from megatron.core import parallel_state, process_groups_config
from megatron.core.process_groups_config import (
    ProcessGroupCollection,
    ProcessGroupFallbackWarning,
    enable_strict_process_group_fallbacks,
)
from megatron.core.tensor_parallel import random as random_module
from megatron.core.tensor_parallel.random import (
    CheckpointWithoutOutput,
    CheckpointWithoutOutputManager,
    CudaRNGStatesTracker,
    checkpoint,
    convert_cuda_rng_state,
    cudagraph_needs_generator_registration,
    get_cuda_rng_tracker,
    get_expert_parallel_rng_tracker_name,
    get_gtp_remat_rng_tracker_name,
    is_graph_safe_cuda_rng_tracker,
    model_parallel_cuda_manual_seed,
)
from megatron.core.utils import is_te_min_version
from tests.unit_tests.test_utilities import Utils


def test_cuda_rng_states_tracker():
    rng_tracker = CudaRNGStatesTracker()
    rng_tracker.set_states({"state1": 1234})
    assert rng_tracker.get_states()["state1"] == 1234
    rng_tracker.reset()
    assert rng_tracker.get_states() == {}
    seed = 1111
    rng_tracker.add("state2", seed)
    with pytest.raises(Exception):
        assert rng_tracker.add("state3", seed)
    with pytest.raises(Exception):
        assert rng_tracker.add("state2", 111)
    assert rng_tracker.get_states()['state2'] is not None
    with pytest.raises(Exception):
        assert ()

    rng_tracker.fork("state2")
    torch.cuda.manual_seed(seed)
    rng_state = torch.cuda.get_rng_state()
    assert torch.equal(rng_tracker.get_states()['state2'], rng_state)


@pytest.mark.parametrize("use_cudagraphable_rng", [True, False])
def test_double_fork_cuda_rng_states_tracker(use_cudagraphable_rng):
    rng_tracker = CudaRNGStatesTracker(use_cudagraphable_rng=use_cudagraphable_rng)
    rng_tracker.add("state1", 1234)
    rng_tracker.add("state2", 5678)
    randn_double_fork_1 = []
    randn_double_fork_2 = []
    with rng_tracker.fork("state1"):
        randn_double_fork_1.append(torch.randn(10, device="cuda"))
        with rng_tracker.fork("state2"):
            randn_double_fork_2.append(torch.randn(10, device="cuda"))
            with rng_tracker.fork("state1"):
                randn_double_fork_1.append(torch.randn(10, device="cuda"))
            randn_double_fork_2.append(torch.randn(10, device="cuda"))
        randn_double_fork_1.append(torch.randn(10, device="cuda"))
    if use_cudagraphable_rng:
        double_fork_state1 = rng_tracker.get_states()["state1"].get_state()
        double_fork_state2 = rng_tracker.get_states()["state2"].get_state()
    else:
        double_fork_state1 = rng_tracker.get_states()["state1"]
        double_fork_state2 = rng_tracker.get_states()["state2"]

    rng_tracker.reset()
    rng_tracker.add("state1", 1234)
    rng_tracker.add("state2", 5678)
    randn_single_fork_1 = []
    randn_single_fork_2 = []
    with rng_tracker.fork("state1"):
        randn_single_fork_1.append(torch.randn(10, device="cuda"))
        randn_single_fork_1.append(torch.randn(10, device="cuda"))
        randn_single_fork_1.append(torch.randn(10, device="cuda"))
    with rng_tracker.fork("state2"):
        randn_single_fork_2.append(torch.randn(10, device="cuda"))
        randn_single_fork_2.append(torch.randn(10, device="cuda"))
    if use_cudagraphable_rng:
        single_fork_state1 = rng_tracker.get_states()["state1"].get_state()
        single_fork_state2 = rng_tracker.get_states()["state2"].get_state()
    else:
        single_fork_state1 = rng_tracker.get_states()["state1"]
        single_fork_state2 = rng_tracker.get_states()["state2"]

    assert torch.equal(randn_double_fork_1[0], randn_single_fork_1[0])
    assert torch.equal(randn_double_fork_1[1], randn_single_fork_1[1])
    assert torch.equal(randn_double_fork_1[2], randn_single_fork_1[2])
    assert torch.equal(randn_double_fork_2[0], randn_single_fork_2[0])
    assert torch.equal(randn_double_fork_2[1], randn_single_fork_2[1])
    assert torch.equal(double_fork_state1, single_fork_state1)
    assert torch.equal(double_fork_state2, single_fork_state2)


def test_cudagraph_generator_registration_matches_capture_behavior():
    """Capturing a tracker fork must work when registration follows the detected requirement.

    Regression test for PyTorch 2.14.0a0 builds without lazy generator registration, which
    the version check alone treated as not needing registration.
    """
    rng_tracker = CudaRNGStatesTracker(use_cudagraphable_rng=True)
    rng_tracker.add("state1", 1234)
    needs_registration = cudagraph_needs_generator_registration()
    assert cudagraph_needs_generator_registration() is needs_registration

    graph = torch.cuda.CUDAGraph()
    if needs_registration:
        for state in rng_tracker.get_states().values():
            graph.register_generator_state(state)
    with torch.cuda.graph(graph):
        with rng_tracker.fork("state1"):
            out = torch.rand(16, device="cuda")
    graph.replay()
    torch.cuda.synchronize()
    assert torch.all((out >= 0) & (out < 1))


def test_convert_cuda_rng_state():
    ## Get the default rng state
    torch.cuda.manual_seed(999)
    randn = torch.randn(10, device="cuda")
    rng_state = torch.cuda.get_rng_state()

    try:
        from megatron.core.extensions.transformer_engine import TECudaRNGStatesTracker
    except ImportError:
        TECudaRNGStatesTracker = None

    ## from non-graphable RNG to graphable RNG
    # get state from non-graphable RNG
    tracker = CudaRNGStatesTracker(use_cudagraphable_rng=False)
    tracker.add("state1", 123)
    for i in range(3):
        with tracker.fork("state1"):
            randn = torch.randn(10, device="cuda")
    state = convert_cuda_rng_state(tracker.states_["state1"], to_graphable=True)
    rand_tensors = []
    for i in range(3):
        with tracker.fork("state1"):
            randn = torch.randn(10, device="cuda")
            rand_tensors.append(randn)

    # set state to local graph RNG
    cudagraphable_tracker = CudaRNGStatesTracker(use_cudagraphable_rng=True)
    cudagraphable_tracker.set_states({"state1": state.clone_state()})
    for i in range(3):
        with cudagraphable_tracker.fork("state1"):
            randn = torch.randn(10, device="cuda")
            assert torch.equal(randn, rand_tensors[i])

    # set state to TE RNG
    if TECudaRNGStatesTracker is not None:
        te_tracker = TECudaRNGStatesTracker()
        te_tracker.set_states({"state1": state})
        for i in range(3):
            with te_tracker.fork("state1"):
                randn = torch.randn(10, device="cuda")
                assert torch.equal(randn, rand_tensors[i])

    ## from graphable RNG to non-graphable RNG
    # get state from graphable RNG
    cudagraphable_tracker = CudaRNGStatesTracker(use_cudagraphable_rng=True)
    cudagraphable_tracker.add("state2", 123)
    for i in range(3):
        with cudagraphable_tracker.fork("state2"):
            randn = torch.randn(10, device="cuda")
    state = convert_cuda_rng_state(cudagraphable_tracker.states_["state2"], to_graphable=False)
    rand_tensors = []
    for i in range(3):
        with cudagraphable_tracker.fork("state2"):
            randn = torch.randn(10, device="cuda")
            rand_tensors.append(randn)

    # set state to non-graphable RNG
    tracker = CudaRNGStatesTracker(use_cudagraphable_rng=False)
    tracker.set_states({"state2": state})
    for i in range(3):
        with tracker.fork("state2"):
            randn = torch.randn(10, device="cuda")
            assert torch.equal(randn, rand_tensors[i])

    ## from TE RNG to non-graphable RNG
    if TECudaRNGStatesTracker is not None:
        # get state from TE RNG
        cudagraphable_tracker = TECudaRNGStatesTracker()
        cudagraphable_tracker.add("state3", 123)
        for i in range(3):
            with cudagraphable_tracker.fork("state3"):
                randn = torch.randn(10, device="cuda")
        state = convert_cuda_rng_state(cudagraphable_tracker.states_["state3"], to_graphable=False)
        rand_tensors = []
        for i in range(3):
            with cudagraphable_tracker.fork("state3"):
                randn = torch.randn(10, device="cuda")
                rand_tensors.append(randn)

        # set state to non-graphable RNG
        tracker = CudaRNGStatesTracker(use_cudagraphable_rng=False)
        tracker.set_states({"state3": state})
        for i in range(3):
            with tracker.fork("state3"):
                randn = torch.randn(10, device="cuda")
                assert torch.equal(randn, rand_tensors[i])

    ## After all tests, check if the default rng state is still the same.
    rng_state_final = torch.cuda.get_rng_state()
    assert torch.equal(rng_state, rng_state_final)


def test_model_parallel_cuda_manual_seed():
    Utils.initialize_model_parallel(4, 2)
    model_parallel_cuda_manual_seed(0, force_reset_rng=True)
    rng_tracker = get_cuda_rng_tracker()
    assert rng_tracker.get_states()['model-parallel-rng'] is not None
    Utils.destroy_model_parallel()


def _forbid_global_process_groups(monkeypatch):
    """Make every global group, rank and world-size accessor raise, including by-name imports."""

    def forbidden(*args, **kwargs):
        pytest.fail("the global parallel state was read")

    for name in dir(parallel_state):
        if name.startswith("get_") and name.endswith(
            ("_rank", "_ranks", "_world_size", "_group", "_groups")
        ):
            monkeypatch.setattr(parallel_state, name, forbidden)
            if hasattr(random_module, name):
                monkeypatch.setattr(random_module, name, forbidden)
    monkeypatch.setattr(ProcessGroupCollection, "use_mpu_process_groups", forbidden)


def _tracker_states():
    return {name: state.clone() for name, state in get_cuda_rng_tracker().get_states().items()}


@pytest.mark.parametrize(
    "tp, ep, etp, gtp, egtp",
    [(2, 1, 2, 1, 1), (2, 2, 1, 1, 1), (1, 2, 2, 2, 1), (1, 1, 1, 2, 2), (2, 1, 1, 2, 2)],
)
def test_model_parallel_cuda_manual_seed_from_pg_collection(monkeypatch, tp, ep, etp, gtp, egtp):
    """Seeding from the global grid's collection gives the same states as the global path."""
    if (
        Utils.world_size < 4
        or Utils.world_size % (tp * gtp)
        or Utils.world_size % (etp * ep * egtp)
    ):
        pytest.skip("needs a world size of at least 4 that the grid divides")
    Utils.initialize_model_parallel(
        tensor_model_parallel_size=tp,
        expert_model_parallel_size=ep,
        expert_tensor_parallel_size=etp,
        gtp_remat_size=gtp,
        expert_gtp_remat_size=egtp,
    )
    try:
        model_parallel_cuda_manual_seed(1234, force_reset_rng=True)
        expected = _tracker_states()
        assert (get_gtp_remat_rng_tracker_name() in expected) == (gtp > 1)
        assert (get_gtp_remat_rng_tracker_name(is_expert=True) in expected) == (egtp > 1)

        pg_collection = ProcessGroupCollection.use_mpu_process_groups(
            required_pgs=["tp", "ep", "expt_tp", "gtp_remat", "expt_gtp_remat"]
        )
        with monkeypatch.context() as patch:
            _forbid_global_process_groups(patch)
            model_parallel_cuda_manual_seed(1234, force_reset_rng=True, pg_collection=pg_collection)
        actual = _tracker_states()

        assert actual.keys() == expected.keys()
        for name, state in expected.items():
            assert torch.equal(actual[name], state), name
    finally:
        Utils.destroy_model_parallel()


def test_model_parallel_cuda_manual_seed_uses_pg_collection_groups(monkeypatch):
    """The collection's groups give the ranks, explicit ranks win, and None turns an axis off."""
    if Utils.world_size < 4:
        pytest.skip("needs at least 4 ranks")
    Utils.initialize_model_parallel(tensor_model_parallel_size=2)
    try:
        # A layout that differs from the global one: the global DP group, {0, 2} and {1, 3} on
        # 4 ranks, serves as tp, ep, expt_tp and gtp_remat, while the global TP groups are
        # {0, 1} and {2, 3}. A read of the global TP rank would change the states on ranks 1 and 2.
        dp_group = parallel_state.get_data_parallel_group()
        dp_rank, dp_size = dp_group.rank(), dp_group.size()
        pg_collection = ProcessGroupCollection(
            tp=dp_group, ep=dp_group, expt_tp=dp_group, gtp_remat=dp_group, expt_gtp_remat=None
        )
        with monkeypatch.context() as patch:
            _forbid_global_process_groups(patch)
            model_parallel_cuda_manual_seed(1234, force_reset_rng=True, pg_collection=pg_collection)
            from_collection = _tracker_states()
            model_parallel_cuda_manual_seed(
                1234, force_reset_rng=True, ep_rank=3, pg_collection=pg_collection
            )
            explicit_rank_wins = _tracker_states()
        assert get_gtp_remat_rng_tracker_name() in from_collection
        assert get_gtp_remat_rng_tracker_name(is_expert=True) not in from_collection

        model_parallel_cuda_manual_seed(
            1234,
            force_reset_rng=True,
            tp_rank=dp_rank,
            ep_rank=dp_rank,
            etp_rank=dp_rank,
            gtp_remat_rank=dp_rank,
            egtp_remat_rank=0,
            gtp_remat_world_size=dp_size,
            egtp_remat_world_size=1,
        )
        expected = _tracker_states()
        assert from_collection.keys() == expected.keys()
        for name, state in expected.items():
            assert torch.equal(from_collection[name], state), name

        expert_tracker = get_expert_parallel_rng_tracker_name()
        torch.cuda.manual_seed(1234 + 1024 + 100 * 3 + dp_rank)
        assert torch.equal(explicit_rank_wins[expert_tracker], torch.cuda.get_rng_state())
    finally:
        Utils.destroy_model_parallel()


def test_model_parallel_cuda_manual_seed_falls_back_for_unset_pg_collection_groups(monkeypatch):
    """A group that the collection leaves unset warns and keeps the rank of the global grid."""
    if Utils.world_size < 4 or Utils.world_size % 4:
        pytest.skip("needs a world size that is a multiple of 4")
    monkeypatch.setattr(process_groups_config, "_warned_global_process_group_fallbacks", set())
    Utils.initialize_model_parallel(tensor_model_parallel_size=2, gtp_remat_size=2)
    try:
        model_parallel_cuda_manual_seed(1234, force_reset_rng=True)
        expected = _tracker_states()
        assert get_gtp_remat_rng_tracker_name() in expected

        # A collection from before seeding read the GTP_remat groups: it does not set them.
        pg_collection = ProcessGroupCollection.use_mpu_process_groups(
            required_pgs=["tp", "ep", "expt_tp"]
        )
        with pytest.warns(ProcessGroupFallbackWarning) as record:
            model_parallel_cuda_manual_seed(1234, force_reset_rng=True, pg_collection=pg_collection)
        actual = _tracker_states()
        fallbacks = [
            str(w.message) for w in record if issubclass(w.category, ProcessGroupFallbackWarning)
        ]
        assert len(fallbacks) == 2
        assert "without `pg_collection.gtp_remat`" in fallbacks[0]
        assert "without `pg_collection.expt_gtp_remat`" in fallbacks[1]
        assert actual.keys() == expected.keys()
        for name, state in expected.items():
            assert torch.equal(actual[name], state), name

        with warnings.catch_warnings():
            enable_strict_process_group_fallbacks()
            with pytest.raises(ProcessGroupFallbackWarning, match=r"pg_collection\.gtp_remat"):
                model_parallel_cuda_manual_seed(
                    1234, force_reset_rng=True, pg_collection=pg_collection
                )
            # Nothing is read from the global grid, so nothing warns, when the ranks and world
            # sizes of the unset groups are passed.
            model_parallel_cuda_manual_seed(
                1234,
                force_reset_rng=True,
                gtp_remat_rank=0,
                egtp_remat_rank=0,
                gtp_remat_world_size=1,
                egtp_remat_world_size=1,
                pg_collection=pg_collection,
            )
    finally:
        Utils.destroy_model_parallel()


def test_model_parallel_cuda_manual_seed_keeps_the_global_rank_of_an_unset_group(monkeypatch):
    """Each group that the collection leaves unset warns once and keeps its global rank."""
    if Utils.world_size < 4 or Utils.world_size % 4:
        pytest.skip("needs a world size that is a multiple of 4")
    monkeypatch.setattr(process_groups_config, "_warned_global_process_group_fallbacks", set())
    Utils.initialize_model_parallel(
        tensor_model_parallel_size=2, expert_model_parallel_size=2, expert_tensor_parallel_size=1
    )
    try:
        pg_collection = ProcessGroupCollection.use_mpu_process_groups(required_pgs=["expt_tp"])
        with pytest.warns(ProcessGroupFallbackWarning) as record:
            model_parallel_cuda_manual_seed(1234, force_reset_rng=True, pg_collection=pg_collection)
        actual = _tracker_states()
        fallbacks = [
            str(w.message) for w in record if issubclass(w.category, ProcessGroupFallbackWarning)
        ]
        # One warning per unset group, and none that says the collection itself was omitted.
        assert len(fallbacks) == 4
        for message, name in zip(fallbacks, ("tp", "ep", "gtp_remat", "expt_gtp_remat")):
            assert f"without `pg_collection.{name}`" in message

        model_parallel_cuda_manual_seed(1234, force_reset_rng=True)
        expected = _tracker_states()
        assert actual.keys() == expected.keys()
        for name, state in expected.items():
            assert torch.equal(actual[name], state), name
    finally:
        Utils.destroy_model_parallel()


def test_model_parallel_cuda_manual_seed_needs_a_global_grid_for_omitted_ranks():
    """Without a collection or a global grid, an omitted rank is an error, not rank 0."""
    Utils.initialize_model_parallel()
    Utils.destroy_model_parallel()
    assert not parallel_state.model_parallel_is_initialized()

    with pytest.raises(RuntimeError, match="without tp_rank .*, ep_rank .*, etp_rank .*:"):
        model_parallel_cuda_manual_seed(1234, force_reset_rng=True)
    with pytest.raises(RuntimeError, match=r"without ep_rank \(no global ep group\):"):
        model_parallel_cuda_manual_seed(1234, force_reset_rng=True, tp_rank=0, etp_rank=0)

    # A collection that leaves the group of an omitted rank unset gets the same error; a group
    # that it sets to None is an axis that is off.
    pg_collection = ProcessGroupCollection(
        tp=None, expt_tp=None, gtp_remat=None, expt_gtp_remat=None
    )
    with pytest.raises(RuntimeError, match=r"without ep_rank \(no global ep group\) and with a"):
        model_parallel_cuda_manual_seed(1234, force_reset_rng=True, pg_collection=pg_collection)

    # A caller that passes its ranks still seeds without a grid, with the GTP_remat axes off.
    model_parallel_cuda_manual_seed(1234, force_reset_rng=True, tp_rank=0, ep_rank=0, etp_rank=0)
    assert get_gtp_remat_rng_tracker_name() not in _tracker_states()


def test_checkpoint():
    def test_forward(*input):
        return input[0] + input[1]

    assert torch.equal(
        torch.ones(16) * 3, checkpoint(test_forward, None, torch.ones(16), torch.ones(16) * 2)
    )

    Utils.initialize_model_parallel(tensor_model_parallel_size=2, pipeline_model_parallel_size=1)
    input1 = torch.ones((4, 4)).cuda()
    input1.requires_grad_(True)
    input2 = torch.ones((4, 4)).cuda() * 2
    output = checkpoint(test_forward, True, input1, input2)

    assert torch.equal(output, torch.ones((4, 4)).cuda() * 3)
    assert input1.data.shape == (8,)

    output.sum().backward()
    assert input1.grad is not None
    assert torch.equal(input1.grad, torch.ones((4, 4)).cuda())

    Utils.destroy_model_parallel()


def test_checkpoint_without_output():
    def normal_forward(input):
        x = torch.nn.functional.gelu(input)
        y = x * input
        return y

    def checkpoint_forward(input):
        checkpoint = CheckpointWithoutOutput()
        x = checkpoint.checkpoint(torch.nn.functional.gelu, input)
        y = x * input
        checkpoint.discard_output_and_register_recompute(y)
        return y

    Utils.initialize_model_parallel()

    input1 = torch.ones((4, 4))
    input1.requires_grad_(True)
    output1 = normal_forward(input1)
    input2 = torch.ones((4, 4))
    input2.requires_grad_(True)
    output2 = checkpoint_forward(input2)
    assert torch.equal(output1, output2)

    output1.backward(torch.ones((4, 4)), retain_graph=True)
    output2.backward(torch.ones((4, 4)), retain_graph=True)
    assert torch.equal(input1.grad, input2.grad)


class _ViewSavingLinear(torch.autograd.Function):
    """Saves view tensors in forward to mimic TE GroupedLinear-style backward inputs."""

    @staticmethod
    def forward(ctx, inp, weight):
        inp_2d = inp.reshape(-1, inp.shape[-1])
        inputmats = torch.tensor_split(inp_2d, 2, dim=0)
        ctx.save_for_backward(*inputmats, weight)
        ctx.input_shape = inp.shape
        out_2d = inp_2d.matmul(weight.t())
        return out_2d.reshape(*inp.shape[:-1], weight.shape[0])

    @staticmethod
    def backward(ctx, grad_output):
        *inputmats, weight = ctx.saved_tensors
        for inputmat in inputmats:
            if inputmat.numel() > 0 and inputmat.untyped_storage().size() == 0:
                raise RuntimeError("Saved view tensor points to an empty storage.")

        inp_2d = torch.cat(inputmats, dim=0)
        grad_output_2d = grad_output.reshape(-1, grad_output.shape[-1])
        grad_input_2d = grad_output_2d.matmul(weight)
        grad_weight = grad_output_2d.t().matmul(inp_2d)
        grad_input = grad_input_2d.reshape(ctx.input_shape)
        return grad_input, grad_weight


def test_checkpoint_without_output_view_sharing_regression():
    def normal_forward(input_, weight):
        x = torch.nn.functional.gelu(input_)
        return _ViewSavingLinear.apply(x, weight)

    def checkpoint_forward(input_, weight):
        checkpoint = CheckpointWithoutOutput()
        x = checkpoint.checkpoint(torch.nn.functional.gelu, input_)
        y = _ViewSavingLinear.apply(x, weight)
        checkpoint.discard_output_and_register_recompute(y)
        return y

    Utils.initialize_model_parallel()
    try:
        input1 = torch.randn((3, 2, 8), requires_grad=True)
        weight1 = torch.randn((6, 8), requires_grad=True)

        input2 = input1.detach().clone().requires_grad_(True)
        weight2 = weight1.detach().clone().requires_grad_(True)

        output1 = normal_forward(input1, weight1)
        output2 = checkpoint_forward(input2, weight2)
        assert torch.allclose(output1, output2)

        grad = torch.randn_like(output1)
        output1.backward(grad, retain_graph=True)
        output2.backward(grad, retain_graph=True)
        assert torch.allclose(input1.grad, input2.grad)
        assert torch.allclose(weight1.grad, weight2.grad)
    finally:
        Utils.destroy_model_parallel()


class _FusedResidualNorm(torch.autograd.Function):
    """Mimics TEFusedResidualRMSNorm: returns (norm(input), input) where the
    residual shares storage with the input (the MakeExtraOutput pattern).
    Backward combines grad_norm and grad_residual into a single grad_input."""

    @staticmethod
    def forward(ctx, x, weight):
        rms = x.float().pow(2).mean(-1, keepdim=True).add(1e-6).rsqrt()
        normed = (x.float() * rms).to(x.dtype) * weight
        ctx.save_for_backward(x, weight, rms)
        return normed, x

    @staticmethod
    def backward(ctx, grad_normed, grad_residual):
        x, weight, rms = ctx.saved_tensors
        x_float = x.float()
        normed_float = x_float * rms
        grad_normed_float = (grad_normed * weight).float()
        d = x.shape[-1]
        grad_x = (
            grad_normed_float * rms
            - normed_float * (grad_normed_float * normed_float).sum(-1, keepdim=True) / d
        )
        grad_x = grad_x.to(x.dtype) + grad_residual
        grad_weight = (grad_normed * normed_float.to(x.dtype)).sum(
            dim=tuple(range(grad_normed.ndim - 1))
        )
        return grad_x, grad_weight


@pytest.mark.parametrize("use_manager", [False, True])
def test_checkpoint_without_output_retain_input_tensors(use_manager):
    """CheckpointWithoutOutput with retain_input_tensors=True must not free
    outputs that share storage with inputs (the fused residual norm pattern)."""

    hidden = 32

    def fused_norm(x):
        return _FusedResidualNorm.apply(x, weight)

    def normal_forward(x):
        normed, residual = fused_norm(x)
        return normed + residual

    def checkpoint_forward(x):
        manager = CheckpointWithoutOutputManager() if use_manager else None
        ckpt = CheckpointWithoutOutput(ckpt_manager=manager, retain_input_tensors=True)
        normed, residual = ckpt.checkpoint(fused_norm, x)
        y = normed + residual
        if manager is None:
            ckpt.discard_output_and_register_recompute(y)
        else:
            manager.discard_all_outputs_and_register_unified_recompute(y)
        return y

    Utils.initialize_model_parallel()
    try:
        weight = torch.randn(hidden, requires_grad=True)
        input_ref = torch.randn((4, hidden), requires_grad=True)

        input1 = input_ref.detach().clone().requires_grad_(True)
        output1 = normal_forward(input1)

        input2 = input_ref.detach().clone().requires_grad_(True)
        weight.grad = None
        output2 = checkpoint_forward(input2)
        assert torch.allclose(output1, output2)

        grad = torch.randn_like(output1)
        output1.backward(grad)
        ref_input_grad = input1.grad.clone()

        weight.grad = None
        output2.backward(grad)
        assert torch.allclose(ref_input_grad, input2.grad)
    finally:
        Utils.destroy_model_parallel()


def _te_recompute_queue():
    """Transformer Engine's queue of first-pass recompute state, or None if unavailable."""
    try:
        from transformer_engine.pytorch.distributed import activation_recompute_forward
    except ImportError:
        return None
    return getattr(activation_recompute_forward, "_is_first_fp8_module", None)


@pytest.mark.parametrize("mode", ["no_grad", "input_without_grad"])
def test_checkpoint_without_output_plain_call_without_backward(mode):
    """With grad disabled, or no input that requires grad, checkpoint() is a plain call.

    Nothing is discarded, no Transformer Engine recompute state is left behind, and parameters
    used inside the function still receive gradients.
    """
    Utils.initialize_model_parallel()
    try:
        linear = torch.nn.Linear(8, 8)
        reference = torch.nn.Linear(8, 8)
        reference.load_state_dict(linear.state_dict())
        x = torch.randn(4, 8)
        queue = _te_recompute_queue()
        queue_len = None if queue is None else len(queue)

        checkpoint = CheckpointWithoutOutput()
        with torch.no_grad() if mode == "no_grad" else contextlib.nullcontext():
            hidden = checkpoint.checkpoint(linear, x)
            output = hidden * 2
            checkpoint.discard_output_and_register_recompute(output)

        assert hidden.untyped_storage().size() > 0
        if queue is not None:
            assert len(queue) == queue_len
        if mode == "input_without_grad":
            output.sum().backward()
            (reference(x) * 2).sum().backward()
            assert torch.equal(linear.weight.grad, reference.weight.grad)
            assert torch.equal(linear.bias.grad, reference.bias.grad)
    finally:
        Utils.destroy_model_parallel()


def test_checkpoint_without_output_multiple_hook_tensors():
    """Discarding with several hook tensors on parallel consumers recomputes only once."""
    grad_enabled_per_call = []

    def gelu(x):
        grad_enabled_per_call.append(torch.is_grad_enabled())
        return torch.nn.functional.gelu(x)

    Utils.initialize_model_parallel()
    try:
        input1 = torch.randn(6, 8, requires_grad=True)
        weight_a1 = torch.randn(8, 8, requires_grad=True)
        weight_b1 = torch.randn(8, 8, requires_grad=True)
        input2, weight_a2, weight_b2 = (
            t.detach().clone().requires_grad_(True) for t in (input1, weight_a1, weight_b1)
        )

        checkpoint = CheckpointWithoutOutput()
        hidden = checkpoint.checkpoint(gelu, input1)
        out_a, out_b = hidden @ weight_a1, hidden @ weight_b1
        checkpoint.discard_output_and_register_recompute(out_a)
        checkpoint.discard_output_and_register_recompute(out_b)
        (out_a.sum() + 2 * out_b.sum()).backward()
        assert grad_enabled_per_call == [False, True]

        hidden_ref = torch.nn.functional.gelu(input2)
        ((hidden_ref @ weight_a2).sum() + 2 * (hidden_ref @ weight_b2).sum()).backward()
        assert torch.allclose(input1.grad, input2.grad)
        assert torch.allclose(weight_a1.grad, weight_a2.grad)
        assert torch.allclose(weight_b1.grad, weight_b2.grad)
    finally:
        Utils.destroy_model_parallel()


def _graph_safe_generator_offsets():
    """Philox offsets of the live default generator state and every tracker state."""
    default_generator = torch.cuda.default_generators[torch.cuda.current_device()]
    tracker_states = get_cuda_rng_tracker().get_states()
    return [default_generator.graphsafe_get_state().get_offset()] + [
        tracker_states[name].get_offset() for name in sorted(tracker_states)
    ]


@pytest.mark.parametrize("draw", ["default", "default_then_tracker"])
@pytest.mark.parametrize("fork_tracker", [False, True])
@pytest.mark.parametrize("tracker", ["te", "cudagraphable"])
def test_checkpoint_without_output_replays_graph_safe_rng(tracker, fork_tracker, draw):
    """A rebuild under a graph-safe RNG tracker replays the forward dropout masks.

    Graph-safe trackers hold live generator states that the forward pass advances. The
    rebuild must draw from the forward position of every stream it uses, the current default
    stream and the tracker's, and leave the live states where the forward pass left them.
    """
    if tracker == "te" and not is_te_min_version("1.5.0"):
        pytest.skip("Transformer Engine RNG tracker is unavailable")
    Utils.initialize_model_parallel()
    try:
        model_parallel_cuda_manual_seed(
            123,
            te_rng_tracker=tracker == "te",
            use_cudagraphable_rng=tracker == "cudagraphable",
            force_reset_rng=True,
        )
        assert is_graph_safe_cuda_rng_tracker(get_cuda_rng_tracker())

        def dropout(x):
            y = torch.nn.functional.dropout(x, p=0.5, training=True)
            if draw == "default":
                return y
            with get_cuda_rng_tracker().fork():
                return torch.nn.functional.dropout(y, p=0.5, training=True)

        x = torch.randn(64, 64, device="cuda", requires_grad=True)
        manager = CheckpointWithoutOutputManager()
        with get_cuda_rng_tracker().fork() if fork_tracker else contextlib.nullcontext():
            output = CheckpointWithoutOutput(ckpt_manager=manager).checkpoint(dropout, x)
        # Each p=0.5 dropout keeps an element with scale 2; d(sum(output))/dx is that product.
        expected_grad = (output.detach() != 0).to(x.dtype) * (2 if draw == "default" else 4)
        consumer = output * 1.0
        manager.discard_all_outputs_and_register_unified_recompute(consumer)

        offsets = _graph_safe_generator_offsets()
        consumer.sum().backward()
        torch.testing.assert_close(x.grad, expected_grad, rtol=0, atol=0)
        assert _graph_safe_generator_offsets() == offsets
    finally:
        Utils.destroy_model_parallel()
