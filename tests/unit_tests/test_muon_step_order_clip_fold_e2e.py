# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""``MCORE_MUON_STEP_REORDER`` and ``MCORE_MUON_CLIP_FOLD`` on a model: trajectories with the
switches on and off are bit-identical.

A GPT model (dense, or MoE with 8 experts at expert-DP 2 as in the 16-GPU proxy) trained with the
recipe's optimizer: Muon with ``MCORE_MUON_FUSED_ELEMENTWISE`` on (Nesterov 0.95, RMS scaling to
0.18, DeepSeek-V4 coefficients, 10 BF16 Newton-Schulz steps) for the matrices, Sinkhorn or Adam
for the embedding and output layer, Adam for the rest, weight decay 0.1, the LayerWise
distributed optimizer (compact layout) nested in the outer ChainedOptimizer with the Adam
DistributedOptimizers, overlapped gradient reduce and parameter gather, and MXFP8 primary weights
gathered through the gradient buffer (or BF16 weights). The gradient clip is active (clip_grad
far below the norm: coefficient below 1) or inactive (far above: coefficient clamped to 1), and
after the gradient reduction subnormal values are written into every LayerWise gradient, which
TE's clip multiply flushes to zero also at a coefficient of 1. Each case runs the reference (both
switches off), the reorder, the fold and both; every step compares, bit for bit: the loss, the
reduced gradients, the gradient norm, the FP32 masters and Muon/Sinkhorn momentum buffers of every
matrix (from their owners), the Adam states, the BF16 parameters and the raw MXFP8 codes with
their dequantized values. The test also checks that every fused matrix took its coefficient in
the momentum pass with the fold, and that the reorder changed the update order. One case replays
the forward-backward from a CUDA graph with the optimizer step eager in between, as
--cuda-graph-impl full_iteration does. Run with ``torchrun --nproc_per_node 4``.
"""

import gc

import pytest
import torch

from megatron.core.full_cuda_graph import get_shared_capture_stream
from megatron.core.optimizer import muon_clip_fold, muon_fused, muon_step_order, sinkhorn_fused
from megatron.core.tensor_parallel.random import prime_cuda_rng_states_for_graph_capture
from tests.unit_tests.a2a_overlap.utils import deterministic_mode
from tests.unit_tests.test_fp8_param import TestFP8Param as _FP8ParamHarness
from tests.unit_tests.test_fp8_param_gather_policy import require_fp8_recipe
from tests.unit_tests.test_muon_fp8_param_gather import TestMuonFP8ParamGather as _MuonHarness
from tests.unit_tests.test_muon_fp8_param_gather import (
    _assert_equal,
    _snapshot_grads,
    _snapshot_masters,
    _snapshot_params,
    fp8_available,
    reason_for_no_fp8,
)
from tests.unit_tests.test_utilities import Utils


def _assert_bitwise_equal(actual, expected, msg):
    """``_assert_equal`` on the raw bytes: torch.equal treats -0.0 and +0.0 (and NaN payloads)
    alike, and the switches claim the same bits."""
    assert actual.dtype == expected.dtype and actual.shape == expected.shape, msg
    if torch.equal(
        actual.detach().contiguous().reshape(-1).view(torch.uint8),
        expected.detach().contiguous().reshape(-1).view(torch.uint8),
    ):
        return
    _assert_equal(actual, expected, msg)  # reports the largest difference when values differ
    raise AssertionError(f"{msg}: equal values with different bits (signed zeros or NaN payloads)")


pytestmark = [
    pytest.mark.launch_on_gb200,
    pytest.mark.skipif(not muon_fused.HAVE_TRITON, reason="needs Triton"),
]

_STEPS = 5
_CAPTURE_STEP = 2
_VARIANTS = [(True, False), (False, True), (True, True)]  # (reorder, fold) against (False, False)


def _momenta(model, optimizer):
    """Muon and Sinkhorn momentum buffers by parameter name, each from its LayerWise owner."""
    layerwise = optimizer.chained_optimizers[0]
    local = {}
    for child in layerwise.chained_optimizers:
        state = child.optimizer.state
        for model_group, main_group in zip(child.float16_groups, child.fp32_from_float16_groups):
            for model_param, main_param in zip(model_group, main_group):
                if "momentum_buffer" in state.get(main_param, {}):
                    local[model_param] = state[main_param]["momentum_buffer"]
        for model_group in child.fp32_from_fp32_groups:
            for param in model_group:
                if "momentum_buffer" in state.get(param, {}):
                    local[param] = state[param]["momentum_buffer"]
    param_buffers = {
        p: buffer for buffer in model.buffers + model.expert_parallel_buffers for p in buffer.params
    }
    result = {}
    for name, param in model.named_parameters():
        if not getattr(param, "is_managed_by_layer_wise_optimizer", False):
            continue
        momentum = local.get(param)
        value = torch.zeros(param.shape, dtype=torch.float32, device=param.device)
        owners = torch.tensor(int(momentum is not None), device=param.device)
        if momentum is not None:
            value.copy_(momentum)
        group = param_buffers[param].data_parallel_group
        torch.distributed.all_reduce(value, group=group)
        torch.distributed.all_reduce(owners, group=group)
        assert owners.item() == 1, f"Expected one LayerWise owner for {name}"
        result[name] = value
    return result


def _adam_states(optimizer):
    """The scalar optimizer's state tensors, in its parameter order (this rank's shards)."""
    states = []
    for child in optimizer.chained_optimizers[1:]:
        inner = child.optimizer
        for group in inner.param_groups:
            for param in group["params"]:
                for key, value in sorted(inner.state.get(param, {}).items()):
                    if torch.is_tensor(value):
                        states.append((key, value.detach().clone()))
    return states


def _inject_subnormals(model):
    """Subnormal values in every LayerWise gradient (the same on every rank and trajectory)."""
    for param in model.parameters():
        grad = getattr(param, "main_grad", None)
        if grad is None or not getattr(param, "is_managed_by_layer_wise_optimizer", False):
            continue
        flat = grad.view(-1)
        flat[3::89] = 1e-40
        flat[5::89] = -3e-42


class TestMuonStepOrderClipFoldModel:
    """Both switches off vs each switch and both on, from identically initialized models."""

    def setup_method(self, method):
        self.harness = _MuonHarness()
        self.harness.setup_method(method)
        # The compact LayerWise layout, as --no-use-layer-wise-param-layout selects.
        self.harness.use_param_layout = False
        self.sinkhorn = False
        self.sinkhorn_fused = True
        self.per_head = True
        self.clip_grad = 1e-4
        create_args = self.harness._create_args

        def create_args_with_recipe_optimizer(*args, **kwargs):
            run_args = create_args(*args, **kwargs)
            run_args.muon_scale_mode = "rms"
            run_args.muon_extra_scale_factor = 0.18
            run_args.muon_nesterov = True
            run_args.muon_momentum = 0.95
            run_args.muon_coefficient_type = "deepseekv4"
            run_args.muon_num_ns_steps = 10
            run_args.muon_split_qkv_per_head = self.per_head
            run_args.weight_decay = 0.1
            run_args.clip_grad = self.clip_grad
            run_args.muon_use_sinkhorn = self.sinkhorn
            if self.sinkhorn:
                # Sinkhorn updates the embedding and the output layer as separate whole matrices.
                run_args.untie_embeddings_and_output_weights = True
            # The NaN check syncs with the host, which a capture rejects (as in graphed runs).
            run_args.check_for_nan_in_loss_and_grad = False
            return run_args

        self.harness._create_args = create_args_with_recipe_optimizer

    def teardown_method(self, method):
        self.harness.teardown_method(method)

    def _forward_backward(self, model, batch):
        ids, labels, pos, mask, loss_mask = batch
        model[0].set_is_first_microbatch()
        output = model[0].forward(
            input_ids=ids, position_ids=pos, attention_mask=mask, labels=labels, loss_mask=loss_mask
        )
        loss = output.mean()
        loss.backward()
        model[0].finish_grad_sync()
        return loss

    def _steps(self, model, optimizer, graphed):
        batch = self.harness._batch()
        history = []
        graph, static_loss = None, None
        for step in range(_STEPS):
            model[0].zero_grad_buffer()
            optimizer.zero_grad()
            optimizer.prepare_model_params_for_param_sync()
            if graphed and step >= _CAPTURE_STEP:
                if graph is None:
                    if hasattr(torch.autograd.graph, "set_override_stale_capture_stream"):
                        torch.autograd.graph.set_override_stale_capture_stream(True)
                    torch.distributed.barrier()
                    torch.cuda.synchronize()
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(
                        graph, stream=get_shared_capture_stream(), capture_error_mode="thread_local"
                    ):
                        prime_cuda_rng_states_for_graph_capture()
                        static_loss = self._forward_backward(model, batch)
                    torch.cuda.synchronize()
                    torch.distributed.barrier()
                graph.replay()
                loss = static_loss
            else:
                loss = self._forward_backward(model, batch)
            _inject_subnormals(model[0])
            # The weights this forward consumed: published by its parameter gather.
            params = _snapshot_params(model[0])
            codes = _FP8ParamHarness.quantized_param_state(model[0])
            grads = _snapshot_grads(model[0])
            ok, grad_norm, _ = optimizer.step()
            assert ok
            history.append(
                dict(
                    loss=loss.detach().clone(),
                    grad_norm=torch.tensor(float(grad_norm), dtype=torch.float64),
                    params=params,
                    codes=codes,
                    grads=grads,
                    masters=_snapshot_masters(model[0], optimizer),
                    momenta=_momenta(model[0], optimizer),
                    adam=_adam_states(optimizer),
                )
            )
        if graph is not None:
            del graph
            torch.cuda.synchronize()
        return history

    def _trajectory(self, reorder, fold, fp8, num_experts, ep, graphed):
        calls = {"momentum": 0, "folded": 0, "order": []}
        mp = pytest.MonkeyPatch()
        mp.setattr(muon_fused, "MUON_FUSED_ELEMENTWISE", True)
        mp.setattr(muon_step_order, "MUON_STEP_REORDER", reorder)
        mp.setattr(muon_clip_fold, "MUON_CLIP_FOLD", fold)
        mp.setattr(sinkhorn_fused, "SINKHORN_FUSED", self.sinkhorn_fused)
        momentum_update = muon_fused.momentum_update
        newton_schulz = muon_fused.newton_schulz_rms_update

        def momentum_spy(grad, momentum_buffer, momentum, nesterov, grad_scale=None):
            calls["momentum"] += 1
            calls["folded"] += grad_scale is not None
            return momentum_update(grad, momentum_buffer, momentum, nesterov, grad_scale=grad_scale)

        def newton_schulz_spy(param, x, **kwargs):
            calls["order"].append(tuple(param.shape))
            return newton_schulz(param, x, **kwargs)

        mp.setattr(muon_fused, "momentum_update", momentum_spy)
        mp.setattr(muon_fused, "newton_schulz_rms_update", newton_schulz_spy)
        try:
            args, model, optimizer = self.harness._build(fp8, "mxfp8", True, num_experts, ep)
            history = self._steps(model, optimizer, graphed)
            del model, optimizer
        finally:
            mp.undo()
            gc.collect()
            torch.cuda.empty_cache()
        return history, calls

    def _check(self, fp8=True, num_experts=0, ep=1, graphed=False):
        if fp8:
            require_fp8_recipe("mxfp8")
        with deterministic_mode():
            reference, ref_calls = self._trajectory(False, False, fp8, num_experts, ep, graphed)
            runs = [
                (reorder, fold, *self._trajectory(reorder, fold, fp8, num_experts, ep, graphed))
                for reorder, fold in _VARIANTS
            ]
        # Per-rank failures are collected and checked on all ranks together, after the last
        # collective, so that a failing rank cannot leave the others waiting.
        errors = []
        active = [ref["grad_norm"].item() > self.clip_grad for ref in reference]
        if any(active) != all(active) or all(active) != (self.clip_grad < 1.0):
            errors.append(f"clip activity {active} does not match clip_grad {self.clip_grad}")
        # No fold without the switch, every fused matrix folded with it; the reorder changes
        # the order somewhere.
        reordered = False
        if ref_calls["folded"]:
            errors.append(f"reference folded {ref_calls['folded']} momentum passes")
        for reorder, fold, _, calls in runs:
            label = f"reorder={reorder} fold={fold}"
            if calls["momentum"] != ref_calls["momentum"]:
                errors.append(
                    f"{label}: {calls['momentum']} fused matrices, "
                    f"reference {ref_calls['momentum']}"
                )
            if calls["folded"] != (calls["momentum"] if fold else 0):
                errors.append(f"{label}: {calls['folded']} of {calls['momentum']} folded")
            if sorted(calls["order"]) != sorted(ref_calls["order"]):
                errors.append(f"{label}: other matrices updated")
            reordered |= reorder and calls["order"] != ref_calls["order"]
        for reorder, fold, history, _ in runs:
            label = f"reorder={reorder} fold={fold}"
            try:
                for step, (ref, got) in enumerate(zip(reference, history)):
                    _assert_bitwise_equal(got["loss"], ref["loss"], f"{label} loss step {step}")
                    _assert_bitwise_equal(
                        got["grad_norm"], ref["grad_norm"], f"{label} grad norm step {step}"
                    )
                    for kind in ("params", "grads", "masters", "momenta"):
                        assert got[kind].keys() == ref[kind].keys() and ref[kind], f"{kind} {step}"
                        for name in ref[kind]:
                            _assert_bitwise_equal(
                                got[kind][name],
                                ref[kind][name],
                                f"{label} {kind} step {step} {name}",
                            )
                    assert len(got["adam"]) == len(ref["adam"]) and ref["adam"], f"adam {step}"
                    for (key, value), (ref_key, ref_value) in zip(got["adam"], ref["adam"]):
                        assert key == ref_key
                        _assert_bitwise_equal(value, ref_value, f"{label} adam {key} step {step}")
                    if fp8:
                        assert ref["codes"], "expected MXFP8 parameters"
                        _FP8ParamHarness.assert_state_equal(
                            got["codes"], ref["codes"], f"{label} MXFP8 step {step}"
                        )
            except AssertionError as error:
                errors.append(str(error))
        flags = torch.tensor(
            [int(reordered), int(ref_calls["momentum"] > 0), len(errors)],
            dtype=torch.int64,
            device="cuda",
        )
        torch.distributed.all_reduce(flags)
        assert not errors, f"rank {torch.distributed.get_rank()}: " + "; ".join(errors)
        assert flags[2].item() == 0, "another rank failed"
        assert flags[1].item() > 0, "no matrix took the fused step on any rank"
        assert flags[0].item() > 0, "the reorder changed the update order on no rank"
        if torch.distributed.get_rank() == 0:
            print(
                f"fused matrices per step on rank 0: {ref_calls['momentum'] // _STEPS}; "
                f"grad norms {[round(ref['grad_norm'].item(), 4) for ref in reference]}"
            )

    @pytest.mark.skipif(not fp8_available, reason=reason_for_no_fp8)
    @pytest.mark.parametrize("clip_grad", [1e-4, 1e4], ids=["clip-active", "clip-clamped-to-1"])
    def test_dense_mxfp8(self, clip_grad):
        """Dense GPT, data parallel over all ranks, per-head QKV splits (fused as batches)."""
        self.clip_grad = clip_grad
        self._check()

    @pytest.mark.skipif(not fp8_available, reason=reason_for_no_fp8)
    def test_dense_mxfp8_qkv_projection_split(self):
        """Projection-split QKV matrices fall back to Emerging-Optimizers' step: with the fold,
        TE's clip multiply runs on their gradient right before that step."""
        self.per_head = False
        self._check()

    @pytest.mark.skipif(not fp8_available, reason=reason_for_no_fp8)
    @pytest.mark.parametrize("fused", [True, False], ids=["sinkhorn-fused", "sinkhorn-eo"])
    def test_dense_mxfp8_sinkhorn_embeddings(self, fused):
        """Sinkhorn embedding and output layer in the LayerWise chain: their gradients keep TE's
        multiply in the clip (MCORE_SINKHORN_FUSED on and off)."""
        pytest.importorskip("emerging_optimizers.orthogonalized_optimizers.sinkhorn_utils")
        self.sinkhorn = True
        self.sinkhorn_fused = fused
        self._check()

    @pytest.mark.skipif(not fp8_available, reason=reason_for_no_fp8)
    def test_dense_mxfp8_cuda_graph(self):
        """Forward-backward replayed from one CUDA graph (parameter gathers inside it), the
        optimizer step eager in between; the clip clamped to 1."""
        self.clip_grad = 1e4
        self._check(graphed=True)

    def test_dense_bf16(self):
        """BF16 primary weights (no FP8 parameter gather)."""
        self._check(fp8=False)

    @pytest.mark.skipif(not fp8_available, reason=reason_for_no_fp8)
    @pytest.mark.parametrize("clip_grad", [1e-4, 1e4], ids=["clip-active", "clip-clamped-to-1"])
    def test_moe_expert_dp2_mxfp8(self, clip_grad):
        """Muon expert matrices at expert-DP 2, as in the 16-GPU proxy."""
        world = torch.distributed.get_world_size()
        if world < 2 or world % 2:
            pytest.skip("expert-DP 2 needs an even world size of at least 2")
        self.clip_grad = clip_grad
        ep = world // 2
        Utils.destroy_model_parallel()
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=1,
            pipeline_model_parallel_size=1,
            expert_model_parallel_size=ep,
        )
        self._check(num_experts=8, ep=ep)
