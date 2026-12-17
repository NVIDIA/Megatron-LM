# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""``MCORE_MUON_FUSED_ELEMENTWISE`` on a model: trajectories with the switch on and off are
bit-identical.

A GPT model (dense, or MoE with 8 experts at expert-DP 2 as in the 16-GPU proxy) trained with the
recipe's optimizer: Muon with Nesterov 0.95, RMS scaling to 0.18, DeepSeek-V4 coefficients and 10
BF16 Newton-Schulz steps for the matrices, Adam for the rest, weight decay 0.1, gradient clipping
at 1.0, the LayerWise distributed optimizer with the compact layout, overlapped gradient reduce
and parameter gather, and MXFP8 primary weights gathered through the gradient buffer (or BF16
weights). Every step compares, bit for bit: the loss, the reduced gradients, the gradient norm,
the FP32 masters and Muon momentum buffers of every matrix (from their owners), the Adam states,
the BF16 parameters and the raw MXFP8 codes with their dequantized values. Run with
``torchrun --nproc_per_node 4``.
"""

import gc

import pytest
import torch

from megatron.core.optimizer import muon_fused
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

pytestmark = [
    pytest.mark.launch_on_gb200,
    pytest.mark.skipif(not muon_fused.HAVE_TRITON, reason="needs Triton"),
]

_STEPS = 6


def _muon_momenta(model, optimizer):
    """Muon momentum buffers by parameter name, each from its LayerWise owner."""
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
        if owners.item():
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


class TestMuonFusedElementwiseModel:
    """Switch off (Emerging-Optimizers' step) vs on, from identically initialized models."""

    def setup_method(self, method):
        self.harness = _MuonHarness()
        self.harness.setup_method(method)
        # The compact LayerWise layout, as --no-use-layer-wise-param-layout selects.
        self.harness.use_param_layout = False
        self.per_head = False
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
            run_args.clip_grad = 1.0
            return run_args

        self.harness._create_args = create_args_with_recipe_optimizer

    def teardown_method(self, method):
        self.harness.teardown_method(method)

    def _steps(self, args, model, optimizer):
        ids, labels, pos, mask, loss_mask = self.harness._batch()
        history = []
        for _ in range(_STEPS):
            model[0].zero_grad_buffer()
            optimizer.zero_grad()
            if args.overlap_param_gather:
                optimizer.prepare_model_params_for_param_sync()
            model[0].set_is_first_microbatch()
            output = model[0].forward(
                input_ids=ids,
                position_ids=pos,
                attention_mask=mask,
                labels=labels,
                loss_mask=loss_mask,
            )
            # The weights this forward consumed: published by its parameter gather.
            params = _snapshot_params(model[0])
            codes = _FP8ParamHarness.quantized_param_state(model[0])
            loss = output.mean()
            loss.backward()
            model[0].finish_grad_sync()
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
                    momenta=_muon_momenta(model[0], optimizer),
                    adam=_adam_states(optimizer),
                )
            )
        return history

    def _trajectory(self, fused, fp8, num_experts=0, ep=1):
        calls = []
        mp = pytest.MonkeyPatch()
        mp.setattr(muon_fused, "MUON_FUSED_ELEMENTWISE", fused)
        original = muon_fused.newton_schulz_rms_update

        def spy(param, x, **kwargs):
            calls.append(tuple(x.shape))
            return original(param, x, **kwargs)

        mp.setattr(muon_fused, "newton_schulz_rms_update", spy)
        try:
            args, model, optimizer = self.harness._build(fp8, "mxfp8", True, num_experts, ep)
            history = self._steps(args, model, optimizer)
            del model, optimizer
        finally:
            mp.undo()
            gc.collect()
            torch.cuda.empty_cache()
        return history, calls

    def _check(self, fp8, num_experts=0, ep=1):
        with deterministic_mode():
            reference, reference_calls = self._trajectory(False, fp8, num_experts, ep)
            fused, fused_calls = self._trajectory(True, fp8, num_experts, ep)
        assert not reference_calls
        # Every rank owns some matrices of an 8-expert model; dense models may leave a rank none.
        assert fused_calls or not num_experts, "no matrix took the fused kernels"
        gathered = [None] * torch.distributed.get_world_size()
        torch.distributed.all_gather_object(gathered, sorted(set(fused_calls)))
        fused_shapes = sorted({shape for shapes in gathered for shape in shapes})
        assert fused_shapes, "no matrix took the fused kernels on any rank"
        for step, (ref, got) in enumerate(zip(reference, fused)):
            _assert_equal(got["loss"], ref["loss"], f"loss step {step}")
            _assert_equal(got["grad_norm"], ref["grad_norm"], f"grad norm step {step}")
            for kind in ("params", "grads", "masters", "momenta"):
                assert got[kind].keys() == ref[kind].keys() and ref[kind], f"{kind} keys {step}"
                for name in ref[kind]:
                    _assert_equal(got[kind][name], ref[kind][name], f"{kind} step {step} {name}")
            assert len(got["adam"]) == len(ref["adam"]) and ref["adam"], f"adam states {step}"
            for (key, value), (ref_key, ref_value) in zip(got["adam"], ref["adam"]):
                assert key == ref_key
                _assert_equal(value, ref_value, f"adam {key} step {step}")
            if fp8:
                assert ref["codes"], "expected MXFP8 parameters"
                _FP8ParamHarness.assert_state_equal(
                    got["codes"], ref["codes"], f"MXFP8 step {step}"
                )
        if torch.distributed.get_rank() == 0:
            print(f"fused matrices: {len(fused_calls)} updates on rank 0; shapes {fused_shapes}")
        return fused_shapes

    @pytest.mark.skipif(not fp8_available, reason=reason_for_no_fp8)
    @pytest.mark.parametrize("per_head", [False, True], ids=["qkv-projection", "qkv-per-head"])
    def test_dense_mxfp8(self, per_head):
        """Dense GPT, data parallel over all ranks; with per-head QKV splits the attention QKV
        matrices take the fused path as uniform heads, else the reference's projection split."""
        require_fp8_recipe("mxfp8")
        self.per_head = per_head
        shapes = self._check(fp8=True)
        # Per-head splits orthogonalize the QKV matrices as [heads, head rows, columns].
        assert any(len(shape) == 3 for shape in shapes) == per_head, shapes

    def test_dense_bf16(self):
        """BF16 primary weights (no FP8 parameter gather)."""
        self._check(fp8=False)

    @pytest.mark.skipif(not fp8_available, reason=reason_for_no_fp8)
    def test_moe_expert_dp2_mxfp8(self):
        """Muon expert matrices at expert-DP 2, as in the 16-GPU proxy."""
        require_fp8_recipe("mxfp8")
        world = torch.distributed.get_world_size()
        if world < 2 or world % 2:
            pytest.skip("expert-DP 2 needs an even world size of at least 2")
        ep = world // 2
        Utils.destroy_model_parallel()
        Utils.initialize_model_parallel(
            tensor_model_parallel_size=1,
            pipeline_model_parallel_size=1,
            expert_model_parallel_size=ep,
        )
        self._check(fp8=True, num_experts=8, ep=ep)
