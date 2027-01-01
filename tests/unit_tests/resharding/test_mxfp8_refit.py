# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import pytest
import torch

from megatron.core.inference.quantization.mxfp8_tensor import MXFP8Tensor
from megatron.core.resharding.copy_services.base import CopyService
from megatron.core.resharding.execution import execute_reshard_plan
from megatron.core.resharding.transforms import MXFP8ReshardTransform
from megatron.core.resharding.utils import ReshardPlan, TransferOp
from tests.unit_tests.test_utilities import te_reads_legacy_grouped_env

_IS_BLACKWELL = torch.cuda.is_available() and (torch.cuda.get_device_properties(0).major >= 10)

try:
    from flashinfer import mxfp8_quantize

    _HAVE_FLASHINFER = True
except ImportError:
    _HAVE_FLASHINFER = False

from megatron.core.inference.moe.flashinfer_mxfp8 import (
    HAVE_FLASHINFER_CUTLASS_MXFP8,
    HAVE_FLASHINFER_ROUTED_MXFP8,
    prepare_cutlass_mxfp8_weights,
    prepare_routed_mxfp8_weights,
)

pytestmark = [
    pytest.mark.skipif(not _IS_BLACKWELL, reason="MXFP8 tests require Blackwell GPU (SM >= 10)"),
    pytest.mark.launch_on_gb200,
]


# ===========================================================================
# MXFP8ReshardTransform
# ===========================================================================


class TestMXFP8ReshardTransform:
    """Tests for the core MXFP8 reshard transform (transforms.py).

    These test the receiver-side BF16→MXFP8 conversion paths that run on
    every refit iteration, including the critical 1D-scale accumulation
    logic that avoids corrupting swizzled scales from partial updates.
    """

    @pytest.mark.skipif(not _HAVE_FLASHINFER, reason="test requires FlashInfer")
    def test_finalize_recv_bf16_2d_scale(self):
        """Receiver-side conversion with 2D scale: immediate per-slice quantization."""
        from megatron.core.inference.quantization.mxfp8_tensor import MXFP8Tensor
        from megatron.core.resharding.transforms import MXFP8ReshardTransform

        M, K = 64, 128
        buf = MXFP8Tensor.from_bf16(torch.randn(M, K, dtype=torch.bfloat16, device="cuda"))

        if buf.scale.ndim != 2:
            pytest.skip("FlashInfer produced 1D swizzled scale; 2D-scale test not applicable")

        t = MXFP8ReshardTransform(
            convertible_params={"decoder.weight"},
            persistent_buffers={"decoder.weight": buf},
            convert_on_send=False,
        )

        new_data = torch.randn(M, K, dtype=torch.bfloat16, device="cuda")
        t.finalize_recv("decoder.weight", (slice(None), slice(None)), [new_data])

        expected = MXFP8Tensor.from_bf16(new_data)
        assert torch.equal(buf.data, expected.data)
        assert torch.equal(buf.scale, expected.scale)

    @pytest.mark.skipif(not _HAVE_FLASHINFER, reason="test requires FlashInfer")
    def test_finalize_recv_bf16_1d_scale_accumulation(self):
        """Receiver-side conversion with 1D scale: accumulate slices then quantize."""
        from megatron.core.inference.quantization.mxfp8_tensor import MXFP8Tensor
        from megatron.core.resharding.transforms import MXFP8ReshardTransform

        M, K = 64, 128
        buf = MXFP8Tensor.from_bf16(torch.randn(M, K, dtype=torch.bfloat16, device="cuda"))

        if buf.scale.ndim != 1:
            pytest.skip("FlashInfer produced 2D scale; 1D-scale accumulation test not applicable")

        t = MXFP8ReshardTransform(
            convertible_params={"decoder.weight"},
            persistent_buffers={"decoder.weight": buf},
            convert_on_send=False,
        )

        full_data = torch.randn(M, K, dtype=torch.bfloat16, device="cuda")
        half = M // 2

        # First slice: should accumulate (not finalize yet)
        t.finalize_recv("decoder.weight", (slice(0, half), slice(None)), [full_data[:half]])
        assert "decoder.weight" in t._pending_1d, "Should be pending after partial slice"

        # Second slice: should trigger final quantization
        t.finalize_recv("decoder.weight", (slice(half, M), slice(None)), [full_data[half:]])
        assert "decoder.weight" not in t._pending_1d, "Should be finalized after all slices"

        expected = MXFP8Tensor.from_bf16(full_data)
        assert torch.equal(buf.data, expected.data)
        assert torch.equal(buf.scale, expected.scale)

    @pytest.mark.skipif(not _HAVE_FLASHINFER, reason="test requires FlashInfer")
    def test_finalize_recv_1d_scale_wrong_element_count(self):
        """1D accumulation should raise if total elements don't match (duplicate slices)."""
        from megatron.core.inference.quantization.mxfp8_tensor import MXFP8Tensor
        from megatron.core.resharding.transforms import MXFP8ReshardTransform

        M, K = 64, 128
        buf = MXFP8Tensor.from_bf16(torch.randn(M, K, dtype=torch.bfloat16, device="cuda"))
        if buf.scale.ndim != 1:
            pytest.skip("Need 1D scale for this test")

        t = MXFP8ReshardTransform(
            convertible_params={"decoder.weight"},
            persistent_buffers={"decoder.weight": buf},
            convert_on_send=False,
        )

        half_data = torch.randn(M // 2, K, dtype=torch.bfloat16, device="cuda")
        t.finalize_recv("decoder.weight", (slice(0, M // 2), slice(None)), [half_data])

        with pytest.raises(AssertionError, match="duplicate or missing"):
            overlap = torch.randn(M // 2 + 1, K, dtype=torch.bfloat16, device="cuda")
            t.finalize_recv("decoder.weight", (slice(M // 2 - 1, M), slice(None)), [overlap])

    def test_repeated_finalize_updates_persistent_buffer_outside_inference_mode(self):
        """Persistent buffers created in inference mode remain mutable across refits."""
        from megatron.core.inference.quantization import utils as quantization_utils
        from megatron.core.inference.quantization.mxfp8_tensor import MXFP8Tensor
        from megatron.core.resharding.transforms import MXFP8ReshardTransform

        M, K = 64, 128
        with torch.inference_mode():
            model = torch.nn.Linear(K, M, bias=False).to(dtype=torch.bfloat16, device="cuda")
            _pre_quantize_linear(model)
            buffers = quantization_utils.quantize_params_to_mxfp8(model, backend="triton")
        buf = buffers["weight"]
        assert not torch.is_inference(buf.data)
        assert not torch.is_inference(buf.scale)

        transform = MXFP8ReshardTransform(convertible_params={"weight"}, persistent_buffers=buffers)
        data_ptr = buf.data.data_ptr()
        scale_ptr = buf.scale.data_ptr()

        for _ in range(2):
            assert torch.is_grad_enabled()
            assert not torch.is_inference_mode_enabled()
            new_data = torch.randn(M, K, dtype=torch.bfloat16, device="cuda")
            transform.finalize_recv("weight", (slice(None), slice(None)), [new_data])
            expected = MXFP8Tensor.from_bf16(new_data, backend="triton")
            assert torch.equal(buf.data, expected.data)
            assert torch.equal(buf.scale.view(torch.uint8), expected.scale.view(torch.uint8))
            assert buf.data.data_ptr() == data_ptr
            assert buf.scale.data_ptr() == scale_ptr
            assert buf.backend == "triton"
            assert buf.scale.dtype == torch.float8_e8m0fnu

    def test_full_prepare_recv_skips_staging_zero_fill(self, monkeypatch):
        """A complete receive need not initialize storage that the transport overwrites."""
        buf = MXFP8Tensor.from_bf16(
            torch.randn(64, 128, dtype=torch.bfloat16, device="cuda"), backend="triton"
        )
        transform = MXFP8ReshardTransform(
            convertible_params={"decoder.weight"}, persistent_buffers={"decoder.weight": buf}
        )

        def fail_zeros(*args, **kwargs):
            raise AssertionError("full receive unexpectedly zero-initialized staging storage")

        monkeypatch.setattr(torch, "zeros", fail_zeros)
        recv_buffers = transform.prepare_recv("decoder.weight", (slice(None), slice(None)))

        assert recv_buffers[0].shape == buf.shape
        assert recv_buffers[0].dtype == torch.bfloat16

    def test_sender_side_conversion_supports_explicit_triton_backend(self):
        """A sender without persistent buffers can select the Triton wire format."""
        from megatron.core.resharding.transforms import MXFP8ReshardTransform

        transform = MXFP8ReshardTransform(
            convertible_params={"decoder.weight"},
            persistent_buffers={},
            convert_on_send=True,
            backend="triton",
        )
        source = torch.nn.Parameter(
            torch.randn(64, 128, dtype=torch.bfloat16, device="cuda"), requires_grad=False
        )
        data, scale = transform.prepare_send("decoder.weight", (slice(None), slice(None)), source)

        assert data.dtype == torch.float8_e4m3fn
        assert scale.dtype == torch.float8_e8m0fnu

    def test_sender_side_conversion_requires_explicit_backend(self):
        """A sender without persistent buffers cannot infer its wire format."""
        from megatron.core.resharding.transforms import MXFP8ReshardTransform

        with pytest.raises(AssertionError, match="backend is required for sender-side conversion"):
            MXFP8ReshardTransform(
                convertible_params={"decoder.weight"}, persistent_buffers={}, convert_on_send=True
            )

    def test_mixed_persistent_buffer_backends_are_rejected(self):
        from megatron.core.inference.quantization.mxfp8_tensor import MXFP8Tensor
        from megatron.core.resharding.transforms import MXFP8ReshardTransform

        triton_buffer = MXFP8Tensor.from_bf16(
            torch.randn(64, 128, dtype=torch.bfloat16, device="cuda"), backend="triton"
        )
        flashinfer_buffer = MXFP8Tensor(
            data=triton_buffer.data.clone(),
            scale=triton_buffer.scale.view(torch.uint8).clone(),
            dtype=torch.bfloat16,
            backend="flashinfer",
        )

        with pytest.raises(ValueError, match="backend is 'flashinfer'; expected 'triton'"):
            MXFP8ReshardTransform(
                convertible_params={"first", "second"},
                persistent_buffers={"first": triton_buffer, "second": flashinfer_buffer},
            )

    @pytest.mark.parametrize("grouped_gemm_backend", ["torch", "vllm"])
    def test_concatenated_moe_buffers_remain_refittable(self, grouped_gemm_backend):
        """Lazy MoE stacking must not replace persistent storage with inference tensors."""
        from megatron.core.inference.quantization.mxfp8_tensor import MXFP8Tensor
        from megatron.core.resharding.transforms import MXFP8ReshardTransform
        from megatron.core.transformer.moe.experts import InferenceGroupedMLP

        class Namespace:
            _stack_mxfp8_linear_weight = InferenceGroupedMLP._stack_mxfp8_linear_weight

        num_experts, M, K = 2, 64, 128
        grouped_mlp = Namespace()
        grouped_mlp.num_local_experts = num_experts
        grouped_mlp.inference_grouped_gemm_backend = grouped_gemm_backend
        buffers = {}
        for linear_name in ("linear_fc1", "linear_fc2"):
            linear = Namespace()
            setattr(grouped_mlp, linear_name, linear)
            for expert_idx in range(num_experts):
                tensor = MXFP8Tensor.from_bf16(
                    torch.randn(M, K, dtype=torch.bfloat16, device="cuda"), backend="triton"
                )
                if expert_idx == 0:
                    tensor.dtype = None  # Simulate a legacy direct constructor.
                setattr(linear, f"weight{expert_idx}", tensor)
                buffers[f"{linear_name}.weight{expert_idx}"] = tensor

        with torch.inference_mode():
            InferenceGroupedMLP._build_concatenated_mxfp8_weights(grouped_mlp)

        assert not torch.is_inference(grouped_mlp._fc1_weight.data)
        assert not torch.is_inference(grouped_mlp._fc1_weight.scale)
        assert not torch.is_inference(grouped_mlp._fc2_weight.data)
        assert not torch.is_inference(grouped_mlp._fc2_weight.scale)
        assert grouped_mlp._fc1_weight.dtype == torch.bfloat16
        assert grouped_mlp._fc2_weight.dtype == torch.bfloat16

        transform = MXFP8ReshardTransform(
            convertible_params=set(buffers), persistent_buffers=buffers
        )
        for name, buf in buffers.items():
            data_ptr = buf.data.data_ptr()
            scale_ptr = buf.scale.data_ptr()
            new_data = torch.randn(M, K, dtype=torch.bfloat16, device="cuda")
            transform.finalize_recv(name, (slice(None), slice(None)), [new_data])
            expected = MXFP8Tensor.from_bf16(new_data, backend="triton")

            assert torch.equal(buf.data, expected.data)
            assert torch.equal(buf.scale.view(torch.uint8), expected.scale.view(torch.uint8))
            assert buf.data.data_ptr() == data_ptr
            assert buf.scale.data_ptr() == scale_ptr
            assert buf.backend == "triton"

    @pytest.mark.parametrize(
        ("backend", "rows", "prepare_weights"),
        [
            pytest.param(
                "trtllm",
                256,
                prepare_routed_mxfp8_weights,
                marks=pytest.mark.skipif(
                    not HAVE_FLASHINFER_ROUTED_MXFP8, reason="test requires FlashInfer routed MXFP8"
                ),
                id="routed",
            ),
            pytest.param(
                "cutlass",
                128,
                prepare_cutlass_mxfp8_weights,
                marks=pytest.mark.skipif(
                    not HAVE_FLASHINFER_CUTLASS_MXFP8,
                    reason="test requires FlashInfer CUTLASS MXFP8",
                ),
                id="cutlass",
            ),
        ],
    )
    def test_flashinfer_moe_buffers_refresh_in_place(
        self, backend, rows, prepare_weights, monkeypatch
    ):
        """Refit updates FlashInfer weights in place without changing graph addresses."""
        from megatron.core.inference.moe import InferenceGroupedGemmBackend
        from megatron.core.inference.moe.flashinfer_mxfp8 import flashinfer_routed_mxfp8_moe
        from megatron.core.inference.quantization.mxfp8_tensor import MXFP8Tensor
        from megatron.core.resharding.transforms import MXFP8ReshardTransform
        from megatron.core.transformer.moe.experts import InferenceGroupedMLP

        class Namespace:
            _stack_mxfp8_linear_weight = InferenceGroupedMLP._stack_mxfp8_linear_weight

        # Match a production-supported FlashInfer configuration: the global
        # expert count is divisible by four and this rank owns two experts.
        # The SM100 runner has no tuning configuration for the earlier compact
        # 96x128/16-token synthetic shape.
        num_experts, num_local_experts = 8, 2
        grouped_mlp = Namespace()
        grouped_mlp.num_local_experts = num_local_experts
        grouped_mlp.inference_grouped_gemm_backend = InferenceGroupedGemmBackend.FLASHINFER
        grouped_mlp.config = Namespace()
        grouped_mlp.config.inference_flashinfer_backend = backend
        grouped_mlp._concatenated_weights_built = False
        buffers = {}
        for linear_name in ("linear_fc1", "linear_fc2"):
            linear = Namespace()
            setattr(grouped_mlp, linear_name, linear)
            for expert_idx in range(num_local_experts):
                tensor = MXFP8Tensor.from_bf16(
                    torch.randn(rows, rows, dtype=torch.bfloat16, device="cuda"), backend="triton"
                )
                setattr(linear, f"weight{expert_idx}", tensor)
                buffers[f"{linear_name}.weight{expert_idx}"] = tensor

        InferenceGroupedMLP._build_concatenated_mxfp8_weights(grouped_mlp)
        grouped_mlp._concatenated_weights_built = True
        data_ptrs = (
            grouped_mlp._fc1_weight.data.data_ptr(),
            grouped_mlp._fc2_weight.data.data_ptr(),
        )
        scale_ptrs = (
            grouped_mlp._fc1_weight.scale.data_ptr(),
            grouped_mlp._fc2_weight.scale.data_ptr(),
        )
        if backend == "trtllm":
            hidden = torch.randn(512, rows, dtype=torch.bfloat16, device="cuda")
            routing_map = torch.tensor([0, 1], device="cuda").expand(512, -1)
            probs = torch.full((512, 2), 0.5, dtype=torch.float32, device="cuda")
            before = flashinfer_routed_mxfp8_moe(
                hidden,
                routing_map,
                probs,
                grouped_mlp._fc1_weight,
                grouped_mlp._fc2_weight,
                num_experts=num_experts,
                local_expert_offset=0,
                activation_type=6,
            )
        else:
            for linear_name, buf_name in InferenceGroupedMLP._EXPERT_WEIGHT_GROUPS:
                stack = getattr(grouped_mlp, buf_name)
                for i in range(num_local_experts):
                    canonical = buffers[f"{linear_name}.weight{i}"]
                    assert getattr(getattr(grouped_mlp, linear_name), f"weight{i}") is canonical
                    assert canonical.data.data_ptr() == stack.data[i].data_ptr()
                    assert canonical.scale.data_ptr() == stack.scale[i].data_ptr()

        transform = MXFP8ReshardTransform(
            convertible_params=set(buffers), persistent_buffers=buffers, backend="triton"
        )

        class LoopbackCopyService(CopyService):
            requires_process_group_barrier = False

            def __init__(self) -> None:
                self.sends, self.recvs = {}, []

            def submit_send(self, src_tensor, dest_rank, task_id=None):
                self.sends[task_id] = src_tensor.clone()

            def submit_recv(self, dest_tensor, src_rank, task_id=None):
                self.recvs.append((dest_tensor, task_id))

            def run(self):
                for destination, task_id in self.recvs:
                    destination.copy_(self.sends[task_id])

        source = torch.nn.Module()
        source.linear_fc1 = torch.nn.Module()
        source.linear_fc2 = torch.nn.Module()
        ops = []
        for task_id, (name, buffer) in enumerate(buffers.items()):
            linear_name, weight_name = name.split(".")
            value = torch.randn(*buffer.shape, dtype=torch.bfloat16, device="cuda")
            getattr(source, linear_name).register_parameter(weight_name, torch.nn.Parameter(value))
            full_slice = (slice(None), slice(None))
            ops.append((name, task_id, full_slice))
        plan = ReshardPlan(
            send_ops=[TransferOp(name, 0, True, slc, slc, task_id) for name, task_id, slc in ops],
            recv_ops=[TransferOp(name, 0, False, slc, slc, task_id) for name, task_id, slc in ops],
        )
        execute_reshard_plan(
            plan, source, torch.nn.Module(), LoopbackCopyService(), transform=transform
        )
        new_values = dict(source.named_parameters())
        if backend == "cutlass":
            for name, buffer in buffers.items():
                reference = MXFP8Tensor.from_bf16(new_values[name], backend="triton")
                assert torch.equal(buffer.data, reference.data)
                assert torch.equal(buffer.scale, reference.scale)
                linear_name, expert_name = name.split(".")
                stack = getattr(
                    grouped_mlp, "_fc1_weight" if linear_name == "linear_fc1" else "_fc2_weight"
                )
                expert_idx = int(expert_name.removeprefix("weight"))
                assert torch.equal(stack.data[expert_idx], reference.data)
                assert torch.equal(
                    stack.scale[expert_idx].view(torch.uint8).reshape(-1),
                    reference.scale.view(torch.uint8),
                )

        # Refits must be visible immediately, without restacking or refresh copies: CUTLASS
        # shares the canonical storage and routed weights are written through.
        with monkeypatch.context() as patch:

            def forbidden_stack(*args, **kwargs):
                pytest.fail("refit must not restack FlashInfer weights")

            patch.setattr(grouped_mlp, "_stack_mxfp8_linear_weight", forbidden_stack)
            assert InferenceGroupedMLP.refresh_flashinfer_mxfp8_weights(grouped_mlp) is (
                backend == "trtllm"
            )

        references = {}
        for linear_name, flashinfer_weight in (
            ("linear_fc1", grouped_mlp._fc1_weight),
            ("linear_fc2", grouped_mlp._fc2_weight),
        ):
            if backend == "trtllm":
                # Canonical storage is released; only the routed copy holds the weights.
                assert buffers[f"{linear_name}.weight0"].data.untyped_storage().nbytes() == 1
            canonical = [
                MXFP8Tensor.from_bf16(new_values[f"{linear_name}.weight{i}"], backend="triton")
                for i in range(num_local_experts)
            ]
            expected = prepare_weights(
                MXFP8Tensor(
                    data=torch.stack([w.data for w in canonical]),
                    scale=torch.stack([w.scale for w in canonical]),
                    backend="triton",
                )
            )
            references[linear_name] = expected
            assert torch.equal(flashinfer_weight.data, expected.data)
            assert torch.equal(flashinfer_weight.scale, expected.scale)

        if backend == "trtllm":
            actual = flashinfer_routed_mxfp8_moe(
                hidden,
                routing_map,
                probs,
                grouped_mlp._fc1_weight,
                grouped_mlp._fc2_weight,
                num_experts=num_experts,
                local_expert_offset=0,
                activation_type=6,
            )
            expected = flashinfer_routed_mxfp8_moe(
                hidden,
                routing_map,
                probs,
                references["linear_fc1"],
                references["linear_fc2"],
                num_experts=num_experts,
                local_expert_offset=0,
                activation_type=6,
            )
            assert not torch.equal(actual, before)
            assert torch.equal(actual, expected)

        assert data_ptrs == (
            grouped_mlp._fc1_weight.data.data_ptr(),
            grouped_mlp._fc2_weight.data.data_ptr(),
        )
        assert scale_ptrs == (
            grouped_mlp._fc1_weight.scale.data_ptr(),
            grouped_mlp._fc2_weight.scale.data_ptr(),
        )


# ===========================================================================
# quantize_params_to_mxfp8
# ===========================================================================


def _pre_quantize_linear(model: torch.nn.Module) -> None:
    """Replace every Linear's BF16 weight with an ``nn.Parameter`` wrapping a
    Transformer-Engine MXFP8 tensor.  ``quantize_params_to_mxfp8`` accepts
    inputs whose ``.data`` is a TEMXFP8Tensor; it does not accept plain BF16
    ``nn.Parameter`` (production callers wrap weights via TE's ``fp8_param``
    machinery before calling this function).
    """
    import transformer_engine.pytorch as te
    from transformer_engine.pytorch.tensor.mxfp8_tensor import MXFP8Quantizer

    quantizer = MXFP8Quantizer(fp8_dtype=te.DType.kFloat8E4M3, rowwise=True, columnwise=False)
    for submodule in model.modules():
        if isinstance(submodule, torch.nn.Linear):
            te_mxfp8 = quantizer(submodule.weight.data)
            submodule.weight = torch.nn.Parameter(te_mxfp8, requires_grad=False)


@pytest.mark.skipif(not _HAVE_FLASHINFER, reason="tests require FlashInfer")
class TestQuantizeParamsToMXFP8:
    """Tests for persistent buffer quantization (quantization/utils.py).

    The persistent buffer address stability is critical for CUDA graph
    compatibility — if addresses change, captured graphs segfault.
    """

    def test_basic_quantization_replaces_param(self):
        from megatron.core.inference.quantization.mxfp8_tensor import MXFP8Tensor
        from megatron.core.inference.quantization.utils import quantize_params_to_mxfp8

        model = torch.nn.Linear(128, 64, bias=False).to(dtype=torch.bfloat16, device="cuda")
        _pre_quantize_linear(model)
        buffers = quantize_params_to_mxfp8(model)

        assert "weight" in buffers
        assert isinstance(buffers["weight"], MXFP8Tensor)
        assert buffers["weight"].data.shape == (64, 128)
        assert "weight" not in model._parameters

    def test_persistent_buffer_reuse_preserves_addresses(self):
        """Second call must copy into existing buffers (CUDA graph address stability)."""
        from megatron.core.inference.quantization.utils import quantize_params_to_mxfp8

        model = torch.nn.Linear(128, 64, bias=False).to(dtype=torch.bfloat16, device="cuda")
        _pre_quantize_linear(model)
        buffers = quantize_params_to_mxfp8(model)
        data_ptr = buffers["weight"].data.data_ptr()
        scale_ptr = buffers["weight"].scale.data_ptr()

        model2 = torch.nn.Linear(128, 64, bias=False).to(dtype=torch.bfloat16, device="cuda")
        _pre_quantize_linear(model2)
        quantize_params_to_mxfp8(model2, persistent_buffers=buffers)

        assert buffers["weight"].data.data_ptr() == data_ptr
        assert buffers["weight"].scale.data_ptr() == scale_ptr

    def test_persistent_buffer_reuse_rejects_backend_change(self):
        """A refresh cannot reinterpret persistent scale bytes under a new backend."""
        from megatron.core.inference.quantization.utils import quantize_params_to_mxfp8

        model = torch.nn.Linear(128, 64, bias=False).to(dtype=torch.bfloat16, device="cuda")
        _pre_quantize_linear(model)
        buffers = quantize_params_to_mxfp8(model, backend="flashinfer")

        model2 = torch.nn.Linear(128, 64, bias=False).to(dtype=torch.bfloat16, device="cuda")
        _pre_quantize_linear(model2)
        with pytest.raises(ValueError, match="expected 'triton'"):
            quantize_params_to_mxfp8(model2, persistent_buffers=buffers, backend="triton")

    def test_nested_module_fqn(self):
        """Recursive quantization should produce correct fully-qualified names."""
        from megatron.core.inference.quantization.mxfp8_tensor import MXFP8Tensor
        from megatron.core.inference.quantization.utils import quantize_params_to_mxfp8

        model = torch.nn.Sequential(
            torch.nn.Linear(128, 64, bias=False), torch.nn.Linear(64, 32, bias=False)
        ).to(dtype=torch.bfloat16, device="cuda")
        _pre_quantize_linear(model)
        buffers = quantize_params_to_mxfp8(model)

        assert "0.weight" in buffers and "1.weight" in buffers
        assert isinstance(buffers["0.weight"], MXFP8Tensor)

    def test_mixed_precision_conversion_preserves_bf16_parameter(self):
        from megatron.core.inference.quantization.mxfp8_tensor import MXFP8Tensor
        from megatron.core.inference.quantization.utils import quantize_params_to_mxfp8

        model = torch.nn.Module()
        model.attention = torch.nn.Linear(128, 64, bias=False)
        model.mlp = torch.nn.Module()
        model.mlp.experts = torch.nn.Module()
        model.mlp.experts.num_local_experts = 1
        model.mlp.experts.linear_fc1 = torch.nn.Linear(128, 64, bias=False)
        model.mlp.experts.linear_fc2 = torch.nn.Linear(64, 128, bias=False)
        model.to(dtype=torch.bfloat16, device="cuda")
        _pre_quantize_linear(model.mlp.experts)
        original_attention = model.attention.weight
        attention_value = original_attention.detach().clone()

        buffers = quantize_params_to_mxfp8(model, backend="triton")

        assert model.attention.weight is original_attention
        assert torch.equal(model.attention.weight, attention_value)
        assert model.attention.weight.dtype == torch.bfloat16
        assert "attention.weight" not in buffers
        assert isinstance(model.mlp.experts.linear_fc1.weight, MXFP8Tensor)
        assert isinstance(model.mlp.experts.linear_fc2.weight, MXFP8Tensor)
        assert "mlp.experts.linear_fc1.weight" in buffers
        assert "mlp.experts.linear_fc2.weight" in buffers


# ===========================================================================
# End-to-end MXFP8 refit integration (single-GPU)
# ===========================================================================


@pytest.mark.skipif(not _HAVE_FLASHINFER, reason="tests require FlashInfer")
class TestMXFP8RefitIntegration:
    """Integration tests simulating the full send→recv→finalize refit flow."""

    def test_full_transform_roundtrip_bf16_wire(self):
        """Simulate sender sending BF16, receiver converting to MXFP8."""
        from megatron.core.inference.quantization.mxfp8_tensor import MXFP8Tensor
        from megatron.core.resharding.transforms import MXFP8ReshardTransform

        M, K = 64, 128
        src_weight = torch.randn(M, K, dtype=torch.bfloat16, device="cuda")
        src_param = torch.nn.Parameter(src_weight.clone())

        dst_buf = MXFP8Tensor.from_bf16(torch.randn(M, K, dtype=torch.bfloat16, device="cuda"))
        t = MXFP8ReshardTransform(
            convertible_params={"decoder.weight"},
            persistent_buffers={"decoder.weight": dst_buf},
            convert_on_send=False,
        )

        # Simulate: prepare_send → wire → prepare_recv → finalize_recv
        sent = t.prepare_send("decoder.weight", (slice(None), slice(None)), src_param)
        recv_bufs = t.prepare_recv("decoder.weight", (slice(None), slice(None)))
        recv_bufs[0].copy_(sent[0])
        t.finalize_recv("decoder.weight", (slice(None), slice(None)), recv_bufs)

        expected = MXFP8Tensor.from_bf16(src_weight)
        assert torch.equal(dst_buf.data, expected.data)
        assert torch.equal(dst_buf.scale, expected.scale)

    def test_multi_slice_assembly(self):
        """Multiple row slices should correctly assemble the full quantized weight."""
        from megatron.core.inference.quantization.mxfp8_tensor import MXFP8Tensor
        from megatron.core.resharding.transforms import MXFP8ReshardTransform

        M, K = 128, 256
        full_weight = torch.randn(M, K, dtype=torch.bfloat16, device="cuda")
        dst_buf = MXFP8Tensor.from_bf16(torch.zeros(M, K, dtype=torch.bfloat16, device="cuda"))

        t = MXFP8ReshardTransform(
            convertible_params={"decoder.weight"},
            persistent_buffers={"decoder.weight": dst_buf},
            convert_on_send=False,
        )

        # Send in 4 row-slices (simulates TP=4 refit)
        chunk = M // 4
        for i in range(4):
            row_slice = (slice(i * chunk, (i + 1) * chunk), slice(None))
            src_param = torch.nn.Parameter(full_weight.clone())
            sent = t.prepare_send("decoder.weight", row_slice, src_param)
            recv = t.prepare_recv("decoder.weight", row_slice)
            recv[0].copy_(sent[0])
            t.finalize_recv("decoder.weight", row_slice, recv)

        expected = MXFP8Tensor.from_bf16(full_weight)
        assert torch.equal(dst_buf.data, expected.data)
        assert torch.equal(dst_buf.scale, expected.scale)

    def test_multi_batch_plan_quantizes_complete_parameters(self):
        """Each batch assembles every slice before quantizing its MXFP8 parameter."""
        from megatron.core.inference.quantization.mxfp8_tensor import MXFP8Tensor
        from megatron.core.resharding.transforms import MXFP8ReshardTransform

        class LoopbackCopyService(CopyService):
            requires_process_group_barrier = False
            supports_multiple_runs_per_plan = True

            def __init__(self):
                self.sends = []
                self.recvs = []
                self.runs = []

            def submit_send(self, src_tensor, dest_rank, task_id=None):
                self.sends.append((src_tensor.clone(), task_id))

            def submit_recv(self, dest_tensor, src_rank, task_id=None):
                self.recvs.append((dest_tensor, task_id))

            def run(self):
                sends_by_id = {task_id: tensor for tensor, task_id in self.sends}
                self.runs.append([task_id for _, task_id in self.sends])
                for dest_tensor, task_id in self.recvs:
                    dest_tensor.copy_(sends_by_id[task_id])
                self.sends.clear()
                self.recvs.clear()

        shape = (128, 256)
        source_weights = {
            "decoder.first": torch.randn(*shape, dtype=torch.bfloat16, device="cuda"),
            "decoder.second": torch.randn(*shape, dtype=torch.bfloat16, device="cuda"),
        }
        src_module = torch.nn.Module()
        src_module.add_module("decoder", torch.nn.Module())
        for name, weight in source_weights.items():
            src_module.decoder.register_parameter(
                name.removeprefix("decoder."), torch.nn.Parameter(weight.clone())
            )

        persistent_buffers = {
            name: MXFP8Tensor.from_bf16(torch.zeros_like(weight))
            for name, weight in source_weights.items()
        }
        transform = MXFP8ReshardTransform(
            convertible_params=set(source_weights),
            persistent_buffers=persistent_buffers,
            convert_on_send=False,
        )

        send_ops = []
        recv_ops = []
        task_id = 0
        for batch_id, param_name in enumerate(source_weights):
            for row_slice in (
                (slice(0, shape[0] // 2), slice(None)),
                (slice(shape[0] // 2, shape[0]), slice(None)),
            ):
                send_ops.append(
                    TransferOp(
                        param_name,
                        peer_rank=0,
                        is_send=True,
                        my_slice=row_slice,
                        peer_slice=row_slice,
                        task_id=task_id,
                        batch_id=batch_id,
                    )
                )
                recv_ops.append(
                    TransferOp(
                        param_name,
                        peer_rank=0,
                        is_send=False,
                        my_slice=row_slice,
                        peer_slice=row_slice,
                        task_id=task_id,
                        batch_id=batch_id,
                    )
                )
                task_id += 1

        service = LoopbackCopyService()
        execute_reshard_plan(
            ReshardPlan(send_ops, recv_ops, num_batches=2),
            src_module,
            torch.nn.Module(),
            service,
            transform=transform,
        )

        assert service.runs == [[0, 1], [2, 3]]
        assert not transform._pending_1d
        for name, source_weight in source_weights.items():
            actual = persistent_buffers[name]
            expected = MXFP8Tensor.from_bf16(source_weight)
            assert torch.equal(actual.data, expected.data)
            assert torch.equal(actual.scale, expected.scale)


@pytest.mark.internal
class TestTEGroupedParameterRefit:
    """Refit grouped BF16 and MXFP8 experts independent of TE's parameter format."""

    @pytest.mark.parametrize("quantized", [False, True], ids=["bf16", "mxfp8"])
    @pytest.mark.parametrize(
        "source_single_grouped,destination_single_grouped",
        [(False, False), (False, True), (True, False), (True, True)],
    )
    def test_refit_preserves_destination_storage(
        self, monkeypatch, quantized, source_single_grouped, destination_single_grouped
    ):
        import inspect

        import transformer_engine.pytorch as te
        from transformer_engine.common.recipe import MXFP8BlockScaling

        from megatron.core.resharding.utils import named_refit_tensors

        if "single_grouped_weight" not in inspect.signature(te.GroupedLinear).parameters:
            pytest.skip("Transformer Engine lacks single grouped parameters")

        class LoopbackCopyService(CopyService):
            requires_process_group_barrier = False
            supports_multiple_runs_per_plan = True

            def __init__(self):
                self.sends = {}
                self.recvs = []

            def submit_send(self, src_tensor, dest_rank, task_id=None):
                del dest_rank
                self.sends[task_id] = src_tensor.clone()

            def submit_recv(self, dest_tensor, src_rank, task_id=None):
                del src_rank
                self.recvs.append((dest_tensor, task_id))

            def run(self):
                for dest_tensor, task_id in self.recvs:
                    dest_tensor.copy_(self.sends[task_id])
                self.sends.clear()
                self.recvs.clear()

        def make_grouped_linear(single_grouped_weight, seed):
            torch.manual_seed(seed)
            with te.fp8_model_init(enabled=quantized, recipe=MXFP8BlockScaling()):
                return te.GroupedLinear(
                    2,
                    128,
                    64,
                    bias=False,
                    params_dtype=torch.bfloat16,
                    device="cuda",
                    single_grouped_weight=single_grouped_weight,
                )

        if te_reads_legacy_grouped_env():
            monkeypatch.setenv("NVTE_GROUPED_LINEAR_SINGLE_PARAM", "1")
        source = make_grouped_linear(source_single_grouped, seed=123)
        destination = make_grouped_linear(destination_single_grouped, seed=456)
        torch.cuda.synchronize()

        if destination_single_grouped:
            destination.weight.allreduce = False
            destination.weight.tensor_model_parallel = True
            destination.weight.partition_dim = 1

        source_tensors = dict(named_refit_tensors(source))
        destination_tensors = dict(named_refit_tensors(destination))
        assert source_tensors.keys() == destination_tensors.keys() == {"weight0", "weight1"}
        if destination_single_grouped:
            for tensor in destination_tensors.values():
                assert tensor.allreduce is False
                assert tensor.tensor_model_parallel is True
                assert tensor.partition_dim == 1

        if quantized:
            expected = {
                name: tensor.dequantize().clone() for name, tensor in source_tensors.items()
            }
            pointers_before = {
                name: (tensor._rowwise_data.data_ptr(), tensor._rowwise_scale_inv.data_ptr())
                for name, tensor in destination_tensors.items()
            }
        else:
            expected = {name: tensor.clone() for name, tensor in source_tensors.items()}
            pointers_before = {
                name: tensor.data_ptr() for name, tensor in destination_tensors.items()
            }

        full_slice = (slice(None), slice(None))
        send_ops = [
            TransferOp(name, 0, True, full_slice, full_slice, task_id=task_id)
            for task_id, name in enumerate(source_tensors)
        ]
        recv_ops = [
            TransferOp(name, 0, False, full_slice, full_slice, task_id=task_id)
            for task_id, name in enumerate(source_tensors)
        ]
        execute_reshard_plan(
            ReshardPlan(send_ops=send_ops, recv_ops=recv_ops),
            source,
            destination,
            LoopbackCopyService(),
        )

        actual = dict(named_refit_tensors(destination))
        if quantized:
            pointers_after = {
                name: (tensor._rowwise_data.data_ptr(), tensor._rowwise_scale_inv.data_ptr())
                for name, tensor in actual.items()
            }
            assert pointers_after == pointers_before
            for name, tensor in actual.items():
                torch.testing.assert_close(tensor.dequantize(), expected[name], atol=0, rtol=0)
        else:
            assert {name: tensor.data_ptr() for name, tensor in actual.items()} == pointers_before
            for name, tensor in actual.items():
                assert torch.equal(tensor, expected[name])


# ===========================================================================
# Refit transform scope on a real MXFP8 inference model
# ===========================================================================


def _te_mxfp8_storage_names(module: torch.nn.Module) -> set[str]:
    """Names of the refit tensors stored as Transformer Engine MXFP8."""
    from transformer_engine.pytorch.tensor.mxfp8_tensor import MXFP8Tensor as TEMXFP8Tensor

    from megatron.core.resharding.utils import named_refit_tensors

    return {
        name
        for name, tensor in named_refit_tensors(module)
        if isinstance(tensor, TEMXFP8Tensor) or isinstance(tensor.data, TEMXFP8Tensor)
    }


@pytest.mark.launch_on_gb200
class TestMXFP8RefitTransformScope:
    """Refit converts every MXFP8 weight the plan names, wherever it sits in the model."""

    @pytest.mark.parametrize("wrapped", [False, True], ids=["root_model", "wrapped_model"])
    def test_refit_converts_all_mxfp8_weights(self, wrapped):
        """The MTP block's MXFP8 weights are refit like the decoder's, and a model whose
        language model is not the root ``decoder`` owner gets the plan's parameter names."""
        from megatron.core.fp8_utils import get_fp8_context
        from megatron.core.models.hybrid.hybrid_layer_specs import hybrid_inference_stack_spec
        from megatron.core.models.hybrid.hybrid_model import HybridModel
        from megatron.core.resharding import refit
        from megatron.core.resharding.utils import named_refit_tensors
        from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
        from megatron.core.transformer.module import MegatronModule
        from megatron.core.transformer.transformer_config import TransformerConfig
        from tests.unit_tests.test_utilities import Utils

        class LanguageModelWrapper(MegatronModule):
            """Holds the language model below the root, as a multimodal model does."""

            def __init__(self, language_model):
                super().__init__(config=language_model.config)
                self.language_model = language_model
                self.pg_collection = language_model.pg_collection

        def build(seed, mxfp8):
            config = TransformerConfig(
                num_layers=2,
                hidden_size=256,
                ffn_hidden_size=512,
                num_attention_heads=4,
                num_query_groups=2,
                kv_channels=64,
                params_dtype=torch.bfloat16,
                pipeline_dtype=torch.bfloat16,
                bf16=True,
                normalization="RMSNorm",
                add_bias_linear=False,
                attention_dropout=0.0,
                hidden_dropout=0.0,
                is_hybrid_model=True,
                use_cpu_initialization=True,
                inference_rng_tracker=True,
                transformer_impl="inference_optimized",
                mtp_num_layers=1,
                mtp_use_repeated_layer=True,
                **(dict(fp8="e4m3", fp8_recipe="mxfp8", fp8_param=True) if mxfp8 else {}),
            )
            model_parallel_cuda_manual_seed(seed, inference_rng_tracker=True, force_reset_rng=True)
            torch.manual_seed(seed)
            with get_fp8_context(config, is_init=True):
                model = HybridModel(
                    config=config,
                    hybrid_stack_spec=hybrid_inference_stack_spec,
                    vocab_size=512,
                    max_sequence_length=128,
                    hybrid_layer_pattern="*-/*-",
                    position_embedding_type="none",
                ).cuda()
            model.eval()
            return LanguageModelWrapper(model) if wrapped else model

        Utils.initialize_model_parallel(1, 1)
        try:
            source = build(seed=11, mxfp8=False)
            target = build(seed=22, mxfp8=True)

            expected = _te_mxfp8_storage_names(target)
            prefix = "language_model." if wrapped else ""
            # The MTP block has MXFP8 storage, as do the decoder's GEMMs.
            assert any(name.startswith(f"{prefix}mtp.") for name in expected), expected
            assert any(name.startswith(f"{prefix}decoder.") for name in expected), expected

            refit.clear_all_caches()
            refit.prepare_swap_model_weights([source], [target])
            (plan,) = refit._plan_cache.values()
            transform = plan.transform
            assert transform.convertible_params == expected
            assert expected <= {op.param_name for op in plan.recv_ops}

            # Each persistent buffer is the target's live weight, so CUDA graphs that
            # captured it see every refit.
            pointers = {}
            for name in expected:
                module_name, _, attribute = name.rpartition(".")
                buffer = transform.persistent_buffers[name]
                assert getattr(target.get_submodule(module_name), attribute) is buffer
                pointers[name] = (buffer.data.data_ptr(), buffer.scale.data_ptr())

            refit.swap_model_weights([source], [target], refit_method="nccl")
            torch.cuda.synchronize()

            source_tensors = dict(named_refit_tensors(source))
            for name in expected:
                buffer = transform.persistent_buffers[name]
                reference = MXFP8Tensor.from_bf16(
                    source_tensors[name].detach().to(torch.bfloat16), backend=buffer.backend
                )
                assert torch.equal(buffer.data, reference.data), name
                assert torch.equal(
                    buffer.scale.view(torch.uint8), reference.scale.view(torch.uint8)
                ), name
                assert (buffer.data.data_ptr(), buffer.scale.data_ptr()) == pointers[name]
            target_tensors = dict(named_refit_tensors(target))
            assert target_tensors.keys() == source_tensors.keys() - expected
            for name, tensor in target_tensors.items():
                assert torch.equal(tensor, source_tensors[name]), name
        finally:
            refit.clear_all_caches()
            Utils.destroy_model_parallel()
