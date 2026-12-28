# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

from types import SimpleNamespace

import pytest
import torch

from megatron.core.distributed.distributed_data_parallel import DistributedDataParallel
from megatron.core.distributed.distributed_data_parallel_config import DistributedDataParallelConfig
from megatron.core.distributed.param_and_grad_buffer import (
    _ParamAndGradBucket,
    _ParamAndGradBucketGroup,
)
from megatron.core.fp8_utils import copy_tensor_to_quantized_param, copy_tensors_to_quantized_params
from megatron.core.quantization.fake_quant import (
    MOE_EXPERT_FAKE_QUANT_ATTR,
    MOE_EXPERT_FAKE_QUANT_MXFP4,
    MXFP4_AMAX_FLOOR,
    MXFP4_BLOCK_SIZE,
    MXFP4_MAX,
    _fake_quant_mxfp4_torch,
    convert_main_param_to_model_param,
    fake_quant_mxfp4,
    is_moe_expert_fake_quant_param,
    maybe_fake_quantize_expert_weight,
    tag_moe_expert_fake_quant_params,
)
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.training.arguments import parse_args, validate_args
from megatron.training.utils import initialize_moe_expert_fake_quant_weights

try:
    import transformer_engine_torch as tex
    from transformer_engine.pytorch.tensor.mxfp8_tensor import MXFP8Quantizer

    HAVE_TE_MXFP8 = True
except ImportError:
    HAVE_TE_MXFP8 = False


def _mxfp4_reference(x: torch.Tensor) -> torch.Tensor:
    """Reference OCP MXFP4 (E2M1 + E8M0 block-32, ties-to-even) in pure fp64 PyTorch."""
    levels = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float64, device=x.device
    )
    blocks = x.reshape(-1, MXFP4_BLOCK_SIZE).to(torch.float64)
    amax = blocks.abs().amax(dim=-1, keepdim=True).clamp_min(MXFP4_AMAX_FLOOR)
    scale = torch.pow(2.0, torch.ceil(torch.log2(amax / MXFP4_MAX)))
    scaled = (blocks / scale).clamp(-MXFP4_MAX, MXFP4_MAX)
    mag = scaled.abs()

    # Exact ties-to-even lookup against the 8 non-negative E2M1 levels.
    diffs = (mag.unsqueeze(-1) - levels).abs()
    min_diff = diffs.min(dim=-1, keepdim=True).values
    is_tie = diffs == min_diff
    even_indices = torch.tensor([0, 2, 4, 6], device=x.device)
    even_mask = torch.zeros_like(is_tie)
    even_mask[..., even_indices] = True
    chosen = torch.where((is_tie & even_mask).any(dim=-1, keepdim=True), is_tie & even_mask, is_tie)
    idx = chosen.to(torch.int64).argmax(dim=-1)
    q = levels[idx] * torch.sign(scaled)
    return (q * scale).reshape(x.shape).to(x.dtype)


class TestMXFP4FakeQuantKernel:
    """Tests for OCP MXFP4 fake-quant kernel semantics (CPU fallback & CUDA Triton)."""

    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
    def test_matches_reference_cpu(self, dtype):
        torch.manual_seed(42)
        x = torch.randn(16, 128, dtype=dtype) * 0.5
        out = fake_quant_mxfp4(x)
        ref = _mxfp4_reference(x)
        assert torch.equal(out, ref)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton kernel")
    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
    def test_triton_matches_torch_and_reference_cuda(self, dtype):
        torch.manual_seed(123)
        x = torch.randn(130, 256, dtype=dtype, device="cuda") * 0.7
        triton_out = fake_quant_mxfp4(x)
        torch_out = _fake_quant_mxfp4_torch(x.contiguous(), torch.empty_like(x))
        ref_out = _mxfp4_reference(x)
        assert torch.equal(triton_out, torch_out)
        assert torch.equal(triton_out, ref_out)

    @pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
    def test_ties_to_even_and_grid_boundaries(self, device):
        # Set scale = 1.0 by putting 6.0 in element 0, then test exact E2M1 midpoints:
        # 0.25 -> 0.0 (even), 0.75 -> 1.0 (even), 1.25 -> 1.0 (even), 1.75 -> 2.0 (even),
        # 2.5 -> 2.0 (even), 3.5 -> 4.0 (even), 5.0 -> 4.0 (even).
        row = torch.zeros(MXFP4_BLOCK_SIZE, dtype=torch.float32, device=device)
        row[0] = 6.0
        midpoints = [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0]
        expected = [0.0, 1.0, 1.0, 2.0, 2.0, 4.0, 4.0]
        for i, v in enumerate(midpoints, start=1):
            row[i] = v
            row[i + len(midpoints)] = -v

        out = fake_quant_mxfp4(row.unsqueeze(0)).squeeze(0)
        assert out[0].item() == 6.0
        for i, exp in enumerate(expected, start=1):
            assert out[i].item() == exp
            assert out[i + len(midpoints)].item() == -exp

    @pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
    def test_exact_power_of_two_scale_and_zero_block(self, device):
        x = torch.zeros(3, MXFP4_BLOCK_SIZE, dtype=torch.float32, device=device)
        x[1, 0] = 12.0  # amax / 6 == 2.0 exactly -> scale == 2.0
        x[1, 1] = 3.0  # 3.0 / 2.0 == 1.5 -> exact E2M1 level
        x[2, 0] = 1e-40  # subnormal below MXFP4_AMAX_FLOOR -> floored to 2**-126, no NaN
        out = fake_quant_mxfp4(x)
        assert torch.all(out[0] == 0.0)
        assert out[1, 0].item() == 12.0
        assert out[1, 1].item() == 3.0
        assert torch.isfinite(out[2]).all()

    @pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
    def test_idempotence_and_inplace_matches_out_of_place(self, device):
        torch.manual_seed(7)
        x = torch.randn(64, 128, dtype=torch.bfloat16, device=device)
        out1 = fake_quant_mxfp4(x)
        out2 = fake_quant_mxfp4(out1)
        assert torch.equal(out1, out2)

        inplace = x.clone()
        ret = fake_quant_mxfp4(inplace, out=inplace)
        assert ret.data_ptr() == inplace.data_ptr()
        assert torch.equal(inplace, out1)

    def test_3d_tensor_and_empty_tensor(self):
        torch.manual_seed(0)
        x = torch.randn(4, 8, 64, dtype=torch.bfloat16)
        assert torch.equal(fake_quant_mxfp4(x), _mxfp4_reference(x))

        empty = torch.empty(0, 64, dtype=torch.bfloat16)
        out = fake_quant_mxfp4(empty)
        assert out.shape == (0, 64)

    def test_shape_and_output_validation(self):
        with pytest.raises(ValueError, match="divisible by 32"):
            fake_quant_mxfp4(torch.randn(4, 30, dtype=torch.bfloat16))
        with pytest.raises(ValueError, match="divisible by 32"):
            fake_quant_mxfp4(torch.tensor(1.0))

        x = torch.randn(4, 64, dtype=torch.bfloat16)
        with pytest.raises(ValueError, match="contiguous"):
            fake_quant_mxfp4(x, out=torch.empty(64, 4, dtype=torch.bfloat16).t())
        with pytest.raises(ValueError, match="does not match"):
            fake_quant_mxfp4(x, out=torch.empty(2, 64, dtype=torch.bfloat16))

    @pytest.mark.skipif(
        not (torch.cuda.is_available() and HAVE_TE_MXFP8),
        reason="CUDA and Transformer Engine MXFP8Quantizer required",
    )
    def test_mxfp4_is_bit_exact_subset_of_rowwise_mxfp8(self):
        """Every OCP MXFP4 value survives rowwise (1x32) MXFP8 quantization bit-exactly.

        Columnwise (32x1, used for dgrad) scaling groups across rows, so small values in
        a column dominated by a larger value in another row can still lose precision.
        """
        torch.manual_seed(2026)
        w = torch.randn(64, 128, dtype=torch.bfloat16, device="cuda") * 0.5
        w_mxfp4 = fake_quant_mxfp4(w)
        quantizer = MXFP8Quantizer(fp8_dtype=tex.DType.kFloat8E4M3, rowwise=True, columnwise=True)
        w_mxfp8 = quantizer.quantize(w_mxfp4)
        w_deq = w_mxfp8.dequantize(dtype=torch.bfloat16)
        assert torch.equal(w_deq, w_mxfp4)

        # Counterexample showing rowwise exactness vs. columnwise cross-row scaling:
        # row 1 has scale 2^-16 so W[1, 0] = 2^-17 survives rowwise MXFP8, whereas
        # col 0 is dominated by W[0, 0] = 6.0 (scale 1.0) and rounds W[1, 0] to 0.
        w_ce = torch.zeros(32, 32, dtype=torch.bfloat16, device="cuda")
        w_ce[0, 0] = 6.0
        w_ce[1, 0] = 2.0**-17
        w_ce[1, 1] = 6.0 * (2.0**-16)
        assert torch.equal(fake_quant_mxfp4(w_ce), w_ce)

        q_row = MXFP8Quantizer(fp8_dtype=tex.DType.kFloat8E4M3, rowwise=True, columnwise=False)
        assert torch.equal(q_row.quantize(w_ce).dequantize(dtype=torch.bfloat16), w_ce)

        q_col = MXFP8Quantizer(fp8_dtype=tex.DType.kFloat8E4M3, rowwise=False, columnwise=True)
        w_col_deq = q_col.quantize(w_ce).dequantize(dtype=torch.bfloat16)
        assert w_col_deq[1, 0].item() == 0.0

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton kernel")
    def test_large_tensor_int64_indexing_no_oob(self):
        """Tensors exceeding 2**31 elements must use 64-bit offsets with no OOB writes.

        Single grouped MoE expert weights (--moe-single-grouped-weight) can exceed
        2**31 elements (e.g. [128, 4096, 7168]). Allocate a guard region immediately
        before a 2**31 + 2048 element BF16 view and verify both that the guard is
        untouched and that the tail past 2**31 is properly fake-quantized.
        """
        free_bytes, _ = torch.cuda.mem_get_info()
        # Need ~4.0 GiB for the backing BF16 buffer plus headroom.
        if free_bytes < 8 * (1024**3):
            pytest.skip(f"Need >= 8 GiB free VRAM for >2**31-element test, got {free_bytes}")

        guard_elems = 2048
        tail_elems = 2048
        view_elems = (1 << 31) + tail_elems
        sentinel = torch.tensor(1.25, dtype=torch.bfloat16, device="cuda")

        backing = torch.zeros(guard_elems + view_elems, dtype=torch.bfloat16, device="cuda")
        backing[:guard_elems].fill_(sentinel)
        view = backing[guard_elems:].view(-1, 32)

        # Populate the tail rows past index 2**31 with values that must round under MXFP4
        # (amax=6.0 -> scale=1.0, so 0.875 rounds to 1.0).
        tail_rows = view[-tail_elems // 32 :]
        tail_rows.fill_(0.875)
        tail_rows[:, 0] = 6.0
        expected_tail = fake_quant_mxfp4(tail_rows.clone())

        fake_quant_mxfp4(view, out=view)

        # Guard region before the view must remain completely untouched.
        assert torch.all(backing[:guard_elems] == sentinel)
        # Tail rows past 2**31 must be rounded onto the MXFP4 grid.
        assert torch.equal(view[-tail_elems // 32 :], expected_tail)
        assert view[-1, 1].item() == 1.0

        del view, backing
        torch.cuda.empty_cache()


class TestExpertParameterTagging:
    """Tests for backend-agnostic routed expert parameter tagging."""

    def test_tags_expert_weights_only(self):
        class _FakeGroupedExperts(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear_fc1 = torch.nn.Module()
                self.linear_fc1.weight0 = torch.nn.Parameter(
                    torch.randn(64, 128, dtype=torch.bfloat16)
                )
                self.linear_fc1.weight1 = torch.nn.Parameter(
                    torch.randn(64, 128, dtype=torch.bfloat16)
                )
                self.linear_fc1.bias0 = torch.nn.Parameter(torch.zeros(64, dtype=torch.bfloat16))
                self.linear_fc2 = torch.nn.Module()
                self.linear_fc2.weight0 = torch.nn.Parameter(
                    torch.randn(128, 64, dtype=torch.bfloat16)
                )
                self.linear_fc2.weight1 = torch.nn.Parameter(
                    torch.randn(128, 64, dtype=torch.bfloat16)
                )

        grouped = _FakeGroupedExperts()
        assert tag_moe_expert_fake_quant_params(grouped, MOE_EXPERT_FAKE_QUANT_MXFP4) == 4
        assert getattr(grouped.linear_fc1.weight0, MOE_EXPERT_FAKE_QUANT_ATTR, None) == "mxfp4"
        assert getattr(grouped.linear_fc1.weight1, MOE_EXPERT_FAKE_QUANT_ATTR, None) == "mxfp4"
        assert getattr(grouped.linear_fc2.weight0, MOE_EXPERT_FAKE_QUANT_ATTR, None) == "mxfp4"
        assert getattr(grouped.linear_fc2.weight1, MOE_EXPERT_FAKE_QUANT_ATTR, None) == "mxfp4"
        assert getattr(grouped.linear_fc1.bias0, MOE_EXPERT_FAKE_QUANT_ATTR, None) is None

        sequential = torch.nn.ModuleList(
            [torch.nn.Linear(64, 128, bias=True), torch.nn.Linear(128, 64, bias=True)]
        )
        assert tag_moe_expert_fake_quant_params(sequential, MOE_EXPERT_FAKE_QUANT_MXFP4) == 2
        assert getattr(sequential[0].weight, MOE_EXPERT_FAKE_QUANT_ATTR, None) == "mxfp4"
        assert getattr(sequential[0].bias, MOE_EXPERT_FAKE_QUANT_ATTR, None) is None
        assert getattr(sequential[1].weight, MOE_EXPERT_FAKE_QUANT_ATTR, None) == "mxfp4"
        assert getattr(sequential[1].bias, MOE_EXPERT_FAKE_QUANT_ATTR, None) is None

        single_grouped = torch.nn.Module()
        single_grouped.weight = torch.nn.Parameter(torch.randn(4, 64, 128, dtype=torch.bfloat16))
        single_grouped.bias = torch.nn.Parameter(torch.zeros(4, 64, dtype=torch.bfloat16))
        assert tag_moe_expert_fake_quant_params(single_grouped, MOE_EXPERT_FAKE_QUANT_MXFP4) == 1
        assert getattr(single_grouped.weight, MOE_EXPERT_FAKE_QUANT_ATTR, None) == "mxfp4"
        assert getattr(single_grouped.bias, MOE_EXPERT_FAKE_QUANT_ATTR, None) is None

    def test_tagging_validation_errors(self):
        bad_shape = torch.nn.Module()
        bad_shape.weight = torch.nn.Parameter(torch.randn(64, 48, dtype=torch.bfloat16))
        with pytest.raises(ValueError, match="divisible by 32"):
            tag_moe_expert_fake_quant_params(bad_shape, MOE_EXPERT_FAKE_QUANT_MXFP4)

        empty = torch.nn.Module()
        empty.bias = torch.nn.Parameter(torch.zeros(64, dtype=torch.bfloat16))
        with pytest.raises(RuntimeError, match="No routed expert weight parameters found"):
            tag_moe_expert_fake_quant_params(empty, MOE_EXPERT_FAKE_QUANT_MXFP4)

        with pytest.raises(ValueError, match="Unsupported moe_expert_fake_quant"):
            tag_moe_expert_fake_quant_params(empty, "nvfp4")


class TestParameterPublicationBoundary:
    """Tests for fake-quantization at every parameter publication boundary."""

    def test_source_out_of_place_preserves_master(self):
        torch.manual_seed(11)
        param = torch.nn.Parameter(torch.empty(16, 64, dtype=torch.bfloat16))
        setattr(param, MOE_EXPERT_FAKE_QUANT_ATTR, MOE_EXPERT_FAKE_QUANT_MXFP4)

        master = torch.randn(16, 64, dtype=torch.float32)
        master_orig = master.clone()
        rounded = maybe_fake_quantize_expert_weight(param, master, in_place=False)

        assert torch.equal(master, master_orig)
        assert rounded.shape == master.shape
        assert torch.equal(rounded, fake_quant_mxfp4(master_orig))

        # Flattened 1D source (e.g. from DDP bucket slice) is reshaped using param.shape.
        flat_master = master_orig.reshape(-1).clone()
        flat_rounded = maybe_fake_quantize_expert_weight(param, flat_master, in_place=False)
        assert flat_rounded.shape == flat_master.shape
        assert torch.equal(flat_master, master_orig.reshape(-1))
        assert torch.equal(flat_rounded.view_as(param), rounded)

    def test_source_inplace_and_untagged(self):
        torch.manual_seed(12)
        tagged = torch.nn.Parameter(torch.empty(8, 64, dtype=torch.bfloat16))
        setattr(tagged, MOE_EXPERT_FAKE_QUANT_ATTR, MOE_EXPERT_FAKE_QUANT_MXFP4)
        untagged = torch.nn.Parameter(torch.empty(8, 64, dtype=torch.bfloat16))

        buf = torch.randn(8 * 64, dtype=torch.bfloat16)
        expected = fake_quant_mxfp4(buf.view(8, 64)).reshape(-1)
        ret = maybe_fake_quantize_expert_weight(tagged, buf, in_place=True)
        assert ret.data_ptr() == buf.data_ptr()
        assert torch.equal(buf, expected)

        untouched = torch.randn(8, 64, dtype=torch.bfloat16)
        untouched_orig = untouched.clone()
        ret2 = maybe_fake_quantize_expert_weight(untagged, untouched, in_place=True)
        assert ret2 is untouched
        assert torch.equal(untouched, untouched_orig)

    def test_inplace_param_rounding_and_guards(self):
        torch.manual_seed(13)
        tagged = torch.nn.Parameter(torch.randn(16, 64, dtype=torch.bfloat16))
        setattr(tagged, MOE_EXPERT_FAKE_QUANT_ATTR, MOE_EXPERT_FAKE_QUANT_MXFP4)
        expected = fake_quant_mxfp4(tagged.detach().clone())

        maybe_fake_quantize_expert_weight(tagged)
        assert torch.equal(tagged.detach(), expected)

        untagged = torch.nn.Parameter(torch.randn(16, 64, dtype=torch.bfloat16))
        untagged_orig = untagged.detach().clone()
        maybe_fake_quantize_expert_weight(untagged)
        assert torch.equal(untagged.detach(), untagged_orig)

        fsdp_param = torch.nn.Parameter(torch.randn(16, 64, dtype=torch.bfloat16))
        setattr(fsdp_param, MOE_EXPERT_FAKE_QUANT_ATTR, MOE_EXPERT_FAKE_QUANT_MXFP4)
        setattr(fsdp_param, "__fsdp_param__", True)
        with pytest.raises(RuntimeError, match="FSDP"):
            maybe_fake_quantize_expert_weight(fsdp_param)
        with pytest.raises(RuntimeError, match="FSDP"):
            maybe_fake_quantize_expert_weight(fsdp_param, torch.randn(16, 64, dtype=torch.bfloat16))

    @pytest.mark.skipif(
        not (torch.cuda.is_available() and HAVE_TE_MXFP8),
        reason="CUDA and Transformer Engine MXFP8Quantizer required",
    )
    def test_fp8_utils_copy_hooks_and_quantized_storage_guard(self):
        """fp8_utils copy hooks apply fake-quant before MXFP8 cast; direct in-place fails fast."""
        torch.manual_seed(20)
        quantizer = MXFP8Quantizer(fp8_dtype=tex.DType.kFloat8E4M3, rowwise=True, columnwise=True)
        tagged_p = torch.nn.Parameter(
            quantizer.make_empty((32, 128), dtype=torch.bfloat16, device="cuda"),
            requires_grad=False,
        )
        setattr(tagged_p, MOE_EXPERT_FAKE_QUANT_ATTR, MOE_EXPERT_FAKE_QUANT_MXFP4)

        # Single-param copy preserves FP32 master (default mutate_src_for_fake_quant=False).
        master = torch.randn(32, 128, dtype=torch.float32, device="cuda") * 0.5
        master_orig = master.clone()
        copy_tensor_to_quantized_param(tagged_p, master)
        assert torch.equal(master, master_orig)
        assert torch.equal(tagged_p.dequantize(dtype=torch.float32), fake_quant_mxfp4(master_orig))

        # Batched copy defaults to apply_fake_quant=False (pre-gather staging already rounded).
        src_pre = fake_quant_mxfp4(torch.randn(32, 128, dtype=torch.bfloat16, device="cuda") * 0.5)
        copy_tensors_to_quantized_params([tagged_p], [src_pre.reshape(-1)])
        assert torch.equal(tagged_p.dequantize(dtype=torch.bfloat16), src_pre)

        # Opt-in apply_fake_quant=True with mutate_src_for_fake_quant=True rounds in place.
        src = torch.randn(32, 128, dtype=torch.bfloat16, device="cuda") * 0.5
        expected = fake_quant_mxfp4(src.clone())
        copy_tensors_to_quantized_params(
            [tagged_p], [src.reshape(-1)], apply_fake_quant=True, mutate_src_for_fake_quant=True
        )
        assert torch.equal(src, expected)
        assert torch.equal(tagged_p.dequantize(dtype=torch.bfloat16), expected)

        # Direct in-place helper must fail fast on quantized TE storage.
        with pytest.raises(RuntimeError, match="quantized TE"):
            maybe_fake_quantize_expert_weight(tagged_p)

    def test_initialize_moe_expert_fake_quant_weights_helper(self):
        """initialize_moe_expert_fake_quant_weights delegates to optimizer or rounds eval params."""
        torch.manual_seed(25)
        called = []

        class _FakeOptimizer:
            is_stub_optimizer = False

            def quantize_and_sync_model_params_from_main_params(self):
                called.append(True)

        mod = torch.nn.Module()
        mod.weight = torch.nn.Parameter(torch.randn(16, 64, dtype=torch.bfloat16))
        setattr(mod.weight, MOE_EXPERT_FAKE_QUANT_ATTR, MOE_EXPERT_FAKE_QUANT_MXFP4)
        mod.other = torch.nn.Parameter(torch.randn(16, 64, dtype=torch.bfloat16))

        # Optimizer path delegates to quantize_and_sync_model_params_from_main_params.
        initialize_moe_expert_fake_quant_weights([mod], _FakeOptimizer())
        assert called == [True]

        # Eval-only (optimizer=None) rounds tagged params in place and leaves untagged untouched.
        expected_w = fake_quant_mxfp4(mod.weight.detach().clone())
        expected_other = mod.other.detach().clone()
        initialize_moe_expert_fake_quant_weights([mod], None)
        assert torch.equal(mod.weight.detach(), expected_w)
        assert torch.equal(mod.other.detach(), expected_other)

    @pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
    @pytest.mark.parametrize("out_dtype", [torch.bfloat16, torch.float16])
    def test_convert_main_param_to_model_param_fp32_first_and_alignment(self, device, out_dtype):
        """convert_main_param_to_model_param applies MXFP4 QDQ directly to FP32 masters
        and casts directly to BF16/FP16 in one fused pass while enforcing 32-element alignment."""
        # Boundary probe: with block amax=6.0 (scale=1.0), 0.2501 rounds to 0.5 in FP32-first
        # QAT, whereas casting to BF16 first rounds 0.2501 -> 0.25 (midpoint) -> 0.0.
        master = torch.zeros(4, 64, dtype=torch.float32, device=device)
        master[:, 0] = 6.0
        master[:, 1] = 0.2501
        master_orig = master.clone()

        param = torch.nn.Parameter(torch.empty_like(master, dtype=out_dtype))
        setattr(param, MOE_EXPERT_FAKE_QUANT_ATTR, MOE_EXPERT_FAKE_QUANT_MXFP4)
        assert is_moe_expert_fake_quant_param(param) is True

        convert_main_param_to_model_param(master, param.data, param=param)

        # FP32 master is untouched; destination matches FP32-first QDQ cast to out_dtype.
        assert torch.equal(master, master_orig)
        expected = _mxfp4_reference(master_orig).to(out_dtype)
        assert torch.equal(param.data, expected)
        assert param.data[0, 1].item() == 0.5
        if out_dtype == torch.bfloat16:
            # Verify BF16-first would have differed at 0.2501.
            assert fake_quant_mxfp4(master_orig.to(torch.bfloat16))[0, 1].item() == 0.0

        # Out-of-place shard conversion (1D FP32 shard -> 1D BF16/FP16 buffer).
        shard_src = master.view(-1)[64:192].clone()
        shard_dst = torch.empty(128, dtype=out_dtype, device=device)
        convert_main_param_to_model_param(shard_src, shard_dst, param=param, shard_start=64)
        assert torch.equal(shard_dst, expected.view(-1)[64:192])

        # Misaligned shard boundaries must fail fast rather than corrupting 1x32 blocks.
        with pytest.raises(ValueError, match="32-element block alignment"):
            convert_main_param_to_model_param(shard_src, shard_dst, param=param, shard_start=16)
        with pytest.raises(ValueError, match="32-element block alignment"):
            convert_main_param_to_model_param(
                shard_src[:48], shard_dst[:48], param=param, shard_start=0
            )

    def test_distopt_bucket_layout_enforces_32_element_shard_alignment(self):
        """DistributedOptimizer pads buckets holding fake-quant experts so every DP rank's
        shard is a multiple of 32 elements, while untagged buffers retain baseline padding."""
        from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer

        ddp_cfg = DistributedDataParallelConfig(
            use_distributed_optimizer=True, pad_buckets_for_high_nccl_busbw=False
        )
        for dp_size in (2, 3, 4, 6, 8, 16, 32):
            p_expert = torch.nn.Parameter(torch.empty(64, 128, dtype=torch.bfloat16))
            setattr(p_expert, MOE_EXPERT_FAKE_QUANT_ATTR, MOE_EXPERT_FAKE_QUANT_MXFP4)
            p_other = torch.nn.Parameter(torch.empty(32, 64, dtype=torch.bfloat16))

            layout = DistributedOptimizer._compute_per_buffer_param_layout(
                params=[p_expert, p_other],
                bucket_size=4096,
                data_parallel_world_size=dp_size,
                ddp_config=ddp_cfg,
            )
            for start, end in layout.bucket_indices:
                bucket_numel = end - start
                assert bucket_numel % (dp_size * MXFP4_BLOCK_SIZE) == 0
                shard_size = bucket_numel // dp_size
                assert shard_size % MXFP4_BLOCK_SIZE == 0

            # Every tagged parameter's per-rank shard slice must start and end on a 32-element
            # boundary.
            p_start, p_end, bucket_id = layout.param_index_map[p_expert]
            b_start, b_end = layout.bucket_indices[bucket_id]
            shard_size = (b_end - b_start) // dp_size
            for rank in range(dp_size):
                s_lo = b_start + rank * shard_size
                s_hi = s_lo + shard_size
                ov_lo = max(p_start, s_lo)
                ov_hi = min(p_end, s_hi)
                if ov_hi > ov_lo:
                    assert (ov_lo - p_start) % MXFP4_BLOCK_SIZE == 0
                    assert (ov_hi - ov_lo) % MXFP4_BLOCK_SIZE == 0

    def test_post_param_sync_skips_fake_quant_and_layerwise_compact_uses_fp32_first(self):
        """Post-gather _post_param_sync does not re-run fake-quant on BF16 buckets, and
        compact LayerWise quantized staging applies FP32-first QDQ before all-gather."""
        from megatron.core.distributed.param_gather import _layerwise_gather_sources

        # 1. _ParamAndGradBucket no longer caches or runs post-sync fake-quant on BF16 params.
        bf16_buf = torch.zeros(32 * 64, dtype=torch.bfloat16)
        bf16_buf[0] = 6.0
        bf16_buf[1] = 0.875  # would round to 1.0 if _post_param_sync ran fake-quant
        p_tagged = torch.nn.Parameter(bf16_buf.view(32, 64))
        setattr(p_tagged, MOE_EXPERT_FAKE_QUANT_ATTR, MOE_EXPERT_FAKE_QUANT_MXFP4)
        bucket = _ParamAndGradBucket(
            params=[p_tagged],
            param_data=bf16_buf,
            grad_data=torch.zeros_like(bf16_buf),
            offset=0,
            numel_unpadded=bf16_buf.numel(),
            gradient_scaling_factor=1.0,
            bucket_id=0,
            param_index_map={p_tagged: (0, bf16_buf.numel(), 0)},
            params_with_extra_main_grads=[],
        )
        bucket.uses_mxfp8_grad_buf_ag = False
        assert not hasattr(bucket, "fake_quant_high_precision_params")
        group = SimpleNamespace(
            buckets=[bucket],
            ddp_config=DistributedDataParallelConfig(),
            num_optimizer_shards=1,
            use_layer_wise_param_gather=False,
        )
        _ParamAndGradBucketGroup._post_param_sync(group)
        # Value stays untouched because fake-quant now happens during pre-gather master->model copy.
        assert p_tagged.data[0, 1].item() == 0.875

        # 2. Compact LayerWise quantized staging uses FP32-first conversion from main_param.
        p_lw = torch.nn.Parameter(torch.empty(4, 64, dtype=torch.bfloat16))
        setattr(p_lw, MOE_EXPERT_FAKE_QUANT_ATTR, MOE_EXPERT_FAKE_QUANT_MXFP4)
        p_lw.main_param = torch.zeros(4, 64, dtype=torch.float32)
        p_lw.main_param[:, 0] = 6.0
        p_lw.main_param[:, 1] = 0.2501
        staged = _layerwise_gather_sources([p_lw], quantized=True)
        assert len(staged) == 1
        assert staged[0].dtype == torch.bfloat16
        assert staged[0][0, 1].item() == 0.5
        assert p_lw.main_param[0, 1].item() == pytest.approx(0.2501)


class TestConfigAndArgumentValidation:
    """Validation tests for TransformerConfig, DDP._validate_config, and validate_args."""

    @staticmethod
    def _base_config_kwargs(**overrides):
        kwargs = dict(
            num_layers=2,
            hidden_size=256,
            num_attention_heads=4,
            ffn_hidden_size=512,
            num_moe_experts=4,
            moe_ffn_hidden_size=256,
            moe_grouped_gemm=True,
            bf16=True,
            fp8="e4m3",
            fp8_recipe="mxfp8",
            moe_expert_fake_quant="mxfp4",
        )
        kwargs.update(overrides)
        return kwargs

    @staticmethod
    def _base_cli_args(*extra):
        return [
            "--num-layers",
            "2",
            "--hidden-size",
            "256",
            "--num-attention-heads",
            "4",
            "--seq-length",
            "64",
            "--max-position-embeddings",
            "64",
            "--micro-batch-size",
            "1",
            "--global-batch-size",
            "1",
            "--train-iters",
            "2",
            "--lr",
            "1e-4",
            "--bf16",
            "--num-experts",
            "4",
            "--moe-ffn-hidden-size",
            "256",
            "--fp8-format",
            "e4m3",
            "--fp8-recipe",
            "mxfp8",
            "--moe-expert-fake-quant",
            "mxfp4",
            *extra,
        ]

    def test_valid_transformer_configs(self):
        # W4A8 (MXFP8 activations + MXFP4-grid expert weights)
        cfg = TransformerConfig(**self._base_config_kwargs())
        assert cfg.moe_expert_fake_quant == "mxfp4"

        # W4A16 (pure BF16 with no FP8/FP4)
        cfg_bf16 = TransformerConfig(**self._base_config_kwargs(fp8=None, fp8_recipe="delayed"))
        assert cfg_bf16.moe_expert_fake_quant == "mxfp4"

    @pytest.mark.parametrize(
        "overrides,match",
        [
            ({"moe_expert_fake_quant": "nvfp4"}, "must be None or 'mxfp4'"),
            ({"num_moe_experts": None, "moe_ffn_hidden_size": None}, "num_moe_experts"),
            ({"fp8": None, "fp4": "e2m1", "fp4_recipe": "nvfp4"}, "FP4 training"),
            ({"fp8_recipe": "delayed"}, "fp8_recipe='mxfp8'"),
            ({"fp8_recipe": "blockwise"}, "fp8_recipe='mxfp8'"),
            ({"bf16": False, "fp16": False}, "bf16 or fp16"),
        ],
    )
    def test_invalid_transformer_configs(self, overrides, match):
        with pytest.raises(ValueError, match=match):
            TransformerConfig(**self._base_config_kwargs(**overrides))

    def test_ddp_validate_config_fp8_param_gather_requires_reuse_grad_buf(self):
        cfg = TransformerConfig(**self._base_config_kwargs(fp8_param=True))
        ddp_bad = DistributedDataParallelConfig(
            fp8_param_gather=True, reuse_grad_buf_for_mxfp8_param_ag=False
        )
        with pytest.raises(ValueError, match="reuse_grad_buf_for_mxfp8_param_ag"):
            DistributedDataParallel._validate_config(cfg, ddp_bad)

        ddp_ok = DistributedDataParallelConfig(
            fp8_param_gather=True, reuse_grad_buf_for_mxfp8_param_ag=True
        )
        DistributedDataParallel._validate_config(cfg, ddp_ok)

    def test_cli_flag_roundtrip(self):
        import sys
        from unittest.mock import patch

        # Default is None when --moe-expert-fake-quant is omitted.
        with patch.object(sys, "argv", ["prog"]):
            args = parse_args(extra_args_provider=None, ignore_unknown_args=False)
            assert args.moe_expert_fake_quant is None

        # W4A8 with --fp8-param-gather auto-enables reuse_grad_buf_for_mxfp8_param_ag.
        with patch.object(
            sys,
            "argv",
            ["prog", *self._base_cli_args("--fp8-param-gather", "--use-distributed-optimizer")],
        ):
            validated = validate_args(parse_args())
            assert validated.moe_expert_fake_quant == "mxfp4"
            assert validated.fp8_param_gather is True
            assert validated.reuse_grad_buf_for_mxfp8_param_ag is True

        # W4A16 (pure BF16, no --fp8-format).
        with patch.object(
            sys,
            "argv",
            [
                "prog",
                "--num-layers",
                "2",
                "--hidden-size",
                "256",
                "--num-attention-heads",
                "4",
                "--seq-length",
                "64",
                "--max-position-embeddings",
                "64",
                "--micro-batch-size",
                "1",
                "--global-batch-size",
                "1",
                "--train-iters",
                "2",
                "--lr",
                "1e-4",
                "--bf16",
                "--num-experts",
                "4",
                "--moe-ffn-hidden-size",
                "256",
                "--moe-expert-fake-quant",
                "mxfp4",
            ],
        ):
            validated = validate_args(parse_args())
            assert validated.moe_expert_fake_quant == "mxfp4"

    @pytest.mark.parametrize(
        "extra,match",
        [
            (("--fp8-recipe", "delayed"), "with --fp8-format requires --fp8-recipe mxfp8"),
            (
                ("--use-precision-aware-optimizer", "--main-params-dtype", "fp16"),
                "fp32 master weights",
            ),
            (
                ("--use-precision-aware-optimizer", "--optimizer-cpu-offload"),
                "manages master weights in place",
            ),
            (("--use-megatron-fsdp", "--use-distributed-optimizer"), "Megatron-FSDP"),
        ],
    )
    def test_validate_args_rejects_invalid_combinations(self, extra, match):
        import sys
        from unittest.mock import patch

        with patch.object(sys, "argv", ["prog", *self._base_cli_args(*extra)]):
            parsed = parse_args()
            with pytest.raises(ValueError, match=match):
                validate_args(parsed)

    def test_validate_args_precision_aware_optimizer_pure_bf16_rejected_and_mxfp8_accepted(self):
        import sys
        from unittest.mock import patch

        # Pure BF16 + --use-precision-aware-optimizer stores master upper bits in BF16 params
        # via param remainders, so in-place fake-quantization must be rejected.
        pure_bf16_argv = [
            "prog",
            "--num-layers",
            "2",
            "--hidden-size",
            "256",
            "--num-attention-heads",
            "4",
            "--seq-length",
            "64",
            "--max-position-embeddings",
            "64",
            "--micro-batch-size",
            "1",
            "--global-batch-size",
            "1",
            "--train-iters",
            "2",
            "--lr",
            "1e-4",
            "--bf16",
            "--num-experts",
            "4",
            "--moe-ffn-hidden-size",
            "256",
            "--moe-expert-fake-quant",
            "mxfp4",
            "--use-precision-aware-optimizer",
        ]
        with patch.object(sys, "argv", pure_bf16_argv):
            parsed = parse_args()
            with pytest.raises(ValueError, match="manages master weights in place"):
                validate_args(parsed)

        # MXFP8 + --use-precision-aware-optimizer + fp32 main params keeps separate FP32
        # master storage in MCore, so this combination is allowed.
        with patch.object(
            sys,
            "argv",
            [
                "prog",
                *self._base_cli_args(
                    "--use-precision-aware-optimizer",
                    "--main-params-dtype",
                    "fp32",
                    "--exp-avg-dtype",
                    "bf16",
                    "--exp-avg-sq-dtype",
                    "bf16",
                ),
            ],
        ):
            validated = validate_args(parse_args())
            assert validated.moe_expert_fake_quant == "mxfp4"
            assert validated.use_precision_aware_optimizer is True

    def test_precision_aware_optimizer_guards_and_master_preservation(self):
        from megatron.core.optimizer.optimizer import Float16OptimizerWithFloat16Params
        from megatron.core.optimizer.optimizer_config import OptimizerConfig

        # Programmatic guard: Float16OptimizerWithFloat16Params rejects in-place master storage
        # (use_precision_aware_optimizer_no_fp8_or_ds_fp8=True) when a param is tagged.
        expert_w = torch.nn.Parameter(torch.randn(8, 64, dtype=torch.bfloat16))
        setattr(expert_w, MOE_EXPERT_FAKE_QUANT_ATTR, "mxfp4")
        base_opt = torch.optim.SGD([expert_w], lr=1e-3)
        cfg_bad = OptimizerConfig(
            bf16=True,
            use_precision_aware_optimizer=True,
            main_params_dtype=torch.float32,
            fp8_recipe=None,
        )
        assert cfg_bad.use_precision_aware_optimizer_no_fp8_or_ds_fp8 is True
        with pytest.raises(ValueError, match="manages master weights in place"):
            Float16OptimizerWithFloat16Params(base_opt, cfg_bad, None, lambda opt: None)

        # Safe precision-aware config (MXFP8 + separate FP32 masters, BF16 optimizer states):
        # publication rounds the BF16 model param while leaving the FP32 master bit-for-bit exact.
        device = "cuda" if torch.cuda.is_available() else "cpu"
        expert_w_safe = torch.nn.Parameter(
            torch.full((4, 64), 0.875, dtype=torch.bfloat16, device=device)
        )
        expert_w_safe.data[0, 0] = 6.0  # force scale=1.0 so 0.875 rounds to 1.0 in MXFP4
        setattr(expert_w_safe, MOE_EXPERT_FAKE_QUANT_ATTR, "mxfp4")
        base_opt_safe = torch.optim.SGD([expert_w_safe], lr=1e-3)
        cfg_ok = OptimizerConfig(
            bf16=True,
            use_precision_aware_optimizer=True,
            main_params_dtype=torch.float32,
            exp_avg_dtype=torch.bfloat16,
            exp_avg_sq_dtype=torch.bfloat16,
            fp8_recipe="mxfp8",
        )
        assert cfg_ok.use_precision_aware_optimizer_no_fp8_or_ds_fp8 is False
        opt = Float16OptimizerWithFloat16Params(base_opt_safe, cfg_ok, None, lambda o: None)
        master_param = opt.fp32_from_float16_groups[0][0]
        master_before = master_param.detach().clone()

        opt._copy_main_params_to_model_params()

        assert torch.equal(master_param.detach(), master_before)
        assert torch.equal(
            expert_w_safe.detach(), fake_quant_mxfp4(master_before.to(torch.bfloat16))
        )
        assert expert_w_safe.detach()[0, 1].item() == 1.0
        assert master_param.detach()[0, 1].item() == 0.875

    def test_initialize_fake_quant_publishes_frozen_experts_with_active_optimizer(self):
        """Frozen routed experts (e.g. LoRA / MTP-only) must be fake-quantized at init
        even when another parameter is trainable and an active optimizer exists."""
        from megatron.core.optimizer.optimizer import Float16OptimizerWithFloat16Params
        from megatron.core.optimizer.optimizer_config import OptimizerConfig
        from megatron.training.utils import initialize_moe_expert_fake_quant_weights

        device = "cuda" if torch.cuda.is_available() else "cpu"
        torch.manual_seed(7)

        class _FrozenExpertWithAdapter(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.frozen_expert = torch.nn.Parameter(
                    torch.randn(8, 64, dtype=torch.bfloat16, device=device), requires_grad=False
                )
                setattr(self.frozen_expert, MOE_EXPERT_FAKE_QUANT_ATTR, "mxfp4")
                self.adapter = torch.nn.Parameter(
                    torch.randn(8, 64, dtype=torch.bfloat16, device=device), requires_grad=True
                )

        model = _FrozenExpertWithAdapter()
        frozen_orig = model.frozen_expert.detach().clone()
        adapter_orig = model.adapter.detach().clone()
        assert not torch.equal(frozen_orig, fake_quant_mxfp4(frozen_orig))

        base_opt = torch.optim.SGD([model.adapter], lr=1e-3)
        opt = Float16OptimizerWithFloat16Params(
            base_opt, OptimizerConfig(bf16=True), None, lambda o: None
        )

        initialize_moe_expert_fake_quant_weights([model], opt)

        # Frozen routed expert is now on the MXFP4 grid; trainable adapter stays unrounded.
        assert torch.equal(model.frozen_expert.detach(), fake_quant_mxfp4(frozen_orig))
        assert torch.equal(model.adapter.detach(), adapter_orig)

    def test_frozen_quantized_expert_rejected_at_config_and_init(self):
        """Frozen experts with --fp8-param-gather have no FP32 master and must be rejected
        both during config/CLI validation and at initialization with an actionable error."""
        import sys
        from unittest.mock import patch

        from megatron.core.enums import Fp8Recipe
        from megatron.core.transformer.transformer_config import TransformerConfig
        from megatron.training.utils import initialize_moe_expert_fake_quant_weights

        # 1. TransformerConfig rejects freeze_base_model_for_mtp + fp8_param.
        with pytest.raises(ValueError, match="freeze_base_model_for_mtp"):
            TransformerConfig(
                num_layers=2,
                hidden_size=256,
                num_attention_heads=4,
                bf16=True,
                num_moe_experts=4,
                moe_ffn_hidden_size=256,
                fp8="e4m3",
                fp8_recipe=Fp8Recipe.mxfp8,
                fp8_param=True,
                mtp_num_layers=1,
                freeze_base_model_for_mtp=True,
                moe_expert_fake_quant="mxfp4",
            )

        # 2. CLI validate_args rejects --freeze-base-model-for-mtp and --freeze-all-layers
        #    when combined with --fp8-param-gather.
        for extra in (
            (
                "--use-distributed-optimizer",
                "--fp8-param-gather",
                "--position-embedding-type",
                "rope",
                "--mtp-num-layers",
                "1",
                "--freeze-base-model-for-mtp",
            ),
            ("--use-distributed-optimizer", "--fp8-param-gather", "--freeze-all-layers"),
        ):
            with patch.object(sys, "argv", ["prog", *self._base_cli_args(*extra)]):
                parsed = parse_args()
                with pytest.raises(ValueError, match="does not support --fp8-param-gather"):
                    validate_args(parsed)

        # 3. Runtime guard catches custom-frozen quantized TE parameters (e.g. LoRA).
        if torch.cuda.is_available() and HAVE_TE_MXFP8:
            w = torch.randn(32, 64, dtype=torch.bfloat16, device="cuda")
            quantizer = MXFP8Quantizer(
                fp8_dtype=tex.DType.kFloat8E4M3, rowwise=True, columnwise=True
            )
            q_param = torch.nn.Parameter(quantizer.quantize(w), requires_grad=False)
            setattr(q_param, MOE_EXPERT_FAKE_QUANT_ATTR, "mxfp4")

            class _FrozenMXFP8Expert(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self.frozen_expert = q_param

            with pytest.raises(ValueError, match="Omit --fp8-param-gather"):
                initialize_moe_expert_fake_quant_weights([_FrozenMXFP8Expert()], None)

    def test_setup_model_and_optimizer_config_only_initializes_fake_quant(self):
        """Config-only Python API runs (get_args() is None) must still run step-0
        fake-quant initialization when cfg.model.transformer.moe_expert_fake_quant is set."""
        import inspect
        from types import SimpleNamespace
        from unittest.mock import patch

        from megatron.training import training as training_mod

        # Verify the guard checks cfg.model.transformer even when get_args() returns None.
        src = inspect.getsource(training_mod.setup_model_and_optimizer)
        assert 'cfg.model.transformer, "moe_expert_fake_quant"' in src

        # Directly exercise the exact predicate with args=None.
        cfg = SimpleNamespace(
            model=SimpleNamespace(transformer=SimpleNamespace(moe_expert_fake_quant="mxfp4"))
        )
        args = None
        should_init = (
            getattr(cfg.model.transformer, "moe_expert_fake_quant", None) is not None
            or getattr(args, "moe_expert_fake_quant", None) is not None
        )
        assert should_init is True

        # Also verify initialize_moe_expert_fake_quant_weights works with get_args() == None.
        device = "cuda" if torch.cuda.is_available() else "cpu"
        expert_w = torch.nn.Parameter(
            torch.randn(8, 64, dtype=torch.bfloat16, device=device), requires_grad=True
        )
        setattr(expert_w, MOE_EXPERT_FAKE_QUANT_ATTR, "mxfp4")
        orig = expert_w.detach().clone()

        class _M(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.w = expert_w

        with patch("megatron.training.global_vars.get_args", return_value=None):
            from megatron.training.utils import initialize_moe_expert_fake_quant_weights

            initialize_moe_expert_fake_quant_weights([_M()], None)
        assert torch.equal(expert_w.detach(), fake_quant_mxfp4(orig))
