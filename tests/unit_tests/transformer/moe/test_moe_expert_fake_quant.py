# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import inspect
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from megatron.core.distributed.distributed_data_parallel import DistributedDataParallel
from megatron.core.distributed.distributed_data_parallel_config import DistributedDataParallelConfig
from megatron.core.distributed.param_and_grad_buffer import (
    _ParamAndGradBucket,
    _ParamAndGradBucketGroup,
)
from megatron.core.distributed.param_gather import _layerwise_gather_sources
from megatron.core.distributed.torch_fully_sharded_data_parallel_config import (
    TorchFullyShardedDataParallelConfig,
)
from megatron.core.fp8_utils import copy_tensor_to_quantized_param, copy_tensors_to_quantized_params
from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer
from megatron.core.optimizer.optimizer import Float16OptimizerWithFloat16Params
from megatron.core.optimizer.optimizer_config import OptimizerConfig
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
from megatron.training import training as training_mod
from megatron.training.arguments import parse_args, validate_args
from megatron.training.config.container import PretrainConfigContainer
from megatron.training.utils import initialize_moe_expert_fake_quant_weights

try:
    import transformer_engine_torch as tex
    from transformer_engine.pytorch.tensor.mxfp8_tensor import MXFP8Quantizer

    HAVE_TE_MXFP8 = True
except ImportError:
    HAVE_TE_MXFP8 = False

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _tagged_param(tensor: torch.Tensor, *, requires_grad: bool = True) -> torch.nn.Parameter:
    param = torch.nn.Parameter(tensor, requires_grad=requires_grad)
    setattr(param, MOE_EXPERT_FAKE_QUANT_ATTR, MOE_EXPERT_FAKE_QUANT_MXFP4)
    return param


def _mxfp4_reference(x: torch.Tensor) -> torch.Tensor:
    """Reference OCP MXFP4 (E2M1 + E8M0 block-32, ties-to-even) in pure fp64 PyTorch."""
    levels = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float64, device=x.device
    )
    blocks = x.reshape(-1, MXFP4_BLOCK_SIZE).to(torch.float64)
    amax = blocks.abs().amax(dim=-1, keepdim=True).clamp_min(MXFP4_AMAX_FLOOR)
    scale = torch.pow(2.0, torch.ceil(torch.log2(amax / MXFP4_MAX)))
    scaled = (blocks / scale).clamp(-MXFP4_MAX, MXFP4_MAX)
    diffs = (scaled.abs().unsqueeze(-1) - levels).abs()
    is_tie = diffs == diffs.min(dim=-1, keepdim=True).values
    even_mask = torch.zeros_like(is_tie)
    even_mask[..., [0, 2, 4, 6]] = True
    chosen = torch.where((is_tie & even_mask).any(dim=-1, keepdim=True), is_tie & even_mask, is_tie)
    q = levels[chosen.to(torch.int64).argmax(dim=-1)] * torch.sign(scaled)
    return (q * scale).reshape(x.shape).to(x.dtype)


class TestMXFP4FakeQuantKernel:
    """Tests for OCP MXFP4 fake-quant kernel semantics (CPU fallback & CUDA Triton)."""

    @pytest.mark.parametrize("device", DEVICES)
    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
    def test_matches_torch_and_reference(self, device, dtype):
        torch.manual_seed(123)
        x = torch.randn(130 if device == "cuda" else 16, 128, dtype=dtype, device=device) * 0.7
        out = fake_quant_mxfp4(x)
        assert torch.equal(out, _mxfp4_reference(x))
        if device == "cuda":
            assert torch.equal(out, _fake_quant_mxfp4_torch(x.contiguous(), torch.empty_like(x)))

    @pytest.mark.parametrize("device", DEVICES)
    def test_ties_to_even_scales_idempotence_and_inplace(self, device):
        # Exact E2M1 midpoints under scale=1.0 (amax=6.0) + exact pow2 scale + zero/subnormal rows.
        x = torch.zeros(4, MXFP4_BLOCK_SIZE, dtype=torch.float32, device=device)
        x[0, 0] = 6.0
        midpoints = [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0]
        expected = [0.0, 1.0, 1.0, 2.0, 2.0, 4.0, 4.0]
        for i, v in enumerate(midpoints, start=1):
            x[0, i], x[0, i + len(midpoints)] = v, -v
        x[2, 0], x[2, 1] = 12.0, 3.0  # amax/6 == 2.0 -> scale=2.0; 3.0/2.0 == 1.5
        x[3, 0] = 1e-40  # subnormal below MXFP4_AMAX_FLOOR -> floored, finite

        out = fake_quant_mxfp4(x)
        assert out[0, 0].item() == 6.0
        for i, exp in enumerate(expected, start=1):
            assert out[0, i].item() == exp and out[0, i + len(midpoints)].item() == -exp
        assert torch.all(out[1] == 0.0) and out[2, 0].item() == 12.0 and out[2, 1].item() == 3.0
        assert torch.isfinite(out[3]).all()

        # Idempotence and in-place parity.
        torch.manual_seed(7)
        y = torch.randn(64, 128, dtype=torch.bfloat16, device=device)
        y1 = fake_quant_mxfp4(y)
        assert torch.equal(y1, fake_quant_mxfp4(y1))
        y_ip = y.clone()
        assert fake_quant_mxfp4(y_ip, out=y_ip).data_ptr() == y_ip.data_ptr()
        assert torch.equal(y_ip, y1)

    def test_shapes_and_output_validation(self):
        torch.manual_seed(0)
        x3d = torch.randn(4, 8, 64, dtype=torch.bfloat16)
        assert torch.equal(fake_quant_mxfp4(x3d), _mxfp4_reference(x3d))
        assert fake_quant_mxfp4(torch.empty(0, 64, dtype=torch.bfloat16)).shape == (0, 64)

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
        """MXFP4 values survive rowwise (1x32) MXFP8 bit-exactly; columnwise (32x1) can differ."""
        torch.manual_seed(2026)
        w_mxfp4 = fake_quant_mxfp4(torch.randn(64, 128, dtype=torch.bfloat16, device="cuda") * 0.5)
        q_both = MXFP8Quantizer(fp8_dtype=tex.DType.kFloat8E4M3, rowwise=True, columnwise=True)
        assert torch.equal(q_both.quantize(w_mxfp4).dequantize(dtype=torch.bfloat16), w_mxfp4)

        # Counterexample: W[1, 0] = 2^-17 survives rowwise MXFP8, rounds to 0 under columnwise.
        w_ce = torch.zeros(32, 32, dtype=torch.bfloat16, device="cuda")
        w_ce[0, 0], w_ce[1, 0], w_ce[1, 1] = 6.0, 2.0**-17, 6.0 * (2.0**-16)
        assert torch.equal(fake_quant_mxfp4(w_ce), w_ce)
        q_row = MXFP8Quantizer(fp8_dtype=tex.DType.kFloat8E4M3, rowwise=True, columnwise=False)
        q_col = MXFP8Quantizer(fp8_dtype=tex.DType.kFloat8E4M3, rowwise=False, columnwise=True)
        assert torch.equal(q_row.quantize(w_ce).dequantize(dtype=torch.bfloat16), w_ce)
        assert q_col.quantize(w_ce).dequantize(dtype=torch.bfloat16)[1, 0].item() == 0.0

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton kernel")
    def test_large_tensor_int64_indexing_no_oob(self):
        """Tensors > 2**31 elements use int64 offsets with no OOB writes into prior guard memory."""
        free_bytes, _ = torch.cuda.mem_get_info()
        if free_bytes < 8 * (1024**3):
            pytest.skip(f"Need >= 8 GiB free VRAM for >2**31-element test, got {free_bytes}")

        guard_elems, tail_elems = 2048, 2048
        sentinel = torch.tensor(1.25, dtype=torch.bfloat16, device="cuda")
        backing = torch.zeros(
            guard_elems + (1 << 31) + tail_elems, dtype=torch.bfloat16, device="cuda"
        )
        backing[:guard_elems].fill_(sentinel)
        view = backing[guard_elems:].view(-1, 32)
        tail_rows = view[-tail_elems // 32 :]
        tail_rows.fill_(0.875)
        tail_rows[:, 0] = 6.0
        expected_tail = fake_quant_mxfp4(tail_rows.clone())

        fake_quant_mxfp4(view, out=view)
        assert torch.all(backing[:guard_elems] == sentinel)
        assert torch.equal(view[-tail_elems // 32 :], expected_tail) and view[-1, 1].item() == 1.0
        del view, backing
        torch.cuda.empty_cache()


class TestExpertParameterTagging:
    """Tests for backend-agnostic routed expert parameter tagging."""

    def test_tags_expert_weights_only_and_validates(self):
        grouped = torch.nn.Module()
        for fc, shape in (("linear_fc1", (64, 128)), ("linear_fc2", (128, 64))):
            sub = torch.nn.Module()
            sub.weight0 = torch.nn.Parameter(torch.randn(*shape, dtype=torch.bfloat16))
            sub.weight1 = torch.nn.Parameter(torch.randn(*shape, dtype=torch.bfloat16))
            sub.bias0 = torch.nn.Parameter(torch.zeros(shape[0], dtype=torch.bfloat16))
            setattr(grouped, fc, sub)
        assert tag_moe_expert_fake_quant_params(grouped, MOE_EXPERT_FAKE_QUANT_MXFP4) == 4
        assert is_moe_expert_fake_quant_param(grouped.linear_fc1.weight0)
        assert not is_moe_expert_fake_quant_param(grouped.linear_fc1.bias0)

        seq = torch.nn.ModuleList(
            [torch.nn.Linear(64, 128, bias=True), torch.nn.Linear(128, 64, bias=True)]
        )
        assert tag_moe_expert_fake_quant_params(seq, MOE_EXPERT_FAKE_QUANT_MXFP4) == 2
        assert is_moe_expert_fake_quant_param(seq[0].weight)
        assert not is_moe_expert_fake_quant_param(seq[0].bias)

        single = torch.nn.Module()
        single.weight = torch.nn.Parameter(torch.randn(4, 64, 128, dtype=torch.bfloat16))
        single.bias = torch.nn.Parameter(torch.zeros(4, 64, dtype=torch.bfloat16))
        assert tag_moe_expert_fake_quant_params(single, MOE_EXPERT_FAKE_QUANT_MXFP4) == 1
        assert is_moe_expert_fake_quant_param(single.weight)
        assert not is_moe_expert_fake_quant_param(single.bias)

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
    """Tests for pre-gather FP32-first conversion, shard alignment, and publication hooks."""

    def test_maybe_fake_quantize_source_inplace_and_guards(self):
        torch.manual_seed(11)
        tagged = _tagged_param(torch.randn(16, 64, dtype=torch.bfloat16))
        untagged = torch.nn.Parameter(torch.randn(16, 64, dtype=torch.bfloat16))

        # Out-of-place source preserves FP32 master (both 2D and flattened 1D).
        master = torch.randn(16, 64, dtype=torch.float32)
        master_orig = master.clone()
        rounded = maybe_fake_quantize_expert_weight(tagged, master, in_place=False)
        assert torch.equal(master, master_orig) and torch.equal(rounded, fake_quant_mxfp4(master))
        flat_r = maybe_fake_quantize_expert_weight(tagged, master.reshape(-1), in_place=False)
        assert torch.equal(flat_r.view_as(tagged), rounded)

        # In-place source mutates tagged buffer and skips untagged.
        buf = torch.randn(16 * 64, dtype=torch.bfloat16)
        expected_buf = fake_quant_mxfp4(buf.view(16, 64)).reshape(-1)
        assert (
            maybe_fake_quantize_expert_weight(tagged, buf, in_place=True).data_ptr()
            == buf.data_ptr()
        )
        assert torch.equal(buf, expected_buf)
        untouched = torch.randn(16, 64, dtype=torch.bfloat16)
        untouched_orig = untouched.clone()
        assert maybe_fake_quantize_expert_weight(untagged, untouched, in_place=True) is untouched
        assert torch.equal(untouched, untouched_orig)

        # In-place parameter rounding + FSDP fail-fast guard.
        expected_p = fake_quant_mxfp4(tagged.detach().clone())
        maybe_fake_quantize_expert_weight(tagged)
        assert torch.equal(tagged.detach(), expected_p)
        untagged_orig = untagged.detach().clone()
        maybe_fake_quantize_expert_weight(untagged)
        assert torch.equal(untagged.detach(), untagged_orig)

        fsdp_param = _tagged_param(torch.randn(16, 64, dtype=torch.bfloat16))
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
        torch.manual_seed(20)
        q = MXFP8Quantizer(fp8_dtype=tex.DType.kFloat8E4M3, rowwise=True, columnwise=True)
        tagged_p = _tagged_param(
            q.make_empty((32, 128), dtype=torch.bfloat16, device="cuda"), requires_grad=False
        )

        master = torch.randn(32, 128, dtype=torch.float32, device="cuda") * 0.5
        master_orig = master.clone()
        copy_tensor_to_quantized_param(tagged_p, master)
        assert torch.equal(master, master_orig)
        assert torch.equal(tagged_p.dequantize(dtype=torch.float32), fake_quant_mxfp4(master_orig))

        # Batched copy skips fake-quant by default (already applied pre-gather); opt-in rounds.
        src_pre = fake_quant_mxfp4(torch.randn(32, 128, dtype=torch.bfloat16, device="cuda") * 0.5)
        copy_tensors_to_quantized_params([tagged_p], [src_pre.reshape(-1)])
        assert torch.equal(tagged_p.dequantize(dtype=torch.bfloat16), src_pre)

        src = torch.randn(32, 128, dtype=torch.bfloat16, device="cuda") * 0.5
        expected = fake_quant_mxfp4(src.clone())
        copy_tensors_to_quantized_params(
            [tagged_p], [src.reshape(-1)], apply_fake_quant=True, mutate_src_for_fake_quant=True
        )
        assert torch.equal(src, expected)
        assert torch.equal(tagged_p.dequantize(dtype=torch.bfloat16), expected)

        with pytest.raises(RuntimeError, match="quantized TE"):
            maybe_fake_quantize_expert_weight(tagged_p)

    @pytest.mark.parametrize("device", DEVICES)
    @pytest.mark.parametrize("out_dtype", [torch.bfloat16, torch.float16])
    def test_convert_main_param_to_model_param_fp32_first_and_alignment(self, device, out_dtype):
        # 0.2501 rounds to 0.5 in FP32-first QAT, vs 0.25 -> 0.0 if cast to BF16 first.
        master = torch.zeros(4, 64, dtype=torch.float32, device=device)
        master[:, 0], master[:, 1] = 6.0, 0.2501
        master_orig = master.clone()
        param = _tagged_param(torch.empty_like(master, dtype=out_dtype))

        convert_main_param_to_model_param(master, param.data, param=param)
        expected = _mxfp4_reference(master_orig).to(out_dtype)
        assert torch.equal(master, master_orig) and torch.equal(param.data, expected)
        assert param.data[0, 1].item() == 0.5
        if out_dtype == torch.bfloat16:
            assert fake_quant_mxfp4(master_orig.to(torch.bfloat16))[0, 1].item() == 0.0

        # Aligned 1D shard succeeds; misaligned start or length fails fast.
        shard_src = master.view(-1)[64:192].clone()
        shard_dst = torch.empty(128, dtype=out_dtype, device=device)
        convert_main_param_to_model_param(shard_src, shard_dst, param=param, shard_start=64)
        assert torch.equal(shard_dst, expected.view(-1)[64:192])
        with pytest.raises(ValueError, match="32-element block alignment"):
            convert_main_param_to_model_param(shard_src, shard_dst, param=param, shard_start=16)
        with pytest.raises(ValueError, match="32-element block alignment"):
            convert_main_param_to_model_param(
                shard_src[:48], shard_dst[:48], param=param, shard_start=0
            )

    def test_distopt_bucket_layout_enforces_32_element_shard_alignment(self):
        ddp_cfg = DistributedDataParallelConfig(
            use_distributed_optimizer=True, pad_buckets_for_high_nccl_busbw=False
        )
        for dp_size in (2, 3, 4, 6, 8, 16, 32):
            p_expert = _tagged_param(torch.empty(64, 128, dtype=torch.bfloat16))
            p_other = torch.nn.Parameter(torch.empty(32, 64, dtype=torch.bfloat16))
            layout = DistributedOptimizer._compute_per_buffer_param_layout(
                params=[p_expert, p_other],
                bucket_size=4096,
                data_parallel_world_size=dp_size,
                ddp_config=ddp_cfg,
            )
            for start, end in layout.bucket_indices:
                assert (end - start) % (dp_size * MXFP4_BLOCK_SIZE) == 0
            p_start, p_end, bucket_id = layout.param_index_map[p_expert]
            b_start, b_end = layout.bucket_indices[bucket_id]
            shard_size = (b_end - b_start) // dp_size
            for rank in range(dp_size):
                ov_lo = max(p_start, b_start + rank * shard_size)
                ov_hi = min(p_end, b_start + (rank + 1) * shard_size)
                if ov_hi > ov_lo:
                    assert (ov_lo - p_start) % MXFP4_BLOCK_SIZE == 0
                    assert (ov_hi - ov_lo) % MXFP4_BLOCK_SIZE == 0

    def test_post_param_sync_skips_fake_quant_and_layerwise_compact_uses_fp32_first(self):
        bf16_buf = torch.zeros(32 * 64, dtype=torch.bfloat16)
        bf16_buf[0], bf16_buf[1] = 6.0, 0.875
        p_tagged = _tagged_param(bf16_buf.view(32, 64))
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
        assert p_tagged.data[0, 1].item() == 0.875

        p_lw = _tagged_param(torch.empty(4, 64, dtype=torch.bfloat16))
        p_lw.main_param = torch.zeros(4, 64, dtype=torch.float32)
        p_lw.main_param[:, 0], p_lw.main_param[:, 1] = 6.0, 0.2501
        staged = _layerwise_gather_sources([p_lw], quantized=True)
        assert len(staged) == 1 and staged[0].dtype == torch.bfloat16
        assert staged[0][0, 1].item() == 0.5
        assert p_lw.main_param[0, 1].item() == pytest.approx(0.2501)

        # Padded LayerWise MXFP8 layout (_stage_layerwise_mxfp8_params): tagged params
        # must run FP32-first MXFP4 conversion while untagged params copy verbatim.
        n_elem = 4 * 64
        p_pad_tagged = _tagged_param(torch.empty(4, 64, dtype=torch.bfloat16))
        p_pad_untagged = torch.nn.Parameter(torch.empty(4, 64, dtype=torch.bfloat16))
        for p_pad in (p_pad_tagged, p_pad_untagged):
            p_pad.is_managed_by_layer_wise_optimizer = True
            p_pad.main_param = torch.zeros(4, 64, dtype=torch.float32)
            p_pad.main_param[:, 0], p_pad.main_param[:, 1] = 6.0, 0.2501
        padded_buf = torch.zeros(2 * n_elem, dtype=torch.bfloat16)
        padded_bucket = _ParamAndGradBucket(
            params=[p_pad_tagged, p_pad_untagged],
            param_data=padded_buf,
            grad_data=torch.zeros_like(padded_buf),
            offset=0,
            numel_unpadded=padded_buf.numel(),
            gradient_scaling_factor=1.0,
            bucket_id=0,
            param_index_map={p_pad_tagged: (0, n_elem, 0), p_pad_untagged: (n_elem, 2 * n_elem, 0)},
            params_with_extra_main_grads=[],
        )
        local_view = torch.zeros(2 * n_elem, dtype=torch.bfloat16)
        with patch(
            "megatron.core.distributed.param_and_grad_buffer.is_mxfp8tensor", return_value=True
        ):
            padded_bucket._stage_layerwise_mxfp8_params(local_view, local_rank=0)
        assert local_view[1].item() == 0.5  # FP32-first MXFP4 (BF16-first would be 0.0)
        assert local_view[n_elem + 1].item() == 0.25  # untagged BF16 cast of 0.2501
        assert p_pad_tagged.main_param[0, 1].item() == pytest.approx(0.2501)


class TestConfigAndArgumentValidation:
    """Validation tests for TransformerConfig, DDP, CLI args, precision-aware opt, and init."""

    @staticmethod
    def _cfg(**overrides):
        kw = dict(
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
        kw.update(overrides)
        return TransformerConfig(**kw)

    @staticmethod
    def _cli(*extra, fp8: bool = True):
        base = [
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
        ]
        if fp8:
            base += ["--fp8-format", "e4m3", "--fp8-recipe", "mxfp8"]
        return base + list(extra)

    def test_transformer_and_ddp_config_validation(self):
        assert self._cfg().moe_expert_fake_quant == "mxfp4"
        assert self._cfg(fp8=None, fp8_recipe="delayed").moe_expert_fake_quant == "mxfp4"

        cfg_fp8p = self._cfg(fp8_param=True)
        with pytest.raises(ValueError, match="reuse_grad_buf_for_mxfp8_param_ag"):
            DistributedDataParallel._validate_config(
                cfg_fp8p,
                DistributedDataParallelConfig(
                    fp8_param_gather=True, reuse_grad_buf_for_mxfp8_param_ag=False
                ),
            )
        DistributedDataParallel._validate_config(
            cfg_fp8p,
            DistributedDataParallelConfig(
                fp8_param_gather=True, reuse_grad_buf_for_mxfp8_param_ag=True
            ),
        )

    @pytest.mark.parametrize(
        "overrides,match",
        [
            ({"moe_expert_fake_quant": "nvfp4"}, "must be None or 'mxfp4'"),
            ({"num_moe_experts": None, "moe_ffn_hidden_size": None}, "num_moe_experts"),
            ({"fp8": None, "fp4": "e2m1", "fp4_recipe": "nvfp4"}, "FP4 training"),
            ({"fp8_recipe": "delayed"}, "fp8_recipe='mxfp8'"),
            ({"fp8_recipe": "blockwise"}, "fp8_recipe='mxfp8'"),
            ({"bf16": False, "fp16": False}, "bf16 or fp16"),
            (
                {"fp8_param": True, "mtp_num_layers": 1, "freeze_base_model_for_mtp": True},
                "freeze_base_model_for_mtp",
            ),
        ],
    )
    def test_invalid_transformer_configs(self, overrides, match):
        with pytest.raises(ValueError, match=match):
            self._cfg(**overrides)

    def test_cli_valid_roundtrips(self):
        with patch.object(sys, "argv", ["prog"]):
            assert (
                parse_args(
                    extra_args_provider=None, ignore_unknown_args=False
                ).moe_expert_fake_quant
                is None
            )

        with patch.object(
            sys, "argv", self._cli("--fp8-param-gather", "--use-distributed-optimizer")
        ):
            v = validate_args(parse_args())
            assert v.moe_expert_fake_quant == "mxfp4" and v.reuse_grad_buf_for_mxfp8_param_ag

        with patch.object(sys, "argv", self._cli(fp8=False)):
            assert validate_args(parse_args()).moe_expert_fake_quant == "mxfp4"

        with patch.object(
            sys,
            "argv",
            self._cli(
                "--use-precision-aware-optimizer",
                "--main-params-dtype",
                "fp32",
                "--exp-avg-dtype",
                "bf16",
                "--exp-avg-sq-dtype",
                "bf16",
            ),
        ):
            v = validate_args(parse_args())
            assert v.moe_expert_fake_quant == "mxfp4" and v.use_precision_aware_optimizer

    @pytest.mark.parametrize(
        "fp8,extra,match",
        [
            (True, ("--fp8-recipe", "delayed"), "with --fp8-format requires --fp8-recipe mxfp8"),
            (
                True,
                ("--use-precision-aware-optimizer", "--main-params-dtype", "fp16"),
                "fp32 master weights",
            ),
            (
                True,
                ("--use-precision-aware-optimizer", "--optimizer-cpu-offload"),
                "manages master weights in place",
            ),
            (False, ("--use-precision-aware-optimizer",), "manages master weights in place"),
            (True, ("--use-megatron-fsdp", "--use-distributed-optimizer"), "Megatron-FSDP"),
            (
                True,
                (
                    "--use-distributed-optimizer",
                    "--fp8-param-gather",
                    "--position-embedding-type",
                    "rope",
                    "--mtp-num-layers",
                    "1",
                    "--freeze-base-model-for-mtp",
                ),
                "does not support --fp8-param-gather",
            ),
            (
                True,
                ("--use-distributed-optimizer", "--fp8-param-gather", "--freeze-all-layers"),
                "does not support --fp8-param-gather",
            ),
        ],
    )
    def test_validate_args_rejects_invalid_combinations(self, fp8, extra, match):
        with patch.object(sys, "argv", self._cli(*extra, fp8=fp8)):
            parsed = parse_args()
            with pytest.raises(ValueError, match=match):
                validate_args(parsed)

    def test_precision_aware_optimizer_guards_and_master_preservation(self):
        expert_w = _tagged_param(torch.randn(8, 64, dtype=torch.bfloat16))
        cfg_bad = OptimizerConfig(
            bf16=True,
            use_precision_aware_optimizer=True,
            main_params_dtype=torch.float32,
            fp8_recipe=None,
        )
        assert cfg_bad.use_precision_aware_optimizer_no_fp8_or_ds_fp8 is True
        with pytest.raises(ValueError, match="manages master weights in place"):
            Float16OptimizerWithFloat16Params(
                torch.optim.SGD([expert_w], lr=1e-3), cfg_bad, None, lambda o: None
            )

        device = "cuda" if torch.cuda.is_available() else "cpu"
        w_safe = _tagged_param(torch.full((4, 64), 0.875, dtype=torch.bfloat16, device=device))
        w_safe.data[0, 0] = 6.0
        cfg_ok = OptimizerConfig(
            bf16=True,
            use_precision_aware_optimizer=True,
            main_params_dtype=torch.float32,
            exp_avg_dtype=torch.bfloat16,
            exp_avg_sq_dtype=torch.bfloat16,
            fp8_recipe="mxfp8",
        )
        opt = Float16OptimizerWithFloat16Params(
            torch.optim.SGD([w_safe], lr=1e-3), cfg_ok, None, lambda o: None
        )
        master_param = opt.fp32_from_float16_groups[0][0]
        master_before = master_param.detach().clone()
        opt._copy_main_params_to_model_params()
        assert torch.equal(master_param.detach(), master_before)
        assert w_safe.detach()[0, 1].item() == 1.0 and master_param.detach()[0, 1].item() == 0.875

    def test_step0_initialization_paths_and_frozen_experts(self):
        """Covers optimizer delegation, eval-only, frozen BF16 + active opt, config-only API,
        and fail-fast rejection of frozen quantized TE experts."""
        device = "cuda" if torch.cuda.is_available() else "cpu"
        torch.manual_seed(7)

        # 1. Active optimizer delegates; eval-only (optimizer=None) rounds tagged only.
        called = []
        fake_opt = SimpleNamespace(
            is_stub_optimizer=False,
            quantize_and_sync_model_params_from_main_params=lambda: called.append(True),
        )
        mod = torch.nn.Module()
        mod.weight = _tagged_param(torch.randn(8, 64, dtype=torch.bfloat16, device=device))
        mod.other = torch.nn.Parameter(torch.randn(8, 64, dtype=torch.bfloat16, device=device))
        initialize_moe_expert_fake_quant_weights([mod], fake_opt)
        assert called == [True]
        expected_w, expected_other = (
            fake_quant_mxfp4(mod.weight.detach().clone()),
            mod.other.detach().clone(),
        )
        initialize_moe_expert_fake_quant_weights([mod], None)
        assert torch.equal(mod.weight.detach(), expected_w)
        assert torch.equal(mod.other.detach(), expected_other)

        # 2. Frozen BF16 routed expert + trainable adapter with active optimizer.
        m_lora = torch.nn.Module()
        m_lora.frozen_expert = _tagged_param(
            torch.randn(8, 64, dtype=torch.bfloat16, device=device), requires_grad=False
        )
        m_lora.adapter = torch.nn.Parameter(
            torch.randn(8, 64, dtype=torch.bfloat16, device=device), requires_grad=True
        )
        frozen_orig, adapter_orig = (
            m_lora.frozen_expert.detach().clone(),
            m_lora.adapter.detach().clone(),
        )
        opt = Float16OptimizerWithFloat16Params(
            torch.optim.SGD([m_lora.adapter], lr=1e-3),
            OptimizerConfig(bf16=True),
            None,
            lambda o: None,
        )
        initialize_moe_expert_fake_quant_weights([m_lora], opt)
        assert torch.equal(m_lora.frozen_expert.detach(), fake_quant_mxfp4(frozen_orig))
        assert torch.equal(m_lora.adapter.detach(), adapter_orig)

        # 3. Config-only Python API (get_args() is None) and hybrid per-layer MoELayerConfig
        # overrides still trigger initialization.
        setup_src = inspect.getsource(training_mod.setup_model_and_optimizer)
        assert 'cfg.model.transformer, "moe_expert_fake_quant"' in setup_src
        assert "hybrid_layer_config_list" in setup_src
        assert "is_moe_expert_fake_quant_param" in setup_src
        m_cfg = torch.nn.Module()
        m_cfg.w = _tagged_param(torch.randn(8, 64, dtype=torch.bfloat16, device=device))
        w_orig = m_cfg.w.detach().clone()
        with patch("megatron.training.global_vars.get_args", return_value=None):
            initialize_moe_expert_fake_quant_weights([m_cfg], None)
        assert torch.equal(m_cfg.w.detach(), fake_quant_mxfp4(w_orig))

        # 4. Frozen quantized TE expert (e.g. LoRA + --fp8-param-gather) fails fast.
        if torch.cuda.is_available() and HAVE_TE_MXFP8:
            q = MXFP8Quantizer(fp8_dtype=tex.DType.kFloat8E4M3, rowwise=True, columnwise=True)
            m_q = torch.nn.Module()
            m_q.frozen_expert = _tagged_param(
                q.quantize(torch.randn(32, 64, dtype=torch.bfloat16, device="cuda")),
                requires_grad=False,
            )
            with pytest.raises(ValueError, match="Omit --fp8-param-gather"):
                initialize_moe_expert_fake_quant_weights([m_q], None)

    def test_container_and_distrib_optimizer_reject_fsdp_with_fake_quant(self, monkeypatch):
        """PretrainConfigContainer._validate_ddp_config and DistributedOptimizer both reject
        Megatron-FSDP / Torch FSDP2 for global and hybrid per-layer moe_expert_fake_quant."""
        monkeypatch.delenv("CUDA_DEVICE_MAX_CONNECTIONS", raising=False)
        for ddp_cfg in (
            DistributedDataParallelConfig(use_megatron_fsdp=True),
            TorchFullyShardedDataParallelConfig(),
        ):
            for global_fq, hybrid_layers in (
                ("mxfp4", None),
                (None, [SimpleNamespace(moe_expert_fake_quant="mxfp4")]),
            ):
                stub = SimpleNamespace(
                    ddp=ddp_cfg,
                    optimizer=OptimizerConfig(optimizer="adam", use_distributed_optimizer=False),
                    model=SimpleNamespace(
                        transformer=SimpleNamespace(
                            moe_shortcut_connection=False,
                            moe_megakernel_backend="none",
                            moe_expert_fake_quant=global_fq,
                        ),
                        hybrid_layer_config_list=hybrid_layers,
                    ),
                )
                with pytest.raises(ValueError, match="Megatron-FSDP or Torch FSDP2"):
                    PretrainConfigContainer._validate_ddp_config(stub)

        # Defense-in-depth guard inside DistributedOptimizer.__init__ for Megatron-FSDP.
        chunk = torch.nn.Module()
        chunk.ddp_config = DistributedDataParallelConfig(use_megatron_fsdp=True)
        chunk.weight = _tagged_param(torch.zeros(4, 64, dtype=torch.bfloat16))
        with patch(
            "megatron.core.optimizer.distrib_optimizer.MixedPrecisionOptimizer.__init__",
            return_value=None,
        ):
            with pytest.raises(ValueError, match="Megatron-FSDP"):
                DistributedOptimizer(
                    optimizer=None,
                    config=OptimizerConfig(bf16=True),
                    grad_scaler=None,
                    init_state_fn=None,
                    model_chunks=[chunk],
                    per_model_buffers={},
                    data_parallel_group=None,
                    data_parallel_group_gloo=None,
                    data_parallel_group_idx=0,
                    distributed_optimizer_instance_id=0,
                )

    def test_per_layer_fake_quant_rejects_fp8_param_gather_without_reuse_grad_buf(self):
        """Per-layer hybrid fake quant (root config None) with fp8_param_gather=True and
        reuse_grad_buf_for_mxfp8_param_ag=False is rejected by DDP, DistributedOptimizer,
        and PretrainConfigContainer."""
        ddp_no_reuse = DistributedDataParallelConfig(
            fp8_param_gather=True, reuse_grad_buf_for_mxfp8_param_ag=False
        )
        root_cfg_no_fq = self._cfg(moe_expert_fake_quant=None)
        chunk = torch.nn.Module()
        chunk.ddp_config = ddp_no_reuse
        chunk.weight = _tagged_param(torch.zeros(4, 64, dtype=torch.bfloat16))

        with pytest.raises(ValueError, match="reuse_grad_buf_for_mxfp8_param_ag=True"):
            DistributedDataParallel._validate_config(root_cfg_no_fq, ddp_no_reuse, module=chunk)

        with patch(
            "megatron.core.optimizer.distrib_optimizer.MixedPrecisionOptimizer.__init__",
            return_value=None,
        ):
            with pytest.raises(ValueError, match="reuse_grad_buf_for_mxfp8_param_ag=True"):
                DistributedOptimizer(
                    optimizer=None,
                    config=OptimizerConfig(bf16=True),
                    grad_scaler=None,
                    init_state_fn=None,
                    model_chunks=[chunk],
                    per_model_buffers={},
                    data_parallel_group=None,
                    data_parallel_group_gloo=None,
                    data_parallel_group_idx=0,
                    distributed_optimizer_instance_id=0,
                )

        stub = SimpleNamespace(
            ddp=ddp_no_reuse,
            optimizer=OptimizerConfig(optimizer="adam", use_distributed_optimizer=True),
            model=SimpleNamespace(
                transformer=SimpleNamespace(
                    moe_shortcut_connection=False,
                    moe_megakernel_backend="none",
                    moe_expert_fake_quant=None,
                    fp8="e4m3",
                ),
                hybrid_layer_config_list=[SimpleNamespace(moe_expert_fake_quant="mxfp4")],
            ),
        )
        with pytest.raises(ValueError, match="reuse_grad_buf_for_mxfp8_param_ag=True"):
            PretrainConfigContainer._validate_ddp_config(stub)
