# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Unit tests for Qwen4-Exp sequence-chunked LM-head projection and cross-entropy."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from megatron.bridge.models.qwen.qwen4_exp.modeling import chunked_lm_head
from megatron.bridge.models.qwen.qwen4_exp.modeling.chunked_lm_head import (
    _ChunkedVocabParallelCE,
    _FusedChunkedVocabParallelCE,
    chunked_lm_head_output_processor,
)
from megatron.bridge.models.qwen.qwen4_exp.modeling.model import HybridModel, Qwen4ExpHybridModel
from megatron.bridge.models.qwen.qwen4_exp.qwen4_exp_config import (
    Qwen4ExpModelConfig,
    Qwen4ExpTransformerConfig,
)

pytestmark = pytest.mark.unit


def _ce_loss(labels: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
    # logits: [S, B, V], labels: [B, S] -> loss: [B, S]
    logits_bsv = logits.transpose(0, 1).contiguous()
    return F.cross_entropy(
        logits_bsv.float().reshape(-1, logits_bsv.shape[-1]), labels.reshape(-1), reduction="none"
    ).view_as(labels)


def _ce_loss_fp16(labels: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
    return _ce_loss(labels, logits).to(torch.float16)


def _base_transformer_kwargs() -> dict:
    return dict(
        num_layers=4,
        hidden_size=64,
        ffn_hidden_size=128,
        num_attention_heads=4,
        num_query_groups=2,
        kv_channels=16,
        linear_attention_freq=4,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        experimental_attention_variant="gdn",
        enable_mhc_connections=False,
        mhc_variant="gated_residual",
        mhc_num_residual_streams=4,
        mhc_gated_residual_rank=16,
    )


def _run_parity(
    *,
    device: str,
    dtype: torch.dtype,
    s: int,
    b: int,
    h: int,
    v: int,
    chunk_size: int,
    use_1pass: bool,
    loss_mask: torch.Tensor | None = None,
    deterministic_mode: bool = False,
    pipeline_model_parallel_size: int = 1,
    require_h_grad: bool = True,
    require_w_grad: bool = True,
    use_output_weight: bool = False,
    compute_loss_fn=_ce_loss,
):
    torch.manual_seed(7)
    hidden_ref = torch.randn(s, b, h, device=device, dtype=dtype, requires_grad=require_h_grad)
    weight_ref = (torch.randn(v, h, device=device, dtype=dtype) * 0.05).requires_grad_(
        require_w_grad
    )
    labels = torch.randint(0, v, (b, s), device=device, dtype=torch.long)
    if loss_mask is None:
        loss_mask = (torch.rand(b, s, device=device) > 0.25).to(torch.float32)

    scale = 0.75
    logits_ref = F.linear(hidden_ref, weight_ref) * scale
    loss_ref = compute_loss_fn(labels, logits_ref)
    if use_1pass and loss_mask.shape == labels.shape:
        mask_f = loss_mask.float()
        grad_out = (mask_f * (1.0 / mask_f.sum().clamp_min(1.0))).to(loss_ref.dtype)
    else:
        grad_out = torch.randn(b, s, device=device, dtype=loss_ref.dtype)
    if require_h_grad or require_w_grad:
        loss_ref.backward(grad_out)

    hidden_chk = hidden_ref.detach().clone().requires_grad_(require_h_grad)
    weight_chk = weight_ref.detach().clone().requires_grad_(require_w_grad)
    output_layer = SimpleNamespace(
        weight=None if use_output_weight else weight_chk, tp_group=None, sequence_parallel=False
    )
    config = SimpleNamespace(
        lm_head_chunk_size=chunk_size,
        lm_head_fuse_loss_mask=use_1pass,
        deterministic_mode=deterministic_mode,
        pipeline_model_parallel_size=pipeline_model_parallel_size,
    )
    loss_chk = chunked_lm_head_output_processor(
        hidden_states=hidden_chk,
        output_layer=output_layer,
        output_weight=weight_chk if use_output_weight else None,
        labels=labels,
        compute_language_model_loss=compute_loss_fn,
        scale_logits=lambda t: t * scale,
        config=config,
        loss_mask=loss_mask if use_1pass else None,
    )
    if require_h_grad or require_w_grad:
        loss_chk.backward(grad_out)

    assert loss_chk.dtype == loss_ref.dtype
    if dtype == torch.bfloat16:
        atol, rtol = 2e-2, 2e-2
    elif dtype == torch.float16:
        atol, rtol = 5e-3, 5e-3
    else:
        atol, rtol = 1e-5, 1e-5
    torch.testing.assert_close(loss_chk, loss_ref, atol=atol, rtol=rtol)
    if require_h_grad:
        torch.testing.assert_close(hidden_chk.grad, hidden_ref.grad, atol=atol, rtol=rtol)
    else:
        assert hidden_chk.grad is None
    if require_w_grad:
        torch.testing.assert_close(weight_chk.grad, weight_ref.grad, atol=atol, rtol=rtol)
    else:
        assert weight_chk.grad is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("use_1pass", [False, True], ids=("two_pass", "one_pass_masked"))
@pytest.mark.parametrize(
    "dtype", [torch.bfloat16, torch.float16, torch.float32], ids=("bf16", "fp16", "fp32")
)
@pytest.mark.parametrize(
    "s,chunk_size",
    [(96, 32), (96, 40), (97, 32)],
    ids=("divisible", "tail_chunk", "non_mult8_tail"),
)
def test_chunked_lm_head_forward_backward_parity_cuda(use_1pass, dtype, s, chunk_size):
    """Chunked LM-head matches full F.linear + CE forward and gradients across dtypes and tails."""
    _run_parity(
        device="cuda",
        dtype=dtype,
        s=s,
        b=2,
        h=64,
        v=128,
        chunk_size=chunk_size,
        use_1pass=use_1pass,
    )


@pytest.mark.parametrize("use_1pass", [False, True], ids=("two_pass", "one_pass_masked"))
@pytest.mark.parametrize(
    "s,chunk_size",
    [(96, 32), (96, 40), (97, 32)],
    ids=("divisible", "tail_chunk", "non_mult8_tail"),
)
def test_chunked_lm_head_forward_backward_parity_cpu(use_1pass, s, chunk_size):
    """CPU fallback matches full F.linear + CE across divisible, tail, and non-mult8 chunks."""
    _run_parity(
        device="cpu",
        dtype=torch.float32,
        s=s,
        b=2,
        h=32,
        v=64,
        chunk_size=chunk_size,
        use_1pass=use_1pass,
    )


@pytest.mark.parametrize("mask_kind", ["bool", "int", "non_contiguous"])
def test_chunked_lm_head_one_pass_loss_mask_variants(mask_kind):
    """1-pass mode handles bool, int, and non-contiguous loss_mask tensors."""
    torch.manual_seed(13)
    s, b = 45, 2
    base_mask = torch.rand(b, s) > 0.3
    if mask_kind == "bool":
        loss_mask = base_mask
    elif mask_kind == "int":
        loss_mask = base_mask.to(torch.int64)
    else:
        loss_mask = base_mask.to(torch.float32).t().contiguous().t()
        assert not loss_mask.is_contiguous()
    _run_parity(
        device="cpu",
        dtype=torch.float32,
        s=s,
        b=b,
        h=24,
        v=48,
        chunk_size=16,
        use_1pass=True,
        loss_mask=loss_mask,
    )


def test_chunked_lm_head_loss_mask_shape_mismatch_falls_back_to_two_pass(monkeypatch):
    """Mismatched loss_mask shape falls back cleanly to exact 2-pass CE."""
    called = []
    orig_apply = _ChunkedVocabParallelCE.apply

    def _spy(*args, **kwargs):
        called.append("2pass")
        return orig_apply(*args, **kwargs)

    monkeypatch.setattr(_ChunkedVocabParallelCE, "apply", staticmethod(_spy))
    bad_mask = torch.ones(2, 10, dtype=torch.float32)
    _run_parity(
        device="cpu",
        dtype=torch.float32,
        s=35,
        b=2,
        h=24,
        v=48,
        chunk_size=16,
        use_1pass=True,
        loss_mask=bad_mask,
    )
    assert called == ["2pass"]


@pytest.mark.parametrize(
    "require_h_grad,require_w_grad",
    [(True, False), (False, True), (False, False)],
    ids=("no_wgrad", "no_hgrad", "no_grads"),
)
@pytest.mark.parametrize("use_1pass", [False, True], ids=("two_pass", "one_pass"))
def test_chunked_lm_head_partial_requires_grad(require_h_grad, require_w_grad, use_1pass):
    """Chunked LM-head supports frozen weight, frozen hidden states, and no-grad inputs."""
    _run_parity(
        device="cpu",
        dtype=torch.float32,
        s=37,
        b=2,
        h=24,
        v=48,
        chunk_size=16,
        use_1pass=use_1pass,
        require_h_grad=require_h_grad,
        require_w_grad=require_w_grad,
    )


def test_chunked_lm_head_deterministic_mode_disables_one_pass_and_te(monkeypatch):
    """config.deterministic_mode=True forces 2-pass and skips te_general_gemm."""
    called = []
    orig_apply = _ChunkedVocabParallelCE.apply

    def _spy_2pass(*args, **kwargs):
        called.append("2pass")
        return orig_apply(*args, **kwargs)

    def _fail_te(*args, **kwargs):
        raise AssertionError("te_general_gemm must not be called when deterministic_mode=True")

    monkeypatch.setattr(_ChunkedVocabParallelCE, "apply", staticmethod(_spy_2pass))
    monkeypatch.setattr(chunked_lm_head, "te_general_gemm", _fail_te)
    _run_parity(
        device="cpu",
        dtype=torch.float32,
        s=35,
        b=2,
        h=24,
        v=48,
        chunk_size=16,
        use_1pass=True,
        deterministic_mode=True,
    )
    assert called == ["2pass"]


def test_chunked_lm_head_pp_gt_1_falls_back_to_two_pass(monkeypatch):
    """pipeline_model_parallel_size > 1 disables 1-pass fusion and uses 2-pass."""
    called = []
    orig_apply = _ChunkedVocabParallelCE.apply

    def _spy_2pass(*args, **kwargs):
        called.append("2pass")
        return orig_apply(*args, **kwargs)

    monkeypatch.setattr(_ChunkedVocabParallelCE, "apply", staticmethod(_spy_2pass))
    _run_parity(
        device="cpu",
        dtype=torch.float32,
        s=35,
        b=2,
        h=24,
        v=48,
        chunk_size=16,
        use_1pass=True,
        pipeline_model_parallel_size=2,
    )
    assert called == ["2pass"]


def test_chunked_lm_head_default_fuse_loss_mask_is_false_and_exact_for_arbitrary_grad(monkeypatch):
    """lm_head_fuse_loss_mask defaults to False so non-proportional grad_loss stays exact."""
    assert Qwen4ExpTransformerConfig(**_base_transformer_kwargs()).lm_head_fuse_loss_mask is False

    def _fail_1pass(*args, **kwargs):
        raise AssertionError("1-pass must not run when lm_head_fuse_loss_mask is omitted/False")

    monkeypatch.setattr(_FusedChunkedVocabParallelCE, "apply", staticmethod(_fail_1pass))
    torch.manual_seed(19)
    s, b, h, v = 35, 2, 24, 48
    hidden_ref = torch.randn(s, b, h, requires_grad=True)
    weight_ref = (torch.randn(v, h) * 0.05).requires_grad_()
    labels = torch.randint(0, v, (b, s), dtype=torch.long)
    loss_mask = (torch.rand(b, s) > 0.3).to(torch.float32)
    # Non-proportional per-token upstream gradient (violates grad_loss == c * loss_mask).
    grad_out = torch.randn(b, s)

    loss_ref = _ce_loss(labels, F.linear(hidden_ref, weight_ref))
    loss_ref.backward(grad_out)

    hidden_chk = hidden_ref.detach().clone().requires_grad_()
    weight_chk = weight_ref.detach().clone().requires_grad_()
    output_layer = SimpleNamespace(weight=weight_chk, tp_group=None, sequence_parallel=False)
    config = SimpleNamespace(lm_head_chunk_size=16, deterministic_mode=False)
    loss_chk = chunked_lm_head_output_processor(
        hidden_states=hidden_chk,
        output_layer=output_layer,
        output_weight=None,
        labels=labels,
        compute_language_model_loss=_ce_loss,
        scale_logits=lambda t: t,
        config=config,
        loss_mask=loss_mask,
    )
    loss_chk.backward(grad_out)
    torch.testing.assert_close(loss_chk, loss_ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(hidden_chk.grad, hidden_ref.grad, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(weight_chk.grad, weight_ref.grad, atol=1e-5, rtol=1e-5)


def test_chunked_lm_head_tied_output_weight_and_fp16_loss_dtype():
    """Supports explicit tied output_weight and preserves compute_language_model_loss dtype."""
    _run_parity(
        device="cpu",
        dtype=torch.float32,
        s=33,
        b=2,
        h=24,
        v=48,
        chunk_size=16,
        use_1pass=False,
        use_output_weight=True,
        compute_loss_fn=_ce_loss_fp16,
    )


@pytest.mark.parametrize("use_1pass", [False, True], ids=("two_pass", "one_pass"))
def test_chunked_lm_head_direct_main_grad_accumulation(use_1pass):
    """gradient_accumulation_fusion=True accumulates FP32 wgrad directly into weight.main_grad."""
    torch.manual_seed(23)
    s, b, h, v = 35, 2, 24, 48
    weight_ref = (torch.randn(v, h, dtype=torch.bfloat16) * 0.05).requires_grad_()
    weight_chk = weight_ref.detach().clone().requires_grad_()
    weight_chk.main_grad = torch.zeros(v, h, dtype=torch.float32)
    weight_chk.grad_added_to_main_grad = False

    expected_main_grad = torch.zeros(v, h, dtype=torch.float32)
    output_layer = SimpleNamespace(weight=weight_chk, tp_group=None, sequence_parallel=False)
    config = SimpleNamespace(
        lm_head_chunk_size=16,
        lm_head_fuse_loss_mask=use_1pass,
        deterministic_mode=False,
        pipeline_model_parallel_size=1,
        gradient_accumulation_fusion=True,
    )

    for _ in range(2):
        hidden_ref = torch.randn(s, b, h, dtype=torch.bfloat16, requires_grad=True)
        labels = torch.randint(0, v, (b, s), dtype=torch.long)
        loss_mask = (torch.rand(b, s) > 0.25).to(torch.float32)
        grad_out = (
            loss_mask * (1.0 / loss_mask.sum().clamp_min(1.0)) if use_1pass else torch.randn(b, s)
        )
        weight_ref.grad = None
        _ce_loss(labels, F.linear(hidden_ref, weight_ref)).backward(grad_out)
        expected_main_grad.add_(weight_ref.grad.float())

        hidden_chk = hidden_ref.detach().clone().requires_grad_()
        loss_chk = chunked_lm_head_output_processor(
            hidden_states=hidden_chk,
            output_layer=output_layer,
            output_weight=None,
            labels=labels,
            compute_language_model_loss=_ce_loss,
            scale_logits=lambda t: t,
            config=config,
            loss_mask=loss_mask if use_1pass else None,
        )
        loss_chk.backward(grad_out)
        assert weight_chk.grad is None
        assert weight_chk.grad_added_to_main_grad is True
        torch.testing.assert_close(hidden_chk.grad, hidden_ref.grad, atol=2e-2, rtol=2e-2)

    torch.testing.assert_close(weight_chk.main_grad, expected_main_grad, atol=3e-2, rtol=3e-2)


@pytest.mark.parametrize("guard_attr", ["zero_out_wgrad", "__fsdp_param__"])
def test_chunked_lm_head_main_grad_guards_fall_back_to_weight_grad(guard_attr):
    """zero_out_wgrad=True and __fsdp_param__ disable direct main_grad accumulation."""
    torch.manual_seed(29)
    s, b, h, v = 32, 1, 16, 32
    hidden = torch.randn(s, b, h, dtype=torch.float32, requires_grad=True)
    weight = (torch.randn(v, h, dtype=torch.float32) * 0.05).requires_grad_()
    weight.main_grad = torch.zeros(v, h, dtype=torch.float32)
    weight.grad_added_to_main_grad = False
    setattr(weight, guard_attr, True)
    labels = torch.randint(0, v, (b, s), dtype=torch.long)

    output_layer = SimpleNamespace(weight=weight, tp_group=None, sequence_parallel=False)
    config = SimpleNamespace(
        lm_head_chunk_size=16,
        lm_head_fuse_loss_mask=False,
        deterministic_mode=False,
        gradient_accumulation_fusion=True,
    )
    loss = chunked_lm_head_output_processor(
        hidden_states=hidden,
        output_layer=output_layer,
        output_weight=None,
        labels=labels,
        compute_language_model_loss=_ce_loss,
        scale_logits=lambda t: t,
        config=config,
    )
    loss.sum().backward()
    assert weight.grad is not None
    assert weight.grad_added_to_main_grad is False
    assert (weight.main_grad == 0).all()


def test_chunked_lm_head_record_wgrad_forward_observes_true_grad_mode(monkeypatch):
    """DistributedWeight.record_wgrad_forward() runs outside Function.forward with true grad mode."""
    recorded_grad_modes: list[bool] = []

    class _FakeDistWeight(torch.nn.Parameter):
        def record_wgrad_forward(self):
            recorded_grad_modes.append(torch.is_grad_enabled())

    weight = _FakeDistWeight(torch.randn(32, 16) * 0.05, requires_grad=True)
    hidden = torch.randn(32, 1, 16, requires_grad=True)
    labels = torch.randint(0, 32, (1, 32), dtype=torch.long)
    output_layer = SimpleNamespace(weight=weight, tp_group=None, sequence_parallel=False)
    config = SimpleNamespace(lm_head_chunk_size=16, lm_head_fuse_loss_mask=False)

    monkeypatch.setattr(chunked_lm_head, "is_distributed_weight", lambda w: w is weight)
    monkeypatch.setattr(chunked_lm_head, "materialize_weight_for_forward", lambda w: (w,))
    monkeypatch.setattr(chunked_lm_head, "materialize_weight_for_backward", lambda w: (w,))
    monkeypatch.setattr(chunked_lm_head, "weight_grad_dtype", lambda w, d: d)
    monkeypatch.setattr(chunked_lm_head, "finalize_weight_grads", lambda w, grads: grads)

    loss = chunked_lm_head_output_processor(
        hidden_states=hidden,
        output_layer=output_layer,
        output_weight=None,
        labels=labels,
        compute_language_model_loss=_ce_loss,
        scale_logits=lambda t: t,
        config=config,
    )
    assert recorded_grad_modes == [True]
    loss.sum().backward()
    assert weight.grad is not None

    with torch.no_grad():
        chunked_lm_head_output_processor(
            hidden_states=hidden.detach(),
            output_layer=output_layer,
            output_weight=None,
            labels=labels,
            compute_language_model_loss=_ce_loss,
            scale_logits=lambda t: t,
            config=config,
        )
    assert recorded_grad_modes == [True, False]


@pytest.mark.parametrize("sequence_parallel", [False, True], ids=("tp_no_sp", "tp_sp"))
def test_chunked_lm_head_tp_communication_dispatch(monkeypatch, sequence_parallel):
    """TP > 1 routes through gather_from_sequence_parallel_region (SP) or copy_to_tp (non-SP)."""
    tp_size = 2
    calls = []
    monkeypatch.setattr(chunked_lm_head, "get_pg_size", lambda pg: tp_size)

    def _fake_gather(x, tensor_parallel_output_grad=True, group=None):
        calls.append(("gather", tensor_parallel_output_grad, group))
        return torch.cat([x, x], dim=0)

    def _fake_copy(x, group=None):
        calls.append(("copy", group))
        return x

    monkeypatch.setattr(chunked_lm_head, "gather_from_sequence_parallel_region", _fake_gather)
    monkeypatch.setattr(chunked_lm_head, "copy_to_tensor_model_parallel_region", _fake_copy)

    seq_full, b, h, v = 32, 2, 16, 32
    s_in = seq_full // tp_size if sequence_parallel else seq_full
    hidden = torch.randn(s_in, b, h, requires_grad=True)
    weight = (torch.randn(v, h) * 0.05).requires_grad_()
    labels = torch.randint(0, v, (b, seq_full), dtype=torch.long)
    fake_group = object()
    output_layer = SimpleNamespace(
        weight=weight, tp_group=fake_group, sequence_parallel=sequence_parallel
    )
    config = SimpleNamespace(lm_head_chunk_size=16, lm_head_fuse_loss_mask=False)

    loss = chunked_lm_head_output_processor(
        hidden_states=hidden,
        output_layer=output_layer,
        output_weight=None,
        labels=labels,
        compute_language_model_loss=_ce_loss,
        scale_logits=lambda t: t,
        config=config,
    )
    loss.sum().backward()
    assert loss.shape == (b, seq_full)
    if sequence_parallel:
        assert calls == [("gather", True, fake_group)]
    else:
        assert calls == [("copy", fake_group)]


@pytest.mark.parametrize("device", ["cpu"])
def test_chunked_lm_head_one_pass_all_zero_mask_produces_zero_grads(device):
    """All-zero loss_mask yields finite zero gradients without NaN in 1-pass mode."""
    torch.manual_seed(11)
    s, b, h, v = 64, 1, 32, 64
    hidden = torch.randn(s, b, h, device=device, dtype=torch.float32, requires_grad=True)
    weight = (torch.randn(v, h, device=device, dtype=torch.float32) * 0.05).requires_grad_()
    labels = torch.randint(0, v, (b, s), device=device, dtype=torch.long)
    loss_mask = torch.zeros(b, s, device=device, dtype=torch.float32)

    output_layer = SimpleNamespace(weight=weight, tp_group=None, sequence_parallel=False)
    config = SimpleNamespace(
        lm_head_chunk_size=32,
        lm_head_fuse_loss_mask=True,
        deterministic_mode=False,
        pipeline_model_parallel_size=1,
    )
    loss = chunked_lm_head_output_processor(
        hidden_states=hidden,
        output_layer=output_layer,
        output_weight=None,
        labels=labels,
        compute_language_model_loss=_ce_loss,
        scale_logits=lambda t: t,
        config=config,
        loss_mask=loss_mask,
    )
    (loss * loss_mask).sum().backward()
    assert torch.isfinite(hidden.grad).all() and (hidden.grad == 0).all()
    assert torch.isfinite(weight.grad).all() and (weight.grad == 0).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_chunked_lm_head_one_pass_all_zero_mask_cuda_bf16():
    """All-zero loss_mask yields finite zero gradients without NaN in BF16 CUDA 1-pass mode."""
    torch.manual_seed(11)
    s, b, h, v = 64, 1, 32, 64
    hidden = torch.randn(s, b, h, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    weight = (torch.randn(v, h, device="cuda", dtype=torch.bfloat16) * 0.05).requires_grad_()
    labels = torch.randint(0, v, (b, s), device="cuda", dtype=torch.long)
    loss_mask = torch.zeros(b, s, device="cuda", dtype=torch.float32)

    output_layer = SimpleNamespace(weight=weight, tp_group=None, sequence_parallel=False)
    config = SimpleNamespace(
        lm_head_chunk_size=32,
        lm_head_fuse_loss_mask=True,
        deterministic_mode=False,
        pipeline_model_parallel_size=1,
    )
    loss = chunked_lm_head_output_processor(
        hidden_states=hidden,
        output_layer=output_layer,
        output_weight=None,
        labels=labels,
        compute_language_model_loss=_ce_loss,
        scale_logits=lambda t: t,
        config=config,
        loss_mask=loss_mask,
    )
    (loss * loss_mask).sum().backward()
    assert torch.isfinite(hidden.grad).all() and (hidden.grad == 0).all()
    assert torch.isfinite(weight.grad).all() and (weight.grad == 0).all()


def test_chunked_lm_head_output_processor_validation_errors():
    """Direct calls to chunked_lm_head_output_processor reject unsupported inputs with ValueError."""
    s, b, h, v = 32, 2, 16, 32
    hidden = torch.randn(s, b, h, dtype=torch.float32)
    weight = torch.randn(v, h, dtype=torch.float32)
    labels = torch.randint(0, v, (b, s), dtype=torch.long)
    base_layer = SimpleNamespace(
        weight=weight, bias=None, gather_output=False, tp_group=None, sequence_parallel=False
    )
    base_cfg = SimpleNamespace(lm_head_chunk_size=16)

    def _call(**overrides):
        kwargs = dict(
            hidden_states=hidden,
            output_layer=base_layer,
            output_weight=None,
            labels=labels,
            compute_language_model_loss=_ce_loss,
            scale_logits=lambda t: t,
            config=base_cfg,
        )
        kwargs.update(overrides)
        return chunked_lm_head_output_processor(**kwargs)

    with pytest.raises(ValueError, match="labels"):
        _call(labels=None)

    with pytest.raises(ValueError, match="weight"):
        _call(
            output_layer=SimpleNamespace(
                weight=None, bias=None, gather_output=False, tp_group=None, sequence_parallel=False
            )
        )

    with pytest.raises(ValueError, match="bias"):
        _call(
            output_layer=SimpleNamespace(
                weight=weight,
                bias=torch.zeros(v),
                gather_output=False,
                tp_group=None,
                sequence_parallel=False,
            )
        )

    with pytest.raises(ValueError, match="gather_output"):
        _call(
            output_layer=SimpleNamespace(
                weight=weight, bias=None, gather_output=True, tp_group=None, sequence_parallel=False
            )
        )

    with pytest.raises(ValueError, match="gather_output"):
        _call(runtime_gather_output=True)

    with pytest.raises(ValueError, match="output_dtype"):
        _call(
            output_layer=SimpleNamespace(
                weight=weight.bfloat16(),
                bias=None,
                gather_output=False,
                output_dtype=torch.float32,
                tp_group=None,
                sequence_parallel=False,
            ),
            hidden_states=hidden.bfloat16(),
        )

    with pytest.raises(ValueError, match="lm_head_chunk_size"):
        _call(config=SimpleNamespace(lm_head_chunk_size=0))

    with pytest.raises(ValueError, match="2D labels"):
        _call(labels=labels.reshape(-1))

    with pytest.raises(ValueError, match="labels shape"):
        _call(labels=torch.randint(0, v, (b, s - 4), dtype=torch.long))

    with pytest.raises(ValueError, match="dtype"):
        _call(hidden_states=hidden.bfloat16())


@pytest.mark.parametrize(
    "case,expected_enabled",
    [
        ("train_valid", True),
        ("eval_valid", True),
        ("labels_none", False),
        ("labels_1d", False),
        ("seq_le_chunk", False),
        ("bias_present", False),
        ("gather_output_true", False),
        ("runtime_gather_true", False),
        ("runtime_gather_false_overrides_layer", True),
        ("output_dtype_fp32_mismatch", False),
        ("defer_embedding_wgrad", False),
        ("custom_output_processor", False),
    ],
)
def test_qwen4_exp_hybrid_model_forward_dispatch_guards(monkeypatch, case, expected_enabled):
    """Qwen4ExpHybridModel.forward attaches chunked_lm_head_output_processor only when safe."""
    captured = {}
    sentinel_processor = object()

    def _fake_super_forward(self, **kwargs):
        captured["output_processor"] = kwargs.get("output_processor")
        return torch.zeros(1)

    monkeypatch.setattr(HybridModel, "forward", _fake_super_forward)

    model = Qwen4ExpHybridModel.__new__(Qwen4ExpHybridModel)
    torch.nn.Module.__init__(model)
    model.config = SimpleNamespace(
        ple_layer_ids=None,
        sequence_parallel=False,
        mhc_num_residual_streams=1,
        lm_head_chunk_size=16,
        params_dtype=torch.bfloat16,
        defer_embedding_wgrad_compute=(case == "defer_embedding_wgrad"),
    )
    model.post_process = True
    model.rotary_pos_emb = None
    model.output_layer = SimpleNamespace(
        bias=torch.zeros(32) if case == "bias_present" else None,
        gather_output=(case in ("gather_output_true", "runtime_gather_false_overrides_layer")),
        output_dtype=torch.float32 if case == "output_dtype_fp32_mismatch" else None,
    )
    model.train(case != "eval_valid")

    seq_len = 16 if case == "seq_le_chunk" else 32
    decoder_input = torch.zeros(seq_len, 2, 16)
    if case == "labels_none":
        labels = None
    elif case == "labels_1d":
        labels = torch.zeros(seq_len, dtype=torch.long)
    else:
        labels = torch.zeros(2, seq_len, dtype=torch.long)

    runtime_gather_output = None
    if case == "runtime_gather_true":
        runtime_gather_output = True
    elif case == "runtime_gather_false_overrides_layer":
        runtime_gather_output = False

    model.forward(
        input_ids=torch.zeros(2, seq_len, dtype=torch.long),
        position_ids=torch.zeros(2, seq_len, dtype=torch.long),
        attention_mask=None,
        decoder_input=decoder_input,
        labels=labels,
        runtime_gather_output=runtime_gather_output,
        output_processor=sentinel_processor if case == "custom_output_processor" else None,
    )

    if case == "custom_output_processor":
        assert captured["output_processor"] is sentinel_processor
    elif expected_enabled:
        assert captured["output_processor"] is chunked_lm_head_output_processor
    else:
        assert captured["output_processor"] is None


def test_chunked_lm_head_config_validation():
    """lm_head_chunk_size must be positive or None and lm_head_fuse_loss_mask defaults False."""
    base = _base_transformer_kwargs()
    cfg = Qwen4ExpModelConfig(
        transformer=Qwen4ExpTransformerConfig(**base, lm_head_chunk_size=4096),
        vocab_size=1024,
        seq_length=128,
    )
    cfg.finalize()
    assert cfg.lm_head_chunk_size == 4096
    assert cfg.lm_head_fuse_loss_mask is False

    with pytest.raises(ValueError, match="lm_head_chunk_size"):
        Qwen4ExpModelConfig(
            transformer=Qwen4ExpTransformerConfig(**base, lm_head_chunk_size=0),
            vocab_size=1024,
            seq_length=128,
        ).finalize()
