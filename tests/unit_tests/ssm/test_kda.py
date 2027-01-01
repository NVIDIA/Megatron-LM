# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import os
from dataclasses import fields
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from megatron.core import parallel_state
from megatron.core.fp8_utils import get_fp8_context, is_float8tensor
from megatron.core.models.common.embeddings.rope_utils import (
    get_pos_emb_on_this_cp_rank as get_tensor_on_this_cp_rank,
)
from megatron.core.models.hybrid.hybrid_layer_specs import hybrid_stack_spec
from megatron.core.models.hybrid.layers.utils import Symbols, create_layer_config
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.ssm.gated_delta_net import HAVE_FLA_GDN2, HAVE_FLA_KDA, KimiDeltaAttention
from megatron.core.ssm.gated_delta_net import kda as kda_module
from megatron.core.ssm.gated_delta_net.common import _kda_fp8_disabled
from megatron.core.ssm.gdn_layer_config import GDNLayerConfig
from megatron.core.ssm.kda_layer_config import KDALayerConfig
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer import TransformerConfig
from megatron.core.transformer.module import Float16Module
from tests.unit_tests.test_utilities import Utils
from tests.unit_tests.transformer.test_attention import _test_parallel_attention_correctness
from tests.unit_tests.transformer.test_multi_latent_attention import (
    make_test_packed_seq_params,
    make_test_packed_seq_params_with_padding,
)

os.environ.update({"NCCL_NVLS_ENABLE": "0"})
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

_KDA_INPUT_GRAD_ATOL = 3.2e-2
_KDA_INPUT_GRAD_RELATIVE_L2 = 5e-3


def _make_config(
    tp_size: int = 1,
    cp_size: int = 1,
    sequence_parallel: bool = False,
    params_dtype: torch.dtype = torch.bfloat16,
    linear_cp_mode: str = "headwise",
    two_stage_gates: bool = False,
    **overrides,
) -> KDALayerConfig:
    settings = dict(
        hidden_size=128,
        num_layers=1,
        num_attention_heads=4,
        num_query_groups=4,
        kv_channels=32,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_num_key_heads=4,
        linear_num_value_heads=4,
        kda_two_stage_gates=two_stage_gates,
        kda_safe_gate=True,
        kda_lower_bound=-5.0,
        normalization="RMSNorm",
        activation_func=F.silu,
        add_bias_linear=False,
        bf16=params_dtype == torch.bfloat16,
        params_dtype=params_dtype,
        use_cpu_initialization=True,
        tensor_model_parallel_size=tp_size,
        context_parallel_size=cp_size,
        sequence_parallel=sequence_parallel,
        linear_cp_mode=linear_cp_mode,
        experimental_attention_variant="kda",
        is_hybrid_model=True,
        transformer_impl="transformer_engine",
    )
    settings.update(overrides)
    return KDALayerConfig(**settings)


def _build_kda(config: KDALayerConfig) -> KimiDeltaAttention:
    spec = hybrid_stack_spec.submodules.kda_layer.submodules.self_attention
    return KimiDeltaAttention(
        config,
        submodules=spec.submodules,
        layer_number=1,
        conv_init=1.0,
        pg_collection=ProcessGroupCollection(
            tp=parallel_state.get_tensor_model_parallel_group(),
            cp=parallel_state.get_context_parallel_group(),
        ),
    ).cuda()


def test_kda_rejects_invalid_packed_boundaries():
    q = torch.tensor([0, 8, 16], dtype=torch.int32)
    KimiDeltaAttention._validate_packed_cu_seqlens(q, q.clone())

    with pytest.raises(ValueError, match="cu_seqlens_q to equal cu_seqlens_kv"):
        KimiDeltaAttention._validate_packed_cu_seqlens(
            q, torch.tensor([0, 7, 16], dtype=torch.int32)
        )
    with pytest.raises(ValueError, match="at least one sequence in both Q and KV"):
        empty = torch.tensor([0], dtype=torch.int32)
        KimiDeltaAttention._validate_packed_cu_seqlens(empty, empty.clone())


@pytest.mark.parametrize("field", ["linear_key_head_dim", "linear_value_head_dim"])
def test_kda_config_rejects_missing_dimensions(field):
    with pytest.raises(ValueError, match=f"{field} must be positive"):
        _make_config(**{field: None})


def test_kda_config_rejects_headwise_cp_misalignment():
    with pytest.raises(ValueError, match=r"divisible by TP\*CP"):
        _make_config(cp_size=2, linear_num_key_heads=3, linear_num_value_heads=3)


def test_kda_config_rejects_deterministic_chunkwise_cp():
    with pytest.raises(ValueError, match="incompatible with deterministic_mode"):
        _make_config(
            cp_size=2,
            linear_cp_mode="chunkwise",
            linear_cp_layout="contiguous",
            deterministic_mode=True,
        )


@pytest.mark.parametrize("alignment", [0, -4])
def test_kda_config_rejects_nonpositive_conv_padding_alignment(alignment):
    with pytest.raises(ValueError, match="gdn_conv_pad_alignment must be positive"):
        _make_config(gdn_conv_pad_alignment=alignment)


@pytest.mark.parametrize("lower_bound", [None, 0.0, -6.0])
def test_kda_config_rejects_invalid_safe_gate_lower_bound(lower_bound):
    with pytest.raises(ValueError, match="kda_lower_bound"):
        _make_config(kda_safe_gate=True, kda_lower_bound=lower_bound)


@pytest.mark.internal
@pytest.mark.skipif(not HAVE_FLA_KDA, reason="FLA with KDA support is not installed.")
@pytest.mark.parametrize("two_stage_gates", [False, True])
def test_kda_forward_backward(two_stage_gates):
    Utils.initialize_distributed()
    Utils.initialize_model_parallel(
        tensor_model_parallel_size=1, pipeline_model_parallel_size=1, context_parallel_size=1
    )
    try:
        model_parallel_cuda_manual_seed(123)
        config = _make_config(two_stage_gates=two_stage_gates)
        kda = _build_kda(config)
        expected_splits = ["query", "key", "value"]
        if not two_stage_gates:
            expected_splits += ["g", "gate"]
        assert kda.in_proj_split_names == expected_splits
        assert kda.A_log.dtype == torch.float32
        assert kda.dt_bias.dtype == torch.float32
        assert getattr(kda.A_log, "keep_in_fp32", False)
        assert getattr(kda.dt_bias, "keep_in_fp32", False)
        # out_norm is shared by every value head while TP splits the heads, so its
        # gradients must be tagged for a TP sum in finalize_model_grads.
        norm_params = list(kda.out_norm.parameters())
        assert norm_params, "out_norm should have at least one parameter"
        for param in norm_params:
            assert getattr(param, "sum_gradients_across_tp_domain", False)

        hidden_states = torch.randn(
            (32, 2, config.hidden_size),
            device=torch.cuda.current_device(),
            dtype=torch.bfloat16,
            requires_grad=True,
        )
        output, bias = kda(hidden_states)
        assert bias is None
        assert output.shape == hidden_states.shape
        assert output.dtype == hidden_states.dtype
        output.float().square().mean().backward()
        assert hidden_states.grad is not None
        assert torch.isfinite(hidden_states.grad).all()
        for name, parameter in kda.named_parameters():
            assert parameter.grad is not None, f"missing gradient in {name}"
            assert torch.isfinite(parameter.grad).all(), f"non-finite gradient in {name}"
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.internal
@pytest.mark.skipif(not HAVE_FLA_KDA, reason="FLA with KDA support is not installed.")
def test_kda_gate_parameters_remain_fp32_after_model_cast():
    Utils.initialize_model_parallel(1, 1)
    try:
        model_parallel_cuda_manual_seed(123)
        config = _make_config(params_dtype=torch.float32)
        kda = _build_kda(config)
        config.bf16 = True
        wrapped = Float16Module(config=config, module=kda)
        assert wrapped.module.in_proj.weight.dtype == torch.bfloat16
        assert wrapped.module.beta_proj.weight.dtype == torch.bfloat16
        assert wrapped.module.A_log.dtype == torch.float32
        assert wrapped.module.dt_bias.dtype == torch.float32
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.internal
@pytest.mark.skipif(not HAVE_FLA_KDA, reason="FLA with KDA support is not installed.")
@pytest.mark.parametrize("two_stage_gates", [False, True])
def test_kda_packed_matches_unpacked_cp1(two_stage_gates):
    Utils.initialize_model_parallel(1, 1)
    try:
        model_parallel_cuda_manual_seed(321)
        kda = _build_kda(_make_config(two_stage_gates=two_stage_gates))
        unpacked = torch.randn(
            (16, 2, kda.config.hidden_size),
            device=torch.cuda.current_device(),
            dtype=torch.bfloat16,
        )
        packed = unpacked.transpose(0, 1).contiguous().reshape(-1, 1, kda.config.hidden_size)
        packed_seq_params = make_test_packed_seq_params(cu_seqlens=[0, 16, 32])

        unpacked_output, _ = kda(unpacked)
        packed_output, _ = kda(packed, packed_seq_params=packed_seq_params)
        torch.testing.assert_close(
            packed_output[:, 0],
            unpacked_output.transpose(0, 1).reshape(-1, kda.config.hidden_size),
            atol=5e-3,
            rtol=5e-3,
        )
    finally:
        Utils.destroy_model_parallel()


def _assert_bytes_equal(first: torch.Tensor, second: torch.Tensor) -> None:
    assert first.shape == second.shape
    assert first.dtype == second.dtype
    assert torch.equal(
        first.detach().contiguous().reshape(-1).view(torch.uint8),
        second.detach().contiguous().reshape(-1).view(torch.uint8),
    )


@pytest.mark.parametrize("with_bias", [False, True])
@pytest.mark.parametrize("dilation", [1, 2])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_causal_conv1d_packed_deterministic_matches_reference_and_replays(
    with_bias, dilation, dtype
):
    torch.manual_seed(1234)
    cu_seqlens = torch.tensor([0, 1, 5, 12, 23], dtype=torch.int32)
    seq_len = int(cu_seqlens[-1].item())
    channels = 12
    kernel_size = 4

    qkv = torch.randn((1, seq_len, channels), dtype=dtype)
    weight = torch.randn((channels, 1, kernel_size), dtype=dtype)
    bias = torch.randn((channels,), dtype=dtype) if with_bias else None
    grad_output = torch.randn((1, seq_len, channels), dtype=dtype)

    ref_qkv = qkv.detach().clone().requires_grad_(True)
    ref_weight = weight.detach().clone().requires_grad_(True)
    ref_bias = bias.detach().clone().requires_grad_(True) if with_bias else None
    pad_left = (kernel_size - 1) * dilation
    ref_segments = []
    for start, end in zip(cu_seqlens[:-1].tolist(), cu_seqlens[1:].tolist()):
        seg = ref_qkv[:, start:end, :].float().transpose(1, 2).contiguous()
        conv_seg = F.conv1d(
            input=seg,
            weight=ref_weight.float(),
            bias=ref_bias.float() if ref_bias is not None else None,
            stride=1,
            padding=pad_left,
            dilation=dilation,
            groups=channels,
        )[..., : end - start]
        ref_segments.append(F.silu(conv_seg).to(dtype).transpose(1, 2).contiguous())
    ref_out = torch.cat(ref_segments, dim=1)
    ref_inputs = (ref_qkv, ref_weight, ref_bias) if with_bias else (ref_qkv, ref_weight)
    ref_grads = torch.autograd.grad(ref_out, ref_inputs, grad_output)

    runs = []
    for _ in range(3):
        x = qkv.detach().clone().requires_grad_(True)
        w = weight.detach().clone().requires_grad_(True)
        b = bias.detach().clone().requires_grad_(True) if with_bias else None
        out = kda_module._causal_conv1d_packed_deterministic(
            qkv=x, weight=w, bias=b, cu_seqlens=cu_seqlens, act_fn=F.silu, dilation=dilation
        )
        inputs = (x, w, b) if with_bias else (x, w)
        grads = torch.autograd.grad(out, inputs, grad_output)
        runs.append((out.detach(), tuple(g.detach() for g in grads)))

    tol = dict(atol=1e-5, rtol=1e-5) if dtype == torch.float32 else dict(atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(runs[0][0], ref_out.detach(), **tol)
    for actual_grad, expected_grad in zip(runs[0][1], ref_grads):
        torch.testing.assert_close(actual_grad, expected_grad, **tol)

    for out, grads in runs[1:]:
        _assert_bytes_equal(out, runs[0][0])
        for grad, ref_replay_grad in zip(grads, runs[0][1]):
            _assert_bytes_equal(grad, ref_replay_grad)


@pytest.mark.parametrize("dilation", [1, 2])
def test_causal_conv1d_packed_deterministic_isolates_documents(dilation):
    torch.manual_seed(4321)
    cu_seqlens = torch.tensor([0, 5, 11, 18], dtype=torch.int32)
    seq_len = int(cu_seqlens[-1].item())
    channels = 8
    kernel_size = 4

    qkv = torch.randn((1, seq_len, channels), dtype=torch.float32)
    weight = torch.randn((channels, 1, kernel_size), dtype=torch.float32)
    bias = torch.randn((channels,), dtype=torch.float32)

    base_out = kda_module._causal_conv1d_packed_deterministic(
        qkv=qkv, weight=weight, bias=bias, cu_seqlens=cu_seqlens, act_fn=F.silu, dilation=dilation
    )

    perturbed_doc0 = qkv.clone()
    perturbed_doc0[:, :5, :] += 100.0
    out_doc0 = kda_module._causal_conv1d_packed_deterministic(
        qkv=perturbed_doc0,
        weight=weight,
        bias=bias,
        cu_seqlens=cu_seqlens,
        act_fn=F.silu,
        dilation=dilation,
    )
    assert torch.equal(out_doc0[:, 5:, :], base_out[:, 5:, :])

    perturbed_doc1 = qkv.clone()
    perturbed_doc1[:, 5:11, :] -= 50.0
    out_doc1 = kda_module._causal_conv1d_packed_deterministic(
        qkv=perturbed_doc1,
        weight=weight,
        bias=bias,
        cu_seqlens=cu_seqlens,
        act_fn=F.silu,
        dilation=dilation,
    )
    assert torch.equal(out_doc1[:, :5, :], base_out[:, :5, :])
    assert torch.equal(out_doc1[:, 11:, :], base_out[:, 11:, :])

    grad_input = qkv.detach().clone().requires_grad_(True)
    out = kda_module._causal_conv1d_packed_deterministic(
        qkv=grad_input,
        weight=weight,
        bias=bias,
        cu_seqlens=cu_seqlens,
        act_fn=F.silu,
        dilation=dilation,
    )
    out[:, 5:11, :].sum().backward()
    assert torch.equal(grad_input.grad[:, :5, :], torch.zeros_like(grad_input.grad[:, :5, :]))
    assert torch.equal(grad_input.grad[:, 11:, :], torch.zeros_like(grad_input.grad[:, 11:, :]))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_causal_conv1d_packed_deterministic_handles_empty_sequence(dtype):
    qkv = torch.empty((1, 0, 8), dtype=dtype)
    weight = torch.randn((8, 1, 4), dtype=dtype)
    bias = torch.randn((8,), dtype=dtype)
    cu_seqlens = torch.tensor([0], dtype=torch.int32)

    out = kda_module._causal_conv1d_packed_deterministic(
        qkv=qkv, weight=weight, bias=bias, cu_seqlens=cu_seqlens, act_fn=F.silu, dilation=1
    )

    assert out.shape == (1, 0, 8)
    assert out.dtype == dtype
    assert out.is_contiguous()


@pytest.mark.parametrize("with_weight", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_rms_norm_gated_deterministic_matches_reference_and_replays(with_weight, dtype):
    torch.manual_seed(5678)
    eps = 1e-6
    x = torch.randn((24, 16), dtype=dtype)
    gate = torch.randn((24, 16), dtype=dtype)
    weight = torch.randn((16,), dtype=dtype) if with_weight else None
    grad_output = torch.randn((24, 16), dtype=dtype)

    ref_x = x.detach().clone().requires_grad_(True)
    ref_gate = gate.detach().clone().requires_grad_(True)
    ref_weight = weight.detach().clone().requires_grad_(True) if with_weight else None
    ref_x_f32 = ref_x.float()
    ref_norm = ref_x_f32 * torch.rsqrt(ref_x_f32.pow(2).mean(dim=-1, keepdim=True) + eps)
    if ref_weight is not None:
        ref_norm = ref_norm * ref_weight.float()
    ref_out = (ref_norm * torch.sigmoid(ref_gate.float())).to(dtype)
    ref_inputs = (ref_x, ref_gate, ref_weight) if with_weight else (ref_x, ref_gate)
    ref_grads = torch.autograd.grad(ref_out, ref_inputs, grad_output)

    runs = []
    for _ in range(3):
        x_in = x.detach().clone().requires_grad_(True)
        gate_in = gate.detach().clone().requires_grad_(True)
        w_in = weight.detach().clone().requires_grad_(True) if with_weight else None
        out = kda_module._rms_norm_gated_deterministic(x_in, gate_in, w_in, eps=eps)
        inputs = (x_in, gate_in, w_in) if with_weight else (x_in, gate_in)
        grads = torch.autograd.grad(out, inputs, grad_output)
        runs.append((out.detach(), tuple(g.detach() for g in grads)))

    tol = dict(atol=1e-5, rtol=1e-5) if dtype == torch.float32 else dict(atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(runs[0][0], ref_out.detach(), **tol)
    for actual_grad, expected_grad in zip(runs[0][1], ref_grads):
        torch.testing.assert_close(actual_grad, expected_grad, **tol)

    for out, grads in runs[1:]:
        _assert_bytes_equal(out, runs[0][0])
        for grad, ref_replay_grad in zip(grads, runs[0][1]):
            _assert_bytes_equal(grad, ref_replay_grad)


@pytest.mark.parametrize("deterministic_mode", [False, True])
@pytest.mark.parametrize("zero_centered_gamma", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_kda_apply_gated_norm_deterministic_dispatch(
    monkeypatch, deterministic_mode, zero_centered_gamma, dtype
):
    torch.manual_seed(9876)
    eps = 1e-6
    x = torch.randn((2, 3, 2, 8), dtype=dtype, requires_grad=True)
    gate = torch.randn((2, 3, 2, 8), dtype=dtype, requires_grad=True)
    weight = torch.randn((8,), dtype=dtype, requires_grad=True)
    calls = {"deterministic": 0, "fla": 0}
    seen = {}

    orig_det = kda_module._rms_norm_gated_deterministic

    def spy_det(x_arg, gate_arg, weight_arg, eps):
        calls["deterministic"] += 1
        seen["weight"] = weight_arg.detach().clone()
        seen["eps"] = eps
        return orig_det(x_arg, gate_arg, weight_arg, eps=eps)

    def fake_fla_rms_norm_gated(x_arg, gate_arg, weight_arg, bias, activation, eps):
        calls["fla"] += 1
        seen["weight"] = weight_arg.detach().clone()
        seen["bias"] = bias
        seen["activation"] = activation
        seen["eps"] = eps
        return orig_det(x_arg, gate_arg, weight_arg, eps=eps)

    monkeypatch.setattr(kda_module, "_rms_norm_gated_deterministic", spy_det)
    monkeypatch.setattr(kda_module, "rms_norm_gated", fake_fla_rms_norm_gated, raising=False)

    stub = SimpleNamespace(
        value_head_dim=8,
        two_stage_gates=True,
        out_norm=SimpleNamespace(weight=weight),
        config=SimpleNamespace(
            deterministic_mode=deterministic_mode,
            layernorm_zero_centered_gamma=zero_centered_gamma,
            layernorm_epsilon=eps,
        ),
    )
    apply_gated_norm = getattr(
        KimiDeltaAttention._apply_gated_norm, "__wrapped__", KimiDeltaAttention._apply_gated_norm
    )
    out = apply_gated_norm(stub, x, gate)

    expected_weight = weight.detach() + 1 if zero_centered_gamma else weight.detach()
    torch.testing.assert_close(seen["weight"], expected_weight, atol=0, rtol=0)
    assert seen["eps"] == eps
    if deterministic_mode:
        assert calls == {"deterministic": 1, "fla": 0}
    else:
        assert calls == {"deterministic": 0, "fla": 1}
        assert seen["bias"] is None
        assert seen["activation"] == "sigmoid"

    ref_x = x.detach().float().reshape(-1, 8)
    ref_norm = ref_x * torch.rsqrt(ref_x.pow(2).mean(dim=-1, keepdim=True) + eps)
    ref_out = (
        ref_norm * expected_weight.float() * torch.sigmoid(gate.detach().float().reshape(-1, 8))
    ).to(dtype)
    tol = dict(atol=1e-5, rtol=1e-5) if dtype == torch.float32 else dict(atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(out.detach(), ref_out, **tol)

    out.float().sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert gate.grad is not None and torch.isfinite(gate.grad).all()
    assert weight.grad is not None and torch.isfinite(weight.grad).all()


@pytest.mark.parametrize("deterministic_mode", [False, True])
def test_kda_packed_deterministic_conv_rejects_non_unit_stride(monkeypatch, deterministic_mode):
    if not deterministic_mode:
        monkeypatch.setattr(kda_module, "causal_conv1d", None)

    stub = SimpleNamespace(
        two_stage_gates=True,
        value_head_dim=4,
        qk_dim_local_tp=4,
        v_dim_local_tp=4,
        conv_bias=False,
        conv1d=SimpleNamespace(
            weight=torch.zeros((12, 1, 4), dtype=torch.float32),
            bias=None,
            stride=(2,),
            dilation=(1,),
        ),
        act_fn=F.silu,
        config=SimpleNamespace(deterministic_mode=deterministic_mode),
    )
    qkv = torch.zeros((8, 1, 12), dtype=torch.float32)
    beta = torch.zeros((8, 1, 1), dtype=torch.float32)
    raw_g = torch.zeros((8, 1, 4), dtype=torch.float32)
    gate = torch.zeros((8, 1, 4), dtype=torch.float32)
    cu_seqlens = torch.tensor([0, 4, 8], dtype=torch.int32)

    with pytest.raises(ValueError, match=r"requires stride=\(1,\)"):
        KimiDeltaAttention.pre_gated_delta_rule(
            stub,
            qkv,
            beta,
            batch=1,
            seq_len=8,
            cp_size_headwise=1,
            cp_group_headwise=None,
            cu_seqlens_q=cu_seqlens,
            raw_g=raw_g,
            gate=gate,
        )


@pytest.mark.internal
@pytest.mark.skipif(not HAVE_FLA_KDA, reason="FLA with KDA support is not installed.")
@pytest.mark.parametrize("deterministic_mode", [False, True])
@pytest.mark.parametrize("two_stage_gates", [False, True])
def test_kda_packed_convolution_deterministic_fallback(
    monkeypatch, deterministic_mode, two_stage_gates
):
    Utils.initialize_model_parallel(1, 1)
    try:
        model_parallel_cuda_manual_seed(321)
        kda = _build_kda(
            _make_config(deterministic_mode=deterministic_mode, two_stage_gates=two_stage_gates)
        )
        if not deterministic_mode:
            monkeypatch.setattr(kda_module, "causal_conv1d", None)

        fallback_calls = 0
        orig_packed_conv = kda_module._causal_conv1d_packed_deterministic

        def spy_packed_conv(*args, **kwargs):
            nonlocal fallback_calls
            fallback_calls += 1
            return orig_packed_conv(*args, **kwargs)

        monkeypatch.setattr(kda_module, "_causal_conv1d_packed_deterministic", spy_packed_conv)

        torch.manual_seed(321)
        hidden_states = torch.randn(
            (32, 1, kda.config.hidden_size),
            device=torch.cuda.current_device(),
            dtype=torch.bfloat16,
            requires_grad=True,
        )
        packed_seq_params = make_test_packed_seq_params(cu_seqlens=[0, 13, 32])
        packed_output, _ = kda(hidden_states, packed_seq_params=packed_seq_params)
        assert fallback_calls == 1
        assert packed_output.shape == hidden_states.shape
        assert torch.isfinite(packed_output).all()
        packed_output.float().square().mean().backward()
        assert hidden_states.grad is not None
        assert torch.isfinite(hidden_states.grad).all()

        with torch.no_grad():
            seg0_out, _ = kda(hidden_states[:13].detach())
            seg1_out, _ = kda(hidden_states[13:].detach())
            separate_output = torch.cat([seg0_out, seg1_out], dim=0)
            torch.testing.assert_close(
                packed_output.detach(), separate_output, atol=5e-3, rtol=5e-3
            )

            perturbed = hidden_states.detach().clone()
            perturbed[:13] += 10.0
            perturbed_output, _ = kda(perturbed, packed_seq_params=packed_seq_params)
            assert fallback_calls == 2
            torch.testing.assert_close(
                perturbed_output[13:], packed_output.detach()[13:], atol=5e-3, rtol=5e-3
            )

            unpacked_output, _ = kda(hidden_states.detach())
            assert torch.isfinite(unpacked_output).all()
            assert fallback_calls == 2
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.internal
@pytest.mark.skipif(not HAVE_FLA_KDA, reason="FLA with KDA support is not installed.")
@pytest.mark.parametrize("two_stage_gates", [False, True])
def test_kda_packed_deterministic_mode_replays_bit_exact(monkeypatch, two_stage_gates):
    Utils.initialize_model_parallel(1, 1)
    prior_det = torch.are_deterministic_algorithms_enabled()
    prior_warn = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
        model_parallel_cuda_manual_seed(321)
        kda = _build_kda(_make_config(deterministic_mode=True, two_stage_gates=two_stage_gates))

        calls = {"conv": 0, "norm": 0}
        orig_packed_conv = kda_module._causal_conv1d_packed_deterministic
        orig_det_norm = kda_module._rms_norm_gated_deterministic

        def spy_packed_conv(*args, **kwargs):
            calls["conv"] += 1
            return orig_packed_conv(*args, **kwargs)

        @torch.compiler.disable
        def spy_det_norm(*args, **kwargs):
            calls["norm"] += 1
            return orig_det_norm(*args, **kwargs)

        monkeypatch.setattr(kda_module, "_causal_conv1d_packed_deterministic", spy_packed_conv)
        monkeypatch.setattr(kda_module, "_rms_norm_gated_deterministic", spy_det_norm)
        if two_stage_gates:

            def forbid_fla_norm(*_args, **_kwargs):
                raise AssertionError("deterministic_mode must not call FLA rms_norm_gated")

            monkeypatch.setattr(kda_module, "rms_norm_gated", forbid_fla_norm, raising=False)

        torch.manual_seed(321)
        base_input = torch.randn(
            (32, 1, kda.config.hidden_size),
            device=torch.cuda.current_device(),
            dtype=torch.bfloat16,
        )
        grad_output = torch.randn_like(base_input)
        packed_seq_params = make_test_packed_seq_params(cu_seqlens=[0, 13, 32])

        def run_step():
            kda.zero_grad(set_to_none=True)
            x = base_input.detach().clone().requires_grad_(True)
            out, _ = kda(x, packed_seq_params=packed_seq_params)
            out.backward(grad_output)
            grads = {
                name: param.grad.detach().clone()
                for name, param in kda.named_parameters()
                if param.grad is not None
            }
            return out.detach().clone(), x.grad.detach().clone(), grads

        # Warm up kernel compilation and autotuning before checking replay bit-exactness.
        run_step()
        first_out, first_in_grad, first_param_grads = run_step()
        second_out, second_in_grad, second_param_grads = run_step()

        assert calls["conv"] == 3
        if two_stage_gates:
            assert calls["norm"] == 3
        assert torch.isfinite(first_out).all()
        assert torch.isfinite(first_in_grad).all()
        _assert_bytes_equal(first_out, second_out)
        _assert_bytes_equal(first_in_grad, second_in_grad)
        assert first_param_grads.keys() == second_param_grads.keys()
        for name in first_param_grads:
            assert torch.isfinite(first_param_grads[name]).all(), name
            _assert_bytes_equal(first_param_grads[name], second_param_grads[name])
    finally:
        torch.use_deterministic_algorithms(prior_det, warn_only=prior_warn)
        Utils.destroy_model_parallel()


@pytest.mark.internal
@pytest.mark.skipif(not HAVE_FLA_KDA, reason="FLA with KDA support is not installed.")
@pytest.mark.parametrize("two_stage_gates", [False, True])
@pytest.mark.parametrize("disable_fp8", [False, True])
def test_kda_fp8_parameter_initialization(two_stage_gates, disable_fp8):
    """KDA exclusions must preserve BF16 weights inside an enclosing FP8 init context."""
    Utils.initialize_model_parallel(1, 1)
    try:
        config = _make_config(
            two_stage_gates=two_stage_gates,
            linear_num_key_heads=16,
            linear_num_value_heads=16,
            fp8="hybrid",
            fp8_param=True,
            kda_disable_fp8=disable_fp8,
            use_cpu_initialization=False,
        )
        model_parallel_cuda_manual_seed(321)
        reference = _build_kda(config)
        model_parallel_cuda_manual_seed(321)
        with get_fp8_context(config, is_init=True):
            layer = _build_kda(config)

        projections = ["in_proj", "out_proj", "beta_proj"]
        if two_stage_gates:
            projections += ["f_a_proj", "f_b_proj", "g_a_proj", "g_b_proj"]
        for name in projections:
            weight = getattr(layer, name).weight
            assert is_float8tensor(weight) is (not disable_fp8), name
            if disable_fp8:
                assert weight.dtype == torch.bfloat16
                torch.testing.assert_close(weight, getattr(reference, name).weight, atol=0, rtol=0)
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.internal
@pytest.mark.skipif(not HAVE_FLA_KDA, reason="FLA with KDA support is not installed.")
@pytest.mark.parametrize("recompute_module", ["gdn_norm_out", "gdn"])
@pytest.mark.parametrize("two_stage_gates", [False, True])
def test_kda_selective_recompute(recompute_module, two_stage_gates):
    Utils.initialize_model_parallel(1, 1)
    try:

        def run(module, hidden_states):
            output, _ = module(hidden_states)
            output.float().sum().backward()
            grads = {
                name: parameter.grad.detach().clone()
                for name, parameter in module.named_parameters()
                if parameter.grad is not None
            }
            return output.detach(), hidden_states.grad.detach().clone(), grads

        base_config = _make_config(two_stage_gates=two_stage_gates)
        recompute_config = _make_config(
            two_stage_gates=two_stage_gates,
            recompute_granularity="selective",
            recompute_modules=[recompute_module],
        )

        model_parallel_cuda_manual_seed(42)
        base_kda = _build_kda(base_config)
        model_parallel_cuda_manual_seed(42)
        recompute_kda = _build_kda(recompute_config)
        recompute_kda.load_state_dict(base_kda.state_dict())

        torch.manual_seed(42)
        hidden_states = torch.randn(
            (64, 2, base_config.hidden_size),
            device=torch.cuda.current_device(),
            dtype=torch.bfloat16,
        )
        base_input = hidden_states.detach().clone().requires_grad_(True)
        recompute_input = hidden_states.detach().clone().requires_grad_(True)

        base_output, base_input_grad, base_grads = run(base_kda, base_input)
        recompute_output, recompute_input_grad, recompute_grads = run(
            recompute_kda, recompute_input
        )

        assert base_kda.recompute_norm_out is False
        assert base_kda.recompute_gdn is False
        assert base_kda.norm_out_checkpoint is None
        assert recompute_kda.recompute_norm_out is (recompute_module == "gdn_norm_out")
        assert recompute_kda.recompute_gdn is (recompute_module == "gdn")
        assert (recompute_kda.norm_out_checkpoint is not None) is (
            recompute_module == "gdn_norm_out"
        )
        # The checkpointed forward runs the fused BF16 recurrence under no_grad, which can
        # select a different reduction path from the eager forward.  Keep this to one BF16
        # BF16 ULPs grow with the exponent; allow one ULP across the normal output range
        # while still checking that recomputation preserves the result and input gradient.
        recompute_tolerance = dict(atol=2e-3, rtol=1e-2)
        torch.testing.assert_close(recompute_output, base_output, **recompute_tolerance)
        torch.testing.assert_close(recompute_input_grad, base_input_grad, **recompute_tolerance)
        assert recompute_grads.keys() == base_grads.keys()
        for name in base_grads:
            # Recomputed BF16 kernels can choose a different reduction order. Keep output and
            # input-gradient checks bitwise while allowing only BF16-scale parameter-gradient
            # rounding.
            torch.testing.assert_close(
                recompute_grads[name],
                base_grads[name],
                atol=2e-4,
                rtol=5e-3,
                msg=f"Selective recompute gradient mismatch for {name}",
            )
    finally:
        Utils.destroy_model_parallel()


# Under a custom recipe, GDN recompute reproduces the non-recompute results bit for bit on
# B200; replaying the projections without the recipe shifts gradients by several percent.
_KDA_RECOMPUTE_REL_L2_TOL = 1e-3


@pytest.mark.internal
@pytest.mark.skipif(not HAVE_FLA_KDA, reason="FLA with KDA support is not installed.")
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_kda_gdn_recompute_replays_custom_recipe():
    """Selective GDN recompute must replay the projections under the forward's custom recipe.

    With only ``custom_recipe`` set, ``config.fp8`` and ``config.fp4`` are unset. If the
    recompute path selected ``tensor_parallel.checkpoint`` from those flags, backward would
    replay the projections without the recipe and differ from the non-recompute gradients.
    """
    from megatron.core.quantization.context import get_quantization_context
    from tests.unit_tests.test_custom_recipe import TEST_FACTORY_PATH, _skip_unless_fp8_available

    _skip_unless_fp8_available()
    Utils.initialize_model_parallel(1, 1)
    try:
        # FP8 GEMMs need dimensions divisible by 16; beta_proj's width is the key-head count.
        quantizable = dict(
            custom_recipe=TEST_FACTORY_PATH,
            num_attention_heads=16,
            num_query_groups=16,
            linear_num_key_heads=16,
            linear_num_value_heads=16,
        )
        base_config = _make_config(**quantizable)
        recompute_config = _make_config(
            **quantizable, recompute_granularity="selective", recompute_modules=["gdn"]
        )

        def run(module, config, hidden_states):
            # KDA's enclosing layer supplies the forward quantization context.
            with get_quantization_context(config):
                output, _ = module(hidden_states)
            output.float().sum().backward()
            grads = {
                name: parameter.grad.detach().clone()
                for name, parameter in module.named_parameters()
                if parameter.grad is not None
            }
            return output.detach(), hidden_states.grad.detach().clone(), grads

        model_parallel_cuda_manual_seed(42)
        base_kda = _build_kda(base_config)
        model_parallel_cuda_manual_seed(42)
        recompute_kda = _build_kda(recompute_config)
        recompute_kda.load_state_dict(base_kda.state_dict())
        assert recompute_kda.recompute_gdn is True

        torch.manual_seed(42)
        hidden_states = torch.randn(
            (64, 2, base_config.hidden_size),
            device=torch.cuda.current_device(),
            dtype=torch.bfloat16,
        )
        base_output, base_input_grad, base_grads = run(
            base_kda, base_config, hidden_states.detach().clone().requires_grad_(True)
        )
        recompute_output, recompute_input_grad, recompute_grads = run(
            recompute_kda, recompute_config, hidden_states.detach().clone().requires_grad_(True)
        )

        # Recompute may only change kernel and reduction order. Replaying without the recipe
        # changes the projections, and with them every gradient that flows through them.
        def rel_l2(actual, expected):
            return ((actual.float() - expected.float()).norm() / expected.float().norm()).item()

        errors = {"output": rel_l2(recompute_output, base_output)}
        errors["input_grad"] = rel_l2(recompute_input_grad, base_input_grad)
        assert recompute_grads.keys() == base_grads.keys()
        for name in base_grads:
            errors[name] = rel_l2(recompute_grads[name], base_grads[name])
        mismatched = {name: err for name, err in errors.items() if err > _KDA_RECOMPUTE_REL_L2_TOL}
        assert not mismatched, f"GDN recompute changed results under a custom recipe: {mismatched}"
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.internal
@pytest.mark.skipif(not HAVE_FLA_KDA, reason="FLA with KDA support is not installed.")
@pytest.mark.parametrize("two_stage_gates", [False, True])
@pytest.mark.skipif(Utils.world_size < 2, reason="Requires two GPUs.")
def test_kda_cp2_packed_with_physical_padding_matches_cp1(two_stage_gates):
    """Match CP2 packed KDA against CP1 when physical and actual boundaries differ."""

    sequence_length = 32
    micro_batch_size = 4
    Utils.initialize_model_parallel(
        tensor_model_parallel_size=1, pipeline_model_parallel_size=1, context_parallel_size=1
    )
    try:
        packed_seq_params = make_test_packed_seq_params_with_padding(
            cu_seqlens=[0, 30, 60, 90, 120], cu_seqlens_padded=[0, 32, 64, 96, 128]
        )
        torch.manual_seed(2026)
        hidden_states_sbhd = torch.rand(
            (sequence_length, micro_batch_size, 128),
            device=torch.cuda.current_device(),
            dtype=torch.bfloat16,
        )
        model_parallel_cuda_manual_seed(2026)
        reference_kda = _build_kda(_make_config(cp_size=1, two_stage_gates=two_stage_gates))
        reference_state = {
            name: tensor.detach().clone() for name, tensor in reference_kda.state_dict().items()
        }
        reference_input = (
            hidden_states_sbhd.transpose(0, 1)
            .contiguous()
            .view(-1, 1, hidden_states_sbhd.shape[-1])
            .requires_grad_(True)
        )
        reference_output, reference_bias = reference_kda(
            reference_input, packed_seq_params=packed_seq_params
        )
        assert reference_bias is None
        reference_output.float().sum().backward()
        reference_output_sbhd = (
            reference_output.detach()
            .view(micro_batch_size, sequence_length, -1)
            .transpose(0, 1)
            .contiguous()
        )
        reference_input_grad_sbhd = (
            reference_input.grad.detach()
            .view(micro_batch_size, sequence_length, -1)
            .transpose(0, 1)
            .contiguous()
        )
    finally:
        Utils.destroy_model_parallel()

    Utils.initialize_model_parallel(
        tensor_model_parallel_size=1, pipeline_model_parallel_size=1, context_parallel_size=2
    )
    try:
        model_parallel_cuda_manual_seed(2026)
        parallel_kda = _build_kda(_make_config(cp_size=2, two_stage_gates=two_stage_gates))
        parallel_kda.load_state_dict(reference_state)
        cp_group = parallel_state.get_context_parallel_group()

        def get_packed_tensor_on_this_cp_rank(tensor):
            local_tensor = get_tensor_on_this_cp_rank(tensor, 0, cp_group)
            return local_tensor.transpose(0, 1).contiguous().view(-1, 1, tensor.shape[-1])

        parallel_input = get_packed_tensor_on_this_cp_rank(hidden_states_sbhd)
        parallel_input = parallel_input.detach().requires_grad_(True)
        parallel_output, parallel_bias = parallel_kda(
            parallel_input, packed_seq_params=packed_seq_params
        )
        assert parallel_bias is None
        parallel_output.float().sum().backward()

        expected_output = get_packed_tensor_on_this_cp_rank(reference_output_sbhd)
        expected_input_grad = get_packed_tensor_on_this_cp_rank(reference_input_grad_sbhd)
        torch.testing.assert_close(parallel_output, expected_output, atol=1e-2, rtol=1e-2)
        grad_diff = (parallel_input.grad - expected_input_grad).float()
        relative_l2 = torch.linalg.vector_norm(grad_diff) / torch.linalg.vector_norm(
            expected_input_grad.float()
        ).clamp_min(1e-12)
        assert relative_l2 < _KDA_INPUT_GRAD_RELATIVE_L2
        # The fixed-seed CP comparison differs by at most one observed BF16 bin
        # (0.03125) while aggregate relative L2 remains below 0.5%.
        torch.testing.assert_close(
            parallel_input.grad, expected_input_grad, atol=_KDA_INPUT_GRAD_ATOL, rtol=1e-2
        )
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.parametrize("explicit_settings", [False, True])
def test_kda_layer_config_preserves_settings(explicit_settings):
    config = TransformerConfig(num_layers=1, hidden_size=128, num_attention_heads=4)
    expected = dict(
        kda_disable_fp8=False, kda_safe_gate=False, kda_lower_bound=None, kda_two_stage_gates=False
    )
    if explicit_settings:
        expected.update(
            kda_disable_fp8=True, kda_safe_gate=True, kda_lower_bound=-5.0, kda_two_stage_gates=True
        )
        # Model providers may attach per-layer settings to the stack config.
        for name, value in expected.items():
            setattr(config, name, value)

    layer_config = create_layer_config(config, Symbols.KDA)

    assert type(layer_config) is KDALayerConfig
    assert layer_config is not config
    assert set(expected).isdisjoint(field.name for field in fields(TransformerConfig))
    assert set(expected) <= {field.name for field in fields(KDALayerConfig)}
    for name, value in expected.items():
        assert getattr(layer_config, name) == value


def test_kda_fp8_opt_out_is_scoped_to_kda_config():
    """A copied stack attribute must not disable FP8 for GDN layer configs."""
    stack_config = TransformerConfig(num_layers=1, hidden_size=128, num_attention_heads=4)
    stack_config.kda_disable_fp8 = True
    kda_config = KDALayerConfig.from_config(stack_config)
    gdn_config = GDNLayerConfig.from_config(stack_config)

    assert _kda_fp8_disabled(kda_config)
    assert not _kda_fp8_disabled(gdn_config)


def _make_fp8_stack_config(two_stage_gates, **overrides):
    settings = dict(
        num_layers=2,
        hidden_size=128,
        num_attention_heads=4,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_num_key_heads=16,
        linear_num_value_heads=16,
        normalization="RMSNorm",
        activation_func=F.silu,
        params_dtype=torch.bfloat16,
        bf16=True,
        fp8="hybrid",
        fp8_param=True,
        use_cpu_initialization=False,
        is_hybrid_model=True,
    )
    settings.update(overrides)
    config = TransformerConfig(**settings)
    config.kda_disable_fp8 = True
    config.kda_two_stage_gates = two_stage_gates
    return config


def _build_copied_fp8_layer(stack_config, symbol, variant):
    config = create_layer_config(stack_config, symbol)
    assert config.kda_disable_fp8 is True
    spec = getattr(hybrid_stack_spec.submodules, f"{variant}_layer").submodules.self_attention
    return spec.module(
        config=config,
        submodules=spec.submodules,
        layer_number=1,
        pg_collection=ProcessGroupCollection(
            tp=parallel_state.get_tensor_model_parallel_group(),
            cp=parallel_state.get_context_parallel_group(),
        ),
    ).cuda()


@pytest.mark.internal
@pytest.mark.skipif(not HAVE_FLA_KDA, reason="FLA with KDA support is not installed.")
@pytest.mark.parametrize("two_stage_gates", [False, True])
@pytest.mark.parametrize(
    "gdn_variant",
    ["gdn", pytest.param("gdn2", marks=pytest.mark.skipif(not HAVE_FLA_GDN2, reason="No GDN2"))],
)
def test_kda_fp8_opt_out_preserves_gdn_primary_weights(two_stage_gates, gdn_variant):
    """Copied stack flags leave GDN/GDN2 quantized while KDA projections stay BF16."""
    Utils.initialize_model_parallel(1, 1)
    try:
        model_parallel_cuda_manual_seed(123)
        stack_config = _make_fp8_stack_config(two_stage_gates)
        with get_fp8_context(stack_config, is_init=True):
            gdn = _build_copied_fp8_layer(stack_config, Symbols.GDN, gdn_variant)
            kda = _build_copied_fp8_layer(stack_config, Symbols.KDA, "kda")

        for name in ("in_proj", "out_proj"):
            assert is_float8tensor(getattr(gdn, name).weight), name
        projections = ["in_proj", "out_proj", "beta_proj"]
        if two_stage_gates:
            projections += ["f_a_proj", "f_b_proj", "g_a_proj", "g_b_proj"]
        for name in projections:
            weight = getattr(kda, name).weight
            assert not is_float8tensor(weight), name
            assert weight.dtype == torch.bfloat16, name
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.internal
@pytest.mark.skipif(not HAVE_FLA_KDA, reason="FLA with KDA support is not installed.")
@pytest.mark.parametrize("two_stage_gates", [False, True])
@pytest.mark.parametrize(
    "gdn_variant",
    ["gdn", pytest.param("gdn2", marks=pytest.mark.skipif(not HAVE_FLA_GDN2, reason="No GDN2"))],
)
def test_kda_fp8_opt_out_preserves_gdn_alignment_check(two_stage_gates, gdn_variant):
    """An inherited KDA flag cannot bypass a misaligned GDN/GDN2 in_proj assertion."""
    Utils.initialize_model_parallel(1, 1)
    try:
        model_parallel_cuda_manual_seed(123)
        stack_config = _make_fp8_stack_config(
            two_stage_gates,
            linear_key_head_dim=30,
            linear_value_head_dim=30,
            linear_num_key_heads=4,
            linear_num_value_heads=4,
        )
        with get_fp8_context(stack_config, is_init=True):
            with pytest.raises(AssertionError, match="input projection output tensor"):
                _build_copied_fp8_layer(stack_config, Symbols.GDN, gdn_variant)
            kda = _build_copied_fp8_layer(stack_config, Symbols.KDA, "kda")
        assert kda.in_proj_dim % 16 != 0
        assert not is_float8tensor(kda.in_proj.weight)
        assert kda.in_proj.weight.dtype == torch.bfloat16
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.parametrize("two_stage_gates", [False, True])
@pytest.mark.parametrize(
    ("sequence_packing", "tp", "sp", "cp", "linear_cp_mode"),
    [
        (False, 2, True, 1, "headwise"),
        (True, 1, False, 2, "headwise"),
        (True, 2, True, 2, "headwise"),
        (True, 1, False, 2, "chunkwise"),
        (True, 2, True, 2, "chunkwise"),
    ],
)
@pytest.mark.skipif(not HAVE_FLA_KDA, reason="FLA with KDA support is not installed.")
@pytest.mark.skipif(Utils.world_size < 4, reason="Requires four GPUs for TP2+CP2.")
def test_parallel_kda_correctness(
    tmp_path_dist_ckpt, sequence_packing, tp, sp, cp, linear_cp_mode, two_stage_gates, run_config
):
    """Reshard a TP1 checkpoint into TP/SP/CP and compare KDA forward and backward."""
    layout = "contiguous" if linear_cp_mode == "chunkwise" else "zigzag"
    config = _make_config(
        two_stage_gates=two_stage_gates, linear_cp_mode=linear_cp_mode, linear_cp_layout=layout
    )
    _test_parallel_attention_correctness(
        transformer_config=config,
        transformer_layer_spec=hybrid_stack_spec.submodules.kda_layer,
        tmp_path_dist_ckpt=tmp_path_dist_ckpt,
        atol=1e-2,
        rtol=1e-2,
        # BF16 parallel reductions need a separate input-gradient tolerance, as on dev.
        input_grad_atol=_KDA_INPUT_GRAD_ATOL,
        input_grad_rtol=1e-2,
        tp=tp,
        sp=sp,
        cp=cp,
        seed=42,
        sequence_length=128,
        # Three packed sequences put the CP2 boundary inside the middle sequence.
        micro_batch_size=3 if linear_cp_mode == "chunkwise" else 2,
        sequence_packing=sequence_packing,
        cp_partition_mode=layout,
    )


@pytest.mark.parametrize("recompute_module", ["gdn_norm_out", "gdn"])
@pytest.mark.parametrize("variant", [None, "kda"])
def test_kda_layer_config_accepts_recompute_modules(recompute_module, variant):
    config = _make_config(
        recompute_granularity="selective",
        recompute_modules=[recompute_module],
        experimental_attention_variant=variant,
        is_hybrid_model=False,
    )
    assert config.recompute_modules == [recompute_module]


def test_kda_layer_config_defaults():
    config = KDALayerConfig(num_layers=1, hidden_size=128, num_attention_heads=4)
    assert config.linear_num_key_heads == config.linear_num_value_heads == 16


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"linear_num_value_heads": 8}, "head counts"),
        ({"linear_value_head_dim": 64}, "head dimensions"),
    ],
)
def test_kda_layer_config_rejects_unequal_heads(overrides, message):
    with pytest.raises(ValueError, match=f"equal key and value {message}"):
        _make_config(**overrides)

    # from_config preserves stack values without running __post_init__. They must
    # still be checked before any layer parameters or process groups are built.
    config = TransformerConfig(
        num_layers=1,
        hidden_size=128,
        num_attention_heads=4,
        linear_num_key_heads=4,
        linear_num_value_heads=4,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
    )
    for name, value in overrides.items():
        setattr(config, name, value)
    with pytest.raises(ValueError, match=f"equal key and value {message}"):
        KimiDeltaAttention(create_layer_config(config, Symbols.KDA), submodules=None)


def test_kda_recompute_modules_are_mutually_exclusive():
    with pytest.raises(ValueError, match="cannot be used together"):
        _make_config(recompute_granularity="selective", recompute_modules=["gdn", "gdn_norm_out"])


@pytest.mark.parametrize("recompute_module", ["gdn_norm_out", "gdn"])
def test_gdn_recompute_rejects_non_gdn_models(recompute_module):
    with pytest.raises(ValueError, match="only supported with GDN-family layers"):
        TransformerConfig(
            num_layers=1,
            hidden_size=128,
            num_attention_heads=4,
            recompute_granularity="selective",
            recompute_modules=[recompute_module],
        )
