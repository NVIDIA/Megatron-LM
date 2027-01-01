# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Parity tests for GatedDeltaProduct selective recompute.

`gdp_in_proj` recompute is meant to be an exact replay of the input projection and its
preprocessing: the forward pass is unaffected, and the backward pass rebuilds the same
subgraph from the same saved input. So enabling it must not move the numerics at all.
Any drift would mean the replay observed a different weight, a different RNG state, or
a stale storage after the output-discarding checkpoint shared the recomputed one back.

`conv1d.weight` used to be exempt, because the conv backward reduced it with atomicAdd. The
fixture below turns on the kernel's deterministic reduction instead, so it is held to the same
bitwise bar as everything else.
"""

import pytest
import torch

from megatron.core.ssm import gated_delta_product as gdp_module
from megatron.core.ssm.gated_delta_product import (
    HAVE_CUDNN_GDP,
    HAVE_EINOPS,
    HAVE_FLA,
    HAVE_MAMBA_SSM,
    causal_conv1d_fn,
    cudnn_causal_conv1d,
)
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer import TransformerConfig
from megatron.core.transformer.module import Float16Module
from tests.unit_tests.ssm.gdp_test_utils import (
    HAVE_GDP_DEPS,
    HIDDEN_SIZE,
    MAMBA_NUM_HEADS,
    _assert_replay_matches,
    _build_mixer,
    _make_config,
    _run,
    assert_in_proj_recompute_preserves_norm_gate_view,
)
from tests.unit_tests.test_utilities import Utils

try:
    from transformer_engine.pytorch.fp8 import check_fp8_support

    fp8_available, reason_for_no_fp8 = check_fp8_support()
except ImportError:
    fp8_available, reason_for_no_fp8 = False, "transformer-engine is not installed"


@pytest.fixture(autouse=True)
def deterministic_conv1d(monkeypatch):
    """Hold the conv backward to its deterministic reduction for every test in this module.

    Without it, `causal_conv1d_fn` accumulates its weight gradient across blocks with atomicAdd
    on the channel-last layout the mixer feeds it, so two runs of the *same* mixer disagree on
    `conv1d.weight` and a parity test has to tolerate a drifting gradient. Set per-test rather
    than process-wide because the env var is read on each backward call.
    """
    monkeypatch.setenv("CAUSAL_CONV1D_DETERMINISTIC", "1")


@pytest.mark.skipif(not HAVE_GDP_DEPS, reason="requires GDP dependencies")
@pytest.mark.parametrize("parameter_name", ["A_log", "dt_bias"])
def test_decay_parameters_stay_fp32_in_float16_module(parameter_name):
    """Preserve the initialized decay values when wrapping GDP for BF16 training."""
    Utils.initialize_model_parallel(tensor_model_parallel_size=1, context_parallel_size=1)
    model_parallel_cuda_manual_seed(123)
    try:
        config = _make_config([])
        config.gdp_backend = "fla" if HAVE_FLA else "cudnn"
        mixer = _build_mixer(config)
        parameter = getattr(mixer, parameter_name)
        assert parameter.dtype == torch.float32
        expected = parameter.detach().clone()

        wrapped = Float16Module(config=config, module=mixer).module

        parameter = getattr(wrapped, parameter_name)
        assert parameter.dtype == torch.float32
        torch.testing.assert_close(parameter, expected, rtol=0, atol=0)
        assert wrapped.in_proj.weight.dtype == torch.bfloat16
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.skipif(not HAVE_GDP_DEPS, reason="requires mamba-ssm, einops, causal-conv1d and FLA")
@pytest.mark.parametrize("recompute_qkv", [False, True])
def test_in_proj_recompute_parity(recompute_qkv):
    """`gdp_in_proj` recompute must be an exact replay, alone and with `gdp_qkv`.

    The two are stacked deliberately: `gdp_qkv` saves VKQ, which `gdp_in_proj` discards,
    so this pins the ordering contract between the two recompute hooks -- the in_proj
    replay on the mixer output has to rematerialize VKQ before the QKV replay on
    core_attn_out consumes it.
    """
    Utils.initialize_model_parallel(tensor_model_parallel_size=1, context_parallel_size=1)
    model_parallel_cuda_manual_seed(123)
    try:
        modules = ["gdp_in_proj"] + (["gdp_qkv"] if recompute_qkv else [])
        baseline = _build_mixer(_make_config([]))
        recomputed = _build_mixer(_make_config(modules), state_dict=baseline.state_dict())
        assert recomputed.recompute_in_proj and not baseline.recompute_in_proj
        assert recomputed.recompute_qkv == recompute_qkv

        sequence_length, micro_batch_size = 256, 2
        hidden_states = torch.randn(
            (sequence_length, micro_batch_size, HIDDEN_SIZE), dtype=torch.bfloat16, device="cuda"
        )
        grads = torch.randn_like(hidden_states)

        _assert_replay_matches(
            _run(baseline, hidden_states, grads), _run(recomputed, hidden_states, grads)
        )
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.skipif(not HAVE_GDP_DEPS, reason="requires mamba-ssm, einops, causal-conv1d and FLA")
@pytest.mark.skipif(not fp8_available, reason=reason_for_no_fp8)
@pytest.mark.parametrize("fp8_recipe", ["tensorwise"])
def test_fp8_in_proj_recompute_parity(fp8_recipe):
    """The replay must stay exact under FP8, where in_proj is the quantized op.

    CheckpointWithoutOutput records the forward recipe and amax state and replays under
    the recorded fp8_autocast, so the replayed GEMM has to see the same scales as the
    original. Drift here would mean the recompute re-derived them from an amax history
    that had already moved on.
    """
    Utils.initialize_model_parallel(tensor_model_parallel_size=1, context_parallel_size=1)
    model_parallel_cuda_manual_seed(123)
    try:
        baseline = _build_mixer(_make_config([], fp8_recipe=fp8_recipe))
        recomputed = _build_mixer(
            _make_config(["gdp_in_proj"], fp8_recipe=fp8_recipe), state_dict=baseline.state_dict()
        )
        assert recomputed.recompute_in_proj and not baseline.recompute_in_proj

        # FP8 GEMMs need the token dimension aligned; keep it a multiple of 128.
        sequence_length, micro_batch_size = 256, 2
        hidden_states = torch.randn(
            (sequence_length, micro_batch_size, HIDDEN_SIZE), dtype=torch.bfloat16, device="cuda"
        )
        grads = torch.randn_like(hidden_states)

        _assert_replay_matches(
            _run(baseline, hidden_states, grads), _run(recomputed, hidden_states, grads)
        )
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.skipif(not HAVE_GDP_DEPS, reason="requires mamba-ssm, einops, causal-conv1d and FLA")
@pytest.mark.parametrize("recompute_qkv", [False, True])
@pytest.mark.parametrize("fp8_recipe", [None, "mxfp8"])
@pytest.mark.parametrize("cp_size", [1, 2])
def test_in_proj_recompute_preserves_norm_gate_view(
    monkeypatch, recompute_qkv, fp8_recipe, cp_size
):
    """At MB=1, CP1 and chunkwise CP must discard and restore the norm's saved gate."""
    assert_in_proj_recompute_preserves_norm_gate_view(
        monkeypatch, recompute_qkv, fp8_recipe, cp_size
    )


def test_in_proj_recompute_rejects_qkv_offload():
    """gdp_in_proj leaves nothing for the gdp_qkv offload group, so the pair is rejected."""
    with pytest.raises(ValueError, match="gdp_qkv cannot be set in offload_modules"):
        TransformerConfig(
            num_layers=1,
            hidden_size=HIDDEN_SIZE,
            num_attention_heads=MAMBA_NUM_HEADS,
            recompute_granularity="selective",
            recompute_modules=["gdp_in_proj"],
            fine_grained_activation_offloading=True,
            offload_modules=["gdp_qkv"],
        )


HAVE_CUDNN_CONV_GDP_DEPS = (
    HAVE_MAMBA_SSM
    and HAVE_EINOPS
    and HAVE_CUDNN_GDP
    and causal_conv1d_fn is not None
    and cudnn_causal_conv1d is not None
)


@pytest.mark.launch_on_gb200
@pytest.mark.skipif(
    not HAVE_CUDNN_CONV_GDP_DEPS,
    reason="requires cuDNN GDP with strided cudnn.ops.causal_conv1d, mamba-ssm, einops, and causal-conv1d",
)
@pytest.mark.parametrize("recompute_modules", [[], ["gdp_in_proj", "gdp_qkv"]])
def test_cudnn_backend_uses_cudnn_causal_conv1d_and_matches_reference(
    monkeypatch, recompute_modules
):
    """cuDNN GDP dispatches _prepare_qkv to zero-copy cudnn.ops.causal_conv1d and matches reference."""
    if torch.cuda.get_device_capability()[0] < 10:
        pytest.skip("cuDNN GDP requires an SM100+ GPU")

    Utils.initialize_model_parallel(tensor_model_parallel_size=1, context_parallel_size=1)
    model_parallel_cuda_manual_seed(123)
    try:
        config = _make_config(recompute_modules)
        config.gdp_backend = "cudnn"
        mixer_cudnn = _build_mixer(config)
        mixer_ref = _build_mixer(config, state_dict=mixer_cudnn.state_dict())

        sequence_length, micro_batch_size = 256, 1
        hidden_states = torch.randn(
            (sequence_length, micro_batch_size, HIDDEN_SIZE), dtype=torch.bfloat16, device="cuda"
        )
        grads = torch.randn_like(hidden_states)

        calls = []
        orig_cudnn_conv = gdp_module.cudnn_causal_conv1d

        def _spy_cudnn_conv(*args, **kwargs):
            x_arg = kwargs["x"] if "x" in kwargs else args[0]
            calls.append(x_arg.transpose(1, 2).is_contiguous())
            return orig_cudnn_conv(*args, **kwargs)

        monkeypatch.setattr(gdp_module, "cudnn_causal_conv1d", _spy_cudnn_conv)
        out_cudnn, dx_cudnn, pgrads_cudnn = _run(mixer_cudnn, hidden_states, grads)
        assert len(calls) == (2 if "gdp_qkv" in recompute_modules else 1)
        assert all(is_contig is False for is_contig in calls)

        monkeypatch.setattr(gdp_module, "cudnn_causal_conv1d", None)
        out_ref, dx_ref, pgrads_ref = _run(mixer_ref, hidden_states, grads)

        torch.testing.assert_close(out_cudnn, out_ref, rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(dx_cudnn, dx_ref, rtol=2e-2, atol=2e-2)
        for name, ref_grad in pgrads_ref.items():
            torch.testing.assert_close(pgrads_cudnn[name], ref_grad, rtol=5e-2, atol=5e-2)
    finally:
        Utils.destroy_model_parallel()


@pytest.mark.launch_on_gb200
@pytest.mark.skipif(
    not HAVE_CUDNN_CONV_GDP_DEPS,
    reason="requires cuDNN GDP with strided cudnn.ops.causal_conv1d, mamba-ssm, einops, and causal-conv1d",
)
def test_cudnn_backend_causal_conv1d_cuda_graph_capture_and_replay():
    """cuDNN GDP with cudnn.ops.causal_conv1d and gdp_qkv recompute captures and replays cleanly."""
    if torch.cuda.get_device_capability()[0] < 10:
        pytest.skip("cuDNN GDP requires an SM100+ GPU")

    Utils.initialize_model_parallel(tensor_model_parallel_size=1, context_parallel_size=1)
    model_parallel_cuda_manual_seed(123)
    graph = torch.cuda.CUDAGraph()
    try:
        config = _make_config(["gdp_in_proj", "gdp_qkv"])
        config.gdp_backend = "cudnn"
        mixer = _build_mixer(config)

        sequence_length, micro_batch_size = 256, 1
        static_x = torch.randn(
            (sequence_length, micro_batch_size, HIDDEN_SIZE),
            dtype=torch.bfloat16,
            device="cuda",
            requires_grad=True,
        )
        static_dy = torch.randn_like(static_x)

        capture_stream = torch.cuda.Stream()
        capture_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(capture_stream):
            for _ in range(3):
                mixer.zero_grad(set_to_none=False)
                static_x.grad = None
                out, _ = mixer(static_x)
                out.backward(static_dy)
        torch.cuda.current_stream().wait_stream(capture_stream)

        mixer.zero_grad(set_to_none=False)
        static_x.grad = torch.zeros_like(static_x)
        with torch.cuda.graph(graph, stream=capture_stream):
            out_cap, _ = mixer(static_x)
            out_cap.backward(static_dy)

        with torch.no_grad():
            static_x.normal_()
            static_dy.normal_()
            for param in mixer.parameters():
                if param.grad is not None:
                    param.grad.zero_()
            static_x.grad.zero_()
        graph.replay()
        torch.cuda.synchronize()

        out_graph = out_cap.detach().clone()
        dx_graph = static_x.grad.detach().clone()
        dw_graph = mixer.conv1d.weight.grad.detach().clone()

        mixer.zero_grad(set_to_none=True)
        out_eager, dx_eager, pgrads_eager = _run(mixer, static_x.detach(), static_dy)
        torch.testing.assert_close(out_graph, out_eager, rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(dx_graph, dx_eager, rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(dw_graph, pgrads_eager["conv1d.weight"], rtol=2e-2, atol=2e-2)
    finally:
        graph.reset()
        Utils.destroy_model_parallel()
