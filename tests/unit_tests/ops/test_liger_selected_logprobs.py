# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Liger fused selected-token log-probabilities against Megatron's vocab-parallel path."""

import os
import sys
from types import SimpleNamespace

import pytest
import torch

from megatron.core import parallel_state
from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_local_spec
from megatron.core.models.gpt.gpt_model import GPTModel
from megatron.core.ops.loss.liger_selected_logprobs import (
    SelectedLogprobsContext,
    check_liger_selected_logprobs_available,
    configure_liger_selected_logprobs,
    liger_selected_logprobs,
)
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.rl.rl_utils import vocab_parallel_selective_log_softmax
from tests.unit_tests.test_utilities import Utils

_LIBRARY = "liger_kernel.ops.fused_linear_scaled_cross_entropy"


def _grad_tolerance():
    """fp32 tolerance, wider when cuBLAS runs fp32 matmuls in TF32 (NGC images force it on)."""
    tf32 = os.environ.get("NVIDIA_TF32_OVERRIDE") != "0" and (
        torch.backends.cuda.matmul.allow_tf32
        or os.environ.get("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE") == "1"
    )
    return dict(atol=1e-3, rtol=2e-2) if tf32 else dict(atol=1e-5, rtol=1e-4)


def test_missing_liger_fails_at_selection(monkeypatch):
    from megatron.core.ops.loss import liger_selected_logprobs as module

    module._fused_linear_ce.cache_clear()
    monkeypatch.setitem(sys.modules, _LIBRARY, None)
    with pytest.raises(ImportError, match="Liger fused selected-token log-probabilities"):
        check_liger_selected_logprobs_available()
    module._fused_linear_ce.cache_clear()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize(
    "tp,sequence_parallel,tied",
    [(1, False, False), (1, False, True), (2, False, False), (2, True, False), (2, True, True)],
)
def test_gpt_logprobs_and_gradients_match_native(tp, sequence_parallel, tied):
    pytest.importorskip(_LIBRARY)
    if Utils.world_size < tp:
        pytest.skip(f"needs {tp} GPUs")
    Utils.initialize_model_parallel(tensor_model_parallel_size=tp)
    try:
        model_parallel_cuda_manual_seed(123)
        config = TransformerConfig(
            num_layers=2,
            hidden_size=64,
            num_attention_heads=4,
            use_cpu_initialization=True,
            tensor_model_parallel_size=tp,
            sequence_parallel=sequence_parallel,
            add_bias_linear=False,
            hidden_dropout=0.0,
            attention_dropout=0.0,
        )
        vocab = 1000
        model = GPTModel(
            config=config,
            transformer_layer_spec=get_gpt_layer_local_spec(),
            vocab_size=vocab,
            max_sequence_length=64,
            share_embeddings_and_output_weights=tied,
        ).cuda()
        batch, seq = 3, 32
        generator = torch.Generator().manual_seed(7)
        tokens = torch.randint(vocab, (batch, seq), generator=generator).cuda()
        position_ids = torch.arange(seq).expand(batch, seq).cuda()
        labels = torch.randint(vocab, (batch, seq), generator=generator).cuda()
        upstream = torch.randn(batch, seq, generator=generator).cuda()
        mask = torch.triu(torch.ones(1, 1, seq, seq, dtype=torch.bool, device="cuda"), 1)
        tp_group = model.output_layer.tp_group

        def grads():
            out = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
            model.zero_grad(set_to_none=True)
            return out

        logits = model(tokens, position_ids, mask, runtime_gather_output=False)
        native = vocab_parallel_selective_log_softmax(logits, labels, tp_group)
        native.backward(upstream)
        native_grads = grads()

        fused = model(
            tokens,
            position_ids,
            mask,
            runtime_gather_output=False,
            output_processor=liger_selected_logprobs,
            output_processor_context=SelectedLogprobsContext(labels, torch.float32),
        )
        fused.backward(upstream)
        fused_grads = grads()

        assert fused.shape == (batch, seq) and fused.dtype == torch.float32
        tol = _grad_tolerance()
        torch.testing.assert_close(fused, native, **tol)
        assert fused_grads.keys() == native_grads.keys()
        for name in native_grads:
            torch.testing.assert_close(
                fused_grads[name], native_grads[name], **tol, msg=lambda m, n=name: f"{n}: {m}"
            )
        with torch.no_grad():
            again = model(
                tokens,
                position_ids,
                mask,
                runtime_gather_output=False,
                output_processor=liger_selected_logprobs,
                output_processor_context=SelectedLogprobsContext(labels, torch.bfloat16),
            )
        assert again.dtype == torch.bfloat16
        torch.testing.assert_close(again.float(), native.detach(), atol=0.05, rtol=0.02)
    finally:
        Utils.destroy_model_parallel()


def test_rejects_mup_output_scaling():
    class _Layer:
        bias = None

    config = type("C", (), {"use_mup": True, "mup_output_mult": 0.5})()
    with pytest.raises(ValueError, match="MuP"):
        liger_selected_logprobs(
            hidden_states=None,
            output_layer=_Layer(),
            output_weight=None,
            context=None,
            config=config,
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_native_path_runs_in_chunks_past_capacity(monkeypatch):
    """bf16 on Hopper/Blackwell with liger-cute-kernels: configured capacity, chunked calls."""
    pytest.importorskip("liger_cute_kernels")
    if Utils.world_size != 2:
        pytest.skip("needs exactly 2 GPUs")
    if torch.cuda.get_device_capability()[0] not in (9, 10):
        pytest.skip("native path needs Hopper or Blackwell")
    from megatron.core.ops.loss import liger_selected_logprobs as module

    monkeypatch.setattr(module, "_native_tokens", None)
    Utils.initialize_model_parallel(tensor_model_parallel_size=2)
    try:
        tp_group = parallel_state.get_tensor_model_parallel_group()
        rank = torch.distributed.get_rank(tp_group)
        s, b, h, vocab, capacity = 192, 2, 256, 4096, 128
        assert configure_liger_selected_logprobs(
            tp_group=tp_group, max_tokens=capacity, hidden_size=h, local_vocab_size=vocab // 2
        )
        generator = torch.Generator().manual_seed(11)
        hidden = (torch.randn(s, b, h, generator=generator) * 0.5).bfloat16().cuda()
        weight = (torch.randn(vocab, h, generator=generator) * 0.05).bfloat16().cuda()
        labels = torch.randint(vocab, (b, s), generator=generator).cuda()
        upstream = torch.randn(b, s, generator=generator).cuda()
        local_weight = weight[rank * vocab // 2 : (rank + 1) * vocab // 2].clone()

        real = module._fused_linear_ce()
        calls = []

        def apply(tokens, *rest):
            calls.append(tokens.shape[0])
            return real.apply(tokens, *rest)

        monkeypatch.setattr(module, "_fused_linear_ce", lambda: SimpleNamespace(apply=apply))
        x = hidden.clone().requires_grad_()
        fused = liger_selected_logprobs(
            hidden_states=x,
            output_layer=SimpleNamespace(
                tp_group=tp_group, sequence_parallel=False, bias=None, weight=local_weight
            ),
            output_weight=None,
            context=SelectedLogprobsContext(labels, torch.float32),
            config=SimpleNamespace(use_mup=False),
        )
        fused.backward(upstream)
        assert calls == [capacity] * (s * b // capacity)

        x_ref = hidden.float().requires_grad_()
        logits = torch.einsum("sbh,vh->bsv", x_ref, weight.float())
        reference = torch.log_softmax(logits, -1).gather(-1, labels[..., None])[..., 0]
        reference.backward(upstream)

        torch.testing.assert_close(fused, reference.detach(), atol=2e-2, rtol=1e-2)
        torch.testing.assert_close(x.grad.float(), x_ref.grad, atol=2e-2, rtol=2e-2)
    finally:
        Utils.destroy_model_parallel()
