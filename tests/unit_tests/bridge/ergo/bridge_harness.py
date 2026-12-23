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
"""Build, run and inspect the bridge's Megatron model on one rank."""

from __future__ import annotations

import contextlib
import os
from typing import Iterator

import pytest
import torch

from tests.unit_tests.bridge.ergo import ergo_testing as et

# Megatron-Core's set_attention_backend writes these process-wide and asserts later configs agree.
_ATTENTION_BACKEND_ENV = (
    "NVTE_FLASH_ATTN",
    "NVTE_FUSED_ATTN",
    "NVTE_UNFUSED_ATTN",
    "NVTE_FLASH_ATTN_V2",
    "NVTE_FLASH_ATTN_V3",
    "NVTE_FLASH_ATTN_V4",
)


@contextlib.contextmanager
def isolated_attention_backend_env() -> Iterator[None]:
    """Run with the ``NVTE_*_ATTN`` variables unset and put the caller's values back afterwards."""
    saved = {name: os.environ.pop(name) for name in _ATTENTION_BACKEND_ENV if name in os.environ}
    try:
        yield
    finally:
        for name in _ATTENTION_BACKEND_ENV:
            os.environ.pop(name, None)
        os.environ.update(saved)


@contextlib.contextmanager
def ieee_fp32() -> Iterator[None]:
    """IEEE FP32 GEMMs for a local-backend model: torch's TF32 flags off, the router on torch.

    TE's FP32 GEMMs use TF32 whatever torch's flags say, so FP32 parity runs on the local backend.
    """
    from megatron.core.transformer.moe import moe_utils

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
        patch.setattr(torch.backends.cudnn, "allow_tf32", False)
        # FIXME: router_gating_linear uses TE's GEMM whenever TE imports; None selects its torch.mm.
        patch.setattr(moe_utils, "te_general_gemm", None)
        yield


def one_rank_settings(
    dtype: torch.dtype = torch.float32, *, backend: str = "transformer_engine", **overrides
) -> dict:
    """Execution settings for one rank: no parallelism, no fused kernels, no load balancing."""
    from megatron.core.transformer.enums import AttnBackend

    settings = {
        "tensor_model_parallel_size": 1,
        "pipeline_model_parallel_size": 1,
        "expert_model_parallel_size": 1,
        "expert_tensor_parallel_size": 1,
        "context_parallel_size": 1,
        "sequence_parallel": False,
        "apply_rope_fusion": False,
        "gradient_accumulation_fusion": False,
        "masked_softmax_fusion": False,
        "bias_activation_fusion": False,
        "bias_dropout_fusion": False,
        "persist_layer_norm": False,
        "moe_permute_fusion": False,
        "moe_router_fusion": False,
        "cross_entropy_loss_fusion": False,
        "recompute_granularity": None,
        "bf16": dtype == torch.bfloat16,
        "fp16": False,
        "params_dtype": dtype,
        "pipeline_dtype": dtype,
        # Pinned, so parity with transformers does not rest on the config defaults.
        **et.HF_LOAD_BALANCING,
    }
    if backend == "transformer_engine":
        settings.update(
            transformer_impl="transformer_engine",
            attention_backend=AttnBackend.auto,
            moe_grouped_gemm=True,
            moe_token_dispatcher_type="alltoall",
            use_transformer_engine_op_fuser=False,
            fused_residual_rmsnorm=False,
            use_te_rng_tracker=False,
        )
    else:
        settings.update(
            transformer_impl="local",
            attention_backend=AttnBackend.local,
            moe_grouped_gemm=False,
            moe_token_dispatcher_type="allgather",
        )
    settings.update(overrides)
    return settings


def apply_settings(model_config, settings: dict) -> None:
    """Set each setting on the ModelConfig or its TransformerConfig; raise on a name neither has."""
    unknown = []
    for name, value in settings.items():
        targets = [t for t in (model_config.transformer, model_config) if hasattr(t, name)]
        unknown += [] if targets else [name]
        for target in targets:
            setattr(target, name, value)
    if unknown:
        raise ValueError(f"neither the ModelConfig nor its TransformerConfig has {unknown}")


def build_model(
    bridge, *, backend="transformer_engine", dtype=torch.float32, load_weights=True, **overrides
) -> list:
    """Build the bridge's model on one rank; bridge errors propagate unchanged."""
    model_config = bridge.get_model_config()
    apply_settings(model_config, one_rank_settings(dtype, backend=backend, **overrides))
    with isolated_attention_backend_env():
        return bridge.get_model(model_config, load_weights=load_weights, wrap_with_ddp=False)


def unwrap(module):
    module = module[0] if isinstance(module, (list, tuple)) else module
    while hasattr(module, "module"):
        module = module.module
    return module


def gpt_forward(model, input_ids: torch.Tensor) -> torch.Tensor:
    """Logits [batch, seq, vocab] on CPU, in the model's own logit dtype; gradients flow."""
    gpt = unwrap(model)
    input_ids = input_ids.to(et.module_device(gpt))
    position_ids = torch.arange(input_ids.shape[1], device=input_ids.device).expand_as(input_ids)
    logits = gpt(input_ids, position_ids, attention_mask=None)
    return logits[..., : gpt.vocab_size].cpu()


def export_all(bridge, model) -> dict[str, torch.Tensor]:
    exported = bridge.export_hf_weights(model, cpu=True, show_progress=False)
    return {name: tensor.detach().cpu().clone() for name, tensor in exported}


def named_tensors(module) -> dict[str, torch.Tensor]:
    """Parameters and buffers of the unwrapped model, by Megatron name."""
    gpt = unwrap(module)
    return {**dict(gpt.named_parameters()), **dict(gpt.named_buffers())}


@contextlib.contextmanager
def capture(modules: dict):
    """Record ``{name: (args, output)}`` of each named module; each must run once per forward."""
    seen, handles = {}, []
    for name, module in modules.items():

        def hook(_module, args, output, name=name):
            assert name not in seen, f"{name} ran more than once in one forward"
            inputs = tuple(a.detach().cpu() if torch.is_tensor(a) else a for a in args)
            seen[name] = (inputs, output)

        handles.append(module.register_forward_hook(hook))
    try:
        yield seen
    finally:
        for handle in handles:
            handle.remove()


def tensor_of(value) -> torch.Tensor:
    """The first tensor of a module output, e.g. ``hidden`` of (hidden, context), on CPU."""
    while isinstance(value, (tuple, list)):
        value = value[0]
    return value.detach().cpu()
