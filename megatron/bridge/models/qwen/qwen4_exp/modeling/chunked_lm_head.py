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

"""Sequence-chunked LM-head projection and cross-entropy loss for Qwen4-Exp.

At long context lengths with large vocabularies (e.g. ``S_local=32768, V=248320``), materializing
full ``[S_local, B, V/TP]`` logits in BF16 allocates ~15.2 GiB resident across the LM-head
backward pass. Splitting the sequence dimension into chunks of ``lm_head_chunk_size`` tokens via
:class:`HybridModel`'s ``output_processor`` hook bounds peak logits memory to ~1-2 GiB with exact
gradients.
"""

from __future__ import annotations

from typing import Callable, Optional

import torch
import torch.nn.functional as F
from torch import Tensor

from megatron.core.tensor_parallel.mappings import (
    copy_to_tensor_model_parallel_region,
    gather_from_sequence_parallel_region,
)
from megatron.core.utils import ensure_params_ready, get_pg_size

try:
    from megatron.core.extensions.transformer_engine import te_general_gemm
except Exception:  # pragma: no cover - optional TE fast wgrad accumulation
    te_general_gemm = None

try:
    from transformer_engine.pytorch.distributed_weight import (
        finalize_weight_grads,
        is_distributed_weight,
        materialize_weight_for_backward,
        materialize_weight_for_forward,
        weight_grad_dtype,
    )
except Exception:  # pragma: no cover - optional TE DistributedWeight support

    def is_distributed_weight(weight: Tensor) -> bool:
        return False

    finalize_weight_grads = None
    materialize_weight_for_backward = None
    materialize_weight_for_forward = None
    weight_grad_dtype = None


def _get_distributed_wgrad_buffer(weight: Tensor) -> Optional[Tensor]:
    """Return a DistributedWeight scratch buffer when attached."""
    if not hasattr(weight, "grad_buffer"):
        return None
    if getattr(weight, "is_gtp_weight_remat", False) and getattr(weight, "main_grad", None) is None:
        return None
    return weight.grad_buffer()


def _can_accumulate_to_main_grad(weight: Tensor, config) -> bool:
    """Return True when backward can accumulate FP32 wgrad directly into ``weight.main_grad``."""
    return (
        bool(getattr(config, "gradient_accumulation_fusion", False))
        and hasattr(weight, "main_grad")
        and isinstance(weight.main_grad, Tensor)
        and weight.main_grad.dtype == torch.float32
        and weight.main_grad.shape == weight.shape
        and weight.main_grad.device == weight.device
        and hasattr(weight, "grad_added_to_main_grad")
        and not getattr(weight, "zero_out_wgrad", False)
        and not hasattr(weight, "__fsdp_param__")
    )


def _accum_wgrad_f32_inplace(
    grad_weight_f32: Tensor, g_2d: Tensor, h_2d: Tensor, *, deterministic: bool = False
) -> None:
    """Accumulate ``g_2d.T @ h_2d`` into FP32 ``grad_weight_f32`` in-place."""
    if (
        te_general_gemm is not None
        and not deterministic
        and not torch.are_deterministic_algorithms_enabled()
        and grad_weight_f32.is_cuda
        and g_2d.is_cuda
        and h_2d.is_cuda
        and grad_weight_f32.dtype == torch.float32
        and g_2d.dtype in (torch.bfloat16, torch.float16)
        and h_2d.dtype == g_2d.dtype
        and grad_weight_f32.is_contiguous()
        and g_2d.shape[0] > 0
        and g_2d.shape[1] > 0
        and h_2d.shape[1] > 0
        and (g_2d.shape[0] % 8 == 0)
        and (g_2d.shape[1] % 8 == 0)
        and (h_2d.shape[1] % 8 == 0)
    ):
        h_c = h_2d if h_2d.is_contiguous() else h_2d.contiguous()
        g_c = g_2d if g_2d.is_contiguous() else g_2d.contiguous()
        te_general_gemm(
            h_c,
            g_c,
            out_dtype=torch.float32,
            layout="NT",
            out=grad_weight_f32,
            grad=True,
            accumulate=True,
        )
        return
    grad_weight_f32.add_(torch.matmul(g_2d.t(), h_2d))


class _ChunkedVocabParallelCE(torch.autograd.Function):
    """Exact 2-pass sequence-chunked LM-head projection and cross-entropy loss."""

    @staticmethod
    def forward(
        ctx,
        hidden_full: Tensor,
        weight: Tensor,
        labels: Tensor,
        compute_loss_fn: Callable[[Tensor, Tensor], Tensor],
        scale_logits_fn: Callable[[Tensor], Tensor],
        chunk_size: int,
        deterministic: bool,
        accum_to_main_grad: bool,
    ) -> Tensor:
        seq_len, batch_size, _ = hidden_full.shape
        is_dist = is_distributed_weight(weight)
        w_full = materialize_weight_for_forward(weight)[0] if is_dist else weight

        loss: Optional[Tensor] = None
        with torch.no_grad():
            for s0 in range(0, seq_len, chunk_size):
                s1 = min(s0 + chunk_size, seq_len)
                logits_c = scale_logits_fn(F.linear(hidden_full[s0:s1], w_full))
                loss_c = compute_loss_fn(labels[:, s0:s1], logits_c)
                if loss is None:
                    loss = torch.empty(
                        (batch_size, seq_len), device=hidden_full.device, dtype=loss_c.dtype
                    )
                loss[:, s0:s1] = loss_c
        if loss is None:
            loss = torch.empty((batch_size, 0), device=hidden_full.device, dtype=torch.float32)
        if is_dist:
            del w_full

        ctx.save_for_backward(hidden_full, weight, labels)
        ctx.compute_loss_fn = compute_loss_fn
        ctx.scale_logits_fn = scale_logits_fn
        ctx.chunk_size = chunk_size
        ctx.is_dist = is_dist
        ctx.deterministic = deterministic
        ctx.accum_to_main_grad = accum_to_main_grad
        return loss

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_loss: Optional[Tensor]):
        if grad_loss is None:
            return None, None, None, None, None, None, None, None
        hidden_full, weight, labels = ctx.saved_tensors
        compute_loss_fn = ctx.compute_loss_fn
        scale_logits_fn = ctx.scale_logits_fn
        chunk_size = ctx.chunk_size
        is_dist = ctx.is_dist
        deterministic = ctx.deterministic
        seq_len, _, hidden_size = hidden_full.shape

        w_full = materialize_weight_for_backward(weight)[0] if is_dist else weight
        w_dtype = w_full.dtype
        w_shape = w_full.shape
        vocab_tp = w_shape[0]
        need_h = ctx.needs_input_grad[0]
        need_w = ctx.needs_input_grad[1]
        direct_main_grad = need_w and not is_dist and ctx.accum_to_main_grad

        grad_hidden = torch.empty_like(hidden_full) if need_h else None
        wgrad_buf = None
        direct_fp32_buf = False
        wgrad_dtype = weight_grad_dtype(weight, w_dtype) if (need_w and is_dist) else w_dtype

        if need_w:
            if is_dist and wgrad_dtype == torch.float32:
                wgrad_buf = _get_distributed_wgrad_buffer(weight)
                if (
                    wgrad_buf is not None
                    and wgrad_buf.dtype == torch.float32
                    and wgrad_buf.shape == w_shape
                ):
                    accum = (
                        bool(weight.record_wgrad_consume(wgrad_buf))
                        if hasattr(weight, "record_wgrad_consume")
                        else False
                    )
                    if not accum:
                        wgrad_buf.zero_()
                    grad_weight_f32 = wgrad_buf
                    direct_fp32_buf = True
                else:
                    grad_weight_f32 = torch.zeros_like(w_full, dtype=torch.float32)
            elif direct_main_grad:
                grad_weight_f32 = weight.main_grad
            else:
                grad_weight_f32 = torch.zeros_like(w_full, dtype=torch.float32)
        else:
            grad_weight_f32 = None

        for s0 in range(0, seq_len, chunk_size):
            s1 = min(s0 + chunk_size, seq_len)
            h_c = hidden_full[s0:s1]
            with torch.no_grad():
                logits_raw = F.linear(h_c, w_full)
            logits_raw = logits_raw.detach().requires_grad_(True)
            with torch.enable_grad():
                loss_c = compute_loss_fn(labels[:, s0:s1], scale_logits_fn(logits_raw))
            (grad_logits_c,) = torch.autograd.grad(loss_c, logits_raw, grad_loss[:, s0:s1])
            g_dtype = grad_logits_c.to(w_dtype)
            if grad_hidden is not None:
                grad_hidden[s0:s1] = torch.matmul(g_dtype, w_full)
            if grad_weight_f32 is not None:
                _accum_wgrad_f32_inplace(
                    grad_weight_f32,
                    g_dtype.reshape(-1, vocab_tp),
                    h_c.reshape(-1, hidden_size).to(w_dtype),
                    deterministic=deterministic,
                )
            del logits_raw, loss_c, grad_logits_c, g_dtype

        if is_dist:
            del w_full

        if grad_weight_f32 is None:
            grad_weight = None
        elif is_dist:
            if direct_fp32_buf:
                grad_weight = finalize_weight_grads(weight, [wgrad_buf])[0]
            else:
                if wgrad_buf is None:
                    wgrad_buf = _get_distributed_wgrad_buffer(weight)
                if wgrad_buf is not None and wgrad_buf.shape == w_shape:
                    accum = (
                        bool(weight.record_wgrad_consume(wgrad_buf))
                        if hasattr(weight, "record_wgrad_consume")
                        else False
                    )
                    if accum:
                        wgrad_buf.add_(grad_weight_f32)
                    else:
                        wgrad_buf.copy_(grad_weight_f32)
                    del grad_weight_f32
                    grad_weight = finalize_weight_grads(weight, [wgrad_buf])[0]
                else:
                    wgrad_out = grad_weight_f32.to(wgrad_dtype)
                    del grad_weight_f32
                    grad_weight = finalize_weight_grads(weight, [wgrad_out])[0]
        elif direct_main_grad:
            weight.grad_added_to_main_grad = True
            grad_weight = None
        else:
            grad_weight = grad_weight_f32.to(w_dtype)

        return grad_hidden, grad_weight, None, None, None, None, None, None


class _FusedChunkedVocabParallelCE(torch.autograd.Function):
    """Single-pass sequence-chunked LM-head + masked cross-entropy forward/backward.

    Opt-in optimization (``lm_head_fuse_loss_mask=True``) that requires the strict contract
    ``grad_loss == c * loss_mask`` for a single global scalar ``c`` (e.g., standard
    globally-normalized masked next-token loss under PP=1). Do not enable for per-sample or
    per-document length-normalized losses, token-weighted / RL objectives, auxiliary losses, or
    any loss with non-zero ``grad_loss`` where ``loss_mask == 0``.

    Computes per-token loss, ``d_hidden``, and FP32-accumulated ``d_weight`` in a single chunk
    loop, eliminating the redundant forward LM-head GEMM + CE pass, and rescales in ``backward``
    by ``alpha = <grad_loss, loss_mask> / ||loss_mask||^2`` with zero host sync.

    Memory & precision tradeoffs:
    - Keeps ``grad_hidden`` (``[S, B, H]``) and FP32 ``grad_weight_f32`` (``[V/TP, H]``) resident
      between ``forward`` and ``backward``.
    - In FP16, extreme ``loss_mask`` scales can underflow or overflow ``grad_hidden`` before
      ``alpha`` rescaling in ``backward``.
    """

    @staticmethod
    def forward(
        ctx,
        hidden_full: Tensor,
        weight: Tensor,
        labels: Tensor,
        loss_mask: Tensor,
        compute_loss_fn: Callable[[Tensor, Tensor], Tensor],
        scale_logits_fn: Callable[[Tensor], Tensor],
        chunk_size: int,
        deterministic: bool,
        accum_to_main_grad: bool,
    ) -> Tensor:
        seq_len, batch_size, hidden_size = hidden_full.shape
        vocab_tp = weight.shape[0]
        need_h = hidden_full.requires_grad
        need_w = weight.requires_grad

        loss: Optional[Tensor] = None
        loss_mask_f32 = loss_mask.detach().to(device=hidden_full.device, dtype=torch.float32)
        grad_hidden = torch.empty_like(hidden_full) if need_h else None
        grad_weight_f32 = torch.zeros_like(weight, dtype=torch.float32) if need_w else None

        for s0 in range(0, seq_len, chunk_size):
            s1 = min(s0 + chunk_size, seq_len)
            h_c = hidden_full[s0:s1].detach()
            with torch.no_grad():
                logits_raw = F.linear(h_c, weight.detach())
            logits_raw = logits_raw.detach().requires_grad_(True)
            with torch.enable_grad():
                loss_c = compute_loss_fn(labels[:, s0:s1], scale_logits_fn(logits_raw))
            if loss is None:
                loss = torch.empty(
                    (batch_size, seq_len), device=hidden_full.device, dtype=loss_c.dtype
                )
            loss[:, s0:s1] = loss_c.detach()
            (grad_logits_c,) = torch.autograd.grad(loss_c, logits_raw, loss_mask_f32[:, s0:s1])
            g_dtype = grad_logits_c.to(weight.dtype)
            if grad_hidden is not None:
                grad_hidden[s0:s1] = torch.matmul(g_dtype, weight.detach())
            if grad_weight_f32 is not None:
                _accum_wgrad_f32_inplace(
                    grad_weight_f32,
                    g_dtype.reshape(-1, vocab_tp),
                    h_c.reshape(-1, hidden_size).to(weight.dtype),
                    deterministic=deterministic,
                )
            del logits_raw, loss_c, grad_logits_c, g_dtype

        if loss is None:
            loss = torch.empty((batch_size, 0), device=hidden_full.device, dtype=torch.float32)

        ctx.weight_dtype = weight.dtype
        ctx.accum_to_main_grad = accum_to_main_grad
        ctx.save_for_backward(
            weight,
            loss_mask_f32,
            grad_hidden if grad_hidden is not None else loss.new_empty(0),
            grad_weight_f32 if grad_weight_f32 is not None else loss.new_empty(0),
        )
        ctx.has_h = grad_hidden is not None
        ctx.has_w = grad_weight_f32 is not None
        return loss

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_loss: Optional[Tensor]):
        if grad_loss is None:
            return None, None, None, None, None, None, None, None, None
        weight, loss_mask_f32, grad_hidden, grad_weight_f32 = ctx.saved_tensors
        grad_loss_f32 = grad_loss.float()
        denom = (loss_mask_f32 * loss_mask_f32).sum()
        alpha = torch.where(
            denom > 0,
            (grad_loss_f32 * loss_mask_f32).sum() / denom.clamp_min(1e-30),
            loss_mask_f32.new_zeros(()),
        )
        out_h = None
        if ctx.has_h and ctx.needs_input_grad[0]:
            out_h = (grad_hidden.float() * alpha).to(grad_hidden.dtype)
        out_w = None
        if ctx.has_w and ctx.needs_input_grad[1]:
            if ctx.accum_to_main_grad:
                grad_weight_f32.mul_(alpha)
                weight.main_grad.add_(grad_weight_f32)
                weight.grad_added_to_main_grad = True
                out_w = None
            else:
                out_w = (grad_weight_f32 * alpha).to(ctx.weight_dtype)
        return out_h, out_w, None, None, None, None, None, None, None


def chunked_lm_head_output_processor(
    *,
    hidden_states: Tensor,
    output_layer,
    output_weight: Optional[Tensor],
    labels: Optional[Tensor],
    compute_language_model_loss: Callable[[Tensor, Tensor], Tensor],
    scale_logits: Callable[[Tensor], Tensor],
    config,
    loss_mask: Optional[Tensor] = None,
    runtime_gather_output: Optional[bool] = None,
    **kwargs: object,
) -> Tensor:
    """``HybridModel`` ``output_processor`` executing sequence-chunked LM-head + CE loss.

    Defaults to the exact 2-pass chunked implementation (:class:`_ChunkedVocabParallelCE`). When
    ``config.lm_head_fuse_loss_mask=True`` is explicitly opted into (under PP=1 with a matching
    ``loss_mask`` and non-deterministic training), dispatches to the 1-pass fused implementation
    (:class:`_FusedChunkedVocabParallelCE`), which requires ``grad_loss == c * loss_mask`` for a
    single global scalar ``c``.
    """
    if labels is None:
        raise ValueError("chunked_lm_head_output_processor requires non-None labels.")
    weight = output_weight if output_weight is not None else getattr(output_layer, "weight", None)
    if weight is None:
        raise ValueError("chunked_lm_head_output_processor requires a non-None output weight.")
    if getattr(output_layer, "bias", None) is not None:
        raise ValueError("chunked_lm_head_output_processor does not support output_layer bias.")
    effective_gather_output = (
        runtime_gather_output
        if runtime_gather_output is not None
        else getattr(output_layer, "gather_output", False)
    )
    if effective_gather_output:
        raise ValueError("chunked_lm_head_output_processor does not support gather_output=True.")
    output_dtype = getattr(output_layer, "output_dtype", None)
    if output_dtype is not None and output_dtype != weight.dtype:
        raise ValueError(
            f"chunked_lm_head_output_processor requires output_layer.output_dtype ({output_dtype}) "
            f"to be None or match weight.dtype ({weight.dtype})."
        )
    chunk_size_cfg = getattr(config, "lm_head_chunk_size", None)
    chunk_size = 4096 if chunk_size_cfg is None else int(chunk_size_cfg)
    if chunk_size < 1:
        raise ValueError(f"lm_head_chunk_size must be >= 1, got {chunk_size}.")
    if hidden_states.ndim != 3:
        raise ValueError(
            f"chunked_lm_head_output_processor requires 3D hidden_states [S, B, H], "
            f"got shape {tuple(hidden_states.shape)}."
        )
    if labels.ndim != 2:
        raise ValueError(
            f"chunked_lm_head_output_processor requires 2D labels [B, S], "
            f"got shape {tuple(labels.shape)}."
        )

    ensure_params_ready((weight,))
    if hidden_states.dtype != weight.dtype:
        raise ValueError(
            f"chunked_lm_head_output_processor requires hidden_states.dtype "
            f"({hidden_states.dtype}) to match weight.dtype ({weight.dtype})."
        )

    tp_group = output_layer.tp_group
    tp_size = get_pg_size(tp_group)
    expected_seq_len = (
        hidden_states.shape[0] * tp_size
        if (output_layer.sequence_parallel and tp_size > 1)
        else hidden_states.shape[0]
    )
    expected_label_shape = (hidden_states.shape[1], expected_seq_len)
    if labels.shape != expected_label_shape:
        raise ValueError(
            f"labels shape {tuple(labels.shape)} does not match expected (batch_size, seq_len) "
            f"{expected_label_shape}."
        )

    if output_layer.sequence_parallel and tp_size > 1:
        # fwd: all_gather dim 0; bwd: reduce_scatter dim 0 (sums local TP dgrad shards).
        hidden_full = gather_from_sequence_parallel_region(
            hidden_states, tensor_parallel_output_grad=True, group=tp_group
        )
    elif tp_size > 1:
        hidden_full = copy_to_tensor_model_parallel_region(hidden_states, group=tp_group)
    else:
        hidden_full = hidden_states

    seq_len, batch_size, _ = hidden_full.shape
    if labels.shape != (batch_size, seq_len):
        raise ValueError(
            f"labels shape {tuple(labels.shape)} does not match (batch_size, seq_len) "
            f"({batch_size}, {seq_len})."
        )

    is_dist = is_distributed_weight(weight)
    deterministic = bool(getattr(config, "deterministic_mode", False))
    accum_to_main_grad = (not is_dist) and _can_accumulate_to_main_grad(weight, config)
    use_1pass = (
        not is_dist
        and loss_mask is not None
        and bool(getattr(config, "lm_head_fuse_loss_mask", False))
        and torch.is_grad_enabled()
        and (hidden_full.requires_grad or weight.requires_grad)
        and not deterministic
        and not torch.are_deterministic_algorithms_enabled()
        and getattr(config, "pipeline_model_parallel_size", 1) == 1
        and loss_mask.shape == labels.shape
        and loss_mask.device == hidden_full.device
    )
    if use_1pass:
        return _FusedChunkedVocabParallelCE.apply(
            hidden_full,
            weight,
            labels,
            loss_mask,
            compute_language_model_loss,
            scale_logits,
            chunk_size,
            deterministic,
            accum_to_main_grad,
        )
    if is_dist and weight.requires_grad and hasattr(weight, "record_wgrad_forward"):
        weight.record_wgrad_forward()
    return _ChunkedVocabParallelCE.apply(
        hidden_full,
        weight,
        labels,
        compute_language_model_loss,
        scale_logits,
        chunk_size,
        deterministic,
        accum_to_main_grad,
    )


__all__ = [
    "_ChunkedVocabParallelCE",
    "_FusedChunkedVocabParallelCE",
    "chunked_lm_head_output_processor",
]
