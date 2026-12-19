# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import math
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.utils.checkpoint import checkpoint

from megatron.core.tensor_parallel.random import CheckpointWithoutOutputManager
from megatron.core.transformer.module import MegatronModule, mark_keep_in_fp32
from megatron.core.transformer.residual_connection import (
    ResidualBranchOutput,
    ResidualConnection,
    ResidualConnectionOperation,
    ResidualConnectionState,
)
from megatron.core.transformer.residual_recompute import (
    ResidualStreamRecomputeContext,
    build_recompute_block_end_plan,
    build_recompute_layer_managers,
    finalize_recompute_block,
)
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.typed_torch import apply_module
from megatron.core.utils import ensure_params_ready, nvtx_decorator

if TYPE_CHECKING:
    from megatron.core.tensor_parallel.random import MHCCheckpointManager
    from megatron.core.transformer.mhc_recompute import MHCRecomputeArenaSlot

_MHC_SINKHORN_EPS = 1e-6
_MHC_COMPUTE_H_EPS = 1e-6


def _resolve_mhc_checkpoint(
    manager: CheckpointWithoutOutputManager | None,
    checkpoint_fn: Callable[..., Tensor] | None,
    *,
    output_slot: Optional['MHCRecomputeArenaSlot'] = None,
) -> Callable[..., Tensor]:
    """Resolve a ``checkpoint(function, *args)`` callable.

    Use checkpoint_fn if supplied; otherwise create a fresh CheckpointWithoutOutput
    per call and register it with manager, if provided. The managed checkpoint writes
    its single output into output_slot, if provided. Reject supplying checkpoint_fn
    together with manager or output_slot.
    """
    if checkpoint_fn is not None:
        if manager is not None:
            raise ValueError("Specify either checkpoint_fn or an mHC recompute manager, not both.")
        if output_slot is not None:
            raise ValueError(
                "An mHC output_slot requires an mHC recompute manager, not checkpoint_fn."
            )
        return checkpoint_fn

    from megatron.core.tensor_parallel.random import CheckpointWithoutOutput

    def checkpoint_with_manager(function, *args):
        # Preserve the legacy fp8=False default.
        ckpt = CheckpointWithoutOutput(ckpt_manager=manager, output_slot=output_slot)
        return ckpt.checkpoint(function, *args)

    return checkpoint_with_manager


def build_mhc_recompute_layer_plan(
    num_layers: int, mhc_recompute_layer_num: Optional[int], use_mhc_recompute: bool
) -> Tuple[list[Optional[CheckpointWithoutOutputManager]], list[bool]]:
    """Deprecated adapter returning per-layer managers and block-end markers.

    Use ``build_residual_stream_recompute_plan`` when recompute is enabled. It returns
    one context per layer instead of two lists and does not take an enabled flag.
    """
    warnings.warn(
        "build_mhc_recompute_layer_plan is deprecated and will be removed in a future release. "
        "Use build_residual_stream_recompute_plan when recompute is enabled instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    if not use_mhc_recompute or num_layers == 0:
        return [None] * num_layers, [False] * num_layers

    block_ends = build_recompute_block_end_plan(num_layers, mhc_recompute_layer_num)
    return build_recompute_layer_managers(block_ends), list(block_ends)


def finalize_mhc_recompute_layer(
    mhc_manager: Optional[CheckpointWithoutOutputManager],
    hidden_states: Tensor,
    is_last_in_recompute_block: bool,
) -> None:
    """Deprecated adapter; use ``ResidualStreamRecomputeContext.finalize`` instead."""
    warnings.warn(
        "finalize_mhc_recompute_layer is deprecated and will be removed in a future release. "
        "Use ResidualStreamRecomputeContext.finalize(hidden_states) instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    finalize_recompute_block(mhc_manager, hidden_states, is_last_in_recompute_block)


# dynamic=True handles the hybrid mHC variable-shape path (was blanket-disabled)
@torch.compile
def _sinkhorn_iterations(input_logits: Tensor, num_iterations: int, eps: float) -> Tensor:
    M = input_logits.softmax(dim=-1) + eps
    M = M / (M.sum(dim=-2, keepdim=True) + eps)
    for _ in range(num_iterations - 1):
        M = M / (M.sum(dim=-1, keepdim=True) + eps)
        M = M / (M.sum(dim=-2, keepdim=True) + eps)
    return M


class SinkhornKnopp(torch.autograd.Function):
    """Sinkhorn-Knopp projection to doubly stochastic matrix.

    This is an autograd.Function because the iterative forward is re-executed
    during backward (under torch.enable_grad) so that PyTorch's autograd can
    differentiate through it without storing all intermediate iteration states.
    """

    @staticmethod
    def forward(ctx, input_logits: Tensor, num_iterations: int, eps: float = 1e-6) -> Tensor:
        """Run Sinkhorn iterations and save inputs for backward recomputation."""
        # This forward is always no-grad. Canonicalize the input's requires_grad flag
        # too, so checkpointing reuses the same compiled specialization even when
        # Dynamo's cache is full instead of mixing compiled and eager arithmetic.
        M = _sinkhorn_iterations(input_logits.detach(), num_iterations, eps)
        ctx.save_for_backward(input_logits)
        ctx.num_iterations = num_iterations
        ctx.eps = eps
        return M

    @staticmethod
    def backward(ctx, grad_output: Tensor):
        """Recompute forward under enable_grad and back-propagate."""
        (input_logits,) = ctx.saved_tensors
        with torch.enable_grad():
            logits = input_logits.detach().requires_grad_(True)
            M = _sinkhorn_iterations(logits, ctx.num_iterations, ctx.eps)
            M.backward(grad_output)
        return logits.grad, None, None


def native_sinkhorn(input_logits: Tensor, num_iterations: int, eps: float = 1e-6) -> Tensor:
    """Native Sinkhorn-Knopp (autograd.Function wrapper)."""
    return SinkhornKnopp.apply(input_logits, num_iterations, eps)


# dynamic=True handles the hybrid mHC variable-shape path (was blanket-disabled)
@torch.compile
def native_h_aggregate(x: Tensor, h_pre: Tensor) -> Tensor:
    """Native n-stream weighted aggregation: out = sum_j(h_pre_j * x_j)."""
    return (x * h_pre.unsqueeze(-1)).sum(dim=2).to(x.dtype)


@torch.compile
def _native_h_aggregate_into_forward(x: Tensor, h_pre: Tensor, out: Tensor) -> Tensor:
    """Fuse the same multiply/reduction as native_h_aggregate into caller-owned storage."""
    return torch.sum(x * h_pre.unsqueeze(-1), dim=2, out=out)


class NativeHAggregateInto(torch.autograd.Function):
    """Native H-aggregate whose result is produced in caller-owned storage.

    The explicit output is needed when the consumer is a CUDA Graph: its input
    address is part of the captured launch parameters and therefore cannot be
    repaired by rebinding a logical tensor after recomputation.
    """

    @staticmethod
    def forward(ctx, x: Tensor, h_pre: Tensor, out: Tensor) -> Tensor:
        """Aggregate into caller-owned ``out`` after validating its contract."""
        if out.shape != x.shape[:2] + x.shape[3:]:
            raise ValueError(
                f"H-aggregate output shape {tuple(out.shape)} does not match "
                f"{tuple(x.shape[:2] + x.shape[3:])}"
            )
        if out.dtype != x.dtype or out.device != x.device:
            raise ValueError("H-aggregate output dtype/device must match x")
        # Mirror FusedHAggregateInto.forward's contract exactly: the consumer graph
        # dereferences the address seen at capture time, so a strided slot would
        # hand it a layout it was not captured against. Unreachable while the arena
        # only vends contiguous views -- the point is that both entry points fail
        # on the same inputs if that ever changes.
        if not out.is_contiguous():
            raise ValueError("H-aggregate caller-owned output must be contiguous")
        if out.requires_grad:
            raise ValueError("H-aggregate caller-owned output must be a detached tensor")

        ctx.mark_dirty(out)
        # An eager multiply materializes a rounded intermediate;
        # the allocating path fuses it with the reduction. Keep both paths fused
        # without allocating an aggregate and copying it into the graph's slot.
        _native_h_aggregate_into_forward(x, h_pre, out)
        ctx.save_for_backward(x, h_pre)
        return out

    @staticmethod
    def backward(ctx, grad_output: Tensor):
        """Back-propagate the aggregation, accumulating grad_h in fp32."""
        x, h_pre = ctx.saved_tensors
        grad_output_expanded = grad_output.unsqueeze(2)
        grad_x = grad_output_expanded * h_pre.unsqueeze(-1)
        # grad_h reduces over the hidden dimension, thousands of elements wide,
        # while the forward only reduces over the handful of residual streams.
        # Upcast both operands: torch.sum already accumulates bf16 in fp32, so
        # asking for dtype=float32 would change nothing; the cost is rounding each
        # product to bf16 before that reduction. h_pre carries the residual mixing
        # coefficients, so error here shifts how streams combine in every layer.
        # Matches _torch_h_aggregate_bwd, including its note on why the
        # temporary-free matmul form is not used.
        grad_h = torch.sum(grad_output_expanded.float() * x.float(), dim=-1)
        return grad_x.to(dtype=x.dtype), grad_h.to(dtype=h_pre.dtype), None


def native_h_aggregate_into(x: Tensor, h_pre: Tensor, out: Tensor) -> Tensor:
    """Native weighted aggregation that writes directly to ``out``."""
    return NativeHAggregateInto.apply(x, h_pre, out)


# dynamic=True handles the hybrid mHC variable-shape path (was blanket-disabled)
@torch.compile
def native_h_post_bda(
    h_res: Tensor, original_residual: Tensor, h_post: Tensor, x: Tensor, bias: Optional[Tensor]
) -> Tensor:
    """Native H_res.T @ residual + H_post * (x [+ bias])."""
    s, b, n, C = original_residual.shape
    h_res_batched = h_res.view(s * b, n, n)
    residual_batched = original_residual.view(s * b, n, C).to(h_res.dtype)
    with torch.autocast(device_type=h_res_batched.device.type, enabled=False):
        mixed = torch.bmm(h_res_batched.transpose(1, 2), residual_batched).view(s, b, n, C)
    x_expanded = h_post.unsqueeze(-1) * x.unsqueeze(2)
    if bias is not None:
        bias_expanded = h_post.unsqueeze(-1) * bias.view(1, 1, 1, C)
        return (x_expanded + bias_expanded + mixed).to(original_residual.dtype)
    return (x_expanded + mixed).to(original_residual.dtype)


def _proj_rms_impl(
    x: Tensor, weight: Tensor, eps: float = 1e-6, eps_inside_sqrt: bool = False
) -> Tuple[Tensor, Tensor]:
    """FP32 projection + RMS normalization from an activation-dtype input."""
    x = x.to(torch.float32)
    weight = weight.to(torch.float32)
    # Casting the operands is not sufficient under CUDA/CPU autocast: matmul and
    # reductions are still eligible to downcast float32 inputs.  Keep the whole
    # projection/RMS recipe in FP32; the caller controls the output cast.
    with torch.autocast(device_type=x.device.type, enabled=False):
        proj = torch.matmul(x, weight.t())
        if eps_inside_sqrt:
            norm = torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + eps)
        else:
            norm = 1.0 / (x.norm(dim=-1, keepdim=True) / math.sqrt(x.shape[-1]) + eps)
    return proj, norm


# dynamic=True handles the hybrid mHC variable-shape path (was blanket-disabled)
@torch.compile
def native_proj_rms(
    x: Tensor, weight: Tensor, eps: float = 1e-6, eps_inside_sqrt: bool = False
) -> Tuple[Tensor, Tensor]:
    """Compiled FP32 projection + RMS normalization.

    ``x`` may retain the activation dtype so callers can checkpoint this function without
    saving an FP32 upcast of the residual stream.
    """
    return _proj_rms_impl(x, weight, eps, eps_inside_sqrt)


# dynamic=True handles the hybrid mHC variable-shape path (was blanket-disabled)
@torch.compile
def native_fused_add_3(a: Tensor, b: Tensor, c: Tensor) -> Tensor:
    """Native 3-way elementwise add (torch.compile fuses into single kernel)."""
    return a + b + c


#: Attribute of the residual alias returned by ``HyperConnectionModule.forward``
#: that carries the alias's ``MHCStreamGradSink`` to ``fused_h_res_h_post_bda``.
#: Any transformation in between (detach, clone, a CUDA Graph static buffer)
#: produces a new tensor without it, and the BDA then returns its residual
#: gradient through autograd as usual, which is always correct.
MHC_GRAD_SINK_ATTR = "_mhc_stream_grad_sink"


class MHCStreamGradSink:
    """Shared dX buffer for the residual-stream aliases of one mHC forward call.

    ``BroadcastTensorFused`` splits the n-stream input X into three autograd
    aliases (mappings, aggregate, residual). Without a sink, each consumer's
    backward writes its own full-size dX and ``BroadcastTensorFused`` sums the
    three (3 reads + 1 write of X-sized tensors). With a sink, the first
    sink-aware consumer backward to run stores its dX here, every later one
    accumulates into that buffer inside its kernel, and each returns None to
    autograd; ``BroadcastTensorFused`` then returns the buffer, adding any
    gradient that still arrived through autograd.

    Correctness does not depend on backward order: each producer decides on the
    host, when its backward runs, whether it writes or accumulates. A consumer
    that cannot accumulate in place (torch fallbacks, the dropout BDA path)
    returns its gradient through autograd as usual. Autograd runs
    ``BroadcastTensorFused.backward`` only after all three consumer edges are
    done, so every write lands before ``take()``.

    The sink holds no forward tensors (only the gradient buffer, during
    backward), so activation offloading and recompute never see it; recompute
    regions capture it in their closures and re-run with the same object. Under
    CUDA Graph capture the write/accumulate decisions are made once at capture
    time, which matches every replay because the backward order is static. A
    sink must be created per forward call because micro-batches interleave.
    """

    __slots__ = ("_shape", "_dtype", "_device", "_buf", "_stream")

    def __init__(self, like: Tensor) -> None:
        self._shape = like.shape
        self._dtype = like.dtype
        self._device = like.device
        self._buf: Optional[Tensor] = None
        self._stream = None

    def accepts(self, grad_like: Tensor) -> bool:
        """Whether a gradient shaped like ``grad_like`` can live in this sink."""
        return (
            grad_like.dtype == self._dtype
            and grad_like.device == self._device
            and grad_like.numel() == self._shape.numel()
        )

    def claim(self, shape) -> Optional[Tensor]:
        """Return the buffer viewed as ``shape`` to accumulate into, or None to write first."""
        if self._buf is None:
            return None
        self._wait_for_last_writer()
        return self._buf.view(shape)

    def publish(self, grad: Tensor) -> None:
        """Record the buffer a producer wrote (first write) or accumulated into."""
        grad = grad.view(self._shape)
        if self._buf is not None and grad.data_ptr() != self._buf.data_ptr():
            raise RuntimeError(
                "mHC gradient sink: a producer returned a new buffer instead of "
                "accumulating into the claimed one"
            )
        self._buf = grad
        self._stream = torch.cuda.current_stream(grad.device)

    def take(self) -> Optional[Tensor]:
        """Hand the accumulated dX to the caller and reset the sink."""
        buf = self._buf
        if buf is None:
            return None
        self._wait_for_last_writer()
        self._buf = self._stream = None
        return buf

    def _wait_for_last_writer(self) -> None:
        # Consumers can run their backward on different streams; autograd only
        # orders the gradients it routes itself, so order the shared buffer here.
        current = torch.cuda.current_stream(self._buf.device)
        if self._stream is not None and current != self._stream:
            current.wait_stream(self._stream)
            self._buf.record_stream(current)


class BroadcastTensorFused(torch.autograd.Function):
    """Split one tensor into 3 autograd-graph children sharing the same storage.

    During backward the three incoming gradients are summed with a caller-
    supplied fused-add function (cuTile or torch.compile fallback) instead of
    PyTorch's default sequential accumulation. With an ``MHCStreamGradSink``,
    the consumers accumulate their gradients into one buffer themselves and the
    sum disappears (see ``MHCStreamGradSink``).
    """

    @staticmethod
    def forward(ctx, x, fused_add_3_fn, grad_sink=None):
        """Return three view aliases and save the fused gradient combiner."""
        ctx.fused_add_3_fn = fused_add_3_fn
        ctx.grad_sink = grad_sink
        # Sink-aware consumers return None for their alias. Without this,
        # autograd would materialize a full-size zero tensor for each of them.
        ctx.set_materialize_grads(False)
        return x.view_as(x), x.view_as(x), x.view_as(x)

    @staticmethod
    def backward(ctx, grad1, grad2, grad3):
        """Combine gradients from the three broadcast aliases."""
        grads = [g for g in (grad1, grad2, grad3) if g is not None]
        sink_grad = ctx.grad_sink.take() if ctx.grad_sink is not None else None
        if sink_grad is not None:
            if len(grads) == 2:
                # Two consumers fell back to autograd: one fused 3-way pass is
                # cheaper than two in-place adds.
                return ctx.fused_add_3_fn(sink_grad, *grads), None, None
            for grad in grads:
                sink_grad.add_(grad)
            return sink_grad, None, None
        if len(grads) == 0:
            return None, None, None
        if len(grads) == 1:
            return grads[0], None, None
        if len(grads) == 2:
            return grads[0] + grads[1], None, None
        return ctx.fused_add_3_fn(grad1, grad2, grad3), None, None


@torch.compile
def learned_output_contract(
    hidden_states: Tensor, head_fn: Tensor, base: Tensor, scale: Tensor, n: int, eps: float
) -> Tensor:
    """Learned output contraction: n-stream → 1-stream via sigmoid-gated weighted sum."""
    dtype = hidden_states.dtype
    hidden_states = hidden_states.to(torch.float32)
    head_fn = head_fn.to(torch.float32)
    base = base.to(torch.float32)
    scale = scale.to(torch.float32)
    rsqrt = torch.rsqrt(hidden_states.square().mean(-1, keepdim=True) + eps)
    mixes = F.linear(hidden_states, head_fn) * rsqrt
    pre = torch.sigmoid(mixes * scale + base) + eps
    y = torch.sum(pre.unsqueeze(-1) * hidden_states.view(*hidden_states.shape[:-1], n, -1), dim=-2)
    return y.to(dtype)


# ============================================================================
# HyperConnectionModule
# ============================================================================


# TODO: keep hyper connection in fp32 computation
class HyperConnectionModule(MegatronModule):
    """
    Unified mHC (Manifold-Constrained Hyper-Connections) module.

    Implements the complete mHC propagation:
        x_{l+1} = H_res^T @ x_l + H_post^T @ F(H_pre @ x_l)

    This module handles:
    1. Computing learnable mappings: H_pre, H_post, H_res (with Sinkhorn-Knopp projection)
    2. Aggregation: n-stream → 1-stream (H_pre @ x)
    3. Expansion: 1-stream → n-stream (H_post^T @ output)
    4. Residual merge: H_res^T @ x + expanded_output
    5. Block-level expand/contract for TransformerBlock boundaries

    Args:
        config: TransformerConfig with hyper-connection fields
        layer_number: Current layer index for initialization
    """

    def __init__(self, config: TransformerConfig, layer_number: int):
        super().__init__(config)
        self.config = config
        self.layer_number = layer_number
        self.n = config.num_residual_streams
        self.hidden_size = config.hidden_size
        self.sinkhorn_iterations = config.mhc_sinkhorn_iterations
        self.sinkhorn_eps = _MHC_SINKHORN_EPS
        self.compute_h_eps = _MHC_COMPUTE_H_EPS

        # Projection weights for dynamic mappings
        # Input: [s, b, n*C] -> Output: n^2 + 2n values per token
        # - H_pre: n values
        # - H_post: n values
        # - H_res: n^2 values (before Sinkhorn projection)
        self.mapping_proj = nn.Linear(
            self.n * self.hidden_size, self.n * self.n + 2 * self.n, bias=False
        )

        init_alpha = config.mhc_init_gating_factor
        # Learnable scaling factors (Eq. 5 in paper)
        self.alpha_pre = nn.Parameter(torch.full((1,), init_alpha))
        self.alpha_post = nn.Parameter(torch.full((1,), init_alpha))
        self.alpha_res = nn.Parameter(torch.full((1,), init_alpha))

        # Static bias terms
        self.bias = nn.Parameter(torch.zeros(self.n * self.n + 2 * self.n))
        mark_keep_in_fp32(self.mapping_proj.weight)
        mark_keep_in_fp32(self.alpha_pre)
        mark_keep_in_fp32(self.alpha_post)
        mark_keep_in_fp32(self.alpha_res)
        mark_keep_in_fp32(self.bias)
        self.norm_eps = config.layernorm_epsilon if config.mhc_norm_eps_inside_sqrt else 1e-6

        # Choose implementation: unified fused kernels vs reference modules.
        # The fused public API selects the backend per operation internally.
        # fused_add_3 always uses torch.compile (native_fused_add_3) regardless
        # of the kernel backend. cuTile's register overhead (56 regs/thread for
        # a trivial a+b+c) is not worth it for a pure memory-bound elementwise op.
        self._fused_add_3_op = native_fused_add_3

        # The fused path computes the projection and compute_h in one op, so
        # _projection_and_get_norm — and therefore _proj_rms_op — is only ever
        # reached on the unfused path.
        # Full recompute forwards run under no_grad and replay with gradients. Use the
        # same FP32 arithmetic in both passes; compiling only one changes norm reductions.
        self._proj_rms_op = partial(_proj_rms_impl, eps_inside_sqrt=config.mhc_norm_eps_inside_sqrt)
        # Whether the three residual-stream consumers share one dX buffer
        # (MHCStreamGradSink). Only the fused ops accept a sink.
        self._use_grad_sink = False

        if config.use_fused_mhc:
            if config.mhc_norm_eps_inside_sqrt or config.mhc_keep_mappings_in_fp32:
                raise ValueError("Fused mHC does not support FP32 mixing or epsilon inside sqrt.")
            from megatron.core.fusions.fused_mhc_kernels import (
                fused_h_aggregate,
                fused_h_aggregate_into,
                fused_h_post_bda,
                fused_proj_rms_compute_h,
                fused_sinkhorn,
                log_fused_mhc_backend_once,
                mhc_grad_sink_enabled,
            )

            backend = config.mhc_fused_backend
            log_fused_mhc_backend_once(backend)
            self._use_grad_sink = mhc_grad_sink_enabled()
            deterministic = getattr(config, "deterministic_mode", False)
            self._sinkhorn_op = partial(
                fused_sinkhorn, backend=backend, deterministic=deterministic
            )
            self._h_aggregate_op = partial(fused_h_aggregate, backend=backend)
            self._h_aggregate_into_op = partial(fused_h_aggregate_into, backend=backend)
            self._h_post_bda_op = partial(
                fused_h_post_bda, backend=backend, deterministic=deterministic
            )
            self._proj_rms_compute_h_op = partial(
                fused_proj_rms_compute_h, backend=backend, deterministic=deterministic
            )
        else:
            self._sinkhorn_op = native_sinkhorn
            self._h_aggregate_op = native_h_aggregate
            self._h_aggregate_into_op = native_h_aggregate_into
            self._h_post_bda_op = native_h_post_bda
            self._proj_rms_compute_h_op = None

        self._init_weights()

    def _init_weights(self) -> None:
        """Initialize weights for stable training."""
        # Honor the mcore convention: skip weight init when the caller will load a
        # checkpoint over these parameters anyway (e.g. meta-device construction).
        if self.config.perform_initialization:
            nn.init.xavier_uniform_(self.mapping_proj.weight)

        # Set sequence_parallel attribute on parameters for gradient synchronization
        # across TP ranks when sequence_parallel is enabled.
        # This is required because HyperConnectionModule uses non-TP-aware layers
        # (nn.Linear, nn.RMSNorm) whose gradients need to be all-reduced.
        if self.config.sequence_parallel:
            setattr(self.mapping_proj.weight, 'sequence_parallel', True)
            setattr(self.alpha_pre, 'sequence_parallel', True)
            setattr(self.alpha_post, 'sequence_parallel', True)
            setattr(self.alpha_res, 'sequence_parallel', True)
            setattr(self.bias, 'sequence_parallel', True)

    def _projection_and_get_norm(self, x: Tensor) -> Tuple[Tensor, Tensor]:
        """
        Projection + RMS normalization.

        Args:
            x: [s, b, n*C] - n-stream hidden states
        """
        s, b, nC = x.shape
        # Keep the activation-dtype input in autograd and upcast inside the recomputed
        # projection. This avoids retaining a full FP32 copy of the residual stream.
        x_2d = x.reshape(s * b, nC)
        # mapping_proj is read here, not called, so its forward pre-hook never publishes it.
        ensure_params_ready([self.mapping_proj.weight])
        weight = self.mapping_proj.weight
        if torch.is_grad_enabled() and (x_2d.requires_grad or weight.requires_grad):
            proj, r = checkpoint(
                self._proj_rms_op,
                x_2d,
                weight,
                self.norm_eps,
                use_reentrant=False,
                preserve_rng_state=False,
            )
        else:
            proj, r = self._proj_rms_op(x_2d, weight, self.norm_eps)
        return proj.view(s, b, proj.shape[-1]), r.view(s, b, 1)

    # dynamic=True handles the hybrid mHC variable-shape path (was blanket-disabled)
    @torch.compile
    def _compute_h(self, proj: Tensor, r: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        """
        Compute h from projected hidden states and scaling factors.

        Args:
            proj: [s, b, n^2 + 2n] - projected hidden states
            r: [s, b, 1] - scaling factors

        Returns:
            h_pre: [s, b, n] - aggregation weights
            h_post: [s, b, n] - expansion weights
            h_res: [s, b, n^2] - residual mixing logits
        """
        alpha_ = torch.cat(
            [
                self.alpha_pre.expand(self.n),
                self.alpha_post.expand(self.n),
                self.alpha_res.expand(self.n * self.n),
            ],
            dim=-1,
        )

        h = r * proj * alpha_ + self.bias
        # H_pre = σ(α_pre * (θ_pre @ x̃) + b_pre)
        h_pre = h[..., : self.n].sigmoid() + self.compute_h_eps  # [s, b, n]

        # H_post = 2σ(α_post * (θ_post @ x̃) + b_post)
        h_post = h[..., self.n : 2 * self.n].sigmoid() * 2
        h_res = h[..., 2 * self.n :]
        return h_pre, h_post, h_res

    @nvtx_decorator(message="HyperConnection::compute_mappings")
    def compute_mappings(
        self, x: Tensor, grad_sink: Optional[MHCStreamGradSink] = None
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """
        Compute mHC mappings from input hidden states.

        Reference: Eq. (5) and (8) in mHC paper

        Args:
            x: [s, b, n*C] - n-stream hidden states
            grad_sink: Optional shared dX buffer of ``x`` (fused path only).

        Returns:
            h_pre: [s, b, n] - aggregation weights (sigmoid activated)
            h_post: [s, b, n] - expansion weights (2*sigmoid activated)
            h_res: [s, b, n, n] - residual mixing matrix (doubly stochastic)
        """
        s, b, _ = x.shape
        # The mixing weights are bounded (sigmoid outputs / doubly stochastic
        # matrix), so after the FP32 computation they are safe to apply to the
        # streams in the activation dtype unless FP32 mappings are requested
        # (mhc_keep_mappings_in_fp32 is rejected on the fused path).
        dtype = torch.float32 if self.config.mhc_keep_mappings_in_fp32 else x.dtype

        if self._proj_rms_compute_h_op is not None:
            # Fused path: proj_rms + compute_h in one kernel launch sequence.
            # The fused kernels round their fp32 results straight to the
            # activation dtype (bit-identical to a cast), so the `.to(dtype)`
            # below is a no-op and no cast kernels run in forward or backward.
            x_2d = x.reshape(s * b, self.n * self.hidden_size)
            # The fused kernel reads mapping_proj.weight without calling mapping_proj.
            ensure_params_ready([self.mapping_proj.weight])
            sink_kwargs = {} if grad_sink is None else {"grad_sink": grad_sink}
            with torch.cuda.nvtx.range("HyperConnection::fused_proj_rms_compute_h"):
                h_pre, h_post, h_res, _ = self._proj_rms_compute_h_op(
                    x_2d,
                    self.mapping_proj.weight,
                    self.alpha_pre,
                    self.alpha_post,
                    self.alpha_res,
                    self.bias,
                    self.n,
                    self.norm_eps,
                    self.compute_h_eps,
                    out_dtype=dtype,
                    **sink_kwargs,
                )
            h_pre = h_pre.view(s, b, self.n)
            h_post = h_post.view(s, b, self.n)
            h_res = h_res.view(s, b, self.n, self.n)
            h_res = self._sinkhorn_op(
                h_res, self.sinkhorn_iterations, self.sinkhorn_eps, out_dtype=dtype
            )  # [s, b, n, n]
        else:
            # Native path: separate proj_rms + _compute_h
            with torch.cuda.nvtx.range("HyperConnection::projection_and_get_norm"):
                proj, r = self._projection_and_get_norm(x)
            with torch.cuda.nvtx.range("HyperConnection::compute_h"):
                h_pre, h_post, h_res = self._compute_h(proj, r)
            h_res = h_res.view(s, b, self.n, self.n)
            h_res = self._sinkhorn_op(
                h_res, self.sinkhorn_iterations, self.sinkhorn_eps
            )  # [s, b, n, n]

        return h_pre.to(dtype), h_post.to(dtype), h_res.to(dtype)

    # dynamic=True handles the hybrid mHC variable-shape path (was blanket-disabled)
    @torch.compile
    def _apply_h_post(self, x: Tensor, h_post: Tensor) -> Tensor:
        """
        Core implementation of H_post application to a single tensor.

        Computes: H_post^T @ x

        Args:
            x: Input tensor, can be either:
               - [s, b, C] - standard hidden states
               - [C] - bias tensor (will be broadcast)
            h_post: [s, b, n] - expansion weights

        Returns:
            output: [s, b, n*C] - expanded tensor
        """
        n = self.n
        s, b, _ = h_post.shape

        if x.dim() == 1:
            # x is bias with shape [C], need to broadcast to [s, b, 1, C]
            C = x.shape[0]
            x_expanded = x.unsqueeze(0).unsqueeze(0).unsqueeze(0).expand(s, b, 1, C)
        else:
            # x is [s, b, C]
            C = x.shape[-1]
            x_expanded = x.unsqueeze(2)  # [s, b, 1, C]

        # h_post^T @ x : [s, b, n, 1] * [s, b, 1, C] -> [s, b, n, C]
        # Using broadcast multiply instead of einsum
        result = h_post.unsqueeze(-1) * x_expanded
        return result.view(s, b, n * C)

    @nvtx_decorator(message="HyperConnection::apply_h_post")
    def apply_h_post(
        self,
        x_with_bias: Tuple[Tensor, Optional[Tensor]],
        h_post: Tensor,
        manager: Optional['MHCCheckpointManager'] = None,
    ) -> Tuple[Tensor, Optional[Tensor]]:
        """
        Apply H_post to x and optionally bias, with optional checkpointing.

        This is the unified entry point that handles both normal execution
        and checkpoint-based execution for memory efficiency.

        Args:
            x_with_bias: Tuple of (x, bias) where:
                - x: [s, b, C] - hidden states
                - bias: [C] or None - optional bias tensor
            h_post: [s, b, n] - expansion weights
            manager: Optional MHCCheckpointManager for checkpoint management.
                When provided, wraps _apply_h_post with CheckpointWithoutOutput.

        Returns:
            Tuple of (x_out, bias_out) where:
                - x_out: [s, b, n*C] - expanded hidden states
                - bias_out: [s, b, n*C] or None - expanded bias if input bias was not None
        """
        x, bias = x_with_bias

        if manager is not None:
            from megatron.core.tensor_parallel.random import CheckpointWithoutOutput

            # Checkpoint _apply_h_post to discard the output
            x_out = CheckpointWithoutOutput(ckpt_manager=manager).checkpoint(
                self._apply_h_post, x, h_post
            )

            # Checkpoint _apply_h_post for bias if not None
            if bias is not None:
                bias_out = CheckpointWithoutOutput(ckpt_manager=manager).checkpoint(
                    self._apply_h_post, bias, h_post
                )
            else:
                bias_out = None
        else:
            # Normal execution without checkpoint
            x_out = self._apply_h_post(x, h_post)
            bias_out = self._apply_h_post(bias, h_post) if bias is not None else None

        return x_out, bias_out

    def aggregate(
        self,
        x: Tensor,
        h_pre: Tensor,
        out: Optional[Tensor] = None,
        grad_sink: Optional[MHCStreamGradSink] = None,
    ) -> Tensor:
        """
        Aggregate n-stream to 1-stream.

        Args:
            x: [s, b, n*C] - n-stream hidden states
            h_pre: [s, b, n] - aggregation weights
            out: Optional caller-owned output.
            grad_sink: Optional shared dX buffer of ``x`` (fused path only).

        Returns:
            aggregated: [s, b, C] - single stream hidden states
        """
        s, b, _ = x.shape
        C = self.hidden_size
        x_streams = x.view(s, b, self.n, C)
        sink_kwargs = {} if grad_sink is None else {"grad_sink": grad_sink}
        if out is None:
            return self._h_aggregate_op(x_streams, h_pre, **sink_kwargs)
        return self._h_aggregate_into_op(x_streams, h_pre, out, **sink_kwargs)

    # dynamic=True handles the hybrid mHC variable-shape path (was blanket-disabled)
    @torch.compile
    def apply_h_res(self, h_res: Tensor, residual: Tensor) -> Tensor:
        """
        Apply H_res to residual using H_res weights.

        Computes: H_res.T @ residual

        Args:
            h_res: [s, b, n, n] - residual mixing matrix
            residual: [s, b, n*C] - n-stream hidden states
        """
        s, b, _ = residual.shape
        n = self.n
        C = self.hidden_size

        # Reshape for bmm: [s, b, n, n] -> [s*b, n, n]
        h_res_batched = h_res.view(s * b, n, n)
        # [s, b, n*C] -> [s, b, n, C] -> [s*b, n, C]
        residual_batched = residual.view(s * b, n, C).to(h_res.dtype)

        # Batch matrix multiply: [s*b, n, n].T @ [s*b, n, C] -> [s*b, n, C]
        with torch.autocast(device_type=h_res_batched.device.type, enabled=False):
            mixed = torch.bmm(h_res_batched.transpose(1, 2), residual_batched)

        return mixed.view(s, b, n * C)

    def forward(
        self,
        hidden_states: Tensor,
        mhc_recompute_manager: Optional['MHCCheckpointManager'] = None,
        output_slot: Optional['MHCRecomputeArenaSlot'] = None,
        return_residual: bool = False,
        *,
        checkpoint_fn: Callable[..., Tensor] | None = None,
    ) -> Tuple[Tensor, ...]:
        """
        Full mHC forward pass.

        Uses BroadcastTensorFused to split hidden_states into 3 autograd-graph
        children so that gradient accumulation from the 3 consumers
        (compute_mappings, aggregate, fused_h_res_h_post_bda) is handled by a
        single fused add instead of PyTorch's default sequential accumulation.
        With the fused kernels, the consumers instead accumulate into one shared
        dX buffer in their backward kernels (``MHCStreamGradSink``), which the
        returned ``residual`` carries to ``fused_h_res_h_post_bda``.

        Args:
            hidden_states: [s, b, n*C] - n-stream hidden states
            mhc_recompute_manager: Optional MHCCheckpointManager for checkpoint management.
                When provided, uses _forward_with_checkpoint for memory-efficient execution.
            output_slot: Optional arena slot used as the aggregate kernel's
                caller-owned output for both forward and recompute. A differing
                slot dtype is handled by casting the aggregate into the slot.
                Requires mhc_recompute_manager.
            return_residual: Also return the residual view selected by BroadcastTensorFused.
            checkpoint_fn: Checkpoint callable for aggregation; mutually exclusive with
                mhc_recompute_manager and output_slot.

        Returns:
            A 3-tuple by default, or a 4-tuple when return_residual=True.
            Internal mHC consumers request the residual branch explicitly so
            fused_h_res_h_post_bda consumes the BroadcastTensorFused output.
            aggregated: [s, b, C] - aggregated input for layer computation
            h_res: [s, b, n, n] - residual mixing matrix (for fused kernel)
            h_post: [s, b, n] - expansion weights
            residual: [s, b, n*C] - residual view for fused_h_res_h_post_bda
        """

        if mhc_recompute_manager is not None or checkpoint_fn is not None:
            result = self._forward_with_checkpoint(
                hidden_states,
                mhc_recompute_manager,
                output_slot=output_slot,
                checkpoint_fn=checkpoint_fn,
            )
        else:
            if output_slot is not None:
                raise ValueError("fixed mHC outputs require an mHC recompute manager")
            result = self._forward_normal(hidden_states)
        return result if return_residual else result[:3]

    def _forward_normal(self, hidden_states: Tensor) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        """
        Normal forward pass without checkpointing.

        Args:
            hidden_states: [s, b, n*C] - n-stream hidden states

        Returns:
            aggregated: [s, b, C] - aggregated input for layer computation
            h_res: [s, b, n, n] - residual mixing matrix (for fused kernel)
            h_post: [s, b, n] - expansion weights
            residual: [s, b, n*C] - residual view for fused_h_res_h_post_bda
        """
        # Split into 3 views to avoid extra grad accumulations in backward
        grad_sink = self._new_grad_sink(hidden_states)
        hs_for_mappings, hs_for_aggregate, hs_for_residual = BroadcastTensorFused.apply(
            hidden_states, self._fused_add_3_op, grad_sink
        )

        # Compute mappings
        h_pre, h_post, h_res = self.compute_mappings(hs_for_mappings, grad_sink=grad_sink)

        # Aggregate for layer input
        with torch.cuda.nvtx.range("HyperConnection::aggregate"):
            aggregated = self.aggregate(hs_for_aggregate, h_pre, grad_sink=grad_sink)

        self._attach_grad_sink(hs_for_residual, grad_sink)
        return aggregated, h_res, h_post, hs_for_residual

    def _new_grad_sink(self, hidden_states: Tensor) -> Optional[MHCStreamGradSink]:
        """Create the per-call shared dX buffer when the fused consumers can use it."""
        if not (
            self._use_grad_sink
            and torch.is_grad_enabled()
            and hidden_states.requires_grad
            and hidden_states.is_cuda
        ):
            return None
        return MHCStreamGradSink(hidden_states)

    @staticmethod
    def _attach_grad_sink(residual: Tensor, grad_sink: Optional[MHCStreamGradSink]) -> None:
        """Let ``fused_h_res_h_post_bda`` find the sink of this exact residual alias."""
        if grad_sink is not None:
            setattr(residual, MHC_GRAD_SINK_ATTR, grad_sink)

    def _forward_with_checkpoint(
        self,
        hidden_states: Tensor,
        manager: Optional['MHCCheckpointManager'] = None,
        output_slot: Optional['MHCRecomputeArenaSlot'] = None,
        *,
        checkpoint_fn: Callable[..., Tensor] | None = None,
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        """
        Forward pass with checkpointing for memory efficiency.

        compute_mappings is called directly (not checkpointed) since its outputs
        (h_pre, h_post, h_res) are needed downstream. Only aggregate is wrapped with
        CheckpointWithoutOutput and auto-registered to the manager.
        apply_h_res is deferred to fused_h_res_h_post_bda for kernel fusion.

        Args:
            hidden_states: [s, b, n*C] - n-stream hidden states
            manager: Optional MHCCheckpointManager for unified recomputation
            output_slot: Optional attention CUDA Graph input slot. Aggregation
                preserves the input dtype before casting into a differing slot dtype.
                Requires manager.
            checkpoint_fn: Checkpoint callable, mutually exclusive with manager and
                output_slot.

        Returns:
            aggregated: [s, b, C] - aggregated input for layer computation
            h_res: [s, b, n, n] - residual mixing matrix (for fused kernel)
            h_post: [s, b, n] - expansion weights
            residual: [s, b, n*C] - residual view for fused_h_res_h_post_bda
        """
        checkpoint_fn = _resolve_mhc_checkpoint(manager, checkpoint_fn, output_slot=output_slot)

        # Split into 3 views to avoid extra grad accumulations in backward
        grad_sink = self._new_grad_sink(hidden_states)
        hs_for_mappings, hs_for_aggregate, hs_for_residual = BroadcastTensorFused.apply(
            hidden_states, self._fused_add_3_op, grad_sink
        )

        h_pre, h_post, h_res = self.compute_mappings(hs_for_mappings, grad_sink=grad_sink)

        # The recompute re-runs this closure, so the rebuilt aggregate backward
        # sees the same sink as the forward call.
        def aggregate_function(x, h):
            # Both forward and recompute must populate the graph's captured input address.
            # Read writer per call so each invocation gets a fresh detached view.
            out = output_slot.writer
            if out.dtype == x.dtype:
                return self.aggregate(x, h, out=out, grad_sink=grad_sink)

            # FP32 residual streams can feed a lower-precision attention graph.
            # Preserve the aggregation precision and checkpoint the cast/copy too,
            # so recompute restores the captured bytes before attention backward.
            return out.copy_(self.aggregate(x, h, grad_sink=grad_sink))

        # Checkpoint aggregate - auto-registers to manager. Without an output slot, pass the
        # bound aggregate so a caller-supplied checkpoint_fn receives the owner method; with
        # a sink, bind it so the recompute's rebuilt aggregate backward writes the same sink.
        if output_slot is not None:
            aggregate_fn = aggregate_function
        elif grad_sink is not None:
            aggregate_fn = partial(self.aggregate, grad_sink=grad_sink)
        else:
            aggregate_fn = self.aggregate
        aggregated = checkpoint_fn(aggregate_fn, hs_for_aggregate, h_pre)

        self._attach_grad_sink(hs_for_residual, grad_sink)
        return aggregated, h_res, h_post, hs_for_residual

    # ==================== Block-level utilities ====================

    @staticmethod
    def input_expand(x: Tensor, n: int) -> Tensor:
        """
        Expand 1-stream to n-stream at TransformerBlock entry.

        Simple replication strategy: each stream initialized as a copy of input.

        Args:
            x: [s, b, C] - single stream hidden states
            n: Number of residual streams

        Returns:
            expanded: [s, b, n*C] - n-stream hidden states
        """
        s, b, C = x.shape
        # Replicate input to n streams
        expanded = x.unsqueeze(2).expand(s, b, n, C).contiguous()
        return expanded.view(s, b, n * C)

    @staticmethod
    def output_contract(x: Tensor, n: int) -> Tensor:
        """
        Contract n-stream to 1-stream at TransformerBlock exit.

        Simple averaging strategy: average all streams.

        Args:
            x: [s, b, n*C] - n-stream hidden states
            n: Number of residual streams

        Returns:
            contracted: [s, b, C] - single stream hidden states
        """
        s, b, nC = x.shape
        C = nC // n
        # Average all streams. Accumulate the reduction in fp32 (then downcast to
        # the input dtype) to avoid bf16 accumulation drift in the final contracted stream.
        x_streams = x.view(s, b, n, C)
        contracted = x_streams.float().mean(dim=2).to(x.dtype)
        return contracted

    # ==================== Fused kernel placeholder ====================

    @nvtx_decorator(message="HyperConnection::fused_h_res_h_post_bda")
    def fused_h_res_h_post_bda(
        self,
        h_res: Tensor,
        original_residual: Tensor,
        h_post: Tensor,
        layer_output_with_bias: Tuple[Tensor, Optional[Tensor]],
        dropout_prob: float,
        training: bool,
        fused: bool,
        manager: Optional['MHCCheckpointManager'] = None,
        *,
        checkpoint_fn: Callable[..., Tensor] | None = None,
    ) -> Tensor:
        """
        Fused kernel combining apply_h_res, apply_h_post and bias-dropout-add.

        This is a placeholder for future kernel fusion optimization.
        Currently implements the operations sequentially using native PyTorch.

        The computation flow is:
            1. mixed = H_res.T @ original_residual (apply_h_res)
            2. expanded = H_post^T @ layer_output (apply_h_post)
            3. output = dropout(expanded + bias) + mixed (bias-dropout-add)

        Args:
            h_res: [s, b, n, n] - residual mixing matrix
            original_residual: [s, b, n*C] - n-stream hidden states (before H_res applied)
            h_post: [s, b, n] - expansion weights
            layer_output_with_bias: Tuple of (x, bias) where:
                - x: [s, b, C] - layer output (attention or MLP output)
                - bias: [C] or None - optional bias tensor
            dropout_prob: Dropout probability
            training: Whether in training mode
            fused: Whether to use fused BDA implementation
            manager: Optional MHCCheckpointManager for checkpoint management.
                When provided, each operation is wrapped with CheckpointWithoutOutput.
            checkpoint_fn: Optional output-discard checkpoint callable for this write.
                Mutually exclusive with manager; omit both for an eager or terminal write.

        Returns:
            output: [s, b, n*C] - final output after all operations
        """
        # Set by forward() on the residual alias it returned; absent for any
        # other tensor, in which case the residual gradient goes through autograd.
        grad_sink = (
            getattr(original_residual, MHC_GRAD_SINK_ATTR, None) if self._use_grad_sink else None
        )
        if manager is not None or checkpoint_fn is not None:
            return self._fused_h_res_h_post_bda_with_checkpoint(
                h_res,
                original_residual,
                h_post,
                layer_output_with_bias,
                dropout_prob,
                training,
                fused,
                manager,
                checkpoint_fn=checkpoint_fn,
                grad_sink=grad_sink,
            )
        else:
            return self._fused_h_res_h_post_bda_native(
                h_res,
                original_residual,
                h_post,
                layer_output_with_bias,
                dropout_prob,
                training,
                fused,
                grad_sink=grad_sink,
            )

    def _fused_h_res_h_post_bda_native(
        self,
        h_res: Tensor,
        original_residual: Tensor,
        h_post: Tensor,
        layer_output_with_bias: Tuple[Tensor, Optional[Tensor]],
        dropout_prob: float,
        training: bool,
        fused: bool,
        grad_sink: Optional[MHCStreamGradSink] = None,
    ) -> Tensor:
        """Run the shared write arithmetic eagerly."""
        x, bias = layer_output_with_bias
        return self._compute_write(
            h_res,
            original_residual,
            h_post,
            x,
            bias,
            dropout_prob=dropout_prob,
            training=training,
            fused=fused,
            grad_sink=grad_sink,
        )

    def _compute_write(
        self,
        h_res: Tensor,
        original_residual: Tensor,
        h_post: Tensor,
        x: Tensor,
        bias: Optional[Tensor],
        *,
        dropout_prob: float,
        training: bool,
        fused: bool,
        grad_sink: Optional[MHCStreamGradSink] = None,
    ) -> Tensor:
        """
        Compute the residual update for eager execution and checkpoint replay.

        When dropout is zero (or inference), uses a single fused/reference kernel
        for H_res.T @ residual + H_post * (x + bias). Falls back to unfused
        implementation when dropout is needed.

        Args:
            h_res: [s, b, n, n] - residual mixing matrix
            original_residual: [s, b, n*C] - n-stream hidden states
            h_post: [s, b, n] - expansion weights
            x: [s, b, C] - layer output
            bias: [C] or None - optional bias tensor
            dropout_prob: Dropout probability
            training: Whether in training mode
            fused: Whether to use fused BDA implementation
            grad_sink: Optional shared dX buffer of ``original_residual``; only
                the fused no-dropout kernel uses it.

        Returns:
            output: [s, b, n*C] - final output
        """
        if dropout_prob == 0.0 or not training:
            s, b, _ = original_residual.shape
            n = self.n
            C = self.hidden_size
            orig_reshaped = original_residual.view(s, b, n, C)
            sink_kwargs = {} if grad_sink is None else {"grad_sink": grad_sink}
            output = self._h_post_bda_op(h_res, orig_reshaped, h_post, x, bias, **sink_kwargs)
            return output.view(s, b, n * C)

        from megatron.core.fusions.fused_bias_dropout import get_bias_dropout_add

        with torch.cuda.nvtx.range("HyperConnection::apply_h_res"):
            mixed = self.apply_h_res(h_res, original_residual)
        with torch.cuda.nvtx.range("HyperConnection::apply_h_post"):
            x_expanded = self._apply_h_post(x, h_post)
            bias_expanded = self._apply_h_post(bias, h_post) if bias is not None else None
        bda_func = get_bias_dropout_add(training, fused)
        with torch.cuda.nvtx.range("HyperConnection::bda"):
            output = bda_func((x_expanded, bias_expanded), mixed, dropout_prob)
        return output.to(original_residual.dtype)

    @nvtx_decorator(message="HyperConnection::fused_h_res_h_post_bda_with_checkpoint")
    def _fused_h_res_h_post_bda_with_checkpoint(
        self,
        h_res: Tensor,
        original_residual: Tensor,
        h_post: Tensor,
        layer_output_with_bias: Tuple[Tensor, Optional[Tensor]],
        dropout_prob: float,
        training: bool,
        fused: bool,
        manager: Optional['MHCCheckpointManager'] = None,
        *,
        checkpoint_fn: Callable[..., Tensor] | None = None,
        grad_sink: Optional[MHCStreamGradSink] = None,
    ) -> Tensor:
        """
        Checkpointed variant of _fused_h_res_h_post_bda_native.

        Wraps compute in CheckpointWithoutOutput for activation memory savings.
        Tensor operands are separate positional arguments so checkpointing tracks
        their gradients. Optional bias may be None; execution settings are bound
        for replay while eager execution uses the same numerical helper.

        Args:
            h_res: [s, b, n, n] - residual mixing matrix
            original_residual: [s, b, n*C] - n-stream hidden states
            h_post: [s, b, n] - expansion weights
            layer_output_with_bias: Tuple of (x, bias)
            dropout_prob: Dropout probability
            training: Whether in training mode
            fused: Whether to use fused BDA implementation
            manager: Optional MHCCheckpointManager for checkpoint management
            checkpoint_fn: Checkpoint callable, mutually exclusive with manager.
            grad_sink: Optional shared dX buffer of ``original_residual``; only
                the fused no-dropout kernel uses it.

        Returns:
            output: [s, b, n*C] - final output
        """
        checkpoint_fn = _resolve_mhc_checkpoint(manager, checkpoint_fn)

        x, bias = layer_output_with_bias
        # Bound for replay, so the recomputed BDA backward writes the same sink as the
        # forward call.
        sink_kwargs = {} if grad_sink is None else {"grad_sink": grad_sink}
        return checkpoint_fn(
            partial(
                self._compute_write,
                dropout_prob=dropout_prob,
                training=training,
                fused=fused,
                **sink_kwargs,
            ),
            h_res,
            original_residual,
            h_post,
            x,
            bias,
        )


@dataclass(frozen=True)
class HyperConnectionExecutionContext:
    """Current mHC parameter owner and BDA fusion setting for one residual operation.

    ``owner_residual_view`` makes an input-residual read carry the owner's residual view
    for this call only, for callers whose other execution path already carries that view.
    """

    owner: HyperConnectionModule
    bias_dropout_fusion: bool = False
    owner_residual_view: bool = False


class HyperConnectionResidualConnection(ResidualConnection):
    """Parameterless mHC read or write adapter using the owner supplied at each call.

    Reads carry the residual and predicted maps to the write. Set use_input_residual
    to preserve callers that carry the input instead of the owner's residual view.
    Owner dtypes are preserved; incompatible branch dtype requests are rejected.
    Output-discard replay covers aggregation and nonterminal writes only.
    """

    def __init__(
        self,
        config: TransformerConfig,
        *,
        operation: ResidualConnectionOperation,
        use_input_residual: bool = False,
    ) -> None:
        super().__init__(
            config.mhc_num_residual_streams * config.hidden_size,
            config.hidden_size,
            operation=operation,
        )
        if use_input_residual and operation != "read":
            raise ValueError("use_input_residual is only supported for mHC reads.")
        self.use_input_residual = use_input_residual

    @staticmethod
    def _execution_context(execution_context: object | None) -> HyperConnectionExecutionContext:
        if not isinstance(execution_context, HyperConnectionExecutionContext):
            raise TypeError("mHC residual operations require HyperConnectionExecutionContext.")
        return execution_context

    def _eager_read(
        self,
        hidden_states: Tensor,
        *,
        fp32_residual_connection: bool,
        branch_input_dtype: torch.dtype | None,
        execution_context: object | None,
    ) -> tuple[Tensor, ResidualConnectionState]:
        """Read eagerly, without registering output-discard replay."""

        # The owner chooses dtypes; the base validates any requested branch dtype.
        del fp32_residual_connection, branch_input_dtype
        return self._read_from_owner(
            hidden_states, self._execution_context(execution_context), checkpoint_fn=None
        )

    def _read_from_owner(
        self,
        hidden_states: Tensor,
        execution_context: HyperConnectionExecutionContext,
        *,
        checkpoint_fn: Callable[..., Tensor] | None,
    ) -> tuple[Tensor, ResidualConnectionState]:
        """Share owner invocation and state packing without choosing a replay policy."""

        if self.use_input_residual and not execution_context.owner_residual_view:
            # Preserve the dedicated Transformer's residual path and three-output owner hooks.
            residual = hidden_states
            branch_input, h_res, h_post = apply_module(execution_context.owner)(
                hidden_states, checkpoint_fn=checkpoint_fn
            )
        else:
            branch_input, h_res, h_post, residual = apply_module(execution_context.owner)(
                hidden_states, return_residual=True, checkpoint_fn=checkpoint_fn
            )
        return branch_input, (residual, h_res, h_post)

    def _eager_write(
        self,
        branch_output: ResidualBranchOutput,
        state: ResidualConnectionState,
        *,
        dropout_probability: float,
        training: bool,
        execution_context: object | None,
    ) -> Tensor:
        """Write eagerly, without registering output-discard replay."""

        return self._write_to_owner(
            branch_output,
            state,
            self._execution_context(execution_context),
            dropout_probability=dropout_probability,
            training=training,
            checkpoint_fn=None,
        )

    @staticmethod
    def _write_to_owner(
        branch_output: ResidualBranchOutput,
        state: ResidualConnectionState,
        execution_context: HyperConnectionExecutionContext,
        *,
        dropout_probability: float,
        training: bool,
        checkpoint_fn: Callable[..., Tensor] | None,
    ) -> Tensor:
        """Invoke the owner's write without changing its output dtype."""

        if len(state) != 3:
            raise ValueError("mHC residual write requires the selected residual and both maps.")
        residual, h_res, h_post = state
        value = branch_output if isinstance(branch_output, tuple) else (branch_output, None)
        return execution_context.owner.fused_h_res_h_post_bda(
            h_res,
            residual,
            h_post,
            value,
            dropout_prob=dropout_probability,
            training=training,
            fused=execution_context.bias_dropout_fusion,
            checkpoint_fn=checkpoint_fn,
        )

    def _checkpoint_read(
        self,
        hidden_states: Tensor,
        context: ResidualStreamRecomputeContext,
        *,
        fp32_residual_connection: bool,
        branch_input_dtype: torch.dtype | None,
        execution_context: object | None,
    ) -> tuple[Tensor, ResidualConnectionState]:
        # Let the existing mHC owner checkpoint aggregation rather than replaying prediction
        # and rebuilding the selected residual alias through the generic whole-read path.
        del fp32_residual_connection, branch_input_dtype
        return self._read_from_owner(
            hidden_states,
            self._execution_context(execution_context),
            checkpoint_fn=context.checkpoint,
        )

    def _checkpoint_write(
        self,
        branch_output: ResidualBranchOutput,
        state: ResidualConnectionState,
        context: ResidualStreamRecomputeContext,
        *,
        dropout_probability: float,
        training: bool,
        execution_context: object | None,
    ) -> Tensor:
        """Replay nonterminal writes while retaining the block's terminal output."""

        return self._write_to_owner(
            branch_output,
            state,
            self._execution_context(execution_context),
            dropout_probability=dropout_probability,
            training=training,
            checkpoint_fn=None if context.is_block_end else context.checkpoint,
        )


# ==================== Checkpoint utilities for mHC ====================


class HyperConnectionCheckpoint:
    """
    Checkpoint utility for mHC intermediate activations.

    Implements the paper's "recomputing strategy" to reduce memory footprint
    by discarding intermediate n-stream activations and recomputing on-the-fly.
    """

    @staticmethod
    def compute_optimal_block_size(num_layers: int, num_streams: int) -> int:
        """
        Compute optimal recomputation block size.

        From paper Eq. (20): L_r^* ≈ sqrt(nL/(n+2))

        Args:
            num_layers: Total number of transformer layers
            num_streams: Number of residual streams (n)

        Returns:
            block_size: Optimal block size for checkpointing
        """
        block_size = int(math.sqrt(num_streams * num_layers / (num_streams + 2)))
        return max(1, block_size)
