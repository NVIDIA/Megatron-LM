# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Route multi-tensor Adam, L2 norm and zero count to persistent CuTe DSL kernels.

Transformer Engine's ``multi_tensor_adam`` and ``multi_tensor_l2norm`` run
``multi_tensor_apply``, which caps one launch at 320 chunks of 65,536 elements: an
optimizer call over a few billion fp32 elements issues hundreds of launches, each paying a
fixed launch and tail cost. The kernels in ``cute_dsl_multi_tensor_kernels`` cover a whole
tensor list in one launch (a persistent grid pulling chunks from an atomic counter) with the
same fp32 Adam terms, betas, eps and bias correction, and the same per-chunk partial sum of
squares then reduction for the norm.

``adam_impl`` and ``l2norm_impl`` wrap TE's callables with drop-ins of the same signature.
They use the kernels only after ``enable`` succeeded (``OptimizerConfig.
use_cute_dsl_multi_tensor``); a call the kernels do not cover (another dtype,
per-tensor norms, L2-mode Adam, another chunk size, or a call under CUDA graph capture, since
the kernels upload their tensor table from a host buffer) falls through to TE unchanged. The
global L2 norm also covers a list holding bf16 tensors, read in place (the distributed
optimizer's clip norm over its bf16 grad buffers).
``count_zeros`` counts the zeros of the ``--log-num-zeros-in-grad`` statistic in one launch per
dtype; it returns None where the caller keeps its ``torch.count_nonzero`` path. ``l2norm_nonzeros``
returns the clip norm and the nonzero count of the same grads from one read.
``prepare_fused_adam`` builds the distributed optimizer's per-bucket-group Adam, which reads
bf16 grads in place, writes the bf16 param staging and leaves per-chunk params-norm partials that
``gather_norms`` reduces.
"""

import logging
from types import ModuleType
from typing import Callable, List, Optional, Tuple

import torch

logger = logging.getLogger(__name__)

_kernels: Optional[ModuleType] = None


def enable() -> bool:
    """Load the CuTe DSL kernels so the wrappers start using them.

    Returns:
        True when the kernels are in use: CUDA is available, the GPU is SM100 or newer and
        ``nvidia-cutlass-dsl`` imports. Otherwise logs why and returns False, and the
        wrappers keep calling Transformer Engine.
    """
    global _kernels
    if _kernels is not None:
        return True
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 10:
        logger.warning("CuTe DSL multi-tensor kernels need an SM100+ GPU; using TE kernels")
        return False
    try:
        from megatron.core.optimizer import cute_dsl_multi_tensor_kernels
    except ImportError as e:
        logger.warning("CuTe DSL multi-tensor kernels unavailable (%s); using TE kernels", e)
        return False
    _kernels = cute_dsl_multi_tensor_kernels
    return True


def adam_impl(te_adam: Callable) -> Callable:
    """Return a drop-in for ``transformer_engine_torch.multi_tensor_adam``.

    Args:
        te_adam: TE's ``multi_tensor_adam``, called for anything the kernel does not cover.

    Returns:
        A callable with ``te_adam``'s signature.
    """

    def multi_tensor_adam(
        chunk_size,
        noop_flag,
        tensor_lists,
        lr,
        beta1,
        beta2,
        eps,
        step,
        mode,
        bias_correction,
        weight_decay,
    ):
        if (
            _kernels is not None
            and not torch.cuda.is_current_stream_capturing()
            and len(tensor_lists) == 4
            and chunk_size == _kernels.CHUNK
            and _kernels.multi_tensor_adam(
                *tensor_lists, lr, beta1, beta2, eps, step, mode, bias_correction, weight_decay
            )
        ):
            return None
        return te_adam(
            chunk_size,
            noop_flag,
            tensor_lists,
            lr,
            beta1,
            beta2,
            eps,
            step,
            mode,
            bias_correction,
            weight_decay,
        )

    return multi_tensor_adam


def prepare_fused_adam(
    grads: List[torch.Tensor],
    params: List[torch.Tensor],
    exp_avgs: List[torch.Tensor],
    exp_avg_sqs: List[torch.Tensor],
    staging: List[Optional[torch.Tensor]],
    norm_limits: List[int],
) -> Optional[Callable]:
    """Build an AdamW launch over these fixed lists whose tensor table is uploaded once.

    Args:
        grads: fp32 or bf16 grads, read in place (a bf16 grad is upconverted in registers).
        params: fp32 params, updated in place.
        exp_avgs: fp32 first moments.
        exp_avg_sqs: fp32 second moments.
        staging: Per param, a bf16 tensor the updated param is also stored to, or None.
        norm_limits: Per param, how many leading elements count toward its params-norm
            partials.

    Returns:
        A callable taking ``multi_tensor_adam``'s ``(lr, beta1, beta2, eps, step,
        bias_correction, weight_decay)``, then ``grad_scale`` (a one-element fp32 device tensor
        its Adam multiplies the grads by in registers, or None), the fp32 tensor and offset its
        per-chunk params-norm partials go to, and whether to write the staging. It issues one
        launch on the current stream and exposes ``num_chunks``, ``chunk_tensors`` (the tensor
        of each chunk) and ``vec``. None when the kernels are not enabled or do not cover the
        lists. Every tensor must stay alive and in place while the callable is used.
    """
    if _kernels is None:
        return None
    return _kernels.prepare_fused_adam(grads, params, exp_avgs, exp_avg_sqs, staging, norm_limits)


def gather_norms(addrs: torch.Tensor, seg: torch.Tensor) -> torch.Tensor:
    """Reduce gathered per-chunk partials into L2 norms in one launch.

    Args:
        addrs: int64 device addresses of fp32 sums of squares, list after list.
        seg: int64 offsets: list ``k`` is ``addrs[seg[k]:seg[k + 1]]``.

    Returns:
        fp32 [len(seg) - 1]: the square root of each list's sum, reduced in the L2-norm kernel's
        final order.
    """
    assert _kernels is not None, "the CuTe DSL multi-tensor kernels are not enabled"
    return _kernels.gather_norms(addrs, seg)


def l2norm_nonzeros(
    tensors: List[torch.Tensor], noop_flag: torch.Tensor
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Compute the global L2 norm and the nonzero count of a list in one read.

    Args:
        tensors: bf16 or fp32 CUDA tensors.
        noop_flag: int32 [1] set when the norm is not finite.

    Returns:
        ``(norm, nonzeros)``: the norm ``multi_tensor_l2norm`` returns for the list and its
        nonzero elements as an int64 [1]; None when the kernels are not enabled, under CUDA
        graph capture, or for tensors they do not cover.
    """
    if _kernels is None or torch.cuda.is_current_stream_capturing():
        return None
    ret = _kernels.multi_tensor_l2norm_nonzeros(tensors, noop_flag)
    return None if ret is None else (ret[0], ret[1])


def prepare_l2norm_nonzeros(
    tensors: List[torch.Tensor],
) -> Optional[Callable[[], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]]:
    """Build ``l2norm_nonzeros`` of these tensors as a launch a CUDA graph can capture.

    The callable issues the same kernel launch with a tensor table uploaded once, here, and
    owned by the callable (the per-call path uploads the addresses from a fresh pinned block,
    which a capture cannot record).

    Args:
        tensors: bf16 or fp32 CUDA tensors, which must stay in place while it is used.

    Returns:
        A callable returning ``(norm, nonzeros)`` as ``l2norm_nonzeros`` does and, from the
        same read, an int32 [1] that is 1 when any element is NaN or Inf (else 0); or None
        where ``l2norm_nonzeros`` returns None.
    """
    if _kernels is None or not tensors:
        return None
    dev = tensors[0].device
    if dev.type != "cuda" or any(
        t.dtype not in _kernels._L2_KINDS or t.device != dev for t in tensors
    ):
        return None
    stream = torch.cuda.current_stream(dev).cuda_stream
    meta, num_tensors, num_chunks, vec = _kernels._mixed_l2norm_table(tensors, dev, stream)
    # Copies on this stream after the upload; the module's table cache may evict its own.
    meta = meta.clone()
    workspace = torch.zeros(3, dtype=torch.int32, device=dev)  # counters the kernel re-zeroes
    noop_flag = torch.zeros(1, dtype=torch.int, device=dev)

    def launch() -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return torch.ops.megatron_multi_tensor.l2norm_nonzeros_table(
            meta, workspace, noop_flag, num_tensors, num_chunks, vec
        )

    return launch


def l2norm_impl(te_l2norm: Callable) -> Callable:
    """Return a drop-in for ``multi_tensor_l2norm`` (TE, Apex or the local fallback).

    Args:
        te_l2norm: The original ``multi_tensor_l2norm``, called for anything the kernel does
            not cover.

    Returns:
        A callable with ``te_l2norm``'s signature.
    """

    def multi_tensor_l2norm(chunk_size, noop_flag, tensor_lists, per_tensor=False):
        if (
            _kernels is not None
            and not torch.cuda.is_current_stream_capturing()
            and not per_tensor
            and len(tensor_lists) == 1
            and chunk_size == _kernels.CHUNK
        ):
            ret = _kernels.multi_tensor_l2norm(tensor_lists[0], noop_flag)
            if ret is not None:
                return ret, torch.empty(0, dtype=torch.float32, device=ret.device)
        return te_l2norm(chunk_size, noop_flag, tensor_lists, per_tensor)

    return multi_tensor_l2norm


def count_zeros(base: int, tensors: List[torch.Tensor]) -> Optional[torch.Tensor]:
    """Count zeros with one persistent launch per dtype.

    Args:
        base: The number of counted elements; the result is ``base`` minus the nonzeros.
        tensors: Contiguous bf16, fp16 or fp32 CUDA tensors to count.

    Returns:
        ``base`` minus the nonzero elements of ``tensors`` as a 0-d int64 tensor, or None
        when the kernels are not enabled, under CUDA graph capture, or for tensors they do not
        cover (the caller then counts with ``torch.count_nonzero``).
    """
    if _kernels is None or torch.cuda.is_current_stream_capturing():
        return None
    return _kernels.multi_tensor_count_zeros(tensors, base)
