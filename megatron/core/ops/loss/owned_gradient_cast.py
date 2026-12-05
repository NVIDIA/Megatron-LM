# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Adapted from NVIDIA-NeMo/nv-mistralai-megatron, revision e32d639c20, megatron/core/fusions/owned_gradient_cast.py.
# Source: https://github.com/NVIDIA-NeMo/nv-mistralai-megatron/commit/e32d639c20
# License: BSD-3-Clause (repository LICENSE).

"""Geometric cast for a CE gradient with explicitly private storage.

The full FP32 allocation remains live. This removes the *additional* full BF16
allocation, not half of the original storage. Registration is restricted to the
existing private-logits CE contract; arbitrary gradients must never be registered.
"""

import threading

import torch

_pending = {}
_lock = threading.Lock()
_casts = 0
_last_rejection = None


def register_private_gradient(gradient: torch.Tensor) -> None:
    """Transfer a privately owned, contiguous CUDA FP32 CE gradient to one cast.

    Unconsumed ownership expires at the end of this autograd graph task. Keeping
    the storage alive also prevents allocator pointer reuse from matching a token.
    """
    if not (
        gradient.is_cuda
        and gradient.dtype == torch.float32
        and gradient.is_contiguous()
        and gradient.storage_offset() == 0
    ):
        return
    storage = gradient.untyped_storage()
    key = (gradient.device, storage._cdata)
    token = [storage, gradient.numel(), gradient._version]
    with _lock:
        if key in _pending:
            raise RuntimeError('Private gradient storage registered twice')
        _pending[key] = token

    def expire():
        with _lock:
            if _pending.get(key) is token:
                del _pending[key]

    torch.autograd.Variable._execution_engine.queue_callback(expire)


def cast_private_gradient(
    gradient: torch.Tensor, dtype: torch.dtype, *, workspace_bytes: int = 64 * 2**20
) -> torch.Tensor:
    """Pack registered FP32 gradients into BF16; otherwise preserve the input.

    After packing k elements, the source interval [k, 2k) occupies bytes [4k, 8k),
    while its destination occupies [2k, 4k). These intervals do not overlap. That
    destination overwrites only FP32 elements already consumed by earlier copies.
    Start with a two-byte temporary for the first element, then double k on one
    CUDA stream. This needs O(log N) launches and no full-sized cast workspace.
    The workspace_bytes argument is an upper bound; only two logical bytes are
    needed (the allocator rounds up). The full original FP32 storage stays live.
    """
    global _casts, _last_rejection
    if not (
        gradient.is_cuda
        and gradient.dtype == torch.float32
        and dtype == torch.bfloat16
        and gradient.is_contiguous()
        and gradient.storage_offset() == 0
    ):
        return gradient.to(dtype)
    key = (gradient.device, gradient.untyped_storage()._cdata)
    with _lock:
        token = _pending.pop(key, None)
    if token is None:
        _last_rejection = {
            'reason': 'storage_not_registered',
            'key': str(key),
            'pending': str(list(_pending)),
        }
        return gradient.to(dtype)
    # The expiry closure outlives the output-head backward. Release its strong
    # storage reference now so logits can be freed before transformer backward.
    token[0] = None
    if tuple(token[1:]) != (gradient.numel(), gradient._version):
        _last_rejection = {
            'reason': 'size_or_version',
            'expected': token[1:],
            'actual': [gradient.numel(), gradient._version],
        }
        return gradient.to(dtype)
    if workspace_bytes < 2:
        raise ValueError('Cast workspace must hold at least one BF16 element')
    flat = gradient.view(-1)
    packed = gradient.view(torch.bfloat16).view(-1)[: gradient.numel()]
    packed[:1].copy_(flat[:1].to(dtype))
    start = 1
    while start < gradient.numel():
        stop = min(2 * start, gradient.numel())
        # Destination end <= source start in bytes, including the final tail.
        packed[start:stop].copy_(flat[start:stop])
        start = stop
    _casts += 1
    return packed.view(gradient.shape)


def private_cast_statistics() -> dict:
    """Return activation and ownership-lifetime evidence for integration tests."""
    with _lock:
        return {
            'casts': _casts,
            'pending_storages': len(_pending),
            'last_rejection': _last_rejection,
        }
