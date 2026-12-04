# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""O(1) layer-shared transient checkpoint scratch pool for KDA activation recomputation.

Under `--recompute-granularity selective --recompute-modules gdn` or
`--recompute-granularity full`, Megatron-LM wraps each KDA layer inside
`te.pytorch.checkpoint` / `torch.utils.checkpoint`:
  1. Forward #1 executes under `torch.no_grad()` (or non-reentrant checkpoint
     capture) and discards internal activations.
  2. During backward, each layer replays Forward #2 under `torch.enable_grad()`
     and immediately runs Backward for that single layer.

With stock `checkpoint_every_n_tokens=0`, Backward launches a third full forward
recurrence (`kda_recompute_f16`) per layer. `TransientCkptPool` eliminates that
third pass with O(1) VRAM across depth by writing `checkpoint_every_n_tokens=16`
into a single layer-shared scratch slot during Forward #2 and releasing the slot
immediately in Backward before the preceding layer replays.
"""

from __future__ import annotations

from typing import Callable, Dict, Optional, Tuple

import torch


def is_nonreentrant_ckpt_first_pass() -> bool:
    """Return True when inside `torch.utils.checkpoint(..., use_reentrant=False)` Forward #1."""
    try:
        from torch.utils.checkpoint import _get_autocast_kwargs  # noqa: F401
        from torch.autograd.graph import _is_checkpoint_valid  # noqa: F401
    except Exception:
        pass
    try:
        import torch.utils.checkpoint as _ckpt

        # PyTorch's non-reentrant checkpoint installs a saved_tensors_hooks frame that
        # records outputs as recomputable during Forward #1.
        get_hooks = getattr(torch._C, "_get_saved_tensors_hooks", None)
        if get_hooks is not None:
            pack_hook, _ = get_hooks()
            if pack_hook is not None and "checkpoint" in getattr(pack_hook, "__qualname__", "").lower():
                return True
        _ = _ckpt
    except Exception:
        pass
    return False


def is_outer_checkpoint_first_pass() -> bool:
    """Return True when executing Forward #1 under outer activation checkpointing."""
    return (not torch.is_grad_enabled()) or is_nonreentrant_ckpt_first_pass()


class TransientCkptPool:
    """Single-slot (O(1) memory across all KDA layers) reusable GPU checkpoint scratch buffer.

    Under sequential per-layer activation checkpointing (`recompute_modules=["gdn"]` or
    `recompute_granularity="full"`), layer L acquires the slot in Forward #2 and
    immediately releases it in Backward(L) before layer L-1 begins Forward #2.
    If nested or overlapping calls occur outside sequential checkpointing, `acquire`
    seamlessly allocates a standalone non-aliased tensor to guarantee correctness.
    """

    def __init__(self) -> None:
        self._bufs: Dict[int, torch.Tensor] = {}
        self._in_use: Dict[int, bool] = {}
        self._pending_ctx: Dict[int, Optional[torch.Tensor]] = {}

    @staticmethod
    def _dev_idx(device: torch.device) -> int:
        if device.type != "cuda":
            return -1
        return device.index if device.index is not None else torch.cuda.current_device()

    def set_pending_ctx(self, device: torch.device, ctx_buf: Optional[torch.Tensor]) -> None:
        self._pending_ctx[self._dev_idx(device)] = ctx_buf

    def pop_pending_ctx(self, device: torch.device) -> Optional[torch.Tensor]:
        return self._pending_ctx.pop(self._dev_idx(device), None)

    def acquire(
        self,
        num_rows: int,
        ho: int,
        v_dim: int,
        k_dim: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> Tuple[torch.Tensor, bool]:
        """Acquire the shared scratch slot as `(view, owns_slot)`.

        Returns `owns_slot=False` with a fresh standalone allocation if the slot is
        currently held by an outer/nested call.
        """
        dev_idx = self._dev_idx(device)
        elem_size = torch.empty((), dtype=dtype).element_size()
        need_bytes = num_rows * ho * v_dim * k_dim * elem_size
        if self._in_use.get(dev_idx, False):
            return torch.empty((num_rows, ho, v_dim, k_dim), dtype=dtype, device=device), False
        buf = self._bufs.get(dev_idx)
        if buf is None or buf.numel() < need_bytes:
            buf = torch.empty(need_bytes, dtype=torch.uint8, device=device)
            self._bufs[dev_idx] = buf
        self._in_use[dev_idx] = True
        view = buf[:need_bytes].view(dtype).view(num_rows, ho, v_dim, k_dim)
        return view, True

    def release(self, device: torch.device, force: bool = False) -> None:
        dev_idx = self._dev_idx(device)
        if force or self._in_use.get(dev_idx, False):
            self._in_use[dev_idx] = False

    def clear(self) -> None:
        self._bufs.clear()
        self._in_use.clear()
        self._pending_ctx.clear()


GLOBAL_TRANSIENT_CKPT_POOL = TransientCkptPool()


def should_use_transient_ckpt(config, recompute_gdn: bool, training: bool) -> bool:
    """Return True when transient checkpointing should activate for a KDA layer."""
    if not training:
        return False
    if not getattr(config, "kda_transient_ckpt", False):
        return False
    return bool(recompute_gdn or getattr(config, "recompute_granularity", None) == "full")


def transient_ckpt_cadence(
    *,
    use_transient_ckpt: bool,
    replay_cadence_tokens: int = 16,
) -> int:
    """Select KDA internal checkpoint cadence for the current autograd phase.

    - Forward #1 (`no_grad` / non-reentrant first pass): returns `0` (0 MiB persistent VRAM).
    - Forward #2 (backward replay under `enable_grad`): returns `replay_cadence_tokens` (16),
      eliminating the redundant third `kda_recompute_f16` forward recurrence.
    """
    if not use_transient_ckpt:
        return 0
    return 0 if is_outer_checkpoint_first_pass() else replay_cadence_tokens
