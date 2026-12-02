# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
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

"""Optimizer adapter for the minimal Megatron-FSDP path."""

from itertools import chain
from typing import Any, NamedTuple

import torch
from torch import nn

from .parameter_group import get_containing_parameter_group, sync_model_weights_from_main_weights

__all__ = ["OptimizerStateHostOffload", "fully_shard_optimizer", "init_optimizer_state"]


def init_optimizer_state(optimizer: torch.optim.Optimizer) -> None:
    """Allocate optimizer state so a DCP load has DTensors to fill.

    :func:`~torch.distributed.checkpoint.state_dict.get_optimizer_state_dict` initializes empty
    optimizer state via torch's ``_init_optim_state``, but that assigns a parameter-dtype gradient.
    A Megatron-FSDP sharded parameter advertises the FSDP gradient dtype through ``grad_dtype``,
    which differs from the (main-weight) parameter dtype under mixed precision, and rejects a
    mismatched gradient. So initialize the state here with a ``grad_dtype``-matched zero gradient;
    the subsequent load overwrites it. This is a no-op once the state exists (for example after a
    training step).

    TODO: this function becomes unnecessary once torch's ``_init_optim_state`` honors a parameter's
    ``grad_dtype`` when it allocates the placeholder gradient (``torch.zeros_like(param)`` in
    ``torch/distributed/checkpoint/state_dict.py``); an upstream issue is being filed.

    Args:
        optimizer: Optimizer whose (possibly empty) state should be materialized.
    """
    if optimizer.state:
        return
    for group in optimizer.param_groups:
        for param in group["params"]:
            if param.grad is None:
                grad_dtype = getattr(param, "grad_dtype", None) or param.dtype
                param.grad = torch.zeros_like(param, dtype=grad_dtype)
    optimizer.step()
    optimizer.zero_grad()


def fully_shard_optimizer(
    optimizer: torch.optim.Optimizer, *, precision_aware: bool = False
) -> None:
    """Attach FSDP-aware step hooks to an optimizer instance.

    The adapted optimizer preserves its existing parameter groups, temporarily
    casts gradients around optimizer steps for FSDP sharded parameters whose
    data dtype differs from their grad dtype unless the optimizer is precision
    aware, and refreshes compute weights after each optimizer step.

    Alternatives considered:
        - Monkey-patching optimizer methods directly on the instance. This is
          more invasive and harder to compose than hooks.
        - Generating an FSDP-specific subclass per ``torch.optim.Optimizer``.
          This adds extra class-generation machinery, but would let us
          instrument ``zero_grad`` and ``__init__`` as well as ``step`` if needed.
        - Casting from ``main_grad.dtype`` to ``main_weight.dtype`` after the
          last microbatch and casting back before the first microbatch. This
          should be done from a root post-backward callback if needed later, so
          users do not need to call ``fully_shard_optimizer`` on an existing
          ``torch.optim.Optimizer``.
        - Letting the user set ``main_weight`` and ``main_grad`` to the same
          dtype. This is enough for an FSDP2 drop-in replacement path and lets
          optimizers stay unaware of FSDP precision handling.

    Args:
        optimizer: Optimizer instance to adapt in place.
        precision_aware: Whether the optimizer accepts FSDP's mixed-precision
            gradients without temporary casting.
    """

    class CastedGrad(NamedTuple):
        """Original grad tensor temporarily replaced during an optimizer step."""

        parameter: nn.Parameter
        original_grad: torch.Tensor

    def set_grad(parameter: nn.Parameter, grad: torch.Tensor) -> None:
        """Install a grad with matching grad_dtype on a sharded parameter."""
        # Clear the existing grad before switching grad_dtype; the sharded
        # parameter cannot advertise a new grad dtype while the old grad
        # object with the previous dtype is still attached.
        parameter.grad = None
        parameter.grad_dtype = grad.dtype
        parameter.grad = grad

    casted_grads: list[CastedGrad] = []

    def step_pre_hook(
        hooked_optimizer: torch.optim.Optimizer, args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> None:
        closure = kwargs.get("closure")
        if closure is None and len(args) > 1:
            closure = args[1]
        if closure is not None:
            # Step hooks run outside the base optimizer step, but closures run inside it.
            # We need to cast grads after the closure materializes them and before the
            # optimizer consumes them, which this hook-only adapter cannot intercept.
            raise NotImplementedError(
                "fully_shard_optimizer does not support optimizer.step closures."
            )
        assert not casted_grads
        for group in hooked_optimizer.param_groups:
            for parameter in group["params"]:
                if not isinstance(parameter, nn.Parameter):
                    raise TypeError(
                        "fully_shard_optimizer expected optimizer param groups to contain "
                        f"nn.Parameter values, got {type(parameter)!r}."
                    )
                if precision_aware or get_containing_parameter_group(parameter) is None:
                    continue
                if parameter.grad is None:
                    continue
                if parameter.grad.dtype == parameter.dtype:
                    continue

                casted_grads.append(CastedGrad(parameter, parameter.grad))
                set_grad(parameter, parameter.grad.to(dtype=parameter.dtype))

    def step_post_hook(
        hooked_optimizer: torch.optim.Optimizer, args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> None:
        del args, kwargs
        for parameter, original_grad in casted_grads:
            set_grad(parameter, original_grad)
        casted_grads.clear()

        sync_model_weights_from_main_weights(
            chain.from_iterable(group["params"] for group in hooked_optimizer.param_groups)
        )

    optimizer.register_step_pre_hook(step_pre_hook)
    optimizer.register_step_post_hook(step_post_hook)


class _CopyStreams:
    """Side stream and last host-to-device copy event shared by every offload instance.

    Chained optimizers share FSDP main weights, and whichever instance offloads a shared storage
    first also reloads it. One stream orders all instances' copies, and waiting for the last
    reload event makes every reloaded storage resident, whichever instance owns it, without also
    waiting for device-to-host copies enqueued after it.
    """

    stream: torch.cuda.Stream | None = None
    reload_done: torch.cuda.Event | None = None

    @classmethod
    def get(cls) -> torch.cuda.Stream:
        """Return the shared side stream, created on first use."""
        if cls.stream is None:
            cls.stream = torch.cuda.Stream()
        return cls.stream


class OptimizerStateHostOffload:
    """Keep an FSDP optimizer's main weights and state in pinned host memory between steps.

    Between optimizer steps, forward and backward read only the compute weights and gradients.
    The FP32 main weights and the optimizer state (for example Muon momentum or Adam moments)
    sit idle on the GPU for the whole step. ``offload()`` copies each of their storages to a
    pinned host buffer and frees the device memory; ``prefetch()`` reallocates the storages and
    starts copying the bytes back, and ``reload()`` makes the current stream wait for them. All
    resize the existing storages in place, so the sharded parameters, optimizer-state tensors
    and DBuffer views that alias them stay valid.

    Main weights that also serve as compute weights (same dtype and placements) stay on the
    GPU. Copies run on a side stream after the work queued so far, so they overlap whatever the
    current stream does next; memory released by an offload is recorded on that stream, so the
    caching allocator reuses it only after the copy.

    Several optimizers may hold parameters of one FSDP parameter group and so share its main
    weights. Whichever offloads first owns the shared storage until it reloads it; the others
    skip storages that are already offloaded. Reload all of them before stepping any.
    ``offload(state_only=True)`` offloads only the optimizer state, which no other optimizer and
    nothing outside the optimizer step reads, so it may run right after this optimizer's step;
    the main weights are also the model's parameters and stay until a full ``offload()``.
    """

    def __init__(self, optimizer: torch.optim.Optimizer) -> None:
        self.optimizer = optimizer
        # StorageImpl address -> (storage, byte view of it, pinned host bytes) for every storage
        # offloaded so far. Keyed by the StorageImpl, which an in-place resize keeps, rather than
        # by the Python storage wrapper. The view and host buffer are reused across steps.
        self._buffers: dict[int, tuple[torch.UntypedStorage, torch.Tensor, torch.Tensor]] = {}
        # StorageImpl addresses whose bytes are on the host now.
        self._on_host: set[int] = set()
        # Addresses whose host-to-device copies prefetch() enqueued and reload() has not awaited.
        self._reloading: set[int] = set()

    @property
    def offloaded(self) -> bool:
        """Whether any storage is on the host or not yet awaited after a prefetch."""
        return bool(self._on_host or self._reloading)

    def _storages(self, state_only: bool = False) -> list[torch.UntypedStorage]:
        """Device storages of the main weights and optimizer state, each listed once."""
        storages: dict[int, torch.UntypedStorage] = {}

        def add(tensor: torch.Tensor) -> None:
            if hasattr(tensor, "to_local"):
                tensor = tensor.to_local()
            if not tensor.is_cuda:
                return
            storage = tensor.untyped_storage()
            if storage.nbytes() > 0:
                storages.setdefault(storage._cdata, storage)

        for group in self.optimizer.param_groups:
            for parameter in group["params"]:
                parameter_group = get_containing_parameter_group(parameter)
                if (
                    not state_only
                    and parameter_group is not None
                    and parameter_group.main_weight is not parameter_group.model_weight
                ):
                    add(parameter_group.main_weight.local_buffer)
                for value in self.optimizer.state.get(parameter, {}).values():
                    if isinstance(value, torch.Tensor):
                        add(value)
        return list(storages.values())

    def _buffer(self, storage: torch.UntypedStorage) -> tuple[torch.Tensor, torch.Tensor]:
        """Byte view of ``storage`` and its pinned host buffer, allocated on first use."""
        key = storage._cdata
        nbytes = storage.nbytes()
        entry = self._buffers.get(key)
        if entry is None or entry[2].numel() != nbytes:
            view = torch.empty(0, dtype=torch.uint8, device=storage.device)
            view.set_(storage, 0, (nbytes,), (1,))
            host = torch.empty(nbytes, dtype=torch.uint8, pin_memory=True)
            entry = (storage, view, host)
            self._buffers[key] = entry
        return entry[1], entry[2]

    @torch.no_grad()
    def offload(self, state_only: bool = False) -> None:
        """Copy the main weights and optimizer state to the host and free their GPU memory.

        With ``state_only``, leave the main weights on the GPU.
        """
        # Storages reloaded by a prefetch that nobody awaited (a skipped update) are resident
        # again; their host-to-device copies precede the copies below on the side stream.
        self._reloading.clear()
        storages = self._storages(state_only)
        if not state_only:
            # Drop buffers of storages the optimizer no longer holds (for example state replaced
            # by a checkpoint load), so their cached views do not keep them allocated.
            keep = self._on_host | {storage._cdata for storage in storages}
            self._buffers = {key: entry for key, entry in self._buffers.items() if key in keep}
        if not storages:
            return
        stream = _CopyStreams.get()
        stream.wait_stream(torch.cuda.current_stream())
        views, hosts = zip(*(self._buffer(storage) for storage in storages))
        with torch.cuda.stream(stream):
            torch._foreach_copy_(hosts, views, non_blocking=True)
        for storage, view in zip(storages, views):
            view.record_stream(stream)
            storage.resize_(0)
            self._on_host.add(storage._cdata)

    @torch.no_grad()
    def prefetch(self) -> None:
        """Start reloading on the side stream; a later ``reload()`` waits for it.

        Call once the memory is free (after the last backward of a step), early enough to
        overlap the copies with the work before the optimizer step, such as the last gradient
        reductions and the gradient norm.
        """
        if not self._on_host:
            return
        stream = _CopyStreams.get()
        # The storages are reallocated in the current stream's order; the copies follow
        # both that and the earlier device-to-host copies on the side stream.
        stream.wait_stream(torch.cuda.current_stream())
        entries = [self._buffers[key] for key in self._on_host]
        for storage, _, host in entries:
            storage.resize_(host.numel())
        views = [view for _, view, _ in entries]
        with torch.cuda.stream(stream):
            torch._foreach_copy_(views, [host for _, _, host in entries], non_blocking=True)
            _CopyStreams.reload_done = stream.record_event()
        for view in views:
            view.record_stream(stream)
        self._reloading |= self._on_host
        self._on_host.clear()

    @torch.no_grad()
    def reload(self) -> None:
        """Make the offloaded storages resident and the current stream wait for their bytes.

        Also waits for storages that other instances prefetched, which may include main weights
        shared with this optimizer.
        """
        self.prefetch()
        if _CopyStreams.reload_done is not None:
            torch.cuda.current_stream().wait_event(_CopyStreams.reload_done)
        self._reloading.clear()
