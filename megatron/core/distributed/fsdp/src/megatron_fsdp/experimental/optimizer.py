# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

import weakref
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


_PAGE_BYTES = 4096


def _pinned_host_bytes(nbytes: int) -> torch.Tensor:
    """Return ``nbytes`` of page-locked host memory, pinned in whole pages of its own.

    PyTorch's pinned host allocator rounds every request up to a power of two. For the
    thousands of main-weight and optimizer-state shards of a large model that adds about a
    third to the host memory, so register an ordinary host allocation instead. The
    registered pages hold nothing else, because CUDA rejects registering a page twice.
    """
    size = -(-nbytes // _PAGE_BYTES) * _PAGE_BYTES
    backing = torch.empty(size + _PAGE_BYTES, dtype=torch.uint8)
    offset = -backing.data_ptr() % _PAGE_BYTES
    host = backing[offset : offset + nbytes]
    cudart = torch.cuda.cudart()
    address = host.data_ptr()
    error = cudart.cudaHostRegister(address, size, 0)
    if error != cudart.cudaError.success:
        raise RuntimeError(
            f"cudaHostRegister of {size} bytes failed: {cudart.cudaGetErrorString(error)}"
        )
    # Unregister before the bytes are freed: only the returned view holds them.
    weakref.finalize(host, cudart.cudaHostUnregister, address)
    return host


class _OffloadedStorage(NamedTuple):
    """A device storage, a byte view of it that survives resizing, and its pinned host copy."""

    storage: torch.UntypedStorage
    device_bytes: torch.Tensor
    host: torch.Tensor

    @staticmethod
    def create(storage: torch.UntypedStorage) -> "_OffloadedStorage":
        """Pin a host buffer of the storage's size and view the storage as bytes."""
        nbytes = storage.nbytes()
        device_bytes = torch.empty(0, dtype=torch.uint8, device=storage.device)
        device_bytes.set_(storage, 0, (nbytes,), (1,))
        return _OffloadedStorage(storage, device_bytes, _pinned_host_bytes(nbytes))


class OptimizerStateHostOffload:
    """Keep an FSDP optimizer's main weights and state in pinned host memory between steps.

    Between optimizer steps, forward and backward read only the compute weights and gradients.
    The FP32 main weights and the optimizer state (for example Muon momentum or Adam moments)
    sit idle on the GPU for the whole step. ``offload()`` copies each of their storages to a
    pinned host buffer and frees the device memory; ``reload()`` reallocates the storages and
    copies the bytes back. Both resize the existing storages in place, so the sharded
    parameters, optimizer-state tensors and DBuffer views that alias them stay valid.

    Main weights that also serve as compute weights (same dtype and placements) stay on the
    GPU. Device-to-host copies run on a side stream after the work queued so far, so they
    overlap whatever the current stream does next (the next forward); the released memory is
    recorded on that stream, so the caching allocator reuses it only after the copy. Reloads
    run on the current stream after the last offload's copies.

    Several optimizers may hold parameters of one FSDP parameter group and so share its main
    weights. Whichever offloads first owns the shared storage until its own ``reload()``; the
    others skip storages that are already offloaded. Reload all of them before stepping any:
    ``reload()`` therefore waits for every instance's ``prefetch()`` still in flight.
    """

    # Instances whose prefetch() copies have not been awaited yet.
    _prefetching: "weakref.WeakSet[OptimizerStateHostOffload]" = weakref.WeakSet()

    def __init__(self, optimizer: torch.optim.Optimizer) -> None:
        self.optimizer = optimizer
        self.offloaded = False
        self._copy_stream: torch.cuda.Stream | None = None
        self._offload_done: torch.cuda.Event | None = None
        # Set by prefetch() while its host-to-device copies are in flight on the side stream.
        self._reload_done: torch.cuda.Event | None = None
        # StorageImpl address -> its offload entry, kept across steps. Keyed by the StorageImpl,
        # which an in-place resize keeps, rather than by the Python storage wrapper.
        self._host: dict[int, _OffloadedStorage] = {}

    def _storages(self) -> list[torch.UntypedStorage]:
        """Device storages of the main weights and optimizer state, each listed once."""
        storages: dict[int, torch.UntypedStorage] = {}

        def add(tensor: torch.Tensor) -> None:
            # A DTensor's local tensor, without the autograd function behind to_local().
            if hasattr(tensor, "_local_tensor"):
                tensor = tensor._local_tensor
            elif hasattr(tensor, "to_local"):
                tensor = tensor.to_local()
            if not tensor.is_cuda:
                return
            storage = tensor.untyped_storage()
            if storage.nbytes() > 0:
                storages.setdefault(storage._cdata, storage)

        for group in self.optimizer.param_groups:
            for parameter in group["params"]:
                parameter_group = get_containing_parameter_group(parameter)
                if parameter_group is not None and (
                    parameter_group.main_weight is not parameter_group.model_weight
                ):
                    add(parameter_group.main_weight.local_buffer)
                for value in self.optimizer.state.get(parameter, {}).values():
                    if isinstance(value, torch.Tensor):
                        add(value)
        return list(storages.values())

    def _side_stream(self) -> torch.cuda.Stream:
        if self._copy_stream is None:
            self._copy_stream = torch.cuda.Stream()
        return self._copy_stream

    @torch.no_grad()
    def offload(self) -> None:
        """Copy the main weights and optimizer state to the host and free their GPU memory.

        Thousands of storages go to the host at every step, so the per-storage host work is
        kept small: each storage keeps its byte view and pinned buffer across steps, and one
        foreach call issues all copies.
        """
        if self._reload_done is not None:
            # Prefetched but never awaited (no update ran, for example a skipped step): the
            # storages already hold the reloaded bytes. The copies below follow the prefetch
            # on the same side stream.
            self._finish_prefetch()
        if self.offloaded:
            return
        stream = self._side_stream()
        stream.wait_stream(torch.cuda.current_stream())
        entries = []
        # State created since the last offload (for example by the first step) gets an entry.
        for storage in self._storages():
            entry = self._host.get(storage._cdata)
            if entry is None or entry.host.numel() != storage.nbytes():
                entry = _OffloadedStorage.create(storage)
            entries.append(entry)
        if entries:
            with torch.cuda.stream(stream):
                torch._foreach_copy_(
                    [entry.host for entry in entries],
                    [entry.device_bytes for entry in entries],
                    non_blocking=True,
                )
            for entry in entries:
                # The memory freed below may be reused only after the copy has read it.
                entry.device_bytes.record_stream(stream)
                entry.storage.resize_(0)
        self._offload_done = stream.record_event()
        self._host = {entry.storage._cdata: entry for entry in entries}
        self.offloaded = True

    def _reallocate(self) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        """Resize every offloaded storage back in the current stream's order."""
        device_bytes, host_bytes = [], []
        for entry in self._host.values():
            entry.storage.resize_(entry.host.numel())
            device_bytes.append(entry.device_bytes)
            host_bytes.append(entry.host)
        return device_bytes, host_bytes

    @torch.no_grad()
    def prefetch(self) -> None:
        """Start reloading on the side stream; a later ``reload()`` waits for it.

        Call once the memory is free (after the last backward of a step), early enough to
        overlap the copies with the remaining work before the optimizer step, such as the
        last gradient reductions and the gradient norm and clipping, which read only gradients.
        """
        if not self.offloaded or self._reload_done is not None:
            return
        stream = self._side_stream()
        # The storages are reallocated in the current stream's order; the copies follow
        # both that and the last offload's device-to-host copies on the side stream.
        stream.wait_stream(torch.cuda.current_stream())
        device_bytes, host_bytes = self._reallocate()
        if device_bytes:
            with torch.cuda.stream(stream):
                torch._foreach_copy_(device_bytes, host_bytes, non_blocking=True)
            for tensor in device_bytes:
                tensor.record_stream(stream)
        self._reload_done = stream.record_event()
        OptimizerStateHostOffload._prefetching.add(self)

    def _finish_prefetch(self) -> None:
        """Order the current stream after this instance's prefetch copies."""
        torch.cuda.current_stream().wait_event(self._reload_done)
        self._reload_done = None
        self.offloaded = False
        OptimizerStateHostOffload._prefetching.discard(self)

    @torch.no_grad()
    def reload(self) -> None:
        """Reallocate the offloaded storages on the GPU and copy their bytes back.

        Also waits for every other instance's prefetch still in flight, since chained
        optimizers may share FSDP main weights.
        """
        for other in list(OptimizerStateHostOffload._prefetching):
            other._finish_prefetch()
        if not self.offloaded:
            return
        if self._offload_done is not None:
            torch.cuda.current_stream().wait_event(self._offload_done)
        device_bytes, host_bytes = self._reallocate()
        if device_bytes:
            torch._foreach_copy_(device_bytes, host_bytes, non_blocking=True)
        self.offloaded = False
