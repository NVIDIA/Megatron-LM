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

import mmap
import weakref
from collections.abc import Iterator
from contextlib import contextmanager
from itertools import chain
from typing import Any, NamedTuple

import torch
from torch import nn

from .parameter_group import (
    FsdpParameterGroup,
    get_containing_parameter_group,
    sync_model_weights_from_main_weights,
)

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


def _unregister_host_bytes(cudart: Any, address: int, _mapping: mmap.mmap) -> None:
    cudart.cudaHostUnregister(address)


def _pinned_host_bytes(nbytes: int) -> torch.Tensor:
    """Return ``nbytes`` of page-locked host memory backed by its own OS pages.

    Avoids PyTorch's power-of-two pinned allocator overhead across thousands of shards, while
    keeping the storage pointer page-aligned so ``is_pinned()`` and async DMA work directly.
    """
    size = -(-nbytes // mmap.PAGESIZE) * mmap.PAGESIZE
    mapping = mmap.mmap(-1, size)
    host = torch.frombuffer(mapping, dtype=torch.uint8, count=nbytes)
    cudart = torch.cuda.cudart()
    address = host.data_ptr()
    error = cudart.cudaHostRegister(address, size, 0)
    if error != cudart.cudaError.success:
        raise RuntimeError(
            f"cudaHostRegister of {size} bytes failed: {cudart.cudaGetErrorString(error)}"
        )
    # Keep mapping alive until unregistered; Python unmaps it once host and finalizer drop it.
    weakref.finalize(host, _unregister_host_bytes, cudart, address, mapping)
    return host


class _OffloadedStorage(NamedTuple):
    """A device storage, a byte view of it that survives resizing, and its pinned host copy."""

    storage: torch.UntypedStorage
    device_bytes: torch.Tensor
    host: torch.Tensor

    @staticmethod
    def create(storage: torch.UntypedStorage) -> "_OffloadedStorage":
        """Create an offloaded-storage pair with a persistent byte view and pinned host buffer."""
        nbytes = storage.nbytes()
        device_bytes = torch.empty(0, dtype=torch.uint8, device=storage.device)
        device_bytes.set_(storage, 0, (nbytes,), (1,))
        return _OffloadedStorage(storage, device_bytes, _pinned_host_bytes(nbytes))


class OptimizerStateHostOffload:
    """Keep an FSDP optimizer's main weights and state in pinned host memory between steps."""

    _prefetching: "weakref.WeakSet[OptimizerStateHostOffload]" = weakref.WeakSet()

    def __init__(self, optimizer: torch.optim.Optimizer) -> None:
        self.optimizer = optimizer
        self.offloaded = False
        self._copy_stream = torch.cuda.Stream()
        self._reload_done: torch.cuda.Event | None = None
        # StorageImpl address -> offload entry, reused across steps across in-place resizes.
        self._host: dict[int, _OffloadedStorage] = {}
        self._groups: dict[FsdpParameterGroup, list[tuple[int, torch.Tensor]]] = {}
        self._write_stream: torch.cuda.Stream | None = None
        self._staged: dict[int, tuple[torch.Tensor, list[tuple[torch.Tensor, int]]]] = {}
        self._ready: dict[FsdpParameterGroup, torch.cuda.Event] = {}

    @contextmanager
    def overlap_muon_step(self) -> Iterator[None]:
        """Overlap transfers only while Muon controls all accesses to its local shards."""
        optimizer = self.optimizer
        plan = getattr(optimizer, "_plan_storage_transfers", None)
        if (
            plan is None
            or not self.offloaded
            or optimizer._optimizer_step_pre_hooks
            or optimizer._optimizer_step_post_hooks
        ):
            yield
            return
        try:
            for group, tensors in plan():
                entries = []
                for tensor in tensors:
                    key = tensor.untyped_storage()._cdata
                    entry = self._host.get(key)
                    if (
                        entry is None
                        or tensor.nbytes != entry.host.numel()
                        or tensor.storage_offset()
                    ):
                        break
                    entries.append((key, tensor))
                else:
                    self._groups[group] = entries
            if self._groups:
                if self._write_stream is None:
                    self._write_stream = torch.cuda.Stream()
                optimizer._stager = self
            yield
        finally:
            if self._groups:
                torch.cuda.current_stream().wait_stream(self._copy_stream)
                if self._write_stream is not None:
                    torch.cuda.current_stream().wait_stream(self._write_stream)
                self._ready.clear()
                self._groups.clear()
                optimizer._stager = None

    def stage(self, group: FsdpParameterGroup, *, momentum: bool) -> None:
        """Copy each updated tensor after its final write. Retain it until zero_grad."""
        pairs = self._groups.get(group, ())
        pairs = pairs[1:] if momentum else pairs[:1]
        if pairs:
            stream = self._write_stream
            assert stream is not None
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                torch._foreach_copy_(
                    [self._host[key].host for key, _ in pairs],
                    [self._host[key].device_bytes for key, _ in pairs],
                    non_blocking=True,
                )
            for key, tensor in pairs:
                self._staged[key] = tensor, [(tensor, tensor._version)]
            # DTensor sharded parameters can be rebuilt from storage and not share
            # their version counter with the owning buffer.
            if not momentum:
                versions = self._staged[pairs[0][0]][1]
                for fp in group.fsdp_parameters:
                    param = fp.sharded
                    local = param._local_tensor
                    versions.extend(((param, param._version), (local, local._version)))
            else:
                for fp in group.fsdp_parameters:
                    state = self.optimizer.state.get(fp.sharded, {}).get("momentum_buffer")
                    if state is not None and state._local_tensor.numel():
                        key = state._local_tensor.untyped_storage()._cdata
                        if key in self._staged:
                            self._staged[key][1].append((state, state._version))

    def _storages(self) -> list[torch.UntypedStorage]:
        storages: dict[int, torch.UntypedStorage] = {}

        def add(tensor: torch.Tensor) -> None:
            tensor = getattr(tensor, "_local_tensor", tensor)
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

    @classmethod
    def _wait_prefetches(cls) -> None:
        for other in list(cls._prefetching):
            assert other._reload_done is not None
            torch.cuda.current_stream().wait_event(other._reload_done)
            other._reload_done = None
            other.offloaded = False
            cls._prefetching.discard(other)

    @torch.no_grad()
    def offload(self) -> None:
        """Copy main weights and optimizer state to pinned host memory and free GPU storage."""
        self._wait_prefetches()
        if self.offloaded:
            return
        stream = self._copy_stream
        stream.wait_stream(torch.cuda.current_stream())
        entries = []
        for storage in self._storages():
            entry = self._host.get(storage._cdata)
            if entry is None or entry.host.numel() != storage.nbytes():
                entry = _OffloadedStorage.create(storage)
            entries.append(entry)
        if entries:
            staged = {
                key
                for key, (tensor, versions) in self._staged.items()
                if tensor.untyped_storage()._cdata == key
                and all(alias._version == version for alias, version in versions)
            }
            self._staged.clear()
            pending = [
                entry
                for entry in entries
                if entry.storage._cdata not in staged
                or self._host.get(entry.storage._cdata) is not entry
            ]
            if pending:
                with torch.cuda.stream(stream):
                    torch._foreach_copy_(
                        [entry.host for entry in pending],
                        [entry.device_bytes for entry in pending],
                        non_blocking=True,
                    )
            for entry in entries:
                entry.device_bytes.record_stream(stream)
                entry.storage.resize_(0)
        self._host = {entry.storage._cdata: entry for entry in entries}
        self.offloaded = True

    def ensure_ready(self, group: FsdpParameterGroup) -> None:
        """Wait only for the chunk containing this group."""
        event = self._ready.pop(group, None)
        if event is not None:
            torch.cuda.current_stream().wait_event(event)

    def _reload_groups(self) -> None:
        stream = self._copy_stream
        lazy_keys = {key for group in self._groups.values() for key, _ in group}
        eager = [entry for key, entry in self._host.items() if key not in lazy_keys]
        for entry in self._host.values():
            entry.storage.resize_(entry.host.numel())

        stream.wait_stream(torch.cuda.current_stream())

        def upload(entries: list[_OffloadedStorage]) -> torch.cuda.Event:
            if entries:
                torch._foreach_copy_(
                    [entry.device_bytes for entry in entries],
                    [entry.host for entry in entries],
                    non_blocking=True,
                )
                for entry in entries:
                    entry.device_bytes.record_stream(stream)
            return stream.record_event()

        with torch.cuda.stream(stream):
            # Unrelated state must be ready before entering the optimizer. The
            # remaining transfers are joined by ensure_ready and by the step scope.
            self._reload_done = upload(eager)
            chunk: list[_OffloadedStorage] = []
            waiters: list[FsdpParameterGroup] = []
            nbytes = 0
            for group, pairs in self._groups.items():
                for key, _ in pairs:
                    entry = self._host[key]
                    chunk.append(entry)
                    nbytes += entry.host.numel()
                waiters.append(group)
                if nbytes >= 512 * 1024 * 1024:
                    self._ready.update(dict.fromkeys(waiters, upload(chunk)))
                    chunk, waiters, nbytes = [], [], 0
            if chunk:
                self._ready.update(dict.fromkeys(waiters, upload(chunk)))
        OptimizerStateHostOffload._prefetching.add(self)

    @torch.no_grad()
    def prefetch(self) -> None:
        """Start reloading on the copy stream; a later ``reload()`` waits for completion."""
        if not self.offloaded or self._reload_done is not None:
            return
        if self._groups:
            self._reload_groups()
            return
        device_bytes, host_bytes = [], []
        for entry in self._host.values():
            entry.storage.resize_(entry.host.numel())
            device_bytes.append(entry.device_bytes)
            host_bytes.append(entry.host)
        stream = self._copy_stream
        stream.wait_stream(torch.cuda.current_stream())
        if device_bytes:
            with torch.cuda.stream(stream):
                torch._foreach_copy_(device_bytes, host_bytes, non_blocking=True)
            for tensor in device_bytes:
                tensor.record_stream(stream)
        self._reload_done = stream.record_event()
        OptimizerStateHostOffload._prefetching.add(self)

    @torch.no_grad()
    def reload(self) -> None:
        """Wait for any in-flight prefetch across chained optimizers, starting one if needed."""
        if self.offloaded and self._reload_done is None:
            self.prefetch()
        self._wait_prefetches()
