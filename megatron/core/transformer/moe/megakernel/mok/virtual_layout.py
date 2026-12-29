# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""MoK descriptors for the native and MoonEP replica slots in physical expert order."""

import torch

from megatron.core.transformer.moe.megakernel.mok.weights import (
    _address_table,
    _parameter_storage_attr,
    _storage_view,
)
from megatron.core.transformer.moe.megakernel.parameter_bridge import main_grad_buffer


def _owner_members(params, native):
    """Recover each native matrix address while reusing MoK's existing scale conversion."""
    members = []
    for i, param in enumerate(params):
        row = _parameter_storage_attr(param, "rowwise_data")
        if native.scale is None:
            storage = param if row is None else row
            members.append(_storage_view(storage, param.shape, dtype=torch.bfloat16, name="owner"))
            continue
        col = _parameter_storage_attr(param, "columnwise_data")
        members.append(
            (
                _storage_view(row, param.shape, dtype=torch.float8_e4m3fn, name="owner rowwise"),
                native.scale_tensors[i],
                _storage_view(col, param.shape, dtype=torch.float8_e4m3fn, name="owner columnwise"),
                native.transposed_scale_tensors[i],
                True,
            )
        )
    return tuple(members)


class MoKVirtualLayout:
    """Exchange replicas through MoonEP while leaving MoK and the optimizer on their native APIs."""

    def __init__(self, config, group, num_local_experts, *, cutemok=None) -> None:
        from megatron.core.transformer.moe.mok_virtual_experts import MoKVirtualExperts

        if cutemok is None:
            try:
                from mok import ops
                from mok.functional import make_split_routed_weight, split_grouped_routed_weight
            except ImportError as exc:
                raise ImportError(
                    "MoK virtual experts require mok.functional.make_split_routed_weight and "
                    "split_grouped_routed_weight. Install the standalone MoK version in "
                    "megatron/core/transformer/moe/README.md."
                ) from exc
            self._make_split_routed_weight = make_split_routed_weight
            self._split_grouped_routed_weight = split_grouped_routed_weight
            self._make_grad_table = ops.make_routed_d_weight_storage_table
        else:
            # Config validation restricts this path to BF16. Both grouped owners and the
            # replica arena are [E, rows, cols]; unbind produces zero-copy per-slot views.
            self._split_grouped_routed_weight = torch.Tensor.unbind
            self._make_split_routed_weight = cutemok.CuteMoKSplitWeight.from_experts
            self._make_grad_table = _address_table
        self.transport = MoKVirtualExperts(config, group, num_local_experts)
        self.clear()

    def clear(self):
        """Drop views and descriptors tied to the previous owner storage."""
        self.transport.clear()
        self.native_views = None
        self.owner_members = None
        self.weight_descriptors = None
        self.grad_fingerprint = None
        self.grad_tables = None

    def prepare_weights(self, module, plan, native_views, *, backward):
        """Publish replica weights and return MoK descriptors in physical slot order."""
        # MoK refreshes its converted scales in place after an optimizer update. A new native
        # view may also change a backing address, e.g. on model reload; rebuild descriptors then.
        if self.native_views is None or any(
            view is not cached for view, cached in zip(native_views, self.native_views, strict=True)
        ):
            self.native_views = native_views
            self.owner_members = tuple(
                (
                    self._split_grouped_routed_weight(native)
                    if module.native_single_grouped_weights
                    else _owner_members(params, native)
                )
                for params, native in zip(
                    (module.routed_fc1_parameters, module.routed_fc2_parameters),
                    native_views,
                    strict=True,
                )
            )
            self.weight_descriptors = None
        slots = self.transport.prepare_weights(plan, self.owner_members, backward=backward)
        if self.weight_descriptors is None:
            self.weight_descriptors = tuple(
                self._make_split_routed_weight(owner + self._split_grouped_routed_weight(slot))
                for owner, slot in zip(self.owner_members, slots, strict=True)
            )
        return self.weight_descriptors

    @staticmethod
    def validate_main_grad_dtypes(grads):
        """The replica arena and the backend's shared and routed FCs use one FP32 dtype."""
        if any(grad is not None and grad.dtype != torch.float32 for grad in grads):
            raise ValueError("MoK virtual experts require FP32 main gradients for all FC weights.")

    def main_grad_arguments(self, module):
        """Use optimizer gradients for native slots and clearable arena gradients for replicas."""
        owners = tuple(
            tuple(main_grad_buffer(p) for p in params)
            for params in (module.routed_fc1_parameters, module.routed_fc2_parameters)
        )
        shared = tuple(
            main_grad_buffer(p) if p is not None else None
            for p in (module.shared_fc1_weight, module.shared_fc2_weight)
        )
        # DDP may have rebound a buffer since forward. Never construct a mixed address table.
        self.validate_main_grad_dtypes((*owners[0], *owners[1], *shared))
        if module.native_single_grouped_weights:
            owners = tuple(group[0].unbind() for group in owners)
        physical = tuple(
            owner + slot.unbind()
            for owner, slot in zip(owners, self.transport.gradient_slots(), strict=True)
        )
        fingerprint = tuple((g.data_ptr(), g.dtype, g.shape) for group in physical for g in group)
        if fingerprint != self.grad_fingerprint:
            self.grad_tables = tuple(self._make_grad_table(list(group)) for group in physical)
            self.grad_fingerprint = fingerprint
        grads = (shared[0], owners[0][0], shared[1], owners[1][0])
        return grads, self.grad_tables, owners
