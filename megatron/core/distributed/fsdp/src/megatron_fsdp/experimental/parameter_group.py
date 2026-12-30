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

"""Parameter-group runtime state for the minimal Megatron-FSDP path."""

from collections.abc import Iterable
from contextlib import nullcontext
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast
from weakref import ReferenceType, ref

import torch
import torch.distributed._symmetric_memory as symm_mem
from torch import nn
from torch.distributed import DeviceMesh
from torch.distributed.tensor import Partial, Replicate
from torch.distributed.tensor.placement_types import Placement

from ..mixed_precision import MixedPrecisionPolicy
from ..utils import HAVE_TE
from . import layout_builder
from .dbuffer import DBuffer
from .layout import GlobalLayout
from .module_utils import copy_parameter_attributes, get_parameter_owner
from .phase import Phase
from .placement import BlockAtomic, RowAtomic, ShardLayout, TensorAtomic

# HAVE_TE is a runtime flag, so mypy considers both branches and rejects their
# different class definitions and function signatures. TYPE_CHECKING selects
# the quantized definitions for mypy; the no-TE fallback remains unchecked.
if TYPE_CHECKING or HAVE_TE:
    from .quantized_dbuffer import QuantizedDBuffer, effective_dtype, update_mxfp8_tensor
else:
    QuantizedDBuffer = DBuffer

    def effective_dtype(tensor: torch.Tensor) -> torch.dtype:
        """Without TE, all parameters use their native storage dtype."""
        return tensor.dtype

    def update_mxfp8_tensor(*args, **kwargs) -> None:
        """Without TE, no parameter group holds MXFP8 weights to update."""
        raise RuntimeError("update_mxfp8_tensor requires Transformer Engine.")


_CONTAINING_PARAMETER_GROUP_ATTR = "_mfsdp_parameter_group"


def _contains_any_placement_type(
    *placement_groups: tuple[Placement, ...], placement_types: type | tuple[type, ...]
) -> bool:
    """Return whether any placement in ``placement_groups`` matches ``placement_types``."""
    for placements in placement_groups:
        for placement in placements:
            if isinstance(placement, placement_types):
                return True
    return False


def _accumulate_scaled(
    destination: torch.Tensor, source: torch.Tensor, *, scale: float, overwrite: bool
) -> None:
    """Write or add ``source * scale`` into ``destination`` using the wider precision."""
    if overwrite:
        if scale == 1:
            destination.copy_(source)
        else:
            # A Python float scale leaves a BF16 product in BF16 even with an FP32
            # destination. Promote the input so scaling uses the wider precision.
            scale_dtype = torch.promote_types(source.dtype, destination.dtype)
            if source.dtype != destination.dtype and scale_dtype == destination.dtype:
                # Widen directly into the destination to avoid a temporary gradient buffer.
                destination.copy_(source).mul_(scale)
            else:
                torch.mul(source.to(scale_dtype), scale, out=destination)
    else:
        # Scale and accumulate in one pass, rounding once in the accumulation dtype.
        destination.add_(source, alpha=scale)


def sync_model_weights_from_main_weights(parameters: Iterable[nn.Parameter]) -> None:
    """Sync MFSDP compute weights for parameter groups represented by ``parameters``.

    Parameters outside the experimental MFSDP path are ignored. A parameter group
    may own multiple parameters, but its compute-weight buffer is synced once.
    """
    seen_parameter_groups = set()
    for parameter in parameters:
        if (parameter_group := get_containing_parameter_group(parameter)) is None:
            continue
        if parameter_group in seen_parameter_groups:
            continue
        seen_parameter_groups.add(parameter_group)
        parameter_group.sync_model_weight_from_main_weight()


@dataclass(frozen=True, eq=False)
class FsdpParameter:
    """One physical parameter and its FSDP runtime representations."""

    # Tied weights register one physical parameter under multiple FQNs, all relative
    # to the containing group's owning_module.
    fqns: tuple[str, ...]
    # The optimizer holds this parameter. Its weight and .grad use the optimizer layout.
    sharded: nn.Parameter
    unsharded: nn.Parameter


class FsdpParameterGroup:
    """A dtype and requires-grad homogeneous group of FSDP-owned parameters."""

    # FsdpModule owns its parameter groups, so this backedge must be weak to avoid
    # a reference cycle that delays releasing CUDA storage until cyclic GC.
    _owning_module: ReferenceType[nn.Module]
    fsdp_parameters: tuple[FsdpParameter, ...]
    mesh: DeviceMesh
    dtype: torch.dtype
    requires_grad: bool
    main_weight: DBuffer
    model_weight: DBuffer | QuantizedDBuffer
    # Optimizer-layout representation of model_weight after an optimizer step.
    post_optimizer_model_weight: DBuffer | QuantizedDBuffer
    # sync_model_weight_from_main_weight() updates only this rank's optimizer-layout
    # view; the remaining model_weight slices must be all-gathered before compute.
    _model_weight_is_stale: bool
    main_grad: DBuffer | None
    # When allocated for inner reduction, partial_grad holds unscaled gradients.
    # For fused local accumulation, it aliases main_grad.
    partial_grad: DBuffer | None
    # Optimizer-layout view into main_grad storage, avoiding a second allocation.
    # This is None exactly when main_grad is None.
    pre_optimizer_main_grad: DBuffer | None
    # Whether backward can add to main_grad if the sharded .grad views are attached.
    _main_grad_is_fresh_if_grads: bool
    # dtype of the reduce-scatter input (partial_grad): MixedPrecisionPolicy.grad_comm_dtype,
    # or main_grad's dtype when unset.
    grad_comm_dtype: torch.dtype
    # Replicated compute-weight view: shares persistent model_weight storage when local,
    # otherwise owns temporary storage populated by all-gather.
    _unsharded_model_weight: DBuffer | QuantizedDBuffer
    # BF16 shares one event across phases; sharded MXFP8 has independent rowwise
    # (forward) and columnwise (backward) events. Releasing storage clears its event.
    _unshard_events: dict[Phase, torch.cuda.Event]
    _symm_mem_pool: torch.cuda.MemPool | None
    grad_scale: float
    # Padded (equal) or unpadded (unequal) segments for RowAtomic/BlockAtomic layouts.
    shard_layout: ShardLayout
    # Whether any parameter owner has fuse_wgrad_accumulation=True, independent of requires_grad.
    # See bind_partial_gradients() for how gradient buffers are exposed to Transformer Engine.
    fuse_wgrad_accumulation: bool

    def __init__(
        self,
        owning_module: nn.Module,
        fqn_to_parameter: dict[str, nn.Parameter],
        mesh: DeviceMesh,
        model_weight_placements: tuple[Placement, ...],
        main_grad_placements: tuple[Placement, ...],
        main_weight_placements: tuple[Placement, ...],
        mixed_precision_policy: MixedPrecisionPolicy,
        grad_scale: float = 1.0,
        use_symmetric_memory: bool = False,
        # TODO: Revisit passing owner assignments into the group constructor in a future PR.
        parameter_to_owner: dict[nn.Parameter, int] | None = None,
        shard_layout: ShardLayout = ShardLayout.PADDED,
        inner_reduction_stream: torch.cuda.Stream | None = None,
    ) -> None:
        """Create persistent sharded buffers for a group of parameters.

        Args:
            owning_module: Closest FSDP root module that owns this parameter group.
            fqn_to_parameter: Root-module-relative FQNs and their parameters, in logical
                tensor order. Tied parameters count once.
            mesh: Parent device mesh containing the data-parallel axes.
            model_weight_placements: Compute-weight buffer placements.
            main_grad_placements: Main-gradient buffer placements.
            main_weight_placements: Main-weight buffer placements.
            mixed_precision_policy: Precision policy for main weights and gradients.
            use_symmetric_memory: Allocate communication staging buffers from PyTorch's
                NCCL symmetric-memory pool.
            grad_scale: Multiplier applied after the mesh-size averaging.
                See ``fully_shard``.
            parameter_to_owner: Construction-time mapping from original parameters to
                owner ranks in ``mesh``. Every TensorAtomic parameter needs an entry;
                entries for other parameters and non-TensorAtomic groups are ignored.
            shard_layout: Whether RowAtomic/BlockAtomic layouts pad to equal rank segments
                or pack without padding into generally unequal ones. See ``fully_shard``.
        """
        parameter_to_fqns, self.dtype, self.requires_grad = self._collect_parameter_metadata(
            fqn_to_parameter
        )
        self._owning_module = ref(owning_module)
        self._unshard_events = {}
        self.mesh = mesh
        self.grad_scale = grad_scale
        self.shard_layout = shard_layout
        if shard_layout is ShardLayout.UNPADDED and use_symmetric_memory:
            raise ValueError(
                "ShardLayout.UNPADDED is incompatible with use_symmetric_memory: NCCL "
                "symmetric-memory collectives require equal shard sizes."
            )
        # An FsdpModule can own parameters from nested modules with different wgrad fusion
        # settings, so check the parameter owners in each group.
        self.fuse_wgrad_accumulation = any(
            getattr(get_parameter_owner(owning_module, fqn)[0], "fuse_wgrad_accumulation", False)
            for fqn in fqn_to_parameter
        )
        parameters = tuple(parameter_to_fqns)

        if parameter_to_owner is not None and _contains_any_placement_type(
            model_weight_placements,
            main_grad_placements,
            main_weight_placements,
            placement_types=TensorAtomic,
        ):
            self._validate_parameter_to_owner(parameter_to_fqns, parameter_to_owner)
        self._inner_reduction_stream = inner_reduction_stream
        self._initialize_buffers(
            parameters,
            parameter_to_owner,
            model_weight_placements,
            main_grad_placements,
            main_weight_placements,
            mixed_precision_policy,
            use_symmetric_memory,
        )
        self.fsdp_parameters = self._build_fsdp_parameters(parameter_to_fqns)

        # Building Parameter views requires live storage. Release temporary gather
        # storage afterward; replicated weights keep their persistent buffer.
        self.release_unsharded_storage()
        self.bind_sharded_parameters()

    @staticmethod
    def _collect_parameter_metadata(
        fqn_to_parameter: dict[str, nn.Parameter],
    ) -> tuple[dict[nn.Parameter, list[str]], torch.dtype, bool]:
        """Group tied parameters and validate their shared metadata."""
        if not fqn_to_parameter:
            raise ValueError("FsdpParameterGroup requires at least one parameter.")
        parameter_to_fqns: dict[nn.Parameter, list[str]] = {}
        for fqn, parameter in fqn_to_parameter.items():
            parameter_to_fqns.setdefault(parameter, []).append(fqn)

        # Python dicts preserve insertion order, so parameter_to_fqns and
        # fsdp_parameters define the same stable DBuffer tensor order.
        first_parameter = next(iter(parameter_to_fqns))
        dtype = effective_dtype(first_parameter)
        requires_grad = first_parameter.requires_grad
        for parameter, fqns in parameter_to_fqns.items():
            if effective_dtype(parameter) != dtype:
                raise ValueError(
                    f"Expected parameter {fqns!r} to have dtype {dtype}, "
                    f"got {effective_dtype(parameter)}."
                )
            if parameter.requires_grad != requires_grad:
                raise ValueError(
                    f"Expected parameter {fqns!r} to have requires_grad={requires_grad}, "
                    f"got {parameter.requires_grad}."
                )
        return parameter_to_fqns, dtype, requires_grad

    @staticmethod
    def _validate_parameter_to_owner(
        parameter_to_fqns: dict[nn.Parameter, list[str]],
        parameter_to_owner: dict[nn.Parameter, int],
    ) -> None:
        """Report by FQN the first parameter that has no owner assignment."""
        for parameter, fqns in parameter_to_fqns.items():
            if parameter not in parameter_to_owner:
                raise ValueError(f"parameter_to_owner is missing entries for parameters {fqns!r}.")

    def _build_layout(
        self,
        parameters: tuple[nn.Parameter, ...],
        parameter_to_owner: dict[nn.Parameter, int] | None,
        *placement_groups: tuple[Placement, ...],
    ) -> GlobalLayout:
        """Build the global layout shared by this group's buffers."""
        shapes = (parameter.shape for parameter in parameters)
        if not _contains_any_placement_type(*placement_groups, placement_types=TensorAtomic):
            # MXFP8 groups keep 32-row blocks on one rank; other dtypes pack rows.
            return layout_builder.build_row_atomic_layout(
                shapes,
                dp_size=self.mesh.size(),
                block_size=32 if self.dtype == torch.uint8 else 1,
                shard_layout=self.shard_layout,
            )
        if _contains_any_placement_type(
            *placement_groups, placement_types=(RowAtomic, BlockAtomic)
        ):
            raise ValueError(
                "TensorAtomic cannot be mixed with RowAtomic or BlockAtomic placements."
            )
        if self.mesh.ndim != 1:
            raise ValueError("TensorAtomic requires a 1-D data-parallel mesh.")
        if parameter_to_owner is None:
            raise ValueError("TensorAtomic placements require parameter_to_owner.")
        return layout_builder.build_for_tensor_atomic(
            shapes,
            dp_size=self.mesh.size(),
            tensor_owners=(parameter_to_owner[parameter] for parameter in parameters),
        )

    def _initialize_buffers(
        self,
        parameters: tuple[nn.Parameter, ...],
        parameter_to_owner: dict[nn.Parameter, int] | None,
        model_weight_placements: tuple[Placement, ...],
        main_grad_placements: tuple[Placement, ...],
        main_weight_placements: tuple[Placement, ...],
        mixed_precision_policy: MixedPrecisionPolicy,
        use_symmetric_memory: bool,
    ) -> None:
        """Build the shared layout and allocate weight and gradient buffers."""
        layout = self._build_layout(
            parameters,
            parameter_to_owner,
            model_weight_placements,
            main_grad_placements,
            main_weight_placements,
        )

        if use_symmetric_memory and not hasattr(symm_mem, "is_symm_mem_tensor"):
            raise RuntimeError("Symmetric-memory MFSDP requires PyTorch 2.12 or later.")

        main_weight_dtype = mixed_precision_policy.main_params_dtype or torch.float32

        self.main_weight = DBuffer(
            mesh=self.mesh,
            placements=main_weight_placements,
            layout=layout,
            dtype=main_weight_dtype,
            device=self.mesh.device_type,
        )
        for index, parameter in enumerate(parameters):
            if self.dtype == torch.uint8:
                # Use preserved values to initialize optimizer weights without
                # MXFP8 quantization error, then release TE's extra copy.
                initial_value = parameter.get_high_precision_init_val()
                if initial_value is None:
                    raise ValueError(
                        "MXFP8 parameters require preserved high-precision initialization values. "
                        "Use quantized_model_init(preserve_high_precision_init_val=True)."
                    )
                parameter.clear_high_precision_init_val()
            else:
                initial_value = parameter
            self.main_weight.copy_from(index, initial_value)

        if use_symmetric_memory:
            # PyTorch caches this in C++ and returns early when the backend is already NCCL.
            symm_mem.set_backend("NCCL")
            self._symm_mem_pool = symm_mem.get_mem_pool(self.main_weight.device)
        else:
            self._symm_mem_pool = None

        if main_weight_dtype == self.dtype and main_weight_placements == model_weight_placements:
            self.model_weight = self.main_weight
        else:
            with self._symmetric_memory_context():
                if self.dtype == torch.uint8:
                    self.model_weight = QuantizedDBuffer(
                        self.mesh, model_weight_placements, layout, self.main_weight.device
                    )
                else:
                    # Keep the configured compute-weight layout alive for the lifetime of this
                    # parameter group. The optimizer-layout sync buffer below is only a view
                    # into its local storage, so the first ZeRO-1 unshard can all-gather
                    # directly into this allocation.
                    self.model_weight = DBuffer(
                        mesh=self.mesh,
                        placements=model_weight_placements,
                        layout=layout,
                        dtype=self.dtype,
                        device=self.main_weight.device,
                    )
        self.post_optimizer_model_weight = self.model_weight.view(main_weight_placements)
        self.sync_model_weight_from_main_weight()
        unsharded_placements = (Replicate(),) * self.mesh.ndim
        if self.model_weight.can_redistribute_locally(unsharded_placements):
            self._unsharded_model_weight = self.model_weight.view(unsharded_placements)
        else:
            # We don't need _symmetric_memory_context here because this allocation
            # only sets up parameter views. We free it before the first all-gather
            # and allocate from the symmetric pool when all-gather needs it.
            # Skipping the pool here saves memory because it can't split blocks:
            # a small, long-lived shard could reuse this entire block after we free it.
            if isinstance(self.model_weight, DBuffer):
                self._unsharded_model_weight = DBuffer(
                    mesh=self.mesh,
                    placements=unsharded_placements,
                    layout=layout,
                    dtype=self.dtype,
                    device=self.main_weight.device,
                )
            else:
                self._unsharded_model_weight = QuantizedDBuffer(
                    self.mesh, unsharded_placements, layout, self.main_weight.device
                )

        self.main_grad = None
        self.partial_grad = None
        self.pre_optimizer_main_grad = None
        # Weight gradients written by a custom backward (MoK) instead of autograd; see
        # allocate_external_wgrad.
        self._external_wgrads: dict[nn.Parameter, torch.Tensor] = {}
        self._direct_wgrad_parameters: set[nn.Parameter] = set()
        grad_dtype = mixed_precision_policy.main_grads_dtype or parameters[0].dtype
        self.grad_comm_dtype = mixed_precision_policy.grad_comm_dtype or grad_dtype
        if not self.requires_grad:
            return

        # Keep main_grad persistent for the initial implementation. For micro-batch
        # size 1, this allocation could be delayed until post_backward and then
        # eagerly deallocated right after optimizer.step(), avoiding main_grad
        # storage during forward. That requires a separate lifetime contract with
        # the optimizer, so this version keeps the simpler persistent buffer.
        self.main_grad = DBuffer(
            mesh=self.mesh,
            placements=main_grad_placements,
            layout=layout,
            dtype=grad_dtype,
            device=self.main_weight.device,
        )
        # main_grad is uninitialized, so the first backward must overwrite it, not add to it.
        self._main_grad_is_fresh_if_grads = False
        self.pre_optimizer_main_grad = self.main_grad.view(main_weight_placements)

    def _build_fsdp_parameters(
        self, parameter_to_fqns: dict[nn.Parameter, list[str]]
    ) -> tuple[FsdpParameter, ...]:
        """Materialize parameter storage and build its FSDP representations."""
        fsdp_parameters: list[FsdpParameter] = []
        main_grad_dtype = self.main_grad.dtype if self.main_grad is not None else None
        for index, (parameter, fqns) in enumerate(parameter_to_fqns.items()):
            # No GEMM runs during initialization. MXFP8 scales stay compact until
            # the first unshard installs padded scales for compute.
            unsharded_tensor = self._unsharded_model_weight.get_tensor_view(index)
            if parameter.is_meta:
                # A meta Parameter cannot set .data to a real tensor because their
                # TensorImpl types are incompatible, so swap in a materialized Parameter.
                # Copy model metadata first since swap_tensors() also swaps attributes.
                materialized_parameter = nn.Parameter(
                    unsharded_tensor, requires_grad=parameter.requires_grad
                )
                copy_parameter_attributes(parameter, materialized_parameter)
                torch.utils.swap_tensors(parameter, materialized_parameter)
            else:
                parameter.data = unsharded_tensor
                parameter.grad = None
            # Parameter-owned markers must not retain their FSDP module tree.
            setattr(parameter, _CONTAINING_PARAMETER_GROUP_ATTR, ref(self))

            sharded_parameter = nn.Parameter(
                self.main_weight.get_dtensor(index), requires_grad=parameter.requires_grad
            )
            copy_parameter_attributes(parameter, sharded_parameter)
            if main_grad_dtype:
                sharded_parameter.grad_dtype = main_grad_dtype
            setattr(sharded_parameter, _CONTAINING_PARAMETER_GROUP_ATTR, ref(self))
            fsdp_parameters.append(
                FsdpParameter(fqns=tuple(fqns), sharded=sharded_parameter, unsharded=parameter)
            )
        return tuple(fsdp_parameters)

    def _symmetric_memory_context(self):
        if self._symm_mem_pool is None:
            return nullcontext()
        return torch.cuda.use_mem_pool(self._symm_mem_pool)

    def _set_module_parameter(self, fqns: tuple[str, ...], parameter: nn.Parameter) -> None:
        owning_module = self._owning_module()
        if owning_module is None:
            raise RuntimeError("FSDP parameter group outlived its owning module.")
        for fqn in fqns:
            module, parameter_name = get_parameter_owner(owning_module, fqn)
            module._parameters[parameter_name] = parameter

    def bind_sharded_parameters(self) -> None:
        """Install sharded parameter references without changing storage."""
        for fsdp_parameter in self.fsdp_parameters:
            self._set_module_parameter(fsdp_parameter.fqns, fsdp_parameter.sharded)

    def bind_unsharded_parameters(self) -> None:
        """Install full parameter references without changing storage."""
        for fsdp_parameter in self.fsdp_parameters:
            self._set_module_parameter(fsdp_parameter.fqns, fsdp_parameter.unsharded)

    def sync_model_weight_from_main_weight(self) -> None:
        """Refresh compute weights from optimizer weights."""
        if isinstance(self.post_optimizer_model_weight, DBuffer):
            self.main_weight.cast(
                self.post_optimizer_model_weight.dtype, out=self.post_optimizer_model_weight
            )
        else:
            self.post_optimizer_model_weight.quantize_(self.main_weight)
        self._model_weight_is_stale = (
            self.post_optimizer_model_weight.placements != self.model_weight.placements
        )

    @property
    def is_rowwise_unsharded(self) -> bool:
        """Whether MXFP8 rowwise planes occupy temporary gathered storage."""
        buffer = self._unsharded_model_weight
        if buffer.is_alias_of(self.model_weight):
            return False
        # QuantizedDBuffer aliases DBuffer when TE is unavailable.
        if isinstance(buffer, DBuffer):
            return False
        return buffer.is_rowwise_allocated

    def unshard_parameters(self, phase: Phase | None = None) -> None:
        """Prepare this group's Parameters for the requested compute phase.

        On the caller-selected all-gather stream, refresh compute weights, gather
        missing data if sharded, update FsdpParameters, switch the module's
        Parameters to their unsharded representations, and record readiness.
        Reuse existing events so compute never waits for a later prefetch when its
        weights are already available.
        """
        requested_phases = (Phase.FORWARD, Phase.BACKWARD) if phase is None else (phase,)
        missing_phases = tuple(p for p in requested_phases if p not in self._unshard_events)
        if not missing_phases:
            return

        if self._model_weight_is_stale:
            # post_optimizer_model_weight and model_weight always have the same
            # concrete type (DBuffer or QuantizedDBuffer). Mypy does not track this
            # relationship across union-typed attributes, hence the arg-type ignore.
            self.post_optimizer_model_weight.redistribute(
                self.model_weight.placements, out=self.model_weight  # type: ignore[arg-type]
            )
            self._model_weight_is_stale = False

        ready_phases: tuple[Phase, ...]
        if self._unsharded_model_weight.is_alias_of(self.model_weight):
            ready_phases = (Phase.FORWARD, Phase.BACKWARD)
        elif isinstance(self._unsharded_model_weight, DBuffer):
            self._allgather_model_weight()
            ready_phases = (Phase.FORWARD, Phase.BACKWARD)
        else:
            self._allgather_model_weight(
                rowwise=Phase.FORWARD in missing_phases, columnwise=Phase.BACKWARD in missing_phases
            )
            ready_phases = missing_phases
        self._install_unsharded_parameters(
            rowwise=Phase.FORWARD in ready_phases, columnwise=Phase.BACKWARD in ready_phases
        )
        self.bind_unsharded_parameters()
        event = torch.cuda.current_stream().record_event()
        for ready_phase in ready_phases:
            self._unshard_events[ready_phase] = event

    def wait_for_unshard(self, phase: Phase | None) -> None:
        """Make the current stream wait for this group's requested weights."""
        requested_phases = (Phase.FORWARD, Phase.BACKWARD) if phase is None else (phase,)
        # Fixed phase order, with one wait when BF16 shares an event across phases.
        for event in dict.fromkeys(self._unshard_events[p] for p in requested_phases):
            torch.cuda.current_stream().wait_event(event)

    def _install_unsharded_parameters(
        self, *, rowwise: bool = True, columnwise: bool = True
    ) -> None:
        """Update each FsdpParameter's unsharded data and scales from the weight buffer.

        ``rowwise`` and ``columnwise`` select the newly gathered MXFP8 planes to
        install, preserving planes already installed for the other phase. Regular
        compute weights ignore them. Replicated weights also need installation
        after optimizer updates because their padded MXFP8 scales are copies.
        """
        unsharded_model_weight = self._unsharded_model_weight
        for index, fsdp_parameter in enumerate(self.fsdp_parameters):
            tensor_view = unsharded_model_weight.get_tensor_view(index)
            # TE saves an MXFP8 Parameter itself for backward and reads its planes when
            # backward runs. Update that Parameter in place, preserving any planes
            # that were already gathered for the other phase.
            if isinstance(unsharded_model_weight, DBuffer):
                fsdp_parameter.unsharded.data = tensor_view
            else:
                update_mxfp8_tensor(
                    tensor_view, fsdp_parameter.unsharded, rowwise=rowwise, columnwise=columnwise
                )

    def _allgather_model_weight(self, *, rowwise: bool = True, columnwise: bool = True) -> None:
        """Allocate the gather buffer and fill it from sharded compute weights.

        ``rowwise`` and ``columnwise`` select the MXFP8 planes to gather. Regular
        compute weights ignore them and gather their whole buffer.
        """
        unsharded_model_weight = self._unsharded_model_weight
        buffers: tuple[DBuffer, ...]
        if isinstance(unsharded_model_weight, DBuffer):
            buffers = (unsharded_model_weight,)
        else:
            buffers = unsharded_model_weight.planes_for(rowwise=rowwise, columnwise=columnwise)
        with self._symmetric_memory_context():
            for buffer in buffers:
                buffer.reallocate_storage()

        # This buffer backs unsharded Parameters whose views may be saved by autograd.
        # Autograd records a tensor's version counter when saving it for backward, and
        # in-place writes like the out= redistribution below increment that counter even
        # under no_grad. Without preserving it, backward can fail with "modified by an
        # inplace operation" even though FSDP only materialized internal storage.
        with torch.autograd._unsafe_preserve_version_counter(
            tuple(buffer.local_buffer for buffer in buffers)
        ):
            if isinstance(unsharded_model_weight, DBuffer):
                # Sharded and unsharded compute weights share a representation.
                cast(DBuffer, self.model_weight).redistribute(
                    unsharded_model_weight.placements, out=unsharded_model_weight
                )
            else:
                cast(QuantizedDBuffer, self.model_weight).redistribute(
                    unsharded_model_weight.placements,
                    out=unsharded_model_weight,
                    rowwise=rowwise,
                    columnwise=columnwise,
                )

    def release_unsharded_storage(self, *, rowwise_only: bool = False) -> None:
        """Release gathered weights, or only their MXFP8 rowwise planes.

        The caller orders this release after compute on the all-gather stream.

        Storage is resized to zero instead of replacing parameter ``.data``: autograd
        may have saved views into the unsharded parameters during forward, and those
        views must follow the Storage when a later unshard reallocates it.
        """
        unsharded_model_weight = self._unsharded_model_weight
        if rowwise_only:
            del self._unshard_events[Phase.FORWARD]
        else:
            self._unshard_events.clear()

        # Clear readiness so the next unshard refreshes Parameter data/scales,
        # but never free persistent compute weights or their padded scale copies.
        if unsharded_model_weight.is_alias_of(self.model_weight):
            return
        if isinstance(unsharded_model_weight, DBuffer):
            assert not rowwise_only
            unsharded_model_weight.release_storage()
            return
        unsharded_model_weight.release_storage(rowwise_only=rowwise_only)
        for parameter in self.fsdp_parameters:
            weight = parameter.unsharded
            # TE #3518 requires padded scale copies on the Parameter, separate
            # from the buffer's compact scales. Release these copies too.
            # https://github.com/NVIDIA/TransformerEngine/issues/3518
            if weight._rowwise_scale_inv is not None:
                weight._rowwise_scale_inv.untyped_storage().resize_(0)
            if not rowwise_only and weight._columnwise_scale_inv is not None:
                weight._columnwise_scale_inv.untyped_storage().resize_(0)
            # Keep an empty data view for TE's device queries when neither plane
            # remains. Otherwise, remove the released plane from the tensor.
            if rowwise_only and weight._columnwise_data is not None:
                weight.update_usage(rowwise_usage=False)

    @property
    def requires_inner_reduction(self) -> bool:
        """Whether unreduced gradients need communication to reach main_grad's placements."""
        assert self.main_grad is not None
        return any(
            self.mesh.size(axis) > 1 and placement != Partial("avg")
            for axis, placement in enumerate(self.main_grad.placements)
        )

    def allocate_partial_gradients(self) -> None:
        """Allocate and retain the reduce-scatter input, zeroing it for fused accumulation."""
        assert self.main_grad is not None
        assert self.partial_grad is None
        with self._symmetric_memory_context():
            self.partial_grad = DBuffer(
                mesh=self.mesh,
                placements=[Partial("avg")] * self.mesh.ndim,
                layout=self.main_weight.layout,
                dtype=self.grad_comm_dtype,
                device=self.main_weight.device,
            )
        if self.fuse_wgrad_accumulation:
            # TE adds fused weight gradients into this buffer, so it must start at zero.
            self.partial_grad.local_buffer.zero_()

    def bind_partial_gradients(self) -> None:
        """Bind TE's fused wgrad output views through each parameter's ``main_grad`` attribute.

        Like Megatron's DDP, every parameter gets one; TE uses it only for fused weights. They are
        partial_grad's views when the group needs a DP-inner reduction. Otherwise temporarily
        undo main_grad's scaling so TE can accumulate raw gradients directly into it.
        accumulate_local_gradients() restores scaling after this backward's contributions.
        """
        buffer = self.partial_grad
        assert buffer is not None
        # Bindings stay until the group finishes accumulating gradients. If this layer
        # runs backward again before then, TE can keep using the existing views.
        if hasattr(self.fsdp_parameters[0].unsharded, "main_grad"):
            return
        # Compare the attributes, not buffer: mypy would narrow buffer to main_grad's Optional type.
        if self.partial_grad is self.main_grad:
            if self._main_grad_is_stale():
                # The first backward must clear the accumulator before TE adds to it.
                buffer.local_buffer.zero_()
                self._install_sharded_grads()
            elif self.grad_scale != 1:
                # main_grad holds the scaled sum after each accumulation. Undo the scale
                # before TE adds raw gradients, then rescale in accumulate_local_gradients().
                # Scaling only on the last microbatch would require keeping main_grad
                # unscaled across earlier REDUCE_INNER_ONLY microbatches.
                buffer.local_buffer.div_(self.grad_scale)
        for index, fsdp_parameter in enumerate(self.fsdp_parameters):
            fsdp_parameter.unsharded.main_grad = buffer.get_tensor_view(index)

    def copy_partial_gradients(self) -> None:
        """Collect autograd gradients into the reduce-scatter input alongside fused wgrads."""
        partial_grad = self.partial_grad
        assert partial_grad is not None
        direct = self._direct_wgrad_parameters
        for index, fsdp_parameter in enumerate(self.fsdp_parameters):
            parameter = fsdp_parameter.unsharded
            if self.fuse_wgrad_accumulation:
                if parameter.grad is not None:
                    # A tied weight can receive an autograd gradient in addition to its fused wgrad.
                    parameter.main_grad.add_(parameter.grad)
                del parameter.main_grad
            elif parameter in direct:
                # A custom backward already wrote this gradient into partial_grad in place.
                direct.remove(parameter)
            else:
                partial_grad.get_tensor_view(index).copy_(
                    self._take_unsharded_gradient(fsdp_parameter)
                )
            parameter.grad = None

    def allocate_external_wgrad(self, parameter: nn.Parameter) -> torch.Tensor:
        """Allocate the FP32 gradient a custom backward writes for one unsharded parameter.

        The backward (for example MoK) must write this parameter's entire gradient here and
        return only a placeholder to autograd, whose accumulation then fires the reduction
        hook. The reduction reads this buffer instead of ``.grad``.
        """
        if self.main_grad is None or self.main_grad.dtype != torch.float32:
            raise ValueError("External weight gradients require FP32 main gradients.")
        if parameter in self._external_wgrads or parameter in self._direct_wgrad_parameters:
            raise RuntimeError("An external weight gradient for this parameter is still pending.")
        index = next(
            (i for i, p in enumerate(self.fsdp_parameters) if p.unsharded is parameter), None
        )
        if (
            index is not None
            and self.requires_inner_reduction
            and self.grad_comm_dtype == torch.float32
        ):
            # Write the gradient straight into this backward's FP32 reduce-scatter input rather
            # than into a separate buffer that the reduction would then copy into it.
            if self.partial_grad is None:
                if self._inner_reduction_stream is not None:
                    with torch.cuda.stream(self._inner_reduction_stream):
                        self.allocate_partial_gradients()
                    torch.cuda.current_stream().wait_stream(self._inner_reduction_stream)
                else:
                    self.allocate_partial_gradients()
            assert self.partial_grad is not None
            gradient = self.partial_grad.get_tensor_view(index).view(parameter.shape)
            gradient.zero_()
            self._direct_wgrad_parameters.add(parameter)
            return gradient
        gradient = torch.zeros(parameter.shape, device=parameter.device, dtype=torch.float32)
        self._external_wgrads[parameter] = gradient
        return gradient

    def _take_unsharded_gradient(self, fsdp_parameter) -> torch.Tensor:
        gradient = self._external_wgrads.pop(fsdp_parameter.unsharded, None)
        if gradient is None:
            gradient = fsdp_parameter.unsharded.grad
        if gradient is None:
            raise RuntimeError(f"Missing gradient for FSDP parameter {fsdp_parameter.fqns!r}.")
        return gradient

    def accumulate_local_gradients(self) -> None:
        """Accumulate on compute, retaining source gradients for caller cleanup.

        The caller clears the source .grad references on the same stream after
        this call and orders any outer reduction after the accumulation.
        """
        assert self.main_grad is not None
        if self.fuse_wgrad_accumulation:
            # Include ordinary gradients before restoring the scaled accumulator.
            for fsdp_parameter in self.fsdp_parameters:
                parameter = fsdp_parameter.unsharded
                if parameter.grad is not None:
                    parameter.main_grad.add_(parameter.grad)
                del parameter.main_grad
            if self.grad_scale != 1:
                self.main_grad.local_buffer.mul_(self.grad_scale)
            self._main_grad_is_fresh_if_grads = True
            return
        for fsdp_parameter in self.fsdp_parameters:
            if fsdp_parameter.unsharded.grad is None:
                raise RuntimeError(f"Missing gradient for FSDP parameter {fsdp_parameter.fqns!r}.")

        stale = self._main_grad_is_stale()
        for index, fsdp_parameter in enumerate(self.fsdp_parameters):
            grad = self._take_unsharded_gradient(fsdp_parameter)
            _accumulate_scaled(
                self.main_grad.get_tensor_view(index), grad, scale=self.grad_scale, overwrite=stale
            )
        if stale:
            self._main_grad_is_fresh_if_grads = True
            self._install_sharded_grads()

    def has_finalized_gradients(self) -> bool:
        """Whether the sharded ``.grad`` views hold finalized gradients, reduced over every DP axis.

        They do not between a step's first backward and its outer reduction, i.e. after
        ``REDUCE_INNER_ONLY`` microbatches, which reduce over DP-inner only. A group whose
        optimizer view is ``main_grad`` itself has no outer reduction.
        """
        # reduce_outer_gradients() clears the flag, and the step's first backward sets it.
        return (
            self.pre_optimizer_main_grad is self.main_grad or not self._main_grad_is_fresh_if_grads
        )

    def _main_grad_is_stale(self) -> bool:
        """Whether the next contribution must overwrite main_grad before accumulation."""
        # In ZeRO-1/HFSDP, zero_grad(False) after a step may clear only the
        # optimizer slice. Start the next sum by overwriting the whole accumulator.
        if not self._main_grad_is_fresh_if_grads:
            return True

        has_any_grad = False
        has_any_missing_grad = False
        for fsdp_parameter in self.fsdp_parameters:
            if fsdp_parameter.sharded.grad is None:
                has_any_missing_grad = True
            else:
                has_any_grad = True
            if has_any_grad and has_any_missing_grad:
                raise RuntimeError("FSDP sharded gradients must be either all set or all None.")
        # zero_grad(True) drops the views but leaves the old values in main_grad.
        return not has_any_grad

    def reduce_inner_gradients(self) -> None:
        """Reduce and release partial_grad across DP-inner, accumulating into main_grad.

        ``main_grad`` holds the DP-outer-Partial sum. Sharded ``.grad`` views have the
        optimizer layout from the first backward, but hold unfinished contributions
        until ``reduce_outer_gradients`` fills them. To discard an unfinished sum, use
        ``zero_grad(set_to_none=True)``; in-place zeroing only clears the attached views.
        """
        assert self.main_grad is not None
        partial_grad = self.partial_grad
        assert partial_grad is not None

        stale = self._main_grad_is_stale()
        if stale and partial_grad.dtype == self.main_grad.dtype:
            partial_grad.redistribute(self.main_grad.placements, out=self.main_grad)
            reduced_grad = self.main_grad
        else:
            reduced_grad = partial_grad.redistribute(self.main_grad.placements)

        if reduced_grad is self.main_grad:
            if self.grad_scale != 1:
                reduced_grad.local_buffer.mul_(self.grad_scale)
        else:
            _accumulate_scaled(
                self.main_grad.local_buffer,
                reduced_grad.local_buffer,
                scale=self.grad_scale,
                overwrite=stale,
            )

        if stale:
            self._main_grad_is_fresh_if_grads = True
            self._install_sharded_grads()
        self.partial_grad = None

    def reduce_outer_gradients(self) -> None:
        """Finalize the deferred DP-outer reduction into the optimizer-layout view.

        All-reduce (HSDP) or reduce-scatter (HFSDP) the accumulator across DP-outer
        into ``pre_optimizer_main_grad`` (the persistent buffer's optimizer-layout
        view backing each sharded ``.grad``). Runs after
        ``reduce_inner_gradients`` on the last microbatch; the caller can run it on
        its own stream to overlap the DP-inner reductions (see
        ``FsdpModule._reduce_gradient_groups``). main_grad and its view are
        persistent, so running on a separate stream needs no cross-stream free.
        """
        assert self.main_grad is not None
        assert self.pre_optimizer_main_grad is not None
        if self.pre_optimizer_main_grad is self.main_grad:
            return
        self.main_grad.redistribute(self.main_weight.placements, out=self.pre_optimizer_main_grad)
        # When pre_optimizer_main_grad is narrower than main_grad, zero_grad(set_to_none=False)
        # clears only the optimizer shard. Overwrite all of main_grad on the next step.
        self._main_grad_is_fresh_if_grads = False

    def _install_sharded_grads(self) -> None:
        """Attach the optimizer's gradient views to the sharded parameters."""
        assert self.pre_optimizer_main_grad is not None
        for index, fsdp_parameter in enumerate(self.fsdp_parameters):
            fsdp_parameter.sharded.grad = self.pre_optimizer_main_grad.get_dtensor(index)


def get_containing_parameter_group(parameter: nn.Parameter) -> FsdpParameterGroup | None:
    """Return the FSDP parameter group that owns ``parameter``, if any."""
    # This parameter-owned backedge must be weak; otherwise it forms a reference
    # cycle with the parameter group and delays releasing its CUDA storage.
    parameter_group_ref = getattr(parameter, _CONTAINING_PARAMETER_GROUP_ATTR, None)
    if parameter_group_ref is None:
        return None
    return parameter_group_ref()
