# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Minimal Mixture-of-Kittens adapter for MCore MoE training experiments.

This module intentionally keeps the integration narrow: MCore owns routing,
parameters, DDP, the optimizer, and the logical checkpoint format, while MoK
replaces dispatch, routed/shared expert computation, and combine.
"""

from __future__ import annotations

from types import MethodType
from typing import TYPE_CHECKING

import torch
from torch import nn
from torch.distributed import ProcessGroup

from megatron.core.activations import situlu
from megatron.core.pipeline_parallel.fine_grained_activation_offload import (
    FineGrainedActivationOffloadingInterface as off_interface,
)
from megatron.core.transformer.moe.megakernel.backend import MegakernelBackend
from megatron.core.transformer.moe.megakernel.factory import split_megakernel_backend_config
from megatron.core.transformer.moe.megakernel.mok.route_adapter import routing_map_to_mok_inputs
from megatron.core.transformer.moe.megakernel.mok.runtime import _MoKAutograd
from megatron.core.transformer.moe.megakernel.mok.virtual_layout import MoKVirtualLayout
from megatron.core.transformer.moe.megakernel.mok.weights import (
    _egtp_split_weight_view,
    _native_single_grouped_weight_view,
    _native_split_weight_view,
)
from megatron.core.transformer.moe.megakernel.parameter_bridge import (
    finish_weight_gradient as _finish_weight_gradient,
)
from megatron.core.transformer.moe.megakernel.parameter_bridge import (
    main_grad_buffer as _main_grad_buffer,
)
from megatron.core.transformer.mok_replay import materialize_mok_replay

if TYPE_CHECKING:
    from megatron.core.transformer.transformer_config import TransformerConfig


class MoKMegakernel(MegakernelBackend):
    """Execute MOK using trainable parameters owned by native MCore modules."""

    virtual_layout: MoKVirtualLayout | None = None
    checkpoint_forward_context: bool = False

    def __init__(
        self,
        config: TransformerConfig,
        ep_group: ProcessGroup,
        routed_experts: nn.Module,
        shared_experts: nn.Module | None,
        num_local_experts: int,
    ) -> None:
        super().__init__()
        try:
            # This adapter targets our MCore-integration version of MOK rather than the
            # upstream package API:
            # https://github.com/QiZhangNV/mixture-of-kittens/tree/qizhang/mcore-integration
            from mok.functional import MoKConfig
        except ImportError as exc:
            raise ImportError(
                "moe_megakernel_backend='mok' requires the MCore integration fork of "
                "mixture-of-kittens; see the MOK installation instructions in "
                "megatron/core/transformer/moe/README.md"
            ) from exc

        if not config.gradient_accumulation_fusion:
            raise ValueError("MOK currently requires gradient_accumulation_fusion=True")
        if config.moe_mlp_glu_interleave_size is not None:
            raise ValueError("MOK requires non-interleaved native MCore routed FC1 weights")
        if shared_experts is not None and config.moe_shared_expert_glu_interleave_size is not None:
            raise ValueError("MOK requires non-interleaved native shared FC1 weights")
        if config.moe_pad_expert_input_to_capacity:
            raise ValueError(
                "MOK supports at most moe_router_topk logical routes per token; "
                "use MOK internal expert padding instead of moe_pad_expert_input_to_capacity"
            )
        self.ep_group = ep_group
        self.num_local_experts = num_local_experts
        self.hidden_size = config.moe_latent_size or config.hidden_size
        self.intermediate_size = config.moe_ffn_hidden_size
        shared_intermediate_size = config.moe_shared_expert_intermediate_size
        if shared_experts is not None and shared_intermediate_size != self.intermediate_size:
            raise ValueError(
                "MOK requires routed and shared experts to use the same intermediate "
                f"size, got routed={self.intermediate_size}, "
                f"shared={shared_intermediate_size}"
            )
        offload_modules = set(getattr(config, "offload_modules", None) or ())
        self.offload_moe_act = bool(
            getattr(config, "fine_grained_activation_offloading", False)
            and bool(offload_modules & {"moe_act", "expert_fc1"})
        )
        # Pack MoK schedule & forward_context into ctx.save_for_backward when offloading
        # so PyTorch saved_tensors_hooks intercept and offload them asynchronously to CPU.
        self.checkpoint_forward_context = (
            getattr(config, "moe_mok_checkpoint_forward_context", False) or self.offload_moe_act
        )
        self.topk = config.moe_router_topk
        self.swiglu_limit = config.activation_func_clamp_value
        self.situ_beta = (
            (config.situ_glu_beta1, config.situ_glu_beta2)
            if config.activation_func == situlu
            else None
        )
        self.use_mxfp8_weights = bool(
            config.fp8 is not None and config.fp8_recipe == "mxfp8" and config.fp8_param
        )
        self.native_single_grouped_weights = bool(config.moe_single_grouped_weight)
        _, backend_options = split_megakernel_backend_config(config)
        try:
            self.mok_config = MoKConfig(**backend_options)
        except TypeError as exc:
            raise ValueError(f"Invalid MOK option in moe_megakernel_backend_config: {exc}") from exc

        if not hasattr(routed_experts, "linear_fc1") or not hasattr(routed_experts, "linear_fc2"):
            raise ValueError(
                "MOK requires grouped routed experts exposing linear_fc1 and linear_fc2"
            )

        fc1 = routed_experts.linear_fc1
        fc2 = routed_experts.linear_fc2
        actual_single_grouped = bool(getattr(fc1, "single_grouped_weight", False))
        if actual_single_grouped != bool(getattr(fc2, "single_grouped_weight", False)):
            raise ValueError("MOK requires routed FC1 and FC2 to use the same weight layout")
        if actual_single_grouped != self.native_single_grouped_weights:
            raise ValueError(
                "MOK routed weight layout does not match config.moe_single_grouped_weight"
            )

        if self.native_single_grouped_weights:
            # Register aliases of the same Parameter objects so DDP's MOK forward
            # pre-hook waits for their overlap-param-gather buckets. named_parameters
            # deduplicates them; no additional payload storage is allocated.
            self.register_parameter("routed_fc1_weight", fc1.weight)
            self.register_parameter("routed_fc2_weight", fc2.weight)
        else:
            # Keep each native MCore expert parameter authoritative. MOK selects
            # its per-expert TMA descriptor inside the grouped-GEMM task, so no
            # dense expert-major payload or duplicate optimizer parameter is
            # required. The aliases let MOK participate in parameter-gather hooks;
            # the source expert module remains registered as the canonical owner.
            self._routed_fc1_parameter_names = []
            self._routed_fc2_parameter_names = []
            for expert_idx in range(self.num_local_experts):
                fc1_param = fc1.get_parameter(f"weight{expert_idx}")
                fc2_param = fc2.get_parameter(f"weight{expert_idx}")
                fc1_name = f"routed_fc1_weight{expert_idx}"
                fc2_name = f"routed_fc2_weight{expert_idx}"
                self.register_parameter(fc1_name, fc1_param)
                self.register_parameter(fc2_name, fc2_param)
                self._routed_fc1_parameter_names.append(fc1_name)
                self._routed_fc2_parameter_names.append(fc2_name)
            self._routed_fc1_parameter_names = tuple(self._routed_fc1_parameter_names)
            self._routed_fc2_parameter_names = tuple(self._routed_fc2_parameter_names)

        if shared_experts is None:
            self.register_parameter("shared_fc1_weight", None)
            self.register_parameter("shared_fc2_weight", None)
            self.register_parameter("shared_output_gate_weight", None)
        else:
            self._register_shared_weights(
                shared_experts, use_output_gate=config.moe_shared_expert_gate
            )

        # MegatronModule.set_is_first_microbatch discovers this attribute and resets it
        # once per optimizer iteration, matching TE's weight-cache lifecycle.
        self.is_first_microbatch = True
        # Cached MOK-consumable views, not weight copies: payloads alias MCore/TE
        # storage. BF16 weights update in place; MXFP8 converted scales refresh
        # once per optimizer iteration while retaining graph-captured addresses.
        self._routed_weight_view_cache = None
        self._split_main_grad_descriptor_cache = None
        self.egtp_routed_weights = bool(getattr(config, "expert_gtp_weight_remat_size", 1) > 1)
        self._egtp_weight_view_cache = {}
        self._egtp_wgrad_descriptor_cache = {}
        if self.egtp_routed_weights:
            if self.native_single_grouped_weights:
                raise ValueError("MOK EGTP requires split per-expert routed weights")
            for p in self.autograd_routed_parameters:
                if not getattr(p, "is_gtp_weight_remat", False):
                    raise RuntimeError(
                        "MOK EGTP enabled but routed expert parameter is not GTP-sharded"
                    )
        self.virtual_layout = (
            MoKVirtualLayout(config, ep_group, num_local_experts)
            if getattr(config, "moe_virtual_expert_load_balance", False)
            else None
        )

    def bind_fsdp_weight_owners(self, routed, shared):
        """Resolve canonical parameters through their owner after FSDP swaps optimizer views.

        DDP uses direct registered aliases to drive its prefetch hook. FSDP gathers an
        enclosing unit instead. Registering the same parameter twice inside it would mark
        it tied and defer the gradient reduction of every expert to the root callback.
        """
        owners = {
            id(param): (module, name)
            for tree in (routed, shared)
            for module in tree.modules()
            for name, param in module.named_parameters(recurse=False)
        }
        aliases = {name: owners[id(p)] for name, p in self._parameters.items() if p is not None}
        for name in aliases:
            del self._parameters[name]
        self._fsdp_weight_owners = aliases
        if self.virtual_layout is not None:
            self.virtual_layout.transport.sharded_owner_grads = True

    def __getattr__(self, name):
        owners = self.__dict__.get("_fsdp_weight_owners")
        if owners is not None and name in owners:
            module, key = owners[name]
            return module.get_parameter(key)
        return super().__getattr__(name)

    @property
    def routed_fc1_parameters(self) -> tuple[nn.Parameter, ...]:
        """Return the MCore-owned routed FC1 parameters."""
        if self.native_single_grouped_weights:
            return (self.routed_fc1_weight,)
        return tuple(getattr(self, name) for name in self._routed_fc1_parameter_names)

    @property
    def routed_fc2_parameters(self) -> tuple[nn.Parameter, ...]:
        """Return the MCore-owned routed FC2 parameters."""
        if self.native_single_grouped_weights:
            return (self.routed_fc2_weight,)
        return tuple(getattr(self, name) for name in self._routed_fc2_parameter_names)

    @property
    def autograd_routed_parameters(self) -> tuple[nn.Parameter, ...]:
        """Return routed parameters tracked by the MOK autograd bridge."""
        return self.routed_fc1_parameters + self.routed_fc2_parameters

    def main_grad_arguments(self):
        """Return MOK logical main grads and optional per-expert descriptors."""
        shared_fc1_grad = (
            _main_grad_buffer(self.shared_fc1_weight)
            if self.shared_fc1_weight is not None
            else None
        )
        shared_fc2_grad = (
            _main_grad_buffer(self.shared_fc2_weight)
            if self.shared_fc2_weight is not None
            else None
        )
        fc1_main_grads = tuple(_main_grad_buffer(param) for param in self.routed_fc1_parameters)
        fc2_main_grads = tuple(_main_grad_buffer(param) for param in self.routed_fc2_parameters)
        main_grads = (shared_fc1_grad, fc1_main_grads[0], shared_fc2_grad, fc2_main_grads[0])
        if self.native_single_grouped_weights:
            return main_grads, None

        from mok import ops

        fingerprint = tuple(
            (grad.data_ptr(), grad.dtype, tuple(grad.shape))
            for grad in fc1_main_grads + fc2_main_grads
        )
        if (
            self._split_main_grad_descriptor_cache is None
            or self._split_main_grad_descriptor_cache[0] != fingerprint
        ):
            fc1_table = ops.make_routed_d_weight_storage_table(list(fc1_main_grads))
            fc2_table = ops.make_routed_d_weight_storage_table(list(fc2_main_grads))
            self._split_main_grad_descriptor_cache = (fingerprint, (fc1_table, fc2_table))
        return main_grads, self._split_main_grad_descriptor_cache[1]

    @torch.no_grad()
    def egtp_materialize_forward(self):
        """All-gather EGTP-sharded routed FC1/FC2 weights for forward and build MoK views.

        Phase 1 consumes both FC1 and FC2 before Phase 2 enqueues next-layer prefetches, so an
        on-demand FC2 miss (e.g. recompute block head) never stalls behind FC1's next prefetch.
        """
        fc1_leader = self.routed_fc1_parameters[0]
        fc2_leader = self.routed_fc2_parameters[0]
        replay_weights = materialize_mok_replay(fc1_leader, fc2_leader)
        if replay_weights is not None:
            fc1_full, fc2_full = replay_weights
        elif hasattr(fc1_leader, "consume_group_for_forward") and hasattr(
            fc2_leader, "consume_group_for_forward"
        ):
            fc1_full = fc1_leader.consume_group_for_forward()
            fc2_full = fc2_leader.consume_group_for_forward()
            fc1_leader.prefetch_next_group_for_forward()
            fc2_leader.prefetch_next_group_for_forward()
        else:
            fc1_full = fc1_leader.materialize_group_for_forward()
            fc2_full = fc2_leader.materialize_group_for_forward()
        fc1_view = _egtp_split_weight_view(
            fc1_full,
            None,
            rows=2 * self.intermediate_size,
            columns=self.hidden_size,
            use_mxfp8=self.use_mxfp8_weights,
            cache_dict=self._egtp_weight_view_cache,
            cache_tag="fc1_fwd",
        )
        fc2_view = _egtp_split_weight_view(
            fc2_full,
            None,
            rows=self.hidden_size,
            columns=self.intermediate_size,
            use_mxfp8=self.use_mxfp8_weights,
            cache_dict=self._egtp_weight_view_cache,
            cache_tag="fc2_fwd",
        )
        return fc1_view, fc2_view

    @torch.no_grad()
    def egtp_materialize_backward(self):
        """Re-materialize EGTP-sharded routed FC1/FC2 weights for backward and build MoK views.

        Phase 1 consumes FC1 col, FC2 col, and (under MXFP8) FC1 row from their dedicated
        async-prefetched slots before Phase 2 enqueues all three prev_w prefetches on ag_stream.
        This eliminates the ~3.4 ms per-layer serial stall and prevents clobbering the
        recompute-forward prefetch buffer.
        """
        fc1_leader = self.routed_fc1_parameters[0]
        fc2_leader = self.routed_fc2_parameters[0]
        if (
            hasattr(fc1_leader, "consume_group_for_backward")
            and hasattr(fc2_leader, "consume_group_for_backward")
            and hasattr(fc1_leader, "consume_group_bwd_row")
        ):
            fc1_col = fc1_leader.consume_group_for_backward(nvtx_label="mok.fc1.bwd")
            fc2_col = fc2_leader.consume_group_for_backward(nvtx_label="mok.fc2.bwd")
            fc1_row = (
                fc1_leader.consume_group_bwd_row(nvtx_label="mok.fc1.bwd.row")
                if self.use_mxfp8_weights
                else None
            )
            fc1_leader.prefetch_prev_group_for_backward(nvtx_label="mok.fc1.bwd")
            fc2_leader.prefetch_prev_group_for_backward(nvtx_label="mok.fc2.bwd")
            if self.use_mxfp8_weights:
                fc1_leader.prefetch_prev_group_bwd_row(nvtx_label="mok.fc1.bwd.row")
        else:
            fc1_col = fc1_leader.materialize_group_for_backward(nvtx_label="mok.fc1.bwd")
            fc2_col = fc2_leader.materialize_group_for_backward(nvtx_label="mok.fc2.bwd")
            fc1_row = None
            if self.use_mxfp8_weights:
                fc1_row, _ = fc1_leader._all_gather_weight(
                    async_op=False, fwd=True, recompute=True, nvtx_label="mok.fc1.bwd.row"
                )
        fc1_view = _egtp_split_weight_view(
            fc1_row,
            fc1_col,
            rows=2 * self.intermediate_size,
            columns=self.hidden_size,
            use_mxfp8=self.use_mxfp8_weights,
            cache_dict=self._egtp_weight_view_cache,
            cache_tag="fc1_bwd",
        )
        fc2_view = _egtp_split_weight_view(
            None,
            fc2_col,
            rows=self.hidden_size,
            columns=self.intermediate_size,
            use_mxfp8=self.use_mxfp8_weights,
            cache_dict=self._egtp_weight_view_cache,
            cache_tag="fc2_bwd",
        )
        return fc1_view, fc2_view

    def egtp_wgrad_arguments(self):
        """Allocate zeroed full-shape EGTP wgrad scratch buffers and descriptor tables."""
        from mok import ops

        shared_fc1_grad = (
            _main_grad_buffer(self.shared_fc1_weight)
            if self.shared_fc1_weight is not None
            else None
        )
        shared_fc2_grad = (
            _main_grad_buffer(self.shared_fc2_weight)
            if self.shared_fc2_weight is not None
            else None
        )
        fc1_wgrads = [p.get_wgrad_tensor() for p in self.routed_fc1_parameters]
        fc2_wgrads = [p.get_wgrad_tensor() for p in self.routed_fc2_parameters]
        # MoK accumulates (+=) into main_grads; zero the pooled scratch buffers in one fused op.
        torch._foreach_zero_(fc1_wgrads + fc2_wgrads)
        main_grads = (shared_fc1_grad, fc1_wgrads[0], shared_fc2_grad, fc2_wgrads[0])
        fingerprint = tuple(
            (g.data_ptr(), g.dtype, tuple(g.shape)) for g in fc1_wgrads + fc2_wgrads
        )
        tables = self._egtp_wgrad_descriptor_cache.get(fingerprint)
        if tables is None:
            fc1_table = ops.make_routed_d_weight_storage_table(fc1_wgrads)
            fc2_table = ops.make_routed_d_weight_storage_table(fc2_wgrads)
            tables = (fc1_table, fc2_table)
            self._egtp_wgrad_descriptor_cache[fingerprint] = tables
        return main_grads, tables, fc1_wgrads, fc2_wgrads

    def egtp_finalize_routed_weight_gradients(self, fc1_wgrads, fc2_wgrads) -> tuple:
        """Reduce-scatter full-shape EGTP routed wgrads into sharded main_grad buffers."""
        fc1_ret = self.routed_fc1_parameters[0].finalize_group_grads(
            fc1_wgrads, nvtx_label="mok.fc1.rs"
        )
        fc2_ret = self.routed_fc2_parameters[0].finalize_group_grads(
            fc2_wgrads, nvtx_label="mok.fc2.rs"
        )
        fc1_tuple = (
            tuple(fc1_ret)
            if isinstance(fc1_ret, (list, tuple))
            else (fc1_ret,) * len(self.routed_fc1_parameters)
        )
        fc2_tuple = (
            tuple(fc2_ret)
            if isinstance(fc2_ret, (list, tuple))
            else (fc2_ret,) * len(self.routed_fc2_parameters)
        )
        return fc1_tuple + fc2_tuple

    def finish_routed_weight_gradients(self) -> tuple[torch.Tensor, ...]:
        """Finalize and return routed weight gradients."""
        return tuple(_finish_weight_gradient(param) for param in self.autograd_routed_parameters)

    @torch.no_grad()
    def _register_shared_weights(self, shared: nn.Module, *, use_output_gate: bool = False) -> None:
        """Validate and alias MCore-owned native BF16 shared weights."""
        fc1_ref = shared.linear_fc1.weight
        fc2_ref = shared.linear_fc2.weight
        from megatron.core.fp8_utils import is_float8tensor

        i, h = self.intermediate_size, self.hidden_size
        if not isinstance(fc1_ref, nn.Parameter) or not isinstance(fc2_ref, nn.Parameter):
            raise RuntimeError("MOK shared FC1 and FC2 must be MCore-owned Parameters")
        if any(getattr(p, "is_gtp_weight_remat", False) for p in (fc1_ref, fc2_ref)):
            raise RuntimeError("Fused MOK shared FC1/FC2 require replicated BF16 weights")
        if tuple(fc1_ref.shape) != (2 * i, h) or tuple(fc2_ref.shape) != (h, i):
            raise RuntimeError(
                "MOK requires native combined shared FC1/FC2 shapes "
                f"{(2 * i, h)} and {(h, i)}, got "
                f"{tuple(fc1_ref.shape)} and {tuple(fc2_ref.shape)}"
            )
        if (
            is_float8tensor(fc1_ref)
            or is_float8tensor(fc2_ref)
            or fc1_ref.dtype != torch.bfloat16
            or fc2_ref.dtype != torch.bfloat16
        ):
            raise RuntimeError(
                "MOK shared FC1 and FC2 must be constructed as native BF16 parameters"
            )
        if not fc1_ref.is_contiguous() or not fc2_ref.is_contiguous():
            raise RuntimeError("MOK shared FC1 and FC2 parameters must be contiguous")

        # These are aliases, not extra ownership. The native shared_experts
        # module remains registered and emits the canonical checkpoint entries.
        self.register_parameter("shared_fc1_weight", fc1_ref)
        self.register_parameter("shared_fc2_weight", fc2_ref)
        output_gate = getattr(shared, "gate_weight", None) if use_output_gate else None
        if use_output_gate and (
            not isinstance(output_gate, nn.Parameter)
            or is_float8tensor(output_gate)
            or output_gate.dtype != torch.bfloat16
            or tuple(output_gate.shape) != (1, h)
            or not output_gate.is_contiguous()
        ):
            raise RuntimeError(
                "MOK shared output gate must be a native contiguous BF16 Parameter "
                "with shape [1, H]"
            )
        # Include the native gate in parameter-gather hooks without adding a
        # second optimizer parameter or checkpoint entry.
        self.register_parameter("shared_output_gate_weight", output_gate)

    @torch.no_grad()
    def quantized_routed_weights(self):
        """Alias native payloads and refresh the converted scales after parameter sync.

        With overlapped parameter gathering, DDP's pre-hook on our aliases finishes
        all-gather before forward.
        Grad-buffer reuse requantizes into TE storage and clears the staging buffer;
        the MOK payload views reference TE storage, not that temporary buffer.
        Scale conversion still needs to run after each optimizer update, in place
        so descriptors keep their addresses. It does not requantize the weights.
        """
        needs_weight_view_update = self._routed_weight_view_cache is None or (
            self.use_mxfp8_weights and self.is_first_microbatch
        )
        if needs_weight_view_update:
            cached_fc1, cached_fc2 = (
                (None, None)
                if self._routed_weight_view_cache is None
                else self._routed_weight_view_cache
            )
            fc1_weight_view = self._routed_weight_view(
                self.routed_fc1_parameters,
                rows=2 * self.intermediate_size,
                columns=self.hidden_size,
                cached_view=cached_fc1,
            )
            fc2_weight_view = self._routed_weight_view(
                self.routed_fc2_parameters,
                rows=self.hidden_size,
                columns=self.intermediate_size,
                cached_view=cached_fc2,
            )
            self._routed_weight_view_cache = (fc1_weight_view, fc2_weight_view)

        self.is_first_microbatch = False
        return self._routed_weight_view_cache

    def _routed_weight_view(self, parameters, *, rows, columns, cached_view):
        """Select the storage adapter using this backend's layout and precision."""
        if self.native_single_grouped_weights:
            return _native_single_grouped_weight_view(
                parameters[0],
                num_experts=self.num_local_experts,
                rows=rows,
                columns=columns,
                use_mxfp8=self.use_mxfp8_weights,
                cached_view=cached_view,
            )
        return _native_split_weight_view(
            parameters,
            rows=rows,
            columns=columns,
            use_mxfp8=self.use_mxfp8_weights,
            cached_view=cached_view,
        )

    # Checkpoint contract: native MCore expert modules own the canonical parameters,
    # optimizer state, and checkpoint shards. This supports regular/distributed
    # save-resume when the backend, weight layout, and model/parallel configuration
    # are unchanged. Baseline<->MOK, single<->non-single, interleaved-layout, and
    # legacy-checkpoint conversion are deliberately outside this integration.
    def sharded_state_dict(self, prefix="", sharded_offsets=(), metadata=None):
        """Emit no aliases; native expert modules own all checkpoint shards."""
        del prefix, sharded_offsets, metadata
        return {}

    def _save_to_state_dict(self, destination, prefix, keep_vars):
        """Emit no aliases in regular state dicts either."""
        del destination, prefix, keep_vars

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    ):
        """Skip parameter aliases and invalidate state derived from native weights."""
        del state_dict, prefix, local_metadata, strict
        del missing_keys, unexpected_keys, error_msgs
        self._routed_weight_view_cache = None
        self._split_main_grad_descriptor_cache = None
        self._egtp_weight_view_cache.clear()
        self._egtp_wgrad_descriptor_cache.clear()
        if self.virtual_layout is not None:
            self.virtual_layout.clear()
        self.is_first_microbatch = True

    def _apply(self, *args, **kwargs):
        """Preserve externally attached parameter attributes across device/dtype moves.

        The routed/shared weights registered on this module are ALIASES of parameters owned by TE
        modules (``TEGroupedLinear`` etc.). ``torch.nn.Module._apply`` moves traceable wrapper
        subclasses (TE quantized tensors such as ``MXFP8Tensor``) with
        ``torch.utils.swap_tensors``, which exchanges the parameter object's whole ``__dict__``.
        TE's own modules re-attach the externally attached state afterwards
        (``TransformerEngineBaseModule._apply``), but this plain module's visit of the *same*
        object (e.g. during ``model.cuda()``) swaps it again and nothing restores it, so mcore's
        ``allreduce`` / ``partition_dim`` / ``tensor_model_parallel`` stamps and TE's
        ``_high_precision_init_val`` are lost. DDP / the layer-wise optimizer then treat the routed
        experts as data-parallel replicas (grads all-reduced across EP ranks, master weights
        sharded over dp_cp, identical experts across the EP group). Mirror TE's fix here.
        """
        snapshots = {
            name: (param, dict(param.__dict__))
            for name, param in self._parameters.items()
            if param is not None
        }
        out = super()._apply(*args, **kwargs)
        for name, (old_param, attrs) in snapshots.items():
            new_param = self._parameters.get(name)
            if new_param is None:
                continue
            for key, value in attrs.items():
                if key in new_param.__dict__:
                    continue
                if isinstance(value, MethodType) and value.__self__ is old_param:
                    value = MethodType(value.__func__, new_param)
                setattr(new_param, key, value)
        # Device/dtype conversion invalidates cached storage views and descriptors.
        self._routed_weight_view_cache = None
        self._split_main_grad_descriptor_cache = None
        self._egtp_weight_view_cache.clear()
        self._egtp_wgrad_descriptor_cache.clear()
        if self.virtual_layout is not None:
            self.virtual_layout.clear()
        self.is_first_microbatch = True
        return out

    def forward(
        self, hidden_states: torch.Tensor, probs: torch.Tensor, routing_map: torch.Tensor
    ) -> torch.Tensor:
        """Run dispatch, routed experts, optional fused shared experts, and combine.

        Args:
            hidden_states: Input activations of shape ``[..., hidden_size]``.
            probs: Router probabilities, flattened to ``[num_tokens, num_experts]``.
            routing_map: Token-to-expert routing map matching ``probs``.

        Returns:
            MoE output with the same shape as ``hidden_states``.
        """
        original_shape = hidden_states.shape
        x = hidden_states.reshape(-1, original_shape[-1]).contiguous()
        probs = probs.reshape(x.shape[0], -1)
        routing_map = routing_map.reshape(x.shape[0], -1)

        # Compact the authoritative route set directly into MOK's fixed [tokens, K]
        # representation. Missing routes are encoded as expert -1 with zero weight.
        router_weights, top_experts = routing_map_to_mok_inputs(probs, routing_map, self.topk)

        mok_offload_manager = off_interface(self.offload_moe_act and self.training, x, "moe_act")
        with mok_offload_manager as x:
            out = self._apply_compact(x, router_weights, top_experts)
        out = mok_offload_manager.group_offload(out, forced_released_tensors=[])
        return out.view(original_shape)

    def forward_null(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Serve peer tokens on the local experts without routing any local token.

        MoK's symmetric workspace needs the same nominal row count on every EP
        rank. Expert -1 denotes an absent route. The differentiable empty sum
        connects successive expert backward calls while sending zero adjoint to
        the local stopped sequence, even if its original values were non-finite.
        """
        if self.virtual_layout is not None:
            raise ValueError("online null participation requires owner-only MoK")
        width = hidden_states.shape[-1]
        rows = hidden_states.numel() // width
        x = hidden_states.reshape(-1)[:0].sum().expand(rows, width).contiguous()
        weights = torch.zeros(rows, self.topk, device=x.device, dtype=torch.float32)
        experts = torch.full((rows, self.topk), -1, device=x.device, dtype=torch.int32)
        return self._apply_compact(x, weights, experts).view_as(hidden_states)

    def _apply_compact(self, x, router_weights, top_experts):
        return _MoKAutograd.apply(
            self,
            x,
            router_weights,
            top_experts,
            self.shared_output_gate_weight,
            *self.autograd_routed_parameters,
            self.shared_fc1_weight,
            self.shared_fc2_weight,
        )
