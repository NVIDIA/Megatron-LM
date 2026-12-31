# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
from __future__ import annotations

import functools
import inspect
import logging
import warnings
import weakref
from collections.abc import Callable, Iterable
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import dataclass
from itertools import chain
from math import ceil
from typing import Optional, Protocol, Tuple

import torch
import torch.nn.functional as F

from megatron.core import tensor_parallel
from megatron.core._rank_utils import warn_single_rank
from megatron.core.activations import situ_glu, situlu, squared_relu, tanh_soft_clamp
from megatron.core.dist_checkpointing.mapping import ShardedStateDict
from megatron.core.dist_checkpointing.utils import replace_prefix_for_sharding
from megatron.core.enums import Fp4Recipe, Fp8Recipe
from megatron.core.extensions.transformer_engine import (
    HAVE_TE,
    TE_GROUPED_GEMM_EXPERT_TOKEN_ALIGNMENT,
    _get_fp8_autocast_for_quant_recipe,
    _get_fp8_autocast_recipe_for_quant_params,
)
from megatron.core.extensions.transformer_engine import (
    mark_grouped_tensor as _mark_te_grouped_tensor,
)
from megatron.core.fp8_utils import is_grouped_tensor
from megatron.core.fusions.fused_bias_geglu import quick_gelu, weighted_bias_quick_geglu_impl
from megatron.core.fusions.fused_bias_swiglu import weighted_bias_swiglu_impl
from megatron.core.fusions.fused_weighted_squared_relu import weighted_squared_relu_impl
from megatron.core.inference.quantization.mxfp8_tensor import MXFP8Tensor, validate_mxfp8_tensor
from megatron.core.inference.quantization.utils import resolve_mxfp8_backend
from megatron.core.inference.utils import InferenceMode
from megatron.core.pipeline_parallel.fine_grained_activation_offload import (
    FineGrainedActivationOffloadingInterface as off_interface,
)
from megatron.core.transformer.mlp import (
    MLP,
    MLPSubmodules,
    TEActivationFunctionBuilder,
    apply_swiglu_sharded_factory,
)
from megatron.core.transformer.module import MegatronModule
from megatron.core.transformer.moe.ep_invariant_combine import (
    EPInvariantCombineArgs,
    num_leaf_blocks,
)
from megatron.core.transformer.moe.moe_utils import (
    ProcessGroupCollection,
    get_align_size_for_quantization,
    skip_routed_expert_padding,
)
from megatron.core.transformer.moe.paged_stash import (
    get_paged_stash_context,
    paged_stash_group_commit,
    paged_stash_group_start,
)
from megatron.core.transformer.moe.token_dispatcher_inference import (
    InferenceAllGatherDispatcherBase,
    NVLSAllGatherVDispatcher,
)
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.transformer.utils import (
    ensure_metadata_has_dp_cp_group,
    sharded_state_dict_default,
)
from megatron.core.typed_torch import apply_module, not_none
from megatron.core.utils import is_te_min_version

if HAVE_TE:
    import transformer_engine as te

    from megatron.core.extensions.transformer_engine import Fp8Padding, Fp8Unpadding

    try:
        from transformer_engine.pytorch.ops.basic.grouped_linear import (
            GRAD_INPUT_BUFFER_KEY,
            OUTPUT_BUFFER_KEY,
        )
    except ImportError:
        GRAD_INPUT_BUFFER_KEY = OUTPUT_BUFFER_KEY = None
else:
    te = None  # type: ignore[assignment, misc]
    Fp8Padding, Fp8Unpadding = None, None
    GRAD_INPUT_BUFFER_KEY = OUTPUT_BUFFER_KEY = None

try:
    import flashinfer.fused_moe as fused_moe
    from flashinfer.fused_moe.core import ActivationType

    HAVE_FLASHINFER = True
except ImportError:
    HAVE_FLASHINFER = False

from megatron.core.inference.moe import ActivationType as McoreActivationType
from megatron.core.inference.moe import InferenceGroupedGemmBackend, mcore_fused_moe, vllm_fused_moe
from megatron.core.inference.moe.flashinfer_mxfp8 import (
    FlashInferCutlassMXFP8Weight,
    FlashInferRoutedMXFP8Weight,
    attach_routed_mxfp8_writeback,
    flashinfer_cutlass_mxfp8_moe,
    flashinfer_routed_mxfp8_moe,
    prepare_cutlass_mxfp8_weights,
    prepare_routed_mxfp8_weights,
    require_flashinfer_cutlass_mxfp8,
    require_flashinfer_routed_mxfp8,
)
from megatron.core.inference.moe.flashinfer_nvfp4 import (
    flashinfer_routed_nvfp4_moe,
    prepare_routed_nvfp4_weights,
    require_flashinfer_routed_nvfp4,
)

logger = logging.getLogger(__name__)


def _te_supports_scaled_tanh_srelu() -> bool:
    """Whether the installed TE provides ``ScaledTanhSReLU`` accepting ``tanh_clamp_scale``.

    Checked by capability rather than version so it works against a development TE, and not
    cached because tests swap the TE module out.
    """
    if not HAVE_TE:
        return False
    try:
        from transformer_engine.pytorch.ops import ScaledTanhSReLU
    except ImportError:
        return False
    return "tanh_clamp_scale" in inspect.signature(ScaledTanhSReLU).parameters


def _require_te_tanh_clamp_support(config) -> None:
    """Raise an actionable error if the op fuser is asked to clamp and the installed TE cannot."""
    if config.activation_func_tanh_clamp_scale is None or _te_supports_scaled_tanh_srelu():
        return
    raise RuntimeError(
        "activation_func_tanh_clamp_scale with use_transformer_engine_op_fuser requires a "
        "Transformer Engine providing ops.ScaledTanhSReLU(tanh_clamp_scale=...). Upgrade "
        "Transformer Engine, or unset use_transformer_engine_op_fuser to use the unfused path."
    )


class GroupedLinearFc1Interface(Protocol):
    """Interface for linear_fc1 module in TEGroupedMLP."""

    def forward(
        self, permuted_local_hidden_states: torch.Tensor, tokens_per_expert: list[int], /
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Forward method for linear_fc1 module."""
        ...

    def backward_dw(self) -> None:
        """Backward method for linear_fc1 module."""
        ...


class GroupedLinearFc1Builder(Protocol):
    """Protocol describing how to build a linear_fc1 layer in TEGroupedMLP."""

    def __call__(
        self,
        num_local_experts: int,
        input_size: int,
        output_size: int,
        /,
        *,
        num_virtual_experts: int = 0,
        config: TransformerConfig,
        init_method: Callable[[torch.Tensor], None],
        bias: bool,
        skip_bias_add: bool,
        is_expert: bool,
        tp_comm_buffer_name: str | None,
        pg_collection: ProcessGroupCollection | None,
        name: str | None = None,
    ) -> GroupedLinearFc1Interface:
        """Builds a linear_fc1 layer for TEGroupedMLP."""
        ...


class GroupedLinearFc2Interface(Protocol):
    """Protocol for linear_fc2 module in TEGroupedMLP."""

    def forward(
        self, intermediate_parallel: torch.Tensor, tokens_per_expert: list[int], /
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Forward method for linear_fc2 module."""
        ...

    def backward_dw(self) -> None:
        """Backward method for linear_fc2 module."""
        ...


class GroupedLinearFc2Builder(Protocol):
    """Protocol describing how to build a linear_fc2 layer in TEGroupedMLP."""

    def __call__(
        self,
        num_local_experts: int,
        input_size: int,
        output_size: int,
        /,
        *,
        num_virtual_experts: int = 0,
        config: TransformerConfig,
        init_method: Callable[[torch.Tensor], None],
        bias: bool,
        skip_bias_add: bool,
        is_expert: bool,
        tp_comm_buffer_name: str | None,
        pg_collection: ProcessGroupCollection | None,
        name: str | None = None,
    ) -> GroupedLinearFc2Interface:
        """Builds a linear_fc2 layer for TEGroupedMLP."""
        ...


@dataclass
class GroupedMLPSubmodules:
    """
    The dataclass for ModuleSpecs of TEGroupedMLP submodules
    including  linear fc1, activation function, linear fc2.
    """

    linear_fc1: GroupedLinearFc1Builder

    linear_fc2: GroupedLinearFc2Builder

    activation_func: TEActivationFunctionBuilder | None = None
    """
    Builder for an activation function module; only used if config.use_te_activation_func is True.
    """


def _token_counts_on_device(tokens_per_expert, device) -> torch.Tensor:
    """Per-expert token counts as an int64 tensor on ``device``.

    Counts that still live on the host (a Python list, or the CPU tensor of a drop-and-pad
    dispatch) are uniform whenever every expert is padded to the same capacity. Those are
    created on the device instead of being uploaded: a CUDA graph capture refuses a blocking
    host-to-device copy and records a non-blocking one with the address of a temporary host
    buffer.
    """
    host_tensor = None
    if isinstance(tokens_per_expert, torch.Tensor):
        if tokens_per_expert.is_cuda or torch.device(device).type != "cuda":
            # Nothing to upload: a device tensor, or a host tensor that stays on the host.
            return tokens_per_expert.to(device=device, dtype=torch.int64, non_blocking=True)
        host_tensor = tokens_per_expert
        counts = tokens_per_expert.tolist()
    else:
        counts = list(tokens_per_expert)
    if counts and all(count == counts[0] for count in counts):
        return torch.full((len(counts),), int(counts[0]), dtype=torch.int64, device=device)
    if host_tensor is not None and not torch.cuda.is_current_stream_capturing():
        # Counts that differ per expert, no capture: the upload that does not wait for the
        # stream, as before.
        return host_tensor.to(device=device, dtype=torch.int64, non_blocking=True)
    return torch.tensor(counts, dtype=torch.int64, device=device)


def _host_token_counts(tokens_per_expert) -> Optional[list]:
    """The per-expert token counts as a Python list where they are known on the host (a list,
    or the CPU tensor of a drop-and-pad dispatch), else ``None``: reading device counts would
    synchronize, which a CUDA graph capture cannot record."""
    if isinstance(tokens_per_expert, torch.Tensor):
        return None if tokens_per_expert.is_cuda else tokens_per_expert.tolist()
    return list(tokens_per_expert)


def _te_runs_grouped_tensors_natively(config) -> bool:
    """Whether Transformer Engine's ``GroupedLinear`` keeps its native grouped-tensor path for
    the model-wide precision of ``config``.

    Where it does not (FP8 delayed scaling, FP32 parameters, an older cuBLASLt, ...) it falls
    back to split-quantize, which reads the split sizes on the host.
    """
    try:
        from transformer_engine.pytorch.module.grouped_linear import (
            is_module_grouped_tensor_path_supported,
        )
    except ImportError:
        # A Transformer Engine without the predicate: keep what the configuration asks for.
        return True
    if config.bf16:
        dtype = torch.bfloat16
    elif config.fp16:
        dtype = torch.float16
    else:
        dtype = torch.float32
    recipe = None
    if config.fp8:
        from megatron.core.fp8_utils import get_fp8_recipe

        recipe = get_fp8_recipe(config)
    elif config.fp4:
        from megatron.core.fp4_utils import get_fp4_recipe

        recipe = get_fp4_recipe(config)
    try:
        return is_module_grouped_tensor_path_supported(recipe, dtype)
    except (RuntimeError, AssertionError):
        # The predicate asks the device (no CUDA device in this process).
        return True


def _block_capture_needs_host_token_counts(
    config, with_fused_impl: bool, single_grouped_parameters: bool
) -> bool:
    """Whether grouped-tensor experts hand Transformer Engine their token counts as a host list
    instead of a device tensor.

    A whole-block capture cannot record a host read. Where Transformer Engine leaves its native
    grouped-tensor path it reads the split sizes on the host, and it would get them as a device
    tensor. The counts of a drop-and-pad dispatch are known on the host, so they stay there, in
    the form the split-quantize path takes. The decision follows the model-wide precision. Not
    with ``single_grouped_parameters`` (a single grouped weight or bias as Transformer Engine
    built the linears, which is not always what the options ask for: they need the native
    path, and Transformer Engine says so itself), the operation fuser (it moves the counts
    itself) or paged stash.
    """
    return (
        getattr(config, "cuda_graph_impl", "none") == "chunk_wise"
        and not with_fused_impl
        and not config.moe_paged_stash
        and config.moe_expert_capacity_factor is not None
        and bool(config.moe_pad_expert_input_to_capacity)
        and not single_grouped_parameters
        and not _te_runs_grouped_tensors_natively(config)
    )


@functools.lru_cache(maxsize=1)
def _te_grouped_tensor_supports_sharded_weights() -> bool:
    """Whether TE threads the sharded parameters through its grouped-tensor path.

    Added by https://github.com/NVIDIA/TransformerEngine/pull/3517.

    TODO: replace with ``is_te_min_version`` once that fix ships in a bumped TE release. Fixed
    and unfixed builds both report 2.20.0.dev0 today, so no version can distinguish them yet.
    """
    try:
        from transformer_engine.pytorch.module.grouped_linear import _GroupedLinear

        signature = inspect.signature(_GroupedLinear._forward_grouped_tensor)
    except (ImportError, AttributeError, ValueError):
        return False
    return "is_dist_weight" in signature.parameters


class _VirtualExpertFC2WgradStore:
    """Start the FC2 virtual-expert gradient reduction when TE enqueues FC2's wgrad GEMM.

    Installed on the executing FC2 GroupedLinear module or op. TE's delayed-wgrad
    protocol hands the wgrad GEMM to ``put`` instead of launching it; this store
    runs the GEMM at once and starts the reduction behind FC1's dgrad and wgrad GEMMs
    instead of the dispatch-backward all-to-all. The queue stays empty, so TE's
    ``backward_dw`` has nothing to run.
    """

    context = None

    def __init__(self, load_balancer) -> None:
        # TE's backward context retains this store; the manager holds routing tensors.
        self._load_balancer = weakref.proxy(load_balancer)

    @staticmethod
    def delay_wgrad_compute() -> bool:
        """TE routes the wgrad GEMM through :meth:`put` when this is true."""
        return True

    def put(self, tensors, wgrad_gemm) -> None:
        """Run the wgrad GEMM now and start FC2's virtual-expert reduction behind it."""
        wgrad_gemm(*tensors)
        self._load_balancer.start_fc2_grad_reduce()


class TEGroupedMLP(MegatronModule):
    """An efficient implementation of the Experts layer using TE's GroupedLinear.

    Executes multiple experts in parallel to maximize computational efficiency.
    """

    # TODO(M4): breaking api, switched from pass in tp_group to pass in pg_collection.
    def __init__(
        self,
        num_local_experts: int,
        config: TransformerConfig,
        submodules: GroupedMLPSubmodules,
        pg_collection: Optional[ProcessGroupCollection] = None,
        name: str | None = None,
    ):
        """
        Args:
            name (str | None): module instance name passed top-down from its paranet module
        """
        super().__init__(config=config)
        self.num_local_experts = num_local_experts
        self.input_size = self.config.hidden_size
        assert not (
            self.config.add_bias_linear and config.bias_dropout_fusion
        ), "bias_dropout_fusion is not supported in TEGroupedMLP when add_bias_linear=True"

        self.ep_group = pg_collection.ep
        self.tp_group = pg_collection.expt_tp
        # Replica coordinates of the shared TE activation extra state (see sharded_state_dict):
        # the joint ETP x EP group and the full expert data-distribution group
        # (expt_dp x EGTP_remat), which gives EGTP_remat peers distinct replica ids like
        # TEGroupedLinear. Resolved leniently because unit tests build this module with
        # minimal duck-typed collections that only carry ``ep`` and ``expt_tp``.
        self.tp_ep_group = getattr(pg_collection, "tp_ep", None)
        self.dp_group = getattr(pg_collection, "expt_dp", None)
        self.dp_group_gtp_remat = getattr(pg_collection, "expt_dp_gtp_remat", None)

        # Double the output width with gated linear unit, see https://arxiv.org/pdf/2002.05202.pdf
        ffn_hidden_size = not_none(self.config.moe_ffn_hidden_size)
        if self.config.gated_linear_unit:
            ffn_hidden_size *= 2

        num_virtual_experts = (
            self.num_local_experts
            if self.config.moe_virtual_expert_load_balance
            and self.config.moe_megakernel_backend is None
            else 0
        )
        self.linear_fc1 = submodules.linear_fc1(
            self.num_local_experts,
            self.input_size if self.config.moe_latent_size is None else self.config.moe_latent_size,
            ffn_hidden_size,
            num_virtual_experts=num_virtual_experts,
            config=self.config,
            init_method=not_none(self.config.init_method),
            bias=self.config.add_bias_linear,
            skip_bias_add=False,
            is_expert=True,
            tp_comm_buffer_name='fc1',
            pg_collection=pg_collection,
            name=(name + ".linear_fc1") if name is not None else None,
        )

        if self.config.use_te_activation_func and not (submodules.activation_func is None):
            self.activation_func = apply_module(submodules.activation_func(config=self.config))
        else:
            self.activation_func = self.config.activation_func

        self.linear_fc2 = submodules.linear_fc2(
            self.num_local_experts,
            not_none(self.config.moe_ffn_hidden_size),
            (
                self.config.hidden_size
                if self.config.moe_latent_size is None
                else self.config.moe_latent_size
            ),
            num_virtual_experts=num_virtual_experts,
            config=self.config,
            init_method=not_none(self.config.output_layer_init_method),
            bias=self.config.add_bias_linear,
            skip_bias_add=True,
            is_expert=True,
            tp_comm_buffer_name='fc2',
            pg_collection=pg_collection,
            name=(name + ".linear_fc2") if name is not None else None,
        )

        self.activation_recompute = (
            self.config.recompute_granularity == 'selective'
            and "moe_act" in self.config.recompute_modules
        )
        if self.activation_recompute and (self.config.fp8 or self.config.fp4):
            from megatron.core.extensions.transformer_engine import set_save_original_input

            set_save_original_input(self.linear_fc2)

        # Keep BF16 overrides on the TE ops path. _fused_forward applies the resolved
        # precision context, and TE selects either a joint fusion or its basic operations.
        self._with_fused_impl: bool = self.config.use_transformer_engine_op_fuser
        # Fused implementation with Transformer Engine op fuser API
        if self.config.use_transformer_engine_op_fuser:
            _require_te_tanh_clamp_support(self.config)
            assert (
                self._is_fused_impl_supported()
            ), "Fused GroupedMLP is not supported for this configuration."

        # Fine-grained activation offloading. "fused_group_mlp" and "expert_fc1" + "moe_act"
        # describe the same thing for the two GroupedMLP paths: the fused TE op-fuser path
        # exposes only the input of the whole fc1 -> act -> fc2 block, the unfused path exposes
        # the fc1 input and the activation input separately. The config accepts either spelling
        # (they are mutually exclusive there); each instance maps it onto its own path.
        # BF16 overrides retain the TE ops path and offload the whole block input as well.
        offloading = self.config.fine_grained_activation_offloading
        self.offload_expert_fc1 = offloading and "expert_fc1" in self.config.offload_modules
        self.offload_moe_act = offloading and "moe_act" in self.config.offload_modules
        self.offload_fused_group_mlp = (
            offloading and "fused_group_mlp" in self.config.offload_modules
        )
        if self._with_fused_impl:
            if self.offload_expert_fc1 or self.offload_moe_act:
                if not (self.offload_expert_fc1 and self.offload_moe_act):
                    # Message text is constant so the default warning filter shows it once.
                    warnings.warn(
                        "Fused GroupedMLPs can only offload the input of the whole "
                        "fc1 -> act -> fc2 block; a partial 'expert_fc1' or 'moe_act' selection "
                        "is treated as 'fused_group_mlp' there."
                    )
                self.offload_fused_group_mlp = True
            self.offload_expert_fc1 = False
            self.offload_moe_act = False
        elif self.offload_fused_group_mlp:
            self.offload_fused_group_mlp = False
            self.offload_expert_fc1 = True
            self.offload_moe_act = True

        # Save the quantized FC1 input for block-scaled FP8 recipes.
        use_block_scaled_fp8 = self.config.fp8 and self.config.fp8_recipe in (
            Fp8Recipe.blockwise,
            Fp8Recipe.mxfp8,
        )
        use_nvfp4 = self.config.fp4 and self.config.fp4_recipe == Fp4Recipe.nvfp4
        if self.offload_expert_fc1 and not (use_block_scaled_fp8 or use_nvfp4):
            from megatron.core.extensions.transformer_engine import set_save_original_input

            set_save_original_input(self.linear_fc1)

        # Routed expert inputs use the same alignment via get_align_size_for_quantization.
        # Probe once here to keep signature inspection out of the first forward pass.
        # Older TE versions select fusion through the legacy environment variable instead.
        self._grouped_linear_kwargs = {}
        if self._with_fused_impl:
            if "split_alignment" in inspect.signature(te.pytorch.ops.GroupedLinear).parameters:
                self._grouped_linear_kwargs["split_alignment"] = (
                    TE_GROUPED_GEMM_EXPERT_TOKEN_ALIGNMENT
                )
        self._fused_ops: Optional[Tuple[torch.nn.Module]] = None
        if (
            self.config.gated_linear_unit
            and self.config.moe_mlp_glu_interleave_size is not None
            and not self._with_fused_impl
        ):
            logger.warning(
                "`moe_mlp_glu_interleave_size=%s` is enabled, but fused MoE MLP implementation "
                "is not supported for this configuration. The non-fused path may incur extra "
                "tensor reordering/copy overhead each forward pass.",
                self.config.moe_mlp_glu_interleave_size,
            )

        self._use_grouped_tensor = self.config.moe_use_grouped_tensor

        # Imported lazily: a module-scope import can silently flip HAVE_GTP to False
        from megatron.core.tensor_parallel import gtp_api

        # GTP wraps a grouped module's weight0..N as a set, so weight0 is representative -- the
        # same assumption TE makes when it gates on weights[0].
        fc1_weight0 = getattr(self.linear_fc1, "weight0", None)
        has_gtp_sharded_weights = gtp_api.HAVE_GTP and gtp_api.is_gtp_param(fc1_weight0)
        # Two independent blockers keep a sharded layer off the grouped-tensor path:
        #   1. Older TE mishandles sharded weights there. Probed rather than version-gated:
        #      fixed and unfixed builds currently share a version.
        #   2. GTP's fp8 gather materializes row-wise data only, but that path needs column-wise
        #      in forward for a trainable weight. Independent of the TE version.
        blocked_by_te = not _te_grouped_tensor_supports_sharded_weights()
        blocked_by_fp8_gather = getattr(fc1_weight0, "_gtp_native_fp8", False)
        if (
            self._use_grouped_tensor
            and not self._with_fused_impl
            and has_gtp_sharded_weights
            and (blocked_by_te or blocked_by_fp8_gather)
        ):
            if self.config.moe_paged_stash:
                raise RuntimeError(
                    "moe_paged_stash requires GroupedTensor execution, but these GTP-sharded "
                    "expert weights require the split-quantize fallback. Disable "
                    "moe_paged_stash for this configuration."
                )
            # Fall back to the split-quantize path, which handles sharded weights.
            # Both sides of the boundary have to agree, so flip both.
            # mcore: selects the tokens_per_expert form below (CUDA tensor vs host list).
            self._use_grouped_tensor = False
            # TE: selects the path inside GroupedLinear.forward, which reads this per-forward.
            self.linear_fc1.use_grouped_tensor = False
            self.linear_fc2.use_grouped_tensor = False
        if self._use_grouped_tensor and _block_capture_needs_host_token_counts(
            self.config,
            self._with_fused_impl,
            # Read off the linears: Transformer Engine builds per-expert parameters where the
            # single grouped ones are not enabled in its environment.
            single_grouped_parameters=any(
                getattr(linear, flag, False)
                for linear in (self.linear_fc1, self.linear_fc2)
                for flag in ("single_grouped_weight", "single_grouped_bias")
            ),
        ):
            # Both sides of the boundary have to agree, as above.
            self._use_grouped_tensor = False
            self.linear_fc1.use_grouped_tensor = False
            self.linear_fc2.use_grouped_tensor = False
        if self.config.fp8 or self.config.fp4 or self._use_grouped_tensor:
            assert HAVE_TE, "Quantized or TE grouped-tensor GroupedMLP execution requires TE."
            align_size = (
                get_align_size_for_quantization(self.config) if self._use_grouped_tensor else None
            )
            self.quantization_padding = Fp8Padding(self.num_local_experts, align_size=align_size)
            self.quantization_unpadding = Fp8Unpadding(
                self.num_local_experts, align_size=align_size
            )

    def bind_virtual_experts(self, load_balancer) -> None:
        """Bind native and virtual runtime weights after main gradients are initialized."""
        if self._fused_ops is not None:
            raise RuntimeError("Virtual-expert weights must be bound before fused ops are created.")

        for fc_layer, linear in enumerate((self.linear_fc1, self.linear_fc2)):
            runtime_weights = load_balancer.runtime_weights(fc_layer)
            if len(runtime_weights) != linear.num_gemms:
                raise ValueError("Runtime weight count must match grouped-linear GEMMs.")
            # TE's unfused path reads weight{i} with getattr(); the fused op copies these
            # same references below. Avoid registering virtual experts as parameters so DDP
            # and checkpointing don't pick them up.
            for index, weight in enumerate(runtime_weights):
                object.__setattr__(linear, f"weight{index}", weight)
        # For non GTP, trigger the virtual expert reduce scatter on TE's 'wgrad_store'
        if not getattr(self.linear_fc2.weight0, "is_distributed_weight", False):
            self.linear_fc2.wgrad_store = _VirtualExpertFC2WgradStore(load_balancer)

    def _apply_packed_bias(
        self, intermediate_parallel, packed_bias, tokens_per_expert, permuted_probs
    ):
        """Apply a packed expert bias without reading token counts on the host."""
        # TODO: get rid of the .float() by having fused kernel compute in FP32
        shape = intermediate_parallel.shape
        hidden_size = shape[-1]
        output_dtype = intermediate_parallel.dtype
        flat_output = intermediate_parallel.view(-1, hidden_size).float()
        flat_probs = permuted_probs.reshape(-1, 1).float()
        if self.config.moe_paged_stash:
            # The multiply below saves these two token-shaped operands. The additive output
            # operand is not saved by autograd and does not need a marker.
            _mark_te_grouped_tensor(flat_probs)

        if tokens_per_expert.device != packed_bias.device:
            raise ValueError("Packed MoE bias and tokens_per_expert must be on the same device.")

        # Permutation stores tokens contiguously by expert. Repeat bias row e by that expert's
        # token count to create one bias row per permuted token:
        #
        #   packed_bias        = [bias_e0, bias_e1]
        #   tokens_per_expert  = [       2,       1]
        #   bias_per_token     = [bias_e0, bias_e0, bias_e1]
        #
        # output_size avoids a stream synchronization to compute sum(tokens_per_expert).
        # Cast before repeating so both forward arithmetic and repeat_interleave's backward
        # reduction are computed in FP32. Autograd casts the final parameter gradient once.
        bias_per_token = torch.repeat_interleave(
            packed_bias.float(), tokens_per_expert, dim=0, output_size=flat_output.size(0)
        )
        if self.config.moe_paged_stash:
            _mark_te_grouped_tensor(bias_per_token)
        return (flat_output + bias_per_token * flat_probs).view(shape).to(output_dtype)

    def _apply_bias(self, intermediate_parallel, bias_parallel, tokens_per_expert, permuted_probs):
        if bias_parallel is None:
            return intermediate_parallel

        # CUDA-graph-safe packed path. With single_grouped_bias=True, TE returns one packed
        # GroupedTensor [num_experts, hidden_size]. The grouped-tensor backend also provides
        # tokens_per_expert as a tensor on the same device.
        if isinstance(bias_parallel, torch.Tensor) and isinstance(tokens_per_expert, torch.Tensor):
            return self._apply_packed_bias(
                intermediate_parallel, bias_parallel, tokens_per_expert, permuted_probs
            )

        # CPU-metadata path. The legacy contract returns List[Tensor[hidden_size]], and
        # torch.split plus the Python zip below require concrete host token counts. A packed
        # bias paired with Python counts also uses this compatibility path. Counts that the
        # forward still had on the host (a drop-and-pad dispatch) travel with the tensor;
        # converting a device tensor with .tolist() synchronizes and copies device data to the
        # host, which a CUDA graph capture cannot record.
        if isinstance(tokens_per_expert, torch.Tensor):
            host_token_counts = getattr(tokens_per_expert, "host_token_counts", None)
            tokens_per_expert = (
                host_token_counts if host_token_counts is not None else tokens_per_expert.tolist()
            )

        shape = intermediate_parallel.shape
        flat_output = intermediate_parallel.view(-1, shape[-1])
        return (
            torch.cat(
                [
                    t + b * p
                    for t, b, p in zip(
                        torch.split(flat_output, tokens_per_expert),
                        bias_parallel,
                        torch.split(permuted_probs, tokens_per_expert),
                    )
                ]
            )
            .view(shape)
            .to(intermediate_parallel.dtype)
        )

    def _is_fused_impl_supported(self) -> bool:
        """Check if the TE op fuser supports implementing this module.

        Logs a warning for each unsatisfied condition to aid debugging
        (e.g. when CUDA graph fails because the CuTe DSL fused kernel
        was not activated and GroupedLinear falls back to tolist()).
        """

        def _unsupported(reason):
            logger.warning("TE fused GroupedMLP not available: %s", reason)
            return False

        def _activation_name():
            return getattr(
                self.config.activation_func, "__name__", str(self.config.activation_func)
            )

        # Check Transformer Engine installation
        if not HAVE_TE:
            return _unsupported("Transformer Engine is not installed")
        try:
            from transformer_engine.pytorch import ops as te_ops
        except ImportError:
            return _unsupported("TE too old (missing pytorch.ops)")
        if not hasattr(te_ops, "GroupedLinear") or not hasattr(te_ops, "ScaledSwiGLU"):
            return _unsupported("TE too old (missing GroupedLinear/ScaledSwiGLU ops)")

        if not is_te_min_version("2.14.0"):
            return _unsupported("TE version < 2.14.0")

        # Check for unsupported features
        if self.tp_group.size() > 1:
            return _unsupported(f"expert TP > 1 (tp_size={self.tp_group.size()})")
        if self.config.moe_apply_probs_on_input:
            return _unsupported("moe_apply_probs_on_input enabled")

        # Check grouped linear modules
        if not isinstance(self.linear_fc1, te.pytorch.GroupedLinear):
            return _unsupported(f"linear_fc1 is {type(self.linear_fc1).__name__}")
        if not isinstance(self.linear_fc2, te.pytorch.GroupedLinear):
            return _unsupported(f"linear_fc2 is {type(self.linear_fc2).__name__}")
        if (
            self.linear_fc2.use_bias
            and "scale_bias" not in inspect.signature(te_ops.GroupedLinear.__init__).parameters
        ):
            # Older TE op-fuser versions cannot scale FC2 bias by router probabilities
            return _unsupported("TE GroupedLinear op lacks scale_bias (needed for FC2 bias)")

        # Check activation: SwiGLU, SiTU-GLU, quick GEGLU, or weighted squared ReLU.
        # Clamped SwiGLU (e.g. DSv4) routes through ScaledClampedQGeGLU with
        # alpha=1.0, since the cuDNN geglu kernel is a superset of swiglu.
        # Use config.activation_func instead of self.activation_func because when
        # use_te_activation_func is True, self.activation_func is a TE module, not the raw function.
        use_glu_fusion = self.config.gated_linear_unit and self.config.activation_func in (
            F.silu,
            situlu,
            quick_gelu,
        )
        use_srelu_fusion = (
            self.config.activation_func == squared_relu
            and self.config.use_fused_weighted_squared_relu
            and not self.config.gated_linear_unit
        )
        if not (use_glu_fusion or use_srelu_fusion):
            return _unsupported(
                f"unsupported activation {_activation_name()} "
                f"(gated_linear_unit={self.config.gated_linear_unit}, "
                f"use_fused_weighted_squared_relu={self.config.use_fused_weighted_squared_relu})"
            )
        # TE scaled GLUs expose a reserved recompute keyword but reject True at construction.
        # Keep the dev support boundary; non-gated SReLU recompute is independent.
        if use_glu_fusion and self.activation_recompute:
            return _unsupported(
                "Transformer Engine scaled GLU ops do not support activation recompute"
            )
        if self.config.activation_func_tanh_clamp_scale is not None:
            # Soft-clamped gated activations require the unfused SiTU-GLU path.
            if not use_srelu_fusion or not _te_supports_scaled_tanh_srelu():
                return _unsupported("soft clamp requires ScaledTanhSReLU")
        if self.config.activation_func == situlu:
            if not hasattr(te_ops, "ScaledSiTUGLU"):
                return _unsupported("SiTU-GLU needs ScaledSiTUGLU")
        elif self.config.activation_func == F.silu:
            if self.config.activation_func_clamp_value is not None:
                if not is_te_min_version("2.17.0.dev0"):
                    return _unsupported("clamped SwiGLU needs TE >= 2.17.0.dev0")
                if not hasattr(te_ops, "ScaledClampedQGeGLU"):
                    return _unsupported("clamped SwiGLU needs ScaledClampedQGeGLU")
        elif self.config.activation_func == quick_gelu:
            if not hasattr(te_ops, "ScaledClampedQGeGLU"):
                return _unsupported("quick_gelu needs TE >= 2.15")
        elif self.config.activation_func == squared_relu:
            if not hasattr(te_ops, "ScaledSReLU"):
                return _unsupported("weighted squared_relu needs ScaledSReLU")

        if use_glu_fusion and getattr(self, "activation_recompute", False):
            if self.config.activation_func is situlu:
                activation_op = te_ops.ScaledSiTUGLU
            elif (
                self.config.activation_func is quick_gelu
                or self.config.activation_func_clamp_value is not None
            ):
                activation_op = te_ops.ScaledClampedQGeGLU
            else:
                activation_op = te_ops.ScaledSwiGLU
            if "activation_recompute_in_mlp" not in inspect.signature(activation_op).parameters:
                return _unsupported("TE scaled GLU op does not support activation recompute")

        # TE can execute GroupedLinear -> activation -> GroupedLinear without a fused kernel.
        # Leave CuTeDSL eligibility and layout checks to TE's fusion matcher.
        return True

    def _make_fused_ops(self) -> torch.nn.Module:
        """Construct fused module for FC1, activation, and FC2."""

        assert HAVE_TE, "_make_fused_ops requires Transformer Engine."

        def register_grouped_linear_params(
            op: torch.nn.Module,
            linear: torch.nn.Module,
            single_grouped_weight: bool,
            single_grouped_bias: bool,
        ) -> None:
            """Give a fused op the weights exposed by its source GroupedLinear."""
            if single_grouped_weight:
                op.register_parameter("weight", linear.get_parameter("weight"))
                for idx in range(linear.num_gemms):
                    op.register_parameter(f"weight{idx}", None)
            else:
                op.register_parameter("weight", None)
                for idx in range(linear.num_gemms):
                    op.register_parameter(f"weight{idx}", getattr(linear, f"weight{idx}"))

            if not linear.use_bias:
                return

            if single_grouped_bias:
                op.register_parameter("bias", linear.get_parameter("bias"))
                for idx in range(linear.num_gemms):
                    op.register_parameter(f"bias{idx}", None)
            else:
                op.register_parameter("bias", None)
                for idx in range(linear.num_gemms):
                    op.register_parameter(f"bias{idx}", linear.get_parameter(f"bias{idx}"))

        # Container for fusible ops
        ops = te.pytorch.ops.Sequential()

        # Check if there are 1 or "num_gemms" params in the GroupedLinear module.
        fc1_single_grouped_weight = self.linear_fc1.single_grouped_weight
        fc1_weight_dtype = (
            self.linear_fc1.weight.dtype
            if fc1_single_grouped_weight
            else self.linear_fc1.weight0.dtype
        )
        fc2_single_grouped_weight = self.linear_fc2.single_grouped_weight
        fc2_weight_dtype = (
            self.linear_fc2.weight.dtype
            if fc2_single_grouped_weight
            else self.linear_fc2.weight0.dtype
        )
        fc1_single_grouped_bias = self.linear_fc1.single_grouped_bias
        fc2_single_grouped_bias = self.linear_fc2.single_grouped_bias
        # Mirror the wrapper's combined delay-wgrad mode (config.delay_wgrad_compute OR
        # config.overlap_dispatch_backward_with_experts_wgrad) — see TEGroupedLinear.__init__.
        # Using config.delay_wgrad_compute alone would silently drop the overlap optimization
        # for runs that enable it via overlap_dispatch_backward_with_experts_wgrad.
        fc1_delay_wgrad_compute = self.linear_fc1.delay_wgrad_compute
        fc2_delay_wgrad_compute = self.linear_fc2.delay_wgrad_compute

        # Create a parameterless op shell and then attach the existing GroupedLinear weights below.
        # Using meta avoids allocating duplicate weights for the fused wrapper.
        op = te.pytorch.ops.GroupedLinear(
            self.linear_fc1.num_gemms,
            self.linear_fc1.in_features,
            self.linear_fc1.out_features,
            bias=self.linear_fc1.use_bias,
            device="meta",
            dtype=fc1_weight_dtype,
            accumulate_into_main_grad=self.linear_fc1.fuse_wgrad_accumulation,
            single_grouped_weight=fc1_single_grouped_weight,
            single_grouped_bias=fc1_single_grouped_bias,
            delay_wgrad_compute=fc1_delay_wgrad_compute,
            **getattr(self, "_grouped_linear_kwargs", {}),
        )

        # In single grouped mode, clear stale per-expert meta params so TE does not reset
        # the op and replace the shared DDP parameter with a fresh one lacking main_grad.
        register_grouped_linear_params(
            op, self.linear_fc1, fc1_single_grouped_weight, fc1_single_grouped_bias
        )
        ops.append(op)

        # Activation and post-multiply probs (SwiGLU, SiTU-GLU, clamped GeGLU, or SReLU).
        # TE's ScaledClampedQGeGLU computes sigmoid(alpha * x) * x, so
        # alpha=1.702 gives quick_gelu and alpha=1.0 gives silu/swiglu.
        # With cuDNN FE >= 1.24.0 the alpha, limit and offset are
        # forwarded as runtime params to the cuDNN kernel.
        glu_interleave = self.config.moe_mlp_glu_interleave_size
        activation_recompute_in_mlp = bool(getattr(self, "activation_recompute", False))
        if self.config.activation_func is situlu and self.config.gated_linear_unit:
            situ_kwargs = {}
            if (
                "activation_recompute_in_mlp"
                in inspect.signature(te.pytorch.ops.ScaledSiTUGLU).parameters
            ):
                situ_kwargs["activation_recompute_in_mlp"] = activation_recompute_in_mlp
            op = te.pytorch.ops.ScaledSiTUGLU(
                glu_interleave_size=glu_interleave,
                beta1=self.config.situ_glu_beta1,
                beta2=self.config.situ_glu_beta2,
                **situ_kwargs,
            )
        elif self.config.activation_func == F.silu and self.config.gated_linear_unit:
            clamp_value = self.config.activation_func_clamp_value
            if clamp_value is not None:
                clamped_glu_kwargs = {
                    "glu_interleave_size": glu_interleave,
                    "alpha": 1.0,
                    "limit": clamp_value,
                    "glu_linear_offset": 0.0,
                }
                if (
                    "activation_recompute_in_mlp"
                    in inspect.signature(te.pytorch.ops.ScaledClampedQGeGLU).parameters
                ):
                    clamped_glu_kwargs["activation_recompute_in_mlp"] = activation_recompute_in_mlp
                op = te.pytorch.ops.ScaledClampedQGeGLU(**clamped_glu_kwargs)
            else:
                if (
                    "activation_recompute_in_mlp"
                    in inspect.signature(te.pytorch.ops.ScaledSwiGLU).parameters
                ):
                    op = te.pytorch.ops.ScaledSwiGLU(
                        glu_interleave_size=glu_interleave,
                        activation_recompute_in_mlp=activation_recompute_in_mlp,
                    )
                else:
                    op = te.pytorch.ops.ScaledSwiGLU(glu_interleave_size=glu_interleave)
        elif self.config.activation_func == quick_gelu and self.config.gated_linear_unit:
            clamp = self.config.activation_func_clamp_value
            if clamp is not None:
                if (
                    "activation_recompute_in_mlp"
                    in inspect.signature(te.pytorch.ops.ScaledClampedQGeGLU).parameters
                ):
                    op = te.pytorch.ops.ScaledClampedQGeGLU(
                        glu_interleave_size=glu_interleave,
                        activation_recompute_in_mlp=activation_recompute_in_mlp,
                        limit=clamp,
                    )
                else:
                    op = te.pytorch.ops.ScaledClampedQGeGLU(
                        glu_interleave_size=glu_interleave, limit=clamp
                    )
            else:
                if (
                    "activation_recompute_in_mlp"
                    in inspect.signature(te.pytorch.ops.ScaledClampedQGeGLU).parameters
                ):
                    op = te.pytorch.ops.ScaledClampedQGeGLU(
                        glu_interleave_size=glu_interleave,
                        activation_recompute_in_mlp=activation_recompute_in_mlp,
                    )
                else:
                    op = te.pytorch.ops.ScaledClampedQGeGLU(glu_interleave_size=glu_interleave)
        elif (
            self.config.activation_func == squared_relu
            and self.config.use_fused_weighted_squared_relu
            and not self.config.gated_linear_unit
        ):
            clamp_scale = self.config.activation_func_tanh_clamp_scale
            if clamp_scale is not None:
                srelu_cls = te.pytorch.ops.ScaledTanhSReLU
                kwargs = {"tanh_clamp_scale": clamp_scale}
            else:
                srelu_cls = te.pytorch.ops.ScaledSReLU
                kwargs = {}
            if "activation_recompute_in_mlp" in inspect.signature(srelu_cls).parameters:
                kwargs["activation_recompute_in_mlp"] = activation_recompute_in_mlp
            op = srelu_cls(**kwargs)
        else:
            raise RuntimeError(
                "_make_fused_ops expected SwiGLU, SiTU-GLU, quick_gelu, or weighted "
                "squared_relu; "
                "call _is_fused_impl_supported() before constructing fused ops."
            )
        ops.append(op)

        # FC2
        fc2_bias_kwargs = {"scale_bias": True} if self.linear_fc2.use_bias else {}
        op = te.pytorch.ops.GroupedLinear(
            self.linear_fc2.num_gemms,
            self.linear_fc2.in_features,
            self.linear_fc2.out_features,
            bias=self.linear_fc2.use_bias,
            device="meta",
            dtype=fc2_weight_dtype,
            accumulate_into_main_grad=self.linear_fc2.fuse_wgrad_accumulation,
            single_grouped_weight=fc2_single_grouped_weight,
            single_grouped_bias=fc2_single_grouped_bias,
            delay_wgrad_compute=fc2_delay_wgrad_compute,
            # Preserve p * (FC2(x) + bias) after the scaled activation moves p before FC2.
            **fc2_bias_kwargs,
            **getattr(self, "_grouped_linear_kwargs", {}),
        )

        # In single grouped mode, clear stale per-expert meta params so TE does not reset
        # the op and replace the shared DDP parameter with a fresh one lacking main_grad.
        register_grouped_linear_params(
            op, self.linear_fc2, fc2_single_grouped_weight, fc2_single_grouped_bias
        )
        op.wgrad_store = self.linear_fc2.wgrad_store
        ops.append(op)

        # Emulate submodule pre-forward hooks
        ops.register_forward_pre_hook(self._make_fused_impl_pre_forward_hook())
        ops.register_forward_hook(self._make_fused_impl_post_forward_hook())

        return ops

    def _make_fused_impl_pre_forward_hook(self) -> Callable:
        """Make function that calls submodule pre-forward callback hooks.

        This is intended for compatibility with
        DistributedDataParallel/FSDP hooks that trigger parameter
        all-gathers. It does not support general pre-forward hooks
        since they may manipulate intermediate tensors that are never
        instantiated by the fused implementation.

        """

        def forward_pre_hook(module, *_) -> None:
            for submodule in chain(self.linear_fc1.modules(), self.linear_fc2.modules()):
                for hook in submodule._forward_pre_hooks.values():
                    # Assume that hook does not interact with input
                    ret = hook(submodule, None)
                    if ret is not None:
                        raise RuntimeError(
                            f"Applying a fused implementation for {self.__class__.__name__}, "
                            f"but a {submodule.__class__.__name__} submodule "
                            "has a pre-forward hook that modifies the input tensor."
                        )
            self._ensure_main_grad_for_fused_impl()

        return forward_pre_hook

    def _make_fused_impl_post_forward_hook(self) -> Callable:
        """Forward submodule hooks to the fused output.

        Megatron FSDP uses GroupedLinear forward hooks to attach parameter
        all-gathers immediately before backward. The op fuser bypasses the
        GroupedLinear module calls, so attach those hooks to the fused MLP output.
        """

        def forward_post_hook(_module, _inputs, output):
            for submodule in chain(self.linear_fc1.modules(), self.linear_fc2.modules()):
                for hook_id, hook in submodule._forward_hooks.items():
                    if hook_id in submodule._forward_hooks_with_kwargs:
                        ret = hook(submodule, (), {}, output)
                    else:
                        ret = hook(submodule, (), output)
                    if ret is not None:
                        output = ret
            return output

        return forward_post_hook

    @staticmethod
    def _ensure_main_grad(linear_module: torch.nn.Module) -> None:
        """Expose FSDP main_grad buffers without changing the owner's accumulation policy."""
        if not getattr(linear_module, "fuse_wgrad_accumulation", False):
            return
        for param in linear_module.parameters(recurse=False):
            get_main_grad = getattr(param, "get_main_grad", None)
            if get_main_grad is not None and getattr(param, "main_grad", None) is None:
                param.main_grad = get_main_grad()

    def _ensure_main_grad_for_fused_impl(self) -> None:
        """Expose wrapper parameter main_grad buffers before TE fused ops run."""
        self._ensure_main_grad(self.linear_fc1)
        self._ensure_main_grad(self.linear_fc2)

    def _get_paged_stash_scope(self, permuted_local_hidden_states, tokens_per_expert):
        """Start a paged-stash group and return the input and saved-tensor context."""
        if not self.config.moe_paged_stash:
            return permuted_local_hidden_states, nullcontext()

        permuted_local_hidden_states = paged_stash_group_start(permuted_local_hidden_states)
        max_num_tokens = permuted_local_hidden_states.shape[0]
        # Average/expected tokens is a pre-padding estimate used by paged stashing heuristics.
        # moe_expert_rank_capacity_factor is required when moe_paged_stash is enabled.
        cap_factor = self.config.moe_expert_rank_capacity_factor
        avg_num_tokens = (
            int(max_num_tokens // cap_factor) if cap_factor is not None and cap_factor > 0 else None
        )
        return permuted_local_hidden_states, get_paged_stash_context(
            name="grouped_mlp",
            max_num_tokens=max_num_tokens,
            num_tokens_tensor=tokens_per_expert.sum(),
            avg_num_tokens=avg_num_tokens,
        )

    def _fused_forward(
        self,
        permuted_local_hidden_states: torch.Tensor,
        tokens_per_expert: torch.Tensor,
        permuted_probs: torch.Tensor,
        output_buffer: Optional[torch.Tensor] = None,
        grad_input_buffer: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Forward pass using Transformer Engine operation fuser API."""

        # Resolve after GPTModel's finish_init sweep, using the original modules' current
        # train/eval mode. The whole TE sequence must execute under one precision override.
        fc1_recipe = _get_fp8_autocast_recipe_for_quant_params(
            self.linear_fc1.te_quant_params, self.linear_fc1.training
        )
        fc2_recipe = _get_fp8_autocast_recipe_for_quant_params(
            self.linear_fc2.te_quant_params, self.linear_fc2.training
        )
        if fc1_recipe != fc2_recipe:
            raise ValueError(
                "TE grouped-MLP op-fuser requires the same precision override for linear_fc1 "
                "and linear_fc2. Apply the override to both linears."
            )
        quant_context = (
            nullcontext() if fc1_recipe is None else _get_fp8_autocast_for_quant_recipe(fc1_recipe)
        )

        # Construct fused impl if needed
        # Note: We initialize during the first forward pass in case
        # the params are modified after the constructor.
        # Note: The fused impl is stored in a tuple to avoid
        # registering submodules.
        if self._fused_ops is None:
            self._fused_ops = (self._make_fused_ops(),)
        (ops,) = self._fused_ops

        # Apply padding if needed
        unpadded_tokens_per_expert = None
        # Some dispatchers have already padded each expert's token segment before the tokens
        # reach this module:
        #   * router padding changes the routing map before dispatch;
        #   * HybridEP/NCCL-EP pad as part of their fused dispatch/permute operation;
        #   * DeepEP can pad in the fused local permutation after communication.
        # Padding those tensors again would insert a second set of dummy tokens and make
        # tokens_per_expert disagree with the already-permuted token buffer, so skip the local
        # Fp8Padding fallback in those cases.
        if skip_routed_expert_padding(self.config):
            pass
        # Regular AllToAll normally reaches this branch because its permutation does not insert
        # the padding needed by the fused grouped-MLP contract. FP8/FP4 require recipe-specific
        # alignment, while the TE operation-fuser grouped-tensor path requires expert segments
        # aligned to TE_GROUPED_GEMM_EXPERT_TOKEN_ALIGNMENT.
        elif self.config.fp8 or self.config.fp4 or self._use_grouped_tensor:
            tokens_per_expert = tokens_per_expert.tolist()
            unpadded_tokens_per_expert = tokens_per_expert
            permuted_local_hidden_states, tokens_per_expert = self.quantization_padding(
                permuted_local_hidden_states, tokens_per_expert
            )
            permuted_probs, _ = self.quantization_padding(
                permuted_probs.unsqueeze(-1), unpadded_tokens_per_expert
            )
            permuted_probs = permuted_probs.squeeze(-1)
            tokens_per_expert = _token_counts_on_device(tokens_per_expert, permuted_probs.device)

        if self._use_grouped_tensor:
            tokens_per_expert = _token_counts_on_device(
                tokens_per_expert, permuted_local_hidden_states.device
            )
        else:
            raise RuntimeError(
                "The Transformer Engine operation-fuser MoE path requires "
                "moe_use_grouped_tensor=True."
            )
        permuted_local_hidden_states, stash_context = self._get_paged_stash_scope(
            permuted_local_hidden_states, tokens_per_expert
        )
        fine_grained_activation_offloading = getattr(self, "offload_fused_group_mlp", False)
        offload_name = "fused_group_mlp"
        fused_group_mlp_manager = off_interface(
            fine_grained_activation_offloading, permuted_local_hidden_states, offload_name
        )
        with fused_group_mlp_manager as permuted_local_hidden_states:
            # In case of MXFP8 Dispatch permuted_local_hidden_states is GroupedTensor which does
            # not have a single backing storage to release. Rely on garbage collection to do its
            # job.
            forced_released_tensors = (
                [permuted_local_hidden_states]
                if fine_grained_activation_offloading
                and output_buffer is None
                and not is_grouped_tensor(permuted_local_hidden_states)
                else []
            )
            # Deterministic mode: TE's op fuser builds its CuTe fused grouped MLP only for the
            # MXFP8 / NVFP4 recipes, and that fused backward accumulates the routing-prob
            # gradient (dprob) with atomics inside the cuDNN dactivation epilogue, so the router
            # gradient is not bit-reproducible (newer TE raises for this on the GLU path). Feed a
            # unit scale to the fused op and apply the probs on the FC2 output instead: without
            # an FC2 bias the two placements are the same function, and the prob gradient
            # becomes an ordinary (deterministic) torch reduction. The BF16 op-fuser path runs
            # the separate scaled-GLU op, whose scale gradient is already reproducible, so it is
            # left untouched and its numerics do not change.
            post_probs = None
            fused_cute_grouped_mlp = (
                self.config.fp8 and self.config.fp8_recipe == Fp8Recipe.mxfp8
            ) or (self.config.fp4 and self.config.fp4_recipe == Fp4Recipe.nvfp4)
            if getattr(self.config, "deterministic_mode", False) and fused_cute_grouped_mlp:
                if self.linear_fc2.use_bias:
                    raise RuntimeError(
                        "deterministic_mode with the Transformer Engine operation-fuser grouped "
                        "MLP requires FC2 without bias: the routing probabilities are applied on "
                        "the FC2 output, which is only exact when FC2 has no bias."
                    )
                if output_buffer is not None:
                    # NCCL-EP zero-copy has the combine read the FC2 output straight out of the
                    # symmetric buffer the fused op writes; applying the probs afterwards would
                    # leave that buffer unscaled.
                    raise RuntimeError(
                        "deterministic_mode is not supported with moe_ncclep_zero_copy: the "
                        "routing probabilities are applied on the FC2 output outside the fused "
                        "op, which cannot target the zero-copy symmetric output buffer."
                    )
                # moe_combine_bwd_dtype is the wire dtype of the gradient that the NCCL-EP combine
                # all-to-all sends back in backward. With 'mxfp8' that gradient reaches FC2
                # already quantized, so no autograd op may sit between FC2 and the combine.
                if self.config.moe_combine_bwd_dtype != "bf16":
                    raise RuntimeError(
                        "deterministic operation-fuser grouped MLP requires "
                        "moe_combine_bwd_dtype='bf16': FC2 consumes the quantized combine "
                        "gradient as-is, so probability scaling cannot run after FC2."
                    )
                # TE's fused scaled-activation dprob uses atomics. Applying the probabilities
                # after FC2 gives an ordinary torch reduction. FC2 scales its bias by the same
                # probabilities, so with unit scales the output is still p * (FC2(act) + bias).
                # Whether the FC2 bias gradient is deterministic is left to TE to enforce.
                post_probs = permuted_probs
                permuted_probs = torch.ones_like(permuted_probs)
            with stash_context, quant_context:
                # NCCL-EP zero-copy: route the fc2 output (fwd combine reads it one-sided) and the
                # fc1 dgrad (bwd dispatch scatters it one-sided) into caller-provided symm buffers.
                # op_kwargs keys are basic-op indices into [fc1, activation, fc2]: 0=fc1, -1=fc2.
                op_kwargs = {}
                if output_buffer is not None:
                    op_kwargs[-1] = {OUTPUT_BUFFER_KEY: output_buffer}
                if grad_input_buffer is not None:
                    op_kwargs[0] = {GRAD_INPUT_BUFFER_KEY: grad_input_buffer}
                # Call fused impl
                fc2_extra_inputs = (
                    (tokens_per_expert, permuted_probs)
                    if self.linear_fc2.use_bias
                    else (tokens_per_expert,)
                )
                output = ops(
                    permuted_local_hidden_states,
                    tokens_per_expert,  # FC1
                    permuted_probs,  # Scaled activation
                    *fc2_extra_inputs,  # FC2 splits and, for bias, its per-token scale
                    **({"op_kwargs": op_kwargs} if op_kwargs else {}),
                )
                if post_probs is not None:
                    output = (output * post_probs.unsqueeze(-1).float()).to(output.dtype)
        output = fused_group_mlp_manager.group_offload(
            output,
            forced_released_tensors=forced_released_tensors,
            delay_offload=self.config.delay_offload_until_cuda_graph,
        )
        # Remove padding if needed
        if unpadded_tokens_per_expert is not None:
            output = self.quantization_unpadding(output, unpadded_tokens_per_expert)
        if self.config.moe_paged_stash:
            output = paged_stash_group_commit(output, name="grouped_mlp")
        return output

    @staticmethod
    def _remove_glu_interleaving(x: torch.Tensor, interleave_size: int) -> torch.Tensor:
        """Reorder interleaved GLU blocks so gate and linear halves are contiguous."""
        shape = x.size()
        x = x.reshape(-1, shape[-1] // (2 * interleave_size), 2, interleave_size)
        x = x.transpose(1, 2).contiguous()
        x = x.view(shape)
        return x

    def _unfused_forward(
        self,
        permuted_local_hidden_states: torch.Tensor,
        tokens_per_expert: torch.Tensor | list[int],
        permuted_probs: torch.Tensor,
    ) -> torch.Tensor:
        """Run FC1, activation, and FC2 without the TE operation fuser."""
        if self.config.moe_apply_probs_on_input:
            assert (
                self.config.moe_router_topk == 1
            ), "`moe_apply_probs_on_input` only works with `moe_router_topk`=1."
            # MulBackward saves both operands before GroupedLinear sees the scaled input.
            if self.config.moe_paged_stash:
                _mark_te_grouped_tensor(permuted_local_hidden_states, permuted_probs)
            original_dtype = permuted_local_hidden_states.dtype
            permuted_local_hidden_states = permuted_probs * permuted_local_hidden_states
            permuted_local_hidden_states = permuted_local_hidden_states.to(original_dtype)
            # Probs already applied, so reset to 1.
            permuted_probs = torch.ones_like(permuted_probs)

        def bias_act_func(intermediate_parallel, bias_parallel, permuted_probs):
            if self.config.moe_paged_stash:
                _mark_te_grouped_tensor(intermediate_parallel, permuted_probs)

            # Whether activation function is interleaved GLU
            with_glu_interleaving = (
                self.config.gated_linear_unit
                and self.config.moe_mlp_glu_interleave_size is not None
            )

            if self.config.use_te_activation_func:
                if bias_parallel is not None:
                    intermediate_parallel = intermediate_parallel + bias_parallel
                if with_glu_interleaving:
                    intermediate_parallel = self._remove_glu_interleaving(
                        intermediate_parallel, self.config.moe_mlp_glu_interleave_size
                    )
                if self.activation_func is situlu:
                    intermediate_parallel = situlu(
                        intermediate_parallel,
                        self.config.situ_glu_beta1,
                        self.config.situ_glu_beta2,
                    )
                else:
                    intermediate_parallel = self.activation_func(intermediate_parallel)
                if permuted_probs is not None:
                    original_dtype = intermediate_parallel.dtype
                    intermediate_parallel = intermediate_parallel * permuted_probs
                    intermediate_parallel = intermediate_parallel.to(original_dtype)
            elif self.config.bias_activation_fusion and not with_glu_interleaving:
                if self.activation_func == F.silu and self.config.gated_linear_unit:
                    # dtype is handled inside the fused kernel
                    intermediate_parallel = weighted_bias_swiglu_impl(
                        intermediate_parallel,
                        bias_parallel,
                        permuted_probs,
                        self.config.activation_func_fp8_input_store,
                        self.config.activation_func_clamp_value,
                        gate_clamp_scale=self.config.activation_func_tanh_clamp_scale,
                        linear_clamp_scale=self.config.activation_func_tanh_clamp_scale_linear,
                    )
                elif self.activation_func == quick_gelu and self.config.gated_linear_unit:
                    intermediate_parallel = weighted_bias_quick_geglu_impl(
                        intermediate_parallel,
                        bias_parallel,
                        permuted_probs,
                        self.config.activation_func_fp8_input_store,
                        self.config.glu_linear_offset,
                        self.config.activation_func_clamp_value,
                    )
                else:
                    raise ValueError(
                        "Only support fusion of swiglu and quick_gelu in TEGroupedMLP."
                    )
            elif (
                self.activation_func == squared_relu and self.config.use_fused_weighted_squared_relu
            ):
                assert (
                    bias_parallel is None
                ), "Bias is not supported with fused weighted squared relu."
                intermediate_parallel = weighted_squared_relu_impl(
                    intermediate_parallel,
                    permuted_probs,
                    self.config.activation_func_tanh_clamp_scale,
                )
            else:
                tanh_clamp_scale = self.config.activation_func_tanh_clamp_scale
                if self.config.gated_linear_unit:
                    if with_glu_interleaving:
                        intermediate_parallel = self._remove_glu_interleaving(
                            intermediate_parallel, self.config.moe_mlp_glu_interleave_size
                        )
                    if self.config.activation_func is situlu:
                        intermediate_parallel = situlu(
                            intermediate_parallel,
                            self.config.situ_glu_beta1,
                            self.config.situ_glu_beta2,
                        )
                    elif tanh_clamp_scale is not None:
                        intermediate_parallel = situ_glu(
                            intermediate_parallel,
                            tanh_clamp_scale,
                            self.config.activation_func_tanh_clamp_scale_linear,
                            self.config.glu_linear_offset,
                        )
                    else:

                        def glu(x):
                            x_glu, x_linear = torch.chunk(x, 2, dim=-1)
                            if (val := self.config.activation_func_clamp_value) is not None:
                                x_glu = x_glu.clamp(min=None, max=val)
                                x_linear = x_linear.clamp(min=-val, max=val)
                            return self.config.activation_func(x_glu) * (
                                x_linear + self.config.glu_linear_offset
                            )

                        intermediate_parallel = glu(intermediate_parallel)
                else:
                    if tanh_clamp_scale is not None:
                        intermediate_parallel = tanh_soft_clamp(
                            intermediate_parallel, tanh_clamp_scale
                        )
                    intermediate_parallel = self.activation_func(intermediate_parallel)
                original_dtype = intermediate_parallel.dtype
                intermediate_parallel = intermediate_parallel * permuted_probs
                intermediate_parallel = intermediate_parallel.to(original_dtype)
            return intermediate_parallel

        # Only set up the checkpoint when a backward pass will actually follow.
        # CheckpointWithoutOutput discards the activation and relies on a grad hook to
        # recompute it; under torch.no_grad() the output does not require grad, so the
        # hook is never registered and the discard is left without its counterpart.
        # self.training is not sufficient here: when "moe" is also in recompute_modules,
        # CheckpointFunction invokes this forward once under no_grad and again under
        # enable_grad during backward, and self.training is True in both cases.
        setup_activation_checkpoint = self.activation_recompute and torch.is_grad_enabled()

        # With both unfused groups enabled, offload fc1 + activation as ONE group named
        # "fused_group_mlp", like the fused path: the saved-tensor hooks catch everything saved
        # inside (fc1 input, fc1 output), so it goes to CPU in one D2H burst after fc2 and comes
        # back in one reload, and the offload manager sees fused and unfused
        # experts as one stream of same-named groups (its skip/lookahead logic is per name; with
        # distinct names a fused decoder layer followed only by unfused, e.g. bf16 MTP, experts
        # looked like "the last fused_group_mlp group" and was never offloaded).
        offload_group_mlp = self.offload_expert_fc1 and self.offload_moe_act
        # TE leaves its native grouped-tensor path while CPU offloading is active, and the
        # split-quantize fallback it takes instead cannot consume the capacity-padded inputs
        # HybridEP / virtual experts hand grouped-tensor experts (rows > sum(tokens_per_expert)).
        # Keep fc1 outside the offload context there and start the group at the activation.
        group_includes_fc1 = offload_group_mlp and not self._use_grouped_tensor
        offload_expert_fc1 = self.offload_expert_fc1 and not offload_group_mlp
        offload_moe_act = (self.offload_moe_act and not offload_group_mlp) or (
            offload_group_mlp and not group_includes_fc1
        )
        moe_act_group_name = "fused_group_mlp" if offload_group_mlp else "moe_act"
        group_mlp_manager = off_interface(
            group_includes_fc1, permuted_local_hidden_states, "fused_group_mlp"
        )
        with group_mlp_manager as permuted_local_hidden_states:
            expert_fc1_manager = off_interface(
                offload_expert_fc1, permuted_local_hidden_states, "expert_fc1"
            )
            with expert_fc1_manager as permuted_local_hidden_states:
                fc1_output, bias_parallel = apply_module(self.linear_fc1)(
                    permuted_local_hidden_states, tokens_per_expert
                )
            fc1_output = expert_fc1_manager.group_offload(
                fc1_output,
                forced_released_tensors=[permuted_local_hidden_states],
                delay_offload=self.config.delay_offload_until_cuda_graph,
            )

            moe_act_manager = off_interface(offload_moe_act, fc1_output, moe_act_group_name)

            if setup_activation_checkpoint:
                self.activation_checkpoint = tensor_parallel.CheckpointWithoutOutput()
                with moe_act_manager as fc1_output:
                    bias_act_output = self.activation_checkpoint.checkpoint(
                        bias_act_func, fc1_output, bias_parallel, permuted_probs
                    )
            else:
                with moe_act_manager as fc1_output:
                    bias_act_output = bias_act_func(fc1_output, bias_parallel, permuted_probs)
        # fc2 runs outside the group-MLP offload group's saved-tensor hooks: with moe_act
        # recompute its saved input is discarded (storage resized to 0) right after fc2, and an
        # offload group must not hold such a tensor. The commit still happens after fc2 (below).
        output, output_bias = apply_module(self.linear_fc2)(bias_act_output, tokens_per_expert)
        if setup_activation_checkpoint:
            self.activation_checkpoint.discard_output_and_register_recompute(output)

        # Delay the offload of the moe act until after the linear_fc2 has been computed
        # to make sure the fc1_output is reloaded to GPU before recomputing moe_act.
        output = moe_act_manager.group_offload(
            output,
            forced_released_tensors=[fc1_output],
            delay_offload=self.config.delay_offload_until_cuda_graph,
        )
        # Group-MLP offload group: commit after fc2 so fc1_output is reloaded before the
        # moe_act recompute.
        output = group_mlp_manager.group_offload(
            output,
            forced_released_tensors=[permuted_local_hidden_states, fc1_output],
            delay_offload=self.config.delay_offload_until_cuda_graph,
        )
        return self._apply_bias(output, output_bias, tokens_per_expert, permuted_probs)

    def forward(
        self,
        permuted_local_hidden_states: torch.Tensor,
        tokens_per_expert: torch.Tensor,
        permuted_probs: torch.Tensor,
        output_buffer: Optional[torch.Tensor] = None,
        grad_input_buffer: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Forward of TEGroupedMLP

        Args:
            permuted_local_hidden_states (torch.Tensor): The permuted input hidden states of the
            local experts.
            tokens_per_expert (torch.Tensor): The number of tokens per expert.
            permuted_probs (torch.Tensor): The permuted probs of each token produced by the router.
            output_buffer (torch.Tensor, optional): Preallocated buffer to write the fc2 output into
            (NCCL-EP zero-copy fwd combine); only the fused op-fuser path supports it.
            grad_input_buffer (torch.Tensor, optional): Preallocated buffer to write the fc1 dgrad
            into (NCCL-EP zero-copy bwd dispatch); only the fused op-fuser path supports it.

        Return:
            output (torch.Tensor): The output of the local experts.
        """

        # Call fused impl if enabled
        if self._with_fused_impl:
            output = self._fused_forward(
                permuted_local_hidden_states,
                tokens_per_expert,
                permuted_probs,
                output_buffer,
                grad_input_buffer,
            )
            output_bias = None
            return output, output_bias
        assert (
            output_buffer is None and grad_input_buffer is None
        ), "output_buffer/grad_input_buffer require the TE op-fuser (fused) path"

        # Apply padding if needed
        unpadded_tokens_per_expert = None
        permuted_probs = permuted_probs.unsqueeze(-1)
        # The token buffer may already contain per-expert padding when padding was performed
        # before expert compute:
        #   * router padding modified the routing map before dispatch;
        #   * HybridEP/NCCL-EP fused padding into dispatch/permute;
        #   * DeepEP fused padding into its post-communication local permutation.
        # In those cases tokens_per_expert already describes the padded expert segments. Running
        # Fp8Padding again would change the segment lengths without matching the existing token
        # layout, so this module must leave both tensors unchanged.
        if skip_routed_expert_padding(self.config):
            pass
        # Regular AllToAll normally supplies unpadded expert segments and therefore uses this
        # explicit fallback. FP8/FP4 need their recipe-specific alignment. MCore currently also
        # applies its common aligned-segment contract to the GroupedTensor backend so quantized
        # grouped execution receives supported shapes
        elif self.config.fp8 or self.config.fp4 or self._use_grouped_tensor:
            tokens_per_expert = tokens_per_expert.tolist()
            unpadded_tokens_per_expert = tokens_per_expert
            permuted_local_hidden_states, tokens_per_expert = self.quantization_padding(
                permuted_local_hidden_states, tokens_per_expert
            )
            permuted_probs, _ = self.quantization_padding(
                permuted_probs, unpadded_tokens_per_expert
            )

        if self._use_grouped_tensor:
            host_token_counts = _host_token_counts(tokens_per_expert)
            tokens_per_expert = _token_counts_on_device(
                tokens_per_expert, permuted_local_hidden_states.device
            )
            if host_token_counts is not None:
                # A per-expert bias needs the counts as Python ints (_apply_bias).
                tokens_per_expert.host_token_counts = host_token_counts
        elif isinstance(tokens_per_expert, torch.Tensor):
            tokens_per_expert = tokens_per_expert.tolist()

        permuted_local_hidden_states, stash_context = self._get_paged_stash_scope(
            permuted_local_hidden_states, tokens_per_expert
        )
        with stash_context:
            output = self._unfused_forward(
                permuted_local_hidden_states, tokens_per_expert, permuted_probs
            )

        # upad and concat the output
        if unpadded_tokens_per_expert is not None:
            output = self.quantization_unpadding(output, unpadded_tokens_per_expert)

        if self.config.moe_paged_stash:
            output = paged_stash_group_commit(output, name="grouped_mlp")
        output_bias = None

        return output, output_bias

    def sharded_state_dict(
        self, prefix: str = '', sharded_offsets: tuple = (), metadata: Optional[dict] = None
    ) -> ShardedStateDict:
        """
        Maps local expert to global experts.
        The sharded state dict is interchangable with SequentialMLP's.
        """
        # Guard for cases metadata is not provided
        metadata = ensure_metadata_has_dp_cp_group(metadata)
        activation_metadata = dict(metadata)
        activation_metadata["dp_cp_group"] = self.dp_group_gtp_remat
        singleton_local_shards = (metadata or {}).get('singleton_local_shards', False)
        sharded_state_dict = {}
        for name, module in self._modules.items():
            # The grouped activation module has one shared TE extra-state object. Unlike the
            # expert-indexed linears, it is replicated across ETP x EP, expert-DP and
            # EGTP_remat. Use the joint ETP-EP group as its TP replica coordinate and the full
            # expt_dp x EGTP_remat group as its DP coordinate so exactly one rank is selected
            # without changing the checkpoint object's global shape or key.
            is_activation_module = name == "activation_func"
            if is_activation_module:
                assert self.tp_ep_group is not None and self.dp_group_gtp_remat is not None, (
                    "TEGroupedMLP.sharded_state_dict needs the tp_ep and expt_dp_gtp_remat "
                    "process groups to select one owner of the shared TE activation extra state"
                )
            sub_sd = sharded_state_dict_default(
                module,
                f'{name}.',
                sharded_offsets,
                activation_metadata if is_activation_module else metadata,
                tp_group=self.tp_ep_group if is_activation_module else self.tp_group,
            )
            if name == 'linear_fc1' and self.config.gated_linear_unit:
                num_global_experts = self.ep_group.size() * self.num_local_experts
                local_expert_indices_offset = self.ep_group.rank() * self.num_local_experts
                ep_axis = len(sharded_offsets)
                for i in range(self.num_local_experts):
                    if singleton_local_shards:
                        new_sharded_offsets = sharded_offsets
                    else:
                        new_sharded_offsets = (
                            *sharded_offsets,
                            (ep_axis, local_expert_indices_offset + i, num_global_experts),
                        )
                    for k in (f'{name}.weight{i}', f'{name}.bias{i}'):
                        if k in sub_sd:
                            sub_sd[k] = apply_swiglu_sharded_factory(
                                sub_sd[k],
                                new_sharded_offsets,
                                singleton_local_shards,
                                tp_group=self.tp_group,
                                dp_group=metadata['dp_cp_group'],
                            )
            if singleton_local_shards:
                replace_prefix_for_sharding(sub_sd, '', f'{prefix}experts.')
            else:
                # Add prefix here to match sequential's keys
                replace_prefix_for_sharding(sub_sd, f'{name}.', f'{prefix}experts.{name}.')
            sharded_state_dict.update({f"{prefix}{k}": v for k, v in sub_sd.items()})
        return sharded_state_dict

    def backward_dw(self):
        """Performs backward pass for weight gradients in TEGroupedMLP.

        This method executes the backward pass for weight gradients by calling
        backward_dw() on the linear layers in reverse order (fc2 followed by fc1).
        If an error occurs during execution, it is caught and re-raised with a
        descriptive message.
        """
        # Match the wrapper's combined delay-wgrad mode used in _make_fused_ops so that
        # `overlap_dispatch_backward_with_experts_wgrad`-driven runs invoke the deferred
        # wgrad pass through the fused children instead of falling through to no-op
        # backward_dw() on linear_fc{1,2} (whose forward never ran in the fused path).
        if self._with_fused_impl and self.linear_fc1.delay_wgrad_compute:
            if self._fused_ops is not None:
                (seq,) = self._fused_ops
                fused_children = list(seq.children())
                assert len(fused_children) >= 3, "expected FC1, activation, FC2 in fused TE ops"
                fused_children[2].backward_dw()
                fused_children[0].backward_dw()
                # DDP registers wgrad hooks on the original linear_fc1/fc2 module objects
                # (those are in the nn.Module tree), but backward_dw() is called on the
                # NEW GroupedLinear instances created by _make_fused_ops().  We must
                # explicitly fire the hooks on the originals so DDP can zero param.grad
                # and trigger reduce-scatter – otherwise param.grad is never cleared and
                # AccumulateGrad performs a spurious add_ into main_grad.
                # TODO: find a better place to invoke _trigger_wgrad_accumulation_and_reduce_hooks.
                # The wgrad hook registration lives in TE while the trigger is issued here
                # in MCore, so the hook lifecycle is split across both codebases. Consolidate
                # ownership on one side (either register+trigger entirely in TE, or expose
                # the fused backward_dw through MCore) to remove this fragmentation.
                self.linear_fc2._trigger_wgrad_accumulation_and_reduce_hooks()
                self.linear_fc1._trigger_wgrad_accumulation_and_reduce_hooks()
            return
        self.linear_fc2.backward_dw()
        self.linear_fc1.backward_dw()


class InferenceGroupedMLP(TEGroupedMLP):
    """Inference-optimized GroupedMLP with GPU-resident offsets.

    Inherits from TEGroupedMLP to reuse weight initialization and checkpoint compatibility.
    Supports three forward paths:
    - Training: delegates to parent TEGroupedMLP
    - Inference + FlashInfer: CUTLASS fused MoE for BF16 and tanh-clamped MXFP8,
      routed block-scale MoE for other MXFP8 activations and per-token NVFP4
    - Inference + torch: torch.nn.functional.grouped_mm with GPU-resident cumsum offsets
    - Inference + vLLM: Triton fused MoE for BF16, MCore scaled grouped GEMM for MXFP8
    """

    _EXPERT_WEIGHT_GROUPS = (("linear_fc1", "_fc1_weight"), ("linear_fc2", "_fc2_weight"))

    def __init__(
        self,
        num_local_experts: int,
        config: TransformerConfig,
        submodules: GroupedMLPSubmodules,
        pg_collection: Optional[ProcessGroupCollection] = None,
        name: str | None = None,
    ):
        # Initialize parent TEGroupedMLP (creates linear_fc1, linear_fc2)
        super().__init__(
            num_local_experts=num_local_experts,
            config=config,
            submodules=submodules,
            pg_collection=pg_collection,
            name=name,
        )

        # Concatenated weights are built lazily on first forward to ensure
        # checkpoint loading has already populated the per-expert parameters.
        self._concatenated_weights_built = False
        self._uses_mxfp8_weights: bool | None = None
        self.inference_grouped_gemm_backend = config.inference_grouped_gemm_backend
        self._nvfp4_recipe = config.inference_moe_nvfp4_recipe
        self._nvfp4_weights = None

        if self.inference_grouped_gemm_backend == InferenceGroupedGemmBackend.FLASHINFER:
            if not HAVE_FLASHINFER:
                raise RuntimeError(
                    "flashinfer-python is required when inference_grouped_gemm_backend="
                    "'flashinfer'."
                )
            self._flashinfer_activation_type = self._resolve_flashinfer_activation_type()

        self._mcore_activation_type = self._resolve_mcore_activation_type()
        self._activation_clamp_scale = config.activation_func_tanh_clamp_scale
        # Allocate with the inference weights, after model-wide dtype conversion.
        # A registered floating-point buffer would be cast by Module.bfloat16(),
        # violating FlashInfer's FP32 ABI. Keep this graph-stable tensor unregistered.
        self._flashinfer_clamp_limit = None
        self._nvls_dispatcher = config.inference_moe_token_dispatcher_type == 'nvls'
        self._flashinfer_mxfp8_token_capacity = config.inference_flashinfer_mxfp8_token_capacity

    @torch.inference_mode(False)
    def _build_flashinfer_clamp_limit(self, device: torch.device) -> None:
        """Allocate the FP32 limit once during inference warmup, before graph capture."""
        if (
            self.inference_grouped_gemm_backend == InferenceGroupedGemmBackend.FLASHINFER
            and self._activation_clamp_scale is not None
        ):
            self._flashinfer_clamp_limit = torch.full(
                (1,), self._activation_clamp_scale, dtype=torch.float32, device=device
            )

    def _resolve_flashinfer_activation_type(self):
        """Map megatron activation config to FlashInfer ActivationType."""
        assert (
            HAVE_FLASHINFER
        ), "flashinfer-python is required to resolve FlashInfer activation type."
        func = self.config.activation_func
        if func == F.silu:
            # Gated experts reach FlashInfer only with inference_moe_nvfp4_recipe: config
            # validation rejects them for the BF16 and MXFP8 FlashInfer paths.
            return ActivationType.Swiglu if self.config.gated_linear_unit else ActivationType.Silu
        elif func == F.gelu:
            return ActivationType.Gelu
        elif func == F.relu:
            return ActivationType.Relu
        elif func == squared_relu:
            if self.config.activation_func_tanh_clamp_scale is not None:
                clamped_relu2 = getattr(ActivationType, "ClampedRelu2", None)
                if (
                    clamped_relu2 is None
                    or "clamped_relu2_limit"
                    not in inspect.signature(fused_moe.cutlass_fused_moe).parameters
                ):
                    raise RuntimeError(
                        "The installed FlashInfer does not provide "
                        "ActivationType.ClampedRelu2 with clamped_relu2_limit. "
                        "Install flashinfer-python>=0.7.2 "
                        "or select "
                        "inference_grouped_gemm_backend='torch' or 'vllm'."
                    )
                return clamped_relu2
            return ActivationType.Relu2
        raise ValueError(f"No FlashInfer ActivationType mapping for activation_func={func}")

    def _resolve_mcore_activation_type(self):
        """Map megatron activation config to mcore_fused_moe ActivationType."""
        func = self.config.activation_func
        if func == squared_relu:
            return McoreActivationType.SQUARED_RELU
        if func == F.silu and self.config.gated_linear_unit:
            # gated SiLU -> SwiGLU (padded_swiglu / vllm silu_and_mul path)
            return McoreActivationType.SWIGLU
        raise ValueError(f"No mcore_fused_moe ActivationType mapping for activation_func={func}")

    @staticmethod
    def _unwrap_mxfp8_weight(weight: object) -> MXFP8Tensor | None:
        """Return the MCore MXFP8 storage carried by a weight, if any."""
        if isinstance(weight, MXFP8Tensor):
            return weight
        data = getattr(weight, "data", None)
        return data if isinstance(data, MXFP8Tensor) else None

    @staticmethod
    def _require_uniform_weight_format(format_flags: Iterable[bool], format_name: str) -> bool:
        """Return whether every expert projection uses a format, rejecting mixtures."""
        flags = tuple(format_flags)
        if any(flags) != all(flags):
            raise TypeError(
                "FC1 and FC2 expert weights must use one precision within an MoE layer; "
                f"found a mixture of {format_name} and BF16 weights. Adjust the selective "
                "TE precision recipe to select both expert projections."
            )
        return all(flags)

    def _expert_weights_use_mxfp8(self) -> bool:
        """Return whether all per-expert FC1 and FC2 weights use MCore MXFP8 storage."""
        return InferenceGroupedMLP._require_uniform_weight_format(
            (
                InferenceGroupedMLP._unwrap_mxfp8_weight(
                    getattr(getattr(self, linear_name), f"weight{expert_index}")
                )
                is not None
                for linear_name, _ in InferenceGroupedMLP._EXPERT_WEIGHT_GROUPS
                for expert_index in range(self.num_local_experts)
            ),
            "MXFP8",
        )

    def _stack_mxfp8_linear_weight(self, linear_name: str, backend: str) -> MXFP8Tensor:
        """Stack one linear's per-expert MXFP8 weights in canonical layout."""
        linear = getattr(self, linear_name)
        q_list, s_list = [], []
        source_dtype: torch.dtype | None = None
        for i in range(self.num_local_experts):
            weight = getattr(linear, f'weight{i}')
            mxfp8 = InferenceGroupedMLP._unwrap_mxfp8_weight(weight)
            if mxfp8 is None:
                raise RuntimeError(
                    f"Expected MXFP8Tensor for {linear_name}.weight{i}, "
                    f"got {type(weight).__name__}. Was quantize_model_to_mxfp8 called?"
                )
            validate_mxfp8_tensor(
                mxfp8, expected_backend=backend, tensor_name=f"{linear_name}.weight{i}"
            )
            if mxfp8.dtype is not None:
                source_dtype = source_dtype or mxfp8.dtype
                if mxfp8.dtype != source_dtype:
                    raise RuntimeError(
                        f"Conflicting source dtypes for {linear_name} expert weights: "
                        f"{source_dtype} and {mxfp8.dtype}."
                    )
            q_list.append(mxfp8.data)
            s_list.append(mxfp8.scale)
        return MXFP8Tensor(
            data=torch.stack(q_list, dim=0).contiguous(),
            scale=torch.stack(s_list, dim=0).contiguous(),
            dtype=source_dtype,
            backend=backend,
        )

    @torch.inference_mode(False)
    @torch.no_grad()
    def _build_concatenated_mxfp8_weights(self):
        """Build contiguous expert stacks after checkpoint loading.

        Torch, vLLM and FlashInfer CUTLASS rebind each per-expert MXFP8Tensor to
        its stacked view. FlashInfer routed derives a shuffled Major-K stack and makes
        the canonical tensors write through to it, releasing their storage.
        """

        use_flashinfer = (
            self.inference_grouped_gemm_backend == InferenceGroupedGemmBackend.FLASHINFER
        )
        use_flashinfer_cutlass = use_flashinfer and self._activation_clamp_scale is not None
        backend = resolve_mxfp8_backend(self.inference_grouped_gemm_backend)
        if use_flashinfer_cutlass:
            require_flashinfer_cutlass_mxfp8()
        elif use_flashinfer:
            require_flashinfer_routed_mxfp8()
        for linear_name, buf_name in InferenceGroupedMLP._EXPERT_WEIGHT_GROUPS:
            linear = getattr(self, linear_name)
            stacked_weight = self._stack_mxfp8_linear_weight(linear_name, backend)
            if use_flashinfer_cutlass:
                concatenated_weight = prepare_cutlass_mxfp8_weights(stacked_weight)
                logger.info(
                    "Prepared FlashInfer CUTLASS MXFP8 %s weights: experts=%d shape=(%d, %d)",
                    linear_name,
                    self.num_local_experts,
                    concatenated_weight.logical_rows,
                    concatenated_weight.logical_cols,
                )
            elif use_flashinfer:
                concatenated_weight = prepare_routed_mxfp8_weights(stacked_weight)
                logger.info(
                    "Prepared FlashInfer routed MXFP8 %s weights: experts=%d "
                    "shape=(%d, %d)->(%d, %d)",
                    linear_name,
                    self.num_local_experts,
                    concatenated_weight.logical_rows,
                    concatenated_weight.logical_cols,
                    concatenated_weight.padded_rows,
                    concatenated_weight.padded_cols,
                )
                for i in range(self.num_local_experts):
                    weight = InferenceGroupedMLP._unwrap_mxfp8_weight(getattr(linear, f'weight{i}'))
                    attach_routed_mxfp8_writeback(weight, concatenated_weight, i)
            else:
                concatenated_weight = stacked_weight
            setattr(self, buf_name, concatenated_weight)

            # Preserve the wrappers referenced by refit plans; only redirect their
            # storage. CUTLASS's packed-int32 scales view these same canonical bytes.
            if not use_flashinfer or use_flashinfer_cutlass:
                for i in range(self.num_local_experts):
                    w = getattr(linear, f'weight{i}')
                    if isinstance(w, MXFP8Tensor):
                        w.data = stacked_weight.data[i]
                        w.scale = stacked_weight.scale[i]
                    elif hasattr(w, 'data') and isinstance(w.data, MXFP8Tensor):
                        w.data.data = stacked_weight.data[i]
                        w.data.scale = stacked_weight.scale[i]
        self._uses_mxfp8_weights = True

    @torch.inference_mode(False)
    @torch.no_grad()
    def refresh_flashinfer_mxfp8_weights(self) -> bool:
        """Refresh derived FlashInfer expert weights in place after an MXFP8 refit.

        Returns whether derived FlashInfer weights were refreshed.
        """
        if (
            not self._concatenated_weights_built
            or self.inference_grouped_gemm_backend != InferenceGroupedGemmBackend.FLASHINFER
        ):
            return False

        if not self._uses_mxfp8_weights or isinstance(
            self._fc1_weight, FlashInferCutlassMXFP8Weight
        ):
            # Selective-precision recipes also build BF16 expert weights for
            # FlashInfer. BF16 and CUTLASS MXFP8 share canonical storage and are
            # refit directly; routed MXFP8 is written through by refit as well.
            return False

        # Refit already wrote through to the routed weights (attach_routed_mxfp8_writeback);
        # returning True still makes refit synchronize before graphs replay.
        return True

    @torch.inference_mode(False)
    @torch.no_grad()
    def _build_flashinfer_nvfp4_weights(self):
        """Quantize the BF16 expert stacks into routed per-token NVFP4 weights.

        The BF16 stacks stay resident as the refit destination; the NVFP4 stacks
        are a derived representation consumed only by the FlashInfer kernel.
        """
        require_flashinfer_routed_nvfp4()
        self._nvfp4_weights = prepare_routed_nvfp4_weights(self._fc1_weight, self._fc2_weight)
        logger.info(
            "Prepared FlashInfer per-token NVFP4 weights: experts=%d "
            "hidden=%d->%d intermediate=%d->%d",
            self.num_local_experts,
            self._nvfp4_weights.hidden_size,
            self._nvfp4_weights.padded_hidden_size,
            self._nvfp4_weights.intermediate_size,
            self._nvfp4_weights.padded_intermediate_size,
        )

    @torch.inference_mode(False)
    @torch.no_grad()
    def refresh_flashinfer_nvfp4_weights(self) -> bool:
        """Requantize routed NVFP4 expert weights in place after the BF16 weights change.

        Returns whether derived FlashInfer weights were refreshed.
        """
        if self._nvfp4_weights is None:
            return False
        prepare_routed_nvfp4_weights(self._fc1_weight, self._fc2_weight, out=self._nvfp4_weights)
        return True

    def refresh_cache(self) -> None:
        """Requantize the per-token NVFP4 expert weights after a refit.

        Refit writes the BF16 stacks, so without this the NVFP4 kernel keeps
        serving the weights quantized at the first forward.
        """
        super().refresh_cache()
        if self.refresh_flashinfer_nvfp4_weights():
            # Requantization is asynchronous. Synchronize before another stream replays
            # graphs that read these derived weight buffers.
            torch.cuda.synchronize()

    @torch.inference_mode(False)  # needed for non-colocated inference.
    def _build_concatenated_weights(self):
        """Create big contiguous weight tensors that share storage with TE's per-expert parameters.

        Creates _fc1_weight and _fc2_weight as contiguous tensors of shape
        [num_experts, out_features, in_features]. Instead of replacing TE's parameters
        (which breaks TE's internal bookkeeping), we redirect each parameter's .data
        to be a view into the contiguous buffer. The nn.Parameter objects themselves
        remain untouched in TE's module, preserving FP8 scaling state, etc.

        This allows:
        - TE's forward to work correctly (same Parameter objects, same internal state)
        - Training updates to flow through (param.data is a view into the big tensor)
        - torch.nn.functional.grouped_mm / FlashInfer to use the big tensor directly
        """
        # Get device/dtype from existing TE weights
        device = self.linear_fc1.weight0.device
        dtype = self.linear_fc1.weight0.dtype

        fc1_shape = self.linear_fc1.weight0.shape  # [out_features, in_features]
        fc2_shape = self.linear_fc2.weight0.shape

        # Create big contiguous tensors
        _fc1_weight = torch.empty(self.num_local_experts, *fc1_shape, device=device, dtype=dtype)
        _fc2_weight = torch.empty(self.num_local_experts, *fc2_shape, device=device, dtype=dtype)

        # Copy existing TE weights into big tensors, then point param.data to the views
        for i in range(self.num_local_experts):
            fc1_param = getattr(self.linear_fc1, f'weight{i}')
            fc2_param = getattr(self.linear_fc2, f'weight{i}')

            # Copy initialized data into contiguous buffer
            _fc1_weight[i].copy_(fc1_param.data)
            _fc2_weight[i].copy_(fc2_param.data)

            # Redirect param.data to view into contiguous buffer.
            # The nn.Parameter object stays the same — TE's internal state is preserved.
            fc1_param.data = _fc1_weight[i]
            fc2_param.data = _fc2_weight[i]

        # Register big tensors as non-persistent buffers (for .to() device movement, not saved)
        self.register_buffer('_fc1_weight', _fc1_weight, persistent=False)
        self.register_buffer('_fc2_weight', _fc2_weight, persistent=False)
        self._uses_mxfp8_weights = False

    def build_inference_weights(self) -> None:
        """Build expert stacks once, preserving source storage until copies finish."""
        if not InferenceMode.is_active():
            raise RuntimeError("Expert weight preparation requires InferenceMode")
        if self._concatenated_weights_built:
            return
        # Packing happens on the first expert forward, normally during warmup before
        # CUDA graph capture; later forwards reuse the packed weights. With shortcut
        # overlap, this first forward runs on the side stream, while the original
        # weights may have been allocated on the main stream. Rebinding parameters
        # releases their old storage before the asynchronous packing copies finish.
        # Without record_stream, a main-stream allocation could reuse and overwrite
        # that storage while the side stream is still reading it. Protect the source
        # allocations (both data and scales for MXFP8) until those reads finish;
        # this delays allocator reuse without synchronizing the two streams.
        for linear_name, _ in self._EXPERT_WEIGHT_GROUPS:
            for i in range(self.num_local_experts):
                weight = getattr(getattr(self, linear_name), f"weight{i}")
                mxfp8 = self._unwrap_mxfp8_weight(weight)
                tensors = (mxfp8.data, mxfp8.scale) if mxfp8 is not None else (weight,)
                for tensor in tensors:
                    if tensor.is_cuda:
                        tensor.record_stream(torch.cuda.current_stream(tensor.device))
        self._build_flashinfer_clamp_limit(self.linear_fc1.weight0.device)
        if InferenceGroupedMLP._expert_weights_use_mxfp8(self):
            self._build_concatenated_mxfp8_weights()
        else:
            self._build_concatenated_weights()
            if self._nvfp4_recipe is not None:
                self._build_flashinfer_nvfp4_weights()
        self._concatenated_weights_built = True

    def _flashinfer_forward(self, hidden_states, routing_map, probs):
        """FlashInfer fused MoE kernel for CUDA-graphed inference iterations."""
        assert HAVE_FLASHINFER, "flashinfer-python is required for FlashInfer forward path."
        assert self._activation_clamp_scale is None or (
            self._flashinfer_activation_type == ActivationType.ClampedRelu2
        ), (
            "activation_func_tanh_clamp_scale is only supported by FlashInfer with "
            "squared_relu (ActivationType.ClampedRelu2). Use "
            "inference_grouped_gemm_backend=vllm or torch for other activations."
        )
        assert probs.dtype == torch.float32, "FlashInfer forward path requires fp32 probabilities."
        if self._uses_mxfp8_weights:
            if not isinstance(
                self._fc1_weight, (FlashInferCutlassMXFP8Weight, FlashInferRoutedMXFP8Weight)
            ) or type(self._fc1_weight) is not type(self._fc2_weight):
                raise TypeError("FC1 and FC2 must use the same FlashInfer MXFP8 format")
            out = NVLSAllGatherVDispatcher._get_rsv_tensor() if self._nvls_dispatcher else None
            if isinstance(self._fc1_weight, FlashInferCutlassMXFP8Weight):
                output = flashinfer_cutlass_mxfp8_moe(
                    hidden_states,
                    routing_map,
                    probs,
                    self._fc1_weight,
                    self._fc2_weight,
                    ep_size=self.ep_group.size(),
                    ep_rank=self.ep_group.rank(),
                    activation_type=self._flashinfer_activation_type,
                    out=out,
                    activation_clamp_limit=self._flashinfer_clamp_limit,
                )
            else:
                output = flashinfer_routed_mxfp8_moe(
                    hidden_states,
                    routing_map,
                    probs,
                    self._fc1_weight,
                    self._fc2_weight,
                    num_experts=self.num_local_experts * self.ep_group.size(),
                    local_expert_offset=self.ep_group.rank() * self.num_local_experts,
                    activation_type=self._flashinfer_activation_type.value,
                    out=out,
                    token_capacity=self._flashinfer_mxfp8_token_capacity,
                    use_bounded_rows=InferenceMode.use_bounded_mxfp8_rows(),
                )
            return output, None
        if self._nvfp4_weights is not None:
            output = flashinfer_routed_nvfp4_moe(
                hidden_states,
                routing_map,
                probs,
                self._nvfp4_weights,
                num_experts=self.num_local_experts * self.ep_group.size(),
                local_expert_offset=self.ep_group.rank() * self.num_local_experts,
                activation_type=self._flashinfer_activation_type.value,
                out=(NVLSAllGatherVDispatcher._get_rsv_tensor() if self._nvls_dispatcher else None),
                token_capacity=self._flashinfer_mxfp8_token_capacity,
                use_bounded_rows=InferenceMode.use_bounded_mxfp8_rows(),
            )
            return output, None
        output = fused_moe.cutlass_fused_moe(
            hidden_states,
            routing_map.int(),
            probs,
            self._fc1_weight,
            self._fc2_weight,
            hidden_states.dtype,
            quant_scales=None,
            activation_type=self._flashinfer_activation_type,
            **(
                {"clamped_relu2_limit": self._flashinfer_clamp_limit}
                if self._activation_clamp_scale is not None
                else {}
            ),
            ep_size=self.ep_group.size(),
            ep_rank=self.ep_group.rank(),
            # FlashInfer's BF16 CUTLASS kernel requires a BF16 output, while the
            # NVLS reduce-scatter buffer is FP32. Let the kernel return BF16;
            # token_combine() copies it into the symmetric FP32 buffer.
            output=None,
        )[0]
        return output, None

    def _batch_invariant_kwargs(self) -> Optional[EPInvariantCombineArgs]:
        """``moe_ep_invariant_combine``: this rank's subtree of the combine tree (token_combine
        sums the rank partials over the rest of the tree) and the expert-TP group, else None."""
        if not self.config.moe_ep_invariant_combine:
            return None
        return EPInvariantCombineArgs(
            leaves=num_leaf_blocks(self.config.num_moe_experts) // self.ep_group.size(),
            expert_tp_group=self.tp_group,
        )

    def _mcore_fused_moe_forward(self, hidden_states, probs, routing_map):
        """MCore grouped GEMM for Torch and the vLLM-selected MXFP8 fallback."""
        local_expert_start = self.ep_group.rank() * self.num_local_experts
        output = mcore_fused_moe(
            hidden_states,
            probs,
            self._fc1_weight,
            self._fc2_weight,
            activation_type=self._mcore_activation_type,
            num_local_experts=self.num_local_experts,
            local_expert_start=local_expert_start,
            valid_tokens=InferenceAllGatherDispatcherBase._valid_tokens(),
            routing_map=routing_map,
            disable_fused_quant_kernels=self.config.inference_moe_disable_fused_quant_kernels,
            out=NVLSAllGatherVDispatcher._get_rsv_tensor() if self._nvls_dispatcher else None,
            activation_clamp_scale=self._activation_clamp_scale,
            batch_invariant_kwargs=self._batch_invariant_kwargs(),
        )
        return output, None

    def _vllm_forward(self, hidden_states, probs, routing_map):
        """vLLM Triton fused MoE kernel forward (BF16, CUDA-graph safe)."""
        local_expert_start = self.ep_group.rank() * self.num_local_experts
        output = vllm_fused_moe(
            hidden_states,
            probs,
            self._fc1_weight,
            self._fc2_weight,
            activation_type=self._mcore_activation_type,
            num_local_experts=self.num_local_experts,
            local_expert_start=local_expert_start,
            valid_tokens=InferenceAllGatherDispatcherBase._valid_tokens(),
            routing_map=routing_map,
            out=NVLSAllGatherVDispatcher._get_rsv_tensor() if self._nvls_dispatcher else None,
            num_tokens_hint=InferenceAllGatherDispatcherBase._get_host_valid_tokens_estimate(),
            activation_clamp_scale=self._activation_clamp_scale,
            batch_invariant_kwargs=self._batch_invariant_kwargs(),
        )
        return output, None

    def forward(
        self,
        permuted_local_hidden_states: torch.Tensor,
        tokens_per_expert: Optional[torch.Tensor],
        permuted_probs: torch.Tensor,
        routing_map: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Forward pass with backend-selected inference grouped GEMMs:

        - Training: delegates to parent TEGroupedMLP.
        - Inference + FlashInfer: fused BF16 or MXFP8 MoE. tokens_per_expert is not
          used in this path; the FlashInfer kernels operate directly on routing_map.
        - Inference + torch: torch.nn.functional.grouped_mm with GPU-resident cumsum offsets.
        - Inference + vLLM: Triton fused MoE for BF16; MXFP8 layers use MCore's
          scaled grouped-GEMM path because the vLLM kernel is BF16-only.

        Args:
            permuted_local_hidden_states: [num_tokens, hidden_size] input hidden states.
            tokens_per_expert: [num_experts] number of tokens routed to each expert.
                None when using the CUDA-graphed FlashInfer path.
            permuted_probs: [num_tokens, topk] routing probabilities.
            routing_map: [num_tokens, topk] token-to-expert assignment indices.
                Required for the FlashInfer CUDA-graphed path, None otherwise.
        """

        if not InferenceMode.is_active():
            assert (
                not self.config.fp8
                or self.config.fp8_recipe != Fp8Recipe.mxfp8
                or self.config.moe_training_matches_inference
            ), "MXFP8 inference optimized is not compatible with training / colocated RL."
            return super().forward(permuted_local_hidden_states, tokens_per_expert, permuted_probs)

        # Lazily build concatenated weights on first forward (after checkpoint load)
        self.build_inference_weights()

        if self.inference_grouped_gemm_backend == InferenceGroupedGemmBackend.FLASHINFER:
            assert routing_map is not None, "routing_map is required for FlashInfer forward pass."
            assert not self.training, "FlashInfer forward path is only used in inference mode."
            return self._flashinfer_forward(
                permuted_local_hidden_states, routing_map, permuted_probs
            )
        elif self.inference_grouped_gemm_backend == InferenceGroupedGemmBackend.TORCH:
            return self._mcore_fused_moe_forward(
                permuted_local_hidden_states, permuted_probs, routing_map=routing_map
            )
        elif self.inference_grouped_gemm_backend == InferenceGroupedGemmBackend.VLLM:
            # The vLLM kernel integrated here handles BF16, not MCore's MXFP8 layout.
            # Use MCore's scaled grouped GEMM for MXFP8 without dequantizing the weights;
            # BF16 layers in a mixed-precision recipe still use the vLLM path below.
            if self._uses_mxfp8_weights:
                return self._mcore_fused_moe_forward(
                    permuted_local_hidden_states, permuted_probs, routing_map=routing_map
                )
            return self._vllm_forward(
                permuted_local_hidden_states, permuted_probs, routing_map=routing_map
            )
        raise ValueError(
            f"Unsupported inference grouped-GEMM backend: {self.inference_grouped_gemm_backend}"
        )


@functools.lru_cache(maxsize=1)
def _warn_sequential_mlp_deprecated() -> None:
    """Emit the migration warning once, even when a model has many MoE layers."""
    warn_single_rank(
        "SequentialMLP is deprecated. Use TEGroupedMLP with "
        "transformer_impl='transformer_engine' and "
        "moe_grouped_gemm=True (the default). The local backend still uses SequentialMLP; "
        "switch to the Transformer Engine backend to migrate.",
        FutureWarning,
        stacklevel=3,
    )


class SequentialMLP(MegatronModule):
    """An implementation of the Experts layer using a sequence of MLP layers.

    This class executes each expert sequentially.

    Deprecated. Use TEGroupedMLP on the Transformer Engine backend instead.
    """

    # TODO(M4): breaking api, switched from pass in tp_group to pass in pg_collection.
    def __init__(
        self,
        num_local_experts: int,
        config: TransformerConfig,
        submodules: MLPSubmodules,
        pg_collection: Optional[ProcessGroupCollection] = None,
        name: str | None = None,
    ):

        _warn_sequential_mlp_deprecated()

        if config.moe_ffn_hidden_size == config.ffn_hidden_size:
            super().__init__(config=config)
        else:
            # Local SequentialMLP can still be used here by overriding the ffn_hidden_size
            # with a deepcopied config.
            sequential_mlp_config = deepcopy(config)
            sequential_mlp_config.ffn_hidden_size = config.moe_ffn_hidden_size
            super().__init__(config=sequential_mlp_config)

        self.num_local_experts = num_local_experts
        self.local_experts = torch.nn.ModuleList()
        self.ep_group = pg_collection.ep
        self.tp_group = pg_collection.expt_tp
        # use pg_collection.expt_dp_group as data parallel group in this module.
        # TODO (Hepteract): expt_dp wont be needed here once distributed checkpoint is refactored
        self.dp_group = pg_collection.expt_dp

        for expert_idx in range(self.num_local_experts):
            expert = MLP(
                self.config,
                submodules,
                ffn_hidden_size=self.config.moe_ffn_hidden_size,
                is_expert=True,
                tp_group=pg_collection.expt_tp,
                name=(name + f".local_experts.{expert_idx}") if name is not None else None,
            )
            self.local_experts.append(expert)

    def _pad_tensor_for_quantization(self, hidden, probs):
        """Padding tensor shape to multiples of 16/32."""
        actual_num_tokens = hidden.shape[0]
        divisor = get_align_size_for_quantization(self.config)
        padded_num_tokens = ceil(actual_num_tokens / divisor) * divisor - actual_num_tokens
        if padded_num_tokens > 0:
            pad_tensor = torch.zeros(
                padded_num_tokens, hidden.shape[1], dtype=hidden.dtype, device=hidden.device
            )
            hidden = torch.cat((hidden, pad_tensor), dim=0)
            pad_probs = torch.zeros(padded_num_tokens, dtype=probs.dtype, device=probs.device)
            probs = torch.cat((probs, pad_probs), dim=0)
        return hidden, probs

    def forward(
        self,
        permuted_local_hidden_states: torch.Tensor,
        tokens_per_expert: torch.Tensor,
        permuted_probs: torch.Tensor,
    ):
        """Forward step of the SequentialMLP."""

        if self.config.moe_apply_probs_on_input:
            assert (
                self.config.moe_router_topk == 1
            ), "`moe_apply_probs_on_input` only works with `moe_router_topk`=1."
            original_dtype = permuted_local_hidden_states.dtype
            permuted_local_hidden_states = (
                permuted_probs.unsqueeze(-1) * permuted_local_hidden_states
            )
            permuted_local_hidden_states = permuted_local_hidden_states.to(original_dtype)
            # Probs already applied, so reset to 1.
            permuted_probs = torch.ones_like(permuted_probs)

        if self.num_local_experts == 1:
            if self.config.fp8 or self.config.fp4:
                hidden, probs = self._pad_tensor_for_quantization(
                    permuted_local_hidden_states, permuted_probs
                )
                output, output_bias = self.local_experts[0](hidden, probs)
                output = output[: permuted_local_hidden_states.shape[0]]
            else:
                output, output_bias = self.local_experts[0](
                    permuted_local_hidden_states, permuted_probs
                )

            return output, output_bias
        else:
            tokens_per_expert = tokens_per_expert.tolist()
            tokens_list = torch.split(permuted_local_hidden_states, tokens_per_expert)
            probs_list = torch.split(permuted_probs, tokens_per_expert)

            output_local_list = []

            for expert, tokens, probs in zip(self.local_experts, tokens_list, probs_list):
                if self.config.fp8 or self.config.fp4:
                    hidden, probs = self._pad_tensor_for_quantization(tokens, probs)
                    output, output_bias = expert(hidden, probs)
                    output = output[: tokens.shape[0]]
                else:
                    output, output_bias = expert(tokens, probs)
                output_local_list.append(output)

            output_local = torch.cat(output_local_list, dim=0)
            output_bias_local = None
            # Note: if bias is enabled on experts, it is already added to the output at this point
            return output_local, output_bias_local

    def backward_dw(self):
        """Backward pass for weight gradients in SequentialMLP."""
        for expert in self.local_experts:
            expert.backward_dw()

    def sharded_state_dict(self, prefix='', sharded_offsets=(), metadata=None):
        """Maps local expert to global experts."""
        # Guard for cases metadata is not provided
        metadata = ensure_metadata_has_dp_cp_group(metadata)

        sharded_state_dict = {}
        num_global_experts = self.ep_group.size() * self.num_local_experts
        local_expert_indices_offset = self.ep_group.rank() * self.num_local_experts

        singleton_local_shards = (metadata or {}).get('singleton_local_shards', False)

        for expert_local_idx, expert in enumerate(self.local_experts):
            expert_global_idx = local_expert_indices_offset + expert_local_idx
            expert_state_dict_prefix = f'{prefix}local_experts.{expert_local_idx}.'
            if singleton_local_shards:
                expert_sharded_prefix = f'{prefix}experts.{expert_global_idx}.'
                expert_sharded_offsets = sharded_offsets
            else:
                expert_sharded_prefix = f'{prefix}experts.'
                expert_sharded_offsets = (
                    *sharded_offsets,
                    (len(sharded_offsets), expert_global_idx, num_global_experts),
                )

            expert_state_dict = expert.sharded_state_dict(
                expert_state_dict_prefix, expert_sharded_offsets, metadata
            )
            # Remove expert layers indexing from sharded keys
            replace_prefix_for_sharding(
                expert_state_dict, expert_state_dict_prefix, expert_sharded_prefix
            )
            # Adjust replica ids - replication along DP modulo EP
            for k, sh_ten in expert_state_dict.items():
                replica_id = sh_ten.replica_id
                assert (
                    len(replica_id) == 3
                ), f'Expected replica_id for {k} to be in (PP, TP, DP) format, got: {replica_id}'

                sh_ten.replica_id = (*replica_id[:2], self.dp_group.rank())

            sharded_state_dict.update(expert_state_dict)
        return sharded_state_dict
